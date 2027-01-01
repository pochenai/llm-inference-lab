//! Stepwise (round-level) MTP speculative decoding for continuous batching.
//!
//! W14's `generate_speculative_batch_pooled` runs a closed loop that monopolizes
//! its cohort until every request finishes. Serving needs to admit/retire
//! requests and interleave prefill between rounds, so the single-round body is
//! shared here (`packed_speculative_round`) and exposed through two stepwise
//! APIs:
//! - `speculative_prefill_step_pooled`: packed prefill of uncached suffixes +
//!   first token + initial MTP draft_extend (per request).
//! - `speculative_decode_round_pooled`: one draft -> verify -> accept round for
//!   decode-ready requests.
//!
//! Cross-round state lives outside the call: the first draft token in
//! `SpeculativeSession::step_next_draft`, and the packed MTP hidden rows in a
//! runner-owned `[max_rows, hidden_size]` buffer addressed by per-request slots.
//! Stopped requests (EOS/budget) stash a deferred MTP extend on their session so
//! multi-turn continuation stays correct.

use std::{sync::Arc, time::Instant};

use anyhow::{ensure, Result};
use cuda_async::device_operation::{value, with_context, DeviceOp};
use cutile::{
    api,
    core::{bf16, ElementType},
    cuda_core::memcpy_dtod_async,
    tensor::{PartitionMut, Tensor},
    tile_kernel::TileKernel,
    DType,
};

use super::{
    constants::POINTWISE_COLUMNS,
    engine::HeadMode,
    kernels,
    mtp::MtpState,
    speculative::{
        validate_checked_tokens, PendingMtpExtend, SpeculativeConfig, SpeculativeRequest,
        SpeculativeSession, SpeculativeStats,
    },
    Qwen3_5Engine, Qwen3_5StatePool,
};
use crate::runner::{
    kv_pool::KVContext,
    loader::WeightElement,
    model::{CausalModel, ModelError},
};

/// One decode round's cohort state, borrowed from the caller (closed loop or
/// stepwise API). `next_draft_1`/`cur_mtp_hidden` are indexed by cohort slot.
pub(super) struct PackedRoundInput<'a, 'r, T: WeightElement + ElementType> {
    pub requests: &'a mut [SpeculativeRequest<'r, T>],
    pub active: Vec<usize>,
    pub generated: &'a mut Vec<Vec<u32>>,
    pub finished_by_eos: &'a mut [bool],
    pub stats_vec: &'a mut [SpeculativeStats],
    pub next_draft_1: Vec<u32>,
    pub cur_mtp_hidden: Option<Arc<Tensor<T>>>,
    pub config: SpeculativeConfig,
}

pub(super) struct PackedRoundOutput<T: DType> {
    pub next_active: Vec<usize>,
    pub next_draft_1: Vec<u32>,
    pub next_hidden: Option<Arc<Tensor<T>>>,
    /// Deferred MTP extends for requests that stopped this round (EOS/budget),
    /// keyed by request index; callers stash them on the session.
    pub pending_extends: Vec<(usize, PendingMtpExtend<T>)>,
}

/// One draft -> verify -> accept round over `input.active`, mutating histories,
/// generated tokens, EOS flags and stats in place. Cancellation is the caller's
/// responsibility (checked between rounds).
pub(super) async fn packed_speculative_round<T: WeightElement + ElementType>(
    engine: &Qwen3_5Engine<T>,
    input: PackedRoundInput<'_, '_, T>,
) -> Result<PackedRoundOutput<T>> {
    let PackedRoundInput {
        requests,
        active,
        generated,
        finished_by_eos,
        stats_vec,
        next_draft_1,
        mut cur_mtp_hidden,
        config,
    } = input;
    let vocab_size = engine.local_config.text_config.vocab_size;
    let h = engine.local_config.text_config.hidden_size;
    let a_len = active.len();
    let mut committed_lens = Vec::with_capacity(a_len);
    let mut k_rounds = Vec::with_capacity(a_len);
    let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(a_len);
    let mut max_k = 0usize;
    for (slot, &r) in active.iter().enumerate() {
        let remaining = requests[r].max_new_tokens - generated[r].len();
        let k_r = config.num_draft_steps.min(remaining.saturating_sub(1));
        committed_lens.push(requests[r].kv.ready_len());
        k_rounds.push(k_r);
        max_k = max_k.max(k_r);
        if k_r > 0 {
            let mut d = Vec::with_capacity(k_r);
            d.push(next_draft_1[slot]);
            drafts.push(d);
        } else {
            drafts.push(Vec::new());
        }
    }

    // Chained packed MTP draft decode for steps 1..max_k.
    if max_k > 1 {
        let t_draft = Instant::now();
        let mut h_all = cur_mtp_hidden.take().unwrap();
        let mut h_slots: Vec<usize> = (0..a_len).collect();
        for step in 1..max_k {
            let need: Vec<usize> = (0..a_len).filter(|&s| k_rounds[s] > step).collect();
            let n_sub = need.len();
            let step_ids: Vec<u32> = need.iter().map(|&s| *drafts[s].last().unwrap()).collect();
            let step_ids_arc = Arc::new(step_ids);
            let row_req: Vec<i32> = (0..n_sub as i32).collect();
            let row_pos: Vec<i32> = need
                .iter()
                .map(|&s| (committed_lens[s] + step - 1) as i32)
                .collect();
            let last_idx: Vec<i32> = (0..n_sub as i32).collect();

            let step_src_rows: Option<Vec<i32>> = if need == h_slots {
                None
            } else {
                Some(
                    need.iter()
                        .map(|s| {
                            h_slots
                                .iter()
                                .position(|&hs| hs == *s)
                                .expect("monotonic active draft subset")
                                as i32
                        })
                        .collect(),
                )
            };

            let need_req_ids: Vec<usize> = need.iter().map(|&s| active[s]).collect();
            let (rb_t, next_h) = with_context(|exec| {
                value((|| -> Result<_> {
                    let mut mtp_refs: Vec<&mut MtpState<T>> = requests
                        .iter_mut()
                        .enumerate()
                        .filter(|(i, _)| need_req_ids.contains(i))
                        .map(|(_, req)| &mut req.session.mtp)
                        .collect();
                    let tag = ((if step_src_rows.is_some() { 2u32 } else { 1u32 }) << 16)
                        | (n_sub as u32);
                    let out = unsafe {
                        let mut scratch = engine.mtp_workspaces.acquire_tagged(n_sub, tag, exec)?;
                        let ids = engine.uploads.upload(step_ids_arc.clone(), &[n_sub], exec)?;
                        exec.retain(h_all.into_shared_alias())?;
                        engine.compute_mtp_packed(
                            &ids,
                            &h_all,
                            step_src_rows.as_deref(),
                            &mut mtp_refs,
                            &row_req,
                            &row_pos,
                            &last_idx,
                            &mut scratch,
                            exec,
                        )?
                    };
                    let rt = unsafe { engine.enqueue_token_readback(out.token, exec)? };
                    Ok((rt, out.hidden))
                })())
            })
            .schedule(&engine.policy)?
            .await??;
            drop(h_all);
            let d_next = validate_checked_tokens(rb_t.as_slice(), vocab_size)?;
            for (di, &s) in need.iter().enumerate() {
                drafts[s].push(d_next[di]);
                let r = active[s];
                requests[r]
                    .session
                    .mtp
                    .set_ready_len(committed_lens[s] + step)?;
            }
            h_all = Arc::new(next_h);
            h_slots = need;
        }
        drop(h_all);
        let draft_s = t_draft.elapsed().as_secs_f64();
        for &r in &active {
            stats_vec[r].draft_decode_seconds += draft_s;
        }
    }

    // Packed batched target verify across all active requests in one forward.
    let mut verify_histories: Vec<Vec<u32>> = Vec::with_capacity(a_len);
    let mut packed_verify_ids = Vec::new();
    let mut verify_offsets = Vec::with_capacity(a_len + 1);
    verify_offsets.push(0usize);
    for (s, &r) in active.iter().enumerate() {
        let cl = committed_lens[s];
        let m = 1 + k_rounds[s];
        let mut vh = Vec::with_capacity(cl + m);
        vh.extend_from_slice(&requests[r].history[..cl + 1]);
        vh.extend_from_slice(&drafts[s]);
        packed_verify_ids.extend_from_slice(&vh[cl..]);
        verify_histories.push(vh);
        verify_offsets.push(verify_offsets[s] + m);
    }
    let total_m = packed_verify_ids.len();
    let packed_verify_ids = Arc::new(packed_verify_ids);

    let t_verify = Instant::now();
    let uniform_verify = k_rounds.iter().all(|&k| k == k_rounds[0]);
    let verify_graph = if uniform_verify && a_len > 1 {
        engine.prepare_packed_graph(
            requests[active[0]].kv,
            a_len,
            total_m,
            HeadMode::AllLogitsAllHidden,
            true,
        )?
    } else {
        None
    };
    let (rb_t, verify_hidden) = with_context(|exec| {
        value((|| -> Result<_> {
            let mut active_reqs: Vec<&mut SpeculativeRequest<'_, T>> = requests
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| active.contains(i))
                .map(|(_, req)| req)
                .collect();
            {
                let mut appends: Vec<_> = active_reqs
                    .iter_mut()
                    .enumerate()
                    .map(|(s, req)| (&mut *req.kv, 1 + k_rounds[s]))
                    .collect();
                KVContext::prepare_append_batch(&mut appends, exec)?;
            }
            let mut views = Vec::with_capacity(a_len);
            let mut snaps = Vec::with_capacity(a_len);
            for (s, req) in active_reqs.iter_mut().enumerate() {
                views.push(req.kv.execution_view(verify_histories[s].as_slice(), exec)?);
                snaps.push(&mut req.session.gdn_snapshots);
            }
            if let Some(graph) = verify_graph.as_ref() {
                let (tokens, hidden) = unsafe {
                    engine.replay_packed_graph(
                        graph,
                        packed_verify_ids.as_slice(),
                        &mut views,
                        Some(&mut snaps),
                        exec,
                    )?
                };
                let rt = unsafe { engine.enqueue_token_readback(tokens, exec)? };
                Ok((rt, hidden.unwrap()))
            } else {
                let (_logits, tokens, hidden) = unsafe {
                    let ids = engine
                        .uploads
                        .upload(packed_verify_ids.clone(), &[total_m], exec)?;
                    engine.compute_packed(
                        &ids,
                        &mut views,
                        Some(&mut snaps),
                        HeadMode::AllLogitsAllHidden,
                        exec,
                    )?
                };
                let rt = unsafe { engine.enqueue_token_readback(tokens, exec)? };
                Ok((rt, Arc::new(hidden.unwrap())))
            }
        })())
    })
    .schedule(&engine.policy)?
    .await??;
    for &r in &active {
        requests[r].kv.commit_append()?;
    }
    let all_verify_tokens = validate_checked_tokens(rb_t.as_slice(), vocab_size)?;
    let verify_s = t_verify.elapsed().as_secs_f64();

    // Per-request greedy prefix matching.
    let mut emitted_list: Vec<Vec<u32>> = Vec::with_capacity(a_len);
    let mut snap_indices: Vec<usize> = Vec::with_capacity(a_len);
    let mut new_main_lens: Vec<usize> = Vec::with_capacity(a_len);
    let mut continuing_slots: Vec<usize> = Vec::new();
    let mut next_active: Vec<usize> = Vec::new();

    for (s, &r) in active.iter().enumerate() {
        let k_r = k_rounds[s];
        let v_slice = &all_verify_tokens[verify_offsets[s]..verify_offsets[s + 1]];
        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(1 + k_r);
        let mut stopped_early = false;
        for i in 0..k_r {
            if drafts[s][i] == v_slice[i] {
                accepted_drafts += 1;
                emitted.push(drafts[s][i]);
                if engine.is_eos(drafts[s][i]) {
                    finished_by_eos[r] = true;
                    stopped_early = true;
                    break;
                }
                if generated[r].len() + emitted.len() == requests[r].max_new_tokens {
                    stopped_early = true;
                    break;
                }
            } else {
                emitted.push(v_slice[i]);
                if engine.is_eos(v_slice[i]) {
                    finished_by_eos[r] = true;
                }
                stopped_early = true;
                break;
            }
        }
        if !stopped_early {
            let bonus = v_slice[k_r];
            emitted.push(bonus);
            if engine.is_eos(bonus) {
                finished_by_eos[r] = true;
            }
        }

        let snap_idx = emitted.len() - 1;
        let new_len = committed_lens[s] + emitted.len();
        snap_indices.push(snap_idx);
        new_main_lens.push(new_len);

        stats_vec[r].verify_seconds += verify_s;
        if k_r > 0 {
            stats_vec[r].verify_rounds += 1;
            stats_vec[r].proposed_draft_tokens += k_r;
            stats_vec[r].accepted_draft_tokens += accepted_drafts;
            if accepted_drafts == k_r {
                stats_vec[r].accept_all_rounds += 1;
            } else if accepted_drafts == 0 {
                stats_vec[r].accept_none_rounds += 1;
            } else {
                stats_vec[r].partial_accept_rounds += 1;
            }
        } else {
            stats_vec[r].final_single_token_steps += 1;
        }
        generated[r].extend_from_slice(&emitted);
        requests[r].history.extend_from_slice(&emitted);
        stats_vec[r].total_generated_tokens = generated[r].len();

        if !finished_by_eos[r] && generated[r].len() < requests[r].max_new_tokens {
            continuing_slots.push(s);
            next_active.push(r);
        }
        emitted_list.push(emitted);
    }

    // Fused single GPU submission: GDN snapshot commit + host truncation +
    // packed MTP draft_extend over accepted rows gathered from verify hidden.
    let t_post = Instant::now();
    for (s, &r) in active.iter().enumerate() {
        requests[r].kv.truncate(new_main_lens[s])?;
        requests[r].session.mtp.truncate(committed_lens[s])?;
    }
    let mut ext_ids = Vec::new();
    let mut row_req = Vec::new();
    let mut row_pos = Vec::new();
    let mut cont_src_rows = Vec::new();
    let mut last_idx = Vec::with_capacity(next_active.len());
    for (slot, &s) in continuing_slots.iter().enumerate() {
        let cl = committed_lens[s];
        let em = &emitted_list[s];
        let src_base = verify_offsets[s];
        ext_ids.extend_from_slice(em);
        for off in 0..em.len() {
            row_req.push(slot as i32);
            row_pos.push((cl + off) as i32);
            cont_src_rows.push((src_base + off) as i32);
        }
        last_idx.push((ext_ids.len() - 1) as i32);
    }
    let cont_total_rows = ext_ids.len();
    let ext_ids_arc = Arc::new(ext_ids);

    let post_out = with_context(|exec| {
        value((|| -> Result<_> {
            unsafe {
                {
                    let mut active_reqs: Vec<&mut SpeculativeRequest<'_, T>> = requests
                        .iter_mut()
                        .enumerate()
                        .filter(|(i, _)| active.contains(i))
                        .map(|(_, req)| req)
                        .collect();
                    let mut ctxs: Vec<&mut super::state::Qwen3_5Context<T>> =
                        Vec::with_capacity(active_reqs.len());
                    let mut snaps: Vec<&super::speculative::GdnVerifySnapshots<T>> =
                        Vec::with_capacity(active_reqs.len());
                    for req in active_reqs.iter_mut() {
                        let ctx = req.kv.state_mut().context.as_mut().ok_or_else(|| {
                            anyhow::anyhow!("missing hybrid context after packed verify")
                        })?;
                        ctxs.push(ctx);
                        snaps.push(&req.session.gdn_snapshots);
                    }
                    engine.commit_gdn_snapshots_packed(&mut ctxs, &snaps, &snap_indices, exec)?;
                }
                if next_active.is_empty() {
                    return Ok(None);
                }
                let mut mtp_refs: Vec<&mut MtpState<T>> = requests
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| next_active.contains(i))
                    .map(|(_, req)| &mut req.session.mtp)
                    .collect();
                let tag = (2u32 << 16) | (mtp_refs.len() as u32);
                let mut scratch = engine
                    .mtp_workspaces
                    .acquire_tagged(cont_total_rows, tag, exec)?;
                let ids = engine
                    .uploads
                    .upload(ext_ids_arc.clone(), &[cont_total_rows], exec)?;
                exec.retain(verify_hidden.clone())?;
                let out = engine.compute_mtp_packed(
                    &ids,
                    &*verify_hidden,
                    Some(&cont_src_rows),
                    &mut mtp_refs,
                    &row_req,
                    &row_pos,
                    &last_idx,
                    &mut scratch,
                    exec,
                )?;
                let rt = engine.enqueue_token_readback(out.token, exec)?;
                Ok(Some((rt, out.hidden)))
            }
        })())
    })
    .schedule(&engine.policy)?
    .await??;

    // Stash deferred MTP extends for stopped requests so a later turn on the
    // same session can flush them (mirrors the single-request path).
    let stopped_slots: Vec<usize> = (0..a_len)
        .filter(|s| !continuing_slots.contains(s))
        .collect();
    let mut pending_extends = Vec::new();
    if !stopped_slots.is_empty() {
        let gathers = with_context(|exec| {
            value(unsafe {
                (|| -> Result<_> {
                    let mut outs = Vec::with_capacity(stopped_slots.len());
                    for &s in &stopped_slots {
                        let n = emitted_list[s].len();
                        let mut out = api::zeros::<T>(&[n, h]).execute(exec)?;
                        let idx_t = engine.i32_uploads.upload_iter(
                            (verify_offsets[s]..verify_offsets[s] + n).map(|i| i as i32),
                            exec,
                        )?;
                        exec.retain(verify_hidden.clone())?;
                        kernels::gather_rows(
                            (&mut out).partition([1, POINTWISE_COLUMNS]),
                            &*verify_hidden,
                            &idx_t,
                        )
                        .generics(vec![T::DTYPE.to_string()])
                        .execute(exec)?;
                        outs.push(Arc::new(out));
                    }
                    Ok(outs)
                })()
            })
        })
        .schedule(&engine.policy)?
        .await??;
        for (&s, hidden) in stopped_slots.iter().zip(gathers) {
            let r = active[s];
            pending_extends.push((
                r,
                PendingMtpExtend {
                    start_pos: committed_lens[s],
                    ids: emitted_list[s].clone(),
                    hidden,
                },
            ));
        }
    }
    drop(verify_hidden);

    let post_s = t_post.elapsed().as_secs_f64();
    let mut next_hidden = None;
    let mut out_draft_1 = Vec::new();
    if let Some((rb_t, out_h)) = post_out {
        for &s in &continuing_slots {
            let r = active[s];
            requests[r].session.mtp.set_ready_len(new_main_lens[s])?;
        }
        out_draft_1 = validate_checked_tokens(rb_t.as_slice(), vocab_size)?;
        next_hidden = Some(Arc::new(out_h));
        for &r in &next_active {
            stats_vec[r].draft_extend_seconds += post_s;
        }
    } else {
        for &r in &active {
            stats_vec[r].rollback_seconds += post_s;
        }
    }

    Ok(PackedRoundOutput {
        next_active,
        next_draft_1: out_draft_1,
        next_hidden,
        pending_extends,
    })
}

/// Gather `slots` rows from a `[rows, h]` hidden buffer into a compact `[n, h]` tensor.
pub(super) async fn gather_hidden_rows<T: WeightElement + ElementType>(
    engine: &Qwen3_5Engine<T>,
    buf: &Tensor<T>,
    slots: &[usize],
    h: usize,
) -> Result<Arc<Tensor<T>>> {
    let n = slots.len();
    ensure!(n > 0, "hidden gather requires at least one slot");
    ensure!(
        buf.size() >= slots.iter().map(|s| s + 1).max().unwrap() * h,
        "hidden buffer too small for requested slots"
    );
    let slots: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
    let result = with_context(move |exec| {
        value(unsafe {
            (|| -> Result<_> {
                let idx_t = engine.i32_uploads.upload_iter(slots.iter().copied(), exec)?;
                let mut out = api::zeros::<T>(&[n, h]).execute(exec)?;
                exec.retain(buf.into_shared_alias())?;
                kernels::gather_rows((&mut out).partition([1, POINTWISE_COLUMNS]), buf, &idx_t)
                    .generics(vec![T::DTYPE.to_string()])
                    .execute(exec)?;
                Ok(Arc::new(out))
            })()
        })
    })
    .schedule(&engine.policy)?
    .await??;
    Ok(result)
}

/// Copy compact `[n, h]` hidden rows into `buf` at `slots` (async D2D per row).
pub(super) async fn scatter_hidden_rows<T: WeightElement + ElementType>(
    engine: &Qwen3_5Engine<T>,
    buf: &Tensor<T>,
    rows: &Tensor<T>,
    slots: &[usize],
    h: usize,
) -> Result<()> {
    ensure!(rows.size() == slots.len() * h, "hidden row count mismatch");
    ensure!(
        buf.size() >= slots.iter().map(|s| s + 1).max().unwrap_or(0) * h,
        "hidden buffer too small for requested slots"
    );
    let result = with_context(move |exec| {
        value(unsafe {
            (|| -> Result<_> {
                exec.retain(buf.into_shared_alias())?;
                exec.retain(rows.into_shared_alias())?;
                let dst = buf.device_pointer().cu_deviceptr();
                let src = rows.device_pointer().cu_deviceptr();
                let stream = exec.get_cuda_stream();
                for (i, &slot) in slots.iter().enumerate() {
                    memcpy_dtod_async::<T>(
                        dst + (slot * h * size_of::<T>()) as u64,
                        src + (i * h * size_of::<T>()) as u64,
                        h,
                        stream,
                    )?;
                }
                Ok(())
            })()
        })
    })
    .schedule(&engine.policy)?
    .await??;
    Ok(result)
}

/// One request in a stepwise speculative call. `budget` is the remaining output
/// budget for this call; `hidden_slot` addresses the runner-owned hidden buffer.
pub struct SpeculativeStepRequest<'a, T: WeightElement + ElementType = bf16> {
    pub kv: &'a mut KVContext<Qwen3_5StatePool<T>>,
    pub session: &'a mut SpeculativeSession<T>,
    pub history: &'a mut Vec<u32>,
    pub budget: usize,
    pub hidden_slot: usize,
}

/// Per-request result of one stepwise call. `emitted` tokens are already pushed
/// to `history` by the call; the Runner records them without pushing again.
#[derive(Debug, Clone)]
pub struct SpeculativeStepOutput {
    pub emitted: Vec<u32>,
    pub finished_by_eos: bool,
    pub continues: bool,
}

impl<T: WeightElement + ElementType> Qwen3_5Engine<T> {
    /// Hidden dimension of the runner-owned MTP hidden buffer.
    pub fn speculative_hidden_size(&self) -> usize {
        self.local_config.text_config.hidden_size
    }

    /// Packed prefill of each request's uncached suffix + first token + initial
    /// MTP draft_extend. Continuing requests get `step_next_draft` and a hidden
    /// row at their slot; requests stopped at token 1 stash a deferred extend.
    pub async fn speculative_prefill_step_pooled(
        &self,
        requests: &mut [SpeculativeStepRequest<'_, T>],
        hidden_buf: &Tensor<T>,
        config: SpeculativeConfig,
    ) -> Result<Vec<SpeculativeStepOutput>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(self.mtp.is_some(), "MTP weights are not loaded");
        config.validate()?;
        let b = requests.len();
        let vocab_size = self.local_config.text_config.vocab_size;
        let h = self.local_config.text_config.hidden_size;
        let first_pool = requests[0].kv.pool().clone();
        for (i, req) in requests.iter().enumerate() {
            ensure!(
                Arc::ptr_eq(&first_pool, req.kv.pool()),
                "step prefill request {i} belongs to a different KV pool"
            );
            ensure!(
                req.budget > 0 && !req.history.is_empty(),
                "request {i}: budget and prompt must be non-empty"
            );
            self.validate_input(req.history)?;
            ensure!(
                !req.kv.is_pending() && req.history.len() > req.kv.ready_len(),
                "request {i}: expected idle context with uncached prompt suffix"
            );
            ensure!(
                config.num_draft_steps + 1 <= req.session.gdn_snapshots.max_steps(),
                "request {i}: GDN snapshot capacity too small for K={}",
                config.num_draft_steps
            );
            ensure!(
                req.history.len() + req.budget <= req.kv.max_seq_len()
                    && req.history.len() + req.budget + config.num_draft_steps
                        <= req.session.mtp.max_seq_len(),
                "request {i}: sequence capacity insufficient for prompt + budget + draft"
            );
            ensure!(
                hidden_buf.size() > req.hidden_slot * h,
                "request {i}: hidden slot out of bounds"
            );
        }

        // Flush deferred multi-turn MTP extends before packed prefill.
        for req in requests.iter_mut() {
            if let Some(pending) = req.session.pending_mtp_extend.take() {
                req.session.mtp.truncate(pending.start_pos)?;
                let ids_arc = Arc::new(pending.ids);
                let rows = ids_arc.len();
                let hidden = pending.hidden;
                let session = &mut *req.session;
                with_context(|exec| {
                    value(unsafe {
                        (|| -> Result<_> {
                            let mut scratch = self.mtp_workspaces.acquire(rows, exec)?;
                            let ids = self.uploads.upload(ids_arc.clone(), &[rows], exec)?;
                            let _ = self.compute_mtp(
                                &ids,
                                &hidden,
                                &mut session.mtp,
                                pending.start_pos,
                                &mut scratch,
                                exec,
                            )?;
                            Ok(())
                        })()
                    })
                })
                .schedule(&self.policy)?
                .await??;
                req.session.mtp.set_ready_len(pending.start_pos + rows)?;
            }
        }

        // Packed prefill over all requests in one GPU pass, capturing hidden.
        // MTP alignment is checked after the pending-extend flush: a continued
        // turn legitimately starts with mtp.ready lagging kv.ready.
        let mut prompt_starts = Vec::with_capacity(b);
        let mut prompt_ends = Vec::with_capacity(b);
        let mut packed_prefill_ids = Vec::new();
        for (i, req) in requests.iter().enumerate() {
            let ps = req.kv.ready_len();
            let pe = req.history.len();
            ensure!(
                req.session.mtp.ready_len() == ps,
                "request {i}: MTP ready_len differs from main ready_len after flush"
            );
            prompt_starts.push(ps);
            prompt_ends.push(pe);
            packed_prefill_ids.extend_from_slice(&req.history[ps..pe]);
        }
        let packed_prefill_ids = Arc::new(packed_prefill_ids);
        let (rb_tokens, prefill_hidden) = with_context(|exec| {
            value((|| -> Result<_> {
                {
                    let mut appends: Vec<_> = requests
                        .iter_mut()
                        .map(|req| {
                            let count = req.history.len() - req.kv.ready_len();
                            (&mut *req.kv, count)
                        })
                        .collect();
                    KVContext::prepare_append_batch(&mut appends, exec)?;
                }
                let mut views = Vec::with_capacity(b);
                for req in requests.iter_mut() {
                    views.push(req.kv.execution_view(req.history.as_slice(), exec)?);
                }
                let (_logits, tokens, hidden) = unsafe {
                    let ids = self.uploads.upload(
                        packed_prefill_ids.clone(),
                        &[packed_prefill_ids.len()],
                        exec,
                    )?;
                    self.compute_packed(
                        &ids,
                        &mut views,
                        None,
                        HeadMode::LastLogitsAllHidden,
                        exec,
                    )?
                };
                let rb_t = unsafe { self.enqueue_token_readback(tokens, exec)? };
                Ok((rb_t, hidden.unwrap()))
            })())
        })
        .schedule(&self.policy)?
        .await??;
        for req in requests.iter_mut() {
            req.kv.commit_append()?;
        }
        let first_tokens = validate_checked_tokens(rb_tokens.as_slice(), vocab_size)?;

        let mut outputs = Vec::with_capacity(b);
        let mut active = Vec::new();
        for (i, req) in requests.iter_mut().enumerate() {
            let tok = first_tokens[i];
            req.history.push(tok);
            let eos = self.is_eos(tok);
            let continues = !eos && req.budget > 1;
            if continues {
                active.push(i);
            }
            outputs.push(SpeculativeStepOutput {
                emitted: vec![tok],
                finished_by_eos: eos,
                continues,
            });
        }

        // Initial MTP draft_extend for continuing requests; hidden rows go to
        // the runner buffer at each request's slot.
        if !active.is_empty() {
            let mut ext_ids = Vec::new();
            let mut row_req = Vec::new();
            let mut row_pos = Vec::new();
            let mut last_idx = Vec::with_capacity(active.len());
            for (slot, &r) in active.iter().enumerate() {
                let ps = prompt_starts[r];
                let pe = prompt_ends[r];
                ext_ids.extend_from_slice(&requests[r].history[ps + 1..pe + 1]);
                for p in ps..pe {
                    row_req.push(slot as i32);
                    row_pos.push(p as i32);
                }
                last_idx.push((ext_ids.len() - 1) as i32);
            }
            let ext_ids_arc = Arc::new(ext_ids);
            let ext_rows = ext_ids_arc.len();
            let mut prefill_row_offsets = Vec::with_capacity(b + 1);
            prefill_row_offsets.push(0usize);
            for i in 0..b {
                prefill_row_offsets.push(prefill_row_offsets[i] + prompt_ends[i] - prompt_starts[i]);
            }
            let ext_src_rows: Option<Vec<i32>> = if active.len() == b {
                None
            } else {
                let mut rows_idx = Vec::with_capacity(ext_rows);
                for &r in &active {
                    let src_row = prefill_row_offsets[r];
                    let count = prefill_row_offsets[r + 1] - src_row;
                    for off in 0..count {
                        rows_idx.push((src_row + off) as i32);
                    }
                }
                Some(rows_idx)
            };

            let (rb_t, out_h) = with_context(|exec| {
                value((|| -> Result<_> {
                    let mut mtp_refs: Vec<&mut MtpState<T>> = requests
                        .iter_mut()
                        .enumerate()
                        .filter(|(i, _)| active.contains(i))
                        .map(|(_, req)| &mut req.session.mtp)
                        .collect();
                    let tag = ((if ext_src_rows.is_some() { 2u32 } else { 1u32 }) << 16)
                        | (mtp_refs.len() as u32);
                    let out = unsafe {
                        let mut scratch = self.mtp_workspaces.acquire_tagged(ext_rows, tag, exec)?;
                        let ids = self.uploads.upload(ext_ids_arc.clone(), &[ext_rows], exec)?;
                        exec.retain(prefill_hidden.into_shared_alias())?;
                        self.compute_mtp_packed(
                            &ids,
                            &prefill_hidden,
                            ext_src_rows.as_deref(),
                            &mut mtp_refs,
                            &row_req,
                            &row_pos,
                            &last_idx,
                            &mut scratch,
                            exec,
                        )?
                    };
                    let rt = unsafe { self.enqueue_token_readback(out.token, exec)? };
                    Ok((rt, out.hidden))
                })())
            })
            .schedule(&self.policy)?
            .await??;
            let draft_1 = validate_checked_tokens(rb_t.as_slice(), vocab_size)?;
            let slots: Vec<usize> = active.iter().map(|&r| requests[r].hidden_slot).collect();
            scatter_hidden_rows(self, hidden_buf, &out_h, &slots, h).await?;
            for (slot, &r) in active.iter().enumerate() {
                requests[r].session.mtp.set_ready_len(prompt_ends[r])?;
                requests[r].session.step_next_draft = Some(draft_1[slot]);
            }
        }

        // Stash deferred extends for requests stopped at the first token.
        let stopped: Vec<usize> = (0..b).filter(|i| !outputs[*i].continues).collect();
        if !stopped.is_empty() {
            let gathers = with_context(|exec| {
                value(unsafe {
                    (|| -> Result<_> {
                        let mut outs = Vec::with_capacity(stopped.len());
                        for &r in &stopped {
                            let n = prompt_ends[r] - prompt_starts[r];
                            let mut out = api::zeros::<T>(&[n, h]).execute(exec)?;
                            let idx_t = self.i32_uploads.upload_iter(
                                (prefill_row_offsets_for(&prompt_starts, &prompt_ends, r))
                                    .map(|i| i as i32),
                                exec,
                            )?;
                            exec.retain(prefill_hidden.into_shared_alias())?;
                            kernels::gather_rows(
                                (&mut out).partition([1, POINTWISE_COLUMNS]),
                                &prefill_hidden,
                                &idx_t,
                            )
                            .generics(vec![T::DTYPE.to_string()])
                            .execute(exec)?;
                            outs.push(Arc::new(out));
                        }
                        Ok(outs)
                    })()
                })
            })
            .schedule(&self.policy)?
            .await??;
            for (&r, hidden) in stopped.iter().zip(gathers) {
                let ps = prompt_starts[r];
                let pe = prompt_ends[r];
                requests[r].session.pending_mtp_extend = Some(PendingMtpExtend {
                    start_pos: ps,
                    ids: requests[r].history[ps + 1..pe + 1].to_vec(),
                    hidden,
                });
            }
        }
        drop(prefill_hidden);
        Ok(outputs)
    }

    /// One draft -> verify -> accept round for decode-ready requests
    /// (`history.len() == kv.ready_len() + 1`, MTP aligned, `step_next_draft`
    /// set by the prefill step or the previous round).
    pub async fn speculative_decode_round_pooled(
        &self,
        requests: &mut [SpeculativeStepRequest<'_, T>],
        hidden_buf: &Tensor<T>,
        config: SpeculativeConfig,
    ) -> Result<Vec<SpeculativeStepOutput>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(self.mtp.is_some(), "MTP weights are not loaded");
        config.validate()?;
        let b = requests.len();
        let h = self.local_config.text_config.hidden_size;
        let first_pool = requests[0].kv.pool().clone();
        for (i, req) in requests.iter().enumerate() {
            ensure!(
                Arc::ptr_eq(&first_pool, req.kv.pool()),
                "step round request {i} belongs to a different KV pool"
            );
            ensure!(req.budget > 0 && !req.history.is_empty(), "request {i}: empty budget/history");
            ensure!(
                !req.kv.is_pending() && req.history.len() == req.kv.ready_len() + 1,
                "request {i}: expected decode-ready context (history = kv.ready + 1)"
            );
            ensure!(
                req.session.mtp.ready_len() == req.kv.ready_len(),
                "request {i}: MTP ready_len differs from main ready_len"
            );
            ensure!(
                req.session.step_next_draft.is_some(),
                "request {i}: missing step draft state (prefill step required first)"
            );
            ensure!(
                config.num_draft_steps + 1 <= req.session.gdn_snapshots.max_steps(),
                "request {i}: GDN snapshot capacity too small for K={}",
                config.num_draft_steps
            );
            ensure!(
                req.history.len() + config.num_draft_steps <= req.kv.max_seq_len()
                    && req.history.len() + config.num_draft_steps <= req.session.mtp.max_seq_len(),
                "request {i}: sequence capacity insufficient for verify draft headroom"
            );
            ensure!(
                hidden_buf.size() > req.hidden_slot * h,
                "request {i}: hidden slot out of bounds"
            );
        }

        let slots: Vec<usize> = requests.iter().map(|req| req.hidden_slot).collect();
        let next_draft_1: Vec<u32> = requests
            .iter_mut()
            .map(|req| req.session.step_next_draft.take().expect("validated above"))
            .collect();
        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); b];
        let mut finished_by_eos = vec![false; b];
        let mut stats_vec: Vec<SpeculativeStats> = (0..b)
            .map(|i| SpeculativeStats {
                num_draft_steps: config.num_draft_steps,
                gdn_snapshot_bytes: requests[i].session.gdn_snapshots.byte_len(),
                mtp_kv_bytes: requests[i].session.mtp.byte_len(),
                ..Default::default()
            })
            .collect();
        let mut concrete: Vec<SpeculativeRequest<'_, T>> = requests
            .iter_mut()
            .map(|req| SpeculativeRequest {
                kv: req.kv,
                session: req.session,
                history: req.history,
                max_new_tokens: req.budget,
            })
            .collect();
        let cur_hidden = gather_hidden_rows(self, hidden_buf, &slots, h).await?;
        let outcome = packed_speculative_round(
            self,
            PackedRoundInput {
                requests: &mut concrete,
                active: (0..b).collect(),
                generated: &mut generated,
                finished_by_eos: &mut finished_by_eos,
                stats_vec: &mut stats_vec,
                next_draft_1,
                cur_mtp_hidden: Some(cur_hidden),
                config,
            },
        )
        .await?;
        for (r, pending) in outcome.pending_extends {
            requests[r].session.pending_mtp_extend = Some(pending);
        }
        if let Some(next_hidden) = outcome.next_hidden {
            let cont_slots: Vec<usize> = outcome
                .next_active
                .iter()
                .map(|&r| requests[r].hidden_slot)
                .collect();
            scatter_hidden_rows(self, hidden_buf, &next_hidden, &cont_slots, h).await?;
            for (slot, &r) in outcome.next_active.iter().enumerate() {
                requests[r].session.step_next_draft = Some(outcome.next_draft_1[slot]);
            }
        }
        Ok((0..b)
            .map(|r| SpeculativeStepOutput {
                emitted: std::mem::take(&mut generated[r]),
                finished_by_eos: finished_by_eos[r],
                continues: outcome.next_active.contains(&r),
            })
            .collect())
    }
}

fn prefill_row_offsets_for(starts: &[usize], ends: &[usize], r: usize) -> std::ops::Range<usize> {
    let base: usize = (0..r).map(|i| ends[i] - starts[i]).sum();
    base..base + (ends[r] - starts[r])
}

use crate::runner::model::speculative::{
    SpeculativeModel, SpeculativeSessionHandle, SpeculativeStepOutput as TraitStepOutput,
    SpeculativeStepRequest as TraitStepRequest,
};
use futures::future::BoxFuture;

fn map_step_output(output: SpeculativeStepOutput) -> TraitStepOutput {
    TraitStepOutput {
        emitted: output.emitted,
        finished_by_eos: output.finished_by_eos,
        continues: output.continues,
    }
}

fn step_config(draft_steps: usize) -> SpeculativeConfig {
    SpeculativeConfig {
        num_draft_steps: draft_steps,
    }
}

impl<T: WeightElement + ElementType + 'static> SpeculativeModel<Qwen3_5StatePool<T>>
    for Qwen3_5Engine<T>
{
    fn hidden_size(&self) -> usize {
        self.speculative_hidden_size()
    }

    fn alloc_hidden_buffer(
        self: Arc<Self>,
        rows: usize,
    ) -> BoxFuture<'static, Result<Tensor<T>, ModelError>> {
        Box::pin(async move {
            let h = self.speculative_hidden_size();
            let inner = with_context(move |exec| {
                value(unsafe {
                    (|| -> anyhow::Result<_> { Ok(api::zeros::<T>(&[rows, h]).execute(exec)?) })()
                })
            })
            .schedule(&self.policy)
            .map_err(|error| ModelError::Execution(error.to_string()))?
            .await
            .map_err(|error| ModelError::Execution(error.to_string()))?;
            Ok(inner?)
        })
    }

    fn new_session(
        self: Arc<Self>,
        max_seq_len: usize,
        draft_steps: usize,
    ) -> BoxFuture<'static, Result<SpeculativeSessionHandle, ModelError>> {
        Box::pin(async move {
            let session = self
                .new_speculative_session(max_seq_len, step_config(draft_steps))
                .await
                .map_err(|error| ModelError::Execution(format!("{error:#}")))?;
            Ok(SpeculativeSessionHandle::new(session))
        })
    }

    fn prefill_step<'a>(
        &'a self,
        mut requests: Vec<TraitStepRequest<'a, Qwen3_5StatePool<T>>>,
        hidden_buf: &'a Tensor<T>,
        draft_steps: usize,
    ) -> BoxFuture<'a, Result<Vec<TraitStepOutput>, ModelError>> {
        Box::pin(async move {
            let mut concrete = Vec::with_capacity(requests.len());
            for req in requests.iter_mut() {
                let session = req
                    .session
                    .downcast_mut::<SpeculativeSession<T>>()
                    .ok_or_else(|| {
                        ModelError::Execution("speculative session type mismatch".into())
                    })?;
                concrete.push(SpeculativeStepRequest {
                    kv: &mut *req.kv,
                    session,
                    history: &mut *req.history,
                    budget: req.budget,
                    hidden_slot: req.hidden_slot,
                });
            }
            let outputs = self
                .speculative_prefill_step_pooled(&mut concrete, hidden_buf, step_config(draft_steps))
                .await
                .map_err(|error| ModelError::Execution(format!("{error:#}")))?;
            Ok(outputs.into_iter().map(map_step_output).collect())
        })
    }

    fn decode_round<'a>(
        &'a self,
        mut requests: Vec<TraitStepRequest<'a, Qwen3_5StatePool<T>>>,
        hidden_buf: &'a Tensor<T>,
        draft_steps: usize,
    ) -> BoxFuture<'a, Result<Vec<TraitStepOutput>, ModelError>> {
        Box::pin(async move {
            let mut concrete = Vec::with_capacity(requests.len());
            for req in requests.iter_mut() {
                let session = req
                    .session
                    .downcast_mut::<SpeculativeSession<T>>()
                    .ok_or_else(|| {
                        ModelError::Execution("speculative session type mismatch".into())
                    })?;
                concrete.push(SpeculativeStepRequest {
                    kv: &mut *req.kv,
                    session,
                    history: &mut *req.history,
                    budget: req.budget,
                    hidden_slot: req.hidden_slot,
                });
            }
            let outputs = self
                .speculative_decode_round_pooled(&mut concrete, hidden_buf, step_config(draft_steps))
                .await
                .map_err(|error| ModelError::Execution(format!("{error:#}")))?;
            Ok(outputs.into_iter().map(map_step_output).collect())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::model::speculative::{
        SpeculativeModel, SpeculativeSessionHandle, SpeculativeStepOutput,
        SpeculativeStepRequest as TraitStepRequest,
    };
    use crate::runner::kv_pool::KVPool;
    use crate::runner::model::{CausalModel, ModelInput, NextToken};
    use crate::runner::model_runner::RunnerBuilder;
    use crate::runner::GPU_TEST_LOCK;
    use crate::scheduler::Scheduler;
    use crate::types::{SamplingConfig, SessionRequest};
    use cuda_async::scheduling_policies::SchedulingPolicy;
    use futures::StreamExt;
    use std::path::PathBuf;
    use tokio_util::sync::CancellationToken;

    fn fixture() -> Option<PathBuf> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/qwen3_5/tiny_mtp");
        dir.join("model.safetensors").exists().then_some(dir)
    }

    /// Drive the stepwise API to completion for one request, returning generated tokens.
    async fn stepwise_generate(
        engine: &Qwen3_5Engine<bf16>,
        hidden: &Tensor<bf16>,
        slot: usize,
        kv: &mut KVContext<Qwen3_5StatePool<bf16>>,
        session: &mut SpeculativeSession<bf16>,
        history: &mut Vec<u32>,
        budget: usize,
        k: usize,
    ) -> Result<Vec<u32>> {
        let cfg = step_config(k);
        let mut generated = Vec::new();
        let mut remaining = budget;
        let mut req = SpeculativeStepRequest {
            kv,
            session,
            history,
            budget: remaining,
            hidden_slot: slot,
        };
        let out = engine
            .speculative_prefill_step_pooled(std::slice::from_mut(&mut req), hidden, cfg)
            .await?
            .pop()
            .unwrap();
        generated.extend_from_slice(&out.emitted);
        remaining -= out.emitted.len();
        let mut continues = out.continues;
        while continues && remaining > 0 {
            let mut req = SpeculativeStepRequest {
                kv,
                session,
                history,
                budget: remaining,
                hidden_slot: slot,
            };
            let out = engine
                .speculative_decode_round_pooled(std::slice::from_mut(&mut req), hidden, cfg)
                .await?
                .pop()
                .unwrap();
            generated.extend_from_slice(&out.emitted);
            remaining -= out.emitted.len();
            continues = out.continues;
        }
        Ok(generated)
    }

    async fn greedy_baseline(
        engine: &Qwen3_5Engine<bf16>,
        pool: &Arc<Qwen3_5StatePool<bf16>>,
        policy: &Arc<dyn SchedulingPolicy>,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>> {
        let mut kv = KVContext::new(pool.clone())?;
        let mut history = prompt.to_vec();
        let mut generated = Vec::new();
        for _ in 0..max_new_tokens {
            let mut out = engine
                .forward(
                    &mut [ModelInput {
                        token_ids: history.as_slice().into(),
                        kv: &mut kv,
                    }],
                    policy.clone(),
                )
                .await;
            let tok = out.pop().unwrap()?.read().await?;
            generated.push(tok);
            history.push(tok);
            if engine.is_eos(tok) {
                break;
            }
        }
        kv.release();
        Ok(generated)
    }

    /// Stepwise prefill + decode rounds must match the closed-loop W14 API and
    /// the plain greedy baseline token-for-token, across K and budgets.
    #[tokio::test]
    async fn stepwise_matches_closed_loop_and_greedy_across_k_and_budgets() -> Result<()> {
        let _gpu = GPU_TEST_LOCK.lock().await;
        let Some(dir) = fixture() else {
            eprintln!("skipping stepwise parity test (tiny_mtp fixture not generated)");
            return Ok(());
        };
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(&dir, &policy).await?;
        let mut pool_cfg = engine.kv_pool_config(64)?;
        pool_cfg.max_rows = 4;
        pool_cfg.num_slots = 64 * 4;
        let pool = Qwen3_5StatePool::new(&engine, pool_cfg, &policy).await?;
        let initial = pool.metrics();
        let h = engine.speculative_hidden_size();
        let hidden = api::zeros::<bf16>(&[4, h]).schedule(&policy)?.await?;

        let prompt = [1u32, 7, 9, 3, 12];
        for budget in [1usize, 2, 7, 10] {
            let baseline = greedy_baseline(&engine, &pool, &policy, &prompt, budget).await?;
            for k in [1usize, 2, 3] {
                let cfg = step_config(k);
                // Closed-loop reference.
                let mut kv = KVContext::new(pool.clone())?;
                let mut session = engine.new_speculative_session(64, cfg).await?;
                let mut history = prompt.to_vec();
                let closed = engine
                    .generate_speculative_pooled(&mut kv, &mut session, &mut history, budget, cfg, None)
                    .await?;
                assert_eq!(closed.tokens, baseline, "closed loop K={k} budget={budget}");
                kv.release();
                // Stepwise path.
                let mut kv = KVContext::new(pool.clone())?;
                let mut session = engine.new_speculative_session(64, cfg).await?;
                let mut history = prompt.to_vec();
                let stepped =
                    stepwise_generate(&engine, &hidden, 0, &mut kv, &mut session, &mut history, budget, k)
                        .await?;
                assert_eq!(stepped, baseline, "stepwise K={k} budget={budget}");
                assert_eq!(kv.ready_len(), history.len() - 1);
                kv.release();
                assert_eq!(pool.metrics(), initial, "KV leak K={k} budget={budget}");
            }
        }
        Ok(())
    }

    /// Multi-turn continuation on one session: turn 2 must flush the deferred
    /// MTP extend and stay greedy-exact, matching the closed-loop two-turn path.
    #[tokio::test]
    async fn stepwise_multi_turn_matches_closed_loop() -> Result<()> {
        let _gpu = GPU_TEST_LOCK.lock().await;
        let Some(dir) = fixture() else {
            eprintln!("skipping stepwise multi-turn test (fixture not generated)");
            return Ok(());
        };
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(&dir, &policy).await?;
        let mut pool_cfg = engine.kv_pool_config(64)?;
        pool_cfg.max_rows = 2;
        pool_cfg.num_slots = 64 * 2;
        let pool = Qwen3_5StatePool::new(&engine, pool_cfg, &policy).await?;
        let initial = pool.metrics();
        let h = engine.speculative_hidden_size();
        let hidden = api::zeros::<bf16>(&[2, h]).schedule(&policy)?.await?;
        let cfg = step_config(3);
        let prompt = [2u32, 5, 8];
        let delta = [4u32, 6, 1];

        // Closed-loop two turns.
        let mut kv_a = KVContext::new(pool.clone())?;
        let mut session_a = engine.new_speculative_session(64, cfg).await?;
        let mut history_a = prompt.to_vec();
        let turn1_a = engine
            .generate_speculative_pooled(&mut kv_a, &mut session_a, &mut history_a, 5, cfg, None)
            .await?;
        history_a.extend_from_slice(&delta);
        let turn2_a = engine
            .generate_speculative_pooled(&mut kv_a, &mut session_a, &mut history_a, 5, cfg, None)
            .await?;
        kv_a.release();

        // Stepwise two turns.
        let mut kv_b = KVContext::new(pool.clone())?;
        let mut session_b = engine.new_speculative_session(64, cfg).await?;
        let mut history_b = prompt.to_vec();
        let turn1_b =
            stepwise_generate(&engine, &hidden, 1, &mut kv_b, &mut session_b, &mut history_b, 5, 3)
                .await?;
        assert_eq!(turn1_b, turn1_a.tokens);
        history_b.extend_from_slice(&delta);
        let turn2_b =
            stepwise_generate(&engine, &hidden, 1, &mut kv_b, &mut session_b, &mut history_b, 5, 3)
                .await?;
        assert_eq!(turn2_b, turn2_a.tokens);
        kv_b.release();
        assert_eq!(pool.metrics(), initial);
        Ok(())
    }

    /// Ragged packed cohort through the stepwise API (shared prefill, shrinking
    /// decode cohorts) must match per-request closed-loop outputs.
    #[tokio::test]
    async fn stepwise_packed_cohort_matches_single_requests() -> Result<()> {
        let _gpu = GPU_TEST_LOCK.lock().await;
        let Some(dir) = fixture() else {
            eprintln!("skipping stepwise packed test (fixture not generated)");
            return Ok(());
        };
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(&dir, &policy).await?;
        let mut pool_cfg = engine.kv_pool_config(64)?;
        pool_cfg.max_rows = 3;
        pool_cfg.num_slots = 64 * 3;
        let pool = Qwen3_5StatePool::new(&engine, pool_cfg, &policy).await?;
        let initial = pool.metrics();
        let h = engine.speculative_hidden_size();
        let hidden = api::zeros::<bf16>(&[3, h]).schedule(&policy)?.await?;
        let cfg = step_config(3);
        let prompts: [&[u32]; 3] = [&[1, 7, 9], &[3, 12, 5, 8], &[2, 4]];
        let budgets = [8usize, 5, 10];

        // Per-request closed-loop references.
        let mut expected = Vec::new();
        for (prompt, budget) in prompts.iter().zip(budgets) {
            let mut kv = KVContext::new(pool.clone())?;
            let mut session = engine.new_speculative_session(64, cfg).await?;
            let mut history = prompt.to_vec();
            let out = engine
                .generate_speculative_pooled(&mut kv, &mut session, &mut history, budget, cfg, None)
                .await?;
            expected.push(out.tokens);
            kv.release();
        }

        // Stepwise packed cohort.
        let mut kvs: Vec<_> = (0..3)
            .map(|_| KVContext::new(pool.clone()))
            .collect::<Result<_, _>>()?;
        let mut sessions = Vec::new();
        for _ in 0..3 {
            sessions.push(engine.new_speculative_session(64, cfg).await?);
        }
        let mut histories: Vec<Vec<u32>> = prompts.iter().map(|p| p.to_vec()).collect();
        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); 3];
        let mut remaining = budgets.to_vec();
        let mut active: Vec<usize> = (0..3).collect();
        {
            let mut reqs: Vec<SpeculativeStepRequest<'_, bf16>> = Vec::new();
            for (i, ((kv, session), history)) in kvs
                .iter_mut()
                .zip(sessions.iter_mut())
                .zip(histories.iter_mut())
                .enumerate()
            {
                if !active.contains(&i) {
                    continue;
                }
                reqs.push(SpeculativeStepRequest {
                    kv,
                    session,
                    history,
                    budget: remaining[i],
                    hidden_slot: i,
                });
            }
            let outs = engine
                .speculative_prefill_step_pooled(&mut reqs, &hidden, cfg)
                .await?;
            let mut next_active = Vec::new();
            for (i, out) in active.iter().zip(outs) {
                generated[*i].extend_from_slice(&out.emitted);
                remaining[*i] -= out.emitted.len();
                if out.continues && remaining[*i] > 0 {
                    next_active.push(*i);
                }
            }
            active = next_active;
        }
        while !active.is_empty() {
            let mut reqs: Vec<SpeculativeStepRequest<'_, bf16>> = Vec::new();
            for (i, ((kv, session), history)) in kvs
                .iter_mut()
                .zip(sessions.iter_mut())
                .zip(histories.iter_mut())
                .enumerate()
            {
                if !active.contains(&i) {
                    continue;
                }
                reqs.push(SpeculativeStepRequest {
                    kv,
                    session,
                    history,
                    budget: remaining[i],
                    hidden_slot: i,
                });
            }
            let outs = engine
                .speculative_decode_round_pooled(&mut reqs, &hidden, cfg)
                .await?;
            let mut next_active = Vec::new();
            for (i, out) in active.iter().zip(outs) {
                generated[*i].extend_from_slice(&out.emitted);
                remaining[*i] -= out.emitted.len();
                if out.continues && remaining[*i] > 0 {
                    next_active.push(*i);
                }
            }
            active = next_active;
        }
        for i in 0..3 {
            assert_eq!(generated[i], expected[i], "packed stepwise request {i}");
        }
        for kv in kvs {
            kv.release();
        }
        assert_eq!(pool.metrics(), initial);
        Ok(())
    }

    /// Arc wrapper so one engine serves both CausalModel and SpeculativeModel.
    struct SharedModel(Arc<Qwen3_5Engine<bf16>>);

    impl CausalModel<Qwen3_5StatePool<bf16>> for SharedModel {
        fn tokenizer(&self) -> &tokenizers::Tokenizer {
            self.0.tokenizer()
        }
        fn validate_input(&self, ids: &[u32]) -> Result<(), ModelError> {
            self.0.validate_input(ids)
        }
        fn is_eos(&self, token: u32) -> bool {
            self.0.is_eos(token)
        }
        async fn forward(
            &self,
            batch: &mut [ModelInput<'_, Qwen3_5StatePool<bf16>>],
            policy: Arc<dyn SchedulingPolicy>,
        ) -> Vec<Result<NextToken, ModelError>> {
            self.0.forward(batch, policy).await
        }
    }

    impl SpeculativeModel<Qwen3_5StatePool<bf16>> for SharedModel {
        fn hidden_size(&self) -> usize {
            self.0.speculative_hidden_size()
        }
        fn alloc_hidden_buffer(
            self: Arc<Self>,
            rows: usize,
        ) -> futures::future::BoxFuture<'static, Result<Tensor<bf16>, ModelError>> {
            self.0.clone().alloc_hidden_buffer(rows)
        }
        fn new_session(
            self: Arc<Self>,
            max_seq_len: usize,
            draft_steps: usize,
        ) -> futures::future::BoxFuture<'static, Result<SpeculativeSessionHandle, ModelError>>
        {
            self.0.clone().new_session(max_seq_len, draft_steps)
        }
        fn prefill_step<'a>(
            &'a self,
            requests: Vec<TraitStepRequest<'a, Qwen3_5StatePool<bf16>>>,
            hidden_buf: &'a Tensor<bf16>,
            draft_steps: usize,
        ) -> futures::future::BoxFuture<'a, Result<Vec<SpeculativeStepOutput>, ModelError>>
        {
            self.0.prefill_step(requests, hidden_buf, draft_steps)
        }
        fn decode_round<'a>(
            &'a self,
            requests: Vec<TraitStepRequest<'a, Qwen3_5StatePool<bf16>>>,
            hidden_buf: &'a Tensor<bf16>,
            draft_steps: usize,
        ) -> futures::future::BoxFuture<'a, Result<Vec<SpeculativeStepOutput>, ModelError>>
        {
            self.0.decode_round(requests, hidden_buf, draft_steps)
        }
    }

    /// End-to-end serving path: Scheduler + ModelRunner with speculation enabled
    /// must stream the same text as plain greedy decoding, handle concurrent
    /// requests, and release all KV after cancellation.
    #[tokio::test]
    async fn runner_speculative_serving_matches_greedy_and_cleans_up() -> Result<()> {
        let _gpu = GPU_TEST_LOCK.lock().await;
        let Some(dir) = fixture() else {
            eprintln!("skipping runner speculative serving test (fixture not generated)");
            return Ok(());
        };
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Arc::new(Qwen3_5Engine::<bf16>::load_with_mtp(&dir, &policy).await?);
        let mut pool_cfg = engine.kv_pool_config(64)?;
        pool_cfg.max_rows = 4;
        pool_cfg.num_slots = 64 * 4;
        let pool = Qwen3_5StatePool::new(&engine, pool_cfg, &policy).await?;
        let initial = pool.metrics();

        let cancel = CancellationToken::new();
        let (cmd_tx, cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let (rep_tx, rep_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut runner = RunnerBuilder::default()
            .with_max_batch_tokens(std::num::NonZeroUsize::new(64).unwrap())
            .with_model_factory({
                let engine = engine.clone();
                move || async move { Ok(SharedModel(engine)) }
            })
            .with_pool_factory({
                let pool = pool.clone();
                move |_| async move { Ok(pool) }
            })
            .with_policy_factory({
                let policy = policy.clone();
                move || Ok(policy)
            })
            .build(cmd_rx, rep_tx)
            .await?;
        runner.enable_speculative(3, Arc::new(SharedModel(engine.clone())))?;
        let scheduler = Scheduler::new(cancel.child_token(), cmd_tx, rep_rx);
        let runner_task = tokio::spawn(runner.run(cancel.child_token()));

        let prompts = [
            "Write a short Rust function.",
            "Explain KV caching in one sentence.",
            "List three prime numbers.",
        ];
        let mut streams = Vec::new();
        for prompt in prompts {
            let mut req = SessionRequest::new(None, prompt.to_string());
            req.sampling = Some(SamplingConfig {
                max_new_tokens: Some(12),
                ..Default::default()
            });
            let (_id, stream) = scheduler.execute_stream_cancellable(req)?;
            streams.push(stream);
        }
        let mut texts = Vec::new();
        for stream in streams {
            futures::pin_mut!(stream);
            let mut text = String::new();
            while let Some(item) = stream.next().await {
                text.push_str(&item?.output);
            }
            texts.push(text);
        }
        // Greedy reference through the same tokenizer.
        for (prompt, text) in prompts.iter().zip(&texts) {
            let ids = engine.tokenizer().encode(*prompt, true).unwrap();
            let baseline = greedy_baseline(&engine, &pool, &policy, ids.get_ids(), 12).await?;
            let expected = engine.tokenizer().decode(&baseline, true).unwrap();
            assert_eq!(text, &expected, "serving text diverged for prompt: {prompt}");
        }
        assert_eq!(scheduler.in_flight_requests(), 0);
        assert_eq!(pool.metrics(), initial);

        // Cancellation mid-generation releases KV.
        let mut req = SessionRequest::new(None, "Tell me a very long story.".to_string());
        req.sampling = Some(SamplingConfig {
            max_new_tokens: Some(32),
            ..Default::default()
        });
        let (id, stream) = scheduler.execute_stream_cancellable(req)?;
        futures::pin_mut!(stream);
        let first = stream.next().await.unwrap()?;
        assert!(!first.output.is_empty());
        assert!(scheduler.cancel_request(id));
        let mut terminal = None;
        while let Some(item) = stream.next().await {
            if let Err(error) = item {
                terminal = Some(error);
                break;
            }
        }
        assert!(matches!(terminal, Some(crate::error::EngineError::Cancelled)));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while scheduler.in_flight_requests() != 0 || pool.metrics() != initial {
            assert!(std::time::Instant::now() < deadline, "speculative cancel cleanup leaked");
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        cancel.cancel();
        scheduler.wait_stopped().await;
        runner_task.await?;
        assert_eq!(pool.metrics(), initial);
        Ok(())
    }
}
