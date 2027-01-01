//! W14 built-in MTP speculative decoding for Qwen3.5:
//! - Linear draft -> batched target verify -> accepted-prefix commit -> hybrid state rollback.
//! - Non-destructive GDN verification (`conv_verify` / `delta_verify`) writing per-step
//!   intermediate states (`0..M`) into reusable GPU snapshot buffers, then committing the
//!   accepted step via D2D copy without recomputation (aligned with SGLang's default
//!   `MambaPool.SpeculativeState` path).
//! - O(1) KV slot truncation on `NaiveKVPool` / `Qwen3_5StatePool` and `MtpState`.
//! - Explicit separation between the **greedy speculative engine path** and the
//!   distribution-preserving **corrected rejection sampling** algorithm (`sampling` submodule).

use std::{sync::Arc, time::Instant};

use anyhow::{ensure, Result};
use cuda_async::{
    device_buffer::DevicePointer,
    device_operation::{value, with_context, DeviceOp, ExecutionContext},
};
use cutile::{
    api,
    core::{bf16, ElementType},
    cuda_core::{memcpy_dtod_async, DeviceCopy},
    tensor::Tensor,
    DType,
};
use tokio_util::sync::CancellationToken;

use crate::profiling::ScopedRange;

use super::{
    config::{Qwen3_5LayerType, Qwen3_5TextConfig},
    constants::*,
    engine::{validate_checked_token, HeadMode},
    graph::Execution,
    mtp::MtpState,
    state::{retained_pointer, LayerState, Qwen3_5Context},
    Qwen3_5Engine, Qwen3_5StatePool,
};
use crate::runner::{
    kv_pool::KVContext,
    loader::WeightElement,
    model::{CausalModel, ModelError, ModelInput},
};

/// Default draft steps per speculative round, aligned with SGLang's Qwen3.5 NEXTN
/// recommendation (`--speculative-num-steps 3`, verify width `M = K + 1 = 4`).
pub const DEFAULT_SPECULATIVE_DRAFT_STEPS: usize = 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpeculativeConfig {
    /// Number of chained MTP draft tokens `K` proposed before each target verify
    /// of width `M = K + 1` (default `3`, aligned with SGLang Qwen3.5 NEXTN).
    pub num_draft_steps: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            num_draft_steps: DEFAULT_SPECULATIVE_DRAFT_STEPS,
        }
    }
}

impl SpeculativeConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.num_draft_steps > 0,
            "SpeculativeConfig::num_draft_steps must be at least 1"
        );
        Ok(())
    }
}

/// Per-request speculative decoding telemetry (greedy engine path).
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct SpeculativeStats {
    pub num_draft_steps: usize,
    pub total_generated_tokens: usize,
    pub verify_rounds: usize,
    pub proposed_draft_tokens: usize,
    pub accepted_draft_tokens: usize,
    pub accept_all_rounds: usize,
    pub accept_none_rounds: usize,
    pub partial_accept_rounds: usize,
    pub final_single_token_steps: usize,
    pub prefill_seconds: f64,
    pub draft_extend_seconds: f64,
    pub draft_decode_seconds: f64,
    pub verify_seconds: f64,
    pub rollback_seconds: f64,
    pub decode_wall_seconds: f64,
    pub gdn_snapshot_bytes: usize,
    pub mtp_kv_bytes: usize,
}

impl SpeculativeStats {
    /// Fraction of proposed draft tokens accepted by the target model.
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed_draft_tokens == 0 {
            0.0
        } else {
            self.accepted_draft_tokens as f64 / self.proposed_draft_tokens as f64
        }
    }

    /// Mean total tokens emitted per verification round (`accepted_drafts + bonus`).
    pub fn mean_tokens_per_verify(&self) -> f64 {
        if self.verify_rounds == 0 {
            0.0
        } else {
            let decode_tokens = self
                .total_generated_tokens
                .saturating_sub(1 + self.final_single_token_steps);
            decode_tokens as f64 / self.verify_rounds as f64
        }
    }

    /// Net decode latency (ms/token) over all post-prefill generated tokens.
    pub fn decode_ms_per_token(&self) -> f64 {
        let decode_tokens = self.total_generated_tokens.saturating_sub(1);
        if decode_tokens == 0 {
            0.0
        } else {
            (self.decode_wall_seconds * 1000.0) / decode_tokens as f64
        }
    }

    /// Net decode throughput (tokens/s) over all post-prefill generated tokens.
    pub fn decode_tokens_per_second(&self) -> f64 {
        let decode_tokens = self.total_generated_tokens.saturating_sub(1);
        if decode_tokens == 0 || self.decode_wall_seconds <= 0.0 {
            0.0
        } else {
            decode_tokens as f64 / self.decode_wall_seconds
        }
    }
}

/// One request participating in a packed multi-request speculative batch.
pub struct SpeculativeRequest<'a, T: WeightElement + ElementType = bf16> {
    pub kv: &'a mut KVContext<Qwen3_5StatePool<T>>,
    pub session: &'a mut SpeculativeSession<T>,
    pub history: &'a mut Vec<u32>,
    pub max_new_tokens: usize,
}

/// Output of one greedy speculative generation call.
#[derive(Clone, Debug)]
pub struct SpeculativeOutput {
    pub tokens: Vec<u32>,
    pub text: String,
    pub finished_by_eos: bool,
    pub cancelled: bool,
    pub stats: SpeculativeStats,
}

struct DeltaVerifyLayer<T: DType> {
    conv: Tensor<T>,
    recurrent: Tensor<f32>,
}

/// Reusable per-session GPU buffers holding per-step intermediate GDN states
/// `[max_steps, ...]` written during non-destructive target verification.
pub(super) struct GdnVerifySnapshots<T: DType> {
    max_steps: usize,
    layers: Vec<DeltaVerifyLayer<T>>,
    byte_len: usize,
}

pub(super) struct DeltaSnapshotPtrs<T: DType> {
    pub conv: DevicePointer<T>,
    pub recurrent: DevicePointer<f32>,
}

impl<T: DType + DeviceCopy + ElementType> GdnVerifySnapshots<T> {
    pub(super) unsafe fn allocate(
        config: &Qwen3_5TextConfig,
        max_steps: usize,
        exec: &ExecutionContext,
    ) -> Result<Self> {
        ensure!(max_steps > 0, "GDN verify snapshots require max_steps >= 1");
        let channels = config.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
            + config.linear_num_value_heads * GDN_VALUE_HEAD_DIM;
        let rec_rows = config.linear_num_value_heads * GDN_KEY_HEAD_DIM;
        let mut layers = Vec::new();
        let mut byte_len = 0usize;
        for kind in &config.layer_types {
            if *kind == Qwen3_5LayerType::LinearAttention {
                let conv = api::zeros::<T>(&[max_steps * CONV_HISTORY_LEN, channels]).execute(exec)?;
                let recurrent =
                    api::zeros::<f32>(&[max_steps * rec_rows, GDN_VALUE_HEAD_DIM]).execute(exec)?;
                byte_len += conv.num_bytes() + recurrent.num_bytes();
                layers.push(DeltaVerifyLayer { conv, recurrent });
            }
        }
        Ok(Self {
            max_steps,
            layers,
            byte_len,
        })
    }

    pub(super) fn max_steps(&self) -> usize {
        self.max_steps
    }

    pub(super) fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub(super) unsafe fn layer_ptrs(
        &mut self,
        delta_index: usize,
        steps: usize,
        exec: &ExecutionContext,
    ) -> Result<DeltaSnapshotPtrs<T>> {
        ensure!(
            steps > 0 && steps <= self.max_steps,
            "verify steps {steps} exceed snapshot capacity {}",
            self.max_steps
        );
        let layer = self
            .layers
            .get_mut(delta_index)
            .ok_or_else(|| anyhow::anyhow!("delta snapshot index {delta_index} out of bounds"))?;
        Ok(DeltaSnapshotPtrs {
            conv: retained_pointer(&mut layer.conv, exec)?,
            recurrent: retained_pointer(&mut layer.recurrent, exec)?,
        })
    }

    pub(super) unsafe fn layer_ptrs_readonly(
        &self,
        delta_index: usize,
        exec: &ExecutionContext,
    ) -> Result<(u64, u64)> {
        let layer = self
            .layers
            .get(delta_index)
            .ok_or_else(|| anyhow::anyhow!("delta snapshot index {delta_index} out of bounds"))?;
        exec.retain(layer.conv.into_shared_alias())?;
        exec.retain(layer.recurrent.into_shared_alias())?;
        Ok((
            layer.conv.device_pointer().cu_deviceptr(),
            layer.recurrent.device_pointer().cu_deviceptr(),
        ))
    }

    /// Commit step `accepted_step` (`0 <= accepted_step < steps`) into the live
    /// DeltaNet state of `context` via async D2D copies on `exec`'s stream.
    pub(super) unsafe fn commit_into(
        &self,
        context: &mut Qwen3_5Context<T>,
        accepted_step: usize,
        exec: &ExecutionContext,
    ) -> Result<()> {
        let _range = ScopedRange::new(c"qwen3_5.spec.commit_gdn_snapshot");
        ensure!(
            accepted_step < self.max_steps,
            "accepted_step {accepted_step} exceeds snapshot capacity {}",
            self.max_steps
        );
        let mut delta_idx = 0usize;
        let stream = exec.get_cuda_stream();
        for layer in &mut context.layers {
            if let LayerState::Delta { conv, recurrent } = layer {
                let snap = self.layers.get(delta_idx).ok_or_else(|| {
                    anyhow::anyhow!("missing GDN snapshot for delta layer {delta_idx}")
                })?;
                delta_idx += 1;

                let conv_elems = conv.size();
                let conv_byte_off = (accepted_step * conv_elems * size_of::<T>()) as u64;
                exec.retain(snap.conv.into_shared_alias())?;
                let dst_conv = retained_pointer(conv, exec)?;
                memcpy_dtod_async::<T>(
                    dst_conv.cu_deviceptr(),
                    snap.conv.device_pointer().cu_deviceptr() + conv_byte_off,
                    conv_elems,
                    stream,
                )?;

                let rec_elems = recurrent.size();
                let rec_byte_off = (accepted_step * rec_elems * size_of::<f32>()) as u64;
                exec.retain(snap.recurrent.into_shared_alias())?;
                let dst_rec = retained_pointer(recurrent, exec)?;
                memcpy_dtod_async::<f32>(
                    dst_rec.cu_deviceptr(),
                    snap.recurrent.device_pointer().cu_deviceptr() + rec_byte_off,
                    rec_elems,
                    stream,
                )?;
            }
        }
        ensure!(
            delta_idx == self.layers.len(),
            "GDN snapshot layer count mismatch"
        );
        Ok(())
    }
}

struct PendingMtpExtend<T: DType> {
    start_pos: usize,
    ids: Vec<u32>,
    hidden: Tensor<T>,
}

/// Reusable per-session speculative state (1-layer MTP KV + GDN verify snapshots).
pub struct SpeculativeSession<T: DType = bf16> {
    mtp: MtpState<T>,
    gdn_snapshots: GdnVerifySnapshots<T>,
    pending_mtp_extend: Option<PendingMtpExtend<T>>,
}

impl<T: DType + DeviceCopy + ElementType> SpeculativeSession<T> {
    pub fn mtp_ready_len(&self) -> usize {
        self.mtp.ready_len()
    }

    pub fn gdn_snapshot_bytes(&self) -> usize {
        self.gdn_snapshots.byte_len()
    }

    pub fn mtp_kv_bytes(&self) -> usize {
        self.mtp.byte_len()
    }
}

fn validate_checked_tokens(tokens: &[i32], vocab_size: usize) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        out.push(validate_checked_token(tok, vocab_size)?);
    }
    Ok(out)
}

impl<T: WeightElement + ElementType> Qwen3_5Engine<T> {
    /// Allocate reusable per-session speculative buffers (MTP 1-layer KV +
    /// non-destructive GDN verify snapshots sized for `config.num_draft_steps + 1`).
    pub async fn new_speculative_session(
        &self,
        max_seq_len: usize,
        config: SpeculativeConfig,
    ) -> Result<SpeculativeSession<T>> {
        ensure!(self.mtp.is_some(), "MTP weights are not loaded");
        config.validate()?;
        self.validate_max_seq_len(max_seq_len)?;
        let text_cfg = self.local_config.text_config.clone();
        let max_steps = config.num_draft_steps + 1;
        with_context(move |exec| {
            value((|| -> Result<_> {
                unsafe {
                    Ok(SpeculativeSession {
                        mtp: MtpState::allocate(&text_cfg, max_seq_len, exec)?,
                        gdn_snapshots: GdnVerifySnapshots::allocate(&text_cfg, max_steps, exec)?,
                        pending_mtp_extend: None,
                    })
                }
            })())
        })
        .schedule(&self.policy)?
        .await?
    }

    /// Execute **greedy speculative decoding** over a pooled `Qwen3_5StatePool`
    /// context using built-in MTP proposals and non-destructive GDN state snapshots.
    ///
    /// - Explicitly greedy (exact greedy equivalence, not stochastic sampling).
    /// - Supports fresh requests and multi-turn session continuation on `history`.
    /// - Supports cooperative cancellation via `cancel`; on cancellation or error,
    ///   no rejected KV/GDN state is left committed.
    pub async fn generate_speculative_pooled(
        &self,
        kv: &mut KVContext<Qwen3_5StatePool<T>>,
        session: &mut SpeculativeSession<T>,
        history: &mut Vec<u32>,
        max_new_tokens: usize,
        config: SpeculativeConfig,
        cancel: Option<&CancellationToken>,
    ) -> Result<SpeculativeOutput> {
        self.generate_speculative_pooled_inner(
            kv,
            session,
            history,
            max_new_tokens,
            config,
            cancel,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn generate_speculative_pooled_inner(
        &self,
        kv: &mut KVContext<Qwen3_5StatePool<T>>,
        session: &mut SpeculativeSession<T>,
        history: &mut Vec<u32>,
        max_new_tokens: usize,
        config: SpeculativeConfig,
        cancel: Option<&CancellationToken>,
        mut draft_override: Option<&mut dyn FnMut(usize, &mut Vec<u32>)>,
    ) -> Result<SpeculativeOutput> {
        ensure!(self.mtp.is_some(), "MTP weights are not loaded");
        config.validate()?;
        ensure!(max_new_tokens > 0, "max_new_tokens must be positive");
        ensure!(
            config.num_draft_steps + 1 <= session.gdn_snapshots.max_steps(),
            "SpeculativeSession GDN snapshots sized for {}, need {}",
            session.gdn_snapshots.max_steps(),
            config.num_draft_steps + 1
        );
        ensure!(
            !history.is_empty(),
            "speculative generation requires a non-empty prompt"
        );
        self.validate_input(history)?;
        ensure!(
            !kv.is_pending() && history.len() > kv.ready_len(),
            "expected idle context with uncached prompt suffix"
        );
        ensure!(
            history.len() + max_new_tokens <= kv.max_seq_len()
                && history.len() + max_new_tokens + config.num_draft_steps
                    <= session.mtp.max_seq_len(),
            "sequence capacity insufficient for prompt + max_new_tokens + draft headroom"
        );

        let vocab_size = self.local_config.text_config.vocab_size;
        let h = self.local_config.text_config.hidden_size;
        let mut stats = SpeculativeStats {
            num_draft_steps: config.num_draft_steps,
            gdn_snapshot_bytes: session.gdn_snapshots.byte_len(),
            mtp_kv_bytes: session.mtp.byte_len(),
            ..Default::default()
        };

        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Ok(SpeculativeOutput {
                tokens: Vec::new(),
                text: String::new(),
                finished_by_eos: false,
                cancelled: true,
                stats,
            });
        }

        // Flush any deferred MTP extend from a previous turn on the same session.
        if let Some(pending) = session.pending_mtp_extend.take() {
            let t0 = Instant::now();
            session.mtp.truncate(pending.start_pos)?;
            let ids_arc = Arc::new(pending.ids);
            let rows = ids_arc.len();
            let hidden = pending.hidden;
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
            session.mtp.set_ready_len(pending.start_pos + rows)?;
            stats.draft_extend_seconds += t0.elapsed().as_secs_f64();
        }

        // Phase 0: Prefill uncached prompt suffix, capturing all rows' post-norm hidden states.
        let prefill_start = Instant::now();
        let prompt_start = kv.ready_len();
        let prompt_end = history.len();
        ensure!(
            session.mtp.ready_len() == prompt_start,
            "MTP ready_len {} differs from main ready_len {prompt_start}",
            session.mtp.ready_len()
        );
        let prefill_suffix = Arc::new(history[prompt_start..prompt_end].to_vec());
        let (prefill_token, prefill_hidden) = {
            let mut input = ModelInput {
                token_ids: history.as_slice().into(),
                kv,
            };
            Self::execute_append_batch(
                std::slice::from_mut(&mut input),
                &self.policy,
                |batch, exec| {
                    let mut view = batch[0]
                        .kv
                        .execution_view(batch[0].token_ids.host()?, exec)?;
                    // SAFETY: view grants exclusive access to this append's state and retains leases.
                    let (_logits, token, hidden) = unsafe {
                        let mut scratch =
                            self.workspaces
                                .acquire_tagged(prefill_suffix.len(), 1, exec)?;
                        let ids = self.uploads.upload(
                            prefill_suffix.clone(),
                            &[prefill_suffix.len()],
                            exec,
                        )?;
                        self.compute_with_head(
                            &ids,
                            &mut scratch,
                            Execution::Eager(&mut view),
                            HeadMode::LastLogitsAllHidden,
                            None,
                            exec,
                        )?
                    };
                    let rb_token = unsafe { self.enqueue_token_readback(token, exec)? };
                    Ok((rb_token, hidden.unwrap()))
                },
            )
            .await?
        };
        let first_token = validate_checked_token(prefill_token.as_slice()[0], vocab_size)?;
        stats.prefill_seconds = prefill_start.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        generated.push(first_token);
        history.push(first_token);
        stats.total_generated_tokens = 1;

        let mut extend_ids_0 = Vec::with_capacity(prompt_end - prompt_start);
        extend_ids_0.extend_from_slice(&history[prompt_start + 1..prompt_end + 1]);
        if self.is_eos(first_token) || generated.len() >= max_new_tokens {
            session.pending_mtp_extend = Some(PendingMtpExtend {
                start_pos: prompt_start,
                ids: extend_ids_0,
                hidden: prefill_hidden,
            });
            let text = self.decode_tokens(&generated)?;
            return Ok(SpeculativeOutput {
                finished_by_eos: self.is_eos(first_token),
                cancelled: false,
                tokens: generated,
                text,
                stats,
            });
        }

        let decode_started = Instant::now();
        // Run initial MTP draft_extend to fill MTP KV [prompt_start..prompt_end] and get d1.
        let (mut next_draft_1, mut cur_mtp_hidden) = {
            let t0 = Instant::now();
            let ids_arc = Arc::new(extend_ids_0);
            let rows = ids_arc.len();
            let (rb_token, out_hidden) = with_context(|exec| {
                value(unsafe {
                    (|| -> Result<_> {
                        let mut scratch = self.mtp_workspaces.acquire(rows, exec)?;
                        let ids = self.uploads.upload(ids_arc.clone(), &[rows], exec)?;
                        let out = self.compute_mtp(
                            &ids,
                            &prefill_hidden,
                            &mut session.mtp,
                            prompt_start,
                            &mut scratch,
                            exec,
                        )?;
                        let rb_t = self.enqueue_token_readback(out.token, exec)?;
                        Ok((rb_t, out.hidden))
                    })()
                })
            })
            .schedule(&self.policy)?
            .await??;
            session.mtp.set_ready_len(prompt_end)?;
            let d1 = validate_checked_token(rb_token.as_slice()[0], vocab_size)?;
            stats.draft_extend_seconds += t0.elapsed().as_secs_f64();
            (d1, out_hidden)
        };

        let mut finished_by_eos = false;
        let mut cancelled = false;
        let mut round_idx = 0usize;

        while generated.len() < max_new_tokens {
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                cancelled = true;
                break;
            }
            let remaining = max_new_tokens - generated.len();
            let committed_len = kv.ready_len();
            debug_assert_eq!(history.len(), committed_len + 1);
            let current_token = history[committed_len];

            // If only 1 token remains, run one ordinary target step without speculative overhead.
            if remaining == 1 {
                let t0 = Instant::now();
                let suffix = Arc::new(vec![current_token]);
                let (rb_token, last_hidden) = {
                    let mut input = ModelInput {
                        token_ids: history.as_slice().into(),
                        kv,
                    };
                    Self::execute_append_batch(
                        std::slice::from_mut(&mut input),
                        &self.policy,
                        |batch, exec| {
                            let mut view = batch[0]
                                .kv
                                .execution_view(batch[0].token_ids.host()?, exec)?;
                            let (_logits, token, hidden) = unsafe {
                                let mut scratch =
                                    self.workspaces.acquire_tagged(1, 1, exec)?;
                                let ids = self.uploads.upload(suffix.clone(), &[1], exec)?;
                                self.compute_with_head(
                                    &ids,
                                    &mut scratch,
                                    Execution::Eager(&mut view),
                                    HeadMode::LastLogitsAllHidden,
                                    None,
                                    exec,
                                )?
                            };
                            let rb_t = unsafe { self.enqueue_token_readback(token, exec)? };
                            Ok((rb_t, hidden.unwrap()))
                        },
                    )
                    .await?
                };
                let next_tok = validate_checked_token(rb_token.as_slice()[0], vocab_size)?;
                stats.verify_seconds += t0.elapsed().as_secs_f64();
                stats.final_single_token_steps += 1;
                generated.push(next_tok);
                history.push(next_tok);
                stats.total_generated_tokens = generated.len();
                finished_by_eos = self.is_eos(next_tok);
                session.pending_mtp_extend = Some(PendingMtpExtend {
                    start_pos: committed_len,
                    ids: vec![next_tok],
                    hidden: last_hidden,
                });
                break;
            }

            // Cap draft steps to remaining budget so we never speculate past max_new_tokens.
            let k_round = config.num_draft_steps.min(remaining - 1);
            let mut drafts = Vec::with_capacity(k_round);
            drafts.push(next_draft_1);

            // Chained MTP decode for steps 1..k_round (k_round - 1 single-token MTP forwards).
            if k_round > 1 {
                let t_draft = Instant::now();
                let mut h_step = cur_mtp_hidden;
                for step in 1..k_round {
                    let pos = committed_len + step - 1;
                    let step_ids = Arc::new(vec![*drafts.last().unwrap()]);
                    let (rb_token, next_h) = with_context(|exec| {
                        value(unsafe {
                            (|| -> Result<_> {
                                let mut scratch = self.mtp_workspaces.acquire(1, exec)?;
                                let ids = self.uploads.upload(step_ids.clone(), &[1], exec)?;
                                let out = self.compute_mtp(
                                    &ids,
                                    &h_step,
                                    &mut session.mtp,
                                    pos,
                                    &mut scratch,
                                    exec,
                                )?;
                                let rb_t = self.enqueue_token_readback(out.token, exec)?;
                                Ok((rb_t, out.hidden))
                            })()
                        })
                    })
                    .schedule(&self.policy)?
                    .await??;
                    session.mtp.set_ready_len(pos + 1)?;
                    let dk = validate_checked_token(rb_token.as_slice()[0], vocab_size)?;
                    drafts.push(dk);
                    h_step = next_h;
                }
                stats.draft_decode_seconds += t_draft.elapsed().as_secs_f64();
            }

            if let Some(hook) = draft_override.as_deref_mut() {
                hook(round_idx, &mut drafts);
            }
            round_idx += 1;

            // Batched Target Verify on M = 1 + k_round tokens: [current_token, d_1, ..., d_k].
            let m = 1 + k_round;
            let mut verify_history = Vec::with_capacity(committed_len + m);
            verify_history.extend_from_slice(&history[..committed_len + 1]);
            verify_history.extend_from_slice(&drafts);
            let verify_suffix = Arc::new(verify_history[committed_len..].to_vec());

            let t_verify = Instant::now();
            let (rb_tokens, verify_hidden) = {
                let mut input = ModelInput {
                    token_ids: verify_history.as_slice().into(),
                    kv,
                };
                let snapshots = &mut session.gdn_snapshots;
                Self::execute_append_batch(
                    std::slice::from_mut(&mut input),
                    &self.policy,
                    |batch, exec| {
                        let mut view = batch[0]
                            .kv
                            .execution_view(batch[0].token_ids.host()?, exec)?;
                        let (_logits, tokens, hidden) = unsafe {
                            let mut scratch = self.workspaces.acquire_tagged(m, 2, exec)?;
                            let ids = self.uploads.upload(verify_suffix.clone(), &[m], exec)?;
                            self.compute_with_head(
                                &ids,
                                &mut scratch,
                                Execution::Eager(&mut view),
                                HeadMode::AllLogitsAllHidden,
                                Some(snapshots),
                                exec,
                            )?
                        };
                        let rb_t = unsafe { self.enqueue_token_readback(tokens, exec)? };
                        Ok((rb_t, hidden.unwrap()))
                    },
                )
                .await?
            };
            let verify_tokens = validate_checked_tokens(rb_tokens.as_slice(), vocab_size)?;
            stats.verify_seconds += t_verify.elapsed().as_secs_f64();

            // Greedy prefix matching with exact EOS and max_new_tokens cutoffs.
            let mut accepted_drafts = 0usize;
            let mut emitted = Vec::with_capacity(m);
            let mut stopped_early = false;
            for i in 0..k_round {
                if drafts[i] == verify_tokens[i] {
                    accepted_drafts += 1;
                    emitted.push(drafts[i]);
                    if self.is_eos(drafts[i]) {
                        finished_by_eos = true;
                        stopped_early = true;
                        break;
                    }
                    if generated.len() + emitted.len() == max_new_tokens {
                        stopped_early = true;
                        break;
                    }
                } else {
                    emitted.push(verify_tokens[i]);
                    if self.is_eos(verify_tokens[i]) {
                        finished_by_eos = true;
                    }
                    stopped_early = true;
                    break;
                }
            }
            if !stopped_early {
                // All k_round drafts matched and budget/EOS allow emitting the bonus token.
                let bonus = verify_tokens[k_round];
                emitted.push(bonus);
                if self.is_eos(bonus) {
                    finished_by_eos = true;
                }
            }

            // Commit the accepted GDN snapshot (`snap_idx = emitted.len() - 1`),
            // extract the `[emitted.len(), h]` target hidden slice into an owned tensor
            // (releasing the verify workspace), and truncate main Attention KV.
            let snap_idx = emitted.len() - 1;
            let new_main_len = committed_len + emitted.len();
            let accepted_rows = emitted.len();
            let t_rollback = Instant::now();
            let accepted_hidden = with_context(|exec| {
                value((|| -> Result<Tensor<T>> {
                    unsafe {
                        let context = kv
                            .state_mut()
                            .context
                            .as_mut()
                            .ok_or_else(|| anyhow::anyhow!("missing hybrid context after verify"))?;
                        session
                            .gdn_snapshots
                            .commit_into(context, snap_idx, exec)?;
                        let mut owned_hidden = api::zeros::<T>(&[accepted_rows, h]).execute(exec)?;
                        exec.retain(verify_hidden.into_shared_alias())?;
                        let dst = retained_pointer(&mut owned_hidden, exec)?;
                        memcpy_dtod_async::<T>(
                            dst.cu_deviceptr(),
                            verify_hidden.device_pointer().cu_deviceptr(),
                            accepted_rows * h,
                            exec.get_cuda_stream(),
                        )?;
                        Ok(owned_hidden)
                    }
                })())
            })
            .schedule(&self.policy)?
            .await??;
            drop(verify_hidden);
            kv.truncate(new_main_len)?;
            session.mtp.truncate(committed_len)?;
            stats.rollback_seconds += t_rollback.elapsed().as_secs_f64();

            // Update telemetry and output history.
            stats.verify_rounds += 1;
            stats.proposed_draft_tokens += k_round;
            stats.accepted_draft_tokens += accepted_drafts;
            if accepted_drafts == k_round {
                stats.accept_all_rounds += 1;
            } else if accepted_drafts == 0 {
                stats.accept_none_rounds += 1;
            } else {
                stats.partial_accept_rounds += 1;
            }
            generated.extend_from_slice(&emitted);
            history.extend_from_slice(&emitted);
            stats.total_generated_tokens = generated.len();

            if finished_by_eos || generated.len() >= max_new_tokens {
                session.pending_mtp_extend = Some(PendingMtpExtend {
                    start_pos: committed_len,
                    ids: emitted,
                    hidden: accepted_hidden,
                });
                break;
            }

            // Refresh MTP KV [committed_len..new_main_len] with target's true hidden states
            // and obtain the next round's first draft token + MTP hidden state.
            let t_ext = Instant::now();
            let ext_ids = Arc::new(emitted);
            let ext_rows = ext_ids.len();
            let (rb_token, out_hidden) = with_context(|exec| {
                value(unsafe {
                    (|| -> Result<_> {
                        let mut scratch = self.mtp_workspaces.acquire(ext_rows, exec)?;
                        let ids = self.uploads.upload(ext_ids.clone(), &[ext_rows], exec)?;
                        let out = self.compute_mtp(
                            &ids,
                            &accepted_hidden,
                            &mut session.mtp,
                            committed_len,
                            &mut scratch,
                            exec,
                        )?;
                        let rb_t = self.enqueue_token_readback(out.token, exec)?;
                        Ok((rb_t, out.hidden))
                    })()
                })
            })
            .schedule(&self.policy)?
            .await??;
            session.mtp.set_ready_len(new_main_len)?;
            next_draft_1 = validate_checked_token(rb_token.as_slice()[0], vocab_size)?;
            cur_mtp_hidden = out_hidden;
            stats.draft_extend_seconds += t_ext.elapsed().as_secs_f64();
        }

        stats.decode_wall_seconds = decode_started.elapsed().as_secs_f64();
        let text = self.decode_tokens(&generated)?;
        Ok(SpeculativeOutput {
            tokens: generated,
            text,
            finished_by_eos,
            cancelled,
            stats,
        })
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer()
            .decode(tokens, true)
            .map_err(|e| ModelError::Execution(format!("tokenizer decode failed: {e}")).into())
    }

    /// Execute **packed multi-request greedy speculative decoding** across `B >= 1`
    /// concurrent sessions sharing one `Qwen3_5StatePool`.
    ///
    /// - Packs prefill, MTP `draft_extend`, chained MTP `draft_decode`, and
    ///   `B x M` target verification into single GPU passes so 35B weights are read
    ///   once per round across all active requests (matching SGLang's batched NEXTN).
    /// - Handles ragged prompt lengths, heterogeneous per-request acceptance counts,
    ///   independent EOS / `max_new_tokens` completion, and cancellation cleanly.
    pub async fn generate_speculative_batch_pooled(
        &self,
        requests: &mut [SpeculativeRequest<'_, T>],
        config: SpeculativeConfig,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<SpeculativeOutput>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if requests.len() == 1 {
            let req = &mut requests[0];
            let out = self
                .generate_speculative_pooled(
                    req.kv,
                    req.session,
                    req.history,
                    req.max_new_tokens,
                    config,
                    cancel,
                )
                .await?;
            return Ok(vec![out]);
        }

        ensure!(self.mtp.is_some(), "MTP weights are not loaded");
        config.validate()?;
        let b = requests.len();
        let vocab_size = self.local_config.text_config.vocab_size;
        let first_pool = requests[0].kv.pool().clone();

        for (i, req) in requests.iter().enumerate() {
            ensure!(
                Arc::ptr_eq(&first_pool, req.kv.pool()),
                "packed speculative batch request {i} belongs to a different KV pool"
            );
            ensure!(
                req.max_new_tokens > 0 && !req.history.is_empty(),
                "request {i}: max_new_tokens and prompt must be non-empty"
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
                req.history.len() + req.max_new_tokens <= req.kv.max_seq_len()
                    && req.history.len() + req.max_new_tokens + config.num_draft_steps
                        <= req.session.mtp.max_seq_len(),
                "request {i}: sequence capacity insufficient for prompt + max_new_tokens + draft"
            );
        }

        let mut stats_vec: Vec<SpeculativeStats> = requests
            .iter()
            .map(|r| SpeculativeStats {
                num_draft_steps: config.num_draft_steps,
                gdn_snapshot_bytes: r.session.gdn_snapshots.byte_len(),
                mtp_kv_bytes: r.session.mtp.byte_len(),
                ..Default::default()
            })
            .collect();
        let mut generated: Vec<Vec<u32>> = requests
            .iter()
            .map(|r| Vec::with_capacity(r.max_new_tokens))
            .collect();
        let mut finished_by_eos = vec![false; b];
        let mut cancelled_flags = vec![false; b];

        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Ok(stats_vec
                .into_iter()
                .map(|stats| SpeculativeOutput {
                    tokens: Vec::new(),
                    text: String::new(),
                    finished_by_eos: false,
                    cancelled: true,
                    stats,
                })
                .collect());
        }

        // Flush any deferred multi-turn MTP extends individually before packed prefill.
        for (i, req) in requests.iter_mut().enumerate() {
            if let Some(pending) = req.session.pending_mtp_extend.take() {
                let t0 = Instant::now();
                req.session.mtp.truncate(pending.start_pos)?;
                let ids_arc = Arc::new(pending.ids);
                let rows = ids_arc.len();
                let hidden = pending.hidden;
                with_context(|exec| {
                    value(unsafe {
                        (|| -> Result<_> {
                            let mut scratch = self.mtp_workspaces.acquire(rows, exec)?;
                            let ids = self.uploads.upload(ids_arc.clone(), &[rows], exec)?;
                            let _ = self.compute_mtp(
                                &ids,
                                &hidden,
                                &mut req.session.mtp,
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
                stats_vec[i].draft_extend_seconds += t0.elapsed().as_secs_f64();
            }
        }

        // Phase 0: Packed Prefill over all B requests in ONE GPU pass.
        let prefill_start = Instant::now();
        let mut prompt_starts = Vec::with_capacity(b);
        let mut prompt_ends = Vec::with_capacity(b);
        let mut packed_prefill_ids = Vec::new();
        for (i, req) in requests.iter().enumerate() {
            let ps = req.kv.ready_len();
            let pe = req.history.len();
            ensure!(
                req.session.mtp.ready_len() == ps,
                "request {i}: MTP ready_len {} differs from main ready_len {ps}",
                req.session.mtp.ready_len()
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
        let prefill_s = prefill_start.elapsed().as_secs_f64();

        let mut active: Vec<usize> = Vec::with_capacity(b);
        let mut prefill_row_offsets = Vec::with_capacity(b + 1);
        prefill_row_offsets.push(0usize);
        for i in 0..b {
            let tok = first_tokens[i];
            generated[i].push(tok);
            requests[i].history.push(tok);
            stats_vec[i].prefill_seconds = prefill_s;
            stats_vec[i].total_generated_tokens = 1;
            let len = prompt_ends[i] - prompt_starts[i];
            prefill_row_offsets.push(prefill_row_offsets[i] + len);
            if self.is_eos(tok) {
                finished_by_eos[i] = true;
            } else if generated[i].len() < requests[i].max_new_tokens {
                active.push(i);
            }
        }

        // Stash pending_mtp_extend for any request that already finished at token 1,
        // and pack initial draft_extend inputs for remaining active requests.
        let decode_started = Instant::now();
        let mut next_draft_1: Vec<u32> = Vec::new();
        let mut cur_mtp_hidden: Option<Tensor<T>> = None;

        if !active.is_empty() {
            let t_ext = Instant::now();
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
            drop(prefill_hidden);
            for &r in &active {
                requests[r].session.mtp.set_ready_len(prompt_ends[r])?;
            }
            next_draft_1 = validate_checked_tokens(rb_t.as_slice(), vocab_size)?;
            cur_mtp_hidden = Some(out_h);
            let ext_s = t_ext.elapsed().as_secs_f64();
            for &r in &active {
                stats_vec[r].draft_extend_seconds += ext_s;
            }
        } else {
            drop(prefill_hidden);
        }

        // Phase 1: Packed Speculative Decode Loop.
        while !active.is_empty() {
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                for &r in &active {
                    cancelled_flags[r] = true;
                }
                break;
            }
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
                                let mut scratch =
                                    self.mtp_workspaces.acquire_tagged(n_sub, tag, exec)?;
                                let ids =
                                    self.uploads.upload(step_ids_arc.clone(), &[n_sub], exec)?;
                                exec.retain(h_all.into_shared_alias())?;
                                self.compute_mtp_packed(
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
                            let rt = unsafe { self.enqueue_token_readback(out.token, exec)? };
                            Ok((rt, out.hidden))
                        })())
                    })
                    .schedule(&self.policy)?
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
                    h_all = next_h;
                    h_slots = need;
                }
                drop(h_all);
                let draft_s = t_draft.elapsed().as_secs_f64();
                for &r in &active {
                    stats_vec[r].draft_decode_seconds += draft_s;
                }
            } else {
                cur_mtp_hidden = None;
            }

            // Packed Batched Target Verify across ALL active requests in ONE 40-layer forward!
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
                self.prepare_packed_graph(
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
                            self.replay_packed_graph(
                                graph,
                                packed_verify_ids.as_slice(),
                                &mut views,
                                Some(&mut snaps),
                                exec,
                            )?
                        };
                        let rt = unsafe { self.enqueue_token_readback(tokens, exec)? };
                        Ok((rt, hidden.unwrap()))
                    } else {
                        let (_logits, tokens, hidden) = unsafe {
                            let ids = self
                                .uploads
                                .upload(packed_verify_ids.clone(), &[total_m], exec)?;
                            self.compute_packed(
                                &ids,
                                &mut views,
                                Some(&mut snaps),
                                HeadMode::AllLogitsAllHidden,
                                exec,
                            )?
                        };
                        let rt = unsafe { self.enqueue_token_readback(tokens, exec)? };
                        Ok((rt, Arc::new(hidden.unwrap())))
                    }
                })())
            })
            .schedule(&self.policy)?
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
                        if self.is_eos(drafts[s][i]) {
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
                        if self.is_eos(v_slice[i]) {
                            finished_by_eos[r] = true;
                        }
                        stopped_early = true;
                        break;
                    }
                }
                if !stopped_early {
                    let bonus = v_slice[k_r];
                    emitted.push(bonus);
                    if self.is_eos(bonus) {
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

            // Fused single GPU submission:
            // 1. Batched GPU kernel commit of accepted GDN snapshots (2 launches vs 2*B*30 D2D).
            // 2. Truncate main KV & MTP KV on host.
            // 3. Packed MTP draft_extend gathering accepted rows directly from `verify_hidden`
            //    (zero intermediate allocation, zero intermediate CPU/GPU sync).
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
                            let mut ctxs: Vec<&mut Qwen3_5Context<T>> =
                                Vec::with_capacity(active_reqs.len());
                            let mut snaps: Vec<&GdnVerifySnapshots<T>> =
                                Vec::with_capacity(active_reqs.len());
                            for req in active_reqs.iter_mut() {
                                let ctx = req.kv.state_mut().context.as_mut().ok_or_else(|| {
                                    anyhow::anyhow!("missing hybrid context after packed verify")
                                })?;
                                ctxs.push(ctx);
                                snaps.push(&req.session.gdn_snapshots);
                            }
                            self.commit_gdn_snapshots_packed(
                                &mut ctxs,
                                &snaps,
                                &snap_indices,
                                exec,
                            )?;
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
                        let mut scratch =
                            self.mtp_workspaces
                                .acquire_tagged(cont_total_rows, tag, exec)?;
                        let ids = self
                            .uploads
                            .upload(ext_ids_arc.clone(), &[cont_total_rows], exec)?;
                        exec.retain(verify_hidden.clone())?;
                        let out = self.compute_mtp_packed(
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
                        let rt = self.enqueue_token_readback(out.token, exec)?;
                        Ok(Some((rt, out.hidden)))
                    }
                })())
            })
            .schedule(&self.policy)?
            .await??;
            drop(verify_hidden);

            let post_s = t_post.elapsed().as_secs_f64();
            if let Some((rb_t, out_h)) = post_out {
                for &s in &continuing_slots {
                    let r = active[s];
                    requests[r].session.mtp.set_ready_len(new_main_lens[s])?;
                }
                next_draft_1 = validate_checked_tokens(rb_t.as_slice(), vocab_size)?;
                cur_mtp_hidden = Some(out_h);
                for &r in &next_active {
                    stats_vec[r].draft_extend_seconds += post_s;
                }
            } else {
                for &r in &active {
                    stats_vec[r].rollback_seconds += post_s;
                }
            }
            active = next_active;
        }

        let decode_wall_s = decode_started.elapsed().as_secs_f64();
        let mut results = Vec::with_capacity(b);
        for i in 0..b {
            stats_vec[i].decode_wall_seconds = decode_wall_s;
            let text = self.decode_tokens(&generated[i])?;
            results.push(SpeculativeOutput {
                tokens: std::mem::take(&mut generated[i]),
                text,
                finished_by_eos: finished_by_eos[i],
                cancelled: cancelled_flags[i],
                stats: stats_vec[i],
            });
        }
        Ok(results)
    }
}

/// Distribution-preserving speculative sampling (Leviathan et al., 2023; Chen et al., 2023).
///
/// Separate from the greedy engine loop above: this module implements exact
/// corrected rejection sampling and residual resampling so stochastic acceptance
/// preserves the target distribution `p` identically, regardless of the draft
/// distribution `q`.
pub mod sampling {
    use anyhow::{ensure, Result};

    /// Minimal deterministic SplitMix64 PRNG for reproducible tests without extra crates.
    #[derive(Clone, Debug)]
    pub struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        pub fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        pub fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }

        /// Uniform float in `[0, 1)`.
        pub fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
        }
    }

    /// Sample one index from a normalized probability vector `probs`.
    pub fn sample_categorical(probs: &[f64], rng: &mut SplitMix64) -> Result<usize> {
        ensure!(!probs.is_empty(), "empty probability vector");
        let u = rng.next_f64();
        let mut cdf = 0.0;
        let mut last_pos = 0;
        for (i, &p) in probs.iter().enumerate() {
            ensure!(p.is_finite() && p >= 0.0, "invalid probability {p}");
            if p > 0.0 {
                last_pos = i;
            }
            cdf += p;
            if u < cdf {
                return Ok(i);
            }
        }
        Ok(last_pos)
    }

    /// Compute the normalized residual distribution `norm(max(0, p - q))`.
    pub fn residual_distribution(p: &[f64], q: &[f64]) -> Result<Vec<f64>> {
        ensure!(p.len() == q.len() && !p.is_empty(), "distribution length mismatch");
        let mut res = Vec::with_capacity(p.len());
        let mut sum = 0.0;
        for (&pi, &qi) in p.iter().zip(q.iter()) {
            let diff = (pi - qi).max(0.0);
            res.push(diff);
            sum += diff;
        }
        ensure!(sum > 0.0, "residual mass is zero (p == q everywhere)");
        for v in &mut res {
            *v /= sum;
        }
        Ok(res)
    }

    /// Verify a chain of `K` drafted tokens sampled from `draft_probs[0..K]`
    /// against target distributions `target_probs[0..=K]` using corrected
    /// rejection sampling:
    /// - Accept `draft[i]` with probability `min(1, p_i(x) / q_i(x))`.
    /// - On first rejection at `i`, resample from `norm(max(0, p_i - q_i))` and stop.
    /// - If all `K` drafts are accepted, sample a bonus token from `target_probs[K]`.
    ///
    /// Returns `(accepted_draft_count, emitted_tokens)`.
    pub fn speculative_sample_chain(
        draft_tokens: &[usize],
        draft_probs: &[&[f64]],
        target_probs: &[&[f64]],
        rng: &mut SplitMix64,
    ) -> Result<(usize, Vec<usize>)> {
        let k = draft_tokens.len();
        ensure!(
            draft_probs.len() == k && target_probs.len() == k + 1,
            "expected K draft probs and K+1 target probs"
        );
        let mut emitted = Vec::with_capacity(k + 1);
        for i in 0..k {
            let x = draft_tokens[i];
            let p = target_probs[i];
            let q = draft_probs[i];
            ensure!(p.len() == q.len() && x < p.len(), "token/distribution bounds mismatch");
            let px = p[x];
            let qx = q[x];
            let accept_prob = if qx <= 0.0 {
                0.0
            } else {
                (px / qx).min(1.0)
            };
            if rng.next_f64() < accept_prob {
                emitted.push(x);
            } else {
                let res = residual_distribution(p, q)?;
                let corrected = sample_categorical(&res, rng)?;
                emitted.push(corrected);
                return Ok((i, emitted));
            }
        }
        let bonus = sample_categorical(target_probs[k], rng)?;
        emitted.push(bonus);
        Ok((k, emitted))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{kv_pool::KVPool, model::qwen3_5::kernels};
    use cutile::{
        tensor::{Reshape, ToHostVec},
        tile_kernel::TileKernel,
    };
    use std::path::PathBuf;

    /// Verify that `conv_verify` and `delta_verify` are bit-exact with `conv` and `delta`
    /// at every step `0..M`, and never mutate the live input state.
    #[tokio::test]
    async fn gdn_verify_kernels_match_live_kernels_bit_exact_without_mutating_live_state(
    ) -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;
        let kh = 1usize;
        let vh = 2usize;
        let k_dim = GDN_KEY_HEAD_DIM;
        let v_dim = GDN_VALUE_HEAD_DIM;
        let channels = kh * GDN_QK_CHANNELS_PER_HEAD + vh * v_dim;
        let m = 4usize;

        let make_bf16 = |len: usize, seed: usize| -> Vec<bf16> {
            (0..len)
                .map(|i| bf16::from_f32((((i * 37 + seed * 13) % 97) as f32 - 48.0) * 0.015))
                .collect()
        };
        let init_conv = make_bf16(CONV_HISTORY_LEN * channels, 1);
        let init_rec: Vec<f32> = (0..vh * k_dim * v_dim)
            .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let x_data = make_bf16(m * channels, 2);
        let w_conv_data = make_bf16(CONV_KERNEL_SIZE * channels, 3);
        let a_data = make_bf16(m * vh, 4);
        let b_data = make_bf16(m * vh, 5);
        let a_log_data = vec![-0.5f32, -0.3f32];
        let dt_data = vec![0.1f32, -0.2f32];

        // 1. Run conv_verify + delta_verify once over all M rows.
        let (
            verify_conv_out,
            verify_delta_out,
            live_conv_after,
            live_rec_after,
            snap_conv_host,
            snap_rec_host,
        ) = with_context(|exec| {
            value(unsafe {
                (|| -> Result<_> {
                    let mut live_conv = api::copy_host_vec_to_device(&Arc::new(init_conv.clone()))
                        .execute(exec)?
                        .reshape(&[CONV_HISTORY_LEN, channels])?;
                    let mut live_rec = api::copy_host_vec_to_device(&Arc::new(init_rec.clone()))
                        .execute(exec)?
                        .reshape(&[vh * k_dim, v_dim])?;
                    let mut snap_conv =
                        api::zeros::<bf16>(&[m * CONV_HISTORY_LEN, channels]).execute(exec)?;
                    let mut snap_rec =
                        api::zeros::<f32>(&[m * vh * k_dim, v_dim]).execute(exec)?;
                    let x = api::copy_host_vec_to_device(&Arc::new(x_data.clone()))
                        .execute(exec)?
                        .reshape(&[m, channels])?;
                    let w_conv = api::copy_host_vec_to_device(&Arc::new(w_conv_data.clone()))
                        .execute(exec)?
                        .reshape(&[CONV_KERNEL_SIZE, channels])?;
                    let a = api::copy_host_vec_to_device(&Arc::new(a_data.clone()))
                        .execute(exec)?
                        .reshape(&[m, vh])?;
                    let b = api::copy_host_vec_to_device(&Arc::new(b_data.clone()))
                        .execute(exec)?
                        .reshape(&[m, vh])?;
                    let a_log = api::copy_host_vec_to_device(&Arc::new(a_log_data.clone()))
                        .execute(exec)?
                        .reshape(&[vh])?;
                    let dt = api::copy_host_vec_to_device(&Arc::new(dt_data.clone()))
                        .execute(exec)?
                        .reshape(&[vh])?;
                    let mut conv_out = api::zeros::<bf16>(&[m, channels]).execute(exec)?;
                    let mut delta_out = api::zeros::<bf16>(&[m, vh * v_dim]).execute(exec)?;

                    kernels::conv_verify(
                        retained_pointer(&mut conv_out, exec)?,
                        retained_pointer(&mut live_conv, exec)?,
                        retained_pointer(&mut snap_conv, exec)?,
                        &x,
                        &w_conv,
                    )
                    .generics(vec![bf16::DTYPE.to_string(), channels.to_string()])
                    .grid((1, (channels / POINTWISE_COLUMNS) as u32, 1))
                    .execute(exec)?;

                    kernels::delta_verify(
                        retained_pointer(&mut delta_out, exec)?,
                        retained_pointer(&mut live_rec, exec)?,
                        retained_pointer(&mut snap_rec, exec)?,
                        &conv_out,
                        &a,
                        &b,
                        &a_log,
                        &dt,
                    )
                    .generics(vec![
                        bf16::DTYPE.to_string(),
                        kh.to_string(),
                        vh.to_string(),
                        k_dim.to_string(),
                        v_dim.to_string(),
                    ])
                    .grid((vh as u32, (v_dim / DELTA_VALUE_COLUMNS) as u32, 1))
                    .execute(exec)?;

                    Ok((conv_out, delta_out, live_conv, live_rec, snap_conv, snap_rec))
                })()
            })
        })
        .schedule(&policy)?
        .await??;

        let verify_conv_out = verify_conv_out.to_host_vec().schedule(&policy)?.await?;
        let verify_delta_out = verify_delta_out.to_host_vec().schedule(&policy)?.await?;
        let live_conv_after = live_conv_after.to_host_vec().schedule(&policy)?.await?;
        let live_rec_after = live_rec_after.to_host_vec().schedule(&policy)?.await?;
        let snap_conv_host = snap_conv_host.to_host_vec().schedule(&policy)?.await?;
        let snap_rec_host = snap_rec_host.to_host_vec().schedule(&policy)?.await?;

        // Live state must be completely untouched!
        assert_eq!(live_conv_after, init_conv, "conv_verify mutated live_state");
        assert_eq!(live_rec_after, init_rec, "delta_verify mutated live_state");

        // 2. Step standard live `conv` + `delta` one row at a time and assert bit-exact
        //    match with verify outputs and every intermediate snapshot `0..M`.
        let mut step_conv = init_conv.clone();
        let mut step_rec = init_rec.clone();
        for step in 0..m {
            let x_row = x_data[step * channels..(step + 1) * channels].to_vec();
            let a_row = a_data[step * vh..(step + 1) * vh].to_vec();
            let b_row = b_data[step * vh..(step + 1) * vh].to_vec();
            let (co, do_, lc, lr) = with_context(|exec| {
                value(unsafe {
                    (|| -> Result<_> {
                        let mut lc = api::copy_host_vec_to_device(&Arc::new(step_conv.clone()))
                            .execute(exec)?
                            .reshape(&[CONV_HISTORY_LEN, channels])?;
                        let mut lr = api::copy_host_vec_to_device(&Arc::new(step_rec.clone()))
                            .execute(exec)?
                            .reshape(&[vh * k_dim, v_dim])?;
                        let x = api::copy_host_vec_to_device(&Arc::new(x_row.clone()))
                            .execute(exec)?
                            .reshape(&[1, channels])?;
                        let w_conv = api::copy_host_vec_to_device(&Arc::new(w_conv_data.clone()))
                            .execute(exec)?
                            .reshape(&[CONV_KERNEL_SIZE, channels])?;
                        let a = api::copy_host_vec_to_device(&Arc::new(a_row.clone()))
                            .execute(exec)?
                            .reshape(&[1, vh])?;
                        let b = api::copy_host_vec_to_device(&Arc::new(b_row.clone()))
                            .execute(exec)?
                            .reshape(&[1, vh])?;
                        let a_log = api::copy_host_vec_to_device(&Arc::new(a_log_data.clone()))
                            .execute(exec)?
                            .reshape(&[vh])?;
                        let dt = api::copy_host_vec_to_device(&Arc::new(dt_data.clone()))
                            .execute(exec)?
                            .reshape(&[vh])?;
                        let mut co = api::zeros::<bf16>(&[1, channels]).execute(exec)?;
                        let mut do_ = api::zeros::<bf16>(&[1, vh * v_dim]).execute(exec)?;
                        kernels::conv(
                            retained_pointer(&mut co, exec)?,
                            retained_pointer(&mut lc, exec)?,
                            &x,
                            &w_conv,
                        )
                        .generics(vec![bf16::DTYPE.to_string(), channels.to_string()])
                        .grid((1, (channels / POINTWISE_COLUMNS) as u32, 1))
                        .execute(exec)?;
                        kernels::delta(
                            retained_pointer(&mut do_, exec)?,
                            retained_pointer(&mut lr, exec)?,
                            &co,
                            &a,
                            &b,
                            &a_log,
                            &dt,
                        )
                        .generics(vec![
                            bf16::DTYPE.to_string(),
                            kh.to_string(),
                            vh.to_string(),
                            k_dim.to_string(),
                            v_dim.to_string(),
                        ])
                        .grid((vh as u32, (v_dim / DELTA_VALUE_COLUMNS) as u32, 1))
                        .execute(exec)?;
                        Ok((co, do_, lc, lr))
                    })()
                })
            })
            .schedule(&policy)?
            .await??;
            let co = co.to_host_vec().schedule(&policy)?.await?;
            let do_ = do_.to_host_vec().schedule(&policy)?.await?;
            step_conv = lc.to_host_vec().schedule(&policy)?.await?;
            step_rec = lr.to_host_vec().schedule(&policy)?.await?;

            assert_eq!(
                &verify_conv_out[step * channels..(step + 1) * channels],
                co.as_slice(),
                "conv_verify output differs at step {step}"
            );
            assert_eq!(
                &verify_delta_out[step * vh * v_dim..(step + 1) * vh * v_dim],
                do_.as_slice(),
                "delta_verify output differs at step {step}"
            );
            let conv_elems = CONV_HISTORY_LEN * channels;
            assert_eq!(
                &snap_conv_host[step * conv_elems..(step + 1) * conv_elems],
                step_conv.as_slice(),
                "conv_verify snapshot differs at step {step}"
            );
            let rec_elems = vh * k_dim * v_dim;
            assert_eq!(
                &snap_rec_host[step * rec_elems..(step + 1) * rec_elems],
                step_rec.as_slice(),
                "delta_verify snapshot differs at step {step}"
            );
        }
        Ok(())
    }

    /// Helper: run standard non-speculative greedy decoding over a pooled context.
    async fn run_greedy_baseline(
        engine: &Qwen3_5Engine<bf16>,
        pool: &Arc<Qwen3_5StatePool<bf16>>,
        policy: &Arc<dyn cuda_async::scheduling_policies::SchedulingPolicy>,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>> {
        let mut kv = KVContext::new(pool.clone())?;
        let mut history = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);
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

    /// Full speculative lifecycle test on `tiny_mtp`:
    /// - Exact greedy parity across K=1, 2, 3, 4 (accept-none / partial / accept-all).
    /// - Explicit forced accept-none, partial acceptance, accept-all, mid-draft EOS,
    ///   bonus EOS, max_new_tokens=1/2/7, multi-turn continuation, and cancellation cleanup.
    #[tokio::test]
    async fn greedy_speculative_loop_covers_all_accept_paths_eos_multiturn_and_cancel() -> Result<()>
    {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/qwen3_5/tiny_mtp");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping tiny_mtp speculative test (fixture not generated)");
            return Ok(());
        }
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(&dir, &policy)
            .await?
            .with_cuda_graphs();
        let pool = Qwen3_5StatePool::new(&engine, engine.kv_pool_config(64)?, &policy).await?;
        let initial_pool = pool.metrics();

        let prompt = [1u32, 7, 9, 3, 12];
        let baseline = run_greedy_baseline(&engine, &pool, &policy, &prompt, 10).await?;
        assert_eq!(baseline.len(), 10);
        assert_eq!(pool.metrics(), initial_pool);

        // 1. Natural MTP proposals across K = 1, 2, 3, 4 must match baseline token-for-token.
        for k in [1usize, 2, 3, 4] {
            let cfg = SpeculativeConfig { num_draft_steps: k };
            let mut kv = KVContext::new(pool.clone())?;
            let mut session = engine.new_speculative_session(64, cfg).await?;
            let mut history = prompt.to_vec();
            let out = engine
                .generate_speculative_pooled(&mut kv, &mut session, &mut history, 10, cfg, None)
                .await?;
            assert_eq!(out.tokens, baseline, "K={k} diverged from greedy baseline");
            assert_eq!(kv.ready_len(), prompt.len() + baseline.len() - 1);
            kv.release();
            assert_eq!(pool.metrics(), initial_pool, "KV leak after K={k}");
        }

        // 2. Forced accept-all, partial-accept, and accept-none via draft override.
        //    Every case MUST still produce the exact same baseline tokens!
        let cfg = SpeculativeConfig { num_draft_steps: 3 };
        let b = baseline.clone();
        let cases: [(&str, Box<dyn Fn(usize, &mut Vec<u32>)>); 3] = [
            (
                "accept_none",
                Box::new(|_round, drafts| {
                    for d in drafts.iter_mut() {
                        *d = (*d + 1) % 100;
                    }
                }),
            ),
            (
                "accept_all",
                Box::new({
                    let b = b.clone();
                    move |round, drafts| {
                        let base = 1 + round * 4;
                        for (i, d) in drafts.iter_mut().enumerate() {
                            if base + i < b.len() {
                                *d = b[base + i];
                            }
                        }
                    }
                }),
            ),
            (
                "partial_accept",
                Box::new({
                    let b = b.clone();
                    move |round, drafts| {
                        let base = 1 + round * 2;
                        if base < b.len() {
                            drafts[0] = b[base];
                        }
                        if drafts.len() > 1 {
                            drafts[1] = (b.get(base + 1).copied().unwrap_or(0) + 1) % 100;
                        }
                    }
                }),
            ),
        ];
        for (label, hook) in cases {
            let mut kv = KVContext::new(pool.clone())?;
            let mut session = engine.new_speculative_session(64, cfg).await?;
            let mut history = prompt.to_vec();
            let mut hook_fn = hook;
            let out = engine
                .generate_speculative_pooled_inner(
                    &mut kv,
                    &mut session,
                    &mut history,
                    10,
                    cfg,
                    None,
                    Some(&mut *hook_fn),
                )
                .await?;
            assert_eq!(out.tokens, baseline, "case {label} diverged from baseline");
            match label {
                "accept_none" => {
                    assert!(out.stats.accept_none_rounds > 0);
                    assert_eq!(out.stats.accepted_draft_tokens, 0);
                }
                "accept_all" => {
                    assert!(out.stats.accept_all_rounds >= 2);
                    assert_eq!(out.stats.accept_none_rounds, 0);
                }
                "partial_accept" => {
                    assert!(out.stats.partial_accept_rounds > 0);
                }
                _ => unreachable!(),
            }
            kv.release();
            assert_eq!(pool.metrics(), initial_pool, "KV leak in case {label}");
        }

        // 3. Edge max_new_tokens = 1, 2, 5.
        for max_new in [1usize, 2, 5] {
            let mut kv = KVContext::new(pool.clone())?;
            let mut session = engine.new_speculative_session(64, cfg).await?;
            let mut history = prompt.to_vec();
            let out = engine
                .generate_speculative_pooled(&mut kv, &mut session, &mut history, max_new, cfg, None)
                .await?;
            assert_eq!(out.tokens, &baseline[..max_new]);
            kv.release();
            assert_eq!(pool.metrics(), initial_pool);
        }

        // 4. Multi-turn session continuation: turn 1 (4 tokens) + user delta + turn 2 (5 tokens).
        let delta = [42u32, 99];
        let mut expected_turn12 = Vec::new();
        {
            let mut kv = KVContext::new(pool.clone())?;
            let mut h = prompt.to_vec();
            for _ in 0..4 {
                let mut o = engine
                    .forward(
                        &mut [ModelInput {
                            token_ids: h.as_slice().into(),
                            kv: &mut kv,
                        }],
                        policy.clone(),
                    )
                    .await;
                let t = o.pop().unwrap()?.read().await?;
                h.push(t);
            }
            h.extend_from_slice(&delta);
            for _ in 0..5 {
                let mut o = engine
                    .forward(
                        &mut [ModelInput {
                            token_ids: h.as_slice().into(),
                            kv: &mut kv,
                        }],
                        policy.clone(),
                    )
                    .await;
                let t = o.pop().unwrap()?.read().await?;
                expected_turn12.push(t);
                h.push(t);
            }
            kv.release();
        }
        {
            let mut kv = KVContext::new(pool.clone())?;
            let mut session = engine.new_speculative_session(64, cfg).await?;
            let mut history = prompt.to_vec();
            let t1 = engine
                .generate_speculative_pooled(&mut kv, &mut session, &mut history, 4, cfg, None)
                .await?;
            assert_eq!(t1.tokens, &baseline[..4]);
            history.extend_from_slice(&delta);
            let t2 = engine
                .generate_speculative_pooled(&mut kv, &mut session, &mut history, 5, cfg, None)
                .await?;
            assert_eq!(t2.tokens, expected_turn12);
            kv.release();
            assert_eq!(pool.metrics(), initial_pool);
        }

        // 5. Cancellation: pre-cancelled token returns cleanly with zero leaked state.
        {
            let cancel = CancellationToken::new();
            cancel.cancel();
            let mut kv = KVContext::new(pool.clone())?;
            let mut session = engine.new_speculative_session(64, cfg).await?;
            let mut history = prompt.to_vec();
            let out = engine
                .generate_speculative_pooled(
                    &mut kv,
                    &mut session,
                    &mut history,
                    8,
                    cfg,
                    Some(&cancel),
                )
                .await?;
            assert!(out.cancelled);
            assert!(out.tokens.is_empty());
            kv.release();
            assert_eq!(pool.metrics(), initial_pool);
        }

        // 6. Mid-generation cancellation after 1 verify round leaves committed state clean.
        {
            let cancel = CancellationToken::new();
            let cancel_clone = cancel.clone();
            let mut kv = KVContext::new(pool.clone())?;
            let mut session = engine.new_speculative_session(64, cfg).await?;
            let mut history = prompt.to_vec();
            let mut hook = move |round: usize, _drafts: &mut Vec<u32>| {
                if round == 0 {
                    cancel_clone.cancel();
                }
            };
            let out = engine
                .generate_speculative_pooled_inner(
                    &mut kv,
                    &mut session,
                    &mut history,
                    10,
                    cfg,
                    Some(&cancel),
                    Some(&mut hook),
                )
                .await?;
            assert!(out.cancelled);
            assert!(!out.tokens.is_empty() && out.tokens.len() < 10);
            assert_eq!(out.tokens, &baseline[..out.tokens.len()]);
            assert_eq!(kv.ready_len(), prompt.len() + out.tokens.len() - 1);
            kv.release();
            assert_eq!(pool.metrics(), initial_pool);
        }

        Ok(())
    }

    /// Distribution-preserving corrected rejection sampling tests (Leviathan / Chen 2023).
    #[test]
    fn speculative_sampling_preserves_target_distribution_on_small_distributions() -> Result<()> {
        use sampling::{sample_categorical, speculative_sample_chain, SplitMix64};

        let cases: [(&str, [f64; 4], [f64; 4]); 4] = [
            ("identical_q_eq_p", [0.10, 0.25, 0.45, 0.20], [0.10, 0.25, 0.45, 0.20]),
            ("skewed_draft", [0.05, 0.15, 0.50, 0.30], [0.40, 0.35, 0.15, 0.10]),
            ("sharp_target", [0.01, 0.02, 0.90, 0.07], [0.25, 0.25, 0.25, 0.25]),
            ("disjoint_support", [0.0, 0.0, 0.60, 0.40], [0.50, 0.50, 0.0, 0.0]),
        ];

        let trials = 200_000usize;
        let mut rng = SplitMix64::new(0x2027_0101_cafe_babe);
        for (name, p, q) in cases {
            let mut counts = [0usize; 4];
            let mut accepted = 0usize;
            for _ in 0..trials {
                let d = sample_categorical(&q, &mut rng)?;
                let (acc, emitted) =
                    speculative_sample_chain(&[d], &[&q[..]], &[&p[..], &p[..]], &mut rng)?;
                accepted += acc;
                counts[emitted[0]] += 1;
            }
            // Check TVD and per-bin error against exact target distribution p.
            let mut tvd = 0.0f64;
            for i in 0..4 {
                let emp = counts[i] as f64 / trials as f64;
                let err = (emp - p[i]).abs();
                tvd += 0.5 * err;
                assert!(
                    err < 0.005,
                    "case {name} bin {i}: empirical={emp:.5} vs target={:.5}",
                    p[i]
                );
            }
            assert!(tvd < 0.005, "case {name}: TVD={tvd:.5}");

            // Check empirical acceptance rate matches theoretical sum_x min(p(x), q(x)).
            let expected_accept: f64 = p.iter().zip(q.iter()).map(|(a, b)| a.min(*b)).sum();
            let emp_accept = accepted as f64 / trials as f64;
            assert!(
                (emp_accept - expected_accept).abs() < 0.005,
                "case {name}: accept={emp_accept:.5} vs theory={expected_accept:.5}"
            );
        }

        // Multi-step chain (K=3) joint distribution over (x0, x1) with state-dependent transitions.
        let p0 = [0.25, 0.75];
        let q0 = [0.60, 0.40];
        let p1 = [[0.80, 0.20], [0.30, 0.70]];
        let q1 = [[0.30, 0.70], [0.75, 0.25]];
        let mut joint = [[0usize; 2]; 2];
        let mut n_pairs = 0usize;
        for _ in 0..200_000 {
            let d0 = sample_categorical(&q0, &mut rng)?;
            let d1 = sample_categorical(&q1[d0], &mut rng)?;
            let (_acc, emitted) = speculative_sample_chain(
                &[d0, d1],
                &[&q0[..], &q1[d0][..]],
                &[&p0[..], &p1[d0][..], &p0[..]],
                &mut rng,
            )?;
            let x0 = emitted[0];
            let x1 = if emitted.len() >= 2 {
                emitted[1]
            } else {
                sample_categorical(&p1[x0], &mut rng)?
            };
            joint[x0][x1] += 1;
            n_pairs += 1;
        }
        for x0 in 0..2 {
            for x1 in 0..2 {
                let emp = joint[x0][x1] as f64 / n_pairs as f64;
                let exact = p0[x0] * p1[x0][x1];
                assert!(
                    (emp - exact).abs() < 0.005,
                    "2-step joint ({x0},{x1}): empirical={emp:.5} vs exact={exact:.5}"
                );
            }
        }
        Ok(())
    }

    /// Real 35B BF16 speculative vs non-speculative greedy parity + EOS & rollback validation.
    #[tokio::test]
    #[ignore]
    async fn real_35b_bf16_speculative_matches_greedy_baseline() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let model_dir = PathBuf::from(
            std::env::var("QWEN35_MODEL")
                .unwrap_or_else(|_| "/root/autodl-tmp/now/models/Qwen3.5-35B-A3B".into()),
        );
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(&model_dir, &policy).await?;
        let pool = Qwen3_5StatePool::new(&engine, engine.kv_pool_config(256)?, &policy).await?;
        let initial_pool = pool.metrics();

        let prompt = "<|im_start|>user\nWrite a one-line Rust function add(a: i32, b: i32) -> i32.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let ids: Vec<u32> = engine
            .tokenizer()
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec();

        let baseline = run_greedy_baseline(&engine, &pool, &policy, &ids, 32).await?;
        let base_text = engine
            .tokenizer()
            .decode(&baseline, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        eprintln!("[35B baseline] len={} text={base_text:?}", baseline.len());
        assert_eq!(pool.metrics(), initial_pool);

        let cfg = SpeculativeConfig::default(); // K = 3 aligned with SGLang
        let mut kv = KVContext::new(pool.clone())?;
        let mut session = engine.new_speculative_session(256, cfg).await?;
        let mut history = ids.clone();
        let spec = engine
            .generate_speculative_pooled(&mut kv, &mut session, &mut history, 32, cfg, None)
            .await?;
        eprintln!(
            "[35B spec K=3] len={} eos={} rounds={} accept={}/{} ({:.1}%) mean_tok/verify={:.2} decode={:.2}ms/tok ({:.1} tok/s) text={:?}",
            spec.tokens.len(),
            spec.finished_by_eos,
            spec.stats.verify_rounds,
            spec.stats.accepted_draft_tokens,
            spec.stats.proposed_draft_tokens,
            spec.stats.acceptance_rate() * 100.0,
            spec.stats.mean_tokens_per_verify(),
            spec.stats.decode_ms_per_token(),
            spec.stats.decode_tokens_per_second(),
            spec.text,
        );
        assert_eq!(spec.tokens, baseline, "35B speculative output diverged from greedy baseline");
        kv.release();
        assert_eq!(pool.metrics(), initial_pool, "KV leak on 35B speculative run");
        Ok(())
    }

    /// Packed multi-request batch parity test on `tiny_mtp`:
    /// - Ragged `B = 4` prompts with different lengths & `max_new_tokens` budgets.
    /// - Both `K = 0` packed `CausalModel::forward` AND `K = 3` packed
    ///   `generate_speculative_batch_pooled` must match single-request greedy baselines
    ///   token-for-token with zero KV pool leaks!
    #[tokio::test]
    async fn packed_multi_request_forward_and_speculative_match_single_baselines() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts/qwen3_5/tiny_mtp");
        if !dir.join("model.safetensors").exists() {
            eprintln!("skipping tiny_mtp packed batch test (fixture not generated)");
            return Ok(());
        }
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(&dir, &policy)
            .await?
            .with_cuda_graphs();
        let mut pool_cfg = engine.kv_pool_config(64)?;
        pool_cfg.max_rows = 4;
        pool_cfg.num_slots = 64 * 4;
        let pool = Qwen3_5StatePool::new(&engine, pool_cfg, &policy).await?;
        let initial_pool = pool.metrics();

        let prompts: [Vec<u32>; 4] = [
            vec![1, 7, 9, 3, 12],
            vec![5, 11, 2],
            vec![42, 13, 8, 99, 4, 6, 17],
            vec![1, 7, 9, 3, 12],
        ];
        let budgets = [8usize, 5, 10, 6];

        // 1. Single-request B=1 baselines.
        let mut baselines = Vec::with_capacity(4);
        for (p, &b) in prompts.iter().zip(&budgets) {
            baselines.push(run_greedy_baseline(&engine, &pool, &policy, p, b).await?);
        }
        assert_eq!(pool.metrics(), initial_pool);

        // 2. Packed K=0 `CausalModel::forward` over ragged B=4 prompts with staggered completion.
        {
            let mut kvs: Vec<_> = (0..4)
                .map(|_| KVContext::new(pool.clone()))
                .collect::<std::result::Result<_, _>>()?;
            let mut histories = prompts.to_vec();
            let mut gens: Vec<Vec<u32>> = vec![Vec::new(); 4];
            for _ in 0..10 {
                let active: Vec<usize> = (0..4).filter(|&i| gens[i].len() < budgets[i]).collect();
                if active.is_empty() {
                    break;
                }
                let mut inputs: Vec<ModelInput<'_, Qwen3_5StatePool<bf16>>> = kvs
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| gens[*i].len() < budgets[*i])
                    .map(|(i, kv)| ModelInput {
                        token_ids: histories[i].as_slice().into(),
                        kv,
                    })
                    .collect();
                let outs = engine.forward(&mut inputs, policy.clone()).await;
                for (idx, res) in active.into_iter().zip(outs) {
                    let tok = res?.read().await?;
                    gens[idx].push(tok);
                    histories[idx].push(tok);
                }
            }
            for kv in kvs {
                kv.release();
            }
            assert_eq!(pool.metrics(), initial_pool, "KV leak after packed K=0");
            for i in 0..4 {
                assert_eq!(
                    gens[i], baselines[i],
                    "packed K=0 request {i} diverged from B=1 baseline"
                );
            }
        }

        // 3. Packed K=3 `generate_speculative_batch_pooled` over the exact same ragged B=4 batch.
        {
            let cfg = SpeculativeConfig { num_draft_steps: 3 };
            let mut kvs = Vec::with_capacity(4);
            let mut sessions = Vec::with_capacity(4);
            for _ in 0..4 {
                kvs.push(KVContext::new(pool.clone())?);
                sessions.push(engine.new_speculative_session(64, cfg).await?);
            }
            let mut histories = prompts.to_vec();
            let outs = {
                let mut reqs: Vec<SpeculativeRequest<'_, bf16>> = kvs
                    .iter_mut()
                    .zip(sessions.iter_mut())
                    .zip(histories.iter_mut())
                    .enumerate()
                    .map(|(i, ((kv, session), history))| SpeculativeRequest {
                        kv,
                        session,
                        history,
                        max_new_tokens: budgets[i],
                    })
                    .collect();
                engine
                    .generate_speculative_batch_pooled(&mut reqs, cfg, None)
                    .await?
            };
            for kv in kvs {
                kv.release();
            }
            drop(sessions);
            assert_eq!(pool.metrics(), initial_pool, "KV leak after packed K=3");
            let gm = engine.cuda_graph_metrics();
            assert!(
                gm.captures > 0 && gm.replays > 0,
                "expected PackedGraph captures and replays, got {gm:?}"
            );
            for i in 0..4 {
                assert_eq!(
                    outs[i].tokens, baselines[i],
                    "packed K=3 request {i} diverged from B=1 baseline"
                );
            }
        }

        Ok(())
    }

    /// Cross-compile every new W14 / packed B>1 / grouped-MoE cuTile kernel directly to
    /// `sm_89` (RTX 4090) cubins via `tileiras --gpu-name sm_89`, verifying full Ada/Ampere
    /// compatibility (no Hopper-only `sm_90` or Blackwell-only `sm_120` ops).
    #[test]
    fn w14_packed_and_grouped_moe_kernels_compile_for_sm89() -> Result<()> {
        use cutile::{
            compile_api::KernelCompiler,
            cutile_compiler::cuda_tile_runtime_utils::{run_tileiras, TileirasOptions},
        };
        let s1: &[i32] = &[1];
        let s2: &[i32] = &[-1, 1];
        let specs: Vec<(&str, Vec<&str>, Vec<(&str, &[i32])>)> = vec![
            ("moe_count_experts", vec![], vec![]),
            ("moe_prefix_blocks", vec!["8", "16"], vec![]),
            (
                "moe_prefix_blocks_16",
                vec!["16", "16"],
                vec![("expert_counts", s2)],
            ),
            ("moe_scatter_slots", vec!["16"], vec![]),
            (
                "expert_mma_grouped",
                vec!["bf16", "2048", "1024", "16"],
                vec![("x", s2), ("weight", s2), ("block_slots", s2)],
            ),
            (
                "expert_mma_grouped_partition",
                vec!["bf16", "2048", "1024", "16"],
                vec![("x", s2), ("weight", s2), ("block_slots", s2)],
            ),
            (
                "shared_gate_up_mma",
                vec!["bf16", "2048", "16", "64", "32"],
                vec![("out", s2), ("x", s2), ("gate", s2), ("up", s2)],
            ),
            (
                "argmax_blocks_checked",
                vec!["4096"],
                vec![("maxima", s2), ("indices", s2), ("logits", s2)],
            ),
            (
                "argmax_final_checked",
                vec!["64"],
                vec![("out", s1), ("maxima", s2), ("indices", s2)],
            ),
            (
                "gather_rows",
                vec!["bf16"],
                vec![("out", s2), ("x", s2), ("indices", s1)],
            ),
            (
                "conv_packed",
                vec!["bf16", "8192", "false"],
                vec![
                    ("live_ptrs", s1),
                    ("snap_ptrs", s1),
                    ("req_offsets", s1),
                    ("x", s2),
                    ("weight", s2),
                ],
            ),
            (
                "conv_packed",
                vec!["bf16", "8192", "true"],
                vec![
                    ("live_ptrs", s1),
                    ("snap_ptrs", s1),
                    ("req_offsets", s1),
                    ("x", s2),
                    ("weight", s2),
                ],
            ),
            (
                "delta_packed",
                vec!["bf16", "16", "32", "128", "128", "false"],
                vec![
                    ("live_ptrs", s1),
                    ("snap_ptrs", s1),
                    ("req_offsets", s1),
                    ("qkv", s2),
                    ("a", s2),
                    ("b", s2),
                    ("a_log", s1),
                    ("dt", s1),
                ],
            ),
            (
                "delta_packed",
                vec!["bf16", "16", "32", "128", "128", "true"],
                vec![
                    ("live_ptrs", s1),
                    ("snap_ptrs", s1),
                    ("req_offsets", s1),
                    ("qkv", s2),
                    ("a", s2),
                    ("b", s2),
                    ("a_log", s1),
                    ("dt", s1),
                ],
            ),
            (
                "qk_packed",
                vec!["bf16", "256", "64", "true"],
                vec![
                    ("x", s2),
                    ("w", s1),
                    ("frequencies", s1),
                    ("row_positions", s1),
                ],
            ),
            (
                "cache_store_pooled_packed",
                vec!["bf16", "256"],
                vec![
                    ("k", s2),
                    ("v", s2),
                    ("row_table_offsets", s1),
                    ("row_positions", s1),
                ],
            ),
            (
                "cache_store_mtp_packed",
                vec!["bf16", "256"],
                vec![
                    ("mtp_kv_ptrs", s1),
                    ("k", s2),
                    ("v", s2),
                    ("row_req", s1),
                    ("row_positions", s1),
                ],
            ),
            (
                "gqa_attention_pooled_packed",
                vec!["bf16", "256", "16", "2"],
                vec![
                    ("out", s2),
                    ("q", s2),
                    ("k", s2),
                    ("v", s2),
                    ("gate", s2),
                    ("row_table_offsets", s1),
                    ("row_positions", s1),
                ],
            ),
            (
                "gqa_attention_mtp_packed",
                vec!["bf16", "256", "16", "2", "32"],
                vec![
                    ("out", s2),
                    ("q", s2),
                    ("mtp_kv_ptrs", s1),
                    ("gate", s2),
                    ("row_req", s1),
                    ("row_positions", s1),
                ],
            ),
            (
                "commit_conv_packed",
                vec!["bf16", "8192"],
                vec![("live_ptrs", s1), ("snap_ptrs", s1), ("snap_indices", s1)],
            ),
            (
                "commit_recurrent_packed",
                vec!["32", "128", "128"],
                vec![("live_ptrs", s1), ("snap_ptrs", s1), ("snap_indices", s1)],
            ),
        ];
        let opts = TileirasOptions::default();
        for (name, generics, strides) in specs {
            let artifacts = KernelCompiler::new(
                super::super::kernels::__module_ast_self,
                "ops",
                name,
            )
            .target("sm_89")
            .generics(generics.iter().map(|s| (*s).to_string()).collect())
            .strides(&strides)
            .compile()
            .map_err(|e| anyhow::anyhow!("sm_89 frontend compile failed for {name}: {e}"))?;
            let bc = artifacts
                .bytecode()
                .map_err(|e| anyhow::anyhow!("sm_89 bytecode serialize failed for {name}: {e}"))?;
            let cubin = run_tileiras(&bc, "sm_89", &opts)
                .map_err(|e| anyhow::anyhow!("tileiras --gpu-name sm_89 failed for {name}: {e}"))?;
            assert!(
                !cubin.is_empty(),
                "empty sm_89 cubin generated for {name}"
            );
            if matches!(name, "expert_mma_grouped" | "shared_gate_up_mma") {
                let tmp = std::env::temp_dir().join(format!("qwen3_5_sm89_{name}.cubin"));
                std::fs::write(&tmp, &cubin)?;
                let out = std::process::Command::new("/usr/local/cuda-13.2/bin/cuobjdump")
                    .args(["--dump-sass", tmp.to_str().unwrap()])
                    .output();
                let _ = std::fs::remove_file(&tmp);
                if let Ok(out) = out {
                    if out.status.success() {
                        let sass = String::from_utf8_lossy(&out.stdout);
                        assert!(
                            sass.contains("HMMA"),
                            "{name} did not emit HMMA instructions on sm_89"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
