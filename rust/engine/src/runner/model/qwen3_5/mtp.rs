//! Built-in Qwen3.5 Multi-Token Prediction (MTP) weights, KV state, and forward pass.
//!
//! Aligns with SGLang's `Qwen3_5ForCausalLMMTP` (`NEXTN`):
//! 1. `pre_fc_norm_embedding` / `pre_fc_norm_hidden` / `mtp.norm` use Qwen3.5's
//!    zero-centered `(1 + weight)` RMSNorm.
//! 2. Input hidden states are post-final-norm (`model.language_model.norm` from
//!    the target backbone, or `mtp.norm` from the previous chained MTP step).
//! 3. Features concatenate as `concat([norm(embed(ids)), norm(hidden)], dim=-1)`
//!    -> `mtp.fc` (`[H, 2*H]`, unquantized) -> 1 Full-Attention + MoE layer
//!    (`mtp.layers.0`) -> `mtp.norm` -> shared `lm_head`.

use anyhow::{ensure, Result};
use cuda_async::{
    device_buffer::DevicePointer,
    device_operation::{DeviceOp, ExecutionContext},
};
use cutile::{
    api,
    core::{bf16, ElementType},
    cuda_core::DeviceCopy,
    tensor::{PartitionMut, Tensor},
    tile_kernel::TileKernel,
    DType,
};

use crate::profiling::ScopedRange;

use super::{
    config::Qwen3_5TextConfig,
    constants::*,
    engine::{Layer, Norm},
    kernels,
    state::{retained_pointer, AttentionView},
    weights::LinearWeight,
    workspace::Scratch,
    Qwen3_5Engine,
};
use crate::runner::{
    loader::WeightElement,
    model::qwen2::kernels as shared,
};

/// Single-layer built-in MTP weights sharing `embed_tokens` and `lm_head` with the backbone.
pub(super) struct MtpWeights<T: DType> {
    pub pre_fc_norm_embedding: Norm,
    pub pre_fc_norm_hidden: Norm,
    pub fc: LinearWeight<T>,
    pub layer: Layer<T>,
    pub norm: Norm,
    pub weight_bytes: usize,
}

/// Per-sequence 1-layer Full-Attention KV state owned by MTP speculative decoding.
///
/// MTP has no DeltaNet/GDN recurrent state, so rollback is an O(1) length truncation.
pub struct MtpState<T: DType = bf16> {
    k: Tensor<T>,
    v: Tensor<T>,
    ready_len: usize,
    max_seq_len: usize,
}

impl<T: DType + DeviceCopy + ElementType> MtpState<T> {
    pub(super) unsafe fn allocate(
        config: &Qwen3_5TextConfig,
        max_seq_len: usize,
        exec: &ExecutionContext,
    ) -> Result<Self> {
        let width = config.num_key_value_heads * ATTENTION_HEAD_DIM;
        Ok(Self {
            k: api::zeros(&[max_seq_len, width]).execute(exec)?,
            v: api::zeros(&[max_seq_len, width]).execute(exec)?,
            ready_len: 0,
            max_seq_len,
        })
    }

    pub fn ready_len(&self) -> usize {
        self.ready_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn byte_len(&self) -> usize {
        self.k.num_bytes() + self.v.num_bytes()
    }

    /// Truncate logical MTP KV length in O(1) with zero GPU copies.
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        ensure!(
            new_len <= self.ready_len,
            "cannot truncate MTP KV from {} to {}",
            self.ready_len,
            new_len
        );
        self.ready_len = new_len;
        Ok(())
    }

    pub(super) unsafe fn store_and_view(
        &mut self,
        start_pos: usize,
        k: &Tensor<T>,
        v: &Tensor<T>,
        exec: &ExecutionContext,
    ) -> Result<AttentionView<T>> {
        ensure!(
            k.shape() == v.shape() && k.shape().len() == 2,
            "MTP KV input shape mismatch"
        );
        let rows = k.shape()[0] as usize;
        ensure!(
            start_pos + rows <= self.max_seq_len,
            "MTP KV capacity exceeded: {} + {} > {}",
            start_pos,
            rows,
            self.max_seq_len
        );
        ensure!(
            k.shape()[1] == self.k.shape()[1],
            "MTP KV width differs from cache"
        );
        let heads = k.shape()[1] as usize / ATTENTION_HEAD_DIM;
        for (dst, src) in [(&mut self.k, k), (&mut self.v, v)] {
            kernels::cache_v(retained_pointer(dst, exec)?, src, start_pos as i32)
                .generics(vec![T::DTYPE.to_string(), ATTENTION_HEAD_DIM.to_string()])
                .grid((rows as u32, heads as u32, 1))
                .execute(exec)?;
        }
        Ok(AttentionView {
            k: self.k.into_shared_alias(),
            v: self.v.into_shared_alias(),
            table: DevicePointer::from_cu_deviceptr(0),
            table_offset: 0,
            pooled: false,
        })
    }

    pub(super) fn set_ready_len(&mut self, new_len: usize) -> Result<()> {
        ensure!(
            new_len <= self.max_seq_len,
            "MTP KV ready_len {new_len} exceeds capacity {}",
            self.max_seq_len
        );
        self.ready_len = new_len;
        Ok(())
    }

    pub(super) unsafe fn kv_ptrs(&mut self, exec: &ExecutionContext) -> Result<(u64, u64)> {
        let k_ptr = retained_pointer(&mut self.k, exec)?.cu_deviceptr();
        let v_ptr = retained_pointer(&mut self.v, exec)?.cu_deviceptr();
        ensure!(
            k_ptr % 16 == 0 && v_ptr % 16 == 0,
            "MTP KV pointers must be 16-byte aligned"
        );
        Ok((k_ptr, v_ptr))
    }
}

/// Escaped GPU outputs from one MTP forward (draft-extend or 1-step draft decode).
pub(super) struct MtpStepOutput<T: DType> {
    /// Post-`mtp.norm` last-row hidden state `[1, H]`, fed into the next chained draft step.
    pub hidden: Tensor<T>,
    /// Last-row FP32 logits `[1, vocab_size]`.
    pub logits: Tensor<f32>,
    /// Greedy argmax token `[1]`.
    pub token: Tensor<i32>,
}

impl<T: WeightElement + ElementType> Qwen3_5Engine<T> {
    /// Execute one MTP forward over `rows` tokens starting at `start_pos`.
    ///
    /// - During draft-extend (after prefill or target verify): `rows >= 1`,
    ///   `ids` are shifted left by 1 with the newly confirmed target token at the end,
    ///   and `hidden` holds the corresponding post-norm target hidden states.
    /// - During chained draft decode (`step >= 2`): `rows == 1`, `ids` is the
    ///   previously proposed draft token, and `hidden` is the previous MTP step's
    ///   post-`mtp.norm` hidden state.
    pub(super) unsafe fn compute_mtp(
        &self,
        ids: &Tensor<u32>,
        hidden: &Tensor<T>,
        mtp_state: &mut MtpState<T>,
        start_pos: usize,
        scratch: &mut Scratch<T>,
        exec: &ExecutionContext,
    ) -> Result<MtpStepOutput<T>> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP weights are not loaded"))?;
        let _range = ScopedRange::new(c"qwen3_5.mtp.compute");
        scratch.retain(exec)?;
        scratch.reset();

        let c = &self.local_config.text_config;
        let h = c.hidden_size;
        let rows = ids.shape()[0] as usize;
        ensure!(
            hidden.shape() == [rows as i32, h as i32],
            "MTP hidden shape {:?} does not match [{rows}, {h}]",
            hidden.shape()
        );

        // Bank 2 global slots: [0] = x (input/output hidden), [1] = residual.
        let mut x = scratch.activation(&[rows, h], exec)?;
        let mut residual = scratch.activation(&[rows, h], exec)?;

        // 1. Embed tokens, normalize both streams, concatenate [embed, hidden] -> [rows, 2H], project via mtp.fc.
        scratch.layer(false);
        {
            let _emb = ScopedRange::new(c"qwen3_5.mtp.embedding");
            let mut emb = scratch.activation(&[rows, h], exec)?;
            shared::embedding(
                (&mut emb).partition([1, SHARED_POINTWISE_COLUMNS]),
                ids,
                self.embedding.clone(),
            )
            .generics(vec![T::DTYPE.to_string()])
            .execute(exec)?;

            let e_norm = super::engine::normalize(
                scratch,
                &*emb,
                mtp.pre_fc_norm_embedding.clone(),
                c.rms_norm_eps,
                exec,
            )?;
            let h_norm = super::engine::normalize(
                scratch,
                hidden,
                mtp.pre_fc_norm_hidden.clone(),
                c.rms_norm_eps,
                exec,
            )?;
            let mut cat = scratch.activation(&[rows, 2 * h], exec)?;
            {
                let _cat = ScopedRange::new(c"qwen3_5.mtp.concat_2h");
                let out = retained_pointer(&mut cat, exec)?;
                kernels::concat_2h(out, &*e_norm, &*h_norm)
                    .generics(vec![T::DTYPE.to_string(), h.to_string()])
                    .grid((rows as u32, (h / POINTWISE_COLUMNS) as u32, 1))
                    .execute(exec)?;
            }
            let projected = super::engine::linear(scratch, &*cat, mtp.fc.clone(), exec)?;
            // Copy projected [rows, h] into global slot x.
            cutile::cuda_core::memcpy_dtod_async::<T>(
                x.device_pointer().cu_deviceptr(),
                projected.device_pointer().cu_deviceptr(),
                x.size(),
                exec.get_cuda_stream(),
            )?;
        }

        // 2. Single Full-Attention + MoE layer (`mtp.layers.0`).
        scratch.layer(true);
        self.run_eager_attention_moe_layer(
            scratch,
            &mut x,
            &mut residual,
            &mtp.layer,
            start_pos,
            |k, v| mtp_state.store_and_view(start_pos, k, v, exec),
            exec,
        )?;

        // 3. Last-row MTP norm + shared lm_head + argmax.
        let _head = ScopedRange::new(c"qwen3_5.mtp.head");
        scratch.head();
        let mut last = scratch.activation(&[1, h], exec)?;
        kernels::last_row((&mut last).partition([1, POINTWISE_COLUMNS]), &*x)
            .generics(vec![T::DTYPE.to_string()])
            .execute(exec)?;
        let normed = super::engine::normalize(
            scratch,
            &*last,
            mtp.norm.clone(),
            c.rms_norm_eps,
            exec,
        )?;
        let (logits, token) = self.lm_head_and_argmax(scratch, &*normed, exec)?;
        Ok(MtpStepOutput {
            hidden: normed.escape(),
            logits,
            token,
        })
    }

    /// Execute one packed multi-request MTP forward over ragged `total_rows` tokens
    /// across `batch_size` requests (both packed `draft_extend` and packed `draft_decode`).
    ///
    /// Returns `(out_hidden[B, H], logits[B, V], tokens[B])` gathered at `last_row_indices`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn compute_mtp_packed(
        &self,
        ids: &Tensor<u32>,
        hidden: &Tensor<T>,
        hidden_row_indices: Option<&[i32]>,
        mtp_states: &mut [&mut MtpState<T>],
        row_req: &[i32],
        row_positions: &[i32],
        last_row_indices: &[i32],
        scratch: &mut Scratch<T>,
        exec: &ExecutionContext,
    ) -> Result<MtpStepOutput<T>> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP weights are not loaded"))?;
        let _range = ScopedRange::new(c"qwen3_5.mtp.compute_packed");
        scratch.retain(exec)?;
        scratch.reset();

        let c = &self.local_config.text_config;
        let h = c.hidden_size;
        let rows = ids.shape()[0] as usize;
        let b = mtp_states.len();
        ensure!(
            b > 0
                && row_req.len() == rows
                && row_positions.len() == rows
                && last_row_indices.len() == b
                && hidden.shape()[1] == h as i32
                && match hidden_row_indices {
                    Some(idx) => idx.len() == rows,
                    None => hidden.shape()[0] == rows as i32,
                },
            "packed MTP metadata shape mismatch"
        );

        let mut kv_ptrs = Vec::with_capacity(b * 2);
        for (req_idx, st) in mtp_states.iter_mut().enumerate() {
            let max_pos = row_req
                .iter()
                .zip(row_positions.iter())
                .filter(|(&r, _)| r as usize == req_idx)
                .map(|(_, &p)| p as usize)
                .max()
                .unwrap_or(0);
            ensure!(
                max_pos < st.max_seq_len(),
                "packed MTP KV capacity exceeded for req {req_idx}: {max_pos} >= {}",
                st.max_seq_len()
            );
            let (kp, vp) = st.kv_ptrs(exec)?;
            kv_ptrs.push(kp);
            kv_ptrs.push(vp);
        }
        let mtp_kv_ptrs = self.u64_uploads.upload_iter(kv_ptrs, exec)?;
        let row_req_t = self
            .i32_uploads
            .upload_iter(row_req.iter().copied(), exec)?;
        let row_pos_t = self
            .i32_uploads
            .upload_iter(row_positions.iter().copied(), exec)?;
        let last_idx_t = self
            .i32_uploads
            .upload_iter(last_row_indices.iter().copied(), exec)?;

        let mut x = scratch.activation(&[rows, h], exec)?;
        let mut residual = scratch.activation(&[rows, h], exec)?;

        scratch.layer(false);
        {
            let _emb = ScopedRange::new(c"qwen3_5.mtp.embedding");
            let mut emb = scratch.activation(&[rows, h], exec)?;
            shared::embedding(
                (&mut emb).partition([1, SHARED_POINTWISE_COLUMNS]),
                ids,
                self.embedding.clone(),
            )
            .generics(vec![T::DTYPE.to_string()])
            .execute(exec)?;

            let e_norm = super::engine::normalize(
                scratch,
                &*emb,
                mtp.pre_fc_norm_embedding.clone(),
                c.rms_norm_eps,
                exec,
            )?;
            let gathered_hidden = if let Some(src_rows) = hidden_row_indices {
                let src_idx_t = self.i32_uploads.upload_iter(src_rows.iter().copied(), exec)?;
                let mut gathered = scratch.activation(&[rows, h], exec)?;
                kernels::gather_rows(
                    (&mut gathered).partition([1, POINTWISE_COLUMNS]),
                    hidden,
                    &*src_idx_t,
                )
                .generics(vec![T::DTYPE.to_string()])
                .execute(exec)?;
                Some(gathered)
            } else {
                None
            };
            let hidden_in: &Tensor<T> = gathered_hidden.as_deref().unwrap_or(hidden);
            let h_norm = super::engine::normalize(
                scratch,
                hidden_in,
                mtp.pre_fc_norm_hidden.clone(),
                c.rms_norm_eps,
                exec,
            )?;
            let mut cat = scratch.activation(&[rows, 2 * h], exec)?;
            {
                let out = retained_pointer(&mut cat, exec)?;
                kernels::concat_2h(out, &*e_norm, &*h_norm)
                    .generics(vec![T::DTYPE.to_string(), h.to_string()])
                    .grid((rows as u32, (h / POINTWISE_COLUMNS) as u32, 1))
                    .execute(exec)?;
            }
            let projected = super::engine::linear(scratch, &*cat, mtp.fc.clone(), exec)?;
            cutile::cuda_core::memcpy_dtod_async::<T>(
                x.device_pointer().cu_deviceptr(),
                projected.device_pointer().cu_deviceptr(),
                x.size(),
                exec.get_cuda_stream(),
            )?;
        }

        scratch.layer(true);
        self.run_packed_mtp_attention_moe_layer(
            scratch,
            &mut x,
            &mut residual,
            &mtp.layer,
            &mtp_kv_ptrs,
            &row_req_t,
            &row_pos_t,
            exec,
        )?;

        let _head = ScopedRange::new(c"qwen3_5.mtp.head");
        scratch.head();
        let mut gathered = scratch.activation(&[b, h], exec)?;
        kernels::gather_rows(
            (&mut gathered).partition([1, POINTWISE_COLUMNS]),
            &*x,
            &*last_idx_t,
        )
        .generics(vec![T::DTYPE.to_string()])
        .execute(exec)?;
        let normed = super::engine::normalize(
            scratch,
            &*gathered,
            mtp.norm.clone(),
            c.rms_norm_eps,
            exec,
        )?;
        let (logits, token) = self.lm_head_and_argmax(scratch, &*normed, exec)?;
        Ok(MtpStepOutput {
            hidden: normed.escape(),
            logits,
            token,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn read_f32_file(path: &std::path::Path) -> Result<Vec<f32>> {
        let bytes = std::fs::read(path)?;
        ensure!(bytes.len() % 4 == 0, "f32 file length must be a multiple of 4");
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn logit_stats(actual: &[f32], expected: &[f32]) -> (f32, f32, f64, usize, usize) {
        assert_eq!(actual.len(), expected.len());
        let mut max_abs = 0.0f32;
        let mut sum_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut dot = 0.0f64;
        let mut act_sq = 0.0f64;
        let mut act_arg = 0usize;
        let mut ref_arg = 0usize;
        let mut act_max = f32::NEG_INFINITY;
        let mut ref_max = f32::NEG_INFINITY;
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            sum_sq += (diff as f64) * (diff as f64);
            ref_sq += (e as f64) * (e as f64);
            act_sq += (a as f64) * (a as f64);
            dot += (a as f64) * (e as f64);
            if a > act_max {
                act_max = a;
                act_arg = i;
            }
            if e > ref_max {
                ref_max = e;
                ref_arg = i;
            }
        }
        let rel_rms = (sum_sq.sqrt() / ref_sq.sqrt().max(1e-12)) as f32;
        let cosine = dot / (act_sq.sqrt() * ref_sq.sqrt()).max(1e-12);
        (max_abs, rel_rms, cosine, act_arg, ref_arg)
    }

    #[tokio::test]
    async fn mtp_matches_pytorch_reference_on_tiny_fixture() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("artifacts/qwen3_5/tiny_mtp");
        if !dir.join("ref.f32").exists() {
            eprintln!("skipping tiny_mtp reference check (fixture not generated)");
            return Ok(());
        }
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(&dir, &policy).await?;
        assert!(engine.has_mtp());
        assert!(engine.mtp_weight_bytes() > 0);
        let ids = [1u32, 7, 9, 3, 12];
        let mut ctx = engine.new_context(32).await?;
        let mut mtp = engine.new_mtp_state(32).await?;
        let (target_tok, target_logits, draft_toks, draft_logits) = engine
            .prefill_and_draft_with_logits(&ids, &mut ctx, &mut mtp, 3)
            .await?;
        assert_eq!(mtp.ready_len(), ids.len() + 2);
        mtp.truncate(ids.len())?;
        assert_eq!(mtp.ready_len(), ids.len());

        let ref_target = read_f32_file(&dir.join("ref.f32"))?;
        let (t_max, t_rel, t_cos, t_a, t_r) = logit_stats(&target_logits, &ref_target);
        eprintln!(
            "[tiny_mtp target] max_abs={t_max:.6} rel_rms={t_rel:.6} cos={t_cos:.6} argmax={t_a} vs {t_r}"
        );
        assert_eq!(target_tok as usize, t_r);
        assert!(t_max < 1e-2, "target max_abs={t_max}");

        for step in 1..=3 {
            let ref_mtp = read_f32_file(&dir.join(format!("ref.mtp{step}.f32")))?;
            let (m_max, m_rel, m_cos, m_a, m_r) = logit_stats(&draft_logits[step - 1], &ref_mtp);
            eprintln!(
                "[tiny_mtp step {step}] max_abs={m_max:.6} rel_rms={m_rel:.6} cos={m_cos:.6} argmax={m_a} vs {m_r}"
            );
            assert_eq!(draft_toks[step - 1] as usize, m_r);
            assert!(m_max < 2e-2, "mtp step {step} max_abs={m_max}");
        }
        Ok(())
    }

    #[tokio::test]
    #[ignore]
    async fn real_35b_bf16_mtp_alignment_and_draft_acceptance() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let model_dir = PathBuf::from(
            std::env::var("QWEN35_MODEL")
                .unwrap_or_else(|_| "/root/autodl-tmp/now/models/Qwen3.5-35B-A3B".into()),
        );
        let policy = cuda_async::device_context::global_policy(0)?;
        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(&model_dir, &policy).await?;
        eprintln!(
            "[35B BF16] backbone={} bytes, mtp={} bytes",
            engine.weight_bytes(),
            engine.mtp_weight_bytes()
        );
        let prompt = "<|im_start|>user\nWrite a one-line Rust function add(a: i32, b: i32) -> i32.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let encoding = engine
            .tokenizer()
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids: Vec<u32> = encoding.get_ids().to_vec();
        let mut ctx = engine.new_context(ids.len() + 16).await?;
        let mut mtp = engine.new_mtp_state(ids.len() + 16).await?;
        let (t0, _t_logits, drafts, _d_logits) = engine
            .prefill_and_draft_with_logits(&ids, &mut ctx, &mut mtp, 3)
            .await?;

        // Step target model greedily over [t0, drafts[0], drafts[1], drafts[2]] to measure real acceptance!
        let mut history = ids.clone();
        history.push(t0);
        let mut target_nexts = Vec::new();
        for i in 0..3 {
            let (v, _) = engine.step_with_logits(&history, &mut ctx).await?;
            target_nexts.push(v);
            history.push(drafts[i]);
        }
        let accepted = drafts
            .iter()
            .zip(target_nexts.iter())
            .take_while(|(d, v)| d == v)
            .count();
        eprintln!(
            "[35B BF16 MTP] t0={t0} drafts={drafts:?} target_nexts={target_nexts:?} accepted={accepted}/3"
        );
        assert!(
            accepted >= 1,
            "expected real 35B MTP to accept at least 1 draft token on code prompt, got 0 (drafts={drafts:?}, target={target_nexts:?})"
        );
        Ok(())
    }
}
