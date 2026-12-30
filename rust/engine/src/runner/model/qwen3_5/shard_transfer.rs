//! Direct rank-local shard export/import over `runner::transfer` host buffers.
//!
//! Uses `Qwen3_5StateCopyPlan` so source rank fragments transfer directly into
//! destination rank offsets without assembling a dense canonical CPU snapshot.

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use cuda_async::device_operation::{value, with_context, DeviceOp, ExecutionContext};
use cutile::{core::ElementType, cuda_core::memcpy_htod_async, tensor::Tensor, DType};

use super::{
    constants::*,
    state::{retained_pointer, LayerState},
    state_layout::{element_bytes, maps},
    Qwen3_5Config, Qwen3_5Context, Qwen3_5Engine, Qwen3_5LayerType, Qwen3_5ParallelConfig,
    Qwen3_5ParallelEngine, Qwen3_5ParallelSessionState, Qwen3_5ParallelStatePool,
    Qwen3_5StateCopyPlan, Qwen3_5StatePool,
};
use crate::{
    runner::{
        kv_pool::{KVContext, KVPool, NaiveContextState, NaiveKVPool},
        loader::WeightElement,
        model::{api::CausalModel, readback::Readback},
        transfer::{
            HostStagingPool, LocalRegions, TransferBlock, TransferId, TransferManifest,
            TransferRegion,
        },
    },
    scheduler::CacheNamespace,
};

pub const SHARD_TRANSFER_SCHEMA_VERSION: u32 = 1;

struct RankBufferLayout {
    rank_bytes: Vec<usize>,
    component_offsets: Vec<Vec<[usize; 2]>>,
    component_lengths: Vec<Vec<[usize; 2]>>,
}

fn compute_rank_buffer_layout<T: DType>(
    config: &Qwen3_5Config,
    layout: Qwen3_5ParallelConfig,
    tokens: usize,
) -> Result<RankBufferLayout> {
    config.validate()?;
    ensure!(
        tokens > 0 && tokens <= config.text_config.max_position_embeddings,
        "invalid shard transfer token length"
    );
    layout.partition(0).local_config(config)?;
    let num_layers = config.text_config.layer_types.len();
    let mut rank_bytes = Vec::with_capacity(layout.tp_size);
    let mut component_offsets = Vec::with_capacity(layout.tp_size);
    let mut component_lengths = Vec::with_capacity(layout.tp_size);
    for rank in 0..layout.tp_size {
        let mut cursor = 0usize;
        let mut layer_offsets = Vec::with_capacity(num_layers);
        let mut layer_lengths = Vec::with_capacity(num_layers);
        for &kind in &config.text_config.layer_types {
            let mappings = maps(config, layout.partition(rank), kind, tokens)?;
            let mut offs = [0usize; 2];
            let mut lens = [0usize; 2];
            for (comp, map) in mappings.into_iter().enumerate() {
                let width = element_bytes::<T>(kind, comp);
                let len = map
                    .shape
                    .iter()
                    .try_fold(width, |n, d| n.checked_mul(*d))
                    .context("rank shard byte count overflow")?;
                offs[comp] = cursor;
                lens[comp] = len;
                cursor = cursor
                    .checked_add(len)
                    .context("rank buffer byte total overflow")?;
            }
            layer_offsets.push(offs);
            layer_lengths.push(lens);
        }
        rank_bytes.push(cursor);
        component_offsets.push(layer_offsets);
        component_lengths.push(layer_lengths);
    }
    Ok(RankBufferLayout {
        rank_bytes,
        component_offsets,
        component_lengths,
    })
}

/// Build a direct shard-to-shard `TransferManifest` from `Qwen3_5StateCopyPlan`.
pub fn build_shard_transfer_manifest<T: DType>(
    config: &Qwen3_5Config,
    source: Qwen3_5ParallelConfig,
    destination: Qwen3_5ParallelConfig,
    tokens: usize,
    transfer: TransferId,
    namespace: CacheNamespace,
) -> Result<TransferManifest> {
    let plan = Qwen3_5StateCopyPlan::new::<T>(config, source, destination, tokens)?;
    let src_layout = compute_rank_buffer_layout::<T>(config, source, tokens)?;
    let dst_layout = compute_rank_buffer_layout::<T>(config, destination, tokens)?;
    let mut blocks = Vec::new();
    for b in plan.blocks() {
        let comp = b.component.index();
        let src_base = src_layout.component_offsets[b.source_rank][b.layer][comp];
        let dst_base = dst_layout.component_offsets[b.destination_rank][b.layer][comp];
        for row in 0..b.rows {
            blocks.push(TransferBlock {
                source_region: b.source_rank,
                source_offset: src_base + b.source_offset + row * b.source_stride,
                destination_region: b.destination_rank,
                destination_offset: dst_base + b.destination_offset + row * b.destination_stride,
                byte_len: b.byte_len,
            });
        }
    }
    Ok(TransferManifest {
        transfer,
        namespace,
        schema_version: SHARD_TRANSFER_SCHEMA_VERSION,
        layout_tag: shard_layout_tag::<T>(source, destination, tokens),
        blocks,
    })
}

pub fn shard_layout_tag<T: DType>(
    source: Qwen3_5ParallelConfig,
    destination: Qwen3_5ParallelConfig,
    tokens: usize,
) -> String {
    format!(
        "qwen3_5:{}:{}x{}x{}->{}x{}x{}:tokens={}",
        T::DTYPE,
        source.tp_size,
        source.attention_tp_size,
        source.ep_size,
        destination.tp_size,
        destination.attention_tp_size,
        destination.ep_size,
        tokens
    )
}

impl<T: WeightElement + ElementType> Qwen3_5Engine<T> {
    async fn export_pooled_rank_region(
        &self,
        state: &mut Qwen3_5Context<T>,
        pool: &NaiveKVPool<T>,
        kv: &NaiveContextState,
        total_bytes: usize,
        offsets: &[[usize; 2]],
        lengths: &[[usize; 2]],
        staging_pool: &HostStagingPool,
        lease: Option<Arc<dyn Send + Sync>>,
    ) -> Result<TransferRegion> {
        ensure!(
            Arc::ptr_eq(&state.owner, &self.owner)
                && state.is_valid()
                && state.pending.is_none()
                && !state.history.is_empty(),
            "shard export requires nonempty valid committed state"
        );
        let tokens = state.history.len();
        state.valid = false;
        let readbacks: Vec<[Readback<u8>; 2]> = with_context(|exec| {
            value((|| -> Result<_> {
                let mut out = Vec::with_capacity(state.layers.len());
                for (layer_idx, layer) in state.layers.iter().enumerate() {
                    let pair = unsafe {
                        match layer {
                            LayerState::Delta { conv, recurrent } => [
                                self.enqueue_bytes(conv, lengths[layer_idx][0], exec)?,
                                self.enqueue_bytes(recurrent, lengths[layer_idx][1], exec)?,
                            ],
                            LayerState::PooledAttention { index } => {
                                let (k, v) = pool.gather_layer(kv, *index, 0..tokens, exec)?;
                                [
                                    self.enqueue_bytes(&k, lengths[layer_idx][0], exec)?,
                                    self.enqueue_bytes(&v, lengths[layer_idx][1], exec)?,
                                ]
                            }
                            LayerState::Attention { .. } => {
                                anyhow::bail!("expected pooled attention layer for shard export")
                            }
                        }
                    };
                    out.push(pair);
                }
                Ok(out)
            })())
        })
        .schedule(&self.policy)?
        .await??;
        let mut slot = staging_pool
            .allocate(total_bytes)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let dst = slot.as_mut_slice();
        for (layer_idx, [a, b]) in readbacks.into_iter().enumerate() {
            for (comp, rb) in [a, b].into_iter().enumerate() {
                let off = offsets[layer_idx][comp];
                let len = lengths[layer_idx][comp];
                ensure!(rb.as_slice().len() == len, "rank readback byte mismatch");
                dst[off..off + len].copy_from_slice(rb.as_slice());
            }
        }
        let region = slot
            .into_transfer_region(lease)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        state.valid = true;
        Ok(region)
    }

    unsafe fn enqueue_bytes<U: DType>(
        &self,
        tensor: &Tensor<U>,
        count: usize,
        exec: &ExecutionContext,
    ) -> Result<Readback<u8>> {
        let source = tensor
            .into_shared_alias()
            .reinterpret::<u8>(&[tensor.size() * size_of::<U>()])?;
        Ok(self.state_readbacks.enqueue_prefix(source, count, exec)?)
    }

    async fn import_pooled_rank_buffer(
        &self,
        bytes: &[u8],
        tokens: &[u32],
        offsets: &[[usize; 2]],
        lengths: &[[usize; 2]],
        pool: Arc<Qwen3_5StatePool<T>>,
    ) -> Result<KVContext<Qwen3_5StatePool<T>>> {
        ensure!(
            Arc::ptr_eq(&pool.owner, &self.owner),
            "destination pool belongs to another engine"
        );
        let len = tokens.len();
        let mut state = pool.alloc_state()?;
        let offsets = offsets.to_vec();
        let lengths = lengths.to_vec();
        with_context(|exec| {
            value((|| -> Result<()> {
                pool.prepare_append(&mut state, 0..len, exec)?;
                let context = state.context.as_mut().unwrap();
                context.valid = false;
                for (layer_idx, (dst_layer, &kind)) in context
                    .layers
                    .iter_mut()
                    .zip(&self.execution_config().layer_types)
                    .enumerate()
                {
                    unsafe {
                        match (dst_layer, kind) {
                            (
                                LayerState::Delta { conv, recurrent },
                                Qwen3_5LayerType::LinearAttention,
                            ) => {
                                let off0 = offsets[layer_idx][0];
                                let len0 = lengths[layer_idx][0];
                                self.write_bytes(conv, &bytes[off0..off0 + len0], exec)?;
                                let off1 = offsets[layer_idx][1];
                                let len1 = lengths[layer_idx][1];
                                self.write_bytes(recurrent, &bytes[off1..off1 + len1], exec)?;
                            }
                            (
                                LayerState::PooledAttention { index },
                                Qwen3_5LayerType::FullAttention,
                            ) => {
                                let shape = [
                                    len,
                                    self.execution_config().num_key_value_heads
                                        * ATTENTION_HEAD_DIM,
                                ];
                                let mut key = cutile::api::zeros::<T>(&shape).execute(exec)?;
                                let mut val = cutile::api::zeros::<T>(&shape).execute(exec)?;
                                let off0 = offsets[layer_idx][0];
                                let len0 = lengths[layer_idx][0];
                                self.write_bytes(&mut key, &bytes[off0..off0 + len0], exec)?;
                                let off1 = offsets[layer_idx][1];
                                let len1 = lengths[layer_idx][1];
                                self.write_bytes(&mut val, &bytes[off1..off1 + len1], exec)?;
                                let dst =
                                    pool.kv.write_view(&mut state.kv, *index, 0..len, exec)?;
                                pool.kv.store(dst, key.slice(&[])?, val.slice(&[])?)?;
                            }
                            _ => anyhow::bail!("destination shard layer kind mismatch"),
                        }
                    }
                }
                Ok(())
            })())
        })
        .schedule(&self.policy)?
        .await??;
        let context = state.context.as_mut().unwrap();
        context.history = tokens.to_vec();
        context.valid = true;
        Ok(KVContext::from_imported(pool, state, len)?)
    }

    unsafe fn write_bytes<U: DType>(
        &self,
        dst: &mut Tensor<U>,
        src: &[u8],
        exec: &ExecutionContext,
    ) -> Result<()> {
        ensure!(
            src.len() <= dst.size() * size_of::<U>(),
            "shard buffer exceeds destination tensor allocation"
        );
        let ptr = retained_pointer(dst, exec)?.cu_deviceptr();
        let staging = self.state_readbacks.stage_host(src, exec)?;
        memcpy_htod_async(ptr, staging.as_ptr(), staging.len(), exec.get_cuda_stream())?;
        Ok(())
    }
}

impl<T: WeightElement + ElementType> Qwen3_5ParallelEngine<T> {
    pub fn parallel_config(&self) -> Qwen3_5ParallelConfig {
        let p = self.ranks[0].partition;
        Qwen3_5ParallelConfig {
            tp_size: self.ranks.len(),
            attention_tp_size: p.attention_size,
            ep_size: p.ep_size,
        }
    }

    /// Maximum per-rank transfer byte size for `max_seq_len` committed tokens,
    /// used to size a pre-registered `HostStagingPool` once at startup.
    pub fn max_rank_transfer_bytes(&self, max_seq_len: usize) -> Result<usize> {
        let layout =
            compute_rank_buffer_layout::<T>(self.config(), self.parallel_config(), max_seq_len)?;
        layout
            .rank_bytes
            .into_iter()
            .max()
            .context("empty parallel rank group")
    }

    /// Export committed rank-local pooled GPU state directly into per-rank slices
    /// checked out from the pre-registered `staging_pool`, along with a direct
    /// shard-to-shard `TransferManifest` (no canonical CPU aggregation).
    /// Never holds `admission` across network transfer.
    pub async fn export_pooled_shard_buffers(
        &self,
        state: &mut KVContext<Qwen3_5ParallelStatePool<T>>,
        destination_layout: Qwen3_5ParallelConfig,
        transfer: TransferId,
        namespace: CacheNamespace,
        source_lease: Option<Arc<dyn Send + Sync>>,
        staging_pool: &HostStagingPool,
    ) -> Result<(TransferManifest, LocalRegions, Vec<u32>)> {
        self.collective.check()?;
        ensure!(
            state.has_owned_pool_state()
                && !state.is_pending()
                && Arc::ptr_eq(&state.state().domain, &self.collective)
                && state.state().ranks.len() == self.ranks.len(),
            "invalid pooled source domain context for shard export"
        );
        let ready = state.ready_len();
        ensure!(ready > 0, "cannot export empty pooled state");
        let src_layout = self.parallel_config();
        let layout = compute_rank_buffer_layout::<T>(self.config(), src_layout, ready)?;
        let manifest = build_shard_transfer_manifest::<T>(
            self.config(),
            src_layout,
            destination_layout,
            ready,
            transfer,
            namespace,
        )?;
        let mut history: Option<Vec<u32>> = None;
        let mut regions = Vec::with_capacity(self.ranks.len());
        for (rank_idx, (engine, rank_kv)) in self
            .ranks
            .iter()
            .zip(&mut state.state_mut().ranks)
            .enumerate()
        {
            ensure!(
                rank_kv.has_owned_pool_state()
                    && !rank_kv.is_pending()
                    && rank_kv.ready_len() == ready,
                "invalid pooled rank progress for shard export"
            );
            let local_pool = rank_kv.pool().clone();
            ensure!(
                Arc::ptr_eq(&local_pool.owner, &engine.owner),
                "source rank pool owner mismatch"
            );
            let raw = rank_kv.state_mut();
            let context = raw
                .context
                .as_mut()
                .context("missing source hybrid state")?;
            ensure!(
                context.ready_len() == ready,
                "hybrid source progress mismatch"
            );
            if let Some(prev) = &history {
                ensure!(*prev == context.history, "source ranks disagree on history");
            } else {
                history = Some(context.history.clone());
            }
            let lease = if rank_idx == 0 {
                source_lease.clone()
            } else {
                None
            };
            let region = engine
                .export_pooled_rank_region(
                    context,
                    &local_pool.kv,
                    &raw.kv,
                    layout.rank_bytes[rank_idx],
                    &layout.component_offsets[rank_idx],
                    &layout.component_lengths[rank_idx],
                    staging_pool,
                    lease,
                )
                .await?;
            regions.push(region);
        }
        let history = history.context("empty parallel rank group")?;
        let local_regions =
            LocalRegions::new(regions).map_err(|e| anyhow::anyhow!(e.to_string()))?;
        Ok((manifest, local_regions, history))
    }

    /// Check out per-rank receive slices from the pre-registered `staging_pool`
    /// sized for this engine's rank layout (zero per-request allocation or
    /// transport memory registration).
    pub fn allocate_pooled_receive_buffers(
        &self,
        tokens: usize,
        lease: Option<Arc<dyn Send + Sync>>,
        staging_pool: &HostStagingPool,
    ) -> Result<LocalRegions> {
        let layout =
            compute_rank_buffer_layout::<T>(self.config(), self.parallel_config(), tokens)?;
        let mut regions = Vec::with_capacity(layout.rank_bytes.len());
        for (idx, bytes) in layout.rank_bytes.into_iter().enumerate() {
            let reg_lease = if idx == 0 { lease.clone() } else { None };
            let region = staging_pool
                .allocate(bytes)
                .and_then(|slot| slot.into_transfer_region(reg_lease))
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            regions.push(region);
        }
        LocalRegions::new(regions).map_err(|e| anyhow::anyhow!(e.to_string()))
    }

    /// Restore received per-rank host buffers into a fresh destination-owned pool
    /// context and wait for GPU H2D completion before returning.
    pub async fn import_pooled_shard_buffers(
        &self,
        regions: &LocalRegions,
        tokens: &[u32],
        pool: Arc<Qwen3_5ParallelStatePool<T>>,
    ) -> Result<KVContext<Qwen3_5ParallelStatePool<T>>> {
        self.collective.check()?;
        ensure!(
            Arc::ptr_eq(&pool.domain, &self.collective),
            "destination parallel pool belongs to another engine"
        );
        ensure!(
            !tokens.is_empty() && tokens.len() <= pool.max_seq_len(),
            "imported history exceeds destination pool capacity or is empty"
        );
        self.ranks[0]
            .validate_input(tokens)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let layout =
            compute_rank_buffer_layout::<T>(self.config(), self.parallel_config(), tokens.len())?;
        ensure!(
            regions.regions().len() == self.ranks.len(),
            "received shard region count differs from destination rank count"
        );
        for (idx, region) in regions.regions().iter().enumerate() {
            ensure!(
                region.byte_len() == layout.rank_bytes[idx],
                "received rank {idx} buffer byte size mismatch"
            );
        }
        let mut ranks = Vec::with_capacity(self.ranks.len());
        for (idx, ((engine, local_pool), region)) in self
            .ranks
            .iter()
            .zip(&pool.ranks)
            .zip(regions.regions())
            .enumerate()
        {
            let host_bytes = region
                .host_slice()
                .context("Qwen3.5 host shard import requires host-accessible transfer regions")?;
            ranks.push(
                engine
                    .import_pooled_rank_buffer(
                        host_bytes,
                        tokens,
                        &layout.component_offsets[idx],
                        &layout.component_lengths[idx],
                        local_pool.clone(),
                    )
                    .await?,
            );
        }
        let state = Qwen3_5ParallelSessionState {
            domain: pool.domain.clone(),
            owner: pool.owner.clone(),
            ranks,
        };
        Ok(KVContext::from_imported(pool, state, tokens.len())?)
    }
}
