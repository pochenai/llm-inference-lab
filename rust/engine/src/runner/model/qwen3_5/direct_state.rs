//! Owned GPU regions for local execution of the metadata-only copy plan.

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use cuda_async::{
    device_buffer::DevicePointer,
    device_operation::{value, with_context, DeviceOp, ExecutionContext},
    scheduling_policies::{SchedulingPolicy, SingleStream},
};
use cutile::{core::ElementType, tensor::Tensor, tile_kernel::TileKernel, DType};

use super::{
    state::LayerState, state_copy_kernels, Qwen3_5Context, Qwen3_5Engine, Qwen3_5ParallelConfig,
    Qwen3_5ParallelContext, Qwen3_5ParallelEngine, Qwen3_5ParallelSessionState,
    Qwen3_5ParallelStatePool, Qwen3_5SessionState, Qwen3_5StateCopyBlock, Qwen3_5StateCopyPlan,
    Qwen3_5StatePool,
};
use crate::{
    runner::{
        kv_pool::{KVContext, KVPool, NaiveContextState, NaiveKVPool},
        loader::WeightElement,
        model::submission::SubmittedGpuWorkWithCompletion,
    },
    scheduler::CacheNamespace,
};

const WORDS_PER_TILE: usize = 128;

struct Slots {
    table: Arc<Tensor<i32>>,
    offset: usize,
    tokens: usize,
    stride: usize,
}

struct Region {
    address: u64,
    bytes: usize,
    logical_bytes: usize,
    device: usize,
    _owner: Arc<dyn Send + Sync>,
    slots: Option<Slots>,
    _lease: Option<Arc<dyn Send + Sync>>,
}

type Regions = Vec<Vec<[Region; 2]>>;

impl Region {
    /// Caller grants read authority or owns an exclusive unpublished destination.
    unsafe fn tensor<U: DType>(tensor: &Tensor<U>, logical_bytes: usize) -> Result<Self> {
        ensure!(
            logical_bytes <= tensor.num_bytes(),
            "logical state exceeds GPU allocation"
        );
        Ok(Self {
            address: tensor.device_pointer().cu_deviceptr(),
            bytes: tensor.num_bytes(),
            logical_bytes,
            device: tensor.device_id(),
            _owner: tensor.into_shared_alias(),
            slots: None,
            _lease: None,
        })
    }
    fn validate(&self, offset: usize, stride: usize, block: &Qwen3_5StateCopyBlock) -> Result<()> {
        ensure!(
            block.rows > 0 && block.byte_len > 0,
            "empty state copy block"
        );
        ensure!(
            stride > 0 && offset % stride + block.byte_len <= stride,
            "state block crosses logical row"
        );
        let end = (block.rows - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(offset))
            .and_then(|n| n.checked_add(block.byte_len))
            .context("copy region overflow")?;
        ensure!(
            end <= self.logical_bytes && self.logical_bytes <= self.bytes,
            "copy region out of bounds"
        );
        ensure!(
            self.address % 4 == 0 && offset % 4 == 0 && stride % 4 == 0 && block.byte_len % 4 == 0,
            "unaligned state words"
        );
        if let Some(slots) = &self.slots {
            ensure!(
                offset < stride
                    && stride == slots.stride
                    && block.rows <= slots.tokens
                    && slots.offset + block.rows <= slots.table.size(),
                "KV table range out of bounds"
            );
        }
        Ok(())
    }
    unsafe fn table(&self) -> DevicePointer<i32> {
        DevicePointer::from_cu_deviceptr(
            self.slots
                .as_ref()
                .map_or(0, |s| s.table.device_pointer().cu_deviceptr()),
        )
    }
}

/// Retained as a unit by GPU completion. Contains owners/addressing, not payload copies.
struct DeviceCopy {
    plan: Qwen3_5StateCopyPlan,
    source: Regions,
    destination: Regions,
    device: usize,
}

impl DeviceCopy {
    fn new(plan: Qwen3_5StateCopyPlan, source: Regions, destination: Regions) -> Result<Arc<Self>> {
        let device = destination
            .first()
            .and_then(|layers| layers.first())
            .context("no destination regions")?[0]
            .device;
        for rank in source.iter().chain(&destination) {
            for layer in rank {
                for region in layer {
                    ensure!(region.device==device,"local state copy requires one physical GPU; cross-device transport is not implemented");
                }
            }
        }
        let result = Arc::new(Self {
            plan,
            source,
            destination,
            device,
        });
        for block in result.plan.blocks() {
            let (src, dst) = result.regions(block)?;
            src.validate(block.source_offset, block.source_stride, block)?;
            dst.validate(block.destination_offset, block.destination_stride, block)?;
        }
        Ok(result)
    }
    fn regions(&self, b: &Qwen3_5StateCopyBlock) -> Result<(&Region, &Region)> {
        let src = self
            .source
            .get(b.source_rank)
            .and_then(|r| r.get(b.layer))
            .context("invalid source rank/layer")?;
        let dst = self
            .destination
            .get(b.destination_rank)
            .and_then(|r| r.get(b.layer))
            .context("invalid destination rank/layer")?;
        Ok((&src[b.component.index()], &dst[b.component.index()]))
    }
    async fn enqueue(
        self: &Arc<Self>,
        policy: &Arc<dyn SchedulingPolicy>,
    ) -> Result<SubmittedGpuWorkWithCompletion<Result<()>>> {
        let copy = self.clone();
        Ok(
            SubmittedGpuWorkWithCompletion::submit(policy, move |exec| -> Result<()> {
                ensure!(
                    exec.get_device_id() == copy.device,
                    "copy stream device differs from bound regions"
                );
                exec.retain(copy.clone())?;
                for b in copy.plan.blocks() {
                    let (src, dst) = copy.regions(b)?;
                    let src_base = i32::try_from(src.slots.as_ref().map_or(0, |s| s.offset))?;
                    let dst_base = i32::try_from(dst.slots.as_ref().map_or(0, |s| s.offset))?;
                    unsafe {
                        state_copy_kernels::copy_words(
                            DevicePointer::<u32>::from_cu_deviceptr(src.address),
                            DevicePointer::<u32>::from_cu_deviceptr(dst.address),
                            src.table(),
                            dst.table(),
                            src_base,
                            dst_base,
                            i32::try_from(b.source_stride / 4)?,
                            i32::try_from(b.destination_stride / 4)?,
                            i32::try_from(b.source_offset / 4)?,
                            i32::try_from(b.destination_offset / 4)?,
                            i32::try_from(b.byte_len / 4)?,
                        )
                        .generics(vec![
                            WORDS_PER_TILE.to_string(),
                            src.slots.is_some().to_string(),
                            dst.slots.is_some().to_string(),
                        ])
                        .grid((
                            u32::try_from(b.rows)?,
                            u32::try_from((b.byte_len / 4).div_ceil(WORDS_PER_TILE))?,
                            1,
                        ))
                        .execute(exec)?;
                    }
                }
                Ok(())
            })
            .await?,
        )
    }
    async fn run(self: &Arc<Self>, policy: &Arc<dyn SchedulingPolicy>) -> Result<()> {
        let work = self.enqueue(policy).await?;
        let result = work.output;
        // Even a partial submission error must drain before regions can be reused.
        work.gpu_completion.await?;
        result
    }
}

fn layout<T: DType>(model: &Qwen3_5ParallelEngine<T>) -> Qwen3_5ParallelConfig {
    let p = model.ranks[0].partition;
    Qwen3_5ParallelConfig {
        tp_size: model.ranks.len(),
        attention_tp_size: p.attention_size,
        ep_size: p.ep_size,
    }
}

fn copy_policy<T: DType>(model: &Qwen3_5ParallelEngine<T>) -> Result<Arc<dyn SchedulingPolicy>> {
    let stream = model.ranks[0].policy.next_stream()?;
    Ok(Arc::new(SingleStream::new(stream.context())?))
}

fn plan<T: WeightElement + ElementType>(
    source: &Qwen3_5ParallelEngine<T>,
    target: &Qwen3_5ParallelEngine<T>,
    source_namespace: CacheNamespace,
    destination_namespace: CacheNamespace,
    tokens: usize,
) -> Result<Qwen3_5StateCopyPlan> {
    source.collective.check()?;
    target.collective.check()?;
    ensure!(
        source_namespace == destination_namespace && source.config() == target.config(),
        "state copy model namespace/config mismatch"
    );
    Qwen3_5StateCopyPlan::new::<T>(source.config(), layout(source), layout(target), tokens)
}

fn validate_source<T: WeightElement + ElementType>(
    model: &Qwen3_5Engine<T>,
    state: &Qwen3_5Context<T>,
) -> Result<()> {
    ensure!(
        Arc::ptr_eq(&state.owner, &model.owner)
            && state.is_valid()
            && state.pending.is_none()
            && !state.history.is_empty(),
        "device copy requires valid nonempty committed source state"
    );
    Ok(())
}

/// Own tensor aliases and slot leases before crossing the asynchronous boundary.
unsafe fn bind<T: WeightElement + ElementType>(
    state: &Qwen3_5Context<T>,
    tokens: usize,
    pooled: Option<(&NaiveKVPool<T>, &NaiveContextState)>,
) -> Result<Vec<[Region; 2]>> {
    let mut regions = Vec::with_capacity(state.layers.len());
    for layer in &state.layers {
        regions.push(match layer {
            LayerState::Delta { conv, recurrent } => [
                Region::tensor(conv, conv.num_bytes())?,
                Region::tensor(recurrent, recurrent.num_bytes())?,
            ],
            LayerState::Attention { k, v } => {
                let len = tokens * k.shape()[1] as usize * size_of::<T>();
                [Region::tensor(k, len)?, Region::tensor(v, len)?]
            }
            LayerState::PooledAttention { index } => {
                let (pool, session) = pooled.context("missing source KV pool")?;
                let p = pool
                    .read_view(session, *index, 0..tokens)?
                    .into_transfer_parts();
                let len = tokens * p.k.shape()[1] as usize * size_of::<T>();
                let mut k = Region::tensor(&p.k, len)?;
                let mut v = Region::tensor(&p.v, len)?;
                k.slots = Some(Slots {
                    table: p.table.clone(),
                    offset: p.table_offset,
                    tokens: p.tokens,
                    stride: len / tokens,
                });
                v.slots = Some(Slots {
                    table: p.table,
                    offset: p.table_offset,
                    tokens: p.tokens,
                    stride: len / tokens,
                });
                k._lease = Some(p.lease.clone());
                v._lease = Some(p.lease);
                [k, v]
            }
        });
    }
    Ok(regions)
}

/// New target slots are writable only through the matching pending write view.
unsafe fn bind_pooled_target<T: WeightElement + ElementType>(
    pool: &Qwen3_5StatePool<T>,
    state: &mut Qwen3_5SessionState<T>,
    tokens: usize,
    exec: &ExecutionContext,
) -> Result<Vec<[Region; 2]>> {
    let context = state
        .context
        .as_ref()
        .context("missing target hybrid state")?;
    let mut regions = Vec::with_capacity(context.layers.len());
    for layer in &context.layers {
        regions.push(match layer {
            LayerState::Delta { conv, recurrent } => [
                Region::tensor(conv, conv.num_bytes())?,
                Region::tensor(recurrent, recurrent.num_bytes())?,
            ],
            LayerState::PooledAttention { index } => {
                let p = pool
                    .kv
                    .write_view(&mut state.kv, *index, 0..tokens, exec)?
                    .into_transfer_parts();
                let len = tokens * p.k.shape()[1] as usize * size_of::<T>();
                let mut k = Region::tensor(&p.k, len)?;
                let mut v = Region::tensor(&p.v, len)?;
                k.slots = Some(Slots {
                    table: p.table.clone(),
                    offset: p.table_offset,
                    tokens: p.tokens,
                    stride: len / tokens,
                });
                v.slots = Some(Slots {
                    table: p.table,
                    offset: p.table_offset,
                    tokens: p.tokens,
                    stride: len / tokens,
                });
                k._lease = Some(p.lease.clone());
                v._lease = Some(p.lease);
                [k, v]
            }
            _ => anyhow::bail!("expected pooled target storage"),
        });
    }
    Ok(regions)
}

async fn prepare_standalone<T: WeightElement + ElementType>(
    model: &Qwen3_5ParallelEngine<T>,
    tokens: usize,
    max_seq_len: usize,
) -> Result<(Vec<Qwen3_5Context<T>>, Regions)> {
    ensure!(
        tokens <= max_seq_len,
        "destination sequence capacity exceeded"
    );
    let mut states = Vec::with_capacity(model.ranks.len());
    let mut regions = Vec::with_capacity(model.ranks.len());
    for engine in &model.ranks {
        let mut state = engine.new_context(max_seq_len).await?;
        state.valid = false;
        regions.push(unsafe { bind(&state, tokens, None)? });
        states.push(state);
    }
    Ok((states, regions))
}

async fn prepare_pooled<T: WeightElement + ElementType>(
    model: &Qwen3_5ParallelEngine<T>,
    pool: &Arc<Qwen3_5ParallelStatePool<T>>,
    tokens: usize,
) -> Result<(Vec<Qwen3_5SessionState<T>>, Regions)> {
    ensure!(
        Arc::ptr_eq(&pool.domain, &model.collective) && tokens <= pool.max_seq_len(),
        "destination pool owner/capacity mismatch"
    );
    let mut states = Vec::with_capacity(model.ranks.len());
    let mut regions = Vec::with_capacity(model.ranks.len());
    for (engine, pool) in model.ranks.iter().zip(&pool.ranks) {
        let mut state = pool.alloc_state()?;
        let bound = with_context(|exec| {
            value((|| -> Result<_> {
                pool.prepare_append(&mut state, 0..tokens, exec)?;
                state.context.as_mut().unwrap().valid = false;
                unsafe { bind_pooled_target(pool, &mut state, tokens, exec) }
            })())
        })
        .schedule(&engine.policy)?
        .await??;
        states.push(state);
        regions.push(bound);
    }
    Ok((states, regions))
}

struct PreparedStandalone<T: DType> {
    history: Vec<u32>,
    targets: Vec<Qwen3_5Context<T>>,
    copy: Arc<DeviceCopy>,
}

struct PreparedPooled<T: WeightElement + ElementType> {
    history: Vec<u32>,
    ready: usize,
    pool: Arc<Qwen3_5ParallelStatePool<T>>,
    targets: Vec<Qwen3_5SessionState<T>>,
    copy: Arc<DeviceCopy>,
}

impl<T: WeightElement + ElementType> Qwen3_5ParallelEngine<T> {
    /// Local single-GPU device-to-device state conversion. Namespace assignment is
    /// the same caller checkpoint-identity contract as CPU snapshots. No global
    /// execution admission guard spans the copy; only this source request freezes.
    pub async fn copy_state_from(
        &self,
        source: &Self,
        state: &mut Qwen3_5ParallelContext<T>,
        source_namespace: CacheNamespace,
        destination_namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<Qwen3_5ParallelContext<T>> {
        let prepared = self
            .prepare_copy_state(
                source,
                state,
                source_namespace,
                destination_namespace,
                max_seq_len,
            )
            .await?;
        let policy = copy_policy(self)?;
        self.execute_standalone_copy(state, prepared, &policy).await
    }

    async fn prepare_copy_state(
        &self,
        source: &Self,
        state: &Qwen3_5ParallelContext<T>,
        source_namespace: CacheNamespace,
        destination_namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<PreparedStandalone<T>> {
        ensure!(
            state.is_valid()
                && Arc::ptr_eq(&state.owner, &source.collective)
                && state.states.len() == source.ranks.len(),
            "invalid source domain context"
        );
        let history = state.states[0].history.clone();
        let p = plan(
            source,
            self,
            source_namespace,
            destination_namespace,
            history.len(),
        )?;
        let mut inputs = Vec::with_capacity(source.ranks.len());
        for (engine, state) in source.ranks.iter().zip(&state.states) {
            validate_source(engine, state)?;
            ensure!(state.history == history, "source ranks disagree on history");
            inputs.push(unsafe { bind(state, history.len(), None)? });
        }
        let (targets, outputs) = prepare_standalone(self, history.len(), max_seq_len).await?;
        let copy = DeviceCopy::new(p, inputs, outputs)?;
        Ok(PreparedStandalone {
            history,
            targets,
            copy,
        })
    }

    async fn execute_standalone_copy(
        &self,
        state: &mut Qwen3_5ParallelContext<T>,
        mut prepared: PreparedStandalone<T>,
        policy: &Arc<dyn SchedulingPolicy>,
    ) -> Result<Qwen3_5ParallelContext<T>> {
        state.valid = false;
        prepared.copy.run(policy).await?;
        for target in &mut prepared.targets {
            target.history = prepared.history.clone();
            target.valid = true;
        }
        state.valid = true;
        Ok(Qwen3_5ParallelContext {
            states: prepared.targets,
            owner: self.collective.clone(),
            valid: true,
        })
    }

    pub async fn copy_pooled_state_from(
        &self,
        source: &Self,
        state: &mut KVContext<Qwen3_5ParallelStatePool<T>>,
        source_namespace: CacheNamespace,
        destination_namespace: CacheNamespace,
        pool: Arc<Qwen3_5ParallelStatePool<T>>,
    ) -> Result<KVContext<Qwen3_5ParallelStatePool<T>>> {
        let prepared = self
            .prepare_copy_pooled_state(source, state, source_namespace, destination_namespace, pool)
            .await?;
        let policy = copy_policy(self)?;
        self.execute_pooled_copy(state, prepared, &policy).await
    }

    async fn prepare_copy_pooled_state(
        &self,
        source: &Self,
        state: &KVContext<Qwen3_5ParallelStatePool<T>>,
        source_namespace: CacheNamespace,
        destination_namespace: CacheNamespace,
        pool: Arc<Qwen3_5ParallelStatePool<T>>,
    ) -> Result<PreparedPooled<T>> {
        ensure!(
            state.has_owned_pool_state()
                && !state.is_pending()
                && Arc::ptr_eq(&state.state().domain, &source.collective)
                && state.state().ranks.len() == source.ranks.len(),
            "invalid pooled source domain context"
        );
        let ready = state.ready_len();
        let p = plan(source, self, source_namespace, destination_namespace, ready)?;
        let mut history = None;
        let mut inputs = Vec::with_capacity(source.ranks.len());
        for (engine, rank) in source.ranks.iter().zip(&state.state().ranks) {
            ensure!(
                rank.has_owned_pool_state() && !rank.is_pending() && rank.ready_len() == ready,
                "invalid pooled rank progress"
            );
            let raw = rank.state();
            let context = raw
                .context
                .as_ref()
                .context("missing source hybrid state")?;
            validate_source(engine, context)?;
            ensure!(
                context.ready_len() == ready,
                "hybrid source progress mismatch"
            );
            if let Some(history) = &history {
                ensure!(
                    *history == context.history,
                    "source ranks disagree on history"
                );
            } else {
                history = Some(context.history.clone());
            }
            let local_pool = rank.pool();
            ensure!(
                Arc::ptr_eq(&local_pool.owner, &engine.owner),
                "source rank pool owner mismatch"
            );
            inputs.push(unsafe { bind(context, ready, Some((&local_pool.kv, &raw.kv)))? });
        }
        let history = history.context("empty source ranks")?;
        let (targets, outputs) = prepare_pooled(self, &pool, ready).await?;
        let copy = DeviceCopy::new(p, inputs, outputs)?;
        Ok(PreparedPooled {
            history,
            ready,
            pool,
            targets,
            copy,
        })
    }

    async fn execute_pooled_copy(
        &self,
        state: &mut KVContext<Qwen3_5ParallelStatePool<T>>,
        mut prepared: PreparedPooled<T>,
        policy: &Arc<dyn SchedulingPolicy>,
    ) -> Result<KVContext<Qwen3_5ParallelStatePool<T>>> {
        for rank in &mut state.state_mut().ranks {
            rank.state_mut().context.as_mut().unwrap().valid = false;
        }
        prepared.copy.run(policy).await?;
        for rank in &mut state.state_mut().ranks {
            rank.state_mut().context.as_mut().unwrap().valid = true;
        }
        let mut ranks = Vec::with_capacity(prepared.targets.len());
        for raw in &mut prepared.targets {
            let context = raw.context.as_mut().unwrap();
            context.history = prepared.history.clone();
            context.valid = true;
        }
        for (raw, local_pool) in prepared.targets.into_iter().zip(&prepared.pool.ranks) {
            ranks.push(KVContext::from_imported(
                local_pool.clone(),
                raw,
                prepared.ready,
            )?);
        }
        let state = Qwen3_5ParallelSessionState {
            domain: prepared.pool.domain.clone(),
            owner: prepared.pool.owner.clone(),
            ranks,
        };
        Ok(KVContext::from_imported(
            prepared.pool,
            state,
            prepared.ready,
        )?)
    }
}

#[cfg(test)]
#[path = "direct_state_tests.rs"]
mod tests;
