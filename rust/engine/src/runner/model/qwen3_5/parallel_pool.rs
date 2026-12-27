//! One logical Runner pool backed by a hybrid state pool on every rank.

use std::{convert::Infallible, ops::Range, sync::Arc};

use cuda_async::device_operation::ExecutionContext;
use cutile::{
    core::{bf16, ElementType},
    tensor::TensorView,
    DType,
};

use super::{collective::Collective, Qwen3_5ParallelEngine, Qwen3_5PrefixState, Qwen3_5StatePool};
use crate::runner::{
    kv_pool::{
        KVContext, KVContextError, KVPool, KVPoolError, KVPoolMetrics, NaiveKVPoolConfig,
        PrefixLease,
    },
    loader::WeightElement,
};

type Result<T> = std::result::Result<T, KVPoolError>;

/// Aggregate admission and accounting; physical KV/recurrent storage stays rank-local.
pub struct Qwen3_5ParallelStatePool<T: DType = bf16> {
    pub(super) domain: Arc<Collective>,
    pub(super) owner: Arc<()>,
    pub(super) ranks: Vec<Arc<Qwen3_5StatePool<T>>>,
}

pub struct Qwen3_5ParallelSessionState<T: WeightElement + ElementType = bf16> {
    pub(super) domain: Arc<Collective>,
    pub(super) owner: Arc<()>,
    pub(super) ranks: Vec<KVContext<Qwen3_5StatePool<T>>>,
}

impl<T: WeightElement + ElementType> Qwen3_5ParallelStatePool<T> {
    pub async fn new(
        engine: &Qwen3_5ParallelEngine<T>,
        config: NaiveKVPoolConfig,
    ) -> Result<Arc<Self>> {
        let _admission = engine.admission.lock().await;
        engine
            .collective
            .check()
            .map_err(|e| KVPoolError::Device(e.to_string()))?;
        let mut ranks = Vec::with_capacity(engine.ranks.len());
        for rank in &engine.ranks {
            ranks.push(Qwen3_5StatePool::new(rank, config, &rank.policy).await?);
        }
        Ok(Arc::new(Self {
            domain: engine.collective.clone(),
            owner: Arc::new(()),
            ranks,
        }))
    }

    fn validate(&self, state: &Qwen3_5ParallelSessionState<T>, ready_len: usize) -> Result<()> {
        if !Arc::ptr_eq(&state.owner, &self.owner)
            || state.ranks.len() != self.ranks.len()
            || state.ranks.iter().any(|rank| {
                !rank.has_owned_pool_state() || rank.is_pending() || rank.ready_len() != ready_len
            })
        {
            return Err(KVPoolError::InvalidInput(
                "invalid parallel pool state or progress".into(),
            ));
        }
        Ok(())
    }
}

fn rank_local_views() -> KVPoolError {
    KVPoolError::InvalidInput("parallel KV views are available only within each rank".into())
}

impl<T: WeightElement + ElementType> KVPool for Qwen3_5ParallelStatePool<T> {
    type Element = T;
    type ContextState = Qwen3_5ParallelSessionState<T>;
    type PrefixState = Qwen3_5PrefixState;
    type ReadView<'a> = Infallible;
    type WriteView<'a> = Infallible;

    fn supports_prefix_cache(&self) -> bool {
        false
    }
    fn max_seq_len(&self) -> usize {
        self.ranks[0].max_seq_len()
    }
    fn alloc_state(&self) -> Result<Self::ContextState> {
        self.domain
            .check()
            .map_err(|e| KVPoolError::Device(e.to_string()))?;
        // Partial allocation rolls back by dropping already allocated rank contexts.
        let ranks = self
            .ranks
            .iter()
            .map(|pool| {
                KVContext::new(pool.clone()).map_err(|error| match error {
                    KVContextError::Pool(error) => error,
                    error => KVPoolError::InvalidInput(error.to_string()),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Qwen3_5ParallelSessionState {
            domain: self.domain.clone(),
            owner: self.owner.clone(),
            ranks,
        })
    }
    fn can_append(&self, tokens: usize, new_contexts: usize) -> bool {
        self.domain.check().is_ok()
            && self
                .ranks
                .iter()
                .all(|pool| pool.can_append(tokens, new_contexts))
    }
    fn prepare_append(
        &self,
        state: &mut Self::ContextState,
        positions: Range<usize>,
        _exec: &ExecutionContext,
    ) -> Result<()> {
        self.validate(state, positions.start)?;
        if positions.is_empty() || positions.end > self.max_seq_len() {
            return Err(KVPoolError::InvalidInput(
                "invalid parallel append range".into(),
            ));
        }
        if !self.can_append(positions.len(), 0) {
            return Err(KVPoolError::CapacityExhausted(
                "parallel rank capacity or domain unavailable".into(),
            ));
        }
        // Only the logical append is reserved here. Each worker reserves and
        // uploads its physical mappings on its own device and fixed stream.
        Ok(())
    }
    fn commit_append(&self, state: &mut Self::ContextState, positions: Range<usize>) -> Result<()> {
        self.validate(state, positions.end)
    }
    fn release_state(&self, state: Self::ContextState) {
        drop(state);
    }
    fn metrics(&self) -> KVPoolMetrics {
        let mut total = KVPoolMetrics::default();
        for rank in &self.ranks {
            let metrics = rank.metrics();
            for (dst, src) in [
                (&mut total.index, metrics.index),
                (&mut total.layers, metrics.layers),
            ] {
                dst.allocated_bytes += src.allocated_bytes;
                dst.assigned_bytes += src.assigned_bytes;
                dst.free_bytes += src.free_bytes;
                dst.internal_unused_bytes += src.internal_unused_bytes;
            }
        }
        total
    }
    fn take_prefix(
        &self,
        _state: &mut Self::ContextState,
        _positions: Range<usize>,
    ) -> Result<Self::PrefixState> {
        Err(KVPoolError::InvalidInput(
            "parallel prefix reuse requires recurrent snapshots".into(),
        ))
    }
    fn bind_prefix(
        &self,
        _state: &mut Self::ContextState,
        _segments: &[&Self::PrefixState],
        _lease: &PrefixLease,
    ) -> Result<Option<PrefixLease>> {
        Err(KVPoolError::InvalidInput(
            "parallel prefix reuse requires recurrent snapshots".into(),
        ))
    }
    fn read_view<'a>(
        &'a self,
        _state: &'a Self::ContextState,
        _layer: usize,
        _range: Range<usize>,
    ) -> Result<Self::ReadView<'a>> {
        Err(rank_local_views())
    }
    fn write_view<'a>(
        &'a self,
        _state: &'a mut Self::ContextState,
        _layer: usize,
        _range: Range<usize>,
        _exec: &'a ExecutionContext,
    ) -> Result<Self::WriteView<'a>> {
        Err(rank_local_views())
    }
    fn store(
        &self,
        dst: Self::WriteView<'_>,
        _k: TensorView<'_, T>,
        _v: TensorView<'_, T>,
    ) -> Result<()> {
        match dst {}
    }
}
