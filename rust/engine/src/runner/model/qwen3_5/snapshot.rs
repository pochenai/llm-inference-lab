//! Owned CPU copies of committed logical state; no device pointers or pool slots.

#[path = "state_mapping.rs"]
mod mapping;

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use cuda_async::device_operation::{value, with_context, DeviceOp, ExecutionContext};
use cutile::{cuda_core::memcpy_htod_async, tensor::Tensor, DType};

use super::{
    constants::*,
    parallel::Partition,
    state::{retained_pointer, LayerState},
    Qwen3_5Config, Qwen3_5Context, Qwen3_5Engine, Qwen3_5LayerType, Qwen3_5StatePool,
};
use crate::{
    runner::{
        kv_pool::{KVContext, KVPool, NaiveContextState, NaiveKVPool},
        loader::WeightElement,
        model::readback::Readback,
    },
    scheduler::CacheNamespace,
};

const VERSION: u32 = 1;

#[derive(PartialEq)]
pub(super) struct StateTensor {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl std::fmt::Debug for StateTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateTensor")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("byte_len", &self.bytes.len())
            .finish()
    }
}

#[derive(Debug, PartialEq)]
pub(super) enum StateLayer {
    Delta {
        conv: StateTensor,
        recurrent: StateTensor,
    },
    Attention {
        k: StateTensor,
        v: StateTensor,
    },
}

/// Canonical complete model state, independent of the exporting rank count.
/// Internal rank fragments use the same checked representation before assembly.
/// Namespace is the caller's immutable model/weights identity contract, shared
/// with routing; config equality alone
/// does not identify weights. Generation budgets/first predictions stay with Runner.
#[derive(Debug, PartialEq)]
pub struct Qwen3_5Snapshot {
    version: u32,
    namespace: CacheNamespace,
    config: Qwen3_5Config,
    partition: Partition,
    dtype: String,
    tokens: Vec<u32>,
    layers: Vec<StateLayer>,
}

impl Qwen3_5Snapshot {
    pub fn ready_len(&self) -> usize {
        self.tokens.len()
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    /// Tensor payload only; excludes host history and schema metadata.
    pub fn byte_len(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match layer {
                StateLayer::Delta { conv, recurrent } => conv.bytes.len() + recurrent.bytes.len(),
                StateLayer::Attention { k, v } => k.bytes.len() + v.bytes.len(),
            })
            .sum()
    }

    pub(super) fn validate<T: WeightElement + cutile::core::ElementType>(
        &self,
        engine: &Qwen3_5Engine<T>,
        namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<()> {
        engine.kv_pool_config(max_seq_len)?;
        self.validate_layout::<T>(engine.config(), engine.partition, namespace, max_seq_len)
    }

    fn validate_layout<T: WeightElement + cutile::core::ElementType>(
        &self,
        config: &Qwen3_5Config,
        partition: Partition,
        namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<()> {
        config.validate()?;
        ensure!(
            self.version == VERSION && self.namespace == namespace,
            "snapshot version or model namespace mismatch"
        );
        ensure!(
            self.config == *config && self.dtype == T::DTYPE.to_string(),
            "snapshot model or dtype mismatch"
        );
        ensure!(
            self.partition == partition,
            "snapshot fragment differs from the declared source or destination partition"
        );
        let local = partition.local_config(config)?;
        let c = &local.text_config;
        ensure!(
            !self.tokens.is_empty()
                && self.tokens.len() <= max_seq_len
                && max_seq_len <= c.max_position_embeddings,
            "snapshot history exceeds destination capacity or is empty"
        );
        ensure!(
            self.tokens.iter().all(|&id| (id as usize) < c.vocab_size),
            "snapshot token outside vocabulary"
        );
        ensure!(
            self.layers.len() == c.num_hidden_layers,
            "snapshot layer count mismatch"
        );
        for (layer, kind) in self.layers.iter().zip(&c.layer_types) {
            match (layer, kind) {
                (StateLayer::Delta { conv, recurrent }, Qwen3_5LayerType::LinearAttention) => {
                    conv.validate::<T>(&[
                        CONV_HISTORY_LEN,
                        c.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
                            + c.linear_num_value_heads * GDN_VALUE_HEAD_DIM,
                    ])?;
                    recurrent.validate::<f32>(&[
                        c.linear_num_value_heads * GDN_KEY_HEAD_DIM,
                        GDN_VALUE_HEAD_DIM,
                    ])?;
                }
                (StateLayer::Attention { k, v }, Qwen3_5LayerType::FullAttention) => {
                    let shape = [self.ready_len(), c.num_key_value_heads * ATTENTION_HEAD_DIM];
                    k.validate::<T>(&shape)?;
                    v.validate::<T>(&shape)?;
                }
                _ => anyhow::bail!("snapshot layer kind mismatch"),
            }
        }
        Ok(())
    }

    pub(super) fn assemble<T: WeightElement + cutile::core::ElementType>(
        ranks: &[Arc<Self>],
    ) -> Result<Arc<Self>> {
        mapping::assemble::<T>(ranks)
    }

    pub(super) fn validate_canonical<T: WeightElement + cutile::core::ElementType>(
        &self,
        engine: &Qwen3_5Engine<T>,
        namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<()> {
        engine.kv_pool_config(max_seq_len)?;
        self.validate_layout::<T>(engine.config(), mapping::WHOLE, namespace, max_seq_len)
    }

    fn for_partition<T: WeightElement + cutile::core::ElementType>(
        self: &Arc<Self>,
        engine: &Qwen3_5Engine<T>,
        namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<Arc<Self>> {
        self.validate_canonical(engine, namespace, max_seq_len)?;
        if engine.partition == mapping::WHOLE {
            return Ok(self.clone());
        }
        mapping::split::<T>(self, engine.partition)
    }
}

impl StateTensor {
    fn validate<T: DType>(&self, shape: &[usize]) -> Result<()> {
        let bytes = shape
            .iter()
            .try_fold(size_of::<T>(), |n, d| n.checked_mul(*d));
        ensure!(
            self.dtype == T::DTYPE.to_string()
                && self.shape == shape
                && bytes == Some(self.bytes.len()),
            "snapshot tensor dtype, shape or byte count mismatch"
        );
        Ok(())
    }
}

struct PendingTensor {
    dtype: String,
    shape: Vec<usize>,
    bytes: Readback<u8>,
}
enum PendingLayer {
    Delta(PendingTensor, PendingTensor),
    Attention(PendingTensor, PendingTensor),
}
impl PendingTensor {
    fn finish(self) -> StateTensor {
        StateTensor {
            dtype: self.dtype,
            shape: self.shape,
            bytes: self.bytes.as_slice().to_vec(),
        }
    }
}

impl<T: WeightElement + cutile::core::ElementType> Qwen3_5Engine<T> {
    /// Return immutable host data after D2H completes. Cancellation invalidates
    /// the source context; a successful export leaves it independently usable.
    pub async fn export_state(
        &self,
        state: &mut Qwen3_5Context<T>,
        namespace: CacheNamespace,
    ) -> Result<Arc<Qwen3_5Snapshot>> {
        self.export_context(state, None, namespace).await
    }

    /// Create a fresh destination owner. No history becomes ready before H2D completes.
    pub async fn import_state(
        &self,
        snapshot: &Arc<Qwen3_5Snapshot>,
        namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<Qwen3_5Context<T>> {
        let snapshot = snapshot.for_partition(self, namespace, max_seq_len)?;
        snapshot.validate(self, namespace, max_seq_len)?;
        let mut state = with_context(|exec| {
            value((|| -> Result<_> {
                let mut state = unsafe {
                    Qwen3_5Context::allocate(
                        self.execution_config(),
                        self.owner.clone(),
                        max_seq_len,
                        false,
                        exec,
                    )?
                };
                state.valid = false;
                unsafe {
                    self.restore_layers(&mut state, None, &snapshot, exec)?;
                }
                Ok(state)
            })())
        })
        .schedule(&self.policy)?
        .await??;
        state.history = snapshot.tokens.clone();
        state.valid = true;
        Ok(state)
    }

    pub async fn export_pooled_state(
        &self,
        state: &mut KVContext<Qwen3_5StatePool<T>>,
        namespace: CacheNamespace,
    ) -> Result<Arc<Qwen3_5Snapshot>> {
        ensure!(
            state.has_owned_pool_state() && !state.is_pending(),
            "expected an idle pooled context"
        );
        let pool = state.pool().clone();
        ensure!(
            Arc::ptr_eq(&pool.owner, &self.owner),
            "pool belongs to another engine"
        );
        let ready = state.ready_len();
        let state = state.state_mut();
        let context = state
            .context
            .as_mut()
            .context("uninitialized pooled state")?;
        ensure!(
            context.ready_len() == ready,
            "pooled logical progress mismatch"
        );
        self.export_context(context, Some((&pool.kv, &state.kv)), namespace)
            .await
    }

    pub async fn import_pooled_state(
        &self,
        snapshot: &Arc<Qwen3_5Snapshot>,
        namespace: CacheNamespace,
        pool: Arc<Qwen3_5StatePool<T>>,
    ) -> Result<KVContext<Qwen3_5StatePool<T>>> {
        let snapshot = snapshot.for_partition(self, namespace, pool.max_seq_len())?;
        snapshot.validate(self, namespace, pool.max_seq_len())?;
        ensure!(
            Arc::ptr_eq(&pool.owner, &self.owner),
            "pool belongs to another engine"
        );
        let len = snapshot.ready_len();
        let mut state = pool.alloc_state()?;
        with_context(|exec| {
            value((|| -> Result<()> {
                pool.prepare_append(&mut state, 0..len, exec)?;
                let context = state.context.as_mut().unwrap();
                context.valid = false;
                unsafe {
                    self.restore_layers(context, Some((&pool.kv, &mut state.kv)), &snapshot, exec)?;
                }
                Ok(())
            })())
        })
        .schedule(&self.policy)?
        .await??;
        let context = state.context.as_mut().unwrap();
        context.history = snapshot.tokens.clone();
        context.valid = true;
        Ok(KVContext::from_imported(pool, state, len)?)
    }

    async fn export_context(
        &self,
        state: &mut Qwen3_5Context<T>,
        pooled: Option<(&NaiveKVPool<T>, &NaiveContextState)>,
        namespace: CacheNamespace,
    ) -> Result<Arc<Qwen3_5Snapshot>> {
        ensure!(
            Arc::ptr_eq(&state.owner, &self.owner),
            "context belongs to another engine"
        );
        ensure!(
            state.is_valid() && state.pending.is_none() && !state.history.is_empty(),
            "snapshot requires nonempty, valid committed state"
        );
        let tokens = state.history.clone();
        state.valid = false;
        let layers = with_context(|exec| {
            value((|| -> Result<_> {
                state
                    .layers
                    .iter()
                    .map(|layer| unsafe {
                        match layer {
                            LayerState::Delta { conv, recurrent } => Ok(PendingLayer::Delta(
                                self.read_tensor(
                                    conv,
                                    conv.shape().iter().map(|d| *d as usize).collect(),
                                    exec,
                                )?,
                                self.read_tensor(
                                    recurrent,
                                    recurrent.shape().iter().map(|d| *d as usize).collect(),
                                    exec,
                                )?,
                            )),
                            LayerState::Attention { k, v } => {
                                let shape = vec![tokens.len(), k.shape()[1] as usize];
                                Ok(PendingLayer::Attention(
                                    self.read_tensor(k, shape.clone(), exec)?,
                                    self.read_tensor(v, shape, exec)?,
                                ))
                            }
                            LayerState::PooledAttention { index } => {
                                let (pool, state) = pooled.context("missing source KV pool")?;
                                let (k, v) =
                                    pool.gather_layer(state, *index, 0..tokens.len(), exec)?;
                                let shape = vec![tokens.len(), k.shape()[1] as usize];
                                Ok(PendingLayer::Attention(
                                    self.read_tensor(&k, shape.clone(), exec)?,
                                    self.read_tensor(&v, shape, exec)?,
                                ))
                            }
                        }
                    })
                    .collect::<Result<Vec<_>>>()
            })())
        })
        .schedule(&self.policy)?
        .await??;
        let layers = layers
            .into_iter()
            .map(|layer| match layer {
                PendingLayer::Delta(conv, recurrent) => StateLayer::Delta {
                    conv: conv.finish(),
                    recurrent: recurrent.finish(),
                },
                PendingLayer::Attention(k, v) => StateLayer::Attention {
                    k: k.finish(),
                    v: v.finish(),
                },
            })
            .collect();
        state.valid = true;
        Ok(Arc::new(Qwen3_5Snapshot {
            version: VERSION,
            namespace,
            config: self.config().clone(),
            partition: self.partition,
            dtype: T::DTYPE.to_string(),
            tokens,
            layers,
        }))
    }

    unsafe fn read_tensor<U: DType>(
        &self,
        tensor: &Tensor<U>,
        shape: Vec<usize>,
        exec: &ExecutionContext,
    ) -> Result<PendingTensor> {
        let count = shape
            .iter()
            .try_fold(size_of::<U>(), |n, d| n.checked_mul(*d))
            .context("snapshot byte count overflow")?;
        let source = tensor
            .into_shared_alias()
            .reinterpret::<u8>(&[tensor.size() * size_of::<U>()])?;
        let bytes = self.state_readbacks.enqueue_prefix(source, count, exec)?;
        Ok(PendingTensor {
            dtype: U::DTYPE.to_string(),
            shape,
            bytes,
        })
    }

    unsafe fn restore_layers(
        &self,
        state: &mut Qwen3_5Context<T>,
        mut pooled: Option<(&NaiveKVPool<T>, &mut NaiveContextState)>,
        snapshot: &Arc<Qwen3_5Snapshot>,
        exec: &ExecutionContext,
    ) -> Result<()> {
        // Snapshot and every destination allocation outlive all queued DMA/kernels.
        exec.retain(snapshot.clone())?;
        for (dst, src) in state.layers.iter_mut().zip(&snapshot.layers) {
            match (dst, src) {
                (
                    LayerState::Delta { conv, recurrent },
                    StateLayer::Delta {
                        conv: sc,
                        recurrent: sr,
                    },
                ) => {
                    self.write_tensor(conv, sc, exec)?;
                    self.write_tensor(recurrent, sr, exec)?;
                }
                (LayerState::Attention { k, v }, StateLayer::Attention { k: sk, v: sv }) => {
                    self.write_tensor(k, sk, exec)?;
                    self.write_tensor(v, sv, exec)?;
                }
                (LayerState::PooledAttention { index }, StateLayer::Attention { k, v }) => {
                    let (pool, state) = pooled.as_mut().context("missing destination KV pool")?;
                    let shape = [
                        snapshot.ready_len(),
                        self.execution_config().num_key_value_heads * ATTENTION_HEAD_DIM,
                    ];
                    let mut key = cutile::api::zeros::<T>(&shape).execute(exec)?;
                    let mut val = cutile::api::zeros::<T>(&shape).execute(exec)?;
                    self.write_tensor(&mut key, k, exec)?;
                    self.write_tensor(&mut val, v, exec)?;
                    let dst = pool.write_view(state, *index, 0..snapshot.ready_len(), exec)?;
                    pool.store(dst, key.slice(&[])?, val.slice(&[])?)?;
                }
                _ => anyhow::bail!("destination state kind mismatch"),
            }
        }
        Ok(())
    }
    /// Caller validated byte bounds; both staging and destination survive cancellation.
    unsafe fn write_tensor<U: DType>(
        &self,
        dst: &mut Tensor<U>,
        src: &StateTensor,
        exec: &ExecutionContext,
    ) -> Result<()> {
        ensure!(
            src.bytes.len() <= dst.size() * size_of::<U>(),
            "snapshot exceeds tensor allocation"
        );
        let ptr = retained_pointer(dst, exec)?.cu_deviceptr();
        let staging = self.state_readbacks.stage_host(&src.bytes, exec)?;
        memcpy_htod_async(ptr, staging.as_ptr(), staging.len(), exec.get_cuda_stream())?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "snapshot_tests.rs"]
mod tests;
