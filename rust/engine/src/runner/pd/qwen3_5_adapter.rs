//! Qwen3.5 direct shard-to-shard `StateTransferAdapter` using `Qwen3_5StateCopyPlan`.

use std::{
    marker::PhantomData,
    sync::{Arc, Mutex},
};

use cutile::core::ElementType;

use super::StateTransferAdapter;
use crate::{
    error::EngineError,
    runner::{
        kv_pool::KVContext,
        loader::WeightElement,
        model::{
            shard_layout_tag, Qwen3_5ParallelConfig, Qwen3_5ParallelEngine,
            Qwen3_5ParallelStatePool, SHARD_TRANSFER_SCHEMA_VERSION,
        },
        transfer::{LocalRegions, TransferId, TransferManifest},
    },
    scheduler::CacheNamespace,
};

/// Adapts `Qwen3_5ParallelEngine<T>` to `PrefillRunner` / `DecodeRunner` without
/// dense canonical CPU aggregation.
pub struct Qwen3_5ShardTransferAdapter<T: WeightElement + ElementType> {
    source_layout: Qwen3_5ParallelConfig,
    destination_layout: Qwen3_5ParallelConfig,
    _marker: PhantomData<fn() -> T>,
}

impl<T: WeightElement + ElementType> Clone for Qwen3_5ShardTransferAdapter<T> {
    fn clone(&self) -> Self {
        Self {
            source_layout: self.source_layout,
            destination_layout: self.destination_layout,
            _marker: PhantomData,
        }
    }
}

impl<T: WeightElement + ElementType> Qwen3_5ShardTransferAdapter<T> {
    pub fn new(
        source_layout: Qwen3_5ParallelConfig,
        destination_layout: Qwen3_5ParallelConfig,
    ) -> Self {
        Self {
            source_layout,
            destination_layout,
            _marker: PhantomData,
        }
    }
}

struct SourceContextLease<T: WeightElement + ElementType> {
    _context: Mutex<KVContext<Qwen3_5ParallelStatePool<T>>>,
}

impl<T: WeightElement + ElementType>
    StateTransferAdapter<Qwen3_5ParallelEngine<T>, Qwen3_5ParallelStatePool<T>>
    for Qwen3_5ShardTransferAdapter<T>
{
    async fn export_state(
        &self,
        model: Arc<Qwen3_5ParallelEngine<T>>,
        mut context: KVContext<Qwen3_5ParallelStatePool<T>>,
        transfer: TransferId,
        namespace: CacheNamespace,
    ) -> Result<(TransferManifest, LocalRegions, Vec<u32>), EngineError> {
        let (manifest, regions, history) = model
            .export_pooled_shard_buffers(
                &mut context,
                self.destination_layout,
                transfer,
                namespace,
                None,
            )
            .await
            .map_err(|e| EngineError::Internal(e.to_string()))?;
        // Attach the source KVContext as a lease on the first region so source
        // pool slots remain reserved until `TransferEvent::SourceDrained`.
        let lease: Arc<dyn Send + Sync> = Arc::new(SourceContextLease {
            _context: Mutex::new(context),
        });
        let mut owned = regions.into_regions();
        let first = owned.remove(0);
        let first_with_lease =
            crate::runner::transfer::TransferRegion::host(first.buffer().clone(), Some(lease));
        owned.insert(0, first_with_lease);
        let retained =
            LocalRegions::new(owned).map_err(|e| EngineError::Internal(e.to_string()))?;
        Ok((manifest, retained, history))
    }

    fn allocate_receive_regions(
        &self,
        model: &Qwen3_5ParallelEngine<T>,
        manifest: &TransferManifest,
        prompt_len: usize,
    ) -> Result<LocalRegions, EngineError> {
        if manifest.schema_version != SHARD_TRANSFER_SCHEMA_VERSION {
            return Err(EngineError::InvalidInput(format!(
                "unsupported Qwen3.5 shard transfer schema version {}",
                manifest.schema_version
            )));
        }
        let expected_tag =
            shard_layout_tag::<T>(self.source_layout, model.parallel_config(), prompt_len);
        if manifest.layout_tag != expected_tag {
            return Err(EngineError::InvalidInput(format!(
                "manifest layout tag '{}' differs from expected '{expected_tag}'",
                manifest.layout_tag
            )));
        }
        model
            .allocate_pooled_receive_buffers(prompt_len, None)
            .map_err(|e| EngineError::InvalidInput(e.to_string()))
    }

    async fn install_received(
        &self,
        model: Arc<Qwen3_5ParallelEngine<T>>,
        pool: Arc<Qwen3_5ParallelStatePool<T>>,
        manifest: TransferManifest,
        regions: LocalRegions,
        prompt_tokens: Vec<u32>,
        _namespace: CacheNamespace,
    ) -> Result<KVContext<Qwen3_5ParallelStatePool<T>>, EngineError> {
        let expected_tag = shard_layout_tag::<T>(
            self.source_layout,
            model.parallel_config(),
            prompt_tokens.len(),
        );
        if manifest.layout_tag != expected_tag {
            return Err(EngineError::InvalidInput(format!(
                "manifest layout tag '{}' differs from expected '{expected_tag}'",
                manifest.layout_tag
            )));
        }
        model
            .import_pooled_shard_buffers(&regions, &prompt_tokens, pool)
            .await
            .map_err(|e| EngineError::Internal(e.to_string()))
    }
}
