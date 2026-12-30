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
        transfer::{HostStagingPool, LocalRegions, TransferId, TransferManifest},
    },
    scheduler::CacheNamespace,
};

/// Adapts `Qwen3_5ParallelEngine<T>` to `PrefillRunner` / `DecodeRunner` without
/// dense canonical CPU aggregation. Draws all export/import regions from a
/// pre-registered `HostStagingPool` (zero per-request allocation or transport
/// memory registration).
pub struct Qwen3_5ShardTransferAdapter<T: WeightElement + ElementType> {
    source_layout: Option<Qwen3_5ParallelConfig>,
    destination_layout: Qwen3_5ParallelConfig,
    staging_pool: Arc<HostStagingPool>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: WeightElement + ElementType> Clone for Qwen3_5ShardTransferAdapter<T> {
    fn clone(&self) -> Self {
        Self {
            source_layout: self.source_layout,
            destination_layout: self.destination_layout,
            staging_pool: self.staging_pool.clone(),
            _marker: PhantomData,
        }
    }
}

impl<T: WeightElement + ElementType> Qwen3_5ShardTransferAdapter<T> {
    pub fn new(
        source_layout: Qwen3_5ParallelConfig,
        destination_layout: Qwen3_5ParallelConfig,
        staging_pool: Arc<HostStagingPool>,
    ) -> Self {
        Self {
            source_layout: Some(source_layout),
            destination_layout,
            staging_pool,
            _marker: PhantomData,
        }
    }

    /// Decode-side adapter that accepts any valid source layout targeting
    /// `destination_layout` with matching dtype, schema version, and token count.
    pub fn for_decode(
        destination_layout: Qwen3_5ParallelConfig,
        staging_pool: Arc<HostStagingPool>,
    ) -> Self {
        Self {
            source_layout: None,
            destination_layout,
            staging_pool,
            _marker: PhantomData,
        }
    }

    fn validate_manifest_layout(
        &self,
        destination_layout: Qwen3_5ParallelConfig,
        manifest: &TransferManifest,
        prompt_len: usize,
    ) -> Result<(), EngineError> {
        if manifest.schema_version != SHARD_TRANSFER_SCHEMA_VERSION {
            return Err(EngineError::InvalidInput(format!(
                "unsupported Qwen3.5 shard transfer schema version {}",
                manifest.schema_version
            )));
        }
        if let Some(src) = self.source_layout {
            let expected_tag = shard_layout_tag::<T>(src, destination_layout, prompt_len);
            if manifest.layout_tag != expected_tag {
                return Err(EngineError::InvalidInput(format!(
                    "manifest layout tag '{}' differs from expected '{expected_tag}'",
                    manifest.layout_tag
                )));
            }
        } else {
            let prefix = format!("qwen3_5:{}:", T::DTYPE);
            let suffix = format!(
                "->{}x{}x{}:tokens={}",
                destination_layout.tp_size,
                destination_layout.attention_tp_size,
                destination_layout.ep_size,
                prompt_len
            );
            if !manifest.layout_tag.starts_with(&prefix) || !manifest.layout_tag.ends_with(&suffix)
            {
                return Err(EngineError::InvalidInput(format!(
                    "manifest layout tag '{}' incompatible with decode target '{prefix}*{suffix}'",
                    manifest.layout_tag
                )));
            }
        }
        Ok(())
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
                &self.staging_pool,
            )
            .await
            .map_err(|e| EngineError::Internal(e.to_string()))?;
        // Attach the source KVContext as a composed lease on the first region so
        // BOTH the staging-pool slot guard AND source KV pool slots remain reserved
        // until `TransferEvent::SourceDrained`.
        let lease: Arc<dyn Send + Sync> = Arc::new(SourceContextLease {
            _context: Mutex::new(context),
        });
        let mut owned = regions.into_regions();
        let first = owned.remove(0).with_lease(lease);
        owned.insert(0, first);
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
        self.validate_manifest_layout(model.parallel_config(), manifest, prompt_len)?;
        model
            .allocate_pooled_receive_buffers(prompt_len, None, &self.staging_pool)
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
        self.validate_manifest_layout(model.parallel_config(), &manifest, prompt_tokens.len())?;
        model
            .import_pooled_shard_buffers(&regions, &prompt_tokens, pool)
            .await
            .map_err(|e| EngineError::Internal(e.to_string()))
    }
}
