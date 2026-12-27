//! Gather a canonical host snapshot, then repartition for an independent target.

use std::sync::Arc;

use anyhow::{ensure, Result};
use cutile::core::ElementType;

use super::{
    Qwen3_5ParallelContext, Qwen3_5ParallelEngine, Qwen3_5ParallelSessionState,
    Qwen3_5ParallelStatePool, Qwen3_5Snapshot,
};
use crate::{
    runner::{
        kv_pool::{KVContext, KVPool},
        loader::WeightElement,
    },
    scheduler::CacheNamespace,
};

impl<T: WeightElement + ElementType> Qwen3_5ParallelEngine<T> {
    fn validate_import(
        &self,
        snapshot: &Qwen3_5Snapshot,
        namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<()> {
        self.collective.check()?;
        for rank in &self.ranks {
            snapshot.validate_canonical(rank, namespace, max_seq_len)?;
        }
        Ok(())
    }

    pub async fn export_state(
        &self,
        state: &mut Qwen3_5ParallelContext<T>,
        namespace: CacheNamespace,
    ) -> Result<Arc<Qwen3_5Snapshot>> {
        let _admission = self.admission.lock().await;
        self.collective.check()?;
        ensure!(
            state.is_valid()
                && Arc::ptr_eq(&state.owner, &self.collective)
                && state.states.len() == self.ranks.len(),
            "invalid parallel snapshot source or owner"
        );
        state.valid = false;
        let mut ranks = Vec::with_capacity(self.ranks.len());
        for (engine, state) in self.ranks.iter().zip(&mut state.states) {
            ranks.push(engine.export_state(state, namespace).await?);
        }
        let snapshot = Qwen3_5Snapshot::assemble::<T>(&ranks)?;
        state.valid = true;
        // Admission covers only local copying/assembly, never a later network wait.
        Ok(snapshot)
    }

    pub async fn import_state(
        &self,
        snapshot: &Arc<Qwen3_5Snapshot>,
        namespace: CacheNamespace,
        max_seq_len: usize,
    ) -> Result<Qwen3_5ParallelContext<T>> {
        let _admission = self.admission.lock().await;
        self.validate_import(snapshot, namespace, max_seq_len)?;
        let mut states = Vec::with_capacity(self.ranks.len());
        for engine in &self.ranks {
            states.push(
                engine
                    .import_state(snapshot, namespace, max_seq_len)
                    .await?,
            );
        }
        Ok(Qwen3_5ParallelContext {
            states,
            owner: self.collective.clone(),
            valid: true,
        })
    }

    pub async fn export_pooled_state(
        &self,
        state: &mut KVContext<Qwen3_5ParallelStatePool<T>>,
        namespace: CacheNamespace,
    ) -> Result<Arc<Qwen3_5Snapshot>> {
        let _admission = self.admission.lock().await;
        self.collective.check()?;
        ensure!(
            state.has_owned_pool_state() && !state.is_pending(),
            "expected an idle parallel pooled source"
        );
        let ready_len = state.ready_len();
        ensure!(
            Arc::ptr_eq(&state.state().domain, &self.collective)
                && state.state().ranks.len() == self.ranks.len(),
            "parallel pool belongs to another engine"
        );
        let mut ranks = Vec::with_capacity(self.ranks.len());
        for (engine, state) in self.ranks.iter().zip(&mut state.state_mut().ranks) {
            ensure!(
                state.ready_len() == ready_len,
                "parallel pooled progress mismatch"
            );
            ranks.push(engine.export_pooled_state(state, namespace).await?);
        }
        Qwen3_5Snapshot::assemble::<T>(&ranks)
    }

    pub async fn import_pooled_state(
        &self,
        snapshot: &Arc<Qwen3_5Snapshot>,
        namespace: CacheNamespace,
        pool: Arc<Qwen3_5ParallelStatePool<T>>,
    ) -> Result<KVContext<Qwen3_5ParallelStatePool<T>>> {
        let _admission = self.admission.lock().await;
        self.validate_import(snapshot, namespace, pool.max_seq_len())?;
        ensure!(
            Arc::ptr_eq(&pool.domain, &self.collective),
            "parallel pool belongs to another engine"
        );
        let mut ranks = Vec::with_capacity(self.ranks.len());
        for (engine, pool) in self.ranks.iter().zip(&pool.ranks) {
            ranks.push(
                engine
                    .import_pooled_state(snapshot, namespace, pool.clone())
                    .await?,
            );
        }
        let state = Qwen3_5ParallelSessionState {
            domain: pool.domain.clone(),
            owner: pool.owner.clone(),
            ranks,
        };
        Ok(KVContext::from_imported(pool, state, snapshot.ready_len())?)
    }
}
