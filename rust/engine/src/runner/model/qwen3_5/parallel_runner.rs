//! Adapt rank-local pooled execution to the existing Runner model contract.

use std::sync::Arc;

use cuda_async::{
    device_operation::{value, with_context, DeviceOp},
    scheduling_policies::SchedulingPolicy,
};
use cutile::core::ElementType;

use super::{Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool};
use crate::runner::{
    loader::WeightElement,
    model::{CausalModel, ModelError, ModelInput, NextToken},
};

impl<T: WeightElement + ElementType> CausalModel<Qwen3_5ParallelStatePool<T>>
    for Qwen3_5ParallelEngine<T>
{
    fn tokenizer(&self) -> &tokenizers::Tokenizer {
        self.tokenizer()
    }
    fn is_eos(&self, token: u32) -> bool {
        self.is_eos(token)
    }
    fn validate_input(&self, tokens: &[u32]) -> Result<(), ModelError> {
        self.collective.check()?;
        self.ranks[0].validate_input(tokens)
    }

    async fn forward(
        &self,
        batch: &mut [ModelInput<'_, Qwen3_5ParallelStatePool<T>>],
        policy: Arc<dyn SchedulingPolicy>,
    ) -> Vec<Result<NextToken, ModelError>> {
        let admission = Arc::new(self.admission.clone().lock_owned().await);
        let mut outputs = Vec::with_capacity(batch.len());
        // shortcut: sessions execute serially with host feedback, as in the
        // single-rank model; add packed rank execution when tuning throughput.
        for input in batch {
            let result = async {
                self.collective.check()?;
                if !input.kv.has_owned_pool_state() {
                    return Err(ModelError::InvalidInput(
                        "context has been invalidated".into(),
                    ));
                }
                let tokens = input.token_ids.host()?;
                self.validate_input(tokens)?;
                let state = input.kv.state();
                if input.kv.is_pending()
                    || tokens.len() <= input.kv.ready_len()
                    || tokens.len() > input.kv.max_seq_len()
                    || !Arc::ptr_eq(&state.domain, &self.collective)
                    || state.ranks.len() != self.ranks.len()
                {
                    return Err(ModelError::InvalidInput(
                        "expected an idle parallel context and extending history".into(),
                    ));
                }
                // Reject malformed histories before any rank can enter a collective.
                for (engine, rank) in self.ranks.iter().zip(&state.ranks) {
                    if !rank.has_owned_pool_state()
                        || rank.is_pending()
                        || rank.ready_len() != input.kv.ready_len()
                    {
                        return Err(ModelError::InvalidInput(
                            "invalid rank state or progress".into(),
                        ));
                    }
                    rank.state()
                        .validate(&engine.owner, tokens, rank.ready_len())
                        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                }
                let count = tokens.len() - input.kv.ready_len();
                with_context(|exec| value(input.kv.prepare_append(count, exec)))
                    .schedule(&policy)?
                    .await??;
                let tokens = Arc::new(tokens.to_vec());
                let ranks = std::mem::take(&mut input.kv.state_mut().ranks);
                let runtime = tokio::runtime::Handle::current();
                let mut jobs = Vec::with_capacity(ranks.len());
                for (engine, mut rank) in self.ranks.iter().cloned().zip(ranks) {
                    let tokens = tokens.clone();
                    let runtime = runtime.clone();
                    let domain = self.collective.clone();
                    let groups = self.groups.clone();
                    let admission = admission.clone();
                    jobs.push(tokio::task::spawn_blocking(move || {
                        // Retain the admission guard and physical contexts even if
                        // the caller cancels while these workers drain GPU work.
                        let _admission = admission;
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            runtime.block_on(async {
                                engine
                                    .next_tokens(
                                        &mut [ModelInput {
                                            token_ids: tokens.as_slice().into(),
                                            kv: &mut rank,
                                        }],
                                        engine.policy.clone(),
                                    )
                                    .await
                                    .remove(0)
                            })
                        }))
                        .unwrap_or_else(|_| {
                            Err(ModelError::Execution("parallel rank panicked".into()))
                        });
                        if let Err(error) = &result {
                            domain.abort(error.to_string());
                            for group in groups.iter() {
                                group.abort(error.to_string());
                            }
                        }
                        (rank, result)
                    }));
                }
                let mut prediction = None;
                let mut failure = None;
                for job in jobs {
                    match job.await {
                        Ok((rank, result)) => {
                            input.kv.state_mut().ranks.push(rank);
                            match result {
                                Ok(token) => {
                                    if prediction.is_some_and(|previous| previous != token) {
                                        failure.get_or_insert(ModelError::Execution(
                                            "parallel ranks disagree on token".into(),
                                        ));
                                    }
                                    prediction = Some(token);
                                }
                                Err(error) => {
                                    failure.get_or_insert(error);
                                }
                            }
                        }
                        Err(error) => {
                            self.collective.abort(error.to_string());
                            for group in self.groups.iter() {
                                group.abort(error.to_string());
                            }
                            failure.get_or_insert(ModelError::Execution(error.to_string()));
                        }
                    }
                }
                if let Some(error) = failure {
                    self.collective.abort(error.to_string());
                    for group in self.groups.iter() {
                        group.abort(error.to_string());
                    }
                    return Err(error);
                }
                input.kv.commit_append()?;
                Ok(NextToken::Host(prediction.expect("nonempty rank group")))
            }
            .await;
            if result.is_err()
                && input.kv.has_owned_pool_state()
                && (input.kv.is_pending() || self.collective.check().is_err())
            {
                input.kv.invalidate();
            }
            outputs.push(result);
        }
        outputs
    }
}
