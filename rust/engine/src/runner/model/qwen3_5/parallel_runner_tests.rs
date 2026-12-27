use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::{atomic::Ordering, Arc},
    time::Duration,
};

use anyhow::{ensure, Result};
use cuda_async::device_operation::{value, with_context, DeviceOp};
use cutile::core::bf16;
use futures::{FutureExt, TryStreamExt};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::{Qwen3_5ParallelConfig, Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool};
use crate::{
    runner::{
        kv_pool::{KVContext, KVPool},
        model::{submission::tests::Gate, CausalModel, ModelInput},
        model_runner::RunnerBuilder,
    },
    scheduler::Scheduler,
    types::{SamplingConfig, SessionRequest},
};

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL"]
async fn qwen3_5_parallel_runner_pools_streams_and_sessions() -> Result<()> {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let policy = cuda_async::device_context::global_policy(0)?;
    // Different attention/EP memberships exercise both group views in Runner.
    let model = Qwen3_5ParallelEngine::<bf16>::simulated(
        &path,
        0,
        Qwen3_5ParallelConfig {
            tp_size: 4,
            attention_tp_size: 2,
            ep_size: 4,
        },
    )
    .await?;
    let mut config = model.kv_pool_config(32)?;
    config.max_rows = 2;
    config.num_slots = 12;
    let pool = Qwen3_5ParallelStatePool::new(&model, config).await?;
    let initial = pool.metrics();
    {
        let a = KVContext::new(pool.clone())?;
        let mut b = KVContext::new(pool.clone())?;
        // Make only rank 0 available: the next allocation must roll it back
        // when rank 1 cannot allocate its row.
        drop(b.state_mut().ranks.remove(0));
        let reserved = pool.metrics();
        assert!(matches!(
            KVContext::new(pool.clone()),
            Err(crate::runner::kv_pool::KVContextError::Pool(
                crate::runner::kv_pool::KVPoolError::CapacityExhausted(_)
            ))
        ));
        assert_eq!(pool.metrics(), reserved, "partial rank allocation leaked");
        drop((a, b));
    }
    assert_eq!(pool.metrics(), initial);
    {
        let mut a = KVContext::new(pool.clone())?;
        let mut b = KVContext::new(pool.clone())?;
        let reserved = pool.metrics();
        assert!(KVContext::new(pool.clone()).is_err());
        assert_eq!(pool.metrics(), reserved, "partial row allocation leaked");
        assert_eq!(pool.metrics().layers.assigned_bytes, 0);
        let ids = [1, 7, 9, 3, 12, 8];
        let mut reference = model.new_context(32).await?;
        let expected = model.step_with_logits(&ids[..2], &mut reference).await?.0;
        let outputs = model
            .next_tokens(
                &mut [
                    ModelInput {
                        token_ids: ids[..2].into(),
                        kv: &mut a,
                    },
                    ModelInput {
                        token_ids: ids[..2].into(),
                        kv: &mut b,
                    },
                ],
                policy.clone(),
            )
            .await;
        for output in outputs {
            assert_eq!(output?, expected);
        }
        assert_eq!((a.ready_len(), b.ready_len()), (2, 2));
        let expected = model.step_with_logits(&ids[..5], &mut reference).await?.0;
        let bad_history = [1, 8, 9];
        let outputs = model
            .next_tokens(
                &mut [
                    ModelInput {
                        token_ids: ids[..5].into(),
                        kv: &mut a,
                    },
                    ModelInput {
                        token_ids: bad_history.as_slice().into(),
                        kv: &mut b,
                    },
                ],
                policy.clone(),
            )
            .await;
        assert_eq!(*outputs[0].as_ref().unwrap(), expected);
        assert!(outputs[1].is_err());
        assert_eq!(b.ready_len(), 2, "invalid peer changed committed history");
        assert!(!b.is_pending() && b.has_owned_pool_state());
        // A capacity error is rejected before collective entry and releases all
        // affected rank contexts, without poisoning this domain's other sessions.
        let too_many = [1, 7, 9, 3, 12, 8, 1, 1, 1, 1, 1];
        assert!(model
            .next_tokens(
                &mut [ModelInput {
                    token_ids: too_many.as_slice().into(),
                    kv: &mut a,
                }],
                policy.clone()
            )
            .await[0]
            .is_err());
        assert!(!a.has_owned_pool_state());
        assert!(model
            .next_tokens(
                &mut [ModelInput {
                    token_ids: ids[..3].into(),
                    kv: &mut b,
                }],
                policy.clone()
            )
            .await[0]
            .is_ok());
    }
    assert_eq!(pool.metrics(), initial);
    // Foreign raw pool state must be rejected before physical work starts.
    {
        let other = Qwen3_5ParallelStatePool::new(&model, config).await?;
        let mut raw = pool.alloc_state()?;
        assert!(
            with_context(|exec| value(other.prepare_append(&mut raw, 0..1, exec)))
                .schedule(&policy)?
                .await?
                .is_err()
        );
        pool.release_state(raw);
    }
    assert_eq!(pool.metrics(), initial);

    let prompt = "hello world again";
    let delta = " next";
    let mut history = model
        .tokenizer()
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .get_ids()
        .to_vec();
    let mut reference = model.new_context(32).await?;
    let mut expected = Vec::new();
    for _ in 0..2 {
        let next = model.step_with_logits(&history, &mut reference).await?.0;
        if model.is_eos(next) {
            break;
        }
        expected.push(next);
        history.push(next);
    }
    let expected_text = model
        .tokenizer()
        .decode(&expected, true)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    history.extend_from_slice(
        model
            .tokenizer()
            .encode(delta, false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .get_ids(),
    );
    let next = model.step_with_logits(&history, &mut reference).await?.0;
    let delta_text = if model.is_eos(next) {
        String::new()
    } else {
        model
            .tokenizer()
            .decode(&[next], true)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
    };
    drop(reference);
    let cancel = CancellationToken::new();
    let (commands, command_rx) = mpsc::unbounded_channel();
    let (replies, reply_rx) = mpsc::unbounded_channel();
    let scheduler = Scheduler::new(cancel.child_token(), commands, reply_rx);
    let owned_pool = pool.clone();
    let runner = RunnerBuilder::default()
        .with_max_batch_tokens(NonZeroUsize::new(2).unwrap())
        .with_overlap(false)
        .with_model_factory(move || async move { Ok(model) })
        .with_pool_factory(move |_| async move { Ok(owned_pool) })
        .with_policy_factory(move || Ok(policy))
        .build(command_rx, replies)
        .await?;
    let task = tokio::spawn(runner.run(cancel.child_token()));
    let checked: Result<()> = async {
        let session = scheduler.open_session().await?;
        let mut request = SessionRequest::new(Some(session), prompt.to_owned());
        request.sampling = Some(SamplingConfig {
            max_new_tokens: Some(2),
            ..Default::default()
        });
        let mut peer = request.clone();
        peer.session_id = None;
        // Admit both before consuming either stream, so Runner can batch them.
        let first = scheduler.execute_stream(request.clone())?;
        let second = scheduler.execute_stream(peer.clone())?;
        let (first, second) = tokio::join!(
            first.try_fold(String::new(), |mut text, response| async move {
                text.push_str(&response.output);
                Ok(text)
            }),
            second.try_fold(String::new(), |mut text, response| async move {
                text.push_str(&response.output);
                Ok(text)
            }),
        );
        assert_eq!(first?, expected_text);
        assert_eq!(second?, expected_text);
        let mut continuation = SessionRequest::new(Some(session), delta.to_owned());
        continuation.sampling = Some(SamplingConfig {
            max_new_tokens: Some(1),
            ..Default::default()
        });
        assert_eq!(scheduler.execute(continuation).await?.output, delta_text);
        scheduler.close_session(session).await?;
        assert_eq!(pool.metrics(), initial);
        assert_eq!(scheduler.execute(peer).await?.output, expected_text);
        Ok(())
    }
    .await;
    cancel.cancel();
    scheduler.wait_stopped().await;
    task.await?;
    checked?;
    assert_eq!(pool.metrics(), initial);
    ensure!(pool.can_append(12, 2), "rank resources were not released");
    Ok(())
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL; gated cancellation and collective failure"]
async fn qwen3_5_parallel_runner_cancellation_and_failure_drain_ranks() -> Result<()> {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let policy = cuda_async::device_context::global_policy(0)?;
    let model = Qwen3_5ParallelEngine::<bf16>::simulated(
        &path,
        0,
        Qwen3_5ParallelConfig {
            tp_size: 2,
            attention_tp_size: 2,
            ep_size: 2,
        },
    )
    .await?;
    let pool = Qwen3_5ParallelStatePool::new(&model, model.kv_pool_config(8)?).await?;
    let initial = pool.metrics();
    let ids = [1, 7, 9, 3];
    for fail in [false, true] {
        let mut kv = KVContext::new(pool.clone())?;
        // Warm both multi-token and decode shapes, all allocations and modules
        // before blocking any stream. Reuse this initialized session under gate.
        for end in [2, 3] {
            model
                .next_tokens(
                    &mut [ModelInput {
                        token_ids: ids[..end].into(),
                        kv: &mut kv,
                    }],
                    policy.clone(),
                )
                .await
                .remove(0)?;
        }
        let gate = Gate::arm(&model.ranks[1].policy.next_stream()?)?;
        let expired = gate.expired.clone();
        let mut inputs = [ModelInput {
            token_ids: ids.as_slice().into(),
            kv: &mut kv,
        }];
        let mut forward = model.next_tokens(&mut inputs, policy.clone()).boxed();
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                result = &mut forward => panic!("gated rank completed early: {result:?}"),
                _ = async { while model.ranks.iter().any(|rank| Arc::strong_count(rank) < 2) { tokio::task::yield_now().await; } } => {}
            }
        }).await?;
        if fail {
            model.groups[0].abort("injected rank communication failure".into());
            // Release before awaiting GPU drain on the current thread.
            drop(gate);
            let outputs = forward.await;
            assert!(outputs[0].is_err());
            drop(inputs);
            assert_eq!(kv.ready_len(), 3, "failed step published progress");
            assert!(!kv.has_owned_pool_state());
            assert!(model.collective.check().is_err());
        } else {
            drop(forward);
            drop(inputs);
            assert_eq!(kv.ready_len(), 3, "cancelled step published progress");
            drop(kv);
            assert!(
                !pool.can_append(0, 1),
                "cancelled work released rank rows too early"
            );
            assert!(
                model.admission.try_lock().is_err(),
                "cancelled work released admission too early"
            );
            drop(gate);
            let _drained = model.admission.lock().await;
            tokio::time::timeout(Duration::from_secs(5), async {
                while pool.metrics() != initial {
                    tokio::task::yield_now().await;
                }
            })
            .await?;
            assert!(model.collective.check().is_ok());
        }
        assert!(
            !expired.load(Ordering::Acquire),
            "parallel Runner gate expired"
        );
        assert_eq!(pool.metrics(), initial);
    }
    Ok(())
}
