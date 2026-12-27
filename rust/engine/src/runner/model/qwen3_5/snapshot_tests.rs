use super::*;

use cutile::core::{bf16, ElementType};
use futures::{poll, FutureExt};
use std::{path::PathBuf, sync::atomic::Ordering};

use crate::runner::{
    model::qwen3_5::{Qwen3_5ParallelConfig, Qwen3_5ParallelEngine, Qwen3_5ParallelStatePool},
    model::{submission::tests::Gate, CausalModel, ModelInput},
};

const NAMESPACE: CacheNamespace = CacheNamespace(42);
const IDS: [u32; 7] = [1, 7, 9, 3, 12, 8, 5];

fn phase(name: &str) {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    eprintln!("snapshot_phase,{ms},{name}");
}

async fn append<T: WeightElement + ElementType>(
    model: &Qwen3_5Engine<T>,
    kv: &mut KVContext<Qwen3_5StatePool<T>>,
    tokens: &[u32],
) -> Result<u32> {
    Ok(model
        .next_tokens(
            &mut [ModelInput {
                token_ids: tokens.into(),
                kv,
            }],
            model.policy.clone(),
        )
        .await
        .remove(0)?)
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL (tiny fixture or real checkpoint)"]
async fn bf16_complete_snapshot_round_trip() -> Result<()> {
    round_trip::<bf16>().await
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL pointing to tiny fixture"]
async fn fp32_complete_snapshot_round_trip() -> Result<()> {
    round_trip::<f32>().await
}

async fn round_trip<T: WeightElement + ElementType>() -> Result<()> {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let config: Qwen3_5Config = crate::runner::loader::WeightLoader::new(&path)?.config()?;
    ensure!(
        T::DTYPE == bf16::DTYPE || config.text_config.hidden_size <= 128,
        "FP32 snapshot oracle requires the tiny fixture"
    );
    let policy = cuda_async::device_context::global_policy(0)?;
    phase("load_start");
    let source = Arc::new(Qwen3_5Engine::<T>::load(&path, &policy).await?);
    // Independent engine owners exercise cross-instance import on the tiny model.
    // One loaded 35B model avoids duplicating ~65 GiB weights on this GPU.
    let destination = if config.text_config.hidden_size <= 128 {
        Arc::new(Qwen3_5Engine::<T>::load(&path, &policy).await?)
    } else {
        source.clone()
    };
    phase("loaded");
    let mut original = source.new_context(8).await?;
    phase("prefill");
    for end in [2, 5] {
        source.step_with_logits(&IDS[..end], &mut original).await?;
    }
    phase("export");
    let snapshot = source.export_state(&mut original, NAMESPACE).await?;
    assert!(original.is_valid());
    assert_eq!(snapshot.tokens(), &IDS[..5]);
    assert_eq!(
        snapshot.byte_len(),
        source.execution_config().state_bytes::<T>(5).unwrap()
    );
    let mut expected = Vec::new();
    phase("decode_import");
    for end in [6, 7] {
        expected.push(source.step_with_logits(&IDS[..end], &mut original).await?);
    }
    let mut restored = destination.import_state(&snapshot, NAMESPACE, 16).await?;
    assert!(restored.is_valid());
    assert_eq!(restored.ready_len(), 5);
    assert_eq!(
        destination.export_state(&mut restored, NAMESPACE).await?,
        snapshot,
        "all state bytes must survive import, including convolution/recurrent tensors"
    );
    for (end, expected) in [6, 7].into_iter().zip(expected) {
        let actual = destination
            .step_with_logits(&IDS[..end], &mut restored)
            .await?;
        assert_eq!(actual.0, expected.0);
        assert!(
            actual
                .1
                .iter()
                .zip(&expected.1)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "snapshot decode logits differ at {end}"
        );
    }
    // A foreign engine context cannot be exported even when dimensions match.
    let mut wrong_owner = source.new_context(8).await?;
    wrong_owner.owner = Arc::new(());
    assert!(source
        .export_state(&mut wrong_owner, NAMESPACE)
        .await
        .is_err());
    assert!(source
        .export_state(&mut source.new_context(8).await?, NAMESPACE)
        .await
        .is_err());

    phase("pooled_round_trip");
    let mut cfg = source.kv_pool_config(16)?;
    cfg.max_rows = 3;
    cfg.num_slots = 24;
    let source_pool = Qwen3_5StatePool::new(&source, cfg, &policy).await?;
    let target_pool = Qwen3_5StatePool::new(&destination, cfg, &policy).await?;
    let source_initial = source_pool.metrics();
    let target_initial = target_pool.metrics();
    {
        let mut a = KVContext::new(source_pool.clone())?;
        let mut peer = KVContext::new(source_pool.clone())?;
        append(&source, &mut a, &IDS[..2]).await?;
        append(&source, &mut peer, &IDS[..1]).await?;
        append(&source, &mut a, &IDS[..5]).await?;
        let snapshot = source.export_pooled_state(&mut a, NAMESPACE).await?;
        assert_eq!(
            snapshot.byte_len(),
            source.execution_config().state_bytes::<T>(5).unwrap()
        );
        // Fragment destination free slots too; transferred logical rows must be
        // rebuilt using its own mapping rather than copying source slot IDs.
        let mut keeper = KVContext::new(target_pool.clone())?;
        let mut hole = KVContext::new(target_pool.clone())?;
        let mut keeper2 = KVContext::new(target_pool.clone())?;
        append(&destination, &mut keeper, &IDS[..2]).await?;
        append(&destination, &mut hole, &IDS[..2]).await?;
        append(&destination, &mut keeper2, &IDS[..1]).await?;
        drop(hole);
        let mut imported = destination
            .import_pooled_state(&snapshot, NAMESPACE, target_pool.clone())
            .await?;
        assert_eq!(imported.ready_len(), 5);
        assert!(!imported.is_pending());
        assert_eq!(
            destination
                .export_pooled_state(&mut imported, NAMESPACE)
                .await?,
            snapshot
        );
        // Both storage directions use exactly the same snapshot schema.
        let mut contiguous = destination.import_state(&snapshot, NAMESPACE, 16).await?;
        assert_eq!(
            destination.export_state(&mut contiguous, NAMESPACE).await?,
            snapshot
        );
        for end in [6, 7] {
            let expected = append(&source, &mut a, &IDS[..end]).await?;
            assert_eq!(
                append(&destination, &mut imported, &IDS[..end]).await?,
                expected
            );
            assert_eq!(
                destination
                    .step_with_logits(&IDS[..end], &mut contiguous)
                    .await?
                    .0,
                expected
            );
            assert_eq!(
                source.export_pooled_state(&mut a, NAMESPACE).await?,
                destination
                    .export_pooled_state(&mut imported, NAMESPACE)
                    .await?
            );
        }
        // Failed import returns every reservation, including lazy recurrent state.
        assert!(destination
            .import_pooled_state(&snapshot, NAMESPACE, target_pool.clone())
            .await
            .is_err());
    }
    assert_eq!(source_pool.metrics(), source_initial);
    assert_eq!(target_pool.metrics(), target_initial);
    let before = target_pool.metrics();
    assert!(destination
        .import_pooled_state(&snapshot, CacheNamespace(43), target_pool.clone())
        .await
        .is_err());
    assert!(destination
        .import_state(&snapshot, NAMESPACE, 4)
        .await
        .is_err());
    assert_eq!(target_pool.metrics(), before);
    // Malformed metadata/data fail before allocating destination state.
    let mut snapshot = snapshot;
    Arc::get_mut(&mut snapshot).unwrap().version += 1;
    assert!(destination
        .import_pooled_state(&snapshot, NAMESPACE, target_pool.clone())
        .await
        .is_err());
    Arc::get_mut(&mut snapshot).unwrap().version = VERSION;
    Arc::get_mut(&mut snapshot).unwrap().dtype = "bad".into();
    assert!(destination
        .import_state(&snapshot, NAMESPACE, 16)
        .await
        .is_err());
    Arc::get_mut(&mut snapshot).unwrap().dtype = T::DTYPE.to_string();
    Arc::get_mut(&mut snapshot).unwrap().partition.rank += 1;
    assert!(destination
        .import_state(&snapshot, NAMESPACE, 16)
        .await
        .is_err());
    Arc::get_mut(&mut snapshot).unwrap().partition.rank -= 1;
    let StateLayer::Delta { conv, .. } = &mut Arc::get_mut(&mut snapshot).unwrap().layers[0] else {
        unreachable!()
    };
    conv.bytes.pop();
    assert!(destination
        .import_pooled_state(&snapshot, NAMESPACE, target_pool.clone())
        .await
        .is_err());
    assert_eq!(target_pool.metrics(), before);
    // A begun but uncommitted update is not a snapshot source.
    let mut pending = source.new_context(8).await?;
    source.step_with_logits(&IDS[..2], &mut pending).await?;
    with_context(|exec| value(pending.begin(&IDS[..3], 2..3, None, exec).map(drop)))
        .schedule(&policy)?
        .await??;
    assert!(source.export_state(&mut pending, NAMESPACE).await.is_err());
    phase("done");
    Ok(())
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL pointing to tiny fixture; gated GPU copies"]
async fn snapshot_gpu_visibility_and_cancelled_export() -> Result<()> {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let config: Qwen3_5Config = crate::runner::loader::WeightLoader::new(&path)?.config()?;
    ensure!(
        config.text_config.hidden_size <= 128,
        "gated snapshot test requires tiny fixture"
    );
    let device = cutile::cuda_core::Context::new(0)?;
    let policy: Arc<dyn cuda_async::scheduling_policies::SchedulingPolicy> =
        Arc::new(cuda_async::scheduling_policies::SingleStream::new(&device)?);
    let model = Qwen3_5Engine::<bf16>::load(&path, &policy).await?;
    let mut source = model.new_context(8).await?;
    model.step_with_logits(&IDS[..5], &mut source).await?;
    let snapshot = model.export_state(&mut source, NAMESPACE).await?;
    drop(model.import_state(&snapshot, NAMESPACE, 8).await?);
    let gate = Gate::arm(&policy.next_stream()?)?;
    let expired = gate.expired.clone();
    let mut imported = model.import_state(&snapshot, NAMESPACE, 8).boxed();
    let first = poll!(&mut imported);
    assert!(
        !expired.load(Ordering::Acquire),
        "import submission blocked until the gate expired"
    );
    assert!(
        first.is_pending(),
        "import was published before H2D completion"
    );
    assert!(
        Arc::strong_count(&snapshot) > 1,
        "GPU import did not retain host snapshot"
    );
    drop(gate);
    let mut destination = imported.await?;
    assert!(destination.is_valid());
    assert!(
        !expired.load(Ordering::Acquire),
        "snapshot import gate expired"
    );
    assert_eq!(
        model.export_state(&mut destination, NAMESPACE).await?,
        snapshot
    );

    // Warm export buffers above; all copies below reuse initialized storage.
    let gate = Gate::arm(&policy.next_stream()?)?;
    let expired = gate.expired.clone();
    let mut exporting = model.export_state(&mut source, NAMESPACE).boxed();
    assert!(
        poll!(&mut exporting).is_pending(),
        "export published host bytes before DMA completion"
    );
    drop(gate); // release before dropping a future that may drain this stream
    drop(exporting);
    assert!(
        !source.is_valid(),
        "cancelled export restored source validity"
    );
    assert!(model
        .step_with_logits(&IDS[..6], &mut source)
        .await
        .is_err());
    assert!(
        !expired.load(Ordering::Acquire),
        "snapshot export gate expired"
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL (tiny fixture or real checkpoint)"]
async fn parallel_snapshot_preserves_rank_state_and_pool_ownership() -> Result<()> {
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
    let mut original = model.new_context(8).await?;
    for end in [2, 5] {
        model.step_with_logits(&IDS[..end], &mut original).await?;
    }
    let snapshot = model.export_state(&mut original, NAMESPACE).await?;
    assert_eq!(snapshot.tokens(), &IDS[..5]);
    assert_eq!(
        snapshot.byte_len(),
        model.config().text_config.state_bytes::<bf16>(5).unwrap()
    );
    let mut restored = model.import_state(&snapshot, NAMESPACE, 16).await?;
    for end in [6, 7] {
        let expected = model.step_with_logits(&IDS[..end], &mut original).await?;
        let actual = model.step_with_logits(&IDS[..end], &mut restored).await?;
        assert_eq!(actual.0, expected.0);
        assert!(actual
            .1
            .iter()
            .zip(&expected.1)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    let mut config = model.kv_pool_config(16)?;
    config.max_rows = 2;
    config.num_slots = 16;
    let pool = Qwen3_5ParallelStatePool::new(&model, config).await?;
    let initial = pool.metrics();
    {
        let mut a = model
            .import_pooled_state(&snapshot, NAMESPACE, pool.clone())
            .await?;
        assert_eq!(a.ready_len(), 5);
        let pool_snapshot = model.export_pooled_state(&mut a, NAMESPACE).await?;
        let mut b = model
            .import_pooled_state(&pool_snapshot, NAMESPACE, pool.clone())
            .await?;
        for end in [6, 7] {
            let outputs = model
                .next_tokens(
                    &mut [
                        ModelInput {
                            token_ids: IDS[..end].into(),
                            kv: &mut a,
                        },
                        ModelInput {
                            token_ids: IDS[..end].into(),
                            kv: &mut b,
                        },
                    ],
                    policy.clone(),
                )
                .await;
            assert_eq!(outputs[0].as_ref().unwrap(), outputs[1].as_ref().unwrap());
        }
    }
    assert_eq!(pool.metrics(), initial);
    // Force rank 0 to allocate an import before rank 1 runs out of rows.
    {
        let a = KVContext::new(pool.clone())?;
        let mut b = KVContext::new(pool.clone())?;
        drop(b.state_mut().ranks.remove(0));
        let before = pool.metrics();
        assert!(model
            .import_pooled_state(&snapshot, NAMESPACE, pool.clone())
            .await
            .is_err());
        assert_eq!(
            pool.metrics(),
            before,
            "partial rank import leaked resources"
        );
        drop((a, b));
    }
    assert_eq!(pool.metrics(), initial);
    assert!(model
        .import_pooled_state(&snapshot, CacheNamespace(43), pool.clone())
        .await
        .is_err());
    assert_eq!(pool.metrics(), initial);
    Ok(())
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL pointing to tiny fixture; unequal TP/EP layouts"]
async fn heterogeneous_snapshot_gpu_round_trip() -> Result<()> {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    hetero::<f32>().await?;
    hetero::<bf16>().await
}

async fn hetero<T: WeightElement + ElementType>() -> Result<()> {
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let config: Qwen3_5Config = crate::runner::loader::WeightLoader::new(&path)?.config()?;
    ensure!(
        config.text_config.hidden_size <= 128,
        "heterogeneous GPU oracle requires tiny fixture"
    );
    let policy = cuda_async::device_context::global_policy(0)?;
    let layouts = [(1, 1, 1), (2, 2, 2), (4, 2, 4)];
    let mut models = Vec::new();
    let mut pools = Vec::new();
    for (world, attention, ep) in layouts {
        let model = Qwen3_5ParallelEngine::<T>::simulated(
            &path,
            0,
            Qwen3_5ParallelConfig {
                tp_size: world,
                attention_tp_size: attention,
                ep_size: ep,
            },
        )
        .await?;
        let mut config = model.kv_pool_config(16)?;
        config.max_rows = 2;
        config.num_slots = 32;
        pools.push(Qwen3_5ParallelStatePool::new(&model, config).await?);
        models.push(model);
    }
    let initial: Vec<_> = pools.iter().map(|pool| pool.metrics()).collect();
    for (src_index, source) in models.iter().enumerate() {
        let mut original = source.new_context(16).await?;
        for end in [2, 5] {
            source.step_with_logits(&IDS[..end], &mut original).await?;
        }
        let snapshot = source.export_state(&mut original, NAMESPACE).await?;
        for (dst_index, target) in models.iter().enumerate() {
            let mut restored = target.import_state(&snapshot, NAMESPACE, 16).await?;
            assert_eq!(
                target.export_state(&mut restored, NAMESPACE).await?,
                snapshot,
                "canonical state changed across {:?} -> {:?}",
                layouts[src_index],
                layouts[dst_index]
            );
            let mut pooled = target
                .import_pooled_state(&snapshot, NAMESPACE, pools[dst_index].clone())
                .await?;
            assert_eq!(
                target.export_pooled_state(&mut pooled, NAMESPACE).await?,
                snapshot
            );
            let mut reference = target.new_context(16).await?;
            for end in [2, 5] {
                target.step_with_logits(&IDS[..end], &mut reference).await?;
            }
            for end in [6, 7] {
                let actual = target.step_with_logits(&IDS[..end], &mut restored).await?;
                let expected = target.step_with_logits(&IDS[..end], &mut reference).await?;
                let max_err = actual
                    .1
                    .iter()
                    .zip(&expected.1)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                let sq_err: f64 = actual
                    .1
                    .iter()
                    .zip(&expected.1)
                    .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                    .sum();
                let sq_ref: f64 = expected.1.iter().map(|x| (*x as f64).powi(2)).sum();
                let rel_rms = (sq_err / sq_ref.max(f64::MIN_POSITIVE)).sqrt();
                eprintln!("state handoff {} {:?}->{:?} end={end}: max_err={max_err}, relative_rms={rel_rms}", T::DTYPE, layouts[src_index],layouts[dst_index]);
                if T::DTYPE == f32::DTYPE {
                    assert!(max_err < 1e-4);
                    assert_eq!(actual.0, expected.0);
                } else {
                    assert!(rel_rms < 0.02);
                }
                let token = target
                    .next_tokens(
                        &mut [ModelInput {
                            token_ids: IDS[..end].into(),
                            kv: &mut pooled,
                        }],
                        policy.clone(),
                    )
                    .await
                    .remove(0)?;
                assert_eq!(token, actual.0);
                assert_eq!(
                    target.export_pooled_state(&mut pooled, NAMESPACE).await?,
                    target.export_state(&mut restored, NAMESPACE).await?
                );
            }
        }
    }
    for (pool, initial) in pools.iter().zip(initial) {
        assert_eq!(pool.metrics(), initial);
    }
    Ok(())
}
