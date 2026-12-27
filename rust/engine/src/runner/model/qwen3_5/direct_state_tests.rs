use super::*;

use crate::runner::model::{
    qwen3_5::Qwen3_5StateComponent, submission::tests::Gate, CausalModel, ModelInput,
};
use cutile::core::bf16;
use futures::{poll, FutureExt};
use std::{path::PathBuf, sync::atomic::Ordering};

const NS: CacheNamespace = CacheNamespace(42);
const IDS: [u32; 7] = [1, 7, 9, 3, 12, 8, 5];

#[test]
fn region_validate_rejects_invalid_bounds_and_alignment() {
    let region = Region {
        address: 4096,
        bytes: 1024,
        logical_bytes: 512,
        device: 0,
        _owner: Arc::new(()),
        slots: None,
        _lease: None,
    };
    let valid = Qwen3_5StateCopyBlock {
        layer: 0,
        component: Qwen3_5StateComponent::Key,
        source_rank: 0,
        destination_rank: 0,
        source_offset: 0,
        destination_offset: 0,
        byte_len: 64,
        rows: 4,
        source_stride: 128,
        destination_stride: 128,
    };
    assert!(region.validate(0, 128, &valid).is_ok());
    assert!(region.validate(64, 128, &valid).is_ok());

    let mut zero_rows = valid;
    zero_rows.rows = 0;
    assert!(region.validate(0, 128, &zero_rows).is_err());

    let mut zero_bytes = valid;
    zero_bytes.byte_len = 0;
    assert!(region.validate(0, 128, &zero_bytes).is_err());

    // Crosses row boundary (offset 96 + len 64 > stride 128).
    assert!(region.validate(96, 128, &valid).is_err());
    // Exceeds logical_bytes (4 rows * 128 = 512; offset 64 + 64 on row 3 ends at 512, row 4 exceeds).
    let mut oob = valid;
    oob.rows = 5;
    assert!(region.validate(0, 128, &oob).is_err());
    // Unaligned offset, stride, byte_len, or base address.
    assert!(region.validate(2, 128, &valid).is_err());
    assert!(region.validate(0, 126, &valid).is_err());
    let mut unaligned_len = valid;
    unaligned_len.byte_len = 62;
    assert!(region.validate(0, 128, &unaligned_len).is_err());
    let unaligned_region = Region {
        address: 4098,
        bytes: 1024,
        logical_bytes: 512,
        device: 0,
        _owner: Arc::new(()),
        slots: None,
        _lease: None,
    };
    assert!(unaligned_region.validate(0, 128, &valid).is_err());
}

async fn append<T: WeightElement + ElementType>(
    engine: &Qwen3_5ParallelEngine<T>,
    state: &mut KVContext<Qwen3_5ParallelStatePool<T>>,
    end: usize,
) -> Result<u32> {
    Ok(engine
        .next_tokens(
            &mut [ModelInput {
                token_ids: IDS[..end].into(),
                kv: state,
            }],
            engine.ranks[0].policy.clone(),
        )
        .await
        .remove(0)?)
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL (tiny or real checkpoint)"]
async fn direct_device_state_bf16_round_trip() -> Result<()> {
    round_trip::<bf16>().await
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL pointing to tiny fixture"]
async fn direct_device_state_fp32_round_trip() -> Result<()> {
    round_trip::<f32>().await
}

async fn round_trip<T: WeightElement + ElementType>() -> Result<()> {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let config: super::super::Qwen3_5Config =
        crate::runner::loader::WeightLoader::new(&path)?.config()?;
    let tiny = config.text_config.hidden_size <= 128;
    ensure!(
        tiny || T::DTYPE == bf16::DTYPE,
        "FP32 direct state test requires tiny fixture"
    );
    let layouts = if tiny {
        vec![(1, 1, 1), (2, 2, 2), (4, 2, 4)]
    } else {
        vec![(2, 2, 2)]
    };
    let mut engines = Vec::new();
    let mut pools = Vec::new();
    for &(tp_size, attention_tp_size, ep_size) in &layouts {
        let engine = Qwen3_5ParallelEngine::<T>::simulated(
            &path,
            0,
            Qwen3_5ParallelConfig {
                tp_size,
                attention_tp_size,
                ep_size,
            },
        )
        .await?;
        let mut cfg = engine.kv_pool_config(16)?;
        cfg.max_rows = 6;
        cfg.num_slots = 64;
        pools.push(Qwen3_5ParallelStatePool::new(&engine, cfg).await?);
        engines.push(engine);
    }
    let initial: Vec<_> = pools.iter().map(|pool| pool.metrics()).collect();
    for (si, source) in engines.iter().enumerate() {
        let mut state = source.new_context(16).await?;
        for end in [2, 5] {
            source.step_with_logits(&IDS[..end], &mut state).await?;
        }
        let oracle = source.export_state(&mut state, NS).await?;
        for (di, target) in engines.iter().enumerate() {
            // The oracle copies are test-only. The direct implementation imports
            // neither snapshot.rs nor a host tensor payload.
            let mut copied = target
                .copy_state_from(source, &mut state, NS, NS, 16)
                .await?;
            assert!(state.is_valid());
            assert_eq!(state.ready_len(), 5);
            assert_eq!(target.export_state(&mut copied, NS).await?, oracle);
            let mut control = target.import_state(&oracle, NS, 16).await?;
            for end in [6, 7] {
                let actual = target.step_with_logits(&IDS[..end], &mut copied).await?;
                let expected = target.step_with_logits(&IDS[..end], &mut control).await?;
                assert_eq!(actual.0, expected.0);
                assert!(actual
                    .1
                    .iter()
                    .zip(&expected.1)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert!(target
                .copy_state_from(source, &mut state, NS, CacheNamespace(43), 16)
                .await
                .is_err());
            assert!(target
                .copy_state_from(source, &mut state, NS, NS, 4)
                .await
                .is_err());
            assert!(
                state.is_valid(),
                "pre-submission rejection invalidated the source"
            );

            let mut a = KVContext::new(pools[si].clone())?;
            let mut peer = KVContext::new(pools[si].clone())?;
            append(source, &mut a, 2).await?;
            append(source, &mut peer, 1).await?;
            append(source, &mut a, 5).await?;
            let oracle = source.export_pooled_state(&mut a, NS).await?;
            let mut keeper = KVContext::new(pools[di].clone())?;
            let mut hole = KVContext::new(pools[di].clone())?;
            let mut keeper2 = KVContext::new(pools[di].clone())?;
            append(target, &mut keeper, 2).await?;
            append(target, &mut hole, 2).await?;
            append(target, &mut keeper2, 1).await?;
            let kept = target.export_pooled_state(&mut keeper, NS).await?;
            drop(hole);
            let mut copied = target
                .copy_pooled_state_from(source, &mut a, NS, NS, pools[di].clone())
                .await?;
            assert_eq!(copied.ready_len(), 5);
            assert!(!copied.is_pending());
            assert_eq!(target.export_pooled_state(&mut copied, NS).await?, oracle);
            assert_eq!(
                target.export_pooled_state(&mut keeper, NS).await?,
                kept,
                "copy overwrote a peer's KV slots"
            );
            let mut control = target
                .import_pooled_state(&oracle, NS, pools[di].clone())
                .await?;
            for end in [6, 7] {
                let outputs = target
                    .next_tokens(
                        &mut [
                            ModelInput {
                                token_ids: IDS[..end].into(),
                                kv: &mut copied,
                            },
                            ModelInput {
                                token_ids: IDS[..end].into(),
                                kv: &mut control,
                            },
                        ],
                        target.ranks[0].policy.clone(),
                    )
                    .await;
                assert_eq!(outputs[0].as_ref().unwrap(), outputs[1].as_ref().unwrap());
                assert_eq!(
                    target.export_pooled_state(&mut copied, NS).await?,
                    target.export_pooled_state(&mut control, NS).await?
                );
            }
            // Exercise pooled -> standalone (SRC_MAPPED=true, DST_MAPPED=false) too.
            {
                let ready = a.ready_len();
                let mut inputs = Vec::with_capacity(source.ranks.len());
                for (engine, rank) in source.ranks.iter().zip(&a.state().ranks) {
                    let raw = rank.state();
                    let context = raw.context.as_ref().unwrap();
                    validate_source(engine, context)?;
                    inputs.push(unsafe { bind(context, ready, Some((&rank.pool().kv, &raw.kv)))? });
                }
                let (mut targets, outputs) = prepare_standalone(target, ready, 16).await?;
                let copy = DeviceCopy::new(plan(source, target, NS, NS, ready)?, inputs, outputs)?;
                copy.run(&copy_policy(target)?).await?;
                for rank_state in &mut targets {
                    rank_state.history = IDS[..ready].to_vec();
                    rank_state.valid = true;
                }
                let mut standalone = Qwen3_5ParallelContext {
                    states: targets,
                    owner: target.collective.clone(),
                    valid: true,
                };
                assert_eq!(target.export_state(&mut standalone, NS).await?, oracle);
            }
            // Pre-submission rejections on pooled copy must keep source valid and leak nothing.
            drop((copied, control));
            {
                let before = pools[di].metrics();
                assert!(target
                    .copy_pooled_state_from(
                        source,
                        &mut a,
                        NS,
                        CacheNamespace(43),
                        pools[di].clone(),
                    )
                    .await
                    .is_err());
                let mut empty = KVContext::new(pools[si].clone())?;
                assert!(target
                    .copy_pooled_state_from(source, &mut empty, NS, NS, pools[di].clone())
                    .await
                    .is_err());
                drop(empty);
                assert_eq!(pools[di].metrics(), before);
                assert_eq!(source.export_pooled_state(&mut a, NS).await?, oracle);
            }
            eprintln!(
                "direct {} {:?}->{:?}: exact standalone/pooled state and continuation",
                T::DTYPE,
                layouts[si],
                layouts[di]
            );
        }
    }
    for (pool, initial) in pools.iter().zip(initial) {
        assert_eq!(pool.metrics(), initial);
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires QWEN35_TEST_MODEL pointing to tiny fixture; gated copies"]
async fn direct_device_copy_retains_slots_and_allows_other_prefill() -> Result<()> {
    let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let config: super::super::Qwen3_5Config =
        crate::runner::loader::WeightLoader::new(&path)?.config()?;
    ensure!(
        config.text_config.hidden_size <= 128,
        "gate test requires tiny fixture"
    );
    let engine = Qwen3_5ParallelEngine::<bf16>::simulated(
        &path,
        0,
        Qwen3_5ParallelConfig {
            tp_size: 2,
            attention_tp_size: 2,
            ep_size: 2,
        },
    )
    .await?;
    let mut a = engine.new_context(16).await?;
    let mut b = engine.new_context(16).await?;
    for end in [2, 5] {
        engine.step_with_logits(&IDS[..end], &mut a).await?;
    }
    // Warm the exact fresh-prefill shape before blocking a stream. B remains
    // fresh and has independent, already allocated context state.
    let mut warm = engine.new_context(16).await?;
    engine.step_with_logits(&IDS[..5], &mut warm).await?;
    let pool = Qwen3_5ParallelStatePool::new(&engine, engine.kv_pool_config(16)?).await?;
    let initial = pool.metrics();
    let source = a
        .states
        .iter()
        .map(|state| unsafe { bind(state, 5, None) })
        .collect::<Result<Regions>>()?;
    let (targets, destination) = prepare_pooled(&engine, &pool, 5).await?;
    let copy = DeviceCopy::new(plan(&engine, &engine, NS, NS, 5)?, source, destination)?;
    let policy = copy_policy(&engine)?;
    copy.run(&policy).await?; // initialize copy kernels/modules before a gate
    let weak = Arc::downgrade(&copy);
    let gate = Gate::arm(&policy.next_stream()?)?;
    let expired = gate.expired.clone();
    let submitted = copy.enqueue(&policy).await?;
    assert!(submitted.output.is_ok());
    let mut done = submitted.gpu_completion.boxed();
    assert!(poll!(&mut done).is_pending());
    drop(copy);
    drop(targets);
    assert!(
        weak.upgrade().is_some(),
        "GPU copy owners released before completion"
    );
    assert!(
        !pool.can_append(0, 1),
        "target row reused while copy is in flight"
    );
    // A's transfer is held, but B must finish a real forward on compute streams.
    engine.step_with_logits(&IDS[..5], &mut b).await?;
    assert_eq!(b.ready_len(), 5);
    assert!(
        !expired.load(Ordering::Acquire),
        "copy gate expired while B's prefill was submitted"
    );
    assert!(
        poll!(&mut done).is_pending(),
        "held transfer completed during B's prefill"
    );
    assert!(
        !expired.load(Ordering::Acquire),
        "copy gate expired during independent progress"
    );
    drop(gate);
    done.await?;
    assert!(!expired.load(Ordering::Acquire), "copy gate expired");
    assert!(weak.upgrade().is_none());
    assert!(pool.can_append(0, 1));
    assert_eq!(pool.metrics(), initial);

    // Pooled source retention, destination visibility, and cancelled-copy invalidation.
    let mut cfg = engine.kv_pool_config(16)?;
    cfg.max_rows = 1;
    cfg.num_slots = 8;
    let source_pool = Qwen3_5ParallelStatePool::new(&engine, cfg).await?;
    let target_pool = Qwen3_5ParallelStatePool::new(&engine, cfg).await?;
    let source_initial = source_pool.metrics();
    let target_initial = target_pool.metrics();
    let mut pooled_src = KVContext::new(source_pool.clone())?;
    append(&engine, &mut pooled_src, 5).await?;
    let oracle = engine.export_pooled_state(&mut pooled_src, NS).await?;
    // Warm pooled->pooled copy kernels on this policy before arming a gate.
    {
        let warm = engine
            .prepare_copy_pooled_state(&engine, &pooled_src, NS, NS, target_pool.clone())
            .await?;
        drop(
            engine
                .execute_pooled_copy(&mut pooled_src, warm, &policy)
                .await?,
        );
    }
    assert_eq!(target_pool.metrics(), target_initial);

    // 1. Pooled copy stays pending until GPU completion, and publishes exact state on release.
    let prepared = engine
        .prepare_copy_pooled_state(&engine, &pooled_src, NS, NS, target_pool.clone())
        .await?;
    let gate = Gate::arm(&policy.next_stream()?)?;
    let expired = gate.expired.clone();
    let mut pending_copy = engine
        .execute_pooled_copy(&mut pooled_src, prepared, &policy)
        .boxed();
    assert!(
        poll!(&mut pending_copy).is_pending(),
        "pooled copy published destination before GPU completion"
    );
    assert!(!expired.load(Ordering::Acquire));
    drop(gate);
    let mut published = pending_copy.await?;
    assert!(!expired.load(Ordering::Acquire), "visibility gate expired");
    assert_eq!(
        engine.export_pooled_state(&mut published, NS).await?,
        oracle
    );
    drop(published);
    assert_eq!(target_pool.metrics(), target_initial);

    // 2. Dropping a pooled source while its copy is in flight retains source slots until GPU finishes.
    let source_regions = engine
        .ranks
        .iter()
        .zip(&pooled_src.state().ranks)
        .map(|(_, rank)| {
            let raw = rank.state();
            unsafe {
                bind(
                    raw.context.as_ref().unwrap(),
                    5,
                    Some((&rank.pool().kv, &raw.kv)),
                )
            }
        })
        .collect::<Result<Regions>>()?;
    let (dst_states, dst_regions) = prepare_pooled(&engine, &target_pool, 5).await?;
    let copy = DeviceCopy::new(
        plan(&engine, &engine, NS, NS, 5)?,
        source_regions,
        dst_regions,
    )?;
    let gate = Gate::arm(&policy.next_stream()?)?;
    let expired = gate.expired.clone();
    let submitted = copy.enqueue(&policy).await?;
    assert!(submitted.output.is_ok());
    let mut done = submitted.gpu_completion.boxed();
    assert!(poll!(&mut done).is_pending());
    drop(copy);
    drop(pooled_src);
    drop(dst_states);
    assert!(
        !source_pool.can_append(0, 1),
        "source pooled row released while GPU copy was still in flight"
    );
    assert!(
        !target_pool.can_append(0, 1),
        "destination pooled row released while GPU copy was still in flight"
    );
    assert!(!expired.load(Ordering::Acquire));
    drop(gate);
    done.await?;
    assert!(
        !expired.load(Ordering::Acquire),
        "source retention gate expired"
    );
    assert_eq!(source_pool.metrics(), source_initial);
    assert_eq!(target_pool.metrics(), target_initial);

    // 3. Cancelled standalone copy invalidates the source context.
    let mut cancel_src = engine.new_context(16).await?;
    engine.step_with_logits(&IDS[..5], &mut cancel_src).await?;
    // Warm standalone->standalone copy kernel on this policy before arming a gate.
    {
        let warm = engine
            .prepare_copy_state(&engine, &cancel_src, NS, NS, 16)
            .await?;
        drop(
            engine
                .execute_standalone_copy(&mut cancel_src, warm, &policy)
                .await?,
        );
    }
    let prepared = engine
        .prepare_copy_state(&engine, &cancel_src, NS, NS, 16)
        .await?;
    let gate = Gate::arm(&policy.next_stream()?)?;
    let expired = gate.expired.clone();
    let mut cancelled = engine
        .execute_standalone_copy(&mut cancel_src, prepared, &policy)
        .boxed();
    assert!(poll!(&mut cancelled).is_pending());
    drop(gate);
    drop(cancelled);
    assert!(
        !expired.load(Ordering::Acquire),
        "cancellation gate expired"
    );
    assert!(
        !cancel_src.is_valid(),
        "cancelled copy restored source validity"
    );
    assert!(engine
        .copy_state_from(&engine, &mut cancel_src, NS, NS, 16)
        .await
        .is_err());

    // 4. Partial-rank pool capacity exhaustion rolls back cleanly without leaking slots.
    let mut cap_cfg = engine.kv_pool_config(16)?;
    cap_cfg.max_rows = 2;
    cap_cfg.num_slots = 16;
    let partial_pool = Qwen3_5ParallelStatePool::new(&engine, cap_cfg).await?;
    let partial_initial = partial_pool.metrics();
    let mut src_ok = KVContext::new(source_pool.clone())?;
    append(&engine, &mut src_ok, 5).await?;
    {
        let holder = KVContext::new(partial_pool.clone())?;
        let mut partial = KVContext::new(partial_pool.clone())?;
        drop(partial.state_mut().ranks.remove(0));
        let before = partial_pool.metrics();
        assert!(engine
            .copy_pooled_state_from(&engine, &mut src_ok, NS, NS, partial_pool.clone())
            .await
            .is_err());
        assert_eq!(
            partial_pool.metrics(),
            before,
            "partial rank pooled copy leaked resources"
        );
        drop((holder, partial));
    }
    assert_eq!(partial_pool.metrics(), partial_initial);
    drop(src_ok);
    assert_eq!(source_pool.metrics(), source_initial);
    Ok(())
}
