use std::sync::Arc;
#[cfg(feature = "mooncake")]
use std::{
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    time::Duration,
};

use super::*;
use crate::scheduler::CacheNamespace;

const NS: CacheNamespace = CacheNamespace(42);
const SCHEMA: u32 = 1;

fn sample_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(131) ^ (i >> 5)) as u8).wrapping_add(seed))
        .collect()
}

fn single_block_manifest(id: u64, byte_len: usize) -> TransferManifest {
    TransferManifest {
        transfer: TransferId(id),
        namespace: NS,
        schema_version: SCHEMA,
        layout_tag: "qwen3_5:bf16:tp2".into(),
        blocks: vec![TransferBlock {
            source_region: 0,
            source_offset: 0,
            destination_region: 0,
            destination_offset: 0,
            byte_len,
        }],
    }
}

#[test]
fn manifest_and_descriptor_reject_overlaps_bounds_and_mismatches() {
    let valid = TransferManifest {
        transfer: TransferId(1),
        namespace: NS,
        schema_version: SCHEMA,
        layout_tag: "qwen3_5:bf16:tp2".into(),
        blocks: vec![
            TransferBlock {
                source_region: 0,
                source_offset: 0,
                destination_region: 0,
                destination_offset: 128,
                byte_len: 64,
            },
            TransferBlock {
                source_region: 0,
                source_offset: 64,
                destination_region: 0,
                destination_offset: 0,
                byte_len: 128,
            },
        ],
    };
    assert_eq!(valid.validate(Some(&[192]), Some(&[192])).unwrap(), 192);
    assert!(valid.validate(Some(&[191]), Some(&[192])).is_err());
    assert!(valid.validate(Some(&[192]), Some(&[191])).is_err());

    // Overlapping destination writes must be rejected.
    let mut overlap = valid.clone();
    overlap.blocks[0].destination_offset = 120;
    assert!(overlap.validate(Some(&[192]), Some(&[192])).is_err());

    // Empty block list or zero-length block must be rejected.
    let mut empty = valid.clone();
    empty.blocks.clear();
    assert!(empty.validate(Some(&[192]), Some(&[192])).is_err());
    let mut zero = valid;
    zero.blocks[0].byte_len = 0;
    assert!(zero.validate(Some(&[192]), Some(&[192])).is_err());
}

#[cfg(feature = "mooncake")]
#[test]
fn mooncake_rejects_unsupported_protocol_and_missing_library() {
    let err = MooncakeTransferBackend::new(MooncakeConfig {
        protocol: "rdma".into(),
        ..Default::default()
    })
    .err()
    .expect("rdma should be rejected in v1");
    assert!(matches!(err, TransferError::InvalidInput(_)));

    let err = MooncakeTransferBackend::new(MooncakeConfig {
        library_path: Some("/nonexistent/path/libtransfer_engine.so".into()),
        ..Default::default()
    })
    .err()
    .expect("missing library should fail cleanly");
    assert!(matches!(err, TransferError::Backend(_)));
}

#[tokio::test]
async fn qwen3_5_copy_plan_blocks_drive_transfer_runtime_without_backend_leakage() {
    use crate::runner::model::{
        Qwen3_5Config, Qwen3_5ParallelConfig, Qwen3_5StateComponent, Qwen3_5StateCopyPlan,
    };
    let config: Qwen3_5Config = serde_json::from_value(serde_json::json!({
        "model_type": "qwen3_5_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "rms_norm_eps": 1e-06,
            "max_position_embeddings": 262144,
            "eos_token_id": 248044,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            },
            "attention_bias": false,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "mlp_only_layers": [],
            "dtype": "bfloat16"
        }
    }))
    .unwrap();
    let plan = Qwen3_5StateCopyPlan::new::<cutile::core::bf16>(
        &config,
        Qwen3_5ParallelConfig {
            tp_size: 2,
            attention_tp_size: 2,
            ep_size: 2,
        },
        Qwen3_5ParallelConfig {
            tp_size: 1,
            attention_tp_size: 1,
            ep_size: 1,
        },
        3,
    )
    .unwrap();

    // Map rank-0's copy blocks for layer 0 (conv + recurrent) into TransferBlocks.
    let mut blocks = Vec::new();
    let mut src_lens = [0usize; 2];
    let mut dst_lens = [0usize; 2];
    for b in plan
        .blocks()
        .iter()
        .filter(|b| b.source_rank == 0 && b.layer == 0)
    {
        let comp = match b.component {
            Qwen3_5StateComponent::Convolution => 0,
            Qwen3_5StateComponent::Recurrent => 1,
            _ => continue,
        };
        src_lens[comp] = src_lens[comp].max(b.rows * b.source_stride);
        dst_lens[comp] = dst_lens[comp].max(b.rows * b.destination_stride);
        for row in 0..b.rows {
            blocks.push(TransferBlock {
                source_region: comp,
                source_offset: b.source_offset + row * b.source_stride,
                destination_region: comp,
                destination_offset: b.destination_offset + row * b.destination_stride,
                byte_len: b.byte_len,
            });
        }
    }
    let manifest = TransferManifest {
        transfer: TransferId(55),
        namespace: NS,
        schema_version: SCHEMA,
        layout_tag: "qwen3_5:bf16:tp2->tp1:layer0:r0".into(),
        blocks,
    };
    let expected_bytes = manifest.validate(Some(&src_lens), Some(&dst_lens)).unwrap();
    assert!(expected_bytes > 0);

    let hub = ControlledTransferHub::new();
    let mut src_rt =
        TransferRuntime::new(hub.endpoint(), TransferRuntimeConfig::default()).unwrap();
    let mut dst_rt =
        TransferRuntime::new(hub.endpoint(), TransferRuntimeConfig::default()).unwrap();

    let src_data0 = sample_bytes(src_lens[0], 5);
    let src_data1 = sample_bytes(src_lens[1], 11);
    let desc = dst_rt
        .prepare_import(
            manifest.clone(),
            LocalRegions::new(vec![
                TransferRegion::host(OwnedHostBuffer::new_zeroed(dst_lens[0]).unwrap(), None),
                TransferRegion::host(OwnedHostBuffer::new_zeroed(dst_lens[1]).unwrap(), None),
            ])
            .unwrap(),
        )
        .unwrap();
    src_rt
        .submit_export(
            manifest.clone(),
            LocalRegions::new(vec![
                TransferRegion::host(OwnedHostBuffer::from_slice(&src_data0).unwrap(), None),
                TransferRegion::host(OwnedHostBuffer::from_slice(&src_data1).unwrap(), None),
            ])
            .unwrap(),
            &desc,
        )
        .unwrap();
    assert_eq!(hub.complete_all(TransferId(55)).unwrap(), expected_bytes);
    assert!(dst_rt.next_event().await);
    assert!(src_rt.next_event().await);
    let ready = dst_rt.take_ready(TransferId(55)).unwrap();
    assert_eq!(ready.received_bytes(), expected_bytes);
    assert_eq!(
        src_rt.take_terminal(TransferId(55), TransferRole::Source),
        Some(Ok(()))
    );
}

#[tokio::test]
async fn controlled_transfer_separates_destination_ready_from_source_drain() {
    let hub = ControlledTransferHub::new();
    let mut src_rt = TransferRuntime::new(
        hub.endpoint(),
        TransferRuntimeConfig {
            max_active_transfers: 2,
            max_registered_bytes: 16 * 1024,
        },
    )
    .unwrap();
    let mut dst_rt = TransferRuntime::new(
        hub.endpoint(),
        TransferRuntimeConfig {
            max_active_transfers: 2,
            max_registered_bytes: 16 * 1024,
        },
    )
    .unwrap();

    // Multi-region, scattered multi-block manifest (models shard Q/K/V + KV chunks).
    let src0 = sample_bytes(2048, 7);
    let src1 = sample_bytes(1024, 33);
    let src_lease = Arc::new(());
    let dst_lease = Arc::new(());
    let src_weak = Arc::downgrade(&src_lease);
    let dst_weak = Arc::downgrade(&dst_lease);

    let manifest = TransferManifest {
        transfer: TransferId(101),
        namespace: NS,
        schema_version: SCHEMA,
        layout_tag: "qwen3_5:bf16:tp2->tp1".into(),
        blocks: vec![
            TransferBlock {
                source_region: 0,
                source_offset: 256,
                destination_region: 0,
                destination_offset: 512,
                byte_len: 768,
            },
            TransferBlock {
                source_region: 1,
                source_offset: 128,
                destination_region: 0,
                destination_offset: 0,
                byte_len: 512,
            },
            TransferBlock {
                source_region: 0,
                source_offset: 1024,
                destination_region: 1,
                destination_offset: 64,
                byte_len: 1024,
            },
        ],
    };

    let dst_regions = LocalRegions::new(vec![
        TransferRegion::host(
            OwnedHostBuffer::new_zeroed(1280).unwrap(),
            Some(dst_lease.clone()),
        ),
        TransferRegion::host(OwnedHostBuffer::new_zeroed(1088).unwrap(), None),
    ])
    .unwrap();
    drop(dst_lease);

    let desc = dst_rt
        .prepare_import(manifest.clone(), dst_regions)
        .unwrap();
    // Descriptor round-trips opaquely across a wire boundary.
    let wire_desc = ReceiveDescriptor::from_bytes(&desc.to_bytes().unwrap()).unwrap();
    assert_eq!(wire_desc, desc);

    let src_regions = LocalRegions::new(vec![
        TransferRegion::host(
            OwnedHostBuffer::from_slice(&src0).unwrap(),
            Some(src_lease.clone()),
        ),
        TransferRegion::host(OwnedHostBuffer::from_slice(&src1).unwrap(), None),
    ])
    .unwrap();
    drop(src_lease);

    src_rt
        .submit_export(manifest.clone(), src_regions, &wire_desc)
        .unwrap();
    assert!(hub.is_pending(TransferId(101)));
    assert_eq!(
        src_rt.phase(TransferId(101), TransferRole::Source),
        Some(TransferPhase::Copying)
    );
    assert_eq!(
        dst_rt.phase(TransferId(101), TransferRole::Destination),
        Some(TransferPhase::Copying)
    );
    assert!(dst_rt.take_ready(TransferId(101)).is_err());
    assert!(src_weak.upgrade().is_some());
    assert!(dst_weak.upgrade().is_some());

    // Complete destination first: destination becomes Ready, while source stays undrained!
    let copied = hub.complete_destination(TransferId(101)).unwrap();
    assert_eq!(copied, 768 + 512 + 1024);
    assert!(dst_rt.next_event().await);
    assert_eq!(
        dst_rt.phase(TransferId(101), TransferRole::Destination),
        Some(TransferPhase::Ready)
    );
    assert_eq!(src_rt.poll_events(), 0);
    assert_eq!(
        src_rt.phase(TransferId(101), TransferRole::Source),
        Some(TransferPhase::Copying)
    );
    assert!(
        src_weak.upgrade().is_some(),
        "source lease must remain held until explicit SourceDrained"
    );

    // Duplicate/stale DestinationReady event is ignored safely.
    dst_rt.on_backend_event(TransferEvent::DestinationReady {
        transfer: TransferId(101),
        received_bytes: copied,
    });

    let ready = dst_rt.take_ready(TransferId(101)).unwrap();
    assert_eq!(ready.received_bytes(), copied);
    let r0 = ready.regions().regions()[0].buffer().as_slice();
    let r1 = ready.regions().regions()[1].buffer().as_slice();
    assert_eq!(&r0[0..512], &src1[128..640]);
    assert_eq!(&r0[512..1280], &src0[256..1024]);
    assert!(r1[0..64].iter().all(|&b| b == 0));
    assert_eq!(&r1[64..1088], &src0[1024..2048]);
    assert!(dst_weak.upgrade().is_some());
    drop(ready);
    assert!(dst_weak.upgrade().is_none());
    assert_eq!(dst_rt.metrics(), TransferRuntimeMetrics::default());

    // Now explicitly drain source; only now are source leases & capacity released.
    hub.drain_source(TransferId(101)).unwrap();
    assert!(src_rt.next_event().await);
    assert_eq!(
        src_rt.phase(TransferId(101), TransferRole::Source),
        Some(TransferPhase::Released)
    );
    assert!(src_weak.upgrade().is_none());
    assert_eq!(
        src_rt.take_terminal(TransferId(101), TransferRole::Source),
        Some(Ok(()))
    );
    assert_eq!(src_rt.metrics(), TransferRuntimeMetrics::default());
}

#[tokio::test]
async fn controlled_transfer_enforces_bounds_quarantine_and_abort_drain() {
    let hub = ControlledTransferHub::new();
    let mut src_rt = TransferRuntime::new(
        hub.endpoint(),
        TransferRuntimeConfig {
            max_active_transfers: 1,
            max_registered_bytes: 4096,
        },
    )
    .unwrap();
    let mut dst_rt = TransferRuntime::new(
        hub.endpoint(),
        TransferRuntimeConfig {
            max_active_transfers: 2,
            max_registered_bytes: 8192,
        },
    )
    .unwrap();

    // Synchronous register failure leaks no capacity or destination lease.
    let lease = Arc::new(());
    let weak = Arc::downgrade(&lease);
    dst_rt
        .backend()
        .inject_next_register_error("injected register failure");
    let m1 = single_block_manifest(1, 2048);
    assert!(dst_rt
        .prepare_import(
            m1.clone(),
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(2048).unwrap(),
                Some(lease),
            )])
            .unwrap(),
        )
        .is_err());
    assert!(weak.upgrade().is_none());
    assert_eq!(dst_rt.metrics(), TransferRuntimeMetrics::default());

    // Register transfer 1 & 2 on destination, then test source capacity limit = 1.
    let desc1 = dst_rt
        .prepare_import(
            m1.clone(),
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(2048).unwrap(),
                None,
            )])
            .unwrap(),
        )
        .unwrap();
    let m2 = single_block_manifest(2, 2048);
    let desc2 = dst_rt
        .prepare_import(
            m2.clone(),
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(2048).unwrap(),
                None,
            )])
            .unwrap(),
        )
        .unwrap();

    // Synchronous submit failure must not leak capacity or source lease.
    let src_fail_lease = Arc::new(());
    let src_fail_weak = Arc::downgrade(&src_fail_lease);
    src_rt
        .backend()
        .inject_next_submit_error("injected submit error");
    assert!(src_rt
        .submit_export(
            m1.clone(),
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(2048).unwrap(),
                Some(src_fail_lease),
            )])
            .unwrap(),
            &desc1,
        )
        .is_err());
    assert!(src_fail_weak.upgrade().is_none());
    assert_eq!(src_rt.metrics(), TransferRuntimeMetrics::default());

    // Admit transfer 1; transfer 2 must be rejected due to max_active_transfers = 1.
    let src1_lease = Arc::new(());
    let src1_weak = Arc::downgrade(&src1_lease);
    src_rt
        .submit_export(
            m1.clone(),
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(2048).unwrap(),
                Some(src1_lease),
            )])
            .unwrap(),
            &desc1,
        )
        .unwrap();
    assert!(matches!(
        src_rt.submit_export(
            m2.clone(),
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(2048).unwrap(),
                None,
            )])
            .unwrap(),
            &desc2,
        ),
        Err(TransferError::CapacityExhausted(_))
    ));

    // Undrained failure keeps leases quarantined in Draining until explicit drain arrives!
    hub.fail(TransferId(1), TransferRole::Source, "link reset", false)
        .unwrap();
    assert!(src_rt.next_event().await);
    assert_eq!(
        src_rt.phase(TransferId(1), TransferRole::Source),
        Some(TransferPhase::Draining)
    );
    assert!(
        src1_weak.upgrade().is_some(),
        "undrained failure must quarantine source lease"
    );
    assert_eq!(src_rt.metrics().draining_entries, 1);
    assert_eq!(src_rt.metrics().registered_bytes, 2048);

    // Once backend proves source drained, lease & capacity recover.
    hub.drain_source(TransferId(1)).unwrap();
    assert!(src_rt.next_event().await);
    assert!(src1_weak.upgrade().is_none());
    assert!(src_rt
        .take_terminal(TransferId(1), TransferRole::Source)
        .unwrap()
        .is_err());
    assert_eq!(src_rt.metrics(), TransferRuntimeMetrics::default());

    // Abort destination 1 & 2: must stay in Draining until DestinationDrained arrives.
    let dst_ep = dst_rt.backend().endpoint_id();
    dst_rt.abort(TransferId(1), TransferRole::Destination);
    dst_rt.abort(TransferId(2), TransferRole::Destination);
    assert_eq!(dst_rt.metrics().draining_entries, 2);
    hub.drain_destination(dst_ep, TransferId(1));
    hub.drain_destination(dst_ep, TransferId(2));
    assert!(dst_rt.next_event().await);
    assert!(dst_rt.next_event().await);
    assert!(dst_rt
        .take_terminal(TransferId(1), TransferRole::Destination)
        .unwrap()
        .is_err());
    assert!(dst_rt
        .take_terminal(TransferId(2), TransferRole::Destination)
        .unwrap()
        .is_err());
    assert_eq!(dst_rt.metrics(), TransferRuntimeMetrics::default());
}

/// Real two-process Mooncake Transfer Engine TCP test (`P2PHANDSHAKE`).
///
/// The parent process runs the sender (`P`) and spawns a child process of this test
/// binary running the receiver (`D`). Control metadata (`ReceiveDescriptor` bytes)
/// travels over stdin/stdout pipes; bulk transfer payloads move strictly over
/// Mooncake Transfer Engine TCP between the two OS processes.
#[cfg(feature = "mooncake")]
#[tokio::test]
#[ignore = "requires built Mooncake libtransfer_engine.so in rust/engine/.deps/mooncake"]
async fn mooncake_two_process_tcp_real_buffer_transfer() {
    if std::env::var("MOONCAKE_TWO_PROC_ROLE").as_deref() == Ok("receiver") {
        run_mooncake_receiver_child().await;
        return;
    }

    let exe = std::env::current_exe().expect("current test binary path");
    let mut child = Command::new(exe)
        .arg("--exact")
        .arg("runner::transfer::tests::mooncake_two_process_tcp_real_buffer_transfer")
        .arg("--ignored")
        .arg("--nocapture")
        .env("MOONCAKE_TWO_PROC_ROLE", "receiver")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn Mooncake receiver child process");

    let mut child_in = child.stdin.take().unwrap();
    let mut child_out = BufReader::new(child.stdout.take().unwrap());

    // Read child's two opaque ReceiveDescriptors (prefixed with `DESC:` so test runner
    // banners on stdout are ignored cleanly).
    let read_tagged = |reader: &mut BufReader<std::process::ChildStdout>, prefix: &str| -> String {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read from child stdout");
            assert!(n > 0, "receiver child exited before emitting {prefix}");
            if let Some(rest) = line.trim().strip_prefix(prefix) {
                return rest.to_owned();
            }
        }
    };

    let desc1_json = read_tagged(&mut child_out, "DESC1:");
    let desc2_json = read_tagged(&mut child_out, "DESC2:");
    let desc1 = ReceiveDescriptor::from_bytes(desc1_json.as_bytes()).unwrap();
    let desc2 = ReceiveDescriptor::from_bytes(desc2_json.as_bytes()).unwrap();

    let mut src_rt = TransferRuntime::new(
        MooncakeTransferBackend::new(MooncakeConfig {
            local_hostname: "127.0.0.1:0".into(),
            transfer_timeout: Duration::from_secs(20),
            ..Default::default()
        })
        .expect("initialize sender Mooncake backend"),
        TransferRuntimeConfig {
            max_active_transfers: 2,
            max_registered_bytes: 16 * 1024 * 1024,
        },
    )
    .unwrap();

    // Transfer 1: multi-MB, multi-region scattered blocks across two OS processes.
    let src0 = sample_bytes(2 * 1024 * 1024, 19);
    let src1 = sample_bytes(512 * 1024, 71);
    let m1 = two_proc_manifest_1();
    let src_lease = Arc::new(());
    let src_weak = Arc::downgrade(&src_lease);
    src_rt
        .submit_export(
            m1.clone(),
            LocalRegions::new(vec![
                TransferRegion::host(OwnedHostBuffer::from_slice(&src0).unwrap(), Some(src_lease)),
                TransferRegion::host(OwnedHostBuffer::from_slice(&src1).unwrap(), None),
            ])
            .unwrap(),
            &desc1,
        )
        .expect("submit Mooncake transfer 1");

    // Transfer 2: second concurrent transfer to verify bounded multi-transfer handling.
    let src2 = sample_bytes(256 * 1024, 113);
    let m2 = two_proc_manifest_2();
    src_rt
        .submit_export(
            m2.clone(),
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::from_slice(&src2).unwrap(),
                None,
            )])
            .unwrap(),
            &desc2,
        )
        .expect("submit Mooncake transfer 2");

    // Invalid descriptor (wrong namespace / corrupted opaque) must fail synchronously.
    let mut bad_manifest = single_block_manifest(999, 4096);
    bad_manifest.namespace = CacheNamespace(999);
    assert!(src_rt
        .submit_export(
            bad_manifest,
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(4096).unwrap(),
                None,
            )])
            .unwrap(),
            &desc1,
        )
        .is_err());

    // Wait for both source transfers to drain cleanly.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    while src_rt.metrics().active_sources > 0 || src_rt.metrics().draining_entries > 0 {
        let ok = tokio::time::timeout_at(deadline, src_rt.next_event())
            .await
            .expect("timed out waiting for Mooncake source drain");
        assert!(ok, "Mooncake backend event stream closed prematurely");
    }
    assert!(src_weak.upgrade().is_none(), "source lease leaked");
    assert_eq!(
        src_rt.take_terminal(TransferId(1), TransferRole::Source),
        Some(Ok(()))
    );
    assert_eq!(
        src_rt.take_terminal(TransferId(2), TransferRole::Source),
        Some(Ok(()))
    );
    assert_eq!(src_rt.metrics(), TransferRuntimeMetrics::default());

    // Tell child to verify and exit, then check child's confirmation.
    writeln!(child_in, "VERIFY").unwrap();
    child_in.flush().unwrap();
    let status_line = read_tagged(&mut child_out, "VERIFIED:");
    assert_eq!(status_line, "OK");

    let exit = child.wait().expect("wait for receiver child");
    assert!(exit.success(), "receiver child failed: {exit}");

    // Error handling after peer teardown: submitting to a dead peer fails cleanly.
    let dead_m = single_block_manifest(3, 4096);
    let mut dead_desc_json: serde_json::Value = serde_json::from_str(&desc1_json).unwrap();
    dead_desc_json["transfer"] = serde_json::json!(3);
    dead_desc_json["layout_tag"] = serde_json::json!("qwen3_5:bf16:tp2");
    dead_desc_json["region_lengths"] = serde_json::json!([4096]);
    let dead_desc = ReceiveDescriptor::from_bytes(dead_desc_json.to_string().as_bytes()).unwrap();
    let dead_res = src_rt.submit_export(
        dead_m,
        LocalRegions::new(vec![TransferRegion::host(
            OwnedHostBuffer::new_zeroed(4096).unwrap(),
            None,
        )])
        .unwrap(),
        &dead_desc,
    );
    if dead_res.is_ok() {
        let ok = tokio::time::timeout(Duration::from_secs(10), src_rt.next_event())
            .await
            .expect("dead-peer transfer should fail promptly");
        assert!(ok);
        if let Some(res) = src_rt.take_terminal(TransferId(3), TransferRole::Source) {
            assert!(res.is_err());
            assert_eq!(src_rt.metrics(), TransferRuntimeMetrics::default());
        } else {
            assert_eq!(
                src_rt.phase(TransferId(3), TransferRole::Source),
                Some(TransferPhase::Draining)
            );
        }
    } else {
        assert_eq!(src_rt.metrics(), TransferRuntimeMetrics::default());
    }
    drop(src_rt);
}

#[cfg(feature = "mooncake")]
fn two_proc_manifest_1() -> TransferManifest {
    TransferManifest {
        transfer: TransferId(1),
        namespace: NS,
        schema_version: SCHEMA,
        layout_tag: "qwen3_5:bf16:two_proc_multi".into(),
        blocks: vec![
            TransferBlock {
                source_region: 0,
                source_offset: 0,
                destination_region: 0,
                destination_offset: 512 * 1024,
                byte_len: 1024 * 1024,
            },
            TransferBlock {
                source_region: 1,
                source_offset: 0,
                destination_region: 0,
                destination_offset: 0,
                byte_len: 512 * 1024,
            },
            TransferBlock {
                source_region: 0,
                source_offset: 1024 * 1024,
                destination_region: 1,
                destination_offset: 4096,
                byte_len: 1024 * 1024,
            },
        ],
    }
}

#[cfg(feature = "mooncake")]
fn two_proc_manifest_2() -> TransferManifest {
    TransferManifest {
        transfer: TransferId(2),
        namespace: NS,
        schema_version: SCHEMA,
        layout_tag: "qwen3_5:bf16:two_proc_single".into(),
        blocks: vec![TransferBlock {
            source_region: 0,
            source_offset: 0,
            destination_region: 0,
            destination_offset: 0,
            byte_len: 256 * 1024,
        }],
    }
}

#[cfg(feature = "mooncake")]
async fn run_mooncake_receiver_child() {
    let mut dst_rt = TransferRuntime::new(
        MooncakeTransferBackend::new(MooncakeConfig {
            local_hostname: "127.0.0.1:0".into(),
            transfer_timeout: Duration::from_secs(20),
            ..Default::default()
        })
        .expect("initialize receiver Mooncake backend"),
        TransferRuntimeConfig {
            max_active_transfers: 2,
            max_registered_bytes: 16 * 1024 * 1024,
        },
    )
    .unwrap();

    let m1 = two_proc_manifest_1();
    let dst_lease = Arc::new(());
    let dst_weak = Arc::downgrade(&dst_lease);
    let desc1 = dst_rt
        .prepare_import(
            m1,
            LocalRegions::new(vec![
                TransferRegion::host(
                    OwnedHostBuffer::new_zeroed(1536 * 1024).unwrap(),
                    Some(dst_lease),
                ),
                TransferRegion::host(
                    OwnedHostBuffer::new_zeroed(1024 * 1024 + 4096).unwrap(),
                    None,
                ),
            ])
            .unwrap(),
        )
        .unwrap();

    let m2 = two_proc_manifest_2();
    let desc2 = dst_rt
        .prepare_import(
            m2,
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(256 * 1024).unwrap(),
                None,
            )])
            .unwrap(),
        )
        .unwrap();

    println!(
        "DESC1:{}",
        String::from_utf8(desc1.to_bytes().unwrap()).unwrap()
    );
    println!(
        "DESC2:{}",
        String::from_utf8(desc2.to_bytes().unwrap()).unwrap()
    );
    std::io::stdout().flush().unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    while dst_rt.metrics().ready_destinations < 2 {
        let ok = tokio::time::timeout_at(deadline, dst_rt.next_event())
            .await
            .expect("receiver timed out waiting for DestinationReady");
        assert!(ok, "receiver event stream closed");
    }

    let r1 = dst_rt.take_ready(TransferId(1)).unwrap();
    let r2 = dst_rt.take_ready(TransferId(2)).unwrap();

    let expected0 = sample_bytes(2 * 1024 * 1024, 19);
    let expected1 = sample_bytes(512 * 1024, 71);
    let expected2 = sample_bytes(256 * 1024, 113);

    let got_r0 = r1.regions().regions()[0].buffer().as_slice();
    let got_r1 = r1.regions().regions()[1].buffer().as_slice();
    assert_eq!(&got_r0[0..512 * 1024], &expected1[..]);
    assert_eq!(&got_r0[512 * 1024..1536 * 1024], &expected0[0..1024 * 1024]);
    assert!(got_r1[0..4096].iter().all(|&b| b == 0));
    assert_eq!(
        &got_r1[4096..1024 * 1024 + 4096],
        &expected0[1024 * 1024..2 * 1024 * 1024]
    );
    assert_eq!(
        r2.regions().regions()[0].buffer().as_slice(),
        &expected2[..]
    );

    drop((r1, r2));
    assert!(dst_weak.upgrade().is_none(), "destination lease leaked");
    assert_eq!(dst_rt.metrics(), TransferRuntimeMetrics::default());

    // Exercise destination abort & explicit drain cleanup on real Mooncake backend.
    let abort_lease = Arc::new(());
    let abort_weak = Arc::downgrade(&abort_lease);
    let _abort_desc = dst_rt
        .prepare_import(
            single_block_manifest(99, 4096),
            LocalRegions::new(vec![TransferRegion::host(
                OwnedHostBuffer::new_zeroed(4096).unwrap(),
                Some(abort_lease),
            )])
            .unwrap(),
        )
        .unwrap();
    dst_rt.abort(TransferId(99), TransferRole::Destination);
    assert!(
        tokio::time::timeout(Duration::from_secs(5), dst_rt.next_event())
            .await
            .expect("abort should emit DestinationDrained")
    );
    assert!(
        abort_weak.upgrade().is_none(),
        "aborted destination lease leaked"
    );
    assert!(dst_rt
        .take_terminal(TransferId(99), TransferRole::Destination)
        .unwrap()
        .is_err());
    assert_eq!(dst_rt.metrics(), TransferRuntimeMetrics::default());

    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
    println!("VERIFIED:OK");
    std::io::stdout().flush().unwrap();
}
