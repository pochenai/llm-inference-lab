//! Typed text-only Qwen3.5 MoE decoder with explicit per-session hybrid state.
//!
//! Qwen3.5-35B-A3B (T = number of uncached input tokens):
//! ```text
//! Token IDs [T]
//!     |
//! Embedding [248320, 2048] -> hidden [T, 2048]
//!     |
//! +---------------- Decoder block x 40 ----------------+
//! | hidden --------------------------------------+    |
//! |   |                                          |    |
//! | Zero-centered RMSNorm                        |    |
//! |   |                                          |    |
//! | Mixer: [DeltaNet, DeltaNet, DeltaNet, GQA] x 10     |
//! |   |                                          |    |
//! | O projection -> hidden [T, 2048]              |    |
//! |   |                                          |    |
//! | Add <----------------------------------------+    |
//! |   |                                               |
//! |   +------------------------------------------+    |
//! | Zero-centered RMSNorm                        |    |
//! |   |                                          |    |
//! | MoE: top 8 of 256 routed SwiGLU experts       |    |
//! |      + sigmoid-gated shared SwiGLU expert     |    |
//! |      Each expert: 2048 -> 512 -> 2048         |    |
//! |   |                                          |    |
//! | Add <----------------------------------------+    |
//! +--------------|------------------------------------+
//!                |
//! Last-token hidden -> final zero-centered RMSNorm
//!                |
//! Untied LM head [248320, 2048] -> FP32 logits [248320]
//!                |
//! Greedy argmax -> next token ID
//!
//! DeltaNet mixer (30 layers):
//!   Q/K/V -> causal Conv1d(4) + SiLU -> Q/K L2 norm
//!        -> gated delta recurrence -> RMSNorm * SiLU(z)
//!   Q/K: 16 x 128; V: 32 x 128 (repeat each Q/K head twice)
//!   Session state: 3 raw convolution inputs + FP32 [32, 128, 128]
//!
//! GQA mixer (10 layers):
//!   Q/K/V -> per-head zero-centered Q/K RMSNorm + partial RoPE
//!        -> causal GQA -> sigmoid output gate
//!   Q: 16 x 256; K/V: 2 x 256; 64 rotary channels/head
//!   Session state: rotated BF16 K + BF16 V
//! ```

use std::{collections::HashMap, ffi::CString, path::Path, sync::Arc};

use crate::profiling::ScopedRange;

use anyhow::{ensure, Result};
use cuda_async::{
    device_buffer::DevicePointer,
    device_operation::*,
    scheduling_policies::SchedulingPolicy,
};
use cutile::{
    api,
    core::{bf16, ElementType},
    cuda_core::{memcpy_dtod_async, DeviceCopy},
    tensor::{PartitionMut, Tensor},
    tile_kernel::TileKernel,
    DType,
};
use tokenizers::Tokenizer;

use super::{
    collective::Collective,
    config::{Qwen3_5Config, Qwen3_5LayerType},
    constants::*,
    fp8::{self, FP8_BLOCK_SIZE, FP8_VECTOR_COLUMNS},
    graph::{
        ComputeOutput, CudaGraphMetrics, DecodeGraph, DecodeGraphs, Execution, GraphCacheStorage,
        GraphData, PackedGraph, PackedGraphData, PackedGraphKey, PackedGraphs, SharedMoeGraph,
        SharedMoeLayerGraph,
    },
    kernels,
    mtp::{MtpState, MtpWeights},
    parallel::{Partition, Replicas},
    speculative::GdnVerifySnapshots,
    state::{retained_pointer, AttentionView, Qwen3_5Context, Qwen3_5ExecutionView},
    weights::{Fp8BlockWeight, FrozenWeight, LinearWeight},
    workspace::{Scratch, ScratchTensor, WorkspaceMetrics, WorkspacePool},
    Qwen3_5StatePool,
};
use crate::runner::{
    kv_pool::NaiveKVPoolConfig,
    loader::{EosTokenId, WeightElement, WeightLoader},
    model::{
        qwen2::kernels as shared, readback::Readback, CausalModel, ModelError, ModelInput,
        NextToken,
    },
};

pub(super) type Weight<T> = FrozenWeight<T>;
pub(super) type Norm = Weight<f32>;

pub(super) struct Delta<T: DType> {
    pub qkv: LinearWeight<T>,
    pub z: LinearWeight<T>,
    pub ab: LinearWeight<T>,
    pub out: LinearWeight<T>,
    pub conv: Weight<T>,
    pub a_log: Norm,
    pub dt: Norm,
    pub norm: Norm,
}
pub(super) struct Attention<T: DType> {
    pub q: LinearWeight<T>,
    pub k: LinearWeight<T>,
    pub v: LinearWeight<T>,
    pub out: LinearWeight<T>,
    pub q_norm: Norm,
    pub k_norm: Norm,
}
pub(super) enum Mixer<T: DType> {
    Delta(Delta<T>),
    Attention(Attention<T>),
}
pub(super) struct Layer<T: DType> {
    pub input_norm: Norm,
    pub post_norm: Norm,
    pub mixer: Mixer<T>,
    pub router: LinearWeight<T>,
    pub gate_up: LinearWeight<T>,
    pub down: LinearWeight<T>,
    pub shared_gate: LinearWeight<T>,
    pub shared_up: LinearWeight<T>,
    pub shared_down: LinearWeight<T>,
    pub shared_router: LinearWeight<T>,
}
struct SharedMoeBuffers<T: DType> {
    input: Tensor<T>,
    activation: Tensor<T>,
    output: Tensor<T>,
    gate: Tensor<T>,
    bias: Tensor<T>,
}
/// Head extraction mode for `compute_with_head`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum HeadMode {
    /// Standard decode/prefill: compute logits/argmax for the last row only.
    LastOnly,
    /// MTP prefill seed: return all rows' post-norm hidden states plus last-row logits/argmax.
    LastLogitsAllHidden,
    /// Speculative verify: compute post-norm hidden states, logits, and argmax for every row.
    AllLogitsAllHidden,
}

/// Typed text backbone; T selects floating-point weight/activation/state storage.
/// Norm metadata, reductions, recurrence and diagnostic logits remain FP32.
pub struct Qwen3_5Engine<T: DType = bf16> {
    config: Qwen3_5Config,
    pub(super) local_config: Qwen3_5Config,
    pub(super) partition: Partition,
    collective: Option<Arc<Collective>>,
    expert_collective: Option<Arc<Collective>>,
    tokenizer: Tokenizer,
    pub(super) embedding: Weight<T>,
    layers: Vec<Layer<T>>,
    layer_ranges: Vec<CString>,
    norm: Norm,
    lm_head: LinearWeight<T>,
    frequencies: Norm,
    eos: Vec<u32>,
    pub(super) mtp: Option<MtpWeights<T>>,
    pub(super) policy: Arc<dyn SchedulingPolicy>,
    pub(super) owner: Arc<()>,
    weight_bytes: usize,
    pub(super) workspaces: Arc<WorkspacePool<T>>,
    pub(super) mtp_workspaces: Arc<WorkspacePool<T>>,
    pub(super) graphs: Option<DecodeGraphs<T>>,
    pub(super) packed_graphs: Option<PackedGraphs<T>>,
    pub(super) uploads: Arc<crate::runner::upload::UploadPool<u32>>,
    pub(super) i32_uploads: Arc<crate::runner::upload::UploadPool<i32>>,
    pub(super) u64_uploads: Arc<crate::runner::upload::UploadPool<u64>>,
    pub(super) readbacks: crate::runner::model::readback::ReadbackCache<f32>,
    pub(super) token_readbacks: crate::runner::model::readback::ReadbackCache<i32>,
    pub(super) state_readbacks: crate::runner::model::readback::ReadbackCache<u8>,
}

impl<T: WeightElement + ElementType> Qwen3_5Engine<T> {
    pub async fn load(path: &Path, policy: &Arc<dyn SchedulingPolicy>) -> Result<Self> {
        Self::load_partition_inner(
            path,
            policy,
            Partition {
                size: 1,
                attention_size: 1,
                rank: 0,
                ep_size: 1,
            },
            None,
            None,
            &mut Replicas::default(),
            false,
        )
        .await
    }

    /// Load the single-GPU backbone together with the built-in 1-layer MTP head
    /// (`mtp.*`) for W14 speculative decoding. Supports both BF16 and FP8 checkpoints.
    pub async fn load_with_mtp(path: &Path, policy: &Arc<dyn SchedulingPolicy>) -> Result<Self> {
        Self::load_partition_inner(
            path,
            policy,
            Partition {
                size: 1,
                attention_size: 1,
                rank: 0,
                ep_size: 1,
            },
            None,
            None,
            &mut Replicas::default(),
            true,
        )
        .await
    }

    #[cfg(test)]
    pub(super) fn test_collectives(&mut self, collective: Arc<Collective>) {
        assert!(self.graphs.is_none());
        self.collective = Some(collective.clone());
        self.expert_collective = Some(collective);
    }

    pub(super) async fn load_partition(
        path: &Path,
        policy: &Arc<dyn SchedulingPolicy>,
        partition: Partition,
        collective: Option<Arc<Collective>>,
        expert_collective: Option<Arc<Collective>>,
        replicas: &mut Replicas<T>,
    ) -> Result<Self> {
        Self::load_partition_inner(
            path,
            policy,
            partition,
            collective,
            expert_collective,
            replicas,
            false,
        )
        .await
    }

    async fn load_partition_inner(
        path: &Path,
        policy: &Arc<dyn SchedulingPolicy>,
        partition: Partition,
        collective: Option<Arc<Collective>>,
        expert_collective: Option<Arc<Collective>>,
        replicas: &mut Replicas<T>,
        load_mtp: bool,
    ) -> Result<Self> {
        let loader = WeightLoader::new(path)?;
        let config: Qwen3_5Config = loader.config()?;
        config.validate()?;
        let local_config = partition.local_config(&config)?;
        let c = &local_config.text_config;
        let tokenizer = loader.tokenizer()?;
        let mut weight_bytes = 0;
        async fn weight<W: WeightElement>(
            loader: &WeightLoader,
            name: &str,
            shape: &[usize],
            policy: &Arc<dyn SchedulingPolicy>,
            bytes: &mut usize,
            partition: Partition,
            config: &super::Qwen3_5TextConfig,
            cache: &mut HashMap<String, Weight<W>>,
        ) -> Result<Weight<W>> {
            let key = partition.weight_key(name);
            if let Some(weight) = cache.get(&key) {
                return Ok(weight.clone());
            }
            let host = partition.host(name, loader.load_host::<W>(name)?, config)?;
            ensure!(
                host.shape == shape,
                "{name}: expected {shape:?}, got {:?}",
                host.shape
            );
            *bytes += host.data.len() * size_of::<W>();
            let weight = Weight::from_host(host.data, shape, policy).await?;
            cache.insert(key, weight.clone());
            Ok(weight)
        }
        async fn linear_weight<W: WeightElement>(
            loader: &WeightLoader,
            name: &str,
            shape: [usize; 2],
            policy: &Arc<dyn SchedulingPolicy>,
            bytes: &mut usize,
            partition: Partition,
            config: &Qwen3_5Config,
            replicas: &mut Replicas<W>,
        ) -> Result<LinearWeight<W>> {
            let expect_fp8 = config
                .quantization_config
                .as_ref()
                .is_some_and(|q| !q.is_excluded(name));
            let scale_name = format!("{name}_scale_inv");
            let key = partition.weight_key(name);
            if expect_fp8 {
                if let Some(cached) = replicas.fp8_weights.get(&key) {
                    return Ok(LinearWeight::Fp8Block(cached.clone()));
                }
                ensure!(
                    loader.contains(&scale_name),
                    "{name}: quantized FP8 weight is missing {scale_name:?}"
                );
                let host_w =
                    partition.host(name, loader.load_host_fp8(name)?, &config.text_config)?;
                ensure!(
                    host_w.shape == shape,
                    "{name}: expected {shape:?}, got {:?}",
                    host_w.shape
                );
                let host_s = partition.host_fp8_scale(
                    name,
                    loader.load_host::<f32>(&scale_name)?,
                    &config.text_config,
                    FP8_BLOCK_SIZE,
                    FP8_BLOCK_SIZE,
                )?;
                let expected_scale = [
                    shape[0].div_ceil(FP8_BLOCK_SIZE),
                    shape[1].div_ceil(FP8_BLOCK_SIZE),
                ];
                ensure!(
                    host_s.shape == expected_scale,
                    "{scale_name}: expected {expected_scale:?}, got {:?}",
                    host_s.shape
                );
                *bytes +=
                    host_w.data.len() * size_of::<u8>() + host_s.data.len() * size_of::<f32>();
                let fp8 = Fp8BlockWeight {
                    weight: FrozenWeight::from_host(host_w.data, &shape, policy).await?,
                    scale_inv: FrozenWeight::from_host(host_s.data, &expected_scale, policy)
                        .await?,
                };
                replicas.fp8_weights.insert(key, fp8.clone());
                Ok(LinearWeight::Fp8Block(fp8))
            } else {
                ensure!(
                    !loader.contains(&scale_name),
                    "{name}: unquantized/excluded tensor unexpectedly has {scale_name:?}"
                );
                let dense = weight(
                    loader,
                    name,
                    &shape,
                    policy,
                    bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.weights,
                )
                .await?;
                Ok(LinearWeight::Dense(dense))
            }
        }
        async fn load_experts<W: WeightElement>(
            loader: &WeightLoader,
            prefix: &str,
            local_experts: usize,
            i: usize,
            h: usize,
            policy: &Arc<dyn SchedulingPolicy>,
            bytes: &mut usize,
            partition: Partition,
            config: &Qwen3_5Config,
            replicas: &mut Replicas<W>,
        ) -> Result<(LinearWeight<W>, LinearWeight<W>)> {
            let fused_gu = format!("{prefix}.mlp.experts.gate_up_proj");
            let fused_dn = format!("{prefix}.mlp.experts.down_proj");
            let gu_key = partition.weight_key(&fused_gu);
            let dn_key = partition.weight_key(&fused_dn);
            let gu_shape = [local_experts * 2 * i, h];
            let dn_shape = [local_experts * h, i];

            if loader.contains(&fused_gu) {
                let (gu_dtype, _) = loader.tensor_metadata(&fused_gu)?;
                if gu_dtype == safetensors::Dtype::F8_E4M3 {
                    ensure!(
                        config.is_fp8(),
                        "{fused_gu}: F8_E4M3 expert weight without quantization_config"
                    );
                    if let (Some(gu_c), Some(dn_c)) = (
                        replicas.fp8_weights.get(&gu_key),
                        replicas.fp8_weights.get(&dn_key),
                    ) {
                        return Ok((
                            LinearWeight::Fp8Block(gu_c.clone()),
                            LinearWeight::Fp8Block(dn_c.clone()),
                        ));
                    }
                    let gu_scale_name = format!("{fused_gu}_scale_inv");
                    let dn_scale_name = format!("{fused_dn}_scale_inv");
                    let gu_w = partition.host(
                        &fused_gu,
                        loader.load_host_fp8(&fused_gu)?,
                        &config.text_config,
                    )?;
                    let dn_w = partition.host(
                        &fused_dn,
                        loader.load_host_fp8(&fused_dn)?,
                        &config.text_config,
                    )?;
                    ensure!(
                        gu_w.shape == [local_experts, 2 * i, h]
                            && dn_w.shape == [local_experts, h, i],
                        "{fused_gu}/{fused_dn}: unexpected FP8 fused expert shapes {:?}, {:?}",
                        gu_w.shape,
                        dn_w.shape
                    );
                    let gu_s = partition.host_fp8_scale(
                        &fused_gu,
                        loader.load_host::<f32>(&gu_scale_name)?,
                        &config.text_config,
                        FP8_BLOCK_SIZE,
                        FP8_BLOCK_SIZE,
                    )?;
                    let dn_s = partition.host_fp8_scale(
                        &fused_dn,
                        loader.load_host::<f32>(&dn_scale_name)?,
                        &config.text_config,
                        FP8_BLOCK_SIZE,
                        FP8_BLOCK_SIZE,
                    )?;
                    let gu_s_shape = [
                        local_experts * (2 * i).div_ceil(FP8_BLOCK_SIZE),
                        h.div_ceil(FP8_BLOCK_SIZE),
                    ];
                    let dn_s_shape = [
                        local_experts * h.div_ceil(FP8_BLOCK_SIZE),
                        i.div_ceil(FP8_BLOCK_SIZE),
                    ];
                    ensure!(
                        gu_s.shape
                            == [
                                local_experts,
                                (2 * i).div_ceil(FP8_BLOCK_SIZE),
                                h.div_ceil(FP8_BLOCK_SIZE)
                            ]
                            && dn_s.shape
                                == [
                                    local_experts,
                                    h.div_ceil(FP8_BLOCK_SIZE),
                                    i.div_ceil(FP8_BLOCK_SIZE)
                                ],
                        "unexpected fused FP8 expert scale shapes: {:?}, {:?}",
                        gu_s.shape,
                        dn_s.shape
                    );
                    *bytes += gu_w.data.len()
                        + dn_w.data.len()
                        + (gu_s.data.len() + dn_s.data.len()) * size_of::<f32>();
                    let gu_fp8 = Fp8BlockWeight {
                        weight: FrozenWeight::from_host(gu_w.data, &gu_shape, policy).await?,
                        scale_inv: FrozenWeight::from_host(gu_s.data, &gu_s_shape, policy).await?,
                    };
                    let dn_fp8 = Fp8BlockWeight {
                        weight: FrozenWeight::from_host(dn_w.data, &dn_shape, policy).await?,
                        scale_inv: FrozenWeight::from_host(dn_s.data, &dn_s_shape, policy).await?,
                    };
                    replicas.fp8_weights.insert(gu_key, gu_fp8.clone());
                    replicas.fp8_weights.insert(dn_key, dn_fp8.clone());
                    return Ok((
                        LinearWeight::Fp8Block(gu_fp8),
                        LinearWeight::Fp8Block(dn_fp8),
                    ));
                }
                let gu = weight(
                    loader,
                    &fused_gu,
                    &[local_experts, 2 * i, h],
                    policy,
                    bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.weights,
                )
                .await?
                .reshape(&gu_shape)?;
                let dn = weight(
                    loader,
                    &fused_dn,
                    &[local_experts, h, i],
                    policy,
                    bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.weights,
                )
                .await?
                .reshape(&dn_shape)?;
                return Ok((LinearWeight::Dense(gu), LinearWeight::Dense(dn)));
            }

            // Per-expert 2D checkpoint layout (official Qwen3.5-35B-A3B-FP8).
            let probe = format!("{prefix}.mlp.experts.0.gate_proj.weight");
            ensure!(
                loader.contains(&probe),
                "missing both fused {fused_gu:?} and per-expert {probe:?}"
            );
            let expect_fp8 = config
                .quantization_config
                .as_ref()
                .is_some_and(|q| !q.is_excluded(&probe));
            let first_expert = partition.expert_rank() * local_experts;
            if expect_fp8 {
                if let (Some(gu_c), Some(dn_c)) = (
                    replicas.fp8_weights.get(&gu_key),
                    replicas.fp8_weights.get(&dn_key),
                ) {
                    return Ok((
                        LinearWeight::Fp8Block(gu_c.clone()),
                        LinearWeight::Fp8Block(dn_c.clone()),
                    ));
                }
                ensure!(
                    i % FP8_BLOCK_SIZE == 0 && h % FP8_BLOCK_SIZE == 0,
                    "per-expert FP8 stacking requires moe_intermediate_size ({i}) and hidden_size ({h}) divisible by {FP8_BLOCK_SIZE}"
                );
                let ib = i / FP8_BLOCK_SIZE;
                let hb = h / FP8_BLOCK_SIZE;
                let mut gu_w = Vec::with_capacity(local_experts * 2 * i * h);
                let mut gu_s = Vec::with_capacity(local_experts * 2 * ib * hb);
                let mut dn_w = Vec::with_capacity(local_experts * h * i);
                let mut dn_s = Vec::with_capacity(local_experts * hb * ib);
                for e in first_expert..first_expert + local_experts {
                    let g_name = format!("{prefix}.mlp.experts.{e}.gate_proj.weight");
                    let u_name = format!("{prefix}.mlp.experts.{e}.up_proj.weight");
                    let d_name = format!("{prefix}.mlp.experts.{e}.down_proj.weight");
                    let gw = loader.load_host_fp8(&g_name)?;
                    let gs = loader.load_host::<f32>(&format!("{g_name}_scale_inv"))?;
                    let uw = loader.load_host_fp8(&u_name)?;
                    let us = loader.load_host::<f32>(&format!("{u_name}_scale_inv"))?;
                    let dw = loader.load_host_fp8(&d_name)?;
                    let ds = loader.load_host::<f32>(&format!("{d_name}_scale_inv"))?;
                    ensure!(
                        gw.shape == [i, h] && uw.shape == [i, h] && dw.shape == [h, i],
                        "unexpected per-expert FP8 weight shapes at expert {e}"
                    );
                    ensure!(
                        gs.shape == [ib, hb] && us.shape == [ib, hb] && ds.shape == [hb, ib],
                        "unexpected per-expert FP8 scale shapes at expert {e}"
                    );
                    gu_w.extend_from_slice(&gw.data);
                    gu_w.extend_from_slice(&uw.data);
                    gu_s.extend_from_slice(&gs.data);
                    gu_s.extend_from_slice(&us.data);
                    dn_w.extend_from_slice(&dw.data);
                    dn_s.extend_from_slice(&ds.data);
                }
                let gu_s_shape = [local_experts * 2 * ib, hb];
                let dn_s_shape = [local_experts * hb, ib];
                *bytes += gu_w.len() + dn_w.len() + (gu_s.len() + dn_s.len()) * size_of::<f32>();
                let gu_fp8 = Fp8BlockWeight {
                    weight: FrozenWeight::from_host(gu_w, &gu_shape, policy).await?,
                    scale_inv: FrozenWeight::from_host(gu_s, &gu_s_shape, policy).await?,
                };
                let dn_fp8 = Fp8BlockWeight {
                    weight: FrozenWeight::from_host(dn_w, &dn_shape, policy).await?,
                    scale_inv: FrozenWeight::from_host(dn_s, &dn_s_shape, policy).await?,
                };
                replicas.fp8_weights.insert(gu_key, gu_fp8.clone());
                replicas.fp8_weights.insert(dn_key, dn_fp8.clone());
                Ok((
                    LinearWeight::Fp8Block(gu_fp8),
                    LinearWeight::Fp8Block(dn_fp8),
                ))
            } else {
                if let (Some(gu_c), Some(dn_c)) =
                    (replicas.weights.get(&gu_key), replicas.weights.get(&dn_key))
                {
                    return Ok((
                        LinearWeight::Dense(gu_c.clone().reshape(&gu_shape)?),
                        LinearWeight::Dense(dn_c.clone().reshape(&dn_shape)?),
                    ));
                }
                let mut gu_w = Vec::with_capacity(local_experts * 2 * i * h);
                let mut dn_w = Vec::with_capacity(local_experts * h * i);
                for e in first_expert..first_expert + local_experts {
                    let gw = loader
                        .load_host::<W>(&format!("{prefix}.mlp.experts.{e}.gate_proj.weight"))?;
                    let uw = loader
                        .load_host::<W>(&format!("{prefix}.mlp.experts.{e}.up_proj.weight"))?;
                    let dw = loader
                        .load_host::<W>(&format!("{prefix}.mlp.experts.{e}.down_proj.weight"))?;
                    ensure!(
                        gw.shape == [i, h] && uw.shape == [i, h] && dw.shape == [h, i],
                        "unexpected per-expert dense weight shapes at expert {e}"
                    );
                    gu_w.extend_from_slice(&gw.data);
                    gu_w.extend_from_slice(&uw.data);
                    dn_w.extend_from_slice(&dw.data);
                }
                *bytes += (gu_w.len() + dn_w.len()) * size_of::<W>();
                let gu_dev = FrozenWeight::from_host(gu_w, &gu_shape, policy).await?;
                let dn_dev = FrozenWeight::from_host(dn_w, &dn_shape, policy).await?;
                replicas.weights.insert(gu_key, gu_dev.clone());
                replicas.weights.insert(dn_key, dn_dev.clone());
                Ok((LinearWeight::Dense(gu_dev), LinearWeight::Dense(dn_dev)))
            }
        }
        macro_rules! load {
            ($name:expr, $shape:expr) => {
                weight(
                    &loader,
                    &$name,
                    &$shape,
                    policy,
                    &mut weight_bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.weights,
                )
                .await?
            };
        }
        macro_rules! load_linear {
            ($name:expr, $shape:expr) => {
                linear_weight(
                    &loader,
                    &$name,
                    $shape,
                    policy,
                    &mut weight_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?
            };
        }
        macro_rules! norm {
            ($name:expr, $shape:expr) => {
                weight(
                    &loader,
                    &$name,
                    &$shape,
                    policy,
                    &mut weight_bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.norms,
                )
                .await?
            };
        }
        let h = c.hidden_size;
        let i = c.moe_intermediate_size;
        let sh = c.shared_expert_intermediate_size;
        let local_experts = c.num_experts / partition.ep_size;
        let kh = c.linear_num_key_heads;
        let vh = c.linear_num_value_heads;
        let channels = kh * GDN_QK_CHANNELS_PER_HEAD + vh * GDN_VALUE_HEAD_DIM;
        let embedding = load!(
            "model.language_model.embed_tokens.weight",
            [c.vocab_size, h]
        );
        let lm_head = load_linear!("lm_head.weight", [c.vocab_size, h]);
        let norm = norm!("model.language_model.norm.weight", [h]);
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (index, kind) in c.layer_types.iter().enumerate() {
            let p = format!("model.language_model.layers.{index}");
            let mixer = match kind {
                Qwen3_5LayerType::LinearAttention => {
                    // Transpose the small convolution once to make channel tiles contiguous.
                    let name = format!("{p}.linear_attn.conv1d.weight");
                    let host = partition.host(
                        &name,
                        loader.load_host::<T>(&name)?,
                        &config.text_config,
                    )?;
                    ensure!(
                        host.shape == [channels, 1, CONV_KERNEL_SIZE],
                        "invalid convolution weight shape"
                    );
                    let mut transposed: Vec<T> = Vec::with_capacity(host.data.len());
                    transposed.extend(
                        (0..CONV_KERNEL_SIZE)
                            .flat_map(|tap| (0..channels).map(move |channel| (tap, channel)))
                            .map(|(tap, channel)| host.data[channel * CONV_KERNEL_SIZE + tap]),
                    );
                    weight_bytes += host.data.len() * size_of::<T>();
                    let conv = Weight::from_host(transposed, &[CONV_KERNEL_SIZE, channels], policy)
                        .await?;
                    let a_name = format!("{p}.linear_attn.in_proj_a.weight");
                    let b_name = format!("{p}.linear_attn.in_proj_b.weight");
                    let mut a = partition.host(
                        &a_name,
                        loader.load_host::<T>(&a_name)?,
                        &config.text_config,
                    )?;
                    let b = partition.host(
                        &b_name,
                        loader.load_host::<T>(&b_name)?,
                        &config.text_config,
                    )?;
                    ensure!(
                        a.shape == [vh, h],
                        "{a_name}: expected [{vh}, {h}], got {:?}",
                        a.shape
                    );
                    ensure!(
                        b.shape == [vh, h],
                        "{b_name}: expected [{vh}, {h}], got {:?}",
                        b.shape
                    );
                    a.data.extend_from_slice(&b.data);
                    weight_bytes += a.data.len() * size_of::<T>();
                    let ab =
                        LinearWeight::Dense(Weight::from_host(a.data, &[2 * vh, h], policy).await?);
                    Mixer::Delta(Delta {
                        qkv: load_linear!(
                            format!("{p}.linear_attn.in_proj_qkv.weight"),
                            [channels, h]
                        ),
                        z: load_linear!(
                            format!("{p}.linear_attn.in_proj_z.weight"),
                            [vh * GDN_VALUE_HEAD_DIM, h]
                        ),
                        ab,
                        out: load_linear!(
                            format!("{p}.linear_attn.out_proj.weight"),
                            [h, vh * GDN_VALUE_HEAD_DIM]
                        ),
                        conv,
                        a_log: norm!(format!("{p}.linear_attn.A_log"), [vh]),
                        dt: norm!(format!("{p}.linear_attn.dt_bias"), [vh]),
                        norm: norm!(format!("{p}.linear_attn.norm.weight"), [GDN_VALUE_HEAD_DIM]),
                    })
                }
                Qwen3_5LayerType::FullAttention => Mixer::Attention(Attention {
                    q: load_linear!(
                        format!("{p}.self_attn.q_proj.weight"),
                        [c.num_attention_heads * GATED_QUERY_HEAD_DIM, h]
                    ),
                    k: load_linear!(
                        format!("{p}.self_attn.k_proj.weight"),
                        [c.num_key_value_heads * ATTENTION_HEAD_DIM, h]
                    ),
                    v: load_linear!(
                        format!("{p}.self_attn.v_proj.weight"),
                        [c.num_key_value_heads * ATTENTION_HEAD_DIM, h]
                    ),
                    out: load_linear!(
                        format!("{p}.self_attn.o_proj.weight"),
                        [h, c.num_attention_heads * ATTENTION_HEAD_DIM]
                    ),
                    q_norm: norm!(format!("{p}.self_attn.q_norm.weight"), [ATTENTION_HEAD_DIM]),
                    k_norm: norm!(format!("{p}.self_attn.k_norm.weight"), [ATTENTION_HEAD_DIM]),
                }),
            };
            let (gate_up, down) = load_experts(
                &loader,
                &p,
                local_experts,
                i,
                h,
                policy,
                &mut weight_bytes,
                partition,
                &config,
                replicas,
            )
            .await?;
            layers.push(Layer {
                input_norm: norm!(format!("{p}.input_layernorm.weight"), [h]),
                post_norm: norm!(format!("{p}.post_attention_layernorm.weight"), [h]),
                mixer,
                router: load_linear!(format!("{p}.mlp.gate.weight"), [c.num_experts, h]),
                gate_up,
                down,
                shared_gate: load_linear!(
                    format!("{p}.mlp.shared_expert.gate_proj.weight"),
                    [sh, h]
                ),
                shared_up: load_linear!(format!("{p}.mlp.shared_expert.up_proj.weight"), [sh, h]),
                shared_down: load_linear!(
                    format!("{p}.mlp.shared_expert.down_proj.weight"),
                    [h, sh]
                ),
                shared_router: load_linear!(format!("{p}.mlp.shared_expert_gate.weight"), [1, h]),
            });
        }
        let freq: Vec<f32> = (0..ROTARY_DIM)
            .map(|j| {
                c.rope_parameters
                    .rope_theta
                    .powf(-2.0 * j as f32 / ROTARY_DIM as f32)
            })
            .collect();
        let frequencies = Weight::from_host(freq, &[ROTARY_DIM], policy).await?;
        let mut eos = vec![c.eos_token_id];
        if let Some(generation) = loader.generation_config()? {
            if let Some(ids) = generation.eos_token_id {
                eos = match ids {
                    EosTokenId::One(id) => vec![id],
                    EosTokenId::Many(ids) => ids,
                };
            }
        }
        ensure!(
            eos.iter().all(|id| (*id as usize) < c.vocab_size),
            "invalid EOS token"
        );
        let layer_ranges = (0..layers.len())
            .map(|index| {
                CString::new(format!("qwen3_5.layer.{index}")).expect("layer label has no NUL")
            })
            .collect();
        let mtp = if load_mtp {
            ensure!(
                partition.size == 1 && partition.ep_size == 1 && partition.attention_size == 1,
                "MTP loading is currently supported only on single-GPU rank layout"
            );
            let contract = fp8::inspect_mtp_contract(&loader, &config)?.ok_or_else(|| {
                anyhow::anyhow!("checkpoint does not declare built-in MTP weights")
            })?;
            ensure!(
                contract.num_hidden_layers == 1,
                "expected 1 MTP hidden layer, got {}",
                contract.num_hidden_layers
            );
            ensure!(
                !c.mtp_use_dedicated_embeddings.unwrap_or(false),
                "dedicated MTP embeddings are not supported"
            );
            let mut mtp_bytes = 0usize;
            let pre_fc_norm_embedding = weight::<f32>(
                &loader,
                "mtp.pre_fc_norm_embedding.weight",
                &[h],
                policy,
                &mut mtp_bytes,
                partition,
                &config.text_config,
                &mut replicas.norms,
            )
            .await?;
            let pre_fc_norm_hidden = weight::<f32>(
                &loader,
                "mtp.pre_fc_norm_hidden.weight",
                &[h],
                policy,
                &mut mtp_bytes,
                partition,
                &config.text_config,
                &mut replicas.norms,
            )
            .await?;
            let mtp_norm = weight::<f32>(
                &loader,
                "mtp.norm.weight",
                &[h],
                policy,
                &mut mtp_bytes,
                partition,
                &config.text_config,
                &mut replicas.norms,
            )
            .await?;
            let fc = linear_weight(
                &loader,
                "mtp.fc.weight",
                [h, 2 * h],
                policy,
                &mut mtp_bytes,
                partition,
                &config,
                replicas,
            )
            .await?;
            let mp = "mtp.layers.0";
            let mtp_attn = Attention {
                q: linear_weight(
                    &loader,
                    &format!("{mp}.self_attn.q_proj.weight"),
                    [c.num_attention_heads * GATED_QUERY_HEAD_DIM, h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
                k: linear_weight(
                    &loader,
                    &format!("{mp}.self_attn.k_proj.weight"),
                    [c.num_key_value_heads * ATTENTION_HEAD_DIM, h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
                v: linear_weight(
                    &loader,
                    &format!("{mp}.self_attn.v_proj.weight"),
                    [c.num_key_value_heads * ATTENTION_HEAD_DIM, h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
                out: linear_weight(
                    &loader,
                    &format!("{mp}.self_attn.o_proj.weight"),
                    [h, c.num_attention_heads * ATTENTION_HEAD_DIM],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
                q_norm: weight::<f32>(
                    &loader,
                    &format!("{mp}.self_attn.q_norm.weight"),
                    &[ATTENTION_HEAD_DIM],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.norms,
                )
                .await?,
                k_norm: weight::<f32>(
                    &loader,
                    &format!("{mp}.self_attn.k_norm.weight"),
                    &[ATTENTION_HEAD_DIM],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.norms,
                )
                .await?,
            };
            let (mtp_gate_up, mtp_down) = load_experts(
                &loader,
                mp,
                local_experts,
                i,
                h,
                policy,
                &mut mtp_bytes,
                partition,
                &config,
                replicas,
            )
            .await?;
            let mtp_layer = Layer {
                input_norm: weight::<f32>(
                    &loader,
                    &format!("{mp}.input_layernorm.weight"),
                    &[h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.norms,
                )
                .await?,
                post_norm: weight::<f32>(
                    &loader,
                    &format!("{mp}.post_attention_layernorm.weight"),
                    &[h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config.text_config,
                    &mut replicas.norms,
                )
                .await?,
                mixer: Mixer::Attention(mtp_attn),
                router: linear_weight(
                    &loader,
                    &format!("{mp}.mlp.gate.weight"),
                    [c.num_experts, h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
                gate_up: mtp_gate_up,
                down: mtp_down,
                shared_gate: linear_weight(
                    &loader,
                    &format!("{mp}.mlp.shared_expert.gate_proj.weight"),
                    [sh, h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
                shared_up: linear_weight(
                    &loader,
                    &format!("{mp}.mlp.shared_expert.up_proj.weight"),
                    [sh, h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
                shared_down: linear_weight(
                    &loader,
                    &format!("{mp}.mlp.shared_expert.down_proj.weight"),
                    [h, sh],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
                shared_router: linear_weight(
                    &loader,
                    &format!("{mp}.mlp.shared_expert_gate.weight"),
                    [1, h],
                    policy,
                    &mut mtp_bytes,
                    partition,
                    &config,
                    replicas,
                )
                .await?,
            };
            Some(MtpWeights {
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                fc,
                layer: mtp_layer,
                norm: mtp_norm,
                weight_bytes: mtp_bytes,
            })
        } else {
            None
        };
        let workspaces = if mtp.is_some() {
            Arc::new(WorkspacePool::with_max_idle(16))
        } else {
            Arc::default()
        };
        Ok(Self {
            layer_ranges,
            config,
            local_config,
            partition,
            collective,
            expert_collective,
            tokenizer,
            embedding,
            layers,
            norm,
            lm_head,
            frequencies,
            eos,
            mtp,
            policy: policy.clone(),
            owner: Arc::new(()),
            weight_bytes,
            workspaces,
            mtp_workspaces: Arc::new(WorkspacePool::with_max_idle(16)),
            graphs: None,
            packed_graphs: None,
            uploads: Arc::default(),
            i32_uploads: Arc::default(),
            u64_uploads: Arc::default(),
            readbacks: Default::default(),
            token_readbacks: Default::default(),
            state_readbacks: Default::default(),
        })
    }

    /// Capture and replay single-token pooled decode and fixed-shape packed batches;
    /// variable-length prefill remains eager.
    pub fn with_cuda_graphs(mut self) -> Self {
        self.graphs = Some(DecodeGraphs::default());
        self.packed_graphs = Some(PackedGraphs::default());
        self
    }
    pub fn cuda_graph_metrics(&self) -> CudaGraphMetrics {
        let single = self
            .graphs
            .as_ref()
            .map_or_else(Default::default, DecodeGraphs::metrics);
        let packed = self
            .packed_graphs
            .as_ref()
            .map_or_else(Default::default, PackedGraphs::metrics);
        CudaGraphMetrics {
            captures: single.captures + packed.captures,
            replays: single.replays + packed.replays,
            cached_graphs: single.cached_graphs + packed.cached_graphs,
        }
    }

    pub fn workspace_metrics(&self) -> WorkspaceMetrics {
        self.workspaces.metrics()
    }

    pub fn config(&self) -> &Qwen3_5Config {
        &self.config
    }
    pub(super) fn execution_config(&self) -> &super::Qwen3_5TextConfig {
        &self.local_config.text_config
    }
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }
    pub fn mtp_weight_bytes(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.weight_bytes)
    }
    pub fn mtp_workspace_metrics(&self) -> WorkspaceMetrics {
        self.mtp_workspaces.metrics()
    }
    pub async fn new_mtp_state(&self, max_seq_len: usize) -> Result<MtpState<T>> {
        ensure!(self.mtp.is_some(), "MTP weights are not loaded");
        self.validate_max_seq_len(max_seq_len)?;
        let config = self.local_config.text_config.clone();
        with_context(move |exec| {
            value(unsafe { MtpState::allocate(&config, max_seq_len, exec) })
        })
        .schedule(&self.policy)?
        .await?
    }

    pub(super) fn validate_max_seq_len(&self, max_seq_len: usize) -> Result<()> {
        let c = &self.local_config.text_config;
        ensure!(
            max_seq_len > 0
                && max_seq_len <= c.max_position_embeddings
                && max_seq_len
                    .checked_mul(c.num_key_value_heads * ATTENTION_HEAD_DIM)
                    .is_some_and(|n| n <= i32::MAX as usize),
            "invalid maximum session sequence length"
        );
        Ok(())
    }

    pub fn kv_pool_config(&self, max_seq_len: usize) -> Result<NaiveKVPoolConfig> {
        self.validate_max_seq_len(max_seq_len)?;
        Ok(NaiveKVPoolConfig {
            num_layers: self
                .config
                .text_config
                .layer_types
                .iter()
                .filter(|&&kind| kind == Qwen3_5LayerType::FullAttention)
                .count(),
            num_slots: max_seq_len,
            max_rows: 1,
            max_seq_len,
            head_dim: self.local_config.text_config.num_key_value_heads * ATTENTION_HEAD_DIM,
        })
    }

    /// Allocate standalone state for at most max_seq_len total tokens.
    pub async fn new_context(&self, max_seq_len: usize) -> Result<Qwen3_5Context<T>> {
        self.validate_max_seq_len(max_seq_len)?;
        with_context(|exec| {
            value(unsafe {
                Qwen3_5Context::allocate(
                    &self.local_config.text_config,
                    self.owner.clone(),
                    max_seq_len,
                    false,
                    exec,
                )
            })
        })
        .schedule(&self.policy)?
        .await?
    }

    /// Append the uncached suffix, completing GPU work before publishing history.
    pub async fn step_with_logits(
        &self,
        tokens: &[u32],
        state: &mut Qwen3_5Context<T>,
    ) -> Result<(u32, Vec<f32>)> {
        self.validate_input(tokens)?;
        state.validate(&self.owner, tokens)?;
        let suffix = Arc::new(tokens[state.ready_len()..].to_vec());
        state
            .execute(
                &self.owner,
                tokens,
                &self.policy,
                |view, exec| unsafe { self.submit(&suffix, view, exec) },
                |(logits, token)| {
                    let next = validate_prediction(token.as_slice()[0], logits.as_slice())?;
                    Ok((next, logits.as_slice().to_vec()))
                },
            )
            .await
    }

    /// Run target prefill followed by `num_draft_steps` chained built-in MTP
    /// proposals, returning `(target_token, target_logits, draft_tokens, draft_logits)`.
    /// Intended for numerical validation against `qwen3_5_reference.py --mtp-steps`.
    pub async fn prefill_and_draft_with_logits(
        &self,
        tokens: &[u32],
        state: &mut Qwen3_5Context<T>,
        mtp_state: &mut MtpState<T>,
        num_draft_steps: usize,
    ) -> Result<(u32, Vec<f32>, Vec<u32>, Vec<Vec<f32>>)> {
        ensure!(self.mtp.is_some(), "MTP weights are not loaded");
        ensure!(num_draft_steps > 0, "num_draft_steps must be positive");
        ensure!(
            state.ready_len() == 0 && mtp_state.ready_len() == 0,
            "prefill_and_draft_with_logits requires fresh contexts"
        );
        self.validate_input(tokens)?;
        state.validate(&self.owner, tokens)?;
        ensure!(
            tokens.len() + num_draft_steps <= mtp_state.max_seq_len(),
            "MTP state capacity too small for prompt + draft steps"
        );

        let suffix = Arc::new(tokens.to_vec());
        let (target_token, target_logits, target_hidden) = state
            .execute(
                &self.owner,
                tokens,
                &self.policy,
                |view, exec| unsafe {
                    let mut scratch = self.workspaces.acquire_tagged(suffix.len(), 1, exec)?;
                    let ids = self.uploads.upload(suffix.clone(), &[suffix.len()], exec)?;
                    let (logits, token, hidden) = self.compute_with_head(
                        &ids,
                        &mut scratch,
                        Execution::Eager(view),
                        HeadMode::LastLogitsAllHidden,
                        None,
                        exec,
                    )?;
                    let (rb_logits, rb_token) = self.enqueue_readback(logits, token, exec)?;
                    Ok((rb_logits, rb_token, hidden.unwrap()))
                },
                |(logits, token, hidden)| {
                    let next = validate_prediction(token.as_slice()[0], logits.as_slice())?;
                    Ok((next, logits.as_slice().to_vec(), hidden))
                },
            )
            .await?;

        // Draft extend: shifted tokens [tokens[1..], target_token] with target_hidden at pos 0.
        let mut extend_ids = Vec::with_capacity(tokens.len());
        extend_ids.extend_from_slice(&tokens[1..]);
        extend_ids.push(target_token);
        let extend_ids = Arc::new(extend_ids);
        let (d1_logits, d1_token, mut cur_hidden) = with_context(|exec| {
            value(unsafe {
                (|| -> Result<_> {
                    let mut scratch = self.mtp_workspaces.acquire(extend_ids.len(), exec)?;
                    let ids = self
                        .uploads
                        .upload(extend_ids.clone(), &[extend_ids.len()], exec)?;
                    let out = self.compute_mtp(
                        &ids,
                        &target_hidden,
                        mtp_state,
                        0,
                        &mut scratch,
                        exec,
                    )?;
                    let (rb_logits, rb_token) =
                        self.enqueue_readback(out.logits, out.token, exec)?;
                    Ok((rb_logits, rb_token, out.hidden))
                })()
            })
        })
        .schedule(&self.policy)?
        .await??;
        mtp_state.set_ready_len(tokens.len())?;
        let d1 = validate_prediction(d1_token.as_slice()[0], d1_logits.as_slice())?;
        let mut draft_tokens = Vec::with_capacity(num_draft_steps);
        let mut draft_logits = Vec::with_capacity(num_draft_steps);
        draft_tokens.push(d1);
        draft_logits.push(d1_logits.as_slice().to_vec());

        for step in 1..num_draft_steps {
            let pos = tokens.len() + step - 1;
            let step_ids = Arc::new(vec![*draft_tokens.last().unwrap()]);
            let prev_hidden = cur_hidden;
            let (dk_logits, dk_token, next_hidden) = with_context(|exec| {
                value(unsafe {
                    (|| -> Result<_> {
                        let mut scratch = self.mtp_workspaces.acquire(1, exec)?;
                        let ids = self.uploads.upload(step_ids.clone(), &[1], exec)?;
                        let out = self.compute_mtp(
                            &ids,
                            &prev_hidden,
                            mtp_state,
                            pos,
                            &mut scratch,
                            exec,
                        )?;
                        let (rb_logits, rb_token) =
                            self.enqueue_readback(out.logits, out.token, exec)?;
                        Ok((rb_logits, rb_token, out.hidden))
                    })()
                })
            })
            .schedule(&self.policy)?
            .await??;
            mtp_state.set_ready_len(pos + 1)?;
            let dk = validate_prediction(dk_token.as_slice()[0], dk_logits.as_slice())?;
            draft_tokens.push(dk);
            draft_logits.push(dk_logits.as_slice().to_vec());
            cur_hidden = next_hidden;
        }

        Ok((target_token, target_logits, draft_tokens, draft_logits))
    }

    fn capture_shared_moe_graph(&self) -> Result<Option<Arc<SharedMoeGraph<T>>>> {
        if T::DTYPE != bf16::DTYPE
            || self.layers.is_empty()
            || self.layers[0].shared_gate.is_fp8()
            || self.layers[0].shared_up.is_fp8()
            || self.layers[0].shared_down.is_fp8()
            || self.layers[0].shared_router.is_fp8()
        {
            return Ok(None);
        }
        let context = self.embedding.context().clone();
        let capture_stream = context.new_stream()?;
        let parallel_stream = context.new_stream()?;
        let c = &self.local_config.text_config;
        let mut buffers = with_context(|exec| {
            value(unsafe {
                (|| -> Result<_> {
                    Ok(SharedMoeBuffers {
                        input: api::zeros::<T>(&[1, c.hidden_size]).execute(exec)?,
                        activation: api::zeros::<T>(&[1, c.shared_expert_intermediate_size])
                            .execute(exec)?,
                        output: api::zeros::<T>(&[1, c.hidden_size]).execute(exec)?,
                        gate: api::zeros::<T>(&[1, 1]).execute(exec)?,
                        bias: api::zeros::<T>(&[1]).execute(exec)?,
                    })
                })()
            })
        })
        .sync_on(&capture_stream)??;

        // The full-model warmup has already JIT-compiled these fixed-shape kernels.
        with_context(|exec| value(unsafe { shared_moe_into(&mut buffers, &self.layers[0], exec) }))
            .sync_on(&capture_stream)??;

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let mut child = cuda_async::cuda_graph::CudaGraph::capture(
                capture_stream.clone(),
                with_context(|exec| {
                    value(unsafe {
                        (|| -> Result<_> {
                            shared_moe_into(&mut buffers, layer, exec)?;
                            super::graph::capture_graph_handle(exec.get_cuda_stream())
                        })()
                    })
                }),
            )?;
            let raw_graph = child.take_output().expect("captured child output")?;
            layers.push(SharedMoeLayerGraph {
                graph: Arc::new(child),
                raw_graph,
                fork: context.new_event_with_flags(None)?,
                join: context.new_event_with_flags(None)?,
            });
        }

        Ok(Some(Arc::new(SharedMoeGraph {
            input: buffers.input,
            _activation: buffers.activation,
            output: buffers.output,
            gate: buffers.gate,
            _bias: buffers.bias,
            stream: parallel_stream,
            layers,
        })))
    }

    pub(super) fn prepare_decode_graph(
        &self,
        input: &ModelInput<'_, Qwen3_5StatePool<T>>,
    ) -> Result<Option<Arc<DecodeGraph<T>>>> {
        let Some(graphs) = &self.graphs else {
            return Ok(None);
        };
        if input.uncached_len() != 1 || input.kv.ready_len() == 0 {
            return Ok(None);
        }
        let view = input.kv.read_view(0)?;
        // SAFETY: retain backing storage only; each replay grants its own pending write lease.
        let table = unsafe { view.tensors().2.clone() };
        let key = Arc::as_ptr(&table) as usize;
        Ok(Some(graphs.acquire(key, || {
            let _capture = ScopedRange::new(c"qwen3_5.decode.graph_capture");
            let mut layers = Vec::new();
            for index in 0..self
                .config
                .text_config
                .layer_types
                .iter()
                .filter(|&&kind| kind == Qwen3_5LayerType::FullAttention)
                .count()
            {
                let view = input.kv.read_view(index)?;
                // SAFETY: no request ownership is captured in the graph cache.
                let (k, v, _) = unsafe { view.tensors() };
                layers.push((k.clone(), v.clone()));
            }
            let cache = GraphCacheStorage { layers, table };
            let c = &self.local_config.text_config;
            ensure!(
                cache.table.context().cu_ctx() == self.embedding.context().cu_ctx()
                    && cache.layers.iter().all(|(k, v)| k.shape() == v.shape()
                        && k.shape()[1] as usize == c.num_key_value_heads * ATTENTION_HEAD_DIM),
                "graph KV geometry or CUDA context mismatch"
            );
            let stream = self.embedding.context().new_stream()?;
            let (mut data, warm, mut scratch, _conv, _recurrent) = with_context(|exec| {
                value((|| -> Result<_> {
                    // SAFETY: private warmup state never aliases a live request's mutable storage.
                    unsafe {
                        let mut metadata = vec![0u64; 2 + self.layers.len() * 2];
                        let delta_layers = self
                            .layers
                            .iter()
                            .enumerate()
                            .filter(|(_, layer)| matches!(layer.mixer, Mixer::Delta(_)));
                        let count = delta_layers.clone().count();
                        let mut conv = Vec::with_capacity(count);
                        let mut recurrent = Vec::with_capacity(count);
                        for (index, _) in delta_layers {
                            let cv = api::zeros::<T>(&[
                                CONV_HISTORY_LEN,
                                c.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
                                    + c.linear_num_value_heads * GDN_VALUE_HEAD_DIM,
                            ])
                            .execute(exec)?;
                            let st = api::zeros::<f32>(&[
                                c.linear_num_value_heads * GDN_KEY_HEAD_DIM,
                                GDN_VALUE_HEAD_DIM,
                            ])
                            .execute(exec)?;
                            metadata[2 + index * 2] = cv.device_pointer().cu_deviceptr();
                            metadata[3 + index * 2] = st.device_pointer().cu_deviceptr();
                            ensure!(
                                metadata[2 + index * 2] % 16 == 0
                                    && metadata[3 + index * 2] % 16 == 0,
                                "graph warmup state requires 16-byte alignment"
                            );
                            conv.push(cv);
                            recurrent.push(st);
                        }
                        let shape: Vec<usize> = cache.layers[0]
                            .0
                            .shape()
                            .iter()
                            .map(|&n| n as usize)
                            .collect();
                        let k = Arc::new(api::zeros::<T>(&shape).execute(exec)?);
                        let v = Arc::new(api::zeros::<T>(&shape).execute(exec)?);
                        let table_shape: Vec<usize> =
                            cache.table.shape().iter().map(|&n| n as usize).collect();
                        let warm = GraphData {
                            ids: api::copy_host_vec_to_device(&Arc::new(vec![1u32]))
                                .execute(exec)?,
                            metadata: api::copy_host_vec_to_device(&Arc::new(metadata))
                                .execute(exec)?,
                            cache: GraphCacheStorage {
                                layers: (0..cache.layers.len())
                                    .map(|_| (k.clone(), v.clone()))
                                    .collect(),
                                table: Arc::new(api::zeros::<i32>(&table_shape).execute(exec)?),
                            },
                            shared_moe: None,
                        };
                        let data = GraphData {
                            ids: api::zeros::<u32>(&[1]).execute(exec)?,
                            metadata: api::zeros::<u64>(&[2 + self.layers.len() * 2])
                                .execute(exec)?,
                            cache,
                            shared_moe: None,
                        };
                        Ok((
                            data,
                            warm,
                            self.workspaces.acquire(1, exec)?,
                            conv,
                            recurrent,
                        ))
                    }
                })())
            })
            .sync_on(&stream)??;
            with_context(|exec| {
                value(unsafe {
                    self.compute(&warm.ids, &mut scratch, Execution::Graph(&warm), exec)
                })
            })
            .sync_on(&stream)??;
            data.shared_moe = self.capture_shared_moe_graph()?;
            // Keep the warmed checkout exclusive through capture, including concurrent forwards.
            let mut graph = cuda_async::cuda_graph::CudaGraph::capture(
                stream.clone(),
                with_context(|exec| {
                    value(unsafe {
                        self.compute(&data.ids, &mut scratch, Execution::Graph(&data), exec)
                    })
                }),
            )?;
            let (logits, token) = graph.take_output().expect("captured output")?;
            // SAFETY: an exclusive graph checkout protects these outputs through readback.
            let (logits, token) =
                unsafe { (logits.into_shared_alias(), token.into_shared_alias()) };
            let context = self.embedding.context();
            let host_metadata =
                cutile::cuda_core::PinnedHostBuffer::zeroed(context, data.metadata.size())?;
            let host_id = cutile::cuda_core::PinnedHostBuffer::zeroed(context, 1)?;
            Ok(DecodeGraph {
                key,
                data,
                graph,
                logits,
                token,
                host_metadata,
                host_id,
            })
        })?))
    }

    pub(super) unsafe fn submit_pooled(
        &self,
        suffix: &Arc<Vec<u32>>,
        view: &mut Qwen3_5ExecutionView<'_, T>,
        graph: Option<&Arc<DecodeGraph<T>>>,
        exec: &ExecutionContext,
    ) -> Result<(Readback<f32>, Readback<i32>)> {
        if let Some(graph) = graph {
            let _range = ScopedRange::new(c"qwen3_5.decode.graph_replay");
            let metadata = view.graph_metadata()?;
            graph.replay(suffix[0], &metadata, exec)?;
            self.graphs.as_ref().unwrap().replayed();
            self.enqueue_readback(graph.logits.clone(), graph.token.clone(), exec)
        } else {
            self.submit(suffix, view, exec)
        }
    }

    unsafe fn submit(
        &self,
        suffix: &Arc<Vec<u32>>,
        state: &mut Qwen3_5ExecutionView<'_, T>,
        exec: &ExecutionContext,
    ) -> Result<(Readback<f32>, Readback<i32>)> {
        let mut scratch = self.workspaces.acquire(suffix.len(), exec)?;
        let ids = {
            let _range = ScopedRange::new(c"qwen3_5.input.upload");
            self.uploads.upload(suffix.clone(), &[suffix.len()], exec)?
        };
        let (logits, token) = self.compute(&ids, &mut scratch, Execution::Eager(state), exec)?;
        self.enqueue_readback(logits, token, exec)
    }

    fn expert_offset(&self) -> Option<usize> {
        (self.partition.ep_size > 1).then_some(
            self.partition.expert_rank() * self.config.text_config.num_experts
                / self.partition.ep_size,
        )
    }

    unsafe fn mixer_projection(
        &self,
        scratch: &mut Scratch<T>,
        input: &Tensor<T>,
        prequant: Option<&QuantizedInput<T>>,
        weight: LinearWeight<T>,
        global_width: usize,
        exec: &ExecutionContext,
    ) -> Result<ScratchTensor<T, T>> {
        let mut out = scratch.activation(
            &[input.shape()[0] as usize, weight.shape()[0] as usize],
            exec,
        )?;
        match weight {
            LinearWeight::Fp8Block(fp8_w) => {
                project_fp8_block(scratch, &mut out, input, prequant, fp8_w, exec)?;
            }
            LinearWeight::Dense(dense_w) => {
                let bias = scratch.activation(&[1], exec)?;
                // Select the original operator's reduction tree even when a TP slice
                // happens to have the same width as the vectorized MoE router.
                if T::DTYPE == bf16::DTYPE && matches!(global_width, 1 | 256) {
                    kernels::linear_vector((&mut out).partition([1, 4]), input, dense_w)
                        .generics(vec![
                            T::DTYPE.to_string(),
                            T::DTYPE.to_string(),
                            input.shape()[1].to_string(),
                        ])
                        .execute(exec)?;
                } else {
                    project_mma(&mut out, input, dense_w, &bias, exec)?;
                }
            }
        }
        Ok(out)
    }

    unsafe fn mixer_output(
        &self,
        scratch: &mut Scratch<T>,
        input: &Tensor<T>,
        weight: LinearWeight<T>,
        exec: &ExecutionContext,
    ) -> Result<ScratchTensor<T, T>> {
        let Some(collective) = &self.collective else {
            return linear(scratch, input, weight, exec);
        };
        // Preserve the complete projection's BF16 rounding boundary: sum FP32
        // partials before converting once, avoiding layer-wise rounding drift.
        let mut partial = linear_f32(scratch, input, weight, exec)?;
        collective.all_reduce(self.partition.attention_rank(), &mut partial, exec)?;
        let mut out = scratch.activation(
            &[partial.shape()[0] as usize, partial.shape()[1] as usize],
            exec,
        )?;
        kernels::cast_from_f32((&mut out).partition([1, POINTWISE_COLUMNS]), &*partial)
            .generics(vec![T::DTYPE.to_string()])
            .execute(exec)?;
        Ok(out)
    }

    pub(super) unsafe fn compute(
        &self,
        ids: &Tensor<u32>,
        scratch: &mut Scratch<T>,
        state: Execution<'_, '_, T>,
        exec: &ExecutionContext,
    ) -> Result<ComputeOutput> {
        let (logits, token, _) =
            self.compute_with_head(ids, scratch, state, HeadMode::LastOnly, None, exec)?;
        Ok((logits, token))
    }

    pub(super) unsafe fn compute_with_head(
        &self,
        ids: &Tensor<u32>,
        scratch: &mut Scratch<T>,
        state: Execution<'_, '_, T>,
        head_mode: HeadMode,
        mut gdn_snapshots: Option<&mut GdnVerifySnapshots<T>>,
        exec: &ExecutionContext,
    ) -> Result<(Tensor<f32>, Tensor<i32>, Option<Tensor<T>>)> {
        scratch.retain(exec)?;
        scratch.reset();
        let (mut eager, graph) = match state {
            Execution::Eager(view) => (Some(view), None),
            Execution::Graph(data) => (None, Some(data)),
        };
        if let Some(shared_moe) = graph.and_then(|data| data.shared_moe.as_ref()) {
            exec.retain(shared_moe.clone())?;
        }
        let c = &self.local_config.text_config;
        let start_pos = eager.as_ref().map_or(0, |view| view.start_pos());
        let rows = ids.shape()[0] as usize;
        let _submit = ScopedRange::new(if graph.is_none() && (start_pos == 0 || rows > 1) {
            c"qwen3_5.prefill.submit"
        } else {
            c"qwen3_5.decode.submit"
        });
        let h = c.hidden_size;
        let global = &self.config.text_config;
        let mut attention_index = 0;
        let mut delta_index = 0;
        let mut x = scratch.activation(&[rows, h], exec)?;
        {
            let _range = ScopedRange::new(c"qwen3_5.embedding");
            shared::embedding(
                (&mut x).partition([1, SHARED_POINTWISE_COLUMNS]),
                ids,
                self.embedding.clone(),
            )
            .generics(vec![T::DTYPE.to_string()])
            .execute(exec)?;
        }
        let mut residual = scratch.activation(&[rows, h], exec)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let _layer = ScopedRange::new(&self.layer_ranges[index]);
            scratch.layer(matches!(layer.mixer, Mixer::Delta(_)));
            let n = normalize(scratch, &*x, layer.input_norm.clone(), c.rms_norm_eps, exec)?;
            let mixed = match &layer.mixer {
                Mixer::Delta(w) => {
                    let _mixer = ScopedRange::new(c"qwen3_5.mixer.delta");
                    let delta = if let Some(view) = eager.as_deref_mut() {
                        Some(view.delta(index)?)
                    } else {
                        None
                    };
                    let qn = if w.qkv.is_fp8() || w.z.is_fp8() {
                        Some(quantize_input_1x128(scratch, &n, exec)?)
                    } else {
                        None
                    };
                    let qkv = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.qkv.clone(),
                        global.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
                            + global.linear_num_value_heads * GDN_VALUE_HEAD_DIM,
                        exec,
                    )?;
                    let mut convolved =
                        scratch.activation(&[rows, qkv.shape()[1] as usize], exec)?;

                    let snap_ptrs = if let Some(snaps) = gdn_snapshots.as_deref_mut() {
                        Some(snaps.layer_ptrs(delta_index, rows, exec)?)
                    } else {
                        None
                    };
                    delta_index += 1;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.delta.conv");
                        let out = retained_pointer(&mut convolved, exec)?;
                        let generics = vec![T::DTYPE.to_string(), qkv.shape()[1].to_string()];
                        let grid = (1, (qkv.shape()[1] as usize / POINTWISE_COLUMNS) as u32, 1);
                        if let Some(data) = graph {
                            kernels::conv_graph(
                                out,
                                &data.metadata,
                                index as i32,
                                &*qkv,
                                w.conv.clone(),
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        } else if let Some(snap) = &snap_ptrs {
                            kernels::conv_verify(
                                out,
                                delta.as_ref().unwrap().conv,
                                snap.conv,
                                &*qkv,
                                w.conv.clone(),
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        } else {
                            kernels::conv(out, delta.as_ref().unwrap().conv, &*qkv, w.conv.clone())
                                .generics(generics)
                                .grid(grid)
                                .execute(exec)?;
                        }
                    }
                    let vh = c.linear_num_value_heads;
                    let ab = linear_mma(scratch, &n, w.ab.clone(), exec)?;
                    let a = ab.slice(&[0..rows, 0..vh])?;
                    let b = ab.slice(&[0..rows, vh..2 * vh])?;
                    let z = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.z.clone(),
                        global.linear_num_value_heads * GDN_VALUE_HEAD_DIM,
                        exec,
                    )?;
                    drop(qn);
                    let mut core = scratch.activation(&[rows, vh * GDN_VALUE_HEAD_DIM], exec)?;

                    {
                        let _range = ScopedRange::new(c"qwen3_5.delta.recurrence");
                        let out = retained_pointer(&mut core, exec)?;
                        let generics = vec![
                            T::DTYPE.to_string(),
                            c.linear_num_key_heads.to_string(),
                            vh.to_string(),
                            GDN_KEY_HEAD_DIM.to_string(),
                            GDN_VALUE_HEAD_DIM.to_string(),
                        ];
                        let grid = (
                            vh as u32,
                            (GDN_VALUE_HEAD_DIM / DELTA_VALUE_COLUMNS) as u32,
                            1,
                        );
                        if let Some(data) = graph {
                            kernels::delta_graph(
                                out,
                                &data.metadata,
                                index as i32,
                                &*convolved,
                                &a,
                                &b,
                                w.a_log.clone(),
                                w.dt.clone(),
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        } else if let Some(snap) = &snap_ptrs {
                            kernels::delta_verify(
                                out,
                                delta.as_ref().unwrap().recurrent,
                                snap.recurrent,
                                &*convolved,
                                &a,
                                &b,
                                w.a_log.clone(),
                                w.dt.clone(),
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        } else {
                            kernels::delta(
                                out,
                                delta.as_ref().unwrap().recurrent,
                                &*convolved,
                                &a,
                                &b,
                                w.a_log.clone(),
                                w.dt.clone(),
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        }
                    }
                    let core = core.reshape(&[rows * vh, GDN_VALUE_HEAD_DIM])?;
                    let z = z.reshape(&[rows * vh, GDN_VALUE_HEAD_DIM])?;
                    let mut gated = scratch.activation(&[rows * vh, GDN_VALUE_HEAD_DIM], exec)?;

                    {
                        let _range = ScopedRange::new(c"qwen3_5.delta.gated_norm");
                        kernels::gated_norm(
                            (&mut gated).partition([1, GDN_VALUE_HEAD_DIM]),
                            &*core,
                            &*z,
                            w.norm.clone(),
                            c.rms_norm_eps,
                        )
                        .generics(vec![T::DTYPE.to_string(), GDN_VALUE_HEAD_DIM.to_string()])
                        .execute(exec)?;
                    }
                    self.mixer_output(
                        scratch,
                        &*gated.reshape(&[rows, vh * GDN_VALUE_HEAD_DIM])?,
                        w.out.clone(),
                        exec,
                    )?
                }
                Mixer::Attention(w) => {
                    let _mixer = ScopedRange::new(c"qwen3_5.mixer.gqa");
                    let qn = if w.q.is_fp8() || w.k.is_fp8() || w.v.is_fp8() {
                        Some(quantize_input_1x128(scratch, &n, exec)?)
                    } else {
                        None
                    };
                    let qg = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.q.clone(),
                        global.num_attention_heads * GATED_QUERY_HEAD_DIM,
                        exec,
                    )?;
                    let raw_k = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.k.clone(),
                        global.num_key_value_heads * ATTENTION_HEAD_DIM,
                        exec,
                    )?;
                    let raw_v = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.v.clone(),
                        global.num_key_value_heads * ATTENTION_HEAD_DIM,
                        exec,
                    )?;
                    drop(qn);
                    let mut q = scratch
                        .activation(&[rows, c.num_attention_heads * ATTENTION_HEAD_DIM], exec)?;

                    {
                        let _range = ScopedRange::new(c"qwen3_5.gqa.q_rope");
                        let out = retained_pointer(&mut q, exec)?;
                        let generics = vec![
                            T::DTYPE.to_string(),
                            ATTENTION_HEAD_DIM.to_string(),
                            ROTARY_DIM.to_string(),
                            "true".into(),
                        ];
                        let grid = (rows as u32, c.num_attention_heads as u32, 1);
                        if let Some(data) = graph {
                            kernels::qk_graph(
                                out,
                                &*qg,
                                w.q_norm.clone(),
                                self.frequencies.clone(),
                                c.rms_norm_eps,
                                &data.metadata,
                                c.num_attention_heads as i32,
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        } else {
                            kernels::qk(
                                out,
                                &*qg,
                                w.q_norm.clone(),
                                self.frequencies.clone(),
                                c.rms_norm_eps,
                                start_pos as i32,
                                c.num_attention_heads as i32,
                                0,
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        }
                    }
                    let mut rotated_k = scratch
                        .activation(&[rows, c.num_key_value_heads * ATTENTION_HEAD_DIM], exec)?;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.gqa.k_rope");
                        let out = retained_pointer(&mut rotated_k, exec)?;
                        let generics = vec![
                            T::DTYPE.to_string(),
                            ATTENTION_HEAD_DIM.to_string(),
                            ROTARY_DIM.to_string(),
                            "false".into(),
                        ];
                        let grid = (rows as u32, c.num_key_value_heads as u32, 1);
                        if let Some(data) = graph {
                            kernels::qk_graph(
                                out,
                                &*raw_k,
                                w.k_norm.clone(),
                                self.frequencies.clone(),
                                c.rms_norm_eps,
                                &data.metadata,
                                c.num_key_value_heads as i32,
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        } else {
                            kernels::qk(
                                out,
                                &*raw_k,
                                w.k_norm.clone(),
                                self.frequencies.clone(),
                                c.rms_norm_eps,
                                start_pos as i32,
                                c.num_key_value_heads as i32,
                                0,
                            )
                            .generics(generics)
                            .grid(grid)
                            .execute(exec)?;
                        }
                    }

                    let mut attended = scratch
                        .activation(&[rows, c.num_attention_heads * ATTENTION_HEAD_DIM], exec)?;
                    let generics = vec![
                        T::DTYPE.to_string(),
                        ATTENTION_HEAD_DIM.to_string(),
                        c.num_attention_heads.to_string(),
                        c.num_key_value_heads.to_string(),
                    ];
                    let cache = {
                        let _range = ScopedRange::new(c"qwen3_5.gqa.kv_store");
                        if let Some(data) = graph {
                            let (k, v) = &data.cache.layers[attention_index];
                            kernels::cache_decode(
                                k.device_pointer(),
                                v.device_pointer(),
                                &*rotated_k,
                                &*raw_v,
                                &data.cache.table,
                                &data.metadata,
                            )
                            .generics(vec![T::DTYPE.to_string(), ATTENTION_HEAD_DIM.to_string()])
                            .grid((1, c.num_key_value_heads as u32, 1))
                            .execute(exec)?;
                            AttentionView {
                                k: k.clone(),
                                v: v.clone(),
                                table: data.cache.table.device_pointer(),
                                table_offset: 0,
                                pooled: true,
                            }
                        } else {
                            eager
                                .as_deref_mut()
                                .unwrap()
                                .attention(index, &*rotated_k, &*raw_v)?
                        }
                    };
                    {
                        let _range = ScopedRange::new(c"qwen3_5.gqa.attention");
                        if let Some(data) = graph {
                            kernels::gqa_graph(
                                (&mut attended).partition([1, ATTENTION_HEAD_DIM]),
                                &*q,
                                cache.k,
                                cache.v,
                                &*qg,
                                &data.metadata,
                                cache.table,
                            )
                            .generics(generics)
                            .execute(exec)?;
                        } else {
                            kernels::gqa_attention(
                                (&mut attended).partition([1, ATTENTION_HEAD_DIM]),
                                &*q,
                                cache.k,
                                cache.v,
                                &*qg,
                                start_pos as i32,
                                cache.table,
                                cache.table_offset as i32,
                            )
                            .generics(
                                generics
                                    .into_iter()
                                    .chain([cache.pooled.to_string()])
                                    .collect(),
                            )
                            .execute(exec)?;
                        }
                        attention_index += 1;
                    }
                    self.mixer_output(scratch, &*attended, w.out.clone(), exec)?
                }
            };
            add(&mut residual, &*x, &*mixed, exec)?;
            let _moe = ScopedRange::new(c"qwen3_5.moe");
            let n = normalize(
                scratch,
                &*residual,
                layer.post_norm.clone(),
                c.rms_norm_eps,
                exec,
            )?;
            let shared_graph = graph.and_then(|data| data.shared_moe.as_ref());
            let shared_layer = shared_graph.and_then(|plan| plan.layers.get(index));
            ensure!(
                shared_graph.is_none() || shared_layer.is_some(),
                "shared MoE graph is missing a layer"
            );
            let mut shared_started = false;
            let start_shared = if let (Some(plan), Some(branch)) = (shared_graph, shared_layer) {
                (|| -> Result<()> {
                    exec.retain(branch.graph.clone())?;
                    unsafe {
                        memcpy_dtod_async::<T>(
                            plan.input.device_pointer().cu_deviceptr(),
                            n.device_pointer().cu_deviceptr(),
                            n.size(),
                            exec.get_cuda_stream(),
                        )?;
                    }
                    branch.fork.record(exec.get_cuda_stream())?;
                    plan.stream.wait(&branch.fork)?;
                    shared_started = true;
                    unsafe {
                        super::graph::insert_child_graph_node(
                            plan.stream.as_ref(),
                            branch.raw_graph,
                        )?;
                    }
                    Ok(())
                })()
            } else {
                Ok(())
            };
            let top = c.num_experts_per_tok;
            let i = c.moe_intermediate_size;
            // Quantize post-norm hidden `n` once and reuse across routed gate_up,
            // shared_gate, and shared_up (eliminates 2 redundant quantize launches/layer).
            let qn_moe = if start_shared.is_ok()
                && (layer.gate_up.is_fp8()
                    || (shared_layer.is_none()
                        && (layer.shared_gate.is_fp8() || layer.shared_up.is_fp8())))
            {
                Some(quantize_input_1x128(scratch, &n, exec)?)
            } else {
                None
            };
            let routed_result = if start_shared.is_ok() {
                (|| -> Result<_> {
                    let logits = {
                        let _range = ScopedRange::new(c"qwen3_5.moe.router");
                        linear(scratch, &*n, layer.router.clone(), exec)?
                    };
                    let mut selected = scratch.integer(&[rows, top], exec)?;
                    let mut scores = scratch.activation(&[rows, top], exec)?;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.moe.route");
                        kernels::route(
                            (&mut selected).partition([1, top]),
                            (&mut scores).partition([1, top]),
                            &*logits,
                        )
                        .generics(vec![
                            T::DTYPE.to_string(),
                            c.num_experts.to_string(),
                            top.to_string(),
                        ])
                        .grid((rows as u32, 1, 1))
                        .execute(exec)?;
                    }
                    let grouped_plan = if rows > 1
                        && T::DTYPE == bf16::DTYPE
                        && layer.gate_up.dense().is_some()
                        && layer.down.dense().is_some()
                    {
                        Some(build_grouped_moe_plan(
                            scratch,
                            &selected,
                            c.num_experts,
                            exec,
                        )?)
                    } else {
                        None
                    };
                    let mut gu = scratch.activation(&[rows * top, 2 * i], exec)?;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.moe.expert.gate_up");
                        if let (Some(plan), Some(dense_w)) =
                            (grouped_plan.as_ref(), layer.gate_up.dense())
                        {
                            expert_project_grouped(
                                &mut gu,
                                &n,
                                dense_w.clone(),
                                plan,
                                top,
                                self.expert_offset(),
                                exec,
                            )?;
                        } else {
                            expert_project(
                                scratch,
                                &mut gu,
                                &n,
                                qn_moe.as_ref(),
                                layer.gate_up.clone(),
                                &selected,
                                top,
                                self.expert_offset(),
                                exec,
                            )?;
                        }
                    }
                    let mut activated = scratch.activation(&[rows * top, i], exec)?;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.moe.expert.swiglu");
                        kernels::expert_swiglu(
                            (&mut activated).partition([1, POINTWISE_COLUMNS]),
                            &*gu,
                        )
                        .generics(vec![T::DTYPE.to_string(), i.to_string()])
                        .execute(exec)?;
                    }
                    let mut routed = scratch.activation(&[rows * top, h], exec)?;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.moe.expert.down");
                        if let (Some(plan), Some(dense_w)) =
                            (grouped_plan.as_ref(), layer.down.dense())
                        {
                            expert_project_grouped(
                                &mut routed,
                                &activated,
                                dense_w.clone(),
                                plan,
                                1,
                                self.expert_offset(),
                                exec,
                            )?;
                        } else {
                            expert_project(
                                scratch,
                                &mut routed,
                                &activated,
                                None,
                                layer.down.clone(),
                                &selected,
                                1,
                                self.expert_offset(),
                                exec,
                            )?;
                        }
                    }
                    Ok((routed, scores))
                })()
            } else {
                Err(anyhow::anyhow!(
                    "routed branch skipped after shared fork failure"
                ))
            };
            let join_shared = if shared_started {
                let branch = shared_layer.unwrap();
                let recorded = branch.join.record(shared_graph.unwrap().stream.as_ref());
                let waited = exec.get_cuda_stream().wait(&branch.join);
                recorded
                    .and(waited)
                    .map_err(|error| anyhow::anyhow!(error.to_string()))
            } else {
                Ok(())
            };
            start_shared?;
            let (mut routed, scores) = routed_result?;
            join_shared?;
            if self.partition.ep_size > 1 {
                // Exactly one owner contributes each selected expert slot. The
                // shared expert remains replicated and is added after this sum.
                self.expert_collective.as_ref().unwrap().all_reduce(
                    self.partition.expert_rank(),
                    &mut routed,
                    exec,
                )?;
            }
            let shared_scratch = if shared_layer.is_none() {
                Some((|| -> Result<_> {
                    let _range = ScopedRange::new(c"qwen3_5.moe.shared");
                    let mut shared_act =
                        scratch.activation(&[rows, c.shared_expert_intermediate_size], exec)?;
                    if let (true, Some(sg), Some(su)) = (
                        T::DTYPE == bf16::DTYPE,
                        layer.shared_gate.dense(),
                        layer.shared_up.dense(),
                    ) {
                        let _range = ScopedRange::new(c"qwen3_5.moe.shared.gate_up_swiglu");
                        if rows == 1 {
                            kernels::shared_gate_up_vector(
                                (&mut shared_act).partition([1, 4]),
                                &*n,
                                sg.clone(),
                                su.clone(),
                            )
                            .generics(vec![T::DTYPE.to_string(), h.to_string()])
                            .execute(exec)?;
                        } else {
                            kernels::shared_gate_up_mma(
                                (&mut shared_act)
                                    .partition([LINEAR_TILE_ROWS, LINEAR_TILE_COLUMNS]),
                                &*n,
                                sg.clone(),
                                su.clone(),
                            )
                            .generics(vec![
                                T::DTYPE.to_string(),
                                h.to_string(),
                                LINEAR_TILE_ROWS.to_string(),
                                LINEAR_TILE_COLUMNS.to_string(),
                                LINEAR_TILE_REDUCTION.to_string(),
                            ])
                            .execute(exec)?;
                        }
                    } else {
                        let gate = linear_with_prequant(
                            scratch,
                            &n,
                            qn_moe.as_ref(),
                            layer.shared_gate.clone(),
                            exec,
                        )?;
                        let up = linear_with_prequant(
                            scratch,
                            &n,
                            qn_moe.as_ref(),
                            layer.shared_up.clone(),
                            exec,
                        )?;
                        let _range = ScopedRange::new(c"qwen3_5.moe.shared.swiglu");
                        shared::swiglu(
                            (&mut shared_act).partition([1, SHARED_POINTWISE_COLUMNS]),
                            &*gate,
                            &*up,
                        )
                        .generics(vec![T::DTYPE.to_string()])
                        .execute(exec)?;
                    }
                    let shared_out =
                        linear(scratch, &*shared_act, layer.shared_down.clone(), exec)?;
                    let shared_gate = linear(scratch, &*n, layer.shared_router.clone(), exec)?;
                    Ok((shared_out, shared_gate))
                })()?)
            } else {
                // Preserve the warmed workspace slot order while the child graph owns these buffers.
                drop(scratch.activation(&[rows, c.shared_expert_intermediate_size], exec)?);
                drop(scratch.activation(&[rows, h], exec)?);
                drop(scratch.activation(&[1], exec)?);
                drop(scratch.activation(&[rows, 1], exec)?);
                drop(scratch.activation(&[1], exec)?);
                None
            };
            drop(qn_moe);
            let shared_out: &Tensor<T> = shared_layer.map_or_else(
                || &*shared_scratch.as_ref().unwrap().0,
                |_| &shared_graph.unwrap().output,
            );
            let shared_gate: &Tensor<T> = shared_layer.map_or_else(
                || &*shared_scratch.as_ref().unwrap().1,
                |_| &shared_graph.unwrap().gate,
            );
            let mut merged = scratch.activation(&[rows, h], exec)?;

            {
                let _range = ScopedRange::new(c"qwen3_5.moe.merge");
                kernels::moe_merge(
                    (&mut merged).partition([1, POINTWISE_COLUMNS]),
                    &*routed,
                    &*scores,
                    shared_out,
                    shared_gate,
                )
                .generics(vec![T::DTYPE.to_string(), top.to_string()])
                .execute(exec)?;
            }
            add(&mut x, &*residual, &*merged, exec)?;
        }
        let _head = ScopedRange::new(c"qwen3_5.head");
        scratch.head();
        match head_mode {
            HeadMode::LastOnly => {
                let mut last = scratch.activation(&[1, h], exec)?;
                kernels::last_row((&mut last).partition([1, POINTWISE_COLUMNS]), &*x)
                    .generics(vec![T::DTYPE.to_string()])
                    .execute(exec)?;
                let n = normalize(scratch, &*last, self.norm.clone(), c.rms_norm_eps, exec)?;
                let (logits, token) = self.lm_head_and_argmax(scratch, &*n, exec)?;
                Ok((logits, token, None))
            }
            HeadMode::LastLogitsAllHidden => {
                let all_normed =
                    normalize(scratch, &*x, self.norm.clone(), c.rms_norm_eps, exec)?;
                let mut last = scratch.activation(&[1, h], exec)?;
                kernels::last_row((&mut last).partition([1, POINTWISE_COLUMNS]), &*all_normed)
                    .generics(vec![T::DTYPE.to_string()])
                    .execute(exec)?;
                let (logits, token) = self.lm_head_and_argmax(scratch, &*last, exec)?;
                Ok((logits, token, Some(all_normed.escape())))
            }
            HeadMode::AllLogitsAllHidden => {
                let all_normed =
                    normalize(scratch, &*x, self.norm.clone(), c.rms_norm_eps, exec)?;
                let (logits, token) = self.lm_head_and_argmax(scratch, &*all_normed, exec)?;
                Ok((logits, token, Some(all_normed.escape())))
            }
        }
    }

    pub(super) unsafe fn lm_head_and_argmax(
        &self,
        scratch: &mut Scratch<T>,
        normed: &Tensor<T>,
        exec: &ExecutionContext,
    ) -> Result<(Tensor<f32>, Tensor<i32>)> {
        let c = &self.local_config.text_config;
        let rows = normed.shape()[0] as usize;
        let logits = linear_f32(scratch, normed, self.lm_head.clone(), exec)?;
        let blocks = c.vocab_size.div_ceil(shared::ARGMAX_TILE);
        let mut maxima = scratch.float(&[rows, blocks], exec)?;
        let mut indices = scratch.integer(&[rows, blocks], exec)?;
        let mut token = scratch.integer(&[rows], exec)?;
        {
            let _range = ScopedRange::new(c"qwen3_5.argmax.blocks");
            kernels::argmax_blocks_checked(
                (&mut maxima).partition([1, 1]),
                (&mut indices).partition([1, 1]),
                &*logits,
                c.vocab_size as i32,
            )
            .generics(vec![shared::ARGMAX_TILE.to_string()])
            .execute(exec)?;
        }
        {
            let _range = ScopedRange::new(c"qwen3_5.argmax.final");
            kernels::argmax_final_checked(
                (&mut token).partition([1]),
                &*maxima,
                &*indices,
                blocks as i32,
            )
            .generics(vec![shared::ARGMAX_FINAL_TILE.to_string()])
            .execute(exec)?;
        }
        Ok((logits.escape(), token.escape()))
    }

    /// Execute one eager Full-Attention + MoE decoder layer (shared by `mtp.layers.0`).
    pub(super) unsafe fn run_eager_attention_moe_layer(
        &self,
        scratch: &mut Scratch<T>,
        x: &mut ScratchTensor<T, T>,
        residual: &mut ScratchTensor<T, T>,
        layer: &Layer<T>,
        start_pos: usize,
        store_kv: impl FnOnce(&Tensor<T>, &Tensor<T>) -> Result<AttentionView<T>>,
        exec: &ExecutionContext,
    ) -> Result<()> {
        let c = &self.local_config.text_config;
        let global = &self.config.text_config;
        let rows = x.shape()[0] as usize;
        let Mixer::Attention(w) = &layer.mixer else {
            anyhow::bail!("expected FullAttention layer for MTP");
        };

        let n = normalize(scratch, &**x, layer.input_norm.clone(), c.rms_norm_eps, exec)?;
        let qn = if w.q.is_fp8() || w.k.is_fp8() || w.v.is_fp8() {
            Some(quantize_input_1x128(scratch, &n, exec)?)
        } else {
            None
        };
        let qg = self.mixer_projection(
            scratch,
            &n,
            qn.as_ref(),
            w.q.clone(),
            global.num_attention_heads * GATED_QUERY_HEAD_DIM,
            exec,
        )?;
        let raw_k = self.mixer_projection(
            scratch,
            &n,
            qn.as_ref(),
            w.k.clone(),
            global.num_key_value_heads * ATTENTION_HEAD_DIM,
            exec,
        )?;
        let raw_v = self.mixer_projection(
            scratch,
            &n,
            qn.as_ref(),
            w.v.clone(),
            global.num_key_value_heads * ATTENTION_HEAD_DIM,
            exec,
        )?;
        drop(qn);

        let mut q =
            scratch.activation(&[rows, c.num_attention_heads * ATTENTION_HEAD_DIM], exec)?;
        {
            let out = retained_pointer(&mut q, exec)?;
            kernels::qk(
                out,
                &*qg,
                w.q_norm.clone(),
                self.frequencies.clone(),
                c.rms_norm_eps,
                start_pos as i32,
                c.num_attention_heads as i32,
                0,
            )
            .generics(vec![
                T::DTYPE.to_string(),
                ATTENTION_HEAD_DIM.to_string(),
                ROTARY_DIM.to_string(),
                "true".into(),
            ])
            .grid((rows as u32, c.num_attention_heads as u32, 1))
            .execute(exec)?;
        }
        let mut rotated_k =
            scratch.activation(&[rows, c.num_key_value_heads * ATTENTION_HEAD_DIM], exec)?;
        {
            let out = retained_pointer(&mut rotated_k, exec)?;
            kernels::qk(
                out,
                &*raw_k,
                w.k_norm.clone(),
                self.frequencies.clone(),
                c.rms_norm_eps,
                start_pos as i32,
                c.num_key_value_heads as i32,
                0,
            )
            .generics(vec![
                T::DTYPE.to_string(),
                ATTENTION_HEAD_DIM.to_string(),
                ROTARY_DIM.to_string(),
                "false".into(),
            ])
            .grid((rows as u32, c.num_key_value_heads as u32, 1))
            .execute(exec)?;
        }
        let cache = store_kv(&*rotated_k, &*raw_v)?;
        let mut attended =
            scratch.activation(&[rows, c.num_attention_heads * ATTENTION_HEAD_DIM], exec)?;
        kernels::gqa_attention(
            (&mut attended).partition([1, ATTENTION_HEAD_DIM]),
            &*q,
            cache.k,
            cache.v,
            &*qg,
            start_pos as i32,
            cache.table,
            cache.table_offset as i32,
        )
        .generics(vec![
            T::DTYPE.to_string(),
            ATTENTION_HEAD_DIM.to_string(),
            c.num_attention_heads.to_string(),
            c.num_key_value_heads.to_string(),
            cache.pooled.to_string(),
        ])
        .execute(exec)?;
        let mixed = self.mixer_output(scratch, &*attended, w.out.clone(), exec)?;
        add(residual, &**x, &*mixed, exec)?;

        self.run_eager_moe_block(scratch, x, residual, layer, exec)
    }

    /// Execute one packed multi-request MTP Full-Attention + MoE layer using
    /// per-request `MtpState` KV pointers (`mtp_kv_ptrs[2 * req + 0/1]`).
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_packed_mtp_attention_moe_layer(
        &self,
        scratch: &mut Scratch<T>,
        x: &mut ScratchTensor<T, T>,
        residual: &mut ScratchTensor<T, T>,
        layer: &Layer<T>,
        mtp_kv_ptrs: &Tensor<u64>,
        row_req: &Tensor<i32>,
        row_positions: &Tensor<i32>,
        exec: &ExecutionContext,
    ) -> Result<()> {
        let c = &self.local_config.text_config;
        let global = &self.config.text_config;
        let rows = x.shape()[0] as usize;
        let kv_width = c.num_key_value_heads * ATTENTION_HEAD_DIM;
        let Mixer::Attention(w) = &layer.mixer else {
            anyhow::bail!("expected FullAttention layer for packed MTP");
        };

        let n = normalize(scratch, &**x, layer.input_norm.clone(), c.rms_norm_eps, exec)?;
        let qn = if w.q.is_fp8() || w.k.is_fp8() || w.v.is_fp8() {
            Some(quantize_input_1x128(scratch, &n, exec)?)
        } else {
            None
        };
        let qg = self.mixer_projection(
            scratch,
            &n,
            qn.as_ref(),
            w.q.clone(),
            global.num_attention_heads * GATED_QUERY_HEAD_DIM,
            exec,
        )?;
        let raw_k = self.mixer_projection(
            scratch,
            &n,
            qn.as_ref(),
            w.k.clone(),
            global.num_key_value_heads * ATTENTION_HEAD_DIM,
            exec,
        )?;
        let raw_v = self.mixer_projection(
            scratch,
            &n,
            qn.as_ref(),
            w.v.clone(),
            global.num_key_value_heads * ATTENTION_HEAD_DIM,
            exec,
        )?;
        drop(qn);

        let mut q =
            scratch.activation(&[rows, c.num_attention_heads * ATTENTION_HEAD_DIM], exec)?;
        {
            let out = retained_pointer(&mut q, exec)?;
            kernels::qk_packed(
                out,
                &*qg,
                w.q_norm.clone(),
                self.frequencies.clone(),
                c.rms_norm_eps,
                row_positions,
                c.num_attention_heads as i32,
            )
            .generics(vec![
                T::DTYPE.to_string(),
                ATTENTION_HEAD_DIM.to_string(),
                ROTARY_DIM.to_string(),
                "true".into(),
            ])
            .grid((rows as u32, c.num_attention_heads as u32, 1))
            .execute(exec)?;
        }
        let mut rotated_k = scratch.activation(&[rows, kv_width], exec)?;
        {
            let out = retained_pointer(&mut rotated_k, exec)?;
            kernels::qk_packed(
                out,
                &*raw_k,
                w.k_norm.clone(),
                self.frequencies.clone(),
                c.rms_norm_eps,
                row_positions,
                c.num_key_value_heads as i32,
            )
            .generics(vec![
                T::DTYPE.to_string(),
                ATTENTION_HEAD_DIM.to_string(),
                ROTARY_DIM.to_string(),
                "false".into(),
            ])
            .grid((rows as u32, c.num_key_value_heads as u32, 1))
            .execute(exec)?;
        }
        kernels::cache_store_mtp_packed(mtp_kv_ptrs, &*rotated_k, &*raw_v, row_req, row_positions)
            .generics(vec![T::DTYPE.to_string(), ATTENTION_HEAD_DIM.to_string()])
            .grid((rows as u32, c.num_key_value_heads as u32, 1))
            .execute(exec)?;
        let mut attended =
            scratch.activation(&[rows, c.num_attention_heads * ATTENTION_HEAD_DIM], exec)?;
        kernels::gqa_attention_mtp_packed(
            (&mut attended).partition([1, ATTENTION_HEAD_DIM]),
            &*q,
            mtp_kv_ptrs,
            kv_width as i32,
            &*qg,
            row_req,
            row_positions,
        )
        .generics(vec![
            T::DTYPE.to_string(),
            ATTENTION_HEAD_DIM.to_string(),
            c.num_attention_heads.to_string(),
            c.num_key_value_heads.to_string(),
            "32".into(),
        ])
        .execute(exec)?;
        let mixed = self.mixer_output(scratch, &*attended, w.out.clone(), exec)?;
        add(residual, &**x, &*mixed, exec)?;

        // MoE block (identical to single-request eager layer).
        self.run_eager_moe_block(scratch, x, residual, layer, exec)
    }

    unsafe fn run_eager_moe_block(
        &self,
        scratch: &mut Scratch<T>,
        x: &mut ScratchTensor<T, T>,
        residual: &mut ScratchTensor<T, T>,
        layer: &Layer<T>,
        exec: &ExecutionContext,
    ) -> Result<()> {
        let c = &self.local_config.text_config;
        let rows = x.shape()[0] as usize;
        let h = c.hidden_size;
        let n = normalize(
            scratch,
            &**residual,
            layer.post_norm.clone(),
            c.rms_norm_eps,
            exec,
        )?;
        let top = c.num_experts_per_tok;
        let i = c.moe_intermediate_size;
        let qn_moe = if layer.gate_up.is_fp8()
            || layer.shared_gate.is_fp8()
            || layer.shared_up.is_fp8()
        {
            Some(quantize_input_1x128(scratch, &n, exec)?)
        } else {
            None
        };
        let logits = linear(scratch, &*n, layer.router.clone(), exec)?;
        let mut selected = scratch.integer(&[rows, top], exec)?;
        let mut scores = scratch.activation(&[rows, top], exec)?;
        kernels::route(
            (&mut selected).partition([1, top]),
            (&mut scores).partition([1, top]),
            &*logits,
        )
        .generics(vec![
            T::DTYPE.to_string(),
            c.num_experts.to_string(),
            top.to_string(),
        ])
        .grid((rows as u32, 1, 1))
        .execute(exec)?;
        let grouped_plan = if rows > 1
            && T::DTYPE == bf16::DTYPE
            && layer.gate_up.dense().is_some()
            && layer.down.dense().is_some()
        {
            Some(build_grouped_moe_plan(
                scratch,
                &selected,
                c.num_experts,
                exec,
            )?)
        } else {
            None
        };
        let mut gu = scratch.activation(&[rows * top, 2 * i], exec)?;
        if let (Some(plan), Some(dense_w)) = (grouped_plan.as_ref(), layer.gate_up.dense()) {
            expert_project_grouped(
                &mut gu,
                &n,
                dense_w.clone(),
                plan,
                top,
                self.expert_offset(),
                exec,
            )?;
        } else {
            expert_project(
                scratch,
                &mut gu,
                &n,
                qn_moe.as_ref(),
                layer.gate_up.clone(),
                &selected,
                top,
                self.expert_offset(),
                exec,
            )?;
        }
        let mut activated = scratch.activation(&[rows * top, i], exec)?;
        kernels::expert_swiglu((&mut activated).partition([1, POINTWISE_COLUMNS]), &*gu)
            .generics(vec![T::DTYPE.to_string(), i.to_string()])
            .execute(exec)?;
        let mut routed = scratch.activation(&[rows * top, h], exec)?;
        if let (Some(plan), Some(dense_w)) = (grouped_plan.as_ref(), layer.down.dense()) {
            expert_project_grouped(
                &mut routed,
                &activated,
                dense_w.clone(),
                plan,
                1,
                self.expert_offset(),
                exec,
            )?;
        } else {
            expert_project(
                scratch,
                &mut routed,
                &activated,
                None,
                layer.down.clone(),
                &selected,
                1,
                self.expert_offset(),
                exec,
            )?;
        }
        if self.partition.ep_size > 1 {
            self.expert_collective.as_ref().unwrap().all_reduce(
                self.partition.expert_rank(),
                &mut routed,
                exec,
            )?;
        }
        let mut shared_act =
            scratch.activation(&[rows, c.shared_expert_intermediate_size], exec)?;
        if let (true, Some(sg), Some(su)) = (
            T::DTYPE == bf16::DTYPE,
            layer.shared_gate.dense(),
            layer.shared_up.dense(),
        ) {
            if rows == 1 {
                kernels::shared_gate_up_vector(
                    (&mut shared_act).partition([1, 4]),
                    &*n,
                    sg.clone(),
                    su.clone(),
                )
                .generics(vec![T::DTYPE.to_string(), h.to_string()])
                .execute(exec)?;
            } else {
                kernels::shared_gate_up_mma(
                    (&mut shared_act).partition([LINEAR_TILE_ROWS, LINEAR_TILE_COLUMNS]),
                    &*n,
                    sg.clone(),
                    su.clone(),
                )
                .generics(vec![
                    T::DTYPE.to_string(),
                    h.to_string(),
                    LINEAR_TILE_ROWS.to_string(),
                    LINEAR_TILE_COLUMNS.to_string(),
                    LINEAR_TILE_REDUCTION.to_string(),
                ])
                .execute(exec)?;
            }
        } else {
            let gate = linear_with_prequant(
                scratch,
                &n,
                qn_moe.as_ref(),
                layer.shared_gate.clone(),
                exec,
            )?;
            let up = linear_with_prequant(
                scratch,
                &n,
                qn_moe.as_ref(),
                layer.shared_up.clone(),
                exec,
            )?;
            shared::swiglu(
                (&mut shared_act).partition([1, SHARED_POINTWISE_COLUMNS]),
                &*gate,
                &*up,
            )
            .generics(vec![T::DTYPE.to_string()])
            .execute(exec)?;
        }
        let shared_out = linear(scratch, &*shared_act, layer.shared_down.clone(), exec)?;
        let shared_gate = linear(scratch, &*n, layer.shared_router.clone(), exec)?;
        drop(qn_moe);
        let mut merged = scratch.activation(&[rows, h], exec)?;
        kernels::moe_merge(
            (&mut merged).partition([1, POINTWISE_COLUMNS]),
            &*routed,
            &*scores,
            &*shared_out,
            &*shared_gate,
        )
        .generics(vec![T::DTYPE.to_string(), top.to_string()])
        .execute(exec)?;
        add(x, &**residual, &*merged, exec)?;
        Ok(())
    }

    /// Packed multi-request 40-layer forward over `B >= 1` ragged pooled sessions.
    ///
    /// - Shares every dense projection, MoE expert GEMM, RMSNorm, LM head, and
    ///   argmax across all `total_rows = sum_b len_b` tokens in one GPU pass.
    /// - When `gdn_snapshots` is `None`: updates each request's live GDN state in place.
    /// - When `gdn_snapshots` is `Some`: runs non-destructive `VERIFY = true` GDN kernels
    ///   writing per-step states into each request's `GdnVerifySnapshots`.
    pub(super) unsafe fn compute_packed(
        &self,
        ids: &Tensor<u32>,
        views: &mut [Qwen3_5ExecutionView<'_, T>],
        mut gdn_snapshots: Option<&mut [&mut GdnVerifySnapshots<T>]>,
        head_mode: HeadMode,
        exec: &ExecutionContext,
    ) -> Result<(Tensor<f32>, Tensor<i32>, Option<Tensor<T>>)> {
        let _range = ScopedRange::new(c"qwen3_5.compute_packed");
        let b = views.len();
        let rows = ids.shape()[0] as usize;
        ensure!(b > 0 && rows > 0, "packed batch must be non-empty");
        let is_verify = gdn_snapshots.is_some();
        if let Some(snaps) = gdn_snapshots.as_ref() {
            ensure!(
                snaps.len() == b,
                "GDN snapshot slice length {} differs from batch size {b}",
                snaps.len()
            );
        }

        let tag = (((head_mode as u32) + 4) << 16) | (b as u32);
        let mut scratch = self.workspaces.acquire_tagged(rows, tag, exec)?;
        scratch.retain(exec)?;
        scratch.reset();

        // Build per-request offsets and per-row position / slot-table metadata.
        let mut req_offsets = Vec::with_capacity(b + 1);
        let mut last_row_indices = Vec::with_capacity(b);
        let mut row_positions = Vec::with_capacity(rows);
        let mut row_table_offsets = Vec::with_capacity(rows);
        let mut cursor = 0usize;
        for view in views.iter() {
            let len = view.len();
            let start_pos = view.start_pos();
            req_offsets.push(cursor as i32);
            for offset in 0..len {
                row_positions.push((start_pos + offset) as i32);
            }
            cursor += len;
            last_row_indices.push((cursor - 1) as i32);
        }
        ensure!(
            cursor == rows,
            "packed token count {rows} differs from sum of view lengths {cursor}"
        );
        req_offsets.push(cursor as i32);

        // Collect all Delta live/snapshot pointers and shared pooled Attention backing buffers.
        let num_delta = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Delta(_)))
            .count();
        let mut delta_live_ptrs = Vec::with_capacity(num_delta * b * 2);
        let mut delta_snap_ptrs = if is_verify {
            Vec::with_capacity(num_delta * b * 2)
        } else {
            Vec::new()
        };
        let mut attn_backing: Vec<(Arc<Tensor<T>>, Arc<Tensor<T>>, DevicePointer<i32>)> =
            Vec::new();
        let mut first_attn_table_offsets = Vec::with_capacity(b);

        let mut delta_idx = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Delta(_) => {
                    for (req_idx, view) in views.iter_mut().enumerate() {
                        let d = view.delta(layer_idx)?;
                        ensure!(
                            d.conv.cu_deviceptr() % 16 == 0
                                && d.recurrent.cu_deviceptr() % 16 == 0,
                            "packed GDN live state must be 16-byte aligned"
                        );
                        delta_live_ptrs.push(d.conv.cu_deviceptr());
                        delta_live_ptrs.push(d.recurrent.cu_deviceptr());
                        if let Some(snaps) = gdn_snapshots.as_deref_mut() {
                            let sp = snaps[req_idx].layer_ptrs(delta_idx, view.len(), exec)?;
                            ensure!(
                                sp.conv.cu_deviceptr() % 16 == 0
                                    && sp.recurrent.cu_deviceptr() % 16 == 0,
                                "packed GDN snapshot state must be 16-byte aligned"
                            );
                            delta_snap_ptrs.push(sp.conv.cu_deviceptr());
                            delta_snap_ptrs.push(sp.recurrent.cu_deviceptr());
                        }
                    }
                    delta_idx += 1;
                }
                Mixer::Attention(_) => {
                    let mut layer_kv: Option<(
                        Arc<Tensor<T>>,
                        Arc<Tensor<T>>,
                        DevicePointer<i32>,
                    )> = None;
                    for (req_idx, view) in views.iter_mut().enumerate() {
                        let info = view.pooled_attention_info(layer_idx)?;
                        if attn_backing.is_empty() {
                            first_attn_table_offsets.push(info.table_offset);
                        } else {
                            ensure!(
                                first_attn_table_offsets[req_idx] == info.table_offset,
                                "request {req_idx} slot-table offset mismatch across layers"
                            );
                        }
                        if let Some((ref k0, ref v0, t0)) = layer_kv {
                            ensure!(
                                Arc::ptr_eq(k0, &info.k)
                                    && Arc::ptr_eq(v0, &info.v)
                                    && t0.cu_deviceptr() == info.table.cu_deviceptr(),
                                "packed batch requests must share one KVPool"
                            );
                        } else {
                            layer_kv = Some((info.k, info.v, info.table));
                        }
                    }
                    attn_backing.push(layer_kv.unwrap());
                }
            }
        }
        for (req_idx, view) in views.iter().enumerate() {
            let t_off = first_attn_table_offsets
                .get(req_idx)
                .copied()
                .unwrap_or(0) as i32;
            for _ in 0..view.len() {
                row_table_offsets.push(t_off);
            }
        }

        let req_offsets_t = self.i32_uploads.upload_iter(req_offsets, exec)?;
        let last_row_indices_t = self.i32_uploads.upload_iter(last_row_indices, exec)?;
        let row_positions_t = self.i32_uploads.upload_iter(row_positions, exec)?;
        let row_table_offsets_t = self.i32_uploads.upload_iter(row_table_offsets, exec)?;
        let delta_live_t = self.u64_uploads.upload_iter(delta_live_ptrs, exec)?;
        let delta_snap_t = if is_verify {
            self.u64_uploads.upload_iter(delta_snap_ptrs, exec)?
        } else {
            delta_live_t.clone()
        };

        self.compute_packed_core(
            ids,
            &*req_offsets_t,
            &*last_row_indices_t,
            &*row_positions_t,
            &*row_table_offsets_t,
            &*delta_live_t,
            &*delta_snap_t,
            &attn_backing,
            b,
            is_verify,
            head_mode,
            &mut scratch,
            exec,
        )
    }

    /// Capture or reuse a fixed-shape packed CUDA Graph for `B > 1` uniform-width steps
    /// (both `K = 0` packed decode with `rows == B` and `K >= 1` packed verify with `rows == B * M`).
    pub(super) fn prepare_packed_graph(
        &self,
        first_kv: &crate::runner::kv_pool::KVContext<Qwen3_5StatePool<T>>,
        batch_size: usize,
        rows: usize,
        head_mode: HeadMode,
        is_verify: bool,
    ) -> Result<Option<Arc<PackedGraph<T>>>> {
        let Some(graphs) = &self.packed_graphs else {
            return Ok(None);
        };
        if batch_size <= 1
            || rows < batch_size
            || rows % batch_size != 0
            || first_kv.ready_len() == 0
            || self.partition.size > 1
            || self.partition.ep_size > 1
        {
            return Ok(None);
        }
        let num_attn = self
            .config
            .text_config
            .layer_types
            .iter()
            .filter(|&&kind| kind == Qwen3_5LayerType::FullAttention)
            .count();
        ensure!(num_attn > 0, "packed graph requires at least one FullAttention layer");
        let view0 = first_kv.read_view(0)?;
        // SAFETY: retain pool backing storage only; each replay grants live write views.
        let table = unsafe { view0.tensors().2.clone() };
        let key = PackedGraphKey {
            pool_key: Arc::as_ptr(&table) as usize,
            batch_size,
            rows,
            head_mode: head_mode as u8,
            is_verify,
        };
        Ok(Some(graphs.acquire(key, || {
            let _capture = ScopedRange::new(c"qwen3_5.packed.graph_capture");
            let mut layers = Vec::with_capacity(num_attn);
            for index in 0..num_attn {
                let view = first_kv.read_view(index)?;
                let (k, v, _) = unsafe { view.tensors() };
                layers.push((k.clone(), v.clone()));
            }
            let cache = GraphCacheStorage { layers, table };
            let c = &self.local_config.text_config;
            ensure!(
                cache.table.context().cu_ctx() == self.embedding.context().cu_ctx()
                    && cache.layers.iter().all(|(k, v)| k.shape() == v.shape()
                        && k.shape()[1] as usize == c.num_key_value_heads * ATTENTION_HEAD_DIM),
                "packed graph KV geometry or CUDA context mismatch"
            );
            let num_delta = self
                .layers
                .iter()
                .filter(|l| matches!(l.mixer, Mixer::Delta(_)))
                .count();
            let steps_per_req = rows / batch_size;
            let conv_channels = c.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
                + c.linear_num_value_heads * GDN_VALUE_HEAD_DIM;
            let stream = self.embedding.context().new_stream()?;
            let tag = (((head_mode as u32) + 8) << 16) | (batch_size as u32);
            let (data, warm, mut scratch, _warm_holders) = with_context(|exec| {
                value((|| -> Result<_> {
                    unsafe {
                        let mut warm_live_ptrs = Vec::with_capacity(num_delta * batch_size * 2);
                        let mut warm_snap_ptrs = Vec::with_capacity(num_delta * batch_size * 2);
                        let mut warm_conv = Vec::with_capacity(num_delta);
                        let mut warm_rec = Vec::with_capacity(num_delta);
                        let mut warm_snap_conv = Vec::new();
                        let mut warm_snap_rec = Vec::new();
                        for _ in 0..num_delta {
                            let cv = api::zeros::<T>(&[CONV_HISTORY_LEN, conv_channels])
                                .execute(exec)?;
                            let st = api::zeros::<f32>(&[
                                c.linear_num_value_heads * GDN_KEY_HEAD_DIM,
                                GDN_VALUE_HEAD_DIM,
                            ])
                            .execute(exec)?;
                            let cv_ptr = cv.device_pointer().cu_deviceptr();
                            let st_ptr = st.device_pointer().cu_deviceptr();
                            for _ in 0..batch_size {
                                warm_live_ptrs.push(cv_ptr);
                                warm_live_ptrs.push(st_ptr);
                            }
                            warm_conv.push(cv);
                            warm_rec.push(st);
                            if is_verify {
                                let scv = api::zeros::<T>(&[
                                    steps_per_req * CONV_HISTORY_LEN,
                                    conv_channels,
                                ])
                                .execute(exec)?;
                                let sst = api::zeros::<f32>(&[
                                    steps_per_req * c.linear_num_value_heads * GDN_KEY_HEAD_DIM,
                                    GDN_VALUE_HEAD_DIM,
                                ])
                                .execute(exec)?;
                                let scv_ptr = scv.device_pointer().cu_deviceptr();
                                let sst_ptr = sst.device_pointer().cu_deviceptr();
                                for _ in 0..batch_size {
                                    warm_snap_ptrs.push(scv_ptr);
                                    warm_snap_ptrs.push(sst_ptr);
                                }
                                warm_snap_conv.push(scv);
                                warm_snap_rec.push(sst);
                            }
                        }
                        if !is_verify {
                            warm_snap_ptrs.push(0);
                        }
                        let mut warm_req_offsets = Vec::with_capacity(batch_size + 1);
                        let mut warm_last_rows = Vec::with_capacity(batch_size);
                        let mut warm_positions = Vec::with_capacity(rows);
                        for b_idx in 0..batch_size {
                            warm_req_offsets.push((b_idx * steps_per_req) as i32);
                            for s in 0..steps_per_req {
                                warm_positions.push(s as i32);
                            }
                            warm_last_rows.push(((b_idx + 1) * steps_per_req - 1) as i32);
                        }
                        warm_req_offsets.push(rows as i32);
                        let kv_shape: Vec<usize> = cache.layers[0]
                            .0
                            .shape()
                            .iter()
                            .map(|&n| n as usize)
                            .collect();
                        let wk = Arc::new(api::zeros::<T>(&kv_shape).execute(exec)?);
                        let wv = Arc::new(api::zeros::<T>(&kv_shape).execute(exec)?);
                        let table_shape: Vec<usize> =
                            cache.table.shape().iter().map(|&n| n as usize).collect();
                        let warm_table = Arc::new(api::zeros::<i32>(&table_shape).execute(exec)?);
                        let warm = PackedGraphData {
                            ids: api::copy_host_vec_to_device(&Arc::new(vec![1u32; rows]))
                                .execute(exec)?,
                            req_offsets: api::copy_host_vec_to_device(&Arc::new(
                                warm_req_offsets.clone(),
                            ))
                            .execute(exec)?,
                            last_row_indices: api::copy_host_vec_to_device(&Arc::new(
                                warm_last_rows.clone(),
                            ))
                            .execute(exec)?,
                            row_positions: api::copy_host_vec_to_device(&Arc::new(
                                warm_positions.clone(),
                            ))
                            .execute(exec)?,
                            row_table_offsets: api::zeros::<i32>(&[rows]).execute(exec)?,
                            delta_live_ptrs: api::copy_host_vec_to_device(&Arc::new(
                                warm_live_ptrs.clone(),
                            ))
                            .execute(exec)?,
                            delta_snap_ptrs: api::copy_host_vec_to_device(&Arc::new(
                                warm_snap_ptrs.clone(),
                            ))
                            .execute(exec)?,
                            cache: GraphCacheStorage {
                                layers: (0..num_attn).map(|_| (wk.clone(), wv.clone())).collect(),
                                table: warm_table,
                            },
                        };
                        let data = PackedGraphData {
                            ids: api::zeros::<u32>(&[rows]).execute(exec)?,
                            req_offsets: api::copy_host_vec_to_device(&Arc::new(warm_req_offsets))
                                .execute(exec)?,
                            last_row_indices: api::copy_host_vec_to_device(&Arc::new(
                                warm_last_rows,
                            ))
                            .execute(exec)?,
                            row_positions: api::copy_host_vec_to_device(&Arc::new(warm_positions))
                                .execute(exec)?,
                            row_table_offsets: api::zeros::<i32>(&[rows]).execute(exec)?,
                            delta_live_ptrs: api::copy_host_vec_to_device(&Arc::new(
                                warm_live_ptrs,
                            ))
                            .execute(exec)?,
                            delta_snap_ptrs: api::copy_host_vec_to_device(&Arc::new(
                                warm_snap_ptrs,
                            ))
                            .execute(exec)?,
                            cache,
                        };
                        let scratch = self.workspaces.acquire_tagged(rows, tag, exec)?;
                        Ok((
                            data,
                            warm,
                            scratch,
                            (warm_conv, warm_rec, warm_snap_conv, warm_snap_rec),
                        ))
                    }
                })())
            })
            .sync_on(&stream)??;

            let warm_attn: Vec<(Arc<Tensor<T>>, Arc<Tensor<T>>, DevicePointer<i32>)> = warm
                .cache
                .layers
                .iter()
                .map(|(k, v)| (k.clone(), v.clone(), warm.cache.table.device_pointer()))
                .collect();
            with_context(|exec| {
                value((|| -> Result<_> {
                    unsafe {
                        scratch.retain(exec)?;
                        scratch.reset();
                        self.compute_packed_core(
                            &warm.ids,
                            &warm.req_offsets,
                            &warm.last_row_indices,
                            &warm.row_positions,
                            &warm.row_table_offsets,
                            &warm.delta_live_ptrs,
                            if is_verify {
                                &warm.delta_snap_ptrs
                            } else {
                                &warm.delta_live_ptrs
                            },
                            &warm_attn,
                            batch_size,
                            is_verify,
                            head_mode,
                            &mut scratch,
                            exec,
                        )
                    }
                })())
            })
            .sync_on(&stream)??;

            let real_attn: Vec<(Arc<Tensor<T>>, Arc<Tensor<T>>, DevicePointer<i32>)> = data
                .cache
                .layers
                .iter()
                .map(|(k, v)| (k.clone(), v.clone(), data.cache.table.device_pointer()))
                .collect();
            let mut graph = cuda_async::cuda_graph::CudaGraph::capture(
                stream.clone(),
                with_context(|exec| {
                    value((|| -> Result<_> {
                        unsafe {
                            scratch.retain(exec)?;
                            scratch.reset();
                            self.compute_packed_core(
                                &data.ids,
                                &data.req_offsets,
                                &data.last_row_indices,
                                &data.row_positions,
                                &data.row_table_offsets,
                                &data.delta_live_ptrs,
                                if is_verify {
                                    &data.delta_snap_ptrs
                                } else {
                                    &data.delta_live_ptrs
                                },
                                &real_attn,
                                batch_size,
                                is_verify,
                                head_mode,
                                &mut scratch,
                                exec,
                            )
                        }
                    })())
                }),
            )?;
            let (_logits, token, hidden) = graph.take_output().expect("captured packed output")?;
            let token = unsafe { token.into_shared_alias() };
            let hidden = hidden.map(|h| unsafe { h.into_shared_alias() });
            let ctx = self.embedding.context();
            Ok(PackedGraph {
                key,
                host_ids: cutile::cuda_core::PinnedHostBuffer::zeroed(ctx, data.ids.size())?,
                host_req_offsets: cutile::cuda_core::PinnedHostBuffer::zeroed(
                    ctx,
                    data.req_offsets.size(),
                )?,
                host_last_row_indices: cutile::cuda_core::PinnedHostBuffer::zeroed(
                    ctx,
                    data.last_row_indices.size(),
                )?,
                host_row_positions: cutile::cuda_core::PinnedHostBuffer::zeroed(
                    ctx,
                    data.row_positions.size(),
                )?,
                host_row_table_offsets: cutile::cuda_core::PinnedHostBuffer::zeroed(
                    ctx,
                    data.row_table_offsets.size(),
                )?,
                host_delta_live_ptrs: cutile::cuda_core::PinnedHostBuffer::zeroed(
                    ctx,
                    data.delta_live_ptrs.size(),
                )?,
                host_delta_snap_ptrs: cutile::cuda_core::PinnedHostBuffer::zeroed(
                    ctx,
                    data.delta_snap_ptrs.size(),
                )?,
                data,
                graph,
                token,
                hidden,
            })
        })?))
    }

    /// Replay a captured `PackedGraph<T>` with live request views and optional GDN snapshots.
    pub(super) unsafe fn replay_packed_graph(
        &self,
        graph: &Arc<PackedGraph<T>>,
        ids_host: &[u32],
        views: &mut [Qwen3_5ExecutionView<'_, T>],
        mut gdn_snapshots: Option<&mut [&mut GdnVerifySnapshots<T>]>,
        exec: &ExecutionContext,
    ) -> Result<(Arc<Tensor<i32>>, Option<Arc<Tensor<T>>>)> {
        let _range = ScopedRange::new(c"qwen3_5.packed.graph_replay");
        let b = views.len();
        let rows = ids_host.len();
        let is_verify = gdn_snapshots.is_some();
        ensure!(
            b == graph.key.batch_size
                && rows == graph.key.rows
                && is_verify == graph.key.is_verify,
            "packed graph replay shape mismatch"
        );
        let mut req_offsets = Vec::with_capacity(b + 1);
        let mut last_row_indices = Vec::with_capacity(b);
        let mut row_positions = Vec::with_capacity(rows);
        let mut row_table_offsets = Vec::with_capacity(rows);
        let mut cursor = 0usize;
        for view in views.iter() {
            let len = view.len();
            let start_pos = view.start_pos();
            req_offsets.push(cursor as i32);
            for offset in 0..len {
                row_positions.push((start_pos + offset) as i32);
            }
            cursor += len;
            last_row_indices.push((cursor - 1) as i32);
        }
        req_offsets.push(cursor as i32);

        let num_delta = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Delta(_)))
            .count();
        let mut delta_live_ptrs = Vec::with_capacity(num_delta * b * 2);
        let mut delta_snap_ptrs = if is_verify {
            Vec::with_capacity(num_delta * b * 2)
        } else {
            vec![0u64]
        };
        let mut first_attn_table_offsets = Vec::with_capacity(b);
        let mut seen_attn = false;
        let mut delta_idx = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Delta(_) => {
                    for (req_idx, view) in views.iter_mut().enumerate() {
                        let d = view.delta(layer_idx)?;
                        delta_live_ptrs.push(d.conv.cu_deviceptr());
                        delta_live_ptrs.push(d.recurrent.cu_deviceptr());
                        if let Some(snaps) = gdn_snapshots.as_deref_mut() {
                            let sp = snaps[req_idx].layer_ptrs(delta_idx, view.len(), exec)?;
                            delta_snap_ptrs.push(sp.conv.cu_deviceptr());
                            delta_snap_ptrs.push(sp.recurrent.cu_deviceptr());
                        }
                    }
                    delta_idx += 1;
                }
                Mixer::Attention(_) => {
                    for view in views.iter_mut() {
                        let info = view.pooled_attention_info(layer_idx)?;
                        if !seen_attn {
                            first_attn_table_offsets.push(info.table_offset);
                        }
                    }
                    seen_attn = true;
                }
            }
        }
        for (req_idx, view) in views.iter().enumerate() {
            let t_off = first_attn_table_offsets
                .get(req_idx)
                .copied()
                .unwrap_or(0) as i32;
            for _ in 0..view.len() {
                row_table_offsets.push(t_off);
            }
        }

        graph.replay(
            ids_host,
            &req_offsets,
            &last_row_indices,
            &row_positions,
            &row_table_offsets,
            &delta_live_ptrs,
            &delta_snap_ptrs,
            exec,
        )?;
        self.packed_graphs.as_ref().unwrap().replayed();
        Ok((graph.token.clone(), graph.hidden.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn compute_packed_core(
        &self,
        ids: &Tensor<u32>,
        req_offsets_t: &Tensor<i32>,
        last_row_indices_t: &Tensor<i32>,
        row_positions_t: &Tensor<i32>,
        row_table_offsets_t: &Tensor<i32>,
        delta_live_t: &Tensor<u64>,
        delta_snap_t: &Tensor<u64>,
        attn_backing: &[(Arc<Tensor<T>>, Arc<Tensor<T>>, DevicePointer<i32>)],
        b: usize,
        is_verify: bool,
        head_mode: HeadMode,
        scratch: &mut Scratch<T>,
        exec: &ExecutionContext,
    ) -> Result<(Tensor<f32>, Tensor<i32>, Option<Tensor<T>>)> {
        let c = &self.local_config.text_config;
        let global = &self.config.text_config;
        let rows = ids.shape()[0] as usize;
        let h = c.hidden_size;

        let mut x = scratch.activation(&[rows, h], exec)?;
        {
            let _range = ScopedRange::new(c"qwen3_5.embedding");
            shared::embedding(
                (&mut x).partition([1, SHARED_POINTWISE_COLUMNS]),
                ids,
                self.embedding.clone(),
            )
            .generics(vec![T::DTYPE.to_string()])
            .execute(exec)?;
        }
        let mut residual = scratch.activation(&[rows, h], exec)?;
        let mut cur_delta = 0usize;
        let mut cur_attn = 0usize;
        for (index, layer) in self.layers.iter().enumerate() {
            let _layer = ScopedRange::new(&self.layer_ranges[index]);
            scratch.layer(matches!(layer.mixer, Mixer::Delta(_)));
            let n = normalize(scratch, &*x, layer.input_norm.clone(), c.rms_norm_eps, exec)?;
            let mixed = match &layer.mixer {
                Mixer::Delta(w) => {
                    let _mixer = ScopedRange::new(c"qwen3_5.mixer.delta.packed");
                    let layer_base = (cur_delta * b * 2) as i32;
                    cur_delta += 1;
                    let qn = if w.qkv.is_fp8() || w.z.is_fp8() {
                        Some(quantize_input_1x128(scratch, &n, exec)?)
                    } else {
                        None
                    };
                    let qkv = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.qkv.clone(),
                        global.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
                            + global.linear_num_value_heads * GDN_VALUE_HEAD_DIM,
                        exec,
                    )?;
                    let mut convolved =
                        scratch.activation(&[rows, qkv.shape()[1] as usize], exec)?;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.delta.conv_packed");
                        let out = retained_pointer(&mut convolved, exec)?;
                        let generics = vec![
                            T::DTYPE.to_string(),
                            qkv.shape()[1].to_string(),
                            is_verify.to_string(),
                        ];
                        let grid = (
                            b as u32,
                            (qkv.shape()[1] as usize / POINTWISE_COLUMNS) as u32,
                            1,
                        );
                        kernels::conv_packed(
                            out,
                            delta_live_t,
                            delta_snap_t,
                            layer_base,
                            req_offsets_t,
                            &*qkv,
                            w.conv.clone(),
                        )
                        .generics(generics)
                        .grid(grid)
                        .execute(exec)?;
                    }
                    let vh = c.linear_num_value_heads;
                    let ab = linear_mma(scratch, &n, w.ab.clone(), exec)?;
                    let a = ab.slice(&[0..rows, 0..vh])?;
                    let b_proj = ab.slice(&[0..rows, vh..2 * vh])?;
                    let z = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.z.clone(),
                        global.linear_num_value_heads * GDN_VALUE_HEAD_DIM,
                        exec,
                    )?;
                    drop(qn);
                    let mut core = scratch.activation(&[rows, vh * GDN_VALUE_HEAD_DIM], exec)?;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.delta.recurrence_packed");
                        let out = retained_pointer(&mut core, exec)?;
                        let generics = vec![
                            T::DTYPE.to_string(),
                            c.linear_num_key_heads.to_string(),
                            vh.to_string(),
                            GDN_KEY_HEAD_DIM.to_string(),
                            GDN_VALUE_HEAD_DIM.to_string(),
                            is_verify.to_string(),
                        ];
                        let grid = (
                            (b * vh) as u32,
                            (GDN_VALUE_HEAD_DIM / DELTA_VALUE_COLUMNS) as u32,
                            1,
                        );
                        kernels::delta_packed(
                            out,
                            delta_live_t,
                            delta_snap_t,
                            layer_base,
                            req_offsets_t,
                            &*convolved,
                            &a,
                            &b_proj,
                            w.a_log.clone(),
                            w.dt.clone(),
                        )
                        .generics(generics)
                        .grid(grid)
                        .execute(exec)?;
                    }
                    let core = core.reshape(&[rows * vh, GDN_VALUE_HEAD_DIM])?;
                    let z = z.reshape(&[rows * vh, GDN_VALUE_HEAD_DIM])?;
                    let mut gated = scratch.activation(&[rows * vh, GDN_VALUE_HEAD_DIM], exec)?;
                    {
                        let _range = ScopedRange::new(c"qwen3_5.delta.gated_norm");
                        kernels::gated_norm(
                            (&mut gated).partition([1, GDN_VALUE_HEAD_DIM]),
                            &*core,
                            &*z,
                            w.norm.clone(),
                            c.rms_norm_eps,
                        )
                        .generics(vec![T::DTYPE.to_string(), GDN_VALUE_HEAD_DIM.to_string()])
                        .execute(exec)?;
                    }
                    self.mixer_output(
                        scratch,
                        &*gated.reshape(&[rows, vh * GDN_VALUE_HEAD_DIM])?,
                        w.out.clone(),
                        exec,
                    )?
                }
                Mixer::Attention(w) => {
                    let _mixer = ScopedRange::new(c"qwen3_5.mixer.gqa.packed");
                    let (ref cache_k, ref cache_v, table_ptr) = attn_backing[cur_attn];
                    cur_attn += 1;
                    let qn = if w.q.is_fp8() || w.k.is_fp8() || w.v.is_fp8() {
                        Some(quantize_input_1x128(scratch, &n, exec)?)
                    } else {
                        None
                    };
                    let qg = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.q.clone(),
                        global.num_attention_heads * GATED_QUERY_HEAD_DIM,
                        exec,
                    )?;
                    let raw_k = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.k.clone(),
                        global.num_key_value_heads * ATTENTION_HEAD_DIM,
                        exec,
                    )?;
                    let raw_v = self.mixer_projection(
                        scratch,
                        &n,
                        qn.as_ref(),
                        w.v.clone(),
                        global.num_key_value_heads * ATTENTION_HEAD_DIM,
                        exec,
                    )?;
                    drop(qn);
                    let mut q = scratch
                        .activation(&[rows, c.num_attention_heads * ATTENTION_HEAD_DIM], exec)?;
                    {
                        let out = retained_pointer(&mut q, exec)?;
                        kernels::qk_packed(
                            out,
                            &*qg,
                            w.q_norm.clone(),
                            self.frequencies.clone(),
                            c.rms_norm_eps,
                            row_positions_t,
                            c.num_attention_heads as i32,
                        )
                        .generics(vec![
                            T::DTYPE.to_string(),
                            ATTENTION_HEAD_DIM.to_string(),
                            ROTARY_DIM.to_string(),
                            "true".into(),
                        ])
                        .grid((rows as u32, c.num_attention_heads as u32, 1))
                        .execute(exec)?;
                    }
                    let mut rotated_k = scratch
                        .activation(&[rows, c.num_key_value_heads * ATTENTION_HEAD_DIM], exec)?;
                    {
                        let out = retained_pointer(&mut rotated_k, exec)?;
                        kernels::qk_packed(
                            out,
                            &*raw_k,
                            w.k_norm.clone(),
                            self.frequencies.clone(),
                            c.rms_norm_eps,
                            row_positions_t,
                            c.num_key_value_heads as i32,
                        )
                        .generics(vec![
                            T::DTYPE.to_string(),
                            ATTENTION_HEAD_DIM.to_string(),
                            ROTARY_DIM.to_string(),
                            "false".into(),
                        ])
                        .grid((rows as u32, c.num_key_value_heads as u32, 1))
                        .execute(exec)?;
                    }
                    kernels::cache_store_pooled_packed(
                        cache_k.device_pointer(),
                        cache_v.device_pointer(),
                        &*rotated_k,
                        &*raw_v,
                        table_ptr,
                        row_table_offsets_t,
                        row_positions_t,
                    )
                    .generics(vec![T::DTYPE.to_string(), ATTENTION_HEAD_DIM.to_string()])
                    .grid((rows as u32, c.num_key_value_heads as u32, 1))
                    .execute(exec)?;
                    let mut attended = scratch
                        .activation(&[rows, c.num_attention_heads * ATTENTION_HEAD_DIM], exec)?;
                    kernels::gqa_attention_pooled_packed(
                        (&mut attended).partition([1, ATTENTION_HEAD_DIM]),
                        &*q,
                        cache_k.clone(),
                        cache_v.clone(),
                        &*qg,
                        table_ptr,
                        row_table_offsets_t,
                        row_positions_t,
                    )
                    .generics(vec![
                        T::DTYPE.to_string(),
                        ATTENTION_HEAD_DIM.to_string(),
                        c.num_attention_heads.to_string(),
                        c.num_key_value_heads.to_string(),
                    ])
                    .execute(exec)?;
                    self.mixer_output(scratch, &*attended, w.out.clone(), exec)?
                }
            };
            add(&mut residual, &*x, &*mixed, exec)?;
            self.run_eager_moe_block(scratch, &mut x, &mut residual, layer, exec)?;
        }

        let _head = ScopedRange::new(c"qwen3_5.head.packed");
        scratch.head();
        match head_mode {
            HeadMode::LastOnly => {
                let mut gathered = scratch.activation(&[b, h], exec)?;
                kernels::gather_rows(
                    (&mut gathered).partition([1, POINTWISE_COLUMNS]),
                    &*x,
                    last_row_indices_t,
                )
                .generics(vec![T::DTYPE.to_string()])
                .execute(exec)?;
                let n = normalize(scratch, &*gathered, self.norm.clone(), c.rms_norm_eps, exec)?;
                let (logits, token) = self.lm_head_and_argmax(scratch, &*n, exec)?;
                Ok((logits, token, None))
            }
            HeadMode::LastLogitsAllHidden => {
                let all_normed = normalize(scratch, &*x, self.norm.clone(), c.rms_norm_eps, exec)?;
                let mut gathered = scratch.activation(&[b, h], exec)?;
                kernels::gather_rows(
                    (&mut gathered).partition([1, POINTWISE_COLUMNS]),
                    &*all_normed,
                    last_row_indices_t,
                )
                .generics(vec![T::DTYPE.to_string()])
                .execute(exec)?;
                let (logits, token) = self.lm_head_and_argmax(scratch, &*gathered, exec)?;
                Ok((logits, token, Some(all_normed.escape())))
            }
            HeadMode::AllLogitsAllHidden => {
                let all_normed = normalize(scratch, &*x, self.norm.clone(), c.rms_norm_eps, exec)?;
                let (logits, token) = self.lm_head_and_argmax(scratch, &*all_normed, exec)?;
                Ok((logits, token, Some(all_normed.escape())))
            }
        }
    }

    pub(super) unsafe fn enqueue_readback(
        &self,
        logits: impl std::borrow::Borrow<Tensor<f32>> + Send + 'static,
        token: impl std::borrow::Borrow<Tensor<i32>> + Send + 'static,
        exec: &ExecutionContext,
    ) -> Result<(Readback<f32>, Readback<i32>)> {
        let _range = ScopedRange::new(c"qwen3_5.readback.enqueue");
        Ok((
            self.readbacks.enqueue(logits, exec)?,
            self.token_readbacks.enqueue(token, exec)?,
        ))
    }

    pub(super) unsafe fn enqueue_token_readback(
        &self,
        token: impl std::borrow::Borrow<Tensor<i32>> + Send + 'static,
        exec: &ExecutionContext,
    ) -> Result<Readback<i32>> {
        let _range = ScopedRange::new(c"qwen3_5.readback.enqueue_token");
        Ok(self.token_readbacks.enqueue(token, exec)?)
    }

    /// Commit accepted GDN snapshots across all `B` active contexts and all DeltaNet layers
    /// in two GPU kernel launches (conv + recurrent) instead of `2 * B * num_delta` D2D API calls.
    pub(super) unsafe fn commit_gdn_snapshots_packed(
        &self,
        contexts: &mut [&mut Qwen3_5Context<T>],
        snapshots: &[&GdnVerifySnapshots<T>],
        snap_indices: &[usize],
        exec: &ExecutionContext,
    ) -> Result<()> {
        let _range = ScopedRange::new(c"qwen3_5.spec.commit_gdn_packed");
        let b = contexts.len();
        ensure!(
            b > 0 && snapshots.len() == b && snap_indices.len() == b,
            "commit_gdn_snapshots_packed batch mismatch"
        );
        let c = &self.local_config.text_config;
        let num_delta = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Delta(_)))
            .count();
        if num_delta == 0 {
            return Ok(());
        }
        let mut live_ptrs = Vec::with_capacity(num_delta * b * 2);
        let mut snap_ptrs = Vec::with_capacity(num_delta * b * 2);
        let mut delta_idx = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if matches!(layer.mixer, Mixer::Delta(_)) {
                for req in 0..b {
                    ensure!(
                        snap_indices[req] < snapshots[req].max_steps(),
                        "accepted_step {} exceeds snapshot capacity {}",
                        snap_indices[req],
                        snapshots[req].max_steps()
                    );
                    let crate::runner::model::qwen3_5::state::LayerState::Delta {
                        conv,
                        recurrent,
                    } = &mut contexts[req].layers[layer_idx]
                    else {
                        anyhow::bail!("expected Delta layer state at layer {layer_idx}");
                    };
                    let lc = retained_pointer(conv, exec)?.cu_deviceptr();
                    let lr = retained_pointer(recurrent, exec)?.cu_deviceptr();
                    let (sc, sr) = snapshots[req].layer_ptrs_readonly(delta_idx, exec)?;
                    live_ptrs.push(lc);
                    live_ptrs.push(lr);
                    snap_ptrs.push(sc);
                    snap_ptrs.push(sr);
                }
                delta_idx += 1;
            }
        }
        let live_t = self.u64_uploads.upload_iter(live_ptrs, exec)?;
        let snap_t = self.u64_uploads.upload_iter(snap_ptrs, exec)?;
        let idx_t = self
            .i32_uploads
            .upload_iter(snap_indices.iter().map(|&i| i as i32), exec)?;
        let conv_channels = c.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
            + c.linear_num_value_heads * GDN_VALUE_HEAD_DIM;
        let vh = c.linear_num_value_heads;
        let pairs = (num_delta * b) as u32;
        kernels::commit_conv_packed(&*live_t, &*snap_t, &*idx_t, b as i32)
            .generics(vec![T::DTYPE.to_string(), conv_channels.to_string()])
            .grid((pairs, (conv_channels / POINTWISE_COLUMNS) as u32, 1))
            .execute(exec)?;
        kernels::commit_recurrent_packed(&*live_t, &*snap_t, &*idx_t, b as i32)
            .generics(vec![
                vh.to_string(),
                GDN_KEY_HEAD_DIM.to_string(),
                GDN_VALUE_HEAD_DIM.to_string(),
            ])
            .grid((pairs, ((vh * GDN_KEY_HEAD_DIM) / 16) as u32, 1))
            .execute(exec)?;
        Ok(())
    }
}

struct QuantizedInput<T: DType> {
    q: ScratchTensor<T, u8>,
    scale: ScratchTensor<T, f32>,
}

unsafe fn quantize_input_1x128<T: DType + DeviceCopy>(
    scratch: &mut Scratch<T>,
    x: &Tensor<T>,
    exec: &ExecutionContext,
) -> Result<QuantizedInput<T>> {
    let _range = ScopedRange::new(c"qwen3_5.fp8.quantize_act");
    let rows = x.shape()[0] as usize;
    let cols = x.shape()[1] as usize;
    let k_blocks = cols.div_ceil(FP8_BLOCK_SIZE);
    let mut q = scratch.byte(&[rows, cols], exec)?;
    let mut scale = scratch.float(&[rows, k_blocks], exec)?;
    fp8::quantize_act_fp8_1x128(
        (&mut q).partition([1, FP8_BLOCK_SIZE]),
        (&mut scale).partition([1, 1]),
        x,
    )
    .generics(vec![T::DTYPE.to_string()])
    .execute(exec)?;
    Ok(QuantizedInput { q, scale })
}

unsafe fn project_fp8_block<T: DType + DeviceCopy, O: DType>(
    scratch: &mut Scratch<T>,
    out: &mut Tensor<O>,
    x: &Tensor<T>,
    prequant: Option<&QuantizedInput<T>>,
    w: Fp8BlockWeight,
    exec: &ExecutionContext,
) -> Result<()> {
    let owned;
    let qn = match prequant {
        Some(existing) => existing,
        None => {
            owned = quantize_input_1x128(scratch, x, exec)?;
            &owned
        }
    };
    let rows = x.shape()[0] as usize;
    let columns = out.shape()[1] as usize;
    if rows == 1 && columns % FP8_VECTOR_COLUMNS == 0 {
        let _range = ScopedRange::new(c"qwen3_5.fp8.linear.vector");
        fp8::linear_fp8_vector(
            out.partition([1, FP8_VECTOR_COLUMNS]),
            &*qn.q,
            &*qn.scale,
            w.weight,
            w.scale_inv,
        )
        .generics(vec![
            O::DTYPE.to_string(),
            x.shape()[1].to_string(),
            FP8_VECTOR_COLUMNS.to_string(),
        ])
        .execute(exec)?;
    } else {
        let _range = ScopedRange::new(c"qwen3_5.fp8.linear");
        fp8::linear_fp8_block(
            out.partition([LINEAR_TILE_ROWS, LINEAR_TILE_COLUMNS]),
            &*qn.q,
            &*qn.scale,
            w.weight,
            w.scale_inv,
        )
        .generics(vec![
            O::DTYPE.to_string(),
            x.shape()[1].to_string(),
            LINEAR_TILE_ROWS.to_string(),
            LINEAR_TILE_COLUMNS.to_string(),
            LINEAR_TILE_REDUCTION.to_string(),
        ])
        .execute(exec)?;
    }
    Ok(())
}

const GROUPED_MOE_BM: usize = 16;

struct GroupedMoePlan<T: DType> {
    max_blocks: usize,
    total_blocks: ScratchTensor<T, i32>,
    block_expert: ScratchTensor<T, i32>,
    block_slots: ScratchTensor<T, i32>,
}

unsafe fn build_grouped_moe_plan<T: DType + DeviceCopy>(
    scratch: &mut Scratch<T>,
    selected: &Tensor<i32>,
    num_experts: usize,
    exec: &ExecutionContext,
) -> Result<GroupedMoePlan<T>> {
    let _range = ScopedRange::new(c"qwen3_5.moe.group_slots");
    let total_slots = (selected.shape()[0] as usize) * (selected.shape()[1] as usize);
    let max_blocks = total_slots.min(num_experts + total_slots / GROUPED_MOE_BM);
    let use_parallel_16 = num_experts >= 16 && num_experts % 16 == 0;
    let count_shape: &[usize] = if use_parallel_16 {
        &[num_experts / 16, 16]
    } else {
        &[num_experts]
    };
    let mut expert_counts = scratch.integer(count_shape, exec)?;
    let mut expert_block_base = scratch.integer(count_shape, exec)?;
    let mut total_blocks = scratch.integer(&[1], exec)?;
    let mut block_expert = scratch.integer(&[max_blocks], exec)?;
    let mut block_slots = scratch.integer(&[max_blocks, GROUPED_MOE_BM], exec)?;

    let counts_ptr = retained_pointer(&mut expert_counts, exec)?;
    let base_ptr = retained_pointer(&mut expert_block_base, exec)?;
    let tb_ptr = retained_pointer(&mut total_blocks, exec)?;
    let be_ptr = retained_pointer(&mut block_expert, exec)?;
    let bs_ptr = retained_pointer(&mut block_slots, exec)?;
    let sel_ptr = selected.device_pointer();

    kernels::moe_count_experts(counts_ptr, sel_ptr, total_slots as i32)
        .grid((num_experts as u32, 1, 1))
        .execute(exec)?;
    if use_parallel_16 {
        let rows_16 = num_experts / 16;
        kernels::moe_prefix_blocks_16(&*expert_counts, base_ptr, tb_ptr)
            .generics(vec![rows_16.to_string(), GROUPED_MOE_BM.to_string()])
            .grid((rows_16 as u32, 1, 1))
            .execute(exec)?;
    } else {
        kernels::moe_prefix_blocks(counts_ptr, base_ptr, tb_ptr)
            .generics(vec![num_experts.to_string(), GROUPED_MOE_BM.to_string()])
            .grid((1, 1, 1))
            .execute(exec)?;
    }
    kernels::moe_scatter_slots(
        counts_ptr,
        base_ptr,
        sel_ptr,
        be_ptr,
        bs_ptr,
        total_slots as i32,
    )
    .generics(vec![GROUPED_MOE_BM.to_string()])
    .grid((num_experts as u32, 1, 1))
    .execute(exec)?;

    Ok(GroupedMoePlan {
        max_blocks,
        total_blocks,
        block_expert,
        block_slots,
    })
}

unsafe fn expert_project_grouped<T: DType + DeviceCopy>(
    out: &mut Tensor<T>,
    x: &Tensor<T>,
    dense_w: Weight<T>,
    plan: &GroupedMoePlan<T>,
    input_repeat: usize,
    first_expert: Option<usize>,
    exec: &ExecutionContext,
) -> Result<()> {
    let out_ptr = retained_pointer(out, exec)?;
    let n = out.shape()[1] as usize;
    let grid = (
        plan.max_blocks as u32,
        (n / EXPERT_OUTPUT_COLUMNS) as u32,
        1,
    );
    let generics = vec![
        T::DTYPE.to_string(),
        x.shape()[1].to_string(),
        n.to_string(),
        GROUPED_MOE_BM.to_string(),
    ];
    match first_expert {
        None => {
            kernels::expert_mma_grouped(
                out_ptr,
                x,
                dense_w,
                plan.block_expert.device_pointer(),
                &*plan.block_slots,
                plan.total_blocks.device_pointer(),
                input_repeat as i32,
            )
            .generics(generics)
            .grid(grid)
            .execute(exec)?;
        }
        Some(offset) => {
            kernels::expert_mma_grouped_partition(
                out_ptr,
                x,
                dense_w,
                plan.block_expert.device_pointer(),
                &*plan.block_slots,
                plan.total_blocks.device_pointer(),
                input_repeat as i32,
                offset as i32,
            )
            .generics(generics)
            .grid(grid)
            .execute(exec)?;
        }
    }
    Ok(())
}

unsafe fn expert_project<T: DType + DeviceCopy>(
    scratch: &mut Scratch<T>,
    out: &mut Tensor<T>,
    x: &Tensor<T>,
    prequant: Option<&QuantizedInput<T>>,
    weight: LinearWeight<T>,
    selected: &Tensor<i32>,
    input_repeat: usize,
    first_expert: Option<usize>,
    exec: &ExecutionContext,
) -> Result<()> {
    let generics = vec![
        T::DTYPE.to_string(),
        x.shape()[1].to_string(),
        out.shape()[1].to_string(),
        selected.shape()[1].to_string(),
    ];
    match weight {
        LinearWeight::Fp8Block(fp8_w) => {
            let owned;
            let qn = match prequant {
                Some(existing) => existing,
                None => {
                    owned = quantize_input_1x128(scratch, x, exec)?;
                    &owned
                }
            };
            let decode = selected.shape()[0] == 1;
            let columns = out.shape()[1] as usize;
            if decode && columns % FP8_VECTOR_COLUMNS == 0 {
                let mut vector_generics = generics.clone();
                vector_generics.push(FP8_VECTOR_COLUMNS.to_string());
                let _range = ScopedRange::new(c"qwen3_5.fp8.expert.vector");
                match first_expert {
                    None => {
                        fp8::expert_fp8_vector(
                            out.partition([1, FP8_VECTOR_COLUMNS]),
                            &*qn.q,
                            &*qn.scale,
                            fp8_w.weight,
                            fp8_w.scale_inv,
                            selected,
                            input_repeat as i32,
                        )
                        .generics(vector_generics)
                        .execute(exec)?;
                    }
                    Some(offset) => {
                        fp8::expert_fp8_vector_partition(
                            out.partition([1, FP8_VECTOR_COLUMNS]),
                            &*qn.q,
                            &*qn.scale,
                            fp8_w.weight,
                            fp8_w.scale_inv,
                            selected,
                            input_repeat as i32,
                            offset as i32,
                        )
                        .generics(vector_generics)
                        .execute(exec)?;
                    }
                }
            } else {
                let _range = ScopedRange::new(c"qwen3_5.fp8.expert");
                match first_expert {
                    None => {
                        fp8::expert_mma_fp8_block(
                            out.partition([1, EXPERT_OUTPUT_COLUMNS]),
                            &*qn.q,
                            &*qn.scale,
                            fp8_w.weight,
                            fp8_w.scale_inv,
                            selected,
                            input_repeat as i32,
                        )
                        .generics(generics)
                        .execute(exec)?;
                    }
                    Some(offset) => {
                        fp8::expert_mma_fp8_block_partition(
                            out.partition([1, EXPERT_OUTPUT_COLUMNS]),
                            &*qn.q,
                            &*qn.scale,
                            fp8_w.weight,
                            fp8_w.scale_inv,
                            selected,
                            input_repeat as i32,
                            offset as i32,
                        )
                        .generics(generics)
                        .execute(exec)?;
                    }
                }
            }
        }
        LinearWeight::Dense(dense_w) => {
            macro_rules! project {
                ($kernel:ident $(, $offset:expr)?) => {
                    kernels::$kernel(out.partition([1, EXPERT_OUTPUT_COLUMNS]), x, dense_w, selected, input_repeat as i32 $(, $offset as i32)?)
                        .generics(generics).execute(exec)?
                };
            }
            match (T::DTYPE == bf16::DTYPE, first_expert) {
                (true, None) => {
                    project!(expert_mma);
                }
                (true, Some(offset)) => {
                    project!(expert_mma_partition, offset);
                }
                (false, None) => {
                    project!(expert);
                }
                (false, Some(offset)) => {
                    project!(expert_partition, offset);
                }
            }
        }
    }
    Ok(())
}

unsafe fn shared_moe_into<T: DType>(
    buffers: &mut SharedMoeBuffers<T>,
    layer: &Layer<T>,
    exec: &ExecutionContext,
) -> Result<()> {
    let shared_gate = layer
        .shared_gate
        .dense()
        .expect("shared_moe_into requires dense shared_gate")
        .clone();
    let shared_up = layer
        .shared_up
        .dense()
        .expect("shared_moe_into requires dense shared_up")
        .clone();
    let shared_down = layer
        .shared_down
        .dense()
        .expect("shared_moe_into requires dense shared_down")
        .clone();
    let shared_router = layer
        .shared_router
        .dense()
        .expect("shared_moe_into requires dense shared_router")
        .clone();
    let hidden = buffers.input.shape()[1].to_string();
    {
        let _range = ScopedRange::new(c"qwen3_5.moe.shared.gate_up_swiglu");
        kernels::shared_gate_up_vector(
            (&mut buffers.activation).partition([1, 4]),
            &buffers.input,
            shared_gate,
            shared_up,
        )
        .generics(vec![T::DTYPE.to_string(), hidden.clone()])
        .execute(exec)?;
    }
    project_mma(
        &mut buffers.output,
        &buffers.activation,
        shared_down,
        &buffers.bias,
        exec,
    )?;
    {
        let _range = ScopedRange::new(c"qwen3_5.linear.vector");
        kernels::linear_vector(
            (&mut buffers.gate).partition([1, 4]),
            &buffers.input,
            shared_router,
        )
        .generics(vec![T::DTYPE.to_string(), T::DTYPE.to_string(), hidden])
        .execute(exec)?;
    }
    Ok(())
}

pub(super) unsafe fn normalize<T: DType + DeviceCopy>(
    scratch: &mut Scratch<T>,
    x: &Tensor<T>,
    w: Norm,
    eps: f32,
    exec: &ExecutionContext,
) -> Result<ScratchTensor<T, T>> {
    let _range = ScopedRange::new(c"qwen3_5.rms_norm");
    let rows = x.shape()[0] as usize;
    let d = x.shape()[1] as usize;
    let mut out = scratch.activation(&[rows, d], exec)?;
    kernels::norm((&mut out).partition([1, d]), x, w, eps)
        .generics(vec![T::DTYPE.to_string(), d.to_string(), "true".into()])
        .execute(exec)?;
    Ok(out)
}
pub(super) unsafe fn linear<T: DType + DeviceCopy>(
    scratch: &mut Scratch<T>,
    x: &Tensor<T>,
    w: LinearWeight<T>,
    exec: &ExecutionContext,
) -> Result<ScratchTensor<T, T>> {
    linear_with_prequant(scratch, x, None, w, exec)
}
unsafe fn linear_with_prequant<T: DType + DeviceCopy>(
    scratch: &mut Scratch<T>,
    x: &Tensor<T>,
    prequant: Option<&QuantizedInput<T>>,
    w: LinearWeight<T>,
    exec: &ExecutionContext,
) -> Result<ScratchTensor<T, T>> {
    let mut out = scratch.activation(&[x.shape()[0] as usize, w.shape()[0] as usize], exec)?;
    match w {
        LinearWeight::Fp8Block(fp8_w) => {
            project_fp8_block(scratch, &mut out, x, prequant, fp8_w, exec)?;
            Ok(out)
        }
        LinearWeight::Dense(dense_w) => {
            let bias = scratch.activation(&[1], exec)?;
            project(out, x, dense_w, &bias, exec)
        }
    }
}
unsafe fn linear_mma<T: DType + DeviceCopy>(
    scratch: &mut Scratch<T>,
    x: &Tensor<T>,
    w: LinearWeight<T>,
    exec: &ExecutionContext,
) -> Result<ScratchTensor<T, T>> {
    let mut out = scratch.activation(&[x.shape()[0] as usize, w.shape()[0] as usize], exec)?;
    match w {
        LinearWeight::Fp8Block(fp8_w) => {
            project_fp8_block(scratch, &mut out, x, None, fp8_w, exec)?;
        }
        LinearWeight::Dense(dense_w) => {
            let bias = scratch.activation(&[1], exec)?;
            project_mma(&mut out, x, dense_w, &bias, exec)?;
        }
    }
    Ok(out)
}

unsafe fn linear_f32<T: DType + DeviceCopy>(
    scratch: &mut Scratch<T>,
    x: &Tensor<T>,
    w: LinearWeight<T>,
    exec: &ExecutionContext,
) -> Result<ScratchTensor<T, f32>> {
    let mut out = scratch.float(&[x.shape()[0] as usize, w.shape()[0] as usize], exec)?;
    match w {
        LinearWeight::Fp8Block(fp8_w) => {
            project_fp8_block(scratch, &mut out, x, None, fp8_w, exec)?;
            Ok(out)
        }
        LinearWeight::Dense(dense_w) => {
            let bias = scratch.activation(&[1], exec)?;
            project(out, x, dense_w, &bias, exec)
        }
    }
}
unsafe fn project<T: DType, O: DType>(
    mut out: ScratchTensor<T, O>,
    x: &Tensor<T>,
    w: Weight<T>,
    bias: &Tensor<T>,
    exec: &ExecutionContext,
) -> Result<ScratchTensor<T, O>> {
    // Vectorize scalar shared-router shapes and single-token 256-way router; use MMA
    // for multi-row 256-way router projections to avoid repeated HBM reads across rows.
    if T::DTYPE == bf16::DTYPE
        && O::DTYPE == bf16::DTYPE
        && (w.shape()[0] == 1 || (w.shape()[0] == 256 && x.shape()[0] == 1))
    {
        let _range = ScopedRange::new(c"qwen3_5.linear.vector");
        kernels::linear_vector((&mut out).partition([1, 4]), x, w)
            .generics(vec![
                T::DTYPE.to_string(),
                O::DTYPE.to_string(),
                x.shape()[1].to_string(),
            ])
            .execute(exec)?;
    } else {
        project_mma(&mut out, x, w, bias, exec)?;
    }
    Ok(out)
}
unsafe fn project_mma<T: DType, O: DType>(
    out: &mut Tensor<O>,
    x: &Tensor<T>,
    w: Weight<T>,
    bias: &Tensor<T>,
    exec: &ExecutionContext,
) -> Result<()> {
    let _range = ScopedRange::new(c"qwen3_5.linear");
    shared::linear(
        out.partition([LINEAR_TILE_ROWS, LINEAR_TILE_COLUMNS]),
        x,
        w,
        bias,
    )
    .generics(vec![
        T::DTYPE.to_string(),
        O::DTYPE.to_string(),
        x.shape()[1].to_string(),
        "false".into(),
        LINEAR_TILE_ROWS.to_string(),
        LINEAR_TILE_COLUMNS.to_string(),
        LINEAR_TILE_REDUCTION.to_string(),
    ])
    .execute(exec)?;
    Ok(())
}

unsafe fn add<T: DType>(
    out: &mut Tensor<T>,
    a: &Tensor<T>,
    b: &Tensor<T>,
    exec: &ExecutionContext,
) -> Result<()> {
    let _range = ScopedRange::new(c"qwen3_5.residual.add");
    shared::add(out.partition([1, SHARED_POINTWISE_COLUMNS]), a, b)
        .generics(vec![T::DTYPE.to_string(), "1".into()])
        .execute(exec)?;
    Ok(())
}

pub(super) fn validate_prediction(token: i32, logits: &[f32]) -> Result<u32> {
    let _range = ScopedRange::new(c"qwen3_5.host_validation");
    ensure!(
        logits.iter().fold(true, |valid, v| valid & v.is_finite()),
        "non-finite logits"
    );
    ensure!(
        token >= 0 && (token as usize) < logits.len(),
        "invalid greedy prediction"
    );
    Ok(token as u32)
}

/// Validate a token produced by `argmax_blocks_checked` + `argmax_final_checked`,
/// where any NaN or +/-Inf logit in `[0..vocab_size)` produces sentinel `-1` on GPU.
pub(super) fn validate_checked_token(token: i32, vocab_size: usize) -> Result<u32> {
    ensure!(token >= 0, "non-finite logits");
    ensure!((token as usize) < vocab_size, "invalid greedy prediction");
    Ok(token as u32)
}

impl<T: WeightElement + ElementType> CausalModel<Qwen3_5StatePool<T>> for Qwen3_5Engine<T> {
    fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    fn is_eos(&self, token: u32) -> bool {
        self.is_eos(token)
    }
    fn validate_input(&self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens
            .iter()
            .any(|&id| id as usize >= self.config.text_config.vocab_size)
        {
            return Err(ModelError::InvalidInput("token outside vocabulary".into()));
        }
        Ok(())
    }
    async fn forward(
        &self,
        batch: &mut [ModelInput<'_, Qwen3_5StatePool<T>>],
        policy: Arc<dyn SchedulingPolicy>,
    ) -> Vec<Result<NextToken, ModelError>> {
        if batch.is_empty() {
            return Vec::new();
        }
        // Validate every request up front so invalid entries fail individually
        // without aborting valid peers in the same packed GPU forward.
        let mut outputs: Vec<Option<Result<NextToken, ModelError>>> =
            (0..batch.len()).map(|_| None).collect();
        let mut valid_indices: Vec<usize> = Vec::with_capacity(batch.len());
        let mut shared_pool: Option<Arc<Qwen3_5StatePool<T>>> = None;

        for (idx, input) in batch.iter().enumerate() {
            let check: Result<(), ModelError> = (|| {
                if !input.kv.has_owned_pool_state() {
                    return Err(ModelError::InvalidInput(
                        "context has been invalidated".into(),
                    ));
                }
                let tokens = input.token_ids.host()?;
                self.validate_input(tokens)?;
                if input.kv.is_pending()
                    || tokens.len() <= input.kv.ready_len()
                    || tokens.len() > input.kv.max_seq_len()
                {
                    return Err(ModelError::InvalidInput(
                        "expected an idle context and extending history".into(),
                    ));
                }
                input
                    .kv
                    .state()
                    .validate(&self.owner, tokens, input.kv.ready_len())?;
                if let Some(pool) = &shared_pool {
                    if !Arc::ptr_eq(pool, input.kv.pool()) {
                        return Err(ModelError::InvalidInput(
                            "batch requests must share one KV pool".into(),
                        ));
                    }
                } else {
                    shared_pool = Some(input.kv.pool().clone());
                }
                Ok(())
            })();
            match check {
                Ok(()) => valid_indices.push(idx),
                Err(err) => outputs[idx] = Some(Err(err)),
            }
        }

        // Single-request fast path preserves single-token CUDA Graph replay.
        if valid_indices.len() == 1 {
            let idx = valid_indices[0];
            let input = &mut batch[idx];
            let mut submitted = false;
            let result: Result<NextToken, ModelError> = async {
                let tokens = input.token_ids.host()?;
                let start_pos = input.kv.ready_len();
                let suffix = Arc::new(tokens[start_pos..].to_vec());
                let graph = self.prepare_decode_graph(input)?;
                let (logits, token) = Self::execute_append_batch(
                    std::slice::from_mut(input),
                    &policy,
                    |batch, exec| {
                        submitted = true;
                        let mut view = batch[0]
                            .kv
                            .execution_view(batch[0].token_ids.host()?, exec)?;
                        // SAFETY: view grants this append's resources and retains GPU owners.
                        Ok(unsafe {
                            self.submit_pooled(&suffix, &mut view, graph.as_ref(), exec)?
                        })
                    },
                )
                .await?;
                let next = validate_prediction(token.as_slice()[0], logits.as_slice())?;
                Ok(NextToken::Host(next))
            }
            .await;
            if result.is_err()
                && input.kv.has_owned_pool_state()
                && (input.kv.is_pending() || submitted)
            {
                input.kv.invalidate();
            }
            outputs[idx] = Some(result);
            return outputs.into_iter().map(Option::unwrap).collect();
        }

        // Multi-request packed GPU forward: shares all 40 layers' Linear/MoE/LM-head
        // weight reads across every valid request in one launch, replaying a captured
        // PackedGraph when CUDA Graphs are enabled and every request decodes 1 token.
        if valid_indices.len() > 1 {
            let mut packed_ids = Vec::new();
            for &idx in &valid_indices {
                let tokens = batch[idx].token_ids.host().unwrap();
                let start_pos = batch[idx].kv.ready_len();
                packed_ids.extend_from_slice(&tokens[start_pos..]);
            }
            let packed_ids = Arc::new(packed_ids);
            let mut submitted = false;
            let vocab = self.local_config.text_config.vocab_size;
            let all_single_decode = packed_ids.len() == valid_indices.len()
                && valid_indices.iter().all(|&i| batch[i].kv.ready_len() > 0);
            let packed_graph = if all_single_decode {
                self.prepare_packed_graph(
                    batch[valid_indices[0]].kv,
                    valid_indices.len(),
                    packed_ids.len(),
                    HeadMode::LastOnly,
                    false,
                )
                .map_err(ModelError::from)
            } else {
                Ok(None)
            };

            let batch_result: Result<Vec<u32>, ModelError> = async {
                let packed_graph = packed_graph?;
                let rb_tokens = with_context(|exec| {
                    value((|| -> Result<_, ModelError> {
                        let mut valid_refs: Vec<&mut ModelInput<'_, Qwen3_5StatePool<T>>> = batch
                            .iter_mut()
                            .enumerate()
                            .filter(|(i, _)| valid_indices.contains(i))
                            .map(|(_, input)| input)
                            .collect();
                        {
                            let mut appends: Vec<_> = valid_refs
                                .iter_mut()
                                .map(|input| {
                                    let count = input.uncached_len();
                                    (&mut *input.kv, count)
                                })
                                .collect();
                            crate::runner::kv_pool::KVContext::prepare_append_batch(
                                &mut appends,
                                exec,
                            )?;
                        }
                        submitted = true;
                        let mut views = Vec::with_capacity(valid_refs.len());
                        for input in valid_refs.iter_mut() {
                            let tokens = input.token_ids.host()?;
                            views.push(input.kv.execution_view(tokens, exec)?);
                        }
                        if let Some(graph) = packed_graph.as_ref() {
                            let (tokens, _) = unsafe {
                                self.replay_packed_graph(
                                    graph,
                                    packed_ids.as_slice(),
                                    &mut views,
                                    None,
                                    exec,
                                )?
                            };
                            Ok(unsafe { self.enqueue_token_readback(tokens, exec)? })
                        } else {
                            let (_logits, tokens, _) = unsafe {
                                let ids = self.uploads.upload(
                                    packed_ids.clone(),
                                    &[packed_ids.len()],
                                    exec,
                                )?;
                                self.compute_packed(
                                    &ids,
                                    &mut views,
                                    None,
                                    HeadMode::LastOnly,
                                    exec,
                                )?
                            };
                            Ok(unsafe { self.enqueue_token_readback(tokens, exec)? })
                        }
                    })())
                })
                .schedule(&policy)?
                .await??;

                for &idx in &valid_indices {
                    batch[idx].kv.commit_append()?;
                }
                let mut preds = Vec::with_capacity(valid_indices.len());
                for &tok in rb_tokens.as_slice() {
                    preds.push(validate_checked_token(tok, vocab)?);
                }
                Ok(preds)
            }
            .await;

            match batch_result {
                Ok(preds) => {
                    for (idx, tok) in valid_indices.into_iter().zip(preds) {
                        outputs[idx] = Some(Ok(NextToken::Host(tok)));
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    for idx in valid_indices {
                        if batch[idx].kv.has_owned_pool_state()
                            && (batch[idx].kv.is_pending() || submitted)
                        {
                            batch[idx].kv.invalidate();
                        }
                        outputs[idx] = Some(Err(ModelError::Execution(msg.clone())));
                    }
                }
            }
        }

        outputs.into_iter().map(Option::unwrap).collect()
    }
}

#[cfg(test)]
mod prediction_tests {
    use super::validate_prediction;

    #[test]
    fn prediction_checks_cover_finite_classes_tails_and_token_bounds() {
        for len in [1usize, 3, 4, 7, 8, 16, 19, 248320] {
            let mut values = (0..len)
                .map(|i| [0.0, -0.0, f32::from_bits(1), f32::MAX, f32::MIN][i % 5])
                .collect::<Vec<_>>();
            assert_eq!(validate_prediction(0, &values).unwrap(), 0);
            assert_eq!(
                validate_prediction((len - 1) as i32, &values).unwrap(),
                (len - 1) as u32
            );
            assert!(validate_prediction(-1, &values).is_err());
            assert!(validate_prediction(len as i32, &values).is_err());
            for index in [0, len / 2, len - 1] {
                let original = values[index];
                for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    values[index] = invalid;
                    assert!(
                        validate_prediction(0, &values).is_err(),
                        "len={len}, index={index}"
                    );
                }
                values[index] = original;
            }
        }
        assert!(validate_prediction(0, &[]).is_err());
    }
}
