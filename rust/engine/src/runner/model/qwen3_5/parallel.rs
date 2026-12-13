//! Rank-local attention partitioning and a single coordinated input history.

use std::{collections::HashMap, ops::Range, path::Path, sync::Arc};

use anyhow::{ensure, Result};
use cuda_async::scheduling_policies::{SchedulingPolicy, SingleStream};
use cutile::{
    core::{bf16, ElementType},
    cuda_core::Context,
    DType,
};

use super::{
    collective::Collective, weights::FrozenWeight, Qwen3_5Config, Qwen3_5Context, Qwen3_5Engine,
    Qwen3_5TextConfig,
};
use crate::runner::{
    loader::{HostTensor, WeightElement, WeightLoader},
    model::CausalModel,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct Partition {
    pub size: usize,
    pub rank: usize,
    pub ep_size: usize,
}

impl Partition {
    pub fn local_config(self, global: &Qwen3_5Config) -> Result<Qwen3_5Config> {
        ensure!(
            self.size > 0 && self.rank < self.size,
            "invalid TP rank or size"
        );
        ensure!(
            self.ep_size == 1 || self.ep_size == self.size,
            "EP size must be 1 (replicated experts) or equal TP size (whole expert ownership)"
        );
        ensure!(
            global.text_config.num_experts % self.ep_size == 0,
            "EP size must divide the expert count"
        );
        let mut config = global.clone();
        let c = &mut config.text_config;
        for heads in [c.num_attention_heads, c.linear_num_value_heads] {
            ensure!(
                heads % self.size == 0,
                "TP size must divide query and DeltaNet head counts"
            );
        }
        ensure!(
            c.num_key_value_heads % self.size == 0 || self.size % c.num_key_value_heads == 0,
            "KV heads must divide TP size or be divisible by it"
        );
        c.num_attention_heads /= self.size;
        c.num_key_value_heads = (c.num_key_value_heads / self.size).max(1);
        ensure!(
            c.linear_num_key_heads % self.size == 0 || self.size % c.linear_num_key_heads == 0,
            "DeltaNet key heads must divide TP size or be divisible by it"
        );
        c.linear_num_key_heads = (c.linear_num_key_heads / self.size).max(1);
        c.linear_num_value_heads /= self.size;
        config.validate()?;
        Ok(config)
    }

    fn range(self, width: usize) -> Range<usize> {
        let local = width / self.size;
        self.rank * local..(self.rank + 1) * local
    }

    fn key_range(self, heads: usize, dim: usize) -> Range<usize> {
        let count = (heads / self.size).max(1);
        let first = if heads >= self.size {
            self.rank * count
        } else {
            self.rank / (self.size / heads)
        };
        first * dim..(first + count) * dim
    }

    pub fn host<W: Copy>(
        self,
        name: &str,
        mut host: HostTensor<W>,
        c: &Qwen3_5TextConfig,
    ) -> Result<HostTensor<W>> {
        if self.size == 1 {
            return Ok(host);
        }
        let kh = c.linear_num_key_heads * c.linear_key_head_dim;
        let vh = c.linear_num_value_heads * c.linear_value_head_dim;
        let (rows, expected_rows) = if self.ep_size > 1 && name.contains(".mlp.experts.") {
            (vec![self.range(c.num_experts)], c.num_experts)
        } else if name.ends_with("linear_attn.in_proj_qkv.weight")
            || name.ends_with("linear_attn.conv1d.weight")
        {
            (
                vec![
                    self.key_range(c.linear_num_key_heads, c.linear_key_head_dim),
                    shift(
                        self.key_range(c.linear_num_key_heads, c.linear_key_head_dim),
                        kh,
                    ),
                    shift(self.range(vh), 2 * kh),
                ],
                2 * kh + vh,
            )
        } else if name.ends_with("linear_attn.in_proj_z.weight") {
            (vec![self.range(vh)], vh)
        } else if [
            "linear_attn.in_proj_a.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.A_log",
            "linear_attn.dt_bias",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
        {
            (
                vec![self.range(c.linear_num_value_heads)],
                c.linear_num_value_heads,
            )
        } else if name.ends_with("self_attn.q_proj.weight") {
            (
                vec![self.range(c.num_attention_heads * 2 * c.head_dim)],
                c.num_attention_heads * 2 * c.head_dim,
            )
        } else if name.ends_with("self_attn.k_proj.weight")
            || name.ends_with("self_attn.v_proj.weight")
        {
            (
                vec![self.key_range(c.num_key_value_heads, c.head_dim)],
                c.num_key_value_heads * c.head_dim,
            )
        } else {
            (vec![], 0)
        };
        if !rows.is_empty() {
            ensure!(
                host.shape.first() == Some(&expected_rows),
                "{name}: incorrect global projection shape"
            );
            let stride = host.shape[1..].iter().product::<usize>();
            let mut data = Vec::new();
            let mut count = 0;
            for range in rows {
                ensure!(range.end <= host.shape[0], "{name}: invalid TP row range");
                data.extend_from_slice(&host.data[range.start * stride..range.end * stride]);
                count += range.len();
            }
            host.shape[0] = count;
            host.data = data;
        } else if name.ends_with("linear_attn.out_proj.weight")
            || name.ends_with("self_attn.o_proj.weight")
        {
            ensure!(
                host.shape.len() == 2
                    && host.shape[1]
                        == if name.ends_with("linear_attn.out_proj.weight") {
                            vh
                        } else {
                            c.num_attention_heads * c.head_dim
                        },
                "{name}: invalid TP columns"
            );
            let width = host.shape[1];
            let columns = self.range(width);
            host.data = host
                .data
                .chunks_exact(width)
                .flat_map(|row| row[columns.clone()].iter().copied())
                .collect();
            host.shape[1] = columns.len();
        }
        Ok(host)
    }
}

fn shift(range: Range<usize>, offset: usize) -> Range<usize> {
    range.start + offset..range.end + offset
}

pub(super) struct Replicas<T: DType> {
    pub weights: HashMap<String, FrozenWeight<T>>,
    pub norms: HashMap<String, FrozenWeight<f32>>,
}
impl<T: DType> Default for Replicas<T> {
    fn default() -> Self {
        Self {
            weights: HashMap::new(),
            norms: HashMap::new(),
        }
    }
}

/// One admission owner for multiple TP workers. Local simulation shares immutable
/// replicated weights but allocates separate rank-local KV and recurrent state.
pub struct Qwen3_5ParallelEngine<T: DType = bf16> {
    ranks: Vec<Arc<Qwen3_5Engine<T>>>,
    collective: Arc<Collective>,
    admission: Arc<tokio::sync::Mutex<()>>,
}

pub struct Qwen3_5ParallelContext<T: DType = bf16> {
    states: Vec<Qwen3_5Context<T>>,
    owner: Arc<Collective>,
    valid: bool,
}

impl<T: DType + cutile::cuda_core::DeviceCopy + ElementType> Qwen3_5ParallelContext<T> {
    pub fn is_valid(&self) -> bool {
        self.valid && self.states.iter().all(Qwen3_5Context::is_valid)
    }
    pub fn ready_len(&self) -> usize {
        self.states.first().map_or(0, Qwen3_5Context::ready_len)
    }
}

impl<T: WeightElement + ElementType> Qwen3_5ParallelEngine<T> {
    /// Run real attention shards on one GPU; host reduction models all-reduce.
    /// This validates model partitioning, not NCCL or multi-GPU performance.
    pub async fn simulated(
        path: &Path,
        device: usize,
        tp_size: usize,
        ep_size: usize,
    ) -> Result<Self> {
        ensure!(tp_size > 0, "TP size must be positive");
        ensure!(
            T::DTYPE == bf16::DTYPE || T::DTYPE == f32::DTYPE,
            "parallel execution supports BF16 and FP32 only"
        );
        let config: Qwen3_5Config = WeightLoader::new(path)?.config()?;
        config.validate()?;
        Partition {
            size: tp_size,
            rank: 0,
            ep_size,
        }
        .local_config(&config)?;
        let collective = Arc::new(Collective::simulated(tp_size));
        let context = Context::new(device)?;
        let mut replicas = Replicas::default();
        let mut ranks = Vec::with_capacity(tp_size);
        for rank in 0..tp_size {
            let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&context)?);
            ranks.push(Arc::new(
                Qwen3_5Engine::load_partition(
                    path,
                    &policy,
                    Partition {
                        size: tp_size,
                        rank,
                        ep_size,
                    },
                    Some(collective.clone()),
                    &mut replicas,
                )
                .await?,
            ));
        }
        Ok(Self {
            ranks,
            collective,
            admission: Arc::default(),
        })
    }

    /// Use one NCCL rank per distinct GPU in this execution domain.
    #[cfg(feature = "nccl")]
    pub async fn nccl(path: &Path, devices: &[usize], ep_size: usize) -> Result<Self> {
        ensure!(!devices.is_empty(), "provide at least one GPU");
        ensure!(
            T::DTYPE == bf16::DTYPE || T::DTYPE == f32::DTYPE,
            "parallel execution supports BF16 and FP32 only"
        );
        let config: Qwen3_5Config = WeightLoader::new(path)?.config()?;
        config.validate()?;
        Partition {
            size: devices.len(),
            rank: 0,
            ep_size,
        }
        .local_config(&config)?;
        let mut policies: Vec<Arc<dyn SchedulingPolicy>> = Vec::with_capacity(devices.len());
        let mut streams = Vec::with_capacity(devices.len());
        for &device in devices {
            let context = Context::new(device)?;
            let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&context)?);
            streams.push(policy.next_stream()?);
            policies.push(policy);
        }
        let collective = Arc::new(Collective::nccl(&streams)?);
        let mut ranks = Vec::with_capacity(devices.len());
        for (rank, policy) in policies.iter().enumerate() {
            ranks.push(Arc::new(
                Qwen3_5Engine::load_partition(
                    path,
                    policy,
                    Partition {
                        size: devices.len(),
                        rank,
                        ep_size,
                    },
                    Some(collective.clone()),
                    &mut Replicas::default(),
                )
                .await?,
            ));
        }
        Ok(Self {
            ranks,
            collective,
            admission: Arc::default(),
        })
    }

    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        self.ranks[0].tokenizer()
    }
    pub fn is_eos(&self, token: u32) -> bool {
        self.ranks[0].is_eos(token)
    }
    pub fn config(&self) -> &Qwen3_5Config {
        self.ranks[0].config()
    }

    pub async fn new_context(&self, max_seq_len: usize) -> Result<Qwen3_5ParallelContext<T>> {
        let _admission = self.admission.lock().await;
        self.collective.check()?;
        let mut states = Vec::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            states.push(rank.new_context(max_seq_len).await?);
        }
        Ok(Qwen3_5ParallelContext {
            states,
            owner: self.collective.clone(),
            valid: true,
        })
    }

    pub async fn step_with_logits(
        &self,
        tokens: &[u32],
        context: &mut Qwen3_5ParallelContext<T>,
    ) -> Result<(u32, Vec<f32>)> {
        let admission = Arc::new(self.admission.clone().lock_owned().await);
        self.collective.check()?;
        ensure!(
            context.valid && Arc::ptr_eq(&context.owner, &self.collective),
            "invalid parallel context or owner"
        );
        for (engine, state) in self.ranks.iter().zip(&context.states) {
            engine.validate_input(tokens)?;
            state.validate(&engine.owner, tokens)?;
        }
        // Cancellation cannot publish only a subset of the rank histories.
        context.valid = false;
        let runtime = tokio::runtime::Handle::current();
        let mut jobs = Vec::with_capacity(self.ranks.len());
        for (engine, mut state) in self.ranks.iter().cloned().zip(context.states.drain(..)) {
            let tokens = tokens.to_vec();
            let runtime = runtime.clone();
            let collective = self.collective.clone();
            let admission = admission.clone();
            jobs.push(tokio::task::spawn_blocking(move || {
                let _admission = admission;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    runtime.block_on(engine.step_with_logits(&tokens, &mut state))
                }));
                let result =
                    result.unwrap_or_else(|_| Err(anyhow::anyhow!("parallel rank panicked")));
                if let Err(error) = &result {
                    collective.abort(error.to_string());
                }
                (state, result)
            }));
        }
        let mut outputs = Vec::with_capacity(jobs.len());
        let mut failure = None;
        for job in jobs {
            match job.await {
                Ok((state, result)) => {
                    context.states.push(state);
                    match result {
                        Ok(output) => outputs.push(output),
                        Err(error) => {
                            failure.get_or_insert(error);
                        }
                    }
                }
                Err(error) => {
                    self.collective.abort(error.to_string());
                    failure.get_or_insert(error.into());
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        let first = outputs.remove(0);
        ensure!(
            outputs
                .iter()
                .all(|output| output.0 == first.0 && output.1 == first.1),
            "parallel ranks disagree on logits or sampled token"
        );
        context.valid = true;
        Ok(first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuda_async::device_operation::DeviceOp;

    #[test]
    fn packed_head_ranges_and_replicated_keys_match_the_real_geometry() -> Result<()> {
        let config = super::super::config::tests::config();
        let c = &config.text_config;
        let channels = c.linear_num_key_heads * 256 + c.linear_num_value_heads * 128;
        for rank in 0..2 {
            let partition = Partition {
                size: 2,
                rank,
                ep_size: 1,
            };
            let local = partition.local_config(&config)?;
            assert_eq!(local.text_config.linear_num_value_heads, 16);
            let host = partition.host(
                "layer.linear_attn.in_proj_qkv.weight",
                HostTensor {
                    data: (0..channels).collect::<Vec<_>>(),
                    shape: vec![channels, 1],
                },
                c,
            )?;
            assert_eq!(host.shape, [4096, 1]);
            assert_eq!(host.data[0], rank * 1024);
            assert_eq!(host.data[1024], 2048 + rank * 1024);
            assert_eq!(host.data[2048], 4096 + rank * 2048);
            let bad = HostTensor {
                data: vec![0; channels + 1],
                shape: vec![channels + 1, 1],
            };
            assert!(partition
                .host("layer.linear_attn.in_proj_qkv.weight", bad, c)
                .is_err());
        }
        let first = Partition {
            size: 4,
            rank: 0,
            ep_size: 1,
        };
        let second = Partition {
            size: 4,
            rank: 1,
            ep_size: 1,
        };
        let third = Partition {
            size: 4,
            rank: 2,
            ep_size: 1,
        };
        assert_eq!(first.key_range(2, 256), second.key_range(2, 256));
        assert_ne!(first.key_range(2, 256), third.key_range(2, 256));
        assert!(Partition {
            size: 3,
            rank: 0,
            ep_size: 1
        }
        .local_config(&config)
        .is_err());
        assert!(Partition {
            size: 0,
            rank: 0,
            ep_size: 1
        }
        .local_config(&config)
        .is_err());
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires QWEN35_TEST_MODEL (tiny fixture or real checkpoint)"]
    async fn tensor_shards_match_complete_prefill_and_cached_decode() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let path = std::path::PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
        let policy = cuda_async::device_context::global_policy(0)?;
        let model = Qwen3_5Engine::<bf16>::load(&path, &policy).await?;
        let tiny = model.config().text_config.hidden_size == 128;
        let mut tokens = if tiny {
            vec![1, 7, 9, 3, 12]
        } else {
            model.tokenizer().encode("<|im_start|>user\nCount from one to five using digits separated by commas.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", false)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?.get_ids().to_vec()
        };
        let capacity = tokens.len() + 3;
        let mut state = model.new_context(capacity).await?;
        let mut reference = Vec::new();
        for _ in 0..3 {
            let result = model.step_with_logits(&tokens, &mut state).await?;
            let token = result.0;
            reference.push((tokens.clone(), result));
            tokens.push(token);
        }
        drop(state);
        drop(model);
        let parallel = Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, 2, 1).await?;
        let mut context = parallel.new_context(capacity).await?;
        for (tokens, (expected_token, expected)) in reference {
            let end = tokens.len();
            let (token, logits) = parallel.step_with_logits(&tokens, &mut context).await?;
            let max = logits
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let rms = (logits
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / logits.len() as f32)
                .sqrt();
            let magnitude =
                (expected.iter().map(|v| v * v).sum::<f32>() / expected.len() as f32).sqrt();
            eprintln!("TP2 end={end} max={max}, relative RMS={}, token={token}, expected={expected_token}", rms / magnitude);
            ensure!(
                if tiny {
                    rms / magnitude < 0.02
                } else {
                    max < 1.0
                },
                "TP logits exceed the fixture's relative or real-model absolute rounding budget"
            );
            ensure!(token == expected_token, "TP prediction differs");
        }
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires QWEN35_TEST_MODEL pointing to the tiny fixture"]
    async fn tensor_shards_match_fp32_oracle() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let path = std::path::PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
        let config: Qwen3_5Config = WeightLoader::new(&path)?.config()?;
        ensure!(
            config.text_config.hidden_size == 128,
            "use the tiny fixture for the FP32 oracle"
        );
        let policy = cuda_async::device_context::global_policy(0)?;
        let model = Qwen3_5Engine::<f32>::load(&path, &policy).await?;
        let mut state = model.new_context(16).await?;
        let tokens = [1, 7, 9, 3, 12, 5, 8];
        let mut reference = Vec::new();
        for end in [5, 6, 7] {
            reference.push(model.step_with_logits(&tokens[..end], &mut state).await?);
        }
        drop(state);
        drop(model);
        let parallel = Qwen3_5ParallelEngine::<f32>::simulated(&path, 0, 2, 1).await?;
        let mut context = parallel.new_context(16).await?;
        for (end, (expected_token, expected)) in [5, 6, 7].into_iter().zip(reference) {
            let (token, logits) = parallel
                .step_with_logits(&tokens[..end], &mut context)
                .await?;
            let max = logits
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("FP32 TP2 end={end}, max absolute logit error={max}");
            ensure!(
                max < 0.0001,
                "FP32 TP partitioning differs from complete computation"
            );
            ensure!(token == expected_token, "FP32 TP prediction differs");
        }
        Ok(())
    }

    #[test]
    fn expert_ownership_reuses_tp_ranks_and_preserves_whole_matrices() -> Result<()> {
        let config = super::super::config::tests::config();
        let partition = Partition {
            size: 8,
            rank: 3,
            ep_size: 8,
        };
        partition.local_config(&config)?;
        let data: Vec<_> = (0..256 * 6).collect();
        let local = partition.host(
            "layer.mlp.experts.gate_up_proj",
            HostTensor {
                data: data.clone(),
                shape: vec![256, 2, 3],
            },
            &config.text_config,
        )?;
        assert_eq!(local.shape, [32, 2, 3]);
        assert_eq!(local.data, data[96 * 6..128 * 6]);
        for ep_size in [0, 2, 4, 16] {
            assert!(Partition {
                ep_size,
                ..partition
            }
            .local_config(&config)
            .is_err());
        }
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires QWEN35_TEST_MODEL (tiny fixture or real checkpoint)"]
    async fn expert_shards_match_replicated_experts() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let path = std::path::PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
        let model = Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, 2, 1).await?;
        let mut state = model.new_context(16).await?;
        let tokens = [1, 7, 9, 3, 12, 5, 8];
        let mut reference = Vec::new();
        for end in [5, 6, 7] {
            reference.push(model.step_with_logits(&tokens[..end], &mut state).await?);
        }
        drop(state);
        drop(model);
        let parallel = Qwen3_5ParallelEngine::<bf16>::simulated(&path, 0, 2, 2).await?;
        let mut context = parallel.new_context(16).await?;
        assert!(parallel
            .step_with_logits(&[u32::MAX], &mut context)
            .await
            .is_err());
        assert!(context.is_valid());
        assert_eq!(context.ready_len(), 0);
        for (end, (expected_token, expected)) in [5, 6, 7].into_iter().zip(reference) {
            let (token, logits) = parallel
                .step_with_logits(&tokens[..end], &mut context)
                .await?;
            let max = logits
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("TP2/EP2 end={end}, max absolute error versus TP2/EP1={max}, token={token}");
            assert_eq!(token, expected_token);
            assert_eq!(
                logits, expected,
                "EP ownership changed expert computation or shared-expert weighting"
            );
            assert!(context.is_valid());
            assert_eq!(context.ready_len(), end);
        }
        Ok(())
    }

    #[tokio::test]
    async fn expert_kernels_zero_nonlocal_slots_including_an_empty_owner() -> Result<()> {
        use cutile::{
            api,
            tensor::{PartitionMut, Reshape, ToHostVec},
            tile_kernel::TileKernel,
        };
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;
        let ids = vec![0i32, 1, 3, 1, 3, 0, 1, 3];
        let selected = api::copy_host_vec_to_device(&Arc::new(ids.clone()))
            .schedule(&policy)?
            .await?
            .reshape(&[2, 4])?;
        for repeat in [4, 1] {
            let input: Vec<_> = (0..8 / repeat * 128)
                .map(|i| bf16::from_f32((i % 7) as f32 / 16.0))
                .collect();
            let x = api::copy_host_vec_to_device(&Arc::new(input.clone()))
                .schedule(&policy)?
                .await?
                .reshape(&[8 / repeat, 128])?;
            for owner in 0..4 {
                let value = bf16::from_f32((owner + 1) as f32 / 8.0);
                let weight = Arc::new(
                    api::copy_host_vec_to_device(&Arc::new(vec![value; 128 * 128]))
                        .schedule(&policy)?
                        .await?
                        .reshape(&[128, 128])?,
                );
                for mma in [false, true] {
                    let mut out = api::copy_host_vec_to_device(&Arc::new(vec![
                        bf16::from_f32(99.0);
                        8 * 128
                    ]))
                    .schedule(&policy)?
                    .await?
                    .reshape(&[8, 128])?;
                    let generics = vec![
                        bf16::DTYPE.to_string(),
                        "128".into(),
                        "128".into(),
                        "4".into(),
                    ];
                    // SAFETY: each local weight holds one complete 128x128 expert;
                    // IDs outside its global owner must write zeros without reading it.
                    unsafe {
                        if mma {
                            super::super::kernels::expert_mma_partition(
                                (&mut out).partition([1, 32]),
                                &x,
                                weight.clone(),
                                &selected,
                                repeat as i32,
                                owner as i32,
                            )
                            .generics(generics)
                            .schedule(&policy)?
                            .await?;
                        } else {
                            super::super::kernels::expert_partition(
                                (&mut out).partition([1, 32]),
                                &x,
                                weight.clone(),
                                &selected,
                                repeat as i32,
                                owner as i32,
                            )
                            .generics(generics)
                            .schedule(&policy)?
                            .await?;
                        }
                    }
                    let actual = out.to_host_vec().schedule(&policy)?.await?;
                    for row in 0..8 {
                        let expected = if ids[row] == owner as i32 {
                            bf16::from_f32(
                                input[row / repeat * 128..(row / repeat + 1) * 128]
                                    .iter()
                                    .map(|v| v.to_f32() * value.to_f32())
                                    .sum(),
                            )
                        } else {
                            bf16::ZERO
                        };
                        assert!(
                            actual[row * 128..(row + 1) * 128]
                                .iter()
                                .all(|v| v.to_bits() == expected.to_bits()),
                            "mma={mma}, repeat={repeat}, owner={owner}, row={row}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
