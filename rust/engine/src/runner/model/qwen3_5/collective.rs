//! Collective ordering shared by the rank workers of one execution domain.

use std::{
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Result};
use cuda_async::device_operation::ExecutionContext;
use cutile::{
    core::bf16,
    cuda_core::{memcpy_dtoh_async, memcpy_htod_async},
    tensor::{KernelInputStored, Tensor},
    DType,
};

struct Round {
    generation: u64,
    inputs: Vec<Option<Vec<f32>>>,
    result: Arc<Vec<f32>>,
    failure: Option<String>,
}

pub(super) struct Collective {
    round: Mutex<Round>,
    changed: Condvar,
    #[cfg(test)]
    warm_only: bool,
    #[cfg(feature = "nccl")]
    nccl: Option<Vec<NcclRank>>,
}

impl Collective {
    pub fn simulated(size: usize) -> Self {
        Self {
            round: Mutex::new(Round {
                generation: 0,
                inputs: vec![None; size],
                result: Arc::default(),
                failure: None,
            }),
            changed: Condvar::new(),
            #[cfg(test)]
            warm_only: false,
            #[cfg(feature = "nccl")]
            nccl: None,
        }
    }

    #[cfg(feature = "nccl")]
    pub fn nccl(streams: &[Arc<cutile::cuda_core::Stream>]) -> Result<Self> {
        use cudarc::nccl::result;
        let devices = streams
            .iter()
            .map(|stream| i32::try_from(stream.context().ordinal()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        ensure!(
            !devices.is_empty() && devices.len() <= i32::MAX as usize,
            "invalid NCCL world size"
        );
        ensure!(
            devices
                .iter()
                .enumerate()
                .all(|(index, device)| !devices[..index].contains(device)),
            "NCCL ranks require distinct physical GPUs; use simulation for one GPU"
        );
        let mut handles = vec![std::ptr::null_mut(); streams.len()];
        // SAFETY: NCCL writes one communicator per listed device. init_all creates
        // primary contexts, matching cutile's Context::new device contexts.
        let status = unsafe {
            result::comm_init_all(handles.as_mut_ptr(), devices.len() as i32, devices.as_ptr())
        };
        if !matches!(status, Ok(result::NcclStatus::Success)) {
            for handle in handles.into_iter().filter(|handle| !handle.is_null()) {
                unsafe {
                    let _ = result::comm_abort(handle);
                }
            }
            bail!("NCCL communicator initialization did not complete successfully");
        }
        let mut collective = Self::simulated(streams.len());
        collective.nccl = Some(
            handles
                .into_iter()
                .zip(streams)
                .enumerate()
                .map(|(rank, (handle, stream))| NcclRank {
                    rank,
                    // Handles never escape; rank-local enqueue and teardown are serialized.
                    handle: Mutex::new(handle as usize),
                    stream: stream.clone(),
                })
                .collect(),
        );
        Ok(collective)
    }

    pub fn check(&self) -> Result<()> {
        let round = self.round.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(error) = &round.failure {
            bail!("parallel domain failed: {error}");
        }
        Ok(())
    }

    pub fn abort(&self, error: String) {
        let mut round = self.round.lock().unwrap_or_else(|error| error.into_inner());
        round.failure.get_or_insert(error);
        self.changed.notify_all();
        drop(round);
        #[cfg(feature = "nccl")]
        if let Some(ranks) = &self.nccl {
            for worker in ranks {
                let mut handle = worker.handle.lock().unwrap();
                if *handle != 0 {
                    let _ = worker.stream.context().bind_to_thread();
                    unsafe {
                        let _ = cudarc::nccl::result::comm_abort(
                            *handle as cudarc::nccl::sys::ncclComm_t,
                        );
                    }
                    *handle = 0;
                }
            }
        }
    }

    fn sum(&self, rank: usize, input: Vec<f32>) -> Result<Arc<Vec<f32>>> {
        let deadline = Instant::now() + Duration::from_secs(120);
        let mut round = self.round.lock().unwrap();
        if let Some(error) = &round.failure {
            bail!("parallel domain failed: {error}");
        }
        ensure!(
            rank < round.inputs.len() && round.inputs[rank].is_none(),
            "invalid or duplicate collective rank"
        );
        let generation = round.generation;
        round.inputs[rank] = Some(input);
        if round.inputs.iter().all(Option::is_some) {
            let count = round.inputs[0].as_ref().unwrap().len();
            if !round
                .inputs
                .iter()
                .all(|input| input.as_ref().unwrap().len() == count)
            {
                round.failure = Some("collective buffer sizes differ".into());
            } else {
                let mut result = vec![0.0; count];
                for input in &mut round.inputs {
                    for (sum, value) in result.iter_mut().zip(input.take().unwrap()) {
                        *sum += value;
                    }
                }
                round.result = Arc::new(result);
                round.generation += 1;
            }
            self.changed.notify_all();
        }
        while round.generation == generation && round.failure.is_none() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                round.failure = Some(format!(
                    "collective generation {generation} timed out waiting for all ranks"
                ));
                self.changed.notify_all();
                break;
            }
            round = self.changed.wait_timeout(round, remaining).unwrap().0;
        }
        if let Some(error) = &round.failure {
            bail!("parallel domain failed: {error}");
        }
        Ok(round.result.clone())
    }

    /// Caller exclusively owns the contiguous buffer and orders all producers and
    /// consumers on exec; the submission retains the storage through completion.
    pub unsafe fn all_reduce<T: DType>(
        self: &Arc<Self>,
        rank: usize,
        tensor: &mut Tensor<T>,
        exec: &ExecutionContext,
    ) -> Result<()> {
        ensure!(
            !exec.is_recording(),
            "parallel graph replay is not supported"
        );
        ensure!(
            tensor.is_contiguous(),
            "collective requires contiguous storage"
        );
        #[cfg(test)]
        if self.warm_only {
            return Ok(());
        }
        exec.retain(self.clone())?;
        KernelInputStored::retain(&&*tensor, exec)?;
        let pointer = tensor.device_pointer().cu_deviceptr();
        let stream = exec.get_cuda_stream();
        #[cfg(feature = "nccl")]
        if let Some(ranks) = &self.nccl {
            use cudarc::nccl::{result, sys};
            let worker = ranks
                .iter()
                .find(|worker| worker.rank == rank)
                .ok_or_else(|| anyhow::anyhow!("invalid NCCL rank"))?;
            ensure!(
                stream.cu_stream() == worker.stream.cu_stream(),
                "NCCL rank stream changed"
            );
            stream.context().bind_to_thread()?;
            let dtype = if T::DTYPE == bf16::DTYPE {
                sys::ncclDataType_t::ncclBfloat16
            } else if T::DTYPE == f32::DTYPE {
                sys::ncclDataType_t::ncclFloat32
            } else {
                bail!("NCCL supports BF16 and FP32 activations here");
            };
            let handle = worker.handle.lock().unwrap();
            ensure!(*handle != 0, "NCCL rank was aborted");
            let status = result::all_reduce(
                pointer as *const _,
                pointer as *mut _,
                tensor.size(),
                dtype,
                sys::ncclRedOp_t::ncclSum,
                *handle as sys::ncclComm_t,
                stream.cu_stream().cast(),
            );
            ensure!(
                matches!(status, Ok(result::NcclStatus::Success)),
                "NCCL all-reduce enqueue failed"
            );
            return Ok(());
        }
        macro_rules! reduce {
            ($ty:ty, $zero:expr, $read:expr, $write:expr) => {{
                let mut host = vec![$zero; tensor.size()];
                memcpy_dtoh_async::<$ty>(host.as_mut_ptr(), pointer, host.len(), stream)?;
                // Host reduction intentionally completes the producer stream.
                // shortcut: correctness simulator only; use NCCL on distinct GPUs.
                if let Err(error) = stream.synchronize() {
                    std::mem::forget(host);
                    return Err(error.into());
                }
                let input = host.into_iter().map($read).collect();
                let sum = self.sum(rank, input)?;
                let values = Arc::new(sum.iter().copied().map($write).collect::<Vec<$ty>>());
                exec.retain(values.clone())?;
                memcpy_htod_async::<$ty>(pointer, values.as_ptr(), values.len(), stream)?;
            }};
        }
        if T::DTYPE == bf16::DTYPE {
            reduce!(
                bf16,
                bf16::ZERO,
                |value: bf16| value.to_f32(),
                bf16::from_f32
            );
        } else if T::DTYPE == f32::DTYPE {
            reduce!(f32, 0.0f32, |value| value, |value| value);
        } else {
            bail!("parallel execution supports BF16 and FP32 only");
        }
        Ok(())
    }
}

#[cfg(feature = "nccl")]
struct NcclRank {
    // Communicator-local rank; a process may own only one sparse member.
    rank: usize,
    handle: Mutex<usize>,
    stream: Arc<cutile::cuda_core::Stream>,
}

#[cfg(feature = "nccl")]
impl Drop for NcclRank {
    fn drop(&mut self) {
        use cudarc::nccl::{result, sys};
        let handle = *self.handle.get_mut().unwrap();
        if handle != 0 {
            // The collective must outlive all its submissions. Abort also frees
            // the communicator if a failed peer prevented normal completion.
            let _ = self.stream.context().bind_to_thread();
            unsafe {
                let _ = result::comm_abort(handle as sys::ncclComm_t);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_reduce_rank_order_and_abort_wakes_waiters() -> Result<()> {
        let collective = Arc::new(Collective::simulated(2));
        std::thread::scope(|scope| -> Result<()> {
            let other = collective.clone();
            let (ready, received) = std::sync::mpsc::channel();
            let worker = scope.spawn(move || -> Result<()> {
                assert_eq!(&*other.sum(1, vec![2., 3.])?, &[3., 7.]);
                assert_eq!(&*other.sum(1, vec![8.])?, &[13.]);
                ready.send(())?;
                assert!(other.sum(1, vec![0.]).is_err());
                Ok(())
            });
            assert_eq!(&*collective.sum(0, vec![1., 4.])?, &[3., 7.]);
            assert_eq!(&*collective.sum(0, vec![5.])?, &[13.]);
            received.recv()?;
            collective.abort("rank failure".into());
            assert!(collective.check().is_err());
            worker.join().unwrap()?;
            Ok(())
        })
    }

    #[test]
    fn inconsistent_sizes_fail_every_rank() {
        let collective = Collective::simulated(2);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| collective.sum(1, vec![1., 2.]));
            assert!(collective.sum(0, vec![3.]).is_err());
            assert!(worker.join().unwrap().is_err());
        });
    }
}

#[cfg(all(test, feature = "nccl"))]
mod nccl_tests {
    use super::*;
    use crate::runner::model::submission::{tests::Gate, SubmittedGpuWorkWithCompletion};
    use cuda_async::{
        device_operation::DeviceOp,
        scheduling_policies::{SchedulingPolicy, SingleStream},
    };
    use cutile::{api, cuda_core::Context, tensor::ToHostVec};
    use futures::{poll, FutureExt};
    use std::sync::atomic::Ordering;

    #[tokio::test]
    async fn nccl_submission_retains_communicator_until_gpu_completion() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let device = Context::new(0)?;
        let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
        let stream = policy.next_stream()?;
        let collective = Arc::new(Collective::nccl(&[stream.clone()])?);
        let mut values = api::copy_host_vec_to_device(&Arc::new(vec![1f32; 128]))
            .schedule(&policy)?
            .await?;
        let mut half = api::copy_host_vec_to_device(&Arc::new(vec![bf16::ONE; 128]))
            .schedule(&policy)?
            .await?;
        // Initialize both reduction dtypes and completion machinery before a gate.
        let warm_collective = collective.clone();
        let warm = SubmittedGpuWorkWithCompletion::submit(&policy, move |exec| -> Result<_> {
            unsafe {
                warm_collective.all_reduce(0, &mut values, exec)?;
                warm_collective.all_reduce(0, &mut half, exec)?;
            }
            Ok((values, half))
        })
        .await?;
        let (mut values, half) = warm.output?;
        warm.gpu_completion.await?;
        assert_eq!(half.to_host_vec().sync_on(&stream)?, vec![bf16::ONE; 128]);
        let weak = Arc::downgrade(&collective);
        let gate = Gate::arm(&stream)?;
        let expired = gate.expired.clone();
        let work = SubmittedGpuWorkWithCompletion::submit(&policy, move |exec| -> Result<_> {
            unsafe {
                collective.all_reduce(0, &mut values, exec)?;
            }
            Ok(values)
        })
        .await?;
        let output = work.output?;
        let mut done = work.gpu_completion.boxed();
        assert!(poll!(&mut done).is_pending());
        assert!(
            weak.upgrade().is_some(),
            "NCCL communicator was released before stream completion"
        );
        drop(gate);
        done.await?;
        assert!(
            !expired.load(Ordering::Acquire),
            "NCCL submission gate expired"
        );
        assert!(weak.upgrade().is_none());
        assert_eq!(output.to_host_vec().sync_on(&stream)?, vec![1f32; 128]);
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires isolated NCCL >=2.30 for experimental two-process ranks on one GPU"]
    async fn nccl_two_processes_share_one_gpu() -> Result<()> {
        use cudarc::nccl::{result, sys};
        use std::{
            process::{Child, Command},
            time::{Duration, Instant},
        };
        const WORKER: &str = "LLM_LAB_NCCL_PROBE_RANK";
        const ID_FILE: &str = "LLM_LAB_NCCL_PROBE_ID";
        const MODEL: &str = "LLM_LAB_NCCL_PROBE_MODEL";
        let version = result::get_nccl_version()
            .map_err(|error| anyhow::anyhow!("NCCL version query failed: {}", error.0 as i32))?;
        ensure!(
            version >= 23000,
            "multi-rank GPU probe requires NCCL >=2.30, found {version}"
        );
        if let Ok(rank) = std::env::var(WORKER) {
            let rank: i32 = rank.parse()?;
            ensure!((0..2).contains(&rank), "invalid probe rank");
            let bytes = std::fs::read(std::env::var(ID_FILE)?)?;
            let internal: Vec<_> = bytes
                .into_iter()
                .map(|value| value as std::ffi::c_char)
                .collect();
            let id = sys::ncclUniqueId {
                internal: internal
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("invalid NCCL unique ID size"))?,
            };
            let device = Context::new(0)?;
            let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&device)?);
            let stream = policy.next_stream()?;
            device.bind_to_thread()?;
            let mut handle = std::ptr::null_mut();
            // Each process owns one rank/context. NCCL >=2.30 explicitly enables
            // this shared-device experiment; the parent bounds process lifetime.
            let status = unsafe { result::comm_init_rank(&mut handle, 2, id, rank) };
            let worker = NcclRank {
                rank: rank as usize,
                handle: Mutex::new(handle as usize),
                stream: stream.clone(),
            };
            ensure!(
                matches!(status, Ok(result::NcclStatus::Success)) && !handle.is_null(),
                "NCCL rank initialization failed"
            );
            let mut collective = Collective::simulated(1);
            collective.nccl = Some(vec![worker]);
            let collective = Arc::new(collective);
            for count in [1, 127, 128, 257] {
                let input: Vec<_> = (0..count)
                    .map(|index| rank as f32 + 1.0 + (index % 8) as f32 / 8.0)
                    .collect();
                let expected: Vec<_> = (0..count)
                    .map(|index| 3.0 + (index % 8) as f32 / 4.0)
                    .collect();
                let mut values = api::copy_host_vec_to_device(&Arc::new(input.clone()))
                    .schedule(&policy)?
                    .await?;
                cuda_async::device_operation::with_context(|exec| {
                    cuda_async::device_operation::value(unsafe {
                        collective.all_reduce(rank as usize, &mut values, exec)
                    })
                })
                .schedule(&policy)?
                .await??;
                assert_eq!(values.to_host_vec().schedule(&policy)?.await?, expected);
                let mut values = api::copy_host_vec_to_device(&Arc::new(
                    input.into_iter().map(bf16::from_f32).collect(),
                ))
                .schedule(&policy)?
                .await?;
                cuda_async::device_operation::with_context(|exec| {
                    cuda_async::device_operation::value(unsafe {
                        collective.all_reduce(rank as usize, &mut values, exec)
                    })
                })
                .schedule(&policy)?
                .await??;
                let actual = values.to_host_vec().schedule(&policy)?.await?;
                assert_eq!(
                    actual.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
                    expected
                );
            }
            eprintln!("native NCCL {version}: rank {rank}/2 passed FP32/BF16 all-reduce on GPU 0");

            if let Some(model_path) = std::env::var_os(MODEL) {
                use crate::runner::model::qwen3_5::{
                    parallel::{Partition, Replicas},
                    Qwen3_5Engine,
                };
                let mut warm = Collective::simulated(1);
                warm.warm_only = true;
                let warm = Arc::new(warm);
                let mut model = Qwen3_5Engine::<bf16>::load_partition(
                    std::path::Path::new(&model_path),
                    &policy,
                    Partition {
                        size: 2,
                        attention_size: 2,
                        rank: rank as usize,
                        ep_size: 2,
                    },
                    Some(warm.clone()),
                    Some(warm),
                    &mut Replicas::default(),
                )
                .await?;
                let tokens = [1, 7, 9, 3, 12, 5, 8];
                {
                    // Compile modules and allocate scratch for both shapes before
                    // any model collective can block a stream on its peer.
                    let mut state = model.new_context(16).await?;
                    for end in [5, 6, 7] {
                        model.step_with_logits(&tokens[..end], &mut state).await?;
                    }
                }
                model.test_collectives(collective.clone());
                let mut state = model.new_context(16).await?;
                for end in [5, 6, 7] {
                    let (token, logits) =
                        model.step_with_logits(&tokens[..end], &mut state).await?;
                    let path = std::path::PathBuf::from(std::env::var(ID_FILE)?)
                        .with_file_name(format!("rank-{rank}-{end}.f32"));
                    let bytes: Vec<_> = logits
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect();
                    std::fs::write(path, bytes)?;
                    eprintln!("native NCCL rank={rank}, model end={end}, token={token}");
                }
            }
            // Local CUDA completion is not peer completion. Keep both native
            // communicators alive until each process has drained its own stream.
            let id_path = std::path::PathBuf::from(std::env::var(ID_FILE)?);
            std::fs::write(id_path.with_file_name(format!("rank-{rank}.done")), [])?;
            let peer_done = id_path.with_file_name(format!("rank-{}.done", 1 - rank));
            let peer_deadline = Instant::now() + Duration::from_secs(90);
            while !peer_done.try_exists()? {
                ensure!(
                    Instant::now() < peer_deadline,
                    "peer did not complete before NCCL teardown"
                );
                std::thread::sleep(Duration::from_millis(20));
            }
            return Ok(());
        }
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("unique-id.bin");
        let id = result::get_uniqueid()
            .map_err(|error| anyhow::anyhow!("NCCL unique ID failed: {}", error.0 as i32))?;
        std::fs::write(&path, id.internal.map(|value| value as u8))?;
        struct Workers(Vec<Child>);
        impl Drop for Workers {
            fn drop(&mut self) {
                for worker in &mut self.0 {
                    let _ = worker.kill();
                    let _ = worker.wait();
                }
            }
        }
        let mut workers = Workers(Vec::new());
        for rank in 0..2 {
            workers.0.push(Command::new(std::env::current_exe()?)
                .args(["--exact", "runner::model::qwen3_5::collective::nccl_tests::nccl_two_processes_share_one_gpu", "--ignored", "--nocapture"])
                .env(WORKER, rank.to_string()).env(ID_FILE, &path)
                .env("NCCL_MULTI_RANK_GPU_ENABLE", "1").env("NCCL_MAX_CTAS", "2")
                .env("NCCL_NVLS_ENABLE", "0").env("NCCL_NET_GDR_LEVEL", "LOC")
                .spawn()?);
        }
        let deadline = Instant::now()
            + Duration::from_secs(if std::env::var_os(MODEL).is_some() {
                600
            } else {
                90
            });
        loop {
            let mut finished = 0;
            for worker in &mut workers.0 {
                if let Some(status) = worker.try_wait()? {
                    ensure!(status.success(), "NCCL probe worker failed: {status}");
                    finished += 1;
                }
            }
            if finished == 2 {
                break;
            }
            ensure!(
                Instant::now() < deadline,
                "two-process NCCL probe timed out; workers will be terminated"
            );
            // Poll subprocess exit, not GPU submission ordering. Drop kills both
            // workers on any failure so a blocked NCCL rank cannot outlive a test.
            std::thread::sleep(Duration::from_millis(20));
        }

        if let Some(model_path) = std::env::var_os(MODEL) {
            use crate::runner::model::{Qwen3_5ParallelConfig, Qwen3_5ParallelEngine};
            let model = Qwen3_5ParallelEngine::<bf16>::simulated(
                std::path::Path::new(&model_path),
                0,
                Qwen3_5ParallelConfig {
                    tp_size: 2,
                    attention_tp_size: 2,
                    ep_size: 2,
                },
            )
            .await?;
            let mut state = model.new_context(16).await?;
            let tokens = [1, 7, 9, 3, 12, 5, 8];
            for end in [5, 6, 7] {
                let (_, expected) = model.step_with_logits(&tokens[..end], &mut state).await?;
                for rank in 0..2 {
                    let bytes =
                        std::fs::read(directory.path().join(format!("rank-{rank}-{end}.f32")))?;
                    ensure!(
                        bytes.len() == expected.len() * 4,
                        "native model logit size differs"
                    );
                    let actual: Vec<_> = bytes
                        .chunks_exact(4)
                        .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
                        .collect();
                    let max = actual
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    eprintln!("native/model comparison rank={rank}, end={end}, maximum logit difference={max}");
                    ensure!(
                        actual == expected,
                        "native model differs from host-reduction simulation"
                    );
                }
            }
        }
        Ok(())
    }
}
