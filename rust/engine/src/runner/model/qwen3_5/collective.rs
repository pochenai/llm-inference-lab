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
                .map(|(handle, stream)| NcclRank {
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
        exec.retain(self.clone())?;
        KernelInputStored::retain(&&*tensor, exec)?;
        let pointer = tensor.device_pointer().cu_deviceptr();
        let stream = exec.get_cuda_stream();
        #[cfg(feature = "nccl")]
        if let Some(ranks) = &self.nccl {
            use cudarc::nccl::{result, sys};
            let worker = ranks
                .get(rank)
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
}
