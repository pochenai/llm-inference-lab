use std::sync::{Arc, Mutex};

use anyhow::{ensure, Result};
use cuda_async::{
    device_buffer::DeviceAllocation,
    device_operation::{DeviceOp, ExecutionContext},
};
use cutile::{
    api,
    cuda_core::{Context, DType, DeviceCopy},
    tensor::{Reshape, Tensor},
};

const MAX_IDLE: usize = 2;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
/// Model-local scratch accounting; excludes weights, KV/recurrent state and allocator reservation.
pub struct WorkspaceMetrics {
    /// Cumulative backing tensor allocations, including evicted workspaces.
    pub allocated_buffers: usize,
    pub cached_workspaces: usize,
    pub in_use_workspaces: usize,
    pub resident_bytes: usize,
}

struct Bank<T: DType> {
    activations: Vec<Arc<Slot<T>>>,
    floats: Vec<Arc<Slot<f32>>>,
    integers: Vec<Arc<Slot<i32>>>,
    bytes: Vec<Arc<Slot<u8>>>,
}

struct Workspace<T: DType> {
    rows: usize,
    tag: u32,
    context: Arc<Context>,
    banks: [Bank<T>; 3],
    bytes: usize,
}

struct PoolState<T: DType> {
    idle: Vec<Workspace<T>>,
    max_idle: usize,
    metrics: WorkspaceMetrics,
}

pub(super) struct WorkspacePool<T: DType> {
    state: Mutex<PoolState<T>>,
}

impl<T: DType> Default for WorkspacePool<T> {
    fn default() -> Self {
        Self::with_max_idle(MAX_IDLE)
    }
}

impl<T: DType> WorkspacePool<T> {
    pub(super) fn with_max_idle(max_idle: usize) -> Self {
        Self {
            state: Mutex::new(PoolState {
                idle: Vec::new(),
                max_idle,
                metrics: WorkspaceMetrics::default(),
            }),
        }
    }

    pub(super) fn metrics(&self) -> WorkspaceMetrics {
        self.state.lock().unwrap().metrics
    }

    /// Caller owns the submission; views and exec keep this checkout alive through completion.
    pub(super) unsafe fn acquire(
        self: &Arc<Self>,
        rows: usize,
        exec: &ExecutionContext,
    ) -> Result<Scratch<T>> {
        self.acquire_tagged(rows, 0, exec)
    }

    /// Acquire a workspace distinguished by `(rows, tag)` so distinct head/MTP/batch
    /// scratch layouts never collide on the same row count.
    pub(super) unsafe fn acquire_tagged(
        self: &Arc<Self>,
        rows: usize,
        tag: u32,
        exec: &ExecutionContext,
    ) -> Result<Scratch<T>> {
        let _range = crate::profiling::ScopedRange::new(c"qwen3_5.workspace.checkout");
        let mut state = self.state.lock().unwrap();
        let workspace = state
            .idle
            .iter()
            .position(|w| {
                w.rows == rows && w.tag == tag && w.context.cu_ctx() == exec.context().cu_ctx()
            })
            .map(|index| state.idle.swap_remove(index))
            .unwrap_or_else(|| Workspace {
                rows,
                tag,
                context: exec.context().clone(),
                bytes: 0,
                banks: std::array::from_fn(|_| Bank {
                    activations: Vec::new(),
                    floats: Vec::new(),
                    integers: Vec::new(),
                    bytes: Vec::new(),
                }),
            });
        state.metrics.cached_workspaces = state.idle.len();
        state.metrics.in_use_workspaces += 1;
        drop(state);
        let lease = Arc::new(Lease {
            workspace: Mutex::new(Some(workspace)),
            pool: self.clone(),
        });
        exec.retain(lease.clone())?;
        Ok(Scratch {
            lease,
            bank: 2,
            cursors: [0; 4],
        })
    }
}

struct Lease<T: DType> {
    workspace: Mutex<Option<Workspace<T>>>,
    pool: Arc<WorkspacePool<T>>,
}

impl<T: DType> Drop for Lease<T> {
    fn drop(&mut self) {
        let workspace = self.workspace.get_mut().unwrap().take().unwrap();
        let mut state = self.pool.state.lock().unwrap();
        state.metrics.in_use_workspaces -= 1;
        if state.idle.len() == state.max_idle {
            let evicted = state.idle.remove(0);
            state.metrics.resident_bytes -= evicted.bytes;
        }
        state.idle.push(workspace);
        state.metrics.cached_workspaces = state.idle.len();
    }
}

/// Global hidden/residual/head storage plus separate reusable DeltaNet/GQA layer banks.
/// Layer producers overwrite every valid scratch element; recurrent/KV state is separate.
pub(super) struct Scratch<T: DType> {
    lease: Arc<Lease<T>>,
    bank: usize,
    cursors: [usize; 4],
}

impl<T: DType + DeviceCopy> Scratch<T> {
    pub(super) fn reset(&mut self) {
        self.bank = 2;
        self.cursors = [0; 4];
    }

    pub(super) fn layer(&mut self, delta: bool) {
        self.bank = usize::from(!delta);
        self.cursors = [0; 4];
    }

    pub(super) fn head(&mut self) {
        self.bank = 2;
        // Hidden and residual are the first two global activation slots.
        self.cursors = [2, 0, 0, 0];
    }

    pub(super) unsafe fn activation(
        &mut self,
        shape: &[usize],
        exec: &ExecutionContext,
    ) -> Result<ScratchTensor<T, T>> {
        self.get(shape, exec, 0, |bank| &mut bank.activations)
    }
    pub(super) unsafe fn float(
        &mut self,
        shape: &[usize],
        exec: &ExecutionContext,
    ) -> Result<ScratchTensor<T, f32>> {
        self.get(shape, exec, 1, |bank| &mut bank.floats)
    }
    pub(super) unsafe fn integer(
        &mut self,
        shape: &[usize],
        exec: &ExecutionContext,
    ) -> Result<ScratchTensor<T, i32>> {
        self.get(shape, exec, 2, |bank| &mut bank.integers)
    }
    pub(super) unsafe fn byte(
        &mut self,
        shape: &[usize],
        exec: &ExecutionContext,
    ) -> Result<ScratchTensor<T, u8>> {
        self.get(shape, exec, 3, |bank| &mut bank.bytes)
    }

    unsafe fn get<O: DType + DeviceCopy>(
        &mut self,
        shape: &[usize],
        exec: &ExecutionContext,
        kind: usize,
        select: impl FnOnce(&mut Bank<T>) -> &mut Vec<Arc<Slot<O>>>,
    ) -> Result<ScratchTensor<T, O>> {
        let index = self.cursors[kind];
        self.cursors[kind] += 1;
        let tensor = {
            let mut slot = self.lease.workspace.lock().unwrap();
            let workspace = slot.as_mut().unwrap();
            let buffers = select(&mut workspace.banks[self.bank]);
            let added = if index == buffers.len() {
                let _range = crate::profiling::ScopedRange::new(c"qwen3_5.workspace.allocate");
                // Initialize on a miss; later producers overwrite scratch. Scalar
                // bias slots are read-only and retain their initial zero.
                let tensor = api::zeros::<O>(shape).execute(exec)?;
                let bytes = tensor.num_bytes();
                buffers.push(Arc::new(Slot {
                    shape: shape.to_vec(),
                    tensor: Mutex::new(Some(tensor)),
                }));
                bytes
            } else {
                0
            };
            let tensor = buffers[index].clone();
            ensure!(tensor.shape == shape, "scratch layout changed");
            workspace.bytes += added;
            if added != 0 {
                let mut state = self.lease.pool.state.lock().unwrap();
                state.metrics.allocated_buffers += 1;
                state.metrics.resident_bytes += added;
            }
            tensor
        };
        let value = tensor
            .tensor
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| anyhow::anyhow!("scratch slot is still borrowed"))?;
        Ok(ScratchTensor {
            tensor: Some(value),
            slot: tensor,
            _lease: self.lease.clone(),
        })
    }

    pub(super) fn retain(&self, exec: &ExecutionContext) -> Result<()> {
        exec.retain(self.lease.clone())?;
        Ok(())
    }
}

struct Slot<O: DType> {
    shape: Vec<usize>,
    tensor: Mutex<Option<Tensor<O>>>,
}

/// Moves the sole user-visible tensor owner out of a slot until its last CPU use.
/// Graph descriptors retain its storage without creating another mutable alias.
pub(super) struct ScratchTensor<T: DType, O: DType> {
    tensor: Option<Tensor<O>>,
    slot: Arc<Slot<O>>,
    _lease: Arc<Lease<T>>,
}

impl<T: DType, O: DType> std::ops::Deref for ScratchTensor<T, O> {
    type Target = Tensor<O>;
    fn deref(&self) -> &Self::Target {
        self.tensor.as_ref().unwrap()
    }
}
impl<T: DType, O: DType> std::ops::DerefMut for ScratchTensor<T, O> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.tensor.as_mut().unwrap()
    }
}
impl<T: DType, O: DType> ScratchTensor<T, O> {
    pub(super) fn reshape(mut self, shape: &[usize]) -> Result<Self> {
        // Validate before taking so an invalid reshape still returns its slot.
        ensure!(
            shape.iter().product::<usize>() == self.size(),
            "scratch reshape size mismatch"
        );
        self.tensor = Some(self.tensor.take().unwrap().reshape(shape)?);
        Ok(self)
    }

    pub(super) unsafe fn escape(self) -> Tensor<O> {
        let shape = self.shape().to_vec();
        let strides = self.strides().to_vec();
        // SAFETY: this owner holds both the unique slot and workspace checkout.
        // It returns the original tensor only after every escaped view has gone.
        Tensor::from_foreign(Arc::new(self), shape, strides)
    }
}
impl<T: DType, O: DType> Drop for ScratchTensor<T, O> {
    fn drop(&mut self) {
        if let Some(tensor) = self.tensor.take() {
            let tensor = if tensor.shape().iter().map(|&n| n as usize).eq(self
                .slot
                .shape
                .iter()
                .copied())
            {
                tensor
            } else {
                tensor.reshape(&self.slot.shape).unwrap()
            };
            *self.slot.tensor.lock().unwrap() = Some(tensor);
        }
    }
}
// SAFETY: the unique tensor and checkout own a stable allocation and context.
unsafe impl<T: DType, O: DType> DeviceAllocation for ScratchTensor<T, O> {
    fn device_ptr(&self) -> u64 {
        self.device_pointer().cu_deviceptr()
    }
    fn len_bytes(&self) -> usize {
        self.num_bytes()
    }
    fn context(&self) -> Arc<Context> {
        Tensor::context(self).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::model::{
        submission::{tests::Gate, SubmittedGpuWorkWithCompletion},
        ModelError,
    };
    use cuda_async::{
        device_operation::{value, with_context},
        scheduling_policies::{SchedulingPolicy, SingleStream},
    };
    use futures::{poll, FutureExt};
    use std::sync::atomic::Ordering;

    #[tokio::test]
    async fn banks_reuse_storage_without_aliasing_hidden_or_other_mixers() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;
        let pool = Arc::new(WorkspacePool::<f32>::default());
        with_context(|exec| {
            value(unsafe {
                (|| -> Result<()> {
                    let mut scratch = pool.acquire(1, exec)?;
                    let hidden = scratch.activation(&[8], exec)?;
                    let residual = scratch.activation(&[8], exec)?;
                    scratch.layer(true);
                    let delta = scratch.activation(&[8], exec)?;
                    let delta_ptr = delta.device_pointer().cu_deviceptr();
                    drop(delta);
                    scratch.layer(true);
                    assert_eq!(
                        scratch
                            .activation(&[8], exec)?
                            .device_pointer()
                            .cu_deviceptr(),
                        delta_ptr
                    );
                    scratch.layer(false);
                    let attention = scratch.activation(&[4], exec)?;
                    assert_ne!(attention.device_pointer().cu_deviceptr(), delta_ptr);
                    assert_ne!(hidden.device_pointer().cu_deviceptr(), delta_ptr);
                    assert_ne!(residual.device_pointer().cu_deviceptr(), delta_ptr);
                    scratch.head();
                    let last = scratch.activation(&[8], exec)?;
                    assert_ne!(
                        last.device_pointer().cu_deviceptr(),
                        hidden.device_pointer().cu_deviceptr()
                    );
                    scratch.reset();
                    assert!(scratch.activation(&[8], exec).is_err());
                    let hidden_ptr = hidden.device_pointer().cu_deviceptr();
                    drop((hidden, residual));
                    scratch.reset();
                    let reused_hidden = scratch.activation(&[8], exec)?;
                    assert_eq!(reused_hidden.device_pointer().cu_deviceptr(), hidden_ptr);
                    Ok(())
                })()
            })
        })
        .schedule(&policy)?
        .await??;
        assert_eq!(pool.metrics().allocated_buffers, 5);
        assert_eq!(pool.metrics().resident_bytes, (8 + 8 + 8 + 4 + 8) * 4);
        assert_eq!(pool.metrics().in_use_workspaces, 0);
        Ok(())
    }

    #[tokio::test]
    async fn gated_checkouts_survive_completion_and_escaped_views() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let context = Context::new(0)?;
        let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&context)?);
        let stream = policy.next_stream()?;
        let pool = Arc::new(WorkspacePool::<f32>::default());
        // Warm two independent checkouts and completion machinery before gating.
        let warm = with_context(|exec| {
            value(unsafe {
                (|| -> Result<Vec<Tensor<f32>>> {
                    (0..2)
                        .map(|_| {
                            pool.acquire(1, exec)?
                                .activation(&[8], exec)
                                .map(|t| t.escape())
                        })
                        .collect()
                })()
            })
        })
        .schedule(&policy)?
        .await??;
        drop(warm);
        SubmittedGpuWorkWithCompletion::submit(&policy, |_| ())
            .await?
            .gpu_completion
            .await?;
        assert_eq!(pool.metrics().cached_workspaces, 2);
        let first_gate = Gate::arm(&stream)?;
        let first_expired = first_gate.expired.clone();
        let retained = pool.clone();
        let first = SubmittedGpuWorkWithCompletion::submit(&policy, move |exec| {
            unsafe {
                retained
                    .acquire(1, exec)?
                    .activation(&[8], exec)
                    .map(|t| t.escape())
            }
            .map_err(|e| ModelError::Execution(e.to_string()))
        })
        .await?;
        let first_tensor = first.output?;
        let mut first_done = first.gpu_completion.boxed();
        assert!(poll!(&mut first_done).is_pending());
        let second_gate = Gate::arm(&stream)?;
        let second_expired = second_gate.expired.clone();
        let retained = pool.clone();
        let second = SubmittedGpuWorkWithCompletion::submit(&policy, move |exec| {
            unsafe {
                retained
                    .acquire(1, exec)?
                    .activation(&[8], exec)
                    .map(|t| t.escape())
            }
            .map_err(|e| ModelError::Execution(e.to_string()))
        })
        .await?;
        let second_tensor = second.output?;
        let mut second_done = second.gpu_completion.boxed();
        assert!(poll!(&mut second_done).is_pending());
        assert_ne!(
            first_tensor.device_pointer().cu_deviceptr(),
            second_tensor.device_pointer().cu_deviceptr()
        );
        assert_eq!(pool.metrics().allocated_buffers, 2);
        assert_eq!(pool.metrics().in_use_workspaces, 2);
        drop(first_gate);
        first_done.await?;
        assert!(
            !first_expired.load(Ordering::Acquire),
            "first GPU gate expired"
        );
        assert!(poll!(&mut second_done).is_pending());
        assert_eq!(
            pool.metrics().in_use_workspaces,
            2,
            "escaped view must retain checkout"
        );
        drop(first_tensor);
        assert_eq!(pool.metrics().in_use_workspaces, 1);
        drop(second_gate);
        second_done.await?;
        assert!(
            !second_expired.load(Ordering::Acquire),
            "second GPU gate expired"
        );
        drop(second_tensor);
        assert_eq!(pool.metrics().in_use_workspaces, 0);
        assert_eq!(pool.metrics().cached_workspaces, 2);
        Ok(())
    }
}
