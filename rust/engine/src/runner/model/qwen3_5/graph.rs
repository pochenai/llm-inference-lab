use super::state::Qwen3_5ExecutionView;
use anyhow::{ensure, Result};
use cuda_async::{
    cuda_graph::CudaGraph,
    device_operation::{DeviceOp, ExecutionContext},
};
use cutile::{
    cuda_core::{memcpy_htod_async, DType, Event, IntoResult, PinnedHostBuffer, Stream},
    tensor::Tensor,
};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

pub(super) type ComputeOutput = (Tensor<f32>, Tensor<i32>);
pub(super) enum Execution<'a, 'b, T: DType> {
    Eager(&'a mut Qwen3_5ExecutionView<'b, T>),
    Graph(&'a GraphData<T>),
}

pub(super) struct GraphCacheStorage<T: DType> {
    pub layers: Vec<(Arc<Tensor<T>>, Arc<Tensor<T>>)>,
    pub table: Arc<Tensor<i32>>,
}

pub(super) struct GraphData<T: DType> {
    pub ids: Tensor<u32>,
    /// [position, table offset, conv_0, recurrent_0, ...]. Addresses change per request.
    pub metadata: Tensor<u64>,
    pub cache: GraphCacheStorage<T>,
    pub shared_moe: Option<Arc<SharedMoeGraph<T>>>,
}

pub(super) struct SharedMoeLayerGraph {
    pub graph: Arc<CudaGraph<Result<usize>>>,
    /// Borrowed from `graph`'s capture; valid while that owner is retained.
    pub raw_graph: usize,
    pub fork: Event,
    pub join: Event,
}

/// Fixed private buffers used by the shared branches in one captured decode graph.
pub(super) struct SharedMoeGraph<T: DType> {
    pub input: Tensor<T>,
    pub _activation: Tensor<T>,
    pub output: Tensor<T>,
    pub gate: Tensor<T>,
    pub _bias: Tensor<T>,
    pub stream: Arc<Stream>,
    pub layers: Vec<SharedMoeLayerGraph>,
}

/// Adds a retained child graph to the active multi-stream capture at `stream`.
/// The caller keeps the child graph owner alive through parent capture and replay.
pub(super) unsafe fn insert_child_graph_node(stream: &Stream, child_graph: usize) -> Result<()> {
    use cutile::cuda_core::sys;

    let mut status = sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE;
    let mut id = 0;
    let mut parent = std::ptr::null_mut();
    let mut dependencies = std::ptr::null();
    let mut dependency_count = 0;
    sys::cuStreamGetCaptureInfo_v3(
        stream.cu_stream(),
        &mut status,
        &mut id,
        &mut parent,
        &mut dependencies,
        std::ptr::null_mut(),
        &mut dependency_count,
    )
    .result()?;
    ensure!(
        status == sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE
            && !parent.is_null()
            && child_graph != 0,
        "alternate CUDA stream is not part of the parent graph capture"
    );

    // CUDA keeps `dependencies` valid until the next operation on this stream.
    let mut node = std::mem::MaybeUninit::uninit();
    sys::cuGraphAddChildGraphNode(
        node.as_mut_ptr(),
        parent,
        dependencies,
        dependency_count,
        child_graph as sys::CUgraph,
    )
    .result()?;
    let mut node = node.assume_init();
    sys::cuStreamUpdateCaptureDependencies_v2(
        stream.cu_stream(),
        &mut node,
        std::ptr::null(),
        1,
        sys::CUstreamUpdateCaptureDependencies_flags_enum_CU_STREAM_SET_CAPTURE_DEPENDENCIES,
    )
    .result()?;
    Ok(())
}

pub(super) fn capture_graph_handle(stream: &Stream) -> Result<usize> {
    use cutile::cuda_core::sys;

    let mut status = sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE;
    let mut id = 0;
    let mut graph = std::ptr::null_mut();
    let mut dependency_count = 0;
    unsafe {
        sys::cuStreamGetCaptureInfo_v3(
            stream.cu_stream(),
            &mut status,
            &mut id,
            &mut graph,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut dependency_count,
        )
        .result()?;
    }
    ensure!(
        status == sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE
            && !graph.is_null(),
        "CUDA child stream is not capturing"
    );
    Ok(graph as usize)
}

pub(super) struct DecodeGraph<T: DType> {
    pub key: usize,
    pub data: GraphData<T>,
    pub graph: CudaGraph<Result<ComputeOutput>>,
    pub logits: Arc<Tensor<f32>>,
    pub token: Arc<Tensor<i32>>,
    pub host_metadata: PinnedHostBuffer<u64>,
    pub host_id: PinnedHostBuffer<u32>,
}

impl<T: DType> DecodeGraph<T> {
    /// Caller has the matching pending KV write view and retains every addressed state.
    pub unsafe fn replay(
        self: &Arc<Self>,
        token: u32,
        metadata: &[u64],
        exec: &ExecutionContext,
    ) -> Result<()> {
        ensure!(
            exec.context().cu_ctx() == self.data.ids.context().cu_ctx(),
            "graph replay CUDA context mismatch"
        );
        ensure!(
            metadata.len() == self.data.metadata.size(),
            "graph metadata size mismatch"
        );
        exec.retain(self.clone())?;
        std::ptr::copy_nonoverlapping(
            metadata.as_ptr(),
            self.host_metadata.as_ptr().cast_mut(),
            metadata.len(),
        );
        self.host_id.as_ptr().cast_mut().write(token);
        memcpy_htod_async(
            self.data.metadata.device_pointer().cu_deviceptr(),
            self.host_metadata.as_ptr(),
            metadata.len(),
            exec.get_cuda_stream(),
        )?;
        memcpy_htod_async(
            self.data.ids.device_pointer().cu_deviceptr(),
            self.host_id.as_ptr(),
            1,
            exec.get_cuda_stream(),
        )?;
        self.graph.launch().execute(exec)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct CudaGraphMetrics {
    pub captures: u64,
    pub replays: u64,
    pub cached_graphs: usize,
}

pub(super) struct DecodeGraphs<T: DType> {
    entries: Mutex<Vec<Arc<DecodeGraph<T>>>>,
    captures: AtomicU64,
    replays: AtomicU64,
}
impl<T: DType> Default for DecodeGraphs<T> {
    fn default() -> Self {
        Self {
            entries: Mutex::default(),
            captures: AtomicU64::new(0),
            replays: AtomicU64::new(0),
        }
    }
}
impl<T: DType> DecodeGraphs<T> {
    fn idle(entry: &Arc<DecodeGraph<T>>) -> bool {
        Arc::strong_count(entry) == 1
            && Arc::strong_count(&entry.logits) == 1
            && Arc::strong_count(&entry.token) == 1
    }
    pub fn acquire(
        &self,
        key: usize,
        build: impl FnOnce() -> Result<DecodeGraph<T>>,
    ) -> Result<Arc<DecodeGraph<T>>> {
        {
            let entries = self.entries.lock().unwrap();
            if let Some(entry) = entries.iter().find(|e| e.key == key && Self::idle(e)) {
                return Ok(entry.clone());
            }
        }
        let entry = Arc::new(build()?);
        self.captures.fetch_add(1, Ordering::Relaxed);
        let mut entries = self.entries.lock().unwrap();
        if entries.len() == 4 {
            if let Some(index) = entries.iter().position(Self::idle) {
                entries.swap_remove(index);
            }
        }
        if entries.len() < 4 {
            entries.push(entry.clone());
        }
        Ok(entry)
    }
    pub fn replayed(&self) {
        self.replays.fetch_add(1, Ordering::Relaxed);
    }
    pub fn metrics(&self) -> CudaGraphMetrics {
        CudaGraphMetrics {
            captures: self.captures.load(Ordering::Relaxed),
            replays: self.replays.load(Ordering::Relaxed),
            cached_graphs: self.entries.lock().unwrap().len(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PackedGraphKey {
    pub pool_key: usize,
    pub batch_size: usize,
    pub rows: usize,
    pub head_mode: u8,
    pub is_verify: bool,
}

pub(super) struct PackedGraphData<T: DType> {
    pub ids: Tensor<u32>,
    pub req_offsets: Tensor<i32>,
    pub last_row_indices: Tensor<i32>,
    pub row_positions: Tensor<i32>,
    pub row_table_offsets: Tensor<i32>,
    pub delta_live_ptrs: Tensor<u64>,
    pub delta_snap_ptrs: Tensor<u64>,
    pub cache: GraphCacheStorage<T>,
}

pub(super) type PackedComputeOutput<T> = (Tensor<f32>, Tensor<i32>, Option<Tensor<T>>);

pub(super) struct PackedGraph<T: DType> {
    pub key: PackedGraphKey,
    pub data: PackedGraphData<T>,
    pub graph: CudaGraph<Result<PackedComputeOutput<T>>>,
    pub token: Arc<Tensor<i32>>,
    pub hidden: Option<Arc<Tensor<T>>>,
    pub host_ids: PinnedHostBuffer<u32>,
    pub host_req_offsets: PinnedHostBuffer<i32>,
    pub host_last_row_indices: PinnedHostBuffer<i32>,
    pub host_row_positions: PinnedHostBuffer<i32>,
    pub host_row_table_offsets: PinnedHostBuffer<i32>,
    pub host_delta_live_ptrs: PinnedHostBuffer<u64>,
    pub host_delta_snap_ptrs: PinnedHostBuffer<u64>,
}

impl<T: DType> PackedGraph<T> {
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn replay(
        self: &Arc<Self>,
        ids: &[u32],
        req_offsets: &[i32],
        last_row_indices: &[i32],
        row_positions: &[i32],
        row_table_offsets: &[i32],
        delta_live_ptrs: &[u64],
        delta_snap_ptrs: &[u64],
        exec: &ExecutionContext,
    ) -> Result<()> {
        ensure!(
            exec.context().cu_ctx() == self.data.ids.context().cu_ctx(),
            "packed graph replay CUDA context mismatch"
        );
        ensure!(
            ids.len() == self.data.ids.size()
                && req_offsets.len() == self.data.req_offsets.size()
                && last_row_indices.len() == self.data.last_row_indices.size()
                && row_positions.len() == self.data.row_positions.size()
                && row_table_offsets.len() == self.data.row_table_offsets.size()
                && delta_live_ptrs.len() == self.data.delta_live_ptrs.size()
                && delta_snap_ptrs.len() == self.data.delta_snap_ptrs.size(),
            "packed graph input slice size mismatch"
        );
        exec.retain(self.clone())?;
        let stream = exec.get_cuda_stream();
        macro_rules! stage_and_copy {
            ($src:expr, $host:expr, $dev:expr) => {
                std::ptr::copy_nonoverlapping($src.as_ptr(), $host.as_ptr().cast_mut(), $src.len());
                memcpy_htod_async(
                    $dev.device_pointer().cu_deviceptr(),
                    $host.as_ptr(),
                    $src.len(),
                    stream,
                )?;
            };
        }
        stage_and_copy!(ids, self.host_ids, self.data.ids);
        stage_and_copy!(req_offsets, self.host_req_offsets, self.data.req_offsets);
        stage_and_copy!(
            last_row_indices,
            self.host_last_row_indices,
            self.data.last_row_indices
        );
        stage_and_copy!(
            row_positions,
            self.host_row_positions,
            self.data.row_positions
        );
        stage_and_copy!(
            row_table_offsets,
            self.host_row_table_offsets,
            self.data.row_table_offsets
        );
        if !delta_live_ptrs.is_empty() {
            stage_and_copy!(
                delta_live_ptrs,
                self.host_delta_live_ptrs,
                self.data.delta_live_ptrs
            );
        }
        if !delta_snap_ptrs.is_empty() {
            stage_and_copy!(
                delta_snap_ptrs,
                self.host_delta_snap_ptrs,
                self.data.delta_snap_ptrs
            );
        }
        self.graph.launch().execute(exec)?;
        Ok(())
    }
}

pub(super) struct PackedGraphs<T: DType> {
    entries: Mutex<Vec<Arc<PackedGraph<T>>>>,
    captures: AtomicU64,
    replays: AtomicU64,
}

impl<T: DType> Default for PackedGraphs<T> {
    fn default() -> Self {
        Self {
            entries: Mutex::default(),
            captures: AtomicU64::new(0),
            replays: AtomicU64::new(0),
        }
    }
}

impl<T: DType> PackedGraphs<T> {
    fn idle(entry: &Arc<PackedGraph<T>>) -> bool {
        Arc::strong_count(entry) == 1
            && Arc::strong_count(&entry.token) == 1
            && entry
                .hidden
                .as_ref()
                .is_none_or(|h| Arc::strong_count(h) == 1)
    }

    pub fn acquire(
        &self,
        key: PackedGraphKey,
        build: impl FnOnce() -> Result<PackedGraph<T>>,
    ) -> Result<Arc<PackedGraph<T>>> {
        {
            let entries = self.entries.lock().unwrap();
            if let Some(entry) = entries.iter().find(|e| e.key == key && Self::idle(e)) {
                return Ok(entry.clone());
            }
        }
        let entry = Arc::new(build()?);
        self.captures.fetch_add(1, Ordering::Relaxed);
        let mut entries = self.entries.lock().unwrap();
        if entries.len() == 8 {
            if let Some(index) = entries.iter().position(Self::idle) {
                entries.swap_remove(index);
            }
        }
        if entries.len() < 8 {
            entries.push(entry.clone());
        }
        Ok(entry)
    }

    pub fn replayed(&self) {
        self.replays.fetch_add(1, Ordering::Relaxed);
    }

    pub fn metrics(&self) -> CudaGraphMetrics {
        CudaGraphMetrics {
            captures: self.captures.load(Ordering::Relaxed),
            replays: self.replays.load(Ordering::Relaxed),
            cached_graphs: self.entries.lock().unwrap().len(),
        }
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
    use cutile::api;
    use futures::{poll, FutureExt};

    #[tokio::test]
    async fn gated_replays_and_escaped_outputs_exclude_graph_reuse() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let context = cutile::cuda_core::Context::new(0)?;
        let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&context)?);
        let stream = policy.next_stream()?;
        let graphs = DecodeGraphs::<f32>::default();
        let build = || -> Result<DecodeGraph<f32>> {
            let (data, logits, token) = with_context(|exec| {
                value((|| unsafe {
                    Ok::<_, anyhow::Error>((
                        GraphData {
                            ids: api::zeros::<u32>(&[1]).execute(exec)?,
                            metadata: api::zeros::<u64>(&[2]).execute(exec)?,
                            cache: GraphCacheStorage {
                                layers: vec![],
                                table: Arc::new(api::zeros::<i32>(&[1, 1]).execute(exec)?),
                            },
                            shared_moe: None,
                        },
                        api::zeros::<f32>(&[1]).execute(exec)?,
                        api::zeros::<i32>(&[1]).execute(exec)?,
                    ))
                })())
            })
            .sync_on(&stream)??;
            // Empty compute is sufficient: the test gates the real metadata DMA and launch.
            let mut graph = CudaGraph::capture(stream.clone(), value(Ok((logits, token))))?;
            let (logits, token) = graph.take_output().unwrap()?;
            Ok(DecodeGraph {
                key: 0,
                data,
                graph,
                logits: Arc::new(logits),
                token: Arc::new(token),
                host_metadata: PinnedHostBuffer::zeroed(&context, 2)?,
                host_id: PinnedHostBuffer::zeroed(&context, 1)?,
            })
        };
        // Capture, allocation and completion initialization all precede the gates.
        let a = graphs.acquire(0, build)?;
        let b = graphs.acquire(0, build)?;
        drop((a, b));
        SubmittedGpuWorkWithCompletion::submit(&policy, |_| ())
            .await?
            .gpu_completion
            .await?;
        let first = graphs.acquire(0, || anyhow::bail!("expected warmed entry"))?;
        let first_output = first.logits.clone();
        let first_gate = Gate::arm(&stream)?;
        let first_expired = first_gate.expired.clone();
        let work = SubmittedGpuWorkWithCompletion::submit(&policy, move |exec| {
            unsafe { first.replay(7, &[2, 0], exec) }
                .map_err(|e| ModelError::Execution(e.to_string()))
        })
        .await?;
        work.output
            .as_ref()
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        let mut first_done = work.gpu_completion.boxed();
        assert!(poll!(&mut first_done).is_pending());
        let second = graphs.acquire(0, || anyhow::bail!("expected second warmed entry"))?;
        assert!(!Arc::ptr_eq(&second.logits, &first_output));
        let second_gate = Gate::arm(&stream)?;
        let second_expired = second_gate.expired.clone();
        let work = SubmittedGpuWorkWithCompletion::submit(&policy, move |exec| {
            unsafe { second.replay(9, &[3, 0], exec) }
                .map_err(|e| ModelError::Execution(e.to_string()))
        })
        .await?;
        work.output?;
        let mut second_done = work.gpu_completion.boxed();
        assert!(poll!(&mut second_done).is_pending());
        assert!(graphs
            .acquire(0, || anyhow::bail!("both entries live"))
            .is_err());
        drop(first_gate);
        first_done.await?;
        assert!(
            !first_expired.load(Ordering::Acquire),
            "first GPU gate expired"
        );
        assert!(poll!(&mut second_done).is_pending());
        assert!(graphs
            .acquire(0, || anyhow::bail!("escaped output still live"))
            .is_err());
        drop(first_output);
        let available = graphs.acquire(0, || anyhow::bail!("completed entry must be reusable"))?;
        drop(available);
        drop(second_gate);
        second_done.await?;
        assert!(
            !second_expired.load(Ordering::Acquire),
            "second GPU gate expired"
        );
        assert_eq!(graphs.metrics().captures, 2);
        Ok(())
    }

    #[tokio::test]
    async fn parent_capture_retains_child_graph_through_gated_replay() -> Result<()> {
        use cutile::cuda_core::{sys, IntoResult};

        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let context = cutile::cuda_core::Context::new(0)?;
        let policy: Arc<dyn SchedulingPolicy> = Arc::new(SingleStream::new(&context)?);
        let main = policy.next_stream()?;
        let alternate = context.new_stream()?;
        let child_stream = context.new_stream()?;
        let output = Arc::new(api::zeros::<u32>(&[1]).sync_on(&main)?);

        let mut child = CudaGraph::capture(
            child_stream,
            with_context(|exec| {
                value(unsafe {
                    (|| -> Result<usize> {
                        sys::cuMemsetD32Async(
                            output.device_pointer().cu_deviceptr(),
                            42,
                            1,
                            exec.get_cuda_stream().cu_stream(),
                        )
                        .result()?;
                        capture_graph_handle(exec.get_cuda_stream())
                    })()
                })
            }),
        )?;
        let child_raw = child.take_output().expect("captured child output")?;
        let child = Arc::new(child);
        let child_weak = Arc::downgrade(&child);
        let fork = context.new_event_with_flags(None)?;
        let join = context.new_event_with_flags(None)?;
        let mut parent = CudaGraph::capture(
            main.clone(),
            with_context(|exec| {
                value(unsafe {
                    (|| -> Result<()> {
                        exec.retain(child.clone())?;
                        fork.record(exec.get_cuda_stream())?;
                        alternate.wait(&fork)?;
                        insert_child_graph_node(alternate.as_ref(), child_raw)?;
                        join.record(alternate.as_ref())?;
                        exec.get_cuda_stream().wait(&join)?;
                        Ok(())
                    })()
                })
            }),
        )?;
        parent.take_output().expect("captured parent output")?;
        drop(child);
        assert!(
            child_weak.upgrade().is_some(),
            "parent capture owns its child graph"
        );
        let parent = Arc::new(parent);

        // Warm graph upload and completion handling before placing the host gate.
        parent.launch().sync_on(&main)?;
        assert_eq!(api::copy_device_to_host_vec(&output).sync_on(&main)?, [42]);
        let gate = Gate::arm(&main)?;
        let expired = gate.expired.clone();
        let graph = parent.clone();
        let work = SubmittedGpuWorkWithCompletion::submit(&policy, move |exec| {
            unsafe { graph.launch().execute(exec) }
                .map_err(|error| ModelError::Execution(error.to_string()))
        })
        .await?;
        work.output
            .as_ref()
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        let mut completion = work.gpu_completion.clone().boxed();
        assert!(poll!(&mut completion).is_pending());
        drop(parent);
        assert!(
            child_weak.upgrade().is_some(),
            "in-flight parent replay retains its child graph"
        );
        drop(gate);
        completion.await?;
        assert!(!expired.load(Ordering::Acquire), "GPU gate expired");
        assert_eq!(api::copy_device_to_host_vec(&output).sync_on(&main)?, [42]);
        drop(work);
        assert!(
            child_weak.upgrade().is_none(),
            "completed parent releases its child graph"
        );
        Ok(())
    }
}
