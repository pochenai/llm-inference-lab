mod api;
mod error;
mod output;
mod qwen2;
mod qwen3_5;
mod readback;
mod simple_mlp;
pub mod speculative;
mod submission;

pub use api::{AttentionBackend, CausalModel, ModelInput};
pub use speculative::{
    SpeculativeModel, SpeculativeSessionHandle, SpeculativeStepOutput, SpeculativeStepRequest,
};
pub use error::ModelError;
pub use output::{GpuTokenPredictionHandle, ModelTokens, NextToken};
pub use qwen2::{CudaGraphMetrics, Qwen2Config, Qwen2Engine, WorkspaceMetrics};
pub use qwen3_5::{
    build_shard_transfer_manifest, decode_e4m3fn_f32, encode_e4m3fn_f32, inspect_mtp_contract,
    shard_layout_tag, MtpState, Qwen3_5Config, Qwen3_5Context, Qwen3_5CudaGraphMetrics,
    Qwen3_5Dtype,
    Qwen3_5Engine, Qwen3_5ExecutionView, Qwen3_5HiddenAct, Qwen3_5LayerType, Qwen3_5ModelType,
    Qwen3_5MtpContract, Qwen3_5ParallelConfig, Qwen3_5ParallelContext, Qwen3_5ParallelEngine,
    Qwen3_5ParallelSessionState, Qwen3_5ParallelStatePool, Qwen3_5PrefixState,
    Qwen3_5QuantizationConfig, Qwen3_5RopeType, Qwen3_5SessionState, Qwen3_5Snapshot,
    Qwen3_5StateComponent, Qwen3_5StateCopyBlock, Qwen3_5StateCopyPlan, Qwen3_5StatePool,
    Qwen3_5TextConfig, Qwen3_5WorkspaceMetrics, SpeculativeConfig, SpeculativeOutput,
    SpeculativeRequest, SpeculativeSession, SpeculativeStats, DEFAULT_SPECULATIVE_DRAFT_STEPS,
    FP8_ACT_EPS,
    FP8_BLOCK_SIZE, FP8_E4M3_MAX, SHARD_TRANSFER_SCHEMA_VERSION,
};
pub use qwen3_5::speculative::sampling as speculative_sampling;
pub use simple_mlp::{SimpleMLPConfig, SimpleMLPEngine, INPUT_DIM};
pub use submission::SubmittedGpuWorkWithCompletion;

pub(in crate::runner) use submission::GpuWorkCompletionFuture;
