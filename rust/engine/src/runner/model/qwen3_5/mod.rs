mod collective;
mod config;
mod constants;
mod direct_state;
mod engine;
mod fp8;
mod graph;
mod kernels;
mod mtp;
mod parallel;
mod parallel_pool;
mod parallel_runner;
mod parallel_snapshot;
mod pool;
mod shard_transfer;
mod snapshot;
pub mod speculative;
pub mod speculative_step;
mod state;
mod state_copy_kernels;
mod state_copy_plan;
mod state_layout;
mod weights;
mod workspace;

pub use config::{
    Qwen3_5Config, Qwen3_5Dtype, Qwen3_5HiddenAct, Qwen3_5LayerType, Qwen3_5ModelType,
    Qwen3_5QuantizationConfig, Qwen3_5RopeType, Qwen3_5TextConfig,
};
pub use engine::Qwen3_5Engine;
pub use fp8::{
    decode_e4m3fn_f32, encode_e4m3fn_f32, inspect_mtp_contract, Qwen3_5MtpContract, FP8_ACT_EPS,
    FP8_BLOCK_SIZE, FP8_E4M3_MAX,
};
pub use graph::CudaGraphMetrics as Qwen3_5CudaGraphMetrics;
pub use mtp::MtpState;
pub use parallel::{Qwen3_5ParallelConfig, Qwen3_5ParallelContext, Qwen3_5ParallelEngine};
pub use parallel_pool::{Qwen3_5ParallelSessionState, Qwen3_5ParallelStatePool};
pub use pool::{Qwen3_5PrefixState, Qwen3_5SessionState, Qwen3_5StatePool};
pub use shard_transfer::{
    build_shard_transfer_manifest, shard_layout_tag, SHARD_TRANSFER_SCHEMA_VERSION,
};
pub use snapshot::Qwen3_5Snapshot;
pub use speculative::{
    SpeculativeConfig, SpeculativeOutput, SpeculativeRequest, SpeculativeSession, SpeculativeStats,
    DEFAULT_SPECULATIVE_DRAFT_STEPS,
};
pub use state::{Qwen3_5Context, Qwen3_5ExecutionView};
pub use state_copy_plan::{Qwen3_5StateComponent, Qwen3_5StateCopyBlock, Qwen3_5StateCopyPlan};
pub use workspace::WorkspaceMetrics as Qwen3_5WorkspaceMetrics;

#[cfg(test)]
mod parallel_runner_tests;
#[cfg(test)]
mod tests;
