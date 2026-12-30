//! Thin, replaceable state transfer boundary for Prefill/Decode handoff.
//!
//! Keeps transport handles and native backend types isolated inside
//! `ReceiveDescriptor` and backend implementations.

mod backend;
mod controlled;
#[cfg(feature = "mooncake")]
mod mooncake;
mod pool;
mod types;

pub use backend::{
    ReadyTransfer, TransferBackend, TransferRuntime, TransferRuntimeConfig, TransferRuntimeMetrics,
};
pub use controlled::{ControlledTransferBackend, ControlledTransferHub};
#[cfg(feature = "mooncake")]
pub use mooncake::{MooncakeConfig, MooncakeTransferBackend, MOONCAKE_TCP_BACKEND_NAME};
pub use pool::{HostStagingPool, StagingLease};
pub use types::{
    LocalRegions, MemoryKind, MemoryPoolDesc, ReceiveDescriptor, RegistrationId, TransferBlock,
    TransferError, TransferEvent, TransferId, TransferManifest, TransferPhase, TransferRegion,
    TransferRole,
};

#[cfg(test)]
mod tests;
