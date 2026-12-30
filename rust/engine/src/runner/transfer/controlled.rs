//! Deterministic in-process test double for `TransferBackend`.
//!
//! This is ONLY a controlled test double for completion/drain/failure ordering;
//! it is not a production transport or evidence of cross-process/network behavior.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use super::{
    backend::TransferBackend,
    types::{
        LocalRegions, MemoryKind, MemoryPoolDesc, OwnedHostBuffer, ReceiveDescriptor,
        RegistrationId, TransferError, TransferEvent, TransferId, TransferManifest, TransferRole,
    },
};

const CONTROLLED_BACKEND_NAME: &str = "controlled";

#[derive(Serialize, Deserialize)]
struct ControlledOpaque {
    endpoint_id: u64,
    registration_id: u64,
}

#[derive(Clone)]
struct HostRegionPin {
    backing: Arc<OwnedHostBuffer>,
    offset: usize,
    byte_len: usize,
}

impl HostRegionPin {
    fn as_slice(&self) -> &[u8] {
        &self.backing.as_slice()[self.offset..self.offset + self.byte_len]
    }

    unsafe fn as_mut_ptr_for_backend(&self) -> *mut u8 {
        self.backing.as_mut_ptr_for_backend().add(self.offset)
    }
}

struct RegisteredDest {
    registration_id: u64,
    regions: Vec<HostRegionPin>,
    tx: mpsc::UnboundedSender<TransferEvent>,
}

struct PendingSubmission {
    manifest: TransferManifest,
    source_regions: Vec<HostRegionPin>,
    source_tx: mpsc::UnboundedSender<TransferEvent>,
    destination_endpoint: u64,
    registration_id: u64,
    copied: bool,
    source_drained: bool,
    destination_drained: bool,
    source_aborted: bool,
    destination_aborted: bool,
}

#[derive(Default)]
struct HubState {
    next_endpoint: u64,
    next_registration: u64,
    destinations: HashMap<(u64, TransferId), RegisteredDest>,
    pending: HashMap<TransferId, PendingSubmission>,
}

/// Shared coordinator connecting controlled source and destination endpoints in tests.
#[derive(Clone, Default)]
pub struct ControlledTransferHub {
    state: Arc<Mutex<HubState>>,
}

impl ControlledTransferHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn endpoint(&self) -> ControlledTransferBackend {
        let mut guard = self.state.lock().unwrap();
        guard.next_endpoint += 1;
        let endpoint_id = guard.next_endpoint;
        let (tx, rx) = mpsc::unbounded_channel();
        ControlledTransferBackend {
            endpoint_id,
            hub: self.clone(),
            tx,
            rx: Mutex::new(Some(rx)),
            faults: Mutex::new(InjectedFaults::default()),
            pools: Mutex::new(HashMap::new()),
            next_pool_id: AtomicU64::new(1),
            pool_registrations: AtomicUsize::new(0),
        }
    }

    pub fn is_pending(&self, transfer: TransferId) -> bool {
        self.state.lock().unwrap().pending.contains_key(&transfer)
    }

    pub fn is_aborted(&self, transfer: TransferId, role: TransferRole) -> bool {
        let guard = self.state.lock().unwrap();
        guard.pending.get(&transfer).is_some_and(|p| match role {
            TransferRole::Source => p.source_aborted,
            TransferRole::Destination => p.destination_aborted,
        })
    }

    /// Perform the exact block copy into the destination's registered buffers and
    /// emit `DestinationReady`, leaving the source undrained until `drain_source`.
    pub fn complete_destination(&self, transfer: TransferId) -> Result<usize, TransferError> {
        let mut guard = self.state.lock().unwrap();
        let (dest_ep, reg_id) = {
            let pending = guard
                .pending
                .get(&transfer)
                .ok_or(TransferError::NotFound(transfer))?;
            if pending.copied {
                return Err(TransferError::InvalidInput(
                    "destination already completed".into(),
                ));
            }
            (pending.destination_endpoint, pending.registration_id)
        };
        let dst = guard
            .destinations
            .get(&(dest_ep, transfer))
            .ok_or_else(|| {
                TransferError::Backend("destination registration no longer active".into())
            })?;
        if dst.registration_id != reg_id {
            return Err(TransferError::Backend(
                "destination registration generation mismatch".into(),
            ));
        }
        let dst_regions = dst.regions.clone();
        let dst_tx = dst.tx.clone();
        let pending = guard.pending.get_mut(&transfer).unwrap();
        let mut total = 0usize;
        for b in &pending.manifest.blocks {
            let src = &pending.source_regions[b.source_region].as_slice()
                [b.source_offset..b.source_offset + b.byte_len];
            // SAFETY: destination buffer is registered and exclusively reserved
            // by `TransferRuntime` until `take_ready` after `DestinationReady`.
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    dst_regions[b.destination_region]
                        .as_mut_ptr_for_backend()
                        .add(b.destination_offset),
                    b.byte_len,
                )
            };
            dst_slice.copy_from_slice(src);
            total += b.byte_len;
        }
        pending.copied = true;
        let _ = dst_tx.send(TransferEvent::DestinationReady {
            transfer,
            received_bytes: total,
        });
        Ok(total)
    }

    /// Emit `SourceDrained` and release the hub's reference to source buffers.
    pub fn drain_source(&self, transfer: TransferId) -> Result<(), TransferError> {
        let mut guard = self.state.lock().unwrap();
        let pending = guard
            .pending
            .get_mut(&transfer)
            .ok_or(TransferError::NotFound(transfer))?;
        let transferred_bytes = if pending.copied {
            pending.manifest.total_bytes()?
        } else {
            0
        };
        pending.source_drained = true;
        pending.source_regions.clear();
        let _ = pending.source_tx.send(TransferEvent::SourceDrained {
            transfer,
            transferred_bytes,
        });
        if pending.destination_drained || pending.copied {
            guard.pending.remove(&transfer);
        }
        Ok(())
    }

    /// Emit `DestinationDrained` (e.g., after abort or non-drained failure) and
    /// release the hub's destination registration.
    pub fn drain_destination(&self, endpoint_id: u64, transfer: TransferId) {
        let mut guard = self.state.lock().unwrap();
        if let Some(dst) = guard.destinations.remove(&(endpoint_id, transfer)) {
            let _ = dst.tx.send(TransferEvent::DestinationDrained { transfer });
        }
        if let Some(pending) = guard.pending.get_mut(&transfer) {
            pending.destination_drained = true;
            if pending.source_drained {
                guard.pending.remove(&transfer);
            }
        }
    }

    /// Convenience helper: copy bytes, emit `DestinationReady`, then emit `SourceDrained`.
    pub fn complete_all(&self, transfer: TransferId) -> Result<usize, TransferError> {
        let bytes = self.complete_destination(transfer)?;
        self.drain_source(transfer)?;
        Ok(bytes)
    }

    /// Inject an asynchronous failure event for source or destination.
    pub fn fail(
        &self,
        transfer: TransferId,
        role: TransferRole,
        message: impl Into<String>,
        drained: bool,
    ) -> Result<(), TransferError> {
        let mut guard = self.state.lock().unwrap();
        let message = message.into();
        match role {
            TransferRole::Source => {
                let pending = guard
                    .pending
                    .get_mut(&transfer)
                    .ok_or(TransferError::NotFound(transfer))?;
                let tx = pending.source_tx.clone();
                if drained {
                    pending.source_drained = true;
                    pending.source_regions.clear();
                }
                let _ = tx.send(TransferEvent::Failed {
                    transfer,
                    role,
                    message,
                    drained,
                });
                if pending.source_drained && (pending.destination_drained || pending.copied) {
                    guard.pending.remove(&transfer);
                }
            }
            TransferRole::Destination => {
                let ep = guard
                    .pending
                    .get(&transfer)
                    .map(|p| p.destination_endpoint)
                    .or_else(|| {
                        guard
                            .destinations
                            .keys()
                            .find(|(_, id)| *id == transfer)
                            .map(|(ep, _)| *ep)
                    })
                    .ok_or(TransferError::NotFound(transfer))?;
                let tx = if drained {
                    guard
                        .destinations
                        .remove(&(ep, transfer))
                        .ok_or(TransferError::NotFound(transfer))?
                        .tx
                } else {
                    guard
                        .destinations
                        .get(&(ep, transfer))
                        .ok_or(TransferError::NotFound(transfer))?
                        .tx
                        .clone()
                };
                if drained {
                    if let Some(pending) = guard.pending.get_mut(&transfer) {
                        pending.destination_drained = true;
                    }
                }
                let _ = tx.send(TransferEvent::Failed {
                    transfer,
                    role,
                    message,
                    drained,
                });
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct InjectedFaults {
    fail_next_register: Option<String>,
    fail_next_submit: Option<String>,
}

pub struct ControlledTransferBackend {
    endpoint_id: u64,
    hub: ControlledTransferHub,
    tx: mpsc::UnboundedSender<TransferEvent>,
    rx: Mutex<Option<mpsc::UnboundedReceiver<TransferEvent>>>,
    faults: Mutex<InjectedFaults>,
    pools: Mutex<HashMap<RegistrationId, MemoryPoolDesc>>,
    next_pool_id: AtomicU64,
    pool_registrations: AtomicUsize,
}

impl ControlledTransferBackend {
    pub fn endpoint_id(&self) -> u64 {
        self.endpoint_id
    }

    pub fn pool_registration_count(&self) -> usize {
        self.pool_registrations.load(Ordering::Acquire)
    }

    pub fn inject_next_register_error(&self, message: impl Into<String>) {
        self.faults.lock().unwrap().fail_next_register = Some(message.into());
    }

    pub fn inject_next_submit_error(&self, message: impl Into<String>) {
        self.faults.lock().unwrap().fail_next_submit = Some(message.into());
    }

    fn pin_and_validate_regions(
        &self,
        regions: &LocalRegions,
    ) -> Result<Vec<HostRegionPin>, TransferError> {
        let pools = self.pools.lock().unwrap();
        let mut pins = Vec::with_capacity(regions.regions().len());
        for r in regions.regions() {
            if !self.supports_memory_kind(r.memory_kind()) {
                return Err(TransferError::InvalidInput(format!(
                    "controlled backend does not support {:?} regions",
                    r.memory_kind()
                )));
            }
            let reg_id = r.registration_id();
            let pool = pools.get(&reg_id).ok_or_else(|| {
                TransferError::InvalidInput(format!(
                    "unknown pre-registered pool handle {}",
                    reg_id.0
                ))
            })?;
            if pool.memory_kind != r.memory_kind() || !pool.contains(r.addr(), r.byte_len()) {
                return Err(TransferError::InvalidInput(format!(
                    "region addr={} len={} outside registered pool {}",
                    r.addr(),
                    r.byte_len(),
                    reg_id.0
                )));
            }
            let (backing, offset, byte_len) = r.host_backing_pin().ok_or_else(|| {
                TransferError::InvalidInput("controlled backend requires host backing".into())
            })?;
            pins.push(HostRegionPin {
                backing,
                offset,
                byte_len,
            });
        }
        Ok(pins)
    }
}

impl TransferBackend for ControlledTransferBackend {
    fn backend_name(&self) -> &'static str {
        CONTROLLED_BACKEND_NAME
    }

    fn supports_memory_kind(&self, kind: MemoryKind) -> bool {
        matches!(kind, MemoryKind::Host)
    }

    fn register_memory_pool(&self, desc: MemoryPoolDesc) -> Result<RegistrationId, TransferError> {
        desc.validate()?;
        if !self.supports_memory_kind(desc.memory_kind) {
            return Err(TransferError::InvalidInput(format!(
                "controlled backend does not support {:?} memory pools",
                desc.memory_kind
            )));
        }
        let id = RegistrationId(self.next_pool_id.fetch_add(1, Ordering::AcqRel));
        self.pools.lock().unwrap().insert(id, desc);
        self.pool_registrations.fetch_add(1, Ordering::AcqRel);
        Ok(id)
    }

    fn unregister_memory_pool(&self, id: RegistrationId) {
        self.pools.lock().unwrap().remove(&id);
    }

    fn take_events(&self) -> Result<mpsc::UnboundedReceiver<TransferEvent>, TransferError> {
        self.rx
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| TransferError::InvalidInput("events already taken".into()))
    }

    fn register(
        &self,
        manifest: &TransferManifest,
        destination: &LocalRegions,
    ) -> Result<ReceiveDescriptor, TransferError> {
        if let Some(msg) = self.faults.lock().unwrap().fail_next_register.take() {
            return Err(TransferError::Backend(msg));
        }
        let regions = self.pin_and_validate_regions(destination)?;
        let mut guard = self.hub.state.lock().unwrap();
        guard.next_registration += 1;
        let registration_id = guard.next_registration;
        guard.destinations.insert(
            (self.endpoint_id, manifest.transfer),
            RegisteredDest {
                registration_id,
                regions,
                tx: self.tx.clone(),
            },
        );
        let opaque = serde_json::to_vec(&ControlledOpaque {
            endpoint_id: self.endpoint_id,
            registration_id,
        })
        .map_err(|e| TransferError::Backend(e.to_string()))?;
        Ok(ReceiveDescriptor::new(
            CONTROLLED_BACKEND_NAME,
            manifest,
            destination.lengths(),
            opaque,
        ))
    }

    fn submit(
        &self,
        manifest: &TransferManifest,
        source: &LocalRegions,
        destination: &ReceiveDescriptor,
    ) -> Result<(), TransferError> {
        if let Some(msg) = self.faults.lock().unwrap().fail_next_submit.take() {
            return Err(TransferError::Backend(msg));
        }
        destination.validate_against(CONTROLLED_BACKEND_NAME, manifest)?;
        let opaque: ControlledOpaque = serde_json::from_slice(destination.opaque())
            .map_err(|e| TransferError::InvalidInput(format!("corrupt descriptor: {e}")))?;
        let source_regions = self.pin_and_validate_regions(source)?;
        let mut guard = self.hub.state.lock().unwrap();
        let dst = guard
            .destinations
            .get(&(opaque.endpoint_id, manifest.transfer))
            .ok_or_else(|| TransferError::Backend("unknown destination registration".into()))?;
        if dst.registration_id != opaque.registration_id {
            return Err(TransferError::Backend(
                "stale destination registration".into(),
            ));
        }
        guard.pending.insert(
            manifest.transfer,
            PendingSubmission {
                manifest: manifest.clone(),
                source_regions,
                source_tx: self.tx.clone(),
                destination_endpoint: opaque.endpoint_id,
                registration_id: opaque.registration_id,
                copied: false,
                source_drained: false,
                destination_drained: false,
                source_aborted: false,
                destination_aborted: false,
            },
        );
        Ok(())
    }

    fn abort(&self, transfer: TransferId, role: TransferRole) {
        let mut guard = self.hub.state.lock().unwrap();
        if let Some(pending) = guard.pending.get_mut(&transfer) {
            match role {
                TransferRole::Source => pending.source_aborted = true,
                TransferRole::Destination => pending.destination_aborted = true,
            }
        }
    }

    fn release_destination(&self, transfer: TransferId) {
        self.hub
            .state
            .lock()
            .unwrap()
            .destinations
            .remove(&(self.endpoint_id, transfer));
    }
}
