//! Thin `TransferBackend` trait and bounded `TransferRuntime` lease manager.

use std::collections::HashMap;

use tokio::sync::mpsc;

use super::types::{
    LocalRegions, MemoryKind, MemoryPoolDesc, ReceiveDescriptor, RegistrationId, TransferError,
    TransferEvent, TransferId, TransferManifest, TransferPhase, TransferRole,
};

/// Replaceable transport boundary. Backend handles stay private inside
/// `ReceiveDescriptor` and the backend implementation.
pub trait TransferBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    /// Whether this backend can transfer directly from/to `kind`.
    /// Host-memory TCP backends support `MemoryKind::Host`; future GPUDirect RDMA
    /// or NIXL VRAM backends override this to accept `MemoryKind::Device`.
    fn supports_memory_kind(&self, kind: MemoryKind) -> bool {
        matches!(kind, MemoryKind::Host)
    }

    /// Pre-register a contiguous memory pool (host staging slab or future GPU VRAM
    /// pool) once at startup so per-transfer `register`/`submit` can skip repeated
    /// memory registration.
    fn register_memory_pool(&self, desc: MemoryPoolDesc) -> Result<RegistrationId, TransferError> {
        desc.validate()?;
        if !self.supports_memory_kind(desc.memory_kind) {
            return Err(TransferError::InvalidInput(format!(
                "backend '{}' does not support {:?} memory pools",
                self.backend_name(),
                desc.memory_kind
            )));
        }
        Err(TransferError::InvalidInput(format!(
            "backend '{}' does not implement pre-registered memory pools",
            self.backend_name()
        )))
    }

    /// Unregister a previously registered memory pool once all transfers referencing
    /// it have drained.
    fn unregister_memory_pool(&self, _id: RegistrationId) {}

    /// Take the backend's event channel once during `TransferRuntime` construction.
    fn take_events(&self) -> Result<mpsc::UnboundedReceiver<TransferEvent>, TransferError>;

    /// Validate and register owned destination regions, returning an opaque capability.
    /// Synchronous rejection must leave no background access or registration behind.
    fn register(
        &self,
        manifest: &TransferManifest,
        destination: &LocalRegions,
    ) -> Result<ReceiveDescriptor, TransferError>;

    /// Submit non-blocking writes from owned source regions to a prepared destination.
    /// Synchronous rejection must leave no background access behind; accepted transfers
    /// report completion/drain/failure exclusively through `TransferEvent`s.
    fn submit(
        &self,
        manifest: &TransferManifest,
        source: &LocalRegions,
        destination: &ReceiveDescriptor,
    ) -> Result<(), TransferError>;

    /// Request cancellation of an in-flight transfer; the backend must still emit
    /// an explicit drain event once accesses have stopped.
    fn abort(&self, transfer: TransferId, role: TransferRole);

    /// Unregister destination memory once a completed receive is taken or dropped.
    fn release_destination(&self, transfer: TransferId);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferRuntimeConfig {
    pub max_active_transfers: usize,
    pub max_registered_bytes: usize,
}

impl Default for TransferRuntimeConfig {
    fn default() -> Self {
        Self {
            max_active_transfers: 16,
            max_registered_bytes: 512 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferRuntimeMetrics {
    pub active_sources: usize,
    pub active_destinations: usize,
    pub ready_destinations: usize,
    pub draining_entries: usize,
    pub registered_bytes: usize,
}

/// Completed destination ownership moved out of `TransferRuntime` once.
/// Constructor is private so only verified ready transfers can produce it.
#[derive(Debug)]
pub struct ReadyTransfer {
    manifest: TransferManifest,
    regions: LocalRegions,
    received_bytes: usize,
}

impl ReadyTransfer {
    pub fn manifest(&self) -> &TransferManifest {
        &self.manifest
    }

    pub fn regions(&self) -> &LocalRegions {
        &self.regions
    }

    pub fn into_regions(self) -> LocalRegions {
        self.regions
    }

    pub fn received_bytes(&self) -> usize {
        self.received_bytes
    }
}

struct TransferEntry {
    manifest: TransferManifest,
    expected_bytes: usize,
    registered_bytes: usize,
    phase: TransferPhase,
    regions: Option<LocalRegions>,
    terminal: Option<Result<(), TransferError>>,
}

/// Owns registered transfer leases, capacity bounds, and phase transitions.
/// Never blocks on network waits; callers feed `TransferEvent`s from `events_mut()`.
pub struct TransferRuntime<B: TransferBackend> {
    backend: B,
    events: mpsc::UnboundedReceiver<TransferEvent>,
    config: TransferRuntimeConfig,
    entries: HashMap<(TransferId, TransferRole), TransferEntry>,
    registered_bytes: usize,
}

impl<B: TransferBackend> TransferRuntime<B> {
    pub fn new(backend: B, config: TransferRuntimeConfig) -> Result<Self, TransferError> {
        if config.max_active_transfers == 0 || config.max_registered_bytes == 0 {
            return Err(TransferError::InvalidInput(
                "transfer runtime limits must be positive".into(),
            ));
        }
        let events = backend.take_events()?;
        Ok(Self {
            backend,
            events,
            config,
            entries: HashMap::new(),
            registered_bytes: 0,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn events_mut(&mut self) -> &mut mpsc::UnboundedReceiver<TransferEvent> {
        &mut self.events
    }

    pub fn phase(&self, transfer: TransferId, role: TransferRole) -> Option<TransferPhase> {
        self.entries.get(&(transfer, role)).map(|e| e.phase)
    }

    pub fn metrics(&self) -> TransferRuntimeMetrics {
        let mut metrics = TransferRuntimeMetrics {
            registered_bytes: self.registered_bytes,
            ..Default::default()
        };
        for ((_, role), entry) in &self.entries {
            match entry.phase {
                TransferPhase::Copying => match role {
                    TransferRole::Source => metrics.active_sources += 1,
                    TransferRole::Destination => metrics.active_destinations += 1,
                },
                TransferPhase::Ready => metrics.ready_destinations += 1,
                TransferPhase::Draining => metrics.draining_entries += 1,
                TransferPhase::Released => {}
            }
        }
        metrics
    }

    fn live_entry_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.phase != TransferPhase::Released)
            .count()
    }

    fn check_capacity(
        &self,
        transfer: TransferId,
        role: TransferRole,
        bytes: usize,
    ) -> Result<(), TransferError> {
        if self.entries.contains_key(&(transfer, role)) {
            return Err(TransferError::InvalidInput(format!(
                "duplicate transfer {} for {:?}",
                transfer.0, role
            )));
        }
        if self.live_entry_count() >= self.config.max_active_transfers {
            return Err(TransferError::CapacityExhausted(format!(
                "max active transfers ({}) reached",
                self.config.max_active_transfers
            )));
        }
        let next_bytes = self
            .registered_bytes
            .checked_add(bytes)
            .ok_or_else(|| TransferError::CapacityExhausted("registered byte overflow".into()))?;
        if next_bytes > self.config.max_registered_bytes {
            return Err(TransferError::CapacityExhausted(format!(
                "registered bytes {next_bytes} exceed limit {}",
                self.config.max_registered_bytes
            )));
        }
        Ok(())
    }

    /// Validate manifest, reserve capacity, register destination buffers, and take ownership.
    pub fn prepare_import(
        &mut self,
        manifest: TransferManifest,
        destination: LocalRegions,
    ) -> Result<ReceiveDescriptor, TransferError> {
        for r in destination.regions() {
            if !self.backend.supports_memory_kind(r.memory_kind()) {
                return Err(TransferError::InvalidInput(format!(
                    "backend '{}' does not support {:?} destination regions",
                    self.backend.backend_name(),
                    r.memory_kind()
                )));
            }
        }
        let dst_lens = destination.lengths();
        let expected_bytes = manifest.validate(None, Some(&dst_lens))?;
        let reg_bytes = destination.total_bytes()?;
        self.check_capacity(manifest.transfer, TransferRole::Destination, reg_bytes)?;
        let descriptor = self.backend.register(&manifest, &destination)?;
        descriptor.validate_against(self.backend.backend_name(), &manifest)?;
        self.registered_bytes += reg_bytes;
        self.entries.insert(
            (manifest.transfer, TransferRole::Destination),
            TransferEntry {
                manifest,
                expected_bytes,
                registered_bytes: reg_bytes,
                phase: TransferPhase::Copying,
                regions: Some(destination),
                terminal: None,
            },
        );
        Ok(descriptor)
    }

    /// Validate manifest and receive descriptor, retain source ownership, and submit.
    pub fn submit_export(
        &mut self,
        manifest: TransferManifest,
        source: LocalRegions,
        destination: &ReceiveDescriptor,
    ) -> Result<(), TransferError> {
        for r in source.regions() {
            if !self.backend.supports_memory_kind(r.memory_kind()) {
                return Err(TransferError::InvalidInput(format!(
                    "backend '{}' does not support {:?} source regions",
                    self.backend.backend_name(),
                    r.memory_kind()
                )));
            }
        }
        destination.validate_against(self.backend.backend_name(), &manifest)?;
        let src_lens = source.lengths();
        let expected_bytes =
            manifest.validate(Some(&src_lens), Some(destination.region_lengths()))?;
        let reg_bytes = source.total_bytes()?;
        self.check_capacity(manifest.transfer, TransferRole::Source, reg_bytes)?;
        self.backend.submit(&manifest, &source, destination)?;
        self.registered_bytes += reg_bytes;
        self.entries.insert(
            (manifest.transfer, TransferRole::Source),
            TransferEntry {
                manifest,
                expected_bytes,
                registered_bytes: reg_bytes,
                phase: TransferPhase::Copying,
                regions: Some(source),
                terminal: None,
            },
        );
        Ok(())
    }

    /// Apply one backend event. Duplicate or stale events are ignored safely.
    pub fn on_backend_event(&mut self, event: TransferEvent) {
        match event {
            TransferEvent::DestinationReady {
                transfer,
                received_bytes,
            } => {
                let Some(entry) = self.entries.get_mut(&(transfer, TransferRole::Destination))
                else {
                    return;
                };
                if entry.phase != TransferPhase::Copying {
                    return;
                }
                if received_bytes != entry.expected_bytes {
                    entry.phase = TransferPhase::Draining;
                    entry.terminal = Some(Err(TransferError::Backend(format!(
                        "destination received {received_bytes} bytes, expected {}",
                        entry.expected_bytes
                    ))));
                    self.backend.abort(transfer, TransferRole::Destination);
                } else {
                    entry.phase = TransferPhase::Ready;
                }
            }
            TransferEvent::SourceDrained {
                transfer,
                transferred_bytes,
            } => {
                let Some(entry) = self.entries.get_mut(&(transfer, TransferRole::Source)) else {
                    return;
                };
                if entry.phase == TransferPhase::Released {
                    return;
                }
                let ok = entry.phase == TransferPhase::Copying
                    && entry.terminal.is_none()
                    && transferred_bytes == entry.expected_bytes;
                if entry.terminal.is_none() {
                    entry.terminal = Some(if ok {
                        Ok(())
                    } else {
                        Err(TransferError::Backend(format!(
                            "source drained with {transferred_bytes} bytes, expected {}",
                            entry.expected_bytes
                        )))
                    });
                }
                self.release_entry_resources(transfer, TransferRole::Source);
            }
            TransferEvent::DestinationDrained { transfer } => {
                let Some(entry) = self.entries.get_mut(&(transfer, TransferRole::Destination))
                else {
                    return;
                };
                if entry.phase == TransferPhase::Released {
                    return;
                }
                if entry.terminal.is_none() {
                    entry.terminal = Some(Err(TransferError::Backend(
                        "destination transfer drained before readiness".into(),
                    )));
                }
                self.release_entry_resources(transfer, TransferRole::Destination);
            }
            TransferEvent::Failed {
                transfer,
                role,
                message,
                drained,
            } => {
                let Some(entry) = self.entries.get_mut(&(transfer, role)) else {
                    return;
                };
                if entry.phase == TransferPhase::Released {
                    return;
                }
                entry
                    .terminal
                    .get_or_insert_with(|| Err(TransferError::Backend(message)));
                if drained {
                    self.release_entry_resources(transfer, role);
                } else {
                    // Retain leases/buffers until backend proves accesses stopped.
                    entry.phase = TransferPhase::Draining;
                }
            }
        }
    }

    fn release_entry_resources(&mut self, transfer: TransferId, role: TransferRole) {
        if let Some(entry) = self.entries.get_mut(&(transfer, role)) {
            if entry.phase != TransferPhase::Released {
                entry.phase = TransferPhase::Released;
                if entry.regions.take().is_some() {
                    self.registered_bytes -= entry.registered_bytes;
                }
            }
        }
    }

    /// Move completed destination regions out once, unregistering remote write access first.
    pub fn take_ready(&mut self, transfer: TransferId) -> Result<ReadyTransfer, TransferError> {
        let key = (transfer, TransferRole::Destination);
        let phase = self
            .entries
            .get(&key)
            .ok_or(TransferError::NotFound(transfer))?
            .phase;
        if phase != TransferPhase::Ready {
            return Err(TransferError::NotReady(transfer));
        }
        self.backend.release_destination(transfer);
        let entry = self.entries.remove(&key).unwrap();
        self.registered_bytes -= entry.registered_bytes;
        let regions = entry
            .regions
            .ok_or_else(|| TransferError::NotReady(transfer))?;
        Ok(ReadyTransfer {
            manifest: entry.manifest,
            regions,
            received_bytes: entry.expected_bytes,
        })
    }

    /// Consume a released entry's terminal result and free its tracking slot.
    pub fn take_terminal(
        &mut self,
        transfer: TransferId,
        role: TransferRole,
    ) -> Option<Result<(), TransferError>> {
        let key = (transfer, role);
        if self.entries.get(&key)?.phase != TransferPhase::Released {
            return None;
        }
        let entry = self.entries.remove(&key)?;
        entry.terminal
    }

    /// Request abort for a tracked transfer. In-flight leases stay held in
    /// `TransferPhase::Draining` until the backend emits an explicit drain event.
    pub fn abort(&mut self, transfer: TransferId, role: TransferRole) {
        let key = (transfer, role);
        let Some(entry) = self.entries.get_mut(&key) else {
            return;
        };
        match entry.phase {
            TransferPhase::Copying => {
                entry.phase = TransferPhase::Draining;
                entry
                    .terminal
                    .get_or_insert_with(|| Err(TransferError::Backend("transfer aborted".into())));
                self.backend.abort(transfer, role);
            }
            TransferPhase::Ready => {
                self.backend.release_destination(transfer);
                entry
                    .terminal
                    .get_or_insert_with(|| Err(TransferError::Backend("transfer aborted".into())));
                self.release_entry_resources(transfer, role);
            }
            TransferPhase::Draining | TransferPhase::Released => {}
        }
    }

    /// Drain any currently queued backend events without awaiting.
    pub fn poll_events(&mut self) -> usize {
        let mut count = 0;
        while let Ok(event) = self.events.try_recv() {
            self.on_backend_event(event);
            count += 1;
        }
        count
    }

    /// Wait for the next backend event and apply it. Returns `false` if the backend closed.
    pub async fn next_event(&mut self) -> bool {
        let Some(event) = self.events.recv().await else {
            return false;
        };
        self.on_backend_event(event);
        true
    }
}
