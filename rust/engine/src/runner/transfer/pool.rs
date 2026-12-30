//! Pre-registered page-aligned host staging pool for zero-alloc, zero-per-transfer
//! registration PD handoffs.
//!
//! Every host transfer region originates from a `HostStagingPool` that allocates
//! one contiguous page-aligned slab (`num_slots * slot_bytes`) and registers it
//! once via `TransferBackend::register_memory_pool`. Individual transfers check
//! out RAII `StagingLease` slices whose `Drop` guard automatically returns the
//! slot when the enclosing `TransferRegion` drains or drops.

use std::sync::{Arc, Mutex};

use super::{
    backend::TransferBackend,
    types::{
        MemoryKind, MemoryPoolDesc, OwnedHostBuffer, RegistrationId, TransferError, TransferRegion,
    },
};

/// 4 KiB page alignment for each staging slot, matching standard OS page size
/// for DMA/RDMA memory registration and keeping slots on clean page boundaries.
const SLOT_ALIGNMENT: usize = 4096;

fn align_up(value: usize, align: usize) -> Result<usize, TransferError> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or_else(|| TransferError::InvalidInput("staging slot alignment overflow".into()))
    }
}

struct PoolState {
    backing: Arc<OwnedHostBuffer>,
    slot_bytes: usize,
    num_slots: usize,
    free_slots: Mutex<Vec<usize>>,
    registration: RegistrationId,
}

struct SlotGuard {
    state: Arc<PoolState>,
    slot_index: usize,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.state.free_slots.lock().unwrap().push(self.slot_index);
    }
}

/// Exclusive writable checkout of one slot inside a pre-registered `HostStagingPool`.
/// Returns its slot automatically if dropped before conversion into a `TransferRegion`.
pub struct StagingLease {
    guard: SlotGuard,
    byte_len: usize,
}

impl StagingLease {
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn offset(&self) -> usize {
        self.guard.slot_index * self.guard.state.slot_bytes
    }

    /// Exclusive mutable view of the checked-out slice (`0..byte_len`) for filling
    /// directly from GPU D2H copies before handing off to `TransferRuntime`.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let offset = self.offset();
        // SAFETY: `self.guard` uniquely owns `slot_index`, and slots are disjoint
        // intervals `[slot_index * slot_bytes .. (slot_index + 1) * slot_bytes]`
        // inside `backing`. No other Rust reference can alias this slot while
        // `self` is alive.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.guard
                    .state
                    .backing
                    .as_mut_ptr_for_backend()
                    .add(offset),
                self.byte_len,
            )
        }
    }

    /// Freeze this slot into an immutable `TransferRegion`, moving the RAII slot
    /// guard (plus any caller `extra_lease`) into the region's lease.
    pub fn into_transfer_region(
        self,
        extra_lease: Option<Arc<dyn Send + Sync>>,
    ) -> Result<TransferRegion, TransferError> {
        let offset = self.offset();
        let backing = self.guard.state.backing.clone();
        let registration = self.guard.state.registration;
        let guard: Arc<dyn Send + Sync> = Arc::new(self.guard);
        let region =
            TransferRegion::from_host_slice(backing, offset, self.byte_len, registration, guard)?;
        Ok(match extra_lease {
            Some(extra) => region.with_lease(extra),
            None => region,
        })
    }
}

/// Bounded pre-registered host staging slab shared across rank exports/imports.
#[derive(Clone)]
pub struct HostStagingPool {
    state: Arc<PoolState>,
}

impl std::fmt::Debug for HostStagingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostStagingPool")
            .field("num_slots", &self.state.num_slots)
            .field("slot_bytes", &self.state.slot_bytes)
            .field("free_slots", &self.free_slots())
            .field("registration", &self.state.registration)
            .finish()
    }
}

impl HostStagingPool {
    /// Allocate a contiguous page-aligned slab of `num_slots` slots (each rounded
    /// up to 4 KiB) and register it once on `backend`.
    pub fn new_registered<B: TransferBackend>(
        backend: &B,
        num_slots: usize,
        min_slot_bytes: usize,
    ) -> Result<Arc<Self>, TransferError> {
        if num_slots == 0 || min_slot_bytes == 0 {
            return Err(TransferError::InvalidInput(
                "HostStagingPool requires positive num_slots and slot_bytes".into(),
            ));
        }
        let slot_bytes = align_up(min_slot_bytes, SLOT_ALIGNMENT)?;
        let total_bytes = num_slots.checked_mul(slot_bytes).ok_or_else(|| {
            TransferError::InvalidInput("HostStagingPool byte total overflow".into())
        })?;
        let backing = OwnedHostBuffer::new_zeroed(total_bytes)?;
        let desc = MemoryPoolDesc {
            base_ptr: backing.as_ptr() as u64,
            byte_len: backing.len(),
            memory_kind: MemoryKind::Host,
        };
        let registration = backend.register_memory_pool(desc)?;
        let free_slots = (0..num_slots).rev().collect();
        Ok(Arc::new(Self {
            state: Arc::new(PoolState {
                backing,
                slot_bytes,
                num_slots,
                free_slots: Mutex::new(free_slots),
                registration,
            }),
        }))
    }

    pub fn registration_id(&self) -> RegistrationId {
        self.state.registration
    }

    pub fn num_slots(&self) -> usize {
        self.state.num_slots
    }

    pub fn slot_bytes(&self) -> usize {
        self.state.slot_bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.state.backing.len()
    }

    pub fn free_slots(&self) -> usize {
        self.state.free_slots.lock().unwrap().len()
    }

    pub fn used_slots(&self) -> usize {
        self.state.num_slots - self.free_slots()
    }

    /// Check out one writable slot sized for `byte_len` bytes (`0 < byte_len <= slot_bytes`).
    pub fn allocate(&self, byte_len: usize) -> Result<StagingLease, TransferError> {
        if byte_len == 0 || byte_len > self.state.slot_bytes {
            return Err(TransferError::InvalidInput(format!(
                "requested staging slice {byte_len} bytes exceeds slot capacity {}",
                self.state.slot_bytes
            )));
        }
        let slot_index = self.state.free_slots.lock().unwrap().pop().ok_or_else(|| {
            TransferError::CapacityExhausted(format!(
                "HostStagingPool exhausted ({}/{} slots in use)",
                self.state.num_slots, self.state.num_slots
            ))
        })?;
        Ok(StagingLease {
            guard: SlotGuard {
                state: self.state.clone(),
                slot_index,
            },
            byte_len,
        })
    }

    /// Check out one zeroed slot and immediately freeze it into a destination `TransferRegion`.
    pub fn allocate_zeroed(
        &self,
        byte_len: usize,
        extra_lease: Option<Arc<dyn Send + Sync>>,
    ) -> Result<TransferRegion, TransferError> {
        let mut lease = self.allocate(byte_len)?;
        lease.as_mut_slice().fill(0);
        lease.into_transfer_region(extra_lease)
    }

    /// Check out one slot, copy `data` into it, and freeze it into a source `TransferRegion`.
    pub fn allocate_from_slice(
        &self,
        data: &[u8],
        extra_lease: Option<Arc<dyn Send + Sync>>,
    ) -> Result<TransferRegion, TransferError> {
        let mut lease = self.allocate(data.len())?;
        lease.as_mut_slice().copy_from_slice(data);
        lease.into_transfer_region(extra_lease)
    }
}
