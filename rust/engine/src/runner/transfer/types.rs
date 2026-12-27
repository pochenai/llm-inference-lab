//! Transport-agnostic state transfer contracts: owned buffers, manifests,
//! opaque receive descriptors, and completion/drain events.

use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    fmt,
    ptr::NonNull,
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use crate::scheduler::CacheNamespace;

const DESCRIPTOR_VERSION: u32 = 1;
const PAGE_ALIGNMENT: usize = 4096;

/// Unique identifier for one logical state handoff between P and D.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TransferId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransferRole {
    Source,
    Destination,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryKind {
    Host,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransferError {
    InvalidInput(String),
    CapacityExhausted(String),
    NotFound(TransferId),
    NotReady(TransferId),
    Backend(String),
}

impl fmt::Display for TransferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid transfer input: {msg}"),
            Self::CapacityExhausted(msg) => write!(f, "transfer capacity exhausted: {msg}"),
            Self::NotFound(id) => write!(f, "transfer {} not found", id.0),
            Self::NotReady(id) => write!(f, "transfer {} is not ready", id.0),
            Self::Backend(msg) => write!(f, "transfer backend error: {msg}"),
        }
    }
}

impl std::error::Error for TransferError {}

/// Page-aligned owned host allocation whose address stays stable while retained
/// by a transfer region or backend registration.
pub struct OwnedHostBuffer {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

// SAFETY: `OwnedHostBuffer` owns its heap allocation exclusively; shared `&self`
// access only exposes immutable slices, and backend-internal raw-pointer access
// requires exclusive unpublished destination ownership or read-only source access.
unsafe impl Send for OwnedHostBuffer {}
unsafe impl Sync for OwnedHostBuffer {}

impl fmt::Debug for OwnedHostBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedHostBuffer")
            .field("addr", &(self.ptr.as_ptr() as usize))
            .field("len", &self.len)
            .finish()
    }
}

impl OwnedHostBuffer {
    pub fn new_zeroed(len: usize) -> Result<Arc<Self>, TransferError> {
        if len == 0 {
            return Err(TransferError::InvalidInput(
                "owned host buffer must be non-empty".into(),
            ));
        }
        let layout = Layout::from_size_align(len, PAGE_ALIGNMENT)
            .map_err(|e| TransferError::InvalidInput(format!("invalid buffer layout: {e}")))?;
        // SAFETY: `layout.size() > 0` and alignment is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            TransferError::CapacityExhausted(format!("failed to allocate {len} host bytes"))
        })?;
        Ok(Arc::new(Self { ptr, len, layout }))
    }

    pub fn from_slice(data: &[u8]) -> Result<Arc<Self>, TransferError> {
        let mut buf = Self::new_zeroed(data.len())?;
        Arc::get_mut(&mut buf)
            .expect("newly created Arc is unique")
            .as_mut_slice()
            .copy_from_slice(data);
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialized bytes for `&self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `ptr..ptr+len`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Raw pointer for native transport FFI registration or exclusive writes to
    /// an unpublished destination buffer retained by `TransferRuntime`.
    ///
    /// # Safety
    /// Callers must guarantee no concurrent Rust `&[u8]` reads observe unsynchronized
    /// writes, and must never write through a source-role buffer.
    pub(super) unsafe fn as_mut_ptr_for_backend(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for OwnedHostBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with `alloc_zeroed(self.layout)`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// One owned local memory region plus an optional caller lease (e.g., KV pool
/// `StateLease` or prefix pin) kept alive until transfer completion/drain.
pub struct TransferRegion {
    buffer: Arc<OwnedHostBuffer>,
    memory_kind: MemoryKind,
    _lease: Option<Arc<dyn Send + Sync>>,
}

impl fmt::Debug for TransferRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransferRegion")
            .field("memory_kind", &self.memory_kind)
            .field("byte_len", &self.buffer.len())
            .field("has_lease", &self._lease.is_some())
            .finish()
    }
}

impl TransferRegion {
    pub fn host(buffer: Arc<OwnedHostBuffer>, lease: Option<Arc<dyn Send + Sync>>) -> Self {
        Self {
            buffer,
            memory_kind: MemoryKind::Host,
            _lease: lease,
        }
    }

    pub fn memory_kind(&self) -> MemoryKind {
        self.memory_kind
    }

    pub fn byte_len(&self) -> usize {
        self.buffer.len()
    }

    pub fn buffer(&self) -> &Arc<OwnedHostBuffer> {
        &self.buffer
    }
}

/// Collection of owned local regions participating in one transfer.
#[derive(Debug)]
pub struct LocalRegions {
    regions: Vec<TransferRegion>,
}

impl LocalRegions {
    pub fn new(regions: Vec<TransferRegion>) -> Result<Self, TransferError> {
        if regions.is_empty() {
            return Err(TransferError::InvalidInput(
                "local regions must be non-empty".into(),
            ));
        }
        Ok(Self { regions })
    }

    pub fn regions(&self) -> &[TransferRegion] {
        &self.regions
    }

    pub fn into_regions(self) -> Vec<TransferRegion> {
        self.regions
    }

    pub fn lengths(&self) -> Vec<usize> {
        self.regions.iter().map(TransferRegion::byte_len).collect()
    }

    pub fn total_bytes(&self) -> Result<usize, TransferError> {
        self.regions.iter().try_fold(0usize, |acc, r| {
            acc.checked_add(r.byte_len())
                .ok_or_else(|| TransferError::InvalidInput("local region byte overflow".into()))
        })
    }
}

/// One contiguous byte copy from a source region offset to a destination region offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferBlock {
    pub source_region: usize,
    pub source_offset: usize,
    pub destination_region: usize,
    pub destination_offset: usize,
    pub byte_len: usize,
}

/// Logical transfer metadata shared between P and D. Never carries tensor payloads
/// or backend-specific transport handles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferManifest {
    pub transfer: TransferId,
    pub namespace: CacheNamespace,
    pub schema_version: u32,
    pub layout_tag: String,
    pub blocks: Vec<TransferBlock>,
}

impl TransferManifest {
    pub fn total_bytes(&self) -> Result<usize, TransferError> {
        self.blocks.iter().try_fold(0usize, |acc, b| {
            acc.checked_add(b.byte_len)
                .ok_or_else(|| TransferError::InvalidInput("manifest byte total overflow".into()))
        })
    }

    /// Validate block geometry, non-overlapping destination writes, and region bounds.
    pub fn validate(
        &self,
        source_lengths: Option<&[usize]>,
        destination_lengths: Option<&[usize]>,
    ) -> Result<usize, TransferError> {
        if self.blocks.is_empty() {
            return Err(TransferError::InvalidInput(
                "transfer manifest must contain at least one block".into(),
            ));
        }
        if self.layout_tag.is_empty() {
            return Err(TransferError::InvalidInput(
                "transfer manifest layout_tag must be non-empty".into(),
            ));
        }
        let mut total = 0usize;
        let mut dst_intervals: Vec<(usize, usize, usize)> = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            if b.byte_len == 0 {
                return Err(TransferError::InvalidInput(
                    "transfer block byte_len must be non-zero".into(),
                ));
            }
            let src_end = b
                .source_offset
                .checked_add(b.byte_len)
                .ok_or_else(|| TransferError::InvalidInput("source block overflow".into()))?;
            let dst_end = b
                .destination_offset
                .checked_add(b.byte_len)
                .ok_or_else(|| TransferError::InvalidInput("destination block overflow".into()))?;
            if let Some(src_lens) = source_lengths {
                let len = *src_lens.get(b.source_region).ok_or_else(|| {
                    TransferError::InvalidInput("source region index out of bounds".into())
                })?;
                if src_end > len {
                    return Err(TransferError::InvalidInput(
                        "source block exceeds source region".into(),
                    ));
                }
            }
            if let Some(dst_lens) = destination_lengths {
                let len = *dst_lens.get(b.destination_region).ok_or_else(|| {
                    TransferError::InvalidInput("destination region index out of bounds".into())
                })?;
                if dst_end > len {
                    return Err(TransferError::InvalidInput(
                        "destination block exceeds destination region".into(),
                    ));
                }
            }
            dst_intervals.push((b.destination_region, b.destination_offset, dst_end));
            total = total.checked_add(b.byte_len).ok_or_else(|| {
                TransferError::InvalidInput("manifest byte total overflow".into())
            })?;
        }
        // Reject overlapping destination writes (multiple writers to the same bytes).
        dst_intervals.sort_unstable();
        for pair in dst_intervals.windows(2) {
            let (r0, _, end0) = pair[0];
            let (r1, start1, _) = pair[1];
            if r0 == r1 && start1 < end0 {
                return Err(TransferError::InvalidInput(
                    "manifest contains overlapping destination byte ranges".into(),
                ));
            }
        }
        Ok(total)
    }
}

/// Opaque, versioned receive capability returned by destination registration.
/// Backend-specific endpoints and memory addresses stay inside `opaque`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiveDescriptor {
    version: u32,
    backend: String,
    transfer: TransferId,
    namespace: CacheNamespace,
    schema_version: u32,
    layout_tag: String,
    region_lengths: Vec<usize>,
    opaque: Vec<u8>,
}

impl ReceiveDescriptor {
    pub(super) fn new(
        backend: impl Into<String>,
        manifest: &TransferManifest,
        region_lengths: Vec<usize>,
        opaque: Vec<u8>,
    ) -> Self {
        Self {
            version: DESCRIPTOR_VERSION,
            backend: backend.into(),
            transfer: manifest.transfer,
            namespace: manifest.namespace,
            schema_version: manifest.schema_version,
            layout_tag: manifest.layout_tag.clone(),
            region_lengths,
            opaque,
        }
    }

    pub fn backend(&self) -> &str {
        &self.backend
    }

    pub fn transfer(&self) -> TransferId {
        self.transfer
    }

    pub fn region_lengths(&self) -> &[usize] {
        &self.region_lengths
    }

    pub(super) fn opaque(&self) -> &[u8] {
        &self.opaque
    }

    pub fn validate_against(
        &self,
        expected_backend: &str,
        manifest: &TransferManifest,
    ) -> Result<(), TransferError> {
        if self.version != DESCRIPTOR_VERSION {
            return Err(TransferError::InvalidInput(format!(
                "unsupported receive descriptor version {}",
                self.version
            )));
        }
        if self.backend != expected_backend {
            return Err(TransferError::InvalidInput(format!(
                "receive descriptor backend '{}' differs from '{}'",
                self.backend, expected_backend
            )));
        }
        if self.transfer != manifest.transfer
            || self.namespace != manifest.namespace
            || self.schema_version != manifest.schema_version
            || self.layout_tag != manifest.layout_tag
        {
            return Err(TransferError::InvalidInput(
                "receive descriptor identity/schema differs from manifest".into(),
            ));
        }
        if self.region_lengths.is_empty() {
            return Err(TransferError::InvalidInput(
                "receive descriptor has no destination regions".into(),
            ));
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, TransferError> {
        serde_json::to_vec(self)
            .map_err(|e| TransferError::InvalidInput(format!("descriptor encode failed: {e}")))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TransferError> {
        let desc: Self = serde_json::from_slice(bytes)
            .map_err(|e| TransferError::InvalidInput(format!("descriptor decode failed: {e}")))?;
        if desc.version != DESCRIPTOR_VERSION {
            return Err(TransferError::InvalidInput(format!(
                "unsupported receive descriptor version {}",
                desc.version
            )));
        }
        Ok(desc)
    }
}

/// Asynchronous lifecycle events emitted by a `TransferBackend`.
///
/// Transport completion (`DestinationReady`) and source-read drainage (`SourceDrained`)
/// are deliberately separate events. `DestinationReady` means transport bytes landed
/// in registered destination buffers; model-state GPU visibility remains the caller's
/// responsibility in Step 3.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransferEvent {
    DestinationReady {
        transfer: TransferId,
        received_bytes: usize,
    },
    SourceDrained {
        transfer: TransferId,
        transferred_bytes: usize,
    },
    DestinationDrained {
        transfer: TransferId,
    },
    Failed {
        transfer: TransferId,
        role: TransferRole,
        message: String,
        /// True only when the backend proves no local/remote access to registered
        /// regions can still occur. When false, `TransferRuntime` retains leases
        /// in `TransferPhase::Draining` until an explicit `*Drained` event arrives.
        drained: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferPhase {
    Copying,
    Ready,
    Draining,
    Released,
}
