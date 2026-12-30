//! Native Mooncake Transfer Engine adapter via its official C ABI (`transfer_engine_c.h`).
//!
//! Loaded dynamically via `libloading` so offline builds and environments without
//! Mooncake continue to compile and pass non-Mooncake tests cleanly.

use std::{
    collections::{HashMap, HashSet},
    ffi::{c_char, c_int, c_void, CStr, CString},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use libloading::Library;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use super::{
    backend::TransferBackend,
    types::{
        LocalRegions, MemoryKind, MemoryPoolDesc, OwnedHostBuffer, ReceiveDescriptor,
        RegistrationId, TransferError, TransferEvent, TransferId, TransferManifest, TransferRole,
    },
};

pub const MOONCAKE_TCP_BACKEND_NAME: &str = "mooncake-tcp";
const WILDCARD_LOCATION: &str = "*";
const NOTIFY_NAME: &str = "pd_transfer_v1";

const INVALID_BATCH: u64 = u64::MAX;
const BATCH_CLEANUP_DEFERRED: c_int = 5;
const OPCODE_WRITE: c_int = 1;

const STATUS_WAITING: c_int = 0;
const STATUS_PENDING: c_int = 1;
const STATUS_INVALID: c_int = 2;
const STATUS_CANCELED: c_int = 3;
const STATUS_COMPLETED: c_int = 4;
const STATUS_TIMEOUT: c_int = 5;
const STATUS_FAILED: c_int = 6;

type SegmentId = i32;
type BatchId = u64;
type TransferEngineHandle = *mut c_void;
type TransportHandle = *mut c_void;

/// Matches `struct transfer_request` in `transfer_engine_c.h`.
#[repr(C)]
struct TransferRequestC {
    opcode: c_int,
    source: *mut c_void,
    target_id: SegmentId,
    target_offset: u64,
    length: u64,
}

/// Matches `struct notify_msg` in `transfer_engine_c.h`.
#[repr(C)]
struct NotifyMsgC {
    name: *mut c_char,
    msg: *mut c_char,
}

/// Matches `struct transfer_status` in `transfer_engine_c.h`.
#[repr(C)]
struct TransferStatusC {
    status: c_int,
    transferred_bytes: u64,
}

type CreateTransferEngineFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    u64,
    c_int,
) -> TransferEngineHandle;
type GetLocalIpAndPortFn = unsafe extern "C" fn(TransferEngineHandle, *mut c_char, usize) -> c_int;
type InstallTransportFn =
    unsafe extern "C" fn(TransferEngineHandle, *const c_char, *mut *mut c_void) -> TransportHandle;
type OpenSegmentFn = unsafe extern "C" fn(TransferEngineHandle, *const c_char) -> SegmentId;
type CloseSegmentFn = unsafe extern "C" fn(TransferEngineHandle, SegmentId) -> c_int;
type DestroyTransferEngineFn = unsafe extern "C" fn(TransferEngineHandle);
type RegisterLocalMemoryFn =
    unsafe extern "C" fn(TransferEngineHandle, *mut c_void, usize, *const c_char, c_int) -> c_int;
type UnregisterLocalMemoryFn = unsafe extern "C" fn(TransferEngineHandle, *mut c_void) -> c_int;
type AllocateBatchIdFn = unsafe extern "C" fn(TransferEngineHandle, usize) -> BatchId;
type SubmitTransferWithNotifyFn = unsafe extern "C" fn(
    TransferEngineHandle,
    BatchId,
    *mut TransferRequestC,
    usize,
    NotifyMsgC,
) -> c_int;
type GetNotifsFromEngineFn =
    unsafe extern "C" fn(TransferEngineHandle, *mut c_int) -> *mut NotifyMsgC;
type FreeNotifsMsgBufFn = unsafe extern "C" fn(*mut NotifyMsgC, c_int) -> c_int;
type GetBatchTransferStatusFn =
    unsafe extern "C" fn(TransferEngineHandle, BatchId, *mut TransferStatusC) -> c_int;
type FreeBatchIdFn = unsafe extern "C" fn(TransferEngineHandle, BatchId) -> c_int;
type EnableGracefulShutdownFn = unsafe extern "C" fn(TransferEngineHandle);

struct MooncakeApi {
    // Drop `_lib` (`libtransfer_engine.so`) before `_preloaded` (`libasio.so`).
    _lib: Library,
    _preloaded: Vec<Library>,
    create_transfer_engine: CreateTransferEngineFn,
    get_local_ip_and_port: GetLocalIpAndPortFn,
    install_transport: InstallTransportFn,
    open_segment: OpenSegmentFn,
    close_segment: CloseSegmentFn,
    destroy_transfer_engine: DestroyTransferEngineFn,
    register_local_memory: RegisterLocalMemoryFn,
    unregister_local_memory: UnregisterLocalMemoryFn,
    allocate_batch_id: AllocateBatchIdFn,
    submit_transfer_with_notify: SubmitTransferWithNotifyFn,
    get_notifs_from_engine: GetNotifsFromEngineFn,
    free_notifs_msg_buf: FreeNotifsMsgBufFn,
    get_batch_transfer_status: GetBatchTransferStatusFn,
    free_batch_id: FreeBatchIdFn,
    enable_graceful_shutdown: Option<EnableGracefulShutdownFn>,
}

// SAFETY: Resolved function pointers remain valid as long as `_lib` and `_preloaded`
// live inside `MooncakeApi`, which is held in an `Arc` outliving the engine handle.
unsafe impl Send for MooncakeApi {}
unsafe impl Sync for MooncakeApi {}

impl MooncakeApi {
    fn load(path: &Path) -> Result<Self, TransferError> {
        let mut preloaded = Vec::new();
        // Preload sibling `libasio.so` from a standard Mooncake CMake build tree if
        // present so callers do not need LD_LIBRARY_PATH adjustments.
        #[cfg(unix)]
        if let Some(src_dir) = path.parent() {
            for candidate in [
                src_dir.join("libasio.so"),
                src_dir.join("../../mooncake-common/libasio.so"),
                src_dir.join("../../mooncake-asio/libasio.so"),
            ] {
                if candidate.is_file() {
                    // RTLD_NOW | RTLD_GLOBAL makes `libasio.so` symbols visible to `libtransfer_engine.so`.
                    const RTLD_NOW: c_int = 0x2;
                    const RTLD_GLOBAL: c_int = 0x100;
                    if let Ok(lib) = unsafe {
                        libloading::os::unix::Library::open(
                            Some(&candidate),
                            RTLD_NOW | RTLD_GLOBAL,
                        )
                    } {
                        preloaded.push(Library::from(lib));
                        break;
                    }
                }
            }
        }
        let lib = unsafe { Library::new(path) }.map_err(|e| {
            TransferError::Backend(format!(
                "failed to load Mooncake library {} ({e}); build it with rust/engine/scripts/build_mooncake.sh or set MOONCAKE_TE_LIB_PATH",
                path.display()
            ))
        })?;
        unsafe {
            let load_sym = |name: &[u8]| -> Result<*const c_void, TransferError> {
                let sym: libloading::Symbol<'_, *const c_void> = lib.get(name).map_err(|e| {
                    TransferError::Backend(format!(
                        "missing Mooncake C ABI symbol {}: {e}",
                        String::from_utf8_lossy(name)
                    ))
                })?;
                Ok(*sym)
            };
            let create_transfer_engine: CreateTransferEngineFn =
                std::mem::transmute(load_sym(b"createTransferEngine\0")?);
            let get_local_ip_and_port: GetLocalIpAndPortFn =
                std::mem::transmute(load_sym(b"getLocalIpAndPort\0")?);
            let install_transport: InstallTransportFn =
                std::mem::transmute(load_sym(b"installTransport\0")?);
            let open_segment: OpenSegmentFn = std::mem::transmute(load_sym(b"openSegment\0")?);
            let close_segment: CloseSegmentFn = std::mem::transmute(load_sym(b"closeSegment\0")?);
            let destroy_transfer_engine: DestroyTransferEngineFn =
                std::mem::transmute(load_sym(b"destroyTransferEngine\0")?);
            let register_local_memory: RegisterLocalMemoryFn =
                std::mem::transmute(load_sym(b"registerLocalMemory\0")?);
            let unregister_local_memory: UnregisterLocalMemoryFn =
                std::mem::transmute(load_sym(b"unregisterLocalMemory\0")?);
            let allocate_batch_id: AllocateBatchIdFn =
                std::mem::transmute(load_sym(b"allocateBatchID\0")?);
            let submit_transfer_with_notify: SubmitTransferWithNotifyFn =
                std::mem::transmute(load_sym(b"submitTransferWithNotify\0")?);
            let get_notifs_from_engine: GetNotifsFromEngineFn =
                std::mem::transmute(load_sym(b"getNotifsFromEngine\0")?);
            let free_notifs_msg_buf: FreeNotifsMsgBufFn =
                std::mem::transmute(load_sym(b"freeNotifsMsgBuf\0")?);
            let get_batch_transfer_status: GetBatchTransferStatusFn =
                std::mem::transmute(load_sym(b"getBatchTransferStatus\0")?);
            let free_batch_id: FreeBatchIdFn = std::mem::transmute(load_sym(b"freeBatchID\0")?);
            let enable_graceful_shutdown: Option<EnableGracefulShutdownFn> = lib
                .get::<*const c_void>(b"enableGracefulShutdown\0")
                .ok()
                .map(|sym| std::mem::transmute(*sym));
            Ok(Self {
                _lib: lib,
                _preloaded: preloaded,
                create_transfer_engine,
                get_local_ip_and_port,
                install_transport,
                open_segment,
                close_segment,
                destroy_transfer_engine,
                register_local_memory,
                unregister_local_memory,
                allocate_batch_id,
                submit_transfer_with_notify,
                get_notifs_from_engine,
                free_notifs_msg_buf,
                get_batch_transfer_status,
                free_batch_id,
                enable_graceful_shutdown,
            })
        }
    }
}

#[derive(Clone, Debug)]
pub struct MooncakeConfig {
    /// Explicit path to `libtransfer_engine.so`. Defaults to `MOONCAKE_TE_LIB_PATH`
    /// or `rust/engine/.deps/mooncake/build/mooncake-transfer-engine/src/libtransfer_engine.so`.
    pub library_path: Option<PathBuf>,
    /// Local host:port hint, e.g. `"127.0.0.1:0"` (in `P2PHANDSHAKE` mode Mooncake
    /// chooses/advertises the actual RPC port via `getLocalIpAndPort`).
    pub local_hostname: String,
    /// Metadata server URI or `"P2PHANDSHAKE"` (default).
    pub metadata_server: String,
    /// Transport protocol; v1 validates `"tcp"` for host-memory transfers.
    pub protocol: String,
    pub transfer_timeout: Duration,
    pub poll_interval: Duration,
}

impl Default for MooncakeConfig {
    fn default() -> Self {
        Self {
            library_path: None,
            local_hostname: "127.0.0.1:0".into(),
            metadata_server: "P2PHANDSHAKE".into(),
            protocol: "tcp".into(),
            transfer_timeout: Duration::from_secs(30),
            poll_interval: Duration::from_millis(1),
        }
    }
}

impl MooncakeConfig {
    pub fn resolve_library_path(&self) -> PathBuf {
        if let Some(path) = &self.library_path {
            return path.clone();
        }
        if let Ok(path) = std::env::var("MOONCAKE_TE_LIB_PATH") {
            return PathBuf::from(path);
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(".deps/mooncake/build/mooncake-transfer-engine/src/libtransfer_engine.so")
    }
}

#[derive(Serialize, Deserialize)]
struct MooncakeOpaqueDescriptor {
    segment_name: String,
    region_addrs: Vec<u64>,
}

struct RawEngine {
    api: Arc<MooncakeApi>,
    handle: TransferEngineHandle,
    segments: Mutex<HashMap<String, SegmentId>>,
}

// SAFETY: Mooncake's C++ `TransferEngine` synchronizes internal metadata and
// transport operations across threads.
unsafe impl Send for RawEngine {}
unsafe impl Sync for RawEngine {}

impl RawEngine {
    fn open_segment_cached(&self, segment_name: &str) -> Result<SegmentId, TransferError> {
        {
            let guard = self.segments.lock().unwrap();
            if let Some(&id) = guard.get(segment_name) {
                return Ok(id);
            }
        }
        let c_name = CString::new(segment_name)
            .map_err(|_| TransferError::InvalidInput("NUL byte in segment name".into()))?;
        let id = unsafe { (self.api.open_segment)(self.handle, c_name.as_ptr()) };
        if id < 0 {
            return Err(TransferError::Backend(format!(
                "openSegment({segment_name}) failed with rc={id}"
            )));
        }
        self.segments
            .lock()
            .unwrap()
            .insert(segment_name.to_owned(), id);
        Ok(id)
    }

    fn evict_segment(&self, segment_name: &str) {
        if let Some(id) = self.segments.lock().unwrap().remove(segment_name) {
            unsafe { (self.api.close_segment)(self.handle, id) };
        }
    }

    fn register_raw_memory(
        &self,
        ptr: *mut c_void,
        byte_len: usize,
        remote_accessible: bool,
    ) -> Result<(), TransferError> {
        let loc = CString::new(WILDCARD_LOCATION).unwrap();
        let rc = unsafe {
            (self.api.register_local_memory)(
                self.handle,
                ptr,
                byte_len,
                loc.as_ptr(),
                c_int::from(remote_accessible),
            )
        };
        if rc != 0 {
            return Err(TransferError::Backend(format!(
                "registerLocalMemory(len={byte_len}) failed with rc={rc}"
            )));
        }
        Ok(())
    }

    fn unregister_raw_memory(&self, ptr: *mut c_void) {
        unsafe { (self.api.unregister_local_memory)(self.handle, ptr) };
    }
}

impl Drop for RawEngine {
    fn drop(&mut self) {
        let segments: Vec<SegmentId> = self
            .segments
            .lock()
            .unwrap()
            .drain()
            .map(|(_, id)| id)
            .collect();
        for id in segments {
            unsafe { (self.api.close_segment)(self.handle, id) };
        }
        if let Some(graceful) = self.api.enable_graceful_shutdown {
            unsafe { graceful(self.handle) };
        }
        if !self.handle.is_null() {
            unsafe { (self.api.destroy_transfer_engine)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

struct ActiveDestination {
    /// Backing pool slabs pinned for the lifetime of this receive.
    _pinned_backings: Vec<Arc<OwnedHostBuffer>>,
    expected_bytes: usize,
    ready_emitted: bool,
}

struct SharedState {
    engine: Arc<RawEngine>,
    pools: Mutex<HashMap<RegistrationId, MemoryPoolDesc>>,
    next_pool_id: AtomicU64,
    pool_registrations: AtomicUsize,
    destinations: Mutex<HashMap<TransferId, ActiveDestination>>,
    aborted_sources: Mutex<HashSet<TransferId>>,
    quarantined_pinned: Mutex<Vec<Arc<OwnedHostBuffer>>>,
    tx: mpsc::UnboundedSender<TransferEvent>,
    shutdown: AtomicBool,
}

/// Real Mooncake Transfer Engine backend (host-memory TCP via `transfer_engine_c.h`).
pub struct MooncakeTransferBackend {
    shared: Arc<SharedState>,
    local_segment_name: String,
    transfer_timeout: Duration,
    poll_interval: Duration,
    rx: Mutex<Option<mpsc::UnboundedReceiver<TransferEvent>>>,
    notif_thread: Mutex<Option<JoinHandle<()>>>,
    sender_threads: Mutex<Vec<JoinHandle<()>>>,
}

impl MooncakeTransferBackend {
    pub fn new(config: MooncakeConfig) -> Result<Self, TransferError> {
        if !config.protocol.eq_ignore_ascii_case("tcp") {
            return Err(TransferError::InvalidInput(format!(
                "unsupported Mooncake protocol '{}'; v1 supports 'tcp' only",
                config.protocol
            )));
        }
        let lib_path = config.resolve_library_path();
        let api = Arc::new(MooncakeApi::load(&lib_path)?);
        let (host, port) = parse_host_port(&config.local_hostname);
        let c_meta = CString::new(config.metadata_server.as_str())
            .map_err(|_| TransferError::InvalidInput("NUL byte in metadata_server".into()))?;
        let c_name = CString::new(config.local_hostname.as_str())
            .map_err(|_| TransferError::InvalidInput("NUL byte in local_hostname".into()))?;
        let c_host = CString::new(host.as_str())
            .map_err(|_| TransferError::InvalidInput("NUL byte in host".into()))?;
        let handle = unsafe {
            (api.create_transfer_engine)(c_meta.as_ptr(), c_name.as_ptr(), c_host.as_ptr(), port, 0)
        };
        if handle.is_null() {
            return Err(TransferError::Backend(
                "createTransferEngine returned null".into(),
            ));
        }
        let engine = Arc::new(RawEngine {
            api: api.clone(),
            handle,
            segments: Mutex::new(HashMap::new()),
        });
        let c_proto = CString::new(config.protocol.as_str()).unwrap();
        let transport = unsafe {
            (api.install_transport)(engine.handle, c_proto.as_ptr(), std::ptr::null_mut())
        };
        if transport.is_null() {
            return Err(TransferError::Backend(format!(
                "installTransport({}) failed",
                config.protocol
            )));
        }
        let mut buf = [0u8; 256];
        let rc = unsafe {
            (api.get_local_ip_and_port)(engine.handle, buf.as_mut_ptr() as *mut c_char, buf.len())
        };
        if rc != 0 {
            return Err(TransferError::Backend(format!(
                "getLocalIpAndPort failed with rc={rc}"
            )));
        }
        let advertised = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned();
        let local_segment_name = if config.metadata_server.eq_ignore_ascii_case("P2PHANDSHAKE") {
            advertised
        } else {
            config.local_hostname.clone()
        };
        if local_segment_name.is_empty() {
            return Err(TransferError::Backend(
                "Mooncake returned empty local segment name".into(),
            ));
        }
        let (tx, rx) = mpsc::unbounded_channel();
        let shared = Arc::new(SharedState {
            engine,
            pools: Mutex::new(HashMap::new()),
            next_pool_id: AtomicU64::new(1),
            pool_registrations: AtomicUsize::new(0),
            destinations: Mutex::new(HashMap::new()),
            aborted_sources: Mutex::new(HashSet::new()),
            quarantined_pinned: Mutex::new(Vec::new()),
            tx,
            shutdown: AtomicBool::new(false),
        });
        let poller_shared = shared.clone();
        let poll_interval = config.poll_interval.max(Duration::from_micros(200));
        let notif_thread = std::thread::Builder::new()
            .name("mooncake-notif".into())
            .spawn(move || notification_loop(poller_shared, poll_interval))
            .map_err(|e| TransferError::Backend(format!("failed to spawn notif poller: {e}")))?;

        Ok(Self {
            shared,
            local_segment_name,
            transfer_timeout: config.transfer_timeout,
            poll_interval,
            rx: Mutex::new(Some(rx)),
            notif_thread: Mutex::new(Some(notif_thread)),
            sender_threads: Mutex::new(Vec::new()),
        })
    }

    pub fn local_segment_name(&self) -> &str {
        &self.local_segment_name
    }

    pub fn pool_registration_count(&self) -> usize {
        self.shared.pool_registrations.load(Ordering::Acquire)
    }

    /// Validate that every region belongs to a pre-registered pool on this backend
    /// and return backing slab pins for lifetime safety. Zero `registerLocalMemory`
    /// calls occur per transfer.
    fn validate_and_pin_regions(
        &self,
        regions: &LocalRegions,
    ) -> Result<Vec<Arc<OwnedHostBuffer>>, TransferError> {
        let pools = self.shared.pools.lock().unwrap();
        let mut pinned_backings = Vec::with_capacity(regions.regions().len());
        for region in regions.regions() {
            if !self.supports_memory_kind(region.memory_kind()) {
                return Err(TransferError::InvalidInput(format!(
                    "Mooncake TCP backend does not support {:?} regions; GPUDirect Device memory requires RDMA + USE_CUDA",
                    region.memory_kind()
                )));
            }
            let reg_id = region.registration_id();
            let pool = pools.get(&reg_id).ok_or_else(|| {
                TransferError::InvalidInput(format!(
                    "unknown Mooncake pre-registered pool handle {}",
                    reg_id.0
                ))
            })?;
            if pool.memory_kind != region.memory_kind()
                || !pool.contains(region.addr(), region.byte_len())
            {
                return Err(TransferError::InvalidInput(format!(
                    "region addr={} len={} outside Mooncake registered pool {}",
                    region.addr(),
                    region.byte_len(),
                    reg_id.0
                )));
            }
            let (backing, _, _) = region.host_backing_pin().ok_or_else(|| {
                TransferError::InvalidInput("Mooncake TCP backend requires host backing".into())
            })?;
            pinned_backings.push(backing);
        }
        Ok(pinned_backings)
    }

    fn reap_finished_senders(&self) {
        let mut threads = self.sender_threads.lock().unwrap();
        let mut remaining = Vec::with_capacity(threads.len());
        for handle in threads.drain(..) {
            if handle.is_finished() {
                let _ = handle.join();
            } else {
                remaining.push(handle);
            }
        }
        *threads = remaining;
    }
}

impl TransferBackend for MooncakeTransferBackend {
    fn backend_name(&self) -> &'static str {
        MOONCAKE_TCP_BACKEND_NAME
    }

    fn supports_memory_kind(&self, kind: MemoryKind) -> bool {
        matches!(kind, MemoryKind::Host)
    }

    fn register_memory_pool(&self, desc: MemoryPoolDesc) -> Result<RegistrationId, TransferError> {
        desc.validate()?;
        if !self.supports_memory_kind(desc.memory_kind) {
            return Err(TransferError::InvalidInput(format!(
                "Mooncake TCP backend does not support {:?} memory pools; GPUDirect Device memory requires RDMA + USE_CUDA",
                desc.memory_kind
            )));
        }
        self.shared.engine.register_raw_memory(
            desc.base_ptr as *mut c_void,
            desc.byte_len,
            true,
        )?;
        let id = RegistrationId(self.shared.next_pool_id.fetch_add(1, Ordering::AcqRel));
        self.shared.pools.lock().unwrap().insert(id, desc);
        self.shared
            .pool_registrations
            .fetch_add(1, Ordering::AcqRel);
        Ok(id)
    }

    fn unregister_memory_pool(&self, id: RegistrationId) {
        if let Some(desc) = self.shared.pools.lock().unwrap().remove(&id) {
            self.shared
                .engine
                .unregister_raw_memory(desc.base_ptr as *mut c_void);
        }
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
        let expected_bytes = manifest.validate(None, Some(&destination.lengths()))?;
        if self
            .shared
            .destinations
            .lock()
            .unwrap()
            .contains_key(&manifest.transfer)
        {
            return Err(TransferError::InvalidInput(format!(
                "transfer {} already registered on Mooncake destination",
                manifest.transfer.0
            )));
        }
        let pinned_backings = self.validate_and_pin_regions(destination)?;
        let region_addrs: Vec<u64> = destination.regions().iter().map(|r| r.addr()).collect();
        let opaque = serde_json::to_vec(&MooncakeOpaqueDescriptor {
            segment_name: self.local_segment_name.clone(),
            region_addrs,
        })
        .map_err(|e| TransferError::Backend(e.to_string()))?;
        self.shared.destinations.lock().unwrap().insert(
            manifest.transfer,
            ActiveDestination {
                _pinned_backings: pinned_backings,
                expected_bytes,
                ready_emitted: false,
            },
        );
        Ok(ReceiveDescriptor::new(
            MOONCAKE_TCP_BACKEND_NAME,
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
        self.reap_finished_senders();
        destination.validate_against(MOONCAKE_TCP_BACKEND_NAME, manifest)?;
        let expected_bytes =
            manifest.validate(Some(&source.lengths()), Some(destination.region_lengths()))?;
        let remote: MooncakeOpaqueDescriptor = serde_json::from_slice(destination.opaque())
            .map_err(|e| {
                TransferError::InvalidInput(format!("corrupt Mooncake receive descriptor: {e}"))
            })?;
        if remote.region_addrs.len() != destination.region_lengths().len() {
            return Err(TransferError::InvalidInput(
                "Mooncake descriptor address count differs from region lengths".into(),
            ));
        }
        let pinned_backings = self.validate_and_pin_regions(source)?;
        let segment_id = self
            .shared
            .engine
            .open_segment_cached(&remote.segment_name)?;

        let mut requests = Vec::with_capacity(manifest.blocks.len());
        for block in &manifest.blocks {
            let src_addr = source.regions()[block.source_region]
                .addr()
                .checked_add(block.source_offset as u64)
                .ok_or_else(|| TransferError::InvalidInput("source address overflow".into()))?;
            let target_offset = remote.region_addrs[block.destination_region]
                .checked_add(block.destination_offset as u64)
                .ok_or_else(|| {
                    TransferError::InvalidInput("remote target address overflow".into())
                })?;
            requests.push(TransferRequestC {
                opcode: OPCODE_WRITE,
                source: src_addr as *mut c_void,
                target_id: segment_id,
                target_offset,
                length: block.byte_len as u64,
            });
        }

        let batch_id = unsafe {
            (self.shared.engine.api.allocate_batch_id)(self.shared.engine.handle, requests.len())
        };
        if batch_id == INVALID_BATCH {
            return Err(TransferError::Backend("allocateBatchID failed".into()));
        }

        let notify_name = CString::new(NOTIFY_NAME).unwrap();
        let notify_payload =
            CString::new(format!("{}:{expected_bytes}", manifest.transfer.0)).unwrap();
        let notify = NotifyMsgC {
            name: notify_name.as_ptr() as *mut c_char,
            msg: notify_payload.as_ptr() as *mut c_char,
        };
        let rc = unsafe {
            (self.shared.engine.api.submit_transfer_with_notify)(
                self.shared.engine.handle,
                batch_id,
                requests.as_mut_ptr(),
                requests.len(),
                notify,
            )
        };
        if rc != 0 {
            unsafe { (self.shared.engine.api.free_batch_id)(self.shared.engine.handle, batch_id) };
            self.shared.engine.evict_segment(&remote.segment_name);
            return Err(TransferError::Backend(format!(
                "submitTransferWithNotify failed with rc={rc}"
            )));
        }

        // Poll batch completion in a background thread so callers never block on network I/O.
        let shared = self.shared.clone();
        let transfer = manifest.transfer;
        let peer_name = remote.segment_name;
        let timeout = self.transfer_timeout;
        let poll_interval = self.poll_interval;
        let fallback_pinned = pinned_backings.clone();
        let handle = std::thread::Builder::new()
            .name(format!("mooncake-tx-{}", transfer.0))
            .spawn(move || {
                poll_source_batch(
                    shared,
                    transfer,
                    batch_id,
                    expected_bytes,
                    peer_name,
                    pinned_backings,
                    timeout,
                    poll_interval,
                )
            })
            .map_err(|e| {
                // Keep backing slabs pinned if we somehow failed to spawn the completion watcher.
                self.shared
                    .quarantined_pinned
                    .lock()
                    .unwrap()
                    .extend(fallback_pinned);
                TransferError::Backend(format!("failed to spawn transfer watcher: {e}"))
            })?;
        self.sender_threads.lock().unwrap().push(handle);
        Ok(())
    }

    fn abort(&self, transfer: TransferId, role: TransferRole) {
        match role {
            TransferRole::Source => {
                self.shared.aborted_sources.lock().unwrap().insert(transfer);
            }
            TransferRole::Destination => {
                if self
                    .shared
                    .destinations
                    .lock()
                    .unwrap()
                    .remove(&transfer)
                    .is_some()
                {
                    let _ = self
                        .shared
                        .tx
                        .send(TransferEvent::DestinationDrained { transfer });
                }
            }
        }
    }

    fn release_destination(&self, transfer: TransferId) {
        self.shared.destinations.lock().unwrap().remove(&transfer);
    }
}

impl Drop for MooncakeTransferBackend {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.notif_thread.lock().unwrap().take() {
            let _ = handle.join();
        }
        let threads: Vec<_> = self.sender_threads.lock().unwrap().drain(..).collect();
        for handle in threads {
            let _ = handle.join();
        }
        self.shared.destinations.lock().unwrap().clear();
        let remaining_pools: Vec<_> = self
            .shared
            .pools
            .lock()
            .unwrap()
            .drain()
            .map(|(_, d)| d)
            .collect();
        for pool in remaining_pools {
            self.shared
                .engine
                .unregister_raw_memory(pool.base_ptr as *mut c_void);
        }
        self.shared.quarantined_pinned.lock().unwrap().clear();
    }
}

#[allow(clippy::too_many_arguments)]
fn poll_source_batch(
    shared: Arc<SharedState>,
    transfer: TransferId,
    batch_id: BatchId,
    expected_bytes: usize,
    peer_name: String,
    pinned_backings: Vec<Arc<OwnedHostBuffer>>,
    timeout: Duration,
    poll_interval: Duration,
) {
    let deadline = Instant::now() + timeout;
    let outcome: Result<usize, String> = loop {
        if shared.shutdown.load(Ordering::Acquire) {
            break Err("Mooncake backend shutting down".into());
        }
        let mut status = TransferStatusC {
            status: STATUS_WAITING,
            transferred_bytes: 0,
        };
        let rc = unsafe {
            (shared.engine.api.get_batch_transfer_status)(
                shared.engine.handle,
                batch_id,
                &mut status,
            )
        };
        if rc != 0 {
            break Err(format!("getBatchTransferStatus failed with rc={rc}"));
        }
        match status.status {
            STATUS_COMPLETED => {
                let bytes = usize::try_from(status.transferred_bytes).unwrap_or(expected_bytes);
                let reported = if bytes == 0 { expected_bytes } else { bytes };
                break Ok(reported);
            }
            STATUS_FAILED | STATUS_CANCELED | STATUS_TIMEOUT | STATUS_INVALID => {
                break Err(format!(
                    "Mooncake transfer batch failed with status={}",
                    status.status
                ));
            }
            STATUS_WAITING | STATUS_PENDING => {
                if shared.aborted_sources.lock().unwrap().contains(&transfer) {
                    break Err("source transfer aborted".into());
                }
                if Instant::now() >= deadline {
                    break Err(format!("Mooncake transfer timed out after {timeout:?}"));
                }
                std::thread::sleep(poll_interval);
            }
            other => break Err(format!("unknown Mooncake transfer status {other}")),
        }
    };
    shared.aborted_sources.lock().unwrap().remove(&transfer);
    let free_rc = unsafe { (shared.engine.api.free_batch_id)(shared.engine.handle, batch_id) };
    match outcome {
        Ok(transferred_bytes) => {
            let _ = shared.tx.send(TransferEvent::SourceDrained {
                transfer,
                transferred_bytes,
            });
        }
        Err(message) => {
            shared.engine.evict_segment(&peer_name);
            let drained = free_rc == 0;
            if !drained || free_rc == BATCH_CLEANUP_DEFERRED {
                // Keep backing slabs alive until engine teardown if Mooncake deferred cleanup.
                shared
                    .quarantined_pinned
                    .lock()
                    .unwrap()
                    .extend(pinned_backings);
            }
            let _ = shared.tx.send(TransferEvent::Failed {
                transfer,
                role: TransferRole::Source,
                message,
                drained,
            });
        }
    }
}

fn notification_loop(shared: Arc<SharedState>, poll_interval: Duration) {
    while !shared.shutdown.load(Ordering::Acquire) {
        let mut size: c_int = 0;
        let ptr =
            unsafe { (shared.engine.api.get_notifs_from_engine)(shared.engine.handle, &mut size) };
        if !ptr.is_null() && size > 0 {
            let slice = unsafe { std::slice::from_raw_parts(ptr, size as usize) };
            for item in slice {
                if item.name.is_null() || item.msg.is_null() {
                    continue;
                }
                let name = unsafe { CStr::from_ptr(item.name) }.to_string_lossy();
                if name != NOTIFY_NAME {
                    continue;
                }
                let msg = unsafe { CStr::from_ptr(item.msg) }.to_string_lossy();
                if let Some((transfer, received_bytes)) = parse_notify_payload(&msg) {
                    let mut dests = shared.destinations.lock().unwrap();
                    if let Some(dest) = dests.get_mut(&transfer) {
                        if !dest.ready_emitted {
                            dest.ready_emitted = true;
                            let bytes = if received_bytes == 0 {
                                dest.expected_bytes
                            } else {
                                received_bytes
                            };
                            let _ = shared.tx.send(TransferEvent::DestinationReady {
                                transfer,
                                received_bytes: bytes,
                            });
                        }
                    }
                }
            }
            unsafe { (shared.engine.api.free_notifs_msg_buf)(ptr, size) };
        } else {
            std::thread::sleep(poll_interval);
        }
    }
}

fn parse_notify_payload(msg: &str) -> Option<(TransferId, usize)> {
    let (id_str, bytes_str) = msg.split_once(':')?;
    let id = id_str.parse::<u64>().ok()?;
    let bytes = bytes_str.parse::<usize>().ok()?;
    Some((TransferId(id), bytes))
}

fn parse_host_port(local_hostname: &str) -> (String, u64) {
    if let Some(stripped) = local_hostname.strip_prefix('[') {
        if let Some((host, rest)) = stripped.split_once("]:") {
            if let Ok(port) = rest.parse::<u64>() {
                return (host.to_owned(), port);
            }
        }
        return (local_hostname.to_owned(), 0);
    }
    if let Some((host, port)) = local_hostname.rsplit_once(':') {
        if !host.is_empty() {
            if let Ok(p) = port.parse::<u64>() {
                return (host.to_owned(), p);
            }
        }
    }
    (local_hostname.to_owned(), 0)
}
