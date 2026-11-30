//! Local XGameSave storage, exposed through the runtime's COM provider.
//!
//! Public signatures and structures: Microsoft Learn, XGameSave API reference:
//! https://learn.microsoft.com/gaming/gdk/docs/reference/system/xgamesave/xgamesave_members
//! Provider GUIDs and slot numbers were inspected as ABI facts in
//! `victory-hle/src/modules/xgamesave.rs` (GPL reference); implementation is independent.
//!
//! Payloads stay on disk, including pending writes and async read snapshots. A commit
//! builds a complete sibling directory, syncs it, then publishes it with renameat2.
//! An advisory lock serializes processes; abandoned staging directories are recovered
//! on open. Live update directories carry a lease so another provider cannot remove them.

use std::ffi::{c_char, c_void, CStr, CString};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::com::{Guid, E_INVALIDARG};
use crate::xasync::{self, AsyncBlock, ProviderData};
use crate::xgameruntime::{new_object, table, Table, S_OK};

pub const PROVIDER: Guid = Guid::new(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
);
pub const IID: Guid = Guid::new(
    0x1bff_f3af,
    0xf14a,
    0x40a3,
    [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
);
static IIDS: [Guid; 2] = [PROVIDER, IID];
const INVALID_NAME: i32 = 0x8083_0001u32 as i32;
const NO_ACCESS: i32 = 0x8083_0002u32 as i32;
const LOCAL_STORAGE: i32 = 0x8083_0003u32 as i32;
const UPDATE_TOO_BIG: i32 = 0x8083_0005u32 as i32;
const QUOTA_EXCEEDED: i32 = 0x8083_0006u32 as i32;
const SMALL_BUFFER: i32 = 0x8083_0007u32 as i32;
const MISSING_BLOB: i32 = 0x8083_0008u32 as i32;
const QUOTA: u64 = 256 << 20;
const UPDATE_LIMIT: u64 = 16 << 20;
type Result<T> = std::result::Result<T, i32>;
type This = *mut c_void;

pub fn query(api: &Guid, iid: &Guid) -> Option<This> {
    (*api == PROVIDER && IIDS.contains(iid)).then(|| new_object(&VTABLE, &IIDS))
}

fn trace(name: &str) {
    if crate::xgameruntime::trace_enabled() {
        eprintln!("nativ64: XGameSave{name}");
    }
}

fn io_hr(e: std::io::Error) -> i32 {
    match e.raw_os_error() {
        Some(libc::ENOSPC | libc::EDQUOT) => LOCAL_STORAGE,
        _ => NO_ACCESS,
    }
}

// Two stable FNV lanes give short path components, even for 256-byte names.
// Original names are persisted and compared on lookup: a collision is refused.
fn key(bytes: &[u8]) -> String {
    let mut a = 0xcbf2_9ce4_8422_2325u64;
    let mut b = 0x8422_2325_cbf2_9ce4u64;
    for &byte in bytes {
        a = (a ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        b = (b ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
    format!("{a:016x}{b:016x}")
}

fn cpath(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| NO_ACCESS)
}

struct Lock(File);
impl Lock {
    fn acquire(path: &Path, nonblocking: bool) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(io_hr)?;
        let flags = libc::LOCK_EX | if nonblocking { libc::LOCK_NB } else { 0 };
        // SAFETY: a live descriptor; flock does not borrow memory.
        if unsafe { libc::flock(file.as_raw_fd(), flags) } != 0 {
            return Err(io_hr(std::io::Error::last_os_error()));
        }
        Ok(Self(file))
    }
}
impl Drop for Lock {
    fn drop(&mut self) {
        // SAFETY: the file is still open.
        unsafe {
            libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

struct Directory(PathBuf);
impl Directory {
    fn temporary(root: &Path, prefix: &str) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = root.join(format!(
                ".{prefix}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io_hr(e)),
            }
        }
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sync_dir(path: &Path) -> Result<()> {
    File::open(path).and_then(|f| f.sync_all()).map_err(io_hr)
}
fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = File::create(path).map_err(io_hr)?;
    f.write_all(bytes).and_then(|_| f.sync_all()).map_err(io_hr)
}
fn text_file(path: &Path) -> Result<String> {
    let f = File::open(path).map_err(io_hr)?;
    if f.metadata().map_err(io_hr)?.len() > 4096 {
        return Err(NO_ACCESS);
    }
    let mut s = String::new();
    f.take(4097).read_to_string(&mut s).map_err(io_hr)?;
    if s.contains('\0') {
        return Err(NO_ACCESS);
    }
    Ok(s)
}
fn entries(path: &Path) -> Result<fs::ReadDir> {
    fs::read_dir(path).map_err(io_hr)
}

#[derive(Clone)]
struct Provider {
    root: PathBuf,
}
#[derive(Clone)]
struct Container {
    provider: Provider,
    name: String,
}
struct Update {
    container: Container,
    state: Mutex<UpdateState>,
}
struct UpdateState {
    dir: Directory,
    _lease: Lock,
    bytes: u64,
    submitted: bool,
}

impl Provider {
    fn open(root: PathBuf) -> Result<Self> {
        fs::create_dir_all(&root).map_err(io_hr)?;
        let p = Self { root };
        let _lock = p.lock()?;
        for entry in entries(&p.root)? {
            let entry = entry.map_err(io_hr)?;
            if !entry.file_type().map_err(io_hr)?.is_dir() {
                continue;
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with(".pending-") || name.starts_with(".deleted-") {
                fs::remove_dir_all(entry.path()).map_err(io_hr)?;
            } else if name.starts_with(".update-") {
                if let Ok(_lease) = Lock::acquire(&entry.path().join("lease"), true) {
                    fs::remove_dir_all(entry.path()).map_err(io_hr)?;
                }
            }
        }
        Ok(p)
    }
    fn lock(&self) -> Result<Lock> {
        Lock::acquire(&self.root.join(".lock"), false)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.root.join(format!("c-{}", key(name.as_bytes())))
    }
    fn used(&self) -> Result<u64> {
        let mut total = 0u64;
        for e in entries(&self.root)? {
            let e = e.map_err(io_hr)?;
            if e.file_name().to_string_lossy().starts_with("c-") {
                total = total.saturating_add(container_size(&e.path())?);
            }
        }
        Ok(total)
    }
    fn quota(&self) -> Result<i64> {
        let _lock = self.lock()?;
        Ok(QUOTA
            .saturating_sub(self.used()?)
            .min(free_space(&self.root)?) as i64)
    }
}
fn free_space(root: &Path) -> Result<u64> {
    let path = cpath(root)?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: NUL-terminated path and writable statvfs.
    if unsafe { libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) } != 0 {
        return Err(io_hr(std::io::Error::last_os_error()));
    }
    let stat = unsafe { stat.assume_init() };
    Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
}
fn container_size(dir: &Path) -> Result<u64> {
    let mut size = 0u64;
    for e in entries(&dir.join("blobs"))? {
        size = size.saturating_add(e.map_err(io_hr)?.metadata().map_err(io_hr)?.len());
    }
    Ok(size)
}
impl Container {
    fn path(&self) -> PathBuf {
        self.provider.path(&self.name)
    }
    fn exists(&self) -> Result<bool> {
        match fs::metadata(self.path()) {
            Ok(_) => {
                if text_file(&self.path().join("name"))? != self.name {
                    return Err(NO_ACCESS);
                }
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(io_hr(e)),
        }
    }
}
impl Update {
    fn new(container: Container, display: Option<&str>) -> Result<Self> {
        let _lock = container.provider.lock()?;
        // No display name keeps the current one (empty for a new container).
        let display = match display {
            Some(d) => d.to_owned(),
            None if container.exists()? => text_file(&container.path().join("display"))?,
            None => String::new(),
        };
        let dir = Directory::temporary(&container.provider.root, "update")?;
        let lease = Lock::acquire(&dir.0.join("lease"), false)?;
        for part in ["blobs", "names", "deletes"] {
            fs::create_dir(dir.0.join(part)).map_err(io_hr)?;
        }
        write_file(&dir.0.join("display"), display.as_bytes())?;
        Ok(Self {
            container,
            state: Mutex::new(UpdateState {
                dir,
                _lease: lease,
                bytes: 0,
                submitted: false,
            }),
        })
    }
    fn change(&self, name: &str, bytes: Option<&[u8]>) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.submitted {
            return Err(E_INVALIDARG);
        }
        let id = key(name.as_bytes());
        let len = bytes.map_or(0, |b| b.len() as u64);
        // The last operation on a name wins: account for the one it replaces.
        let earlier = fs::metadata(state.dir.0.join("blobs").join(&id)).map_or(0, |m| m.len());
        if state.bytes.saturating_sub(earlier).saturating_add(len) > UPDATE_LIMIT {
            return Err(UPDATE_TOO_BIG);
        }
        for part in ["blobs", "names", "deletes"] {
            match fs::remove_file(state.dir.0.join(part).join(&id)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(io_hr(e)),
                _ => {}
            }
        }
        state.bytes -= earlier.min(state.bytes);
        if let Some(bytes) = bytes {
            write_file(&state.dir.0.join("blobs").join(&id), bytes)?;
            write_file(&state.dir.0.join("names").join(&id), name.as_bytes())?;
        } else {
            write_file(&state.dir.0.join("deletes").join(&id), name.as_bytes())?;
        }
        state.bytes += len;
        Ok(())
    }
    fn submit(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.submitted {
            return Err(E_INVALIDARG);
        }
        let p = &self.container.provider;
        let _lock = p.lock()?;
        let old = self.container.path();
        let exists = self.container.exists()?;
        let pending = Directory::temporary(&p.root, "pending")?;
        for part in ["blobs", "names"] {
            fs::create_dir(pending.0.join(part)).map_err(io_hr)?;
        }
        write_file(&pending.0.join("name"), self.container.name.as_bytes())?;
        write_file(
            &pending.0.join("display"),
            text_file(&state.dir.0.join("display"))?.as_bytes(),
        )?;
        if exists {
            for e in entries(&old.join("names"))? {
                let e = e.map_err(io_hr)?;
                let id = e.file_name();
                let original = text_file(&e.path())?;
                for action in ["names", "deletes"] {
                    let change = state.dir.0.join(action).join(&id);
                    if change.exists() && text_file(&change)? != original {
                        return Err(NO_ACCESS);
                    }
                }
                if state.dir.0.join("names").join(&id).exists()
                    || state.dir.0.join("deletes").join(&id).exists()
                {
                    continue;
                }
                for part in ["names", "blobs"] {
                    fs::hard_link(old.join(part).join(&id), pending.0.join(part).join(&id))
                        .map_err(io_hr)?;
                }
            }
        }
        for e in entries(&state.dir.0.join("names"))? {
            let id = e.map_err(io_hr)?.file_name();
            for part in ["names", "blobs"] {
                fs::hard_link(
                    state.dir.0.join(part).join(&id),
                    pending.0.join(part).join(&id),
                )
                .map_err(io_hr)?;
            }
        }
        let previous = if exists { container_size(&old)? } else { 0 };
        let next = container_size(&pending.0)?;
        if p.used()?.saturating_sub(previous).saturating_add(next) > QUOTA {
            return Err(QUOTA_EXCEEDED);
        }
        // New payloads are already on disk; statvfs and write failures enforce local capacity.
        for part in ["blobs", "names", ""] {
            sync_dir(&pending.0.join(part))?;
        }
        if exists {
            let from = cpath(&pending.0)?;
            let to = cpath(&old)?;
            // SAFETY: valid paths. Exchange is one atomic publication, with the old version
            // left at the pending path for cleanup (also safe after a process interruption).
            if unsafe {
                libc::renameat2(
                    libc::AT_FDCWD,
                    from.as_ptr(),
                    libc::AT_FDCWD,
                    to.as_ptr(),
                    libc::RENAME_EXCHANGE,
                )
            } != 0
            {
                return Err(io_hr(std::io::Error::last_os_error()));
            }
        } else {
            fs::rename(&pending.0, &old).map_err(io_hr)?;
        }
        state.submitted = true;
        // The version is published; a failed directory sync must not report a failed commit.
        if let Err(e) = sync_dir(&p.root) {
            eprintln!("nativ64: XGameSave root sync failed after commit: {e:#x}");
        }
        Ok(())
    }
}

// Windows x64 public structure layouts (BlobInfo=16, Blob=24, ContainerInfo=48).
#[repr(C)]
struct BlobInfo {
    name: *const c_char,
    size: u32,
}
#[repr(C)]
struct Blob {
    info: BlobInfo,
    data: *mut u8,
}
#[repr(C)]
struct ContainerInfo {
    name: *const c_char,
    display: *const c_char,
    count: u32,
    size: u64,
    modified: i64,
    needs_sync: bool,
}
type BlobCallback = unsafe extern "win64" fn(*const BlobInfo, *mut c_void) -> bool;
type ContainerCallback = unsafe extern "win64" fn(*const ContainerInfo, *mut c_void) -> bool;
// Snapshots up to this many blobs pin each version with an open descriptor; larger ones
// reopen blob by blob, so the descriptor count stays bounded.
const PIN_LIMIT: usize = 64;
struct ReadEntry {
    name: CString,
    path: PathBuf,
    file: Option<File>,
    len: u32,
}
struct ReadSet(Vec<ReadEntry>);
impl ReadSet {
    fn size(&self) -> usize {
        self.0.len() * std::mem::size_of::<Blob>()
            + self
                .0
                .iter()
                .map(|e| e.name.as_bytes_with_nul().len() + e.len as usize)
                .sum::<usize>()
    }
    unsafe fn write(&mut self, out: *mut u8) -> Result<()> {
        let mut offset = self.0.len() * std::mem::size_of::<Blob>();
        // No intermediate payload allocation; read into the caller's final buffer.
        for (index, entry) in self.0.iter_mut().enumerate() {
            let name = out.add(offset);
            let bytes = entry.name.as_bytes_with_nul();
            name.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            offset += bytes.len();
            let data = out.add(offset);
            use std::io::{Seek, SeekFrom};
            let mut local = None;
            let file = match entry.file.as_mut() {
                Some(f) => f,
                None => local.insert(File::open(&entry.path).map_err(io_hr)?),
            };
            file.seek(SeekFrom::Start(0)).map_err(io_hr)?;
            file.read_exact(std::slice::from_raw_parts_mut(data, entry.len as usize))
                .map_err(io_hr)?;
            out.add(index * std::mem::size_of::<Blob>())
                .cast::<Blob>()
                .write_unaligned(Blob {
                    info: BlobInfo {
                        name: name.cast(),
                        size: entry.len,
                    },
                    data,
                });
            offset += entry.len as usize;
        }
        Ok(())
    }
}
fn snapshot_info(c: &Container) -> Result<Vec<ReadEntry>> {
    let _lock = c.provider.lock()?;
    if !c.exists()? {
        return Err(MISSING_BLOB);
    }
    let dir = c.path();
    let mut result = Vec::new();
    for e in entries(&dir.join("names"))? {
        let e = e.map_err(io_hr)?;
        let id = e.file_name();
        let path = dir.join("blobs").join(&id);
        let len = fs::metadata(&path).map_err(io_hr)?.len();
        if len > u32::MAX as u64 {
            return Err(NO_ACCESS);
        }
        result.push(ReadEntry {
            name: CString::new(text_file(&e.path())?).map_err(|_| NO_ACCESS)?,
            path,
            file: None,
            len: len as u32,
        });
    }
    Ok(result)
}
fn snapshot(c: &Container, names: Option<Vec<String>>) -> Result<ReadSet> {
    let _lock = c.provider.lock()?;
    if !c.exists()? {
        return Err(MISSING_BLOB);
    }
    let dir = c.path();
    let names = match names {
        Some(n) if !n.is_empty() => n,
        _ => entries(&dir.join("names"))?
            .map(|e| text_file(&e.map_err(io_hr)?.path()))
            .collect::<Result<Vec<_>>>()?,
    };
    let mut result = Vec::new();
    let mut total = 0u64;
    for name in names {
        let id = key(name.as_bytes());
        if !dir.join("names").join(&id).exists() {
            return Err(MISSING_BLOB);
        }
        if text_file(&dir.join("names").join(&id))? != name {
            return Err(NO_ACCESS);
        }
        let path = dir.join("blobs").join(&id);
        let len = fs::metadata(&path).map_err(io_hr)?.len();
        total = total.saturating_add(len);
        if total > QUOTA || len > u32::MAX as u64 {
            return Err(NO_ACCESS);
        }
        result.push(ReadEntry {
            name: CString::new(name).map_err(|_| NO_ACCESS)?,
            path,
            file: None,
            len: len as u32,
        });
    }
    if result.len() <= PIN_LIMIT {
        for entry in &mut result {
            entry.file = Some(File::open(&entry.path).map_err(io_hr)?);
        }
    }
    Ok(ReadSet(result))
}

unsafe fn text<'a>(ptr: *const c_char) -> Result<&'a str> {
    if ptr.is_null() {
        return Err(E_INVALIDARG);
    }
    CStr::from_ptr(ptr).to_str().map_err(|_| E_INVALIDARG)
}
fn valid_container(name: &str) -> bool {
    let split = name.rfind('/').map_or(0, |i| i + 1);
    !name.is_empty()
        && name.len() <= 256
        && split < name.len()
        && name.as_bytes()[..split]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b"_/".contains(b))
        && name.as_bytes()[split..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(b))
        && !name[split..].contains("..")
        && !name.ends_with('.')
}
unsafe fn blob_name<'a>(ptr: *const c_char) -> Result<&'a str> {
    let name = text(ptr)?;
    if name.is_empty() || name.len() > 256 {
        return Err(E_INVALIDARG);
    }
    Ok(name)
}
unsafe fn names(ptr: *const *const c_char, count: u32) -> Result<Option<Vec<String>>> {
    if ptr.is_null() {
        return Ok(None);
    }
    if count > 65536 {
        return Err(E_INVALIDARG);
    }
    (0..count as usize)
        .map(|i| blob_name(*ptr.add(i)).map(str::to_owned))
        .collect::<Result<Vec<_>>>()
        .map(Some)
}
unsafe fn handle<'a, T>(ptr: *const T) -> Result<&'a T> {
    ptr.as_ref().ok_or(E_INVALIDARG)
}
unsafe fn output<T>(out: *mut *mut T, value: impl FnOnce() -> Result<T>) -> Result<()> {
    if out.is_null() {
        return Err(E_INVALIDARG);
    }
    *out = std::ptr::null_mut();
    *out = Box::into_raw(Box::new(value()?));
    Ok(())
}
unsafe fn close<T>(ptr: *mut T) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}
fn hr(result: Result<()>) -> i32 {
    result.err().unwrap_or(S_OK)
}

// Async results own only handles/metadata. Cleanup releases untaken provider handles
// and file snapshots. The existing queue implementation delivers completion callbacks.
static INIT_ID: u8 = 0;
static QUOTA_ID: u8 = 0;
static READ_ID: u8 = 0;
static DELETE_ID: u8 = 0;
static SUBMIT_ID: u8 = 0;
enum AsyncResult {
    Init(Option<Box<Provider>>),
    Quota(i64),
    Read(ReadSet),
}
fn finish(block: *mut AsyncBlock, id: &'static u8, result: Result<AsyncResult>) -> i32 {
    unsafe extern "win64" fn run_inner(op: u32, data: *const ProviderData) -> i32 {
        let data = &*data;
        let state = data.context.cast::<Result<AsyncResult>>();
        match op {
            xasync::OP_BEGIN => {
                let (status, size) = match &*state {
                    Err(e) => (*e, 0),
                    Ok(AsyncResult::Read(r)) => (S_OK, r.size()),
                    _ => (S_OK, 8),
                };
                xasync::XAsyncComplete(data.block, status, size);
            }
            xasync::OP_GET_RESULT => match &mut *state {
                Ok(AsyncResult::Init(provider)) => data
                    .buffer
                    .cast::<*mut Provider>()
                    .write_unaligned(provider.take().map_or(std::ptr::null_mut(), Box::into_raw)),
                Ok(AsyncResult::Quota(value)) => data.buffer.cast::<i64>().write_unaligned(*value),
                Ok(AsyncResult::Read(read)) => return hr(read.write(data.buffer.cast())),
                Err(e) => return *e,
            },
            xasync::OP_CLEANUP => drop(Box::from_raw(state)),
            _ => {}
        }
        S_OK
    }
    extern "win64" fn run(op: u32, data: *const ProviderData) -> i32 {
        // SAFETY: xasync owns the context until its cleanup notification.
        unsafe { run_inner(op, data) }
    }
    let context = Box::into_raw(Box::new(result));
    let status = xasync::XAsyncBegin(
        block,
        context.cast(),
        (id as *const u8).cast(),
        std::ptr::null(),
        Some(run),
    );
    if status < 0 {
        unsafe {
            drop(Box::from_raw(context));
        }
    }
    status
}
fn get_result(block: *mut AsyncBlock, id: &'static u8, size: usize, out: *mut c_void) -> i32 {
    xasync::XAsyncGetResult(
        block,
        (id as *const u8).cast(),
        size,
        out,
        std::ptr::null_mut(),
    )
}

fn provider_root(config: &str) -> Result<PathBuf> {
    // This runtime currently registers the package executable, rather than a manifest
    // identity. Include the SCID supplied by the API and that registered identity.
    let module = crate::process::main_module().ok_or(NO_ACCESS)?;
    let base = std::env::var_os("XDG_DATA_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|s| !s.is_empty())
                .map(|h| PathBuf::from(h).join(".local/share"))
        })
        .ok_or(NO_ACCESS)?;
    if !base.is_absolute() {
        return Err(NO_ACCESS);
    }
    let identity = format!("{}\0{config}", module.path);
    Ok(base.join("nativ64/saves").join(key(identity.as_bytes())))
}

unsafe fn open_provider(
    user: *const c_void,
    config: *const c_char,
    location: impl FnOnce(&str) -> Result<PathBuf>,
) -> Result<Provider> {
    if user.is_null() {
        return Err(E_INVALIDARG);
    }
    // NULL and "" both name the default configuration.
    let config = if config.is_null() { "" } else { text(config)? };
    let config = if config.is_empty() { "default" } else { config };
    Provider::open(location(config)?)
}

unsafe extern "win64" fn initialize(
    _: This,
    user: *const c_void,
    config: *const c_char,
    _sync: bool,
    out: *mut *mut Provider,
) -> i32 {
    trace("InitializeProvider");
    hr(output(out, || open_provider(user, config, provider_root)))
}
unsafe extern "win64" fn initialize_async(
    _: This,
    user: *const c_void,
    config: *const c_char,
    _sync: bool,
    block: *mut AsyncBlock,
) -> i32 {
    trace("InitializeProviderAsync");
    if block.is_null() {
        return E_INVALIDARG;
    }
    let result =
        open_provider(user, config, provider_root).map(|p| AsyncResult::Init(Some(Box::new(p))));
    finish(block, &INIT_ID, result)
}
unsafe extern "win64" fn initialize_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut *mut Provider,
) -> i32 {
    trace("InitializeProviderResult");
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    get_result(block, &INIT_ID, 8, out.cast())
}
unsafe extern "win64" fn close_provider(_: This, p: *mut Provider) {
    trace("CloseProvider");
    close(p);
}
unsafe extern "win64" fn quota(_: This, p: *const Provider, out: *mut i64) -> i32 {
    trace("GetRemainingQuota");
    hr((|| {
        if out.is_null() {
            return Err(E_INVALIDARG);
        }
        *out = handle(p)?.quota()?;
        Ok(())
    })())
}
unsafe extern "win64" fn quota_async(_: This, p: *const Provider, block: *mut AsyncBlock) -> i32 {
    trace("GetRemainingQuotaAsync");
    finish(
        block,
        &QUOTA_ID,
        handle(p).and_then(Provider::quota).map(AsyncResult::Quota),
    )
}
unsafe extern "win64" fn quota_result(_: This, block: *mut AsyncBlock, out: *mut i64) -> i32 {
    trace("GetRemainingQuotaResult");
    if out.is_null() {
        return E_INVALIDARG;
    }
    get_result(block, &QUOTA_ID, 8, out.cast())
}
fn delete(p: &Provider, name: &str) -> Result<()> {
    if !valid_container(name) {
        return Err(INVALID_NAME);
    }
    let _lock = p.lock()?;
    let c = Container {
        provider: p.clone(),
        name: name.to_owned(),
    };
    if c.exists()? {
        let tomb = Directory::temporary(&p.root, "deleted")?;
        fs::rename(c.path(), &tomb.0).map_err(io_hr)?;
        sync_dir(&p.root)?;
    }
    Ok(())
}
unsafe extern "win64" fn delete_container(_: This, p: *const Provider, name: *const c_char) -> i32 {
    trace("DeleteContainer");
    hr((|| delete(handle(p)?, text(name)?))())
}
unsafe extern "win64" fn delete_async(
    _: This,
    p: *const Provider,
    name: *const c_char,
    block: *mut AsyncBlock,
) -> i32 {
    trace("DeleteContainerAsync");
    if block.is_null() {
        return E_INVALIDARG;
    }
    xasync::finished(
        block,
        (&DELETE_ID as *const u8).cast(),
        hr((|| delete(handle(p)?, text(name)?))()),
        Vec::new(),
    )
}
unsafe extern "win64" fn delete_result(_: This, block: *mut AsyncBlock) -> i32 {
    trace("DeleteContainerResult");
    get_result(block, &DELETE_ID, 0, std::ptr::null_mut())
}
unsafe extern "win64" fn create_container(
    _: This,
    p: *const Provider,
    name: *const c_char,
    out: *mut *mut Container,
) -> i32 {
    trace("CreateContainer");
    hr(output(out, || {
        let p = handle(p)?;
        let name = text(name)?;
        if !valid_container(name) {
            return Err(INVALID_NAME);
        }
        Ok(Container {
            provider: p.clone(),
            name: name.to_owned(),
        })
    }))
}
unsafe extern "win64" fn close_container(_: This, c: *mut Container) {
    trace("CloseContainer");
    close(c);
}

fn report_containers(
    p: &Provider,
    filter: impl Fn(&str) -> bool,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> Result<()> {
    let callback = callback.ok_or(E_INVALIDARG)?;
    // Snapshot metadata under the lock; release it before invoking title code.
    let records = {
        let _lock = p.lock()?;
        let mut records = Vec::new();
        for e in entries(&p.root)? {
            let e = e.map_err(io_hr)?;
            if !e.file_name().to_string_lossy().starts_with("c-") {
                continue;
            }
            let dir = e.path();
            // A damaged container directory is skipped rather than failing the listing.
            let record = (|| -> Result<Option<_>> {
                let name = text_file(&dir.join("name"))?;
                if !filter(&name) {
                    return Ok(None);
                }
                let display = text_file(&dir.join("display"))?;
                let count = entries(&dir.join("names"))?.count() as u32;
                let size = container_size(&dir)?;
                let modified = fs::metadata(dir.join("display"))
                    .and_then(|m| m.modified())
                    .map_err(io_hr)?
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs() as i64;
                Ok(Some((
                    CString::new(name).map_err(|_| NO_ACCESS)?,
                    CString::new(display).map_err(|_| NO_ACCESS)?,
                    count,
                    size,
                    modified,
                )))
            })();
            if let Ok(Some(record)) = record {
                records.push(record);
            }
        }
        records
    };
    for (name, display, count, size, modified) in records {
        let info = ContainerInfo {
            name: name.as_ptr(),
            display: display.as_ptr(),
            count,
            size,
            modified,
            needs_sync: false,
        };
        // SAFETY: the callback and context are supplied by the caller; strings live through it.
        if !unsafe { callback(&info, context) } {
            break;
        }
    }
    Ok(())
}
unsafe extern "win64" fn container_info(
    _: This,
    p: *const Provider,
    name: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> i32 {
    trace("GetContainerInfo");
    hr((|| {
        let name = text(name)?;
        if !valid_container(name) {
            return Err(INVALID_NAME);
        }
        report_containers(handle(p)?, |n| n == name, context, callback)
    })())
}
unsafe extern "win64" fn enumerate_containers(
    _: This,
    p: *const Provider,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> i32 {
    trace("EnumerateContainerInfo");
    hr(handle(p).and_then(|p| report_containers(p, |_| true, context, callback)))
}
unsafe extern "win64" fn enumerate_containers_by_name(
    _: This,
    p: *const Provider,
    prefix: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> i32 {
    trace("EnumerateContainerInfoByName");
    hr((|| {
        let prefix = text(prefix)?;
        report_containers(handle(p)?, |n| n.starts_with(prefix), context, callback)
    })())
}
fn report_blobs(
    c: &Container,
    prefix: &str,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> Result<()> {
    let callback = callback.ok_or(E_INVALIDARG)?;
    // Metadata only: no blob is opened, whatever the count.
    let read = match snapshot_info(c) {
        Err(MISSING_BLOB) => Vec::new(),
        other => other?,
    };
    for entry in read
        .iter()
        .filter(|e| e.name.to_bytes().starts_with(prefix.as_bytes()))
    {
        let info = BlobInfo {
            name: entry.name.as_ptr(),
            size: entry.len,
        };
        // SAFETY: caller-provided callback, borrowed strings remain live.
        if !unsafe { callback(&info, context) } {
            break;
        }
    }
    Ok(())
}
unsafe extern "win64" fn enumerate_blobs(
    _: This,
    c: *const Container,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> i32 {
    trace("EnumerateBlobInfo");
    hr(handle(c).and_then(|c| report_blobs(c, "", context, callback)))
}
unsafe extern "win64" fn enumerate_blobs_by_name(
    _: This,
    c: *const Container,
    prefix: *const c_char,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> i32 {
    trace("EnumerateBlobInfoByName");
    hr((|| {
        report_blobs(handle(c)?, text(prefix)?, context, callback)
    })())
}
unsafe extern "win64" fn read_blobs(
    _: This,
    c: *const Container,
    requested: *const *const c_char,
    count: *mut u32,
    size: usize,
    out: *mut u8,
) -> i32 {
    trace("ReadBlobData");
    hr((|| {
        if count.is_null() {
            return Err(E_INVALIDARG);
        }
        let mut read = snapshot(handle(c)?, names(requested, *count)?)?;
        if size < read.size() || (out.is_null() && read.size() != 0) {
            return Err(SMALL_BUFFER);
        }
        read.write(out)?;
        *count = read.0.len() as u32;
        Ok(())
    })())
}
unsafe extern "win64" fn read_async(
    _: This,
    c: *const Container,
    requested: *const *const c_char,
    count: u32,
    block: *mut AsyncBlock,
) -> i32 {
    trace("ReadBlobDataAsync");
    finish(
        block,
        &READ_ID,
        (|| snapshot(handle(c)?, names(requested, count)?).map(AsyncResult::Read))(),
    )
}
unsafe extern "win64" fn read_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    out: *mut u8,
    count: *mut u32,
) -> i32 {
    trace("ReadBlobDataResult");
    if count.is_null() {
        return E_INVALIDARG;
    }
    let mut used = 0;
    let status = xasync::XAsyncGetResult(
        block,
        (&READ_ID as *const u8).cast(),
        size,
        out.cast(),
        &mut used,
    );
    if status == xasync::E_NOT_SUFFICIENT_BUFFER {
        return SMALL_BUFFER;
    }
    if status >= 0 {
        *count = if used == 0 {
            0
        } else {
            ((out.cast::<usize>().read_unaligned() - out as usize) / std::mem::size_of::<Blob>())
                as u32
        };
    }
    status
}
unsafe extern "win64" fn create_update(
    _: This,
    c: *const Container,
    display: *const c_char,
    out: *mut *mut Update,
) -> i32 {
    trace("CreateUpdate");
    hr(output(out, || {
        Update::new(
            handle(c)?.clone(),
            if display.is_null() {
                None
            } else {
                Some(text(display)?)
            },
        )
    }))
}
unsafe extern "win64" fn close_update(_: This, u: *mut Update) {
    trace("CloseUpdate");
    close(u);
}
unsafe extern "win64" fn write_blob(
    _: This,
    u: *const Update,
    name: *const c_char,
    data: *const u8,
    size: usize,
) -> i32 {
    trace("SubmitBlobWrite");
    hr((|| {
        if size as u64 > UPDATE_LIMIT {
            return Err(UPDATE_TOO_BIG);
        }
        if data.is_null() && size != 0 {
            return Err(E_INVALIDARG);
        }
        let data = if size == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(data, size)
        };
        handle(u)?.change(blob_name(name)?, Some(data))
    })())
}
unsafe extern "win64" fn delete_blob(_: This, u: *const Update, name: *const c_char) -> i32 {
    trace("SubmitBlobDelete");
    hr((|| handle(u)?.change(blob_name(name)?, None))())
}
unsafe extern "win64" fn submit(_: This, u: *const Update) -> i32 {
    trace("SubmitUpdate");
    hr(handle(u).and_then(Update::submit))
}
unsafe extern "win64" fn submit_async(_: This, u: *const Update, block: *mut AsyncBlock) -> i32 {
    trace("SubmitUpdateAsync");
    if block.is_null() {
        return E_INVALIDARG;
    }
    xasync::finished(
        block,
        (&SUBMIT_ID as *const u8).cast(),
        hr(handle(u).and_then(Update::submit)),
        Vec::new(),
    )
}
unsafe extern "win64" fn submit_result(_: This, block: *mut AsyncBlock) -> i32 {
    trace("SubmitUpdateResult");
    get_result(block, &SUBMIT_ID, 0, std::ptr::null_mut())
}

unsafe extern "win64" fn unknown<const SLOT: usize>() -> i32 {
    trace("Unknown");
    crate::xgameruntime::slot_trap::<{ crate::xgameruntime::AREA_SAVE }, SLOT>()
}

// Slots 3..29 follow the reference provider's ABI, with public API signatures
// preceded by `this`. Trailing defensive slots refuse unknown methods without aborting.
static VTABLE: Table<64> = table!(64;
    initialize, initialize_async, initialize_result, close_provider,
    quota, quota_async, quota_result, delete_container, delete_async, delete_result,
    container_info, enumerate_containers, enumerate_containers_by_name,
    create_container, close_container, enumerate_blobs, enumerate_blobs_by_name,
    read_blobs, read_async, read_result, create_update, close_update, write_blob,
    delete_blob, submit, submit_async, submit_result,
    unknown::<30>, unknown::<31>, unknown::<32>, unknown::<33>, unknown::<34>, unknown::<35>,
    unknown::<36>, unknown::<37>, unknown::<38>, unknown::<39>, unknown::<40>, unknown::<41>,
    unknown::<42>, unknown::<43>, unknown::<44>, unknown::<45>, unknown::<46>, unknown::<47>,
    unknown::<48>, unknown::<49>, unknown::<50>, unknown::<51>, unknown::<52>, unknown::<53>,
    unknown::<54>, unknown::<55>, unknown::<56>, unknown::<57>, unknown::<58>, unknown::<59>,
    unknown::<60>, unknown::<61>, unknown::<62>, unknown::<63>,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xgameruntime::{method, QueryApiImpl};
    use std::ptr::{null, null_mut};

    fn sandbox() -> Directory {
        Directory::temporary(&std::env::temp_dir(), "nativ64-save-test").unwrap()
    }
    fn provider(root: &Path) -> Provider {
        // Exercise the same initializer without changing process-global paths/environment.
        unsafe {
            open_provider(
                std::ptr::dangling::<c_void>(),
                c"test-config".as_ptr(),
                |_| Ok(root.to_path_buf()),
            )
            .unwrap()
        }
    }
    fn container(p: &Provider, name: &str) -> Container {
        Container {
            provider: p.clone(),
            name: name.to_owned(),
        }
    }
    fn block() -> AsyncBlock {
        AsyncBlock {
            queue: null(),
            context: null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }
    fn commit(c: &Container, changes: &[(&str, Option<&[u8]>)]) {
        let u = Update::new(c.clone(), Some("test display")).unwrap();
        for (name, bytes) in changes {
            u.change(name, *bytes).unwrap();
        }
        u.submit().unwrap();
    }
    unsafe fn contents(out: &[u8], count: usize) -> Vec<(String, Vec<u8>)> {
        (0..count)
            .map(|i| {
                let blob = out.as_ptr().add(i * 24).cast::<Blob>().read_unaligned();
                (
                    CStr::from_ptr(blob.info.name).to_str().unwrap().to_owned(),
                    std::slice::from_raw_parts(blob.data, blob.info.size as usize).to_vec(),
                )
            })
            .collect()
    }

    #[test]
    fn provider_interfaces_and_layouts() {
        assert_eq!(std::mem::size_of::<BlobInfo>(), 16);
        assert_eq!(std::mem::size_of::<Blob>(), 24);
        assert_eq!(std::mem::size_of::<ContainerInfo>(), 48);
        assert_eq!(std::mem::offset_of!(ContainerInfo, size), 24);
        assert_eq!(std::mem::offset_of!(ContainerInfo, modified), 32);
        unsafe {
            for iid in IIDS {
                let mut obj = null_mut();
                assert_eq!(QueryApiImpl(&PROVIDER, &iid, &mut obj), S_OK);
                let initialize: unsafe extern "win64" fn(
                    This,
                    *const c_void,
                    *const c_char,
                    bool,
                    *mut *mut Provider,
                ) -> i32 = method(obj, 3);
                let mut out = std::ptr::dangling_mut::<Provider>();
                assert_eq!(
                    initialize(obj, null(), null(), false, &mut out),
                    E_INVALIDARG
                );
                assert!(out.is_null());
                let unknown: unsafe extern "win64" fn(This) -> i32 = method(obj, 30);
                assert_eq!(unknown(obj), crate::xgameruntime::E_NOTIMPL);
                assert_eq!(unknown(obj), crate::xgameruntime::E_NOTIMPL);
                let release: unsafe extern "win64" fn(This) -> u32 = method(obj, 2);
                assert_eq!(release(obj), 0);
            }
            let mut obj = std::ptr::dangling_mut::<c_void>();
            assert_eq!(
                QueryApiImpl(&PROVIDER, &crate::xasync::PROVIDER, &mut obj),
                crate::xgameruntime::E_API_NOT_FOUND
            );
            assert!(obj.is_null());
        }
    }

    #[test]
    fn disk_round_trip_through_provider_slots() {
        let root = sandbox();
        let p = provider(&root.0);
        unsafe {
            let mut obj = null_mut();
            assert_eq!(QueryApiImpl(&PROVIDER, &IID, &mut obj), S_OK);
            let create: unsafe extern "win64" fn(
                This,
                *const Provider,
                *const c_char,
                *mut *mut Container,
            ) -> i32 = method(obj, 16);
            let update: unsafe extern "win64" fn(
                This,
                *const Container,
                *const c_char,
                *mut *mut Update,
            ) -> i32 = method(obj, 23);
            let write: unsafe extern "win64" fn(
                This,
                *const Update,
                *const c_char,
                *const u8,
                usize,
            ) -> i32 = method(obj, 25);
            let submit: unsafe extern "win64" fn(This, *const Update) -> i32 = method(obj, 27);
            let enumerate: unsafe extern "win64" fn(
                This,
                *const Container,
                *mut c_void,
                Option<BlobCallback>,
            ) -> i32 = method(obj, 18);
            let read: unsafe extern "win64" fn(
                This,
                *const Container,
                *const *const c_char,
                *mut u32,
                usize,
                *mut u8,
            ) -> i32 = method(obj, 20);
            let quota: unsafe extern "win64" fn(This, *const Provider, *mut i64) -> i32 =
                method(obj, 7);
            let close_u: unsafe extern "win64" fn(This, *mut Update) = method(obj, 24);
            let close_c: unsafe extern "win64" fn(This, *mut Container) = method(obj, 17);
            let release: unsafe extern "win64" fn(This) -> u32 = method(obj, 2);
            let mut c = null_mut();
            assert_eq!(create(obj, &p, c"slot/state".as_ptr(), &mut c), S_OK);
            assert!(!(*c).path().exists());
            let mut u = null_mut();
            assert_eq!(update(obj, c, c"test display".as_ptr(), &mut u), S_OK);
            assert_eq!(write(obj, u, c"alpha".as_ptr(), b"abc".as_ptr(), 3), S_OK);
            assert_eq!(write(obj, u, c"empty".as_ptr(), null(), 0), S_OK);
            assert_eq!(
                write(obj, u, c"../beta".as_ptr(), b"12345".as_ptr(), 5),
                S_OK
            );
            assert_eq!(snapshot(&*c, None).err(), Some(MISSING_BLOB));
            assert_eq!(submit(obj, u), S_OK);
            assert_eq!(submit(obj, u), E_INVALIDARG);
            close_u(obj, u);
            let mut seen = Vec::<(String, u32)>::new();
            unsafe extern "win64" fn collect(info: *const BlobInfo, ctx: *mut c_void) -> bool {
                let info = &*info;
                let seen = &mut *ctx.cast::<Vec<(String, u32)>>();
                seen.push((
                    CStr::from_ptr(info.name).to_str().unwrap().to_owned(),
                    info.size,
                ));
                true
            }
            assert_eq!(
                enumerate(obj, c, (&mut seen as *mut Vec<_>).cast(), Some(collect)),
                S_OK
            );
            seen.sort();
            assert_eq!(
                seen,
                [
                    ("../beta".into(), 5),
                    ("alpha".into(), 3),
                    ("empty".into(), 0)
                ]
            );
            let requested = [c"alpha".as_ptr(), c"empty".as_ptr(), c"../beta".as_ptr()];
            let mut count = 3;
            let mut out = vec![0xa5; 256];
            assert_eq!(
                read(obj, c, requested.as_ptr(), &mut count, 1, out.as_mut_ptr()),
                SMALL_BUFFER
            );
            assert_eq!(out, vec![0xa5; 256]);
            assert_eq!(
                read(
                    obj,
                    c,
                    requested.as_ptr(),
                    &mut count,
                    out.len(),
                    out.as_mut_ptr()
                ),
                S_OK
            );
            assert_eq!(
                contents(&out, count as usize),
                [
                    ("alpha".into(), b"abc".to_vec()),
                    ("empty".into(), vec![]),
                    ("../beta".into(), b"12345".to_vec())
                ]
            );
            let missing = [c"missing".as_ptr()];
            count = 1;
            assert_eq!(
                read(
                    obj,
                    c,
                    missing.as_ptr(),
                    &mut count,
                    out.len(),
                    out.as_mut_ptr()
                ),
                MISSING_BLOB
            );
            let mut available = -1;
            assert_eq!(quota(obj, &p, &mut available), S_OK);
            assert_eq!(
                available as u64,
                (QUOTA - 8).min(free_space(&root.0).unwrap())
            );
            close_c(obj, c);
            release(obj);
        }
        let reopened = provider(&root.0);
        assert_eq!(reopened.used().unwrap(), 8);
        let c = container(&reopened, "slot/state");
        assert_eq!(snapshot(&c, None).unwrap().0.len(), 3);
        assert!(!root.0.join("beta").exists());
    }

    #[test]
    fn commits_preserve_other_blobs_and_async_reads_pin_versions() {
        let root = sandbox();
        let p = provider(&root.0);
        let c = container(&p, "test");
        commit(&c, &[("one", Some(b"old")), ("two", Some(b"keep"))]);
        unsafe {
            let mut b = block();
            let names = [c"one".as_ptr()];
            assert_eq!(read_async(null_mut(), &c, names.as_ptr(), 1, &mut b), S_OK);
            assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
            commit(&c, &[("one", Some(b"new value"))]);
            assert_eq!(p.used().unwrap(), 13);
            let mut needed = 0;
            assert_eq!(xasync::XAsyncGetResultSize(&mut b, &mut needed), S_OK);
            let mut bytes = vec![0; needed];
            let mut count = 0;
            assert_eq!(
                read_result(null_mut(), &mut b, 1, bytes.as_mut_ptr(), &mut count),
                SMALL_BUFFER
            );
            assert_eq!(
                read_result(
                    null_mut(),
                    &mut b,
                    bytes.len(),
                    bytes.as_mut_ptr(),
                    &mut count
                ),
                S_OK
            );
            assert_eq!(
                contents(&bytes, count as usize),
                [("one".into(), b"old".to_vec())]
            );
            let mut q = block();
            assert_eq!(quota_async(null_mut(), &p, &mut q), S_OK);
            let mut available = 0;
            assert_eq!(quota_result(null_mut(), &mut q, &mut available), S_OK);
            assert_eq!(
                available as u64,
                (QUOTA - 13).min(free_space(&root.0).unwrap())
            );
            let u = Update::new(c.clone(), Some("changed")).unwrap();
            assert_eq!(delete_blob(null_mut(), &u, c"one".as_ptr()), S_OK);
            assert_eq!(submit_async(null_mut(), &u, &mut b), S_OK);
            assert_eq!(submit_result(null_mut(), &mut b), S_OK);
            assert_eq!(p.used().unwrap(), 4);
            assert_eq!(delete_async(null_mut(), &p, c"test".as_ptr(), &mut b), S_OK);
            assert_eq!(delete_result(null_mut(), &mut b), S_OK);
            assert_eq!(p.used().unwrap(), 0);
        }
    }

    #[test]
    fn recovery_discards_unpublished_versions_but_keeps_live_updates() {
        let root = sandbox();
        let p = provider(&root.0);
        let c = container(&p, "recover");
        commit(&c, &[("state", Some(b"committed"))]);
        let live = Update::new(c.clone(), Some("live")).unwrap();
        live.change("state", Some(b"pending")).unwrap();
        let live_path = live.state.lock().unwrap().dir.0.clone();
        let abandoned = root.0.join(".update-abandoned");
        fs::create_dir(&abandoned).unwrap();
        fs::write(abandoned.join("lease"), []).unwrap();
        for name in [
            ".pending-before-publish",
            ".pending-old-version",
            ".deleted-interrupted",
        ] {
            fs::create_dir(root.0.join(name)).unwrap();
            fs::write(root.0.join(name).join("partial"), b"incomplete").unwrap();
        }
        let again = provider(&root.0);
        assert_eq!(again.used().unwrap(), 9);
        assert!(live_path.exists());
        assert!(!abandoned.exists());
        assert!(!root.0.join(".pending-before-publish").exists());
        live.submit().unwrap();
        assert_eq!(p.used().unwrap(), 7);
        drop(live);
        assert!(!live_path.exists());
        assert!(c.path().exists());
    }

    #[test]
    fn update_limit_quota_failures_and_error_codes() {
        assert_eq!(
            io_hr(std::io::Error::from_raw_os_error(libc::EACCES)),
            NO_ACCESS
        );
        assert_eq!(
            io_hr(std::io::Error::from_raw_os_error(libc::ENOSPC)),
            LOCAL_STORAGE
        );
        assert_eq!(
            io_hr(std::io::Error::from_raw_os_error(libc::EDQUOT)),
            LOCAL_STORAGE
        );
        let root = sandbox();
        let p = provider(&root.0);
        let c = container(&p, "quota");
        commit(&c, &[("original", Some(b"old"))]);
        let u = Update::new(c.clone(), Some("next")).unwrap();
        u.change("new", Some(b"new")).unwrap();
        // A sparse existing file exercises quota enforcement without allocating 256 MiB.
        let file = File::options()
            .write(true)
            .open(c.path().join("blobs").join(key(b"original")))
            .unwrap();
        file.set_len(QUOTA).unwrap();
        assert_eq!(u.submit(), Err(QUOTA_EXCEEDED));
        assert_eq!(p.used().unwrap(), QUOTA);
        assert!(!c.path().join("names").join(key(b"new")).exists());
        unsafe {
            assert_eq!(
                write_blob(
                    null_mut(),
                    &u,
                    c"large".as_ptr(),
                    null(),
                    UPDATE_LIMIT as usize + 1
                ),
                UPDATE_TOO_BIG
            );
            assert_eq!(
                write_blob(null_mut(), &u, c"null".as_ptr(), null(), 1),
                E_INVALIDARG
            );
            assert_eq!(
                create_container(null_mut(), &p, c"../escape".as_ptr(), &mut null_mut()),
                INVALID_NAME
            );
            assert_eq!(
                read_blobs(null_mut(), &c, null(), null_mut(), 0, null_mut()),
                E_INVALIDARG
            );
            assert_eq!(
                initialize_async(null_mut(), null(), null(), false, null_mut()),
                E_INVALIDARG
            );
        }
        let blocked = root.0.join("file");
        fs::write(&blocked, []).unwrap();
        assert!(matches!(
            Provider::open(blocked.join("child")),
            Err(NO_ACCESS)
        ));
    }

    #[test]
    fn payloads_stay_on_disk_at_the_update_limit() {
        let root = sandbox();
        let p = provider(&root.0);
        let c = container(&p, "bounded");
        let update = Update::new(c.clone(), Some("limit")).unwrap();
        let chunk = vec![0x5a; 1 << 20];
        for i in 0..16 {
            update.change(&format!("blob{i}"), Some(&chunk)).unwrap();
        }
        assert_eq!(update.change("extra", Some(b"x")), Err(UPDATE_TOO_BIG));
        update.submit().unwrap();
        assert_eq!(container_size(&c.path()).unwrap(), UPDATE_LIMIT);
        let mut read = snapshot(&c, Some(vec!["blob15".into()])).unwrap();
        let mut out = vec![0; read.size()];
        unsafe {
            read.write(out.as_mut_ptr()).unwrap();
        }
        let result = unsafe { out.as_ptr().cast::<Blob>().read_unaligned() };
        assert_eq!(
            unsafe { std::slice::from_raw_parts(result.data, result.info.size as usize) },
            chunk
        );
    }

    #[test]
    fn metadata_callbacks_can_reenter_and_long_names_work() {
        let root = sandbox();
        let p = provider(&root.0);
        let long = format!("{}x", "a/".repeat(127));
        assert_eq!(long.len(), 255);
        let c = container(&p, &long);
        commit(&c, &[("state", Some(b"test"))]);
        struct Seen {
            p: *const Provider,
            count: usize,
        }
        unsafe extern "win64" fn callback(
            info: *const ContainerInfo,
            context: *mut c_void,
        ) -> bool {
            let seen = &mut *context.cast::<Seen>();
            assert_eq!((*info).count, 1);
            assert_eq!((*info).size, 4);
            assert!(!(*info).needs_sync);
            assert_eq!(CStr::from_ptr((*info).display).to_bytes(), b"test display");
            assert!((*info).modified > 0);
            assert!((*seen.p).quota().unwrap() > 0);
            seen.count += 1;
            false
        }
        let mut seen = Seen { p: &p, count: 0 };
        unsafe {
            let name = CString::new(long).unwrap();
            assert_eq!(
                container_info(
                    null_mut(),
                    &p,
                    name.as_ptr(),
                    (&mut seen as *mut Seen).cast(),
                    Some(callback)
                ),
                S_OK
            );
            assert_eq!(seen.count, 1);
            assert_eq!(
                enumerate_containers_by_name(
                    null_mut(),
                    &p,
                    c"missing".as_ptr(),
                    (&mut seen as *mut Seen).cast(),
                    Some(callback)
                ),
                S_OK
            );
            assert_eq!(seen.count, 1);
        }
    }

    #[test]
    fn public_initializers_use_xdg_and_deliver_completion() {
        const CHILD_ROOT: &str = "NATIV64_TEST_SAVE_ROOT";
        if let Some(root) = std::env::var_os(CHILD_ROOT) {
            // Environment and module registration stay in this isolated test process.
            crate::process::set_main_module(0, "/synthetic/package/test.exe");
            let root = PathBuf::from(root);
            unsafe {
                let mut obj = null_mut();
                assert_eq!(QueryApiImpl(&PROVIDER, &IID, &mut obj), S_OK);
                let init: unsafe extern "win64" fn(
                    This,
                    *const c_void,
                    *const c_char,
                    bool,
                    *mut *mut Provider,
                ) -> i32 = method(obj, 3);
                let init_async: unsafe extern "win64" fn(
                    This,
                    *const c_void,
                    *const c_char,
                    bool,
                    *mut AsyncBlock,
                ) -> i32 = method(obj, 4);
                let result: unsafe extern "win64" fn(
                    This,
                    *mut AsyncBlock,
                    *mut *mut Provider,
                ) -> i32 = method(obj, 5);
                let user = std::ptr::dangling::<c_void>();
                let mut provider = null_mut();
                assert_eq!(
                    init(obj, user, c"config-a".as_ptr(), false, &mut provider),
                    S_OK
                );
                let path = (*provider).root.clone();
                assert!(path.starts_with(root.join("nativ64/saves")));
                assert_eq!(path.file_name().unwrap().len(), 32);
                close_provider(obj, provider);
                let mut queue = null();
                assert_eq!(xasync::XTaskQueueCreate(0, 0, &mut queue), S_OK);
                let mut completed = false;
                extern "win64" fn callback(block: *mut AsyncBlock) {
                    unsafe {
                        *(*block).context.cast::<bool>() = true;
                    }
                }
                let mut b = block();
                b.queue = queue;
                b.context = (&mut completed as *mut bool).cast();
                b.callback = Some(callback);
                assert_eq!(
                    init_async(obj, user, c"config-a".as_ptr(), true, &mut b),
                    S_OK
                );
                assert!(!completed);
                assert!(xasync::XTaskQueueDispatch(queue, 1, 0));
                assert!(completed);
                assert_eq!(result(obj, &mut b, &mut provider), S_OK);
                assert_eq!((*provider).root, path);
                close_provider(obj, provider);
                xasync::XTaskQueueCloseHandle(queue);
                assert_eq!(
                    init(obj, user, c"config-b".as_ptr(), false, &mut provider),
                    S_OK
                );
                assert_ne!((*provider).root, path);
                close_provider(obj, provider);
                let release: unsafe extern "win64" fn(This) -> u32 = method(obj, 2);
                release(obj);
            }
            return;
        }
        let root = sandbox();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "xgamesave::tests::public_initializers_use_xdg_and_deliver_completion",
                "--quiet",
            ])
            .env(CHILD_ROOT, &root.0)
            .env("XDG_DATA_HOME", &root.0)
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    fn async_init_transfers_handle_and_empty_reads_complete() {
        let root = sandbox();
        let p = provider(&root.0);
        unsafe {
            let mut b = block();
            assert_eq!(
                finish(&mut b, &INIT_ID, Ok(AsyncResult::Init(Some(Box::new(p))))),
                S_OK
            );
            let mut out = null_mut();
            assert_eq!(initialize_result(null_mut(), &mut b, &mut out), S_OK);
            let c = container(&*out, "empty");
            commit(&c, &[("gone", Some(b"x"))]);
            commit(&c, &[("gone", None)]);
            assert_eq!(read_async(null_mut(), &c, null(), 0, &mut b), S_OK);
            let mut count = 99;
            assert_eq!(
                read_result(null_mut(), &mut b, 0, null_mut(), &mut count),
                S_OK
            );
            assert_eq!(count, 0);
            close_provider(null_mut(), out);
            let missing = [c"absent".as_ptr()];
            assert_eq!(
                read_async(null_mut(), &c, missing.as_ptr(), 1, &mut b),
                S_OK
            );
            assert_eq!(xasync::XAsyncGetStatus(&mut b, false), MISSING_BLOB);
            assert_eq!(
                read_result(null_mut(), &mut b, 0, null_mut(), &mut count),
                MISSING_BLOB
            );
        }
    }

    #[test]
    fn default_config_display_and_repeated_changes_follow_the_reference() {
        let root = sandbox();
        let user = std::ptr::dangling::<c_void>();
        unsafe {
            for config in [null(), c"".as_ptr()] {
                assert!(open_provider(user, config, |c| {
                    assert_eq!(c, "default");
                    Ok(root.0.clone())
                })
                .is_ok());
            }
        }
        let p = provider(&root.0);
        let c = container(&p, "test");
        // A NULL display name keeps the current one.
        commit(&c, &[("a", Some(b"1"))]);
        let u = Update::new(c.clone(), None).unwrap();
        u.change("a", Some(b"2")).unwrap();
        u.submit().unwrap();
        assert_eq!(
            text_file(&c.path().join("display")).unwrap(),
            "test display"
        );
        // The last operation on a blob wins; the replaced bytes leave the budget.
        let u = Update::new(c.clone(), None).unwrap();
        u.change("a", Some(&[7u8; 1000])).unwrap();
        u.change("a", Some(b"final")).unwrap();
        u.change("b", Some(b"x")).unwrap();
        u.change("b", None).unwrap();
        u.change("a", Some(&vec![1u8; UPDATE_LIMIT as usize]))
            .unwrap();
        u.change("a", Some(b"last")).unwrap();
        u.submit().unwrap();
        let read = snapshot(&c, None).unwrap();
        assert_eq!(read.0.len(), 1);
        assert_eq!(fs::read(&read.0[0].path).unwrap(), b"last");
    }

    #[test]
    fn missing_container_reads_fail_and_damaged_ones_are_skipped() {
        let root = sandbox();
        let p = provider(&root.0);
        let missing = container(&p, "missing");
        assert_eq!(snapshot(&missing, None).err(), Some(MISSING_BLOB));
        assert_eq!(
            snapshot(&missing, Some(Vec::new())).err(),
            Some(MISSING_BLOB)
        );
        assert!(snapshot_info(&missing).is_err());
        let good = container(&p, "good");
        commit(&good, &[("a", Some(b"1"))]);
        fs::create_dir(p.root.join("c-damaged")).unwrap();
        unsafe extern "win64" fn count(_: *const ContainerInfo, ctx: *mut c_void) -> bool {
            *ctx.cast::<u32>() += 1;
            true
        }
        let mut seen = 0u32;
        assert_eq!(
            report_containers(&p, |_| true, (&mut seen as *mut u32).cast(), Some(count)),
            Ok(())
        );
        assert_eq!(seen, 1);
    }

    #[test]
    fn many_blobs_enumerate_and_read_without_holding_descriptors() {
        let root = sandbox();
        let p = provider(&root.0);
        let c = container(&p, "many");
        let names: Vec<String> = (0..PIN_LIMIT + 8).map(|i| format!("b{i}")).collect();
        let changes: Vec<(&str, Option<&[u8]>)> = names
            .iter()
            .map(|n| (n.as_str(), Some(&b"x"[..])))
            .collect();
        commit(&c, &changes);
        let info = snapshot_info(&c).unwrap();
        assert_eq!(info.len(), names.len());
        assert!(info.iter().all(|e| e.file.is_none()));
        let mut read = snapshot(&c, None).unwrap();
        assert!(read.0.iter().all(|e| e.file.is_none()));
        let mut out = vec![0u8; read.size()];
        unsafe { read.write(out.as_mut_ptr()).unwrap() };
        assert_eq!(unsafe { contents(&out, names.len()) }.len(), names.len());
    }
}
