//! `NATIV64_VK_FAULT=1`: names the draw or dispatch a GPU fault (an NVIDIA Xid 13, a lost
//! device) happened in. Each recorded draw and dispatch sets a `VK_NV_device_diagnostic_checkpoints`
//! marker whose note (frame, pipeline, root block) is kept in a ring; when a fence wait fails or
//! any call (a submit, a present) returns `VK_ERROR_DEVICE_LOST`,
//! `report` prints the markers the queue reached and, with `VK_EXT_device_fault`, the faulting
//! addresses. Off (and free) without the variable or the extensions.
//!
//! An MMU fault (Xid 13) does not always lose the device: the faulting warps die and the queue
//! goes on. `SIGRTMIN+2` (`kill -s RTMIN+2`, sent by whoever watches the kernel log; `SIGUSR2`
//! belongs to the loader's thread sampler) asks for the report then: the queue's checkpoints
//! are only readable on a lost device, so it starts from the last marker set, and adds the
//! pipelines of the last `RECENT` markers, since the faulting one is already behind the
//! queue's position by the time the signal arrives. That report does not use up the one a lost
//! device prints later.

use ash::vk;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Notes kept, by marker modulo this.
const RING: usize = 1 << 16;
/// Markers before the last reached one whose pipelines a report sums up.
const RECENT: u64 = 8192;

pub(super) struct Fault {
    checkpoints: ash::nv::device_diagnostic_checkpoints::Device,
    fault: Option<ash::ext::device_fault::Device>,
    device: vk::Device,
    queue: vk::Queue,
}

static FAULT: OnceLock<Fault> = OnceLock::new();
static NEXT: AtomicU64 = AtomicU64::new(1);
static NOTES: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());

/// True when `NATIV64_VK_FAULT=1`.
pub(super) fn requested() -> bool {
    std::env::var("NATIV64_VK_FAULT").as_deref() == Ok("1")
}

/// The extensions to enable on a device that has them (`have`), and whether `deviceFault` is
/// among them; nothing when not requested.
pub(super) fn extensions(have: &[vk::ExtensionProperties]) -> (Vec<&'static std::ffi::CStr>, bool) {
    if !requested() {
        return (Vec::new(), false);
    }
    let has = |n: &std::ffi::CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
    let mut out = Vec::new();
    if !has(ash::nv::device_diagnostic_checkpoints::NAME) {
        eprintln!("nativ64-gpu: NATIV64_VK_FAULT: no VK_NV_device_diagnostic_checkpoints");
        return (out, false);
    }
    out.push(ash::nv::device_diagnostic_checkpoints::NAME);
    let fault = has(ash::ext::device_fault::NAME);
    if fault {
        out.push(ash::ext::device_fault::NAME);
    }
    (out, fault)
}

/// Loads the entry points once the device exists (`fault`: `VK_EXT_device_fault` enabled).
pub(super) fn install(instance: &ash::Instance, device: &ash::Device, family: u32, fault: bool) {
    // SAFETY: the device was created with one queue of `family`.
    let queue = unsafe { device.get_device_queue(family, 0) };
    let _ = FAULT.set(Fault {
        queue,
        checkpoints: ash::nv::device_diagnostic_checkpoints::Device::new(instance, device),
        fault: fault.then(|| ash::ext::device_fault::Device::new(instance, device)),
        device: device.handle(),
    });
    eprintln!("nativ64-gpu: NATIV64_VK_FAULT: checkpoints on (device fault info: {fault})");
    watch_signal();
}

static SIGNALLED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: i32) {
    SIGNALLED.store(true, Ordering::Relaxed);
}

/// The signal that asks for a report (see the module comment).
fn report_signal() -> i32 {
    libc::SIGRTMIN() + 2
}

/// `report_signal` reports (see the module comment): the handler only sets a flag, a thread
/// polls it.
fn watch_signal() {
    // SAFETY: the handler only stores to an atomic.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_signal as extern "C" fn(i32) as usize;
        sa.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(report_signal(), &sa, std::ptr::null_mut());
    }
    let _ = std::thread::Builder::new()
        .name("nativ64-fault".into())
        .spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(5));
            if SIGNALLED.swap(false, Ordering::Relaxed) {
                eprintln!("nativ64-gpu: fault report asked by signal");
                static ASKED: AtomicBool = AtomicBool::new(false);
                report_once(&ASKED, None);
                return;
            }
        });
}

/// Sets a checkpoint before the next command of `cb`, noted `note()`.
pub(super) fn mark(cb: vk::CommandBuffer, note: impl FnOnce() -> String) {
    let Some(f) = FAULT.get() else { return };
    let m = NEXT.fetch_add(1, Ordering::Relaxed);
    {
        let mut n = NOTES.lock().unwrap();
        if n.is_empty() {
            n.resize(RING, (0, String::new()));
        }
        n[m as usize % RING] = (m, note());
    }
    // SAFETY: `cb` is recording; the marker is an opaque value.
    unsafe { f.checkpoints.cmd_set_checkpoint(cb, m as *const c_void) };
}

fn note_of(m: u64) -> String {
    let n = NOTES.lock().unwrap();
    match n.get(m as usize % RING) {
        Some((k, s)) if *k == m => s.clone(),
        _ => "(note gone)".into(),
    }
}

/// Whether a failed call's result means the device is gone, so that `report` has something to say.
fn is_lost(err: vk::Result) -> bool {
    err == vk::Result::ERROR_DEVICE_LOST
}

/// After any failed call (a submit, a present): `report` when it lost the device.
pub(super) fn on_error(err: vk::Result) {
    if is_lost(err) {
        report(err);
    }
}

/// After a failed fence wait or a lost device: the checkpoints the queue reached and the device
/// fault, once.
pub(super) fn report(err: vk::Result) {
    static DONE: AtomicBool = AtomicBool::new(false);
    report_once(&DONE, Some(err));
}

/// The report, unless `done` says it was printed: with `lost` (the error that lost the device)
/// the checkpoints and the device fault, which the API only gives on a lost device; without,
/// from the last marker set.
fn report_once(done: &AtomicBool, lost: Option<vk::Result>) {
    let Some(f) = FAULT.get() else { return };
    if done.swap(true, Ordering::Relaxed) {
        return;
    }
    eprintln!("nativ64-gpu: fault report after {lost:?}");
    let queue = f.queue;
    // SAFETY: a queue of the device the entry points were loaded for, which is lost (no
    // submission races the read).
    let marks: Vec<(vk::PipelineStageFlags, u64)> = lost.map_or_else(Vec::new, |_| unsafe {
        let n = f.checkpoints.get_queue_checkpoint_data_len(queue);
        let mut out = vec![vk::CheckpointDataNV::default(); n];
        f.checkpoints.get_queue_checkpoint_data(queue, &mut out);
        out.iter()
            .map(|c| (c.stage, c.p_checkpoint_marker as u64))
            .collect()
    });
    for &(stage, m) in &marks {
        eprintln!(
            "nativ64-gpu: fault checkpoint {stage:?}: marker {m}: {}",
            note_of(m)
        );
    }
    // Without checkpoint data (the device is not lost), the last marker set stands in.
    let last = NEXT.load(Ordering::Relaxed).saturating_sub(1);
    let lo = marks.iter().map(|m| m.1).min().unwrap_or(last);
    let hi = marks.iter().map(|m| m.1).max().unwrap_or(last);
    for m in lo.max(hi.saturating_sub(24))..=hi {
        eprintln!("nativ64-gpu: fault in flight: marker {m}: {}", note_of(m));
    }
    let recent: Vec<(u64, String)> = (hi.saturating_sub(RECENT)..=hi)
        .map(|m| (m, note_of(m)))
        .collect();
    for (pipeline, count, first, last) in pipelines_of(&recent) {
        eprintln!(
            "nativ64-gpu: fault recent pipeline {pipeline}: {count} markers, {first}..={last}"
        );
    }
    let Some(df) = f.fault.as_ref().filter(|_| lost.is_some()) else {
        return;
    };
    // SAFETY: the extension is enabled; the arrays are sized by the first call.
    unsafe {
        let get = df.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let r = get(f.device, &mut counts, std::ptr::null_mut());
        eprintln!(
            "nativ64-gpu: device fault counts {r:?}: addresses {}, vendor {}",
            counts.address_info_count, counts.vendor_info_count
        );
        let mut addrs =
            vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendor =
            vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        counts.vendor_binary_size = 0;
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: addrs.as_mut_ptr(),
            p_vendor_infos: vendor.as_mut_ptr(),
            ..Default::default()
        };
        let r = get(f.device, &mut counts, &mut info);
        let desc = info
            .description_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        eprintln!("nativ64-gpu: device fault {r:?}: {desc}");
        for a in addrs.iter().take(counts.address_info_count as usize) {
            eprintln!(
                "nativ64-gpu: device fault address {:?} {:#x} (precision {:#x})",
                a.address_type, a.reported_address, a.address_precision
            );
        }
        for v in vendor.iter().take(counts.vendor_info_count as usize) {
            let d = v
                .description_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default();
            eprintln!(
                "nativ64-gpu: device fault vendor {d}: code {:#x} data {:#x}",
                v.vendor_fault_code, v.vendor_fault_data
            );
        }
    }
}

/// The `pipeline` field of each note (`... pipeline <p> root ...`), with how many of `notes`
/// name it and the first and last of their markers, the latest first.
fn pipelines_of(notes: &[(u64, String)]) -> Vec<(String, usize, u64, u64)> {
    let mut by: std::collections::HashMap<&str, (usize, u64, u64)> = Default::default();
    for (m, n) in notes {
        let Some(p) = n
            .split_once(" pipeline ")
            .and_then(|(_, r)| r.split_once(" root "))
            .map(|(p, _)| p)
        else {
            continue;
        };
        let e = by.entry(p).or_insert((0, *m, *m));
        e.0 += 1;
        e.1 = e.1.min(*m);
        e.2 = e.2.max(*m);
    }
    let mut out: Vec<(String, usize, u64, u64)> = by
        .into_iter()
        .map(|(p, (c, a, b))| (p.to_string(), c, a, b))
        .collect();
    out.sort_by_key(|e| std::cmp::Reverse(e.3));
    out
}

/// The non-zero words of a root block: `u[n]=` user dwords, `t[n]=` table bases, `v=` view table.
pub(super) fn block_note(b: &[u8]) -> String {
    use super::rootblock::{user_offset, ALL_USER_DWORDS, USER_DWORDS};
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let mut out = Vec::new();
    for n in 0..ALL_USER_DWORDS {
        let v = u32_at(user_offset(n));
        if v != 0 {
            out.push(format!("u{n}={v:#x}"));
        }
    }
    for n in 0..USER_DWORDS {
        let v = u64_at(4 * USER_DWORDS + 8 * n);
        if v != 0 {
            out.push(format!("t{n}={v:#x}"));
        }
    }
    out.push(format!("v={:#x}", u64_at(12 * USER_DWORDS)));
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use ash::vk;

    #[test]
    fn only_a_lost_device_is_reported() {
        assert!(super::is_lost(vk::Result::ERROR_DEVICE_LOST));
        for e in [
            vk::Result::TIMEOUT,
            vk::Result::ERROR_OUT_OF_DATE_KHR,
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        ] {
            assert!(!super::is_lost(e));
        }
    }

    #[test]
    fn recent_notes_sum_up_by_pipeline_latest_first() {
        let notes: Vec<(u64, String)> = [
            (1, "frame 3 draw D pipeline #7 [vs=1 ps=2] root 0 block v=0"),
            (
                2,
                "frame 3 dispatch [1, 1] pipeline #9 [cs=3] root 0 block v=0",
            ),
            (3, "(note gone)"),
            (4, "frame 3 draw D pipeline #7 [vs=1 ps=2] root 0 block v=0"),
        ]
        .into_iter()
        .map(|(m, n)| (m, n.to_string()))
        .collect();
        assert_eq!(
            super::pipelines_of(&notes),
            vec![
                ("#7 [vs=1 ps=2]".to_string(), 2, 1, 4),
                ("#9 [cs=3]".to_string(), 1, 2, 2),
            ]
        );
    }

    #[test]
    fn a_lost_device_without_checkpoints_still_returns_its_error() {
        // No device was installed: the report is skipped and the error passes through.
        let r: super::super::Result<()> =
            super::super::vk_try("vkQueueSubmit", Err(vk::Result::ERROR_DEVICE_LOST));
        assert!(matches!(
            r,
            Err(super::super::VkError::Vk(
                "vkQueueSubmit",
                vk::Result::ERROR_DEVICE_LOST
            ))
        ));
    }
}
