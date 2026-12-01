//! One virtual DXGI adapter/output for console display queries.
//!
//! Public GDK Simple120Hz sample: D3D12 device QI -> IDXGIDevice::GetAdapter ->
//! IDXGIAdapter::EnumOutputs -> IDXGIOutput::GetDisplayModeListX. PC DXGI layouts/order
//! follow Microsoft Learn; the console mode's 32-byte layout and slot 21 are facts read
//! in VIctory `victory-gpu/src/dxgi.rs`, not copied code. Unimplemented slots still trap.

use std::ffi::c_void;

use super::device::{DeviceData, E_INVALIDARG};
use super::object::{guid, MORE_DATA, NOT_FOUND};
use crate::xobj::{
    self, Guid, Iface, SlotTable, XObject, E_NOINTERFACE, E_POINTER, HRESULT, IID_IUNKNOWN, S_OK,
};

const OBJECT: Guid = guid(
    0xaec22fb8,
    0x76f3,
    0x4639,
    [0x9b, 0xe0, 0x28, 0xeb, 0x43, 0xa6, 0x7a, 0x2e],
);
const DEVICES: [Guid; 3] = [
    guid(
        0x54ec77fa,
        0x1377,
        0x44e6,
        [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
    ),
    guid(
        0x77db970f,
        0x6276,
        0x48ba,
        [0xba, 0x28, 0x07, 0x01, 0x43, 0xb4, 0x39, 0x2c],
    ),
    guid(
        0x05008617,
        0xfbfd,
        0x4051,
        [0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9],
    ),
];
const ADAPTER: Guid = guid(
    0x2411e7e1,
    0x12ac,
    0x4ccf,
    [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0],
);
const OUTPUT: Guid = guid(
    0xae02eedb,
    0xc735,
    0x4690,
    [0x8d, 0x52, 0x5a, 0x8d, 0xc2, 0x02, 0x13, 0xaa],
);
static ADAPTER_IIDS: [Guid; 2] = [OBJECT, ADAPTER];
static OUTPUT_IIDS: [Guid; 2] = [OBJECT, OUTPUT];

/// A DXGI view owns one D3D12 reference; its IUnknown is the D3D12 object's identity.
struct DeviceLink(usize);
impl Drop for DeviceLink {
    fn drop(&mut self) {
        unsafe {
            XObject::<DeviceData>::release(self.0 as *mut c_void);
        }
    }
}

/// D3D12 slot 0: add the display interfaces without changing the console object layout.
///
/// # Safety
/// `this` is a live D3D12 device; `iid` and `out` are NULL or valid.
pub unsafe extern "win64" fn device_query(
    this: *mut c_void,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() || iid.is_null() {
        return xobj::query_interface::<DeviceData>(this, iid, out);
    }
    if DEVICES.contains(&*iid) || *iid == OBJECT {
        XObject::<DeviceData>::add_ref(this);
        *out = XObject::create(
            &DEVICE_TABLE,
            Iface::DxgiDevice,
            &[],
            DeviceLink(this as usize),
        );
        return S_OK;
    }
    xobj::query_interface::<DeviceData>(this, iid, out)
}

unsafe extern "win64" fn dxgi_query(
    this: *mut c_void,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if iid.is_null() {
        return E_POINTER;
    }
    if DEVICES.contains(&*iid) || *iid == OBJECT {
        XObject::<DeviceLink>::add_ref(this);
        *out = this;
        S_OK
    } else {
        device_query(XObject::<DeviceLink>::data(this).0 as *mut c_void, iid, out)
    }
}

unsafe fn hand_out(out: *mut *mut c_void, make: impl FnOnce() -> *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = make();
    S_OK
}

fn adapter() -> *mut c_void {
    XObject::create(&ADAPTER_TABLE, Iface::DxgiAdapter, &ADAPTER_IIDS, ())
}

unsafe extern "win64" fn get_adapter(_this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    hand_out(out, adapter)
}

unsafe extern "win64" fn adapter_parent(
    _this: *mut c_void,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if iid.is_null() {
        return E_POINTER;
    }
    E_NOINTERFACE // No factory/swapchain API: console presentation goes through PresentX.
}

unsafe extern "win64" fn output_parent(
    _this: *mut c_void,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if iid.is_null() {
        return E_POINTER;
    }
    if *iid != ADAPTER && *iid != OBJECT && *iid != IID_IUNKNOWN {
        return E_NOINTERFACE;
    }
    hand_out(out, adapter)
}

unsafe extern "win64" fn device_parent(
    this: *mut c_void,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    output_parent(this, iid, out)
}

unsafe extern "win64" fn enum_outputs(
    _this: *mut c_void,
    index: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if index != 0 {
        return NOT_FOUND;
    }
    hand_out(out, || {
        XObject::create(&OUTPUT_TABLE, Iface::DxgiOutput, &OUTPUT_IIDS, ())
    })
}

/// PC DXGI_ADAPTER_DESC, with the virtual console's unified memory, not the host GPU's.
#[repr(C)]
struct AdapterDesc {
    name: [u16; 128],
    vendor: u32,
    device: u32,
    subsystem: u32,
    revision: u32,
    video_memory: usize,
    system_memory: usize,
    shared_memory: usize,
    luid: [u32; 2],
}
const _: () = assert!(size_of::<AdapterDesc>() == 0x130);

unsafe extern "win64" fn adapter_desc(_this: *mut c_void, out: *mut AdapterDesc) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let mut name = [0; 128];
    for (dst, c) in name.iter_mut().zip("nativ64 GPU".encode_utf16()) {
        *dst = c;
    }
    let console = nativ64::output::console();
    out.write(AdapterDesc {
        name,
        vendor: 0x1002,
        device: 0,
        subsystem: 0,
        revision: 0,
        video_memory: console.gpu_optimal_memory,
        system_memory: 0,
        shared_memory: console.title_memory - console.gpu_optimal_memory,
        luid: [1, 0],
    });
    S_OK
}

#[repr(C)]
struct OutputDesc {
    name: [u16; 32],
    desktop: [i32; 4],
    attached: i32,
    rotation: u32,
    monitor: usize,
}
const _: () = assert!(size_of::<OutputDesc>() == 96);

unsafe extern "win64" fn output_desc(_this: *mut c_void, out: *mut OutputDesc) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let (w, h) = nativ64::output::size();
    let mut name = [0; 32];
    for (dst, c) in name.iter_mut().zip("\\\\.\\DISPLAY1".encode_utf16()) {
        *dst = c;
    }
    out.write(OutputDesc {
        name,
        desktop: [0, 0, w as i32, h as i32],
        attached: 1,
        rotation: 1,
        monitor: 1,
    });
    S_OK
}

/// Base DXGI_MODE_DESC, and the console DXGIXBOX_MODE_DESC's trailing flags word.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Mode {
    width: u32,
    height: u32,
    refresh: [u32; 2],
    format: u32,
    scanlines: u32,
    scaling: u32,
}
const _: () = assert!(size_of::<Mode>() == 28);
#[repr(C)]
struct ConsoleMode {
    mode: Mode,
    flags: u32,
}
const _: () = assert!(size_of::<ConsoleMode>() == 32);

fn mode(format: u32) -> Mode {
    let (width, height) = nativ64::output::size();
    Mode {
        width,
        height,
        refresh: [60, 1],
        format,
        scanlines: 1,
        scaling: 0,
    }
}

unsafe fn list<T>(
    format: u32,
    count: *mut u32,
    out: *mut T,
    make: impl FnOnce(Mode) -> T,
) -> HRESULT {
    if count.is_null() {
        return E_INVALIDARG;
    }
    // The virtual output is SDR, with the two RGBA/BGRA UNORM scanout formats.
    let supported = matches!(format, 28 | 87);
    if !supported || out.is_null() {
        // A count-only query need not initialize the input count.
        count.write_unaligned(u32::from(supported));
        return S_OK;
    }
    let room = count.read_unaligned();
    count.write_unaligned(1);
    if room == 0 {
        return MORE_DATA;
    }
    out.write_unaligned(make(mode(format)));
    S_OK
}

unsafe extern "win64" fn modes(
    _this: *mut c_void,
    format: u32,
    _flags: u32,
    count: *mut u32,
    out: *mut Mode,
) -> HRESULT {
    list(format, count, out, |m| m)
}
unsafe extern "win64" fn modes_x(
    _this: *mut c_void,
    format: u32,
    _flags: u32,
    count: *mut u32,
    out: *mut ConsoleMode,
) -> HRESULT {
    list(format, count, out, |mode| ConsoleMode { mode, flags: 0 })
}

const fn object_methods<const N: usize>(table: SlotTable<N>) -> SlotTable<N> {
    table
        .with(3, super::object::set_private_data as *const ())
        .with(5, super::object::get_private_data as *const ())
}

static DEVICE_TABLE: SlotTable<17> =
    object_methods(SlotTable::new(Iface::DxgiDevice).with_iunknown::<DeviceLink>())
        .with(0, dxgi_query as *const ())
        .with(6, device_parent as *const ())
        .with(7, get_adapter as *const ());
static ADAPTER_TABLE: SlotTable<10> =
    object_methods(SlotTable::new(Iface::DxgiAdapter).with_iunknown::<()>())
        .with(6, adapter_parent as *const ())
        .with(7, enum_outputs as *const ())
        .with(8, adapter_desc as *const ());
static OUTPUT_TABLE: SlotTable<22> =
    object_methods(SlotTable::new(Iface::DxgiOutput).with_iunknown::<()>())
        .with(6, output_parent as *const ())
        .with(7, output_desc as *const ())
        .with(8, modes as *const ())
        .with(21, modes_x as *const ());

#[cfg(test)]
mod tests {
    use super::*;

    type Query = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT;
    type Get = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT;
    type Enum = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT;
    type List =
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut u32, *mut ConsoleMode) -> HRESULT;

    unsafe fn slot<F: Copy>(p: *mut c_void, n: usize) -> F {
        let table = *(p as *const *const *const ());
        std::mem::transmute_copy(&*table.add(n))
    }

    struct Owned(*mut c_void);
    impl Drop for Owned {
        fn drop(&mut self) {
            unsafe {
                slot::<unsafe extern "win64" fn(*mut c_void) -> u32>(self.0, 2)(self.0);
            }
        }
    }

    fn device() -> Owned {
        let mut out = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                crate::d3d12::device::create_device(
                    std::ptr::null_mut(),
                    &crate::d3d12::device::INTERFACE_VERSION,
                    &crate::d3d12::device::DEVICE_IIDS[0],
                    &mut out,
                )
            },
            S_OK
        );
        Owned(out)
    }

    unsafe fn query(p: *mut c_void, iid: &Guid) -> Owned {
        let mut out = std::ptr::null_mut();
        assert_eq!(slot::<Query>(p, 0)(p, iid, &mut out), S_OK);
        assert!(!out.is_null());
        Owned(out)
    }

    #[test]
    fn public_gdk_device_to_display_route() {
        unsafe {
            let d3d = device();
            for iid in DEVICES {
                let dxgi = query(d3d.0, &iid);
                let identity = query(dxgi.0, &IID_IUNKNOWN);
                assert_eq!(identity.0, d3d.0);
                let same = query(dxgi.0, &DEVICES[0]);
                assert_eq!(same.0, dxgi.0);
                let mut p = std::ptr::null_mut();
                assert_eq!(slot::<Get>(dxgi.0, 7)(dxgi.0, &mut p), S_OK);
                let adapter = Owned(p);
                let mut a = std::mem::MaybeUninit::<AdapterDesc>::uninit();
                let describe: unsafe extern "win64" fn(*mut c_void, *mut AdapterDesc) -> HRESULT =
                    slot(adapter.0, 8);
                assert_eq!(describe(adapter.0, a.as_mut_ptr()), S_OK);
                let a = a.assume_init();
                assert_eq!(
                    (a.vendor, a.video_memory, a.system_memory, a.shared_memory),
                    (0x1002, 0, 0, 7776 << 20)
                );
                assert_eq!(describe(adapter.0, std::ptr::null_mut()), E_INVALIDARG);
                assert_eq!(slot::<Enum>(adapter.0, 7)(adapter.0, 0, &mut p), S_OK);
                let output = Owned(p);
                let mut desc = std::mem::MaybeUninit::<OutputDesc>::uninit();
                let describe: unsafe extern "win64" fn(*mut c_void, *mut OutputDesc) -> HRESULT =
                    slot(output.0, 7);
                assert_eq!(describe(output.0, desc.as_mut_ptr()), S_OK);
                let desc = desc.assume_init();
                let (w, h) = nativ64::output::size();
                assert_eq!(desc.desktop, [0, 0, w as i32, h as i32]);
                assert_eq!(desc.attached, 1);
                assert_eq!(describe(output.0, std::ptr::null_mut()), E_INVALIDARG);
                let list: List = slot(output.0, 21);
                let mut count = 0;
                assert_eq!(
                    list(output.0, 28, 0, &mut count, std::ptr::null_mut()),
                    S_OK
                );
                assert_eq!(count, 1);
                let mut mode = ConsoleMode {
                    mode: Mode::default(),
                    flags: u32::MAX,
                };
                assert_eq!(list(output.0, 28, 0, &mut count, &mut mode), S_OK);
                assert_eq!(
                    (
                        mode.mode.width,
                        mode.mode.height,
                        mode.mode.refresh,
                        mode.flags
                    ),
                    (w, h, [60, 1], 0)
                );
                assert_eq!(mode.mode.format, 28);
                p = adapter.0;
                assert_eq!(slot::<Enum>(adapter.0, 7)(adapter.0, 1, &mut p), NOT_FOUND);
                assert!(p.is_null());
            }
        }
    }

    #[test]
    fn query_errors_and_null_outputs() {
        unsafe {
            let d3d = device();
            let dxgi = query(d3d.0, &DEVICES[2]);
            let unknown = Guid::new(1, 2, 3, [4; 8]);
            for p in [d3d.0, dxgi.0] {
                let mut out = p;
                let qi: Query = slot(p, 0);
                assert_eq!(qi(p, &unknown, &mut out), E_NOINTERFACE);
                assert!(out.is_null());
                out = p;
                assert_eq!(qi(p, std::ptr::null(), &mut out), E_POINTER);
                assert!(out.is_null());
                assert_eq!(qi(p, &DEVICES[0], std::ptr::null_mut()), E_POINTER);
            }
            assert_eq!(get_adapter(dxgi.0, std::ptr::null_mut()), E_POINTER);
            assert_eq!(
                enum_outputs(std::ptr::null_mut(), 0, std::ptr::null_mut()),
                E_POINTER
            );
            let mut p = dxgi.0;
            assert_eq!(output_parent(dxgi.0, &unknown, &mut p), E_NOINTERFACE);
            assert!(p.is_null());
            assert_eq!(output_parent(dxgi.0, std::ptr::null(), &mut p), E_POINTER);
            assert_eq!(output_parent(dxgi.0, &ADAPTER, &mut p), S_OK);
            let _parent = Owned(p);
        }
    }

    #[test]
    fn mode_list_buffer_protocol_and_sdr_formats() {
        unsafe {
            let n = std::ptr::null_mut();
            let sentinel = Mode {
                width: 99,
                ..Mode::default()
            };
            let mut out = [
                ConsoleMode {
                    mode: sentinel,
                    flags: 99,
                },
                ConsoleMode {
                    mode: sentinel,
                    flags: 99,
                },
            ];
            let mut count = 0;
            assert_eq!(modes_x(n, 28, 0, n.cast(), out.as_mut_ptr()), E_INVALIDARG);
            assert_eq!(modes_x(n, 28, 0, &mut count, out.as_mut_ptr()), MORE_DATA);
            assert_eq!(count, 1);
            assert_eq!(out[0].mode, sentinel);
            count = 2;
            assert_eq!(modes_x(n, 28, 0, &mut count, out.as_mut_ptr()), S_OK);
            assert_eq!(count, 1);
            assert_eq!(out[1].mode, sentinel);
            assert_eq!(out[1].flags, 99);
            let mut legacy = Mode::default();
            assert_eq!(modes(n, 87, 0, &mut count, &mut legacy), S_OK);
            assert_eq!(legacy.format, 87);
            assert_eq!(legacy.refresh, [60, 1]);
            for unsupported in [0, 10, 24, 29, u32::MAX] {
                count = 2;
                assert_eq!(
                    modes_x(n, unsupported, 0, &mut count, out.as_mut_ptr()),
                    S_OK
                );
                assert_eq!(count, 0);
            }
        }
    }

    #[test]
    fn configured_output_reaches_the_com_mode_list() {
        const CHILD: &str = "NATIV64_TEST_DISPLAY";
        if let Ok(value) = std::env::var(CHILD) {
            let (w, h) = value.split_once('x').unwrap();
            assert_eq!(
                nativ64::output::size(),
                (w.parse().unwrap(), h.parse().unwrap())
            );
            public_gdk_device_to_display_route();
            return;
        }
        for value in ["1920x1080", "1280x720", "2560x1440", "3840x2160"] {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "d3d12::display::tests::configured_output_reaches_the_com_mode_list",
                ])
                .env(CHILD, value)
                .env("NATIV64_OUTPUT", value)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr),
            );
        }
    }
}
