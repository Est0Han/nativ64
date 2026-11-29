//! Linux evdev input, using only libc and the kernel input ABI.

use super::{
    PadState, A, B, DOWN, LEFT, LEFT_SHOULDER, MENU, RIGHT, RIGHT_SHOULDER, UP, VIEW, X, Y,
};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::sync::{Mutex, Once};

const EV_KEY: u16 = 1;
const EV_ABS: u16 = 3;
const ABS_X: u16 = 0;
const ABS_Y: u16 = 1;
const ABS_Z: u16 = 2;
const ABS_RX: u16 = 3;
const ABS_RY: u16 = 4;
const ABS_RZ: u16 = 5;
const ABS_GAS: u16 = 9;
const ABS_BRAKE: u16 = 10;
const ABS_HAT0X: u16 = 16;
const ABS_HAT0Y: u16 = 17;
const BTN_SOUTH: u16 = 0x130;
const KEY_BYTES: usize = 96; // KEY_CNT = 0x300.
const ABS_COUNT: usize = 64;

static START: Once = Once::new();
static PAD: Mutex<PadState> = Mutex::new(PadState {
    buttons: 0,
    left_trigger: 0.0,
    right_trigger: 0.0,
    left_x: 0.0,
    left_y: 0.0,
    right_x: 0.0,
    right_y: 0.0,
});

pub(super) fn start() {
    START.call_once(|| {
        // Tests never depend on the host's devices or permissions.
        if cfg!(test)
            || std::env::var_os("RUST_TEST_THREADS").is_some()
            || std::env::var_os("NATIV64_GAMEPAD").is_some_and(|v| v == "0")
        {
            return;
        }
        if let Err(error) = std::thread::Builder::new()
            .name("nativ64-evdev".into())
            .stack_size(64 * 1024)
            .spawn(run)
        {
            eprintln!("nativ64: cannot start evdev reader: {error}");
        }
    });
}

pub(super) fn snapshot() -> PadState {
    *PAD.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug, Default)]
struct Range {
    min: i32,
    max: i32,
}
type Ranges = [Option<Range>; ABS_COUNT];

/// Axis roles selected once from the device's advertised ranges.
struct Axes {
    right_x: u16,
    right_y: u16,
    left_trigger: u16,
    right_trigger: u16,
}

impl Axes {
    fn discover(ranges: &Ranges) -> Self {
        let present = |code: u16| ranges[code as usize].is_some();
        let z_stick = !present(ABS_RX) && !present(ABS_RY) && present(ABS_Z) && present(ABS_RZ);
        Self {
            right_x: if z_stick { ABS_Z } else { ABS_RX },
            right_y: if z_stick { ABS_RZ } else { ABS_RY },
            left_trigger: if z_stick || !present(ABS_Z) {
                ABS_BRAKE
            } else {
                ABS_Z
            },
            right_trigger: if z_stick || !present(ABS_RZ) {
                ABS_GAS
            } else {
                ABS_RZ
            },
        }
    }
}

impl Range {
    fn unit(self, value: i32) -> f32 {
        if self.max <= self.min {
            return 0.0;
        }
        ((f64::from(value) - f64::from(self.min)) / (f64::from(self.max) - f64::from(self.min)))
            .clamp(0.0, 1.0) as f32
    }

    fn stick(self, value: i32) -> f32 {
        if self.max <= self.min {
            return 0.0;
        }
        // Integer midpoint preserves exact zero on signed and unsigned input axes.
        let middle =
            (i64::from(self.min) + (i64::from(self.max) - i64::from(self.min) + 1) / 2) as i32;
        let span = if value < middle {
            i64::from(middle) - i64::from(self.min)
        } else {
            i64::from(self.max) - i64::from(middle)
        };
        if span == 0 {
            return self.unit(value) * 2.0 - 1.0;
        }
        ((i64::from(value) - i64::from(middle)) as f64 / span as f64).clamp(-1.0, 1.0) as f32
    }
}

#[derive(Clone, Copy, Default)]
struct Mapped {
    pad: PadState,
    keys: u32,
    hat_x: u32,
    hat_y: u32,
}

fn button(code: u16) -> u32 {
    match code {
        BTN_SOUTH => A,
        0x131 => B,              // BTN_EAST
        0x134 => X,              // BTN_WEST
        0x133 => Y,              // BTN_NORTH
        0x136 => LEFT_SHOULDER,  // BTN_TL
        0x137 => RIGHT_SHOULDER, // BTN_TR
        0x13a => VIEW,           // BTN_SELECT
        0x13b => MENU,           // BTN_START
        0x13d => 0x1000,         // BTN_THUMBL
        0x13e => 0x2000,         // BTN_THUMBR
        0x220 => UP,
        0x221 => DOWN,
        0x222 => LEFT,
        0x223 => RIGHT,
        _ => 0,
    }
}

/// Pure event mapping: no I/O, allocation, clock, global state or deadzone.
fn map_event(
    mut state: Mapped,
    kind: u16,
    code: u16,
    value: i32,
    ranges: &Ranges,
    axes: &Axes,
) -> Mapped {
    if kind == EV_KEY {
        let mask = button(code);
        if value == 0 {
            state.keys &= !mask;
        } else {
            state.keys |= mask;
        }
    } else if kind == EV_ABS {
        match code {
            ABS_HAT0X => {
                state.hat_x = if value < 0 {
                    LEFT
                } else if value > 0 {
                    RIGHT
                } else {
                    0
                }
            }
            ABS_HAT0Y => {
                state.hat_y = if value < 0 {
                    UP
                } else if value > 0 {
                    DOWN
                } else {
                    0
                }
            }
            _ => {
                if let Some(range) = ranges.get(code as usize).copied().flatten() {
                    match code {
                        ABS_X => state.pad.left_x = range.stick(value),
                        ABS_Y => state.pad.left_y = -range.stick(value),
                        c if c == axes.right_x => state.pad.right_x = range.stick(value),
                        c if c == axes.right_y => state.pad.right_y = -range.stick(value),
                        c if c == axes.left_trigger => state.pad.left_trigger = range.unit(value),
                        c if c == axes.right_trigger => state.pad.right_trigger = range.unit(value),
                        _ => {}
                    }
                }
            }
        }
    }
    state.pad.buttons = state.keys | state.hat_x | state.hat_y;
    state
}

// Linux x86-64 _IOC(_IOC_READ, 'E', nr, size), from linux/input.h.
fn request(nr: u16, size: usize) -> libc::c_ulong {
    (2 << 30)
        | ((size as libc::c_ulong) << 16)
        | ((b'E' as libc::c_ulong) << 8)
        | nr as libc::c_ulong
}

fn bits(fd: RawFd, nr: u16, out: &mut [u8]) -> bool {
    // SAFETY: the ioctl request encodes precisely the writable buffer's length.
    unsafe { libc::ioctl(fd, request(nr, out.len()), out.as_mut_ptr()) >= 0 }
}

fn has(bits: &[u8], code: u16) -> bool {
    bits.get(code as usize / 8)
        .is_some_and(|byte| byte & (1 << (code % 8)) != 0)
}

fn abs_info(fd: RawFd, code: u16) -> Option<libc::input_absinfo> {
    // SAFETY: input_absinfo consists entirely of integers; all-zero is valid.
    let mut info: libc::input_absinfo = unsafe { std::mem::zeroed() };
    // SAFETY: EVIOCGABS writes one input_absinfo to the valid out pointer.
    (unsafe {
        libc::ioctl(
            fd,
            request(0x40 + code, size_of::<libc::input_absinfo>()),
            &mut info,
        )
    } >= 0)
        .then_some(info)
}

struct Device {
    file: File,
    ranges: Ranges,
    axes: Axes,
    state: Mapped,
    dropped: bool,
}

impl Device {
    /// Also used after SYN_DROPPED: recover held buttons and current absolute values.
    fn refresh(&mut self) -> bool {
        let fd = self.file.as_raw_fd();
        let mut keys = [0; KEY_BYTES];
        if !bits(fd, 0x18, &mut keys) {
            // EVIOCGKEY
            return false;
        }
        self.state = Mapped::default();
        for code in 0..(KEY_BYTES * 8) as u16 {
            if has(&keys, code) {
                self.state = map_event(self.state, EV_KEY, code, 1, &self.ranges, &self.axes);
            }
        }
        for code in 0..ABS_COUNT as u16 {
            if self.ranges[code as usize].is_some() {
                let Some(info) = abs_info(fd, code) else {
                    return false;
                };
                self.state = map_event(
                    self.state,
                    EV_ABS,
                    code,
                    info.value,
                    &self.ranges,
                    &self.axes,
                );
            }
        }
        true
    }
}

fn discover() -> Option<Device> {
    let entries = std::fs::read_dir("/dev/input").ok()?;
    let mut entries: Vec<_> = entries
        .flatten()
        .filter_map(|entry| Some((event_number(&entry.file_name())?, entry)))
        .collect();
    entries.sort_by_key(|(number, _)| *number);
    for (_, entry) in entries {
        let Ok(file) = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(entry.path())
        else {
            continue;
        };
        let fd = file.as_raw_fd();
        let (mut keys, mut axes) = ([0; KEY_BYTES], [0; ABS_COUNT / 8]);
        if !bits(fd, 0x20 + EV_KEY, &mut keys)
            || !has(&keys, BTN_SOUTH)
            || !bits(fd, 0x20 + EV_ABS, &mut axes)
            || !has(&axes, ABS_X)
        {
            continue;
        }
        let mut ranges = [None; ABS_COUNT];
        for code in 0..ABS_COUNT as u16 {
            if has(&axes, code) {
                if let Some(info) = abs_info(fd, code) {
                    ranges[code as usize] = Some(Range {
                        min: info.minimum,
                        max: info.maximum,
                    });
                }
            }
        }
        let mut device = Device {
            file,
            axes: Axes::discover(&ranges),
            ranges,
            state: Mapped::default(),
            dropped: false,
        };
        if device.refresh() {
            return Some(device);
        }
    }
    None
}

fn publish(state: PadState) {
    *PAD.lock().unwrap_or_else(|e| e.into_inner()) = state;
}

fn event_number(name: &std::ffi::OsStr) -> Option<u32> {
    let suffix = name.to_str()?.strip_prefix("event")?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    suffix.parse().ok()
}

fn watch_input() -> io::Result<File> {
    // SAFETY: inotify_init1 has no pointer arguments.
    let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd is newly owned and valid.
    let file = unsafe { File::from_raw_fd(fd) };
    // SAFETY: the path is NUL-terminated and fd is a valid inotify descriptor.
    if unsafe {
        libc::inotify_add_watch(
            fd,
            c"/dev/input".as_ptr(),
            libc::IN_CREATE | libc::IN_ATTRIB,
        )
    } < 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(file)
}

fn run() {
    // Install the watch before the startup scan so hotplug cannot be missed.
    let watch = match watch_input() {
        Ok(watch) => watch,
        Err(error) => {
            eprintln!("nativ64: cannot watch /dev/input: {error}");
            return;
        }
    };
    let mut device = discover();
    if let Some(device) = &device {
        publish(device.state.pad);
    }
    loop {
        let mut fds = [
            libc::pollfd {
                fd: watch.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: device.as_ref().map_or(-1, |d| d.file.as_raw_fd()),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: fds contains two valid pollfd entries; -1 disables the absent pad.
        if unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, -1) } < 0 {
            if io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return;
        }
        if fds[0].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
            return;
        }
        if fds[1].revents != 0 {
            let disconnected = fds[1].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)
                != 0
                || device.as_mut().is_some_and(|d| !read_device(d));
            if disconnected {
                device = None;
                publish(PadState::default());
            }
        }
        if fds[0].revents & libc::POLLIN != 0 {
            let mut notifications = [0u8; 4096];
            loop {
                // SAFETY: the buffer is writable for its full length; watch is nonblocking.
                let count = unsafe {
                    libc::read(
                        watch.as_raw_fd(),
                        notifications.as_mut_ptr().cast(),
                        notifications.len(),
                    )
                };
                if count < 0 && io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                if count <= 0 {
                    break;
                }
            }
            if device.is_none() {
                device = discover();
                if let Some(device) = &device {
                    publish(device.state.pad);
                }
            }
        }
    }
}

/// Consume one nonblocking batch after poll signals input; false means disconnected.
fn read_device(device: &mut Device) -> bool {
    let fd = device.file.as_raw_fd();
    // SAFETY: input_event contains only integer fields (including its timeval).
    let mut events: [libc::input_event; 32] = unsafe { std::mem::zeroed() };
    // SAFETY: the stack array is writable for exactly this many bytes; fd is nonblocking.
    let count = unsafe { libc::read(fd, events.as_mut_ptr().cast(), size_of_val(&events)) };
    if count < 0 {
        match io::Error::last_os_error().raw_os_error() {
            Some(libc::EINTR | libc::EAGAIN) => return true,
            // ENODEV (unplug), or any other fatal read error: close the device.
            _ => return false,
        }
    }
    if count == 0 || !(count as usize).is_multiple_of(size_of::<libc::input_event>()) {
        return false;
    }
    for event in &events[..count as usize / size_of::<libc::input_event>()] {
        if event.type_ == 0 && event.code == 3 {
            // SYN_DROPPED
            device.dropped = true;
        } else if device.dropped {
            if event.type_ == 0 && event.code == 0 {
                // SYN_REPORT
                if !device.refresh() {
                    return false;
                }
                device.dropped = false;
            }
        } else {
            device.state = map_event(
                device.state,
                event.type_,
                event.code,
                event.value,
                &device.ranges,
                &device.axes,
            );
        }
    }
    if !device.dropped {
        publish(device.state.pad);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buttons_press_repeat_release_and_ignore_unmapped_events() {
        let ranges = [None; ABS_COUNT];
        let mut state = Mapped::default();
        let buttons = [
            (BTN_SOUTH, A),
            (0x131, B),
            (0x134, X),
            (0x133, Y),
            (0x136, LEFT_SHOULDER),
            (0x137, RIGHT_SHOULDER),
            (0x13a, VIEW),
            (0x13b, MENU),
            (0x13d, 0x1000),
            (0x13e, 0x2000),
            (0x220, UP),
            (0x221, DOWN),
            (0x222, LEFT),
            (0x223, RIGHT),
        ];
        let mut held = 0;
        for (code, mask) in buttons {
            state = map_event(state, EV_KEY, code, 1, &ranges, &Axes::discover(&ranges));
            held |= mask;
            assert_eq!(state.pad.buttons, held);
            state = map_event(state, EV_KEY, code, 2, &ranges, &Axes::discover(&ranges));
            assert_eq!(state.pad.buttons, held, "repeat remains held");
        }
        state = map_event(state, EV_KEY, 0xffff, 1, &ranges, &Axes::discover(&ranges));
        state = map_event(state, 2, BTN_SOUTH, 0, &ranges, &Axes::discover(&ranges));
        assert_eq!(state.pad.buttons, held);
        for (code, mask) in buttons {
            state = map_event(state, EV_KEY, code, 0, &ranges, &Axes::discover(&ranges));
            held &= !mask;
            assert_eq!(state.pad.buttons, held);
        }
    }

    #[test]
    fn hat_directions_and_key_dpad_are_independent() {
        let ranges = [None; ABS_COUNT];
        let mut state = Mapped::default();
        for (x, y, expected) in [(-1, -1, LEFT | UP), (1, 1, RIGHT | DOWN), (0, 0, 0)] {
            state = map_event(
                state,
                EV_ABS,
                ABS_HAT0X,
                x,
                &ranges,
                &Axes::discover(&ranges),
            );
            state = map_event(
                state,
                EV_ABS,
                ABS_HAT0Y,
                y,
                &ranges,
                &Axes::discover(&ranges),
            );
            assert_eq!(state.pad.buttons, expected);
        }
        state = map_event(state, EV_KEY, 0x220, 1, &ranges, &Axes::discover(&ranges));
        state = map_event(
            state,
            EV_ABS,
            ABS_HAT0Y,
            -1,
            &ranges,
            &Axes::discover(&ranges),
        );
        state = map_event(
            state,
            EV_ABS,
            ABS_HAT0Y,
            0,
            &ranges,
            &Axes::discover(&ranges),
        );
        assert_eq!(state.pad.buttons, UP, "centering hat preserves key dpad");
        state = map_event(
            state,
            EV_ABS,
            ABS_HAT0Y,
            -1,
            &ranges,
            &Axes::discover(&ranges),
        );
        state = map_event(state, EV_KEY, 0x220, 0, &ranges, &Axes::discover(&ranges));
        assert_eq!(state.pad.buttons, UP, "releasing key preserves hat");
    }

    #[test]
    fn triggers_normalize_clamp_and_prefer_z_over_fallbacks() {
        let mut ranges = [None; ABS_COUNT];
        for code in [ABS_RX, ABS_RY, ABS_Z, ABS_RZ, ABS_BRAKE, ABS_GAS] {
            ranges[code as usize] = Some(Range {
                min: -100,
                max: 300,
            });
        }
        let mut state = Mapped::default();
        for (value, expected) in [
            (-200, 0.0),
            (-100, 0.0),
            (-99, 0.0025),
            (0, 0.25),
            (100, 0.5),
            (300, 1.0),
            (400, 1.0),
        ] {
            state = map_event(
                state,
                EV_ABS,
                ABS_Z,
                value,
                &ranges,
                &Axes::discover(&ranges),
            );
            state = map_event(
                state,
                EV_ABS,
                ABS_RZ,
                value,
                &ranges,
                &Axes::discover(&ranges),
            );
            assert_eq!(state.pad.left_trigger, expected);
            assert_eq!(state.pad.right_trigger, expected);
        }
        state = map_event(
            state,
            EV_ABS,
            ABS_BRAKE,
            -100,
            &ranges,
            &Axes::discover(&ranges),
        );
        state = map_event(
            state,
            EV_ABS,
            ABS_GAS,
            -100,
            &ranges,
            &Axes::discover(&ranges),
        );
        assert_eq!(
            (state.pad.left_trigger, state.pad.right_trigger),
            (1.0, 1.0)
        );
        ranges[ABS_Z as usize] = None;
        ranges[ABS_RZ as usize] = None;
        state = map_event(
            state,
            EV_ABS,
            ABS_BRAKE,
            100,
            &ranges,
            &Axes::discover(&ranges),
        );
        state = map_event(state, EV_ABS, ABS_GAS, 0, &ranges, &Axes::discover(&ranges));
        assert_eq!(
            (state.pad.left_trigger, state.pad.right_trigger),
            (0.5, 0.25)
        );
    }

    #[test]
    fn generic_hid_z_stick_keeps_triggers_independent() {
        let mut ranges = [None; ABS_COUNT];
        for code in [ABS_X, ABS_Y, ABS_Z, ABS_RZ, ABS_BRAKE, ABS_GAS] {
            ranges[code as usize] = Some(Range { min: 0, max: 255 });
        }
        let axes = Axes::discover(&ranges);
        let mut state = Mapped::default();
        for code in [ABS_Z, ABS_RZ] {
            state = map_event(state, EV_ABS, code, 128, &ranges, &axes);
        }
        assert_eq!(
            state.pad,
            PadState::default(),
            "centered sticks do not press triggers"
        );
        state = map_event(state, EV_ABS, ABS_Z, 255, &ranges, &axes);
        state = map_event(state, EV_ABS, ABS_RZ, 0, &ranges, &axes);
        assert_eq!((state.pad.right_x, state.pad.right_y), (1.0, 1.0));
        assert_eq!(
            (state.pad.left_trigger, state.pad.right_trigger),
            (0.0, 0.0)
        );
        state = map_event(state, EV_ABS, ABS_BRAKE, 255, &ranges, &axes);
        state = map_event(state, EV_ABS, ABS_GAS, 128, &ranges, &axes);
        assert_eq!(
            (state.pad.left_trigger, state.pad.right_trigger),
            (1.0, 128.0 / 255.0)
        );
        assert_eq!((state.pad.right_x, state.pad.right_y), (1.0, 1.0));
    }

    #[test]
    fn event_nodes_sort_numerically() {
        let mut nodes = ["event10", "event2", "event0"].map(|s| event_number(s.as_ref()).unwrap());
        nodes.sort_unstable();
        assert_eq!(nodes, [0, 2, 10]);
        for name in ["event", "event-1", "eventpad", "mouse0"] {
            assert_eq!(event_number(name.as_ref()), None);
        }
    }

    #[test]
    fn sticks_normalize_without_deadzone_and_invert_y() {
        let mut ranges = [None; ABS_COUNT];
        for code in [ABS_X, ABS_Y, ABS_RX, ABS_RY] {
            ranges[code as usize] = Some(Range {
                min: -32768,
                max: 32767,
            });
        }
        let mut state = Mapped::default();
        for (value, expected) in [
            (-40000, -1.0),
            (-32768, -1.0),
            (0, 0.0),
            (32767, 1.0),
            (40000, 1.0),
        ] {
            for code in [ABS_X, ABS_Y, ABS_RX, ABS_RY] {
                state = map_event(
                    state,
                    EV_ABS,
                    code,
                    value,
                    &ranges,
                    &Axes::discover(&ranges),
                );
            }
            assert_eq!(state.pad.left_x, expected);
            assert_eq!(state.pad.right_x, expected);
            assert_eq!(state.pad.left_y, -expected);
            assert_eq!(state.pad.right_y, -expected);
        }
        state = map_event(state, EV_ABS, ABS_X, 1, &ranges, &Axes::discover(&ranges));
        assert!(state.pad.left_x > 0.0 && state.pad.left_x < 0.001);
        state = map_event(state, EV_ABS, ABS_Y, -1, &ranges, &Axes::discover(&ranges));
        assert!(state.pad.left_y > 0.0 && state.pad.left_y < 0.001);
        let unsigned = Range { min: 0, max: 255 };
        assert_eq!(unsigned.stick(0), -1.0);
        assert_eq!(unsigned.stick(128), 0.0);
        assert_eq!(unsigned.stick(255), 1.0);
    }

    #[test]
    fn invalid_missing_and_extreme_ranges_are_safe() {
        for range in [Range { min: 4, max: 4 }, Range { min: 4, max: -4 }] {
            assert_eq!(range.unit(10), 0.0);
            assert_eq!(range.stick(10), 0.0);
        }
        let range = Range {
            min: i32::MIN,
            max: i32::MAX,
        };
        assert_eq!(range.unit(i32::MIN), 0.0);
        assert_eq!(range.unit(i32::MAX), 1.0);
        assert_eq!(range.stick(i32::MIN), -1.0);
        assert_eq!(range.stick(0), 0.0);
        assert_eq!(range.stick(i32::MAX), 1.0);
        let narrow = Range { min: 0, max: 1 };
        assert_eq!(narrow.stick(0), -1.0);
        assert_eq!(narrow.stick(1), 1.0);
        let ranges = [None; ABS_COUNT];
        let state = map_event(
            Mapped::default(),
            EV_ABS,
            ABS_X,
            100,
            &ranges,
            &Axes::discover(&ranges),
        );
        assert_eq!(state.pad, PadState::default());
        let state = map_event(
            state,
            EV_ABS,
            u16::MAX,
            100,
            &ranges,
            &Axes::discover(&ranges),
        );
        assert_eq!(state.pad, PadState::default());
    }
}
