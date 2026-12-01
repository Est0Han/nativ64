//! The virtual console and its display, independent of the host monitor and GPU.

use std::sync::OnceLock;

/// A console model the title can be told it runs on. Every report of the model or of its
/// memory reads [`console`], so they cannot disagree.
#[derive(Debug, PartialEq, Eq)]
pub struct Console {
    /// Public GDK `XSystemDeviceType`.
    pub device_type: u32,
    /// The OEM registry value the statically linked GDK device-type thunk maps to
    /// `device_type`.
    pub console_mode: u32,
    /// Title-memory allowance in bytes, GPU-optimal and standard pools together.
    pub title_memory: usize,
    /// The GPU-optimal part of `title_memory`; the rest is the standard pool.
    pub gpu_optimal_memory: usize,
}

/// Series S (`XboxScarlettLockhart`): 7776 MiB in one standard pool.
/// Facts: VIctory `modules/xsystem.rs` and `victory-gpu/src/console.rs`, XCL `hle/kernelx.rs`,
/// X2W `console_mode.h`.
pub const SERIES_S: Console = Console {
    device_type: 6,
    console_mode: 0x60,
    title_memory: 7776 << 20,
    gpu_optimal_memory: 0,
};

/// Series X (`XboxScarlettAnaconda`): 13.5 GiB, of which 10 GiB GPU-optimal. Same sources;
/// XCL also gives 13824 MiB.
pub const SERIES_X: Console = Console {
    device_type: 7,
    console_mode: 0x64,
    title_memory: 13824 << 20,
    gpu_optimal_memory: 10240 << 20,
};

fn parse_console(value: &str) -> Option<&'static Console> {
    match value {
        "s" => Some(&SERIES_S),
        "x" => Some(&SERIES_X),
        _ => None,
    }
}

/// The profile, read once from `NATIV64_CONSOLE=x|s`; absent or invalid means Series S.
pub fn console() -> &'static Console {
    static CONSOLE: OnceLock<&'static Console> = OnceLock::new();
    CONSOLE.get_or_init(|| match std::env::var_os("NATIV64_CONSOLE") {
        None => &SERIES_S,
        Some(v) => v.to_str().and_then(parse_console).unwrap_or_else(|| {
            eprintln!("nativ64: invalid NATIV64_CONSOLE (x or s); using s");
            &SERIES_S
        }),
    })
}

const DEFAULT: (u32, u32) = (1920, 1080);

fn parse(value: &str) -> Option<(u32, u32)> {
    let (w, h) = value.split_once('x')?;
    let dimension = |s: &str| {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let n = s.parse::<u32>().ok()?;
        // D3D12's maximum 2D texture dimension; also fits Win32 RECT/WM_SIZE.
        (1..=16384).contains(&n).then_some(n)
    };
    Some((dimension(w)?, dimension(h)?))
}

/// Output pixels, read once from `NATIV64_OUTPUT=WxH`; absent or invalid means 1920x1080.
/// Changing the display size never changes the console profile.
pub fn size() -> (u32, u32) {
    static SIZE: OnceLock<(u32, u32)> = OnceLock::new();
    *SIZE.get_or_init(|| match std::env::var("NATIV64_OUTPUT") {
        Ok(v) => parse(&v).unwrap_or_else(|| {
            eprintln!("nativ64: invalid NATIV64_OUTPUT; using 1920x1080");
            DEFAULT
        }),
        Err(std::env::VarError::NotPresent) => DEFAULT,
        Err(_) => {
            eprintln!("nativ64: invalid NATIV64_OUTPUT; using 1920x1080");
            DEFAULT
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_dimensions() {
        for (text, expect) in [
            ("1920x1080", (1920, 1080)),
            ("1280x720", (1280, 720)),
            ("2560x1440", (2560, 1440)),
            ("3840x2160", (3840, 2160)),
            ("1x16384", (1, 16384)),
        ] {
            assert_eq!(parse(text), Some(expect));
        }
        for bad in [
            "",
            "1920",
            "1920X1080",
            "1920x",
            "x1080",
            "0x1080",
            "1920x0",
            "-1x1080",
            "+1x1080",
            " 1920x1080",
            "1920x1080 ",
            "1920x1080x1",
            "16385x1",
            "1x16385",
            "4294967296x1",
            "１２x１０",
        ] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn console_profiles() {
        assert_eq!(parse_console("s"), Some(&SERIES_S));
        assert_eq!(parse_console("x"), Some(&SERIES_X));
        for bad in ["", "S", "X", "xsx", "s ", "6", "7"] {
            assert_eq!(parse_console(bad), None, "{bad}");
        }
        let s = &SERIES_S;
        assert_eq!((s.device_type, s.console_mode), (6, 0x60));
        assert_eq!((s.title_memory, s.gpu_optimal_memory), (7776 << 20, 0));
        let x = &SERIES_X;
        assert_eq!((x.device_type, x.console_mode), (7, 0x64));
        assert_eq!(
            (x.title_memory, x.gpu_optimal_memory),
            (13824 << 20, 10 << 30)
        );
    }

    #[test]
    fn console_is_read_once() {
        const CHILD: &str = "NATIV64_TEST_CONSOLE";
        if let Ok(expect) = std::env::var(CHILD) {
            let expect = parse_console(&expect).unwrap();
            assert_eq!(console(), expect);
            std::env::set_var("NATIV64_CONSOLE", "x");
            assert_eq!(console(), expect);
            return;
        }
        for (value, expect) in [
            (None, "s"),
            (Some("s"), "s"),
            (Some("x"), "x"),
            (Some("X"), "s"),
            (Some(""), "s"),
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "output::tests::console_is_read_once"]);
            child.env(CHILD, expect);
            child.env_remove("NATIV64_CONSOLE");
            if let Some(v) = value {
                child.env("NATIV64_CONSOLE", v);
            }
            let result = child.output().unwrap();
            assert!(result.status.success(), "{value:?}");
        }
    }

    #[test]
    fn environment_is_read_once() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        const CHILD: &str = "NATIV64_TEST_OUTPUT";
        if let Ok(expect) = std::env::var(CHILD) {
            let expect = parse(&expect).unwrap();
            assert_eq!(size(), expect);
            std::env::set_var("NATIV64_OUTPUT", "1x1");
            assert_eq!(size(), expect);
            return;
        }
        // Separate processes avoid races with other API tests and exercise the real cache.
        for value in [
            None,
            Some(OsString::from("1280x720")),
            Some(OsString::from("3840x2160")),
            Some(OsString::from("0x720")),
            Some(OsString::from("")),
            Some(OsString::from_vec(vec![0xff])),
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "output::tests::environment_is_read_once"]);
            child.env(
                CHILD,
                value
                    .as_deref()
                    .and_then(|v| v.to_str())
                    .and_then(parse)
                    .map_or("1920x1080".into(), |(w, h)| format!("{w}x{h}")),
            );
            child.env_remove("NATIV64_OUTPUT");
            if let Some(v) = value {
                child.env("NATIV64_OUTPUT", v);
            }
            let result = child.output().unwrap();
            assert!(
                result.status.success(),
                "{}{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr),
            );
        }
    }
}
