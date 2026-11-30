//! The virtual display, independent of the host monitor and GPU.

use std::sync::OnceLock;

/// The lower-tier console of the title's GFX10 generation (Xbox Series S).
/// Public GDK `XSystemDeviceType::XboxScarlettLockhart`.
pub const DEVICE_TYPE: u32 = 6;
/// The OEM registry value the statically linked GDK device-type thunk maps to Lockhart.
/// Facts: VIctory `modules/xsystem.rs`, XCL `hle/kernelx.rs`, X2W `console_mode.h`.
pub const CONSOLE_MODE: u32 = 0x60;
/// Series S title-memory allowance used by the reference (7776 MiB), one standard pool.
/// Reference facts: VIctory `victory-gpu/src/console.rs`; no Series X 10 GiB GPU pool.
pub const TITLE_MEMORY: usize = 7776 << 20;
pub const GPU_OPTIMAL_MEMORY: usize = 0;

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
/// Changing the display size never upgrades the console/GPU tier.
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
