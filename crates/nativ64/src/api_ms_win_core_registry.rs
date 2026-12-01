//! `api-ms-win-core-registry`: a read-only registry with one console identity value.
//!
//! The four predefined root keys (`HKEY_CLASSES_ROOT`, `HKEY_CURRENT_USER`,
//! `HKEY_LOCAL_MACHINE`, `HKEY_USERS`) and HKLM's OEM key exist. Only OEM's `ConsoleMode`
//! DWORD is present: the linked GDK `XSystemGetDeviceType` thunk reads it. Everything else
//! reports `ERROR_FILE_NOT_FOUND`. Registry functions return errors without setting last error.
//!
//! Functions are registered under their API set and under `advapi32`, which forwards to them.

use std::ffi::c_void;

const ERROR_SUCCESS: i32 = 0;
const ERROR_FILE_NOT_FOUND: i32 = 2;
const ERROR_INVALID_HANDLE: i32 = 6;
const ERROR_INVALID_PARAMETER: i32 = 87;
const ERROR_MORE_DATA: i32 = 234;
const ERROR_UNSUPPORTED_TYPE: i32 = 1630;

const HKEY_CLASSES_ROOT: usize = 0x8000_0000;
const HKEY_USERS: usize = 0x8000_0003;
const HKLM: usize = 0xffff_ffff_8000_0002;
const OEM: usize = 0x4e36_4f45; // Synthetic handle, outside the predefined-key range.
const OEM_PATH: &str = "Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM";

fn is_root(h: usize) -> bool {
    // Predefined handles are sign-extended 32-bit values on 64-bit Windows.
    h as i64 == (h as u32 as i32) as i64
        && (HKEY_CLASSES_ROOT..=HKEY_USERS).contains(&(h & 0xFFFF_FFFF))
}

/// True when the (possibly NULL) wide string is NULL or empty.
unsafe fn empty(p: *const u16) -> bool {
    p.is_null() || *p == 0
}

/// Registry paths and value names are case insensitive; these two names are ASCII.
unsafe fn named(p: *const u16, name: &str) -> bool {
    if p.is_null() {
        return false;
    }
    for (i, b) in name.bytes().chain([0]).enumerate() {
        let c = p.add(i).read_unaligned();
        if c > 127 || !(c as u8).eq_ignore_ascii_case(&b) {
            return false;
        }
    }
    true
}

unsafe fn open(key: usize, subkey: *const u16, result: *mut usize) -> i32 {
    if result.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    if !is_root(key) && key != OEM {
        return ERROR_INVALID_HANDLE;
    }
    if empty(subkey) {
        result.write_unaligned(key);
        return ERROR_SUCCESS;
    }
    if key == HKLM && named(subkey, OEM_PATH) {
        result.write_unaligned(OEM);
        return ERROR_SUCCESS;
    }
    ERROR_FILE_NOT_FOUND
}

unsafe fn query(key: usize, name: *const u16, ty: *mut u32, data: *mut u8, size: *mut u32) -> i32 {
    if !is_root(key) && key != OEM {
        return ERROR_INVALID_HANDLE;
    }
    if key != OEM || !named(name, "ConsoleMode") {
        return ERROR_FILE_NOT_FOUND;
    }
    if !data.is_null() && size.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    if !ty.is_null() {
        ty.write_unaligned(4); // REG_DWORD
    }
    if !size.is_null() {
        // A size-only query need not initialize the input size.
        let room = if data.is_null() {
            0
        } else {
            size.read_unaligned()
        };
        size.write_unaligned(4);
        if !data.is_null() {
            if room < 4 {
                return ERROR_MORE_DATA;
            }
            data.cast::<u32>()
                .write_unaligned(crate::output::console().console_mode);
        }
    }
    ERROR_SUCCESS
}

win32! {
    module "api-ms-win-core-registry" => "advapi32";
    Native fn RegOpenKeyW(key: usize, subkey: *const u16, result: *mut usize) -> i32 {
        open(key, subkey, result)
    }
    Native fn RegOpenKeyExW(key: usize, subkey: *const u16, options: u32, _access: u32,
                            result: *mut usize) -> i32 {
        if options != 0 {
            return ERROR_INVALID_PARAMETER;
        }
        open(key, subkey, result)
    }
    // Predefined keys are never really opened, so closing one is a no-op.
    Native fn RegCloseKey(key: usize) -> i32 {
        if is_root(key) || key == OEM { ERROR_SUCCESS } else { ERROR_INVALID_HANDLE }
    }
    Native fn RegQueryValueExW(key: usize, name: *const u16, reserved: *mut u32, ty: *mut u32,
                               data: *mut u8, size: *mut u32) -> i32 {
        if !reserved.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        query(key, name, ty, data, size)
    }
    Native fn RegGetValueW(key: usize, subkey: *const u16, name: *const u16, flags: u32,
                           ty: *mut u32, data: *mut c_void, size: *mut u32) -> i32 {
        let room = if !data.is_null() && !size.is_null() { size.read_unaligned() } else { 0 };
        let mut opened = 0;
        let mut status = open(key, subkey, &mut opened);
        if status == ERROR_SUCCESS {
            // Zero means no restriction. RRF_RT_REG_DWORD may be part of RRF_RT_ANY.
            let types = flags & 0xffff;
            status = query(opened, name, ty, std::ptr::null_mut(), std::ptr::null_mut());
            if status == ERROR_SUCCESS {
                status = if types != 0 && types & 0x10 == 0 {
                    ERROR_UNSUPPORTED_TYPE
                } else {
                    query(opened, name, ty, data.cast(), size)
                };
            }
        }
        // RRF_ZEROONFAILURE uses the original capacity, not the returned required size.
        if status != ERROR_SUCCESS && flags & 0x2000_0000 != 0 && !data.is_null() {
            std::ptr::write_bytes(data.cast::<u8>(), 0, room as usize);
        }
        status
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn registered_both_names() {
        for n in [
            "RegOpenKeyW",
            "RegOpenKeyExW",
            "RegCloseKey",
            "RegQueryValueExW",
            "RegGetValueW",
        ] {
            assert!(crate::lookup("ADVAPI32.dll", n).is_some(), "{n}");
            assert!(
                crate::lookup("api-ms-win-core-registry-l1-1-0.dll", n).is_some(),
                "{n}"
            );
        }
    }

    #[test]
    fn roots_are_empty() {
        unsafe {
            let mut k = 0usize;
            assert_eq!(
                RegOpenKeyW(HKLM, w("Software\\X").as_ptr(), &mut k),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!(k, 0);
            assert_eq!(RegOpenKeyW(HKLM, std::ptr::null(), &mut k), 0);
            assert_eq!(k, HKLM);
            assert_eq!(RegOpenKeyW(HKLM, w("").as_ptr(), &mut k), 0);
            assert_eq!(RegCloseKey(k), 0);
            let n = w("V");
            assert_eq!(
                RegQueryValueExW(
                    HKLM,
                    n.as_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!(
                RegGetValueW(
                    HKLM,
                    w("S").as_ptr(),
                    n.as_ptr(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                ERROR_FILE_NOT_FOUND
            );
        }
    }

    #[test]
    fn linked_gdk_reads_console_mode() {
        unsafe {
            let mut key = 0;
            let path = w(&OEM_PATH.to_ascii_lowercase());
            assert_eq!(RegOpenKeyW(HKLM, path.as_ptr(), &mut key), 0);
            let name = w("cOnSoLeMoDe");
            let (mut ty, mut bytes) = (0, 0);
            let n = std::ptr::null_mut();
            crate::api_ms_win_core_errorhandling::SetLastError(1234);
            assert_eq!(
                RegQueryValueExW(key, name.as_ptr(), n, &mut ty, n.cast(), &mut bytes),
                0
            );
            assert_eq!((ty, bytes), (4, 4));
            let mut data = [0xaa; 6];
            bytes = 3;
            assert_eq!(
                RegQueryValueExW(
                    key,
                    name.as_ptr(),
                    n,
                    &mut ty,
                    data.as_mut_ptr().add(1),
                    &mut bytes
                ),
                ERROR_MORE_DATA
            );
            assert_eq!(bytes, 4);
            assert_eq!(data, [0xaa; 6]);
            assert_eq!(
                RegQueryValueExW(
                    key,
                    name.as_ptr(),
                    n,
                    &mut ty,
                    data.as_mut_ptr().add(1),
                    &mut bytes
                ),
                0
            );
            assert_eq!(data, [0xaa, 0x60, 0, 0, 0, 0xaa]);
            assert_eq!(crate::api_ms_win_core_errorhandling::GetLastError(), 1234);
            assert_eq!(
                RegQueryValueExW(key, name.as_ptr(), n, n, data.as_mut_ptr(), n),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                RegQueryValueExW(key, name.as_ptr(), &mut 0, n, n.cast(), n),
                ERROR_INVALID_PARAMETER
            );
            for missing in [w("Other"), w("")] {
                assert_eq!(
                    RegQueryValueExW(key, missing.as_ptr(), n, n, n.cast(), n),
                    ERROR_FILE_NOT_FOUND
                );
            }
            assert_eq!(
                RegQueryValueExW(key, std::ptr::null(), n, n, n.cast(), n),
                ERROR_FILE_NOT_FOUND
            );
            let mut same = 0;
            assert_eq!(RegOpenKeyW(key, std::ptr::null(), &mut same), 0);
            assert_eq!(same, key);
            assert_eq!(
                RegOpenKeyW(key, w("Other").as_ptr(), &mut same),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!(RegCloseKey(key), 0);
            assert_eq!(RegOpenKeyExW(HKLM, path.as_ptr(), 0, 0x20019, &mut same), 0);
            assert_eq!(same, key);
            assert_eq!(
                RegOpenKeyExW(HKLM, path.as_ptr(), 1, 0, &mut same),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                RegOpenKeyW(0xffff_ffff_8000_0001, path.as_ptr(), &mut same),
                ERROR_FILE_NOT_FOUND
            );
        }
    }

    #[test]
    fn get_console_mode_and_type_restrictions() {
        unsafe {
            let path = w(OEM_PATH);
            let name = w("ConsoleMode");
            let (mut ty, mut bytes) = (0, 4);
            let mut value = u32::MAX;
            let n = std::ptr::null_mut::<u32>();
            for flags in [0, 0x10, 0x18, 0xffff] {
                assert_eq!(
                    RegGetValueW(
                        HKLM,
                        path.as_ptr(),
                        name.as_ptr(),
                        flags,
                        &mut ty,
                        (&mut value as *mut u32).cast(),
                        &mut bytes
                    ),
                    0
                );
                assert_eq!((value, ty, bytes), (0x60, 4, 4));
            }
            assert_eq!(
                RegGetValueW(
                    OEM,
                    std::ptr::null(),
                    name.as_ptr(),
                    0x10,
                    &mut ty,
                    n.cast(),
                    &mut bytes
                ),
                0
            );
            assert_eq!(bytes, 4);
            assert_eq!(
                RegGetValueW(
                    HKLM,
                    path.as_ptr(),
                    name.as_ptr(),
                    2,
                    &mut ty,
                    (&mut value as *mut u32).cast(),
                    &mut bytes
                ),
                ERROR_UNSUPPORTED_TYPE
            );
            let mut data = [0xaau8; 5];
            bytes = 3;
            assert_eq!(
                RegGetValueW(
                    HKLM,
                    path.as_ptr(),
                    name.as_ptr(),
                    0x2000_0010,
                    &mut ty,
                    data.as_mut_ptr().cast(),
                    &mut bytes
                ),
                ERROR_MORE_DATA
            );
            assert_eq!(data, [0, 0, 0, 0xaa, 0xaa]);
            assert_eq!(bytes, 4);
            assert_eq!(
                RegGetValueW(
                    HKLM,
                    path.as_ptr(),
                    name.as_ptr(),
                    0,
                    n,
                    data.as_mut_ptr().cast(),
                    n
                ),
                ERROR_INVALID_PARAMETER
            );
        }
    }

    #[test]
    fn errors() {
        unsafe {
            let mut k = 0usize;
            assert_eq!(
                RegOpenKeyW(HKLM, std::ptr::null(), std::ptr::null_mut()),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!(
                RegOpenKeyW(0x1234, std::ptr::null(), &mut k),
                ERROR_INVALID_HANDLE
            );
            assert_eq!(RegCloseKey(0x1234), ERROR_INVALID_HANDLE);
            assert_eq!(RegCloseKey(0), ERROR_INVALID_HANDLE);
            assert_eq!(
                RegQueryValueExW(
                    0x1234,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                ERROR_INVALID_HANDLE
            );
        }
    }
}
