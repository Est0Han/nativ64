//! `D3D12CreateRootSignatureDeserializer`: a COM object giving a serialized root signature back
//! as the in-memory `D3D12_ROOT_SIGNATURE_DESC` (version 1.0; flags of later versions are
//! dropped). The description lives as long as the object.

use std::ffi::c_void;

use crate::d3d12::rootsig::{deserialize, Binding, RootSignature};
use nativ64::com::{ComObject, Guid, IUnknownVtbl, E_INVALIDARG, E_NOINTERFACE, HRESULT, S_OK};

/// `ID3D12RootSignatureDeserializer`.
pub const IID_DESERIALIZER: Guid = Guid::new(
    0x34ab_647b,
    0x3cc8,
    0x46ac,
    [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
);
static IIDS: [Guid; 1] = [IID_DESERIALIZER];

/// `D3D12_ROOT_SIGNATURE_DESC`.
#[repr(C)]
struct Desc {
    parameter_count: u32,
    parameters: *const Parameter,
    sampler_count: u32,
    samplers: *const [u32; 13],
    flags: u32,
}

/// `D3D12_ROOT_PARAMETER`, its union (from +8) seen as two words and a pointer-sized slot: a
/// table puts its range count in `words[0]` and its ranges pointer in `ranges`; constants and
/// root descriptors fill `words`, constants then the low half of `ranges`.
#[repr(C)]
struct Parameter {
    kind: u32,
    _pad: u32,
    words: [u32; 2],
    ranges: u64,
    visibility: u32,
}
const _: () = assert!(size_of::<Desc>() == 40);
const _: () = assert!(size_of::<Parameter>() == 32);
const _: () = assert!(std::mem::offset_of!(Parameter, words) == 8);
const _: () = assert!(std::mem::offset_of!(Parameter, ranges) == 16);
const _: () = assert!(std::mem::offset_of!(Parameter, visibility) == 24);

/// The description and the arrays it points into.
struct Data {
    desc: Desc,
    _parameters: Vec<Parameter>,
    _ranges: Vec<Vec<[u32; 5]>>,
    _samplers: Vec<[u32; 13]>,
}

impl Data {
    fn new(model: &RootSignature) -> Data {
        let mut ranges = Vec::new();
        let parameters: Vec<Parameter> = model
            .parameters
            .iter()
            .map(|p| {
                let (kind, words, last) = match &p.binding {
                    Binding::Table(t) => {
                        let t: Vec<[u32; 5]> = t
                            .iter()
                            .map(|r| [r.kind, r.count, r.base_register, r.space, r.offset])
                            .collect();
                        let n = t.len() as u32;
                        let at = t.as_ptr() as u64;
                        // Moving the vector below does not move its elements.
                        ranges.push(t);
                        (0, [n, 0], at)
                    }
                    Binding::Constants {
                        register,
                        space,
                        count,
                    } => (1, [*register, *space], u64::from(*count)),
                    Binding::Descriptor {
                        kind,
                        register,
                        space,
                        ..
                    } => (*kind, [*register, *space], 0),
                };
                Parameter {
                    kind,
                    _pad: 0,
                    words,
                    ranges: last,
                    visibility: p.visibility,
                }
            })
            .collect();
        let samplers: Vec<[u32; 13]> = model.samplers.iter().map(|s| s.words).collect();
        Data {
            desc: Desc {
                parameter_count: parameters.len() as u32,
                parameters: parameters.as_ptr(),
                sampler_count: samplers.len() as u32,
                samplers: samplers.as_ptr(),
                flags: model.flags,
            },
            _parameters: parameters,
            _ranges: ranges,
            _samplers: samplers,
        }
    }
}

type Object = ComObject<Vtbl, Data>;

#[repr(C)]
pub struct Vtbl {
    unknown: IUnknownVtbl<Vtbl, Data>,
    get_desc: unsafe extern "win64" fn(*mut Object) -> *const c_void,
}

/// Slot 3, `GetRootSignatureDesc()`.
unsafe extern "win64" fn get_desc(this: *mut Object) -> *const c_void {
    (&raw const (*this).data.desc).cast()
}

static VTBL: Vtbl = Vtbl {
    unknown: IUnknownVtbl::new(),
    get_desc,
};

/// `D3D12CreateRootSignatureDeserializer(blob, size, riid, out)`.
///
/// # Safety
/// `blob` is NULL or readable for `size` bytes; `iid` and `out` are NULL or valid.
pub unsafe fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    if blob.is_null() || size == 0 || iid.is_null() {
        return E_INVALIDARG;
    }
    let Some(model) = deserialize(std::slice::from_raw_parts(blob, size)) else {
        eprintln!("nativ64: D3D12CreateRootSignatureDeserializer: bad blob ({size} bytes)");
        return E_INVALIDARG;
    };
    if *iid != IID_DESERIALIZER && *iid != nativ64::com::IID_IUNKNOWN {
        return E_NOINTERFACE;
    }
    *out = Object::create(&VTBL, &IIDS, Data::new(&model)).cast();
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12::rootsig;
    use nativ64::com::release;

    #[test]
    fn the_description_reads_back_to_the_same_blob() {
        let model = RootSignature {
            version: rootsig::VERSION_1_0,
            flags: 1,
            parameters: vec![
                rootsig::Parameter {
                    visibility: 0,
                    binding: Binding::Table(vec![rootsig::Range {
                        kind: 1,
                        count: 4,
                        base_register: 2,
                        space: 1,
                        flags: 0,
                        offset: 7,
                    }]),
                },
                rootsig::Parameter {
                    visibility: 5,
                    binding: Binding::Constants {
                        register: 3,
                        space: 4,
                        count: 16,
                    },
                },
                rootsig::Parameter {
                    visibility: 1,
                    binding: Binding::Descriptor {
                        kind: 3,
                        register: 7,
                        space: 2,
                        flags: 0,
                    },
                },
            ],
            samplers: vec![rootsig::StaticSampler {
                words: [9; 13],
                flags: 0,
            }],
        };
        let blob = model.serialize();
        unsafe {
            let mut out = std::ptr::null_mut();
            let n = std::ptr::null_mut();
            let (b, len) = (blob.as_ptr(), blob.len());
            assert_eq!(
                create_deserializer(b, 3, &IID_DESERIALIZER, &mut out),
                E_INVALIDARG
            );
            assert!(out.is_null());
            assert_eq!(
                create_deserializer(b, len, &IID_DESERIALIZER, n),
                E_INVALIDARG
            );
            let other = Guid::new(1, 2, 3, [4; 8]);
            assert_eq!(create_deserializer(b, len, &other, &mut out), E_NOINTERFACE);
            assert_eq!(
                create_deserializer(b, len, &IID_DESERIALIZER, &mut out),
                S_OK
            );
            let object = out.cast::<Object>();
            let desc = get_desc(object);
            // Our serializer reads the in-memory description as the title's.
            let mut again = std::ptr::null_mut();
            assert_eq!(
                rootsig::serialize(desc, rootsig::VERSION_1_0, &mut again, n.cast()),
                S_OK
            );
            assert_eq!(crate::d3d12::blob::bytes(again), blob);
            assert_eq!(release::<Vtbl, Data>(object), 0);
        }
    }
}
