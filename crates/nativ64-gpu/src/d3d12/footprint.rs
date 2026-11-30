//! `ID3D12Device::GetCopyableFootprints`: where each subresource goes in a linear upload buffer,
//! as `CopyTextureRegion` reads it. The numbers are those of PC Direct3D 12 (documented rules):
//! rows padded to 256 bytes, subresources placed every 512 bytes, the last row of the last
//! subresource not padded.

use std::ffi::c_void;

use crate::d3d12::resource::ResourceDesc;
use crate::texture::{format_info, Planes};

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;
const PITCH_ALIGNMENT: u64 = 256;
const PLACEMENT_ALIGNMENT: u64 = 512;

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedFootprint {
    pub offset: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
    _pad: u32,
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

/// One subresource: its footprint, its rows and the bytes of one row without padding.
#[derive(Clone, Copy, Debug)]
struct Subresource {
    placed: PlacedFootprint,
    rows: u32,
    row_size: u64,
}

/// The format a plane is copied as: depth and stencil planes use the typeless colour format of
/// their size.
fn plane_format(format: u32, depth: bool, element_bytes: u32) -> u32 {
    match (depth, element_bytes) {
        (true, 4) => 39,
        (true, 2) => 53,
        (true, 1) => 60,
        _ => format,
    }
}

/// The subresources `first..first + count` of `desc`, offsets from 0, and the bytes they span.
/// `None`: not a valid description or range.
fn footprints(desc: &ResourceDesc, first: u32, count: u32) -> Option<(Vec<Subresource>, u64)> {
    let end = first.checked_add(count)?;
    if desc.dimension == BUFFER {
        let width = u32::try_from(desc.width).ok().filter(|&w| w > 0)?;
        if end > 1 {
            return None;
        }
        let pitch = u64::from(width).next_multiple_of(PITCH_ALIGNMENT);
        let one = Subresource {
            placed: PlacedFootprint {
                offset: 0,
                format: desc.format,
                width,
                height: 1,
                depth: 1,
                row_pitch: u32::try_from(pitch).ok()?,
                _pad: 0,
            },
            rows: 1,
            row_size: u64::from(width),
        };
        return Some(if count == 0 {
            (Vec::new(), 0)
        } else {
            (vec![one], u64::from(width))
        });
    }
    if !(2..=TEXTURE_3D).contains(&desc.dimension) {
        return None;
    }
    let info = format_info(desc.format)?;
    let width = u32::try_from(desc.width).ok()?;
    let (height, deep) = (desc.height, u32::from(desc.depth_or_array_size));
    if width == 0 || height == 0 || deep == 0 || width > 1 << 16 || height > 1 << 16 {
        return None;
    }
    let is_3d = desc.dimension == TEXTURE_3D;
    let biggest = width.max(height).max(if is_3d { deep } else { 1 });
    let mips = match u32::from(desc.mip_levels) {
        0 => 32 - biggest.leading_zeros(),
        n if n <= 32 - biggest.leading_zeros() => n,
        _ => return None,
    };
    let slices = if is_3d { 1 } else { deep };
    let planes = match info.planes {
        Planes::One => 1,
        Planes::DepthStencil => 2,
    };
    if u64::from(end) > u64::from(mips) * u64::from(slices) * planes {
        return None;
    }
    let mut out = Vec::with_capacity(count as usize);
    let (mut next, mut total) = (0u64, 0u64);
    for index in first..end {
        let mip = index % mips;
        let plane = index / (mips * slices);
        let element = if plane == 0 { info.element_bytes } else { 1 };
        let size = |v: u32| (v >> mip).max(1);
        let w = size(width).next_multiple_of(info.block.0);
        let h = size(height).next_multiple_of(info.block.1);
        let d = if is_3d { size(deep) } else { 1 };
        let rows = h / info.block.1;
        let row_size = u64::from(w / info.block.0) * u64::from(element);
        let pitch = row_size.next_multiple_of(PITCH_ALIGNMENT);
        let offset = next.next_multiple_of(PLACEMENT_ALIGNMENT);
        let slice = pitch.checked_mul(u64::from(rows))?;
        let used = slice
            .checked_mul(u64::from(d))?
            .checked_sub(pitch - row_size)?;
        total = offset.checked_add(used)?;
        next = total;
        out.push(Subresource {
            placed: PlacedFootprint {
                offset,
                format: plane_format(desc.format, info.depth, element),
                width: w,
                height: h,
                depth: d,
                row_pitch: u32::try_from(pitch).ok()?,
                _pad: 0,
            },
            rows,
            row_size,
        });
    }
    Some((out, total))
}

/// `GetCopyableFootprints(desc, first, count, base_offset, layouts, rows, row_sizes, total)`
/// (device slot 38). Each output may be NULL. The layouts' offsets start at `base_offset`, the
/// total does not count it. An invalid request fills the outputs with all ones.
///
/// # Safety
/// `desc` is NULL or a description; `layouts`, `rows` and `row_sizes` are NULL or have room for
/// `count` entries; `total` is NULL or writable.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub unsafe extern "win64" fn get_copyable_footprints(
    _this: *mut c_void,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base_offset: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    let desc = (!desc.is_null()).then(|| desc.read_unaligned());
    let Some((subresources, bytes)) = desc.and_then(|d| footprints(&d, first, count)) else {
        eprintln!("nativ64: no copyable footprints for {desc:?}, subresources {first}+{count}");
        let n = count as usize;
        if !layouts.is_null() {
            layouts
                .cast::<u8>()
                .write_bytes(0xff, n * size_of::<PlacedFootprint>());
        }
        if !rows.is_null() {
            rows.write_bytes(0xff, n);
        }
        if !row_sizes.is_null() {
            row_sizes.write_bytes(0xff, n);
        }
        if !total.is_null() {
            total.write_unaligned(u64::MAX);
        }
        return;
    };
    for (i, s) in subresources.iter().enumerate() {
        if !layouts.is_null() {
            let mut placed = s.placed;
            placed.offset = placed.offset.wrapping_add(base_offset);
            layouts.add(i).write_unaligned(placed);
        }
        if !rows.is_null() {
            rows.add(i).write_unaligned(s.rows);
        }
        if !row_sizes.is_null() {
            row_sizes.add(i).write_unaligned(s.row_size);
        }
    }
    if !total.is_null() {
        total.write_unaligned(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(width: u64, height: u32, deep: u16, mips: u16, format: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            depth_or_array_size: deep,
            mip_levels: mips,
            format,
            sample_count: 1,
            ..Default::default()
        }
    }

    type Entry = (u64, u32, u32, u32, u32, u32, u64);

    /// (offset, format, width, height, row pitch, rows, row size) of each subresource, total.
    fn ask(desc: &ResourceDesc, first: u32, count: u32, base: u64) -> (Vec<Entry>, u64) {
        let n = count as usize;
        let empty = PlacedFootprint {
            offset: 0,
            format: 0,
            width: 0,
            height: 0,
            depth: 0,
            row_pitch: 0,
            _pad: 0,
        };
        let (mut l, mut r, mut s, mut t) = (vec![empty; n], vec![0; n], vec![0; n], 0);
        unsafe {
            get_copyable_footprints(
                std::ptr::null_mut(),
                desc,
                first,
                count,
                base,
                l.as_mut_ptr(),
                r.as_mut_ptr(),
                s.as_mut_ptr(),
                &mut t,
            )
        };
        let all = (0..n)
            .map(|i| {
                let p = l[i];
                (
                    p.offset,
                    p.format,
                    p.width,
                    p.height,
                    p.row_pitch,
                    r[i],
                    s[i],
                )
            })
            .collect();
        (all, t)
    }

    #[test]
    fn mips_are_placed_every_512_bytes() {
        let (f, total) = ask(&texture(100, 3, 1, 2, 28), 0, 2, 0);
        assert_eq!(f[0], (0, 28, 100, 3, 512, 3, 400));
        // 3 rows of 512, the last one 400 long: ends at 1424.
        assert_eq!(f[1], (1536, 28, 50, 1, 256, 1, 200));
        assert_eq!(total, 1736);
        let (f, total) = ask(&texture(100, 3, 1, 2, 28), 1, 1, 64);
        assert_eq!((f[0].0, total), (64, 200));
    }

    #[test]
    fn blocks_depth_planes_and_volumes() {
        let (f, total) = ask(&texture(10, 10, 2, 0, 71), 3, 2, 0);
        // The last mip of slice 0 (1 x 1 texel, one block), then mip 0 of slice 1.
        assert_eq!(f[0], (0, 71, 4, 4, 256, 1, 8));
        assert_eq!(f[1], (512, 71, 12, 12, 256, 3, 24));
        assert_eq!(total, 512 + 2 * 256 + 24);
        let (f, _) = ask(&texture(64, 2, 1, 1, 20), 0, 2, 0);
        assert_eq!(f[0], (0, 39, 64, 2, 256, 2, 256));
        assert_eq!(f[1], (512, 60, 64, 2, 256, 2, 64));
        let mut volume = texture(4, 2, 3, 1, 28);
        volume.dimension = TEXTURE_3D;
        assert_eq!(ask(&volume, 0, 1, 0).1, 5 * 256 + 16);
    }

    #[test]
    fn buffers_and_invalid_requests() {
        let mut b = texture(1000, 1, 1, 1, 0);
        b.dimension = BUFFER;
        let (f, total) = ask(&b, 0, 1, 16);
        assert_eq!(f[0], (16, 0, 1000, 1, 1024, 1, 1000));
        assert_eq!(total, 1000);
        for (desc, count) in [
            (b, 2),
            (texture(4, 4, 1, 1, 28), 2),
            (texture(4, 4, 1, 1, 1000), 1),
        ] {
            let (f, total) = ask(&desc, 0, count, 0);
            assert_eq!((f[0].0, f[0].5, total), (u64::MAX, u32::MAX, u64::MAX));
        }
    }
}
