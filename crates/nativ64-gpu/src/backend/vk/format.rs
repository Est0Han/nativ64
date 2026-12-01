//! DXGI formats to Vulkan formats, for the images the replay creates. Typeless formats take
//! the usual typed reading (UNORM, or float for 32-bit channels); a depth-stencil resource
//! takes the depth format of its size. Block-compressed formats (BC1 to BC7) are mapped (the
//! device must have `textureCompressionBC`). R32G32B32A32_UINT and R32_UINT support colour
//! attachments; sampled and storage views still need integer shader image types.

use ash::vk;

/// What the replay needs to know about a DXGI format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatInfo {
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    /// Bytes per texel (not meaningful for depth-stencil copies); per 4 x 4 block when
    /// `compressed`.
    pub bytes: u32,
    /// A block-compressed format (BC1 to BC7).
    pub compressed: bool,
}

const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
const DEPTH_STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::from_raw(
    vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw(),
);

/// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`.
pub const FLAG_RENDER_TARGET: u32 = 1;
/// `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`.
pub const FLAG_DEPTH_STENCIL: u32 = 2;

/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`.
pub const FLAG_UNORDERED: u32 = 4;

fn info(format: vk::Format, aspect: vk::ImageAspectFlags, bytes: u32) -> Option<FormatInfo> {
    Some(FormatInfo {
        format,
        aspect,
        bytes,
        compressed: false,
    })
}

fn block(format: vk::Format, bytes: u32) -> Option<FormatInfo> {
    Some(FormatInfo {
        format,
        aspect: COLOR,
        bytes,
        compressed: true,
    })
}

/// The Vulkan side of DXGI format `dxgi` for a resource created with `flags`.
pub fn lookup(dxgi: u32, flags: u32) -> Option<FormatInfo> {
    use vk::Format as F;
    let ds = flags & FLAG_DEPTH_STENCIL != 0;
    match dxgi {
        1 | 2 => info(F::R32G32B32A32_SFLOAT, COLOR, 16),
        3 => info(F::R32G32B32A32_UINT, COLOR, 16),
        9 | 10 => info(F::R16G16B16A16_SFLOAT, COLOR, 8),
        11 => info(F::R16G16B16A16_UNORM, COLOR, 8),
        13 => info(F::R16G16B16A16_SNORM, COLOR, 8),
        15 | 16 => info(F::R32G32_SFLOAT, COLOR, 8),
        17 => info(F::R32G32_UINT, COLOR, 8),
        19 | 20 => info(F::D32_SFLOAT_S8_UINT, DEPTH_STENCIL, 8),
        23 | 24 => info(F::A2B10G10R10_UNORM_PACK32, COLOR, 4),
        26 => info(F::B10G11R11_UFLOAT_PACK32, COLOR, 4),
        27 | 28 => info(F::R8G8B8A8_UNORM, COLOR, 4),
        29 => info(F::R8G8B8A8_SRGB, COLOR, 4),
        30 => info(F::R8G8B8A8_UINT, COLOR, 4),
        31 => info(F::R8G8B8A8_SNORM, COLOR, 4),
        33 | 34 => info(F::R16G16_SFLOAT, COLOR, 4),
        35 => info(F::R16G16_UNORM, COLOR, 4),
        36 => info(F::R16G16_UINT, COLOR, 4),
        37 => info(F::R16G16_SNORM, COLOR, 4),
        39 if ds => info(F::D32_SFLOAT, DEPTH, 4),
        39 | 41 => info(F::R32_SFLOAT, COLOR, 4),
        40 => info(F::D32_SFLOAT, DEPTH, 4),
        42 => info(F::R32_UINT, COLOR, 4),
        44 | 45 => info(F::D32_SFLOAT_S8_UINT, DEPTH_STENCIL, 8),
        48 | 49 => info(F::R8G8_UNORM, COLOR, 2),
        51 => info(F::R8G8_SNORM, COLOR, 2),
        53 if ds => info(F::D16_UNORM, DEPTH, 2),
        53 | 56 => info(F::R16_UNORM, COLOR, 2),
        54 => info(F::R16_SFLOAT, COLOR, 2),
        57 => info(F::R16_UINT, COLOR, 2),
        58 => info(F::R16_SNORM, COLOR, 2),
        62 => info(F::R8_UINT, COLOR, 1),
        55 => info(F::D16_UNORM, DEPTH, 2),
        // A8_UNORM: an R8 image; sampled views move the red channel to alpha (`a8_swizzle`)
        60 | 61 | 65 => info(F::R8_UNORM, COLOR, 1),
        63 => info(F::R8_SNORM, COLOR, 1),
        // DXGI lists these fields from the low bit; Vulkan packed names start at the high bit.
        85 => info(F::R5G6B5_UNORM_PACK16, COLOR, 2),
        86 => info(F::A1R5G5B5_UNORM_PACK16, COLOR, 2),
        115 => info(F::A4R4G4B4_UNORM_PACK16, COLOR, 2),
        // R9G9B9E5: a written resource is held in half floats (`rgb9e5`), a sampled one packed.
        super::rgb9e5::DXGI if flags & (FLAG_RENDER_TARGET | FLAG_UNORDERED) != 0 => {
            info(F::R16G16B16A16_SFLOAT, COLOR, 8)
        }
        super::rgb9e5::DXGI => info(F::E5B9G9R9_UFLOAT_PACK32, COLOR, 4),
        // The console's 16-bit depth with stencil: few devices have it, the 32-bit float
        // depth with stencil holds every value (`pipeline` rescales the constant depth bias).
        118 => info(F::D32_SFLOAT_S8_UINT, DEPTH_STENCIL, 8),
        88 | 92 => info(F::B8G8R8A8_UNORM, COLOR, 4),
        93 => info(F::B8G8R8A8_SRGB, COLOR, 4),
        87 | 90 => info(F::B8G8R8A8_UNORM, COLOR, 4),
        91 => info(F::B8G8R8A8_SRGB, COLOR, 4),
        70 | 71 => block(F::BC1_RGBA_UNORM_BLOCK, 8),
        72 => block(F::BC1_RGBA_SRGB_BLOCK, 8),
        73 | 74 => block(F::BC2_UNORM_BLOCK, 16),
        75 => block(F::BC2_SRGB_BLOCK, 16),
        76 | 77 => block(F::BC3_UNORM_BLOCK, 16),
        78 => block(F::BC3_SRGB_BLOCK, 16),
        79 | 80 => block(F::BC4_UNORM_BLOCK, 8),
        81 => block(F::BC4_SNORM_BLOCK, 8),
        82 | 83 => block(F::BC5_UNORM_BLOCK, 16),
        84 => block(F::BC5_SNORM_BLOCK, 16),
        94 | 95 => block(F::BC6H_UFLOAT_BLOCK, 16),
        96 => block(F::BC6H_SFLOAT_BLOCK, 16),
        97 | 98 => block(F::BC7_UNORM_BLOCK, 16),
        99 => block(F::BC7_SRGB_BLOCK, 16),
        _ => None,
    }
}

/// Whether the image of a `dxgi` resource created with `flags` holds R9G9B9E5 values in half
/// floats (`rgb9e5`): its memory's texels are 4 bytes, the image's 8.
pub(super) fn emulates_rgb9e5(dxgi: u32, flags: u32) -> bool {
    dxgi == super::rgb9e5::DXGI && flags & (FLAG_RENDER_TARGET | FLAG_UNORDERED) != 0
}

/// Whether a view of `format` needs a shader image of integer type, which the bindless
/// arrays (float typed) do not have.
pub(super) fn is_integer(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R32G32B32A32_UINT
            | F::R32G32_UINT
            | F::R32_UINT
            | F::R16G16_UINT
            | F::R16_UINT
            | F::R8G8B8A8_UINT
            | F::R8_UINT
    )
}

/// ClearRenderTargetView accepts numeric floats, even for integer targets. Vulkan requires
/// the matching member of its clear union (not the floats' bit patterns).
pub fn clear_color(format: vk::Format, color: [f32; 4]) -> vk::ClearColorValue {
    match format {
        f if is_integer(f) => vk::ClearColorValue {
            uint32: color.map(|c| c as u32),
        },
        _ => vk::ClearColorValue { float32: color },
    }
}

/// A storage-capable interpretation of a resource. Only typeless colour families and
/// the existing linear interpretation of sRGB may use a different format. A depth image
/// cannot acquire colour views through MUTABLE_FORMAT, even when the resource allows UAVs.
pub(super) fn storage_candidate(
    dxgi: u32,
    flags: u32,
    mut supports: impl FnMut(vk::Format) -> bool,
) -> Option<vk::Format> {
    let info = lookup(dxgi, flags)?;
    if flags & FLAG_UNORDERED == 0 || info.aspect != COLOR || info.compressed {
        return None;
    }
    if supports(info.format) {
        return Some(info.format);
    }
    // Typed views currently implemented by lookup, in the resource's DXGI family.
    // Equal byte sizes alone do not establish compatible DXGI interpretations.
    let views: &[u32] = match dxgi {
        1 => &[2],
        9 => &[10, 11, 13],
        15 => &[16],
        23 => &[24],
        27 => &[28, 31],
        33 => &[34, 35, 37],
        39 => &[41],
        48 => &[49, 51],
        53 => &[56, 54, 58],
        60 => &[61, 63],
        29 => &[28],
        90 | 91 => &[87],
        92 | 93 => &[88],
        _ => &[],
    };
    views
        .iter()
        .filter_map(|&v| lookup(v, 0))
        .map(|v| v.format)
        .find(|&f| supports(f))
}

/// Whether the image format applies the sRGB transfer function (RGB only).
pub fn is_srgb(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R8G8B8A8_SRGB
            | F::B8G8R8A8_SRGB
            | F::BC1_RGBA_SRGB_BLOCK
            | F::BC2_SRGB_BLOCK
            | F::BC3_SRGB_BLOCK
            | F::BC7_SRGB_BLOCK
    )
}

/// Compose the requested mapping with the implicit alpha of a DXGI X8 view.
/// Alpha references in any output channel must see one, even if the stored X byte is zero.
pub fn x8_swizzle(requested: vk::ComponentMapping) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as S;
    let channel = |s, identity| {
        let s = if s == S::IDENTITY { identity } else { s };
        if s == S::A {
            S::ONE
        } else {
            s
        }
    };
    vk::ComponentMapping {
        r: channel(requested.r, S::R),
        g: channel(requested.g, S::G),
        b: channel(requested.b, S::B),
        a: channel(requested.a, S::A),
    }
}

/// The swizzle of a view of an A8_UNORM image (stored as R8) that makes it read as (0, 0, 0, a)
/// through `requested`: every source channel but alpha reads zero, alpha reads the red channel.
pub fn a8_swizzle(requested: vk::ComponentMapping) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as S;
    let one = |s: S| match s {
        S::A | S::IDENTITY => S::R,
        S::R | S::G | S::B | S::ZERO => S::ZERO,
        other => other,
    };
    // IDENTITY on r, g, b means the channel itself: zero for an A8 image
    let zero_or = |s: S| if s == S::IDENTITY { S::ZERO } else { one(s) };
    vk::ComponentMapping {
        r: zero_or(requested.r),
        g: zero_or(requested.g),
        b: zero_or(requested.b),
        a: if requested.a == S::IDENTITY {
            S::R
        } else {
            one(requested.a)
        },
    }
}

/// The Vulkan format and byte size of a vertex attribute in DXGI format `dxgi` (typeless and
/// block formats are not vertex formats).
pub fn vertex(dxgi: u32) -> Option<(vk::Format, u32)> {
    use vk::Format as F;
    Some(match dxgi {
        2 => (F::R32G32B32A32_SFLOAT, 16),
        3 => (F::R32G32B32A32_UINT, 16),
        4 => (F::R32G32B32A32_SINT, 16),
        6 => (F::R32G32B32_SFLOAT, 12),
        7 => (F::R32G32B32_UINT, 12),
        8 => (F::R32G32B32_SINT, 12),
        10 => (F::R16G16B16A16_SFLOAT, 8),
        11 => (F::R16G16B16A16_UNORM, 8),
        12 => (F::R16G16B16A16_UINT, 8),
        13 => (F::R16G16B16A16_SNORM, 8),
        14 => (F::R16G16B16A16_SINT, 8),
        16 => (F::R32G32_SFLOAT, 8),
        17 => (F::R32G32_UINT, 8),
        18 => (F::R32G32_SINT, 8),
        24 => (F::A2B10G10R10_UNORM_PACK32, 4),
        25 => (F::A2B10G10R10_UINT_PACK32, 4),
        26 => (F::B10G11R11_UFLOAT_PACK32, 4),
        28 => (F::R8G8B8A8_UNORM, 4),
        29 => (F::R8G8B8A8_SRGB, 4),
        30 => (F::R8G8B8A8_UINT, 4),
        31 => (F::R8G8B8A8_SNORM, 4),
        32 => (F::R8G8B8A8_SINT, 4),
        34 => (F::R16G16_SFLOAT, 4),
        35 => (F::R16G16_UNORM, 4),
        36 => (F::R16G16_UINT, 4),
        37 => (F::R16G16_SNORM, 4),
        38 => (F::R16G16_SINT, 4),
        41 => (F::R32_SFLOAT, 4),
        42 => (F::R32_UINT, 4),
        43 => (F::R32_SINT, 4),
        49 => (F::R8G8_UNORM, 2),
        50 => (F::R8G8_UINT, 2),
        51 => (F::R8G8_SNORM, 2),
        52 => (F::R8G8_SINT, 2),
        54 => (F::R16_SFLOAT, 2),
        56 => (F::R16_UNORM, 2),
        57 => (F::R16_UINT, 2),
        58 => (F::R16_SNORM, 2),
        59 => (F::R16_SINT, 2),
        61 => (F::R8_UNORM, 1),
        62 => (F::R8_UINT, 1),
        63 => (F::R8_SNORM, 1),
        64 => (F::R8_SINT, 1),
        87 => (F::B8G8R8A8_UNORM, 4),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsigned_targets_keep_their_storage_and_numeric_clears() {
        for (dxgi, format, bytes) in [
            (3, vk::Format::R32G32B32A32_UINT, 16),
            (42, vk::Format::R32_UINT, 4),
            (17, vk::Format::R32G32_UINT, 8),
            (57, vk::Format::R16_UINT, 2),
            (62, vk::Format::R8_UINT, 1),
            (30, vk::Format::R8G8B8A8_UINT, 4),
            (36, vk::Format::R16G16_UINT, 4),
        ] {
            let f = lookup(dxgi, FLAG_RENDER_TARGET).unwrap();
            assert_eq!((f.format, f.aspect, f.bytes), (format, COLOR, bytes));
            let clear = clear_color(f.format, [1.0, 17.0, 65536.0, 16777216.0]);
            // SAFETY: clear_color selects uint32 for these formats.
            assert_eq!(unsafe { clear.uint32 }, [1, 17, 65536, 16777216]);
        }
        let clear = clear_color(vk::Format::R8G8B8A8_UNORM, [0.25, 0.5, 0.75, 1.0]);
        // SAFETY: clear_color selects float32 for a normalized format.
        assert_eq!(unsafe { clear.float32 }, [0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn written_rgb9e5_is_held_in_half_floats() {
        use vk::Format as F;
        for flags in [FLAG_RENDER_TARGET, FLAG_UNORDERED, 0x0030_0005] {
            let f = lookup(67, flags).unwrap();
            assert_eq!((f.format, f.bytes), (F::R16G16B16A16_SFLOAT, 8));
            assert!(emulates_rgb9e5(67, flags));
        }
        let f = lookup(67, 0).unwrap();
        assert_eq!((f.format, f.bytes), (F::E5B9G9R9_UFLOAT_PACK32, 4));
        assert!(!emulates_rgb9e5(67, 0) && !emulates_rgb9e5(10, FLAG_UNORDERED));
        assert_eq!(
            storage_candidate(67, FLAG_UNORDERED, |f| f == F::R16G16B16A16_SFLOAT),
            Some(F::R16G16B16A16_SFLOAT)
        );
    }

    #[test]
    fn the_consoles_16_bit_depth_with_stencil_is_a_depth_image() {
        let f = lookup(118, FLAG_DEPTH_STENCIL).unwrap();
        assert_eq!(
            (f.format, f.aspect),
            (vk::Format::D32_SFLOAT_S8_UINT, DEPTH_STENCIL)
        );
    }

    #[test]
    fn typeless_storage_checks_the_typed_views() {
        use vk::Format as F;
        // Model a device with float storage but no normalized R16 storage.
        assert_eq!(
            storage_candidate(53, FLAG_UNORDERED, |f| f == F::R16_SFLOAT),
            Some(F::R16_SFLOAT)
        );
        assert_eq!(
            storage_candidate(53, FLAG_UNORDERED, |f| f == F::R16_UNORM),
            Some(F::R16_UNORM)
        );
        assert_eq!(storage_candidate(53, FLAG_UNORDERED, |_| false), None);
        assert_eq!(storage_candidate(53, 0, |_| true), None);
        // A typed UNORM resource must not silently become float.
        assert_eq!(
            storage_candidate(56, FLAG_UNORDERED, |f| f == F::R16_SFLOAT),
            None
        );
        for dxgi in [29, 91, 93] {
            let linear = lookup(super::super::pipeline::srgb_twin(dxgi).unwrap(), 0)
                .unwrap()
                .format;
            assert_eq!(
                storage_candidate(dxgi, FLAG_UNORDERED, |f| f == linear),
                Some(linear)
            );
        }
        // Compression and depth are not colour storage reinterpretations.
        assert_eq!(storage_candidate(71, FLAG_UNORDERED, |_| true), None);
        assert_eq!(storage_candidate(55, FLAG_UNORDERED, |_| true), None);
    }

    #[test]
    fn resource_usage_bits_are_independent_of_the_high_flags() {
        use vk::Format as F;
        for (dxgi, flags, expected, attachments) in [
            (53, 0x8030_0006, F::D16_UNORM, FLAG_DEPTH_STENCIL),
            (
                86,
                0x0030_0005,
                F::A1R5G5B5_UNORM_PACK16,
                FLAG_RENDER_TARGET,
            ),
            (19, 0x0180_0006, F::D32_SFLOAT_S8_UINT, FLAG_DEPTH_STENCIL),
        ] {
            assert_ne!(flags & FLAG_UNORDERED, 0);
            assert_eq!(
                flags & (FLAG_RENDER_TARGET | FLAG_DEPTH_STENCIL),
                attachments
            );
            assert_eq!(lookup(dxgi, flags).unwrap().format, expected);
            let candidate = storage_candidate(dxgi, flags, |_| true);
            if attachments == FLAG_DEPTH_STENCIL {
                assert_eq!(candidate, None);
            } else {
                assert_eq!(candidate, Some(expected));
                // Packed colour cannot use an unrelated R16 view just because it fits.
                assert_eq!(storage_candidate(dxgi, flags, |f| f == F::R16_SFLOAT), None);
            }
        }
    }

    #[test]
    fn signed_normalized_views_keep_their_numeric_type() {
        for (dxgi, format, bytes) in [
            (13, vk::Format::R16G16B16A16_SNORM, 8),
            (31, vk::Format::R8G8B8A8_SNORM, 4),
            (37, vk::Format::R16G16_SNORM, 4),
            (51, vk::Format::R8G8_SNORM, 2),
            (58, vk::Format::R16_SNORM, 2),
            (63, vk::Format::R8_SNORM, 1),
        ] {
            let f = lookup(dxgi, 0).unwrap();
            assert_eq!((f.format, f.bytes), (format, bytes));
        }
    }

    #[test]
    fn packed_dxgi_pixels_keep_red_blue_and_alpha() {
        // Decode according to Vulkan's MSB-first packed layout, not the DXGI name.
        let decode = |format, pixel: u16| match format {
            vk::Format::R5G6B5_UNORM_PACK16 => [pixel >> 11, pixel >> 5 & 63, pixel & 31, 1],
            vk::Format::A1R5G5B5_UNORM_PACK16 => {
                [pixel >> 10 & 31, pixel >> 5 & 31, pixel & 31, pixel >> 15]
            }
            vk::Format::A4R4G4B4_UNORM_PACK16 => {
                [pixel >> 8 & 15, pixel >> 4 & 15, pixel & 15, pixel >> 12]
            }
            _ => panic!("unexpected packed format"),
        };
        for (dxgi, pixel, rgba) in [
            (85, 0xc945, [25, 10, 5, 1]),
            (86, 0xe545, [25, 10, 5, 1]),
            (115, 0xa735, [7, 3, 5, 10]),
        ] {
            let f = lookup(dxgi, 0).unwrap();
            assert_eq!(f.bytes, 2);
            assert_eq!(decode(f.format, pixel), rgba, "DXGI {dxgi}");
        }
    }

    #[test]
    fn x8_alpha_is_one_before_the_requested_swizzle() {
        use vk::ComponentSwizzle as S;
        let requested = vk::ComponentMapping {
            r: S::A,
            g: S::ZERO,
            b: S::R,
            a: S::IDENTITY,
        };
        let m = x8_swizzle(requested);
        assert_eq!([m.r, m.g, m.b, m.a], [S::ONE, S::ZERO, S::R, S::ONE]);
        let m = x8_swizzle(vk::ComponentMapping::default());
        assert_eq!([m.r, m.g, m.b, m.a], [S::R, S::G, S::B, S::ONE]);
        for (dxgi, srgb) in [(88, false), (92, false), (93, true)] {
            let f = lookup(dxgi, 0).unwrap();
            assert_eq!(f.bytes, 4);
            assert_eq!(is_srgb(f.format), srgb);
        }
    }

    #[test]
    fn a8_is_an_r8_image_read_as_alpha() {
        use vk::ComponentSwizzle as S;
        assert_eq!(lookup(65, 0).unwrap().format, vk::Format::R8_UNORM);
        let m = |r, g, b, a| vk::ComponentMapping { r, g, b, a };
        let t = |m: vk::ComponentMapping| [m.r, m.g, m.b, m.a];
        // the default mapping: (0, 0, 0, a)
        assert_eq!(
            t(a8_swizzle(m(S::R, S::G, S::B, S::A))),
            [S::ZERO, S::ZERO, S::ZERO, S::R]
        );
        // alpha broadcast to every channel, and forced constants kept
        assert_eq!(
            t(a8_swizzle(m(S::A, S::A, S::ZERO, S::ONE))),
            [S::R, S::R, S::ZERO, S::ONE]
        );
    }

    #[test]
    fn common_formats() {
        let f = lookup(28, FLAG_RENDER_TARGET).unwrap();
        assert_eq!(f.format, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(f.bytes, 4);
        assert_eq!(
            lookup(39, FLAG_DEPTH_STENCIL).unwrap().format,
            vk::Format::D32_SFLOAT
        );
        assert_eq!(lookup(39, 0).unwrap().format, vk::Format::R32_SFLOAT);
        let bc1 = lookup(71, 0).unwrap();
        assert_eq!(
            (bc1.format, bc1.bytes),
            (vk::Format::BC1_RGBA_UNORM_BLOCK, 8)
        );
        assert!(bc1.compressed);
        assert_eq!(lookup(99, 0).unwrap().format, vk::Format::BC7_SRGB_BLOCK);
    }

    #[test]
    fn vertex_formats() {
        assert_eq!(vertex(2), Some((vk::Format::R32G32B32A32_SFLOAT, 16)));
        assert_eq!(vertex(28), Some((vk::Format::R8G8B8A8_UNORM, 4)));
        assert_eq!(vertex(1), None, "typeless");
        assert_eq!(vertex(71), None);
    }
}
