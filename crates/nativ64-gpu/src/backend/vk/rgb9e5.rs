//! R9G9B9E5_SHAREDEXP (DXGI 67) targets. The title renders to and writes such textures, which
//! Vulkan does not require of `E5B9G9R9` (and the devices we run on refuse), so a resource of
//! this format with the render target or unordered access flag is held as R16G16B16A16_SFLOAT:
//! every 9e5 value is exact in half floats. The packed form exists only where the title's memory
//! meets the image (upload, copies from and to buffers): converted there on the CPU. Sampled-only
//! resources keep the packed format. See `docs/gpu.md`.

/// `DXGI_FORMAT_R9G9B9E5_SHAREDEXP`.
pub const DXGI: u32 = 67;

/// The largest value a 9e5 component holds: 511 / 512 * 2^16.
const MAX: f32 = 65408.0;

/// The three values of a packed texel (red in the low 9 bits, the exponent in the top 5).
pub fn unpack(v: u32) -> [f32; 3] {
    // 2^(e - 15 - 9), a normal f32 for every e in 0..32
    let scale = f32::from_bits(((v >> 27) + 127 - 24) << 23);
    [0, 9, 18].map(|s| (v >> s & 511) as f32 * scale)
}

/// The packed texel nearest to `rgb`, by the Vulkan conversion rule: negative values and NaN
/// become 0, values above the maximum the maximum; the largest component picks the exponent.
pub fn pack(rgb: [f32; 3]) -> u32 {
    let c = rgb.map(|v| if v > 0.0 { v.min(MAX) } else { 0.0 });
    let top = c[0].max(c[1]).max(c[2]);
    // floor(log2(top)) from the exponent bits (zero and denormals end at the lower bound)
    let log = (top.to_bits() >> 23) as i32 - 127;
    let mut e = log.max(-16) + 16;
    let scale = |e: i32| f32::from_bits(((e + 127 - 24) as u32) << 23);
    if (top / scale(e) + 0.5) as u32 == 512 {
        e += 1;
    }
    let m = c.map(|v| (v / scale(e) + 0.5) as u32);
    m[0] | m[1] << 9 | m[2] << 18 | (e as u32) << 27
}

/// `rgb` as a 9e5 texel holds it: what a clear of such a target writes.
pub fn quantize(rgb: [f32; 3]) -> [f32; 3] {
    unpack(pack(rgb))
}

/// The half float of `v`, a value `unpack` returns (non-negative, exact in half floats).
fn half(v: f32) -> u16 {
    if v < f32::from_bits((127 - 14) << 23) {
        // denormal: a multiple of 2^-24
        (v * (1u32 << 24) as f32) as u16
    } else {
        ((v.to_bits() >> 13) - ((127 - 15) << 10)) as u16
    }
}

/// The value of half float `h`.
fn float(h: u16) -> f32 {
    let (e, m) = (u32::from(h >> 10 & 31), u32::from(h & 1023));
    let v = match e {
        0 => m as f32 / (1u32 << 24) as f32,
        31 => f32::from_bits(0x7f80_0000 | m << 13),
        _ => f32::from_bits((e + 127 - 15) << 23 | m << 13),
    };
    if h & 0x8000 != 0 {
        -v
    } else {
        v
    }
}

/// Packed texels (4 bytes each) to the image's (8 bytes each, alpha one).
pub fn expand(packed: &[u8], texels: &mut [u8]) {
    let texels = texels.as_chunks_mut::<8>().0;
    for (p, t) in packed.as_chunks::<4>().0.iter().zip(texels) {
        let [r, g, b] = unpack(u32::from_le_bytes(*p)).map(half);
        for (i, h) in [r, g, b, 0x3c00].into_iter().enumerate() {
            t[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
}

/// The image's texels (8 bytes each, alpha dropped) to packed ones (4 bytes each).
pub fn compress(texels: &[u8], packed: &mut [u8]) {
    let packed = packed.as_chunks_mut::<4>().0;
    for (t, p) in texels.as_chunks::<8>().0.iter().zip(packed) {
        let rgb = [0, 2, 4].map(|i| float(u16::from_le_bytes([t[i], t[i + 1]])));
        *p = pack(rgb).to_le_bytes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_texels() {
        // mantissa 256 with exponent 16 is 1.0
        assert_eq!(pack([1.0, 0.0, 0.5]), 256 | 128 << 18 | 16 << 27);
        assert_eq!(unpack(256 | 128 << 18 | 16 << 27), [1.0, 0.0, 0.5]);
        assert_eq!(pack([0.0; 3]), 0);
        assert_eq!(pack([-1.0, f32::NAN, -0.0]), 0);
        assert_eq!(unpack(pack([1e9, f32::INFINITY, 1.0]))[..2], [MAX, MAX]);
        // 511.75 / 512 rounds up into the next exponent
        assert_eq!(unpack(pack([511.75 / 512.0, 0.0, 0.0]))[0], 1.0);
    }

    #[test]
    fn quantize_rounds_to_what_a_texel_holds() {
        // 0.1 against a largest component of 1.0: a multiple of 2^-8
        let q = quantize([1.0, 0.1, -3.0]);
        assert_eq!(q, [1.0, 26.0 / 256.0, 0.0]);
        assert_ne!(q[1], 0.1);
        // a value a texel holds is unchanged, and quantizing twice changes nothing
        assert_eq!(quantize([4.0, 0.25, 8.0]), [4.0, 0.25, 8.0]);
        assert_eq!(quantize(q), q);
    }

    #[test]
    fn every_packed_value_survives_half_floats() {
        for e in 0..32u32 {
            for m in 0..512u32 {
                let v = unpack(m | m << 9 | 511 << 18 | e << 27);
                let mut texel = [0u8; 8];
                expand(
                    &(m | m << 9 | 511 << 18 | e << 27).to_le_bytes(),
                    &mut texel,
                );
                for (i, &want) in v.iter().enumerate() {
                    let h = u16::from_le_bytes([texel[2 * i], texel[2 * i + 1]]);
                    assert_eq!(float(h), want, "e {e} m {m} channel {i}");
                }
                let mut back = [0u8; 4];
                compress(&texel, &mut back);
                assert_eq!(unpack(u32::from_le_bytes(back)), v, "e {e} m {m}");
            }
        }
    }
}
