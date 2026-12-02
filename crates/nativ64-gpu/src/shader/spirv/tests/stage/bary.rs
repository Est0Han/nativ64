//! Synthetic programs assembled with llvm-mc -mcpu=gfx1030; no captured shaders.
use super::*;
use crate::shader::spirv::Host;
use spirv::{Capability, Decoration, GlslStd450Op as GL, Op};

const OFFSET: [&str; 14] = [
    "v_mov_b32_dpp v4, v0 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf",
    "v_mov_b32_dpp v6, v0 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf",
    "v_sub_f32 v6, v6, v4",
    "v_mov_b32_dpp v7, v0 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf",
    "v_sub_f32 v7, v7, v4",
    "v_fma_f32 v6, v6, 0.25, v0",
    "v_fma_f32 v4, v7, -0.5, v6",
    "v_mov_b32_dpp v5, v1 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf",
    "v_mov_b32_dpp v6, v1 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf",
    "v_sub_f32 v6, v6, v5",
    "v_mov_b32_dpp v7, v1 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf",
    "v_sub_f32 v7, v7, v5",
    "v_fma_f32 v6, v6, 0.25, v1",
    "v_fma_f32 v5, v7, -0.5, v6",
];
const PAIR: [&str; 3] = [
    "v_interp_p1_f32 v2, v4, attr0.x",
    "v_interp_p2_f32 v2, v5, attr0.x",
    "exp mrt0, v2, v2, v2, v2 done",
];

fn pixel(spi: u32, lines: &[&str]) -> ParsedShader {
    pixel_attr(spi, lines, 0, |_| {})
}

fn pixel_attr(spi: u32, lines: &[&str], flags: u8, tweak: impl FnOnce(&mut [u8])) -> ParsedShader {
    let mut setup = vec!["s_mov_b32 m0, s10"];
    setup.extend_from_slice(lines);
    ps_blob_attr0(spi, &setup, flags, tweak)
}

fn host(bary: bool) -> Host {
    Host {
        fragment_barycentric: bary,
        ..Host::default()
    }
}

fn on(ps: &ParsedShader, link: Option<&Link>, bary: bool) -> Result<Vec<u32>, io::StageError> {
    io::translate_stage_on(ps, &[], link, 64, host(bary)).map(|t| {
        validate(&t.words);
        t.words
    })
}

fn ext(w: &[u32], op: GL) -> usize {
    insts(w)
        .iter()
        .filter(|(o, args)| *o == Op::ExtInst as u32 && args[3] == op as u32)
        .count()
}

fn capability(w: &[u32], c: Capability) -> bool {
    insts(w)
        .iter()
        .any(|(op, args)| *op == Op::Capability as u32 && args == &[c as u32])
}

fn missing(ps: &ParsedShader) {
    assert!(
        matches!(on(ps, None, false), Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
        if u.op == "computed interpolation requires fragmentShaderBarycentric (VK_KHR_fragment_shader_barycentric)")
    );
}

#[test]
fn bary_offsets_recover_exact_literals_without_optional_features() {
    for form in 0..3 {
        let mut lines = OFFSET.to_vec();
        if form == 1 {
            // Same affine expression, separately rounded multiplies and adds.
            lines.splice(
                12..14,
                [
                    "v_mul_f32 v6, 0.25, v6",
                    "v_add_f32 v6, v6, v1",
                    "v_mul_f32 v7, -0.5, v7",
                    "v_add_f32 v5, v7, v6",
                ],
            );
            lines.splice(
                5..7,
                [
                    "v_mul_f32 v6, 0.25, v6",
                    "v_add_f32 v6, v6, v0",
                    "v_mul_f32 v7, -0.5, v7",
                    "v_add_f32 v4, v7, v6",
                ],
            );
        }
        if form == 2 {
            lines.splice(
                12..14,
                [
                    "v_mov_b32 v5, v1",
                    "v_fmac_f32 v5, 0.25, v6",
                    "v_fmac_f32 v5, -0.5, v7",
                ],
            );
            lines.splice(
                5..7,
                [
                    "v_mov_b32 v4, v0",
                    "v_fmac_f32 v4, 0.25, v6",
                    "v_fmac_f32 v4, -0.5, v7",
                ],
            );
        }
        lines.extend(PAIR);
        let ps = pixel(0x20, &lines);
        let w = on(&ps, None, false).unwrap();
        assert_eq!(ext(&w, GL::InterpolateAtOffset), 1);
        assert!(capability(&w, Capability::InterpolationFunction));
        assert!(!capability(&w, Capability::FragmentBarycentricKHR));
        assert_eq!(count(&w, NO_PERSPECTIVE, &[]), 1);
        assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 0);
        let all = insts(&w);
        let query = all
            .iter()
            .find(|(op, o)| *op == 12 && o[3] == GL::InterpolateAtOffset as u32)
            .unwrap();
        let xy = all
            .iter()
            .find(|(op, o)| *op == 80 && o[1] == query.1[5])
            .unwrap();
        let literal = |id| {
            all.iter()
                .find(|(op, o)| *op == 43 && o[1] == id)
                .unwrap()
                .1[2]
        };
        assert_eq!(
            [literal(xy.1[2]), literal(xy.1[3])],
            [0.25f32.to_bits(), (-0.5f32).to_bits()]
        );
    }
}

#[test]
fn bary_perspective_offsets_mismatches_and_out_of_range_use_vertex_math() {
    for (spi, replacement) in [
        (2, OFFSET[13]),
        (0x20, "v_fma_f32 v5, v7, 0.25, v6"),
        (0x20, "v_fma_f32 v5, v7, 1.0, v6"),
    ] {
        let mut lines = OFFSET.to_vec();
        lines[13] = replacement;
        lines.extend(PAIR);
        let ps = pixel(spi, &lines);
        missing(&ps);
        let w = on(&ps, None, true).unwrap();
        assert_eq!(ext(&w, GL::InterpolateAtOffset), 0);
        assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 1);
        assert_eq!(ext(&w, GL::Fma), 6); // four coordinate FMAs, p1 and p2
    }
}

#[test]
fn bary_general_coordinates_execute_both_passes_in_order() {
    for (compute_i, compute_j) in [(true, false), (false, true), (true, true)] {
        let mut lines = Vec::new();
        if compute_i {
            lines.push("v_add_f32 v4, 0.25, v0");
        }
        if compute_j {
            lines.push("v_mul_f32 v5, 0.5, v1");
        }
        lines.extend([
            if compute_i { PAIR[0] } else { PS_CODE[1] },
            if compute_j { PAIR[1] } else { PS_CODE[2] },
            PAIR[2],
        ]);
        let ps = pixel(2, &lines);
        missing(&ps);
        let w = on(&ps, None, true).unwrap();
        assert_eq!(ext(&w, GL::Fma), 2);
        assert_eq!(count(&w, Decoration::NoContraction as u32, &[]), 2);
        let inputs = [
            (
                0,
                vec![2.0f32.to_bits(); 4]
                    .into_iter()
                    .chain(vec![8.0f32.to_bits(); 4])
                    .chain(vec![(-4.0f32).to_bits(); 4])
                    .collect(),
            ),
            (
                0x8000_0000 | spirv::BuiltIn::BaryCoordKHR as u32,
                vec![0.2f32.to_bits(), 0.3f32.to_bits(), 0.5f32.to_bits()],
            ),
        ]
        .into_iter()
        .collect();
        let result = execute_half_stage(&w, &inputs);
        let i = if compute_i { 0.3f32 + 0.25 } else { 0.3 };
        let j = if compute_j { 0.5f32 * 0.5 } else { 0.5 };
        let expected = (-6.0f32).mul_add(j, 6.0f32.mul_add(i, 2.0));
        assert_eq!(result[&0], vec![expected.to_bits(); 4]);
    }
}

#[test]
fn bary_accumulators_read_the_original_entry_weight() {
    let ps = pixel(
        2,
        &["v_fmac_f32 v0, 0.5, v1", PS_CODE[1], PS_CODE[2], PAIR[2]],
    );
    missing(&ps);
    let w = on(&ps, None, true).unwrap();
    let inputs = [
        (
            0,
            [2.0f32, 8.0, -4.0]
                .into_iter()
                .flat_map(|x| [x.to_bits(); 4])
                .collect(),
        ),
        (
            0x8000_0000 | spirv::BuiltIn::BaryCoordKHR as u32,
            vec![0.2f32.to_bits(), 0.3f32.to_bits(), 0.5f32.to_bits()],
        ),
    ]
    .into_iter()
    .collect();
    let out = execute_half_stage(&w, &inputs);
    let i = 0.5f32.mul_add(0.5, 0.3);
    assert_eq!(
        out[&0],
        vec![(-6.0f32).mul_add(0.5, 6.0f32.mul_add(i, 2.0)).to_bits(); 4]
    );

    let ps = pixel(
        2,
        &[
            "v_fmac_f32 v4, 0.5, v1",
            "v_mov_b32 v5, v1",
            PAIR[0],
            PAIR[1],
            PAIR[2],
        ],
    );
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "computed interpolation has an undefined accumulator")
    );
}

#[test]
fn bary_observable_offset_coordinates_keep_the_original_arithmetic() {
    let mut lines = OFFSET.to_vec();
    lines.extend([PAIR[0], PAIR[1], "exp mrt0, v2, v3, v4, v5 done"]);
    // v3 is defined separately; the offset coordinates themselves are observable too.
    lines.insert(0, "v_mov_b32 v3, 0.5");
    let ps = pixel(0x20, &lines);
    missing(&ps);
    let w = on(&ps, None, true).unwrap();
    assert_eq!(ext(&w, GL::InterpolateAtOffset), 0);
    assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 1);
}

#[test]
fn bary_half_partial_sums_use_the_explicit_addend_and_keep_the_other_half() {
    use super::super::super::alu::f32_to_f16_rte;
    for lv in [false, true] {
        for destination_high in [false, true] {
            let (vs, _) = half_pair(false, true, false, false);
            let p1 = if lv {
                "v_interp_p1lv_f16 v3, v4, attr0.x, v2"
            } else {
                "v_interp_p1ll_f16 v3, v4, attr0.x"
            };
            let lines = [
                "v_add_f32 v4, 0.25, v0",
                "v_mul_f32 v5, 0.5, v1",
                "v_mov_b32 v2, 0.5",
                p1,
                "v_interp_p2_f16 v3, v5, attr0.x, v3",
                "exp mrt0, v3, v3, v3, v3 done",
            ];
            let p2_at = CODE_AT
                + gfx10::ENTRY
                + 4
                + lines[..4].iter().map(|l| encoding(l).len()).sum::<usize>();
            let ps = pixel_attr(2, &lines, 0x18, |p| {
                p[PS_AT + STAGE + 0x24 + 5] = 2;
                if destination_high {
                    // Same destination selector as the existing gfx1013 half fixture.
                    p[p2_at + 1] |= 0x40;
                }
            });
            let link = io::link(&vs, &ps);
            let w = on(&ps, Some(&link), true).unwrap();
            let inputs = [
                (
                    0,
                    [2.0f32, 8.0, -4.0]
                        .into_iter()
                        .flat_map(|x| [x.to_bits(); 4])
                        .collect(),
                ),
                (
                    0x8000_0000 | spirv::BuiltIn::BaryCoordKHR as u32,
                    vec![0.2f32.to_bits(), 0.3f32.to_bits(), 0.5f32.to_bits()],
                ),
            ]
            .into_iter()
            .collect();
            let out = execute_half_stage(&w, &inputs);
            // 0.5f32's low half is zero: p1lv must use that supplied P0, not vertex 0.
            let partial = 6.0f32.mul_add(0.3f32 + 0.25, if lv { 0.0 } else { 2.0 });
            let half = f32_to_f16_rte((-6.0f32).mul_add(0.25, partial).to_bits());
            let expected = if destination_high {
                partial.to_bits() & 0xffff | half << 16
            } else {
                partial.to_bits() & 0xffff_0000 | half
            };
            assert_eq!(out[&0], vec![expected; 4]);
        }
    }
}

#[test]
fn bary_centroid_and_sample_choices_share_one_builtin() {
    for spi in [0x6, 0x3, 0x60, 0x30] {
        let lines = [
            "v_cndmask_b32_e64 v4, v0, v2, s8",
            "v_cndmask_b32_e64 v5, v1, v3, s8",
            PAIR[0],
            PAIR[1],
            PAIR[2],
        ];
        let ps = pixel(spi, &lines);
        missing(&ps);
        let w = on(&ps, None, true).unwrap();
        let builtin = if spi >= 0x10 {
            spirv::BuiltIn::BaryCoordNoPerspKHR
        } else {
            spirv::BuiltIn::BaryCoordKHR
        };
        assert_eq!(count(&w, BUILT_IN, &[builtin as u32]), 1);
        assert_eq!(ext(&w, GL::InterpolateAtCentroid) > 0, spi & 0x44 != 0);
        assert_eq!(ext(&w, GL::InterpolateAtSample) > 0, spi & 0x11 != 0);
    }
}

#[test]
fn bary_entry_and_computed_reads_share_the_linked_vertex_array() {
    let ps = pixel(
        2,
        &[
            "v_add_f32 v4, 0.25, v0",
            "v_mov_b32 v5, v1",
            PAIR[0],
            PAIR[1],
            "v_interp_p1_f32 v6, v0, attr0.x",
            "v_interp_p2_f32 v6, v1, attr0.x",
            "exp mrt0, v2, v6, v2, v6 done",
        ],
    );
    let link = io::link(&vs_blob(), &ps);
    let w = on(&ps, Some(&link), true).unwrap();
    assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 1);
    assert_eq!(count(&w, LOCATION, &[0]), 2); // one input, one output
    assert_eq!(ext(&w, GL::Fma), 4);
}

#[test]
fn bary_half_computed_coordinates_preserve_packing_and_locations() {
    for offset in [false, true] {
        for packed in [false, true] {
            for high in [false, true] {
                if high && !packed {
                    continue;
                }
                let (vs, _) = half_pair(false, packed, false, false);
                let mut lines = if offset {
                    OFFSET.to_vec()
                } else {
                    vec!["v_add_f32 v4, 0.25, v0", "v_mul_f32 v5, 0.5, v1"]
                };
                lines.extend([
                    "v_interp_p1ll_f16 v3, v4, attr0.x",
                    "v_interp_p2_f16 v3, v5, attr0.x, v3",
                    "exp mrt0, v3, v3, v3, v3 done",
                ]);
                let start = CODE_AT
                    + gfx10::ENTRY
                    + 4
                    + lines[..lines.len() - 3]
                        .iter()
                        .map(|l| encoding(l).len())
                        .sum::<usize>();
                let ps = pixel_attr(
                    if offset { 0x20 } else { 2 },
                    &lines,
                    if packed { 0x18 } else { 8 },
                    |p| {
                        p[PS_AT + STAGE + 0x24 + 5] = if packed { 2 } else { 1 };
                        if high {
                            p[start + 5] |= 1;
                            p[start + 8 + 5] |= 1;
                        }
                    },
                );
                let link = io::link(&vs, &ps);
                assert!(
                    matches!(on(&ps, Some(&link), false), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op.contains("fragmentShaderBarycentric"))
                );
                let w = on(&ps, Some(&link), true).unwrap();
                assert_eq!(ext(&w, GL::InterpolateAtOffset), 0);
                assert_eq!(count(&w, Decoration::PerVertexKHR as u32, &[]), 1);
                assert!(insts(&w).iter().any(|(op, _)| *op == Op::FConvert as u32));
                let expected_loc = if high {
                    match link.halves[&0] {
                        io::HalfInput::Interpolated { high: Some(loc) } => loc,
                        _ => panic!(),
                    }
                } else {
                    0
                };
                assert!(decorations(&w)
                    .iter()
                    .any(|(_, d, args)| *d == LOCATION && args == &[expected_loc]));
            }
        }
    }
}

#[test]
fn bary_unproven_modifiers_and_pull_model_are_refused_precisely() {
    let ps = pixel(
        2,
        &[
            "v_cvt_f16_f32 v4, v0",
            "v_mov_b32 v5, v1",
            PAIR[0],
            PAIR[1],
            PAIR[2],
        ],
    );
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "computed interpolation has undefined preserved coordinate bits")
    );
    let ps = pixel(
        2,
        &[
            "v_add_f32 v4, 0.25, v0",
            "v_mov_b32 v5, v1",
            "v_interp_p1_f32_e64 v2, -v4, attr0.x",
            PAIR[1],
            PAIR[2],
        ],
    );
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "f32 interpolation with source, clamp or output modifiers")
    );
    let ps = pixel(8, &[PS_CODE[1], PS_CODE[2], PAIR[2]]);
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op.contains("pull model"))
    );
    let ps = pixel(
        3,
        &[
            "v_cndmask_b32_e64 v4, v0, v2, s8",
            "v_cndmask_b32_e64 v5, v1, v3, s8",
            PAIR[0],
            PAIR[1],
            PAIR[2],
        ],
    );
    let limited = Host {
        sample_rate_shading: false,
        ..Host::default()
    };
    assert!(
        matches!(io::translate_stage_on(&ps, &[], None, 64, limited), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "sample barycentric coordinates require sampleRateShading")
    );
    let mut lines = OFFSET.to_vec();
    lines.extend(PAIR);
    let ps = pixel_attr(0x20, &lines, 1, |_| {});
    assert!(
        matches!(on(&ps, None, true), Err(io::StageError::Spirv(SpirvError::Unsupported(u))) if u.op == "computed interpolation of a flat/raw-half attribute lacks proven parameter deltas")
    );
}
