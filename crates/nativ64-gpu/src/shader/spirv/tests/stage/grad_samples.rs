//! Synthetic gfx1030 samples: every source component is checked in the validated SPIR-V.

use super::*;
use crate::shader::spirv::Host;

// (opcode, compare, offset, clamp, packed gradients). Coarse (_cd) derivatives are separate.
const FORMS: [(&str, bool, bool, bool, bool); 16] = [
    ("image_sample_d", false, false, false, false),
    ("image_sample_d_cl", false, false, true, false),
    ("image_sample_d_o", false, true, false, false),
    ("image_sample_d_cl_o", false, true, true, false),
    ("image_sample_c_d", true, false, false, false),
    ("image_sample_c_d_cl", true, false, true, false),
    ("image_sample_c_d_o", true, true, false, false),
    ("image_sample_c_d_cl_o", true, true, true, false),
    ("image_sample_d_g16", false, false, false, true),
    ("image_sample_d_cl_g16", false, false, true, true),
    ("image_sample_d_o_g16", false, true, false, true),
    ("image_sample_d_cl_o_g16", false, true, true, true),
    ("image_sample_c_d_g16", true, false, false, true),
    ("image_sample_c_d_cl_g16", true, false, true, true),
    ("image_sample_c_d_o_g16", true, true, false, true),
    ("image_sample_c_d_cl_o_g16", true, true, true, true),
];

const DIMS: [(&str, usize, usize); 4] =
    [("1D", 1, 1), ("2D", 2, 2), ("3D", 3, 3), ("2D_ARRAY", 3, 2)];
const NSA: [u8; 10] = [9, 2, 11, 4, 8, 1, 7, 3, 6, 5];

fn sample(
    form: (&str, bool, bool, bool, bool),
    dim: (&str, usize, usize),
    packed: bool,
    nsa: bool,
) -> (String, Vec<u8>) {
    let (name, cmp, offset, clamp, g16) = form;
    let (dim, coords, grads) = dim;
    let grad_words = if g16 { grads.div_ceil(2) } else { grads };
    let body = coords + usize::from(clamp);
    let words = usize::from(cmp)
        + usize::from(offset)
        + 2 * grad_words
        + if packed { body.div_ceil(2) } else { body };
    let regs: Vec<u8> = if nsa {
        NSA[..words].to_vec()
    } else {
        (1..=words as u8).collect()
    };
    let addr = if nsa {
        format!(
            "[{}]",
            regs.iter()
                .map(|r| format!("v{r}"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    } else {
        format!("v[1:{words}]")
    };
    let dst = if cmp {
        "v4"
    } else if packed {
        "v[4:5]"
    } else {
        "v[4:7]"
    };
    let mask = if cmp { 1 } else { 15 };
    (
        format!(
            "{name} {dst}, {addr}, s[0:7], s[12:15] dmask:0x{mask:x} dim:SQ_RSRC_IMG_{dim}{}",
            if packed { " a16 d16" } else { "" }
        ),
        regs,
    )
}

fn program(sample: &str, offset: bool, nsa: bool) -> Vec<&str> {
    let mut lines = TEX_CONST_SAMPLER.to_vec();
    lines.extend(VREGS);
    lines.extend([
        "v_mov_b32 v8, 1.0",
        "v_mov_b32 v9, 1.0",
        "v_mov_b32 v10, 1.0",
        "v_mov_b32 v11, 1.0",
        "v_mov_b32 v12, 1.0",
    ]);
    if offset {
        lines.push(if nsa {
            "v_mov_b32 v9, 0x73e01"
        } else {
            "v_mov_b32 v1, 0x73e01"
        });
    }
    lines.extend([sample, "exp mrt0, v4, v5, v6, v7 done"]);
    lines
}

/// A float component must come from this VGPR, and (for A16/G16) this half of it.
fn address_component(ops: &[(u32, Vec<u32>)], id: u32, reg: u8, half: Option<u32>) {
    let def = |id, opcode| {
        &ops.iter()
            .find(|(op, a)| *op == opcode && a[1] == id)
            .unwrap()
            .1
    };
    let bits = if let Some(half) = half {
        let extract = def(id, 81); // OpCompositeExtract
        assert_eq!(extract[3], half);
        let unpack = def(extract[2], 12); // UnpackHalf2x16
        assert_eq!(unpack[3], 62);
        unpack[4]
    } else {
        def(id, 124)[2] // OpBitcast to float
    };
    let var = def(bits, 61)[2]; // OpLoad
    let name = super::super::super::builder::string_words(&format!("v{reg}"));
    assert!(ops
        .iter()
        .any(|(op, a)| *op == 5 && a[0] == var && a[1..] == name));
}

fn address_vector(ops: &[(u32, Vec<u32>)], id: u32, regs: &[u8], count: usize, packed: bool) {
    let components = if count == 1 {
        vec![id]
    } else {
        let construct = &ops
            .iter()
            .find(|(op, a)| *op == 80 && a[1] == id)
            .unwrap()
            .1;
        assert_eq!(construct.len(), 2 + count);
        construct[2..].to_vec()
    };
    for (k, component) in components.into_iter().enumerate() {
        address_component(
            ops,
            component,
            regs[if packed { k / 2 } else { k }],
            packed.then_some((k % 2) as u32),
        );
    }
}

#[test]
fn fine_gradient_sample_family_preserves_all_address_operands() {
    for form @ (_, cmp, offset, clamp, g16) in FORMS {
        for dim @ (dimension, coords, grads) in DIMS {
            if (cmp && dimension == "3D") || (!clamp && dimension != "2D") {
                continue;
            }
            for packed in [false, true] {
                for nsa in [false, true] {
                    if nsa && (!clamp || dimension != "2D") {
                        continue;
                    }
                    let (line, regs) = sample(form, dim, packed, nsa);
                    let bytes = encoding(&line);
                    let decoded = gfx10::decode(&bytes, 0).unwrap();
                    assert_eq!(gfx10::disasm_instr(&decoded), line);
                    assert_eq!(usize::from(decoded.img.naddr), regs.len());
                    let t = translate_full(&ps_tables(&program(&line, offset, nsa)), None);
                    let ops = insts(&t.words);
                    let opcode = if cmp {
                        OP_SAMPLE_DREF_EXPLICIT
                    } else {
                        OP_SAMPLE_EXPLICIT
                    };
                    let samples: Vec<_> = ops.iter().filter(|(op, _)| *op == opcode).collect();
                    assert_eq!(samples.len(), 1, "{line}");
                    assert_eq!(count_op(&t.words, OP_SAMPLE_IMPLICIT), 0);
                    assert_eq!(t.samplers[0].depth, cmp);
                    let args = &samples[0].1;
                    let mask_at = 4 + usize::from(cmp);
                    assert_eq!(
                        args[mask_at],
                        4 | if offset { 8 } else { 0 } | if clamp { 128 } else { 0 },
                        "{line}"
                    );
                    assert_eq!(
                        args.len(),
                        mask_at + 3 + usize::from(offset) + usize::from(clamp)
                    );
                    let prefix = usize::from(offset) + usize::from(cmp);
                    let grad_words = if g16 { grads.div_ceil(2) } else { grads };
                    address_vector(&ops, args[mask_at + 1], &regs[prefix..], grads, g16);
                    address_vector(
                        &ops,
                        args[mask_at + 2],
                        &regs[prefix + grad_words..],
                        grads,
                        g16,
                    );
                    let body = &regs[prefix + 2 * grad_words..];
                    address_vector(&ops, args[3], body, coords, packed);
                    if cmp {
                        address_component(&ops, args[4], regs[usize::from(offset)], None);
                    }
                    if clamp {
                        address_component(
                            &ops,
                            *args.last().unwrap(),
                            body[if packed { coords / 2 } else { coords }],
                            packed.then_some((coords % 2) as u32),
                        );
                    }
                    if offset {
                        let id = args[mask_at + 3];
                        let ids = if grads == 1 {
                            vec![id]
                        } else {
                            ops.iter()
                                .find(|(op, a)| *op == 44 && a[1] == id)
                                .unwrap()
                                .1[2..]
                                .to_vec()
                        };
                        assert_eq!(ids.len(), grads); // array layer is never an offset component
                        for (id, value) in ids.into_iter().zip([1, -2i32, 7]) {
                            assert!(ops
                                .iter()
                                .any(|(op, a)| *op == 43 && a[1] == id && a[2] == value as u32));
                        }
                    }
                    let caps = ops
                        .iter()
                        .filter(|(op, a)| *op == 17 && a[0] == spirv::Capability::MinLod as u32)
                        .count();
                    assert_eq!(caps, usize::from(clamp), "{line}");
                    assert_eq!(
                        glsl_ops(&t.words, 58),
                        if packed {
                            if cmp {
                                1
                            } else {
                                2
                            }
                        } else {
                            0
                        }
                    );
                }
            }
        }
    }
}

#[test]
fn gradient_clamps_use_loaded_comparison_samplers_and_one_capability() {
    let pre = [
        "s_mov_b32 s9, 0",
        "s_load_dwordx8 s[0:7], s[8:9], 0x20",
        "s_load_dwordx4 s[12:15], s[8:9], 0x40",
    ];
    for form @ (_, cmp, offset, clamp, _) in FORMS {
        if !clamp {
            continue;
        }
        let (line, _) = sample(form, DIMS[1], false, false);
        let body = program(&line, offset, false);
        let mut lines = pre.to_vec();
        lines.extend_from_slice(&body[TEX_CONST_SAMPLER.len()..body.len() - 1]);
        lines.extend([line.as_str(), "exp mrt0, v4, v5, v6, v7 done"]);
        let t = translate_full(&ps_tables(&lines), None);
        assert!(t.samplers.is_empty());
        assert_eq!(count(&t.words, BINDING, &[if cmp { 4 } else { 2 }]), 1);
        assert_eq!(
            insts(&t.words)
                .iter()
                .filter(|(op, a)| *op == 17 && a[0] == spirv::Capability::MinLod as u32)
                .count(),
            1
        );
    }
}

#[test]
fn gradient_clamps_require_min_lod_but_no_implicit_derivative_support() {
    let host = Host {
        resource_min_lod: false,
        compute_derivatives: None,
        ..Host::default()
    };
    for form @ (name, _, offset, clamp, _) in FORMS {
        let (line, _) = sample(form, DIMS[1], false, false);
        let mut lines = program(&line, offset, false);
        lines.pop(); // explicit gradients work in a one-lane compute workgroup
        let mut spec = CsSpec::new(10 << 1, [1, 1, 1]);
        spec.table = Some(8);
        let p = cs_blob(&lines, &spec);
        let result = io::translate_stage_on(&p, &[], None, 64, host);
        if clamp {
            assert!(
                matches!(result, Err(io::StageError::Spirv(SpirvError::Unsupported(u)))
                if u.chunk == 9 && u.op == format!("{name} requires shaderResourceMinLod"))
            );
            let t = io::translate_stage_on(
                &p,
                &[],
                None,
                64,
                Host {
                    resource_min_lod: true,
                    ..host
                },
            )
            .unwrap();
            validate(&t.words);
        } else {
            validate(&result.unwrap().words);
        }
    }
}

#[test]
fn unsupported_gradient_sample_operands_stay_refused_by_name() {
    for form @ (name, cmp, offset, clamp, _) in FORMS {
        if !clamp {
            continue;
        }
        let (cube, _) = sample(form, ("CUBE", 3, 2), false, false);
        let mut cases = vec![(cube, "dimension 3")];
        if cmp {
            let (line, _) = sample(form, DIMS[2], false, false);
            cases.push((line, "dimension 2"));
            let (line, _) = sample(form, DIMS[1], false, false);
            cases.push((
                line.replace("v4,", "v[4:5],")
                    .replace("dmask:0x1", "dmask:0x3"),
                "dmask 0x3",
            ));
        }
        let (line, _) = sample(form, DIMS[1], false, false);
        for flag in ["tfe", "lwe", "unorm"] {
            let flagged = if flag == "tfe" {
                if cmp {
                    line.replace("v4,", "v[4:5],")
                } else {
                    line.replace("v[4:7],", "v[4:8],")
                }
            } else {
                line.clone()
            };
            cases.push((format!("{flagged} {flag}"), "tfe, lwe or unorm"));
        }
        for (line, reason) in cases {
            let (chunk, refusal) = refused(&ps_tables(&program(&line, offset, false)));
            assert_eq!(chunk, 9);
            assert!(
                refusal.contains(name) && refusal.contains(reason),
                "{line}: {refusal}"
            );
        }
        if offset {
            for (mov, reason) in [
                ("v_mov_b32 v1, s8", "nonconstant texel offset"),
                ("v_mov_b32 v1, 8", "outside -8..7"),
            ] {
                let mut lines = program(&line, false, false);
                lines.insert(lines.len() - 2, mov);
                let (chunk, refusal) = refused(&ps_tables(&lines));
                assert_eq!(chunk, 9);
                assert!(
                    refusal.contains(name) && refusal.contains(reason),
                    "{refusal}"
                );
            }
        }
    }
    for line in [
        "image_sample_cl v[4:7], v[1:3], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
        "image_sample_cd_cl_g16 v[4:7], v[1:5], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
        "image_sample_d_cl v[4:7], v[1:5], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_1D_ARRAY",
    ] {
        let (chunk, refusal) = refused(&ps_tables(&program(line, false, false)));
        assert_eq!(chunk, 9);
        assert!(
            refusal.contains(line.split_whitespace().next().unwrap()),
            "{refusal}"
        );
    }
}
