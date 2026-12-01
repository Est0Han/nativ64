use super::*;

/// A finite half as `(negative, integer significand, power of two)`, decoded from its bits
/// alone so that the oracles do not depend on the conversions under test.
fn half_parts(h: u32) -> (bool, i128, i32) {
    let (exp, frac) = ((h >> 10 & 0x1f) as i32, i128::from(h & 0x3ff));
    let (m, e) = if exp == 0 {
        (frac, -24)
    } else {
        (frac | 0x400, exp - 25)
    };
    (h & 0x8000 != 0, m, e)
}

/// The finite half `h` in f64 (exact: 11 significand bits).
fn half(h: u32) -> f64 {
    let (negative, m, e) = half_parts(h);
    let x = m as f64 * 2f64.powi(e);
    if negative {
        -x
    } else {
        x
    }
}

/// The positive half `h` (up to 0x7c00, read as 2^16) in units of 2^-48, exactly.
fn half_units(h: u32) -> i128 {
    let (_, m, e) = half_parts(h);
    m << (e + 48)
}

/// Exact oracle for `a * b + c` on finite halves, rounded once in guest mode `rm` (0 nearest
/// even, 1 towards +inf, 2 towards -inf, 3 towards zero). Every term is an integer number of
/// 2^-48 (the smallest product exponent), so the sum is exact in i128 whatever the exponent gap.
fn fma_exact(a: u32, b: u32, c: u32, rm: u32) -> u32 {
    let (na, ma, ea) = half_parts(a);
    let (nb, mb, eb) = half_parts(b);
    let (nc, mc, ec) = half_parts(c);
    let signed = |negative: bool, x: i128| if negative { -x } else { x };
    let product = signed(na != nb, (ma * mb) << (ea + eb + 48));
    let sum = product + signed(nc, mc << (ec + 48));
    if sum == 0 {
        // An exact zero: the common sign of two zero terms, else +0 (-0 towards -inf).
        let negative = if (na != nb) == nc { nc } else { rm == 2 };
        return if negative { 0x8000 } else { 0 };
    }
    let sign = if sum < 0 { 0x8000 } else { 0 };
    let x = sum.abs();
    // The largest finite half code at or below x; its successor 0x7c00 stands for 2^16, the
    // first value past the finite range, so overflow rounds like any other step.
    let (mut lo, mut end) = (0u32, 0x7c00u32);
    while lo + 1 < end {
        let mid = (lo + end) / 2;
        if half_units(mid) <= x {
            lo = mid;
        } else {
            end = mid;
        }
    }
    let exact = half_units(lo);
    let increment = x > exact
        && match rm {
            0 => {
                let twice = 2 * x;
                let mid = exact + half_units(lo + 1);
                twice > mid || (twice == mid && lo & 1 != 0)
            }
            1 => sign == 0,
            2 => sign != 0,
            3 => false,
            _ => unreachable!(),
        };
    sign | (lo + u32::from(increment))
}

// Independent numerical oracle: binary search the positive half lattice in f64.
// This never rounds the expression to f32 before deciding the half result.
fn round(x: f64, rm: u32) -> u32 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    if x.is_nan() {
        return sign | 0x7e00;
    }
    if x.is_infinite() {
        return sign | 0x7c00;
    }
    let x = x.abs();
    let mut lo = 0;
    let mut end = 0x7c00;
    while lo + 1 < end {
        let mid = (lo + end) / 2;
        if half(mid) <= x {
            lo = mid;
        } else {
            end = mid;
        }
    }
    let exact = half(lo);
    let midpoint = if lo == 0x7bff {
        65520.0
    } else {
        (exact + half(lo + 1)) / 2.0
    };
    let increment = match rm {
        0 => x > midpoint || (x == midpoint && lo & 1 != 0),
        1 => sign == 0 && x > exact,
        2 => sign != 0 && x > exact,
        3 => false,
        _ => unreachable!(),
    };
    sign | (lo + u32::from(increment))
}

#[test]
fn half_fma_rounds_once_and_preserves_the_other_word() {
    check(
        &["v_fma_f16 v3, v0, v1, v2"],
        &[
            // Negative/positive tiny addends break a tie lost by f32 FMA then half rounding.
            (
                &[(V0, 0x3e00), (V1, 0x3c01), (V2, 0x8001), (V3, 0xa5a5_cafe)],
                &[(V3, 0xa5a5_3e01)],
            ),
            (
                &[(V0, 0x3e00), (V1, 0x3c03), (V2, 0x0001), (V3, 0xa5a5_cafe)],
                &[(V3, 0xa5a5_3e05)],
            ),
            (&[(V0, 0x7bff), (V1, 0x4000), (V2, 0xfbff)], &[(V3, 0x7bff)]),
            (&[(V0, 0x0001), (V1, 0x3800), (V2, 0x0001)], &[(V3, 0x0002)]),
        ],
    );
    check(
        &["v_fma_f16 v3, v0, v1, v2 op_sel:[1,0,1,1]"],
        &[(
            &[
                (V0, 0x3e00_7777),
                (V1, 0xeeee_3c01),
                (V2, 0x8001_7777),
                (V3, 0xa5a5_cafe),
            ],
            &[(V3, 0x3e01_cafe)],
        )],
    );
    check(
        &["v_pk_fma_f16 v3, v0, v1, v2"],
        &[(
            &[(V0, 0x3e00_3e00), (V1, 0x3c03_3c01), (V2, 0x0001_8001)],
            &[(V3, 0x3e05_3e01)],
        )],
    );
    check(
        &["v_pk_fmac_f16 v3, v0, v1"],
        &[(
            &[(V0, 0x3e00_3e00), (V1, 0x3c03_3c01), (V3, 0x0001_8001)],
            &[(V3, 0x3e05_3e01)],
        )],
    );
}

#[test]
fn half_arithmetic_obeys_dynamic_mode_and_sdwa() {
    for (mode, positive, negative) in [
        (0, 0x3c00, 0xbc00),
        (1, 0x3c01, 0xbc00),
        (2, 0x3c00, 0xbc01),
        (3, 0x3c00, 0xbc00),
    ] {
        check(
            &[
                "s_setreg_b32 hwreg(HW_REG_MODE, 2, 2), s0",
                "v_add_f16 v3, v0, v1",
            ],
            &[
                (
                    &[(S0, mode), (V0, 0x3c00), (V1, 0x0001), (V3, 0xabcd_1234)],
                    &[(V3, 0xabcd_0000 | positive)],
                ),
                (
                    &[(S0, mode), (V0, 0xbc00), (V1, 0x8001), (V3, 0xabcd_1234)],
                    &[(V3, 0xabcd_0000 | negative)],
                ),
            ],
        );
    }
    for (mode, want) in [
        ("s_denorm_mode 0", 0),
        ("s_denorm_mode 4", 0),
        ("s_denorm_mode 8", 0),
        ("s_denorm_mode 12", 1),
    ] {
        check(
            &[mode, "v_mul_f16 v3, v0, v1"],
            &[(&[(V0, 1), (V1, 0x3c00)], &[(V3, want)])],
        );
    }
    check(
        &["s_denorm_mode 8", "v_mul_f16 v3, v0, v1"],
        &[(&[(V0, 0x0400), (V1, 0x3800)], &[(V3, 0x0200)])],
    );
    check(
        &["s_round_mode 8", "v_sub_f16 v3, v0, v1"],
        &[(&[(V0, 0x3c00), (V1, 0x3c00)], &[(V3, 0x8000)])],
    );
    check(&["v_add_f16_sdwa v3, v0, v1 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:WORD_0"], &[
        (&[(V0,0x3c00_dead),(V1,0xeeee_4000),(V3,0x7777_cafe)], &[(V3,0x4200_cafe)])
    ]);
    check(&["v_add_f16_sdwa v3, v0, v1 dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1"], &[
        (&[(V0,0xdead_3c00),(V1,0x4000_eeee),(V3,0x7777_cafe)], &[(V3,0x4200)])
    ]);
    check(&["v_add_f16_sdwa v3, v0, v1 dst_sel:WORD_0 dst_unused:UNUSED_SEXT src0_sel:WORD_0 src1_sel:WORD_0"], &[
        (&[(V0,0xbc00),(V1,0xc000),(V3,0x7777_cafe)], &[(V3,0xffff_c200)])
    ]);
    check(
        &[
            "s_mov_b32 exec_lo, 0",
            "v_fma_f16 v3, v0, v1, v2",
            "s_mov_b32 exec_lo, -1",
        ],
        &[(&[(V3, 0x1234_abcd)], &[(V3, 0x1234_abcd)])],
    );
}

#[test]
fn the_exact_fma_oracle_keeps_bits_beyond_f64() {
    // 1024 + 2^-48: an f64 sum would drop the product and round 1024 to itself.
    assert_eq!(fma_exact(0x0001, 0x0001, 0x6400, 0), 0x6400);
    assert_eq!(fma_exact(0x0001, 0x0001, 0x6400, 1), 0x6401);
    assert_eq!(fma_exact(0x0001, 0x0001, 0x6400, 2), 0x6400);
    assert_eq!(fma_exact(0x8001, 0x0001, 0x6400, 2), 0x63ff);
    assert_eq!(fma_exact(0x8001, 0x0001, 0x6400, 3), 0x63ff);
    assert_eq!(fma_exact(0x0001, 0x0001, 0x7bff, 1), 0x7c00);
    assert_eq!(fma_exact(0x0001, 0x0001, 0x7bff, 3), 0x7bff);
    assert_eq!(fma_exact(0x7bff, 0x7bff, 0, 3), 0x7bff);
    assert_eq!(fma_exact(0x7bff, 0x7bff, 0, 0), 0x7c00);
    // Ties to even, exact zeros and their signs.
    assert_eq!(fma_exact(0x3c00, 0x3c00, 0x1000, 0), 0x3c00);
    assert_eq!(fma_exact(0x3c00, 0x3c00, 0xbc00, 0), 0);
    assert_eq!(fma_exact(0x3c00, 0x3c00, 0xbc00, 2), 0x8000);
    assert_eq!(fma_exact(0x8000, 0x3c00, 0x8000, 0), 0x8000);
    assert_eq!(fma_exact(0x0001, 0x3800, 0x0001, 0), 0x0002);
}

#[test]
fn half_fma_matches_a_numerical_lattice_oracle() {
    for host_round in 0..4 {
        let mut f = func(&[
            "s_setreg_b32 hwreg(HW_REG_MODE, 2, 2), s0",
            "v_fma_f16 v3, v0, v1, v2",
        ]);
        let st = structure(&f).unwrap();
        let p = translate(&f, &st).unwrap();
        // The evaluator simulates a directed host f32 rounding; the module keeps the default.
        f.mode |= host_round;
        validate(&p.words);
        let run = runner(&p);
        // Exponent gaps past f64's 53 bits: a product of 2^-48 next to addends up to 2^15.
        for (a, b, c) in [
            (0x0001, 0x0001, 0x6400),
            (0x8001, 0x0001, 0x6400),
            (0x0001, 0x0001, 0xe400),
            (0x8001, 0x0001, 0xe400),
            (0x0001, 0x0001, 0x7bff),
            (0x0001, 0x8001, 0xfbff),
            (0x0001, 0x0001, 0x0400),
            (0x0001, 0x8001, 0x0001),
            (0x0001, 0x0003, 0x3c00),
            (0x8003, 0x0001, 0x3c00),
            (0x0001, 0x3c00, 0x6400),
            (0x7bff, 0x7bff, 0x0001),
            (0x7bff, 0xfbff, 0x8001),
        ] {
            for rm in 0..4 {
                let input = [(S0, rm), (V0, a), (V1, b), (V2, c), (V3, 0x5a5a_cafe)];
                let out = interp(&f, &st, &input).unwrap();
                assert_eq!(
                    get(&out, V3),
                    0x5a5a_0000 | fma_exact(a, b, c, rm),
                    "{a:04x} * {b:04x} + {c:04x}, mode {rm}"
                );
                on_gpu(&run, &p, &[], &input, &out)
            }
        }
        let mut seed = 0x53a9_10d7u32;
        for k in 0..4096 {
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed & 0xffff
            };
            let (a, b, c) = (next(), next(), next());
            if [a, b, c].iter().any(|h| h & 0x7c00 == 0x7c00) {
                continue;
            }
            let rm = k % 4;
            let input = [(S0, rm), (V0, a), (V1, b), (V2, c), (V3, 0x5a5a_cafe)];
            let out = interp(&f, &st, &input).unwrap();
            let want = fma_exact(a, b, c, rm);
            assert_eq!(
                get(&out, V3),
                0x5a5a_0000 | want,
                "{a:04x} * {b:04x} + {c:04x}, mode {rm}"
            );
            // Keep the opt-in device test useful without thousands of separate submissions.
            if k < 64 {
                on_gpu(&run, &p, &[], &input, &out)
            }
        }
    }
}

#[test]
fn half_modules_need_no_float16_or_storage16_capability() {
    for op in [
        "v_add_f16 v3, v0, v1",
        "v_mul_f16 v3, v0, v1",
        "v_fma_f16 v3, v0, v1, v2",
        "v_pk_fma_f16 v3, v0, v1, v2",
    ] {
        let words = module_of(&func(&[op])).unwrap();
        let mut at = 5;
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            if words[at] & 0xffff == spirv::Op::TypeFloat as u32 {
                assert_eq!(words[at + 2], 32);
            }
            if words[at] & 0xffff == spirv::Op::Capability as u32 {
                assert!(![9, 22, 4433, 4434, 4435, 4436].contains(&words[at + 1]));
            }
            at += n;
        }
    }
}

#[test]
fn half_mode_follows_branches_and_the_program_initial_state() {
    check(
        &[
            "s_cmp_gt_u32 s0, s1",
            "s_cbranch_scc0 1",
            "s_round_mode 4",
            "v_add_f16 v3, v0, v1",
        ],
        &[
            (&[(S0, 0), (S1, 1), (V0, 0x3c00), (V1, 1)], &[(V3, 0x3c00)]),
            (&[(S0, 1), (S1, 0), (V0, 0x3c00), (V1, 1)], &[(V3, 0x3c01)]),
        ],
    );
    let mut f = func(&["v_add_f16 v3, v0, v1"]);
    f.mode = 0x1c4; // Initial half rounding towards +inf, as an FSPX RSRC1 requests.
    let st = structure(&f).unwrap();
    let p = translate(&f, &st).unwrap();
    validate(&p.words);
    let input = [(V0, 0x3c00), (V1, 1)];
    let out = interp(&f, &st, &input).unwrap();
    assert_eq!(get(&out, V3), 0x3c01);
    on_gpu(&runner(&p), &p, &[], &input, &out);
}

/// The console's half output scaling with denormals kept (the default mode) is unknown: refused
/// in every mode, the translation never guesses it.
#[test]
fn half_output_scaling_is_refused() {
    for asm in [
        &["v_mul_f16_e64 v3, v0, v1 mul:2"][..],
        &["v_add_f16_e64 v3, v0, v1 div:2"],
        &["s_denorm_mode 0", "v_mul_f16_e64 v3, v0, v1 mul:4"],
        &["v_cvt_f16_f32_e64 v3, v0 mul:2"],
        &["v_rcp_f16_e64 v3, v0 mul:2"],
    ] {
        let f = func(asm);
        let st = structure(&f).unwrap();
        match translate(&f, &st) {
            Err(SpirvError::Unsupported(u)) => {
                assert_eq!(u.chunk, 6);
                assert!(u.op.contains("half output scaling"), "{}", u.op);
            }
            r => panic!("{asm:?}: {:?}", r.map(|p| p.words.len())),
        }
    }
}

#[test]
fn half_output_modifiers_and_unary_arithmetic() {
    check(
        &["s_denorm_mode 4", "v_add_f16 v3, v0, v1"],
        &[
            (&[(V0, 0x3ff), (V1, 1)], &[(V3, 0x400)]), // round before output flushing
        ],
    );
    check(
        &["v_rcp_f16 v3, v0"],
        &[
            (&[(V0, 0xc000), (V3, 0x1234_abcd)], &[(V3, 0x1234_b800)]),
            (&[(V0, 0x8000)], &[(V3, 0xfc00)]),
            (&[(V0, 0x7c00)], &[(V3, 0)]),
        ],
    );
    check(
        &["v_sqrt_f16 v3, v0"],
        &[
            (&[(V0, 0x4400)], &[(V3, 0x4000)]),
            (&[(V0, 0x8000)], &[(V3, 0x8000)]),
        ],
    );
    check(
        &["v_ldexp_f16 v3, v0, v1"],
        &[
            (&[(V0, 0x3e00), (V1, 2)], &[(V3, 0x4600)]),
            (&[(V0, 0x400), (V1, 0xffff)], &[(V3, 0x200)]),
        ],
    );
    check(
        &["v_fmamk_f16 v3, v0, 0x3c00, v1"],
        &[(&[(V0, 0x4000), (V1, 0x4200)], &[(V3, 0x4500)])],
    );
    check(
        &["v_fmaak_f16 v3, v0, v1, 0x3c00"],
        &[(&[(V0, 0x4000), (V1, 0x4200)], &[(V3, 0x4700)])],
    );
    check(
        &["v_cvt_f16_i16 v3, v0"],
        &[(&[(V0, 0xffff)], &[(V3, 0xbc00)])],
    );
    check(
        &["v_cvt_f16_u16 v3, v0"],
        &[(&[(V0, 0xffff)], &[(V3, 0x7c00)])],
    );
    check(
        &["v_frexp_mant_f16 v3, v0"],
        &[(&[(V0, 1)], &[(V3, 0x3800)])],
    );
    check(
        &["v_frexp_exp_i16_f16 v3, v0"],
        &[(&[(V0, 1)], &[(V3, 0xffe9)])],
    );
}

#[test]
fn half_three_sources_inline_selectors_and_ieee_modifiers() {
    check(&["v_pk_fma_f16 v3, v0, v1, v2 op_sel:[1,0,1] op_sel_hi:[0,1,0] neg_lo:[1,0,1] neg_hi:[0,1,0] clamp"],&[
        (&[(V0,0x4000_3c00),(V1,0x4200_3800),(V2,0xb800_4400)],&[(V3,0x3c00_0000)])
    ]);
    check(
        &["v_fma_f16 v3, v0, v1, 0.15915494"],
        &[(&[(V0, 0), (V1, 0), (V3, 0x1234_abcd)], &[(V3, 0x1234_3118)])],
    );
    check(
        &[
            "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 2), 3",
            "v_min_f16 v3, v0, v1",
        ],
        &[(&[(V0, 0x7c01), (V1, 0x4000)], &[(V3, 0x7e00)])],
    );
    // VOP3 aliases of VOP2 ignore OPSEL: these bit fields are intentionally not
    // exposed by LLVM syntax for this opcode (RDNA2 ISA 6.2.5).
    let mut f = func(&["v_mul_f16_e64 v3, -|v0|, v1 clamp"]);
    f.blocks[0].insts[0].instr.mods.opsel = 15;
    let st = structure(&f).unwrap();
    let p = translate(&f, &st).unwrap();
    validate(&p.words);
    let input = [(V0, 0x7c00_bc00), (V1, 0x7c00_bc00), (V3, 0x1234_abcd)];
    let out = interp(&f, &st, &input).unwrap();
    assert_eq!(get(&out, V3), 0x1234_3c00);
    on_gpu(&runner(&p), &p, &[], &input, &out);
}

#[test]
fn half_exp_avoids_premature_f32_overflow_and_underflow() {
    check(
        &["s_round_mode 0xc", "v_exp_f16 v3, v0"],
        &[
            (&[(V0, 0x5c00)], &[(V3, 0x7bff)]),
            (&[(V0, 0x7c00)], &[(V3, 0x7c00)]),
            (&[(V0, 0xfc00)], &[(V3, 0)]),
        ],
    );
    check(
        &["s_round_mode 4", "v_exp_f16 v3, v0"],
        &[(&[(V0, 0xdc00)], &[(V3, 1)])],
    );
}

#[test]
fn half_conversion_matches_the_lattice_in_every_round_and_denormal_mode() {
    for rm in 0..4 {
        for denorm in 0..4 {
            let mut f = func(&["v_cvt_f16_f32 v3, v0"]);
            f.mode = 0x100 | (rm << 2) | (denorm << 6);
            let st = structure(&f).unwrap();
            let p = translate(&f, &st).unwrap();
            validate(&p.words);
            let run = runner(&p);
            let mut seed = 0x19a6_c871u32;
            let edges = [
                0,
                0x8000_0000,
                1,
                0x8000_0001,
                0x3300_0000,
                0x3300_0001,
                0x387f_e000,
                0x477f_f000,
                0x7f80_0000,
                0xff80_0000,
            ];
            for k in 0..2048 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let a = edges.get(k).copied().unwrap_or(seed);
                if f32::from_bits(a).is_nan() {
                    continue;
                }
                let value = if a & 0x7f80_0000 == 0 {
                    f64::from(f32::from_bits(a & 0x8000_0000))
                } else {
                    f64::from(f32::from_bits(a))
                };
                let mut want = round(value, rm);
                if denorm & 2 == 0 && want & 0x7fff < 0x400 {
                    want &= 0x8000
                }
                let input = [(V0, a), (V3, 0xa5a5_cafe)];
                let out = interp(&f, &st, &input).unwrap();
                assert_eq!(
                    get(&out, V3),
                    0xa5a5_0000 | want,
                    "{a:08x}, round {rm}, denorm {denorm}"
                );
                if k < 10 {
                    on_gpu(&run, &p, &[], &input, &out)
                }
            }
        }
    }
}

#[test]
fn half_scalar_valu_numerical_vectors() {
    for (op, value) in [
        ("v_add_f16 v3, v0, v1", 3.5),
        ("v_sub_f16 v3, v0, v1", -0.5),
        ("v_subrev_f16 v3, v0, v1", 0.5),
        ("v_mul_f16 v3, v0, v1", 3.0),
        ("v_min_f16 v3, v0, v1", 1.5),
        ("v_max_f16 v3, v0, v1", 2.0),
        ("v_min3_f16 v3, v0, v1, v2", -1.0),
        ("v_max3_f16 v3, v0, v1, v2", 2.0),
        ("v_med3_f16 v3, v0, v1, v2", 1.5),
        ("v_floor_f16 v3, v0", 1.0),
        ("v_ceil_f16 v3, v0", 2.0),
        ("v_trunc_f16 v3, v0", 1.0),
        ("v_rndne_f16 v3, v0", 2.0),
        ("v_fract_f16 v3, v0", 0.5),
        ("v_rcp_f16 v3, v0", 1.0 / 1.5),
        ("v_sqrt_f16 v3, v0", 1.5f64.sqrt()),
        ("v_rsq_f16 v3, v0", 1.0 / 1.5f64.sqrt()),
        ("v_log_f16 v3, v0", 1.5f64.log2()),
        ("v_exp_f16 v3, v0", 1.5f64.exp2()),
    ] {
        let input = [
            (V0, 0xdead_3e00),
            (V1, 0xbeef_4000),
            (V2, 0xcafe_bc00),
            (V3, 0x1234_abcd),
        ];
        let output = [(V3, 0x1234_0000 | round(value, 0))];
        check(&[op], &[(&input, &output)]);
    }
    check(
        &["v_fmac_f16 v3, v0, v1"],
        &[(
            &[(V0, 0x3e00), (V1, 0x4000), (V3, 0xabcd_bc00)],
            &[(V3, 0xabcd_4000)],
        )],
    );
}

#[test]
fn half_clamp_observes_dx10_nan_mode() {
    for (mode, want) in [
        ("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 2), 0", 0x7e00),
        ("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 2), 3", 0),
    ] {
        check(
            &[
                mode,
                "v_mul_f16_e64 v3, -|v0|, v1 clamp",
                "v_and_b32 v3, 0x7fff, v3",
            ],
            &[(&[(V0, 0), (V1, 0x7c00)], &[(V3, want)])],
        );
    }
}

#[test]
fn half_trig_uses_turns_and_exact_quarter_boundaries() {
    for (a, sine, cosine) in [
        (0, 0, 0x3c00),
        (0x8000, 0x8000, 0x3c00),
        (0x3400, 0x3c00, 0),
        (0x3800, 0, 0xbc00),
        (0x3a00, 0xbc00, 0),
        (0x3c00, 0, 0x3c00),
        (0x7bff, 0, 0x3c00),
        (0xfbff, 0, 0x3c00),
        (0x3000, 0x39a8, 0x39a8),
        (0xb000, 0xb9a8, 0x39a8),
        (1, 6, 0x3c00),
        (0x8001, 0x8006, 0x3c00),
    ] {
        let input = [(V0, a), (V3, 0x1234_abcd)];
        check(
            &["v_sin_f16 v3, v0"],
            &[(&input, &[(V3, 0x1234_0000 | sine)])],
        );
        check(
            &["v_cos_f16 v3, v0"],
            &[(&input, &[(V3, 0x1234_0000 | cosine)])],
        );
    }
}

#[test]
fn half_zero_sign_comes_from_guest_rounding_even_with_a_directed_host() {
    for host in 0..4 {
        let mut f = func(&[
            "s_setreg_b32 hwreg(HW_REG_MODE, 2, 2), s0",
            "v_fma_f16 v3, v0, v1, v2",
        ]);
        let st = structure(&f).unwrap();
        let p = translate(&f, &st).unwrap();
        f.mode |= host;
        validate(&p.words);
        let run = runner(&p);
        for guest in 0..4 {
            for (a, b, c, negative) in [
                (0x3c00, 0x3c00, 0xbc00, guest == 2),
                (0x8000, 0x3c00, 0x8000, true),
                (0, 0x3c00, 0x8000, guest == 2),
                (0, 0xbc00, 0, guest == 2),
            ] {
                let input = [(S0, guest), (V0, a), (V1, b), (V2, c)];
                let out = interp(&f, &st, &input).unwrap();
                assert_eq!(
                    get(&out, V3),
                    if negative { 0x8000 } else { 0 },
                    "host {host}, guest {guest}, {a:x} * {b:x} + {c:x}"
                );
                on_gpu(&run, &p, &[], &input, &out);
            }
        }
    }
}

#[test]
fn half_nonfinite_values_are_explicit_and_do_not_need_host_float_controls() {
    for (op, a, b, c, want) in [
        ("v_mul_f16 v3, v0, v1", 0, 0x7c00, 0, 0x7e00),
        ("v_add_f16 v3, v0, v1", 0x7c00, 0xfc00, 0, 0x7e00),
        ("v_sub_f16 v3, v0, v1", 0x7c00, 0x7c00, 0, 0x7e00),
        ("v_fma_f16 v3, v0, v1, v2", 0x7c00, 0x3c00, 0xfc00, 0x7e00),
        ("v_fma_f16 v3, v0, v1, v2", 0xfc00, 0x3c00, 0xbc00, 0xfc00),
        ("v_fract_f16 v3, v0", 0x7c00, 0, 0, 0x7e00),
        ("v_sqrt_f16 v3, v0", 0xfc00, 0, 0, 0x7e00),
        ("v_sin_f16 v3, v0", 0x7c00, 0, 0, 0x7e00),
        ("v_cos_f16 v3, v0", 0xfc00, 0, 0, 0x7e00),
        ("v_log_f16 v3, v0", 0x8000, 0, 0, 0xfc00),
    ] {
        let input = [(V0, a), (V1, b), (V2, c), (V3, 0xabcd_1234)];
        check(&[op], &[(&input, &[(V3, 0xabcd_0000 | want)])]);
    }
}

fn refused(f: &Func, what: &str) {
    let st = structure(f).unwrap();
    match translate(f, &st) {
        Err(SpirvError::Unsupported(u)) => {
            assert_eq!(u.chunk, 6);
            assert!(u.op.contains(what), "{}", u.op);
        }
        r => panic!("{what}: {:?}", r.map(|p| p.words.len())),
    }
}

/// FP16_OVFL (MODE bit 23) clamps overflowing half results to 65504 on the console; the
/// translation rounds them to infinity, so neither an initial MODE nor a write may set it.
#[test]
fn half_overflow_clamp_mode_is_refused() {
    for asm in [
        &["s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1"][..],
        &["s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0"],
        &["s_setreg_b32 hwreg(HW_REG_MODE, 8, 16), s0"],
    ] {
        refused(&func(asm), "FP16_OVFL");
    }
    let mut f = func(&["v_add_f16 v3, v0, v1"]);
    f.mode |= crate::shader::native::MODE_FP16_OVFL;
    refused(&f, "FP16_OVFL");
    // Writes that leave bit 23 alone still pass.
    let f = func(&["s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 2), 0"]);
    module_of(&f).unwrap();
}

/// The translation uses the host f32 arithmetic: an initial MODE asking for directed f32
/// rounding or kept f32 denormals is refused at entry, not only its later writes.
#[test]
fn non_default_initial_f32_mode_is_refused() {
    for bits in [1, 2, 3, 0x10, 0x20, 0x30] {
        let mut f = func(&["v_add_f32 v3, v0, v1"]);
        f.mode |= bits;
        refused(&f, "f32 round / denormal");
    }
    // The half and f64 fields, DX10 clamp and IEEE are free.
    let mut f = func(&["v_add_f32 v3, v0, v1"]);
    f.mode = 0x3cc;
    module_of(&f).unwrap();
}
