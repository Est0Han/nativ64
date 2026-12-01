use super::*;

#[test]
fn cooperative_wave64_stage_writes_both_halves_and_broadcasts_scalar_reads() {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "s_buffer_load_dword s6, s[12:15], 0",
        "[w64] v_cmp_lt_u32 vcc, 31, v0",
        "[w64] s_and_saveexec_b64 s[2:3], vcc",
        "[w64] v_readfirstlane_b32 s5, v0",
        "s_cselect_b32 s7, 1, 0",
        "[w64] s_mov_b64 exec, s[2:3]",
        "[w64] s_bcnt1_i32_b64 s4, vcc",
        "v_mov_b32_e32 v4, s4",
        "v_mov_b32_e32 v5, s5",
        "v_lshlrev_b32 v8, 3, v0",
        "buffer_store_dwordx2 v[4:5], v8, s[12:15], 0 offen",
    ]);
    let p = cs_blob(&lines, &CsSpec::new(4 << 1, [64, 1, 1]));
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    let Some(g) = device() else { return };
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (out, _) = g
        .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
        .unwrap();
    for (lane, pair) in out.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(pair, &[32, 32], "lane {lane}");
    }
}

#[test]
fn cooperative_wave64_keeps_unproved_reductions_and_absent_lanes_refused() {
    let lines = super::super::cooperative::cooperative_sum_section();
    let (f, mut s) = super::wave_ok(&lines);
    let p = cs_blob(&lines, &CsSpec::new(0, [36, 1, 1]));
    assert!(io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap()).is_err());
    let p = cs_blob(&lines, &CsSpec::new(0, [64, 1, 1]));
    for use_ in s.masks.lanes.values_mut() {
        if let LaneUse::WaveOut { op, .. } = use_ {
            *op = WaveOp::FAdd;
        }
    }
    assert!(io::prepare_stage_wave(&f, &mut s, 32, p.record().unwrap()).is_err());
    assert!(!s.cooperative);
}

#[test]
fn cooperative_wave64_stage_policy_preserves_other_widths_and_refuses_communication() {
    let count = [
        "[w64] v_cmp_lt_u32 vcc, 3, v0",
        "[w64] s_bcnt1_i32_b64 s4, vcc",
    ];
    for lanes in [36, 64, 128] {
        let p = cs_blob(&count, &CsSpec::new(0, [lanes, 1, 1]));
        validate(&io::translate_stage(&p, &[], None, 32).unwrap().words);
        validate(&io::translate_stage(&p, &[], None, 64).unwrap().words);
        assert!(io::translate_stage(&p, &[], None, 16).is_err());
    }
    // A multi-wave group that writes LDS or device memory cannot be serialized.
    for side_effect in [
        "ds_write_b32 v0, v1",
        "buffer_atomic_add v0, v1, s[0:3], 0 offen",
    ] {
        let mut lines = count.to_vec();
        lines.push(side_effect);
        let p = cs_blob(&lines, &CsSpec::new(0, [128, 1, 1]));
        let rec = p.record().unwrap();
        let f = build(
            &io::stage_code(&p, rec),
            gfx10::ENTRY,
            false,
            &EntryRegs::new().with_sgprs(0..16).with_vgprs(0..8),
        )
        .unwrap();
        let mut s = structure(&f).unwrap();
        assert!(io::prepare_stage_wave(&f, &mut s, 32, rec).is_err());
        assert!(!s.cooperative);
    }
}
