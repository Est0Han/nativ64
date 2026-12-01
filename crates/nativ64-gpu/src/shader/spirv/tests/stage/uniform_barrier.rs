use super::*;

/// A wave64 program of 128 lanes (two console waves, four host subgroups of 32): every lane
/// writes `100 + lane` to its LDS slot, waits at a barrier, then reads slot 0 at an address all
/// lanes share and stores `v_readfirstlane` of it. `dirty` writes LDS after the barrier, which
/// the read can no longer be proved free of; `partial` runs the read for lanes 6.. only, in a branch that skips it when no lane is left.
fn lds_first_lane(dirty: bool, partial: bool) -> ParsedShader {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "v_add_nc_u32 v2, 100, v0",
        "ds_write_b32 v1, v2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
    ]);
    if dirty {
        lines.push("ds_write_b32 v1, v2 offset:512");
    }
    lines.push("v_mov_b32 v4, 0x11");
    if partial {
        lines.extend([
            "[w64] v_cmp_lt_u32 vcc, 5, v0",
            "[w64] s_and_saveexec_b64 s[10:11], vcc",
            // a real branch: the read sits in divergent control flow, where nothing can exchange
            "s_cbranch_execz 6",
        ]);
    }
    lines.extend([
        "v_mov_b32 v6, 0",
        "ds_read_b32 v3, v6",
        "s_waitcnt lgkmcnt(0)",
        "[w64] v_readfirstlane_b32 s5, v3",
        "v_mov_b32 v4, s5",
    ]);
    if partial {
        lines.push("[w64] s_mov_b64 exec, s[10:11]");
    }
    lines.push("buffer_store_dword v4, v1, s[12:15], 0 offen");
    let mut c = CsSpec::new(4 << 1, [128, 1, 1]);
    c.lds = 1024;
    cs_blob(&lines, &c)
}

#[test]
fn first_lane_of_a_barrier_ordered_lds_read_is_a_copy_in_every_wave_and_half() {
    // Without a write since the barrier, the read gives all 64 lanes one value, so the first
    // active lane needs no exchange even where EXEC is partial (no exchange is possible there).
    for partial in [false, true] {
        let p = lds_first_lane(false, partial);
        let t = io::translate_stage(&p, &[], None, 32).unwrap();
        validate(&t.words);
        let Some(g) = device() else { continue };
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
            .unwrap();
        for (lane, v) in out.iter().enumerate() {
            let want = if partial && lane < 6 { 0x11 } else { 100 };
            assert_eq!(*v, want, "partial {partial}, lane {lane}");
        }
    }
}

#[test]
fn first_lane_after_an_lds_write_keeps_its_exchange_or_refusal() {
    // A write since the barrier can race with the halves' reads: the read is not a copy.
    // Under full EXEC the workgroup exchange still gives the console value ...
    let p = lds_first_lane(true, false);
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    if let Some(g) = device() {
        let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (out, _) = g
            .run_stage(&t.words, [1, 1, 1], &[], &[], &[], 128)
            .unwrap();
        assert!(out.iter().all(|&v| v == 100), "{out:?}");
    }
    // ... and under partial EXEC nothing can exchange, so the program is refused.
    let p = lds_first_lane(true, true);
    let e = io::translate_stage(&p, &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("first active lane"), "{e:?}");
}

/// A 128-lane program with a barrier inside a branch on `cond` (lines that set VCC); the
/// branch skips the wait and the barrier. Every lane then reads its neighbour's LDS slot.
fn barrier_in_branch(cond: &[&str]) -> ParsedShader {
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "ds_write_b32 v1, v0",
        "s_waitcnt lgkmcnt(0)",
    ]);
    lines.extend_from_slice(cond);
    lines.extend([
        "s_cbranch_vccz 2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "v_add_nc_u32 v2, 1, v0",
        "v_and_b32 v2, 127, v2",
        "v_lshlrev_b32 v2, 2, v2",
        "ds_read_b32 v3, v2",
        "s_waitcnt lgkmcnt(0)",
        "buffer_store_dword v3, v1, s[12:15], 0 offen",
    ]);
    let mut c = CsSpec::new(4 << 1, [128, 1, 1]);
    c.lds = 512;
    cs_blob(&lines, &c)
}

#[test]
fn barrier_under_a_branch_on_user_data_is_reached_by_every_wave() {
    // The test is a scalar compare of user dword 2, the same in every invocation.
    let p = barrier_in_branch(&[
        "s_cmp_eq_u32 s2, 0",
        "[w64] s_cselect_b64 s[8:9], exec, 0",
        "[w64] s_and_b64 vcc, exec, s[8:9]",
    ]);
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    let Some(g) = device() else { return };
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (out, _) = g
        .run_stage(&t.words, [1, 1, 1], &[(2, 0)], &[], &[], 128)
        .unwrap();
    for (lane, v) in out.iter().enumerate() {
        assert_eq!(*v, (lane as u32 + 1) % 128, "lane {lane}");
    }
}

#[test]
fn barrier_under_a_branch_on_the_lane_is_refused() {
    // Lanes 0..=31 skip the barrier the others wait at.
    let p = barrier_in_branch(&["[w64] v_cmp_lt_u32 vcc, 31, v0"]);
    let e = io::translate_stage(&p, &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("s_barrier"), "{e:?}");
}

#[test]
fn first_lane_of_an_lds_read_that_a_later_write_can_reach_keeps_its_exchange() {
    // One console wave reads slot 0 and then writes it, in program order: all 64 lanes read the
    // old value. A host half that runs after the other would read the new one, so the read is
    // not a copy and the exchange keeps the console value.
    let mut lines = CS_BUFFER.to_vec();
    lines.extend([
        "v_lshlrev_b32 v1, 2, v0",
        "v_add_nc_u32 v2, 100, v0",
        "ds_write_b32 v1, v2",
        "s_waitcnt lgkmcnt(0)",
        "s_barrier",
        "v_mov_b32 v6, 0",
        "ds_read_b32 v3, v6",
        "s_waitcnt lgkmcnt(0)",
        "v_add_nc_u32 v4, 1, v3",
        "ds_write_b32 v6, v4",
        "[w64] v_readfirstlane_b32 s5, v3",
        "v_mov_b32 v4, s5",
        "buffer_store_dword v4, v1, s[12:15], 0 offen",
    ]);
    let mut c = CsSpec::new(4 << 1, [64, 1, 1]);
    c.lds = 1024;
    let p = cs_blob(&lines, &c);
    let t = io::translate_stage(&p, &[], None, 32).unwrap();
    validate(&t.words);
    let Some(g) = device() else { return };
    let _lock = super::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (out, _) = g.run_stage(&t.words, [1, 1, 1], &[], &[], &[], 64).unwrap();
    assert!(out.iter().all(|&v| v == 100), "{out:?}");
}

#[test]
fn barrier_under_a_branch_on_an_lds_read_a_later_write_can_reach_is_refused() {
    let p = barrier_in_branch(&[
        "s_barrier",
        "v_mov_b32 v6, 0",
        "ds_read_b32 v5, v6",
        "s_waitcnt lgkmcnt(0)",
        "v_add_nc_u32 v7, 1, v5",
        "ds_write_b32 v6, v7 offset:256",
        "[w64] v_readfirstlane_b32 s5, v5",
        "s_cmp_eq_u32 s5, 0",
        "[w64] s_cselect_b64 s[8:9], exec, 0",
        "[w64] s_and_b64 vcc, exec, s[8:9]",
    ]);
    let e = io::translate_stage(&p, &[], None, 32).unwrap_err();
    assert!(format!("{e:?}").contains("s_barrier"), "{e:?}");
}
