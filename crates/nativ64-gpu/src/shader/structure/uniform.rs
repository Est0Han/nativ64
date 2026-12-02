//! Chunk 7b (`docs/shaders.md`, Chunk 7 design, items 1-4): which values are the same in every
//! active lane, the VGPRs that only spill SGPRs into lanes, the waterfall `v_readfirstlane`,
//! and the console lane index. Every use this module vets leaves the cross-lane list and gets a
//! `LaneUse` the emitter reads.

use crate::fx::{HashMap, HashSet};
use std::collections::BTreeSet;

use super::wave::{Scan, WaveOp};
use super::{classify_branch, is_exec, post_idoms, takes_lane_mask, BranchKind, Masks};
use crate::shader::gfx10::Enc;
use crate::shader::ir::{BlockId, Func, Inst, Reg, Src, Term, Val, ValDef};

/// What the emitter does with a wave instruction the structurer accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneUse {
    /// A mask uniform over every bit of its dword, read by `v_mov_b32` as 0 or -1.
    MaskDword,
    /// Reassemble a nonuniform mask dword before a VGPR move.
    MaskWord { half: u8 },
    /// A full-mask DPP16 right shift within each row of 16, under whole-wave EXEC.
    RowShift { amount: u8, zero: bool },
    /// `v_readfirstlane` / `v_readlane` of a value every lane holds: a copy.
    Copy,
    /// `v_readfirstlane` of a value the lanes may disagree on, in no waterfall: the value of
    /// the first lane EXEC lets run. A host subgroup narrower than the wave has its own first
    /// lane (`dependence.rs`).
    FirstLane,
    /// `v_readfirstlane` in a waterfall loop: the lane's own value (the compare it feeds is
    /// then true, so the loop body runs once per lane). The resource index it feeds is
    /// `NonUniform`.
    Waterfall,
    /// `v_writelane v, s, lane` on a spill slot: a store to the scalar variable of
    /// `(vgpr, lane)`.
    SlotWrite { vgpr: u16, lane: u8 },
    /// `v_readlane s, v, lane` on a spill slot.
    SlotRead { vgpr: u16, lane: u8 },
    /// `v_mbcnt_lo(-1, x)` (`hi: false`) / `v_mbcnt_hi(-1, x)`: the console lane index.
    LaneIndex { hi: bool },
    /// `ds_swizzle_b32` in quad mode, or a DPP `quad_perm` / `dpp8` that stays in the quad of
    /// 4 lanes: lane `k` of each quad reads the source of lane `sel[k]`.
    Quad { sel: [u8; 4] },
    /// A DS swizzle within each group of 32 (bitmask, rotate or FFT mode).
    Swizzle { offset: u16 },
    /// `s_bcnt1_i32` of a lane mask: the number of invocations (of the host's active set)
    /// whose bit is set.
    BallotCount,
    /// `s_ff1_i32` of a lane mask: the host lane of the first invocation whose bit is set. A
    /// host lane number, so it is only ever read as the lane of a `ReadHostLane`.
    FirstSet,
    /// The exact console index of the first set bit, including an empty mask (-1).
    MaskFirst,
    /// `v_readlane` of the lane a `FirstSet` found: that invocation's value, in every one.
    ReadHostLane,
    /// `v_readlane` of a value the lanes may disagree on, at a constant console lane: that
    /// invocation's value, in every one. The console reads the lane whatever EXEC holds; the
    /// host reads it among the invocations that run the instruction (0 when it is not one).
    ReadLane { lane: u8 },
    /// `v_mbcnt_lo(mask, x)` is `x` plus the number of invocations before this one whose bit
    /// is set; `v_mbcnt_hi(mask, x)` right after it adds nothing (the count already covers the
    /// whole wave).
    Rank { hi: bool },
    /// `s_cmp_eq/lg` of a lane mask with zero: SCC is "no invocation has its bit set"
    /// (`eq`) or "some invocation does".
    MaskZero { eq: bool },
    /// `s_cmp_eq/lg` of two lane masks: SCC is "every invocation has the same two bits" or
    /// its negation.
    MasksEqual { eq: bool },
    /// An instruction of a whole-wave section that only feeds other instructions of it: the
    /// emitter drops it (the section's result is a `WaveOut`).
    WaveSkip,
    /// The instruction of a whole-wave section that defines a value the program reads
    /// afterwards: the reduction or prefix (`scan`) by `op` of `leaf` over the lanes.
    WaveOut { op: WaveOp, scan: Scan, leaf: Val },
    /// `v_cmp(x)_eq` of `s_ff1(EXEC)` and `v_mbcnt_lo(-1, 0)`, EXEC the compare's own, in a
    /// wave32 program: "this lane is the first EXEC lets run" (HLSL `WaveIsFirstLane`): the
    /// lowest console lane index among the subgroup's invocations whose EXEC bit is set
    /// (`first_active_compares`).
    FirstActive,
    /// The `s_ff1` of `FirstActive` compares, read by nothing else: no value.
    Unused,
}

/// How many times each value is read, and how many of those reads are the lane operand of a
/// `v_readlane`.
#[derive(Default)]
struct Reads {
    all: HashMap<Val, usize>,
    as_lane: HashMap<Val, usize>,
}

fn count_reads(f: &Func) -> Reads {
    let mut r = Reads::default();
    let mut add = |s: &Src| {
        if let Src::Val(v) = s {
            *r.all.entry(*v).or_default() += 1;
        }
    };
    for blk in &f.blocks {
        for p in &blk.phis {
            p.args.iter().for_each(|(_, s)| add(s));
        }
        for inst in &blk.insts {
            inst.srcs.iter().flatten().for_each(&mut add);
            inst.imps.iter().for_each(|(_, s)| add(s));
        }
        if let Term::Branch { cond, .. } = &blk.term {
            cond.iter().for_each(|(_, s)| add(s));
        }
    }
    for blk in &f.blocks {
        for inst in &blk.insts {
            if inst.instr.name() == "v_readlane_b32" {
                if let Some(Src::Val(v)) = inst.srcs.get(1).and_then(|s| s.first()) {
                    *r.as_lane.entry(*v).or_default() += 1;
                }
            }
        }
    }
    r
}

/// Operand `k` of `inst` is made of lane mask dwords (and zeros): what the ballot reads.
fn mask_operand(m: &Masks, inst: &Inst, k: usize) -> bool {
    let Some(d) = inst.srcs.get(k) else {
        return false;
    };
    let is_mask = |s: &Src| matches!(s, Src::Val(x) if m.masks.contains(x));
    d.iter().any(is_mask)
        && d.iter()
            .all(|s| is_mask(s) || matches!(s, Src::Const(0) | Src::Undef))
}

/// The console half represented by a mask dword. Do not reinterpret a high half as a
/// low half, or accept a phi whose halves have been mixed. Cycles remain unproved.
fn mask_half(f: &Func, m: &Masks, v: Val, seen: &mut HashSet<Val>) -> Option<u8> {
    if !seen.insert(v) {
        return None;
    }
    let value = &f.vals[v.0 as usize];
    let result = match value.def {
        ValDef::Arg => match value.reg {
            Reg::ExecLo => Some(0),
            Reg::ExecHi => Some(1),
            _ => None,
        },
        ValDef::Phi { .. } => None,
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            let k = i.dsts.iter().position(|&(_, x)| x == v)?;
            let half = (k % if f.wave32 { 1 } else { 2 }) as u8;
            if i.instr.name().starts_with("v_cmp") {
                Some(half)
            } else if super::mask_op_of(i).is_some_and(|o| o.copy) {
                // a copy of one dword denotes the console half its source does
                match i.srcs.first().and_then(|d| d.first()) {
                    Some(Src::Val(x)) if m.masks.contains(x) => mask_half(f, m, *x, seen),
                    _ => None,
                }
            } else if super::mask_op_of(i).is_some() {
                let mut valid = true;
                for src in i.srcs.iter().filter_map(|d| d.get(half as usize)) {
                    valid &= match src {
                        Src::Const(c) => *c == 0 || *c == u32::MAX,
                        Src::Val(x) if m.masks.contains(x) => {
                            m.uniform.get(x) == Some(&None)
                                || mask_half(f, m, *x, seen) == Some(half)
                        }
                        _ => false,
                    };
                }
                // The current ALU expands non-mask scalar operands from their low word.
                // Do not broaden that model to different scalar low/high words here.
                for dwords in &i.srcs {
                    if dwords.len() == 2 && dwords.iter().any(|s| matches!(s, Src::Const(_))) {
                        valid &= dwords[0] == dwords[1];
                    }
                }
                // WQM needs quad-wise reasoning about the mask, not a bitwise copy.
                valid &= !i.instr.name().starts_with("s_wqm");
                valid &= !i.imps.iter().any(|(r, src)| {
                    *r == Reg::Scc && matches!(src, Src::Val(x) if m.scc_of.contains_key(x))
                });
                for (_, src) in i
                    .imps
                    .iter()
                    .filter(|(r, _)| *r == if half == 0 { Reg::ExecLo } else { Reg::ExecHi })
                {
                    valid &= match src {
                        Src::Val(x) => mask_half(f, m, *x, seen) == Some(half),
                        Src::Const(c) => *c == 0 || *c == u32::MAX,
                        _ => false,
                    };
                }
                valid.then_some(half)
            } else {
                None
            }
        }
    };
    seen.remove(&v);
    result
}

/// Recover an exact stored scalar from an already-proved spill slot. A phi is
/// usable only if every edge supplies the same SSA source; cycles stay unproved.
fn mask_slot_source(
    f: &Func,
    m: &Masks,
    from: Val,
    lane: u8,
    seen: &mut HashSet<Val>,
) -> Option<Src> {
    if !seen.insert(from) {
        return None;
    }
    let source = match f.vals[from.0 as usize].def {
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            match m.lanes.get(&i.instr.at) {
                Some(LaneUse::SlotWrite { lane: written, .. }) if *written == lane => {
                    i.srcs.first()?.first().copied()
                }
                Some(LaneUse::SlotWrite { .. }) => {
                    let reg = f.vals[from.0 as usize].reg;
                    let (_, Src::Val(old)) = i.imps.iter().find(|(r, _)| *r == reg)? else {
                        return None;
                    };
                    mask_slot_source(f, m, *old, lane, seen)
                }
                _ => None,
            }
        }
        ValDef::Phi { block, index } => {
            let mut common = None;
            for (_, s) in &f.blocks[block].phis[index].args {
                let Src::Val(v) = s else { return None };
                let source = mask_slot_source(f, m, *v, lane, seen)?;
                if common.is_some_and(|s| s != source) {
                    return None;
                }
                common = Some(source);
            }
            common
        }
        ValDef::Arg => None,
    };
    seen.remove(&from);
    source
}

/// A wave64 mask is one lane bit stored twice by the emitter. Copies may relocate
/// either word, but a full-mask read needs the ordered halves of the same definition.
/// Paired phis are checked on every incoming edge; revisiting a pair closes a loop,
/// whose external inputs must still be grounded masks.
fn mask_pair(f: &Func, m: &Masks, lo: Src, hi: Src, seen: &mut HashSet<(Src, Src)>) -> bool {
    if let (Src::Const(a), Src::Const(b)) = (lo, hi) {
        return a == b && (a == 0 || a == u32::MAX);
    }
    if !seen.insert((lo, hi)) {
        return true;
    }
    // Every obligation is conjunctive: a failure aborts the entire query. Keep
    // successful pairs as well as cycle assumptions, so shared phi subgraphs are
    // visited once per query rather than expanded along exponentially many paths.
    (|| {
        // Strip moves one word at a time, including b64 moves and saved old EXEC.
        let source = |s: Src| -> Option<Src> {
            let Src::Val(v) = s else { return None };
            let ValDef::Inst { block, index } = f.vals[v.0 as usize].def else {
                return None;
            };
            let i = &f.blocks[block].insts[index];
            if let Some(LaneUse::SlotRead { lane, .. }) = m.lanes.get(&i.instr.at) {
                let Src::Val(from) = i.srcs.first()?.first()? else {
                    return None;
                };
                return mask_slot_source(f, m, *from, *lane, &mut HashSet::default());
            }
            let op = super::mask_op_of(i)?;
            let k = i.dsts.iter().position(|&(_, x)| x == v)?;
            if op.save && !op.wr && k < 2 {
                return i
                    .imps
                    .iter()
                    .find(|(r, _)| *r == if k == 0 { Reg::ExecLo } else { Reg::ExecHi })
                    .map(|(_, s)| *s);
            }
            if op.bit == super::Bit::Mov {
                return i.srcs.first()?.get(k).copied();
            }
            None
        };
        if let Some(s) = source(lo) {
            return mask_pair(f, m, s, hi, seen);
        }
        if let Some(s) = source(hi) {
            return mask_pair(f, m, lo, s, seen);
        }
        let (Src::Val(a), Src::Val(b)) = (lo, hi) else {
            return false;
        };
        if !m.is_mask(a) || !m.is_mask(b) {
            return false;
        }
        let (a, b) = (&f.vals[a.0 as usize], &f.vals[b.0 as usize]);
        match (a.def, b.def) {
            (ValDef::Arg, ValDef::Arg) => a.reg == Reg::ExecLo && b.reg == Reg::ExecHi,
            (
                ValDef::Inst {
                    block: ab,
                    index: ai,
                },
                ValDef::Inst {
                    block: bb,
                    index: bi,
                },
            ) => {
                if (ab, ai) != (bb, bi) {
                    return false;
                }
                let i = &f.blocks[ab].insts[ai];
                let mask_words: Vec<Val> = i
                    .dsts
                    .iter()
                    .filter(|(r, _)| !matches!(r, Reg::V(_) | Reg::Scc))
                    .map(|(_, v)| *v)
                    .collect();
                let ak = mask_words.iter().position(|&v| lo == Src::Val(v)).unwrap();
                let bk = mask_words.iter().position(|&v| hi == Src::Val(v)).unwrap();
                ak % 2 == 0 && bk == ak + 1
            }
            (
                ValDef::Phi {
                    block: ab,
                    index: ai,
                },
                ValDef::Phi {
                    block: bb,
                    index: bi,
                },
            ) => {
                let (a, b) = (&f.blocks[ab].phis[ai], &f.blocks[bb].phis[bi]);
                ab == bb
                    && a.args.len() == b.args.len()
                    && a.args.iter().all(|(edge, lo)| {
                        b.args
                            .iter()
                            .find(|(e, _)| e == edge)
                            .is_some_and(|(_, hi)| mask_pair(f, m, *lo, *hi, seen))
                    })
            }
            _ => false,
        }
    })()
}

/// Refuse full-mask reads whose two boolean representations need different lane bits.
/// This covers selectors, scalar operations and implicit EXEC/VCC reads, before any
/// branch classification or uniformity proof can assume the words are interchangeable.
pub(super) fn incoherent_mask_read(f: &Func, m: &Masks, i: &Inst) -> bool {
    let bad = |words: &[Src]| {
        words.len() == 2
            && words.iter().any(|s| m.is_mask_src(s))
            && !mask_pair(f, m, words[0], words[1], &mut HashSet::default())
    };
    // A bitwise mask result repeats the low scalar word for both halves. Ordinary
    // scalar inputs therefore need a proved all-zero/all-one pair too, even though
    // neither word was grounded as a mask by the typing fixpoint.
    if super::mask_op_of(i).is_some_and(|op| !op.copy)
        && super::mask_dsts(i).any(|v| m.is_mask(v))
        && i.srcs.iter().any(|words| !coherent_mask_words(f, m, words))
    {
        return true;
    }
    let reconstructs_words = matches!(
        m.lanes.get(&i.instr.at),
        Some(LaneUse::MaskFirst | LaneUse::MaskWord { .. })
    );
    (!reconstructs_words && i.srcs.iter().any(|words| bad(words)))
        || [(Reg::ExecLo, Reg::ExecHi), (Reg::VccLo, Reg::VccHi)]
            .iter()
            .any(|&(lo, hi)| {
                match (
                    i.imps.iter().find(|(r, _)| *r == lo),
                    i.imps.iter().find(|(r, _)| *r == hi),
                ) {
                    (Some((_, lo)), Some((_, hi))) => bad(&[*lo, *hi]),
                    _ => false,
                }
            })
}

pub(super) fn coherent_mask_words(f: &Func, m: &Masks, words: &[Src]) -> bool {
    words.len() == 2 && mask_pair(f, m, words[0], words[1], &mut HashSet::default())
}

/// Every mask dword still denotes its original console half; zero dwords are allowed.
fn canonical_mask(f: &Func, m: &Masks, inst: &Inst) -> bool {
    canonical_mask_at(f, m, inst, 0)
}

pub(super) fn canonical_mask_at(f: &Func, m: &Masks, inst: &Inst, operand: usize) -> bool {
    mask_operand(m, inst, operand)
        && inst.srcs[operand]
            .iter()
            .enumerate()
            .all(|(k, src)| match src {
                Src::Const(0) => true,
                Src::Val(v) => {
                    m.uniform.get(v) == Some(&None)
                        || mask_half(f, m, *v, &mut HashSet::default()) == Some(k as u8)
                }
                _ => false,
            })
}

/// Explain why a mask-data consumer was not accepted, without weakening the proof.
pub(super) fn mask_use_refusal(f: &Func, m: &Masks, i: &Inst) -> Option<String> {
    let name = i.instr.name();
    if name == "ds_swizzle_b32" {
        let reason = if i.instr.mem.gds {
            "GDS mode is not supported"
        } else {
            "source lanes under per-lane control flow are not proved"
        };
        return Some(format!("{name} ({reason})"));
    }
    if i.instr.dpp.is_some() || !i.srcs.iter().flatten().any(|s| m.is_mask_src(s)) {
        return None;
    }
    let reason = if name == "v_mov_b32" {
        if i.instr.sdwa.is_some() || i.instr.mods != Default::default() {
            "masked move modifiers are not supported"
        } else if matches!(i.srcs[0][0], Src::Val(v)
            if mask_half(f, m, v, &mut HashSet::default()).is_none())
        {
            "mask dword provenance is not proved"
        } else {
            "mask reconstruction under per-lane control flow is not proved"
        }
    } else if name.starts_with("s_ff1_i32_b") {
        if !canonical_mask(f, m, i) {
            "mask dword provenance is not proved"
        } else if m
            .lanes
            .values()
            .any(|u| matches!(u, LaneUse::LaneIndex { .. }))
        {
            "host ballot index mixed with console lane index"
        } else {
            "mask reconstruction under per-lane control flow is not proved"
        }
    } else {
        return None;
    };
    Some(format!("{name} ({reason})"))
}

/// The quad permutation of a `ds_swizzle_b32` or a DPP instruction, when it stays inside the
/// quad (the same on every quad, whatever the console lane of the quad).
fn quad_sel(i: &crate::shader::gfx10::Instr) -> Option<[u8; 4]> {
    use crate::shader::gfx10::DppKind;
    let pick = |ctrl: u32| [0, 1, 2, 3].map(|k| (ctrl >> (2 * k) & 3) as u8);
    if i.name() == "ds_swizzle_b32" {
        let off = i.mem.offset as u32 & 0xffff;
        if i.mem.gds || off >= 0xc000 {
            return None;
        }
        if off & 0x8000 != 0 {
            return Some(pick(off));
        }
        // bitmask mode within groups of 32: quad-local when the bits above the quad pass
        // through untouched
        let (and, or, xor) = (off & 31, off >> 5 & 31, off >> 10 & 31);
        if and & 0x1c != 0x1c || (or | xor) & 0x1c != 0 {
            return None;
        }
        return Some([0, 1, 2, 3].map(|k| (((k & and) | or) ^ xor) as u8 & 3));
    }
    let d = i.dpp.as_ref()?;
    if !matches!(i.enc, Enc::Vop1 | Enc::Vop2) {
        return None;
    }
    match d.kind {
        DppKind::Dpp16 => {
            // no per-row / per-bank disabling, no source modifiers
            let plain = d.row_mask == 0xf
                && d.bank_mask == 0xf
                && !(d.src0_neg || d.src0_abs || d.src1_neg || d.src1_abs);
            (plain && d.ctrl < 0x100).then(|| pick(u32::from(d.ctrl)))
        }
        DppKind::Dpp8 | DppKind::Dpp8Fi => {
            // each quad of the group of 8 reads inside itself, the same way
            let q = |h: usize| [0, 1, 2, 3].map(|k| d.sel[4 * h + k].wrapping_sub(4 * h as u8));
            (q(0) == q(1) && q(0).iter().all(|&s| s < 4)).then(|| q(0))
        }
    }
}

/// `a` is `b` or narrows it (`Masks::within`).
pub(super) fn narrows(m: &Masks, mut a: Val, b: Val) -> bool {
    loop {
        if a == b {
            return true;
        }
        match m.within.get(&a) {
            Some(&n) => a = n,
            None => return false,
        }
    }
}

/// The blocks whose phis may merge values the lanes of a lane-wise branch chose differently
/// (`.0`: the region of the branch up to and including its join), and the blocks whose
/// instructions may hold different values per lane when read after the region (`.1`: the
/// region of a branch inside a loop, whose lanes leave at different iterations), and the
/// blocks strictly inside a branch's region, without its join (`.2`).
fn divergent_blocks(f: &Func, m: &Masks) -> Divergent {
    let (mut phis, mut all, mut inside) =
        (HashSet::default(), HashSet::default(), HashSet::default());
    let mut loops = Vec::new();
    let pdom = post_idoms(f);
    for (d, blk) in f.blocks.iter().enumerate() {
        let Term::Branch { op, cond, .. } = &blk.term else {
            continue;
        };
        let BranchKind::Lane(t) = classify_branch(m, op, cond) else {
            continue;
        };
        let exec_val = |v: &Val| matches!(f.vals[v.0 as usize].reg, Reg::ExecLo | Reg::ExecHi);
        if t.vals
            .iter()
            .all(|v| m.uniform.contains_key(v) && !exec_val(v))
        {
            continue;
        }
        let join = pdom[d].filter(|&j| j < f.blocks.len());
        let mut seen = HashSet::default();
        let mut stack = blk.succs();
        while let Some(b) = stack.pop() {
            if Some(b) == join || !seen.insert(b) {
                continue;
            }
            stack.extend(f.blocks[b].succs());
        }
        let cyclic = seen.contains(&d);
        phis.extend(seen.iter().copied());
        inside.extend(seen.iter().copied());
        phis.extend(join);
        if cyclic {
            let mut region = seen.clone();
            region.insert(d);
            // the natural loop: the blocks of the region that reach the branch again. The
            // rest (exit blocks, code up to the join, or everything reachable without a
            // join) is after the loop.
            let mut cycle = HashSet::default();
            cycle.insert(d);
            let mut stack = vec![d];
            while let Some(b) = stack.pop() {
                for (p, pb) in f.blocks.iter().enumerate() {
                    if region.contains(&p) && !cycle.contains(&p) && pb.succs().contains(&b) {
                        cycle.insert(p);
                        stack.push(p);
                    }
                }
            }
            let mut with_join = region;
            with_join.extend(join);
            all.extend(with_join.iter().copied());
            loops.push((cycle, with_join));
        }
    }
    (phis, all, inside, loops)
}

/// What `divergent_blocks` finds: see its doc, and for each lane-wise branch inside a loop the
/// blocks of the loop (`.0`) and those plus the join (`.1`).
type Divergent = (HashSet<BlockId>, HashSet<BlockId>, HashSet<BlockId>, Loops);

/// The blocks of a loop with a lane-wise branch, and those plus the join after it.
type LoopBlocks = (HashSet<BlockId>, HashSet<BlockId>);
type Loops = Vec<LoopBlocks>;

fn is_store(inst: &Inst) -> bool {
    let n = inst.instr.name();
    matches!(
        inst.instr.enc,
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Ds
    ) && (n.contains("store") || n.contains("atomic") || n.starts_with("image_store"))
}

/// The workgroup-memory reads that no write of the program can reach, between the last
/// `s_barrier` (or the entry) and the read, nor between the read and the next barrier, on any
/// path: a console wave reads all its lanes in one instruction, so a read of one address gives
/// every lane one value. On a host that splits the wave, the halves read separately; nothing
/// may write the address in between, neither before the read (a half that ran earlier) nor
/// after it in program order (a half that runs later reads what the first wrote). A program
/// that is free of races between barriers has no such write unless one shares the barrier
/// interval with the read, which the walks treat as dirtying it.
pub(super) fn clean_lds_reads(f: &Func) -> HashSet<(BlockId, usize)> {
    let is_read = |i: &Inst| i.instr.enc == Enc::Ds && i.instr.name().starts_with("ds_read");
    // other DS instructions neither touch the memory (swizzles and permutes move registers)
    let writes = |i: &Inst| {
        let n = i.instr.name();
        i.instr.enc == Enc::Ds
            && !is_read(i)
            && !n.starts_with("ds_swizzle")
            && !n.starts_with("ds_permute")
            && !n.starts_with("ds_bpermute")
    };
    let barrier = |i: &Inst| i.instr.name() == "s_barrier";
    let n = f.blocks.len();
    let mut dirty_out = vec![false; n];
    loop {
        let mut changed = false;
        for (b, blk) in f.blocks.iter().enumerate() {
            let mut dirty = blk.preds.iter().any(|&p| dirty_out[p]);
            for i in &blk.insts {
                if barrier(i) {
                    dirty = false;
                } else if writes(i) {
                    dirty = true;
                }
            }
            if dirty && !dirty_out[b] {
                dirty_out[b] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Backward: is an LDS write reachable from the start of block b before a barrier? A
    // console wave reads then writes the address in program order, but a host half that runs
    // later reads what the half before it wrote.
    let mut write_in = vec![false; n];
    loop {
        let mut changed = false;
        for (b, blk) in f.blocks.iter().enumerate().rev() {
            let mut ahead = blk.succs().iter().any(|&s| write_in[s]);
            for i in blk.insts.iter().rev() {
                if barrier(i) {
                    ahead = false;
                } else if writes(i) {
                    ahead = true;
                }
            }
            if ahead && !write_in[b] {
                write_in[b] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut clean = HashSet::default();
    for (b, blk) in f.blocks.iter().enumerate() {
        let mut dirty = blk.preds.iter().any(|&p| dirty_out[p]);
        let mut ahead = vec![false; blk.insts.len()];
        let mut w = blk.succs().iter().any(|&s| write_in[s]);
        for (k, i) in blk.insts.iter().enumerate().rev() {
            ahead[k] = w;
            if barrier(i) {
                w = false;
            } else if writes(i) {
                w = true;
            }
        }
        for (k, i) in blk.insts.iter().enumerate() {
            if barrier(i) {
                dirty = false;
            } else if writes(i) {
                dirty = true;
            } else if is_read(i) && !dirty && !ahead[k] {
                clean.insert((b, k));
            }
        }
    }
    clean
}

/// A derivative-free sample or gather of a sampled image: a sample is derivative-free with an
/// explicit level (`_l`, `_lz`) or gradients (`_d`) and no implicit-derivative modifier (`_b`,
/// `_cl`). A sampled image is read-only during a dispatch, unlike a storage image.
pub(super) fn is_sampled_load(inst: &Inst) -> bool {
    let n = inst.instr.name();
    if inst.instr.enc != Enc::Mimg {
        return false;
    }
    let Some(rest) = n
        .strip_prefix("image_sample_")
        .or_else(|| n.strip_prefix("image_gather4_"))
    else {
        return false;
    };
    let toks: Vec<&str> = rest.split('_').collect();
    let explicit = toks.iter().any(|t| matches!(*t, "l" | "lz" | "d"));
    explicit && !toks.iter().any(|t| matches!(*t, "b" | "cl" | "bias"))
}

/// A vector load whose result is the same for every lane that gives it the same address and
/// resource: buffer and global loads, and image loads and fetches without derivatives.
fn is_pure_load(inst: &Inst) -> bool {
    let n = inst.instr.name();
    match inst.instr.enc {
        Enc::Mubuf => n.starts_with("buffer_load"),
        Enc::Mtbuf => n.starts_with("tbuffer_load"),
        Enc::Flat => n.starts_with("global_load"),
        Enc::Mimg => {
            n.starts_with("image_load") || n == "image_get_resinfo" || is_sampled_load(inst)
        }
        _ => false,
    }
}

/// Where a value is guaranteed the same in every lane: all lanes of the wave, or the lanes an
/// EXEC value holds (what is left of the lanes outside it is an older value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dom {
    Full,
    Exec(Val),
}

/// The lanes of `e` are all among those of `d`.
pub(super) fn covers(m: &Masks, d: Dom, e: Dom) -> bool {
    match (d, e) {
        (Dom::Full, _) => true,
        (Dom::Exec(s), Dom::Exec(x)) => narrows(m, x, s),
        (Dom::Exec(_), Dom::Full) => false,
    }
}

/// The smaller of two domains when one holds the other.
fn meet(m: &Masks, a: Dom, b: Dom) -> Option<Dom> {
    if covers(m, a, b) {
        Some(b)
    } else if covers(m, b, a) {
        Some(a)
    } else {
        None
    }
}

/// The lanes an instruction runs for: all of them under the entry EXEC or a constant all-ones
/// one, else the lanes of its EXEC value. `None` when it has no EXEC (or a partial constant).
pub(super) fn exec_dom(f: &Func, inst: &Inst) -> Option<Dom> {
    match inst.imps.iter().find(|(r, _)| *r == Reg::ExecLo)?.1 {
        Src::Const(c) => (c == u32::MAX).then_some(Dom::Full),
        Src::Val(x) => Some(match f.vals[x.0 as usize].def {
            ValDef::Arg => Dom::Full,
            _ => Dom::Exec(x),
        }),
        _ => None,
    }
}

/// The mask `s` is the same in every lane of `e`.
fn mask_uniform_over(f: &Func, m: &Masks, e: Dom, s: &Src) -> bool {
    match s {
        Src::Const(c) => *c == 0 || *c == u32::MAX,
        Src::Undef => true,
        Src::Val(x) => match m.uniform.get(x) {
            Some(None) => true,
            Some(Some(r)) => {
                let d = match f.vals[r.0 as usize].def {
                    ValDef::Arg => Dom::Full,
                    _ => Dom::Exec(*r),
                };
                covers(m, d, e)
            }
            None => false,
        },
        _ => false,
    }
}

/// Where each VGPR value is the same in every lane (by `Val`; `None`: not uniform): the
/// optimistic fixpoint of the rules of design item 1. A value that is not a VGPR is uniform
/// (scalar code is, once speculation is in) unless it is a mask.
pub(super) fn uniform_vals(
    f: &Func,
    m: &Masks,
    sections: &HashMap<usize, LaneUse>,
) -> Vec<Option<Dom>> {
    uniform_fixpoint(f, m, sections, false).0
}

/// Values that are the same in every lane of the loop that holds their definition, read inside
/// it: a lane-wise branch in a loop lets lanes leave at different iterations, so a value
/// defined there differs per lane for a reader after the loop (`uniform_vals` gives `None`),
/// but the lanes still active inside it are on the same iteration and ran the definition
/// together. A use is covered when it sits in every such loop its operands are defined in.
pub(super) struct LoopUniform {
    vals: Vec<Option<Dom>>,
    loops: Loops,
}

impl LoopUniform {
    pub(super) fn compute(f: &Func, m: &Masks, sections: &HashMap<usize, LaneUse>) -> Self {
        let (vals, loops) = uniform_fixpoint(f, m, sections, true);
        LoopUniform { vals, loops }
    }

    /// `v` read in block `at`, by an instruction running under `e`.
    pub(super) fn holds(&self, f: &Func, m: &Masks, v: Val, at: BlockId, e: Option<Dom>) -> bool {
        let Some(d) = self.vals[v.0 as usize] else {
            return false;
        };
        let ok = match f.vals[v.0 as usize].def {
            ValDef::Inst { block, .. } => def_visible(&self.loops, block, at),
            _ => true,
        };
        ok && match e {
            Some(e) => covers(m, d, e),
            None => d == Dom::Full,
        }
    }
}

/// A value defined in `def` is the same for the active lanes of every loop of a lane-wise
/// branch that holds `def`, read in `at`: `at` is in those loops too, and `def` is not in the
/// join after one of them.
fn def_visible(loops: &[(HashSet<BlockId>, HashSet<BlockId>)], def: BlockId, at: BlockId) -> bool {
    loops.iter().all(|(cycle, with_join)| {
        if !with_join.contains(&def) {
            true
        } else {
            cycle.contains(&def) && cycle.contains(&at)
        }
    })
}

/// `loose`: see `LoopUniform`. The second result is the loops of lane-wise branches.
fn uniform_fixpoint(
    f: &Func,
    m: &Masks,
    sections: &HashMap<usize, LaneUse>,
    loose: bool,
) -> (Vec<Option<Dom>>, Loops) {
    let (div_phis, div_all, _, loops) = divergent_blocks(f, m);
    let mut uni: Vec<Option<Dom>> = f
        .vals
        .iter()
        .enumerate()
        .map(|(n, info)| {
            (!m.masks.contains(&Val(n as u32)) && info.reg != Reg::Null).then_some(Dom::Full)
        })
        .collect();
    // stores before each load, per block
    let mut store_before: HashSet<(BlockId, usize)> = HashSet::default();
    for (b, blk) in f.blocks.iter().enumerate() {
        let mut stored = false;
        for (k, inst) in blk.insts.iter().enumerate() {
            if stored {
                store_before.insert((b, k));
            }
            stored |= is_store(inst);
        }
    }
    let lds_clean = clean_lds_reads(f);
    loop {
        let mut changed = false;
        for (n, info) in f.vals.iter().enumerate() {
            let Some(cur) = uni[n] else { continue };
            if !matches!(info.reg, Reg::V(_)) {
                continue;
            }
            let new = match info.def {
                ValDef::Arg => f.uniform_args.contains(&info.reg).then_some(Dom::Full),
                ValDef::Phi { block, index } => {
                    if div_phis.contains(&block) || div_all.contains(&block) {
                        None
                    } else {
                        let mut acc = Some(Dom::Full);
                        for (_, s) in &f.blocks[block].phis[index].args {
                            if let Src::Val(x) = s {
                                let seen_here = match f.vals[x.0 as usize].def {
                                    ValDef::Inst { block: bd, .. } if loose => {
                                        def_visible(&loops, bd, block)
                                    }
                                    _ => true,
                                };
                                acc = match (acc, uni[x.0 as usize]) {
                                    (Some(a), Some(d)) if seen_here => meet(m, a, d),
                                    _ => None,
                                };
                            }
                        }
                        acc
                    }
                }
                ValDef::Inst { block, index } => {
                    let inst = &f.blocks[block].insts[index];
                    // a reduction ran on every lane: they all keep the value they start with,
                    // its result
                    if let Some(LaneUse::WaveOut {
                        scan: Scan::Reduce, ..
                    }) = sections.get(&inst.instr.at)
                    {
                        continue;
                    }
                    // loose: a block of a loop is fine, the join after one is not
                    let region_ok = if loose {
                        def_visible(&loops, block, block)
                    } else {
                        !div_all.contains(&block)
                    };
                    inst_uniform(
                        f,
                        m,
                        inst,
                        &uni,
                        region_ok,
                        store_before.contains(&(block, index)),
                        lds_clean.contains(&(block, index)),
                        loose.then_some((&loops[..], block)),
                    )
                }
            };
            let new = new.and_then(|d| meet(m, cur, d));
            if new != Some(cur) {
                uni[n] = new;
                changed = true;
            }
        }
        if !changed {
            return (uni, loops);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn inst_uniform(
    f: &Func,
    m: &Masks,
    inst: &Inst,
    uni: &[Option<Dom>],
    region_ok: bool,
    after_store: bool,
    lds_clean: bool,
    // loose: the loops of lane-wise branches and the block of the instruction
    loose: Option<(&[LoopBlocks], BlockId)>,
) -> Option<Dom> {
    let i = &inst.instr;
    let n = i.name();
    if !region_ok || i.dpp.is_some() {
        return None;
    }
    let alu = matches!(
        i.enc,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc
    );
    let load = is_pure_load(inst) || lds_clean;
    if (load && after_store)
        || !(alu || load)
        || n.starts_with("v_mbcnt")
        || n.starts_with("v_movrel")
        || n.starts_with("v_permlane")
        || n.starts_with("v_writelane")
        || n.starts_with("v_readlane")
    {
        return None;
    }
    // the result holds on the lanes the instruction runs for, whatever the others keep
    let e = exec_dom(f, inst)?;
    let mask_pos = takes_lane_mask(n).then(|| inst.srcs.len().saturating_sub(1));
    for (k, s) in inst.srcs.iter().enumerate() {
        for d in s {
            let Src::Val(x) = d else { continue };
            if m.masks.contains(x) {
                if mask_pos != Some(k) || !mask_uniform_over(f, m, e, d) {
                    return None;
                }
            } else if !uni[x.0 as usize].is_some_and(|d| covers(m, d, e)) {
                return None;
            } else if let (Some((loops, at)), ValDef::Inst { block, .. }) =
                (loose, f.vals[x.0 as usize].def)
            {
                if !def_visible(loops, block, at) {
                    return None;
                }
            }
        }
    }
    for (r, s) in &inst.imps {
        if let Src::Val(x) = s {
            if m.masks.contains(x) && !is_exec(*r) && !mask_uniform_over(f, m, e, s) {
                return None;
            }
        }
    }
    Some(e)
}

/// What the writes a `v_readlane` of `lane` can see put in the slot, starting from the VGPR
/// value `from`: (a lane mask, a plain dword).
fn slot_kinds(f: &Func, m: &Masks, from: Val, lane: u8) -> (bool, bool) {
    let (mut mask, mut dword) = (false, false);
    let mut seen = HashSet::default();
    let mut work = vec![from];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        let mut follow = |s: &Src| {
            if let Src::Val(x) = s {
                work.push(*x);
            }
        };
        match f.vals[v.0 as usize].def {
            ValDef::Arg => {}
            ValDef::Phi { block, index } => {
                for (_, s) in &f.blocks[block].phis[index].args {
                    follow(s);
                }
            }
            ValDef::Inst { block, index } => {
                let inst = &f.blocks[block].insts[index];
                if inst.instr.name() != "v_writelane_b32" {
                    // a whole-wave section's temporary: what the read sees is no spilled scalar
                    return (true, true);
                }
                let written = inst.srcs.get(1).and_then(|s| s.first());
                if matches!(written, Some(Src::Const(c)) if lane_index(f, *c) == lane) {
                    let src = inst.srcs[0].first();
                    if matches!(src, Some(Src::Val(x)) if m.masks.contains(x)) {
                        mask = true;
                    } else {
                        dword = true;
                    }
                } else {
                    // another lane: this one keeps what the old value held
                    let reg = f.vals[v.0 as usize].reg;
                    for (r, s) in &inst.imps {
                        if *r == reg {
                            follow(s);
                        }
                    }
                }
            }
        }
    }
    (mask, dword)
}

/// A constant lane operand, as the hardware reads it.
fn lane_index(f: &Func, c: u32) -> u8 {
    (c & if f.wave32 { 31 } else { 63 }) as u8
}

/// The VGPRs that only spill SGPRs: every definition is `v_writelane` at a constant lane and
/// every read is `v_readlane` at a constant lane (and nothing else names them). Also the
/// results of the `v_readlane`s that give a lane mask back (spilled EXEC and VCC dwords): a
/// read that may see a mask or a plain dword depending on the path refuses the VGPR.
pub(super) fn slot_vgprs(
    f: &Func,
    m: &Masks,
    spans: &[(BlockId, usize, usize)],
) -> (HashSet<u16>, HashSet<Val>) {
    let (mut good, mut bad) = (HashSet::default(), HashSet::default());
    // (vgpr, lane, the value read, the result) of each `v_readlane` of a candidate
    let mut reads: Vec<(u16, u8, Val, Val)> = Vec::new();
    let vgpr = |r: Reg| match r {
        Reg::V(k) => Some(k),
        _ => None,
    };
    let reg_of = |x: &Val| f.vals[x.0 as usize].reg;
    let lane_of = |inst: &Inst, k: usize| match inst.srcs.get(k).and_then(|s| s.first()) {
        Some(Src::Const(c)) => Some(lane_index(f, *c)),
        _ => None,
    };
    for &(r, _) in &f.args {
        bad.extend(vgpr(r));
    }
    for (b, blk) in f.blocks.iter().enumerate() {
        for (k, inst) in blk.insts.iter().enumerate() {
            let n = inst.instr.name();
            // the temporaries of a whole-wave section: `slot_kinds` refuses a slot read that
            // can see one
            if spans
                .iter()
                .any(|&(sb, a, end)| sb == b && k > a && k < end)
            {
                continue;
            }
            if n == "v_writelane_b32" && lane_of(inst, 1).is_some() && inst.dsts.len() == 1 {
                // the scalar spilled is a plain dword or a lane mask, not a VGPR
                let src = inst.srcs[0].first();
                let is_vgpr = matches!(src, Some(Src::Val(x)) if vgpr(reg_of(x)).is_some());
                let k = vgpr(inst.dsts[0].0);
                match (k, is_vgpr) {
                    (Some(k), false) => {
                        good.insert(k);
                    }
                    _ => bad.extend(k),
                }
                // the old value of the slot is an implicit read of the same register
                for (r, _) in &inst.imps {
                    if vgpr(*r) != k {
                        bad.extend(vgpr(*r));
                    }
                }
                continue;
            }
            if let ("v_readlane_b32", Some(lane)) = (n, lane_of(inst, 1)) {
                if let Some(Src::Val(x)) = inst.srcs[0].first() {
                    if let Some(k) = vgpr(reg_of(x)) {
                        good.insert(k);
                        reads.extend(inst.dsts.first().map(|d| (k, lane, *x, d.1)));
                    }
                }
                bad.extend(inst.imps.iter().filter_map(|(r, _)| vgpr(*r)));
                bad.extend(inst.dsts.iter().filter_map(|d| vgpr(d.0)));
                continue;
            }
            bad.extend(inst.dsts.iter().filter_map(|d| vgpr(d.0)));
            bad.extend(inst.imps.iter().filter_map(|d| vgpr(d.0)));
            for s in inst.srcs.iter().flatten() {
                if let Src::Val(x) = s {
                    bad.extend(vgpr(reg_of(x)));
                }
            }
        }
    }
    let mut masks = Vec::new();
    for (k, lane, from, result) in reads {
        match slot_kinds(f, m, from, lane) {
            (true, true) => {
                bad.insert(k);
            }
            (true, false) => masks.push((k, result)),
            _ => {}
        }
    }
    let slots: HashSet<u16> = good.difference(&bad).copied().collect();
    let masks = masks
        .into_iter()
        .filter(|(k, _)| slots.contains(k))
        .map(|(_, v)| v)
        .collect();
    (slots, masks)
}

/// An EXEC word that is the wave's entry EXEC (or all ones). Save/restore sections remain the
/// responsibility of the reduction analysis.
fn exec_word_whole(f: &Func, s: Src) -> bool {
    match s {
        Src::Const(c) => c == u32::MAX,
        Src::Val(v) => matches!(f.vals[v.0 as usize].def, ValDef::Arg),
        _ => false,
    }
}

/// `v` is the entry value of an EXEC word, possibly saved to and restored from scalar registers
/// by moves and `s_*_saveexec` (the shape of a reconverging lane-wise branch). Phis, loops and
/// every other definition are not followed.
fn restored_entry_exec(f: &Func, v: Val, want: Reg, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let info = f.vals[v.0 as usize];
    match info.def {
        // the entry value of the very half being restored, not of the other one
        ValDef::Arg => info.reg == want,
        ValDef::Inst { block, index } => {
            let inst = &f.blocks[block].insts[index];
            let n = inst.instr.name();
            let Some(k) = inst.dsts.iter().position(|&(_, d)| d == v) else {
                return false;
            };
            let is_exec = |r: Reg| matches!(r, Reg::ExecLo | Reg::ExecHi);
            if matches!(n, "s_mov_b32" | "s_mov_b64") {
                return match inst.srcs.first().and_then(|w| w.get(k)) {
                    Some(Src::Val(u)) => restored_entry_exec(f, *u, want, depth - 1),
                    _ => false,
                };
            }
            // `s_*_saveexec` writes the EXEC it read to its scalar destination.
            if n.contains("saveexec") && !is_exec(inst.dsts[k].0) {
                let words: Vec<_> = inst.imps.iter().filter(|(r, _)| is_exec(*r)).collect();
                return match words.get(k) {
                    Some((_, Src::Val(u))) => restored_entry_exec(f, *u, want, depth - 1),
                    _ => false,
                };
            }
            false
        }
        ValDef::Phi { .. } => false,
    }
}

/// `inst` runs with the entry EXEC, restored if need be: every lane of the wave is active and
/// reaches it.
fn exec_whole(f: &Func, inst: &Inst) -> bool {
    let exec: Vec<_> = inst
        .imps
        .iter()
        .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
        .collect();
    exec.len() == if f.wave32 { 1 } else { 2 }
        && exec.iter().all(|(r, s)| match *s {
            Src::Const(c) => c == u32::MAX,
            Src::Val(v) => restored_entry_exec(f, v, *r, 8),
            _ => false,
        })
}

/// The meaning of a cross-lane-by-nature instruction under items 1-4, when it has one.
pub(super) fn lane_use(
    f: &Func,
    m: &Masks,
    slots: &HashSet<u16>,
    inst: &Inst,
    eq_cmps: &[Vec<Src>],
    first_set: &HashSet<Val>,
) -> Option<LaneUse> {
    let i = &inst.instr;
    let n = i.name();
    if let Some(sel) = quad_sel(i) {
        return Some(LaneUse::Quad { sel });
    }
    if n == "ds_swizzle_b32" {
        return (!i.mem.gds).then_some(LaneUse::Swizzle {
            offset: i.mem.offset as u16,
        });
    }
    if let Some(d) = i.dpp {
        let exec: Vec<_> = inst
            .imps
            .iter()
            .filter(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
            .collect();
        if n == "v_mov_b32"
            && d.kind == crate::shader::gfx10::DppKind::Dpp16
            && (0x111..=0x11f).contains(&d.ctrl)
            && d.row_mask == 15
            && d.bank_mask == 15
            && !(d.src0_neg || d.src0_abs || d.src1_neg || d.src1_abs)
            && exec.len() == if f.wave32 { 1 } else { 2 }
            && exec.iter().all(|(_, s)| exec_word_whole(f, *s))
        {
            return Some(LaneUse::RowShift {
                amount: (d.ctrl & 15) as u8,
                zero: d.bound_ctrl,
            });
        }
        return None;
    }
    let src = |k: usize| inst.srcs.get(k).and_then(|v| v.first()).copied();
    if n == "v_mov_b32"
        && matches!(src(0), Some(Src::Val(v)) if m.masks.contains(&v)
            && m.uniform.get(&v) == Some(&None))
    {
        return Some(LaneUse::MaskDword);
    }
    if n == "v_mov_b32" && i.sdwa.is_none() && i.mods == Default::default() {
        if let Some(Src::Val(v)) = src(0) {
            if m.masks.contains(&v) {
                return mask_half(f, m, v, &mut HashSet::default())
                    .map(|half| LaneUse::MaskWord { half });
            }
        }
    }
    let lane_of = |s: Option<Src>| match s {
        Some(Src::Const(c)) => Some((c & if f.wave32 { 31 } else { 63 }) as u8),
        _ => None,
    };
    // the value is the same in every lane this instruction runs for
    let uniform = |s: Option<Src>| match s {
        // `v_readlane` has no EXEC: it reads the lane whatever is active, so every lane must
        // hold the value
        Some(Src::Val(v)) => match (m.uniform_vals[v.0 as usize], exec_dom(f, inst)) {
            (Some(d), Some(e)) => covers(m, d, e),
            (Some(Dom::Full), None) => true,
            _ => false,
        },
        Some(_) => true,
        None => false,
    };
    if n == "v_writelane_b32" {
        let k = match inst.dsts.first() {
            Some((Reg::V(k), _)) if slots.contains(k) => *k,
            _ => return None,
        };
        return lane_of(src(1)).map(|lane| LaneUse::SlotWrite { vgpr: k, lane });
    }
    if n == "v_readlane_b32" {
        if let Some(Src::Val(v)) = src(0) {
            if let Reg::V(k) = f.vals[v.0 as usize].reg {
                if slots.contains(&k) {
                    return lane_of(src(1)).map(|lane| LaneUse::SlotRead { vgpr: k, lane });
                }
            }
        }
        if uniform(src(0)) {
            return Some(LaneUse::Copy);
        }
        if matches!(src(1), Some(Src::Val(v)) if first_set.contains(&v)) {
            return Some(LaneUse::ReadHostLane);
        }
        return lane_of(src(1)).map(|lane| LaneUse::ReadLane { lane });
    }
    if matches!(
        n,
        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
    ) {
        let eq = n.contains("_eq_");
        let zero = |k: usize| {
            inst.srcs
                .get(k)
                .is_some_and(|d| d.iter().all(|s| matches!(s, Src::Const(0))))
        };
        if mask_operand(m, inst, 0) && mask_operand(m, inst, 1) {
            return Some(LaneUse::MasksEqual { eq });
        }
        if (mask_operand(m, inst, 0) && zero(1)) || (zero(0) && mask_operand(m, inst, 1)) {
            return Some(LaneUse::MaskZero { eq });
        }
        return None;
    }
    if n.starts_with("s_bcnt1_i32_b") && mask_operand(m, inst, 0) {
        return Some(LaneUse::BallotCount);
    }
    if n.starts_with("s_ff1_i32_b") && mask_operand(m, inst, 0) {
        if inst
            .dsts
            .first()
            .is_some_and(|(_, v)| first_set.contains(v))
        {
            return Some(LaneUse::FirstSet);
        }
        return canonical_mask(f, m, inst).then_some(LaneUse::MaskFirst);
    }
    if (n == "v_mbcnt_lo_u32_b32" || n == "v_mbcnt_hi_u32_b32") && mask_operand(m, inst, 0) {
        let hi = n == "v_mbcnt_hi_u32_b32";
        // the high half only follows the low one of the same count
        let after_lo = match src(1) {
            Some(Src::Val(x)) => match f.vals[x.0 as usize].def {
                ValDef::Inst { block, index } => {
                    let d = &f.blocks[block].insts[index];
                    d.instr.name() == "v_mbcnt_lo_u32_b32" && mask_operand(m, d, 0)
                }
                _ => false,
            },
            _ => false,
        };
        return (!hi || after_lo).then_some(LaneUse::Rank { hi });
    }
    if n.starts_with("v_readfirstlane") {
        if uniform(src(0)) {
            return Some(LaneUse::Copy);
        }
        let (Some(Src::Val(v)), Some((_, res))) = (src(0), inst.dsts.first()) else {
            return None;
        };
        let waterfall = eq_cmps
            .iter()
            .any(|s| s.contains(&Src::Val(v)) && s.contains(&Src::Val(*res)));
        return Some(if waterfall {
            LaneUse::Waterfall
        } else {
            LaneUse::FirstLane
        });
    }
    if n == "v_mbcnt_lo_u32_b32" || n == "v_mbcnt_hi_u32_b32" {
        return (src(0) == Some(Src::Const(u32::MAX))).then_some(LaneUse::LaneIndex {
            hi: n == "v_mbcnt_hi_u32_b32",
        });
    }
    None
}

/// The operand lists of every `v_cmp_eq` / `v_cmpx_eq` (waterfall detection).
pub(super) fn eq_compares(f: &Func) -> Vec<Vec<Src>> {
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|u| {
            let n = u.instr.name();
            n.starts_with("v_cmp_eq") || n.starts_with("v_cmpx_eq")
        })
        .map(|u| u.srcs.iter().flatten().copied().collect())
        .collect()
}

/// The compares that ask whether the lane is the first EXEC lets run, and the `s_ff1`
/// instructions read only by them (byte offsets): `v_cmp(x)_eq_{i32,u32}` of
/// `s_ff1_i32_b32(e)` and `v_mbcnt_lo_u32_b32(-1, 0)`, where `e` is the EXEC the compare runs
/// under. Only in wave32 programs (a wave64 index needs `v_mbcnt_hi` and both mask halves).
fn first_active_compares(f: &Func) -> (Vec<usize>, Vec<usize>) {
    let def = |s: &Src| match s {
        Src::Val(v) => match f.vals[v.0 as usize].def {
            ValDef::Inst { block, index } => Some((*v, &f.blocks[block].insts[index])),
            _ => None,
        },
        _ => None,
    };
    // (compare, its s_ff1 value, the s_ff1's offset)
    let mut pairs: Vec<(usize, Val, usize)> = Vec::new();
    if !f.wave32 {
        return (Vec::new(), Vec::new());
    }
    for inst in f.blocks.iter().flat_map(|b| &b.insts) {
        let n = inst.instr.name();
        let eq = n.starts_with("v_cmp_eq_") || n.starts_with("v_cmpx_eq_");
        if !eq || !(n.contains("_i32") || n.contains("_u32")) || inst.instr.sdwa.is_some() {
            continue;
        }
        let exec = inst
            .imps
            .iter()
            .find(|(r, _)| *r == Reg::ExecLo)
            .map(|p| p.1);
        let [Some(a), Some(b)] = [0, 1].map(|k| inst.srcs.get(k).and_then(|d| d.first())) else {
            continue;
        };
        let pick = |x: &Src, y: &Src| {
            let (fv, ff1) = def(x)?;
            let (_, mb) = def(y)?;
            let ff1_ok = ff1.instr.name() == "s_ff1_i32_b32"
                && ff1.srcs.first().map(Vec::as_slice) == exec.as_ref().map(std::slice::from_ref);
            let mb_ok = mb.instr.name() == "v_mbcnt_lo_u32_b32"
                && mb.srcs.len() == 2
                && mb.srcs[0].first() == Some(&Src::Const(u32::MAX))
                && mb.srcs[1].first() == Some(&Src::Const(0));
            (ff1_ok && mb_ok).then_some((fv, ff1.instr.at))
        };
        if let Some((fv, at)) = pick(a, b).or_else(|| pick(b, a)) {
            pairs.push((inst.instr.at, fv, at));
        }
    }
    // a value read by anything else would still carry a host or console lane number: drop
    // such pairs until the rest only feed each other's compares
    loop {
        let ok: HashSet<usize> = pairs.iter().map(|p| p.0).collect();
        let before = pairs.len();
        pairs.retain(|(_, fv, _)| reaches_only(f, *fv, &ok));
        if pairs.len() == before {
            break;
        }
    }
    let unused: BTreeSet<usize> = pairs.iter().map(|p| p.2).collect();
    (
        pairs.iter().map(|p| p.0).collect(),
        unused.into_iter().collect(),
    )
}

/// Whether every read of `v` is an operand of one of the instructions at `ok`, or carries it
/// on without looking at it: the preserved old value of a register an instruction writes
/// (lanes EXEC leaves alone) or a phi, whose own results reach only such reads too.
fn reaches_only(f: &Func, v: Val, ok: &HashSet<usize>) -> bool {
    let mut work = vec![v];
    let mut seen = HashSet::default();
    while let Some(x) = work.pop() {
        if !seen.insert(x) {
            continue;
        }
        let me = Src::Val(x);
        for blk in &f.blocks {
            for p in &blk.phis {
                if p.args.iter().any(|(_, a)| *a == me) {
                    work.push(p.dst);
                }
            }
            for inst in &blk.insts {
                if inst.srcs.iter().flatten().any(|s| *s == me) && !ok.contains(&inst.instr.at) {
                    return false;
                }
                for (r, s) in &inst.imps {
                    if *s != me {
                        continue;
                    }
                    match inst.dsts.iter().find(|(d, _)| d == r) {
                        Some(&(_, d)) => work.push(d),
                        None => return false,
                    }
                }
            }
            if let Term::Branch { cond, .. } = &blk.term {
                if cond.iter().any(|(_, s)| *s == me) {
                    return false;
                }
            }
        }
        if work.len() + seen.len() > 64 {
            return false;
        }
    }
    true
}

/// Items 1-4 for every instruction that is cross-lane by nature: the `LaneUse`s found, by the
/// byte offset of the instruction.
pub(super) fn lane_uses(f: &Func, m: &Masks, slots: &HashSet<u16>) -> HashMap<usize, LaneUse> {
    let eq = eq_compares(f);
    // `s_ff1` of a mask whose result is only ever the lane of a `v_readlane`
    let reads = count_reads(f);
    let mut first_set = HashSet::default();
    for blk in &f.blocks {
        for inst in &blk.insts {
            if inst.instr.name().starts_with("s_ff1_i32_b") && mask_operand(m, inst, 0) {
                if let Some(&(_, v)) = inst.dsts.first() {
                    let n = reads.all.get(&v).copied().unwrap_or(0);
                    if n == reads.as_lane.get(&v).copied().unwrap_or(0) {
                        first_set.insert(v);
                    }
                }
            }
        }
    }
    let mut out = HashMap::default();
    let mut regions = None;
    let mut loop_uniform: Option<LoopUniform> = None;
    for (b, blk) in f.blocks.iter().enumerate() {
        for inst in &blk.insts {
            if let Some(mut u) = lane_use(f, m, slots, inst, &eq, &first_set) {
                // a read of a value the lanes of its loop agree on is a copy there
                if matches!(u, LaneUse::FirstLane)
                    && inst.instr.name().starts_with("v_readfirstlane")
                {
                    if let Some(Some(Src::Val(v))) = inst.srcs.first().map(|s| s.first().copied()) {
                        let lu = loop_uniform
                            .get_or_insert_with(|| LoopUniform::compute(f, m, &HashMap::default()));
                        if lu.holds(f, m, v, b, exec_dom(f, inst)) {
                            u = LaneUse::Copy;
                        }
                    }
                }
                // Keep quad-local operations supported under lane-wise flow. These
                // region sets include the join to reject divergent phis; membership
                // alone does not make a quad source unavailable.
                if matches!(
                    u,
                    LaneUse::RowShift { .. }
                        | LaneUse::MaskFirst
                        | LaneUse::MaskWord { .. }
                        | LaneUse::Swizzle { .. }
                ) {
                    let (divergent, looping, inside, _) =
                        regions.get_or_insert_with(|| divergent_blocks(f, m));
                    // A swizzle after the join of a lane-wise branch whose EXEC was restored
                    // to the entry value runs on every lane, each with its own register.
                    let rejoined = matches!(u, LaneUse::Swizzle { .. })
                        && !inside.contains(&b)
                        && exec_whole(f, inst);
                    if (divergent.contains(&b) && !rejoined) || looping.contains(&b) {
                        continue;
                    }
                }
                out.insert(inst.instr.at, u);
            }
        }
    }
    let (compares, unused) = first_active_compares(f);
    out.extend(compares.into_iter().map(|at| (at, LaneUse::FirstActive)));
    out.extend(unused.into_iter().map(|at| (at, LaneUse::Unused)));
    // a ballot numbers the host's lanes: those numbers never meet a console lane index
    if out.values().any(|u| matches!(u, LaneUse::LaneIndex { .. })) {
        out.retain(|_, u| {
            !matches!(
                u,
                LaneUse::FirstSet | LaneUse::ReadHostLane | LaneUse::Rank { .. }
            )
        });
    }
    out
}

/// Where the lanes an EXEC (or a mask built from it) holds come from, in a pixel program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecClass {
    /// Narrower than the entry EXEC: only the live (covered, not demoted) lanes. Host helper
    /// invocations are outside it.
    Exact,
    /// Built by `s_wqm`: every lane of a quad with a live lane, helpers included. The host
    /// helpers (`MaximallyReconvergesKHR`) are those lanes.
    Wqm,
    /// Neither is proved.
    Unknown,
}

fn join(a: Option<ExecClass>, b: Option<ExecClass>) -> Option<ExecClass> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) if x == y => Some(x),
        _ => Some(ExecClass::Unknown),
    }
}

/// The class of every mask dword that is an EXEC value, a copy of one, or a lane compare made
/// under one. Optimistic fixpoint: a value starts unknown to the pass and only moves up.
pub(super) fn exec_classes(f: &Func, m: &Masks) -> HashMap<Val, ExecClass> {
    use ExecClass::*;
    let mut out: HashMap<Val, ExecClass> = HashMap::default();
    for &(r, v) in &f.args {
        out.insert(v, if is_exec(r) { Exact } else { Unknown });
    }
    // `None`: a constant (neutral) or a mask value the pass has not reached yet
    let class = |out: &HashMap<Val, ExecClass>, s: &Src| -> Option<ExecClass> {
        match s {
            Src::Const(_) | Src::Undef => None,
            Src::Val(v) => match out.get(v) {
                Some(c) => Some(*c),
                None if m.masks.contains(v)
                    && matches!(
                        f.vals[v.0 as usize].def,
                        ValDef::Inst { .. } | ValDef::Phi { .. }
                    ) =>
                {
                    None
                }
                None => Some(Unknown),
            },
            _ => Some(Unknown),
        }
    };
    loop {
        let mut changed = false;
        let mut set = |out: &mut HashMap<Val, ExecClass>, v: Val, c: Option<ExecClass>| {
            if let Some(c) = c {
                let n = join(out.get(&v).copied(), Some(c));
                if out.get(&v).copied() != n {
                    out.insert(v, n.unwrap());
                    changed = true;
                }
            }
        };
        for &b in &f.rpo {
            let blk = &f.blocks[b];
            for p in &blk.phis {
                if m.masks.contains(&p.dst) {
                    let c = p
                        .args
                        .iter()
                        .fold(None, |a, (_, s)| join(a, class(&out, s)));
                    set(&mut out, p.dst, c);
                }
            }
            for inst in &blk.insts {
                let exec = inst
                    .imps
                    .iter()
                    .find(|(r, _)| *r == Reg::ExecLo)
                    .map(|(_, s)| class(&out, s))
                    .unwrap_or(Some(Unknown));
                let Some(op) = super::mask_op_of(inst) else {
                    // a lane compare (or carry) under EXEC, and `v_cmpx`'s new EXEC
                    for &(r, v) in &inst.dsts {
                        if !matches!(r, Reg::V(_) | Reg::Scc) && m.masks.contains(&v) {
                            set(&mut out, v, exec);
                        }
                    }
                    continue;
                };
                let srcs: Vec<Option<ExecClass>> = super::mask_srcs(inst, op)
                    .map(|s| class(&out, &s))
                    .collect();
                let any = |c| srcs.contains(&Some(c));
                let all = |c| srcs.iter().all(|x| *x == Some(c) || x.is_none());
                let known = srcs.iter().any(Option::is_some);
                let result = if !known {
                    None
                } else {
                    Some(match op.bit {
                        super::Bit::Wqm => Wqm,
                        super::Bit::Mov => srcs.iter().fold(None, |a, c| join(a, *c)).unwrap(),
                        super::Bit::And if any(Exact) => Exact,
                        super::Bit::And if all(Wqm) => Wqm,
                        super::Bit::Or if all(Exact) => Exact,
                        super::Bit::Or if !any(Unknown) => Wqm,
                        // `a & !b` narrows `a`; `!a & b` narrows `b` (EXEC, the last source)
                        super::Bit::Andn2 if srcs[0] == Some(Exact) => Exact,
                        super::Bit::Andn1 if srcs.last() == Some(&Some(Exact)) => Exact,
                        // `a & !b` of two masks built under the same WQM state: the host
                        // computed both on its own helpers, and the result is a subset of lanes
                        // that all exist on both sides. An Exact `b` would not do: its helper
                        // bits are unspecified on the host.
                        super::Bit::Andn2 | super::Bit::Andn1
                            if srcs.iter().all(|c| *c == Some(Wqm)) =>
                        {
                            Wqm
                        }
                        _ => Unknown,
                    })
                };
                for &(r, v) in &inst.dsts {
                    if r == Reg::Scc || !m.masks.contains(&v) {
                        continue;
                    }
                    // `s_*_saveexec`: the SGPR gets the old EXEC, EXEC gets the result
                    if op.save && !op.wr && !is_exec(r) {
                        set(&mut out, v, exec);
                    } else {
                        set(&mut out, v, result);
                    }
                }
            }
        }
        if !changed {
            return out;
        }
    }
}
