//! Wave-size dependence (`docs/shaders.md`, Wave64 on narrower subgroups): a subgroup
//! operation covers the invocations of one host subgroup, so on a host whose subgroups are
//! narrower than the program's wave, an operation misses some console lanes. A wider
//! subgroup mixes independent console waves. Wave-dependent operations require equal widths.

use std::collections::HashSet;

use super::uniform::{Dom, LaneUse};
use super::wave::Scan;
use super::{BranchKind, Masks, Structured};
use crate::shader::ir::{BlockId, Func, Inst, Src, Term, Val, ValDef};

/// The first operation whose result requires one host subgroup per console wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveDependence {
    /// Byte offset of the instruction (of the block, for a branch).
    pub at: usize,
    /// What it does with the other lanes.
    pub what: &'static str,
}

/// The EXEC value `e` holds every lane of the wave: the entry one, or the all-ones one an
/// `s_or_saveexec ..., -1` sets (a whole-wave section).
fn whole_exec(f: &Func, e: Val) -> bool {
    match f.vals[e.0 as usize].def {
        ValDef::Arg => true,
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            i.instr.name().starts_with("s_or_saveexec_b")
                && i.srcs
                    .first()
                    .is_some_and(|d| d.iter().all(|s| *s == Src::Const(u32::MAX)))
        }
        ValDef::Phi { .. } => false,
    }
}

/// The mask dword `v` has the same bit in every lane of the wave.
fn mask_wave_uniform(f: &Func, m: &Masks, v: Val) -> bool {
    match m.uniform.get(&v) {
        Some(None) => true,
        // uniform over the lanes of an EXEC value: that has to hold all of them
        Some(Some(e)) => whole_exec(f, *e),
        None => false,
    }
}

fn src_wave_uniform(f: &Func, m: &Masks, s: &Src) -> bool {
    match s {
        Src::Const(c) => *c == 0 || *c == u32::MAX,
        Src::Undef => true,
        Src::Val(v) => mask_wave_uniform(f, m, *v),
        _ => false,
    }
}

/// What `u` does with other lanes, unless its result is the same on every subgroup size.
/// Exhaustive, so that a new meaning has to be classified here.
fn needs_the_wave(f: &Func, m: &Masks, inst: &Inst, u: LaneUse) -> Option<&'static str> {
    match u {
        // the lane's own value, its own variables, its console index, or its quad (four
        // lanes of one subgroup on every host); `Copy` was proved uniform
        LaneUse::MaskDword
        | LaneUse::RowShift { .. }
        | LaneUse::Copy
        | LaneUse::Waterfall
        | LaneUse::SlotWrite { .. }
        | LaneUse::SlotRead { .. }
        | LaneUse::LaneIndex { .. }
        | LaneUse::Quad { .. } => None,
        // only feeds the section's results, which are classified below
        LaneUse::WaveSkip => None,
        LaneUse::BallotCount => Some("a lane count of a mask"),
        LaneUse::FirstSet => Some("the first lane of a mask"),
        LaneUse::FirstLane => Some("the first active lane"),
        LaneUse::ReadHostLane => Some("a read of another lane"),
        LaneUse::Rank { .. } => Some("a rank in a mask"),
        LaneUse::MaskZero { .. } | LaneUse::MasksEqual { .. } => {
            let uniform = inst
                .srcs
                .iter()
                .flatten()
                .all(|s| src_wave_uniform(f, m, s));
            (!uniform).then_some("a vote on a mask")
        }
        LaneUse::WaveOut { op, scan, leaf } => {
            // a minimum, maximum, and, or of one value every lane holds is that value on any
            // number of lanes (an exclusive scan is not: its first lane gets the identity)
            let same = op.idempotent()
                && scan != Scan::Exclusive
                && match m.uniform_vals[leaf.0 as usize] {
                    Some(Dom::Full) => true,
                    Some(Dom::Exec(e)) => whole_exec(f, e),
                    None => false,
                };
            (!same).then_some(match scan {
                Scan::Reduce => "a reduction over the wave",
                Scan::Inclusive | Scan::Exclusive => "a prefix scan over the wave",
            })
        }
    }
}

/// Every invocation of the workgroup runs block `b` exactly once: no path from the entry ends
/// without passing it, and no path leads from it back to it.
fn runs_once(f: &Func, b: BlockId) -> bool {
    // true when a walk from `from` that does not pass `b` meets a block `stop` accepts
    let reaches = |from: Vec<BlockId>, stop: &dyn Fn(BlockId) -> bool| {
        let mut seen = vec![false; f.blocks.len()];
        let mut todo = from;
        while let Some(x) = todo.pop() {
            if stop(x) {
                return true;
            }
            if x != b && !std::mem::replace(&mut seen[x], true) {
                todo.extend(successors(&f.blocks[x].term));
            }
        }
        false
    };
    let ends_elsewhere = reaches(vec![f.entry], &|x| {
        x != b && successors(&f.blocks[x].term).is_empty()
    });
    let cycles = reaches(successors(&f.blocks[b].term), &|x| x == b);
    !ends_elsewhere && !cycles
}

fn successors(t: &Term) -> Vec<BlockId> {
    match *t {
        Term::Jump(a) => vec![a],
        Term::Branch { taken, fall, .. } => vec![taken, fall],
        Term::End => Vec::new(),
    }
}

/// The operations of `f` that need the whole wave in one subgroup, in block order, each with
/// whether the two 32-lane halves of a wave64 can exchange it through workgroup memory: a
/// first active lane in a block the whole workgroup runs exactly once, so that every invocation
/// meets the exchange's barriers.
fn dependences<'a>(
    f: &'a Func,
    s: &'a Structured,
) -> impl Iterator<Item = (WaveDependence, bool)> + 'a {
    let m = &s.masks;
    f.blocks.iter().enumerate().flat_map(move |(b, blk)| {
        let mut found = Vec::new();
        for inst in &blk.insts {
            let at = inst.instr.at;
            let Some(&u) = m.lanes.get(&at) else {
                continue;
            };
            if let Some(what) = needs_the_wave(f, m, inst, u) {
                let exchange = u == LaneUse::FirstLane && runs_once(f, b);
                found.push((WaveDependence { at, what }, exchange));
            }
        }
        // the 7a vote: the wave enters a region when any of its lanes does
        if let (Term::Branch { .. }, Some(Some(BranchKind::Wave(t)))) =
            (&blk.term, s.branches.get(b))
        {
            if !t.vals.iter().all(|&v| mask_wave_uniform(f, m, v)) {
                let what = "a wave-wide branch";
                found.push((WaveDependence { at: blk.at, what }, false));
            }
        }
        found
    })
}

/// The first operation of `f` that needs the whole wave in one subgroup, in block order.
pub fn wave_dependence(f: &Func, s: &Structured) -> Option<WaveDependence> {
    dependences(f, s).next().map(|(d, _)| d)
}

/// The byte offsets of the wave-dependent operations of `f` when the two halves of its waves
/// can exchange all of them; otherwise the first one they cannot.
pub fn wave_exchanges(f: &Func, s: &Structured) -> Result<HashSet<usize>, WaveDependence> {
    dependences(f, s)
        .map(|(d, exchange)| if exchange { Ok(d.at) } else { Err(d) })
        .collect()
}
