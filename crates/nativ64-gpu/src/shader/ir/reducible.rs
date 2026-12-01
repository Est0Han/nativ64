//! Irreducible flow made reducible by an entry dispatch.
//!
//! A cycle that can be entered at two or more blocks (a loop the compiler rotated so its
//! first trip starts in the middle) has no header that dominates it, and the structured tree
//! cannot hold it. Every edge into one of those entries goes instead through a block of its
//! own that sets one flag per entry (constant phi inputs), then to a dispatch chain: `D0`
//! branches on the first entry's flag to that entry, else to `D1`, ..., the last falls to the
//! last entry. `D0` dominates the cycle and is its single header. Each invocation follows
//! exactly the path it followed before; the phis the entries had move to `D0`.
//! The flags live in scalar registers the program never touches; the dispatch blocks have no
//! instructions and their `at` is the offset of the entry they lead to.

use crate::fx::{HashMap, HashSet};

use super::{dominators, Block, BlockId, Func, Phi, Reg, Src, Term, Val, ValDef, ValInfo};

/// How many cycles one program may have made reducible (each adds blocks).
const MAX_ROUNDS: usize = 16;

/// Makes `f` reducible where it can; true when it changed `f`. Leaves `f` unchanged when no
/// scalar register is free for the flags. `f.idom` and `f.rpo` must be current; they are on
/// return, values are not renumbered.
pub(super) fn make_reducible(f: &mut Func) -> bool {
    let mut changed = false;
    for _ in 0..MAX_ROUNDS {
        let Some(entries) = multi_entry_cycle(f) else {
            break;
        };
        if !dispatch(f, &entries) {
            break;
        }
        changed = true;
    }
    changed
}

/// The entries (in reverse post-order) of a cycle with more than one, if `f` has one: the
/// strongly connected component holding the first retreating edge whose target does not
/// dominate its source, the back edges of reducible loops left out (so a two-entry loop
/// nested in reducible ones is that loop alone, not the outer loop with its single header).
pub(super) fn multi_entry_cycle(f: &Func) -> Option<Vec<BlockId>> {
    let n = f.blocks.len();
    let mut pos = vec![usize::MAX; n];
    for (k, &b) in f.rpo.iter().enumerate() {
        pos[b] = k;
    }
    let (u, v) = f.blocks.iter().enumerate().find_map(|(u, blk)| {
        blk.succs()
            .into_iter()
            .find(|&v| pos[v] <= pos[u] && !dominates(f, v, u))
            .map(|v| (u, v))
    })?;
    let comp = component(f, u, v);
    let mut entries: Vec<BlockId> = comp
        .iter()
        .copied()
        .filter(|&b| b == f.entry || f.blocks[b].preds.iter().any(|p| !comp.contains(p)))
        .collect();
    entries.sort_by_key(|&b| pos[b]);
    (entries.len() >= 2 && !entries.contains(&f.entry)).then_some(entries)
}

/// Whether `a` dominates `b`.
fn dominates(f: &Func, a: BlockId, mut b: BlockId) -> bool {
    loop {
        if a == b {
            return true;
        }
        match f.idom[b] {
            Some(p) => b = p,
            None => return false,
        }
    }
}

/// The blocks on a path from `v` to `u` (`u -> v` is an edge) that takes no back edge of a
/// reducible loop (an edge to a block that dominates its source): the cycle's component.
fn component(f: &Func, u: BlockId, v: BlockId) -> HashSet<BlockId> {
    let reach = |start: BlockId, next: &dyn Fn(BlockId) -> Vec<BlockId>| {
        let mut seen: HashSet<BlockId> = HashSet::default();
        let mut work = vec![start];
        seen.insert(start);
        while let Some(b) = work.pop() {
            for s in next(b) {
                if seen.insert(s) {
                    work.push(s);
                }
            }
        }
        seen
    };
    let fwd = reach(v, &|b| {
        let mut s = f.blocks[b].succs();
        s.retain(|&t| !dominates(f, t, b));
        s
    });
    let back = reach(u, &|b| {
        let mut p = f.blocks[b].preds.clone();
        p.retain(|&s| !dominates(f, b, s));
        p
    });
    fwd.intersection(&back).copied().collect()
}

/// A scalar register no value of `f` lives in, from the top of the file down.
fn free_sgprs(f: &Func, k: usize) -> Option<Vec<Reg>> {
    let used: HashSet<Reg> = f.vals.iter().map(|v| v.reg).collect();
    let free: Vec<Reg> = (0..106u16)
        .rev()
        .map(Reg::S)
        .filter(|r| !used.contains(r))
        .take(k)
        .collect();
    (free.len() == k).then_some(free)
}

/// The value `reg` has on entry to block `b` when `b` has no phi for it: the last definition
/// in its dominators (the entry value, or undef).
fn value_on_entry(f: &Func, b: BlockId, reg: Reg) -> Src {
    let mut d = f.idom[b];
    while let Some(x) = d {
        let blk = &f.blocks[x];
        for i in blk.insts.iter().rev() {
            if let Some((_, v)) = i.dsts.iter().rev().find(|(r, _)| *r == reg) {
                return Src::Val(*v);
            }
        }
        if let Some(p) = blk.phis.iter().find(|p| p.reg == reg) {
            return Src::Val(p.dst);
        }
        d = f.idom[x];
    }
    f.args
        .iter()
        .find(|(r, _)| *r == reg)
        .map_or(Src::Undef, |(_, v)| Src::Val(*v))
}

fn new_val(f: &mut Func, reg: Reg, block: BlockId, index: usize) -> Val {
    f.vals.push(ValInfo {
        reg,
        def: ValDef::Phi { block, index },
    });
    Val(f.vals.len() as u32 - 1)
}

/// Routes every edge into `entries` through an edge block and the dispatch chain.
fn dispatch(f: &mut Func, entries: &[BlockId]) -> bool {
    let m = entries.len();
    let Some(flags) = free_sgprs(f, m - 1) else {
        return false;
    };
    // The edges, each once: (source, entry).
    let mut edges: Vec<(BlockId, BlockId)> = Vec::new();
    for (p, blk) in f.blocks.iter().enumerate() {
        for s in blk.succs() {
            if entries.contains(&s) {
                edges.push((p, s));
            }
        }
    }
    // Registers with a phi at some entry, and each input they get on each edge (read from
    // the function as it is now).
    let mut regs: Vec<Reg> = Vec::new();
    for &e in entries {
        for p in &f.blocks[e].phis {
            if !regs.contains(&p.reg) {
                regs.push(p.reg);
            }
        }
    }
    let input = |f: &Func, (p, e): (BlockId, BlockId), reg: Reg| -> Src {
        match f.blocks[e].phis.iter().find(|ph| ph.reg == reg) {
            Some(ph) => ph
                .args
                .iter()
                .find(|(q, _)| *q == p)
                .map_or(Src::Undef, |(_, s)| *s),
            None => value_on_entry(f, e, reg),
        }
    };
    let inputs: Vec<Vec<Src>> = edges
        .iter()
        .map(|&edge| regs.iter().map(|&r| input(f, edge, r)).collect())
        .collect();
    let old_phis: Vec<(Reg, Val)> = entries
        .iter()
        .flat_map(|&e| f.blocks[e].phis.iter().map(|p| (p.reg, p.dst)))
        .collect();

    // New blocks: one per edge, then D0..D(m-2).
    let first_edge = f.blocks.len();
    let d0 = first_edge + edges.len();
    for (k, &(p, e)) in edges.iter().enumerate() {
        let pb = first_edge + k;
        f.blocks.push(Block {
            at: f.blocks[e].at,
            phis: Vec::new(),
            insts: Vec::new(),
            term: Term::Jump(d0),
            preds: vec![p],
        });
        match &mut f.blocks[p].term {
            Term::Jump(t) => *t = pb,
            Term::Branch { taken, fall, .. } => {
                if *taken == e {
                    *taken = pb;
                }
                if *fall == e {
                    *fall = pb;
                }
            }
            Term::End => {}
        }
    }
    // D0's phis: the flags, then the moved registers.
    let mut phis: Vec<Phi> = Vec::new();
    for (j, &r) in flags.iter().enumerate() {
        let dst = new_val(f, r, d0, phis.len());
        let args = edges
            .iter()
            .enumerate()
            .map(|(k, &(_, e))| (first_edge + k, Src::Const(u32::from(e == entries[j]))))
            .collect();
        phis.push(Phi { reg: r, dst, args });
    }
    let mut rename: HashMap<Val, Val> = HashMap::default();
    for (ri, &r) in regs.iter().enumerate() {
        let dst = new_val(f, r, d0, phis.len());
        let args = (0..edges.len())
            .map(|k| (first_edge + k, inputs[k][ri]))
            .collect();
        phis.push(Phi { reg: r, dst, args });
        for &(reg, old) in &old_phis {
            if reg == r {
                rename.insert(old, dst);
            }
        }
    }
    let flag_vals: Vec<Val> = phis[..m - 1].iter().map(|p| p.dst).collect();
    for j in 0..m - 1 {
        let d = d0 + j;
        let fall = if j + 2 < m { d + 1 } else { entries[m - 1] };
        f.blocks.push(Block {
            at: f.blocks[entries[j]].at,
            phis: if j == 0 {
                std::mem::take(&mut phis)
            } else {
                Vec::new()
            },
            insts: Vec::new(),
            term: Term::Branch {
                op: "s_cbranch_scc1",
                cond: vec![(Reg::Scc, Src::Val(flag_vals[j]))],
                taken: entries[j],
                fall,
            },
            preds: if j == 0 {
                (first_edge..d0).collect()
            } else {
                vec![d - 1]
            },
        });
    }
    for (j, &e) in entries.iter().enumerate() {
        let blk = &mut f.blocks[e];
        blk.phis.clear();
        blk.preds = vec![d0 + j.min(m - 2)];
    }
    // Uses of the entries' phis read D0's.
    let fix = |s: &mut Src| {
        if let Src::Val(v) = s {
            if let Some(n) = rename.get(v) {
                *v = *n;
            }
        }
    };
    for b in &mut f.blocks {
        for p in &mut b.phis {
            p.args.iter_mut().for_each(|a| fix(&mut a.1));
        }
        for i in &mut b.insts {
            i.srcs.iter_mut().flatten().for_each(fix);
            i.imps.iter_mut().for_each(|(_, s)| fix(s));
        }
        if let Term::Branch { cond, .. } = &mut b.term {
            cond.iter_mut().for_each(|(_, s)| fix(s));
        }
    }
    // The phi definitions moved: point their infos at D0 (renumbering redoes them all).
    for (index, p) in f.blocks[d0].phis.iter().enumerate() {
        f.vals[p.dst.0 as usize].def = ValDef::Phi { block: d0, index };
    }
    let n = f.blocks.len();
    let succs: Vec<Vec<BlockId>> = f.blocks.iter().map(Block::succs).collect();
    let preds: Vec<Vec<BlockId>> = f.blocks.iter().map(|b| b.preds.clone()).collect();
    let (rpo, idom) = dominators(n, f.entry, &succs, &preds);
    f.idom = (0..n)
        .map(|b| if b == f.entry { None } else { idom[b] })
        .collect();
    f.rpo = rpo;
    true
}
