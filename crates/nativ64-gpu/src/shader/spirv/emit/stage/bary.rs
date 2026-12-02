//! Classify interpolation before emitting entry VGPRs. Only a closed, affine,
//! center-linear expression can discard the coordinate arithmetic for an offset query.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::shader::gfx10::{DppKind, Mods};
use crate::shader::ir::{Inst, Val};
use crate::shader::spirv::alu::FBin;
use crate::shader::structure::Guard;

#[derive(Default)]
pub(super) struct Analysis {
    pub manual: BTreeSet<u8>,
    pub offsets: BTreeMap<Val, [u32; 2]>,
    skipped: BTreeSet<Val>,
    live: BTreeSet<u16>,
}

impl Stage<'_> {
    pub(in super::super) fn skip_interpolation(&self, i: &Inst) -> bool {
        i.dsts
            .first()
            .is_some_and(|(_, v)| self.bary.skipped.contains(v))
    }
}

fn source(i: &Inst) -> Option<Src> {
    i.srcs.first()?.first().copied()
}

fn partial(i: &Inst) -> Option<Src> {
    if i.instr.name() == "v_interp_p2_f16" {
        i.srcs.get(1)?.first().copied()
    } else {
        let dst = i.dsts.first()?.0;
        i.imps.iter().find(|(r, _)| *r == dst).map(|(_, s)| *s)
    }
}

fn plain(i: &Inst) -> bool {
    i.instr.mods == Mods::default() && i.instr.dpp.is_none() && i.instr.sdwa.is_none()
}

/// A root coordinate and its literal x/y offsets, plus the pure instructions consumed.
struct Offset {
    root: u16,
    xy: [Option<u32>; 2],
    consumed: BTreeSet<Val>,
}

impl Tr<'_> {
    /// Reads of old VGPRs can be data operands as well as EXEC preservation.
    fn bary_imps(&self, block: usize, index: usize) -> impl Iterator<Item = &Src> {
        let i = &self.f.blocks[block].insts[index];
        let name = i.instr.name();
        let old_is_data = name.contains("_mac")
            || name.contains("_fmac")
            || name == "v_dot4c_i32_i8"
            || name.starts_with("v_interp_p2")
            || (i.instr.sdwa.is_none()
                && ((name.ends_with("_f16")
                    && !name.starts_with("v_cvt_")
                    && !name.starts_with("v_pk_")
                    && !name.starts_with("v_pack_")
                    && !name.starts_with("v_interp_p1"))
                    || name.starts_with("v_cvt_f16_")))
            || name.starts_with("v_movrels")
            || name.starts_with("v_writelane")
            // Odd d16 component counts keep the last VGPR's upper half (resource.rs).
            || ((name.starts_with("buffer_load_format_d16_")
                || name.starts_with("tbuffer_load_format_d16_"))
                && (name.ends_with("_x") || name.ends_with("_xyz")))
            || i.instr
                .sdwa
                .is_some_and(|sd| sd.dst_sel != 6 && sd.dst_unused >= 2)
            || i.instr.dpp.is_some_and(|d| {
                d.row_mask != 15 || d.bank_mask != 15 || (d.ctrl > 0xff && !d.bound_ctrl)
            });
        // Use the emitter's lane-sensitive proof, including restored EXEC and loops.
        // Entry EXEC covers every translated invocation, helpers included. WQM or
        // an exact mask that excludes helpers must earn the same proof; being
        // uniform over covered pixels alone does not make preservation dead.
        let reads_old = old_is_data || self.s.guards[block][index] != Guard::Proved;
        i.imps
            .iter()
            .filter(move |(r, _)| {
                reads_old || !matches!(r, Reg::V(_)) || !i.dsts.iter().any(|(dst, _)| dst == r)
            })
            .map(|(_, s)| s)
    }

    fn definition(&self, s: Src) -> Option<(Val, &Inst)> {
        let Src::Val(v) = s else { return None };
        let ValDef::Inst { block, index } = self.f.vals[v.0 as usize].def else {
            return None;
        };
        Some((v, &self.f.blocks[block].insts[index]))
    }

    fn bary_root(&self, s: Src) -> Option<u16> {
        let Src::Val(v) = s else { return None };
        let n = self.entry_root(v)?;
        let StageIo::Pixel(p) = self.io() else {
            return None;
        };
        matches!(p.vgprs.get(&n), Some(PsVgpr::Bary { .. })).then_some(n)
    }

    /// Full-quad broadcasts followed by right-minus-left or bottom-minus-top.
    fn derivative(&self, s: Src, root: u16) -> Option<(usize, BTreeSet<Val>)> {
        let (v, i) = self.definition(s)?;
        if !plain(i) || i.instr.name() != "v_sub_f32" || i.srcs.len() != 2 {
            return None;
        }
        let mut used = BTreeSet::from([v]);
        let mut lanes = Vec::new();
        for src in &i.srcs {
            let (v, mov) = self.definition(*src.first()?)?;
            let dpp = mov.instr.dpp?;
            if mov.instr.name() != "v_mov_b32"
                || mov.instr.mods != Mods::default()
                || mov.instr.sdwa.is_some()
                || dpp.kind != DppKind::Dpp16
                || dpp.row_mask != 15
                || dpp.bank_mask != 15
                || dpp.fi
                || dpp.src0_abs
                || dpp.src0_neg
                || dpp.src1_abs
                || dpp.src1_neg
                || self.bary_root(source(mov)?)? != root
            {
                return None;
            }
            let lane = (0..4).find(|lane| dpp.ctrl == lane * 0x55)?;
            lanes.push(lane);
            used.insert(v);
        }
        match lanes.as_slice() {
            [1, 0] => Some((0, used)),
            [2, 0] => Some((1, used)),
            _ => None,
        }
    }

    fn offset_coord(&self, s: Src, depth: u8) -> Option<Offset> {
        if depth == 0 {
            return None;
        }
        if let Some(root) = self.bary_root(s) {
            return Some(Offset {
                root,
                xy: [None; 2],
                consumed: BTreeSet::new(),
            });
        }
        let (v, i) = self.definition(s)?;
        if !plain(i) {
            return None;
        }
        let args: Vec<_> = i
            .srcs
            .iter()
            .map(|s| s.first().copied())
            .collect::<Option<_>>()?;
        let (mut base, term, scale) = match (i.instr.name(), args.as_slice()) {
            ("v_mov_b32", [s]) => {
                let mut o = self.offset_coord(*s, depth - 1)?;
                o.consumed.insert(v);
                return Some(o);
            }
            ("v_fma_f32", [a, b, c]) => {
                let (term, scale) = match (a, b) {
                    (Src::Const(k), s) | (s, Src::Const(k)) => (*s, *k),
                    _ => return None,
                };
                (self.offset_coord(*c, depth - 1)?, term, scale)
            }
            ("v_fmac_f32", [a, b]) => {
                let (term, scale) = match (a, b) {
                    (Src::Const(k), s) | (s, Src::Const(k)) => (*s, *k),
                    _ => return None,
                };
                (self.offset_coord(partial(i)?, depth - 1)?, term, scale)
            }
            ("v_add_f32", [a, b]) => {
                let (base, product) = self
                    .offset_coord(*a, depth - 1)
                    .map(|o| (o, *b))
                    .or_else(|| self.offset_coord(*b, depth - 1).map(|o| (o, *a)))?;
                let (mul_v, mul) = self.definition(product)?;
                if !plain(mul) || mul.instr.name() != "v_mul_f32" {
                    return None;
                }
                let (term, scale) = match (mul.srcs.first()?.first()?, mul.srcs.get(1)?.first()?) {
                    (Src::Const(k), s) | (s, Src::Const(k)) => (*s, *k),
                    _ => return None,
                };
                let mut base = base;
                base.consumed.insert(mul_v);
                (base, term, scale)
            }
            _ => return None,
        };
        // Vulkan guarantees at least four fractional offset bits and [-0.5, 0.4375].
        let f = f32::from_bits(scale);
        if !(-0.5..=0.4375).contains(&f) || f * 16.0 != (f * 16.0).round() {
            return None;
        }
        let (axis, used) = self.derivative(term, base.root)?;
        if base.xy[axis].replace(scale).is_some() {
            return None;
        }
        base.consumed.extend(used);
        base.consumed.insert(v);
        Some(base)
    }

    fn offset_pair(&self, p1: &Inst, p2: &Inst) -> Option<([u32; 2], BTreeSet<Val>)> {
        // f16 p2 preserves half of p1's partial bits, so a full interpolation query
        // cannot replace that partial. No divergent execution or partial EXEC is elided.
        if self.f.blocks.len() != 1
            || p1.instr.name().ends_with("_f16")
            || p2.instr.name().ends_with("_f16")
            || self.f.blocks[0].insts.iter().any(|i| {
                i.dsts
                    .iter()
                    .any(|(r, _)| matches!(r, Reg::ExecLo | Reg::ExecHi))
            })
            || !plain(p1)
            || p2.instr.mods.abs != 0
            || p2.instr.mods.neg != 0
            || p2.instr.mods.opsel & 7 != 0
            || p2.instr.mods.omod != 0
            || p2.instr.mods.clamp
            || attr_of(&p1.instr) != attr_of(&p2.instr)
            || p1
                .instr
                .operands
                .iter()
                .filter(|o| matches!(o, Operand::Imm(_)))
                .ne(p2
                    .instr
                    .operands
                    .iter()
                    .filter(|o| matches!(o, Operand::Imm(_))))
        {
            return None;
        }
        let (mut a, b) = (
            self.offset_coord(source(p1)?, 16)?,
            self.offset_coord(source(p2)?, 16)?,
        );
        let StageIo::Pixel(ps) = self.io() else {
            return None;
        };
        let coord = |n, pair| {
            ps.vgprs.get(&n)
                == Some(&PsVgpr::Bary {
                    linear: true,
                    centroid: false,
                    sample: false,
                    pair,
                })
        };
        if !coord(a.root, 0) || !coord(b.root, 1) || a.root + 1 != b.root || a.xy != b.xy {
            return None;
        }
        if a.xy == [None; 2] {
            return None;
        }
        a.consumed.extend(b.consumed);
        let p1_val = p1.dsts.first()?.1;
        // The intermediate is a partial sum in the ISA; only its paired p2 may read it.
        for i in &self.f.blocks[0].insts {
            if std::ptr::eq(i, p2) {
                continue;
            }
            if i.srcs.iter().flatten().any(|s| *s == Src::Val(p1_val))
                || i.imps
                    .iter()
                    .any(|(r, s)| !matches!(r, Reg::V(_)) && *s == Src::Val(p1_val))
            {
                return None;
            }
        }
        Some((a.xy.map(|x| x.unwrap_or(0)), a.consumed))
    }

    pub(super) fn analyze_interpolation(&mut self) -> R<()> {
        let StageIo::Pixel(ps) = self.io() else {
            return Ok(());
        };
        let mut a = Analysis::default();
        let mut candidates = Vec::new();
        let mut allowed = BTreeSet::new();
        for blk in &self.f.blocks {
            for i in &blk.insts {
                let name = i.instr.name();
                if !name.starts_with("v_interp_p") {
                    continue;
                }
                let Some((attr, _)) = attr_of(&i.instr) else {
                    continue;
                };
                let Some(s) = source(i) else { continue };
                if self.bary_root(s).is_none() {
                    a.manual.insert(attr);
                }
                // Backward slice of coordinate computation. The ordinary ALU
                // emitter still validates every operation; no opcode is guessed here.
                let mut todo = vec![s];
                while let Some(s) = todo.pop() {
                    if s == Src::Undef {
                        return unsupported(
                            "computed interpolation depends on an undefined SSA value",
                        );
                    }
                    let Src::Val(v) = s else { continue };
                    if !allowed.insert(v) {
                        continue;
                    }
                    match self.f.vals[v.0 as usize].def {
                        ValDef::Inst { block, index } => {
                            let producer = &self.f.blocks[block].insts[index];
                            // Accumulators read the old destination, and selections may
                            // read an implicit condition. Defined preservation operands
                            // are included conservatively so no needed entry weight can
                            // accidentally retain the ordinary path's zero placeholder.
                            let undefined_old = producer
                                .imps
                                .iter()
                                .any(|(r, s)| matches!(r, Reg::V(_)) && *s == Src::Undef);
                            if (producer.instr.name().contains("_mac")
                                || producer.instr.name().contains("_fmac")
                                || producer.instr.name() == "v_dot4c_i32_i8")
                                && undefined_old
                            {
                                return unsupported(
                                    "computed interpolation has an undefined accumulator",
                                );
                            }
                            if undefined_old
                                && (producer.instr.name().contains("_f16")
                                    || producer.instr.name().contains("_i16")
                                    || producer.instr.name().contains("_u16")
                                    || producer.instr.sdwa.is_some()
                                    || producer
                                        .instr
                                        .dpp
                                        .is_some_and(|d| d.row_mask != 15 || d.bank_mask != 15))
                            {
                                return unsupported("computed interpolation has undefined preserved coordinate bits");
                            }
                            todo.extend(producer.srcs.iter().flatten().copied());
                            todo.extend(
                                self.bary_imps(block, index)
                                    .copied()
                                    .filter(|s| *s != Src::Undef),
                            );
                        }
                        ValDef::Phi { block, index } => todo.extend(
                            self.f.blocks[block].phis[index]
                                .args
                                .iter()
                                .map(|(_, s)| *s),
                        ),
                        ValDef::Arg => {}
                    }
                }
                if name.starts_with("v_interp_p2") && !ps.attrs.get(&attr).is_some_and(|p| p.flat) {
                    if let Some((_, p1)) = partial(i).and_then(|s| self.definition(s)) {
                        if p1.instr.name().starts_with("v_interp_p1") {
                            if let Some((xy, used)) = self.offset_pair(p1, i) {
                                candidates.push((attr, p1.dsts[0].1, i.dsts[0].1, xy, used));
                            }
                        }
                    }
                }
            }
        }
        // An attribute uses one interface representation throughout the module. Offset
        // candidates must account for every computed read of that attribute.
        for &(attr, _, _, _, _) in &candidates {
            let computed: Vec<_> = self
                .f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| {
                    attr_of(&i.instr).is_some_and(|(n, _)| n == attr)
                        && i.instr.name().starts_with("v_interp_p")
                        && source(i).is_some_and(|s| self.bary_root(s).is_none())
                })
                .map(|i| i.dsts[0].1)
                .collect();
            if computed.iter().all(|v| {
                candidates
                    .iter()
                    .any(|(n, p1, p2, _, _)| *n == attr && (v == p1 || v == p2))
            }) {
                a.manual.remove(&attr);
            }
        }
        for (attr, p1, p2, xy, used) in candidates {
            if !a.manual.contains(&attr) {
                a.offsets.insert(p1, xy);
                a.offsets.insert(p2, xy);
                a.skipped.extend(used);
            }
        }
        // Elision is legal only for a closed graph: an export, branch, or unrelated ALU
        // observing a coordinate needs real barycentrics and explicit interpolation.
        let closed = self.f.blocks.iter().enumerate().all(|(block, b)| {
            b.phis.is_empty()
                && b.insts.iter().enumerate().all(|(index, i)| {
                    i.srcs
                        .iter()
                        .flatten()
                        .chain(self.bary_imps(block, index))
                        .all(|s| !matches!(s, Src::Val(v) if a.skipped.contains(v)))
                        || i.dsts.first().is_some_and(|(_, v)| {
                            a.skipped.contains(v) || a.offsets.contains_key(v)
                        })
                })
        });
        if !closed {
            for i in self.f.blocks.iter().flat_map(|b| &b.insts) {
                if i.dsts
                    .first()
                    .is_some_and(|(_, v)| a.offsets.contains_key(v))
                {
                    a.manual.insert(attr_of(&i.instr).unwrap().0);
                }
            }
            a.offsets.clear();
            a.skipped.clear();
        }
        let mut reads = Vec::new();
        for (block, index, i) in self.f.blocks.iter().enumerate().flat_map(|(block, b)| {
            b.insts
                .iter()
                .enumerate()
                .map(move |(index, i)| (block, index, i))
        }) {
            if i.dsts.first().is_some_and(|(_, v)| a.skipped.contains(v)) {
                continue;
            }
            let interp = i.instr.name().starts_with("v_interp");
            for &s in i.srcs.iter().flatten() {
                if !interp || attr_of(&i.instr).is_some_and(|(attr, _)| a.manual.contains(&attr)) {
                    reads.push(s);
                }
            }
            reads.extend(self.bary_imps(block, index).copied());
        }
        // Follow mixed phis only from actual reads. A loop's phi may exist solely
        // for an old VGPR operand that a full-EXEC overwrite never observes.
        let mut seen = BTreeSet::new();
        while let Some(s) = reads.pop() {
            let Src::Val(v) = s else { continue };
            if !seen.insert(v) {
                continue;
            }
            if let Some(n) = self.bary_root(s) {
                a.live.insert(n);
            } else if let ValDef::Phi { block, index } = self.f.vals[v.0 as usize].def {
                reads.extend(
                    self.f.blocks[block].phis[index]
                        .args
                        .iter()
                        .map(|(_, s)| *s),
                );
            }
        }
        if a.manual
            .iter()
            .any(|attr| ps.attrs.get(attr).is_some_and(|p| p.flat))
        {
            return unsupported(
                "computed interpolation of a flat/raw-half attribute lacks proven parameter deltas",
            );
        }
        if (!a.manual.is_empty() || !a.live.is_empty()) && !self.host.fragment_barycentric {
            return unsupported("computed interpolation requires fragmentShaderBarycentric (VK_KHR_fragment_shader_barycentric)");
        }
        self.st().bary = a;
        Ok(())
    }

    fn require_barycentric(&mut self) {
        self.g.m.capability(Capability::FragmentBarycentricKHR);
        self.g.m.extension("SPV_KHR_fragment_shader_barycentric");
    }

    pub(super) fn entry_bary(
        &mut self,
        n: u16,
        linear: bool,
        centroid: bool,
        sample: bool,
        pair: u8,
    ) -> R<u32> {
        if !self.st().bary.live.contains(&n) {
            return Ok(self.g.k(0));
        }
        self.require_barycentric();
        let tf = self.g.t_f32();
        let v3 = self.g.m.global(Op::TypeVector, None, &[tf, 3]);
        let builtin = if linear {
            BuiltIn::BaryCoordNoPerspKHR
        } else {
            BuiltIn::BaryCoordKHR
        };
        if sample {
            if !self.host.sample_rate_shading {
                return unsupported("sample barycentric coordinates require sampleRateShading");
            }
            self.g.m.capability(Capability::SampleRateShading);
        }
        // Interpolation qualifiers belong to separate input variables, so each
        // evaluation mode has its own weights without querying a built-in pointer.
        let mode = (linear, centroid, sample);
        // Vulkan VUID-StandaloneSpirv-OpEntryPoint-09658 forbids repeating a
        // BuiltIn in the input interface, even with different qualifiers.
        if self
            .st()
            .bary_inputs
            .keys()
            .any(|&m| m.0 == linear && m != mode)
        {
            return unsupported("multiple barycentric evaluation modes for one built-in");
        }
        let var = if let Some(&v) = self.st().bary_inputs.get(&mode) {
            v
        } else {
            let v = self.global(StorageClass::Input, v3);
            self.g.m.decorate(v, Decoration::BuiltIn, &[builtin as u32]);
            if centroid {
                self.g.m.decorate(v, Decoration::Centroid, &[]);
            } else if sample {
                self.g.m.decorate(v, Decoration::Sample, &[]);
            }
            self.st().bary_inputs.insert(mode, v);
            v
        };
        let all = self.g.load(v3, var);
        // KHR weights are (P0, P1, P2); RDNA i/j multiply the P10/P20 deltas.
        let value = self
            .g
            .op(Op::CompositeExtract, tf, &[all, u32::from(pair) + 1]);
        Ok(self.g.as_bits(value))
    }

    pub(super) fn vertex_attr(&mut self, a: &PsAttr, chan: u8, high: bool, vertex: u32) -> R<u32> {
        let Some(mut loc) = a.location else {
            return self.attr_value(a, (true, false, false, false), chan, high, None);
        };
        if let Some(HalfInput::Interpolated { high: upper }) = a.half {
            if high {
                loc = upper.ok_or_else(|| {
                    SpirvError::Unsupported(Unsupported {
                        chunk: 8,
                        op: "an unpaired high half".into(),
                    })
                })?;
            }
        }
        self.require_barycentric();
        let var = if let Some(&v) = self.st().per_vertex.get(&loc) {
            v
        } else {
            let v4 = self.vec4(Class::Float);
            let three = self.g.k(3);
            let arr = self.g.m.global(Op::TypeArray, None, &[v4, three]);
            let var = self.global(StorageClass::Input, arr);
            self.g.m.decorate(var, Decoration::Location, &[loc]);
            self.g.m.decorate(var, Decoration::PerVertexKHR, &[]);
            self.st().per_vertex.insert(loc, var);
            var
        };
        let tf = self.g.t_f32();
        let ptr = self.g.t_ptr(StorageClass::Input, tf);
        let (v, c) = (self.g.k(vertex), self.g.k(u32::from(chan)));
        let p = self.g.op(Op::AccessChain, ptr, &[var, v, c]);
        let x = self.g.load(tf, p);
        Ok(self.g.as_bits(x))
    }

    pub(super) fn manual_interp(
        &mut self,
        c: &Ctx<Gen>,
        a: &PsAttr,
        chan: u8,
        high: bool,
    ) -> R<u32> {
        let i = &c.inst.instr;
        if i.mods.abs != 0
            || i.mods.neg != 0
            || i.mods.clamp
            || i.mods.omod != 0
            || i.mods.opsel & 7 != 0
        {
            return unsupported("computed interpolation with source, clamp or output modifiers");
        }
        let p2 = i.name().starts_with("v_interp_p2");
        let p0 = self.vertex_attr(a, chan, high, 0)?;
        let pn = self.vertex_attr(a, chan, high, if p2 { 2 } else { 1 })?;
        let delta = self.g.precise(FBin::Sub, pn, p0);
        let coord = self.bits_of(c.srcs[0][0]);
        let addend = if p2 {
            if i.name().ends_with("f16") {
                self.bits_of(c.srcs[1][0])
            } else {
                let dst = c.inst.dsts[0].0;
                let old = c
                    .imps
                    .iter()
                    .find(|(r, _)| *r == dst)
                    .ok_or_else(|| {
                        SpirvError::Malformed("v_interp_p2 without its partial sum".into())
                    })?
                    .1;
                self.bits_of(old)
            }
        } else if i.name() == "v_interp_p1lv_f16" {
            let bits = self.bits_of(c.srcs[1][0]);
            let bits = if high {
                let n = self.g.k(16);
                self.g.ibin(IBin::Shr, bits, n)
            } else {
                bits
            };
            self.g.unpack_half(bits)
        } else {
            p0
        };
        Ok(self.g.fma(delta, coord, addend))
    }
}
