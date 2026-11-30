//! Proven scalar reads of the constant data appended to a native program. Code addresses
//! stay symbolic: they are never substituted with host/device addresses or numeric zeros.

use spirv::{Op, StorageClass};

use super::{Tr, R};
use crate::shader::gfx10::Enc;
use crate::shader::ir::{Func, Inst, Src, ValDef};
use crate::shader::spirv::alu::{Backend, IBin, Unsupported};

/// Inclusive unsigned bounds. Only simple scalar expressions are understood; in particular
/// loop recurrences and branch-dependent ranges do not establish a proof.
fn bounds(f: &Func, s: Src, depth: u32) -> Option<(u32, u32)> {
    if let Src::Const(k) = s {
        return Some((k, k));
    }
    let Src::Val(v) = s else { return None };
    if depth > 24 {
        return None;
    }
    match f.vals[v.0 as usize].def {
        ValDef::Arg => Some((0, u32::MAX)),
        ValDef::Phi { block, index } => {
            let mut range = None;
            for (_, s) in &f.blocks[block].phis[index].args {
                let (lo, hi) = bounds(f, *s, depth + 1)?;
                range = Some(match range {
                    None => (lo, hi),
                    Some((a, b)) => (lo.min(a), hi.max(b)),
                });
            }
            range
        }
        ValDef::Inst { block, index } => {
            let i = &f.blocks[block].insts[index];
            // SCC and the high half of a result are not the arithmetic result.
            let dst = i.dsts.iter().position(|d| d.1 == v)?;
            if i.instr.name() == "s_mov_b64" {
                return bounds(f, *i.srcs.first()?.get(dst)?, depth + 1);
            }
            if dst != 0 {
                return None;
            }
            let a = *i.srcs.first()?.first()?;
            if i.instr.name() == "s_mov_b32" {
                return bounds(f, a, depth + 1);
            }
            let b = *i.srcs.get(1)?.first()?;
            if i.instr.name() == "s_and_b32" {
                return match (a, b) {
                    (Src::Const(k), _) | (_, Src::Const(k)) => Some((0, k)),
                    _ => None,
                };
            }
            let (lo, hi) = bounds(f, a, depth + 1)?;
            let Src::Const(k) = b else { return None };
            match i.instr.name() {
                "s_lshl_b32" => {
                    let scale = 1u32 << (k & 31);
                    Some((lo.checked_mul(scale)?, hi.checked_mul(scale)?))
                }
                "s_lshr_b32" => Some((lo >> (k & 31), hi >> (k & 31))),
                "s_add_u32" | "s_add_i32" => Some((lo.checked_add(k)?, hi.checked_add(k)?)),
                _ => None,
            }
        }
    }
}

impl Tr<'_> {
    /// Intercept the load before the ordinary operand reader encounters its symbolic PC.
    pub(super) fn code_load(&mut self, i: &Inst) -> R<Option<Vec<u32>>> {
        let name = i.instr.name();
        if i.instr.enc != Enc::Smem || !name.starts_with("s_load_dword") {
            return Ok(None);
        }
        let Some([Src::CodeLo(base), Src::CodeHi]) = i.srcs.first().map(Vec::as_slice) else {
            return Ok(None);
        };
        let refuse = |reason: &str| {
            super::SpirvError::Unsupported(Unsupported {
                chunk: 9,
                op: format!("PC-relative {name} at +{:#x}: {reason}", i.instr.at),
            })
        };
        let n = match name {
            "s_load_dword" => 1,
            "s_load_dwordx2" => 2,
            "s_load_dwordx4" => 4,
            "s_load_dwordx8" => 8,
            "s_load_dwordx16" => 16,
            _ => return Err(refuse("unsupported load width")),
        };
        if i.dsts.len() != n as usize {
            return super::bad("a PC-relative load whose results do not match its width");
        }
        let off = i
            .srcs
            .get(1)
            .and_then(|s| s.first())
            .copied()
            .unwrap_or(Src::Const(0));
        let (lo, hi) = bounds(self.f, off, 0)
            .ok_or_else(|| refuse("the scalar offset has no proven unsigned bounds"))?;
        // RDNA2 7.2.1 masks EACH component's two low bits. A negative combined
        // immediate/SGPR offset is undefined and cannot establish a constant-data read.
        let imm = i64::from(i.instr.mem.offset & !3);
        let (lo, hi) = (lo & !3, hi & !3);
        if imm + i64::from(lo) < 0 {
            return Err(refuse("the combined offset may be negative"));
        }
        let start = i64::from(base & !3) + imm + i64::from(lo);
        let end = i64::from(base & !3) + imm + i64::from(hi) + i64::from(4 * n);
        let data = self
            .f
            .code_data
            .as_ref()
            .ok_or_else(|| refuse("no trailing constant data was retained"))?;
        let data_end = i64::from(data.at) + 4 * data.words.len() as i64;
        if start < i64::from(data.at) || end > data_end {
            return Err(refuse(
                "the complete load range is not within the binary's trailing constant data",
            ));
        }
        let (start, end) = (start as u32, end as u32);
        let count = (end - start) / 4;
        // Bound the initializer and its SPIR-V instruction size. Do not build an unbounded
        // selection tree or a runtime allocation for a huge native table.
        if count > 16384 {
            return Err(refuse("the constant array exceeds 16384 dwords"));
        }
        let tu = self.g.t_u32();
        let var = if let Some(&var) = self.code_arrays.get(&(start, end)) {
            var
        } else {
            let first = ((start - data.at) / 4) as usize;
            let values: Vec<_> = data.words[first..first + count as usize]
                .iter()
                .map(|&v| self.g.k(v))
                .collect();
            let size = self.g.k(count);
            let array = self.g.m.fresh_array(tu, size);
            let init = self.g.m.global(Op::ConstantComposite, Some(array), &values);
            let ptr = self.g.t_ptr(StorageClass::Private, array);
            let var = self.g.m.global_var(ptr, StorageClass::Private, Some(init));
            self.g.m.name(var, "native_constants");
            self.extra_iface.push(var);
            self.code_arrays.insert((start, end), var);
            var
        };
        let value = self.read(off)?;
        let value = self.bits_of(value);
        let two = self.g.k(2);
        let index = self.g.op(Op::ShiftRightLogical, tu, &[value, two]);
        let first = self.g.k(lo / 4);
        let index = self.g.ibin(IBin::Sub, index, first);
        let ptr = self.g.t_ptr(StorageClass::Private, tu);
        let mut result = Vec::new();
        for j in 0..n {
            let j = self.g.k(j);
            let index = self.g.ibin(IBin::Add, index, j);
            let address = self.g.op(Op::AccessChain, ptr, &[var, index]);
            result.push(self.g.load(tu, address));
        }
        Ok(Some(result))
    }
}
