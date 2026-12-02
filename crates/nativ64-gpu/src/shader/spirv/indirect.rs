//! Internal indirect sanitizer, built with the same SPIR-V builder as the compositor.
//! One invocation copies one active record to tightly packed scratch storage. The count
//! word precedes the records; only invocation zero writes it. No title memory is modified.

use super::builder::{inst, Module};
use spirv::{Capability, Decoration, ExecutionMode, ExecutionModel, Op, StorageClass};

pub const GROUP: u32 = 64;
pub const PUSH_BYTES: u32 = 56;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Draw,
    Indexed,
    Groups,
}

/// Both the CPU arithmetic tests and the shader use this exact expression graph. Booleans
/// are values too (SPIR-V bool IDs in the emitter, 0/1 in the CPU implementation).
trait Arithmetic {
    fn constant(&mut self, n: u32) -> u32;
    fn mul(&mut self, a: u32, b: u32) -> u32;
    fn div(&mut self, a: u32, b: u32) -> u32;
    fn sub(&mut self, a: u32, b: u32) -> u32;
    fn gt(&mut self, a: u32, b: u32) -> u32;
    fn or(&mut self, a: u32, b: u32) -> u32;
    fn and(&mut self, a: u32, b: u32) -> u32;
    fn select(&mut self, test: u32, yes: u32, no: u32) -> u32;
    fn min(&mut self, a: u32, b: u32) -> u32 {
        let gt = self.gt(a, b);
        self.select(gt, b, a)
    }
    fn nonzero_divisor(&mut self, a: u32) -> u32 {
        let one = self.constant(1);
        let gt = self.gt(a, one);
        self.select(gt, a, one)
    }
}

/// Axis clamping is allowed, but an overflowing *original* product disables the entire
/// record. Division checks avoid both overflow and division by zero, including zero axes.
fn sanitize<A: Arithmetic>(
    a: &mut A,
    shape: Shape,
    mut r: [u32; 5],
    limits: [u32; 3],
    total: u32,
    elements: u32,
) -> [u32; 5] {
    let zero = a.constant(0);
    let bad = if shape == Shape::Groups {
        let max = a.constant(u32::MAX);
        let dy = a.nonzero_divisor(r[1]);
        let dz = a.nonzero_divisor(r[2]);
        let xy_limit = a.div(max, dy);
        let xyz_limit = a.div(max, dz);
        let xy = a.mul(r[0], r[1]);
        let overflow_xy = a.gt(r[0], xy_limit);
        let overflow_xyz = a.gt(xy, xyz_limit);
        let overflow = a.or(overflow_xy, overflow_xyz);
        let x = a.gt(r[0], zero);
        let y = a.gt(r[1], zero);
        let z = a.gt(r[2], zero);
        let xy_nonzero = a.and(x, y);
        let nonzero = a.and(xy_nonzero, z);
        let bad = a.and(nonzero, overflow);
        for i in 0..3 {
            r[i] = a.min(r[i], limits[i]);
        }
        let axes = r;
        // Reduce X, then Y, then Z so even devices with a small total limit fit. The
        // intermediate product is bounded by total and cannot overflow.
        r[0] = a.min(r[0], total);
        let dx = a.nonzero_divisor(r[0]);
        let y_limit = a.div(total, dx);
        r[1] = a.min(r[1], y_limit);
        let xy = a.mul(r[0], r[1]);
        let dxy = a.nonzero_divisor(xy);
        let z_limit = a.div(total, dxy);
        r[2] = a.min(r[2], z_limit);
        // A zero dimension already satisfies the total limit. Keep the other clamped
        // axes as they were, rather than reducing a valid no-op's counts unnecessarily.
        for i in 0..3 {
            r[i] = a.select(nonzero, r[i], axes[i]);
        }
        bad
    } else {
        // Offsets and workload sizes have no arbitrary ceiling. Only reject wrapped
        // 32-bit ranges and index spans outside the bound view.
        let max = a.constant(u32::MAX);
        let first_instance = r[if shape == Shape::Indexed { 4 } else { 3 }];
        let left = a.sub(max, r[1]);
        let wraps = a.gt(first_instance, left);
        let bound = if shape == Shape::Indexed {
            elements
        } else {
            max
        };
        let count = a.min(r[0], bound);
        let left = a.sub(bound, count);
        let past_count = a.gt(r[0], bound);
        let past_first = a.gt(r[2], left);
        let past = a.or(past_count, past_first);
        a.or(wraps, past)
    };
    r.map(|v| a.select(bad, zero, v))
}

struct Shader {
    m: Module,
    w: Vec<u32>,
    uint: u32,
    bool_: u32,
}

impl Shader {
    fn value(&mut self, op: Op, ty: u32, args: &[u32]) -> u32 {
        let id = self.m.id();
        let mut operands = vec![ty, id];
        operands.extend(args);
        self.w.extend(inst(op, &operands));
        id
    }
    fn emit(&mut self, op: Op, args: &[u32]) {
        self.w.extend(inst(op, args));
    }
    fn label(&mut self, id: u32) {
        self.emit(Op::Label, &[id]);
    }
    fn load_word(&mut self, base: u32, index: u32, ptr: u32) -> u32 {
        let p = self.value(Op::PtrAccessChain, ptr, &[base, index]);
        self.value(Op::Load, self.uint, &[p, 2, 4]) // Aligned 4
    }
    fn store_word(&mut self, base: u32, index: u32, ptr: u32, v: u32) {
        let p = self.value(Op::PtrAccessChain, ptr, &[base, index]);
        self.emit(Op::Store, &[p, v, 2, 4]);
    }
}

impl Arithmetic for Shader {
    fn constant(&mut self, n: u32) -> u32 {
        self.m.global(Op::Constant, Some(self.uint), &[n])
    }
    fn mul(&mut self, a: u32, b: u32) -> u32 {
        self.value(Op::IMul, self.uint, &[a, b])
    }
    fn div(&mut self, a: u32, b: u32) -> u32 {
        self.value(Op::UDiv, self.uint, &[a, b])
    }
    fn sub(&mut self, a: u32, b: u32) -> u32 {
        self.value(Op::ISub, self.uint, &[a, b])
    }
    fn gt(&mut self, a: u32, b: u32) -> u32 {
        self.value(Op::UGreaterThan, self.bool_, &[a, b])
    }
    fn or(&mut self, a: u32, b: u32) -> u32 {
        self.value(Op::LogicalOr, self.bool_, &[a, b])
    }
    fn and(&mut self, a: u32, b: u32) -> u32 {
        self.value(Op::LogicalAnd, self.bool_, &[a, b])
    }
    fn select(&mut self, test: u32, yes: u32, no: u32) -> u32 {
        self.value(Op::Select, self.uint, &[test, yes, no])
    }
}

/// Push layout: src/dst/count addresses (u64), max records, source stride (bytes), index
/// elements, axis limits[3], total limit, has_count (u32). Output records have no padding.
pub fn indirect_sanitize_cs(shape: Shape) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(Capability::Shader);
    m.capability(Capability::Int64);
    m.capability(Capability::PhysicalStorageBufferAddresses);
    m.set_model(
        spirv::AddressingModel::PhysicalStorageBuffer64,
        spirv::MemoryModel::GLSL450,
    );
    let void = m.global(Op::TypeVoid, None, &[]);
    let fn_ty = m.global(Op::TypeFunction, None, &[void]);
    let uint = m.global(Op::TypeInt, None, &[32, 0]);
    let ulong = m.global(Op::TypeInt, None, &[64, 0]);
    let bool_ = m.global(Op::TypeBool, None, &[]);
    let v3u = m.global(Op::TypeVector, None, &[uint, 3]);
    let physical = StorageClass::PhysicalStorageBuffer as u32;
    let ptr = m.global(Op::TypePointer, None, &[physical, uint]);
    m.decorate(ptr, Decoration::ArrayStride, &[4]);
    let pc = StorageClass::PushConstant as u32;
    let fields = [
        ulong, ulong, ulong, uint, uint, uint, uint, uint, uint, uint, uint,
    ];
    let push = m.global(Op::TypeStruct, None, &fields);
    m.decorate(push, Decoration::Block, &[]);
    for (i, offset) in [0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 52]
        .into_iter()
        .enumerate()
    {
        m.member_decorate(push, i as u32, Decoration::Offset, &[offset]);
    }
    let p_push = m.global(Op::TypePointer, None, &[pc, push]);
    let p_uint = m.global(Op::TypePointer, None, &[pc, uint]);
    let p_ulong = m.global(Op::TypePointer, None, &[pc, ulong]);
    let params = m.global_var(p_push, StorageClass::PushConstant, None);
    let p_gid = m.global(Op::TypePointer, None, &[StorageClass::Input as u32, v3u]);
    let gid = m.global_var(p_gid, StorageClass::Input, None);
    m.decorate(
        gid,
        Decoration::BuiltIn,
        &[spirv::BuiltIn::GlobalInvocationId as u32],
    );
    let f = m.id();
    let entry = m.id();
    let mut s = Shader {
        m,
        w: Vec::new(),
        uint,
        bool_,
    };
    s.emit(Op::Function, &[void, f, 0, fn_ty]);
    s.label(entry);
    let zero = s.constant(0);
    let one = s.constant(1);
    let g = s.value(Op::Load, v3u, &[gid]);
    let tid = s.value(Op::CompositeExtract, uint, &[g, 0]);
    let fields: Vec<u32> = fields
        .into_iter()
        .enumerate()
        .map(|(i, ty)| {
            let index = s.constant(i as u32);
            let p = s.value(
                Op::AccessChain,
                if ty == ulong { p_ulong } else { p_uint },
                &[params, index],
            );
            s.value(Op::Load, ty, &[p])
        })
        .collect();
    let [src, dst, count, max, stride, elements, lx, ly, lz, total, has_count] = fields[..] else {
        unreachable!()
    };
    let dst_ptr = s.value(Op::ConvertUToPtr, ptr, &[dst]);
    let counted = s.gt(has_count, zero);
    // Always use a readable pointer, including uncounted executions. Software SIMD
    // implementations can speculate uniform physical-pointer loads across a branch;
    // selecting the source as a dummy prevents a null load in their inactive lanes.
    let count_or_src = s.value(Op::Select, ulong, &[counted, count, src]);
    let count_ptr = s.value(Op::ConvertUToPtr, ptr, &[count_or_src]);
    let n = s.load_word(count_ptr, zero, ptr);
    let n = s.min(n, max);
    let active = s.select(counted, n, max);
    let store_count = s.m.id();
    let stored_count = s.m.id();
    let first = s.value(Op::IEqual, bool_, &[tid, zero]);
    s.emit(Op::SelectionMerge, &[stored_count, 0]);
    s.emit(Op::BranchConditional, &[first, store_count, stored_count]);
    s.label(store_count);
    s.store_word(dst_ptr, zero, ptr, active);
    s.emit(Op::Branch, &[stored_count]);
    s.label(stored_count);
    let body = s.m.id();
    let end = s.m.id();
    let inside = s.value(Op::ULessThan, bool_, &[tid, active]);
    s.emit(Op::SelectionMerge, &[end, 0]);
    s.emit(Op::BranchConditional, &[inside, body, end]);
    s.label(body);
    // Byte offsets use 64-bit arithmetic: padded source strides can span more than 4 GiB.
    let tid64 = s.value(Op::UConvert, ulong, &[tid]);
    let stride64 = s.value(Op::UConvert, ulong, &[stride]);
    let offset = s.value(Op::IMul, ulong, &[tid64, stride64]);
    let address = s.value(Op::IAdd, ulong, &[src, offset]);
    let src_ptr = s.value(Op::ConvertUToPtr, ptr, &[address]);
    let words = match shape {
        Shape::Draw => 4,
        Shape::Indexed => 5,
        Shape::Groups => 3,
    };
    let mut r = [zero; 5];
    for (i, v) in r[..words].iter_mut().enumerate() {
        let index = s.constant(i as u32);
        *v = s.load_word(src_ptr, index, ptr);
    }
    let r = sanitize(&mut s, shape, r, [lx, ly, lz], total, elements);
    let width = s.constant(words as u32);
    let offset = s.mul(tid, width);
    let offset = s.value(Op::IAdd, uint, &[offset, one]);
    for (i, &v) in r[..words].iter().enumerate() {
        let index = s.constant(i as u32);
        let index = s.value(Op::IAdd, uint, &[offset, index]);
        s.store_word(dst_ptr, index, ptr, v);
    }
    s.emit(Op::Branch, &[end]);
    s.label(end);
    s.emit(Op::Return, &[]);
    s.emit(Op::FunctionEnd, &[]);
    s.m.add_function(&s.w);
    s.m.entry_point(ExecutionModel::GLCompute, f, "main", &[gid, params]);
    s.m.exec_mode(f, ExecutionMode::LocalSize, &[GROUP, 1, 1]);
    s.m.finish()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    struct Cpu;
    impl Arithmetic for Cpu {
        fn constant(&mut self, n: u32) -> u32 {
            n
        }
        fn mul(&mut self, a: u32, b: u32) -> u32 {
            a.wrapping_mul(b)
        }
        fn div(&mut self, a: u32, b: u32) -> u32 {
            a / b
        }
        fn sub(&mut self, a: u32, b: u32) -> u32 {
            a.wrapping_sub(b)
        }
        fn gt(&mut self, a: u32, b: u32) -> u32 {
            u32::from(a > b)
        }
        fn or(&mut self, a: u32, b: u32) -> u32 {
            a | b
        }
        fn and(&mut self, a: u32, b: u32) -> u32 {
            a & b
        }
        fn select(&mut self, test: u32, yes: u32, no: u32) -> u32 {
            if test != 0 {
                yes
            } else {
                no
            }
        }
    }

    pub(crate) fn reference(
        shape: Shape,
        r: [u32; 5],
        limits: [u32; 3],
        total: u32,
        elements: u32,
    ) -> [u32; 5] {
        sanitize(&mut Cpu, shape, r, limits, total, elements)
    }

    #[test]
    fn shader_validates() {
        for shape in [Shape::Draw, Shape::Indexed, Shape::Groups] {
            super::super::tests::validate(&indirect_sanitize_cs(shape));
        }
    }

    #[test]
    fn group_axes_total_zeros_and_original_product_overflow() {
        let run = |g, limit, total| reference(Shape::Groups, g, limit, total, 0);
        assert_eq!(run([9, 8, 7, 0, 0], [4, 3, 2], 100), [4, 3, 2, 0, 0]);
        assert_eq!(run([4, 4, 4, 0, 0], [9; 3], 32), [4, 4, 2, 0, 0]);
        assert_eq!(run([4, 4, 4, 0, 0], [9; 3], 3), [3, 1, 1, 0, 0]);
        assert_eq!(run([u32::MAX, 2, 1, 0, 0], [1; 3], 1), [0; 5]);
        assert_eq!(run([65536, 65536, 1, 0, 0], [65535; 3], u32::MAX), [0; 5]);
        assert_eq!(run([u32::MAX; 5], [65535; 3], u32::MAX), [0; 5]);
        for axis in 0..3 {
            let mut r = [u32::MAX, u32::MAX, u32::MAX, 0, 0];
            r[axis] = 0;
            let out = run(r, [65535; 3], u32::MAX);
            assert_eq!(out[axis], 0);
            assert_eq!(out[..3].iter().map(|&v| u64::from(v)).product::<u64>(), 0);
        }
        assert_eq!(
            run([u32::MAX, 1, 1, 0, 0], [u32::MAX; 3], u32::MAX),
            [u32::MAX, 1, 1, 0, 0]
        );
    }

    #[test]
    fn group_boundaries_obey_limits_without_product_wrap() {
        let edge = [0, 1, 2, 65535, 65536, 65537, u32::MAX];
        for x in edge {
            for y in edge {
                for z in edge {
                    let raw = [x, y, z, 0, 0];
                    let product = u128::from(x) * u128::from(y) * u128::from(z);
                    for (limits, total) in [([65535; 3], 32), ([u32::MAX; 3], u32::MAX)] {
                        let r = reference(Shape::Groups, raw, limits, total, 0);
                        if product > u128::from(u32::MAX) {
                            assert_eq!(r, [0; 5]);
                        }
                        let n = u128::from(r[0]) * u128::from(r[1]) * u128::from(r[2]);
                        assert!(n <= u128::from(total));
                        assert!(r[..3].iter().zip(limits).all(|(&g, max)| g <= max));
                        if product <= u128::from(total)
                            && raw[..3].iter().zip(limits).all(|(&g, max)| g <= max)
                        {
                            assert_eq!(r, raw);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn indexed_draws_reject_only_out_of_bound_or_wrapped_ranges() {
        let run = |shape, r, elements| reference(shape, r, [0; 3], 0, elements);
        assert_eq!(
            run(Shape::Indexed, [3, 1, 7, u32::MAX, 0], 10),
            [3, 1, 7, u32::MAX, 0]
        );
        for r in [
            [4, 1, 7, 0, 0],
            [2, 1, u32::MAX, 0, 0],
            [u32::MAX, 1, 1, 0, 0],
            [1, 1, 0, 0, u32::MAX],
        ] {
            assert_eq!(run(Shape::Indexed, r, 10), [0; 5]);
        }
        assert_eq!(run(Shape::Indexed, [0, 1, 0, 0, 0], 0), [0, 1, 0, 0, 0]);
        assert_eq!(
            run(Shape::Indexed, [u32::MAX, 1, 0, 0, 0], u32::MAX),
            [u32::MAX, 1, 0, 0, 0]
        );
        assert_eq!(
            run(Shape::Indexed, [u32::MAX, 1, 1, 0, 0], u32::MAX),
            [0; 5]
        );
    }

    #[test]
    fn draws_preserve_large_offsets_counts_and_instance_products() {
        for shape in [Shape::Draw, Shape::Indexed] {
            for mut r in [
                [3, 1, 0, 0, 0],
                [2000, 10000, 0, 0, 0],
                [3, 70000, 0, 0, 0],
                [(1 << 24) + 1, 1, 0, 0, 0],
                [1 << 24, 1 << 16, 0, 0, 0],
            ] {
                // GPU-driven renderers use a running offset into instance data.
                r[if shape == Shape::Indexed { 4 } else { 3 }] = 70000;
                assert_eq!(reference(shape, r, [0; 3], 0, u32::MAX), r);
            }
        }
        let r = [3, 1, (1 << 24) + 1, 70000, 0];
        assert_eq!(reference(Shape::Draw, r, [0; 3], 0, 0), r);
    }

    #[test]
    fn draw_range_boundaries_match_widened_arithmetic() {
        let edge = [0, 1, 65536, 70000, 1 << 24, u32::MAX - 1, u32::MAX];
        for shape in [Shape::Draw, Shape::Indexed] {
            for count in edge {
                for first in edge {
                    for bound in edge {
                        for instances in [false, true] {
                            let mut r = [1, 1, 0, 0, 0];
                            let end = u64::from(first) + u64::from(count);
                            let limit = if instances || shape == Shape::Draw {
                                u32::MAX
                            } else {
                                bound
                            };
                            if instances {
                                r[1] = count;
                                r[if shape == Shape::Indexed { 4 } else { 3 }] = first;
                            } else {
                                r[0] = count;
                                r[2] = first;
                            }
                            let index_fits = shape != Shape::Indexed || !instances || bound >= 1;
                            let valid = end <= u64::from(limit) && index_fits;
                            assert_eq!(
                                reference(shape, r, [0; 3], 0, bound),
                                if valid { r } else { [0; 5] }
                            );
                        }
                    }
                }
            }
        }
    }
}
