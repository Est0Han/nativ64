//! The compute shader that composes the planes of a `PresentX` call (`docs/gpu.md`, G3).
//!
//! A console presents up to two display planes: the lower-tier console shows its scene in plane
//! 0 and its interface in plane 1, at their own sizes, and the display blends plane 1 over plane
//! 0 with premultiplied alpha. The shader writes, for each pixel of the output, `over + under *
//! (1 - over.a)`, both sampled (linear) at the pixel's centre mapped into each plane's source
//! window.
//!
//! Bindings (set 0): 0 and 1 the under and over planes (combined image samplers), 2 the output
//! (`rgba8` storage image). Push constants: three `vec4`: the under window (offset.xy, scale.zw,
//! in normalized coordinates), the over window, and the output size in `xy`.

use spirv::{Capability, Decoration, Dim, ExecutionMode, ExecutionModel, ImageFormat, Op};
use spirv::{StorageClass, Word};

use super::builder::{inst, Module};

/// Invocations per workgroup side.
pub const COMPOSITE_GROUP: u32 = 8;

/// Bytes of the push constants.
pub const COMPOSITE_PUSH_BYTES: u32 = 48;

pub fn plane_composite_cs() -> Vec<u32> {
    let mut m = Module::new();
    m.capability(Capability::Shader);
    let void = m.global(Op::TypeVoid, None, &[]);
    let fn_ty = m.global(Op::TypeFunction, None, &[void]);
    let f32_ = m.global(Op::TypeFloat, None, &[32]);
    let u32_ = m.global(Op::TypeInt, None, &[32, 0]);
    let i32_ = m.global(Op::TypeInt, None, &[32, 1]);
    let bool_ = m.global(Op::TypeBool, None, &[]);
    let v2f = m.global(Op::TypeVector, None, &[f32_, 2]);
    let v4f = m.global(Op::TypeVector, None, &[f32_, 4]);
    let v2u = m.global(Op::TypeVector, None, &[u32_, 2]);
    let v3u = m.global(Op::TypeVector, None, &[u32_, 3]);
    let v2i = m.global(Op::TypeVector, None, &[i32_, 2]);
    let v2b = m.global(Op::TypeVector, None, &[bool_, 2]);
    let dim = Dim::Dim2D as Word;
    let sampled_img = m.global(
        Op::TypeImage,
        None,
        &[f32_, dim, 0, 0, 0, 1, ImageFormat::Unknown as Word],
    );
    let sampled = m.global(Op::TypeSampledImage, None, &[sampled_img]);
    let storage_img = m.global(
        Op::TypeImage,
        None,
        &[f32_, dim, 0, 0, 0, 2, ImageFormat::Rgba8 as Word],
    );
    let uc = StorageClass::UniformConstant as Word;
    let p_sampled = m.global(Op::TypePointer, None, &[uc, sampled]);
    let p_storage = m.global(Op::TypePointer, None, &[uc, storage_img]);
    let p_in_v3u = m.global(Op::TypePointer, None, &[StorageClass::Input as Word, v3u]);
    let push = m.global(Op::TypeStruct, None, &[v4f, v4f, v4f]);
    let pc = StorageClass::PushConstant as Word;
    let p_push = m.global(Op::TypePointer, None, &[pc, push]);
    let p_push_v4 = m.global(Op::TypePointer, None, &[pc, v4f]);

    let under = m.global_var(p_sampled, StorageClass::UniformConstant, None);
    let over = m.global_var(p_sampled, StorageClass::UniformConstant, None);
    let out = m.global_var(p_storage, StorageClass::UniformConstant, None);
    let gid = m.global_var(p_in_v3u, StorageClass::Input, None);
    let params = m.global_var(p_push, StorageClass::PushConstant, None);
    for (i, v) in [under, over, out].into_iter().enumerate() {
        m.decorate(v, Decoration::DescriptorSet, &[0]);
        m.decorate(v, Decoration::Binding, &[i as Word]);
    }
    m.decorate(out, Decoration::NonReadable, &[]);
    m.decorate(
        gid,
        Decoration::BuiltIn,
        &[spirv::BuiltIn::GlobalInvocationId as Word],
    );
    m.decorate(push, Decoration::Block, &[]);
    for i in 0..3 {
        m.member_decorate(push, i, Decoration::Offset, &[16 * i]);
    }

    let c = |m: &mut Module, ty: Word, bits: u32| m.global(Op::Constant, Some(ty), &[bits]);
    let idx: Vec<Word> = (0..3).map(|i| c(&mut m, u32_, i)).collect();
    let zero = c(&mut m, f32_, 0f32.to_bits());
    let half = c(&mut m, f32_, 0.5f32.to_bits());
    let one = c(&mut m, f32_, 1f32.to_bits());
    let half2 = m.global(Op::ConstantComposite, Some(v2f), &[half, half]);

    let f = m.id();
    let mut w = Vec::new();
    let id = |m: &mut Module| m.id();
    w.extend(inst(Op::Function, &[void, f, 0, fn_ty]));
    let entry = id(&mut m);
    let (body, end) = (id(&mut m), id(&mut m));
    w.extend(inst(Op::Label, &[entry]));
    let g = id(&mut m);
    w.extend(inst(Op::Load, &[v3u, g, gid]));
    let gxy = id(&mut m);
    w.extend(inst(Op::VectorShuffle, &[v2u, gxy, g, g, 0, 1]));
    let mut window = Vec::new();
    for &i in &idx {
        let (p, v) = (id(&mut m), id(&mut m));
        w.extend(inst(Op::AccessChain, &[p_push_v4, p, params, i]));
        w.extend(inst(Op::Load, &[v4f, v, p]));
        window.push(v);
    }
    let size = id(&mut m);
    w.extend(inst(
        Op::VectorShuffle,
        &[v2f, size, window[2], window[2], 0, 1],
    ));
    let fxy = id(&mut m);
    w.extend(inst(Op::ConvertUToF, &[v2f, fxy, gxy]));
    let (lt, inside) = (id(&mut m), id(&mut m));
    w.extend(inst(Op::FOrdLessThan, &[v2b, lt, fxy, size]));
    w.extend(inst(Op::All, &[bool_, inside, lt]));
    w.extend(inst(Op::SelectionMerge, &[end, 0]));
    w.extend(inst(Op::BranchConditional, &[inside, body, end]));

    w.extend(inst(Op::Label, &[body]));
    let (centre, uv) = (id(&mut m), id(&mut m));
    w.extend(inst(Op::FAdd, &[v2f, centre, fxy, half2]));
    w.extend(inst(Op::FDiv, &[v2f, uv, centre, size]));
    let mut colour = Vec::new();
    for (plane, &win) in [under, over].iter().zip(&window) {
        let (off, scale, scaled, at) = (id(&mut m), id(&mut m), id(&mut m), id(&mut m));
        w.extend(inst(Op::VectorShuffle, &[v2f, off, win, win, 0, 1]));
        w.extend(inst(Op::VectorShuffle, &[v2f, scale, win, win, 2, 3]));
        w.extend(inst(Op::FMul, &[v2f, scaled, uv, scale]));
        w.extend(inst(Op::FAdd, &[v2f, at, off, scaled]));
        let (s, texel) = (id(&mut m), id(&mut m));
        w.extend(inst(Op::Load, &[sampled, s, *plane]));
        let lod = spirv::ImageOperands::LOD.bits();
        w.extend(inst(
            Op::ImageSampleExplicitLod,
            &[v4f, texel, s, at, lod, zero],
        ));
        colour.push(texel);
    }
    let (alpha, keep, kept, blended) = (id(&mut m), id(&mut m), id(&mut m), id(&mut m));
    w.extend(inst(Op::CompositeExtract, &[f32_, alpha, colour[1], 3]));
    w.extend(inst(Op::FSub, &[f32_, keep, one, alpha]));
    w.extend(inst(Op::VectorTimesScalar, &[v4f, kept, colour[0], keep]));
    w.extend(inst(Op::FAdd, &[v4f, blended, colour[1], kept]));
    let (coord, img) = (id(&mut m), id(&mut m));
    w.extend(inst(Op::Bitcast, &[v2i, coord, gxy]));
    w.extend(inst(Op::Load, &[storage_img, img, out]));
    w.extend(inst(Op::ImageWrite, &[img, coord, blended]));
    w.extend(inst(Op::Branch, &[end]));

    w.extend(inst(Op::Label, &[end]));
    w.extend(inst(Op::Return, &[]));
    w.extend(inst(Op::FunctionEnd, &[]));
    m.add_function(&w);
    m.entry_point(
        ExecutionModel::GLCompute,
        f,
        "main",
        &[gid, under, over, out, params],
    );
    m.exec_mode(
        f,
        ExecutionMode::LocalSize,
        &[COMPOSITE_GROUP, COMPOSITE_GROUP, 1],
    );
    m.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plane_composite_shader_validates() {
        super::super::tests::validate(&plane_composite_cs());
    }
}
