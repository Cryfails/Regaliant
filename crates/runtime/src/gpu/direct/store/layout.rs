//! The store's own pipeline layout facts: the push constant range and the descriptor set layout a
//! program's translations need (`push_ranges`, `layout`). They come from our translator's output
//! (`Output::bindings`, `Output::sgpr_pc`) and nothing else, so the store neither calls the old
//! core's exec module nor reads any state of it. The record writer uses `layout` and
//! `Sources::check` compares its result with the record. The tests keep the reference
//! executor's shared layout forms compatible.

use super::Binding;
use crate::gpu::shaders::Translated;
use ash::vk;
use rdna::translate::{self as tr, BindingKind};

/// The push constant range of a draw whose stages read their SGPR data offset from it
/// (`Spec::sgpr_pc`): one dword per stage, the vertex stage's at 0 and the pixel stage's at
/// `sgpr_pc_offset(Fragment)`, 8 bytes in all.
const SGPR_PC_BYTES: u32 = 8;
const SGPR_PC_RANGES: [vk::PushConstantRange; 1] = [vk::PushConstantRange {
    stage_flags: vk::ShaderStageFlags::from_raw(vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw()),
    offset: 0,
    size: SGPR_PC_BYTES,
}];

/// `SGPR_PC_RANGES` with the mesh stage, the range of a device that enables it (`offer_mesh::graphics_stages`: a mesh shader's push block must lie in a range
/// that names its stage, and a push names the stages of the range exactly, Vulkan `vkCmdPushConstants`).
const SGPR_PC_RANGES_MESH: [vk::PushConstantRange; 1] = [vk::PushConstantRange {
    stage_flags: vk::ShaderStageFlags::from_raw(SGPR_PC_RANGES[0].stage_flags.as_raw() | vk::ShaderStageFlags::MESH_EXT.as_raw()),
    offset: 0,
    size: SGPR_PC_BYTES,
}];

pub(super) fn push_ranges(sgpr_pc: bool) -> &'static [vk::PushConstantRange] {
    push_ranges_of(sgpr_pc, crate::gpu::offer_mesh::is_enabled())
}

/// `push_ranges` for a device that does (`mesh`) or does not enable the mesh stage: without it the bytes and flags are exactly the earlier ones.
pub(super) fn push_ranges_of(sgpr_pc: bool, mesh: bool) -> &'static [vk::PushConstantRange] {
    match (sgpr_pc, mesh) {
        (false, _) => &[],
        (true, false) => &SGPR_PC_RANGES,
        (true, true) => &SGPR_PC_RANGES_MESH,
    }
}

/// The push constant range of a compute program whose SGPR data offset is a push constant
/// (`Spec::sgpr_pc`, offset 0 for the compute stage, `tr::sgpr_pc_offset`): one dword. The native
/// compute form takes a uniform SGPR block instead (`Spec::sgpr_ubo`) and has no push constants,
/// so `Output::sgpr_pc` is None for it; the range is here so a layout can name it either way.
const SGPR_PC_COMPUTE_RANGES: [vk::PushConstantRange; 1] = [vk::PushConstantRange {
    stage_flags: vk::ShaderStageFlags::COMPUTE,
    offset: 0,
    size: 4,
}];

pub(super) fn compute_push_ranges(sgpr_pc: bool) -> &'static [vk::PushConstantRange] {
    if sgpr_pc { &SGPR_PC_COMPUTE_RANGES } else { &[] }
}

/// The descriptor type and count of a binding, or None for one that is no descriptor (an
/// address-mode buffer). No wildcard arm: a new `BindingKind` does not build until it is placed.
fn descriptor(kind: BindingKind, bindless: bool) -> Option<(vk::DescriptorType, u32)> {
    use vk::DescriptorType as T;
    // The fixed layout (`Spec::bindless`): no descriptor of the program's own. Its images and samplers are elements of the
    // bindless set, its SGPR data and buffers are read by device address (push constants and the data's address entries); a
    // binding of any other kind is refused by the translator (`layout_fixed_unsupported`).
    if bindless {
        return None;
    }
    match kind {
        // A bindless translation's images and samplers are elements of the bindless set, no descriptors of the program's own.
        BindingKind::Image(_) | BindingKind::ImageAlt(_) | BindingKind::StorageImage(_) | BindingKind::Sampler(_) | BindingKind::CompareSampler(_)
            | BindingKind::ImageArray(_) if bindless => None,
        BindingKind::Address(_) => None,
        BindingKind::SgprData | BindingKind::Buffer(_) | BindingKind::Gds | BindingKind::Debug
            | BindingKind::Watchdog | BindingKind::LodStats | BindingKind::Marks => Some((T::STORAGE_BUFFER, 1)),
        BindingKind::SgprUniform => Some((T::UNIFORM_BUFFER, 1)),
        BindingKind::Image(_) | BindingKind::ImageAlt(_) => Some((T::SAMPLED_IMAGE, 1)),
        BindingKind::ImageArray(_) => Some((T::SAMPLED_IMAGE, tr::IMAGE_TABLE_LEN)),
        BindingKind::StorageImage(_) => Some((T::STORAGE_IMAGE, 1)),
        BindingKind::StorageImageMips(_) => Some((T::STORAGE_IMAGE, tr::MIP_VIEWS)),
        BindingKind::Sampler(_) | BindingKind::CompareSampler(_) => Some((T::SAMPLER, 1)),
        // Only the bindless table holds texel buffers (the fixed layout returned above).
        BindingKind::TexelBuffer(_) => None,
    }
}

/// The record's layout fields for a vertex stage and an optional pixel stage: the descriptor set
/// layout flags (`push`: push descriptors), whether either stage reads its SGPR data offset from
/// the push constants, and the descriptor bindings (the vertex stage's first, then the pixel
/// stage's, each in the translation's order, with their stage flags).
pub(in crate::gpu::native_pass::direct) fn layout(vs: &Translated, ps: Option<&Translated>, push: bool) -> (u32, bool, Vec<Binding>) {
    layout_out_for(vs.spec.stage, (&vs.out, vs.spec.bindless), ps.map(|p| (&p.out, p.spec.bindless)), push)
}

/// The one layout every bindless program has (the fixed layout): the bindless set 0 and the one push range
/// (`native_frame::bindless::PUSH_RANGE`), no set of the program's own. Its record fields: no set layout flags, a push range
/// the stages read their SGPR data offset from, no descriptor bindings.
pub(crate) fn native_layout() -> (u32, bool, Vec<Binding>) {
    // The record's `push` is true and so its set layout flags say push (`Program::validate`); no set is made from them.
    (vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR.as_raw(), true, Vec::new())
}

/// `layout` over the translations' outputs alone (what the layout is made of), each with its `Spec::bindless`.
pub(crate) fn layout_out(vs: (&tr::Output, bool), ps: Option<(&tr::Output, bool)>, push: bool) -> (u32, bool, Vec<Binding>) {
    layout_out_for(tr::Stage::Vertex, vs, ps, push)
}

/// `layout_out` for a first stage of kind `first`: the geometry set's mesh form (`Stage::MeshGs`) names its own stage on its bindings (`MESH_EXT`), every other
/// pre-raster stage uses its own descriptor visibility.
pub(crate) fn layout_out_for(first: tr::Stage, vs: (&tr::Output, bool), ps: Option<(&tr::Output, bool)>, push: bool) -> (u32, bool, Vec<Binding>) {
    if vs.1 && ps.is_none_or(|p| p.1) {
        return native_layout();
    }
    let mut bindings = Vec::new();
    let first_flags = match first {
        tr::Stage::MeshGs(_) => vk::ShaderStageFlags::MESH_EXT,
        tr::Stage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        _ => vk::ShaderStageFlags::VERTEX,
    };
    for (stage, flags) in [(Some(vs), first_flags), (ps, vk::ShaderStageFlags::FRAGMENT)] {
        for b in stage.into_iter().flat_map(|(t, _)| &t.bindings) {
            if let Some((kind, count)) = descriptor(b.kind, stage.is_some_and(|(_, bindless)| bindless)) {
                bindings.push(Binding { slot: b.binding, kind: kind.as_raw() as u32, count, stages: flags.as_raw() });
            }
        }
    }
    let flags = if push { vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR.as_raw() } else { 0 };
    let sgpr_pc = vs.0.sgpr_pc.is_some() || ps.is_some_and(|(p, _)| p.sgpr_pc.is_some());
    (flags, sgpr_pc, bindings)
}

/// The number of descriptors a stage's bindings take in a descriptor set (address-mode buffers take none): what a
/// push layout is limited by.
pub(crate) fn descriptor_total(out: &tr::Output, bindless: bool) -> u32 {
    out.bindings.iter().filter_map(|b| descriptor(b.kind, bindless)).map(|(_, count)| count).sum()
}

/// The record's layout fields for a compute program: as `layout`, with the compute stage's flag
/// on every binding.
pub(super) fn compute_layout(cs: &Translated, push: bool) -> (u32, bool, Vec<Binding>) {
    let mut bindings = Vec::new();
    for b in &cs.out.bindings {
        if let Some((kind, count)) = descriptor(b.kind, cs.spec.bindless) {
            bindings.push(Binding { slot: b.binding, kind: kind.as_raw() as u32, count, stages: vk::ShaderStageFlags::COMPUTE.as_raw() });
        }
    }
    let flags = if push { vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR.as_raw() } else { 0 };
    (flags, cs.out.sgpr_pc.is_some(), bindings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::exec;

    const VARIANTS: usize = 17;
    const KINDS: [BindingKind; VARIANTS] = [
        BindingKind::SgprData, BindingKind::SgprUniform, BindingKind::Buffer(1), BindingKind::Image(2),
        BindingKind::ImageAlt(3), BindingKind::StorageImage(4), BindingKind::StorageImageMips(5),
        BindingKind::ImageArray(6), BindingKind::Sampler(7), BindingKind::CompareSampler(8), BindingKind::Gds,
        BindingKind::Debug, BindingKind::Watchdog, BindingKind::LodStats, BindingKind::Address(9), BindingKind::Marks, BindingKind::TexelBuffer(10),
    ];

    /// A distinct number for each variant. No wildcard arm: a new `BindingKind` breaks this build
    /// until it has a number here and, through `VARIANTS`, a place in `KINDS`.
    fn number(kind: BindingKind) -> usize {
        match kind {
            BindingKind::SgprData => 0,
            BindingKind::SgprUniform => 1,
            BindingKind::Buffer(_) => 2,
            BindingKind::Image(_) => 3,
            BindingKind::ImageAlt(_) => 4,
            BindingKind::StorageImage(_) => 5,
            BindingKind::StorageImageMips(_) => 6,
            BindingKind::ImageArray(_) => 7,
            BindingKind::Sampler(_) => 8,
            BindingKind::CompareSampler(_) => 9,
            BindingKind::Gds => 10,
            BindingKind::Debug => 11,
            BindingKind::Watchdog => 12,
            BindingKind::LodStats => 13,
            BindingKind::Address(_) => 14,
            BindingKind::Marks => 15,
            BindingKind::TexelBuffer(_) => 16,
        }
    }

    fn stage(fragment: bool, bindings: &[(u32, BindingKind)], sgpr_pc: Option<u32>) -> Translated {
        let mut record = super::super::tests::sample().vs;
        if fragment {
            record.spec = record.spec.replacen("s2 v ", "s2 f ", 1);
        }
        let mut t = crate::gpu::shaders::translate_code_unkept(&record.code, record.code_hash, record.key_spec().unwrap()).unwrap();
        t.out.bindings = bindings.iter().map(|&(binding, kind)| tr::Binding { binding, kind }).collect();
        t.out.sgpr_pc = sgpr_pc;
        t
    }

    fn all_kinds(first: u32) -> Vec<(u32, BindingKind)> {
        KINDS.iter().enumerate().map(|(i, &k)| (first + i as u32, k)).collect()
    }

    fn same(vs: &Translated, ps: Option<&Translated>) {
        for push in [false, true] {
            assert_eq!(layout(vs, ps, push), exec::draw::a7_layout(vs, ps, push), "push {push} ps {}", ps.is_some());
        }
    }

    #[test]
    fn the_variant_list_names_every_kind_once() {
        let mut seen: Vec<usize> = KINDS.iter().map(|&k| number(k)).collect();
        seen.sort();
        assert_eq!(seen, (0..VARIANTS).collect::<Vec<_>>());
    }

    #[test]
    fn native_layout_equals_a7_layout_for_every_kind() {
        for &kind in &KINDS {
            let (vs, ps) = (stage(false, &[(3, kind)], None), stage(true, &[(5, kind)], None));
            same(&vs, None);
            same(&vs, Some(&ps));
            same(&stage(false, &[], None), Some(&ps));
        }
        same(&stage(false, &all_kinds(0), None), None);
        same(&stage(false, &all_kinds(0), None), Some(&stage(true, &all_kinds(40), None)));
    }

    #[test]
    fn sgpr_pc_is_set_by_either_stage() {
        let cases = [(Some(0), None, true), (None, Some(4), true), (None, None, false), (Some(0), Some(4), true)];
        for (vs_pc, ps_pc, expected) in cases {
            let (vs, ps) = (stage(false, &[], vs_pc), stage(true, &[], ps_pc));
            same(&vs, Some(&ps));
            assert_eq!(layout(&vs, Some(&ps), false).1, expected);
        }
        for (vs_pc, expected) in [(Some(0), true), (None, false)] {
            let vs = stage(false, &[], vs_pc);
            same(&vs, None);
            assert_eq!(layout(&vs, None, true).1, expected);
        }
        // A pixel stage's request does not count when the program has no pixel stage.
        let (vs, ps) = (stage(false, &[], None), stage(true, &[], Some(4)));
        assert!(!layout(&vs, None, false).1 && layout(&vs, Some(&ps), false).1);
    }

    #[test]
    fn bindings_keep_the_order_and_the_stage_flags_with_an_address_between() {
        let vs = stage(false, &[(7, BindingKind::SgprData), (2, BindingKind::Address(0)), (9, BindingKind::Buffer(1)),
            (4, BindingKind::Address(2)), (1, BindingKind::Sampler(3))], None);
        let ps = stage(true, &[(7, BindingKind::SgprUniform), (3, BindingKind::Address(1)), (0, BindingKind::ImageArray(0)),
            (5, BindingKind::StorageImageMips(1))], None);
        same(&vs, Some(&ps));
        let (_, _, bindings) = layout(&vs, Some(&ps), false);
        let (v, f) = (vk::ShaderStageFlags::VERTEX.as_raw(), vk::ShaderStageFlags::FRAGMENT.as_raw());
        let storage = vk::DescriptorType::STORAGE_BUFFER.as_raw() as u32;
        assert_eq!(bindings, vec![
            Binding { slot: 7, kind: storage, count: 1, stages: v },
            Binding { slot: 9, kind: storage, count: 1, stages: v },
            Binding { slot: 1, kind: vk::DescriptorType::SAMPLER.as_raw() as u32, count: 1, stages: v },
            Binding { slot: 7, kind: vk::DescriptorType::UNIFORM_BUFFER.as_raw() as u32, count: 1, stages: f },
            Binding { slot: 0, kind: vk::DescriptorType::SAMPLED_IMAGE.as_raw() as u32, count: tr::IMAGE_TABLE_LEN, stages: f },
            Binding { slot: 5, kind: vk::DescriptorType::STORAGE_IMAGE.as_raw() as u32, count: tr::MIP_VIEWS, stages: f },
        ]);
    }

    /// The push range of the non-bindless layouts names the mesh stage only where the device enables it (a push names the stages of its range exactly, Vulkan
    /// `vkCmdPushConstants`; `VkDraw::push_sgpr_bases` takes `offer_mesh::graphics_stages`): without it the flags and bytes are exactly the earlier ones.
    #[test]
    fn mesh_push_ranges_follow_the_offer() {
        let key = |r: &[vk::PushConstantRange]| r.iter().map(|r| (r.stage_flags.as_raw(), r.offset, r.size)).collect::<Vec<_>>();
        let (v, f, m) = (vk::ShaderStageFlags::VERTEX.as_raw(), vk::ShaderStageFlags::FRAGMENT.as_raw(), vk::ShaderStageFlags::MESH_EXT.as_raw());
        assert!(push_ranges_of(false, false).is_empty() && push_ranges_of(false, true).is_empty());
        assert_eq!(key(push_ranges_of(true, false)), vec![(v | f, 0, SGPR_PC_BYTES)]);
        assert_eq!(key(push_ranges_of(true, true)), vec![(v | f | m, 0, SGPR_PC_BYTES)]);
        assert_eq!(key(push_ranges_of(true, false)), key(exec::sgpr_pc_ranges(vk::ShaderStageFlags::VERTEX, true)), "off: the exec range");
        // The stage a push of this device names is the range's: no mesh bit while the device has not enabled the stage.
        assert_eq!(crate::gpu::offer_mesh::graphics_stages(), vk::ShaderStageFlags::empty());
        // A geometry program's bindings name the mesh stage, any other first stage the vertex stage.
        let vs = stage(false, &[(7, BindingKind::SgprData)], None);
        let (_, _, plain) = layout_out_for(tr::Stage::Vertex, (&vs.out, false), None, false);
        let (_, _, mesh) = layout_out_for(tr::Stage::MeshGs(tr::MeshOut::Triangles), (&vs.out, false), None, false);
        let (_, _, tess) = layout_out_for(tr::Stage::TessEval, (&vs.out, false), None, false);
        assert_eq!((plain[0].stages, mesh[0].stages, tess[0].stages), (v, m, vk::ShaderStageFlags::TESSELLATION_EVALUATION.as_raw()));
    }

    #[test]
    fn push_ranges_equal_exec() {
        for used in [false, true] {
            let key = |r: &[vk::PushConstantRange]| r.iter().map(|r| (r.stage_flags.as_raw(), r.offset, r.size)).collect::<Vec<_>>();
            assert_eq!(key(push_ranges(used)), key(exec::sgpr_pc_ranges(vk::ShaderStageFlags::VERTEX, used)), "used {used}");
        }
        assert_eq!(SGPR_PC_BYTES, tr::sgpr_pc_offset(tr::Stage::Fragment) + 4);
    }
}

#[cfg(test)]
#[path = "layout_push_tests.rs"]
mod layout_push_tests;
