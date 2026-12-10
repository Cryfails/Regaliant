//! Tests of the store build's layout choice against the draw's: the same answer for every (descriptor total, switch), whatever
//! device limit a report gives, the ordinary layout of a program over the push rule, and the pools' per-set counts holding a
//! program's descriptors.

use super::*;
use crate::gpu::native_frame::{setpool, stagedecode};

/// A stage of the sample record whose translation output has these bindings (as in `layout::tests`).
fn stage(fragment: bool, bindings: &[(u32, BindingKind)]) -> Translated {
    let mut record = super::super::tests::sample().vs;
    if fragment {
        record.spec = record.spec.replacen("s1 v ", "s1 f ", 1);
    }
    let mut t = crate::gpu::shaders::translate_code_unkept(&record.code, record.code_hash, record.key_spec().unwrap()).unwrap();
    t.out.bindings = bindings.iter().map(|&(binding, kind)| tr::Binding { binding, kind }).collect();
    t.out.sgpr_pc = None;
    t
}

/// `n` storage buffers (one descriptor each) from slot `first`.
fn buffers(first: u32, n: u32) -> Vec<(u32, BindingKind)> {
    (0..n).map(|i| (first + i, BindingKind::Buffer(i as usize))).collect()
}

const PUSH: u32 = vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR.as_raw();

/// The store build asks `push_fits` of the stages' outputs (`wholeset::relayout`); the draw asks the same function. For every total
/// around the edge (split over a vertex and a pixel stage in three ways) and the switch on and off: one answer, the rule's, and the
/// record's set layout flags follow it. A total of 12 stays a push layout (change-nothing case).
#[test]
fn the_store_build_and_the_draw_give_one_layout_answer_for_every_total_and_switch() {
    for total in [0u32, 1, 12, 16, 31, 32, 33, 34, 36, 64, 100] {
        for vs_part in [0, total / 2, total] {
            let (vs, ps) = (stage(false, &buffers(0, vs_part)), stage(true, &buffers(0, total - vs_part)));
            let outs = [&vs.out, &ps.out];
            assert_eq!(descriptor_total(&vs.out, false) + descriptor_total(&ps.out, false), total);
            for switch in [true, false] {
                let answer = stagedecode::push_fits_with(switch, &outs);
                assert_eq!(answer, switch && total <= 32, "total {total} switch {switch}");
                assert_eq!(answer, setpool::push_choice(switch, total), "total {total} switch {switch}");
                let (flags, _, bindings) = layout_out((&vs.out, false), Some((&ps.out, false)), answer);
                assert_eq!(flags == PUSH, answer, "total {total} switch {switch}");
                assert_eq!(flags & !PUSH, 0);
                assert_eq!(bindings.iter().map(|b| b.count).sum::<u32>(), total);
            }
            // The function the store build is handed is the engine's switch on.
            assert_eq!(stagedecode::push_fits(&outs), stagedecode::push_fits_with(true, &outs));
        }
    }
    let (vs, ps) = (stage(false, &buffers(0, 6)), stage(true, &buffers(0, 6)));
    assert!(stagedecode::push_fits(&[&vs.out, &ps.out]), "a total of 12 stays a push layout");
}

/// One image table (64 sampled images) is over the rule alone: an ordinary layout, the same bindings as the push layout would hold,
/// no push flag. The vertex-only form asks the same.
#[test]
fn a_program_over_32_descriptors_is_stored_with_an_ordinary_layout_and_the_same_bindings() {
    let vs = stage(false, &[(0, BindingKind::ImageArray(0)), (1, BindingKind::SgprData)]);
    let ps = stage(true, &[(0, BindingKind::ImageArray(1))]);
    for (outs, ps_out) in [(vec![&vs.out], None), (vec![&vs.out, &ps.out], Some((&ps.out, false)))] {
        assert!(!stagedecode::push_fits(&outs));
        let (flags, _, bindings) = layout_out((&vs.out, false), ps_out, false);
        let (pushed, _, pushed_bindings) = layout_out((&vs.out, false), ps_out, true);
        assert_eq!((flags, pushed), (0, PUSH));
        assert_eq!(bindings, pushed_bindings);
        assert!(bindings.iter().map(|b| b.count).sum::<u32>() > 32);
    }
}

/// An ordinary set has to come from a pool that holds its descriptors (vkCreateDescriptorPool: the `pPoolSizes` counts; an empty pool
/// that cannot hold one set is `descriptor_set_unavailable`). A program with every kind of binding in both stages, each once: the
/// counts of each descriptor type are within one set's counts of a pool, and no type is missing from the pool.
#[test]
fn the_pool_per_set_counts_hold_a_program_of_every_binding_kind_in_both_stages() {
    let kinds = [
        BindingKind::SgprData, BindingKind::SgprUniform, BindingKind::Buffer(1), BindingKind::Image(2), BindingKind::ImageAlt(3),
        BindingKind::StorageImage(4), BindingKind::StorageImageMips(5), BindingKind::ImageArray(6), BindingKind::Sampler(7),
        BindingKind::CompareSampler(8), BindingKind::Gds, BindingKind::Debug, BindingKind::Watchdog, BindingKind::LodStats,
        BindingKind::Address(9), BindingKind::Marks, BindingKind::TexelBuffer(10),
    ];
    let all = |first: u32| kinds.iter().enumerate().map(|(i, &k)| (first + i as u32, k)).collect::<Vec<_>>();
    let (vs, ps) = (stage(false, &all(0)), stage(true, &all(40)));
    let (_, _, bindings) = layout_out((&vs.out, false), Some((&ps.out, false)), false);
    assert!(!stagedecode::push_fits(&[&vs.out, &ps.out]));
    let mut used: Vec<(i32, u32)> = Vec::new();
    for b in &bindings {
        match used.iter_mut().find(|u| u.0 == b.kind as i32) {
            Some(u) => u.1 += b.count,
            None => used.push((b.kind as i32, b.count)),
        }
    }
    for (kind, count) in used {
        let per_set = setpool::POOL_PER_SET.iter().find(|(t, _)| t.as_raw() == kind).map(|p| p.1);
        assert!(per_set.is_some_and(|n| count <= n), "descriptor type {kind}: {count} against {per_set:?}");
    }
}
