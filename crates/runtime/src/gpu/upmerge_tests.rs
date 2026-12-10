//! Tests of the upscaler helpers' descriptors as a device offer: the merge, merge-up, exposure and mask kernels' set layouts are the same
//! bindings on a made-up report that offers the push layout and on one that does not (only the create flag differs), and the writes
//! each record makes match those bindings one for one (the set path writes the same descriptors the push path pushes).

use super::*;
use crate::gpu::native_frame::setpool::PUSH_EXTENSION;
use crate::gpu::offer::{Offer, Report};
use crate::gpu::offer_modes::modes;
use crate::gpu::spirv_code::FloatFacts;

fn report(max: Option<u32>) -> Report {
    let mut r = Report::everything();
    match max {
        Some(m) => r.limits.max_push_descriptors = m,
        None => {
            r.extensions.remove(PUSH_EXTENSION);
            r.limits.max_push_descriptors = 0;
        }
    }
    r
}

/// What a helper's layout is on a device that reports `r`: the create flags and the bindings as the creation passes them.
type Layout = (vk::DescriptorSetLayoutCreateFlags, Vec<(u32, vk::DescriptorType, u32, vk::ShaderStageFlags)>);

fn layouts_on(r: Report) -> Vec<Layout> {
    let flags = plainset::layout_flags(modes(&Offer::from_report(r), &FloatFacts::NONE).push_descriptors);
    let of = |b: &[vk::DescriptorSetLayoutBinding<'_>]| (flags, b.iter().map(|b| (b.binding, b.descriptor_type, b.descriptor_count, b.stage_flags)).collect());
    vec![of(&merge_bindings()), of(&merge_up_bindings()), of(&expo_bindings()), of(&mask_bindings())]
}

/// Without the extension (or below its 32) every kernel's set layout is an ordinary one; with it, the push layout; the bindings
/// are the same on both (the set path writes the same bindings the push path pushes).
#[test]
fn every_kernel_has_the_same_bindings_on_the_push_and_the_set_layout() {
    let push = layouts_on(report(Some(32)));
    for max in [None, Some(0), Some(8), Some(31)] {
        let set = layouts_on(report(max));
        assert_eq!(set.len(), 4);
        for (a, b) in push.iter().zip(&set) {
            assert_eq!(a.0, vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR, "{max:?}");
            assert_eq!(b.0, vk::DescriptorSetLayoutCreateFlags::empty(), "{max:?}");
            assert_eq!(a.1, b.1, "{max:?}");
        }
    }
    // The change-nothing case: a report that offers more than the minimum is the layout of a report that offers the minimum.
    assert_eq!(push, layouts_on(report(Some(256))));
    // (One descriptor a binding, compute only, every kernel.)
    for (_, bindings) in &push {
        assert!(bindings.iter().all(|b| b.2 == 1 && b.3 == vk::ShaderStageFlags::COMPUTE));
    }
}

/// The writes of each record are one per binding, with its binding number and type, so a set made from the layout takes them
/// (vkUpdateDescriptorSets) as the push takes them.
#[test]
fn the_writes_of_every_record_match_the_bindings_of_its_layout() {
    let img = [vk::DescriptorImageInfo::default()];
    let buf = [vk::DescriptorBufferInfo::default()];
    let three = [img, img, img];
    let two = [img, img];
    let key = |w: &[vk::WriteDescriptorSet<'_>]| w.iter().map(|w| (w.dst_binding, w.descriptor_type, w.descriptor_count)).collect::<Vec<_>>();
    let layout = |b: &[vk::DescriptorSetLayoutBinding<'_>]| b.iter().map(|b| (b.binding, b.descriptor_type, b.descriptor_count)).collect::<Vec<_>>();
    assert_eq!(key(&merge_writes(&three, &buf)), layout(&merge_bindings()));
    assert_eq!(key(&merge_up_writes(&two, &buf)), layout(&merge_up_bindings()));
    assert_eq!(key(&expo_writes(&buf, &img)), layout(&expo_bindings()));
    assert_eq!(key(&mask_writes(&two)), layout(&mask_bindings()));
}
