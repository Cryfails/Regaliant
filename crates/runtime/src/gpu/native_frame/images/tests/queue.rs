//! The sparse bind queue in a family of its own (piece prtb8queue): on made-up device reports, which family binds, the plan for its queue, and the queue
//! families the sparse image is shared over (`imagelife::sparse_sharing_families`: `CONCURRENT` over the families in use and the bind family; `EXCLUSIVE`
//! where the bind queue is in the family the image is used in). No device.

use super::*;
use crate::gpu::native_frame::imagelife::{sharing_families, sparse_sharing_families};
use crate::gpu::native_frame::images::sparse::dense::{self, Route};
use crate::gpu::native_frame::images::sparse::make::{self, Ask, Verdict, fakes::FakeProbe};
use crate::gpu::native_frame::images::sparse::offer::{QueuePlan, SparseFamily, SparseReport, offer_of, plan_queue};

fn fam(flags: vk::QueueFlags, count: u32) -> SparseFamily {
    SparseFamily { flags, count }
}

fn gfx() -> vk::QueueFlags {
    vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER
}

/// A made-up device that offers every sparse feature and strict reads, with the given families (main family 0).
fn report(families: Vec<SparseFamily>) -> SparseReport {
    SparseReport { binding: true, image2d: true, image3d: true, samples2: true, samples4: true, samples8: true, samples16: true, strict: true, std2d_shape: true, std2d_ms_shape: true, std3d_shape: true, main_family: 0, families }
}

fn ask() -> Ask {
    Ask { format: vk::Format::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED, flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: false, samples: vk::SampleCountFlags::TYPE_1, width: 128, height: 128, depth: 1, layers: 4, levels: 8 }
}

/// What `attempt::sparse_try` composes: the families in use (the gfx family, and in the live engine the compute family), the bind family, the route.
fn sharing_for(r: &SparseReport, live: bool, compute: Option<u32>) -> (Option<Vec<u32>>, Verdict) {
    let offer = offer_of(r);
    let mut in_use = vec![r.main_family];
    if live {
        in_use.extend(compute);
    }
    let v = make::verdict(true, true, false, &offer, &ask(), &mut FakeProbe::yes());
    (sparse_sharing_families(&in_use, offer.queue_family), v)
}

#[test]
fn a_bind_family_that_is_the_main_family_changes_nothing() {
    // The main family has the bit: the bind queue is the main queue, and the image is shared exactly as the dense image is.
    let r = report(vec![fam(gfx() | vk::QueueFlags::SPARSE_BINDING, 2), fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 1)]);
    assert_eq!(plan_queue(&offer_of(&r), 0, None, None), Some(QueuePlan::Main));
    for live in [false, true] {
        for compute in [None, Some(1)] {
            let (s, v) = sharing_for(&r, live, compute);
            let mut in_use = vec![0];
            if live {
                in_use.extend(compute);
            }
            assert_eq!(s, sharing_families(live, &in_use), "live {live} compute {compute:?}: the same families as the dense image");
            assert_eq!(v, Verdict::Sparse);
        }
    }
    assert_eq!(sharing_for(&r, false, None).0, None, "one family: EXCLUSIVE, as before");
}

#[test]
fn a_sparse_queue_in_another_family_is_route_b_and_the_image_is_concurrent_over_both() {
    // Main family 0 has no sparse bit; family 2 (transfer only) has it. Route B stays (no fallback name), the bind queue is one new queue of family 2.
    let r = report(vec![fam(gfx(), 2), fam(vk::QueueFlags::COMPUTE, 2), fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 1)]);
    let o = offer_of(&r);
    assert_eq!(o.queue_family, Some(2));
    assert_eq!(plan_queue(&o, 0, None, None), Some(QueuePlan::New(2)));
    let (replay, v) = sharing_for(&r, false, None);
    assert_eq!(v, Verdict::Sparse, "no fallback for want of a queue in the main family");
    assert_eq!(dense::route_of(o.fallback(crate::gpu::native_frame::images::sparse::offer::ImageKind::Image2D)), Route::Normal);
    assert_eq!(replay, Some(vec![0, 2]), "a replay records on one queue, the bind queue is another family");
    assert_eq!(sharing_for(&r, true, None).0, Some(vec![0, 2]));
    assert_eq!(sharing_for(&r, true, Some(1)).0, Some(vec![0, 1, 2]), "the live engine's compute family and the bind family");
}

#[test]
fn the_bind_queue_may_be_the_copy_or_compute_queue_of_the_engine() {
    let r = report(vec![fam(gfx(), 2), fam(vk::QueueFlags::COMPUTE | vk::QueueFlags::SPARSE_BINDING, 2), fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 1)]);
    let o = offer_of(&r);
    // The first family with the bit is the compute family: its queue is the engine's (`QueuePlan::Compute`), shared with the draws that run on it.
    assert_eq!(o.queue_family, Some(1));
    assert_eq!(plan_queue(&o, 0, Some(2), Some(1)), Some(QueuePlan::Compute));
    assert_eq!(sharing_for(&r, true, Some(1)).0, Some(vec![0, 1]), "already in use: no family added");
    assert_eq!(sharing_for(&r, false, None).0, Some(vec![0, 1]), "a replay does not use the compute family but the bind queue does");
    // The copy family has the bit and the compute family does not.
    let r2 = report(vec![fam(gfx(), 2), fam(vk::QueueFlags::COMPUTE, 2), fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 1)]);
    assert_eq!(plan_queue(&offer_of(&r2), 0, Some(2), Some(1)), Some(QueuePlan::Copy));
    assert_eq!(sharing_for(&r2, true, Some(1)).0, Some(vec![0, 1, 2]));
}

#[test]
fn no_family_with_the_bit_or_no_queue_in_it_is_still_the_named_dense_route() {
    let none = report(vec![fam(gfx(), 2), fam(vk::QueueFlags::TRANSFER, 1)]);
    assert_eq!(offer_of(&none).queue_family, None);
    assert_eq!(sharing_for(&none, false, None).1, Verdict::Dense("prt_sparse_no_queue"));
    let empty = report(vec![fam(gfx(), 2), fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 0)]);
    assert_eq!(offer_of(&empty).queue_family, None, "a family with the bit and no queue binds nothing");
    assert_eq!(sharing_for(&empty, true, None).1, Verdict::Dense("prt_sparse_no_queue"));
}

#[test]
fn the_sharing_families_are_distinct_and_in_order_whatever_the_inputs() {
    assert_eq!(sparse_sharing_families(&[0], None), None);
    assert_eq!(sparse_sharing_families(&[0], Some(0)), None);
    assert_eq!(sparse_sharing_families(&[0, 0], Some(0)), None);
    assert_eq!(sparse_sharing_families(&[3], Some(3)), None, "the family index is not assumed to be 0");
    assert_eq!(sparse_sharing_families(&[0], Some(2)), Some(vec![0, 2]));
    assert_eq!(sparse_sharing_families(&[2], Some(0)), Some(vec![2, 0]));
    assert_eq!(sparse_sharing_families(&[0, 1], Some(1)), Some(vec![0, 1]));
    assert_eq!(sparse_sharing_families(&[0, 1], Some(2)), Some(vec![0, 1, 2]));
    assert_eq!(sparse_sharing_families(&[0, 1, 0], None), Some(vec![0, 1]));
    assert_eq!(sparse_sharing_families(&[], Some(1)), None);
}
