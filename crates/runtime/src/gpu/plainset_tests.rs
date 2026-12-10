//! Tests of the helpers' descriptors as a device offer (`plainset`): made-up reports with and without VK_KHR_push_descriptor give the push
//! flag or the ordinary layout; the ring of ordinary sets over a fake pool device (fill, put aside, retire after `RETIRE_FLIPS` and the
//! batch sequence, reuse, errors); the push path touches no pool (must change nothing).

use super::*;
use crate::gpu::native_frame::setpool::{push_offered, PUSH_EXTENSION};
use crate::gpu::offer::{Offer, Report};
use crate::gpu::offer_modes::modes;
use crate::gpu::spirv_code::FloatFacts;
use ash::vk::Handle;

/// The report with the extension and `max` push descriptors, or without the extension (`None`).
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

/// The flag a helper's set layout takes on a device that reports `r`: the mode the device creation records, through the one rule.
fn flags_on(r: Report) -> vk::DescriptorSetLayoutCreateFlags {
    layout_flags(modes(&Offer::from_report(r), &FloatFacts::NONE).push_descriptors)
}

/// Every value of the offer: the push flag only where the report offers the layout (the extension with at least 32 descriptors),
/// the ordinary layout (no flag) on every other report.
#[test]
fn the_helper_layout_is_the_push_layout_only_where_the_report_offers_it() {
    for (max, offered) in [(None, false), (Some(0), false), (Some(8), false), (Some(31), false), (Some(32), true), (Some(33), true), (Some(256), true)] {
        let r = report(max);
        assert_eq!(push_offered(&r), offered, "{max:?}");
        let want = if offered { vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR } else { vk::DescriptorSetLayoutCreateFlags::empty() };
        assert_eq!(flags_on(r), want, "{max:?}");
    }
    assert_eq!(layout_flags(false), vk::DescriptorSetLayoutCreateFlags::empty());
    assert_eq!(layout_flags(true), vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR);
    // A report of nothing at all (a made-up Vulkan 1.0 device) is the ordinary layout too.
    assert_eq!(flags_on(Report::nothing()), vk::DescriptorSetLayoutCreateFlags::empty());
}

/// A pool device that holds `capacity` sets a pool and counts what was made, taken and reset.
struct Counting {
    capacity: u32,
    taken: Vec<u32>,
    resets: u32,
    fail_create: bool,
    fail_allocate: Option<vk::Result>,
}

impl Counting {
    fn new(capacity: u32) -> Self {
        Counting { capacity, taken: Vec::new(), resets: 0, fail_create: false, fail_allocate: None }
    }
}

impl PoolDevice for Counting {
    fn create(&mut self, sets: u32, sizes: &[vk::DescriptorPoolSize]) -> Result<vk::DescriptorPool, vk::Result> {
        assert_eq!(sets, POOL_SETS);
        // Every type a helper uses holds PER_SET_MAX descriptors a set.
        for ty in [vk::DescriptorType::STORAGE_IMAGE, vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::COMBINED_IMAGE_SAMPLER] {
            assert!(sizes.iter().any(|s| s.ty == ty && s.descriptor_count >= PER_SET_MAX * POOL_SETS), "{ty:?}");
        }
        if self.fail_create {
            return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        }
        self.taken.push(0);
        Ok(vk::DescriptorPool::from_raw(self.taken.len() as u64))
    }

    fn allocate(&mut self, pool: vk::DescriptorPool, _layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, vk::Result> {
        if let Some(e) = self.fail_allocate {
            return Err(e);
        }
        let at = pool.as_raw() as usize - 1;
        if self.taken[at] == self.capacity {
            return Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY);
        }
        self.taken[at] += 1;
        Ok(vk::DescriptorSet::from_raw(pool.as_raw() * 1000 + self.taken[at] as u64))
    }

    fn reset(&mut self, pool: vk::DescriptorPool) {
        self.taken[pool.as_raw() as usize - 1] = 0;
        self.resets += 1;
    }

    fn destroy(&mut self, _pool: vk::DescriptorPool) {}
}

/// `n` sets in the flip `frame`, with `done` the completed sequence and `seq` the next batch's.
fn take(ring: &mut Ring, dev: &mut Counting, n: u32, frame: u64, done: u64, seq: u64) {
    for _ in 0..n {
        ring.set_for(dev, vk::DescriptorSetLayout::null(), frame, done, &mut || seq).expect("a set");
    }
}

/// The ordinary-set fallback: sets come from a pool until it is full, then from a new one; a pool put aside is not reset before
/// `RETIRE_FLIPS` flips and the completed sequence reaching the one taken then; after that it is reset (once) and used again with no pool made.
#[test]
fn the_ring_fills_a_pool_puts_it_aside_and_resets_it_after_the_retire_flips_and_the_batch_sequence() {
    let mut dev = Counting::new(4);
    let mut ring = Ring::default();
    // Flip 1: ten sets over a pool of four: three pools.
    take(&mut ring, &mut dev, 10, 1, 0, 7);
    assert_eq!((ring.pools(), dev.taken.clone(), dev.resets), (3, vec![4, 4, 2], 0));
    // Flips before the time came: nothing is reset, and the sequence is not taken (a closure that panics is never called).
    let mut never = || -> u64 { panic!("the sequence is taken only RETIRE_FLIPS flips on") };
    ring.set_for(&mut dev, vk::DescriptorSetLayout::null(), RETIRE_FLIPS, 100, &mut never).expect("a set");
    assert_eq!(dev.resets, 0);
    // The flip it came: the sequence is taken (7), the work is not complete (6 done): still not reset.
    take(&mut ring, &mut dev, 1, 1 + RETIRE_FLIPS, 6, 7);
    assert_eq!(dev.resets, 0);
    // The work completed (7 done): the two full pools are reset, once each, at the next flip's look.
    take(&mut ring, &mut dev, 1, 2 + RETIRE_FLIPS, 7, 9);
    assert_eq!(dev.resets, 2);
    // The reset pools are used again (one set is in the first already): no pool is made for the 7 more that fill the two.
    take(&mut ring, &mut dev, 7, 2 + RETIRE_FLIPS, 7, 9);
    assert_eq!((ring.pools(), dev.taken.clone()), (3, vec![4, 4, 4]));
    // The third pool was put aside only now: it is not reset, so the next set takes a new pool.
    take(&mut ring, &mut dev, 1, 2 + RETIRE_FLIPS, 7, 9);
    assert_eq!((ring.pools(), dev.resets), (4, 2));
}

/// The ring looks at the pools once a flip, not once a set; a set in the same flip never resets anything.
#[test]
fn the_ring_looks_at_the_pools_once_a_flip() {
    let mut dev = Counting::new(2);
    let mut ring = Ring::default();
    take(&mut ring, &mut dev, 4, 1, 0, 1);
    let mut calls = 0u32;
    for _ in 0..3 {
        ring.set_for(&mut dev, vk::DescriptorSetLayout::null(), 1 + RETIRE_FLIPS, 0, &mut || {
            calls += 1;
            1
        })
        .expect("a set");
    }
    // One look at the pools put aside, though three sets were taken.
    assert_eq!(calls, 1);
}

/// A pool that cannot be made, and an allocation that fails for another reason than a full pool, are errors (nothing is made up).
#[test]
fn the_ring_reports_a_set_it_cannot_give() {
    let mut dev = Counting::new(4);
    dev.fail_create = true;
    let mut ring = Ring::default();
    assert_eq!(ring.set_for(&mut dev, vk::DescriptorSetLayout::null(), 1, 0, &mut || 0), Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    dev.fail_create = false;
    dev.fail_allocate = Some(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    assert_eq!(ring.set_for(&mut dev, vk::DescriptorSetLayout::null(), 1, 0, &mut || 0), Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
    // A full pool with nothing given (a pool that cannot hold even one set) is an error, not a loop of new pools.
    dev.fail_allocate = Some(vk::Result::ERROR_OUT_OF_POOL_MEMORY);
    assert_eq!(ring.set_for(&mut dev, vk::DescriptorSetLayout::null(), 1, 0, &mut || 0), Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY));
}

/// Must change nothing: where the layout is the push layout the writes go to the push call as they are and no pool is touched.
#[test]
fn the_push_path_hands_the_writes_to_the_push_call_and_takes_no_set() {
    let info = [vk::DescriptorBufferInfo { buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE }];
    let writes = [vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)];
    let mut seen = Vec::new();
    let before = RING.lock().pools();
    let r = unsafe {
        bind(vk::CommandBuffer::null(), vk::PipelineLayout::null(), vk::DescriptorSetLayout::null(), true, &writes, |w| {
            seen.extend(w.iter().map(|x| (x.dst_binding, x.descriptor_type, x.dst_set)));
        })
    };
    assert_eq!(r, Ok(()));
    assert_eq!(seen, vec![(2, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorSet::null())]);
    assert_eq!(RING.lock().pools(), before);
}
