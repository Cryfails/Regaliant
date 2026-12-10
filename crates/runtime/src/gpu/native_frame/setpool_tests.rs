//! Tests of `setpool.rs`: the push rule, and the frame's pools of ordinary sets on a fake pool device (a made-up Vulkan: pools of a
//! few sets, the errors vkAllocateDescriptorSets gives for a full pool).

use super::*;
use ash::vk::Handle;

/// A pool device that holds `capacity` sets a pool and gives `full` when a pool has none left (or always `always`).
struct Fake {
    capacity: u32,
    full: vk::Result,
    always: Option<vk::Result>,
    create_fails: bool,
    taken: Vec<u32>,
    created: Vec<(u32, Vec<vk::DescriptorPoolSize>)>,
    resets: Vec<u64>,
    destroyed: Vec<u64>,
    next_set: u64,
}

impl Fake {
    fn new(capacity: u32) -> Self {
        Fake { capacity, full: vk::Result::ERROR_OUT_OF_POOL_MEMORY, always: None, create_fails: false, taken: Vec::new(), created: Vec::new(), resets: Vec::new(), destroyed: Vec::new(), next_set: 1 }
    }

    fn index(pool: vk::DescriptorPool) -> usize {
        (pool.as_raw() - 1000) as usize
    }
}

impl PoolDevice for Fake {
    fn create(&mut self, sets: u32, sizes: &[vk::DescriptorPoolSize]) -> Result<vk::DescriptorPool, vk::Result> {
        if self.create_fails {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        self.taken.push(0);
        self.created.push((sets, sizes.to_vec()));
        Ok(vk::DescriptorPool::from_raw(1000 + self.taken.len() as u64 - 1))
    }

    fn allocate(&mut self, pool: vk::DescriptorPool, _layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, vk::Result> {
        if let Some(e) = self.always {
            return Err(e);
        }
        let i = Self::index(pool);
        if self.taken[i] >= self.capacity {
            return Err(self.full);
        }
        self.taken[i] += 1;
        self.next_set += 1;
        Ok(vk::DescriptorSet::from_raw(self.next_set))
    }

    fn reset(&mut self, pool: vk::DescriptorPool) {
        self.resets.push(pool.as_raw());
        self.taken[Self::index(pool)] = 0;
    }

    fn destroy(&mut self, pool: vk::DescriptorPool) {
        self.destroyed.push(pool.as_raw());
    }
}

fn layout() -> vk::DescriptorSetLayout {
    vk::DescriptorSetLayout::from_raw(7)
}

/// The rule at every total around its edge, and the whole range: a program of 32 descriptors or fewer is pushed, one of 33 or more
/// takes an ordinary set (the whole-game census holds compute programs of up to 36 slots).
#[test]
fn a_program_over_32_descriptors_takes_an_ordinary_layout_and_one_at_32_takes_push() {
    assert_eq!(PUSH_DESCRIPTORS_GUARANTEED, 32);
    for total in [0, 1, 16, 31, 32] {
        assert!(push_layout(total), "{total}");
    }
    for total in [33, 34, 36, 64, 256, u32::MAX] {
        assert!(!push_layout(total), "{total}");
    }
    for total in 0..=300 {
        assert_eq!(push_layout(total), total <= 32);
    }
}

/// The draw path asks the same rule: its answer at every total is the rule's (the engine's push switch is on), whatever limit a
/// made-up device reports (32 and 256 here: the rule has no device input, so a program stored on one is the layout on both).
#[test]
fn graphics_and_compute_take_the_same_push_rule_on_a_made_up_max_push_of_32_and_of_256() {
    use crate::gpu::offer::{Offer, Report};
    for max in [32, 256] {
        let mut r = Report::everything();
        r.limits.max_push_descriptors = max;
        let offer = Offer::from_report(r);
        assert!(!offer.push_descriptors_below_guarantee(), "{max}");
        assert!(offer.lacks().is_empty(), "{max}");
        for total in 0..=300 {
            assert_eq!(super::super::stagedecode::push_fits_total(total), push_layout(total), "{max} {total}");
            assert_eq!(push_layout(total), total <= PUSH_DESCRIPTORS_GUARANTEED, "{max} {total}");
        }
    }
    // The device value does not move the edge: 33 descriptors are an ordinary set even where the device could push 256.
    assert!(!super::super::stagedecode::push_fits_total(33));
    assert!(super::super::stagedecode::push_fits_total(32));
}

/// A pool of the sizes the per-set counts and the sets of a pool make (vkCreateDescriptorPool: `maxSets` and `pPoolSizes`).
#[test]
fn a_pool_holds_the_sets_of_a_pool_times_the_per_set_counts() {
    let mut book = Book::default();
    let mut dev = Fake::new(100);
    book.set_for(&mut dev, layout()).unwrap();
    assert_eq!(dev.created.len(), 1);
    let (sets, sizes) = &dev.created[0];
    assert_eq!(*sets, POOL_SETS);
    assert_eq!(sizes.len(), POOL_PER_SET.len());
    for (size, &(ty, per_set)) in sizes.iter().zip(POOL_PER_SET.iter()) {
        assert_eq!((size.ty, size.descriptor_count), (ty, per_set * POOL_SETS));
    }
}

#[test]
fn a_full_pool_moves_to_the_next_pool() {
    // Both errors a full pool gives (vkAllocateDescriptorSets: out of pool memory, fragmented pool).
    for full in [vk::Result::ERROR_OUT_OF_POOL_MEMORY, vk::Result::ERROR_FRAGMENTED_POOL] {
        let mut book = Book::default();
        let mut dev = Fake::new(2);
        dev.full = full;
        let sets: Vec<u64> = (0..5).map(|_| book.set_for(&mut dev, layout()).unwrap().as_raw()).collect();
        // Five sets of two a pool: three pools, the third with one set, every set its own.
        assert_eq!(dev.created.len(), 3, "{full:?}");
        assert_eq!(dev.taken, vec![2, 2, 1]);
        assert_eq!(book.given, vec![2, 2, 1]);
        let mut unique = sets.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 5);
    }
}

#[test]
fn a_failure_on_an_empty_pool_is_descriptor_set_unavailable() {
    // A layout no pool can hold: the first pool is empty when it fails, so no pool after it is tried.
    for e in [vk::Result::ERROR_OUT_OF_POOL_MEMORY, vk::Result::ERROR_FRAGMENTED_POOL, vk::Result::ERROR_OUT_OF_HOST_MEMORY] {
        let mut book = Book::default();
        let mut dev = Fake::new(2);
        dev.always = Some(e);
        assert_eq!(book.set_for(&mut dev, layout()), Err(refusal::DESCRIPTOR_SET_UNAVAILABLE), "{e:?}");
        assert_eq!(dev.created.len(), 1, "{e:?}");
        assert_eq!(book.given, vec![0]);
    }
    // An error that is not a full pool on a pool with sets is the same refusal (the next pool is not tried for it).
    let mut book = Book::default();
    let mut dev = Fake::new(2);
    book.set_for(&mut dev, layout()).unwrap();
    dev.always = Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
    assert_eq!(book.set_for(&mut dev, layout()), Err(refusal::DESCRIPTOR_SET_UNAVAILABLE));
    assert_eq!(dev.created.len(), 1);
    // A pool the device cannot make.
    let mut book = Book::default();
    let mut dev = Fake::new(2);
    dev.create_fails = true;
    assert_eq!(book.set_for(&mut dev, layout()), Err(refusal::DESCRIPTOR_SET_UNAVAILABLE));
    assert!(book.pools.is_empty());
}

#[test]
fn reset_frees_only_used_pools() {
    let mut book = Book::default();
    let mut dev = Fake::new(2);
    // Nothing taken: nothing reset.
    book.reset(&mut dev);
    assert!(dev.resets.is_empty());
    // A frame of five sets uses three pools; the reset frees all three, once each.
    for _ in 0..5 {
        book.set_for(&mut dev, layout()).unwrap();
    }
    book.reset(&mut dev);
    assert_eq!(dev.resets, vec![1000, 1001, 1002]);
    assert_eq!(book.given, vec![0, 0, 0]);
    // The next frame takes one set, from the first pool again (no pool is made), and its reset frees that pool only.
    dev.resets.clear();
    let before = dev.created.len();
    book.set_for(&mut dev, layout()).unwrap();
    assert_eq!(dev.created.len(), before);
    book.reset(&mut dev);
    assert_eq!(dev.resets, vec![1000]);
    // A frame that took nothing resets nothing.
    dev.resets.clear();
    book.reset(&mut dev);
    assert!(dev.resets.is_empty());
}

#[test]
fn destroy_frees_every_pool_and_starts_over() {
    let mut book = Book::default();
    let mut dev = Fake::new(1);
    for _ in 0..3 {
        book.set_for(&mut dev, layout()).unwrap();
    }
    book.destroy(&mut dev);
    assert_eq!(dev.destroyed, vec![1000, 1001, 1002]);
    assert!(book.pools.is_empty() && book.given.is_empty());
    // And it can be used again.
    assert!(book.set_for(&mut dev, layout()).is_ok());
}
