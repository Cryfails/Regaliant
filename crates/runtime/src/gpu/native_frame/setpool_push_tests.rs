//! Tests of the layout choice's cases (`push_choice`, the engine's switch, made-up device reports) and of the ordinary-set fallback
//! over a fake pool device. The store build's side is `direct/store/layout_push_tests.rs`.

use super::*;
use crate::gpu::offer::{Offer, Report};
use ash::vk::Handle;

/// The choice at every total for the switch on and off: the switch off gives an ordinary layout at every total (even 0), on gives
/// the rule. Compute and graphics ask the one function with the one switch (`push_switch`, the device's offer; on where no device exists).
#[test]
fn the_choice_is_the_switch_and_the_rule_at_every_total() {
    assert!(push_switch(), "no device in a unit test: the engine's push layout");
    for total in 0..=300u32 {
        assert_eq!(push_choice(true, total), total <= 32, "{total}");
        assert!(!push_choice(false, total), "{total}");
        assert_eq!(super::super::stagedecode::push_fits_total(total), push_choice(push_switch(), total), "{total}");
    }
    assert!(!push_choice(false, 0) && !push_choice(false, 12) && !push_choice(false, u32::MAX));
}

/// Made-up device reports of 0, 8, 32 and 256 push descriptors with the extension named: the layout answer of the stores is the same on
/// all four (the rule reads no limit above 32; a stored layout is the layout on every device), and the two reports below the guarantee are not stopped (they offer no
/// push layout, `push_offered`, and take the set layout). Must change nothing: a total of 12 stays a push layout on all four reports, the switch on.
#[test]
fn the_layout_answer_is_the_same_on_every_made_up_report_and_12_stays_push() {
    let totals = [0u32, 1, 12, 31, 32, 33, 36, 64, 256];
    let answers = |_: &Offer| totals.map(super::super::stagedecode::push_fits_total);
    let mut seen: Vec<[bool; 9]> = Vec::new();
    for (max, stopped) in [(0u32, true), (8, true), (32, false), (256, false)] {
        let mut r = Report::everything();
        r.limits.max_push_descriptors = max;
        let offer = Offer::from_report(r);
        assert_eq!(offer.push_descriptors_below_guarantee(), stopped, "{max}");
        assert_eq!(offer.lacks(), Vec::<&str>::new(), "{max}");
        assert_eq!(push_offered(&offer.report), !stopped, "{max}");
        let a = answers(&offer);
        assert!(a[2], "a total of 12 is a push layout on a report of {max}");
        assert_eq!(a, totals.map(|t| t <= 32), "{max}");
        seen.push(a);
    }
    assert!(seen.windows(2).all(|w| w[0] == w[1]));
}

/// A pool device that holds `capacity` sets a pool and counts what was made, taken and reset.
struct Counting {
    capacity: u32,
    taken: Vec<u32>,
    resets: u32,
}

impl PoolDevice for Counting {
    fn create(&mut self, _sets: u32, _sizes: &[vk::DescriptorPoolSize]) -> Result<vk::DescriptorPool, vk::Result> {
        self.taken.push(0);
        Ok(vk::DescriptorPool::from_raw(self.taken.len() as u64))
    }

    fn allocate(&mut self, pool: vk::DescriptorPool, _layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, vk::Result> {
        let at = pool.as_raw() as usize - 1;
        if self.taken[at] == self.capacity {
            return Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY);
        }
        self.taken[at] += 1;
        Ok(vk::DescriptorSet::from_raw(1))
    }

    fn reset(&mut self, pool: vk::DescriptorPool) {
        self.taken[pool.as_raw() as usize - 1] = 0;
        self.resets += 1;
    }

    fn destroy(&mut self, _pool: vk::DescriptorPool) {}
}

/// The fallback of a program over the push rule: every draw of it takes a set from the frame's pools (vkAllocateDescriptorSets), the
/// pools are made once and reset once per frame (vkResetDescriptorPool), never a set freed one by one. Frame 1 takes 70 sets
/// (two pools of `POOL_SETS`), frame 2 the same 70 from the same two pools; a program at the rule (total 12) takes none.
#[test]
fn a_program_over_the_rule_takes_a_set_per_draw_from_pools_made_once_and_reset_per_frame() {
    let mut dev = Counting { capacity: POOL_SETS, taken: Vec::new(), resets: 0 };
    let mut book = Book::default();
    let layout = vk::DescriptorSetLayout::from_raw(9);
    for total in [33u32, 36, 64, 256] {
        assert!(!push_choice(true, total));
    }
    assert!(push_choice(true, 12), "a push program takes no set");
    for _ in 0..2 {
        for _ in 0..70 {
            book.set_for(&mut dev, layout).expect("a set");
        }
        assert_eq!(dev.taken, vec![POOL_SETS, 70 - POOL_SETS], "frame");
        book.reset(&mut dev);
        assert_eq!(dev.taken, vec![0, 0]);
    }
    assert_eq!((dev.taken.len(), dev.resets), (2, 4), "two pools, made once; both reset at the end of each of the two frames");
    // A frame with no ordinary-set program resets nothing.
    book.reset(&mut dev);
    assert_eq!(dev.resets, 4);
}
