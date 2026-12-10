//! Tests of the push layout as a device offer: made-up reports with and without VK_KHR_push_descriptor give the set layout for every
//! total and another store-key mode, or the same answers as before (the change-nothing case); the C2W prepare's capacity is the same rule.
//! No test sets the process's modes (a OnceLock): every case takes a made-up report through `offer_modes::modes`.

use super::*;
use crate::gpu::offer::{Offer, Report};
use crate::gpu::offer_modes::{modes, Modes};
use crate::gpu::spirv_code::FloatFacts;
use ash::vk;

/// The report with the extension and `max` push descriptors, or without the extension (`None`).
fn report(max: Option<u32>) -> Report {
    let mut r = Report::everything();
    match max {
        Some(m) => r.limits.max_push_descriptors = m,
        None => {
            r.extensions.remove(PUSH_EXTENSION);
            // (A device without the extension reports no limit for it: `offer::Report::query` gives 0.)
            r.limits.max_push_descriptors = 0;
        }
    }
    r
}

fn modes_of(r: Report) -> Modes {
    modes(&Offer::from_report(r), &FloatFacts::NONE)
}

/// The key as it was before the push mode existed: the FNV-1a over the five words of every other mode, in the order they were hashed.
fn old_digest_bits(m: &Modes) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in [u32::from(m.max_reconv), m.nan_preserve, m.subgroup32.as_raw(), u32::from(m.compute_full32), m.float_controls] {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Every value of the offer: the extension absent, present with 0, 8, 31 (below the table's minimum: a report the specification does
/// not allow), 32 (the minimum) and 256. Only a report with the extension and at least 32 offers the push layout.
#[test]
fn only_the_extension_with_at_least_32_descriptors_offers_the_push_layout() {
    for (max, offered) in [(None, false), (Some(0), false), (Some(8), false), (Some(31), false), (Some(32), true), (Some(33), true), (Some(256), true)] {
        let r = report(max);
        assert_eq!(push_offered(&r), offered, "{max:?}");
        assert_eq!(modes_of(r).push_descriptors, offered, "{max:?}");
    }
    // The offer of nothing at all (a made-up Vulkan 1.0 report) is the set layout too.
    assert!(!push_offered(&Report::nothing()));
    // The extension named in the report is what counts: a limit with no extension offers nothing.
    let mut r = Report::everything();
    r.extensions.remove(PUSH_EXTENSION);
    assert!(!push_offered(&r));
}

/// A made-up report without the extension gives the ordinary set layout for every total (even 0 and a total far over 32); with it, the answers of today (push up to 32, a set above): must change nothing.
#[test]
fn a_report_without_the_extension_gives_the_set_layout_for_every_total_and_with_it_the_answers_of_today() {
    let without = modes_of(report(None));
    let with = modes_of(report(Some(256)));
    for total in (0..=300u32).chain([1000, u32::MAX]) {
        assert!(!push_choice(push_switch_of(Some(&without)), total), "set layout at {total} without the extension");
        assert_eq!(push_choice(push_switch_of(Some(&with)), total), total <= 32, "{total} with it");
        // The rule is the old one: the switch on gives the rule's answer.
        assert_eq!(push_choice(push_switch_of(Some(&with)), total), push_choice(true, total), "{total}");
    }
}

/// The mode is part of every store's key: a report without the extension has another digest (so another store folder and pipeline-cache
/// fingerprint), and every other mode is the same. With the extension, the digest is the one the store had before the mode existed
/// (must change nothing: a store built before is still loaded).
#[test]
fn the_push_mode_is_a_part_of_the_store_key() {
    let without = modes_of(report(None));
    let with = modes_of(report(Some(32)));
    assert_ne!(without.digest_bits(), with.digest_bits());
    assert_ne!(without.digest(), with.digest());
    assert_eq!((without.max_reconv, without.nan_preserve, without.float_controls), (with.max_reconv, with.nan_preserve, with.float_controls));
    assert_eq!(with.digest_bits(), old_digest_bits(&with), "a push-mode store keeps its key");
    assert_ne!(without.digest_bits(), old_digest_bits(&without), "the set-layout store has a key of its own");
    // Every report that offers it (any limit of 32 or more) keys alike: the store does not follow a limit above 32.
    assert_eq!(modes_of(report(Some(32))).digest_bits(), modes_of(report(Some(256))).digest_bits());
    // The census rows name the mode in both forms.
    assert!(with.rows().iter().any(|r| r.starts_with("mode push_descriptors offered")));
    assert!(without.rows().iter().any(|r| r.starts_with("mode push_descriptors not offered")));
    // No device: the engine's push layout and the key as before the mode.
    assert!(push_switch_of(None) && Modes::NONE.push_descriptors);
    assert_eq!(Modes::NONE.digest_bits(), old_digest_bits(&Modes::NONE));
}

/// The C2W prepare takes its capacity from the same rule: the largest total `push_choice` answers yes for (32 with the offer, 0
/// without), never a device limit (a report of 256 gives 32).
#[test]
fn the_c2w_prepare_capacity_is_the_largest_total_the_shared_rule_pushes() {
    for (max, expect) in [(None, 0u32), (Some(32), 32), (Some(256), 32)] {
        let m = modes_of(report(max));
        let switch = push_switch_of(Some(&m));
        let largest = (0..=300u32).filter(|&t| push_choice(switch, t) && t > 0).max().unwrap_or(0);
        assert_eq!(push_capacity_with(switch), largest, "{max:?}");
        assert_eq!(push_capacity_with(switch), expect, "{max:?}");
    }
    // Both ends of the switch: on is the guaranteed 32, off is 0.
    assert_eq!((push_capacity_with(true), push_capacity_with(false)), (PUSH_DESCRIPTORS_GUARANTEED, 0));
    // No device exists in a unit test: the capacity is the engine's own, 32.
    assert_eq!(push_capacity(), 32);
}
