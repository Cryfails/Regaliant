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
    assert_eq!(Modes { push_descriptors: true, ..without }, with);
    // Use the original five-word modes for the legacy-key check. The independent LOD and
    // fragment-order offers above also have digest words when enabled.
    let legacy = Modes { lod: [false; 3], early_and_late: false, pixel_interlock: false, ..with };
    assert_eq!(legacy.digest_bits(), old_digest_bits(&legacy), "a push-mode store keeps its key");
    assert_ne!(Modes { push_descriptors: false, ..legacy }.digest_bits(), old_digest_bits(&legacy), "the set-layout store has a key of its own");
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

/// Device creation lists the push extension exactly where the report offers the push layout: every value of the offer (the extension
/// absent, present with 0, 8, 31, 32, 33, 256) and a made-up Vulkan 1.0 report. The name listed is the extension's own. Must change
/// nothing: a device that offers it (32 or more) is created with it, as before.
#[test]
fn device_creation_lists_the_push_extension_only_where_it_is_offered() {
    for (max, offered) in [(None, false), (Some(0), false), (Some(8), false), (Some(31), false), (Some(32), true), (Some(33), true), (Some(256), true)] {
        let r = report(max);
        let listed = device_extension(&r);
        assert_eq!(listed.is_some(), offered, "{max:?}");
        assert_eq!(listed.is_some(), push_offered(&r), "{max:?}");
        if let Some(name) = listed {
            assert_eq!(name.to_str().unwrap(), PUSH_EXTENSION, "{max:?}");
        }
    }
    assert!(device_extension(&Report::nothing()).is_none());
    assert!(device_extension(&Report::everything()).is_some(), "a device that offers it keeps it");
}

/// A device that does not offer push descriptors is a device the start takes: it lacks nothing for it, and the pick returns it (alone,
/// and beside one that offers it: the rule of the pick is unchanged, the last discrete one among equals).
#[test]
fn a_device_without_push_descriptors_is_picked_and_not_stopped() {
    use crate::gpu::offer::pick;
    for max in [None, Some(0), Some(31)] {
        let o = Offer::from_report(report(max));
        assert!(o.lacks().is_empty(), "{max:?}: {:?}", o.lacks());
        assert_eq!(pick(std::slice::from_ref(&o), None).unwrap().index, 0, "{max:?}");
    }
    // Both kinds side by side: the same rule as before for two devices that lack nothing (both discrete: the last).
    let both = [Offer::from_report(report(Some(256))), Offer::from_report(report(None))];
    assert_eq!(pick(&both, None).unwrap().index, 1);
    let both = [Offer::from_report(report(None)), Offer::from_report(report(Some(256)))];
    assert_eq!(pick(&both, None).unwrap().index, 1);
    // Another stop is named whatever the push offer is (a device lacking the timeline semaphore stays stopped, with and without push).
    for max in [None, Some(32)] {
        let mut r = report(max);
        r.features.timeline_semaphore = false;
        assert_eq!(Offer::from_report(r).lacks(), vec!["timelineSemaphore"], "{max:?}");
    }
}

/// The layout a program is stored with, at every (switch, bindless, total): a bindless program always has the one fixed layout (it has
/// no set of its own, so the record is the same on every device); any other follows the shared rule. Must change nothing: with the
/// switch on every answer is the rule's, as before.
#[test]
fn a_bindless_program_is_stored_alike_on_every_device_and_the_rest_follow_the_rule() {
    for total in (0..=300u32).chain([1000, u32::MAX]) {
        for switch in [true, false] {
            assert!(push_program(switch, true, total), "bindless {switch} {total}");
            assert_eq!(push_program(switch, false, total), push_choice(switch, total), "{switch} {total}");
        }
        assert_eq!(push_program(true, false, total), total <= 32, "{total}");
        assert!(!push_program(false, false, total), "{total}");
    }
}

/// A bindless program's table needs descriptor indexing, not push descriptors: the gate of the table (`bindless::table_gate_of`) answers
/// from the indexing facts alone (the report's non-uniform indexing feature and the update-after-bind facts), the same on a report that
/// offers push descriptors and on one that does not; where the indexing is missing it refuses by name (`nonuniform_indexing_missing`;
/// at device creation the table's own `bindless_unavailable` names a missing binding flag).
#[test]
fn the_bindless_table_gate_is_the_same_with_and_without_push_descriptors() {
    use crate::gpu::native_frame::bindless::{table_gate_of, TableFacts, NONUNIFORM_MISSING};
    for max in [None, Some(32), Some(256)] {
        for (nonuniform, uab) in [(true, true), (true, false), (false, true), (false, false)] {
            let mut r = report(max);
            r.features.shader_sampled_image_array_non_uniform_indexing = nonuniform;
            let f = TableFacts { nonuniform_sampled: r.features.shader_sampled_image_array_non_uniform_indexing, update_after_bind_sampled: uab, max_sampled: 500_000, max_samplers: 500_000 };
            let want = if nonuniform && uab { Ok(()) } else { Err(NONUNIFORM_MISSING) };
            assert_eq!(table_gate_of(&f, 64, 8), want, "{max:?} {nonuniform} {uab}");
            // The push mode of this report is its own answer, whatever the table's.
            assert_eq!(modes_of(r).push_descriptors, max.is_some_and(|m| m >= 32), "{max:?}");
        }
    }
}
