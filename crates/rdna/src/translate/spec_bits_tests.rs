//! The boolean flags of `Spec`: each has a bit of its own in the words' flag mask (`Spec::to_words`, read back by `Spec::from_words`), a
//! stored program is looked up by those words and by the hash, and two flags sharing a bit would store one program under the other's key
//! with no error. One table names every flag (`FLAGS`); the tests below fail when a flag is added to the words without a row here.

use super::tests::cs_spec;
use super::*;
use std::hash::{Hash, Hasher};

/// Every boolean flag of `Spec` that the words carry, in the order of the flag mask's bits (bit n is row n): the flag's name and a toggle.
const FLAGS: &[(&str, fn(&mut Spec))] = &[
    ("wave64", |s| s.wave64 = !s.wave64),
    ("barycentric", |s| s.barycentric = !s.barycentric),
    ("bary_gs", |s| s.bary_gs = !s.bary_gs),
    ("force_dispatcher", |s| s.force_dispatcher = !s.force_dispatcher),
    ("dispatcher_for_loops", |s| s.dispatcher_for_loops = !s.dispatcher_for_loops),
    ("dom_nest", |s| s.dom_nest = !s.dom_nest),
    ("reg_vars", |s| s.reg_vars = !s.reg_vars),
    ("lane_guards", |s| s.lane_guards = !s.lane_guards),
    ("mip_views", |s| s.mip_views = !s.mip_views),
    ("lod_stats", |s| s.lod_stats = !s.lod_stats),
    ("lod_lean", |s| s.lod_lean = !s.lod_lean),
    ("early_tests", |s| s.early_tests = !s.early_tests),
    ("early_ok", |s| s.early_ok = !s.early_ok),
    ("per_lane", |s| s.per_lane = !s.per_lane),
    ("lane_votes", |s| s.lane_votes = !s.lane_votes),
    ("lockstep_off", |s| s.lockstep_off = !s.lockstep_off),
    ("sg_waves", |s| s.sg_waves = !s.sg_waves),
    ("sg_appends", |s| s.sg_appends = !s.sg_appends),
    ("known_active", |s| s.known_active = !s.known_active),
    ("hw_bounds", |s| s.hw_bounds = !s.hw_bounds),
    ("addresses", |s| s.addresses = !s.addresses),
    ("batched", |s| s.batched = !s.batched),
    ("write_marks", |s| s.write_marks = !s.write_marks),
    ("marks_untouched", |s| s.marks_untouched = !s.marks_untouched),
    ("touch_test", |s| s.touch_test = !s.touch_test),
    ("mark_twice", |s| s.mark_twice = !s.mark_twice),
    ("touch_twice", |s| s.touch_twice = !s.touch_twice),
    ("part_twice", |s| s.part_twice = !s.part_twice),
    ("dep_loads", |s| s.dep_loads = !s.dep_loads),
    ("marks_part", |s| s.marks_part = !s.marks_part),
    ("marks_held", |s| s.marks_held = !s.marks_held),
    ("pt_linear", |s| s.pt_linear = !s.pt_linear),
    ("pkrtz_rtz", |s| s.pkrtz_rtz = !s.pkrtz_rtz),
    ("bindless", |s| s.bindless = !s.bindless),
    ("clip_planes", |s| s.clip_planes = !s.clip_planes),
    ("lane_identity", |s| s.lane_identity = !s.lane_identity),
    ("stencil_dropped", |s| s.stencil_dropped = !s.stencil_dropped),
    ("lane_pad", |s| s.lane_pad = !s.lane_pad),
];

fn hash(s: &Spec) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// The flag mask word of a spec's words (the seventh word).
fn mask_of(words: &str) -> u64 {
    u64::from_str_radix(words.split(' ').nth(6).unwrap(), 16).unwrap()
}

/// Each flag, toggled alone, changes the words, the hash and the spec, and changes exactly one bit of the mask; no two flags change the same
/// bit, no two give the same words or the same hash; the bits are bit 0 up to bit N-1 with none unused and none shared, and the words read
/// back as the spec that wrote them. From a spec with every flag off, and from one with every flag on (a flag clear in one base and set in the
/// other is covered by both).
#[test]
fn every_spec_flag_has_a_bit_of_its_own_and_changes_the_words_and_the_hash_alone() {
    // (`pt_linear` is in the hash only beside GPU loads, a rule older than the flags here: the base has one.)
    let mut off = cs_spec([20, 1, 1]);
    off.gpu_loads = 1;
    let mut on = off.clone();
    // `cs_spec` has a few flags set: row n clears bit n in `off` and sets it in `on`.
    for (n, (_, toggle)) in FLAGS.iter().enumerate() {
        if mask_of(&off.to_words()) >> n & 1 == 1 {
            toggle(&mut off);
        }
        if mask_of(&on.to_words()) >> n & 1 == 0 {
            toggle(&mut on);
        }
    }
    assert_eq!(mask_of(&off.to_words()), 0, "every flag clear");
    assert_eq!(mask_of(&on.to_words()), (1u64 << FLAGS.len()) - 1, "every flag set");
    for base in [&off, &on] {
        let (mut bits, mut words_seen, mut hashes_seen) = (0u64, std::collections::HashSet::new(), std::collections::HashSet::new());
        for (n, (name, toggle)) in FLAGS.iter().enumerate() {
            let mut s = base.clone();
            toggle(&mut s);
            assert_ne!(&s, base, "{name}");
            let (wb, ws) = (base.to_words(), s.to_words());
            assert_ne!(wb, ws, "{name}: words");
            assert_ne!(hash(&s), hash(base), "{name}: hash");
            let diff = mask_of(&wb) ^ mask_of(&ws);
            assert_eq!(diff, 1u64 << n, "{name}: toggles bit {n} and no other");
            assert_eq!(bits & diff, 0, "{name}: bit {n} is not shared with an earlier flag");
            bits |= diff;
            // Every other word is as it was: the flag is in the mask alone.
            let (a, b): (Vec<&str>, Vec<&str>) = (wb.split(' ').collect(), ws.split(' ').collect());
            assert_eq!((0..a.len()).filter(|&i| a[i] != b[i]).collect::<Vec<_>>(), vec![6], "{name}");
            assert!(words_seen.insert(ws.clone()), "{name}: words of another flag");
            assert!(hashes_seen.insert(hash(&s)), "{name}: hash of another flag");
            // Stored programs reload the same way: the words read back as this spec, not as another flag's.
            assert_eq!(Spec::from_words(&ws).as_ref(), Some(&s), "{name}");
        }
        assert_eq!(bits, (1u64 << FLAGS.len()) - 1, "bits 0..N, none unused");
    }
}

/// The words carry no flag that the table lacks: every bit the words read back is a row of `FLAGS`. (A flag added to `to_words` and
/// `from_words` without a row fails here; one taking a bit a row has fails above.)
#[test]
fn the_flag_table_names_every_bit_the_words_carry() {
    let w = cs_spec([20, 1, 1]).to_words();
    let mut parts: Vec<String> = w.split(' ').map(String::from).collect();
    parts[6] = format!("{:x}", u64::MAX);
    let all = Spec::from_words(&parts.join(" ")).expect("every bit set reads back");
    assert_eq!(mask_of(&all.to_words()).count_ones() as usize, FLAGS.len());
    assert_eq!(mask_of(&all.to_words()), (1u64 << FLAGS.len()) - 1);
}

/// A spec with neither of the two flags that took bit 36 and 37 (`stencil_dropped`, `lane_pad`) has the words and the hash it had before
/// them: the flag mask carries no bit above 35, and the hash adds nothing. With one set alone, the other is unaffected.
#[test]
fn a_spec_with_neither_late_flag_keeps_its_words_and_hash_and_each_alone_is_its_own_bit() {
    let base = cs_spec([20, 1, 1]);
    assert!(!base.stencil_dropped && !base.lane_pad);
    assert_eq!(mask_of(&base.to_words()) >> 36, 0);
    let (mut sd, mut lp, mut both) = (base.clone(), base.clone(), base.clone());
    sd.stencil_dropped = true;
    lp.lane_pad = true;
    both.stencil_dropped = true;
    both.lane_pad = true;
    assert_eq!(mask_of(&sd.to_words()) >> 36, 0b01);
    assert_eq!(mask_of(&lp.to_words()) >> 36, 0b10);
    assert_eq!(mask_of(&both.to_words()) >> 36, 0b11);
    assert_ne!(hash(&sd), hash(&lp));
    assert_ne!(hash(&both), hash(&sd));
    assert_ne!(hash(&both), hash(&lp));
    assert_eq!(Spec::from_words(&both.to_words()).as_ref(), Some(&both));
    assert_eq!(Spec::from_words(&sd.to_words()).map(|s| (s.stencil_dropped, s.lane_pad)), Some((true, false)));
    assert_eq!(Spec::from_words(&lp.to_words()).map(|s| (s.stencil_dropped, s.lane_pad)), Some((false, true)));
}
