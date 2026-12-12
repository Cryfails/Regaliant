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
    ("pops_interlock", |s| s.pops_interlock = !s.pops_interlock),
    ("partial_tail", |s| s.partial_tail = !s.partial_tail),
    ("smask_dropped", |s| s.smask_dropped = !s.smask_dropped),
    ("mrtz_alpha_color0", |s| s.mrtz_alpha_color0 = !s.mrtz_alpha_color0),
    ("post_depth_coverage", |s| s.post_depth_coverage = !s.post_depth_coverage),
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

/// A spec with none of the three flags that took bit 36, 37 and 38 (`stencil_dropped`, `lane_pad`, `pops_interlock`) has the words and the hash
/// it had before them: the flag mask carries no bit above 35, and the hash adds nothing. With one set alone, the others are unaffected, in
/// every combination of the three. (`pops_interlock` was bit 36 on one branch before the three met: a spec with it set has another mask word
/// now, so its stored key is another; no other spec's words or hash change.)
#[test]
fn a_spec_with_none_of_the_late_flags_keeps_its_words_and_hash_and_each_is_its_own_bit() {
    let base = cs_spec([20, 1, 1]);
    assert!(!base.stencil_dropped && !base.lane_pad && !base.pops_interlock);
    assert_eq!(mask_of(&base.to_words()) >> 36, 0);
    let mut seen = std::collections::HashSet::new();
    for bits in 0..8u64 {
        let mut s = base.clone();
        (s.stencil_dropped, s.lane_pad, s.pops_interlock) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
        assert_eq!(mask_of(&s.to_words()) >> 36, bits, "stencil_dropped is bit 36, lane_pad bit 37, pops_interlock bit 38");
        assert_eq!(mask_of(&s.to_words()) & ((1 << 36) - 1), mask_of(&base.to_words()), "the 36 flags before them keep their places");
        assert!(seen.insert((s.to_words(), hash(&s))), "{bits}: words and hash of another combination");
        assert_eq!(Spec::from_words(&s.to_words()).as_ref(), Some(&s), "{bits}");
    }
    assert_eq!(seen.len(), 8);
    // The words are the ones of the spec without the three flags when none is set: no word of its own, only the mask.
    assert_eq!(base.to_words().split(' ').count(), cs_spec([20, 1, 1]).to_words().split(' ').count());
}

/// A spec with every trailing word set: the words after the resources, in the one order the words are written and read: the output
/// semantics `o`, the vertex input limit `a`, the float mode `m`, the VGPR allocation `g`, the declared tests `t`, the pixel input words `p` and the
/// vertex stage's output layout `v` (`Spec::vs_out`, `posexport`).
const TAIL_ORDER: [char; 7] = ['o', 'a', 'm', 'g', 't', 'p', 'v'];

/// Sets the trailing words named by the bits of `which` (bit k is `TAIL_ORDER[k]`), clears the others.
fn with_tail(base: &Spec, which: u32) -> Spec {
    let mut s = base.clone();
    s.out_semantics = if which & 1 != 0 { vec![(1, 4), (2, 9)] } else { Vec::new() };
    s.vertex_input_limit = (which & 2 != 0).then_some(32);
    s.float_mode = (which & 4 != 0).then(|| floatmode::FloatMode::from_word(0x7ff).unwrap());
    s.vgprs = (which & 8 != 0).then_some(crate::vgprs::Allocation { encoded: 20, allocated: 32, shared: 0 });
    s.tests_declare = if which & 16 != 0 { TestsDeclare::EarlyAndLateFragmentTests } else { TestsDeclare::Nothing };
    s.ps_words = if which & 32 != 0 { PsWords { pos_ulc: true, front_all_bits: true, cyl_wrap: vec![1, 0, 15], passthrough: vec![0, 2], sprite: vec![0x8000 | 2], pos_center: true, fp16: vec![0, 0x0b] } } else { PsWords::default() };
    s.vs_out = (which & 64 != 0).then_some(0x00a5_0f3c);
    s
}

/// The words after the resources word (the fixed words end at index 20 for a spec whose probe, dump and the rest are as `cs_spec` has them).
fn tail_of(words: &str) -> Vec<String> {
    words.split(' ').skip(21).map(String::from).collect()
}

/// Every flag and every trailing word set at once: the words read back as the same spec, the flag mask is every bit 0..N and nothing else,
/// the trailing words are written in `TAIL_ORDER` and no other, and each combination of the seven trailing words (all 128) has words and a hash
/// of its own and reads back as itself. Two trailing words in another order are not read (one parse order); a trailing word twice is not read.
#[test]
fn every_flag_and_every_trailing_word_set_at_once_round_trip_in_one_order() {
    let base = cs_spec([20, 1, 1]);
    let mut on = base.clone();
    for (n, (_, toggle)) in FLAGS.iter().enumerate() {
        if mask_of(&on.to_words()) >> n & 1 == 0 {
            toggle(&mut on);
        }
    }
    assert_eq!(mask_of(&on.to_words()), (1u64 << FLAGS.len()) - 1);
    assert_eq!(FLAGS.len(), 43, "bits 0..=42");
    let all = with_tail(&on, 127);
    let words = all.to_words();
    assert_eq!(Spec::from_words(&words).as_ref(), Some(&all), "{words}");
    assert_eq!(mask_of(&words), (1u64 << FLAGS.len()) - 1);
    let tail = tail_of(&words);
    assert_eq!(tail.iter().map(|w| w.chars().next().unwrap()).collect::<Vec<_>>(), TAIL_ORDER, "{words}");
    assert_eq!(tail, ["o1.4,2.9", "a32", "m7ff", "g20.32", "t2", "p7.10f.02.8002.000b", "va50f3c"], "{words}");
    // Every combination of the trailing words, from the spec with every flag clear and from the one with every flag set.
    for flags in [&base, &on] {
        let (mut words_seen, mut hashes_seen) = (std::collections::HashSet::new(), std::collections::HashSet::new());
        for which in 0..128u32 {
            let s = with_tail(flags, which);
            let w = s.to_words();
            let letters: Vec<char> = tail_of(&w).iter().map(|x| x.chars().next().unwrap()).collect();
            let want: Vec<char> = TAIL_ORDER.iter().enumerate().filter(|(k, _)| which >> k & 1 != 0).map(|(_, &c)| c).collect();
            assert_eq!(letters, want, "{which:#b}: {w}");
            assert_eq!(Spec::from_words(&w).as_ref(), Some(&s), "{which:#b}: {w}");
            assert!(words_seen.insert(w.clone()), "{which:#b}: words of another combination");
            assert!(hashes_seen.insert(hash(&s)), "{which:#b}: hash of another combination");
            // Any two trailing words swapped, or one written twice, are not a spec's words.
            let parts: Vec<&str> = w.split(' ').collect();
            for i in 21..parts.len() {
                let mut twice = parts.clone();
                twice.insert(i, parts[i]);
                assert!(Spec::from_words(&twice.join(" ")).is_none(), "{which:#b}: {} twice", parts[i]);
                if i + 1 < parts.len() {
                    let mut swapped = parts.clone();
                    swapped.swap(i, i + 1);
                    assert!(Spec::from_words(&swapped.join(" ")).is_none(), "{which:#b}: {} and {} swapped", parts[i], parts[i + 1]);
                }
            }
        }
        assert_eq!(words_seen.len(), 128);
    }
    // A spec with no trailing word has the words it always had (must change nothing): nothing after the resources word.
    assert!(tail_of(&base.to_words()).is_empty());
    // The allocation word is read only as encoded.allocated with the allocation at least the encoded count.
    let g = |a: &str| Spec::from_words(&(base.to_words() + a));
    assert!(g(" g20.32").is_some());
    assert!(g(" g20.20").is_some());
    assert!(g(" g32.20").is_none());
}

/// The version token: words start with `WORDS_TOKEN` (`s2`), the words of the earlier grammar (`s1`: flags to bit 35, `g<small>.<large>`) are
/// not read by this one in any form, and nothing else changes (must change nothing: the words after the token are those of the spec).
#[test]
fn the_words_token_names_the_grammar_and_an_old_word_is_never_read_with_the_new_meaning() {
    assert_eq!(WORDS_TOKEN, "s2");
    let base = cs_spec([20, 1, 1]);
    let words = base.to_words();
    assert_eq!(words.split(' ').next(), Some(WORDS_TOKEN));
    for with_g in [false, true] {
        let mut s = base.clone();
        s.vgprs = with_g.then_some(crate::vgprs::Allocation { encoded: 16, allocated: 16, shared: 0 });
        let w = s.to_words();
        assert_eq!(Spec::from_words(&w).as_ref(), Some(&s), "{w}");
        // The same words under the old token: refused (an `s1` word of a build before this grammar, `g16.32` there being the two readings).
        let old = w.replacen(WORDS_TOKEN, "s1", 1);
        assert!(Spec::from_words(&old).is_none(), "{old}");
    }
    // The old build's word with its `g<small>.<large>` is a word of the old token: refused, where the new token would have read it as an
    // allocation of 32 for a program whose field encodes 16 and allocates 16.
    assert!(Spec::from_words(&(words.replacen(WORDS_TOKEN, "s1", 1) + " g16.32")).is_none());
    assert!(Spec::from_words(&(words.clone() + " g16.32")).is_some(), "the same text under the new token is an allocation (encoded 16, allocated 32)");
    // Other tokens: none is read.
    for token in ["s0", "s3", "S2", "2", ""] {
        assert!(Spec::from_words(&words.replacen(WORDS_TOKEN, token, 1)).is_none(), "{token:?}");
    }
    // Only the token differs between the words of a spec and their form under another token: everything after it is the spec's own.
    assert_eq!(words.split_once(' ').unwrap().1, words.replacen(WORDS_TOKEN, "s1", 1).split_once(' ').unwrap().1);
}

/// The other-token name (`words_other_token`): the words of an earlier grammar are told from the current ones and from text that is no spec
/// words, so a store reader counts the first under `OLD_TOKEN_NAME` and the rest as unreadable. Must change nothing: the current words
/// read as before and have no other token.
#[test]
fn an_other_token_is_named_and_the_current_words_have_none() {
    assert_eq!(OLD_TOKEN_NAME, "spec_words_old_token");
    let words = cs_spec([20, 1, 1]).to_words();
    assert_eq!(words_other_token(&words), None);
    assert!(Spec::from_words(&words).is_some());
    for token in ["s1", "s0", "s3", "s10", "s999"] {
        let other = words.replacen(WORDS_TOKEN, token, 1);
        assert_eq!(words_other_token(&other), Some(token), "{other}");
        assert!(Spec::from_words(&other).is_none(), "{other}");
    }
    // Not the form of a token: no name (the reader counts the line as unreadable).
    for text in ["", " ", "S2", "s", "2", "sx", "s1x", "c 2 0 0", "v 2 0 0", "-s1"] {
        assert_eq!(words_other_token(text), None, "{text:?}");
    }
    // Leading blanks do not hide a token (the readers split on blanks as `Spec::from_words` does).
    assert_eq!(words_other_token("  s1 c 2"), Some("s1"));
}
