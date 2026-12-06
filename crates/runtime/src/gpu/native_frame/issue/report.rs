//! The replay's report of why refused commands fail (`holes-<i>.txt`): every reason each refused command fails for on its
//! own, and tables over them. Report only: it reads what the walk already decided and changes nothing.
//!
//! A reason carries `*` when it depends on a command that did not run (a skipped writer: `unrun_writer_read`,
//! `indirect_args_unrun_writer`, `index_unrun_writer`, a texture whose writer was refused or skipped): it goes away
//! when that command runs. `unknown:<input>` names an input a cascade left unknown: the checks that need it were not run
//! and nothing is guessed in their place.

use super::seam::{Hole, Reason, Reasons};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// What the survey does not cover (printed once in the file).
pub const SURVEY_LIMITS: &str = "# survey: every refused command also ran the checks that need no unknown data and change nothing (stage decode as far as the first refusal, plan and packet checks, store lookup, targets, state, program bindings, descriptor words, buffer placement, save coverage, unrun writers, texture and sampler decode). Not simulated, so only a first reason names them: making or taking over a surface (first touch, creation, views), the shared rendering instance, device recording. * = depends on a command that did not run; unknown:x = input a cascade left unknown, its checks not run";

/// One command's full reason set: its first reason, then the others.
fn full_set(first: &Hole, r: &Reasons) -> Vec<Reason> {
    let mut v = vec![Reason { name: first.name.clone(), cascade: r.first_cascade, roots: Vec::new() }];
    v.extend(r.also.iter().cloned());
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

/// The tables: commands by full reason set, and what still fails with every cascade root fixed.
pub fn tables(holes: &[Hole], also: &[(usize, Reasons)]) -> String {
    let mut sets: BTreeMap<String, u64> = BTreeMap::new();
    let mut still: BTreeMap<String, u64> = BTreeMap::new();
    let mut unproven: BTreeMap<String, u64> = BTreeMap::new();
    let mut none = 0u64;
    for (i, r) in also {
        let Some(h) = holes.get(*i) else { continue };
        let set = full_set(h, r);
        *sets.entry(set.iter().map(Reason::key).collect::<Vec<_>>().join(" + ")).or_default() += 1;
        let own: Vec<&Reason> = set.iter().filter(|x| !x.cascade && !x.is_unknown()).collect();
        if own.is_empty() {
            let unknown: Vec<&Reason> = set.iter().filter(|x| x.is_unknown()).collect();
            if unknown.is_empty() {
                none += 1;
            }
            for u in unknown {
                *unproven.entry(u.name.trim_start_matches("unknown:").to_string()).or_default() += 1;
            }
        }
        for o in own {
            *still.entry(o.name.clone()).or_default() += 1;
        }
    }
    let mut out = String::new();
    let _ = writeln!(out, "reason_sets {} commands, {} distinct", also.len(), sets.len());
    let mut sorted: Vec<(&String, &u64)> = sets.iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (k, n) in sorted {
        let _ = writeln!(out, "reason_set {n} {k}");
    }
    let _ = writeln!(out, "# with every cascade root fixed (every * reason gone), still failing, by kind (a command counts once per kind):");
    let mut st: Vec<(&String, &u64)> = still.iter().collect();
    st.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (k, n) in st {
        let _ = writeln!(out, "still_failing {k} {n}");
    }
    let _ = writeln!(out, "still_failing none_found {none}");
    let mut un: Vec<(&String, &u64)> = unproven.iter().collect();
    un.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (k, n) in un {
        let _ = writeln!(out, "still_unproven_input {k} {n}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cascade_blocked_command_that_also_misses_the_store_lists_both() {
        let mut a = Hole::new("unrun_writer_read", 0x10);
        a.at = None;
        let b = Hole::new("store_miss", 0x20);
        let holes = vec![a, b];
        let r0 = Reasons::of("unrun_writer_read", vec![Reason::own("store_miss"), Reason::cascade("unrun_writer_read")]);
        assert!(r0.first_cascade);
        assert_eq!(r0.text(), "store_miss");
        let r1 = Reasons::of("store_miss", vec![Reason::unknown("indirect_args_words"), Reason::own("store_miss")]);
        assert!(!r1.first_cascade);
        let t = tables(&holes, &[(0, r0), (1, r1)]);
        assert!(t.contains("reason_set 1 store_miss + unrun_writer_read*"), "{t}");
        assert!(t.contains("reason_set 1 store_miss + unknown:indirect_args_words"), "{t}");
        // With the cascade root fixed the first command still fails on the store; the second's own reason is the same.
        assert!(t.contains("still_failing store_miss 2"), "{t}");
        assert!(t.contains("still_failing none_found 0"), "{t}");
    }

    #[test]
    fn a_command_with_only_cascade_reasons_has_nothing_left() {
        let h = Hole::new("indirect_args_unrun_writer", 0);
        let r = Reasons::of("indirect_args_unrun_writer", vec![Reason::cascade("unrun_writer_read")]);
        let t = tables(&[h], &[(0, r)]);
        assert!(t.contains("still_failing none_found 1"), "{t}");
    }
}
