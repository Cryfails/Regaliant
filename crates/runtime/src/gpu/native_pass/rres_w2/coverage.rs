//! A resolved member needs a direct witness for each required occurrence.
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const KINDS: [&str; 5] = ["depth", "index", "vsharp", "tsharp", "ssharp"];
const SLOTS: usize = 512;
type Slots = [[u64; SLOTS / 64]; KINDS.len()];

#[derive(Default)]
pub(super) struct Coverage {
    required: [AtomicU64; KINDS.len()],
    resolved: [AtomicU64; KINDS.len()],
    index_known: AtomicU64,
    compared: [AtomicU64; KINDS.len()],
    different: [AtomicU64; KINDS.len()],
    complete: AtomicU64,
    incomplete: AtomicU64,
}

// Live W2 currently refuses before a sealed resource plan reaches this point.
#[cfg_attr(not(test), allow(dead_code))]
struct Member {
    required: Slots,
    compared: Slots,
    known_requirements: bool,
    different: [bool; KINDS.len()],
}

#[cfg_attr(not(test), allow(dead_code))]
impl Member {
    fn new(required: &[(usize, usize)], known: bool) -> Self {
        let mut evidence = Self {
            required: [[0; SLOTS / 64]; KINDS.len()],
            compared: [[0; SLOTS / 64]; KINDS.len()],
            known_requirements: known,
            different: [false; KINDS.len()],
        };
        for &(kind, slot) in required {
            match evidence
                .required
                .get_mut(kind)
                .and_then(|bits| bits.get_mut(slot / 64))
            {
                Some(bits) => *bits |= 1 << (slot % 64),
                None => evidence.known_requirements = false,
            }
        }
        evidence
    }

    fn witness(&mut self, kind: usize, slot: usize, matches: bool, direct: bool) {
        if !direct {
            return;
        }
        if let Some(bits) = self
            .compared
            .get_mut(kind)
            .and_then(|bits| bits.get_mut(slot / 64))
        {
            *bits |= 1 << (slot % 64);
            self.different[kind] |= !matches;
        }
    }

    fn finish(self, coverage: &Coverage, drew: bool, reused_unproved: bool) {
        let mut full = self.known_requirements && drew && !reused_unproved;
        for i in 0..KINDS.len() {
            if self.different[i] {
                coverage.different[i].fetch_add(1, Relaxed);
            }
            if !self.required[i].iter().any(|&bits| bits != 0) {
                continue;
            }
            coverage.required[i].fetch_add(1, Relaxed);
            coverage.resolved[i].fetch_add(1, Relaxed);
            let complete = self.required[i]
                .iter()
                .zip(&self.compared[i])
                .all(|(&required, &compared)| required & !compared == 0);
            if complete && drew && !reused_unproved {
                coverage.compared[i].fetch_add(1, Relaxed);
            } else {
                full = false;
            }
        }
        if full {
            coverage.complete.fetch_add(1, Relaxed);
        } else {
            coverage.incomplete.fetch_add(1, Relaxed);
        }
    }
}

impl Coverage {
    pub(super) fn observe_index(&self, required: Option<bool>) {
        if let Some(required) = required {
            self.index_known.fetch_add(1, Relaxed);
            if required {
                self.required[1].fetch_add(1, Relaxed);
            }
        }
    }

    pub(super) fn render(
        &self,
        out: &mut String,
        view: &str,
        resolved: u64,
        matched: u64,
        reconciled: bool,
        repeat_draws: u64,
        repeat_changed: bool,
    ) {
        let share = |n: u64, total: u64| {
            if reconciled && total != 0 {
                format!("{:.6}", n as f64 / total as f64)
            } else {
                "unavailable".into()
            }
        };
        for (i, kind) in KINDS.into_iter().enumerate() {
            let required = self.required[i].load(Relaxed);
            let resolved = self.resolved[i].load(Relaxed);
            let known = if i == 1 {
                self.index_known.load(Relaxed)
            } else {
                0
            };
            let required_unknown = matched.saturating_sub(known);
            let direct = self.compared[i].load(Relaxed);
            let different = self.different[i].load(Relaxed);
            let all_share = share(direct, matched);
            let share = if required_unknown == 0 {
                share(direct, required)
            } else {
                "unavailable".into()
            };
            let _ = writeln!(
                out,
                "NPASS RRES_DIRECT label=W2 view={view} kind={kind} matched_members={matched} required_members={required} required_unknown={required_unknown} resolved_members={resolved} compared_direct={direct} share={share} share_of_matched={all_share}"
            );
            let _ = writeln!(
                out,
                "NPASS RRES_CHECK label=W2 view={view} kind={kind} units=0 units_compared_direct=0 compared={direct} compared_direct={direct} compared_inherited=0 different={different} old_snapshot_mirror=0"
            );
        }
        let repeat = u8::from(crate::gpu::tune::draw_repeat());
        let full = self.complete.load(Relaxed);
        let incomplete = self.incomplete.load(Relaxed);
        let share =
            if resolved == full + incomplete && !repeat_changed && repeat == 0 && repeat_draws == 0
            {
                share(full, resolved)
            } else {
                "unavailable".into()
            };
        let _ = writeln!(
            out,
            "NPASS RRES_DIRECT_ALL label=W2 view={view} draw_repeat={repeat} repeat_draws={repeat_draws} resolved={resolved} fully_direct={full} incomplete={incomplete} share={share}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rres_w2_disjoint_missing_bindings_reduce_all_member_coverage() {
        let coverage = Coverage::default();
        let mut first = Member::new(&[(2, 10), (3, 24)], true);
        first.witness(2, 10, false, true);
        first.witness(3, 24, true, false); // An inherited match is still uncovered.
        first.finish(&coverage, true, false);
        let mut second = Member::new(&[(2, 10), (3, 24)], true);
        second.witness(3, 24, true, true);
        second.finish(&coverage, true, false);
        assert_eq!(coverage.compared[2].load(Relaxed), 1);
        assert_eq!(coverage.compared[3].load(Relaxed), 1);
        assert_eq!(coverage.different[2].load(Relaxed), 1);
        assert_eq!(coverage.complete.load(Relaxed), 0);
        assert_eq!(coverage.incomplete.load(Relaxed), 2);
    }

    #[test]
    fn rres_w2_unknown_skipped_or_incomplete_reuse_is_uncovered() {
        let coverage = Coverage::default();
        for (known, drew, reused) in [
            (false, true, false),
            (true, false, false),
            (true, true, true),
            (true, true, false),
        ] {
            let mut member = Member::new(&[(1, 0)], known);
            member.witness(1, 0, true, true);
            member.finish(&coverage, drew, reused);
        }
        assert_eq!(coverage.complete.load(Relaxed), 1);
        assert_eq!(coverage.incomplete.load(Relaxed), 3);
    }
}
