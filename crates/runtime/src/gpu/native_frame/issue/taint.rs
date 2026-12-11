//! The replay's taint book (`--run-all`): which commands ran on data nothing proved, why, and which pixels of which
//! surfaces depend on them. Test side only: the live engine has no book and never reaches this.
//!
//! Without `--run-all` a command whose input data is not proven (it reads what a refused or skipped command should have
//! written, memory the save does not hold, memory the CPU rewrote between reads) is refused. With it the command runs on
//! whatever the arena holds and is marked TAINTED, with each reason and the commands those reasons come from (their
//! roots). Everything a tainted or refused command writes, or should have written, is tainted for every later reader:
//! buffer ranges through the unrun book's ranges (`Unrun::note`), surfaces here, by guest base and screen rectangle.
//! A surface's taint is never cleared by a later draw: whether that draw covered every pixel of the rectangle is not
//! known, and nothing is guessed. The taint of a surface is therefore a superset of the pixels that depend on it.

use std::collections::{BTreeMap, BTreeSet};

/// A screen rectangle of a surface: x0, y0, x1, y1 (end exclusive), in pixels of the surface's first level.
pub type Rect = (u32, u32, u32, u32);

/// The whole surface.
pub const ALL: Rect = (0, 0, u32::MAX, u32::MAX);

/// The stand-ins of the lax compute store (`direct/store/lax.rs`): `stand_in:lax_<form>`.
pub const STAND_IN_LAX: &str = "stand_in:lax_";

/// The most roots one reason lists (the others are counted, not listed).
pub const MAX_ROOTS: usize = 8;

/// The prefix of a stand-in's name in the taint record (`--run-all`): a test-only substitute for what the strict path
/// refuses, named beside the hole it covers. Reachable only when the replay was given `--run-all`.
pub const STAND_IN: &str = "stand_in:";

/// A stand-in a command used: its name, the hole it covers (the strict path's refusal name) and the address it is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandIn {
    pub name: &'static str,
    pub hole: &'static str,
    pub addr: u64,
}

/// The stand-in a word read in `Guest::word` under `--run-all` names (the hole it covered: the kind noted in the lane's
/// scratch), if it is one: a word in a range device work wrote read as the CPU view holds it, or a word in an arena gap
/// read as zero.
pub fn stand_in_of_lax(kind: &str) -> Option<StandIn> {
    match kind {
        "arena_gap" => Some(StandIn { name: "arena_gap_zero_word", hole: "arena_gap", addr: 0 }),
        _ => None,
    }
}

/// Each stand-in the tainted commands used, with how many commands used it.
pub fn stand_in_counts(t: &Taint) -> BTreeMap<String, u64> {
    let mut out: BTreeMap<String, u64> = BTreeMap::new();
    for reasons in t.cmds.values() {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for r in reasons {
            if r.kind.starts_with(STAND_IN) && seen.insert(r.kind.as_str()) {
                *out.entry(r.kind[STAND_IN.len()..].to_string()).or_default() += 1;
            }
        }
    }
    out
}

/// One reason a command ran tainted: a refusal-like name, an address it is about, and the commands (`At::seq`) whose
/// missing or unproven writes it comes from. `Unrun::NO_CMD` stands for a CP operation the walk did not record. No roots:
/// the save itself does not hold the data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaintReason {
    pub kind: String,
    pub addr: u64,
    pub roots: Vec<u64>,
    /// Roots beyond `MAX_ROOTS`.
    pub more: u64,
}

impl TaintReason {
    /// `kind@addr roots #a,#b (+n)`.
    pub fn text(&self) -> String {
        let mut s = format!("{}@{:#x}", self.kind, self.addr);
        if self.roots.is_empty() {
            s.push_str(" root save");
        } else {
            let list: Vec<String> = self.roots.iter().map(|r| super::super::compute::cmd_name(*r)).collect();
            s.push_str(&format!(" root {}", list.join(",")));
            if self.more > 0 {
                s.push_str(&format!(" +{}", self.more));
            }
        }
        s
    }
}

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Taint {
    /// The reasons found for the command being decided now (one per kind).
    pub cur: Vec<TaintReason>,
    /// Commands that ran tainted, by `At::seq`.
    pub cmds: BTreeMap<u64, Vec<TaintReason>>,
    /// The commands at the origin of each tainted command's reasons: refused or skipped writers and unknown writers (a
    /// tainted writer is replaced by its own origin).
    pub origin: BTreeMap<u64, BTreeSet<u64>>,
    /// Surfaces (guest base) a refused, skipped or tainted command wrote or should have written: rectangle and command.
    pub images: BTreeMap<u64, Vec<(Rect, u64)>>,
}

impl Taint {
    /// A reason for the command being decided. One entry per kind: its roots merge.
    pub fn note(&mut self, kind: &str, addr: u64, roots: &[u64]) {
        let at = match self.cur.iter().position(|r| r.kind == kind) {
            Some(i) => i,
            None => {
                self.cur.push(TaintReason { kind: kind.to_string(), addr, roots: Vec::new(), more: 0 });
                self.cur.len() - 1
            }
        };
        let r = &mut self.cur[at];
        for &root in roots {
            if r.roots.contains(&root) {
                continue;
            }
            if r.roots.len() < MAX_ROOTS {
                r.roots.push(root);
                r.roots.sort_unstable();
            } else {
                r.more += 1;
            }
        }
    }

    pub fn begin(&mut self) {
        self.cur.clear();
    }

    pub fn is_tainted_now(&self) -> bool {
        !self.cur.is_empty()
    }

    /// The command ran: its reasons are kept when there are any. Returns whether it is tainted.
    pub fn finish(&mut self, cmd: u64) -> bool {
        if self.cur.is_empty() {
            return false;
        }
        let reasons = std::mem::take(&mut self.cur);
        let mut origin = BTreeSet::new();
        for r in &reasons {
            for root in &r.roots {
                match self.origin.get(root) {
                    Some(o) => origin.extend(o.iter().copied()),
                    None => {
                        origin.insert(*root);
                    }
                }
            }
        }
        self.origin.insert(cmd, origin);
        self.cmds.insert(cmd, reasons);
        true
    }

    /// The command was refused: what was found is dropped (the survey names the reasons of a refused command).
    pub fn discard(&mut self) {
        self.cur.clear();
    }

    pub fn is_tainted(&self, cmd: u64) -> bool {
        self.cmds.contains_key(&cmd)
    }

    /// A refused, skipped or tainted command wrote (or should have written) `rect` of the surface at `base`.
    pub fn image_note(&mut self, base: u64, rect: Rect, cmd: u64) {
        let v = self.images.entry(base).or_default();
        // A command's notes for a surface are made one after another (a command holds the book alone), so a repeat of this one is the
        // last entry: no pass over the notes of every earlier command that drew to the surface.
        if v.last() != Some(&(rect, cmd)) {
            v.push((rect, cmd));
        }
    }

    /// Whether anything tainted or refused wrote the surface, and the commands that did.
    pub fn image_roots(&self, base: u64) -> Option<Vec<u64>> {
        self.admit_image_roots(&mut rdna::seal::Evaluation::off(), base)
    }

    fn image_roots_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, base: u64,
    ) -> Option<Vec<u64>> {
        let Some(writes) = self.images.get(&base) else {
            return rdna::decide!(P, evaluation, "draw.writer.taint.clear", None);
        };
        let mut roots: Vec<u64> = writes.iter().map(|&(_, cmd)| cmd).collect();
        roots.sort_unstable();
        roots.dedup();
        rdna::decide!(P, evaluation, "draw.writer.taint.blocked", Some(roots))
    }

    pub(in crate::gpu::native_frame) fn admit_image_roots<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, base: u64,
    ) -> Option<Vec<u64>> {
        let roots = self.image_roots_predicate(evaluation, base);
        rdna::consume_decision!(P, evaluation, "draw.writer.taint.admission", roots)
    }

    /// The pixels of a `w` x `h` surface at `base` that depend on tainted or refused work: 1 each, row after row.
    pub fn map(&self, base: u64, w: u32, h: u32) -> Vec<u8> {
        let mut m = vec![0u8; w as usize * h as usize];
        for &((x0, y0, x1, y1), _) in self.images.get(&base).map(Vec::as_slice).unwrap_or(&[]) {
            let (x1, y1) = (x1.min(w), y1.min(h));
            for y in y0.min(h)..y1 {
                let row = y as usize * w as usize;
                m[row + x0.min(w) as usize..row + x1 as usize].fill(1);
            }
        }
        m
    }
}

/// The tables of a run: tainted commands by kind, and by full reason set (kinds only).
pub fn tables(t: &Taint) -> String {
    use std::fmt::Write as _;
    let mut kinds: BTreeMap<&str, u64> = BTreeMap::new();
    let mut sets: BTreeMap<String, u64> = BTreeMap::new();
    for reasons in t.cmds.values() {
        let mut names: Vec<&str> = reasons.iter().map(|r| r.kind.as_str()).collect();
        names.sort_unstable();
        for n in &names {
            *kinds.entry(n).or_default() += 1;
        }
        *sets.entry(names.join(" + ")).or_default() += 1;
    }
    let mut out = String::new();
    for (n, c) in stand_in_counts(t) {
        let _ = writeln!(out, "stand_in {n} {c}");
    }
    let _ = writeln!(out, "tainted_commands {} ({} distinct reason sets)", t.cmds.len(), sets.len());
    let mut k: Vec<(&&str, &u64)> = kinds.iter().collect();
    k.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (n, c) in k {
        let _ = writeln!(out, "taint_kind {n} {c}");
    }
    let mut s: Vec<(&String, &u64)> = sets.iter().collect();
    s.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (n, c) in s {
        let _ = writeln!(out, "taint_set {c} {n}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_merge_by_kind_and_roots_are_kept_once() {
        let mut t = Taint::default();
        t.note("unrun_writer_read", 0x10, &[5, 3]);
        t.note("unrun_writer_read", 0x20, &[3, 9]);
        t.note("read_before_write", 0x30, &[]);
        assert_eq!(t.cur.len(), 2);
        assert_eq!(t.cur[0].roots, vec![3, 5, 9]);
        assert_eq!(t.cur[0].addr, 0x10, "the first address stays");
        assert_eq!(t.cur[1].text(), "read_before_write@0x30 root save");
    }

    #[test]
    fn a_tainted_command_passes_on_its_origin_not_itself() {
        let mut t = Taint::default();
        t.note("unrun_writer_read", 0, &[4]);
        assert!(t.finish(10));
        t.note("unrun_writer_read", 0, &[10, 6]);
        assert!(t.finish(12));
        assert_eq!(t.origin[&12], BTreeSet::from([4, 6]), "10 is replaced by what it came from");
        assert!(t.is_tainted(10) && t.is_tainted(12) && !t.is_tainted(4));
        assert!(!t.finish(13), "nothing found: clean");
    }

    #[test]
    fn stand_ins_are_counted_once_per_command_by_name() {
        let mut t = Taint::default();
        t.note("desc_block_gpu_written", 0x10, &[]);
        t.note("stand_in:desc_words_read_back", 0x10, &[]);
        t.note("stand_in:desc_words_read_back", 0x20, &[]);
        assert!(t.finish(1));
        t.note("stand_in:count_clamped", 0x30, &[]);
        t.note("stand_in:desc_words_read_back", 0x40, &[]);
        assert!(t.finish(2));
        t.note("unrun_writer_read", 0, &[1]);
        assert!(t.finish(3));
        let c = stand_in_counts(&t);
        assert_eq!(c.get("desc_words_read_back"), Some(&2));
        assert_eq!(c.get("count_clamped"), Some(&1));
        assert_eq!(c.len(), 2);
        assert!(tables(&t).contains("stand_in desc_words_read_back 2
"));
    }

    #[test]
    fn a_stand_in_names_itself_and_is_counted_once_per_command() {
        let mut t = Taint::default();
        t.note("stand_in:lax_wave_mode", 0x10, &[]);
        t.note("store_miss", 0x10, &[]);
        assert!(t.finish(3));
        t.note("stand_in:lax_wave_mode", 0x20, &[]);
        t.note("stand_in:lax_cross_lane", 0x20, &[]);
        assert!(t.finish(4));
        t.note("read_before_write", 0x30, &[]);
        assert!(t.finish(5));
        let c = stand_in_counts(&t);
        assert_eq!(c.get("lax_wave_mode"), Some(&2));
        assert_eq!(c.get("lax_cross_lane"), Some(&1));
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn a_refused_command_leaves_nothing() {
        let mut t = Taint::default();
        t.note("unrun_writer_read", 0, &[4]);
        t.discard();
        assert!(!t.finish(10) && t.cmds.is_empty());
    }

    #[test]
    fn the_map_marks_each_rectangle_and_never_clears() {
        let mut t = Taint::default();
        t.image_note(0x1000, (1, 1, 3, 2), 7);
        t.image_note(0x1000, (1, 1, 3, 2), 7);
        t.image_note(0x1000, (0, 3, 9, 9), 8);
        assert_eq!(t.images[&0x1000].len(), 2);
        let m = t.map(0x1000, 4, 4);
        assert_eq!(m.iter().map(|&b| b as u32).sum::<u32>(), 2 + 4);
        assert_eq!(&m[4..8], &[0, 1, 1, 0]);
        assert_eq!(t.image_roots(0x1000), Some(vec![7, 8]));
        assert_eq!(t.image_roots(0x2000), None);
        assert!(t.map(0x2000, 2, 2).iter().all(|&b| b == 0));
    }
}
