//! The L3 SGPR witness (C2S.p3a.30.1): a measuring tool, off by default. With `DS_A7_SGPR_WITNESS=1` the
//! old core's `bind_sgpr` hands each stage block it binds to `observe`. For a stage whose code hash is
//! one of the loaded native store's lowered stages, `observe` values the native block with
//! `evaluate_stage` from the same draw's inputs (the user words the old block holds, the program
//! address, checked reads of guest memory) and compares the words it derives from guest memory (loads,
//! pointers read through memory, constants) with the old block. The words that are a function of its
//! inputs alone (the user words, the code base, pointers made from those) equal the old block by
//! construction: they are only counted (`copied`), never compared.
//!
//! It feeds nothing back. It takes the old block by shared reference and returns nothing; it gives
//! the old path no value, refusal or state, and the native path none either (no tally is flushed, no
//! count of the real walk is touched). It reads guest memory as the native walk does (`Guest`: the
//! checked walk copy and the forward layer's read-only `packet_word`), so it never ends a forward
//! entry or refreshes a thread's view of them. Its only outputs are its own counters and the rows
//! `render_rows` writes at the end of each play window. Switched off, `enabled` is one cached bool.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

use parking_lot::Mutex;

use super::bindings::{Cx, Guest, GuestWords, PartWords, StageEval, Tally, UserWords, evaluate_stage};
use super::part::Refusal;
use super::plan::{LoweredStage, PtrRef, Src};
use crate::gpu::forward::PacketState;

static ENABLED: OnceLock<bool> = OnceLock::new();

/// Whether the witness is on: `DS_A7_SGPR_WITNESS=1`, read once.
pub(in crate::gpu) fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("DS_A7_SGPR_WITNESS").is_some_and(|value| value == "1"))
}

/// Most differing words kept as sample rows in one window.
const MAX_DIFFS: usize = 8;

/// What one play window saw.
struct Window {
    /// Lowered stages observed, evaluated or not.
    stages: u64,
    /// Words the native evaluation derives on its own (loads, pointers, the code base) and compares,
    /// over the evaluated stages. The user words are not among them: see `copied`.
    words: u64,
    equal: u64,
    differ: u64,
    /// Words that are a function of what the witness feeds the evaluation (`fed`): the user words
    /// from the old block, the code base from the program address the old fill also wrote, and
    /// pointers made from those alone. They equal the old block by construction: not compared.
    copied: u64,
    /// Evaluated stages with at least one derived word. The rest only copy.
    derived_stages: u64,
    /// Stages that could not be evaluated, and why (a refusal's name or a local reason).
    unevaluated: u64,
    reasons: Vec<(&'static str, u64)>,
    diffs: Vec<String>,
}

impl Window {
    const fn new() -> Self {
        Self { stages: 0, words: 0, equal: 0, differ: 0, copied: 0, derived_stages: 0, unevaluated: 0, reasons: Vec::new(), diffs: Vec::new() }
    }

    fn unevaluated(&mut self, reason: &'static str) {
        self.stages += 1;
        self.unevaluated += 1;
        match self.reasons.iter_mut().find(|(name, _)| *name == reason) {
            Some((_, count)) => *count += 1,
            None => self.reasons.push((reason, 1)),
        }
    }

    /// Compare the native block with the old one over the words the native evaluation derives
    /// itself. The resolver's `Info` words are not the evaluator's, and the user words are fed from
    /// the old block: they count as `copied`, never as equal.
    fn compare(&mut self, program: u64, name: &str, stage: &LoweredStage, old: &[u32], new: &[u32]) {
        self.stages += 1;
        let before = self.words;
        for word in stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. })) {
            let at = usize::from(word.dst);
            let (Some(&old), Some(&new)) = (old.get(at), new.get(at)) else { continue };
            if fed(word.src) {
                self.copied += 1;
                continue;
            }
            self.words += 1;
            if old == new {
                self.equal += 1;
            } else {
                self.differ += 1;
                if self.diffs.len() < MAX_DIFFS {
                    self.diffs.push(format!("A7 SGPR_WITNESS_DIFF prog={program:016x} stage={name} word={at} old={old:#010x} new={new:#010x}"));
                }
            }
        }
        self.derived_stages += u64::from(self.words > before);
    }

    fn rows(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "A7 SGPR_WITNESS stages={} words={} equal={} differ={} unevaluated={} copied={} derived_stages={}",
            self.stages, self.words, self.equal, self.differ, self.unevaluated, self.copied, self.derived_stages);
        for (reason, count) in &self.reasons {
            let _ = writeln!(out, "A7 SGPR_WITNESS_UNEVALUATED reason={reason} count={count}");
        }
        for row in &self.diffs {
            let _ = writeln!(out, "{row}");
        }
        out
    }
}

/// A word whose native value is a function of the witness's inputs alone: a user word (fed from the
/// old block), the code base (the program address, which the old fill writes too), or a pointer
/// made from either without a memory read. Such a word equals the old block by construction.
fn fed(src: Src) -> bool {
    match src {
        Src::User(_) | Src::CodeBase { .. } => true,
        Src::PtrLo(ptr, _) | Src::PtrHi(ptr, _) => matches!(ptr, PtrRef::UserPtr(_) | PtrRef::Pc(_)),
        _ => false,
    }
}

type Entry = (u64, &'static str, &'static LoweredStage);

static TABLE: OnceLock<HashMap<u64, Entry>> = OnceLock::new();
static WINDOW: Mutex<Window> = Mutex::new(Window::new());

/// The loaded store's lowered stages by code hash, made once the store exists. None before it does.
fn table() -> Option<&'static HashMap<u64, Entry>> {
    if let Some(table) = TABLE.get() { return Some(table); }
    let store = crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?;
    Some(TABLE.get_or_init(|| {
        let mut table = HashMap::new();
        for (program, name, stage) in store.lowered_stages() {
            table.entry(stage.code_hash).or_insert((program, name, stage));
        }
        table
    }))
}

/// The old core bound this stage's block `old` (its code at `entry`, a pixel stage or not). A stage
/// that is not one of the store's lowered stages is not counted.
pub(in crate::gpu) fn observe(code_hash: u64, entry: u64, pixel: bool, old: &[u32]) {
    let Some(&(program, name, stage)) = table().and_then(|table| table.get(&code_hash)) else { return };
    witness_stage(&mut WINDOW.lock(), program, name, stage, entry, pixel, old, &mut Guest::new());
}

/// The window's rows, appended to `out`; the window's counts start over.
pub(in crate::gpu) fn render_rows(out: &mut String) {
    if !enabled() { return; }
    let window = std::mem::replace(&mut *WINDOW.lock(), Window::new());
    out.push_str(&window.rows());
}

/// The user words the old block holds, in the evaluator's form: the root pair and one more word (the
/// start instance's), the shapes the sealed record gives. None for any other count.
fn user_words(count: u8, old: &[u32]) -> Option<UserWords> {
    let word = |k: usize| old.get(k).copied();
    Some(match count {
        0 => UserWords::default(),
        2 => UserWords { count, root: Some((0, [word(0)?, word(1)?])), instance: None },
        3 => UserWords { count, root: Some((0, [word(0)?, word(1)?])), instance: Some((2, word(2)?)) },
        _ => return None,
    })
}

/// Why a read refused as `bind_overlay`: a word the forward layer covers (native refuses it until the
/// C1 approval, `WORDS_FORWARD_APPROVED`), else the thread condition that made `packet_word` answer
/// `Unknown` (`forward::packet_state`), else its local copy. Every one is still an unevaluated stage.
fn overlay_reason(forwarded: u64, state: Option<PacketState>) -> &'static str {
    match (forwarded, state) {
        (1.., _) => "overlay_covered",
        (0, Some(PacketState::Here)) => "overlay_unknown_here",
        (0, Some(PacketState::View)) => "overlay_unknown_view",
        (0, Some(PacketState::Held)) => "overlay_unknown_held",
        (0, None) => "overlay_unknown_local",
    }
}

#[allow(clippy::too_many_arguments)]
fn witness_stage(
    window: &mut Window, program: u64, name: &str, stage: &LoweredStage, entry: u64, pixel: bool, old: &[u32],
    mem: &mut dyn GuestWords,
) {
    if old.len() != usize::from(stage.dwords) { return window.unevaluated("layout"); }
    let Some(user) = user_words(stage.user_count, old) else { return window.unevaluated("user_words") };
    let mut words = PartWords::default();
    let mut tally = Tally::default();
    let result = {
        let PartWords { values, reads } = &mut words;
        let mut cx = Cx { mem, log: reads, tally: &mut tally };
        evaluate_stage(&mut cx, StageEval { stage, entry, user }, values, 0, pixel)
    };
    match result {
        Err(Refusal::BindOverlay) => window.unevaluated(overlay_reason(tally.forwarded, crate::gpu::forward::packet_state())),
        Err(refusal) => window.unevaluated(refusal.name()),
        Ok(()) => match words.sgpr(0, pixel) {
            Some(new) => window.compare(program, name, stage, old, new),
            None => window.unevaluated("no_block"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::bindings::tests::{ENTRY, Memory, START, family_memory, family_user};
    use super::super::plan::family;

    /// The family stage's block as the old fill makes it (the evaluator's own test names every word).
    fn old_block(memory: &mut Memory) -> Vec<u32> {
        let stage = family::stage();
        let mut words = PartWords::default();
        let mut tally = Tally::default();
        let PartWords { values, reads } = &mut words;
        let mut cx = Cx { mem: memory, log: reads, tally: &mut tally };
        evaluate_stage(&mut cx, StageEval { stage: &stage, entry: ENTRY, user: family_user() }, values, 0, false).unwrap();
        words.sgpr(0, false).unwrap().to_vec()
    }

    #[test]
    fn equal_and_differing_words_are_counted_and_the_old_block_is_untouched() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        assert_eq!(&old[..3], [0x10_0000, 0, START]);
        let before = old.clone();
        // The three user words and the two code base words are fed; every other non-Info word is derived.
        let copied = stage.words.iter().filter(|word| fed(word.src)).count() as u64;
        assert_eq!(copied, 5);
        let non_info = stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. })).count() as u64 - copied;

        let mut window = Window::new();
        witness_stage(&mut window, 0xab, "vs", &stage, ENTRY, false, &old, &mut memory);
        assert_eq!((window.stages, window.words, window.equal, window.differ, window.unevaluated), (1, non_info, non_info, 0, 0));
        assert_eq!(window.rows(), format!("A7 SGPR_WITNESS stages=1 words={non_info} equal={non_info} differ=0 unevaluated=0 copied=5 derived_stages=1\n"));

        // Words the old fill read at another time: two loads that differ. The code base is fed, not compared.
        let mut changed = old.clone();
        changed[3] ^= 0x10;
        changed[4] = !old[4];
        changed[29] = 0;
        let mut window = Window::new();
        witness_stage(&mut window, 0xab, "vs", &stage, ENTRY, false, &changed, &mut memory);
        assert_eq!((window.words, window.equal, window.differ), (non_info, non_info - 2, 2));
        let rows = window.rows();
        assert!(rows.contains(&format!("A7 SGPR_WITNESS stages=1 words={non_info} equal={} differ=2 unevaluated=0 copied=5 derived_stages=1\n", non_info - 2)), "{rows}");
        assert!(rows.contains(&format!("A7 SGPR_WITNESS_DIFF prog=00000000000000ab stage=vs word=3 old={:#010x} new={:#010x}\n", old[3] ^ 0x10, old[3])), "{rows}");
        assert!(rows.contains(&format!("word=4 old={:#010x} new={:#010x}", !old[4], old[4])), "{rows}");
        assert!(!rows.contains("word=29"), "{rows}");
        // The old block is the caller's: the witness only reads it.
        assert_eq!(old, before);
        assert_eq!(changed[3], before[3] ^ 0x10);

        // The sample rows stop at eight. (The three user words are the draw's inputs, not compared inputs: they stay.)
        let mut window = Window::new();
        let all_wrong: Vec<u32> = old.iter().enumerate().map(|(at, word)| if at < 3 { *word } else { !word }).collect();
        witness_stage(&mut window, 0xab, "vs", &stage, ENTRY, false, &all_wrong, &mut memory);
        assert_eq!((window.differ, window.diffs.len()), (non_info, MAX_DIFFS));
    }

    #[test]
    fn a_bind_overlay_refusal_names_what_made_it() {
        use crate::gpu::forward::PacketState::{Held, Here, View};
        assert_eq!(overlay_reason(2, Some(Here)), "overlay_covered", "a covered word first, whatever the thread says");
        assert_eq!(overlay_reason(1, None), "overlay_covered");
        assert_eq!(
            [Some(Here), Some(View), Some(Held), None].map(|state| overlay_reason(0, state)),
            ["overlay_unknown_here", "overlay_unknown_view", "overlay_unknown_held", "overlay_unknown_local"]
        );
        // Through the evaluator: a covered word, and a word the forward layer cannot answer for (this test
        // thread is not the walk's, so the probe says `here`). Both are unevaluated stages, none compared.
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let mut covered = family_memory();
        covered.forward.insert(0x30_0000 + 0xc4, super::super::bindings::tests::Forward::Covered(0x5555));
        let mut unknown = family_memory();
        unknown.all_unknown = true;
        let mut window = Window::new();
        witness_stage(&mut window, 1, "vs", &stage, ENTRY, false, &old, &mut covered);
        witness_stage(&mut window, 1, "vs", &stage, ENTRY, false, &old, &mut unknown);
        assert_eq!((window.stages, window.words, window.unevaluated), (2, 0, 2));
        assert_eq!(window.reasons, [("overlay_covered", 1), ("overlay_unknown_here", 1)]);
    }

    #[test]
    fn a_stage_with_only_copied_words_counts_as_a_stage_but_proves_nothing() {
        use super::super::plan::SrcWord;
        // A stage that sets only its three user words: they are copied, nothing is derived.
        let mut stage = family::stage();
        stage.words = stage.words.iter().copied().filter(|word| matches!(word.src, Src::User(_))).collect::<Vec<SrcWord>>().into();
        let old = vec![7u32; usize::from(stage.dwords)];
        let mut window = Window::new();
        window.compare(1, "fs", &stage, &old, &old);
        assert_eq!((window.stages, window.words, window.equal, window.differ, window.copied, window.derived_stages), (1, 0, 0, 0, 3, 0));
        assert_eq!(window.rows(), "A7 SGPR_WITNESS stages=1 words=0 equal=0 differ=0 unevaluated=0 copied=3 derived_stages=0\n");
        // Even a copied word that differs is not a difference: it is not compared.
        let mut other = old.clone();
        other[0] = 9;
        window.compare(1, "fs", &stage, &old, &other);
        assert_eq!((window.differ, window.copied), (0, 6));
    }

    #[test]
    fn a_stage_that_cannot_be_evaluated_is_counted_with_its_reason_and_compares_nothing() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let mut window = Window::new();
        // A wrong layout, an unreadable word (the guest changed), and a user count the record has no shape for.
        witness_stage(&mut window, 1, "vs", &stage, ENTRY, false, &old[..30], &mut memory);
        memory.bytes.remove(&(0x30_0000 + 0xc0));
        witness_stage(&mut window, 1, "vs", &stage, ENTRY, false, &old, &mut memory);
        witness_stage(&mut window, 1, "vs", &stage, ENTRY, false, &old, &mut memory);
        let mut odd = stage.clone();
        odd.user_count = 5;
        witness_stage(&mut window, 1, "vs", &odd, ENTRY, false, &old, &mut family_memory());
        assert_eq!((window.stages, window.words, window.equal, window.differ, window.unevaluated), (4, 0, 0, 0, 4));
        assert_eq!(window.rows(), "A7 SGPR_WITNESS stages=4 words=0 equal=0 differ=0 unevaluated=4 copied=0 derived_stages=0\n\
            A7 SGPR_WITNESS_UNEVALUATED reason=layout count=1\n\
            A7 SGPR_WITNESS_UNEVALUATED reason=bind_read count=2\n\
            A7 SGPR_WITNESS_UNEVALUATED reason=user_words count=1\n");
    }

    #[test]
    fn the_window_starts_over_after_its_rows_and_the_switch_is_read_once() {
        // `render_rows` is silent while the witness is off (the test environment never sets the switch).
        let mut out = String::new();
        render_rows(&mut out);
        assert_eq!((enabled(), out.as_str()), (false, ""));
        // The user words of the shapes the record gives.
        assert_eq!(user_words(0, &[]), Some(UserWords::default()));
        assert_eq!(user_words(3, &[1, 2, 3, 4]), Some(UserWords { count: 3, root: Some((0, [1, 2])), instance: Some((2, 3)) }));
        assert_eq!(user_words(2, &[1, 2]), Some(UserWords { count: 2, root: Some((0, [1, 2])), instance: None }));
        assert_eq!((user_words(1, &[1]), user_words(3, &[1, 2])), (None, None));
    }
}
