//! The L3 SGPR witness (C2S.p3a.30.1): a measuring tool, off by default. With `DS_A7_SGPR_WITNESS=1`
//! the old core's fill (`shaders::prepare`, `shaders_lean::prepare_with`) hands each stage block it
//! makes to `observe`. For a stage whose code hash is one of the loaded native store's lowered stages,
//! `observe` values the native block with `evaluate_stage` from the same draw's inputs (the user words
//! the old block holds, the program address, checked reads of guest memory) and compares the words it
//! derives from guest memory (loads, pointers read through memory, constants) with the old block. The
//! words that are a function of its inputs alone (the user words, the code base, pointers made from
//! those) equal the old block by construction: they are only counted (`copied`), never compared.
//!
//! The witness reads at the moment of the fill (C2S.p3a.30.5). The guest is not asked again for what
//! the fill already read: `FillGuest` takes every value from the fill's own logged words (`Fill`:
//! the reads, the words, the mapping generation and the forward generation the fill started under).
//! The checked copy still runs, with the fill's mapping generation, so every native refusal (table,
//! held page, fault, a mapping that moved) stays native's. A live byte that differs from the fill's
//! is counted (`moved_since_fill`), never hidden, and the comparison still uses the fill's value. A
//! range the fill never read refuses (`not_in_fill`); a forward generation that moved since the fill
//! makes every forwarded word `Unknown` (`overlay_moved_since_fill`). A fill on a graphics parallel
//! worker's thread or a core2 recorder's (`forward::records_ahead_here`) reads before the earlier work has
//! recorded, and its stage may be dropped and recorded again: the whole stage is refused
//! (`par_fill_unordered`, `core2_fill_unordered`), decided before anything is evaluated or credited.
//!
//! It feeds nothing back. It takes the old block, the fill's reads and words by shared reference and
//! returns nothing; it gives the old path no value, refusal or state, and the native path none either
//! (no tally is flushed, no count of the real walk is touched). It reads guest memory as the native
//! walk does (`Guest`: the checked walk copy and the forward layer's read-only `packet_word`), so it
//! never ends a forward entry or refreshes a thread's view of them. It evaluates outside the global
//! window lock and merges its counts under it. Its only outputs are its own counters and the rows
//! `render_rows` writes at the end of each play window. Switched off, nothing of it runs: the callers
//! read `enabled` (one cached bool) and take no generation, no borrow and no lock.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

use parking_lot::Mutex;

use super::bindings::{Cx, Guest, GuestWords, PartWords, StageEval, Tally, UserWords, evaluate_stage};
use super::part::Refusal;
use super::plan::{LoweredStage, PtrRef, Src};
use crate::gpu::forward::{LocalCause, PacketState, PacketWord, RecordsAhead, records_ahead_here};
use crate::mem::GuestCopyError;

static ENABLED: OnceLock<bool> = OnceLock::new();

/// Whether the witness is on: `DS_A7_SGPR_WITNESS=1`, read once.
pub(in crate::gpu) fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("DS_A7_SGPR_WITNESS").is_some_and(|value| value == "1"))
}

/// Most differing words kept as sample rows in one window.
const MAX_DIFFS: usize = 8;

/// Most sample rows kept for one refusal reason in one window.
const MAX_SAMPLES: usize = 8;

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
    /// Evaluated stages where a guest word the fill read had changed (or been overlaid differently)
    /// by the time the witness copied it. They were compared with the fill's own words.
    moved: u64,
    /// The derived words the evaluated stages' layouts name (`derived_count`), counted apart from
    /// `compare`'s own loop: `words` must equal it, or a stage was credited on a partial compare.
    expected: u64,
    reasons: Vec<(&'static str, u64)>,
    diffs: Vec<String>,
    /// Sample rows of the refusals that name an address, by reason (at most `MAX_SAMPLES` each).
    samples: Vec<(&'static str, Vec<String>)>,
}

impl Window {
    const fn new() -> Self {
        Self {
            stages: 0, words: 0, equal: 0, differ: 0, copied: 0, derived_stages: 0, unevaluated: 0, moved: 0, expected: 0,
            reasons: Vec::new(), diffs: Vec::new(), samples: Vec::new(),
        }
    }

    fn unevaluated(&mut self, reason: &'static str) {
        self.stages += 1;
        self.unevaluated += 1;
        match self.reasons.iter_mut().find(|(name, _)| *name == reason) {
            Some((_, count)) => *count += 1,
            None => self.reasons.push((reason, 1)),
        }
    }

    /// An unevaluated stage whose refusal names the read that caused it: `at` is the address and the
    /// byte length of the copy, None when the refusal came before any copy.
    fn unevaluated_read(&mut self, reason: &'static str, program: u64, name: &str, at: Option<(u64, u64)>) {
        self.unevaluated(reason);
        let rows = self.sample_rows(reason);
        if rows.len() < MAX_SAMPLES {
            rows.push(match at {
                Some((address, len)) => format!("A7 SGPR_WITNESS_READ prog={program:016x} stage={name} reason={reason} addr={address:#x} len={len}"),
                None => format!("A7 SGPR_WITNESS_READ prog={program:016x} stage={name} reason={reason} addr=- len=-"),
            });
        }
    }

    fn sample_rows(&mut self, reason: &'static str) -> &mut Vec<String> {
        let at = match self.samples.iter().position(|(name, _)| *name == reason) {
            Some(at) => at,
            None => {
                self.samples.push((reason, Vec::new()));
                self.samples.len() - 1
            }
        };
        &mut self.samples[at].1
    }

    /// Compare the native block with the old one over the words the native evaluation derives
    /// itself. The resolver's `Info` words are not the evaluator's, and the user words are fed from
    /// the old block: they count as `copied`, never as equal.
    ///
    /// A word whose index the old or the new block lacks cannot be compared: the whole stage is then
    /// unevaluated (`missing_word`), decided before any word is credited. Returns whether it compared.
    fn compare(&mut self, program: u64, name: &str, stage: &LoweredStage, old: &[u32], new: &[u32]) -> bool {
        let comparable = |word: &&super::plan::SrcWord| {
            let at = usize::from(word.dst);
            at < old.len() && at < new.len()
        };
        if !stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. })).all(|word| comparable(&word)) {
            self.unevaluated("missing_word");
            return false;
        }
        self.stages += 1;
        self.expected += derived_count(stage);
        let before = self.words;
        for word in stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. })) {
            let at = usize::from(word.dst);
            let (old, new) = (old[at], new[at]);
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
        true
    }

    /// Add another window's counts and sample rows (the caps hold over the sum).
    fn merge(&mut self, other: Window) {
        self.stages += other.stages;
        self.words += other.words;
        self.equal += other.equal;
        self.differ += other.differ;
        self.copied += other.copied;
        self.derived_stages += other.derived_stages;
        self.unevaluated += other.unevaluated;
        self.moved += other.moved;
        self.expected += other.expected;
        for (reason, count) in other.reasons {
            match self.reasons.iter_mut().find(|(name, _)| *name == reason) {
                Some((_, mine)) => *mine += count,
                None => self.reasons.push((reason, count)),
            }
        }
        for row in other.diffs {
            if self.diffs.len() < MAX_DIFFS { self.diffs.push(row); }
        }
        for (reason, rows) in other.samples {
            let mine = self.sample_rows(reason);
            for row in rows {
                if mine.len() < MAX_SAMPLES { mine.push(row); }
            }
        }
    }

    fn rows(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "A7 SGPR_WITNESS stages={} words={} equal={} differ={} unevaluated={} copied={} derived_stages={} moved_since_fill={} expected_words={}",
            self.stages, self.words, self.equal, self.differ, self.unevaluated, self.copied, self.derived_stages, self.moved, self.expected);
        for (reason, count) in &self.reasons {
            let _ = writeln!(out, "A7 SGPR_WITNESS_UNEVALUATED reason={reason} count={count}");
        }
        for row in &self.diffs {
            let _ = writeln!(out, "{row}");
        }
        for (_, rows) in &self.samples {
            for row in rows {
                let _ = writeln!(out, "{row}");
            }
        }
        out
    }
}

/// The words of `stage` the witness compares: not the resolver's `Info` words, and not the fed ones.
fn derived_count(stage: &LoweredStage) -> u64 {
    stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. }) && !fed(word.src)).count() as u64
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

/// What the old fill read, borrowed from its `Reader` (`rd.reads`, `rd.words`), and the two generations
/// the fill started under: the mapping generation (`mem::MAP_GEN`, the fill's own `map_gen`) and the
/// forward layer's (`forward::generation`, taken right after the reader was made).
#[derive(Clone, Copy)]
pub(in crate::gpu) struct Fill<'a> {
    /// Ranges (address, byte length), merged when consecutive, in the order read.
    pub reads: &'a [(u64, u64)],
    /// The words read, in the order of `reads`, as the fill saw them (overlay included).
    pub words: &'a [u32],
    pub map_gen: u64,
    pub fwd_gen: u64,
}

/// A refusal's reason and the read behind it.
struct Bad {
    reason: &'static str,
    at: Option<(u64, u64)>,
}

/// The guest as the fill saw it. Every copy first runs the checked walk against the live guest (so
/// the native refusals stay native's), then takes its words from the fill: a range the fill did not
/// read refuses `not_in_fill`, and a live byte that differs from the fill's sets `moved` (a word the
/// forward layer explains by its own overlay does not).
struct FillGuest<'a> {
    fill: Fill<'a>,
    live: &'a mut dyn GuestWords,
    /// The forward layer's generation now (`forward::generation`).
    forward_now: fn() -> u64,
    /// A word the fill read differs from the live guest's.
    moved: bool,
    /// The forward generation moved since the fill: forwarded words are `Unknown`.
    forward_moved: bool,
    /// The fill ran on a thread that records ahead of its queue's command processor
    /// (`forward::records_ahead_here`): the stage is refused whole (`par_fill_unordered`,
    /// `core2_fill_unordered`).
    ahead: Option<RecordsAhead>,
    /// The last copy that failed, if the copy just before the refusal did.
    bad: Option<Bad>,
    /// Why the last forwarded-word question answered `Unknown` from the thread's local copy, named by the
    /// call that refused (the one before a `bind_overlay` refusal).
    cause: Option<LocalCause>,
}

impl<'a> FillGuest<'a> {
    fn new(fill: Fill<'a>, live: &'a mut dyn GuestWords, forward_now: fn() -> u64) -> Self {
        Self { fill, live, forward_now, moved: false, forward_moved: false, ahead: None, bad: None, cause: None }
    }

    /// The copy asked for bytes the fill never read: refused, and named.
    fn not_in_fill(&mut self, address: u64, len: u64) -> Result<(), GuestCopyError> {
        self.bad = Some(Bad { reason: "not_in_fill", at: Some((address, len)) });
        Err(GuestCopyError::Fault)
    }

    /// The fill's word at `address` (aligned), if some range of it holds it.
    fn word_at(&self, address: u64) -> Option<u32> {
        let mut first = 0usize;
        for &(start, len) in self.fill.reads {
            if address >= start && address - start + 4 <= len {
                return self.fill.words.get(first + ((address - start) / 4) as usize).copied();
            }
            first += (len / 4) as usize;
        }
        None
    }
}

/// The reason a refused checked copy gives, by the table's own answer for the range (`mem::rg_table`):
/// unmapped, a mixed granule, outside the guest span, or (the table now says yes) another cause.
fn table_reason(start: u64, end: u64, table: Option<bool>) -> &'static str {
    match table {
        Some(false) => "bind_read_table_unmapped",
        Some(true) => "bind_read_table_other",
        None if start < crate::mem::GUEST_BASE || end > crate::mem::GUEST_END => "bind_read_table_outside",
        None => "bind_read_table_mixed",
    }
}

/// The reason of a failed checked copy of `len` bytes at `address`. A mapping that moved is not named
/// here: it stays the evaluator's own `bind_unknown`.
fn read_failure(error: GuestCopyError, address: u64, len: usize) -> Option<Bad> {
    let reason = match error {
        GuestCopyError::Table => {
            let end = address.saturating_add((len as u64).max(1));
            table_reason(address, end, crate::mem::rg_table(address, end))
        }
        GuestCopyError::Armed => "bind_read_held",
        GuestCopyError::Fault => "bind_read_fault",
        GuestCopyError::Generation => return None,
    };
    Some(Bad { reason, at: Some((address, len as u64)) })
}

impl GuestWords for FillGuest<'_> {
    fn copy(&mut self, address: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
        self.bad = None;
        if let Err(error) = self.live.copy(address, out) {
            self.bad = read_failure(error, address, out.len());
            return Err(error);
        }
        let len = out.len() as u64;
        if address % 4 != 0 || len % 4 != 0 { return self.not_in_fill(address, len); }
        for (i, chunk) in out.chunks_exact_mut(4).enumerate() {
            let at = address + 4 * i as u64;
            let Some(word) = self.word_at(at) else { return self.not_in_fill(address, len) };
            let live = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if live != word && !matches!(self.live.forwarded(at, live), PacketWord::Covered(forwarded) if forwarded == word) {
                self.moved = true;
            }
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }

    fn forwarded(&mut self, address: u64, guest: u32) -> PacketWord {
        if (self.forward_now)() != self.fill.fwd_gen {
            self.forward_moved = true;
            self.cause = None;
            return PacketWord::Unknown;
        }
        let (word, cause) = self.live.forwarded_cause(address, guest);
        self.cause = cause;
        word
    }
}

/// The old core made this stage's block `old` (its code at `entry`, a pixel stage or not) from the
/// reads and words in `fill`. A stage that is not one of the store's lowered stages is not counted.
pub(in crate::gpu) fn observe(code_hash: u64, entry: u64, pixel: bool, old: &[u32], fill: Fill<'_>) {
    let Some(&(program, name, stage)) = table().and_then(|table| table.get(&code_hash)) else { return };
    let mut live = Guest::at(fill.map_gen);
    let mut guest = FillGuest::new(fill, &mut live, crate::gpu::forward::generation);
    guest.ahead = records_ahead_here();
    let mut local = Window::new();
    witness_stage(&mut local, program, name, stage, entry, pixel, old, &mut guest);
    WINDOW.lock().merge(local);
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
/// `Unknown` (`forward::packet_state`), else the cause its local copy gave (`LocalCause`: the copy is
/// behind, borrowed, disagrees with the guest word, or the generation moved mid-call). Every one is still
/// an unevaluated stage. `overlay_local_unnamed`: an `Unknown` that named no cause (a stand-in guest).
fn overlay_reason(forwarded: u64, state: Option<PacketState>, cause: Option<LocalCause>) -> &'static str {
    match (forwarded, state) {
        (1.., _) => "overlay_covered",
        (0, Some(PacketState::Here)) => "overlay_unknown_here",
        (0, Some(PacketState::View)) => "overlay_unknown_view",
        (0, Some(PacketState::Held)) => "overlay_unknown_held",
        (0, None) => cause.map_or("overlay_local_unnamed", LocalCause::reason),
    }
}

#[allow(clippy::too_many_arguments)]
fn witness_stage(
    window: &mut Window, program: u64, name: &str, stage: &LoweredStage, entry: u64, pixel: bool, old: &[u32],
    mem: &mut FillGuest<'_>,
) {
    // A fill on a thread that records ahead of its queue's command processor (a parallel worker, a core2
    // recorder) reads at a point that is not the draw's place in stream order (earlier work still records,
    // and dropped work is recorded again): refused whole, before anything is evaluated or credited.
    match mem.ahead {
        Some(RecordsAhead::Par) => return window.unevaluated("par_fill_unordered"),
        Some(RecordsAhead::Core2) => return window.unevaluated("core2_fill_unordered"),
        None => {}
    }
    if old.len() != usize::from(stage.dwords) { return window.unevaluated("layout"); }
    let Some(user) = user_words(stage.user_count, old) else { return window.unevaluated("user_words") };
    let mut words = PartWords::default();
    let mut tally = Tally::default();
    let result = {
        let PartWords { values, reads } = &mut words;
        let mut cx = Cx { mem: &mut *mem, log: reads, tally: &mut tally };
        evaluate_stage(&mut cx, StageEval { stage, entry, user }, values, 0, pixel)
    };
    match result {
        Err(Refusal::BindOverlay) if mem.forward_moved => window.unevaluated("overlay_moved_since_fill"),
        Err(Refusal::BindOverlay) => window.unevaluated(overlay_reason(tally.forwarded, crate::gpu::forward::packet_state(), mem.cause)),
        // A copy that failed names itself. None: the address was refused before any copy (not a multiple
        // of four, or past the end of the address space).
        Err(Refusal::BindRead) => match mem.bad.take() {
            Some(bad) => window.unevaluated_read(bad.reason, program, name, bad.at),
            None => window.unevaluated_read("bind_read_address", program, name, None),
        },
        Err(refusal) => window.unevaluated(refusal.name()),
        Ok(()) => match words.sgpr(0, pixel) {
            Some(new) => {
                let stages = window.stages;
                if window.compare(program, name, stage, old, new) {
                    window.moved += u64::from(mem.moved);
                }
                debug_assert_eq!(window.stages, stages + 1);
            }
            None => window.unevaluated("no_block"),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use super::super::bindings::tests::{ENTRY, Forward, Memory, START, family_memory, family_user};
    use super::super::plan::family;

    thread_local! {
        /// The forward layer's generation as these tests see it (the fill starts under 0).
        static NOW: Cell<u64> = const { Cell::new(0) };
    }

    fn now() -> u64 {
        NOW.with(Cell::get)
    }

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

    /// What the old fill logged: its ranges and the words it read, here the evaluator's own read log.
    struct Logged {
        reads: Vec<(u64, u64)>,
        words: Vec<u32>,
    }

    impl Logged {
        fn of(memory: &mut Memory) -> Self {
            let stage = family::stage();
            let mut words = PartWords::default();
            let mut tally = Tally::default();
            let PartWords { values, reads } = &mut words;
            let mut cx = Cx { mem: memory, log: reads, tally: &mut tally };
            evaluate_stage(&mut cx, StageEval { stage: &stage, entry: ENTRY, user: family_user() }, values, 0, false).unwrap();
            let mut logged = Logged { reads: Vec::new(), words: Vec::new() };
            for (address, bytes) in words.reads.ranges() {
                assert_eq!(bytes.len() % 4, 0);
                logged.reads.push((address, bytes.len() as u64));
                logged.words.extend(bytes.chunks_exact(4).map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap())));
            }
            logged
        }

        fn fill(&self) -> Fill<'_> {
            Fill { reads: &self.reads, words: &self.words, map_gen: 0, fwd_gen: 0 }
        }

        /// The fill read this word as `value`.
        fn set(&mut self, address: u64, value: u32) {
            let mut first = 0usize;
            for &(start, len) in &self.reads {
                if address >= start && address < start + len {
                    self.words[first + ((address - start) / 4) as usize] = value;
                    return;
                }
                first += (len / 4) as usize;
            }
            panic!("{address:#x} is not in the fill");
        }

        /// The log without every range that starts at `address`.
        fn without(&self, address: u64) -> Logged {
            let mut kept = Logged { reads: Vec::new(), words: Vec::new() };
            let mut first = 0usize;
            for &(start, len) in &self.reads {
                let count = (len / 4) as usize;
                if start != address {
                    kept.reads.push((start, len));
                    kept.words.extend_from_slice(&self.words[first..first + count]);
                }
                first += count;
            }
            kept
        }
    }

    fn witness(window: &mut Window, program: u64, stage: &LoweredStage, old: &[u32], logged: &Logged, memory: &mut Memory) {
        witness_stage(window, program, "vs", stage, ENTRY, false, old, &mut FillGuest::new(logged.fill(), memory, now));
    }

    #[test]
    fn equal_and_differing_words_are_counted_and_the_old_block_is_untouched() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let logged = Logged::of(&mut memory);
        assert_eq!(&old[..3], [0x10_0000, 0, START]);
        let before = old.clone();
        // The three user words and the two code base words are fed; every other non-Info word is derived.
        let copied = stage.words.iter().filter(|word| fed(word.src)).count() as u64;
        assert_eq!(copied, 5);
        let non_info = stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. })).count() as u64 - copied;

        let mut window = Window::new();
        witness(&mut window, 0xab, &stage, &old, &logged, &mut memory);
        assert_eq!((window.stages, window.words, window.equal, window.differ, window.unevaluated), (1, non_info, non_info, 0, 0));
        assert_eq!(window.rows(), format!("A7 SGPR_WITNESS stages=1 words={non_info} equal={non_info} differ=0 unevaluated=0 copied=5 derived_stages=1 moved_since_fill=0 expected_words={non_info}\n"));

        // Words the old fill read at another time: two loads that differ. The code base is fed, not compared.
        let mut changed = old.clone();
        changed[3] ^= 0x10;
        changed[4] = !old[4];
        changed[29] = 0;
        let mut window = Window::new();
        witness(&mut window, 0xab, &stage, &changed, &logged, &mut memory);
        assert_eq!((window.words, window.equal, window.differ), (non_info, non_info - 2, 2));
        let rows = window.rows();
        assert!(rows.contains(&format!("A7 SGPR_WITNESS stages=1 words={non_info} equal={} differ=2 unevaluated=0 copied=5 derived_stages=1 moved_since_fill=0 expected_words={non_info}\n", non_info - 2)), "{rows}");
        assert!(rows.contains(&format!("A7 SGPR_WITNESS_DIFF prog=00000000000000ab stage=vs word=3 old={:#010x} new={:#010x}\n", old[3] ^ 0x10, old[3])), "{rows}");
        assert!(rows.contains(&format!("word=4 old={:#010x} new={:#010x}", !old[4], old[4])), "{rows}");
        assert!(!rows.contains("word=29"), "{rows}");
        // The old block is the caller's: the witness only reads it.
        assert_eq!(old, before);
        assert_eq!(changed[3], before[3] ^ 0x10);

        // The sample rows stop at eight. (The three user words are the draw's inputs, not compared inputs: they stay.)
        let mut window = Window::new();
        let all_wrong: Vec<u32> = old.iter().enumerate().map(|(at, word)| if at < 3 { *word } else { !word }).collect();
        witness(&mut window, 0xab, &stage, &all_wrong, &logged, &mut memory);
        assert_eq!((window.differ, window.diffs.len()), (non_info, MAX_DIFFS));
    }

    #[test]
    fn a_fill_whose_live_bytes_changed_afterwards_compares_equal_and_counts_moved_since_fill() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let logged = Logged::of(&mut memory);
        let non_info = stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. }) && !fed(word.src)).count() as u64;

        // The title rewrites one of the loaded words after the fill read it: the witness still compares
        // the fill's value, and says the guest moved.
        memory.put32(0x30_0000 + 0xc0 + 4 * 3, 0xdead_beef);
        let mut window = Window::new();
        witness(&mut window, 7, &stage, &old, &logged, &mut memory);
        assert_eq!((window.words, window.equal, window.differ, window.moved, window.unevaluated), (non_info, non_info, 0, 1, 0));
        let rows = window.rows();
        assert!(rows.starts_with(&format!("A7 SGPR_WITNESS stages=1 words={non_info} equal={non_info} differ=0 unevaluated=0 copied=5 derived_stages=1 moved_since_fill=1 expected_words={non_info}\n")), "{rows}");

        // The control: nothing moved, nothing counted.
        let mut still = family_memory();
        let mut window = Window::new();
        witness(&mut window, 7, &stage, &old, &logged, &mut still);
        assert_eq!((window.equal, window.differ, window.moved), (non_info, 0, 0));
    }

    #[test]
    fn a_forward_generation_that_moved_since_the_fill_answers_unknown() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let logged = Logged::of(&mut memory);
        NOW.with(|now| now.set(5));
        let mut window = Window::new();
        witness(&mut window, 7, &stage, &old, &logged, &mut memory);
        NOW.with(|now| now.set(0));
        assert_eq!((window.stages, window.words, window.differ, window.unevaluated), (1, 0, 0, 1));
        assert_eq!(window.reasons, [("overlay_moved_since_fill", 1)]);
        // The same fill under its own generation evaluates.
        let mut window = Window::new();
        witness(&mut window, 7, &stage, &old, &logged, &mut memory);
        assert_eq!((window.unevaluated, window.differ), (0, 0));
    }

    #[test]
    fn a_range_the_fill_never_read_refuses_not_in_fill() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let logged = Logged::of(&mut memory);
        let missing = logged.reads.last().copied().unwrap();
        let without = logged.without(missing.0);
        assert!(without.reads.len() < logged.reads.len());
        let mut window = Window::new();
        witness(&mut window, 9, &stage, &old, &without, &mut memory);
        assert_eq!((window.words, window.unevaluated), (0, 1));
        assert_eq!(window.reasons, [("not_in_fill", 1)]);
        let rows = window.rows();
        assert!(rows.contains(&format!("A7 SGPR_WITNESS_READ prog=0000000000000009 stage=vs reason=not_in_fill addr={:#x} len={}\n", missing.0, missing.1)), "{rows}");
    }

    #[test]
    fn the_checked_copy_runs_first_so_native_refusals_stay_native() {
        let stage = family::stage();
        let load = 0x30_0000 + 0xc0;
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let logged = Logged::of(&mut memory);
        // The fill holds this range, and the live copy still refuses: armed, a fault, a mapping that moved.
        let mut window = Window::new();
        for error in [GuestCopyError::Armed, GuestCopyError::Fault, GuestCopyError::Generation] {
            let mut refusing = family_memory();
            refusing.errors.insert(load, error);
            witness(&mut window, 3, &stage, &old, &logged, &mut refusing);
        }
        assert_eq!((window.stages, window.words, window.unevaluated, window.moved), (3, 0, 3, 0));
        assert_eq!(window.reasons, [("bind_read_held", 1), ("bind_read_fault", 1), ("bind_unknown", 1)]);
        let rows = window.rows();
        assert!(rows.contains(&format!("A7 SGPR_WITNESS_READ prog=0000000000000003 stage=vs reason=bind_read_held addr={load:#x} len=64\n")), "{rows}");
        assert!(rows.contains(&format!("reason=bind_read_fault addr={load:#x} len=64\n")), "{rows}");
        assert!(!rows.contains("reason=bind_unknown addr"), "{rows}");
        // An unmapped table range, with the table's own answer for the span (outside it, here).
        let mut unmapped = family_memory();
        unmapped.bytes.remove(&load);
        let mut window = Window::new();
        witness(&mut window, 3, &stage, &old, &logged, &mut unmapped);
        assert_eq!(window.reasons, [("bind_read_table_outside", 1)]);
    }

    #[test]
    fn an_address_refused_before_any_copy_is_bind_read_address() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        // The fill read a pointer that is not a multiple of four: the evaluator refuses it before a copy.
        let mut logged = Logged::of(&mut memory);
        logged.set(0x10_0000 + 8, 0x30_0002);
        let mut window = Window::new();
        witness(&mut window, 5, &stage, &old, &logged, &mut memory);
        assert_eq!(window.reasons, [("bind_read_address", 1)]);
        assert_eq!(window.rows().lines().last().unwrap(), "A7 SGPR_WITNESS_READ prog=0000000000000005 stage=vs reason=bind_read_address addr=- len=-");
    }

    #[test]
    fn a_copy_takes_the_fills_words_and_says_when_the_live_ones_moved() {
        let reads = [(0x1000u64, 8u64), (0x2000, 4)];
        let words = [9u32, 10, 11];
        let fill = Fill { reads: &reads, words: &words, map_gen: 0, fwd_gen: 0 };
        let dword = |out: &[u8; 8], k: usize| u32::from_le_bytes(out[4 * k..4 * k + 4].try_into().unwrap());
        let mut live = Memory::default();
        for at in (0x1000..0x2010u64).step_by(4) { live.put32(at, 5); }
        live.put32(0x1000, 9);

        let mut guest = FillGuest::new(fill, &mut live, now);
        // A copy across the two reads' ends is served word by word from the log.
        let mut out = [0u8; 8];
        guest.copy(0x1000, &mut out).unwrap();
        assert_eq!((dword(&out, 0), dword(&out, 1), guest.moved), (9, 10, true), "word 1 is 5 live, 10 in the fill");
        let mut out = [0u8; 4];
        guest.copy(0x2000, &mut out).unwrap();
        assert_eq!(u32::from_le_bytes(out), 11);
        // Not in the fill: an address past its ranges, an address in no range, an odd address.
        for (address, len) in [(0x2004u64, 4usize), (0x1ff0, 4), (0x1002, 4), (0x1000, 12)] {
            let mut out = vec![0u8; len];
            assert!(matches!(guest.copy(address, &mut out), Err(GuestCopyError::Fault)), "{address:#x}");
            let bad = guest.bad.take().unwrap();
            assert_eq!((bad.reason, bad.at), ("not_in_fill", Some((address, len as u64))));
        }

        // A live word the forward layer overlays as the fill's value did not move.
        let mut live = Memory::default();
        for at in (0x1000..0x1010u64).step_by(4) { live.put32(at, 5); }
        live.forward.insert(0x1000, Forward::Covered(9));
        live.forward.insert(0x1004, Forward::Covered(77));
        let mut guest = FillGuest::new(fill, &mut live, now);
        let mut out = [0u8; 4];
        guest.copy(0x1000, &mut out).unwrap();
        assert!(!guest.moved);
        // (A covered word that is not the fill's is a different value: moved.)
        guest.copy(0x1004, &mut out).unwrap();
        assert!(guest.moved);
    }

    #[test]
    fn a_table_refusal_is_named_by_the_tables_answer_for_the_range() {
        let (inside, end) = (crate::mem::GUEST_BASE + 0x1000, crate::mem::GUEST_BASE + 0x1040);
        assert_eq!(table_reason(inside, end, Some(false)), "bind_read_table_unmapped");
        assert_eq!(table_reason(inside, end, None), "bind_read_table_mixed");
        assert_eq!(table_reason(0x1000, 0x1040, None), "bind_read_table_outside");
        assert_eq!(table_reason(inside, crate::mem::GUEST_END + 4, None), "bind_read_table_outside");
        assert_eq!(table_reason(inside, end, Some(true)), "bind_read_table_other");
        assert!(read_failure(GuestCopyError::Generation, 0, 4).is_none());
        assert_eq!(read_failure(GuestCopyError::Armed, 0x10, 8).map(|bad| (bad.reason, bad.at)), Some(("bind_read_held", Some((0x10, 8)))));
    }

    #[test]
    fn windows_merge_their_counts_and_keep_the_sample_caps() {
        let mut one = Window::new();
        let mut two = Window::new();
        for k in 0..6u64 {
            one.unevaluated_read("bind_read_held", 1, "vs", Some((0x1000 + k, 16)));
            two.unevaluated_read("bind_read_held", 2, "fs", Some((0x2000 + k, 16)));
        }
        two.unevaluated("layout");
        one.moved = 2;
        two.moved = 3;
        one.merge(two);
        assert_eq!((one.stages, one.unevaluated, one.moved), (13, 13, 5));
        assert_eq!(one.reasons, [("bind_read_held", 12), ("layout", 1)]);
        let rows = one.rows();
        assert_eq!(rows.matches("A7 SGPR_WITNESS_READ").count(), MAX_SAMPLES);
        assert!(rows.contains("prog=0000000000000002 stage=fs reason=bind_read_held addr=0x2001 len=16"), "{rows}");
        assert!(!rows.contains("addr=0x2002"), "{rows}");
    }

    #[test]
    fn a_normal_stage_compares_exactly_the_words_its_layout_names() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let logged = Logged::of(&mut memory);
        let mut window = Window::new();
        witness(&mut window, 1, &stage, &old, &logged, &mut memory);
        witness(&mut window, 1, &stage, &old, &logged, &mut memory);
        assert_eq!(derived_count(&stage), stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. }) && !fed(word.src)).count() as u64);
        assert!(window.words > 0);
        assert_eq!((window.words, window.expected), (2 * derived_count(&stage), 2 * derived_count(&stage)));
        assert!(window.rows().ends_with(&format!("expected_words={}\n", window.expected)));
    }

    #[test]
    fn a_stage_with_a_missing_word_is_unevaluated_and_credits_nothing() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let mut new = old.clone();
        // The new block lacks the index of the last derived word, and (second case) the old block does.
        let last = stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. }) && !fed(word.src)).map(|word| usize::from(word.dst)).max().unwrap();
        new.truncate(last);
        let mut window = Window::new();
        assert!(!window.compare(1, "vs", &stage, &old, &new));
        assert!(!window.compare(1, "vs", &stage, &new, &old));
        assert_eq!((window.stages, window.words, window.equal, window.differ, window.copied, window.derived_stages, window.expected), (2, 0, 0, 0, 0, 0, 0));
        assert_eq!((window.unevaluated, window.diffs.len()), (2, 0));
        assert_eq!(window.reasons, [("missing_word", 2)]);
        assert_eq!(window.rows(), "A7 SGPR_WITNESS stages=2 words=0 equal=0 differ=0 unevaluated=2 copied=0 derived_stages=0 moved_since_fill=0 expected_words=0\n\
            A7 SGPR_WITNESS_UNEVALUATED reason=missing_word count=2\n");
        // The whole block present: it compares, and words == expected_words.
        assert!(window.compare(1, "vs", &stage, &old, &old));
        assert_eq!(window.words, window.expected);
    }

    #[test]
    fn a_bind_overlay_refusal_names_what_made_it() {
        use crate::gpu::forward::PacketState::{Held, Here, View};
        assert_eq!(overlay_reason(2, Some(Here), None), "overlay_covered", "a covered word first, whatever the thread says");
        assert_eq!(overlay_reason(1, None, Some(LocalCause::Stale)), "overlay_covered");
        assert_eq!(
            [Some(Here), Some(View), Some(Held)].map(|state| overlay_reason(0, state, Some(LocalCause::Stale))),
            ["overlay_unknown_here", "overlay_unknown_view", "overlay_unknown_held"],
            "a thread condition is named before the local copy's cause"
        );
        assert_eq!(
            [LocalCause::Stale, LocalCause::Borrowed, LocalCause::Disagrees, LocalCause::GenMoved].map(|cause| overlay_reason(0, None, Some(cause))),
            ["overlay_local_stale", "overlay_local_borrowed", "overlay_local_disagrees", "overlay_local_gen_moved"]
        );
        assert_eq!(overlay_reason(0, None, None), "overlay_local_unnamed");
        // Through the evaluator: a covered word, and a word the forward layer cannot answer for (this test
        // thread is not the walk's, so the probe says `here`). Both are unevaluated stages, none compared.
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let logged = Logged::of(&mut memory);
        let mut covered = family_memory();
        covered.forward.insert(0x30_0000 + 0xc4, Forward::Covered(0x5555));
        let mut unknown = family_memory();
        unknown.all_unknown = true;
        let mut window = Window::new();
        witness(&mut window, 1, &stage, &old, &logged, &mut covered);
        witness(&mut window, 1, &stage, &old, &logged, &mut unknown);
        assert_eq!((window.stages, window.words, window.unevaluated), (2, 0, 2));
        assert_eq!(window.reasons, [("overlay_covered", 1), ("overlay_unknown_here", 1)]);
    }

    #[test]
    fn each_local_entry_cause_is_named_by_the_call_that_refused() {
        // The walk's own thread with nothing held: no thread condition, so the local copy's cause names it.
        crate::gpu::forward::enable_here();
        let stage = family::stage();
        let mut control = family_memory();
        let old = old_block(&mut control);
        let logged = Logged::of(&mut control);
        let causes = [LocalCause::Stale, LocalCause::Borrowed, LocalCause::Disagrees, LocalCause::GenMoved];
        let mut window = Window::new();
        for cause in causes {
            let mut memory = family_memory();
            memory.all_unknown = true;
            memory.unknown_cause = Some(cause);
            witness(&mut window, 1, &stage, &old, &logged, &mut memory);
        }
        assert_eq!((window.stages, window.words, window.unevaluated), (4, 0, 4));
        assert_eq!(
            window.reasons,
            [("overlay_local_stale", 1), ("overlay_local_borrowed", 1), ("overlay_local_disagrees", 1), ("overlay_local_gen_moved", 1)]
        );
        // The cause is the refusing call's: a later answer that names none clears it.
        let mut memory = family_memory();
        let mut guest = FillGuest::new(logged.fill(), &mut memory, now);
        guest.cause = Some(LocalCause::Stale);
        assert!(matches!(guest.forwarded(0x30_0000, 0), PacketWord::Uncovered));
        assert_eq!(guest.cause, None);
    }

    #[test]
    fn a_fill_on_a_thread_that_records_ahead_is_refused_whole_before_any_credit() {
        let stage = family::stage();
        let mut memory = family_memory();
        let old = old_block(&mut memory);
        let logged = Logged::of(&mut memory);
        // The control: the same fill on an in-order thread evaluates and credits.
        let mut window = Window::new();
        witness_stage(&mut window, 1, "vs", &stage, ENTRY, false, &old, &mut FillGuest::new(logged.fill(), &mut memory, now));
        assert_eq!((window.unevaluated, window.differ), (0, 0));
        assert!(window.words > 0 && window.copied > 0 && window.equal > 0 && window.expected > 0);
        for (kind, reason) in [(RecordsAhead::Par, "par_fill_unordered"), (RecordsAhead::Core2, "core2_fill_unordered")] {
            // The stage is refused: it counts as a stage and a refusal and adds nothing else, even a fill whose
            // words would all have been equal (and one whose block differs).
            let mut wrong = old.clone();
            wrong[4] = !old[4];
            let mut window = Window::new();
            for block in [&old, &wrong] {
                let mut guest = FillGuest::new(logged.fill(), &mut memory, now);
                guest.ahead = Some(kind);
                witness_stage(&mut window, 1, "vs", &stage, ENTRY, false, block, &mut guest);
                assert!(!guest.moved && guest.bad.is_none());
            }
            assert_eq!(
                (window.stages, window.unevaluated, window.words, window.equal, window.differ, window.copied, window.derived_stages, window.moved, window.expected),
                (2, 2, 0, 0, 0, 0, 0, 0, 0)
            );
            assert_eq!(window.reasons, [(reason, 2)]);
            assert_eq!(window.rows(), format!("A7 SGPR_WITNESS stages=2 words=0 equal=0 differ=0 unevaluated=2 copied=0 derived_stages=0 moved_since_fill=0 expected_words=0\n\
                A7 SGPR_WITNESS_UNEVALUATED reason={reason} count=2\n"));
            // A layout that would refuse anyway is named by the thread first (decided before anything else).
            let mut window = Window::new();
            let mut guest = FillGuest::new(logged.fill(), &mut memory, now);
            guest.ahead = Some(kind);
            witness_stage(&mut window, 1, "vs", &stage, ENTRY, false, &old[..30], &mut guest);
            assert_eq!(window.reasons, [(reason, 1)]);
        }
    }

    #[test]
    fn the_records_ahead_marker_is_set_by_the_recording_thread_alone() {
        // This thread is in order; a spawned thread that marks itself is not, and the mark stays on it.
        assert_eq!(records_ahead_here(), None);
        std::thread::spawn(|| {
            assert_eq!(records_ahead_here(), None);
            crate::gpu::forward::mark_records_ahead(RecordsAhead::Core2);
            assert_eq!(records_ahead_here(), Some(RecordsAhead::Core2));
        }).join().unwrap();
        std::thread::spawn(|| {
            crate::gpu::forward::mark_records_ahead(RecordsAhead::Par);
            assert_eq!(records_ahead_here(), Some(RecordsAhead::Par));
        }).join().unwrap();
        assert_eq!(records_ahead_here(), None);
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
        assert_eq!(window.rows(), "A7 SGPR_WITNESS stages=1 words=0 equal=0 differ=0 unevaluated=0 copied=3 derived_stages=0 moved_since_fill=0 expected_words=0\n");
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
        let logged = Logged::of(&mut memory);
        let mut window = Window::new();
        // A wrong layout, an unreadable word (the guest changed), and a user count the record has no shape for.
        witness(&mut window, 1, &stage, &old[..30], &logged, &mut memory);
        memory.bytes.remove(&(0x30_0000 + 0xc0));
        witness(&mut window, 1, &stage, &old, &logged, &mut memory);
        witness(&mut window, 1, &stage, &old, &logged, &mut memory);
        let mut odd = stage.clone();
        odd.user_count = 5;
        witness(&mut window, 1, &odd, &old, &logged, &mut family_memory());
        assert_eq!((window.stages, window.words, window.equal, window.differ, window.unevaluated), (4, 0, 0, 0, 4));
        assert_eq!(window.rows(), "A7 SGPR_WITNESS stages=4 words=0 equal=0 differ=0 unevaluated=4 copied=0 derived_stages=0 moved_since_fill=0 expected_words=0\n\
            A7 SGPR_WITNESS_UNEVALUATED reason=layout count=1\n\
            A7 SGPR_WITNESS_UNEVALUATED reason=bind_read_table_outside count=2\n\
            A7 SGPR_WITNESS_UNEVALUATED reason=user_words count=1\n\
            A7 SGPR_WITNESS_READ prog=0000000000000001 stage=vs reason=bind_read_table_outside addr=0x3000c0 len=64\n\
            A7 SGPR_WITNESS_READ prog=0000000000000001 stage=vs reason=bind_read_table_outside addr=0x3000c0 len=64\n");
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
