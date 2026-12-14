//! Ownership evidence for the direct walk's packets (`native_pass::direct::bridge`): whether the draws this reader records
//! are exactly one walk's own draws.
//!
//! A walk closing on the game's CPU claims the command bytes it wrote (`Claim::span`), their stamp as it read them and each
//! member's draw identity (its A10 record base and the title's argument offset). In native mode the old core's submission
//! sealing never runs (`gpu::submit` hands the buffers to `native_frame::intake` first), so this ledger is the only join of a
//! walk to the packets the reader walks. At the first draw the reader reaches inside a claimed span it takes the claim (one
//! reader, once) and reads the whole span again: the same stamp, no flow, predication or other draw form inside it, and one
//! DRAW_INDEX_INDIRECT per member. Each draw it then reaches there must be the next one, with the member's offset and the
//! base the reader holds. The verdict is final at the end of the submission: `exact` or the first refusal by name.
//!
//! Indirect ownership: at the same entry the reader reads each claimed draw's argument record (the five dwords at the claim's
//! base and offset) through its own host, and reads it again as it reaches that draw. A record it cannot read, or one that
//! differs between the two reads, refuses the claim by name (`args_unreadable`, `args_changed`); an exact judgement keeps the
//! records it read (`Judged::args`). A draw matched while the reader's draw base may be stale (an undecoded SET_BASE) refuses
//! (`draw_base_unknown`).
//!
//! The reader records every draw itself: nothing is withheld, and `Ledger::release` refuses every walk
//! (`reader_records_walk`, `reader_recorded_walk` once judged). An `exact` verdict is association evidence only: it proves no
//! Vulkan work, GPU completion, transfer or presentation. Bounded: at most `CLAIMS` waiting claims (the oldest is evicted and
//! counted), `CLAIMS` judged claims, `SPAN_BYTES` a span and `CLAIM_DRAWS` draws a claim.
//!
//! Queue ownership: each claim gets a serial when it is filed (`Ledger::claim_serial`). The reader that takes it notes where it
//! stood on its own queue before the walk's first draw (`QueuePoint`: the queue, its native timeline slot and the newest batch
//! value recorded there, `Spine::recorded_through`), and the verdict is kept under that serial (`Ledger::judged`). Only that
//! serial reaches it: a judgement of another claim of the same title (another frame) never answers for this one.
//!
//! Queue ordering: a live reader (`Reader::attach_order`) also gives, at the same entry, the native ordering it stands on
//! (`OrderAt`: the live engine's arena its consumers record through and the spine its slot is on), kept with the judgement.
//! It is the ordering of exactly that queue at exactly that judgement; a reader with none (a replay, no live engine) keeps
//! none and nothing is assumed for it.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::super::effects::Host;
use super::super::live::LiveArena;
use super::super::submit::Spine;
use crate::hle::libs::agc_cmd::op;

pub(in crate::gpu) const CLAIMS: usize = 256;
pub(in crate::gpu) const SPAN_BYTES: u64 = 1 << 16;
pub(in crate::gpu) const CLAIM_DRAWS: usize = 1024;
/// Why the ledger does not give a walk's packets away: the reader records them.
pub(in crate::gpu) const READER_RECORDS: &str = "reader_records_walk";
/// Why the ledger does not give a judged walk's packets away: the reader recorded them already (a second recording draws twice).
pub(in crate::gpu) const READER_RECORDED: &str = "reader_recorded_walk";
/// A serial asked of the ledger that a reader has not reached yet.
pub(in crate::gpu) const CLAIM_UNREACHED: &str = "claim_unreached";
/// A serial the ledger holds nothing for (never filed, superseded, evicted, or its judgement evicted).
pub(in crate::gpu) const CLAIM_MISSING: &str = "claim_missing";
/// Verdict lines written to the log, at most (then one summary line every `SUMMARY_EVERY` verdicts).
const DETAIL_LINES: u64 = 32;
const SUMMARY_EVERY: u64 = 1024;

/// A walk's title words (section, descriptor, context, encoder, command buffer object).
pub(in crate::gpu) type Title = [u64; 5];

/// One member's draw as its walk read it: the A10 record base and the title's argument offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct DrawKey {
    pub base: u64,
    pub offset: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Claim {
    pub title: Title,
    /// The command bytes the walk wrote.
    pub span: Range<u64>,
    /// `stamp` of the span's words as the walk read them at its close.
    pub stamp: u64,
    /// In issue order.
    pub draws: Vec<DrawKey>,
}

/// Where the reader that took a claim stood on its queue before the walk's first draw: the reader's queue and, when the
/// reader is attached to the native timeline, its slot there and the newest batch value holding work recorded on that slot
/// (`Spine::recorded_through`). None: the reader has no timeline (the step 1 label path, a replay): no tick is made up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct QueuePoint {
    pub queue: u32,
    pub timeline: Option<(usize, u64)>,
}

/// The native ordering of the reader that took a claim, asked at the same entry as its `QueuePoint`: the live engine's arena
/// the reader's consumers record through and the spine whose slot `slot` the point's timeline was read from. Kept only when
/// `slot` is the point's timeline slot (`Tracker::draw_ordered`).
#[derive(Clone)]
pub(in crate::gpu) struct OrderAt {
    pub arena: Arc<LiveArena>,
    pub spine: Arc<Spine>,
    pub slot: usize,
}

/// The same engine objects, by identity, on the same slot.
impl PartialEq for OrderAt {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.arena, &other.arena) && Arc::ptr_eq(&self.spine, &other.spine) && self.slot == other.slot
    }
}

impl Eq for OrderAt {}

impl std::fmt::Debug for OrderAt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrderAt")
            .field("arena", &Arc::as_ptr(&self.arena))
            .field("spine", &Arc::as_ptr(&self.spine))
            .field("slot", &self.slot)
            .finish()
    }
}

/// One draw's indirect argument record as the reader read it: the five dwords DRAW_INDEX_INDIRECT consumes at
/// `base + offset` (the walk's A10 record, `direct::record::RECORD_BYTES` bytes).
pub(in crate::gpu) type Args = [u32; 5];
const ARGS_BYTES: u64 = 20;

/// A claim a reader reached and judged, kept under the claim's serial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Judged {
    pub title: Title,
    pub span: Range<u64>,
    pub point: QueuePoint,
    /// The ordering of the queue that judged it, from that reader at that entry. None: the reader had none.
    pub order: Option<OrderAt>,
    /// Ok: every one of the claim's draws, matched in order (their number). Err: the first refusal.
    pub verdict: Result<usize, Refusal>,
    /// The argument record of each draw as the reader read it at its entry and again as it reached the draw, in issue order
    /// (the same five dwords both times). Only an `exact` verdict keeps them; a refusal keeps none.
    pub args: Vec<Args>,
}

/// FNV-1a over the words' little-endian bytes.
pub(in crate::gpu) fn stamp(words: impl IntoIterator<Item = u32>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in words {
        for b in w.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Refusal {
    SpanUnreadable,
    SpanChanged,
    SpanHeader,
    SpanTruncated,
    SpanFlow,
    SpanDrawForm,
    SpanPredicated,
    DrawCount,
    DrawOrder,
    DrawSkipped,
    Repeated,
    DrawForm,
    DrawPredicated,
    DrawOffset,
    DrawBase,
    /// The reader's draw indirect base may have been changed by a SET_BASE it does not decode: it names no base to match.
    DrawBaseUnknown,
    /// A claimed draw's argument record is not readable at the base and offset the walk named.
    ArgsUnreadable,
    /// A claimed draw's argument record differs from the bytes the reader read at its entry into the claim.
    ArgsChanged,
}

impl Refusal {
    const ALL: [Refusal; 18] = [
        Refusal::SpanUnreadable, Refusal::SpanChanged, Refusal::SpanHeader, Refusal::SpanTruncated, Refusal::SpanFlow,
        Refusal::SpanDrawForm, Refusal::SpanPredicated, Refusal::DrawCount, Refusal::DrawOrder, Refusal::DrawSkipped,
        Refusal::Repeated, Refusal::DrawForm, Refusal::DrawPredicated, Refusal::DrawOffset, Refusal::DrawBase,
        Refusal::DrawBaseUnknown, Refusal::ArgsUnreadable, Refusal::ArgsChanged,
    ];

    pub(in crate::gpu) fn name(self) -> &'static str {
        match self {
            Refusal::SpanUnreadable => "span_unreadable",
            Refusal::SpanChanged => "span_changed",
            Refusal::SpanHeader => "span_header",
            Refusal::SpanTruncated => "span_truncated",
            Refusal::SpanFlow => "span_flow",
            Refusal::SpanDrawForm => "span_draw_form",
            Refusal::SpanPredicated => "span_predicated",
            Refusal::DrawCount => "draw_count",
            Refusal::DrawOrder => "draw_order",
            Refusal::DrawSkipped => "draw_skipped",
            Refusal::Repeated => "draw_repeated",
            Refusal::DrawForm => "draw_form",
            Refusal::DrawPredicated => "draw_predicated",
            Refusal::DrawOffset => "draw_offset",
            Refusal::DrawBase => "draw_base",
            Refusal::DrawBaseUnknown => "draw_base_unknown",
            Refusal::ArgsUnreadable => "args_unreadable",
            Refusal::ArgsChanged => "args_changed",
        }
    }
}

const CLAIMED: usize = 0;
const CLAIM_REFUSED: usize = 1;
const SUPERSEDED: usize = 2;
const EVICTED: usize = 3;
const EXACT: usize = 4;
const RELEASE_REFUSED: usize = 5;
/// Judgements dropped from the bounded record before any serial asked for them again (`judged` then gives `claim_missing`).
const JUDGED_EVICTED: usize = 6;
const REFUSED_BASE: usize = 7;
const COUNTS: usize = REFUSED_BASE + Refusal::ALL.len();

/// The claims no reader has reached yet, and the verdicts. Handling results only.
pub(in crate::gpu) struct Ledger {
    /// Waiting claims with their serials.
    pending: Mutex<VecDeque<(u64, Claim)>>,
    /// Judged claims with their serials, oldest first.
    judged: Mutex<VecDeque<(u64, Judged)>>,
    /// The last serial given (the first claim gets 1).
    serials: AtomicU64,
    waiting: AtomicU64,
    counts: [AtomicU64; COUNTS],
    verdicts: AtomicU64,
}

impl Default for Ledger {
    fn default() -> Self {
        Ledger {
            pending: Mutex::new(VecDeque::new()),
            judged: Mutex::new(VecDeque::new()),
            serials: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            counts: [const { AtomicU64::new(0) }; COUNTS],
            verdicts: AtomicU64::new(0),
        }
    }
}

static GLOBAL: OnceLock<Ledger> = OnceLock::new();

/// The process's ledger: walks claim into it, the live readers take from it.
pub(in crate::gpu) fn global() -> &'static Ledger {
    GLOBAL.get_or_init(Ledger::default)
}

/// The process's ledger once a walk has claimed (a live reader looks only then).
pub(in crate::gpu) fn installed() -> Option<&'static Ledger> {
    GLOBAL.get()
}

fn intersects(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

impl Ledger {
    fn add(&self, i: usize, n: u64) {
        self.counts[i].fetch_add(n, Relaxed);
    }

    #[cfg(test)]
    pub(in crate::gpu) fn count(&self, name: &str) -> u64 {
        let i = match name {
            "claimed" => CLAIMED,
            "claim_refused" => CLAIM_REFUSED,
            "superseded" => SUPERSEDED,
            "evicted_unseen" => EVICTED,
            "exact" => EXACT,
            "release_refused" => RELEASE_REFUSED,
            "judged_evicted" => JUDGED_EVICTED,
            _ => match Refusal::ALL.iter().position(|r| r.name() == name) {
                Some(r) => REFUSED_BASE + r,
                None => return 0,
            },
        };
        self.counts[i].load(Relaxed)
    }

    /// Takes a walk's claim. A waiting claim of the same title or of overlapping bytes was never reached by a reader and
    /// its bytes are being written again: it is dropped (`superseded`), so no two waiting claims share a packet.
    pub(in crate::gpu) fn claim(&self, claim: Claim) -> Result<(), &'static str> {
        self.claim_serial(claim).map(drop)
    }

    /// `claim`, giving the claim's serial: the one key its judgement is kept under (`judged`).
    pub(in crate::gpu) fn claim_serial(&self, claim: Claim) -> Result<u64, &'static str> {
        let refused = |why| {
            self.add(CLAIM_REFUSED, 1);
            Err(why)
        };
        let Some(bytes) = claim.span.end.checked_sub(claim.span.start).filter(|&n| n > 0) else { return refused("claim_span") };
        if (claim.span.start | bytes) & 3 != 0 {
            return refused("claim_span");
        }
        if bytes > SPAN_BYTES {
            return refused("claim_span_bound");
        }
        if claim.draws.is_empty() || claim.draws.len() > CLAIM_DRAWS {
            return refused("claim_draws");
        }
        let mut pending = self.pending.lock();
        let before = pending.len();
        pending.retain(|(_, old)| old.title != claim.title && !intersects(&old.span, &claim.span));
        self.add(SUPERSEDED, (before - pending.len()) as u64);
        if pending.len() >= CLAIMS {
            pending.pop_front();
            self.add(EVICTED, 1);
        }
        let serial = self.serials.fetch_add(1, Relaxed) + 1;
        pending.push_back((serial, claim));
        self.waiting.store(pending.len() as u64, Relaxed);
        self.add(CLAIMED, 1);
        Ok(serial)
    }

    /// The waiting claim whose span holds `at`, taken with its serial (no other reader can enter it).
    fn take_at(&self, at: u64) -> Option<(u64, Claim)> {
        if self.waiting.load(Relaxed) == 0 {
            return None;
        }
        let mut pending = self.pending.lock();
        let i = pending.iter().position(|(_, c)| c.span.contains(&at))?;
        let claim = pending.remove(i);
        self.waiting.store(pending.len() as u64, Relaxed);
        claim
    }

    /// Asked by the direct recorder for a walk's packets. The reader records every walk's packets itself, so this refuses:
    /// `reader_records_walk` while a claim of the title waits, `reader_recorded_walk` once one was judged, else
    /// `claim_missing` (never claimed, superseded or evicted).
    pub(in crate::gpu) fn release(&self, title: Title) -> Result<(), &'static str> {
        self.add(RELEASE_REFUSED, 1);
        if self.pending.lock().iter().any(|(_, c)| c.title == title) {
            Err(READER_RECORDS)
        } else if self.judged.lock().iter().any(|(_, j)| j.title == title) {
            Err(READER_RECORDED)
        } else {
            Err(CLAIM_MISSING)
        }
    }

    /// The judgement of the claim filed under `serial`: `claim_unreached` while it waits, `claim_missing` when the ledger
    /// holds nothing for it. Never another serial's, whatever its title.
    pub(in crate::gpu) fn judged(&self, serial: u64) -> Result<Judged, &'static str> {
        if let Some((_, j)) = self.judged.lock().iter().find(|(s, _)| *s == serial) {
            return Ok(j.clone());
        }
        if self.pending.lock().iter().any(|(s, _)| *s == serial) { Err(CLAIM_UNREACHED) } else { Err(CLAIM_MISSING) }
    }

    #[cfg(test)]
    fn verdict(&self, serial: u64, claim: &Claim, point: QueuePoint, verdict: Result<usize, Refusal>) {
        self.verdict_ordered(serial, claim, point, None, Vec::new(), verdict);
    }

    fn verdict_ordered(
        &self, serial: u64, claim: &Claim, point: QueuePoint, order: Option<OrderAt>, args: Vec<Args>, verdict: Result<usize, Refusal>,
    ) {
        let ordered = order.is_some();
        match verdict {
            Ok(_) => self.add(EXACT, 1),
            Err(r) => self.add(REFUSED_BASE + r as usize, 1),
        }
        {
            let mut judged = self.judged.lock();
            if judged.len() >= CLAIMS {
                judged.pop_front();
                self.add(JUDGED_EVICTED, 1);
            }
            judged.push_back((serial, Judged { title: claim.title, span: claim.span.clone(), point, order, verdict, args }));
        }
        let n = self.verdicts.fetch_add(1, Relaxed) + 1;
        if n <= DETAIL_LINES {
            let [section, descriptor, context, encoder, cb] = claim.title;
            let timeline = point.timeline.map_or_else(|| "none".to_string(), |(slot, through)| format!("{slot}@{through}"));
            crate::info!(
                "NFRAME OWNERSHIP_VERDICT n={n} verdict={} walk={section:#x}/{descriptor:#x}/{context:#x}/{encoder:#x}/{cb:#x} span={:#x}..{:#x} members={} queue={} timeline={timeline} order={}",
                verdict.map_or_else(|r| r.name(), |_| "exact"), claim.span.start, claim.span.end, claim.draws.len(), point.queue,
                if ordered { "live" } else { "none" },
            );
        }
        if n % SUMMARY_EVERY == 0 {
            crate::info!("{}", self.line());
        }
    }

    pub(in crate::gpu) fn line(&self) -> String {
        let c = |i: usize| self.counts[i].load(Relaxed);
        let refused: Vec<String> = Refusal::ALL
            .iter()
            .filter_map(|r| Some((r.name(), c(REFUSED_BASE + *r as usize))).filter(|&(_, n)| n > 0))
            .map(|(name, n)| format!("{name}={n}"))
            .collect();
        format!(
            "NFRAME OWNERSHIP claimed={} claim_refused={} superseded={} evicted_unseen={} exact={} release_refused={} judged_evicted={} refused=[{}]",
            c(CLAIMED), c(CLAIM_REFUSED), c(SUPERSEDED), c(EVICTED), c(EXACT), c(RELEASE_REFUSED), c(JUDGED_EVICTED), refused.join(","),
        )
    }
}

/// A draw the reader reached: its packet address, opcode, first payload word (DRAW_INDEX_INDIRECT's data offset), the
/// draw indirect base the reader holds and whether the packet is predicated under an active SET_PREDICATION.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu) struct Visit {
    pub at: u64,
    pub opcode: u32,
    pub offset: Option<u32>,
    pub base: u64,
    pub predicated: bool,
}

struct Entered {
    serial: u64,
    /// Where the reader stood on its queue when it took the claim, before the first draw of it went anywhere.
    point: QueuePoint,
    /// The ordering of that queue, asked at the same entry (on the point's own timeline slot only).
    order: Option<OrderAt>,
    claim: Claim,
    /// The span's DRAW_INDEX_INDIRECT packet addresses, as the reader read the span at entry.
    draws: Vec<u64>,
    /// Each claimed draw's argument record as the reader read it at entry, in issue order (`read_args`).
    args: Vec<Args>,
    next: usize,
    refusal: Option<Refusal>,
}

/// The argument record a claimed draw names (`key.base + key.offset`), read through the reader's own host. A base the walk
/// never read (0), an address that wraps or is not dword aligned, or one the host does not map for the whole record is
/// `args_unreadable`: nothing is read from unmapped memory and no zero stands for a missing record.
fn read_args(host: &dyn Host, key: DrawKey) -> Result<Args, Refusal> {
    let at = key.base.checked_add(u64::from(key.offset)).filter(|at| key.base != 0 && at & 3 == 0).ok_or(Refusal::ArgsUnreadable)?;
    if at.checked_add(ARGS_BYTES).is_none() || !host.mapped(at, ARGS_BYTES) {
        return Err(Refusal::ArgsUnreadable);
    }
    Ok(std::array::from_fn(|i| host.rd32(at + 4 * i as u64)))
}

impl Entered {
    /// The record of the draw just matched, read again as the reader reaches it: the bytes the consumer is about to take are
    /// the bytes the entry read. A draw's record rewritten in between is `args_changed` for the whole claim.
    fn args_hold(&self, host: &dyn Host) -> Result<(), Refusal> {
        let i = self.next - 1;
        if read_args(host, self.claim.draws[i])? == self.args[i] { Ok(()) } else { Err(Refusal::ArgsChanged) }
    }

    /// `check`, where `base_known` is false when the reader's draw indirect base may have been changed by a SET_BASE it did
    /// not decode (`Reader::bases_unknown` bit 0): no base is then matched (`draw_base_unknown`), stale or not.
    fn check_known(&mut self, v: &Visit, base_known: bool) -> Result<(), Refusal> {
        if !base_known {
            return match self.draws.get(self.next) {
                Some(&at) if at == v.at => Err(Refusal::DrawBaseUnknown),
                _ => self.check(v),
            };
        }
        self.check(v)
    }

    fn check(&mut self, v: &Visit) -> Result<(), Refusal> {
        match self.draws.get(self.next) {
            Some(&at) if at == v.at => {}
            _ if self.draws[..self.next].contains(&v.at) => return Err(Refusal::Repeated),
            _ if self.draws[self.next..].contains(&v.at) => return Err(Refusal::DrawSkipped),
            _ => return Err(Refusal::DrawOrder),
        }
        if v.opcode != op::DRAW_INDEX_INDIRECT {
            return Err(Refusal::DrawForm);
        }
        if v.predicated {
            return Err(Refusal::DrawPredicated);
        }
        let key = self.claim.draws[self.next];
        if v.offset != Some(key.offset) {
            return Err(Refusal::DrawOffset);
        }
        if v.base != key.base {
            return Err(Refusal::DrawBase);
        }
        self.next += 1;
        Ok(())
    }
}

/// The span's words as the reader reads them now, checked against the claim, and its draw packets.
fn prescan(host: &dyn Host, claim: &Claim) -> Result<(Vec<u64>, Vec<Args>), Refusal> {
    let start = claim.span.start;
    let bytes = claim.span.end - start;
    if !host.mapped(start, bytes) {
        return Err(Refusal::SpanUnreadable);
    }
    let n = bytes / 4;
    let words = match host.view(start, n) {
        Some(v) => v.to_vec(),
        None => (0..n).map(|i| host.rd32(start + 4 * i)).collect(),
    };
    if stamp(words.iter().copied()) != claim.stamp {
        return Err(Refusal::SpanChanged);
    }
    let mut draws = Vec::new();
    let mut i = 0usize;
    while i < words.len() {
        let h = words[i];
        let ext = super::header_extent(h).ok_or(Refusal::SpanHeader)? as usize;
        if i + ext > words.len() {
            return Err(Refusal::SpanTruncated);
        }
        if h >> 30 == 3 && !super::header_only_nop(h) {
            let opcode = (h >> 8) & 0xff;
            let payload = &words[i + 1..i + ext];
            let p = |k: u64| payload[k as usize];
            match opcode {
                op::DRAW_INDEX_INDIRECT if h & 1 != 0 => return Err(Refusal::SpanPredicated),
                op::DRAW_INDEX_INDIRECT => draws.push(start + 4 * i as u64),
                op::COND_EXEC | op::INDIRECT_BUFFER | op::REWIND | op::SET_PREDICATION => return Err(Refusal::SpanFlow),
                o if super::draw_or_dispatch(o) || super::private_draw(o, payload.len() as u64, &p) => {
                    return Err(Refusal::SpanDrawForm);
                }
                _ => {}
            }
        }
        i += ext;
    }
    if draws.len() != claim.draws.len() {
        return Err(Refusal::DrawCount);
    }
    let args = claim.draws.iter().map(|&key| read_args(host, key)).collect::<Result<Vec<_>, _>>()?;
    Ok((draws, args))
}

/// One reader's entered claims, until the end of its submission.
#[derive(Default)]
pub(in crate::gpu) struct Tracker {
    entered: Vec<Entered>,
}

impl Tracker {
    /// A draw the reader reached, before it goes to any consumer. True when it lies in a claimed span (a walk's packets); the
    /// reader still records it. `point` is asked once, when this draw is the reader's entry into a claim.
    #[cfg(test)]
    pub(in crate::gpu) fn draw(&mut self, ledger: &Ledger, host: &dyn Host, visit: Visit, point: &dyn Fn() -> QueuePoint) -> bool {
        self.draw_ordered(ledger, host, visit, point, &|| None)
    }

    /// `draw`, with the reader's native ordering asked at the same entry as `point` (`OrderAt`). An ordering whose slot is
    /// not the point's timeline slot, or one given with no timeline, is not kept: no judgement carries another queue's order.
    /// The reader's own entry is `draw_known`; this one takes the base as decoded.
    #[cfg(test)]
    pub(in crate::gpu) fn draw_ordered(
        &mut self, ledger: &Ledger, host: &dyn Host, visit: Visit, point: &dyn Fn() -> QueuePoint, order: &dyn Fn() -> Option<OrderAt>,
    ) -> bool {
        self.draw_known(ledger, host, visit, true, point, order)
    }

    /// `draw_ordered`, where `base_known` says whether the reader's draw indirect base (`visit.base`) is one it decoded: false
    /// when an undecoded SET_BASE may have changed it since (`Entered::check_known`). A draw that matches the claim's next one
    /// also has its argument record read again (`Entered::args_hold`), and the verdict of an exact claim keeps the records.
    pub(in crate::gpu) fn draw_known(
        &mut self, ledger: &Ledger, host: &dyn Host, visit: Visit, base_known: bool, point: &dyn Fn() -> QueuePoint,
        order: &dyn Fn() -> Option<OrderAt>,
    ) -> bool {
        let i = match self.entered.iter().position(|e| e.claim.span.contains(&visit.at)) {
            Some(i) => i,
            None => {
                let Some((serial, claim)) = ledger.take_at(visit.at) else { return false };
                let point = point();
                let order = order().filter(|o| point.timeline.is_some_and(|(slot, _)| slot == o.slot));
                let (draws, args, refusal) = match prescan(host, &claim) {
                    Ok((draws, args)) => (draws, args, None),
                    Err(r) => (Vec::new(), Vec::new(), Some(r)),
                };
                self.entered.push(Entered { serial, point, order, claim, draws, args, next: 0, refusal });
                self.entered.len() - 1
            }
        };
        let e = &mut self.entered[i];
        if e.refusal.is_none() {
            e.refusal = e.check_known(&visit, base_known).and_then(|()| e.args_hold(host)).err();
        }
        true
    }

    /// The submission ended: each entered claim's verdict.
    pub(in crate::gpu) fn end(&mut self, ledger: &Ledger) {
        for e in self.entered.drain(..) {
            let verdict = match e.refusal {
                Some(r) => Err(r),
                None if e.next != e.draws.len() => Err(Refusal::DrawSkipped),
                None => Ok(e.next),
            };
            let args = if verdict.is_ok() { e.args } else { Vec::new() };
            ledger.verdict_ordered(e.serial, &e.claim, e.point, e.order, args, verdict);
        }
    }
}

/// A live engine with no device for tests: the real `Spine` over a backend that completes nothing and the real `LiveArena`
/// over sparse memory with no windows. Nothing here is a production state.
#[cfg(test)]
pub(in crate::gpu) mod test_engine {
    use std::sync::Arc;
    use std::time::Duration;

    use ash::vk;

    use super::super::super::compute::GuestRange;
    use super::super::super::effects::SparseHost;
    use super::super::super::issue::seam::BufRef;
    use super::super::super::live::{LiveArena, Windows};
    use super::super::super::submit::{Backend, BackendError, Cfg, CmdId, Spine, SubmitItem};

    struct Idle;

    impl Backend for Idle {
        fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
            Ok(())
        }
        fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
            Ok(100)
        }
        fn wait_barrier(&self, _cmd: CmdId) {}
        fn submit(&self, _slot: usize, _items: &[SubmitItem]) -> Result<(), BackendError> {
            Ok(())
        }
        fn value(&self, _slot: usize) -> Result<u64, BackendError> {
            Ok(0)
        }
        fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
            Ok(())
        }
    }

    struct NoWindows;

    impl Windows for NoWindows {
        fn window(&self, _r: GuestRange) -> Result<BufRef, &'static str> {
            Err("test_no_window")
        }
        fn guest_of(&self, _buffer: vk::Buffer) -> Option<u64> {
            None
        }
    }

    /// The spine and the arena of one engine.
    pub(in crate::gpu) fn engine() -> (Arc<Spine>, Arc<LiveArena>) {
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(Arc::new(Idle), host.clone(), Cfg::default());
        let arena = Arc::new(LiveArena::new(host, Arc::new(NoWindows), spine.clone()));
        (spine, arena)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::super::effects::{LabelBook, SparseHost};
    use super::super::Reader;
    use super::*;

    const BASE: u64 = 0x4_0000_0000;
    const RECORDS: u64 = 0x5_0000_0000;
    const TITLE: Title = [1, 2, 3, 4, 5];

    fn header(opcode: u32, payload: u32) -> u32 {
        (3 << 30) | ((payload - 1) << 16) | (opcode << 8)
    }

    /// A NOP, a SET_CONTEXT_REG and one DRAW_INDEX_INDIRECT (data offset, base vertex, start instance, initiator) a member.
    fn stream(offsets: &[u32]) -> Vec<u32> {
        let mut w = vec![header(op::NOP, 1), 0, header(op::SET_CONTEXT_REG, 2), 0x10, 7];
        for &offset in offsets {
            w.extend([header(op::DRAW_INDEX_INDIRECT, 4), offset, 0, 0, 0]);
        }
        w
    }

    fn claim_of(words: &[u32], members: &[u32]) -> Claim {
        Claim {
            title: TITLE,
            span: BASE..BASE + 4 * words.len() as u64,
            stamp: stamp(words.iter().copied()),
            draws: members.iter().map(|&offset| DrawKey { base: RECORDS, offset }).collect(),
        }
    }

    /// The reader walks `words` as one submission with the ledger's claims installed; the draws it reached.
    fn run(ledger: &'static Ledger, words: &[u32], prepare: impl FnOnce(&SparseHost)) -> u64 {
        let host = Arc::new(SparseHost::new());
        host.put(BASE, words);
        prepare(&*host);
        let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host, Arc::new(LabelBook::default()));
        reader.owned = Some(ledger);
        reader.draw_indirect_base = RECORDS;
        reader.run_submission(&[(BASE, words.len() as u32)]);
        reader.counts.draws
    }

    fn fresh() -> &'static Ledger {
        Box::leak(Box::default())
    }

    #[test]
    fn a_walks_own_draws_at_the_reader_are_proven_exact_and_still_recorded_by_it() {
        let ledger = fresh();
        let words = stream(&[0, 20]);
        ledger.claim(claim_of(&words, &[0, 20])).unwrap();
        // The reader decodes both draws itself; the claim was taken and judged once.
        assert_eq!(run(ledger, &words, |_| {}), 2);
        assert_eq!((ledger.count("claimed"), ledger.count("exact")), (1, 1));
        assert_eq!(ledger.waiting.load(Relaxed), 0);
        // Taken: the same bytes walked again carry no claim (and no second verdict).
        assert_eq!(run(ledger, &words, |_| {}), 2);
        assert_eq!(ledger.count("exact"), 1);
    }

    #[test]
    fn changed_bytes_a_draw_more_another_offset_or_base_refuse_by_name() {
        let words = stream(&[0, 20]);
        // The CPU rewrote a word of the span after the walk read it.
        let ledger = fresh();
        ledger.claim(claim_of(&words, &[0, 20])).unwrap();
        run(ledger, &words, |host| host.put(BASE + 16, &[8]));
        assert_eq!((ledger.count("span_changed"), ledger.count("exact")), (1, 0));
        // The walk names one member and the span holds two draws.
        let ledger = fresh();
        ledger.claim(claim_of(&words, &[0])).unwrap();
        run(ledger, &words, |_| {});
        assert_eq!((ledger.count("draw_count"), ledger.count("exact")), (1, 0));
        // The second draw reads another record than the member's.
        let ledger = fresh();
        ledger.claim(claim_of(&words, &[0, 40])).unwrap();
        run(ledger, &words, |_| {});
        assert_eq!((ledger.count("draw_offset"), ledger.count("exact")), (1, 0));
        // The reader's base is not the walk's A10 record base.
        let ledger = fresh();
        let mut claim = claim_of(&words, &[0, 20]);
        claim.draws[0].base = RECORDS + 0x100;
        ledger.claim(claim).unwrap();
        run(ledger, &words, |_| {});
        assert_eq!((ledger.count("draw_base"), ledger.count("exact")), (1, 0));
    }

    #[test]
    fn flow_or_another_draw_form_inside_the_span_refuses_the_whole_claim() {
        let ledger = fresh();
        let mut words = stream(&[0]);
        words.extend([header(op::DRAW_INDEX_AUTO, 2), 3, 0]);
        ledger.claim(claim_of(&words, &[0])).unwrap();
        run(ledger, &words, |_| {});
        assert_eq!((ledger.count("span_draw_form"), ledger.count("exact")), (1, 0));
        let ledger = fresh();
        let mut words = stream(&[0]);
        words.extend([header(op::COND_EXEC, 4), 0, 0, 0, 0]);
        ledger.claim(claim_of(&words, &[0])).unwrap();
        run(ledger, &words, |_| {});
        assert_eq!((ledger.count("span_flow"), ledger.count("exact")), (1, 0));
    }

    #[test]
    fn overlapping_claims_supersede_and_the_ledger_stays_bounded() {
        let ledger = fresh();
        let words = stream(&[0]);
        ledger.claim(claim_of(&words, &[0])).unwrap();
        let mut again = claim_of(&words, &[0]);
        again.title = [9, 9, 9, 9, 9];
        ledger.claim(again).unwrap();
        assert_eq!((ledger.count("superseded"), ledger.waiting.load(Relaxed)), (1, 1));
        for i in 0..CLAIMS as u64 + 1 {
            let span = BASE + 0x100 * (i + 1)..BASE + 0x100 * (i + 1) + 20;
            ledger.claim(Claim { title: [i, 0, 0, 0, 7], span, stamp: 0, draws: vec![DrawKey { base: 0, offset: 0 }] }).unwrap();
        }
        assert_eq!(ledger.waiting.load(Relaxed), CLAIMS as u64);
        assert_eq!(ledger.count("evicted_unseen"), 2);
        let empty = Claim { title: TITLE, span: BASE..BASE, stamp: 0, draws: vec![DrawKey { base: 0, offset: 0 }] };
        assert_eq!(ledger.claim(empty), Err("claim_span"));
    }

    #[test]
    fn a_judgement_dropped_from_the_bound_is_counted_and_never_answers_again() {
        let ledger = fresh();
        let words = stream(&[0]);
        let point = QueuePoint { queue: crate::gpu::GFX, timeline: Some((0, 3)) };
        let claim = claim_of(&words, &[0]);
        // The bound holds every judgement: nothing evicted (control).
        for serial in 1..=CLAIMS as u64 {
            ledger.verdict(serial, &claim, point, Ok(1));
        }
        assert_eq!(ledger.count("judged_evicted"), 0);
        assert!(ledger.judged(1).is_ok());
        // One more drops the oldest by count, and its serial is missing, not another serial's verdict.
        ledger.verdict(CLAIMS as u64 + 1, &claim, point, Ok(1));
        assert_eq!(ledger.count("judged_evicted"), 1);
        assert_eq!(ledger.judged(1), Err(CLAIM_MISSING));
        assert_eq!(ledger.judged(CLAIMS as u64 + 1).map(|j| j.point), Ok(point));
        assert!(ledger.line().contains(" judged_evicted=1 "));
    }

    #[test]
    fn the_reader_never_releases_a_walk() {
        let ledger = fresh();
        let words = stream(&[0]);
        ledger.claim(claim_of(&words, &[0])).unwrap();
        assert_eq!(ledger.release(TITLE), Err(READER_RECORDS));
        assert_eq!(ledger.release([7, 7, 7, 7, 7]), Err("claim_missing"));
        assert_eq!(ledger.count("release_refused"), 2);
    }

    /// The walk's draws as the reader reaches them, through `Tracker` with the queue point `point`.
    fn track(ledger: &Ledger, words: &[u32], point: QueuePoint, asked: &std::cell::Cell<u32>) {
        let host = SparseHost::new();
        host.put(BASE, words);
        let mut tracker = Tracker::default();
        let ask = || {
            asked.set(asked.get() + 1);
            point
        };
        let mut i = 0;
        while i < words.len() {
            let h = words[i];
            let ext = super::super::header_extent(h).unwrap() as usize;
            if (h >> 8) & 0xff == op::DRAW_INDEX_INDIRECT {
                let visit = Visit { at: BASE + 4 * i as u64, opcode: op::DRAW_INDEX_INDIRECT, offset: Some(words[i + 1]), base: RECORDS, predicated: false };
                assert!(tracker.draw(ledger, &host, visit, &ask));
            }
            i += ext;
        }
        tracker.end(ledger);
    }

    #[test]
    fn the_queue_that_reached_a_claim_is_kept_under_its_serial_only() {
        let ledger = fresh();
        let words = stream(&[0, 20]);
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        assert_eq!(ledger.judged(serial), Err(CLAIM_UNREACHED));
        let asked = std::cell::Cell::new(0);
        let point = QueuePoint { queue: crate::gpu::GFX, timeline: Some((0, 41)) };
        track(ledger, &words, point, &asked);
        // Asked once, at the entry; the verdict names the queue, its slot and the batch recorded before the walk.
        assert_eq!(asked.get(), 1);
        let judged = ledger.judged(serial).unwrap();
        assert_eq!((judged.verdict, judged.point, judged.title), (Ok(2), point, TITLE));
        assert_eq!(ledger.release(TITLE), Err(READER_RECORDED));
        // The same title's next claim (another frame) is its own: unreached, and the first judgement never answers for it.
        let next = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        assert_ne!(next, serial);
        assert_eq!(ledger.judged(next), Err(CLAIM_UNREACHED));
        assert_eq!(ledger.judged(serial).unwrap().point, point);
        assert_eq!(ledger.judged(next + 1), Err(CLAIM_MISSING));
    }

    #[test]
    fn a_refused_claim_keeps_its_refusal_and_a_reader_without_a_timeline_names_no_tick() {
        // The walk named one member and the span holds two draws: judged, refused, with the queue that reached it.
        let ledger = fresh();
        let words = stream(&[0, 20]);
        let serial = ledger.claim_serial(claim_of(&words, &[0])).unwrap();
        let point = QueuePoint { queue: crate::gpu::GFX, timeline: Some((0, 9)) };
        track(ledger, &words, point, &std::cell::Cell::new(0));
        assert_eq!(ledger.judged(serial).unwrap().verdict, Err(Refusal::DrawCount));
        // A reader with no native timeline (no spine) judges exact but gives no slot and no batch value.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        assert_eq!(run(ledger, &words, |_| {}), 2);
        let judged = ledger.judged(serial).unwrap();
        assert_eq!((judged.verdict, judged.point), (Ok(2), QueuePoint { queue: crate::gpu::GFX, timeline: None }));
    }

    #[test]
    fn a_reader_without_a_ledger_judges_nothing() {
        let ledger = fresh();
        let words = stream(&[0]);
        ledger.claim(claim_of(&words, &[0])).unwrap();
        let host = Arc::new(SparseHost::new());
        host.put(BASE, &words);
        let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host, Arc::new(LabelBook::default()));
        reader.run_submission(&[(BASE, words.len() as u32)]);
        assert_eq!(reader.counts.draws, 1);
        assert_eq!((ledger.count("exact"), ledger.waiting.load(Relaxed)), (0, 1));
    }

    #[test]
    fn a_live_reader_keeps_its_own_queue_ordering_with_the_judgement() {
        let (spine, arena) = test_engine::engine();
        let ledger = fresh();
        let words = stream(&[0, 20]);
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        let host = Arc::new(SparseHost::new());
        host.put(BASE, &words);
        let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host, Arc::new(LabelBook::default()));
        reader.attach_spine(spine.clone());
        let slot = reader.spine.as_ref().map(|(_, slot)| *slot).expect("the gfx queue attaches");
        reader.attach_order(arena.clone());
        reader.owned = Some(ledger);
        reader.draw_indirect_base = RECORDS;
        reader.run_submission(&[(BASE, words.len() as u32)]);
        // The reader still recorded both draws; its judgement keeps this queue's own arena and spine on its own slot.
        assert_eq!(reader.counts.draws, 2);
        let judged = ledger.judged(serial).unwrap();
        assert_eq!((judged.verdict, judged.point.timeline.map(|(s, _)| s)), (Ok(2), Some(slot)));
        assert_eq!(judged.order, Some(OrderAt { arena, spine, slot }));
        assert_eq!(ledger.release(TITLE), Err(READER_RECORDED));
    }

    #[test]
    fn an_ordering_of_another_slot_without_a_timeline_or_not_given_is_never_kept() {
        let (spine, arena) = test_engine::engine();
        let words = stream(&[0]);
        let host = SparseHost::new();
        host.put(BASE, &words);
        let visit = Visit { at: BASE + 20, opcode: op::DRAW_INDEX_INDIRECT, offset: Some(0), base: RECORDS, predicated: false };
        let judge = |timeline: Option<(usize, u64)>, order: Option<OrderAt>| {
            let ledger = fresh();
            let serial = ledger.claim_serial(claim_of(&words, &[0])).unwrap();
            let point = QueuePoint { queue: crate::gpu::GFX, timeline };
            let mut tracker = Tracker::default();
            assert!(tracker.draw_ordered(ledger, &host, visit, &|| point, &|| order.clone()));
            tracker.end(ledger);
            ledger.judged(serial).unwrap()
        };
        let on = |slot| OrderAt { arena: arena.clone(), spine: spine.clone(), slot };
        // Control: the ordering of the point's own slot is kept.
        let kept = judge(Some((0, 4)), Some(on(0)));
        assert_eq!((kept.verdict, kept.order), (Ok(1), Some(on(0))));
        // Another slot than the point's timeline, no timeline at all, or a reader that gives none: no ordering.
        assert_eq!(judge(Some((0, 4)), Some(on(1))).order, None);
        assert_eq!(judge(None, Some(on(0))).order, None);
        assert_eq!(judge(Some((0, 4)), None).order, None);
        // The plain entry gives none either.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0])).unwrap();
        track(ledger, &words, QueuePoint { queue: crate::gpu::GFX, timeline: Some((0, 4)) }, &std::cell::Cell::new(0));
        assert_eq!(ledger.judged(serial).unwrap().order, None);
    }

    const GFX_POINT: QueuePoint = QueuePoint { queue: crate::gpu::GFX, timeline: None };

    /// The draws of `words` reached one by one through a `Tracker` on `host`; `between` runs after draw `i` is reached.
    fn reach_with(ledger: &Ledger, host: &SparseHost, words: &[u32], base_known: bool, between: impl Fn(usize)) {
        let mut tracker = Tracker::default();
        let (mut i, mut n) = (0, 0);
        while i < words.len() {
            let h = words[i];
            let ext = super::super::header_extent(h).unwrap() as usize;
            if (h >> 8) & 0xff == op::DRAW_INDEX_INDIRECT {
                let visit = Visit { at: BASE + 4 * i as u64, opcode: op::DRAW_INDEX_INDIRECT, offset: Some(words[i + 1]), base: RECORDS, predicated: false };
                assert!(tracker.draw_known(ledger, host, visit, base_known, &|| GFX_POINT, &|| None));
                between(n);
                n += 1;
            }
            i += ext;
        }
        tracker.end(ledger);
    }

    #[test]
    fn the_argument_records_the_reader_read_are_kept_with_an_exact_judgement() {
        let ledger = fresh();
        let words = stream(&[0, 20]);
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        assert_eq!(run(ledger, &words, |host| {
            host.put(RECORDS, &[3, 1, 0, 0, 0]);
            host.put(RECORDS + 20, &[6, 2, 9, 0, 1]);
        }), 2);
        let judged = ledger.judged(serial).unwrap();
        assert_eq!((judged.verdict, judged.args), (Ok(2), vec![[3, 1, 0, 0, 0], [6, 2, 9, 0, 1]]));
        // A refused claim keeps no records.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0])).unwrap();
        run(ledger, &words, |host| host.put(RECORDS, &[3, 1, 0, 0, 0]));
        let judged = ledger.judged(serial).unwrap();
        assert_eq!((judged.verdict, judged.args), (Err(Refusal::DrawCount), Vec::new()));
    }

    #[test]
    fn a_record_the_host_does_not_map_or_the_walk_never_named_refuses_and_reads_nothing() {
        let words = stream(&[0, 20]);
        // The records lie past the mapped range: the span is readable, the records are not.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        run(ledger, &words, |host| host.set_limits(u64::MAX, RECORDS));
        assert_eq!(ledger.judged(serial).unwrap().verdict, Err(Refusal::ArgsUnreadable));
        assert_eq!((ledger.count("args_unreadable"), ledger.count("exact")), (1, 0));
        // The second record is the one cut off by the mapped end.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        run(ledger, &words, |host| host.set_limits(u64::MAX, RECORDS + 24));
        assert_eq!(ledger.judged(serial).unwrap().verdict, Err(Refusal::ArgsUnreadable));
        // A base of 0 is no base; a misaligned or wrapping address names no record either.
        for base in [0, RECORDS + 2, u64::MAX - 7] {
            let ledger = fresh();
            let mut claim = claim_of(&words, &[0, 20]);
            claim.draws[0].base = base;
            let serial = ledger.claim_serial(claim).unwrap();
            run(ledger, &words, |_| {});
            assert_eq!(ledger.judged(serial).unwrap().verdict, Err(Refusal::ArgsUnreadable), "base {base:#x}");
        }
        // Control: the same claim over mapped records is exact.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        run(ledger, &words, |host| host.set_limits(u64::MAX, RECORDS + 40));
        assert_eq!(ledger.judged(serial).unwrap().verdict, Ok(2));
    }

    #[test]
    fn a_record_rewritten_before_the_reader_reaches_its_draw_refuses_the_claim() {
        let words = stream(&[0, 20]);
        let host = SparseHost::new();
        host.put(BASE, &words);
        host.put(RECORDS, &[3, 1, 0, 0, 0]);
        host.put(RECORDS + 20, &[6, 2, 9, 0, 1]);
        // Control: nothing rewritten.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        reach_with(ledger, &host, &words, true, |_| {});
        assert_eq!(ledger.judged(serial).unwrap().verdict, Ok(2));
        // The second record changes after the entry read it and before its draw is reached.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        reach_with(ledger, &host, &words, true, |n| if n == 0 { host.put(RECORDS + 20, &[6, 2, 9, 0, 2]) });
        let judged = ledger.judged(serial).unwrap();
        assert_eq!((judged.verdict, judged.args), (Err(Refusal::ArgsChanged), Vec::new()));
        assert_eq!((ledger.count("args_changed"), ledger.count("exact")), (1, 0));
    }

    #[test]
    fn a_draw_base_an_undecoded_set_base_may_have_changed_is_never_matched() {
        let words = stream(&[0, 20]);
        let host = SparseHost::new();
        host.put(BASE, &words);
        // Control: the base the reader decoded matches.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        reach_with(ledger, &host, &words, true, |_| {});
        assert_eq!(ledger.judged(serial).unwrap().verdict, Ok(2));
        // The same bytes, with the base possibly stale: the value would match, and is not taken for the walk's.
        let ledger = fresh();
        let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
        reach_with(ledger, &host, &words, false, |_| {});
        assert_eq!(ledger.judged(serial).unwrap().verdict, Err(Refusal::DrawBaseUnknown));
        assert_eq!(ledger.count("draw_base_unknown"), 1);
        // Through the reader: bit 0 of `bases_unknown` is the graphics base, bit 1 only the dispatch base.
        let judge = |unknown: u8| {
            let ledger = fresh();
            let serial = ledger.claim_serial(claim_of(&words, &[0, 20])).unwrap();
            let host = Arc::new(SparseHost::new());
            host.put(BASE, &words);
            let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host, Arc::new(LabelBook::default()));
            reader.owned = Some(ledger);
            reader.draw_indirect_base = RECORDS;
            reader.bases_unknown = unknown;
            reader.run_submission(&[(BASE, words.len() as u32)]);
            ledger.judged(serial).unwrap().verdict
        };
        assert_eq!(judge(1), Err(Refusal::DrawBaseUnknown));
        assert_eq!(judge(3), Err(Refusal::DrawBaseUnknown));
        assert_eq!(judge(2), Ok(2));
        assert_eq!(judge(0), Ok(2));
    }
}
