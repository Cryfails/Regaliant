//! The production call path of UE's record checks: the guest-submit fold (`stamp::prepare` and `stamp::apply`,
//! where SW's `fold_entry` runs) hands each graphics submission to UE's `Submission`, in the same order SW folds it.
//!
//! `prepare` runs on the submit thread beside SW's own prepare: one `Shared` over the registry's records (SW's
//! `live_records`), one bounded `Submission::prepare`. `apply` runs in the ordered section, before SW folds the
//! entries: UE's bind decides each entry, and an entry UE refuses is refused in SW's fold by UE's name (so the
//! walk of that entry carries the refusal into every lookup, admission, PW lookup and final credit). An entry UE
//! bound keeps a `Bound` in its walk: every use asks UE again (`SubmissionRecord::check_use_at`), so a later
//! history loss, unknown write or withdrawn pass refuses a success the walk cached.
//!
//! The outer proofs here are the fold's own: the seal (the position the ordered fold witnessed, the lifetime and
//! first use the record holds), no guest-write evidence, and receipt completeness only for an entry SW's fold
//! accepted. The game-order edge between entries is never the host's own apply order: it comes only from the
//! submit owner's game receipt (`serial`: the words of the title's submit call, in array order, and the call chain of
//! its producer) or a proven sync edge (`game_edge`), and with neither the seal is refused by name (`ue_serial_*`).
//! Everything else is the record's (`Shared`).
//!
//! With the stamp off nothing here runs: `prepare` is not reached (`stamp::prepare` returns first) and `Ue::Off`
//! answers every question without a load. UE only sees graphics submissions: its records are graphics passes, and
//! a compute submission has no record to prove its writes, which SW's compute fold already keeps.

use super::record::key_of;
use super::*;
use crate::gpu::native_pass::packet::depth_pass as dp;

/// The entries of one submission UE binds.
pub(in crate::gpu::native_pass::clip::stamp) const ENTRIES: usize = ENTRIES_MAX;

/// What UE decided for one submission, kept in `stamp::Prepared` from prepare to apply.
#[derive(Default)]
pub(in crate::gpu::native_pass::clip::stamp) enum Ue {
    /// No UE for this submission (stamp off, a compute queue, a fixture, the legacy path).
    #[default]
    Off,
    /// UE could not even start (the epoch moved, the handle was contended): every entry is refused by this.
    Refused(Refusal),
    Run(Box<Run>),
}

pub(in crate::gpu::native_pass::clip::stamp) struct Run {
    submission: Submission,
    /// The registry's records at prepare, the one snapshot of the submit (apply takes its own sequence's).
    records: Vec<Arc<dp::Record>>,
    /// The registry record of each entry UE bound, taken at apply.
    passes: [Option<Arc<dp::Record>>; ENTRIES_MAX],
    applied: bool,
    /// The game's receipt of the submit call (or what refused it), built at prepare.
    built: serial::Built,
}

/// What a walk keeps of UE's bind: the submission's record and the pass's own record.
pub(in crate::gpu::native_pass::clip::stamp) struct Bound {
    record: Arc<SubmissionRecord>,
    pass: Arc<dp::Record>,
    ordinal: u32,
}

/// The proofs of a use after the bind: only the record's checks are asked, never the seal.
struct Unsealed;

impl Proofs for Unsealed {}

/// The ordered fold's own proofs (`seal`, `guest_write`, `receipts_complete`).
struct Outer<'a> {
    /// The records of this submission (the sequence the seal is asked for), no other.
    records: &'a [&'a dp::Record],
    /// Entries SW's fold accepted: only those have complete receipts.
    sw_ok: u32,
    /// The writes of the entries whose pass has no record yet, walked from their sealed words (SW's shadow), with
    /// whether they hold a draw. None: nothing is proven about the entry's writes.
    missing: &'a [Option<(&'a [Range<u64>], bool)>],
    /// The game's receipt of this submit call, and the graphics queue's tail before this submission (`serial`).
    built: &'a serial::Built,
    tail: serial::Tail,
}

impl Proofs for Outer<'_> {
    fn seal(&self, occurrence: Occurrence, sequence: u64) -> Verdict<Sealed> {
        if occurrence.queue != crate::gpu::GFX {
            return Err(Cause::Identity.into());
        }
        let mut found = None;
        for &record in self.records {
            let accepted = record.accepted();
            if accepted.epoch == occurrence.epoch
                && accepted.queue == occurrence.queue
                && accepted.entry == occurrence.ordinal
                && accepted.submission == sequence
                && found.replace(record).is_some()
            {
                return Err(Cause::Identity.into());
            }
        }
        let record = found.ok_or(Cause::Snapshot)?;
        // The record belongs to this submission (it was picked by that), and its root is the buffer this entry runs.
        let root = record.lifetimes().first().ok_or(Cause::Identity)?;
        let lifetime = key_of(root);
        let offset = occurrence.base.checked_sub(lifetime.begin).ok_or(Cause::Identity)?;
        let offset_words = u32::try_from(offset / 4).map_err(|_| Cause::Identity)?;
        let position = Position { queue: occurrence.queue, submission: sequence, ordinal: occurrence.ordinal };
        let predecessor = game_edge(self.built, self.tail, position)?;
        Ok(Sealed {
            occurrence,
            position,
            predecessor,
            lifetime,
            offset_words,
            accepted_use: if root.first_use == record.accepted() { AcceptedUse::First } else { AcceptedUse::Repeat },
        })
    }

    fn sealed_writes(&self, occurrence: Occurrence) -> Option<(&[Range<u64>], bool)> {
        self.missing.get(occurrence.ordinal as usize).copied().flatten()
    }

    fn receipts_complete(&self, call: Call) -> Verdict<()> {
        let ordinal = call.occurrence.ordinal;
        if ordinal < u32::BITS && self.sw_ok >> ordinal & 1 == 1 { Ok(()) } else { Err(Cause::History.into()) }
    }
}

/// The game-order edge of an entry: the submit call's game receipt (`serial`), compared with the entry the queue ran
/// before it. The host's own apply order is not one (UE would compare it with its own copy of that order): a call with
/// no receipt, or whose edge does not name the queue's last entry, is refused by name (`ue_serial_*`, `SequenceGap`).
pub(in crate::gpu::native_pass::clip::stamp) fn game_edge(
    built: &serial::Built, tail: serial::Tail, position: Position,
) -> Verdict<Predecessor> {
    #[cfg(test)]
    if EDGE_ON.get() {
        return Ok(EDGE_LAST.replace(Some(position)).map_or(Predecessor::Start, Predecessor::GameSerial));
    }
    serial::edge(built, tail, position)
}

#[cfg(test)]
thread_local! {
    static EDGE_ON: Cell<bool> = const { Cell::new(false) };
    static EDGE_LAST: Cell<Option<Position>> = const { Cell::new(None) };
}

/// Tests: a stand-in for the submit owner's sealed game receipts, chaining the entries sealed after it was turned on.
#[cfg(test)]
pub(in crate::gpu::native_pass::clip::stamp) fn edge_seam(on: bool) {
    EDGE_ON.set(on);
    EDGE_LAST.set(None);
}

/// One more than the last submission UE applied (0: none). Only a hint for `prepare`.
static APPLIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tests: the last submission UE applied.
#[cfg(test)]
pub(in crate::gpu::native_pass::clip::stamp) fn applied_seam(sequence: u64) {
    APPLIED.store(sequence + 1, Relaxed);
}

/// The records `prepare` shows UE. A record fits this submission only when its root is the buffer that its entry
/// index has here (a record built over another buffer cannot be this entry's, and UE would refuse it as `Unbound`).
/// The sequence of the submission is only assigned after the prepare, under the queue's lock, so of the records that
/// fit, those of the first submission after the last one UE applied are kept: the hint for buffers the title reuses.
/// The bind at apply takes only the records of its own sequence, so a wrong guess refuses the entry and never
/// proves it. With no record after the last applied sequence, every record that fits is shown (as before).
pub(in crate::gpu::native_pass::clip::stamp) fn candidates<'a>(records: &'a [Arc<dp::Record>], epoch: u64, buffers: &[(u64, u32)], count: usize) -> Vec<&'a dp::Record> {
    let fits = |record: &dp::Record| {
        let accepted = record.accepted();
        let entry = accepted.entry as usize;
        accepted.epoch == epoch
            && accepted.queue == crate::gpu::GFX
            && entry < count
            && buffers.get(entry).is_some_and(|&(base, words)| {
                let occurrence = Occurrence { epoch, queue: accepted.queue, original: accepted.entry, ordinal: accepted.entry, base, words };
                record.lifetimes().first().is_some_and(|root| occurrence.span().is_ok_and(|span| span == root.accepted))
            })
    };
    let last = APPLIED.load(Relaxed).checked_sub(1);
    let next = records.iter().filter(|record| fits(record)).map(|record| record.accepted().submission)
        .filter(|&submission| last.is_none_or(|last| submission > last)).min();
    records.iter().filter(|record| fits(record) && next.is_none_or(|sequence| record.accepted().submission == sequence))
        .map(|record| &**record).collect()
}

/// The armed UE of the epoch, without waiting. Contention is UE's own refusal.
fn armed(epoch: u64) -> Result<Arc<Armed>, Refusal> {
    let Some(current) = CURRENT.try_read() else {
        sw::unknown_writes(epoch);
        return Err(Cause::Contended.into());
    };
    current.as_ref().filter(|armed| armed.epoch == epoch).cloned().ok_or(StampRefusal::Unapplied.into())
}

/// The submit thread, beside SW's prepare. `count` entries were prepared (a budget suffix leaves the rest to SW).
pub(in crate::gpu::native_pass::clip::stamp) fn prepare(
    epoch: u64, queue: u32, buffers: &[(u64, u32)], count: usize, built: Option<serial::Built>,
) -> Ue {
    if queue != crate::gpu::GFX {
        return Ue::Off;
    }
    #[cfg(test)]
    if sw::fixture::active() {
        return Ue::Off;
    }
    let armed = match armed(epoch) {
        Ok(armed) => armed,
        Err(reason) => return Ue::Refused(reason),
    };
    let records = sw::live_records(epoch);
    let refs = candidates(&records, epoch, buffers, count);
    // No seal is asked at prepare (the sequence is not assigned yet): the tail here is the one that refuses all.
    let built = built.unwrap_or(Err(serial::Unproved::Unread));
    let outer = Outer { records: &refs, sw_ok: 0, missing: &[], built: &built, tail: serial::Tail::UNKNOWN };
    let shared = Shared::new(&refs, &outer);
    let occurrence = |index: usize| {
        let (base, words) = buffers[index];
        Occurrence { epoch, queue, original: index as u32, ordinal: index as u32, base, words }
    };
    match Submission::prepare_from(&armed, count.min(buffers.len()), |index| Entry::indexed(occurrence(index)), &shared) {
        Some(submission) => Ue::Run(Box::new(Run { submission, records, passes: Default::default(), applied: false, built })),
        None => Ue::Refused(StampRefusal::Unapplied.into()),
    }
}

/// The ordered section, before SW folds the entries. `sw_ok` has a bit for each entry SW's prepare accepted. The
/// walks are listed within UE's visit cap, so an oversized batch is refused by UE's budget. The records are the
/// prepare's snapshot, taken down to this sequence's own: an older record of the same entry index that its owner has
/// not retired is not this submission's.
pub(in crate::gpu::native_pass::clip::stamp) fn apply(
    ue: &RefCell<Ue>, epoch: u64, sequence: u64, sw_ok: u32, missing: &[Option<(&[Range<u64>], bool)>], walks: Walks,
    tail: serial::Tail,
) {
    let mut ue = ue.borrow_mut();
    let Ue::Run(run) = &mut *ue else {
        return;
    };
    let Run { submission, records, passes, applied, built } = &mut **run;
    if *applied {
        return;
    }
    let mut list = Vec::new();
    walks(&mut |ordinal, span, _| {
        if list.len() <= VISITS_MAX {
            list.push(Walk { ordinal, begin: span.start, end: span.end });
        }
    });
    let refs: Vec<&dp::Record> = records.iter()
        .filter(|record| record.accepted().submission == sequence).map(|record| &**record).collect();
    let outer = Outer { records: &refs, sw_ok, missing, built, tail };
    let shared = Shared::new(&refs, &outer);
    submission.apply(sequence, &list, &shared);
    *passes = passes_of(records, epoch, sequence);
    *applied = true;
    APPLIED.store(sequence.saturating_add(1), Relaxed);
}

/// The record of each entry of the submission, when there is exactly one. Two records for an entry are ambiguous:
/// neither is kept (and the bind refused the entry).
pub(in crate::gpu::native_pass::clip::stamp) fn passes_of(
    records: &[Arc<dp::Record>], epoch: u64, sequence: u64,
) -> [Option<Arc<dp::Record>>; ENTRIES_MAX] {
    let mut passes: [Option<Arc<dp::Record>>; ENTRIES_MAX] = Default::default();
    let mut seen = [0u8; ENTRIES_MAX];
    for record in records {
        let accepted = record.accepted();
        if accepted.epoch == epoch && accepted.queue == crate::gpu::GFX && accepted.submission == sequence {
            let entry = accepted.entry as usize;
            if let (Some(slot), Some(count)) = (passes.get_mut(entry), seen.get_mut(entry)) {
                *count = count.saturating_add(1);
                *slot = (*count == 1).then(|| Arc::clone(record));
            }
        }
    }
    passes
}

impl Ue {
    /// The last entry of the submit call that the game receipt names, with its accepted ordinal: what the graphics
    /// queue's tail becomes once this submission applies. `None`: no receipt (off, refused, or unread words).
    pub(in crate::gpu::native_pass::clip::stamp) fn last_game(&self) -> Option<(u32, serial::GameId)> {
        match self {
            Ue::Run(run) => run.built.as_ref().ok().and_then(serial::Receipt::last),
            Ue::Off | Ue::Refused(_) => None,
        }
    }

    /// The refusal UE gave this entry, once UE has decided. `None`: UE has not decided (off, or before apply).
    pub(in crate::gpu::native_pass::clip::stamp) fn refusal(&self, ordinal: u32) -> Option<StampRefusal> {
        match self {
            Ue::Off => None,
            Ue::Refused(reason) => Some(reason.stamp()),
            Ue::Run(run) => run.refusal(ordinal),
        }
    }

    /// The handle a bound entry's walk keeps for its uses.
    pub(in crate::gpu::native_pass::clip::stamp) fn bound(&self, ordinal: u32) -> Option<Bound> {
        let Ue::Run(run) = self else {
            return None;
        };
        if !run.applied || run.refusal(ordinal).is_some() {
            return None;
        }
        Some(Bound {
            record: Arc::clone(&run.submission.record),
            pass: Arc::clone(run.passes.get(ordinal as usize)?.as_ref()?),
            ordinal,
        })
    }
}

impl Run {
    fn refusal(&self, ordinal: u32) -> Option<StampRefusal> {
        if !self.applied {
            return None;
        }
        match self.submission.record.entry_state(ordinal) {
            Err(reason) => Some(reason.stamp()),
            // Bound, with no single record behind it: nothing proves it.
            Ok(_) if self.passes.get(ordinal as usize).is_none_or(Option::is_none) => Some(StampRefusal::UnmappedEntry),
            Ok(_) => None,
        }
    }
}

impl Bound {
    /// A use of the entry. `draw` is the packet address of the draw; with none, the checks that need no draw.
    /// Every execution site of the address must pass.
    pub(in crate::gpu::native_pass::clip::stamp) fn check(&self, draw: Option<u64>, stage: Use) -> Result<(), StampRefusal> {
        let records = [&*self.pass];
        let shared = Shared::new(&records, &Unsealed);
        let verdict = match draw {
            None => self.record.check_entry(self.ordinal, &shared),
            Some(address) => self.sites(address, |site| self.record.check_use_at(self.ordinal, site, stage, &shared)),
        };
        verdict.map_err(Refusal::stamp)
    }

    fn sites(&self, address: u64, mut check: impl FnMut(Site) -> Verdict<()>) -> Verdict<()> {
        let mut found = false;
        for command in self.pass.commands() {
            if command.at.packet != address || command.issued.is_none() {
                continue;
            }
            let mut path = [0; MAX_DEPTH as usize];
            path.copy_from_slice(&command.at.callers[..MAX_DEPTH as usize]);
            check(Site { address, depth: usize::from(command.at.depth), path })?;
            found = true;
        }
        if found { Ok(()) } else { Err(Cause::Identity.into()) }
    }
}

#[cfg(test)]
impl Ue {
    /// Tests: what UE decided for an entry, with the cause.
    pub(in crate::gpu::native_pass::clip::stamp) fn why(&self, ordinal: u32) -> String {
        match self {
            Ue::Run(run) => format!("{:?}", run.submission.record.entry_state(ordinal).map(|_| ())),
            Ue::Refused(reason) => format!("refused {reason:?}"),
            Ue::Off => "off".into(),
        }
    }
}
