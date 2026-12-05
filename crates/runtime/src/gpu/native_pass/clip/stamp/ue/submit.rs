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
//! The outer proofs here are the fold's own: the seal (position and game order the ordered fold witnessed, the
//! lifetime and first use the record holds), no guest-write evidence, and receipt completeness only for an
//! entry SW's fold accepted. Everything else is the record's (`Shared`).
//!
//! With the stamp off nothing here runs: `prepare` is not reached (`stamp::prepare` returns first) and `Ue::Off`
//! answers every question without a load. UE only sees graphics submissions: its records are graphics passes, and
//! a compute submission has no record to prove its writes, which SW's compute fold already keeps.

use super::record::key_of;
use super::*;
use crate::gpu::native_pass::packet::depth_pass as dp;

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
    /// The registry record of each entry UE bound, taken at apply.
    passes: [Option<Arc<dp::Record>>; ENTRIES_MAX],
    applied: bool,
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
    records: &'a [&'a dp::Record],
    /// Entries SW's fold accepted: only those have complete receipts.
    sw_ok: u32,
    /// The position of the last entry this fold sealed: the next one follows it in game order.
    last: Cell<Option<Position>>,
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
                && found.replace(record).is_some()
            {
                return Err(Cause::Identity.into());
            }
        }
        let record = found.ok_or(Cause::Snapshot)?;
        // The record belongs to this submission, and its root is the buffer this entry runs.
        if record.accepted().submission != sequence {
            return Err(Cause::Identity.into());
        }
        let root = record.lifetimes().first().ok_or(Cause::Identity)?;
        let lifetime = key_of(root);
        let offset = occurrence.base.checked_sub(lifetime.begin).ok_or(Cause::Identity)?;
        let offset_words = u32::try_from(offset / 4).map_err(|_| Cause::Identity)?;
        let position = Position { queue: occurrence.queue, submission: sequence, ordinal: occurrence.ordinal };
        let predecessor = self.last.get().map_or(Predecessor::Start, Predecessor::GameSerial);
        self.last.set(Some(position));
        Ok(Sealed {
            occurrence,
            position,
            predecessor,
            lifetime,
            offset_words,
            accepted_use: if root.first_use == record.accepted() { AcceptedUse::First } else { AcceptedUse::Repeat },
        })
    }

    fn receipts_complete(&self, call: Call) -> Verdict<()> {
        let ordinal = call.occurrence.ordinal;
        if ordinal < u32::BITS && self.sw_ok >> ordinal & 1 == 1 { Ok(()) } else { Err(Cause::History.into()) }
    }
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
pub(in crate::gpu::native_pass::clip::stamp) fn prepare(epoch: u64, queue: u32, buffers: &[(u64, u32)], count: usize) -> Ue {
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
    let refs: Vec<&dp::Record> = records.iter().map(|record| &**record).collect();
    let outer = Outer { records: &refs, sw_ok: 0, last: Cell::new(None) };
    let shared = Shared::new(&refs, &outer);
    let occurrence = |index: usize| {
        let (base, words) = buffers[index];
        Occurrence { epoch, queue, original: index as u32, ordinal: index as u32, base, words }
    };
    match Submission::prepare_from(&armed, count.min(buffers.len()), |index| Entry::indexed(occurrence(index)), &shared) {
        Some(submission) => Ue::Run(Box::new(Run { submission, passes: Default::default(), applied: false })),
        None => Ue::Refused(StampRefusal::Unapplied.into()),
    }
}

/// The ordered section, before SW folds the entries. `sw_ok` has a bit for each entry SW's prepare accepted;
/// `previous` is the fold's memory of the last entry sealed. The walks are listed within UE's visit cap, so an
/// oversized batch is refused by UE's budget.
pub(in crate::gpu::native_pass::clip::stamp) fn apply(
    ue: &RefCell<Ue>, epoch: u64, sequence: u64, sw_ok: u32, previous: &mut Option<Position>, walks: Walks,
) {
    let mut ue = ue.borrow_mut();
    let Ue::Run(run) = &mut *ue else {
        return;
    };
    if run.applied {
        return;
    }
    let mut list = Vec::new();
    walks(&mut |ordinal, span, _| {
        if list.len() <= VISITS_MAX {
            list.push(Walk { ordinal, begin: span.start, end: span.end });
        }
    });
    let records = sw::live_records(epoch);
    let refs: Vec<&dp::Record> = records.iter().map(|record| &**record).collect();
    let outer = Outer { records: &refs, sw_ok, last: Cell::new(*previous) };
    let shared = Shared::new(&refs, &outer);
    run.submission.apply(sequence, &list, &shared);
    *previous = outer.last.get();
    for record in &records {
        let accepted = record.accepted();
        if accepted.epoch == epoch && accepted.queue == crate::gpu::GFX {
            if let Some(slot) = run.passes.get_mut(accepted.entry as usize) {
                // Two records for one entry are ambiguous: neither is kept, and the bind refused the entry.
                *slot = if slot.is_some() { None } else { Some(Arc::clone(record)) };
            }
        }
    }
    run.applied = true;
}

impl Ue {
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
