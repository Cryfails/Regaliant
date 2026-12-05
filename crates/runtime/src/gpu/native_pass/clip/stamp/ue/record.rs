//! UE reads the shared depth-pass record (lane C2-W, `packet/c2w/depth_pass.rs`).
//!
//! `Shared` is the proof owner for the Spot first pass. Every check reads the record's
//! protected words, its checked lifetimes and its ordered receipts. Values never come
//! from the old core. Records are keyed by the accepted entry, its epoch and its
//! producer and encoder, so several passes open at once never borrow each other's
//! evidence. A pass that was in flight when the capture armed has no record and stays
//! refused. With the stamp off no hook does any work: each one tests the epoch first.
//! With no record, or one whose feed points are not fed, each hook refuses by the
//! name its ask row gives. Nothing here waits or allocates; the one registry read per use (the pass's commit
//! and withdrawal state) is a try-lock that refuses when busy.

use super::*;
use crate::gpu::native_pass::packet::depth_pass as dp;

/// SW publishes a pass to its registry and calls this: the current armed UE binds the record's lifetimes.
/// False when UE could not (no armed UE for the epoch, a contended history, a lifetime it cannot tell apart).
pub(in crate::gpu::native_pass::clip::stamp) fn publish_current(epoch: u64, record: Option<&dp::Record>) -> bool {
    if !active(epoch) {
        return false;
    }
    let Some(current) = CURRENT.try_read() else {
        sw::unknown_writes(epoch);
        return false;
    };
    current.as_ref().filter(|armed| armed.epoch == epoch).is_some_and(|armed| armed.publish_record(epoch, record))
}

/// SW refuses a pass by a reason the record gave: when UE has a name for it (`ue_history_lost`,
/// `ue_identity_ambiguous`, `ue_snapshot_unproven`, `ue_budget_exhausted`), UE counts it.
pub(in crate::gpu::native_pass::clip::stamp) fn record_reason(epoch: u64, reason: dp::Refusal) {
    if let Refusal::Ue(cause) = convert(reason) {
        record_cause(epoch, cause);
    }
}

pub(in crate::gpu::native_pass::clip::stamp) fn record_cause(epoch: u64, cause: Cause) {
    if active(epoch)
        && let Some(current) = CURRENT.try_read()
        && let Some(armed) = current.as_ref().filter(|armed| armed.epoch == epoch)
    {
        armed.count_refusal(cause.into());
    }
}

/// One record per accepted pass. The submit owner lists the records of its entries.
pub(in crate::gpu) struct Shared<'a, O: Proofs> {
    records: &'a [&'a dp::Record],
    /// Seal, guest write and SW receipt completeness stay with their owners.
    outer: &'a O,
    /// Last receipt consumed: (entry, block, pair index). A receipt serves one pair, once.
    last_pair: Cell<Option<(u32, usize, u32)>>,
}

enum Pick {
    Absent,
    Unbound,
}

pub(super) fn convert(reason: dp::Refusal) -> Refusal {
    use StampRefusal as S;
    use dp::Refusal as R;
    match reason {
        R::History | R::Clear | R::Viewport => Cause::History.into(),
        // A pass still open at its submit has its own name, the capture's.
        R::Unclosed => S::SpotPassUnclosed.into(),
        R::Identity => Cause::Identity.into(),
        R::Snapshot => Cause::Snapshot.into(),
        R::Budget => Cause::Budget.into(),
        R::Grown => S::Grown.into(),
        R::Resubmitted => S::Resubmitted.into(),
        R::SharedWriter => S::SharedWriter.into(),
        R::Secondary => S::SwSecondaryClipWrite.into(),
        R::StreamChanged => S::StreamChanged.into(),
        R::PairChanged => S::PairChangedAtUse.into(),
        R::PairWindow => S::BlockWindow.into(),
        R::PairReceipt => S::PairUnreceipted.into(),
        R::CachedWord => S::CachedWordDiffers.into(),
        R::Offset => S::BlockOffset.into(),
        R::WritesUnknown => S::WritesUnknown.into(),
        R::ShaderWrites => S::ShaderWriteUnknown.into(),
        R::MemoryWrite => S::MemoryWrite.into(),
        R::UnknownOpcode => S::UnknownOpcode.into(),
        R::Predicate => S::Predicated.into(),
        R::Branch => S::Branch.into(),
        R::StackUnderflow => S::PopEmpty.into(),
        R::StackOverflow => S::StackOverflow.into(),
        R::Unseeded => S::Unseeded.into(),
        R::DefaultClip => S::Default.into(),
        R::Bit22 => S::Bit22.into(),
        R::BlockCount => S::BlockCount.into(),
    }
}

pub(super) fn key_of(life: &dp::Lifetime) -> Lifetime {
    let c = life.construction;
    Lifetime {
        object: c.object,
        stamp_generation: c.stamp_generation,
        route_generation: c.route_generation,
        begin: life.bounds.start,
        end: life.bounds.end,
        cursor: life.cursor,
        construction: c.id,
    }
}

/// The checked cursor advances within one lifetime, so it is not part of identity.
fn same_life(a: Lifetime, b: Lifetime) -> bool {
    Lifetime { cursor: b.cursor, ..a } == b
}

fn callers(path: &[u64; MAX_DEPTH as usize]) -> [u64; reach::PATH] {
    let mut out = [0; reach::PATH];
    out[..MAX_DEPTH as usize].copy_from_slice(path);
    out
}

/// What the record vouches for, as a lease. The accepted entry, its epoch and its
/// producer and encoder name it, so no other pass or later arm can present the same one.
fn lease(record: &dp::Record) -> Content {
    let accepted = record.accepted();
    let id = record.capture().identity;
    let mut token = KEY_STEP;
    for part in [
        accepted.epoch,
        u64::from(accepted.queue),
        accepted.submission,
        u64::from(accepted.entry),
        id.producer,
        id.encoder,
        id.cb,
        id.bind_serial,
    ] {
        token = (token ^ part).wrapping_mul(MIX).rotate_left(29);
    }
    Content {
        token: token | 1,
        map_generation: id.mapping,
    }
}

impl<'a, O: Proofs> Shared<'a, O> {
    pub(in crate::gpu) fn new(records: &'a [&'a dp::Record], outer: &'a O) -> Self {
        Self {
            records,
            outer,
            last_pair: Cell::new(None),
        }
    }

    fn find(&self, epoch: u64, queue: u32, entry: u32) -> Result<&'a dp::Record, Pick> {
        if !active(epoch) {
            return Err(Pick::Absent);
        }
        let mut found = None;
        for &record in self.records {
            probe(Work::Scan);
            let accepted = record.accepted();
            if accepted.epoch == epoch
                && accepted.queue == queue
                && accepted.entry == entry
                && record.capture().identity.epoch == epoch
                && found.replace(record).is_some()
            {
                return Err(Pick::Unbound);
            }
        }
        found.ok_or(Pick::Absent)
    }

    /// The record of this accepted occurrence, with its whole accepted span.
    fn of(&self, occurrence: Occurrence) -> Result<&'a dp::Record, Pick> {
        let record = self.find(occurrence.epoch, occurrence.queue, occurrence.ordinal)?;
        let root = record.lifetimes().first().ok_or(Pick::Unbound)?;
        match occurrence.span() {
            Ok(span) if span == root.accepted => Ok(record),
            _ => Err(Pick::Unbound),
        }
    }

    fn leased(&self, content: Content) -> Option<&'a dp::Record> {
        let mut found = None;
        for &record in self.records {
            let epoch = record.accepted().epoch;
            if !active(epoch) {
                return None;
            }
            probe(Work::Scan);
            if lease(record) == content && found.replace(record).is_some() {
                return None;
            }
        }
        found
    }

    fn life_of(record: &'a dp::Record, wanted: Lifetime) -> Option<(usize, &'a dp::Lifetime)> {
        let mut found = None;
        for (index, life) in record.lifetimes().iter().enumerate() {
            probe(Work::Scan);
            let key = key_of(life);
            if key.cursor == wanted.cursor && same_life(key, wanted) && found.replace((index, life)).is_some() {
                return None;
            }
        }
        found
    }

    /// The executed draw or dispatch at `site`, as C2-W's `DrawKey`, and its generation.
    fn locate(record: &dp::Record, site: Site) -> Verdict<(reach::DrawKey, dp::Construction)> {
        let depth = u8::try_from(site.depth).map_err(|_| Cause::Identity)?;
        let path = callers(&site.path);
        let mut ordinal = 0u32;
        let mut found = None;
        for command in record.commands() {
            probe(Work::Decode);
            let at = command.at;
            if at.depth != depth || at.callers != path || command.issued.is_none() {
                continue;
            }
            if at.packet == site.address {
                if found.replace(at).is_some() {
                    return Err(Cause::Identity.into());
                }
            } else if found.is_none() {
                ordinal += 1;
            }
        }
        let at = found.ok_or(Cause::Identity)?;
        let accepted = record.accepted();
        let generation = record
            .lifetimes()
            .get(at.buffer)
            .ok_or(Cause::Identity)?
            .construction;
        let key = reach::DrawKey {
            packet: at.packet,
            sequence: accepted.submission,
            entry: accepted.entry,
            ordinal,
            depth,
            callers: path,
        };
        Ok((key, generation))
    }

    /// Both use stages: this draw's execution key, then the veto the record took at its issue.
    fn veto(&self, occurrence: Occurrence, site: Site, stage: Use) -> Verdict<()> {
        let record = match self.of(occurrence) {
            Ok(record) => record,
            Err(Pick::Absent) => return Err(StampRefusal::WritesUnknown.into()),
            Err(Pick::Unbound) => return Err(Cause::Identity.into()),
        };
        let (key, generation) = Self::locate(record, site)?;
        let draw = record
            .draw(record.accepted(), generation, &key)
            .map_err(convert)?;
        draw.veto.map_err(convert)?;
        // The pass's current state in SW's registry, read at every use: a withdrawn pass refuses by its name,
        // and only a committed pass (the owner's publish returned Ok) gives a credit that is final.
        sw::pass_use(record.accepted(), matches!(stage, Use::Credit)).map_err(Refusal::from)
    }
}

/// UE's credit check of a draw over the record itself, with no submission of UE's (the bind-time credit): every
/// executed site of the draw has its issue veto clear and its pass committed (`Shared::veto`, `Use::Credit`). Reads
/// only; no history is published and nothing is counted as a refusal of an entry. With `last` false (the owner's
/// precheck, before `commit_pass`) the pass need not be committed yet: the same issue veto, and the registry's use
/// that still refuses a withdrawal by its name.
pub(in crate::gpu::native_pass::clip::stamp) fn credit_at(
    record: &dp::Record, draw: u64, last: bool,
) -> Result<(), StampRefusal> {
    struct Alone;
    impl Proofs for Alone {}
    let accepted = record.accepted();
    if !active(accepted.epoch) { return Ok(()); }
    let root = record.lifetimes().first().ok_or(StampRefusal::UnmappedEntry)?;
    let words = u32::try_from((root.accepted.end - root.accepted.start) / 4).map_err(|_| StampRefusal::UnmappedEntry)?;
    let occurrence = Occurrence {
        epoch: accepted.epoch, queue: accepted.queue, original: accepted.entry, ordinal: accepted.entry,
        base: root.accepted.start, words,
    };
    let records = [record];
    let shared = Shared::new(&records, &Alone);
    let mut found = false;
    for command in record.commands() {
        if command.at.packet != draw || command.issued.is_none() { continue; }
        let mut path = [0; MAX_DEPTH as usize];
        path.copy_from_slice(&command.at.callers[..MAX_DEPTH as usize]);
        let site = Site { address: draw, depth: usize::from(command.at.depth), path };
        shared.veto(occurrence, site, if last { Use::Credit } else { Use::Main }).map_err(Refusal::stamp)?;
        found = true;
    }
    if found { Ok(()) } else { Err(StampRefusal::UnmappedEntry) }
}

impl<O: Proofs> Proofs for Shared<'_, O> {
    fn seal(&self, occurrence: Occurrence, sequence: u64) -> Verdict<Sealed> {
        self.outer.seal(occurrence, sequence)
    }

    fn guest_write(&self, occurrence: Occurrence) -> bool {
        self.outer.guest_write(occurrence)
    }

    fn receipts_complete(&self, call: Call) -> Verdict<()> {
        self.outer.receipts_complete(call)
    }

    fn sealed_writes(&self, occurrence: Occurrence) -> Option<(&[Range<u64>], bool)> {
        self.outer.sealed_writes(occurrence)
    }

    /// Setup bind and each reached child: complete, unconflicted history of this very lifetime.
    fn producer_complete(&self, occurrence: Occurrence, lifetime: Lifetime) -> bool {
        let Ok(record) = self.of(occurrence) else {
            return false;
        };
        let Some((index, life)) = Self::life_of(record, lifetime) else {
            return false;
        };
        if life.producer_history.is_err()
            || life.first_use != record.accepted()
            || life.lifecycle.first() != Some(&dp::Lifecycle::Construct)
            || life.lifecycle.last() == Some(&dp::Lifecycle::Retire)
        {
            return false;
        }
        // A child counts only after the record saw it reached and returned once.
        index == 0
            || record
                .children()
                .iter()
                .filter(|child| child.sealed == index)
                .try_fold(0, |seen, child| child.returned_before.map(|_| seen + 1))
                == Some(1)
    }

    fn content(&self, occurrence: Occurrence) -> Verdict<Content> {
        let record = match self.of(occurrence) {
            Ok(record) => record,
            Err(Pick::Absent) => return Err(Cause::Snapshot.into()),
            Err(Pick::Unbound) => return Err(Cause::Identity.into()),
        };
        let root = &record.lifetimes()[0];
        let span = occurrence.span()?;
        let covered = record.protected().get(root.storage).is_some_and(|words| {
            let range = words.range();
            range.start <= span.start && span.end <= range.end
        });
        if !covered {
            return Err(Cause::Snapshot.into());
        }
        Ok(lease(record))
    }

    fn check_content(&self, content: Content) -> Verdict<()> {
        // Held words are immutable or pinned against every writer for as long as the
        // record lives, so a witnessed change cannot occur. Only the lease can be wrong.
        self.leased(content).map(|_| ()).ok_or(Cause::Snapshot.into())
    }

    fn read(&self, content: Content, base: u64, out: &mut [u32]) -> Verdict<()> {
        let record = self.leased(content).ok_or(Cause::Snapshot)?;
        probe(Work::Copy);
        if let Some(words) = record
            .protected()
            .iter()
            .find_map(|words| words.get(base, out.len()))
        {
            out.copy_from_slice(words);
            return Ok(());
        }
        // The command-buffer header: begin, end and checked cursor, as the record read them.
        if out.len() == 6
            && let Some(life) = record
                .lifetimes()
                .iter()
                .find(|life| life.construction.object == base)
        {
            for (pair, value) in out.chunks_exact_mut(2).zip([life.bounds.start, life.bounds.end, life.cursor]) {
                pair[0] = value as u32;
                pair[1] = (value >> 32) as u32;
            }
            return Ok(());
        }
        Err(Cause::Snapshot.into())
    }

    fn child(&self, call: Call) -> Verdict<Lifetime> {
        let record = self.of(call.occurrence).map_err(|_| Cause::Identity)?;
        let parent_depth = call.depth.checked_sub(1).ok_or(Cause::Identity)?;
        let mut found = None;
        for child in record.children() {
            probe(Work::Scan);
            let mut path = child.call.callers;
            let depth = usize::from(child.call.depth);
            if depth != parent_depth || depth >= reach::PATH {
                continue;
            }
            path[depth] = child.call.packet;
            if path == callers(&call.path)
                && child.target == call.base
                && child.dwords == call.words
                && found.replace(child).is_some()
            {
                return Err(Cause::Identity.into());
            }
        }
        let child = found.ok_or(Cause::Identity)?;
        let life = record.lifetimes().get(child.sealed).ok_or(Cause::Identity)?;
        let end = child
            .target
            .checked_add(u64::from(child.dwords) * 4)
            .ok_or(Cause::Identity)?;
        if child.returned_before.is_none() || life.accepted != (child.target..end) {
            return Err(Cause::Identity.into());
        }
        let parent = record
            .lifetimes()
            .get(child.call.buffer)
            .map(key_of)
            .ok_or(Cause::Identity)?;
        if call.parent.is_some_and(|given| !same_life(parent, given)) {
            return Err(Cause::Identity.into());
        }
        Ok(key_of(life))
    }

    fn pair_window(&self, call: Call, content: Content, header: u64, range: Range<u64>) -> Verdict<()> {
        let record = self.leased(content).ok_or(StampRefusal::BlockWindow)?;
        if !self.of(call.occurrence).is_ok_and(|bound| std::ptr::eq(bound, record)) {
            return Err(StampRefusal::BlockWindow.into());
        }
        let expect = callers(&call.path);
        let mut found = None;
        for block in record.blocks() {
            probe(Work::Scan);
            let at = block.command;
            if at.packet == header
                && usize::from(at.depth) == call.depth
                && at.callers == expect
                && found.replace(block).is_some()
            {
                return Err(StampRefusal::BlockWindow.into());
            }
        }
        let block = found.ok_or(StampRefusal::BlockWindow)?;
        let count = u64::from(block.header[3]);
        let window = &block.window;
        let data = record.protected().get(window.storage);
        let proved = block.table == range.start
            && range.end.checked_sub(range.start) == count.checked_mul(8)
            && window.committed_count == block.header[3]
            && window.scope != dp::PairScope::Shared
            && window.data_bounds.start <= range.start
            && range.end <= window.data_bounds.end
            && data.is_some_and(|words| words.get(range.start, 2 * count as usize).is_some());
        if !proved {
            return Err(StampRefusal::BlockWindow.into());
        }
        Ok(())
    }

    fn pair_receipt(&self, pair: Pair) -> Verdict<()> {
        let unreceipted = StampRefusal::PairUnreceipted;
        let record = self.of(pair.occurrence).map_err(|_| unreceipted)?;
        let expect = callers(&pair.path);
        let mut found = None;
        for (index, block) in record.blocks().iter().enumerate() {
            probe(Work::Scan);
            let at = block.command;
            if at.packet == pair.block
                && usize::from(at.depth) == pair.depth
                && at.callers == expect
                && block.table == pair.table
                && found.replace((index, block)).is_some()
            {
                return Err(unreceipted.into());
            }
        }
        let (index, block) = found.ok_or(unreceipted)?;
        let life = record.lifetimes().get(block.command.buffer).ok_or(unreceipted)?;
        if pair.lifetime.is_none_or(|given| !same_life(key_of(life), given)) {
            return Err(unreceipted.into());
        }
        // Table order, once each: a later call can never reuse an earlier pair's receipt.
        let mark = (pair.occurrence.ordinal, index, pair.index);
        if self.last_pair.get().is_some_and(|last| mark <= last) {
            return Err(unreceipted.into());
        }
        let mut matches = block.setters.iter().filter(|receipt| receipt.index == pair.index);
        let receipt = matches.next().ok_or(unreceipted)?;
        if matches.next().is_some() {
            return Err(unreceipted.into());
        }
        receipt_proof(receipt, block, life, record.capture().identity.encoder, &pair)?;
        self.last_pair.set(Some(mark));
        Ok(())
    }

    fn use_veto(&self, occurrence: Occurrence, draw: u64, stage: Use) -> Verdict<()> {
        let site = Site {
            address: draw,
            depth: 0,
            path: [0; MAX_DEPTH as usize],
        };
        self.use_veto_at(occurrence, site, stage)
    }

    fn use_veto_at(&self, occurrence: Occurrence, site: Site, stage: Use) -> Verdict<()> {
        self.veto(occurrence, site, stage)
    }

    /// A word from another lease needs an executed predecessor the record proves.
    /// A record holds only its own pass, so only its own lease qualifies.
    fn inherited(&self, occurrence: Occurrence, origin: Content) -> Verdict<()> {
        let record = match self.of(occurrence) {
            Ok(record) => record,
            Err(Pick::Absent) => return Err(Cause::Snapshot.into()),
            Err(Pick::Unbound) => return Err(Cause::Identity.into()),
        };
        if lease(record) != origin {
            return Err(Cause::Identity.into());
        }
        record.terminal_veto().map_err(convert)
    }
}

/// One setter receipt against the pair the game's words supplied. The cached word
/// at `[encoder+0xfc]` is the stamp's own capture of the same value.
pub(super) fn receipt_proof(
    receipt: &dp::SetterReceipt,
    block: &dp::Block,
    life: &dp::Lifetime,
    encoder: u64,
    pair: &Pair,
) -> Verdict<()> {
    let c = life.construction;
    let unreceipted = StampRefusal::PairUnreceipted;
    if receipt.at != block.command
        || receipt.construction != c
        || receipt.producer != c.producer
        || encoder == 0
        || receipt.encoder != encoder
        || receipt.encoder_cb != c.object
        || receipt.invocation == 0
        || receipt.site == 0
        || receipt.table != block.generation
        || receipt.index != pair.index
        || receipt.pair_address != block.table + 8 * u64::from(pair.index)
        || receipt.count_address != block.command.packet + 12
        || receipt.committed_count != pair.index.wrapping_add(1)
        || receipt.encoder.checked_add(0xfc) != Some(receipt.cached_address)
        || receipt.committed_pair[0] != pair.register
    {
        return Err(unreceipted.into());
    }
    if receipt.cached_word != pair.word {
        return Err(StampRefusal::CachedWordDiffers.into());
    }
    if receipt.committed_pair[1] != pair.word {
        return Err(unreceipted.into());
    }
    Ok(())
}

impl Armed {
    /// Bind the record's lifetimes at setup. Construction, growth, reset and retirement
    /// events, sticky conflicts and the first accepted use are read from the record.
    /// A lifetime the producer side already published is not published twice.
    pub(in crate::gpu) fn publish_record(&self, epoch: u64, record: Option<&dp::Record>) -> bool {
        if epoch != self.epoch || !active(epoch) {
            return false;
        }
        match record.filter(|record| record.accepted().epoch == epoch) {
            Some(record) => self.publish_lifetimes(epoch, record.accepted(), record.lifetimes()),
            None => {
                self.history_lost.store(true, Release);
                false
            }
        }
    }

    pub(in crate::gpu) fn publish_lifetimes(
        &self,
        epoch: u64,
        accepted: dp::Accepted,
        lifetimes: &[dp::Lifetime],
    ) -> bool {
        if epoch != self.epoch || !active(epoch) {
            return false;
        }
        if lifetimes.is_empty() || lifetimes.len() > LIFETIMES_MAX {
            self.history_lost.store(true, Release);
            return false;
        }
        let Some(mut state) = self.state.try_lock() else {
            self.history_lost.store(true, Release);
            return false;
        };
        if !active(epoch) {
            return false;
        }
        probe(Work::Scan);
        let mut ok = true;
        for life in lifetimes {
            ok &= self.publish_one(&mut state, accepted, life);
        }
        ok && active(epoch)
    }

    fn publish_one(&self, state: &mut State, accepted: dp::Accepted, life: &dp::Lifetime) -> bool {
        let key = key_of(life);
        let events = life.lifecycle.split_first();
        if events.is_none_or(|(first, rest)| *first != dp::Lifecycle::Construct || rest.contains(&dp::Lifecycle::Construct))
            || key.object == 0
            || key.stamp_generation == 0
            || key.route_generation == 0
            || key.construction == 0
            || key.begin == 0
            || key.begin & 3 != 0
            || key.begin >= key.end
            || !(key.begin..=key.end).contains(&key.cursor)
        {
            self.history_lost.store(true, Release);
            return false;
        }
        let index = match state.history.iter().position(|known| known.matches(key)) {
            Some(index) => index,
            None => {
                if state.history.len() == LIFETIMES_MAX {
                    self.history_lost.store(true, Release);
                    return false;
                }
                if state
                    .history
                    .iter()
                    .any(|known| known.key.object == key.object && known.key.stamp_generation == key.stamp_generation)
                {
                    // Two lifetimes claim one generation: neither can be told apart.
                    self.count_refusal(Cause::Identity.into());
                    return false;
                }
                state.history.push(Life {
                    key,
                    retired: None,
                    reset: false,
                    failure: None,
                    conflict: false,
                    used: AtomicBool::new(false),
                });
                state.history.len() - 1
            }
        };
        let mut ok = true;
        let known = &mut state.history[index];
        for event in &life.lifecycle[1..] {
            match event {
                // A replaced generation or a retired backing cannot be bound again.
                dp::Lifecycle::Grow | dp::Lifecycle::Retire => {
                    known.failure.get_or_insert(StampRefusal::Grown);
                }
                dp::Lifecycle::Reset => known.reset = true,
                dp::Lifecycle::Construct => {}
            }
        }
        match life.producer_history {
            Ok(()) => {}
            Err(dp::Refusal::SharedWriter) => known.conflict = true,
            Err(dp::Refusal::History | dp::Refusal::Identity | dp::Refusal::Snapshot | dp::Refusal::Budget) => {
                self.history_lost.store(true, Release);
                ok = false;
            }
            Err(other) => {
                let reason = match convert(other) {
                    Refusal::Stamp(reason) => reason,
                    Refusal::Ue(_) => StampRefusal::UnmappedEntry,
                };
                known.failure.get_or_insert(reason);
            }
        }
        // Another acceptance used this lifetime first: this one is a repeat.
        if life.first_use != accepted {
            known.used.store(true, Release);
        }
        ok
    }
}

impl SubmissionRecord {
    /// A pass whose record could not be completed. Its entry and every later one are
    /// refused with the record's reason, and the writes of that suffix are unknown, so
    /// no dependent draw gets credit.
    pub(in crate::gpu) fn refuse_pass(&self, entry: u32, failure: dp::RefusedSuffix) {
        self.refuse_suffix(entry as usize, convert(failure.reason));
    }
}
