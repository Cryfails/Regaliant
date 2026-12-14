//! The direct walk's production bridge: a typed walk (`NativeWalk`, from its reader) through the startup store
//! (`walk_live::StoreSource`), the native ordering of the reader's queue (`native_order::NativeOrder`) and the sealed native
//! homes (`live_resources::Sealed`) to the walk's recording data: its state, its rendering and each run's program, SGPR words and
//! descriptors (`walk::select`, into the caller's `Scratch`). No old core and no packet state enter it.
//!
//! Selecting is not recording. `prepare` touches no command buffer, ring or queue: the walk's packets keep their owner (the
//! native frame reader), and recording them here as well would draw them twice. Only `record`, with a `Handed` that the
//! packets' owner gave by releasing them (`PacketOwner`), stages and records the walk. No owner releases a walk yet, so a live
//! walk ends prepared. A prepared walk is a handling result: it proves no Vulkan draw, GPU completion, transfer or presentation.
//!
//! The native ordering locks each queue's state briefly (no GPU wait): call it with no queue lock held.
//!
//! The packets' owner in a native boot is the native frame reader (`ReaderOwner`). `claim` gives it the walk's packet span
//! and draw identities at the walk's close; the reader judges, at its own draws, whether they are exactly that walk's
//! (`native_frame::reader::ownership`). It releases no walk yet.
//!
//! `close_walk` is that close in production: it files the claim and keeps its ticket, and settles each earlier ticket from
//! its own judgement once a reader reached it. At a proven owner it attempts the binding (`Residents::live`, then the owner
//! queue's ordering as that queue's reader kept it with the judgement, `ownership::OrderAt`) and asks the hand-over, which the
//! reader refuses because it recorded those draws. A hand-over granted on a walk whose ordering was not bound is counted apart
//! (`handover_unbound`) and, like every grant here, never taken. Each outcome is counted by name (`close_line`,
//! `NPASS DIRECT_CLOSE_OWNER`); nothing is recorded.
//!
//! The queue a walk is ordered on is the one whose reader proved it owns the walk's packets, never one the caller assumes:
//! `claim_ticket` keeps the claim's serial, `owner` gives that claim's exact judgement as a `QueueOwner` (the queue, its
//! timeline slot and the batch recorded there before the walk's first draw), and `Live::at_owner` refuses an ordering of
//! another queue and takes `ordered_through` from the owner alone.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::gpu::native_frame::reader::ownership::{self, Ledger, OrderAt};

use super::super::readers::WalkTitle;
use super::bindings::{Guest, ProgramSource};
use super::counts::{Price, ThreadCounts};
use super::derive::ProgramShape;
use super::device::Capabilities;
use super::native_order::{LiveOrder, NativeOrder, OrderView, cause};
use super::record::{DefaultRow, Field, NativeWalk, NotOwned};
use super::live_resources::{Census, Freshness, Residents, Sealed};
use super::ring::Upload;
use super::walk::{Mode, Outcome, Rendering, Scratch, Selected, Sink, Window, record_prepared, select};
use super::walk_live::StoreSource;

/// What the reader of the walk's queue gives the bridge: its native ordering, the homes its producer made from the game's
/// descriptors, their freshness trackers and the last device tick recorded before the walk on that queue.
pub(in crate::gpu::native_pass) struct Live<'a, F> {
    pub order: &'a dyn OrderView,
    pub residents: Residents,
    pub fresh: &'a F,
    pub ordered_through: u64,
}

impl<'a, F> Live<'a, F> {
    /// The walk's live inputs on the queue that owns its packets: `order` must be that queue's ordering (its slot), and the
    /// device tick the homes are sealed against is the batch the owner had recorded before the walk's first draw.
    pub(in crate::gpu::native_pass) fn at_owner(
        order: &'a dyn OrderView, residents: Residents, fresh: &'a F, owner: &QueueOwner,
    ) -> Result<Self, NotOwned> {
        if order.slot() != owner.slot {
            return Err(NotOwned::reason(cause::OTHER_QUEUE));
        }
        Ok(Self { order, residents, fresh, ordered_through: owner.ordered_through })
    }

    /// `at_owner` with the live engine's windows as the buffer homes (`Residents::live`). The pins they take live with the
    /// sealed set: dropped with it after a selection, kept by `Recorded::sealed` for a recorded walk until it is retired.
    pub(in crate::gpu::native_pass) fn live_at_owner(order: &'a dyn OrderView, fresh: &'a F, owner: &QueueOwner) -> Result<Self, NotOwned> {
        let residents = Residents::live().map_err(NotOwned::reason)?;
        Self::at_owner(order, residents, fresh, owner)
    }

    /// Seals `residents` against the batch the owner had recorded (`ordered_through`) for a device whose buffer offsets align to
    /// `align`, with no walk and no recorder: what each home would be at this point. Nothing is selected, recorded or retained
    /// (the sealed set's pins drop with it).
    pub(in crate::gpu::native_pass) fn seal_at(self, align: u64) -> Result<Sealed, NotOwned>
    where
        F: Freshness,
    {
        self.residents.seal(self.fresh, self.ordered_through, align).map_err(NotOwned::reason)
    }

    /// `seal_at` on the device's own alignment (`device_unavailable` before the device exists).
    pub(in crate::gpu::native_pass) fn seal(self) -> Result<Sealed, NotOwned>
    where
        F: Freshness,
    {
        let align = device_align()?;
        self.seal_at(align)
    }
}

impl<'a, 'o> Live<'a, LiveOrder<'o>> {
    /// The live inputs on the owner queue's own ordering, which is also the freshness of every home: the stamps the homes carry
    /// were taken (`Arena::content_stamp`) from the arena this ordering reads through and are judged by that same arena
    /// (`impl Freshness for LiveOrder`), never by another one's trackers. Accepted only where the ordering is the owner's slot,
    /// its timeline has reached the batch the owner judged the walk after, and it keeps a range history (`owner_ordering`).
    pub(in crate::gpu::native_pass) fn judged(order: &'a LiveOrder<'o>, residents: Residents, owner: &QueueOwner) -> Result<Self, NotOwned> {
        owner_ordering(order, order.recorded_through(), owner)?;
        Self::at_owner(order, residents, order, owner)
    }
}

/// The device's buffer offset alignment: the larger of the storage and uniform minimums.
fn device_align() -> Result<u64, NotOwned> {
    let ctx = crate::gpu::vk::try_ctx().ok_or(NotOwned::reason("device_unavailable"))?;
    Ok(ctx.limits.min_storage_buffer_offset_alignment.max(ctx.limits.min_uniform_buffer_offset_alignment))
}

/// A filed claim: the walk it was filed for and the serial its judgement is kept under (`ownership::Ledger::judged`).
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Ticket {
    walk: WalkTitle,
    serial: u64,
}

/// The queue that owns a walk's packets, as its reader proved them: every draw of the claim reached exactly, in order, by the
/// reader of `queue`, at timeline slot `slot`, where `ordered_through` was the newest batch recorded before the walk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct QueueOwner {
    pub queue: u32,
    pub slot: usize,
    pub ordered_through: u64,
    pub span: Range<u64>,
    pub draws: usize,
}

/// The current owner of a walk's packets.
pub(in crate::gpu::native_pass) trait PacketOwner {
    /// Gives the walk's packets to the direct recorder alone: Ok only when this owner will neither record them nor count
    /// them done while the walk is the recorder's. Asked once a walk; a refusal names why.
    fn release(&self, walk: WalkTitle) -> Result<(), &'static str>;
}

fn title_words(t: WalkTitle) -> ownership::Title {
    [t.section, t.descriptor, t.context, t.encoder, t.cb]
}

/// The native frame reader as the owner of the walk's packets: it records them itself, so it refuses every walk
/// (`claim_missing` or `reader_records_walk`, `ownership::Ledger::release`).
pub(in crate::gpu::native_pass) struct ReaderOwner(pub &'static Ledger);

impl ReaderOwner {
    pub(in crate::gpu::native_pass) fn live() -> Self {
        Self(ownership::global())
    }
}

impl PacketOwner for ReaderOwner {
    fn release(&self, walk: WalkTitle) -> Result<(), &'static str> {
        self.0.release(title_words(walk))
    }
}

/// Claims the walk's packets for the reader's ownership evidence: `span` is the command bytes the walk wrote and `read`
/// gives them as the walk sees them at its close. Each member must carry its title's argument offset and its A10 record
/// base, all of one walk. Nothing is recorded or withheld.
pub(in crate::gpu::native_pass) fn claim<R>(
    walk: &NativeWalk<'_>, span: Range<u64>, read: impl Fn(u64, &mut [u8]) -> Option<R>,
) -> Result<(), NotOwned> {
    claim_into(ownership::global(), walk, span, read)
}

/// `claim`, keeping the claim's ticket: the only key that later asks which queue owns these packets (`owner`).
pub(in crate::gpu::native_pass) fn claim_ticket<R>(
    walk: &NativeWalk<'_>, span: Range<u64>, read: impl Fn(u64, &mut [u8]) -> Option<R>,
) -> Result<Ticket, NotOwned> {
    ticket_into(ownership::global(), walk, span, read)
}

fn claim_into<R>(
    ledger: &Ledger, walk: &NativeWalk<'_>, span: Range<u64>, read: impl Fn(u64, &mut [u8]) -> Option<R>,
) -> Result<(), NotOwned> {
    ticket_into(ledger, walk, span, read).map(drop)
}

/// The queue that owns the ticket's packets, from that claim's own judgement only. Refused by name while no reader reached
/// it (`claim_unreached`), when the ledger lost it (`claim_missing`), for another walk, on any refusal of the reader
/// (`queue_owner` with the refusal's name), when the matched draws are not the walk's members, and when the reader had no
/// native timeline (`owner_no_timeline`: no slot or tick is assumed).
pub(in crate::gpu::native_pass) fn owner(ticket: &Ticket, walk: &NativeWalk<'_>) -> Result<QueueOwner, NotOwned> {
    owner_in(ownership::global(), ticket, walk)
}

fn owner_in(ledger: &Ledger, ticket: &Ticket, walk: &NativeWalk<'_>) -> Result<QueueOwner, NotOwned> {
    match walk.identity {
        Field::Read { value, .. } if value == ticket.walk => {}
        Field::Read { .. } => return Err(NotOwned::reason("ticket_other_walk")),
        _ => return Err(NotOwned::reason("walk_identity")),
    }
    owner_judged(ledger, ticket, walk.members.len())
}

/// `owner_in` for the ticket's own walk of `members` draws (the walk itself is gone once it closed).
fn owner_judged(ledger: &Ledger, ticket: &Ticket, members: usize) -> Result<QueueOwner, NotOwned> {
    owner_judged_at(ledger, ticket, members).map(|(owner, _)| owner)
}

/// `owner_judged` with the owner queue's ordering its reader kept with that same judgement (None: it kept none).
fn owner_judged_at(ledger: &Ledger, ticket: &Ticket, members: usize) -> Result<(QueueOwner, Option<OrderAt>), NotOwned> {
    let judged = ledger.judged(ticket.serial).map_err(NotOwned::reason)?;
    if judged.title != title_words(ticket.walk) {
        return Err(NotOwned::reason("ticket_other_walk"));
    }
    let draws = judged.verdict.map_err(|r| NotOwned::at("queue_owner", r.name(), 0))?;
    if draws != members {
        return Err(NotOwned::reason("owner_draw_count"));
    }
    let (slot, ordered_through) = judged.point.timeline.ok_or(NotOwned::reason("owner_no_timeline"))?;
    Ok((QueueOwner { queue: judged.point.queue, slot, ordered_through, span: judged.span, draws }, judged.order))
}

/// The owner queue's ordering, accepted for a walk only on the owner's own slot, on a timeline that has reached the batch
/// the owner judged the walk after (`recorded_through`, the ordering's own), and with a range history to settle the walk's
/// reads from (`OrderView::mark`). Nothing waits and nothing is sealed here.
fn owner_ordering(order: &dyn OrderView, recorded_through: u64, owner: &QueueOwner) -> Result<(), NotOwned> {
    if order.slot() != owner.slot {
        return Err(NotOwned::reason(cause::OTHER_QUEUE));
    }
    if recorded_through < owner.ordered_through {
        return Err(NotOwned::reason(cause::TIMELINE_BEHIND));
    }
    order.mark().map(drop).ok_or(NotOwned::reason(cause::HISTORY_UNAVAILABLE))
}

/// What a proven owner's walk would bind against: the live homes and the owner queue's native ordering.
trait OwnerBinding: Send + Sync {
    fn residents(&self) -> Result<Residents, &'static str>;
    /// `Live::at_owner` over the owner queue's ordering and trackers. None: that queue's ordering is not reachable here.
    fn ordered(&self, owner: &QueueOwner, residents: Residents) -> Option<Result<(), NotOwned>>;
    /// `ordered`, given the ordering the owner queue's reader kept with its judgement (`owner_judged_at`).
    fn ordered_at(&self, owner: &QueueOwner, order: Option<&OrderAt>, residents: Residents) -> Option<Result<(), NotOwned>> {
        let _ = order;
        self.ordered(owner, residents)
    }
    /// `ordered_at`, and where the binding can, the seal of the homes against that same ordering (`Bound::seal`). A binding that
    /// does not seal answers `ordered_at`'s verdict with no seal.
    fn sealed_at(&self, owner: &QueueOwner, order: Option<&OrderAt>, residents: Residents) -> Option<Result<Bound, NotOwned>> {
        self.ordered_at(owner, order, residents).map(|bound| bound.map(|()| Bound { seal: None }))
    }
}

/// A bound owner ordering and, where the binding sealed the homes on it, what that seal found: the census of the homes, or why
/// no seal was possible (`device_unavailable`, a refused alignment). A seal is a handling result: no walk was selected, nothing
/// was recorded, and no home was used by a draw.
#[derive(Debug)]
struct Bound {
    seal: Option<Result<Census, NotOwned>>,
}

/// The live engine's binding: `Residents::live`, and the owner queue's `LiveOrder` from the arena and spine its reader kept
/// with the judgement (`ownership::OrderAt`, given by a reader `live::install` attached, `Reader::attach_order`). Without
/// that judged ordering no ordering is reachable (`ordered`), and none is assumed. Once bound, `sealed_at` seals the live
/// homes through the real seal with that same ordering as their freshness (`Live::judged`), so each home's stamp is judged by
/// the arena that took it, and returns the census (no walk, no recorder: a handling result at the moment of the close's
/// settle, never the freshness a recording needs at its own point).
struct LiveBinding;

impl OwnerBinding for LiveBinding {
    fn residents(&self) -> Result<Residents, &'static str> {
        Residents::live()
    }
    fn ordered(&self, _owner: &QueueOwner, _residents: Residents) -> Option<Result<(), NotOwned>> {
        None
    }
    fn ordered_at(&self, owner: &QueueOwner, order: Option<&OrderAt>, _residents: Residents) -> Option<Result<(), NotOwned>> {
        let order = order?;
        Some(match LiveOrder::judged(order) {
            Some(view) => owner_ordering(&view, view.recorded_through(), owner),
            None => Err(NotOwned::reason(cause::OTHER_QUEUE)),
        })
    }
    fn sealed_at(&self, owner: &QueueOwner, order: Option<&OrderAt>, residents: Residents) -> Option<Result<Bound, NotOwned>> {
        Self::sealed_on(owner, order, residents, None)
    }
}

impl LiveBinding {
    /// `ordered_at`, then the seal of `residents` on that ordering: the ordering is also the homes' freshness (`Live::judged`),
    /// sealed at the owner's tick on the device's alignment (`align` None) or one given. The sealed set is counted and dropped:
    /// no recorder needs to exist for the homes to be judged through the real seal.
    fn sealed_on(owner: &QueueOwner, order: Option<&OrderAt>, residents: Residents, align: Option<u64>) -> Option<Result<Bound, NotOwned>> {
        let order = order?;
        let Some(view) = LiveOrder::judged(order) else { return Some(Err(NotOwned::reason(cause::OTHER_QUEUE))) };
        let live = match Live::judged(&view, residents, owner) {
            Ok(live) => live,
            Err(reason) => return Some(Err(reason)),
        };
        let sealed = match align {
            Some(align) => live.seal_at(align),
            None => live.seal(),
        };
        Some(Ok(Bound { seal: Some(sealed.map(|sealed| sealed.census())) }))
    }
}

const CLOSED: usize = 0;
const CLOSE_REFUSED: usize = 1;
const OPEN_EVICTED: usize = 2;
const OWNER_MISSING: usize = 3;
const OWNER_REFUSED: usize = 4;
const OWNER_PROVEN: usize = 5;
const BIND_RESIDENTS_REFUSED: usize = 6;
const BIND_ORDER_UNREACHABLE: usize = 7;
const BIND_ORDER_REFUSED: usize = 8;
const BIND_ORDERED: usize = 9;
const HANDOVER_REFUSED: usize = 10;
/// A release the reader granted for packets it already judged: nobody here records them (they would be lost).
const HANDOVER_UNTAKEN: usize = 11;
/// Of those, a release granted on a walk whose owner ordering was not bound: not completely proven, never to be taken.
const HANDOVER_UNBOUND: usize = 12;
/// Seals of a bound owner's homes (`Bound::seal`): done, and refused as a whole (no device, bad alignment). Handling results.
const SEALED: usize = 13;
const SEAL_REFUSED: usize = 14;
/// Homes those seals found binding / refused (each refusal is named by its kind and its own refusal).
const HOMES_BOUND: usize = 15;
const HOMES_REFUSED: usize = 16;
const CLOSE_COUNTS: usize = 17;
/// Refusal names kept, at most (then folded into `other`).
const CLOSE_NAMES: usize = 32;
const OWNER_LINES: u64 = 32;
const CLOSE_SUMMARY_EVERY: u64 = 1024;

/// A closed walk's claim waiting for the judgement of the reader that reaches its packets.
struct Open {
    ticket: Ticket,
    members: usize,
}

/// The direct walks' close in production: each closed walk claims its packets (`claim_ticket`), and once the reader that
/// reached them judged that claim, the claim's own judgement names its owner queue (`owner_judged`). At a proven owner the
/// binding is attempted (`OwnerBinding`) and the hand-over asked (`Ledger::release`). Nothing is recorded or withheld: the
/// reader has recorded those draws, so no `Handed` is ever made here. Handling results only (no Vulkan work, completion,
/// transfer or presentation).
struct Closer {
    ledger: &'static Ledger,
    binding: Box<dyn OwnerBinding>,
    open: parking_lot::Mutex<VecDeque<Open>>,
    counts: [AtomicU64; CLOSE_COUNTS],
    names: parking_lot::Mutex<Vec<((&'static str, &'static str), u64)>>,
    owners_logged: AtomicU64,
    seals_logged: AtomicU64,
}

impl Closer {
    fn new(ledger: &'static Ledger, binding: Box<dyn OwnerBinding>) -> Self {
        Self {
            ledger,
            binding,
            open: parking_lot::Mutex::new(VecDeque::new()),
            counts: [const { AtomicU64::new(0) }; CLOSE_COUNTS],
            names: parking_lot::Mutex::new(Vec::new()),
            owners_logged: AtomicU64::new(0),
            seals_logged: AtomicU64::new(0),
        }
    }

    fn add(&self, i: usize) {
        self.counts[i].fetch_add(1, Relaxed);
    }

    fn count(&self, i: usize) -> u64 {
        self.counts[i].load(Relaxed)
    }

    fn name(&self, reason: NotOwned) {
        self.name_by(reason, 1);
    }

    fn name_by(&self, reason: NotOwned, n: u64) {
        let mut names = self.names.lock();
        let mut key = (reason.field, reason.trace);
        if names.len() >= CLOSE_NAMES && !names.iter().any(|(k, _)| *k == key) {
            key = ("other", "other");
        }
        match names.iter().position(|(k, _)| *k == key) {
            Some(i) => names[i].1 += n,
            None => names.push((key, n)),
        }
    }

    /// One seal of a bound owner's homes: each kind's bound count, and each refusal named by its kind (a refused uploaded image
    /// with no claim on the owner queue, `resident_image_layout_unknown`, is told from one whose bytes changed). Nothing was used.
    fn sealed(&self, serial: u64, census: &Census) {
        self.add(SEALED);
        for (_, n) in &census.bound {
            self.counts[HOMES_BOUND].fetch_add(*n as u64, Relaxed);
        }
        for &(kind, why, n) in &census.refused {
            self.counts[HOMES_REFUSED].fetch_add(n as u64, Relaxed);
            self.name_by(NotOwned::at(kind, why, 0), n as u64);
        }
        if self.seals_logged.fetch_add(1, Relaxed) < OWNER_LINES {
            let bound: Vec<String> = census.bound.iter().map(|(k, n)| format!("{k}={n}")).collect();
            let refused: Vec<String> = census.refused.iter().map(|(k, w, n)| format!("{k}/{w}={n}")).collect();
            crate::info!("NPASS DIRECT_CLOSE_SEAL serial={serial} bound=[{}] refused=[{}]", bound.join(","), refused.join(","));
        }
    }

    #[cfg(test)]
    fn named(&self, field: &str, trace: &str) -> u64 {
        self.names.lock().iter().find(|((f, t), _)| *f == field && *t == trace).map_or(0, |(_, n)| *n)
    }

    fn close<R>(&self, walk: &NativeWalk<'_>, span: Range<u64>, read: impl Fn(u64, &mut [u8]) -> Option<R>) -> Result<(), NotOwned> {
        // Earlier claims first: their submissions ended before this walk's packets can be reached.
        self.settle();
        let closed = self.counts[CLOSED].fetch_add(1, Relaxed) + 1;
        if closed % CLOSE_SUMMARY_EVERY == 0 {
            crate::info!("{}", self.line());
        }
        let ticket = match ticket_into(self.ledger, walk, span, read) {
            Ok(ticket) => ticket,
            Err(reason) => {
                self.add(CLOSE_REFUSED);
                self.name(reason);
                return Err(reason);
            }
        };
        let mut open = self.open.lock();
        if open.len() >= ownership::CLAIMS {
            open.pop_front();
            self.add(OPEN_EVICTED);
        }
        open.push_back(Open { ticket, members: walk.members.len() });
        Ok(())
    }

    /// Every open claim a reader has judged leaves with its own judgement; unreached claims wait.
    fn settle(&self) {
        let done: Vec<(Open, Result<(QueueOwner, Option<OrderAt>), NotOwned>)> = {
            let mut open = self.open.lock();
            let mut done = Vec::new();
            let mut i = 0;
            while i < open.len() {
                match owner_judged_at(self.ledger, &open[i].ticket, open[i].members) {
                    Err(reason) if reason.field == ownership::CLAIM_UNREACHED => i += 1,
                    owner => done.push((open.remove(i).expect("index in bounds"), owner)),
                }
            }
            done
        };
        for (open, owner) in done {
            match owner {
                Err(reason) if reason.field == ownership::CLAIM_MISSING => self.add(OWNER_MISSING),
                Err(reason) => {
                    self.add(OWNER_REFUSED);
                    self.name(reason);
                }
                Ok((owner, order)) => self.at_owner(&open, &owner, order.as_ref()),
            }
        }
    }

    /// The binding and the hand-over at a proven owner, each counted by its outcome. `order` is the owner queue's ordering
    /// its reader kept with this claim's judgement.
    fn at_owner(&self, open: &Open, owner: &QueueOwner, order: Option<&OrderAt>) {
        self.add(OWNER_PROVEN);
        let bound = match self.binding.residents() {
            Err(why) => {
                self.add(BIND_RESIDENTS_REFUSED);
                self.name(NotOwned::at("bind_residents", why, 0));
                why
            }
            Ok(residents) => match self.binding.sealed_at(owner, order, residents) {
                None => {
                    self.add(BIND_ORDER_UNREACHABLE);
                    "bind_order_unreachable"
                }
                Some(Err(reason)) => {
                    self.add(BIND_ORDER_REFUSED);
                    self.name(reason);
                    reason.field
                }
                Some(Ok(bound)) => {
                    self.add(BIND_ORDERED);
                    // The seal runs on the ordering just bound, with no recorder: only a seal that was made is counted as one.
                    match bound.seal {
                        None => {}
                        Some(Ok(census)) => self.sealed(open.ticket.serial, &census),
                        Some(Err(reason)) => {
                            self.add(SEAL_REFUSED);
                            self.name(NotOwned::at("seal", reason.trace, 0));
                        }
                    }
                    "bind_ordered"
                }
            },
        };
        let handover = match self.ledger.release(title_words(open.ticket.walk)) {
            Err(why) => {
                self.add(HANDOVER_REFUSED);
                self.name(NotOwned::at("handover", why, 0));
                why
            }
            Ok(()) => {
                self.add(HANDOVER_UNTAKEN);
                // Only an owner whose ordering bound is completely proven; any other grant is named apart.
                if bound != "bind_ordered" {
                    self.add(HANDOVER_UNBOUND);
                    "handover_unbound"
                } else {
                    "handover_untaken"
                }
            }
        };
        if self.owners_logged.fetch_add(1, Relaxed) < OWNER_LINES {
            crate::info!(
                "NPASS DIRECT_CLOSE_OWNER serial={} queue={} timeline={}@{} draws={} span={:#x}..{:#x} bind={bound} handover={handover}",
                open.ticket.serial, owner.queue, owner.slot, owner.ordered_through, owner.draws, owner.span.start, owner.span.end,
            );
        }
    }

    fn line(&self) -> String {
        let c = |i| self.count(i);
        let names: Vec<String> = self.names.lock().iter().map(|((f, t), n)| format!("{f}/{t}={n}")).collect();
        format!(
            "NPASS DIRECT_CLOSE closed={} close_refused={} open={} open_evicted={} owner_missing={} owner_refused={} owner_proven={} bind_residents_refused={} bind_order_unreachable={} bind_order_refused={} bind_ordered={} handover_refused={} handover_untaken={} handover_unbound={} sealed={} seal_refused={} homes_bound={} homes_refused={} names=[{}]",
            c(CLOSED), c(CLOSE_REFUSED), self.open.lock().len(), c(OPEN_EVICTED), c(OWNER_MISSING), c(OWNER_REFUSED), c(OWNER_PROVEN),
            c(BIND_RESIDENTS_REFUSED), c(BIND_ORDER_UNREACHABLE), c(BIND_ORDER_REFUSED), c(BIND_ORDERED), c(HANDOVER_REFUSED),
            c(HANDOVER_UNTAKEN), c(HANDOVER_UNBOUND), c(SEALED), c(SEAL_REFUSED), c(HOMES_BOUND), c(HOMES_REFUSED), names.join(","),
        )
    }
}

fn closer() -> &'static Closer {
    static CLOSER: OnceLock<Closer> = OnceLock::new();
    CLOSER.get_or_init(|| Closer::new(ownership::global(), Box::new(LiveBinding)))
}

/// The production close of a typed walk (its `NativeWalk`, at the walk's close on the game's CPU): claims its packets for
/// the native frame reader's judgement, and settles every earlier claim a reader judged. `span` is the command bytes the
/// walk wrote and `read` gives them as the walk sees them now. A refusal keeps its name; nothing is recorded or withheld.
pub(in crate::gpu::native_pass) fn close_walk<R>(
    walk: &NativeWalk<'_>, span: Range<u64>, read: impl Fn(u64, &mut [u8]) -> Option<R>,
) -> Result<(), NotOwned> {
    if !walk.family.fits() {
        return Err(NotOwned::reason("claim_family"));
    }
    closer().close(walk, span, read)
}

/// The production close's counts (`close_walk`). Handling results only.
pub(in crate::gpu::native_pass) fn close_line() -> String {
    closer().line()
}

fn ticket_into<R>(
    ledger: &Ledger, walk: &NativeWalk<'_>, span: Range<u64>, read: impl Fn(u64, &mut [u8]) -> Option<R>,
) -> Result<Ticket, NotOwned> {
    if !walk.family.fits() {
        return Err(NotOwned::reason("claim_family"));
    }
    let Field::Read { value: title, .. } = walk.identity else { return Err(NotOwned::reason("walk_identity")) };
    let len = span.end.checked_sub(span.start)
        .filter(|&len| len > 0 && len <= ownership::SPAN_BYTES && (span.start | len) & 3 == 0)
        .ok_or(NotOwned::reason("claim_span"))?;
    if walk.members.is_empty() || walk.members.len() > ownership::CLAIM_DRAWS {
        return Err(NotOwned::reason("claim_draws"));
    }
    let mut draws = Vec::with_capacity(walk.members.len());
    for member in walk.members {
        let (Field::Read { value: offset, .. }, Field::Read { value: draw, .. }) = (&member.offset, &member.draw) else {
            return Err(NotOwned::reason("claim_member_unread"));
        };
        if member.walk != title {
            return Err(NotOwned::reason("claim_member_other_walk"));
        }
        draws.push(ownership::DrawKey { base: draw.base, offset: *offset });
    }
    let mut bytes = vec![0u8; len as usize];
    read(span.start, &mut bytes).ok_or(NotOwned::reason("claim_span_unread"))?;
    let stamp = ownership::stamp(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
    let serial = ledger.claim_serial(ownership::Claim { title: title_words(title), span, stamp, draws }).map_err(NotOwned::reason)?;
    Ok(Ticket { walk: title, serial })
}

/// A walk's packets released to the direct recorder by their owner. One walk, used once.
pub(in crate::gpu::native_pass) struct Handed {
    walk: WalkTitle,
}

impl Handed {
    pub(in crate::gpu::native_pass) fn take(owner: &dyn PacketOwner, walk: &NativeWalk<'_>) -> Result<Self, NotOwned> {
        let Field::Read { value, .. } = walk.identity else { return Err(NotOwned::reason("walk_identity")) };
        owner.release(value).map_err(|why| NotOwned::at("packets_owned", why, 0))?;
        Ok(Self { walk: value })
    }

    fn check(&self, walk: &NativeWalk<'_>) -> Result<(), NotOwned> {
        match walk.identity {
            Field::Read { value, .. } if value == self.walk => Ok(()),
            _ => Err(NotOwned::reason("handed_other_walk")),
        }
    }
}

/// A walk selected with every binding resolved, and not recorded (its data is in the caller's `Scratch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Prepared {
    pub runs: usize,
    pub members: usize,
    pub rendering: Rendering,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Bridged {
    OtherFamily,
    Refused(NotOwned),
    Prepared(Prepared),
}

/// A recorded walk keeps its sealed homes (`Sealed::retire`) until its submission completes.
pub(super) struct Recorded {
    pub outcome: Outcome,
    pub sealed: Option<Sealed>,
}

const PREPARED: usize = 0;
const REFUSED: usize = 1;
const RECORDED: usize = 2;
/// Walks prepared and not recorded, refused, and recorded on a released owner's packets. Handling results only.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(in crate::gpu::native_pass) fn line() -> String {
    let [prepared, refused, recorded] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    format!("NPASS DIRECT_BRIDGE prepared_unrecorded={prepared} refused={refused} recorded={recorded}")
}

/// The live walk's selection, with nothing recorded.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_pass) fn prepare<F: Freshness>(
    walk: &NativeWalk<'_>, table: &[DefaultRow; 10], window: Window, mode: Mode, caps: Capabilities, live: Live<'_, F>,
    scratch: &mut Scratch, counts: &mut ThreadCounts,
) -> Bridged {
    if !walk.family.fits() {
        return Bridged::OtherFamily;
    }
    match with_live(walk, live, |store, sealed| prepare_with(walk, table, window, mode, caps, store, sealed, scratch, counts)) {
        Ok(bridged) => bridged,
        Err(reason) => Bridged::Refused(refused(counts, reason, None)),
    }
}

/// The live walk selected and recorded at once, on packets their owner released.
#[allow(clippy::too_many_arguments)]
pub(super) fn record<F: Freshness>(
    walk: &NativeWalk<'_>, table: &[DefaultRow; 10], window: Window, mode: Mode, caps: Capabilities, live: Live<'_, F>,
    handed: Handed, sink: &mut impl Sink, scratch: &mut Scratch, upload: &mut impl Upload, counts: &mut ThreadCounts,
) -> Recorded {
    if !walk.family.fits() {
        return Recorded { outcome: Outcome::OtherFamily, sealed: None };
    }
    if let Err(reason) = handed.check(walk) {
        return not_recorded(counts, reason);
    }
    let recorded = with_live(walk, live, |store, sealed| {
        record_with(walk, table, window, mode, caps, store, sealed, handed, sink, scratch, upload, counts)
    });
    recorded.unwrap_or_else(|reason| not_recorded(counts, reason))
}

/// Seals the reader's homes and the store against its native ordering for one walk.
fn with_live<F: Freshness, R>(
    walk: &NativeWalk<'_>, live: Live<'_, F>, then: impl FnOnce(&StoreSource<'_, '_>, Sealed) -> R,
) -> Result<R, NotOwned> {
    let align = device_align()?;
    let ordering = live.order;
    let sealed = live.seal_at(align)?;
    let mut guest = Guest::new();
    let mut order = NativeOrder::new(ordering);
    let store = StoreSource::seal(walk, &mut guest, Some(&mut order))?;
    Ok(then(&store, sealed))
}

fn refused(counts: &mut ThreadCounts, reason: NotOwned, missed: Option<ProgramShape>) -> NotOwned {
    COUNTS[REFUSED].fetch_add(1, Relaxed);
    counts.returned(reason, missed);
    reason
}

fn not_recorded(counts: &mut ThreadCounts, reason: NotOwned) -> Recorded {
    Recorded { outcome: Outcome::NotOwned(refused(counts, reason, None)), sealed: None }
}

/// `walk::select` over the sealed homes, with nothing open: a resolver refusal carries the home's own name.
#[allow(clippy::too_many_arguments)]
fn select_sealed(
    walk: &NativeWalk<'_>, table: &[DefaultRow; 10], window: Window, mode: Mode, caps: Capabilities,
    store: &impl ProgramSource, sealed: &Sealed, open: Option<Rendering>, scratch: &mut Scratch, price: &mut Price,
    missed: &mut Option<ProgramShape>,
) -> Result<Selected, NotOwned> {
    select(walk, table, window, mode, caps, store, sealed, open, scratch, price, missed).map_err(|reason| {
        match sealed.last_miss() {
            Some(miss) if reason.field.starts_with("resolver_") => NotOwned::at(reason.field, miss, 0),
            _ => reason,
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_with(
    walk: &NativeWalk<'_>, table: &[DefaultRow; 10], window: Window, mode: Mode, caps: Capabilities,
    store: &impl ProgramSource, sealed: Sealed, scratch: &mut Scratch, counts: &mut ThreadCounts,
) -> Bridged {
    let mut price = Price::new(window.priced);
    let mut missed = None;
    match select_sealed(walk, table, window, mode, caps, store, &sealed, None, scratch, &mut price, &mut missed) {
        Ok(selected) => {
            COUNTS[PREPARED].fetch_add(1, Relaxed);
            Bridged::Prepared(Prepared { runs: walk.runs.len(), members: walk.members.len(), rendering: selected.rendering })
        }
        Err(reason) => Bridged::Refused(refused(counts, reason, missed)),
    }
}

#[allow(clippy::too_many_arguments)]
fn record_with(
    walk: &NativeWalk<'_>, table: &[DefaultRow; 10], window: Window, mode: Mode, caps: Capabilities,
    store: &impl ProgramSource, sealed: Sealed, handed: Handed, sink: &mut impl Sink, scratch: &mut Scratch,
    upload: &mut impl Upload, counts: &mut ThreadCounts,
) -> Recorded {
    if let Err(reason) = handed.check(walk) {
        return not_recorded(counts, reason);
    }
    let mut price = Price::new(window.priced);
    let mut missed = None;
    let open = sink.open_rendering();
    let selected = match select_sealed(walk, table, window, mode, caps, store, &sealed, open, scratch, &mut price, &mut missed) {
        Ok(selected) => selected,
        Err(reason) => return Recorded { outcome: Outcome::NotOwned(refused(counts, reason, missed)), sealed: None },
    };
    match record_prepared(walk, selected, window, mode, caps, sink, scratch, upload, counts, price) {
        Outcome::Owned => {
            COUNTS[RECORDED].fetch_add(1, Relaxed);
            Recorded { outcome: Outcome::Owned, sealed: Some(sealed) }
        }
        outcome => {
            // `record_prepared` counted the refusal by name.
            COUNTS[REFUSED].fetch_add(1, Relaxed);
            Recorded { outcome, sealed: None }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use ash::vk::{self, Handle};

    use super::super::bindings::*;
    use super::super::derive::DerivedMember;
    use super::super::draw::Draw;
    use super::super::emit::Command;
    use super::super::record_tests::{Fixture, resolved_defaults};
    use super::super::live_resources::{AttachmentHome, BufferHome, Content, refusal};
    use super::super::ring::Uploaded;
    use super::super::shaders::GraphicsShaders;
    use super::super::walk::IndexBinding;
    use super::*;
    use crate::gpu::native_frame::compute::GuestRange;
    use crate::gpu::native_frame::issue::seam::RangeMark;

    const CAPS: Capabilities = Capabilities {
        geometry_shader: true,
        depth_bounds: true,
        depth_clamp: true,
        depth_bias_clamp: true,
        depth_clip: true,
        alpha_to_one: true,
        logic_op: true,
        max_indirect_count: 64,
        draw_indirect_first_instance: true,
        fill_mode_non_solid: true,
        wide_lines: true,
        legacy_vertex_attributes: false, depth_range_unrestricted: true, depth_clip_control: false, provoking_last: false, depth_clamp_control: false, list_restart: false, index_uint8: false, depth_bias_float: false, large_points: false, point_size_range: [1.0, 1.0], line_bresenham: false, line_rectangular: false,
        ..Capabilities::OFF
    };
    const WINDOW: Window = Window { flip: 25, priced: false, max_push: 32, ubo_align: 64 };
    /// The stream's raw V# (OOB_SELECT 3, format 4): 0x100 bytes at guest 0x6000.
    const STREAM: [u32; 4] = [0x6000, 0, 0x100, 0x3000_4000];

    /// One vertex stage: SGPR 0 from slot 1, and the stream's buffer at binding 1 with its info at 32.
    struct Store;

    impl ProgramSource for Store {
        fn lookup(&self, key: ProgramShape) -> Option<Program<'_>> {
            Some(Program {
                shaders: GraphicsShaders {
                    vertex: vk::ShaderEXT::from_raw(key.vs_hash),
                    geometry: vk::ShaderEXT::null(),
                    fragment: vk::ShaderEXT::from_raw(key.ps_hash),
                },
                set_layout: vk::DescriptorSetLayout::from_raw(100),
                pipeline_layout: vk::PipelineLayout::from_raw(101),
                plan: ProgramPlan {
                    vertex: StagePlan {
                        code_hash: 0x1000, dwords: 40, iface: super::super::plan::SgprIface::Push { pc: 0 }, sgpr_binding: 0,
                        words: &[SgprWord { dst: 0, src: Word::Slot { bit: 1, byte: 0 } }],
                        resources: &[ResourceRead {
                            kind: ResourceKind::Buffer, location: ResourceLocation::Stream { entry: 2 }, binding: 1,
                            info_dst: Some(32), written: Some(false), global: Some(false),
                        }],
                    },
                    pixel: None,
                    empty_vertex_input: true,
                    reads_draw_index: false,
                },
            })
        }
    }

    /// Pages of `changed` moved after every stamp.
    struct Fresh {
        changed: Option<(u64, u64)>,
    }

    impl Freshness for Fresh {
        fn unchanged(&self, base: u64, len: u64, _stamp: u64) -> bool {
            self.changed.is_none_or(|(start, end)| end <= base || base + len <= start)
        }
        fn device_written(&self, _base: u64, _len: u64) -> bool {
            false
        }
    }

    const CLEAN: Fresh = Fresh { changed: None };

    fn fixture() -> Fixture {
        let mut f = Fixture::new(2);
        // Stream zero carries the walk's original inline index. Entries
        // one and nine are aliases. Use a separate vertex attribute slot.
        let Field::Read { value, .. } = &mut f.runs[0].stream else { panic!("fixture stream missing") };
        value.vsharp[2] = STREAM;
        f
    }

    /// The fixture's homes: index bytes at 0x2000, the stream at 0x6000 and the depth target (view 10, backing 20).
    fn residents(depth: bool) -> Residents {
        let mut r = Residents::default();
        r.buffer(BufferHome { base: 0x2000, len: 0x1000, buffer: vk::Buffer::from_raw(7), offset: 0, content: Content::Guest { stamp: 1 } });
        r.buffer(BufferHome { base: 0x6000, len: 0x1000, buffer: vk::Buffer::from_raw(8), offset: 0x40, content: Content::Guest { stamp: 1 } });
        if depth {
            r.attachment(AttachmentHome {
                view: vk::ImageView::from_raw(10), backing: 20, format: vk::Format::D32_SFLOAT,
                aspects: vk::ImageAspectFlags::DEPTH, layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            });
        }
        r
    }

    fn sealed(depth: bool, fresh: &Fresh) -> Sealed {
        residents(depth).seal(fresh, 0, 16).unwrap()
    }

    #[derive(Default)]
    struct OpSink {
        ops: Vec<&'static str>,
        open: Option<Rendering>,
        draws: usize,
    }

    impl Sink for OpSink {
        fn open_rendering(&self) -> Option<Rendering> { self.open }
        fn room(&self, _: usize, _: usize) -> Result<(), NotOwned> { Ok(()) }
        fn begin_rendering(&mut self, r: Rendering) { self.open = Some(r); self.ops.push("begin"); }
        fn bind(&mut self, _: GraphicsShaders) { self.ops.push("bind"); }
        fn state(&mut self, _: Command) { self.ops.push("state"); }
        fn descriptors(&mut self, _: vk::PipelineLayout, d: &[Descriptor], _: Uploaded) {
            assert!(matches!(d, [Descriptor::Sgpr(0, _), Descriptor::Buffer(1, info)] if info.buffer.as_raw() == 8));
            self.ops.push("descriptors");
        }
        fn push_bases(&mut self, _: vk::PipelineLayout, _: [u32; 2]) { self.ops.push("push"); }
        fn index(&mut self, index: IndexBinding) {
            assert_eq!(index.buffer.as_raw(), 7);
            self.ops.push("index");
        }
        fn draw(&mut self, _: Draw) { self.draws += 1; self.ops.push("draw"); }
        fn invalidate_graphics_binds(&mut self) { self.ops.push("invalidate"); }
    }

    #[derive(Default)]
    struct CountUpload {
        staged: Cell<u32>,
    }

    impl Upload for CountUpload {
        fn stage(&mut self, _: u64, sgpr: &[u32], card: Option<&[DerivedMember]>, _: &mut Price) -> Result<Uploaded, NotOwned> {
            assert!(card.is_none());
            assert_eq!(sgpr[0], 0x04030201);
            self.staged.set(self.staged.get() + 1);
            Ok(Uploaded { sgpr: vk::Buffer::from_raw(3), sgpr_base: 128, sgpr_range: 65536, ..Uploaded::default() })
        }
    }

    struct Owner(Result<(), &'static str>);

    impl PacketOwner for Owner {
        fn release(&self, walk: WalkTitle) -> Result<(), &'static str> {
            assert_eq!(walk.cb, 5);
            self.0
        }
    }

    const RELEASED: Owner = Owner(Ok(()));

    fn prepared(f: &Fixture, sealed: Sealed, scratch: &mut Scratch) -> Bridged {
        let table = resolved_defaults();
        prepare_with(&f.walk(), &table, WINDOW, Mode::Expanded, CAPS, &Store, sealed, scratch, &mut ThreadCounts::default())
    }

    #[test]
    fn a_vertex_attribute_over_the_inline_index_still_refuses() {
        let mut f = fixture();
        let Field::Read { value, .. } = &mut f.runs[0].stream else { panic!("fixture stream missing") };
        value.vsharp[0] = STREAM;
        let mut scratch = Scratch::new();
        assert!(matches!(prepared(&f, sealed(true, &CLEAN), &mut scratch),
            Bridged::Refused(NotOwned { field: "stream.selection", trace: "stream_inline_index", .. })));
        assert!(scratch.prepared.is_empty());
    }

    #[test]
    fn a_walk_is_selected_through_its_sealed_homes_with_nothing_recorded() {
        let f = fixture();
        let mut scratch = Scratch::new();
        let Bridged::Prepared(p) = prepared(&f, sealed(true, &CLEAN), &mut scratch) else { panic!("not prepared") };
        assert_eq!((p.runs, p.members), (1, 2));
        assert_eq!(p.rendering.depth_stencil.map(|(view, _)| view.handle.as_raw()), Some(10));
        // The run's own words and its stream home's binding: buffer 8 bound at 0x40, bias 0, 0x100 bytes.
        assert_eq!(scratch.prepared.len(), 1);
        assert_eq!(scratch.sgpr[0], 0x04030201);
        assert_eq!(&scratch.sgpr[32..36], &[0, 0, 0x100, u32::MAX]);
    }

    #[test]
    fn a_changed_home_or_a_missing_target_refuses_by_the_home_name() {
        let f = fixture();
        let mut scratch = Scratch::new();
        let moved = Fresh { changed: Some((0x6000, 0x6010)) };
        assert_eq!(
            prepared(&f, sealed(true, &moved), &mut scratch),
            Bridged::Refused(NotOwned::at("resolver_buffer", refusal::GUEST_CHANGED, 0)),
        );
        assert_eq!(
            prepared(&f, sealed(false, &CLEAN), &mut scratch),
            Bridged::Refused(NotOwned::at("resolver_attachment", refusal::ATTACHMENT_MISSING, 0)),
        );
    }

    #[test]
    fn a_released_walk_records_its_selected_draws_and_keeps_its_homes() {
        let f = fixture();
        let walk = f.walk();
        let (mut sink, mut upload, mut scratch) = (OpSink::default(), CountUpload::default(), Scratch::new());
        let handed = Handed::take(&RELEASED, &walk).unwrap();
        let recorded = record_with(
            &walk, &resolved_defaults(), WINDOW, Mode::Expanded, CAPS, &Store, sealed(true, &CLEAN), handed, &mut sink,
            &mut scratch, &mut upload, &mut ThreadCounts::default(),
        );
        assert_eq!(recorded.outcome, Outcome::Owned);
        assert!(recorded.sealed.is_some());
        assert_eq!(upload.staged.get(), 1);
        assert_eq!(sink.ops.first(), Some(&"begin"));
        assert_eq!(sink.ops.last(), Some(&"invalidate"));
        assert!(sink.ops.contains(&"descriptors") && sink.ops.contains(&"index"));
        assert!(sink.draws >= 1);
    }

    #[test]
    fn packets_their_owner_keeps_are_never_recorded() {
        let mut f = fixture();
        // The owner refuses: no hand-over.
        let kept = Owner(Err("reader_records_walk"));
        assert_eq!(Handed::take(&kept, &f.walk()).err(), Some(NotOwned::at("packets_owned", "reader_records_walk", 0)));
        // A hand-over for one walk does not record another.
        let handed = Handed::take(&RELEASED, &f.walk()).unwrap();
        let mut other = fixture();
        if let Field::Read { value, .. } = &mut other.identity { value.context += 1; }
        let (mut sink, mut upload, mut scratch) = (OpSink::default(), CountUpload::default(), Scratch::new());
        let recorded = record_with(
            &other.walk(), &resolved_defaults(), WINDOW, Mode::Expanded, CAPS, &Store, sealed(true, &CLEAN), handed, &mut sink,
            &mut scratch, &mut upload, &mut ThreadCounts::default(),
        );
        assert_eq!(recorded.outcome, Outcome::NotOwned(NotOwned::reason("handed_other_walk")));
        assert!(recorded.sealed.is_none() && sink.ops.is_empty() && upload.staged.get() == 0);
        // A refused selection records and stages nothing either.
        let handed = Handed::take(&RELEASED, &f.walk()).unwrap();
        let recorded = record_with(
            &f.walk(), &resolved_defaults(), WINDOW, Mode::Expanded, CAPS, &Store, sealed(false, &CLEAN), handed, &mut sink,
            &mut scratch, &mut upload, &mut ThreadCounts::default(),
        );
        assert!(matches!(recorded.outcome, Outcome::NotOwned(r) if r.trace == refusal::ATTACHMENT_MISSING));
        assert!(sink.ops.is_empty() && upload.staged.get() == 0);
        // A walk without identity cannot be handed over.
        f.identity = Field::unreadable("walk.identity", "fixture_missing", 0);
        assert_eq!(Handed::take(&RELEASED, &f.walk()).err(), Some(NotOwned::reason("walk_identity")));
    }

    #[test]
    fn a_closed_walk_claims_its_packets_and_the_reader_keeps_them() {
        let f = fixture();
        let ledger: &'static Ledger = Box::leak(Box::default());
        let bytes: Vec<u8> = (0..40u8).collect();
        let read = |at: u64, out: &mut [u8]| (at == 0x8000 && out.len() == bytes.len()).then(|| out.copy_from_slice(&bytes));
        claim_into(ledger, &f.walk(), 0x8000..0x8028, read).unwrap();
        assert_eq!(ledger.count("claimed"), 1);
        // The reader records the claimed walk's packets itself: no hand-over.
        assert_eq!(
            Handed::take(&ReaderOwner(ledger), &f.walk()).err(),
            Some(NotOwned::at("packets_owned", ownership::READER_RECORDS, 0)),
        );
    }

    #[test]
    fn a_walk_with_an_unread_member_or_unreadable_bytes_claims_nothing() {
        let mut f = fixture();
        let ledger: &'static Ledger = Box::leak(Box::default());
        let read = |_: u64, out: &mut [u8]| Some(out.fill(0));
        assert_eq!(claim_into(ledger, &f.walk(), 0x8000..0x8002, read), Err(NotOwned::reason("claim_span")));
        assert_eq!(
            claim_into(ledger, &f.walk(), 0x8000..0x8028, |_: u64, _: &mut [u8]| None::<()>),
            Err(NotOwned::reason("claim_span_unread")),
        );
        f.members[1].draw = Field::unreadable("argument.words", "fixture_missing", 0);
        assert_eq!(claim_into(ledger, &f.walk(), 0x8000..0x8028, read), Err(NotOwned::reason("claim_member_unread")));
        assert_eq!(ledger.count("claimed"), 0);
        assert_eq!(Handed::take(&ReaderOwner(ledger), &f.walk()).err(), Some(NotOwned::at("packets_owned", "claim_missing", 0)));
    }

    /// An ordering with no history: anything that reached it would refuse.
    struct NoHistory;

    impl OrderView for NoHistory {
        fn slot(&self) -> usize { 0 }
        fn mark(&self) -> Option<RangeMark> { None }
        fn unchanged(&self, _: GuestRange, _: RangeMark) -> Option<bool> { None }
        fn writers(&self, _: GuestRange) -> Vec<(usize, u64)> { Vec::new() }
        fn done(&self, _: usize) -> u64 { 0 }
        fn effect_pending(&self, _: GuestRange, _: &[u8]) -> bool { true }
        fn book(&self, _: GuestRange) -> Option<&'static str> { None }
    }

    /// An ordering of queue slot `.0` with no history.
    struct OnSlot(usize);

    impl OrderView for OnSlot {
        fn slot(&self) -> usize { self.0 }
        fn mark(&self) -> Option<RangeMark> { None }
        fn unchanged(&self, _: GuestRange, _: RangeMark) -> Option<bool> { None }
        fn writers(&self, _: GuestRange) -> Vec<(usize, u64)> { Vec::new() }
        fn done(&self, _: usize) -> u64 { 0 }
        fn effect_pending(&self, _: GuestRange, _: &[u8]) -> bool { true }
        fn book(&self, _: GuestRange) -> Option<&'static str> { None }
    }

    const SPAN: u64 = 0x4_0000_8000;

    /// The fixture walk's packets: a NOP and one DRAW_INDEX_INDIRECT per member at its offset (0, 20).
    fn packets() -> Vec<u32> {
        use crate::hle::libs::agc_cmd::op;
        let header = |opcode: u32, payload: u32| (3 << 30) | ((payload - 1) << 16) | (opcode << 8);
        let mut w = vec![header(op::NOP, 1), 0];
        for offset in [0, 20] {
            w.extend([header(op::DRAW_INDEX_INDIRECT, 4), offset, 0, 0, 0]);
        }
        w
    }

    /// The fixture walk claims `words`; the ticket.
    fn ticket(ledger: &Ledger, walk: &NativeWalk<'_>, words: &[u32]) -> Ticket {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let read = |at: u64, out: &mut [u8]| (at == SPAN && out.len() == bytes.len()).then(|| out.copy_from_slice(&bytes));
        ticket_into(ledger, walk, SPAN..SPAN + bytes.len() as u64, read).unwrap()
    }

    /// The native frame reader's tracker reaches the draws of `words` with the indirect base `base`, standing at `point`.
    fn reach(ledger: &Ledger, words: &[u32], base: u64, point: ownership::QueuePoint) {
        use crate::hle::libs::agc_cmd::op;
        let host = crate::gpu::native_frame::SparseHost::new();
        host.put(SPAN, words);
        let mut tracker = ownership::Tracker::default();
        for (i, at) in [(3usize, SPAN + 8), (8, SPAN + 28)] {
            let visit = ownership::Visit { at, opcode: op::DRAW_INDEX_INDIRECT, offset: Some(words[i]), base, predicated: false };
            tracker.draw(ledger, &host, visit, &|| point);
        }
        tracker.end(ledger);
    }

    const ON_GFX: ownership::QueuePoint = ownership::QueuePoint { queue: crate::gpu::GFX, timeline: Some((0, 41)) };

    #[test]
    fn the_walk_is_ordered_on_the_queue_whose_reader_proved_its_packets() {
        let f = fixture();
        let walk = f.walk();
        let ledger: &'static Ledger = Box::leak(Box::default());
        let words = packets();
        let ticket = ticket(ledger, &walk, &words);
        reach(ledger, &words, 0x2000, ON_GFX);
        let owner = owner_in(ledger, &ticket, &walk).unwrap();
        assert_eq!(
            owner,
            QueueOwner { queue: crate::gpu::GFX, slot: 0, ordered_through: 41, span: SPAN..SPAN + 4 * words.len() as u64, draws: 2 },
        );
        // The owner's queue ordering is accepted and seals against the owner's tick, never a caller's.
        let view = OnSlot(0);
        let live = Live::at_owner(&view, residents(true), &CLEAN, &owner).unwrap();
        assert_eq!((live.order.slot(), live.ordered_through), (0, 41));
        // The reader recorded those draws itself: still no hand-over.
        assert_eq!(
            Handed::take(&ReaderOwner(ledger), &walk).err(),
            Some(NotOwned::at("packets_owned", ownership::READER_RECORDED, 0)),
        );
    }

    #[test]
    fn no_queue_owns_a_walk_unreached_refused_untimed_or_of_another_claim() {
        let f = fixture();
        let walk = f.walk();
        let words = packets();
        // Filed, no reader reached it yet.
        let ledger: &'static Ledger = Box::leak(Box::default());
        let first = ticket(ledger, &walk, &words);
        assert_eq!(owner_in(ledger, &first, &walk), Err(NotOwned::reason(ownership::CLAIM_UNREACHED)));
        // Judged exact; the same title's next claim (the next frame) has no owner from the first judgement.
        reach(ledger, &words, 0x2000, ON_GFX);
        let next = ticket(ledger, &walk, &words);
        assert_eq!(owner_in(ledger, &next, &walk), Err(NotOwned::reason(ownership::CLAIM_UNREACHED)));
        // The ticket of another walk.
        let mut other = fixture();
        if let Field::Read { value, .. } = &mut other.identity { value.context += 1; }
        assert_eq!(owner_in(ledger, &first, &other.walk()), Err(NotOwned::reason("ticket_other_walk")));
        // The reader's indirect base is not the members' record base: refused by the reader's own name.
        let ledger: &'static Ledger = Box::leak(Box::default());
        let t = ticket(ledger, &walk, &words);
        reach(ledger, &words, 0x2100, ON_GFX);
        assert_eq!(owner_in(ledger, &t, &walk), Err(NotOwned::at("queue_owner", "draw_base", 0)));
        // A reader with no native timeline gives no slot and no tick.
        let ledger: &'static Ledger = Box::leak(Box::default());
        let t = ticket(ledger, &walk, &words);
        reach(ledger, &words, 0x2000, ownership::QueuePoint { queue: crate::gpu::GFX, timeline: None });
        assert_eq!(owner_in(ledger, &t, &walk), Err(NotOwned::reason("owner_no_timeline")));
        // An ordering of another queue than the owner's is refused before anything is sealed.
        let ledger: &'static Ledger = Box::leak(Box::default());
        let t = ticket(ledger, &walk, &words);
        reach(ledger, &words, 0x2000, ON_GFX);
        let owner = owner_in(ledger, &t, &walk).unwrap();
        let view = OnSlot(1);
        assert_eq!(Live::at_owner(&view, residents(true), &CLEAN, &owner).err(), Some(NotOwned::reason(cause::OTHER_QUEUE)));
    }

    #[test]
    fn the_live_entry_refuses_without_a_device_and_another_family_is_left_alone() {
        if crate::gpu::vk::try_ctx().is_some() { return; }
        let mut f = fixture();
        let live = || Live { order: &NoHistory, residents: residents(true), fresh: &CLEAN, ordered_through: 0 };
        let mut scratch = Scratch::new();
        let table = resolved_defaults();
        assert_eq!(
            prepare(&f.walk(), &table, WINDOW, Mode::Expanded, CAPS, live(), &mut scratch, &mut ThreadCounts::default()),
            Bridged::Refused(NotOwned::reason("device_unavailable")),
        );
        assert!(scratch.prepared.is_empty());
        f.family.kind = 1;
        assert_eq!(
            prepare(&f.walk(), &table, WINDOW, Mode::Expanded, CAPS, live(), &mut scratch, &mut ThreadCounts::default()),
            Bridged::OtherFamily,
        );
    }

    /// An owner binding whose homes are the fixture's (or refused by `residents`) and whose ordering, when reachable, is
    /// that of queue slot `slot`.
    struct Binding {
        residents: Result<(), &'static str>,
        slot: Option<usize>,
    }

    impl OwnerBinding for Binding {
        fn residents(&self) -> Result<Residents, &'static str> {
            self.residents.map(|()| residents(true))
        }
        fn ordered(&self, owner: &QueueOwner, residents: Residents) -> Option<Result<(), NotOwned>> {
            let view = OnSlot(self.slot?);
            Some(Live::at_owner(&view, residents, &CLEAN, owner).map(drop))
        }
    }

    fn closer_with(residents: Result<(), &'static str>, slot: Option<usize>) -> (&'static Ledger, Closer) {
        let ledger: &'static Ledger = Box::leak(Box::default());
        (ledger, Closer::new(ledger, Box::new(Binding { residents, slot })))
    }

    /// The fixture walk closes on `words` at `SPAN`.
    fn close_on(closer: &Closer, walk: &NativeWalk<'_>, words: &[u32]) -> Result<(), NotOwned> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let read = |at: u64, out: &mut [u8]| (at == SPAN && out.len() == bytes.len()).then(|| out.copy_from_slice(&bytes));
        closer.close(walk, SPAN..SPAN + bytes.len() as u64, read)
    }

    #[test]
    fn a_closed_walk_settles_on_its_proven_owner_and_its_draws_stay_the_readers() {
        let f = fixture();
        let walk = f.walk();
        let words = packets();
        let (ledger, closer) = closer_with(Ok(()), Some(0));
        close_on(&closer, &walk, &words).unwrap();
        assert_eq!((closer.count(CLOSED), closer.open.lock().len(), ledger.count("claimed")), (1, 1, 1));
        // Unreached: the claim waits, nothing is judged, bound or asked.
        closer.settle();
        assert_eq!((closer.open.lock().len(), closer.count(OWNER_PROVEN), closer.count(HANDOVER_REFUSED)), (1, 0, 0));
        // The reader of slot 0 reaches the packets exactly; the next close settles that claim from its own judgement.
        reach(ledger, &words, 0x2000, ON_GFX);
        close_on(&closer, &walk, &words).unwrap();
        assert_eq!((closer.count(OWNER_PROVEN), closer.count(BIND_ORDERED)), (1, 1));
        // The reader recorded those draws: the hand-over is refused and nothing is handed.
        assert_eq!((closer.count(HANDOVER_REFUSED), closer.count(HANDOVER_UNTAKEN)), (1, 0));
        assert_eq!(closer.named("handover", ownership::READER_RECORDED), 1);
        // The next frame's claim waits for its own reader; the first judgement never answers for it.
        assert_eq!((closer.open.lock().len(), closer.count(OWNER_PROVEN)), (1, 1));
        closer.settle();
        assert_eq!(closer.count(OWNER_PROVEN), 1);
        assert!(closer.line().contains(" owner_proven=1 bind_residents_refused=0 bind_order_unreachable=0 bind_order_refused=0 bind_ordered=1 "));
    }

    #[test]
    fn nothing_is_bound_or_asked_without_a_proven_owner() {
        let f = fixture();
        let walk = f.walk();
        let words = packets();
        // The reader's indirect base is not the members' record base: refused by the reader's own name.
        let (ledger, closer) = closer_with(Ok(()), Some(0));
        close_on(&closer, &walk, &words).unwrap();
        reach(ledger, &words, 0x2100, ON_GFX);
        closer.settle();
        assert_eq!((closer.count(OWNER_REFUSED), closer.count(OWNER_PROVEN), closer.count(HANDOVER_REFUSED)), (1, 0, 0));
        assert_eq!((closer.named("queue_owner", "draw_base"), closer.open.lock().len()), (1, 0));
        // A reader with no native timeline: no slot or tick is made up.
        let (ledger, closer) = closer_with(Ok(()), Some(0));
        close_on(&closer, &walk, &words).unwrap();
        reach(ledger, &words, 0x2000, ownership::QueuePoint { queue: crate::gpu::GFX, timeline: None });
        closer.settle();
        assert_eq!((closer.named("owner_no_timeline", "owner_no_timeline"), closer.count(OWNER_PROVEN)), (1, 0));
        // Superseded before any reader reached it: missing, never another claim's judgement.
        let (ledger, closer) = closer_with(Ok(()), Some(0));
        close_on(&closer, &walk, &words).unwrap();
        let other = ownership::Claim { title: [9; 5], span: SPAN..SPAN + 4, stamp: 0, draws: vec![ownership::DrawKey { base: 0, offset: 0 }] };
        ledger.claim(other).unwrap();
        closer.settle();
        assert_eq!((closer.count(OWNER_MISSING), closer.count(OWNER_PROVEN), closer.open.lock().len()), (1, 0, 0));
        // Unreadable bytes claim nothing and leave nothing open.
        let (ledger, closer) = closer_with(Ok(()), Some(0));
        assert_eq!(
            closer.close(&walk, SPAN..SPAN + 40, |_: u64, _: &mut [u8]| None::<()>),
            Err(NotOwned::reason("claim_span_unread")),
        );
        assert_eq!((closer.count(CLOSE_REFUSED), closer.open.lock().len(), ledger.count("claimed")), (1, 0, 0));
    }

    #[test]
    fn a_proven_owner_binds_only_on_its_own_queue_with_live_homes() {
        let f = fixture();
        let walk = f.walk();
        let words = packets();
        let proven = |residents: Result<(), &'static str>, slot: Option<usize>| {
            let (ledger, closer) = closer_with(residents, slot);
            close_on(&closer, &walk, &words).unwrap();
            reach(ledger, &words, 0x2000, ON_GFX);
            closer.settle();
            assert_eq!((closer.count(OWNER_PROVEN), closer.count(HANDOVER_REFUSED), closer.count(HANDOVER_UNTAKEN)), (1, 1, 0));
            closer
        };
        // No live homes: refused by their own name, no ordering asked.
        let c = proven(Err(refusal::WINDOWS_UNAVAILABLE), Some(0));
        assert_eq!((c.count(BIND_RESIDENTS_REFUSED), c.count(BIND_ORDER_UNREACHABLE), c.count(BIND_ORDERED)), (1, 0, 0));
        assert_eq!(c.named("bind_residents", refusal::WINDOWS_UNAVAILABLE), 1);
        // The owner queue's ordering is not reachable: counted, never assumed.
        let c = proven(Ok(()), None);
        assert_eq!((c.count(BIND_ORDER_UNREACHABLE), c.count(BIND_ORDERED)), (1, 0));
        // Another queue's ordering is refused by name.
        let c = proven(Ok(()), Some(1));
        assert_eq!((c.count(BIND_ORDER_REFUSED), c.count(BIND_ORDERED)), (1, 0));
        assert_eq!(c.named(cause::OTHER_QUEUE, cause::OTHER_QUEUE), 1);
        // The production binding reaches no owner ordering yet.
        let owner = QueueOwner { queue: crate::gpu::GFX, slot: 0, ordered_through: 41, span: SPAN..SPAN + 44, draws: 2 };
        assert!(LiveBinding.ordered(&owner, residents(true)).is_none());
    }

    /// `reach`, with the reader's native ordering `order` asked at its entry (`Tracker::draw_ordered`).
    fn reach_ordered(ledger: &Ledger, words: &[u32], base: u64, point: ownership::QueuePoint, order: Option<OrderAt>) {
        use crate::hle::libs::agc_cmd::op;
        let host = crate::gpu::native_frame::SparseHost::new();
        host.put(SPAN, words);
        let mut tracker = ownership::Tracker::default();
        for (i, at) in [(3usize, SPAN + 8), (8, SPAN + 28)] {
            let visit = ownership::Visit { at, opcode: op::DRAW_INDEX_INDIRECT, offset: Some(words[i]), base, predicated: false };
            tracker.draw_ordered(ledger, &host, visit, &|| point, &|| order.clone());
        }
        tracker.end(ledger);
    }

    /// The fixture's homes with the production ordering (`LiveBinding`).
    struct Judging;

    impl OwnerBinding for Judging {
        fn residents(&self) -> Result<Residents, &'static str> {
            Ok(residents(true))
        }
        fn ordered(&self, owner: &QueueOwner, residents: Residents) -> Option<Result<(), NotOwned>> {
            LiveBinding.ordered(owner, residents)
        }
        fn ordered_at(&self, owner: &QueueOwner, order: Option<&OrderAt>, residents: Residents) -> Option<Result<(), NotOwned>> {
            LiveBinding.ordered_at(owner, order, residents)
        }
    }

    /// A live engine's gfx slot: its ordering and the batch recorded there now.
    fn gfx_order() -> (OrderAt, u64) {
        let (spine, arena) = ownership::test_engine::engine();
        let Ok(slot) = spine.attach(crate::gpu::GFX, "gfx") else { panic!("the gfx queue attaches") };
        let through = spine.recorded_through(slot);
        (OrderAt { arena, spine, slot }, through)
    }

    fn owner_on(slot: usize, ordered_through: u64) -> QueueOwner {
        QueueOwner { queue: crate::gpu::GFX, slot, ordered_through, span: SPAN..SPAN + 48, draws: 2 }
    }

    #[test]
    fn the_judged_live_ordering_binds_the_proven_owner_and_its_draws_stay_the_readers() {
        let (order, through) = gfx_order();
        let f = fixture();
        let walk = f.walk();
        let words = packets();
        let ledger: &'static Ledger = Box::leak(Box::default());
        let closer = Closer::new(ledger, Box::new(Judging));
        close_on(&closer, &walk, &words).unwrap();
        // The owner queue's reader reaches the packets exactly and keeps its own ordering with the judgement.
        let point = ownership::QueuePoint { queue: crate::gpu::GFX, timeline: Some((order.slot, through)) };
        reach_ordered(ledger, &words, 0x2000, point, Some(order.clone()));
        closer.settle();
        assert_eq!((closer.count(OWNER_PROVEN), closer.count(BIND_ORDERED), closer.count(BIND_ORDER_UNREACHABLE)), (1, 1, 0));
        // Bound, and still the reader's draws: the hand-over is refused, nothing is handed or granted.
        assert_eq!((closer.count(HANDOVER_REFUSED), closer.count(HANDOVER_UNTAKEN), closer.count(HANDOVER_UNBOUND)), (1, 0, 0));
        assert_eq!(closer.named("handover", ownership::READER_RECORDED), 1);
        assert!(closer.line().contains(" bind_ordered=1 handover_refused=1 handover_untaken=0 handover_unbound=0 "));
        // The same ordering, asked directly on the owner's slot and tick.
        assert_eq!(LiveBinding.ordered_at(&owner_on(order.slot, through), Some(&order), residents(true)), Some(Ok(())));
    }

    #[test]
    fn no_live_ordering_binds_unkept_of_another_slot_behind_the_owner_or_without_history() {
        let (order, through) = gfx_order();
        let at = |owner: QueueOwner, order: Option<&OrderAt>| LiveBinding.ordered_at(&owner, order, residents(true));
        // The judgement kept no ordering: unreachable, none assumed.
        assert_eq!(at(owner_on(order.slot, through), None), None);
        // Another queue's slot, and a slot past the timeline table.
        assert_eq!(at(owner_on(order.slot + 1, through), Some(&order)), Some(Err(NotOwned::reason(cause::OTHER_QUEUE))));
        let past = OrderAt { slot: crate::gpu::native_frame::submit::MAX_QUEUES, ..order.clone() };
        assert_eq!(at(owner_on(past.slot, through), Some(&past)), Some(Err(NotOwned::reason(cause::OTHER_QUEUE))));
        // A tick this timeline never recorded: not the timeline the judgement was read from.
        assert_eq!(at(owner_on(order.slot, through + 1), Some(&order)), Some(Err(NotOwned::reason(cause::TIMELINE_BEHIND))));
        // An ordering with no range history settles nothing.
        assert_eq!(owner_ordering(&NoHistory, 0, &owner_on(0, 0)), Err(NotOwned::reason(cause::HISTORY_UNAVAILABLE)));
        // Through the close: a reader that kept no ordering leaves the proven owner unbound and nothing is handed.
        let f = fixture();
        let walk = f.walk();
        let words = packets();
        let ledger: &'static Ledger = Box::leak(Box::default());
        let closer = Closer::new(ledger, Box::new(Judging));
        close_on(&closer, &walk, &words).unwrap();
        reach(ledger, &words, 0x2000, ON_GFX);
        closer.settle();
        assert_eq!((closer.count(OWNER_PROVEN), closer.count(BIND_ORDER_UNREACHABLE), closer.count(BIND_ORDERED)), (1, 1, 0));
        assert_eq!((closer.count(HANDOVER_REFUSED), closer.count(HANDOVER_UNTAKEN)), (1, 0));
        // An ordering of another slot than the reader's timeline is never kept, so it never binds.
        let ledger: &'static Ledger = Box::leak(Box::default());
        let closer = Closer::new(ledger, Box::new(Judging));
        close_on(&closer, &walk, &words).unwrap();
        let point = ownership::QueuePoint { queue: crate::gpu::GFX, timeline: Some((order.slot + 1, through)) };
        reach_ordered(ledger, &words, 0x2000, point, Some(order.clone()));
        closer.settle();
        assert_eq!((closer.count(OWNER_PROVEN), closer.count(BIND_ORDER_UNREACHABLE), closer.count(BIND_ORDERED)), (1, 1, 0));
    }

    /// The production ordering and seal (`LiveBinding::sealed_on`) over the fixture's homes, on the alignment given (None: the
    /// device's own).
    struct Sealing(Option<u64>);

    impl OwnerBinding for Sealing {
        fn residents(&self) -> Result<Residents, &'static str> {
            Ok(residents(true))
        }
        fn ordered(&self, owner: &QueueOwner, residents: Residents) -> Option<Result<(), NotOwned>> {
            LiveBinding.ordered(owner, residents)
        }
        fn sealed_at(&self, owner: &QueueOwner, order: Option<&OrderAt>, residents: Residents) -> Option<Result<Bound, NotOwned>> {
            LiveBinding::sealed_on(owner, order, residents, self.0)
        }
    }

    /// A closer over `binding`, whose walk's reader (on the gfx slot of a live test engine) kept its ordering with the judgement.
    fn judged_close(binding: impl OwnerBinding + 'static) -> Closer {
        let (order, through) = gfx_order();
        let f = fixture();
        let walk = f.walk();
        let words = packets();
        let ledger: &'static Ledger = Box::leak(Box::default());
        let closer = Closer::new(ledger, Box::new(binding));
        close_on(&closer, &walk, &words).unwrap();
        let point = ownership::QueuePoint { queue: crate::gpu::GFX, timeline: Some((order.slot, through)) };
        reach_ordered(ledger, &words, 0x2000, point, Some(order));
        closer.settle();
        closer
    }

    #[test]
    fn a_judged_ordering_is_the_homes_own_freshness_and_refuses_a_slot_or_tick_it_does_not_hold() {
        let (order, through) = gfx_order();
        let view = LiveOrder::judged(&order).unwrap();
        let live = Live::judged(&view, residents(true), &owner_on(order.slot, through)).unwrap();
        assert_eq!((live.order.slot(), live.ordered_through), (order.slot, through));
        // Another queue's slot, and a tick this timeline never recorded: refused before any home is sealed.
        assert_eq!(
            Live::judged(&view, residents(true), &owner_on(order.slot + 1, through)).err(),
            Some(NotOwned::reason(cause::OTHER_QUEUE)),
        );
        assert_eq!(
            Live::judged(&view, residents(true), &owner_on(order.slot, through + 1)).err(),
            Some(NotOwned::reason(cause::TIMELINE_BEHIND)),
        );
    }

    #[test]
    fn a_bound_owner_seals_its_homes_on_its_own_arena_with_no_recorder() {
        let closer = judged_close(Sealing(Some(16)));
        assert_eq!((closer.count(OWNER_PROVEN), closer.count(BIND_ORDERED)), (1, 1));
        assert_eq!((closer.count(SEALED), closer.count(SEAL_REFUSED)), (1, 0));
        // The fixture's buffers carry stamp 1, which this arena never took: not the game's bytes (the negative control). The
        // depth target needs no content and binds.
        assert_eq!((closer.count(HOMES_BOUND), closer.count(HOMES_REFUSED)), (1, 2));
        assert_eq!(closer.named("buffer", refusal::GUEST_CHANGED), 2);
        assert!(closer.line().contains(" sealed=1 seal_refused=0 homes_bound=1 homes_refused=2 "));
        // Sealing recorded nothing and handed nothing: the draws are still the reader's.
        assert_eq!((closer.count(HANDOVER_REFUSED), closer.count(HANDOVER_UNTAKEN), closer.count(HANDOVER_UNBOUND)), (1, 0, 0));
    }

    #[test]
    fn a_seal_is_counted_only_when_made_and_never_without_a_bound_ordering() {
        // A bad alignment: the ordering binds, the seal is refused as a whole and counts no home.
        let closer = judged_close(Sealing(Some(0)));
        assert_eq!((closer.count(BIND_ORDERED), closer.count(SEALED), closer.count(SEAL_REFUSED)), (1, 0, 1));
        assert_eq!(closer.named("seal", refusal::ALIGN), 1);
        assert_eq!((closer.count(HOMES_BOUND), closer.count(HOMES_REFUSED)), (0, 0));
        // Without a device the production alignment is unknown: none is assumed.
        if crate::gpu::vk::try_ctx().is_none() {
            let closer = judged_close(Sealing(None));
            assert_eq!((closer.count(SEALED), closer.count(SEAL_REFUSED)), (0, 1));
            assert_eq!(closer.named("seal", "device_unavailable"), 1);
        }
        // No ordering kept, another slot or a tick the timeline never reached: no seal is attempted at all.
        let (order, through) = gfx_order();
        let at = |owner: QueueOwner, order: Option<&OrderAt>| LiveBinding::sealed_on(&owner, order, residents(true), Some(16));
        assert!(at(owner_on(order.slot, through), None).is_none());
        assert_eq!(at(owner_on(order.slot + 1, through), Some(&order)).unwrap().err(), Some(NotOwned::reason(cause::OTHER_QUEUE)));
        assert_eq!(at(owner_on(order.slot, through + 1), Some(&order)).unwrap().err(), Some(NotOwned::reason(cause::TIMELINE_BEHIND)));
        // A binding that does not seal counts no seal, however well its ordering bound.
        let closer = judged_close(Judging);
        assert_eq!((closer.count(BIND_ORDERED), closer.count(SEALED), closer.count(SEAL_REFUSED)), (1, 0, 0));
    }
}
