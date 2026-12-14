//! Opt-in accounting of the first refusal of each live consumer call; the refusal books and execution decisions are unchanged.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write as _;
use std::ops::Bound;
use std::panic::Location;
use std::sync::OnceLock;

use super::super::compute::{At, GuestRange, cmd_name, refusal};
use super::super::regs::Regs;
use crate::gpu::native_pass::draw_sites;
use super::super::issue::seam::{LiveLatest, Unrun};
use super::super::issue::taint::TaintReason;
pub(super) use super::super::present::validation::attribute;
use super::super::present::validation::WriterAttribution;
use super::{End, Link, Refused, RefusedRing, is_reader};

const GROUP_CAP: usize = 128;
/// Commands whose lineage the census keeps for a blocked read to find (the oldest goes first).
const COMMAND_CAP: usize = 1 << 16;
const SPILL: usize = GROUP_CAP;
pub(super) const COPY_OF_UNRUN_SOURCE: &str = "cp_copy_of_unrun_source";

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_LIVE_REFUSAL_CENSUS").as_deref() == Ok("1"))
}

#[derive(Clone, Copy)]
pub(super) enum Command {
    Draw,
    Dispatch(u64),
    Cp,
    CpuRead,
}

impl Command {
    pub(super) fn program(self) -> u64 {
        match self {
            Self::Dispatch(program) => program,
            _ => 0,
        }
    }

    fn kind(self) -> usize {
        match self {
            Self::Draw => 0,
            Self::Dispatch(_) => 1,
            Self::Cp => 2,
            Self::CpuRead => 3,
        }
    }
}

/// A command as the game's queues number it: the key a blocked read names its blocking writer by.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Identity {
    queue: u32,
    seq: u64,
    packet: u64,
}

impl Identity {
    fn of(r: &Refused) -> Self {
        Self { queue: r.queue, seq: r.seq, packet: r.packet }
    }

    fn at(at: At) -> Self {
        Self { queue: at.queue, seq: at.seq, packet: at.packet }
    }

    /// A CP operation has no command number: nothing can name it.
    fn nameable(self) -> bool {
        self.seq != u64::MAX
    }
}

/// A GPU read the resource history refused because an earlier refused or unrun writer still blocks its bytes
/// (`live/visibility.rs`): the reader's command, the first address of the read and the blocking writer's command.
#[derive(Clone, Copy)]
struct BlockedRead {
    reader: Identity,
    addr: u64,
    writer: Identity,
}

thread_local! {
    // The reader's thread books its refusal right after the check that made this note.
    static BLOCKED_READ: Cell<Option<BlockedRead>> = const { Cell::new(None) };
}

/// Note which writer blocks a GPU read of the bytes at `addr`. The note serves the STOP chain (`take_blocker`) as well as the census:
/// one thread-local store per blocked read, and nothing is looked up here.
pub(super) fn note_blocked_read(reader: At, addr: u64, writer: At) {
    BLOCKED_READ.set(Some(BlockedRead { reader: Identity::at(reader), addr, writer: Identity::at(writer) }));
}

/// The blocking writer of the refused read of `addr` by the command `reader`, as (queue, seq, packet), if the history named one for exactly
/// this read. Takes the note. A note for another read stays where it is, and a note that no booking claims is overwritten by the next.
pub(super) fn take_blocker(reader: &At, addr: u64) -> Option<(u32, u64, u64)> {
    let note = BLOCKED_READ.get()?;
    if note.reader != Identity::at(*reader) || note.addr != addr || !note.writer.nameable() {
        return None;
    }
    BLOCKED_READ.set(None);
    Some((note.writer.queue, note.writer.seq, note.writer.packet))
}

/// The pending note as (reader, address, writer), each command as (queue, seq, packet). Takes it.
#[cfg(test)]
pub(super) fn take_noted_blocked_read() -> Option<((u32, u64, u64), u64, (u32, u64, u64))> {
    let key = |i: Identity| (i.queue, i.seq, i.packet);
    BLOCKED_READ.take().map(|n| (key(n.reader), n.addr, key(n.writer)))
}

/// The note that belongs to this refusal, if any. A note is used once and never outlives the next booking on its thread. The refusal may
/// carry any name: a GPU read that the history refused under a blocker names the writer whatever the reader's own refusal is called
/// (`live/visibility.rs`: a read no reader names keeps the writer's name), and the read's reader and first address say which refusal it is.
fn take_blocked_read(r: &Refused) -> Option<BlockedRead> {
    BLOCKED_READ.take().filter(|note| note.reader == Identity::of(r) && note.addr == r.addr)
}

/// The most roots (command keys) a draw hands the census for one refused image read.
const ROOTS_NOTED: usize = 8;

/// What the draw path found for one refused image read (`draw::image_roots`): the commands that may have written the image and, when the
/// draw knows it, the image's own memory range (`images::texture_bytes`).
#[derive(Clone, Copy)]
struct ImageRoots {
    reader: Identity,
    base: u64,
    keys: [u64; ROOTS_NOTED],
    count: usize,
    bytes: Option<GuestRange>,
}

thread_local! {
    // The bytes of an image a GPU read asked for when the history refused it, by the reader's command.
    static IMAGE_BACKING: Cell<Option<(Identity, GuestRange)>> = const { Cell::new(None) };
    // The commands a refused image read of the draw path may see the writes of (`draw::image_roots`: `At::cmd` keys), by the reader's
    // command and the image's base.
    static IMAGE_ROOTS: Cell<Option<ImageRoots>> = const { Cell::new(None) };
}

/// Note the bytes of the image a GPU read of `reader` asked for and the history refused (the image's own range, the layer or levels of it
/// the read named). One thread-local store on the refusal path.
pub(super) fn note_image_backing(reader: At, bytes: GuestRange) {
    IMAGE_BACKING.set(Some((Identity::at(reader), bytes)));
}

/// Note what the draw path found for a refused read of the image at `base`: the commands (`draw::image_roots`, `At::cmd` keys) and the
/// image's memory range (`bytes`, from the texture's footprint, when it is known). The census links the reader to the newest of the commands
/// it has observed, else to a refused writer whose target lies over `bytes`. The first `ROOTS_NOTED` commands are kept.
#[allow(dead_code)] // Called from the draw path at its image reader sites once it passes the roots on (live18 unit L report, item 3).
pub(super) fn note_image_roots(reader: At, base: u64, roots: &[u64], bytes: Option<GuestRange>) {
    let mut keys = [0; ROOTS_NOTED];
    let count = roots.len().min(ROOTS_NOTED);
    keys[..count].copy_from_slice(&roots[..count]);
    IMAGE_ROOTS.set(Some(ImageRoots { reader: Identity::at(reader), base, keys, count, bytes }));
}

/// A refusal that names an image's contents: the readers whose writer may sit anywhere over the image's bytes, not only at its base.
fn is_image_contents_read(name: &str) -> bool {
    matches!(name, super::hole::READ_BEFORE_WRITE | super::hole::IMAGE_CONTENTS_UNPROVEN)
}

/// The commands noted for this refusal's image read, and the image's range the draw path knew, if any. Takes the note; a note for another
/// read is dropped with it.
fn take_image_roots(r: &Refused) -> (Vec<u64>, Option<GuestRange>) {
    match IMAGE_ROOTS.take() {
        Some(note) if note.reader == Identity::of(r) && note.base == r.addr => {
            (note.keys[..note.count].to_vec(), note.bytes.filter(|bytes| bytes.base == r.addr && bytes.len != 0))
        }
        _ => (Vec::new(), None),
    }
}

/// The bytes the refusal's image read asked for, when the read is the refusal's own: the same command, and the range starts at the hole's
/// address (the image's base). A read of a later level or layer, or of another image of the command, is not taken for it. Takes the note.
fn take_image_backing(r: &Refused) -> Option<GuestRange> {
    let (reader, bytes) = IMAGE_BACKING.take()?;
    (reader == Identity::of(r) && bytes.base == r.addr && bytes.len != 0).then_some(bytes)
}

/// Most bookings of the book of surfaces one overlap search looks at.
const OVERLAP_LOOK: usize = 512;
/// Most bases before the image's own the search looks at, for a writer whose target starts before the image and runs into it.
const OVERLAP_BEFORE: usize = 16;

impl RefusedRing {
    /// The newest command the census observed that wrote, or would have written, a surface over `bytes` other than the surface at
    /// `bytes.base` itself (its own bookings are what the reader's link already read): a booking whose base lies inside `bytes`, or one whose
    /// first would-write range runs into them from before. `own` (the reader's command) is never its own writer. Refusal path only; the
    /// scan reads at most `OVERLAP_LOOK` bookings.
    fn overlapping_writer(&self, bytes: GuestRange, own: Identity) -> Option<Identity> {
        let census = self.census.as_deref()?;
        let end = bytes.base.saturating_add(bytes.len);
        if end <= bytes.base {
            return None;
        }
        let known = |w: &Refused| {
            let identity = Identity::of(w);
            (identity != own && identity.nameable() && census.commands.contains_key(&identity)).then_some((w.id, identity))
        };
        let inside = self.img.range((Bound::Excluded(bytes.base), Bound::Excluded(end))).flat_map(|(_, list)| list.iter().map(|(_, w)| w)).take(OVERLAP_LOOK);
        let before = self.img.range(..bytes.base).rev().take(OVERLAP_BEFORE).flat_map(|(_, list)| list.iter().map(|(_, w)| w))
            .filter(|w| w.would.is_some_and(|(s, e)| s < end && e > bytes.base));
        inside.chain(before).filter_map(known).max_by_key(|&(id, _)| id).map(|(_, identity)| identity)
    }

    /// The newest of the commands (`At::cmd` keys) the census observed, as the draw path found them for a read, other than `own`.
    fn newest_of_roots(&self, roots: &[u64], own: Identity) -> Option<Identity> {
        let census = self.census.as_deref()?;
        roots.iter().filter_map(|key| {
            let &(queue, seq, packet) = self.by_key.get(key)?;
            let identity = Identity { queue, seq, packet };
            let booked = self.by_command.get(&(queue, seq, packet))?;
            (identity != own && identity.nameable() && census.commands.contains_key(&identity)).then_some((booked.id, identity))
        }).max_by_key(|&(id, _)| id).map(|(_, identity)| identity)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Gap {
    Unbooked,
    InputUnknown,
    RangeUnbooked,
    Evicted,
    Overwritten,
    Unlinked,
    Unobserved,
}

impl Gap {
    fn from_end(end: End) -> Self {
        match end {
            End::Unbooked(_) => Self::Unbooked,
            End::InputUnknown => Self::InputUnknown,
            End::RangeUnbooked(_) => Self::RangeUnbooked,
            // The history's blocker is a command the ring never booked: the census did not see it as a refusal either.
            End::BlockerUnbooked { .. } => Self::Unobserved,
            End::Evicted => Self::Evicted,
            End::Overwritten => Self::Overwritten,
            // A single-edge lookup cannot return Root, Cycle or Limit.
            _ => Self::Unlinked,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Unbooked => "writer_unbooked",
            Self::InputUnknown => super::name::WRITER_INPUT_UNKNOWN,
            Self::RangeUnbooked => super::name::WRITER_RANGE_UNBOOKED,
            Self::Evicted => "writer_evicted",
            Self::Overwritten => "writer_overwritten",
            Self::Unlinked => "writer_unlinked",
            Self::Unobserved => "writer_outside_census",
        }
    }
}

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Key {
    Root {
        refusal: &'static str,
        cause: Option<&'static str>,
        origin: Option<Origin>,
    },
    Unresolved {
        refusal: &'static str,
        gap: Gap,
        origin: Option<Origin>,
    },
}

impl Key {
    fn describe(self) -> (&'static str, &'static str, &'static str, Option<Origin>) {
        match self {
            Self::Root { refusal, cause, origin } => ("root", refusal, cause.unwrap_or("-"), origin),
            Self::Unresolved { refusal, gap, origin } => ("unresolved", refusal, gap.name(), origin),
        }
    }
}

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Origin(&'static str, u32, u32);

impl From<&'static Location<'static>> for Origin {
    fn from(site: &'static Location<'static>) -> Self {
        Self(site.file(), site.line(), site.column())
    }
}

fn site(origin: Option<Origin>) -> String {
    origin.map_or_else(|| "unreported".into(), |Origin(file, line, column)| {
        let file = file.replace('\\', "/");
        let file = file.rsplit_once("crates/").map_or(file.as_str(), |(_, path)| path);
        format!("{file}:{line}:{column}")
    })
}

/// Copy the selected occurrence while the refusal book still holds it. A
/// refusal stamp describes a would-write, even when the whole range matches.
#[derive(Clone, Copy)]
struct ReadWriter {
    range: GuestRange,
    attribution: WriterAttribution,
    command: Option<(u32, u64, u64)>,
}

impl ReadWriter {
    fn capture(ring: &RefusedRing, r: &Refused, latest: Option<&LiveLatest>) -> Option<Self> {
        let Link::Read { seen, .. } = r.writer? else { return None };
        let attribution = attribute(&seen, latest.or_else(|| ring.issue_latest.get(&r.id)));
        let command = attribution.followed.and_then(|stamp| ring.by_rseq.get(&stamp))
            .map(|writer| (writer.queue, writer.seq, writer.packet));
        Some(Self { range: seen.range, attribution, command })
    }
}

#[derive(Clone, Copy)]
struct Example {
    kind: usize,
    queue: u32,
    slot: usize,
    seq: u64,
    packet: u64,
    program: u64,
    flip: u64,
    addr: u64,
    refusal: &'static str,
    detail: Option<u32>,
    read: Option<ReadWriter>,
    blocked_by: Option<Blocker>,
    origin: Option<Origin>,
}

/// The blocking writer a blocked read names: its command and program.
#[derive(Clone, Copy)]
struct Blocker {
    identity: Identity,
    program: u64,
}

impl Example {
    fn new(r: &Refused, command: Command, read: Option<ReadWriter>, blocked_by: Option<Blocker>, origin: Option<Origin>) -> Self {
        Self {
            kind: command.kind(),
            queue: r.queue,
            slot: r.slot,
            seq: r.seq,
            packet: r.packet,
            program: r.program,
            flip: r.flip,
            addr: r.addr,
            refusal: r.name,
            detail: r.detail.value(),
            read,
            blocked_by,
            origin,
        }
    }
}

fn example(value: Option<Example>) -> String {
    value.map_or_else(
        || "-".into(),
        |e| {
            let kind = ["draw", "dispatch", "cp", "cpu_read"][e.kind];
            let detail = e.detail.map_or_else(|| "-".into(), |v| v.to_string());
            format!(
                "{kind},{},{},{},{:#x},{:016x},{},{:#x},{},{detail}",
                e.queue, e.slot, e.seq, e.packet, e.program, e.flip, e.addr, e.refusal
            )
        },
    )
}

fn example_evidence(value: Option<Example>) -> String {
    value.map_or_else(|| "-".into(), |e| {
        let origin = site(e.origin);
        let read = e.read.map_or_else(|| "-".into(), |read| {
            let show_stamp = |stamp: Option<u64>| stamp.map_or_else(|| "-".into(), |s| s.to_string());
            let selected = show_stamp(read.attribution.followed);
            let earlier = show_stamp(read.attribution.earlier);
            let candidate = read.attribution.candidate;
            let writer = read.command.map_or_else(|| "-".into(), |(queue, seq, packet)| format!("q{queue}#{seq}@{packet:#x}"));
            format!("{:#x}+{:#x}/{selected}/{earlier}/{candidate}/{writer}", read.range.base, read.range.len)
        });
        let read = e.blocked_by.map_or(read, |by| {
            let Identity { queue, seq, packet } = by.identity;
            format!("blocked_by=q{queue}#{seq}@{packet:#x}/{:016x}", by.program)
        });
        format!("{},{origin},{read}", e.refusal)
    })
}

#[derive(Clone, Copy)]
enum Outcome {
    Root,
    Linked { group: usize, candidate: bool },
    Unresolved(Gap),
}

#[derive(Clone, Copy, Default)]
#[repr(u8)]
enum Lineage {
    #[default]
    Unobserved,
    RootGroup { group: u8, candidate: bool },
    Unresolved(Gap),
}

const _: () = assert!(SPILL <= u8::MAX as usize);

/// Retain census lineage with the booking that `RefusedRing::follow` can find.
/// Use the existing detail field's storage budget, including for non-census runs.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct BookingDetail {
    value: u32,
    lineage: Lineage,
    present: bool,
}

const _: () = {
    assert!(std::mem::size_of::<BookingDetail>() == std::mem::size_of::<Option<u32>>());
    assert!(std::mem::align_of::<BookingDetail>() == std::mem::align_of::<Option<u32>>());
};

impl BookingDetail {
    pub(super) fn new(detail: Option<u32>) -> Self {
        Self {
            value: detail.unwrap_or_default(),
            lineage: Lineage::Unobserved,
            present: detail.is_some(),
        }
    }

    pub(super) fn value(self) -> Option<u32> {
        self.present.then_some(self.value)
    }
}

impl std::fmt::Debug for BookingDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.value(), f)
    }
}

#[derive(Clone, Copy, Default)]
struct Counts {
    root: u64,
    linked: u64,
    candidate: u64,
    unresolved: u64,
}

impl Counts {
    fn bump(&mut self, outcome: Outcome) {
        let field = match outcome {
            Outcome::Root => &mut self.root,
            Outcome::Linked {
                candidate: false, ..
            } => &mut self.linked,
            Outcome::Linked {
                candidate: true, ..
            } => &mut self.candidate,
            Outcome::Unresolved(_) => &mut self.unresolved,
        };
        *field = field.saturating_add(1);
    }

    fn total(self) -> u64 {
        self.root
            .saturating_add(self.linked)
            .saturating_add(self.candidate)
            .saturating_add(self.unresolved)
    }
}

#[derive(Clone, Default)]
struct Group {
    counts: Counts,
    by_kind: [u64; 4],
    root_first: Option<Example>,
    root_last: Option<Example>,
    affected_first: Option<Example>,
    affected_last: Option<Example>,
}

impl Group {
    fn note(&mut self, outcome: Outcome, e: Example) {
        self.counts.bump(outcome);
        let kind = &mut self.by_kind[e.kind];
        *kind = kind.saturating_add(1);
        if matches!(outcome, Outcome::Root) {
            self.root_first.get_or_insert(e);
            self.root_last = Some(e);
        } else {
            self.affected_first.get_or_insert(e);
            self.affected_last = Some(e);
        }
    }

    fn rows(&self, rows: &mut Vec<String>, phase: &str, (kind, reason, cause, origin): (&str, &str, &str, Option<Origin>)) {
        let Counts {
            root,
            linked,
            candidate,
            unresolved,
        } = self.counts;
        let [draw, dispatch, cp, cpu_read] = self.by_kind;
        let derived = linked.saturating_add(candidate);
        rows.push(format!(
            "NFRAME LIVE CENSUS_GROUP phase={phase} group={kind} reason={reason} cause={cause} root={root} derived={derived} linked={linked} candidate={candidate} unresolved={unresolved} draw={draw} dispatch={dispatch} cp={cp} root_first=[{}] root_last=[{}] affected_first=[{}] affected_last=[{}]",
            example(self.root_first),
            example(self.root_last),
            example(self.affected_first),
            example(self.affected_last)
        ));
        // Keep the original group row readable by existing report scripts.
        let examples = [self.root_first, self.root_last, self.affected_first, self.affected_last];
        if origin.is_some() || cpu_read != 0 || examples.into_iter().flatten().any(|e| e.read.is_some() || e.blocked_by.is_some() || e.origin.is_some()) {
            let origin = site(origin);
            let [first_root, last_root, first_read, last_read] = examples.map(example_evidence);
            rows.push(format!(
                "NFRAME LIVE CENSUS_EVIDENCE phase={phase} group={kind} reason={reason} cause={cause} origin={origin} cpu_read={cpu_read} root_first=[{first_root}] root_last=[{last_root}] affected_first=[{first_read}] affected_last=[{last_read}] fields=refusal,site,range/selected_stamp/earlier_stamp/candidate/command"
            ));
        }
    }
}

#[derive(Default)]
pub(super) struct Census {
    index: HashMap<Key, usize>,
    snapshot: Snapshot,
    /// What each observed command was booked as, for a read that names it as its blocking writer.
    commands: HashMap<Identity, (Lineage, u64)>,
    order: VecDeque<Identity>,
}

impl Census {
    fn resolve(ring: &RefusedRing, r: &Refused, read: Option<ReadWriter>) -> Result<(usize, bool), Gap> {
        // A reader needs recorded input evidence to establish an edge.
        let edge = r.writer.ok_or(Gap::Unlinked)?;
        let (writer, candidate) = if let Some(read) = read {
            let selected = read.attribution;
            let stamp = selected.followed.ok_or(Gap::Unlinked)?;
            (ring.by_rseq.get(&stamp).copied().ok_or(Gap::Evicted)?, selected.candidate)
        } else {
            (ring.follow(r).map_err(Gap::from_end)?, edge.is_candidate())
        };
        if writer.id == 0 || writer.id > ring.next_id {
            return Err(Gap::Unobserved);
        }
        match writer.detail.lineage {
            Lineage::RootGroup {
                group,
                candidate: prior,
            } => Ok((usize::from(group), candidate || prior)),
            Lineage::Unresolved(gap) => Err(gap),
            Lineage::Unobserved => Err(Gap::Unobserved),
        }
    }

    /// A read the resource history refused names its blocking writer exactly: the reader is derived from
    /// that writer's root, whatever the writer's own refusal was called.
    fn classify_blocked(&self, writer: Identity) -> (Outcome, Option<u64>) {
        let Some(&(lineage, program)) = self.commands.get(&writer) else {
            return (Outcome::Unresolved(Gap::Unobserved), None);
        };
        let outcome = match lineage {
            Lineage::RootGroup { group, candidate } => Outcome::Linked { group: usize::from(group), candidate },
            Lineage::Unresolved(gap) => Outcome::Unresolved(gap),
            Lineage::Unobserved => Outcome::Unresolved(Gap::Unobserved),
        };
        (outcome, Some(program))
    }

    fn remember(&mut self, r: &Refused, lineage: Lineage) {
        let identity = Identity::of(r);
        if !identity.nameable() {
            return;
        }
        if self.commands.insert(identity, (lineage, r.program)).is_none() {
            if self.order.len() >= COMMAND_CAP && let Some(oldest) = self.order.pop_front() {
                self.commands.remove(&oldest);
            }
            self.order.push_back(identity);
        }
    }

    fn classify(ring: &RefusedRing, r: &Refused, read: Option<ReadWriter>) -> Outcome {
        if is_reader(r.name) || matches!(r.name, COPY_OF_UNRUN_SOURCE | super::name::CPU_READ_OF_UNRUN_OUTPUT) {
            match Self::resolve(ring, r, read) {
                Ok((group, candidate)) => Outcome::Linked { group, candidate },
                Err(gap) => Outcome::Unresolved(gap),
            }
        } else {
            Outcome::Root
        }
    }

    fn note(&mut self, outcome: Outcome, booked: bool, e: Example, r: &mut Refused) {
        let group = match outcome {
            Outcome::Linked { group, .. } => group,
            outcome => {
                let key = match outcome {
                    Outcome::Root => Key::Root {
                        refusal: r.name,
                        cause: r.cause,
                        origin: e.origin,
                    },
                    Outcome::Unresolved(gap) => Key::Unresolved {
                        refusal: r.name,
                        gap,
                        origin: e.origin,
                    },
                    Outcome::Linked { .. } => unreachable!(),
                };
                let group = self.snapshot.groups.len();
                if let Some(&existing) = self.index.get(&key) {
                    existing
                } else {
                    if group < GROUP_CAP {
                        self.snapshot.groups.push((key, Group::default()));
                        self.index.insert(key, group);
                    }
                    group
                }
            }
        };
        self.snapshot.counts.bump(outcome);
        if group == SPILL {
            self.snapshot.spill.note(outcome, e);
        } else {
            self.snapshot.groups[group].1.note(outcome, e);
        }
        let lineage = match outcome {
            Outcome::Root => Lineage::RootGroup {
                group: group as u8,
                candidate: false,
            },
            Outcome::Linked { candidate, .. } => Lineage::RootGroup {
                group: group as u8,
                candidate,
            },
            Outcome::Unresolved(gap) => Lineage::Unresolved(gap),
        };
        self.remember(r, lineage);
        if booked {
            r.detail.lineage = lineage;
        } else {
            self.snapshot.no_output_booking = self.snapshot.no_output_booking.saturating_add(1);
        }
    }
}

pub(super) fn observe(ring: &mut RefusedRing, booked: bool, command: Command, r: &mut Refused) {
    observe_with_latest(ring, booked, command, r, None);
}

/// A newly refused reader has no booking id yet. Pass its issue-time receipt
/// directly so ancestry is correct at the moment the census memoizes it.
pub(super) fn observe_with_latest(ring: &mut RefusedRing, booked: bool, command: Command, r: &mut Refused, latest: Option<&LiveLatest>) {
    observe_at(ring, booked, command, r, latest, None);
}

/// Supply the emitter's original site when available. A shared refusal name
/// alone cannot identify its implementation site or classification.
pub(super) fn observe_at(ring: &mut RefusedRing, booked: bool, command: Command, r: &mut Refused, latest: Option<&LiveLatest>, origin: Option<&'static Location<'static>>) {
    if ring.census.is_none() {
        return;
    }
    // The booking already holds the blocker as the reader's link (`Link::Blocker`, `LiveShared::book_command`); a reader booked some other way
    // still finds the thread's note.
    let mut blocked = match r.writer {
        Some(Link::Blocker { queue, seq, packet } | Link::Booker { queue, seq, packet }) => Some(Identity { queue, seq, packet }),
        _ => take_blocked_read(r).map(|note| note.writer),
    };
    let mut read = if blocked.is_some() { None } else { ReadWriter::capture(ring, r, latest) };
    // An image reader whose link finds no writer (its own base was never booked, or the booking is gone) is linked to the newest writer
    // the census observed over the image's bytes: the roots the draw path found, else a booked target inside, or running into, the bytes the
    // history refused. Only a reader that would be unresolved moves; a linked one keeps its link.
    let image = is_image_contents_read(r.name);
    let (roots, noted_bytes) = if image { take_image_roots(r) } else { (Vec::new(), None) };
    let backing = if image { take_image_backing(r).or(noted_bytes) } else { None };
    if blocked.is_none() && image && matches!(Census::classify(ring, r, read), Outcome::Unresolved(_)) {
        let own = Identity::of(r);
        blocked = ring.newest_of_roots(&roots, own).or_else(|| backing.and_then(|bytes| ring.overlapping_writer(bytes, own)));
        if blocked.is_some() {
            read = None;
        }
    }
    let (outcome, blocker) = match (blocked, &ring.census) {
        (Some(writer), Some(census)) => {
            let (outcome, program) = census.classify_blocked(writer);
            (outcome, Some(Blocker { identity: writer, program: program.unwrap_or(0) }))
        }
        _ => (Census::classify(ring, r, read), None),
    };
    if let Some(census) = &mut ring.census {
        census.note(outcome, booked, Example::new(r, command, read, blocker, origin.map(Origin::from)), r);
    }
}

#[derive(Clone, Default)]
pub(super) struct Snapshot {
    counts: Counts,
    groups: Vec<(Key, Group)>,
    spill: Group,
    no_output_booking: u64,
}

impl Snapshot {
    pub(super) fn take(ring: &RefusedRing) -> Option<Self> {
        ring.census.as_ref().map(|census| census.snapshot.clone())
    }

    pub(super) fn rows(mut self, phase: &str) -> Vec<String> {
        let Counts {
            root,
            linked,
            candidate,
            unresolved,
        } = self.counts;
        let observed = self.counts.total();
        let derived = linked.saturating_add(candidate);
        let group_omitted = self.spill.counts.total();
        let counter_saturated = observed == u64::MAX;
        let state = if candidate != 0 || unresolved != 0 || group_omitted != 0 || counter_saturated
        {
            "partial"
        } else {
            "complete"
        };
        let groups = self.groups.len();
        let no_output_booking = self.no_output_booking;
        let mut rows = Vec::with_capacity(groups + 2);
        rows.push(format!(
            "NFRAME LIVE CENSUS phase={phase} state={state} scope=command_skip_or_first_hole observed={observed} root={root} derived={derived} linked={linked} candidate={candidate} unresolved={unresolved} no_output_booking={no_output_booking} groups={groups} group_cap={GROUP_CAP} group_omitted={group_omitted} lineage_cap=0 lineage_retention=writer_booking counter_saturated={counter_saturated} examples=class,queue,slot,seq,packet,program,flip,addr,refusal,detail"
        ));
        self.groups
            .sort_unstable_by_key(|(key, group)| (std::cmp::Reverse(group.counts.total()), *key));
        for (key, group) in &self.groups {
            group.rows(&mut rows, phase, key.describe());
        }
        if group_omitted != 0 {
            self.spill.rows(&mut rows, phase, ("spill", "-", "group_cap", None));
        }
        rows
    }
}

// ---------------------------------------------------------------------------------------------
// Commands that ran on inputs nothing proved (owner G487)
// ---------------------------------------------------------------------------------------------
//
// A live command whose input had no proof (a writer the engine skipped, a version the history does not hold, ...) is no longer skipped: it runs
// on the game's memory as it is in queue order, and its taint book holds the reasons (`issue/taint.rs`). The live wrapper hands them here after
// the call (`note_unproven`). Always on: one count per reason name (`unproven_row`). With `DS_LIVE_REFUSAL_CENSUS=1`: the same counts by root,
// the command that is the reason's root (a skipped writer, a history blocker, or none: `no_writer`), named by the ring (`unproven_rows`).
// Nothing is watched per frame: a clean command never gets here.

/// Most distinct reason names the always-on count keeps (a call past it is counted in `other`).
const UNPROVEN_REASONS: usize = 512;
/// Most (reason, root) pairs the census keeps (a pair past it is counted in `roots_dropped`).
const UNPROVEN_ROOTS: usize = 1 << 12;
/// The reasons the always-on row lists.
const UNPROVEN_TOP: usize = 16;
/// The rows the census lists.
const UNPROVEN_ROWS: usize = 64;

/// What a reason is rooted at: a command (`At::cmd` key, `Unrun::NO_CMD` for a CP operation), the history's blocker of the read (queue,
/// command number, packet), or nothing that ran in this boot (boot data or CPU data).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum RootKey {
    Command(u64),
    Blocker(u32, u64, u64),
    NoWriter,
}

#[derive(Clone, Copy, Debug)]
struct RootCount {
    commands: u64,
    /// The first command (`At::cmd`) that carried the reason under this root.
    first: u64,
}

#[derive(Default)]
pub(super) struct UnprovenBook {
    commands: u64,
    /// Calls by kind, in `Command::kind` order: draw, dispatch, cp, cpu read.
    by_kind: [u64; 4],
    reasons: HashMap<String, u64>,
    reasons_dropped: u64,
    roots: HashMap<String, HashMap<RootKey, RootCount>>,
    root_pairs: usize,
    roots_dropped: u64,
}

impl UnprovenBook {
    /// One call that ran with `reasons` (never empty for a counted call). `census`: keep the roots too.
    pub(super) fn note(&mut self, census: bool, at: At, command: Command, reasons: &[TaintReason], blocker: Option<(u32, u64, u64)>) {
        if reasons.is_empty() {
            return;
        }
        self.commands = self.commands.saturating_add(1);
        let kind = &mut self.by_kind[command.kind()];
        *kind = kind.saturating_add(1);
        for reason in reasons {
            let room = self.reasons.len() < UNPROVEN_REASONS;
            match self.reasons.get_mut(reason.kind.as_str()) {
                Some(n) => *n = n.saturating_add(1),
                None if room => {
                    self.reasons.insert(reason.kind.clone(), 1);
                }
                None => self.reasons_dropped = self.reasons_dropped.saturating_add(1),
            }
            if census {
                self.note_roots(reason, at, blocker);
            }
        }
    }

    fn note_roots(&mut self, reason: &TaintReason, at: At, blocker: Option<(u32, u64, u64)>) {
        // A reason with no root command: the history's blocker of the read when it named one, else nothing in this boot wrote the bytes.
        let keys: Vec<RootKey> = if reason.roots.is_empty() {
            vec![blocker.map_or(RootKey::NoWriter, |(queue, seq, packet)| RootKey::Blocker(queue, seq, packet))]
        } else {
            reason.roots.iter().map(|&key| RootKey::Command(key)).collect()
        };
        if !self.roots.contains_key(reason.kind.as_str()) {
            if self.root_pairs >= UNPROVEN_ROOTS {
                self.roots_dropped = self.roots_dropped.saturating_add(1);
                return;
            }
            self.roots.insert(reason.kind.clone(), HashMap::new());
        }
        let Some(per_root) = self.roots.get_mut(reason.kind.as_str()) else { return };
        for key in keys {
            match per_root.get_mut(&key) {
                Some(count) => count.commands = count.commands.saturating_add(1),
                None if self.root_pairs < UNPROVEN_ROOTS => {
                    per_root.insert(key, RootCount { commands: 1, first: at.cmd() });
                    self.root_pairs += 1;
                }
                None => self.roots_dropped = self.roots_dropped.saturating_add(1),
            }
        }
    }

    /// `NFRAME LIVE unproven total=<n> draws=<n> dispatches=<n> cp=<n> cpu_read=<n> <reason>=<n> ...` (the 16 most counted reasons, then `other`),
    /// None while no call has run with a reason.
    pub(super) fn row(&self) -> Option<String> {
        if self.commands == 0 {
            return None;
        }
        let [draws, dispatches, cp, cpu_read] = self.by_kind;
        let mut names: Vec<(&str, u64)> = self.reasons.iter().map(|(name, n)| (name.as_str(), *n)).collect();
        names.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        let other = names.iter().skip(UNPROVEN_TOP).fold(self.reasons_dropped, |sum, (_, n)| sum.saturating_add(*n));
        let mut row = format!("NFRAME LIVE unproven total={} draws={draws} dispatches={dispatches} cp={cp} cpu_read={cpu_read}", self.commands);
        for (name, n) in names.iter().take(UNPROVEN_TOP) {
            let _ = write!(row, " {name}={n}");
        }
        if other != 0 {
            let _ = write!(row, " other={other}");
        }
        Some(row)
    }

    /// `NFRAME LIVE CENSUS_UNPROVEN reason=<name> commands=<n> root=<root name or no_writer> root_cmds=<first 8> first=<command>`, most commands
    /// first. The root's name is its refusal in the ring (`outside_ring` when the ring no longer holds it). Empty with the census off.
    pub(super) fn rows(&self, ring: &RefusedRing) -> Vec<String> {
        struct Group {
            commands: u64,
            first: u64,
            cmds: Vec<String>,
        }
        let mut flat: Vec<(&str, RootKey, RootCount)> = self.roots.iter()
            .flat_map(|(reason, per_root)| per_root.iter().map(move |(key, count)| (reason.as_str(), *key, *count)))
            .collect();
        flat.sort_unstable_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));
        let mut groups: BTreeMap<(&str, &'static str), Group> = BTreeMap::new();
        for (reason, key, count) in flat {
            let group = groups.entry((reason, root_name(ring, key))).or_insert_with(|| Group { commands: 0, first: count.first, cmds: Vec::new() });
            group.commands = group.commands.saturating_add(count.commands);
            if group.cmds.len() < ROOTS_NOTED {
                let text = root_text(key);
                if !group.cmds.contains(&text) {
                    group.cmds.push(text);
                }
            }
        }
        let mut list: Vec<((&str, &'static str), Group)> = groups.into_iter().collect();
        list.sort_by(|a, b| b.1.commands.cmp(&a.1.commands).then_with(|| a.0.cmp(&b.0)));
        let mut rows = Vec::with_capacity(list.len().min(UNPROVEN_ROWS) + 1);
        let mut omitted = (0u64, 0u64);
        for (index, ((reason, root), group)) in list.into_iter().enumerate() {
            if index >= UNPROVEN_ROWS {
                omitted = (omitted.0 + 1, omitted.1.saturating_add(group.commands));
                continue;
            }
            rows.push(format!(
                "NFRAME LIVE CENSUS_UNPROVEN reason={reason} commands={} root={root} root_cmds={} first={}",
                group.commands, group.cmds.join(","), cmd_name(group.first)
            ));
        }
        if omitted.0 != 0 || self.roots_dropped != 0 {
            rows.push(format!("NFRAME LIVE CENSUS_UNPROVEN_OMITTED rows={} commands={} roots_dropped={}", omitted.0, omitted.1, self.roots_dropped));
        }
        rows
    }
}

/// The name of a root: the refusal the ring holds for its command (a skipped writer's own reason), `cp` for a CP operation, `no_writer` when
/// nothing ran, `outside_ring` for a command the ring no longer holds.
fn root_name(ring: &RefusedRing, key: RootKey) -> &'static str {
    match key {
        RootKey::NoWriter => "no_writer",
        RootKey::Command(Unrun::NO_CMD) => "cp",
        RootKey::Command(command) => ring.by_key.get(&command)
            .and_then(|identity| ring.by_command.get(identity))
            .map_or("outside_ring", |booked| booked.name),
        RootKey::Blocker(queue, seq, packet) => ring.by_command.get(&(queue, seq, packet)).map_or("outside_ring", |booked| booked.name),
    }
}

fn root_text(key: RootKey) -> String {
    match key {
        RootKey::NoWriter => "-".to_owned(),
        RootKey::Command(command) => cmd_name(command),
        RootKey::Blocker(queue, seq, _) => format!("q{queue}#{seq}"),
    }
}

static UNPROVEN: parking_lot::Mutex<Option<UnprovenBook>> = parking_lot::Mutex::new(None);

/// A live call ran with these reasons in its taint book (`delta.taint`): count it. The blocker is the history's blocker of the read, for a
/// reason that has no root command (`take_blocker`). One short lock per call that ran tainted; a clean call never comes here.
pub(super) fn note_unproven(at: At, command: Command, reasons: &[TaintReason], blocker: Option<(u32, u64, u64)>) {
    if reasons.is_empty() {
        return;
    }
    UNPROVEN.lock().get_or_insert_with(Default::default).note(enabled(), at, command, reasons, blocker);
}

/// The always-on row (`UnprovenBook::row`) of the process, None while nothing ran unproven.
pub(super) fn unproven_row() -> Option<String> {
    UNPROVEN.lock().as_ref().and_then(UnprovenBook::row)
}

/// The census rows (`UnprovenBook::rows`) of the process. The ring is the caller's, locked.
pub(super) fn unproven_rows(ring: &RefusedRing) -> Vec<String> {
    UNPROVEN.lock().as_ref().map_or_else(Vec::new, |book| book.rows(ring))
}

// ---------------------------------------------------------------------------------------------
// The draw state tuples (owner G488, row R23). Census only (`DS_LIVE_REFUSAL_CENSUS=1`); diagnostic.
// ---------------------------------------------------------------------------------------------
//
// Which render states the title's draws reach the live lane with, read from the queue's register file when each draw ended: the twelve registers
// that decide the target format, the depth state, the blend, the topology and the stage set. One row per distinct tuple (at most
// `TUPLE_CAP`; a draw whose tuple is new past the cap is counted in the omitted row), with how many draws had it, how they ended (recorded,
// accepted with no call, refused) and the first command and first refusal name. A run reads the state of a path it never saw before (the logo
// movie) from these rows without a save. It reads registers the reader already holds: no memory, no device, no new proof.

/// The registers of the tuple, by short name and byte address: CB_COLOR0_INFO, DB_Z_INFO, CB_BLEND0_CONTROL, VGT_PRIMITIVE_TYPE (uconfig),
/// PA_SC_MODE_CNTL_0, PA_CL_VTE_CNTL, PA_CL_CLIP_CNTL, SPI_SHADER_COL_FORMAT, DB_SHADER_CONTROL, DB_DEPTH_CONTROL, CB_COLOR_CONTROL,
/// VGT_SHADER_STAGES_EN. (The addresses are the ones `draw.rs` and `census.rs` read them at.)
const TUPLE_REGS: [(&str, u32); 12] = [
    ("cb0_info", 0x28C70),
    ("db_z_info", 0x28040),
    ("cb_blend0", 0x28780),
    ("vgt_prim_type", 0x30908),
    ("pa_sc_mode0", 0x28A48),
    ("pa_cl_vte", 0x28818),
    ("pa_cl_clip", 0x28810),
    ("spi_col_fmt", 0x28714),
    ("db_shader", 0x2880C),
    ("db_depth", 0x28800),
    ("cb_color_ctl", 0x28808),
    ("vgt_stages", 0x28B54),
];
/// Most distinct tuples the census keeps.
pub(super) const TUPLE_CAP: usize = 64;

type Tuple = [u32; TUPLE_REGS.len()];

/// The registers of the tuple as the queue's register file holds them.
pub(super) fn tuple_of(regs: &Regs) -> Tuple {
    TUPLE_REGS.map(|(_, address)| regs.by_addr(address))
}

struct TupleRow {
    values: Tuple,
    first: u64,
    recorded: u64,
    no_call: u64,
    refused: u64,
    refusal: Option<&'static str>,
}

#[derive(Default)]
pub(super) struct TupleBook {
    index: HashMap<Tuple, usize>,
    rows: Vec<TupleRow>,
    /// Draws whose tuple was new once `TUPLE_CAP` were held.
    dropped: u64,
}

impl TupleBook {
    /// One draw that ended as `outcome`, with these register values; `first` is its command (`At::cmd`).
    pub(super) fn note(&mut self, values: Tuple, first: u64, outcome: draw_sites::SiteOutcome) {
        let slot = match self.index.get(&values) {
            Some(&slot) => slot,
            None if self.rows.len() < TUPLE_CAP => {
                self.index.insert(values, self.rows.len());
                self.rows.push(TupleRow { values, first, recorded: 0, no_call: 0, refused: 0, refusal: None });
                self.rows.len() - 1
            }
            None => {
                self.dropped = self.dropped.saturating_add(1);
                return;
            }
        };
        let row = &mut self.rows[slot];
        match outcome {
            draw_sites::SiteOutcome::Recorded => row.recorded = row.recorded.saturating_add(1),
            draw_sites::SiteOutcome::NoCall => row.no_call = row.no_call.saturating_add(1),
            draw_sites::SiteOutcome::Refused(name) => {
                row.refused = row.refused.saturating_add(1);
                row.refusal.get_or_insert(name);
            }
        }
    }

    /// `NFRAME LIVE STATE_TUPLE n=<draws> recorded=<n> no_call=<n> refused=<n> first=<command> refusal=<first refusal or -> <register>=<hex> ...`
    /// in the order the tuples were first seen, then `NFRAME LIVE STATE_TUPLE_OMITTED draws=<n>` when the cap dropped any.
    pub(super) fn rows(&self) -> Vec<String> {
        let mut rows = Vec::with_capacity(self.rows.len() + 1);
        for row in &self.rows {
            let total = row.recorded.saturating_add(row.no_call).saturating_add(row.refused);
            let mut text = format!(
                "NFRAME LIVE STATE_TUPLE n={total} recorded={} no_call={} refused={} first={} refusal={}",
                row.recorded, row.no_call, row.refused, cmd_name(row.first), row.refusal.unwrap_or("-")
            );
            for ((name, _), value) in TUPLE_REGS.iter().zip(row.values) {
                let _ = write!(text, " {name}={value:#x}");
            }
            rows.push(text);
        }
        if self.dropped != 0 {
            rows.push(format!("NFRAME LIVE STATE_TUPLE_OMITTED draws={}", self.dropped));
        }
        rows
    }
}

static TUPLES: parking_lot::Mutex<Option<TupleBook>> = parking_lot::Mutex::new(None);

/// A live draw ended as `outcome` with this register file (census only: one flag test with the census off). The queue's draws come from one
/// reader thread each, so the lock is short and rarely held against another queue.
pub(super) fn note_state_tuple(regs: &Regs, at: At, outcome: draw_sites::SiteOutcome) {
    if !enabled() {
        return;
    }
    let values = tuple_of(regs);
    TUPLES.lock().get_or_insert_with(Default::default).note(values, at.cmd(), outcome);
}

/// The tuple rows of the process (`TupleBook::rows`); empty with the census off or while no draw ended.
pub(super) fn state_tuple_rows() -> Vec<String> {
    TUPLES.lock().as_ref().map_or_else(Vec::new, TupleBook::rows)
}

#[cfg(test)]
mod tests {
    use super::super::{Link, Span, hole, refusal};
    use super::*;

    fn skipped(seq: u64, program: u64, name: &'static str, writer: Option<Link>) -> Refused {
        Refused {
            blocked_store: None,
            slot: 1,
            queue: 64,
            seq,
            packet: 0x4000 + seq,
            program,
            name,
            detail: BookingDetail::default(),
            id: 0,
            addr: 0x8000,
            flip: seq,
            writer,
            would: None,
            ranges: 0,
            cause: None,
        }
    }

    fn enabled_ring() -> RefusedRing {
        RefusedRing {
            census: Some(Box::default()),
            ..RefusedRing::default()
        }
    }

    fn book(
        ring: &mut RefusedRing,
        stamp: Option<u64>,
        mut r: Refused,
        spans: &[Span],
        command: Command,
    ) {
        observe(ring, true, command, &mut r);
        ring.book(stamp, r, spans);
    }

    #[test]
    fn census_retains_an_independent_root_after_its_image_link_is_overwritten() {
        let mut ring = enabled_ring();
        let span = Span {
            base: 0x8000,
            lo: 0,
            hi: 0,
            first: 0,
            count: 1,
        };
        let root = skipped(1, 0, "surface_alias_mismatch", None);
        book(&mut ring, None, root, &[span], Command::Draw);
        let image = ring
            .image_link(span.base, Some(span))
            .expect("image writer");
        let first = skipped(2, 0x1234, hole::READ_BEFORE_WRITE, Some(image));
        book(&mut ring, Some(2), first, &[], Command::Dispatch(0x1234));
        ring.clear_written(&span);

        let next = skipped(3, 0xfe, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(2)));
        assert_eq!(ring.walk(&next).end, End::Overwritten);
        book(&mut ring, Some(3), next, &[], Command::Dispatch(0xfe));
        let guess = skipped(
            4,
            0xff,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Unknown(Some(3))),
        );
        book(&mut ring, Some(4), guess, &[], Command::Dispatch(0xff));
        let mut inherited = skipped(5, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(4)));
        observe(&mut ring, false, Command::Dispatch(0), &mut inherited);
        let mut independent = skipped(6, 0, "other_failure", None);
        observe(&mut ring, false, Command::Cp, &mut independent);

        let snapshot = Snapshot::take(&ring).expect("census");
        let rows = snapshot.rows("cpu_stop");
        assert!(rows[0].contains(
            "observed=6 root=2 derived=4 linked=2 candidate=2 unresolved=0 no_output_booking=2"
        ));
        assert!(rows[1].contains(
            "reason=surface_alias_mismatch cause=- root=1 derived=4 linked=2 candidate=2"
        ));
        assert!(rows[1].contains("affected_first=[dispatch,64,1,2,0x4002,0000000000001234,2"));
        assert!(rows[1].contains("affected_last=[dispatch,64,1,5,0x4005,0000000000000000,5"));
        assert!(rows[2].contains("reason=other_failure"));
    }

    #[test]
    fn census_keeps_missing_edges_and_spilled_identities_explicit() {
        let mut ring = enabled_ring();
        let reader = skipped(1, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(900)));
        book(&mut ring, Some(1), reader, &[], Command::Dispatch(0));
        let mut no_edge = skipped(2, 0, COPY_OF_UNRUN_SOURCE, None);
        observe(&mut ring, false, Command::Cp, &mut no_edge);

        // Each root has a different cause. The first two group slots already belong to unresolved reads.
        for seq in 0..GROUP_CAP as u64 {
            let cause: &'static str = Box::leak(format!("test_cause_{seq}").into_boxed_str());
            let r = Refused {
                cause: Some(cause),
                ..skipped(seq + 3, 0, "root_failure", None)
            };
            book(&mut ring, Some(seq + 3), r, &[], Command::Draw);
        }
        let mut derived = skipped(
            999,
            0,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Rseq(GROUP_CAP as u64 + 2)),
        );
        observe(&mut ring, false, Command::Dispatch(0), &mut derived);
        let census = ring.census.as_ref().expect("census");
        assert_eq!(census.index.len(), GROUP_CAP);
        assert_eq!(census.snapshot.spill.counts.root, 2);
        assert_eq!(census.snapshot.spill.counts.linked, 1);
        let rows = Snapshot::take(&ring).expect("census").rows("status");
        assert!(rows[0].contains("state=partial"));
        assert!(rows[0].contains("group_omitted=3"));
        assert!(rows.iter().any(|row| row.contains("cause=writer_evicted")));
        assert!(rows.iter().any(|row| row.contains("cause=writer_unlinked")));
        assert!(rows.last().expect("spill").contains("group=spill"));
    }

    #[test]
    fn live_dependency_census_counts_partial_view_and_missing_input_separately() {
        let mut ring = enabled_ring();
        let requested = Span { base: 0x8000, lo: 0, hi: 3, first: 0, count: 1 };
        let root = skipped(1, 0, "texture_dcc", None);
        book(&mut ring, None, root, &[Span { lo: 1, ..requested }], Command::Draw);
        let link = ring.image_link(requested.base, Some(requested));
        let reader = skipped(2, 0, hole::READ_BEFORE_WRITE, link);
        book(&mut ring, Some(2), reader, &[], Command::Draw);
        let mut next = skipped(3, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(2)));
        observe(&mut ring, false, Command::Dispatch(0), &mut next);
        let mut missing = skipped(4, 0, hole::READ_BEFORE_WRITE, Some(Link::InputUnknown));
        observe(&mut ring, false, Command::Draw, &mut missing);

        let rows = Snapshot::take(&ring).expect("census").rows("cpu_stop");
        assert!(rows[0].contains("observed=4 root=1 derived=2 linked=0 candidate=2 unresolved=1"));
        assert!(rows.iter().any(|row| row.contains("reason=read_before_write cause=writer_input_unknown")));
    }

    #[test]
    fn live_dependency_census_retains_lineage_past_the_old_memo_horizon() {
        let mut ring = enabled_ring();
        let root_span = Span { base: 0x8000, lo: 0, hi: 0, first: 0, count: 1 };
        let output = Span { base: 0x9000, ..root_span };
        let filler = Span { base: 0xa000, ..root_span };
        let root = skipped(1, 0, "root_failure", None);
        book(&mut ring, None, root, &[root_span], Command::Draw);
        let root_edge = ring.image_link(root_span.base, Some(root_span)).unwrap();
        let first_reader = skipped(2, 0, hole::READ_BEFORE_WRITE, Some(root_edge));
        book(&mut ring, Some(2), first_reader, &[output], Command::Draw);
        ring.clear_written(&root_span);

        let gap = skipped(3, 0, hole::READ_BEFORE_WRITE, Some(Link::InputUnknown));
        book(&mut ring, Some(3), gap, &[], Command::Draw);
        let unobserved = skipped(4, 0, "outside_census", None);
        ring.book(Some(4), unobserved, &[]);
        let candidate = skipped(
            5,
            0,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Unknown(Some(2))),
        );
        book(&mut ring, Some(5), candidate, &[], Command::Dispatch(0));

        // These bookings replace the same unrelated image. The older range and
        // image writers remain available even after the old 65,536-ID horizon.
        const FIRST_LATE: u64 = 6 + (1 << 16);
        for seq in 6..FIRST_LATE {
            let r = skipped(seq, 0, "other_failure", None);
            book(&mut ring, None, r, &[filler], Command::Draw);
        }

        let indirect = skipped(
            FIRST_LATE,
            0,
            refusal::INDIRECT_ARGS_UNRUN_WRITER,
            Some(Link::Rseq(2)),
        );
        assert_eq!(ring.walk(&indirect).end, End::Overwritten);
        book(&mut ring, Some(FIRST_LATE), indirect, &[], Command::Dispatch(0));
        let mut unrun = skipped(
            FIRST_LATE + 1,
            0,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Rseq(FIRST_LATE)),
        );
        observe(&mut ring, false, Command::Dispatch(0), &mut unrun);

        let mut image_read = skipped(
            FIRST_LATE + 2,
            0,
            hole::READ_BEFORE_WRITE,
            ring.image_link(output.base, Some(output)),
        );
        observe(&mut ring, false, Command::Draw, &mut image_read);
        let mut from_candidate = skipped(
            FIRST_LATE + 3,
            0,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Rseq(5)),
        );
        observe(&mut ring, false, Command::Dispatch(0), &mut from_candidate);

        for (edge, gap) in [
            (Link::Rseq(3), Gap::InputUnknown),
            (Link::Rseq(4), Gap::Unobserved),
            (Link::Rseq(99), Gap::Evicted),
            (root_edge, Gap::Overwritten),
        ] {
            let r = skipped(FIRST_LATE + 4, 0, hole::READ_BEFORE_WRITE, Some(edge));
            assert!(matches!(Census::classify(&ring, &r, None), Outcome::Unresolved(actual) if actual == gap));
        }

        let rows = Snapshot::take(&ring).unwrap().rows("cpu_stop");
        assert!(rows[0].contains("lineage_cap=0 lineage_retention=writer_booking"));
        assert!(rows.iter().any(|row| row.contains(
            "reason=root_failure cause=- root=1 derived=6 linked=4 candidate=2 unresolved=0"
        )));
    }

    #[test]
    fn booking_detail_preserves_the_full_packet_detail() {
        for value in [None, Some(0), Some(u32::MAX)] {
            let mut detail = BookingDetail::new(value);
            detail.lineage = Lineage::RootGroup { group: SPILL as u8, candidate: true };
            assert_eq!(detail.value(), value);
            assert_eq!(format!("{detail:?}"), format!("{value:?}"));
        }
    }

    #[test]
    fn census_follows_the_complete_issue_time_writer_for_an_overwritten_read() {
        use super::super::super::issue::seam::{LastWriters, LiveRead};

        let range = GuestRange { base: 0x100ec7fd00, len: 16 };
        let mut ring = enabled_ring();
        let mut last = LastWriters::default();
        let (first, newest) = (280998, 288258);
        // Model two observed refusal groups, without asserting that either
        // hypothetical deeper cause is the terminal cause in pm12ci.
        let old = skipped(684593, 0, "fixture_earlier_refusal", None);
        let new = skipped(156120, 0, "fixture_newer_refusal", None);
        for (stamp, r) in [(first, old), (newest, new)] {
            book(&mut ring, Some(stamp), r, &[], Command::Dispatch(0));
            last.note(range.base, range.base + range.len, stamp);
        }
        let seen = LiveRead { range, first: Some(first), detail_stamp: None, unknown: None, known: true };
        let mut reader = skipped(73157, 0, super::super::name::CPU_READ_OF_UNRUN_OUTPUT, Some(Link::Read { seen, latest: None }));
        let receipt = last.over(range);
        let unchanged = attribute(&seen, Some(&LiveLatest { complete: false, ..receipt }));
        assert_eq!((unchanged.followed, unchanged.earlier), (Some(first), None));

        // A later write and a still later disjoint store cannot change the
        // evidence the CPU read already captured. Nor can an unrelated late
        // Link candidate act as evidence for this range.
        last.note(range.base, range.base + range.len, newest + 1);
        let disjoint = GuestRange { base: range.base + range.len, len: 4 };
        last.note(disjoint.base, disjoint.base + disjoint.len, newest + 2);
        assert_eq!(last.over(range).stamp, Some(newest + 1));
        reader.writer = Some(Link::Read { seen, latest: Some(newest + 2) });

        // The new reader has no booking id until after observe.
        observe_at(&mut ring, false, Command::CpuRead, &mut reader, Some(&receipt), Some(Location::caller()));
        assert_eq!(reader.id, 0);
        let evicted = ReadWriter::capture(&ring, &reader, Some(&LiveLatest { stamp: Some(999999), ..receipt }));
        assert!(matches!(Census::resolve(&ring, &reader, evicted), Err(Gap::Evicted)));
        assert_eq!(ring.get(first).unwrap().seq, old.seq);
        // Even removal of the selected booking keeps the observed command in
        // the snapshot. Its refusal still supplies no completion or CPU data.
        ring.by_rseq.remove(&newest);
        let rows = Snapshot::take(&ring).unwrap().rows("fixture");
        assert!(rows.iter().any(|r| r.contains("reason=fixture_newer_refusal cause=- root=1 derived=1 linked=1 candidate=0")));
        assert!(rows.iter().any(|r| r.contains("reason=fixture_earlier_refusal cause=- root=1 derived=0")));
        assert!(rows.iter().any(|r| r.contains(&format!("{:#x}+{:#x}/{newest}/{first}/false/q64#{}@{:#x}", range.base, range.len, new.seq, new.packet))));
        assert!(rows.iter().any(|r| r.contains("cpu_read_of_unrun_output") && r.contains("cpu_read=1")));
    }

    #[test]
    fn census_shared_refusal_names_keep_their_emitter_sites() {
        let mut ring = enabled_ring();
        let a = Location::caller();
        let b = Location::caller();
        for origin in [Some(a), Some(b), None] {
            let mut r = skipped(1, 0, hole::ARENA_GAP, None);
            observe_at(&mut ring, false, Command::Draw, &mut r, None, origin);
        }
        let rows = Snapshot::take(&ring).unwrap().rows("fixture");
        assert!(rows[0].contains("observed=3 root=3 derived=0"));
        assert_eq!(rows.iter().filter(|row| row.contains("reason=arena_gap cause=- root=1")).count(), 3);
        for origin in [a, b] {
            let origin = site(Some(Origin::from(origin)));
            assert!(rows.iter().any(|row| row.contains("CENSUS_EVIDENCE")
                && row.contains(&format!("origin={origin} cpu_read=0"))));
        }
        assert_eq!(rows.iter().filter(|row| row.contains("CENSUS_EVIDENCE")).count(), 2);
    }

    #[test]
    fn census_disabled_and_enabled_preserve_the_same_ring_and_walk() {
        let mut disabled = RefusedRing::default();
        let mut enabled = enabled_ring();
        let root = skipped(1, 42, "store_refused", None);
        let reader = skipped(2, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(1)));
        for ring in [&mut disabled, &mut enabled] {
            book(ring, Some(1), root, &[], Command::Dispatch(42));
            book(ring, Some(2), reader, &[], Command::Dispatch(0));
        }
        assert!(Snapshot::take(&disabled).is_none());
        assert_eq!(disabled.sizes(), enabled.sizes());
        let with = enabled.walk(enabled.get(2).expect("enabled reader"));
        let without = disabled.walk(disabled.get(2).expect("disabled reader"));
        assert_eq!(with.end, End::Root);
        assert_eq!(without.end, with.end);
        assert_eq!(format!("{:?}", with.steps), format!("{:?}", without.steps));
    }

    fn at_of(r: &Refused) -> At {
        At { queue: r.queue, submit: 0, packet: r.packet, seq: r.seq }
    }

    /// Book a reader the resource history refused: it names `writer` as its blocker.
    fn blocked_read(ring: &mut RefusedRing, reader: Refused, writer: &Refused, command: Command) {
        note_blocked_read(at_of(&reader), reader.addr, at_of(writer));
        book(ring, Some(reader.seq), reader, &[], command);
    }

    #[test]
    fn a_blocked_read_is_derived_from_its_blocker_and_the_blocker_is_the_only_root() {
        // A is refused for its own reason. B reads what A would write. C reads what B would write.
        let mut ring = enabled_ring();
        let a = skipped(1, 0xa1, "image_unresolved", None);
        let b = skipped(2, 0xb2, refusal::UNRUN_WRITER_READ, None);
        let c = skipped(3, 0xc3, refusal::UNRUN_WRITER_READ, None);
        book(&mut ring, Some(1), a, &[], Command::Dispatch(0xa1));
        blocked_read(&mut ring, b, &a, Command::Dispatch(0xb2));
        blocked_read(&mut ring, c, &b, Command::Dispatch(0xc3));

        let rows = Snapshot::take(&ring).expect("census").rows("cpu_stop");
        assert!(rows[0].contains("observed=3 root=1 derived=2 linked=2 candidate=0 unresolved=0"), "{}", rows[0]);
        // One group: the blocker's own verdict. The readers are not groups of their own.
        let groups: Vec<_> = rows.iter().filter(|row| row.contains("CENSUS_GROUP")).collect();
        assert_eq!(groups.len(), 1);
        assert!(groups[0].contains("reason=image_unresolved cause=- root=1 derived=2 linked=2"));
        assert!(groups[0].contains("root_first=[dispatch,64,1,1,0x4001,00000000000000a1"));
        assert!(groups[0].contains("affected_first=[dispatch,64,1,2,0x4002,00000000000000b2"));
        assert!(groups[0].contains("affected_last=[dispatch,64,1,3,0x4003,00000000000000c3"));
        // Each reader's evidence names the writer that blocked it: queue, command number, program.
        let evidence = rows.iter().find(|row| row.contains("CENSUS_EVIDENCE")).expect("evidence");
        assert!(evidence.contains("affected_first=[unrun_writer_read,unreported,blocked_by=q64#1@0x4001/00000000000000a1]"), "{evidence}");
        assert!(evidence.contains("affected_last=[unrun_writer_read,unreported,blocked_by=q64#2@0x4002/00000000000000b2]"), "{evidence}");
    }

    #[test]
    fn a_blocked_read_under_an_unrun_chain_keeps_the_root_of_the_chain() {
        // A reader of a derived reader is derived from the chain's root, and an unrelated root stays its own group.
        let mut ring = enabled_ring();
        let root = skipped(1, 0, "texture_dcc", None);
        let first = skipped(2, 0, refusal::UNRUN_WRITER_READ, None);
        let other_root = skipped(3, 0, "other_failure", None);
        book(&mut ring, Some(1), root, &[], Command::Draw);
        blocked_read(&mut ring, first, &root, Command::Dispatch(0));
        book(&mut ring, Some(3), other_root, &[], Command::Draw);
        let last = skipped(4, 0, refusal::UNRUN_WRITER_READ, None);
        blocked_read(&mut ring, last, &first, Command::Dispatch(0));
        let rows = Snapshot::take(&ring).expect("census").rows("status");
        assert!(rows[0].contains("observed=4 root=2 derived=2 linked=2"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("reason=texture_dcc cause=- root=1 derived=2")));
        assert!(rows.iter().any(|r| r.contains("reason=other_failure cause=- root=1 derived=0")));
    }

    #[test]
    fn a_blocked_read_whose_blocker_the_census_never_saw_is_unresolved_not_a_root() {
        let mut ring = enabled_ring();
        let ghost = skipped(9, 0, "never_observed", None);
        let reader = skipped(2, 0, refusal::UNRUN_WRITER_READ, None);
        blocked_read(&mut ring, reader, &ghost, Command::Dispatch(0));
        let rows = Snapshot::take(&ring).expect("census").rows("status");
        assert!(rows[0].contains("observed=1 root=0 derived=0 linked=0 candidate=0 unresolved=1"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("group=unresolved reason=unrun_writer_read cause=writer_outside_census")));
    }

    #[test]
    fn a_reader_linked_to_its_blocker_is_derived_without_the_threads_note() {
        // The booking carries the blocker as the reader's link (`Link::Blocker`); the census needs no note.
        let mut ring = enabled_ring();
        let root = skipped(1, 0xa1, "image_unresolved", None);
        book(&mut ring, Some(1), root, &[], Command::Dispatch(0xa1));
        let reader = skipped(2, 0xb2, refusal::UNRUN_WRITER_READ, Some(Link::Blocker { queue: root.queue, seq: root.seq, packet: root.packet }));
        assert!(take_noted_blocked_read().is_none());
        book(&mut ring, Some(2), reader, &[], Command::Dispatch(0xb2));
        let rows = Snapshot::take(&ring).expect("census").rows("cpu_stop");
        assert!(rows[0].contains("observed=2 root=1 derived=1 linked=1 candidate=0 unresolved=0"), "{}", rows[0]);
        let evidence = rows.iter().find(|row| row.contains("CENSUS_EVIDENCE")).expect("evidence");
        assert!(evidence.contains("affected_first=[unrun_writer_read,unreported,blocked_by=q64#1@0x4001/00000000000000a1]"), "{evidence}");
        // The ring finds the same command for the STOP chain.
        assert_eq!(ring.walk(&reader).end, End::Root);
        // A link to a command the census never saw is unresolved, not a root.
        let lost = skipped(3, 0, refusal::UNRUN_WRITER_READ, Some(Link::Blocker { queue: 64, seq: 99, packet: 0x4063 }));
        let mut again = lost;
        observe(&mut ring, false, Command::Dispatch(0), &mut again);
        let rows = Snapshot::take(&ring).expect("census").rows("status");
        assert!(rows.iter().any(|r| r.contains("group=unresolved reason=unrun_writer_read cause=writer_outside_census")), "{rows:?}");
        assert_eq!(ring.walk(&lost).end, End::BlockerUnbooked { queue: 64, seq: 99, packet: 0x4063 });
    }

    #[test]
    fn a_note_for_another_command_changes_nothing() {
        // No blocker: the reader keeps the link the booking found, or none.
        let mut ring = enabled_ring();
        let root = skipped(1, 0, "store_refused", None);
        let reader = skipped(2, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(1)));
        let stray = skipped(8, 0, "elsewhere", None);
        book(&mut ring, Some(1), root, &[], Command::Dispatch(0));
        // A note left by another reader, or for another address, is not this reader's.
        note_blocked_read(at_of(&stray), stray.addr, at_of(&root));
        book(&mut ring, Some(2), reader, &[], Command::Dispatch(0));
        let mut other = skipped(3, 0, refusal::UNRUN_WRITER_READ, None);
        note_blocked_read(at_of(&other), other.addr + 4, at_of(&root));
        observe(&mut ring, false, Command::Dispatch(0), &mut other);
        let rows = Snapshot::take(&ring).expect("census").rows("status");
        assert!(rows[0].contains("observed=3 root=1 derived=1 linked=1 candidate=0 unresolved=1"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("reason=unrun_writer_read cause=writer_unlinked")));
        assert!(take_blocked_read(&other).is_none());
    }

    /// Integration B1a (live17 H2 part 2): a `texture_dcc` hole whose booking carries `Link::Booker` (the texture was made `ProducerBooked`)
    /// is derived from its booked writer's group, not a root of its own. A `texture_dcc` hole with no link stays a root under its name.
    #[test]
    fn a_producer_booked_texture_hole_is_derived_from_its_booked_writer() {
        let mut ring = enabled_ring();
        let writer = skipped(1, 0xa1, "image_unresolved", None);
        book(&mut ring, Some(1), writer, &[], Command::Dispatch(0xa1));
        let linked = skipped(2, 0, "texture_dcc", Some(Link::Booker { queue: writer.queue, seq: writer.seq, packet: writer.packet }));
        book(&mut ring, Some(2), linked, &[], Command::Draw);
        let alone = skipped(3, 0, "texture_dcc", None);
        book(&mut ring, Some(3), alone, &[], Command::Draw);
        let rows = Snapshot::take(&ring).expect("census").rows("cpu_stop");
        assert!(rows[0].contains("observed=3 root=2 derived=1 linked=1 candidate=0 unresolved=0"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("reason=image_unresolved cause=- root=1 derived=1 linked=1")), "{rows:?}");
        assert!(rows.iter().any(|r| r.contains("reason=texture_dcc cause=- root=1 derived=0")), "{rows:?}");
        // The ring follows the link for the STOP chain: the hole, then its writer, which is the root. The unlinked hole is the root itself.
        let walk = ring.walk(&linked);
        assert_eq!((walk.end, walk.steps.len()), (End::Root, 2));
        assert_eq!(walk.steps.last().map(|s| s.name), Some("image_unresolved"));
        assert_eq!((ring.walk(&alone).end, ring.walk(&alone).steps.len()), (End::Root, 1));
        // A booker the census never saw is unresolved, not a root.
        let mut lost = skipped(4, 0, "texture_dcc", Some(Link::Booker { queue: 64, seq: 99, packet: 0x4063 }));
        observe(&mut ring, false, Command::Draw, &mut lost);
        let rows = Snapshot::take(&ring).expect("census").rows("status");
        assert!(rows.iter().any(|r| r.contains("group=unresolved reason=texture_dcc cause=writer_outside_census")), "{rows:?}");
        assert_eq!(ring.walk(&lost).end, End::BlockerUnbooked { queue: 64, seq: 99, packet: 0x4063 });
    }

    #[test]
    fn any_gpu_read_a_blocker_holds_is_derived_whatever_its_refusal_is_called() {
        // The history keeps the writer's own name for a read no reader names (an image's, say); the note still says who blocked it.
        let mut ring = enabled_ring();
        let a = skipped(1, 0xa1, "image_unresolved", None);
        book(&mut ring, Some(1), a, &[], Command::Dispatch(0xa1));
        for (seq, name) in [(2, hole::READ_BEFORE_WRITE), (3, "resource_alias_unproven"), (4, hole::IMAGE_CONTENTS_UNPROVEN)] {
            blocked_read(&mut ring, skipped(seq, 0xb0 + seq, name, None), &a, Command::Dispatch(0xb0 + seq));
        }
        let rows = Snapshot::take(&ring).expect("census").rows("cpu_stop");
        assert!(rows[0].contains("observed=4 root=1 derived=3 linked=3 candidate=0 unresolved=0"), "{}", rows[0]);
        let groups: Vec<_> = rows.iter().filter(|row| row.contains("CENSUS_GROUP")).collect();
        assert_eq!(groups.len(), 1, "{groups:?}");
        assert!(groups[0].contains("reason=image_unresolved cause=- root=1 derived=3 linked=3"), "{}", groups[0]);
        // Must change nothing: a refusal with no note for it is a root under its own name, and a note for another address is not its note.
        let mut alone = skipped(9, 0, "resource_alias_unproven", None);
        note_blocked_read(at_of(&alone), alone.addr + 8, at_of(&a));
        observe(&mut ring, false, Command::Dispatch(0), &mut alone);
        let rows = Snapshot::take(&ring).expect("census").rows("status");
        assert!(rows.iter().any(|r| r.contains("reason=resource_alias_unproven cause=- root=1 derived=0")), "{rows:?}");
    }

    const IMAGE: u64 = 0x10c9_7b00_00;
    const TARGET: u64 = 0x10c9_f300_00;
    const BACKING: u64 = 0x1c2_0000;

    fn target_span(base: u64) -> Span {
        Span { base, lo: 0, hi: 0, first: 0, count: 1 }
    }

    fn image_reader(seq: u64, name: &'static str, link: Option<Link>) -> Refused {
        Refused { addr: IMAGE, ..skipped(seq, 0, name, link) }
    }

    fn image_rows(ring: &RefusedRing) -> Vec<String> {
        Snapshot::take(ring).expect("census").rows("cpu_stop")
    }

    #[test]
    fn an_image_reader_links_to_a_refused_writer_whose_target_lies_inside_its_backing() {
        // #2120 reads the image at IMAGE; #2088 (refused for its own reason) was booked for a target that lies inside IMAGE's backing.
        let mut ring = enabled_ring();
        let writer = skipped(1, 0xa1, "texture_dcc", None);
        book(&mut ring, Some(1), writer, &[target_span(TARGET)], Command::Draw);
        let reader = image_reader(2, hole::IMAGE_CONTENTS_UNPROVEN, Some(Link::Unbooked { addr: IMAGE }));
        note_image_backing(at_of(&reader), GuestRange { base: IMAGE, len: BACKING });
        book(&mut ring, Some(2), reader, &[], Command::Draw);
        let rows = image_rows(&ring);
        assert!(rows[0].contains("observed=2 root=1 derived=1 linked=1 candidate=0 unresolved=0"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("reason=texture_dcc cause=- root=1 derived=1 linked=1")), "{rows:?}");
        let evidence = rows.iter().find(|row| row.contains("CENSUS_EVIDENCE")).expect("evidence");
        assert!(evidence.contains("blocked_by=q64#1@0x4001/00000000000000a1"), "{evidence}");
    }

    #[test]
    fn an_image_reader_links_to_a_writer_whose_first_range_runs_into_its_backing_from_before() {
        let mut ring = enabled_ring();
        let before = IMAGE - 0x10_0000;
        let into = Refused { would: Some((before, IMAGE + 0x1000)), ..skipped(1, 0xa1, "texture_dcc", None) };
        let short = Refused { would: Some((before - 0x1000, IMAGE)), ..skipped(2, 0xa2, "other_failure", None) };
        book(&mut ring, Some(1), into, &[target_span(before)], Command::Draw);
        book(&mut ring, Some(2), short, &[target_span(before - 0x1000)], Command::Draw);
        let reader = image_reader(3, hole::READ_BEFORE_WRITE, Some(Link::Unbooked { addr: IMAGE }));
        note_image_backing(at_of(&reader), GuestRange { base: IMAGE, len: BACKING });
        book(&mut ring, Some(3), reader, &[], Command::Draw);
        let rows = image_rows(&ring);
        assert!(rows[0].contains("observed=3 root=2 derived=1 linked=1 candidate=0 unresolved=0"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("reason=texture_dcc cause=- root=1 derived=1")), "{rows:?}");
        assert!(rows.iter().any(|r| r.contains("reason=other_failure cause=- root=1 derived=0")), "{rows:?}");
    }

    #[test]
    fn the_overlap_link_changes_nothing_else() {
        let mut ring = enabled_ring();
        let writer = skipped(1, 0xa1, "texture_dcc", None);
        let outside = skipped(2, 0xa2, "other_failure", None);
        book(&mut ring, Some(1), writer, &[target_span(TARGET)], Command::Draw);
        book(&mut ring, Some(2), outside, &[target_span(IMAGE + BACKING)], Command::Draw);
        let backing = GuestRange { base: IMAGE, len: BACKING };
        // No note: today's answer. A note of another command, of a later level (not the image's base) or of nothing: today's answer.
        let none = image_reader(3, hole::IMAGE_CONTENTS_UNPROVEN, Some(Link::Unbooked { addr: IMAGE }));
        let elsewhere = image_reader(4, hole::IMAGE_CONTENTS_UNPROVEN, Some(Link::Unbooked { addr: IMAGE }));
        let later_level = image_reader(5, hole::READ_BEFORE_WRITE, Some(Link::Unbooked { addr: IMAGE }));
        let empty = image_reader(6, hole::READ_BEFORE_WRITE, Some(Link::Unbooked { addr: IMAGE }));
        let mut r = none;
        observe(&mut ring, false, Command::Draw, &mut r);
        note_image_backing(at_of(&none), backing);
        let mut r = elsewhere;
        observe(&mut ring, false, Command::Draw, &mut r);
        note_image_backing(at_of(&later_level), GuestRange { base: IMAGE + 0x1000, len: BACKING });
        let mut r = later_level;
        observe(&mut ring, false, Command::Draw, &mut r);
        note_image_backing(at_of(&empty), GuestRange { base: IMAGE, len: 0 });
        let mut r = empty;
        observe(&mut ring, false, Command::Draw, &mut r);
        // A target that starts where the backing ends is outside it: the reader stays unresolved.
        let past = image_reader(7, hole::IMAGE_CONTENTS_UNPROVEN, Some(Link::Unbooked { addr: IMAGE }));
        note_image_backing(at_of(&past), GuestRange { base: IMAGE, len: TARGET - IMAGE });
        let mut r = past;
        observe(&mut ring, false, Command::Draw, &mut r);
        // A reader the base link already resolves keeps that link, note or not.
        let base_writer = skipped(8, 0xa8, "texture_dcc", None);
        book(&mut ring, None, base_writer, &[target_span(IMAGE)], Command::Draw);
        let linked = image_reader(9, hole::READ_BEFORE_WRITE, ring.image_link(IMAGE, Some(target_span(IMAGE))));
        note_image_backing(at_of(&linked), backing);
        let mut r = linked;
        observe(&mut ring, false, Command::Draw, &mut r);
        // A reader that is not an image's (a root name) is never moved.
        let root = image_reader(10, "other_failure", None);
        note_image_backing(at_of(&root), backing);
        let mut r = root;
        observe(&mut ring, false, Command::Draw, &mut r);
        let rows = image_rows(&ring);
        assert!(rows[0].contains("observed=10 root=4 derived=1 linked=1 candidate=0 unresolved=5"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("group=unresolved reason=image_contents_unproven cause=writer_unbooked")), "{rows:?}");
    }

    #[test]
    fn the_roots_the_draw_path_found_link_an_image_reader_to_the_newest_observed_writer() {
        use super::super::command_key;
        let mut ring = enabled_ring();
        let old = skipped(1, 0xa1, "texture_dcc", None);
        let new = skipped(2, 0xa2, "other_failure", None);
        book(&mut ring, Some(1), old, &[], Command::Draw);
        book(&mut ring, Some(2), new, &[], Command::Draw);
        let (k1, k2, ghost) = (command_key(old.queue, old.seq), command_key(new.queue, new.seq), command_key(64, 99));
        let reader = image_reader(3, hole::IMAGE_CONTENTS_UNPROVEN, Some(Link::Unbooked { addr: IMAGE }));
        note_image_roots(at_of(&reader), IMAGE, &[k1, k2, ghost], None);
        book(&mut ring, Some(3), reader, &[], Command::Draw);
        // Roots for another image are not this reader's.
        let other = image_reader(4, hole::IMAGE_CONTENTS_UNPROVEN, Some(Link::Unbooked { addr: IMAGE }));
        note_image_roots(at_of(&other), IMAGE + 0x100000, &[k1], None);
        book(&mut ring, Some(4), other, &[], Command::Draw);
        let rows = image_rows(&ring);
        assert!(rows[0].contains("observed=4 root=2 derived=1 linked=1 candidate=0 unresolved=1"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("reason=other_failure cause=- root=1 derived=1 linked=1")), "{rows:?}");
        assert!(rows.iter().any(|r| r.contains("reason=texture_dcc cause=- root=1 derived=0")), "{rows:?}");
        assert!(take_image_roots(&other).0.is_empty(), "a note is used once");
    }

    #[test]
    fn the_image_range_the_draw_path_knows_finds_a_writer_over_it_when_no_root_was_observed() {
        use super::super::command_key;
        let mut ring = enabled_ring();
        let writer = skipped(1, 0xa1, "texture_dcc", None);
        book(&mut ring, Some(1), writer, &[target_span(TARGET)], Command::Draw);
        let ghost = command_key(64, 99);
        // The roots name no command the census saw, so the image's own range (the texture footprint) finds the writer inside it.
        let reader = image_reader(2, hole::IMAGE_CONTENTS_UNPROVEN, Some(Link::Unbooked { addr: IMAGE }));
        note_image_roots(at_of(&reader), IMAGE, &[ghost], Some(GuestRange { base: IMAGE, len: BACKING }));
        book(&mut ring, Some(2), reader, &[], Command::Draw);
        // A range that does not start at the image's base, and an empty one, are not the image's.
        let moved = image_reader(3, hole::IMAGE_CONTENTS_UNPROVEN, Some(Link::Unbooked { addr: IMAGE }));
        note_image_roots(at_of(&moved), IMAGE, &[], Some(GuestRange { base: IMAGE - 0x1000, len: BACKING }));
        book(&mut ring, Some(3), moved, &[], Command::Draw);
        let empty = image_reader(4, hole::READ_BEFORE_WRITE, Some(Link::Unbooked { addr: IMAGE }));
        note_image_roots(at_of(&empty), IMAGE, &[], Some(GuestRange { base: IMAGE, len: 0 }));
        book(&mut ring, Some(4), empty, &[], Command::Draw);
        let rows = image_rows(&ring);
        assert!(rows[0].contains("observed=4 root=1 derived=1 linked=1 candidate=0 unresolved=2"), "{}", rows[0]);
        assert!(rows.iter().any(|r| r.contains("reason=texture_dcc cause=- root=1 derived=1 linked=1")), "{rows:?}");
    }

    fn reason(kind: &str, addr: u64, roots: &[u64]) -> TaintReason {
        TaintReason { kind: kind.to_string(), addr, roots: roots.to_vec(), more: 0 }
    }

    fn carried_at(seq: u64) -> At {
        At { queue: 64, submit: 1, packet: 0x9000 + seq, seq }
    }

    #[test]
    fn unproven_two_reasons_with_one_root_count_once_each_and_rank_under_that_root() {
        let mut ring = enabled_ring();
        let a = skipped(1, 0xa1, "image_unresolved", None);
        book(&mut ring, Some(1), a, &[], Command::Dispatch(0xa1));
        let root = at_of(&a).cmd();
        let mut unproven = UnprovenBook::default();
        let reasons = [reason(refusal::UNRUN_WRITER_READ, 0x8000, &[root]), reason(hole::READ_BEFORE_WRITE, 0x9000, &[root])];
        unproven.note(true, carried_at(9), Command::Dispatch(7), &reasons, None);
        // A second command carries only the first reason: it ranks above the other under the same root.
        unproven.note(true, carried_at(10), Command::Draw, &reasons[..1], None);
        let rows = unproven.rows(&ring);
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert!(rows[0].contains("reason=unrun_writer_read commands=2 root=image_unresolved root_cmds=q64#1 first=q64#9"), "{}", rows[0]);
        assert!(rows[1].contains("reason=read_before_write commands=1 root=image_unresolved root_cmds=q64#1 first=q64#9"), "{}", rows[1]);
        // The always-on row counts commands by kind and reasons by name.
        let row = unproven.row().expect("a call ran unproven");
        assert!(row.starts_with("NFRAME LIVE unproven total=2 draws=1 dispatches=1 cp=0 cpu_read=0 "), "{row}");
        assert!(row.contains(" unrun_writer_read=2") && row.contains(" read_before_write=1"), "{row}");
        assert!(unproven.row().is_some_and(|r| !r.contains("other=")), "{row}");
    }

    #[test]
    fn unproven_a_reason_with_no_roots_and_no_blocker_is_no_writer_and_a_blocker_names_its_command() {
        let mut ring = enabled_ring();
        let blocker = skipped(5, 0xb5, "pgm_unregistered", None);
        book(&mut ring, Some(5), blocker, &[], Command::Dispatch(0xb5));
        let mut unproven = UnprovenBook::default();
        unproven.note(true, carried_at(20), Command::Dispatch(1), &[reason("desc_not_proven", 0x100, &[])], None);
        unproven.note(true, carried_at(21), Command::Dispatch(1), &[reason("resource_alias_unproven", 0x200, &[])], Some((blocker.queue, blocker.seq, blocker.packet)));
        // A blocker the ring no longer holds, and a CP operation as the root.
        unproven.note(true, carried_at(22), Command::Cp, &[reason("resource_alias_unproven", 0x300, &[Unrun::NO_CMD])], None);
        unproven.note(true, carried_at(23), Command::Dispatch(1), &[reason("read_before_write", 0x400, &[])], Some((64, 999, 0)));
        let rows = unproven.rows(&ring);
        let find = |reason: &str, root: &str| rows.iter().find(|r| r.contains(&format!("reason={reason} commands=1 root={root} "))).cloned();
        assert!(find("desc_not_proven", "no_writer").is_some_and(|r| r.contains("root_cmds=- ")), "{rows:?}");
        assert!(find("resource_alias_unproven", "pgm_unregistered").is_some_and(|r| r.contains("root_cmds=q64#5 ")), "{rows:?}");
        assert!(find("resource_alias_unproven", "cp").is_some_and(|r| r.contains("root_cmds=cp ")), "{rows:?}");
        assert!(find("read_before_write", "outside_ring").is_some(), "{rows:?}");
        assert!(unproven.row().is_some_and(|r| r.contains("cp=1")), "{:?}", unproven.row());
    }

    #[test]
    fn unproven_the_row_lists_the_top_16_reasons_and_counts_the_rest_as_other() {
        let mut unproven = UnprovenBook::default();
        assert!(unproven.row().is_none(), "nothing ran unproven");
        for i in 0..20u64 {
            let name = format!("reason_{i:02}");
            for _ in 0..(20 - i) {
                unproven.note(false, carried_at(i), Command::Dispatch(1), &[reason(&name, 0, &[])], None);
            }
        }
        let row = unproven.row().expect("calls ran unproven");
        assert!(row.contains(" reason_00=20") && row.contains(" reason_15=5"), "{row}");
        assert!(!row.contains("reason_16="), "{row}");
        // Reasons 16 to 19 were counted 4, 3, 2 and 1 times.
        assert!(row.ends_with(" other=10"), "{row}");
        // The census is off: no roots are kept and no census row is made.
        assert!(unproven.rows(&enabled_ring()).is_empty());
    }

    #[test]
    fn unproven_an_empty_reason_list_counts_nothing() {
        let mut unproven = UnprovenBook::default();
        unproven.note(true, carried_at(1), Command::Draw, &[], None);
        assert!(unproven.row().is_none());
        assert!(unproven.rows(&enabled_ring()).is_empty());
    }

    fn tuple_regs(values: [u32; 12]) -> Regs {
        use crate::gpu::native_frame::regs::Space;
        let mut regs = Regs::new();
        for ((_, address), value) in TUPLE_REGS.iter().zip(values) {
            let (space, index) = match *address {
                0x28000..=0x2FFFF => (Space::Ctx, (address - 0x28000) / 4),
                _ => (Space::Uc, (address - 0x30000) / 4),
            };
            assert!(regs.set(space, index, value), "{address:#x}");
        }
        regs
    }

    #[test]
    fn state_tuple_reads_each_register_from_its_own_file_and_address() {
        let values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        assert_eq!(tuple_of(&tuple_regs(values)), values);
        // The twelve are the title's names: the context addresses `draw.rs` reads them at, and the uconfig primitive type.
        let addresses: Vec<u32> = TUPLE_REGS.iter().map(|(_, a)| *a).collect();
        assert_eq!(addresses, [0x28C70, 0x28040, 0x28780, 0x30908, 0x28A48, 0x28818, 0x28810, 0x28714, 0x2880C, 0x28800, 0x28808, 0x28B54]);
        // Distinct addresses: a register is never read twice.
        let mut sorted = addresses.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 12);
    }

    #[test]
    fn state_tuple_book_counts_a_tuple_once_with_its_outcomes_and_keeps_first_seen_order() {
        use draw_sites::SiteOutcome::{NoCall, Recorded, Refused};
        let mut book = TupleBook::default();
        assert!(book.rows().is_empty());
        let a = [0xa0000183, 0x1, 0x2, 0x5, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9, 0xa];
        let mut b = a;
        b[3] = 0x4;
        let at = |seq: u64| At { queue: 64, submit: 0, packet: 0x4000, seq }.cmd();
        book.note(a, at(5), Recorded);
        book.note(b, at(6), NoCall);
        book.note(a, at(9), Refused("texture_format_unmapped"));
        book.note(a, at(10), Refused("blend_unsupported"));
        book.note(a, at(11), Recorded);
        let rows = book.rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0],
            format!(
                "NFRAME LIVE STATE_TUPLE n=4 recorded=2 no_call=0 refused=2 first={} refusal=texture_format_unmapped \
                 cb0_info=0xa0000183 db_z_info=0x1 cb_blend0=0x2 vgt_prim_type=0x5 pa_sc_mode0=0x3 pa_cl_vte=0x4 pa_cl_clip=0x5 \
                 spi_col_fmt=0x6 db_shader=0x7 db_depth=0x8 cb_color_ctl=0x9 vgt_stages=0xa",
                cmd_name(at(5))
            )
        );
        assert!(rows[1].starts_with("NFRAME LIVE STATE_TUPLE n=1 recorded=0 no_call=1 refused=0 "), "{}", rows[1]);
        assert!(rows[1].contains(" vgt_prim_type=0x4 ") && rows[1].contains("refusal=- "), "{}", rows[1]);
    }

    #[test]
    fn state_tuple_book_stops_at_the_cap_and_counts_the_draws_it_dropped() {
        use draw_sites::SiteOutcome::Recorded;
        let mut book = TupleBook::default();
        for n in 0..(TUPLE_CAP as u32 + 5) {
            book.note([n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 1, Recorded);
        }
        // A tuple already held still counts after the cap; a new one is dropped.
        book.note([0; 12], 1, Recorded);
        let rows = book.rows();
        assert_eq!(rows.len(), TUPLE_CAP + 1);
        assert!(rows[0].starts_with("NFRAME LIVE STATE_TUPLE n=2 "), "{}", rows[0]);
        assert_eq!(rows[TUPLE_CAP], "NFRAME LIVE STATE_TUPLE_OMITTED draws=5");
    }

    /// Must change nothing: with the census off a draw's state is not read or kept.
    #[test]
    fn state_tuple_census_off_keeps_nothing() {
        if enabled() {
            return;
        }
        let at = At { queue: 64, submit: 0, packet: 0x4000, seq: 1 };
        note_state_tuple(&tuple_regs([9; 12]), at, draw_sites::SiteOutcome::Recorded);
        assert!(state_tuple_rows().is_empty());
    }
}
