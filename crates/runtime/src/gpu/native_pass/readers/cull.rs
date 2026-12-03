//! Cull destination taps and the proof used by the accepted-order join.

use std::cell::Cell;
use std::fmt::Write;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::cost::reader::{Phase, PhaseTimer};
use super::super::order::{self, Event, Key, Receipt};
use super::super::span::Mailbox;
use super::super::witness::Member;
use super::indirect::RecordCopy;
use super::sites::{Abi, Fingerprint, Handler, HookArgs, Site, Sites};
use super::types::Capture;
use super::Loss;
use crate::gpu::desc::Vsharp;

pub(in crate::gpu::native_pass) const ROOTS: [u64; 2] = [0xada53d, 0xadaa01];
pub(in crate::gpu::native_pass) const ARG_BYTES: u64 = 0x493e0;
pub(in crate::gpu::native_pass) const INDEX_BYTES: u64 = 0x7000000;
const RENDERER: u64 = 0x2f75da8;
const DRAW_BYTES: u64 = 20;
const MAX_WRITES: usize = 256;

const fn stamp(rva: u64, len: usize, hash: u64) -> Fingerprint {
    Fingerprint { rva, len, hash }
}

pub(super) fn sites() -> Sites {
    Sites {
        name: "cull_join",
        callers: &[],
        hooks: [
            stamp(ROOTS[0], 11, 0x5259f30e393db633),
            stamp(ROOTS[1], 11, 0x68827fa886ae87d0),
        ].into_iter().map(|code| Site {
            code, abi: Abi::default(), handler: Handler::Lifetime(capture), optional: true,
        }).collect(),
    }
}

pub(super) fn callers(rva: u64) -> &'static [Fingerprint] {
    match rva {
        0xada53d => const { &[stamp(0xada53d, 56, 0x22df84382055d7bc)] },
        0xadaa01 => const { &[stamp(0xadaa01, 52, 0x0c781aee73fa32b8)] },
        _ => &[],
    }
}

/// Virtual ranges stamped at the dispatch root. Physical identity comes from
/// the mapping provider, not from the descriptor or MAP_GEN alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Destination {
    pub args: u64,
    pub indices: u64,
    pub mapping: u64,
}

#[derive(Clone, Copy)]
struct Pending {
    epoch: u64,
    site: u64,
    producer: u64,
    frame: u64,
    root: u64,
    destination: Destination,
}

thread_local! {
    static PENDING: Cell<Option<Pending>> = const { Cell::new(None) };
}

fn capture(args: &HookArgs<'_>) -> Result<(), super::state::Failure> {
    capture_root(args).map_err(Into::into)
}

fn capture_root(args: &HookArgs<'_>) -> Result<(), Loss> {
    PENDING.set(None);
    let epoch = args.epoch;
    let reader = Capture::<super::indirect::State>::new(epoch);
    let read = || {
        let output = u64::from_le_bytes(reader.read(args.gpr(8).checked_add(0xb8)?)?);
        let descriptors: [u8; 32] = reader.read(output.checked_add(0x60)?)?;
        let words: [u32; 8] = std::array::from_fn(|i| {
            u32::from_le_bytes(descriptors[4 * i..4 * i + 4].try_into().unwrap())
        });
        let renderer_at = crate::jobidle::image_base().checked_add(RENDERER)?;
        let renderer = u64::from_le_bytes(reader.read(renderer_at)?);
        let bases: [u8; 16] = reader.read(renderer.checked_add(0xde0)?)?;
        let args = u64::from_le_bytes(bases[..8].try_into().unwrap());
        let indices = u64::from_le_bytes(bases[8..].try_into().unwrap());
        let [arg_desc, index_desc] = [Vsharp::decode(&words[..4]), Vsharp::decode(&words[4..])];
        if !describes(arg_desc, args, ARG_BYTES) || !describes(index_desc, indices, INDEX_BYTES) {
            gap(epoch, Gap::Destination, Some(args..args.saturating_add(ARG_BYTES)), None, None);
            return None;
        }
        Some(Destination { args, indices, mapping: reader.mapping() })
    };
    let Some(destination) = read() else { return Err(Loss::Mapping); };
    let producer = super::super::span::producer().ok_or(Loss::MissedObservation)?;
    let (base, index) = if args.site == ROOTS[0] {
        (args.gpr(1), args.gpr(2))
    } else {
        (args.gpr(2), args.gpr(6))
    };
    let root = index.checked_mul(8).and_then(|offset| base.checked_add(offset)).ok_or(Loss::Mapping)?;
    PENDING.set(Some(Pending { epoch, site: args.site, producer, frame: args.gpr(5), root, destination }));
    Ok(())
}

fn describes(descriptor: Vsharp, base: u64, bytes: u64) -> bool {
    base != 0 && base == descriptor.base && base.checked_add(bytes).is_some()
        && descriptor.byte_size().is_some_and(|extent| extent != 0 && extent <= bytes)
}

/// Lane 1 consumes this once at the dispatch return, before recording its
/// token. The root is the checked value from [RBP-0x38] at dispatch.
pub(in crate::gpu::native_pass) fn take_dispatch(
    epoch: u64, site: u64, producer: u64, frame: u64, dispatch_root: u64,
) -> Option<Destination> {
    let root = match site {
        0xada5fa => ROOTS[0],
        0xadaaa4 => ROOTS[1],
        _ => return None,
    };
    let pending = PENDING.take()?;
    (pending.epoch == epoch && pending.site == root && pending.producer == producer
        && pending.frame == frame && pending.root == dispatch_root).then_some(pending.destination)
}

/// Lane 1 Key's accepted coordinates. A same-address replay or unbound
/// recording must be refused by the receipt consumer before conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Position {
    pub epoch: u64,
    pub queue: u32,
    pub n: u64,
    pub ordinal: u32,
    pub s: u32,
}

impl From<Key> for Position {
    fn from(key: Key) -> Self {
        let entry = key.entry();
        Self { epoch: key.epoch(), queue: entry.queue, n: key.n(), ordinal: entry.ordinal, s: key.s() }
    }
}

impl Position {
    fn before(self, other: Self) -> bool {
        self.epoch == other.epoch && self.queue == other.queue
            && (self.n, self.ordinal, self.s) < (other.n, other.ordinal, other.s)
    }
}

/// Offsets in the same physical domain can alias even through different
/// virtual addresses. A changed generation is a gap, not separation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Backing {
    pub domain: u64,
    pub generation: u64,
    pub seal_generation: u64,
    pub offset: u64,
    pub bytes: u64,
}

impl Backing {
    fn range(self) -> Result<Range<u64>, Gap> {
        if self.generation == 0 || self.seal_generation == 0 {
            return Err(Gap::Physical);
        }
        if self.generation != self.seal_generation {
            return Err(Gap::Remapped);
        }
        let end = self.offset.checked_add(self.bytes).filter(|end| *end > self.offset)
            .ok_or(Gap::Physical)?;
        Ok(self.offset..end)
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) enum Writer {
    Clear,
    Dispatch,
}

pub(in crate::gpu::native_pass) struct WriteRange {
    pub kind: Writer,
    pub position: Position,
    pub args: Option<Backing>,
    pub indices: Option<Backing>,
}

pub(in crate::gpu::native_pass) struct Draw {
    pub position: Position,
    pub section_base: u64,
    pub section_bytes: u64,
    pub section_backing: Option<Backing>,
    /// These are H1 registration generations of the same publication, at
    /// issue and at seal. H1 must prove a retirement precedes the draw before
    /// supplying Retired. An uncertain lifetime is Unknown.
    pub publication_at_draw: u64,
    pub publication_at_seal: Lifetime,
    pub bit: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Lifetime {
    Unknown,
    RetirementOrderUnknown,
    #[cfg(test)]
    Retired,
    Live(u64),
}

impl Draw {
    pub(in crate::gpu::native_pass) fn record(&self) -> Option<Range<u64>> {
        let offset = u64::from(self.bit) * DRAW_BYTES;
        let start = self.section_base.checked_add(offset)?;
        let end = start.checked_add(DRAW_BYTES)?;
        (end <= self.section_base.checked_add(self.section_bytes)?).then_some(start..end)
    }
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gap {
    AcceptedOrder,
    OrderLoss,
    Publication,
    Retired,
    RetirementOrder,
    Reused,
    Physical,
    Remapped,
    Destination,
    UnorderedWrite,
    Alias,
    Coverage,
    Capacity,
    Witness,
}

impl Gap {
    const ALL: [Self; 14] = [
        Self::AcceptedOrder, Self::OrderLoss, Self::Publication, Self::Retired, Self::RetirementOrder, Self::Reused,
        Self::Physical, Self::Remapped, Self::Destination, Self::UnorderedWrite, Self::Alias, Self::Coverage,
        Self::Capacity, Self::Witness,
    ];
    fn name(self) -> &'static str {
        match self {
            Self::AcceptedOrder => "accepted_order_unavailable",
            Self::OrderLoss => "accepted_order_loss",
            Self::Publication => "publication_unobserved",
            Self::Retired => "retired_before_draw",
            Self::RetirementOrder => "retirement_order_unproved",
            Self::Reused => "publication_generation_changed",
            Self::Physical => "physical_mapping_unavailable",
            Self::Remapped => "physical_generation_changed",
            Self::Destination => "destination_range_invalid",
            Self::UnorderedWrite => "unordered_intersecting_write",
            Self::Alias => "live_alias",
            Self::Coverage => "no_cull_coverage",
            Self::Capacity => "cull_join_capacity",
            Self::Witness => "joined_raw_words_unavailable",
        }
    }
}

#[derive(Default)]
struct Matches {
    destinations: u64,
    clears: u64,
    dispatches: u64,
    compared: u64,
    intersections: u64,
}

#[derive(Clone, Debug)]
struct Example {
    epoch: u64,
    reason: Gap,
    range: Option<Range<u64>>,
    write: Option<Position>,
    draw: Option<Position>,
}

fn prove(draw: &Draw, writes: &[WriteRange], counts: &mut Matches) -> Result<(), Example> {
    let bad = |reason, range, write| Example {
        epoch: draw.position.epoch, reason, range, write, draw: Some(draw.position),
    };
    let section_range = || draw.record();
    if draw.publication_at_draw == 0 {
        return Err(bad(Gap::Publication, section_range(), None));
    }
    match draw.publication_at_seal {
        Lifetime::Unknown => return Err(bad(Gap::Publication, section_range(), None)),
        #[cfg(test)]
        Lifetime::Retired => return Err(bad(Gap::Retired, section_range(), None)),
        Lifetime::RetirementOrderUnknown => return Err(bad(Gap::RetirementOrder, section_range(), None)),
        Lifetime::Live(id) if id != draw.publication_at_draw => return Err(bad(Gap::Reused, section_range(), None)),
        _ => {}
    }
    let section = draw.section_backing.filter(|range| range.bytes == draw.section_bytes)
        .ok_or_else(|| bad(Gap::Physical, section_range(), None))?;
    let section_range = section.range().map_err(|reason| bad(reason, section_range(), None))?;
    if draw.record().is_none() {
        return Err(bad(Gap::Destination, Some(section_range), None));
    }
    if writes.len() > MAX_WRITES {
        return Err(bad(Gap::Capacity, Some(section_range), None));
    }
    let mut first_intersection = None;
    for write in writes {
        if write.position.epoch != draw.position.epoch {
            return Err(bad(Gap::OrderLoss, Some(section_range), Some(write.position)));
        }
        let check = |backing: Option<Backing>, extent| {
            let backing = backing.filter(|range| range.bytes == extent)
                .ok_or_else(|| bad(Gap::Physical, Some(section_range.clone()), Some(write.position)))?;
            let range = backing.range().map_err(|reason| bad(reason, Some(section_range.clone()), Some(write.position)))?;
            Ok::<_, Example>((backing.domain == section.domain
                && range.start < section_range.end && section_range.start < range.end).then_some(range))
        };
        let args = check(write.args, ARG_BYTES)?;
        let indices = match write.kind {
            Writer::Clear => None,
            Writer::Dispatch => check(write.indices, INDEX_BYTES)?,
        };
        counts.destinations += 1 + u64::from(matches!(write.kind, Writer::Dispatch));
        counts.compared += 1 + u64::from(matches!(write.kind, Writer::Dispatch));
        counts.intersections += u64::from(args.is_some()) + u64::from(indices.is_some());
        if let Some(range) = args.or(indices) {
            let reason = if write.position.before(draw.position) || draw.position.before(write.position) {
                Gap::Alias
            } else {
                Gap::UnorderedWrite
            };
            let overlap = range.start.max(section_range.start)..range.end.min(section_range.end);
            first_intersection.get_or_insert_with(|| bad(reason, Some(overlap), Some(write.position)));
        }
        match write.kind {
            Writer::Clear => counts.clears += 1,
            Writer::Dispatch => counts.dispatches += 1,
        }
    }
    if let Some(example) = first_intersection { return Err(example); }
    if counts.clears == 0 || counts.dispatches == 0 {
        return Err(bad(Gap::Coverage, Some(section_range), None));
    }
    Ok(())
}

static EPOCH: AtomicU64 = AtomicU64::new(0);
static REASONS: [AtomicU64; Gap::ALL.len()] = [const { AtomicU64::new(0) }; Gap::ALL.len()];
// Destinations, clears, dispatches, sections, intersections, draws, equal words, different words.
static TOTALS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static FIRST: OnceLock<Mailbox<Example>> = OnceLock::new();

pub(in crate::gpu::native_pass) fn arm(epoch: u64, enabled: bool) {
    if enabled { FIRST.get_or_init(Mailbox::new); }
    EPOCH.store(if enabled { epoch } else { 0 }, Relaxed);
}

pub(in crate::gpu::native_pass) fn stop() {
    EPOCH.store(0, Relaxed);
}

pub(in crate::gpu::native_pass) fn armed(epoch: u64) -> bool {
    epoch != 0 && EPOCH.load(Relaxed) == epoch
}

fn increment(cell: &AtomicU64, epoch: u64, add: u64) {
    if add == 0 { return; }
    let mut prior = cell.load(Relaxed);
    for _ in 0..4 {
        let tag = prior >> 32;
        if tag > epoch { return; }
        let count = if tag == epoch { u64::from(prior as u32) } else { 0 };
        let next = (epoch << 32) | (count + add).min(u64::from(u32::MAX));
        match cell.compare_exchange_weak(prior, next, Relaxed, Relaxed) {
            Ok(_) => return,
            Err(value) => prior = value,
        }
    }
    super::super::cost::reader::note_loss(epoch, Loss::Full, ROOTS[0]);
}

fn count(cell: &AtomicU64, epoch: u64) -> u64 {
    let value = cell.load(Relaxed);
    if value >> 32 == epoch { u64::from(value as u32) } else { 0 }
}

fn gap(epoch: u64, reason: Gap, range: Option<Range<u64>>, write: Option<Position>, draw: Option<Position>) {
    increment(&REASONS[reason as usize], epoch, 1);
    if range.is_some() && let Some(first) = FIRST.get() {
        let _ = first.take_if(|example| example.epoch < epoch);
        let _ = first.put(Example { epoch, reason, range, write, draw });
    }
}

/// Carry this exact accepted occurrence to the raw-word comparison at settle.
#[must_use]
pub(in crate::gpu::native_pass) struct Covered {
    position: Position,
    base: u64,
    bit: u16,
    publication: u64,
}

impl Covered {
    pub(in crate::gpu::native_pass) fn compare(self, bit: u16, copy: RecordCopy, actual: &Member) -> bool {
        let position = self.position;
        let occurrence = actual.occurrence;
        if occurrence.replay != 0 || occurrence.expanded_ordinal != 0
            || occurrence.queue != position.queue || occurrence.submit != position.n
            || occurrence.accepted_ordinal != position.ordinal || occurrence.packet_offset != u64::from(position.s)
            || bit != self.bit || copy.base != self.base || copy.publication_generation() != self.publication
            || actual.operands.base != self.base || u64::from(actual.operands.offset) != u64::from(self.bit) * DRAW_BYTES
        {
            gap(position.epoch, Gap::Witness, None, None, Some(position));
            return false;
        }
        let Some(words) = actual.operands.words else {
            gap(position.epoch, Gap::Witness, None, None, Some(position));
            return false;
        };
        let equal = copy.words.into_iter().zip(words).filter(|(expected, actual)| expected == actual).count() as u64;
        increment(&TOTALS[6], position.epoch, equal);
        increment(&TOTALS[7], position.epoch, 5 - equal);
        equal == 5
    }
}

/// Seal evidence is scoped to the accepted draw and its applicable writes.
pub(in crate::gpu::native_pass) fn seal(
    epoch: u64, evidence: Option<(&Draw, &[WriteRange], bool)>,
) -> Option<Covered> {
    if !armed(epoch) { return None; }
    let Some((draw, writes, capture_has_loss)) = evidence else {
        gap(epoch, Gap::AcceptedOrder, None, None, None);
        return None;
    };
    if capture_has_loss || draw.position.epoch != epoch {
        gap(epoch, Gap::OrderLoss, draw.record(), None, Some(draw.position));
        return None;
    }
    let mut counts = Matches::default();
    let result = prove(draw, writes, &mut counts);
    for (counter, n) in TOTALS.iter().zip([
        counts.destinations, counts.clears, counts.dispatches,
        u64::from(counts.compared > 0), counts.intersections, u64::from(result.is_ok()),
    ]) {
        increment(counter, epoch, n);
    }
    if let Err(example) = result {
        gap(epoch, example.reason, example.range, example.write, example.draw);
        return None;
    }
    Some(Covered {
        position: draw.position, base: draw.section_base, bit: draw.bit, publication: draw.publication_at_draw,
    })
}

// The regular guest mapping is private. Section-backed guest mappings can
// alias at different virtual addresses, so they require a physical offset
// provider before they can take this proof path.
fn backing(base: u64, bytes: u64, mapping: u64, generation: u64) -> Option<Backing> {
    let end = base.checked_add(bytes)?;
    if base == 0 || bytes == 0 || generation == 0 || crate::sections::on()
        || crate::mem::rg_table(base, end) != Some(true)
    {
        return None;
    }
    let unchanged = super::super::span::mapping_unchanged(mapping, base..end);
    Some(Backing {
        domain: 1, generation, seal_generation: if unchanged { generation } else { u64::MAX },
        offset: base, bytes,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PublicationSeal {
    epoch: u64,
    lifetime: Lifetime,
    backing: Option<Backing>,
}

pub(super) fn capture_epoch() -> u64 { EPOCH.load(Relaxed) }

pub(super) fn seal_publication(epoch: u64, copy: RecordCopy) -> PublicationSeal {
    let _cost = PhaseTimer::start(Phase::CullSeal, epoch);
    let (_, bytes, mapping, allocation, _) = copy.cull_publication();
    PublicationSeal {
        epoch, lifetime: super::indirect::cull_lifetime(copy),
        backing: backing(copy.base, bytes, mapping, allocation),
    }
}

#[derive(Default)]
pub(in crate::gpu::native_pass) struct Writers {
    frame: Option<(u64, u32)>,
    ranges: Vec<WriteRange>,
    loss: bool,
    full: bool,
}

impl Writers {
    fn for_frame(&mut self, epoch: u64, frame: u32) {
        if self.frame == Some((epoch, frame)) { return; }
        self.frame = Some((epoch, frame));
        self.loss = false;
        self.full = false;
        self.ranges.clear();
        order::visit_recordings(epoch, false, |row, receipt| {
            if row.frame != frame || !matches!(row.event, Event::Clear | Event::Dispatch) {
                return;
            }
            let Some(receipt) = receipt else {
                self.loss = true;
                return;
            };
            if self.ranges.len() == MAX_WRITES {
                self.full = true;
                return;
            }
            let position = receipt.key.into();
            let write = if row.event == Event::Clear {
                let [_, base, _, words] = row.args;
                let mapping = row.invocation;
                WriteRange {
                    kind: Writer::Clear, position,
                    args: words.checked_mul(4).filter(|&bytes| bytes == ARG_BYTES)
                        .and_then(|bytes| backing(base, bytes, mapping, mapping)),
                    indices: None,
                }
            } else {
                let destination = receipt.cull_destination();
                WriteRange {
                    kind: Writer::Dispatch, position,
                    args: destination.and_then(|d| backing(d.args, ARG_BYTES, d.mapping, d.mapping)),
                    indices: destination.and_then(|d| backing(d.indices, INDEX_BYTES, d.mapping, d.mapping)),
                }
            };
            self.ranges.push(write);
        });
    }

    pub(in crate::gpu::native_pass) fn compare(
        &mut self, epoch: u64, bit: u16, projection: Option<&super::Projection>,
        receipt: Option<Receipt>, actual: &Member,
    ) {
        // Include the frame's writer scan and the final comparison. Section
        // backing was checked at submission, outside this interval.
        let _cost = PhaseTimer::start(Phase::CullSeal, epoch);
        let Some(receipt) = receipt.filter(|receipt| receipt.recording.event == Event::Draw) else {
            let _ = seal(epoch, None);
            return;
        };
        let position = Position::from(receipt.key);
        let Some((copy, captured)) = projection.and_then(|p| p.indirect.zip(p.cull_seal)) else {
            let reason = match projection.and_then(|p| p.indirect_failure) {
                Some(super::indirect::Failure::Retired) => Gap::Retired,
                Some(super::indirect::Failure::Remapped) => Gap::Remapped,
                _ => Gap::Publication,
            };
            gap(epoch, reason, None, None, Some(position));
            return;
        };
        let (section, bytes, _, _, publication) = copy.cull_publication();
        if section != receipt.recording.args[3] || captured.epoch != epoch {
            gap(epoch, Gap::Publication, None, None, Some(position));
            return;
        }
        self.for_frame(epoch, receipt.recording.frame);
        let draw = Draw {
            position, section_base: copy.base, section_bytes: bytes,
            section_backing: captured.backing,
            publication_at_draw: publication, publication_at_seal: captured.lifetime, bit,
        };
        if self.full {
            gap(epoch, Gap::Capacity, draw.record(), None, Some(position));
            return;
        }
        let loss = self.loss || order::capture_has_loss(epoch);
        if let Some(covered) = seal(epoch, Some((&draw, &self.ranges, loss))) {
            covered.compare(bit, copy, actual);
        }
    }
}

pub(in crate::gpu::native_pass) fn render(out: &mut String, label: &str, epoch: u64) {
    let [physical_destinations, clears_matched, dispatches_matched, sections_compared, intersections, draws_matched, words_equal, words_mismatch] =
        TOTALS.each_ref().map(|counter| count(counter, epoch));
    let retired_before_draw = count(&REASONS[Gap::Retired as usize], epoch);
    let reasons = Gap::ALL.into_iter().filter_map(|reason| {
        let n = count(&REASONS[reason as usize], epoch);
        (n != 0).then(|| format!("{}:{n}", reason.name()))
    }).collect::<Vec<_>>();
    let reason = if reasons.is_empty() { "none".into() } else { reasons.join(",") };
    let first = FIRST.get().and_then(|first| first.try_update(|example| {
        (example.epoch == epoch).then(|| example.clone())
    })).flatten().map(|example| {
        let range = example.range.as_ref().unwrap();
        let position = |p: Option<Position>| p.map_or("none".into(), |p| {
            format!("{}:{}:{}:{}", p.queue, p.n, p.ordinal, p.s)
        });
        format!("{}:{:#x}..{:#x}:write={}:draw={}", example.reason.name(), range.start,
            range.end, position(example.write), position(example.draw))
    }).unwrap_or_else(|| "none".into());
    let _ = writeln!(out,
        "NPASS CULL label={label} physical_destinations={physical_destinations} clears_matched={clears_matched} dispatches_matched={dispatches_matched} draws_matched={draws_matched} sections_compared={sections_compared} intersections={intersections} retired_before_draw={retired_before_draw} words_equal={words_equal} words_mismatch={words_mismatch} reason={reason} first={first}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: u32) -> Position {
        Position { epoch: 1, queue: 9, n: 5, ordinal: 0, s }
    }

    fn backing(offset: u64, bytes: u64) -> Backing {
        Backing { domain: 6, generation: 4, seal_generation: 4, offset, bytes }
    }

    fn draw() -> Draw {
        Draw {
            position: at(100), section_base: 0x13000000, section_bytes: 180,
            section_backing: Some(backing(0x8000000, 180)),
            publication_at_draw: 1, publication_at_seal: Lifetime::Live(1), bit: 8,
        }
    }

    fn writes() -> [WriteRange; 2] {
        [
            WriteRange { kind: Writer::Clear, position: at(20), args: Some(backing(0x1000, ARG_BYTES)), indices: None },
            WriteRange {
                kind: Writer::Dispatch, position: at(60), args: Some(backing(0x1000, ARG_BYTES)),
                indices: Some(backing(0x80000, INDEX_BYTES)),
            },
        ]
    }

    #[test]
    fn sparse_bits_keep_their_record_offsets() {
        let mut draw = draw();
        assert_eq!(draw.record(), Some(0x130000a0..0x130000b4));
        assert!(prove(&draw, &writes(), &mut Matches::default()).is_ok());
        draw.bit = 9;
        assert!(draw.record().is_none());
    }

    #[test]
    fn same_address_reuse_or_retirement_refuses_the_copy() {
        let mut draw = draw();
        draw.publication_at_seal = Lifetime::Live(2);
        assert_eq!(prove(&draw, &writes(), &mut Matches::default()).unwrap_err().reason, Gap::Reused);
        draw.publication_at_seal = Lifetime::Retired;
        assert_eq!(prove(&draw, &writes(), &mut Matches::default()).unwrap_err().reason, Gap::Retired);
    }

    #[test]
    fn a_remapped_destination_refuses_the_same_virtual_range() {
        let draw = draw();
        let mut writes = writes();
        let mut remapped = writes[1].args.unwrap();
        remapped.seal_generation += 1;
        writes[1].args = Some(remapped);
        let gap = prove(&draw, &writes, &mut Matches::default()).unwrap_err();
        assert_eq!(gap.reason, Gap::Remapped);
        assert_eq!(gap.write, Some(writes[1].position));
        assert_eq!(gap.draw, Some(draw.position));
    }

    #[test]
    fn a_dispatch_consumes_only_its_matching_root() {
        let destination = Destination { args: 0x2000, indices: 0x80000, mapping: 9 };
        let pending = Pending { epoch: 5, site: ROOTS[0], producer: 7, frame: 12, root: 23, destination };
        PENDING.set(Some(pending));
        assert_eq!(take_dispatch(5, 0xada5fa, 7, 12, 24), None);
        PENDING.set(Some(pending));
        assert_eq!(take_dispatch(5, 0xada5fa, 7, 12, 23), Some(destination));
        assert_eq!(take_dispatch(5, 0xada5fa, 7, 12, 23), None);
    }

    #[test]
    fn physical_alias_refuses_both_ordered_and_unordered_writes() {
        let draw = draw();
        let mut writes = writes();
        writes[1].indices = Some(backing(0x1600000, INDEX_BYTES));
        assert_eq!(prove(&draw, &writes, &mut Matches::default()).unwrap_err().reason, Gap::Alias);
        writes[1].position.queue += 1;
        assert_eq!(prove(&draw, &writes, &mut Matches::default()).unwrap_err().reason, Gap::UnorderedWrite);
        writes[1].indices = None;
        assert_eq!(prove(&draw, &writes, &mut Matches::default()).unwrap_err().reason, Gap::Physical);
    }
}
