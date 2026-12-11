//! Command evidence from a single run-all replay. The original holes and verdicts still belong to the scheduler.
#[cfg(test)]
mod audit;
pub(crate) mod what_if;
pub(crate) mod writer_log;

use writer_log::{ExecutedWrite, Execution, Extent, ReadVersion, Reservation, Unrecorded, WriterFence, WriterOwner, WriterPiece, WriterPrefix};

use super::seam::{Hole, Reason};
use crate::gpu::native_frame::compute::{At, GuestRange, Verdict, cmd_name};
use crate::gpu::native_frame::images::{ImageDiagnostics, ImageDiagnosticsOn, NoDiag};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashSet};
use std::fmt::Write;
use std::sync::Arc;

/// The diagnostic storage and hooks selected together before any replay frame.
pub(crate) trait ReplayDiagnostics: 'static {
    const ENABLED: bool;
    type Images: ImageDiagnostics;
    type Census: Census;
    type WhatIf: what_if::Policy;
    type Frame;
    type Totals: Default;
    type ReaderPacket: Default;
    type CpPacket: Default + Send + Sync;
    type CpWrites: Default;
    type WriterFence: WriterFence;

    fn start(totals: &Self::Totals, index: usize) -> Self::Frame;
    // Called only in a compile-time enabled arm.
    fn collecting(frame: &mut Self::Frame) -> &mut Frame;
    fn what_if(frame: &mut Self::Frame) -> &mut what_if::Scope;
    fn finish(frame: Self::Frame, totals: &mut Self::Totals) -> Option<String> {
        Self::finish_spilled(frame, totals, None)
    }
    /// `finish`, with the what-if part of the report written to `spill` as it grows (the returned text is then the canonical
    /// part only; the what-if part follows it in the file).
    fn finish_spilled(frame: Self::Frame, totals: &mut Self::Totals, spill: Option<&mut crate::seal_audit::spill::Spill>) -> Option<String>;
    fn text(totals: &Self::Totals) -> Option<String>;
    // Only used in the enabled reader, including when returning from a nested buffer.
    fn packet(slot: &mut Self::ReaderPacket) -> &mut Option<(At, u32, bool)>;
    fn cp_packet(slot: &Self::CpPacket) -> &parking_lot::Mutex<Option<(At, u32, bool)>>;
    fn cp_writes(slot: &mut Self::CpWrites) -> &mut Vec<CpWrite>;

}

#[derive(Clone, Copy)]
pub(crate) struct CpWrite {
    pub at: At,
    pub opcode: u32,
    pub span: GuestRange,
}

impl ReplayDiagnostics for NoDiag {
    const ENABLED: bool = false;
    type Images = NoDiag;
    type Census = NoDiag;
    type WhatIf = what_if::Off;
    type Frame = ();
    type Totals = ();
    type ReaderPacket = ();
    type CpPacket = ();
    type CpWrites = ();
    type WriterFence = ();

    #[inline(always)]
    fn start(_: &(), _: usize) {}

    fn collecting(_: &mut ()) -> &mut Frame { unreachable!("diagnostics disabled") }
    fn what_if(_: &mut ()) -> &mut what_if::Scope { unreachable!("WhatIf disabled") }

    #[inline(always)]
    fn finish_spilled(_: (), _: &mut (), _: Option<&mut crate::seal_audit::spill::Spill>) -> Option<String> { None }

    #[inline(always)]
    fn text(_: &()) -> Option<String> { None }

    fn packet(_: &mut ()) -> &mut Option<(At, u32, bool)> { unreachable!("diagnostics disabled") }
    fn cp_packet(_: &()) -> &parking_lot::Mutex<Option<(At, u32, bool)>> { unreachable!("AllWhy disabled") }
    fn cp_writes(_: &mut ()) -> &mut Vec<CpWrite> { unreachable!("AllWhy disabled") }
}

pub(in crate::gpu::native_frame) type Collect = Collector<ReplayCensus, ImageDiagnosticsOn>;
pub(in crate::gpu::native_frame) type CollectWithWhatIf = Collector<ReplayCensus, ImageDiagnosticsOn, what_if::On>;

pub(in crate::gpu::native_frame) struct Collector<C, I, W = what_if::Off>(std::marker::PhantomData<(C, I, W)>);

pub(in crate::gpu::native_frame) struct Collected<W: what_if::Policy> {
    canonical: Frame,
    what_if: W::Frame,
}

// Existing image fixtures use the ordinary collector as a Frame.
#[cfg(test)]
impl std::ops::Deref for Collected<what_if::Off> {
    type Target = Frame;

    fn deref(&self) -> &Frame { &self.canonical }
}

#[cfg(test)]
impl std::ops::DerefMut for Collected<what_if::Off> {
    fn deref_mut(&mut self) -> &mut Frame { &mut self.canonical }
}

pub(in crate::gpu::native_frame) struct CollectedTotals<W: what_if::Policy> {
    canonical: Totals,
    what_if: W::Totals,
}

impl<W: what_if::Policy> Default for CollectedTotals<W> {
    fn default() -> Self {
        Self { canonical: Totals::default(), what_if: W::Totals::default() }
    }
}

impl<C: Census, I: ImageDiagnostics, W: what_if::Policy> ReplayDiagnostics for Collector<C, I, W> {
    const ENABLED: bool = true;
    type Images = W::Images<I>;
    type Census = C;
    type WhatIf = W;
    type Frame = Collected<W>;
    type Totals = CollectedTotals<W>;
    type ReaderPacket = Option<(At, u32, bool)>;
    type CpPacket = parking_lot::Mutex<Option<(At, u32, bool)>>;
    type CpWrites = Vec<CpWrite>;
    type WriterFence = W::WriterFence;

    fn start(totals: &Self::Totals, index: usize) -> Self::Frame {
        let canonical = totals.canonical.frame(index);
        if W::ENABLED {
            canonical.writes.write().enable_execution();
        }
        let mut what_if = W::start(index);
        if W::ENABLED {
            W::collecting(&mut what_if).begin_range_seal();
        }
        Collected { canonical, what_if }
    }

    fn collecting(frame: &mut Self::Frame) -> &mut Frame { &mut frame.canonical }
    fn what_if(frame: &mut Self::Frame) -> &mut what_if::Scope { W::collecting(&mut frame.what_if) }

    fn finish_spilled(frame: Self::Frame, totals: &mut Self::Totals, spill: Option<&mut crate::seal_audit::spill::Spill>) -> Option<String> {
        if W::ENABLED {
            let mut what_if = String::new();
            W::finish_spilled(frame.what_if, &frame.canonical, &mut totals.what_if, &mut what_if, spill);
            let mut text = frame.canonical.report(&mut totals.canonical);
            text.push_str(&what_if);
            Some(text)
        } else {
            Some(frame.canonical.report(&mut totals.canonical))
        }
    }

    fn text(totals: &Self::Totals) -> Option<String> {
        let mut text = totals.canonical.text();
        if W::ENABLED {
            W::text(&totals.what_if, &mut text);
        }
        Some(text)
    }

    fn packet(slot: &mut Self::ReaderPacket) -> &mut Self::ReaderPacket { slot }
    fn cp_packet(slot: &Self::CpPacket) -> &Self::CpPacket { slot }
    fn cp_writes(slot: &mut Self::CpWrites) -> &mut Vec<CpWrite> { slot }
}

/// Strict issue replay uses the census with AllWhy disabled.
pub(in crate::gpu::native_frame) struct StrictCensus;

impl ReplayDiagnostics for StrictCensus {
    const ENABLED: bool = false;
    type Images = super::super::images::ImageCensusOnly;
    type Census = ReplayCensus;
    type WhatIf = what_if::Off;
    type Frame = ();
    type Totals = ();
    type ReaderPacket = ();
    type CpPacket = ();
    type CpWrites = ();
    type WriterFence = ();

    fn start(_: &(), _: usize) {}
    fn collecting(_: &mut ()) -> &mut Frame { unreachable!("AllWhy disabled") }
    fn what_if(_: &mut ()) -> &mut what_if::Scope { unreachable!("WhatIf disabled") }
    fn finish_spilled(_: (), _: &mut (), _: Option<&mut crate::seal_audit::spill::Spill>) -> Option<String> { None }
    fn text(_: &()) -> Option<String> { None }
    fn packet(_: &mut ()) -> &mut Option<(At, u32, bool)> { unreachable!("AllWhy disabled") }
    fn cp_packet(_: &()) -> &parking_lot::Mutex<Option<(At, u32, bool)>> { unreachable!("AllWhy disabled") }
    fn cp_writes(_: &mut ()) -> &mut Vec<CpWrite> { unreachable!("AllWhy disabled") }
}

pub(crate) trait Census: 'static {
    const ENABLED: bool;
    type Tables: super::super::compute::TableCounter;
    type Rows: Default;

    fn record(rows: &Self::Rows, row: impl FnOnce(&mut CensusRows));
    fn take(rows: &mut Self::Rows) -> CensusRows;
}

#[derive(Default)]
pub(crate) struct CensusRows {
    pub pixel_words: BTreeMap<String, u64>,
    pub cover: BTreeMap<&'static str, u64>,
    pub targets: super::super::targetstate::Tally,
}

impl Census for NoDiag {
    const ENABLED: bool = false;
    type Tables = ();
    type Rows = ();

    #[inline(always)]
    fn record(_: &(), _: impl FnOnce(&mut CensusRows)) {}

    fn take(_: &mut ()) -> CensusRows { CensusRows::default() }
}

pub(in crate::gpu::native_frame) struct ReplayCensus;

impl Census for ReplayCensus {
    const ENABLED: bool = true;
    type Tables = super::super::compute::TableExtentCounts;
    type Rows = std::cell::RefCell<CensusRows>;

    #[inline(always)]
    fn record(rows: &Self::Rows, row: impl FnOnce(&mut CensusRows)) {
        row(&mut rows.borrow_mut());
    }

    fn take(rows: &mut Self::Rows) -> CensusRows { std::mem::take(rows.get_mut()) }
}

#[cfg(test)]
pub(crate) trait ParityFixture {
    type Outcome: PartialEq + std::fmt::Debug;

    fn run<D: ReplayDiagnostics, P: super::super::prtpics::policy::Policy>(&self, run_all: bool) -> Self::Outcome;
}

#[cfg(test)]
pub(crate) fn check_parity(fixture: impl ParityFixture) {
    use super::super::{images::ImageAllWhyOnly, prtpics::policy::{Off, Record}};
    type AllWhyOnly = Collector<NoDiag, ImageAllWhyOnly>;
    fn cell<F: ParityFixture, D: ReplayDiagnostics, P: super::super::prtpics::policy::Policy>(
        fixture: &F, run_all: bool, baseline: Option<&F::Outcome>,
    ) -> F::Outcome {
        let label = format!("run_all={run_all} census={} allwhy={} pictures={}", <D::Census as Census>::ENABLED, D::ENABLED, P::ENABLED);
        eprintln!("parity cell {label}");
        let observed = fixture.run::<D, P>(run_all);
        if let Some(baseline) = baseline {
            assert_eq!(*baseline, observed, "recorder parity differs in {label}");
        }
        observed
    }

    for run_all in [false, true] {
        let baseline = cell::<_, NoDiag, Off>(&fixture, run_all, None);
        cell::<_, NoDiag, Record>(&fixture, run_all, Some(&baseline));
        cell::<_, StrictCensus, Off>(&fixture, run_all, Some(&baseline));
        cell::<_, StrictCensus, Record>(&fixture, run_all, Some(&baseline));
        cell::<_, AllWhyOnly, Off>(&fixture, run_all, Some(&baseline));
        cell::<_, AllWhyOnly, Record>(&fixture, run_all, Some(&baseline));
        cell::<_, Collect, Off>(&fixture, run_all, Some(&baseline));
        cell::<_, Collect, Record>(&fixture, run_all, Some(&baseline));
    }
    type ShadowOnly = Collector<NoDiag, ImageAllWhyOnly, what_if::On>;
    assert_eq!(fixture.run::<AllWhyOnly, Off>(true), fixture.run::<ShadowOnly, Off>(true));
    assert_eq!(fixture.run::<AllWhyOnly, Record>(true), fixture.run::<ShadowOnly, Record>(true));
    assert_eq!(fixture.run::<Collect, Off>(true), fixture.run::<CollectWithWhatIf, Off>(true));
    assert_eq!(fixture.run::<Collect, Record>(true), fixture.run::<CollectWithWhatIf, Record>(true));
}

type Name = Arc<str>;
type Names = Arc<parking_lot::Mutex<HashSet<Name>>>;
type Writes = Arc<parking_lot::RwLock<WriterIndex>>;

fn intern(names: &Names, value: &str) -> Name {
    let mut pool = names.lock();
    if let Some(name) = pool.get(value) {
        return name.clone();
    }
    let name: Name = Arc::from(value);
    pool.insert(name.clone());
    name
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    frame: usize,
    queue: u32,
    seq: u64,
}

#[derive(Clone, Default)]
struct Failure {
    observed_cause: bool,
    missing_writer: bool,
    independent: bool,
    cascade: bool,
    writers: BTreeSet<WriterRef>,
    details: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WriterRef {
    pub frame: usize,
    pub cmd: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ImageWork {
    Texture([u32; 8], bool),
    Target(Option<u32>),
    Refill(u64, u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ImageCheck {
    StorageOverwrite,
    TextureInitialContents,
    TextureMemoryBind,
    TextureRebind,
    TargetInitialContents,
    TargetMemoryBind,
    SampleCountOffer,
    CubeOffer,
    RefillSource,
    RefillStaging,
    RefillUpload,
    RefillDeviceDetile,
}

impl ImageCheck {
    fn label(self) -> &'static str {
        match self {
            Self::StorageOverwrite => "storage_refill:whole_overwrite_proof",
            Self::TextureInitialContents => "texture_create:initial_contents",
            Self::TextureMemoryBind => "texture_create:image_memory_bind",
            Self::TextureRebind => "texture_rebind:allocation_and_contents",
            Self::TargetInitialContents => "target_create:initial_contents",
            Self::TargetMemoryBind => "target_create:image_memory_bind",
            Self::SampleCountOffer => "image_create:sample_count_offer",
            Self::CubeOffer => "image_create:cube_compatible_offer",
            Self::RefillSource => "image_refill:source_after_sync",
            Self::RefillStaging => "image_refill:staging_allocation",
            Self::RefillUpload => "image_refill:recorded_upload",
            Self::RefillDeviceDetile => "image_refill:device_detile_pipeline",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ImageOrigin {
    pub frame: usize,
    pub at: At,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageStage {
    CreateImage,
    PlaceImageMemory,
    BindImageMemory,
    ViewImage,
    ViewCube,
    ViewFormat,
    CreateView,
    SavedPlane,
    InitialContents,
    ResidencyRoute,
    MapCopy { first_generation: u64, last_generation: u64 },
    ColorClearImage,
    ColorClearFill,
    ColorClearRefill,
    ColorClearOverlap,
    DepthClearClaim,
    RefillSync,
    RefillSource,
    RefillStaging,
    RefillDetile,
    RefillRecord,
    DepthRestoreSetup,
    DepthRestoreSource,
    DepthRestoreCpu,
    DepthRestoreDevice,
    DepthRestoreClear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageRegion {
    pub base: u64,
    pub image: ash::vk::Image,
    pub aspect: u32,
    pub levels: (u32, u32),
    pub layers: (u32, u32),
    pub rect: Option<(i32, i32, u32, u32)>,
    pub samples: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ImageSource {
    pub origin: ImageOrigin,
    pub occurrence: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ImageResult {
    Failed(&'static str),
    Blocked(ImageStage),
    Fallback(&'static str),
    DeferredContents { name: String, sources: BTreeSet<ImageSource> },
    /// A rule's own predicate after the operation's native stop (`after`): a research line only (`Evidence::research`).
    Research { name: &'static str, after: &'static str },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImageFinding {
    pub owner: Option<ImageOrigin>,
    pub occurrence: usize,
    pub stage: ImageStage,
    pub region: Option<ImageRegion>,
    pub result: ImageResult,
}

#[derive(Clone, Copy)]
pub(crate) struct CommandHoles<'a> {
    pub at: At,
    pub start: usize,
    pub holes: &'a [Hole],
}

impl ImageFinding {
    fn location(&self) -> String {
        use ash::vk::Handle as _;
        let mut detail = format!("image operation {} {:?}", self.occurrence, self.stage);
        if let Some(r) = self.region {
            let _ = write!(detail, " base={:#x} image={:#x} aspect={:#x} mips={}+{} layers={}+{}",
                r.base, r.image.as_raw(), r.aspect, r.levels.0, r.levels.1, r.layers.0, r.layers.1);
            if let Some((x, y, w, h)) = r.rect { let _ = write!(detail, " rect={x},{y}+{w}x{h}"); }
            if let Some(mask) = r.samples { let _ = write!(detail, " samples={mask:#x}"); }
        }
        detail
    }
}

#[derive(Clone, Default)]
pub(crate) struct Evidence {
    strict: BTreeMap<Name, Failure>,
    /// The failing rules of `strict` in the order they were first written (`NativeStop::nested` takes the first of them as the stop;
    /// the map's own order is alphabetical). Cost: one clone of an interned name per new failing rule, nothing per repeat.
    strict_order: Vec<Name>,
    taint: BTreeSet<Name>,
    unknown: BTreeSet<Name>,
    /// Research lines: what a rule's own predicate found after the command's native stop (`research`). Diagnostic only: never a
    /// failing rule of the row, never counted in the totals, never a root, never sealed.
    research: BTreeSet<String>,
    pending_images: BTreeMap<(ImageWork, ImageCheck), usize>,
    image_fallbacks: BTreeSet<String>,
    emitted_attachments: BTreeSet<Hole>,
    names: Option<Names>,
    writes: Option<Writes>,
    pub(in crate::gpu::native_frame) observe_table_slots: bool,
    pub(in crate::gpu::native_frame) want_table_probe: bool,
    pub(in crate::gpu::native_frame) table_slot_domains: Vec<(usize, what_if::Outcome)>,
    pub(in crate::gpu::native_frame) table_probe: Option<Result<what_if::wifrange::table_probe::Job, &'static str>>,
}

impl Evidence {
    #[cfg(test)]
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.strict.contains_key(name)
    }

    /// Test view of the report: one line per failing rule (with its details) and per unevaluated check, in order.
    #[cfg(test)]
    pub(crate) fn reason_lines(&self) -> Vec<String> {
        let failures = self.strict.iter().map(|(name, f)| format!("failure {name} {:?}", f.details));
        let unknown = self.unknown.iter().map(|name| format!("unevaluated {name}"));
        let research = self.research.iter().map(|line| format!("research {line}"));
        failures.chain(unknown).chain(research).collect()
    }

    pub(crate) fn has_failure(&self) -> bool {
        !self.strict.is_empty()
    }

    fn named(&self, value: &str) -> Name {
        self.names
            .as_ref()
            .map_or_else(|| Arc::from(value), |names| intern(names, value))
    }

    fn strict_entry(&mut self, value: &str) -> &mut Failure {
        let name = self.named(value);
        if !self.strict.contains_key(&name) {
            self.strict_order.push(name.clone());
        }
        self.strict.entry(name).or_default()
    }

    /// The first failing rule in the order it was written, not the alphabetical first.
    pub(crate) fn first_failure(&self) -> Option<&Name> {
        self.strict_order.first()
    }

    pub(crate) fn related(&self) -> Self {
        Self {
            names: self.names.clone(),
            writes: self.writes.clone(),
            ..Self::default()
        }
    }

    /// The old resolver mark keeps its Unrun cutoff. Hold the typed cutoff alongside
    /// it for the same occurrence, only for WhatIf's deferred reads.
    pub(crate) fn mark_resolver_writer_read(&self, unrun: &super::seam::Unrun, owner: WriterOwner) {
        if let Some(writes) = &self.writes {
            let mut index = writes.write();
            index.import_unrun(&unrun.log, Some(owner));
            index.mark_resolver_read(owner.at);
        }
    }

    pub(crate) fn overlapping_writers(&self, range: GuestRange, include_images: bool) -> Vec<u64> {
        let end = range.base.saturating_add(range.len);
        self.writes.as_ref().map_or_else(Vec::new, |writes| {
            let index = writes.read();
            index.before(index.legacy_visible, range.base, end, include_images)
        })
    }

    pub(crate) fn failure(&mut self, name: impl AsRef<str>) {
        self.strict_entry(name.as_ref()).independent = true;
    }

    pub(crate) fn detail(&mut self, name: &str, detail: impl Into<String>) {
        self.strict_entry(name).details.insert(detail.into());
    }

    /// The command remains the consumer. The attachment hole's At describes its producer.
    pub(crate) fn attachment_hole(&mut self, hole: &Hole) {
        self.actual_failure(&hole.name);
        self.strict_entry(&hole.name).observed_cause = true;
        if let Some(span) = hole.span {
            self.detail(&hole.name, format!("color={:#x} mips={}..={} layers={}+{}",
                span.base, span.lo, span.hi, span.first, span.count));
        }
        if let Some(area) = hole.area {
            self.detail(&hole.name, format!("area={},{},{}x{}", area.x, area.y, area.w, area.h));
        }
        if let Some(writer) = hole.at {
            self.detail(&hole.name, format!("producer=q{} submit={} packet={:#x} seq={}",
                writer.queue, writer.submit, writer.packet, writer.seq));
        }
    }

    pub(crate) fn emitted_attachment(&mut self, hole: &Hole) {
        self.emitted_attachments.insert(hole.clone());
    }

    /// Retain a planner refusal's constituent cause without manufacturing a root from its address.
    pub(crate) fn caused_by(&mut self, verdict: &str, cause: &str) {
        let Some(source) = self.strict.get(cause).cloned() else { return };
        let target = self.strict_entry(verdict);
        target.independent |= source.independent;
        target.cascade |= source.cascade;
        target.missing_writer |= source.missing_writer;
        target.writers.extend(source.writers);
    }

    /// A finding of the research pass after a native stop: `<rule>: <where>: after native stop at <stop>`. The native decision is the
    /// stop alone (its own `failure`); this line explains what a later rule's predicate says on the inputs read so far and is never a
    /// failing rule, a root, a witness or a sealed outcome. Cost: one string per finding, run-all only, only on a refused command.
    pub(crate) fn research(&mut self, line: impl Into<String>) {
        self.research.insert(line.into());
    }

    /// Merges a nested observer's evidence of the same command (`related()` scratch) into this one, as if it had been written here.
    pub(crate) fn absorb(&mut self, later: Evidence) {
        let Evidence { strict, strict_order, taint, unknown, research, pending_images, image_fallbacks, emitted_attachments, names: _, writes: _,
            observe_table_slots, want_table_probe, table_slot_domains, table_probe } = later;
        let mut strict = strict;
        for name in strict_order {
            if let Some(failure) = strict.remove(&name) {
                self.absorb_failure(name, failure);
            }
        }
        // A rule with no recorded order (cannot happen through `strict_entry`) keeps the map's order after the recorded ones.
        for (name, failure) in strict {
            self.absorb_failure(name, failure);
        }
        self.taint.extend(taint);
        self.unknown.extend(unknown);
        self.research.extend(research);
        for ((work, check), uses) in pending_images {
            let target = self.pending_images.entry((work, check)).or_default();
            *target = if matches!(work, ImageWork::Refill(..)) { 1 } else { *target + uses };
        }
        self.image_fallbacks.extend(image_fallbacks);
        self.emitted_attachments.extend(emitted_attachments);
        self.observe_table_slots |= observe_table_slots;
        self.want_table_probe |= want_table_probe;
        self.table_slot_domains.extend(table_slot_domains);
        if self.table_probe.is_none() {
            self.table_probe = table_probe;
        }
    }

    fn absorb_failure(&mut self, name: Name, failure: Failure) {
        if !self.strict.contains_key(&name) {
            self.strict_order.push(name.clone());
        }
        {
            let target = self.strict.entry(name).or_default();
            target.observed_cause |= failure.observed_cause;
            target.missing_writer |= failure.missing_writer;
            target.independent |= failure.independent;
            target.cascade |= failure.cascade;
            target.writers.extend(failure.writers);
            target.details.extend(failure.details);
        }
    }

    /// A nested observer's evidence written after the command's native stop `stop`: its failing rules come back as research lines (each
    /// with its details), never as a failing rule or a root of the command; everything else (unevaluated and pending checks, taints,
    /// fallbacks) keeps its own meaning, as `absorb`. Nothing is dropped.
    pub(crate) fn absorb_research(&mut self, mut later: Evidence, stop: &str) {
        later.strict_order.clear();
        // The research lines are a set: the order the rules were written in does not matter here.
        for (name, failure) in std::mem::take(&mut later.strict) {
            // The stop's own refusal reached again by a later observer is the same refusal, not a new finding.
            if &*name == stop { continue; }
            let details: Vec<_> = failure.details.into_iter().collect();
            let line = if details.is_empty() { name.to_string() } else { format!("{name} {}", details.join(" ")) };
            self.research.insert(format!("{line}: after native stop at {stop}"));
        }
        self.absorb(later);
    }

    pub(crate) fn unevaluated(&mut self, check: impl AsRef<str>) {
        self.unknown.insert(self.named(check.as_ref()));
    }

    pub(crate) fn evaluated(&mut self, check: &str) {
        self.unknown.remove(check);
    }

    pub(crate) fn image_pending(&mut self, work: ImageWork, check: ImageCheck) {
        let uses = self.pending_images.entry((work, check)).or_default();
        // An upload fulfills the physical cell for every caller of that cell.
        // Binds with identical inputs can still fail at different points.
        *uses = if matches!(work, ImageWork::Refill(..)) { 1 } else { *uses + 1 };
    }

    pub(crate) fn image_completed(&mut self, work: ImageWork, check: ImageCheck) {
        let key = (work, check);
        if self.pending_images.get(&key) == Some(&1) {
            self.pending_images.remove(&key);
        }
    }

    pub(crate) fn image_finding(&mut self, finding: ImageFinding) {
        match &finding.result {
            ImageResult::Failed(name) => {
                self.actual_failure(name);
                self.strict_entry(name).observed_cause = true;
                self.detail(name, finding.location());
            }
            ImageResult::Blocked(by) => self.unevaluated(format!("{}:requires {by:?}", finding.location())),
            ImageResult::Fallback(name) => {
                self.image_fallbacks.insert(format!("{name} {}", finding.location()));
            }
            ImageResult::Research { name, after } => {
                self.research(format!("{name}: {}: after native stop at {after}", finding.location()));
            }
            ImageResult::DeferredContents { name, sources } => {
                self.actual_failure(name);
                self.strict_entry(name).observed_cause = true;
                self.detail(name, finding.location());
                if sources.is_empty() {
                    self.unevaluated("image_initial_contents:originating_operation");
                }
                for source in sources {
                    let at = source.origin.at;
                    self.detail(name, format!("initial contents frame={} q{} submit={} packet={:#x} seq={} operation={}",
                        source.origin.frame, at.queue, at.submit, at.packet, at.seq, source.occurrence));
                }
            }
        }
    }

    pub(crate) fn reason(&mut self, reason: Reason) {
        if let Some(check) = reason.name.strip_prefix("unknown:") {
            self.unevaluated(check);
        } else if reason.cascade {
            self.dependency(reason.name, reason.roots);
        } else {
            self.failure(reason.name);
        }
    }

    pub(crate) fn dependency(
        &mut self,
        name: impl AsRef<str>,
        writers: impl IntoIterator<Item = u64>,
    ) {
        let failure = self.strict_entry(name.as_ref());
        failure.cascade = true;
        let mut writers = writers.into_iter().peekable();
        failure.missing_writer |= writers.peek().is_none();
        failure.writers.extend(writers.map(|cmd| WriterRef {
            frame: usize::MAX,
            cmd,
        }));
    }

    pub(crate) fn carried(
        &mut self,
        name: impl AsRef<str>,
        writers: impl IntoIterator<Item = WriterRef>,
    ) {
        let failure = self.strict_entry(name.as_ref());
        failure.cascade = true;
        failure.writers.extend(writers);
    }

    pub(crate) fn stand_in(&mut self, reason: &str, label: &str) {
        self.taint.insert(self.named(label));
        let failure = self.strict_entry(reason);
        failure.independent = true;
        failure.observed_cause = true;
    }

    pub(crate) fn taints(&mut self, taints: &[super::taint::TaintReason]) {
        for t in taints {
            self.taint_name(&t.kind, !t.roots.is_empty());
        }
    }

    /// This read used the saved replay's dense fallback. Strict accepts that route.
    pub(crate) fn replay_map_order_taint(&mut self) {
        self.taint.insert(self.named(super::super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN));
    }

    pub(crate) fn taint_name(&mut self, name: &str, has_roots: bool) {
        self.taint.insert(self.named(name));
        if name != super::super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN
            && !name.starts_with(super::taint::STAND_IN)
        {
            if has_roots {
                // Legacy taint roots can be capped or cover an entire surface. The direct
                // visitors supply the precise edges from command-time evidence.
                self.strict_entry(name).cascade = true;
            } else {
                self.actual_failure(name);
            }
            self.strict_entry(name).observed_cause = true;
        }
    }

    fn actual_failure(&mut self, name: &str) {
        if !self.strict.contains_key(name) {
            if matches!(
                name,
                "unrun_writer_read" | "indirect_args_unrun_writer" | "index_unrun_writer"
            ) {
                self.dependency(name, []);
            } else {
                self.failure(name);
            }
        }
    }

    pub(in crate::gpu::native_frame) fn actual_holes(&mut self, at: At, holes: &[Hole]) {
        self.actual_image_command_holes(CommandHoles { at, start: 0, holes }, &BTreeSet::new());
    }

    pub(crate) fn actual_image_command_holes(&mut self, range: CommandHoles<'_>, unowned: &BTreeSet<usize>) {
        for (index, hole) in range.holes.iter().enumerate() {
            if unowned.contains(&(range.start + index)) || hole.at.is_some_and(|at| at != range.at) { continue; }
            if self.emitted_attachments.contains(hole) {
                continue;
            }
            self.actual_failure(&hole.name);
            self.strict_entry(&hole.name).observed_cause = true;
            if let Some(detail) = hole.detail {
                self.detail(&hole.name, format!("{detail:#x}"));
            }
            if let Some(span) = hole.span {
                self.detail(&hole.name, format!("base={:#x} mips={}..={} layers={}+{}", span.base, span.lo, span.hi, span.first, span.count));
            }
            if let Some(area) = hole.area {
                self.detail(&hole.name, format!("area={:#x}:{},{}+{}x{}", area.surface, area.x, area.y, area.w, area.h));
            }
        }
    }
}

struct Row {
    at: At,
    opcode: u32,
    verdict: Option<Verdict>,
    first: Option<String>,
    reader_only: bool,
    cp: bool,
    tainted: bool,
    evidence: Evidence,
}

impl Row {
    fn new(at: At, opcode: u32, names: Names, writes: Writes) -> Self {
        Self {
            at,
            opcode,
            verdict: None,
            first: None,
            reader_only: false,
            cp: false,
            tainted: false,
            evidence: Evidence {
                names: Some(names),
                writes: Some(writes),
                ..Evidence::default()
            },
        }
    }
}

/// Rows are inserted in execution order, even when queue-local packet numbers sort differently.
pub(crate) struct Frame {
    frame: usize,
    names: Names,
    writes: Writes,
    rows: Vec<Row>,
    index: BTreeMap<(u32, u64), usize>,
    writer_index: BTreeMap<u64, usize>,
    events: BTreeSet<String>,
    owned_holes: BTreeSet<usize>,
}

impl Frame {
    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn new(frame: usize) -> Self {
        Self::with_names(frame, Names::default())
    }

    fn with_names(frame: usize, names: Names) -> Self {
        Self {
            frame,
            names,
            writes: Arc::new(parking_lot::RwLock::new(WriterIndex { frame_number: frame, ..WriterIndex::default() })),
            rows: Vec::new(),
            index: BTreeMap::new(),
            writer_index: BTreeMap::new(),
            events: BTreeSet::new(),
            owned_holes: BTreeSet::new(),
        }
    }

    fn row(&mut self, at: At, opcode: u32) -> &mut Row {
        let ix = *self.index.entry((at.queue, at.seq)).or_insert_with(|| {
            self.writer_index.insert(at.cmd(), self.rows.len());
            self.rows.push(Row::new(
                at,
                opcode,
                self.names.clone(),
                self.writes.clone(),
            ));
            self.rows.len() - 1
        });
        &mut self.rows[ix]
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn update_writes(&self, log: &[(u64, u64, u64, bool)]) {
        self.checkpoint_writers::<what_if::Off>(log);
    }

    pub(super) fn checkpoint_writers<W: what_if::Policy>(&self, log: &[(u64, u64, u64, bool)]) {
        let mut index = self.writes.write();
        if W::ENABLED {
            index.import_unrun(log, None);
        } else {
            index.import_notes::<false>(log, None);
        }
        index.legacy_visible = log.len();
    }

    pub(crate) fn image_finding(&mut self, finding: ImageFinding) {
        let row = finding.owner.filter(|owner| owner.frame == self.frame)
            .and_then(|owner| self.index.get(&(owner.at.queue, owner.at.seq)).copied());
        if let Some(row) = row {
            self.rows[row].evidence.image_finding(finding);
        } else {
            self.events.insert(format!("{} owner={:?} result={:?}", finding.location(), finding.owner, finding.result));
        }
    }

    /// Legacy stage test/consumer contract. The typed path uses `writer_read_view`.
    pub(in crate::gpu::native_frame) fn stage_writer_view(&self) -> StageWriterView {
        let legacy_prefix = self.writes.read().legacy_visible;
        WriterView { index: self.writes.clone(), frame: self.frame, legacy_prefix, prefix: None }
    }

    pub(crate) fn import_writer_notes(&self, unrun: &super::seam::Unrun, owner: Option<WriterOwner>) {
        self.writes.write().import_unrun(&unrun.log, owner);
    }

    /// Only call through the static WhatIf On arm, before recorder work for a write.
    /// Drain actual Unrun notes, reserve once per span, and resolve the reservation at the
    /// native record result. Queued CP slices are resolved together by `finish_cp_writes`.
    /// Use the native store's exact byte spans, or publish an envelope as MAY. Use `Origin`
    /// with a held source prefix for copies/materializations. Successful recording is provisional
    /// until the recorder's existing wait. A later failure in the containing command does not
    /// undo a successful sub-operation. Callers must hold the scheduler's replay world borrow.
    pub(crate) fn reserve_writer(&self, unrun: &super::seam::Unrun, extent: Extent<'_>, write: ExecutedWrite, queued_cp: bool) -> Option<Reservation> {
        let mut index = self.writes.write();
        index.import_unrun(&unrun.log, write.owner);
        index.reserve_write(extent, write, queued_cp)
    }

    pub(crate) fn finish_writer(&self, reservation: Option<Reservation>, success: bool) {
        if let Some(reservation) = reservation {
            self.writes.write().finish_write(reservation, success);
        }
    }

    pub(super) fn finish_cp_writes(&self, success: bool) {
        self.writes.write().finish_cp_batch(success);
    }

    pub(super) fn writer_read_prefix(&self, unrun: &super::seam::Unrun, owner: Option<WriterOwner>) -> WriterPrefix {
        let mut index = self.writes.write();
        index.import_unrun(&unrun.log, owner);
        index.take_prefix().expect("WhatIf writer index")
    }

    /// Hold at the actual read, after prior placement/close/writeback and before own outputs.
    pub(crate) fn writer_read_view(&self, unrun: &super::seam::Unrun, owner: Option<WriterOwner>) -> WriterView {
        WriterView::capture(&self.writes, &unrun.log, owner).expect("WhatIf writer index")
    }

    /// For the resolver's fence report. `legacy_len` comes from its existing Mark,
    /// while the typed prefix comes from the native resolver recording site.
    #[allow(dead_code)] // Typed producer adoption lands in the consumer piece.
    pub(crate) fn resolver_writer_view(&self, queue: u32, seq: u64, legacy_len: usize) -> Result<WriterView, Unrecorded> {
        let prefix = self.writes.read().resolver_read(queue, seq)?;
        Ok(WriterView { index: self.writes.clone(), frame: self.frame, legacy_prefix: legacy_len, prefix: Some(prefix) })
    }

    pub(crate) fn prefix_writers(&self, len: usize, base: u64, end: u64) -> Vec<u64> {
        let index = self.writes.read();
        index.before(len.min(index.legacy_visible), base, end, true)
    }

    pub(in crate::gpu::native_frame) fn start(&mut self, at: At, opcode: u32) -> &mut Evidence {
        &mut self.row(at, opcode).evidence
    }

    pub(super) fn opcode(&self, at: At) -> Option<u32> {
        self.index.get(&(at.queue, at.seq)).map(|&index| self.rows[index].opcode)
    }

    pub(super) fn reader_finding(&mut self, packet: Option<(At, u32, bool)>, name: &'static str, detail: u32) {
        use super::super::{NO_DETAIL, effects, name as cp};
        // These legacy Skips entries account for supported forms. They already appear in
        // the reader's census. See the accepting paths in effects.rs and Reader::private.
        if matches!(name, cp::BRANCH_MODE_CHAIN | cp::DMA_DATA_INDIRECT_FROM_BASE5
            | cp::WAIT_OP_COND_AS_WAIT | cp::WAIT_OP_WRITE_REG_AS_WRITE_WAIT
            | effects::DMA_DATA_SAS_IGNORED_WITH_SRC_SEL_L2)
        {
            return;
        }
        let Some((at, opcode, is_cp)) = packet else {
            self.events.insert(super::super::render_name(name, detail));
            return;
        };
        let row = self.row(at, opcode);
        row.cp |= is_cp;
        row.reader_only |= is_cp;
        // Skips can describe a partially applied packet. There is no consumer
        // verdict or writer proof. Keep the producer's name and full field value.
        row.evidence.failure(name);
        if detail != NO_DETAIL {
            row.evidence.detail(name, format!("{detail:#x}"));
        }
    }

    pub(super) fn cp_failure(
        &mut self, at: At, opcode: u32, reason: &'static str, span: GuestRange,
        check: &str, blocked: Option<&str>, actual: Option<usize>,
    ) {
        if let Some(index) = actual {
            self.owned_holes.insert(index);
        }
        let row = self.row(at, opcode);
        row.cp = true;
        row.reader_only = true;
        if actual.is_some() {
            row.evidence.actual_failure(reason);
            row.evidence.strict_entry(reason).observed_cause = true;
        } else {
            row.evidence.failure(reason);
        }
        row.evidence.detail(reason, format!("{check} {:#x}+{:#x}", span.base, span.len));
        if let Some(blocked) = blocked {
            row.evidence.unevaluated(blocked);
        }
    }

    pub(in crate::gpu::native_frame) fn finish(
        &mut self,
        at: At,
        opcode: u32,
        verdict: Verdict,
        first: Option<String>,
        tainted: bool,
        reader_only: bool,
    ) {
        let row = self.row(at, opcode);
        debug_assert!(row.verdict.is_none());
        if let Some(name) = &first {
            row.evidence.actual_failure(name);
            row.evidence.strict_entry(name).observed_cause = true;
        }
        row.verdict = Some(verdict);
        row.first = first;
        row.tainted = tainted;
        row.reader_only = reader_only;
    }

    /// The ring/USE holes carry queue and sequence, and may carry the *data* address in At::packet.
    pub(crate) fn fenced(&mut self, hole: &Hole, writers: Option<Vec<u64>>) {
        if hole.name == super::super::lodfeed::name::DEVICE_TAINT {
            // The LOD_STATS kernel writes a zero sequence for the whole feedback interval.
            // See rdna::translate::lodfeed::build_kernel's append of CODE_LOD_STATS_TAINT.
            self.events.insert(hole.name.clone());
            return;
        }
        if let Some(ix) = hole.at.and_then(|a| self.index.get(&(a.queue, a.seq))) {
            let evidence = &mut self.rows[*ix].evidence;
            if let Some(writers) = writers {
                evidence.dependency(hole.name.as_str(), writers);
            } else if hole.name == "ring_use_unmarked" || hole.name == "ring_use_unknown" {
                evidence.unevaluated(hole.name.as_str());
            } else {
                evidence.actual_failure(&hole.name);
            }
            if let Some(failure) = evidence.strict.get_mut(hole.name.as_str()) {
                failure.observed_cause = true;
                if let Some(detail) = hole.detail {
                    failure.details.insert(format!("{detail:#x}"));
                }
            }
        } else {
            self.events.insert(hole.name.clone());
        }
    }

    /// The scheduler owns this exact suffix while the consumer has the frame lock.
    pub(super) fn own_command_holes(&mut self, start: usize, holes: &[Hole]) {
        self.owned_holes.extend(holes.iter().enumerate()
            .filter_map(|(offset, hole)| hole.at.is_none().then_some(start + offset)));
    }

    pub(in crate::gpu::native_frame) fn include_actual_holes(&mut self, holes: &[Hole]) {
        // Attachment records were owned by the consuming command when emitted.
        // In the legacy book an attachment's At can still describe its producer.
        let attachments: BTreeSet<_> = self.rows.iter_mut()
            .flat_map(|row| std::mem::take(&mut row.evidence.emitted_attachments)).collect();
        for (position, hole) in holes.iter().enumerate() {
            if self.owned_holes.contains(&position) {
                continue;
            }
            if attachments.contains(hole) {
                continue;
            }
            if hole.name == super::super::lodfeed::name::DEVICE_TAINT {
                self.events.insert(hole.name.clone());
                continue;
            }
            let Some(index) = hole.at.and_then(|at| self.index.get(&(at.queue, at.seq))) else {
                self.events.insert(hole.name.clone());
                continue;
            };
            let evidence = &mut self.rows[*index].evidence;
            if !evidence.strict.contains_key(hole.name.as_str()) && !evidence.unknown.contains(hole.name.as_str()) {
                evidence.actual_failure(&hole.name);
                evidence.strict_entry(&hole.name).observed_cause = true;
            }
            if let Some(detail) = hole.detail
                && let Some(failure) = evidence.strict.get_mut(hole.name.as_str())
            {
                failure.details.insert(format!("{detail:#x}"));
            }
        }
    }

    pub(crate) fn fenced_evidence(&mut self, queue: u32, seq: u64, input: &Evidence) {
        let Some(&row) = self.index.get(&(queue, seq)) else {
            return;
        };
        let facts = &mut self.rows[row].evidence;
        for (name, failure) in &input.strict {
            let target = facts.strict.entry(name.clone()).or_default();
            target.observed_cause = true;
            target.independent |= failure.independent;
            target.cascade |= failure.cascade;
            target.missing_writer |= failure.missing_writer;
            target.writers.extend(failure.writers.iter().copied());
            target.details.extend(failure.details.iter().cloned());
        }
        facts.unknown.extend(input.unknown.iter().cloned());
        facts.research.extend(input.research.iter().cloned());
        facts.taint.extend(input.taint.iter().cloned());
    }

    pub(super) fn report(self, totals: &mut Totals) -> String {
        let mut all = String::new();
        let _ = writeln!(
            all,
            "# ALL REASONS (run-all) frame {} commands {}",
            self.frame,
            self.rows.len()
        );
        let mut origins: Vec<Origin> = Vec::with_capacity(self.rows.len());
        let mut formatted = BTreeMap::new();
        for (i, row) in self.rows.into_iter().enumerate() {
            let key = Key {
                frame: self.frame,
                queue: row.at.queue,
                seq: row.at.seq,
            };
            let mut origin = Origin::default();
            let mut incomplete = false;
            let mut rules = BTreeMap::new();
            let key_cmd = row.at.cmd();
            let writer_here = RootWriter {
                key: WriterRef { frame: self.frame, cmd: key_cmd },
                packet: row.at.packet,
            };
            for (name, failure) in row.evidence.strict {
                let mut roots = BTreeSet::new();
                let mut missing_root =
                    failure.missing_writer || (failure.cascade && failure.writers.is_empty());
                for writer in failure.writers {
                    let cause = if writer.frame == usize::MAX {
                        self.writer_index
                            .get(&writer.cmd)
                            .filter(|&&ix| ix < i)
                            .and_then(|&ix| origins.get(ix))
                    } else {
                        totals.origins.get(&writer)
                    };
                    if let Some(cause) = cause {
                        roots.extend(cause.roots.iter().cloned());
                        missing_root |= cause.incomplete || cause.roots.is_empty();
                    } else {
                        missing_root = true;
                    }
                }
                // A producer's other independent blockers stay in its row. Only the observed
                // cause of the refused/tainted write is a root of a consumer's refusal.
                if failure.observed_cause || (row.first.is_none() && failure.cascade && !roots.is_empty()) {
                    if failure.independent {
                        origin.roots.insert((name.clone(), writer_here));
                    }
                    origin.roots.extend(roots.iter().cloned());
                    origin.incomplete |= missing_root;
                }
                incomplete |= missing_root;
                rules.insert(name, (roots, missing_root, failure.details));
            }
            let mut unknown = row.evidence.unknown;
            unknown.extend(row.evidence.pending_images.into_keys().map(|(_, check)| intern(&self.names, check.label())));
            let no_verdict = row.verdict.is_none();
            if no_verdict {
                unknown.insert(intern(&self.names, "verdict"));
            }
            if incomplete {
                unknown.insert(intern(&self.names, "writer_root"));
            }
            for (name, (roots, _, _)) in &rules {
                let count = totals.rules.entry(name.clone()).or_default();
                count.hits += 1;
                count.first += usize::from(row.first.as_deref() == Some(name.as_ref()));
                count.sole += usize::from(rules.len() == 1 && unknown.is_empty());
                count.cascade += usize::from(!roots.is_empty());
                let root_names: BTreeSet<_> = roots.iter().map(|(root, _)| root).collect();
                for root in root_names {
                    *count.cascades.entry(root.clone()).or_default() += 1;
                }
            }
            let writers: BTreeSet<_> = rules.values().flat_map(|(roots, _, _)| roots.iter()).collect();
            for writer in writers {
                *totals.root_writers.entry(writer.clone()).or_default() += 1;
            }
            if !origin.roots.is_empty() || origin.incomplete {
                totals.origins.insert(
                    WriterRef {
                        frame: self.frame,
                        cmd: key_cmd,
                    },
                    origin.clone(),
                );
            }
            origins.push(origin);
            let mut line = String::new();
            let replay_map_tainted = row.evidence.taint.contains(super::super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN);
            let verdict = match row.verdict {
                Some(Verdict::Done) if row.tainted || replay_map_tainted => "tainted",
                Some(Verdict::Done) => "done",
                Some(Verdict::Skip(n) | Verdict::SkipDetail(n, _)) => n,
                None => "-",
            };
            let stage = if row.reader_only {
                "reader"
            } else {
                "consumer"
            };
            let kind = if row.cp {
                "cp"
            } else if matches!(
                row.opcode,
                crate::hle::libs::agc_cmd::op::DISPATCH_DIRECT
                    | crate::hle::libs::agc_cmd::op::DISPATCH_INDIRECT
            ) {
                "dispatch"
            } else {
                "draw"
            };
            let _ = write!(
                line,
                "q{} #{} submit={} packet={:#x} kind={} opcode={:#x} stage={} verdict={:?} first={:?}",
                key.queue,
                key.seq,
                row.at.submit,
                row.at.packet,
                kind,
                row.opcode,
                stage,
                verdict,
                row.first.as_deref()
            );
            if let Some(Verdict::SkipDetail(_, detail)) = row.verdict {
                let _ = write!(line, " detail={detail:#x}");
            }
            for fallback in row.evidence.image_fallbacks {
                let _ = write!(line, " image_fallback:{fallback:?}");
            }
            let mut findings = 0;
            for (name, (roots, incomplete, details)) in rules {
                let _ = write!(line, " strict:{name:?}");
                for detail in details {
                    let _ = write!(line, " field:{detail:?}");
                }
                let root_names: BTreeSet<_> = roots.iter().map(|(root, _)| root).collect();
                for root in root_names {
                    let _ = write!(line, " root:{root:?}");
                }
                for (root, writer) in roots {
                    let _ = write!(line, " writer:{}:{root:?}", writer.label());
                }
                if incomplete {
                    line.push_str(" root:?");
                }
                findings += 1;
            }
            for name in row.evidence.taint {
                *totals.taints.entry(name.clone()).or_default() += 1;
                let _ = write!(line, " taint:{name:?}");
                findings += 1;
            }
            for check in unknown {
                *totals.unknown.entry(check.clone()).or_default() += 1;
                let _ = write!(line, " unevaluated:{check:?}");
                findings += 1;
            }
            if findings == 0 {
                line.push_str(" reasons=[]");
            }
            // Diagnostic lines after the native stop: printed, never counted (not a finding, not in the totals).
            for research in row.evidence.research {
                let _ = write!(line, " research:{research:?}");
            }
            formatted.insert(key, line);
        }
        totals.commands += formatted.len();
        totals.frames += 1;
        for (_, row) in formatted {
            let _ = writeln!(all, "{row}");
        }
        for name in self.events {
            let name = intern(&self.names, &name);
            *totals.events.entry(name.clone()).or_default() += 1;
            let _ = writeln!(all, "frame_event:{name:?}");
        }
        all
    }
}

#[derive(Clone, Default)]
struct Origin {
    roots: BTreeSet<(Name, RootWriter)>,
    incomplete: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RootWriter {
    key: WriterRef,
    packet: u64,
}

impl RootWriter {
    fn label(self) -> String {
        format!("frame={}/{}@{:#x}", self.key.frame, cmd_name(self.key.cmd), self.packet)
    }
}

#[derive(Default)]
struct Counts {
    first: usize,
    hits: usize,
    sole: usize,
    cascade: usize,
    cascades: BTreeMap<Name, usize>,
}

#[derive(Default)]
pub(crate) struct Totals {
    frames: usize,
    commands: usize,
    names: Names,
    rules: BTreeMap<Name, Counts>,
    taints: BTreeMap<Name, usize>,
    unknown: BTreeMap<Name, usize>,
    events: BTreeMap<Name, usize>,
    origins: BTreeMap<WriterRef, Origin>,
    root_writers: BTreeMap<(Name, RootWriter), usize>,
}

impl Totals {
    pub(super) fn frame(&self, index: usize) -> Frame {
        Frame::with_names(index, self.names.clone())
    }

    pub(crate) fn text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "ALL REASONS (run-all)");
        let _ = writeln!(out, "frames={} commands={}", self.frames, self.commands);
        for (name, count) in &self.rules {
            let _ = writeln!(
                out,
                "strict {name:?} hits={} sole={} first={} cascade={}",
                count.hits, count.sole, count.first, count.cascade
            );
            for (root, hits) in &count.cascades {
                let _ = writeln!(out, "cascade {name:?} root={root:?} hits={hits}");
            }
        }
        let mut writers: Vec<_> = self.root_writers.iter().collect();
        writers.sort_unstable_by_key(|(writer, count)| (std::cmp::Reverse(**count), *writer));
        for ((root, writer), hits) in writers.into_iter().take(20) {
            let _ = writeln!(out, "root_writer {root:?} {} hits={hits}", writer.label());
        }
        for (table, kind) in [
            (&self.taints, "taint"),
            (&self.unknown, "unevaluated"),
            (&self.events, "frame_event"),
        ] {
            for (name, count) in table {
                let _ = writeln!(out, "{kind} {name:?} hits={count}");
            }
        }
        out
    }
}

pub(in crate::gpu::native_frame) fn first_hole(holes: &[Hole], at: At, verdict: Verdict) -> Option<String> {
    match verdict {
        Verdict::Skip(name) | Verdict::SkipDetail(name, _) => Some(
            holes
                .iter()
                .rev()
                .find(|h| h.at == Some(at))
                .map_or_else(|| name.to_owned(), |h| h.name.clone()),
        ),
        Verdict::Done => None,
    }
}

#[derive(Clone)]
pub(crate) struct WriterView {
    frame: usize,
    index: Writes,
    legacy_prefix: usize,
    prefix: Option<WriterPrefix>,
}

pub(in crate::gpu::native_frame) type StageWriterView = WriterView;

impl WriterView {
    fn capture(index: &Writes, log: &[(u64, u64, u64, bool)], owner: Option<WriterOwner>) -> Option<Self> {
        let mut writer = index.write();
        writer.import_unrun(log, owner);
        let prefix = writer.take_prefix()?;
        Some(Self { frame: writer.frame_number, index: index.clone(), legacy_prefix: writer.legacy_visible, prefix: Some(prefix) })
    }

    pub(crate) fn prefix(&self) -> Option<WriterPrefix> { self.prefix }

    pub(crate) fn visit_attribution(&self, bytes: std::ops::Range<u64>, read: ReadVersion,
        visit: impl FnMut(WriterPiece<'_>)) -> Result<(), Unrecorded> {
        // Only one query's scratch can be charged to this frame at once.
        self.index.write().visit_attribution(self.prefix.ok_or(Unrecorded::StaleFrame)?, bytes, read, visit)
    }

    pub(in crate::gpu::native_frame) fn attribution(&self, bytes: std::ops::Range<u64>) -> Vec<AttributedBytes> {
        self.index.read().attribution(self.legacy_prefix, bytes)
    }

    pub(in crate::gpu::native_frame) fn frame(&self) -> usize { self.frame }
}

/// Both forms live in the same interval buckets. A typed record's variable metadata
/// is in budgeted storage. Its interval appears here exactly once, as a compact handle.
#[derive(Clone, Debug, PartialEq, Eq)]
struct WriteSpan {
    start: u64,
    end: u64,
    source: SpanSource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpanSource {
    Legacy { ordinal: usize, cmd: u64, image: bool },
    Executed(usize),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ByteWriter {
    Unrecorded,
    Recorded { position: usize, cmd: u64, image: bool },
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct AttributedBytes {
    pub bytes: std::ops::Range<u64>,
    pub writer: ByteWriter,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WriterIndex {
    // The typed cursor advances at every ordered operation. The old Evidence snapshots
    // advance only at the original command-entry and frame-close checkpoints.
    log_len: usize,
    legacy_visible: usize,
    frame_number: usize,
    blocks: BTreeMap<u32, BTreeMap<u64, Vec<WriteSpan>>>,
    execution: Option<Box<Execution>>,
}

impl WriterIndex {
    fn import_unrun(&mut self, log: &[(u64, u64, u64, bool)], owner: Option<WriterOwner>) {
        self.import_notes::<true>(log, owner);
    }

    fn import_notes<const TYPED: bool>(&mut self, log: &[(u64, u64, u64, bool)], owner: Option<WriterOwner>) {
        if self.log_len > log.len() {
            let mut fresh = Self { frame_number: self.frame_number, ..Self::default() };
            if TYPED && self.execution.is_some() { fresh.enable_execution(); }
            *self = fresh;
        }
        for (ordinal, &(start, end, cmd, image)) in log.iter().enumerate().skip(self.log_len) {
            if TYPED && let Some(execution) = &mut self.execution {
                let owner = owner.filter(|owner| cmd == owner.at.cmd() || cmd == super::seam::Unrun::NO_CMD);
                execution.note(ordinal, cmd, image, owner);
            }
            self.update(WriteSpan { start, end, source: SpanSource::Legacy { ordinal, cmd, image } });
        }
        self.log_len = log.len();
    }

    fn update(&mut self, span: WriteSpan) {
        let last = span.end.saturating_sub(1).max(span.start);
        let bits = u64::BITS - (span.start ^ last).leading_zeros();
        let block = Self::block(span.start, bits);
        self.blocks.entry(bits).or_default().entry(block).or_default().push(span);
    }

    fn block(address: u64, bits: u32) -> u64 {
        address.checked_shr(bits).unwrap_or(0)
    }

    fn blocks(&self, start: u64, end: u64) -> impl Iterator<Item = &[WriteSpan]> {
        self.blocks.iter().flat_map(move |(&bits, blocks)| {
            let first = Self::block(start, bits);
            let last = Self::block(end - 1, bits);
            blocks.range(first..=last).map(|(_, spans)| spans.as_slice())
        })
    }

    fn before_legacy(&self, len: usize, start: u64, end: u64) -> impl Iterator<Item = (&WriteSpan, usize, u64, bool)> {
        self.blocks(start, end).flat_map(move |spans| {
            spans.iter().filter_map(|span| match span.source {
                SpanSource::Legacy { ordinal, cmd, image } => Some((span, ordinal, cmd, image)),
                SpanSource::Executed(_) => None,
            }).take_while(move |&(_, ordinal, _, _)| ordinal < len)
                .filter(move |&(span, _, _, _)| span.start < end && start < span.end)
        })
    }

    /// Split a half-open byte range into adjacent runs attributed to the latest covering
    /// span at a log position strictly before `read_position`. Log order wins across queues.
    /// Includes image and buffer spans. An unnamed latest span masks older named spans.
    /// Attribution describes this log only. A span can describe a skipped write and carries
    /// no guarantee that its output bytes exist. Callers retain the read's own version proof.
    pub(crate) fn attribution(&self, read_position: usize, bytes: std::ops::Range<u64>) -> Vec<AttributedBytes> {
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut spans: Vec<_> = self.before_legacy(read_position, bytes.start, bytes.end)
            .filter(|(span, _, _, _)| span.start < span.end).collect();
        spans.sort_unstable_by_key(|(span, _, _, _)| span.start);
        let mut spans = spans.into_iter().peekable();
        let mut active = BinaryHeap::new();
        let mut out: Vec<AttributedBytes> = Vec::new();
        let mut start = bytes.start;
        while start < bytes.end {
            while spans.peek().is_some_and(|(span, _, _, _)| span.start <= start) {
                let (span, ordinal, cmd, image) = spans.next().unwrap();
                active.push((ordinal, span.end, cmd, image));
            }
            while active.peek().is_some_and(|&(_, end, _, _)| end <= start) {
                active.pop();
            }
            let next_start = spans.peek().map_or(bytes.end, |(span, _, _, _)| span.start);
            let (end, writer) = active.peek().map_or((next_start, ByteWriter::Unrecorded), |&(position, end, cmd, image)| {
                let writer = if cmd == super::seam::Unrun::NO_CMD {
                    ByteWriter::Unrecorded
                } else {
                    ByteWriter::Recorded { position, cmd, image }
                };
                (end.min(next_start), writer)
            });
            if let Some(last) = out.last_mut().filter(|last| last.writer == writer) {
                last.bytes.end = end;
            } else {
                out.push(AttributedBytes { bytes: start..end, writer });
            }
            start = end;
        }
        out
    }

    pub(crate) fn before(
        &self,
        len: usize,
        start: u64,
        end: u64,
        include_images: bool,
    ) -> Vec<u64> {
        if start >= end {
            return Vec::new();
        }
        self.before_legacy(len, start, end)
            .filter_map(|(_, _, cmd, image)| (include_images || !image).then_some(cmd))
            .collect::<BTreeSet<_>>().into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::seam::Unrun;
    use super::*;
    use crate::gpu::native_frame::effects::SparseHost;
    use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
    use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
    use std::sync::Mutex;

    #[test]
    fn writer_index_attribution_tracks_overlap_gaps_and_gpu_rewrites_by_log_order() {
        let mut index = WriterIndex::default();
        let log = [(0, 10, 90, false), (2, 6, 3, true), (3, 7, 1, false), (4, 5, 4, true), (6, 6, 5, true)];
        let attributed = |bytes, position, cmd, image| AttributedBytes { bytes, writer: ByteWriter::Recorded { position, cmd, image } };
        let unknown = |bytes| AttributedBytes { bytes, writer: ByteWriter::Unrecorded };
        index.import_unrun(&log[..2], None);
        let at_read = [attributed(1..2, 0, 90, false), attributed(2..6, 1, 3, true), attributed(6..10, 0, 90, false), unknown(10..12)];
        assert_eq!(index.attribution(2, 1..12), at_read);
        index.import_unrun(&log, None);
        assert_eq!(index.attribution(2, 1..12), at_read);
        assert_eq!(index.attribution(5, 1..12), [
            attributed(1..2, 0, 90, false), attributed(2..3, 1, 3, true),
            attributed(3..4, 2, 1, false), attributed(4..5, 3, 4, true),
            attributed(5..7, 2, 1, false), attributed(7..10, 0, 90, false), unknown(10..12),
        ]);
        assert_eq!(index.attribution(0, 7..11), [unknown(7..11)]);
        assert!(index.attribution(5, 4..4).is_empty());
        assert_eq!(index.before(5, 1, 12, true), [1, 3, 4, 5, 90]);
    }

    fn at(queue: u32, seq: u64) -> At {
        // Packet addresses can repeat within a queue and across queues.
        At {
            queue,
            seq,
            submit: 1,
            packet: 0x1234,
        }
    }

    #[test]
    fn chain_keeps_the_original_root_across_queues_and_counts_each_reason_once() {
        let mut frame = Frame::new(3);
        let (depth, args, read) = (at(80, 9), at(0, 9), at(0, 10));
        frame
            .start(depth, op::DISPATCH_DIRECT)
            .failure("independent_producer_failure");
        frame.finish(
            depth,
            op::DISPATCH_DIRECT,
            Verdict::Skip("target_depth_storage_changed"),
            Some("target_depth_storage_changed".into()),
            false,
            false,
        );
        frame
            .start(args, op::DISPATCH_INDIRECT)
            .dependency("indirect_args_unrun_writer", [depth.cmd()]);
        frame.finish(
            args,
            op::DISPATCH_INDIRECT,
            Verdict::Skip("indirect_args_unrun_writer"),
            Some("indirect_args_unrun_writer".into()),
            false,
            false,
        );
        frame
            .start(read, op::DRAW_INDEX_AUTO)
            .dependency("read_before_write", [args.cmd(), depth.cmd(), args.cmd()]);
        frame
            .start(read, op::DRAW_INDEX_AUTO)
            .dependency("unrun_writer_read", [args.cmd()]);
        frame.finish(read, op::DRAW_INDEX_AUTO, Verdict::Done, None, true, false);
        let mut totals = Totals::default();
        let lines = frame.report(&mut totals);
        assert!(lines.contains("q0 #10 submit=1 packet=0x1234"));
        let text = totals.text();
        assert!(text.contains("strict \"target_depth_storage_changed\" hits=1 sole=0"));
        assert!(text.contains("strict \"target_depth_storage_changed\" hits=1 sole=0 first=1 cascade=0"));
        assert!(text.contains("strict \"indirect_args_unrun_writer\" hits=1 sole=1 first=1 cascade=1"));
        assert!(text.contains("root_writer \"target_depth_storage_changed\" frame=3/q80#9@0x1234 hits=2"));
        assert!(lines.contains("writer:frame=3/q80#9@0x1234:\"target_depth_storage_changed\""));
        assert!(!text.contains("root=\"independent_producer_failure\""));
        for reason in [
            "indirect_args_unrun_writer",
            "unrun_writer_read",
            "read_before_write",
        ] {
            assert!(
                text.contains(&format!(
                    "cascade {reason:?} root=\"target_depth_storage_changed\" hits=1"
                )),
                "{text}"
            );
        }
    }

    #[test]
    fn unknown_origins_and_independent_loads_remain_distinct() {
        let mut frame = Frame::new(3);
        let (a, b, c) = (at(1, 0), at(1, 1), at(1, 2));
        frame
            .start(a, 1)
            .dependency("read_before_write", [b.cmd(), Unrun::NO_CMD]);
        frame.finish(
            a,
            1,
            Verdict::Skip("read_before_write"),
            Some("read_before_write".into()),
            false,
            false,
        );
        frame.finish(
            b,
            1,
            Verdict::Skip("read_before_write"),
            Some("read_before_write".into()),
            false,
            false,
        );
        frame.finish(c, 1, Verdict::Done, None, false, false);
        let mut totals = Totals::default();
        let lines = frame.report(&mut totals);
        assert!(lines.contains("root:? unevaluated:\"writer_root\""));
        assert!(lines.contains("reasons=[]"));
        assert!(
            totals
                .text()
                .contains("strict \"read_before_write\" hits=2 sole=1")
        );
        Frame::new(4).report(&mut totals);
        assert!(totals.text().contains("frames=2 commands=3"));
        assert!(Totals::default().text().contains("frames=0 commands=0"));
    }

    #[test]
    fn color_holes_keep_producer_details_without_refusing_the_producer_command() {
        use super::super::seam::{Area, Span};
        let producer = At { queue: 1, submit: 2, packet: 0x100, seq: 3 };
        let consumer = At { queue: 2, submit: 4, packet: 0x200, seq: 3 };
        let opcode = crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO;
        let mut frame = Frame::new(4);
        frame.finish(producer, opcode, Verdict::Done, None, false, false);
        let mut hole = Hole::new("color_attachment_store_pending", 0x300);
        hole.at = Some(producer);
        hole.detail = Some(1);
        hole.area = Some(Area { surface: 0x300, x: 2, y: 3, w: 4, h: 5 });
        hole.span = Some(Span { base: 0x300, lo: 0, hi: 0, first: 1, count: 1 });
        let evidence = frame.start(consumer, opcode);
        evidence.attachment_hole(&hole);
        evidence.emitted_attachment(&hole);
        frame.finish(consumer, opcode, Verdict::Done, None, true, false);
        frame.include_actual_holes(&[hole]);
        assert!(frame.rows[0].evidence.strict.is_empty());
        let details = &frame.rows[1].evidence.strict["color_attachment_store_pending"].details;
        assert!(details.contains("producer=q1 submit=2 packet=0x100 seq=3"));
        assert!(details.contains("area=2,3,4x5"));
        assert!(details.contains("color=0x300 mips=0..=0 layers=1+1"));
    }

    #[test]
    fn carried_images_resolve_against_the_previous_frame_even_when_sequence_repeats() {
        let command = at(0, 5);
        let mut before = Frame::new(12);
        before.finish(
            command,
            op::DRAW_INDEX_AUTO,
            Verdict::Skip("lost_color_writer"),
            Some("lost_color_writer".into()),
            false,
            false,
        );
        let mut totals = Totals::default();
        before.report(&mut totals);
        let mut after = Frame::new(13);
        after.start(command, op::DRAW_INDEX_AUTO).carried(
            "carry_incomplete",
            [WriterRef {
                frame: 12,
                cmd: command.cmd(),
            }],
        );
        after.finish(
            command,
            op::DRAW_INDEX_AUTO,
            Verdict::Done,
            None,
            false,
            false,
        );
        assert!(
            after
                .report(&mut totals)
                .contains("strict:\"carry_incomplete\" root:\"lost_color_writer\"")
        );
        assert!(
            totals
                .text()
                .contains("cascade \"carry_incomplete\" root=\"lost_color_writer\" hits=1")
        );
    }

    #[test]
    fn fixrsparse2_run_all_lists_each_dense_reader_with_no_strict_refusal() {
        let reason = crate::gpu::native_frame::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN;
        let mut frame = Frame::new(3);
        let (sample, unrelated, selected) = (at(0, 1), at(0, 2), at(0, 3));
        let direct = frame.start(sample, op::DISPATCH_DIRECT);
        direct.taints(&[super::super::taint::TaintReason { kind: reason.into(), addr: 8, roots: vec![], more: 0 }]);
        assert!(!direct.has_failure());

        for command in [sample, unrelated, selected] {
            frame.finish(command, op::DISPATCH_DIRECT, Verdict::Done, None, command == sample, false);
        }
        let mut chosen_slot = Evidence::default();
        chosen_slot.replay_map_order_taint();
        frame.fenced_evidence(selected.queue, selected.seq, &chosen_slot);

        let mut totals = Totals::default();
        let report = frame.report(&mut totals);
        assert_eq!(totals.taints.get(reason), Some(&2));
        assert!(!totals.rules.contains_key(reason));
        let rows: Vec<_> = report.lines().filter(|line| line.starts_with("q0 ")).collect();
        assert_eq!(rows.len(), 3, "{report}");
        assert!(rows[0].contains("verdict=\"tainted\"") && rows[0].contains(reason));
        assert!(rows[1].contains("verdict=\"done\"") && !rows[1].contains(reason));
        assert!(rows[2].contains("verdict=\"tainted\"") && rows[2].contains(reason));
    }

    #[test]
    fn a_taint_label_and_its_strict_refusal_are_one_rule() {
        let at = at(0, 3);
        let mut frame = Frame::new(3);
        let row = frame.start(at, op::DISPATCH_DIRECT);
        row.taints(&[
            super::super::taint::TaintReason {
                kind: "store_miss".into(),
                addr: at.packet,
                roots: vec![],
                more: 0,
            },
            super::super::taint::TaintReason {
                kind: "stand_in:lax".into(),
                addr: at.packet,
                roots: vec![],
                more: 0,
            },
        ]);
        frame.finish(at, op::DISPATCH_DIRECT, Verdict::Done, None, true, false);
        let mut totals = Totals::default();
        frame.report(&mut totals);
        let text = totals.text();
        assert!(text.contains("strict \"store_miss\" hits=1 sole=1"));
        assert!(text.contains("taint \"stand_in:lax\" hits=1"));
        assert!(!text.contains("strict \"stand_in:lax\""));
    }

    #[test]
    fn an_image_result_clears_only_the_pending_proof_for_its_use() {
        let mut frame = Frame::new(3);
        let at = at(0, 1);
        let evidence = frame.start(at, op::DRAW_INDEX_AUTO);
        let first = ImageWork::Refill(0x1000, 0, 0);
        let second = ImageWork::Refill(0x1000, 1, 0);
        evidence.image_pending(first, ImageCheck::RefillSource);
        evidence.image_pending(second, ImageCheck::RefillSource);
        evidence.image_pending(first, ImageCheck::RefillStaging);
        evidence.image_completed(first, ImageCheck::RefillStaging);
        assert!(evidence.pending_images.contains_key(&(first, ImageCheck::RefillSource)));
        assert!(evidence.pending_images.contains_key(&(second, ImageCheck::RefillSource)));
        frame.finish(at, op::DRAW_INDEX_AUTO, Verdict::Done, None, false, false);
        let text = frame.report(&mut Totals::default());
        assert!(text.contains("unevaluated:\"image_refill:source_after_sync\""));
        assert!(!text.contains("image_refill:staging_allocation"));
    }

    #[test]
    fn identical_binding_inputs_do_not_prove_another_operations_pending_stage() {
        let mut evidence = Evidence::default();
        let bind = ImageWork::Texture([0; 8], false);
        evidence.image_pending(bind, ImageCheck::TextureMemoryBind);
        evidence.image_pending(bind, ImageCheck::TextureMemoryBind);
        evidence.image_pending(bind, ImageCheck::TextureInitialContents);
        evidence.image_completed(bind, ImageCheck::TextureMemoryBind);
        assert_eq!(evidence.pending_images.get(&(bind, ImageCheck::TextureMemoryBind)), Some(&2));
        assert_eq!(evidence.pending_images.get(&(bind, ImageCheck::TextureInitialContents)), Some(&1));
    }

    #[test]
    fn writer_index_fence_prefix_keeps_all_overlaps_and_ignores_later_or_unrelated_writes() {
        let mut index = WriterIndex::default();
        let mut log: Vec<_> = (0..80).map(|i| (10, 20, i, false)).collect();
        log.extend([
            (15, 20, 100, true),
            (17, 20, 101, false),
            (30, 40, 102, false),
        ]);
        index.import_unrun(&log, None);
        let expect: Vec<_> = (0..80).collect();
        assert_eq!(index.before(81, 10, 20, false), expect);
        assert_eq!(index.before(80, 10, 20, true), expect);
        assert_eq!(index.before(82, 10, 20, false).last(), Some(&101));
        assert!(index.before(log.len(), 20, 30, true).is_empty());
    }

    #[test]
    fn a_fenced_result_attaches_to_the_original_packet_and_overflow_is_a_frame_event() {
        let mut frame = Frame::new(1);
        let command = at(18, 9);
        frame.finish(
            command,
            op::DISPATCH_INDIRECT,
            Verdict::Done,
            None,
            false,
            false,
        );
        let mut hole = Hole::new("fenced_reader_refusal", 0xface);
        hole.at = Some(At {
            packet: 0xface,
            submit: 0,
            ..command
        });
        frame.fenced(&hole, None);
        frame.fenced(&Hole::new("ring_overflow", 0), None);
        let mut totals = Totals::default();
        let lines = frame.report(&mut totals);
        assert!(lines.contains("q18 #9 submit=1 packet=0x1234"));
        assert!(lines.contains("strict:\"fenced_reader_refusal\""));
        assert!(!lines.contains("0xface"));
        assert!(lines.contains("frame_event:\"ring_overflow\""));
    }

    struct EarlyDraws(Arc<Mutex<Option<Frame>>>);

    impl CommandHook for EarlyDraws {
        fn command(&mut self, _: &CommandCtx<'_>) {}

        fn replay_reader_finding(&mut self, at: Option<(At, u32, bool)>, name: &'static str, detail: u32) {
            self.0.lock().unwrap().get_or_insert_with(|| Frame::new(0)).reader_finding(at, name, detail);
        }

        fn replay_reader_draw(&mut self, at: At, opcode: u32, reason: Option<(&'static str, u32)>) {
            let mut collected = self.0.lock().unwrap();
            let frame = collected.get_or_insert_with(|| Frame::new(0));
            let verdict = reason.map_or(Verdict::Done, |(name, detail)| {
                Verdict::SkipDetail(name, detail)
            });
            frame.finish(
                at,
                opcode,
                verdict,
                reason.map(|(name, _)| name.to_owned()),
                false,
                true,
            );
        }
    }

    #[test]
    fn the_reader_constructs_no_collector_for_strict_replay_or_live_submission() {
        let host = Arc::new(SparseHost::new());
        // This private packet has zero instances and bypasses the regular draw hook.
        let packet = [
            (3 << 30) | (8 << 16) | (op::NOP << 8),
            DS_MAGIC,
            pop::DRAW_INDEX_MULTI_INSTANCED,
            3,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let base = 0x20_0000;
        host.put(base, &packet);
        fn walk<D: ReplayDiagnostics>(host: Arc<SparseHost>, base: u64, len: u32, live: bool) -> Option<Frame> {
            let collect = Arc::new(Mutex::new(None));
            let mut reader = Reader::<D>::with_diagnostics("allwhy-reader-test", crate::gpu::GFX, false, host, Default::default());
            reader.hook = Some(Box::new(EarlyDraws(collect.clone())));
            if live {
                reader.run_submission(&[(base, len)]);
            } else {
                reader.run(base, len);
            }
            assert_eq!(reader.counts.draws, 1);
            collect.lock().unwrap().take()
        }

        let len = packet.len() as u32;
        assert!(walk::<NoDiag>(host.clone(), base, len, false).is_none());
        assert!(walk::<NoDiag>(host.clone(), base, len, true).is_none());
        let observed = walk::<Collect>(host, base, len, false).expect("reader-only result");
        assert_eq!(observed.rows.len(), 1);
        assert_eq!(observed.rows[0].verdict, Some(Verdict::Done));
        assert!(observed.rows[0].reader_only);
    }

    #[test]
    fn reader_collects_independent_bad_fields_and_keeps_legacy_counts() {
        use crate::gpu::native_frame::name::PREDICATION_FIELD_UNMODELLED;
        let host = Arc::new(SparseHost::new());
        let base = 0x20_0000;
        // Four independent bad fields in one packet, then a proved clear and an unrelated unknown opcode.
        host.put(base, &[
            (3 << 30) | (2 << 16) | (op::SET_PREDICATION << 8), (5 << 16) | 1, 5, 1 << 16,
            (3 << 30) | (2 << 16) | (op::SET_PREDICATION << 8), 0, 0, 0,
            (3 << 30) | (0xff << 8), 0,
        ]);
        let observed = Arc::new(Mutex::new(None));
        let mut ordinary = Reader::new("strict-test", 1, false, host.clone(), Default::default());
        let mut reader = Reader::<Collect>::with_diagnostics("run-all-test", 1, false, host, Default::default());
        reader.hook = Some(Box::new(EarlyDraws(observed.clone())));
        ordinary.run(base, 10);
        reader.run(base, 10);
        let names = |skips: &crate::gpu::native_frame::Skips| {
            let mut names = BTreeMap::new();
            skips.add_into(&mut names);
            names
        };
        assert_eq!(names(&ordinary.skips), names(&reader.skips));
        let frame = observed.lock().unwrap().take().unwrap();
        assert_eq!(frame.rows.len(), 2);
        let first = &frame.rows[0];
        assert_eq!((first.at.seq, first.at.packet, first.cp), (1, base, true));
        assert_eq!(first.evidence.strict[PREDICATION_FIELD_UNMODELLED].details,
            ["0x1", "0x2", "0x4", "0x5"].map(str::to_owned).into_iter().collect());
        assert_eq!(frame.rows[1].at.seq, 3);
        assert!(frame.rows[1].evidence.contains(crate::gpu::native_frame::name::UNKNOWN_OP_PREFIX));
    }
}

/// One native decision sequence observed in run-all (a target bind, the slot refills): its first refusal, in the native order, is the
/// native stop and the only failing rule; every refusal the observer finds after it is the research pass's, a research line
/// (`Evidence::research`), never a failing rule, a root or a sealed outcome. Cost: run-all only; a nested observer after the stop
/// writes into one scratch evidence (`Evidence::related`) that is folded back as research lines.
#[derive(Clone, Default, Debug)]
pub(crate) struct NativeStop {
    at: Option<Name>,
}

impl NativeStop {
    pub(crate) fn at(&self) -> Option<&str> {
        self.at.as_deref()
    }

    /// A sequence whose native stop was already credited by the caller (`why`, a failing rule of `evidence`): everything it sees is research.
    pub(crate) fn after(evidence: &Evidence, why: &str) -> Self {
        Self { at: Some(evidence.named(why)) }
    }

    /// `why` refused at `place`: the native stop when none was made yet, else a research line. The stop's own refusal seen again with no
    /// place (a summary of the same decision) adds nothing.
    pub(crate) fn refuse(&mut self, evidence: &mut Evidence, why: &'static str, place: Option<String>) {
        if place.is_none() && self.at.as_deref() == Some(why) {
            return;
        }
        match &self.at {
            None => {
                self.at = Some(evidence.named(why));
                evidence.failure(why);
                if let Some(place) = place {
                    evidence.detail(why, place);
                }
            }
            Some(stop) => evidence.research(match place {
                Some(place) => format!("{why}: {place}: after native stop at {stop}"),
                None => format!("{why}: after native stop at {stop}"),
            }),
        }
    }

    /// A nested observer that stops at its own first refusal. When it writes several failing rules the stop is the first one it wrote
    /// (`Evidence::first_failure`, writing order), never the alphabetical first; the others are the command's own failing rules as
    /// before the stop. Before the stop its evidence is the command's and that refusal becomes the stop; after the stop it is research. Returns whether it refused.
    pub(crate) fn nested(&mut self, evidence: &mut Evidence, observe: impl FnOnce(&mut Evidence)) -> bool {
        let mut scratch = evidence.related();
        observe(&mut scratch);
        let refused = scratch.first_failure().cloned();
        match &self.at {
            None => {
                self.at = refused.clone();
                evidence.absorb(scratch);
            }
            Some(stop) => {
                let stop = stop.clone();
                evidence.absorb_research(scratch, &stop);
            }
        }
        refused.is_some()
    }
}

/// fixm4tgt: one native decision sequence credits its first refusal only. A later refusal and a nested observer's failing rule after
/// the stop are research lines (with the nested details); a nested observer's unevaluated check keeps its own channel. Before any stop,
/// a nested observer's refusal is the stop and stays the command's one failing rule.
#[cfg(test)]
#[test]
fn fixm4tgt_native_stop_credits_only_the_first_refusal() {
    let mut evidence = Evidence::default();
    let mut stop = NativeStop::default();
    stop.refuse(&mut evidence, "first_rule", Some("here".to_owned()));
    stop.refuse(&mut evidence, "second_rule", None);
    assert!(stop.nested(&mut evidence, |e| {
        e.failure("nested_rule");
        e.detail("nested_rule", "d");
        e.unevaluated("nested:check");
    }));
    assert_eq!(evidence.reason_lines(), [
        "failure first_rule {\"here\"}".to_owned(),
        "unevaluated nested:check".to_owned(),
        "research nested_rule d: after native stop at first_rule".to_owned(),
        "research second_rule: after native stop at first_rule".to_owned(),
    ]);
    assert!(!evidence.contains("second_rule") && !evidence.contains("nested_rule"));
    let mut evidence = Evidence::default();
    let mut stop = NativeStop::default();
    assert!(!stop.nested(&mut evidence, |_| {}));
    assert_eq!(stop.at(), None);
    assert!(stop.nested(&mut evidence, |e| e.failure("nested_rule")));
    stop.refuse(&mut evidence, "later_rule", None);
    assert_eq!(stop.at(), Some("nested_rule"));
    assert!(evidence.contains("nested_rule") && !evidence.contains("later_rule"));
    assert_eq!(evidence.reason_lines().len(), 2, "{:#?}", evidence.reason_lines());
}

/// fixm4tgtb: a nested observer that writes two failing rules whose names sort the other way round takes the first one it wrote as the
/// stop (writing order), also through an intermediate scratch absorbed into it, and a repeat of a rule does not move it.
#[cfg(test)]
#[test]
fn fixm4tgtb_nested_stop_is_the_first_rule_written() {
    let mut evidence = Evidence::default();
    let mut stop = NativeStop::default();
    assert!(stop.nested(&mut evidence, |e| {
        e.failure("zz_written_first");
        e.failure("aa_written_second");
        e.failure("zz_written_first");
        e.detail("aa_written_second", "d");
    }));
    assert_eq!(stop.at(), Some("zz_written_first"));
    assert!(evidence.contains("zz_written_first") && evidence.contains("aa_written_second"));
    // A nested observer's own scratch absorbed into its evidence keeps the order it was written in.
    let mut evidence = Evidence::default();
    let mut stop = NativeStop::default();
    assert!(stop.nested(&mut evidence, |e| {
        let mut inner = e.related();
        inner.failure("zz_inner_first");
        inner.failure("aa_inner_second");
        e.absorb(inner);
    }));
    assert_eq!(stop.at(), Some("zz_inner_first"));
    // After a stop the later observer's rules are research lines, whatever their order.
    stop.nested(&mut evidence, |e| {
        e.failure("zz_late");
        e.failure("aa_late");
    });
    assert_eq!(stop.at(), Some("zz_inner_first"));
    assert!(!evidence.contains("zz_late") && !evidence.contains("aa_late"));
    assert!(evidence.reason_lines().contains(&"research zz_late: after native stop at zz_inner_first".to_owned()));
    assert!(evidence.reason_lines().contains(&"research aa_late: after native stop at zz_inner_first".to_owned()));
}
