//! W-only observations. Handle answers, member evidence and part state stay on the CP thread.
use std::cell::{RefCell, UnsafeCell};
use std::mem::MaybeUninit;
use super::readers::pool::DemandZero;
use super::packet::{CHUNKS, FreeChunks};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use parking_lot::{Mutex, MutexGuard};

use crate::gpu::exec::rres::{self, PlacementKind};
use crate::gpu::{exec::Exec, tune};

pub(super) const INDEX_CAP: usize = 512;
pub(super) const INDEX_SPILL: usize = 32;
pub(super) const UNIT_CAP: usize = 256;
const PROBES: usize = 8;
pub(super) const W2_PROBES: usize = 16;
const KINDS: usize = 5;
const GROUPS: [&str; 5] = ["placement", "target", "view", "snapshot", "other"];
const NAMES: [&str; KINDS] = ["depth", "index", "vsharp", "tsharp", "ssharp"];
pub(in crate::gpu) const DEPTH: usize = 0;
pub(in crate::gpu) const INDEX: usize = 1;
pub(in crate::gpu) const VSHARP: usize = 2;
pub(in crate::gpu) const TSHARP: usize = 3;
pub(in crate::gpu) const SSHARP: usize = 4;

macro_rules! reasons {
    ($($name:ident = $text:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub(in crate::gpu) enum Reason { $($name),+ }
        pub(super) const REASONS: &[Reason] = &[$(Reason::$name),+];
        impl Reason {
            pub(super) fn name(self) -> &'static str { match self { $(Self::$name => $text),+ } }
        }
    }
}
reasons! {
    Main = "main_cp_walk", Fe2 = "resolver_fe2_off",
    LatePlace = "resolver_config:late_place", Fuse = "resolver_config:fuse_war",
    RecUp = "resolver_config:rec_up", Spike = "resolver_config:spike_snap", Const = "resolver_config:const_snap",
    R2 = "resolver_config:r2_check", ImgOnce = "resolver_config:img_once", Rec2 = "resolver_config:rec2",
    MirrorMode = "resolver_config:mirror_mode", Cross = "resolver_config:run_cross",
    Batch = "resolver_batch", BeginBusy = "resolver_batch:begin_busy",
    Images = "resolver_busy:images", Views = "resolver_busy:shared_views", WriteLog = "resolver_busy:write_log",
    Repaged = "resolver_busy:repaged", Mapping = "resolver_busy:mapping", Backing = "resolver_busy:backing",
    Attachment = "resolver_attachment_missing:memo_cold", Grow = "resolver_depth_grow:needed",
    GrowCold = "resolver_depth_grow:memo_cold", TargetDiffers = "target_differs",
    Written = "resolver_buffer_place:written", Unsized = "resolver_buffer_place:unsized",
    Size = "resolver_buffer_place:size", Span = "resolver_buffer_place:span", Read = "resolver_buffer_place:read",
    Backed = "resolver_buffer_place:backed", Cpw = "resolver_buffer_place:cpw",
    Map = "resolver_buffer_place:map", ExecState = "resolver_buffer_place:exec",
    Memo = "resolver_buffer_place:memo_miss", SlotRep = "resolver_buffer_place:slot_rep",
    BufferCpw = "resolver_buffer_cpw", MapMoved = "resolver_map_moved", LateRoom = "resolver_late_room",
    NoPlan = "resolver_buffer_snapshot_needed:no_plan_bit", SnapWritten = "resolver_buffer_snapshot_needed:written",
    Pointer = "resolver_buffer_snapshot_needed:pointer", Copy = "resolver_buffer_snapshot_needed:copy_kernel",
    Listed = "resolver_buffer_snapshot_needed:listed", Switch = "resolver_buffer_snapshot_needed:switch",
    NoPlacement = "resolver_buffer_snapshot_needed:no_placement", IndexCpw = "index_cp_write",
    IndexBounds = "index_bounds", IndexUnsettled = "index_unsettled", UnionSize = "index_union_size",
    IndexPart = "index_part_moved", ImageMiss = "resolver_image_miss", ImageShape = "resolver_image_shape",
    TargetSampled = "target_sampled", SamplerMiss = "resolver_sampler_miss", Full = "resolver_scratch_full",
    IndexShortExtent = "index_extent_short",
}
const _: () = assert!(REASONS.len() <= 64);

impl Reason {
    pub(in crate::gpu) fn place(reason: rres::Refusal) -> Self {
        use rres::Refusal::*;
        match reason {
            Batch => Self::Batch, Fe2Off => Self::Fe2, BufferCpw => Self::BufferCpw,
            IndexCpw => Self::IndexCpw, LateRoom => Self::LateRoom, MapMoved => Self::MapMoved,
            Config(s) => match s {
                "late_place" => Self::LatePlace, "fuse_war" => Self::Fuse, "rec_up" => Self::RecUp,
                "spike_snap" => Self::Spike, "const_snap" => Self::Const, "r2_check" => Self::R2,
                "img_once" => Self::ImgOnce, "rec2" => Self::Rec2, "mirror_mode" => Self::MirrorMode,
                "run_cross" => Self::Cross, _ => Self::ExecState,
            },
            Busy(s) => match s {
                "images" => Self::Images, "shared_views" => Self::Views, "write_log" => Self::WriteLog,
                "repaged" => Self::Repaged, "mapping" => Self::Mapping, _ => Self::Backing,
            },
            BufferPlace(s) => match s {
                "written" => Self::Written, "unsized" => Self::Unsized, "size" => Self::Size,
                "span" => Self::Span, "read" => Self::Read, "backed" => Self::Backed, "cpw" => Self::Cpw,
                "map" => Self::Map, "exec" => Self::ExecState, "slot_rep" => Self::SlotRep, _ => Self::Memo,
            },
        }
    }

    pub(in crate::gpu) fn snapshot(name: &str) -> Self {
        match name {
            "written" => Self::SnapWritten, "pointer" => Self::Pointer, "copy_kernel" => Self::Copy,
            "listed" => Self::Listed, "switch" => Self::Switch, "no_placement" => Self::NoPlacement,
            _ => Self::NoPlan,
        }
    }

    fn group(self) -> usize {
        match self {
            Self::Written | Self::Unsized | Self::Size | Self::Span | Self::Read | Self::Backed |
            Self::Cpw | Self::Map | Self::ExecState | Self::Memo | Self::SlotRep | Self::BufferCpw |
            Self::LateRoom | Self::UnionSize | Self::IndexCpw | Self::IndexShortExtent => 0,
            Self::Attachment | Self::Grow | Self::GrowCold | Self::TargetDiffers => 1,
            Self::Views | Self::ImageMiss | Self::ImageShape | Self::TargetSampled | Self::Images | Self::SamplerMiss => 2,
            Self::NoPlan | Self::SnapWritten | Self::Pointer | Self::Copy | Self::Listed | Self::Switch | Self::NoPlacement => 3,
            _ => 4,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub(in crate::gpu) enum Gap { Unbound, RepeatOutside, RepeatWords, Address, OldStopped, OldSkipped, Missing, BatchMoved }
const GAPS: [&str; 8] = ["depth_unbound", "w_repeat_outside_walk", "w_repeat_words", "address_binding", "old_stopped", "old_skipped", "old_binding_missing", "rres_batch_moved"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct Handle(pub [u64; 3]);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu) struct Key {
    pub kind: usize,
    pub program: u64,
    pub slot: usize,
    pub variant: u32,
    pub words: [u32; 8],
}
type Answer = Result<Handle, Reason>;

#[derive(Clone, Copy)]
struct Unit {
    key: Key,
    answer: Answer,
    compared: bool,
    image_gen: u64,
}

#[derive(Clone, Copy, Default)]
struct Evidence { resolved: bool, equal: bool, different: bool, refused: bool, gap: Option<Gap> }
impl Evidence {
    fn compare(&mut self, matches: bool) {
        self.resolved = true;
        self.equal |= matches;
        self.different |= !matches;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexRange { pub base: u64, pub bytes: u64 }
impl IndexRange {
    fn end(self) -> u64 { self.base + self.bytes }
    fn pages(self) -> u64 { ((self.end() - 1) >> 12) - (self.base >> 12) + 1 }
}
pub(super) fn index_range(index: Option<(u64, u32, u32)>, record: Option<[u32; 5]>) -> Result<Option<IndexRange>, Reason> {
    let [count, instances, first, _, _] = record.ok_or(Reason::IndexUnsettled)?;
    if count == 0 || instances == 0 { return Ok(None); }
    let (base, capacity, width) = index.ok_or(Reason::IndexUnsettled)?;
    if !matches!(width, 16 | 32) || first.checked_add(count).is_none_or(|last| last > capacity) {
        return Err(Reason::IndexBounds);
    }
    let width = u64::from(width / 8);
    let base = base.checked_add(u64::from(first) * width).ok_or(Reason::IndexBounds)?;
    let bytes = u64::from(count) * width;
    base.checked_add(bytes).ok_or(Reason::IndexBounds)?;
    Ok(Some(IndexRange { base, bytes }))
}

#[derive(Clone, Copy)]
struct IndexProbe { range: IndexRange, answer: Option<Answer>, reached: bool, compared: bool, different: bool }
impl IndexProbe {
    fn record_answer(&mut self, answer: Answer) -> Option<Reason> {
        // The placement memo can hit by key while holding a clipped extent.
        let answer = answer.and_then(|handle| {
            if handle.0[2] < self.range.bytes { Err(Reason::IndexShortExtent) } else { Ok(handle) }
        });
        self.answer = Some(answer);
        answer.err()
    }
}
#[derive(Clone, Copy)]
struct IndexMember { run: usize, range_slot: Result<Option<usize>, Reason> }
struct SpillBlock {
    members: UnsafeCell<[MaybeUninit<IndexMember>; INDEX_SPILL]>,
    unions: UnsafeCell<[MaybeUninit<(usize, IndexProbe)>; INDEX_SPILL]>,
    ranges: UnsafeCell<[MaybeUninit<IndexProbe>; INDEX_SPILL]>,
}

// Each block is owned by one scratch lease until its bit is returned.
unsafe impl Sync for SpillBlock {}

struct SpillBank {
    payload: DemandZero<SpillBlock>,
    free: FreeChunks,
}

static SPILL: OnceLock<SpillBank> = OnceLock::new();

pub(super) fn prepare_spill() -> Result<(), &'static str> {
    if SPILL.get().is_none() {
        let payload = unsafe { DemandZero::try_new(CHUNKS) }.ok_or("npass W scratch bank allocation failed")?;
        let _ = SPILL.set(SpillBank { payload, free: FreeChunks::new(CHUNKS) });
    }
    Ok(())
}

struct Sequence<T> {
    inline: Vec<T>,
    len: usize,
    cells: fn(&SpillBlock) -> &UnsafeCell<[MaybeUninit<T>; INDEX_SPILL]>,
}

impl<T: Copy> Sequence<T> {
    fn new(cells: fn(&SpillBlock) -> &UnsafeCell<[MaybeUninit<T>; INDEX_SPILL]>) -> Self {
        Self { inline: Vec::with_capacity(INDEX_CAP), len: 0, cells }
    }

    fn len(&self) -> usize { self.len }
    fn is_empty(&self) -> bool { self.len == 0 }
    fn cell(&self, index: usize, ids: &[u16]) -> *mut MaybeUninit<T> {
        let index = index - INDEX_CAP;
        let block = &SPILL.get().unwrap().payload[ids[index / INDEX_SPILL] as usize - 1];
        unsafe { (self.cells)(block).get().cast::<MaybeUninit<T>>().add(index % INDEX_SPILL) }
    }
    fn get(&self, index: usize, ids: &[u16]) -> Option<&T> {
        if index >= self.len { return None; }
        if index < INDEX_CAP { self.inline.get(index) }
        else { Some(unsafe { (&*self.cell(index, ids)).assume_init_ref() }) }
    }
    fn get_mut(&mut self, index: usize, ids: &[u16]) -> Option<&mut T> {
        if index >= self.len { return None; }
        if index < INDEX_CAP { self.inline.get_mut(index) }
        else { Some(unsafe { (&mut *self.cell(index, ids)).assume_init_mut() }) }
    }
    fn push(&mut self, value: T, ids: &[u16]) {
        if self.len < INDEX_CAP { self.inline.push(value); }
        else { unsafe { (*self.cell(self.len, ids)).write(value); } }
        self.len += 1;
    }
    fn iter<'a>(&'a self, ids: &'a [u16]) -> impl Iterator<Item = &'a T> + Clone {
        (0..self.len).map(move |index| self.get(index, ids).unwrap())
    }
    fn clear(&mut self) { self.inline.clear(); self.len = 0; }
}

struct Scratch {
    units: Box<[Option<Unit>]>,
    probe_limit: usize,
    index_members: Sequence<IndexMember>,
    unions: Sequence<(usize, IndexProbe)>,
    ranges: Sequence<IndexProbe>,
    ids: Vec<u16>,
    home: usize,
}

// One graphics CP and up to sixteen parallel workers. Only W arms this pool.
static SCRATCH_POOL: OnceLock<[Mutex<Scratch>; 17]> = OnceLock::new();
impl Scratch {
    fn new() -> Self {
        Self {
            units: vec![None; UNIT_CAP].into_boxed_slice(),
            probe_limit: PROBES,
            index_members: Sequence::new(|b| &b.members),
            unions: Sequence::new(|b| &b.unions),
            ranges: Sequence::new(|b| &b.ranges),
            ids: Vec::with_capacity(CHUNKS),
            home: 0,
        }
    }
    fn fill(&mut self, index: impl Iterator<Item = (usize, Result<Option<IndexRange>, Reason>)>) -> bool {
        self.clear();
        for (run, range) in index {
            if !self.push_index(run, range) { return true; }
        }
        false
    }
    fn push_index(&mut self, run: usize, range: Result<Option<IndexRange>, Reason>) -> bool {
        if self.index_members.len() == INDEX_CAP + self.ids.len() * INDEX_SPILL {
            let Some(id) = SPILL.get().and_then(|bank| bank.free.take(self.home)) else { return false; };
            self.ids.push(id);
        }
        let range_slot = range.map(|range| range.map(|range| {
            let last = self.unions.len().saturating_sub(1);
            if let Some((_, union)) = self.unions.get_mut(last, &self.ids).filter(|(id, _)| *id == run) {
                if range.base < union.range.base || range.end() > union.range.end() {
                    let end = union.range.end().max(range.end());
                    union.range.base = union.range.base.min(range.base);
                    union.range.bytes = end - union.range.base;
                    // Reprobe the larger range. Comparisons accumulate for the run.
                    union.answer = None;
                }
            } else {
                self.unions.push((run, IndexProbe { range, answer: None, reached: false, compared: false, different: false }), &self.ids);
            }
            let existing = self.ranges.iter(&self.ids).position(|p| p.range == range);
            existing.unwrap_or_else(|| {
                self.ranges.push(IndexProbe { range, answer: None, reached: false, compared: false, different: false }, &self.ids);
                self.ranges.len() - 1
            })
        }));
        self.index_members.push(IndexMember { run, range_slot }, &self.ids);
        true
    }
    fn clear(&mut self) {
        self.units.fill(None);
        self.index_members.clear();
        self.unions.clear();
        self.ranges.clear();
        if let Some(bank) = SPILL.get() {
            for id in self.ids.drain(..) { bank.free.put(id); }
        }
    }
    fn reach_index(&mut self, member: usize) {
        if let Some(IndexMember { range_slot: Ok(Some(slot)), .. }) = self.index_members.get(member, &self.ids) {
            self.ranges.get_mut(*slot, &self.ids).unwrap().reached = true;
        }
    }
}

type Walk = (u64, u64, u64); // epoch, producer, serial
struct Part {
    walk: Walk,
    address: u64,
    first: usize,
    last: usize,
    last_at: u64,
    next_at: Option<u64>,
    worker: bool,
    bound: u64,
    shortened: bool,
    members: u64,
    reason: Option<Reason>,
    reasons: u64,
    batch: Option<u64>,
    last_batch: Option<u64>,
    placement: Option<rres::PlacementWalk>,
    config: rres::PlaceConfig,
    depth: Option<Answer>,
    began: bool,
    used_begin: bool,
    moved: bool,
    closes: details::Closes,
    sync_follow: Option<details::SyncFollow>,
    unit_count: usize,
    old_ticks: u64,
    try_ticks: u64,
    begin_ticks: u64,
    lookups: u64,
    hits: u64,
    evidence: [Evidence; KINDS],
    member_units: [u64; 4],
    drawn: bool,
    stopped: bool,
    repeat: bool,
    member_index: Option<usize>,
    member_union: Option<(usize, bool)>,
    vsharps: u64,
    large_vsharps: u64,
    scratch_full: bool,
    stage: StageConfig,
    config_valid: bool,
    old_snapshot: [u64; 2],
    repeat_source: Option<Walk>,
    union_refused: bool,
    member_refused: bool,
    appended_index: bool,
    depth_unit: bool,
    depth_gen: u64,
    handed: bool,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct StageConfig {
    pub frame: u64,
    pub sampler_extra: u32,
    pub scrubbing: bool,
    pub copy_snap: bool,
    pub data_snapshots: bool,
}

impl Part {
    fn refuse(&mut self, reason: Reason) {
        self.reason.get_or_insert(reason);
        self.reasons |= 1 << reason as u8;
    }
}

#[derive(Default)]
struct Local {
    epoch: u64,
    end: u64,
    scratch: Option<MutexGuard<'static, Scratch>>,
    part: Option<Part>,
    at: u64,
    repeat_source: Option<Walk>,
    stage_start: u64,
    packet: (u64, u32, bool),
}
thread_local! {
    static LOCAL: RefCell<Local> = const { RefCell::new(Local {
        epoch: 0, end: 0, scratch: None, part: None, at: 0,
        repeat_source: None, stage_start: 0, packet: (0, 0, false),
    }) };
}

pub(in crate::gpu) struct Chunk { previous: (u64, u64), w2: Option<super::rres_w2::Chunk> }
pub(in crate::gpu) fn chunk(epoch: u64, end: u64) -> Option<Chunk> {
    (epoch != 0).then(|| LOCAL.with_borrow_mut(|local| {
        local.flush();
        let previous = (local.epoch, local.end);
        local.epoch = epoch;
        local.end = end;
        // An unadmitted child must not write into the parent recording while
        // the parent's epoch is draining.
        let w2 = super::rres_w2::chunk(epoch, end).or_else(super::rres_w2::suspend_chunk);
        Chunk { previous, w2 }
    }))
}
impl Chunk {
    pub(in crate::gpu) fn bound(&self, end: u64) {
        if let Some(w2) = &self.w2 { w2.bound(end); }
        LOCAL.with_borrow_mut(|local| {
            if end >= local.end {
                if end != local.end { local.flush(); }
            } else if let Some(part) = &mut local.part {
                if part.bound > end {
                    part.shortened = true;
                    part.refuse(Reason::IndexPart);
                    part.union_refused = true;
                }
            }
            local.end = end;
        });
    }
}
impl Drop for Chunk {
    fn drop(&mut self) {
        LOCAL.with_borrow_mut(|local| {
            local.flush();
            (local.epoch, local.end) = self.previous;
            if local.epoch == 0 && let Some(mut scratch) = local.scratch.take() { scratch.clear(); }
        });
    }
}

pub(super) fn handoff(from: u64, to: u64) {
    LOCAL.with_borrow_mut(|local| {
        if local.part.as_ref().is_some_and(|p| {
            p.last_at < from && p.next_at.is_some_and(|next| (from..to).contains(&next))
        }) {
            local.flush();
        }
    });
}

pub(super) fn part_first(walk: Walk, i: usize) -> Option<u64> {
    LOCAL.with_borrow(|l| {
        (l.epoch == walk.0 && l.part.as_ref().is_none_or(|p| p.walk != walk || p.last.checked_add(1) != Some(i)))
            .then_some(l.end)
    })
}

#[cfg(test)]
pub(super) fn fixture_single_index_union() -> Option<IndexRange> {
    LOCAL.with_borrow(|local| {
        let scratch = local.scratch.as_ref()?;
        (scratch.unions.len() == 1).then(|| scratch.unions.get(0, &scratch.ids).unwrap().1.range)
    })
}

#[cfg(test)]
pub(super) fn fixture_resolve_index() {
    LOCAL.with_borrow_mut(|local| {
        let scratch = &mut **local.scratch.as_mut().unwrap();
        for i in 0..scratch.ranges.len() {
            let probe = scratch.ranges.get_mut(i, &scratch.ids).unwrap();
            if probe.answer.is_none() {
                probe.record_answer(Ok(Handle([1, probe.range.base - 0x1000, probe.range.bytes])));
            }
        }
    });
}

/// The handover without an executor: the batch the resolver would have answered in.
#[cfg(test)]
pub(super) fn fixture_handover(batch: Option<u64>) {
    LOCAL.with_borrow_mut(|l| {
        let p = l.part.as_mut().unwrap();
        p.handed = true;
        p.batch = batch;
        p.last_batch = batch;
    });
}

#[cfg(test)]
pub(super) fn fixture_part_batch() -> Option<u64> {
    LOCAL.with_borrow(|l| l.part.as_ref().and_then(|p| p.batch))
}

pub(super) fn start_part(walk: Walk, address: u64, first: usize, worker: bool, parts_for_walk: u64, index: impl Iterator<Item = (usize, Result<Option<IndexRange>, Reason>)>) {
    LOCAL.with_borrow_mut(|l| {
        l.flush();
        let started = tick();
        if l.scratch.is_none() {
            l.scratch = SCRATCH_POOL.get().and_then(|pool| pool.iter().find_map(Mutex::try_lock));
        }
        let full = l.scratch.as_mut().is_none_or(|scratch| {
            scratch.probe_limit = if super::rres_w2::armed() { W2_PROBES } else { PROBES };
            scratch.fill(index)
        });
        maximum(PARTS_MAX, parts_for_walk);
        add(PARTS, 1);
        if parts_for_walk == 1 { add(WALKS, 1); }
        if !worker { add(PARTS_MAIN, 1); }
        maximum(INDEX_HIGH, l.scratch.as_ref().map_or(0, |s| s.index_members.len()) as u64);
        if full { add(INDEX_FULL, 1); }
        let mut part = Part {
            walk, address, first, last: first, last_at: address, next_at: None, worker, bound: l.end, shortened: false, members: 0,
            reason: None, reasons: 0, batch: None, last_batch: None, placement: None, config: rres::PlaceConfig::read(),
            depth: None, began: false, used_begin: false, moved: false, closes: details::Closes::default(), sync_follow: None, unit_count: 0,
            old_ticks: 0, try_ticks: 0, begin_ticks: 0, lookups: 0, hits: 0,
            evidence: [Evidence::default(); KINDS], member_units: [0; 4], drawn: false, stopped: false,
            repeat: false, member_index: None, member_union: None, vsharps: 0, large_vsharps: 0, scratch_full: full,
            stage: StageConfig {
                frame: crate::gpu::frame_now(), sampler_extra: crate::gpu::images::sampler_extra_try(),
                scrubbing: crate::gpu::images::scrubbing(), copy_snap: tune::copy_snap(), data_snapshots: tune::data_snapshots(),
            },
            config_valid: false, old_snapshot: [0; 2], repeat_source: None,
            union_refused: false, member_refused: false, appended_index: false, depth_unit: false, depth_gen: 0,
            handed: false,
        };
        if !worker { part.refuse(Reason::Main); }
        if full { part.refuse(Reason::Full); }
        part.try_ticks = tick().wrapping_sub(started);
        l.part = Some(part);
    });
}

pub(super) fn member(walk: Walk, i: usize, at: u64, next_at: Option<u64>,
    index: impl FnOnce() -> (usize, Result<Option<IndexRange>, Reason>),
) {
    LOCAL.with_borrow_mut(|l| {
        let l = &mut *l;
        if let Some(p) = l.part.as_mut().filter(|p| p.walk == walk) {
            p.last = i;
            p.last_at = at;
            p.next_at = next_at;
            p.members += 1;
            p.repeat_source = l.repeat_source;
            if let Some(s) = &mut l.scratch {
                let local = i - p.first;
                if local == s.index_members.len() {
                    let start = tick();
                    let (run, range) = index();
                    p.appended_index = s.push_index(run, range);
                    if p.appended_index {
                        maximum(INDEX_HIGH, s.index_members.len() as u64);
                    } else {
                        p.scratch_full = true;
                        p.refuse(Reason::Full);
                        add(INDEX_FULL, 1);
                    }
                    p.try_ticks += tick().wrapping_sub(start);
                }
                s.reach_index(local);
            }
            l.at = if l.scratch.is_some() { at } else { 0 };
        }
    });
}

/// Per-member bookkeeping at the start of a draw. The first member's work is
/// the handover: it waits until the draw has made its own read syncs.
pub(super) fn prepare(exec: Option<&mut Exec>) {
    LOCAL.with_borrow_mut(|l| {
        if l.at == 0 { return; }
        let (Some(p), Some(s)) = (&mut l.part, &mut l.scratch) else { return; };
        let s = &mut **s;
        if p.members > 1 && !std::mem::take(&mut p.appended_index) { return; }
        let Some(exec) = exec else { p.refuse(Reason::Batch); return; };
        if p.members == 1 { return; }
        let start = tick();
        probe_member(p, s, exec, false);
        p.try_ticks += tick().wrapping_sub(start);
    });
}

/// The first member's batch, config, placement walk and index probes, taken
/// after the draw's own read syncs (the old core may flush there). Taken once.
pub(in crate::gpu) fn handover(exec: &mut Exec) {
    LOCAL.with_borrow_mut(|l| {
        if l.at == 0 { return; }
        let (Some(p), Some(s)) = (&mut l.part, &mut l.scratch) else { return; };
        let s = &mut **s;
        if p.members != 1 || p.handed { return; }
        p.handed = true;
        p.config_valid = exec.w_config(p.config).is_ok();
        let start = tick();
        if !s.ranges.is_empty() && p.worker && p.config_valid && !exec.w_batch_open() {
            match exec.w_begin() {
                Ok(began) => p.began = began,
                Err(reason) => p.refuse(reason),
            }
        }
        if p.began { p.begin_ticks = tick().wrapping_sub(start); }
        let start = tick();
        p.batch = exec.w_batch_open().then(|| exec.w_batch());
        p.last_batch = p.batch;
        match exec.begin_place_try(p.config).map_err(Reason::place) {
            Ok(walk) => p.placement = Some(walk),
            Err(reason) => p.refuse(reason),
        }
        probe_member(p, s, exec, true);
        p.try_ticks += tick().wrapping_sub(start);
    });
}

fn probe_member(p: &mut Part, s: &mut Scratch, exec: &Exec, first: bool) {
    {
        let probe = |p: &mut Part, range: IndexRange, union: bool| -> Answer {
            if union && range.pages() > 16 { return Err(Reason::UnionSize); }
            let Some(walk) = &p.placement else { return Err(p.reason.unwrap_or(Reason::Batch)); };
            p.lookups += 1;
            use ash::vk::Handle as _;
            exec.place_try(walk, PlacementKind::Index, range.base, range.bytes)
                .map(|a| Handle([a.binding.0.as_raw(), a.binding.1, a.binding.2])).map_err(Reason::place)
        };
        let check_union = |p: &mut Part, union: &mut IndexProbe| {
            if union.answer.is_some() { return; }
            maximum(UNION_PAGES, union.range.pages());
            if let Some(reason) = union.record_answer(probe(p, union.range, true)) {
                p.union_refused = true;
                p.refuse(reason);
            }
        };
        let check_range = |p: &mut Part, range: &mut IndexProbe| {
            if range.answer.is_some() { return; }
            if let Some(reason) = range.record_answer(probe(p, range.range, false)) {
                p.member_refused = true;
                p.refuse(reason);
            }
        };
        let check_member = |p: &mut Part, slot: Result<Option<usize>, Reason>| {
            if let Err(reason) = slot {
                p.refuse(reason);
                p.member_refused = true;
                p.union_refused = true;
            }
        };
        if first {
            for i in 0..s.unions.len() {
                let (_, union) = s.unions.get_mut(i, &s.ids).unwrap();
                check_union(p, union);
            }
            for i in 0..s.ranges.len() {
                check_range(p, s.ranges.get_mut(i, &s.ids).unwrap());
            }
            for member in s.index_members.iter(&s.ids) {
                check_member(p, member.range_slot);
            }
        } else if let Some(member) = s.index_members.get(p.last - p.first, &s.ids).copied() {
            if let Ok(Some(slot)) = member.range_slot {
                let last = s.unions.len() - 1;
                check_union(p, &mut s.unions.get_mut(last, &s.ids).unwrap().1);
                check_range(p, s.ranges.get_mut(slot, &s.ids).unwrap());
            }
            check_member(p, member.range_slot);
        }
    }
}

pub(in crate::gpu) fn active() -> bool { LOCAL.with_borrow(|l| l.at != 0) }

pub(in crate::gpu) fn refuse(reason: Reason) {
    LOCAL.with_borrow_mut(|l| {
        if l.at != 0 { l.part.as_mut().unwrap().refuse(reason); }
    });
}

pub(in crate::gpu) fn is_depth_image(image: u64) -> bool {
    LOCAL.with_borrow(|l| {
        l.part.as_ref().is_some_and(|p| matches!(p.depth, Some(Ok(Handle([_, d, _]))) if d == image))
    })
}

pub(in crate::gpu) fn stage_config() -> Option<StageConfig> {
    LOCAL.with_borrow(|l| {
        l.part.as_ref().filter(|p| l.at != 0 && p.config_valid && !p.moved).map(|p| p.stage)
    })
}

pub(in crate::gpu) fn try_place(exec: &Exec, kind: PlacementKind, base: u64, size: u64) -> Result<rres::Placement, Reason> {
    LOCAL.with_borrow(|l| {
        let p = l.part.as_ref().ok_or(Reason::Batch)?;
        exec.place_try(p.placement.as_ref().ok_or(Reason::Batch)?, kind, base, size).map_err(Reason::place)
    })
}

pub(in crate::gpu) fn batch(batch: u64, opened: bool) {
    LOCAL.with_borrow_mut(|l| {
        if l.at == 0 { return; }
        let Some(p) = &mut l.part else { return; };
        if opened { p.batch.get_or_insert(batch); }
        if (opened || p.last_batch.is_some())
            && let Some(from) = p.last_batch.replace(batch)
            && from != batch
        {
            let (at, opcode, _) = l.packet;
            p.closes.discard_pending();
            details::movement(p.walk.0, details::Move::unattributed(p, at, opcode, from, batch), false);
            l.mark_moved();
        }
    });
}

pub(super) struct Packet((u64, u32, bool));
pub(super) fn packet(at: u64, opcode: u32) -> Packet {
    LOCAL.with_borrow_mut(|l| {
        Packet(std::mem::replace(&mut l.packet, (at, opcode, true)))
    })
}
impl Drop for Packet {
    fn drop(&mut self) {
        LOCAL.with_borrow_mut(|l| {
            if self.0.2 {
                l.packet = self.0;
            } else {
                l.packet.2 = false;
            }
        });
    }
}

pub(super) fn batch_close(batch: u64, site: &'static str, reason: &'static str) {
    // w_begin can be entered while W itself holds the thread-local scratch.
    // This case opens the first batch and cannot close a measured old batch.
    LOCAL.with(|local| {
        let Ok(mut l) = local.try_borrow_mut() else { return; };
        let (at, opcode, active) = l.packet;
        let end = l.end;
        let Some(p) = &mut l.part else { return; };
        let between = p.next_at.is_some_and(|next| p.last_at <= at && at < next && next < end);
        let on_member = active && at == p.last_at;
        // The first member's own read sync before its handover is counted, not a move.
        if on_member && !p.handed && p.last == p.first && site == "submit_for" && reason == "sync"
            && super::rres_w2::cause_read_site().is_some()
        {
            add(SETTLED, 1);
            return;
        }
        if on_member || between {
            let close = details::Move::closed(p, at, opcode, batch, site, reason);
            p.closes.close(close);
        }
    });
}

pub(super) fn batch_open(batch: u64, ok: bool, executor: u64) {
    LOCAL.with(|local| {
        let Ok(mut l) = local.try_borrow_mut() else { return; };
        let Some(p) = &mut l.part else { return; };
        if !ok {
            p.closes.discard_pending();
        } else if let Some(movement) = p.closes.reopen(batch) {
            let sync_follow = if let Some(follow) = &p.sync_follow {
                let matched = follow.matches(executor, &movement);
                p.sync_follow = None;
                matched
            } else { false };
            p.last_batch = Some(batch);
            details::movement(p.walk.0, movement, sync_follow);
            l.mark_moved();
        }
    });
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum SyncBranch { HomeWriteback, OwnWrites }

#[derive(Clone, Copy)]
enum SyncOutcome { Submit(u64), GiveBack }

pub(in crate::gpu) struct SyncBefore {
    pub epoch: u64,
    pub executor: u64,
    pub batch: u64,
    pub seq: u64,
    pub deferred: bool,
    pub stopped: bool,
}

impl SyncBefore {
    pub(in crate::gpu) fn finish(self, branch: SyncBranch, why: usize, seq: u64, stopped: bool,
        rd_cp_ind: impl FnOnce() -> bool,
    ) {
        let outcome = if self.deferred {
            if self.stopped || !stopped { return; }
            SyncOutcome::GiveBack
        } else {
            if seq <= self.seq { return; }
            SyncOutcome::Submit(seq)
        };
        if super::packet::w_epoch() != self.epoch { return; }
        LOCAL.with(|local| {
            let Ok(mut l) = local.try_borrow_mut() else { return; };
            let (packet, opcode, active) = l.packet;
            let scope_end = l.end;
            let Some(p) = l.part.as_mut().filter(|p|
                active && packet == p.last_at && packet < scope_end && p.walk.0 == self.epoch
                && p.members == 1 && p.first == p.last && !p.drawn)
            else { return; };
            if matches!(outcome, SyncOutcome::Submit(_)) && !p.closes.sync_closed(self.batch, packet) { return; }
            if let Some(follow) = details::capture(self.epoch, || details::SyncCause {
                walk: p.walk, first: p.first, member: p.last, draw: p.last_at, packet, opcode,
                scope_end, worker: p.worker, executor: self.executor, batch: self.batch,
                why, rd_cp_ind: why == crate::gpu::exec::SYNC_CP && rd_cp_ind(), branch, outcome,
            }) {
                p.sync_follow = Some(follow);
            }
        });
    }
}

#[inline]
pub(in crate::gpu) fn sync_cause_epoch() -> u64 {
    let epoch = details::sync_cause_epoch();
    if epoch != 0 && super::packet::w_epoch() == epoch { epoch } else { 0 }
}

pub(in crate::gpu) fn depth_try(probe: impl FnOnce() -> Answer) {
    if !LOCAL.with_borrow_mut(|l| {
        if l.at == 0 { return false; }
        let Some(p) = l.part.as_mut().filter(|p| !p.moved) else { return false; };
        p.evidence[DEPTH].resolved |= matches!(p.depth, Some(Ok(_)));
        p.depth.is_none()
    }) { return; }
    let generation = crate::gpu::images::LOOKUP_GEN.load(Relaxed);
    let start = tick();
    let answer = probe();
    LOCAL.with_borrow_mut(|l| {
        let p = l.part.as_mut().unwrap();
        p.depth = Some(answer);
        p.depth_gen = generation;
        p.try_ticks += tick().wrapping_sub(start);
        p.lookups += 1;
        match answer {
            Ok(_) => { p.evidence[DEPTH].resolved = true; CHECK[DEPTH][UNIT_N].fetch_add(1, Relaxed); }
            Err(reason) => p.refuse(reason),
        }
    });
}

pub(in crate::gpu) fn compare_depth(actual: Option<Handle>) {
    LOCAL.with_borrow_mut(|l| {
        if l.at == 0 { return; }
        let p = l.part.as_mut().unwrap();
        if let (Some(Ok(expected)), Some(actual)) = (p.depth, actual) {
            if p.depth_gen != crate::gpu::images::LOOKUP_GEN.load(Relaxed) {
                p.evidence[DEPTH].resolved = true;
                p.evidence[DEPTH].gap = Some(Gap::Missing);
                return;
            }
            p.evidence[DEPTH].compare(expected == actual);
        } else if actual.is_none() {
            p.evidence[DEPTH].gap = Some(Gap::Unbound);
        }
    });
}

pub(in crate::gpu) fn index_bound(base: u64, bytes: u64, buffer: u64, offset: u64) {
    LOCAL.with_borrow_mut(|l| {
        if l.at == 0 { return; }
        let (p, s) = (l.part.as_mut().unwrap(), l.scratch.as_mut().unwrap());
        if p.moved { return; }
        let Some(member) = s.index_members.get(p.last - p.first, &s.ids) else { return; };
        let Ok(Some(slot)) = member.range_slot else { return; };
        let probe = s.ranges.get(slot, &s.ids).unwrap();
        let range = probe.range;
        if range.base != base || range.bytes != bytes {
            p.evidence[INDEX].gap = Some(Gap::Missing);
            return;
        }
        let eq = |probe: &IndexProbe| {
            let Some(Ok(Handle([b, from, available]))) = probe.answer else { return None; };
            let delta = base.checked_sub(probe.range.base)?;
            Some(b == buffer && from.checked_add(delta) == Some(offset) && available.saturating_sub(delta) >= bytes)
        };
        if let Some(equal) = eq(probe) {
            p.evidence[INDEX].compare(equal);
            p.member_index = Some(slot);
        }
        if p.reasons & (1 << Reason::IndexPart as u8) == 0
            && let Some(equal) = s.unions.iter(&s.ids).find(|(run, _)| *run == member.run).and_then(|(_, p)| eq(p))
        {
            p.member_union = Some((member.run, equal));
        }
    });
}

fn unit_slot(s: &Scratch, key: Key) -> Option<(usize, bool)> {
    use std::hash::{Hash, Hasher};
    let mut hash = crate::gpu::fx::FxHasher::default();
    key.hash(&mut hash);
    let first = hash.finish() as usize & (UNIT_CAP - 1);
    if s.probe_limit == W2_PROBES {
        let start = tick();
        let (result, probes) = unit_slot_from(s, key, first, s.probe_limit);
        super::rres_w2::probe(probes, result.is_none(), tick().wrapping_sub(start));
        result
    } else {
        unit_slot_from(s, key, first, s.probe_limit).0
    }
}

fn unit_slot_from(s: &Scratch, key: Key, first: usize, limit: usize) -> (Option<(usize, bool)>, usize) {
    for step in 0..limit {
        let i = (first + step) & (UNIT_CAP - 1);
        match s.units[i] {
            None => return (Some((i, false)), step + 1),
            Some(unit) if unit.key == key => return (Some((i, true)), step + 1),
            _ => {}
        }
    }
    (None, limit)
}

pub(in crate::gpu) fn try_unit(key: Key, range_pages: u64, probe: impl FnOnce() -> Answer) {
    let image_gen = crate::gpu::images::LOOKUP_GEN.load(Relaxed);
    let slot = LOCAL.with_borrow_mut(|l| {
        let (p, s) = (l.part.as_mut().unwrap(), l.scratch.as_ref().unwrap());
        if p.scratch_full || p.moved { return None; }
        match unit_slot(s, key) {
            Some((i, true)) => {
                p.hits += 1;
                match s.units[i].map(|unit| unit.answer) {
                    Some(Ok(_)) => p.evidence[key.kind].resolved = true,
                    Some(Err(_)) => p.evidence[key.kind].refused = true,
                    None => {}
                }
                None
            }
            Some((i, false)) => { p.lookups += 1; Some(i) }
            None => {
                p.scratch_full = true;
                p.refuse(Reason::Full);
                add(UNIT_FULL, 1);
                None
            }
        }
    });
    let answer = slot.map(|slot| (slot, probe()));
    LOCAL.with_borrow_mut(|l| {
        let (p, s) = (l.part.as_mut().unwrap(), l.scratch.as_mut().unwrap());
        if let Some((slot, answer)) = answer {
            if key.kind == VSHARP {
                p.vsharps += 1;
                if range_pages > 16 { p.large_vsharps += 1; }
            }
            p.unit_count += 1;
            if s.probe_limit == W2_PROBES { super::rres_w2::unit_high(p.unit_count); }
            maximum(UNIT_HIGH, p.unit_count as u64);
            match answer {
                Ok(_) => {
                    CHECK[key.kind][UNIT_N].fetch_add(1, Relaxed);
                    p.evidence[key.kind].resolved = true;
                }
                Err(reason) => { p.refuse(reason); p.evidence[key.kind].refused = true; }
            }
            s.units[slot] = Some(Unit { key, answer, compared: false, image_gen });
        }
    });
}

pub(in crate::gpu) fn compare_unit(key: Key, actual: Option<Handle>) {
    LOCAL.with_borrow_mut(|l| {
        let (p, s) = (l.part.as_mut().unwrap(), l.scratch.as_ref().unwrap());
        let Some((i, true)) = unit_slot(s, key) else { return; };
        let Some(unit) = s.units[i] else { return; };
        if let Ok(expected) = unit.answer {
            let proof = &mut p.evidence[key.kind];
            proof.resolved = true;
            if let Some(actual) = actual
                && (key.kind != TSHARP || unit.image_gen == crate::gpu::images::LOOKUP_GEN.load(Relaxed))
            {
                proof.compare(expected == actual);
                p.member_units[i / 64] |= 1 << (i % 64);
            } else {
                proof.gap = Some(Gap::Missing);
            }
        } else {
            p.evidence[key.kind].refused = true;
        }
    });
}

pub(in crate::gpu) fn gap(kind: usize, reason: Gap) {
    LOCAL.with_borrow_mut(|l| {
        if l.at != 0 { l.part.as_mut().unwrap().evidence[kind].gap = Some(reason); }
    });
}

pub(in crate::gpu) fn old_time(start: u64) {
    let spent = tick().wrapping_sub(start);
    LOCAL.with_borrow_mut(|l| {
        if l.at != 0 {
            l.part.as_mut().unwrap().old_ticks += spent;
        }
    });
}

pub(in crate::gpu) fn begin_old_stage() {
    LOCAL.with_borrow_mut(|l| l.stage_start = tick());
}

pub(in crate::gpu) fn stage_armed() -> bool { LOCAL.with_borrow(|l| l.stage_start != 0) }

pub(in crate::gpu) fn resolver_time(start: u64) {
    let ticks = tick().wrapping_sub(start);
    LOCAL.with_borrow_mut(|l| {
        if l.at != 0 { l.part.as_mut().unwrap().try_ticks += ticks; }
    });
}

pub(in crate::gpu) fn end_old_stage() {
    let now = tick();
    LOCAL.with_borrow_mut(|l| {
        let start = std::mem::take(&mut l.stage_start);
        if start != 0 && l.at != 0 { l.part.as_mut().unwrap().old_ticks += now.wrapping_sub(start); }
    });
}

pub(in crate::gpu) fn old_snapshot(key: Key) {
    let start = tick();
    LOCAL.with_borrow_mut(|l| {
        if l.at != 0 {
            let s = l.scratch.as_ref().unwrap();
            let mirror = unit_slot(s, key).filter(|&(_, hit)| hit).and_then(|(i, _)| s.units[i]).map(|u| u.answer.is_ok());
            let p = l.part.as_mut().unwrap();
            if let Some(mirror) = mirror {
                p.old_snapshot[usize::from(mirror)] += 1;
            } else {
                p.evidence[VSHARP].gap = Some(Gap::Missing);
            }
            p.try_ticks += tick().wrapping_sub(start);
        }
    });
}

pub(in crate::gpu) fn stopped() {
    LOCAL.with_borrow_mut(|l| {
        if l.at != 0 { l.part.as_mut().unwrap().stopped = true; }
    });
}

pub(in crate::gpu) fn recorded(batch: u64, repeat: bool) {
    LOCAL.with_borrow_mut(|l| {
        if l.at == 0 { return; }
        let p = l.part.as_mut().unwrap();
        p.drawn = true;
        p.repeat = repeat;
        if p.batch.is_none() { p.batch = Some(batch); }
        p.last_batch.get_or_insert(batch);
        p.used_begin |= p.batch == Some(batch);
    });
}

/// Called at the legacy repeat store on every W draw, including non-members.
pub(in crate::gpu) fn remember_full() {
    LOCAL.with_borrow_mut(|l| {
        l.repeat_source = if l.at != 0 { l.part.as_ref().filter(|p| p.drawn).map(|p| p.walk) } else { None };
    });
}

pub(super) fn finish_member(at: u64) {
    LOCAL.with_borrow_mut(|l| {
        if l.at != at || l.at == 0 { return; }
        l.at = 0;
        let (p, s) = (l.part.as_mut().unwrap(), l.scratch.as_mut().unwrap());
        let s = &mut **s;
        if let Some(member) = s.index_members.get(p.last - p.first, &s.ids)
            && let Ok(Some(slot)) = member.range_slot
        {
            p.evidence[INDEX].resolved |= matches!(s.ranges.get(slot, &s.ids).unwrap().answer, Some(Ok(_)));
        }
        for (kind, proof) in p.evidence.iter_mut().enumerate() {
            let row = &CHECK[kind];
            let reason = if p.stopped {
                Some(Gap::OldStopped)
            } else if p.moved {
                Some(Gap::BatchMoved)
            } else if !p.drawn {
                Some(Gap::OldSkipped)
            } else if p.repeat && kind != INDEX {
                // The sealed Run has draw arguments and headers, but no
                // sealed resource words with which to prove this equality.
                Some(if p.repeat_source == Some(p.walk) { Gap::RepeatWords } else { Gap::RepeatOutside })
            } else {
                proof.gap.or_else(|| (proof.resolved && !proof.equal && !proof.different).then_some(Gap::Missing))
            };
            if proof.resolved && !proof.refused { row[RESOLVED].fetch_add(1, Relaxed); }
            if proof.different && p.drawn && !p.stopped && !p.moved {
                row[DIFFERENT].fetch_add(1, Relaxed);
            }
            if let Some(reason) = reason {
                row[9 + reason as usize].fetch_add(1, Relaxed);
            } else if !proof.refused && (proof.equal || proof.different) {
                row[DIRECT].fetch_add(1, Relaxed);
                if !proof.different { row[EQUAL].fetch_add(1, Relaxed); }
                if kind == DEPTH && !p.depth_unit {
                    p.depth_unit = true;
                    row[UNIT_OK].fetch_add(1, Relaxed);
                }
            }
            *proof = Evidence::default();
        }
        if p.drawn && !p.stopped && !p.moved {
            if let Some(slot) = p.member_index.take() {
                s.ranges.get_mut(slot, &s.ids).unwrap().compared = true;
            }
            if let Some((run, equal)) = p.member_union.take() {
                let index = s.unions.iter(&s.ids).position(|(id, _)| *id == run);
                if let Some(index) = index {
                    let (_, probe) = s.unions.get_mut(index, &s.ids).unwrap();
                    probe.compared = true;
                    probe.different |= !equal;
                }
            }
            for (group, mut bits) in p.member_units.into_iter().enumerate() {
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if let Some(unit) = &mut s.units[group * 64 + i] && !unit.compared {
                        unit.compared = true;
                        CHECK[unit.key.kind][UNIT_OK].fetch_add(1, Relaxed);
                    }
                }
            }
            CHECK[VSHARP][SNAP_REFUSED].fetch_add(p.old_snapshot[0], Relaxed);
            CHECK[VSHARP][SNAP_MIRROR].fetch_add(p.old_snapshot[1], Relaxed);
        }
        p.member_units = [0; 4];
        p.old_snapshot = [0; 2];
        p.drawn = false;
        p.stopped = false;
        p.repeat = false;
        p.member_index = None;
        p.member_union = None;
    });
}

pub(in crate::gpu) fn tick() -> u64 {
    #[cfg(test)]
    // Keep a nonzero start stamp and a repeatable elapsed time in the parity fixture.
    if super::cost::reader::fixture_clock_active() { return 100; }
    unsafe {
        core::arch::x86_64::_mm_lfence();
        core::arch::x86_64::_rdtsc()
    }
}

// Window counters only. Packet state and handles never leave the recording thread.
const WALKS: usize = 0;
const PARTS: usize = 1;
const MEMBERS: usize = 2;
const PARTS_MAIN: usize = 3;
const MEMBERS_MAIN: usize = 4;
const MEMBERS_MAX: usize = 5;
const PARTS_MAX: usize = 6;
const SCRATCH: usize = 7;
const INDEX_HIGH: usize = 8;
const INDEX_FULL: usize = 9;
const UNION_PAGES: usize = 10;
const UNIT_HIGH: usize = 11;
const UNIT_FULL: usize = 12;
const UNION_REFUSED: usize = 13;
const RANGE_REFUSED: usize = 14;
const TRY_TICKS: usize = 15;
const OLD_TICKS: usize = 16;
const BEGIN_TICKS: usize = 17;
const LOOKUPS: usize = 18;
const HITS: usize = 19;
const RUNS: usize = 20;
const RESOLVABLE: usize = 21;
const RESOLVED_MEMBERS: usize = 22;
const BEGUN: usize = 23;
const BEGUN_MEMBERS: usize = 24;
const UNUSED: usize = 25;
const UNUSED_MEMBERS: usize = 26;
const MOVED: usize = 27;
const LARGE_VSHARPS: usize = 28;
const VSHARPS_MAX: usize = 29;
const UNIONS_HIGH: usize = 30;
const RANGES_HIGH: usize = 31;
const UNION_REFUSED_PARTS: usize = 32;
const RANGE_REFUSED_PARTS: usize = 33;
const UNION_COMPARED: usize = 34;
const UNION_DIFFERENT: usize = 35;
const SETTLED: usize = 36;
const UNHANDED: usize = 37;
static EPOCH: AtomicU64 = AtomicU64::new(0);
static TOTAL: [AtomicU64; 38] = [const { AtomicU64::new(0) }; 38];
static REFUSE: [[[AtomicU64; 3]; REASONS.len()]; 2] =
    [const { [const { [const { AtomicU64::new(0) }; 3] }; REASONS.len()] }; 2];
const UNIT_N: usize = 0;
const UNIT_OK: usize = 1;
const RESOLVED: usize = 2;
const DIRECT: usize = 3;
const INHERITED: usize = 4;
const EQUAL: usize = 5;
const DIFFERENT: usize = 6;
const SNAP_REFUSED: usize = 7;
const SNAP_MIRROR: usize = 8;
static CHECK: [[AtomicU64; 9 + GAPS.len()]; KINDS] = [const { [const { AtomicU64::new(0) }; 9 + GAPS.len()] }; KINDS];
static PRICE: [[AtomicU64; 3]; GROUPS.len()] = [const { [const { AtomicU64::new(0) }; 3] }; GROUPS.len()];
fn add(i: usize, n: u64) { if n != 0 { TOTAL[i].fetch_add(n, Relaxed); } }
fn maximum(i: usize, n: u64) { TOTAL[i].fetch_max(n, Relaxed); }

pub(super) fn reset(epoch: u64) {
    for cell in TOTAL.iter().chain(REFUSE.iter().flatten().flatten()).chain(CHECK.iter().flatten()).chain(PRICE.iter().flatten()) {
        cell.store(0, Relaxed);
    }
    rres::warm_w_options();
    SCRATCH_POOL.get_or_init(|| std::array::from_fn(|home| {
        add(SCRATCH, 1);
        let mut scratch = Scratch::new();
        scratch.home = home;
        Mutex::new(scratch)
    }));
    EPOCH.store(epoch, Relaxed);
}

#[cfg(test)]
#[test]
fn rres_w_spills_three_sequences_and_reuses_inline_ranges() {
    prepare_spill().unwrap();
    let mut scratch = Scratch::new();
    let shared = IndexRange { base: 0x1000, bytes: 20 };
    assert!(!scratch.fill((0..514).map(|i| {
        let range = if i == 512 { shared } else { IndexRange { base: 0x1000 + i * 20, bytes: 20 } };
        (i as usize, Ok(Some(range)))
    })));
    assert_eq!(scratch.ids.len(), 1);
    assert_eq!(scratch.index_members.get(512, &scratch.ids).unwrap().range_slot, Ok(Some(0)));
    assert_eq!(scratch.unions.get(513, &scratch.ids).unwrap().0, 513);
    assert_eq!(scratch.ranges.len(), 513);
    assert_eq!(scratch.ranges.get(512, &scratch.ids).unwrap().range.base, 0x1000 + 513 * 20);
    scratch.clear();
    assert!(scratch.ids.is_empty());
    assert!(scratch.ranges.is_empty());
}

#[cfg(test)]
#[test]
fn rres_w2_probe_width_uses_the_same_table_and_bounded_checks() {
    let mut scratch = Scratch::new();
    let key = Key { kind: VSHARP, program: 0, slot: 18, variant: 0, words: [0; 8] };
    let start = UNIT_CAP - 4;
    for step in 0..15 {
        let occupied = Key { slot: step, ..key };
        scratch.units[(start + step) & (UNIT_CAP - 1)] = Some(Unit {
            key: occupied, answer: Err(Reason::NoPlan), compared: false, image_gen: 0,
        });
    }
    assert_eq!(scratch.units.len(), 256);
    assert_eq!(std::mem::size_of::<Option<Unit>>(), 112);
    assert_eq!(unit_slot_from(&scratch, key, start, PROBES), (None, 8));
    let empty = (start + 15) & (UNIT_CAP - 1);
    assert_eq!(unit_slot_from(&scratch, key, start, W2_PROBES), (Some((empty, false)), 16));
    scratch.units[empty] = Some(Unit { key, answer: Err(Reason::NoPlan), compared: false, image_gen: 0 });
    assert_eq!(unit_slot_from(&scratch, key, start, W2_PROBES), (Some((empty, true)), 16));
    assert_eq!(unit_slot_from(&scratch, Key { slot: 19, ..key }, start, W2_PROBES), (None, 16));
}

impl Local {
    fn mark_moved(&mut self) {
        let part = self.part.as_mut().unwrap();
        if part.moved { return; }
        part.moved = true;
        part.depth = None;
        part.placement = None;
        part.member_units = [0; 4];
        part.refuse(Reason::Batch);
        if let Some(scratch) = &mut self.scratch { scratch.units.fill(None); }
    }

    fn flush(&mut self) {
        self.at = 0;
        let Some(mut p) = self.part.take() else { return; };
        if p.walk.0 != EPOCH.load(Relaxed) { return; }
        // The first member never reached the handover: nothing was answered for it.
        if !p.handed { p.refuse(Reason::Batch); add(UNHANDED, 1); }
        if self.scratch.as_ref().is_some_and(|s| s.index_members.len() as u64 > p.members) {
            p.shortened = true;
            p.refuse(Reason::IndexPart);
            p.union_refused = true;
        }
        details::ranges(&p, self.scratch.as_deref());
        add(MEMBERS, p.members);
        maximum(MEMBERS_MAX, p.members);
        if !p.worker { add(MEMBERS_MAIN, p.members); }
        add(RUNS, self.scratch.as_ref().map_or(0, |s| s.unions.len() as u64));
        if let Some(s) = &self.scratch {
            maximum(UNIONS_HIGH, s.unions.len() as u64);
            maximum(RANGES_HIGH, s.ranges.len() as u64);
            let unions = s.unions.iter(&s.ids).map(|(_, probe)| probe)
                .filter(|_| p.reasons & (1 << Reason::IndexPart as u8) == 0);
            add(UNION_COMPARED, unions.clone().filter(|probe| probe.compared).count() as u64);
            add(UNION_DIFFERENT, unions.filter(|probe| probe.different).count() as u64);
            CHECK[INDEX][UNIT_N].fetch_add(s.ranges.iter(&s.ids).filter(|p| p.reached && matches!(p.answer, Some(Ok(_)))).count() as u64, Relaxed);
            CHECK[INDEX][UNIT_OK].fetch_add(s.ranges.iter(&s.ids).filter(|p| p.compared).count() as u64, Relaxed);
        }
        add(TRY_TICKS, p.try_ticks);
        add(OLD_TICKS, p.old_ticks);
        add(BEGIN_TICKS, p.begin_ticks);
        add(LOOKUPS, p.lookups);
        add(HITS, p.hits);
        add(LARGE_VSHARPS, p.large_vsharps);
        maximum(VSHARPS_MAX, p.vsharps);
        if p.union_refused { add(UNION_REFUSED, p.members); add(UNION_REFUSED_PARTS, 1); }
        if p.member_refused { add(RANGE_REFUSED, p.members); add(RANGE_REFUSED_PARTS, 1); }
        if p.began {
            add(BEGUN, 1); add(BEGUN_MEMBERS, p.members);
            if !p.used_begin { add(UNUSED, 1); add(UNUSED_MEMBERS, p.members); }
        }
        if p.moved { add(MOVED, 1); }
        if let Some(first) = p.reason {
            let count = |row: &[AtomicU64; 3]| {
                row[0].fetch_add(1, Relaxed);
                row[1].fetch_add(p.members, Relaxed);
                let _ = row[2].compare_exchange(0, p.address, Relaxed, Relaxed);
            };
            count(&REFUSE[0][first as usize]);
            for &reason in REASONS {
                if p.reasons & (1 << reason as u8) != 0 { count(&REFUSE[1][reason as usize]); }
            }
            let price = &PRICE[first.group()];
            price[0].fetch_add(1, Relaxed);
            price[1].fetch_add(p.members, Relaxed);
            price[2].fetch_add(p.old_ticks, Relaxed);
        } else {
            add(RESOLVABLE, 1); add(RESOLVED_MEMBERS, p.members);
        }
    }
}

mod report;
pub(super) use report::render;
mod details;
pub(super) use details::{arm as arm_ranges, arm_sync_cause, discard as discard_ranges};

#[cfg(test)]
mod tests;
