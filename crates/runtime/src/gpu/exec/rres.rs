//! Try-only mirror placement on the owning executor. The walk retains the
//! returned tokens until ownership is decided.
#![allow(dead_code)] // C2-W supplies the live preflight and ownership CAS.

use std::sync::atomic::Ordering::{Acquire, Relaxed};

use ash::vk;

use super::{
    CP_WRITES, Exec, LAPS_MODE, LAPS_SAMPLED, PAGE_MEMO_RANGE, PAGE_MEMO_SLOTS,
    RepStamp, SLOT_REP_SLOTS, laps, memo_gens, page_memo_check_on, place_census_mode,
    place_memo_set, watch_range,
};
use crate::gpu::{fe2, images, precache, resident, shaders, tune, verify};
use images::BackingStamp;
use handback::{FinishedDepth, HandbackRefusal, PassRecord};
use crate::gpu::resident::{MIRROR_BASE, PAGE};
use crate::mem;
use super::{Bound, Prepared, Resolved, BindingKind};
use crate::gpu::native_pass::rres_w as w;
use ash::vk::Handle as _;

pub(in crate::gpu) mod snapshot;
mod clear;
pub(in crate::gpu) mod handback;
pub(in crate::gpu) mod whole;
pub(in crate::gpu) mod depth_pass;
#[cfg(test)]
mod tests;

/// Gate the packet-only route before touching the executor. The current sealed
/// Run lacks translated resource identity even when its index proof succeeds.
pub(in crate::gpu) fn w2_refuse_unsealed_plan(
    worker: bool, index: Result<bool, w::Reason>,
) -> w::Reason {
    if !fe2::on() { return w::Reason::Fe2; }
    if !worker { return w::Reason::Main; }
    match index {
        Err(reason) => reason,
        Ok(false) => w::Reason::Size,
        Ok(true) => w::Reason::NoPlan,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Refusal {
    Batch,
    Fe2Off,
    Config(&'static str),
    Busy(&'static str),
    BufferPlace(&'static str),
    BufferCpw,
    IndexCpw,
    LateRoom,
    MapMoved,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Batch => f.write_str("resolver_batch"),
            Self::Fe2Off => f.write_str("resolver_fe2_off"),
            Self::Config(switch) => write!(f, "resolver_config:{switch}"),
            Self::Busy(lock) => write!(f, "resolver_busy:{lock}"),
            Self::BufferPlace(reason) => write!(f, "resolver_buffer_place:{reason}"),
            Self::BufferCpw => f.write_str("resolver_buffer_cpw"),
            Self::IndexCpw => f.write_str("index_cp_write"),
            Self::LateRoom => f.write_str("resolver_late_room"),
            Self::MapMoved => f.write_str("resolver_map_moved"),
        }
    }
}

/// Why a backing stamp, claim or hold refused (`name()`). Apart from `Refusal`, which the
/// resolver's reason table matches exhaustively (`rres_w::Reason::place`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum BackingRefusal {
    /// Backing stamps are off (the boot request did not arm them).
    Unarmed,
    /// No image, view, or mip and layer in range, for the proven target.
    ViewUnknown,
    /// The target's planes were not checked, or not for this image.
    PlanesUnchecked,
    /// The image was replaced, dropped, grown, or its owner moved since the join.
    Replaced,
    IdExhausted,
    /// The guest mapping moved since the join.
    Remapped,
    /// A lock the claim takes without waiting was not free.
    Busy,
    /// The batch the pass claimed in is no longer the recording one.
    PassSpansBatches,
    /// The pass's pin was released before the pass ended (discard, stop, parked apply, executor drop,
    /// another claim), so its image may no longer be fenced to the pass's last batch.
    PassBatchDropped,
    /// The pass reached `BACKING_PIN_BATCHES` batches or more.
    PassBatchesOverCap,
    /// Acceptance could expose partial work: a window fact the close needs is not proved
    /// (`handback::Window`). Printed (and, in a `HandbackRefusal`, mapped) as `handback_commit_unproved`.
    CommitUnproved,
}

impl BackingRefusal {
    pub(in crate::gpu) const fn name(self) -> &'static str {
        match self {
            Self::Unarmed => "backing_unarmed",
            Self::ViewUnknown => "backing_view_unknown",
            Self::PlanesUnchecked => "backing_planes_unchecked",
            Self::Replaced => "backing_replaced",
            Self::IdExhausted => "backing_id_exhausted",
            Self::Remapped => "backing_remapped",
            Self::Busy => "backing_busy",
            Self::PassSpansBatches => "backing_pass_spans_batches",
            Self::PassBatchDropped => "backing_pass_batch_dropped",
            Self::PassBatchesOverCap => "backing_pass_batches_over_cap",
            Self::CommitUnproved => "handback_commit_unproved",
        }
    }
}

impl std::fmt::Display for BackingRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl From<Refusal> for BackingRefusal {
    /// A refusal of the commit's guards, as the claim names it.
    fn from(refusal: Refusal) -> Self {
        match refusal {
            Refusal::MapMoved => Self::Remapped,
            Refusal::Batch => Self::PassSpansBatches,
            _ => Self::Busy,
        }
    }
}

/// The stamp joined at this mapping epoch is still of the current mapping.
fn check_backing_epoch(stamp_epoch: u64, current: u64) -> Result<(), BackingRefusal> {
    if stamp_epoch != current {
        return Err(BackingRefusal::Remapped);
    }
    Ok(())
}

/// Batches a backing pass may reach, its claim batch included (`BackingPinSlot::begin` enforces it):
/// 6, that is 5 crossings, the most measured; more refuses `backing_pass_batches_over_cap`.
pub(in crate::gpu) const BACKING_PIN_BATCHES: u64 = 6;

/// Pin tokens (0 is never handed out: the executor reports 0 for no live pin).
static PIN_TOKENS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Why a pin was released (`BackingPin::release`).
const PIN_ENDED: u8 = 0;
const PIN_DROPPED: u8 = 1;
const PIN_OVER_CAP: u8 = 2;

/// What keeps a pass's image alive across batches: while it is live, the executor's submits keep
/// `open_gen` at the claim batch's generation (`BackingPinSlot::keeps`), so the grave fences an image
/// the cache buries during the pass to the pass's LAST batch by its own rule (`reap_dead_images`),
/// never to an earlier one. Shared by the executor (`Exec::backing_pin`) and the pass's hold, so the
/// hold's drop (RAII) lets go without reaching the executor; the executor sees it at its next submit
/// or batch begin. All state is atomic: the executor and the hold are on one thread, but both are
/// reachable from `&`. Set only when backing is armed (`Exec::claim_backing`).
pub(in crate::gpu) struct BackingPin {
    token: u64,
    claim_batch: u64,
    /// A batch was submitted or closed while the pin was live. Informational only now: the whole pass is
    /// recorded at its close into the batch recording then, so the earlier batches of the window hold no
    /// native command of it and a submit no longer refuses. `handback_commit_unproved` comes from the
    /// window facts the close is handed (`handback::Window`), not from this flag.
    submitted_mid_pass: std::sync::atomic::AtomicBool,
    released: std::sync::atomic::AtomicBool,
    /// Why it was released (`PIN_*`); meaningful once `released`.
    why: std::sync::atomic::AtomicU8,
}

impl BackingPin {
    fn new(token: u64, claim_batch: u64) -> Self {
        Self {
            token, claim_batch,
            submitted_mid_pass: std::sync::atomic::AtomicBool::new(false),
            released: std::sync::atomic::AtomicBool::new(false),
            why: std::sync::atomic::AtomicU8::new(PIN_ENDED),
        }
    }

    fn is_released(&self) -> bool {
        self.released.load(Relaxed)
    }

    /// Lets go (the first release wins). A release before the pass ended (`PIN_DROPPED`, `PIN_OVER_CAP`)
    /// marks it broken, and the pass's recheck refuses by that name.
    fn release(&self, why: u8) {
        if !self.released.swap(true, Relaxed) {
            self.why.store(why, Relaxed);
        }
    }

    fn note_submitted(&self) {
        self.submitted_mid_pass.store(true, Relaxed);
    }

    /// The pin's part of the pass-end compare: still live and this executor's, and within the cap.
    /// `batch`: the batch the pass has reached (the executor's now, plus any room batch end the close
    /// still owes); `token`: the executor's live pin's (0: none).
    fn verdict(&self, batch: u64, token: u64) -> Result<(), BackingRefusal> {
        if self.is_released() {
            return Err(if self.why.load(Relaxed) == PIN_OVER_CAP { BackingRefusal::PassBatchesOverCap } else { BackingRefusal::PassBatchDropped });
        }
        if token != self.token {
            return Err(BackingRefusal::PassBatchDropped);
        }
        if batch < self.claim_batch {
            return Err(BackingRefusal::PassSpansBatches);
        }
        if batch - self.claim_batch >= BACKING_PIN_BATCHES {
            return Err(BackingRefusal::PassBatchesOverCap);
        }
        Ok(())
    }
}

/// The executor's pin (`Exec::backing_pin`): None unless a claim set it, so off (not armed) it stays
/// None and every site below costs one compare.
#[derive(Default)]
pub(in crate::gpu) struct BackingPinSlot(Option<std::sync::Arc<BackingPin>>);

impl BackingPinSlot {
    pub(in crate::gpu) const fn none() -> Self {
        Self(None)
    }

    pub(in crate::gpu) fn is_set(&self) -> bool {
        self.0.is_some()
    }

    /// The live pin's token (0: none or let go).
    fn token(&self) -> u64 {
        self.0.as_ref().filter(|p| !p.is_released()).map_or(0, |p| p.token)
    }

    /// A claim sets it; a pin still live is broken (the older pass refuses `backing_pass_batch_dropped`).
    fn set(&mut self, pin: std::sync::Arc<BackingPin>) {
        if let Some(old) = self.0.replace(pin) {
            old.release(PIN_DROPPED);
        }
    }

    /// A batch is submitted or closed (`submits`), or the claim batch's generation is asked for: true
    /// when a live pin keeps it, so the caller leaves `open_gen` at the claim batch's. A pin the hold
    /// let go of is dropped here and answers false (the caller resets as without a pin).
    pub(in crate::gpu) fn keeps(&mut self, submits: bool) -> bool {
        let Some(pin) = &self.0 else { return false };
        if pin.is_released() {
            self.0 = None;
            return false;
        }
        if submits {
            pin.note_submitted();
        }
        true
    }

    /// An executor event that ends the pass's batches before the pass did (discard, stop, parked
    /// apply, executor drop): broken, so the pass refuses `backing_pass_batch_dropped`. Nothing if none.
    pub(in crate::gpu) fn release(&mut self) {
        if let Some(pin) = self.0.take() {
            pin.release(PIN_DROPPED);
        }
    }

    /// A batch begins (`batch_count`: its number). True when the pin is gone now, let go by the hold
    /// or over the cap (broken, `backing_pass_batches_over_cap`): the caller resets `open_gen` when no
    /// batch of this executor is unsubmitted.
    pub(in crate::gpu) fn begin(&mut self, batch_count: u64) -> bool {
        let Some(pin) = &self.0 else { return false };
        let over = batch_count.saturating_sub(pin.claim_batch) >= BACKING_PIN_BATCHES;
        if over {
            pin.release(PIN_OVER_CAP);
        }
        if over || pin.is_released() {
            self.0 = None;
            return true;
        }
        false
    }
}

/// What a pass holds from its claim to its end: the stamp, and the batch it was claimed in. Its
/// image and views stay alive while the pin is live (`BackingPin`): the cache buries a dropped image
/// (`bury_images`) and `reap_dead_images` destroys it only once every batch open at the burial was
/// submitted and completed, and the pin keeps the claim batch's generation until the pass's last batch
/// submits. A pass may reach up to `BACKING_PIN_BATCHES` batches (`recheck`) and end in any of them:
/// its commands are recorded whole at its close, so a batch submitted before that holds none of them.
/// Holds register words and generations, and the stamp's image and view handles as identity only
/// (compared after `images::backing_check_try`, see `StampChecked`); no handle is kept as a thing
/// to use. Dropping the hold ends the pass (RAII): the pin lets go. Not Clone, not Send.
pub(in crate::gpu) struct BackingHold {
    stamp: BackingStamp,
    executor: u64,
    batch: u64,
    /// SPAN_GEN when that batch began (`Exec::open_gen`).
    open_gen: u64,
    map_gen: u64,
    pin: std::sync::Arc<BackingPin>,
    _thread: std::marker::PhantomData<*const ()>,
}

/// The executor's recording state, as `BackingHold::recheck_with` compares it.
#[derive(Clone, Copy)]
pub(in crate::gpu) struct Recording {
    executor: u64,
    /// The batch recording now: the close's own, where the pass's suffix is recorded.
    batch: u64,
    open: bool,
    /// Not compared (a batch of the window may have ended and begun a generation): kept for the pin tests.
    open_gen: u64,
    map_gen: u64,
    /// The token of the executor's live pin (0: none).
    pin_token: u64,
    /// "native pass room" batch ends the close still owes and `batch` does not show yet: each counts
    /// toward the cap like a batch reached (F6). 0 when none, and always 0 once it has been taken.
    room_batch_ends: u64,
}

/// Proof that `images::backing_check_try` passed for a hold's stamp at this close (F1): the stamp's
/// image and view handles mean the claimed image only then (a buried and reaped image fails the
/// incarnation compare even if Vulkan reuses its handle values), so a handle compare of the close
/// (`handback::plan_finish`) takes one. Made only by `BackingHold::recheck`.
#[derive(Clone, Copy)]
pub(in crate::gpu) struct StampChecked(());

impl BackingHold {
    /// The pin is made from `now` (`pin_token`, `batch`); `Exec::claim_backing` sets it on the executor.
    fn new(stamp: BackingStamp, now: Recording) -> Self {
        Self {
            stamp, executor: now.executor, batch: now.batch, open_gen: now.open_gen, map_gen: now.map_gen,
            pin: std::sync::Arc::new(BackingPin::new(now.pin_token, now.batch)),
            _thread: std::marker::PhantomData,
        }
    }

    pub(in crate::gpu) fn stamp(&self) -> &BackingStamp {
        &self.stamp
    }

    /// The pass ended (accepted or refused): its pin lets go. Dropping the hold does the same.
    pub(in crate::gpu) fn end(&self) {
        self.pin.release(PIN_ENDED);
    }

    /// At pass end (the close): the same executor, the claim still live (the pin's token) and within
    /// the cap (the room batch ends counted), the recording batch open, the mapping did not move, and
    /// only then the image is still the one claimed. The close may be in a later batch than the claim
    /// batch and in a later generation: the batch is not compared. A refusal ends the pass.
    pub(in crate::gpu) fn recheck(&self, now: Recording) -> Result<StampChecked, BackingRefusal> {
        let out = self.recheck_with(now).and_then(|()| images::backing_check_try(&self.stamp)).map(|()| StampChecked(()));
        if out.is_err() {
            self.end();
        }
        out
    }

    fn recheck_with(&self, now: Recording) -> Result<(), BackingRefusal> {
        if now.executor != self.executor {
            return Err(BackingRefusal::PassSpansBatches);
        }
        self.pin.verdict(now.batch.saturating_add(now.room_batch_ends), now.pin_token)?;
        if !now.open {
            return Err(BackingRefusal::PassSpansBatches);
        }
        check_backing_epoch(self.map_gen, now.map_gen)
    }
}

impl Drop for BackingHold {
    fn drop(&mut self) {
        self.end();
    }
}

/// Serializes the tests that mint backing ids or bury images.
#[cfg(test)]
pub(in crate::gpu) static BACKING_TESTS: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[derive(Clone, Copy)]
pub(in crate::gpu) struct PlaceConfig {
    pub fe2: bool,
    pub r2_check: bool,
    pub late_place: u64,
    pub img_once: u64,
    fuse_war: u64,
    rec_up: u64,
    spike_snap: u64,
    const_snap: u64,
    mirror_mode: bool,
    run_cross_orders: bool,
    lane: bool,
    r2: bool,
    slot_rep: u64,
    late_allowed: bool,
    memo_allowed: bool,
    page_allowed: bool,
    rep_allowed: bool,
}

impl PlaceConfig {
    /// Read during arm to initialize the old core's lazy switches, then
    /// capture their live values once per walk on its owning thread.
    pub(in crate::gpu) fn read() -> Self {
        let lane = tune::lane();
        let watching = watch_range().is_some();
        let callers = fe2::callers_on();
        let slow = fe2::slow_place_us() != 0;
        let census = place_census_mode() != 0;
        let verifying = verify::enabled();
        let timing = laps();
        let page_check = page_memo_check_on();
        Self {
            fe2: fe2::on(), r2_check: shaders::r2_check(), late_place: tune::late_place(),
            img_once: tune::img_once(), fuse_war: tune::fuse_war(), rec_up: tune::rec_up(),
            spike_snap: tune::spike_snap(), const_snap: tune::const_snap(),
            mirror_mode: resident::mirror_mode(),
            run_cross_orders: tune::run_cross() == 3 && tune::rc3_label() == 3,
            lane, r2: tune::r2(), slot_rep: tune::slot_rep(),
            late_allowed: lane && !verifying && !callers && !slow && !watching && !census
                && (!timing || LAPS_MODE.load(Relaxed) == LAPS_SAMPLED),
            memo_allowed: !slow && (!callers || fe2::callers_keep_memo()) && (!census || callers),
            page_allowed: lane && !watching,
            rep_allowed: !watching && !census && !page_check && !callers && !slow
                && !verifying && !timing && !crate::gpu::runcensus::active(),
        }
    }

    fn check(self, recorder: bool) -> Result<(), Refusal> {
        if !self.fe2 {
            return Err(Refusal::Fe2Off);
        }
        for (bad, name) in [
            (self.late_place != 2, "late_place"), (self.fuse_war != 0, "fuse_war"),
            (self.rec_up != 0, "rec_up"), (self.spike_snap != 0, "spike_snap"),
            (self.const_snap != 0, "const_snap"), (self.r2_check, "r2_check"),
            (self.img_once != 2, "img_once"), (recorder, "rec2"),
            (self.mirror_mode, "mirror_mode"), (self.run_cross_orders, "run_cross"),
        ] {
            if bad {
                return Err(Refusal::Config(name));
            }
        }
        Ok(())
    }
}

/// The guarded placement token: one executor, one batch, one map generation; every answer is bound to it.
/// Not Clone, not Send. native: not yet checked.
pub(in crate::gpu) struct PlacementWalk {
    config: PlaceConfig,
    batch: u64,
    map_gen: u64,
    /// The executor that made it (`Exec::race_id`).
    executor: u64,
    /// This walk's serial: every `Placement` it makes carries it.
    serial: u64,
    _thread: std::marker::PhantomData<*const ()>,
}

/// Walk serials, unique across executors (0 is never handed out).
static PLACE_SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The walk belongs to this executor.
fn check_walk_executor(walk_executor: u64, executor: u64) -> Result<(), Refusal> {
    if walk_executor != executor {
        return Err(Refusal::Batch);
    }
    Ok(())
}

/// Every answer was made by this walk.
fn check_answers(serial: u64, answers: &[Placement]) -> Result<(), Refusal> {
    if answers.iter().any(|a| a.walk != serial) {
        return Err(Refusal::Batch);
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum PlacementKind {
    Index,
    Vertex { slot: Option<usize>, written: bool, sized: bool },
}

type Range = (u64, u64); // [lo, hi)
type Binding = (vk::Buffer, u64, u64); // buffer, offset, available bytes

#[derive(Clone, Copy)]
enum Update {
    Memo,
    Late(Range),
    Lean(Range),
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Placement {
    pub binding: Binding,
    want: u32,
    update: Update,
    /// The serial of the walk that made it.
    walk: u64,
}

pub(in crate::gpu) fn warm_w_options() {
    super::snap_prog(0);
    super::profiling();
}

impl Exec {
    pub(super) fn w_stage_try(&self, p: &Prepared) {
        let Some(config) = w::stage_config() else { return; };
        self.w_sync_batch();
        let found = &p.found;
        for binding in &found.tr.out.bindings {
            let Some(i) = binding.kind_resource() else { continue; };
            let Some(resource) = found.resources.get(i) else { continue; };
            let Some(key) = w_key(p, i, binding.kind, resource) else {
                if matches!(binding.kind, BindingKind::Address(_)) {
                    w::gap(w::VSHARP, w::Gap::Address);
                } else if matches!(resource, Resolved::Global(..)) {
                    w::refuse(w::Reason::Pointer);
                } else if matches!(binding.kind, BindingKind::StorageImage(_) | BindingKind::StorageImageMips(_) | BindingKind::ImageArray(_)) {
                    w::refuse(w::Reason::ImageShape);
                }
                continue;
            };
            let pages = match resource {
                Resolved::Buffer(v) => v.byte_size().filter(|&n| n > 0)
                    .and_then(|n| v.base.checked_add(n - 1)).map_or(0, |end| (end >> 12) - (v.base >> 12) + 1),
                _ => 0,
            };
            w::try_unit(key, pages, || match resource {
                Resolved::Buffer(v) => {
                    let size = v.byte_size().ok_or(w::Reason::Unsized)?;
                    let written = found.tr.plan.resources[i].written;
                    let place = w::try_place(self, PlacementKind::Vertex { slot: Some(key.slot), written, sized: true }, v.base, size);
                    let candidate = snapshot::snapshot_test(snapshot::Inputs {
                        resource: Some(snapshot::Resource {
                            written, pointer: false, copy_kernel: crate::gpu::forward::is_copy_hash(p.code_hash),
                            listed: super::snap_prog(p.code_hash),
                        }),
                        copy_snap: config.copy_snap, data_snapshots: config.data_snapshots,
                        spike_snap: 0, const_snap: 0,
                        placed_in_mirror: place.is_ok(), tiny_ok: !written && size > 0 && size <= super::TINY_SNAP_BYTES,
                    });
                    match candidate {
                        snapshot::Decision::Snapshot => return Err(w::Reason::Copy),
                        snapshot::Decision::Unknown("no_placement") => {}
                        snapshot::Decision::Unknown(name) => return Err(w::Reason::snapshot(name)),
                        snapshot::Decision::Mirror => {}
                    }
                    let (buffer, offset, avail) = place?.binding;
                    let aligned = offset & !127;
                    let bias = offset - aligned;
                    let mut range = (bias + size).next_multiple_of(4).min(bias + avail);
                    if found.tr.spec.hw_bounds && i < 64 && found.tr.out.unchecked_res & (1u64 << i) != 0 {
                        range = range.min((bias & !3) + size.next_multiple_of(4));
                    }
                    Ok(w::Handle([buffer.as_raw(), aligned, range]))
                }
                Resolved::Image(t) => {
                    use rdna::translate::{ImageDim, ResSpec};
                    let reinterpreted = match found.tr.spec.resources.get(i) {
                        Some(ResSpec::Image { dim: ImageDim::D2Array, .. }) => t.ty == 9,
                        Some(ResSpec::Image { dim: ImageDim::D2, .. }) => t.ty == 13,
                        _ => false,
                    };
                    if !super::d3or2d_bound(&found.tr.spec, binding.kind, i, t)
                        || reinterpreted || crate::gpu::images::vk_format(t.format) == Some(vk::Format::R8_UINT)
                    {
                        return Err(w::Reason::ImageShape);
                    }
                    let (view, image) = crate::gpu::images::view_try(t, config.frame, config.scrubbing)
                        .map_err(|_| w::Reason::Views)?.ok_or(w::Reason::ImageMiss)?;
                    if w::is_depth_image(image.as_raw()) { return Err(w::Reason::TargetSampled); }
                    Ok(w::Handle([view.as_raw(), 0, 0]))
                }
                Resolved::Sampler(raw) => {
                    let compare = matches!(binding.kind, BindingKind::CompareSampler(_));
                    let sampler = crate::gpu::images::sampler_try_with_extra(*raw, compare, config.sampler_extra)
                        .map_err(|_| w::Reason::Images)?.ok_or(w::Reason::SamplerMiss)?;
                    Ok(w::Handle([sampler.as_raw(), 0, 0]))
                }
                _ => Err(w::Reason::NoPlan),
            });
        }
    }

    pub(super) fn w_stage_compare(&self, p: &Prepared, bound: &Bound) {
        self.w_sync_batch();
        for binding in &p.found.tr.out.bindings {
            let Some(i) = binding.kind_resource() else { continue; };
            let Some(resource) = p.found.resources.get(i) else { continue; };
            let Some(key) = w_key(p, i, binding.kind, resource) else { continue; };
            let actual = if key.kind == w::VSHARP {
                bound.bufs.iter().find(|(n, _)| *n == binding.binding)
                    .map(|(_, info)| w::Handle([info.buffer.as_raw(), info.offset, info.range]))
            } else {
                bound.imgs.iter().find(|(n, ty, _)| {
                    *n == binding.binding && if key.kind == w::TSHARP { *ty == vk::DescriptorType::SAMPLED_IMAGE }
                    else { *ty == vk::DescriptorType::SAMPLER }
                }).map(|(_, _, info)| if key.kind == w::TSHARP { w::Handle([info.image_view.as_raw(), 0, 0]) }
                    else { w::Handle([info.sampler.as_raw(), 0, 0]) })
            };
            w::compare_unit(key, actual);
        }
    }

    pub(super) fn w_old_copy(p: &Prepared, i: usize, kind: BindingKind, resource: &Resolved) {
        if crate::gpu::native_pass::packet::w_epoch() != 0 && w::stage_armed() {
            w::end_old_stage();
            if let Some(key) = w_key(p, i, kind, resource) { w::old_snapshot(key); }
            w::begin_old_stage();
        }
    }

    pub(in crate::gpu) fn w_config(&self, config: PlaceConfig) -> Result<(), Refusal> { config.check(self.rec2) }

    pub(super) fn w_sync_batch(&self) { w::batch(self.batch_count, self.recording); }

    pub(in crate::gpu) fn w_batch(&self) -> u64 { self.batch_count }

    pub(in crate::gpu) fn w_batch_open(&self) -> bool { self.placement_batch_open() }

    pub(in crate::gpu) fn w_begin(&mut self) -> Result<bool, crate::gpu::native_pass::rres_w::Reason> {
        use crate::gpu::native_pass::rres_w::Reason;
        if self.recording { return Ok(false); }
        // Old begin may grow the slot vector, wait for release, apply parked
        // work, or take defer::FREE's blocking lock. Only move a ready begin.
        let deferred_lists = crate::gpu::vk::defer::wanted(if self.deferred { 4 } else { 1 });
        let Some(slot) = self.slots.get(self.cur) else { return Err(Reason::BeginBusy); };
        let trims = |capacity: u64, want: u64| capacity != 0 && (capacity < want || capacity > 2 * want);
        if self.stopped || self.held || self.past || self.rec2 || self.compute_cp || self.parked != 0
            || deferred_lists || slot.seq != 0 || super::profiling()
            || trims(slot.shadow_cap, self.seg_want[0])
            || (self.pre_used == 0 && trims(slot.pre_cap, self.seg_want[1]))
        {
            return Err(Reason::BeginBusy);
        }
        // Keep the defer choice just checked even if its tune changes during begin.
        self.begin_with_ready_slot::<true>();
        if self.placement_batch_open() { Ok(true) } else { Err(Reason::Batch) }
    }

    fn placement_batch_open(&self) -> bool {
        self.recording && !self.stopped && self.open_gen.load(Relaxed) != u64::MAX
    }

    pub(in crate::gpu) fn begin_place_try(&self, config: PlaceConfig) -> Result<PlacementWalk, Refusal> {
        config.check(self.rec2)?;
        if !self.placement_batch_open() {
            return Err(Refusal::Batch);
        }
        if mem::repaged_pending() {
            return Err(Refusal::Busy("repaged"));
        }
        Ok(PlacementWalk {
            config,
            batch: self.batch_count,
            map_gen: mem::MAP_GEN.load(Acquire),
            executor: self.race_id,
            serial: PLACE_SERIAL.fetch_add(1, Relaxed).max(1),
            _thread: std::marker::PhantomData,
        })
    }

    /// The owner calls this for each distinct placement. All answers are dry.
    pub(in crate::gpu) fn place_try(&self, walk: &PlacementWalk, kind: PlacementKind, base: u64, size: u64) -> Result<Placement, Refusal> {
        if self.batch_count != walk.batch || !self.placement_batch_open() {
            return Err(Refusal::Batch);
        }
        check_walk_executor(walk.executor, self.race_id)?;
        if mem::MAP_GEN.load(Acquire) != walk.map_gen {
            return Err(Refusal::MapMoved);
        }
        let index = matches!(kind, PlacementKind::Index);
        match kind {
            PlacementKind::Vertex { written: true, .. } => return Err(Refusal::BufferPlace("written")),
            PlacementKind::Vertex { sized: false, .. } => return Err(Refusal::BufferPlace("unsized")),
            _ => {}
        }
        if size == 0 || base.checked_add(size).is_none() {
            return Err(Refusal::BufferPlace("size"));
        }
        if !fe2::in_span(base, size) {
            return Err(Refusal::BufferPlace("span"));
        }
        match CP_WRITES.latest_try(&[(base, size)]) {
            Err(()) => return Err(Refusal::Busy("write_log")),
            Ok(Some(_)) if index => return Err(Refusal::IndexCpw),
            Ok(Some(_)) => return Err(Refusal::BufferCpw),
            Ok(None) => {}
        }
        if self.cpw_overlaps(base, size) {
            return Err(Refusal::BufferPlace("cpw"));
        }

        let ep = precache::epoch() as u32;
        let want = self.fe2_want(ep);
        let config = walk.config;
        if config.slot_rep == 2 && config.rep_allowed && !self.past_grow && self.rec_up == 0 {
            // place_binding sets late_ok for V#; place_index leaves it clear.
            let stamp = RepStamp {
                batch: self.batch_count, ep, want, map_gen: walk.map_gen, seq: self.slot_rep_gen,
                tune_gen: tune::generation(), flip: crate::gpu::frame_now() as u32,
                flags: self.held as u32 | (self.past as u32) << 1
                    | ((!index) as u32) << 3 | (self.deferred as u32) << 4 | (self.compute_cp as u32) << 5,
            };
            if index {
                if let Some(e) = self.ix_rep.filter(|e| {
                    base >= e.lo && base + size <= e.end.min(e.hi) && e.gens.is_some()
                        && config.lane && e.stamp == stamp && e.gens == memo_gens(e.lo, e.end - e.lo)
                }) {
                    return Ok(Placement { binding: (e.buf, base - MIRROR_BASE, e.hi - base), want, update: Update::Memo, walk: walk.serial });
                }
            } else if !self.slot_rep_tab.is_empty() {
                let PlacementKind::Vertex { slot: Some(key), .. } = kind else {
                    return Err(Refusal::BufferPlace("slot_rep"));
                };
                let i = ((key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize % SLOT_REP_SLOTS;
                let e = self.slot_rep_tab[i];
                if e.kind != 0 && e.key == key && e.base == base && e.size == size && !e.written
                    && e.stamp == stamp && e.gens == memo_gens(base, size)
                {
                    return Ok(Placement { binding: e.result, want, update: Update::Memo, walk: walk.serial });
                }
            }
        }

        let late_miss = if index {
            "memo_miss"
        } else {
            match self.late_answer_try(walk, base, size, want) {
                Ok(answer) => return Ok(answer),
                Err(reason) => reason,
            }
        };
        if self.past_grow || !config.memo_allowed {
            return Err(Refusal::BufferPlace(late_miss));
        }
        let set = place_memo_set(base, size, false);
        if let Some(i) = self.place_memo_way(set, base, size, false) {
            let m = self.place_memo[i];
            if m.batch == walk.batch && m.ep == ep && m.want == want && m.map_gen == walk.map_gen
                && (m.gens.is_none() || m.gens == memo_gens(base, size))
            {
                return Ok(Placement { binding: m.result, want, update: Update::Memo, walk: walk.serial });
            }
        }
        if config.page_allowed && let Ok((lo, hi)) = pages(base, size) {
            let key = (walk.batch, ep, want, walk.map_gen);
            if self.pm_key == key && (lo..hi).step_by(PAGE as usize).all(|p| {
                let entry = self.page_memo[(p / PAGE) as usize & (PAGE_MEMO_SLOTS - 1)];
                entry.stamp == self.pm_gen && entry.page & !1 == p && entry.wgen == fe2::word_gen(p)
            }) && let Some((buffer, _)) = resident::mirror_buffer() {
                return Ok(Placement { binding: (buffer, base - MIRROR_BASE, hi - base), want, update: Update::Memo, walk: walk.serial });
            }
            if let Ok((range, binding)) = readable_backing(config.r2, base, size)
                && fe2::quick_fine(lo, hi, want)
            {
                return Ok(Placement { binding, want, update: Update::Lean(range), walk: walk.serial });
            }
        }
        Err(Refusal::BufferPlace(late_miss))
    }

    fn late_answer_try(&self, walk: &PlacementWalk, base: u64, size: u64, want: u32) -> Result<Placement, &'static str> {
        if !walk.config.late_allowed || self.past_grow || self.held || self.past || self.rec_up != 0 {
            return Err("exec");
        }
        let (range, binding) = readable_backing(walk.config.r2, base, size)?;
        if !self.late.is_empty() && self.late_map_gen != walk.map_gen {
            return Err("map");
        }
        Ok(Placement { binding, want, update: Update::Late(range), walk: walk.serial })
    }

    pub(in crate::gpu) fn check_late_room(&self, answers: &[Placement]) -> Result<(), Refusal> {
        check_late_room(&self.late, answers)
    }

    /// Run the owner's disposition CAS between validation and the old writes.
    /// The callback performs only the CAS. All guest map publishers hold MEM,
    /// so MAP_GEN cannot move between its recheck and that CAS. Backing bits
    /// likewise stay fixed under the mirror's backing guard.
    pub(in crate::gpu) fn commit(&mut self, walk: &PlacementWalk, answers: &[Placement], claim: impl FnOnce() -> bool) -> Result<bool, Refusal> {
        if self.batch_count != walk.batch || !self.placement_batch_open() {
            return Err(Refusal::Batch);
        }
        check_walk_executor(walk.executor, self.race_id)?;
        check_answers(walk.serial, answers)?;
        self.check_late_room(answers)?;
        let _mapping = mem::MEM.try_lock().ok_or(Refusal::Busy("mapping"))?;
        check_commit_map(walk.map_gen, mem::MAP_GEN.load(Acquire), self.late.first().map(|_| self.late_map_gen))?;
        if mem::repaged_pending() {
            return Err(Refusal::Busy("repaged"));
        }
        resident::with_backing_try(|| {
            for answer in answers {
                if let Update::Late((lo, hi)) | Update::Lean((lo, hi)) = answer.update
                    && !resident::backed_try(lo, hi - lo)
                {
                    return Err(Refusal::BufferPlace("backed"));
                }
            }
            if !claim() {
                return Ok(false);
            }
            for answer in answers {
                if let Update::Late((lo, hi)) | Update::Lean((lo, hi)) = answer.update {
                    // Match the old hook's residency stamp while backing is retained.
                    resident::backed_now(lo, hi - lo);
                }
                apply(answer, &mut self.late, &mut self.late_seen, &mut self.late_map_gen, &mut self.fe2_min_want, walk.map_gen);
            }
            Ok(true)
        }).ok_or(Refusal::Busy("backing"))?
    }
}

impl Exec {
    fn recording_state(&self) -> Recording {
        Recording {
            executor: self.race_id, batch: self.batch_count, open: self.placement_batch_open(),
            open_gen: self.open_gen.load(Relaxed), map_gen: mem::MAP_GEN.load(Acquire),
            pin_token: self.backing_pin.token(), room_batch_ends: 0,
        }
    }

    /// Claims `stamp` for the whole pass, through the commit's guards (executor, batch, MEM,
    /// MAP_GEN, the mirror's backing) and, under them, the stamp's mapping epoch and image owner.
    /// `claim` is the owner's disposition CAS. Ok(None): the CAS was lost, nothing is held. The
    /// hold ends at pass end (`BackingHold::recheck`).
    pub(in crate::gpu) fn claim_backing(&mut self, walk: &PlacementWalk, stamp: &BackingStamp, claim: impl FnOnce() -> bool) -> Result<Option<BackingHold>, BackingRefusal> {
        if !images::backing_armed() {
            return Err(BackingRefusal::Unarmed);
        }
        let mut failed = None;
        let claimed = self.commit(walk, &[], || {
            if let Err(why) = check_backing_epoch(stamp.mapping_epoch, mem::MAP_GEN.load(Acquire)).and_then(|()| images::backing_check_try(stamp)) {
                failed = Some(why);
                return false;
            }
            claim()
        })?;
        if let Some(why) = failed {
            return Err(why);
        }
        // (The epoch the commit just proved current, held under MEM.)
        if !claimed {
            return Ok(None);
        }
        // (Armed here only: `claim_backing` refused `backing_unarmed` first, so off the pin stays None.)
        let now = Recording { map_gen: stamp.mapping_epoch, pin_token: PIN_TOKENS.fetch_add(1, Relaxed), ..self.recording_state() };
        let hold = BackingHold::new(*stamp, now);
        self.backing_pin.set(hold.pin.clone());
        Ok(Some(hold))
    }

    /// Hands the finished native depth image (`finish_native_depth`) to the old core's image cache.
    /// Under the mapping lock the hold's executor part is rechecked and the executor's own pending
    /// state is checked; then the cache checks and publishes in one step (`Images::publish_native_depth`).
    /// Every check precedes every change; a refusal changes nothing the old core reads. Off (not
    /// armed at boot): refuses before any lock or lookup.
    pub(in crate::gpu) fn publish_native_depth(&self, rec: &PassRecord, done: &FinishedDepth) -> Result<(), HandbackRefusal> {
        let out = self.publish_native_depth_inner(rec, done);
        // (The pass ends here, accepted or refused: its pin lets go.)
        rec.hold.end();
        out
    }

    fn publish_native_depth_inner(&self, rec: &PassRecord, done: &FinishedDepth) -> Result<(), HandbackRefusal> {
        if !images::backing_armed() {
            return Err(BackingRefusal::Unarmed.into());
        }
        let _mapping = mem::MEM.try_lock().ok_or(BackingRefusal::Busy)?;
        rec.hold.recheck_with(self.recording_state())?;
        // (The suffix is in the batch that is recording now: one that ended since `finish_native_depth`
        // may already be submitted, and a refusal after that could not be undone.)
        if self.batch_count != done.batch {
            return Err(HandbackRefusal::HandbackCommitUnproved);
        }
        handback::exec_order(self, rec)?;
        images::publish_native_depth_try(rec, done)
    }
}

fn w_key(p: &Prepared, i: usize, binding: BindingKind, resource: &Resolved) -> Option<w::Key> {
    let mut words = [0; 8];
    let (kind, variant) = match (binding, resource) {
        (BindingKind::Buffer(_), Resolved::Buffer(v)) => {
            words[..4].copy_from_slice(&v.raw);
            (w::VSHARP, 0)
        }
        (BindingKind::Image(_) | BindingKind::ImageAlt(_), Resolved::Image(t)) => {
            words = t.raw;
            (w::TSHARP, u32::from(matches!(binding, BindingKind::ImageAlt(_))) |
                (u32::from(super::d3or2d_bound(&p.found.tr.spec, binding, i, t)) << 1))
        }
        (BindingKind::Sampler(_) | BindingKind::CompareSampler(_), Resolved::Sampler(raw)) => {
            words[..4].copy_from_slice(raw);
            (w::SSHARP, u32::from(matches!(binding, BindingKind::CompareSampler(_))))
        }
        _ => return None,
    };
    Some(w::Key { kind, program: p.code_hash, slot: std::sync::Arc::as_ptr(&p.found.tr) as usize ^ (i << 48), variant, words })
}

fn pages(base: u64, size: u64) -> Result<Range, &'static str> {
    let lo = base & !(PAGE - 1);
    let hi = (base + size).next_multiple_of(PAGE);
    if hi - lo > PAGE_MEMO_RANGE * PAGE {
        return Err("size");
    }
    Ok((lo, hi))
}

fn readable_backing(r2: bool, base: u64, size: u64) -> Result<(Range, Binding), &'static str> {
    let (lo, hi) = pages(base, size)?;
    let end = base + size;
    // The same grid answer as rg_readable with the blocking diagnostic off.
    if !r2 || (end - 1) >> 16 > (base >> 16) + 64 || mem::rg_table(base, end) != Some(true) {
        return Err("read");
    }
    let (buffer, _) = resident::mirror_buffer().ok_or("backed")?;
    if !resident::backed_try(lo, hi - lo) {
        return Err("backed");
    }
    Ok(((lo, hi), (buffer, base - MIRROR_BASE, hi - base)))
}

fn check_late_room(late: &Vec<Range>, answers: &[Placement]) -> Result<(), Refusal> {
    let pending = answers.iter().filter(|a| matches!(a.update, Update::Late(_))).count();
    if pending > late.capacity() - late.len() {
        return Err(Refusal::LateRoom);
    }
    Ok(())
}

fn check_commit_map(expected: u64, current: u64, late_map: Option<u64>) -> Result<(), Refusal> {
    if current != expected || late_map.is_some_and(|generation| generation != expected) {
        return Err(Refusal::MapMoved);
    }
    Ok(())
}

fn apply(answer: &Placement, late: &mut Vec<Range>, seen: &mut [Range; 64], late_map_gen: &mut u64, min_want: &mut u32, map_gen: u64) {
    if let Update::Late(range) = answer.update {
        late_append(late, seen, late_map_gen, range, || map_gen);
    }
    *min_want = (*min_want).min(answer.want);
}

fn late_slot((lo, hi): Range) -> usize {
    (((lo >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (hi >> 12).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)) >> 58) as usize
}

pub(super) fn late_append(late: &mut Vec<Range>, seen: &mut [Range; 64], late_map_gen: &mut u64, range: Range, map_gen: impl FnOnce() -> u64) -> bool {
    let slot = late_slot(range);
    if seen[slot] == range {
        return false;
    }
    seen[slot] = range;
    if late.is_empty() {
        *late_map_gen = map_gen();
    }
    late.push(range);
    true
}

/// Each interval carries the index of its first range in the sorted list.
pub(super) fn late_intervals(late: &[Range]) -> Vec<(u64, u64, usize)> {
    let mut intervals: Vec<(u64, u64, usize)> = Vec::with_capacity(late.len().min(64));
    for (i, &(a, b)) in late.iter().enumerate() {
        match intervals.last_mut() {
            Some(l) if a <= l.1 && b.max(l.1) - l.0 <= 256 * PAGE => l.1 = l.1.max(b),
            _ => intervals.push((a, b, i)),
        }
    }
    intervals
}
