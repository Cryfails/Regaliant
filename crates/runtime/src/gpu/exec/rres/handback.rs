//! The proved whole-pass record a native depth pass hands back (RRES-HANDBACK-API), the refusals
//! that name every fact it lacks, and the pure decisions `Exec::finish_native_depth` (draw.rs) and
//! `Images::publish_native_depth` (images.rs) take from it. Every unknown refuses by name: nothing
//! is guessed from recency, equal bytes or a helper's success return. Armed boot only (the claim
//! it rests on, `claim_backing`, refuses `backing_unarmed` otherwise); off, nothing here runs.
//!
//! (a), the producer of `PassRecord`, is C2-W's and does not exist yet: records are built only by
//! the tests' fixture. The decisions are pure so tests cover them without a device or an executor.
//! native: (b) is native pass completion; (c) is the compatibility boundary. Not yet checked.
use ash::vk;

use super::{BACKING_PIN_BATCHES, BackingHold, BackingRefusal, Exec, Recording, StampChecked};
use crate::gpu::images::{self, ImageKey, Plane, ProvenTarget};

/// A fact (a) read from the game's own packets and state, an explicit proved absence, or a fact
/// it could not prove (and why).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Proved<T> {
    Yes(T),
    Absent,
    Unproved(&'static str),
}

impl<T> Proved<T> {
    fn yes(&self) -> Option<&T> {
        match self {
            Self::Yes(v) => Some(v),
            _ => None,
        }
    }
}

/// The position of a draw as the executor keeps it (`Exec::last_draw_end`): the batch and the
/// command-buffer use count at its end. Later is greater.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gpu) struct DrawPos {
    pub batch: u64,
    pub uses: u64,
}

/// One fill of fast-clear metadata the capture saw: the range and the word it stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct FillPos {
    pub base: u64,
    pub len: u64,
    pub word: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct GuestRange {
    pub base: u64,
    pub len: u64,
}

/// A resolve or copy the pass owes (its destination). Not handled here: any such pass refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct ResolveTarget {
    pub key: ImageKey,
}

/// The raw game clear words: [depth, stencil] (DB_DEPTH_CLEAR, DB_STENCIL_CLEAR).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct ClearValue(pub [u32; 2]);

/// What the pass does to one aspect, in game order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct AspectOps {
    /// Chosen at rendering BEGIN from proved prior contents.
    pub load: vk::AttachmentLoadOp,
    pub store: vk::AttachmentStoreOp,
    /// A draw or clear in the pass proved to write this aspect.
    pub written: bool,
    /// Untouched pixels hold proved valid contents (Absent: proved none are untouched).
    pub preserved_input: Proved<()>,
}

/// The setup clear as C2-W's capture saw it (never read off the clear helper's return: it can
/// succeed after a partial fill).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct ClearCapture {
    pub pass_id: u64,
    /// Every fill position the capture saw, in order.
    pub fills: Vec<FillPos>,
    /// The fills cover the whole cleared range (no partial fill).
    pub complete: bool,
    pub value: ClearValue,
    pub aspects: vk::ImageAspectFlags,
    pub layers: std::ops::Range<u32>,
    /// The image key the clear targeted.
    pub owner_key: ImageKey,
}

/// HTILE (metadata) at the relevant bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct HtileState {
    pub base: u64,
    pub owner: ImageKey,
    pub clear_words: [u32; 2],
    pub bind_frame: u64,
}

/// The first later reader or writer of an aspect. `queue` is the executor's queue class
/// (`queue_class`); `submit_after`: this consumer's queue is proved to submit after the pass's batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Consumer {
    pub aspect: vk::ImageAspectFlags,
    pub queue: u32,
    pub pos: DrawPos,
    pub writes: bool,
    pub submit_after: Proved<()>,
}

/// The proved whole-pass record (a) hands (b) and (c). Not Clone: it holds the backing claim.
pub(in crate::gpu) struct PassRecord {
    /// The stamp claimed at pass begin (`claim_backing`).
    pub hold: BackingHold,
    pub target: ProvenTarget,

    pub area: Proved<vk::Rect2D>,
    pub layers: Proved<std::ops::Range<u32>>,
    pub samples: Proved<vk::SampleCountFlags>,
    /// Absent: proved no resolve or copy is owed.
    pub resolve: Proved<ResolveTarget>,

    pub depth: Proved<AspectOps>,
    /// Absent: no stencil plane.
    pub stencil: Proved<AspectOps>,

    pub setup_clear: Proved<ClearCapture>,
    /// Absent: proved no HTILE.
    pub htile: Proved<HtileState>,

    pub last_draw: Proved<DrawPos>,
    /// Absent: no later reader or writer.
    pub consumers: Proved<Vec<Consumer>>,

    /// The write_gen of the storage-view depth feed the pass consumed (Absent: none).
    pub feed_gen: Proved<u64>,
    /// Absent: proved image-only; a listed write is not accounted here.
    pub guest_writes: Proved<Vec<GuestRange>>,
}

/// What `finish_native_depth` established, for `publish_native_depth` and the caller: the batch the
/// pass's suffix is in (the batch recording at the close, the claim batch or a later one within the
/// cap), the layout it left, the one barrier it recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct FinishedDepth {
    pub batch: u64,
    pub key: ImageKey,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub layout: vk::ImageLayout,
    /// The effective barriers recorded after the pass: one.
    pub barriers: u32,
    pub pass_id: Option<u64>,
    pub last_draw: DrawPos,
    /// The queue classes whose consumers carry a proved submission dependency on `batch`.
    pub cross_queue: Vec<u32>,
}

/// The depth attachment's layout in this recorder: `begin_rendering` binds every depth attachment
/// in GENERAL, and nothing else transitions it, so it is known while that rendering is open.
pub(in crate::gpu) const RECORDER_DEPTH_LAYOUT: vk::ImageLayout = vk::ImageLayout::GENERAL;

pub(in crate::gpu) const QUEUE_GRAPHICS: u32 = 0;

/// The class of an executor's queue, as `Exec::barrier` counts it.
pub(in crate::gpu) fn queue_class(deferred: bool, acb50: bool, compute_cp: bool) -> u32 {
    if deferred { 3 } else if acb50 { 2 } else if compute_cp { 1 } else { QUEUE_GRAPHICS }
}

/// Why a hand-back refused (`name()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum HandbackRefusal {
    /// The backing stamp, claim or hold refused (its own names).
    Backing(BackingRefusal),
    /// (a)'s reader names, passed through unchanged.
    Reader(ReaderRefusal),
    /// A published pixel outcome depends on an unproved input.
    DepthContentsUnproved,
    /// The recorder's actual layout for the claimed subresources is unknown.
    DepthLayoutUnknown,
    /// A consumer on another queue has no proven submission dependency.
    ConsumerQueueUnordered,
    /// A competing exact alias, an unordered first upload, or a lookup that would not select
    /// the claimed image.
    DepthOwnerUnproved,
    /// HTILE presence, base, owner or clear words unproved.
    HtileStateUnproved,
    /// Pending clears or overwrites under another key, in the executor or adopted, cannot be
    /// ordered against the pass.
    DepthOverwriteOrderUnproved,
    /// A storage-view depth feed's write_gen is not the one the pass consumed.
    DepthFeedOrderUnproved,
    /// Guest-byte writes neither proved absent nor fully accounted.
    GuestWritebackUnproved,
    /// Acceptance could expose partial work.
    HandbackCommitUnproved,
    /// The setup clear's capture is not complete (a partial fill).
    SetupClearPartial,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum ReaderRefusal {
    EffectiveAttachmentsUnread,
    ReachingOrderedClearEvents,
    RenderingBoundaryAndLoadStoreOrder,
}

impl HandbackRefusal {
    pub(in crate::gpu) const fn name(self) -> &'static str {
        match self {
            Self::Backing(why) => why.name(),
            Self::Reader(ReaderRefusal::EffectiveAttachmentsUnread) => "effective_attachments_unread",
            Self::Reader(ReaderRefusal::ReachingOrderedClearEvents) => "reaching_ordered_clear_events",
            Self::Reader(ReaderRefusal::RenderingBoundaryAndLoadStoreOrder) => "rendering_boundary_and_load_store_order",
            Self::DepthContentsUnproved => "depth_contents_unproved",
            Self::DepthLayoutUnknown => "depth_layout_unknown",
            Self::ConsumerQueueUnordered => "consumer_queue_unordered",
            Self::DepthOwnerUnproved => "depth_owner_unproved",
            Self::HtileStateUnproved => "htile_state_unproved",
            Self::DepthOverwriteOrderUnproved => "depth_overwrite_order_unproved",
            Self::DepthFeedOrderUnproved => "depth_feed_order_unproved",
            Self::GuestWritebackUnproved => "guest_writeback_unproved",
            Self::HandbackCommitUnproved => "handback_commit_unproved",
            Self::SetupClearPartial => "setup_clear_partial",
        }
    }
}

impl std::fmt::Display for HandbackRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl From<BackingRefusal> for HandbackRefusal {
    fn from(why: BackingRefusal) -> Self {
        match why {
            // (The mid-pass submit's refusal is this module's own name, not a second one.)
            BackingRefusal::CommitUnproved => Self::HandbackCommitUnproved,
            why => Self::Backing(why),
        }
    }
}

use HandbackRefusal as R;

/// What a record that passed `check_record` asks of the cache.
pub(in crate::gpu) struct Shape<'a> {
    pub htile: Option<&'a HtileState>,
    pub stencil_base: Option<u64>,
    pub capture: Option<&'a ClearCapture>,
    /// The feed write_gen the pass consumed.
    pub feed: Option<u64>,
}

/// The mip's extent.
fn extent_of(target: &ProvenTarget) -> (u32, u32) {
    let key = target.key;
    (key.width.checked_shr(target.mip).unwrap_or(0).max(1), key.height.checked_shr(target.mip).unwrap_or(0).max(1))
}

fn check_aspect(ops: &AspectOps, whole: bool) -> Result<(), R> {
    // (A store that discards, or a load that does not keep or clear, leaves pixels nobody proved.)
    if ops.store != vk::AttachmentStoreOp::STORE {
        return Err(R::DepthContentsUnproved);
    }
    if ops.load != vk::AttachmentLoadOp::LOAD && ops.load != vk::AttachmentLoadOp::CLEAR {
        return Err(R::DepthContentsUnproved);
    }
    let cleared_whole = whole && ops.load == vk::AttachmentLoadOp::CLEAR;
    match ops.preserved_input {
        Proved::Yes(()) => Ok(()),
        Proved::Absent if cleared_whole => Ok(()),
        _ => Err(R::DepthContentsUnproved),
    }
}

/// The record's own shape, with no cache or executor state: every field proved, consistent with
/// the claimed target, the setup clear complete, the guest bytes accounted. `last_draw` and
/// `consumers` are `finish`'s.
pub(in crate::gpu) fn check_record(rec: &PassRecord) -> Result<Shape<'_>, R> {
    let target = &rec.target;
    let key = target.key;
    let planes = target.planes.ok_or(R::DepthContentsUnproved)?;
    let (w, h) = extent_of(target);

    // Contents: every input of the published pixels.
    let area = rec.area.yes().ok_or(R::DepthContentsUnproved)?;
    let (ox, oy) = (i64::from(area.offset.x), i64::from(area.offset.y));
    let (aw, ah) = (i64::from(area.extent.width), i64::from(area.extent.height));
    if ox < 0 || oy < 0 || aw == 0 || ah == 0 || ox + aw > i64::from(w) || oy + ah > i64::from(h) {
        return Err(R::DepthContentsUnproved);
    }
    let layers = rec.layers.yes().ok_or(R::DepthContentsUnproved)?;
    let Some(next) = target.layer.checked_add(1) else { return Err(R::DepthContentsUnproved) };
    if *layers != (target.layer..next) {
        return Err(R::DepthContentsUnproved);
    }
    if *rec.samples.yes().ok_or(R::DepthContentsUnproved)? != vk::SampleCountFlags::TYPE_1 {
        return Err(R::DepthContentsUnproved);
    }
    // (A resolve or copy owed is work this hand-back does not do.)
    if !matches!(rec.resolve, Proved::Absent) {
        return Err(R::DepthContentsUnproved);
    }
    let whole = (ox, oy) == (0, 0) && (aw, ah) == (i64::from(w), i64::from(h)) && key.layers == 1 && key.levels == 1 && !key.ty3d;
    check_aspect(rec.depth.yes().ok_or(R::DepthContentsUnproved)?, whole)?;
    let stencil_base = match (&rec.stencil, planes.stencil) {
        (Proved::Yes(ops), Plane::Range { base, len }) if len != 0 && images::has_stencil(key.format) => {
            check_aspect(ops, whole)?;
            Some(base)
        }
        (Proved::Absent, Plane::Absent) => None,
        _ => return Err(R::DepthContentsUnproved),
    };

    // HTILE.
    let htile = match (&rec.htile, planes.htile) {
        (Proved::Yes(h), Plane::Range { base, len }) if h.base == base && base != 0 && len != 0 && h.owner == key => Some(h),
        (Proved::Absent, Plane::Absent) => None,
        _ => return Err(R::HtileStateUnproved),
    };

    // The setup clear: its own capture, whole, of this image, reaching this HTILE.
    let capture = match &rec.setup_clear {
        Proved::Unproved(_) => return Err(R::DepthOverwriteOrderUnproved),
        Proved::Absent => None,
        Proved::Yes(c) => {
            if !c.complete || c.fills.is_empty() {
                return Err(R::SetupClearPartial);
            }
            if c.owner_key != key {
                return Err(R::DepthOverwriteOrderUnproved);
            }
            if c.aspects.is_empty() || !images::aspects(key.format).contains(c.aspects) || c.layers.is_empty() {
                return Err(R::DepthContentsUnproved);
            }
            // (A fast clear goes through HTILE: with none there is nothing it could have filled.)
            let (Some(h), Plane::Range { base, len }) = (htile, planes.htile) else { return Err(R::HtileStateUnproved) };
            if c.value.0 != h.clear_words {
                return Err(R::Reader(ReaderRefusal::ReachingOrderedClearEvents));
            }
            let inside = |f: &FillPos| f.len != 0 && f.base >= base && f.base.checked_add(f.len).is_some_and(|end| end <= base.saturating_add(len));
            if !c.fills.iter().all(inside) {
                return Err(R::Reader(ReaderRefusal::ReachingOrderedClearEvents));
            }
            Some(c)
        }
    };

    // Storage-view depth feeds and guest bytes: only what the pass consumed or wrote is accounted.
    let feed = match &rec.feed_gen {
        Proved::Unproved(_) => return Err(R::DepthFeedOrderUnproved),
        Proved::Absent => None,
        Proved::Yes(g) => Some(*g),
    };
    match &rec.guest_writes {
        Proved::Absent => {}
        Proved::Yes(writes) if writes.is_empty() => {}
        // (No path here routes a buffer write through the pending ranges and the mirror's write-back.)
        _ => return Err(R::GuestWritebackUnproved),
    }
    Ok(Shape { htile, stencil_base, capture, feed })
}

/// Whether the pending fast clear `entry` of the claimed image is the one `capture` made, as
/// `Images::pending_clears` holds it: its metadata is the HTILE, its value the last fill's, no
/// kept value, and its layers the capture's.
pub(in crate::gpu) fn clear_matches(
    capture: &ClearCapture, htile: &HtileState, entry: &images::PendingClear, image_layers: u32,
) -> bool {
    let (meta, known, kept, layers) = *entry;
    let Some(last) = capture.fills.last() else { return false };
    let mask = |range: &std::ops::Range<u32>| -> u128 {
        range.clone().filter(|&l| l < 128).fold(0u128, |m, l| m | 1u128 << l)
    };
    let whole = capture.layers.start == 0 && capture.layers.end >= image_layers;
    // (`PendingClear`'s layers: 0 is the whole image.)
    let layers_match = if whole { layers == 0 } else { layers == mask(&capture.layers) };
    meta == htile.base && known == Some(last.word) && kept.is_none() && layers_match
}

/// Facts about the window between the bind and the close that only the CP walk and the guest seal
/// can show (the lead's, from the packets), each a `Proved<()>` of something that must NOT have
/// happened: `Absent` is the proof it did not, `Yes(())` that it did, `Unproved` that it is not known.
/// Anything but `Absent` refuses `handback_commit_unproved`: the window's batches hold no native
/// command of the pass, so only these can make accepting it expose partial work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Window {
    /// A batch ended inside the window and is not proved a room or boundary batch end (one that
    /// recorded nothing of the pass).
    pub batch_end_unproved: Proved<()>,
    /// The closing executor is private (core2, held, past a run): its recording is not the CP's own.
    pub closing_private: Proved<()>,
    /// The seal shows a wait, signal or submission end inside the interval.
    pub seal_wait_signal_or_submit: Proved<()>,
    /// A mid-pass flush served a CPU label wait or a cross-queue wait on the pass.
    pub flush_serves_wait: Proved<()>,
}

impl Window {
    fn check(&self) -> Result<(), R> {
        for fact in [self.batch_end_unproved, self.closing_private, self.seal_wait_signal_or_submit, self.flush_serves_wait] {
            if fact != Proved::Absent {
                return Err(R::HandbackCommitUnproved);
            }
        }
        Ok(())
    }
}

/// The close, as `finish_native_depth` reads it: the executor's recording state at the close (the
/// batch recording then, Bk, where the pass's suffix is) and the suffix's own open instance (its
/// Begin view, area and last draw: tree A's return), never the old core's open rendering.
pub(in crate::gpu) struct Recorder {
    /// The executor, Bk (`recording.batch`), whether it is open, its open pass (id and batch count)
    /// and the "native pass room" batch ends still owed (counted toward the cap).
    pub recording: Recording,
    /// F1: the stamp's handles are compared below only with this proof.
    pub checked: StampChecked,
    pub queue: u32,
    /// A core2 recorder, a held or a past-run executor: its notes and layouts are its own.
    pub private_recorder: bool,
    /// The suffix's Begin depth attachment, in GENERAL (None: no instance was begun).
    pub depth: Option<RenderedDepth>,
    pub area: (u32, u32),
    /// The suffix's last draw: (Bk, uses at that draw).
    pub last_draw: DrawPos,
    pub window: Window,
    /// A diagnosis switch would leave out the pass-end barrier.
    pub drops_barrier: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct RenderedDepth {
    pub key: ImageKey,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub width: u32,
    pub height: u32,
}

/// Consumers on another queue: each needs a proved submission dependency. Returns their classes.
pub(in crate::gpu) fn check_consumers(own: u32, last: DrawPos, rec: &PassRecord) -> Result<Vec<u32>, R> {
    let list = match &rec.consumers {
        Proved::Absent => return Ok(Vec::new()),
        Proved::Unproved(_) => return Err(R::ConsumerQueueUnordered),
        Proved::Yes(list) => list,
    };
    let mut cross = Vec::new();
    for c in list {
        // (A consumer is a later one; one at or before the last draw is not ordered by anything here.)
        if c.aspect.is_empty() || c.pos <= last {
            return Err(R::ConsumerQueueUnordered);
        }
        if c.queue != own {
            if c.submit_after != Proved::Yes(()) {
                return Err(R::ConsumerQueueUnordered);
            }
            if !cross.contains(&c.queue) {
                cross.push(c.queue);
            }
        }
    }
    Ok(cross)
}

/// `finish_native_depth`'s decision, before it records anything: the suffix's instance is the
/// claimed image, view, mip, layer, area and last draw of the record, in the batch recording at the
/// close (the claim batch or a later one: same executor, live claim, within the cap, open, same
/// mapping, `BackingHold::recheck_with`), with the layout this recorder keeps; the window facts are
/// proved; every consumer is ordered.
pub(in crate::gpu) fn plan_finish(rec: &PassRecord, now: &Recorder) -> Result<FinishedDepth, R> {
    let shape = check_record(rec)?;
    let stamp = rec.hold.stamp();
    // (`now.checked`: the stamp's handles below mean the claimed image only after the close's
    // `backing_check_try`; the executor's batch is not compared, the claim's rule is.)
    let StampChecked(()) = now.checked;
    rec.hold.recheck_with(now.recording)?;
    now.window.check()?;
    // The layout is known only for the instance this recorder opened (always GENERAL).
    if now.private_recorder || now.queue != QUEUE_GRAPHICS {
        return Err(R::DepthLayoutUnknown);
    }
    let Some(depth) = now.depth else { return Err(R::DepthLayoutUnknown) };
    if depth.key != rec.target.key || depth.image != stamp.image || depth.view != stamp.view || stamp.key != rec.target.key {
        return Err(R::DepthLayoutUnknown);
    }
    let (w, h) = extent_of(&rec.target);
    let Some(area) = rec.area.yes() else { return Err(R::DepthContentsUnproved) };
    if (depth.width, depth.height) != (w, h)
        || (area.offset.x, area.offset.y) != (0, 0)
        || now.area != (area.extent.width, area.extent.height)
    {
        return Err(R::DepthContentsUnproved);
    }
    // (The old core's instance renders the whole area: a smaller proved area is another pass.)
    let Some(last) = rec.last_draw.yes().copied() else { return Err(R::DepthContentsUnproved) };
    // (The suffix is recorded in Bk, so its last draw is Bk's.)
    if last != now.last_draw || last.batch != now.recording.batch {
        return Err(R::DepthContentsUnproved);
    }
    let cross_queue = check_consumers(now.queue, last, rec)?;
    if now.drops_barrier {
        return Err(R::HandbackCommitUnproved);
    }
    Ok(FinishedDepth {
        batch: now.recording.batch,
        key: depth.key,
        image: depth.image,
        view: depth.view,
        layout: RECORDER_DEPTH_LAYOUT,
        barriers: 1,
        pass_id: shape.capture.map(|c| c.pass_id),
        last_draw: last,
        cross_queue,
    })
}

/// Whether `done` is the finish of `rec`'s own pass (`publish_native_depth`): in the claim batch or a
/// later one within the cap, its last draw in that batch.
pub(in crate::gpu) fn check_done(rec: &PassRecord, done: &FinishedDepth) -> Result<(), R> {
    let stamp = rec.hold.stamp();
    let last = rec.last_draw.yes().ok_or(R::DepthContentsUnproved)?;
    if done.batch < rec.hold.batch {
        return Err(BackingRefusal::PassSpansBatches.into());
    }
    if done.batch - rec.hold.batch >= BACKING_PIN_BATCHES {
        return Err(BackingRefusal::PassBatchesOverCap.into());
    }
    let pass_id = match &rec.setup_clear {
        Proved::Yes(c) => Some(c.pass_id),
        _ => None,
    };
    let same = done.last_draw.batch == done.batch
        && done.key == rec.target.key && done.key == stamp.key
        && done.image == stamp.image && done.view == stamp.view
        && done.layout == RECORDER_DEPTH_LAYOUT && done.barriers == 1
        && done.pass_id == pass_id
        && *last == done.last_draw;
    if same { Ok(()) } else { Err(R::HandbackCommitUnproved) }
}

/// An executor's own pending clears and overwrites that cannot be ordered against the pass.
pub(in crate::gpu) fn exec_order_decision(local: bool, alias: bool, overwrite: bool, private: bool) -> Result<(), R> {
    if private {
        return Err(R::HandbackCommitUnproved);
    }
    if local || alias || overwrite {
        return Err(R::DepthOverwriteOrderUnproved);
    }
    Ok(())
}

/// The executor's side of `publish_native_depth`'s checks (what its held or adopted state keeps
/// for the pass's image or metadata).
pub(in crate::gpu) fn exec_order(exec: &Exec, rec: &PassRecord) -> Result<(), R> {
    let key = rec.target.key;
    let meta = rec.htile.yes().map(|h| h.base).filter(|&m| m != 0);
    let held_kind = exec.held_run_keys.as_ref().and_then(|keys| keys.get(&key)).copied();
    let local = exec.held_clears.contains_key(&key)
        || exec.rec2_adopted.iter().any(|(k, _)| *k == key)
        || held_kind == Some(0);
    let alias = meta.is_some_and(|m| {
        exec.held_clears.iter().any(|(other, clear)| *other != key && clear.0 == m)
            || exec.rec2_adopted.iter().any(|(other, clear)| *other != key && clear.0 == m)
    });
    let overwrite = (exec.held || exec.rec2) && (exec.held_over.contains(&key) || held_kind.is_some_and(|kind| kind != 0));
    exec_order_decision(local, alias, overwrite, exec.rec2 || exec.held || exec.past)
}

#[cfg(test)]
pub(in crate::gpu) mod fixture {
    //! A fully proved record in place of (a), over `target`'s planes, and its finish.
    use super::*;
    use crate::gpu::images::BackingStamp;

    pub const BATCH: u64 = 7;
    pub const LAST: DrawPos = DrawPos { batch: BATCH, uses: 40 };

    /// The executor's recording state when the close is in `batch`: the fixture's executor and its open
    /// pass (id 1, opened in `BATCH`, so `batch - BATCH + 1` batches).
    pub fn recording(map_gen: u64, batch: u64) -> Recording {
        Recording { executor: 1, batch, open: true, open_gen: 3, map_gen, pass_id: Some(1), pass_batches: (batch.saturating_sub(BATCH) + 1) as u32, pass_gone: None, room_batch_ends: 0 }
    }

    /// Every window fact proved absent.
    pub fn clear_window() -> Window {
        Window {
            batch_end_unproved: Proved::Absent, closing_private: Proved::Absent,
            seal_wait_signal_or_submit: Proved::Absent, flush_serves_wait: Proved::Absent,
        }
    }

    pub fn hold(stamp: BackingStamp) -> BackingHold {
        BackingHold::new(stamp, recording(stamp.mapping_epoch, BATCH))
    }

    pub fn ops(load: vk::AttachmentLoadOp) -> AspectOps {
        AspectOps { load, store: vk::AttachmentStoreOp::STORE, written: true, preserved_input: Proved::Yes(()) }
    }

    /// Fully proved: the whole area, LOAD with proved prior contents, no clear, no feed, image-only.
    pub fn record(stamp: BackingStamp, target: ProvenTarget) -> PassRecord {
        let key = target.key;
        PassRecord {
            hold: hold(stamp),
            target,
            area: Proved::Yes(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: key.width >> target.mip, height: key.height >> target.mip },
            }),
            layers: Proved::Yes(target.layer..target.layer + 1),
            samples: Proved::Yes(vk::SampleCountFlags::TYPE_1),
            resolve: Proved::Absent,
            depth: Proved::Yes(ops(vk::AttachmentLoadOp::LOAD)),
            stencil: match target.planes.map(|p| p.stencil) {
                Some(Plane::Range { .. }) => Proved::Yes(ops(vk::AttachmentLoadOp::LOAD)),
                _ => Proved::Absent,
            },
            setup_clear: Proved::Absent,
            htile: match target.planes.map(|p| p.htile) {
                Some(Plane::Range { base, .. }) => Proved::Yes(HtileState { base, owner: key, clear_words: [0x3f80_0000, 0], bind_frame: 5 }),
                _ => Proved::Absent,
            },
            last_draw: Proved::Yes(LAST),
            consumers: Proved::Yes(vec![Consumer {
                aspect: vk::ImageAspectFlags::DEPTH, queue: QUEUE_GRAPHICS, pos: DrawPos { batch: BATCH, uses: 90 },
                writes: false, submit_after: Proved::Absent,
            }]),
            feed_gen: Proved::Absent,
            guest_writes: Proved::Absent,
        }
    }

    /// What `plan_finish` gives for `record`.
    pub fn finished(rec: &PassRecord) -> FinishedDepth {
        FinishedDepth {
            batch: rec.hold.batch,
            key: rec.target.key,
            image: rec.hold.stamp().image,
            view: rec.hold.stamp().view,
            layout: RECORDER_DEPTH_LAYOUT,
            barriers: 1,
            pass_id: match &rec.setup_clear { Proved::Yes(c) => Some(c.pass_id), _ => None },
            last_draw: LAST,
            cross_queue: Vec::new(),
        }
    }

    /// `rec` as a pass claimed in `BATCH` whose suffix closes in `batch`: its last draw and consumers are in that batch.
    pub fn close_in(rec: &mut PassRecord, batch: u64) {
        rec.last_draw = Proved::Yes(DrawPos { batch, uses: LAST.uses });
        rec.consumers = Proved::Yes(vec![Consumer {
            aspect: vk::ImageAspectFlags::DEPTH, queue: QUEUE_GRAPHICS, pos: DrawPos { batch, uses: 90 },
            writes: false, submit_after: Proved::Absent,
        }]);
    }

    /// The executor as `plan_finish` reads it, matching `record` (a close in the claim batch, `BATCH`).
    pub fn recorder(rec: &PassRecord) -> Recorder {
        let (w, h) = extent_of(&rec.target);
        Recorder {
            recording: recording(rec.hold.map_gen, BATCH),
            checked: StampChecked(()),
            window: clear_window(),
            queue: QUEUE_GRAPHICS,
            private_recorder: false,
            depth: Some(RenderedDepth {
                key: rec.target.key, image: rec.hold.stamp().image, view: rec.hold.stamp().view, width: w, height: h,
            }),
            area: (w, h),
            last_draw: LAST,
            drops_barrier: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;
    use ash::vk::Handle;
    use crate::gpu::images::{BackingStamp, CheckedPlanes};

    fn key(base: u64) -> ImageKey {
        ImageKey { base, format: vk::Format::D32_SFLOAT_S8_UINT, width: 64, height: 64, layers: 1, levels: 1, ty3d: false, cube: false }
    }

    fn rec_with(planes: CheckedPlanes) -> PassRecord {
        let key = key(0x4000);
        let view_key = (key.format, vk::ImageViewType::TYPE_2D, 0, 1, 0, 1, [4u8, 5, 6, 7], 2u8);
        let stamp = BackingStamp {
            incarnation: 1, binding: 2, mapping_epoch: 0, key, view_key,
            image: vk::Image::from_raw(11), view: vk::ImageView::from_raw(12),
        };
        let target = ProvenTarget { key, view_key, mip: 0, layer: 0, planes: Some(planes) };
        record(stamp, target)
    }

    fn proved() -> PassRecord {
        rec_with(CheckedPlanes {
            depth: Plane::Range { base: 0x4000, len: 0x4000 },
            stencil: Plane::Range { base: 0x9000, len: 0x1000 },
            htile: Plane::Range { base: 0xc000, len: 0x1000 },
        })
    }

    fn capture() -> ClearCapture {
        ClearCapture {
            pass_id: 9, fills: vec![FillPos { base: 0xc000, len: 0x800, word: 0 }, FillPos { base: 0xc800, len: 0x800, word: 0 }],
            complete: true, value: ClearValue([0x3f80_0000, 0]),
            aspects: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, layers: 0..1, owner_key: key(0x4000),
        }
    }

    type Change = fn(&mut PassRecord);
    type Case = (&'static str, Change, &'static str);

    fn case(what: &'static str, change: Change, want: &'static str) -> Case {
        (what, change, want)
    }

    fn name<T>(r: Result<T, HandbackRefusal>) -> &'static str {
        match r { Ok(_) => "ok", Err(why) => why.name() }
    }

    #[test]
    fn rres_handback_names_every_refusal_of_the_spec() {
        use BackingRefusal as B;
        let all = [
            R::Backing(B::Unarmed), R::Backing(B::ViewUnknown), R::Backing(B::PlanesUnchecked), R::Backing(B::Replaced),
            R::Backing(B::IdExhausted), R::Backing(B::Remapped), R::Backing(B::Busy), R::Backing(B::PassSpansBatches),
            R::Backing(B::PassBatchDropped), R::Backing(B::PassBatchesOverCap),
            R::Reader(ReaderRefusal::EffectiveAttachmentsUnread), R::Reader(ReaderRefusal::ReachingOrderedClearEvents),
            R::Reader(ReaderRefusal::RenderingBoundaryAndLoadStoreOrder),
            R::DepthContentsUnproved, R::DepthLayoutUnknown, R::ConsumerQueueUnordered, R::DepthOwnerUnproved,
            R::HtileStateUnproved, R::DepthOverwriteOrderUnproved, R::DepthFeedOrderUnproved, R::GuestWritebackUnproved,
            R::HandbackCommitUnproved, R::SetupClearPartial,
        ];
        let names: Vec<&str> = all.iter().map(|r| r.name()).collect();
        // (The mid-pass submit's refusal reaches a hand-back under the existing name.)
        assert_eq!(HandbackRefusal::from(B::CommitUnproved), R::HandbackCommitUnproved);
        assert_eq!(B::CommitUnproved.name(), R::HandbackCommitUnproved.name());
        assert_eq!(names, [
            "backing_unarmed", "backing_view_unknown", "backing_planes_unchecked", "backing_replaced", "backing_id_exhausted",
            "backing_remapped", "backing_busy", "backing_pass_spans_batches",
            "backing_pass_batch_dropped", "backing_pass_batches_over_cap",
            "effective_attachments_unread", "reaching_ordered_clear_events", "rendering_boundary_and_load_store_order",
            "depth_contents_unproved", "depth_layout_unknown", "consumer_queue_unordered", "depth_owner_unproved",
            "htile_state_unproved", "depth_overwrite_order_unproved", "depth_feed_order_unproved", "guest_writeback_unproved",
            "handback_commit_unproved", "setup_clear_partial",
        ]);
    }

    #[test]
    fn rres_handback_a_fully_proved_record_finishes_in_one_barrier_in_general() {
        let rec = proved();
        let done = plan_finish(&rec, &recorder(&rec)).unwrap();
        assert_eq!((done.barriers, done.layout, done.batch), (1, vk::ImageLayout::GENERAL, BATCH));
        assert_eq!((done.image, done.view, done.last_draw), (vk::Image::from_raw(11), vk::ImageView::from_raw(12), LAST));
        assert_eq!(done, finished(&rec));
        assert_eq!(check_done(&rec, &done), Ok(()));
        assert!(done.cross_queue.is_empty());
    }

    #[test]
    fn rres_handback_each_unproved_input_refuses_by_its_own_name() {
        let cases: Vec<Case> = vec![
            case("area", |r| r.area = Proved::Unproved("x"), "depth_contents_unproved"),
            case("area outside", |r| r.area = Proved::Yes(vk::Rect2D { offset: vk::Offset2D { x: 8, y: 0 }, extent: vk::Extent2D { width: 64, height: 64 } }), "depth_contents_unproved"),
            case("layers", |r| r.layers = Proved::Unproved("x"), "depth_contents_unproved"),
            case("layers absent", |r| r.layers = Proved::Absent, "depth_contents_unproved"),
            case("samples", |r| r.samples = Proved::Unproved("x"), "depth_contents_unproved"),
            case("samples multi", |r| r.samples = Proved::Yes(vk::SampleCountFlags::TYPE_4), "depth_contents_unproved"),
            case("resolve", |r| r.resolve = Proved::Unproved("x"), "depth_contents_unproved"),
            case("resolve owed", |r| r.resolve = Proved::Yes(ResolveTarget { key: key(0x8000) }), "depth_contents_unproved"),
            case("depth", |r| r.depth = Proved::Unproved("x"), "depth_contents_unproved"),
            case("depth absent", |r| r.depth = Proved::Absent, "depth_contents_unproved"),
            case("stencil", |r| r.stencil = Proved::Unproved("x"), "depth_contents_unproved"),
            case("stencil absent with a plane", |r| r.stencil = Proved::Absent, "depth_contents_unproved"),
            case("preserved input", |r| r.depth = Proved::Yes(AspectOps { preserved_input: Proved::Unproved("x"), ..ops(vk::AttachmentLoadOp::LOAD) }), "depth_contents_unproved"),
            case("preserved input absent but untouched pixels", |r| r.stencil = Proved::Yes(AspectOps { preserved_input: Proved::Absent, ..ops(vk::AttachmentLoadOp::LOAD) }), "depth_contents_unproved"),
            case("store discards", |r| r.depth = Proved::Yes(AspectOps { store: vk::AttachmentStoreOp::DONT_CARE, ..ops(vk::AttachmentLoadOp::LOAD) }), "depth_contents_unproved"),
            case("load discards", |r| r.depth = Proved::Yes(AspectOps { load: vk::AttachmentLoadOp::DONT_CARE, ..ops(vk::AttachmentLoadOp::LOAD) }), "depth_contents_unproved"),
            case("last draw", |r| r.last_draw = Proved::Unproved("x"), "depth_contents_unproved"),
            case("last draw elsewhere", |r| r.last_draw = Proved::Yes(DrawPos { batch: BATCH, uses: 41 }), "depth_contents_unproved"),
            case("htile", |r| r.htile = Proved::Unproved("x"), "htile_state_unproved"),
            case("htile absent with a plane", |r| r.htile = Proved::Absent, "htile_state_unproved"),
            case("htile base", |r| r.htile = Proved::Yes(HtileState { base: 0xd000, owner: key(0x4000), clear_words: [0; 2], bind_frame: 1 }), "htile_state_unproved"),
            case("htile owner", |r| r.htile = Proved::Yes(HtileState { base: 0xc000, owner: key(0x8000), clear_words: [0; 2], bind_frame: 1 }), "htile_state_unproved"),
            case("consumers", |r| r.consumers = Proved::Unproved("x"), "consumer_queue_unordered"),
            case("consumer before the last draw", |r| r.consumers = Proved::Yes(vec![Consumer { aspect: vk::ImageAspectFlags::DEPTH, queue: QUEUE_GRAPHICS, pos: LAST, writes: true, submit_after: Proved::Absent }]), "consumer_queue_unordered"),
            case("consumer on another queue, no dependency", |r| r.consumers = Proved::Yes(vec![Consumer { aspect: vk::ImageAspectFlags::DEPTH, queue: 1, pos: DrawPos { batch: BATCH, uses: 90 }, writes: false, submit_after: Proved::Absent }]), "consumer_queue_unordered"),
            case("consumer on another queue, unproved dependency", |r| r.consumers = Proved::Yes(vec![Consumer { aspect: vk::ImageAspectFlags::DEPTH, queue: 1, pos: DrawPos { batch: BATCH, uses: 90 }, writes: false, submit_after: Proved::Unproved("x") }]), "consumer_queue_unordered"),
            case("feed", |r| r.feed_gen = Proved::Unproved("x"), "depth_feed_order_unproved"),
            case("guest writes", |r| r.guest_writes = Proved::Unproved("x"), "guest_writeback_unproved"),
            case("guest writes listed", |r| r.guest_writes = Proved::Yes(vec![GuestRange { base: 0x1000, len: 16 }]), "guest_writeback_unproved"),
            case("setup clear", |r| r.setup_clear = Proved::Unproved("x"), "depth_overwrite_order_unproved"),
        ];
        for (what, change, want) in cases {
            let mut rec = proved();
            change(&mut rec);
            assert_eq!(name(plan_finish(&rec, &recorder(&rec))), want, "{what}");
        }
        // (A proved dependency orders a consumer of another queue, and names its queue.)
        let mut rec = proved();
        rec.consumers = Proved::Yes(vec![Consumer {
            aspect: vk::ImageAspectFlags::DEPTH, queue: 1, pos: DrawPos { batch: BATCH, uses: 90 }, writes: false, submit_after: Proved::Yes(()),
        }]);
        assert_eq!(plan_finish(&rec, &recorder(&rec)).unwrap().cross_queue, vec![1]);
    }

    #[test]
    fn rres_handback_a_partial_or_foreign_setup_clear_refuses() {
        let mut rec = proved();
        rec.setup_clear = Proved::Yes(capture());
        assert_eq!(plan_finish(&rec, &recorder(&rec)).unwrap().pass_id, Some(9));
        let mut partial = capture();
        partial.complete = false;
        rec.setup_clear = Proved::Yes(partial);
        assert_eq!(name(plan_finish(&rec, &recorder(&rec))), "setup_clear_partial");
        let mut none = capture();
        none.fills.clear();
        rec.setup_clear = Proved::Yes(none);
        assert_eq!(name(plan_finish(&rec, &recorder(&rec))), "setup_clear_partial");
        let mut other = capture();
        other.owner_key = key(0x8000);
        rec.setup_clear = Proved::Yes(other);
        assert_eq!(name(plan_finish(&rec, &recorder(&rec))), "depth_overwrite_order_unproved");
        let mut words = capture();
        words.value = ClearValue([0, 0]);
        rec.setup_clear = Proved::Yes(words);
        assert_eq!(name(plan_finish(&rec, &recorder(&rec))), "reaching_ordered_clear_events");
        let mut outside = capture();
        outside.fills[1].base = 0xd000;
        rec.setup_clear = Proved::Yes(outside);
        assert_eq!(name(plan_finish(&rec, &recorder(&rec))), "reaching_ordered_clear_events");
        // (No HTILE: a fast clear has nothing it could have filled.)
        let mut rec = rec_with(CheckedPlanes {
            depth: Plane::Range { base: 0x4000, len: 0x4000 }, stencil: Plane::Absent, htile: Plane::Absent,
        });
        rec.setup_clear = Proved::Yes(capture());
        assert_eq!(name(plan_finish(&rec, &recorder(&rec))), "htile_state_unproved");
    }

    #[test]
    fn rres_handback_a_clear_of_the_whole_image_needs_no_preserved_input() {
        let mut rec = proved();
        rec.depth = Proved::Yes(AspectOps { preserved_input: Proved::Absent, ..ops(vk::AttachmentLoadOp::CLEAR) });
        rec.stencil = Proved::Yes(AspectOps { preserved_input: Proved::Absent, ..ops(vk::AttachmentLoadOp::CLEAR) });
        assert!(plan_finish(&rec, &recorder(&rec)).is_ok());
        // (A cleared aspect of a layered image has pixels the clear did not reach.)
        rec.target.key.layers = 2;
        assert_eq!(name(plan_finish(&rec, &recorder(&rec))), "depth_contents_unproved");
    }

    #[test]
    fn rres_handback_finish_refuses_a_recorder_it_cannot_read_the_layout_of() {
        let rec = proved();
        fn rcase(what: &'static str, change: fn(&mut Recorder), want: &'static str) -> (&'static str, fn(&mut Recorder), &'static str) {
            (what, change, want)
        }
        let cases = vec![
            rcase("no rendering", |n| n.depth = None, "depth_layout_unknown"),
            rcase("another image", |n| n.depth.as_mut().unwrap().image = vk::Image::from_raw(99), "depth_layout_unknown"),
            rcase("another view (mip or layer)", |n| n.depth.as_mut().unwrap().view = vk::ImageView::from_raw(99), "depth_layout_unknown"),
            rcase("another key", |n| n.depth.as_mut().unwrap().key = key(0x8000), "depth_layout_unknown"),
            rcase("a core2 or held recorder", |n| n.private_recorder = true, "depth_layout_unknown"),
            rcase("a compute queue", |n| n.queue = 1, "depth_layout_unknown"),
            rcase("another mip's extent", |n| n.depth.as_mut().unwrap().width = 32, "depth_contents_unproved"),
            rcase("another area", |n| n.area = (32, 64), "depth_contents_unproved"),
            rcase("another last draw", |n| n.last_draw = DrawPos { batch: BATCH, uses: 41 }, "depth_contents_unproved"),
            rcase("a close not in its last draw's batch", |n| n.recording.batch = BATCH + 1, "depth_contents_unproved"),
            rcase("another executor", |n| n.recording.executor = 2, "backing_pass_spans_batches"),
            rcase("no batch open", |n| n.recording.open = false, "backing_pass_spans_batches"),
            rcase("the claim's pass is not the executor's open pass", |n| n.recording.pass_id = Some(2), "backing_pass_batch_dropped"),
            rcase("the mapping moved", |n| n.recording.map_gen += 1, "backing_remapped"),
            rcase("no barrier would be recorded", |n| n.drops_barrier = true, "handback_commit_unproved"),
        ];
        for (what, change, want) in cases {
            let mut now = recorder(&rec);
            change(&mut now);
            assert_eq!(name(plan_finish(&rec, &now)), want, "{what}");
        }
    }

    /// The record claimed in `BATCH` and closing in `batch`, and the recorder of that close.
    fn closing(batch: u64) -> (PassRecord, Recorder) {
        let mut rec = proved();
        close_in(&mut rec, batch);
        let mut now = recorder(&rec);
        now.recording.batch = batch;
        now.recording.pass_batches = (batch.saturating_sub(BATCH) + 1) as u32;
        now.last_draw = DrawPos { batch, uses: LAST.uses };
        (rec, now)
    }

    #[test]
    fn rres_handback_a_close_in_a_later_batch_within_the_cap_is_accepted() {
        // (The claim batch, then up to five crossings: the 6th batch is the last one allowed.)
        for batch in BATCH..BATCH + BACKING_PIN_BATCHES {
            let (rec, now) = closing(batch);
            let done = plan_finish(&rec, &now).unwrap_or_else(|why| panic!("batch {batch}: {why}"));
            assert_eq!((done.batch, done.last_draw.batch, done.barriers, done.layout), (batch, batch, 1, vk::ImageLayout::GENERAL), "batch {batch}");
            assert_eq!(check_done(&rec, &done), Ok(()), "batch {batch}");
        }
        // (A close that crossed batches in a later generation is not refused for it: open_gen is not compared.)
        let (rec, mut now) = closing(BATCH + 3);
        now.recording.open_gen += 5;
        assert!(plan_finish(&rec, &now).is_ok());
    }

    #[test]
    fn rres_handback_over_the_cap_refuses_and_the_room_batch_end_counts_toward_it() {
        let last = BATCH + BACKING_PIN_BATCHES - 1;
        // (The 7th batch.)
        let (rec, now) = closing(last + 1);
        assert_eq!(name(plan_finish(&rec, &now)), "backing_pass_batches_over_cap");
        // (The 6th batch is allowed; one "native pass room" batch end the close still owes makes it a 7th.)
        let (rec, mut now) = closing(last);
        assert!(plan_finish(&rec, &now).is_ok());
        now.recording.room_batch_ends = 1;
        assert_eq!(name(plan_finish(&rec, &now)), "backing_pass_batches_over_cap");
        // (One batch earlier, the same owed end still fits.)
        let (rec, mut now) = closing(last - 1);
        now.recording.room_batch_ends = 1;
        assert!(plan_finish(&rec, &now).is_ok());
        now.recording.room_batch_ends = 2;
        assert_eq!(name(plan_finish(&rec, &now)), "backing_pass_batches_over_cap");
        // (A done made in the 7th batch, or before the claim, is not this pass's.)
        let rec = proved();
        for (batch, want) in [(BATCH + BACKING_PIN_BATCHES, "backing_pass_batches_over_cap"), (BATCH - 1, "backing_pass_spans_batches")] {
            let mut done = finished(&rec);
            done.batch = batch;
            done.last_draw.batch = batch;
            assert_eq!(check_done(&rec, &done).map_err(|why| why.name()), Err(want));
        }
    }

    #[test]
    fn rres_handback_a_close_on_another_executor_refuses_spans_batches() {
        for batch in [BATCH, BATCH + 2] {
            let (rec, mut now) = closing(batch);
            now.recording.executor = 2;
            assert_eq!(name(plan_finish(&rec, &now)), "backing_pass_spans_batches", "batch {batch}");
        }
        // (A close before the claim batch, or on no open batch.)
        let (rec, mut now) = closing(BATCH - 1);
        assert_eq!(name(plan_finish(&rec, &now)), "backing_pass_spans_batches");
        now.recording.batch = BATCH;
        now.recording.open = false;
        assert_eq!(name(plan_finish(&rec, &now)), "backing_pass_spans_batches");
    }

    #[test]
    fn rres_handback_each_window_fact_not_proved_absent_refuses_commit_unproved() {
        fn wcase(what: &'static str, change: fn(&mut Window, Proved<()>)) -> (&'static str, fn(&mut Window, Proved<()>)) {
            (what, change)
        }
        let cases = [
            wcase("a batch end not proved boundary only", |w, p| w.batch_end_unproved = p),
            wcase("the closing executor is private", |w, p| w.closing_private = p),
            wcase("the seal shows a wait, signal or submission end", |w, p| w.seal_wait_signal_or_submit = p),
            wcase("a mid-pass flush serves a CPU label or cross-queue wait", |w, p| w.flush_serves_wait = p),
        ];
        // (The batch changed inside the window: the crossings themselves are fine, the proof is what counts.)
        for (what, set) in cases {
            for fact in [Proved::Yes(()), Proved::Unproved("x")] {
                let (rec, mut now) = closing(BATCH + 2);
                set(&mut now.window, fact);
                assert_eq!(name(plan_finish(&rec, &now)), "handback_commit_unproved", "{what}: {fact:?}");
            }
            let (rec, mut now) = closing(BATCH + 2);
            set(&mut now.window, Proved::Absent);
            assert!(plan_finish(&rec, &now).is_ok(), "{what}");
        }
        // (A private recorder that the window did not show still refuses by the layout name.)
        let (rec, mut now) = closing(BATCH + 2);
        now.private_recorder = true;
        assert_eq!(name(plan_finish(&rec, &now)), "depth_layout_unknown");
    }

    #[test]
    fn rres_handback_a_finish_of_another_pass_is_not_accepted() {
        let rec = proved();
        let done = finished(&rec);
        fn dcase(what: &'static str, change: fn(&mut FinishedDepth)) -> (&'static str, fn(&mut FinishedDepth)) {
            (what, change)
        }
        let cases = vec![
            dcase("batch", |d| d.batch += 1),
            dcase("key", |d| d.key = key(0x8000)),
            dcase("image", |d| d.image = vk::Image::from_raw(3)),
            dcase("view", |d| d.view = vk::ImageView::from_raw(3)),
            dcase("layout", |d| d.layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            dcase("two barriers", |d| d.barriers = 2),
            dcase("pass id", |d| d.pass_id = Some(1)),
            dcase("last draw", |d| d.last_draw.uses += 1),
        ];
        for (what, change) in cases {
            let mut other = done.clone();
            change(&mut other);
            assert_eq!(check_done(&rec, &other), Err(R::HandbackCommitUnproved), "{what}");
        }
    }

    #[test]
    fn rres_handback_the_executors_own_pending_state_refuses_by_name() {
        assert_eq!(exec_order_decision(false, false, false, false), Ok(()));
        assert_eq!(exec_order_decision(true, false, false, false), Err(R::DepthOverwriteOrderUnproved));
        assert_eq!(exec_order_decision(false, true, false, false), Err(R::DepthOverwriteOrderUnproved));
        assert_eq!(exec_order_decision(false, false, true, false), Err(R::DepthOverwriteOrderUnproved));
        assert_eq!(exec_order_decision(false, false, false, true), Err(R::HandbackCommitUnproved));
        assert_eq!(queue_class(false, false, false), QUEUE_GRAPHICS);
        assert_eq!((queue_class(false, false, true), queue_class(false, true, true), queue_class(true, true, true)), (1, 2, 3));
    }

    #[test]
    fn rres_handback_clear_match_reads_the_pending_entry_by_the_capture() {
        let rec = proved();
        let Proved::Yes(h) = &rec.htile else { unreachable!() };
        let c = capture();
        // (Fill value 0, metadata at the HTILE, no kept value, the whole image: layers 0.)
        assert!(clear_matches(&c, h, &(0xc000, Some(0), None, 0), 1));
        assert!(!clear_matches(&c, h, &(0xd000, Some(0), None, 0), 1));
        assert!(!clear_matches(&c, h, &(0xc000, None, None, 0), 1));
        assert!(!clear_matches(&c, h, &(0xc000, Some(7), None, 0), 1));
        assert!(!clear_matches(&c, h, &(0xc000, Some(0), Some(0), 0), 1));
        assert!(!clear_matches(&c, h, &(0xc000, Some(0), None, 0b10), 1));
        // (Layer 1 of 2: its own bit, never the whole image.)
        let mut second = capture();
        second.layers = 1..2;
        assert!(clear_matches(&second, h, &(0xc000, Some(0), None, 0b10), 2));
        assert!(!clear_matches(&second, h, &(0xc000, Some(0), None, 0), 2));
    }

    #[test]
    fn rres_handback_off_runs_nothing() {
        // The tests that look at the engine image table (and try the MEM lock) hold these, so none sees this test's lock.
        let _tests = crate::mem::test_state::images_backing();
        // Unarmed (the tests' process never arms it): every entry refuses before it takes a lock
        // or looks anything up. Held here, the cache's lock would turn a try-lock into `backing_busy`.
        assert!(!images::backing_armed());
        let rec = proved();
        let held = images::IMAGES.lock();
        assert_eq!(name(images::publish_native_depth_try(&rec, &finished(&rec))), "backing_unarmed");
        assert_eq!(images::backing_check_try(rec.hold.stamp()), Err(BackingRefusal::Unarmed));
        drop(held);
    }
}
