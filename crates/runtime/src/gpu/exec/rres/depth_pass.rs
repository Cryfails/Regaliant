//! The close of a native depth pass on the executor (RRES-HANDBACK-API (b)): the pass's commands are
//! recorded whole, at its close, as an exclusive suffix of the batch recording then (Bk); this
//! checks that suffix against the proved record and hands `publish_native_depth` what it needs.
//! Armed boot only (`claim_backing` refuses `backing_unarmed` otherwise); off, nothing here runs.
//! native: pass completion. Not yet checked.
use super::handback::{DrawPos, FinishedDepth, HandbackRefusal, PassRecord, Recorder, RenderedDepth, Window, plan_finish, queue_class};
use super::{BackingRefusal, Exec, Recording};
use crate::gpu::images;

/// What the close takes from its caller: the suffix's own open instance (tree A's return) and the
/// window facts (the CP walk's, from the seal). None is read from the old core's open rendering.
pub(in crate::gpu) struct CloseInput {
    /// The suffix's Begin depth attachment (GENERAL); None: the suffix began no instance.
    pub depth: Option<RenderedDepth>,
    pub area: (u32, u32),
    /// (Bk, command-buffer uses at the suffix's last draw).
    pub last_draw: DrawPos,
    pub window: Window,
    /// "native pass room" batch ends the close still owes (0 or 1: the one before the reserve). They
    /// count toward the 6-batch cap, `BACKING_PIN_BATCHES`.
    pub room_batch_ends: u64,
}

impl Exec {
    /// Checks the whole-pass suffix recorded at the close, in the batch recording now. The claim
    /// is rechecked first (same executor, still live, within the cap with the room batch ends counted,
    /// batch open, mapping unmoved, then `backing_check_try`: F1, every lookup of the pass resolves
    /// at the close, after it). The close may be in a later batch than the claim batch. Then
    /// `handback::plan_finish`: the suffix's instance is the claimed image, view (so mip and layer),
    /// area and last draw, on the graphics queue, the window facts are proved, every consumer is
    /// ordered. The suffix carries its own End and one barrier, and its layout is GENERAL. Nothing is
    /// recorded here and no old-core fact changes: the commands stay discardable until
    /// `publish_native_depth` accepts. The old core's own open rendering is not the suffix: if one
    /// is open, the leading end (`end_rendering_before_barrier`) did not run, and the close refuses.
    pub(in crate::gpu) fn finish_native_depth(&self, rec: &PassRecord, close: &CloseInput) -> Result<FinishedDepth, HandbackRefusal> {
        if !images::backing_armed() {
            return Err(BackingRefusal::Unarmed.into());
        }
        let recording = Recording { room_batch_ends: close.room_batch_ends, ..self.recording_state() };
        let checked = rec.hold.recheck(recording)?;
        if self.rendering.is_some() {
            return Err(HandbackRefusal::HandbackCommitUnproved);
        }
        let now = Recorder {
            recording,
            checked,
            queue: queue_class(self.deferred, self.acb50, self.compute_cp),
            private_recorder: self.rec2 || self.held || self.past,
            depth: close.depth,
            area: close.area,
            last_draw: close.last_draw,
            window: close.window,
            drops_barrier: crate::gpu::tune::skip_barriers() & 1 != 0,
        };
        plan_finish(rec, &now)
    }
}
