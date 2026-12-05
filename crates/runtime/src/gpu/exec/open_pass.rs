//! C2W pass buffer, tree B: the executor's one open Spot pass (bind to close).
//! The pass records nothing for the GPU until its close (DRAFT-C2W-PASSBUFFER.md); this holds
//! only what the close needs to prove: register words, ordinals, the pass id, per-draw read
//! generations, and a batch count. No Vulkan type or handle lives here (F1): every resolve
//! (view, placement, sampler, attachment) runs at the close, after the backing check.
//! native: not yet checked.

use super::super::desc::Tsharp;
use super::super::images::ImageKey;
use super::{Exec, Prepared, image_hazards};

// The executor's close-time operations (they name Vulkan types, which this file may not).
#[path = "pass_ops.rs"]
pub(in crate::gpu) mod pass_ops;
// The depth readback of a published pass (a host ring, Vulkan types: kept out of this file too).
#[path = "pass_readback.rs"]
pub(in crate::gpu) mod pass_readback;

/// An open pass may span at most this many batches (counting its opening batch and any
/// "native pass room" batch end).
pub(in crate::gpu) const PASS_BATCH_CAP: u32 = 6;

/// Why a pass was refused or dropped. `name` is the counted refusal name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum PassRefusal {
    /// A bind while a pass is open: the open pass (its id here) is refused too (F5).
    Nested { open_pass_id: u64 },
    BatchesOverCap,
    BatchDropped,
    RoomNotRecording,
    DepthOverwriteOrderUnproved,
    /// A sampled T# of a draw has no image key at the close: the hazard check cannot name the image, so it refuses.
    HazardKeyUnresolved,
    ReadSetChanged,
    WitnessMismatch,
    NotOpen,
}

impl PassRefusal {
    pub(in crate::gpu) fn name(self) -> &'static str {
        match self {
            PassRefusal::Nested { .. } => "pass_nested",
            PassRefusal::BatchesOverCap => "backing_pass_batches_over_cap",
            PassRefusal::BatchDropped => "backing_pass_batch_dropped",
            PassRefusal::RoomNotRecording => "pass_room_not_recording",
            PassRefusal::DepthOverwriteOrderUnproved => "depth_overwrite_order_unproved",
            PassRefusal::HazardKeyUnresolved => "hazard_key_unresolved",
            PassRefusal::ReadSetChanged => "read_set_changed",
            PassRefusal::WitnessMismatch => "pass_witness_mismatch",
            PassRefusal::NotOpen => "pass_not_open",
        }
    }
}

/// An image a draw reads, as plain words (the image key's fields; the format as its raw number).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu) struct ReadKey {
    pub base: u64,
    pub format: i32,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub levels: u32,
    pub flags: u8,
}

impl ReadKey {
    pub(in crate::gpu) fn from_image_key(k: &ImageKey) -> ReadKey {
        ReadKey { base: k.base, format: k.format.as_raw(), width: k.width, height: k.height, layers: k.layers, levels: k.levels, flags: k.ty3d as u8 | (k.cube as u8) << 1 }
    }
}

/// The generations a read was resolved under: `images::LOOKUP_GEN` and the image's write generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct ReadGen {
    pub lookup_gen: u64,
    pub write_gen: u64,
}

/// One draw's witness: its packet ordinal and the read generations it saw (F3). The register
/// values are read from the CP register file only; a match stores nothing more, a mismatch only
/// vetoes (`OpenPass::veto`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct DrawWitness {
    pub ordinal: u32,
    pub reads: Vec<(ReadKey, ReadGen)>,
}

/// How a batch end (`Exec::submit_for`'s reason) reads for the close's window facts (DRAFT-C2W-ROUND2 (d)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum EndKind {
    /// The end is the pass's own boundary: the batch is full, or the pass asked for room.
    Boundary,
    /// The end serves a wait or an effect: a wait, a label, a flip or display buffer wait, an effect.
    ServesWait,
    /// Any reason not listed here. Never taken as a boundary.
    Unknown,
}

/// Classifies a `submit_for` reason by its literal. A new literal is `Unknown` until it is named here.
pub(in crate::gpu) fn classify_end(why: &'static str) -> EndKind {
    match why {
        "full" | "native pass room" => EndKind::Boundary,
        "sync" | "wait" | "label" | "rc3 label drain" | "flip slot wait" | "display buffer wait" | "effect" | "effect order" | "cmdbuf" => EndKind::ServesWait,
        _ => EndKind::Unknown,
    }
}

/// The batch ends seen while the pass was open, by kind. Only a boundary-only set may give `Absent` for
/// `batch_end_unproved` and `flush_serves_wait`; a serves-wait end gives `Yes`; an unknown end stays unproved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct BatchEnds {
    pub boundary: u32,
    pub serves_wait: u32,
    /// The first reason that no list names.
    pub unknown: Option<&'static str>,
}

impl BatchEnds {
    /// Notes one end.
    pub(in crate::gpu) fn note(&mut self, why: &'static str) {
        match classify_end(why) {
            EndKind::Boundary => self.boundary = self.boundary.saturating_add(1),
            EndKind::ServesWait => self.serves_wait = self.serves_wait.saturating_add(1),
            EndKind::Unknown => {
                self.unknown.get_or_insert(why);
            }
        }
    }

    /// Whether every end was a boundary one (no ends at all counts).
    pub(in crate::gpu) fn boundary_only(&self) -> bool {
        self.serves_wait == 0 && self.unknown.is_none()
    }

    /// Whether any end was seen.
    pub(in crate::gpu) fn any(&self) -> bool {
        self.boundary != 0 || self.serves_wait != 0 || self.unknown.is_some()
    }
}

/// What the executor knows of the pass between its bind and its close.
#[derive(Debug)]
pub(in crate::gpu) struct OpenPass {
    pub pass_id: u64,
    pub open_ordinal: u32,
    pub close_ordinal: u32,
    /// The registers at the bind: (offset, word).
    pub regs: Vec<(u32, u32)>,
    batches: u32,
    draws: Vec<DrawWitness>,
    veto: Option<PassRefusal>,
    ends: BatchEnds,
}

impl OpenPass {
    pub(in crate::gpu) fn batches(&self) -> u32 {
        self.batches
    }

    /// The batch ends seen since the bind, by kind.
    pub(in crate::gpu) fn ends(&self) -> BatchEnds {
        self.ends
    }

    pub(in crate::gpu) fn draws(&self) -> &[DrawWitness] {
        &self.draws
    }

    /// Stores a draw's witness.
    pub(in crate::gpu) fn witness_draw(&mut self, w: DrawWitness) {
        self.draws.push(w);
    }

    /// A witness mismatch (or other reason found while walking): the close refuses with it.
    /// The first reason stays.
    pub(in crate::gpu) fn veto(&mut self, why: PassRefusal) {
        self.veto.get_or_insert(why);
    }

    /// F3: every read's generations as `now` reports them (None: the image is gone) must equal
    /// the stored ones; any change refuses `read_set_changed`. Pure.
    pub(in crate::gpu) fn check_read_set(&self, now: impl Fn(&ReadKey) -> Option<ReadGen>) -> Result<(), PassRefusal> {
        for d in &self.draws {
            for (k, g) in &d.reads {
                if now(k) != Some(*g) {
                    return Err(PassRefusal::ReadSetChanged);
                }
            }
        }
        Ok(())
    }
}

/// An executor's pass state: one optional open pass, and why the last one went (so the close
/// can name it). Off mode (no pass ever opened) is `open == None` throughout.
#[derive(Debug, Default)]
pub(in crate::gpu) struct PassSlot {
    open: Option<OpenPass>,
    gone: Option<(u64, PassRefusal)>,
}

impl PassSlot {
    #[inline]
    pub(in crate::gpu) fn is_open(&self) -> bool {
        self.open.is_some()
    }

    pub(in crate::gpu) fn open(&self) -> Option<&OpenPass> {
        self.open.as_ref()
    }

    pub(in crate::gpu) fn open_mut(&mut self) -> Option<&mut OpenPass> {
        self.open.as_mut()
    }

    /// Why the last open pass is gone: `BatchesOverCap` for the cap, `BatchDropped` for a release
    /// site, the recorded reason otherwise. `None` while a pass is open, after a clean close, or
    /// when nothing was ever opened. Set where the pass goes, cleared on the next open. A close
    /// that reports the reason (`take`, the room batch) consumes it.
    #[inline]
    pub(in crate::gpu) fn gone_reason(&self) -> Option<PassRefusal> {
        self.gone.map(|(_, why)| why)
    }

    /// A batch ended (`Exec::submit_for`'s reason): noted into the open pass; a no-op when none is open.
    #[inline]
    pub(in crate::gpu) fn note_end(&mut self, why: &'static str) {
        if let Some(p) = self.open.as_mut() {
            p.ends.note(why);
        }
    }

    /// Opens a pass. `batch_recording`: the executor records a batch now (it counts as the first).
    /// A pass already open: both refuse (F5), the open one is dropped and its id returned in the
    /// refusal so the caller sends its interval to the old core.
    pub(in crate::gpu) fn begin(&mut self, pass_id: u64, open_ordinal: u32, close_ordinal: u32, regs: Vec<(u32, u32)>, batch_recording: bool) -> Result<(), PassRefusal> {
        if let Some(old) = self.open.take() {
            let why = PassRefusal::Nested { open_pass_id: old.pass_id };
            self.gone = Some((old.pass_id, why));
            return Err(why);
        }
        self.gone = None;
        self.open = Some(OpenPass { pass_id, open_ordinal, close_ordinal, regs, batches: batch_recording as u32, draws: Vec::new(), veto: None, ends: BatchEnds::default() });
        Ok(())
    }

    /// A batch began: counts it; over the cap the pass is dropped. Returns the dropped pass's id.
    pub(in crate::gpu) fn batch_begun(&mut self) -> Option<u64> {
        let p = self.open.as_mut()?;
        p.batches += 1;
        if p.batches > PASS_BATCH_CAP {
            return self.drop_with(PassRefusal::BatchesOverCap);
        }
        None
    }

    /// Drops the open pass for `why` (refusal, or a batch dropped); its id when there was one.
    pub(in crate::gpu) fn drop_with(&mut self, why: PassRefusal) -> Option<u64> {
        let p = self.open.take()?;
        self.gone = Some((p.pass_id, why));
        Some(p.pass_id)
    }

    /// The close: takes the pass. A pass that is not open, is another id (dropped), or carries a
    /// veto (dropped) refuses with the reason.
    pub(in crate::gpu) fn take(&mut self, pass_id: u64) -> Result<OpenPass, PassRefusal> {
        match self.open.take() {
            None => Err(match self.gone.take() {
                Some((id, why)) if id == pass_id => why,
                _ => PassRefusal::NotOpen,
            }),
            Some(p) if p.pass_id != pass_id => {
                self.gone = Some((p.pass_id, PassRefusal::NotOpen));
                Err(PassRefusal::NotOpen)
            }
            Some(mut p) => match p.veto.take() {
                Some(why) => {
                    self.gone = Some((p.pass_id, why));
                    Err(why)
                }
                None => {
                    self.gone = None;
                    Ok(p)
                }
            },
        }
    }
}

/// The close's hazard verdict: a pending clear, reload or block copy, or one the held work noted, refuses
/// `depth_overwrite_order_unproved`.
fn hazard_verdict(pending: bool, held: bool) -> Result<(), PassRefusal> {
    if pending || held {
        return Err(PassRefusal::DepthOverwriteOrderUnproved);
    }
    Ok(())
}

impl Exec {
    /// The bind: opens the executor's pass (`PassSlot::begin`).
    pub(in crate::gpu) fn pass_open(&mut self, pass_id: u64, open_ordinal: u32, close_ordinal: u32, regs: Vec<(u32, u32)>) -> Result<(), PassRefusal> {
        let rec = self.recording;
        self.pass.begin(pass_id, open_ordinal, close_ordinal, regs, rec)
    }

    /// The close: takes the pass (`PassSlot::take`).
    pub(in crate::gpu) fn pass_take(&mut self, pass_id: u64) -> Result<OpenPass, PassRefusal> {
        self.pass.take(pass_id)
    }

    /// Why the last open pass is gone (`PassSlot::gone_reason`).
    #[inline]
    pub(in crate::gpu) fn pass_gone_reason(&self) -> Option<PassRefusal> {
        self.pass.gone_reason()
    }

    /// A refusal before the close: drops the pass; its id so the caller routes the interval old.
    pub(in crate::gpu) fn pass_drop(&mut self, why: PassRefusal) -> Option<u64> {
        self.pass.drop_with(why)
    }

    /// `begin_batch_inner`: one more batch under the open pass (the caller checked `is_open`).
    #[cold]
    pub(super) fn pass_batch_begun(&mut self) {
        self.pass.batch_begun();
    }

    /// The reset sites (`open_gen` back to none): an open pass is dropped, `backing_pass_batch_dropped`.
    #[cold]
    pub(super) fn pass_batch_dropped(&mut self) {
        self.pass.drop_with(PassRefusal::BatchDropped);
    }

    /// The executor holds no work that could still get a batch sequence, and no open pass either
    /// when `with_pass` (`Exec::quiet`); the guest-submission watermark needs both.
    pub(super) fn quiet_without_pass(&self) -> bool {
        !self.recording && self.closed.is_empty() && self.parked == 0
    }

    /// "native pass room": the batch is full for the close, so it ends here and a fresh one begins
    /// with the pass still open (the extra batch counts toward the cap). Refuses when the pass is
    /// not open, was dropped meanwhile (cap), or the executor does not record afterward (F6).
    pub(in crate::gpu) fn pass_room_batch(&mut self) -> Result<(), PassRefusal> {
        let id = match self.pass.open() {
            Some(p) => p.pass_id,
            None => return Err(PassRefusal::NotOpen),
        };
        self.submit_for("native pass room");
        self.begin();
        if !self.pass.open().is_some_and(|p| p.pass_id == id) {
            return Err(self.pass.gone.take().map_or(PassRefusal::NotOpen, |(_, why)| why));
        }
        if !self.recording {
            self.pass.drop_with(PassRefusal::RoomNotRecording);
            return Err(PassRefusal::RoomNotRecording);
        }
        Ok(())
    }

    /// F2: at the close, whether an image of the target (`keys`, the attachments' keys on entry)
    /// or the sampled ones (`stages`' textures, added to `keys`) has a fast clear, reload or block
    /// copy pending, or the held work noted one. A pure check: nothing is resolved or changed
    /// here, nor noted for the held run. `depth_overwrite_order_unproved` on a hit.
    pub(in crate::gpu) fn pass_close_hazards(&self, stages: &[&Prepared], keys: &mut Vec<ImageKey>) -> Result<(), PassRefusal> {
        let pending = image_hazards(stages, keys);
        if pending || self.held_hit_pure(keys) {
            return Err(PassRefusal::DepthOverwriteOrderUnproved);
        }
        Ok(())
    }

    /// `pass_close_hazards` for the draws' sampled textures given as T# words (the whole-pass producer's, no
    /// `Prepared`): `keys` holds the attachments' keys on entry, the sampled ones are added. The same pure check.
    /// `depth_overwrite_order_unproved` on a hit; `hazard_key_unresolved` when a sampled T# has no image key (never
    /// skipped: an image the check cannot name is an image it cannot clear).
    pub(in crate::gpu) fn pass_close_hazards_sampled(&self, sampled: &[(Tsharp, u64)], keys: &mut Vec<ImageKey>) -> Result<(), PassRefusal> {
        let pending = pass_ops::image_hazards_keys(sampled, keys)?;
        hazard_verdict(pending, self.held_hit_pure(keys))
    }

    /// A batch ended: noted into the open pass (`submit_for`; the caller checked `is_open`).
    #[cold]
    pub(super) fn pass_note_end(&mut self, why: &'static str) {
        self.pass.note_end(why);
    }

    /// `held_hit` without its notes or stops.
    fn held_hit_pure(&self, keys: &[ImageKey]) -> bool {
        if !(self.held || self.rec2) {
            return false;
        }
        if self.held_run_keys.as_ref().filter(|s| !s.is_empty()).is_some_and(|s| keys.iter().any(|k| s.contains_key(k))) {
            return true;
        }
        keys.iter().any(|k| self.held_clears.contains_key(k) || self.held_over.contains(k))
    }
}

impl Exec {
    /// A draw's witness for the open pass (a no-op when none is open).
    pub(in crate::gpu) fn pass_witness(&mut self, w: DrawWitness) {
        if let Some(open) = self.pass.open_mut() { open.witness_draw(w); }
    }

    /// Vetoes the open pass (a no-op when none is open); the close refuses by `why`.
    pub(in crate::gpu) fn pass_veto(&mut self, why: PassRefusal) {
        if let Some(open) = self.pass.open_mut() { open.veto(why); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pass(id: u64) -> (u64, u32, u32, Vec<(u32, u32)>) {
        (id, 10, 90, vec![(0x200, 7)])
    }

    fn open(s: &mut PassSlot, id: u64, rec: bool) -> Result<(), PassRefusal> {
        let (i, a, b, r) = pass(id);
        s.begin(i, a, b, r, rec)
    }

    fn rk(base: u64) -> ReadKey {
        ReadKey { base, format: 1, width: 4, height: 4, layers: 1, levels: 1, flags: 0 }
    }

    /// F1 as a type rule: the part of this file that is not tests names no Vulkan type, and the
    /// pass state is plain owned data.
    #[test]
    fn open_pass_holds_no_vulkan_types() {
        fn plain<T: 'static + Send>() {}
        plain::<OpenPass>();
        plain::<PassSlot>();
        let src = include_str!("open_pass.rs");
        let code = src.split("#[cfg(test)]").next().unwrap();
        let needle = ["vk", "::"].concat();
        assert!(!code.contains(&needle), "open_pass.rs names a Vulkan type");
        assert!(!code.contains("ash::"), "open_pass.rs names a Vulkan type");
    }

    /// Off mode: nothing opened means every hook is a no-op and the close finds no pass.
    #[test]
    fn off_mode_changes_nothing() {
        let mut s = PassSlot::default();
        assert!(!s.is_open());
        assert_eq!(s.batch_begun(), None);
        assert_eq!(s.drop_with(PassRefusal::BatchDropped), None);
        assert!(!s.is_open());
        assert_eq!(s.take(1).unwrap_err(), PassRefusal::NotOpen);
        assert!(!s.is_open());
    }

    #[test]
    fn lifecycle_open_take() {
        let mut s = PassSlot::default();
        open(&mut s, 5, true).unwrap();
        assert_eq!(s.open().unwrap().batches(), 1);
        s.open_mut().unwrap().witness_draw(DrawWitness { ordinal: 3, reads: vec![] });
        let p = s.take(5).unwrap();
        assert_eq!((p.pass_id, p.open_ordinal, p.close_ordinal, p.regs.clone()), (5, 10, 90, vec![(0x200, 7)]));
        assert_eq!(p.draws().len(), 1);
        assert!(!s.is_open());
        open(&mut s, 6, false).unwrap();
        assert_eq!(s.open().unwrap().batches(), 0);
    }

    #[test]
    fn nested_bind_refuses_both_and_returns_the_open_id() {
        let mut s = PassSlot::default();
        open(&mut s, 5, true).unwrap();
        let e = open(&mut s, 6, true).unwrap_err();
        assert_eq!(e, PassRefusal::Nested { open_pass_id: 5 });
        assert_eq!(e.name(), "pass_nested");
        assert!(!s.is_open());
        assert_eq!(s.take(5).unwrap_err(), PassRefusal::Nested { open_pass_id: 5 });
        // The next bind opens normally.
        open(&mut s, 7, true).unwrap();
    }

    #[test]
    fn cap_is_six_batches() {
        let mut s = PassSlot::default();
        open(&mut s, 1, true).unwrap();
        for _ in 0..5 {
            assert_eq!(s.batch_begun(), None);
        }
        assert_eq!(s.open().unwrap().batches(), PASS_BATCH_CAP);
        assert_eq!(s.batch_begun(), Some(1));
        assert!(!s.is_open());
        let e = s.take(1).unwrap_err();
        assert_eq!(e, PassRefusal::BatchesOverCap);
        assert_eq!(e.name(), "backing_pass_batches_over_cap");
    }

    #[test]
    fn dropped_batch_and_veto_and_wrong_id() {
        let mut s = PassSlot::default();
        open(&mut s, 1, true).unwrap();
        assert_eq!(s.drop_with(PassRefusal::BatchDropped), Some(1));
        let e = s.take(1).unwrap_err();
        assert_eq!(e.name(), "backing_pass_batch_dropped");

        open(&mut s, 2, true).unwrap();
        s.open_mut().unwrap().veto(PassRefusal::WitnessMismatch);
        s.open_mut().unwrap().veto(PassRefusal::ReadSetChanged);
        assert_eq!(s.take(2).unwrap_err(), PassRefusal::WitnessMismatch);
        assert!(!s.is_open());

        open(&mut s, 3, true).unwrap();
        assert_eq!(s.take(4).unwrap_err(), PassRefusal::NotOpen);
        assert!(!s.is_open());
    }

    #[test]
    fn gone_reason_tells_over_cap_from_release_drop() {
        let mut s = PassSlot::default();
        assert_eq!(s.gone_reason(), None);
        open(&mut s, 1, true).unwrap();
        assert_eq!(s.gone_reason(), None);
        for _ in 0..5 {
            s.batch_begun();
        }
        assert_eq!(s.gone_reason(), None);
        assert_eq!(s.batch_begun(), Some(1));
        assert_eq!(s.gone_reason(), Some(PassRefusal::BatchesOverCap));

        open(&mut s, 2, true).unwrap();
        assert_eq!(s.drop_with(PassRefusal::BatchDropped), Some(2));
        assert_eq!(s.gone_reason(), Some(PassRefusal::BatchDropped));
        open(&mut s, 3, true).unwrap();
        assert_eq!(s.drop_with(PassRefusal::RoomNotRecording), Some(3));
        assert_eq!(s.gone_reason(), Some(PassRefusal::RoomNotRecording));
    }

    #[test]
    fn gone_reason_cleared_on_next_open() {
        let mut s = PassSlot::default();
        open(&mut s, 1, true).unwrap();
        s.drop_with(PassRefusal::BatchDropped);
        assert_eq!(s.gone_reason(), Some(PassRefusal::BatchDropped));
        open(&mut s, 2, true).unwrap();
        assert!(s.is_open());
        assert_eq!(s.gone_reason(), None);
        s.take(2).unwrap();
        assert_eq!(s.gone_reason(), None);
    }

    #[test]
    fn read_set_drift_refuses() {
        let mut s = PassSlot::default();
        open(&mut s, 1, true).unwrap();
        let g = ReadGen { lookup_gen: 4, write_gen: 9 };
        s.open_mut().unwrap().witness_draw(DrawWitness { ordinal: 1, reads: vec![(rk(1), g), (rk(2), g)] });
        let p = s.take(1).unwrap();
        assert_eq!(p.check_read_set(|_| Some(g)), Ok(()));
        assert_eq!(p.check_read_set(|k| Some(if k.base == 2 { ReadGen { write_gen: 10, ..g } } else { g })), Err(PassRefusal::ReadSetChanged));
        assert_eq!(p.check_read_set(|k| Some(if k.base == 1 { ReadGen { lookup_gen: 5, ..g } } else { g })), Err(PassRefusal::ReadSetChanged));
        assert_eq!(p.check_read_set(|k| (k.base != 2).then_some(g)), Err(PassRefusal::ReadSetChanged));
    }

    /// (d): a boundary end is the only one that may later give Absent; a serves-wait end is Yes; a new literal is unproved.
    #[test]
    fn batch_end_classification() {
        for why in ["full", "native pass room"] {
            assert_eq!(classify_end(why), EndKind::Boundary, "{why}");
        }
        for why in ["sync", "wait", "label", "rc3 label drain", "flip slot wait", "display buffer wait", "effect", "effect order", "cmdbuf"] {
            assert_eq!(classify_end(why), EndKind::ServesWait, "{why}");
        }
        for why in ["held run", "core2 piece", "a new reason", ""] {
            assert_eq!(classify_end(why), EndKind::Unknown, "{why}");
        }
    }

    #[test]
    fn open_pass_notes_ends_and_only_boundary_ends_are_boundary_only() {
        let mut s = PassSlot::default();
        // Nothing open: a no-op.
        s.note_end("sync");
        open(&mut s, 1, true).unwrap();
        let e = s.open().unwrap().ends();
        assert_eq!(e, BatchEnds::default());
        assert!(e.boundary_only() && !e.any());
        s.note_end("full");
        s.note_end("native pass room");
        let e = s.open().unwrap().ends();
        assert_eq!((e.boundary, e.serves_wait, e.unknown), (2, 0, None));
        assert!(e.boundary_only() && e.any());
        // A serves-wait end: Yes, not boundary only.
        s.note_end("sync");
        let e = s.open().unwrap().ends();
        assert_eq!((e.boundary, e.serves_wait), (2, 1));
        assert!(!e.boundary_only());
        // An unknown end stays unproved, and the first one is kept.
        open(&mut s, 2, true).unwrap_err();
        open(&mut s, 3, true).unwrap();
        s.note_end("full");
        s.note_end("brand new");
        s.note_end("another new");
        let e = s.open().unwrap().ends();
        assert_eq!((e.boundary, e.serves_wait, e.unknown), (1, 0, Some("brand new")));
        assert!(!e.boundary_only());
        // The ends are per pass: a fresh open starts clean.
        s.take(3).unwrap();
        open(&mut s, 4, true).unwrap();
        assert_eq!(s.open().unwrap().ends(), BatchEnds::default());
    }

    /// (e): the close's verdict is a refusal on a pending hit or a held one, and clear otherwise.
    #[test]
    fn sampled_hazard_verdict() {
        assert_eq!(hazard_verdict(false, false), Ok(()));
        assert_eq!(hazard_verdict(true, false), Err(PassRefusal::DepthOverwriteOrderUnproved));
        assert_eq!(hazard_verdict(false, true), Err(PassRefusal::DepthOverwriteOrderUnproved));
        assert_eq!(PassRefusal::DepthOverwriteOrderUnproved.name(), "depth_overwrite_order_unproved");
    }

    #[test]
    fn refusal_names() {
        for (r, n) in [
            (PassRefusal::RoomNotRecording, "pass_room_not_recording"),
            (PassRefusal::DepthOverwriteOrderUnproved, "depth_overwrite_order_unproved"),
            (PassRefusal::ReadSetChanged, "read_set_changed"),
        ] {
            assert_eq!(r.name(), n);
        }
    }
}
