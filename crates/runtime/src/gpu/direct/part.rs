//! C2's recorder-local preflight and issue contract. The caller owns the old
//! rendering claim, and its batch retains all issued handles and SGPR storage.

use std::ops::Range;

use ash::vk;

use super::{counts::{C2Phase, C2Price}, record::{COLOR_SLOTS, DrawWords, Family}};
use crate::gpu::vk::defer::{self, RoomError, RoomSnap};

macro_rules! refusals {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[repr(usize)]
        pub(in crate::gpu::native_pass) enum Refusal { $($variant),+ }
        impl Refusal {
            pub(in crate::gpu::native_pass) const ALL: &[Self] = &[$(Self::$variant),+];
            pub(in crate::gpu::native_pass) const fn name(self) -> &'static str {
                match self { $(Self::$variant => $name),+ }
            }
        }
    };
}

refusals! {
    MainCp => "main_cp_part", Small => "part_small", BatchBegin => "batch_begin", LateHook => "late_hook",
    Target => "target_differs", TargetSampled => "target_sampled", ClearPending => "clear_pending",
    ClearSubstitution => "clear_substitution", IndexBounds => "index_bounds", IndexCpWrite => "index_cp_write",
    Unheld => "unheld", Capacity => "defer_capacity", BindOverlay => "bind_overlay", BindUnknown => "bind_unknown",
    BindUnwitnessed => "bind_unwitnessed", BindRead => "bind_read", StoreMiss => "store_miss",
    HeaderChanged => "store_header_changed", PairWaysFull => "pair_ways_full", ForeignShader => "foreign_shader",
    ProgramInterface => "program_interface", StageWrites => "c2:stage_writes",
    NoPlanBit => "resolver_buffer_snapshot_needed:no_plan_bit", Root => "root_guard_disagrees",
    DepthClip => "depth_clip_witness_differs", Viewport => "viewport_witness_differs",
    BiasClamp => "bias_clamp_witness_differs", ShaderControl => "shader_control_witness_differs",
    ClipUnavailable => "depth_clip", ViewportUnavailable => "viewport_uncompared",
    PresetUnavailable => "depth_control_uncompared", StoreUnformed => "store_unformed",
    RenderingUnavailable => "rendering_claim_unavailable", MemberUnsettled => "settled_different",
    PartMoved => "part_moved",
    DeferRoomShort => "defer_room_short", RoomUnknownP3 => "room_unknown_p3", RoomBatchChanged => "room_batch_changed",
    RoomCbChanged => "room_cb_changed", RoomRenderingChanged => "room_rendering_changed",
    RoomHandlesChanged => "room_handles_changed", RoomGrew => "room_grew",
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct Tag {
    pub slot: usize,
    pub serial: u64,
    pub recording: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum RuntimeRoute { Old, GiveBack, ClaimLost, Issued }

/// Only drawn sources belong in this type. Live guards can return a refusal,
/// but have no variant from which to construct a drawn value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Source {
    SettledWords, RunIndex, TitleTopology, Preset, RasterConstructor, PolygonConstructor,
    Defaults, ViewportEmission, ClipImmediate, ShaderObjectHeader, A7Program, RootSelection,
    ApprovedCopy, RetainedImage,
}

const DRAWN: &[(&str, Source)] = &[
    ("draw_words", Source::SettledWords), ("index", Source::RunIndex), ("topology", Source::TitleTopology),
    ("depth_stencil", Source::Preset), ("raster_and_bias", Source::RasterConstructor),
    ("polygon", Source::PolygonConstructor), ("fixed_state", Source::Defaults),
    ("viewport_and_scissor", Source::ViewportEmission), ("depth_clip", Source::ClipImmediate),
    ("shader_header", Source::ShaderObjectHeader), ("objects_layout_and_plan", Source::A7Program),
    ("root_and_selection", Source::RootSelection), ("slot_and_stream_bytes", Source::ApprovedCopy),
    ("attachment", Source::RetainedImage),
];

const _: () = {
    let mut i = 0;
    while i < DRAWN.len() {
        assert!(!DRAWN[i].0.is_empty());
        i += 1;
    }
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Identity {
    pub batch: u64,
    pub command_buffer: u64,
    pub rendering: u64,
    pub target: u64,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct ClearState {
    pub substitutes_draw: bool,
    /// Pending on any used depth/stencil attachment, including layered views.
    pub pending: bool,
}

impl ClearState {
    pub(super) fn check(self) -> Result<(), Refusal> {
        if self.substitutes_draw { return Err(Refusal::ClearSubstitution); }
        if self.pending { return Err(Refusal::ClearPending); }
        Ok(())
    }
}

pub(in crate::gpu::native_pass) enum Preflight<R> {
    Prepared(Prepared<R>),
    Refused(Refusal),
    GiveBack,
}

pub(in crate::gpu::native_pass) enum Stopped { Refused(Refusal), GiveBack }

/// Successful preparation carries the owner's reservation. Its drop releases
/// the unused portion only. The owner retains the issued prefix in the batch.
pub(in crate::gpu::native_pass) struct Prepared<R> {
    tag: Tag,
    family: Family,
    members: Range<usize>,
    last: Option<usize>,
    /// Set by a failed recheck: this member and every later one stay old.
    closed: Option<Refusal>,
    reported: bool,
    reservation: R,
}

pub(in crate::gpu::native_pass) fn preflight<R>(
    tag: Tag, family: Family, members: Range<usize>, identity: Identity, clear: ClearState, price: &mut C2Price,
    prepare: impl FnOnce(&mut C2Price) -> Result<(Identity, Option<R>), Stopped>,
) -> Preflight<R> {
    price.phase(C2Phase::Preflight, |price| {
        if members.is_empty() { return Preflight::Refused(Refusal::PartMoved); }
        if let Err(reason) = clear.check() { return Preflight::Refused(reason); }
        match prepare(price) {
            Err(Stopped::Refused(reason)) => Preflight::Refused(reason),
            Err(Stopped::GiveBack) => Preflight::GiveBack,
            Ok((after, _)) if after != identity => Preflight::Refused(Refusal::Target),
            Ok((_, None)) => Preflight::Refused(Refusal::Capacity),
            Ok((_, Some(reservation))) => {
                price.prepared();
                Preflight::Prepared(Prepared { tag, family, members, last: None, closed: None, reported: false, reservation })
            }
        }
    })
}

/// A reservation that learns when a member of its part has been issued.
pub(in crate::gpu::native_pass) trait Held {
    fn issued(&mut self);
}

impl Held for () {
    fn issued(&mut self) {}
}

impl<R: Held> Prepared<R> {
    /// C3 supplies the member claim. A failed claim has no emission. Expand
    /// the five settled words only on the successful side of the claim.
    /// `recheck` holds the reservation at this member, before its claim. A
    /// refusal leaves the member unclaimed, latches the part closed, and this
    /// member and every later one go old before any claim.
    pub(in crate::gpu::native_pass) fn issue(
        &mut self, tag: Tag, member: usize, words: DrawWords, price: &mut C2Price,
        recheck: impl FnOnce(&R) -> Result<(), Refusal>, claim: impl FnOnce() -> bool,
        emit: impl FnOnce(&mut R, super::draw::Draw, &mut C2Price),
    ) -> RuntimeRoute {
        if tag != self.tag || !self.members.contains(&member) {
            return RuntimeRoute::Old;
        }
        if let Some(last) = self.last {
            if member == last { return RuntimeRoute::ClaimLost; }
            // An earlier ordinal may have been skipped. Return it to the
            // recording owner for its prior-claim check before any old entry.
            if member < last { return RuntimeRoute::GiveBack; }
        }
        if self.closed.is_some() { return RuntimeRoute::Old; }
        price.phase(C2Phase::Issue, |price| {
            if let Err(reason) = recheck(&self.reservation) {
                self.closed = Some(reason);
                return RuntimeRoute::Old;
            }
            if !claim() { return RuntimeRoute::ClaimLost; }
            let first_member = self.last.is_none();
            self.last = Some(member);
            let (count, instances, first, vertex, instance) = words.expanded();
            emit(&mut self.reservation, super::draw::Draw::Expanded(count, instances, first, vertex, instance), price);
            self.reservation.issued();
            price.emitted(first_member, self.family);
            RuntimeRoute::Issued
        })
    }

    /// The reason the part closed early, once. The owner counts it and closes
    /// the issued prefix once.
    pub(in crate::gpu::native_pass) fn early_close(&mut self) -> Option<Refusal> {
        if self.reported { return None; }
        self.reported = self.closed.is_some();
        self.closed
    }
}

/// Commands a native part of `members` members can record: the 72 of the
/// complete walk plus 7 for each member (the walk's formula, with materials
/// bounded by runs and runs by members).
pub(in crate::gpu::native_pass) fn ops_need(members: usize) -> usize {
    72usize.saturating_add(members.saturating_mul(7))
}

/// The part of the part's arena words that does not depend on the P3 plan:
/// the base words plus 6 for each member. The descriptor words need P3.
pub(in crate::gpu::native_pass) fn words_known(members: usize) -> usize {
    16 + (COLOR_SLOTS + 2) * std::mem::size_of::<vk::RenderingAttachmentInfo<'_>>().div_ceil(8)
        + members.saturating_mul(6)
}

/// Before P3 a part's word need is unknown, so no part reserves in game. The
/// open step refuses it by name: `unheld`, `defer_room_short` (the ops alone
/// would take the list past what `recycle` keeps), else `room_unknown_p3`.
pub(in crate::gpu::native_pass) fn room_open(members: usize, snap: Option<RoomSnap>, ready: bool) -> Refusal {
    let Some(snap) = snap.filter(|_| ready) else { return Refusal::Unheld; };
    if snap.ops_len.saturating_add(ops_need(members)) > defer::RECYCLE_OPS {
        Refusal::DeferRoomShort
    } else {
        Refusal::RoomUnknownP3
    }
}

/// A reservation in the batch command list, made once before a part's first
/// claim. Nothing is returned to an allocator: dropping it is plain data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct Room {
    snap: RoomSnap,
    identity: Identity,
    handles: u64,
    /// A member of this part has been issued, so the walk's base ops are spent.
    issued: bool,
}

impl Held for Room {
    fn issued(&mut self) { self.issued = true; }
}

/// What the owner reads at a claim, to hold the reservation against.
/// `words_left` is the arena words the rest of the part still needs.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_pass) struct Live {
    pub identity: Identity,
    pub handles: u64,
    pub snap: Option<RoomSnap>,
    pub words_left: usize,
}

impl Room {
    /// Reserves for `members` members and `words` arena words, after the last
    /// step that can stop and before the first claim.
    pub(in crate::gpu::native_pass) fn reserve(
        identity: Identity, handles: u64, members: usize, words: usize,
    ) -> Result<Self, Refusal> {
        match defer::native_reserve(ops_need(members), words) {
            Ok(snap) => Ok(Self { snap, identity, handles, issued: false }),
            Err(RoomError::Unheld) => Err(Refusal::Unheld),
            Err(RoomError::Short) => Err(Refusal::DeferRoomShort),
        }
    }

    /// Checks, before the claim of `member` of a part ending at `end`, that
    /// the reservation still stands. The walk's 72 base ops count only before
    /// the first issued member; after it the rest need 7 per remaining member. Old state traffic between members has
    /// landed by now, and only this thread writes the list. Equal capacities
    /// with enough spare room mean the part's commands cannot reallocate.
    pub(in crate::gpu::native_pass) fn hold(&self, live: &Live, end: usize, member: usize) -> Result<(), Refusal> {
        let now = live.snap;
        if live.identity.batch != self.identity.batch || now.is_some_and(|now| now.generation != self.snap.generation) {
            return Err(Refusal::RoomBatchChanged);
        }
        if live.identity.command_buffer != self.identity.command_buffer || now.is_some_and(|now| now.cb != self.snap.cb) {
            return Err(Refusal::RoomCbChanged);
        }
        if live.identity.rendering != self.identity.rendering || live.identity.target != self.identity.target {
            return Err(Refusal::RoomRenderingChanged);
        }
        if live.handles != self.handles { return Err(Refusal::RoomHandlesChanged); }
        let Some(now) = now else { return Err(Refusal::Unheld); };
        if now.ops_cap != self.snap.ops_cap || now.words_cap != self.snap.words_cap { return Err(Refusal::RoomGrew); }
        let left = end.saturating_sub(member);
        let need = if self.issued { left.saturating_mul(7) } else { ops_need(left) };
        if now.ops_cap.saturating_sub(now.ops_len) < need
            || now.words_cap.saturating_sub(now.words_len) < live.words_left
        {
            return Err(Refusal::DeferRoomShort);
        }
        Ok(())
    }
}

/// Header field 6 and live SH registers are refusal witnesses. The selected
/// translation must supply its use of root independently.
pub(super) fn root_witness(
    length: u8, plan_uses_root: bool, expected: [u32; 2], live: impl FnOnce() -> [u32; 2],
) -> Result<(), Refusal> {
    match (length, plan_uses_root) {
        (0, false) => Ok(()),
        (2, true) if live() == expected => Ok(()),
        _ => Err(Refusal::Root),
    }
}

pub(super) fn live_witnesses(clip: u32, clamp: u32, shader: (u32, u32), viewport_equal: bool) -> Result<(), Refusal> {
    if clip >> 26 & 3 != 1 { return Err(Refusal::DepthClip); }
    if !viewport_equal { return Err(Refusal::Viewport); }
    if clamp != 0f32.to_bits() { return Err(Refusal::BiasClamp); }
    if shader.0 != shader.1 { return Err(Refusal::ShaderControl); }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Proof { Forward, Clean, Waited, Unknown, Absent }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RangeProof {
    pub address: u64,
    pub bytes: u32,
    pub proof: Proof,
}

/// The two snapshots are in the same root-outward plan order. The caller
/// builds the second one from final pointers and supplies its stable forward
/// generation. Newly covered reads must also go back to the old path.
pub(super) fn stable_reads(
    before: &[RangeProof], after: &[RangeProof], generation_stable: bool, b0_passed: bool,
) -> Result<(), Refusal> {
    if !generation_stable || before.len() != after.len() { return Err(Refusal::BindUnknown); }
    for (before, after) in before.iter().zip(after) {
        if before.proof == Proof::Absent { return Err(Refusal::BindRead); }
        if (before.address, before.bytes) != (after.address, after.bytes)
            || (before.proof == Proof::Forward) != (after.proof == Proof::Forward)
            || matches!(before.proof, Proof::Unknown)
        {
            return Err(Refusal::BindUnknown);
        }
        match after.proof {
            Proof::Forward if !b0_passed => return Err(Refusal::BindOverlay),
            Proof::Unknown => return Err(Refusal::BindUnknown),
            Proof::Absent => return Err(Refusal::BindRead),
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn witnessed_slot_bytes(bit: u8, byte: u32, len: u32) -> Result<(), Refusal> {
    let end = byte.checked_add(len).ok_or(Refusal::BindUnwitnessed)?;
    match bit {
        1 if (byte >= 0x2a0 && end <= 0x2b0) || (byte >= 0x978 && end <= 0x97c) => Ok(()),
        8 if end <= 0x2d0 => Ok(()),
        _ => Err(Refusal::BindUnwitnessed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::draw::Draw;
    use std::cell::Cell;
    use ash::vk::Handle;

    const TAG: Tag = Tag { slot: 2, serial: 9, recording: 12 };
    const BATCH: Identity = Identity { batch: 1, command_buffer: 2, rendering: 3, target: 4 };
    const CLEAR: ClearState = ClearState { substitutes_draw: false, pending: false };

    fn preflight<R>(tag: Tag, members: Range<usize>, identity: Identity, clear: ClearState,
        prepare: impl FnOnce() -> Result<(Identity, Option<R>), Stopped>,
    ) -> Preflight<R> {
        let family = Family { rva: super::super::record::SHADOW_WALK, kind: 0, mask: 1, single_mask: true, draw_index: 0 };
        super::preflight(tag, family, members, identity, clear, &mut C2Price::new(false), |_| prepare())
    }

    #[test]
    fn t1_one_native_after_claim_or_one_old() {
        use crate::gpu::native_pass::packet::claim_native;
        use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
        let Preflight::Prepared(mut prepared) = preflight(TAG, 5..7, BATCH, CLEAR, || Ok((BATCH, Some(())))) else { panic!() };
        let draw = DrawWords([10, 4, 8, (-9i32) as u32, 0x4000_0320]);
        let issued = Cell::new(false);
        let consumed = AtomicU8::new(0);
        let mut price = C2Price::new(false);
        let native = prepared.issue(TAG, 5, draw, &mut price, |_| Ok(()), || claim_native(&consumed), |_, draw, _| {
            assert!(!issued.replace(true));
            assert_eq!(consumed.load(Relaxed), 0x11);
            assert_eq!(draw, Draw::Expanded(10, 4, 8, -9, 0x4000_0320));
        });
        assert!(issued.get());
        assert_eq!(native, RuntimeRoute::Issued);
        let old = preflight::<()>(TAG, 6..7, BATCH, CLEAR, || Ok((BATCH, None)));
        assert!(matches!(old, Preflight::Refused(Refusal::Capacity)));
        assert_eq!(prepared.issue(TAG, 6, draw, &mut price, |_| Ok(()), || claim_native(&consumed), |_, _, _| panic!()), RuntimeRoute::ClaimLost);
        assert_eq!(prepared.issue(TAG, 5, draw, &mut price, |_| Ok(()), || panic!(), |_, _, _| panic!()), RuntimeRoute::ClaimLost);
        assert_eq!(prepared.issue(Tag { recording: 13, ..TAG }, 6, draw, &mut price, |_| Ok(()), || panic!(), |_, _, _| panic!()), RuntimeRoute::Old);
    }

    #[test]
    fn t2_refusals_stale_flush_and_give_back_precede_claim() {
        for &reason in Refusal::ALL {
            let result = preflight::<()>(TAG, 0..3, BATCH, CLEAR, || Err(Stopped::Refused(reason)));
            assert!(matches!(result, Preflight::Refused(found) if found == reason));
        }
        let placements = Cell::new(0);
        let result = preflight(TAG, 0..3, BATCH, CLEAR, || {
            placements.set(placements.get() + 1);
            Ok((Identity { batch: 2, ..BATCH }, Some(())))
        });
        assert!(matches!(result, Preflight::Refused(Refusal::Target)));
        assert_eq!(placements.get(), 1);
        assert!(matches!(preflight::<()>(TAG, 0..3, BATCH, CLEAR, || Ok((BATCH, None))), Preflight::Refused(Refusal::Capacity)));
        assert!(matches!(preflight::<()>(TAG, 0..3, BATCH, CLEAR, || Err(Stopped::GiveBack)), Preflight::GiveBack));
    }

    #[test]
    fn t4_live_witnesses_only_refuse_and_never_read_unused_root() {
        assert_eq!(root_witness(0, false, [4, 8], || panic!()), Ok(()));
        assert_eq!(root_witness(0, true, [4, 8], || panic!()), Err(Refusal::Root));
        assert_eq!(root_witness(2, true, [4, 8], || [4, 8]), Ok(()));
        assert_eq!(root_witness(2, true, [4, 8], || [4, 9]), Err(Refusal::Root));
        assert_eq!(live_witnesses(1 << 26, 0, (0x43, 0x43), true), Ok(()));
        assert_eq!(live_witnesses(0, 0, (0x43, 0x43), true), Err(Refusal::DepthClip));
        assert_eq!(live_witnesses(1 << 26, 0, (0x43, 0x43), false), Err(Refusal::Viewport));
        assert_eq!(live_witnesses(1 << 26, 1 << 31, (0x43, 0x43), true), Err(Refusal::BiasClamp));
        assert_eq!(live_witnesses(1 << 26, 0, (0x43, 0x42), true), Err(Refusal::ShaderControl));
        assert_eq!(DRAWN.iter().find(|(name, _)| *name == "objects_layout_and_plan").unwrap().1, Source::A7Program);
    }

    #[test]
    fn t6_explicit_and_layered_pending_clear_have_distinct_old_routes() {
        for (clear, reason) in [
            (ClearState { substitutes_draw: true, pending: false }, Refusal::ClearSubstitution),
            (ClearState { substitutes_draw: false, pending: true }, Refusal::ClearPending),
        ] {
            let outcome = preflight::<()>(TAG, 0..3, BATCH, clear, || panic!());
            assert!(matches!(outcome, Preflight::Refused(found) if found == reason));
        }
    }

    #[test]
    fn t7_range_changes_and_lost_coverage_refuse_after_one_sync() {
        let root = RangeProof { address: 0x1000, bytes: 8, proof: Proof::Forward };
        let slot = RangeProof { address: 0x2000, bytes: 4, proof: Proof::Clean };
        let before = [root, slot];
        for (after, generation_stable, b0, expected) in [
            (before, true, true, Ok(())),
            ([root, RangeProof { proof: Proof::Waited, ..slot }], true, true, Ok(())),
            (before, true, false, Err(Refusal::BindOverlay)),
            (before, false, true, Err(Refusal::BindUnknown)),
            ([root, RangeProof { address: 0x3000, ..slot }], true, true, Err(Refusal::BindUnknown)),
            ([RangeProof { proof: Proof::Clean, ..root }, slot], true, true, Err(Refusal::BindUnknown)),
            ([root, RangeProof { proof: Proof::Unknown, ..slot }], true, true, Err(Refusal::BindUnknown)),
            ([root, RangeProof { proof: Proof::Absent, ..slot }], true, true, Err(Refusal::BindRead)),
        ] {
            let syncs = Cell::new(0);
            let run = preflight(TAG, 0..1, BATCH, CLEAR, || {
                syncs.set(syncs.get() + 1);
                stable_reads(&before, &after, generation_stable, b0).map_err(Stopped::Refused)?;
                Ok((BATCH, Some(())))
            });
            assert_eq!(syncs.get(), 1);
            match expected {
                Ok(()) => assert!(matches!(run, Preflight::Prepared(_))),
                Err(reason) => assert!(matches!(run, Preflight::Refused(found) if found == reason)),
            }
        }
        assert_eq!(witnessed_slot_bytes(1, 0x2a0, 16), Ok(()));
        assert_eq!(witnessed_slot_bytes(1, 0x978, 4), Ok(()));
        assert_eq!(witnessed_slot_bytes(1, 0x2ac, 8), Err(Refusal::BindUnwitnessed));
        assert_eq!(witnessed_slot_bytes(8, 0x2cc, 4), Ok(()));
        assert_eq!(witnessed_slot_bytes(8, 0x2d0, 4), Err(Refusal::BindUnwitnessed));
    }

    const CBS: [u64; 2] = [0x61, 0x62];
    const HANDLES: u64 = 9;
    const WORDS: usize = 24;

    fn cb() -> vk::CommandBuffer { vk::CommandBuffer::from_raw(CBS[0]) }

    fn claim_and_reserve() -> Room {
        defer::claim(CBS.map(vk::CommandBuffer::from_raw));
        Room::reserve(BATCH, HANDLES, 3, 4 * WORDS).unwrap()
    }

    fn live() -> Live {
        Live { identity: BATCH, handles: HANDLES, snap: defer::native_snapshot(), words_left: WORDS }
    }

    fn room_part(room: Room) -> Prepared<Room> {
        let Preflight::Prepared(prepared) = preflight(TAG, 0..3, BATCH, CLEAR, || Ok((BATCH, Some(room)))) else { panic!() };
        prepared
    }

    const DRAW: DrawWords = DrawWords([1, 1, 0, 0, 0]);

    /// Member 0 issues under a standing reservation. Then `make` changes the
    /// world and member 1 must stay old, unclaimed, for `expected`, and so must member 2.
    fn closed_case(make: impl FnOnce() -> Live, expected: Refusal) {
        let room = claim_and_reserve();
        let mut prepared = room_part(room);
        let mut price = C2Price::new(false);
        let emitted = Cell::new(0);
        assert_eq!(prepared.issue(TAG, 0, DRAW, &mut price, |r| r.hold(&live(), 3, 0), || true, |_, _, _| emitted.set(1)),
            RuntimeRoute::Issued);
        assert_eq!(prepared.early_close(), None);
        let changed = make();
        assert_eq!(prepared.issue(TAG, 1, DRAW, &mut price, |r| r.hold(&changed, 3, 1), || panic!("claimed"),
            |_, _, _| panic!("emitted")), RuntimeRoute::Old);
        assert_eq!(prepared.early_close(), Some(expected));
        assert_eq!(prepared.early_close(), None, "close is reported once");
        assert_eq!(prepared.issue(TAG, 2, DRAW, &mut price, |_| panic!("rechecked"), || panic!("claimed"),
            |_, _, _| panic!("emitted")), RuntimeRoute::Old);
        assert_eq!(emitted.get(), 1);
        let _ = defer::release();
    }

    #[test]
    fn room_holds_at_every_claim_while_nothing_changes() {
        let room = claim_and_reserve();
        let mut prepared = room_part(room);
        let mut price = C2Price::new(false);
        for member in 0..3 {
            assert_eq!(prepared.issue(TAG, member, DRAW, &mut price, |r| r.hold(&live(), 3, member), || true, |_, _, _| ()),
                RuntimeRoute::Issued);
        }
        assert_eq!(prepared.early_close(), None);
        let _ = defer::release();
    }

    #[test]
    fn room_closes_by_name_before_the_claim_on_each_change() {
        closed_case(|| Live { identity: Identity { batch: 2, ..BATCH }, ..live() }, Refusal::RoomBatchChanged);
        closed_case(|| {
            let mut now = live();
            now.snap.as_mut().unwrap().generation += 1;
            now
        }, Refusal::RoomBatchChanged);
        closed_case(|| {
            let _ = defer::release();
            defer::claim([vk::CommandBuffer::from_raw(0x71), vk::CommandBuffer::from_raw(0x72)]);
            live()
        }, Refusal::RoomBatchChanged);
        closed_case(|| {
            let mut now = live();
            now.snap.as_mut().unwrap().cb = 0x99;
            now
        }, Refusal::RoomCbChanged);
        closed_case(|| Live { identity: Identity { rendering: 30, ..BATCH }, ..live() }, Refusal::RoomRenderingChanged);
        closed_case(|| Live { identity: Identity { target: 40, ..BATCH }, ..live() }, Refusal::RoomRenderingChanged);
        closed_case(|| Live { handles: HANDLES + 1, ..live() }, Refusal::RoomHandlesChanged);
        closed_case(|| {
            let _ = defer::release();
            live()
        }, Refusal::Unheld);
        closed_case(|| {
            // Old state traffic outgrew the reservation.
            let before = defer::native_snapshot().unwrap().ops_cap;
            while defer::native_snapshot().unwrap().ops_cap == before {
                assert!(defer::checkpoint(cb(), 1));
            }
            live()
        }, Refusal::RoomGrew);
        closed_case(|| {
            // Old state traffic spent the spare room without growing the list.
            // Member 0 has issued, so members 1 and 2 need 7 ops each.
            while {
                let snap = defer::native_snapshot().unwrap();
                snap.ops_cap - snap.ops_len >= 2 * 7
            } {
                assert!(defer::checkpoint(cb(), 1));
            }
            live()
        }, Refusal::DeferRoomShort);
        closed_case(|| Live { words_left: usize::MAX, ..live() }, Refusal::DeferRoomShort);
    }

    #[test]
    fn room_exact_size_holds_after_member_zero_spends_the_base_ops() {
        const M: usize = 3;
        let snap = |ops_len, ops_cap| RoomSnap { generation: 1, cb: 5, ops_len, ops_cap, words_len: 0, words_cap: 64 };
        let room = |ops_cap| Room { snap: snap(0, ops_cap), identity: BATCH, handles: HANDLES, issued: false };
        let live = |ops_len, ops_cap| Live { identity: BATCH, handles: HANDLES, snap: Some(snap(ops_len, ops_cap)), words_left: 8 };
        let exact = ops_need(M);
        // Exact size: member 0 issues and consumes its 72 + 7, then member 1 and 2 hold.
        let mut prepared = room_part(room(exact));
        let mut price = C2Price::new(false);
        assert_eq!(prepared.issue(TAG, 0, DRAW, &mut price, |r| r.hold(&live(0, exact), M, 0), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(prepared.issue(TAG, 1, DRAW, &mut price, |r| r.hold(&live(72 + 7, exact), M, 1), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(prepared.issue(TAG, 2, DRAW, &mut price, |r| r.hold(&live(72 + 14, exact), M, 2), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(prepared.early_close(), None);
        // One op short after member 0: member 1 closes the part as defer_room_short.
        let mut prepared = room_part(room(exact));
        assert_eq!(prepared.issue(TAG, 0, DRAW, &mut price, |r| r.hold(&live(0, exact), M, 0), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(prepared.issue(TAG, 1, DRAW, &mut price, |r| r.hold(&live(72 + 7 + 1, exact), M, 1), || panic!("claimed"),
            |_, _, _| panic!("emitted")), RuntimeRoute::Old);
        assert_eq!(prepared.early_close(), Some(Refusal::DeferRoomShort));
        // Before any issue the base ops still count: one op short refuses member 0.
        assert_eq!(room(exact).hold(&live(1, exact), M, 0), Err(Refusal::DeferRoomShort));
        assert_eq!(room(exact).hold(&live(0, exact), M, 0), Ok(()));
    }

    #[test]
    fn room_open_refuses_before_p3_by_name() {
        let snap = |ops_len| Some(RoomSnap { generation: 1, cb: 5, ops_len, ops_cap: 2 << 20, words_len: 0, words_cap: 0 });
        assert_eq!(room_open(3, None, true), Refusal::Unheld);
        assert_eq!(room_open(3, snap(0), false), Refusal::Unheld);
        assert_eq!(room_open(3, snap(0), true), Refusal::RoomUnknownP3);
        assert_eq!(room_open(usize::MAX, snap(0), true), Refusal::DeferRoomShort);
        let members = 100;
        let edge = defer::RECYCLE_OPS - ops_need(members);
        assert_eq!(room_open(members, snap(edge), true), Refusal::RoomUnknownP3);
        assert_eq!(room_open(members, snap(edge + 1), true), Refusal::DeferRoomShort);
        assert_eq!((ops_need(0), ops_need(3)), (72, 93));
        assert_eq!(words_known(3) - words_known(0), 18);
    }

    #[test]
    fn room_reserve_names_an_unclaimed_list_and_a_list_past_the_caps() {
        assert_eq!(Room::reserve(BATCH, HANDLES, 3, WORDS), Err(Refusal::Unheld));
        defer::claim(CBS.map(vk::CommandBuffer::from_raw));
        assert_eq!(Room::reserve(BATCH, HANDLES, 1 << 20, WORDS), Err(Refusal::DeferRoomShort));
        assert!(Room::reserve(BATCH, HANDLES, 3, WORDS).is_ok());
        defer::abandon();
    }
}
