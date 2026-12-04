//! C2's recorder-local preflight and issue contract. The caller owns the old
//! rendering claim, and its batch retains all issued handles and SGPR storage.

use std::ops::Range;

use super::{counts::{C2Phase, C2Price}, record::{DrawWords, Family}};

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
                Preflight::Prepared(Prepared { tag, family, members, last: None, reservation })
            }
        }
    })
}

impl<R> Prepared<R> {
    /// C3 supplies the member claim. A failed claim has no emission. Expand
    /// the five settled words only on the successful side of the claim.
    pub(in crate::gpu::native_pass) fn issue(
        &mut self, tag: Tag, member: usize, words: DrawWords, price: &mut C2Price, claim: impl FnOnce() -> bool,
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
        price.phase(C2Phase::Issue, |price| {
            if !claim() { return RuntimeRoute::ClaimLost; }
            let first_member = self.last.is_none();
            self.last = Some(member);
            let (count, instances, first, vertex, instance) = words.expanded();
            emit(&mut self.reservation, super::draw::Draw::Expanded(count, instances, first, vertex, instance), price);
            price.emitted(first_member, self.family);
            RuntimeRoute::Issued
        })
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
        let native = prepared.issue(TAG, 5, draw, &mut price, || claim_native(&consumed), |_, draw, _| {
            assert!(!issued.replace(true));
            assert_eq!(consumed.load(Relaxed), 0x11);
            assert_eq!(draw, Draw::Expanded(10, 4, 8, -9, 0x4000_0320));
        });
        assert!(issued.get());
        assert_eq!(native, RuntimeRoute::Issued);
        let old = preflight::<()>(TAG, 6..7, BATCH, CLEAR, || Ok((BATCH, None)));
        assert!(matches!(old, Preflight::Refused(Refusal::Capacity)));
        assert_eq!(prepared.issue(TAG, 6, draw, &mut price, || claim_native(&consumed), |_, _, _| panic!()), RuntimeRoute::ClaimLost);
        assert_eq!(prepared.issue(TAG, 5, draw, &mut price, || panic!(), |_, _, _| panic!()), RuntimeRoute::ClaimLost);
        assert_eq!(prepared.issue(Tag { recording: 13, ..TAG }, 6, draw, &mut price, || panic!(), |_, _, _| panic!()), RuntimeRoute::Old);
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
}
