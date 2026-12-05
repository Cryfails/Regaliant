//! Write destinations from the game's bind and sealed packets.
use std::fmt::Write as _;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::gpu::tiling;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op};

use super::{BindTargets, Ctx, PassSlot, Register, StateWitness, Walk, dword, part};
use super::span::PacketSeal;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TargetKind { Color, Depth, Stencil, Cmask, Fmask, Dcc, Htile, Streamout, Gs, TessFactor, OffchipRing }

impl TargetKind {
    const ALL: [Self; 11] = [
        Self::Color, Self::Depth, Self::Stencil, Self::Cmask, Self::Fmask, Self::Dcc,
        Self::Htile, Self::Streamout, Self::Gs, Self::TessFactor, Self::OffchipRing,
    ];
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TargetFact { None, Ranges(Range<u64>) }

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Targets {
    facts: [Option<TargetFact>; TargetKind::ALL.len()],
    preserves_streamout_disable: bool,
}

impl Targets {
    pub(crate) fn complete(&self) -> bool { self.facts.iter().all(Option::is_some) }

    /// Every fact proven: `None`, except the given ranges.
    #[cfg(test)]
    pub(super) fn fixture(ranges: &[(TargetKind, Range<u64>)]) -> Self {
        let mut facts = [const { Some(TargetFact::None) }; TargetKind::ALL.len()];
        for (kind, range) in ranges { facts[*kind as usize] = Some(TargetFact::Ranges(range.clone())); }
        Self { facts, preserves_streamout_disable: true }
    }

    /// The write destinations of one Spot draw, from what the pass proves of it (live key map, round 8). Nothing is
    /// guessed: a destination is `None` only on a proven value, else the draw refuses by name.
    /// - Depth, stencil and HTILE are the target's checked planes, a range each (`Absent`: none). A target with no
    ///   proven depth range, or a range of no length or past the address space, is `write_set_unproven`.
    /// - Colour, CMASK, FMASK and DCC are none only when the draw's CB_TARGET_MASK (0x08e) is a proven 0, else
    ///   `colour_target_unread`.
    /// - Streamout is none only when 0x2e5 and 0x2e6 are proven off and GS, tess factor and the off-chip ring only when
    ///   the stage words 0x290 and 0x2d5 are (`member_off`'s answer: `own_stages` is the ring's, any other refusal the
    ///   streamout's), else `streamout_unproven` or `ring_unproven`.
    pub(super) fn spot(
        planes: Option<crate::gpu::images::CheckedPlanes>, colour_mask: Option<u32>, member_off: Result<(), &'static str>,
    ) -> Result<Self, TargetRefusal> {
        use crate::gpu::images::Plane;
        let planes = planes.ok_or(WriteSetUnproven)?;
        let plane = |plane: Plane| match plane {
            Plane::Absent => Ok(TargetFact::None),
            Plane::Range { base, len } => base.checked_add(len).filter(|_| len != 0).map(|end| TargetFact::Ranges(base..end)).ok_or(WriteSetUnproven),
        };
        if !matches!(planes.depth, Plane::Range { .. }) { return Err(WriteSetUnproven); }
        if colour_mask != Some(0) { return Err(ColourTargetUnread); }
        match member_off {
            Ok(()) => {}
            Err(why) if why == super::span_own::OWN_STAGES => return Err(RingUnproven),
            Err(_) => return Err(StreamoutUnproven),
        }
        let mut facts = [const { Some(TargetFact::None) }; TargetKind::ALL.len()];
        facts[TargetKind::Depth as usize] = Some(plane(planes.depth)?);
        facts[TargetKind::Stencil as usize] = Some(plane(planes.stencil)?);
        facts[TargetKind::Htile as usize] = Some(plane(planes.htile)?);
        Ok(Self { facts, preserves_streamout_disable: true })
    }

    pub(super) fn fact(&self, kind: TargetKind) -> Option<&TargetFact> { self.facts[kind as usize].as_ref() }

    pub(super) fn require_complete(&self) -> Result<(), TargetRefusal> {
        // The only issue-dependent fact at this cut is TG2's streamout proof.
        self.complete().then_some(()).ok_or(StreamoutUnproven)
    }

    /// An issuing draw must own this exact census cut. Later members can
    /// inherit the disable only through the checked packet span.
    pub(super) fn complete_at(&self, epoch: u64, at: u64) -> Result<Self, TargetRefusal> {
        self.complete_streamout(crate::gpu::native_pass::setters::streamout_at(epoch, at))
    }

    fn complete_streamout(&self, disabled_at_issue: bool) -> Result<Self, TargetRefusal> {
        if !disabled_at_issue || !self.preserves_streamout_disable { return Err(StreamoutUnproven); }
        let mut targets = self.clone();
        targets.facts[TargetKind::Streamout as usize] = Some(TargetFact::None);
        targets.require_complete()?;
        Ok(targets)
    }

    #[allow(dead_code)] // The key map consumes these ranges once the proof is complete.
    pub(crate) fn intervals(&self) -> impl Iterator<Item = (TargetKind, Range<u64>)> + '_ {
        TargetKind::ALL.into_iter().zip(&self.facts).filter_map(|(kind, fact)| match fact {
            Some(TargetFact::Ranges(range)) => Some((kind, range.clone())),
            _ => None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetRefusal {
    TargetRecordUnread,
    TargetViewDerived,
    TargetLayoutUnknown,
    TargetMetaUnproven,
    ColourTargetUnread,
    StencilWriteUnread,
    StreamoutUnproven,
    RingUnproven,
    TargetWitnessUnread(&'static str),
    TargetWitnessDiffers(&'static str),
    /// A Spot draw's target planes are not a proven write set (`close_resolver::write_set`).
    WriteSetUnproven,
}

impl TargetRefusal {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::TargetRecordUnread => "target_record_unread",
            Self::TargetViewDerived => "target_view_derived",
            Self::TargetLayoutUnknown => "target_layout_unknown",
            Self::TargetMetaUnproven => "target_meta_unproven",
            Self::ColourTargetUnread => "colour_target_unread",
            Self::StencilWriteUnread => "stencil_write_unread",
            Self::StreamoutUnproven => "streamout_unproven",
            Self::RingUnproven => "ring_unproven",
            Self::TargetWitnessUnread(_) => "target_witness_unread",
            Self::TargetWitnessDiffers(_) => "target_witness_differs",
            Self::WriteSetUnproven => "write_set_unproven",
        }
    }
}

use TargetRefusal::*;

#[allow(dead_code, private_interfaces)] // The key map needs a complete proof.
pub(crate) fn draw_targets(walk: &Walk, bind: Option<&BindTargets>, packets: Option<&PacketSeal>, at: u64) -> Result<Targets, TargetRefusal> {
    seal_targets(walk, bind, packets)?.complete_at(walk.epoch, at)
}

pub(super) fn seal_targets(walk: &Walk, bind: Option<&BindTargets>, packets: Option<&PacketSeal>) -> Result<Targets, TargetRefusal> {
    let pass = walk.values.pass.map_err(|_| TargetRecordUnread)?;
    let bind = bind.filter(|_| pass.valid & PassSlot::TARGETS_READ != 0).ok_or(TargetRecordUnread)?;
    sealed_targets(pass, bind, packets, walk.count)
}

impl BindTargets {
    fn word(&self, index: u32) -> Option<u32> {
        let mut words = self.registers.as_ref()?.chunks_exact(8)
            .filter(|pair| dword(pair, 0) == index);
        let first = dword(words.next()?, 4);
        words.next().is_none().then_some(first)
    }
}

fn range(base: u64, bytes: u64, refusal: TargetRefusal) -> Result<Range<u64>, TargetRefusal> {
    let end = base.checked_add(bytes).filter(|&end| end > base).ok_or(refusal)?;
    Ok(base..end)
}

fn sealed_targets(pass: PassSlot, bind: &BindTargets, packets: Option<&PacketSeal>, draws: usize) -> Result<Targets, TargetRefusal> {
    if pass.colours != [0; 8] { return Err(ColourTargetUnread); }
    let [z, stencil, htile] = bind.bases;
    if z == 0 { return Err(TargetViewDerived); }
    let [0x10, zinfo, 0x11, sinfo] = bind.info else { return Err(TargetRecordUnread); };
    let owner = pass.owners[8];
    let [width, height] = pass.extent;
    let [depth_extent, layers, mips] = bind.dims;
    let slices = layers.checked_mul(if owner.kind & 1 == 0 { 1 } else { 6 }).ok_or(TargetLayoutUnknown)?;
    let swizzle = (zinfo >> 4) & 31;
    // Only the traced 2D/array and cube owner kinds and gfx10 single-sample 64K Z layout.
    if owner.usage != 2 || owner.kind & !9 != 0 || depth_extent != 1
        || zinfo & (1 << 12 | 15) != 3 || swizzle != 24
        || !(1..=16384).contains(&width) || !(1..=16384).contains(&height)
        || !(1..=8192).contains(&slices) || !(1..=width.max(height).ilog2() + 1).contains(&mips)
        || mips != ((zinfo >> 16) & 15) + 1 || z & 0xffff != 0
    {
        return Err(TargetLayoutUnknown);
    }
    let extent = bind.word(0x07).ok_or(TargetRecordUnread)?;
    let view = bind.word(0x02).ok_or(TargetRecordUnread)?;
    let first = view & 0x1fff;
    let last = ((view >> 13) & 0x7ff) | ((view >> 30) << 11);
    if [width, height] != [(extent & 0x3fff) + 1, ((extent >> 16) & 0x3fff) + 1]
        || first > last || last >= slices || ((view >> 26) & 15) >= mips
    {
        return Err(TargetLayoutUnknown);
    }
    let depth = tiling::layout(swizzle, 2, width, height, mips, false).ok_or(TargetLayoutUnknown)?;
    // The dimension, mip and slice bounds above keep layout and size arithmetic in range.
    let depth = range(z, depth.size(slices), TargetLayoutUnknown)?;
    let htile = if zinfo & (1 << 29) == 0 {
        TargetFact::None
    } else {
        if [width, height, slices, mips] != [1024, 1024, 80, 1] || htile == 0 || htile & 0xffff != 0 {
            return Err(TargetMetaUnproven);
        }
        TargetFact::Ranges(range(htile, 80 * 65536, TargetMetaUnproven)?)
    };
    let stencil_aspect = sinfo & 1 != 0;
    if stencil_aspect != (stencil != 0) || u8::from(stencil_aspect) != owner.stencil_present {
        return Err(StencilWriteUnread);
    }
    let preserves_streamout_disable = prove_modes(packets.ok_or(RingUnproven)?, draws, stencil_aspect)?;

    let mut facts = [const { Some(TargetFact::None) }; TargetKind::ALL.len()];
    facts[TargetKind::Depth as usize] = Some(TargetFact::Ranges(depth));
    facts[TargetKind::Htile as usize] = Some(htile);
    facts[TargetKind::Streamout as usize] = None;
    Ok(Targets { facts, preserves_streamout_disable })
}

/// Proof starts with unknown words. Accept only literal, unconditional context writes
/// and packets whose effects on these registers are known. An inherited state is a gap.
fn prove_modes(packets: &PacketSeal, draws: usize, stencil: bool) -> Result<bool, TargetRefusal> {
    use crate::gpu::native_pass::setters::STREAMOUT_REGISTERS;
    const REGISTERS: [u32; 5] = [0x000, 0x200, 0x10b, 0x290, 0x2d5];
    let mut words = [None; REGISTERS.len()];
    let mut seen = 0;
    let mut preserves_streamout_disable = true;
    for (_, packet) in (0..).map_while(|ordinal| packets.packet(ordinal)) {
        let [header, payload @ ..] = packet else { return Err(RingUnproven); };
        if header & 0xc000_00ff != 0xc000_0000 { return Err(RingUnproven); }
        match (header >> 8) & 0xff {
            op::SET_CONTEXT_REG => {
                let [first, values @ ..] = payload else { return Err(RingUnproven); };
                if values.is_empty() || first.checked_add(values.len() as u32).is_none_or(|end| end > 0x2000) {
                    return Err(RingUnproven);
                }
                for index in STREAMOUT_REGISTERS {
                    if index.checked_sub(*first).and_then(|i| values.get(i as usize)).is_some_and(|&word| word != 0) {
                        preserves_streamout_disable = false;
                    }
                }
                for (index, word) in REGISTERS.into_iter().zip(&mut words) {
                    if let Some(value) = index.checked_sub(*first).and_then(|i| values.get(i as usize)) {
                        *word = Some(*value);
                    }
                }
            }
            op::DRAW_INDEX_INDIRECT if payload.len() == 4 => {
                let [render, depth_control, stencil_control, gs_mode, stages] = words;
                if stencil {
                    let safe = matches!((render, depth_control, stencil_control), (Some(r), Some(d), Some(s))
                        if r & 2 == 0 && !part::stencil_consumed(d, s));
                    if !safe { return Err(StencilWriteUnread); }
                }
                // Plain VS mode, with no LS, HS, ES, GS, NGG, or alternate GS mode.
                if gs_mode != Some(0) || !stages.is_some_and(|word| word & !(1 << 23) == 0) {
                    return Err(RingUnproven);
                }
                seen += 1;
            }
            op::NOP if payload.first().is_some_and(|&word| word != DS_MAGIC) => {}
            op::INDEX_BASE if payload.len() == 2 => {}
            op::INDEX_BUFFER_SIZE | op::INDEX_TYPE | op::NUM_INSTANCES if payload.len() == 1 => {}
            op::SET_BASE if payload.len() == 3 && matches!(payload[0], 0 | 1 | 2) => {}
            op::SET_SH_REG | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX if payload.len() >= 2 => {}
            _ => return Err(RingUnproven),
        }
    }
    if seen == 0 || seen != draws { return Err(RingUnproven); }
    Ok(preserves_streamout_disable)
}

// Context indices in the gfx10 depth register image. Both Z bases are checked
// because the old rendering path uses the read base to select the image.
const CORE: [(u32, &str); 8] = [
    (0x14, "z_write_lo"), (0x1c, "z_write_hi"), (0x12, "z_read_lo"), (0x1a, "z_read_hi"),
    (0x07, "extent"), (0x10, "z_info"), (0x11, "stencil_info"), (0x02, "view"),
];
const HTILE: [(u32, &str); 2] = [(0x05, "htile_lo"), (0x1e, "htile_hi")];
const STENCIL: [(u32, &str); 4] = [
    (0x15, "stencil_write_lo"), (0x1d, "stencil_write_hi"),
    (0x13, "stencil_read_lo"), (0x1b, "stencil_read_hi"),
];
const FIELDS: usize = CORE.len() + HTILE.len() + STENCIL.len();
const SEAL_REFUSALS: [TargetRefusal; 8] = [
    TargetRecordUnread, TargetViewDerived, TargetLayoutUnknown, TargetMetaUnproven,
    ColourTargetUnread, StencilWriteUnread, StreamoutUnproven, RingUnproven,
];

#[derive(Clone, Copy)]
pub(super) enum WitnessSite {
    PartHold,
    MemberHold,
    #[allow(dead_code)] // The actual issue call belongs to C2W.41.
    Issue,
}

impl WitnessSite {
    const NAMES: [&str; 3] = ["part_hold", "member_hold", "issue"];
}

#[derive(Default)]
pub(super) struct WitnessCounts {
    // One row per field and hold: equal, different, game unread, witness unread.
    fields: [[[AtomicU64; 4]; FIELDS]; WitnessSite::NAMES.len()],
    checks: [[AtomicU64; 2]; WitnessSite::NAMES.len()],
    seals: [AtomicU64; SEAL_REFUSALS.len()],
}

impl WitnessCounts {
    pub(super) fn note_seal_refusal(&self, reason: TargetRefusal) {
        if let Some(i) = SEAL_REFUSALS.iter().position(|&r| r == reason) {
            self.seals[i].fetch_add(1, Relaxed);
        }
    }

    pub(super) fn render(&self, out: &mut String, label: &str, view: Option<u32>) {
        let view = view.map_or_else(|| "unavailable".to_owned(), |v| v.to_string());
        for (reason, count) in SEAL_REFUSALS.into_iter().zip(&self.seals) {
            let walks = count.load(Relaxed);
            if walks != 0 {
                let _ = writeln!(out, "NPASS C2W_TARGETS label={label} view={view} phase=seal reason={} walks={walks}", reason.name());
            }
        }
        for (site, phase) in WitnessSite::NAMES.into_iter().enumerate() {
            let [checks, covered] = self.checks[site].each_ref().map(|n| n.load(Relaxed));
            if checks == 0 { continue; }
            for ((_, field), counts) in CORE.into_iter().chain(HTILE).chain(STENCIL).zip(&self.fields[site]) {
                let [equal, different, game_unread, witness_unread] = counts.each_ref().map(|n| n.load(Relaxed));
                let unread = game_unread + witness_unread;
                let _ = writeln!(out, "NPASS C2W_TARGETS label={label} view={view} phase={phase} field={field} equal={equal} different={different} unread={unread} game_unread={game_unread} witness_unread={witness_unread} checks={checks} covered={covered}");
            }
        }
    }
}

impl BindTargets {
    fn witness_word(&self, index: u32) -> Option<u32> {
        if self.registers.is_some() { return self.word(index); }
        match (index, self.info) {
            (0x10, [0x10, zinfo, 0x11, _]) => Some(zinfo),
            (0x11, [0x10, _, 0x11, sinfo]) => Some(sinfo),
            _ => None,
        }
    }

    // A tagged address must describe the same allocation as its owner.
    fn owner_word_matches(&self, index: u32, game: u32) -> bool {
        let (base, shift) = match index {
            0x12 | 0x14 => (self.bases[0], 8),
            0x1a | 0x1c => (self.bases[0], 40),
            0x13 | 0x15 => (self.bases[1], 8),
            0x1b | 0x1d => (self.bases[1], 40),
            0x05 => (self.bases[2], 8),
            0x1e => (self.bases[2], 40),
            _ => return true,
        };
        let owner = (base >> shift) as u32;
        base < (1 << 48) && base & 0xff == 0 && game == owner
    }
}

/// Run against the validity-aware snapshot at the caller's current execution
/// boundary. The current holds measure coverage. The emitter must recheck at issue.
pub(super) fn check_targets(bind: Option<&BindTargets>, witness: &mut StateWitness<'_>,
    counts: &WitnessCounts, site: WitnessSite,
) -> Result<(), TargetRefusal> {
    let site = site as usize;
    let mut outcome = Ok(());
    let htile = bind.and_then(|b| b.witness_word(0x10)).is_none_or(|word| word & (1 << 29) != 0);
    let stencil = bind.and_then(|b| b.witness_word(0x11)).is_none_or(|word| word & 1 != 0);
    for (i, (index, field)) in CORE.into_iter().chain(HTILE).chain(STENCIL).enumerate() {
        if (CORE.len()..CORE.len() + HTILE.len()).contains(&i) && !htile
            || i >= CORE.len() + HTILE.len() && !stencil
        { continue; }
        let (cell, result) = match bind.and_then(|b| b.witness_word(index).map(|word| (b, word))) {
            None => (2, Err(TargetWitnessUnread(field))),
            Some((bind, game)) => match witness(Register(Ctx, index)) {
                None => (3, Err(TargetWitnessUnread(field))),
                Some(live) if live == game && bind.owner_word_matches(index, game) =>
                    (0, Ok(())),
                Some(_) => (1, Err(TargetWitnessDiffers(field))),
            },
        };
        counts.fields[site][i][cell].fetch_add(1, Relaxed);
        outcome = outcome.and(result);
    }
    counts.checks[site][0].fetch_add(1, Relaxed);
    if outcome.is_ok() { counts.checks[site][1].fetch_add(1, Relaxed); }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::Owner;

    fn bind(width: u32, height: u32, slices: u32, meta: bool) -> (PassSlot, BindTargets) {
        let mut registers = [0; 0x88];
        let zinfo = 24 << 4 | 3 | (u32::from(meta) << 29);
        for (pair, (index, value)) in registers.chunks_exact_mut(8).zip([
            (0x10u32, zinfo), (0x11, 0), (0x07, (width - 1) | ((height - 1) << 16)), (0x02, (slices - 1) << 13),
        ]) {
            pair[..4].copy_from_slice(&index.to_le_bytes());
            pair[4..].copy_from_slice(&value.to_le_bytes());
        }
        let mut pass = PassSlot { depth: 0x8888, extent: [width, height], valid: 1 | PassSlot::TARGETS_READ, ..Default::default() };
        pass.owners[8] = Owner { usage: 2, ..Default::default() };
        (pass, BindTargets { bases: [0x10000, 0, 0x4000_0000], dims: [1, slices, 1],
            info: [0x10, zinfo, 0x11, 0], registers: Some(registers) })
    }

    fn set(first: u32, value: u32) -> [u32; 3] { [0xc001_6900, first, value] }
    const DRAW: [u32; 5] = [0xc003_2500, 0, 0, 0, 0];

    fn packets(words: Vec<u32>) -> PacketSeal {
        PacketSeal::new((0, 0, 0), 0x1000, 0x1000 + 4 * words.len() as u64, words).unwrap()
    }

    fn modes(stages: u32, mode: u32) -> Vec<u32> {
        [set(0x2d5, stages), set(0x290, mode)].concat()
    }

    #[test]
    fn c2w_targets_layout_and_pending_streamout() {
        let packets = packets([modes(0, 0), DRAW.to_vec()].concat());
        let (pass, owner) = bind(1024, 1024, 80, true);
        let targets = sealed_targets(pass, &owner, Some(&packets), 1).unwrap();
        assert!(!targets.complete());
        assert_eq!(targets.complete_at(7, 0x1000), Err(StreamoutUnproven));
        let complete = targets.complete_streamout(true).unwrap();
        assert_eq!(complete.facts[TargetKind::Streamout as usize], Some(TargetFact::None));
        let with_enable = Targets { preserves_streamout_disable: false, ..targets.clone() };
        assert_eq!(with_enable.complete_streamout(true), Err(StreamoutUnproven));
        assert!(complete.complete());
        for kind in TargetKind::ALL {
            let mut missing = complete.clone();
            missing.facts[kind as usize] = None;
            assert!(!missing.complete(), "missing {kind:?}");
        }
        assert_eq!(targets.intervals().collect::<Vec<_>>(), [
            (TargetKind::Depth, 0x10000..0x14010000),
            (TargetKind::Htile, 0x4000_0000..0x4050_0000),
        ]);
        let (pass, mut owner) = bind(2560, 1440, 1, false);
        let target = sealed_targets(pass, &owner, Some(&packets), 1).unwrap();
        assert_eq!(target.intervals().collect::<Vec<_>>(), [(TargetKind::Depth, 0x10000..0xf10000)]);
        assert_eq!(range(0xf10000, 4, TargetLayoutUnknown).unwrap().start, target.intervals().next().unwrap().1.end);
        let walk = Walk { count: 1, values: super::super::OpenValues { pass: Ok(pass), ..Default::default() }, ..Default::default() };
        assert_eq!(draw_targets(&walk, Some(&owner), Some(&packets), 0x1000), Err(StreamoutUnproven));
        assert_eq!(draw_targets(&walk, None, Some(&packets), 0x1000), Err(TargetRecordUnread));
        owner.dims[0] = 2;
        assert_eq!(sealed_targets(pass, &owner, Some(&packets), 1), Err(TargetLayoutUnknown));
        owner.dims[0] = 1;
        owner.bases[0] = 0;
        assert_eq!(sealed_targets(pass, &owner, Some(&packets), 1), Err(TargetViewDerived));
        owner.bases[0] = u64::MAX & !0xffff;
        assert_eq!(sealed_targets(pass, &owner, Some(&packets), 1), Err(TargetLayoutUnknown));
        let (mut pass, owner) = bind(2560, 1440, 1, true);
        assert_eq!(sealed_targets(pass, &owner, Some(&packets), 1), Err(TargetMetaUnproven));
        pass.colours[7] = 1;
        assert_eq!(sealed_targets(pass, &owner, Some(&packets), 1), Err(ColourTargetUnread));
    }

    #[test]
    fn c2w_tg2_streamout_requires_a_current_cut_and_preserves_cost_when_unarmed() {
        use crate::gpu::native_pass::setters;
        const CHILD: &str = "NPASS_STREAMOUT_FIXTURE";
        if std::env::var_os(CHILD).is_none() {
            let module = module_path!().split_once("::").unwrap().1;
            let test = format!("{module}::c2w_tg2_streamout_requires_a_current_cut_and_preserves_cost_when_unarmed");
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test, "--nocapture"]).env(CHILD, "1")
                .env("DS_NATIVE_PASS_HOOKS", "1").env("DS_NATIVE_PASS", "0").output().unwrap();
            assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr));
            return;
        }

        crate::hle::kernel::time::init_fixture(4_000_000_000);
        const EPOCH: u64 = 7;
        const AT: u64 = 0x1000;
        let (pass, owner) = bind(1024, 1024, 80, true);
        let safe = packets([modes(0, 0), DRAW.to_vec()].concat());
        let enabled = packets([modes(0, 0), set(0x2e5, 1).to_vec(), DRAW.to_vec()].concat());
        let safe = sealed_targets(pass, &owner, Some(&safe), 1).unwrap();
        let enabled = sealed_targets(pass, &owner, Some(&enabled), 1).unwrap();
        setters::cut(EPOCH, 200, 200, 208);
        {
            let _recording = setters::streamout_scope();
            {
                let _packet = setters::streamout_packet(op::SET_CONTEXT_REG, 0xc002_6900, AT - 16);
                setters::streamout_write(crate::gpu::cp::Space::Ctx, 0x2e5, Some(0));
                setters::streamout_write(crate::gpu::cp::Space::Ctx, 0x2e6, Some(0));
            }
            {
                let _draw = setters::streamout_packet(op::DRAW_INDEX_INDIRECT, DRAW[0], AT);
                let complete = safe.complete_at(EPOCH, AT).unwrap();
                assert_eq!(complete.facts[TargetKind::Streamout as usize], Some(TargetFact::None));
                assert_eq!(enabled.complete_at(EPOCH, AT), Err(StreamoutUnproven));
                assert_eq!(safe.complete_at(EPOCH + 1, AT), Err(StreamoutUnproven));
                assert_eq!(safe.complete_at(EPOCH, AT + 4), Err(StreamoutUnproven));
            }
            assert_eq!(safe.complete_at(EPOCH, AT), Err(StreamoutUnproven));
            for _ in 0..2 {
                let _update = setters::streamout_packet(0x34, 0xc000_3400, AT);
            }
            let _draw = setters::streamout_packet(op::DRAW_INDEX_INDIRECT, DRAW[0], AT);
            assert_eq!(safe.complete_at(EPOCH, AT), Err(StreamoutUnproven));
        }
        setters::cut(EPOCH, 208, 200, 208);
        let _update = setters::streamout_packet(0x34, 0xc000_3400, AT);
        let mut row = String::new();
        setters::render_streamout_cost(&mut row, "A", EPOCH);
        assert!(row.starts_with("NPASS STREAMOUT_CENSUS_COST label=A calls=7 "), "{row}");
        assert!(row.ends_with(" opcode_34=2\n"), "{row}");

        let _recording = setters::streamout_scope();
        {
            let _packet = setters::streamout_packet(op::SET_CONTEXT_REG, 0xc002_6901, AT - 16);
            setters::cut(EPOCH + 1, 300, 300, 308);
            setters::streamout_write(crate::gpu::cp::Space::Ctx, 0x2e5, Some(0));
            setters::streamout_write(crate::gpu::cp::Space::Ctx, 0x2e6, Some(0));
        }
        let _draw = setters::streamout_packet(op::DRAW_INDEX_INDIRECT, DRAW[0], AT);
        assert_eq!(safe.complete_at(EPOCH + 1, AT), Err(StreamoutUnproven));
        setters::streamout_stop();
    }

    #[test]
    fn c2w_targets_witness_distinguishes_write_high_zero_and_unread() {
        let (_, mut owner) = bind(2560, 1440, 1, false);
        let mut expected = owner.registers.unwrap();
        for (pair, (index, value)) in expected.chunks_exact_mut(8).skip(4).zip([
            (0x14u32, 0x100u32), (0x1c, 0), (0x12, 0x100), (0x1a, 0),
        ]) {
            pair[..4].copy_from_slice(&index.to_le_bytes());
            pair[4..].copy_from_slice(&value.to_le_bytes());
        }
        owner.registers = Some(expected);
        let counts = WitnessCounts::default();
        let check = |owner: &BindTargets, high: Option<u32>| {
            check_targets(Some(owner), &mut |key| match key {
                Register(Ctx, 0x1c) => high,
                Register(Ctx, index) => owner.word(index),
                _ => panic!("unexpected witness"),
            }, &counts, WitnessSite::PartHold)
        };
        assert_eq!(check(&owner, Some(0)), Ok(()));
        assert_eq!(check(&owner, Some(1)), Err(TargetWitnessDiffers("z_write_hi")));
        assert_eq!(check(&owner, None), Err(TargetWitnessUnread("z_write_hi")));
        owner.registers.as_mut().unwrap()[40] = 0xff;
        assert_eq!(check(&owner, Some(0)), Err(TargetWitnessUnread("z_write_hi")));
        let mut out = String::new();
        counts.render(&mut out, "N", Some(6));
        assert!(out.contains("phase=part_hold field=z_write_hi equal=1 different=1 unread=2 game_unread=1 witness_unread=1 checks=4 covered=1"));
        assert!(out.contains("phase=part_hold field=z_read_hi equal=4 different=0 unread=0"));
    }

    #[test]
    fn c2w_targets_stencil_and_ring_words_must_reach_each_draw() {
        let stencil = |render, control| [set(0, render), set(0x200, control), set(0x10b, 0)].concat();
        for (render, control, want) in [(0, 0x0070_0781, Ok(())), (2, 0, Err(StencilWriteUnread)), (0, 1, Err(StencilWriteUnread))] {
            let packets = packets([modes(0, 0), stencil(render, control), DRAW.to_vec()].concat());
            assert_eq!(prove_modes(&packets, 1, true).map(|_| ()), want);
        }
        let safe = [modes(0, 0), DRAW.to_vec()].concat();
        assert_eq!(prove_modes(&packets(safe.clone()), 1, true), Err(StencilWriteUnread));
        for (stages, mode) in [(1 << 2, 0), (1 << 5, 0), (1 << 13, 0), (0, 3)] {
            let packets = packets([safe.clone(), modes(stages, mode), DRAW.to_vec()].concat());
            assert_eq!(prove_modes(&packets, 2, false), Err(RingUnproven));
        }
        assert_eq!(prove_modes(&packets(DRAW.to_vec()), 1, false), Err(RingUnproven));
        assert_eq!(prove_modes(&packets([safe, vec![0xc000_1200, 0], DRAW.to_vec()].concat()), 2, false), Err(RingUnproven));
    }

    // -- Targets::spot: the write destinations of one Spot draw --

    use crate::gpu::images::{CheckedPlanes, Plane};

    fn planes(depth: Plane, stencil: Plane, htile: Plane) -> Option<CheckedPlanes> { Some(CheckedPlanes { depth, stencil, htile }) }
    const Z: Plane = Plane::Range { base: 0x10_0000, len: 0x4000 };

    #[test]
    fn spot_targets_are_the_checked_planes_and_none_only_on_a_proven_value() {
        let targets = Targets::spot(planes(Z, Plane::Absent, Plane::Range { base: 0x20_0000, len: 0x100 }), Some(0), Ok(())).unwrap();
        assert!(targets.complete());
        assert_eq!(targets.fact(TargetKind::Depth), Some(&TargetFact::Ranges(0x10_0000..0x10_4000)));
        assert_eq!(targets.fact(TargetKind::Stencil), Some(&TargetFact::None));
        assert_eq!(targets.fact(TargetKind::Htile), Some(&TargetFact::Ranges(0x20_0000..0x20_0100)));
        for kind in [TargetKind::Color, TargetKind::Cmask, TargetKind::Fmask, TargetKind::Dcc, TargetKind::Streamout, TargetKind::Gs,
            TargetKind::TessFactor, TargetKind::OffchipRing]
        {
            assert_eq!(targets.fact(kind), Some(&TargetFact::None), "{kind:?}");
        }
        // The same intervals the provider hands 7B.
        assert_eq!(targets.intervals().map(|(_, range)| range).collect::<Vec<_>>(), vec![0x10_0000..0x10_4000, 0x20_0000..0x20_0100]);
    }

    #[test]
    fn a_spot_target_that_is_not_proven_refuses_by_a_named_reason_and_is_never_guessed_none() {
        let ok = planes(Z, Plane::Absent, Plane::Absent);
        // No planes read, no depth range, a range of no length, one past the address space.
        assert_eq!(Targets::spot(None, Some(0), Ok(())), Err(WriteSetUnproven));
        assert_eq!(Targets::spot(planes(Plane::Absent, Plane::Absent, Plane::Absent), Some(0), Ok(())), Err(WriteSetUnproven));
        assert_eq!(Targets::spot(planes(Plane::Range { base: 0x1000, len: 0 }, Plane::Absent, Plane::Absent), Some(0), Ok(())), Err(WriteSetUnproven));
        assert_eq!(Targets::spot(planes(Z, Plane::Range { base: u64::MAX, len: 2 }, Plane::Absent), Some(0), Ok(())), Err(WriteSetUnproven));
        assert_eq!(Targets::spot(planes(Z, Plane::Absent, Plane::Range { base: 0x1000, len: 0 }), Some(0), Ok(())), Err(WriteSetUnproven));
        // Colour is none only on a proven 0 of CB_TARGET_MASK.
        assert_eq!(Targets::spot(ok, None, Ok(())), Err(ColourTargetUnread));
        assert_eq!(Targets::spot(ok, Some(0xf), Ok(())), Err(ColourTargetUnread));
        // Streamout and the stage words: the own stages are the ring's, any other refusal the streamout's.
        assert_eq!(Targets::spot(ok, Some(0), Err(super::super::span_own::OWN_STAGES)), Err(RingUnproven));
        assert_eq!(Targets::spot(ok, Some(0), Err("own_streamout")), Err(StreamoutUnproven));
        assert_eq!(Targets::spot(ok, Some(0), Ok(())).map(|targets| targets.complete()), Ok(true));
        assert_eq!(WriteSetUnproven.name(), "write_set_unproven");
    }
}
