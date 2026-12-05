//! Write destinations from the game's bind and sealed packets.
use std::ops::Range;

use crate::gpu::tiling;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op};

use super::{BindTargets, PassSlot, Walk, dword, part};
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
}

impl Targets {
    pub(crate) fn complete(&self) -> bool { self.facts.iter().all(Option::is_some) }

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
        }
    }
}

use TargetRefusal::*;

#[allow(private_interfaces)]
pub(crate) fn draw_targets(walk: &Walk, bind: Option<&BindTargets>, packets: Option<&PacketSeal>) -> Result<Targets, TargetRefusal> {
    let pass = walk.values.pass.map_err(|_| TargetRecordUnread)?;
    let bind = bind.filter(|_| pass.valid & PassSlot::TARGETS_READ != 0).ok_or(TargetRecordUnread)?;
    let proof = sealed_targets(pass, bind, packets, walk.count)?;
    // TG2 must close the streamout gap with ordered game evidence at issue.
    if !proof.complete() { return Err(StreamoutUnproven); }
    Ok(proof)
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
    let [_, layers, mips] = bind.dims;
    let slices = layers.checked_mul(if owner.kind & 1 == 0 { 1 } else { 6 }).ok_or(TargetLayoutUnknown)?;
    let swizzle = (zinfo >> 4) & 31;
    // Only the traced 2D/array and cube owner kinds and gfx10 single-sample 64K Z layout.
    if owner.usage != 2 || owner.kind & !9 != 0 || zinfo & 15 != 3 || swizzle != 24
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
    prove_modes(packets.ok_or(RingUnproven)?, draws, stencil_aspect)?;

    let mut facts = [const { Some(TargetFact::None) }; TargetKind::ALL.len()];
    facts[TargetKind::Depth as usize] = Some(TargetFact::Ranges(depth));
    facts[TargetKind::Htile as usize] = Some(htile);
    facts[TargetKind::Streamout as usize] = None;
    Ok(Targets { facts })
}

/// Proof starts with unknown words. Accept only literal, unconditional context writes
/// and packets whose effects on these registers are known. An inherited state is a gap.
fn prove_modes(packets: &PacketSeal, draws: usize, stencil: bool) -> Result<(), TargetRefusal> {
    const REGISTERS: [u32; 5] = [0x000, 0x200, 0x10b, 0x290, 0x2d5];
    let mut words = [None; REGISTERS.len()];
    let mut seen = 0;
    for (_, packet) in (0..).map_while(|ordinal| packets.packet(ordinal)) {
        let [header, payload @ ..] = packet else { return Err(RingUnproven); };
        if header & 0xc000_00ff != 0xc000_0000 { return Err(RingUnproven); }
        match (header >> 8) & 0xff {
            op::SET_CONTEXT_REG => {
                let [first, values @ ..] = payload else { return Err(RingUnproven); };
                if values.is_empty() || first.checked_add(values.len() as u32).is_none_or(|end| end > 0x2000) {
                    return Err(RingUnproven);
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
    Ok(())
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
        assert_eq!(targets.intervals().collect::<Vec<_>>(), [
            (TargetKind::Depth, 0x10000..0x14010000),
            (TargetKind::Htile, 0x4000_0000..0x4050_0000),
        ]);
        let (pass, mut owner) = bind(2560, 1440, 1, false);
        let target = sealed_targets(pass, &owner, Some(&packets), 1).unwrap();
        assert_eq!(target.intervals().collect::<Vec<_>>(), [(TargetKind::Depth, 0x10000..0xf10000)]);
        assert_eq!(range(0xf10000, 4, TargetLayoutUnknown).unwrap().start, target.intervals().next().unwrap().1.end);
        let walk = Walk { count: 1, values: super::super::OpenValues { pass: Ok(pass), ..Default::default() }, ..Default::default() };
        assert_eq!(draw_targets(&walk, Some(&owner), Some(&packets)), Err(StreamoutUnproven));
        assert_eq!(draw_targets(&walk, None, Some(&packets)), Err(TargetRecordUnread));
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
    fn c2w_targets_stencil_and_ring_words_must_reach_each_draw() {
        let stencil = |render, control| [set(0, render), set(0x200, control), set(0x10b, 0)].concat();
        for (render, control, want) in [(0, 0x0070_0781, Ok(())), (2, 0, Err(StencilWriteUnread)), (0, 1, Err(StencilWriteUnread))] {
            let packets = packets([modes(0, 0), stencil(render, control), DRAW.to_vec()].concat());
            assert_eq!(prove_modes(&packets, 1, true), want);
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
}
