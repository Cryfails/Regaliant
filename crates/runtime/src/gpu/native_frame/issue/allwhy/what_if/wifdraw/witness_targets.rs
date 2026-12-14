//! Draw target fixtures feed synthetic registers and retained image state into the
//! same target and attachment producers used by WhatIf replay.

use super::*;
#[path = "witness_fixdrawsb.rs"]
pub(crate) mod fixdrawsb;
#[path = "witness_fixm4gapb.rs"]
mod fixm4gapb;
#[path = "witness_fixm4gapc.rs"]
mod fixm4gapc;
use crate::gpu::native_frame::{
    compute::At,
    issue::allwhy::{
        Evidence,
        what_if::{
            Outcome, Scope,
            wifdraw::{Visit, test_checks},
        },
    },
    issue::seam::fakes::{HoleList, NoteRecorder, OneRun},
    regs::Space,
};

const AT: At = At {
    queue: 0,
    submit: 0,
    seq: 0,
    packet: 0,
};
const COLOR: u64 = 0x10_0000;
const DEPTH: u64 = 0x20_0000;
const STENCIL: u64 = 0x30_0000;
const COLOR_META: u64 = 0x40_0000;
const DEPTH_META: u64 = 0x50_0000;
const SIDE: u32 = 64;
const FULL: CoverRect = (0, 0, SIDE, SIDE);

pub(in crate::gpu::native_frame) fn owns(owner: &str) -> bool {
    owner.split_once("::").is_some_and(|(file, _)| {
        matches!(
            file,
            "images/target_spec.rs"
                | "images/attachment.rs"
                | "images/colorproof.rs"
                | "images/depthproof.rs"
                | "images/refill.rs"
                | "images/planes.rs"
        )
    })
}

pub(in crate::gpu::native_frame) fn collect(record: &mut dyn FnMut(&Scope)) {
    color_registers(record);
    depth_registers(record);
    attachment_state(record);
    non_attachment_views(record);
    clear_claims(record);
    target_preflights(record);
    import_preflight_cases(record);
    target_binds(record);
    materialization(record);
    creation(record);
}

fn observe(f: impl FnOnce(&mut Visit<'_>)) -> Scope {
    let mut scope = Scope::default();
    f(&mut Visit {
        at: AT,
        scope: &mut scope,
    });
    scope
}

fn assert_verdict(scope: &Scope, rule: &str, expected: bool) {
    let checks = test_checks(scope, AT, rule);
    assert!(checks.iter().any(|(_, outcome, _)| {
        matches!(outcome, Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. } if *pass == expected)
    }), "{rule}: expected {expected}, saw {checks:?}");
}

fn write(regs: &mut Regs, address: u32, word: u32) {
    regs.set(Space::Ctx, (address - 0x28000) / 4, word);
}

fn color_regs() -> Regs {
    let mut regs = Regs::new();
    // Gfx103 CB_FORMAT_8_8_8_8 UNORM, SW_64KB_R_X and RESOURCE_TYPE_2D.
    write(&mut regs, 0x28c60, (COLOR >> 8) as u32);
    write(&mut regs, 0x28c70, 10 << 2);
    write(&mut regs, 0x28ec0, ((SIDE - 1) << 14) | (SIDE - 1));
    write(&mut regs, 0x28ee0, (27 << 14) | (1 << 24) | (1 << 30));
    write(&mut regs, 0x28c94, (COLOR_META >> 8) as u32);
    regs
}

fn depth_regs(stencil: bool, htile: bool) -> Regs {
    let mut regs = Regs::new();
    // Gfx103 Z_32_FLOAT, optional STENCIL_8, SW_64KB_Z_X and aligned HTILE.
    write(&mut regs, 0x28040, 3 | (24 << 4) | (u32::from(htile) << 29));
    write(
        &mut regs,
        0x28044,
        u32::from(stencil) | (24 << 4) | (1 << 29),
    );
    write(&mut regs, 0x28048, (DEPTH >> 8) as u32);
    write(&mut regs, 0x2804c, (STENCIL >> 8) as u32);
    write(&mut regs, 0x2801c, ((SIDE - 1) << 16) | (SIDE - 1));
    write(&mut regs, 0x28014, (DEPTH_META >> 8) as u32);
    write(&mut regs, 0x28abc, 1 << 18);
    write(&mut regs, 0x2802c, 0.375_f32.to_bits());
    regs
}

fn color_registers(record: &mut dyn FnMut(&Scope)) {
    let emit = |regs: &Regs, record: &mut dyn FnMut(&Scope)| {
        let scope = observe(|visit| what_if_target_spec(regs, Some(0), visit));
        record(&scope);
        scope
    };
    let mut regs = color_regs();
    assert_verdict(&emit(&regs, record), "draw.target.description", true);
    for format in 0..32 {
        for number in 0..8 {
            for swap in 0..4 {
                write(&mut regs, 0x28c70, format << 2 | number << 8 | swap << 11);
                let scope = emit(&regs, record);
                assert_verdict(&scope, "draw.target.bound", format != 0);
                // 8_8_8_8 UNORM is a Vulkan format; 32 bit USCALED has no conversion in the sources (covcb2t2r2b: 8_8_8_8 SSCALED is the
                // unsigned element with the CB's conversion, so it binds).
                if (format, number, swap) == (10, 0, 0) || (format, number, swap) == (10, 3, 0) || (format, number, swap) == (4, 2, 0) {
                    assert_verdict(&scope, "draw.color.bind_format", format == 10);
                }
            }
        }
    }
    write(&mut regs, 0x28c70, 10 << 2);
    for (address, shift, encodings, rule) in [
        (0x28c70, 0, 4, "draw.color.endian"),
        (0x28c6c, 26, 16, "draw.color.view_mip"),
        (0x28ec0, 28, 16, "draw.color.max_mip"),
        (0x28ee0, 24, 4, "draw.color.resource_type"),
        (0x28ee0, 14, 32, "draw.color.sw_mode"),
    ] {
        let before = ctx_reg(&regs, address);
        let mask = (encodings - 1) << shift;
        for value in 0..encodings {
            write(&mut regs, address, before & !mask | value << shift);
            // MIP_LEVEL must be inside the chain (MAX_MIP is 0 here: only level 0); the chain MAX_MIP must fit the 64 texel extent
            // (covcb2t2m R4: floor(log2(64)) + 1 = 7 levels, so 0..=6) with one sample.
            let passed = match address {
                // Every COLOR_SW_MODE is named (covcb2t2r2b): the guest sync, not the decode, refuses the modes with no layout.
                _ if rule == "draw.color.sw_mode" => true,
                // RESOURCE_TYPE 0, 1 and 2 (a volume since covcb2t2r2a, 19ccee6f6) are the image rule's; 3 names no PAL image type.
                0x28ee0 => value != 3,
                0x28ec0 => value <= SIDE.ilog2(),
                // 8_8_8_8 UNORM STD: 8IN16 and 8IN32 permute its byte channels (covcb2t2r); 8IN64 does not.
                0x28c70 => value <= 2,
                _ => value == 0,
            };
            assert_verdict(&emit(&regs, record), rule, passed);
        }
        write(&mut regs, address, before);
    }
    for first in [0, 1, 3071, 4096, 8191] {
        for last in [0, 1, 3071, 4096, 8191] {
            write(&mut regs, 0x28c6c, first | (last << 13));
            assert_verdict(
                &emit(&regs, record),
                "draw.color.slice_order",
                last >= first,
            );
        }
    }
    write(&mut regs, 0x28c6c, 0);
    for samples in 0..8 {
        for fragments in 0..4 {
            write(&mut regs, 0x28c74, samples << 12 | fragments << 15);
            for flags in 0..4 {
                write(&mut regs, 0x28c70, (10 << 2) | flags << 13);
                let scope = emit(&regs, record);
                assert_verdict(
                    &scope,
                    "draw.color.sample_fragment_match",
                    samples == fragments,
                );
            }
        }
    }
    regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    for (base, dcc) in [(COLOR, COLOR_META), (COLOR + 0x100, 0)] {
        write(&mut regs, 0x28c60, (base >> 8) as u32);
        write(&mut regs, 0x28c94, (dcc >> 8) as u32);
        let scope = emit(&regs, record);
        assert_verdict(&scope, "draw.color.base", base == COLOR);
        assert_verdict(&scope, "draw.color.dcc_base", dcc != 0);
    }

    // AddrLib's baseAlign is the block size. Unknown modes are refused by
    // the later layout gate. They have only the zero-address test here.
    for mode in 0..32 {
        let mut base_regs = color_regs();
        let a3 = ctx_reg(&base_regs, 0x28ee0);
        write(&mut base_regs, 0x28ee0, (a3 & !(31 << 14)) | (mode << 14));
        for offset in [0, 0x100, 0x1000, 0x10000] {
            write(&mut base_regs, 0x28c60, if offset == 0 { 0 } else { ((COLOR + offset) >> 8) as u32 });
            let alignment = match mode {
                4..=7 | 20..=23 => 0x1000,
                8..=11 | 16..=19 | 24..=27 => 0x10000,
                _ => 0x100,
            };
            assert_verdict(&emit(&base_regs, record), "draw.color.base", offset != 0 && offset % alignment == 0);
        }
    }

    regs = color_regs();
    // DCC_ENABLE (bit 28) names the DCC plane; FAST_CLEAR (13) and COMPRESSION (14) name the CMASK and FMASK planes: a base word is read only for a plane its
    // flag names (`colorproof::aux_planes`, covcb2m), so all three flags bind all four planes.
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28) | (1 << 13) | (1 << 14));
    let planes = [0x28c60, 0x28c7c, 0x28c84, 0x28c94];
    let names = ["colour", "cmask", "fmask", "dcc"];
    for (i, address) in planes.into_iter().enumerate() {
        write(
            &mut regs,
            address,
            ((COLOR + i as u64 * 0x10_0000) >> 8) as u32,
        );
    }
    let separated = emit(&regs, record);
    assert_verdict(&separated, "draw.target.description", true);
    for (i, address) in planes.into_iter().enumerate() {
        for j in i + 1..planes.len() {
            let rule = format!("target_ranges_overlap:{}+{}", names[i], names[j]);
            assert_verdict(&separated, &rule, true);
            let mut overlapping = regs.clone();
            write(&mut overlapping, planes[j], ctx_reg(&regs, address));
            let scope = emit(&overlapping, record);
            assert_verdict(&scope, &rule, false);
            assert_verdict(&scope, "draw.target.description", false);
        }
    }
}

fn depth_registers(record: &mut dyn FnMut(&Scope)) {
    let emit = |regs: &Regs, record: &mut dyn FnMut(&Scope)| {
        let scope = observe(|visit| what_if_target_spec(regs, None, visit));
        record(&scope);
        scope
    };
    let mut regs = depth_regs(false, false);
    for z in 0..4 {
        for stencil in 0..2 {
            write(&mut regs, 0x28040, z | (24 << 4));
            write(&mut regs, 0x28044, stencil | (24 << 4));
            let scope = emit(&regs, record);
            assert_verdict(&scope, "draw.target.bound", z != 0 || stencil != 0);
            if z != 0 || stencil != 0 {
                // Every bound pair maps (the stencil alone as S8_UINT since covdbz4).
                assert_verdict(
                    &scope,
                    "draw.depth.bind_format",
                    true,
                );
            }
        }
    }
    regs = depth_regs(true, false);
    for (register, shift, rule) in [
        (0x28008, 26, "draw.depth.view_mip"),
        (0x28040, 16, "draw.depth.max_mip"),
    ] {
        let before = ctx_reg(&regs, register);
        for mip in 0..16 {
            write(&mut regs, register, before | mip << shift);
            // DB_DEPTH_VIEW.MIPID (inside the chain: MAXMIP 0, so level 0 only) and DB_Z_INFO.MAXMIP (the chain fits the extent).
            assert_verdict(&emit(&regs, record), rule, if register == 0x28040 { mip <= SIDE.ilog2() } else { mip == 0 });
        }
        write(&mut regs, register, before);
    }
    for first in [0, 1, 2047, 4096, 8191] {
        for last in [0, 1, 2047, 4096, 8191] {
            write(
                &mut regs,
                0x28008,
                first | (last & 0x7ff) << 13 | (last >> 11) << 30,
            );
            assert_verdict(
                &emit(&regs, record),
                "draw.depth.slice_order",
                last >= first,
            );
        }
    }
    write(&mut regs, 0x28008, 0);
    for (address, base, rule) in [
        (0x28048, DEPTH, "draw.depth.base"),
        (0x2804c, STENCIL, "draw.stencil.base"),
    ] {
        for offset in [0, 0x100, 0x10000] {
            write(&mut regs, address, ((base + offset) >> 8) as u32);
            assert_verdict(&emit(&regs, record), rule, offset != 0x100);
        }
        write(&mut regs, address, (base >> 8) as u32);
    }

    regs = depth_regs(true, true);
    let separated = emit(&regs, record);
    for (first, second, rule) in [
        (0x28048, 0x2804c, "depth+stencil"),
        (0x28048, 0x28014, "depth+HTILE"),
        (0x2804c, 0x28014, "stencil+HTILE"),
    ] {
        assert_verdict(&separated, rule, true);
        let mut overlapping = regs.clone();
        write(&mut overlapping, second, ctx_reg(&regs, first));
        assert_verdict(&emit(&overlapping, record), rule, false);
    }

    write(&mut regs, 0x28048, 0);
    let stopped = emit(&regs, record);
    assert_verdict(&stopped, "draw.depth.base", false);
    assert_eq!(test_checks(&stopped, AT, "draw.stencil.base"),
        [(8, Outcome::Unresolved("earlier_target_predicate_refused"), Some(STENCIL))]);
}

fn color_entry(t: TargetSpec) -> Entry {
    let mut entry = refill::entry(
        t.base,
        refill::layout_of(t.sw_mode, 56, t.width, t.height, 1, t.layers),
        t.format,
        Made::Color,
        1,
        t.layers,
    );
    entry.samples = t.samples;
    entry
}

fn depth_entry(t: TargetSpec, regs: &Regs) -> Entry {
    let bytes = if t.format == vk::Format::D16_UNORM {
        14
    } else {
        56
    };
    let mut entry = refill::entry(
        t.base,
        refill::layout_of(t.sw_mode, bytes, t.width, t.height, 1, t.layers),
        t.format,
        Made::Depth,
        1,
        t.layers,
    );
    entry.samples = t.samples;
    let stencil = t
        .stencil
        .then(|| stencil_bytes(&t, ctx_reg(regs, 0x28044), t.stencil_base).unwrap());
    let meta = t.compressed.then(|| htile_bind(regs, &t));
    let layout = DepthLayout::for_target(&t, meta.as_ref(), stencil).unwrap();
    let range = layout.dz().range();
    entry.range = Some((range.base, range.len));
    entry.stencil = stencil.map(|r| (r.base, r.len));
    if t.stencil {
        entry.aspect |= vk::ImageAspectFlags::STENCIL;
    }
    entry.depth_layout = Some(layout);
    entry
}

struct Rig(NativeImages);

impl Rig {
    fn new() -> Self {
        let mut images = NativeImages::new();
        images.refills.transfer_caps = Some(TransferCaps::default());
        Self(images)
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        // Fixture entries have no owned Vulkan handles.
        drop(self.0.depth_bindings.lent.entries());
        self.0.active.surfaces.clear();
        self.0.contents.parked.clear();
        self.0.retirement.graveyard.clear();
        self.0.retirement.doomed.clear();
    }
}

fn surface(t: TargetSpec) -> Surface {
    Surface {
        base: t.base,
        image: vk::Image::null(),
        view: vk::ImageView::null(),
        format: t.format,
        extent: vk::Extent3D {
            width: t.width,
            height: t.height,
            depth: 1,
        },
        aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR,
    }
}

pub(in crate::gpu::native_frame) fn seal_plane_base_fixtures() -> rdna::seal::WitnessBatch {
    let mut scope = Scope::seal_fixture();
    let mut visit = Visit { at: AT, scope: &mut scope };
    super::super::target_spec::depthproof::what_if_planes(&Regs::unwritten(), &mut visit);
    for slot in 0..8 {
        super::super::target_spec::colorproof::what_if_planes(&Regs::unwritten(), slot, &mut visit);
    }

    let mut known = Regs::unwritten();
    write(&mut known, 0x28048, 0x100);
    write(&mut known, 0x28068, 0);
    super::super::target_spec::depthproof::what_if_planes(&known, &mut visit);
    let outcomes = test_checks(&scope, AT, "draw.depth.base");
    let passes: Vec<_> = outcomes.into_iter().filter_map(|(_, outcome, address)| match outcome {
        Outcome::Assumed { pass, .. } if address == Some(0x10000) => Some(pass),
        _ => None,
    }).collect();
    assert!(passes.len() >= 3 && passes.iter().all(|pass| *pass));
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_completed_depth_fixture() -> rdna::seal::WitnessBatch {
    let mut rig = Rig::new();
    let regs = depth_regs(false, true);
    let target = depth_target_spec(&regs).unwrap();
    let mut entry = depth_entry(target, &regs);
    cached_view(&mut entry, target);
    rig.0.surf_insert(DEPTH, entry);
    let mut scope = Scope::seal_fixture();
    let arena = OneRun { base: DEPTH, bytes: Vec::new(), save_holes: Vec::new() };
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
    let mut visit = Visit { at: AT, scope: &mut scope };
    assert!(rig.0.bind_depth_with::<true, true>(&mut io, &regs, false, Some(&mut visit)).is_ok());
    rig.0.refill_mark(GuestRange { base: DEPTH, len: 1 });
    let refused = rig.0.bind_depth_with::<true, true>(&mut io, &regs, false, Some(&mut visit));
    assert_eq!(refused.err(), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    let batch = scope.take_sealed();
    let outcomes: Vec<_> = batch.events().map(|(event, _, _)| event.outcome()).collect();
    assert_eq!(outcomes, [rdna::seal::Outcome::Pass, rdna::seal::Outcome::Fail]);
    batch
}

pub(in crate::gpu::native_frame) fn seal_attachment_cell_fixture() -> rdna::seal::WitnessBatch {
    let mut rig = Rig::new();
    let target = color_target_spec(&color_regs(), 0).unwrap();
    let actual = surface(target);
    rig.0.surf_insert(COLOR, color_entry(target));
    let cell = (COLOR, 0, 0);
    let left = (0, 0, SIDE / 2, SIDE);
    let end = Arc::new(crate::gpu::native_frame::draw::color_pass::End::new(AT, 0));
    rig.0.contents.ledger.cover.insert(cell, cover::Cover::of_rect(left, (SIDE, SIDE)).unwrap());
    rig.0.contents.ledger.color_store(COLOR, 0, (0, 1), &end, AT);
    let mut scope = Scope::seal_fixture();
    for (area, pass) in [(left, true), (FULL, false)] {
        rig.0.what_if_color_load(&actual, 0, (0, 1), area, 0, &mut Visit { at: AT, scope: &mut scope });
        assert_eq!(attachment::holes(&rig.0, &actual, (0, 1), area)[0].name, "color_attachment_store_pending");
        assert!(test_checks(&scope, AT, "draw.attachment.cell_contents").iter().any(|(_, outcome, _)| {
            *outcome == (Outcome::Assumed { pass, proof: "attachment_store_settled" })
        }));
    }
    end.finish();
    assert!(attachment::holes(&rig.0, &actual, (0, 1), left).is_empty());
    assert!(!attachment::holes(&rig.0, &actual, (0, 1), FULL).is_empty());
    let batch = scope.take_sealed();
    assert_eq!(batch.events().map(|(event, _, _)| event.outcome()).collect::<Vec<_>>(),
        [rdna::seal::Outcome::Pass, rdna::seal::Outcome::Fail]);
    batch
}

pub(in crate::gpu::native_frame) fn seal_target_format_fixture() -> rdna::seal::WitnessBatch {
    let mut scope = Scope::seal_fixture();
    let mut visit = Visit { at: AT, scope: &mut scope };
    for slot in 0..8 {
        what_if_target_spec(&Regs::unwritten(), Some(slot), &mut visit);
    }
    what_if_target_spec(&Regs::unwritten(), None, &mut visit);

    // A known nonzero D32 word cannot be changed by a missing stencil format.
    let mut known_depth = Regs::unwritten();
    write(&mut known_depth, 0x28040, 3);
    let mut known_scope = Scope::seal_fixture();
    what_if_target_spec(&known_depth, None, &mut Visit { at: AT, scope: &mut known_scope });
    let known = known_scope.take_sealed();
    assert!(known.events().filter(|(_, _, input)| input.row.check == "draw.target.bound")
        .all(|(event, _, _)| event.outcome() == rdna::seal::Outcome::Pass));
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_color_clear_deferral_fixture() -> rdna::seal::WitnessBatch {
    use super::super::target_spec::admit_color_clear_deferral;

    let mut scope = Scope::seal_fixture();
    let mut visit = Visit { at: AT, scope: &mut scope };
    let regs = color_regs();
    let target = color_target_spec(&regs, 0).unwrap();
    for class in ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"] {
        let mut rig = Rig::new();
        rig.0.surf_insert(COLOR, color_entry(target));
        for (begin, expected) in [
            (None, false), (Some(((0, 0, SIDE - 1, SIDE), 1)), false),
            (Some((FULL, 2)), false), (Some((FULL, 1)), true),
        ] {
            let mut evaluation = visit.exact_guard_evaluation("draw.target.color_clear_deferred", 0, Some(class)).unwrap();
            assert_eq!(admit_color_clear_deferral(&mut evaluation, begin, FULL, 0, (0, 1),
                || rig.0.refill_view_owed(COLOR, (0, 0), (0, 1))), expected);
        }
        rig.0.refill_mark(GuestRange { base: COLOR, len: 1 });
        let mut evaluation = visit.exact_guard_evaluation("draw.target.color_clear_deferred", 0, Some(class)).unwrap();
        assert!(!admit_color_clear_deferral(&mut evaluation, Some((FULL, 1)), FULL, 0, (0, 1),
            || rig.0.refill_view_owed(COLOR, (0, 0), (0, 1))));
    }
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_texture_view_fixture() -> rdna::seal::WitnessBatch {
    let mut rig = Rig::new();
    let color = color_target_spec(&color_regs(), 0).unwrap();
    let regs = depth_regs(true, false);
    let depth = depth_target_spec(&regs).unwrap();
    rig.0.surf_insert(COLOR, color_entry(color));
    rig.0.surf_insert(DEPTH, depth_entry(depth, &regs));
    rig.0.depth_bindings.stencil_of.insert(STENCIL, DEPTH);
    let mut scope = Scope::seal_fixture();
    let mut visit = Visit { at: AT, scope: &mut scope };
    for reader in 0..3 {
        for base in [COLOR, DEPTH, STENCIL] {
            let canonical = rig.0.canon(base);
            let cell = (canonical, 0, 0);
            rig.0.contents.ledger.initialize_cell(cell);
            let proved = rig.0.unproven_draw_view(base, 0, 0, (0, 1), reader, &mut visit);
            assert!(proved.is_none());
            rig.0.contents.ledger.unprove_cell(&cell);
            rig.0.contents.ledger.refused.insert(cell);
            let blocked = rig.0.unproven_draw_view(base, 0, 0, (0, 1), reader, &mut visit);
            assert_eq!(blocked, Some((hole::READ_BEFORE_WRITE, 0, true)));
        }
        for (lo, hi, layers) in [(0, 0, (0, 0)), (0, 1, (0, 1)), (1, 0, (0, 1))] {
            assert_eq!(rig.0.unproven_draw_view(COLOR, lo, hi, layers, reader, &mut visit),
                Some((hole::IMAGE_CONTENTS_UNPROVEN, lo, false)));
        }
    }
    assert!(rig.0.unproven_draw_view(0, 0, 0, (0, 1), 0, &mut visit).is_none());
    scope.take_sealed()
}

fn attachment_state(record: &mut dyn FnMut(&Scope)) {
    use vk::Handle as _;

    let target = color_target_spec(&color_regs(), 0).unwrap();
    let good = surface(target);
    let mut rig = Rig::new();
    let emit = |images: &NativeImages, surface: &Surface, layers, area| {
        observe(|visit| images.what_if_color_load(surface, 0, layers, area, 0, visit))
    };
    let missing = emit(&rig.0, &good, (0, 1), FULL);
    assert_verdict(&missing, "draw.attachment.incarnation_present", false);
    record(&missing);
    rig.0.surf_insert(COLOR, color_entry(target));
    let empty = emit(&rig.0, &good, (0, 1), FULL);
    assert_verdict(&empty, "draw.attachment.cell_contents", false);
    record(&empty);
    record(&observe(|visit| {
        rig.0.visit_read_view(COLOR, 0, 0, (0, 1), visit)
    }));
    rig.0.contents.ledger.initialize_cell((COLOR, 0, 0));
    assert!(attachment::holes(&rig.0, &good, (0, 1), FULL).is_empty());
    let proved = emit(&rig.0, &good, (0, 1), FULL);
    assert_verdict(&proved, "draw.attachment.cell_contents", true);
    record(&proved);
    record(&observe(|visit| {
        rig.0.visit_read_view(COLOR, 0, 0, (0, 1), visit)
    }));

    let mut refuse = |images: &NativeImages, candidate: Surface, layers, area, rule| {
        let scope = emit(images, &candidate, layers, area);
        assert_verdict(&scope, rule, false);
        assert_eq!(attachment::holes(images, &candidate, layers, area)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        record(&scope);
    };
    for layers in [(0, 0), (u32::MAX, 1), (1, 1)] {
        refuse(&rig.0, good, layers, FULL, "draw.attachment.layer_span");
    }
    for wrong in [
        Surface { image: vk::Image::from_raw(1), ..good },
        Surface { format: vk::Format::R8_UINT, ..good },
        Surface { extent: vk::Extent3D { width: SIDE - 1, ..good.extent }, ..good },
        Surface { extent: vk::Extent3D { height: SIDE - 1, ..good.extent }, ..good },
    ] {
        refuse(&rig.0, wrong, (0, 1), FULL, "draw.attachment.surface_identity");
    }
    for (width, height) in [(0, SIDE), (SIDE, 0), (0, 0)] {
        let entry = rig.0.active.surfaces.get_mut(&COLOR).unwrap();
        (entry.width, entry.height) = (width, height);
        let wrong = Surface { extent: vk::Extent3D { width, height, ..good.extent }, ..good };
        refuse(&rig.0, wrong, (0, 1), FULL, "draw.attachment.extent_nonzero");
    }
    for (volume, levels) in [(true, 1), (false, 0)] {
        let entry = rig.0.active.surfaces.get_mut(&COLOR).unwrap();
        (entry.width, entry.height, entry.volume, entry.levels) = (SIDE, SIDE, volume, levels);
        refuse(&rig.0, good, (0, 1), FULL, "draw.attachment.image_shape");
    }
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().levels = 1;
    let depth = vk::ImageAspectFlags::DEPTH;
    for wrong in [Surface { aspect: depth, ..good }, Surface { image_aspect: depth, ..good }] {
        refuse(&rig.0, wrong, (0, 1), FULL, "draw.attachment.color_aspect");
    }
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().aspect = depth;
    refuse(&rig.0, good, (0, 1), FULL, "draw.attachment.color_aspect");
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().aspect = vk::ImageAspectFlags::COLOR;
    for area in [(1, 0, SIDE + 1, SIDE), (0, 1, SIDE, SIDE + 1), (SIDE, 0, SIDE + 1, SIDE)] {
        refuse(&rig.0, good, (0, 1), area, "draw.attachment.area_inside_extent");
    }
    let cell = (COLOR, 0, 0);
    let left = (0, 0, SIDE / 2, SIDE);
    rig.0.contents.ledger.cover.insert(cell, cover::Cover::of_rect(left, (SIDE, SIDE)).unwrap());
    for (area, expected) in [(left, None), (FULL, Some(hole::IMAGE_CONTENTS_UNPROVEN))] {
        let scope = emit(&rig.0, &good, (0, 1), area);
        assert_verdict(&scope, "draw.attachment.cell_contents", expected.is_none());
        assert_eq!(attachment::holes(&rig.0, &good, (0, 1), area).first().map(|h| h.name.as_str()), expected);
        record(&scope);
    }
    rig.0.contents.ledger.cover.remove(&cell);
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().incomplete = true;
    assert_eq!(attachment::holes(&rig.0, &good, (0, 1), FULL)[0].name, name::CARRY_INCOMPLETE);
    record(&emit(&rig.0, &good, (0, 1), FULL));
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().incomplete = false;
    rig.0.contents.ledger.refused.insert(cell);
    assert_eq!(attachment::holes(&rig.0, &good, (0, 1), FULL)[0].name, hole::READ_BEFORE_WRITE);
    record(&emit(&rig.0, &good, (0, 1), FULL));
    rig.0.contents.ledger.initialize_cell(cell);
    let end = Arc::new(crate::gpu::native_frame::draw::color_pass::End::new(AT, 0));
    rig.0.contents.ledger.color_store(COLOR, 0, (0, 1), &end, AT);
    let pending = emit(&rig.0, &good, (0, 1), FULL);
    assert_eq!(test_checks(&pending, AT, "draw.attachment.cell_contents"), [
        (0, Outcome::Exact(false), Some(0)),
        (0, Outcome::Assumed { pass: true, proof: "attachment_store_settled" }, Some(0)),
    ]);
    assert_eq!(attachment::holes(&rig.0, &good, (0, 1), FULL)[0].name, "color_attachment_store_pending");
    record(&pending);
    rig.0.contents.ledger.cover.insert(cell, cover::Cover::of_rect(left, (SIDE, SIDE)).unwrap());
    for (area, pass) in [(left, true), (FULL, false)] {
        let partial = emit(&rig.0, &good, (0, 1), area);
        assert_eq!(test_checks(&partial, AT, "draw.attachment.cell_contents"), [
            (0, Outcome::Exact(false), Some(0)),
            (0, Outcome::Assumed { pass, proof: "attachment_store_settled" }, Some(0)),
        ]);
    }
    rig.0.contents.ledger.cover.insert(cell, cover::Cover::Full);
    end.finish();
    let finished = emit(&rig.0, &good, (0, 1), FULL);
    assert_verdict(&finished, "draw.attachment.cell_contents", true);
    assert!(attachment::holes(&rig.0, &good, (0, 1), FULL).is_empty());
    record(&finished);
    rig.0.refill_mark(GuestRange {
        base: COLOR,
        len: 1,
    });
    let owed = emit(&rig.0, &good, (0, 1), FULL);
    assert_verdict(&owed, "draw.attachment.refill_current", false);
    assert_eq!(test_checks(&owed, AT, "draw.attachment.cell_contents"),
        [(0, Outcome::Unresolved("attachment_cell_refill_owed"), Some(0))]);
    let holes = attachment::holes(&rig.0, &good, (0, 1), FULL);
    assert!(holes.iter().any(|hole| hole.name == name::IMAGE_MEMORY_WRITE_NOT_APPLIED));
    record(&owed);
    // An empty render area reaches no cell, even with a pending write.
    for empty_area in [(1, 1, 1, SIDE), (1, 1, SIDE, 1), (2, 1, 1, SIDE), (1, 2, SIDE, 1)] {
        let untouched = emit(&rig.0, &good, (0, 1), empty_area);
        assert!(attachment::holes(&rig.0, &good, (0, 1), empty_area).is_empty());
        assert!(test_checks(&untouched, AT, "draw.attachment.cell_contents").is_empty());
        assert!(test_checks(&untouched, AT, "draw.attachment.refill_current").is_empty());
    }

    let mut frame = FrameStart {
        frame: 1,
        changed: Default::default(),
        prev: Default::default(),
        memory: Default::default(),
    };
    for changed in [false, true] {
        let block = if changed { COLOR } else { COLOR_META };
        frame.changed = Arc::new(BTreeSet::from([block]));
        let mut scope = Scope::default();
        rig.0.visit_carried_cover(&frame, None, &mut scope);
        assert_eq!(scope.draw_carry[0].verdict.is_ok(), !changed);
        record(&scope);
    }
    frame.changed = Arc::new(BTreeSet::new());
    let mut carry = |rig: &Rig, frame: &FrameStart, expected| {
        let mut scope = Scope::default();
        rig.0.visit_carried_cover(frame, None, &mut scope);
        assert_eq!(scope.draw_carry[0].verdict, expected);
        record(&scope);
    };
    carry(&rig, &frame, Ok(()));
    frame.prev.unknown_writer = true;
    carry(&rig, &frame, Err("carried_cover_previous_writer_extent_unknown"));
    frame.prev.unknown_writer = false;
    frame.prev.surfaces = Arc::new(BTreeSet::from([COLOR]));
    carry(&rig, &frame, Err("carried_cover_previous_surface_writer"));
    frame.prev.surfaces = Default::default();
    Arc::make_mut(&mut frame.prev.ranges).add(COLOR - 1, COLOR);
    carry(&rig, &frame, Ok(()));
    Arc::make_mut(&mut frame.prev.ranges).add(COLOR, COLOR + 1);
    carry(&rig, &frame, Err("carried_cover_previous_range_writer"));
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().range = None;
    carry(&rig, &frame, Err("carried_cover_cell_backing_span_missing"));
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().levels = 0;
    carry(&rig, &frame, Err("carried_cover_cell_outside_color_image"));
}

fn non_attachment_views(record: &mut dyn FnMut(&Scope)) {
    const RULE: &str = "draw.attachment.non_attachment_views";
    let regs = depth_regs(true, false);
    let t = depth_target_spec(&regs).unwrap();
    let mut rig = Rig::new();
    let read = |rig: &Rig, base, lo, hi, layers| {
        observe(|visit| rig.0.visit_read_view(base, lo, hi, layers, visit))
    };
    let missing = read(&rig, DEPTH, 0, 0, (0, 1));
    assert_eq!(test_checks(&missing, AT, RULE),
        [(0, Outcome::Unresolved("read_view_incarnation_not_bound"), Some(DEPTH))]);
    rig.0.surf_insert(DEPTH, depth_entry(t, &regs));
    rig.0.depth_bindings.stencil_of.insert(STENCIL, DEPTH);
    for (base, part) in [(DEPTH, 1), (STENCIL, 2)] {
        for (lo, hi, layers) in [(1, 0, (0, 1)), (0, 1, (0, 1)), (0, 0, (0, 0)), (0, 0, (1, 1))] {
            let outside = read(&rig, base, lo, hi, layers);
            assert_eq!(test_checks(&outside, AT, RULE),
                [(0, Outcome::Unresolved("requested_view_outside_held_incarnation"), Some(base))]);
        }
        let cell = (DEPTH, 0, 0);
        for refused in [false, true] {
            if refused {
                rig.0.contents.ledger.refused.insert(cell);
            } else {
                rig.0.contents.ledger.initialize_cell(cell);
            }
            let scope = read(&rig, base, 0, 0, (0, 1));
            assert_eq!(rig.0.unproven_view(DEPTH, base, 0, 0, (0, 1)).is_some(), refused);
            assert_eq!(test_checks(&scope, AT, RULE), [(part, Outcome::Exact(!refused), Some(0))]);
            record(&scope);
        }
    }
}

fn clear_claims(record: &mut dyn FnMut(&Scope)) {
    let mut rig = Rig::new();
    let mut regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    let t = color_target_spec(&regs, 0).unwrap();
    rig.0.surf_insert(COLOR, color_entry(t));
    let meta = dcc_bind(&regs, 0, &t);
    let (lo, hi) = meta.void_range();
    assert!(hi > lo && hi < DEPTH_META);
    rig.0.refills.meta.add(lo, hi, 0);
    let clear = rig
        .0
        .color_clear_job(&regs, 0, t, vk::Image::null(), meta)
        .unwrap()
        .unwrap();

    // A second clear over independent bytes is legal, even with the same DCC code.
    let mut other_regs = regs.clone();
    let other_base = COLOR + 0x60_0000;
    write(&mut other_regs, 0x28c60, (other_base >> 8) as u32);
    write(
        &mut other_regs,
        0x28c94,
        ((DEPTH_META + 0x10_0000) >> 8) as u32,
    );
    let other_target = color_target_spec(&other_regs, 0).unwrap();
    rig.0.surf_insert(other_base, color_entry(other_target));
    let other_meta = dcc_bind(&other_regs, 0, &other_target);
    let (other_lo, other_hi) = other_meta.void_range();
    rig.0.refills.meta.add(other_lo, other_hi, 0);
    let other = rig
        .0
        .color_clear_job(&other_regs, 0, other_target, vk::Image::null(), other_meta)
        .unwrap()
        .unwrap();

    let regs = depth_regs(false, true);
    let depth = depth_target_spec(&regs).unwrap();
    rig.0.surf_insert(DEPTH, depth_entry(depth, &regs));
    let meta = htile_bind(&regs, &depth);
    let (zlo, zhi) = meta.void_range();
    rig.0
        .refills
        .meta
        .add(zlo, zhi, metaclear::htile_word(0.375, false));
    let (fill, slices, value) = meta
        .depth_clear(&rig.0.refills.meta, &depth, depth.layers)
        .unwrap();
    let mut depth_clear = DepthClearJob {
        image: vk::Image::null(),
        target: depth,
        meta,
        fill,
        slices,
        value,
    };
    assert!(rig.0.validate_color_clears(&[clear, other]).is_ok());
    assert!(rig.0.validate_depth_clear_claim(&depth_clear).is_ok());
    record(&observe(|visit| {
        rig.0
            .what_if_target_clear_claims(&[clear, other], Some(&depth_clear), visit)
    }));

    assert!(rig.0.validate_color_clears(&[clear, clear]).is_err());
    record(&observe(|visit| {
        rig.0
            .what_if_target_clear_claims(&[clear, clear], Some(&depth_clear), visit)
    }));

    depth_clear.meta.base = lo;
    let overlap = observe(|visit| rig.0.what_if_target_clear_claims(&[clear], Some(&depth_clear), visit));
    assert_verdict(&overlap, "draw.clear.color_depth_claims_disjoint", false);
    assert!(test_checks(&overlap, AT, "draw.clear.depth_claim").is_empty());
    record(&overlap);

    depth_clear.meta.base = meta.base;
    depth_clear.slices = (0, 2);
    assert!(rig.0.validate_depth_clear_claim(&depth_clear).is_err());
    let changed = observe(|visit| rig.0.what_if_target_clear_claims(&[clear], Some(&depth_clear), visit));
    assert_verdict(&changed, "draw.clear.depth_claim", false);
    record(&changed);

    rig.0.refill_mark(GuestRange { base: COLOR, len: 1 });
    assert!(rig.0.validate_color_clears(&[clear]).is_err());
    let stale = observe(|visit| rig.0.what_if_target_clear_claims(&[clear], None, visit));
    assert_verdict(&stale, "draw.clear.color_refill", false);
    record(&stale);

    rig.0.refills.meta.take(lo, hi);
    let consumed = observe(|visit| rig.0.what_if_target_clear_claims(&[clear], None, visit));
    assert_verdict(&consumed, "draw.clear.color_fill", false);
    assert!(test_checks(&consumed, AT, "draw.clear.color_refill").is_empty());
    record(&consumed);
    rig.0.active.surfaces.remove(&COLOR);
    record(&observe(|visit| {
        rig.0.what_if_target_clear_claims(&[clear], None, visit)
    }));
}

fn target_preflights(record: &mut dyn FnMut(&Scope)) {
    let arena = OneRun {
        base: COLOR,
        bytes: vec![0; 0x10_0000],
        save_holes: Vec::new(),
    };
    let rec = NoteRecorder::default();
    let emit = |images: &NativeImages, regs: &Regs, slot, locations| {
        observe(|visit| {
            images.observe_target_bind(
                &arena,
                &rec,
                regs,
                slot,
                locations,
                &mut Evidence::default(),
                Some(visit),
            )
        })
    };
    let mut rig = Rig::new();
    let mut regs = color_regs();
    record(&emit(&rig.0, &regs, Some(0), None));
    let t = color_target_spec(&regs, 0).unwrap();
    rig.0.surf_insert(COLOR, color_entry(t));
    rig.0.refill_mark(GuestRange {
        base: COLOR,
        len: 1,
    });
    let legal = emit(&rig.0, &regs, Some(0), None);
    // The refill plan is sealed where the recording path adopts it; the survey only names that it needs the recording.
    let unresolved = |scope: &Scope| test_checks(scope, AT, "draw.target.refill_plan").iter().all(|(_, outcome, _)|
        matches!(outcome, Outcome::Unresolved("target_refill_requires_recording")));
    assert!(unresolved(&legal));
    record(&legal);
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().samples = 2;
    let msaa = emit(&rig.0, &regs, Some(0), None);
    assert!(unresolved(&msaa));
    record(&msaa);
    write(&mut regs, 0x28c6c, 7 << 26);
    record(&emit(&rig.0, &regs, Some(0), None));

    let regs = depth_regs(true, false);
    let t = depth_target_spec(&regs).unwrap();
    rig.0.surf_insert(DEPTH, depth_entry(t, &regs));
    let legal = emit(&rig.0, &regs, None, None);
    assert_verdict(&legal, "draw.depth.bind_layout", true);
    assert_verdict(&legal, "draw.depth.rebind_preflight", true);
    assert_verdict(&legal, "draw.depth.bound_plane", true);
    record(&legal);
    rig.0.active.surfaces.get_mut(&DEPTH).unwrap().stencil = None;
    record(&emit(&rig.0, &regs, None, None));

    let mut changed = regs.clone();
    write(&mut changed, 0x2804c, ((STENCIL + 0x10_0000) >> 8) as u32);
    let rebound = emit(&rig.0, &changed, None, None);
    assert_verdict(&rebound, "draw.depth.rebind_preflight", false);
    record(&rebound);

    let mut vrs = depth_regs(true, true);
    write(&mut vrs, 0x28abc, (1 << 18) | (1 << 19));
    assert_verdict(
        &emit(&rig.0, &vrs, None, None),
        "draw.depth.bind_layout",
        false,
    );
    record(&emit(&rig.0, &vrs, None, None));

    let mut grow = depth_regs(false, false);
    let t = depth_target_spec(&grow).unwrap();
    rig.0.surf_insert(DEPTH, depth_entry(t, &grow));
    write(&mut grow, 0x28008, 1 << 13);
    let bigger = emit(&rig.0, &grow, None, None);
    assert_verdict(&bigger, "draw.depth.resize_preflight", true);
    record(&bigger);
    let zinfo = ctx_reg(&grow, 0x28040);
    write(&mut grow, 0x28008, 0);
    write(&mut grow, 0x28040, zinfo | (1 << 2));
    let t = depth_target_spec(&grow).unwrap();
    let mut with_locations = depth_entry(t, &grow);
    with_locations.locations = true;
    rig.0.surf_insert(DEPTH, with_locations);
    write(&mut grow, 0x28008, 1 << 13);
    let no_history = emit(&rig.0, &grow, None, Some(true));
    assert_verdict(&no_history, "draw.depth.resize_preflight", false);
    record(&no_history);

    // One layer ends exactly at the stencil base. An older colour view holds
    // two depth layers, so the import resize would cross into the stencil.
    let mut near_stencil = depth_regs(true, false);
    let first_layer = target_bytes(&depth_target_spec(&near_stencil).unwrap(), true).unwrap();
    write(
        &mut near_stencil,
        0x2804c,
        ((DEPTH + first_layer.len) >> 8) as u32,
    );
    let t = depth_target_spec(&near_stencil).unwrap();
    let texture = refill::entry(
        t.base,
        refill::layout_of(t.sw_mode, 56, t.width, t.height, 1, 2),
        vk::Format::R32_SFLOAT,
        Made::Texture,
        1,
        2,
    );
    rig.0.surf_insert(DEPTH, texture);
    let crosses = emit(&rig.0, &near_stencil, None, None);
    assert_verdict(&crosses, "draw.depth.import_layout_resize", false);
    record(&crosses);

    // A stencil source with the wrong image family occupies the stencil base.
    rig.0.surf_insert(
        STENCIL,
        color_entry(TargetSpec {
            base: STENCIL,
            ..color_target_spec(&color_regs(), 0).unwrap()
        }),
    );
    let alias = emit(&rig.0, &regs, None, None);
    assert_verdict(&alias, "draw.depth.import_plane_preflight", false);
    record(&alias);
}

fn import_source(t: TargetSpec, plane: DsPlane) -> Entry {
    let (base, swizzle, bytes, format) = match plane {
        DsPlane::Depth if t.format == vk::Format::D16_UNORM => (t.base, t.sw_mode, 14, vk::Format::R16_UNORM),
        DsPlane::Depth => (t.base, t.sw_mode, 56, vk::Format::R32_SFLOAT),
        DsPlane::Stencil => (t.stencil_base, t.stencil_sw_mode, 1, vk::Format::R8_UINT),
    };
    let mut source = refill::entry(
        base, refill::layout_of(swizzle, bytes, t.width, t.height, 1, 1), format, Made::Texture, 1, 1,
    );
    source.samples = t.samples;
    source
}

#[test]
fn import_preflight_stops_at_the_first_refused_plane() {
    import_preflight_cases(&mut |_| {});
}

fn import_preflight_cases(record: &mut dyn FnMut(&Scope)) {
    const RULE: &str = "draw.depth.import_plane_preflight";
    let regs = depth_regs(true, false);
    let t = depth_target_spec(&regs).unwrap();
    let proof = depth_entry(t, &regs).depth_layout.unwrap();
    let depth_ok = (0, Outcome::Exact(true), Some(DEPTH));
    let stencil_ok = (1, Outcome::Exact(true), Some(STENCIL));
    let depth_fail = (0, Outcome::Exact(false), Some(DEPTH));
    let stencil_fail = (1, Outcome::Exact(false), Some(STENCIL));
    let mut verify = |rig: &Rig, t: TargetSpec, proof, expected, checks: &[_]| {
        assert_eq!(rig.0.preflight_imports(&t, proof), expected);
        let mut evidence = Evidence::default();
        let scope = observe(|visit| rig.0.observe_preflight_imports(&t, proof, &mut evidence, Some(visit)));
        assert_eq!(test_checks(&scope, AT, RULE), checks);
        match expected {
            Ok(()) => assert!(!evidence.has_failure()),
            Err(why) => assert!(evidence.contains(why), "{why}"),
        }
        record(&scope);
    };
    let mut rig = Rig::new();
    // No held source and both held clean sources reach both decisions.
    verify(&rig, t, proof, Ok(()), &[depth_ok, stencil_ok]);
    for (base, which) in [(DEPTH, DsPlane::Depth), (STENCIL, DsPlane::Stencil)] {
        rig.0.surf_insert(base, import_source(t, which));
    }
    verify(&rig, t, proof, Ok(()), &[depth_ok, stencil_ok]);

    let current_writer = Some((rig.0.contents.frame_no, rig.0.contents.ledger.cmd));
    rig.0.active.surfaces.get_mut(&DEPTH).unwrap().bound_writer = current_writer;
    // Either result at stencil is unreachable when depth stops production.
    verify(&rig, t, proof, Err(name::SURFACE_ALIAS), &[depth_fail]);
    rig.0.active.surfaces.get_mut(&STENCIL).unwrap().bound_writer = current_writer;
    verify(&rig, t, proof, Err(name::SURFACE_ALIAS), &[depth_fail]);
    rig.0.active.surfaces.get_mut(&DEPTH).unwrap().bound_writer = None;
    verify(&rig, t, proof, Err(name::SURFACE_ALIAS), &[depth_ok, stencil_fail]);
    rig.0.active.surfaces.get_mut(&STENCIL).unwrap().bound_writer = None;

    // A non-plane at depth is handled later by the target's alias rule. A
    // non-plane at stencil is already a conflict unless owned by this DB.
    let color = color_target_spec(&color_regs(), 0).unwrap();
    rig.0.surf_insert(DEPTH, color_entry(TargetSpec { base: DEPTH, ..color }));
    rig.0.surf_insert(STENCIL, color_entry(TargetSpec { base: STENCIL, ..color }));
    verify(&rig, t, proof, Err(name::SURFACE_ALIAS), &[depth_ok, stencil_fail]);
    rig.0.depth_bindings.stencil_of.insert(STENCIL, COLOR);
    verify(&rig, t, proof, Err(name::SURFACE_ALIAS), &[depth_ok, stencil_fail]);
    rig.0.depth_bindings.stencil_of.insert(STENCIL, DEPTH);
    verify(&rig, t, proof, Ok(()), &[depth_ok, stencil_ok]);

    // A written plane reaches the sample, offer and backing-layout checks in
    // that order. Use the offer seam so the same cases work on every device.
    let mut depth = import_source(t, DsPlane::Depth);
    depth.native_made = true;
    rig.0.surf_insert(DEPTH, depth);
    let mut stencil = import_source(t, DsPlane::Stencil);
    stencil.native_made = true;
    rig.0.surf_insert(STENCIL, stencil);
    rig.0.refills.transfer_caps = Some(TransferCaps { depth_range_unrestricted: false, ..TransferCaps::default() });
    verify(&rig, t, proof, Err(IMAGE_REFILL_DEPTH_RANGE), &[depth_fail]);
    rig.0.refills.transfer_caps = Some(TransferCaps { depth_range_unrestricted: true, ..TransferCaps::default() });
    verify(&rig, t, proof, Ok(()), &[depth_ok, stencil_ok]);
    // The multisample cases below are the no-route case: the made-up device offers no multisample plane move (`plane_msaa.rs`).
    rig.0.refills.plane_msaa = Some(crate::gpu::native_frame::images::plane_msaa::PlaneMsaaOffer::NONE);
    for count in [2, 4, 8] {
        let msaa = TargetSpec { samples: count, ..t };
        rig.0.active.surfaces.get_mut(&DEPTH).unwrap().samples = count;
        rig.0.active.surfaces.get_mut(&STENCIL).unwrap().samples = count;
        verify(&rig, msaa, proof, Err(name::IMAGE_MSAA_COPY), &[depth_fail]);
        rig.0.active.surfaces.get_mut(&DEPTH).unwrap().native_made = false;
        verify(&rig, msaa, proof, Err(name::IMAGE_MSAA_COPY), &[depth_ok, stencil_fail]);
        rig.0.active.surfaces.get_mut(&DEPTH).unwrap().native_made = true;
    }
    for base in [DEPTH, STENCIL] {
        rig.0.active.surfaces.get_mut(&base).unwrap().samples = 1;
    }
    for (base, plane, checks) in [
        (DEPTH, DsPlane::Depth, &[depth_fail][..]),
        (STENCIL, DsPlane::Stencil, &[depth_ok, stencil_fail][..]),
    ] {
        let e = rig.0.active.surfaces.get_mut(&base).unwrap();
        e.dcc = true;
        verify(&rig, t, proof, Err(plane.storage_error()), checks);
        let e = rig.0.active.surfaces.get_mut(&base).unwrap();
        e.dcc = false;
        let saved = e.layout.clone();
        e.layout = Err(Refusal::PipesUnproven);
        verify(&rig, t, proof, Err(Refusal::PipesUnproven.name()), checks);
        let e = rig.0.active.surfaces.get_mut(&base).unwrap();
        e.layout = saved.clone();
        e.layout.as_mut().unwrap().repack = true;
        verify(&rig, t, proof, Err(plane.layout_error()), checks);
        let e = rig.0.active.surfaces.get_mut(&base).unwrap();
        e.layout = saved;
        let range = e.range.take();
        verify(&rig, t, proof, Err(plane.layout_error()), checks);
        rig.0.active.surfaces.get_mut(&base).unwrap().range = range;
    }
    let mut d16_regs = depth_regs(false, false);
    write(&mut d16_regs, 0x28040, 1 | (24 << 4));
    let d16 = depth_target_spec(&d16_regs).unwrap();
    let plain = depth_entry(d16, &d16_regs).depth_layout.unwrap();
    let mut source = import_source(d16, DsPlane::Depth);
    source.native_made = true;
    rig.0.surf_insert(DEPTH, source);
    rig.0.refills.transfer_caps = Some(TransferCaps { depth_range_unrestricted: false, ..TransferCaps::default() });
    // D16 succeeds without the offer, and an unbound stencil is never visited
    // even though its stale entry is still in the store.
    verify(&rig, d16, plain, Ok(()), &[depth_ok]);

    // A compressed target cannot receive plain source bytes even with the
    // unrestricted depth range offer and a matching source layout.
    let regs = depth_regs(true, true);
    let t = depth_target_spec(&regs).unwrap();
    let proof = depth_entry(t, &regs).depth_layout.unwrap();
    let mut source = import_source(t, DsPlane::Depth);
    source.native_made = true;
    rig.0.surf_insert(DEPTH, source);
    rig.0.refills.transfer_caps = Some(TransferCaps::of_device(true));
    verify(&rig, t, proof, Err(name::TARGET_DEPTH_STORAGE_CHANGED), &[depth_fail]);
}

fn cached_view(entry: &mut Entry, t: TargetSpec) {
    let ty = if t.slice_count == 1 {
        vk::ImageViewType::TYPE_2D
    } else {
        vk::ImageViewType::TYPE_2D_ARRAY
    };
    entry.views.insert(
        ViewKey {
            ty: ty.as_raw(),
            format: t.format.as_raw(),
            aspect: entry.aspect.as_raw(),
            comps: [0; 4],
            levels: (0, 1),
            layers: (t.slice, t.slice_count),
            min_lod: 0, slices: (0, 0),
            purpose: if entry.made == Made::Depth {
                Purpose::Depth
            } else {
                Purpose::Color
            },
        },
        vk::ImageView::null(),
    );
}

fn target_binds(record: &mut dyn FnMut(&Scope)) {
    let arena = OneRun {
        base: COLOR_META,
        bytes: vec![0; 0x1_0000],
        save_holes: Vec::new(),
    };
    let absent = OneRun {
        base: 0,
        bytes: Vec::new(),
        save_holes: Vec::new(),
    };
    let bind_color = |images: &mut NativeImages, regs: &Regs, arena: &dyn Arena, begin| {
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io {
            arena,
            rec: &mut rec,
            holes: &mut holes,
        };
        observe(|visit| {
            let _ = images.bind_color_with::<true>(&mut io, regs, 0, begin, Some(visit));
        })
    };
    let mut rig = Rig::new();
    let mut regs = color_regs();
    let t = color_target_spec(&regs, 0).unwrap();
    let mut e = color_entry(t);
    cached_view(&mut e, t);
    rig.0.surf_insert(COLOR, e);
    let observed = bind_color(&mut rig.0, &regs, &arena, Some((FULL, 1)));
    assert_verdict(&observed, "draw.target.initial_contents", true);
    record(&observed);
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut io = Io {
        arena: &arena,
        rec: &mut rec,
        holes: &mut holes,
    };
    let (strict, clear) = rig
        .0
        .bind_color(&mut io, &regs, 0, Some((FULL, 1)))
        .unwrap();
    assert_eq!(strict, surface(t));
    assert!(clear.is_none());
    assert!(rec.0.is_empty() && holes.0.is_empty());
    write(&mut regs, 0x28c6c, 1 << 26);
    record(&bind_color(&mut rig.0, &regs, &arena, None));

    regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    let t = color_target_spec(&regs, 0).unwrap();
    let (lo, hi) = dcc_bind(&regs, 0, &t).void_range();
    rig.0.refills.meta.add(lo, hi, 0);
    let deferred = bind_color(&mut rig.0, &regs, &arena, Some((FULL, 1)));
    assert_verdict(&deferred, "draw.target.color_clear_deferred", true);
    record(&deferred);
    let smaller = bind_color(&mut rig.0, &regs, &arena, Some(((0, 0, SIDE - 1, SIDE), 1)));
    assert_verdict(&smaller, "draw.target.color_clear_deferred", false);
    record(&smaller);
    record(&bind_color(&mut rig.0, &regs, &absent, Some((FULL, 1))));
    rig.0.refills.meta.add(lo, hi, 0x3131_3131);
    record(&bind_color(&mut rig.0, &regs, &arena, Some((FULL, 1))));
    rig.0.refill_mark(GuestRange {
        base: COLOR,
        len: 1,
    });
    let refill_error = bind_color(&mut rig.0, &regs, &arena, Some((FULL, 1)));
    assert_verdict(&refill_error, "draw.target.refill_result", false);
    record(&refill_error);

    // Two writers in one command cannot reshape the same guest allocation.
    let e = rig.0.active.surfaces.get_mut(&COLOR).unwrap();
    e.bound_writer = Some((rig.0.contents.frame_no, rig.0.contents.ledger.cmd));
    write(&mut regs, 0x28ec0, ((SIDE - 2) << 14) | (SIDE - 1));
    let reshape = bind_color(&mut rig.0, &regs, &arena, None);
    assert_verdict(&reshape, "draw.target.reshape_alias", false);
    record(&reshape);

    let bind_depth = |images: &mut NativeImages, regs: &Regs| {
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io {
            arena: &arena,
            rec: &mut rec,
            holes: &mut holes,
        };
        observe(|visit| {
            let _ = images.bind_depth_with::<true, false>(&mut io, regs, false, Some(visit));
        })
    };
    let regs = depth_regs(true, false);
    let t = depth_target_spec(&regs).unwrap();
    let mut e = depth_entry(t, &regs);
    cached_view(&mut e, t);
    rig.0.surf_insert(DEPTH, e);
    rig.0.depth_bindings.stencil_of.insert(STENCIL, DEPTH);
    record(&bind_depth(&mut rig.0, &regs));
    let mut bad = regs.clone();
    write(&mut bad, 0x28044, 1 | (31 << 4));
    record(&bind_depth(&mut rig.0, &bad));
    write(&mut bad, 0x28040, 0);
    write(&mut bad, 0x28044, 0);
    record(&bind_depth(&mut rig.0, &bad));
}

fn materialization(record: &mut dyn FnMut(&Scope)) {
    let mut regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    let t = color_target_spec(&regs, 0).unwrap();
    let saved = SavedTexels {
        base: COLOR,
        vkformat: t.format.as_raw(),
        width: SIDE,
        height: SIDE,
        layers: 1,
        depth: 1,
        levels: 1,
        data: vec![0x6b; (SIDE * SIDE * 4) as usize],
    };
    let span = target_bytes(&t, false).unwrap();
    let missing = OneRun {
        base: COLOR,
        bytes: Vec::new(),
        save_holes: vec![(span, "target_contents".to_owned())],
    };
    let available = WithTexels {
        run: OneRun {
            base: COLOR,
            bytes: Vec::new(),
            save_holes: vec![(span, "target_contents".to_owned())],
        },
        texels: vec![saved],
    };
    let mut rig = Rig::new();
    let layout = NativeLayout::for_game(&target_desc(&t, false).unwrap());
    for (arena, has_fill, accepted) in [
        (&available as &dyn Arena, false, true),
        (&available as &dyn Arena, true, false),
        (&missing as &dyn Arena, false, false),
    ] {
        rig.0.refills.fills.clear();
        if has_fill {
            rig.0.refills.fills.push((COLOR, COLOR + span.len, 0x5d));
        }
        record(&observe(|visit| {
            assert_eq!(
                rig.0
                    .saved_target_color::<true>(arena, t, Made::Color, &layout, Some(visit), 0),
                (accepted, !has_fill)
            );
        }));
    }

    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut io = Io {
        arena: &missing,
        rec: &mut rec,
        holes: &mut holes,
    };
    let key = ViewKey {
        ty: vk::ImageViewType::TYPE_2D.as_raw(),
        format: t.format.as_raw(),
        aspect: vk::ImageAspectFlags::COLOR.as_raw(),
        comps: [0; 4],
        levels: (0, 1),
        layers: (0, 1),
        min_lod: 0, slices: (0, 0),
        purpose: Purpose::Color,
    };
    record(&observe(|visit| {
        assert!(
            rig.0
                .target_view::<true>(COLOR, key, Some(visit), 0)
                .is_err()
        );
    }));

    let depth = depth_target_spec(&depth_regs(false, false)).unwrap();
    let read_only = refill::entry(
        depth.base,
        refill::layout_of(depth.sw_mode, 56, depth.width, depth.height, 1, 1),
        vk::Format::R32_SFLOAT,
        Made::Texture,
        1,
        1,
    );
    record(&observe(|visit| {
        let result = rig.0.import_target_planes::<true>(
            &mut io,
            &depth,
            vec![(depth.base, PlaneOf::Depth, read_only)],
            Some(visit),
            8,
        );
        assert_eq!(result, Ok(()));
    }));

    // Give the real import gate a written colour plane of the wrong texel width.
    // Rejection occurs at the Vulkan depth/stencil aspect-copy format check.
    let mut source = color_entry(TargetSpec {
        base: depth.base,
        format: vk::Format::R8_UINT,
        ..t
    });
    source.native_made = true;
    record(&observe(|visit| {
        let result = rig.0.import_target_planes::<true>(
            &mut io,
            &depth,
            vec![(depth.base, PlaneOf::Depth, source)],
            Some(visit),
            8,
        );
        assert_eq!(result, Err(name::SURFACE_ALIAS));
    }));
}

fn creation(record: &mut dyn FnMut(&Scope)) {
    use crate::gpu::offer::{Offer, Report};

    // Exercise the real Vulkan create path on a small image. The second report
    // excludes its width and the native create path returns its named limit refusal.
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("the target allocation witness needs the Vulkan test device");
    let arena = OneRun {
        base: 0,
        bytes: Vec::new(),
        save_holes: Vec::new(),
    };
    let mut regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    for (limit, pass) in [(SIDE, true), (SIDE - 1, false)] {
        let mut report = Report::everything();
        report.limits.max_image_dimension_2d = limit;
        report.limits.max_image_array_layers = 1;
        let mut images = NativeImages::new();
        images.active.create_offer = Some(Offer::from_report(report));
        let mut rec = super::planes::fast_clear::Rec::new();
        let mut holes = HoleList::default();
        let mut io = Io {
            arena: &arena,
            rec: &mut rec,
            holes: &mut holes,
        };
        let scope = observe(|visit| {
            let result = images.bind_color_with::<true>(&mut io, &regs, 0, None, Some(visit));
            if pass {
                assert!(result.is_ok(), "{:?}", result.err());
            } else {
                assert_eq!(result.err(), Some(name::IMAGE_OVER_LIMIT));
            }
        });
        if pass {
            assert_verdict(&scope, "draw.target.create_attempt", true);
        } else {
            assert!(test_checks(&scope, AT, "draw.target.create_attempt").is_empty());
        }
        assert_verdict(&scope, "draw.target.create_or_restore", pass);
        record(&scope);
    }
}
