//! Concrete replay inputs for the draw, target-register and colour pass predicates.

use super::*;
use crate::gpu::native_frame::{
    compute::{Lookup, ProgramRegistry},
    stagedecode::{DeviceFacts, NativeStages, iface_baseline},
};
use allwhy::what_if::{
    Outcome, Scope,
    wifdraw::{test_checks, test_native_outcomes},
};

const AT: At = At {
    queue: 0,
    submit: 0,
    seq: 1,
    packet: 0,
};
const COLOR_BASE: u64 = 0x10d0980000;
const AUTO: &[u32] = &[3, 2];

pub(in crate::gpu::native_frame) fn collect(record: &mut dyn FnMut(&Scope)) {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // A fixture assertion in one producer should leave the other groups' evidence visible.
    type Fixture = fn(&mut dyn FnMut(&Scope));
    let fixtures: [(&str, Fixture); 6] = [
        ("packet and draw", packet_and_draw),
        ("native stages and writers", native_stages_and_writers),
        ("targets and device offer", targets_and_device_offer),
        ("reserved registers", reserved_registers),
        ("resolve forms and recording", resolve_forms_and_recording),
        ("colour pass", colour_pass),
    ];
    let mut failed = Vec::new();
    for (name, evaluate) in fixtures {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| evaluate(record))).is_err() {
            failed.push(name);
        }
    }
    assert!(
        failed.is_empty(),
        "draw witness fixture groups failed: {failed:?}"
    );
}

fn expect(scope: &Scope, at: At, id: &str, part: u8, pass: bool) {
    let checks = test_native_outcomes(scope, at, id);
    assert!(
        checks.contains(&(part, pass)),
        "{id} part {part} expected native {pass}, got {checks:?}. Report: {:?}",
        test_checks(scope, at, id)
    );
}

fn target_scope(run: impl FnOnce(&mut DrawVisit<'_>)) -> Scope {
    let mut scope = Scope::default();
    run(&mut DrawVisit {
        at: AT,
        scope: &mut scope,
    });
    scope
}

fn packet_and_draw(record: &mut dyn FnMut(&Scope)) {
    let regs = regs_with(COLOR_BASE);
    for predicated in [false, true] {
        let mut r = indexed_rig();
        let (verdict, at, scope) =
            r.shadow_draw_with(&regs, op::DRAW_INDEX_AUTO, AUTO, predicated, true);
        assert_eq!(
            verdict,
            if predicated {
                Verdict::Skip(refusal::DRAW_PREDICATED)
            } else {
                Verdict::Done
            }
        );
        expect(&scope, at, "draw.predication", 0, !predicated);
        expect(&scope, at, "draw.native.result", 0, !predicated);
        record(&scope);
    }
    for mode in 0..8 {
        let mut regs = if mode == 3 {
            resolve_regs()
        } else {
            regs.clone()
        };
        set(&mut regs, 0x28808, 0x00cc0000 | mode << 4);
        let (_, at, scope) = indexed_rig().shadow_draw(&regs, op::DRAW_INDEX_AUTO, &[0, 2]);
        expect(&scope, at, "draw.color_route", 0, mode == 3);
        record(&scope);
    }
    for count in [0, 3] {
        let (verdict, at, scope) =
            indexed_rig().shadow_draw(&regs, op::DRAW_INDEX_AUTO, &[count, 2]);
        assert_eq!(verdict, Verdict::Done);
        expect(&scope, at, "draw.packet.geometry_planned", 0, count != 0);
        record(&scope);
    }
    for encoding in 0..4 {
        let (verdict, at, scope) = indexed_rig().shadow_draw(
            &index_regs(encoding),
            op::DRAW_INDEX_OFFSET_2,
            &[64, 0, 6, 0],
        );
        let supported = encoding < 2;
        assert_eq!(
            verdict,
            if supported {
                Verdict::Done
            } else {
                Verdict::Skip(refusal::INDEX_TYPE_UNSUPPORTED)
            }
        );
        expect(&scope, at, "draw.index.type", 0, supported);
        record(&scope);
    }
    // Vulkan Fixed-Function Vertex Processing, Primitive Restart. Test both widths and
    // an interior 32-bit sentinel as well as an out-of-width high bit for 16-bit indices.
    for (encoding, bits, sentinel) in [(0, 2, 0xffff), (1, 4, u32::MAX)] {
        let mut regs = index_regs(encoding);
        regs.set(Space::Uc, 0x242, 6);
        set(&mut regs, 0x28a94, 1);
        for word in [
            sentinel,
            0,
            0x7ad4_e649,
            sentinel ^ (1 << 12),
            sentinel ^ (1 << 24),
        ] {
            set(&mut regs, 0x2840c, word);
            let (verdict, at, scope) =
                indexed_rig().shadow_draw(&regs, op::DRAW_INDEX_OFFSET_2, &[64, 0, 6, 0]);
            assert_eq!(
                verdict,
                if word == sentinel {
                    Verdict::Done
                } else {
                    Verdict::Skip(refusal::RESTART_INDEX_UNSUPPORTED)
                }
            );
            expect(&scope, at, "draw.index.restart", bits, word == sentinel);
            record(&scope);
        }
        set(&mut regs, 0x28a94, 0);
        let (verdict, at, scope) =
            indexed_rig().shadow_draw(&regs, op::DRAW_INDEX_OFFSET_2, &[64, 0, 6, 0]);
        assert_eq!(verdict, Verdict::Done);
        assert_eq!(
            test_checks(&scope, at, "draw.index.restart"),
            [(0, Outcome::NotApplicable("restart_inactive"), None)]
        );
    }

    for ready in [true, false] {
        let mut r = indexed_rig();
        if !ready {
            r.start.set(Some("fixture_recorder_unavailable"));
        }
        let (verdict, at, scope) = r.shadow_draw(&regs, op::DRAW_INDEX_AUTO, AUTO);
        assert_eq!(
            verdict,
            if ready {
                Verdict::Done
            } else {
                Verdict::Skip("fixture_recorder_unavailable")
            }
        );
        expect(&scope, at, "draw.recorder.start", 0, ready);
        record(&scope);
    }
    for (mutated, store) in [(false, true), (true, true), (false, false)] {
        let mut regs = regs.clone();
        if mutated {
            set(&mut regs, 0x28808, 0x00cc0020);
        }
        let mut r = indexed_rig();
        if !store {
            r.store = Store(Err(hole::STORE_MISS));
        }
        let (_, at, scope) = r.shadow_draw(&regs, op::DRAW_INDEX_AUTO, AUTO);
        expect(&scope, at, "draw.targets.decoded", 0, !mutated);
        expect(&scope, at, "draw.program.store", 0, store);
        record(&scope);
    }

    let depth = regs_with_depth(COLOR_BASE, zctl(7), false);
    // Four auto vertices still contain a complete triangle in the native proof.
    // Indexed geometry draws, but the overwrite proof cannot certify its coverage.
    for (indexed, unavailable) in [
        (false, None),
        (true, None),
        (false, Some(COLOR_BASE)),
        (false, Some(DEPTH_BASE)),
    ] {
        let mut r = indexed_rig();
        r.imgs.unavailable_targets.extend(unavailable);
        let (opcode, packet): (_, &[u32]) = if indexed {
            (op::DRAW_INDEX_OFFSET_2, &[64, 0, 6, 0])
        } else {
            (op::DRAW_INDEX_AUTO, AUTO)
        };
        let (verdict, at, scope) = r.shadow_draw(&depth, opcode, packet);
        assert_eq!(
            verdict,
            if unavailable.is_none() {
                Verdict::Done
            } else {
                Verdict::Skip("fixture_target_backing_unavailable")
            }
        );
        expect(
            &scope,
            at,
            "draw.target.native_binding",
            0,
            unavailable != Some(COLOR_BASE),
        );
        if unavailable != Some(COLOR_BASE) {
            expect(
                &scope,
                at,
                "draw.target.native_binding",
                8,
                unavailable != Some(DEPTH_BASE),
            );
        }
        if unavailable.is_none() {
            expect(&scope, at, "draw.depth.overwrite_coverage", 8, !indexed);
        }
        record(&scope);
    }
}

/// The fabricated registry supplies program extent. NativeStages reads and decodes the saved bytes.
struct SavedProgram {
    address: u64,
    size: usize,
}

impl ProgramRegistry for SavedProgram {
    fn epoch(&self) -> u64 {
        0
    }

    fn lookup(&self, address: u64) -> Lookup {
        if address == self.address {
            Lookup::Registered {
                number: 1,
                size: self.size,
            }
        } else {
            Lookup::Absent
        }
    }
}

fn native_stages_and_writers(record: &mut dyn FnMut(&Scope)) {
    // RDNA 2 ISA EXP POS0, SOPP S_ENDPGM and MUBUF BUFFER_STORE_DWORD.
    // The store uses s[8:11], the four SGPRs delivered from SPI_SHADER_USER_DATA_GS_0.
    const END: u32 = 0xbf81_0000;
    const POSITION: &[u32] = &[0xf800_08cf, 0x0302_0100, END];
    const STORE: &[u32] = &[0xe070_000c, 0x8002_0100, END];
    let mut regs = decompress_regs();
    let interface = iface_baseline();
    for addr in [0x286c4, 0x28708, 0x2870c, 0x28b54] {
        set(&mut regs, addr, targets::ctx(&interface, addr));
    }
    regs.sh = interface.sh;
    let gs_rsrc = regs.sh[0x8a];
    let user_count = regs.sh[0x8b] | (4 << 1);
    assert!(regs.write_by_addr(0xb22c, user_count));
    for (i, word) in [0x10_0100, 4 << 16, 64, 3 << 28].into_iter().enumerate() {
        assert!(regs.write_by_addr(0xb230 + 4 * i as u32, word));
    }
    assert!(regs.write_by_addr(0xb320, (ARGS_AT >> 8) as u32));
    for (blocked_interface, code, writes, bound_depth, missing_backing) in [
        (false, POSITION, false, false, false),
        (true, POSITION, false, false, false),
        (true, STORE, true, false, false),
        (true, POSITION, false, true, false),
        (true, POSITION, false, true, true),
    ] {
        let mut inputs = regs.clone();
        if bound_depth {
            let depth = regs_with_depth(COLOR_BASE, 0, false);
            for addr in [0x28040, 0x28048, 0x28068, 0x28050, 0x28070, 0x2801c] {
                set(&mut inputs, addr, targets::ctx(&depth, addr));
            }
        }
        // Mesa gfx103 SPI_SHADER_PGM_RSRC1_GS.PRIV. The interface refuses this
        // setting while the stored program remains readable for the code-only scan.
        assert!(inputs.write_by_addr(0xb228, gs_rsrc | (u32::from(blocked_interface) << 20)));
        let mut r = rig();
        r.imgs.depth_needs_binding = bound_depth;
        if missing_backing {
            r.imgs.unavailable_targets.push(DEPTH_BASE);
        }
        put(&mut r, ARGS_AT, code);
        let registry = Arc::new(SavedProgram {
            address: ARGS_AT,
            size: std::mem::size_of_val(code),
        });
        r.lane.stages = Box::new(NativeStages::with_registry(
            false,
            DeviceFacts::default(),
            registry,
        ));
        let (verdict, at, scope) = r.shadow_draw(&inputs, op::DRAW_INDEX_AUTO, AUTO);
        assert_eq!(
            verdict,
            if writes {
                Verdict::Skip(refusal::STAGE_PREPARE_FAILED)
            } else {
                Verdict::Done
            }
        );
        expect(&scope, at, "draw.stage.prepared", 0, !blocked_interface);
        if blocked_interface {
            expect(&scope, at, "draw.inert_registers", 0, true);
            expect(&scope, at, "draw.inert_stage_code", 0, !writes);
        }
        if !writes {
            expect(&scope, at, "draw.inert_depth_setup", 0, bound_depth);
            if bound_depth {
                expect(&scope, at, "draw.inert_depth_setup", 1, !missing_backing);
            }
        }
        record(&scope);
    }

    for (bounded, reason) in [
        (true, hole::STORE_MISS),
        (false, "register_unwritten:CB_COLOR_CONTROL"),
    ] {
        let mut r = indexed_rig();
        r.store = Store(Err(hole::STORE_MISS));
        let mut regs = regs_with(COLOR_BASE);
        if !bounded {
            regs.unprove_addr(targets::CB_COLOR_CONTROL);
        }
        let (verdict, at, scope) = r.shadow_draw(&regs, op::DRAW_INDEX_AUTO, AUTO);
        assert_eq!(verdict, Verdict::Skip(reason));
        expect(&scope, at, "draw.refused_writer_set", 0, bounded);
        expect(
            &scope,
            at,
            "draw.refused_writer_unbounded_destination",
            0,
            bounded,
        );
        assert_eq!(r.unrun.unknown != 0, !bounded);
        if bounded {
            assert!(r.imgs.writes.contains(&("refused", COLOR_BASE)));
        }
        record(&scope);
    }
    let mut r = indexed_rig();
    // Missing program bytes with a colour write enabled must not enter code-only inert recovery.
    r.lane.stages = Box::new(NativeStages::with_registry(
        false,
        DeviceFacts::default(),
        Arc::new(SavedProgram {
            address: ARGS_AT,
            size: 4,
        }),
    ));
    let mut regs = regs_with(COLOR_BASE);
    assert!(regs.write_by_addr(0xb320, (ARGS_AT >> 8) as u32));
    let (_, at, scope) = r.shadow_draw(&regs, op::DRAW_INDEX_AUTO, AUTO);
    expect(&scope, at, "draw.inert_registers", 0, false);
    record(&scope);
}

fn targets_and_device_offer(record: &mut dyn FnMut(&Scope)) {
    let modes = crate::gpu::offer_modes::current();
    for slot in 0..8 {
        let mut regs = regs_with(COLOR_BASE);
        let fields = [0x28238, 0x2823c, 0x28714];
        let shift = slot * 4;
        for field in fields {
            set(&mut regs, field, 0xf << shift);
        }
        for mrt in [0, 1 << slot] {
            let select = ColorSelect::of(&regs, mrt);
            let scope = target_scope(|visit| {
                targets::what_if_targets(&regs, op::DRAW_INDEX_AUTO, Some(select), &modes, visit)
            });
            expect(&scope, AT, "draw.color.slot_selected", slot as u8, mrt != 0);
            record(&scope);
        }
        for field in fields {
            for nibble in 0..16 {
                set(&mut regs, field, nibble << shift);
                let select = ColorSelect::of(&regs, 1 << slot);
                let scope = target_scope(|visit| {
                    targets::what_if_targets(
                        &regs,
                        op::DRAW_INDEX_AUTO,
                        Some(select),
                        &modes,
                        visit,
                    )
                });
                expect(
                    &scope,
                    AT,
                    "draw.color.slot_selected",
                    slot as u8,
                    nibble != 0,
                );
                record(&scope);
            }
        }
    }
    for (format, stencil) in (0..4).flat_map(|format| [(format, false), (format, true)]) {
        let mut regs = regs_with_depth(COLOR_BASE, zctl(7) | u32::from(stencil), stencil);
        set(&mut regs, 0x28040, format);
        let select = ColorSelect::of(&regs, 1);
        let scope = target_scope(|visit| {
            targets::what_if_targets(&regs, op::DRAW_INDEX_AUTO, Some(select), &modes, visit)
        });
        let selected = format != 0 || stencil;
        expect(&scope, AT, "draw.depth.attachment_selected", 8, selected);
        if selected {
            expect(&scope, AT, "draw.depth.attachment_form", 8, format != 2);
        }
        record(&scope);
    }

    // The actual draw device reads these fabricated offer reports. All active encodings,
    // including interior invalid OVERLAP_SAMPLE_COUNT=5/6, reach the production POPS predicates.
    for samples in 0..8 {
        for (execute_overlap, offered) in [(false, false), (false, true), (true, true)] {
            let mut regs = regs_with(COLOR_BASE);
            set(
                &mut regs,
                targets::DB_SHADER_CONTROL,
                (1 << 16) | (u32::from(execute_overlap) << 17) | (samples << 20),
            );
            let mut r = indexed_rig();
            r.pixel_interlock.set(offered);
            let (_, at, scope) = r.shadow_draw(&regs, op::DRAW_INDEX_AUTO, AUTO);
            expect(&scope, at, "draw.pops.overlap_samples", 0, samples <= 4);
            expect(
                &scope,
                at,
                "draw.pops.exec_if_overlapped",
                0,
                !execute_overlap,
            );
            expect(&scope, at, "draw.pops.interlock_offer", 0, offered);
            record(&scope);
        }
    }
}

fn reserved_registers(record: &mut dyn FnMut(&Scope)) {
    // gfx103.json CB_COLOR0_* and DB_* types. Listed-bit patterns exercise the accepted
    // domain. Each reserved bit set alone has to fail and keeps the register's own name.
    const COLOR: &[(&str, u32, u32, u32)] = &[
        ("reserved_bits:CB_COLORn_PITCH", 0x28c64, 0x3c, 0x7ff0_07ff),
        ("reserved_bits:CB_COLORn_SLICE", 0x28c68, 0x3c, 0x003f_ffff),
        ("reserved_bits:CB_COLORn_VIEW", 0x28c6c, 0x3c, 0x3fff_ffff),
        ("reserved_bits:CB_COLORn_ATTRIB", 0x28c74, 0x3c, 0x000f_ffff),
        ("reserved_bits:CB_COLORn_BASE_EXT", 0x28e40, 4, 0xff),
        ("reserved_bits:CB_COLORn_CMASK_BASE_EXT", 0x28e60, 4, 0xff),
        ("reserved_bits:CB_COLORn_FMASK_BASE_EXT", 0x28e80, 4, 0xff),
        (
            "reserved_bits:CB_COLORn_DCC_CONTROL",
            0x28c78,
            0x3c,
            0x007f_ffff,
        ),
        ("reserved_bits:CB_COLORn_DCC_BASE_EXT", 0x28ea0, 4, 0xff),
    ];
    const DEPTH: &[(&str, u32, u32)] = &[
        ("reserved_bits:DB_DEPTH_SIZE_XY", 0x2801c, 0x3fff_3fff),
        ("reserved_bits:DB_Z_INFO", 0x28040, 0xbf9f_ffff),
        ("reserved_bits:DB_STENCIL_INFO", 0x28044, 0x2810_fff1),
        ("reserved_bits:DB_HTILE_SURFACE", 0x28abc, 0x001f_ffff),
        ("reserved_bits:DB_Z_READ_BASE_HI", 0x28068, 0xff),
        ("reserved_bits:DB_Z_WRITE_BASE_HI", 0x28070, 0xff),
        ("reserved_bits:DB_STENCIL_READ_BASE_HI", 0x2806c, 0xff),
        ("reserved_bits:DB_STENCIL_WRITE_BASE_HI", 0x28074, 0xff),
        ("reserved_bits:DB_HTILE_DATA_BASE_HI", 0x28078, 0xff),
        ("reserved_bits:DB_STENCIL_CLEAR", 0x28028, 0xff),
    ];
    for slot in 0..8 {
        for &(id, addr, stride, valid) in COLOR {
            let mut regs = Regs::new();
            set(&mut regs, 0x28c70 + 0x3c * slot, 1 << 28);
            for word in std::iter::once(valid).chain((0..32).map(|bit| valid | (1 << bit))) {
                set(&mut regs, addr + stride * slot, word);
                let scope = target_scope(|visit| {
                    targets::what_if_reserved_target(&regs, Some((slot, true)), visit)
                });
                expect(&scope, AT, id, slot as u8, word == valid);
                record(&scope);
            }
        }
    }
    for &(id, addr, valid) in DEPTH {
        let mut regs = Regs::new();
        set(&mut regs, 0x28040, 3 | (1 << 29));
        set(&mut regs, 0x28044, 1);
        for word in std::iter::once(valid).chain((0..32).map(|bit| valid | (1 << bit))) {
            set(&mut regs, addr, word);
            let scope = target_scope(|visit| targets::what_if_reserved_target(&regs, None, visit));
            expect(&scope, AT, id, 0, word == valid);
            record(&scope);
        }
    }
    let mut regs = Regs::new();
    set(&mut regs, 0x28ea0, 1 << 13);
    let scope =
        target_scope(|visit| targets::what_if_reserved_target(&regs, Some((0, true)), visit));
    assert!(matches!(
        &test_checks(&scope, AT, "reserved_bits:CB_COLORn_DCC_BASE_EXT")[..],
        [(0, Outcome::NotApplicable(_), _)]
    ));
}

fn resolve_forms_and_recording(record: &mut dyn FnMut(&Scope)) {
    let regs = resolve_regs();
    let modes = crate::gpu::offer_modes::current();
    let targets = |regs: &Regs| {
        target_scope(|visit| {
            targets::what_if_targets(regs, op::DRAW_INDEX_AUTO, None, &modes, visit)
        })
    };
    let pair = targets::decode_resolve(&regs).unwrap();
    for samples in 0..8 {
        for fragments in 0..4 {
            let mut input = regs.clone();
            set(&mut input, 0x28c74, (samples << 12) | (fragments << 15));
            let scope = targets(&input);
            expect(&scope, AT, "draw.resolve.source_samples", 0, fragments != 0);
            expect(
                &scope,
                AT,
                "draw.resolve.source_fragments_match",
                0,
                samples == fragments,
            );
            assert_eq!(
                targets::decode_resolve(&input).is_ok(),
                fragments != 0 && samples == fragments
            );
            record(&scope);
        }
    }
    let valid = targets(&regs);
    for (part, addr, value) in [
        (0, 0x28040, 2),
        (1, 0x28044, 1),
        (2, 0x28238, 0x70),
        (3, 0x28784, 1 << 30),
        (4, 0x28808, 0x00660030),
        (5, 0x28c6c, (97 << 13) | 96),
        (6, 0x28ca8, (97 << 13) | 96),
        (7, 0x28ec4, (153 << 14) | 127),
    ] {
        expect(&valid, AT, "draw.resolve.pair_form", part, true);
        let mut input = regs.clone();
        set(&mut input, addr, value);
        let scope = targets(&input);
        expect(&scope, AT, "draw.resolve.pair_form", part, false);
        assert!(targets::decode_resolve(&input).is_err());
        record(&scope);
    }
    record(&valid);

    let (source, dest) = (pair.source.base, pair.dest.base);
    for bad in [None, Some(source), Some(dest)] {
        let mut r = rig();
        r.imgs.unavailable_targets.extend(bad);
        let (verdict, at, scope) = r.shadow_draw(&regs, op::DRAW_INDEX_AUTO, AUTO);
        assert_eq!(
            verdict,
            if bad.is_none() {
                Verdict::Done
            } else {
                Verdict::Skip("fixture_target_backing_unavailable")
            }
        );
        expect(
            &scope,
            at,
            "draw.resolve.target_view",
            0,
            bad != Some(source),
        );
        expect(&scope, at, "draw.resolve.target_view", 1, bad != Some(dest));
        if bad.is_none() {
            expect(&scope, at, "draw.resolve.distinct_images", 0, true);
            expect(&scope, at, "draw.resolve.source_load_plan", 0, true);
            expect(&scope, at, "draw.native.clean_inputs", 0, true);
            for part in 0..3 {
                expect(&scope, at, "draw.resolve.recording", part, true);
            }
        }
        record(&scope);
    }
    let mut alias = regs.clone();
    set(&mut alias, 0x28c9c, (source >> 8) as u32);
    let (verdict, at, scope) = rig().shadow_draw(&alias, op::DRAW_INDEX_AUTO, AUTO);
    assert_eq!(verdict, Verdict::Skip(refusal::COLOR_SLOTS_ALIAS_RESOLVE));
    expect(&scope, at, "draw.resolve.distinct_images", 0, false);
    record(&scope);

    for (fault, reason) in [
        (0, "fixture_image_use_unavailable"),
        (1, refusal::DRAW_NO_COMMAND_BUFFER),
        (2, refusal::COLOR_LOAD_UNPROVEN),
    ] {
        let mut r = rig();
        match fault {
            0 => r.rec.unavailable_image = Some(vk::Image::from_raw(dest >> 8)),
            1 => *r.cb.borrow_mut() = 0,
            _ => {
                let expired = Rc::new(Cell::new(false));
                r.imgs.start.push((source, hole::IMAGE_CONTENTS_UNPROVEN));
                r.imgs.initialize_color(source, 0, None);
                r.imgs.expired_load = Some((source, Rc::clone(&expired)));
                r.rec.invalidate_load = Some(expired);
            }
        }
        let (verdict, at, scope) = r.shadow_draw(&regs, op::DRAW_INDEX_AUTO, AUTO);
        assert_eq!(verdict, Verdict::Skip(reason));
        expect(&scope, at, "draw.resolve.recording", fault, false);
        assert_eq!(
            test_checks(&scope, at, "draw.resolve.unreached_environment").len(),
            (2 - fault) as usize
        );
        record(&scope);
    }

    for run_all in [false, true] {
        let mut r = rig();
        r.imgs.start.push((source, hole::IMAGE_CONTENTS_UNPROVEN));
        let (verdict, at, scope) =
            r.shadow_draw_with(&regs, op::DRAW_INDEX_AUTO, AUTO, false, run_all);
        assert_eq!(
            verdict,
            if run_all {
                Verdict::Done
            } else {
                Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN)
            }
        );
        if run_all {
            expect(&scope, at, "draw.native.clean_inputs", 0, false);
        } else {
            expect(&scope, at, "draw.resolve.source_load_plan", 0, false);
        }
        record(&scope);
    }
}

fn colour_pass(record: &mut dyn FnMut(&Scope)) {
    let rect = (0, 0, 4, 4);
    let needed = (0, 0, 3, 4);
    let surface = surface(
        COLOR_BASE,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
    );
    let read = Some(color_pass::Read {
        surface,
        layers: (0, 1),
        samples: 1,
    });
    let mut r = rig();
    r.unrun.run_all = true;
    r.imgs.start.push((COLOR_BASE, hole::READ_BEFORE_WRITE));
    let mut named = BTreeSet::new();
    for (coverage, unknown, expected_area, diagnostic, dedup) in [
        (None, false, needed, true, Some(true)),
        (None, false, needed, true, Some(false)),
        (Some(needed), false, needed, false, None),
        (Some(rect), false, rect, false, None),
        (Some(rect), true, rect, true, None),
    ] {
        if let Some(coverage) = coverage {
            r.imgs.initialize_color(COLOR_BASE, 0, Some(coverage));
        }
        if unknown {
            r.unrun.raise("fixture_unbounded_preceding_writer");
        }
        let scope = target_scope(|visit| {
            let mut cx = Ctx::replay(
                Io {
                    arena: &r.arena,
                    rec: &mut r.rec,
                    holes: &mut r.holes,
                },
                &mut r.imgs,
                &r.store,
                &mut r.unrun,
            );
            let plan = color_pass::Plan::open::<true>(
                &mut cx,
                &mut named,
                &[read],
                &[None],
                needed,
                rect,
                Some(&mut allwhy::Evidence::default()),
                Some(visit),
            )
            .unwrap();
            assert_eq!(plan.area, expected_area);
            assert_eq!(
                plan.colors[0].unwrap().1,
                if diagnostic {
                    ColorLoad::Diagnostic
                } else {
                    ColorLoad::Load
                }
            );
        });
        expect(
            &scope,
            AT,
            "draw.color_pass.preferred_area",
            0,
            expected_area == rect,
        );
        expect(
            &scope,
            AT,
            "draw.color_pass.load_contents",
            8,
            expected_area == rect,
        );
        expect(&scope, AT, "draw.color_pass.unknown_writer", 0, !unknown);
        expect(&scope, AT, "draw.color_pass.diagnostic_load", 0, diagnostic);
        if let Some(first_visit) = dedup {
            expect(&scope, AT, "draw.color_pass.hole_dedup", 0, first_visit);
        }
        record(&scope);
    }
    let regs = regs_with(COLOR_BASE);
    let (mut tgt, _) = targets::decode(&regs, ColorSelect::of(&regs, 1)).unwrap();
    let mut target = tgt.colors[0].unwrap();
    for slot in 0..tgt.colors.len() {
        target.slot = slot as u8;
        tgt.colors.fill(None);
        for (image, decoded) in [
            (Some(surface), None),
            (None, Some(target)),
            (Some(surface), Some(target)),
        ] {
            let mut colors = [None; 8];
            colors[slot] = image;
            tgt.colors[slot] = decoded;
            let bound = image.is_some() && decoded.is_some();
            let scope =
                target_scope(|visit| color_pass::what_if_attachment_uses(&colors, &tgt, visit));
            expect(
                &scope,
                AT,
                "draw.color_pass.attachment_use",
                slot as u8,
                bound,
            );
            assert_eq!(
                color_pass::attachment_uses(&colors, &tgt).count(),
                usize::from(bound)
            );
            record(&scope);
        }
    }
}
