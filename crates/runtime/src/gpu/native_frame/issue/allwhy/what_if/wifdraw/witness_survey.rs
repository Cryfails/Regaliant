//! Fixtures for the survey and output-primitive witnesses in the draw catalogue.
//! Every case supplies data to the same producer used by WhatIf replay.

use super::*;
use allwhy::what_if::{Outcome, Scope, wifdraw::{self, test_checks}};

const AT: At = At {
    queue: 0,
    submit: 1,
    seq: 3,
    packet: 0x2000,
};
const COLOR: u64 = 0x10d0980000;

type Record<'a> = &'a mut dyn FnMut(&Scope);

fn visit_scope(record: Record<'_>, evaluate: impl FnOnce(&mut DrawVisit<'_>)) {
    let mut scope = Scope::default();
    evaluate(&mut DrawVisit {
        at: AT,
        scope: &mut scope,
    });
    record(&scope);
}

fn visit_command(
    rig: &mut Rig,
    regs: &Regs,
    opcode: u32,
    payload: &[u32],
    record: Record<'_>,
    customize: impl FnOnce(&mut CommandCtx<'_>),
    evaluate: impl FnOnce(&DrawLane, &CommandCtx<'_>, &Ctx<'_>, &mut DrawVisit<'_>),
) {
    let mut command = CommandCtx {
        queue: AT.queue,
        submit: AT.submit,
        seq: AT.seq,
        at: AT.packet,
        opcode,
        payload,
        regs,
        index_base: rig.index_base,
        index_count: rig.index_count,
        draw_indirect_base: rig.draw_indirect_base,
        dispatch_indirect_base: 0,
        bases_unknown: rig.bases_unknown,
        num_instances: 1,
        num_instances_set: true,
        predicated: false,
        instance_ids: None,
    };
    customize(&mut command);
    let mut cx = Ctx::replay(
        Io {
            arena: &rig.arena,
            rec: &mut rig.rec,
            holes: &mut rig.holes,
        },
        &mut rig.imgs,
        &rig.store,
        &mut rig.unrun,
    );
    cx.ring = rig.ring;
    visit_scope(record, |visit| evaluate(&rig.lane, &command, &cx, visit));
}

fn prefix(rig: &mut Rig, regs: &Regs, opcode: u32, payload: &[u32], record: Record<'_>) {
    visit_command(
        rig,
        regs,
        opcode,
        payload,
        record,
        |_| {},
        DrawLane::what_if_prefix,
    );
}

fn output_primitives(record: Record<'_>) {
    // AMD gfx103 VGT_DI_PRIM_TYPE and VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE.
    let mut regs = regs_with(COLOR);
    for primitive in 0..64 {
        regs.set(Space::Uc, 0x242, primitive);
        let expected = match primitive {
            1 => Some(0),
            2 | 3 => Some(1),
            4..=6 => Some(2),
            7 => Some(3),
            17 => Some(4),
            _ => None,
        };
        for output in 0..if expected.is_some() { 64 } else { 1 } {
            set(&mut regs, 0x28a6c, output);
            let mut scope = Scope::default();
            vgt::what_if(AT, &regs, false, Some(2), &mut scope);
            let outcome = expected.map_or(
                Outcome::NotApplicable("primitive_has_no_vgt_output_class"),
                |expected| Outcome::Exact(output == expected),
            );
            assert_eq!(
                test_checks(&scope, AT, "draw.vgt.output_primitive"),
                [(0, outcome, expected.map(|_| u64::from(output)))]
            );
            record(&scope);
        }
    }
}

fn packets_and_ranges(record: Record<'_>) {
    // PAL PFP packet layouts, plus the AGC private draw decoder. Exercise every supported
    // form's minimum length and the zero-work selector without issuing Vulkan commands.
    let mut regs = regs_with(COLOR);
    let mut r = rig();
    let base = r.arena.inner.base + 0x100;
    r.index_base = base;
    r.index_count = 8;
    r.draw_indirect_base = base;
    for (opcode, words) in [
        (op::DRAW_INDEX_AUTO, 2),
        (op::DRAW_INDEX_2, 5),
        (op::DRAW_INDEX_OFFSET_2, 4),
        (op::DRAW_INDIRECT, 4),
        (op::DRAW_INDEX_INDIRECT, 4),
        (op::DRAW_INDIRECT_MULTI, 9),
        (op::DRAW_INDEX_INDIRECT_MULTI, 9),
    ] {
        let payload = [0; 9];
        for length in [0, words - 1, words, 9] {
            prefix(&mut r, &regs, opcode, &payload[..length], record);
        }
    }
    visit_command(
        &mut r,
        &regs,
        0xff,
        &[],
        record,
        |c| c.num_instances_set = false,
        DrawLane::what_if_prefix,
    );
    for mode in 0..8 {
        set(
            &mut regs,
            targets::CB_COLOR_CONTROL,
            (0xcc << 16) | (mode << 4),
        );
        prefix(&mut r, &regs, op::DRAW_INDEX_AUTO, &[3, 2], record);
    }
    set(&mut regs, targets::CB_COLOR_CONTROL, 0x00cc0010);

    // Vulkan sized index binding, address alignment and signed/unsigned extent boundaries.
    for index_type in 0..4 {
        regs.set(Space::Uc, 0x243, index_type);
        for (address, offset, count, max) in [
            (base, 2, 3, 5),
            (base, 2, 3, 4),
            (base + 1, 0, 3, 3),
            (u64::MAX - 3, 2, 1, 3),
            (base + 0x8000, 0, 1, 1),
        ] {
            r.index_base = address;
            prefix(
                &mut r,
                &regs,
                op::DRAW_INDEX_OFFSET_2,
                &[max, offset, count, 0],
                record,
            );
        }
    }
    // The host mapping limit is below the draw predicate's 48-bit limit.
    // An end equal to the limit passes. A base at it or an end above it fails.
    let limit = super::super::super::ranges::GUEST_END;
    for (encoding, width) in [(0, 2), (1, 4)] {
        regs.set(Space::Uc, 0x243, encoding);
        for (address, count, pass) in [
            (limit - width, 1, true),
            (limit - width, 2, false),
            (limit, 1, false),
        ] {
            r.index_base = address;
            prefix(&mut r, &regs, op::DRAW_INDEX_OFFSET_2, &[count, 0, count, 0], &mut |scope| {
                let len = u64::from(count) * width;
                let range = GuestRange { base: address, len };
                assert_eq!(admit_draw_range_shape(&mut rdna::seal::Evaluation::off(), range).is_ok(), pass);
                assert_eq!(test_checks(scope, AT, "draw.range.shape"),
                    [(0, Outcome::Unresolved("survey_estimate"), Some(len))]);
                record(scope);
            });
        }
    }
    regs.set(Space::Uc, 0x243, 0);
    r.index_base = base;
    for sized in [true, false] {
        r.sized_index.set(sized);
        prefix(
            &mut r,
            &regs,
            op::DRAW_INDEX_OFFSET_2,
            &[4, 0, 3, 0],
            record,
        );
    }
    r.index_base = r.arena.inner.base + r.arena.inner.bytes.len() as u64 - 8;
    prefix(
        &mut r,
        &regs,
        op::DRAW_INDEX_OFFSET_2,
        &[4, 0, 4, 0],
        record,
    );
    r.sized_index.set(true);
    r.index_base = base;

    let range = GuestRange { base, len: 4 };
    r.unrun.note(range);
    r.arena
        .inner
        .save_holes
        .push((range, "cpu_rewrote_between_reads".to_owned()));
    prefix(
        &mut r,
        &regs,
        op::DRAW_INDEX_OFFSET_2,
        &[4, 0, 2, 0],
        record,
    );
}

fn indirect(record: Record<'_>) {
    // PAL DRAW_INDEX_INDIRECT_MULTI. Vulkan VkPhysicalDeviceFeatures plus
    // maxDrawIndirectCount and the aligned, minimum-size argument stride.
    let regs = regs_with(COLOR);
    let base = 0x10_0000;
    let count_at = base + 0x2000;
    let good = [0, 0, 0, 1 << 30, 3, count_at as u32, 0, 20, 0];
    for offered in [true, false] {
        let mut r = rig();
        r.index_base = base + 0x1000;
        r.index_count = 16;
        r.draw_indirect_base = base;
        r.count_feature.set(offered);
        r.indirect.set((if offered { 3 } else { 2 }, offered));
        r.arena.inner.bytes[0x2000..0x2004].copy_from_slice(&3u32.to_le_bytes());
        prefix(&mut r, &regs, op::DRAW_INDEX_INDIRECT_MULTI, &good, record);

        // A saved count of zero selects no argument record even with a nonzero packet count.
        r.arena.inner.bytes[0x2000..0x2004].fill(0);
        prefix(&mut r, &regs, op::DRAW_INDEX_INDIRECT_MULTI, &good, record);
        r.arena.inner.bytes[0x2000..0x2004].copy_from_slice(&3u32.to_le_bytes());
        // When a writer's count is absent, the selected loop has the
        // zero and nonzero classes. Cover them without reading a guessed count.
        r.arena.inner.save_holes.push((GuestRange { base: count_at, len: 4 }, "cpu_rewrote_between_reads".into()));
        prefix(&mut r, &regs, op::DRAW_INDEX_INDIRECT_MULTI, &good, record);
        r.arena.inner.save_holes.clear();
        r.arena.inner.save_holes.push((
            GuestRange {
                base: base + 20 + 12,
                len: 4,
            },
            "cpu_rewrote_between_reads".to_owned(),
        ));
        prefix(&mut r, &regs, op::DRAW_INDEX_INDIRECT_MULTI, &good, record);
        r.arena.inner.save_holes.clear();

        if offered {
            // Field interiors including an invalid stride between two valid aligned ones.
            for (word, value) in [
                (1, 0x843d_1190),
                (5, count_at as u32 + 2),
                (7, 21),
                (7, 24),
                (7, 16),
                (4, 0),
            ] {
                let mut payload = good;
                payload[word] = value;
                prefix(
                    &mut r,
                    &regs,
                    op::DRAW_INDEX_INDIRECT_MULTI,
                    &payload,
                    record,
                );
            }
            for loc in [
                0,
                1,
                GS_USER_DATA - 1,
                GS_USER_DATA,
                GS_USER_DATA + 15,
                GS_USER_DATA + 31,
                GS_USER_DATA + 32,
                u32::MAX,
            ] {
                let mut payload = good;
                payload[2] = loc;
                prefix(
                    &mut r,
                    &regs,
                    op::DRAW_INDEX_INDIRECT_MULTI,
                    &payload,
                    record,
                );
            }
            for field in 0..32 {
                let mut payload = good;
                payload[3] |= 1 << field;
                for opcode in [op::DRAW_INDEX_INDIRECT_MULTI, op::DRAW_INDIRECT_MULTI] {
                    prefix(&mut r, &regs, opcode, &payload, record);
                }
            }
            r.index_count = 0;
            prefix(&mut r, &regs, op::DRAW_INDEX_INDIRECT_MULTI, &good, record);
            r.bases_unknown = 1;
            prefix(&mut r, &regs, op::DRAW_INDEX_INDIRECT_MULTI, &good, record);
            r.bases_unknown = 0;
            r.draw_indirect_base = u64::MAX - 3;
            let mut payload = good;
            payload[0] = 4;
            prefix(
                &mut r,
                &regs,
                op::DRAW_INDEX_INDIRECT_MULTI,
                &payload,
                record,
            );
        }
    }
}

fn state_leaves(record: Record<'_>) {
    // Source for the field encodings and refusal cases: AMD gfx103 and RADV's
    // raster, stencil, view, blend, and ROP3 writers cited beside the drawstate predicates.
    let base = regs_with(COLOR);
    let mut targets = targets::decode(&base, ColorSelect::of(&base, 1)).unwrap().0;
    let color = targets.colors[0].unwrap();
    let select = ColorSelect {
        mrt_mask: 3,
        write_masks: 0xff,
        col_format: 0x44,
    };
    let evaluate = |regs: &Regs, targets: &Targets, record: Record<'_>, flags| {
        let facts = targets::ds_regs(
            regs,
            targets.depth.is_some(),
            targets.depth.is_some_and(|d| d.has_stencil),
        )
        .facts();
        visit_scope(record, |visit| {
            survey::observe_draw_state(
                regs,
                targets,
                &facts,
                select,
                &mut allwhy::Evidence::default(),
                Some(visit),
                |_| Some(crate::gpu::offer::Offer::blend_offered(flags)),
            );
        });
    };
    let blend = vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
    for prim in 0..64 {
        let mut regs = base.clone();
        regs.set(Space::Uc, 0x242, prim);
        set(&mut regs, 0x28a00, 0x0008_0008);
        set(&mut regs, 0x28a04, 0x0008_0008);
        set(&mut regs, 0x28a08, 8);
        evaluate(&regs, &targets, record, blend);
    }
    for (address, masks) in [
        (0x28814, [0, 1 << 3, 2 << 3, 3 << 3]),
        (0x28b94, [0, 1, 1 << 8, 1 << 31]),
        (0x2880c, [0, 1 << 7, 1 << 8, 1 << 12]),
        (0x28be4, [1, 0, 3, 1 << 30]),
        (0x28c38, [u32::MAX, 0x7fff_ffff, 0, 0x5555_5555]),
        (0x28b70, [0, 1, 0x18701, 0x18d01]),
        (0x28818, [0x43f, 0x43e, 0x53f, 0x63f]),
        (
            0x28810,
            [
                1 << 19,
                (1 << 19) | (1 << 16),
                (1 << 19) | 2,
                (1 << 19) | (1 << 18),
            ],
        ),
    ] {
        for word in masks {
            let mut regs = base.clone();
            set(&mut regs, address, word);
            evaluate(&regs, &targets, record, blend);
        }
    }

    // Point size's rare rectangular input, and the edge flag on point versus fill.
    for (mode, size) in [
        (0, 0x0008_0008),
        (1 << 3, 0x0008_0008),
        (1 << 3, 0x0008_000d),
    ] {
        let mut regs = base.clone();
        set(&mut regs, 0x28814, mode);
        set(&mut regs, 0x2881c, 1 << 17);
        set(&mut regs, 0x28a00, size);
        set(&mut regs, 0x28a04, 0x0010_0001);
        evaluate(&regs, &targets, record, blend);
    }
    for mode in 0..4 {
        for width in [0, 8, 19, 0xffff] {
            let mut regs = base.clone();
            regs.set(Space::Uc, 0x242, 2);
            set(&mut regs, 0x28bdc, mode << 11);
            set(&mut regs, 0x28a08, width);
            evaluate(&regs, &targets, record, blend);
        }
    }

    // Fixed-point depth clamp, stencil reference compatibility, and defined depth bias units.
    targets.depth = Some(targets::DepthTarget {
        base: DEPTH_BASE,
        stencil_base: stencil_base_after(DEPTH_BASE),
        width: color.width,
        height: color.height,
        format: vk::Format::D16_UNORM_S8_UINT,
        guest: vk::Format::D16_UNORM_S8_UINT,
        has_depth: true,
        has_stencil: true,
        slices: (0, 0),
        mip: 0,
        sw_modes: [0, 0],
        htile: None,
    });
    for (low, high, bias, stencil_ops) in [
        (0.0f32, 1.0f32, 0xf0, 0),
        (0.25, 0.75, 0xf0, 0),
        (-0.25, 1.25, 0x1f0, 0x23),
        (0.75, 0.25, 0x200, 0x20),
    ] {
        let mut regs = base.clone();
        set(&mut regs, 0x28800, 1 | 8 | (3 << 8));
        set(
            &mut regs,
            0x28020,
            if low > high {
                0x7fc0_2331
            } else {
                low.to_bits()
            },
        );
        set(&mut regs, 0x28024, high.to_bits());
        set(&mut regs, 0x28814, (1 << 11) | (1 << 12));
        set(&mut regs, 0x28b78, bias);
        set(&mut regs, 0x28430, 0x12ff_ff34);
        set(&mut regs, 0x2842c, stencil_ops);
        set(&mut regs, 0x28810, (1 << 19) | (3 << 26));
        set(&mut regs, 0x282d0, low.to_bits());
        set(&mut regs, 0x282d4, high.to_bits());
        set(&mut regs, 0x2881c, (1 << 21) | (1 << 19));
        for (i, word) in ds::viewport_words(&regs, 0).into_iter().enumerate() {
            set(&mut regs, 0x2843c + 24 + i as u32 * 4, word);
        }
        set(&mut regs, 0x282d8, 0.25f32.to_bits());
        set(&mut regs, 0x282dc, 0.75f32.to_bits());
        evaluate(&regs, &targets, record, blend);
    }
    targets.depth = None;

    for rop in 0..256 {
        let mut regs = base.clone();
        set(&mut regs, 0x28808, (rop << 16) | 0x10);
        evaluate(&regs, &targets, record, blend);
    }
    for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16_SFLOAT] {
        targets.colors[0] = Some(targets::ColorTarget { format, ..color });
        targets.colors[1] = Some(targets::ColorTarget {
            format,
            slot: 1,
            base: COLOR + 0x1000000,
            ..color
        });
        for (slot0, slot1, flags) in [
            (0, 0, blend),
            (1 << 30, 0, blend),
            (1 << 30, 1 << 31, vk::FormatFeatureFlags::empty()),
            ((1 << 30) | 0x1f, 0, blend),
            ((1 << 30) | (7 << 5), 0, blend),
        ] {
            let mut regs = base.clone();
            set(&mut regs, 0x28808, (0x66 << 16) | 0x10);
            set(&mut regs, 0x28780, slot0);
            set(&mut regs, 0x28784, slot1);
            evaluate(&regs, &targets, record, flags);
        }
    }
}

fn pair(vertex: StageIo, pixel: Option<StageIo>, instance: Instance) -> StagePair {
    StagePair {
        vertex,
        pixel,
        instance,
        header: None,
        slot_check: None,
        key: None,
        key_indirect: None,
        key_rt: None,
        key_rt_indirect: None,
        deferred: None,
        presence: u32::MAX,
        pixel_off: None, copy: false,
    }
}

fn stages(record: Record<'_>) {
    let (vertex, pixel, _) = textured(0x1000, 0x10_0100);
    let mut r = rig();
    let base = attachless_regs();
    let observe = |r: &mut Rig, regs: &Regs, stage_pair: &StagePair, record: Record<'_>| {
        visit_command(
            r,
            regs,
            op::DRAW_INDEX_AUTO,
            &[3, 2],
            record,
            |_| {},
            |lane, command, cx, visit| {
                lane.observe_stages(
                    &AT,
                    command,
                    cx,
                    stage_pair,
                    true,
                    &mut allwhy::Evidence::default(),
                    Some(visit),
                )
            },
        );
    };
    let ordinary = pair(vertex.clone(), pixel.clone(), Instance::NoSlot);
    for limit in [3839, 3840] {
        r.max_fb.set((limit, limit));
        observe(&mut r, &base, &ordinary, record);
    }
    let mut no_consumer = base.clone();
    set(&mut no_consumer, 0x2880c, 0);
    observe(&mut r, &no_consumer, &ordinary, record);
    let mut empty = base.clone();
    set(&mut empty, 0x28204, 0);
    set(&mut empty, 0x28208, (10 << 16) | 10);
    set(&mut empty, 0x28240, (20 << 16) | 20);
    set(&mut empty, 0x28244, (30 << 16) | 30);
    observe(&mut r, &empty, &ordinary, record);

    let mut unsupported_state = base.clone();
    set(&mut unsupported_state, 0x28818, 0x43e);
    observe(&mut r, &unsupported_state, &ordinary, record);
    let mut unsupported_targets = base.clone();
    set(
        &mut unsupported_targets,
        targets::CB_COLOR_CONTROL,
        0x00cc0040,
    );
    observe(&mut r, &unsupported_targets, &ordinary, record);
    let mut unknown_write = ordinary.pixel.clone().unwrap();
    unknown_write.writes_memory = None;
    observe(
        &mut r,
        &base,
        &pair(vertex.clone(), Some(unknown_write), Instance::NoSlot),
        record,
    );

    // Device report on either side of sampleRateShading while the program asks for the full rate.
    let mut sampled = base.clone();
    super::super::super::msaa::radv_words(&mut sampled, 1);
    let eqaa = targets::ctx(&sampled, 0x28804) | (1 << 4);
    set(&mut sampled, 0x28804, eqaa);
    set(&mut sampled, 0x28a4c, 1 << 16);
    for sample_rate_shading in [false, true] {
        r.msaa.set(Some(Capabilities {
            sample_rate_shading,
            ..Capabilities::default()
        }));
        observe(&mut r, &sampled, &ordinary, record);
    }
    for loc in [0, GS_USER_DATA + 9, GS_USER_DATA + 10] {
        let slotted = pair(vertex.clone(), pixel.clone(), Instance::Slot(9));
        visit_command(
            &mut r,
            &base,
            op::DRAW_INDIRECT,
            &[0, 0, loc, 2],
            record,
            |_| {},
            |lane, c, cx, visit| {
                lane.observe_stages(
                    &AT,
                    c,
                    cx,
                    &slotted,
                    true,
                    &mut allwhy::Evidence::default(),
                    Some(visit),
                )
            },
        );
    }
    let mut vertex = vertex;
    vertex.fetch = FetchProof::default().with_instance_id(Ok(true));
    let with_ids = pair(vertex, pixel, Instance::NoSlot);
    for (address, offered) in [(INDEX_AT, true), (INDEX_AT + 2, true), (INDEX_AT, false)] {
        r.indirect.set((64, offered));
        visit_command(
            &mut r,
            &index_regs(0),
            op::DRAW_INDEX_2,
            &[8, INDEX_AT as u32, 0, 6, 0],
            record,
            |c| c.instance_ids = Some(address),
            |lane, c, cx, visit| {
                lane.observe_stages(
                    &AT,
                    c,
                    cx,
                    &with_ids,
                    true,
                    &mut allwhy::Evidence::default(),
                    Some(visit),
                )
            },
        );
    }
}

fn stage_resources(record: Record<'_>) {
    use super::super::super::bindless::{TableFacts, with_test_table_facts};
    let mut r = rig();
    let regs = regs_with(COLOR);
    let base = r.arena.inner.base + 0x1000;
    let run = |r: &mut Rig, io: &StageIo, record: Record<'_>, stage| {
        visit_command(
            r,
            &regs,
            op::DRAW_INDEX_AUTO,
            &[3, 2],
            record,
            |_| {},
            |lane, _, cx, visit| {
                lane.observe_stage_items(
                    cx,
                    Some(1),
                    io,
                    stage,
                    &mut allwhy::Evidence::default(),
                    Some(visit),
                )
            },
        );
    };
    let mut buffer = io(
        0x21,
        vec![bind(0, BindingKind::Buffer(0))],
        vec![vsharp(base, 16)],
    );
    buffer.reads.push((base, 4));
    run(&mut r, &buffer, record, "vertex");
    r.arena.inner.save_holes.push((
        GuestRange { base, len: 4 },
        "cpu_rewrote_between_reads".into(),
    ));
    run(&mut r, &buffer, record, "vertex");
    r.arena.inner.save_holes.clear();
    let empty = io(
        0x21,
        vec![bind(0, BindingKind::Buffer(0))],
        vec![vsharp(base, 0)],
    );
    for offered in [true, false] {
        r.null_descriptor.set(offered);
        run(&mut r, &empty, &mut |scope| {
            assert_eq!(test_checks(scope, AT, "draw.stage.empty_buffer"),
                [(0, Outcome::Exact(offered), Some(0))]);
            record(scope);
        }, "vertex");
        let mut address = io(0x21, vec![bind(0, BindingKind::Address(0))], vec![vsharp(base, 0)]);
        address.addressing.on = true;
        run(&mut r, &address, &mut |scope| {
            assert_eq!(test_checks(scope, AT, "draw.stage.empty_buffer"),
                [(0, Outcome::NotApplicable("address_item"), Some(0))]);
            record(scope);
        }, "vertex");
    }
    buffer.address_mode = true;
    run(&mut r, &buffer, record, "vertex");

    // Each native buffer item form reaches the descriptor predicate with real
    // backing and with a resource of the wrong descriptor class.
    for kind in [BindingKind::Buffer(0), BindingKind::Address(0), BindingKind::TexelBuffer(0)] {
        for (resource, pass) in [(vsharp(base, 16), true), (tsharp(0x1234), false)] {
            let mut stage = io(0x21, vec![bind(0, kind)], vec![resource]);
            stage.addressing.on = matches!(kind, BindingKind::Address(_));
            for (part, name) in [(0, "vertex"), (1, "pixel")] {
                run(&mut r, &stage, &mut |scope| {
                    assert_eq!(stage.buffer(0).is_ok(), pass);
                    assert_eq!(test_checks(scope, AT, "draw.stage.buffer_descriptor"),
                        [(part, Outcome::Unresolved("survey_estimate"), Some(0))]);
                    record(scope);
                }, name);
            }
        }
    }

    let missing = io(
        0x21,
        vec![
            bind(0, BindingKind::Buffer(0)),
            bind(1, BindingKind::Image(1)),
            bind(2, BindingKind::ImageArray(2)),
            bind(3, BindingKind::Sampler(3)),
        ],
        vec![vsharp(base, 16)],
    );
    run(&mut r, &missing, record, "pixel");

    let (vertex, pixel) = storing(0x1234);
    let pixel = pixel.unwrap();
    run(&mut r, &pixel, record, "vertex");
    run(&mut r, &pixel, record, "pixel");
    run(&mut r, &vertex, record, "vertex");
    let (_, sampled, _) = textured(0x1000, base);
    run(&mut r, &sampled.unwrap(), record, "pixel");

    let Resolved::Image(t) = tsharp(0x1234) else {
        unreachable!()
    };
    let table = io(
        0x21,
        vec![bind(0, BindingKind::ImageArray(0))],
        vec![Resolved::ImageTable(vec![Some(t), None, Some(t)])],
    );
    let entries = table.table_extent_len(0).unwrap();
    for offset in [0, 31, 32, 63, 64, 95, 96, 97, 0x656f_b0ad, u32::MAX] {
        visit_scope(record, |visit| {
            survey::what_if_table_selection(visit, 1, 0, entries, Some(offset))
        });
    }
    for entries in [0, 1, tr::IMAGE_TABLE_LEN as usize, tr::IMAGE_TABLE_MAX as usize] {
        visit_scope(record, |visit| {
            survey::what_if_table_selection(visit, 1, 0, entries, None);
            assert_eq!(test_checks(visit.scope, AT, "draw.stage.image_table_selection"),
                [(1, Outcome::DrawDomain(wifdraw::Domain::TableIndex { entries: entries as u32 }), Some(0))]);
        });
    }
    for (nonuniform_sampled, update_after_bind_sampled, max_sampled) in [
        (true, true, 3),
        (false, true, 3),
        (true, false, 3),
        (true, true, 2),
    ] {
        with_test_table_facts(
            TableFacts {
                nonuniform_sampled,
                update_after_bind_sampled,
                max_sampled,
                max_samplers: 4,
            },
            || run(&mut r, &table, record, "pixel"),
        );
    }

    // The real image store determines whether a buffer read needs an image copy.
    // A save's GPU-only hole with no covering surface exercises the refusal.
    for image_hole in [false, true] {
        let mut arena = OneRun {
            base,
            bytes: vec![0; 64],
            save_holes: vec![],
        };
        if image_hole {
            arena
                .save_holes
                .push((GuestRange { base, len: 16 }, "gpu_image_contents".into()));
        }
        let mut images = super::super::super::images::NativeImages::new();
        let mut cx = Ctx::replay(
            Io {
                arena: &arena,
                rec: &mut r.rec,
                holes: &mut r.holes,
            },
            &mut images,
            &r.store,
            &mut r.unrun,
        );
        cx.ring = r.ring;
        let io = io(
            0x21,
            vec![bind(0, BindingKind::Buffer(0))],
            vec![vsharp(base, 16)],
        );
        visit_scope(record, |visit| {
            r.lane.observe_stage_items(
                &cx,
                Some(1),
                &io,
                "vertex",
                &mut allwhy::Evidence::default(),
                Some(visit),
            );
        });
    }
}

fn programs(record: Record<'_>) {
    use crate::gpu::native_pass::{direct::store_id::MrtClass, rres_sampler::SamplerCaps};
    let mut r = rig();
    let regs = regs_with(COLOR);
    let (vertex, pixel) = storing(0x1234);
    let pixel = pixel.unwrap();
    let select = ColorSelect::of(&regs, 1);
    let (tgt, facts) = targets::decode(&regs, select).unwrap();
    let state = state_of(&regs, &tgt, &facts, select, false).unwrap();
    let mut good = (*program(vec![], true)).clone();
    good.storage_images = vec![(GfxStage::Pixel, 0, 3)];
    good.mrt[0] = Some(MrtClass::Float);
    let mut bad = good.clone();
    bad.storage_images.clear();
    bad.ps_early_tests = true;
    bad.ps_tests_declare = rdna::translate::TestsDeclare::EarlyFragmentTests;
    bad.ps_pops_interlock = true;
    bad.pops_delivery_mask = rdna::translate::pops::WAVE_DELIVERY;
    bad.mrt[0] = Some(MrtClass::Uint);
    let shaders = GraphicsShaders {
        vertex: good.vertex,
        geometry: vk::ShaderEXT::null(),
        fragment: good.pixel.unwrap(),
    };
    let mut with_jobs = pair(vertex.clone(), Some(pixel.clone()), Instance::NoSlot);
    let job = resolve::GpuRes {
        res: 0,
        kind: resolve::Kind::Image,
        words: Vec::new(),
        table: false,
        written: false,
    };
    with_jobs.vertex.gpu_res = vec![job.clone()];
    for (program, count, ring) in [(&good, 1, 1), (&bad, resolve::MAX_JOBS + 1, 0)] {
        r.ring = ring;
        with_jobs.vertex.gpu_res.resize(count, job.clone());
        visit_command(
            &mut r,
            &regs,
            op::DRAW_INDEX_AUTO,
            &[3, 2],
            record,
            |_| {},
            |lane, c, cx, visit| {
                lane.observe_bound_program(
                    c,
                    cx,
                    &with_jobs,
                    program,
                    &tgt,
                    &facts,
                    &state,
                    None,
                    &Issue::Auto(3),
                    shaders,
                    targets::PopsForm::Off,
                    &mut allwhy::Evidence::default(),
                    Some(visit),
                )
            },
        );
    }

    // RDNA2 ISA Table 46: clamp encodings, force_degamma, and T# view compatibility.
    // The sampler uses the same decoder as NativeImages with a fabricated offer.
    for mirror_once in [false, true] {
        r.imgs.sampler_caps = Some(SamplerCaps {
            mirror_once,
            max_lod_bias: 16.0,
            max_anisotropy: 16.0,
            anisotropy: true,
            non_seamless: false,
        });
        for word in (0..8).chain([2 | (1 << 20), 2 | (1 << 15), 0x4ac0_0002]) {
            let mut io = io(
                0x29,
                vec![bind(0, BindingKind::Sampler(0))],
                vec![Resolved::Sampler([word, 0, 0, 0])],
            );
            io.sample_uses.push((1, 0, true, 1));
            io.resources.push(tsharp(0x1234));
            visit_command(
                &mut r,
                &regs,
                op::DRAW_INDEX_AUTO,
                &[3, 2],
                record,
                |_| {},
                |lane, _, cx, visit| {
                    lane.observe_samplers(
                        cx,
                        &io,
                        false,
                        io.items().unwrap(),
                        1,
                        &mut allwhy::Evidence::default(),
                        Some(visit),
                    )
                },
            );
        }
    }
}

fn attachments(record: Record<'_>) {
    // Vulkan VkAttachmentLoadOp: the depth and stencil planes have independent
    // read/overwrite proofs. The second pass uses the same attachment with a saved hole.
    let regs = regs_with_depth(COLOR, zctl(1), true);
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    for initial_hole in [false, true] {
        r.imgs.start = if initial_hole {
            vec![(DEPTH_BASE, hole::IMAGE_CONTENTS_UNPROVEN)]
        } else {
            vec![]
        };
        visit_command(
            &mut r,
            &regs,
            op::DRAW_INDEX_AUTO,
            &[3, 2],
            record,
            |_| {},
            |lane, _, cx, visit| {
                let reads = reads::Reads {
                    depth: Some(reads::Why::DepthTest),
                    stencil: Some(reads::Why::StencilTest),
                };
                lane.what_if_depth_load(cx, &regs, &reads, Some((0, 0, 3840, 2160)), visit);
            },
        );
    }

    resolve_framebuffer_limits(|scope| record(&scope));
}

fn resolve_framebuffer_limits(mut record: impl FnMut(Scope)) {
    // VkRenderingInfo VUIDs 07815 and 07816 bound width and height independently.
    let regs = resolve_regs();
    let source = targets::decode_resolve(&regs).unwrap().source;
    let (width, height) = (source.width, source.height);
    let extent = (u64::from(width) << 32) | u64::from(height);
    let mut baseline = rig();
    assert_eq!(baseline.auto(&regs), Verdict::Done);
    let baseline = baseline.take();

    for (limits, fits) in [
        ((width + 1, height + 1), true),
        ((width, height), true),
        ((width - 1, height), false),
        ((width, height - 1), false),
    ] {
        let want = if fits { Verdict::Done } else { Verdict::Skip(refusal::RESOLVE_EXTENT_OVER_DEVICE_LIMIT) };
        let mut strict = rig();
        strict.max_fb.set(limits);
        assert_eq!(strict.auto(&regs), want, "offer {limits:?}");
        let events = strict.take();
        if fits {
            assert_eq!(events, baseline);
        } else {
            assert_eq!(count(&events, "color_target"), 0);
            assert_eq!(count(&events, "begin"), 0);
        }

        let mut replay = rig();
        replay.max_fb.set(limits);
        let (verdict, at, scope) = replay.shadow_draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2]);
        assert_eq!(verdict, want, "offer {limits:?}");
        assert_eq!(replay.take(), events);
        assert_eq!(test_checks(&scope, at, "draw.resolve.recording_extent"),
            [(0, Outcome::Exact(fits), Some(extent))]);
        record(scope);
    }
}

pub(in crate::gpu::native_frame) fn resolve_seal_fixtures() -> Vec<rdna::seal::WitnessBatch> {
    use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, Run};

    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut batches = Vec::new();
    resolve_framebuffer_limits(|mut scope| batches.push(scope.take_sealed()));

    // Substitute only the missing device report. Retain the actual decoded
    // source rectangle and send the report through native resolve admission.
    let source = targets::decode_resolve(&resolve_regs()).unwrap().source;
    let extent = (source.width, source.height);
    let mut assumed = rdna::seal::WitnessBatch::default();
    for (limits, expected) in [
        (extent, Ok(())),
        ((extent.0 - 1, extent.1), Err(refusal::RESOLVE_EXTENT_OVER_DEVICE_LIMIT)),
        ((extent.0, extent.1 - 1), Err(refusal::RESOLVE_EXTENT_OVER_DEVICE_LIMIT)),
        ((extent.0 - 1, extent.1 - 1), Err(refusal::RESOLVE_EXTENT_OVER_DEVICE_LIMIT)),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut assumed, || Input {
            row: allwhy::what_if::wifdraw::RESOLVE_EXTENT_ROW,
            scenario: "assume_device_report",
            class: "substituted_framebuffer_limits",
            occurrence: Occurrence { command: 1, version: 1, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::Premise { missing: "device framebuffer limits", preserved: "zero origin and decoded CB resolve extent" },
            device_offer: (u64::from(limits.0) << 32) | u64::from(limits.1),
            specialization: "fixed_color_resolve",
        });
        assert_eq!(resolve_extent_admission(&mut evaluation, extent, limits), expected);
    }
    batches.push(assumed);
    batches
}

pub(in crate::gpu::native_frame) fn collect(record: Record<'_>) {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    output_primitives(record);
    packets_and_ranges(record);
    indirect(record);
    state_leaves(record);
    stages(record);
    stage_resources(record);
    programs(record);
    attachments(record);
}

#[test]
fn survey_witnesses_keep_strict_draw_commands_unchanged() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(COLOR);
    let mut strict = rig();
    let mut observed = rig();
    for r in [&mut strict, &mut observed] {
        script_textured(r, 0x1000, 0x10_0100);
    }
    let verdict = strict.auto(&regs);
    let (with_survey, _, _) = observed.shadow_draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2]);
    assert_eq!(verdict, Verdict::Done);
    assert_eq!(with_survey, verdict);
    assert_eq!(observed.take(), strict.take());
}
