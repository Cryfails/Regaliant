use super::*;
use allwhy::what_if::DRAW_RECORDING_BATCH_ROW;
use crate::gpu::native_frame::images::color_target_spec;
use crate::seal_audit::{Direction, DomainProof, RetiredProof};
use rdna::seal::RowKey;

// The original fixture also checks report values, including decisions whose
// results an earlier refusal prevents the draw from adopting. Those values
// no longer mint evidence. The shared audit checks their sealed counterparts.
pub(super) fn legacy_draw_outcomes(scope: &Scope, at: At, id: &str) -> Vec<(u8, bool)> {
    match id {
        "draw.predication" | "draw.stage.prepared" | "draw.inert_registers" | "draw.inert_stage_code"
        | "draw.inert_depth_setup" | "draw.targets.decoded" | "draw.resolve.distinct_images"
        | "draw.color_pass.attachment_use" | "draw.color_pass.unknown_writer" | "draw.packet.geometry_planned"
        | "draw.refused_writer_set" | "draw.refused_writer_unbounded_destination" | "draw.native.clean_inputs"
        | "draw.resolve.source_load_plan" | "draw.color_pass.diagnostic_load"
        | "draw.depth.overwrite_coverage" => {
            test_checks(scope, at, id).into_iter().filter_map(|(part, outcome, _)| {
                if id == "draw.inert_depth_setup" && part != 0 {
                    return None;
                }
                match outcome {
                    Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. }
                    | Outcome::DrawTainted { pass, .. } => Some((part, pass)),
                    _ => None,
                }
            }).collect()
        }
        _ => allwhy::what_if::wifdraw::test_native_outcomes(scope, at, id),
    }
}

const RESOLVE_DEVICE_ROW: RowKey<'static> = RowKey {
    family: "wifdraw", owner: "draw.rs::resolve_cb", check: "draw.resolve.unreached_environment",
    part: "device recording result", prerequisite: "vkEndCommandBuffer reports failure for the replay recording",
};
const INERT_STAGE_DEVICE_ROW: RowKey<'static> = RowKey {
    family: "wifdraw", owner: "draw.rs::run", check: "draw.inert_stage_code_missing_program",
    part: "device submission result", prerequisite: "vkQueueSubmit2 reports failure for the replay submission",
};
const RESOLVE_DEVICE_SOURCE: &str = "Vulkan vkCmdBeginRendering, vkEndCommandBuffer and vkQueueSubmit2";
const INERT_STAGE_DEVICE_SOURCE: &str = "Vulkan vkCmdBeginRendering, vkCmdDraw, vkEndCommandBuffer and vkQueueSubmit2";
const IDENTITY_SOURCE: &str = "Vulkan VkImageCreateInfo and native resolve decode and target binding";
const IDENTITY_PREMISES: &str = "fixed color resolve decoded and both native color targets bound";
const IDENTITY_CLASSES: &[(&str, &str)] = &[("observed", "bound_resolve_images")];

pub(crate) fn domains() -> [DomainProof<'static>; 7] {
    const START_PREMISES: &str = "saved replay constructs VkDraw, which inherits DrawDevice::draw_start";
    const PREDICATE_PREMISES: &str = "identified draw has predication enabled and its GPU predicate is unresolved";
    const ALPHA_PREMISES: &str = "DB_ALPHA_TO_MASK and DB_SHADER_CONTROL words reach the alpha to coverage state";
    const ALPHA_CLASSES: &[(&str, &str)] = &[("native_guard", "alpha_dither")];
    const COLOR_PREMISES: &str = "color slot has a native bound surface and a decoded target";
    const COLOR_CLASSES: &[(&str, &str)] = &[
        ("bound_color_attachment", "slot0"), ("bound_color_attachment", "slot1"),
        ("bound_color_attachment", "slot2"), ("bound_color_attachment", "slot3"),
        ("bound_color_attachment", "slot4"), ("bound_color_attachment", "slot5"),
        ("bound_color_attachment", "slot6"), ("bound_color_attachment", "slot7"),
    ];
    [
        DomainProof {
            row: RowKey { family: "wifdraw", owner: "draw.rs::run", check: "draw.recorder.start",
                part: "predicate part", prerequisite: "actual recorder draw start" },
            direction: Direction::PassesForAll,
            predicate: "draw.recorder.start", branch: "draw.recorder.start.yes",
            source: "actual device recorder draw-start result", premises: START_PREMISES,
            classes: &[("observed", "draw_start")],
            exclusion: "default draw_start returns Ok without reading device properties or rotating the live queue",
            test: "fixdrawsc_replay_draw_start",
            executable: |classes, premises| classes == [("observed", "draw_start")]
                && premises == START_PREMISES && VkDraw::new().is_ok_and(|mut dev| dev.draw_start().is_ok()),
            earlier_stop: None, stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wifdraw", owner: "draw.rs::what_if_packet", check: "draw.predication",
                part: "0", prerequisite: "identified draw" },
            direction: Direction::FailsForAll,
            predicate: "draw.predication", branch: "draw.predication.refused",
            source: "AGC command predicate proof", premises: PREDICATE_PREMISES,
            classes: &[("unresolved_predicate", "predicated_packet")],
            exclusion: "every value of the unread predicate leaves the captured predication bit set, which stops this native draw",
            test: "fixdrawsc_predication_domain",
            executable: |classes, premises| classes == [("unresolved_predicate", "predicated_packet")]
                && premises == PREDICATE_PREMISES
                && !draw_predication::<false>(true, None) && draw_predication::<false>(false, None),
            earlier_stop: None, stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wifdraw", owner: "draw/color_pass.rs::attachment_uses",
                check: "draw.color_pass.attachment_use", part: "predicate part", prerequisite: "bound surface and target" },
            direction: Direction::PassesForAll,
            predicate: "draw.color_pass.attachment_use", branch: "draw.color_pass.attachment_use.declared",
            source: "Vulkan VkAttachmentLoadOp and ordered native attachment ledger", premises: COLOR_PREMISES,
            classes: COLOR_CLASSES,
            exclusion: "Some surface zipped with Some target yields one ImageUse for any native handle, slice and layer count",
            test: "fixdrawsc_color_attachment_domain",
            executable: |classes, premises| classes == COLOR_CLASSES && premises == COLOR_PREMISES
                && attachment_uses_cover_slots(None),
            earlier_stop: None, stop_inputs: &[],
        },
        DomainProof {
            row: RESOLVE_IDENTITY_ROW,
            direction: Direction::PassesForAll,
            predicate: "draw.resolve.distinct_images", branch: "draw.resolve.distinct_images.distinct",
            source: IDENTITY_SOURCE, premises: IDENTITY_PREMISES, classes: IDENTITY_CLASSES,
            exclusion: concat!(
                "decode requires 2, 4 or 8 samples at slot 0 and 1 at slot 1. ",
                "materialize_target matches Family::samples or creates the image with those samples. ",
                "reshape rejects a second same-base write bind of a different family in the same command. ",
                "VkImageCreateInfo::samples is fixed for each image. Replay retains retired allocations, ",
                "and Vulkan 1.3 privateData is enabled at device creation, guaranteeing unique live handles.",
            ),
            test: "fixdrawsc5_resolve_identity_domain",
            executable: |classes, premises| classes == IDENTITY_CLASSES && premises == IDENTITY_PREMISES
                && resolve_bind_sample_domain(),
            earlier_stop: None, stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wifdraw",
                owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::alpha_to_coverage",
                check: "draw.state.alpha_to_coverage", part: "occurrence",
                prerequisite: "draw state descendant with proved register and route inputs" },
            direction: Direction::PassesForAll,
            predicate: "draw.state.alpha_to_coverage", branch: "draw.state.alpha_to_coverage.accepted",
            source: "AMD Mesa gfx103.json and AGC register provenance", premises: ALPHA_PREMISES,
            classes: ALPHA_CLASSES,
            exclusion: "every DB_ALPHA_TO_MASK word (enable, four offsets, round) and DB_SHADER_CONTROL word is one PC state, alpha to coverage on or off: the decision never refuses",
            test: "seal_fixed_draw_state_fixture",
            executable: |classes, premises| classes == ALPHA_CLASSES && premises == ALPHA_PREMISES
                && (0..1u32 << 17).all(|word| [0u32, 1 << 11, 1 << 7, !0].into_iter()
                    .all(|shader| crate::gpu::native_frame::drawstate::alpha_to_coverage(word, shader).is_ok())),
            earlier_stop: None, stop_inputs: &[],
        },
        DomainProof {
            row: RESOLVE_DEVICE_ROW,
            direction: Direction::DeviceReportsAtBatch { batch: DRAW_RECORDING_BATCH_ROW },
            predicate: "draw.recording.end", branch: "draw.recording.end.failed",
            source: RESOLVE_DEVICE_SOURCE, premises: RESOLVE_DEVICE_ROW.prerequisite, classes: &[],
            exclusion: "vkCmdBeginRendering returns void for every legal recording; vkEndCommandBuffer and vkQueueSubmit2 report at command-buffer and submission scope, with no resolve occurrence",
            test: "fixdrawsc5_vulkan_recording_status_scope",
            executable: |classes, premises| classes.is_empty() && premises == RESOLVE_DEVICE_ROW.prerequisite
                && vulkan_recording_status_is_batch_scoped(),
            earlier_stop: None, stop_inputs: &[],
        },
        DomainProof {
            row: INERT_STAGE_DEVICE_ROW,
            direction: Direction::DeviceReportsAtBatch { batch: DRAW_RECORDING_BATCH_ROW },
            predicate: "draw.recording.submit", branch: "draw.recording.submit.failed",
            source: INERT_STAGE_DEVICE_SOURCE, premises: INERT_STAGE_DEVICE_ROW.prerequisite, classes: &[],
            exclusion: "vkCmdBeginRendering and vkCmdDraw return void; vkEndCommandBuffer and vkQueueSubmit2 report at command-buffer and submission scope, with no draw or shader-program occurrence",
            test: "fixdrawsc5_vulkan_recording_status_scope",
            executable: |classes, premises| classes.is_empty() && premises == INERT_STAGE_DEVICE_ROW.prerequisite
                && vulkan_recording_status_is_batch_scoped(),
            earlier_stop: None, stop_inputs: &[],
        },
    ]
}
pub(crate) fn batches() -> Vec<rdna::seal::WitnessBatch> {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().expect("native draw seal fixtures require Vulkan");
    crate::hle::kernel::time::init_fixture_once(1_000_000_000);
    let mut batches = vec![guards(), depth_coverage(), attachment_bindings(), color_load_plans()];
    batches.extend(packet_geometry());
    batches.extend(stages());
    batches.extend(resolve());
    batches.extend(batch_recorder_results());
    batches.extend(load_writer_plans());
    let mut scope = Scope::seal_fixture();
    assert!(attachment_uses_cover_slots(Some(&mut scope)));
    batches.push(scope.take_sealed());
    batches
}

fn attachment_uses_cover_slots(mut scope: Option<&mut Scope>) -> bool {
    let mut rig = NativeRig::new();
    let mut covered = true;
    for slot in 0..8 {
        let regs = small_color(slot);
        let (targets, _) = targets::decode(&regs, ColorSelect::of(&regs, 1 << slot)).unwrap();
        let mut surfaces = [None; 8];
        covered &= color_pass::attachment_uses(&surfaces, &targets).count() == 0;
        surfaces[slot as usize] = Some(rig.bind_color(&regs, slot));
        covered &= color_pass::attachment_uses(&surfaces, &targets).count() == 1;
        if let Some(scope) = scope.as_deref_mut() {
            let mut uses = Vec::new();
            color_pass::declare_attachment_uses(&surfaces, &targets, &mut uses, &mut DrawVisit { at: AT, scope });
            covered &= uses.len() == 1;
        }
    }
    rig.finish();
    covered
}

fn depth_coverage() -> rdna::seal::WitnessBatch {
    let mut rig = NativeRig::new();
    let mut regs = native_regs(small_depth());
    set(&mut regs, targets::CB_COLOR_CONTROL, 0x00cc0000);
    rig.native_program(&coverproof::tests::big_triangle_program());
    let mem = StageMem { arena: &rig.arena, images: &rig.imgs,
        sub: rig.arena.submission(0, 1), shaders: Some(&rig.shaders) };
    let pair = rig.lane.stages.prepare_depth_cover(&regs, &mem).unwrap();
    let select = ColorSelect::of(&regs, 0);
    let (targets, facts) = targets::decode(&regs, select).unwrap();
    let state = state_of(&regs, &targets, &facts, select, false).unwrap();
    let save = coverproof::SaveBytes { arena: &rig.arena, unrun: &|_| false,
        image_newer: &|range| rig.imgs.guest_sync_owed(&rig.arena, range) };
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at: AT, scope: &mut scope };
    for (vertices, split, covered) in [(2, false, false), (3, false, true), (3, true, false)] {
        let issue = Issue::Auto(vertices);
        let actual = prove_depth_overwrite::<true>(&pair, &regs, &issue, 1, &state, &targets,
            split, &save, Some(&mut visit));
        assert_eq!(actual.is_ok(), covered);
        assert_eq!(actual, prove_depth_overwrite::<false>(&pair, &regs, &issue, 1, &state,
            &targets, split, &save, None));
    }
    rig.finish();
    scope.take_sealed()
}

/// The VGT rows of `catalogue/retired.tsv`: the file holds each row's key and covering refusals, and
/// this names the check that proves the census has no draw consumer.
pub(crate) fn retirements() -> Vec<RetiredProof<'static>> {
    crate::seal_audit::retired::proofs("wifdraw", |test| match test {
        "vgt_census_has_no_draw_consumer" => Some((|| *std::sync::OnceLock::get_or_init(&VGT_NO_CONSUMER, vgt_census_has_no_draw_consumer)) as fn() -> bool),
        "multisample_metadata_has_no_refusal" => Some((|| *std::sync::OnceLock::get_or_init(&MSAA_METADATA_NO_REFUSAL, multisample_metadata_has_no_refusal)) as fn() -> bool),
        "es_gs_pgm_hi_words_have_no_draw_consumer" => {
            Some((|| *std::sync::OnceLock::get_or_init(&ES_GS_HI_NO_CONSUMER, crate::gpu::native_frame::stagedecode::r8_tests::es_gs_pgm_hi_words_have_no_draw_consumer)) as fn() -> bool)
        }
        "ge_indx_offset_has_no_draw_gate" => Some((|| *std::sync::OnceLock::get_or_init(&VGT_INDX_OFFSET_NO_GATE, ge_indx_offset_has_no_draw_gate)) as fn() -> bool),
        "vgt_not_eop_has_no_draw_consumer" => Some((|| *std::sync::OnceLock::get_or_init(&VGT_NOT_EOP_NO_CONSUMER, vgt_not_eop_has_no_draw_consumer)) as fn() -> bool),
        "exec_if_overlapped_has_no_draw_consumer" => {
            Some((|| *std::sync::OnceLock::get_or_init(&EXEC_OVERLAP_NO_CONSUMER, crate::gpu::native_frame::targets::tests::exec_if_overlapped_has_no_draw_consumer)) as fn() -> bool)
        }
        _ => None,
    })
}

static EXEC_OVERLAP_NO_CONSUMER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

static ES_GS_HI_NO_CONSUMER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

static VGT_NO_CONSUMER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static MSAA_METADATA_NO_REFUSAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// The retired row `draw.color.multisample_metadata` (CB_COLORn_INFO FAST_CLEAR or COMPRESSION with multisample fragments, once a refusal) has no
/// decision consumer: on every colour slot, every fragment count and every value of the two flags, the target is described exactly as it is with
/// both flags clear, apart from `compressed` (the guest bytes are the console's compressed storage, so the frame-start contents are a named
/// hole). What a flag does to the card's samples is carried by the planes' own rules (`target_cmask_fmask_fill_unmodeled`,
/// `target_meta_extent_unproven`, `target_base_unproven:cmask|fmask`), which the retirement names.
fn multisample_metadata_has_no_refusal() -> bool {
    (0..8u32).all(|slot| (0..4u32).all(|log2| {
        let regs = |flags: u32| {
            let mut r = Regs::new();
            set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
            set(&mut r, 0x28C70 + 0x3C * slot, (10 << 2) | (flags << 13));
            set(&mut r, 0x28C74 + 0x3C * slot, (log2 << 12) | (log2 << 15));
            set(&mut r, 0x28EC0 + 4 * slot, (127 << 14) | 63);
            set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
            set(&mut r, 0x28C7C + 0x3C * slot, 0x2000_0000);
            set(&mut r, 0x28C84 + 0x3C * slot, 0x2100_0000);
            r
        };
        let plain = color_target_spec(&regs(0), slot);
        (0..4u32).all(|flags| match (&plain, color_target_spec(&regs(flags), slot)) {
            (Ok(plain), Ok(with)) => crate::gpu::native_frame::images::TargetSpec { compressed: plain.compressed || flags != 0, ..*plain } == with,
            _ => false,
        })
    }))
}

static VGT_NOT_EOP_NO_CONSUMER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static VGT_INDX_OFFSET_NO_GATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// GE_INDX_OFFSET (uconfig 0x30928, 32 bits: `INDX_OFFSET` 31:0) is the draw's index offset and the recorder takes every value as Vulkan's `vertexOffset`
/// (`draw.rs` `index_offset_of`), so its zero-only rule (part 48 of `draw.vgt.field`) is gone: no value of the register moves the gate, and the what-if
/// records the parts around it (47 and 49) and none for 48. No draw refuses it (an indirect draw's args job adds it to every record, `rdna::kernels::ARGS_ADD_VERTEX`; the named stop `ge_indx_offset_indirect` is gone).
fn ge_indx_offset_has_no_draw_gate() -> bool {
    const INDX_OFFSET: u32 = 0x30928;
    let base = native_regs(decompress_regs());
    let baseline = [vgt::gate(&base, false), vgt::gate(&base, true)];
    for word in std::iter::once(0).chain((0..32).map(|bit| 1_u32 << bit)).chain([u32::MAX]) {
        let mut regs = base.clone();
        set(&mut regs, INDX_OFFSET, word);
        if [vgt::gate(&regs, false), vgt::gate(&regs, true)] != baseline {
            return false;
        }
    }
    [true, false].into_iter().all(|indexed| {
        let mut scope = Scope::seal_fixture();
        vgt::what_if(AT, &base, indexed, Some(if indexed { 0 } else { 2 }), &mut scope);
        let parts: Vec<u8> = test_checks(&scope, AT, "draw.vgt.field").into_iter().map(|check| check.0).collect();
        parts.contains(&47) && parts.contains(&49) && !parts.contains(&48)
    })
}

/// VGT_DRAW_INITIATOR.NOT_EOP (bit 5) only lets the hardware merge draws into one wave (Mesa `radv_cs_emit_draw_indexed_packet`), so the engine
/// takes both values (`vgt::initiator`) and its catalogue part (3 of `draw.initiator.field`) has no decision: the word with the bit set decides as
/// the same word without it for every single-bit variation of both draw forms, and the what-if records the other six parts and none for part 3.
fn vgt_not_eop_has_no_draw_consumer() -> bool {
    const NOT_EOP: u32 = 0x20;
    let base = native_regs(decompress_regs());
    for source in [0u32, 2] {
        if vgt::initiator(source | NOT_EOP, source).is_err() {
            return false;
        }
        for bit in (0..32).filter(|&bit| 1_u32 << bit != NOT_EOP) {
            let word = source ^ (1 << bit);
            if vgt::initiator(word | NOT_EOP, source) != vgt::initiator(word, source) {
                return false;
            }
        }
    }
    [(true, NOT_EOP), (false, 2 | NOT_EOP)].into_iter().all(|(indexed, word)| {
        let mut scope = Scope::seal_fixture();
        vgt::what_if(AT, &base, indexed, Some(word), &mut scope);
        let parts: Vec<u8> = test_checks(&scope, AT, "draw.initiator.field").into_iter().map(|check| check.0).collect();
        parts == [0, 1, 2, 4, 5, 6]
    })
}

fn vgt_census_has_no_draw_consumer() -> bool {
    let base = native_regs(decompress_regs());
    let baseline = [vgt::gate(&base, false), vgt::gate(&base, true)];
    let mut scope = Scope::seal_fixture();
    let mut surveys = 0;
    for &(addr, mask, name) in vgt::ANY_COUNTED {
        let mut regs = base.clone();
        for &(field, _, _) in vgt::ANY_COUNTED {
            regs.unprove_addr(field);
        }
        vgt::replay_census(&regs, &mut DrawVisit { at: AT, scope: &mut scope });
        if !test_checks(&scope, AT, name).is_empty() {
            return false;
        }
        // The survey count is a bit-mask OR. Toggling each bit tests the
        // complete basis, including bits outside the field's mask.
        for word in std::iter::once(0).chain((0..32).map(|bit| 1_u32 << bit)).chain([u32::MAX]) {
            set(&mut regs, addr, word);
            if [vgt::gate(&regs, false), vgt::gate(&regs, true)] != baseline
                || vgt::no_effect_nonzero(&regs).contains(&name) != (word & mask != 0)
            {
                return false;
            }
            vgt::replay_census(&regs, &mut DrawVisit { at: AT, scope: &mut scope });
            let expected = word & mask != 0;
            surveys += usize::from(expected);
            let observed = allwhy::what_if::wifdraw::test_draw_surveys(&scope);
            if observed.len() != surveys
                || (expected && observed.last().is_none_or(|entry| entry.row != vgt::census_row(name)))
                || test_checks(&scope, AT, name).last().is_some_and(|(_, _, value)| *value == Some(u64::from(word))) != expected
            {
                return false;
            }
        }
    }
    scope.take_sealed().events().count() == 0 && counted_vgt_words_keep_draw_delivery()
}

fn counted_vgt_words_keep_draw_delivery() -> bool {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let baseline = index_regs(0);
    let mut changed = baseline.clone();
    for &(addr, _, _) in vgt::ANY_COUNTED {
        set(&mut changed, addr, u32::MAX);
    }
    [op::DRAW_INDEX_AUTO, op::DRAW_INDEX_OFFSET_2].into_iter().all(|opcode| {
        let payload: &[u32] = if opcode == op::DRAW_INDEX_AUTO { AUTO } else { &[64, 0, 6, 0] };
        let mut control = indexed_rig();
        let mut varied = indexed_rig();
        let baseline = control.draw(&baseline, opcode, payload, 1, false);
        let actual = varied.draw(&changed, opcode, payload, 1, false);
        control.close();
        varied.close();
        baseline == Verdict::Done && actual == baseline && varied.take() == control.take()
    })
}

#[test]
fn fixdrawsc2_vgt_census_has_no_draw_consumer() {
    assert!(vgt_census_has_no_draw_consumer());
}

fn resolve_bind_sample_domain() -> bool {
    // Each slot has three sample bits and two fragment bits. The other
    // decode and bind conditions only narrow these admitted sample pairs.
    let regs = resolve_regs();
    (0..32).all(|source| {
        (0..32).all(|dest| {
            let source_samples = source & 7;
            let source_fragments = source >> 3;
            let valid = source_samples == source_fragments && source_fragments != 0 && dest == 0;
            let mut input = regs.clone();
            set(&mut input, 0x28c74, source << 12);
            set(&mut input, 0x28c74 + 0x3c, dest << 12);
            match targets::decode_resolve(&input) {
                Ok(pair) => valid && pair.samples == 1 << source_fragments
                    && color_target_spec(&input, 0).is_ok_and(|t| t.samples == pair.samples)
                    && color_target_spec(&input, 1).is_ok_and(|t| t.samples == 1),
                Err(_) => !valid,
            }
        })
    })
}

#[test]
fn fixdrawsc5_resolve_identity_domain() {
    assert!(resolve_bind_sample_domain());
}

fn packet_geometry() -> Vec<rdna::seal::WitnessBatch> {
    let mut batches = Vec::new();
    let indexed = index_regs(0);
    let auto = regs_with(0x10_d098_0000);
    // Each opcode reaches the production Option<Issue> with its own
    // layout. Single indirect is always one record, even when that
    // record's eventual GPU work is empty. Multi counts are packet words.
    for (opcode, regs, packet, count_word) in [
        (op::DRAW_INDEX_AUTO, &auto, vec![3, 2], Some(0)),
        (op::DRAW_INDEX_OFFSET_2, &indexed, vec![64, 0, 6, 0], Some(2)),
        (op::DRAW_INDEX_2, &indexed, vec![64, 0x10_1000, 0, 6, 0], Some(3)),
        (op::DRAW_INDEX_INDIRECT, &indexed, vec![0x40, 0, 0, 0], None),
        (op::DRAW_INDIRECT, &auto, vec![0x40, 0, 0, 2], None),
        (op::DRAW_INDEX_INDIRECT_MULTI, &indexed, vec![0x40, 0, 0, 0, 2, 0, 0, 20, 0], Some(4)),
        (op::DRAW_INDIRECT_MULTI, &auto, vec![0x40, 0, 0, 0, 2, 0, 0, 16, 2], Some(4)),
    ] {
        for empty in [false, true] {
            let mut packet = packet.clone();
            if empty {
                let Some(word) = count_word else { continue };
                packet[word] = 0;
            }
            let mut diagnostic = indexed_rig();
            let mut strict = indexed_rig();
            let (verdict, _, mut scope) = diagnostic.shadow_draw(regs, opcode, &packet);
            assert_eq!(verdict, strict.draw(regs, opcode, &packet, 1, false));
            let batch = scope.take_sealed();
            assert!(batch.events().any(|(event, _, input)| {
                input.row == DRAW_GEOMETRY_ROW && Some(input.class) == packet_form(opcode)
                    && event.outcome() == if empty { rdna::seal::Outcome::Fail } else { rdna::seal::Outcome::Pass }
            }), "missing geometry decision for {opcode:#x} ({verdict:?})");
            batches.push(batch);
        }
    }
    batches
}

fn attachment_bindings() -> rdna::seal::WitnessBatch {
    let mut rig = NativeRig::new();
    let mut scope = Scope::seal_fixture();
    for slot in 0..8u32 {
        let regs = small_color(slot);
        for valid in [true, false] {
            let mut input = regs.clone();
            if !valid { set(&mut input, 0x28c60 + 0x3c * slot, 0); }
            let mut visit = DrawVisit { at: AT, scope: &mut scope };
            let bound = bind_draw_color::<true>(&mut rig.context(), &input, slot, None, Some(&mut visit));
            let mut colors = Vec::new();
            let mut clear = None;
            let adopted = admit_color_attachment::<true>(bound, slot as u8, Some(COLOR_BASE),
                &mut colors, &mut clear, Some(&mut visit));
            let mut control = Vec::new();
            assert_eq!(adopted, admit_color_attachment::<false>(bound, slot as u8, Some(COLOR_BASE),
                &mut control, &mut None, None));
            assert_eq!(adopted.is_ok(), valid);
            assert_eq!(colors, control);
        }
    }
    for valid in [true, false] {
        let mut regs = small_depth();
        if !valid {
            set(&mut regs, 0x28048, 0);
            set(&mut regs, 0x28050, 0);
        }
        let mut visit = DrawVisit { at: AT, scope: &mut scope };
        let bound = bind_draw_depth::<true>(&mut rig.context(), &regs, None, false, Some(&mut visit));
        let expected = bound.as_ref().map(|(surface, _)| Some(*surface)).map_err(|why| *why);
        let adopted = admit_depth_attachment::<true>(bound, SMALL_DEPTH, Some(&mut visit));
        assert_eq!(adopted.is_ok(), valid);
        assert_eq!(adopted.map(|(surface, _)| surface), expected);
    }
    rig.finish();
    scope.take_sealed()
}

fn color_load_plans() -> rdna::seal::WitnessBatch {
    let mut rig = NativeRig::new();
    let mut scope = Scope::seal_fixture();
    for slot in 0..8 {
        let regs = small_color(slot);
        let surface = rig.bind_color(&regs, slot);
        let mut reads = [None; 8];
        reads[slot as usize] = Some(color_pass::Read { surface, level: 0, layers: (0, 1), samples: 1 });
        for (clear, unknown, covered) in [
            (true, false, false), (true, true, false),
            (false, false, false), (false, true, false),
            (false, false, true), (false, true, true),
        ] {
            rig.unrun = Unrun::default();
            rig.unrun.run_all = true;
            if covered {
                rig.clear(surface, AREA, 1);
            } else {
                rig.imgs.refuse_color_area(surface.base, 0, (0, 1), AREA);
            }
            if unknown { rig.unrun.raise("register_unwritten:CB_COLOR_CONTROL"); }
            let mut clears = [None; 8];
            clears[slot as usize] = clear.then_some([0; 4]);
            let mut visit = DrawVisit { at: AT, scope: &mut scope };
            let mut named = BTreeSet::new();
            let mut evidence = allwhy::Evidence::default();
            let plan = color_pass::Plan::open::<true>(&mut rig.context(), &mut named, &reads, &clears,
                AREA, AREA, Some(&mut evidence), Some(&mut visit)).unwrap();
            let expected = if clear { ColorLoad::Clear([0; 4]) }
                else if unknown || !covered { ColorLoad::Diagnostic }
                else { ColorLoad::Load };
            assert_eq!(plan.colors[slot as usize], Some((surface.view, expected)));
            rig.unrun.run_all = false;
            let control = color_pass::Plan::open::<false>(&mut rig.context(), &mut named, &reads, &clears,
                AREA, AREA, None, None);
            if expected == ColorLoad::Diagnostic {
                assert_eq!(control.err(), Some(if unknown { refusal::UNRUN_WRITER_READ } else { refusal::COLOR_LOAD_UNPROVEN }));
            } else {
                assert_eq!(control.unwrap().colors, plan.colors);
            }
        }
    }
    rig.finish();
    scope.take_sealed()
}

fn guards() -> rdna::seal::WitnessBatch {
    use crate::gpu::native_frame::savedstore::SavedStore;
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at: AT, scope: &mut scope };
    let mut rig = NativeRig::new();
    assert!(rig.lane.start_draw::<true>(Some(&mut visit)).is_ok());

    let (store, key) = SavedStore::draw_lookup_fixture(&coverproof::tests::big_triangle_program());
    rig.shaders = store;
    assert!(lookup_draw_program::<true>(&rig.context(), &key, Some(&mut visit)).is_ok());
    assert!(lookup_draw_program::<true>(&rig.context(), &GraphicsKey { vertex: key.vertex ^ 1, ..key }, Some(&mut visit)).is_err());

    for (bound, planned) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut evaluation = inert_depth_evaluation(&mut visit).unwrap();
        assert_eq!(select_inert_depth(&mut evaluation, bound, || {
            assert!(bound, "unbound depth queried the image store");
            planned
        }), bound && !planned);
    }

    let base = 0x10_d098_0000;
    let mut regs = regs_with(base);
    for mode in [1, 2] {
        set(&mut regs, targets::CB_COLOR_CONTROL, 0x00cc0000 | (mode << 4));
        let selection = ColorSelect::of(&regs, 1);
        let decoded = targets::decode_with(&regs, selection, crate::gpu::offer_modes::current());
        let expected = decoded.is_ok();
        let mut evaluation = draw_targets_evaluation(&mut visit).unwrap();
        assert_eq!(admit_draw_targets(&mut evaluation, decoded).is_ok(), expected);
    }
    rig.finish();
    scope.take_sealed()
}

fn native_draw(rig: &mut NativeRig, regs: &Regs, args: &[u32], predicated: bool) -> (Verdict, Scope) {
    let command = CommandCtx {
        queue: AT.queue, submit: AT.submit, seq: AT.seq, at: AT.packet, opcode: op::DRAW_INDEX_AUTO,
        payload: args, regs, index_base: 0, index_count: 0, draw_indirect_base: 0,
        dispatch_indirect_base: 0, bases_unknown: 0, num_instances: 1, num_instances_set: true,
        predicated, instance_ids: None,
    };
    rig.unrun.cmd = AT.cmd();
    rig.unrun.run_all = true;
    rig.imgs.set_command(AT.cmd());
    let mut cx = Ctx::replay(
        Io { arena: &rig.arena, rec: &mut rig.rec, holes: &mut rig.holes },
        &mut rig.imgs, &rig.shaders, &mut rig.unrun,
    );
    let mut scope = Scope::seal_fixture();
    let verdict = rig.lane.draw_what_if(&AT, &command, &mut cx, &mut allwhy::Evidence::default(), &mut scope);
    (verdict, scope)
}

fn stages() -> Vec<rdna::seal::WitnessBatch> {
    let mut rig = NativeRig::new();
    let mut regs = native_regs(decompress_regs());
    let gs_rsrc = regs.sh[0x8a];
    let user_count = regs.sh[0x8b] | (4 << 1);
    assert!(regs.write_by_addr(0xb22c, user_count));
    for (i, word) in [0x10_0100, 4 << 16, 64, 3 << 28].into_iter().enumerate() {
        assert!(regs.write_by_addr(0xb230 + 4 * i as u32, word));
    }
    let mut batches = Vec::new();
    for (blocked, code) in [(false, POSITION), (true, POSITION), (true, STORE)] {
        assert!(regs.write_by_addr(0xb228, gs_rsrc | (u32::from(blocked) << 20)));
        rig.native_program(code);
        rig.unrun = Unrun::default();
        let (_, mut scope) = native_draw(&mut rig, &regs, AUTO, false);
        batches.push(scope.take_sealed());
    }
    for bounded in [true, false] {
        let mut input = native_regs(small_color(0));
        if !bounded { input.unprove_addr(targets::CB_COLOR_CONTROL); }
        rig.unrun = Unrun::default();
        rig.native_program(POSITION);
        let (verdict, mut scope) = native_draw(&mut rig, &input, AUTO, false);
        assert!(matches!(verdict, Verdict::Skip(_) | Verdict::SkipDetail(..)));
        assert_eq!(rig.unrun.unknown, u64::from(!bounded));
        let batch = scope.take_sealed();
        assert!(batch.events().any(|(event, _, input)| input.row == UNBOUNDED_DRAW_WRITER_ROW
            && event.outcome() == if bounded { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail }));
        batches.push(batch);
    }
    let mut draw_writes = native_regs(small_color(0));
    assert!(draw_writes.write_by_addr(0xb228, draw_writes.sh[0x8a] | (1 << 20)));
    rig.native_program(POSITION);
    let (_, mut scope) = native_draw(&mut rig, &draw_writes, AUTO, false);
    batches.push(scope.take_sealed());
    for (predicated, vertices, want) in [(false, 0, Verdict::Done), (true, 3, Verdict::Skip(refusal::DRAW_PREDICATED))] {
        let (verdict, mut scope) = native_draw(&mut rig, &draw_writes, &[vertices, 2], predicated);
        assert_eq!(verdict, want);
        batches.push(scope.take_sealed());
    }
    rig.finish();
    batches
}

fn resolve_fixture_bindings(rig: &mut NativeRig, regs: &Regs) -> Result<(color_pass::Read, Surface), &'static str> {
    let pair = targets::decode_resolve(regs)?;
    let area = (0, 0, pair.source.width, pair.source.height);
    rig.imgs.set_command(AT.cmd());
    let mut cx = rig.context();
    let source = bind_draw_color::<false>(&mut cx, regs, 0, Some((area, 1)), None);
    let destination = bind_resolve_destination::<false>(&mut cx, regs, None);
    let ((source, _), destination) = admit_resolve_views::<false>(source, destination, None)?;
    Ok((color_pass::Read {
        surface: source, level: pair.source.mip, layers: (pair.source.slices.0, 1), samples: pair.samples,
    }, destination))
}

fn resolve() -> Vec<rdna::seal::WitnessBatch> {
    let regs = resolve_regs();
    let pair = targets::decode_resolve(&regs).unwrap();
    let area = (0, 0, pair.source.width, pair.source.height);
    let mut rig = NativeRig::new();
    let (read, dst) = resolve_fixture_bindings(&mut rig, &regs).unwrap();
    let src = read.surface;
    rig.clear(src, area, pair.samples);
    let (verdict, mut scope) = native_draw(&mut rig, &regs, AUTO, false);
    assert_eq!(verdict, Verdict::Done);
    let resolved = scope.take_sealed();
    let identity: Vec<_> = resolved.events().filter(|(_, _, input)| input.row == RESOLVE_IDENTITY_ROW).collect();
    let [(event, _, input)] = identity.as_slice() else { panic!("one legal resolve identity result") };
    assert_eq!(input.occurrence.command, AT.cmd());
    assert_eq!(event.branch(), "draw.resolve.distinct_images.distinct");
    assert_eq!(event.outcome(), rdna::seal::Outcome::Pass);
    assert!(resolved.events().any(|(event, _, input)| input.row == RESOLVE_LOAD_ROW
        && input.provenance.kind() == rdna::seal::InputKind::Exact
        && event.branch() == "draw.resolve.source_load_plan.load"));
    let mut batches = vec![resolved];
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at: AT, scope: &mut scope };
    let source = distinct_resolve_source::<false>(read, dst, None).unwrap();
    let clear = [1, 2, 3, 4];
    let plan = resolve_source_load::<true>(&mut rig.context(), &mut BTreeSet::new(), source, Some(clear),
        area, Some(&mut allwhy::Evidence::default()), Some(&mut visit)).unwrap();
    assert_eq!(plan.colors[0].unwrap().1, ColorLoad::Clear(clear));
    let cleared = scope.take_sealed();
    assert!(cleared.events().any(|(event, _, input)| input.row == RESOLVE_LOAD_ROW
        && input.provenance.kind() == rdna::seal::InputKind::Exact
        && event.branch() == "draw.resolve.source_load_plan.game_clear"));
    batches.push(cleared);

    for slot in 0..2 {
        let mut no_backing = regs.clone();
        set(&mut no_backing, 0x28c60 + 0x3c * slot, 0);
        let (verdict, mut scope) = native_draw(&mut rig, &no_backing, AUTO, false);
        assert!(matches!(verdict, Verdict::Skip(_) | Verdict::SkipDetail(..)));
        let failed_bind = scope.take_sealed();
        assert!(failed_bind.events().all(|(_, _, input)| input.row != RESOLVE_IDENTITY_ROW
            && input.row != RESOLVE_LOAD_ROW));
        batches.push(failed_bind);
    }

    // A refused writer invalidates the previously cleared source. The
    // begin-pass consumer must refuse its LOAD before Vulkan records a pass.
    rig.imgs.refuse_color_area(src.base, 0, (0, 1), area);
    let loads = [Some(color_pass::Read { surface: src, level: 0, layers: (0, 1), samples: pair.samples })];
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at: AT, scope: &mut scope };
    assert!(matches!(begin_resolve_pass::<true>(&mut rig.imgs, &loads, area, &[],
        &mut |_| panic!("unproved LOAD reached Vulkan"), Some(&mut visit)), Err(refusal::COLOR_LOAD_UNPROVEN)));
    batches.push(scope.take_sealed());

    rig.unrun = Unrun::default();
    let (verdict, mut scope) = native_draw(&mut rig, &regs, AUTO, false);
    assert_eq!(verdict, Verdict::Done);
    let diagnostic = scope.take_sealed();
    assert!(diagnostic.events().any(|(event, _, input)| input.row == RESOLVE_LOAD_ROW
        && input.provenance.kind() == rdna::seal::InputKind::Premise
        && event.branch() == "draw.resolve.source_load_plan.diagnostic_clear"
        && event.outcome() == rdna::seal::Outcome::Fail));
    batches.push(diagnostic);

    rig.finish();
    batches
}

/// fixm3b2: one present resolve, then each refused resolve view through the
/// native draw. Each stop carries the missing-input obligation of the
/// image uses, command buffer and begin pass it leaves unrun.
pub(crate) fn absent_resolve_stops() -> (rdna::seal::WitnessBatch, Vec<rdna::seal::WitnessBatch>, rdna::seal::Input) {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().expect("native draw seal fixtures require Vulkan");
    crate::hle::kernel::time::init_fixture_once(1_000_000_000);
    let regs = resolve_regs();
    let pair = targets::decode_resolve(&regs).unwrap();
    let area = (0, 0, pair.source.width, pair.source.height);
    let mut rig = NativeRig::new();
    let (read, _) = resolve_fixture_bindings(&mut rig, &regs).unwrap();
    rig.clear(read.surface, area, pair.samples);
    let (verdict, mut scope) = native_draw(&mut rig, &regs, AUTO, false);
    assert_eq!(verdict, Verdict::Done);
    let present = scope.take_sealed();
    let mut stops = Vec::new();
    for slot in 0..2 {
        let mut no_backing = regs.clone();
        set(&mut no_backing, 0x28c60 + 0x3c * slot, 0);
        let (verdict, mut scope) = native_draw(&mut rig, &no_backing, AUTO, false);
        assert!(matches!(verdict, Verdict::Skip(_) | Verdict::SkipDetail(..)));
        stops.push(scope.take_sealed());
    }
    rig.finish();
    let expected = crate::gpu::native_frame::draw::RESOLVE_UNREACHED_AFTER_VIEWS
        .input(AT, rdna::seal::Run::Fixture, "fixed_color_resolve");
    (present, stops, expected)
}

pub(crate) const ABSENT_RESOLVE_AT: At = AT;

/// A registered vertex program and an unregistered pixel program at guest addresses the fixture arena does not hold
/// (it holds 0x10_0000..0x50_0000): their bytes exist nowhere for the command.
pub(crate) const MISSING_VERTEX: u64 = 0x80_0000;
pub(crate) const MISSING_VERTEX_SIZE: usize = 12;
pub(crate) const MISSING_PIXEL: u64 = 0x90_0000;

/// fixm3b2b: the native code-only route of a draw whose stages did not prepare (SPI_SHADER_PGM_RSRC1_GS.PRIV) and
/// whose registers write nothing. Present: the vertex program is read and stores nothing (the route's pass arm).
/// Absent: the vertex program is registered at an address the arena does not hold, then the vertex program is
/// read and the pixel program's address is unregistered and unheld. Each stop carries its program's range.
/// Returns the present batch, the two stop batches and the two inputs the stops must carry.
pub(crate) fn absent_program_stops() -> (rdna::seal::WitnessBatch, Vec<rdna::seal::WitnessBatch>, Vec<rdna::seal::Input>) {
    use crate::gpu::native_frame::draw::{MissingProgram, ProgramStage, missing_program_input};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().expect("native draw seal fixtures require Vulkan");
    crate::hle::kernel::time::init_fixture_once(1_000_000_000);
    let mut rig = NativeRig::new();
    let mut regs = native_regs(decompress_regs());
    assert!(regs.write_by_addr(0xb228, regs.sh[0x8a] | (1 << 20)));
    let held = rig.arena.base..rig.arena.base + rig.arena.bytes.len() as u64;
    assert!(!held.contains(&MISSING_VERTEX) && !held.contains(&MISSING_PIXEL));
    let refused = |verdict: Verdict| assert!(matches!(verdict, Verdict::Skip(_) | Verdict::SkipDetail(..)), "{verdict:?}");
    rig.native_program(POSITION);
    let (verdict, mut scope) = native_draw(&mut rig, &regs, AUTO, false);
    assert_eq!(verdict, Verdict::Done);
    let present = scope.take_sealed();
    let mut stops = Vec::new();
    // SPI_SHADER_PGM_LO_ES (0xb320) names the missing vertex program, registered with its size.
    let mut vertex = regs.clone();
    assert!(vertex.write_by_addr(0xb320, (MISSING_VERTEX >> 8) as u32));
    rig.lane.stages = Box::new(NativeStages::with_registry(false, DeviceFacts::default(),
        Arc::new(SavedProgram { address: MISSING_VERTEX, size: MISSING_VERTEX_SIZE })));
    rig.unrun = Unrun::default();
    let (verdict, mut scope) = native_draw(&mut rig, &vertex, AUTO, false);
    refused(verdict);
    stops.push(scope.take_sealed());
    // SPI_SHADER_PGM_LO_PS (0xb020) names an unregistered, unheld pixel program; the vertex program is present.
    let mut pixel = regs.clone();
    assert!(pixel.write_by_addr(0xb020, (MISSING_PIXEL >> 8) as u32));
    rig.native_program(POSITION);
    rig.unrun = Unrun::default();
    let (verdict, mut scope) = native_draw(&mut rig, &pixel, AUTO, false);
    refused(verdict);
    stops.push(scope.take_sealed());
    rig.finish();
    let expected = [
        MissingProgram { stage: ProgramStage::Vertex, base: MISSING_VERTEX, len: MISSING_VERTEX_SIZE as u64 },
        MissingProgram { stage: ProgramStage::Pixel, base: MISSING_PIXEL, len: 4 },
    ].map(|program| {
        let (class, provenance) = missing_program_input(program);
        rdna::seal::Input {
            row: crate::gpu::native_frame::draw::INERT_CODE_MISSING_PROGRAM_ROW,
            scenario: allwhy::what_if::wifdraw::AbsentOperand::SCENARIO, class,
            occurrence: rdna::seal::Occurrence { command: AT.cmd(), version: AT.seq, generation: 0 },
            run: rdna::seal::Run::Fixture, provenance, device_offer: 0, specialization: "inert_stage_code",
        }
    });
    (present, stops, expected.into())
}

#[test]
fn fixdrawsc5_resolve_fixture_requires_legal_binds() {
    // The process's one Vulkan device is made by the first test that calls `vk::init`: a plain device when that test did not ask for the
    // shader-object device first (`direct::device::enable_tool`), and `VkDraw::new` then refuses. A test that needs the shader-object
    // device runs in a child process of its own (`test_state::isolated`), where it asks first.
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::fixdrawsc5_resolve_fixture_requires_legal_binds")) {
        return;
    }
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().unwrap();
    crate::hle::kernel::time::init_fixture_once(1_000_000_000);

    let regs = resolve_regs();
    let mut same_samples = regs.clone();
    set(&mut same_samples, 0x28c74 + 0x3c, targets::ctx(&regs, 0x28c74));
    let mut same_base = regs.clone();
    set(&mut same_base, 0x28c60 + 0x3c, targets::ctx(&regs, 0x28c60));
    assert!(targets::decode_resolve(&same_base).is_ok());

    for (input, refusal) in [
        (&same_samples, crate::gpu::native_frame::msaa::refusal::TARGET_SAMPLES_DIFFER),
        (&same_base, crate::gpu::native_frame::images::name::SURFACE_ALIAS),
    ] {
        let mut rig = NativeRig::new();
        assert!(matches!(resolve_fixture_bindings(&mut rig, input), Err(why) if why == refusal));
        rig.finish();
        let mut strict_rig = NativeRig::new();
        let (strict, _) = strict_rig.draw_mode(input, AUTO, false, false, false);
        strict_rig.finish();
        let mut rig = NativeRig::new();
        let (diagnostic, mut scope) = native_draw(&mut rig, input, AUTO, false);
        assert!(matches!(diagnostic, Verdict::Skip(_) | Verdict::SkipDetail(..)));
        assert_eq!(diagnostic, strict);
        assert!(scope.take_sealed().events().all(|(_, _, input)| input.row != RESOLVE_IDENTITY_ROW));
        rig.finish();
    }

    let mut rig = NativeRig::new();
    let (source, destination) = resolve_fixture_bindings(&mut rig, &regs).unwrap();
    assert_ne!(source.surface.image, destination.image);
    rig.finish();
}

fn batch_recorder_results() -> Vec<rdna::seal::WitnessBatch> {
    use rdna::seal::{Outcome, Provenance};

    const END: &str = "vkEndCommandBuffer";
    const SUBMIT: &str = "vkQueueSubmit2";
    const COMMON_ERRORS: [(vk::Result, &str); 4] = [
        (vk::Result::ERROR_OUT_OF_HOST_MEMORY, "VK_ERROR_OUT_OF_HOST_MEMORY"),
        (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, "VK_ERROR_OUT_OF_DEVICE_MEMORY"),
        (vk::Result::ERROR_UNKNOWN, "VK_ERROR_UNKNOWN"),
        (vk::Result::ERROR_VALIDATION_FAILED_EXT, "VK_ERROR_VALIDATION_FAILED"),
    ];
    // vkEndCommandBuffer can report INVALID_VIDEO_STD_PARAMETERS_KHR after
    // video encoding. This graphics/compute recorder has no video commands.
    let failures = [END, SUBMIT].into_iter().flat_map(|api| {
        COMMON_ERRORS.into_iter().map(move |(error, class)| (api, error, class))
    }).chain([(SUBMIT, vk::Result::ERROR_DEVICE_LOST, "VK_ERROR_DEVICE_LOST")]);

    let mut batches = Vec::new();
    let mut scope = Scope::seal_fixture();
    let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    for epoch in 0..2 {
        assert_eq!(recorder.submit_wait_with_draw_seal::<allwhy::what_if::On>(Some(&mut scope)), Ok(()));
        assert_eq!(recorder.submits, epoch + 1);
        let batch = scope.take_sealed();
        let actual: Vec<_> = batch.events().map(|(event, _, input)| {
            assert_eq!(input.row, DRAW_RECORDING_BATCH_ROW);
            assert_eq!(input.occurrence.command, Unrun::NO_CMD);
            assert_eq!(input.occurrence.version, epoch);
            (input.scenario, input.class, event.branch(), event.outcome())
        }).collect();
        assert_eq!(actual, [
            (END, "VK_SUCCESS", "draw.recording.end.success", Outcome::Pass),
            (SUBMIT, "VK_SUCCESS", "draw.recording.submit.success", Outcome::Pass),
        ]);
        batches.push(batch);
    }
    assert_eq!(recorder.submit_wait_with_draw_seal::<allwhy::what_if::Off>(Some(&mut scope)), Ok(()));
    assert_eq!(recorder.submits, 3);
    assert_eq!(scope.take_sealed().events().count(), 0);

    for (api, error, class) in failures {
        let end_failed = api == END;
        let stop = match (end_failed, error) {
            (true, _) => "vk_end_failed",
            (false, vk::Result::ERROR_DEVICE_LOST) => crate::gpu::native_frame::submit::name::STOP_DEVICE_LOST,
            _ => "vk_submit_failed",
        };
        let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        recorder.fail_next_draw_recording(api, error);
        assert_eq!(recorder.submit_wait_with_draw_seal::<allwhy::what_if::On>(Some(&mut scope)), Err(stop));
        assert_eq!(recorder.submits, 0);
        let batch = scope.take_sealed();
        let mut events = batch.events();
        if !end_failed {
            let (event, _, input) = events.next().unwrap();
            assert_eq!((input.row, input.scenario, input.class), (DRAW_RECORDING_BATCH_ROW, END, "VK_SUCCESS"));
            assert_eq!(event.branch(), "draw.recording.end.success");
            assert_eq!(event.outcome(), Outcome::Pass);
        }
        let (event, _, input) = events.next().unwrap();
        assert_eq!((input.row, input.scenario, input.class), (DRAW_RECORDING_BATCH_ROW, api, class));
        assert_eq!(input.occurrence.command, Unrun::NO_CMD);
        assert_eq!(input.occurrence.version, 0);
        assert_eq!(input.provenance, Provenance::Device { offer: input.device_offer, observation: api });
        assert_eq!(event.branch(), if end_failed { "draw.recording.end.failed" } else { "draw.recording.submit.failed" });
        assert_eq!(event.outcome(), Outcome::Fail);
        assert_eq!(events.count(), 0);
        batches.push(batch);

        let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        recorder.fail_next_draw_recording(api, error);
        assert_eq!(recorder.submit_wait_with_draw_seal::<allwhy::what_if::Off>(Some(&mut scope)), Err(stop));
        assert_eq!(recorder.submits, 0);
        assert_eq!(scope.take_sealed().events().count(), 0);
    }
    batches
}

fn vulkan_recording_status_is_batch_scoped() -> bool {
    // Vulkan Fundamentals, Return Codes: for commands recording into command
    // buffers, "runtime errors are reported by vkEndCommandBuffer".
    // Check the ash API types against the two void commands and the batch
    // reporting points. None of the status APIs receives a command ordinal.
    let _: Option<unsafe extern "system" fn(vk::CommandBuffer, *const vk::RenderingInfo<'_>)> =
        None::<vk::PFN_vkCmdBeginRendering>;
    let _: Option<unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32, u32)> =
        None::<vk::PFN_vkCmdDraw>;
    let _: Option<unsafe extern "system" fn(vk::CommandBuffer) -> vk::Result> =
        None::<vk::PFN_vkEndCommandBuffer>;
    let _: Option<unsafe extern "system" fn(vk::Queue, u32, *const vk::SubmitInfo2<'_>, vk::Fence) -> vk::Result> =
        None::<vk::PFN_vkQueueSubmit2>;
    true
}

#[test]
fn fixdrawsc5_vulkan_recording_status_scope() {
    assert!(vulkan_recording_status_is_batch_scoped());
}

fn load_writer_plans() -> Vec<rdna::seal::WitnessBatch> {
    let regs = resolve_regs();
    let pair = targets::decode_resolve(&regs).unwrap();
    let area = (0, 0, pair.source.width, pair.source.height);
    let mut rig = NativeRig::new();
    let src = rig.bind_color(&regs, 0);
    rig.clear(src, area, pair.samples);
    let loads = [Some(color_pass::Read { surface: src, level: 0, layers: (0, 1), samples: pair.samples })];
    let at = At { seq: 3, ..AT };
    let mut batches = Vec::new();
    for writers in 0..=2 {
        rig.unrun = Unrun { run_all: true, ..Unrun::default() };
        for seq in 0..writers {
            rig.unrun.cmd = At { seq, ..AT }.cmd();
            rig.unrun.raise("register_unwritten:CB_COLOR_CONTROL");
        }
        rig.unrun.cmd = at.cmd();
        for clear in [None, Some([0; 4])] {
            let mut scope = Scope::seal_fixture();
            let mut visit = DrawVisit { at, scope: &mut scope };
            let plan = color_pass::Plan::open::<true>(&mut rig.context(), &mut BTreeSet::new(), &loads,
                &[clear], area, area, Some(&mut allwhy::Evidence::default()), Some(&mut visit)).unwrap();
            let want = clear.map(ColorLoad::Clear).unwrap_or(if writers == 0 { ColorLoad::Load } else { ColorLoad::Diagnostic });
            assert_eq!(plan.colors[0].unwrap().1, want);
            let batch = scope.take_sealed();
            let checks: Vec<_> = batch.events().filter(|(_, _, input)| input.row.check == "draw.color_pass.unknown_writer").collect();
            if clear.is_some() {
                assert!(checks.is_empty());
            } else {
                let [(event, _, input)] = checks.as_slice() else { panic!("expected a single adopted writer result") };
                assert_eq!(input.provenance.kind(), rdna::seal::InputKind::Exact);
                assert_eq!(input.occurrence.command, at.cmd());
                assert_eq!(event.outcome(), if writers == 0 { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail });
            }
            batches.push(batch);
        }
    }
    rig.unrun.run_all = false;
    let strict = color_pass::Plan::open::<false>(&mut rig.context(), &mut BTreeSet::new(), &loads,
        &[None], area, area, None, None);
    assert!(matches!(strict, Err(refusal::UNRUN_WRITER_READ)));
    let no_load = color_pass::Plan::open::<false>(&mut rig.context(), &mut BTreeSet::new(), &loads,
        &[Some([0; 4])], area, area, None, None).unwrap();
    assert_eq!(no_load.colors[0].unwrap().1, ColorLoad::Clear([0; 4]));
    rig.finish();
    batches
}

fn fixdrawsc3_resolve_source_domain() -> bool {
    // The sample proof covers every source/destination encoding. Once two
    // distinct views bind, a single source slot has exactly three load forms.
    if !resolve_bind_sample_domain() {
        return false;
    }
    let regs = resolve_regs();
    let pair = targets::decode_resolve(&regs).unwrap();
    let area = (0, 0, pair.source.width, pair.source.height);
    let mut rig = NativeRig::new();
    let src = rig.bind_color(&regs, 0);
    let dst = rig.bind_color(&regs, 1);
    rig.clear(src, area, pair.samples);
    let read = color_pass::Read { surface: src, level: 0, layers: (0, 1), samples: pair.samples };
    rig.unrun.run_all = true;
    let Some(source) = distinct_resolve_source::<false>(read, dst, None) else { return false };
    let mut proved = true;
    for (clear, want) in [(None, ColorLoad::Load), (Some([0; 4]), ColorLoad::Clear([0; 4])), (None, ColorLoad::Diagnostic)] {
        if want == ColorLoad::Diagnostic {
            rig.imgs.refuse_color_area(src.base, 0, (0, 1), area);
        }
        let plan = resolve_source_load::<false>(&mut rig.context(), &mut BTreeSet::new(), source, clear, area, None, None);
        proved &= plan.is_ok_and(|plan| plan.colors[0].unwrap().1 == want);
    }
    rig.clear(src, area, pair.samples);
    rig.unrun.cmd = AT.cmd();
    rig.unrun.raise("register_unwritten:CB_COLOR_CONTROL");
    rig.unrun.cmd = At { seq: AT.seq + 1, ..AT }.cmd();
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at: At { seq: AT.seq + 1, ..AT }, scope: &mut scope };
    let unbounded = resolve_source_load::<true>(&mut rig.context(), &mut BTreeSet::new(), source, None,
        area, Some(&mut allwhy::Evidence::default()), Some(&mut visit));
    proved &= unbounded.is_ok_and(|plan| plan.colors[0].unwrap().1 == ColorLoad::Diagnostic);
    let batch = scope.take_sealed();
    proved &= batch.events().any(|(event, _, input)| input.row == RESOLVE_LOAD_ROW
        && input.provenance.kind() == rdna::seal::InputKind::Premise
        && event.branch() == "draw.resolve.source_load_plan.diagnostic_clear");

    rig.unrun.run_all = false;
    let refused = resolve_source_load::<false>(&mut rig.context(), &mut BTreeSet::new(), source, None, area, None, None);
    proved &= matches!(refused, Err(refusal::UNRUN_WRITER_READ));
    let clear = Some([4, 3, 2, 1]);
    let cleared = resolve_source_load::<false>(&mut rig.context(), &mut BTreeSet::new(), source, clear, area, None, None);
    proved &= cleared.is_ok_and(|plan| plan.colors[0].unwrap().1 == ColorLoad::Clear(clear.unwrap()));
    rig.finish();
    proved
}

#[test]
fn fixdrawsc4_resolve_load_inputs() {
    // The process's one Vulkan device is made by the first test that calls `vk::init`: a plain device when that test did not ask for the
    // shader-object device first (`direct::device::enable_tool`), and `VkDraw::new` then refuses. A test that needs the shader-object
    // device runs in a child process of its own (`test_state::isolated`), where it asks first.
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::fixdrawsc4_resolve_load_inputs")) {
        return;
    }
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().expect("native draw seal fixtures require Vulkan");
    crate::hle::kernel::time::init_fixture_once(1_000_000_000);
    assert!(fixdrawsc3_resolve_source_domain());
}
