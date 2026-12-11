use super::*;
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::RowKey;

// The original fixture also checks report values, including decisions whose
// results an earlier refusal prevents the draw from adopting. Those values
// no longer mint evidence. The shared audit checks their sealed counterparts.
pub(super) fn legacy_draw_outcomes(scope: &Scope, at: At, id: &str) -> Vec<(u8, bool)> {
    match id {
        "draw.predication" | "draw.stage.prepared" | "draw.inert_registers" | "draw.inert_stage_code"
        | "draw.inert_depth_setup" | "draw.targets.decoded" | "draw.resolve.distinct_images"
        | "draw.color_pass.attachment_use" | "draw.color_pass.unknown_writer"
        | "draw.depth.overwrite_coverage" => {
            test_checks(scope, at, id).into_iter().filter_map(|(part, outcome, _)| {
                if id == "draw.inert_depth_setup" && part != 0 {
                    return None;
                }
                match outcome {
                    Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. } => Some((part, pass)),
                    _ => None,
                }
            }).collect()
        }
        _ => allwhy::what_if::wifdraw::test_native_outcomes(scope, at, id),
    }
}

pub(crate) fn domains() -> [DomainProof<'static>; 3] {
    const START_PREMISES: &str = "saved replay constructs VkDraw, which inherits DrawDevice::draw_start";
    const PREDICATE_PREMISES: &str = "identified draw has predication enabled and its GPU predicate is unresolved";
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
    ]
}
pub(crate) fn batches() -> Vec<rdna::seal::WitnessBatch> {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().expect("native draw seal fixtures require Vulkan");
    crate::hle::kernel::time::init_fixture_once(1_000_000_000);
    let mut batches = vec![vgt_census(), guards(), depth_coverage()];
    batches.extend(stages());
    batches.extend(resolve());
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

#[test]
fn indirect_gpu_writer_refusal_never_emits_a_witness() {
    let mut scope = Scope::seal_fixture();
    let at = At { seq: AT.seq + 1, ..AT };
    let range = GuestRange { base: crate::mem::GUEST_BASE, len: 20 };
    for (indexed, slotted) in [(false, false), (false, true), (true, false), (true, true)] {
        let at = At { seq: at.seq + u64::from(indexed) * 2 + u64::from(slotted), ..at };
        report_indirect_writer_gap(&mut DrawVisit { at, scope: &mut scope }, range, slotted, indexed);
        for (id, needed) in [
            ("draw.indirect.record_vertex_word", true),
            ("draw.indirect.record_instance_word", !slotted),
            ("draw.indirect.record_index_end", indexed),
        ] {
            let reported = test_checks(&scope, at, id);
            if needed {
                assert_eq!(reported, [(0, Outcome::Unresolved("indirect_argument_gpu_writer_unrecorded"), Some(range.base))]);
            } else {
                assert!(reported.is_empty());
            }
        }
    }
    assert_eq!(scope.take_sealed().events().count(), 0);
}

fn vgt_census() -> rdna::seal::WitnessBatch {
    let mut scope = Scope::seal_fixture();
    for &(addr, mask, name) in vgt::ANY_COUNTED {
        let mut regs = Regs::default();
        for &(field, _, _) in vgt::ANY_COUNTED {
            regs.unprove_addr(field);
        }
        let mut visit = DrawVisit { at: AT, scope: &mut scope };
        vgt::replay_census(&regs, &mut visit);
        for word in std::iter::once(0).chain((0..32).map(|bit| 1_u32 << bit)).chain([u32::MAX]) {
            set(&mut regs, addr, word);
            vgt::replay_census(&regs, &mut visit);
            assert_eq!(vgt::no_effect_nonzero(&regs).contains(&name), word & mask != 0);
        }
    }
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

fn resolve() -> Vec<rdna::seal::WitnessBatch> {
    let regs = resolve_regs();
    let pair = targets::decode_resolve(&regs).unwrap();
    let area = (0, 0, pair.source.width, pair.source.height);
    let mut rig = NativeRig::new();
    let src = rig.bind_color(&regs, 0);
    rig.clear(src, area, pair.samples);
    let (verdict, mut scope) = native_draw(&mut rig, &regs, AUTO, false);
    assert_eq!(verdict, Verdict::Done);
    let mut batches = vec![scope.take_sealed()];

    for slot in 0..2 {
        let mut no_backing = regs.clone();
        set(&mut no_backing, 0x28c60 + 0x3c * slot, 0);
        let (_, mut scope) = native_draw(&mut rig, &no_backing, AUTO, false);
        batches.push(scope.take_sealed());
    }

    // A refused writer invalidates the previously cleared source. The
    // begin-pass consumer must refuse its LOAD before Vulkan records a pass.
    rig.imgs.refuse_color_area(src.base, (0, 1), area);
    let loads = [Some(color_pass::Read { surface: src, layers: (0, 1), samples: pair.samples })];
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at: AT, scope: &mut scope };
    assert!(matches!(begin_resolve_pass::<true>(&mut rig.imgs, &loads, area, &[],
        &mut |_| panic!("unproved LOAD reached Vulkan"), Some(&mut visit)), Err(refusal::COLOR_LOAD_UNPROVEN)));
    batches.push(scope.take_sealed());

    rig.unrun = Unrun::default();
    rig.unrun.run_all = true;
    rig.unrun.raise("register_unwritten:CB_COLOR_CONTROL");
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at: AT, scope: &mut scope };
    let mut named = BTreeSet::new();
    let mut evidence = allwhy::Evidence::default();
    assert!(color_pass::Plan::open::<true>(&mut rig.context(), &mut named, &loads,
        &[None], area, area, Some(&mut evidence), Some(&mut visit)).is_ok());
    batches.push(scope.take_sealed());
    rig.finish();
    batches
}
