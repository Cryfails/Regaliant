//! Native state behind the replay catalogue. Only the inputs vary between the
//! two sides: register words, saved shader bytes, offered capabilities, actual
//! image allocations, and the ordered writer and recorder books.

use super::*;

#[path = "fixdrawsc.rs"]
pub(crate) mod fixdrawsc;
#[path = "fixm3b1b.rs"]
pub(crate) mod fixm3b1b;
use crate::gpu::native_frame::{
    compute::{Lookup, ProgramRegistry},
    images::{CoverRect, Must, NativeImages},
    issue::{arena::Written, barrier::VkRecorder, seam::Arena},
    live::DepthTestLive,
    savedstore::SavedStore,
    stagedecode::{DeviceFacts, NativeStages, iface_baseline},
};
use allwhy::what_if::{
    Outcome, Scope,
    wifdraw::test_checks,
};
use fixdrawsc::legacy_draw_outcomes as test_native_outcomes;

const AT: At = At { queue: 0, submit: 1, seq: 1, packet: 0x2000 };
const COLOR_BASE: u64 = 0x30_0000;
const SMALL_DEPTH: u64 = 0x40_0000;
const AUTO: &[u32] = &[3, 2];
const AREA: CoverRect = (0, 0, 32, 32);

pub(in crate::gpu::native_frame) fn collect(record: &mut dyn FnMut(&Scope)) -> Vec<&'static str> {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    crate::gpu::native_pass::direct::device::enable_tool();
    crate::gpu::vk::init().expect("Vulkan is required by the draw catalogue");
    crate::hle::kernel::time::init_fixture_once(1_000_000_000);

    type Fixture = fn(&mut dyn FnMut(&Scope));
    let fixtures: [(&str, Fixture); 9] = [
        ("packet and draw", packet_and_draw),
        ("native stages and writers", native_stages_and_writers),
        ("ordered writer reads", writer_reads),
        ("targets and device offer", targets_and_device_offer),
        ("reserved registers", reserved_registers),
        ("resolve forms", resolve_forms),
        ("resolve recording", resolve_recording),
        ("colour pass and target binding", colour_pass_and_bindings),
        ("depth overwrite", depth_overwrite),
    ];
    // The audit still prints every share when an independent fixture fails.
    let mut failed = Vec::new();
    for (name, evaluate) in fixtures {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| evaluate(record))).is_err() {
            failed.push(name);
            eprintln!("draw witness fixture failed: {name}");
        }
    }
    failed
}

fn expect(scope: &Scope, at: At, id: &str, part: u8, pass: bool) {
    let checks = test_native_outcomes(scope, at, id);
    assert!(
        checks.contains(&(part, pass)),
        "{id} part {part} expected native {pass}, got {checks:?}. Report: {:?}",
        test_checks(scope, at, id)
    );
}

fn expect_report(scope: &Scope, at: At, id: &str, part: u8, pass: bool) {
    assert!(test_checks(scope, at, id).iter().any(|(slot, outcome, _)| *slot == part && matches!(
        outcome, Outcome::Exact(actual) | Outcome::DrawTainted { pass: actual, .. } | Outcome::Selector { taken: actual, .. } if *actual == pass
    )), "{id} part {part} expected outcome {pass}: {:?}", test_checks(scope, at, id));
    assert!(!test_native_outcomes(scope, at, id).iter().any(|(slot, _)| *slot == part), "{id} credited a report");
}

fn target_scope(run: impl FnOnce(&mut DrawVisit<'_>)) -> Scope {
    let mut scope = Scope::default();
    run(&mut DrawVisit { at: AT, scope: &mut scope });
    scope
}

struct NativeRig {
    lane: DrawLane,
    rec: VkRecorder,
    imgs: NativeImages,
    arena: OneRun,
    holes: HoleList,
    shaders: SavedStore,
    unrun: Unrun,
}

impl NativeRig {
    fn new() -> Self {
        Self {
            lane: DrawLane::new(Box::new(VkDraw::new().unwrap()), Box::new(NativeStages::with_device(false, DeviceFacts::default()))),
            rec: VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap(),
            imgs: NativeImages::new(),
            arena: OneRun { base: 0x10_0000, bytes: vec![0; 0x40_0000], save_holes: Vec::new() },
            holes: HoleList::default(),
            shaders: SavedStore::empty_draw_fixture(),
            unrun: Unrun::default(),
        }
    }

    fn context(&mut self) -> Ctx<'_> {
        Ctx::replay(
            Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes },
            &mut self.imgs, &self.shaders, &mut self.unrun,
        )
    }

    fn native_program(&mut self, words: &[u32]) {
        let start = (ARGS_AT - self.arena.base) as usize;
        for (i, word) in words.iter().enumerate() {
            self.arena.bytes[start + i * 4..start + i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        self.lane.stages = Box::new(NativeStages::with_registry(
            false, DeviceFacts::default(),
            Arc::new(SavedProgram { address: ARGS_AT, size: std::mem::size_of_val(words) }),
        ));
    }

    fn draw(&mut self, regs: &Regs, args: &[u32], predicated: bool, run_all: bool) -> (Verdict, Scope) {
        self.draw_mode(regs, args, predicated, run_all, true)
    }

    fn draw_mode(&mut self, regs: &Regs, args: &[u32], predicated: bool, run_all: bool, observe: bool) -> (Verdict, Scope) {
        let c = CommandCtx {
            queue: AT.queue, submit: AT.submit, seq: AT.seq, at: AT.packet, opcode: op::DRAW_INDEX_AUTO,
            payload: args, regs, index_base: 0, index_count: 0, draw_indirect_base: 0,
            dispatch_indirect_base: 0, bases_unknown: 0, num_instances: 1, num_instances_set: true,
            predicated, instance_ids: None,
        };
        self.unrun.cmd = AT.cmd();
        self.unrun.run_all = run_all;
        self.imgs.set_command(AT.cmd());
        let mut cx = Ctx::replay(
            Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes },
            &mut self.imgs, &self.shaders, &mut self.unrun,
        );
        let mut scope = Scope::default();
        let verdict = if observe {
            self.lane.draw_what_if(&AT, &c, &mut cx, &mut allwhy::Evidence::default(), &mut scope)
        } else {
            self.lane.draw(&AT, &c, &mut cx)
        };
        (verdict, scope)
    }

    fn clear(&mut self, surface: Surface, rect: CoverRect, samples: u32) {
        self.rec.image_uses(&[ImageUse::color(surface.image, (0, 1))]);
        let cb = self.rec.cmd();
        let view = PassViews {
            area: rect, layers: 1, colors: vec![Some((surface.view, ColorLoad::Clear([0; 4])))], general: [false; 8],
            resolves: Vec::new(), depth: None, depth_load: DepthLoad::default(), depth_form: DepthForm::Attachment,
        };
        self.lane.dev.begin_rendering(cb, &view);
        self.lane.dev.end_rendering(cb);
        let size = (surface.extent.width, surface.extent.height);
        let must = if rect == (0, 0, size.0, size.1) { Must::Whole } else { Must::Rect { rect, extent: size } };
        self.imgs.mark_written_cover(surface.base, 0, 0, (0, 1), must);
        assert!(self.imgs.color_pass_holes(&[Some(color_pass::Read { surface, level: 0, layers: (0, 1), samples })], rect)[0].is_empty());
    }

    fn bind_color(&mut self, regs: &Regs, slot: u32) -> Surface {
        self.imgs.color_target(&mut Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, regs, slot).unwrap()
    }

    fn finish(&mut self) {
        self.lane.end_group();
        self.rec.submit_wait().unwrap();
    }
}

fn native_regs(mut regs: Regs) -> Regs {
    let interface = iface_baseline();
    for addr in [0x286c4, 0x28708, 0x2870c, 0x28b54] {
        set(&mut regs, addr, targets::ctx(&interface, addr));
    }
    regs.sh = interface.sh;
    assert!(regs.write_by_addr(0xb320, (ARGS_AT >> 8) as u32));
    regs
}

fn small_color(slot: u32) -> Regs {
    let mut regs = regs_with(COLOR_BASE);
    set(&mut regs, 0x28c70, 0);
    let stride = 0x3c * slot;
    set(&mut regs, 0x28c60 + stride, (COLOR_BASE >> 8) as u32);
    set(&mut regs, 0x28c70 + stride, 10 << 2);
    set(&mut regs, 0x28ec0 + 4 * slot, (31 << 14) | 31);
    set(&mut regs, 0x28ee0 + 4 * slot, 27 << 14);
    set(&mut regs, 0x28238, 0xf << (slot * 4));
    set(&mut regs, 0x2823c, 0xf << (slot * 4));
    set(&mut regs, 0x28714, 4 << (slot * 4));
    regs
}

fn small_depth() -> Regs {
    let mut regs = regs_with_depth(COLOR_BASE, zctl(7), false);
    set(&mut regs, 0x2801c, (31 << 16) | 31);
    set(&mut regs, 0x28040, 3 | (24 << 4));
    for (lo, hi) in [(0x28048, 0x28068), (0x28050, 0x28070)] {
        set(&mut regs, lo, (SMALL_DEPTH >> 8) as u32);
        set(&mut regs, hi, 0);
    }
    regs
}

fn packet_and_draw(record: &mut dyn FnMut(&Scope)) {
    let mut rig = NativeRig::new();
    let regs = small_color(0);
    for (predicated, vertices, want) in [(false, 0, Verdict::Done), (true, 3, Verdict::Skip(refusal::DRAW_PREDICATED))] {
        let (verdict, scope) = rig.draw(&regs, &[vertices, 2], predicated, true);
        assert_eq!(verdict, want);
        expect(&scope, AT, "draw.predication", 0, !predicated);
        expect_report(&scope, AT, "draw.native.result", 0, !predicated);
        expect_report(&scope, AT, "draw.recorder.start", 0, true);
        record(&scope);
    }
    for mode in 0..8 {
        let scope = target_scope(|visit| {
            assert_eq!(resolve_route::<true>(mode, Some(visit)), mode == 3);
        });
        expect_report(&scope, AT, "draw.color_route", 0, mode == 3);
        record(&scope);
    }
    // VGT_INDEX_TYPE is a two-bit field. Vulkan Primitive Restart requires
    // the one all-ones word at each accepted width. Flip every possible
    // differing bit as well as testing the zero and interior words.
    for encoding in 0..4 {
        let scope = target_scope(|visit| {
            assert_eq!(index_type_predicate::<true>(encoding, Some(visit)).is_ok(), encoding < 2);
        });
        expect_report(&scope, AT, "draw.index.type", 0, encoding < 2);
        record(&scope);
    }
    for width in [2, 4] {
        let sentinel = restart_value(width);
        // MATCH_ALL_BITS clear: the low `width` bytes of the word are the compare value, so the bytes above are free.
        for word in [sentinel, 0, 0x7ad4_e649].into_iter().chain((0..32).map(|bit| sentinel ^ (1 << bit))) {
            let passes = word & sentinel == sentinel;
            let scope = target_scope(|visit| {
                assert_eq!(restart_index_predicate::<true>(word, false, width, Some(visit)), passes);
            });
            expect_report(&scope, AT, "draw.index.restart", width as u8, passes);
            record(&scope);
        }
        // MATCH_ALL_BITS set: the whole word is, so only the sentinel restarts and a word above it matches no index (restart off).
        for word in [sentinel, 0, 0x7ad4_e649, u32::MAX].into_iter().chain((0..32).map(|bit| sentinel ^ (1 << bit))) {
            let passes = word >= sentinel;
            let scope = target_scope(|visit| {
                assert_eq!(restart_index_predicate::<true>(word, true, width, Some(visit)), passes);
            });
            expect_report(&scope, AT, "draw.index.restart", width as u8, passes);
            record(&scope);
        }
        let mut regs = index_regs(u32::from(width == 4));
        set(&mut regs, 0x28a94, 0);
        set(&mut regs, 0x2840c, 1);
        assert_eq!(restart_index_ok(&regs, width), Ok(()));
        let mut scope = Scope::default();
        let packet = [64, 0, 6, 0];
        let c = CommandCtx { queue: 0, submit: 1, seq: 1, at: 0x2000, opcode: op::DRAW_INDEX_OFFSET_2,
            payload: &packet, regs: &regs, index_base: 0, index_count: 0, draw_indirect_base: 0,
            dispatch_indirect_base: 0, bases_unknown: 0, num_instances: 1, num_instances_set: true,
            predicated: false, instance_ids: None };
        what_if_packet(AT, &c, &mut scope);
        assert_eq!(test_checks(&scope, AT, "draw.index.restart"), [(0, Outcome::NotApplicable("restart_inactive"), None)]);
    }

    let (populated, key) = SavedStore::draw_lookup_fixture(&coverproof::tests::big_triangle_program());
    rig.shaders = populated;
    for (checked, pass) in [(key, true), (GraphicsKey { vertex: key.vertex ^ 1, ..key }, false)] {
        let scope = target_scope(|visit| {
            assert_eq!(lookup_draw_program::<true>(&rig.context(), &checked, Some(visit)).is_ok(), pass);
        });
        expect_report(&scope, AT, "draw.program.store", 0, pass);
        record(&scope);
    }
}

struct SavedProgram {
    address: u64,
    size: usize,
}

impl ProgramRegistry for SavedProgram {
    fn epoch(&self) -> u64 { 0 }
    fn lookup(&self, address: u64) -> Lookup {
        if address == self.address {
            Lookup::Registered { number: 1, size: self.size }
        } else { Lookup::Absent }
    }
}

// RDNA2 ISA EXP POS0, SOPP S_ENDPGM and MUBUF BUFFER_STORE_DWORD.
// The store uses s[8:11], delivered from SPI_SHADER_USER_DATA_GS_0.
const END: u32 = 0xbf81_0000;
const POSITION: &[u32] = &[0xf800_08cf, 0x0302_0100, END];
const STORE: &[u32] = &[0xe070_000c, 0x8002_0100, END];

fn native_stages_and_writers(record: &mut dyn FnMut(&Scope)) {
    let mut rig = NativeRig::new();
    let mut regs = native_regs(decompress_regs());
    let gs_rsrc = regs.sh[0x8a];
    let user_count = regs.sh[0x8b] | (4 << 1);
    assert!(regs.write_by_addr(0xb22c, user_count));
    for (i, word) in [0x10_0100, 4 << 16, 64, 3 << 28].into_iter().enumerate() {
        assert!(regs.write_by_addr(0xb230 + 4 * i as u32, word));
    }
    for (blocked, code, writes, bound, missing_backing) in [
        (false, POSITION, false, false, false),
        (true, POSITION, false, false, false),
        (true, STORE, true, false, false),
        (true, POSITION, false, true, false),
        (true, POSITION, false, true, true),
    ] {
        let mut input = regs.clone();
        if bound {
            let depth = small_depth();
            for addr in [0x28040, 0x28048, 0x28068, 0x28050, 0x28070, 0x2801c] {
                set(&mut input, addr, targets::ctx(&depth, addr));
            }
            if missing_backing {
                set(&mut input, 0x28048, 0);
                set(&mut input, 0x28050, 0);
            }
        }
        // Mesa gfx103 SPI_SHADER_PGM_RSRC1_GS.PRIV blocks stage preparation
        // while the actual saved code remains readable for the inert scan.
        assert!(input.write_by_addr(0xb228, gs_rsrc | (u32::from(blocked) << 20)));
        rig.native_program(code);
        rig.unrun = Unrun::default();
        let (verdict, scope) = rig.draw(&input, AUTO, false, true);
        if !writes { assert_eq!(verdict, Verdict::Done); }
        expect(&scope, AT, "draw.packet.geometry_planned", 0, true);
        expect(&scope, AT, "draw.stage.prepared", 0, !blocked);
        if blocked {
            expect(&scope, AT, "draw.inert_registers", 0, true);
            expect(&scope, AT, "draw.inert_stage_code", 0, !writes);
        }
        if !writes {
            expect(&scope, AT, "draw.inert_depth_setup", 0, bound);
            if bound {
                expect_report(&scope, AT, "draw.inert_depth_setup", 1, !missing_backing);
            } else {
                assert_eq!(test_native_outcomes(&scope, AT, "draw.inert_depth_setup"), [(0, false)]);
            }

            let mut strict = NativeRig::new();
            strict.native_program(code);
            assert!(!strict.imgs.depth_planned(&input));
            let (strict_verdict, strict_scope) = strict.draw_mode(&input, AUTO, false, false, false);
            assert_eq!(strict_verdict, verdict);
            assert!(test_checks(&strict_scope, AT, "draw.inert_depth_setup").is_empty());
            assert_eq!(strict.imgs.depth_planned(&input), bound && !missing_backing);
            assert_eq!(strict.imgs.depth_planned(&input), rig.imgs.depth_planned(&input));
            strict.finish();
            if bound && !missing_backing {
                let (repeat, scope) = rig.draw(&input, AUTO, false, true);
                assert_eq!(repeat, Verdict::Done);
                assert_eq!(test_native_outcomes(&scope, AT, "draw.inert_depth_setup"), [(0, false)]);
                assert!(rig.imgs.depth_planned(&input));
                record(&scope);
            }
        }
        record(&scope);
    }
    let (verdict, scope) = rig.draw(&regs, &[0, 2], false, true);
    assert_eq!(verdict, Verdict::Done);
    expect(&scope, AT, "draw.packet.geometry_planned", 0, false);
    record(&scope);

    let regs = native_regs(small_color(0));
    for (bounded, mode) in [(true, 1), (true, 2), (false, 1)] {
        let mut input = regs.clone();
        set(&mut input, 0x28808, 0x00cc0000 | (mode << 4));
        if !bounded { input.unprove_addr(targets::CB_COLOR_CONTROL); }
        rig.unrun = Unrun::default();
        rig.native_program(POSITION);
        let (verdict, scope) = rig.draw(&input, AUTO, false, true);
        if bounded && mode == 2 {
            // CB_ELIMINATE_FAST_CLEAR is an inert metadata pass since covcb (`inert_regs`): nothing to run, the draw is done.
            assert_eq!(verdict, Verdict::Done);
        } else if bounded {
            assert_eq!(verdict, Verdict::Skip(hole::STORE_MISS));
            expect(&scope, AT, "draw.targets.decoded", 0, mode == 1);
        }
        if mode == 1 {
            expect(&scope, AT, "draw.refused_writer_set", 0, bounded);
            expect(&scope, AT, "draw.refused_writer_unbounded_destination", 0, bounded);
            assert_eq!(rig.unrun.unknown != 0, !bounded);
        }
        record(&scope);
    }
    rig.native_program(POSITION);
    let mut refused = regs;
    assert!(refused.write_by_addr(0xb228, refused.sh[0x8a] | (1 << 20)));
    let (_, scope) = rig.draw(&refused, AUTO, false, true);
    expect(&scope, AT, "draw.inert_registers", 0, false);
    record(&scope);
    rig.finish();
}

/// Exercise the real ordered books through the direct, indirect and image
/// read routines, with bounded buffer/image writers and an unknown writer.
fn writer_reads(record: &mut dyn FnMut(&Scope)) {
    use crate::gpu::native_frame::issue::seam::LevelReach;
    let mut rig = NativeRig::new();
    rig.arena.base = crate::mem::GUEST_BASE;
    let mut regs = small_color(0);
    let color_base = rig.arena.base + COLOR_BASE;
    set(&mut regs, 0x28c60, (color_base >> 8) as u32);
    let surface = rig.bind_color(&regs, 0);
    let raw = good_t(surface.base);
    let footprint = crate::gpu::native_frame::images::texture_bytes(&raw).unwrap();
    let args_base = rig.arena.base + ARGS_AT;
    let range = |i: usize| GuestRange { base: args_base + 32 * i as u64, len: [16, 4, 20, 16, 4, 4, 16][i] };
    let place = |i| {
        let range = range(i);
        Place { range, buf: rig.arena.locate(range).unwrap() }
    };
    let direct = Issue::Indexed { ty: vk::IndexType::UINT16, index: place(0), count: 8, ids: Some(place(1)), rewrite: None };
    let indirect = Issue::Indirect {
        indexed: true, args: place(2), count: 1, stride: 20, index: Some((vk::IndexType::UINT16, place(3))),
        start_loc: 0, count_word: Some(place(4)), rewrite: None,
    };
    let mut vertex = io(0, Vec::new(), vec![vsharp(range(6).base, 16), Resolved::Image(Tsharp::decode(&raw))]);
    vertex.reads.push((range(5).base, range(5).len));
    let mut pixel = io(0, Vec::new(), vec![Resolved::Image(Tsharp::decode(&raw))]);
    pixel.written[0] = true;
    let pair = StagePair {
        vertex, pixel: Some(pixel), instance: Instance::NoSlot, header: None, slot_check: None, key: None, key_indirect: None,
        deferred: None, key_rt: None, key_rt_indirect: None, presence: u32::MAX, pixel_off: None,
    };
    let vertex_items = [Item::Address { res: 0 }, Item::Image { binding: 1, res: 1 }];
    let pixel_items = [Item::StorageImage { binding: 0, res: 0 }];
    let items = [&vertex_items[..], &pixel_items[..]];
    let reads = GuestRange { base: args_base, len: 7 * 32 };

    for (image, memory, missing) in [(false, false, false), (true, false, false), (false, true, false), (false, false, true)] {
        rig.unrun = Unrun { run_all: true, cmd: 7, ..Unrun::default() };
        rig.clear(surface, AREA, 1);
        if image {
            rig.unrun.note_image(reads);
            rig.unrun.note_image(footprint);
            rig.imgs.refused_write_levels(surface.base, 0, 0, (0, 1));
            rig.unrun.taint.image_note(surface.base, taint::ALL, 7);
        }
        if memory {
            rig.unrun.note(reads);
            rig.unrun.note(footprint);
        }
        if missing {
            rig.unrun.raise("fixture_writer_destination_absent");
        }
        let NativeRig { lane, rec, imgs, arena, holes, shaders, unrun } = &mut rig;
        let mut cx = Ctx::replay(Io { arena, rec, holes }, imgs, shaders, unrun);
        let scope = target_scope(|visit| {
            let (findings, err) = unrun_findings::<true>(&cx, &pair, items, &direct, None, true, Some(visit));
            assert_eq!(err, None);
            assert_eq!(findings.iter().any(|f| f.kind == refusal::UNRUN_WRITER_READ), image || memory || missing);
            assert_eq!(findings.iter().any(|f| f.kind == hole::READ_BEFORE_WRITE), image || memory || missing);
            assert!(lane.check_indirect::<true>(&mut cx, &pair, &indirect, Some(visit)).is_ok());
            let writer = std::cell::RefCell::new(&mut *visit);
            let skipped = |range| writer_range::<true, false>(&cx.unrun, WriterRead::DepthOverwriteFetch, range, Some(&mut **writer.borrow_mut()));
            let save = coverproof::SaveBytes { arena: cx.io.arena, unrun: &skipped, image_newer: &|_| false };
            let mut bytes = [0; 4];
            assert_eq!(coverproof::FetchMem::read(&save, range(6).base, &mut bytes).is_err(), image || memory || missing);
            let refused = table_entry_unproven_with::<true>(&cx.unrun, cx.images, &raw, LevelReach::WHOLE, Some(visit));
            assert_eq!(refused, if image || memory || missing { Some(hole::READ_BEFORE_WRITE) } else { None });
        });
        for part in 0..=7 {
            expect_report(&scope, AT, "draw.writer.buffer_read", part, !(image || memory || missing));
        }
        expect_report(&scope, AT, "draw.writer.unknown_read", 0, !missing);
        for part in 0..=1 {
            expect_report(&scope, AT, "draw.writer.texture_memory", part, !(memory || missing));
            expect_report(&scope, AT, "draw.writer.texture_view", part, !image);
            expect_report(&scope, AT, "draw.writer.texture_taint", part, !image);
        }
        if memory || missing {
            assert!(!test_native_outcomes(&scope, AT, "draw.writer.texture_view").iter().any(|(part, _)| *part == 2));
            let continuations = test_checks(&scope, AT, "draw.writer.texture_view").into_iter().filter(|(part, ..)| *part == 2);
            assert_eq!(continuations.count(), if missing { 3 } else { 0 });
        } else {
            expect_report(&scope, AT, "draw.writer.texture_view", 2, !image);
        }
        record(&scope);
    }
    rig.finish();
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
            expect_report(&scope, AT, "draw.color.slot_selected", slot as u8, mrt != 0);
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
                expect_report(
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
        let mut scope = Scope::seal_fixture();
        targets::what_if_targets(&regs, op::DRAW_INDEX_AUTO, Some(select), &modes,
            &mut DrawVisit { at: AT, scope: &mut scope });
        let selected = format != 0 || stencil;
        expect_report(&scope, AT, "draw.depth.attachment_selected", 8, selected);
        if selected {
            // The incoming target seal replaced the legacy native stamp.
            let expected = if format == 2 { rdna::seal::Outcome::Fail } else { rdna::seal::Outcome::Pass };
            assert!(scope.image_witness_batches().flat_map(rdna::seal::WitnessBatch::events)
                .any(|(event, _, input)| input.row == targets::DEPTH_FORM_ROW && input.occurrence.command == AT.cmd()
                    && event.predicate() == "draw.depth.form" && event.outcome() == expected));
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
            let scope = target_scope(|visit| targets::what_if_pops(&regs, Some(1), || offered, visit));
            let at = AT;
            expect_report(&scope, at, "draw.pops.overlap_samples", 0, true);
            expect_report(
                &scope,
                at,
                "draw.pops.exec_if_overlapped",
                0,
                true,
            );
            expect_report(&scope, at, "draw.pops.interlock_offer", 0, offered);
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
            set(&mut regs, 0x28c70 + 0x3c * slot, (1 << 28) | (10 << 2));
            for word in std::iter::once(valid).chain((0..32).map(|bit| valid | (1 << bit))) {
                set(&mut regs, addr + stride * slot, word);
                let scope = target_scope(|visit| {
                    targets::what_if_reserved_target(&regs, Some((slot, true)), visit)
                });
                expect_report(&scope, AT, id, slot as u8, word == valid);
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
            expect_report(&scope, AT, id, 0, word == valid);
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


fn resolve_forms(record: &mut dyn FnMut(&Scope)) {
    let regs = resolve_regs();
    let modes = crate::gpu::offer_modes::current();
    let targets = |regs: &Regs| {
        target_scope(|visit| {
            targets::what_if_targets(regs, op::DRAW_INDEX_AUTO, None, &modes, visit)
        })
    };
    for samples in 0..8 {
        for fragments in 0..4 {
            let mut input = regs.clone();
            set(&mut input, 0x28c74, (samples << 12) | (fragments << 15));
            let scope = targets(&input);
            expect_report(&scope, AT, "draw.resolve.source_samples", 0, fragments != 0);
            expect_report(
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
    // GFX10.3 DB_Z_INFO.FORMAT, DB_STENCIL_INFO.FORMAT,
    // CB_TARGET_MASK.TARGET1_ENABLE, CB_BLEND1_CONTROL.ENABLE and
    // CB_COLOR_CONTROL.ROP3. The engine consumes exactly these fields.
    for (part, addr, shift, width, accepted) in [
        (0, 0x28040, 0, 2, 0),
        (1, 0x28044, 0, 1, 0),
        (2, 0x28238, 4, 4, 15),
        (3, 0x28784, 30, 1, 0),
        (4, 0x28808, 16, 8, 0xcc),
    ] {
        let count = 1 << width;
        let unchanged = targets::ctx(&regs, addr) & !((count - 1) << shift);
        for value in 0..count {
            let mut input = regs.clone();
            set(&mut input, addr, unchanged | (value << shift));
            let scope = targets(&input);
            expect_report(&scope, AT, "draw.resolve.pair_form", part, value == accepted);
            assert_eq!(targets::decode_resolve(&input).is_ok(), value == accepted);
            record(&scope);
        }
    }

    // A resolve view spans one layer if its two 13-bit endpoints are equal.
    // The equality partition includes increasing and decreasing endpoints.
    // CB_COLORn_VIEW.SLICE_MAX above 2047 is a slice of the view like any other
    // (the device's layer limit is the image's, `image_over_limit`).
    for slot in [0, 1] {
        for (first, last) in [(0, 0), (97, 97), (0x7ff, 0x7ff), (0x1fff, 0x1fff), (96, 97), (97, 96)] {
            let mut input = regs.clone();
            set(&mut input, 0x28c6c + 0x3c * slot, (last << 13) | first);
            let scope = targets(&input);
            expect_report(&scope, AT, "draw.resolve.pair_form", 5 + slot as u8, first == last);
            assert_eq!(targets::decode_resolve(&input).is_ok(), first == last);
            record(&scope);
        }
    }

    // The equality of two extents is the conjunction of equality in the two
    // 14-bit dimensions. Cover all four truth combinations and both bounds.
    for (source, dest) in [
        ((255, 127), (255, 127)), ((255, 127), (153, 127)),
        ((255, 127), (255, 63)), ((255, 127), (153, 63)),
        ((0, 0), (0, 0)), ((0x3fff, 0x3fff), (0x3fff, 0x3fff)),
    ] {
        let mut input = regs.clone();
        set(&mut input, 0x28ec0, (source.0 << 14) | source.1);
        set(&mut input, 0x28ec4, (dest.0 << 14) | dest.1);
        let scope = targets(&input);
        expect_report(&scope, AT, "draw.resolve.pair_form", 7, source == dest);
        assert_eq!(targets::decode_resolve(&input).is_ok(), source == dest);
        record(&scope);
    }
}


fn resolve_recording(record: &mut dyn FnMut(&Scope)) {
    let regs = resolve_regs();
    let pair = targets::decode_resolve(&regs).unwrap();
    let area = (0, 0, pair.source.width, pair.source.height);
    let mut rig = NativeRig::new();
    let src = rig.bind_color(&regs, 0);
    let dst = rig.bind_color(&regs, 1);
    rig.clear(src, area, pair.samples);

    let (verdict, scope) = rig.draw(&regs, AUTO, false, true);
    assert_eq!(verdict, Verdict::Done);
    for part in 0..2 { expect_report(&scope, AT, "draw.resolve.target_view", part, true); }
    for part in 0..3 { expect_report(&scope, AT, "draw.resolve.recording", part, true); }
    expect(&scope, AT, "draw.resolve.distinct_images", 0, true);
    expect(&scope, AT, "draw.resolve.source_load_plan", 0, true);
    expect(&scope, AT, "draw.native.clean_inputs", 0, true);
    assert!(rig.imgs.color_load_holes(&dst, (0, 1), area).is_empty());
    record(&scope);

    for slot in 0..2 {
        let mut no_backing = regs.clone();
        set(&mut no_backing, 0x28c60 + 0x3c * slot, 0);
        let scope = target_scope(|visit| {
            let mut cx = rig.context();
            let source = bind_draw_color::<true>(&mut cx, &no_backing, 0, Some((area, 1)), Some(visit));
            let dest = bind_resolve_destination::<true>(&mut cx, &no_backing, Some(visit));
            assert_eq!(source.is_err(), slot == 0);
            assert_eq!(dest.is_err(), slot == 1);
            assert!(admit_resolve_views::<true>(source, dest, Some(visit)).is_err());
        });
        expect_report(&scope, AT, "draw.resolve.target_view", slot as u8, false);
        record(&scope);
    }

    // Keep the same bound image and view, but let an unrecorded writer cut
    // the source's ordered coverage between load planning and pass begin.
    rig.imgs.refuse_color_area(src.base, 0, (0, 1), area);
    let loads = [Some(color_pass::Read { surface: src, level: 0, layers: (0, 1), samples: pair.samples })];
    let scope = target_scope(|visit| {
        let result = begin_resolve_pass::<true>(&mut rig.imgs, &loads, area, &[],
            &mut |_| panic!("unproved LOAD reached Vulkan"), Some(visit));
        assert!(matches!(result, Err(refusal::COLOR_LOAD_UNPROVEN)));
    });
    expect_report(&scope, AT, "draw.resolve.recording", 2, false);
    record(&scope);

    for run_all in [false, true] {
        rig.unrun = Unrun::default();
        let (verdict, scope) = rig.draw(&regs, AUTO, false, run_all);
        if run_all {
            assert_eq!(verdict, Verdict::Done);
            expect(&scope, AT, "draw.native.clean_inputs", 0, false);
        } else {
            assert_eq!(verdict, Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
            expect(&scope, AT, "draw.resolve.source_load_plan", 0, false);
        }
        record(&scope);
    }
    rig.finish();

    // The replay Vulkan recorder has no failed() branch. The other native
    // recorder reaches it with an image the lifetime table has retired.
    let live = DepthTestLive::new(Box::new(NativeImages::new()), false);
    live.retire_witness_image(dst.image);
    let scope = target_scope(|visit| {
        live.with_io(|io| {
            let usage = ImageUse::color(dst.image, (0, 1));
            assert_eq!(resolve_image_uses::<true>(io.rec, [usage, usage], Some(visit)),
                Err(crate::gpu::native_frame::imagelife::USED_AFTER_RESHAPE));
        });
    });
    expect_report(&scope, AT, "draw.resolve.recording", 0, false);
    record(&scope);

    let timeline = live.witness_timeline();
    let busy = crate::gpu::native_frame::live_draw::draw_witness_with_busy_segment(
        vec![VkDraw::new().unwrap(), VkDraw::new().unwrap()], timeline, (RING_PRESSED / 4 + 1) as usize,
    );
    // Stopping this fixture's session closes the recording gate and leaves
    // the tagged segment unfinished. No fake recorder or device result.
    live.stop_witness_queue();
    let scope = target_scope(|visit| {
        live.with_io(|io| {
            assert_eq!(resolve_recording_cmd::<true>(io.rec, Some(visit)),
                Err(crate::gpu::native_frame::submit::name::STOP_SHUTDOWN));
        });
    });
    expect_report(&scope, AT, "draw.resolve.recording", 1, false);
    record(&scope);

    let mut lane = DrawLane::new(Box::new(busy), Box::new(NativeStages::with_device(false, DeviceFacts::default())));
    let scope = target_scope(|visit| {
        assert!(lane.start_draw::<true>(Some(visit)).is_err());
    });
    expect_report(&scope, AT, "draw.recorder.start", 0, false);
    record(&scope);
}

fn colour_pass_and_bindings(record: &mut dyn FnMut(&Scope)) {
    let mut rig = NativeRig::new();
    let needed = (0, 0, 31, 32);
    let mut named = BTreeSet::new();
    for slot in 0..8u32 {
        let regs = small_color(slot);
        let missing_base = {
            let mut input = regs.clone();
            set(&mut input, 0x28c60 + 0x3c * slot, 0);
            input
        };
        let mut bound = None;
        for (input, pass) in [(&regs, true), (&missing_base, false)] {
            let scope = target_scope(|visit| {
                let attempt = bind_draw_color::<true>(&mut rig.context(), input, slot, None, Some(visit));
                let mut strict = Vec::new();
                let strict_result = admit_color_attachment::<false>(attempt, slot as u8, Some(COLOR_BASE),
                    &mut strict, &mut None, Some(visit));
                let mut attached = Vec::new();
                let mut clear = None;
                let result = admit_color_attachment::<true>(attempt, slot as u8, Some(COLOR_BASE), &mut attached, &mut clear, Some(visit));
                assert_eq!(result, strict_result);
                assert_eq!(strict, attached);
                assert_eq!(result.is_ok(), pass);
                assert_eq!(attached.len(), usize::from(pass));
                if pass { bound = attached[0]; }
            });
            expect_report(&scope, AT, "draw.target.native_binding", slot as u8, pass);
            record(&scope);
        }
        let surface = bound.unwrap();
        let (targets, _) = targets::decode(&regs, ColorSelect::of(&regs, 1 << slot)).unwrap();
        let mut colors = [None; 8];
        for image in [None, Some(surface)] {
            colors[slot as usize] = image;
            let scope = target_scope(|visit| color_pass::what_if_attachment_uses(&colors, &targets, visit));
            expect(&scope, AT, "draw.color_pass.attachment_use", slot as u8, image.is_some());
            assert_eq!(color_pass::attachment_uses(&colors, &targets).count(), usize::from(image.is_some()));
            record(&scope);
        }

        let mut reads = [None; 8];
        reads[slot as usize] = Some(color_pass::Read { surface, level: 0, layers: (0, 1), samples: 1 });
        rig.unrun = Unrun::default();
        rig.unrun.run_all = true;
        rig.imgs.refuse_color_area(surface.base, 0, (0, 1), AREA);
        named.clear();
        for (coverage, unknown, expect_area, diagnostic, dedup) in [
            (None, false, needed, true, Some(true)),
            (None, false, needed, true, Some(false)),
            (Some(needed), false, needed, false, None),
            (Some(AREA), false, AREA, false, None),
            (Some(AREA), true, AREA, true, None),
        ] {
            if let Some(coverage) = coverage { rig.clear(surface, coverage, 1); }
            if unknown { rig.unrun.raise("register_unwritten:CB_COLOR_CONTROL"); }
            let scope = target_scope(|visit| {
                let plan = color_pass::Plan::open::<true>(&mut rig.context(), &mut named, &reads, &[None; 8],
                    needed, AREA, Some(&mut allwhy::Evidence::default()), Some(visit)).unwrap();
                assert_eq!(plan.area, expect_area);
                assert_eq!(plan.colors[slot as usize].unwrap().1,
                    if diagnostic { ColorLoad::Diagnostic } else { ColorLoad::Load });
            });
            expect_report(&scope, AT, "draw.color_pass.preferred_area", 0, expect_area == AREA);
            expect_report(&scope, AT, "draw.color_pass.load_contents", 8 + slot as u8, expect_area == AREA);
            expect(&scope, AT, "draw.color_pass.unknown_writer", 0, !unknown);
            expect(&scope, AT, "draw.color_pass.diagnostic_load", slot as u8, diagnostic);
            if let Some(first) = dedup { expect_report(&scope, AT, "draw.color_pass.hole_dedup", slot as u8, first); }
            record(&scope);
        }
    }

    let good = small_depth();
    let mut no_backing = good.clone();
    set(&mut no_backing, 0x28048, 0);
    set(&mut no_backing, 0x28050, 0);
    for (regs, pass) in [(&good, true), (&no_backing, false)] {
        let scope = target_scope(|visit| {
            let attempt = bind_draw_depth::<true>(&mut rig.context(), regs, None, false, Some(visit));
            let result = admit_depth_attachment::<true>(attempt, SMALL_DEPTH, Some(visit));
            assert_eq!(result.is_ok_and(|(surface, _)| surface.is_some()), pass);
        });
        expect_report(&scope, AT, "draw.target.native_binding", 8, pass);
        record(&scope);
    }
    rig.finish();
}

fn depth_overwrite(record: &mut dyn FnMut(&Scope)) {
    let mut rig = NativeRig::new();
    let mut regs = native_regs(small_depth());
    set(&mut regs, targets::CB_COLOR_CONTROL, 0x00cc0000);
    rig.native_program(&coverproof::tests::big_triangle_program());
    let mem = StageMem { arena: &rig.arena, images: &rig.imgs, sub: rig.arena.submission(0, 1), shaders: Some(&rig.shaders) };
    let pair = rig.lane.stages.prepare_depth_cover(&regs, &mem).unwrap();
    let sel = ColorSelect::of(&regs, 0);
    let (targets, facts) = targets::decode(&regs, sel).unwrap();
    let state = state_of(&regs, &targets, &facts, sel, false).unwrap();
    let no_unrun = |_: GuestRange| false;
    let image_newer = |r| rig.imgs.guest_sync_owed(&rig.arena, r);
    let save = coverproof::SaveBytes { arena: &rig.arena, unrun: &no_unrun, image_newer: &image_newer };
    for vertices in [3, 2] {
        let scope = target_scope(|visit| {
            let result = prove_depth_overwrite::<true>(&pair, &regs, &Issue::Auto(vertices), 1, &state,
                &targets, false, &save, Some(visit));
            assert_eq!(result.is_ok(), vertices == 3, "{result:?}");
        });
        expect(&scope, AT, "draw.depth.overwrite_coverage", 8, vertices == 3);
        record(&scope);
    }
}

const POPS_SAMPLES_CLASSES: &[(&str, &str)] = &[
    ("unknown_shader_control_field", "samples_0"), ("unknown_shader_control_field", "samples_1"), ("unknown_shader_control_field", "samples_2"),
    ("unknown_shader_control_field", "samples_3"), ("unknown_shader_control_field", "samples_4"), ("unknown_shader_control_field", "samples_5"),
    ("unknown_shader_control_field", "samples_6"), ("unknown_shader_control_field", "samples_7"),
];
const POPS_EXEC_CLASSES: &[(&str, &str)] = &[
    ("unknown_shader_control_field", "exec_bit_clear"), ("unknown_shader_control_field", "exec_ordered_only"),
    ("unknown_shader_control_field", "exec_overlap_only"), ("unknown_shader_control_field", "exec_bit_set"),
];
const POPS_SAMPLES_PREMISES: &str = "a draw with PRIMITIVE_ORDERED_PIXEL_SHADER set and an unknown three-bit POPS_OVERLAP_NUM_SAMPLES";
const POPS_EXEC_PREMISES: &str = "a draw with an unknown EXEC_IF_OVERLAPPED and PRIMITIVE_ORDERED_PIXEL_SHADER pair";

fn prove_pops_samples(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == POPS_SAMPLES_CLASSES && premises == POPS_SAMPLES_PREMISES && targets::every_overlap_sample_encoding_is_admitted()
}

fn prove_pops_exec(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == POPS_EXEC_CLASSES && premises == POPS_EXEC_PREMISES && targets::every_overlap_execution_encoding_is_admitted()
}

/// Covdbs2 rows 81 and 82: every encoding of EXEC_IF_OVERLAPPED beside the ordered shader and of POPS_OVERLAP_NUM_SAMPLES is the one ordered pixel
/// interlock form, so the two predicates have no refusing branch: their rows are one-sided, closed by these domain proofs.
pub(crate) fn pops_domains() -> [crate::seal_audit::DomainProof<'static>; 2] {
    use crate::seal_audit::{Direction, DomainProof};
    [
        DomainProof {
            row: rdna::seal::RowKey { family: "wifdraw", owner: "targets.rs::pops_checks", check: "draw.pops.overlap_samples", part: "0", prerequisite: "ordered pixel shader enabled" },
            direction: Direction::PassesForAll, predicate: "draw.pops.samples", branch: "draw.pops.samples.accept",
            source: "AMD gfx103 DB_SHADER_CONTROL.OVERLAP_SAMPLE_COUNT", premises: POPS_SAMPLES_PREMISES, classes: POPS_SAMPLES_CLASSES,
            exclusion: "POPS_OVERLAP_NUM_SAMPLES is a three-bit field (gfx103.json); each of its eight encodings is admitted: the pixel interlock orders every overlap of a pixel whatever the sample granularity (Vulkan, Fragment Operations, Interlocked Operations)",
            test: "seal_pops_fixtures", executable: prove_pops_samples, earlier_stop: None, stop_inputs: &[],
        },
        DomainProof {
            row: rdna::seal::RowKey { family: "wifdraw", owner: "targets.rs::pops_checks", check: "draw.pops.exec_if_overlapped", part: "0", prerequisite: "DB_SHADER_CONTROL.EXEC_IF_OVERLAPPED" },
            direction: Direction::PassesForAll, predicate: "draw.pops.execution", branch: "draw.pops.execution.accept",
            source: "AMD gfx103 DB_SHADER_CONTROL and RDNA2 ISA 3.12.2", premises: POPS_EXEC_PREMISES, classes: POPS_EXEC_CLASSES,
            exclusion: "EXEC_IF_OVERLAPPED picks when an overlapped wave launches (RDNA2 ISA 3.12.2); the ordered sections stay in primitive order either way, which PixelInterlockOrderedEXT gives: each of the four encodings of the pair is admitted",
            test: "seal_pops_fixtures", executable: prove_pops_exec, earlier_stop: None, stop_inputs: &[],
        },
    ]
}
