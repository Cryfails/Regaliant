use std::cell::Cell;
use std::sync::Barrier;

use ash::vk::{self, Handle};
use crate::gpu::exec::rres::whole::dry::{Capacity, Ledger, Owner};

type TestHold = std::rc::Rc<std::cell::RefCell<Ledger>>;
const OWNER: Owner = Owner { thread: 1, batch: 2, slot: 3, command: 4, generation: 5 };

use super::bindings::*;
use super::counts::{C2Price, Price, ThreadCounts, UPLOAD, default_line, price_line};
use super::derive::{DerivedMember, Index, ProgramShape};
use super::device::Capabilities;
use super::draw::Draw;
use super::emit::Command;
use super::record::*;
use super::record_tests::{Fixture, resolved_defaults, title};
use super::ring::{Upload, Uploaded, card_bytes, pack_records};
use super::shaders::GraphicsShaders;
use super::walk::*;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(crate) fn alloc_tick() {
    let _ = ALLOCATIONS.try_with(|count| {
        if let Some(n) = count.get() {
            count.set(Some(n + 1));
        }
    });
}

pub(crate) fn count_allocations<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.set(Some(0));
    let result = f();
    let count = ALLOCATIONS.replace(None).unwrap();
    (result, count)
}

const CAPS: Capabilities = Capabilities {
    geometry_shader: true,
    depth_bounds: true,
    depth_clamp: true,
    depth_bias_clamp: true,
    depth_clip: true,
    alpha_to_one: true,
    logic_op: true,
    max_indirect_count: 64,
    draw_indirect_first_instance: true,
    fill_mode_non_solid: true,
    wide_lines: true,
    legacy_vertex_attributes: false, depth_range_unrestricted: true, depth_clip_control: false, provoking_last: false, depth_clamp_control: false, list_restart: false, index_uint8: false, depth_bias_float: false, large_points: false, point_size_range: [1.0, 1.0], line_bresenham: false, line_rectangular: false,
    ..Capabilities::OFF
};
const WINDOW: Window = Window {
    flip: 25,
    priced: false,
    max_push: 32,
    ubo_align: 64,
};

#[derive(Clone, Copy)]
struct Store {
    reads_draw_index: bool,
    /// The program's blocks are uniform (`SgprIface::Uniform`, 42 dwords: 176 bytes of range).
    uniform: bool,
}

impl ProgramSource for Store {
    fn lookup(&self, key: ProgramShape) -> Option<Program<'_>> {
        let vertex = StagePlan {
            code_hash: 0x1000,
            dwords: if self.uniform { 42 } else { 40 },
            iface: if self.uniform { super::plan::SgprIface::Uniform } else { super::plan::SgprIface::Push { pc: 0 } },
            sgpr_binding: 0,
            words: &[SgprWord {
                dst: 0,
                src: Word::Slot { bit: 1, byte: 0 },
            }],
            resources: &[ResourceRead {
                kind: ResourceKind::Buffer,
                location: ResourceLocation::Stream { entry: 0 },
                binding: 1,
                info_dst: Some(32),
                written: Some(false),
                global: Some(false),
            }],
        };
        Some(Program {
            shaders: GraphicsShaders {
                vertex: vk::ShaderEXT::from_raw(key.vs_hash),
                geometry: vk::ShaderEXT::null(),
                fragment: vk::ShaderEXT::from_raw(key.ps_hash),
            },
            set_layout: vk::DescriptorSetLayout::from_raw(100),
            pipeline_layout: vk::PipelineLayout::from_raw(101),
            plan: ProgramPlan {
                vertex,
                pixel: None,
                empty_vertex_input: true,
                reads_draw_index: self.reads_draw_index,
            },
        })
    }
}

const STORE: Store = Store {
    reads_draw_index: false,
    uniform: false,
};
struct Resources;

impl ResourceResolver for Resources {
    fn buffer(&self, vsharp: [u32; 4]) -> Option<Resolved<vk::DescriptorBufferInfo>> {
        assert_eq!(vsharp[0], 0x2000);
        Some(Resolved {
            descriptor: vk::DescriptorBufferInfo {
                buffer: vk::Buffer::from_raw(99),
                offset: 0,
                range: 512,
            },
            info: [10, 20, 30, 40],
        })
    }
    fn index(&self, range: Index) -> Option<vk::DescriptorBufferInfo> {
        assert_eq!((range.base, range.width), (0x2000, 2));
        Some(vk::DescriptorBufferInfo {
            buffer: vk::Buffer::from_raw(12),
            offset: 32,
            range: 512,
        })
    }
    fn attachment(&self, view: View) -> Option<ResolvedView> {
        Some(ResolvedView {
            handle: vk::ImageView::from_raw(view.view),
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        })
    }
}

struct TestUpload {
    stage_calls: u32,
    card_base: u64,
    card: [u8; 4096],
    refusal: Option<NotOwned>,
    hold: Option<TestHold>,
    needed: Capacity,
}

impl TestUpload {
    fn new(card_base: u64) -> Self {
        Self {
            stage_calls: 0,
            card_base,
            card: [0; 4096],
            refusal: None,
            hold: None,
            needed: Capacity([0; 5]),
        }
    }
}

impl Upload for TestUpload {
    fn stage(
        &mut self,
        flip: u64,
        sgpr: &[u32],
        card: Option<&[DerivedMember]>,
        price: &mut Price,
    ) -> Result<Uploaded, NotOwned> {
        if let Some(reason) = self.refusal {
            return Err(reason);
        }
        self.needed = Capacity([0, 0, 0, std::mem::size_of_val(sgpr), card.map_or(0, card_bytes)]);
        let (sgpr_base, indirect_base) = if let Some(hold) = &self.hold {
            let [sgpr, indirect] = hold.borrow_mut().upload(OWNER, [self.needed.0[3], self.needed.0[4]])
                .map_err(|_| NotOwned::reason("defer_capacity"))?;
            (sgpr as u64, indirect as u64)
        } else {
            (128, self.card_base)
        };
        assert_eq!(flip, WINDOW.flip);
        assert_eq!(sgpr[0], 0x04030201);
        assert_eq!(&sgpr[32..36], &[10, 20, 30, 40]);
        self.stage_calls += 1;
        let mut out = Uploaded {
            sgpr: vk::Buffer::from_raw(3),
            sgpr_base,
            sgpr_range: 65536,
            ..Uploaded::default()
        };
        if let Some(members) = card {
            let bytes = card_bytes(members);
            price.phase(UPLOAD, || pack_records(members, &mut self.card[..bytes]));
            out.indirect = vk::Buffer::from_raw(9);
            out.indirect_base = indirect_base;
            out.copied_records = members.len() as u64;
            out.copy_bytes = bytes as u64;
            out.flip_bytes = bytes as u64;
        }
        Ok(out)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Op {
    Begin,
    Bind(u64),
    Cull,
    Bias,
    State,
    Descriptors,
    Push([u32; 2]),
    Index,
    Draw(Draw),
    Invalidate,
}

struct VecSink {
    ops: Vec<Op>,
    rendering: Option<Rendering>,
    refusal: Option<NotOwned>,
    hold: Option<TestHold>,
    room_seen: Cell<(usize, usize)>,
    descriptors: usize,
    bias: Option<[u32; 3]>,
    bias_enabled: bool,
    /// The SGPR block of the last descriptors call.
    last_block: Option<SgprBlock>,
}

impl VecSink {
    fn new() -> Self {
        Self {
            ops: Vec::with_capacity(256),
            rendering: None,
            refusal: None,
            hold: None,
            room_seen: Cell::new((0, 0)),
            descriptors: 0,
            bias: None,
            bias_enabled: false,
            last_block: None,
        }
    }
    fn push(&mut self, op: Op) {
        if let Some(hold) = &self.hold {
            hold.borrow_mut().issue(OWNER, Capacity([1, 0, 0, 0, 0])).unwrap();
        }
        self.ops.push(op);
    }
}

impl Sink for VecSink {
    fn open_rendering(&self) -> Option<Rendering> {
        self.rendering
    }
    fn room(&self, ops: usize, words: usize) -> Result<(), NotOwned> {
        assert!(ops >= 72 && words >= 16);
        self.room_seen.set((ops, words));
        if let Some(hold) = &self.hold {
            hold.borrow_mut().issue(OWNER, Capacity([0, words, 0, 0, 0]))
                .map_err(|_| NotOwned::reason("defer_capacity"))?;
        }
        self.refusal.map_or(Ok(()), Err)
    }
    fn begin_rendering(&mut self, r: Rendering) {
        self.rendering = Some(r);
        self.push(Op::Begin);
    }
    fn bind(&mut self, s: GraphicsShaders) {
        self.push(Op::Bind(s.vertex.as_raw()));
    }
    fn state(&mut self, c: Command) {
        let op = match c {
            Command::Cull(_) => Op::Cull,
            Command::DepthBias(words) => { self.bias = Some(words); Op::Bias }
            Command::DepthBiasEnable(enabled) => { self.bias_enabled = enabled; Op::Bias }
            _ => Op::State,
        };
        self.push(op);
    }
    fn descriptors(&mut self, layout: vk::PipelineLayout, descriptors: &[Descriptor], uploaded: Uploaded) {
        assert_eq!(layout.as_raw(), 101);
        assert_eq!(uploaded.sgpr.as_raw(), 3);
        assert!(matches!(descriptors, [Descriptor::Sgpr(0, _), Descriptor::Buffer(1, _)]));
        if let Descriptor::Sgpr(_, block) = descriptors[0] { self.last_block = Some(block); }
        self.descriptors += descriptors.len();
        if let Some(hold) = &self.hold {
            hold.borrow_mut().issue(OWNER, Capacity([0, 0, descriptors.len(), 0, 0])).unwrap();
        }
        self.push(Op::Descriptors);
    }
    fn push_bases(&mut self, _: vk::PipelineLayout, bases: [u32; 2]) {
        self.push(Op::Push(bases));
    }
    fn index(&mut self, index: IndexBinding) {
        assert_eq!(
            index,
            IndexBinding {
                buffer: vk::Buffer::from_raw(12),
                offset: 32,
                format: vk::IndexType::UINT16
            }
        );
        self.push(Op::Index);
    }
    fn draw(&mut self, draw: Draw) {
        self.push(Op::Draw(draw));
    }
    fn invalidate_graphics_binds(&mut self) {
        self.push(Op::Invalidate);
    }
}

#[test]
fn rres_w2_prefix_capacity_excludes_other_writers_through_real_fixture_issue() {
    use crate::gpu::native_pass::rres_w2::route::ExtraRefusal::Capacity as Refused;
    let f = Fixture::new(3);
    let mut control = Recorder::new(200);
    assert_eq!(control.emit(&f, Mode::CardRead), Outcome::Owned);
    let (ops, arena) = control.sink.room_seen.get();
    let [_, _, _, sgpr, indirect] = control.upload.needed.0;
    let budget = Capacity([ops, arena, control.sink.descriptors, sgpr + 1, indirect + 1]);
    let next = Owner { batch: OWNER.batch + 1, generation: OWNER.generation + 1, ..OWNER };
    let command = Capacity([1, 0, 0, 0, 0]);
    let hold = std::rc::Rc::new(std::cell::RefCell::new(Ledger::new(OWNER, budget, [127, 199])));
    hold.borrow_mut().hold(OWNER, budget).unwrap();
    assert_eq!(hold.borrow_mut().old(OWNER, command), Err(Refused));
    let foreign = Owner { thread: 2, ..OWNER };
    assert_eq!(hold.borrow_mut().issue(foreign, command), Err(Refused));
    assert_eq!(hold.borrow_mut().close(foreign, next), Err(Refused));
    let mut actual = Recorder::new(200);
    actual.sink.hold = Some(hold.clone());
    actual.upload.hold = Some(hold.clone());
    let (outcome, allocs) = count_allocations(|| actual.emit(&f, Mode::CardRead));
    assert_eq!((outcome, allocs), (Outcome::Owned, 0));
    assert_eq!(actual.sink.ops, control.sink.ops);
    assert_eq!(actual.upload.card, control.upload.card);
    assert_eq!(actual.upload.stage_calls, 1);
    assert_eq!(hold.borrow_mut().close(OWNER, next), Ok(Capacity([ops - actual.sink.ops.len(), 0, 0, 0, 0])));
    assert_eq!(hold.borrow_mut().issue(OWNER, command), Err(Refused));

    let mut early = Ledger::new(OWNER, budget, [127, 199]);
    early.hold(OWNER, budget).unwrap();
    early.issue(OWNER, command).unwrap();
    assert_eq!(early.upload(OWNER, [4, 4]), Ok([128, 200]));
    assert_eq!(early.close(OWNER, next), Ok(Capacity([ops - 1, arena, control.sink.descriptors, sgpr - 4, indirect - 4])));
    assert_eq!(early.issue(OWNER, command), Err(Refused));
    early.hold(next, Capacity([0, 0, 0, 4, 4])).unwrap();
    assert_eq!(early.upload(next, [4, 4]), Ok([132, 204]));
}

struct Recorder {
    sink: VecSink,
    scratch: Scratch,
    upload: TestUpload,
    counts: ThreadCounts,
}

impl Recorder {
    fn new(card_base: u64) -> Self {
        Self {
            sink: VecSink::new(),
            scratch: Scratch::new(),
            upload: TestUpload::new(card_base),
            counts: ThreadCounts::default(),
        }
    }

    fn emit(&mut self, f: &Fixture, mode: Mode) -> Outcome {
        self.emit_with(f, mode, &STORE, WINDOW)
    }

    fn emit_with(&mut self, f: &Fixture, mode: Mode, store: &impl ProgramSource, window: Window) -> Outcome {
        record_selected(
            &f.walk(),
            &resolved_defaults(),
            window,
            mode,
            CAPS,
            store,
            &Resources,
            &mut self.sink,
            &mut self.scratch,
            &mut self.upload,
            &mut self.counts,
        )
    }
}

fn next_run(f: &mut Fixture, split: usize, new_material: bool) {
    let mut next = Fixture::new(1);
    let mut run = next.runs.pop().unwrap();
    run.state_address = title(0x1020 + f.runs.len() as u64 * 32);
    run.material = if new_material {
        f.materials.push(next.materials.pop().unwrap());
        f.materials.len() as u16 - 1
    } else {
        f.runs.last().unwrap().material
    };
    for m in &mut f.members[split..] {
        m.run = f.runs.len() as u16;
    }
    f.runs.push(run);
}

/// D1_KEYS: the program lookup of a walk is a key lookup inside a native scope and nothing outside one.
#[test]
fn d1_keys_program_shape_lookup_counts_inside_a_native_scope_only() {
    use super::counts::{KeyScope, key, take_keys};
    let f = Fixture::new(2);
    let _ = take_keys();
    assert_eq!(Recorder::new(200).emit(&f, Mode::CardRead), Outcome::Owned);
    assert_eq!(take_keys(), ([0; key::GROUPS], 0), "out of scope");
    {
        let _scope = KeyScope::enter();
        assert_eq!(Recorder::new(200).emit(&f, Mode::CardRead), Outcome::Owned);
    }
    let (cells, scopes) = take_keys();
    assert_eq!((cells[key::PROGRAM_SHAPE], cells.iter().sum::<u64>(), scopes), (1, 1, 0));
}

#[test]
fn e1_twenty_card_reads_have_one_state_setup_and_one_upload() {
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::e1_twenty_card_reads_have_one_state_setup_and_one_upload")) {
        return;
    }
    let f = Fixture::new(20);
    let mut r = Recorder::new(200);
    assert_eq!(r.emit(&f, Mode::CardRead), Outcome::Owned);
    let line = r.counts.line("C", 1, 1);
    assert!(line.contains("split_draws=20") && line.contains("state_calls_member=0 binds=1 push_desc=1"));
    assert!(line.contains("arm=1 copy=ring"));
    assert!(line.contains("uploads=1 upload_bytes=400 ring_bytes_walk_max=400 ring_bytes_flip_max=400 ring_full=0"));
    assert!(line.ends_with("copied_records=20 draw_calls=20 dropped=0"));
    assert_eq!(r.upload.stage_calls, 1);
    let calls: Vec<_> = r
        .sink
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Draw(Draw::Indirect { offset, count, .. }) => Some((*offset, *count)),
            _ => None,
        })
        .collect();
    assert_eq!(calls, (0..20).map(|i| (200 + i * 20, 1)).collect::<Vec<_>>());
    assert_eq!(&r.upload.card[76..80], &0x20011u32.to_le_bytes());
    r.sink.ops.clear();
    assert_eq!(r.emit(&f, Mode::CardRead), Outcome::Owned);
    assert!(!r.sink.ops.contains(&Op::Begin));
    assert!(
        r.counts
            .line("C", 1, 1)
            .contains("rendering_begun=1 rendering_reused=1")
    );
}

#[test]
fn e2_material_changes_emit_only_changed_raster_or_stage() {
    let mut f = Fixture::new(6);
    next_run(&mut f, 2, true);
    next_run(&mut f, 4, true);
    f.materials[1].cull = title(vk::CullModeFlags::FRONT);
    f.materials[2].cull = f.materials[1].cull;
    if let Field::Read { value, .. } = &mut f.materials[2].vertex {
        value.content_hash = title(7);
    }
    let mut r = Recorder::new(200);
    assert_eq!(r.emit(&f, Mode::Expanded), Outcome::Owned);
    let first_draw = r.sink.ops.iter().position(|op| matches!(op, Op::Draw(_))).unwrap();
    let changes: Vec<_> = r.sink.ops[first_draw..]
        .iter()
        .filter(|op| matches!(op, Op::Bind(_) | Op::Cull | Op::Bias | Op::State))
        .collect();
    assert_eq!(changes, [&Op::Cull, &Op::Bind(7)]);
}

#[test]
fn t5_same_material_run_bias_matches_fresh_mid_run_binding() {
    let mut fixture = Fixture::new(4);
    next_run(&mut fixture, 2, false);
    let mut recorder = Recorder::new(200);
    let ready = prepare(&fixture.walk(), &resolved_defaults(), WINDOW, Mode::Expanded, CAPS, &STORE,
        &Resources, &recorder.sink, &mut recorder.scratch, &mut recorder.upload, &mut Price::new(false), &mut None).unwrap();
    let a = ready.state;
    let mut b = a.clone();
    b.depth_bias_enable = true;
    b.depth_bias = [2.0f32.to_bits(), 0, (-8.0f32).to_bits()];
    let [first, later] = recorder.scratch.prepared.as_slice() else { panic!() };
    let draw = Draw::Expanded(6, 2, 0, -5, 0x20011);
    let mut continued = VecSink::new();
    let mut emitter = PartEmitter::new(CAPS);
    let mut price = C2Price::new(false);
    emitter.issue(&mut continued, 0, &a, first, ready.uploaded, draw, &mut price);
    continued.ops.clear();
    emitter.issue(&mut continued, 1, &b, later, ready.uploaded, draw, &mut price);
    let mut fresh = VecSink::new();
    PartEmitter::new(CAPS).issue(&mut fresh, 1, &b, later, ready.uploaded, draw, &mut price);
    assert_eq!((continued.bias, continued.bias_enabled), (fresh.bias, fresh.bias_enabled));
    assert_eq!(continued.ops, [Op::Bind(5), Op::Bias, Op::Bias, Op::Descriptors, Op::Push([72, 0]), Op::Index, Op::Draw(draw)]);
    // A uniform pair binds the same way without the push constants: its descriptors carry its offsets.
    let mut uniform = VecSink::new();
    PartEmitter::new(CAPS).issue(&mut uniform, 1, &b, &later.clone().without_push(), ready.uploaded, draw, &mut price);
    assert!(fresh.ops.iter().any(|op| matches!(op, Op::Push(_))));
    assert_eq!(
        uniform.ops.iter().collect::<Vec<_>>(),
        fresh.ops.iter().filter(|op| !matches!(op, Op::Push(_))).collect::<Vec<_>>()
    );
    let (_, allocations) = count_allocations(|| {
        for _ in 0..64 { emitter.issue(&mut continued, 1, &b, later, ready.uploaded, draw, &mut price); }
    });
    assert_eq!(allocations, 0);
    emitter.close(&mut continued, &mut price);
    emitter.close(&mut continued, &mut price);
    assert_eq!(continued.ops.iter().filter(|op| **op == Op::Invalidate).count(), 1);
}

#[test]
fn a_uniform_program_gets_aligned_padded_blocks_and_no_push_constants() {
    let mut fixture = Fixture::new(4);
    next_run(&mut fixture, 2, false);
    let mut recorder = Recorder::new(200);
    let store = Store { reads_draw_index: false, uniform: true };
    let ready = prepare(&fixture.walk(), &resolved_defaults(), WINDOW, Mode::Expanded, CAPS, &store,
        &Resources, &recorder.sink, &mut recorder.scratch, &mut recorder.upload, &mut Price::new(false), &mut None).unwrap();
    // 42 dwords take 44 words (a whole uvec4s range), and the second run starts on the 64 byte alignment (16 words).
    assert_eq!(recorder.scratch.sgpr.len(), 48 + 44);
    let [first, later] = recorder.scratch.prepared.as_slice() else { panic!() };
    let draw = Draw::Expanded(6, 2, 0, -5, 0x20011);
    let mut sink = VecSink::new();
    let mut emitter = PartEmitter::new(CAPS);
    let mut price = C2Price::new(false);
    emitter.issue(&mut sink, 0, &ready.state, first, ready.uploaded, draw, &mut price);
    assert_eq!(sink.last_block, Some(SgprBlock { uniform: true, offset: 0, range: 176 }));
    emitter.issue(&mut sink, 1, &ready.state, later, ready.uploaded, draw, &mut price);
    assert_eq!(sink.last_block, Some(SgprBlock { uniform: true, offset: 48 * 4, range: 176 }));
    assert!(!sink.ops.iter().any(|op| matches!(op, Op::Push(_))), "no push constants for a uniform pair");
    // The push program is as before: a block right after the last and the whole ring.
    let mut push_recorder = Recorder::new(200);
    prepare(&fixture.walk(), &resolved_defaults(), WINDOW, Mode::Expanded, CAPS, &STORE,
        &Resources, &push_recorder.sink, &mut push_recorder.scratch, &mut push_recorder.upload, &mut Price::new(false), &mut None).unwrap();
    assert_eq!(push_recorder.scratch.sgpr.len(), 80);
}

#[test]
fn e4_family_guard_precedes_every_lookup_upload_and_count() {
    struct Unreachable;
    impl ProgramSource for Unreachable {
        fn lookup(&self, _: ProgramShape) -> Option<Program<'_>> {
            panic!("store touched before family")
        }
    }
    impl ResourceResolver for Unreachable {
        fn attachment(&self, _: View) -> Option<ResolvedView> {
            panic!("resolver touched before family")
        }
    }
    impl Upload for Unreachable {
        fn stage(
            &mut self,
            _: u64,
            _: &[u32],
            _: Option<&[DerivedMember]>,
            _: &mut Price,
        ) -> Result<Uploaded, NotOwned> {
            panic!("ring touched before family")
        }
    }
    let mut f = Fixture::new(2);
    let family = f.family;
    let mut r = Recorder::new(200);
    for other in [
        Family { rva: 1, ..family },
        Family { kind: 1, ..family },
        Family {
            single_mask: false,
            ..family
        },
    ] {
        f.family = other;
        let result = record_selected(
            &f.walk(),
            &resolved_defaults(),
            WINDOW,
            Mode::CardRead,
            CAPS,
            &Unreachable,
            &Unreachable,
            &mut r.sink,
            &mut r.scratch,
            &mut Unreachable,
            &mut r.counts,
        );
        assert_eq!(result, Outcome::OtherFamily);
    }
    assert!(r.sink.ops.is_empty());
    assert_eq!(r.counts.walks_seen, 0);
}

#[test]
fn e5_warmed_emission_allocates_zero_for_64_members_in_both_forms() {
    let f = Fixture::new(64);
    for mode in [Mode::CardRead, Mode::Expanded] {
        let mut r = Recorder::new(200);
        assert_eq!(r.emit(&f, mode), Outcome::Owned);
        r.sink.ops.clear();
        let (result, n) = count_allocations(|| r.emit(&f, mode));
        assert_eq!(result, Outcome::Owned);
        assert_eq!(n, 0);
    }
}

#[test]
fn e6_sink_order_is_bind_state_descriptors_bases_index_draw() {
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::e6_sink_order_is_bind_state_descriptors_bases_index_draw")) {
        return;
    }
    let f = Fixture::new(1);
    let mut r = Recorder::new(200);
    assert_eq!(r.emit(&f, Mode::Expanded), Outcome::Owned);
    let ops = &r.sink.ops;
    assert_eq!(ops[..2], [Op::Begin, Op::Bind(5)]);
    assert!(
        ops[2..ops.len() - 5]
            .iter()
            .all(|op| matches!(op, Op::State | Op::Cull | Op::Bias))
    );
    assert_eq!(
        ops[ops.len() - 5..],
        [
            Op::Descriptors,
            Op::Push([32, 0]),
            Op::Index,
            Op::Draw(Draw::Expanded(6, 2, 0, -5, 0x20011)),
            Op::Invalidate,
        ]
    );
    assert!(
        r.counts
            .line("C", 1, 2)
            .contains("unheld=0 foreign_shader=0 store_miss=0")
    );
}

#[test]
fn e7_refusals_record_nothing_and_only_an_owned_exit_invalidates() {
    let mut f = Fixture::new(2);
    let mut r = Recorder::new(200);
    let keep = f.members[1].draw;
    f.members[1].draw = Field::unreadable("argument.words", "late_member", 0);
    assert!(matches!(r.emit(&f, Mode::CardRead), Outcome::NotOwned(reason) if reason.field == "argument.words"));
    f.members[1].draw = keep;
    r.sink.refusal = Some(NotOwned::reason("unheld"));
    assert_eq!(
        r.emit(&f, Mode::CardRead),
        Outcome::NotOwned(NotOwned::reason("unheld"))
    );
    assert!(r.sink.ops.is_empty());
    assert_eq!(r.upload.stage_calls, 0);
    r.sink.refusal = None;
    assert_eq!(r.emit(&f, Mode::CardRead), Outcome::Owned);
    assert_eq!(r.sink.ops.iter().filter(|op| **op == Op::Invalidate).count(), 1);
    assert_eq!(
        (r.counts.walks_seen, r.counts.walks_owned, r.counts.walks_returned),
        (3, 1, 2)
    );
}

#[test]
fn invalid_view_scissor_and_depth_bias_refuse_before_recording() {
    for field in [
        "dynamic.state.viewport",
        "dynamic.state.scissor",
        "dynamic.state.raster.depth_bias",
    ] {
        let mut f = Fixture::new(1);
        match field {
            "dynamic.state.viewport" => f.state.viewport = title([0; 6]),
            "dynamic.state.scissor" => {
                f.state.scissor = title(vk::Rect2D {
                    offset: vk::Offset2D { x: -1, y: 0 },
                    ..Default::default()
                });
            }
            _ => {
                f.state.depth_bias_enable = title(true);
                f.state.depth_bias = title([0, 1f32.to_bits(), 0]);
            }
        }
        let mut r = Recorder::new(200);
        let result = record_selected(
            &f.walk(),
            &resolved_defaults(),
            WINDOW,
            Mode::Expanded,
            Capabilities {
                depth_bias_clamp: false,
                ..CAPS
            },
            &STORE,
            &Resources,
            &mut r.sink,
            &mut r.scratch,
            &mut r.upload,
            &mut r.counts,
        );
        assert_eq!(result, Outcome::NotOwned(NotOwned::reason(field)));
        assert_eq!(r.upload.stage_calls, 0);
        assert!(r.sink.ops.is_empty());
    }
}

#[test]
fn e8_nine_recorders_share_one_immutable_store_and_merge_totals() {
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::e8_nine_recorders_share_one_immutable_store_and_merge_totals")) {
        return;
    }
    let f = Fixture::new(20);
    let store = STORE;
    let start = Barrier::new(9);
    let recs = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..9)
            .map(|i| {
                scope.spawn({
                    let (fixture, store, start) = (&f, &store, &start);
                    move || {
                        let mut r = Recorder::new(i * 4096);
                        start.wait();
                        let mode = if i % 2 == 0 { Mode::CardRead } else { Mode::Expanded };
                        let priced = Window { priced: true, ..WINDOW };
                        assert_eq!(r.emit_with(fixture, mode, store, priced), Outcome::Owned);
                        r.counts
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect::<Vec<_>>()
    });
    let mut all = ThreadCounts::default();
    for r in &recs {
        all.merge(r);
    }
    assert_eq!(all.walks_owned, 9);
    assert_eq!(
        all.owned_lines("C").next().unwrap(),
        "NPASS C2_OWNED label=C walk=+0xad8bc0 draw_index=0 walks=9 members=180"
    );
    assert!(all.line("C", 1, 1).contains("copied_records=100 draw_calls=180"));
    let price = price_line("C", 1, &recs, 1, 10_000_000);
    assert!(
        price.starts_with("NPASS C2_PRICE label=C arm=1 copy=ring draws=180 derive_ns=")
            && price.ends_with(" threads=9")
    );
}

#[test]
fn source_report_distinguishes_console_game_host_and_unreadable() {
    assert_eq!(
        default_line(DEFAULTS[4]),
        "NPASS C2_DEFAULT field=raster.depth_clip class=1 reader=raster.depth_clip source=\"game_immediate_closed_window: OR 0x04000000 at +0x903857/+0x994f22, AND 0xf3ffffff at +0x903845/+0x994afe/+0x994f0c\""
    );
    let row = |source| DefaultRow {
        field: "example",
        source,
    };
    let resets = DefaultSource::ConsoleReset {
        value: 0,
        source: "port default table only",
    };
    assert_eq!(
        default_line(row(resets)),
        "NPASS C2_DEFAULT field=example class=console_reset value=0x0 source=\"port default table only\""
    );
    let game = DefaultSource::GameWord {
        field: "constructor.mode",
        source: "+0x902350",
    };
    assert_eq!(
        default_line(row(game)),
        "NPASS C2_DEFAULT field=example class=1 reader=constructor.mode source=\"+0x902350\""
    );
    let host = DefaultSource::HostConstant {
        value: 1,
        why: "Vulkan-only state",
    };
    assert_eq!(
        default_line(row(host)),
        "NPASS C2_DEFAULT field=example class=host_constant value=0x1 source=\"Vulkan-only state\""
    );
}

#[test]
fn s3_zero_draw_price_is_unavailable() {
    let line = price_line("K2", 2, &[ThreadCounts::default()], 128, 10_000_000);
    assert!(line.contains("draws=0"));
    assert!(line.contains("ns_per_draw=unavailable us_per_flip=unavailable largest_thread_us=unavailable threads=0"));
}

pub(super) type Events = std::rc::Rc<std::cell::RefCell<Vec<&'static str>>>;

/// The recording queue's claimer as the tests drive it: it records what it was asked and answers as configured.
#[derive(Default)]
pub(super) struct FakeClaims {
    /// `look` reports that a claim records a barrier.
    pub barrier: bool,
    /// The layout every claim leaves its image in, when not the requested one.
    pub leave: Option<vk::ImageLayout>,
    /// The claim with this ordinal (0 based) is refused.
    pub deny_at: Option<usize>,
    pub looked: Vec<ImageRequest>,
    pub claimed: Vec<ImageRequest>,
    pub committed: Vec<ImageClaim>,
    pub released: Vec<ImageClaim>,
    pub events: Events,
}

impl ImageClaims for FakeClaims {
    fn look(&mut self, request: ImageRequest) -> Result<bool, NotOwned> {
        self.looked.push(request);
        Ok(self.barrier)
    }
    fn claim(&mut self, request: ImageRequest) -> Result<ImageClaim, NotOwned> {
        if self.deny_at == Some(self.claimed.len()) {
            return Err(NotOwned::reason("image_other_queue_uncovered"));
        }
        self.claimed.push(request);
        self.events.borrow_mut().push("claim");
        Ok(ImageClaim { request, layout: self.leave.unwrap_or(request.layout), ticket: self.claimed.len() as u64 })
    }
    fn commit(&mut self, claim: ImageClaim) {
        self.events.borrow_mut().push("commit");
        self.committed.push(claim);
    }
    fn release(&mut self, claim: ImageClaim) {
        self.events.borrow_mut().push("release");
        self.released.push(claim);
    }
}

/// A `VecSink` that accepts image descriptors, can end a rendering and logs its order against the claimer's.
struct ImageSink {
    inner: VecSink,
    events: Events,
    can_end: bool,
    descriptor_images: usize,
}

impl ImageSink {
    fn new(events: &Events, can_end: bool) -> Self {
        Self { inner: VecSink::new(), events: events.clone(), can_end, descriptor_images: 0 }
    }
}

impl Sink for ImageSink {
    fn open_rendering(&self) -> Option<Rendering> { self.inner.open_rendering() }
    fn end_rendering(&mut self) -> bool {
        if !self.can_end {
            return false;
        }
        self.events.borrow_mut().push("end_rendering");
        self.inner.rendering = None;
        true
    }
    fn room(&self, ops: usize, words: usize) -> Result<(), NotOwned> { self.inner.room(ops, words) }
    fn begin_rendering(&mut self, rendering: Rendering) {
        self.events.borrow_mut().push("begin");
        self.inner.begin_rendering(rendering);
    }
    fn bind(&mut self, shaders: GraphicsShaders) { self.inner.bind(shaders) }
    fn state(&mut self, command: Command) { self.inner.state(command) }
    fn descriptors(&mut self, _: vk::PipelineLayout, descriptors: &[Descriptor], _: Uploaded) {
        self.events.borrow_mut().push("descriptors");
        self.descriptor_images += descriptors.iter().filter(|d| matches!(d, Descriptor::Image(..))).count();
        self.inner.push(Op::Descriptors);
    }
    fn push_bases(&mut self, layout: vk::PipelineLayout, bases: [u32; 2]) { self.inner.push_bases(layout, bases) }
    fn index(&mut self, index: IndexBinding) { self.inner.index(index) }
    fn draw(&mut self, draw: Draw) { self.inner.draw(draw) }
    fn invalidate_graphics_binds(&mut self) { self.inner.invalidate_graphics_binds() }
}

fn sampled(raw: u64) -> ResolvedView {
    ResolvedView { handle: vk::ImageView::from_raw(raw), layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }
}

/// A prepared run that binds the SGPR block and samples `views`, as the walk's lowering would have prepared it.
fn image_run(views: &[ResolvedView]) -> PreparedRun {
    let mut descriptors = Descriptors::new();
    descriptors.push(Descriptor::Sgpr(0, SgprBlock::STORAGE), 64).unwrap();
    for (i, view) in views.iter().enumerate() {
        descriptors.push(Descriptor::Image(2 + i as u32, *view), 64).unwrap();
    }
    let shaders = GraphicsShaders { vertex: vk::ShaderEXT::from_raw(0x1000), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() };
    let index = IndexBinding { buffer: vk::Buffer::from_raw(12), offset: 32, format: vk::IndexType::UINT16 };
    PreparedRun::new(shaders, vk::PipelineLayout::from_raw(101), descriptors, [0, 0], true, index)
}

/// The fixture's walk selected through the real path, its prepared runs then replaced by `runs`.
fn selected_with(f: &Fixture, scratch: &mut Scratch, runs: Vec<PreparedRun>) -> Selected {
    let selected = select(&f.walk(), &resolved_defaults(), WINDOW, Mode::CardRead, CAPS, &STORE, &Resources, None,
        scratch, &mut Price::new(false), &mut None).unwrap();
    scratch.prepared.clear();
    scratch.prepared.extend(runs);
    selected
}

struct ClaimRig {
    f: Fixture,
    events: Events,
    sink: ImageSink,
    claims: FakeClaims,
    upload: TestUpload,
    scratch: Scratch,
    counts: ThreadCounts,
}

impl ClaimRig {
    fn new(can_end: bool) -> Self {
        let events = Events::default();
        Self {
            f: Fixture::new(2),
            sink: ImageSink::new(&events, can_end),
            claims: FakeClaims { events: events.clone(), ..Default::default() },
            events,
            upload: TestUpload::new(200),
            scratch: Scratch::new(),
            counts: ThreadCounts::default(),
        }
    }

    fn selected(&mut self, runs: Vec<PreparedRun>) -> Selected {
        selected_with(&self.f, &mut self.scratch, runs)
    }

    fn record(&mut self, selected: Selected) -> Outcome {
        record_prepared_claimed(&self.f.walk(), selected, WINDOW, Mode::CardRead, CAPS, &mut self.sink, &mut self.claims,
            &mut self.scratch, &mut self.upload, &mut self.counts, Price::new(false))
    }

    fn log(&self) -> Vec<&'static str> { self.events.borrow().clone() }

    /// Nothing was claimed, recorded or staged.
    fn assert_untouched(&self) {
        assert!(self.claims.claimed.is_empty() && self.claims.committed.is_empty() && self.claims.released.is_empty());
        assert!(self.sink.inner.ops.is_empty() && self.upload.stage_calls == 0);
        assert!(self.scratch.pins.is_empty());
    }
}

fn refused(reason: &'static str) -> Outcome { Outcome::NotOwned(NotOwned::reason(reason)) }

#[test]
fn claimed_images_are_pinned_before_the_first_descriptor_and_committed_after_the_draws() {
    let mut rig = ClaimRig::new(true);
    let view = sampled(0x7777_0001);
    let selected = rig.selected(vec![image_run(&[view])]);
    assert_eq!(rig.record(selected), Outcome::Owned);
    // The sampled view first, in the layout its descriptor names, then the walk's depth attachment.
    let sampled_use = ImageRequest { view: view.handle, layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, role: ImageRole::Sampled };
    assert_eq!(rig.claims.looked, rig.claims.claimed);
    assert_eq!(rig.claims.claimed[0], sampled_use);
    assert_eq!(rig.claims.claimed.len(), 2);
    assert_eq!(rig.claims.claimed[1].role, ImageRole::DepthStencilAttachment);
    assert_eq!(rig.claims.claimed[1].layout, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    // Claims, then the rendering, then the descriptors that name the image, then the commit.
    let log = rig.log();
    let first = |name| log.iter().position(|e| *e == name).unwrap();
    let last_claim = log.iter().rposition(|e| *e == "claim").unwrap();
    assert!(last_claim < first("begin") && first("begin") < first("descriptors") && first("descriptors") < first("commit"), "{log:?}");
    assert_eq!(rig.sink.descriptor_images, 1);
    assert_eq!((rig.claims.committed.len(), rig.claims.released.len()), (2, 0));
    assert!(rig.claims.committed.iter().all(|claim| claim.layout == claim.request.layout));
    assert!(rig.scratch.pins.is_empty());
}

#[test]
fn a_walk_that_samples_an_image_is_refused_where_nothing_claims_it() {
    // The unclaimed entry.
    let mut f = ClaimRig::new(true);
    let selected = f.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    let mut sink = VecSink::new();
    let outcome = record_prepared(&f.f.walk(), selected, WINDOW, Mode::CardRead, CAPS, &mut sink, &mut f.scratch,
        &mut f.upload, &mut f.counts, Price::new(false));
    assert_eq!(outcome, refused("image_claim_missing"));
    assert!(sink.ops.is_empty() && f.upload.stage_calls == 0);
    // The claimed entry with a claimer that has none.
    let selected = f.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    let outcome = record_prepared_claimed(&f.f.walk(), selected, WINDOW, Mode::CardRead, CAPS, &mut f.sink, &mut NoClaims,
        &mut f.scratch, &mut f.upload, &mut f.counts, Price::new(false));
    assert_eq!(outcome, refused("image_claim_missing"));
    f.assert_untouched();
    // Control: the same walk with no image in it records through the unclaimed entry.
    let selected = select(&f.f.walk(), &resolved_defaults(), WINDOW, Mode::CardRead, CAPS, &STORE, &Resources, None,
        &mut f.scratch, &mut Price::new(false), &mut None).unwrap();
    let outcome = record_prepared(&f.f.walk(), selected, WINDOW, Mode::CardRead, CAPS, &mut sink, &mut f.scratch,
        &mut f.upload, &mut f.counts, Price::new(false));
    assert_eq!(outcome, Outcome::Owned);
    assert!(!sink.ops.is_empty());
}

#[test]
fn a_claim_that_leaves_another_layout_than_the_descriptor_names_records_nothing() {
    let mut rig = ClaimRig::new(true);
    rig.claims.leave = Some(vk::ImageLayout::GENERAL);
    let selected = rig.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    assert_eq!(rig.record(selected), refused("image_layout_mismatch"));
    // The mismatched grant is given back, and nothing was recorded or staged.
    assert_eq!((rig.claims.claimed.len(), rig.claims.released.len(), rig.claims.committed.len()), (1, 1, 0));
    assert!(rig.sink.inner.ops.is_empty() && rig.upload.stage_calls == 0 && rig.scratch.pins.is_empty());
}

#[test]
fn a_refused_later_claim_gives_back_the_earlier_ones() {
    let mut rig = ClaimRig::new(true);
    rig.claims.deny_at = Some(1);
    let selected = rig.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    assert_eq!(rig.record(selected), refused("image_other_queue_uncovered"));
    assert_eq!((rig.claims.claimed.len(), rig.claims.released.len(), rig.claims.committed.len()), (1, 1, 0));
    assert!(rig.sink.inner.ops.is_empty() && rig.upload.stage_calls == 0 && rig.scratch.pins.is_empty());
    // Control: the same walk with no claim refused records and commits both.
    let mut control = ClaimRig::new(true);
    let selected = control.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    assert_eq!(control.record(selected), Outcome::Owned);
    assert_eq!((control.claims.released.len(), control.claims.committed.len()), (0, 2));
}

#[test]
fn a_refused_upload_gives_back_every_claim() {
    let mut rig = ClaimRig::new(true);
    rig.upload.refusal = Some(NotOwned::reason("defer_capacity"));
    let selected = rig.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    assert_eq!(rig.record(selected), refused("defer_capacity"));
    assert_eq!((rig.claims.claimed.len(), rig.claims.released.len(), rig.claims.committed.len()), (2, 2, 0));
    assert!(rig.sink.inner.ops.is_empty() && rig.scratch.pins.is_empty());
}

#[test]
fn a_barrier_inside_an_open_rendering_ends_it_first_and_the_walk_begins_again() {
    // No barrier needed: the open rendering is kept, and the walk only draws into it.
    let mut kept = ClaimRig::new(true);
    let selected = kept.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    kept.sink.inner.rendering = Some(selected.rendering);
    assert_eq!(kept.record(selected), Outcome::Owned);
    assert!(!kept.log().iter().any(|e| *e == "end_rendering" || *e == "begin"), "{:?}", kept.log());

    // A barrier: the rendering ends before the first claim, the claims record outside it, the walk begins its own.
    let mut moved = ClaimRig::new(true);
    moved.claims.barrier = true;
    let selected = moved.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    moved.sink.inner.rendering = Some(selected.rendering);
    assert_eq!(moved.record(selected), Outcome::Owned);
    let log = moved.log();
    let at = |name| log.iter().position(|e| *e == name).unwrap();
    assert!(at("end_rendering") < at("claim") && at("claim") < at("begin") && at("begin") < at("descriptors"), "{log:?}");

    // A sink that cannot end the rendering refuses the walk before anything is claimed.
    let mut stuck = ClaimRig::new(false);
    stuck.claims.barrier = true;
    let selected = stuck.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    stuck.sink.inner.rendering = Some(selected.rendering);
    stuck.sink.inner.ops.clear();
    assert_eq!(stuck.record(selected), refused("image_transition_in_rendering"));
    stuck.assert_untouched();

    // The walk could not begin again with other load/store operations: refused, still open.
    let mut cleared = ClaimRig::new(true);
    cleared.claims.barrier = true;
    let mut selected = cleared.selected(vec![image_run(&[sampled(0x7777_0001)])]);
    selected.rendering.load_store.load = vk::AttachmentLoadOp::CLEAR;
    cleared.sink.inner.rendering = Some(selected.rendering);
    assert_eq!(cleared.record(selected), refused("pass.attachments.load_store"));
    cleared.assert_untouched();
    assert!(cleared.sink.inner.rendering.is_some() && !cleared.log().contains(&"end_rendering"));
}

#[test]
fn one_view_in_two_layouts_or_too_many_views_are_refused_before_any_claim() {
    let mut rig = ClaimRig::new(true);
    let reading = sampled(0x7777_0001);
    let writing = ResolvedView { layout: vk::ImageLayout::GENERAL, ..reading };
    let selected = rig.selected(vec![image_run(&[reading, writing])]);
    assert_eq!(rig.record(selected), refused("image_layout_conflict"));
    assert!(rig.claims.looked.is_empty());
    rig.assert_untouched();
    // The same view named twice in one layout is one claim.
    let selected = rig.selected(vec![image_run(&[reading, reading])]);
    assert_eq!(rig.record(selected), Outcome::Owned);
    assert_eq!(rig.claims.claimed.len(), 2, "the view once, and the depth attachment");

    let mut full = ClaimRig::new(true);
    let runs = (0..3u64).map(|run| {
        let views: Vec<_> = (0..30u64).map(|i| sampled(0x7000_0000 + run * 100 + i)).collect();
        image_run(&views)
    }).collect();
    let selected = full.selected(runs);
    assert_eq!(full.record(selected), refused("image_claim_capacity"));
    assert!(full.claims.looked.is_empty());
    full.assert_untouched();
}
