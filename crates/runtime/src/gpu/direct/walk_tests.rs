use std::cell::Cell;
use std::sync::Barrier;

use ash::vk::{self, Handle};

use super::bindings::*;
use super::counts::{ThreadCounts, default_line, price_line};
use super::derive::{DerivedMember, Index, NativeKey};
use super::device::Capabilities;
use super::draw::Draw;
use super::emit::Command;
use super::record::*;
use super::record_tests::{Fixture, resolved_defaults, title};
use super::ring::{Upload, Uploaded, card_bytes, record_bytes};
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

const CAPS: Capabilities = Capabilities {
    geometry_shader: true,
    depth_bounds: true,
    depth_clamp: true,
    depth_clip: true,
    alpha_to_one: true,
    logic_op: true,
    max_indirect_count: 64,
    draw_indirect_first_instance: true,
    fill_mode_non_solid: true,
    wide_lines: true,
};
const WINDOW: Window = Window {
    flip: 25,
    priced: false,
    max_push: 32,
};

#[derive(Clone, Copy)]
struct Store {
    reads_draw_index: bool,
}

impl ProgramSource for Store {
    fn lookup(&self, key: NativeKey) -> Option<Program<'_>> {
        let vertex = StagePlan {
            dwords: 40,
            sgpr_pc: 0,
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
}

impl TestUpload {
    fn new(card_base: u64) -> Self {
        Self {
            stage_calls: 0,
            card_base,
            card: [0; 4096],
        }
    }
}

impl Upload for TestUpload {
    fn stage(&mut self, flip: u64, sgpr: &[u32], card: Option<&[DerivedMember]>) -> Result<Uploaded, NotOwned> {
        assert_eq!(flip, WINDOW.flip);
        assert_eq!(sgpr[0], 0x04030201);
        assert_eq!(&sgpr[32..36], &[10, 20, 30, 40]);
        self.stage_calls += 1;
        let mut out = Uploaded {
            sgpr: vk::Buffer::from_raw(3),
            sgpr_base: 128,
            sgpr_range: 65536,
            ..Uploaded::default()
        };
        if let Some(members) = card {
            assert!(card_bytes(members) <= self.card.len());
            for m in members {
                let offset = usize::from(m.bit) * RECORD_BYTES;
                self.card[offset..][..RECORD_BYTES].copy_from_slice(&record_bytes(m.words));
            }
            out.indirect = vk::Buffer::from_raw(9);
            out.indirect_base = self.card_base;
            out.copied_records = members.len() as u64;
            out.copy_bytes = out.copied_records * RECORD_BYTES as u64;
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
}

impl VecSink {
    fn new() -> Self {
        Self {
            ops: Vec::with_capacity(256),
            rendering: None,
            refusal: None,
        }
    }
}

impl Sink for VecSink {
    fn open_rendering(&self) -> Option<Rendering> {
        self.rendering
    }
    fn room(&self, ops: usize, words: usize) -> Result<(), NotOwned> {
        assert!(ops >= 72 && words >= 16);
        self.refusal.map_or(Ok(()), Err)
    }
    fn begin_rendering(&mut self, r: Rendering) {
        self.rendering = Some(r);
        self.ops.push(Op::Begin);
    }
    fn bind(&mut self, s: GraphicsShaders) {
        self.ops.push(Op::Bind(s.vertex.as_raw()));
    }
    fn state(&mut self, c: Command) {
        self.ops.push(match c {
            Command::Cull(_) => Op::Cull,
            Command::DepthBias(_) | Command::DepthBiasEnable(_) => Op::Bias,
            _ => Op::State,
        });
    }
    fn descriptors(&mut self, layout: vk::PipelineLayout, descriptors: &[Descriptor], uploaded: Uploaded) {
        assert_eq!(layout.as_raw(), 101);
        assert_eq!(uploaded.sgpr.as_raw(), 3);
        assert!(matches!(descriptors, [Descriptor::Sgpr(0), Descriptor::Buffer(1, _)]));
        self.ops.push(Op::Descriptors);
    }
    fn push_bases(&mut self, _: vk::PipelineLayout, bases: [u32; 2]) {
        self.ops.push(Op::Push(bases));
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
        self.ops.push(Op::Index);
    }
    fn draw(&mut self, draw: Draw) {
        self.ops.push(Op::Draw(draw));
    }
    fn invalidate_graphics_binds(&mut self) {
        self.ops.push(Op::Invalidate);
    }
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

#[test]
fn e1_twenty_card_reads_have_one_state_setup_and_one_upload() {
    let f = Fixture::new(20);
    let mut r = Recorder::new(200);
    assert_eq!(r.emit(&f, Mode::CardRead), Outcome::Owned);
    let line = r.counts.line("C", 1);
    assert!(line.contains("split_draws=20") && line.contains("state_calls_member=0 binds=1 push_desc=1"));
    assert!(line.ends_with("copy=ring copied_records=20 copy_bytes=400 draw_calls=20 dropped=0"));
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
    assert!(r.counts.line("C", 1).contains("rendering_begun=1 rendering_reused=1"));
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
fn e3_runs_stop_at_a_hole_run_boundary_or_draw_index_consumer() {
    let mut f = Fixture::new(5);
    for (member, bit) in f.members.iter_mut().zip([0u16, 1, 3, 4, 5]) {
        member.bit = bit;
        member.offset = title(u32::from(bit) * 20);
    }
    next_run(&mut f, 4, false);
    for base in [200, 400] {
        let mut r = Recorder::new(base);
        assert_eq!(r.emit(&f, Mode::Runs), Outcome::Owned);
        let draws: Vec<_> = r
            .sink
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::Draw(Draw::Indirect { offset, count, .. }) => Some((*offset - base, *count)),
                _ => None,
            })
            .collect();
        assert_eq!(draws, [(0, 2), (60, 2), (100, 1)]);
        assert_eq!(r.sink.ops.iter().filter(|op| **op == Op::Descriptors).count(), 2);
        assert!(r.sink.ops.contains(&Op::Push([32, 0])) && r.sink.ops.contains(&Op::Push([72, 0])));
    }
    let mut r = Recorder::new(200);
    let store = Store { reads_draw_index: true };
    assert_eq!(r.emit_with(&f, Mode::Runs, &store, WINDOW), Outcome::Owned);
    assert!(r.counts.line("C", 1).contains("draw_calls=5"));
}

#[test]
fn e4_family_guard_precedes_every_lookup_upload_and_count() {
    struct Unreachable;
    impl ProgramSource for Unreachable {
        fn lookup(&self, _: NativeKey) -> Option<Program<'_>> {
            panic!("store touched before family")
        }
    }
    impl ResourceResolver for Unreachable {
        fn attachment(&self, _: View) -> Option<ResolvedView> {
            panic!("resolver touched before family")
        }
    }
    impl Upload for Unreachable {
        fn stage(&mut self, _: u64, _: &[u32], _: Option<&[DerivedMember]>) -> Result<Uploaded, NotOwned> {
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
        ALLOCATIONS.with(|n| n.set(Some(0)));
        let result = r.emit(&f, mode);
        let n = ALLOCATIONS.with(|n| n.replace(None));
        assert_eq!(result, Outcome::Owned);
        assert_eq!(n, Some(0));
    }
}

#[test]
fn e6_sink_order_is_bind_state_descriptors_bases_index_draw() {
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
            .line("C", 1)
            .contains("unheld=0 foreign_shader=0 store_miss=0 copy=none")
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
fn e8_nine_recorders_share_one_immutable_store_and_merge_totals() {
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
    assert!(
        all.line("C", 1)
            .contains("copy=ring copied_records=100 copy_bytes=2000 draw_calls=180")
    );
    let price = price_line("C", &recs, 1, 10_000_000);
    assert!(price.starts_with("NPASS C2_PRICE label=C draws=180 derive_ns=") && price.ends_with(" threads=9"));
}

#[test]
fn source_report_distinguishes_console_game_host_and_unreadable() {
    assert_eq!(
        default_line(DEFAULTS[0]),
        "NPASS C2_DEFAULT field=pipeline.primitive_restart class=unreadable source=\"class_d_awaiting_split\""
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
