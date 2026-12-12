use super::*;
use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
use rdna::Inst;
use rdna::analysis::{self, Plan, ResKind};
use rdna::tables::{DS, MIMG, MUBUF, SMEM, Table};
use rdna::translate::{
    FORMAT_NATIVE, FORMAT_RT, ImageDim, NumClass, PsInput, ResSpec, SampleMode, SgFrame, Spec,
    Stage,
    what_if::{MemoryPoint, translate_for_replay, translate_memory_observed},
};

const CROSSWALK: &str =
    include_str!("../../gpu/native_frame/issue/allwhy/catalogue/wiftrans.seal.tsv");
const END: u32 = 0xbf81_0000;
const PREFIX: &str = "translate.memory.";

pub(super) struct Fixtures {
    pub(super) batch: WitnessBatch,
    pub(super) expected: Vec<Input>,
    pub(super) domains: Vec<DomainProof<'static>>,
    entries: Vec<Entry<'static>>,
}

struct Program {
    code: Vec<Inst>,
    plan: Plan,
    spec: Spec,
}

impl Program {
    fn new(words: &[u32], spec: Spec) -> Self {
        Self::with_resources(words, spec, 0, ImageDim::D2, NumClass::Float)
    }

    fn with_resources(
        words: &[u32],
        mut spec: Spec,
        format: u8,
        dim: ImageDim,
        class: NumClass,
    ) -> Self {
        let code = rdna::decode_program(words).expect("decode memory fixture");
        let plan = analysis::analyze_opts(&code, spec.user_sgprs, spec.user_base, false);
        spec.resources = plan
            .resources
            .iter()
            .map(|resource| match resource.kind {
                ResKind::Buffer => ResSpec::Buffer {
                    format,
                    dst_sel: 0xfac,
                },
                ResKind::Image | ResKind::ImageTable => ResSpec::Image {
                    dim,
                    class,
                    depth: false,
                },
                ResKind::Sampler => ResSpec::Sampler,
                _ => ResSpec::Global,
            })
            .collect();
        Self { code, plan, spec }
    }
}

fn spec(stage: Stage) -> Spec {
    let mut spec = common_spec_of(&DeviceFacts::default(), stage);
    spec.user_sgprs = 16;
    spec.wave64 = true;
    spec.cs_local_size = [64, 1, 1];
    spec.mip_views = true;
    spec
}

fn opcode(table: Table, name: &str) -> u32 {
    u32::from(
        table
            .iter()
            .find(|(_, aliases)| aliases.split('/').next() == Some(name))
            .unwrap_or_else(|| panic!("unknown fixture opcode {name}"))
            .0,
    )
}

fn smem(name: &str) -> [u32; 3] {
    [
        0xf400_0000 | opcode(SMEM, name) << 18,
        u32::from(rdna::OP_NULL) << 25,
        END,
    ]
}

fn mubuf(name: &str) -> [u32; 3] {
    [
        0xe000_2000 | opcode(MUBUF, name) << 18,
        8 << 8 | 128 << 24,
        END,
    ]
}

fn mimg(name: &str, dim: u32) -> [u32; 3] {
    let op = opcode(MIMG, name);
    [
        0xf000_0000 | (op & 127) << 18 | op >> 7 | 1 << 8 | dim << 3,
        8 | 4 << 8 | 2 << 21,
        END,
    ]
}

fn ds(name: &str, gds: bool, offset1: u32) -> [u32; 3] {
    [
        0xd800_0000 | opcode(DS, name) << 18 | u32::from(gds) << 17 | offset1 << 8,
        5 << 24 | 4 << 8,
        END,
    ]
}

/// Class labels come from the operand enumeration. The fixture never assigns
/// a case to a class by looking at a witness or at the translation result.
impl Fixtures {
    fn new() -> Self {
        Self {
            batch: WitnessBatch::default(),
            expected: Vec::new(),
            domains: Vec::new(),
            entries: rdna::seal::registry::parse("wiftrans", CROSSWALK).unwrap(),
        }
    }

    fn observe(
        &mut self,
        name: &str,
        class: &'static str,
        program: &Program,
        premise: &'static str,
        compare_off: bool,
    ) {
        self.observe_at(name, class, program, premise, compare_off, None);
    }

    fn observe_at(
        &mut self,
        name: &str,
        class: &'static str,
        program: &Program,
        premise: &'static str,
        compare_off: bool,
        point: Option<MemoryPoint>,
    ) {
        let predicate = format!("{PREFIX}{name}");
        let mut inputs = self
            .entries
            .iter()
            .filter(|entry| entry.binding.predicate == predicate && entry.class == class)
            .map(|entry| Input {
                row: entry.row,
                scenario: entry.scenario,
                class,
                occurrence: Occurrence {
                    command: 0,
                    version: 1,
                    generation: 1,
                },
                run: Run::Fixture,
                provenance: match entry.kind {
                    InputKind::Varied => Provenance::Varied {
                        domain: entry.source,
                        representative: class,
                        preserved: premise,
                    },
                    InputKind::Premise => Provenance::Premise {
                        missing: premise,
                        preserved: "decoded instruction and unmodified emitter build order",
                    },
                    _ => panic!("unexpected memory fixture input kind"),
                },
                device_offer: 32,
                specialization: "fixture shader and typed RDNA Spec, exact32 subgroup",
            })
            .collect::<Vec<_>>();
        assert!(
            !inputs.is_empty(),
            "unregistered memory fixture {predicate} {class}"
        );
        let mut compared = false;
        for input in &mut inputs {
            input.occurrence.command = self.expected.len() as u64 + 1;
            let found = translate_memory_observed(
                &program.code,
                &program.plan,
                &program.spec,
                SgFrame::Exact32,
                32,
                false,
                &mut self.batch,
                |id, actual| {
                    let selected = point.map_or_else(
                        || {
                            actual.pc.is_none_or(|pc| pc == 0)
                                && actual.component.is_none()
                                && actual.variant.is_none()
                        },
                        |point| actual == point,
                    );
                    (id == predicate && selected).then(|| input.clone())
                },
            );
            if compare_off && !compared {
                compared = true;
                let off = translate_for_replay(
                    &program.code,
                    &program.plan,
                    &program.spec,
                    SgFrame::Exact32,
                    32,
                    false,
                );
                assert_eq!(
                    found.as_ref().err(),
                    off.as_ref().err(),
                    "{predicate}: {class}"
                );
                if let (Ok(found), Ok(off)) = (&found, &off) {
                    assert_eq!(found.spirv, off.spirv, "{predicate}: {class}");
                    assert_eq!(found.warnings, off.warnings, "{predicate}: {class}");
                }
            }
        }
        self.expected.extend(inputs);
    }

    fn workgroup_domain(&mut self) {
        static CASES: &[(&str, &str)] =
            &[("builder-premise", "batch"), ("builder-premise", "builtin")];
        const PREMISES: &str = "compute stage reached WorkgroupId selection after prelude";
        let entry = self
            .entries
            .iter()
            .find(|entry| {
                entry.binding.predicate == "translate.memory.workgroup" && entry.class == "builtin"
            })
            .unwrap();
        self.domains.push(DomainProof {
            row: entry.row,
            direction: Direction::PassesForAll,
            predicate: entry.binding.predicate,
            branch: entry.binding.branch,
            source: entry.source,
            premises: PREMISES,
            classes: CASES,
            exclusion: "stage_inputs creates WorkgroupId exactly when batch_wg is absent, \
                        before selecting batch_wg or WorkgroupId",
            test: entry.proof,
            executable: memory_workgroup_domain,
            earlier_stop: None,
            stop_inputs: &[],
        });
    }
}

fn memory_workgroup_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    // The exhaustive choice is whether the prelude already supplied the
    // workgroup tuple. With a tuple, the builtin is skipped. With no tuple
    // the builder creates the builtin before reaching the consumer.
    if premises != "compute stage reached WorkgroupId selection after prelude" {
        return false;
    }
    let reached = [false, true].map(|batched| {
        let mut spec = spec(Stage::Compute);
        spec.batched = batched;
        let program = Program::new(&[END], spec);
        let entries = vec![("builder-premise", if batched { "batch" } else { "builtin" })];
        let mut fixtures = Fixtures {
            batch: WitnessBatch::default(),
            expected: Vec::new(),
            domains: Vec::new(),
            entries: rdna::seal::registry::parse("wiftrans", CROSSWALK).unwrap(),
        };
        fixtures.observe(
            "workgroup",
            entries[0].1,
            &program,
            "workgroup layout",
            false,
        );
        let mut events = fixtures.batch.events();
        let branch = if batched {
            "translate.memory.workgroup.batch"
        } else {
            "translate.memory.workgroup.builtin"
        };
        (events
            .next()
            .is_some_and(|(event, _, _)| event.branch() == branch)
            && events.next().is_none())
        .then_some(entries[0])
    });
    reached
        .into_iter()
        .collect::<Option<BTreeSet<_>>>()
        .is_some_and(|reached| {
            reached.len() == classes.len() && classes.iter().all(|class| reached.contains(class))
        })
}

fn accepted(yes: bool) -> &'static str {
    if yes { "accepted" } else { "refused" }
}

fn present(yes: bool) -> &'static str {
    if yes { "present" } else { "absent" }
}

fn stage_cases(f: &mut Fixtures) {
    for batched in [false, true] {
        let mut compute = spec(Stage::Compute);
        compute.batched = batched;
        f.observe(
            "workgroup",
            if batched { "batch" } else { "builtin" },
            &Program::new(&[END], compute),
            "batch workgroup interface",
            true,
        );
    }
    f.workgroup_domain();
    // COMPUTE_PGM_RSRC2.LDS_SIZE is nine bits in 128-dword units. Zero
    // skips the declaration; 1–128 (up to 64 kB, ISA 2.3.1) are in the translator limit.
    for size in 1..512 {
        let mut compute = spec(Stage::Compute);
        compute.cs_rsrc2 = size << 15;
        f.observe(
            "lds_limit",
            accepted(size <= 128),
            &Program::new(&[END], compute),
            "LDS_SIZE; TG_SIZE_EN clear and one 64-thread group",
            size == 128 || size == 129,
        );
    }
    for mode in [SampleMode::Single, SampleMode::PerSample] {
        // Multi is handled by the earlier SampleMask built-in. Set bit 14
        // in both remaining classes to reach the same coverage decision.
        let mut pixel = spec(Stage::Fragment);
        pixel.sample_mode = mode;
        pixel.ps_input_addr = 1 << 14;
        f.observe(
            "coverage",
            accepted(mode == SampleMode::Single),
            &Program::new(&[END], pixel),
            "SPI_PS_INPUT_ADDR.SAMPLE_COVERAGE has no multisample SampleMask input",
            true,
        );
    }
    for (wave64, width) in [(false, 32), (true, 64)] {
        for group in [1, width, 32 * width, 32 * width + 1] {
            let mut compute = spec(Stage::Compute);
            compute.wave64 = wave64;
            compute.cs_local_size = [group, 1, 1];
            compute.cs_rsrc2 = 1 << 10;
            f.observe(
                "wave_count",
                accepted(group <= 32 * width),
                &Program::new(&[END], compute),
                "TG_SIZE_EN set; threshold is 32 times the guest wave width",
                true,
            );
        }
    }
}

fn buffer_cases(f: &mut Fixtures) {
    for (names, row) in [
        (
            &["s_dcache_inv", "s_memtime", "s_store_dword"][..],
            "smem_form",
        ),
        (
            &["buffer_load_format_x", "buffer_load_format_d16_x"][..],
            "buffer_load_d16",
        ),
        (
            &["buffer_store_format_x", "buffer_store_format_d16_x"][..],
            "buffer_store_d16",
        ),
        (
            &["buffer_atomic_add", "buffer_atomic_inc"][..],
            "buffer_atomic",
        ),
    ] {
        for (index, name) in names.iter().enumerate() {
            let words = if row == "smem_form" {
                smem(name)
            } else {
                mubuf(name)
            };
            let class = if row == "smem_form" {
                ["cache-or-probe", "timer-or-wave", "unsupported"][index]
            } else {
                accepted(index == 0)
            };
            let program = Program::with_resources(
                &words,
                spec(Stage::Compute),
                22,
                ImageDim::D2,
                NumClass::Float,
            );
            f.observe(
                row,
                class,
                &program,
                "decoded opcode with fixed register and address operands",
                true,
            );
        }
    }
    for bits in 0..4 {
        let mut words = mubuf("buffer_load_dword");
        words[0] |= (bits & 1) << 16;
        words[1] |= (bits >> 1) << 23;
        f.observe(
            "buffer_flags",
            accepted(bits == 0),
            &Program::new(&words, spec(Stage::Compute)),
            "MUBUF LDS and TFE bit pair, with one resolved buffer",
            true,
        );
    }
    for (row, name) in [
        ("smem_resource", "s_buffer_load_dword"),
        ("buffer_resource", "buffer_load_dword"),
    ] {
        let words = if row == "smem_resource" {
            smem(name)
        } else {
            mubuf(name)
        };
        let mut program = Program::new(&words, spec(Stage::Compute));
        f.observe(
            row,
            "present",
            &program,
            "native resource analysis supplied the binding",
            false,
        );
        program.plan.inst_res.clear();
        f.observe(
            row,
            "absent",
            &program,
            "decoded instruction has no resolved per-PC resource",
            true,
        );
    }
    let words = [0xdc30_800c, 0x0130_0001, END];
    let mut program = Program::new(&words, spec(Stage::Compute));
    f.observe(
        "global_resource",
        "present",
        &program,
        "global base resolved by analysis",
        true,
    );
    program.plan.inst_res.clear();
    f.observe(
        "global_resource",
        "absent",
        &program,
        "global base has no per-PC resource",
        true,
    );

    for (row, name) in [
        ("load_format", "buffer_load_format_x"),
        ("store_format", "buffer_store_format_x"),
    ] {
        // GFX10_FORMAT is seven bits in V#. The local RDNA format table
        // supplies the independent domain oracle, including FORMAT_INVALID.
        for format in 0..128 {
            let program = Program::with_resources(
                &mubuf(name),
                spec(Stage::Compute),
                format,
                ImageDim::D2,
                NumClass::Float,
            );
            let known =
                rdna::format::gfx10(format.into()).is_some_and(|f| !f.block && f.components() > 0);
            let class = if row == "store_format" {
                present(known)
            } else if known {
                "defined"
            } else if format == 0 {
                "invalid"
            } else {
                "unsupported"
            };
            f.observe(
                row,
                class,
                &program,
                "GFX10_FORMAT with fixed MUBUF opcode and descriptor swizzle",
                format == 22,
            );
        }
    }
    for (row, name) in [
        ("rt_load", "buffer_load_format_x"),
        ("rt_store", "buffer_store_format_x"),
    ] {
        let program = Program::with_resources(
            &mubuf(name),
            spec(Stage::Compute),
            FORMAT_RT,
            ImageDim::D2,
            NumClass::Float,
        );
        f.observe(
            row,
            "present",
            &program,
            "V# and format table built by the translator",
            false,
        );
    }
    let mut compute = spec(Stage::Compute);
    compute.bindless = true;
    compute.addresses = true;
    let program = Program::with_resources(
        &mubuf("buffer_load_format_x"),
        compute,
        FORMAT_NATIVE,
        ImageDim::D2,
        NumClass::Float,
    );
    for row in ["raw_plan", "raw_load_fn", "texel_plan"] {
        f.observe(
            row,
            "present",
            &program,
            "native formatted plan and module declaration",
            false,
        );
    }
}

fn image_cases(f: &mut Fixtures) {
    for name in [
        "image_sample",
        "image_load",
        "image_load_mip",
        "image_store",
        "image_store_mip",
    ] {
        for bits in 0..4 {
            let mut words = mimg(name, 1);
            words[1] |= bits << 30;
            let class = accepted(name != "image_sample" || bits == 0);
            f.observe(
                "image_packed",
                class,
                &Program::new(&words, spec(Stage::Compute)),
                "A16 and D16 varied with the MIMG operation fixed in each legal family",
                bits == 0,
            );
        }
    }
    let mut program = Program::new(&mimg("image_load", 1), spec(Stage::Compute));
    f.observe(
        "image_resource",
        "present",
        &program,
        "decoded MIMG and its analyzed T#",
        true,
    );
    program.plan.inst_res.clear();
    f.observe(
        "image_resource",
        "absent",
        &program,
        "MIMG has no per-PC binding",
        true,
    );

    for mips in [false, true] {
        let mut compute = spec(Stage::Compute);
        compute.mip_views = mips;
        let program = Program::new(&mimg("image_store_mip", 1), compute);
        f.observe(
            "image_mip",
            accepted(mips),
            &program,
            "storage image's declared mip views",
            true,
        );
    }
    for written in [false, true] {
        let mut program = Program::new(&mimg("image_store", 1), spec(Stage::Compute));
        for resource in &mut program.plan.resources {
            resource.written = written;
        }
        f.observe(
            "image_write",
            accepted(written),
            &program,
            "storage image declaration",
            true,
        );
    }
    for class in [NumClass::Uint, NumClass::Sint, NumClass::Float] {
        let program = Program::with_resources(
            &mimg("image_atomic_add", 1),
            spec(Stage::Compute),
            0,
            ImageDim::D2,
            class,
        );
        f.observe(
            "image_atomic_view",
            present(class != NumClass::Float),
            &program,
            "integer image type for MIMG atomics, with a non-mipped storage view",
            true,
        );
    }
    for (name, accepted_form) in [("image_atomic_add", true), ("image_atomic_inc", false)] {
        let program = Program::with_resources(
            &mimg(name, 1),
            spec(Stage::Compute),
            0,
            ImageDim::D2,
            NumClass::Uint,
        );
        f.observe(
            "image_atomic_form",
            accepted(accepted_form),
            &program,
            "integer storage and otherwise unchanged image atomic operand fields",
            true,
        );
    }
    for stage in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
        let program = Program::new(&mimg("image_get_lod", 1), spec(stage));
        f.observe(
            "query_stage",
            accepted(stage == Stage::Fragment),
            &program,
            "query stage input",
            true,
        );
    }
    for supplied in [false, true] {
        let mut program = Program::new(&mimg("image_sample", 1), spec(Stage::Compute));
        if !supplied {
            for (_, sampler) in program.plan.inst_res.values_mut() {
                *sampler = None;
            }
        }
        f.observe(
            "sampler",
            present(supplied),
            &program,
            "MIMG needs a sampler binding",
            true,
        );
    }
}

fn data_share_cases(f: &mut Fixtures) {
    let mut compute = spec(Stage::Compute);
    compute.cs_rsrc2 = 1 << 15;
    for (name, gds, row, class) in [
        ("ds_write_b32", true, "gds_barrier", "accepted"),
        ("ds_gws_barrier", true, "gds_barrier", "refused"),
        ("ds_write_b32", true, "gds_ordered", "accepted"),
        ("ds_ordered_count", true, "gds_ordered", "refused"),
        ("ds_add_u32", true, "gds_atomic", "present"),
        ("ds_inc_u32", true, "gds_atomic", "absent"),
        ("ds_add_u32", false, "ds_atomic", "present"),
        ("ds_inc_u32", false, "ds_atomic", "absent"),
        ("ds_add_u32", false, "ds_lds", "present"),
        ("ds_bpermute_b32", false, "ds_forward", "accepted"),
        ("ds_permute_b32", false, "ds_forward", "refused"),
    ] {
        f.observe(
            row,
            class,
            &Program::new(&ds(name, gds, 0), compute.clone()),
            "decoded DS opcode class and fixed target memory selection",
            true,
        );
    }
    f.observe(
        "ds_lds",
        "absent",
        &Program::new(&ds("ds_add_u32", false, 0), spec(Stage::Compute)),
        "zero LDS_SIZE, no Workgroup array",
        true,
    );
    compute.lane_identity = true;
    for offset in 0..256 {
        f.observe(
            "ds_offset",
            accepted(offset == 0),
            &Program::new(&ds("ds_bpermute_b32", false, offset), compute.clone()),
            "OFFSET1 byte with a fixed bpermute opcode and exact lane identity",
            offset <= 1,
        );
    }
}

fn remaining_stage_cases(f: &mut Fixtures) {
    for selected in [false, true] {
        let mut compute = spec(Stage::Compute);
        compute.cs_rsrc2 = 1 << 10;
        compute.sg_waves = selected;
        let words = [0x7d84_0300, 0xbe82_106a, END]; // A compare mask consumed as a value.
        f.observe(
            "subgroup_waves",
            accepted(!selected),
            &Program::new(&words, compute),
            "wave64 one-group mask consumer with TG_SIZE_EN",
            true,
        );
    }
    // v_interp_mov_f32 to v5 (not to v0, the I VGPR the p1 step reads: a written VSRC is the program's own value, `psinput::interp_pairs`), then p1.
    let words = [0xc816_0002, 0xc800_0000, END];
    for geometry in [false, true] {
        let mut pixel = spec(Stage::Fragment);
        pixel.bary_gs = geometry;
        pixel.barycentric = !geometry;
        pixel.ps_inputs = vec![PsInput {
            param: 0,
            flat: false,
            default: None,
        }];
        let program = Program::new(&words, pixel);
        let class = if geometry { "geometry" } else { "fragment" };
        for row in ["interp_layout", "interp_load"] {
            f.observe(row, class, &program, "vertex interpolation interface", true);
        }
        f.observe_at(
            "barycentric",
            "present",
            &program,
            "vertex-interpolation barycentric input",
            true,
            Some(MemoryPoint {
                pc: Some(4),
                component: None,
                variant: None,
            }),
        );
    }
}

fn buffer_selectors(f: &mut Fixtures) {
    for resolved in [false, true] {
        let mut program = Program::new(&smem("s_load_dword"), spec(Stage::Compute));
        if !resolved {
            program.plan.inst_load.clear();
        }
        f.observe(
            "smem_address",
            present(resolved),
            &program,
            "scalar address analysis supplies or declines the byte offset",
            true,
        );
    }

    // Keep the opcode width independent of the native selection. This also
    // exercises narrow/half and vector widths other than the one-dword case.
    for width in ["dword", "dwordx2", "dwordx3", "dwordx4"] {
        for (row, prefix) in [
            ("buffer_load", "buffer_load"),
            ("buffer_store", "buffer_store"),
        ] {
            let words = mubuf(&format!("{prefix}_{width}"));
            f.observe(
                row,
                width,
                &Program::new(&words, spec(Stage::Compute)),
                "MUBUF dword count",
                true,
            );
        }
    }
    for (name, row, class) in [
        ("buffer_load_ubyte", "buffer_load", "narrow"),
        ("buffer_load_ubyte_d16", "buffer_load", "half"),
        ("buffer_store_byte", "buffer_store", "narrow"),
        ("buffer_load_format_x", "buffer_form", "format-load"),
        ("buffer_store_format_x", "buffer_form", "format-store"),
        ("buffer_load_dword", "buffer_form", "load"),
        ("buffer_store_dword", "buffer_form", "store"),
        ("buffer_atomic_add", "buffer_form", "atomic"),
    ] {
        f.observe(
            row,
            class,
            &Program::new(&mubuf(name), spec(Stage::Compute)),
            "MUBUF opcode class",
            true,
        );
    }

    for format in 0..128 {
        let Some(format_info) = rdna::format::gfx10(format.into()) else {
            continue;
        };
        if format_info.block || format_info.num != rdna::format::Num::Float {
            continue;
        }
        for (row, name) in [
            ("float_load", "buffer_load_format_xyzw"),
            ("float_store", "buffer_store_format_xyzw"),
        ] {
            let program = Program::with_resources(
                &mubuf(name),
                spec(Stage::Compute),
                format,
                ImageDim::D2,
                NumClass::Float,
            );
            for (component, &width) in format_info.bits.iter().enumerate() {
                if width == 0 {
                    continue;
                }
                let class = match width {
                    10 if row == "float_load" => "width-10",
                    11 if row == "float_load" => "width-11",
                    16 => "width-16",
                    32 => "width-32",
                    _ => "unsupported-width",
                };
                f.observe_at(
                    row,
                    class,
                    &program,
                    "native GFX10_FORMAT floating-point component",
                    component == 0,
                    Some(MemoryPoint {
                        pc: Some(0),
                        component: Some(component as u8),
                        variant: None,
                    }),
                );
            }
        }
    }

    let mut compute = spec(Stage::Compute);
    compute.addresses = true;
    compute.bindless = true;
    let program = Program::new(&mubuf("buffer_load_dword"), compute);
    for row in ["swz_kind", "swz_range"] {
        f.observe(
            row,
            "present",
            &program,
            "address-entry metadata preloaded by translator",
            true,
        );
    }
    let program = Program::with_resources(
        &vtx_fetch("buffer_load_format_xyzw"),
        spec(Stage::Vertex),
        FORMAT_NATIVE,
        ImageDim::D2,
        NumClass::Float,
    );
    f.observe(
        "attr_var",
        "accepted",
        &program,
        "vertex input declaration from the native plan",
        true,
    );
    f.observe(
        "attr_plan",
        "present",
        &program,
        "native vertex-input plan",
        true,
    );
}

fn sampler_selectors(f: &mut Fixtures) {
    for (dim, rdim) in [(1, ImageDim::D2), (2, ImageDim::D3), (3, ImageDim::Cube)] {
        for (row, name) in [
            ("color_compare", "image_sample_c_l"),
            ("sample_offset", "image_sample_l_o"),
            ("gather_offset", "image_gather4_o"),
        ] {
            let program = Program::with_resources(
                &mimg(name, dim),
                spec(Stage::Fragment),
                0,
                rdim,
                NumClass::Float,
            );
            f.observe(
                row,
                accepted(dim == 1),
                &program,
                "MIMG opcode and sampled descriptor dimension",
                true,
            );
        }
    }
    for dim in [1, 3] {
        let program = Program::with_resources(
            &mimg("image_sample_l", dim),
            spec(Stage::Fragment),
            0,
            ImageDim::Cube,
            NumClass::Float,
        );
        f.observe(
            "cube_dimension",
            accepted(dim == 3),
            &program,
            "cube resource, MIMG DIM of 2D or cube",
            true,
        );
    }
    for (name, class) in [
        ("image_sample_l", "accepted"),
        ("image_sample_d", "refused"),
    ] {
        let program = Program::with_resources(
            &mimg(name, 3),
            spec(Stage::Compute),
            0,
            ImageDim::Cube,
            NumClass::Float,
        );
        f.observe(
            "cube_grad",
            class,
            &program,
            "explicit cube sample with and without derivatives",
            true,
        );
    }
    for (name, class) in [("image_sample", "accepted"), ("image_sample_cl", "refused")] {
        let program = Program::new(&mimg(name, 1), spec(Stage::Fragment));
        f.observe(
            "min_lod",
            class,
            &program,
            "MIMG selects the min-LOD clamp without an explicit LOD",
            true,
        );
    }
    for (name, class) in [
        ("image_load", "load"),
        ("image_store", "store"),
        ("image_atomic_add", "atomic"),
        ("image_get_resinfo", "info"),
        ("image_sample", "sample"),
        ("image_load_pck", "unsupported"),
    ] {
        f.observe(
            "image_form",
            class,
            &Program::new(&mimg(name, 1), spec(Stage::Compute)),
            "MIMG memory opcode with a native analyzed resource",
            true,
        );
    }
}

fn ds_forms(f: &mut Fixtures) {
    let mut compute = spec(Stage::Compute);
    compute.cs_rsrc2 = 1 << 15;
    for (name, class) in [
        ("ds_write_b32", "write"),
        ("ds_write2_b32", "write-pair"),
        ("ds_write_b8", "write-narrow"),
        ("ds_read_b32", "read"),
        ("ds_read2_b32", "read-pair"),
        ("ds_read_u8", "read-narrow"),
        ("ds_add_u32", "atomic"),
        ("ds_add_f32", "unsupported"),
    ] {
        let program = Program::new(&ds(name, false, 0), compute.clone());
        f.observe(
            "ds_form",
            class,
            &program,
            "DS opcode with LDS declaration",
            true,
        );
    }
}

const PREMISE_ACCEPTED: &[(&str, &str)] = &[("builder-premise", "accepted")];
const FIELD_ACCEPTED: &[(&str, &str)] = &[("field-domain", "accepted")];
const PREMISE_PRESENT: &[(&str, &str)] = &[("builder-premise", "present")];
const FLOAT_WIDTHS: &[(&str, &str)] = &[
    ("field-domain", "width-10"),
    ("field-domain", "width-11"),
    ("field-domain", "width-16"),
    ("field-domain", "width-32"),
];
const EXPORT_CLASSES: &[(&str, &str)] = &[
    ("field-domain", "color"),
    ("field-domain", "depth"),
    ("field-domain", "nodata"),
    ("field-domain", "position"),
    ("field-domain", "additionalposition"),
    ("field-domain", "parameter"),
];

impl Fixtures {
    fn pass_only(
        &mut self,
        name: &str,
        classes: &'static [(&'static str, &'static str)],
        premises: &'static str,
        exclusion: &'static str,
        executable: fn(&[(&str, &str)], &str) -> bool,
    ) {
        let predicate = format!("{PREFIX}{name}");
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.binding.predicate == predicate)
            .unwrap();
        self.domains.push(DomainProof {
            row: entry.row,
            direction: Direction::PassesForAll,
            predicate: entry.binding.predicate,
            branch: entry.binding.branch,
            source: entry.source,
            premises,
            classes,
            exclusion,
            test: entry.proof,
            executable,
            earlier_stop: None,
            stop_inputs: &[],
        });
    }
}

const FORMAT_LOAD_PREMISES: &str =
    "formatted buffer load with a seven-bit FORMAT and Float number class";
fn memory_float_load_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    // AMD RDNA2 ISA Table 37 and §13.6.1 both supply seven format bits.
    // Raw/native and run-time format routes use separate conversion functions.
    if classes != FLOAT_WIDTHS || premises != FORMAT_LOAD_PREMISES {
        return false;
    }
    let widths: BTreeSet<_> = (0..128)
        .filter_map(rdna::format::gfx10)
        .filter(|format| !format.block && format.num == rdna::format::Num::Float)
        .flat_map(|format| format.bits.into_iter().filter(|&width| width != 0))
        .collect();
    widths == [10, 11, 16, 32].into_iter().collect()
}

const RT_FORMAT_PREMISES: &str = "FORMAT_RT fetched by buffer_tail after successful module prelude";
fn memory_rt_format_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != PREMISE_PRESENT || premises != RT_FORMAT_PREMISES {
        return false;
    }
    // FORMAT_RT is a translator specialization, outside both hardware
    // format fields. Entry sets the table for that specialization and
    // buffer_tail reads V# word 3 before either runtime-format access.
    for (name, opcode) in [
        ("rt_load", "buffer_load_format_x"),
        ("rt_store", "buffer_store_format_x"),
    ] {
        let program = Program::with_resources(
            &mubuf(opcode),
            spec(Stage::Compute),
            FORMAT_RT,
            ImageDim::D2,
            NumClass::Float,
        );
        let mut f = Fixtures::new();
        f.observe(name, "present", &program, "FORMAT_RT specialization", false);
        if !f
            .batch
            .events()
            .any(|(event, _, _)| event.outcome() == Outcome::Pass)
        {
            return false;
        }
    }
    u32::from(FORMAT_RT) >= 128
}

const GDS_PREMISES: &str = "decoded GDS instruction passed the descriptor layout guard";
fn memory_gds_binding_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != PREMISE_PRESENT || premises != GDS_PREMISES {
        return false;
    }
    // translate_inner either declares GDS or stops at fixed_inputs;
    // neither resource allocation nor wiftrans can bypass that check.
    for bindless in [false, true] {
        let mut compute = spec(Stage::Compute);
        compute.bindless = bindless;
        let program = Program::new(&ds("ds_write_b32", true, 0), compute);
        let mut f = Fixtures::new();
        f.observe(
            "gds_binding",
            "present",
            &program,
            "GDS descriptor layout",
            false,
        );
        if bindless {
            let result = translate_for_replay(
                &program.code,
                &program.plan,
                &program.spec,
                SgFrame::Exact32,
                32,
                false,
            );
            if result.err().as_deref() != Some("layout_fixed_unsupported:gds")
                || f.batch.events().next().is_some()
            {
                return false;
            }
        } else if !f
            .batch
            .events()
            .any(|(event, _, _)| event.outcome() == Outcome::Pass)
        {
            return false;
        }
    }
    true
}

fn exp(target: u32, mask: u32, compressed: bool) -> [u32; 3] {
    [
        0xf800_0800 | target << 4 | mask | (u32::from(compressed) << 10),
        0x0302_0100,
        END,
    ]
}

fn exp_program(target: u32, mask: u32, compressed: bool) -> Program {
    let stage = if target < 12 {
        Stage::Fragment
    } else {
        Stage::Vertex
    };
    let mut spec = spec(stage);
    spec.mrt[0].export_format = 4;
    Program::new(&exp(target, mask, compressed), spec)
}

fn export_class(target: u32) -> Option<&'static str> {
    // AMD RDNA2 ISA Tables 56 and 106. Color, Z, NULL, position,
    // primitive, and parameter comprise all defined EXP target ranges.
    Some(match target {
        0..=7 => "color",
        8 => "depth",
        9 | 20 => "nodata",
        12 => "position",
        13..=16 => "additionalposition",
        32..=63 => "parameter",
        _ => return None,
    })
}

const EXP_PREMISES: &str = "EXP reached memory lowering after strict EXP fields admission";
fn memory_export_target_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != EXPORT_CLASSES || premises != EXP_PREMISES {
        return false;
    }
    let mut seen = BTreeSet::new();
    for target in 0..64 {
        let program = exp_program(target, 15, false);
        if let Some(class) = export_class(target) {
            seen.insert(("field-domain", class));
        } else {
            let result = translate_for_replay(
                &program.code,
                &program.plan,
                &program.spec,
                SgFrame::Exact32,
                32,
                false,
            );
            if !result
                .err()
                .is_some_and(|reason| reason.starts_with("export_target_undefined at "))
            {
                return false;
            }
        }
    }
    seen.len() == classes.len() && classes.iter().all(|class| seen.contains(class))
}

const MRTZ_PREMISES: &str = "compressed MRTZ passed the native EXP fields admission";
fn memory_packed_export_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != FIELD_ACCEPTED || premises != MRTZ_PREMISES {
        return false;
    }
    // COMPR pairs XY and ZW. A partially enabled pair is reserved.
    // EN=0 writes no channel (NULL target, and by `export_enable_empty_color_no_write` MRTZ): it translates and never reaches mrtz.
    for mask in 0..16 {
        if [3, 12, 15].contains(&mask) {
            continue;
        }
        let program = exp_program(8, mask, true);
        let result = translate_for_replay(
            &program.code,
            &program.plan,
            &program.spec,
            SgFrame::Exact32,
            32,
            false,
        );
        let ok = if mask == 0 {
            result.is_ok_and(|out| !out.writes_depth && out.mrt_mask == 0)
        } else {
            result
                .err()
                .is_some_and(|reason| reason.starts_with("export_compressed_enable_reserved"))
        };
        if !ok {
            return false;
        }
    }
    true
}

fn export_cases(f: &mut Fixtures) {
    for target in 0..64 {
        if let Some(class) = export_class(target) {
            let program = exp_program(target, 15, false);
            f.observe("export_target", class, &program, "six-bit EXP TARGET", true);
        }
    }
    for mask in [3, 12, 15] {
        f.observe(
            "packed_export",
            "accepted",
            &exp_program(8, mask, true),
            "EXP COMPR with a full enabled MRTZ component pair",
            true,
        );
    }
    for format in 0..16 {
        let mut program = exp_program(0, 15, false);
        program.spec.mrt[0].export_format = format;
        f.observe(
            "mrt_format",
            accepted(format <= 9),
            &program,
            "four-bit SPI_SHADER_COL_FORMAT",
            true,
        );
    }
    for target in 13..=16 {
        for layout in [None, Some(1 << 21)] {
            let mut program = exp_program(target, 15, false);
            program.spec.vs_out = layout;
            f.observe(
                "position",
                accepted(target < 16 && layout.is_some()),
                &program,
                "position-only TARGET and PA_CL_VS_OUT_CNTL export layout",
                true,
            );
        }
    }
}

fn one_sided(f: &mut Fixtures) {
    f.pass_only(
        "float_load",
        FLOAT_WIDTHS,
        FORMAT_LOAD_PREMISES,
        "exhaustive seven-bit GFX10_FORMAT entries have no other Float component width",
        memory_float_load_domain,
    );
    for name in ["rt_load", "rt_store"] {
        f.pass_only(name, PREMISE_PRESENT, RT_FORMAT_PREMISES,
            "module prelude initializes the FORMAT_RT table and buffer_tail emits V# word 3 before either access",
            memory_rt_format_domain);
    }
    f.observe(
        "gds_binding",
        "present",
        &Program::new(&ds("ds_write_b32", true, 0), spec(Stage::Compute)),
        "GDS layout has the descriptor assigned by the module prelude",
        true,
    );
    f.pass_only("gds_binding", PREMISE_PRESENT, GDS_PREMISES,
        "bindless GDS refuses at fixed_inputs, all other GDS translations declare Gds before lowering",
        memory_gds_binding_domain);
    f.pass_only(
        "packed_export",
        FIELD_ACCEPTED,
        MRTZ_PREMISES,
        "export_fields rejects reserved COMPR/EN before mrtz, and an EN=0 export returns as no-write before it",
        memory_packed_export_domain,
    );
    f.pass_only(
        "export_target",
        EXPORT_CLASSES,
        EXP_PREMISES,
        "export_fields rejects all reserved EXP TARGET encodings before the export arm",
        memory_export_target_domain,
    );
}

fn native_table_program(bindless: bool) -> Program {
    let mut compute = spec(Stage::Compute);
    compute.bindless = bindless;
    compute.addresses = bindless;
    // s_and_b32 and s_lshl_b32 keep the index bounded and in 32-byte T#
    // units. The scalar load feeds the T# and s4:s7 holds the sampler.
    let words = [
        (0b10 << 30)
            | (opcode(rdna::tables::SOP2, "s_and_b32") << 23)
            | (2 << 16)
            | ((128 + 3) << 8)
            | 2,
        (0b10 << 30)
            | (opcode(rdna::tables::SOP2, "s_lshl_b32") << 23)
            | (2 << 16)
            | ((128 + 5) << 8)
            | 2,
        0xf40c_0200,
        0x0400_0000,
        0xbf8c_c07f,
        mimg("image_sample_l", 1)[0],
        4 << 8 | 2 << 16 | 1 << 21,
        END,
    ];
    Program::new(&words, compute)
}

const TABLE_PREMISES: &str =
    "normal translation reached an image-table access for its analyzed load PC";
fn memory_table_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != PREMISE_PRESENT || premises != TABLE_PREMISES {
        return false;
    }
    // A role that uses a table takes the writer PC from image_tables.
    // translate_inner allocates an offset variable for every distinct
    // image_tables value before translating the first table consumer.
    for bindless in [false, true] {
        let program = native_table_program(bindless);
        if !program
            .plan
            .resources
            .iter()
            .any(|r| r.kind == ResKind::ImageTable)
        {
            return false;
        }
        let choices: &[&str] = if bindless {
            &["table_entry", "table_pair"]
        } else {
            &["table_index"]
        };
        let mut f = Fixtures::new();
        for name in choices {
            f.observe_at(
                name,
                "present",
                &program,
                "analyzed image-table writer",
                false,
                Some(MemoryPoint {
                    pc: Some(20),
                    component: None,
                    variant: None,
                }),
            );
        }
        if choices.iter().any(|name| {
            let predicate = format!("{PREFIX}{name}");
            !f.batch.events().any(|(event, _, _)| {
                event.predicate() == predicate && event.outcome() == Outcome::Pass
            })
        }) {
            return false;
        }
    }
    true
}

const RING_PREMISES: &str = "normal addressed image-table lowering declared a refusal ring";
fn memory_ring_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != PREMISE_PRESENT || premises != RING_PREMISES {
        return false;
    }
    // ring_writes creates both declarations. translate_inner guards the
    // push load on both, and that load must finish before the first emitted
    // instruction can call ring_hole.
    for bindless in [false, true] {
        let program = native_table_program(bindless);
        let names = ["ring_push", "ring_values", "ring_function"];
        let mut f = Fixtures::new();
        for name in names {
            f.observe(name, "present", &program, "refusal ring prelude", false);
        }
        for name in names {
            let predicate = format!("{PREFIX}{name}");
            let reached = f.batch.events().any(|(event, _, _)| {
                event.predicate() == predicate && event.outcome() == Outcome::Pass
            });
            if reached != bindless {
                return false;
            }
        }
    }
    true
}

const SWIZZLE_PREMISES: &str =
    "buffer_addr selected the preloaded swizzled-address route for this resource";
fn memory_swizzle_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != PREMISE_PRESENT || premises != SWIZZLE_PREMISES {
        return false;
    }
    // swz_branch tests addr_kinds before entering buffer_addr_swz. The
    // prelude inserts the address/range pair before each kind for that
    // same key. Neither map loses entries before the consumer.
    for addressed in [false, true] {
        let mut compute = spec(Stage::Compute);
        compute.bindless = addressed;
        compute.addresses = addressed;
        let program = Program::new(&mubuf("buffer_load_dword"), compute);
        let mut f = Fixtures::new();
        for name in ["swz_kind", "swz_range"] {
            f.observe(
                name,
                "present",
                &program,
                "preloaded address-entry metadata",
                false,
            );
        }
        for name in ["swz_kind", "swz_range"] {
            let predicate = format!("{PREFIX}{name}");
            let reached = f.batch.events().any(|(event, _, _)| {
                event.predicate() == predicate && event.outcome() == Outcome::Pass
            });
            if reached != addressed {
                return false;
            }
        }
    }
    true
}

const ATTR_PREMISES: &str =
    "native_formatted selected a declared vertex attribute or its past-limit entry";
fn memory_attr_plan_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != PREMISE_PRESENT || premises != ATTR_PREMISES {
        return false;
    }
    // A declared attribute uses an attr_vars key written while iterating
    // fmt_plan.attrs. The raw route's past_limit check already found the
    // same entry. Both use the same PC and stored format plan.
    for limit in [None, Some(0)] {
        let mut vertex = spec(Stage::Vertex);
        vertex.vertex_input_limit = limit;
        vertex.bindless = limit.is_some();
        vertex.addresses = limit.is_some();
        let program = Program::with_resources(
            &vtx_fetch("buffer_load_format_xyzw"),
            vertex,
            FORMAT_NATIVE,
            ImageDim::D2,
            NumClass::Float,
        );
        let mut f = Fixtures::new();
        f.observe(
            "attr_plan",
            "present",
            &program,
            "declared and raw attribute routes",
            false,
        );
        if !f
            .batch
            .events()
            .any(|(event, _, _)| event.outcome() == Outcome::Pass)
        {
            return false;
        }
    }
    true
}

fn builder_option_cases(f: &mut Fixtures) {
    for bindless in [false, true] {
        let program = native_table_program(bindless);
        let names: &[&str] = if bindless {
            &["table_entry", "table_pair"]
        } else {
            &["table_index"]
        };
        for name in names {
            f.observe_at(
                name,
                "present",
                &program,
                "table offset variable declared from the analyzed writer",
                true,
                Some(MemoryPoint {
                    pc: Some(20),
                    component: None,
                    variant: None,
                }),
            );
        }
        if bindless {
            for name in ["ring_push", "ring_values", "ring_function"] {
                f.observe(
                    name,
                    "present",
                    &program,
                    "table ring prelude and its consuming sample",
                    true,
                );
            }
        }
    }
    for name in ["table_index", "table_entry", "table_pair"] {
        f.pass_only(name, PREMISE_PRESENT, TABLE_PREMISES,
            "one prelude variable per unique image_tables writer PC, and table consumers obtain their PC from that map",
            memory_table_domain);
    }
    for name in ["ring_push", "ring_values", "ring_function"] {
        f.pass_only(name, PREMISE_PRESENT, RING_PREMISES,
            "ring_writes declares the function and push variables, then ring_load_push dominates the instruction body",
            memory_ring_domain);
    }
    for name in ["swz_kind", "swz_range"] {
        f.pass_only(name, PREMISE_PRESENT, SWIZZLE_PREMISES,
            "preload_addresses installs range before kind; swz_branch selects only a resource with a kind",
            memory_swizzle_domain);
    }
    f.pass_only(
        "attr_plan",
        PREMISE_PRESENT,
        ATTR_PREMISES,
        "attr_vars and past_limit both refer to entries of the same immutable format plan",
        memory_attr_plan_domain,
    );
}

const BARY_PREMISES: &str = "non-flat per-vertex interpolation reaches barycentric interpolation";
fn memory_barycentric_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != PREMISE_PRESENT || premises != BARY_PREMISES {
        return false;
    }
    // With no usable extension or GS layout, translate_inner clears
    // per_vertex_locs. stage_inputs sets tr.bary in both admitted layouts.
    // v_interp_mov_f32 to v5 (not to v0, the I VGPR the p1 step reads: a written VSRC is the program's own value, `psinput::interp_pairs`), then p1.
    let words = [0xc816_0002, 0xc800_0000, END];
    for (extension, geometry) in [(true, false), (false, true), (false, false)] {
        let mut pixel = spec(Stage::Fragment);
        pixel.bary_gs = geometry;
        pixel.barycentric = extension;
        pixel.ps_inputs = vec![PsInput {
            param: 0,
            flat: false,
            default: None,
        }];
        let program = Program::new(&words, pixel);
        let mut f = Fixtures::new();
        f.observe_at(
            "barycentric",
            "present",
            &program,
            "fragment barycentrics interface",
            false,
            Some(MemoryPoint {
                pc: Some(4),
                ..MemoryPoint::default()
            }),
        );
        let reached = f
            .batch
            .events()
            .any(|(event, _, _)| event.outcome() == Outcome::Pass);
        if reached != (extension || geometry) {
            return false;
        }
    }
    let mut pixel = spec(Stage::Fragment);
    pixel.bary_gs = true;
    pixel.ps_inputs = (0..32)
        .map(|param| PsInput {
            param,
            flat: false,
            default: None,
        })
        .collect();
    let mut exhausted = vec![words[0], words[1]];
    exhausted.extend((1..32).map(|attribute| words[1] | attribute << 10));
    exhausted.push(END);
    let mut f = Fixtures::new();
    f.observe_at(
        "barycentric",
        "present",
        &Program::new(&exhausted, pixel),
        "geometry fallback has no remaining varying locations",
        false,
        Some(MemoryPoint {
            pc: Some(4),
            ..MemoryPoint::default()
        }),
    );
    f.batch.events().next().is_none()
}

fn vtx_fetch(name: &str) -> [u32; 3] {
    let mut words = mubuf(name);
    words[1] |= 5; // The initial vertex ID, not an arbitrary compute index.
    words
}

const TEXEL_CLASSES: &[(&str, &str)] = &[
    ("builder-premise", "float"),
    ("builder-premise", "sint"),
    ("builder-premise", "uint"),
];
const TEXEL_CLASS_PREMISES: &str =
    "texel_access gets one concrete ImageRes from the declared texel view";
fn texel_class_cases(f: &mut Fixtures) {
    let program = Program::with_resources(
        &mubuf("buffer_load_format_x"),
        spec(Stage::Compute),
        FORMAT_NATIVE,
        ImageDim::D2,
        NumClass::Float,
    );
    for (class, label) in [
        (NumClass::Float, "float"),
        (NumClass::Sint, "sint"),
        (NumClass::Uint, "uint"),
    ] {
        f.observe_at(
            "texel_class",
            label,
            &program,
            "one declared concrete view of the dynamic texel resource",
            true,
            Some(MemoryPoint {
                pc: Some(0),
                variant: Some(class),
                ..MemoryPoint::default()
            }),
        );
    }
}

fn memory_texel_class_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != TEXEL_CLASSES || premises != TEXEL_CLASS_PREMISES {
        return false;
    }
    let mut f = Fixtures::new();
    texel_class_cases(&mut f);
    let seen = f
        .batch
        .events()
        .filter(|(event, _, _)| event.outcome() == Outcome::Pass)
        .map(|(_, _, input)| (input.scenario, input.class))
        .collect::<BTreeSet<_>>();
    // translate_inner replaces Any with these three views when declaring
    // the arrays. native_texel uses only those declared ImageRes variants.
    seen.len() == classes.len() && classes.iter().all(|class| seen.contains(class))
}

const FORMAT_PREMISES: &str = "formatted access reaches its native plan route after prelude";
fn memory_native_format_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if premises != FORMAT_PREMISES || !(classes == PREMISE_PRESENT || classes == PREMISE_ACCEPTED) {
        return false;
    }
    // The addressed and descriptor-backed variants share the same plan.
    // Verify all component count encodings for both MUBUF directions.
    for suffix in ["x", "xy", "xyz", "xyzw"] {
        for store in [false, true] {
            let opcode = format!(
                "buffer_{}_format_{suffix}",
                if store { "store" } else { "load" }
            );
            let words = mubuf(&opcode);
            let mut compute = spec(Stage::Compute);
            compute.bindless = true;
            compute.addresses = true;
            let program = Program::with_resources(
                &words,
                compute,
                FORMAT_NATIVE,
                ImageDim::D2,
                NumClass::Float,
            );
            let Ok(plan) =
                rdna::translate::fmtplan::format_plan(&program.code, &program.plan, false)
            else {
                return false;
            };
            let Some(access) = plan.texels.iter().find(|access| access.pc == 0) else {
                return false;
            };
            if access.store != store
                || plan
                    .texel_of(access.res)
                    .is_none_or(|(_, storage)| storage != store)
            {
                return false;
            }
            let mut f = Fixtures::new();
            for name in [
                "raw_plan",
                "texel_plan",
                if store { "texel_write" } else { "raw_load_fn" },
            ] {
                f.observe(
                    name,
                    if name == "texel_write" {
                        "accepted"
                    } else {
                        "present"
                    },
                    &program,
                    "native-format prelude",
                    false,
                );
                let predicate = format!("{PREFIX}{name}");
                if !f.batch.events().any(|(event, _, _)| {
                    event.predicate() == predicate && event.outcome() == Outcome::Pass
                }) {
                    return false;
                }
            }
        }
    }
    true
}

fn final_cases(f: &mut Fixtures) {
    // GLOBAL owns these legal opcodes. Its addressing proof is present,
    // but the selected buffer load/store lowering does not support ADDTID.
    for (row, name) in [
        ("buffer_load", "global_load_dword_addtid"),
        ("buffer_store", "global_store_dword_addtid"),
    ] {
        let op = opcode(rdna::tables::GLOBAL, name);
        let words = [0xdc00_800c | op << 18, 0x0130_0001, END];
        f.observe(
            row,
            "unsupported",
            &Program::new(&words, spec(Stage::Compute)),
            "GLOBAL opcode with scalar base",
            true,
        );
    }
    let words = [0xe000_2000 | 0xff << 18, 8 << 8 | 128 << 24, END];
    f.observe(
        "buffer_form",
        "unsupported",
        &Program::new(&words, spec(Stage::Compute)),
        "reserved MUBUF opcode retains its decoded fields and analyzed resource",
        true,
    );

    f.pass_only("barycentric", PREMISE_PRESENT, BARY_PREMISES,
        "per_vertex_locs requires either extension or GS interface; stage_inputs sets bary for both",
        memory_barycentric_domain);
    f.pass_only("attr_var", PREMISE_ACCEPTED, ATTR_PREMISES,
        "each formatted fetch is unpacked, texel, or in the attribute plan; attributes have a declaration or the admitted raw past-limit route",
        memory_attr_var_domain);

    // Each class chosen by native_texel is observed separately.
    texel_class_cases(f);
    f.pass_only(
        "texel_class",
        TEXEL_CLASSES,
        TEXEL_CLASS_PREMISES,
        "translate_inner replaces Any with Float, Sint and Uint before declaring any texel view",
        memory_texel_class_domain,
    );

    let program = Program::with_resources(
        &mubuf("buffer_store_format_x"),
        spec(Stage::Compute),
        FORMAT_NATIVE,
        ImageDim::D2,
        NumClass::Float,
    );
    f.observe(
        "texel_write",
        "accepted",
        &program,
        "texel store's storage declaration",
        true,
    );
    f.pass_only(
        "texel_write",
        PREMISE_ACCEPTED,
        FORMAT_PREMISES,
        "FormatPlan::texel_of selects storage for every resource with any texel store",
        memory_native_format_domain,
    );
    for name in ["raw_plan", "texel_plan", "raw_load_fn"] {
        f.pass_only(name, PREMISE_PRESENT, FORMAT_PREMISES,
            "successful format planning accounts for every formatted PC; addressed FORMAT_NATIVE loads have a prelude raw decoder",
            memory_native_format_domain);
    }
}

fn memory_attr_var_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != PREMISE_ACCEPTED || premises != ATTR_PREMISES {
        return false;
    }
    for name in [
        "buffer_load_format_x",
        "buffer_load_format_xy",
        "buffer_load_format_xyz",
        "buffer_load_format_xyzw",
    ] {
        for limit in [None, Some(0)] {
            let mut vertex = spec(Stage::Vertex);
            vertex.vertex_input_limit = limit;
            vertex.bindless = limit.is_some();
            vertex.addresses = limit.is_some();
            let program = Program::with_resources(
                &vtx_fetch(name),
                vertex,
                FORMAT_NATIVE,
                ImageDim::D2,
                NumClass::Float,
            );
            let Ok(plan) =
                rdna::translate::fmtplan::format_plan(&program.code, &program.plan, true)
            else {
                return false;
            };
            if !plan.attrs.iter().any(|attr| attr.pc == 0) {
                return false;
            }
            let mut f = Fixtures::new();
            f.observe(
                "attr_var",
                "accepted",
                &program,
                "native vertex attribute or raw fallback",
                false,
            );
            if !f
                .batch
                .events()
                .any(|(event, _, _)| event.outcome() == Outcome::Pass)
            {
                return false;
            }
        }
    }
    true
}

pub(super) fn collect() -> Fixtures {
    let mut fixtures = Fixtures {
        batch: WitnessBatch::default(),
        expected: Vec::new(),
        domains: Vec::new(),
        entries: rdna::seal::registry::parse("wiftrans", CROSSWALK).unwrap(),
    };
    stage_cases(&mut fixtures);
    buffer_cases(&mut fixtures);
    image_cases(&mut fixtures);
    data_share_cases(&mut fixtures);
    remaining_stage_cases(&mut fixtures);
    buffer_selectors(&mut fixtures);
    sampler_selectors(&mut fixtures);
    ds_forms(&mut fixtures);
    export_cases(&mut fixtures);
    one_sided(&mut fixtures);
    builder_option_cases(&mut fixtures);
    final_cases(&mut fixtures);
    fixtures
}
