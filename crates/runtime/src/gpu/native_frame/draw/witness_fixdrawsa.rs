//! Unit inputs for the survey rows exercised by the native draw consumers.

use super::*;
use crate::gpu::desc::Vsharp;
use crate::gpu::native_frame::issue::seam::{Arena, fakes::OneRun};
use crate::gpu::native_pass::direct::store_id::MrtClass;
use rdna::seal::{Evaluation, Off, On, Provenance, RowKey, WitnessBatch};
use survey_seal::*;

const BASE: u64 = 0x10_0000;
const ADDRESS_END: u64 = crate::gpu::native_frame::ranges::GUEST_END;

fn premise(missing: &'static str, preserved: &'static str) -> Provenance {
    Provenance::Premise { missing, preserved }
}

fn varied(domain: &'static str, class: &'static str, preserved: &'static str) -> Provenance {
    Provenance::Varied {
        domain,
        representative: class,
        preserved,
    }
}

fn fixture<'a>(
    visit: &'a mut DrawVisit<'_>,
    key: RowKey<'static>,
    scenario: &'static str,
    class: &'static str,
    provenance: Provenance,
) -> Evaluation<'a, On> {
    visit
        .evaluation(key, scenario, class, provenance, 0, key.check)
        .unwrap()
}

fn active_targets() -> Targets {
    Targets {
        attachless: Some((8, 8)),
        ..Targets::default()
    }
}

fn stage() -> StageIo {
    StageIo::of_plan(1, &rdna::analysis::Plan::default(), false)
}

fn pair() -> StagePair {
    StagePair {
        vertex: stage(),
        pixel: None,
        instance: Instance::NoSlot,
        header: None,
        slot_check: None,
        key: None,
        key_indirect: None,
        deferred: None,
        key_rt: None,
        key_rt_indirect: None,
        presence: 0,
        pixel_off: None, copy: false,
    }
}

fn program() -> GraphicsProgram {
    GraphicsProgram {
        vertex: vk::ShaderEXT::null(),
        pixel: None,
        set_layout: vk::DescriptorSetLayout::null(),
        pipeline_layout: vk::PipelineLayout::null(),
        bindings: Vec::new(),
        bindless: false,
        bindless_slots: Vec::new(),
        buffer_slots: Vec::new(),
        addressed: Vec::new(),
        #[cfg(feature = "loop-watchdog")]
        watchdogs: Vec::new(),
        storage_images: Vec::new(),
        compare_samplers: Vec::new(),
        ps_early_tests: false,
        ps_tests_declare: tr::TestsDeclare::Nothing,
        ps_pops_interlock: false,
        pops_delivery_mask: 0,
        denorm32_left: [false; 2],
        push: true,
        mrt: [None; 8],
        objects: None,
        form: None,
        generated: Default::default(),
        geometry: None,
        copy: None,
    }
}

fn blend(visit: &mut DrawVisit<'_>) {
    for slot in 0..8 {
        // The four 5-bit factor fields and pair of 3-bit function fields
        // combine independently. Alpha fields are read only with bit 29 set.
        for (shift, bits) in [(0, 5), (5, 3), (8, 5), (16, 5), (21, 3), (24, 5)] {
            for value in 0..(1 << bits) {
                let mut evaluation = blend_equation(visit, slot).unwrap();
                let control = (1 << 30) | (1 << 29) | (value << shift);
                let known = if bits == 3 {
                    value <= 4
                } else {
                    // BOTH_SRC_ALPHA and BOTH_INV_SRC_ALPHA (11, 12) are a factor pair in a source field (covcb2b).
                    matches!(value, 0..=10 | 13..=20) || (matches!(shift, 0 | 16) && matches!(value, 11 | 12))
                };
                assert_eq!(
                    state_predicate::admit_blend_equation(&mut evaluation, control).is_ok(),
                    known
                );
            }
        }
        let unused_alpha = (1 << 30) | (31 << 16) | (7 << 21) | (31 << 24);
        assert!(
            state_predicate::admit_blend_equation(
                &mut blend_equation(visit, slot).unwrap(),
                unused_alpha
            )
            .is_ok()
        );

        for flags in [
            vk::FormatFeatureFlags::empty(),
            vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND,
        ] {
            let reported = crate::gpu::offer::Offer::blend_offered(flags);
            let mut evaluation =
                blend_offer(visit, slot, vk::Format::R8G8B8A8_UNORM, reported).unwrap();
            assert_eq!(
                state_predicate::admit_blend_offer(&mut evaluation, reported),
                reported
            );
        }
    }
}

struct PlacedArena {
    memory: OneRun,
    versioned: bool,
    persisted_page: [u8; 4096],
}

impl PlacedArena {
    fn new() -> Self {
        Self {
            memory: OneRun {
                base: BASE,
                bytes: vec![0; 4096],
                save_holes: Vec::new(),
            },
            versioned: false,
            persisted_page: [0; 4096],
        }
    }
}

impl Arena for PlacedArena {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
        self.memory.locate(range)
    }

    fn buffer_ends_at(&self, range: GuestRange, placed: BufRef) -> bool {
        range.base.checked_add(range.len) == Some(BASE + self.memory.bytes.len() as u64)
            && placed.offset == range.base - BASE
            && placed.len == range.len
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.memory.read(range, out)
    }

    fn save_hole(&self, range: GuestRange) -> Option<&str> {
        self.memory.save_hole(range)
    }

    fn save_hole_besides(&self, range: GuestRange, kind: &str) -> Option<&str> {
        self.memory.save_hole(range).filter(|other| *other != kind)
    }

    fn cpu_page(&self, sub: u32, page: u64) -> Option<(u32, &[u8])> {
        (self.versioned && sub == 3 && page == BASE).then_some((4, &self.persisted_page))
    }

    fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
        let (_, bytes) = self.cpu_page(sub, addr & !4095)?;
        let offset = (addr & 4095) as usize;
        Some(u32::from_le_bytes(
            bytes.get(offset..offset + 4)?.try_into().ok()?,
        ))
    }
}

fn ranges(visit: &mut DrawVisit<'_>) {
    for (class, base, len, valid) in [
        ("fits_guest", ADDRESS_END - 4, 4, true),
        ("fits_guest", BASE, 0, true),
        ("fits_guest", 0, ADDRESS_END, true),
        ("crosses_guest_end", ADDRESS_END - 4, 5, false),
        ("crosses_guest_end", 1, u64::MAX, false),
        ("base_outside_guest", ADDRESS_END, 0, false),
        ("base_outside_guest", u64::MAX, 4, false),
    ] {
        let input = varied(
            "base < 2^48 and len <= 2^48 - base over unsigned ranges",
            class,
            "unsigned base and byte length",
        );
        let mut evaluation = fixture(visit, RANGE_SHAPE, "varied_operand", class, input);
        let range = GuestRange { base, len };
        let expected = if valid {
            Ok(range)
        } else {
            Err("buffer_range_out_of_address_space")
        };
        assert_eq!(admit_draw_range_shape(&mut evaluation, range), expected);
        assert_eq!(
            admit_draw_range_shape(&mut Evaluation::<Off>::off(), range),
            expected
        );
    }

    let mut memory = PlacedArena::new();
    for (base, expected) in [(BASE, true), (BASE + 4096, false)] {
        let range = GuestRange { base, len: 4 };
        let input = premise("arena mapping for the draw range", "draw range and length");
        let mut evaluation = fixture(
            visit,
            RANGE_PLACEMENT,
            "assumed_input",
            "arena_mapping",
            input,
        );
        assert_eq!(
            admit_draw_range_placement(&mut evaluation, &memory, range).is_ok(),
            expected
        );
    }

    for (sized, tail, expected) in [
        (true, false, true),
        (false, true, true),
        (false, false, false),
    ] {
        let range = GuestRange {
            base: BASE + if tail { 4092 } else { 0 },
            len: 4,
        };
        let index = Place {
            range,
            buf: memory.locate(range).unwrap(),
        };
        let mut evaluation = index_binding(visit, sized).unwrap();
        assert_eq!(
            admit_index_binding(&mut evaluation, &memory, Some(index), sized)
                .unwrap()
                .is_ok(),
            expected
        );
    }
    assert!(admit_index_binding(&mut Evaluation::<Off>::off(), &memory, None, false).is_none());

    for count in [0, 1, u32::MAX] {
        let class = if count == 0 { "zero" } else { "positive" };
        let input = varied(
            "INDEX_BUFFER_SIZE is an unsigned count; the guard asks whether it is zero",
            class,
            "indexed indirect route",
        );
        let mut evaluation = fixture(visit, INDEX_BACKING, "varied_operand", class, input);
        assert_eq!(
            admit_indirect_index_backing(&mut evaluation, count),
            count != 0
        );
    }

    let range = GuestRange { base: BASE, len: 4 };
    for (kind, sub, versioned, available) in [
        (None, None, false, true),
        (Some("cpu_rewrote_between_reads"), Some(3), true, true),
        (Some("cpu_rewrote_between_reads"), Some(2), true, false),
        (Some("cpu_rewrote_between_reads"), None, true, false),
        (Some("cpu_write_during_frame"), Some(3), true, false),
    ] {
        memory.memory.save_holes = kind.into_iter().map(|kind| (range, kind.into())).collect();
        memory.versioned = versioned;
        let input = premise(
            "save map and page versions for the command submission",
            "range and submission identity",
        );
        let mut evaluation = fixture(
            visit,
            RANGE_VERSION,
            "assumed_input",
            "range_and_submission",
            input.clone(),
        );
        assert_eq!(
            admit_saved_range(&mut evaluation, &memory, sub, range).is_none(),
            available
        );
        drop(evaluation);
        let mut evaluation = fixture(
            visit,
            STAGE_VERSION,
            "assumed_input",
            "stage_range_and_submission",
            input,
        );
        assert_eq!(
            admit_stage_version(&mut evaluation, &memory, sub, range).is_none(),
            available
        );
    }
}

fn shader(visit: &mut DrawVisit<'_>) {
    let mut regs = Regs::new();
    let mut facts = targets::ds_facts_of(&regs);
    let targets = active_targets();
    for (shader, writes) in [
        (0, None),
        (1 << 10, None),
        (1 << 10, Some(false)),
        (1 << 10, Some(true)),
    ] {
        regs.set(Space::Ctx, (0x2880c - 0x28000) / 4, shader);
        for offered in [false, true] {
            let mut evaluation = pixel_execution(visit, offered).unwrap();
            let got =
                targets::admit_ps_draw(&mut evaluation, &regs, &facts, &targets, writes, offered);
            assert_eq!(
                got,
                targets::ps_draw_of(&regs, &facts, &targets, writes, offered)
            );
            assert_eq!(got.is_ok(), shader == 0 || writes.is_some());
        }
    }

    // The invocation decision reads bits 0..2, 6..8, 10, and bit 0 of
    // DB_ALPHA_TO_MASK. Exhaust the projected register/attachment domain.
    for projected in 0..128 {
        let shader = (projected & 7) | ((projected & 0x38) << 3) | ((projected & 64) << 4);
        for a2m in [0, 1] {
            for color in [false, true] {
                for (z, s) in [(false, false), (false, true), (true, false), (true, true)] {
                    facts.z_write = z;
                    facts.s_write = s;
                    let class = "stage_and_targets";
                    let probes = [
                        (
                            "assumed_input",
                            premise(
                                "decoded target consumers for the prepared pixel stage",
                                "shader control and alpha-to-mask",
                            ),
                        ),
                        (
                            "varied_operand",
                            varied(
                                "projected pixel invocation bits and depth/stencil/color consumers",
                                class,
                                "resolved pixel-stage presence",
                            ),
                        ),
                    ];
                    for (scenario, input) in probes {
                        let mut evaluation =
                            fixture(visit, PIXEL_INVOCATION, scenario, class, input);
                        let invoked = targets::admit_pixel_invocation(
                            &mut evaluation,
                            shader,
                            a2m,
                            &facts,
                            color,
                        );
                        assert_eq!(
                            invoked,
                            !targets::ps_no_consumer(shader, a2m, &facts, color)
                        );
                    }
                }
            }
        }
    }
}

fn instances(visit: &mut DrawVisit<'_>) {
    let mut pair = pair();
    for instance in [Instance::Unread, Instance::NoSlot]
        .into_iter()
        .chain((0..32).map(Instance::Slot))
    {
        pair.instance = instance;
        let own = match instance {
            Instance::Slot(slot) => Some(slot),
            _ => None,
        };
        for proof in [
            None,
            Some(Ok(own)),
            Some(Ok(own.map_or(Some(0), |_| None))),
            Some(Err(refusal::INSTANCE_SLOT_UNREAD)),
        ] {
            pair.slot_check = proof;
            let forms = [
                (
                    InstanceLocation::Program { indirect: false },
                    "direct_program",
                ),
                (
                    InstanceLocation::Program { indirect: true },
                    "indirect_program",
                ),
                (InstanceLocation::IndirectPacket(0), "indirect_packet"),
                (
                    InstanceLocation::IndirectPacket(GS_USER_DATA + u32::from(own.unwrap_or(0))),
                    "indirect_packet",
                ),
                (
                    InstanceLocation::IndirectPacket(GS_USER_DATA - 1),
                    "indirect_packet",
                ),
                (
                    InstanceLocation::IndirectPacket(GS_USER_DATA + 32),
                    "indirect_packet",
                ),
                (
                    InstanceLocation::IndirectPacket(u32::MAX),
                    "indirect_packet",
                ),
            ];
            for (location, class) in forms {
                for (scenario, input) in [
                    (
                        "assumed_input",
                        premise(
                            "vertex header and matching command location are supplied",
                            "draw form and available program facts",
                        ),
                    ),
                    (
                        "varied_operand",
                        varied(
                            "unread, no-slot and 32 register slots, with matching and conflicting independent proof and packet location",
                            class,
                            "draw form and vertex stage",
                        ),
                    ),
                ] {
                    let mut evaluation = fixture(visit, INSTANCE_LOCATION, scenario, class, input);
                    let expected = match location {
                        InstanceLocation::Program { indirect: false } => Ok(own),
                        _ if matches!(instance, Instance::Unread) => {
                            Err(refusal::INSTANCE_SLOT_UNREAD)
                        }
                        InstanceLocation::Program { .. }
                            if proof.is_some_and(|proof| proof != Ok(own)) =>
                        {
                            Err(refusal::INSTANCE_SLOT_UNREAD)
                        }
                        InstanceLocation::IndirectPacket(word)
                            if word != 0
                                && own.map(|slot| GS_USER_DATA + u32::from(slot)) != Some(word) =>
                        {
                            Err(refusal::INDIRECT_START_INSTANCE_LOC_MISMATCH)
                        }
                        _ => Ok(own),
                    };
                    assert_eq!(
                        admit_instance_location(&mut evaluation, &pair, location),
                        expected
                    );
                }
            }
        }
    }
}

fn programs(visit: &mut DrawVisit<'_>) {
    let mut program = program();
    let mut pair = pair();
    let bind = |visit: &mut DrawVisit<'_>,
                program: &GraphicsProgram,
                binding: ProgramBinding<'_>,
                class,
                expected| {
        for (scenario, input) in [
            (
                "observed",
                Provenance::Exact {
                    facts: "fixture store and prepared stage",
                },
            ),
            (
                "assumed_input",
                premise(
                    "matching store program supplied",
                    "prepared stage and binding list",
                ),
            ),
        ] {
            let mut evaluation = fixture(visit, PROGRAM_BINDINGS, scenario, class, input);
            assert_eq!(
                admit_program_bindings(&mut evaluation, program, binding).is_ok(),
                expected
            );
        }
    };
    for program_pixel in [false, true] {
        program.pixel = program_pixel.then_some(vk::ShaderEXT::null());
        for (pixel_stage, held_pixel) in [(false, false), (true, false), (false, true)] {
            pair.pixel = pixel_stage.then(stage);
            pair.pixel_off = held_pixel.then_some(8);
            bind(
                visit,
                &program,
                ProgramBinding::Pixel(&pair),
                "pixel_presence",
                program_pixel == (pixel_stage || held_pixel),
            );
        }
    }

    let items = [Item::Buffer { binding: 3, res: 0 }];
    for (stage, class) in [
        (GfxStage::Vertex, "vertex_items"),
        (GfxStage::Pixel, "pixel_items"),
    ] {
        program.bindings.clear();
        bind(
            visit,
            &program,
            ProgramBinding::Resources(stage, &items),
            class,
            false,
        );
        program.bindings.push((
            stage,
            crate::gpu::native_frame::compute::CsBinding {
                res: 0,
                kind: BindKind::Buffer,
                writes: false,
            },
        ));
        bind(
            visit,
            &program,
            ProgramBinding::Resources(stage, &items),
            class,
            true,
        );
    }

    let formats = [
        (vk::Format::R8G8B8A8_UNORM, MrtClass::Float),
        (vk::Format::R8G8B8A8_SINT, MrtClass::Sint),
        (vk::Format::R8G8B8A8_UINT, MrtClass::Uint),
    ];
    for slot in 0..8 {
        for class in [
            None,
            Some(MrtClass::Float),
            Some(MrtClass::Sint),
            Some(MrtClass::Uint),
        ] {
            program.mrt = [None; 8];
            program.mrt[slot] = class;
            for observed in [None, Some((vk::Format::UNDEFINED, None))]
                .into_iter()
                .chain(formats.map(|(format, class)| Some((format, Some(class)))))
            {
                let mut bound = [None; 8];
                bound[slot] = observed.map(|(format, _)| format);
                let (name, accepted) = match (class, observed) {
                    (None, _) | (_, None) => ("unpaired_slot", true),
                    (Some(_), Some((_, None))) => ("unknown_format_class", false),
                    (Some(cl), Some((_, Some(actual)))) if cl == actual => {
                        ("equal_export_class", true)
                    }
                    _ => ("unequal_export_class", false),
                };
                let input = varied(
                    "absent export/view, three numeric classes, and unclassifiable formats",
                    name,
                    "actual slot and bound color route",
                );
                let mut evaluation = fixture(visit, PROGRAM_MRT, "varied_operand", name, input);
                assert_eq!(
                    admit_mrt_classes(&mut evaluation, &program, &bound).is_ok(),
                    accepted
                );
            }
        }
    }
}

fn descriptors(visit: &mut DrawVisit<'_>) {
    let mut io = stage();
    let vsharp = |swizzle| {
        Vsharp::decode(&[
            BASE as u32,
            if swizzle { 1 << 31 } else { 0 },
            4,
            (1 << 24) | (3 << 28),
        ])
    };
    let image = Tsharp::decode(&[BASE as u32, 0, 0, 9 << 28, 0, 0, 0, 0]);

    for (class, resolved, accepted) in [
        ("buffer_resource", Resolved::Buffer(vsharp(false)), true),
        ("global_resource", Resolved::Global(BASE, Some(4)), true),
        ("unbounded", Resolved::Global(BASE, None), false),
        (
            "oversized",
            Resolved::Global(BASE, Some(u64::from(u32::MAX) + 1)),
            false,
        ),
        (
            "outside_guest",
            Resolved::Global(ADDRESS_END, Some(4)),
            false,
        ),
        ("binding_mismatch", Resolved::Sampler([0; 4]), false),
        ("swizzle_refused", Resolved::Buffer(vsharp(true)), false),
    ] {
        io.resources = vec![resolved];
        let input = varied(
            "stage buffer and global forms partitioned by supported addressing, bounds and resource kind",
            class,
            "resource index and consuming stage",
        );
        let mut evaluation = fixture(visit, BUFFER_DESCRIPTOR, "varied_operand", class, input);
        assert_eq!(
            io.admit_buffer_descriptor(&mut evaluation, 0, ()).is_ok(),
            accepted,
            "{class}"
        );
    }

    for (class, resolved, write, written, accepted) in [
        ("image_read", Resolved::Image(image), false, false, true),
        ("image_write", Resolved::Image(image), true, true, true),
        (
            "no_matching_resource",
            Resolved::Sampler([0; 4]),
            false,
            false,
            false,
        ),
        ("not_written", Resolved::Image(image), true, false, false),
        (
            "table_resource",
            Resolved::ImageTable(vec![Some(image)]),
            false,
            false,
            false,
        ),
    ] {
        io.resources = vec![resolved];
        io.written = vec![written];
        let input = varied(
            "image, image table or another kind, with the native write declaration",
            class,
            "resource index and stage",
        );
        let mut evaluation = fixture(visit, IMAGE_DESCRIPTOR, "varied_operand", class, input);
        assert_eq!(
            io.admit_image_descriptor(&mut evaluation, 0, write).is_ok(),
            accepted,
            "{class}"
        );
    }

    for resolved in [
        Resolved::ImageTable(vec![]),
        Resolved::ImageTable(vec![None, Some(image)]),
        Resolved::Image(image),
        Resolved::Sampler([0; 4]),
    ] {
        let is_table = matches!(resolved, Resolved::ImageTable(_));
        let is_sampler = matches!(resolved, Resolved::Sampler(_));
        io.resources = vec![resolved];
        for (scenario, input) in [
            (
                "assumed_input",
                premise(
                    "stage's image table descriptor is supplied",
                    "image table binding and slot",
                ),
            ),
            (
                "varied_operand",
                varied(
                    "image table resource or any other decoded resource kind",
                    "image_table_operand",
                    "stage and binding",
                ),
            ),
        ] {
            let mut evaluation = fixture(
                visit,
                TABLE_DESCRIPTOR,
                scenario,
                "image_table_operand",
                input,
            );
            assert_eq!(
                io.admit_table_descriptor(&mut evaluation, 0).is_ok(),
                is_table
            );
        }
        let class = "sampler_operand";
        let input = varied(
            "sampler resource or any other decoded resource kind",
            class,
            "sampler binding and stage",
        );
        let mut evaluation = fixture(visit, SAMPLER_DESCRIPTOR, "varied_operand", class, input);
        assert_eq!(
            io.admit_sampler_descriptor(&mut evaluation, 0).is_ok(),
            is_sampler
        );
    }
}

fn items(visit: &mut DrawVisit<'_>) {
    let mut io = stage();
    let zero = tr::Binding {
        binding: 0,
        kind: BindingKind::SgprData,
    };
    let compare = tr::Binding {
        binding: 1,
        kind: BindingKind::CompareSampler(0),
    };
    let cases = [
        (false, false, vec![zero], true),
        (true, true, vec![compare.clone()], false),
        (false, true, vec![], false),
        (false, false, vec![compare], false),
        (
            false,
            false,
            vec![tr::Binding {
                binding: 1,
                kind: BindingKind::Watchdog,
            }],
            cfg!(feature = "loop-watchdog"),
        ),
        (
            false,
            false,
            vec![tr::Binding {
                binding: 1,
                kind: BindingKind::Debug,
            }],
            false,
        ),
    ];
    for (address_mode, batched, list, accepted) in cases {
        io.address_mode = address_mode;
        io.batched = batched;
        io.bindings = list;
        for (scenario, input) in [
            (
                "assumed_input",
                premise("stage bindings supplied", "native stage options"),
            ),
            (
                "varied_operand",
                varied(
                    "stage mode and translated binding kinds",
                    "stage_layout",
                    "stage invocation",
                ),
            ),
        ] {
            // The same production decision routes the resource descendants below it.
            for row in [STAGE_ITEMS, RESOURCE_DESCENDANTS] {
                let mut evaluation = fixture(visit, row, scenario, "stage_layout", input.clone());
                let actual = io.admit_stage_items(&mut evaluation);
                assert_eq!(actual, io.items());
                assert_eq!(actual.is_ok(), accepted);
            }
        }
    }
}

/// The empty buffer decision, exact and under the ordered writer log.
fn empty_buffers(visit: &mut DrawVisit<'_>) {
    use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::{indirect, stage_t};
    // The made-up device reports are the rig's null-descriptor offer, read through the lane's own device.
    let mut r = rig();
    let buffer = Item::Buffer { binding: 0, res: 0 };
    let cases = [
        (Item::Address { res: 0 }, false, "address_item", true),
        (buffer, true, "descriptor_null_offered", true),
        (buffer, false, "descriptor_null_unoffered", false),
    ];
    for (item, offered, class, accepted) in cases {
        r.null_descriptor.set(offered);
        let mut evaluation = visit.exact_guard_evaluation("draw.stage.empty_buffer", u64::from(offered), Some(class)).unwrap();
        assert_eq!(r.lane.admit_empty_item(&mut evaluation, item).is_ok(), accepted, "{class}");
    }
    let reads = [(crate::mem::GUEST_BASE, 16)];
    let mut expected = Vec::new();
    indirect::with_fixture_view(|view, _| {
        for stage_name in ["vertex", "pixel"] {
            expected.push(stage_t::expected_input(view, visit.at, EMPTY_BUFFER, stage_name, &reads));
            for (item, offered, _, accepted) in cases {
                r.null_descriptor.set(offered);
                let mut evaluation = stage_t::ordered_resource_from(
                    visit, view, EMPTY_BUFFER, survey::STAGE_EMPTY_BUFFER, stage_name, &reads,
                ).expect("an executed writer of the stage's descriptor bytes");
                assert_eq!(r.lane.admit_empty_item(&mut evaluation, item).is_ok(), accepted);
            }
        }
    });
    crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::push_unit_expected(expected);
    r.close();
}

const STORAGE_STAGE_PREMISES: &str = "a vertex-stage storage image binding reaches the native vertex storage gate";
const STORAGE_STAGE_CLASSES: &[(&str, &str)] = &[("native_guard", "vertex_resource"), ("ordered_stage_descriptor", "vertex_resource")];

/// The native consumer asks the gate for the vertex stage alone, so its one
/// reachable decision is the refusal. The pixel stage has no gate decision.
pub(crate) fn domains() -> [crate::seal_audit::DomainProof<'static>; 1] {
    [crate::seal_audit::DomainProof {
        row: STORAGE_STAGE,
        direction: crate::seal_audit::Direction::FailsForAll,
        predicate: "draw.stage.image_storage_stage", branch: "draw.stage.image_storage_stage.vertex_refused",
        source: "saved game shader and native stage binding contract",
        premises: STORAGE_STAGE_PREMISES, classes: STORAGE_STAGE_CLASSES,
        exclusion: "storage_stage_guard decides only on the vertex stage; the vertex stage of a draw is the one stage the consumer passes, and the pixel stage passes with no decision",
        test: "fixm2a1_storage_stage_domain",
        executable: |classes, premises| classes == STORAGE_STAGE_CLASSES && premises == STORAGE_STAGE_PREMISES
            && !storage_stage_supported(GfxStage::Vertex) && storage_stage_supported(GfxStage::Pixel),
        earlier_stop: None, stop_inputs: &[],
    }]
}

fn storage_stages(visit: &mut DrawVisit<'_>) {
    use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::{indirect, stage_t};
    {
        let mut evaluation = visit.exact_guard_evaluation("draw.stage.image_storage_stage", 0, Some("vertex_resource")).unwrap();
        assert!(!admit_storage_stage(&mut evaluation, GfxStage::Vertex));
    }
    let reads = [(crate::mem::GUEST_BASE, 32)];
    let mut expected = Vec::new();
    indirect::with_fixture_view(|view, _| {
        expected.push(stage_t::expected_input(view, visit.at, STORAGE_STAGE, "vertex", &reads));
        let mut ordered = stage_t::ordered_resource_from(visit, view, STORAGE_STAGE, survey::STAGE_STORAGE_STAGE, "vertex", &reads)
            .expect("an executed writer of the stage's descriptor bytes");
        assert!(!admit_storage_stage(&mut ordered, GfxStage::Vertex));
    });
    crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::push_unit_expected(expected);
}

fn draw_states(visit: &mut DrawVisit<'_>) {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = regs_with(0x10d0980000);
    // A uniform AA mask decodes; the refusal below is a decode refusal of the same registers.
    set(&mut regs, 0x28C38, u32::MAX);
    let sel = ColorSelect::of(&regs, 1);
    let modes = crate::gpu::offer_modes::current();
    let cases = [
        (targets::decode_with(&regs, sel, modes), true),
        (Err(targets::refusal::TARGET_SIZE), false),
    ];
    for (scenario, input) in [
        ("assumed_input", premise("draw registers and decoded targets supplied", "native draw state decode")),
        ("varied_operand", varied("decoded draw register domain", "decoded_registers", "register decode")),
    ] {
        for (decoded, accepted) in cases.iter().cloned() {
            let mut evaluation = fixture(visit, DRAW_STATE_DESCENDANTS, scenario, "decoded_registers", input.clone());
            assert_eq!(admit_draw_state(&mut evaluation, decoded).is_ok(), accepted);
        }
    }
}

fn table_extents(visit: &mut DrawVisit<'_>) {
    use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::{indirect, stage_t};
    let cases: [(&str, Result<usize, &'static str>, Result<(), &'static str>); 3] = [
        ("length_refused", Err(refusal::BINDING_MISMATCH), Ok(())),
        ("gate_refused", Ok(4), Err(crate::gpu::native_frame::bindless::TABLE_OVER_LIMIT)),
        ("admitted", Ok(4), Ok(())),
    ];
    for (class, extent, gate) in cases {
        let mut evaluation = visit.exact_guard_evaluation("draw.stage.image_table_extent", 0, Some(class)).unwrap();
        let admitted = admit_table_extent(&mut evaluation, extent, |_| gate);
        assert_eq!(admitted.is_ok(), class == "admitted", "{class}");
    }
    let reads = [(crate::mem::GUEST_BASE, 16)];
    let mut expected = Vec::new();
    indirect::with_fixture_view(|view, _| {
        for stage_name in ["vertex", "pixel"] {
            expected.push(stage_t::expected_input(view, visit.at, TABLE_EXTENT, stage_name, &reads));
            for (class, extent, gate) in cases {
                let mut evaluation = stage_t::ordered_resource_from(
                    visit, view, TABLE_EXTENT, survey::STAGE_TABLE_SHAPE, stage_name, &reads,
                ).expect("an executed writer of the stage's descriptor bytes");
                assert_eq!(admit_table_extent(&mut evaluation, extent, |_| gate).is_ok(), class == "admitted");
            }
        }
    });
    crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::push_unit_expected(expected);
}

/// The stage's descriptor bytes were written by an executed command of the
/// frame: the decision is made under the ordered writer log's answer.
fn ordered_items(visit: &mut DrawVisit<'_>) {
    use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::{indirect, stage_t};
    let mut io = stage();
    let reads = [(crate::mem::GUEST_BASE, 32), (crate::mem::GUEST_BASE + 32, 16)];
    let mut expected = Vec::new();
    indirect::with_fixture_view(|view, _| {
        for stage_name in ["vertex", "pixel"] {
            expected.push(stage_t::expected_input(view, visit.at, RESOURCE_DESCENDANTS, stage_name, &reads));
            for (address_mode, batched, compare) in [(false, false, false), (true, false, false), (false, true, false), (false, false, true)] {
                io.address_mode = address_mode;
                io.batched = batched;
                io.bindings = if compare {
                    vec![tr::Binding { binding: 1, kind: BindingKind::CompareSampler(0) }]
                } else {
                    vec![tr::Binding { binding: 0, kind: BindingKind::SgprData }]
                };
                let mut evaluation = stage_t::ordered_resource_from(
                    visit, view, RESOURCE_DESCENDANTS, DrawRule::new("draw.stage.resource_descendants", "-", "fixture"),
                    stage_name, &reads,
                ).expect("an executed writer of the stage's descriptor bytes");
                let actual = io.admit_stage_items(&mut evaluation);
                assert_eq!(actual.is_ok(), !(address_mode || batched || compare));
            }
            io.address_mode = false;
            io.batched = false;
            io.bindings = vec![tr::Binding { binding: 1, kind: BindingKind::Debug }];
            let mut evaluation = stage_t::ordered_resource_from(
                visit, view, RESOURCE_DESCENDANTS, DrawRule::new("draw.stage.resource_descendants", "-", "fixture"),
                stage_name, &reads,
            ).expect("an executed writer of the stage's descriptor bytes");
            assert!(io.admit_stage_items(&mut evaluation).is_err());
        }
    });
    crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::push_unit_expected(expected);
}

fn samplers(visit: &mut DrawVisit<'_>) {
    use crate::gpu::native_pass::rres_sampler::{self, SamplerCaps};

    let mut io = stage();
    let image = |dst: u32| Tsharp::decode(&[BASE as u32, 0, 0, (9 << 28) | dst, 0, 0, 0, 0]);
    io.sample_uses = vec![(0, 2, true, 1), (1, 2, true, 1)];
    let srgb = ImageUses {
        sample: true,
        degamma: true,
        ..ImageUses::default()
    };
    let mixed = ImageUses {
        no_degamma: true,
        ..srgb
    };
    let pair = PairRow {
        img: 0,
        smp: 2,
        at: 32,
        table: false,
        over_column: 0,
        plain: true,
        compare: true,
    };
    for (word, views, accepted) in [
        (0, [srgb, mixed], true),
        (1 << 20, [srgb, srgb], true),
        (1 << 20, [srgb, mixed], false),
    ] {
        io.resources = vec![
            Resolved::Image(image(0xfac)),
            Resolved::Image(image(0x1a4)),
            Resolved::Sampler([word, 0, 0, 0]),
        ];
        io.image_uses = views.to_vec();
        for (class, kind) in [
            (
                "fixed_sampler",
                SamplerUse::Single {
                    smp: 2,
                    bindless: false,
                },
            ),
            ("paired_sampler", SamplerUse::Pair(&pair)),
        ] {
            for (scenario, input) in [
                (
                    "assumed_input",
                    premise(
                        "identified image views for the translated sampler use",
                        "sampler words and pairing",
                    ),
                ),
                (
                    "varied_operand",
                    varied(
                        "fixed or paired uses of resolved or unresolved image views with their border, type and sRGB facts",
                        class,
                        "sampler and translated use",
                    ),
                ),
            ] {
                let mut evaluation = fixture(visit, SAMPLER_USE, scenario, class, input);
                assert_eq!(
                    io.admit_sampler_use(&mut evaluation, kind).is_ok(),
                    accepted
                );
            }
        }
    }

    for compare in [false, true] {
        let class = if compare {
            "depth_compare"
        } else {
            "ordinary_sample"
        };
        for offered in [false, true] {
            let caps = SamplerCaps {
                mirror_once: offered,
                max_lod_bias: 2.0,
                max_anisotropy: 16.0,
                anisotropy: offered,
                non_seamless: offered,
            };
            // Table 46 defines these field widths. Compare each projection with the
            // existing sampler decoder and keep device/usage facts fixed across it.
            let fields = [
                (0, 0, 3),
                (0, 3, 3),
                (0, 6, 3),
                (0, 9, 3),
                (0, 12, 3),
                (0, 15, 1),
                (0, 20, 1),
                (0, 28, 1),
                (0, 29, 2),
                (0, 31, 1),
                (1, 0, 12),
                (1, 12, 12),
                (2, 0, 14),
                (2, 14, 6),
                (2, 20, 2),
                (2, 22, 2),
                (2, 24, 2),
                (2, 26, 2),
                (3, 30, 2),
            ];
            for (word, shift, bits) in fields {
                for value in 0..(1 << bits) {
                    let mut words = [0, 0xfff << 12, 0, 0];
                    words[word] = (words[word] & !(((1 << bits) - 1) << shift)) | (value << shift);
                    let uses = SampleUses {
                        degamma_view: offered,
                        perf_mod: offered.then_some(7),
                        ..SampleUses::default()
                    };
                    let input = varied(
                        "S# fields and dependent image usage and device limits read by the native decoder",
                        class,
                        "comparison route and fixed remaining fields",
                    );
                    let mut evaluation =
                        fixture(visit, SAMPLER_SPEC, "varied_operand", class, input);
                    let result = admit_sampler_spec(&mut evaluation, &words, compare, caps, uses);
                    assert_eq!(result, rres_sampler::decode_for(words, compare, caps, uses));
                }
            }
        }
    }
}

pub(crate) fn fixdrawsa_batch() -> WitnessBatch {
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let at = At {
        queue: 0,
        submit: 1,
        seq: 2,
        packet: 3,
    };
    let mut visit = DrawVisit {
        at,
        scope: &mut scope,
    };
    blend(&mut visit);
    ranges(&mut visit);
    shader(&mut visit);
    instances(&mut visit);
    programs(&mut visit);
    descriptors(&mut visit);
    items(&mut visit);
    ordered_items(&mut visit);
    empty_buffers(&mut visit);
    storage_stages(&mut visit);
    super::witness_fixm3b3::witnesses(&mut visit);
    table_extents(&mut visit);
    draw_states(&mut visit);
    samplers(&mut visit);
    scope.take_sealed()
}

#[test]
fn fixdrawsa_native_draw_decisions() {
    let batch = fixdrawsa_batch();
    let events: Vec<_> = batch.events().collect();
    for row in [
        BLEND_EQUATION,
        BLEND_OFFER,
        PIXEL_EXECUTION,
        INDEX_BINDING,
        INDEX_BACKING,
        RANGE_SHAPE,
        RANGE_PLACEMENT,
        RANGE_VERSION,
        STAGE_VERSION,
        PIXEL_INVOCATION,
        INSTANCE_LOCATION,
        PROGRAM_BINDINGS,
        PROGRAM_MRT,
        BUFFER_DESCRIPTOR,
        IMAGE_DESCRIPTOR,
        TABLE_DESCRIPTOR,
        SAMPLER_DESCRIPTOR,
        STAGE_ITEMS,
        SAMPLER_USE,
        SAMPLER_SPEC,
    ] {
        for outcome in [rdna::seal::Outcome::Pass, rdna::seal::Outcome::Fail] {
            assert!(
                events
                    .iter()
                    .any(|(event, _, input)| input.row == row && event.outcome() == outcome),
                "missing {outcome:?} for {}",
                row.check
            );
        }
    }
    assert_eq!(std::mem::size_of::<Evaluation<'_, Off>>(), 0);
}

#[test]
fn fixdrawsa_native_replay_adopts_index_binding() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(0);
    let payload = [64, 0, 6, 0];
    for (sized, expected) in [
        (true, Verdict::Done),
        (
            false,
            Verdict::Skip("index_buffer_exact_binding_unavailable"),
        ),
    ] {
        let mut replay = indexed_rig();
        replay.index_base = INDEX_AT;
        replay.sized_index.set(sized);
        let mut strict = indexed_rig();
        strict.index_base = INDEX_AT;
        strict.sized_index.set(sized);
        let (actual, _, mut scope) = replay.shadow_draw(&regs, op::DRAW_INDEX_OFFSET_2, &payload);
        assert_eq!(actual, expected);
        assert_eq!(
            strict.draw(&regs, op::DRAW_INDEX_OFFSET_2, &payload, 1, false),
            actual
        );
        assert_eq!(replay.take(), strict.take());
        let batch = scope.take_sealed();
        let branches: Vec<_> = batch
            .events()
            .filter(|(_, _, input)| input.row == INDEX_BINDING)
            .map(|(event, _, _)| event.branch())
            .collect();
        assert_eq!(
            branches,
            [if sized {
                "draw.index.exact_device_binding.sized"
            } else {
                "draw.index.exact_device_binding.extra_tail"
            }]
        );
    }
}

#[test]
fn fixdrawsa_blend_candidate_requires_selection_and_range_keeps_captured_base() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28780, 1 << 30);
    let select = ColorSelect::of(&regs, 1);
    let (targets, facts) = targets::decode(&regs, select).unwrap();
    let at = At {
        queue: 0,
        submit: 1,
        seq: 2,
        packet: 3,
    };
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let mut visit = DrawVisit {
        at,
        scope: &mut scope,
    };

    state_of_faces_inner::<false, true>(
        &regs,
        &targets,
        &facts,
        select,
        false,
        Some(super::super::super::drawstate::FRONT_FACES_ONLY),
        false,
        Some(&mut visit),
    )
    .unwrap();
    let batch = scope.take_sealed();
    assert!(
        !batch
            .events()
            .any(|(_, _, input)| input.row == BLEND_EQUATION)
    );

    let mut visit = DrawVisit {
        at,
        scope: &mut scope,
    };
    state_of_faces_inner::<false, true>(
        &regs,
        &targets,
        &facts,
        select,
        false,
        None,
        false,
        Some(&mut visit),
    )
    .unwrap();
    for width in [2, 4] {
        survey::missing_index_range_shape(&mut visit, ADDRESS_END - width, width);
        survey::missing_index_range_shape(&mut visit, ADDRESS_END, width);
    }
    let batch = scope.take_sealed();
    assert!(
        batch
            .events()
            .any(|(_, _, input)| input.row == BLEND_EQUATION)
    );
    let range: Vec<_> = batch
        .events()
        .filter(|(_, _, input)| input.row == RANGE_SHAPE)
        .map(|(event, _, input)| (input.class, event.outcome()))
        .collect();
    let expected = [
        ("fits_guest", rdna::seal::Outcome::Pass),
        ("crosses_guest_end", rdna::seal::Outcome::Fail),
        ("base_outside_guest", rdna::seal::Outcome::Fail),
    ];
    assert_eq!(range, [expected, expected].concat());
}
