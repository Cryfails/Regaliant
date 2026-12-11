//! Unit-test witnesses for the native stage translation decisions.
//!
//! Only the native checks can emit these events. The audit does not read the
//! WhatIf report, where a field partition or a proof assumption can also
//! produce a logical result.

use super::*;
use crate::gpu::{
    native_frame::{
        images::NoDiag,
        issue::{allwhy::ReplayCensus, seam::fakes::NoImages},
        regs::Space,
    },
    offer::{Offer, Report},
    offer_modes::Modes,
};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Decision {
    Object,
    Registration,
    DecodeCache,
    Program,
    TableLayout,
    TableResource,
    FormatPlan,
    ObservedFormat,
    VertexSpec,
    PixelSpec,
    PixelCensus,
    PixelMrtClass,
    PopsOffer,
    PopsPrecedence,
    Resources,
    EmptyTable,
    ResourceSpec,
    ImageForm,
    Lowered,
    DeviceOffer,
    PostTranslation,
    Payload,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Input {
    Exact(&'static str),
    Tainted(&'static str),
    Values(&'static str),
    Premise(&'static str),
}

impl Input {
    fn mode(self) -> &'static str {
        match self {
            Self::Exact(_) => "E",
            Self::Tainted(_) => "T",
            Self::Values(_) => "V",
            Self::Premise(_) => "P",
        }
    }
}

pub(super) const PROGRAM_WORDS: &str = "run_all_program_words";
pub(super) const DESCRIPTOR_WORDS: &str = "run_all_descriptor_words";
pub(super) const SCALAR_WORDS: &str = "run_all_scalar_words";
pub(super) const STAGE_FIELDS: &str = "native_stage_register_projection";
pub(super) const SAVED_HEADER: &str = "proven_program_address_and_saved_header";
const FORMAT_FIELDS: &str = "rdna2_formatted_access_lds_tfe_d16";
const CENSUS_POLICY: &str = "native_count_and_census_boolean_policy";
const MRT_FIELD: &str = "gfx103_cb_color_number_type";
const POPS_FIELDS: &str = "gfx103_db_shader_control_and_reported_interlock";
pub(super) const LOWERING_PREMISE: &str = "native_prepared_stage_specialization_and_resources";
pub(super) const POPS_PREMISE: &str = "native_plan_or_resource_refusal";
const DEVICE_REPORT: &str = "emitted_module_and_reported_vulkan_offer";

impl Decision {
    fn exact_input(self) -> Input {
        Input::Exact(match self {
            Self::Program => "registered_saved_program_bytes",
            Self::Resources => "captured_stage_resource_operands",
            Self::Payload => "captured_scalar_load_operands",
            Self::Object => "saved_registry_lookup",
            Self::DecodeCache => "saved_program_and_decode_cache",
            Self::TableLayout | Self::TableResource => "native_analyzed_resources",
            Self::ObservedFormat => "native_format_plan_result",
            Self::EmptyTable => "native_resource_stand_ins",
            Self::ResourceSpec | Self::ImageForm => "native_graphics_resource_specialization",
            Self::PostTranslation => "prepared_stage_translation",
            Self::DeviceOffer => DEVICE_REPORT,
            _ => "exact_native_fixture",
        })
    }
}

use Decision::*;
use Input::{Exact, Premise, Tainted, Values};

const ROWS: &[(&str, Decision, Input)] = &[
    (
        "stage.program.registration",
        Registration,
        Premise(SAVED_HEADER),
    ),
    ("stage.program.bytes", Program, Tainted(PROGRAM_WORDS)),
    ("stage.plan.format", FormatPlan, Values(FORMAT_FIELDS)),
    ("stage.spec", VertexSpec, Values(STAGE_FIELDS)),
    ("stage.resources", Resources, Tainted(DESCRIPTOR_WORDS)),
    (
        "shader.translation.output",
        Lowered,
        Premise(LOWERING_PREMISE),
    ),
    (
        "shader.translation.device_offer",
        DeviceOffer,
        Exact(DEVICE_REPORT),
    ),
    ("stage.payload", Payload, Tainted(SCALAR_WORDS)),
    (
        "site.dfe0db6c2345.1",
        TableLayout,
        Exact("native_analyzed_resources"),
    ),
    (
        "site.1dc1b6550a45.2",
        TableLayout,
        Exact("native_analyzed_resources"),
    ),
    (
        "site.2c6dcbcf3097.1",
        TableResource,
        Exact("native_analyzed_resources"),
    ),
    ("site.41880da2d790.1", PixelCensus, Values(CENSUS_POLICY)),
    ("site.7f9e0e3a691a.1", PixelMrtClass, Values(MRT_FIELD)),
    ("site.c94506ca2482.1", PopsOffer, Values(POPS_FIELDS)),
    ("site.76344439782b.1", VertexSpec, Values(STAGE_FIELDS)),
    ("site.60755f488d84.1", PixelSpec, Values(STAGE_FIELDS)),
    (
        "site.0ad7a1c40140.1",
        Program,
        Exact("registered_saved_program_bytes"),
    ),
    ("site.ba3a5a28ad92.1", PopsPrecedence, Premise(POPS_PREMISE)),
    (
        "site.8a05363d59c6.1",
        Resources,
        Exact("captured_stage_resource_operands"),
    ),
    (
        "site.b4d263650b42.1",
        EmptyTable,
        Exact("native_resource_stand_ins"),
    ),
    (
        "site.d5f72c6890f1.1",
        ResourceSpec,
        Exact("native_graphics_resource_specialization"),
    ),
    (
        "site.d7bfeb832f9f.1",
        ImageForm,
        Exact("native_graphics_resource_specialization"),
    ),
    (
        "site.497449ba4551.1",
        PostTranslation,
        Exact("prepared_stage_translation"),
    ),
    (
        "site.011f09ed1c94.1",
        Payload,
        Exact("captured_scalar_load_operands"),
    ),
    (
        "site.db38f6822cc3.1",
        Object,
        Exact("saved_registry_lookup"),
    ),
    (
        "site.107b9798a078.3",
        Object,
        Exact("saved_registry_lookup"),
    ),
    (
        "site.2b49ed1e7fe5.1",
        DecodeCache,
        Exact("saved_program_and_decode_cache"),
    ),
    (
        "site.8fb6a63f63b4.1",
        ObservedFormat,
        Exact("native_format_plan_result"),
    ),
];

pub(crate) fn owns_catalogue_rule(id: &str, mode: &str, decision: &str) -> bool {
    ROWS.iter().any(|&(row, predicate, input)| {
        id == row && mode == input.mode() && decision == format!("{predicate:?}")
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Branch {
    Accept,
    Refuse,
    Float,
    Sint,
    Uint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Hit {
    predicate: Decision,
    branch: Branch,
    accepted: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Witness {
    hit: Hit,
    input: Input,
}

#[derive(Default)]
struct Audit {
    witnesses: BTreeSet<Witness>,
    pending: Vec<(Decision, Vec<Hit>)>,
}

thread_local! {
    static WITNESSES: RefCell<Option<Audit>> = const { RefCell::new(None) };
}

pub(super) fn observe(predicate: Decision, accepted: bool) {
    let branch = if accepted {
        Branch::Accept
    } else {
        Branch::Refuse
    };
    hit(Hit {
        predicate,
        branch,
        accepted: Some(accepted),
    });
}

pub(super) fn observe_mrt(class: u8) {
    let branch = match class {
        0 => Branch::Float,
        1 => Branch::Sint,
        2 => Branch::Uint,
        _ => panic!("unmodelled MRT disposition {class}"),
    };
    hit(Hit {
        predicate: PixelMrtClass,
        branch,
        accepted: None,
    });
}

fn hit(hit: Hit) {
    WITNESSES.with_borrow_mut(|audit| {
        let Some(audit) = audit else { return };
        if let Some((_, hits)) = audit
            .pending
            .iter_mut()
            .rev()
            .find(|(d, _)| *d == hit.predicate)
        {
            hits.push(hit);
        } else {
            audit.witnesses.insert(Witness {
                hit,
                input: hit.predicate.exact_input(),
            });
        }
    });
}

/// Attach evidence only to native events produced during this call. A
/// missing source discards the pending event. In particular, an exact
/// result from a synthetic arena gap cannot qualify as a run-all read.
pub(super) fn with_input<T>(
    predicate: Decision,
    run: impl FnOnce() -> T,
    evidence: impl FnOnce(&T) -> Option<Input>,
) -> T {
    let active = WITNESSES.with_borrow_mut(|audit| {
        audit.as_mut().is_some_and(|audit| {
            audit.pending.push((predicate, Vec::new()));
            true
        })
    });
    let value = run();
    if active {
        let input = evidence(&value);
        WITNESSES.with_borrow_mut(|audit| {
            let audit = audit.as_mut().unwrap();
            let (expected, hits) = audit.pending.pop().unwrap();
            assert_eq!(expected, predicate);
            if let Some(input) = input {
                audit
                    .witnesses
                    .extend(hits.into_iter().map(|hit| Witness { hit, input }));
            }
        });
    }
    value
}

fn capture(fixture: impl FnOnce()) -> BTreeSet<Witness> {
    WITNESSES.with_borrow_mut(|audit| assert!(audit.replace(Audit::default()).is_none()));
    fixture();
    let audit = WITNESSES.with_borrow_mut(|audit| audit.take().unwrap());
    assert!(audit.pending.is_empty());
    audit.witnesses
}

fn with_source<T>(predicate: Decision, input: Input, run: impl FnOnce() -> T) -> T {
    with_input(predicate, run, |_| Some(input))
}

fn witness_pair(seen: &BTreeSet<Witness>, predicate: Decision, input: Input) -> bool {
    let visited = |branch, accepted| {
        seen.contains(&Witness {
            hit: Hit {
                predicate,
                branch,
                accepted,
            },
            input,
        })
    };
    match predicate {
        PixelMrtClass => [Branch::Float, Branch::Sint, Branch::Uint]
            .into_iter()
            .all(|branch| visited(branch, None)),
        _ => visited(Branch::Accept, Some(true)) && visited(Branch::Refuse, Some(false)),
    }
}

const PROGRAM: u64 = 0x1000;
const DATA: u64 = 0x2000;
// AMD RDNA2 ISA, SOPP and MUBUF (offset 12, SOFFSET inline zero).
const END: u32 = 0xbf81_0000;
const BUFFER_READ: [u32; 3] = [0xe030_000c, 0x8000_0000, END];
// AMD RDNA2 ISA, SMEM s_load_dword s8, s[0:1], 16.
const SCALAR_READ: [u32; 5] = [0xf400_0200, 0xfa00_0010, 0xbf8c_c07f, 0x7e04_0208, END];

fn opcode(table: &[(u16, &str)], name: &str) -> u32 {
    u32::from(
        table
            .iter()
            .find(|(_, n)| n.split('/').next() == Some(name))
            .unwrap()
            .0,
    )
}

fn image_load() -> u32 {
    (0x3c << 26) | (opcode(rdna::tables::MIMG, "image_load") << 18) | (0xf << 8) | (1 << 3)
}

fn formatted_load() -> u32 {
    0xe000_000c | (opcode(rdna::tables::MUBUF, "buffer_load_format_x") << 18)
}

struct Memory<'a> {
    words: &'a [u32],
    data: Option<&'a [u32]>,
    device_data: bool,
}

impl Arena for Memory<'_> {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        let source = if r.base >= DATA {
            self.data.ok_or("fixture_no_data")?
        } else {
            self.words
        };
        let base = if r.base >= DATA { DATA } else { PROGRAM };
        let offset = r.base.checked_sub(base).ok_or("fixture_no_range")?;
        if r.len > 4 * source.len() as u64 || offset > 4 * source.len() as u64 - r.len {
            return Err("fixture_no_range");
        }
        Ok(BufRef {
            buffer: ash::vk::Buffer::null(),
            offset,
            len: r.len,
        })
    }

    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let offset = self.locate(r)?.offset as usize;
        if self.gpu_written(r) {
            return Err(cs_refusal::DESC_GPU_WRITTEN_LOAD);
        }
        let words = if r.base >= DATA {
            self.data.unwrap()
        } else {
            self.words
        };
        for (position, byte) in out.iter_mut().enumerate() {
            let i = offset + position;
            *byte = words[i / 4].to_le_bytes()[i % 4];
        }
        Ok(())
    }

    fn save_hole(&self, _: GuestRange) -> Option<&str> {
        None
    }

    fn gpu_written(&self, r: GuestRange) -> bool {
        self.device_data && r.base >= DATA
    }
}

impl Memory<'_> {
    fn stage_mem(&self) -> StageMem<'_> {
        StageMem {
            arena: self,
            images: &NoImages,
            sub: None,
            shaders: None,
        }
    }
}

struct ObjectHost {
    words: usize,
    available: bool,
}

impl ProgramRegistry for ObjectHost {
    fn epoch(&self) -> u64 {
        0
    }

    fn lookup(&self, _: u64) -> Lookup {
        Lookup::Registered {
            number: 1,
            size: self.words * 4,
        }
    }
}

impl StageObjects for ObjectHost {
    fn object(&self, _: u64) -> StageObject {
        StageObject::Absent
    }

    fn inspect(&self, addr: u64) -> Option<(StageObject, Lookup)> {
        self.available
            .then(|| (self.object(addr), self.lookup(addr)))
    }

    fn record(&self, _: u64, _: u32) -> Result<Vec<u8>, &'static str> {
        Err("fixture_no_header")
    }
}

fn stages_for<C: Census>(words: &[u32], available: bool, device: DeviceFacts) -> NativeStages<C> {
    let host = Arc::new(ObjectHost {
        words: words.len(),
        available,
    });
    NativeStages::with_objects(false, device, host.clone(), host)
}

fn code(words: &[u32]) -> Arc<Code> {
    NativeStages::<NoDiag>::decode_words(words.to_vec(), content_hash(words)).unwrap()
}

fn pixel_regs(user: &[u32]) -> Regs {
    let mut regs = iface_baseline();
    regs.set(Space::Sh, PS_PGM_LO, (PROGRAM >> 8) as u32);
    regs.set(
        Space::Sh,
        PS_RSRC2,
        sh(&regs, PS_RSRC2) | (user.len() as u32) << 1,
    );
    for (word, value) in user.iter().enumerate() {
        regs.set(Space::Sh, PS_USER_DATA + word as u32, *value);
    }
    regs
}

fn write_ctx(regs: &mut Regs, register: u32, value: u32) {
    assert!(regs.write_by_addr(register, value));
}

fn branch_fixtures() {
    let memory = Memory {
        words: &[END],
        data: None,
        device_data: false,
    };
    let mem = memory.stage_mem();
    let regs = pixel_regs(&[]);
    let mut stages = stages_for::<NoDiag>(memory.words, true, DeviceFacts::default());
    assert!(stages.inspect_object(PROGRAM).is_some());
    assert!(
        stages_for::<NoDiag>(memory.words, false, DeviceFacts::default())
            .inspect_object(PROGRAM)
            .is_none()
    );
    let lookup = stages.registry.lookup(PROGRAM);
    assert!(stages.observe_program(&mem, PROGRAM, lookup).is_ok());
    let pre = stages
        .stage_pre(StageKind::Fragment, &regs, &mem, PROGRAM, None)
        .unwrap();
    assert!(stages.observe_program(&mem, PROGRAM, lookup).is_ok());
    // Force a hash hit for different known bytes without finding a real
    // collision. The native survey still takes the re-decode branch.
    assert!(
        stages
            .cached_observed_code(content_hash(&[END]), &[0xbf80_0000, END])
            .is_none()
    );
    assert!(stages.stage_post(pre).is_ok());
    assert!(
        stages
            .stage_pre(StageKind::Fragment, &regs, &mem, DATA, None)
            .is_err()
    );

    assert!(stages.vertex_spec(&regs, None).is_ok());
    let mut bad_vertex = regs.clone();
    write_ctx(&mut bad_vertex, VGT_SHADER_STAGES_EN, 0);
    assert_eq!(
        stages.vertex_spec(&bad_vertex, None).unwrap_err().detail,
        LEGACY_STAGE_ENABLED
    );
    let replay = stages_for::<ReplayCensus>(memory.words, true, DeviceFacts::default());
    assert!(replay.pixel_spec_impl::<false>(&regs, &Modes::NONE).is_ok());
    // COUNT=false in the shadow for both the census and no-census policies.
    assert!(stages.pixel_spec_impl::<false>(&regs, &Modes::NONE).is_ok());
    // COUNT and C::ENABLED are the two Boolean policy inputs. All four
    // combinations reach the real census selector with the same registers.
    with_source(PixelCensus, Values(CENSUS_POLICY), || {
        assert!(replay.pixel_spec_impl::<true>(&regs, &Modes::NONE).is_ok());
        assert!(replay.pixel_spec_impl::<false>(&regs, &Modes::NONE).is_ok());
        assert!(stages.pixel_spec_impl::<true>(&regs, &Modes::NONE).is_ok());
        assert!(stages.pixel_spec_impl::<false>(&regs, &Modes::NONE).is_ok());
    });

    with_source(PixelMrtClass, Values(MRT_FIELD), || {
        for coding in 0..8 {
            assert_eq!(
                pixel_mrt_class(coding << 8),
                [0, 0, 0, 0, 2, 1, 0, 0][coding as usize]
            );
        }
    });
    let mut ordered = regs.clone();
    write_ctx(&mut ordered, DB_SHADER_CONTROL, 1 << 16);
    let supports_pops = stages_for::<NoDiag>(
        memory.words,
        true,
        DeviceFacts {
            pixel_interlock: true,
            ..Default::default()
        },
    );
    assert!(
        supports_pops
            .pixel_spec_impl::<false>(&ordered, &Modes::NONE)
            .unwrap()
            .pops_interlock
    );
    assert_eq!(
        stages
            .pixel_spec_impl::<false>(&ordered, &Modes::NONE)
            .unwrap_err()
            .detail,
        targets::refusal::PS_OVERLAP_ORDER_UNOFFERED
    );

    with_source(PopsOffer, Values(POPS_FIELDS), || {
        // POPS/overlap mode and sample count consume five bits, and the
        // device offers pixel interlock or does not.
        for bits in 0..32 {
            let word = ((bits & 3) << 16) | ((bits >> 2) << 20);
            for interlock in [false, true] {
                assert_eq!(
                    pixel_pops(word, interlock),
                    targets::pops_form(word, interlock)
                );
            }
        }
    });

    with_source(FormatPlan, Values(FORMAT_FIELDS), || {
        // The native format plan only refuses for LDS, TFE or D16. Every
        // other operand changes the selected form after those guards.
        for flags in 0..8 {
            let lds = flags & 1 != 0;
            let tfe = flags & 2 != 0;
            let d16 = flags & 4 != 0;
            let op = if d16 {
                "buffer_load_format_d16_x"
            } else {
                "buffer_load_format_x"
            };
            let expected = if lds || tfe {
                Some(translate::fmtplan::refusal::LDS_TFE)
            } else if d16 {
                Some(translate::fmtplan::refusal::D16)
            } else {
                None
            };
            for user_base in [0, NGG_USER_BASE] {
                let words = [
                    0xe000_000c | (opcode(rdna::tables::MUBUF, op) << 18) | (u32::from(lds) << 16),
                    0x8000_0000 | (u32::from(tfe) << 23) | (u32::from(user_base / 4) << 16),
                    END,
                ];
                let plan = NativeStages::<NoDiag>::make_plan(&code(&words), 4, user_base).unwrap();
                assert_eq!(plan.fmt.as_ref().err().copied(), expected);
                assert_eq!(observed_format_refusal(&plan), expected);
            }
        }
    });

    let table = [
        0xf40c_0200,
        0x0400_0000,
        0xbf8c_c07f,
        image_load(),
        4 << 8 | 2 << 16,
        END,
    ];
    // The second resource is a V# in s[4:7]; the image table's pointer is
    // in s[0:1]. Both arise from RDNA2 SMEM, MIMG and MUBUF decoding.
    let mixed = [
        table[0],
        table[1],
        table[2],
        table[3],
        table[4],
        BUFFER_READ[0],
        BUFFER_READ[1] | 1 << 16,
        END,
    ];
    let mixed_plan = NativeStages::<NoDiag>::make_plan(&code(&mixed), 8, 0).unwrap();
    assert!(mixed_plan.table_layouts.iter().any(Option::is_some));
    assert!(mixed_plan.table_layouts.iter().any(Option::is_none));
    let table_memory = Memory {
        words: &table,
        data: None,
        device_data: false,
    };
    let user = [DATA as u32, 0, 0];
    let table_regs = pixel_regs(&user);
    let table_mem = table_memory.stage_mem();
    let mut table_stages = stages_for::<NoDiag>(&table, true, DeviceFacts::default());
    assert_eq!(
        table_stages
            .stage_pre(StageKind::Fragment, &table_regs, &table_mem, PROGRAM, None)
            .err()
            .unwrap()
            .detail,
        cs_refusal::IMAGE_TABLE_EXTENT
    );
    table_stages.run_all = true;
    assert!(
        table_stages
            .stage_pre(StageKind::Fragment, &table_regs, &table_mem, PROGRAM, None)
            .unwrap()
            .spec
            .bindless
    );

    let image = code(&[image_load(), 4 << 8, END]);
    let image_plan = NativeStages::<NoDiag>::make_plan(&image, 8, 0).unwrap();
    for (dim, accepted) in [(ImageDim::D2, true), (ImageDim::D3, false)] {
        let mut spec = stages
            .pixel_spec_impl::<false>(&regs, &Modes::NONE)
            .unwrap();
        spec.resources = vec![ResSpec::Image {
            dim,
            class: NumClass::Float,
            depth: false,
        }];
        assert_eq!(
            stages
                .finish_stage_spec(&regs, &image, &image_plan, &mut spec)
                .is_ok(),
            accepted
        );
    }

    let words = [formatted_load() | 1 << 16, 0x8000_0000, END];
    let fmt_mem = Memory {
        words: &words,
        data: None,
        device_data: false,
    };
    let mut fmt_stages = stages_for::<NoDiag>(&words, true, DeviceFacts::default());
    let vsharp = [DATA as u32, 0, 64, 3 << 28];
    assert_eq!(
        fmt_stages
            .stage_pre(
                StageKind::Fragment,
                &pixel_regs(&vsharp),
                &fmt_mem.stage_mem(),
                PROGRAM,
                None
            )
            .err()
            .unwrap()
            .detail,
        translate::fmtplan::refusal::LDS_TFE
    );

    let bad_lower = [0xbf91_0007, END]; // SOPP SENDMSGHALT with ordered-pixel message.
    let memory = Memory {
        words: &bad_lower,
        data: None,
        device_data: false,
    };
    let mut rejected = stages_for::<NoDiag>(&bad_lower, true, DeviceFacts::default());
    let pre = rejected
        .stage_pre(
            StageKind::Fragment,
            &regs,
            &memory.stage_mem(),
            PROGRAM,
            None,
        )
        .unwrap();
    assert!(rejected.stage_post(pre).is_err());

    // The native fragment module declares the RSRC1 float mode even for
    // S_ENDPGM. The offer's test fixture includes the Vulkan float-control
    // properties as well as the features. Change one declared requirement.
    let report = Report::everything();
    let mut deprived = report.clone();
    deprived.limits.shader_float_controls[3] = 0; // shaderRoundingModeRTEFloat32
    let offered = Offer::from_report(report);
    let missing = Offer::from_report(deprived);
    let spec = stages
        .pixel_spec_impl::<false>(&regs, &Modes::NONE)
        .unwrap();
    let end = code(&[END]);
    let plan = Plan::default();
    let out = lower_stage(&end.insts, &plan, &spec).unwrap();
    stage_translation_offer(
        &out.spirv,
        StageKind::Fragment,
        &plan,
        Some(&offered),
        Some(&offered),
    )
    .expect("the report offers every emitted declaration");
    assert_eq!(
        stage_translation_offer(
            &out.spirv,
            StageKind::Fragment,
            &plan,
            Some(&missing),
            Some(&offered)
        )
        .unwrap_err()
        .detail,
        "capability_not_offered(RoundingModeRTE)"
    );

    let scalar = code(&SCALAR_READ);
    let scalar_plan = NativeStages::<NoDiag>::make_plan(&scalar, 2, 0).unwrap();
    assert_eq!(scalar_plan.plan.loads.len(), 1);
    for (data, gpu) in [
        (None, false),
        (Some(&[0, 0, 0, 0, 7][..]), false),
        (Some(&[0, 0, 0, 0, 7][..]), true),
    ] {
        let mem = Memory {
            words: &SCALAR_READ,
            data,
            device_data: gpu,
        };
        let guest = Guest {
            arena: &mem,
            stale: &Default::default(),
            unrun: None,
            blanket: false,
            log: None,
            sub: None,
            lax: None,
            watch: (),
        };
        let block = stage_payload(NativeStages::<NoDiag>::sgpr_block(
            &guest,
            &scalar_plan.plan,
            &[DATA as u32, 0],
            PROGRAM,
            None,
        ));
        assert_eq!(block.is_ok(), data.is_some());
        if let Ok(block) = block {
            assert_eq!(!block.loads.is_empty(), gpu);
        }
    }

    // A resource error invokes precedence. With no POPS instruction the
    // original error survives. With S_ENDPGM_ORDERED_PS_DONE and no guarded
    // sequence the native precedence rule replaces the original error.
    for ordered_end in [false, true] {
        let mut words = BUFFER_READ;
        if ordered_end {
            words[2] = 0xbf9e_0000;
        }
        let memory = Memory {
            words: &words,
            data: None,
            device_data: false,
        };
        let mut stages = stages_for::<NoDiag>(&words, true, DeviceFacts::default());
        let mut invalid = vsharp;
        invalid[3] |= 3 << 30;
        let result = stages.stage_pre(
            StageKind::Fragment,
            &pixel_regs(&invalid),
            &memory.stage_mem(),
            PROGRAM,
            None,
        );
        let error = result.err().unwrap();
        if ordered_end {
            assert_eq!(error.detail, translate::pops::COLLISION_STATE);
        } else {
            assert_ne!(error.detail, translate::pops::COLLISION_STATE);
        }
    }
}

fn tainted_scalar_pointer_fixture() {
    use super::super::issue::seam::Unrun;
    use rdna::analysis::{Ptr, ScalarLoad};

    let plan = Plan {
        loads: vec![ScalarLoad {
            ptr: Ptr::Mem(Box::new(Ptr::User(0)), 0),
            offset: 0,
            dwords: 1,
        }],
        ..Default::default()
    };
    let mut book = Unrun {
        run_all: true,
        ..Default::default()
    };
    book.note(GuestRange { base: DATA, len: 8 });
    for (upper, accepted) in [(0, true), (0x0001_0000, false)] {
        let words = [DATA as u32 + 16, upper, 0, 0, 47];
        let arena = Memory {
            words: &[END],
            data: Some(&words),
            device_data: false,
        };
        let taint = RefCell::new(Vec::new());
        let strict = Guest {
            arena: &arena,
            stale: &Default::default(),
            unrun: Some(super::super::issue::seam::BookRef::Plain(&book)),
            blanket: false,
            log: None,
            sub: None,
            lax: None,
            watch: (),
        };
        let user = [DATA as u32, 0];
        assert_eq!(
            NativeStages::<NoDiag>::sgpr_block(&strict, &plan, &user, PROGRAM, None)
                .err()
                .unwrap()
                .detail,
            cs_refusal::UNRUN_WRITER_READ
        );
        let run_all = Guest {
            lax: Some(&taint),
            ..strict
        };
        let outcome = with_input(
            Payload,
            || {
                stage_payload(NativeStages::<NoDiag>::sgpr_block(
                    &run_all, &plan, &user, PROGRAM, None,
                ))
            },
            |_| {
                assert_eq!(
                    *taint.borrow(),
                    [
                        (DATA, cs_refusal::UNRUN_WRITER_READ),
                        (DATA + 4, cs_refusal::UNRUN_WRITER_READ)
                    ]
                );
                Some(Tainted(SCALAR_WORDS))
            },
        );
        assert_eq!(outcome.is_ok(), accepted);
    }
}

pub(crate) fn translation_refusal_audit_visits_deciding_branches() -> Vec<String> {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let seen = capture(|| {
        branch_fixtures();
        super::wiftrans::tests::audit_stage_register_domain();
        super::wiftrans::tests::program_byte_sample_uses_command_version_or_actual_run_all_view();
        super::wiftrans::tests::resource_and_scalar_samples_use_retained_words_and_refuse_a_real_gap();
        tainted_scalar_pointer_fixture();
        for object in super::super::issue::sched::replay_shader_header_fixtures() {
            with_source(Registration, Premise(SAVED_HEADER), || {
                predicate::registration(object)
            });
        }
    });
    let catalogue = include_str!("../issue/allwhy/catalogue/wiftrans.tsv");
    let mut missing = Vec::new();
    for &(row, predicate, input) in ROWS {
        let check = format!("decision:{predicate:?}");
        if !catalogue.lines().any(|line| {
            let fields: Vec<_> = line.split('\t').collect();
            fields[1] == row && fields[3] == input.mode() && fields[5] == check
        }) {
            missing.push(format!("{row}: expected catalogue mode {} and {check}", input.mode()));
        }
        if row == "stage.spec" && !witness_pair(&seen, PixelSpec, input) {
            missing.push(format!("{row}: missing pixel field-domain pair"));
        }
        if !witness_pair(&seen, predicate, input) {
            let observed = seen.iter().filter(|w| w.hit.predicate == predicate).collect::<Vec<_>>();
            missing.push(format!("{row}: missing {predicate:?} branches with {input:?}; observed {observed:?}"));
        }
    }
    missing
}

#[test]
fn graphics_descriptor_domain_reaches_both_resource_resolution_branches() {
    let seen = capture(super::wiftrans::tests::graphics_descriptor_domain_fixtures);
    assert!(witness_pair(&seen, Resources, Values("graphics_descriptor_checked_fields_domain")));
}

#[test]
fn translation_audit_requires_the_same_decision_and_prescribed_source_on_each_branch() {
    let input = Tainted(PROGRAM_WORDS);
    let seen = capture(|| {
        with_source(Program, input, || observe(Program, true));
        observe(Program, false); // Exact words are inadmissible for T.
        with_source(Program, Tainted(SCALAR_WORDS), || observe(Program, false));
        with_source(Resources, input, || observe(Resources, false));
        with_source(Program, Values("word_encoding_only"), || {});
        hit(Hit {
            predicate: Program,
            branch: Branch::Refuse,
            accepted: Some(true),
        });
    });
    assert!(!witness_pair(&seen, Program, input));
    let mut wrong_branch = seen.clone();
    wrong_branch.insert(Witness {
        hit: Hit {
            predicate: Program,
            branch: Branch::Refuse,
            accepted: Some(true),
        },
        input,
    });
    assert!(!witness_pair(&wrong_branch, Program, input));
    let mut pair = seen;
    pair.extend(capture(|| {
        with_source(Program, input, || observe(Program, false))
    }));
    assert!(witness_pair(&pair, Program, input));
}
