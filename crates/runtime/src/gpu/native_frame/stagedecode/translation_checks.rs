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

const ROWS: &[(&str, Decision, &str)] = &[
    ("stage.program.bytes", Decision::Program, "T"),
    ("stage.plan.format", Decision::FormatPlan, "V"),
    ("stage.spec", Decision::VertexSpec, "V"),
    ("stage.resources", Decision::Resources, "T"),
    ("shader.translation.output", Decision::Lowered, "P"),
    (
        "shader.translation.device_offer",
        Decision::DeviceOffer,
        "E",
    ),
    ("stage.payload", Decision::Payload, "T"),
    ("site.dfe0db6c2345.1", Decision::TableLayout, "E"),
    ("site.1dc1b6550a45.2", Decision::TableLayout, "E"),
    ("site.2c6dcbcf3097.1", Decision::TableResource, "E"),
    ("site.41880da2d790.1", Decision::PixelCensus, "V"),
    ("site.7f9e0e3a691a.1", Decision::PixelMrtClass, "V"),
    ("site.c94506ca2482.1", Decision::PopsOffer, "V"),
    ("site.76344439782b.1", Decision::VertexSpec, "V"),
    ("site.60755f488d84.1", Decision::PixelSpec, "V"),
    ("site.0ad7a1c40140.1", Decision::Program, "E"),
    ("site.ba3a5a28ad92.1", Decision::PopsPrecedence, "P"),
    ("site.8a05363d59c6.1", Decision::Resources, "E"),
    ("site.b4d263650b42.1", Decision::EmptyTable, "E"),
    ("site.d5f72c6890f1.1", Decision::ResourceSpec, "E"),
    ("site.d7bfeb832f9f.1", Decision::ImageForm, "E"),
    ("site.497449ba4551.1", Decision::PostTranslation, "E"),
    ("site.011f09ed1c94.1", Decision::Payload, "E"),
    ("site.db38f6822cc3.1", Decision::Object, "E"),
    ("site.107b9798a078.3", Decision::Object, "E"),
    ("site.2b49ed1e7fe5.1", Decision::DecodeCache, "E"),
    ("site.8fb6a63f63b4.1", Decision::ObservedFormat, "E"),
];

pub(crate) fn owns_catalogue_rule(id: &str, mode: &str, decision: &str) -> bool {
    ROWS.iter().any(|&(row, predicate, required_mode)| {
        id == row && mode == required_mode && decision == format!("{predicate:?}")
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
struct Witness {
    predicate: Decision,
    branch: Branch,
    accepted: Option<bool>,
}

thread_local! {
    static WITNESSES: RefCell<Option<BTreeSet<Witness>>> = const { RefCell::new(None) };
}

pub(super) fn observe(predicate: Decision, accepted: bool) {
    let branch = if accepted {
        Branch::Accept
    } else {
        Branch::Refuse
    };
    hit(Witness {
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
    hit(Witness {
        predicate: Decision::PixelMrtClass,
        branch,
        accepted: None,
    });
}

fn hit(witness: Witness) {
    WITNESSES.with_borrow_mut(|events| {
        if let Some(events) = events {
            events.insert(witness);
        }
    });
}

fn capture(fixture: impl FnOnce()) -> BTreeSet<Witness> {
    WITNESSES.with_borrow_mut(|events| assert!(events.replace(BTreeSet::new()).is_none()));
    fixture();
    WITNESSES.with_borrow_mut(|events| events.take().unwrap())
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

    for coding in 0..8 {
        assert_eq!(
            pixel_mrt_class(coding << 8),
            [0, 0, 0, 0, 2, 1, 0, 0][coding as usize]
        );
    }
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

    for (lds, tfe) in [(false, false), (false, true), (true, false), (true, true)] {
        let words = [
            formatted_load() | (u32::from(lds) << 16),
            0x8000_0000 | (u32::from(tfe) << 23),
            END,
        ];
        let plan = NativeStages::<NoDiag>::make_plan(&code(&words), 4, 0).unwrap();
        assert_eq!(
            plan.fmt.as_ref().err().copied(),
            (lds || tfe).then_some(translate::fmtplan::refusal::LDS_TFE)
        );
        assert_eq!(
            observed_format_refusal(&plan),
            plan.fmt.as_ref().err().copied()
        );
    }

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

#[test]
fn translation_refusal_audit_visits_deciding_branches() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let seen = capture(branch_fixtures);
    let catalogue = include_str!("../issue/allwhy/catalogue/wiftrans.tsv");
    for (row, predicate, mode) in ROWS {
        let check = format!("decision:{predicate:?}");
        assert!(
            catalogue.lines().any(|line| {
                let fields: Vec<_> = line.split('\t').collect();
                fields[1] == *row && fields[3] == *mode && fields[5] == check
            }),
            "missing catalogue entry for {row}"
        );
        assert!(
            seen.iter().any(|w| w.predicate == *predicate),
            "missing native decision for {row}"
        );
    }
    use Decision::*;
    for predicate in [
        Object,
        DecodeCache,
        Program,
        TableLayout,
        TableResource,
        FormatPlan,
        ObservedFormat,
        VertexSpec,
        PixelSpec,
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
    ] {
        for (branch, accepted) in [(Branch::Accept, true), (Branch::Refuse, false)] {
            assert!(
                seen.contains(&Witness {
                    predicate,
                    branch,
                    accepted: Some(accepted)
                }),
                "missing {predicate:?} {branch:?}"
            );
        }
    }
    assert_eq!(
        seen.iter()
            .filter(|w| w.predicate == PixelCensus)
            .copied()
            .collect::<Vec<_>>(),
        [Witness {
            predicate: PixelCensus,
            branch: Branch::Refuse,
            accepted: Some(false)
        }]
    );
    for branch in [Branch::Float, Branch::Sint, Branch::Uint] {
        assert!(seen.contains(&Witness {
            predicate: PixelMrtClass,
            branch,
            accepted: None
        }));
    }
}
