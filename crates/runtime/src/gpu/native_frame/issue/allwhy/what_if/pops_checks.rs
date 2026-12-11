//! Fixture inputs for the shared POPS and LOD seal audit.

use crate::gpu::native_frame::{
    regs::Space,
    stagedecode::{DeviceFacts, NativeStages, common_spec_of, iface_baseline},
};
use crate::gpu::offer_modes::Modes;
use crate::seal_audit::{Direction, DomainProof, Row};
use rdna::analysis::{ResKind, Seeds};
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};
use rdna::translate::{
    self, ImageDim, NumClass, RSRC2_LOAD_COLLISION_WAVEID as WAVE,
    RSRC2_LOAD_INTRAWAVE_COLLISION as QUAD, ResSpec, SgFrame, Stage, lodfeed, pops,
};

const CROSSWALK: &str = include_str!("../catalogue/wiftrans.seal.tsv");
mod protocol;
const COLLISION: &str = "site.c46f020341c4.1";
const DELIVERY: &str = "site.f41b53c0c61c.1";
const LOD_OFFSET: &str = "site.f43a5afb3b55.1";
const TABLE_WRITE: &str = "site.73ffe8423270.1";
const VALID_USE: &str = "site.6be303bbd1c4.1";
const START_PHASE: &str = "site.785eb2f9315a.3";
const COMPLETED: &str = "site.785eb2f9315a.10";
const COLLISION_CLASSES: &[(&str, &str)] = &[("pixel", "packed-collision-inputs")];
const LOD_CLASSES: &[(&str, &str)] = &[("lod", "admitted-table-pc")];
const VALID_USE_CLASSES: &[(&str, &str)] = &[("protocol", "ordinary-or-unique-release")];
const START_CLASSES: &[(&str, &str)] = &[("protocol", "entry-before-interlock")];
const COMPLETED_CLASSES: &[(&str, &str)] = &[("protocol", "reaches-completed-release")];
const PIXEL_PREMISES: &str = "Decoded pixel spec, user data starts at s0 and is clamped to 32, WAVE_CNT_EN is refused, and POPS preparation reaches the collision slot range test";
const LOD_PREMISES: &str =
    "The native LOD emitter reached an admitted image table lookup after allocating offsets";
const VALID_USE_PREMISES: &str =
    "The native POPS read checker reached an instruction outside the removed wait";
const START_PREMISES: &str = "The native POPS boundary walk reached the declared interlock body";
const COMPLETED_PREMISES: &str =
    "The native POPS boundary walk reached completion with a proved forward graph";

fn owns(check: &str) -> bool {
    matches!(
        check,
        COLLISION | DELIVERY | LOD_OFFSET | TABLE_WRITE | VALID_USE | START_PHASE | COMPLETED
    )
}

fn keys<'a>(rows: &'a [Row<'static>], check: &str) -> &'a Row<'static> {
    rows.iter()
        .find(|row| row.key.check == check)
        .expect("missing catalogue guard")
}

fn input(
    row: RowKey<'static>,
    scenario: &'static str,
    class: &'static str,
    case: u64,
    provenance: Provenance,
) -> Input {
    Input {
        row,
        scenario,
        class,
        occurrence: Occurrence {
            command: case,
            version: 0,
            generation: 0,
        },
        run: Run::Fixture,
        provenance,
        device_offer: 0,
        specialization: "native fixture specialization",
    }
}

fn varied(domain: &'static str, class: &'static str, preserved: &'static str) -> Provenance {
    Provenance::Varied {
        domain,
        representative: class,
        preserved,
    }
}

fn walk_collision_inputs(mut visit: impl FnMut(u64, &translate::Spec, bool)) -> bool {
    // Mesa gfx103: SPI_SHADER_PGM_RSRC2_PS is SH register 0x2c0b,
    // SPI_PS_IN_CONTROL is context register 0xa1b6.
    // RDNA2 ISA §3.12.2 describes packing after the one system word.
    const PS_RSRC2: u32 = 0x19ab + 0x1260 - 0x2c00;
    const PS_IN_CONTROL: u32 = 0x1b6;
    let stages = NativeStages::with_device(false, DeviceFacts::default());
    let mut regs = iface_baseline();
    for wave64 in [false, true] {
        assert!(regs.set(Space::Ctx, PS_IN_CONTROL, u32::from(!wave64) << 15));
        for count in 0..64u32 {
            for (index, loads) in [0, WAVE, QUAD, WAVE | QUAD].into_iter().enumerate() {
                let rsrc2 = (count & 31) << 1 | (count >> 5) << 27 | loads;
                assert!(regs.set(Space::Sh, PS_RSRC2, rsrc2));
                let spec = stages
                    .pixel_spec_with(&regs, &Modes::NONE)
                    .map_err(|reason| reason.detail)
                    .unwrap();
                let first = count.min(32) + 1;
                let (wave, quad) = translate::ps_collision_sgprs(&spec);
                if (spec.user_base, spec.user_sgprs, spec.wave64)
                    != (0, count.min(32) as u16, wave64)
                    || wave != (loads & WAVE != 0).then_some(first)
                    || quad != (loads & QUAD != 0).then_some(first + u32::from(wave.is_some()))
                    || wave
                        .into_iter()
                        .chain(quad)
                        .any(|slot| slot > 34 || slot >= u32::from(rdna::OP_VCC_LO))
                {
                    return false;
                }
                visit(
                    (u64::from(wave64) * 64 + u64::from(count)) * 4 + index as u64,
                    &spec,
                    loads != 0,
                );
            }
        }
    }
    assert!(regs.set(Space::Sh, PS_RSRC2, 1 << 7));
    stages
        .pixel_spec_with(&regs, &Modes::NONE)
        .err()
        .map(|why| why.detail)
        == Some("ps_rsrc_bits")
}

fn collision_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == COLLISION_CLASSES
        && premises == PIXEL_PREMISES
        && walk_collision_inputs(|_, _, _| {})
}

pub(super) fn lod_program(
    scalar_buffer: bool,
    writes_table: bool,
) -> (Vec<rdna::Inst>, rdna::analysis::Plan, translate::Spec) {
    let scalar_op = |name, imm: u32| {
        let op = rdna::tables::SOP2
            .iter()
            .find(|(_, entry)| *entry == name)
            .unwrap()
            .0;
        0x8000_0000 | u32::from(op) << 23 | 28 << 16 | (128 + imm) << 8 | 28
    };
    let image_op = |name| {
        let op = rdna::tables::MIMG
            .iter()
            .find(|(_, entry)| entry.split('/').next() == Some(name))
            .unwrap()
            .0;
        [0xf000_0f08 | u32::from(op) << 18, 4 << 8 | 2 << 16]
    };
    let smem = if scalar_buffer { 11 } else { 3 };
    let mut words = vec![
        scalar_op("s_and_b32", 3),
        scalar_op("s_lshl_b32", 5),
        0xf400_0200 | smem << 18,
        28 << 25,
    ];
    words.extend(image_op("image_load"));
    if writes_table {
        words.extend(image_op("image_store"));
    }
    words.push(0xbf81_0000);
    let code = rdna::decode_native_program(&words).unwrap();
    let plan = rdna::analysis::analyze_native(&code, 32, 0, &Seeds::default());
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    let mut spec = common_spec_of(&DeviceFacts::default(), Stage::Compute);
    spec.cs_local_size = [64, 1, 1];
    spec.user_sgprs = 32;
    spec.bindless = true;
    spec.addresses = true;
    spec.lod_stats = true;
    spec.resources = plan
        .resources
        .iter()
        .map(|resource| match resource.kind {
            ResKind::ImageTable => ResSpec::Image {
                dim: ImageDim::D2,
                class: NumClass::Float,
                depth: false,
            },
            ResKind::Buffer => ResSpec::Buffer {
                format: 0,
                dst_sel: 0,
            },
            ResKind::Global => ResSpec::Global,
            kind => panic!("unexpected resource {kind:?}"),
        })
        .collect();
    (code, plan, spec)
}

fn lod_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == LOD_CLASSES
        && premises == LOD_PREMISES
        && [false, true].into_iter().all(|scalar_buffer| {
            let (code, plan, spec) = lod_program(scalar_buffer, false);
            translate::translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).is_ok()
        })
}

fn ordered_words(combined_end: bool) -> Vec<u32> {
    ordered_words_for(combined_end, 1)
}

pub(super) fn ordered_words_for(combined_end: bool, wave: u32) -> Vec<u32> {
    use rdna::tables::{SOP1, SOP2, SOPC, SOPK, SOPP, Table};
    let opcode = |table: Table, name| {
        u32::from(
            table
                .iter()
                .find(|(_, entry)| entry.split('/').next() == Some(name))
                .unwrap()
                .0,
        )
    };
    let sop1 = |name, dst: u32, src: u32| 0xbe80_0000 | dst << 16 | opcode(SOP1, name) << 8 | src;
    let sop2 =
        |name, dst: u32, lo: u32, hi: u32| 0x8000_0000 | opcode(SOP2, name) << 23 | dst << 16 | hi << 8 | lo;
    let sopc = |name, lo: u32, hi: u32| 0xbf00_0000 | opcode(SOPC, name) << 16 | hi << 8 | lo;
    let sopp = |name, imm: u16| 0xbf80_0000 | opcode(SOPP, name) << 16 | u32::from(imm);
    let packer = 0xb000_0000 | opcode(SOPK, "s_setreg_b32") << 23 | 10 << 16 | 25 | (2 << 11);
    let mut words = vec![
        sop1("s_mov_b32", 30, 130),
        sopc("s_bitcmp1_b32", wave, 159),
        sopp("s_cbranch_scc0", 14),
        sop2("s_bfe_u32", 10, wave, 255),
        0x2001c,
        sop2("s_lshl1_add_u32", 10, 10, 129),
        packer,
        sop2("s_bfe_u32", 11, wave, 255),
        0xa0010,
        sop2("s_nand_b32", 12, wave, 255),
        0x3ff,
        sop2("s_add_i32", 11, 11, 12),
        sop2("s_add_i32", 13, 239, 12),
        sopc("s_cmp_lt_u32", 11, 13),
        sopp("s_cbranch_scc1", 2),
        sopp("s_sleep", u16::MAX),
        sopp("s_branch", (-5i16) as u16),
        sop1("s_mov_b32", 29, 132),
    ];
    if combined_end {
        words.push(0xbf9e_0000);
    } else {
        words.extend([sopp("s_sendmsg", 7), 0xbf81_0000]);
    }
    words
}

fn ordered_program(combined_end: bool) -> Vec<rdna::Inst> {
    rdna::decode_native_program(&ordered_words(combined_end)).unwrap()
}

pub(super) fn protocol_spec(wave64: bool) -> translate::Spec {
    let mut spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
    spec.cs_rsrc2 = WAVE;
    spec.wave64 = wave64;
    spec.pops_interlock = true;
    spec
}

fn check_ordered_domain() -> bool {
    [false, true].into_iter().all(|wave64| {
        let spec = protocol_spec(wave64);
        [false, true].into_iter().all(|combined_end| {
            pops::delivery_mask(&ordered_program(combined_end), &spec) == Ok(pops::WAVE_DELIVERY)
        })
    })
}

fn valid_use_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == VALID_USE_CLASSES
        && premises == VALID_USE_PREMISES
        && check_ordered_domain()
        && pops::delivery_mask(
            &rdna::decode_native_program(&[0xbf81_0000]).unwrap(),
            &protocol_spec(false),
        ) == Ok(0)
}

fn start_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == START_CLASSES && premises == START_PREMISES && check_ordered_domain()
}

fn completed_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == COMPLETED_CLASSES && premises == COMPLETED_PREMISES && check_ordered_domain()
}

pub(crate) fn fixtures() -> (WitnessBatch, [DomainProof<'static>; 5]) {
    let mut rows = Vec::new();
    for entry in rdna::seal::registry::parse("wiftrans", CROSSWALK).unwrap() {
        if owns(entry.row.check) && !rows.iter().any(|row: &Row<'_>| row.key == entry.row) {
            rows.push(Row { key: entry.row, kinds: entry.kind.code(), source: entry.source });
        }
    }
    let rows = rows.as_slice();
    let mut batch = WitnessBatch::default();
    protocol::fixtures(&mut batch);
    let collision = keys(rows, COLLISION);
    let ordinary = rdna::decode_native_program(&[0xbf81_0000]).unwrap();
    let ordered = rdna::decode_native_program(&[0xbf9e_0000]).unwrap();
    assert!(walk_collision_inputs(|case, spec, enabled| {
        for (offset, (code, reaches)) in [(&ordinary, enabled), (&ordered, true)]
            .into_iter()
            .enumerate()
        {
            let before = batch
                .events()
                .filter(|(witness, _, _)| witness.predicate() == "pops.collision_range")
                .count();
            let class = "packed-collision-inputs";
            let proof = varied(
                "six-bit user-data count, both collision enables and both wave sizes",
                class,
                "native pixel stage from the register decoder",
            );
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || {
                input(
                    collision.key,
                    "pixel",
                    class,
                    2 * case + offset as u64,
                    proof,
                )
            });
            assert_eq!(
                pops::delivery_mask_evaluated(&mut evaluation, code, spec),
                pops::delivery_mask(code, spec)
            );
            drop(evaluation);
            let after = batch
                .events()
                .filter(|(witness, _, _)| witness.predicate() == "pops.collision_range")
                .count();
            assert_eq!(after - before, usize::from(reaches));
        }
    }));

    let delivery = keys(rows, DELIVERY);
    for bits in 0..4u32 {
        let control = bits << 2;
        let class = if control & pops::WAVE_DELIVERY != 0 {
            "enabled"
        } else {
            "disabled"
        };
        let proof = varied(
            "PA_SC_SHADER_CONTROL.LOAD_COLLISION_WAVEID",
            class,
            "native wave requirement; other control bits do not participate",
        );
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || {
            input(delivery.key, "pixel", class, u64::from(bits), proof)
        });
        assert_eq!(
            pops::check_delivery_evaluated(&mut evaluation, pops::WAVE_DELIVERY, control),
            pops::check_delivery(pops::WAVE_DELIVERY, control)
        );
    }

    let valid_use = keys(rows, VALID_USE);
    let start = keys(rows, START_PHASE);
    let completed = keys(rows, COMPLETED);
    for (row, class) in [
        (valid_use, VALID_USE_CLASSES[0].1),
        (start, START_CLASSES[0].1),
        (completed, COMPLETED_CLASSES[0].1),
    ] {
        for wave64 in [false, true] {
            let spec = protocol_spec(wave64);
            for combined in [false, true] {
                let code = ordered_program(combined);
                let case = u64::from(wave64) * 2 + u64::from(combined);
                let proof = Provenance::Premise {
                    missing: "fragment specialization offers interlock",
                    preserved: "the decoded poll, its successor graph and the selected release form",
                };
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || {
                    input(row.key, "protocol", class, case, proof)
                });
                assert_eq!(
                    pops::delivery_mask_evaluated(&mut evaluation, &code, &spec),
                    Ok(pops::WAVE_DELIVERY)
                );
            }
        }
    }

    let allocation = keys(rows, LOD_OFFSET);
    let table = keys(rows, TABLE_WRITE);
    for scalar_buffer in [false, true] {
        for written in [false, true] {
            let (code, plan, spec) = lod_program(scalar_buffer, written);
            let resource = plan
                .resources
                .iter()
                .find(|r| r.kind == ResKind::ImageTable)
                .unwrap();
            let class = if written {
                "written-table"
            } else {
                "sampled-table"
            };
            let proof = varied(
                "native SMEM image table's sampled, store and atomic uses",
                class,
                "descriptor provenance and the SMEM load",
            );
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || {
                input(
                    table.key,
                    "lod",
                    class,
                    u64::from(scalar_buffer) * 2 + u64::from(written),
                    proof,
                )
            });
            assert_eq!(
                lodfeed::table_admission_evaluated(&mut evaluation, resource),
                !written
            );
            drop(evaluation);
            let out = lodfeed::translate_lod_offsets(
                &code,
                &plan,
                &spec,
                SgFrame::Exact32,
                32,
                false,
                &mut batch,
                |pc, load| {
                    assert!(!written);
                    let proof = Provenance::Premise {
                        missing: "sampled image table is admitted",
                        preserved: "native SMEM origin, MIMG use and resource specialization",
                    };
                    input(
                        allocation.key,
                        "lod",
                        "admitted-table-pc",
                        u64::from(pc) << 32 | u64::from(load),
                        proof,
                    )
                },
            );
            let native =
                translate::translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false);
            assert_eq!(out.map(|out| out.spirv), native.map(|out| out.spirv));
        }
    }

    let domains = [
        DomainProof {
            row: collision.key,
            direction: Direction::PassesForAll,
            predicate: "pops.collision_range",
            branch: "pops.collision_range.pass",
            source: collision.source,
            premises: PIXEL_PREMISES,
            classes: COLLISION_CLASSES,
            exclusion: "All slot values are at most s34 by the native decoder's clamped count and RDNA2 packed layout, below VCC_LO",
            test: "pops_collision_slot_range_is_one_sided",
            executable: collision_domain,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: valid_use.key,
            direction: Direction::PassesForAll,
            predicate: "pops.valid_use",
            branch: "pops.valid_use.pass",
            source: valid_use.source,
            premises: VALID_USE_PREMISES,
            classes: VALID_USE_CLASSES,
            exclusion: "The ordinary path has no POPS special instruction. In an ordered region the earlier stray instruction guard excludes every result except an ordinary instruction or the single established release.",
            test: "pops_one_sided_protocol_domain_has_native_witnesses",
            executable: valid_use_domain,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: start.key,
            direction: Direction::PassesForAll,
            predicate: "pops.start_phase",
            branch: "pops.start_phase.pass",
            source: start.source,
            premises: START_PREMISES,
            classes: START_CLASSES,
            exclusion: "The forward edge guard permits only the recognized wait edge to enter the body. The release cannot precede the body and the entry phase is zero.",
            test: "pops_one_sided_protocol_domain_has_native_witnesses",
            executable: start_domain,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: completed.key,
            direction: Direction::PassesForAll,
            predicate: "pops.completed",
            branch: "pops.completed.pass",
            source: completed.source,
            premises: COMPLETED_PREMISES,
            classes: COMPLETED_CLASSES,
            exclusion: "All reachable nonterminal instructions have an ordered forward edge. The finite graph therefore reaches a terminal, and every reached terminal has already passed the release check.",
            test: "pops_one_sided_protocol_domain_has_native_witnesses",
            executable: completed_domain,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: allocation.key,
            direction: Direction::PassesForAll,
            predicate: "lod.table_offset",
            branch: "lod.table_offset.pass",
            source: allocation.source,
            premises: LOD_PREMISES,
            classes: LOD_CLASSES,
            exclusion: "Every distinct image_tables value is a table_offsets key before emission, the maps are not changed afterward, and plain images do not enter the lookup",
            test: "lod_table_offset_is_preallocated_for_each_native_table_pc",
            executable: lod_domain,
            earlier_stop: None,
            stop_inputs: &[],
        },
    ];
    (batch, domains)
}
