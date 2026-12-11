use super::*;
use crate::analysis;
use crate::tables::{DS, MIMG, MUBUF, SMEM, Table};
use crate::translate::tests::cs_spec;

const END: u32 = 0xbf81_0000;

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
        u32::from(crate::OP_NULL) << 25,
        END,
    ]
}

fn mubuf(name: &str, vaddr: u32) -> [u32; 3] {
    [
        0xe000_0000 | opcode(MUBUF, name) << 18 | 1 << 13,
        vaddr | 8 << 8 | 128 << 24,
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

fn compute_spec() -> Spec {
    let mut spec = cs_spec([64, 1, 1]);
    spec.user_sgprs = 16;
    spec
}

#[test]
fn memory_field_domains_cover_every_encoding_of_the_selected_operand() {
    for (enc, width, words) in [
        (Enc::Smem, 256, smem("s_dcache_inv")),
        (Enc::Mubuf, 256, mubuf("buffer_load_format_x", 0)),
        (Enc::Mtbuf, 16, [0xe800_0000, 0, END]),
        (Enc::Mimg, 256, mimg("image_sample_l", 1)),
        (Enc::Global, 128, [0xdc30_800c, 0x0130_0001, END]),
        (Enc::Ds, 256, ds("ds_write_b32", false, 0)),
        (Enc::Ds, 256, ds("ds_write_b32", true, 0)),
    ] {
        let inst = crate::decode(&words, 0).unwrap();
        assert_eq!(inst.enc, enc);
        let mut projected = Vec::new();
        opcode_domain(&inst, false, &mut |check| projected.push(check));
        for op in 0..width {
            let inst = Inst { op, ..inst };
            let decisions = instruction_forms(&inst, false);
            for checked in &projected {
                let row = checked.visit();
                let Verdict::Projected(mask) = row.verdict else {
                    panic!("missing field domain");
                };
                let start: u16 = mask
                    .fields
                    .rsplit_once(' ')
                    .unwrap()
                    .1
                    .split_once("..")
                    .unwrap()
                    .0
                    .parse()
                    .unwrap();
                if !(start..start + u16::from(mask.encodings)).contains(&op) {
                    continue;
                }
                let value = decisions
                    .checks
                    .iter()
                    .flatten()
                    .find(|d| d.site == row.site)
                    .map(|d| d.pass);
                let bit = 1 << (op - start);
                assert_eq!(
                    mask.applicable_bits & bit != 0,
                    value.is_some(),
                    "{enc:?} {op} {}",
                    row.site.id
                );
                assert_eq!(
                    mask.pass_bits & bit != 0,
                    value == Some(true),
                    "{enc:?} {op} {}",
                    row.site.id
                );
            }
        }
    }
    for offset in 0..256 {
        assert_eq!(ds_offset(offset).value, offset == 0);
    }
    for v in 0..4 {
        let mut words = mimg("image_sample", 1);
        words[1] |= v << 30;
        let inst = crate::decode(&words, 0).unwrap();
        assert_eq!(
            image_packed(inst.name().unwrap(), inst.mimg_a16(), inst.mimg_d16()).value,
            v == 0
        );
    }
    for target in 0..64 {
        for layout in [false, true] {
            if matches!(
                mem::export_target(target),
                mem::ExportTarget::AdditionalPosition
            ) {
                assert_eq!(
                    position(target, layout).value,
                    (13..16).contains(&target) && layout
                );
            }
        }
    }
}

#[test]
fn asking_for_memory_visits_leaves_strict_translation_unchanged() {
    let words = mubuf("buffer_load_dword", 0);
    let code = crate::decode_program(&words).unwrap();
    let plan = analysis::analyze(&code, 16, 0);
    let spec = compute_spec();
    let before = tr::translate(&code, &plan, &spec).unwrap();
    let mut visits = Vec::new();
    memory_lowering(&code, Stage::Compute, Some(&plan), Some(&spec), |row| {
        visits.push(row)
    });
    let after = tr::translate(&code, &plan, &spec).unwrap();
    assert_eq!(before.spirv, after.spirv);
    assert_eq!(before.warnings, after.warnings);
    assert!(visits.iter().any(|row| row.visit().site == BUFFER_LOAD));
}

#[test]
fn captured_tg_size_and_lds_use_native_predicates_instead_of_stand_ins() {
    let code = crate::decode_program(&ds("ds_read_b32", false, 0)).unwrap();
    let base = ComputeMemoryInputs {
        rsrc2: None, num_thread: [None; 3], partial_tg_en: false, thread_launch: None, wave64: true,
    };
    let rows = |inputs| {
        let mut rows = Vec::new();
        compute_memory_lowering(&code, None, inputs, |row| rows.push(row.visit()));
        rows
    };
    let verdict = |rows: &[Visit], site| rows.iter().find(|row| row.site == site).map(|row| row.verdict);
    let unknown = rows(base);
    assert!(matches!(verdict(&unknown, TG_SUBGROUP), Some(Verdict::Projected(_))));
    assert!(matches!(verdict(&unknown, TG_WAVES), Some(Verdict::Projected(_))));
    assert!(matches!(verdict(&unknown, DS_LDS), Some(Verdict::Projected(_))));

    for lds in 0..=511 {
        let mut visits = Vec::new();
        data_share(&code[0], Stage::Compute, None, Some(lds << 15), &mut |row| visits.push(row.visit()));
        assert_eq!(verdict(&visits, DS_LDS), Some(Verdict::Exact(lds != 0)), "LDS_SIZE={lds}");
    }
    let addtid = crate::decode_program(&ds("ds_read_addtid_b32", false, 0)).unwrap();
    for (word, expected) in [(None, Some(false)), (Some(0), None), (Some(1 << 15), Some(true))] {
        let mut visits = Vec::new();
        data_share(&addtid[0], Stage::Compute, None, word, &mut |row| visits.push(row.visit()));
        match expected {
            Some(false) => assert!(matches!(verdict(&visits, DS_LDS), Some(Verdict::Projected(_)))),
            Some(true) => assert_eq!(verdict(&visits, DS_LDS), Some(Verdict::Exact(true))),
            None => assert_eq!(verdict(&visits, DS_LDS), None),
        }
    }
    for (wave64, width) in [(false, 32), (true, 64)] {
        for (threads, passes) in [(1, true), (width, true), (width * 32, true), (width * 32 + 1, false)] {
            let on = rows(ComputeMemoryInputs {
                rsrc2: Some(TG_SIZE_EN), num_thread: [Some(threads), Some(1), Some(1)], wave64, ..base
            });
            assert_eq!(verdict(&on, TG_SUBGROUP), Some(Verdict::Exact(true)));
            assert_eq!(verdict(&on, TG_WAVES), Some(Verdict::Exact(passes)));
        }
        let off = rows(ComputeMemoryInputs { rsrc2: Some(0), wave64, ..base });
        assert_eq!(verdict(&off, TG_SUBGROUP), None);
        assert_eq!(verdict(&off, TG_WAVES), None);
        assert_eq!(verdict(&off, DS_LDS), Some(Verdict::Exact(false)));
    }
    let local_absent = rows(ComputeMemoryInputs { rsrc2: Some(TG_SIZE_EN), ..base });
    assert_eq!(verdict(&local_absent, TG_SUBGROUP), Some(Verdict::Exact(true)));
    assert!(matches!(verdict(&local_absent, TG_WAVES), Some(Verdict::Projected(_))));
    let rsrc2_absent = rows(ComputeMemoryInputs { num_thread: [Some(64 * 32 + 1), Some(1), Some(1)], ..base });
    assert!(matches!(
        verdict(&rsrc2_absent, TG_WAVES),
        Some(Verdict::Projected(Projection { applicable_bits: 2, pass_bits: 0, .. }))
    ));
}

fn partial_launch(wave64: bool, full: [u16; 3], partial: [u16; 3]) -> ComputeMemoryInputs {
    ComputeMemoryInputs {
        rsrc2: Some(TG_SIZE_EN),
        num_thread: std::array::from_fn(|axis| Some(u32::from(full[axis]) | u32::from(partial[axis]) << 16)),
        partial_tg_en: true,
        thread_launch: None,
        wave64,
    }
}

#[test]
fn last_group_subgroup_witnesses_decide_both_branches_for_every_partial_count() {
    for (wave64, width) in [(false, 32), (true, 64)] {
        for axis in 0..3 {
            let mut full = [1; 3];
            full[0] = width;
            full[axis] = u16::MAX;
            for count in 0..=u16::MAX {
                let mut tail = [width, 1, 1];
                tail[axis] = count;
                let result = partial_launch(wave64, full, tail).last_group_subgroup();
                if count == 0 {
                    assert_eq!(result, LastGroupSubgroup::Refused("compute_num_thread_partial_outside_full"));
                    continue;
                }
                let LastGroupSubgroup::Exact(branch) = result else { panic!("{result:?}") };
                assert_eq!(branch.counts, tail.map(u32::from));
                let threads = tail.into_iter().map(u64::from).product::<u64>();
                assert_eq!(branch.threads, threads);
                assert_eq!(branch.waves, threads.div_ceil(u64::from(width)));
                let expected = if tail[0] % width == 0 {
                    ("compute.subgroup.last_group.full", true)
                } else {
                    ("compute.subgroup.last_group.incomplete", false)
                };
                assert_eq!((branch.id, branch.pass), expected);
            }
        }

        let mut missing = partial_launch(wave64, [width, 2, 1], [width, 1, 1]);
        missing.num_thread[0] = None;
        let LastGroupSubgroup::Projected { min, max, first, other: Some(other) } = missing.last_group_subgroup()
        else { panic!("missing X must cover both decisive branches") };
        assert_eq!(min, [1, 1, 1]);
        assert_eq!(max, [u32::from(u16::MAX), 1, 1]);
        for (count, projected) in [(1, first), (width, other)] {
            assert_eq!(
                partial_launch(wave64, [width, 2, 1], [count, 1, 1]).last_group_subgroup(),
                LastGroupSubgroup::Exact(projected),
            );
        }
        assert_eq!((first.id, first.pass), ("compute.subgroup.last_group.incomplete", false));
        assert_eq!((other.id, other.pass), ("compute.subgroup.last_group.full", true));

        for x in [1, width] {
            let mut missing_yz = partial_launch(wave64, [width, 2, 2], [x, 1, 1]);
            missing_yz.num_thread[1..].fill(None);
            let LastGroupSubgroup::Projected { first, other: None, .. } = missing_yz.last_group_subgroup()
            else { panic!("fixed X determines the result for all Y/Z counts") };
            assert_eq!(first.pass, x == width);
        }
        let invalid = partial_launch(wave64, [width, 1, 1], [width + 1, 1, 1]);
        assert_eq!(invalid.last_group_subgroup().refusal(), Some("compute_num_thread_partial_outside_full"));
        assert_eq!(
            ComputeMemoryInputs { partial_tg_en: false, ..invalid }.last_group_subgroup(),
            LastGroupSubgroup::Disabled,
        );
    }
}

#[test]
fn thread_dimensions_use_all_axes_and_require_consistent_saved_arguments() {
    for (wave64, width) in [(false, 32u16), (true, 64)] {
        let full = [2 * width, 5, 7];
        let start = full.map(|count| Some(u32::from(count) * 2));
        for partial_tg_en in [false, true] {
            let proof = |end: [u16; 3], packed| {
                ComputeMemoryInputs { partial_tg_en, ..partial_launch(wave64, full, packed) }
                    .with_thread_dimensions(std::array::from_fn(|axis| {
                        start[axis].map(|start| start + u32::from(end[axis]))
                    }), start)
                    .last_group_subgroup()
            };
            assert_eq!(proof(full, full), LastGroupSubgroup::Disabled);
            assert_eq!(proof([0, 4, 6], full), LastGroupSubgroup::Disabled);
            // Exercise every residue on every axis, without relying on one
            // launch shape. Aligned Y uses the full count in an X or Z edge.
            for axis in 0..3 {
                for count in 1..=full[axis] {
                    let mut last = [width, full[1], 6];
                    last[axis] = count;
                    let LastGroupSubgroup::Exact(branch) = proof(last, last) else {
                        panic!("missing tail for {last:?}");
                    };
                    assert_eq!(branch.counts, last.map(u32::from));
                    assert_eq!(branch.pass, last[0] % width == 0);
                }
            }
            let last = [width, 4, 6];
            if partial_tg_en {
                assert_eq!(proof(last, full).refusal(), Some("compute_thread_dimensions_partial_counts_disagree"));
                assert_eq!(proof(last, [0, 4, 6]).refusal(), Some("compute_num_thread_partial_outside_full"));
            } else {
                assert_eq!(proof(last, [0; 3]), proof(last, full));
            }
        }
        let inputs = partial_launch(wave64, full, full);
        let end = [Some(1); 3];
        for axis in 0..3 {
            let mut missing = end;
            missing[axis] = None;
            assert_eq!(inputs.with_thread_dimensions(missing, start).last_group_subgroup().refusal(),
                Some("compute_thread_dimensions_arguments_unproved"));
            let mut missing = start;
            missing[axis] = None;
            assert_eq!(inputs.with_thread_dimensions(end, missing).last_group_subgroup().refusal(),
                Some("compute_thread_dimensions_start_unproved"));
            let mut misaligned = start;
            misaligned[axis] = Some(1);
            assert_eq!(inputs.with_thread_dimensions(end, misaligned).last_group_subgroup().refusal(),
                Some("dispatch_start_not_group_aligned"));
        }
        let mut unproved = inputs;
        unproved.num_thread[2] = None;
        assert_eq!(unproved.with_thread_dimensions(end, start).last_group_subgroup().refusal(),
            Some("compute_subgroup_local_size_unproved"));
    }
}

#[test]
fn replay_tg_size_uses_last_group_waves_and_projects_missing_counts_through_the_same_predicate() {
    let code = crate::decode_program(&[END]).unwrap();
    let wave_rows = |inputs| {
        let mut checks = Vec::new();
        compute_memory_lowering(&code, None, inputs, |row| {
            if row.visit().site == TG_WAVES {
                checks.push(row);
            }
        });
        checks
    };
    for (wave64, width) in [(false, 32), (true, 64)] {
        let full = [width * 32 + 1, 1, 1];
        let aligned = partial_launch(wave64, full, [width * 32, 1, 1]);
        let unaligned = partial_launch(wave64, full, full);
        let thread = ComputeMemoryInputs { partial_tg_en: false, ..aligned };
        let thread_tail = thread.with_thread_dimensions([Some(u32::from(width) * 32), Some(1), Some(1)], [Some(0); 3]);
        for (inputs, waves, pass) in [(aligned, 32, true), (unaligned, 33, false), (thread_tail, 32, true)] {
            let rows = wave_rows(inputs);
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].visit().verdict, Verdict::Exact(false));
            assert_eq!(rows[1].visit().operand, Some(waves));
            assert_eq!(rows[1].visit().verdict, Verdict::Exact(pass));
        }
        let missing_args = wave_rows(thread.with_thread_dimensions([None; 3], [Some(0); 3]));
        assert_eq!(missing_args[1].visit().verdict, Verdict::Residual("compute_thread_dimensions_arguments_unproved"));
        assert_eq!(wave_rows(ComputeMemoryInputs { partial_tg_en: false, ..aligned }).len(), 1);
        assert!(wave_rows(ComputeMemoryInputs { rsrc2: Some(0), ..aligned }).is_empty());
        let mut missing = aligned;
        missing.num_thread[0] = None;
        let rows = wave_rows(missing);
        assert!(matches!(rows[1].visit().verdict, Verdict::Projected(Projection {
            encodings: 2, applicable_bits: 3, pass_bits: 1, ..
        })));
        let invalid = wave_rows(partial_launch(wave64, full, [0, 1, 1]));
        assert_eq!(invalid[1].visit().verdict, Verdict::Residual("compute_num_thread_partial_outside_full"));
    }
}
