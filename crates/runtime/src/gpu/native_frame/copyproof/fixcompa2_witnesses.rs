use super::*;
use super::tests::{global, lane_index, mubuf, raw_vs, smem, sop1, sop2, sopp, vop1, vop2, vop3};
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::{Input, Occurrence, Provenance, Run, WitnessBatch};

type Probe = (&'static str, Option<u64>, &'static str, bool);

struct Fixtures {
    batch: WitnessBatch,
    inputs: Vec<Input>,
}

impl Fixtures {
    fn visit<T>(&mut self, scenario: &'static str, targets: &[Probe], run: impl FnOnce(&mut Trace<'_, false, true>) -> T) -> T {
        let first = self.inputs.len();
        let mut input = |row: RowKey<'static>, predicate, operand| {
            let predicate: &str = predicate;
            let predicate = predicate.strip_prefix("wifcomp.copy.")?;
            let &(site, _, class, _) = targets.iter().find(|&&(site, position, _, _)| {
                site == predicate && position.is_none_or(|position| position == operand)
            })?;
            let provenance = match row {
                COPY_STORE_ADDRESS | COPY_STORE_SPAN | COPY_SOURCE_ADDRESS | COPY_SOURCE_SPAN
                | COPY_GUARD_LANE | COPY_GUARD_BOUND | COPY_SOURCE_BUFFER_OFFSET => Provenance::Premise {
                    missing: "command-entry launch inputs and words for the selected decoded expression",
                    preserved: row.prerequisite,
                },
                _ => Provenance::Exact { facts: row.prerequisite },
            };
            let input = Input {
                row, scenario, class,
                occurrence: Occurrence { command: self.inputs.len() as u64 + 1, version: 0, generation: 0 },
                run: Run::Fixture,
                provenance,
                device_offer: 0,
                specialization: site,
            };
            self.inputs.push(input.clone());
            Some(input)
        };
        let result = run(&mut Trace::with_copy_fixture(&mut self.batch, &mut input));
        let observed: Vec<_> = self.batch.events().filter(|(_, _, input)| input.occurrence.command > first as u64).collect();
        for &(site, _, class, pass) in targets {
            let hits: Vec<_> = observed.iter().filter(|(_, _, input)| input.specialization == site && input.class == class).collect();
            assert!(!hits.is_empty(), "fixture missed {site}/{class}");
            for (witness, _, _) in hits {
                let outcome = if pass { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail };
                assert_eq!(witness.outcome(), outcome, "{site}/{class}");
            }
        }
        result
    }

    fn program(&mut self, words: &[u32], user_sgprs: u16, refusal: Option<&str>, targets: &[Probe]) {
        let insts = rdna::decode_native_program(words).unwrap();
        let baseline = prove(&insts, user_sgprs);
        let result = self.visit("copy-isa", targets, |trace| prove_recorded(&insts, user_sgprs, trace));
        assert_eq!(format!("{result:?}"), format!("{baseline:?}"));
        match refusal {
            Some(reason) => assert!(result.unwrap_err().starts_with(reason), "{reason}"),
            None => { result.unwrap(); }
        }
    }

    fn dispatch(&mut self, words: &[u32], user: &[u32], rsrc2: u32, refusal: Option<&str>, targets: &[Probe]) {
        let insts = rdna::decode_native_program(words).unwrap();
        let shape = prove(&insts, ((rsrc2 >> 1) & 31) as u16).unwrap();
        let groups = [1; 3];
        let local = [16, 1, 1];
        let word = |_| Err("fixture_does_not_read_memory");
        let baseline = dispatch_copy(&shape, user, rsrc2, groups, local, true, &word);
        let result = self.visit("copy-dispatch", targets, |trace| {
            dispatch_copy_with(&shape, user, rsrc2, groups, local, true, &word, trace)
        });
        match (baseline, result, refusal) {
            (Ok(baseline), Ok(result), None) => {
                assert_eq!((result.dst, result.src), (baseline.dst, baseline.src));
                for addr in (result.dst.base..result.dst.base + result.dst.len).step_by(4) {
                    assert_eq!(result.source_of(addr), baseline.source_of(addr));
                }
            }
            (Err(before), Err(after), Some(reason)) => assert_eq!((before, after), (reason, reason)),
            actual => panic!("unexpected dispatch proof {actual:?}"),
        }
    }
}

fn at(site: &'static str, word: u64, class: &'static str, pass: bool) -> Probe {
    (site, Some(word * 4), class, pass)
}

fn all(site: &'static str, class: &'static str, pass: bool) -> Probe {
    (site, None, class, pass)
}

fn end() -> u32 {
    sopp("s_endpgm", 0)
}

fn load(dst: u32, index: u32) -> [u32; 2] {
    mubuf("buffer_load_dword", dst, index, 0, true, false, 0)
}

fn store(data: u32, index: u32) -> [u32; 2] {
    mubuf("buffer_store_dword", data, index, 4, true, false, 0)
}

fn program_cases(f: &mut Fixtures) {
    // RDNA2 ISA §13.1 SOP, §13.2 SMEM, §13.3 VOP, §13.6 MUBUF, §13.8 GLOBAL.
    let wait = sopp("s_waitcnt", 0);
    let scalar = sop1("s_mov_b32", 15, 128);
    let vector = vop1("v_mov_b32", 1, 256);
    let load_copy = load(3, 1);
    let store_copy = store(3, 1);
    let copy = [vector, load_copy[0], load_copy[1], wait, store_copy[0], store_copy[1], end()];
    let code = |first: &[u32]| [first, &copy].concat();
    f.program(&code(&[scalar]), 12, None, &[
        at("program.before_end", 0, "before_end", true),
        at("program.opcode", 0, "opcode_listed", true),
        all("program.scalar_exec", "scalar_destination", true),
        all("program.scalar_instruction", "scalar_supported", true),
        all("program.vector_modifiers", "plain_alu", true),
        all("program.vector_instruction", "vector_supported", true),
        all("program.mubuf_width", "mubuf_width", true),
        all("program.mubuf_flags", "mubuf_plain", true),
        all("program.mubuf_descriptor", "mubuf_user_descriptor", true),
        all("program.mubuf_address", "mubuf_address", true),
        all("program.load_destination", "load_destination", true),
        all("program.load_order", "load_before_store", true),
        all("program.store_data", "store_load_value", true),
        all("program.ended", "ended", true),
        all("program.stores", "stores", true),
    ]);
    f.program(&[scalar], 12, Some(pw::BRANCH), &[all("program.ended", "missing_end", false)]);
    f.program(&[end()], 12, Some(pw::NO_STORE), &[all("program.stores", "no_store", false)]);

    // SOP1 opcode 0xff is reserved (table 68). The real decoder supplies its
    // boundary. The copy proof is responsible for the named refusal.
    f.program(&code(&[0xbe80_ff80]), 12, Some(pw::UNLISTED),
        &[all("program.opcode", "opcode_unlisted", false)]);
    f.program(&code(&[sop1("s_mov_b32", 126, 128)]), 12, Some(pw::GUARD),
        &[all("program.scalar_exec", "scalar_exec_write", false)]);
    f.program(&code(&[sop1("s_bitset0_b32", 15, 128)]), 12, Some(pw::UNLISTED),
        &[all("program.scalar_instruction", "scalar_unsupported", false)]);
    f.program(&code(&[vop2("v_add_f32", 1, 128, 0)]), 12, Some(pw::UNLISTED),
        &[all("program.vector_instruction", "vector_unsupported", false)]);

    // SDWA/DPP extension source tags and VOP3A modifier bits are supplied by
    // ISA tables 75, 80, 82 and 90. The proof's plain form stops before use.
    let dpp_identity = 0xff00_e400; // src0=v0, quad_perm:[0,1,2,3], row/bank masks 0xf.
    let compare_dpp = [tests::vopc("v_cmp_gt_u32", rdna::OP_DPP16.into(), 0), dpp_identity];
    f.program(&code(&compare_dpp), 12, Some(pw::MODIFIERS),
        &[all("program.compare_modifiers", "modified_compare", false)]);
    let mut clamp = vop3("v_add_f32", 1, 256, 256, 0);
    clamp[0] |= 1 << 15;
    f.program(&code(&clamp), 12, Some(pw::MODIFIERS),
        &[all("program.vector_modifiers", "modified_alu", false)]);
    // VOP3A puts the original VOPC opcode in OP and VCC_LO in VDST.
    let compare_e64 = [0xd4c4_006a, 136 | (256 << 9)];
    f.program(&code(&compare_e64), 12, Some(pw::GUARD),
        &[all("program.compare_destination", "compare_other_dest", false)]);
    f.program(&code(&[tests::vopc("v_cmp_eq_u32", 136, 0)]), 12, Some(pw::GUARD),
        &[all("program.compare_opcode", "compare_unproved", false)]);

    let mask = tests::vopc("v_cmp_gt_u32", 136, 0);
    let save = sop1("s_and_saveexec_b32", 14, 106);
    let restore = sop2("s_or_b32", 126, 126, 14);
    let execz = sopp("s_cbranch_execz", copy.len() as u32 - 1);
    let guarded = [vec![mask, save, execz], copy[..copy.len() - 1].to_vec(), vec![restore, end()]].concat();
    f.program(&guarded, 12, None, &[
        all("program.compare_modifiers", "plain_compare", true),
        all("program.compare_destination", "compare_vcc", true),
        all("program.compare_opcode", "unsigned_compare", true),
        all("program.scalar_instruction", "scalar_saveexec", true),
        all("program.saveexec", "saveexec_vcc_prefix", true),
        all("program.branch_target", "execz_target", true),
        all("program.branch_guard", "forward_guarded", true),
        all("program.exec_restore", "exec_restore", true),
    ]);
    let no_restore = [guarded[..guarded.len() - 2].to_vec(), vec![vector, end()]].concat();
    f.program(&no_restore, 12, Some(pw::AFTER_GUARD),
        &[all("program.exec_restore", "not_exec_restore", false)]);
    let after_end = [guarded[..guarded.len() - 2].to_vec(), vec![end(), end()]].concat();
    let mut after_end = after_end;
    after_end[2] = sopp("s_cbranch_execz", copy.len() as u32);
    f.program(&after_end, 12, Some(pw::BRANCH),
        &[at("program.before_end", (after_end.len() - 1) as u64, "after_end", false)]);
    f.program(&code(&[sopp("s_branch", 0)]), 12, Some(pw::BRANCH),
        &[all("program.branch_target", "unsupported_sopp", false)]);
    f.program(&code(&[sopp("s_cbranch_execz", 0)]), 12, Some(pw::BRANCH),
        &[all("program.branch_guard", "branch_unproved", false)]);
    f.program(&code(&[save]), 12, Some(pw::GUARD), &[all("program.saveexec", "saveexec_unproved", false)]);
    for (name, source, prefix) in [("v_cmpx_gt_u32", 136, true), ("v_cmpx_le_u32", 136, false)] {
        let refusal = (!prefix).then_some(pw::GUARD);
        let class = if prefix { "cmpx_prefix" } else { "cmpx_unproved" };
        f.program(&code(&[tests::vopc(name, source, 0)]), 12, refusal,
            &[all("program.cmpx_prefix", class, prefix)]);
    }

    // The width field is a closed set in table 74. Exercise every opcode in
    // that set on both descriptor and pointer forms with NULL SOFFSET.
    let scalar_loads: Vec<_> = rdna::tables::SMEM.iter().map(|&(_, name)| name)
        .filter(|name| name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword"))
        .collect();
    assert_eq!(scalar_loads, [
        "s_load_dword", "s_load_dwordx2", "s_load_dwordx4", "s_load_dwordx8", "s_load_dwordx16",
        "s_buffer_load_dword", "s_buffer_load_dwordx2", "s_buffer_load_dwordx4", "s_buffer_load_dwordx8",
        "s_buffer_load_dwordx16",
    ]);
    for family in ["s_load_dword", "s_buffer_load_dword"] {
        let buffer = family.starts_with("s_buffer");
        for suffix in ["", "x2", "x4", "x8", "x16"] {
            let op = format!("{family}{suffix}");
            let base = if buffer { all("program.smem_descriptor", "smem_user_descriptor", true) }
                else { all("program.smem_base", "smem_user_pointer", true) };
            f.program(&code(&smem(&op, 16, 8, 0)), 12, None, &[
                all("program.smem_width", "smem_width", true),
                all("program.smem_offset", "smem_immediate", true),
                all("program.smem_destination", "smem_destination", true),
                base,
            ]);
        }
        let case = if buffer { all("program.smem_descriptor", "smem_descriptor_unproved", false) }
            else { all("program.smem_base", "smem_pointer_unproved", false) };
        f.program(&code(&smem(family, 16, 16, 0)), 12, Some(pw::CBUF), &[case]);
        let mut scalar_offset = smem(family, 16, 8, 0);
        scalar_offset[1] = 4 << 25;
        f.program(&code(&scalar_offset), 12, Some(pw::CBUF),
            &[all("program.smem_offset", "smem_offset_unproved", false)]);
    }
    f.program(&code(&smem("s_load_dwordx16", 112, 8, 0)), 12, Some(pw::CBUF),
        &[all("program.smem_destination", "smem_destination_unproved", false)]);

    // Tables 98 and 99: cover both directions at each supported width and
    // each address selection. The fixture initializes v0/v1/v2.
    for suffix in ["dword", "dwordx2", "dwordx3", "dwordx4", "format_x", "format_xy", "format_xyz", "format_xyzw"] {
        let ld = format!("buffer_load_{suffix}");
        let st = format!("buffer_store_{suffix}");
        for (index, offset) in [(false, false), (false, true), (true, false), (true, true)] {
            let read = mubuf(&ld, 3, 0, 0, index, offset, 0);
            let write = mubuf(&st, 3, 0, 4, index, offset, 0);
            f.program(&[[read, write].concat(), vec![end()]].concat(), 12, None,
                &[all("program.mubuf_width", "mubuf_width", true)]);
        }
    }
    f.program(&code(&mubuf("buffer_load_ubyte", 3, 0, 0, true, false, 0)), 12, Some(pw::LOAD_FORM),
        &[all("program.mubuf_width", "mubuf_subdword", false)]);
    for (word, bits, keep) in [(0, 1 << 16, u32::MAX), (1, 1 << 23, u32::MAX), (1, 4 << 24, 0x00ff_ffff)] {
        let mut altered = load(3, 0);
        altered[word] = (altered[word] & keep) | bits;
        f.program(&code(&altered), 12, Some(pw::LOAD_FORM),
            &[all("program.mubuf_flags", "mubuf_extra_effect", false)]);
    }
    f.program(&code(&mubuf("buffer_load_dword", 3, 0, 16, true, false, 0)), 12, Some(pw::DESC),
        &[all("program.mubuf_descriptor", "mubuf_descriptor_unproved", false)]);
    f.program(&code(&load(3, 15)), 12, Some(pw::LOAD_ADDR), &[all("program.mubuf_address", "mubuf_address_unproved", false)]);
    f.program(&code(&store(3, 0)), 12, Some(pw::STORE_DATA), &[all("program.store_data", "store_not_load_value", false)]);
    f.program(&[copy[..copy.len() - 1].to_vec(), load_copy.to_vec(), vec![end()]].concat(), 12, Some(pw::MEMORY_AFTER_STORE),
        &[at("program.load_order", (copy.len() - 1) as u64, "load_after_store", false)]);
    f.program(&code(&mubuf("buffer_load_dwordx4", 255, 0, 0, false, false, 0)), 12, Some(pw::LOAD_FORM),
        &[all("program.load_destination", "load_crosses_vgpr_file", false)]);

    // GLOBAL uses table 102 operand fields and table 104 opcodes. SADDR NULL
    // switches to a VGPR pair, which this forwarder refuses.
    for suffix in ["dword", "dwordx2", "dwordx3", "dwordx4"] {
        let ld = global(&format!("global_load_{suffix}"), 3, 0, 0, 0);
        let st = global(&format!("global_store_{suffix}"), 3, 0, 4, 4);
        f.program(&[[ld, st].concat(), vec![end()]].concat(), 12, None, &[
            all("program.global_width", "global_width", true),
            all("program.global_base", "global_scalar_base", true),
            all("program.global_address", "global_address", true),
            all("program.global_immediate", "global_nonnegative", true),
        ]);
    }
    for (opcode, vaddr, saddr, offset, site, class, refusal) in [
        ("global_load_dword_addtid", 0, 0, 0, "global_width", "global_addtid", pw::LOAD_FORM),
        ("global_load_dword", 0, 125, 0, "global_base", "global_base_unproved", pw::LOAD_FORM),
        ("global_load_dword", 15, 0, 0, "global_address", "global_address_unproved", pw::LOAD_ADDR),
        ("global_load_dword", 0, 0, 0xffc, "global_immediate", "global_negative", pw::LOAD_FORM),
    ] {
        let site = match site {
            "global_width" => "program.global_width",
            "global_base" => "program.global_base",
            "global_address" => "program.global_address",
            _ => "program.global_immediate",
        };
        f.program(&code(&global(opcode, 3, vaddr, saddr, offset)), 12, Some(refusal),
            &[all(site, class, false)]);
    }
}

const RSRC2: u32 = (12 << 1) | (1 << 7);

fn dispatch_cases(f: &mut Fixtures) {
    let u = [raw_vs(0x20_0000, 4, 256), raw_vs(0x10_0000, 4, 256), [16, 0, 0, 0]].concat();
    let copy = |prefix: &[u32], src: u32, dst: u32| {
        [&lane_index()[..], prefix, &load(3, src), &store(3, dst), &[end()]].concat()
    };
    let guard = tests::vopc("v_cmpx_gt_u32", 8, 1);
    let base = copy(&[guard], 1, 1);
    f.dispatch(&base, &u, RSRC2, None, &[
        all("store_address", "store_lowered", true),
        all("store_span", "store_span", true),
        all("store_nonempty", "nonempty_stores", true),
        all("guard_form", "compare_guard", true),
        all("guard_lane", "guard_lane_lowered", true),
        all("guard_rank", "lane_rank", true),
        all("guard_bound", "guard_bound_value", true),
        all("source_slot", "occupied_slot", true),
        all("source_load", "load_producer", true),
        all("source_address", "source_lowered", true),
        all("source_span", "source_span", true),
        ("source_buffer_offset", Some(0), "record_lowered", true),
        ("source_buffer_offset", Some(1), "inner_lowered", true),
        ("source_buffer_offset", Some(2), "record_interval", true),
        ("source_buffer_offset", Some(3), "inner_interval", true),
    ]);
    f.dispatch(&base, &u, 12 << 1, Some(why::THREAD_ID),
        &[all("store_address", "store_lowering_refused", false)]);

    let shift = vop2("v_lshlrev_b32", 2, 157, 1); // v1 << 29 wraps over a group of 16.
    f.dispatch(&copy(&[shift], 1, 2), &u, RSRC2, Some(why::WRAP),
        &[all("store_span", "store_span_refused", false)]);
    f.dispatch(&copy(&[shift], 2, 1), &u, RSRC2, Some(why::WRAP),
        &[all("source_span", "source_span_refused", false)]);
    f.dispatch(&copy(&[], 2, 1), &u, RSRC2, Some(why::THREAD_ID),
        &[all("source_address", "source_lowering_refused", false)]);

    let guard_z = tests::vopc("v_cmpx_gt_u32", 8, 2);
    f.dispatch(&copy(&[guard_z], 1, 1), &u, RSRC2, Some(why::THREAD_ID),
        &[all("guard_lane", "guard_lane_refused", false)]);
    let rank_plus_one = vop2("v_add_u32", 2, 129, 1);
    f.dispatch(&copy(&[rank_plus_one, guard_z], 1, 1), &u, RSRC2, Some(why::GUARD_RANK),
        &[all("guard_rank", "not_lane_rank", false)]);
    f.dispatch(&base, &u[..8], RSRC2, Some(why::USER_SHORT),
        &[all("guard_bound", "guard_bound_refused", false)]);
}

pub(crate) fn fixtures() -> (WitnessBatch, Vec<Input>) {
    let mut f = Fixtures { batch: WitnessBatch::default(), inputs: Vec::new() };
    program_cases(&mut f);
    dispatch_cases(&mut f);
    (f.batch, f.inputs)
}

#[test]
fn copyproof_audit_requires_the_deciding_expression() {
    use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
    use rdna::seal::{Estimate, On, Shadows, SurveyVisit};

    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifcomp").unwrap();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
        .filter(|entry| entry.proof == "fixcompa2_witnesses")
        .collect();
    let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
        .filter(|row| entries.iter().any(|entry| entry.row == row.key))
        .collect();
    let (batch, inputs) = fixtures();
    let domains = domain_proofs();
    let audit = verify(rows.iter().copied(), &entries, [&batch], AuditMode::Unit { expected: &inputs },
        &Proofs { domains: &domains, ..Proofs::default() }).unwrap();
    // Columns: family | rows | witnessed | one-sided | residual | LIVE-ONLY | retired | gaps (the gaps column came with 8d90f50be; the
    // counts are the ones this test always pinned and the new column is 0).
    assert!(audit.report().lines().any(|line| line == "wifcomp | 23 | 18 | 5 | 0 | 0 | 0 | 0"),
        "{}", audit.report());

    let rows: Vec<_> = rows.into_iter().filter(|row| row.key == COPY_STORE_SPAN).collect();
    let entries: Vec<_> = entries.into_iter().filter(|entry| entry.row == COPY_STORE_SPAN).collect();
    let mut native = WitnessBatch::default();
    let mut late = WitnessBatch::default();
    let mut duplicate = WitnessBatch::default();
    let mut shadows = Shadows::default();
    let mut expected = Vec::new();
    for (lanes, class, result) in [
        (2, "store_span", Ok((0, 1 << 31))),
        (3, "store_span_refused", Err(why::WRAP)),
    ] {
        let input = inputs.iter().find(|input| input.row == COPY_STORE_SPAN && input.class == class)
            .unwrap().clone();
        expected.push(input.clone());
        let nodes = [Fnd::Leaf(0), Fnd::Const(31), Fnd::Bin(Op::Shl, 0, 1)];
        let spans = || Spans {
            nodes: &nodes, ext: [lanes, 1, 1, 1, 1, 1], clip: Vec::new(), memo: HashMap::new(),
        };
        let mut provide = |row: RowKey<'static>, predicate: &'static str, index: u64| {
            assert_eq!((row, predicate, index), (COPY_STORE_SPAN, "wifcomp.copy.store_span", 0));
            Some(input.clone())
        };
        let mut trace = Trace::<false, true>::with_copy_fixture(&mut native, &mut provide);
        assert_eq!(spans().operand_interval(2, Some(CopyOperand::Store(0)), &mut trace), result);

        // The same native entry with recording disabled must not ask for
        // evaluator input, even when a subscriber was supplied.
        let mut disabled = WitnessBatch::default();
        let mut off_input = |_, _, _| panic!("Off requested copy operand evidence");
        let mut off = Trace::<false, false>::with_copy_fixture(&mut disabled, &mut off_input);
        let prior = spans().operand_interval(2, Some(CopyOperand::Store(0)), &mut off);
        assert_eq!(prior, result);
        assert_eq!(disabled.events().count(), 0);

        // Checking the numerical bound again under the span's input
        // identity still reaches only the interval-wrap predicate.
        let mut evaluation = Evaluation::<On>::begin(&mut duplicate, || input.clone());
        let hi = u128::from(lanes - 1) << 31;
        assert_eq!(interval_bound_with((0, hi), U32, &mut evaluation), result);

        let mut evaluation = Evaluation::<On>::begin(&mut late, || input.clone());
        assert_eq!(adopt_copy_step(&mut evaluation, prior), result);
        shadows.survey(SurveyVisit { row: COPY_STORE_SPAN, operand: "completed interval" });
        let outcome = if prior.is_ok() { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail };
        shadows.estimate(Estimate { row: COPY_STORE_SPAN, outcome, premises: "completed interval" });
    }
    let mode = AuditMode::Unit { expected: &expected };
    let proofs = Proofs::default();
    assert_eq!(verify(rows.iter().copied(), &entries, [&native], mode, &proofs).unwrap().gap_rows(), 0);
    assert_eq!(late.events().count(), 0);
    assert_eq!(shadows.estimates().len(), 2);
    assert_eq!(verify(rows.iter().copied(), &entries, [&late], mode, &proofs).unwrap().gap_rows(), 1);
    assert_eq!(duplicate.events().count(), 2);
    let audit = verify(rows, &entries, [&duplicate], mode, &proofs).unwrap();
    assert_eq!(audit.gap_rows(), 1);
    assert!(audit.missing().iter().any(|gap| gap.contains("WrongPredicate")), "{}", audit.report());
}

#[test]
fn copyproof_span_checks_arithmetic_before_clipping_and_memoizing() {
    use crate::gpu::native_frame::issue::allwhy::what_if::{On as ReplayOn, Policy, Scope};
    const {
        assert!(std::mem::size_of::<Evaluation<'_, Off>>() == 0);
        assert!(std::mem::size_of::<<Off as EvaluationPolicy>::Batch>() == 0);
        assert!(!Off::SEALED_EVALUATION);
        assert!(std::mem::size_of::<<Off as CopyOperandPolicy>::Recording<'static, 'static>>() == 0);
    }

    for (op, value, lanes, expected, guard) in [
        (Fnd::Bin(Op::Add, 0, 1), u64::from(u32::MAX) - 1, 1, Ok((7, 7)), "interval_bound"),
        (Fnd::Bin(Op::Add, 0, 1), u64::from(u32::MAX) - 1, 2, Ok((7, 7)), "interval_bound"),
        (Fnd::Bin(Op::Add, 0, 1), u64::from(u32::MAX) - 1, 3, Err(why::WRAP), "interval_bound"),
        (Fnd::Add64(0, 1), u64::MAX - 1, 1, Ok((7, 7)), "interval_bound"),
        (Fnd::Add64(0, 1), u64::MAX - 1, 2, Ok((7, 7)), "interval_bound"),
        (Fnd::Add64(0, 1), u64::MAX - 1, 3, Err(why::WRAP), "interval_bound"),
        (Fnd::Bin(Op::Sub, 0, 1), 1, 2, Ok((1, 2)), "interval_subtract"),
        (Fnd::Bin(Op::Sub, 0, 1), 1, 3, Ok((0, 2)), "interval_subtract"),
        (Fnd::Bin(Op::Sub, 0, 1), 1, 4, Err(why::WRAP), "interval_subtract"),
    ] {
        let nodes = if matches!(op, Fnd::Bin(Op::Sub, ..)) {
            [Fnd::Const(2), Fnd::Leaf(0), op]
        } else {
            [Fnd::Const(value), Fnd::Leaf(0), op]
        };
        let mut spans = Spans {
            nodes: &nodes, ext: [lanes, 1, 1, 1, 1, 1],
            clip: vec![(2, 7)], memo: HashMap::new(),
        };
        let mut scope = Scope::default();
        scope.native_seal_capture = Some(1);
        let mut trace = Trace::<true>::new(Some(&mut scope), At { queue: 0, submit: 0, seq: 0, packet: 0 });
        let mut trace = trace.native_decision_trace().unwrap();
        assert_eq!(spans.operand_interval(2, Some(CopyOperand::Store(0)), &mut trace), expected);
        assert_eq!(spans.memo.get(&2).copied(), expected.ok());
        if expected.is_ok() {
            assert_eq!(spans.operand_interval(2, Some(CopyOperand::Store(0)), &mut trace), expected);
        }

        let kind = if expected.is_ok() { "pass" } else { "fail" };
        let names = ReplayOn::seal_batch(&mut scope).events().map(|(event, _, _)| event.branch()).collect::<Vec<_>>();
        let guard = format!("wifcomp.copy.{guard}.{kind}");
        let store = format!("wifcomp.copy.store_span.{kind}");
        let mut branches = vec![guard.as_str(), store.as_str()];
        if expected.is_ok() {
            branches.push(store.as_str());
        }
        assert_eq!(names, branches);
    }
}


const STORE_CLASSES: &[(&str, &str)] = &[("copy-dispatch", "nonempty_stores")];
const GUARD_CLASSES: &[(&str, &str)] = &[("copy-dispatch", "compare_guard")];
const SLOT_CLASSES: &[(&str, &str)] = &[("copy-dispatch", "occupied_slot")];
const LOAD_CLASSES: &[(&str, &str)] = &[("copy-dispatch", "load_producer")];
const OFFSET_CLASSES: &[(&str, &str)] = &[
    ("copy-dispatch", "record_lowered"), ("copy-dispatch", "inner_lowered"),
    ("copy-dispatch", "record_interval"), ("copy-dispatch", "inner_interval"),
];
const STORE_PREMISE: &str = "CopyShape came from prove and all per-store address probes succeeded";
const GUARD_PREMISE: &str = "the guard node came from the admitted compare or SAVEEXEC prefix";
const SLOT_PREMISE: &str = "store tile completion passed before consuming each slot";
const LOAD_PREMISE: &str = "the selected store dword survived memory_op and owns an occupied tile slot";
const OFFSET_PREMISE: &str = "the MUBUF source address lowered and its full interval passed over the same launch and clips";

fn verified_store_domain(classes: &[(&str, &str)], premise: &str) -> bool {
    let mut f = Fixtures { batch: WitnessBatch::default(), inputs: Vec::new() };
    f.program(&[end()], 12, Some(pw::NO_STORE), &[all("program.stores", "no_store", false)]);
    let inputs = dispatch_domain_inputs(&mut f);
    classes == STORE_CLASSES && premise == STORE_PREMISE && inputs.contains(&COPY_STORE_NONEMPTY)
}

fn verified_guard_domain(classes: &[(&str, &str)], premise: &str) -> bool {
    let mut f = Fixtures { batch: WitnessBatch::default(), inputs: Vec::new() };
    let mut checks = 0;
    // LT/LE put the lane on the left and GT/GE put it on the right.
    // The prefix proof is shared by both EXEC writers.
    for (op, a, b) in [("lt", 256, 4), ("le", 256, 4), ("gt", 136, 0), ("ge", 136, 0)] {
        for x in ["", "x"] {
            let compare = tests::vopc(&format!("v_cmp{x}_{op}_u32"), a, b);
            let mut p = vec![vop1("v_mov_b32", 4, 144), compare];
            if x.is_empty() {
                p.push(sop1("s_and_saveexec_b32", 14, 106));
            }
            p.extend(load(3, 0));
            p.extend(store(3, 0));
            p.push(end());
            let shape = prove(&rdna::decode_native_program(&p).unwrap(), 12).unwrap();
            assert_eq!(shape.guards.len(), 1);
            assert!(matches!(shape.nodes[shape.guards[0] as usize], Nd::Cmp(..)));
            checks += 1;
        }
    }
    let inputs = dispatch_domain_inputs(&mut f);
    classes == GUARD_CLASSES && premise == GUARD_PREMISE && checks == 8 && inputs.contains(&COPY_GUARD_FORM)
}

fn verified_slot_domain(classes: &[(&str, &str)], premise: &str) -> bool {
    let mut f = Fixtures { batch: WitnessBatch::default(), inputs: Vec::new() };
    // Exercise the native completion gate across all subsets of a 4-word
    // tile. Its filter runs before the fixed occupied-slot iteration.
    for mask in 0u32..16 {
        let mut trace = Trace::<false>::new(None, At { queue: 0, submit: 0, seq: 0, packet: 0 });
        let slots: Vec<_> = (0..4).map(|i| (mask & (1 << i) != 0).then_some((0, i))).collect();
        let complete = store_tile_completion(slots.iter().all(Option::is_some), &mut trace);
        assert_eq!(complete.is_ok(), mask == 15);
        if complete.is_ok() {
            for slot in slots {
                source_slot(slot, 0, &mut trace).unwrap();
            }
        }
    }
    let inputs = dispatch_domain_inputs(&mut f);
    classes == SLOT_CLASSES && premise == SLOT_PREMISE && inputs.contains(&COPY_SOURCE_SLOT)
}

fn verified_load_domain(classes: &[(&str, &str)], premise: &str) -> bool {
    let mut f = Fixtures { batch: WitnessBatch::default(), inputs: Vec::new() };
    for (offset, suffix) in ["dword", "dwordx2", "dwordx3", "dwordx4"].into_iter().enumerate() {
        let width = offset + 1;
        for builder in [
            (mubuf(&format!("buffer_load_{suffix}"), 4, 0, 0, false, false, 0),
             mubuf(&format!("buffer_store_{suffix}"), 4, 0, 4, false, false, 0)),
            (global(&format!("global_load_{suffix}"), 4, 0, 0, 0),
             global(&format!("global_store_{suffix}"), 4, 0, 4, 0)),
        ] {
            let (load, store) = builder;
            let p = [&load[..], &store[..], &[end()]].concat();
            let shape = prove(&rdna::decode_native_program(&p).unwrap(), 12).unwrap();
            let words = &shape.stores[0].data;
            assert_eq!(words.len(), width);
            assert!(words.iter().all(|&word| matches!(shape.nodes[word as usize], Nd::Ld(..))));
        }
    }
    let inputs = dispatch_domain_inputs(&mut f);
    classes == LOAD_CLASSES && premise == LOAD_PREMISE && inputs.contains(&COPY_SOURCE_LOAD)
}

fn verified_offset_domain(classes: &[(&str, &str)], premise: &str) -> bool {
    let mut f = Fixtures { batch: WitnessBatch::default(), inputs: Vec::new() };
    // Enumerate the ISA address forms. The address DAG contains off and
    // inner on every path. They are not optional even when the offset is zero.
    for (index, offset) in [(false, false), (false, true), (true, false), (true, true)] {
        let prelude = [vop1("v_mov_b32", 1, 128), vop1("v_mov_b32", 2, 128)];
        let load = mubuf("buffer_load_dword", 3, 1, 0, index, offset, 0);
        let p = [&prelude[..], &load[..], &store(3, 0), &[end()]].concat();
        let u = [raw_vs(0x20_0000, 4, 256), raw_vs(0x10_0000, 4, 256), [0; 4]].concat();
        f.dispatch(&p, &u, RSRC2, None, &[
            ("source_buffer_offset", Some(0), "record_lowered", true),
            ("source_buffer_offset", Some(1), "inner_lowered", true),
            ("source_buffer_offset", Some(2), "record_interval", true),
            ("source_buffer_offset", Some(3), "inner_interval", true),
        ]);
    }
    classes == OFFSET_CLASSES && premise == OFFSET_PREMISE
}

fn dispatch_domain_inputs(f: &mut Fixtures) -> Vec<RowKey<'static>> {
    dispatch_cases(f);
    f.inputs.iter().map(|input| input.row).collect()
}

pub(crate) fn domain_proofs() -> Vec<DomainProof<'static>> {
    [
        (COPY_STORE_NONEMPTY, "wifcomp.copy.store_nonempty", "wifcomp.copy.store_nonempty.pass",
         "Native CopyShape stores", STORE_PREMISE, STORE_CLASSES,
         "prove refuses an empty store list. The address loop appends each successful store or returns its error before this access.",
         verified_store_domain as fn(&[(&str, &str)], &str) -> bool),
        (COPY_GUARD_FORM, "wifcomp.copy.guard_form", "wifcomp.copy.guard_form.pass",
         "AMD RDNA2 ISA V_CMP and V_CMPX", GUARD_PREMISE, GUARD_CLASSES,
         "Both compare paths append a guard only after prefix_cmp matches Nd::Cmp. Build nodes are immutable and the four unsigned comparison orders exhaust CmpOp.",
         verified_guard_domain),
        (COPY_SOURCE_SLOT, "wifcomp.copy.source_slot", "wifcomp.copy.source_slot.pass",
         "Native exact dword tiling", SLOT_PREMISE, SLOT_CLASSES,
         "Both sparse and dense paths require completion, and neither changes a slot between completion and consumption.",
         verified_slot_domain),
        (COPY_SOURCE_LOAD, "wifcomp.copy.source_load", "wifcomp.copy.source_load.pass",
         "Native CopyShape and AMD RDNA2 ISA load/store dataflow", LOAD_PREMISE, LOAD_CLASSES,
         "Every memory_op store checks each dword for Nd::Ld before storing its node ID. The completed store and the program node list are immutable at consumption.",
         verified_load_domain),
        (COPY_SOURCE_BUFFER_OFFSET, "wifcomp.copy.source_buffer_offset", "wifcomp.copy.source_buffer_offset.lower.pass",
         "AMD RDNA2 ISA section 8.1.5 byte and record offsets", OFFSET_PREMISE, OFFSET_CLASSES,
         "For both OFFEN values, off equals inner when IDXEN is clear and is stride times index plus inner otherwise. The source address contains off, and both graphs are visited before the interval's lane clip applies. Repeating either child with the same launch, word provider, and clips cannot introduce a new refusal.",
         verified_offset_domain),
    ].into_iter().map(|(row, predicate, branch, source, premises, classes, exclusion, executable)| {
        DomainProof {
            row, direction: Direction::PassesForAll, predicate, branch, source, premises, classes, exclusion,
            test: "fixcompa2_witnesses", executable, earlier_stop: None, stop_inputs: &[],
        }
    }).collect()
}
