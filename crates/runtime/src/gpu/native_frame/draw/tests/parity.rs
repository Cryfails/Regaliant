//! The draw and depth families from allwhy6-plan.md, "Existing parity debt".

use super::*;
use crate::gpu::native_frame::{
    images::Must,
    issue::{sched::Tally, taint::Taint},
};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
enum Family {
    Draw,
    Depth,
}

#[derive(Debug, PartialEq)]
struct CensusOutcome {
    cover: BTreeMap<&'static str, u64>,
    pixel_words: BTreeMap<String, u64>,
    target_state: Vec<(&'static str, u64)>,
}

struct Matrix {
    family: Family,
    census: RefCell<[Option<CensusOutcome>; 2]>,
}

#[derive(Debug, PartialEq)]
struct Outcome {
    verdicts: Vec<Verdict>,
    tally: Tally,
    holes: Vec<Hole>,
    reasons: Vec<(String, String)>,
    operations: Vec<String>,
    writes: Vec<(&'static str, u64)>,
    covers: Vec<(u64, (u32, u32), Must)>,
    skipped_writers: Vec<(u64, u64, u64, bool)>,
    taint: Taint,
    passes: Vec<PassViews>,
    bindings: Vec<Vec<u32>>,
    guest_reads: Vec<GuestRange>,
}

impl allwhy::ParityFixture for Matrix {
    type Outcome = Outcome;

    fn run<D: allwhy::ReplayDiagnostics, P: PicturePolicy>(&self, run_all: bool) -> Outcome {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = rig_with::<D::Census, P>();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.lane.set_run_all(run_all);
        r.unrun.run_all = run_all;
        let color = 0x10d0980000;
        let draws = match self.family {
            Family::Draw => vec![(regs_with(color), false), (regs_with(color), true)],
            Family::Depth => {
                r.imgs.start = vec![(DEPTH_BASE, "target_depth"), (DEPTH_BASE, "target_htile")];
                // Use the same depth write and subsequent LESS test as the depth coverage test.
                let writer = regs_with_depth(color, zctl(7), false);
                let reader = regs_with_depth(color, zctl(1), false);
                vec![(writer, false), (reader.clone(), false), (reader, true)]
            }
        };
        let mut totals = D::Totals::default();
        let mut frame = D::start(&totals, 0);
        let mut verdicts = Vec::new();
        let mut tally = Tally::default();
        for (i, (regs, predicated)) in draws.iter().enumerate() {
            let seq = i as u64 + 1;
            let at = At {
                queue: 0,
                submit: 1,
                packet: 0x2000 + 4 * seq,
                seq,
            };
            let c = CommandCtx {
                queue: at.queue,
                submit: at.submit,
                seq,
                opcode: op::DRAW_INDEX_AUTO,
                at: at.packet,
                payload: &[3, 2],
                regs,
                index_base: 0,
                index_count: 0,
                draw_indirect_base: 0,
                dispatch_indirect_base: 0,
                bases_unknown: 0,
                num_instances: 1,
                num_instances_set: !predicated,
                predicated: *predicated,
                instance_ids: None,
            };
            let start = r.holes.0.len();
            r.unrun.cmd = at.cmd();
            let io = Io {
                arena: &r.arena,
                rec: &mut r.rec,
                holes: &mut r.holes,
            };
            let mut cx = Ctx::replay(io, &mut r.imgs, &r.store, &mut r.unrun);
            let verdict = if D::ENABLED {
                let frame = D::collecting(&mut frame);
                let evidence = frame.start(at, c.opcode);
                let verdict = r.lane.draw_observed(&at, &c, &mut cx, evidence);
                let holes = &r.holes.0[start..];
                evidence.actual_holes(at, holes);
                frame.finish(
                    at,
                    c.opcode,
                    verdict,
                    allwhy::first_hole(holes, at, verdict),
                    r.unrun.taint.is_tainted(at.cmd()),
                    false,
                );
                verdict
            } else {
                r.lane.draw(&at, &c, &mut cx)
            };
            let expected = if *predicated {
                Verdict::Skip(refusal::DRAW_PREDICATED)
            } else {
                Verdict::Done
            };
            assert_eq!(verdict, expected, "command {seq} verdict");
            if !*predicated {
                assert_eq!(r.holes.0.len(), start, "command {seq} added a hole");
            }
            tally.note_taint(verdict, r.unrun.taint.is_tainted(at.cmd()));
            verdicts.push(verdict);
        }
        let report = D::finish(frame, &mut totals);
        assert_eq!(report.is_some(), D::ENABLED);
        if let Some(report) = report {
            assert!(report.contains(refusal::NUM_INSTANCES_UNSET), "{report}");
        }
        r.close();
        let mut census = r.lane.take_census_rows();
        let operations = r.take();
        let passes = r.passes.borrow().clone();
        let bindings = r.uploads.borrow().clone();
        let guest_reads = r.arena.reads.borrow().clone();
        assert_eq!(count(&operations, "draw cb"), draws.len() - 1);
        assert!(
            !bindings.is_empty() && count(&operations, "texture ") != 0,
            "the clean draw must bind resources"
        );
        match self.family {
            Family::Draw => {
                assert!(!passes.is_empty() && passes.iter().all(|pass| pass.depth.is_none()))
            }
            Family::Depth => {
                assert!(!passes.is_empty() && passes.iter().all(|pass| pass.depth.is_some()));
                let depth: Vec<_> = r
                    .imgs
                    .covers
                    .iter()
                    .filter(|&&(base, _, _)| base == DEPTH_BASE)
                    .collect();
                assert!(
                    !depth.is_empty(),
                    "both execution modes must record depth writes"
                );
                // DrawLane limits depth overwrite proofs to strict replay. The parity
                // comparison follows that baseline separately for each execution mode.
                assert_eq!(
                    depth.iter().any(|&&(_, _, must)| must != Must::Nothing),
                    !run_all,
                    "depth overwrite coverage"
                );
            }
        }
        if <D::Census as allwhy::Census>::ENABLED {
            let sample = CensusOutcome {
                cover: census.cover,
                pixel_words: census.pixel_words,
                target_state: census.targets.take().collect(),
            };
            let mut saved = self.census.borrow_mut();
            let expected = &mut saved[usize::from(run_all)];
            if let Some(expected) = expected {
                assert_eq!(*expected, sample);
            } else {
                *expected = Some(sample);
            }
        } else {
            assert!(census.cover.is_empty() && census.pixel_words.is_empty());
            assert!(census.targets.take().all(|(_, value)| value == 0));
        }
        Outcome {
            verdicts,
            tally,
            holes: r.holes.0,
            reasons: r
                .holes
                .1
                .iter()
                .map(|reason| (reason.first_text(), reason.text()))
                .collect(),
            operations,
            writes: r.imgs.writes,
            covers: r.imgs.covers,
            skipped_writers: r.unrun.log,
            taint: r.unrun.taint,
            passes,
            bindings,
            guest_reads,
        }
    }
}

#[test]
fn draw_operations_are_invariant_across_recorders() {
    allwhy::check_parity(Matrix {
        family: Family::Draw,
        census: RefCell::default(),
    });
}

#[test]
fn depth_write_and_load_are_invariant_across_recorders() {
    allwhy::check_parity(Matrix {
        family: Family::Depth,
        census: RefCell::default(),
    });
}
