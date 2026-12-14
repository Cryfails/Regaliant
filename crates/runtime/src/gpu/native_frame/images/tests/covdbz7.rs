// covdbz7, rows COVDBZ-0005, 0007, 0016, 0018 (third pass): the depth range z can take, the stored values and compare substitutions that follow from it, the
// failing cells that still run, and the rectangles of a mip level above 0 (`images/prtfault.rs`). Sources: Vulkan Fragment Operations (Depth Comparison,
// Stencil Comparison Operators, Depth Clamping and Range Adjustment, Stencil Test), VkClearDepthStencilValue depth (VUID-VkClearDepthStencilValue-depth-00022,
// `coverage/public/covdbz7-clears`), Mesa `gfx103.json` and PAL (DbPRTFaultBehavior: the four names; the meaning is the best evidence, owner G391).
use super::*;
use crate::gpu::native_frame::images::prtfault::{
    depth_substitution, name as pn, nonresident_rects_at, pieces, scratch_plan, stencil_substitution, stored_depth, stored_depth_in, Ask, AskMore, Fault, Piece, Px, ScratchAsk,
    ZRange, ZSub,
};
use vk::CompareOp as Op;

const OPS: [Op; 8] = [Op::NEVER, Op::LESS, Op::EQUAL, Op::LESS_OR_EQUAL, Op::GREATER, Op::NOT_EQUAL, Op::GREATER_OR_EQUAL, Op::ALWAYS];

fn cmp(op: Op, a: f32, b: f32) -> bool {
    match op {
        Op::NEVER => false,
        Op::LESS => a < b,
        Op::EQUAL => a == b,
        Op::LESS_OR_EQUAL => a <= b,
        Op::GREATER => a > b,
        Op::NOT_EQUAL => a != b,
        Op::GREATER_OR_EQUAL => a >= b,
        _ => true,
    }
}

fn next_up(v: f32) -> f32 {
    if v == 0.0 { f32::from_bits(1) } else if v > 0.0 { f32::from_bits(v.to_bits() + 1) } else { f32::from_bits(v.to_bits() - 1) }
}

fn next_down(v: f32) -> f32 {
    -next_up(-v)
}

/// z over a range: both ends, the floats next to them, the middle and a grid.
fn zs(r: ZRange) -> Vec<f32> {
    let mut v: Vec<f32> = (0..=32).map(|i| r.lo + (r.hi - r.lo) * (i as f32 / 32.0)).collect();
    v.extend([r.lo, r.hi, next_up(r.lo), next_down(r.hi)]);
    v.retain(|z| *z >= r.lo && *z <= r.hi);
    v
}

fn ranges() -> Vec<ZRange> {
    let float = |lo, hi, any| ZRange { lo, hi, fixed: false, any };
    vec![
        ZRange::UNIT, float(0.0, 1.0, true), float(0.25, 0.5, false), float(0.25, 0.5, true), float(-2.0, 3.0, true), float(0.5, 0.5, false), float(0.5, 0.5, true),
        float(0.0, 0.5, false), float(0.5, 1.0, false), float(1.0, 1.0, false), float(0.0, 0.0, true),
        ZRange { lo: 0.0, hi: 1.0, fixed: true, any: false }, ZRange { lo: 0.25, hi: 0.5, fixed: true, any: false },
    ]
}

/// The depth plane's stored value, for every fault and compare op, every range (a float and a fixed format, a clear that stores [0, 1] and one that stores any
/// float, a point range), the bounds test off and on: a value given gives the console's result for every z of the range and is storable; where none is given no
/// storable candidate does (so the stop is exact); the unit range gives covdbz6's values (must change nothing).
#[test]
fn covdbz7_stored_depth_matches_a_brute_model() {
    let mut all = ranges();
    for (lo, hi) in [(-0.5, -0.25), (-0.0, next_up(0.0)), (next_down(1.0), 1.0), (f32::MIN, f32::MAX)] {
        all.push(ZRange { lo, hi, fixed: false, any: true });
    }
    for r in all {
        let grid = zs(r);
        let bounds = [
            None, Some([0.0, 1.0]), Some([0.0, 0.1]), Some([0.4, 0.6]),
            Some([0.4, 1.0]), Some([-1.0, -0.4]), Some([0.0, 0.0]),
            Some([-0.5, 0.5]), Some([0.4, f32::MAX]), Some([f32::MIN, -0.4]),
        ];
        for fault in [Fault::One, Fault::Fail, Fault::Pass] {
            for op in OPS {
                for b in bounds {
                    let want = |z: f32| match fault {
                        Fault::One => cmp(op, z, 1.0),
                        Fault::Fail => false,
                        _ => true,
                    };
                    let within = |x: f32| b.is_none_or(|[lo, hi]| lo <= x && x <= hi);
                    let storable = |v: f32| v.is_finite() && (r.any || (0.0..=1.0).contains(&v)) && (!r.fixed || v == 0.0 || v == 1.0);
                    let neighbors = |x: f32| [next_down(x), x, next_up(x)];
                    let valid = |v: f32| {
                        if !storable(v) || within(v) != within(if fault == Fault::One { 1.0 } else { 0.0 }) {
                            return false;
                        }
                        // The two comparisons can only change at v or 1. Include the
                        // exact ties and both adjacent floats along with the endpoints
                        // and grid. In [-2,3] the grid alone misses z == v == 0.
                        let breaks = [v, 1.0].into_iter().flat_map(neighbors).filter(|&z| z >= r.lo && z <= r.hi);
                        grid.iter().copied().chain(breaks).all(|z| cmp(op, z, v) == want(z))
                    };
                    // Over stored v, validity changes only at a range endpoint, a
                    // storage limit, the reference 1 or a depth bound. Every nonempty
                    // open interval between cuts has a witness next to a cut.
                    let cuts = [f32::MIN, f32::MAX, 0.0, 1.0, r.lo, r.hi].into_iter().chain(b.into_iter().flatten());
                    let possible = cuts.flat_map(neighbors).any(valid);
                    let got = stored_depth_in(fault, op, r, b);
                    assert_eq!(got.is_some(), possible, "{r:?} {fault:?} {op:?} {b:?} stored {got:?}");
                    if let Some(v) = got {
                        assert!(valid(v), "{r:?} {fault:?} {op:?} {b:?} stored {v}");
                        if fault == Fault::One { assert_eq!(v, 1.0); }
                    }
                }
            }
        }
    }
    // The unit range is covdbz6's table (must change nothing).
    for (fault, op, want) in [
        (Fault::Fail, Op::NEVER, Some(0.0)), (Fault::Fail, Op::LESS, Some(0.0)), (Fault::Fail, Op::GREATER, Some(1.0)), (Fault::Fail, Op::ALWAYS, None),
        (Fault::Fail, Op::LESS_OR_EQUAL, None), (Fault::Fail, Op::GREATER_OR_EQUAL, None), (Fault::Fail, Op::EQUAL, None), (Fault::Fail, Op::NOT_EQUAL, None),
        (Fault::Pass, Op::ALWAYS, Some(0.0)), (Fault::Pass, Op::GREATER_OR_EQUAL, Some(0.0)), (Fault::Pass, Op::LESS_OR_EQUAL, Some(1.0)), (Fault::Pass, Op::NEVER, None),
        (Fault::Pass, Op::LESS, None), (Fault::Pass, Op::GREATER, None), (Fault::Pass, Op::EQUAL, None), (Fault::Pass, Op::NOT_EQUAL, None),
    ] {
        assert_eq!(stored_depth_in(fault, op, ZRange::UNIT, None), want, "{fault:?} {op:?}");
        assert_eq!(stored_depth(fault, op, None), want, "{fault:?} {op:?} (covdbz6's entry)");
    }
    // What a wider or narrower range gives (written out): a clear that stores any float reaches below 0 and above 1; a viewport that stops short of 0 or 1 makes
    // 0.0 or 1.0 a value outside the range.
    let any = ZRange { lo: 0.0, hi: 1.0, fixed: false, any: true };
    assert!(stored_depth_in(Fault::Fail, Op::EQUAL, any, None).is_some_and(|v| v < 0.0 || v > 1.0));
    assert!(stored_depth_in(Fault::Fail, Op::LESS_OR_EQUAL, any, None).is_some_and(|v| v < 0.0));
    assert!(stored_depth_in(Fault::Pass, Op::LESS, any, None).is_some_and(|v| v > 1.0));
    let narrow = ZRange { lo: 0.25, hi: 0.5, fixed: false, any: false };
    let bounds = Some([0.4, 1.0]);
    assert_eq!(stored_depth_in(Fault::Pass, Op::LESS, narrow, bounds), None);
    assert_eq!(stored_depth_in(Fault::Pass, Op::LESS, ZRange { any: true, ..narrow }, bounds), Some(next_up(1.0)));
    let negative = ZRange { lo: -0.5, hi: -0.25, fixed: false, any: true };
    assert_eq!(stored_depth_in(Fault::Pass, Op::GREATER, negative, Some([-1.0, -0.4])), Some(next_down(-1.0)));
    assert_eq!(stored_depth_in(Fault::Fail, Op::EQUAL, narrow, None), Some(0.0));
    assert_eq!(stored_depth_in(Fault::Pass, Op::NOT_EQUAL, narrow, None), Some(0.0));
    assert_eq!(stored_depth_in(Fault::Fail, Op::LESS_OR_EQUAL, narrow, None), Some(0.0));
    // FAIL NOT_EQUAL and PASS EQUAL only where the range is one value.
    let point = ZRange { lo: 0.5, hi: 0.5, fixed: false, any: false };
    assert_eq!(stored_depth_in(Fault::Fail, Op::NOT_EQUAL, point, None), Some(0.5));
    assert_eq!(stored_depth_in(Fault::Pass, Op::EQUAL, point, None), Some(0.5));
    // A fixed-point format stores 0.0 and 1.0 only: the same point range has no value there.
    let fixed_point = ZRange { fixed: true, ..point };
    assert_eq!(stored_depth_in(Fault::Fail, Op::NOT_EQUAL, fixed_point, None), None);
}

fn one(op: Op, range: ZRange) -> Ask {
    Ask {
        z: Some(Fault::One), z_test: true, z_compare: op, s: None, s_test: false, s_faces: [(Op::ALWAYS, 0, 0); 2], fill_ok: false, mirror_ok: false,
        more: AskMore { z_range: range, ..Default::default() },
    }
}

/// `z <op> 1.0` is a constant (so ONE is a plain pass or fail: no window, no mirror) exactly where it is the same for every z of the range: the unit range gives
/// ALWAYS and LESS_OR_EQUAL pass, NEVER and GREATER fail, the others need a window or a mirror (the named stop here); a range below 1 makes LESS, NOT_EQUAL pass and
/// GREATER_OR_EQUAL, EQUAL fail; a range beyond 1 makes LESS_OR_EQUAL and GREATER no longer constant.
#[test]
fn covdbz7_z_one_constant_follows_the_range() {
    let rect = [Px { x0: 2, y0: 2, x1: 6, y1: 6 }];
    let effect = |op: Op, r: ZRange| match pieces(8, 8, &one(op, r), &rect, &[]) {
        Ok(Some(cut)) => {
            assert!(cut.fills.is_empty() && !cut.mirror, "{op:?} {r:?}: a constant is neither a window nor a mirror");
            assert_eq!(cut.pieces.iter().filter(|p| p.z_keep).count(), 0);
            // PASS forces the test (a piece with z_pass over the rectangle); FAIL leaves no piece over it.
            Some(cut.pieces.iter().any(|p| p.z_pass))
        }
        Ok(None) => unreachable!("a plane with a hole is cut"),
        Err(e) => {
            assert_eq!(e, pn::ONE_COMPARE, "{op:?} {r:?}");
            None
        }
    };
    let unit = ZRange::UNIT;
    for (op, want) in [(Op::ALWAYS, Some(true)), (Op::LESS_OR_EQUAL, Some(true)), (Op::NEVER, Some(false)), (Op::GREATER, Some(false)),
        (Op::LESS, None), (Op::EQUAL, None), (Op::NOT_EQUAL, None), (Op::GREATER_OR_EQUAL, None)] {
        assert_eq!(effect(op, unit), want, "{op:?} over [0, 1] (must change nothing)");
    }
    let below = ZRange { lo: 0.1, hi: 0.9, fixed: false, any: false };
    for (op, want) in [(Op::LESS, true), (Op::LESS_OR_EQUAL, true), (Op::NOT_EQUAL, true), (Op::GREATER, false), (Op::GREATER_OR_EQUAL, false), (Op::EQUAL, false)] {
        assert_eq!(effect(op, below), Some(want), "{op:?} over [0.1, 0.9]");
    }
    let beyond = ZRange { lo: -1.0, hi: 3.0, fixed: false, any: true };
    for op in [Op::LESS_OR_EQUAL, Op::GREATER, Op::LESS, Op::GREATER_OR_EQUAL, Op::EQUAL, Op::NOT_EQUAL] {
        assert_eq!(effect(op, beyond), None, "{op:?} over [-1, 3]");
    }
    assert_eq!(effect(Op::GREATER_OR_EQUAL, ZRange { lo: 1.0, hi: 2.0, fixed: false, any: true }), Some(true));
    assert_eq!(effect(Op::EQUAL, ZRange { lo: 1.0, hi: 1.0, fixed: false, any: false }), Some(true));
}

fn depth_scratch_ask(fault: Fault, op: Op, range: ZRange) -> ScratchAsk {
    ScratchAsk {
        ask: Ask {
            z: Some(fault), z_test: true, z_compare: op, s: None, s_test: false, s_faces: [(Op::ALWAYS, 0, 0); 2], fill_ok: false, mirror_ok: false,
            more: AskMore { z_range: range, ..Default::default() },
        },
        level: 0, z_bounds: None, touch: [true, false], write: [false, false], region: Px { x0: 0, y0: 0, x1: 64, y1: 64 },
    }
}

/// The compare substitution gives both results: the depth compare ALWAYS under FAIL and NEVER under PASS has no stored value; a replaced compare with a resident
/// and a hole value gives the console's result on each, for every z of the range, where the range's clear has room (any float, or a viewport that stops short);
/// it is refused where the draw writes the plane or the bounds test is on, and with a compare that reads the stored value. The stencil faces: a face that is
/// constant over every byte and differs from the behaviour's result becomes EQUAL (resident 0) or NOT_EQUAL (hole 1), the others are kept.
#[test]
fn covdbz7_substitution_gives_both_results() {
    // Depth, brute force over every range and both behaviours.
    for r in ranges() {
        for (fault, op, resident, forced) in [(Fault::Fail, Op::ALWAYS, true, false), (Fault::Pass, Op::NEVER, false, true)] {
            if let Some(ZSub { op: sub, resident: rv, hole: hv }) = depth_substitution(r, resident, forced) {
                assert!(r.any || ((0.0..=1.0).contains(&rv) && (0.0..=1.0).contains(&hv)), "{r:?}: a clear of this device stores {rv} and {hv}");
                assert!(!r.fixed || ((rv == 0.0 || rv == 1.0) && (hv == 0.0 || hv == 1.0)), "{r:?}");
                for z in zs(r) {
                    assert_eq!(cmp(sub, z, rv), resident, "{r:?} {fault:?} {op:?} -> {sub:?}: z {z} over the resident value {rv}");
                    assert_eq!(cmp(sub, z, hv), forced, "{r:?} {fault:?} {op:?} -> {sub:?}: z {z} over the hole value {hv}");
                }
            }
        }
    }
    // The unit range has no room for either behaviour; a clear that stores any float, or a viewport that stops short of 0 and 1, has.
    assert_eq!(depth_substitution(ZRange::UNIT, true, false), None);
    assert_eq!(depth_substitution(ZRange::UNIT, false, true), None);
    assert!(depth_substitution(ZRange { lo: 0.0, hi: 1.0, fixed: false, any: true }, true, false).is_some());
    assert!(depth_substitution(ZRange { lo: 0.0, hi: 1.0, fixed: false, any: true }, false, true).is_some());
    assert!(depth_substitution(ZRange { lo: 0.25, hi: 0.5, fixed: false, any: false }, true, false).is_some());
    // A fixed format stores 0.0 and 1.0 only: with a viewport that stops short of both they are the two values (LESS_OR_EQUAL against 1.0 passes, against 0.0 fails).
    assert!(depth_substitution(ZRange { lo: 0.25, hi: 0.5, fixed: true, any: false }, true, false).is_some());
    assert_eq!(depth_substitution(ZRange { lo: 0.0, hi: 1.0, fixed: true, any: false }, true, false), None);
    // In a plan: the plane is not copied in, the draw's compare is replaced, nothing is stored.
    let region = Px { x0: 0, y0: 0, x1: 64, y1: 64 };
    let hole = Px { x0: 8, y0: 8, x1: 16, y1: 16 };
    let rects = || [vec![vec![hole]], vec![vec![]]];
    let wide = ZRange { lo: 0.0, hi: 1.0, fixed: false, any: true };
    let plan = scratch_plan(rects(), 0, 1, &depth_scratch_ask(Fault::Fail, Op::ALWAYS, wide)).unwrap().unwrap();
    let z = plan.sub.z.expect("the compare is replaced");
    assert_eq!((plan.values.depth, plan.copy_in[0], plan.copy_out[0]), (None, false, false));
    assert!(cmp(z.op, 0.0, z.resident) && cmp(z.op, 1.0, z.resident) && !cmp(z.op, 0.0, z.hole) && !cmp(z.op, 1.0, z.hole), "{z:?}");
    assert_eq!(plan.copy_back(0, 0).iter().map(|r| u64::from(r.x1 - r.x0) * u64::from(r.y1 - r.y0)).sum::<u64>(), 64 * 64 - 64);
    assert_eq!(plan.fill(0, 0), &[hole]);
    // The unit range: the named stop, as covdbz6.
    assert_eq!(scratch_plan(rects(), 0, 1, &depth_scratch_ask(Fault::Fail, Op::ALWAYS, ZRange::UNIT)), Err("no_stored_depth"));
    // The draw writes the plane, or its bounds test is on, or the compare reads the stored value: refused.
    let mut written = depth_scratch_ask(Fault::Fail, Op::ALWAYS, wide);
    written.write = [true, false];
    assert_eq!(scratch_plan(rects(), 0, 1, &written), Err("no_stored_depth"));
    let mut bounded = depth_scratch_ask(Fault::Fail, Op::ALWAYS, wide);
    bounded.z_bounds = Some([0.0, 1.0]);
    assert_eq!(scratch_plan(rects(), 0, 1, &bounded), Err("no_stored_depth"));
    assert_eq!(scratch_plan(rects(), 0, 1, &depth_scratch_ask(Fault::Fail, Op::EQUAL, ZRange::UNIT)), Err("no_stored_depth"));
    // A plane with a value is stored, not substituted (the stored form wins): FAIL LESS over the unit range.
    let plan = scratch_plan(rects(), 0, 1, &depth_scratch_ask(Fault::Fail, Op::LESS, ZRange::UNIT)).unwrap().unwrap();
    assert_eq!((plan.values.depth, plan.sub.z, plan.copy_in[0]), (Some(0.0), None, true));
    assert_eq!(region, plan.region);

    // Stencil: both faces, every pair of constant ops, FAIL and PASS.
    let faces = |a: Op, b: Op| [(a, 0x55, 0xFF), (b, 0x55, 0xFF)];
    for fault in [Fault::Fail, Fault::Pass] {
        let want = fault == Fault::Pass;
        for (a, b) in [(Op::ALWAYS, Op::ALWAYS), (Op::NEVER, Op::NEVER), (Op::ALWAYS, Op::NEVER), (Op::NEVER, Op::ALWAYS)] {
            let sub = stencil_substitution(fault, faces(a, b)).expect("constant faces always have a substitution");
            for (face, orig) in sub.faces.iter().zip([a, b]) {
                let constant = orig == Op::ALWAYS;
                // Over the region (the scratch holds 0) the face gives its own result; over a hole (the scratch holds 1) the behaviour's.
                let result = |op: Op, reference: u32, mask: u32, byte: u32| cmp(op, (reference & mask & 0xFF) as f32, (byte & mask & 0xFF) as f32);
                assert_eq!(result(face.0, face.1, face.2, 0), constant, "{fault:?} {a:?} {b:?} resident");
                assert_eq!(result(face.0, face.1, face.2, 1), want, "{fault:?} {a:?} {b:?} hole");
            }
        }
    }
    // A face that depends on the byte has no substitution (a stored byte serves it, or it is the named stop).
    assert!(stencil_substitution(Fault::Fail, [(Op::LESS, 0x80, 0xFF), (Op::ALWAYS, 0, 0)]).is_none());
    // In a plan: ALWAYS faces under FAIL have no stored byte; the plan replaces them and does not copy the stencil plane in.
    let mut sa = ScratchAsk {
        ask: Ask {
            z: None, z_test: false, z_compare: Op::ALWAYS, s: Some(Fault::Fail), s_test: true, s_faces: faces(Op::ALWAYS, Op::ALWAYS), fill_ok: false, mirror_ok: false,
            more: Default::default(),
        },
        level: 0, z_bounds: None, touch: [false, true], write: [false, false], region,
    };
    let rects_s = [vec![vec![]], vec![vec![hole]]];
    let plan = scratch_plan(rects_s.clone(), 0, 1, &sa).unwrap().unwrap();
    assert!(plan.sub.s.is_some() && plan.values.stencil.is_none() && !plan.copy_in[1], "{plan:?}");
    // A draw that writes the stencil plane keeps the named stop.
    sa.write = [false, true];
    assert_eq!(scratch_plan(rects_s, 0, 1, &sa), Err("no_stored_stencil"));
}

/// A cell where a plane's test fails by the fault behaviour is dropped, as covdbz6, unless the failing fragment still has an effect (`z_fail_runs`: a stencil op
/// that writes, a pixel stage that stores; `s_fail_runs`: a pixel stage that stores): then it is a piece whose test fails (`z_fail`, `s_fail`). A cell where the
/// stencil test fails is a stencil-fail piece whether or not the depth test fails there (the stencil test is first).
#[test]
fn covdbz7_fail_cells_run_where_an_op_or_a_store_acts() {
    let (z_rect, s_rect) = (Px { x0: 0, y0: 0, x1: 4, y1: 8 }, Px { x0: 2, y0: 0, x1: 6, y1: 8 });
    let ask = |zf: bool, sf: bool| Ask {
        z: Some(Fault::Fail), z_test: true, z_compare: Op::LESS, s: Some(Fault::Fail), s_test: true, s_faces: [(Op::ALWAYS, 0, 0); 2], fill_ok: false, mirror_ok: false,
        more: AskMore { z_fail_runs: zf, s_fail_runs: sf, ..Default::default() },
    };
    let piece = |x0, x1, z_fail, s_fail| Piece { rect: Px { x0, y0: 0, x1, y1: 8 }, z_pass: false, s_pass: false, z_keep: false, s_faces: None, z_fail, s_fail };
    // Neither runs: every failing cell is dropped (the same pieces as covdbz6): nothing of the draw is left over [0, 6) x [0, 8).
    let cut = pieces(8, 8, &ask(false, false), &[z_rect], &[s_rect]).unwrap().unwrap();
    assert_eq!(cut.pieces, vec![piece(6, 8, false, false)]);
    // The depth fail runs only: the depth-only cells are z_fail pieces, the stencil-failing cells (where the stencil fails first) stay dropped.
    let cut = pieces(8, 8, &ask(true, false), &[z_rect], &[s_rect]).unwrap().unwrap();
    assert_eq!(cut.pieces, vec![piece(0, 2, true, false), piece(6, 8, false, false)]);
    // The stencil fail runs only: the stencil-failing cells are s_fail pieces (the depth fail never reached there), the depth-only cells are dropped.
    let cut = pieces(8, 8, &ask(false, true), &[z_rect], &[s_rect]).unwrap().unwrap();
    assert_eq!(cut.pieces, vec![piece(2, 6, false, true), piece(6, 8, false, false)]);
    // Both run.
    let cut = pieces(8, 8, &ask(true, true), &[z_rect], &[s_rect]).unwrap().unwrap();
    assert_eq!(cut.pieces, vec![piece(0, 2, true, false), piece(2, 6, false, true), piece(6, 8, false, false)]);
    // Must change nothing: the flags do nothing where no plane fails (FAULT_PASS and the unasked planes give the covdbz6 pieces).
    let pass = Ask { z: Some(Fault::Pass), s: None, s_test: false, ..ask(true, true) };
    let cut = pieces(8, 8, &pass, &[z_rect], &[]).unwrap().unwrap();
    assert!(cut.pieces.iter().all(|p| !p.z_fail && !p.s_fail) && cut.pieces.iter().any(|p| p.z_pass));
}

/// The rectangles of a mip level above 0 come from that level's own layout (a per-pixel model from the layout's own address function): level 0 and level m of one
/// plane differ for the same spans; a tail level is one block of the level's size; a level the layout does not hold and a multisampled layout above level 0 are
/// the named stop.
#[test]
fn covdbz7_mip_level_rects_and_copies() {
    let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 56, width: 400, height: 300, levels: 4, slices: 2, linear_pitch: None }).unwrap();
    let base = 0x40_0000u64;
    // Every other 64 KiB block of the plane (both layers): spans the arena would give.
    let blocks = (layout.slice_size * 2).div_ceil(1u64 << layout.block_log2);
    let spans: Vec<(u64, u64)> = (0..blocks).step_by(2).map(|b| (base + (b << layout.block_log2), base + ((b + 1) << layout.block_log2))).collect();
    let in_spans = |level: usize, layer: u32, x: u32, y: u32| {
        let byte = base + layout.offset(level, layer, x, y);
        spans.iter().any(|&(s, e)| s <= byte && byte < e)
    };
    let mut distinct = false;
    for level in 0..4usize {
        let m = &layout.mips[level];
        for layer in 0..2 {
            let rects = nonresident_rects_at(&layout, base, level as u32, layer, &spans).unwrap_or_else(|e| panic!("level {level} layer {layer}: {e}"));
            if m.tail.is_some() {
                // A tail level is one block of the level's size: the whole level, or nothing.
                let whole = [Px { x0: 0, y0: 0, x1: m.texel_w, y1: m.texel_h }];
                assert_eq!(rects.as_slice(), if in_spans(level, layer, 0, 0) { &whole[..] } else { &[][..] }, "tail level {level} layer {layer}");
                continue;
            }
            let mut seen = vec![0u8; (m.texel_w * m.texel_h) as usize];
            for r in &rects {
                assert!(r.x0 < r.x1 && r.y0 < r.y1 && r.x1 <= m.texel_w && r.y1 <= m.texel_h, "level {level}: {r:?} is outside the level ({} x {})", m.texel_w, m.texel_h);
                for y in r.y0..r.y1 {
                    for x in r.x0..r.x1 {
                        seen[(y * m.texel_w + x) as usize] += 1;
                    }
                }
            }
            for y in 0..m.texel_h {
                for x in 0..m.texel_w {
                    assert_eq!(seen[(y * m.texel_w + x) as usize], u8::from(in_spans(level, layer, x, y)), "level {level} layer {layer} pixel {x},{y}");
                }
            }
            if level > 0 && layer == 0 {
                let level0 = nonresident_rects_at(&layout, base, 0, 0, &spans).unwrap();
                distinct |= rects != level0;
            }
        }
    }
    assert!(distinct, "a level above 0 is not read as level 0");
    // The level-0 form is the level 0 of the same function.
    assert_eq!(crate::gpu::native_frame::images::prtfault::nonresident_rects(&layout, base, 1, &spans), nonresident_rects_at(&layout, base, 0, 1, &spans));
    // A level the layout does not hold, and a multisampled layout above level 0 (one level: VUID-VkImageCreateInfo-samples-02257).
    assert_eq!(nonresident_rects_at(&layout, base, 4, 0, &spans), Err(pn::LAYOUT_UNMODELED));
    let ms = NativeLayout::for_game_msaa(&SurfaceDesc { sw_mode: 24, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None }, 4).unwrap();
    assert_eq!(nonresident_rects_at(&ms, base, 1, 0, &[(base, base + 1)]), Err(pn::LAYOUT_UNMODELED));
}
