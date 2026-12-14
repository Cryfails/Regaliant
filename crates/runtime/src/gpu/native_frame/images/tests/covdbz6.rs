// covdbz6, rows COVDBZ-0005, 0007, 0016, 0018: the data rules of the scratch round trip (`prtfault::stored_depth`, `stored_stencil`, `subtract`, `scratch_plan`).
// Sources: Vulkan Fragment Operations (Depth Comparison, Stencil Comparison Operators, Depth Bounds Test), Controlling the Viewport (z in [0, 1]).
use super::*;
use crate::gpu::native_frame::images::prtfault::{scratch_plan, stored_depth, stored_stencil, subtract, Ask, Fault, Px, ScratchAsk, Stored};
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

/// z over a grid of [0, 1] that holds both ends and the values next to them.
fn zs() -> Vec<f32> {
    let mut v: Vec<f32> = (0..=64).map(|i| i as f32 / 64.0).collect();
    v.extend([f32::MIN_POSITIVE, 1.0 - f32::EPSILON / 2.0, 0.5, 1e-7, 0.999_999]);
    v
}

/// Every effect, every compare op, the bounds test off and on (a range that holds 0 and 1, one that holds 0 only, one that holds 1 only, an empty one): a
/// stored depth, where there is one, gives the console's result for every z in [0, 1]; where there is none, no value in [0, 1] does (so the stop is exact);
/// with the bounds test on the value gives the bounds result the plane's other forms give.
#[test]
fn covdbz6_stored_depth_matches_a_brute_model() {
    let candidates: Vec<f32> = zs();
    let bounds: [Option<[f32; 2]>; 5] = [None, Some([0.0, 1.0]), Some([0.0, 0.5]), Some([0.5, 1.0]), Some([0.25, 0.75])];
    for fault in [Fault::One, Fault::Fail, Fault::Pass] {
        for op in OPS {
            for b in bounds {
                let want = |z: f32| match fault {
                    Fault::One => cmp(op, z, 1.0),
                    Fault::Fail => false,
                    _ => true,
                };
                let got = stored_depth(fault, op, b);
                match got {
                    Some(v) => {
                        assert!(zs().iter().all(|&z| cmp(op, z, v) == want(z)), "{fault:?} {op:?} stored {v}");
                        let within = |x: f32| b.is_none_or(|[lo, hi]| lo <= x && x <= hi);
                        if fault != Fault::One {
                            assert_eq!(within(v), within(0.0), "{fault:?} {op:?} {b:?}: the bounds result of the zero a missing page reads");
                        }
                    }
                    None => {
                        // No value of [0, 1] gives the result for every z, or the one that does gives another bounds result than the zero page.
                        let within = |x: f32| b.is_none_or(|[lo, hi]| lo <= x && x <= hi);
                        let exact: Vec<f32> = candidates.iter().copied().filter(|&v| zs().iter().all(|&z| cmp(op, z, v) == want(z))).collect();
                        assert!(exact.is_empty() || exact.iter().all(|&v| within(v) != within(0.0)), "{fault:?} {op:?} {b:?}: {exact:?}");
                    }
                }
            }
        }
    }
    // The values the rule names.
    assert_eq!(stored_depth(Fault::One, Op::LESS, None), Some(1.0));
    assert_eq!(stored_depth(Fault::Fail, Op::LESS, None), Some(0.0));
    assert_eq!(stored_depth(Fault::Fail, Op::GREATER, None), Some(1.0));
    assert_eq!(stored_depth(Fault::Pass, Op::LESS_OR_EQUAL, None), Some(1.0));
    assert_eq!(stored_depth(Fault::Pass, Op::GREATER_OR_EQUAL, None), Some(0.0));
    assert_eq!(stored_depth(Fault::Fail, Op::EQUAL, None), None);
    assert_eq!(stored_depth(Fault::Pass, Op::EQUAL, None), None);
    // FAULT_ZERO needs no value.
    assert!(OPS.iter().all(|&op| stored_depth(Fault::Zero, op, None).is_none()));
}

/// The stencil byte over every pair of compare ops, references and masks (0, 0xFF, a middle one), against all 256 bytes: the byte given is the first that gives
/// the result on both faces, and where none is given no byte does. ONE is 0xFF; ZERO none.
#[test]
fn covdbz6_stored_stencil_matches_a_brute_model() {
    let refs_masks = [(0u32, 0u32), (0, 0xFF), (0xFF, 0xFF), (0x7F, 0xFF), (0x35, 0xF0), (0xFF, 0x0F), (0x80, 0x80)];
    let result = |op: Op, r: u32, m: u32, s: u32| {
        let (a, b) = (r & m & 0xFF, s & m & 0xFF);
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
    };
    for fo in OPS {
        for bo in OPS {
            for &(fr, fm) in &refs_masks {
                for &(br, bm) in &refs_masks {
                    let faces = [(fo, fr, fm), (bo, br, bm)];
                    for fault in [Fault::Fail, Fault::Pass] {
                        let want = fault == Fault::Pass;
                        let ok = |s: u32| faces.iter().all(|&(op, r, m)| result(op, r, m, s) == want);
                        match stored_stencil(fault, faces) {
                            Some(s) => {
                                assert!(ok(u32::from(s)) && (0..u32::from(s)).all(|t| !ok(t)), "{fault:?} {faces:?} byte {s}");
                            }
                            None => assert!((0..256).all(|s| !ok(s)), "{fault:?} {faces:?}"),
                        }
                    }
                    assert_eq!(stored_stencil(Fault::One, faces), Some(0xFF));
                    assert_eq!(stored_stencil(Fault::Zero, faces), None);
                }
            }
        }
    }
}

/// `subtract` against a per-pixel model: random holes (inside, across the edges, outside, empty), the empty and the full region.
#[test]
fn covdbz6_subtract_matches_a_per_pixel_model() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % u64::from(n)) as u32
    };
    for round in 0..300 {
        let r = Px { x0: next(6), y0: next(6), x1: 6 + next(10), y1: 6 + next(10) };
        let holes: Vec<Px> = (0..next(5)).map(|_| {
            let (x0, y0) = (next(16), next(16));
            Px { x0, y0, x1: x0 + next(8), y1: y0 + next(8) }
        }).collect();
        let out = subtract(r, &holes);
        for y in 0..20u32 {
            for x in 0..20u32 {
                let in_r = x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1;
                let in_hole = holes.iter().any(|h| x >= h.x0 && x < h.x1 && y >= h.y0 && y < h.y1);
                let n = out.iter().filter(|o| x >= o.x0 && x < o.x1 && y >= o.y0 && y < o.y1).count();
                assert_eq!(n, usize::from(in_r && !in_hole), "round {round} pixel {x},{y} region {r:?} holes {holes:?} out {out:?}");
            }
        }
        assert!(out.iter().all(|o| o.x0 < o.x1 && o.y0 < o.y1));
    }
    // The empty region, no hole, the whole region a hole.
    assert!(subtract(Px { x0: 3, y0: 3, x1: 3, y1: 9 }, &[]).is_empty());
    let r = Px { x0: 0, y0: 0, x1: 8, y1: 8 };
    assert_eq!(subtract(r, &[]), vec![r]);
    assert!(subtract(r, &[Px { x0: 0, y0: 0, x1: 100, y1: 100 }]).is_empty());
}

fn depth_ask(fault: Fault, op: Op) -> Ask {
    Ask { z: Some(fault), z_test: true, z_compare: op, s: None, s_test: false, s_faces: [(Op::ALWAYS, 0, 0); 2], fill_ok: false, mirror_ok: false, more: Default::default() }
}

fn sa(ask: Ask, region: Px) -> ScratchAsk {
    ScratchAsk { ask, level: 0, z_bounds: None, touch: [true, false], write: [true, false], region }
}

/// The plan: holes per layer clipped to the region (two layers that differ keep their own), the stored value only for a plane that has a hole, the planes
/// copied in (a plane touched or written, and depth under a bounds test) and out (written), no plan where no hole is inside the region, and the named stop
/// where a plane that acts over a hole has no value.
#[test]
fn covdbz6_scratch_plan_is_per_layer() {
    let region = Px { x0: 0, y0: 0, x1: 100, y1: 100 };
    let (a, b) = (Px { x0: 10, y0: 10, x1: 20, y1: 20 }, Px { x0: 90, y0: 90, x1: 200, y1: 120 });
    let rects = [vec![vec![a], vec![b]], vec![vec![], vec![]]];
    let plan = scratch_plan(rects.clone(), 3, 2, &sa(depth_ask(Fault::One, Op::LESS), region)).unwrap().unwrap();
    assert_eq!((plan.first_layer, plan.layers, plan.values), (3, 2, Stored { depth: Some(1.0), stencil: None }));
    assert_eq!(plan.holes[0], vec![vec![a], vec![Px { x0: 90, y0: 90, x1: 100, y1: 100 }]], "layers that differ keep their own holes, clipped to the region");
    assert_eq!((plan.copy_in, plan.copy_out), ([true, false], [true, false]));
    assert_eq!(plan.copy_back(0, 0).iter().map(|r| u64::from(r.x1 - r.x0) * u64::from(r.y1 - r.y0)).sum::<u64>(), 100 * 100 - 100);
    assert_eq!(plan.fill(0, 1), &[Px { x0: 90, y0: 90, x1: 100, y1: 100 }]);
    // The region cuts the holes away: no plan, whatever the compare (the draw is as it is).
    let small = Px { x0: 30, y0: 30, x1: 50, y1: 50 };
    for op in OPS {
        assert_eq!(scratch_plan(rects.clone(), 0, 2, &sa(depth_ask(Fault::One, op), small)), Ok(None), "{op:?}");
    }
    // A plane that acts over a hole with no stored value: the named stop; the same plane with no hole in the region needs none.
    assert_eq!(scratch_plan(rects.clone(), 0, 2, &sa(depth_ask(Fault::Fail, Op::EQUAL), region)), Err("no_stored_depth"));
    assert_eq!(scratch_plan(rects.clone(), 0, 2, &sa(depth_ask(Fault::Fail, Op::EQUAL), small)), Ok(None));
    // Depth under a bounds test is copied in even where the draw does not test or write it; a plane the draw only reads is copied in and not out.
    let mut ask = sa(depth_ask(Fault::One, Op::LESS), region);
    ask.touch = [false, false];
    ask.write = [false, false];
    ask.z_bounds = Some([0.0, 1.0]);
    let plan = scratch_plan(rects.clone(), 0, 2, &ask).unwrap().unwrap();
    assert_eq!((plan.copy_in, plan.copy_out), ([true, false], [false, false]));
    // A plane the draw does not use is not looked at: a hole of its own makes no plan and asks no value.
    let mut ask = sa(depth_ask(Fault::One, Op::LESS), region);
    ask.touch = [false, true];
    ask.write = [false, false];
    ask.ask.s = Some(Fault::Zero);
    let rects_s = [vec![vec![], vec![]], vec![vec![a], vec![]]];
    let plan = scratch_plan(rects_s, 0, 2, &ask).unwrap().unwrap();
    assert_eq!((plan.values, plan.copy_in, plan.holes[1][0].clone()), (Stored { depth: None, stencil: None }, [false, true], vec![a]));
}

/// Must change nothing: a draw whose planes have no hole anywhere is no plan, for every effect and compare.
#[test]
fn covdbz6_no_hole_is_no_plan() {
    let region = Px { x0: 0, y0: 0, x1: 100, y1: 100 };
    for fault in [Fault::Zero, Fault::One, Fault::Fail, Fault::Pass] {
        for op in OPS {
            assert_eq!(scratch_plan([vec![vec![], vec![]], vec![vec![], vec![]]], 0, 2, &sa(depth_ask(fault, op), region)), Ok(None));
        }
    }
}
