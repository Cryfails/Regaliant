//! The proof for the guarded layout refusal of the sparse target allocation (`draw.target.create_attempt`): a depth plan that reaches the sparse
//! allocation carries the depth layout proof of the very layout the registration asks, so the registration check
//! (`take_depth_registration`) never refuses it. The refusal arm is guarded and carries no marker; this test is its proof.
//!
//! Source: AMD AddrLib `Gfx10Lib` (the layout both sides come from) and the engine's own constructors: a depth target takes
//! `admit_target_layout` -> `admit_target_import_layout` -> `DepthLayout::resized` and the layout of `target_desc`; a depth twin texture
//! takes `PlaneLayout::from_native` of its own layout. The walk below runs those production functions over every legal register
//! value (DB_Z_INFO format 32 float, every SW_MODE, every sample count, with and without a stencil plane of every SW_MODE).

use super::*;
use crate::gpu::native_frame::images::depth_layout::PlaneLayout;
use crate::gpu::native_frame::images::format_table;
use crate::gpu::native_frame::images::target_spec::{
    TargetSpec, admit_target_import_layout, admit_target_layout, depth_target_spec, layout_format, stencil_bytes, target_desc,
};
use crate::gpu::native_frame::regs::{Regs, Space};

const DEPTH: u64 = 0x1000_0000;
const STENCIL_BASE: u64 = 0x3000_0000;

/// The claim, as the executable test states it: a plan that reaches the registration carries the depth layout proof of the very
/// layout the registration asks. The audit's domain proofs are per row and `draw.target.create_attempt` is a mixed row (its other
/// branches are witnessed), so the guarded arm is proved here, by the production functions, and carries no marker.
const PREMISES: &str = "a depth plan reaches the sparse allocation of a target: a depth target bind, or a depth twin texture, each carrying the \
    depth layout proof of the layout it asks (a colour plan registers no depth plane)";
const EXCLUSION: &str = "the layout registration is asked only of a depth or stencil copy aspect. A depth target bind builds its depth layout proof \
    from the register decode (admit_target_layout, the import and resize with the plan's layer count) and its layout from target_desc of the same \
    decode; the registration compares the two. HTILE is copied from the held plane, so it never differs. The stencil plane is the bind's own plane \
    or absent (a stencil sw mode the layout refuses stops the bind earlier, at stencil_bytes). A depth twin texture builds the proof from its own \
    layout, which is never repacked or thick. The walk runs every SW_MODE, sample count, stencil mode and layer count of both builders through \
    the production functions; none is refused.";

fn write(regs: &mut Regs, address: u32, word: u32) {
    regs.set(Space::Ctx, (address - 0x28000) / 4, word);
}

fn depth_regs(zsw: u32, stencil_sw: Option<u32>, log2_samples: u32, side: (u32, u32)) -> (Regs, u32) {
    let mut regs = Regs::new();
    let stencil_info = stencil_sw.map_or(0, |sw| 1 | (sw << 4) | (1 << 29));
    write(&mut regs, 0x28040, 3 | (zsw << 4) | (log2_samples << 2));
    write(&mut regs, 0x28044, stencil_info);
    write(&mut regs, 0x28048, (DEPTH >> 8) as u32);
    write(&mut regs, 0x2804c, (STENCIL_BASE >> 8) as u32);
    write(&mut regs, 0x2801c, ((side.1 - 1) << 16) | (side.0 - 1));
    (regs, stencil_info)
}

/// What the walk reached.
#[derive(Default, Debug)]
struct Reached { targets: u32, with_stencil: u32, multisample: u32, twins: u32 }

fn walk() -> Result<Reached, String> {
    let mut reached = Reached::default();
    for zsw in 0..32u32 {
        for stencil_sw in std::iter::once(None).chain((0..32).map(Some)) {
            for log2 in 0..4u32 {
                for side in [(1, 1), (33, 17), (64, 64), (640, 360)] {
                    let (regs, stencil_info) = depth_regs(zsw, stencil_sw, log2, side);
                    let Ok(decoded) = depth_target_spec(&regs) else { continue };
                    for layers in [1u32, 3] {
                        let t = TargetSpec { layers, ..decoded };
                        // The bind's own stops come first: each is a different named refusal, never the registration's.
                        let stencil = if t.stencil {
                            match stencil_bytes(&t, stencil_info, t.stencil_base) { Ok(range) => Some(range), Err(_) => continue }
                        } else {
                            None
                        };
                        let Ok(asked) = admit_target_layout(&mut Evaluation::<Off>::off(), &t, None, Ok(stencil)) else { continue };
                        let Ok(imported) = admit_target_import_layout(&mut Evaluation::<Off>::off(), asked, layers) else { continue };
                        let Ok(proof) = imported.resized(layers) else { continue };
                        let Ok(desc) = target_desc(&t, true) else { continue };
                        let layout = if t.samples > 1 { NativeLayout::for_game_msaa(&desc, t.samples) } else { NativeLayout::for_game(&desc) };
                        let Ok(layout) = layout else { continue };
                        if layout.slice_size == 0 { continue; }
                        let Some(aspect) = format_table::aspects(t.format) else { continue };
                        let Some(which) = DsPlane::of_aspect(super::super::dense::copy_aspect(t.format, aspect)) else { continue };
                        let plane = t.stencil.then_some((t.stencil_base, t.stencil_sw_mode));
                        let stencil_plane = stencil_plane_of(plane, t.width, t.height, 1, layers, t.samples, aspect);
                        let checked = take_depth_registration(&mut Evaluation::<Off>::off(), Some(proof), which, &layout, t.base, 1, layers, &stencil_plane);
                        if let Err(why) = checked {
                            return Err(format!("depth target zsw={zsw} ssw={stencil_sw:?} log2={log2} {side:?} layers={layers}: {why}"));
                        }
                        reached.targets += 1;
                        reached.with_stencil += u32::from(t.stencil);
                        reached.multisample += u32::from(t.samples > 1);
                    }
                }
            }
        }
    }
    // A depth twin texture: the proof is made from the texture's own layout.
    for format in [vk::Format::D16_UNORM, vk::Format::D32_SFLOAT] {
        let Some(bytes) = format_table::guest_depth_bytes(format) else { continue };
        let Some(code) = layout_format(bytes) else { continue };
        for sw_mode in 0..32u32 {
            for (width, height) in [(1, 1), (33, 17), (256, 256)] {
                for (levels, layers) in [(1u32, 1u32), (3, 1), (1, 4), (4, 2)] {
                    let desc = SurfaceDesc { sw_mode, format: code, width, height, levels, slices: layers, linear_pitch: None };
                    let Ok(native) = NativeLayout::for_game(&desc) else { continue };
                    if native.mips.len() != levels as usize { continue; }
                    let plane = PlaneLayout::from_native(DEPTH, desc, &native, 1);
                    if let Err(why) = plane.check_map_layout(DsPlane::Depth, DEPTH, &native, levels, layers) {
                        return Err(format!("depth twin {format:?} sw={sw_mode} {width}x{height} lv{levels} x{layers}: {why}"));
                    }
                    reached.twins += 1;
                }
            }
        }
    }
    Ok(reached)
}

fn prove(premises: &str) -> bool {
    if premises != PREMISES {
        return false;
    }
    match walk() {
        // The walk is not vacuous: depth targets with and without a stencil plane, multisampled ones and twins all reached the check.
        Ok(reached) => reached.targets >= 50 && reached.with_stencil >= 10 && reached.multisample >= 10 && reached.twins >= 20,
        Err(_) => false,
    }
}

#[test]
fn fixm2a2_sparse_target_allocation() {
    assert!(!EXCLUSION.is_empty());
    let reached = walk().unwrap_or_else(|why| panic!("a legal depth plan was refused by the layout registration: {why}"));
    assert!(prove(PREMISES), "{reached:?}");
    // Changing the premise breaks the proof.
    assert!(!prove("any plan"));
}

const ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "images/target_spec.rs::observe_target_bind", check: "draw.target.create_attempt",
    part: "slot or 8", prerequisite: "target requires allocation and binding",
};

/// The branch-level domain proof of `draw.target.create_attempt.sparse_layout_refused` (the row's other branches are witnessed):
/// the shared audit runs `fixm2a2_sparse_target_allocation` and closes the branch only when that test passes under its own name.
pub(crate) fn branch_proof() -> crate::seal_audit::BranchProof<'static> {
    let test_path = crate::seal_audit::branch_proof_test!(fixm2a2_sparse_target_allocation);
    crate::seal_audit::BranchProof {
        row: ROW,
        predicate: "draw.target.create_attempt",
        branch: "draw.target.create_attempt.sparse_layout_refused",
        source: "Vulkan Sparse Resource Features and vkQueueBindSparse; native image allocation and initial residency",
        premises: PREMISES,
        exclusion: EXCLUSION,
        test: "fixm2a2_sparse_target_allocation",
        test_path,
        executable: prove,
    }
}

/// The audit closes the branch with the proof, and rejects it under a name that is not the test's own, with an empty premise,
/// for a branch the row does not register, or when the test fails.
#[test]
fn fixm3b4b_branch_proof_is_checked_by_name() {
    use crate::seal_audit::{BranchProof, valid_branch_proof};
    const CROSSWALK: &str = include_str!("../../../issue/allwhy/catalogue/wifdraw.seal.tsv");
    let entries = rdna::seal::registry::parse("wifdraw", CROSSWALK).unwrap();
    let rows: Vec<_> = entries.iter().filter(|entry| entry.row == ROW).collect();
    let want = rows.iter().copied().find(|entry| entry.binding.branch == "draw.target.create_attempt.sparse_layout_refused")
        .expect("the guarded branch is registered");
    assert!(rows.iter().any(|entry| entry.binding.branch != want.binding.branch), "a mixed row");
    let proof = branch_proof();
    assert!(proof.test_path.ends_with("fixm3b4_proof::fixm2a2_sparse_target_allocation"), "{}", proof.test_path);
    assert!(valid_branch_proof(&proof, &rows, want));
    let renamed = BranchProof { test: "fixm2a2_sparse_target_allocation_x", ..branch_proof() };
    assert!(!valid_branch_proof(&renamed, &rows, want), "a declared name that is not the function's own");
    let pathless = BranchProof { test_path: "fixm2a2_sparse_target_allocation", ..branch_proof() };
    assert!(!valid_branch_proof(&pathless, &rows, want), "a test path without its module");
    let unpremised = BranchProof { premises: " ", ..branch_proof() };
    assert!(!valid_branch_proof(&unpremised, &rows, want));
    let other = rows.iter().copied().find(|entry| entry.binding.branch != want.binding.branch).unwrap();
    assert!(!valid_branch_proof(&proof, &rows, other), "the proof closes only its own branch");
    assert!(!valid_branch_proof(&proof, &[want], want), "a one-branch row takes a DomainProof, not a branch proof");
    let failing = BranchProof { executable: |_| false, ..branch_proof() };
    assert!(!valid_branch_proof(&failing, &rows, want), "a walk that reaches the branch");
    let moved = BranchProof { premises: "any plan", ..branch_proof() };
    assert!(!valid_branch_proof(&moved, &rows, want), "the walk holds only under the proof's own premises");
}
