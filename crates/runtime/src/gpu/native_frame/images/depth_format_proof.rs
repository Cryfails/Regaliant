//! The branch proof of `draw.depth.bind_format.unmapped_depth` (covdbz3): a depth-only bind never reaches the unmapped-depth refusal.
//!
//! Source: Mesa gfx103 `DB_Z_INFO.FORMAT` (`ZFormat`, a 2 bit field: Z_INVALID 0, Z_16 1, Z_24 2, Z_32_FLOAT 3; the register database and
//! Mesa `ac_descriptors.c`). Z_24 alone maps to Vulkan `X8_D24_UNORM_PACK32` (`format_table::depth_target_pc`, element named there), so
//! every bound depth-only pair maps. The pair (Z_INVALID, no stencil) is unbound: the format is never asked (`draw.target.bound.absent`).
//! The refusal `target_format_unmapped` of that branch was the only line Z_24 alone reached; with it mapped the branch has no legal input.
//! Retired the way earlier rows were (the catalogue's `retired.tsv`, owner: "You can retire them but make them known somewhere"):
//! a branch of a live row closes by a branch proof, and `catalogue/retired.tsv` names it in a comment. Retired by covdbz3.

use ash::vk;
use super::target_spec::depth_pair_decision;
use crate::seal_audit::{BranchProof, valid_branch_proof};
use rdna::seal::RowKey;

const PREMISES: &str = "DB_Z_INFO.FORMAT is a 2 bit field and every bound (format, stencil) pair maps (format_table::depth_target_pc); \
    (Z_INVALID, no stencil) is unbound and never asked";
const EXCLUSION: &str = "the unmapped-depth refusal is the depth-only arm of the bind's format predicate. The 2 bit field has four values: 1, 2 and 3 map \
    (Z_16, Z_24 as the 32-bit word, Z_32_FLOAT) and 0 without stencil is unbound (target_bound_predicate), so no bound depth-only pair is refused. \
    The walk runs all eight pairs through the production bind questions and fails if any depth-only pair is refused, or any pair with stencil \
    reaches the depth-only refusal.";

const ROW: RowKey<'static> = RowKey {
    family: "wifdraw", owner: "images/target_spec.rs::mapped_depth_format", check: "draw.depth.bind_format", part: "predicate part",
    prerequisite: "active DB format and stencil form",
};

/// Walk the whole 2 bit field with and without stencil; returns how many pairs were bound and mapped.
fn walk() -> Result<u32, String> {
    let mut mapped = 0;
    for format in 0..4u32 {
        for stencil in [false, true] {
            match depth_pair_decision(format, stencil) {
                None => {
                    if format != 0 || stencil {
                        return Err(format!("({format}, {stencil}) is bound but was not asked"));
                    }
                }
                Some(Ok(_)) => mapped += 1,
                Some(Err(why)) => return Err(format!("({format}, {stencil}) reached a format refusal: {why}")),
            }
        }
    }
    Ok(mapped)
}

fn prove(premises: &str) -> bool {
    premises == PREMISES && walk().is_ok_and(|mapped| mapped >= 6)
}

#[test]
fn covdbz3_depth_only_unmapped_unreachable() {
    assert!(!EXCLUSION.is_empty());
    let mapped = walk().unwrap_or_else(|why| panic!("{why}"));
    // Z_16, Z_24, Z_32 alone and each with stencil, and (covdbz4) the stencil alone as S8_UINT.
    assert_eq!(mapped, 7);
    assert!(prove(PREMISES));
    assert!(!prove("any pair"));
}

// ---- draw.depth.bind_format.unmapped_combined (covdbz4: the stencil alone maps as S8_UINT) ----

const COMBINED_PREMISES: &str = "DB_Z_INFO.FORMAT is a 2 bit field and every bound (format, stencil) pair maps (format_table::depth_target_pc), \
    the stencil alone (FORMAT 0 with stencil) as S8_UINT";
const COMBINED_EXCLUSION: &str = "the combined-format refusal was the stencil arm of the bind's format predicate, reached by the one pair with stencil the table did not \
    map: DB_Z_INFO.FORMAT 0 (Z_INVALID) with DB_STENCIL_INFO.FORMAT 1. That pair is S8_UINT now (the target has the stencil plane alone, \
    `DepthLayout.depth` None; the device holds it as S8_UINT or in a combined format with the depth aspect unused, `stencil_only_in_combined`). \
    The walk runs all eight pairs through the production bind questions and fails if any pair with stencil is refused. The arm stays in the code \
    as a guard for a wider field.";

fn combined_prove(premises: &str) -> bool {
    premises == COMBINED_PREMISES
        && walk() == Ok(7)
        && matches!(depth_pair_decision(0, true), Some(Ok(vk::Format::S8_UINT)))
}

#[test]
fn covdbz4_stencil_only_unmapped_combined_unreachable() {
    assert!(!COMBINED_EXCLUSION.is_empty());
    assert_eq!(walk(), Ok(7));
    assert!(combined_prove(COMBINED_PREMISES));
    assert!(!combined_prove("any pair"));
}

/// The audit's branch proof for `draw.depth.bind_format.unmapped_combined`.
pub(crate) fn combined_branch_proof() -> BranchProof<'static> {
    let test_path = crate::seal_audit::branch_proof_test!(covdbz4_stencil_only_unmapped_combined_unreachable);
    BranchProof {
        row: ROW,
        predicate: "draw.depth.bind_format",
        branch: "draw.depth.bind_format.unmapped_combined",
        source: "AMD Mesa gfx103.json and AGC register provenance",
        premises: COMBINED_PREMISES,
        exclusion: COMBINED_EXCLUSION,
        test: "covdbz4_stencil_only_unmapped_combined_unreachable",
        test_path,
        executable: combined_prove,
    }
}

#[test]
fn covdbz4_combined_branch_proof_is_checked_by_name() {
    const CROSSWALK: &str = include_str!("../issue/allwhy/catalogue/wifdraw.seal.tsv");
    let entries = rdna::seal::registry::parse("wifdraw", CROSSWALK).unwrap();
    let rows: Vec<_> = entries.iter().filter(|entry| entry.row == ROW).collect();
    let want = rows.iter().copied().find(|entry| entry.binding.branch == "draw.depth.bind_format.unmapped_combined").expect("registered");
    let proof = combined_branch_proof();
    assert!(proof.test_path.ends_with("depth_format_proof::covdbz4_stencil_only_unmapped_combined_unreachable"), "{}", proof.test_path);
    assert!(valid_branch_proof(&proof, &rows, want));
    let renamed = BranchProof { test: "covdbz4_stencil_only_unmapped_combined_unreachable_x", ..combined_branch_proof() };
    assert!(!valid_branch_proof(&renamed, &rows, want));
    let other = rows.iter().copied().find(|entry| entry.binding.branch != want.binding.branch).unwrap();
    assert!(!valid_branch_proof(&proof, &rows, other), "the proof closes only its own branch");
    let failing = BranchProof { executable: |_| false, ..combined_branch_proof() };
    assert!(!valid_branch_proof(&failing, &rows, want));
}

/// The audit's branch proof for `draw.depth.bind_format.unmapped_depth`.
pub(crate) fn branch_proof() -> BranchProof<'static> {
    let test_path = crate::seal_audit::branch_proof_test!(covdbz3_depth_only_unmapped_unreachable);
    BranchProof {
        row: ROW,
        predicate: "draw.depth.bind_format",
        branch: "draw.depth.bind_format.unmapped_depth",
        source: "AMD Mesa gfx103.json and AGC register provenance",
        premises: PREMISES,
        exclusion: EXCLUSION,
        test: "covdbz3_depth_only_unmapped_unreachable",
        test_path,
        executable: prove,
    }
}

/// The audit closes the branch with the proof, and rejects it under another name, an empty premise, another branch of the row, or a
/// failing walk.
#[test]
fn covdbz3_depth_branch_proof_is_checked_by_name() {
    const CROSSWALK: &str = include_str!("../issue/allwhy/catalogue/wifdraw.seal.tsv");
    let entries = rdna::seal::registry::parse("wifdraw", CROSSWALK).unwrap();
    let rows: Vec<_> = entries.iter().filter(|entry| entry.row == ROW).collect();
    let want = rows.iter().copied().find(|entry| entry.binding.branch == "draw.depth.bind_format.unmapped_depth").expect("registered");
    assert!(rows.iter().any(|entry| entry.binding.branch != want.binding.branch), "a mixed row");
    let proof = branch_proof();
    assert!(proof.test_path.ends_with("depth_format_proof::covdbz3_depth_only_unmapped_unreachable"), "{}", proof.test_path);
    assert!(valid_branch_proof(&proof, &rows, want));
    let renamed = BranchProof { test: "covdbz3_depth_only_unmapped_unreachable_x", ..branch_proof() };
    assert!(!valid_branch_proof(&renamed, &rows, want));
    let unpremised = BranchProof { premises: " ", ..branch_proof() };
    assert!(!valid_branch_proof(&unpremised, &rows, want));
    let other = rows.iter().copied().find(|entry| entry.binding.branch != want.binding.branch).unwrap();
    assert!(!valid_branch_proof(&proof, &rows, other), "the proof closes only its own branch");
    let failing = BranchProof { executable: |_| false, ..branch_proof() };
    assert!(!valid_branch_proof(&failing, &rows, want));
}

// ---- draw.depth.form.format_unmapped (the attachment form's own format question, `targets.rs::depth_attachment`) ----

const FORM_PREMISES: &str = "the attachment form asks format_table::depth_target_pc of every bound (DB_Z_INFO.FORMAT, stencil) pair, and every such pair maps";
const FORM_EXCLUSION: &str = "the form's refusal `depth_format_unmapped` was reached by Z_24 alone, the one bound pair the table did not map. With Z_24 alone mapped \
    (X8_D24_UNORM_PACK32) the 2 bit field's bound pairs (1..3 with and without stencil, 0 with stencil as S8_UINT) all map, and (0, no stencil) \
    returns before the question (`draw.target.bound.absent`). The refusal stays in the code as a guard for a wider field.";

const FORM_ROW: RowKey<'static> = RowKey {
    family: "wifdraw", owner: "targets.rs::depth_of", check: "draw.depth.attachment_form", part: "predicate part",
    prerequisite: "depth attachment required with register proof",
};

fn form_walk() -> Result<u32, String> {
    let mut asked = 0;
    for format in 0..4u32 {
        for stencil in [false, true] {
            if format == 0 && !stencil {
                continue;
            }
            super::format_table::depth_target_pc(format, stencil).map_err(|why| format!("({format}, {stencil}): {why}"))?;
            asked += 1;
        }
    }
    Ok(asked)
}

fn form_prove(premises: &str) -> bool {
    premises == FORM_PREMISES && form_walk() == Ok(7)
}

#[test]
fn covdbz3_depth_form_unmapped_unreachable() {
    assert!(!FORM_EXCLUSION.is_empty());
    assert_eq!(form_walk(), Ok(7));
    assert!(form_prove(FORM_PREMISES));
    assert!(!form_prove("any pair"));
}

/// The audit's branch proof for `draw.depth.form.format_unmapped` (both of its scenarios, assume and vary).
pub(crate) fn form_branch_proof() -> BranchProof<'static> {
    let test_path = crate::seal_audit::branch_proof_test!(covdbz3_depth_form_unmapped_unreachable);
    BranchProof {
        row: FORM_ROW,
        predicate: "draw.depth.form",
        branch: "draw.depth.form.format_unmapped",
        source: "AMD DB_DEPTH_CONTROL and DB_Z_INFO; Vulkan depth/stencil attachments",
        premises: FORM_PREMISES,
        exclusion: FORM_EXCLUSION,
        test: "covdbz3_depth_form_unmapped_unreachable",
        test_path,
        executable: form_prove,
    }
}

#[test]
fn covdbz3_depth_form_branch_proof_is_checked_by_name() {
    const CROSSWALK: &str = include_str!("../issue/allwhy/catalogue/wifdraw.seal.tsv");
    let entries = rdna::seal::registry::parse("wifdraw", CROSSWALK).unwrap();
    let rows: Vec<_> = entries.iter().filter(|entry| entry.row == FORM_ROW).collect();
    let wanted: Vec<_> = rows.iter().copied().filter(|entry| entry.binding.branch == "draw.depth.form.format_unmapped").collect();
    assert_eq!(wanted.len(), 2, "the assume and the vary scenario");
    let proof = form_branch_proof();
    for want in wanted {
        assert!(valid_branch_proof(&proof, &rows, want));
        let failing = BranchProof { executable: |_| false, ..form_branch_proof() };
        assert!(!valid_branch_proof(&failing, &rows, want));
        let unpremised = BranchProof { premises: "", ..form_branch_proof() };
        assert!(!valid_branch_proof(&unpremised, &rows, want));
    }
    let other = rows.iter().copied().find(|entry| entry.binding.branch != "draw.depth.form.format_unmapped").unwrap();
    assert!(!valid_branch_proof(&proof, &rows, other));
}
