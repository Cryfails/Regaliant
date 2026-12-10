//! The lane-form census of a store build (mechanism LaneForms): how many compute programs and sites use the two lane rules whose value
//! the RDNA2 guide does not give and a primary source settles, printed in the build's output. Read-only, once per build over the code the
//! build already reads; nothing here runs per frame.
//!
//! - `dpp_bc1_zero`: a DPP16 shift (`row_shl`, `row_shr`) with BC 1, whose source lane can fall outside the row: it reads 0 and writes (LLVM
//!   AMDGPU modifier syntax, `bound_ctrl`: "Accessing data from an invalid lane will return zero.").
//! - `swizzle_rotate_pseudocode`: `ds_swizzle_b32` in rotate mode with a nonzero mask: the lane map is the pseudocode of RDNA2 ISA 12.13.1,
//!   `j = (i & mask) | ((i + rotate) & ~mask)`, kept in the lane's half.

use std::sync::Mutex;

#[derive(Default)]
struct Census {
    programs: u32,
    dpp_bc1_zero_programs: u32,
    dpp_bc1_zero_sites: u32,
    swizzle_rotate_programs: u32,
    swizzle_rotate_sites: u32,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// A compute program as the build reads it (its code words); a program that does not decode is counted nowhere (the lowering names it).
pub(super) fn note_compute(code: &[u32]) {
    let Ok(insts) = rdna::decode_program(code) else { return };
    let (dpp, rot) = super::lanes::rule_sites(&insts);
    let mut g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = g.get_or_insert_with(Census::default);
    c.programs += 1;
    c.dpp_bc1_zero_sites += dpp;
    c.dpp_bc1_zero_programs += u32::from(dpp != 0);
    c.swizzle_rotate_sites += rot;
    c.swizzle_rotate_programs += u32::from(rot != 0);
}

/// The census as lines for the build's output.
pub(super) fn lines() -> Vec<String> {
    let g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = g.as_ref() else { return vec!["A7 LANE_FORM_CENSUS programs=0 dpp_bc1_zero=0 swizzle_rotate_pseudocode=0".into()] };
    vec![
        format!("A7 LANE_FORM_CENSUS programs={} dpp_bc1_zero={} swizzle_rotate_pseudocode={}", c.programs, c.dpp_bc1_zero_sites, c.swizzle_rotate_sites),
        format!("A7 LANE_FORM dpp_bc1_zero programs={} sites={}", c.dpp_bc1_zero_programs, c.dpp_bc1_zero_sites),
        format!("A7 LANE_FORM swizzle_rotate_pseudocode programs={} sites={}", c.swizzle_rotate_programs, c.swizzle_rotate_sites),
    ]
}
