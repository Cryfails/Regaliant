use crate::gpu::native_frame::live::{
    fixture_completed_cpu_output, fixture_cpu_writer_attribution, fixture_cross_flip_protection,
    fixture_dispatch_sibling, fixture_output_receipts,
};

#[test]
fn multiple_output_receipt() {
    fixture_output_receipts();
}

#[test]
fn dispatch_unrecorded_sibling() {
    fixture_dispatch_sibling();
}

#[test]
fn gpu_lookup_positive_outcomes() {
    crate::gpu::native_frame::live::write_claims::fixture_guarded_siblings();
}

#[test]
fn cpu_visibility() {
    crate::gpu::native_frame::live::visibility::fixture_destination_proof();
}

#[test]
fn gap_cross_flip_writer() {
    fixture_cross_flip_protection();
}

#[test]
fn wave3_cpu_visibility() {
    fixture_completed_cpu_output();
}

#[test]
fn cpu_visibility_writer_attribution() {
    fixture_cpu_writer_attribution();
}
