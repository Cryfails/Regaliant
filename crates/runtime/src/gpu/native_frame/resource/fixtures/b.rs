use crate::gpu::native_frame::live::{
    fixture_completed_cpu_output, fixture_cross_flip_protection, fixture_output_receipts,
};

#[test]
fn multiple_output_receipt() {
    fixture_output_receipts();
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
