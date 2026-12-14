/// Use the ordered RGBA16F writer and R32_UINT reader. Check the exact 64 KiB receipt. Missing backing refuses.
#[test]
#[ignore = "package C fills this"]
fn handoff_64_kib() {
    panic!("package C: handoff_64_kib fixture missing");
}

/// Restore four ordered layers including two dropped cells. Reject one unproved layer, older fill and partial overclaim.
#[test]
#[ignore = "package C fills this"]
fn four_layer_fill() {
    panic!("package C: four_layer_fill fixture missing");
}

/// Read the actual last game writes across metadata boundaries. Refuse absent, stale and partially replaced bytes.
#[test]
#[ignore = "package C fills this"]
fn metadata_buffer() {
    panic!("package C: metadata_buffer fixture missing");
}

/// Reproduce the first 64 KiB handoff through the real transfer path. Verify an independent region is unchanged.
#[test]
#[ignore = "package C fills this"]
fn wave3_handoff_control() {
    panic!("package C: wave3_handoff_control fixture missing");
}
