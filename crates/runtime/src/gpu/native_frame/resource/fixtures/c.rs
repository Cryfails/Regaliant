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
