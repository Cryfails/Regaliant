/// Load valid previous pixels for a partial blended draw. Refuse missing pixels. Include depth, clear, layered, masks, discard and off-viewport cases.
#[test]
fn partial_color_coverage() {
    super::super::super::draw::tests::package_g_partial_color_coverage();
}

/// Prove each zero, empty or inert outcome through the draw recorder. Refuse missing proof or omitted shader side effects.
#[test]
fn accepted_without_draw() {
    super::super::super::draw::tests::package_g_accepted_without_draw();
}
