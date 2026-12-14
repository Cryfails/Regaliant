//! Package V. Replace this refusal when the implementation lands.

#[allow(dead_code)]
pub(crate) fn unavailable() -> Result<(), &'static str> {
    Err("native_alternative_tests_unavailable")
}
