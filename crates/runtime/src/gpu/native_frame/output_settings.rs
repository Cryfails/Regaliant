//! Package U. Replace this refusal when the implementation lands.

#[allow(dead_code)]
pub(crate) fn unavailable() -> Result<(), &'static str> {
    Err("output_settings_unavailable")
}
