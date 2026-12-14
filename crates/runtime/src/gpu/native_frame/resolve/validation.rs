//! Package W. Replace this refusal when the implementation lands.

#[allow(dead_code)]
pub(crate) fn unavailable() -> Result<(), &'static str> {
    Err("gpu_lookup_validation_unavailable")
}
