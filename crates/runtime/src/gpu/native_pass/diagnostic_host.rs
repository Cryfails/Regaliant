//! Package P. Replace this refusal when the implementation lands.

#[allow(dead_code)]
pub(crate) fn unavailable() -> Result<(), &'static str> {
    Err("diagnostic_host_unavailable")
}
