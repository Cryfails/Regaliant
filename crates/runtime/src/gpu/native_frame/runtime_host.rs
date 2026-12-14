//! Package N. Replace this refusal when the implementation lands.
pub(crate) mod services;

#[allow(dead_code)]
pub(crate) fn unavailable() -> Result<(), &'static str> {
    Err("runtime_host_unavailable")
}
