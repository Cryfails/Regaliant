//! Package O. Replace this refusal when the implementation lands.
pub(crate) mod history;
pub(crate) mod windows;

#[allow(dead_code)]
pub(crate) fn unavailable() -> Result<(), &'static str> {
    Err("cpu_writes_unavailable")
}
