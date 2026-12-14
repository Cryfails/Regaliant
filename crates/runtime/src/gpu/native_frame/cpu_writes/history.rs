//! Package O. Replace this refusal when the implementation lands.

#[allow(dead_code)]
pub(crate) fn unavailable() -> Result<(), &'static str> {
    Err("cpu_writes_history_unavailable")
}
