//! S replaces this refusal with portable lowering for prepared variants.

pub fn unavailable() -> Result<(), &'static str> {
    Err("native_lowering_unavailable")
}
