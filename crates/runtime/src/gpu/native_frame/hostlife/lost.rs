//! The one funnel for a Vulkan result that can be `VK_ERROR_DEVICE_LOST` (lane fuhostlife2).
//!
//! Vulkan specification, Return Codes: "VK_ERROR_DEVICE_LOST The logical or physical device has been lost. See Lost Device."
//! A lost device can show itself in any call that returns a `VkResult` (the spec's Lost Device section lists no call that cannot
//! return it once the device is lost), so every such call in the native and shared Vulkan paths ends in `vk_lost` (a call that
//! returns `Result<_, vk::Result>`) or `lost_code` (a raw result of a function pointer). The first loss any call sees goes to
//! `hostlife::device_lost` (flag, kept run directory, one log line, one exit); a later one does nothing (`report_device_lost`).
//!
//! * By code, never by text: `ash`'s `Display` of `vk::Result::ERROR_DEVICE_LOST` reads "The logical device has been lost ..."
//!   and never holds the name `ERROR_DEVICE_LOST`, so a match on the formatted error finds nothing; the funnel compares the
//!   `vk::Result` value (`is_lost`).
//! * Native engine only: the call sites are shared with the old core (`vk::present`, `vk::Vk`); the old core keeps its own
//!   rule (`exec::lose_device`) and its behaviour is unchanged: outside the native engine (`native_frame::selected()` false)
//!   the funnel reports nothing.
//! * No device, vendor or driver key: the only input is the `vk::Result` the call returned.
//!
//! Cost (per call): one compare of the returned code on the error side of the result (`map_err` runs its closure only for an
//! `Err`); the closure holds a `&'static str`. No allocation, no lock, no atomic, and no GPU work on a working device. On a
//! loss: one `selected()` read (a `OnceLock`) and one swap in `report_device_lost`, once per process.

use ash::vk;

/// Whether `e` is the lost-device result (by code).
#[inline]
pub fn is_lost(e: vk::Result) -> bool {
    e == vk::Result::ERROR_DEVICE_LOST
}

/// The funnel's decision, pure: when `e` is the lost-device result and `native` (the native engine is running), `report(what)`
/// is called once; `e` comes back unchanged either way. A working device and every other error never call `report`.
#[inline]
pub fn note_with(e: vk::Result, what: &str, native: impl FnOnce() -> bool, report: impl FnOnce(&str) -> bool) -> vk::Result {
    if is_lost(e) && native() {
        report(what);
    }
    e
}

/// Whether the native engine is running: only then does a shared call site report (the old core keeps its own rule).
fn native_now() -> bool {
    #[cfg(test)]
    {
        true
    }
    #[cfg(not(test))]
    {
        super::super::selected()
    }
}

/// `map_err(vk_lost("vkName"))` on a Vulkan call's `Result<_, vk::Result>`: a lost device is reported, the error is unchanged.
#[inline]
pub fn vk_lost(what: &'static str) -> impl FnOnce(vk::Result) -> vk::Result {
    move |e| note_with(e, what, native_now, super::device_lost)
}

/// The same for the pair error of the pipeline and shader-object creators (`Err((created objects, result))`): the result is checked,
/// the pair comes back unchanged.
pub fn vk_lost_pair<T>(what: &'static str) -> impl FnOnce((T, vk::Result)) -> (T, vk::Result) {
    move |(made, e)| (made, note_with(e, what, native_now, super::device_lost))
}

/// The same for a raw result (a function pointer's `vk::Result`): returns `r` unchanged.
#[inline]
pub fn lost_code(r: vk::Result, what: &'static str) -> vk::Result {
    note_with(r, what, native_now, super::device_lost)
}
