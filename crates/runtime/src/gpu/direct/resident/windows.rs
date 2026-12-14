//! Buffer homes in the live engine's windows over the game's memory (`native_frame::live::winhost`): a guest range no native home
//! was registered for is the window's buffer at the range's offset, the game's own pages imported in place
//! (`VK_EXT_external_memory_host`) or a copy of read-only pages valid as of the lookup. The window is pinned for the sealed set, so
//! its buffer and memory outlive every submission that keeps the set's holds (`Sealed::retire`); a set dropped unrecorded lets go.

use std::sync::Arc;

use ash::vk;

use super::{Hold, refusal};
use crate::gpu::native_frame::live::VkWindows;

/// Where a pinned guest range is on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowHome {
    pub buffer: vk::Buffer,
    /// The byte offset of the range's first byte in `buffer`.
    pub offset: u64,
    /// The game's pages imported in place (false: a copy of read-only pages).
    pub in_place: bool,
}

/// The windows a sealed set asks for a guest range: the home, and the hold that keeps its buffer and memory.
pub trait GuestWindows: Send + Sync {
    fn pin(&self, base: u64, len: u64) -> Result<(WindowHome, Hold), &'static str>;
}

impl GuestWindows for VkWindows {
    fn pin(&self, base: u64, len: u64) -> Result<(WindowHome, Hold), &'static str> {
        let (buffer, offset, in_place, pin) = self.pin_home(base, len)?;
        Ok((WindowHome { buffer, offset, in_place }, Arc::new(pin)))
    }
}

/// The process's live windows; refused by name before the live engine is installed.
pub fn live() -> Result<Arc<dyn GuestWindows>, &'static str> {
    let windows: Arc<dyn GuestWindows> = VkWindows::live().ok_or(refusal::WINDOWS_UNAVAILABLE)?;
    Ok(windows)
}
