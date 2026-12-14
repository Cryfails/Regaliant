//! Names for the addresses of a device fault (lane fixm5fault): which native allocation holds an address the device
//! reported when it was lost.
//!
//! Vulkan spec, VK_EXT_device_fault, `VkDeviceFaultAddressInfoEXT`: `reportedAddress` is the address that caused the fault
//! and `addressPrecision` "a power of two value that specifies how precisely the device can report the address": the fault
//! lies in `[reportedAddress & ~(addressPrecision - 1), reportedAddress | (addressPrecision - 1)]` (`fault_range`).
//!
//! The native engine's device allocations that a shader or a copy can reach by address are registered here when they are
//! made and forgotten when they are freed, each with what the engine knows of it:
//! * an arena run (`issue::arena::GpuArena`): the guest base and length it holds,
//! * a frame-space block of the arena: the guest block,
//! * the plane-copy scratch buffer of the image store (`images::scratch_for`),
//! * a staging buffer held until a submit completes (`images::hold`), with the queue slot that recorded its work,
//! * an image (guest base, size, layers, levels), by the address its memory is bound at.
//!
//! Image memory has no address Vulkan can be asked for: only the VK_EXT_device_address_binding_report callback names the
//! address a bind put it at, and that extension is not enabled. So no image is registered today (`note_image` is its
//! entry, used by the tests and by that callback when it lands): a fault inside image memory reads "outside every engine
//! allocation named here", which says the address is in none of the others, not that it is outside an image.
//!
//! Cost: nothing per frame and nothing per command. One address query, one lock and one map insert when such a buffer is
//! made or freed (the staging buffers: once per image upload). `describe` runs once, on a device loss, one pass per kind of
//! owner.

use parking_lot::Mutex;
use std::collections::BTreeMap;

/// The kinds of owner, in the order the lookup asks them: one pass each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Owner {
    /// A run of the arena: the guest range it holds.
    ArenaRun { base: u64, len: u64 },
    /// A frame-space block of the arena: the guest block it stands for.
    FrameSpace { block: u64, len: u64 },
    /// The image store's plane-copy scratch buffer.
    Scratch,
    /// A buffer held until a submit completes: what it was made for, and the queue slot whose call recorded the work.
    Staged { what: &'static str, slot: usize },
    /// An image: the guest base, size, layers and levels it was made with.
    Image { guest: u64, size: u64, layers: u32, levels: u32 },
}

impl Owner {
    fn rank(&self) -> u8 {
        match self {
            Owner::ArenaRun { .. } => 0,
            Owner::FrameSpace { .. } => 1,
            Owner::Scratch => 2,
            Owner::Staged { .. } => 3,
            Owner::Image { .. } => 4,
        }
    }

    fn label(&self) -> String {
        match self {
            Owner::ArenaRun { base, len } => format!("native arena run guest {base:#x}+{len:#x}"),
            Owner::FrameSpace { block, len } => format!("native frame-space block guest {block:#x}+{len:#x}"),
            Owner::Scratch => "native plane-copy scratch buffer".to_string(),
            Owner::Staged { what, slot } => format!("native staging buffer ({what}, batch slot {slot})"),
            Owner::Image { guest, size, layers, levels } => format!("native image guest {guest:#x} size {size:#x} ({layers} layers, {levels} levels)"),
        }
    }

    /// The guest address `offset` bytes into the owner, where it stands for guest memory.
    fn guest_at(&self, offset: u64) -> Option<u64> {
        match self {
            Owner::ArenaRun { base, .. } => Some(base + offset),
            Owner::FrameSpace { block, .. } => Some(block + offset),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    owner: Owner,
    /// The device address of the allocation's start (never 0: a buffer without an address is not registered).
    va: u64,
    size: u64,
}

/// The registry: allocations by handle.
#[derive(Default)]
pub struct Names {
    by_handle: BTreeMap<u64, Entry>,
}

/// The fault range of one address info (spec above). A precision that is not a power of two (zero included) names the
/// reported address alone: the spec defines no range for it.
pub fn fault_range(reported: u64, precision: u64) -> (u64, u64) {
    if precision.is_power_of_two() {
        (reported & !(precision - 1), reported | (precision - 1))
    } else {
        (reported, reported)
    }
}

impl Names {
    /// Registers (or replaces) the allocation `handle` at device address `va`, `size` bytes. `va` 0 is not registered.
    pub fn note(&mut self, handle: u64, va: u64, size: u64, owner: Owner) {
        if va != 0 && size != 0 {
            self.by_handle.insert(handle, Entry { owner, va, size });
        }
    }

    /// A buffer held until a submit completes. A buffer already known by another owner keeps that name (the scratch buffer a
    /// larger one replaced is held, and stays "the plane-copy scratch buffer").
    pub fn note_held(&mut self, handle: u64, va: u64, size: u64, what: &'static str, slot: usize) {
        if !self.by_handle.contains_key(&handle) {
            self.note(handle, va, size, Owner::Staged { what, slot });
        }
    }

    pub fn forget(&mut self, handle: u64) {
        self.by_handle.remove(&handle);
    }

    pub fn len(&self) -> usize {
        self.by_handle.len()
    }

    /// The owners that hold `at` or meet the fault range `lo..=hi`, one lookup for each kind of owner. Empty: none.
    pub fn describe(&self, at: u64, lo: u64, hi: u64) -> Vec<String> {
        let mut out = Vec::new();
        for rank in 0..=4u8 {
            for e in self.by_handle.values().filter(|e| e.owner.rank() == rank) {
                let end = e.va + e.size;
                if hi < e.va || lo >= end {
                    continue;
                }
                let place = if e.va <= at && at < end {
                    let off = at - e.va;
                    match e.owner.guest_at(off) {
                        Some(g) => format!("+{off:#x} = guest {g:#x}"),
                        None => format!("+{off:#x}"),
                    }
                } else {
                    // (The range meets the allocation, the reported address itself lies outside it.)
                    format!("the fault range meets it at +{:#x}", lo.max(e.va) - e.va)
                };
                out.push(format!("{} ({place})", e.owner.label()));
            }
        }
        out
    }
}

static NAMES: Mutex<Names> = Mutex::new(Names { by_handle: BTreeMap::new() });

fn address(buffer: ash::vk::Buffer) -> u64 {
    crate::gpu::vk::try_ctx().map_or(0, |c| c.buffer_address(buffer))
}

fn raw(buffer: ash::vk::Buffer) -> u64 {
    use ash::vk::Handle;
    buffer.as_raw()
}

/// An arena run was made.
pub fn note_arena_run(buffer: ash::vk::Buffer, base: u64, len: u64) {
    let va = address(buffer);
    NAMES.lock().note(raw(buffer), va, len, Owner::ArenaRun { base, len });
}

/// A frame-space block of the arena was made.
pub fn note_frame_space(buffer: ash::vk::Buffer, block: u64, len: u64) {
    let va = address(buffer);
    NAMES.lock().note(raw(buffer), va, len, Owner::FrameSpace { block, len });
}

/// The image store's plane-copy scratch buffer was made.
pub fn note_scratch(buffer: ash::vk::Buffer, size: u64) {
    let va = address(buffer);
    NAMES.lock().note(raw(buffer), va, size, Owner::Scratch);
}

/// A buffer is held until a submit completes (`slot`: the queue slot whose call recorded the work that reads it).
pub(super) fn note_held(device: &crate::gpu::vk::Ctx, buffer: ash::vk::Buffer, size: u64, what: &'static str, slot: usize) {
    let va = device.buffer_address(buffer);
    NAMES.lock().note_held(raw(buffer), va, size, what, slot);
}

/// The buffer is about to be destroyed: call before `vkDestroyBuffer`.
pub fn forget(buffer: ash::vk::Buffer) {
    NAMES.lock().forget(raw(buffer));
}

/// An image whose memory is bound at device address `va` (see the module text: no source of `va` is enabled yet).
#[allow(dead_code)]
pub fn note_image(image: u64, va: u64, size: u64, guest: u64, layers: u32, levels: u32) {
    NAMES.lock().note(image, va, size, Owner::Image { guest, size, layers, levels });
}

/// What the native owners say of a fault address: the lines of `Names::describe` on the process registry.
pub fn describe(at: u64, lo: u64, hi: u64) -> Vec<String> {
    NAMES.lock().describe(at, lo, hi)
}

/// The device's raw fault report (`VkDeviceFaultInfoEXT` with its address and vendor infos), read once after a loss.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RawFault {
    pub description: String,
    /// (address type name, reported address, precision), in the device's order, none dropped.
    pub addresses: Vec<(String, u64, u64)>,
    /// (description, fault code, fault data), in the device's order, none dropped.
    pub vendors: Vec<(String, u64, u64)>,
    /// Size of the vendor binary the device offered (0: none).
    pub binary_len: usize,
}

/// The fallback line of a device that does not offer VK_EXT_device_fault.
pub const NO_DEVICE_FAULT: &str = "(no VK_EXT_device_fault)";

/// The sentence for an address no native owner holds. It names what was asked: not every device allocation is one of these.
pub const OUTSIDE: &str = "outside every engine allocation named here (arena runs, frame-space blocks, plane scratch, staging, images)";

/// The report lines of a device's fault report: `None` is a device that does not offer the extension. `name` gives the owners of
/// (reported address, range start, range end), the empty list when none holds it (`OUTSIDE` is then the line's text).
pub fn fault_lines(report: Option<&RawFault>, name: &dyn Fn(u64, u64, u64) -> Vec<String>) -> Vec<String> {
    let Some(r) = report else { return vec![NO_DEVICE_FAULT.to_string()] };
    let mut out = vec![format!("device fault: '{}' ({} address infos, {} vendor infos)", r.description, r.addresses.len(), r.vendors.len())];
    for (i, (kind, reported, precision)) in r.addresses.iter().enumerate() {
        let (lo, hi) = fault_range(*reported, *precision);
        let owners = name(*reported, lo, hi);
        let owners = if owners.is_empty() { OUTSIDE.to_string() } else { owners.join(" | ") };
        out.push(format!("address info {i}: {kind} at {reported:#x}, range {lo:#x}..={hi:#x} (precision {precision:#x}): {owners}"));
    }
    for (i, (d, code, data)) in r.vendors.iter().enumerate() {
        out.push(format!("vendor info {i}: '{d}' code {code:#x} data {data:#x}"));
    }
    out
}
