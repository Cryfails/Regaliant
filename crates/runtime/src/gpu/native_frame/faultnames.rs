//! Names for the addresses of a device fault (lane fixm5fault): which native allocation holds an address the device
//! reported when it was lost.
//!
//! Vulkan spec, VK_EXT_device_fault, `VkDeviceFaultAddressInfoEXT`: `reportedAddress` is the address that caused the fault
//! and `addressPrecision` "a power of two value that specifies how precisely the device can report the address": the fault
//! lies in `[reportedAddress & ~(addressPrecision - 1), reportedAddress | (addressPrecision - 1)]` (`fault_range`).
//!
//! The native engine's device allocations that a shader or a copy can reach by address are registered here when they are
//! made, each with what the engine knows of it. A bounded history keeps recent
//! frees and handle replacements as diagnostic evidence:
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
use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

const RETIRED_CAP: usize = 512;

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
            Owner::ArenaRun { base, .. } => base.checked_add(offset),
            Owner::FrameSpace { block, .. } => block.checked_add(offset),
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
    generation: u64,
    noted: Option<Duration>,
}

impl Entry {
    fn place(&self, at: u64, lo: u64, hi: u64) -> Option<String> {
        let last = self.va.saturating_add(self.size - 1);
        if hi < self.va || lo > last {
            return None;
        }
        if self.va <= at && at <= last {
            let off = at - self.va;
            return Some(match self.owner.guest_at(off) {
                Some(g) => format!("+{off:#x} = guest {g:#x}"),
                None => format!("+{off:#x}"),
            });
        }
        Some(format!("the fault range meets it at +{:#x}", lo.max(self.va) - self.va))
    }
}

#[derive(Clone, Debug)]
struct Retired {
    handle: u64,
    entry: Entry,
    reason: &'static str,
    retired: Option<Duration>,
}

/// The registry: allocations by handle.
#[derive(Default)]
pub struct Names {
    by_handle: BTreeMap<u64, Entry>,
    retired: VecDeque<Retired>,
    generation: u64,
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
            self.generation += 1;
            let entry = Entry { owner, va, size, generation: self.generation, noted: super::submit::lossrec::since_start() };
            if let Some(old) = self.by_handle.insert(handle, entry) {
                self.retire(handle, old, "handle replaced");
            }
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
        if let Some(old) = self.by_handle.remove(&handle) {
            self.retire(handle, old, "destruction requested");
        }
    }

    fn retire(&mut self, handle: u64, entry: Entry, reason: &'static str) {
        if self.retired.len() == RETIRED_CAP {
            self.retired.pop_front();
        }
        self.retired.push_back(Retired { handle, entry, reason, retired: super::submit::lossrec::since_start() });
    }

    pub fn len(&self) -> usize {
        self.by_handle.len()
    }

    /// The owners that hold `at` or meet the fault range `lo..=hi`, one lookup for each kind of owner. Empty: none.
    pub fn describe(&self, at: u64, lo: u64, hi: u64) -> Vec<String> {
        self.describe_live(at, lo, hi, false)
    }

    fn describe_live(&self, at: u64, lo: u64, hi: u64, with_identity: bool) -> Vec<String> {
        let mut out = Vec::new();
        for rank in 0..=4u8 {
            for (&handle, e) in self.by_handle.iter().filter(|(_, e)| e.owner.rank() == rank) {
                if let Some(place) = e.place(at, lo, hi) {
                    let mut line = format!("{} ({place})", e.owner.label());
                    if with_identity {
                        let noted_us = e.noted.map(|t| t.as_micros());
                        line.push_str(&format!(" handle={handle:#x} generation={} va={:#x}+{:#x} noted_us={noted_us:?}", e.generation, e.va, e.size));
                    }
                    out.push(line);
                }
            }
        }
        out
    }

    fn describe_loss(&self, at: u64, lo: u64, hi: u64) -> Vec<String> {
        let mut out = self.describe_live(at, lo, hi, true);
        for r in self.retired.iter().rev() {
            let e = &r.entry;
            if let Some(place) = e.place(at, lo, hi) {
                let noted_us = e.noted.map(|t| t.as_micros());
                let retired_us = r.retired.map(|t| t.as_micros());
                out.push(format!("recently retired {} ({place}) handle={:#x} generation={} va={:#x}+{:#x} noted_us={noted_us:?} retired_us={retired_us:?}, {}",
                    e.owner.label(), r.handle, e.generation, e.va, e.size, r.reason));
            }
        }
        out
    }
}

static NAMES: Mutex<Names> = Mutex::new(Names { by_handle: BTreeMap::new(), retired: VecDeque::new(), generation: 0 });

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
    if !super::hostlife::is_lost() {
        return NAMES.lock().describe(at, lo, hi);
    }
    NAMES.try_lock().map_or_else(
        || vec!["native allocation registry busy during fault lookup".to_string()],
        |names| names.describe_loss(at, lo, hi),
    )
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
        if matches!(kind.as_str(), "READ_INVALID" | "WRITE_INVALID")
            && let Some(matches) = super::submit::lossrec::fault_buffer_matches(lo, hi, kind == "WRITE_INVALID")
        {
            out.push(format!("address info {i}: {matches}"));
        }
    }
    for (i, (d, code, data)) in r.vendors.iter().enumerate() {
        out.push(format!("vendor info {i}: '{d}' code {code:#x} data {data:#x}"));
    }
    out
}

#[cfg(test)]
mod lossrec_tests {
    use super::*;

    #[test]
    fn lossrec_names_both_fault_classes_and_keeps_prior_allocation_generations() {
        let mut n = Names::default();
        let read = 0x3_1021_3000;
        let write = 0xffff_ffff_0000_f000;
        n.note(4, read + 0x800, 16, Owner::Scratch);
        n.forget(4);
        n.note(4, write, 8, Owner::Scratch);
        let raw = RawFault { addresses: vec![
            ("READ_INVALID".into(), read, 0x1000), ("WRITE_INVALID".into(), write, 0x1000),
        ], ..Default::default() };
        let lines = fault_lines(Some(&raw), &|at, lo, hi| n.describe_loss(at, lo, hi));
        assert!(lines[1].contains("READ_INVALID") && lines[1].contains("range 0x310213000..=0x310213fff"), "{lines:?}");
        assert!(lines[1].contains("recently retired") && lines[1].contains("generation=1"), "{lines:?}");
        assert!(lines[2].contains("WRITE_INVALID") && lines[2].contains("range 0xffffffff0000f000..=0xffffffff0000ffff"), "{lines:?}");
        assert!(lines[2].contains("generation=2") && !lines[2].contains("recently retired"), "{lines:?}");
        assert!(n.describe(read, read, read + 0xfff).is_empty(), "normal lookups still forget freed allocations");
    }

    #[test]
    fn lossrec_allocation_history_wraps_and_top_address_intersects_without_overflow() {
        let mut n = Names::default();
        for i in 1..=RETIRED_CAP as u64 + 1 {
            n.note(1, 2 * i, 1, Owner::Scratch);
            n.forget(1);
        }
        assert_eq!(n.retired.len(), RETIRED_CAP);
        assert!(n.describe_loss(2, 2, 2).is_empty());
        assert_eq!(n.describe_loss(4, 4, 4).len(), 1);

        n.note(2, u64::MAX - 3, 4, Owner::Scratch);
        n.note(2, 0x100, 1, Owner::Scratch);
        let old = n.describe_loss(u64::MAX, u64::MAX, u64::MAX);
        assert_eq!(old.len(), 1);
        assert!(old[0].contains("+0x3") && old[0].contains("handle replaced"), "{old:?}");
        assert!(n.describe(u64::MAX, u64::MAX, u64::MAX).is_empty());
    }
}
