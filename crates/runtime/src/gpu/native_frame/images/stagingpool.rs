//! Pooled device staging buffers of the alias handoff and of the device detile refill (`guestsync.rs` write-back, `refill.rs` refill).
//!
//! Before this file each handoff made two device-local buffers with a GPU address (`Ctx::device_buffer_addressed`: `vkCreateBuffer`,
//! `vkGetBufferMemoryRequirements`, `vkAllocateMemory`, `vkBindBufferMemory`, `vkGetBufferDeviceAddress`) and freed them when the frame's
//! work was done: 0.35 ms (1920 x 1080) to 0.63 ms (3840 x 2160) of CPU a handoff, measured by `alias_handoff_gpu_cost_on_the_device`.
//! A PC engine keeps such buffers and hands them out again (a staging ring or a free list by size class); this is that free list.
//!
//! The rules:
//!
//! * Vulkan, vkDestroyBuffer (VUID-vkDestroyBuffer-buffer-00922) and vkFreeMemory (VUID-vkFreeMemory-memory-00677): "All submitted commands
//!   that refer to" the buffer or its memory "must have completed execution". A pooled buffer goes back to the list at exactly the moment
//!   it would have been destroyed: `NativeImages::release_staging` (a replay's settle) or the live upload line's counter reaching the
//!   queue value of the batch that reads it (`stagingretire::StagingBook`, the frame fences the engine already keeps). So a buffer taken
//!   from the list is never one that queued work still reads or writes.
//! * Vulkan, "Buffer usage": the one buffer is made with every usage a staging use needs (`STORAGE_BUFFER`, `TRANSFER_SRC`, `TRANSFER_DST`,
//!   plus `SHADER_DEVICE_ADDRESS`), so the write-back's copy target and the refill's copy source share the list. Contents are never assumed:
//!   every use writes before it reads (a copy or a kernel fills the regions the next command reads), as with a buffer made new.
//! * A class is a size rounded up to one eighth of its octave (at most 12.5 per cent over, at least 64 KiB): a buffer is taken from its own class
//!   only. The list never holds more than `IDLE_CAP` bytes: a buffer given back over the cap is destroyed (counted `over_cap`), and a buffer
//!   that cannot be made while the list holds idle buffers frees them all and tries once more (counted `trimmed`): idle memory never takes
//!   the place of a live use.
//!
//! Cost: a take is one lock and one map lookup when a buffer of the class is idle (no Vulkan call), else the five calls above; a give is one
//! lock and one push (no call) or the two destroy calls over the cap. Nothing per draw or dispatch.

use crate::gpu::vk::Ctx;
use ash::vk;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// The smallest class: a buffer under it is made at this size.
pub const MIN_CLASS: u64 = 64 << 10;
/// The most the list holds idle, in bytes of class size (two 4K RGBA16F cells of a handoff are 128 MiB).
pub const IDLE_CAP: u64 = 256 << 20;
/// The usage every pooled buffer has (the device address flag is added by `device_buffer_addressed`).
pub const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// The class size of a buffer of `bytes`: `bytes` rounded up to a multiple of one eighth of the power of two at or above it (and to `MIN_CLASS`).
pub fn class_of(bytes: u64) -> u64 {
    if bytes <= MIN_CLASS {
        return MIN_CLASS;
    }
    let octave = bytes.next_power_of_two();
    bytes.next_multiple_of(octave / 8)
}

/// A buffer of the list: its handle, memory and GPU address (0 without buffer device addresses) and its class size.
#[derive(Clone, Copy, Debug)]
pub struct Buf {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub addr: u64,
    pub size: u64,
}

/// What the list has done: the lines `StagingBook::row` prints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Buffers made new (a take that found none idle).
    pub made: u64,
    /// Takes served from the list (no Vulkan call).
    pub reused: u64,
    /// Buffers destroyed on a give because the list was at `IDLE_CAP` (named, never silent).
    pub over_cap: u64,
    /// Idle buffers freed because a new one could not be made.
    pub trimmed: u64,
    /// Idle now: buffers and bytes.
    pub idle: u64,
    pub idle_bytes: u64,
}

/// The idle buffers by class, and what they add up to. No device: the rules of the list are tested on it with made-up handles.
#[derive(Default)]
pub(super) struct List {
    idle: BTreeMap<u64, Vec<Buf>>,
    idle_bytes: u64,
    cap: Option<u64>,
}

impl List {
    fn cap(&self) -> u64 {
        self.cap.unwrap_or(IDLE_CAP)
    }

    /// An idle buffer of `class` (its class size), most recently given first.
    pub(super) fn pop(&mut self, class: u64) -> Option<Buf> {
        let b = self.idle.get_mut(&class).and_then(Vec::pop)?;
        self.idle_bytes -= b.size;
        Some(b)
    }

    /// Keeps `b` idle; Err: the list would hold more than its cap, `b` is handed back to be destroyed.
    pub(super) fn push(&mut self, b: Buf) -> Result<(), Buf> {
        if self.idle_bytes + b.size > self.cap() {
            return Err(b);
        }
        self.idle_bytes += b.size;
        self.idle.entry(b.size).or_default().push(b);
        Ok(())
    }

    /// Every idle buffer, the list empty.
    pub(super) fn drain(&mut self) -> Vec<Buf> {
        self.idle_bytes = 0;
        std::mem::take(&mut self.idle).into_values().flatten().collect()
    }

    pub(super) fn count(&self) -> usize {
        self.idle.values().map(Vec::len).sum()
    }
}

static LIST: Mutex<Option<List>> = Mutex::new(None);
static MADE: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static OVER_CAP: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicU64 = AtomicU64::new(0);

fn with<R>(f: impl FnOnce(&mut List) -> R) -> R {
    f(LIST.lock().get_or_insert_with(List::default))
}

fn destroy(c: &Ctx, b: Buf) {
    unsafe {
        c.device.destroy_buffer(b.buffer, None);
        c.device.free_memory(b.memory, None);
    }
}

/// A buffer of at least `bytes` (its class size): an idle one of the class, else a new one. Err: the device could not make one, even with the
/// idle buffers freed (the text `device_buffer_addressed` gave).
pub fn take(c: &Ctx, bytes: u64) -> Result<Buf, String> {
    let class = class_of(bytes);
    if let Some(b) = with(|l| l.pop(class)) {
        REUSED.fetch_add(1, Ordering::Relaxed);
        return Ok(b);
    }
    let make = || c.device_buffer_addressed(class, USAGE).map(|(buffer, memory, addr)| Buf { buffer, memory, addr, size: class });
    match make() {
        Ok(b) => {
            MADE.fetch_add(1, Ordering::Relaxed);
            Ok(b)
        }
        Err(e) => {
            // Idle buffers are memory no live use needs: give them back to the device and try once more.
            if trim(c) == 0 {
                return Err(e);
            }
            let b = make()?;
            MADE.fetch_add(1, Ordering::Relaxed);
            Ok(b)
        }
    }
}

/// Frees every idle buffer (`trimmed`): what the list holds is memory no live use needs. Returns how many.
pub fn trim(c: &Ctx) -> usize {
    let idle = with(List::drain);
    TRIMMED.fetch_add(idle.len() as u64, Ordering::Relaxed);
    let n = idle.len();
    for b in idle {
        destroy(c, b);
    }
    n
}

/// A buffer no queued work reads or writes any more goes back to the list; over `IDLE_CAP` it is destroyed (`over_cap`).
pub fn give(c: &Ctx, b: Buf) {
    if let Err(b) = with(|l| l.push(b)) {
        OVER_CAP.fetch_add(1, Ordering::Relaxed);
        destroy(c, b);
    }
}

pub fn stats() -> Stats {
    let (idle, idle_bytes) = with(|l| (l.count() as u64, l.idle_bytes));
    Stats {
        made: MADE.load(Ordering::Relaxed),
        reused: REUSED.load(Ordering::Relaxed),
        over_cap: OVER_CAP.load(Ordering::Relaxed),
        trimmed: TRIMMED.load(Ordering::Relaxed),
        idle,
        idle_bytes,
    }
}

/// The `NFRAME LIVE` fields of the list.
pub fn row() -> String {
    let s = stats();
    format!(
        "staging_pool_made={} staging_pool_reused={} staging_pool_over_cap={} staging_pool_trimmed={} staging_pool_idle={} staging_pool_idle_mib={}",
        s.made,
        s.reused,
        s.over_cap,
        s.trimmed,
        s.idle,
        s.idle_bytes >> 20
    )
}

/// Test tool: the cap of idle bytes (None: `IDLE_CAP`). A cap of 0 is a list that keeps nothing: every give destroys, which is how a buffer
/// was handled before this file (the cost test runs both).
#[cfg(test)]
pub fn set_cap(cap: Option<u64>) {
    with(|l| l.cap = cap);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn fake(n: u64, size: u64) -> Buf {
        Buf { buffer: vk::Buffer::from_raw(n), memory: vk::DeviceMemory::from_raw(n), addr: 0x1000 * n, size }
    }

    /// Every size has a class that holds it, at most one eighth of its octave over (64 KiB at the least), and the class of a class is itself.
    #[test]
    fn a_class_holds_its_size_within_an_eighth() {
        for bytes in (0u64..20_000_000).step_by(997).chain([1 << 20, (1 << 20) + 1, 66_355_200, 132_710_400, 63 << 20, (64 << 20) + 1, u64::from(u32::MAX)]) {
            let c = class_of(bytes);
            assert!(c >= bytes && c >= MIN_CLASS, "{bytes}: class {c}");
            assert!(c == MIN_CLASS || c - bytes <= bytes.next_power_of_two() / 8, "{bytes}: class {c} is more than an eighth of its octave over");
            assert_eq!(class_of(c), c, "{bytes}: the class of a class");
        }
        assert_eq!(class_of(0), MIN_CLASS);
        assert_eq!(class_of(1), MIN_CLASS);
        assert_eq!(class_of(MIN_CLASS), MIN_CLASS);
        assert_eq!(class_of(MIN_CLASS + 1), 80 << 10, "64 KiB + 1 is in the octave of 128 KiB, in steps of 16 KiB");
        // The 4K and 1080p RGBA16F cells of the handoff (8 bytes a texel) are within a few per cent of their size.
        for cell in [3840u64 * 2160 * 8, 1920 * 1080 * 8] {
            assert!(class_of(cell) - cell < cell / 16, "{cell}");
        }
    }

    /// A buffer of a class is taken from that class only, the latest given first; a taken buffer is out of the list.
    #[test]
    fn a_list_hands_back_its_own_class_only() {
        let mut l = List::default();
        let (a, b, c) = (class_of(5 << 20), class_of(5 << 20), class_of(9 << 20));
        assert!(l.pop(a).is_none(), "an empty list has nothing");
        l.push(fake(1, a)).unwrap();
        l.push(fake(2, b)).unwrap();
        l.push(fake(3, c)).unwrap();
        assert_eq!((l.count(), l.idle_bytes), (3, a + b + c));
        assert!(l.pop(class_of(7 << 20)).is_none(), "another class is never given");
        assert_eq!(l.pop(a).map(|x| x.buffer.as_raw()), Some(2));
        assert_eq!(l.pop(a).map(|x| x.buffer.as_raw()), Some(1));
        assert!(l.pop(a).is_none());
        assert_eq!((l.count(), l.idle_bytes), (1, c));
        assert_eq!(l.pop(c).map(|x| (x.buffer.as_raw(), x.addr)), Some((3, 0x3000)), "the address goes with the buffer");
        assert_eq!((l.count(), l.idle_bytes), (0, 0));
    }

    /// The cap: a buffer that would take the list over it is handed back to be destroyed, one that fits is kept, and a drain empties the list.
    #[test]
    fn a_list_over_its_cap_hands_the_buffer_back() {
        let mut l = List { cap: Some(100 << 20), ..List::default() };
        let size = class_of(40 << 20);
        assert!(l.push(fake(1, size)).is_ok());
        assert!(l.push(fake(2, size)).is_ok());
        let back = l.push(fake(3, size)).expect_err("a third of 40 MiB is over 100 MiB");
        assert_eq!(back.buffer.as_raw(), 3);
        assert_eq!((l.count(), l.idle_bytes), (2, 2 * size));
        let all = l.drain();
        assert_eq!((all.len(), l.count(), l.idle_bytes), (2, 0, 0));
        assert!(l.push(fake(4, size)).is_ok(), "a drained list takes buffers again");
        let mut none = List { cap: Some(0), ..List::default() };
        assert!(none.push(fake(5, MIN_CLASS)).is_err(), "a cap of 0 keeps nothing");
        assert_eq!(List::default().cap(), IDLE_CAP);
    }

    /// Needs a device: `lane_test.sh <lane> a_pooled_buffer_is_made_once_and_reused --include-ignored`. A second take of a size of the same class
    /// is the first buffer again (same handle, same address) with no Vulkan allocation, a size of another class is another buffer, and a buffer
    /// can be a copy target, a copy source and a kernel's address.
    #[test]
    #[ignore]
    fn a_pooled_buffer_is_made_once_and_reused() {
        let _device = crate::mem::test_state::DEVICE.lock();
        crate::gpu::vk::init().unwrap();
        let c = crate::gpu::vk::ctx();
        let size = 3 * (1 << 20) + 12_345;
        let a = take(c, size).unwrap();
        assert_eq!(a.size, class_of(size));
        assert_eq!(a.addr != 0, c.device_addresses);
        give(c, a);
        let before = stats();
        let b = take(c, size + 100).unwrap();
        assert_eq!((b.buffer, b.memory, b.addr), (a.buffer, a.memory, a.addr), "the idle buffer of the class is handed out again");
        assert!(stats().reused > before.reused);
        let other = take(c, 9 * (1 << 20)).unwrap();
        assert_ne!(other.buffer, b.buffer);
        for x in [b, other] {
            give(c, x);
        }
    }
}
