//! The device's address bindings as the driver reports them (VK_EXT_device_address_binding_report,
//! on where the driver has it, `DS_NATIVE_ADDRESS_BOOK=0` off): each range of GPU virtual addresses
//! the driver binds or unbinds for an object, kept so that a lost device's faulting address names
//! the object there, or the ones there last and how long before the loss they went. Two losses on
//! 2026-12-06 were writes past the mirror in none of the imports' ranges (runs -015638, -020741),
//! and the executor could not tell what was there.
//!
//! The executor names what it makes (`name`): images, image slabs, buffers by their maker's line.

use ash::vk;
use ash::vk::Handle;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

/// Unbindings kept (the latest), and names kept at most (the oldest forgotten first).
const GONE_MAX: usize = 1 << 16;
const NAMES_MAX: usize = 1 << 17;

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ADDRESS_BOOK").ok().as_deref() != Some("0"))
}

/// What the executor made under a handle.
#[derive(Clone, Copy, Debug)]
pub enum Name {
    /// An image: its format, extent, layers, levels, bytes, and its slab and offset there (None:
    /// memory of its own).
    Image { format: vk::Format, w: u32, h: u32, layers: u32, levels: u32, bytes: u64, slab: Option<(u32, u64)> },
    /// An image's memory of its own (the image's handle).
    OwnMemory { image: u64, bytes: u64 },
    /// An image slab (its number and memory type).
    Slab { n: u32, mt: u32 },
    /// A buffer or its memory, made at this line of the source.
    Buffer { bytes: u64, at: &'static std::panic::Location<'static> },
    /// Host memory imported as a buffer (its address and bytes).
    Import { ptr: u64, bytes: u64 },
    /// A block of system memory pages are copied into, or its buffer (its id and bytes).
    PageBlock { id: u32, bytes: u64 },
}

impl std::fmt::Display for Name {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Name::Image { format, w, h, layers, levels, bytes, slab } => {
                write!(f, "an image {format:?} {w}x{h}x{layers} ({levels} levels, {bytes} bytes, ")?;
                match slab {
                    Some((n, at)) => write!(f, "in slab {n} at {at:#x})"),
                    None => write!(f, "memory of its own)"),
                }
            }
            Name::OwnMemory { image, bytes } => write!(f, "the memory of its own of image {image:#x} ({bytes} bytes)"),
            Name::Slab { n, mt } => write!(f, "image slab {n} (memory type {mt})"),
            Name::Buffer { bytes, at } => write!(f, "a buffer of {bytes} bytes made at {}:{}", at.file(), at.line()),
            Name::Import { ptr, bytes } => write!(f, "an import of host memory {ptr:#x}+{bytes:#x}"),
            Name::PageBlock { id, bytes } => write!(f, "pages' block {id} in system memory ({bytes} bytes)"),
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    base: u64,
    size: u64,
    ty: vk::ObjectType,
    handle: u64,
    internal: bool,
    bound: Option<Instant>,
}

#[derive(Default)]
struct Book {
    /// The bindings now, by (base, handle).
    live: BTreeMap<(u64, u64), Entry>,
    /// The latest unbindings, with when, and the name the handle had then.
    gone: VecDeque<(Entry, Instant, Option<Name>)>,
    names: HashMap<u64, Name>,
    order: VecDeque<u64>,
    binds: u64,
    unbinds: u64,
}

static BOOK: std::sync::LazyLock<Mutex<Book>> = std::sync::LazyLock::new(|| Mutex::new(Book::default()));

fn book() -> std::sync::MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Names `handle` (any Vulkan handle's raw value) as `what` (only while the book is on).
pub fn name(handle: u64, what: impl FnOnce() -> Name) {
    if !on() || handle == 0 {
        return;
    }
    let n = what();
    let mut b = book();
    if b.names.insert(handle, n).is_none() {
        b.order.push_back(handle);
        while b.order.len() > NAMES_MAX {
            if let Some(h) = b.order.pop_front() {
                b.names.remove(&h);
            }
        }
    }
}

/// Names a handle of any type.
pub fn name_of<H: Handle>(h: H, what: impl FnOnce() -> Name) {
    name(h.as_raw(), what);
}

fn note(bind: bool, e: Entry) {
    let mut b = book();
    if bind {
        b.binds += 1;
        b.live.insert((e.base, e.handle), e);
    } else {
        b.unbinds += 1;
        let was = b.live.remove(&(e.base, e.handle)).unwrap_or(e);
        let n = b.names.get(&e.handle).copied();
        if b.gone.len() >= GONE_MAX {
            b.gone.pop_front();
        }
        b.gone.push_back((Entry { size: was.size.max(e.size), ..was }, Instant::now(), n));
    }
}

/// The messenger's callback: the binding reports noted, everything else passed over.
///
/// # Safety
/// Called by the driver with its own callback data.
pub unsafe extern "system" fn callback(_sev: vk::DebugUtilsMessageSeverityFlagsEXT, types: vk::DebugUtilsMessageTypeFlagsEXT, data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>, _user: *mut std::ffi::c_void) -> vk::Bool32 {
    if !types.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) || data.is_null() {
        return vk::FALSE;
    }
    let d = unsafe { &*data };
    let mut p = d.p_next as *const vk::BaseInStructure<'_>;
    while !p.is_null() {
        let s = unsafe { &*p };
        if s.s_type == vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT {
            let x = unsafe { &*(p as *const vk::DeviceAddressBindingCallbackDataEXT<'_>) };
            let (ty, handle) = if d.object_count > 0 && !d.p_objects.is_null() {
                let o = unsafe { &*d.p_objects };
                (o.object_type, o.object_handle)
            } else {
                (vk::ObjectType::UNKNOWN, 0)
            };
            let bind = x.binding_type == vk::DeviceAddressBindingTypeEXT::BIND;
            note(bind, Entry { base: x.base_address, size: x.size, ty, handle, internal: x.flags.contains(vk::DeviceAddressBindingFlagsEXT::INTERNAL_OBJECT), bound: bind.then(Instant::now) });
            break;
        }
        p = s.p_next;
    }
    vk::FALSE
}

fn describe(e: &Entry, name: Option<Name>, now: Instant) -> String {
    let n = name.map_or(String::new(), |n| format!(", {n}"));
    let age = e.bound.map_or("before the book began".to_string(), |t| format!("{:.2} s before", now.duration_since(t).as_secs_f64()));
    format!("{:?} {:#x}{}{n} at {:#x}..{:#x}, bound {age}", e.ty, e.handle, if e.internal { " (the driver's own)" } else { "" }, e.base, e.base + e.size)
}

/// What the book says about device address `a`: the bindings over it now, else its neighbours
/// below and above, and the last unbindings over it.
pub fn which(a: u64) -> String {
    let now = Instant::now();
    let b = book();
    let mut out = Vec::new();
    let over: Vec<String> = b.live.values().filter(|e| a >= e.base && a < e.base + e.size).map(|e| describe(e, b.names.get(&e.handle).copied(), now)).collect();
    if over.is_empty() {
        let below = b.live.values().filter(|e| e.base + e.size <= a).max_by_key(|e| e.base + e.size);
        let above = b.live.values().filter(|e| e.base > a).min_by_key(|e| e.base);
        out.push(format!(
            "bound to nothing now (below: {}; above: {})",
            below.map_or("none".to_string(), |e| format!("{}, ending {:#x} before it", describe(e, b.names.get(&e.handle).copied(), now), a - (e.base + e.size))),
            above.map_or("none".to_string(), |e| format!("{}, starting {:#x} after it", describe(e, b.names.get(&e.handle).copied(), now), e.base - a))
        ));
    } else {
        out.push(format!("bound now to {}", over.join(" and ")));
    }
    let gone: Vec<String> = b.gone.iter().rev().filter(|(e, ..)| a >= e.base && a < e.base + e.size).take(4).map(|(e, t, n)| format!("{}, unbound {:.2} s before", describe(e, *n, now), now.duration_since(*t).as_secs_f64())).collect();
    out.push(if gone.is_empty() { "no unbinding over it among the last 65,536".to_string() } else { format!("unbound over it lately: {}", gone.join("; ")) });
    format!("{a:#x}: {}", out.join("; "))
}

/// The book's counts, for the report.
pub fn census() -> String {
    let b = book();
    format!("{} bindings and {} unbindings reported, {} bound now, {} names", b.binds, b.unbinds, b.live.len(), b.names.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_freed_range_is_named_with_its_unbinding() {
        let t = Some(Instant::now());
        name(0x1111_0000, || Name::Slab { n: 7, mt: 2 });
        note(true, Entry { base: 0x7f00_0000_0000, size: 0x1000_0000, ty: vk::ObjectType::DEVICE_MEMORY, handle: 0x1111_0000, internal: false, bound: t });
        note(true, Entry { base: 0x7f00_2000_0000, size: 0x10_0000, ty: vk::ObjectType::BUFFER, handle: 0x2222_0000, internal: false, bound: t });
        let w = which(0x7f00_0000_0040);
        assert!(w.contains("bound now to DEVICE_MEMORY") && w.contains("image slab 7"), "{w}");
        note(false, Entry { base: 0x7f00_0000_0000, size: 0x1000_0000, ty: vk::ObjectType::DEVICE_MEMORY, handle: 0x1111_0000, internal: false, bound: None });
        let w = which(0x7f00_0000_0040);
        assert!(w.contains("bound to nothing now") && w.contains("unbound over it lately") && w.contains("image slab 7"), "{w}");
        assert!(w.contains("above: BUFFER 0x22220000"), "{w}");
    }
}
