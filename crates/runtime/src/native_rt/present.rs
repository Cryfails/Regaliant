//! The native renderer's picture in the window (`DS_NATIVE_PRESENT=1`, with the executor
//! drawing every frame, `DS_NATIVE_EXEC_CONTINUOUS=1`): at each flip the executor hands over
//! its own image of the flipped display buffer and the window shows that instead of the
//! translated renderer's (`videoout::present_buffer`, NATIVE-DESIGN.md 7h, 4).
//!
//! Two forms. Shared (with a window, both devices on one GPU): the executor copies its picture
//! into one of `native::exec::SHARE_SLOTS` images whose memory its device exports and main's
//! device imports here; the present blits it and signals `consumed` with the picture's number,
//! which tells the executor the slot is free again. Neither device waits on the other's work.
//! Host (headless runs, `DS_NATIVE_PRESENT_HOST=1`, or no shared memory): the picture read back
//! through host memory as BGRA8 (~33 MB a frame at 4K) and uploaded by the present.
//!
//! While the executor's pictures come (one within `FRESH`), only they are shown, the newest
//! each flip, the window keeping the last when none is newer; before the first, and while it
//! sits out frames, the translated renderer's are.

use ash::vk;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The done shared pictures the window may hold back to show them in order, one a flip (`take`).
const BACKLOG: usize = 2;

/// How long after the executor's last picture the window still waits for its next instead of
/// showing the translated renderer's (a check holds the title for ~3-5 s, the executor's next
/// picture coming after it: at 2 s the window showed the translated renderer's picture at each).
const FRESH: Duration = Duration::from_secs(10);

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PRESENT").ok().as_deref() == Some("1"))
}

/// Why the shared form is not used (empty: it is wanted): it needs a window to show it in
/// (headless runs present a hidden 64x64 image), main's device able to import, and not
/// `DS_NATIVE_PRESENT_HOST=1`.
pub fn shared_why_not() -> String {
    let mut why = Vec::new();
    if !on() {
        why.push("DS_NATIVE_PRESENT is not 1");
    }
    if std::env::var("DS_NATIVE_PRESENT_HOST").ok().as_deref() == Some("1") {
        why.push("DS_NATIVE_PRESENT_HOST=1");
    }
    if !crate::gpu::vk::EXT_MEM_WIN32.load(std::sync::atomic::Ordering::Relaxed) {
        why.push("main's device without VK_KHR_external_memory_win32");
    }
    if crate::gpu::vk::window::get().is_none() {
        why.push("no window");
    }
    why.join(", ")
}

/// A picture's pixels: read back (linear BGRA8) or in a shared slot (picture number `n`, its
/// copy done once the executor's timeline reaches `ready`).
pub enum Pixels {
    Host(Vec<u8>),
    Slot { slot: usize, n: u64, ready: u64 },
}

/// A picture of the executor's, of the display buffer at `addr`.
pub struct Picture {
    pub addr: u64,
    /// The tag of the title's flip it is of (`compare`; 0 while the comparison is off).
    pub tag: u64,
    pub width: u32,
    pub height: u32,
    pub px: Pixels,
}

struct Slot {
    /// The newest picture not yet shown (host pictures), or the shared ones published whose
    /// copies may not be done yet, oldest first.
    newest: Option<Picture>,
    queued: std::collections::VecDeque<Picture>,
    last: Option<Instant>,
    published: u64,
    shown: u64,
    /// A shot (`shot <name>` while the pictures come): the next picture shown written there
    /// as PNG, what the window shows from then (headless runs show it on a hidden 64x64
    /// image, `wshot` needs a window). Shared pictures' shots the executor reads back itself
    /// (`take_shot`). And whether it is saved at half the size (a `burst ... half`).
    shot: Option<(std::path::PathBuf, bool)>,
}

static SLOT: Mutex<Slot> = Mutex::new(Slot { newest: None, queued: std::collections::VecDeque::new(), last: None, published: 0, shown: 0, shot: None });

/// The executor's device and timeline (`set_probe`): a shared picture is taken once its copy is
/// done there. (Its pictures were published at its next flip instead, when it polled them:
/// the window showed each 5 flips after main showed the same flip, NATIVE-FINDINGS 2026-11-28.)
struct Probe(ash::Device, vk::Semaphore);
unsafe impl Send for Probe {}
static PROBE: Mutex<Option<Probe>> = Mutex::new(None);

pub fn set_probe(device: ash::Device, timeline: vk::Semaphore) {
    *PROBE.lock() = Some(Probe(device, timeline));
}

/// The executor stops (its device goes with it): no shared picture is taken from then.
pub fn clear_probe() {
    *PROBE.lock() = None;
}

/// The newest shared picture the window dropped unshown after the executor's pictures stopped
/// coming for `FRESH` (none of them is being read then): its slot and older ones are free.
/// Without it the slots stayed taken by pictures queued and never shown, no newer one could be
/// copied, and the window showed the translated renderer's pictures for good (run -142930, after
/// the executor stalled ~16 s at waits' snapshots).
static STALE_UPTO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The executor's work done up to timeline value `v` (no wait).
fn done_by(v: u64) -> bool {
    PROBE.lock().as_ref().is_some_and(|p| unsafe { p.0.get_semaphore_counter_value(p.1) }.is_ok_and(|d| d >= v))
}

/// The slots imported into main's device and the semaphore its present signals.
struct Imported {
    images: Vec<vk::Image>,
    memories: Vec<vk::DeviceMemory>,
    width: u32,
    height: u32,
    format: vk::Format,
    /// A timeline semaphore of main's device: the newest shared picture whose reads are done.
    consumed: vk::Semaphore,
}

static IMPORTED: Mutex<Option<Imported>> = Mutex::new(None);

/// Imports the executor's exported slots (`handles`: NT handles and allocation sizes, closed
/// here) as images of main's device, once both are the same GPU (`uuid`: the exporter's).
pub fn import(uuid: [u8; 16], width: u32, height: u32, format: vk::Format, handles: &[(isize, u64)]) -> Result<(), String> {
    let close = || {
        for &(h, _) in handles {
            unsafe { windows_sys::Win32::Foundation::CloseHandle(h as _) };
        }
    };
    let Some(c) = crate::gpu::vk::try_ctx() else {
        close();
        return Err("no Vulkan context".into());
    };
    let ours = unsafe {
        let mut idp = vk::PhysicalDeviceIDProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut idp);
        c.instance.get_physical_device_properties2(c.pdev, &mut p2);
        idp.device_uuid
    };
    if ours != uuid {
        close();
        return Err("the executor's device is another GPU".into());
    }
    let mut imp = Imported { images: Vec::new(), memories: Vec::new(), width, height, format, consumed: vk::Semaphore::null() };
    let r = (|| -> Result<(), String> {
        for &(handle, size) in handles {
            let mut ext_ci = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width, height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(native::exec::share_usage())
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut ext_ci);
            let image = unsafe { c.device.create_image(&ci, None) }.map_err(|e| format!("an imported image: {e}"))?;
            imp.images.push(image);
            let req = unsafe { c.device.get_image_memory_requirements(image) };
            if req.size > size {
                return Err(format!("an imported image needs {} bytes, the exported memory has {size}", req.size));
            }
            let mt = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no memory type for an imported image")?;
            let mut import = vk::ImportMemoryWin32HandleInfoKHR::default().handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32).handle(handle as vk::HANDLE);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(mt).push_next(&mut import).push_next(&mut dedicated);
            let memory = unsafe { c.device.allocate_memory(&ai, None) }.map_err(|e| format!("importing an image's memory: {e}"))?;
            imp.memories.push(memory);
            unsafe { c.device.bind_image_memory(image, memory, 0) }.map_err(|e| format!("binding an imported image: {e}"))?;
        }
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        imp.consumed = unsafe { c.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) }.map_err(|e| format!("the shared pictures' semaphore: {e}"))?;
        Ok(())
    })();
    // (Importing a Windows handle does not take it: closed either way.)
    close();
    if let Err(e) = r {
        unsafe {
            for &i in &imp.images {
                c.device.destroy_image(i, None);
            }
            for &m in &imp.memories {
                c.device.free_memory(m, None);
            }
        }
        return Err(e);
    }
    crate::info!("native present: {} slots of {width}x{height} {format:?} shared with the executor's device (no copy through the host)", imp.images.len());
    *IMPORTED.lock() = Some(imp);
    Ok(())
}

/// The newest shared picture whose reads by the present are done (0: none), or that the window
/// dropped unshown (`STALE_UPTO`).
pub fn consumed() -> u64 {
    let stale = STALE_UPTO.load(std::sync::atomic::Ordering::Acquire);
    let g = IMPORTED.lock();
    let (Some(c), Some(imp)) = (crate::gpu::vk::try_ctx(), g.as_ref()) else { return stale };
    unsafe { c.device.get_semaphore_counter_value(imp.consumed) }.unwrap_or(0).max(stale)
}

/// A shot of the next native picture shown, to `path` (beside the translated renderer's of the
/// same flip, `videoout::maybe_screenshot`).
pub fn request_shot(path: std::path::PathBuf, half: bool) {
    SLOT.lock().shot = Some((path, half));
}

/// The shared form: a shot asked for, for the executor to read back and write itself.
pub fn take_shot() -> Option<(std::path::PathBuf, bool)> {
    SLOT.lock().shot.take()
}

/// Writes a picture read back as BGRA8 to `path` as PNG (on a thread of its own), at half the
/// size (each 2x2 block averaged) when `half`.
pub fn write_shot(path: std::path::PathBuf, width: u32, height: u32, bgra: &[u8], half: bool) {
    let mut rgba = bgra.to_vec();
    let _ = std::thread::Builder::new().name("native-shot".into()).spawn(move || {
        for c in rgba.chunks_exact_mut(4) {
            c.swap(0, 2);
        }
        let (mut width, mut height) = (width, height);
        if half {
            let (hw, hh) = (width / 2, height / 2);
            let mut out = Vec::with_capacity((hw * hh * 4) as usize);
            for y in 0..hh as usize {
                let (r0, r1) = (2 * y * width as usize * 4, (2 * y + 1) * width as usize * 4);
                for x in 0..hw as usize {
                    for c in 0..4 {
                        let s = rgba[r0 + 8 * x + c] as u32 + rgba[r0 + 8 * x + 4 + c] as u32 + rgba[r1 + 8 * x + c] as u32 + rgba[r1 + 8 * x + 4 + c] as u32;
                        out.push(((s + 2) / 4) as u8);
                    }
                }
            }
            rgba = out;
            width = hw;
            height = hh;
        }
        match std::fs::write(&path, crate::gpu::png::encode(width, height, &rgba)) {
            Ok(()) => crate::info!("native present: shot of the native picture: {}", path.display()),
            Err(e) => crate::warn!("native present: shot {} unavailable: {e}", path.display()),
        }
    });
}

/// A BGRA8 picture's mean and deviation (0-255) over every 1021st pixel: a flat one stands out.
pub fn stats(bgra: &[u8]) -> (f64, f64) {
    let px: Vec<f64> = bgra.chunks_exact(4).step_by(1021).map(|c| (c[0] as f64 + c[1] as f64 + c[2] as f64) / 3.0).collect();
    let mean = px.iter().sum::<f64>() / px.len().max(1) as f64;
    let var = px.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / px.len().max(1) as f64;
    (mean, var.sqrt())
}

/// The executor's picture of a flipped display buffer (replacing an older one not yet shown).
pub fn publish(p: Picture) {
    let mut s = SLOT.lock();
    s.published += 1;
    if s.published == 1 {
        crate::info!("native present: the executor's first picture ({}); from now the window shows its pictures", if matches!(p.px, Pixels::Slot { .. }) { "shared" } else { "through host memory" });
    }
    if let (true, Pixels::Host(b)) = (s.published % 120 == 1, &p.px) {
        let (mean, dev) = stats(b);
        crate::info!("native present: picture {} (buffer {:#x}): mean {mean:.1}/255, deviation {dev:.1}", s.published, p.addr);
    }
    if matches!(p.px, Pixels::Slot { .. }) {
        s.queued.push_back(p);
        // (Only the slots' worth can be in flight: the executor reuses a slot once the window
        // is done with a newer picture.)
        while s.queued.len() > 8 {
            s.queued.pop_front();
        }
    } else {
        s.newest = Some(p);
    }
    s.last = Some(Instant::now());
}

/// What the window shows at a flip of the display buffer at `addr`: `Some(Some(p))` the
/// executor's newest picture, `Some(None)` nothing newer (the window keeps the last), `None`
/// the translated renderer's.
pub fn take(_addr: u64) -> Option<Option<Picture>> {
    let mut s = SLOT.lock();
    let fresh = s.last.is_some_and(|t| t.elapsed() < FRESH);
    if !fresh {
        // (The shared pictures queued are dropped: their slots go back to the executor.)
        if !s.queued.is_empty() {
            static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                let ready: Vec<String> = s.queued.iter().map(|p| match p.px { Pixels::Slot { n, ready, .. } => format!("{n} (done at {ready}: {})", done_by(ready)), _ => String::new() }).collect();
                crate::info!("native present: no new picture for {:?}: the window shows the translated renderer's; dropped unshown: {}", s.last.map(|t| t.elapsed()), ready.join(", "));
            }
        }
        for p in s.queued.drain(..) {
            if let Pixels::Slot { n, .. } = p.px {
                STALE_UPTO.fetch_max(n, std::sync::atomic::Ordering::AcqRel);
            }
        }
        if s.shot.is_some() && s.published > 0 {
            let (path, _) = s.shot.take().unwrap();
            crate::info!("native present: no shot {}: the translated renderer's picture is shown (no native picture for {:?})", path.display(), s.last.map(|t| t.elapsed()));
        }
        return None;
    }
    // (Shared pictures in order, one a flip: the oldest whose copy is done; when more than
    // `BACKLOG` done ones wait, the older ones passed over to catch up. The newest done at each
    // flip left, with the executor's timing jitter, a flip with none new (the last one shown
    // again) and the next with two (one passed over): ~12% of flips at the title, the stutter
    // the user saw.)
    if !s.queued.is_empty() {
        let done = s.queued.iter().take_while(|p| matches!(p.px, Pixels::Slot { ready, .. } if done_by(ready))).count();
        if done > 0 {
            if done > BACKLOG {
                s.queued.drain(..done - BACKLOG);
            }
            s.newest = s.queued.pop_front();
        }
    }
    let p = s.newest.take();
    if let Some(p) = p.as_ref() {
        if let Pixels::Host(b) = &p.px {
            if let Some((path, half)) = s.shot.take() {
                write_shot(path, p.width, p.height, b, half);
            }
        }
        s.shown += 1;
        if s.shown % 600 == 1 {
            crate::info!("native present: {} pictures of the executor's shown, {} published", s.shown, s.published);
        }
    }
    Some(p)
}

/// A shared slot's image of main's device and its size (`compare` copies the pictures shown).
pub fn slot_image(slot: usize) -> Option<(vk::Image, u32, u32)> {
    IMPORTED.lock().as_ref().and_then(|imp| imp.images.get(slot).map(|&i| (i, imp.width, imp.height)))
}

/// Shows a picture `take` gave (`hdr`: the display buffer's values are HDR10); a shared one the
/// window's present did not submit (its swapchain being made again: windows moved, resized)
/// comes back, for `requeue`.
pub fn show(p: Picture, hdr: bool) -> Option<Picture> {
    use crate::gpu::vk::present::{present, Source};
    if let Pixels::Slot { slot, n, .. } = p.px {
        let src = IMPORTED.lock().as_ref().and_then(|imp| imp.images.get(slot).map(|&image| Source::Shared { image, format: imp.format, width: imp.width, height: imp.height, hdr, done: (imp.consumed, n) }));
        if let Some(src) = src {
            if !present(src) {
                return Some(p);
            }
        }
        return None;
    }
    if let Pixels::Host(data) = p.px {
        present(Source::Pixels { data, width: p.width, height: p.height });
    }
    None
}

/// A shared picture `show` could not present, first in the queue again: shown at the next flip
/// or passed over for a newer one, whose present frees its slot. (Dropped, its slot stayed taken:
/// after three such the executor had no free slot and the window kept the translated renderer's
/// pictures for good, runs -150614 and -151403.)
pub fn requeue(p: Picture) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        if let Pixels::Slot { n, .. } = p.px {
            crate::info!("native present: picture {n} not presented (the window's swapchain made again): shown at the next flip");
        }
    }
    SLOT.lock().queued.push_front(p);
}
