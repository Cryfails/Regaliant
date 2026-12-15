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
//!
//! Native running on its own (`super::own`, NATIVE-DESIGN.md 7o): main's device is not made, and
//! the executor's device presents its pictures itself (`Own`): its own swapchain on the window, a
//! second queue of its graphics family, the slots read where the executor copied them.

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
    *ON.get_or_init(|| super::own() || std::env::var("DS_NATIVE_PRESENT").ok().as_deref() == Some("1"))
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
    /// The walk's flip it is of (the executor's numbering: frame generation's and Reflex's
    /// frame number).
    pub flip: u64,
    pub width: u32,
    pub height: u32,
    pub px: Pixels,
    pub lease: Option<::native::exec::PictureLease>,
    /// Frame generation's inputs of this picture are in the slots beside its slot
    /// (`attach_fg`): its HUD-less picture and UI alpha.
    pub fg: bool,
    /// FSR frame generation's inputs of this picture are in the slots beside its slot
    /// (`attach_fgx`): its depth and motion vectors.
    pub fgx: bool,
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
    if super::own() {
        let g = OWN_CONSUMED.lock();
        let Some(c) = g.as_ref() else { return stale };
        return unsafe { c.0.get_semaphore_counter_value(c.1) }.unwrap_or(0).max(stale);
    }
    let g = IMPORTED.lock();
    let (Some(c), Some(imp)) = (crate::gpu::vk::try_ctx(), g.as_ref()) else { return stale };
    unsafe { c.device.get_semaphore_counter_value(imp.consumed) }.unwrap_or(0).max(stale)
}

/// Native shots asked for and not yet written (`request_shot` to `write_shot`'s file): the exit
/// waits for them (`wait_shots`). A short test's last shot came ~0.7 s after its readback, and a
/// process ending sooner lost it (2026-12-05: 4 of 12 boots without their second shot).
static SHOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A shot of the next native picture shown, to `path` (beside the translated renderer's of the
/// same flip, `videoout::maybe_screenshot`).
pub fn request_shot(path: std::path::PathBuf, half: bool) {
    if SLOT.lock().shot.replace((path, half)).is_none() {
        SHOTS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// The shared form: a shot asked for, for the executor to read back and write itself (then
/// `write_shot`, or `shot_dropped` where it has no picture).
pub fn take_shot() -> Option<(std::path::PathBuf, bool)> {
    SLOT.lock().shot.take()
}

/// A shot taken (`take_shot`) that will not be written.
pub fn shot_dropped() {
    SHOTS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
}

/// Waits (at most 10 s) for the native shots asked for and not yet written.
pub fn wait_shots() {
    let t = std::time::Instant::now();
    while (SHOTS.load(std::sync::atomic::Ordering::Acquire) > 0 || CAP_PENDING.load(std::sync::atomic::Ordering::Acquire) > 0) && t.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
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
        SHOTS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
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
                crate::info!("native present: no new picture for {:?}: the window {}; dropped unshown: {}", s.last.map(|t| t.elapsed()), if super::own() { "keeps its last picture" } else { "shows the translated renderer's" }, ready.join(", "));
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
    if super::own() {
        return own_show(p, hdr);
    }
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

// Native's own presenter (native running on its own, `super::own`, NATIVE-DESIGN.md 7o).

/// The own presenter's frames in flight.
const OWN_FRAMES: usize = 2;

/// An image of the own presenter's halving chain (`own_half`).
struct OwnHalf {
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    width: u32,
    height: u32,
}

/// The window's frames from the executor's device itself, when native runs on its own: its own
/// surface and swapchain on the window, its blits and presents on a second queue of the
/// executor's graphics family (`Gpu::pqueue`) or, where the family has one queue (AMD's and
/// Intel's drivers), on the executor's queue under its lock (`native::gpu::QUEUE_LOCK`), a
/// picture submitted there once its copy is done (a wait on a later submission of the same queue
/// would never end); the pictures' slots read where the executor copied
/// them (`Exec::share_open_local`). The frame keeps its aspect as main's presenter keeps it
/// (`gpu::vk::present::fit`, halvings while beyond 2:1). HDR10 output where the surface offers
/// it (`hdr10_offered`), the performance overlay and sharpening its own. Not yet: exclusive
/// fullscreen (borderless instead), the system text box, the frame watch, window shots and present
/// statistics.
struct Own {
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    surface_i: ash::khr::surface::Instance,
    swapchain_d: ash::khr::swapchain::Device,
    queue: vk::Queue,
    /// `queue` is the executor's (`QUEUE_LOCK` taken around each of this presenter's calls on
    /// it), and `acq_fence` the fence its images are taken with: the executor's queue never waits
    /// for the window system (main's presents hung on 2026-11-20 when its queue waited for an image
    /// the window system had not given back, main's FINDINGS.md 2026-11-20).
    shared: bool,
    acq_fence: vk::Fence,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    pool: vk::CommandPool,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    acquire: Vec<vk::Semaphore>,
    done: Vec<vk::Semaphore>,
    frame: usize,
    /// The pictures' slots (the executor's images), their size and format, and the first picture
    /// number they hold (older pictures were of slots since closed: dropped; `u64::MAX` while
    /// they are made again, `own_retire`).
    slots: Vec<vk::Image>,
    slot: (u32, u32, vk::Format),
    from_n: u64,
    /// The executor's timeline: a picture's copy is done at its `ready` value.
    timeline: vk::Semaphore,
    /// This presenter's timeline: the newest picture whose reads are done (`consumed`), and the
    /// last value signalled (a timeline only moves forward).
    consumed: vk::Semaphore,
    signalled: u64,
    /// The halving chains' images (`own_half`): 0 the pictures' and the HUD-less pictures', 1
    /// the UI alpha's.
    halves: [Vec<OwnHalf>; 2],
    /// Frame generation's inputs beside the pictures' slots (`attach_fg`): the HUD-less
    /// pictures' slots, the UI alpha's, the UI's format.
    fg_slots: Option<(Vec<vk::Image>, Vec<vk::Image>, vk::Format)>,
    /// Frame generation's inputs at the window's size (`own_fg_inputs`).
    fg_back: Option<FgBack>,
    logged: (u32, u32, u32, u32),
    mem: vk::PhysicalDeviceMemoryProperties,
    /// The burst capture (`request_burst`), made at a burst's first frame; `readable` whether the
    /// swapchain's images can be read (blitted from).
    cap: Option<OwnCap>,
    readable: bool,
    /// The presenter's queue family (the executor's graphics family).
    family: u32,
    /// FSR frame generation (`fsrfg`): AMD's library once loaded, and while it is on its
    /// swapchain in place of this presenter's own (`swapchain` and `images` then its own
    /// replacements') with its frame generation context.
    ffx_lib: Option<::native::upscale::fsrfg::FsrFg>,
    ffx: Option<OwnFfx>,
    /// FSR frame generation's slots beside the pictures' slots (`attach_fgx`): each picture's
    /// depth and motion vectors, and the vectors' format.
    fgx_slots: Option<(Vec<vk::Image>, Vec<vk::Image>, vk::Format)>,
    /// The pictures put over the frame (`own_box_put`): the performance overlay's and the text
    /// box's (`BOX_PERF`, `BOX_TEXT`).
    boxes: [Option<OwnBox>; 2],
    /// The sharpening pass (`own_sharp`).
    sharp: Option<OwnSharp>,
    /// HDR10 output (the PC setting HDR): the swapchain made in HDR10's colour space (`hdr`)
    /// while the title's pictures are HDR10 (`want_hdr`), its mastering metadata through `hdr_md`
    /// where the device offers it.
    hdr: bool,
    want_hdr: bool,
    hdr_md: Option<ash::ext::hdr_metadata::Device>,
    /// Exclusive fullscreen (the PC setting Fullscreen, `own_exclusive_target`): its functions
    /// where the device offers them, the monitor the swapchain was made for (`asked`) and the
    /// one it holds.
    fse: Option<ash::ext::full_screen_exclusive::Device>,
    exclusive_asked: Option<isize>,
    exclusive: Option<isize>,
    /// Presents and acquires the driver refused in a row (`own_refused`), since when, the
    /// recoveries tried and when the next may be.
    failing: u32,
    fail_since: Option<Instant>,
    recoveries: u32,
    next_try: Option<Instant>,
}

/// Exclusive fullscreen given up for the session: its recoveries did not bring the frames back
/// (`own_refused`); the window shows them borderless.
static EXCLUSIVE_GIVEN_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The exclusive fullscreen the presenter's swapchain should hold: the window's wish (the PC
/// setting Fullscreen, not while the window is in the background), unless given up, the device
/// lacks it, or another's swapchain shows the frames: AMD's (made without it) or Streamline's for
/// DLSS-G (its handle Streamline's own). Those show the window borderless in the same mode.
fn own_exclusive_target(o: &Own) -> Option<isize> {
    if EXCLUSIVE_GIVEN_UP.load(std::sync::atomic::Ordering::Relaxed) || o.fse.is_none() || o.ffx.is_some() || super::framegen::loaded() {
        return None;
    }
    crate::gpu::vk::window::exclusive_wanted()
}

/// Refused presents and acquires in a row before a recovery, the longest wait between two, the
/// recoveries in exclusive fullscreen before it is given up, and how long the driver may refuse
/// every frame before the game ends with a message.
const REFUSED_FRAMES: u32 = 3;
const RECOVERY_MAX_GAP: Duration = Duration::from_secs(30);
const EXCLUSIVE_TRIES: u32 = 3;
const REFUSED_FOR_GOOD: Duration = Duration::from_secs(120);

/// A present or acquire refused with `e` (not the swapchain's own OUT_OF_DATE or exclusive
/// fullscreen's loss): players' issue #1 with main, an RTX 4090 whose presents in exclusive
/// fullscreen with HDR said the device was lost for 24 s while the GPU worked on, the frames back
/// only once the game left exclusive fullscreen and took it again. After `REFUSED_FRAMES` in a row
/// the swapchain is made again (exclusive fullscreen released first and taken anew where it held
/// it), then again at 2, 4, 8, 16 and 30 s while the refusals go on; after `EXCLUSIVE_TRIES` in
/// exclusive fullscreen the session goes on borderless. A device really lost ends the executor's
/// work, which says so and ends the game; refusals alone for `REFUSED_FOR_GOOD` end it too.
fn own_refused(o: &mut Own, what: &str, e: vk::Result) {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    o.failing += 1;
    let now = Instant::now();
    let since = *o.fail_since.get_or_insert(now);
    if o.failing <= 3 || o.failing % 300 == 0 {
        crate::error!("native present: {what}: {e} ({} in a row)", o.failing);
    }
    if now.duration_since(since) >= REFUSED_FOR_GOOD {
        crate::fatal_exit(crate::EXIT_DEVICE_LOST, &format!("the graphics driver has taken none of the game's frames for {} s ({e})", REFUSED_FOR_GOOD.as_secs()));
    }
    if o.failing < REFUSED_FRAMES || o.next_try.is_some_and(|t| now < t) {
        return;
    }
    if o.exclusive.is_some() && o.recoveries >= EXCLUSIVE_TRIES {
        EXCLUSIVE_GIVEN_UP.store(true, Relaxed);
        crate::warn!("native present: the driver still takes no frames after exclusive fullscreen was given up and taken again {} times: borderless for this session", o.recoveries);
    } else if let (Some(f), Some(_)) = (o.fse.as_ref(), o.exclusive) {
        // (Given up here so the new swapchain takes it anew.)
        // SAFETY: the presenter's own swapchain, which holds it.
        let r = unsafe { f.release_full_screen_exclusive_mode(o.swapchain) };
        crate::warn!("native present: the driver takes no frames ({e}, {} in a row): exclusive fullscreen given up and taken again with a new swapchain (try {}{})", o.failing, o.recoveries + 1, r.err().map(|e| format!("; its release: {e}")).unwrap_or_default());
    } else {
        crate::warn!("native present: the driver takes no frames ({e}, {} in a row): a new swapchain (try {})", o.failing, o.recoveries + 1);
    }
    o.recoveries += 1;
    o.next_try = Some(now + Duration::from_secs(1u64 << o.recoveries.min(5)).min(RECOVERY_MAX_GAP));
    SIM_CURED.store(true, Relaxed);
    crate::gpu::vk::window::RESIZED.store(true, SeqCst);
}

/// A frame shown: the refusals, if any, are over.
fn own_shown(o: &mut Own) {
    if o.failing > 0 {
        crate::info!("native present: frames shown again after {} refused ({} recoveries)", o.failing, o.recoveries);
        o.failing = 0;
        o.fail_since = None;
        o.next_try = None;
    }
}

/// `DS_SIM_PRESENT_LOST=<frame>[:<count>]` (a test of issue #1's frozen picture): from that
/// presenter frame the presents report the device lost (made all the same), until a recovery
/// (no count) or for `count` frames whatever is done.
fn own_sim_lost(frame: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static SIM: OnceLock<Option<(u64, u32)>> = OnceLock::new();
    let Some((from, count)) = *SIM.get_or_init(|| {
        let v = std::env::var("DS_SIM_PRESENT_LOST").ok()?;
        let (f, n) = v.trim().split_once(':').unwrap_or((v.trim(), "0"));
        Some((f.parse().ok()?, n.parse().ok()?))
    }) else {
        return false;
    };
    if frame < from {
        return false;
    }
    if count == 0 {
        return !SIM_CURED.load(Relaxed);
    }
    SIM_COUNT.fetch_add(1, Relaxed) < count
}
static SIM_CURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SIM_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The window's surface offers an HDR10 format (ST 2084, 10 bits a channel): set at each
/// swapchain's making. The title is told the output is HDR only then (`hdr10_offered`,
/// `hle::libs::videoout::dynamic_range`).
static HDR10_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether native's presenter can show the title's HDR10 pictures as HDR10 (its surface offers
/// the format; false before its first swapchain).
pub fn hdr10_offered() -> bool {
    HDR10_OK.load(std::sync::atomic::Ordering::Relaxed)
}

/// HDR10's mastering metadata for the swapchain: BT.2020's primaries and D65's white, a 1,000-nit
/// display (the title's own peak is the player's, set in its Display Adjustment).
fn hdr10_metadata() -> vk::HdrMetadataEXT<'static> {
    let xy = |x: f32, y: f32| vk::XYColorEXT { x, y };
    vk::HdrMetadataEXT::default()
        .display_primary_red(xy(0.708, 0.292))
        .display_primary_green(xy(0.170, 0.797))
        .display_primary_blue(xy(0.131, 0.046))
        .white_point(xy(0.3127, 0.3290))
        .max_luminance(1000.0)
        .min_luminance(0.001)
        .max_content_light_level(1000.0)
        .max_frame_average_light_level(400.0)
}

unsafe impl Send for Own {}

/// A picture put over the frame from host memory (`own_box_put`): for each frame in flight a
/// host buffer of `w` x `h` texels and the key of the picture it holds (u64::MAX none).
struct OwnBox {
    w: u32,
    h: u32,
    /// How its pixels are written for the swapchain's format (`own_box_put`).
    pack: u8,
    bufs: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
}

fn own_box_free(d: &ash::Device, p: OwnBox) {
    for (b, m, _, _) in p.bufs {
        unsafe {
            d.destroy_buffer(b, None);
            d.free_memory(m, None);
        }
    }
}

/// The sharpening pass (the PC setting Sharpening): native's kernel (`kernels::sharpen_spirv`), and
/// at the window picture's size the image the picture is blitted into and the one the kernel
/// writes, in `format` (8 bits a channel for an 8-bit swapchain, else half floats), with their
/// descriptor set.
struct OwnSharp {
    k: ::native::upscale::kernels::Merge,
    size: (u32, u32),
    format: vk::Format,
    images: Option<[(vk::Image, vk::DeviceMemory, vk::ImageView); 2]>,
    set: vk::DescriptorSet,
}

fn own_sharp_free(d: &ash::Device, sh: OwnSharp) {
    if let Some(imgs) = sh.images {
        for (i, m, v) in imgs {
            unsafe {
                d.destroy_image_view(v, None);
                d.destroy_image(i, None);
                d.free_memory(m, None);
            }
        }
    }
    drop(sh.k);
}

/// The sharpening pass's kernel and images for a window picture of `size`, made or made again
/// (after the presenter's other frames in flight; `current` is being recorded).
unsafe fn own_sharp_ready(o: &mut Own, current: usize, size: (u32, u32)) -> Result<(), String> {
    let format = match o.format {
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        _ => vk::Format::R16G16B16A16_SFLOAT,
    };
    if o.sharp.as_ref().is_some_and(|sh| sh.size == size && sh.format == format && sh.images.is_some()) {
        return Ok(());
    }
    unsafe {
        if o.sharp.is_none() {
            let d = o.device.clone();
            let make = |spirv: &[u32], layout: vk::PipelineLayout| -> Result<vk::Pipeline, String> {
                let m = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None).map_err(|e| e.to_string())?;
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main");
                let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
                let r = d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
                d.destroy_shader_module(m, None);
                r.map(|v| v[0]).map_err(|(_, e)| e.to_string())
            };
            let k = ::native::upscale::kernels::Merge::sharpen(&o.device, make)?;
            o.sharp = Some(OwnSharp { k, size: (0, 0), format, images: None, set: vk::DescriptorSet::null() });
        }
        // (The images the other frames may still use: their fences waited before they go.)
        if o.sharp.as_ref().is_some_and(|sh| sh.images.is_some()) {
            let others: Vec<vk::Fence> = o.fences.iter().enumerate().filter(|&(i, _)| i != current).map(|(_, &x)| x).collect();
            if !others.is_empty() {
                o.device.wait_for_fences(&others, true, u64::MAX).ok();
            }
        }
        let sh = o.sharp.as_mut().expect("made above");
        if let Some(imgs) = sh.images.take() {
            let sets = sh.k.forget(imgs[0].2);
            ::native::upscale::kernels::Merge::free_sets(&o.device, sh.k.pool(), &sets);
            for (i, m, v) in imgs {
                o.device.destroy_image_view(v, None);
                o.device.destroy_image(i, None);
                o.device.free_memory(m, None);
            }
        }
        let storage = vk::ImageUsageFlags::STORAGE;
        let a = own_image_for(o, format, size, storage | vk::ImageUsageFlags::TRANSFER_DST)?;
        let b = match own_image_for(o, format, size, storage | vk::ImageUsageFlags::TRANSFER_SRC) {
            Ok(b) => b,
            Err(e) => {
                o.device.destroy_image_view(a.2, None);
                o.device.destroy_image(a.0, None);
                o.device.free_memory(a.1, None);
                return Err(e);
            }
        };
        let sh = o.sharp.as_mut().expect("made above");
        sh.images = Some([a, b]);
        sh.size = size;
        sh.format = format;
        sh.set = sh.k.set_for([a.2, b.2, b.2])?;
        crate::info!("native present: sharpening at {}x{} in {format:?}", size.0, size.1);
    }
    Ok(())
}

/// The sharpening pass's image the picture is blitted into (`own_sharp_ready` made it).
fn own_sharp_target(o: &Own) -> Option<vk::Image> {
    o.sharp.as_ref().and_then(|sh| sh.images.map(|i| i[0].0))
}

/// The sharpening pass recorded: its target (the picture blitted into it, in
/// TRANSFER_DST_OPTIMAL) sharpened by `amount` into its second image, which is blitted into the
/// window's picture `dst` (in TRANSFER_DST_OPTIMAL) at `rect`.
unsafe fn own_sharp_run(o: &Own, cmd: vk::CommandBuffer, amount: f32, dst: vk::Image, (rx, ry, rw, rh): (u32, u32, u32, u32)) {
    let Some(sh) = o.sharp.as_ref() else { return };
    let Some([a, b]) = sh.images else { return };
    let d = &o.device;
    own_barrier(d, cmd, a.0, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
    own_barrier(d, cmd, b.0, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
    let pc = [rw, rh, amount.to_bits(), 0, 0, 0, 0];
    unsafe { ::native::upscale::kernels::Merge::record_mask(d, cmd, sh.k.pipeline, sh.k.layout, sh.set, pc) };
    own_barrier(d, cmd, b.0, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
    own_barrier(d, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
    own_blit(d, cmd, b.0, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (0, 0, rw, rh), dst, (rx, ry, rw, rh));
}

/// A picture over the frame (`Own::boxes`): the performance overlay's and the system text box's.
const BOX_PERF: usize = 0;
const BOX_TEXT: usize = 1;

/// Picture `px` (top-down BGRA, `w` x `h`, keyed `key`) copied into the window's picture `dst`
/// (in TRANSFER_DST_OPTIMAL) at `(x, y)` from frame `f`'s host buffer of box `i` (its fence
/// waited): its bytes as they are into a BGRA swapchain, red and blue swapped into an RGBA one,
/// packed into 10 bits a channel into a 10-bit one. False where it could not be (said once).
unsafe fn own_box_put(o: &mut Own, i: usize, cmd: vk::CommandBuffer, f: usize, dst: vk::Image, key: u64, px: &[u8], (w, h): (u32, u32), (x, y): (u32, u32), what: &str) -> bool {
    if w == 0 || h == 0 || px.len() < w as usize * h as usize * 4 {
        return false;
    }
    let pack = match o.format {
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => 0u8,
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => 1,
        vk::Format::A2B10G10R10_UNORM_PACK32 => 2,
        vk::Format::A2R10G10B10_UNORM_PACK32 => 3,
        other => {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_or(1 << i, std::sync::atomic::Ordering::Relaxed) & (1 << i) == 0 {
                crate::warn!("native present: {what} is not drawn into a {other:?} swapchain");
            }
            return false;
        }
    };
    unsafe {
        if o.boxes[i].as_ref().is_none_or(|p| (p.w, p.h) != (w, h)) {
            // (The other frames' buffers may still be read: their fences waited first.)
            if let Some(old) = o.boxes[i].take() {
                let others: Vec<vk::Fence> = o.fences.iter().enumerate().filter(|&(k, _)| k != f).map(|(_, &x)| x).collect();
                if !others.is_empty() {
                    o.device.wait_for_fences(&others, true, u64::MAX).ok();
                }
                own_box_free(&o.device, old);
            }
            let mut p = OwnBox { w, h, pack, bufs: Vec::new() };
            let bytes = w as u64 * h as u64 * 4;
            for _ in 0..OWN_FRAMES {
                let d = &o.device;
                let Ok(b) = d.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::TRANSFER_SRC), None) else { break };
                let req = d.get_buffer_memory_requirements(b);
                let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                let mt = (0..o.mem.memory_type_count).find(|&k| req.memory_type_bits & (1 << k) != 0 && o.mem.memory_types[k as usize].property_flags.contains(host));
                let mem = mt.and_then(|mt| d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None).ok());
                let Some(mem) = mem else {
                    d.destroy_buffer(b, None);
                    break;
                };
                match d.bind_buffer_memory(b, mem, 0).and_then(|_| d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())) {
                    Ok(ptr) => p.bufs.push((b, mem, ptr as *mut u8, u64::MAX)),
                    Err(_) => {
                        d.destroy_buffer(b, None);
                        d.free_memory(mem, None);
                        break;
                    }
                }
            }
            if p.bufs.len() < OWN_FRAMES {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    crate::warn!("native present: no host buffers for {what} at {w}x{h}");
                }
                own_box_free(&o.device, p);
                return false;
            }
            o.boxes[i] = Some(p);
        }
        let Some(p) = o.boxes[i].as_mut() else { return false };
        if p.pack != pack {
            // (The swapchain's format changed: every buffer written again.)
            p.pack = pack;
            for b in &mut p.bufs {
                b.3 = u64::MAX;
            }
        }
        let b = &mut p.bufs[f];
        if b.3 != key {
            let out = std::slice::from_raw_parts_mut(b.2, w as usize * h as usize * 4);
            let src = &px[..out.len()];
            match pack {
                0 => out.copy_from_slice(src),
                1 => {
                    out.copy_from_slice(src);
                    for q in out.chunks_exact_mut(4) {
                        q.swap(0, 2);
                    }
                }
                _ => {
                    let ten = |v: u8| (v as u32 * 1023 + 127) / 255;
                    for (d, s) in out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                        let (b, g, r) = (ten(s[0]), ten(s[1]), ten(s[2]));
                        let v = if pack == 2 { r | g << 10 | b << 20 } else { b | g << 10 | r << 20 } | 3 << 30;
                        d.copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            b.3 = key;
        }
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let region = vk::BufferImageCopy::default().image_subresource(layers).image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 }).image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        // (After the picture's blit into `dst` and what was put over it: the writes in order.)
        own_barrier(&o.device, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        o.device.cmd_copy_buffer_to_image(cmd, b.0, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        true
    }
}

/// The performance overlay (`crate::perfhud`, the PC setting Performance Overlay) over the
/// window's picture `dst` (at `rect` in it) at the picture's bottom-right corner, clear of the
/// HUD's health bar, souls and items (`own_box_put`). None while the overlay is off or not drawn
/// yet for this picture's height, or where it does not fit.
unsafe fn own_perf(o: &mut Own, cmd: vk::CommandBuffer, f: usize, dst: vk::Image, (rx, ry, rw, rh): (u32, u32, u32, u32)) -> Option<(u32, u32, u32, u32)> {
    let pic = crate::perfhud::picture(rh, o.hdr)?;
    let (w, h) = (pic.w, pic.h);
    let margin = (rh / 90).max(6);
    if w == 0 || h == 0 || w + 2 * margin > rw || h + 2 * margin > rh {
        return None;
    }
    let (x, y) = (rx + rw - margin - w, ry + rh - margin - h);
    // SAFETY: as `own_box_put`'s.
    unsafe { own_box_put(o, BOX_PERF, cmd, f, dst, pic.generation, &pic.px, (w, h), (x, y), "the performance overlay") }.then_some((x, y, w, h))
}

/// The system text box (`crate::textbox`: the character's name, `hle::libs::ime_dialog`, or the
/// save list, `hle::libs::savedata`) over the window's picture `dst` (at `rect` in it), centred
/// across it at 38% of its height as the console's keyboard sits (`own_box_put`); drawn again
/// with GDI only when its content, the picture's height or HDR changes. None while no dialog is
/// open or where it does not fit.
unsafe fn own_text(o: &mut Own, cmd: vk::CommandBuffer, f: usize, dst: vk::Image, (rx, ry, rw, rh): (u32, u32, u32, u32)) -> Option<(u32, u32, u32, u32)> {
    use std::hash::{Hash, Hasher};
    static DRAWN: Mutex<Option<(u64, std::sync::Arc<Vec<u8>>)>> = Mutex::new(None);
    let (generation, content) = crate::hle::libs::ime_dialog::overlay().or_else(crate::hle::libs::savedata::overlay)?;
    let (w, h) = crate::textbox::size_for(rh, &content);
    if w == 0 || h == 0 || w > rw || h > rh {
        return None;
    }
    let mut hs = std::collections::hash_map::DefaultHasher::new();
    (generation, rh, o.hdr, w, h).hash(&mut hs);
    let key = hs.finish() & !(1 << 63);
    let px = {
        let mut g = DRAWN.lock();
        match g.as_ref() {
            Some((k, px)) if *k == key => px.clone(),
            _ => {
                let (mut px, pw, ph) = crate::textbox::render(&content, rh);
                if (pw, ph) != (w, h) {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| crate::warn!("native present: the text box drawn at {pw}x{ph} for {w}x{h}: not shown"));
                    return None;
                }
                if o.hdr {
                    crate::textbox::to_pq(&mut px, 203.0);
                }
                let px = std::sync::Arc::new(px);
                *g = Some((key, px.clone()));
                px
            }
        }
    };
    let (x, y) = (rx + (rw - w) / 2, (ry + rh * 38 / 100).saturating_sub(h / 2).max(ry));
    // SAFETY: as `own_box_put`'s.
    unsafe { own_box_put(o, BOX_TEXT, cmd, f, dst, key, &px, (w, h), (x, y), "the text box") }.then_some((x, y, w, h))
}

/// FSR frame generation while it is on (`own_ffx_switch`): AMD's swapchain and the frame
/// generation context, whether generation is on as configured (a change waits for AMD's
/// presents: turned on after 3 pictures in a row with inputs, off after 30 without), the newest
/// view with inputs (a picture without in a short gap is prepared with it, as a reset), counts.
struct OwnFfx {
    sc: ::native::upscale::fsrfg::Swapchain,
    generation: Option<::native::upscale::fsrfg::Generation>,
    enabled: bool,
    run_with: u32,
    run_without: u32,
    last: Option<super::fsrfg::View>,
    with: u64,
    resets: u64,
    without: u64,
    why_not: &'static str,
}

/// A burst asked for (`request_burst`): `left` more frames shown, numbered from `index`, at
/// `width` pixels wide.
struct OwnBurst {
    name: String,
    left: u32,
    index: u32,
    width: u32,
}

static OWN_BURST: Mutex<Option<OwnBurst>> = Mutex::new(None);

/// The burst capture: each frame shown blitted from the swapchain's image (what reaches the
/// window) into `image`, `width`x`height` in the swapchain's format, and copied to the host
/// buffer of its frame in flight, read once that frame's fence is waited (`pending`).
struct OwnCap {
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    width: u32,
    height: u32,
    bufs: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
    pending: Vec<Option<CapShot>>,
}

/// A frame captured: where its picture goes and what it was.
struct CapShot {
    path: std::path::PathBuf,
    csv: std::path::PathBuf,
    index: u32,
    frame: usize,
    picture: u64,
    ms: u64,
    width: u32,
    height: u32,
    format: vk::Format,
    /// Below Streamline's present: its place in the presenter's present (0 first) and its time
    /// in microseconds from the run's start (the csv's `sub` and `us`).
    below: Option<(u32, u64)>,
    /// The executor's flip of the picture (the csv's `draws` and `dispatches`:
    /// `exec::flip_counts`; `frame` is the presenter's own count outside frame generation).
    flip: u64,
}

/// Captured frames read and not yet written (`wait_shots` waits for them too).
static CAP_PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Asks for a burst (the burst control command, native running on its own): the next `count`
/// frames this presenter shows, each as it reaches the window, `width` pixels wide (the height by
/// the picture's shape), written as `<name>_<index>.png` in the run's folder with a line each in
/// `<name>.csv` (its index, the presenter's frame, the picture's number, the time in ms). The
/// method of the user's other port: walk, sprint and turn, every frame kept and checked
/// (NATIVE-DESIGN.md; small pictures, so the reads do not slow the game).
pub fn request_burst(name: String, count: u32, width: u32) {
    let wide = if width == 0 { "at the window's size".to_string() } else { format!("{width} pixels wide") };
    crate::info!("native present: a burst of {count} frames shown, {wide}: {name}_*.png");
    // (0: the window's picture's size, `own_burst_frame`.)
    *OWN_BURST.lock() = Some(OwnBurst { name, left: count, index: 0, width: if width == 0 { 0 } else { width.clamp(64, 3840) } });
}

/// The next burst frame's name and capture, `rw`x`rh` the picture's size in the window and
/// `sw`x`sh` the picture's own (a burst wider than the window's picture is taken from the
/// picture itself, up to its full size: the upscalers' pixels): None while no burst is asked for.
unsafe fn own_burst_frame(o: &mut Own, f: usize, rw: u32, rh: u32, sw: u32, sh: u32, picture: u64, flip: u64) -> Option<()> {
    // (With frame generation the burst is taken below Streamline's present, every frame that
    // reaches the screen: `below_capture`.)
    if below_takes_burst() {
        return None;
    }
    let (name, index, width) = {
        let mut g = OWN_BURST.lock();
        let b = g.as_mut()?;
        let r = (b.name.clone(), b.index, b.width);
        b.index += 1;
        b.left = b.left.saturating_sub(1);
        if b.left == 0 {
            crate::info!("native present: burst {} done ({} frames asked for)", b.name, b.index);
            *g = None;
        }
        r
    };
    let dir = crate::run_dir()?;
    let width = if width == 0 { rw } else { width };
    let (bw, bh) = if width > rw { (sw, sh) } else { (rw, rh) };
    let w = width.min(bw.max(1));
    let h = ((bh as u64 * w as u64 + bw as u64 / 2) / bw.max(1) as u64).max(1) as u32;
    if let Err(e) = unsafe { own_cap(o, w, h, f) } {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::warn!("native present: no burst capture ({e})");
        }
        return None;
    }
    let cap = o.cap.as_mut()?;
    cap.pending[f] = Some(CapShot {
        path: dir.join(format!("{name}_{index:04}.png")),
        csv: dir.join(format!("{name}.csv")),
        index,
        frame: o.frame,
        picture,
        ms: crate::log::elapsed_ms() as u64,
        width: cap.width,
        height: cap.height,
        format: cap.format,
        below: None,
        flip,
    });
    Some(())
}

/// The capture made (or made again) at `w`x`h` in the swapchain's format, while frame in flight
/// `current` records: the old one's frames in flight before are waited for and their pictures
/// handed to the writer first. (Until 2026-12-11 every frame's fence was waited for, this
/// frame's too, reset for its recording: a burst of another size than the one before hung the
/// presenter for good, run -225116.)
unsafe fn own_cap(o: &mut Own, w: u32, h: u32, current: usize) -> Result<(), String> {
    if o.cap.as_ref().is_some_and(|c| (c.width, c.height, c.format) == (w, h, o.format)) {
        return Ok(());
    }
    unsafe {
        if o.cap.is_some() {
            let others: Vec<vk::Fence> = o.fences.iter().enumerate().filter(|&(i, _)| i != current).map(|(_, &f)| f).collect();
            if !others.is_empty() {
                o.device.wait_for_fences(&others, true, u64::MAX).ok();
            }
            for i in (0..o.fences.len()).filter(|&i| i != current) {
                own_cap_read(o, i);
            }
        }
        if let Some(old) = o.cap.take() {
            own_cap_free(&o.device, old);
        }
        let d = &o.device;
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(o.format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let image = d.create_image(&ici, None).map_err(|e| e.to_string())?;
        let req = d.get_image_memory_requirements(image);
        let Some(mt) = (0..o.mem.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && o.mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)) else {
            d.destroy_image(image, None);
            return Err("no device-local memory type".into());
        };
        let memory = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_image(image, None);
                return Err(e.to_string());
            }
        };
        if let Err(e) = d.bind_image_memory(image, memory, 0) {
            d.destroy_image(image, None);
            d.free_memory(memory, None);
            return Err(e.to_string());
        }
        let mut cap = OwnCap { image, memory, format: o.format, width: w, height: h, bufs: Vec::new(), pending: (0..OWN_FRAMES).map(|_| None).collect() };
        let bytes = w as u64 * h as u64 * 4;
        for _ in 0..OWN_FRAMES {
            let b = match d.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::TRANSFER_DST), None) {
                Ok(b) => b,
                Err(e) => {
                    own_cap_free(d, cap);
                    return Err(e.to_string());
                }
            };
            let req = d.get_buffer_memory_requirements(b);
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let fits = |i: u32, f: vk::MemoryPropertyFlags| req.memory_type_bits & (1 << i) != 0 && o.mem.memory_types[i as usize].property_flags.contains(f);
            let mt = (0..o.mem.memory_type_count).find(|&i| fits(i, host | vk::MemoryPropertyFlags::HOST_CACHED)).or_else(|| (0..o.mem.memory_type_count).find(|&i| fits(i, host)));
            let mem = mt.ok_or_else(|| "no host memory type".to_string()).and_then(|mt| d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None).map_err(|e| e.to_string()));
            let mem = match mem {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(b, None);
                    own_cap_free(d, cap);
                    return Err(e);
                }
            };
            let ptr = d.bind_buffer_memory(b, mem, 0).map_err(|e| e.to_string()).and_then(|_| d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| e.to_string()));
            match ptr {
                Ok(p) => cap.bufs.push((b, mem, p as *mut u8)),
                Err(e) => {
                    d.destroy_buffer(b, None);
                    d.free_memory(mem, None);
                    own_cap_free(d, cap);
                    return Err(e);
                }
            }
        }
        crate::info!("native present: the burst capture made at {w}x{h} {:?}", o.format);
        o.cap = Some(cap);
    }
    Ok(())
}

unsafe fn own_cap_free(d: &ash::Device, c: OwnCap) {
    unsafe {
        for (b, m, _) in c.bufs {
            d.destroy_buffer(b, None);
            d.free_memory(m, None);
        }
        d.destroy_image(c.image, None);
        d.free_memory(c.memory, None);
    }
}

/// The frame in flight `f`'s capture, its fence waited: read and handed to the writer.
fn own_cap_read(o: &mut Own, f: usize) {
    let Some(cap) = o.cap.as_mut() else { return };
    let Some(shot) = cap.pending.get_mut(f).and_then(|p| p.take()) else { return };
    let n = shot.width as usize * shot.height as usize * 4;
    // SAFETY: the buffer is mapped whole (`own_cap`, `n` bytes) and its frame's fence waited.
    let px = unsafe { std::slice::from_raw_parts(cap.bufs[f].2 as *const u8, n) }.to_vec();
    cap_send(shot, px);
}

/// The burst's writers: the pictures converted and encoded on `CAP_ENCODERS` threads below normal
/// priority, then written with their csv lines in the order shown by one thread. (One thread
/// converted, encoded and wrote them until 2026-12-13: at the screen's size, ~10 a second, so a
/// burst of 60 a second piled up gigabytes of pictures in memory.)
const CAP_ENCODERS: usize = 8;

/// Pictures waiting to be written at most, in bytes (`cap_send`).
const CAP_BYTES: u64 = 1536 << 20;

type CapJob = (u64, CapShot, Vec<u8>);

fn cap_writer() -> &'static Mutex<(u64, std::sync::mpsc::Sender<CapJob>)> {
    static TX: OnceLock<Mutex<(u64, std::sync::mpsc::Sender<CapJob>)>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<CapJob>();
        let rx = std::sync::Arc::new(Mutex::new(rx));
        let (wtx, wrx) = std::sync::mpsc::channel::<CapJob>();
        for i in 0..CAP_ENCODERS {
            let (rx, wtx) = (rx.clone(), wtx.clone());
            let _ = std::thread::Builder::new().name(format!("native-burst-enc{i}")).spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                loop {
                    let job = rx.lock().recv();
                    let Ok((seq, s, mut px)) = job else { break };
                    if matches!(s.format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB) {
                        for c in px.chunks_exact_mut(4) {
                            c.swap(0, 2);
                        }
                    } else if matches!(s.format, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32) {
                        let red_low = s.format == vk::Format::A2B10G10R10_UNORM_PACK32;
                        for c in px.chunks_exact_mut(4) {
                            let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            let (lo, mid, hi) = (((v & 0x3ff) >> 2) as u8, (((v >> 10) & 0x3ff) >> 2) as u8, (((v >> 20) & 0x3ff) >> 2) as u8);
                            (c[0], c[1], c[2]) = if red_low { (lo, mid, hi) } else { (hi, mid, lo) };
                            c[3] = 255;
                        }
                    }
                    for c in px.chunks_exact_mut(4) {
                        c[3] = 255;
                    }
                    let png = crate::gpu::png::encode_level(s.width, s.height, &px, 1);
                    if wtx.send((seq, s, png)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(wtx);
        let _ = std::thread::Builder::new().name("native-burst".into()).spawn(move || {
            let (mut next, mut held) = (0u64, std::collections::BTreeMap::<u64, (CapShot, Vec<u8>)>::new());
            for (seq, s, png) in wrx {
                held.insert(seq, (s, png));
                while let Some((s, png)) = held.remove(&next) {
                    next += 1;
                    let r = std::fs::write(&s.path, &png);
                    if let Err(e) = r {
                        crate::warn!("native present: burst picture {} unavailable: {e}", s.path.display());
                    } else {
                        use std::io::Write;
                        let new = !s.csv.exists();
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&s.csv) {
                            let file = s.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                            match s.below {
                                // (The executor's draws and dispatches of the picture's flip, if kept:
                                // `exec::flip_counts`; the lister's totals at the executor's flip, so a
                                // frame's count can hold a few of the next frame's draws.)
                                None => {
                                    if new {
                                        let _ = writeln!(f, "index,frame,picture,ms,file,draws,dispatches");
                                    }
                                    let (d, x) = super::exec::flip_counts(s.flip).map_or((String::new(), String::new()), |(d, x)| (d.to_string(), x.to_string()));
                                    let _ = writeln!(f, "{},{},{},{},{file},{d},{x}", s.index, s.frame, s.picture, s.ms);
                                }
                                Some((sub, us)) => {
                                    if new {
                                        let _ = writeln!(f, "index,frame,picture,ms,file,sub,us,draws,dispatches");
                                    }
                                    let (d, x) = super::exec::flip_counts(s.flip).map_or((String::new(), String::new()), |(d, x)| (d.to_string(), x.to_string()));
                                    let _ = writeln!(f, "{},{},{},{},{file},{sub},{us},{d},{x}", s.index, s.frame, s.picture, s.ms);
                                }
                            }
                        }
                    }
                    CAP_PENDING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                }
            }
        });
        Mutex::new((0, tx))
    })
}

/// A captured picture handed to the burst's writers, in the order shown: none while `CAP_BYTES`
/// of pictures wait (skipped and counted: the writers behind).
fn cap_send(shot: CapShot, px: Vec<u8>) {
    let limit = (CAP_BYTES / px.len().max(1) as u64).max(8);
    let waiting = CAP_PENDING.load(std::sync::atomic::Ordering::Acquire);
    if waiting >= limit {
        static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let k = SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if k.is_power_of_two() {
            crate::warn!("native present: burst picture {} skipped: {waiting} wait to be written ({k} skipped so far)", shot.path.display());
        }
        return;
    }
    CAP_PENDING.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let mut g = cap_writer().lock();
    let seq = g.0;
    g.0 += 1;
    g.1.send((seq, shot, px)).ok();
}

// ---- Below Streamline's present: what reaches the screen with frame generation ----
//
// Each present below Streamline's (`::native::upscale::dlss::below`: the driver's present, DLSS-G's
// frame and the game's own) passes through `below_present`: its time kept (the presents' pacing,
// `below_summary`) and, while a burst is asked for with DLSS-G loaded, the frame it presents
// blitted small into a capture of its own (the presenter's queue: a command buffer that waits for
// the present's semaphores, copies, and signals the semaphore the present then waits for), read
// once its fence is signalled and handed to the burst's writer like the presenter's own captures.

/// The presenter's present under way: its frame's number and the presents made below it so far.
static BELOW_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BELOW_SUB: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The presents below Streamline's: each one's time (us from the run's start), its place in
/// the presenter's present and that present's frame (the newest 4096).
static BELOW_TIMES: Mutex<std::collections::VecDeque<(u64, u32, u64)>> = Mutex::new(std::collections::VecDeque::new());
static BELOW_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The capture below: the presenter's device, queue and memory types, the driver's swapchain
/// functions (the loader's, not Streamline's), the captures' slots once a burst asks for one.
struct Below {
    device: ash::Device,
    sc: ash::khr::swapchain::Device,
    queue: vk::Queue,
    /// Streamline's graphics queue where it is of the presenter's family (DLSS-G presents on it).
    sl_queue: vk::Queue,
    /// AMD's swapchain's present queue where it is of the presenter's family (its threads present
    /// on it), while FSR frame generation is on.
    ffx_queue: vk::Queue,
    mem: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
    slots: Vec<BelowSlot>,
    size: (u32, u32, vk::Format),
    /// The swapchain whose images were taken, its serial (`below::Made::serial`: a handle can
    /// come again for a new swapchain), its images.
    images: (vk::SwapchainKHR, u64, Vec<vk::Image>),
    /// The semaphore each present of an image of `images` waits for when captured, one an image:
    /// a present's wait is done only once its image is acquired again, so a semaphore is signalled
    /// again only for its own image's next present.
    sems: Vec<vk::Semaphore>,
    /// The semaphores of earlier swapchains', kept until two swapchains later (their presents'
    /// waits long done by then).
    retired: Vec<Vec<vk::Semaphore>>,
    said: u32,
}

unsafe impl Send for Below {}

/// One capture: its command buffer and fence, its small image and host buffer, the frame it holds
/// until read.
struct BelowSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    image: vk::Image,
    image_mem: vk::DeviceMemory,
    buf: vk::Buffer,
    buf_mem: vk::DeviceMemory,
    ptr: *mut u8,
    shot: Option<CapShot>,
}

/// The captures below at most in flight.
const BELOW_SLOTS: usize = 8;

static BELOW: Mutex<Option<Below>> = Mutex::new(None);

/// The capture below made ready on the presenter's device and queue (`family` its family), the
/// hook set: at the presenter's making.
fn below_base(o: &Own, family: u32) {
    let mut g = BELOW.lock();
    if g.is_some() {
        return;
    }
    // SAFETY: a pool on the presenter's device for its queue's family.
    let pool = match unsafe { o.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) } {
        Ok(p) => p,
        Err(e) => {
            crate::warn!("native present: no capture below frame generation's present (a command pool: {e})");
            return;
        }
    };
    let sc = ash::khr::swapchain::Device::new(&o.instance, &o.device);
    // SAFETY: a queue the device was made with (Streamline's, `upscale::make_device_dlss`).
    let sl_queue = super::upscale::SL_GRAPHICS_QUEUE.get().filter(|q| q.0 == family).map_or(vk::Queue::null(), |q| unsafe { o.device.get_device_queue(q.0, q.1) });
    *g = Some(Below { device: o.device.clone(), sc, queue: o.queue, sl_queue, ffx_queue: vk::Queue::null(), mem: o.mem, pool, slots: Vec::new(), size: (0, 0, vk::Format::UNDEFINED), images: (vk::SwapchainKHR::null(), 0, Vec::new()), sems: Vec::new(), retired: Vec::new(), said: 0 });
    ::native::upscale::dlss::below::set_hook(below_present);
}

/// Whether a burst is taken below frame generation's present now (DLSS-G loaded and the driver's
/// present wrapped below Streamline, or FSR frame generation on: its library's present routed),
/// the capture made ready.
fn below_takes_burst() -> bool {
    ((super::framegen::loaded() && ::native::upscale::dlss::below::wrapped()) || super::fsrfg::on()) && BELOW.lock().is_some()
}

/// AMD's swapchain's present queue for the capture below (None: FSR frame generation off): taken
/// where it is of the captures' family, said where it is not.
fn below_ffx_queue(q: Option<(vk::Queue, u32)>, family: u32) {
    let mut g = BELOW.lock();
    let Some(b) = g.as_mut() else { return };
    b.ffx_queue = match q {
        Some((q, f)) if f == family => q,
        Some((_, f)) => {
            b.say(format!("AMD's swapchain presents from family {f}, the captures' is {family}: its frames not captured"));
            vk::Queue::null()
        }
        None => vk::Queue::null(),
    };
}

fn below_us() -> u64 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The presents below frame generation's (Streamline's or AMD's) so far.
pub fn below_count() -> u64 {
    BELOW_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// A present below Streamline's (the hook): timed, captured for a burst, presented.
unsafe fn below_present(real: vk::PFN_vkQueuePresentKHR, queue: vk::Queue, info: *const vk::PresentInfoKHR) -> vk::Result {
    use std::sync::atomic::Ordering::Relaxed;
    let us = below_us();
    crate::perfhud::note_shown(crate::hle::kernel::time::process_time_us());
    let sub = BELOW_SUB.fetch_add(1, Relaxed);
    let frame = BELOW_FRAME.load(Relaxed);
    let n = BELOW_COUNT.fetch_add(1, Relaxed);
    {
        let mut t = BELOW_TIMES.lock();
        if t.len() >= 4096 {
            t.pop_front();
        }
        t.push_back((us, sub, frame));
    }
    // SAFETY: the caller's present description, valid through the call.
    let pi = unsafe { &*info };
    let sem = if super::framegen::loaded() || super::fsrfg::on() { unsafe { below_capture(queue, pi, frame, sub, us, n) } } else { None };
    match sem {
        Some(s) => {
            let ws = [s];
            let mut p2 = *pi;
            p2.wait_semaphore_count = 1;
            p2.p_wait_semaphores = ws.as_ptr();
            // SAFETY: the driver's present with the capture's semaphore in place of the waits the
            // capture's submission took over.
            unsafe { real(queue, &p2) }
        }
        // SAFETY: the driver's present as asked.
        None => unsafe { real(queue, info) },
    }
}

impl Below {
    fn say(&mut self, m: String) {
        if self.said < 8 {
            self.said += 1;
            crate::warn!("native present: below frame generation's present: {m}");
        }
    }

    /// The captures whose fences are signalled read and handed to the writer.
    fn collect(&mut self) {
        for s in &mut self.slots {
            if s.shot.is_none() {
                continue;
            }
            // SAFETY: the slot's fence on this device.
            if unsafe { self.device.get_fence_status(s.fence) } != Ok(true) {
                continue;
            }
            let shot = s.shot.take().expect("checked");
            let n = shot.width as usize * shot.height as usize * 4;
            // SAFETY: the slot's buffer is mapped whole (`make`) and its fence signalled.
            let px = unsafe { std::slice::from_raw_parts(s.ptr as *const u8, n) }.to_vec();
            cap_send(shot, px);
        }
    }

    /// The slots made (again) at `w`x`h` `format`: the old ones' captures waited for and read.
    unsafe fn make(&mut self, w: u32, h: u32, format: vk::Format) -> Result<(), String> {
        if self.size == (w, h, format) && !self.slots.is_empty() {
            return Ok(());
        }
        unsafe {
            let fences: Vec<vk::Fence> = self.slots.iter().map(|s| s.fence).collect();
            if !fences.is_empty() {
                self.device.wait_for_fences(&fences, true, u64::MAX).ok();
            }
            self.collect();
            self.free_slots();
            let d = self.device.clone();
            let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(BELOW_SLOTS as u32)).map_err(|e| format!("command buffers: {e}"))?;
            for cmd in cmds {
                let mut slot = BelowSlot { cmd, fence: vk::Fence::null(), image: vk::Image::null(), image_mem: vk::DeviceMemory::null(), buf: vk::Buffer::null(), buf_mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), shot: None };
                let r = (|| -> Result<(), String> {
                    slot.fence = d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(|e| e.to_string())?;
                    let ici = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(format).extent(vk::Extent3D { width: w, height: h, depth: 1 }).mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
                    slot.image = d.create_image(&ici, None).map_err(|e| e.to_string())?;
                    let req = d.get_image_memory_requirements(slot.image);
                    let mt = (0..self.mem.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).ok_or("no device-local memory type")?;
                    slot.image_mem = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None).map_err(|e| e.to_string())?;
                    d.bind_image_memory(slot.image, slot.image_mem, 0).map_err(|e| e.to_string())?;
                    slot.buf = d.create_buffer(&vk::BufferCreateInfo::default().size(w as u64 * h as u64 * 4).usage(vk::BufferUsageFlags::TRANSFER_DST), None).map_err(|e| e.to_string())?;
                    let req = d.get_buffer_memory_requirements(slot.buf);
                    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                    let fits = |i: u32, f: vk::MemoryPropertyFlags| req.memory_type_bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(f);
                    let mt = (0..self.mem.memory_type_count).find(|&i| fits(i, host | vk::MemoryPropertyFlags::HOST_CACHED)).or_else(|| (0..self.mem.memory_type_count).find(|&i| fits(i, host))).ok_or("no host memory type")?;
                    slot.buf_mem = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None).map_err(|e| e.to_string())?;
                    d.bind_buffer_memory(slot.buf, slot.buf_mem, 0).map_err(|e| e.to_string())?;
                    slot.ptr = d.map_memory(slot.buf_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| e.to_string())? as *mut u8;
                    Ok(())
                })();
                self.slots.push(slot);
                if let Err(e) = r {
                    self.free_slots();
                    return Err(e);
                }
            }
            self.size = (w, h, format);
            crate::info!("native present: the capture below frame generation's present made at {w}x{h} {format:?} ({BELOW_SLOTS} in flight at most)");
        }
        Ok(())
    }

    /// The images of swapchain `sc` taken, with a semaphore for each: the last swapchain's
    /// semaphores retired, those of the one before it destroyed.
    unsafe fn take_images(&mut self, sc: vk::SwapchainKHR, serial: u64) -> Result<(), String> {
        let d = self.device.clone();
        unsafe {
            // SAFETY: the driver's swapchain, made below frame generation on this device.
            let images = self.sc.get_swapchain_images(sc).map_err(|e| e.to_string())?;
            let mut sems = Vec::with_capacity(images.len());
            for _ in 0..images.len() {
                match d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) {
                    Ok(s) => sems.push(s),
                    Err(e) => {
                        for s in sems {
                            d.destroy_semaphore(s, None);
                        }
                        return Err(format!("a semaphore: {e}"));
                    }
                }
            }
            if !self.sems.is_empty() {
                self.retired.push(std::mem::take(&mut self.sems));
            }
            while self.retired.len() > 1 {
                for s in self.retired.remove(0) {
                    d.destroy_semaphore(s, None);
                }
            }
            self.images = (sc, serial, images);
            self.sems = sems;
        }
        Ok(())
    }

    unsafe fn free_slots(&mut self) {
        let d = &self.device;
        unsafe {
            for s in self.slots.drain(..) {
                if !s.ptr.is_null() {
                    d.unmap_memory(s.buf_mem);
                }
                d.destroy_buffer(s.buf, None);
                d.free_memory(s.buf_mem, None);
                d.destroy_image(s.image, None);
                d.free_memory(s.image_mem, None);
                d.destroy_fence(s.fence, None);
                d.free_command_buffers(self.pool, &[s.cmd]);
            }
        }
        self.size = (0, 0, vk::Format::UNDEFINED);
    }
}

/// The frame `pi` presents captured for a burst (the presenter's queue only, one swapchain):
/// the semaphore the present is to wait for instead of its own, or None (not captured: the
/// present as asked).
unsafe fn below_capture(queue: vk::Queue, pi: &vk::PresentInfoKHR, frame: u64, sub: u32, us: u64, n: u64) -> Option<vk::Semaphore> {
    let mut g = BELOW.lock();
    let b = g.as_mut()?;
    b.collect();
    if OWN_BURST.lock().is_none() {
        return None;
    }
    // (The presenter's queue, Streamline's or AMD's swapchain's: DLSS-G presents on its own, from
    // a thread of its own, inside its present there, and AMD's from its threads; all of the
    // family of the captures' command pool.)
    let known = |q: vk::Queue| q != vk::Queue::null() && q == queue;
    if !(known(b.queue) || known(b.sl_queue) || known(b.ffx_queue)) || pi.swapchain_count != 1 {
        use ash::vk::Handle;
        b.say(format!("a present on a queue of another family ({:#x}) or of {} swapchains: not captured", queue.as_raw(), pi.swapchain_count));
        return None;
    }
    // SAFETY: one swapchain and image index in the caller's description.
    let (sc, idx) = unsafe { (*pi.p_swapchains, *pi.p_image_indices) };
    let Some(made) = ::native::upscale::dlss::below::made(sc) else {
        b.say("a present of a swapchain not made below frame generation: not captured".into());
        return None;
    };
    if !made.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
        b.say(format!("its swapchain's images cannot be read ({:?}): not captured", made.usage));
        return None;
    }
    if (b.images.0, b.images.1) != (sc, made.serial)
        && let Err(e) = unsafe { b.take_images(sc, made.serial) }
    {
        b.say(format!("its swapchain's images: {e}"));
        return None;
    }
    let image = *b.images.2.get(idx as usize)?;
    let sem = *b.sems.get(idx as usize)?;
    let (name, index, width) = {
        let mut gb = OWN_BURST.lock();
        let bu = gb.as_mut()?;
        let r = (bu.name.clone(), bu.index, bu.width);
        bu.index += 1;
        bu.left = bu.left.saturating_sub(1);
        if bu.left == 0 {
            crate::info!("native present: burst {} done below frame generation's present ({} frames asked for)", bu.name, bu.index);
            *gb = None;
        }
        r
    };
    let dir = crate::run_dir()?;
    let (ew, eh) = (made.extent.width.max(1), made.extent.height.max(1));
    // (0: the swapchain's own size, what reaches the screen.)
    let w = if width == 0 { ew } else { width.min(ew) };
    let h = ((eh as u64 * w as u64 + ew as u64 / 2) / ew as u64).max(1) as u32;
    if let Err(e) = unsafe { b.make(w, h, made.format) } {
        b.say(format!("no capture ({e})"));
        return None;
    }
    let Some(si) = b.slots.iter().position(|s| s.shot.is_none() && unsafe { b.device.get_fence_status(s.fence) } == Ok(true)) else {
        b.say(format!("burst frame {index} not captured: {BELOW_SLOTS} captures in flight"));
        return None;
    };
    let d = b.device.clone();
    let s = &mut b.slots[si];
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let bar = |img: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout, src: vk::AccessFlags, dst: vk::AccessFlags| vk::ImageMemoryBarrier::default().image(img).old_layout(old).new_layout(new).src_access_mask(src).dst_access_mask(dst).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).subresource_range(range);
    // SAFETY: the slot's command buffer, free (its fence signalled), recorded and submitted on
    // the presenter's queue inside the present Streamline makes on it.
    let r = unsafe {
        (|| -> Result<(), vk::Result> {
            d.reset_fences(&[s.fence])?;
            d.begin_command_buffer(s.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            d.cmd_pipeline_barrier(s.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[bar(image, vk::ImageLayout::PRESENT_SRC_KHR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_READ), bar(s.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE)]);
            let blit = vk::ImageBlit { src_subresource: layers, src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: ew as i32, y: eh as i32, z: 1 }], dst_subresource: layers, dst_offsets: [vk::Offset3D::default(), vk::Offset3D { x: w as i32, y: h as i32, z: 1 }] };
            d.cmd_blit_image(s.cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, s.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], vk::Filter::LINEAR);
            d.cmd_pipeline_barrier(s.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), &[], &[], &[bar(image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR, vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::empty()), bar(s.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ)]);
            let copy = vk::BufferImageCopy { buffer_offset: 0, buffer_row_length: 0, buffer_image_height: 0, image_subresource: layers, image_offset: vk::Offset3D::default(), image_extent: vk::Extent3D { width: w, height: h, depth: 1 } };
            d.cmd_copy_image_to_buffer(s.cmd, s.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, s.buf, &[copy]);
            let bb = vk::BufferMemoryBarrier::default().buffer(s.buf).offset(0).size(vk::WHOLE_SIZE).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            d.cmd_pipeline_barrier(s.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[], &[bb], &[]);
            d.end_command_buffer(s.cmd)?;
            let waits = std::slice::from_raw_parts(pi.p_wait_semaphores, pi.wait_semaphore_count as usize);
            let stages = vec![vk::PipelineStageFlags::TRANSFER; waits.len()];
            let cmds = [s.cmd];
            let sig = [sem];
            let si = vk::SubmitInfo::default().wait_semaphores(waits).wait_dst_stage_mask(&stages).command_buffers(&cmds).signal_semaphores(&sig);
            d.queue_submit(queue, &[si], s.fence)
        })()
    };
    if let Err(e) = r {
        b.say(format!("burst frame {index} not captured: {e}"));
        return None;
    }
    s.shot = Some(CapShot { path: dir.join(format!("{name}_{index:04}.png")), csv: dir.join(format!("{name}.csv")), index, frame: frame as usize, picture: n, ms: us / 1000, width: w, height: h, format: made.format, below: Some((sub, us)), flip: frame });
    Some(sem)
}

/// The presents below Streamline's since the last call, summed up for the log: how many for
/// each of the presenter's presents, and the time between them (all, after each first, after
/// each second): None while there were none.
pub fn below_summary() -> Option<String> {
    let t: Vec<(u64, u32, u64)> = {
        let mut q = BELOW_TIMES.lock();
        q.drain(..).collect()
    };
    if t.len() < 3 {
        return None;
    }
    let frames = {
        let mut f: Vec<u64> = t.iter().map(|x| x.2).collect();
        f.dedup();
        f.len().max(1)
    };
    let pct = |v: &mut Vec<f64>, p: f64| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    let mut all = Vec::new();
    let mut after = [Vec::new(), Vec::new()];
    for w in t.windows(2) {
        let dt = (w[1].0.saturating_sub(w[0].0)) as f64 / 1000.0;
        all.push(dt);
        if w[0].1 < 2 {
            after[w[0].1 as usize].push(dt);
        }
    }
    let span = (t[t.len() - 1].0 - t[0].0) as f64 / 1e6;
    let line = |v: &mut Vec<f64>| format!("p50 {:.2}, p90 {:.2}, p99 {:.2}, max {:.2}", pct(v, 0.5), pct(v, 0.9), pct(v, 0.99), pct(v, 1.0));
    let (mut a0, mut a1) = (std::mem::take(&mut after[0]), std::mem::take(&mut after[1]));
    Some(format!("{} presents below frame generation's in {:.2} s ({:.1} a second) for {} of the presenter's ({:.2} each); ms between them: {}; after a first: {}; after a second: {}", t.len(), span, t.len() as f64 / span.max(1e-6), frames, t.len() as f64 / frames as f64, line(&mut all), line(&mut a0), line(&mut a1)))
}

static OWN: Mutex<Option<Own>> = Mutex::new(None);

/// The own presenter's device and `consumed` semaphore, apart from `OWN` (held through a
/// present's acquire, which waits for the display with FIFO: the executor's reads of `consumed`
/// must not wait for it).
struct OwnConsumed(ash::Device, vk::Semaphore);
unsafe impl Send for OwnConsumed {}
static OWN_CONSUMED: Mutex<Option<OwnConsumed>> = Mutex::new(None);

/// `DS_PRESENT_MODE=mailbox|immediate` (the measurements' setting, as main's presenter reads it):
/// the swapchain presents without waiting for the display's refresh, where the surface offers it.
fn own_present_mode() -> Option<vk::PresentModeKHR> {
    static M: OnceLock<Option<vk::PresentModeKHR>> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS_PRESENT_MODE").ok()?.trim() {
        "mailbox" => Some(vk::PresentModeKHR::MAILBOX),
        "immediate" => Some(vk::PresentModeKHR::IMMEDIATE),
        _ => None,
    })
}

/// Why the own presenter cannot be made on `gpu` (empty: it can).
pub fn own_why_not(gpu: &::native::gpu::Gpu) -> String {
    let mut why = Vec::new();
    if gpu.surface_i.is_none() || gpu.win32_i.is_none() {
        why.push("no window surface functions (VK_KHR_surface, VK_KHR_win32_surface)");
    }
    if gpu.swapchain_d.is_none() {
        why.push("no swapchain (VK_KHR_swapchain)");
    }
    if crate::gpu::vk::window::get().is_none() {
        why.push("no window");
    }
    why.join(", ")
}

/// The own presenter on the executor's device (`gpu`, its timeline `timeline`) for the pictures
/// in `slots` (`width`x`height` `format`, numbered from `from_n`): made at the first picture; when
/// the pictures' size or format changes, given the new slots (after `own_retire`).
pub fn attach_own(gpu: &::native::gpu::Gpu, timeline: vk::Semaphore, slots: Vec<vk::Image>, width: u32, height: u32, format: vk::Format, from_n: u64) -> Result<(), String> {
    let mut g = OWN.lock();
    if let Some(o) = g.as_mut() {
        o.slots = slots;
        o.slot = (width, height, format);
        o.from_n = from_n;
        crate::info!("native present: its own presenter's slots now {width}x{height} {format:?} (from picture {from_n})");
        return Ok(());
    }
    let why = own_why_not(gpu);
    if !why.is_empty() {
        return Err(why);
    }
    let (Some(surface_i), Some(win32_i), Some(swapchain_d), Some(w)) = (gpu.surface_i.clone(), gpu.win32_i.clone(), gpu.swapchain_d.clone(), crate::gpu::vk::window::get()) else {
        return Err("no surface, swapchain or window".into());
    };
    let (queue, shared) = match gpu.pqueue {
        Some(q) => (q, false),
        None => (gpu.queue, true),
    };
    let device = gpu.device.clone();
    unsafe {
        let surface = win32_i.create_win32_surface(&vk::Win32SurfaceCreateInfoKHR::default().hinstance(w.hinstance).hwnd(w.hwnd), None).map_err(|e| format!("the window's surface: {e}"))?;
        let mem = gpu.instance.get_physical_device_memory_properties(gpu.pdev);
        let mut o = Own {
            instance: gpu.instance.clone(),
            pdev: gpu.pdev,
            device: device.clone(),
            surface_i,
            swapchain_d,
            queue,
            shared,
            acq_fence: vk::Fence::null(),
            surface,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            pool: vk::CommandPool::null(),
            cmds: Vec::new(),
            fences: Vec::new(),
            acquire: Vec::new(),
            done: Vec::new(),
            frame: 0,
            slots,
            slot: (width, height, format),
            from_n,
            timeline,
            consumed: vk::Semaphore::null(),
            signalled: 0,
            halves: [Vec::new(), Vec::new()],
            fg_slots: None,
            fg_back: None,
            logged: (0, 0, 0, 0),
            cap: None,
            readable: false,
            mem,
            family: gpu.family,
            ffx_lib: None,
            ffx: None,
            fgx_slots: None,
            boxes: [None, None],
            sharp: None,
            hdr: false,
            want_hdr: false,
            hdr_md: gpu.hdr_md.clone(),
            fse: gpu.fse.clone(),
            exclusive_asked: None,
            exclusive: None,
            failing: 0,
            fail_since: None,
            recoveries: 0,
            next_try: None,
        };
        let r = (|| -> Result<(), String> {
            if !o.surface_i.get_physical_device_surface_support(o.pdev, gpu.family, o.surface).unwrap_or(false) {
                return Err("the graphics family cannot present to the window".into());
            }
            o.pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("command pool: {e}"))?;
            o.cmds = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(o.pool).command_buffer_count(OWN_FRAMES as u32)).map_err(|e| format!("command buffers: {e}"))?;
            for _ in 0..OWN_FRAMES {
                o.fences.push(device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(|e| format!("a fence: {e}"))?);
                o.acquire.push(device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| format!("a semaphore: {e}"))?);
            }
            if o.shared {
                o.acq_fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("a fence: {e}"))?;
            }
            let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            o.consumed = device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None).map_err(|e| format!("the timeline: {e}"))?;
            // (A minimized window has no size: the presenter opens without its swapchain and
            // makes it once the window is back, as after a minimize in play. Exclusive fullscreen
            // minimizes the window when the player switches away, so an Alt+Tab in the boot's
            // first seconds ended the game here: 2026-12-12, the release checks' walk.)
            match own_swapchain(&mut o) {
                Err(e) if e == MINIMIZED => {
                    crate::info!("native present: the window is minimized: its swapchain is made once the window is back");
                    Ok(())
                }
                r => r,
            }
        })();
        if let Err(e) = r {
            own_free(o);
            return Err(e);
        }
        below_base(&o, gpu.family);
        *OWN_CONSUMED.lock() = Some(OwnConsumed(device, o.consumed));
        crate::info!("native present: exclusive fullscreen {}, HDR10 {} (its metadata {})", if o.fse.is_some() { "offered" } else { "not offered (Fullscreen shown borderless)" }, if HDR10_OK.load(std::sync::atomic::Ordering::Relaxed) { "offered" } else { "not offered" }, if o.hdr_md.is_some() { "offered" } else { "not offered" });
        crate::info!("native present: its own presenter on the executor's device, {} slots of {width}x{height} {format:?} pictures (main's device not made){}", o.slots.len(), if shared { "; on the executor's queue, under its lock (the graphics family has one queue, or DS_NATIVE_PRESENT_SHARED=1), each picture once its copy is done" } else { "" });
        *g = Some(o);
    }
    Ok(())
}

/// The pictures' slots are about to close (a new size or format): the pictures waiting are
/// dropped, none taken from here until `attach_own` gives the new slots, and the presenter's
/// work is done (nothing of it reads them after).
pub fn own_retire() {
    {
        let mut s = SLOT.lock();
        let newest = s.newest.take();
        for p in s.queued.drain(..).chain(newest) {
            if let Pixels::Slot { n, .. } = p.px {
                STALE_UPTO.fetch_max(n, std::sync::atomic::Ordering::AcqRel);
            }
        }
    }
    let mut g = OWN.lock();
    if let Some(o) = g.as_mut() {
        o.from_n = u64::MAX;
        o.slots.clear();
        o.fg_slots = None;
        o.fgx_slots = None;
        unsafe {
            if !o.fences.is_empty() {
                o.device.wait_for_fences(&o.fences, true, u64::MAX).ok();
            }
        }
    }
}

/// The executor stops (its device goes with it): the own presenter goes first.
pub fn own_detach() {
    *OWN_CONSUMED.lock() = None;
    if let Some(o) = OWN.lock().take() {
        own_free(o);
        crate::info!("native present: its own presenter closed");
    }
}

/// The presenter's queue idle (its presents done): on its own queue `vkQueueWaitIdle`; on the
/// executor's an empty submission's fence after them, waited for without the queue's lock (the
/// executor's work goes on meanwhile).
fn own_queue_idle(o: &Own) {
    unsafe {
        if !o.shared {
            o.device.queue_wait_idle(o.queue).ok();
            return;
        }
        let Ok(fence) = o.device.create_fence(&vk::FenceCreateInfo::default(), None) else {
            return;
        };
        let r = {
            let _q = ::native::gpu::queue_lock();
            o.device.queue_submit(o.queue, &[], fence)
        };
        if r.is_ok() {
            o.device.wait_for_fences(&[fence], true, 5_000_000_000).ok();
        }
        o.device.destroy_fence(fence, None);
    }
}

fn own_free(mut o: Own) {
    let cap = o.cap.take();
    unsafe {
        if !o.fences.is_empty() {
            o.device.wait_for_fences(&o.fences, true, 5_000_000_000).ok();
        }
        own_queue_idle(&o);
        // (AMD's swapchain ended before the surface goes: its own, `swapchain` then null.)
        if let Some(x) = o.ffx.take() {
            own_ffx_end(&mut o, x);
            super::fsrfg::set_on(false);
        }
        let d = &o.device;
        for h in o.halves.iter().flatten() {
            d.destroy_image(h.image, None);
            d.free_memory(h.memory, None);
        }
        if let Some(b) = o.fg_back.take() {
            own_fg_back_free(d, b);
        }
        if let Some(c) = cap {
            own_cap_free(d, c);
        }
        for p in o.boxes.iter_mut().filter_map(Option::take) {
            own_box_free(d, p);
        }
        if let Some(sh) = o.sharp.take() {
            own_sharp_free(d, sh);
        }
        if o.swapchain != vk::SwapchainKHR::null() {
            o.swapchain_d.destroy_swapchain(o.swapchain, None);
        }
        for &s in o.done.iter().chain(&o.acquire) {
            d.destroy_semaphore(s, None);
        }
        for &f in o.fences.iter().chain(std::iter::once(&o.acq_fence).filter(|f| **f != vk::Fence::null())) {
            d.destroy_fence(f, None);
        }
        if o.consumed != vk::Semaphore::null() {
            d.destroy_semaphore(o.consumed, None);
        }
        if o.pool != vk::CommandPool::null() {
            d.destroy_command_pool(o.pool, None);
        }
        o.surface_i.destroy_surface(o.surface, None);
    }
}

/// The own presenter's swapchain, made or made again (the window resized, out of date). SDR at 8
/// bits a channel: display-encoded values shown as they are, as main's presenter shows them.
unsafe fn own_swapchain(o: &mut Own) -> Result<(), String> {
    unsafe {
        let (sci, fmt, readable) = own_swapchain_info(o, super::framegen::loaded())?;
        let old = o.swapchain;
        // (Exclusive fullscreen held for the PC setting Fullscreen, never taken by the driver on
        // its own for a window or borderless fullscreen: a driver may change a display's mode for
        // a window that covers it, main's design.)
        let target = own_exclusive_target(o);
        let mut fse_info = vk::SurfaceFullScreenExclusiveInfoEXT::default().full_screen_exclusive(if target.is_some() { vk::FullScreenExclusiveEXT::APPLICATION_CONTROLLED } else { vk::FullScreenExclusiveEXT::DISALLOWED });
        let mut fse_win = vk::SurfaceFullScreenExclusiveWin32InfoEXT::default().hmonitor(target.unwrap_or(0) as vk::HMONITOR);
        let mut sci: vk::SwapchainCreateInfoKHR<'_> = sci.old_swapchain(old);
        if o.fse.is_some() {
            sci = sci.push_next(&mut fse_info);
            if target.is_some() {
                sci = sci.push_next(&mut fse_win);
            }
        }
        o.exclusive_asked = target;
        o.exclusive = None;
        let sc = o.swapchain_d.create_swapchain(&sci, None).map_err(|e| format!("create swapchain: {e}"))?;
        if sc == vk::SwapchainKHR::null() {
            // (Said successful with no swapchain: seen through Streamline's function while AMD's
            // swapchain still held the window, 2026-12-11. The old one is retired all the same.)
            super::framegen::below_notes();
            if old != vk::SwapchainKHR::null() {
                o.device.wait_for_fences(&o.fences, true, u64::MAX).ok();
                own_queue_idle(o);
                o.swapchain_d.destroy_swapchain(old, None);
                o.swapchain = vk::SwapchainKHR::null();
                for s in o.done.drain(..) {
                    o.device.destroy_semaphore(s, None);
                }
            }
            return Err("create swapchain: success said, no swapchain given".into());
        }
        if old != vk::SwapchainKHR::null() {
            // (Its frames done first: only this presenter uses its queue.)
            o.device.wait_for_fences(&o.fences, true, u64::MAX).ok();
            own_queue_idle(o);
            o.swapchain_d.destroy_swapchain(old, None);
            for s in o.done.drain(..) {
                o.device.destroy_semaphore(s, None);
            }
        }
        o.swapchain = sc;
        o.readable = readable;
        o.images = o.swapchain_d.get_swapchain_images(sc).map_err(|e| format!("swapchain images: {e}"))?;
        if o.images.is_empty() {
            return Err("swapchain images: none given".into());
        }
        o.format = fmt.format;
        o.extent = sci.image_extent;
        o.hdr = fmt.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        // (Its metadata where the device takes it; with DLSS-G the swapchain is Streamline's,
        // which is left with its own.)
        if o.hdr && !super::framegen::loaded() {
            if let Some(m) = &o.hdr_md {
                m.set_hdr_metadata(&[sc], &[hdr10_metadata()]);
            }
        }
        for _ in 0..o.images.len() {
            o.done.push(o.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string())?);
        }
        if let (Some(f), Some(mon)) = (o.fse.as_ref(), target) {
            match f.acquire_full_screen_exclusive_mode(sc) {
                Ok(()) => o.exclusive = Some(mon),
                Err(e) => crate::warn!("native present: exclusive fullscreen not acquired ({e}): shown borderless"),
            }
        }
        crate::info!("native present: its own swapchain {}x{} {:?} {:?} ({} images, {:?}{})", o.extent.width, o.extent.height, fmt.format, fmt.color_space, o.images.len(), sci.present_mode, if o.exclusive.is_some() { ", exclusive fullscreen" } else { "" });
    }
    Ok(())
}

/// What `own_swapchain_info` says of a minimized window (no size: nothing made until it is back).
const MINIMIZED: &str = "window minimized";

/// The presenter's swapchain description for the window as it is now, and its surface format and
/// whether its images can be read. SDR at 8 bits a channel, HDR10 while the title's pictures are
/// (`Own::want_hdr`); `fg`: frame generation's, without
/// vertical sync (DLSS-G's requirement on Vulkan, and AMD's own advice for a window: its swapchain
/// paces the frames itself, NATIVE-UPSCALERS.md).
unsafe fn own_swapchain_info(o: &Own, fg: bool) -> Result<(vk::SwapchainCreateInfoKHR<'static>, vk::SurfaceFormatKHR, bool), String> {
    use crate::gpu::vk::window;
    use std::sync::atomic::Ordering::Relaxed;
    unsafe {
        let caps = o.surface_i.get_physical_device_surface_capabilities(o.pdev, o.surface).map_err(|e| format!("surface caps: {e}"))?;
        let formats = o.surface_i.get_physical_device_surface_formats(o.pdev, o.surface).map_err(|e| format!("surface formats: {e}"))?;
        let srgb = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
        // (HDR10 while the title's pictures are HDR10: their values are ST 2084's already, shown
        // as they are. A2B10G10R10 first, the pictures' own order.)
        let hdr10 = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT && matches!(f.format, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32);
        HDR10_OK.store(formats.iter().any(|f| hdr10(&f)), Relaxed);
        let sdr = [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM, vk::Format::A2B10G10R10_UNORM_PACK32].iter().find_map(|&want| formats.iter().filter(srgb).find(|f| f.format == want)).or_else(|| formats.first()).copied();
        let fmt = o.want_hdr.then(|| formats.iter().filter(hdr10).min_by_key(|f| f.format != vk::Format::A2B10G10R10_UNORM_PACK32).copied()).flatten().or(sdr).ok_or("no surface format")?;
        if !caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            return Err("the swapchain's images cannot be blitted to".into());
        }
        let mut extent = caps.current_extent;
        if extent.width == u32::MAX {
            extent = vk::Extent2D { width: window::CLIENT_W.load(Relaxed), height: window::CLIENT_H.load(Relaxed) };
        }
        if extent.width == 0 || extent.height == 0 {
            return Err(MINIMIZED.into());
        }
        let count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
        let modes = o.surface_i.get_physical_device_surface_present_modes(o.pdev, o.surface).unwrap_or_default();
        let mode = if fg {
            // (Without vertical sync: the compositor or the display's variable refresh keeps each
            // picture whole.)
            [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX].into_iter().find(|m| modes.contains(m)).unwrap_or(vk::PresentModeKHR::FIFO)
        } else {
            own_present_mode().filter(|m| modes.contains(m)).unwrap_or(vk::PresentModeKHR::FIFO)
        };
        let readable = caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC);
        // (A colour attachment too, which every surface offers: DLSS-G makes views of the
        // swapchain's images, and a view needs a use beyond transfers.)
        let mut usage = vk::ImageUsageFlags::TRANSFER_DST | (caps.supported_usage_flags & vk::ImageUsageFlags::COLOR_ATTACHMENT);
        if readable {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(o.surface)
            .min_image_count(count)
            .image_format(fmt.format)
            .image_color_space(fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(mode)
            .clipped(true);
        // (The swapchain frame generation makes below its SDK readable too, for the burst of
        // what reaches the screen.)
        ::native::upscale::dlss::below::ADD_USAGE.store(if readable { vk::ImageUsageFlags::TRANSFER_SRC.as_raw() } else { 0 }, Relaxed);
        Ok((sci, fmt, readable))
    }
}

/// Frame generation turned on or off (NVIDIA's guide for it, section 18): the presenter's frames
/// done, its swapchain destroyed, DLSS-G loaded or unloaded, the swapchain made again (made at
/// all, whatever DLSS-G's answer).
unsafe fn own_fg_switch(o: &mut Own, on: bool) -> Result<(), String> {
    unsafe {
        o.device.wait_for_fences(&o.fences, true, u64::MAX).ok();
        own_queue_idle(o);
        if o.swapchain != vk::SwapchainKHR::null() {
            o.swapchain_d.destroy_swapchain(o.swapchain, None);
            o.swapchain = vk::SwapchainKHR::null();
            o.images.clear();
            for s in o.done.drain(..) {
                o.device.destroy_semaphore(s, None);
            }
        }
        let r = super::framegen::set_loaded(on);
        // (The window minimized: frame generation's swapchain is made once it is back, by the
        // present's own check, and the switch itself has not failed.)
        match own_swapchain(o) {
            Err(e) if e != MINIMIZED => return Err(e),
            _ => {}
        }
        r
    }
}

/// FSR frame generation turned on or off (AMD's order, NATIVE-UPSCALERS.md), the presenter's
/// frames done first. On: AMD's library loaded (once), the presenter's own swapchain destroyed and
/// AMD's made in its place on the window with the device's queues for it, then the frame
/// generation context at the window's size (what fails gives the presenter its own swapchain
/// back). Off: generation and AMD's swapchain ended, the presenter's own made again.
unsafe fn own_ffx_switch(o: &mut Own, on: bool) -> Result<(), String> {
    use ash::vk::Handle;
    use std::sync::atomic::Ordering::Relaxed;
    unsafe {
        o.device.wait_for_fences(&o.fences, true, u64::MAX).ok();
        own_queue_idle(o);
        if !on {
            if let Some(x) = o.ffx.take() {
                own_ffx_end(o, x);
            }
            super::fsrfg::set_on(false);
            if o.swapchain == vk::SwapchainKHR::null() {
                own_swapchain(o)?;
            }
            crate::info!("native framegen: FSR frame generation off: the presenter's own swapchain back");
            super::framegen::below_notes();
            return Ok(());
        }
        if o.ffx.is_some() {
            return Ok(());
        }
        let (sci, fmt, readable) = own_swapchain_info(o, true)?;
        let Some(q) = super::fsrfg::queues() else {
            return Err("the device was made without its queues".into());
        };
        if o.ffx_lib.is_none() {
            let lib = ::native::upscale::fsrfg::FsrFg::load(&super::upscale::lib_dir(), &o.instance, o.device.handle(), o.pdev)?;
            crate::info!("native framegen: AMD's frame generation library loaded ({}); its imports: {}", lib.signer, lib.routed.join(", "));
            o.ffx_lib = Some(lib);
        }
        let queues = ::native::upscale::fsrfg::Queues { game: (o.queue, o.family), game_shared: o.shared, present: q[0], acquire: q[1], compute: q[2] };
        // (AMD's waits for the executor's queue take its lock, `below::route_lib`: its device
        // waits always, its queue waits where the presenter shares that queue.)
        let _ = ::native::upscale::dlss::below::QUEUE_FNS.set(o.device.clone());
        if o.shared {
            ::native::upscale::dlss::below::LOCKED_QUEUE.store(o.queue.as_raw(), Relaxed);
        }
        // (AMD's swapchain takes the window: the presenter's own destroyed first.)
        if o.swapchain != vk::SwapchainKHR::null() {
            o.swapchain_d.destroy_swapchain(o.swapchain, None);
            o.swapchain = vk::SwapchainKHR::null();
            o.images.clear();
            for s in o.done.drain(..) {
                o.device.destroy_semaphore(s, None);
            }
        }
        let lib = o.ffx_lib.take().expect("loaded above");
        let made = own_ffx_make(o, &lib, &sci, &queues);
        o.ffx_lib = Some(lib);
        ffx_messages();
        let (sc, images, generation, done) = match made {
            Ok(x) => x,
            Err(e) => {
                ::native::upscale::dlss::below::LOCKED_QUEUE.store(0, Relaxed);
                own_swapchain(o)?;
                return Err(e);
            }
        };
        o.hdr = sc.hdr;
        if sc.hdr && !sc.set_hdr_metadata(o.device.handle(), &hdr10_metadata()) {
            crate::info!("native framegen: AMD's swapchain takes no HDR10 metadata");
        }
        crate::info!(
            "native framegen: FSR frame generation on: AMD's swapchain {}x{} {:?} ({} images, {:?}, its memory {:.0} MiB), {} for renders up to {}x{} (its memory {:.0} MiB); queues: the presenter's (family {}{}), AMD's present {:?}, image acquire {:?}, async compute {:?}",
            sci.image_extent.width,
            sci.image_extent.height,
            fmt.format,
            images.len(),
            sci.present_mode,
            sc.memory as f64 / 1048576.0,
            generation.provider,
            generation.max_render.0,
            generation.max_render.1,
            generation.memory as f64 / 1048576.0,
            o.family,
            if o.shared { ", the executor's, under its lock" } else { "" },
            q[0],
            q[1],
            q[2]
        );
        o.swapchain = sc.handle;
        o.images = images;
        o.done = done;
        o.format = fmt.format;
        o.extent = sci.image_extent;
        o.readable = readable;
        below_ffx_queue(Some(q[0]), o.family);
        o.ffx = Some(OwnFfx { sc, generation: Some(generation), enabled: false, run_with: 0, run_without: 0, last: None, with: 0, resets: 0, without: 0, why_not: "none yet" });
        super::fsrfg::set_on(true);
        let chosen = super::framegen::AB_FG.load(Relaxed);
        if chosen > 1 {
            crate::info!("native framegen: Frame Generation {}x chosen: FSR's generates one frame between two of the game's (2x)", chosen + 1);
        }
    }
    Ok(())
}

/// AMD's swapchain for `sci` on `queues`, its images, the frame generation context at its size
/// (for renders up to the pictures' slots' size) and a semaphore for each image; what was made
/// ended again where a later step fails.
unsafe fn own_ffx_make(o: &Own, lib: &::native::upscale::fsrfg::FsrFg, sci: &vk::SwapchainCreateInfoKHR<'_>, queues: &::native::upscale::fsrfg::Queues) -> Result<(::native::upscale::fsrfg::Swapchain, Vec<vk::Image>, ::native::upscale::fsrfg::Generation, Vec<vk::Semaphore>), String> {
    let sc = lib.make_swapchain(sci, queues, &o.device)?;
    let undo = |sc: ::native::upscale::fsrfg::Swapchain, e: String| -> String {
        for m in lib.end_swapchain(sc) {
            crate::warn!("native framegen: AMD's swapchain not ended cleanly: {m}");
        }
        e
    };
    // SAFETY: the swapchain just made, on this device.
    let images = match unsafe { own_ffx_images(&o.device, &sc) } {
        Ok(v) => v,
        Err(e) => return Err(undo(sc, e)),
    };
    let generation = match lib.make_generation((sci.image_extent.width, sci.image_extent.height), (o.slot.0.max(1), o.slot.1.max(1)), sci.image_format, sc.hdr) {
        Ok(g) => g,
        Err(e) => return Err(undo(sc, e)),
    };
    let mut done = Vec::new();
    for _ in 0..images.len() {
        // SAFETY: a semaphore of this device.
        match unsafe { o.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) } {
            Ok(s) => done.push(s),
            Err(e) => {
                for s in done {
                    // SAFETY: made above, used by nothing.
                    unsafe { o.device.destroy_semaphore(s, None) };
                }
                for m in lib.end_generation(generation, &sc) {
                    crate::warn!("native framegen: FSR frame generation's context not ended cleanly: {m}");
                }
                return Err(undo(sc, format!("a semaphore: {e}")));
            }
        }
    }
    Ok((sc, images, generation, done))
}

/// The images AMD's swapchain gives the presenter (its replacements, which it presents from).
unsafe fn own_ffx_images(d: &ash::Device, sc: &::native::upscale::fsrfg::Swapchain) -> Result<Vec<vk::Image>, String> {
    let mut n = 0u32;
    // SAFETY: AMD's replacement function with its own swapchain; the count first, then the
    // images into room for that many.
    let r = unsafe { (sc.get_images)(d.handle(), sc.handle, &mut n, std::ptr::null_mut()) };
    if r != vk::Result::SUCCESS || n == 0 {
        return Err(format!("AMD's swapchain gave no images ({r}, {n})"));
    }
    let mut v = vec![vk::Image::null(); n as usize];
    let r = unsafe { (sc.get_images)(d.handle(), sc.handle, &mut n, v.as_mut_ptr()) };
    if r != vk::Result::SUCCESS {
        return Err(format!("AMD's swapchain's images: {r}"));
    }
    v.truncate(n as usize);
    Ok(v)
}

/// FSR frame generation's swapchain and context ended (AMD's order: `end_generation`, then
/// `end_swapchain`), the presenter's view of them gone (`swapchain` null, no images): its own
/// swapchain is the caller's to make again.
unsafe fn own_ffx_end(o: &mut Own, mut x: OwnFfx) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut notes = Vec::new();
    if let Some(lib) = o.ffx_lib.as_ref() {
        // (Each step said: a fault in AMD's teardown is then placed.)
        crate::info!("native framegen: FSR frame generation ending: its context first");
        if let Some(g) = x.generation.take() {
            notes.extend(lib.end_generation(g, &x.sc));
        }
        crate::info!("native framegen: FSR frame generation ending: its context ended, its swapchain next");
        notes.extend(lib.end_swapchain(x.sc));
        crate::info!("native framegen: FSR frame generation ending: its swapchain ended");
    }
    ffx_messages();
    for m in notes {
        crate::warn!("native framegen: FSR frame generation not ended cleanly: {m}");
    }
    below_ffx_queue(None, o.family);
    ::native::upscale::dlss::below::LOCKED_QUEUE.store(0, Relaxed);
    o.swapchain = vk::SwapchainKHR::null();
    o.images.clear();
    for s in o.done.drain(..) {
        // SAFETY: AMD's presents that waited for them are done (`end_swapchain` waits for them).
        unsafe { o.device.destroy_semaphore(s, None) };
    }
    crate::info!("native framegen: FSR frame generation off: {} pictures generated from, {} as resets, {} without", x.with, x.resets, x.without);
}

/// AMD's swapchain and context made again for the window as it is now (resized, out of date);
/// a minimized window keeps them until it is back.
unsafe fn own_ffx_remake(o: &mut Own) -> Result<(), String> {
    unsafe {
        own_swapchain_info(o, true).map(|_| ())?;
        own_ffx_switch(o, false)?;
        own_ffx_switch(o, true)
    }
}

/// An image of AMD's swapchain (its own acquire, `sem` and `fence` signalled from its image
/// acquire queue): NOT_READY while the presenter is a whole swapchain of pictures ahead of AMD's
/// presents, tried again for 50 ms at most.
unsafe fn own_ffx_acquire(d: &ash::Device, x: &OwnFfx, sem: vk::Semaphore, fence: vk::Fence) -> Result<(u32, bool), vk::Result> {
    let t = std::time::Instant::now();
    loop {
        let mut i = 0u32;
        // SAFETY: AMD's replacement acquire with its own swapchain and this presenter's
        // semaphore or fence.
        match unsafe { (x.sc.acquire)(d.handle(), x.sc.handle, u64::MAX, sem, fence, &mut i) } {
            vk::Result::SUCCESS => return Ok((i, false)),
            vk::Result::SUBOPTIMAL_KHR => return Ok((i, true)),
            vk::Result::NOT_READY if t.elapsed() < std::time::Duration::from_millis(50) => std::thread::sleep(std::time::Duration::from_micros(500)),
            e => return Err(e),
        }
    }
}

/// FSR frame generation's work for picture `p` (in slot `slot`) before its present: its
/// configure, and its prepare recorded in `cmd` (the picture's depth and vectors beside its slot,
/// its view as its TAA left it, the HUD-less picture `hudless` at the window's size, `rect` the
/// window's part the picture fills). Generation turned on after 3 pictures in a row with inputs
/// and off after 30 without (each change waits for AMD's presents); a picture without inputs
/// between is prepared as a reset with the newest view. A render size beyond the context's
/// makes the context again.
unsafe fn own_ffx_frame(o: &mut Own, cmd: vk::CommandBuffer, p: &Picture, slot: usize, hudless: Option<::native::upscale::Img>, rect: (u32, u32, u32, u32)) {
    use ::native::upscale::Img;
    use ::native::upscale::fsrfg::Frame;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let say = || SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24;
    let (sw, sh) = (o.slot.0, o.slot.1);
    let images = o.fgx_slots.as_ref().and_then(|(d, m, f)| Some((*d.get(slot)?, *m.get(slot)?, *f)));
    let view: Result<(super::fsrfg::View, f32), &'static str> = match (p.fgx, images) {
        (false, _) => Err("no depth and vectors staged"),
        (true, None) => Err("no slots for them"),
        (true, Some(_)) => super::fsrfg::view_for(p.flip).ok_or("no view kept"),
    };
    let (extent, format) = ((o.extent.width, o.extent.height), o.format);
    let (Some(x), Some(lib)) = (o.ffx.as_mut(), o.ffx_lib.as_ref()) else { return };
    match &view {
        Ok(_) => {
            x.run_with = x.run_with.saturating_add(1);
            x.run_without = 0;
        }
        Err(w) => {
            x.run_without = x.run_without.saturating_add(1);
            x.run_with = 0;
            x.why_not = w;
        }
    }
    let want = if x.enabled { x.run_without < 30 } else { x.run_with >= 3 };
    // (The picture's own view, or the newest one as a reset in a short gap.)
    let chosen = match (&view, want) {
        (_, false) => None,
        (Ok((v, dt)), true) => {
            x.last = Some(*v);
            Some((*v, *dt, false))
        }
        (Err(_), true) => x.last.map(|v| (v, 1000.0 / 60.0, true)),
    };
    let frame = match (chosen, images) {
        (Some((v, dt, reset)), Some((di, mi, mf))) => {
            let img = |image, format| Img { image, view: vk::ImageView::null(), format, width: sw, height: sh, levels: 1 };
            Some(Frame {
                depth: img(di, vk::Format::R32_SFLOAT),
                motion: img(mi, mf),
                render: (v.render.0.min(sw), v.render.1.min(sh)),
                jitter: v.jitter,
                mv_scale: v.mv_scale,
                dt_ms: dt,
                reset: v.reset || reset,
                near: v.near,
                far: v.far,
                fov_y: v.fov_y,
                pos: v.pos,
                up: v.up,
                right: v.right,
                fwd: v.fwd,
            })
        }
        _ => None,
    };
    if let Some(f) = &frame
        && x.generation.as_ref().is_some_and(|g| f.render.0 > g.max_render.0 || f.render.1 > g.max_render.1)
    {
        // (The pictures' slots grew since the context was made: made again for them.)
        if let Some(g) = x.generation.take() {
            for m in lib.end_generation(g, &x.sc) {
                crate::warn!("native framegen: FSR frame generation's context not ended cleanly: {m}");
            }
        }
        x.enabled = false;
        match lib.make_generation(extent, (sw.max(1), sh.max(1)), format, x.sc.hdr) {
            Ok(g) => {
                crate::info!("native framegen: FSR frame generation's context made again for renders up to {sw}x{sh}");
                x.generation = Some(g);
            }
            Err(e) => crate::warn!("native framegen: FSR frame generation's context not made again: {e}"),
        }
        ffx_messages();
    }
    let Some(g) = x.generation.as_ref() else { return };
    let on = frame.is_some();
    if on != x.enabled {
        x.enabled = on;
        if say() {
            crate::info!("native framegen: FSR frame generation {} at frame {} ({})", if on { "generating" } else { "not generating" }, p.flip, if on { "its inputs there" } else { x.why_not });
        }
    }
    match &frame {
        Some(f) if f.reset => x.resets += 1,
        Some(_) => x.with += 1,
        None => x.without += 1,
    }
    let r = lib.frame(g, &x.sc, cmd, p.flip, frame.as_ref(), hudless.as_ref(), rect);
    ffx_messages();
    if let Err(e) = r
        && say()
    {
        crate::warn!("native framegen: {e}");
    }
}

/// FSR frame generation's state each 600 presents while it is on: the presents below AMD's
/// swapchain since the last time, its own count, the pictures generated from.
fn own_ffx_note(o: &Own, f: u64) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let Some(x) = o.ffx.as_ref() else { return };
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 600 != 120 {
        return;
    }
    if let Some(m) = below_summary() {
        crate::info!("native framegen: {m}");
    }
    super::framegen::below_notes();
    crate::info!(
        "native framegen: FSR frame generation at frame {f}: {} presents by AMD's swapchain so far, {} pictures generated from, {} as resets, {} without (the last: {}), generating {}",
        x.sc.presents().map_or_else(|| "?".to_string(), |n| n.to_string()),
        x.with,
        x.resets,
        x.without,
        x.why_not,
        if x.enabled { "now" } else { "not now" }
    );
}

/// The presenter's times for each picture, in microseconds: its wait for its frame's fence, its
/// acquire (the driver's, Streamline's or AMD's), its recording and submission, its present (with
/// what frame generation does inside it); summed up in the log every 600 pictures.
static OWN_TIMES: Mutex<Vec<[u32; 4]>> = Mutex::new(Vec::new());

fn own_times(t: [u32; 4]) {
    let cols: Vec<Vec<u32>> = {
        let mut v = OWN_TIMES.lock();
        v.push(t);
        if v.len() < 600 {
            return;
        }
        let c = (0..4).map(|i| v.iter().map(|x| x[i]).collect()).collect();
        v.clear();
        c
    };
    let names = ["its frame's fence", "its acquire", "its recording and submission", "its present"];
    let said: Vec<String> = names
        .iter()
        .zip(cols)
        .map(|(name, mut c)| {
            c.sort_unstable();
            let n = c.len();
            format!("{name} p50 {:.2} p99 {:.2}", c[n / 2] as f64 / 1000.0, c[n * 99 / 100] as f64 / 1000.0)
        })
        .collect();
    crate::info!("native present: the presenter's last 600 pictures, ms: {}", said.join(", "));
}

/// The FSR API's messages for the log.
fn ffx_messages() {
    for m in ::native::upscale::fsrfg::take_messages() {
        crate::info!("native framegen: FSR says {m}");
    }
}

/// FSR frame generation's slots let go (it was turned off: the executor closes them).
pub fn detach_fgx() {
    if let Some(o) = OWN.lock().as_mut() {
        o.fgx_slots = None;
    }
}

/// FSR frame generation's slots beside the pictures' slots (the executor's images,
/// `share_open_fgx`): each picture's depth (32-bit floats) and motion vectors (`format`), read
/// by slot as the pictures are.
pub fn attach_fgx(depth: Vec<vk::Image>, motion: Vec<vk::Image>, format: vk::Format) {
    if let Some(o) = OWN.lock().as_mut() {
        crate::info!("native present: FSR frame generation's slots attached ({} depths, {} motion vectors in {format:?})", depth.len(), motion.len());
        o.fgx_slots = Some((depth, motion, format));
        if let Some(x) = o.ffx.as_mut() {
            x.last = None;
        }
    }
}

fn own_barrier(d: &ash::Device, cmd: vk::CommandBuffer, img: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout) {
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
    unsafe { d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]) };
}

/// A linear blit of rectangle `s` (x, y, width, height) of `src` to rectangle `d` of `dst` (in
/// TRANSFER_DST_OPTIMAL).
fn own_blit(d: &ash::Device, cmd: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, s: (u32, u32, u32, u32), dst: vk::Image, r: (u32, u32, u32, u32)) {
    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let corners = |(x, y, w, h): (u32, u32, u32, u32)| [vk::Offset3D { x: x as i32, y: y as i32, z: 0 }, vk::Offset3D { x: (x + w) as i32, y: (y + h) as i32, z: 1 }];
    let region = vk::ImageBlit { src_subresource: layers, src_offsets: corners(s), dst_subresource: layers, dst_offsets: corners(r) };
    unsafe { d.cmd_blit_image(cmd, src, src_layout, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR) };
}

/// The halving chain `set`'s image `level` at `w`x`h`: the picture's format where it can be
/// blitted to and from, else 10:10:10:2. Made or made again on demand, after the presenter's
/// other frame in flight (`current` is the one being recorded).
unsafe fn own_half(o: &mut Own, current: usize, set: usize, level: usize, format: vk::Format, w: u32, h: u32) -> Result<vk::Image, String> {
    let blittable = |f: vk::Format| {
        let props = unsafe { o.instance.get_physical_device_format_properties(o.pdev, f) };
        props.optimal_tiling_features.contains(vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    };
    let format = if blittable(format) { format } else { vk::Format::A2B10G10R10_UNORM_PACK32 };
    if let Some(x) = o.halves[set].get(level) {
        if (x.format, x.width, x.height) == (format, w, h) {
            return Ok(x.image);
        }
    }
    unsafe {
        let others: Vec<vk::Fence> = o.fences.iter().enumerate().filter(|&(i, _)| i != current).map(|(_, &f)| f).collect();
        if !others.is_empty() {
            o.device.wait_for_fences(&others, true, u64::MAX).ok();
        }
        for old in o.halves[set].drain(level..) {
            o.device.destroy_image(old.image, None);
            o.device.free_memory(old.memory, None);
        }
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let image = o.device.create_image(&ici, None).map_err(|e| e.to_string())?;
        let req = o.device.get_image_memory_requirements(image);
        let mt = (0..o.mem.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && o.mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
        let Some(mt) = mt else {
            o.device.destroy_image(image, None);
            return Err("no device-local memory type".into());
        };
        let memory = match o.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) {
            Ok(m) => m,
            Err(e) => {
                o.device.destroy_image(image, None);
                return Err(e.to_string());
            }
        };
        if let Err(e) = o.device.bind_image_memory(image, memory, 0) {
            o.device.destroy_image(image, None);
            o.device.free_memory(memory, None);
            return Err(e.to_string());
        }
        o.halves[set].push(OwnHalf { image, memory, format, width: w, height: h });
        Ok(image)
    }
}

/// Brings `src` (`sw`x`sh` of `format` in `src_layout`) to rectangle `r` of `dst` (in
/// TRANSFER_DST_OPTIMAL) the way the window's picture is brought there: halvings while it is
/// more than twice the rectangle's size (chain `set`'s images), then one linear blit. The
/// halvings made and the last blit's source size.
unsafe fn own_chain(o: &mut Own, cmd: vk::CommandBuffer, current: usize, set: usize, src: vk::Image, src_layout: vk::ImageLayout, (sw, sh): (u32, u32), format: vk::Format, dst: vk::Image, r: (u32, u32, u32, u32)) -> (usize, u32, u32) {
    let d = o.device.clone();
    let (_, _, rw, rh) = r;
    let (mut from, mut from_layout, mut fw, mut fh) = (src, src_layout, sw, sh);
    let mut level = 0;
    while fw > 2 * rw || fh > 2 * rh {
        let (hw, hh) = (fw.div_ceil(2), fh.div_ceil(2));
        let half = match unsafe { own_half(o, current, set, level, format, hw, hh) } {
            Ok(h) => h,
            Err(e) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("native present: no {hw}x{hh} halving image ({e}): one blit"));
                break;
            }
        };
        own_barrier(&d, cmd, half, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        own_blit(&d, cmd, from, from_layout, (0, 0, fw, fh), half, (0, 0, hw, hh));
        own_barrier(&d, cmd, half, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        (from, from_layout, fw, fh) = (half, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, hw, hh);
        level += 1;
    }
    own_blit(&d, cmd, from, from_layout, (0, 0, fw, fh), dst, r);
    (level, fw, fh)
}

/// Frame generation's inputs at the window's size (`own_fg_inputs`): the HUD-less picture in the
/// swapchain's format and the UI alpha in the slots' UI format, each with a view for Streamline.
struct FgBack {
    hudless: (vk::Image, vk::DeviceMemory, vk::ImageView),
    ui: (vk::Image, vk::DeviceMemory, vk::ImageView),
    size: (u32, u32),
    formats: (vk::Format, vk::Format),
}

fn own_fg_back_free(d: &ash::Device, b: FgBack) {
    unsafe {
        for (i, m, v) in [b.hudless, b.ui] {
            d.destroy_image_view(v, None);
            d.destroy_image(i, None);
            d.free_memory(m, None);
        }
    }
}

/// An image of the presenter's at `w`x`h` in `format` (copied and blitted to, sampled), in its
/// own device-local memory, with a view of it.
unsafe fn own_image(o: &Own, format: vk::Format, size: (u32, u32)) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    unsafe { own_image_for(o, format, size, vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED) }
}

/// `own_image`'s with `usage`.
unsafe fn own_image_for(o: &Own, format: vk::Format, (w, h): (u32, u32), usage: vk::ImageUsageFlags) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let d = &o.device;
    unsafe {
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        let image = d.create_image(&ici, None).map_err(|e| format!("a {w}x{h} {format:?} image: {e}"))?;
        let req = d.get_image_memory_requirements(image);
        let mt = (0..o.mem.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && o.mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
        let memory = match mt.ok_or_else(|| "no device-local memory type".to_string()).and_then(|mt| d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None).map_err(|e| e.to_string())) {
            Ok(m) => m,
            Err(e) => {
                d.destroy_image(image, None);
                return Err(e);
            }
        };
        if let Err(e) = d.bind_image_memory(image, memory, 0) {
            d.destroy_image(image, None);
            d.free_memory(memory, None);
            return Err(e.to_string());
        }
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let vci = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range);
        match d.create_image_view(&vci, None) {
            Ok(v) => Ok((image, memory, v)),
            Err(e) => {
                d.destroy_image(image, None);
                d.free_memory(memory, None);
                Err(format!("a view of a {format:?} image: {e}"))
            }
        }
    }
}

/// Frame generation's inputs at the window's size made, or made again at a change of the
/// window's size or the formats (after the presenter's other frame in flight, `current` being
/// recorded).
unsafe fn own_fg_back(o: &mut Own, current: usize, ui_format: vk::Format) -> Result<(), String> {
    let size = (o.extent.width, o.extent.height);
    let formats = (o.format, ui_format);
    if o.fg_back.as_ref().is_some_and(|b| b.size == size && b.formats == formats) {
        return Ok(());
    }
    unsafe {
        let others: Vec<vk::Fence> = o.fences.iter().enumerate().filter(|&(i, _)| i != current).map(|(_, &f)| f).collect();
        if !others.is_empty() {
            o.device.wait_for_fences(&others, true, u64::MAX).ok();
        }
        if let Some(b) = o.fg_back.take() {
            own_fg_back_free(&o.device, b);
        }
        let hudless = own_image(o, formats.0, size)?;
        let ui = match own_image(o, formats.1, size) {
            Ok(x) => x,
            Err(e) => {
                o.device.destroy_image_view(hudless.2, None);
                o.device.destroy_image(hudless.0, None);
                o.device.free_memory(hudless.1, None);
                return Err(e);
            }
        };
        o.fg_back = Some(FgBack { hudless, ui, size, formats });
    }
    crate::info!("native present: frame generation's inputs at the window's size made: {}x{}, the HUD-less picture in {:?}, the UI alpha in {:?}", size.0, size.1, formats.0, formats.1);
    Ok(())
}

/// Frame generation's HUD-less picture and UI alpha at the window's size, made the way the
/// picture is (`own_chain` from the slots beside its slot `slot`, the same rectangle `r` of
/// the window), left in GENERAL for Streamline's tags. A picture without them (`has` false: the
/// output pass not drawn as known, menus, loading screens) gives its own copy (the picture
/// already in `dst`, in TRANSFER_DST_OPTIMAL) and no UI. `fgshow` puts one in `dst`.
unsafe fn own_fg_inputs(o: &mut Own, cmd: vk::CommandBuffer, current: usize, slot: usize, has: bool, dst: vk::Image, (sw, sh, sf): (u32, u32, vk::Format), r: (u32, u32, u32, u32)) -> Option<(::native::upscale::Img, ::native::upscale::Img)> {
    let ui_format = o.fg_slots.as_ref().map_or(vk::Format::R16_SFLOAT, |s| s.2);
    if let Err(e) = unsafe { own_fg_back(o, current, ui_format) } {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::warn!("native present: frame generation's inputs at the window's size not made: {e}");
        }
        return None;
    }
    let (hl, hl_view, ui, ui_view, (ew, eh), hl_format) = {
        let b = o.fg_back.as_ref().expect("made");
        (b.hudless.0, b.hudless.2, b.ui.0, b.ui.2, b.size, b.formats.0)
    };
    let from = o.fg_slots.as_ref().filter(|_| has).and_then(|s| Some((*s.0.get(slot)?, *s.1.get(slot)?)));
    // (Pictures in a row without the HUD-less picture: said after 3600, a minute at 60, as frame
    // generation then moves the HUD with the scene; menus and loads go without it for a while.)
    {
        static WITHOUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if from.is_some() {
            WITHOUT.store(0, std::sync::atomic::Ordering::Relaxed);
        } else if WITHOUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == 3600 && SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::warn!("native present: 3600 pictures in a row without frame generation's HUD-less picture ({}): its generated frames take the HUD as part of the scene (the output pass's program not known?)", if o.fg_slots.is_none() { "the executor made none" } else { "none for these pictures" });
        }
    }
    let d = o.device.clone();
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let full = (0, 0, ew, eh);
    unsafe {
        own_barrier(&d, cmd, hl, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        own_barrier(&d, cmd, ui, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        d.cmd_clear_color_image(cmd, ui, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0; 4] }, &[range]);
        match from {
            Some((hs, us)) => {
                if r != full {
                    d.cmd_clear_color_image(cmd, hl, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &[range]);
                }
                own_barrier(&d, cmd, hl, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                own_barrier(&d, cmd, ui, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                own_chain(o, cmd, current, 0, hs, vk::ImageLayout::GENERAL, (sw, sh), sf, hl, r);
                own_chain(o, cmd, current, 1, us, vk::ImageLayout::GENERAL, (sw, sh), ui_format, ui, r);
            }
            None => {
                let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
                let copy = vk::ImageCopy { src_subresource: layers, src_offset: vk::Offset3D::default(), dst_subresource: layers, dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: ew, height: eh, depth: 1 } };
                own_barrier(&d, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                d.cmd_copy_image(cmd, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, hl, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
                own_barrier(&d, cmd, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            }
        }
        own_barrier(&d, cmd, hl, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
        own_barrier(&d, cmd, ui, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
        match super::framegen::show_inputs() {
            1 => own_blit(&d, cmd, hl, vk::ImageLayout::GENERAL, full, dst, full),
            2 => own_blit(&d, cmd, ui, vk::ImageLayout::GENERAL, full, dst, full),
            _ => {}
        }
    }
    let img = |image, view, format| ::native::upscale::Img { image, view, format, width: ew, height: eh, levels: 1 };
    Some((img(hl, hl_view, hl_format), img(ui, ui_view, ui_format)))
}

/// Frame generation's slots beside the pictures' slots (the executor's images, `share_open_fg`):
/// the HUD-less pictures' and the UI alpha's (`ui_format`), read by slot as the pictures' are.
pub fn attach_fg(hudless: Vec<vk::Image>, ui: Vec<vk::Image>, ui_format: vk::Format) {
    if let Some(o) = OWN.lock().as_mut() {
        crate::info!("native present: frame generation's slots attached ({} HUD-less pictures, {} UI alphas in {ui_format:?})", hudless.len(), ui.len());
        o.fg_slots = Some((hudless, ui, ui_format));
    }
}

/// Shows a shared picture through the own presenter (`show`); one it could not present (its
/// swapchain made again: the window resized, minimized) comes back for `requeue`.
fn own_show(p: Picture, hdr: bool) -> Option<Picture> {
    use crate::gpu::vk::window;
    use std::sync::atomic::Ordering::{AcqRel, Relaxed, SeqCst};
    let Pixels::Slot { slot, n, ready } = p.px else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::warn!("native present: a picture through host memory: the own presenter shows only its slots' pictures (not shown)"));
        return None;
    };
    let mut g = OWN.lock();
    let Some(o) = g.as_mut() else {
        STALE_UPTO.fetch_max(n, AcqRel);
        return None;
    };
    if n < o.from_n || slot >= o.slots.len() || (p.width, p.height) != (o.slot.0, o.slot.1) {
        // (Of slots since closed.)
        STALE_UPTO.fetch_max(n, AcqRel);
        return None;
    }
    // (HDR10 output: the title's pictures turned HDR10 or back (the PC setting HDR and Windows'
    // HDR on the window's monitor), the swapchain made again in that colour space below where
    // the surface offers HDR10; without it the values are shown as SDR ones, said once.)
    o.want_hdr = hdr;
    if hdr && !HDR10_OK.load(Relaxed) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::warn!("native present: the title's frames are HDR10 and the window's surface offers no HDR10 format: shown as SDR values"));
    }
    if window::exclusive_wanted().is_some() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::warn!("native present: exclusive fullscreen asked for: the own presenter shows the window borderless (not yet)"));
    }
    if o.shared {
        // (On the executor's queue the submission below must not wait for one of its later
        // submissions: the picture's copy done first, waited for here.)
        let (sems, vals) = ([o.timeline], [ready]);
        let r = unsafe { o.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 2_000_000_000) };
        if r.is_err() {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Relaxed) < 8 {
                crate::warn!("native present: picture {n}'s copy not done after 2 s ({r:?}): put back");
            }
            return Some(p);
        }
    }
    unsafe {
        let resized = window::RESIZED.swap(false, SeqCst);
        let hdr_change = o.want_hdr != o.hdr && (o.hdr || HDR10_OK.load(Relaxed)) && (o.swapchain != vk::SwapchainKHR::null() || o.ffx.is_some());
        if hdr_change {
            crate::info!("native present: the title's pictures are {}: the swapchain made again", if o.want_hdr { "HDR10" } else { "SDR" });
        }
        // (Exclusive fullscreen wanted or given back: the window's mode, its monitor, the window
        // in the background or back.)
        let fse_change = o.ffx.is_none() && o.swapchain != vk::SwapchainKHR::null() && own_exclusive_target(o) != o.exclusive_asked;
        if fse_change {
            crate::info!("native present: exclusive fullscreen {}: the swapchain made again", if own_exclusive_target(o).is_some() { "wanted" } else { "given back" });
        }
        if resized || hdr_change || fse_change {
            // (With FSR frame generation on, AMD's swapchain and context made again.)
            let ffx = o.ffx.is_some();
            let r = if ffx { own_ffx_remake(o) } else { own_swapchain(o) };
            if let Err(e) = r {
                crate::debug!("native present: swapchain made again: {e}");
                if ffx && o.ffx.is_none() && e != MINIMIZED {
                    super::fsrfg::refused(true, &e);
                }
                return Some(p);
            }
        }
        // (Frame generation turned on or off, NVIDIA's order for it: the presenter's frames done,
        // its swapchain destroyed, DLSS-G loaded or unloaded, the swapchain made again, frame
        // generation's own while it is loaded. FSR's turned off before and on after, so the two
        // never hold the window at once: AMD's order, `own_ffx_switch`.)
        let ffx_due = super::fsrfg::switch_due();
        if ffx_due == Some(false)
            && let Err(e) = own_ffx_switch(o, false)
            && e != MINIMIZED
        {
            super::fsrfg::refused(false, &e);
        }
        if let Some(want) = super::framegen::switch_due() {
            if let Err(e) = own_fg_switch(o, want) {
                super::framegen::refused(want, &e);
                if o.swapchain == vk::SwapchainKHR::null() {
                    return Some(p);
                }
            }
        }
        if ffx_due == Some(true)
            && let Err(e) = own_ffx_switch(o, true)
            && e != MINIMIZED
        {
            super::fsrfg::refused(true, &e);
        }
        // (No swapchain after a switch that could not make one, the window minimized meanwhile:
        // made here once it can be.)
        if o.swapchain == vk::SwapchainKHR::null() {
            if let Err(e) = own_swapchain(o) {
                crate::debug!("native present: swapchain made again: {e}");
                return Some(p);
            }
        }
        let f = o.frame % OWN_FRAMES;
        o.frame += 1;
        let d = o.device.clone();
        // (The hitch census, NATIVE-DESIGN.md 9 step 1: the presenter's waits.)
        let tw = std::time::Instant::now();
        d.wait_for_fences(&[o.fences[f]], true, u64::MAX).ok();
        crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Present, tw, || "its frame's fence (the presenter's copy before)".to_string());
        let t_fence = tw.elapsed();
        // (The burst's frame captured in this frame in flight before: read now.)
        own_cap_read(o, f);
        let tw = std::time::Instant::now();
        // (On the executor's queue the image is taken with a fence, waited for here: the queue's
        // submission below waits for nothing of the window system's.)
        let (acq_sem, acq_fence) = if o.shared { (vk::Semaphore::null(), o.acq_fence) } else { (o.acquire[f], vk::Fence::null()) };
        let acquired = match o.ffx.as_ref() {
            Some(x) => own_ffx_acquire(&d, x, acq_sem, acq_fence),
            None => o.swapchain_d.acquire_next_image(o.swapchain, u64::MAX, acq_sem, acq_fence),
        };
        let idx = match acquired {
            Ok((i, _)) if o.shared => {
                d.wait_for_fences(&[o.acq_fence], true, u64::MAX).ok();
                d.reset_fences(&[o.acq_fence]).ok();
                i
            }
            Ok((i, _)) => i,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                window::RESIZED.store(true, SeqCst);
                return Some(p);
            }
            Err(e) => {
                own_refused(o, "acquire", e);
                return Some(p);
            }
        };
        crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Present, tw, || "a swapchain image".to_string());
        let t_acquire = tw.elapsed();
        let t_rec = std::time::Instant::now();
        d.reset_fences(&[o.fences[f]]).ok();
        let cmd = o.cmds[f];
        d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
        let dst = o.images[idx as usize];
        own_barrier(&d, cmd, dst, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let (sw, sh, sf) = o.slot;
        let (ew, eh) = (o.extent.width, o.extent.height);
        let (rx, ry, rw, rh) = crate::gpu::vk::present::fit(sw, sh, ew, eh);
        if (rw, rh) != (ew, eh) {
            let black = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            d.cmd_clear_color_image(cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &black, &[range]);
            own_barrier(&d, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        }
        // (The slot in GENERAL, as the executor's copy left it; its writes visible through the
        // submission's wait on the executor's timeline. Halvings while the picture is more than
        // twice the window's size.)
        // (Sharpening, the PC setting: the picture blitted at the window's size into the pass's
        // image, sharpened there and blitted into the window's.)
        let amount = f32::from_bits(crate::gpu::vk::sharpen::AMOUNT.load(Relaxed));
        let sharp = amount > 0.0 && amount.is_finite() && match own_sharp_ready(o, f, (rw, rh)) {
            Ok(()) => true,
            Err(e) => {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, Relaxed) < 4 {
                    crate::warn!("native present: no sharpening ({e})");
                }
                false
            }
        };
        // Acquire and any retry happen before choosing the image. Serialize
        // source selection through submission with a possible late snapshot.
        use ::native::exec::PictureSource;
        let mut loan = p.lease.as_ref().map(|l| l.lock().unwrap_or_else(|e| e.into_inner()));
        let (source, ready) = match loan.as_deref() {
            Some(PictureSource::Target(image)) => (*image, ready),
            Some(PictureSource::Snapshot(value)) => (o.slots[slot], *value),
            Some(PictureSource::Submitted(..)) => unreachable!("a submitted picture cannot be requeued"),
            None => (o.slots[slot], ready),
        };
        let (level, fw, fh) = match own_sharp_target(o).filter(|_| sharp) {
            Some(target) => {
                own_barrier(&d, cmd, target, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                let r = own_chain(o, cmd, f, 0, source, vk::ImageLayout::GENERAL, (sw, sh), sf, target, (0, 0, rw, rh));
                own_sharp_run(o, cmd, amount, dst, (rx, ry, rw, rh));
                r
            }
            None => own_chain(o, cmd, f, 0, source, vk::ImageLayout::GENERAL, (sw, sh), sf, dst, (rx, ry, rw, rh)),
        };
        // (Frame generation's HUD-less picture and UI alpha of this picture at the window's
        // size, made the same way, tagged for its frame here: Streamline copies them in this
        // command buffer, NATIVE-UPSCALERS.md, DLSS-G.)
        let fg_in = if super::framegen::inputs_wanted() { own_fg_inputs(o, cmd, f, slot, p.fg, dst, (sw, sh, sf), (rx, ry, rw, rh)) } else { None };
        let fg_formats = match fg_in {
            Some((hl, ui)) if super::framegen::loaded() => match super::framegen::tag_inputs(cmd, p.flip, hl, ui) {
                Ok(()) => Some((hl.format, ui.format)),
                Err(e) => {
                    super::framegen::tag_failed(p.flip as u32, &e);
                    None
                }
            },
            _ => None,
        };
        // (FSR frame generation: this picture's configure and prepare, the prepare recorded here
        // before the present that generates; generation off where pictures have no inputs:
        // menus, loading screens, videos.)
        if o.ffx.is_some() {
            own_ffx_frame(o, cmd, &p, slot, fg_in.map(|x| x.0), (rx, ry, rw, rh));
        }
        // (The system text box, then the performance overlay, over the picture: in what reaches
        // the screen and its bursts.)
        own_text(o, cmd, f, dst, (rx, ry, rw, rh));
        own_perf(o, cmd, f, dst, (rx, ry, rw, rh));
        // (The picture handed to the present in the layout its swapchain takes: AMD's replacement
        // images in SHADER_READ_ONLY_OPTIMAL, as its swapchain samples them and moves them
        // between its queues in that layout, never out of PRESENT_SRC_KHR; NATIVE-UPSCALERS.md.)
        let shown = if o.ffx.is_some() { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL } else { vk::ImageLayout::PRESENT_SRC_KHR };
        // (A burst's frame: the window's picture as it is presented, blitted small and copied
        // to this frame's host buffer, `request_burst`.)
        if o.readable && own_burst_frame(o, f, rw, rh, sw, sh, n, p.flip).is_some() {
            let cap = o.cap.as_ref().expect("made by own_burst_frame");
            let (cw, ch) = (cap.width, cap.height);
            own_barrier(&d, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            own_barrier(&d, cmd, cap.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            if cw > rw {
                // (Wider than the window's picture: from the picture itself, its slot in GENERAL.)
                own_blit(&d, cmd, source, vk::ImageLayout::GENERAL, (0, 0, sw, sh), cap.image, (0, 0, cw, ch));
            } else {
                own_blit(&d, cmd, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (rx, ry, rw, rh), cap.image, (0, 0, cw, ch));
            }
            own_barrier(&d, cmd, cap.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
            let region = vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width: cw, height: ch, depth: 1 });
            d.cmd_copy_image_to_buffer(cmd, cap.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, cap.bufs[f].0, &[region]);
            let hb = vk::BufferMemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).buffer(cap.bufs[f].0).offset(0).size(vk::WHOLE_SIZE);
            d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[], &[hb], &[]);
            own_barrier(&d, cmd, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, shown);
        } else {
            own_barrier(&d, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, shown);
        }
        d.end_command_buffer(cmd).ok();
        if o.logged != (sw, sh, ew, eh) {
            o.logged = (sw, sh, ew, eh);
            crate::info!("native present: {sw}x{sh} picture into a {ew}x{eh} window at {rw}x{rh}+{rx}+{ry}: {level} halving(s), then {fw}x{fh} -> {rw}x{rh}");
        }
        let done = o.done[idx as usize];
        let mut waits = vec![vk::SemaphoreSubmitInfo::default().semaphore(o.timeline).value(ready).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        if !o.shared {
            waits.push(vk::SemaphoreSubmitInfo::default().semaphore(o.acquire[f]).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        let mut signals = vec![vk::SemaphoreSubmitInfo::default().semaphore(done).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        if n > o.signalled {
            signals.push(vk::SemaphoreSubmitInfo::default().semaphore(o.consumed).value(n).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
            o.signalled = n;
        }
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let si = vk::SubmitInfo2::default().wait_semaphore_infos(&waits).command_buffer_infos(&cbs).signal_semaphore_infos(&signals);
        let r = {
            let _q = o.shared.then(::native::gpu::queue_lock);
            d.queue_submit2(o.queue, &[si], o.fences[f])
        };
        if let Err(e) = r {
            crate::error!("native present: submit: {e}");
            return None;
        }
        if let Some(state @ PictureSource::Target(_)) = loan.as_deref_mut() {
            *state = PictureSource::Submitted(o.consumed, n);
        }
        drop(loan);
        let scs = [o.swapchain];
        let idxs = [idx];
        let ws = [done];
        let pi = vk::PresentInfoKHR::default().wait_semaphores(&ws).swapchains(&scs).image_indices(&idxs);
        super::upscale::before_present();
        super::framegen::options_for(p.flip, (o.extent.width, o.extent.height), o.format, o.images.len() as u32, fg_formats);
        super::framegen::before_present(p.flip);
        BELOW_FRAME.store(p.flip, std::sync::atomic::Ordering::Relaxed);
        BELOW_SUB.store(0, std::sync::atomic::Ordering::Relaxed);
        let t_recorded = t_rec.elapsed();
        let t_present = std::time::Instant::now();
        let r = match o.ffx.as_ref() {
            // (AMD's present: its submissions on the presenter's queue take the queue's lock
            // themselves where it is the executor's, `fsrfg::game_submit`: not held here.)
            Some(x) => match (x.sc.present)(o.queue, &pi) {
                vk::Result::SUCCESS => Ok(false),
                vk::Result::SUBOPTIMAL_KHR => Ok(true),
                e => Err(e),
            },
            None => {
                let _q = o.shared.then(::native::gpu::queue_lock);
                o.swapchain_d.queue_present(o.queue, &pi)
            }
        };
        // (`DS_SIM_PRESENT_LOST`: a present made all the same, said refused.)
        let r = if r.is_ok() && own_sim_lost(o.frame as u64) { Err(vk::Result::ERROR_DEVICE_LOST) } else { r };
        super::framegen::after_present(p.flip);
        let us = |d: std::time::Duration| d.as_micros().min(u32::MAX as u128) as u32;
        own_times([us(t_fence), us(t_acquire), us(t_recorded), us(t_present.elapsed())]);
        super::framegen::state_note(p.flip);
        own_ffx_note(o, p.flip);
        match r {
            Ok(false) => {
                super::upscale::note_present();
                own_shown(o);
            }
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                super::upscale::note_present();
                if r.is_ok() {
                    own_shown(o);
                }
                window::RESIZED.store(true, SeqCst);
            }
            Err(e) => own_refused(o, "present", e),
        }
    }
    None
}
