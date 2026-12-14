//! Swapchain presentation: blits a rendered image (or uploaded pixels) to the window.
//!
//! The frame keeps its aspect (centred, black bars where the window's aspect
//! differs by 1% or more). A frame more than twice the window's size is first
//! halved by 2:1 linear blits (2x2 box filters) until the last blit reduces by
//! at most 2:1: a single linear blit samples 2x2 texels per pixel, so beyond
//! 2:1 it skips texels (a 3840x2160 frame in a 1280x720 window was point
//! sampled: aliased HUD text and edges).

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::present::validation::{self, WindowEvent, WindowResult};
use crate::gpu::native_frame::worker::output_settings::Backend;
use super::{ctx, window};
use ash::vk;
use parking_lot::Mutex;

// Device memory of this file's images (and the frame watch's and the sharpening pass's): the shared image placer in a native boot.
#[path = "imgmem.rs"]
pub(crate) mod imgmem;
use imgmem::ImgMem;

const FRAMES: usize = 2;

/// The native frame worker times `present`'s acquire and queue present (off otherwise: no clock reads).
pub(crate) static TIMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_US: [std::sync::atomic::AtomicU32; 2] = [std::sync::atomic::AtomicU32::new(0), std::sync::atomic::AtomicU32::new(0)];

/// (acquire, queue present) microseconds of the last `present` while `TIMED`.
pub(crate) fn last_times() -> (u32, u32) {
    (LAST_US[0].load(std::sync::atomic::Ordering::Relaxed), LAST_US[1].load(std::sync::atomic::Ordering::Relaxed))
}

fn note_time(slot: usize, t: Option<std::time::Instant>) {
    if let Some(t) = t {
        LAST_US[slot].store(t.elapsed().as_micros().min(u32::MAX as u128) as u32, std::sync::atomic::Ordering::Relaxed);
    }
}

/// An intermediate image of the halving chain.
struct Half {
    image: vk::Image,
    mem: ImgMem,
    format: vk::Format,
    width: u32,
    height: u32,
}

type WindowReadback = (vk::Buffer, vk::DeviceMemory, *mut u8, u32, u32);

unsafe fn free_window_readback(c: &super::Ctx, (buf, mem, ..): WindowReadback) {
    unsafe {
        c.device.destroy_buffer(buf, None);
        c.device.unmap_memory(mem);
        c.device.free_memory(mem, None);
    }
}

struct Presenter {
    backend: Backend,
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
    staging: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
    upload: Option<(vk::Image, ImgMem, u32, u32)>,
    /// The halving chain's images, largest first.
    halves: Vec<Half>,
    /// The last (frame size, window size) logged.
    logged: (u32, u32, u32, u32),
    /// The PC settings' sharpening pass (made on first use; `sharpen_failed` after an error).
    sharpen: Option<super::sharpen::Sharpen>,
    sharpen_failed: bool,
    /// The swapchain holds exclusive fullscreen (VK_EXT_full_screen_exclusive, application
    /// controlled), on this monitor.
    exclusive: Option<isize>,
    /// The swapchain is HDR10 (ST 2084 PQ, BT.2020): the title's display buffers hold HDR.
    hdr: bool,
    /// The swapchain colour space the frames shown need (the next swapchain's): `SRGB_NONLINEAR`, the title's HDR (`HDR10_ST2084_EXT`)
    /// or a linear float word (`EXTENDED_SRGB_LINEAR_EXT`). Where the surface offers no format for it the swapchain is SDR.
    want: vk::ColorSpaceKHR,
    /// The swapchain is `EXTENDED_SRGB_LINEAR_EXT` (linear float): the overlays' boxes are sRGB-format images, which a blit decodes to
    /// linear.
    scrgb: bool,
    /// The live present's output pass (`output`), made on first use; `output_failed` after an error.
    output: Option<super::output::OutputPass>,
    output_failed: bool,
    /// The frame watch (`framewatch`: one-frame flashes), made on first use.
    watch: Option<super::framewatch::Watch>,
    watch_failed: bool,
    /// The system text box drawn over the frame (`crate::textbox`), made on first use.
    text_box: Option<TextBox>,
    /// The performance overlay's picture (`crate::perfhud`), made on first use.
    perf_box: Option<TextBox>,
    /// The shader notice's picture (`crate::perfhud::shader_picture`), made on first use.
    shader_box: Option<TextBox>,
    /// The test menu's copy notice (`crate::testmenu::notice_picture`), made on first use.
    menu_box: Option<TextBox>,
    /// The test menu's window, its tooltip (a fixed image) and the layout last drawn
    /// (`crate::menubox`), made on first use.
    menu_panel: Option<TextBox>,
    menu_float: Option<TextBox>,
    menu_layout: Option<(u64, std::sync::Arc<crate::menubox::Layout>)>,
    /// The last present's id on this swapchain (`DS_PRESENT_STATS=1`: `waiter`).
    present_id: u64,
    window_readback: [Option<WindowReadback>; FRAMES],
    recording_failed: bool,
}

struct PresentWait {
    generation: u64,
    swapchain: u64,
    id: u64,
    queued_at: std::time::Instant,
    evidence: Option<WindowEvent>,
}

/// On-screen frame times (`DS_PRESENT_STATS=1`): each present's id goes to a thread that waits
/// until it is shown and counts how many of the display's refreshes each frame stayed. The
/// swapchain is not destroyed while it waits (`PW_LOCK`, and `PW_GEN` drops older waits).
static PW_LOCK: Mutex<()> = Mutex::new(());
static PW_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PW_TX: Mutex<Option<std::sync::mpsc::SyncSender<PresentWait>>> = Mutex::new(None);
/// Frames by refreshes shown (1 to 7, 8 and more), all intervals and those over 25 ms.
static PW_STATS: Mutex<([u64; 9], u64, u64)> = Mutex::new(([0; 9], 0, 0));
/// The time from a present's call to its present wait's return (when the display showed it),
/// in quarter milliseconds up to 64 ms (the last bucket: more).
static PW_LATENCY: Mutex<[u64; 257]> = Mutex::new([0; 257]);

fn present_waiter(rx: std::sync::mpsc::Receiver<PresentWait>) {
    crate::log::set_thread_name("present-wait");
    let c = ctx();
    let pw = ash::khr::present_wait::Device::new(&c.instance, &c.device);
    let mut prev: Option<std::time::Instant> = None;
    let mut missed = 0u32;
    while let Ok(mut wait) = rx.recv() {
        // Statistics may skip intermediate samples. A validation wait keeps its own ID.
        if !validation::ENABLED {
            while let Ok(newest) = rx.try_recv() {
                wait = newest;
                prev = None;
            }
        }
        let PresentWait { generation, swapchain, id, queued_at, evidence } = wait;
        let start = std::time::Instant::now();
        let confirmed = loop {
            let g = PW_LOCK.lock();
            if PW_GEN.load(std::sync::atomic::Ordering::Relaxed) != generation {
                prev = None;
                break false;
            }
            use ash::vk::Handle;
            let r = unsafe { pw.wait_for_present(vk::SwapchainKHR::from_raw(swapchain), id, 20_000_000).map_err(vk_lost("vkWaitForPresent")) };
            drop(g);
            match r {
                Ok(()) => {
                    let now = std::time::Instant::now();
                    let q = (now.saturating_duration_since(queued_at).as_secs_f64() * 4000.0) as usize;
                    PW_LATENCY.lock()[q.min(256)] += 1;
                    if let Some(p) = prev {
                        let gap = now.duration_since(p).as_secs_f64();
                        let refresh = crate::displayclock::snapshot().map_or(1.0 / 60.0, |s| s.period.as_secs_f64());
                        let n = ((gap / refresh).round() as usize).clamp(1, 8);
                        let mut s = PW_STATS.lock();
                        s.0[n] += 1;
                        s.1 += 1;
                        s.2 += (gap > 0.025) as u64;
                    }
                    prev = Some(now);
                    break true;
                }
                Err(vk::Result::TIMEOUT) if start.elapsed() < std::time::Duration::from_secs(1) => continue,
                r => {
                    // (A window covered by others: its presents may never be shown.)
                    missed += 1;
                    if missed <= 3 {
                        crate::warn!("present waits: present {id} not shown within a second ({r:?}){}", if missed == 3 { "; not logged again" } else { "" });
                    }
                    prev = None;
                    break false;
                }
            }
        };
        if let Some(event) = evidence {
            event.report(if confirmed { WindowResult::Presented } else { WindowResult::Unconfirmed });
        }
    }
}

/// The on-screen counts afresh (`profile reset`).
pub fn reset_stats() {
    *PW_STATS.lock() = ([0; 9], 0, 0);
    *PW_LATENCY.lock() = [0; 257];
}

/// The present-to-display times' part of the status line (p50 and p90 in ms; "" when none).
fn latency_part() -> String {
    let h = *PW_LATENCY.lock();
    let n: u64 = h.iter().sum();
    if n == 0 {
        return String::new();
    }
    let at = |q: f64| -> f64 {
        let want = (q * n as f64).ceil() as u64;
        let mut acc = 0;
        for (i, &c) in h.iter().enumerate() {
            acc += c;
            if acc >= want {
                return i as f64 / 4.0;
            }
        }
        64.0
    };
    format!("; present to display p50 {:.2} ms, p90 {:.2} ms ({n} presents)", at(0.5), at(0.9))
}

/// Status: the frames shown and for how many refreshes each stayed (`DS_PRESENT_STATS=1`).
pub fn stats_line() -> String {
    let s = PW_STATS.lock();
    if s.1 == 0 {
        return String::new();
    }
    let pct = |n: u64| 100.0 * n as f64 / s.1 as f64;
    let refresh = crate::displayclock::snapshot().map_or(1000.0 / 60.0, |x| x.period.as_secs_f64() * 1e3);
    format!(
        "    on screen (present waits): {} frame intervals; shown 1 refresh {:.1}%, 2 {:.1}%, 3 {:.1}%, 4 {:.1}%, 5+ {:.1}% (a refresh {:.2} ms); over 25 ms {}{}\n",
        s.1,
        pct(s.0[1]),
        pct(s.0[2]),
        pct(s.0[3]),
        pct(s.0[4]),
        pct(s.0[5..].iter().sum()),
        refresh,
        s.2,
        latency_part()
    )
}

/// The system text box's image (BGRA8 UNORM), its staging buffers (one per presenter slot) and
/// the content it holds (the dialog's generation, the frame height and HDR it was drawn for).
struct TextBox {
    image: vk::Image,
    mem: ImgMem,
    w: u32,
    h: u32,
    staging: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
    key: Option<(u64, u32, bool)>,
    /// The image is `B8G8R8A8_SRGB` (the swapchain is linear float: a blit decodes the box's sRGB values to linear), else `B8G8R8A8_UNORM`.
    srgb: bool,
}

impl TextBox {
    unsafe fn destroy(self) {
        let c = ctx();
        unsafe {
            for (b, m, _) in self.staging {
                c.device.destroy_buffer(b, None);
                c.device.unmap_memory(m);
                c.device.free_memory(m, None);
            }
            c.device.destroy_image(self.image, None);
            self.mem.release(c, self.image);
        }
    }
}

/// Makes `boxed` an image of `w` x `h` with a staging buffer per presenter slot unless it is
/// one (the other slots' frames finished first: they may still read the old one); false when it
/// cannot be made (`what` names it in the warning).
unsafe fn ensure_box(fences: &[vk::Fence], slot: usize, boxed: &mut Option<TextBox>, w: u32, h: u32, srgb: bool, what: &str) -> bool {
    let c = ctx();
    if boxed.as_ref().is_some_and(|t| (t.w, t.h, t.srgb) == (w, h, srgb)) {
        return true;
    }
    unsafe {
        let others: Vec<vk::Fence> = fences.iter().enumerate().filter(|&(i, _)| i != slot).map(|(_, &f)| f).collect();
        c.device.wait_for_fences(&others, true, u64::MAX).map_err(vk_lost("vkWaitForFences")).ok();
        if let Some(old) = boxed.take() {
            old.destroy();
        }
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(if srgb { vk::Format::B8G8R8A8_SRGB } else { vk::Format::B8G8R8A8_UNORM })
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let Ok(image) = c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")) else { return false };
        let Ok(mem) = ImgMem::bind(c, image) else {
            c.device.destroy_image(image, None);
            return false;
        };
        let mut staging = Vec::new();
        for _ in 0..FRAMES {
            match c.host_buffer((w * h * 4) as u64, vk::BufferUsageFlags::TRANSFER_SRC) {
                Ok(b) => staging.push(b),
                Err(e) => {
                    crate::warn!("{what}: no staging buffer ({e})");
                    TextBox { image, mem, w, h, staging, key: None, srgb }.destroy();
                    return false;
                }
            }
        }
        *boxed = Some(TextBox { image, mem, w, h, staging, key: None, srgb });
        true
    }
}

/// Copies `px` (the box's BGRA rows) into the box through this slot's staging buffer, recorded
/// in `cmd`, and leaves the image a blit source.
unsafe fn upload_box(cmd: vk::CommandBuffer, t: &TextBox, slot: usize, px: &[u8]) {
    let c = ctx();
    unsafe {
        std::ptr::copy_nonoverlapping(px.as_ptr(), t.staging[slot].2, px.len().min((t.w * t.h * 4) as usize));
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(t.image)
            .subresource_range(range);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: t.w, height: t.h, depth: 1 });
        c.device.cmd_copy_buffer_to_image(cmd, t.staging[slot].0, t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
        let to_src = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(t.image)
            .subresource_range(range);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
    }
}

/// Draws the system text box (the character's name: `hle::libs::ime_dialog`) over the frame in
/// `dst` (TRANSFER_DST_OPTIMAL), centred across the picture at 38% of its height.
unsafe fn draw_text_box(p: &mut Presenter, cmd: vk::CommandBuffer, slot: usize, dst: vk::Image, picture: (u32, u32, u32, u32)) {
    // A size whose image or staging buffers could not be made, and when: tried again after 2 s,
    // not every frame.
    static FAILED: Mutex<Option<((u32, u32), std::time::Instant)>> = Mutex::new(None);
    // (The text entry's box, or the save list's: `hle::libs::savedata`.)
    let Some((generation, content)) = crate::hle::libs::ime_dialog::overlay().or_else(crate::hle::libs::savedata::overlay) else { return };
    let c = ctx();
    let (rx, ry, rw, rh) = picture;
    let (w, h) = crate::textbox::size_for(rh, &content);
    if w > rw || h > rh || FAILED.lock().is_some_and(|(s, at)| s == (w, h) && at.elapsed() < std::time::Duration::from_secs(2)) {
        return;
    }
    unsafe {
        if !ensure_box(&p.fences, slot, &mut p.text_box, w, h, p.scrgb, "text box") {
            if FAILED.lock().replace(((w, h), std::time::Instant::now())).is_none_or(|(s, _)| s != (w, h)) {
                crate::warn!("text box: no image of {w}x{h} for it (tried again every 2 s)");
            }
            return;
        }
        let hdr = p.hdr;
        let t = p.text_box.as_mut().unwrap();
        let key = (generation, rh, hdr);
        if t.key != Some(key) {
            let (mut px, _, _) = crate::textbox::render(&content, rh);
            if hdr {
                crate::textbox::to_pq(&mut px, 203.0);
            }
            upload_box(cmd, t, slot, &px);
            t.key = Some(key);
        }
        // Over the frame just blitted to `dst`.
        barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let x = rx + (rw - w) / 2;
        let y = (ry + rh * 38 / 100).saturating_sub(h / 2).max(ry);
        blit(c, cmd, t.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (0, 0, w, h), dst, (x, y, w, h));
    }
}

/// Draws the test menu's window (`crate::testmenu`, `crate::menubox`) over the frame in `dst`
/// (TRANSFER_DST_OPTIMAL) where the player put it, with its tooltip. The window is blitted in runs
/// of rows so that its corners are rounded (no pipeline, no blending), and is drawn again only when
/// its content changes: a drag moves the blit alone.
unsafe fn draw_test_menu(p: &mut Presenter, cmd: vk::CommandBuffer, slot: usize, dst: vk::Image, picture: (u32, u32, u32, u32)) {
    static FAILED: Mutex<Option<((u32, u32), std::time::Instant)>> = Mutex::new(None);
    let Some((generation, view)) = crate::testmenu::view() else { return };
    let (rx, ry, rw, rh) = picture;
    let layout = match &p.menu_layout {
        Some((g, l)) if *g == generation => l.clone(),
        _ => {
            let l = std::sync::Arc::new(crate::menubox::layout(&view));
            p.menu_layout = Some((generation, l.clone()));
            l
        }
    };
    let s = crate::menubox::scale(rw, rh, &layout);
    let (w, h) = crate::menubox::panel_size(&layout, s);
    if w > rw || h > rh || FAILED.lock().is_some_and(|(sz, at)| sz == (w, h) && at.elapsed() < std::time::Duration::from_secs(2)) {
        return;
    }
    let c = ctx();
    unsafe {
        if !ensure_box(&p.fences, slot, &mut p.menu_panel, w, h, p.scrgb, "test menu") {
            if FAILED.lock().replace(((w, h), std::time::Instant::now())).is_none_or(|(sz, _)| sz != (w, h)) {
                crate::warn!("test menu: no image of {w}x{h} for it (tried again every 2 s)");
            }
            return;
        }
        let hdr = p.hdr;
        let t = p.menu_panel.as_mut().unwrap();
        let key = (generation, rh, hdr);
        if t.key != Some(key) {
            let (mut px, _, _) = crate::menubox::render(&view, s);
            if hdr {
                crate::textbox::to_pq(&mut px, 203.0);
            }
            upload_box(cmd, t, slot, &px);
            t.key = Some(key);
        }
        // Where the window is: the player's spot, kept on the picture. The window thread hit-tests
        // against it.
        let pos = crate::menubox::clamp_pos(crate::testmenu::pos(), layout.w, (rw as f32 / s, rh as f32 / s));
        let origin = ((rx as f32 + pos.0 * s).round(), (ry as f32 + pos.1 * s).round());
        crate::testmenu::set_placed(origin, s, picture, layout.clone());
        let regions: Vec<_> = crate::menubox::blit_list(w, h, crate::menubox::corner_px(s), (origin.0 as i32, origin.1 as i32), (rx as i32, ry as i32, (rx + rw) as i32, (ry + rh) as i32));
        // Over the frame just blitted to `dst`.
        barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        blit_regions(c, cmd, t.image, dst, &regions);
        // The tooltip, over the window.
        let Some((fgen, f, anchor)) = crate::testmenu::float() else { return };
        let (cw, ch) = crate::menubox::float_canvas(s);
        let (fw, fh) = crate::menubox::float_size(&f, s);
        if fw == 0 || fh == 0 || fw > cw || fh > ch || fw > rw || fh > rh {
            return;
        }
        if !ensure_box(&p.fences, slot, &mut p.menu_float, cw, ch, p.scrgb, "test menu tooltip") {
            return;
        }
        let t = p.menu_float.as_mut().unwrap();
        let key = (fgen, rh, hdr);
        if t.key != Some(key) {
            let (mut px, _, _) = crate::menubox::render_float(&f, s);
            if hdr {
                crate::textbox::to_pq(&mut px, 203.0);
            }
            upload_box(cmd, t, slot, &px);
            t.key = Some(key);
        }
        let x = (anchor.0.round() as i64).clamp(rx as i64, (rx + rw - fw) as i64) as u32;
        let y = (anchor.1.round() as i64).clamp(ry as i64, (ry + rh - fh) as i64) as u32;
        barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        blit(c, cmd, t.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (0, 0, fw, fh), dst, (x, y, fw, fh));
    }
}

/// Draws the performance overlay (`crate::perfhud`) in the picture's bottom-right corner (the
/// HUD keeps its health bar top left, its souls top right and its items bottom left).
unsafe fn draw_perf(p: &mut Presenter, cmd: vk::CommandBuffer, slot: usize, dst: vk::Image, picture: (u32, u32, u32, u32)) {
    static FAILED: Mutex<Option<((u32, u32), std::time::Instant)>> = Mutex::new(None);
    let (rx, ry, rw, rh) = picture;
    let Some(pic) = crate::perfhud::picture(rh, p.hdr) else { return };
    let (w, h) = (pic.w, pic.h);
    let margin = (rh / 90).max(6);
    if w + 2 * margin > rw || h + 2 * margin > rh || FAILED.lock().is_some_and(|(s, at)| s == (w, h) && at.elapsed() < std::time::Duration::from_secs(2)) {
        return;
    }
    let c = ctx();
    unsafe {
        if !ensure_box(&p.fences, slot, &mut p.perf_box, w, h, p.scrgb, "performance overlay") {
            if FAILED.lock().replace(((w, h), std::time::Instant::now())).is_none_or(|(s, _)| s != (w, h)) {
                crate::warn!("performance overlay: no image of {w}x{h} for it (tried again every 2 s)");
            }
            return;
        }
        let t = p.perf_box.as_mut().unwrap();
        let key = (pic.generation, pic.frame, false);
        if t.key != Some(key) {
            upload_box(cmd, t, slot, &pic.px);
            t.key = Some(key);
        }
        barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        blit(c, cmd, t.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (0, 0, w, h), dst, (rx + rw - margin - w, ry + rh - margin - h, w, h));
    }
}

/// Draws the shader notice (`crate::perfhud::shader_picture`) in the picture's bottom-right
/// corner, above the performance overlay's box when that is shown.
unsafe fn draw_shader_note(p: &mut Presenter, cmd: vk::CommandBuffer, slot: usize, dst: vk::Image, picture: (u32, u32, u32, u32)) {
    static FAILED: Mutex<Option<((u32, u32), std::time::Instant)>> = Mutex::new(None);
    let (rx, ry, rw, rh) = picture;
    let Some(pic) = crate::perfhud::shader_picture(rh, p.hdr) else { return };
    let (w, h) = (pic.w, pic.h);
    let margin = (rh / 90).max(6);
    let raise = match &p.perf_box {
        Some(t) if crate::perfhud::MODE.load(std::sync::atomic::Ordering::Relaxed) != 0 => t.h + margin,
        _ => 0,
    };
    if w + 2 * margin > rw || h + 2 * margin + raise > rh || FAILED.lock().is_some_and(|(s, at)| s == (w, h) && at.elapsed() < std::time::Duration::from_secs(2)) {
        return;
    }
    let c = ctx();
    unsafe {
        if !ensure_box(&p.fences, slot, &mut p.shader_box, w, h, p.scrgb, "shader notice") {
            if FAILED.lock().replace(((w, h), std::time::Instant::now())).is_none_or(|(s, _)| s != (w, h)) {
                crate::warn!("shader notice: no image of {w}x{h} for it (tried again every 2 s)");
            }
            return;
        }
        let t = p.shader_box.as_mut().unwrap();
        let key = (pic.generation, pic.frame, false);
        if t.key != Some(key) {
            upload_box(cmd, t, slot, &pic.px);
            t.key = Some(key);
        }
        barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        blit(c, cmd, t.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (0, 0, w, h), dst, (rx + rw - margin - w, ry + rh - margin - raise - h, w, h));
    }
}

/// Draws the test menu's copy notice (`crate::testmenu::notice_picture`) at the top of the
/// picture, centred; one atomic load when no copy waits.
unsafe fn draw_menu_note(p: &mut Presenter, cmd: vk::CommandBuffer, slot: usize, dst: vk::Image, picture: (u32, u32, u32, u32)) {
    static FAILED: Mutex<Option<((u32, u32), std::time::Instant)>> = Mutex::new(None);
    let (rx, ry, rw, rh) = picture;
    let Some(pic) = crate::testmenu::notice_picture(rh, p.hdr) else { return };
    let (w, h) = (pic.w, pic.h);
    let margin = (rh / 90).max(6);
    if w + 2 * margin > rw || h + 2 * margin > rh || FAILED.lock().is_some_and(|(s, at)| s == (w, h) && at.elapsed() < std::time::Duration::from_secs(2)) {
        return;
    }
    let c = ctx();
    unsafe {
        if !ensure_box(&p.fences, slot, &mut p.menu_box, w, h, p.scrgb, "test menu notice") {
            if FAILED.lock().replace(((w, h), std::time::Instant::now())).is_none_or(|(s, _)| s != (w, h)) {
                crate::warn!("test menu: no image of {w}x{h} for its notice (tried again every 2 s)");
            }
            return;
        }
        let t = p.menu_box.as_mut().unwrap();
        let key = (pic.generation, pic.frame, false);
        if t.key != Some(key) {
            upload_box(cmd, t, slot, &pic.px);
            t.key = Some(key);
        }
        barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        blit(c, cmd, t.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, (0, 0, w, h), dst, (rx + (rw - w) / 2, ry + margin, w, h));
    }
}

unsafe impl Send for Presenter {}

static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

/// The next presented frame is read back (`shot_next`).
static SHOT_NEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Control channel `wshot`: the next presented frame to `window-<n>.png`.
pub fn shot_next() {
    SHOT_NEXT.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// `DS_WINDOW_SHOT=<n,...>`: presented frame numbers whose swapchain image is
/// read back to `window-<n>.png` (what the window shows, after scaling).
fn window_shot(frame: usize) -> bool {
    static LIST: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    SHOT_NEXT.swap(false, std::sync::atomic::Ordering::SeqCst)
        || LIST.get_or_init(|| std::env::var("DS_WINDOW_SHOT").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default()).contains(&frame)
}

pub enum Source {
    /// An image in TRANSFER_SRC_OPTIMAL-compatible state; `layout` is its current layout; `hdr`:
    /// its values are HDR10 (PQ-encoded BT.2020, the title's HDR output).
    Image { image: vk::Image, format: vk::Format, layout: vk::ImageLayout, width: u32, height: u32, hdr: bool },
    /// Linear BGRA8 pixels.
    Pixels { data: Vec<u8>, width: u32, height: u32 },
}

/// How a frame is shown, from its display word's decision (`offscreen::Decision`): the swapchain colour space and what the output pass
/// does first. The default is the SDR path (the values as they are, `SRGB_NONLINEAR`, no pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Output {
    /// The swapchain colour space that shows the frame: `SRGB_NONLINEAR`, `HDR10_ST2084_EXT` or `EXTENDED_SRGB_LINEAR_EXT`.
    pub space: vk::ColorSpaceKHR,
    /// The output pass encodes the linear values with the sRGB transfer function first.
    pub encode_srgb: bool,
    /// The output pass swaps red and blue first (a B-first float word).
    pub swap_rb: bool,
}

impl Default for Output {
    fn default() -> Output {
        Output::SDR
    }
}

impl Output {
    /// The frame as it is, in `SRGB_NONLINEAR`: no pass.
    pub const SDR: Output = Output { space: vk::ColorSpaceKHR::SRGB_NONLINEAR, encode_srgb: false, swap_rb: false };

    /// The output pass this asks for (none: the present does no extra work).
    pub fn pass(self) -> super::output::Pass {
        super::output::Pass { encode_srgb: self.encode_srgb, swap_rb: self.swap_rb }
    }

    /// The swapchain colour space to make for a frame shown under this output (`hdr`: the old path's flag for HDR10 frames).
    pub fn wanted_space(self, hdr: bool) -> vk::ColorSpaceKHR {
        if self.space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT {
            self.space
        } else if self.space == vk::ColorSpaceKHR::HDR10_ST2084_EXT || hdr {
            vk::ColorSpaceKHR::HDR10_ST2084_EXT
        } else {
            vk::ColorSpaceKHR::SRGB_NONLINEAR
        }
    }
}

/// The swapchain format and colour space for `want` from what the surface lists: HDR10 in a 10-bit format, `EXTENDED_SRGB_LINEAR_EXT` in
/// `R16G16B16A16_SFLOAT` (the formats the present builds for those spaces); `None` where the surface lists none (the SDR formats follow).
/// `colorspaces`: the instance has `VK_EXT_swapchain_colorspace`.
pub fn space_format(formats: &[vk::SurfaceFormatKHR], want: vk::ColorSpaceKHR, colorspaces: bool) -> Option<vk::SurfaceFormatKHR> {
    if !colorspaces {
        return None;
    }
    formats
        .iter()
        .find(|f| {
            f.color_space == want
                && match want {
                    vk::ColorSpaceKHR::HDR10_ST2084_EXT => matches!(f.format, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32),
                    vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT => f.format == vk::Format::R16G16B16A16_SFLOAT,
                    _ => false,
                }
        })
        .copied()
}

fn present_mode(backend: Backend, modes: &[vk::PresentModeKHR], max_images: u32) -> vk::PresentModeKHR {
    if backend == Backend::Native {
        let mailbox = modes.contains(&vk::PresentModeKHR::MAILBOX);
        // Mailbox needs space for the displayed, pending and new image to replace a pending frame.
        if mailbox && (max_images == 0 || max_images >= 3) {
            return vk::PresentModeKHR::MAILBOX;
        }
        if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            return vk::PresentModeKHR::IMMEDIATE;
        }
        if mailbox {
            return vk::PresentModeKHR::MAILBOX;
        }
    }
    vk::PresentModeKHR::FIFO
}

unsafe fn create_swapchain(p: &mut Presenter) -> Result<(), String> {
    let c = ctx();
    unsafe {
        let caps = c.surface_i.get_physical_device_surface_capabilities(c.pdev, p.surface).map_err(vk_lost("vkGetPhysicalDeviceSurfaceCapabilities")).map_err(|e| format!("surface caps: {e}"))?;
        let formats = c.surface_i.get_physical_device_surface_formats(c.pdev, p.surface).map_err(vk_lost("vkGetPhysicalDeviceSurfaceFormats"));
        crate::gpu::native_frame::livepresent::spaces::record(formats.as_deref().map_err(|e| *e));
        let formats = formats.map_err(|e| format!("surface formats: {e}"))?;
        {
            // (Once: the formats and color spaces the display offers; HDR10's appear while
            // Windows' HDR is on for it.)
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                let list: Vec<String> = formats.iter().map(|f| format!("{:?}/{:?}", f.format, f.color_space)).collect();
                crate::info!("present: surface formats {}", list.join(", "));
            });
        }
        // Display buffers hold display-encoded values (the title applies its
        // own transfer function): UNORM swapchain formats show them as is. SDR goes to 8 bits
        // per channel as PC games present (until 2026-11-13 10-bit first, the title's buffers
        // being 10:10:10:2: the user saw a grey picture and NVIDIA overlay in exclusive
        // fullscreen); `DS_PRESENT_10BIT=1` keeps 10-bit SDR (diagnosis). HDR10 is 10-bit.
        let srgb_space = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
        // The title's HDR output (PQ-encoded BT.2020 in 10:10:10:2 display buffers) goes to an
        // HDR10 swapchain as it is, where the display offers one.
        // A linear float word (`EXTENDED_SRGB_LINEAR_EXT`, Vulkan: "extended sRGB color space, encoded using a linear transfer function")
        // goes to a float swapchain in that space where the display offers one.
        let hdr_fmt = space_format(&formats, p.want, c.colorspaces);
        if p.want != vk::ColorSpaceKHR::SRGB_NONLINEAR && hdr_fmt.is_none() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::warn!("present: the frames need the {:?} colour space but the display offers no format for it: shown as SDR values", p.want));
        }
        let ten = std::env::var("DS_PRESENT_10BIT").is_ok_and(|v| v == "1");
        let fmt = hdr_fmt
            .or_else(|| formats.iter().filter(srgb_space).find(|f| ten && f.format == vk::Format::A2B10G10R10_UNORM_PACK32).copied())
            .or_else(|| formats.iter().filter(srgb_space).find(|f| f.format == vk::Format::B8G8R8A8_UNORM).copied())
            .or_else(|| formats.iter().filter(srgb_space).find(|f| f.format == vk::Format::R8G8B8A8_UNORM).copied())
            .or_else(|| formats.iter().filter(srgb_space).find(|f| f.format == vk::Format::A2B10G10R10_UNORM_PACK32).copied())
            .or_else(|| formats.first().copied())
            .ok_or("no surface format")?;
        let mut extent = caps.current_extent;
        if extent.width == u32::MAX {
            extent = vk::Extent2D { width: window::CLIENT_W.load(std::sync::atomic::Ordering::Relaxed), height: window::CLIENT_H.load(std::sync::atomic::Ordering::Relaxed) };
        }
        if extent.width == 0 || extent.height == 0 {
            return Err("window minimized".into());
        }
        // (The surface's size against the window's client, measured on the window's thread: they
        // differ when Windows scales the size for this thread, as on 2026-11-23 before the process
        // was made DPI aware; the swapchain must take the surface's. Logged once per size, five
        // times at most: a resize in progress can differ for a moment too.)
        {
            static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static TIMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let (cw, ch) = (window::CLIENT_W.load(std::sync::atomic::Ordering::Relaxed), window::CLIENT_H.load(std::sync::atomic::Ordering::Relaxed));
            let key = (extent.width as u64) << 32 | extent.height as u64;
            if (cw, ch) != (extent.width, extent.height) && WARNED.swap(key, std::sync::atomic::Ordering::Relaxed) != key && TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                crate::warn!("swapchain: the surface is {}x{}, the window's client {cw}x{ch} (Windows display scaling applied to this thread?)", extent.width, extent.height);
            }
        }
        let old = p.swapchain;
        // Exclusive fullscreen: held by the swapchain when the window asks for it (the PC tab's
        // Fullscreen), and never taken by the driver on its own for a window or borderless
        // fullscreen (a driver may change a display's mode for a window that covers it).
        let exclusive = if c.fse.is_some() { window::exclusive_wanted() } else { None };
        // What the blit into the swapchain needs, as the surface and its format report it (`Offer::surface_lacks`); a surface that
        // lacks one ends the swapchain by name, not by the driver's text.
        let lacks = crate::gpu::offer::Offer::surface_lacks(
            caps.supported_usage_flags,
            caps.supported_composite_alpha,
            c.instance.get_physical_device_format_properties(c.pdev, fmt.format).optimal_tiling_features,
        );
        if !lacks.is_empty() {
            return Err(format!("the surface does not offer {}", lacks.join(", ")));
        }
        let mut fse_info = vk::SurfaceFullScreenExclusiveInfoEXT::default().full_screen_exclusive(if exclusive.is_some() {
            vk::FullScreenExclusiveEXT::APPLICATION_CONTROLLED
        } else {
            vk::FullScreenExclusiveEXT::DISALLOWED
        });
        let mut fse_win = vk::SurfaceFullScreenExclusiveWin32InfoEXT::default().hmonitor(exclusive.unwrap_or(0) as vk::HMONITOR);
        let mode = if p.backend == Backend::Native {
            let modes = if c.fse.is_some() {
                let fse = ash::ext::full_screen_exclusive::Instance::new(&c.entry, &c.instance);
                let mut query_exclusive = fse_info;
                let mut query_monitor = fse_win;
                let mut info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(p.surface).push_next(&mut query_exclusive);
                if exclusive.is_some() {
                    info = info.push_next(&mut query_monitor);
                }
                fse.get_physical_device_surface_present_modes2(c.pdev, &info)
                    .map_err(vk_lost("vkGetPhysicalDeviceSurfacePresentModes2EXT"))
            } else {
                c.surface_i.get_physical_device_surface_present_modes(c.pdev, p.surface)
                    .map_err(vk_lost("vkGetPhysicalDeviceSurfacePresentModesKHR"))
            }.map_err(|e| format!("surface present modes: {e}"))?;
            if modes.is_empty() {
                return Err("present_surface_modes_empty".into());
            }
            let mode = if validation::ENABLED && super::PRESENT_WAIT.load(std::sync::atomic::Ordering::Relaxed) {
                // A successful wait in MAILBOX can also mean the image was replaced.
                vk::PresentModeKHR::FIFO
            } else {
                present_mode(p.backend, &modes, caps.max_image_count)
            };
            if mode == vk::PresentModeKHR::FIFO && !validation::ENABLED {
                crate::warn!("present_fifo_only: surface offers neither mailbox nor immediate presentation");
            }
            mode
        } else {
            present_mode(p.backend, &[], caps.max_image_count)
        };
        let minimum = if mode == vk::PresentModeKHR::MAILBOX { 3 } else { 1 };
        let maximum = if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count };
        let count = (caps.min_image_count + 1).max(minimum).min(maximum);
        let mut sci = vk::SwapchainCreateInfoKHR::default()
            .surface(p.surface)
            .min_image_count(count)
            .image_format(fmt.format)
            .image_color_space(fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT | (caps.supported_usage_flags & vk::ImageUsageFlags::TRANSFER_SRC))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(mode)
            .clipped(true)
            .old_swapchain(old);
        if c.fse.is_some() {
            sci = sci.push_next(&mut fse_info);
            if exclusive.is_some() {
                sci = sci.push_next(&mut fse_win);
            }
        }
        let sc = c.swapchain_d.create_swapchain(&sci, None).map_err(vk_lost("vkCreateSwapchain")).map_err(|e| format!("create swapchain: {e}"))?;
        if old != vk::SwapchainKHR::null() {
            // The old swapchain's images are only the presenter's: its frames done and the queue
            // idle under the queue's lock (a device-wide idle wait touches the queue while the
            // GPU threads submit to it).
            c.device.wait_for_fences(&p.fences, true, u64::MAX).map_err(vk_lost("vkWaitForFences")).ok();
            {
                let q = c.queue.lock();
                c.device.queue_wait_idle(*q).map_err(vk_lost("vkQueueWaitIdle")).ok();
            }
            for readback in p.window_readback.iter_mut().filter_map(Option::take) {
                free_window_readback(c, readback);
            }
            // (No present wait on it meanwhile, and none after: `present_waiter`.)
            let _pw = PW_LOCK.lock();
            PW_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            c.swapchain_d.destroy_swapchain(old, None);
            for s in p.done.drain(..) {
                c.device.destroy_semaphore(s, None);
            }
        }
        p.swapchain = sc;
        p.present_id = 0;
        p.hdr = fmt.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        p.scrgb = fmt.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;
        if p.hdr {
            if let Some(m) = c.hdr_metadata.as_ref() {
                // HDR10's usual mastering description (BT.2020 primaries, D65 white); the title's
                // own Display Adjustment sets its brightness.
                let xy = |x: f32, y: f32| vk::XYColorEXT { x, y };
                let md = vk::HdrMetadataEXT::default()
                    .display_primary_red(xy(0.708, 0.292))
                    .display_primary_green(xy(0.170, 0.797))
                    .display_primary_blue(xy(0.131, 0.046))
                    .white_point(xy(0.3127, 0.3290))
                    .max_luminance(1000.0)
                    .min_luminance(0.001)
                    .max_content_light_level(1000.0)
                    .max_frame_average_light_level(400.0);
                m.set_hdr_metadata(&[sc], &[md]);
            }
        }
        p.images = c.swapchain_d.get_swapchain_images(sc).map_err(vk_lost("vkGetSwapchainImages")).map_err(|e| format!("swapchain images: {e}"))?;
        p.format = fmt.format;
        p.extent = extent;
        for _ in 0..p.images.len() {
            p.done.push(c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(vk_lost("vkCreateSemaphore")).map_err(|e| e.to_string())?);
        }
        p.exclusive = None;
        if let (Some(f), Some(mon)) = (c.fse.as_ref(), exclusive) {
            match f.acquire_full_screen_exclusive_mode(sc).map_err(vk_lost("vkAcquireFullScreenExclusiveMode")) {
                Ok(()) => p.exclusive = Some(mon),
                Err(e) => crate::warn!("present: exclusive fullscreen not acquired ({e}): shown as borderless"),
            }
        }
        crate::info!(
            "swapchain {}x{} {:?} {:?} {mode:?} ({} images{})",
            extent.width,
            extent.height,
            fmt.format,
            fmt.color_space,
            p.images.len(),
            if p.exclusive.is_some() { ", exclusive fullscreen" } else { "" }
        );
    }
    Ok(())
}

/// Runs without a window (`--headless`: the drivers' measurement runs) present too: one
/// 64x64 image a flip to a swapchain on a window that is never shown. A process that
/// presents nothing is left at about a third of the GPU's clock rate by the driver's power
/// management while the CPU side limits its frame, and every batch completes late: 48
/// flips/s where a run with a window makes 62 (FINDINGS.md 2026-11-17 night). `tune
/// headless_present 0` (`DS_HEADLESS_PRESENT=0`): none, as until then.
///
/// It runs on a thread of its own (`gpu-hidden`, woken by each flip; the vblank thread never
/// waits for it) and a queue of its own (`Ctx::present_queue`, a second queue of the graphics
/// family; none on a device with one: then nothing is presented). Its image is asked for with
/// a fence and presented only once free (a later flip if not yet), at most one in `HIDDEN_GAP`.
/// (2026-11-20: presented from the vblank thread on the main queue, a present twice blocked in
/// the driver while holding the main queue's lock, its own submission queued behind the main
/// queue's work, which waited for submissions the submission thread could not make without that
/// lock: the GPU idled, the game hung, and the ended process kept the driver's threads and its
/// video memory until a restart; once at ~90 flips a second, once at 59.94 beside 19 compile
/// threads.)
struct Hidden {
    swapchain: vk::SwapchainKHR,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    /// Per slot: the fence an image asked for signals once it is free.
    acquired: Vec<vk::Fence>,
    done: Vec<vk::Semaphore>,
    images: Vec<vk::Image>,
    frame: usize,
    /// An image asked for and its slot, not free yet at the flip that asked.
    pending: Option<(u32, usize)>,
    last: Option<std::time::Instant>,
    presented: u64,
    skipped: u64,
    held: u64,
    waited: u64,
}

/// The least time between two of `Hidden`'s presents (some 83 a second at most: every flip at
/// 59.94 Hz, every other one of the fast-forward's 120).
const HIDDEN_GAP: std::time::Duration = std::time::Duration::from_millis(12);
// (Vulkan handles; used under the lock.)
unsafe impl Send for Hidden {}

static HIDDEN: parking_lot::Mutex<Option<Hidden>> = parking_lot::Mutex::new(None);
static HIDDEN_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe fn hidden_make() -> Result<Hidden, String> {
    let c = ctx();
    let (hwnd, hinstance) = window::create_hidden()?;
    unsafe {
        let sci = vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance).hwnd(hwnd);
        let surface = c.win32_i.create_win32_surface(&sci, None).map_err(vk_lost("vkCreateWin32Surface")).map_err(|e| format!("create surface: {e}"))?;
        if !c.surface_i.get_physical_device_surface_support(c.pdev, c.queue_family, surface).map_err(vk_lost("vkGetPhysicalDeviceSurfaceSupport")).unwrap_or(false) {
            return Err("queue family cannot present".into());
        }
        let caps = c.surface_i.get_physical_device_surface_capabilities(c.pdev, surface).map_err(vk_lost("vkGetPhysicalDeviceSurfaceCapabilities")).map_err(|e| format!("surface caps: {e}"))?;
        let formats = c.surface_i.get_physical_device_surface_formats(c.pdev, surface).map_err(vk_lost("vkGetPhysicalDeviceSurfaceFormats")).map_err(|e| format!("surface formats: {e}"))?;
        let fmt = formats.first().copied().ok_or("no surface format")?;
        let modes = c.surface_i.get_physical_device_surface_present_modes(c.pdev, surface).map_err(vk_lost("vkGetPhysicalDeviceSurfacePresentModes")).unwrap_or_default();
        // (Never held back by a display's refresh: the flips have their own clock.)
        let mode = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX].into_iter().find(|m| modes.contains(m)).unwrap_or(vk::PresentModeKHR::FIFO);
        let extent = if caps.current_extent.width == u32::MAX || caps.current_extent.width == 0 { vk::Extent2D { width: 64, height: 64 } } else { caps.current_extent };
        let count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(count)
            .image_format(fmt.format)
            .image_color_space(fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(mode)
            .clipped(true);
        let swapchain = c.swapchain_d.create_swapchain(&sci, None).map_err(vk_lost("vkCreateSwapchain")).map_err(|e| format!("create swapchain: {e}"))?;
        let images = c.swapchain_d.get_swapchain_images(swapchain).map_err(vk_lost("vkGetSwapchainImages")).map_err(|e| format!("swapchain images: {e}"))?;
        let pool = c
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(vk_lost("vkCreateCommandPool"))
            .map_err(|e| e.to_string())?;
        let cmds = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(FRAMES as u32)).map_err(vk_lost("vkAllocateCommandBuffers")).map_err(|e| e.to_string())?;
        let sem = || c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(vk_lost("vkCreateSemaphore")).map_err(|e| e.to_string());
        let mut h = Hidden { swapchain, cmds, fences: Vec::new(), acquired: Vec::new(), done: Vec::new(), images, frame: 0, pending: None, last: None, presented: 0, skipped: 0, held: 0, waited: 0 };
        for _ in 0..FRAMES {
            h.fences.push(c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(vk_lost("vkCreateFence")).map_err(|e| e.to_string())?);
            h.acquired.push(c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")).map_err(|e| e.to_string())?);
        }
        // (A present's semaphore per image, as the window's presenter has them: an image
        // comes back only after its present let go of the semaphore.)
        for _ in 0..h.images.len() {
            h.done.push(sem()?);
        }
        crate::info!("present: no window: one {}x{} image a flip presented to a swapchain that is never shown ({mode:?}, {} images; `tune headless_present`)", extent.width, extent.height, h.images.len());
        Ok(h)
    }
}

/// Flips seen by the vblank thread (`headless_present`), for the hidden present's thread.
static HIDDEN_KICK: (parking_lot::Mutex<u64>, parking_lot::Condvar) = (parking_lot::Mutex::new(0), parking_lot::Condvar::new());
static HIDDEN_THREAD: std::sync::Once = std::sync::Once::new();

/// A flip of a run without a window: the hidden present's thread woken (started at the first),
/// nothing waited for here.
fn headless_present() {
    if !crate::gpu::tune::headless_present() || HIDDEN_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    // Only with Streamline loaded: without it NVIDIA's present hangs in the driver
    // (`NtDxgkSubmitPresentToHwQueue`), batches stop completing and the ended process stays,
    // holding its video memory, until a restart (2026-11-20, 2026-11-24 night, and 2026-11-26
    // morning: an FSR boot at a 3840x2160 render, -075115; the drivers' runs had to set
    // `DS_HEADLESS_PRESENT=0` by hand, and one did not). Such a run's GPU clock may stay low.
    if !crate::gpu::upscale::streamline_loaded() {
        static NOTED: std::sync::Once = std::sync::Once::new();
        NOTED.call_once(|| crate::info!("present: no window and Streamline not loaded: no hidden present (NVIDIA's present hangs without it; the GPU's clock may stay low)"));
        return;
    }
    HIDDEN_THREAD.call_once(|| {
        if ctx().present_queue.is_none() {
            crate::info!("present: no window and no second queue of the graphics family: nothing presented (the driver may keep the GPU's clock low)");
            HIDDEN_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let _ = crate::thread::spawn_host("gpu-hidden", 4 << 20, Box::new(|| {
            crate::log::set_thread_name("gpu-hidden");
            let mut seen = 0u64;
            loop {
                {
                    let mut k = HIDDEN_KICK.0.lock();
                    while *k == seen {
                        HIDDEN_KICK.1.wait(&mut k);
                    }
                    seen = *k;
                }
                hidden_present_once();
                if HIDDEN_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
            }
        }));
    });
    *HIDDEN_KICK.0.lock() += 1;
    HIDDEN_KICK.1.notify_one();
}

/// The hidden present's work for a flip (its own thread): skipped while the frame slot's last
/// submission or a free image is not there yet, or the last present was less than `HIDDEN_GAP`
/// ago (nothing here waits, on the CPU or on the GPU).
fn hidden_present_once() {
    let c = ctx();
    let Some(pq) = c.present_queue.as_ref() else { return };
    let mut g = HIDDEN.lock();
    if g.is_none() {
        match unsafe { hidden_make() } {
            Ok(h) => *g = Some(h),
            Err(e) => {
                crate::warn!("present: no window and no hidden swapchain ({e})");
                HIDDEN_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
        }
    }
    let h = g.as_mut().unwrap();
    if h.last.is_some_and(|t| t.elapsed() < HIDDEN_GAP) {
        h.held += 1;
        return;
    }
    unsafe {
        // (An image asked for at an earlier flip: presented once it is free.)
        let (idx, f) = match h.pending {
            Some(p) => p,
            None => {
                let f = h.frame % FRAMES;
                if c.device.get_fence_status(h.fences[f]).map_err(vk_lost("vkGetFenceStatus")) != Ok(true) {
                    h.skipped += 1;
                    return;
                }
                match c.swapchain_d.acquire_next_image(h.swapchain, 0, vk::Semaphore::null(), h.acquired[f]).map_err(vk_lost("vkAcquireNextImage")) {
                    Ok((i, _)) => {
                        h.pending = Some((i, f));
                        (i, f)
                    }
                    Err(_) => {
                        h.skipped += 1;
                        return;
                    }
                }
            }
        };
        if c.device.get_fence_status(h.acquired[f]).map_err(vk_lost("vkGetFenceStatus")) != Ok(true) {
            h.waited += 1;
            return;
        }
        h.pending = None;
        h.frame += 1;
        let cmd = h.cmds[f];
        c.device.reset_fences(&[h.fences[f], h.acquired[f]]).map_err(vk_lost("vkResetFences")).ok();
        c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(vk_lost("vkResetCommandBuffer")).ok();
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).ok();
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_present = vk::ImageMemoryBarrier::default()
            .image(h.images[idx as usize])
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), &[], &[], &[to_present]);
        c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).ok();
        // (No wait: the image's fence said it is free.)
        let signal = [h.done[idx as usize]];
        let cmds = [cmd];
        let si = vk::SubmitInfo::default().command_buffers(&cmds).signal_semaphores(&signal);
        let scs = [h.swapchain];
        let idxs = [idx];
        let pi = vk::PresentInfoKHR::default().wait_semaphores(&signal).swapchains(&scs).image_indices(&idxs);
        let q = pq.lock();
        if c.device.queue_submit(*q, &[si], h.fences[f]).map_err(vk_lost("vkQueueSubmit")).is_ok() {
            // (Through Streamline's present once DLSS runs, as a window's: it needs to see every
            // frame's present, `upscale::note_sl_present`.)
            let _ = queue_present(Backend::Legacy, c, *q, &pi);
            h.presented += 1;
            h.last = Some(std::time::Instant::now());
        }
    }
}

/// Status part: the hidden swapchain's presents (`headless_present`).
pub fn hidden_line() -> String {
    // (Without waiting: a present stuck in the driver holds the lock, and every exit reads this.)
    let Some(g) = HIDDEN.try_lock() else { return "    hidden swapchain: busy (a present in the driver)\n".to_string() };
    match g.as_ref() {
        Some(h) => format!("hidden swapchain: {} flips presented, {} skipped (no free image or the slot's submission still running), {} within {} ms of the last, {} waited for their image to be free", h.presented, h.skipped, h.held, HIDDEN_GAP.as_millis(), h.waited),
        None => String::new(),
    }
}

/// The old core's start: makes the Vulkan device if none exists, then the window, surface and swapchain.
pub fn init(title: &str) -> Result<(), String> {
    super::init()?;
    create_window_and_swapchain(title)
}

/// A native boot's start: the window, surface and swapchain on the device the native host already made
/// (`runtime_host`, `NativeOutput::start`). It never makes a device (`vk::init` would make the reference
/// executor's, before the native profile), so it refuses until one exists. The window settings
/// (`DS_WINDOW_SIZE`, `DS_FULLSCREEN`, `DS_WINDOW_BEHIND`, the PC tab's window mode) are the shared window's own.
pub(crate) fn init_native(title: &str) -> Result<(), String> {
    if super::try_ctx().is_none() {
        return Err("vulkan_not_initialized".into());
    }
    if ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(());
    }
    create_window_and_swapchain(title)
}

fn create_window_and_swapchain(title: &str) -> Result<(), String> {
    let w = window::create(title, 1280, 720)?;
    let c = ctx();
    unsafe {
        let sci = vk::Win32SurfaceCreateInfoKHR::default().hinstance(w.hinstance).hwnd(w.hwnd);
        let surface = c.win32_i.create_win32_surface(&sci, None).map_err(vk_lost("vkCreateWin32Surface")).map_err(|e| format!("create surface: {e}"))?;
        let supported = c.surface_i.get_physical_device_surface_support(c.pdev, c.queue_family, surface).map_err(vk_lost("vkGetPhysicalDeviceSurfaceSupport")).unwrap_or(false);
        if !supported {
            return Err("queue family cannot present".into());
        }
        let pool = c
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(vk_lost("vkCreateCommandPool"))
            .map_err(|e| e.to_string())?;
        let cmds = c
            .device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(FRAMES as u32)).map_err(vk_lost("vkAllocateCommandBuffers"))
            .map_err(|e| e.to_string())?;
        let mut p = Presenter {
            backend: Backend::current(),
            surface,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            pool,
            cmds,
            fences: (0..FRAMES).map(|_| c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(vk_lost("vkCreateFence")).unwrap()).collect(),
            acquire: (0..FRAMES).map(|_| c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(vk_lost("vkCreateSemaphore")).unwrap()).collect(),
            done: Vec::new(),
            frame: 0,
            staging: None,
            upload: None,
            halves: Vec::new(),
            logged: (0, 0, 0, 0),
            sharpen: None,
            sharpen_failed: false,
            exclusive: None,
            hdr: false,
            want: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            scrgb: false,
            output: None,
            output_failed: false,
            watch: None,
            watch_failed: false,
            text_box: None,
            perf_box: None,
            shader_box: None,
            menu_box: None,
            menu_panel: None,
            menu_float: None,
            menu_layout: None,
            present_id: 0,
            window_readback: [None; FRAMES],
            recording_failed: false,
        };
        super::framewatch::init_from_env();
        create_swapchain(&mut p)?;
        *PRESENTER.lock() = Some(p);
    }
    ACTIVE.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

fn barrier(c: &super::Ctx, cmd: vk::CommandBuffer, img: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout) {
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
    unsafe {
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
    }
}

/// Presents one frame as it is (the SDR path, or HDR10 for `Source::Image`'s `hdr`). Returns false if presentation is not possible (minimized).
pub fn present(src: Source) -> bool {
    present_with(src, Output::SDR, Backend::current(), None, None)
}

pub(crate) fn present_native(src: Source, out: Output, ordinal: u64, evidence: Option<WindowEvent>) -> bool {
    let queued = present_with(src, out, Backend::Native, Some(ordinal), evidence);
    if !queued && let Some(event) = evidence {
        event.report(WindowResult::Failed);
    }
    queued
}

unsafe fn queue_present(backend: Backend, c: &super::Ctx, queue: vk::Queue, info: &vk::PresentInfoKHR<'_>) -> Result<bool, vk::Result> {
    if backend == Backend::Legacy && let Some(present) = crate::gpu::upscale::present_hook() {
        let result = unsafe { present(queue, info) };
        crate::gpu::upscale::note_sl_present();
        return match result {
            vk::Result::SUCCESS => Ok(false),
            vk::Result::SUBOPTIMAL_KHR => Ok(true),
            error => Err(error),
        };
    }
    unsafe { c.swapchain_d.queue_present(queue, info).map_err(vk_lost("vkQueuePresentKHR")) }
}

/// Presents one frame under the display word's decision `out`: the swapchain is in `out.space` (made again when it changes), and the
/// output pass runs first when `out` asks for it (`out.pass().needed()`; one extra blit and one dispatch of the shown size, none when it
/// does not). Returns false if presentation is not possible (minimized, or the output pass could not be made: `present_output_failed`).
fn present_with(src: Source, out: Output, backend: Backend, ordinal: Option<u64>, evidence: Option<WindowEvent>) -> bool {
    let c = ctx();
    let mut g = PRESENTER.lock();
    let Some(p) = g.as_mut() else {
        drop(g);
        if backend == Backend::Legacy {
            headless_present();
        }
        // Without a window: the frame watch still sees each frame (`framewatch::headless`).
        if let Source::Image { image, layout, width, height, .. } = src {
            super::framewatch::init_from_env();
            super::framewatch::headless(backend, ordinal, image, layout, width, height);
        }
        return false;
    };
    if p.recording_failed {
        return false;
    }
    unsafe {
        // Frames in another colour space (HDR10, linear float, or SDR again): a new swapchain.
        if let Source::Image { hdr, .. } = &src {
            let want = out.wanted_space(*hdr);
            if want != p.want {
                p.want = want;
                crate::info!("present: the title's frames are shown in {want:?}");
                window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        // The window's exclusive fullscreen changed (Alt+Tab, the mode): a new swapchain.
        if window::exclusive_wanted() != p.exclusive && c.fse.is_some() {
            window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        if window::RESIZED.swap(false, std::sync::atomic::Ordering::SeqCst) {
            if let Err(e) = create_swapchain(p) {
                crate::debug!("swapchain recreate: {e}");
                return false;
            }
        }
        // The output pass (a word that needs the sRGB encode or the red-blue swap): its image at the shown size, made before this frame's
        // fence is taken so that a pass that cannot be made leaves no recorded or reset work behind.
        let pass = out.pass();
        let mut pass_image: Option<(vk::Image, bool)> = None;
        if pass.needed() {
            if let Source::Image { width, height, .. } = &src {
                match output_image(p, *width, *height) {
                    Ok(i) => pass_image = Some(i),
                    Err(e) => {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| crate::warn!("present: no output pass ({e}): the frames that need it are not shown"));
                        OUTPUT_FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return false;
                    }
                }
            }
        }
        let f = p.frame % FRAMES;
        p.frame += 1;
        if c.device.wait_for_fences(&[p.fences[f]], true, u64::MAX).map_err(vk_lost("vkWaitForFences")).is_err() {
            p.recording_failed = true;
            return false;
        }
        if let Some(readback) = p.window_readback[f].take() {
            free_window_readback(c, readback);
        }
        if let Some(w) = p.watch.as_mut() {
            w.collect(f);
        }
        let timed = TIMED.load(std::sync::atomic::Ordering::Relaxed).then(std::time::Instant::now);
        let acquired = c.swapchain_d.acquire_next_image(p.swapchain, u64::MAX, p.acquire[f], vk::Fence::null()).map_err(vk_lost("vkAcquireNextImage"));
        note_time(0, timed);
        let (idx, _) = match acquired {
            Ok(r) => r,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
                return false;
            }
            Err(e) => {
                crate::error!("acquire: {e}");
                return false;
            }
        };
        let cmd = p.cmds[f];
        if c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(vk_lost("vkResetCommandBuffer")).is_err()
            || c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).is_err()
        {
            p.recording_failed = true;
            return false;
        }
        let dst = p.images[idx as usize];
        barrier(c, cmd, dst, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let (src_img, src_format, src_layout, sw, sh) = match src {
            Source::Image { image, format, layout, width, height, .. } => {
                // GENERAL images are blitted in place (after a barrier that
                // makes earlier GPU writes visible).
                let to = if layout == vk::ImageLayout::GENERAL { layout } else { vk::ImageLayout::TRANSFER_SRC_OPTIMAL };
                barrier(c, cmd, image, layout, to);
                (image, format, layout, width, height)
            }
            Source::Pixels { data, width, height } => match upload_pixels(p, cmd, &data, width, height) {
                Ok(img) => (img, vk::Format::B8G8R8A8_SRGB, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, width, height),
                Err(e) => {
                    crate::error!("present upload: {e}");
                    c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).ok();
                    return false;
                }
            },
        };
        let blit_layout = if src_layout == vk::ImageLayout::GENERAL { src_layout } else { vk::ImageLayout::TRANSFER_SRC_OPTIMAL };
        let fitted = crate::gpu::tune::present_fit();
        let (rx, ry, rw, rh) = if fitted { fit(sw, sh, p.extent.width, p.extent.height) } else { (0, 0, p.extent.width, p.extent.height) };
        if (rw, rh) != (p.extent.width, p.extent.height) {
            let black = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            c.device.cmd_clear_color_image(cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &black, &[range]);
            barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        }
        // Halvings while the frame is more than twice the destination's size.
        let (mut from, mut from_layout, mut fw, mut fh) = (src_img, blit_layout, sw, sh);
        let mut level = 0;
        while fitted && (fw > 2 * rw || fh > 2 * rh) {
            let (hw, hh) = (fw.div_ceil(2), fh.div_ceil(2));
            let half = match half_image(p, f, level, src_format, hw, hh) {
                Ok(h) => h,
                Err(e) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| crate::warn!("present: no {hw}x{hh} halving image ({e}): one blit"));
                    break;
                }
            };
            barrier(c, cmd, half, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            blit(c, cmd, from, from_layout, (0, 0, fw, fh), half, (0, 0, hw, hh));
            barrier(c, cmd, half, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            (from, from_layout, fw, fh) = (half, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, hw, hh);
            level += 1;
        }
        // The output pass: the frame blitted at its shown size into the pass's float image, encoded or swapped there in place, and
        // that image is what goes on (to the sharpening, the frame watch and the window).
        if let (Some((img, fresh)), Some(o)) = (pass_image, p.output.as_ref()) {
            o.begin(cmd, fresh);
            blit_to(c, cmd, from, from_layout, (0, 0, fw, fh), img, vk::ImageLayout::GENERAL, (0, 0, rw, rh));
            o.record(cmd, pass);
            (from, from_layout, fw, fh) = (img, vk::ImageLayout::GENERAL, rw, rh);
        }
        // The PC settings' sharpening: the frame blitted at its shown size, sharpened, blitted
        // to the window.
        let amount = super::sharpen::amount();
        let mut sharpened = false;
        if amount > 0.0 && !p.sharpen_failed {
            if p.sharpen.is_none() {
                match super::sharpen::Sharpen::new() {
                    Ok(s) => p.sharpen = Some(s),
                    Err(e) => {
                        crate::warn!("present: no sharpening ({e})");
                        p.sharpen_failed = true;
                    }
                }
            }
            let fences: Vec<vk::Fence> = p.fences.iter().enumerate().filter(|&(i, _)| i != f).map(|(_, &x)| x).collect();
            if let Some(s) = p.sharpen.as_mut() {
                match s.ensure(rw, rh, || {
                    c.device.wait_for_fences(&fences, true, u64::MAX).map_err(vk_lost("vkWaitForFences")).ok();
                }) {
                    Ok((a, b, fresh)) => {
                        s.begin(cmd, fresh);
                        blit_to(c, cmd, from, from_layout, (0, 0, fw, fh), a, vk::ImageLayout::GENERAL, (0, 0, rw, rh));
                        s.record(cmd, amount);
                        blit(c, cmd, b, vk::ImageLayout::GENERAL, (0, 0, rw, rh), dst, (rx, ry, rw, rh));
                        sharpened = true;
                    }
                    Err(e) => {
                        crate::warn!("present: no sharpening images ({e})");
                        p.sharpen_failed = true;
                    }
                }
            }
        }
        if !sharpened {
            blit(c, cmd, from, from_layout, (0, 0, fw, fh), dst, (rx, ry, rw, rh));
        }
        // The frame watch's copy of the frame as shown (before the window's scaling).
        if super::framewatch::ON.load(std::sync::atomic::Ordering::Relaxed) && !p.watch_failed {
            if p.watch.is_none() {
                match super::framewatch::Watch::new(FRAMES, backend) {
                    Ok(w) => p.watch = Some(w),
                    Err(e) => {
                        crate::warn!("frame watch: unavailable ({e})");
                        p.watch_failed = true;
                    }
                }
            }
            if let Some(w) = p.watch.as_mut() {
                w.record(cmd, f, from, from_layout, fw, fh, ordinal);
            }
        }
        // The test menu's window over the frame, then the system text box (the character's name) over
        // it (the name entry opens from the menu).
        draw_test_menu(p, cmd, f, dst, (rx, ry, rw, rh));
        draw_text_box(p, cmd, f, dst, (rx, ry, rw, rh));
        // The performance overlay (a PC setting) in the picture's corner.
        draw_perf(p, cmd, f, dst, (rx, ry, rw, rh));
        // The shader notice while shaders load or compile (`DS_SHADER_NOTICE`).
        draw_shader_note(p, cmd, f, dst, (rx, ry, rw, rh));
        // The test menu's copy notice while a save copy waits (`testmenu`).
        draw_menu_note(p, cmd, f, dst, (rx, ry, rw, rh));
        if p.logged != (sw, sh, p.extent.width, p.extent.height) {
            p.logged = (sw, sh, p.extent.width, p.extent.height);
            crate::info!("present: {sw}x{sh} frame into a {}x{} window at {rw}x{rh}+{rx}+{ry}: {level} halving(s), then {fw}x{fh} -> {rw}x{rh}", p.extent.width, p.extent.height);
        }
        if src_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL && src_layout != vk::ImageLayout::GENERAL && src_img != vk::Image::null() {
            barrier(c, cmd, src_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, src_layout);
        }
        // Window shot: copy the swapchain image to a host buffer.
        let shot = if window_shot(p.frame) {
            let (w, h) = (p.extent.width, p.extent.height);
            match c.host_buffer(w as u64 * h as u64 * 4, vk::BufferUsageFlags::TRANSFER_DST) {
                Ok((buf, mem, ptr)) => {
                    barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                    c.device.cmd_copy_image_to_buffer(cmd, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
                    barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
                    Some((buf, mem, ptr, w, h))
                }
                Err(e) => {
                    crate::warn!("window shot: {e}");
                    barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
                    None
                }
            }
        } else {
            barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
            None
        };
        if c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).is_err()
            || c.device.reset_fences(&[p.fences[f]]).map_err(vk_lost("vkResetFences")).is_err()
        {
            if let Some(readback) = shot {
                free_window_readback(c, readback);
            }
            p.recording_failed = true;
            return false;
        }
        let done = p.done[idx as usize];
        if let Err(e) = c.submit(cmd, &[(p.acquire[f], vk::PipelineStageFlags::TRANSFER)], &[done], p.fences[f]) {
            crate::error!("{e}");
            if let Some(readback) = shot {
                free_window_readback(c, readback);
            }
            p.recording_failed = true;
            return false;
        }
        if let Some(readback @ (_, _, ptr, w, h)) = shot {
            if c.device.wait_for_fences(&[p.fences[f]], true, 5_000_000_000).map_err(vk_lost("vkWaitForFences")).is_ok() {
                let raw = std::slice::from_raw_parts(ptr, (w * h * 4) as usize);
                if let Some(rgba) = crate::gpu::native_frame::images::tool_rgba8(p.format, raw) {
                    if let Some(dir) = crate::run_dir() {
                        let path = dir.join(format!("window-{}.png", p.frame));
                        let png = crate::gpu::png::encode(w, h, &rgba);
                        if std::fs::write(&path, &png).is_ok() {
                            crate::info!("window shot of frame {}: {}", p.frame, path.display());
                            if let Some(event) = evidence {
                                event.capture(&png);
                            }
                        }
                    }
                }
                free_window_readback(c, readback);
            } else {
                p.window_readback[f] = Some(readback);
                crate::warn!("window shot: readback completion unproved");
            }
        }
        let scs = [p.swapchain];
        let idxs = [idx];
        let waits = [done];
        // (`DS_PRESENT_STATS=1`: the present's id for `present_waiter`.)
        let pw = super::PRESENT_WAIT.load(std::sync::atomic::Ordering::Relaxed);
        if pw {
            p.present_id += 1;
        }
        let ids = [p.present_id];
        let mut pid = vk::PresentIdKHR::default().present_ids(&ids);
        let mut pi = vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&scs).image_indices(&idxs);
        if pw {
            pi = pi.push_next(&mut pid);
        }
        let timed = TIMED.load(std::sync::atomic::Ordering::Relaxed).then(std::time::Instant::now);
        let q = c.queue.lock();
        // (Through Streamline's present once DLSS runs: its per-frame bookkeeping.)
        let presented = queue_present(backend, c, *q, &pi);
        drop(q);
        note_time(1, timed);
        if presented.is_ok() && let Some(event) = evidence {
            event.report(WindowResult::Queued);
        }
        if pw && presented.is_ok() {
            use ash::vk::Handle;
            let mut tx = PW_TX.lock();
            if tx.is_none() {
                let (s, r) = std::sync::mpsc::sync_channel(32);
                if std::thread::Builder::new().name("present-wait".into()).spawn(move || present_waiter(r)).is_ok() {
                    *tx = Some(s);
                }
            }
            let job = PresentWait {
                generation: PW_GEN.load(std::sync::atomic::Ordering::Relaxed),
                swapchain: p.swapchain.as_raw(),
                id: p.present_id,
                queued_at: std::time::Instant::now(),
                evidence,
            };
            if !tx.as_ref().is_some_and(|sender| sender.try_send(job).is_ok()) && let Some(event) = evidence {
                event.report(WindowResult::Unconfirmed);
            }
        } else if presented.is_ok() && let Some(event) = evidence {
            event.report(WindowResult::Unconfirmed);
        }
        match presented {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst),
            Err(e) => crate::error!("present: {e}"),
        }
        presented.is_ok()
    }
}

/// Frames not shown because the output pass could not be made (`present_output_failed`).
static OUTPUT_FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The output pass's image for a `sw`x`sh` frame at the size it is shown (the pass and the image are made on the first frame that needs
/// them; a size change waits for the frames in flight): (image, made now).
unsafe fn output_image(p: &mut Presenter, sw: u32, sh: u32) -> Result<(vk::Image, bool), String> {
    if p.output_failed {
        return Err("it could not be made before".into());
    }
    let c = ctx();
    let (rw, rh) = if crate::gpu::tune::present_fit() {
        let (_, _, w, h) = fit(sw, sh, p.extent.width, p.extent.height);
        (w, h)
    } else {
        (p.extent.width, p.extent.height)
    };
    unsafe {
        if p.output.is_none() {
            match super::output::OutputPass::new() {
                Ok(o) => p.output = Some(o),
                Err(e) => {
                    p.output_failed = true;
                    return Err(e);
                }
            }
        }
        let fences = p.fences.clone();
        let r = p.output.as_mut().unwrap().ensure(rw, rh, || {
            c.device.wait_for_fences(&fences, true, u64::MAX).map_err(vk_lost("vkWaitForFences")).ok();
        });
        if r.is_err() {
            p.output_failed = true;
        }
        r
    }
}

/// The frames the output pass could not be made for and so were not shown.
pub fn output_failed_count() -> u64 {
    OUTPUT_FAILED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where a `sw`x`sh` frame goes in a `dw`x`dh` window (x, y, width, height):
/// as large as fits with its aspect kept, centred; the whole window when the
/// aspects differ by under 1%.
/// A window shows the frames (`init` succeeded): the render scale follows its area.
static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A window shows the frames.
pub fn active() -> bool {
    ACTIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// The window's area the title's frame fills (its output's shape; pixels; None without a window).
pub fn area() -> Option<(u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    if !ACTIVE.load(Relaxed) {
        return None;
    }
    let (w, h) = (window::CLIENT_W.load(Relaxed), window::CLIENT_H.load(Relaxed));
    if w < 64 || h < 64 {
        return None;
    }
    let (ow, oh) = crate::dispmode::output_size();
    let (_, _, fw, fh) = fit(ow, oh, w, h);
    Some((fw, fh))
}

pub fn fit(sw: u32, sh: u32, dw: u32, dh: u32) -> (u32, u32, u32, u32) {
    let (a, b) = (sw as u64 * dh as u64, dw as u64 * sh as u64);
    if sw == 0 || sh == 0 || a.abs_diff(b) * 100 < a.max(b) {
        return (0, 0, dw, dh);
    }
    if a > b {
        // Wider than the window: bars above and below.
        let h = ((dw as u64 * sh as u64 + sw as u64 / 2) / sw as u64).clamp(1, dh as u64) as u32;
        (0, (dh - h) / 2, dw, h)
    } else {
        let w = ((dh as u64 * sw as u64 + sh as u64 / 2) / sh as u64).clamp(1, dw as u64) as u32;
        ((dw - w) / 2, 0, w, dh)
    }
}

/// 1:1 blits of the listed (source, destination) rectangles (x, y, width, height) of `src`
/// (TRANSFER_SRC_OPTIMAL) to `dst` (TRANSFER_DST_OPTIMAL), in one command.
fn blit_regions(c: &super::Ctx, cmd: vk::CommandBuffer, src: vk::Image, dst: vk::Image, list: &[([u32; 4], [u32; 4])]) {
    if list.is_empty() {
        return;
    }
    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let corners = |[x, y, w, h]: [u32; 4]| [vk::Offset3D { x: x as i32, y: y as i32, z: 0 }, vk::Offset3D { x: (x + w) as i32, y: (y + h) as i32, z: 1 }];
    let regions: Vec<vk::ImageBlit> = list.iter().map(|&(s, d)| vk::ImageBlit { src_subresource: layers, src_offsets: corners(s), dst_subresource: layers, dst_offsets: corners(d) }).collect();
    unsafe { c.device.cmd_blit_image(cmd, src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions, vk::Filter::NEAREST) };
}

/// A linear blit of rectangle `s` (x, y, width, height) of `src` to rectangle
/// `d` of `dst` (in TRANSFER_DST_OPTIMAL).
fn blit(c: &super::Ctx, cmd: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, s: (u32, u32, u32, u32), dst: vk::Image, d: (u32, u32, u32, u32)) {
    blit_to(c, cmd, src, src_layout, s, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, d);
}

#[allow(clippy::too_many_arguments)]
fn blit_to(c: &super::Ctx, cmd: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, s: (u32, u32, u32, u32), dst: vk::Image, dst_layout: vk::ImageLayout, d: (u32, u32, u32, u32)) {
    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let corners = |(x, y, w, h): (u32, u32, u32, u32)| [vk::Offset3D { x: x as i32, y: y as i32, z: 0 }, vk::Offset3D { x: (x + w) as i32, y: (y + h) as i32, z: 1 }];
    let region = vk::ImageBlit { src_subresource: layers, src_offsets: corners(s), dst_subresource: layers, dst_offsets: corners(d) };
    unsafe { c.device.cmd_blit_image(cmd, src, src_layout, dst, dst_layout, &[region], vk::Filter::LINEAR) };
}

/// The halving chain's image `level` at `w`x`h`: the frame's format when it
/// can be blitted to and from, else 10:10:10:2. Made or remade on demand
/// (after the presenter's other frames in flight, the only other users, are
/// done; `current` is the frame being recorded).
unsafe fn half_image(p: &mut Presenter, current: usize, level: usize, format: vk::Format, w: u32, h: u32) -> Result<vk::Image, String> {
    let c = ctx();
    let blittable = |f: vk::Format| {
        let props = unsafe { c.instance.get_physical_device_format_properties(c.pdev, f) };
        props.optimal_tiling_features.contains(vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    };
    let format = if blittable(format) { format } else { vk::Format::A2B10G10R10_UNORM_PACK32 };
    if let Some(h_) = p.halves.get(level) {
        if (h_.format, h_.width, h_.height) == (format, w, h) {
            return Ok(h_.image);
        }
    }
    unsafe {
        let others: Vec<vk::Fence> = p.fences.iter().enumerate().filter(|&(i, _)| i != current).map(|(_, &f)| f).collect();
        c.device.wait_for_fences(&others, true, u64::MAX).map_err(vk_lost("vkWaitForFences")).ok();
        for old in p.halves.drain(level..) {
            c.device.destroy_image(old.image, None);
            old.mem.release(c, old.image);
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
        let image = c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")).map_err(|e| e.to_string())?;
        let mem = match ImgMem::bind(c, image) {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        p.halves.push(Half { image, mem, format, width: w, height: h });
        Ok(image)
    }
}

unsafe fn upload_pixels(p: &mut Presenter, cmd: vk::CommandBuffer, data: &[u8], w: u32, h: u32) -> Result<vk::Image, String> {
    let c = ctx();
    let size = (w * h * 4) as u64;
    unsafe {
        if p.staging.as_ref().is_none_or(|s| s.3 < size) {
            let (b, m, ptr) = c.host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC)?;
            p.staging = Some((b, m, ptr, size));
        }
        if p.upload.as_ref().is_none_or(|u| u.2 != w || u.3 != h) {
            let ici = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::B8G8R8A8_SRGB)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
            let img = c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")).map_err(|e| e.to_string())?;
            let mem = match ImgMem::bind(c, img) {
                Ok(m) => m,
                Err(e) => {
                    c.device.destroy_image(img, None);
                    return Err(e);
                }
            };
            p.upload = Some((img, mem, w, h));
        }
        let (sb, _, sp, _) = p.staging.unwrap();
        std::ptr::copy_nonoverlapping(data.as_ptr(), sp, size as usize);
        let img = p.upload.unwrap().0;
        barrier(c, cmd, img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
        };
        c.device.cmd_copy_buffer_to_image(cmd, sb, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        barrier(c, cmd, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        Ok(img)
    }
}

#[cfg(test)]
mod tests {
    use super::{Backend, LAST_US, Output, fit, last_times, note_time, present_mode, space_format};
    use ash::vk;

    const S: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;
    const X: vk::ColorSpaceKHR = vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;
    const H: vk::ColorSpaceKHR = vk::ColorSpaceKHR::HDR10_ST2084_EXT;

    fn fmt(format: vk::Format, color_space: vk::ColorSpaceKHR) -> vk::SurfaceFormatKHR {
        vk::SurfaceFormatKHR { format, color_space }
    }

    #[test]
    fn native_output_present_mode_uses_only_offered_modes_and_keeps_legacy_fifo() {
        use vk::PresentModeKHR as Mode;
        let all = [Mode::FIFO, Mode::IMMEDIATE, Mode::MAILBOX];
        assert_eq!(present_mode(Backend::Native, &all, 0), Mode::MAILBOX);
        assert_eq!(present_mode(Backend::Native, &all, 3), Mode::MAILBOX);
        assert_eq!(present_mode(Backend::Native, &all, 2), Mode::IMMEDIATE);
        assert_eq!(present_mode(Backend::Native, &[Mode::FIFO, Mode::MAILBOX], 2), Mode::MAILBOX);
        assert_eq!(present_mode(Backend::Native, &all[..2], 0), Mode::IMMEDIATE);
        assert_eq!(present_mode(Backend::Native, &all[..1], 0), Mode::FIFO);
        assert_eq!(present_mode(Backend::Legacy, &all, 0), Mode::FIFO);
    }

    #[test]
    fn the_default_output_is_the_sdr_path_with_no_pass_and_wants_the_srgb_space() {
        assert_eq!(Output::default(), Output::SDR);
        assert!(!Output::SDR.pass().needed());
        assert_eq!(Output::SDR.wanted_space(false), S);
        // The old path's HDR flag still asks for HDR10 under the default output.
        assert_eq!(Output::SDR.wanted_space(true), H);
    }

    #[test]
    fn each_output_wants_its_colour_space_and_asks_for_the_pass_only_when_it_has_a_switch() {
        for (output, space, pass) in [
            (Output { space: S, encode_srgb: true, swap_rb: false }, S, true),
            (Output { space: S, encode_srgb: true, swap_rb: true }, S, true),
            (Output { space: X, encode_srgb: false, swap_rb: false }, X, false),
            (Output { space: X, encode_srgb: false, swap_rb: true }, X, true),
            (Output { space: H, encode_srgb: false, swap_rb: false }, H, false),
        ] {
            assert_eq!((output.wanted_space(false), output.pass().needed()), (space, pass), "{output:?}");
        }
        // The linear float space is not turned into HDR10 by the old flag.
        assert_eq!(Output { space: X, encode_srgb: false, swap_rb: false }.wanted_space(true), X);
    }

    #[test]
    fn the_swapchain_format_for_a_colour_space_comes_only_from_what_the_surface_lists() {
        let sdr = [fmt(vk::Format::B8G8R8A8_UNORM, S)];
        let both = [fmt(vk::Format::B8G8R8A8_UNORM, S), fmt(vk::Format::R16G16B16A16_SFLOAT, X), fmt(vk::Format::A2B10G10R10_UNORM_PACK32, H)];
        assert_eq!(space_format(&sdr, H, true), None);
        assert_eq!(space_format(&sdr, X, true), None);
        assert_eq!(space_format(&both, H, true), Some(both[2]));
        assert_eq!(space_format(&both, X, true), Some(both[1]));
        assert_eq!(space_format(&both, S, true), None, "the SDR formats are chosen by the present's own order, not here");
        // Without VK_EXT_swapchain_colorspace nothing beyond SDR is made, whatever is listed.
        assert_eq!(space_format(&both, H, false), None);
        assert_eq!(space_format(&both, X, false), None);
        // A colour space listed with a format the present does not build is not made (HDR10 in 8 bits, scRGB in 10).
        let odd = [fmt(vk::Format::B8G8R8A8_UNORM, H), fmt(vk::Format::A2B10G10R10_UNORM_PACK32, X)];
        assert_eq!((space_format(&odd, H, true), space_format(&odd, X, true)), (None, None));
        assert_eq!(space_format(&[fmt(vk::Format::A2R10G10B10_UNORM_PACK32, H)], H, true).map(|f| f.format), Some(vk::Format::A2R10G10B10_UNORM_PACK32));
    }

    #[test]
    fn fit_keeps_the_frame_shape() {
        assert_eq!(fit(3840, 2160, 1280, 720), (0, 0, 1280, 720));
        assert_eq!(fit(3840, 2160, 1280, 1024), (0, 152, 1280, 720));
        assert_eq!(fit(3840, 2160, 1600, 600), (266, 0, 1067, 600));
        // Under 1% off: the whole window, no 1-pixel bars.
        assert_eq!(fit(3840, 2160, 1366, 768), (0, 0, 1366, 768));
        assert_eq!(fit(0, 0, 800, 600), (0, 0, 800, 600));
    }

    #[test]
    fn present_times_are_read_only_while_timed() {
        // Untimed (the old path's default): no clock was read, the stored values stay.
        LAST_US[0].store(7, std::sync::atomic::Ordering::Relaxed);
        LAST_US[1].store(9, std::sync::atomic::Ordering::Relaxed);
        note_time(0, None);
        note_time(1, None);
        assert_eq!(last_times(), (7, 9));
        // Timed: the elapsed time since the start is stored in its slot only.
        note_time(1, Some(std::time::Instant::now() - std::time::Duration::from_millis(3)));
        let (a, p) = last_times();
        assert_eq!(a, 7);
        assert!((3000..1_000_000).contains(&p), "{p}");
    }
}
