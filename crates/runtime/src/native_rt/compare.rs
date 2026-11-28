//! Frame-by-frame comparison of the window's native pictures with main's (`DS_NATIVE_COMPARE=1`
//! with `DS_NATIVE_PRESENT=1` in a window, the shared form; NATIVE.md): what the user saw while
//! watching runs (the picture lagging, wrong pixels or a wrong image at times) measured flip by
//! flip instead of at the holds' sampled frames.
//!
//! Each flip packet is tagged twice: where the walk meets it at the title's submission
//! (`walked_flip`, the tag the executor's picture of that flip carries) and where main's command
//! processor runs it (`cp_flip`, later and in the same order: the tag main's flip carries to its
//! present). At each flip shown, main's picture of it is copied at a quarter of its size (two
//! exact halvings) on main's device, and so is each native picture the window shows (its shared
//! slot, before the present that frees it). A thread pairs the copies by tag and compares them:
//! the mean difference and the worst block of 16x16 copied pixels (64x64 at 4K); for the first
//! pairs and those worst off also against main's pictures of the two flips before and after, to
//! tell a picture of another flip from wrong pixels. Every pair goes to
//! `<run dir>/native-compare.csv`; pairs whose worst block differs by `DS_NATIVE_COMPARE_SAVE`
//! (default 16/255) or more are saved as `cmp-<tag>.png` (main's, the native one and their
//! difference times four, side by side), at most `DS_NATIVE_COMPARE_SAVES` (40). The window's lag
//! (main's flip shown against the flip its native picture is of) is counted at every flip.

use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::OnceLock;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::present::on() && std::env::var("DS_NATIVE_COMPARE").ok().as_deref() == Some("1"))
}

fn env_f(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

// The flips' tags.

/// The flip packets the walk met that main's command processor has not yet run: (header
/// address, tag).
static TAGS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());
static WALKED: AtomicU64 = AtomicU64::new(0);
/// Main's flip packets given their tag, the walk's passed over (main's did not run them), main's
/// without one.
static TAG_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The walk meets a flip packet (its header at `addr`): its tag (0 while the comparison is off).
pub fn walked_flip(addr: u64) -> u64 {
    if !on() {
        return 0;
    }
    let n = WALKED.fetch_add(1, Relaxed) + 1;
    let mut q = TAGS.lock();
    q.push_back((addr, n));
    while q.len() > 512 {
        q.pop_front();
        TAG_STATS[1].fetch_add(1, Relaxed);
    }
    n
}

/// Main's command processor runs the flip packet at `at` (its header): the tag the walk gave it
/// (0: none). The walk met it first, at the submission, and the packets come in the same order.
pub fn cp_flip(at: u64) -> u64 {
    if !on() {
        return 0;
    }
    let mut q = TAGS.lock();
    match q.iter().take(8).position(|&(a, _)| a == at) {
        Some(i) => {
            q.drain(..i);
            TAG_STATS[1].fetch_add(i as u64, Relaxed);
            TAG_STATS[0].fetch_add(1, Relaxed);
            let n = q.pop_front().map_or(0, |e| e.1);
            if n <= 2 {
                crate::info!("native compare: main's flip packet at {at:#x} is the walk's flip {n}");
            }
            n
        }
        None => {
            if TAG_STATS[2].fetch_add(1, Relaxed) < 4 {
                crate::warn!("native compare: main's flip packet at {at:#x} has no tag (the walk's next: {:x?})", q.front());
            }
            0
        }
    }
}

// The copies, on main's device.

/// A picture copied at a quarter of its size (RGBA8).
struct Pic {
    native: bool,
    tag: u64,
    /// The tag of main's flip it was shown at (main's own: its tag).
    shown_at: u64,
    w: u32,
    h: u32,
    px: Vec<u8>,
    t_ms: f64,
}

const SLOTS: usize = 8;

struct Slot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Host buffer, its mapping and size.
    buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
    /// The copy in flight (its pixels read once the fence signals).
    pending: Option<Pic>,
}

struct Cap {
    pool: vk::CommandPool,
    slots: Vec<Slot>,
    next: usize,
    /// The full size the halving images are for, and they (half, quarter).
    size: (u32, u32),
    small: Vec<(vk::Image, vk::DeviceMemory)>,
    tx: Sender<Pic>,
}

unsafe impl Send for Cap {}

static CAP: Mutex<Option<Cap>> = Mutex::new(None);
/// Copies made of main's pictures and native ones, copies that failed.
static CAP_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Cap {
    fn new(c: &crate::gpu::vk::Ctx) -> Result<Cap, String> {
        unsafe {
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| e.to_string())?;
            let cmds = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(SLOTS as u32)).map_err(|e| e.to_string())?;
            let mut slots = Vec::new();
            for cmd in cmds {
                let fence = c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(|e| e.to_string())?;
                slots.push(Slot { cmd, fence, buf: None, pending: None });
            }
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::Builder::new().name("native-compare".into()).spawn(move || pair_thread(rx)).map_err(|e| e.to_string())?;
            crate::info!("native compare: on (each flip's picture of main's and each native picture shown copied at a quarter of its size and compared by flip; native-compare.csv, cmp-<flip>.png)");
            Ok(Cap { pool, slots, next: 0, size: (0, 0), small: Vec::new(), tx })
        }
    }

    /// Reads the copies done (`wait`: waits for every one in flight first).
    fn collect(&mut self, c: &crate::gpu::vk::Ctx, wait: bool) {
        for s in &mut self.slots {
            if s.pending.is_none() {
                continue;
            }
            let done = unsafe {
                if wait {
                    c.device.wait_for_fences(&[s.fence], true, 1_000_000_000).is_ok()
                } else {
                    c.device.get_fence_status(s.fence).unwrap_or(false)
                }
            };
            if !done {
                continue;
            }
            let mut p = s.pending.take().unwrap();
            if let Some((_, _, ptr, _)) = s.buf {
                let n = (p.w * p.h * 4) as usize;
                p.px = unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec();
                let _ = self.tx.send(p);
            }
        }
    }

    /// The halving images for pictures of `w`x`h` (made again when the size changes).
    fn sized(&mut self, c: &crate::gpu::vk::Ctx, w: u32, h: u32) -> Result<(), String> {
        if self.size == (w, h) && self.small.len() == 2 {
            return Ok(());
        }
        self.collect(c, true);
        unsafe {
            for (i, m) in self.small.drain(..) {
                c.device.destroy_image(i, None);
                c.device.free_memory(m, None);
            }
            for (sw, sh) in [((w / 2).max(1), (h / 2).max(1)), ((w / 4).max(1), (h / 4).max(1))] {
                let ci = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D { width: sw, height: sh, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
                let image = c.device.create_image(&ci, None).map_err(|e| e.to_string())?;
                let memory = match c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                    Ok(m) => m,
                    Err(e) => {
                        c.device.destroy_image(image, None);
                        return Err(e);
                    }
                };
                c.device.bind_image_memory(image, memory, 0).map_err(|e| e.to_string())?;
                self.small.push((image, memory));
            }
        }
        self.size = (w, h);
        Ok(())
    }

    /// Copies `src` (`w`x`h`, in `layout`; `external`: a shared slot, owned by the external
    /// queue family between uses) at a quarter of its size for the pairing thread.
    fn copy(&mut self, c: &crate::gpu::vk::Ctx, mut pic: Pic, src: vk::Image, layout: vk::ImageLayout, w: u32, h: u32, external: bool) -> Result<(), String> {
        self.collect(c, false);
        self.sized(c, w, h)?;
        let i = self.next % SLOTS;
        self.next += 1;
        if self.slots[i].pending.is_some() {
            unsafe { c.device.wait_for_fences(&[self.slots[i].fence], true, 1_000_000_000) }.map_err(|e| format!("a copy's fence: {e}"))?;
            self.collect(c, false);
        }
        let (w2, h2, w4, h4) = ((w / 2).max(1), (h / 2).max(1), (w / 4).max(1), (h / 4).max(1));
        let bytes = (w4 * h4 * 4) as u64;
        if self.slots[i].buf.is_none_or(|b| b.3 < bytes) {
            if let Some((b, m, _, _)) = self.slots[i].buf.take() {
                unsafe {
                    c.device.destroy_buffer(b, None);
                    c.device.unmap_memory(m);
                    c.device.free_memory(m, None);
                }
            }
            let (b, m, p) = c.host_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
            self.slots[i].buf = Some((b, m, p, bytes));
        }
        let (half, quarter) = (self.small[0].0, self.small[1].0);
        let (buf, cmd, fence) = (self.slots[i].buf.unwrap().0, self.slots[i].cmd, self.slots[i].fence);
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let img_barrier = |image: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout, from: vk::AccessFlags, to: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(range)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(from)
                .dst_access_mask(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        };
        let blit = |from: (u32, u32), to: (u32, u32)| vk::ImageBlit {
            src_subresource: layers,
            src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: from.0 as i32, y: from.1 as i32, z: 1 }],
            dst_subresource: layers,
            dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: to.0 as i32, y: to.1 as i32, z: 1 }],
        };
        let (tr, tw) = (vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::TRANSFER_WRITE);
        let (dst, srco) = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let t = vk::PipelineStageFlags::TRANSFER;
        unsafe {
            c.device.reset_fences(&[fence]).map_err(|e| e.to_string())?;
            c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| e.to_string())?;
            c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            if external {
                // (From the external family: the executor's device released it after writing it.)
                let acquire = img_barrier(src, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, vk::AccessFlags::empty(), tr).src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL).dst_queue_family_index(c.queue_family);
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, t, vk::DependencyFlags::empty(), &[], &[], &[acquire]);
            } else {
                let b = img_barrier(src, layout, layout, vk::AccessFlags::MEMORY_WRITE, tr);
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, t, vk::DependencyFlags::empty(), &[], &[], &[b]);
            }
            c.device.cmd_pipeline_barrier(cmd, t, t, vk::DependencyFlags::empty(), &[], &[], &[img_barrier(half, vk::ImageLayout::UNDEFINED, dst, tr, tw), img_barrier(quarter, vk::ImageLayout::UNDEFINED, dst, tr, tw)]);
            c.device.cmd_blit_image(cmd, src, layout, half, dst, &[blit((w, h), (w2, h2))], vk::Filter::LINEAR);
            c.device.cmd_pipeline_barrier(cmd, t, t, vk::DependencyFlags::empty(), &[], &[], &[img_barrier(half, dst, srco, tw, tr)]);
            c.device.cmd_blit_image(cmd, half, srco, quarter, dst, &[blit((w2, h2), (w4, h4))], vk::Filter::LINEAR);
            c.device.cmd_pipeline_barrier(cmd, t, t, vk::DependencyFlags::empty(), &[], &[], &[img_barrier(quarter, dst, srco, tw, tr)]);
            let copy = vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width: w4, height: h4, depth: 1 });
            c.device.cmd_copy_image_to_buffer(cmd, quarter, srco, buf, &[copy]);
            let host = vk::MemoryBarrier::default().src_access_mask(tw).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cmd, t, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
            if external {
                // (Back to the external family: the present acquires it again, then the executor.)
                let release = img_barrier(src, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, tr, vk::AccessFlags::empty()).src_queue_family_index(c.queue_family).dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL);
                c.device.cmd_pipeline_barrier(cmd, t, vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), &[], &[], &[release]);
            }
            c.device.end_command_buffer(cmd).map_err(|e| e.to_string())?;
            c.submit(cmd, &[], &[], fence)?;
        }
        (pic.w, pic.h) = (w4, h4);
        self.slots[i].pending = Some(pic);
        Ok(())
    }
}

fn copy(pic: Pic, src: vk::Image, layout: vk::ImageLayout, w: u32, h: u32, external: bool) {
    let Some(c) = crate::gpu::vk::try_ctx() else { return };
    let native = pic.native;
    let mut g = CAP.lock();
    if g.is_none() {
        match Cap::new(c) {
            Ok(cap) => *g = Some(cap),
            Err(e) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("native compare: unavailable ({e})"));
                return;
            }
        }
    }
    match g.as_mut().unwrap().copy(c, pic, src, layout, w, h, external) {
        Ok(()) => {
            CAP_STATS[native as usize].fetch_add(1, Relaxed);
        }
        Err(e) => {
            if CAP_STATS[2].fetch_add(1, Relaxed) < 4 {
                crate::warn!("native compare: a copy failed ({e})");
            }
        }
    }
}

/// Main's picture of the flip tagged `tag`, shown now (`image`: the display buffer's, GENERAL).
pub fn main_frame(tag: u64, image: vk::Image, w: u32, h: u32) {
    if tag == 0 {
        return;
    }
    copy(Pic { native: false, tag, shown_at: tag, w, h, px: Vec::new(), t_ms: crate::log::elapsed_ms() }, image, vk::ImageLayout::GENERAL, w, h, false);
}

/// The window's lag: main's flips at which it showed a native picture this many flips older
/// (the last: 15 or more; negative ones counted apart), kept one from an earlier flip, or showed
/// main's own picture.
static LAG: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static AHEAD: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static MAIN_SHOWN: AtomicU64 = AtomicU64::new(0);
/// The tag of the native picture the window shows.
static SHOWING: AtomicU64 = AtomicU64::new(0);

fn note_lag(at: u64) {
    let m = SHOWING.load(Relaxed);
    if at == 0 || m == 0 {
        return;
    }
    if m > at {
        AHEAD.fetch_add(1, Relaxed);
    } else {
        LAG[((at - m) as usize).min(15)].fetch_add(1, Relaxed);
    }
}

/// A native picture shown at main's flip tagged `at`: copied when it is a shared one (`slot`:
/// its image, `w`x`h`).
pub fn native_shown(at: u64, tag: u64, slot: Option<(vk::Image, u32, u32)>) {
    SHOWING.store(tag, Relaxed);
    note_lag(at);
    pace(at, tag, b'n');
    if let (Some((image, w, h)), true) = (slot, tag != 0) {
        copy(Pic { native: true, tag, shown_at: at, w, h, px: Vec::new(), t_ms: crate::log::elapsed_ms() }, image, vk::ImageLayout::GENERAL, w, h, true);
    } else if slot.is_none() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::warn!("native compare: the native pictures come through host memory: only main's are copied (the comparison needs the shared form, a window)"));
    }
}

/// No newer native picture at main's flip tagged `at`: the window keeps the last.
pub fn kept(at: u64) {
    KEPT.fetch_add(1, Relaxed);
    note_lag(at);
    pace(at, SHOWING.load(Relaxed), b'k');
}

/// Main's own picture shown at main's flip tagged `at` (no native one fresh).
pub fn main_shown(at: u64) {
    MAIN_SHOWN.fetch_add(1, Relaxed);
    SHOWING.store(0, Relaxed);
    pace(at, 0, b'm');
}

/// The window's pacing (`<run dir>/native-pace.csv`): at each of main's flips presented, the time
/// (ms of the log), main's flip, the native picture's flip shown (0: none) and what it was:
/// `n` a new native picture, `k` the last one kept, `m` main's own picture.
fn pace(at: u64, shown: u64, kind: u8) {
    static FILE: Mutex<Option<std::io::BufWriter<std::fs::File>>> = Mutex::new(None);
    static ROWS: AtomicU64 = AtomicU64::new(0);
    let mut g = FILE.lock();
    if g.is_none() {
        let Some(dir) = crate::run_dir() else { return };
        let Ok(f) = std::fs::File::create(dir.join("native-pace.csv")) else { return };
        let mut w = std::io::BufWriter::new(f);
        let _ = writeln!(w, "t_ms,flip,shown,kind");
        *g = Some(w);
    }
    let w = g.as_mut().unwrap();
    let _ = writeln!(w, "{:.2},{at},{shown},{}", crate::log::elapsed_ms(), kind as char);
    if ROWS.fetch_add(1, Relaxed) % 120 == 119 {
        let _ = w.flush();
    }
}

// The pairing thread.

/// A pair's difference (0-255, the mean over red, green and blue): the mean, the worst block of
/// `BLOCK`x`BLOCK` copied pixels and where it is (its top left, in copied pixels), the blocks
/// whose mean is 8 or more and 32 or more.
struct Diff {
    mean: f64,
    worst: f64,
    at: (u32, u32),
    over8: u32,
    over32: u32,
}

const BLOCK: u32 = 16;

fn diff(a: &[u8], b: &[u8], w: u32, h: u32) -> Diff {
    let (bx, by) = (w.div_ceil(BLOCK), h.div_ceil(BLOCK));
    let mut sums = vec![0u64; (bx * by) as usize];
    let mut total = 0u64;
    for y in 0..h {
        let row = (y * w * 4) as usize;
        let brow = ((y / BLOCK) * bx) as usize;
        for x in 0..w {
            let i = row + (x * 4) as usize;
            let d = (a[i] as i32 - b[i] as i32).unsigned_abs() + (a[i + 1] as i32 - b[i + 1] as i32).unsigned_abs() + (a[i + 2] as i32 - b[i + 2] as i32).unsigned_abs();
            sums[brow + (x / BLOCK) as usize] += d as u64;
            total += d as u64;
        }
    }
    let mut r = Diff { mean: total as f64 / (3 * w as u64 * h as u64).max(1) as f64, worst: 0.0, at: (0, 0), over8: 0, over32: 0 };
    for yb in 0..by {
        for xb in 0..bx {
            let bw = BLOCK.min(w - xb * BLOCK);
            let bh = BLOCK.min(h - yb * BLOCK);
            let m = sums[(yb * bx + xb) as usize] as f64 / (3 * bw * bh) as f64;
            if m >= 8.0 {
                r.over8 += 1;
            }
            if m >= 32.0 {
                r.over32 += 1;
            }
            if m > r.worst {
                r.worst = m;
                r.at = (xb * BLOCK, yb * BLOCK);
            }
        }
    }
    r
}

/// Main's picture, the native one and their difference times four, side by side, as PNG.
fn save(path: std::path::PathBuf, main: &Pic, native: &Pic) {
    let (w, h) = (main.w, main.h);
    let mut out = vec![0u8; (3 * w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let o = ((y * 3 * w + x) * 4) as usize;
            out[o..o + 4].copy_from_slice(&main.px[i..i + 4]);
            out[o + 3] = 255;
            let o2 = o + (w * 4) as usize;
            out[o2..o2 + 4].copy_from_slice(&native.px[i..i + 4]);
            out[o2 + 3] = 255;
            let o3 = o2 + (w * 4) as usize;
            for k in 0..3 {
                out[o3 + k] = ((main.px[i + k] as i32 - native.px[i + k] as i32).unsigned_abs() * 4).min(255) as u8;
            }
            out[o3 + 3] = 255;
        }
    }
    match std::fs::write(&path, crate::gpu::png::encode(3 * w, h, &out)) {
        Ok(()) => crate::info!("native compare: saved {}", path.display()),
        Err(e) => crate::warn!("native compare: {} not saved ({e})", path.display()),
    }
}

#[derive(Default)]
struct PStats {
    pairs: u64,
    sum_mean: f64,
    worst: f64,
    worst_tag: u64,
    /// Pairs whose worst block is 8, 16, 32, 64 or more.
    over: [u64; 4],
    /// Of those checked against main's neighbours: pictures nearer another flip of main's.
    other_flip: u64,
    unpaired: u64,
    sizes: u64,
    saved: u32,
    /// Pairs off by `save_t` or more, the saved ones among them every `save_every`th.
    bad: u64,
    first: u64,
    last: u64,
}

/// The flip of the last pair off by a mean of 8/255 or more after one under 2 (`DS_NATIVE_EXEC_DRIFT_ON_BAD`:
/// the title's next flip holds a drift check), 0 once taken.
pub static BAD_ONSET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn pair_thread(rx: Receiver<Pic>) {
    let mut was_good = true;
    // (The last 30 pairs' means short of an onset: the baseline the next is judged against.)
    let mut recent: std::collections::VecDeque<f64> = std::collections::VecDeque::new();
    let dir = crate::run_dir().map(|d| d.to_path_buf());
    let mut csv = dir.as_ref().and_then(|d| std::fs::File::create(d.join("native-compare.csv")).ok()).map(std::io::BufWriter::new);
    if let Some(f) = csv.as_mut() {
        let _ = writeln!(f, "flip,shown_at,lag,mean,worst,worst_x,worst_y,blocks_over8,blocks_over32,best_offset,best_mean,best_worst,t_ms");
    }
    let save_t = env_f("DS_NATIVE_COMPARE_SAVE", 16.0);
    let save_max = env_f("DS_NATIVE_COMPARE_SAVES", 40.0) as u32;
    // (Long runs: every nth pair off saved, so the saves reach past a first bad stretch; and
    // every nth pair saved whatever it shows, `cmp-<flip>-at.png`.)
    let save_every = (env_f("DS_NATIVE_COMPARE_SAVE_EVERY", 1.0) as u64).max(1);
    let sample_every = env_f("DS_NATIVE_COMPARE_SAMPLE", 0.0) as u64;
    // (`DS_NATIVE_COMPARE_SEQ_FROM=<flip>`, `DS_NATIVE_COMPARE_SEQ=<n>`: every pair from that flip
    // on saved whatever it shows, `seq-<flip>.png`, n of them: consecutive frames, for what
    // flickers from one frame to the next in one picture and not in the other.)
    let seq_from = env_f("DS_NATIVE_COMPARE_SEQ_FROM", 0.0) as u64;
    let seq_n = env_f("DS_NATIVE_COMPARE_SEQ", 0.0) as u64;
    let mut seq_saved = 0u64;
    let mut mains: BTreeMap<u64, Pic> = BTreeMap::new();
    let mut natives: BTreeMap<u64, Pic> = BTreeMap::new();
    let mut st = PStats::default();
    for pic in rx {
        if pic.native {
            natives.insert(pic.tag, pic);
        } else {
            mains.insert(pic.tag, pic);
        }
        let newest = mains.keys().next_back().copied().unwrap_or(0);
        // (Compared once main's pictures of the two flips after are in: its neighbours.)
        let ready: Vec<u64> = natives.keys().copied().filter(|&m| mains.contains_key(&m) && newest >= m + 2).collect();
        for m in ready {
            let n = natives.remove(&m).unwrap();
            let a = &mains[&m];
            if (a.w, a.h) != (n.w, n.h) || a.px.len() != n.px.len() {
                st.sizes += 1;
                continue;
            }
            let d = diff(&a.px, &n.px, a.w, a.h);
            // (Whole pictures gone wrong: a mean of 8/255 or more, and four times the recent
            // pairs' median and 4 more, after one under 2 or twice that median: a block's spike at
            // the title took the checks before the load, run -175807; gameplay's pairs stay 3-6/255,
            // so judged against 2 alone its exposure going wrong never counted, run -202423.)
            let base = {
                let mut v: Vec<f64> = recent.iter().copied().collect();
                v.sort_by(|a, b| a.total_cmp(b));
                v.get(v.len() / 2).copied().unwrap_or(0.0)
            };
            let (bad_at, good_under) = (8.0f64.max(4.0 * base + 4.0), 2.0f64.max(2.0 * base));
            if d.mean >= bad_at && was_good {
                BAD_ONSET.store(m, std::sync::atomic::Ordering::Relaxed);
            }
            if d.mean >= bad_at {
                was_good = false;
            } else if d.mean < good_under {
                was_good = true;
            }
            if d.mean < bad_at {
                recent.push_back(d.mean);
                if recent.len() > 30 {
                    recent.pop_front();
                }
            }
            // (Against main's neighbours: the first pairs, and those worst off.)
            let mut best = (0i64, d.mean, d.worst);
            if st.pairs < 20 || d.worst >= save_t {
                for off in [-2i64, -1, 1, 2] {
                    let Some(o) = mains.get(&((m as i64 + off) as u64)) else { continue };
                    if o.px.len() != n.px.len() {
                        continue;
                    }
                    let e = diff(&o.px, &n.px, o.w, o.h);
                    if e.mean + 0.25 < best.1 {
                        best = (off, e.mean, e.worst);
                    }
                }
                if best.0 != 0 {
                    st.other_flip += 1;
                }
            }
            st.pairs += 1;
            if st.first == 0 {
                st.first = m;
            }
            st.last = m;
            st.sum_mean += d.mean;
            if d.worst > st.worst {
                st.worst = d.worst;
                st.worst_tag = m;
            }
            for (k, t) in [8.0, 16.0, 32.0, 64.0].iter().enumerate() {
                if d.worst >= *t {
                    st.over[k] += 1;
                }
            }
            if let Some(f) = csv.as_mut() {
                let _ = writeln!(f, "{m},{},{},{:.3},{:.2},{},{},{},{},{},{:.3},{:.2},{:.0}", n.shown_at, n.shown_at as i64 - m as i64, d.mean, d.worst, d.at.0, d.at.1, d.over8, d.over32, best.0, best.1, best.2, n.t_ms);
                if st.pairs % 60 == 0 {
                    let _ = f.flush();
                }
            }
            if let Some(dir) = dir.as_ref() {
                if seq_n > 0 && m >= seq_from && seq_saved < seq_n {
                    seq_saved += 1;
                    save(dir.join(format!("seq-{m}.png")), a, &n);
                }
                if st.pairs == 1 {
                    save(dir.join(format!("cmp-{m}-first.png")), a, &n);
                } else if d.worst >= save_t {
                    st.bad += 1;
                    if st.saved < save_max && (st.bad - 1) % save_every == 0 {
                        st.saved += 1;
                        save(dir.join(format!("cmp-{m}.png")), a, &n);
                    }
                } else if sample_every > 0 && st.pairs % sample_every == 0 {
                    save(dir.join(format!("cmp-{m}-at.png")), a, &n);
                }
            }
            if st.pairs % 300 == 0 {
                report(&st);
            }
        }
        // (Native pictures main's never came for, and main's no longer needed.)
        let before = natives.len();
        natives.retain(|&m, _| m + 64 >= newest);
        st.unpaired += (before - natives.len()) as u64;
        mains.retain(|&m, _| m + 64 >= newest);
    }
    if let Some(f) = csv.as_mut() {
        let _ = f.flush();
    }
}

fn report(st: &PStats) {
    let lag: Vec<String> = LAG.iter().enumerate().filter(|(_, v)| v.load(Relaxed) > 0).map(|(k, v)| format!("{}{}: {}", k, if k == 15 { "+" } else { "" }, v.load(Relaxed))).collect();
    crate::info!(
        "native compare: {} pairs (flips {}-{}): mean {:.3}/255 on average; worst block {:.1}/255 (flip {}); pairs with a block 8, 16, 32, 64/255 or more off: {}, {}, {}, {}; {} nearer another flip of main's; {} native pictures without main's, {} of another size; copies: {} main's, {} native, {} failed; the window's lag in flips at main's flips: {} ({} ahead, {} kept an older one, {} main's own picture); tags: {} given, {} passed over, {} missing",
        st.pairs,
        st.first,
        st.last,
        st.sum_mean / st.pairs.max(1) as f64,
        st.worst,
        st.worst_tag,
        st.over[0],
        st.over[1],
        st.over[2],
        st.over[3],
        st.other_flip,
        st.unpaired,
        st.sizes,
        CAP_STATS[0].load(Relaxed),
        CAP_STATS[1].load(Relaxed),
        CAP_STATS[2].load(Relaxed),
        lag.join(", "),
        AHEAD.load(Relaxed),
        KEPT.load(Relaxed),
        MAIN_SHOWN.load(Relaxed),
        TAG_STATS[0].load(Relaxed),
        TAG_STATS[1].load(Relaxed),
        TAG_STATS[2].load(Relaxed)
    );
}
