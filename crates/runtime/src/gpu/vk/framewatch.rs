//! Frame watch (`DS_FRAME_WATCH=1`, control `framewatch 1|0`): each presented frame copied to a
//! 128x72 image (one linear blit of the frame as shown, before the window's scaling) and read
//! back when its presenter slot comes round again; its 16x9 grid of mean brightness (8x8 pixels
//! a cell) is checked against the frames before and after it. A frame whose cells jump against
//! both neighbours while the neighbours agree is a flash: a light or the whole picture wrong for
//! one frame (the user's videos, 2026-11-13: whole rooms lit as by daylight for one frame,
//! light pools at the player's feet blinking). Flashes are logged; every frame's grid goes to
//! `<run dir>/frames-luma.bin` (f32 log time in ms, then 144 cells, row by row) for analysis.
//! `DS_FRAME_WATCH=2` also keeps the last 8 frames at 480x270 and saves the frames before, at
//! and after a flash of 8 cells or more as `flash_<ms>_{a,b,c}.png` (at most 60, or
//! `DS_FRAME_WATCH_SAVES`; from the log time `DS_FRAME_WATCH_FROM` in ms on, when given).
//!
//! `DS_SPIKE_CAP=1` (diagnosis, 2026-11-29: stretched triangles for one or two frames) turns the
//! watch on and keeps the last `SPK_RING` frames at 960x540. A spike is an A B A or A B B A
//! pattern in the grid: at least `SPK_CELLS` cells where the frames outside agree within
//! `SPK_AGREE` and every bad frame differs from both of them by `SPK_JUMP` or more. Its frames, 3
//! before to 2 after, are saved as `spike_<flip>_<frame's flip>_<pre|bad|post>.png` in the run
//! directory (at most `DS_SPIKE_CAP_MAX`, default 40), with one log line naming the cells.
//! Patterns within 90 flips after a `press r3` control and 30 after a `stick` control (camera
//! snaps and turn starts) are ignored (`guard`). Without the variable nothing of this runs.

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::{submit, worker::output_settings::Backend};
use super::present::imgmem::ImgMem;
use ash::vk;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

pub const W: u32 = 128;
pub const H: u32 = 72;
const CELLS_X: usize = 16;
const CELLS_Y: usize = 9;
pub const CELLS: usize = CELLS_X * CELLS_Y;
/// A cell flashes when it differs from both neighbours by this much in the same direction (0-255
/// display values) while they differ from each other by at most `AGREE`.
const JUMP: i32 = 20;
const AGREE: i32 = 10;
/// A frame with this many flashing cells is logged.
const MIN_CELLS: usize = 2;

pub static ON: AtomicBool = AtomicBool::new(false);
/// The flip count of the frame being presented (from the native worker or legacy `videoout`): each
/// recorded frame's goes to `<run dir>/frames-flip.bin` (u64 per frame, in frames-luma.bin's order).
pub static SHOWN_FLIP: AtomicU64 = AtomicU64::new(0);
/// Large flashes' frames saved (`DS_FRAME_WATCH=2`).
pub static SAVE: AtomicBool = AtomicBool::new(false);
const RING: usize = 8;
const RW: u32 = 480;
const RH: u32 = 270;
/// A flash this large saves its frames.
const SAVE_CELLS: usize = 8;
fn save_max() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_FRAME_WATCH_SAVES").ok().and_then(|v| v.parse().ok()).unwrap_or(60))
}

fn save_from() -> f64 {
    static T: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("DS_FRAME_WATCH_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}
/// Frames watched, flash frames, flash frames with a quarter of the picture or more.
pub static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `DS_SPIKE_CAP=1`: spikes' frames saved (see the module notes).
pub static SPIKE: AtomicBool = AtomicBool::new(false);
const SPK_W: u32 = 960;
const SPK_H: u32 = 540;
/// Frames kept (the presenter collects 2 frames behind; a dump spans at most 7).
const SPK_RING: usize = 12;
/// Frames a dump reads back at most: 3 before, 2 bad, 2 after.
const SPK_MAX_FRAMES: usize = 7;
const SPK_CELLS: usize = 3;
const SPK_AGREE: i32 = 8;
const SPK_JUMP: i32 = 20;
/// Spikes found, dumped, ignored by a guard window.
pub static SPIKE_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Flip windows [from, until] in which spikes are ignored (`guard`), the last 16.
static GUARDS: parking_lot::Mutex<VecDeque<(u64, u64)>> = parking_lot::Mutex::new(VecDeque::new());

fn spike_max() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_SPIKE_CAP_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(40))
}

/// Ignores spikes over the next `flips` flips from now (controls that snap or start turning the
/// camera: `press r3`, `stick`). Nothing without `DS_SPIKE_CAP`.
pub fn guard(flips: u64) {
    if !SPIKE.load(Relaxed) {
        return;
    }
    let f = SHOWN_FLIP.load(Relaxed);
    let mut g = GUARDS.lock();
    g.push_back((f, f + flips));
    if g.len() > 16 {
        g.pop_front();
    }
}

/// Per flip counter at recording (`gpu::FRAMES`), the last 16: the vertex programs (code hash) of
/// draws whose read-only vertex-stage buffers cover pages the CPU wrote within the last 2 flips,
/// with their draw counts and how many of those bound a copy taken at the draw (`tune spike_snap`).
static CPU_VERTEX_DRAWS: parking_lot::Mutex<VecDeque<(u64, Vec<(u64, u32, u32)>)>> = parking_lot::Mutex::new(VecDeque::new());

/// Notes such a draw's binding (`DS_SPIKE_CAP` only; the spike lines name them).
pub fn note_cpu_vertex_draw(hash: u64, snapped: bool) {
    let f = crate::gpu::FRAMES.load(Relaxed);
    let mut g = CPU_VERTEX_DRAWS.lock();
    if g.back().is_none_or(|e| e.0 != f) {
        g.push_back((f, Vec::new()));
        if g.len() > 16 {
            g.pop_front();
        }
    }
    let v = &mut g.back_mut().unwrap().1;
    if let Some(e) = v.iter_mut().find(|e| e.0 == hash) {
        e.1 += 1;
        e.2 += snapped as u32;
    } else if v.len() < 64 {
        v.push((hash, 1, snapped as u32));
    }
}

/// The noted programs for recording flips `lo..=hi` (`note_cpu_vertex_draw`), for a log line.
fn cpu_vertex_draws(lo: u64, hi: u64) -> String {
    let g = CPU_VERTEX_DRAWS.lock();
    let parts: Vec<String> = g
        .iter()
        .filter(|e| e.0 >= lo && e.0 <= hi)
        .map(|(f, v)| format!("{f}: {}", v.iter().map(|&(h, n, s)| format!("{h:#018x} x{n}{}", if s > 0 { format!(" ({s} copied)") } else { String::new() })).collect::<Vec<_>>().join(", ")))
        .collect();
    if parts.is_empty() { "none noted".into() } else { parts.join("; ") }
}

fn guarded(lo: u64, hi: u64) -> bool {
    GUARDS.lock().iter().any(|&(a, b)| a <= hi && b >= lo)
}

/// A spike waiting for its frames after the bad ones.
struct SpikePending {
    /// The bad frames' log times (one or two).
    bad: Vec<f64>,
    flip: u64,
    line: String,
}

/// `DS_FRAME_WATCH=1` turns it on at start.
pub fn init_from_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(init_env);
}

fn init_env() {
    match std::env::var("DS_FRAME_WATCH").as_deref() {
        Ok("1") => ON.store(true, Relaxed),
        Ok("2") => {
            ON.store(true, Relaxed);
            SAVE.store(true, Relaxed);
        }
        _ => {}
    }
    if std::env::var("DS_SPIKE_CAP").ok().as_deref() == Some("1") {
        ON.store(true, Relaxed);
        SPIKE.store(true, Relaxed);
    }
}

pub struct Watch {
    backend: Backend,
    image: vk::Image,
    mem: ImgMem,
    /// One read-back buffer per presenter slot, and the log time of the frame recorded into it.
    bufs: Vec<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
    pending: Vec<Option<f64>>,
    pending_flip: Vec<u64>,
    flip_file: Option<std::fs::File>,
    /// Cumulative work sampled as the frame is recorded, two u64 files in frames-flip.bin order.
    pending_work: Vec<[u64; 2]>,
    work_files: [Option<std::fs::File>; 2],
    grids: VecDeque<(f64, [u8; CELLS])>,
    file: Option<std::fs::File>,
    logged: u32,
    /// The last frames at RWxRH (`SAVE`): images, their memory, the log time each holds.
    ring: Vec<(vk::Image, ImgMem)>,
    ring_t: Vec<f64>,
    ring_next: usize,
    /// The kept frames' size (`RW`x`RH`, or `SPK_W`x`SPK_H` with `SPIKE`).
    ring_w: u32,
    ring_h: u32,
    saved: u32,
    /// `SPIKE`: the last frames' log time, flip and grid; a spike waiting for its later frames;
    /// frames to pass before the next spike is looked for; dumps made.
    spk_hist: VecDeque<(f64, u64, [u8; CELLS])>,
    spk_pending: Option<SpikePending>,
    spk_skip: u32,
    spk_dumps: u32,
    /// The saves' command buffer and fence (its own pool), and host buffer for three frames.
    pool: Option<vk::CommandPool>,
    one_shot: Option<(vk::CommandBuffer, vk::Fence)>,
    ring_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
}

unsafe impl Send for Watch {}

fn work_file_names(backend: Backend) -> [&'static str; 2] {
    match backend {
        Backend::Native => ["frames-native-vk-submits.bin", "frames-native-complete-through.bin"],
        Backend::Legacy => ["frames-draws.bin", "frames-leftout.bin"],
    }
}

/// Sums the native queues' Vulkan submit counts and published completion watermarks.
/// With no native queue attached yet, u64::MAX denotes unavailable in both files.
fn native_work(queues: &[submit::rows::QueueSnapshot]) -> [u64; 2] {
    if queues.is_empty() {
        return [u64::MAX; 2];
    }
    [
        queues.iter().map(|q| q.stats.vk_submits).sum(),
        queues.iter().map(|q| q.gauges.complete_through).sum(),
    ]
}

#[cfg(test)]
#[test]
fn native_framewatch_reports_native_queue_work_in_separate_files() {
    use submit::rows::{Gauges, QStats, QueueSnapshot};
    let queue = |name: &str, vk_submits, complete_through| QueueSnapshot {
        queue: name.into(),
        stats: QStats { vk_submits, ..QStats::default() },
        gauges: Gauges { complete_through, ..Gauges::default() },
    };
    assert_eq!(native_work(&[]), [u64::MAX; 2]);
    assert_eq!(native_work(&[queue("gfx", 12, 19), queue("compute", 4, 8)]), [16, 27]);
    assert_eq!(work_file_names(Backend::Native), ["frames-native-vk-submits.bin", "frames-native-complete-through.bin"]);
    assert_eq!(work_file_names(Backend::Legacy), ["frames-draws.bin", "frames-leftout.bin"]);
}

impl Watch {
    pub(crate) fn new(slots: usize, backend: Backend) -> Result<Watch, String> {
        let c = super::ctx();
        unsafe {
            let ici = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D { width: W, height: H, depth: 1 })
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
            let mut bufs = Vec::new();
            for _ in 0..slots {
                bufs.push(c.host_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?);
            }
            let file = crate::run_dir().and_then(|d| std::fs::File::create(d.join("frames-luma.bin")).ok());
            let flip_file = crate::run_dir().and_then(|d| std::fs::File::create(d.join("frames-flip.bin")).ok());
            let work_files = work_file_names(backend)
                .map(|name| crate::run_dir().and_then(|d| std::fs::File::create(d.join(name)).ok()));
            let mut ring = Vec::new();
            let (mut pool, mut one_shot, mut ring_buf) = (None, None, None);
            let spike = SPIKE.load(Relaxed);
            let (ring_w, ring_h, ring_n, read_n) = if spike { (SPK_W, SPK_H, SPK_RING, SPK_MAX_FRAMES) } else { (RW, RH, RING, 3) };
            if SAVE.load(Relaxed) || spike {
                let p = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(vk_lost("vkCreateCommandPool")).map_err(|e| e.to_string())?;
                let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(p).command_buffer_count(1)).map_err(vk_lost("vkAllocateCommandBuffers")).map_err(|e| e.to_string())?[0];
                let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")).map_err(|e| e.to_string())?;
                pool = Some(p);
                one_shot = Some((cmd, fence));
                ring_buf = Some(c.host_buffer(read_n as u64 * (ring_w * ring_h * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?);
                for _ in 0..ring_n {
                    let ici = ici.extent(vk::Extent3D { width: ring_w, height: ring_h, depth: 1 });
                    let img = c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")).map_err(|e| e.to_string())?;
                    let mem = match ImgMem::bind(c, img) {
                        Ok(m) => m,
                        Err(e) => {
                            c.device.destroy_image(img, None);
                            return Err(e);
                        }
                    };
                    ring.push((img, mem));
                }
            }
            crate::info!(
                "frame watch: on (each presented frame's 16x9 brightness grid; one-frame flashes logged; frames-luma.bin{}{})",
                if SAVE.load(Relaxed) { "; large flashes' frames saved" } else { "" },
                if spike { "; spikes' frames saved at 960x540 (`DS_SPIKE_CAP`)" } else { "" }
            );
            Ok(Watch {
                backend,
                image,
                mem,
                bufs,
                pending: vec![None; slots],
                pending_flip: vec![0; slots],
                flip_file,
                pending_work: vec![[0; 2]; slots],
                work_files,
                grids: VecDeque::new(),
                file,
                logged: 0,
                ring_t: vec![-1.0; ring.len()],
                ring,
                ring_next: 0,
                ring_w,
                ring_h,
                saved: 0,
                spk_hist: VecDeque::new(),
                spk_pending: None,
                spk_skip: 0,
                spk_dumps: 0,
                pool,
                one_shot,
                ring_buf,
            })
        }
    }

    /// Records the copy of `src` (in `layout`, `w`x`h`) for presenter slot `slot`.
    ///
    /// # Safety
    /// `cmd` is recording; `src` is valid in `layout` until the command buffer completes.
    pub unsafe fn record(&mut self, cmd: vk::CommandBuffer, slot: usize, src: vk::Image, layout: vk::ImageLayout, w: u32, h: u32, ordinal: Option<u64>) {
        let c = super::ctx();
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range);
        let to_src = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(range);
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let region = vk::ImageBlit {
            src_subresource: layers,
            src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: w as i32, y: h as i32, z: 1 }],
            dst_subresource: layers,
            dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: W as i32, y: H as i32, z: 1 }],
        };
        let copy = vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width: W, height: H, depth: 1 });
        let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
            c.device.cmd_blit_image(cmd, src, layout, self.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
            c.device.cmd_copy_image_to_buffer(cmd, self.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.bufs[slot].0, &[copy]);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
        }
        let t = crate::log::elapsed_ms();
        if !self.ring.is_empty() {
            let i = self.ring_next % self.ring.len();
            self.ring_next += 1;
            let img = self.ring[i].0;
            let rd = vk::ImageMemoryBarrier::default().image(img).subresource_range(range);
            let to_dst = rd
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            let to_src = rd
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            let region = vk::ImageBlit { dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: self.ring_w as i32, y: self.ring_h as i32, z: 1 }], ..region };
            unsafe {
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
                c.device.cmd_blit_image(cmd, src, layout, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR);
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
            }
            self.ring_t[i] = t;
        }
        self.pending[slot] = Some(t);
        self.pending_flip[slot] = match ordinal {
            Some(ordinal) => {
                SHOWN_FLIP.store(ordinal, Relaxed);
                ordinal
            }
            None if self.backend == Backend::Legacy => SHOWN_FLIP.load(Relaxed),
            None => 0,
        };
        self.pending_work[slot] = match self.backend {
            Backend::Native => native_work(submit::snapshot().as_deref().unwrap_or_default()),
            Backend::Legacy => [
                crate::gpu::cp::DRAWS.load(Relaxed),
                crate::gpu::exec::draw::ASYNC_GFX_STATS[0].load(Relaxed) + crate::gpu::exec::draw::INLINE_STATS[2].load(Relaxed),
            ],
        };
    }

    /// Saves the kept frames at the log times `times` (`SAVE`) as `flash_<ms>_<tag>.png`: copied
    /// to a host buffer with the watch's own command buffer (their frames' command buffers are
    /// done: collected frames are), written on a thread.
    fn save(&mut self, at: f64, times: [(f64, char); 3]) {
        let ts: Vec<f64> = times.iter().map(|&(t, _)| t).collect();
        let Some(dir) = crate::run_dir() else { return };
        let Some(frames) = self.read_ring(&ts) else { return };
        if frames.len() < 3 {
            return;
        }
        let (w, h) = (self.ring_w, self.ring_h);
        for (k, px) in frames {
            let path = dir.join(format!("flash_{:.0}_{}.png", at, times[k].1));
            let _ = std::thread::Builder::new().name("flash-shot".into()).spawn(move || {
                let _ = std::fs::write(&path, crate::gpu::png::encode(w, h, &px));
            });
        }
        self.saved += 1;
    }

    /// The kept frames recorded at the log times `times` (their frames collected, so their
    /// copies are done), read back with the watch's own command buffer: (index in `times`,
    /// RGBA pixels) for each one still kept. None when the read-back failed.
    fn read_ring(&mut self, times: &[f64]) -> Option<Vec<(usize, Vec<u8>)>> {
        let c = super::ctx();
        let (Some((cmd, fence)), Some(&(buf, _, ptr))) = (self.one_shot, self.ring_buf.as_ref()) else { return None };
        let room = if SPIKE.load(Relaxed) { SPK_MAX_FRAMES } else { 3 };
        let mut found = Vec::new();
        for (k, &t) in times.iter().enumerate() {
            if let Some(i) = self.ring_t.iter().position(|&x| x == t) {
                if found.len() < room {
                    found.push((self.ring[i].0, k));
                }
            }
        }
        if found.is_empty() {
            return Some(Vec::new());
        }
        let (w, h) = (self.ring_w, self.ring_h);
        let bytes = (w * h * 4) as u64;
        unsafe {
            if c.device.reset_fences(&[fence]).map_err(vk_lost("vkResetFences")).is_err() || c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(vk_lost("vkResetCommandBuffer")).is_err() {
                return None;
            }
            c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).ok();
            let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
            for (n, (img, _)) in found.iter().enumerate() {
                let copy = vk::BufferImageCopy::default().buffer_offset(n as u64 * bytes).image_subresource(layers).image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                c.device.cmd_copy_image_to_buffer(cmd, *img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[copy]);
            }
            let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
            c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).ok();
            if c.submit(cmd, &[], &[], fence).is_err() || c.device.wait_for_fences(&[fence], true, 2_000_000_000).map_err(vk_lost("vkWaitForFences")).is_err() {
                crate::warn!("frame watch: the kept frames could not be read back");
                return None;
            }
            Some(found.iter().enumerate().map(|(n, &(_, k))| (k, std::slice::from_raw_parts(ptr.add((n as u64 * bytes) as usize), bytes as usize).to_vec())).collect())
        }
    }

    /// `SPIKE`: notes the collected frame and looks for an A B A or A B B A pattern in the last
    /// four grids; a spike found waits for its two later frames, then its frames are saved.
    fn spike_step(&mut self, t: f64, flip: u64, grid: [u8; CELLS]) {
        self.spk_hist.push_back((t, flip, grid));
        if self.spk_hist.len() > SPK_RING {
            self.spk_hist.pop_front();
        }
        if let Some(p) = self.spk_pending.as_ref() {
            let last = *p.bad.last().unwrap_or(&-1.0);
            match self.spk_hist.iter().position(|e| e.0 == last) {
                Some(pos) if self.spk_hist.len() - 1 - pos >= 2 => {
                    let p = self.spk_pending.take().unwrap();
                    self.spike_dump(p);
                    self.spk_skip = 2;
                }
                Some(_) => {}
                None => self.spk_pending = None,
            }
            return;
        }
        if self.spk_skip > 0 {
            self.spk_skip -= 1;
            return;
        }
        let n = self.spk_hist.len();
        if n < 4 {
            return;
        }
        let g: Vec<&(f64, u64, [u8; CELLS])> = self.spk_hist.range(n - 4..).collect();
        // Cells where the outer frames `a`, `z` agree and every bad frame jumps against both:
        // (cell, the first bad frame's smaller jump, signed).
        let cells = |a: &[u8; CELLS], bad: &[&[u8; CELLS]], z: &[u8; CELLS]| -> Vec<(usize, i32)> {
            (0..CELLS)
                .filter_map(|k| {
                    let (pa, pz) = (a[k] as i32, z[k] as i32);
                    if (pa - pz).abs() > SPK_AGREE {
                        return None;
                    }
                    let mut first = 0;
                    for (j, b) in bad.iter().enumerate() {
                        let v = b[k] as i32;
                        let (d1, d2) = (v - pa, v - pz);
                        if d1.abs().min(d2.abs()) < SPK_JUMP {
                            return None;
                        }
                        if j == 0 {
                            first = if d1.abs() <= d2.abs() { d1 } else { d2 };
                        }
                    }
                    Some((k, first))
                })
                .collect()
        };
        // Two bad frames (g[1], g[2]) first, then one (g[2] between g[1] and g[3]).
        let two = cells(&g[0].2, &[&g[1].2, &g[2].2], &g[3].2);
        let (found, bad, lo, hi) = if two.len() >= SPK_CELLS {
            (two, vec![g[1].0, g[2].0], g[0].1, g[3].1)
        } else {
            let one = cells(&g[1].2, &[&g[2].2], &g[3].2);
            if one.len() < SPK_CELLS {
                return;
            }
            (one, vec![g[2].0], g[1].1, g[3].1)
        };
        let event_flip = if bad.len() == 2 { g[1].1 } else { g[2].1 };
        if guarded(lo, hi) {
            SPIKE_STATS[2].fetch_add(1, Relaxed);
            self.spk_skip = 2;
            return;
        }
        SPIKE_STATS[0].fetch_add(1, Relaxed);
        let list: Vec<String> = found.iter().map(|&(k, d)| format!("r{}c{} {:+}", k / CELLS_X, k % CELLS_X, d)).collect();
        let mut line = format!(
            "spike cap: a {}-frame spike at flip {event_flip} (flips {lo}..{hi}): {} of {CELLS} cells jumped (row, column, levels against the outer frames): {}",
            bad.len(),
            found.len(),
            list.join(", "),
        );
        if self.backend == Backend::Legacy {
            let programs = cpu_vertex_draws(event_flip.saturating_sub(4), event_flip + bad.len() as u64);
            line.push_str(&format!("; vertex programs reading pages the CPU wrote within 2 flips, by recording flip: {programs}"));
        }
        if self.spk_dumps >= spike_max() {
            if SPIKE_STATS[0].load(Relaxed) <= 200 {
                crate::info!("{line} (not saved: {} dumps made)", self.spk_dumps);
            }
            self.spk_skip = 2;
            return;
        }
        // (`tune draw_trace`: the ring's draws around the spike are copied now; the dump is some flips away.)
        crate::gpu::drawtrace::freeze(event_flip, event_flip.saturating_sub(3), event_flip + bad.len() as u64 + 1);
        self.spk_pending = Some(SpikePending { bad, flip: event_flip, line });
    }

    /// Saves a spike's frames, 3 before its first bad frame to 2 after its last.
    fn spike_dump(&mut self, p: SpikePending) {
        let (Some(&first), Some(&last)) = (p.bad.first(), p.bad.last()) else { return };
        let (Some(i0), Some(i1)) = (self.spk_hist.iter().position(|e| e.0 == first), self.spk_hist.iter().position(|e| e.0 == last)) else { return };
        let span: Vec<(f64, u64, &str)> = (i0.saturating_sub(3)..=(i1 + 2).min(self.spk_hist.len() - 1))
            .map(|i| {
                let (t, f, _) = self.spk_hist[i];
                (t, f, if i < i0 { "pre" } else if i <= i1 { "bad" } else { "post" })
            })
            .collect();
        let times: Vec<f64> = span.iter().map(|s| s.0).collect();
        let Some(dir) = crate::run_dir() else { return };
        let Some(frames) = self.read_ring(&times) else { return };
        let (w, h) = (self.ring_w, self.ring_h);
        let mut names = Vec::new();
        for (k, px) in frames {
            let name = format!("spike_{}_{}_{}.png", p.flip, span[k].1, span[k].2);
            let path = dir.join(&name);
            names.push(name);
            let _ = std::thread::Builder::new().name("spike-shot".into()).spawn(move || {
                let _ = std::fs::write(&path, crate::gpu::png::encode(w, h, &px));
            });
        }
        // (`tune draw_trace`: the draws with a volatile input of recording flips event-3 to event+1 (and the
        // spike's own frames), inputs whose hashes disagree first.)
        let mut draws = String::new();
        if self.backend == Backend::Legacy
            && let Some(text) = crate::gpu::drawtrace::dump(p.flip, p.flip.saturating_sub(3), p.flip + p.bad.len() as u64 + 1)
        {
            let name = format!("spike_{}_draws.txt", p.flip);
            if std::fs::write(dir.join(&name), text).is_ok() {
                draws = format!(" and {name}");
            }
        }
        self.spk_dumps += 1;
        SPIKE_STATS[1].fetch_add(1, Relaxed);
        crate::info!("{}; dump {} saved {} frames ({}){draws}", p.line, self.spk_dumps, names.len(), names.join(" "));
    }

    /// Reads slot `slot`'s copy (its fence waited for) and checks the frame before it.
    pub fn collect(&mut self, slot: usize) {
        let Some(t) = self.pending[slot].take() else { return };
        let px = unsafe { std::slice::from_raw_parts(self.bufs[slot].2, (W * H * 4) as usize) };
        let mut grid = [0u8; CELLS];
        for cy in 0..CELLS_Y {
            for cx in 0..CELLS_X {
                let mut sum = 0u32;
                for y in cy * 8..cy * 8 + 8 {
                    for x in cx * 8..cx * 8 + 8 {
                        let i = (y * W as usize + x) * 4;
                        // Rec. 709 weights on the display values.
                        sum += (px[i] as u32 * 54 + px[i + 1] as u32 * 183 + px[i + 2] as u32 * 19) >> 8;
                    }
                }
                grid[cy * CELLS_X + cx] = (sum / 64) as u8;
            }
        }
        STATS[0].fetch_add(1, Relaxed);
        if self.backend == Backend::Legacy {
            super::super::exec::outlier_note(t, self.pending_flip[slot]);
        }
        if let Some(f) = self.file.as_mut() {
            let mut rec = Vec::with_capacity(4 + CELLS);
            rec.extend_from_slice(&(t as f32).to_le_bytes());
            rec.extend_from_slice(&grid);
            let _ = f.write_all(&rec);
        }
        if let Some(f) = self.flip_file.as_mut() {
            let _ = f.write_all(&self.pending_flip[slot].to_le_bytes());
        }
        for (file, value) in self.work_files.iter_mut().zip(self.pending_work[slot]) {
            if let Some(file) = file {
                let _ = file.write_all(&value.to_le_bytes());
            }
        }
        if SPIKE.load(Relaxed) {
            self.spike_step(t, self.pending_flip[slot], grid);
        }
        self.grids.push_back((t, grid));
        if self.grids.len() > 3 {
            self.grids.pop_front();
        }
        if self.grids.len() == 3 {
            let (a, (tm, m), b) = (self.grids[0].1, self.grids[1], self.grids[2].1);
            let mut n = 0;
            let mut sign = 0i32;
            let mut worst = 0i32;
            for k in 0..CELLS {
                let (p, q, r) = (a[k] as i32, m[k] as i32, b[k] as i32);
                let (d1, d2) = (q - p, q - r);
                if d1.signum() == d2.signum() && d1.abs() >= JUMP && d2.abs() >= JUMP && (p - r).abs() <= AGREE {
                    n += 1;
                    sign += d1.signum();
                    worst = worst.max(d1.abs().min(d2.abs()));
                }
            }
            if n >= MIN_CELLS {
                STATS[1].fetch_add(1, Relaxed);
                if n >= CELLS / 4 {
                    STATS[2].fetch_add(1, Relaxed);
                }
                if n >= 20 && self.backend == Backend::Legacy {
                    super::super::drawring::dump(tm);
                    let l = super::super::exec::worker_progs_line();
                    if !l.is_empty() {
                        crate::info!("{}", l.trim_end());
                    }
                }
                if n >= SAVE_CELLS && SAVE.load(Relaxed) && !self.ring.is_empty() && self.saved < save_max() && tm >= save_from() {
                    let times = [(self.grids[0].0, 'a'), (tm, 'b'), (self.grids[2].0, 'c')];
                    self.save(tm, times);
                }
                if self.logged < 300 {
                    self.logged += 1;
                    crate::info!(
                        "frame watch: a {} flash at {:.0} ms: {n} of {CELLS} cells for one frame (up to {worst} levels against both neighbours)",
                        if sign >= 0 { "bright" } else { "dark" },
                        tm
                    );
                }
            }
        }
    }

    pub fn destroy(self) {
        let c = super::ctx();
        unsafe {
            for (b, m, _) in self.bufs {
                c.device.destroy_buffer(b, None);
                c.device.unmap_memory(m);
                c.device.free_memory(m, None);
            }
            c.device.destroy_image(self.image, None);
            self.mem.release(c, self.image);
            for (i, m) in self.ring {
                c.device.destroy_image(i, None);
                m.release(c, i);
            }
            if let Some((_, f)) = self.one_shot {
                c.device.destroy_fence(f, None);
            }
            if let Some(p) = self.pool {
                c.device.destroy_command_pool(p, None);
            }
            if let Some((b, m, _)) = self.ring_buf {
                c.device.destroy_buffer(b, None);
                c.device.unmap_memory(m);
                c.device.free_memory(m, None);
            }
        }
    }
}

/// The watch without a window (headless runs): its own command buffers and fences, one per
/// slot, on the main queue after the frame's work (the display buffer `image`, in `layout`).
struct Headless {
    watch: Watch,
    pool: vk::CommandPool,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    n: usize,
}

unsafe impl Send for Headless {}

static HEADLESS: parking_lot::Mutex<Option<Headless>> = parking_lot::Mutex::new(None);
static HEADLESS_FAILED: AtomicBool = AtomicBool::new(false);

/// A flipped frame while no presenter runs (`present::present` without a window).
pub(crate) fn headless(backend: Backend, ordinal: Option<u64>, image: vk::Image, layout: vk::ImageLayout, w: u32, h: u32) {
    if !ON.load(Relaxed) || HEADLESS_FAILED.load(Relaxed) {
        return;
    }
    let c = super::ctx();
    let mut g = HEADLESS.lock();
    if g.is_none() {
        let made = (|| -> Result<Headless, String> {
            unsafe {
                let pool = c
                    .device
                    .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(vk_lost("vkCreateCommandPool"))
                    .map_err(|e| e.to_string())?;
                let cmds = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2)).map_err(vk_lost("vkAllocateCommandBuffers")).map_err(|e| e.to_string())?;
                let mut fences = Vec::new();
                for _ in 0..2 {
                    fences.push(c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(vk_lost("vkCreateFence")).map_err(|e| e.to_string())?);
                }
                Ok(Headless { watch: Watch::new(2, backend)?, pool, cmds, fences, n: 0 })
            }
        })();
        match made {
            Ok(hd) => {
                crate::info!("frame watch: without a window (its own command buffers after each flipped frame)");
                *g = Some(hd);
            }
            Err(e) => {
                crate::warn!("frame watch: unavailable without a window ({e})");
                HEADLESS_FAILED.store(true, Relaxed);
                return;
            }
        }
    }
    let hd = g.as_mut().unwrap();
    let slot = hd.n % 2;
    hd.n += 1;
    unsafe {
        if c.device.wait_for_fences(&[hd.fences[slot]], true, 2_000_000_000).map_err(vk_lost("vkWaitForFences")).is_err() {
            return;
        }
        hd.watch.collect(slot);
        let cmd = hd.cmds[slot];
        if c.device.reset_fences(&[hd.fences[slot]]).map_err(vk_lost("vkResetFences")).is_err() || c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(vk_lost("vkResetCommandBuffer")).is_err() {
            return;
        }
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).ok();
        // The frame's writes (earlier on this queue) before the copy reads it.
        let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        hd.watch.record(cmd, slot, image, layout, w, h, ordinal);
        c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).ok();
        if c.submit(cmd, &[], &[], hd.fences[slot]).is_err() {
            HEADLESS_FAILED.store(true, Relaxed);
        }
    }
    let _ = hd.pool;
}

/// Status line.
pub fn line() -> String {
    let n = STATS[0].load(Relaxed);
    if n == 0 {
        return String::new();
    }
    let mut s = format!("    frame watch: {n} frames watched, {} one-frame flashes ({} over a quarter of the picture)\n", STATS[1].load(Relaxed), STATS[2].load(Relaxed));
    if SPIKE.load(Relaxed) {
        s.push_str(&format!(
            "    spike cap (`DS_SPIKE_CAP`): {} one- or two-frame spikes, {} dumped, {} ignored after camera controls\n",
            SPIKE_STATS[0].load(Relaxed),
            SPIKE_STATS[1].load(Relaxed),
            SPIKE_STATS[2].load(Relaxed)
        ));
    }
    s
}
