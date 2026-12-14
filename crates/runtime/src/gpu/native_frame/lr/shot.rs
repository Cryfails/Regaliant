//! Piece rshot: the headless picture for the live replay.
//!
//! `shot_image` is the one shot function: the present worker's `nshot` and the replay's [`ShotSink`] both call it (the body moved here from
//! `worker.rs`, behaviour unchanged). It reads the native present image a [`Ticket`] names (the live engine's copy of the display buffer, left in
//! GENERAL by `livepresent`), converts it by its display format (`offscreen::display_rgba8`) and writes a PNG.
//!
//! The device side is split in two so the sink can keep the ring's order: `submit` records and submits the copy-to-buffer (the queue runs it after
//! the flip's own copy batch and before any later copy into the same ring image, because submissions to one queue start in order; the reader
//! calls the sink after the flip's batch is submitted, `livepresent.rs`), and the returned finish closure waits for the fence and reads the
//! bytes. The finish, the PNG encode and the file write run on the sink's own thread: the reader never waits.
//!
//! Cost: none in a boot (the sink is the player's only). Per flip with a ticket, on the reader's thread: one host buffer (width x height x 4
//! bytes), one command buffer and fence, one submit (all small, no wait); on the sink thread: one fence wait, one pass over the pixels, one PNG
//! encode and one file write. A flip with no ticket costs one atomic add.

use super::super::livepresent::Ticket;
use super::super::offscreen::{self, DisplayLayout};
use super::super::present::{self, FlipSink};
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::vk::ctx;
use ash::vk as avk;
use parking_lot::{Condvar, Mutex};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;

/// What a submitted read gives when it is waited for: the device's bytes, 4 a pixel, row after row.
pub(crate) type Finish = Box<dyn FnOnce() -> Result<Vec<u8>, String> + Send>;

/// The device calls of a shot (a fake in the tests).
pub(crate) trait ShotOps: Send + Sync {
    /// Reads the ticket's image into a host buffer: records and submits the copy, and returns what waits for it and returns the bytes. Does not
    /// wait itself.
    fn submit(&self, t: &Ticket) -> Result<Finish, String>;
}

/// The image's bytes converted and encoded: the PNG of a display buffer in `layout`.
pub(crate) fn png_of(layout: DisplayLayout, raw: &[u8], width: u32, height: u32) -> Vec<u8> {
    crate::gpu::png::encode(width, height, &offscreen::display_rgba8(layout, raw, width, height))
}

/// The picture of a ticket's image: the display conversion with what the ticket's output asks of the present's output pass (the sRGB
/// encode, the red-blue swap), done on the CPU here (a test-side picture; the worker does it in the output pass). A picture has no
/// linear swapchain: a ticket shown in `EXTENDED_SRGB_LINEAR_EXT` is encoded as the SDR picture of its linear values; an HDR10 ticket's
/// PQ values are written as they are.
pub(crate) fn png_of_ticket(layout: DisplayLayout, raw: &[u8], t: &Ticket) -> Vec<u8> {
    crate::gpu::png::encode(t.width, t.height, &offscreen::display_rgba8_with(layout, raw, t.width, t.height, t.output.encode_srgb || t.output.space == avk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT, t.output.swap_rb))
}

/// `submit` through `ops`, with the format check first (before any device work): the phase that runs on the caller's thread.
fn submit_with(ops: &dyn ShotOps, t: &Ticket) -> Result<(DisplayLayout, Finish), String> {
    let layout = DisplayLayout::of(avk::Format::from_raw(t.format)).ok_or("not a display format")?;
    Ok((layout, ops.submit(t)?))
}

/// The second phase: waits for the read, converts, encodes, writes.
fn finish_to(layout: DisplayLayout, finish: Finish, t: &Ticket, path: &Path) -> Result<(), String> {
    let raw = finish()?;
    std::fs::write(path, png_of_ticket(layout, &raw, t)).map_err(|e| format!("{}: {e}", path.display()))
}

/// `nshot`'s function: the ticket's image read back, converted by its display format and written as a PNG at `path`. Its own command pool,
/// one copy to a host buffer, waits on its own fence (the caller's thread waits; the reader never calls it).
pub(crate) fn shot_image(t: &Ticket, path: &Path) -> Result<(), String> {
    let ops = VkShotOps::new();
    let (layout, finish) = submit_with(&ops, t)?;
    finish_to(layout, finish, t, path)
}

// ---------------------------------------------------------------------------------------------
// The device side
// ---------------------------------------------------------------------------------------------

/// A command pool: externally synchronised, so one lock covers the allocation (reader thread) and the free (sink thread).
struct Pool {
    pool: Mutex<Option<avk::CommandPool>>,
    /// A read whose wait failed may still be writing: the pool and its buffer are kept for the process.
    leaked: std::sync::atomic::AtomicBool,
}

pub(crate) struct VkShotOps {
    pool: Arc<Pool>,
}

impl VkShotOps {
    pub(crate) fn new() -> Self {
        Self { pool: Arc::new(Pool { pool: Mutex::new(None), leaked: Default::default() }) }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        if self.leaked.load(Ordering::Relaxed) {
            return;
        }
        if let Some(p) = self.pool.get_mut().take() {
            unsafe { ctx().device.destroy_command_pool(p, None) };
        }
    }
}

struct SendPtr(*mut u8);
// (The mapped host memory of a buffer only this shot owns.)
unsafe impl Send for SendPtr {}

impl ShotOps for VkShotOps {
    fn submit(&self, t: &Ticket) -> Result<Finish, String> {
        let c = ctx();
        let bpp = DisplayLayout::of(avk::Format::from_raw(t.format)).map_or(4, |l| l.bytes_per_pixel());
        let bytes = bpp * t.width as u64 * t.height as u64;
        let (buf, mem, ptr) = c.host_buffer(bytes, avk::BufferUsageFlags::TRANSFER_DST)?;
        let free_buf = || unsafe {
            c.device.destroy_buffer(buf, None);
            c.device.free_memory(mem, None);
        };
        let image = <avk::Image as avk::Handle>::from_raw(t.image);
        let pool = {
            let mut g = self.pool.pool.lock();
            match *g {
                Some(p) => p,
                None => {
                    let made = unsafe {
                        c.device.create_command_pool(&avk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(vk_lost("vkCreateCommandPool"))
                    };
                    match made {
                        Ok(p) => {
                            *g = Some(p);
                            p
                        }
                        Err(e) => {
                            free_buf();
                            return Err(format!("shot pool: {e}"));
                        }
                    }
                }
            }
        };
        let cmd = {
            let _g = self.pool.pool.lock();
            unsafe { c.device.allocate_command_buffers(&avk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(vk_lost("vkAllocateCommandBuffers")) }
        };
        let cmd = match cmd {
            Ok(v) => v[0],
            Err(e) => {
                free_buf();
                return Err(format!("shot cmd: {e}"));
            }
        };
        let fence = match unsafe { c.device.create_fence(&avk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")) } {
            Ok(f) => f,
            Err(e) => {
                let _g = self.pool.pool.lock();
                unsafe { c.device.free_command_buffers(pool, &[cmd]) };
                free_buf();
                return Err(format!("shot fence: {e}"));
            }
        };
        let submitted = (|| unsafe {
            c.device.begin_command_buffer(cmd, &avk::CommandBufferBeginInfo::default().flags(avk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).map_err(|e| format!("begin: {e}"))?;
            // (The same barrier the present's blit takes: the copy's writes visible, GENERAL kept.)
            super::super::worker::barrier(cmd, image, avk::ImageLayout::GENERAL, avk::ImageLayout::GENERAL);
            let region = avk::BufferImageCopy::default()
                .image_subresource(avk::ImageSubresourceLayers { aspect_mask: avk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(avk::Extent3D { width: t.width, height: t.height, depth: 1 });
            c.device.cmd_copy_image_to_buffer(cmd, image, avk::ImageLayout::GENERAL, buf, &[region]);
            c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).map_err(|e| format!("end: {e}"))?;
            c.submit(cmd, &[], &[], fence)
        })();
        if let Err(e) = submitted {
            // (Nothing was submitted: everything is ours to free.)
            unsafe { c.device.destroy_fence(fence, None) };
            let _g = self.pool.pool.lock();
            unsafe { c.device.free_command_buffers(pool, &[cmd]) };
            free_buf();
            return Err(e);
        }
        let pool_state = self.pool.clone();
        let ptr = SendPtr(ptr);
        Ok(Box::new(move || {
            let c = ctx();
            let ptr = ptr;
            let waited = unsafe { c.device.wait_for_fences(&[fence], true, present::FENCE_WAIT.as_nanos() as u64).map_err(vk_lost("vkWaitForFences")) };
            if let Err(e) = waited {
                // (A buffer the device may still write is kept when the wait failed, and so is its pool.)
                pool_state.leaked.store(true, Ordering::Relaxed);
                return Err(format!("shot fence wait: {e}"));
            }
            let raw = unsafe { std::slice::from_raw_parts(ptr.0, bytes as usize) }.to_vec();
            unsafe { c.device.destroy_fence(fence, None) };
            {
                let _g = pool_state.pool.lock();
                unsafe { c.device.free_command_buffers(pool, &[cmd]) };
            }
            unsafe {
                c.device.destroy_buffer(buf, None);
                c.device.free_memory(mem, None);
            }
            Ok(raw)
        }))
    }
}

// ---------------------------------------------------------------------------------------------
// The sink
// ---------------------------------------------------------------------------------------------

/// What the sink has counted so far.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShotCounts {
    /// Flips that came with a ticket.
    pub ticketed: u64,
    /// Flips that came with no ticket: the live present made no new picture for them (its own counters name why: `present_not_written`,
    /// `display_transfer`, `present_ring_failed`, `present_no_command_buffer`), so nothing is written.
    pub no_ticket: u64,
    /// Flips that came while no picture was wanted (`set_frame(None)`: a frame a later one follows): counted only, whatever their ticket.
    pub unwanted: u64,
    /// Pictures written.
    pub written: u64,
    /// Pictures that failed, with the reason.
    pub failed: Vec<String>,
}

/// The frame word that means no picture is wanted.
const NO_PICTURE: u64 = u64::MAX;

struct Job {
    layout: DisplayLayout,
    finish: Finish,
    ticket: Ticket,
    path: PathBuf,
}

struct Shared {
    counts: Mutex<ShotCounts>,
    /// Jobs sent to the thread and not yet finished.
    open: Mutex<u64>,
    idle: Condvar,
}

/// A `FlipSink` with no window: at a flip with a ticket it writes the live present copy of the display surface as `native-<frame>.png` in `dir`.
/// Several flips of one frame write the same file in order (the last wins). The reader's call only submits a small copy and hands the rest to
/// the sink's thread.
pub struct ShotSink {
    dir: PathBuf,
    /// The frame the next flips are written under; `NO_PICTURE`: none is wanted.
    frame: AtomicU64,
    ops: Box<dyn ShotOps>,
    shared: Arc<Shared>,
    tx: Mutex<Option<mpsc::Sender<Job>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl ShotSink {
    /// A sink on the process's Vulkan device, writing into `dir` (made if missing).
    pub fn new(dir: PathBuf) -> Result<Arc<ShotSink>, String> {
        Self::with_ops(dir, Box::new(VkShotOps::new()))
    }

    pub(crate) fn with_ops(dir: PathBuf, ops: Box<dyn ShotOps>) -> Result<Arc<ShotSink>, String> {
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let shared = Arc::new(Shared { counts: Mutex::new(ShotCounts::default()), open: Mutex::new(0), idle: Condvar::new() });
        let (tx, rx) = mpsc::channel::<Job>();
        let sh = shared.clone();
        let thread = std::thread::Builder::new()
            .name("native-frame-shot".into())
            .spawn(move || {
                for job in rx {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| finish_to(job.layout, job.finish, &job.ticket, &job.path)))
                        .unwrap_or_else(|_| Err("the shot thread panicked".into()));
                    {
                        let mut c = sh.counts.lock();
                        match r {
                            Ok(()) => c.written += 1,
                            Err(e) => c.failed.push(format!("{}: {e}", job.path.display())),
                        }
                    }
                    let mut open = sh.open.lock();
                    *open -= 1;
                    if *open == 0 {
                        sh.idle.notify_all();
                    }
                }
            })
            .map_err(|e| format!("shot thread not started: {e}"))?;
        Ok(Arc::new(ShotSink { dir, frame: AtomicU64::new(0), ops, shared, tx: Mutex::new(Some(tx)), thread: Mutex::new(Some(thread)) }))
    }

    /// The frame number the next flips are written under (`native-<frame>.png`); `None`: no picture is wanted (a frame of a session that
    /// a later frame follows): the flips are counted (`ShotCounts::unwanted`) and nothing is submitted or written. `set_frame(3)` and
    /// `set_frame(Some(3))` are the same. The number `u64::MAX` is not a frame (it means none).
    pub fn set_frame(&self, frame: impl Into<Option<u64>>) {
        self.frame.store(frame.into().unwrap_or(NO_PICTURE), Ordering::Relaxed);
    }

    /// The file a flip of frame `frame` writes.
    pub fn path_of(&self, frame: u64) -> PathBuf {
        self.dir.join(format!("native-{frame}.png"))
    }

    /// Waits until every picture handed to the thread is written or has failed (a condition, not a clock: each read is bounded by its own fence
    /// wait) and returns the counts.
    pub fn wait_written(&self) -> ShotCounts {
        let mut open = self.shared.open.lock();
        while *open != 0 {
            self.shared.idle.wait(&mut open);
        }
        drop(open);
        self.counts()
    }

    pub fn counts(&self) -> ShotCounts {
        self.shared.counts.lock().clone()
    }
}

impl Drop for ShotSink {
    fn drop(&mut self) {
        self.tx.lock().take();
        if let Some(t) = self.thread.lock().take() {
            t.join().ok();
        }
    }
}

impl FlipSink for ShotSink {
    fn flip(&self, ordinal: u64, address: u64, width: u32, height: u32, format: u32) {
        self.flip_with(ordinal, address, width, height, format, None);
    }

    fn flip_with(&self, _ordinal: u64, _address: u64, _width: u32, _height: u32, _format: u32, ticket: Option<Ticket>) {
        let frame = self.frame.load(Ordering::Relaxed);
        if frame == NO_PICTURE {
            self.shared.counts.lock().unwanted += 1;
            return;
        }
        let Some(mut ticket) = ticket else {
            self.shared.counts.lock().no_ticket += 1;
            return;
        };
        let path = self.path_of(frame);
        self.shared.counts.lock().ticketed += 1;
        match submit_with(&*self.ops, &ticket) {
            Ok((layout, finish)) => {
                // The read is already queued. Only the host buffer and the output metadata are needed on the shot thread.
                ticket.lease = None;
                *self.shared.open.lock() += 1;
                let sent = self.tx.lock().as_ref().map(|tx| tx.send(Job { layout, finish, ticket, path: path.clone() }).is_ok()).unwrap_or(false);
                if !sent {
                    *self.shared.open.lock() -= 1;
                    self.shared.counts.lock().failed.push(format!("{}: the shot thread is gone", path.display()));
                }
            }
            Err(e) => self.shared.counts.lock().failed.push(format!("{}: {e}", path.display())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A ticket whose image is read by `Fake` (no device in the unit tests): the image's texels are the fake's `raw`.
    struct Fake {
        raw: Vec<u8>,
        calls: AtomicUsize,
        fail: bool,
    }

    impl Fake {
        fn new(raw: Vec<u8>) -> Arc<Fake> {
            Arc::new(Fake { raw, calls: AtomicUsize::new(0), fail: false })
        }
    }

    struct Ops(Arc<Fake>);

    impl ShotOps for Ops {
        fn submit(&self, _t: &Ticket) -> Result<Finish, String> {
            self.0.calls.fetch_add(1, Ordering::Relaxed);
            if self.0.fail {
                return Err("fake submit failed".into());
            }
            let raw = self.0.raw.clone();
            Ok(Box::new(move || Ok(raw)))
        }
    }

    fn ticket(format: avk::Format, w: u32, h: u32) -> Ticket {
        Ticket { image: 0, format: format.as_raw(), width: w, height: h, index: 0, output: crate::gpu::vk::present::Output::SDR, lease: None }
    }

    fn word(a: u32, r: u32, g: u32, b: u32, r_low: bool) -> [u8; 4] {
        let w = if r_low { a << 30 | b << 20 | g << 10 | r } else { a << 30 | r << 20 | g << 10 | b };
        w.to_le_bytes()
    }

    /// (display format, the device's bytes of a 2x2 image, the RGBA8 the picture must hold). The expected pixels are worked by hand from the
    /// layouts in `DisplayLayout`'s own text and `to8` = (v * 255 + 511) / 1023: 1023 -> 255, 512 -> 128, 3 -> 1, 2 -> 0, 1 -> 0, 1022 -> 255.
    fn cases() -> Vec<(avk::Format, Vec<u8>, Vec<u8>)> {
        let ten: [(u32, u32, u32); 4] = [(1023, 512, 0), (0, 1023, 512), (3, 0, 1023), (1, 2, 1022)];
        let want10: Vec<u8> = vec![255, 128, 0, 255, 0, 255, 128, 255, 1, 0, 255, 255, 0, 0, 255, 255];
        let low: Vec<u8> = ten.iter().flat_map(|&(r, g, b)| word(3, r, g, b, true)).collect();
        let high: Vec<u8> = ten.iter().flat_map(|&(r, g, b)| word(3, r, g, b, false)).collect();
        let rgb: [[u8; 3]; 4] = [[10, 20, 30], [255, 0, 128], [0, 0, 0], [1, 2, 3]];
        let rgba8: Vec<u8> = rgb.iter().flat_map(|c| [c[0], c[1], c[2], 7]).collect();
        let bgra8: Vec<u8> = rgb.iter().flat_map(|c| [c[2], c[1], c[0], 7]).collect();
        let want8: Vec<u8> = rgb.iter().flat_map(|c| [c[0], c[1], c[2], 255]).collect();
        vec![
            (avk::Format::A2B10G10R10_UNORM_PACK32, low, want10.clone()),
            (avk::Format::A2R10G10B10_UNORM_PACK32, high, want10),
            (avk::Format::R8G8B8A8_UNORM, rgba8, want8.clone()),
            (avk::Format::B8G8R8A8_UNORM, bgra8, want8),
        ]
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lrrshot-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&d).ok();
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn the_shot_of_every_display_format_is_the_png_the_worker_made_before() {
        // Golden: the old worker function wrote `png::encode(w, h, display_rgba8(layout, raw, w, h))`; the expected RGBA here is worked by hand.
        let dir = scratch("golden");
        for (format, raw, want) in cases() {
            let t = ticket(format, 2, 2);
            let ops = Ops(Fake::new(raw.clone()));
            let (layout, finish) = submit_with(&ops, &t).unwrap();
            let path = dir.join(format!("{}.png", format.as_raw()));
            finish_to(layout, finish, &t, &path).unwrap();
            let got = std::fs::read(&path).unwrap();
            assert_eq!(got, crate::gpu::png::encode(2, 2, &want), "{format:?}");
            assert_eq!(got, crate::gpu::png::encode(2, 2, &offscreen::display_rgba8(layout, &raw, 2, 2)), "{format:?} against the old composition");
            assert_eq!(png_of(layout, &raw, 2, 2), got, "{format:?} png_of");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_shot_of_a_ticket_takes_the_output_the_worker_runs_and_an_sdr_ticket_is_unchanged() {
        let raw = vec![128u8, 0, 255, 255, 64, 64, 64, 255, 0, 255, 0, 255, 10, 20, 30, 255];
        use crate::gpu::vk::present::Output as Out;
        let layout = DisplayLayout::Rgba8;
        let mut t = ticket(avk::Format::R8G8B8A8_UNORM, 2, 2);
        // The SDR output: exactly the display conversion of before.
        assert_eq!(png_of_ticket(layout, &raw, &t), png_of(layout, &raw, 2, 2));
        // A linear word (the pass encodes), a swap, both, and a linear float space (a picture shows its linear values encoded).
        for (output, encode, swap) in [
            (Out { encode_srgb: true, ..Out::SDR }, true, false),
            (Out { swap_rb: true, ..Out::SDR }, false, true),
            (Out { encode_srgb: true, swap_rb: true, ..Out::SDR }, true, true),
            (Out { space: avk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT, ..Out::SDR }, true, false),
            (Out { space: avk::ColorSpaceKHR::HDR10_ST2084_EXT, ..Out::SDR }, false, false),
        ] {
            t.output = output;
            let want = crate::gpu::png::encode(2, 2, &offscreen::display_rgba8_with(layout, &raw, 2, 2, encode, swap));
            assert_eq!(png_of_ticket(layout, &raw, &t), want, "{output:?}");
        }
        assert_ne!(png_of(layout, &raw, 2, 2), crate::gpu::png::encode(2, 2, &offscreen::display_rgba8_with(layout, &raw, 2, 2, true, false)), "the encode changes the picture");
    }

    #[test]
    fn a_format_that_is_not_a_display_format_is_refused_before_any_device_work() {
        for format in [avk::Format::R32_SFLOAT, avk::Format::R16G16B16A16_SNORM, avk::Format::UNDEFINED, avk::Format::R8G8B8A8_SRGB] {
            let f = Fake::new(vec![0; 16]);
            let err = submit_with(&Ops(f.clone()), &ticket(format, 2, 2)).err().expect("refused");
            assert_eq!(err, "not a display format", "{format:?}");
            assert_eq!(f.calls.load(Ordering::Relaxed), 0, "{format:?} reached the device");
        }
    }

    #[test]
    fn the_worker_nshot_path_calls_the_moved_function() {
        // Must change nothing: the worker has no shot body of its own any more and calls `lr::shot::shot_image` (its output is the golden above).
        let worker = include_str!("../worker.rs");
        assert!(worker.contains("lr::shot::shot_image(&t, &path)"));
        assert!(!worker.contains("fn shot("));
        assert!(!worker.contains("cmd_copy_image_to_buffer"));
    }

    #[test]
    fn a_flip_with_no_ticket_writes_nothing_and_is_counted() {
        let dir = scratch("noticket");
        let f = Fake::new(vec![0; 16]);
        let sink = ShotSink::with_ops(dir.clone(), Box::new(Ops(f.clone()))).unwrap();
        sink.flip_with(1, 0, 2, 2, 0, None);
        sink.flip(2, 0, 2, 2, 0);
        let c = sink.wait_written();
        assert_eq!(c, ShotCounts { ticketed: 0, no_ticket: 2, unwanted: 0, written: 0, failed: vec![] });
        assert_eq!(f.calls.load(Ordering::Relaxed), 0);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "a file was written");
        drop(sink);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_flip_with_a_ticket_writes_native_frame_png_and_the_wait_covers_it() {
        let dir = scratch("ticket");
        let (format, raw, want) = cases().remove(0);
        let f = Fake::new(raw);
        let sink = ShotSink::with_ops(dir.clone(), Box::new(Ops(f.clone()))).unwrap();
        // Nothing queued: the wait returns at once.
        assert_eq!(sink.wait_written(), ShotCounts::default());
        sink.set_frame(3);
        sink.flip_with(1, 0, 2, 2, 0, Some(ticket(format, 2, 2)));
        // A second flip of the same frame writes the same file; the next frame its own.
        sink.flip_with(2, 0, 2, 2, 0, Some(ticket(format, 2, 2)));
        sink.set_frame(4);
        sink.flip_with(3, 0, 2, 2, 0, Some(ticket(format, 2, 2)));
        let c = sink.wait_written();
        assert_eq!((c.ticketed, c.no_ticket, c.written, c.failed.len()), (3, 0, 3, 0));
        let golden = crate::gpu::png::encode(2, 2, &want);
        assert_eq!(std::fs::read(sink.path_of(3)).unwrap(), golden);
        assert_eq!(std::fs::read(sink.path_of(4)).unwrap(), golden);
        assert_eq!(sink.path_of(3).file_name().unwrap(), "native-3.png");
        drop(sink);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn set_frame_none_counts_the_flip_and_writes_no_picture_then_some_writes_again() {
        let dir = scratch("none");
        let (format, raw, want) = cases().remove(0);
        let f = Fake::new(raw);
        let sink = ShotSink::with_ops(dir.clone(), Box::new(Ops(f.clone()))).unwrap();
        // A frame a later one follows: a flip with a ticket, one without, and one through the plain `flip` are counted and nothing else.
        sink.set_frame(None);
        sink.flip_with(1, 0, 2, 2, 0, Some(ticket(format, 2, 2)));
        sink.flip_with(2, 0, 2, 2, 0, None);
        sink.flip(3, 0, 2, 2, 0);
        let c = sink.wait_written();
        assert_eq!(c, ShotCounts { ticketed: 0, no_ticket: 0, unwanted: 3, written: 0, failed: vec![] });
        assert_eq!(f.calls.load(Ordering::Relaxed), 0, "nothing reached the device");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "a file was written");
        // The judged frame: the number comes back, the picture is written; `Some(n)` and `n` are the same call.
        sink.set_frame(Some(3));
        sink.flip_with(4, 0, 2, 2, 0, Some(ticket(format, 2, 2)));
        let c = sink.wait_written();
        assert_eq!((c.ticketed, c.no_ticket, c.unwanted, c.written, c.failed.len()), (1, 0, 3, 1, 0));
        assert_eq!(std::fs::read(sink.path_of(3)).unwrap(), crate::gpu::png::encode(2, 2, &want));
        assert_eq!(f.calls.load(Ordering::Relaxed), 1);
        sink.set_frame(3u64);
        sink.set_frame(None);
        sink.flip_with(5, 0, 2, 2, 0, Some(ticket(format, 2, 2)));
        assert_eq!(sink.wait_written().unwanted, 4);
        drop(sink);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_failed_read_and_a_bad_format_are_counted_as_failed_and_write_nothing() {
        let dir = scratch("failed");
        let f = Arc::new(Fake { raw: vec![], calls: AtomicUsize::new(0), fail: true });
        let sink = ShotSink::with_ops(dir.clone(), Box::new(Ops(f.clone()))).unwrap();
        sink.flip_with(1, 0, 2, 2, 0, Some(ticket(avk::Format::R8G8B8A8_UNORM, 2, 2)));
        sink.flip_with(2, 0, 2, 2, 0, Some(ticket(avk::Format::R32_SFLOAT, 2, 2)));
        let c = sink.wait_written();
        assert_eq!((c.ticketed, c.written, c.failed.len()), (2, 0, 2));
        assert!(c.failed[0].contains("fake submit failed"));
        assert!(c.failed[1].contains("not a display format"));
        assert_eq!(f.calls.load(Ordering::Relaxed), 1, "the bad format reached the device");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        drop(sink);
        std::fs::remove_dir_all(&dir).ok();
    }
}
