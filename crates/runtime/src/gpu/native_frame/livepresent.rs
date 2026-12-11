//! L4 (live present): the display buffer of a flip, copied inside the flip's own batch into a ring of engine-owned images that the
//! present worker blits to the swapchain.
//!
//! At a flip the gfx reader asks the image store for the surface of the display buffer (`ImageStore::written`: a command of the engine
//! wrote it). A surface of a format the display conversion knows ([`DisplayLayout`]), of the display's size, under a format word that decodes
//! (`offscreen::display_for`: the word cut into fields whose values a source defines, the layout it names the image's, an HDR word only where the device offers its colour space), is copied with `vkCmdCopyImage` (same format both sides) into the next of
//! three present images, left in GENERAL, in the batch the flip closes. The ticket names that image; the worker blits it
//! (`vk::present::present`, which blits a GENERAL image in place).
//!
//! Why a copy and not the game's own image: the copy is the picture as it was at the flip, whatever the worker's timing and whatever the
//! next frame's draws do to the surface. Nothing is read back by the CPU.
//!
//! Output: the display word's decision (`offscreen::decide_noted`) rides with the ticket as `vk::present::Output` (the swapchain colour
//! space and the output pass's two switches: the sRGB encode of a linear word, the red-blue swap of a B-first float word). The worker
//! makes the swapchain in that space (`EXTENDED_SRGB_LINEAR_EXT` and `HDR10_ST2084_EXT` where the surface lists them, else the named
//! fallbacks of the decision) and runs the output pass (`vk::output`) only when a switch is set: a word that needs neither (the twelve SDR
//! words, an HDR10 word) presents with no extra work. Cost on the reader's flip path: the decision is a few compares; the device's colour
//! spaces are asked (a lock and a clone of a short list) only for a word that is not plain SDR.
//!
//! Order (Vulkan, vkCmdPipelineBarrier2: the scopes are "applied to operations that occurred earlier in submission order", and
//! queue submissions to one VkQueue start in order): the copy is in a batch the spine submits on the main queue before the sink is
//! called (`Spine::at_flip` waits for the submit), and the worker's present is submitted to the same VkQueue after it; its barrier makes the copy's
//! writes visible to the blit. A later copy into the same image waits for the earlier blit by the barrier before it.
//!
//! Refusals, by name and counted: `present_not_written` (no command wrote the display surface: the worker shows the last picture again),
//! `display_transfer` (a format not in `DisplayLayout`, a size that differs, or a word the live present cannot carry: named by the field, `display_transfer:<field>`, as
//! `offscreen/display_word.rs` has it; a word outside the twelve public ones is not a refusal: it is drawn by the image's own format and counted `display_word_unlisted`), `present_ring_failed` (the images could not be made, or the sizes changed too often), `present_no_command_buffer`.

use crate::gpu::native_frame::hostlife::vk_lost;
use super::effects::FlipInfo;
use super::issue::seam::{Recorder, Surface, Use};
use super::live_draw::RenderLeaf;
use super::offscreen::{self, DisplayLayout};
pub mod spaces;
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// Refusal names of the live present.
pub mod name {
    pub const PRESENT_NOT_WRITTEN: &str = "present_not_written";
    pub const DISPLAY_TRANSFER: &str = super::super::issue::seam::hole::DISPLAY_TRANSFER;
    pub const PRESENT_RING_FAILED: &str = "present_ring_failed";
    pub const PRESENT_NO_COMMAND_BUFFER: &str = "present_no_command_buffer";
    /// A flip a newer one replaced in the latest-wins mailbox before the worker took it.
    pub const PRESENT_FLIP_REPLACED: &str = "present_flip_replaced";
    /// A flip with no display buffer (index -1): nothing is presented, the last picture stays.
    pub const PRESENT_FLIP_BLANK: &str = "present_flip_blank";
    /// A flip whose buffer has no width or no height.
    pub const PRESENT_FLIP_UNSIZED: &str = "present_flip_unsized";
    /// A flip with a side beyond `present::MAX_SIDE`.
    pub const PRESENT_FLIP_OVERSIZED: &str = "present_flip_oversized";
}

/// A present image the flip's batch copied the display buffer into: what the worker blits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    /// The raw `VkImage` of the ring's image, left in GENERAL.
    pub image: u64,
    /// The raw `VkFormat` of both images.
    pub format: i32,
    pub width: u32,
    pub height: u32,
    /// The ring index (0..`RING`).
    pub index: u8,
    /// How the worker shows the image: the swapchain colour space and the output pass the display word's decision asks for
    /// (`offscreen::Decision`). `Output::SDR` (the saved word's) is the image as it is, with no pass.
    pub output: crate::gpu::vk::present::Output,
}

/// Images in the ring: the worker may still blit one while the next flip's copy fills another and a third waits.
pub const RING: usize = 3;
/// Rings made in a process (one per display format and size; an old ring stays alive because a blit queued from it may not be done).
const RINGS_MAX: usize = 4;

static TICKETED: AtomicU64 = AtomicU64::new(0);
static NOT_WRITTEN: AtomicU64 = AtomicU64::new(0);
static TRANSFER: AtomicU64 = AtomicU64::new(0);
static RING_FAILED: AtomicU64 = AtomicU64::new(0);
static NO_CB: AtomicU64 = AtomicU64::new(0);

/// The `NFRAME LIVE` row's present part: copies ticketed, flips shown again (nothing wrote the display surface), refused transfers, the
/// ring's failures, the swapchain's own count of flips lost (`present_dropped`), and the flips the display does not show by name
/// (`present_flip_replaced`, `present_flip_blank`, `present_flip_unsized`, `present_flip_oversized`; `present::Lost`).
pub fn row() -> String {
    let (presented, dropped) = (*super::present::totals())();
    format!(
        "present_ticketed={} present_not_written={} display_transfer={} present_ring_failed={} present_no_command_buffer={} presented={presented} {} present_dropped={dropped} {}",
        TICKETED.load(Ordering::Relaxed),
        NOT_WRITTEN.load(Ordering::Relaxed),
        TRANSFER.load(Ordering::Relaxed),
        RING_FAILED.load(Ordering::Relaxed),
        NO_CB.load(Ordering::Relaxed),
        offscreen::note_tokens(),
        super::present::lost_tokens(super::present::lost_counts())
    )
}

/// Format words refused `display_transfer:<field>`: (word, flips refused), the first `REFUSED_WORDS_MAX` distinct ones.
static REFUSED_WORDS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
const REFUSED_WORDS_MAX: usize = 8;

/// A flip under a format word that was refused by field `field`: counted under its own word, the first time logged by word and field.
fn note_refused_word(word: u64, field: offscreen::Field) {
    let mut g = REFUSED_WORDS.lock();
    if let Some(e) = g.iter_mut().find(|(w, _)| *w == word) {
        e.1 += 1;
    } else if g.len() < REFUSED_WORDS_MAX {
        g.push((word, 1));
        drop(g);
        crate::warn!("live present: display format word {word:#018x} is refused ({}): its flips show the last picture", field.name());
    }
}

/// The refused format words with their flip counts, in the order first seen.
pub fn refused_words() -> Vec<(u64, u64)> {
    REFUSED_WORDS.lock().clone()
}

/// The device calls of the present (a fake in the tests).
pub trait PresentOps: Send + Sync {
    /// `RING` images of `format`, `w` x `h` (transfer source and destination), not in any layout yet.
    fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String>;
    /// Copies `src` (in TRANSFER_SRC_OPTIMAL) to `dst` (left in GENERAL) in `cb`, outside a rendering instance. `first`: the image has no
    /// layout yet (UNDEFINED).
    fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool);
    /// The swapchain colour spaces the device offers (asked only for a word that is HDR). The default is the one every surface has,
    /// `SRGB_NONLINEAR`: an HDR word then gets its named fallback. `VkPresentOps` answers what the present surface offers.
    fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
        vec![vk::ColorSpaceKHR::SRGB_NONLINEAR]
    }
}

/// [`PresentOps`] on the process's Vulkan device.
pub struct VkPresentOps;

impl PresentOps for VkPresentOps {
    /// What `vkGetPhysicalDeviceSurfaceFormatsKHR` reported for the present surface (`spaces`), `SRGB_NONLINEAR` by name where it was not asked or failed.
    fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
        spaces::offered()
    }

    fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
        let c = crate::gpu::vk::ctx();
        let mut out = Vec::with_capacity(RING);
        for _ in 0..RING {
            let ici = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
            // (The ring lives as long as the process, as the engine's other long-lived images do not: no handle to free it with is kept.)
            let image = unsafe { c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")) }.map_err(|e| format!("create present image {w}x{h}: {e}"))?;
            // Device-local memory from the shared image placer (a range of a block, or an allocation of its own where the device requires one).
            if let Err(e) = super::images::SharedPlacer::default().bind_on(c, image) {
                unsafe { super::bindless::destroy_owned_image(&c.device, image) };
                return Err(format!("present image memory: {e}"));
            }
            out.push(image);
        }
        Ok(out)
    }

    fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool) {
        let c = crate::gpu::vk::ctx();
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        // Before: every earlier use of the image (an earlier copy, the worker's blit of it) is done; the copy's write is ordered after.
        let before = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(if first { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL })
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(dst)
            .subresource_range(range)];
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let region = vk::ImageCopy { src_subresource: layers, src_offset: vk::Offset3D::default(), dst_subresource: layers, dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: w, height: h, depth: 1 } };
        // After: the copy's write is visible to every later command (the worker's blit, on the same queue).
        let after = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(dst)
            .subresource_range(range)];
        unsafe {
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&before));
            c.device.cmd_copy_image(cb, src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::GENERAL, &[region]);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&after));
        }
    }
}

struct Ring {
    format: vk::Format,
    w: u32,
    h: u32,
    images: Vec<vk::Image>,
    /// Which images have been copied into (the first copy leaves UNDEFINED).
    used: [bool; RING],
}

/// The gfx queue's present: the ring and the rule that decides what a flip shows.
pub struct Presenter {
    ops: Box<dyn PresentOps>,
    rings: Vec<Ring>,
    cur: Option<usize>,
    next: usize,
}

impl Presenter {
    pub fn new(ops: Box<dyn PresentOps>) -> Presenter {
        Presenter { ops, rings: Vec::new(), cur: None, next: 0 }
    }

    /// The ring of this format and size: the current one, one made before for it, or a new one.
    fn ring_for(&mut self, format: vk::Format, w: u32, h: u32) -> Result<usize, &'static str> {
        if let Some(i) = self.cur.filter(|&i| (self.rings[i].format, self.rings[i].w, self.rings[i].h) == (format, w, h)) {
            return Ok(i);
        }
        if let Some(i) = self.rings.iter().position(|r| (r.format, r.w, r.h) == (format, w, h)) {
            self.cur = Some(i);
            return Ok(i);
        }
        if self.rings.len() >= RINGS_MAX {
            RING_FAILED.fetch_add(1, Ordering::Relaxed);
            return Err(name::PRESENT_RING_FAILED);
        }
        match self.ops.make(format, w, h) {
            Ok(images) if images.len() == RING => {
                self.rings.push(Ring { format, w, h, images, used: [false; RING] });
                self.cur = Some(self.rings.len() - 1);
                Ok(self.rings.len() - 1)
            }
            other => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("live present: {}", other.err().unwrap_or_else(|| "the ring has the wrong number of images".into())));
                RING_FAILED.fetch_add(1, Ordering::Relaxed);
                Err(name::PRESENT_RING_FAILED)
            }
        }
    }

    /// The flip's picture: `surface` is what the image store holds as written at the display buffer's address. Records the copy into
    /// `rec`'s open batch and returns the ticket, or names why the flip shows no new picture. Nothing is recorded for a refusal.
    pub fn prepare(&mut self, surface: Option<Surface>, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        let Some(s) = surface else {
            NOT_WRITTEN.fetch_add(1, Ordering::Relaxed);
            return Err(name::PRESENT_NOT_WRITTEN);
        };
        // A surface written, but its format or size is not the display's, or the word cannot be shown for it (the decision `final_copy`
        // takes too, `offscreen::decide_noted`): a refused word is named by its field and counted under its own word, on the refusal path
        // only. The SDR spaces are all a word needs unless it is HDR or linear float, so the device is asked only then. A word outside the
        // twelve public ones is drawn by the image's own format and counted (`display_word_unlisted` and the field notes), once per flip.
        let fits = (s.extent.width, s.extent.height, s.extent.depth) == (info.width, info.height, 1);
        let (mut decided, mut notes) = offscreen::decide_noted(info.pixel_format, s.format, &[vk::ColorSpaceKHR::SRGB_NONLINEAR]);
        if matches!(decided, Err(offscreen::Field::HdrNotOffered | offscreen::Field::HdrNotCarried)) || decided.is_ok_and(|d| d.encode_srgb) {
            (decided, notes) = offscreen::decide_noted(info.pixel_format, s.format, &self.ops.colour_spaces());
        }
        // The live present carries every decision: the swapchain colour space and the output pass (the sRGB encode, the red-blue swap) go
        // with the ticket to the worker, which makes the swapchain in that space and runs the pass only when the decision asks for it.
        if decided.is_err() || !fits || s.aspect != vk::ImageAspectFlags::COLOR {
            TRANSFER.fetch_add(1, Ordering::Relaxed);
            return Err(match decided {
                Err(f) => {
                    // The word itself is named only when the word is what was refused (not its image's format).
                    if f != offscreen::Field::ImageFormat {
                        note_refused_word(info.pixel_format, f);
                    }
                    f.name()
                }
                Ok(_) => name::DISPLAY_TRANSFER,
            });
        }
        offscreen::count_notes(notes);
        let ring = self.ring_for(s.format, info.width, info.height)?;
        let idx = self.next % RING;
        // The surface goes to the layout a copy reads (a barrier from its writes, outside a rendering instance), and then the copy.
        rec.image_use(s.image, s.image_aspect, Use::TransferSrc);
        let cb = rec.cmd();
        if rec.failed().is_some() || cb == vk::CommandBuffer::null() {
            NO_CB.fetch_add(1, Ordering::Relaxed);
            return Err(name::PRESENT_NO_COMMAND_BUFFER);
        }
        leaf.close_if(cb);
        self.next += 1;
        let r = &mut self.rings[ring];
        let first = !r.used[idx];
        r.used[idx] = true;
        self.ops.copy(cb, s.image, r.images[idx], info.width, info.height, first);
        TICKETED.fetch_add(1, Ordering::Relaxed);
        let output = decided.map_or(crate::gpu::vk::present::Output::SDR, |d| crate::gpu::vk::present::Output { space: d.space, encode_srgb: d.encode_srgb, swap_rb: d.swap_rb });
        Ok(Ticket { image: r.images[idx].as_raw(), format: r.format.as_raw(), width: info.width, height: info.height, index: idx as u8, output })
    }
}

// ---------------------------------------------------------------------------------------------
// The test-side picture: `nshot <n> <path>` (control file)
// ---------------------------------------------------------------------------------------------

/// `nshot <n> <path>`: the native present image of the n-th flip from now (1: the next one the worker shows), written as a PNG by the
/// present worker (its own thread: nothing on the reader's flip path reads it). One at a time.
static NSHOT: Mutex<Option<(u64, PathBuf)>> = Mutex::new(None);
/// The worker's flips shown since a shot was armed; checked by the worker once per flip it takes.
static NSHOT_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arms a shot of the `n`-th flip the worker shows from now (n >= 1) to `path`.
pub fn arm_nshot(n: u64, path: PathBuf) {
    *NSHOT.lock() = Some((n.max(1), path));
    NSHOT_ARMED.store(true, Ordering::Release);
}

/// The worker took a flip with a ticket: the path to write when it is the armed one. (One relaxed load per flip the worker takes.)
pub fn nshot_due() -> Option<PathBuf> {
    if !NSHOT_ARMED.load(Ordering::Relaxed) {
        return None;
    }
    let mut g = NSHOT.lock();
    let (left, _) = g.as_mut()?;
    *left -= 1;
    if *left == 0 {
        NSHOT_ARMED.store(false, Ordering::Release);
        return g.take().map(|(_, p)| p);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::issue::seam::BufRef;
    use super::*;
    use std::sync::Arc;

    #[derive(Default)]
    struct Log(Mutex<Vec<String>>);

    struct Ops(Arc<Log>, Mutex<u64>);

    impl PresentOps for Ops {
        fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
            self.0.0.lock().push(format!("make {format:?} {w}x{h}"));
            let mut n = self.1.lock();
            Ok((0..RING).map(|_| { *n += 1; vk::Image::from_raw(1000 + *n) }).collect())
        }

        fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool) {
            self.0.0.lock().push(format!("copy cb{} {}->{} {w}x{h} first={first}", cb.as_raw(), src.as_raw(), dst.as_raw()));
        }
    }

    struct Rec(Arc<Log>, bool);

    impl Recorder for Rec {
        fn cmd(&mut self) -> vk::CommandBuffer {
            vk::CommandBuffer::from_raw(if self.1 { 0 } else { 77 })
        }
        fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
        fn image_use(&mut self, image: vk::Image, _aspect: vk::ImageAspectFlags, u: Use) {
            self.0.0.lock().push(format!("use {} {u:?}", image.as_raw()));
        }
        fn cp_write(&mut self, _d: BufRef, _w: &[u32]) -> Result<(), &'static str> {
            Ok(())
        }
        fn cp_copy(&mut self, _s: BufRef, _d: BufRef) -> Result<(), &'static str> {
            Ok(())
        }
        fn cp_fill(&mut self, _d: BufRef, _v: u32) -> Result<(), &'static str> {
            Ok(())
        }
        fn read_back(&mut self, _s: BufRef, _o: &mut [u8]) -> Result<(), &'static str> {
            Err("no")
        }
    }

    fn surface(format: vk::Format, w: u32, h: u32) -> Surface {
        Surface { base: 0x1000, image: vk::Image::from_raw(5), view: vk::ImageView::null(), format, extent: vk::Extent3D { width: w, height: h, depth: 1 }, aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR }
    }

    fn info(w: u32, h: u32, word: u64) -> FlipInfo {
        FlipInfo { display_ordinal: 1, address: 0x1000, width: w, height: h, pitch: 4 * w, pixel_format: word }
    }

    const SDR: u64 = 0x8100_0000_2200_0000;
    const HDR: u64 = 0x8100_0704_2200_0000;

    fn leaf() -> RenderLeaf {
        RenderLeaf::new(Box::new(|_| {}))
    }

    #[test]
    fn a_written_display_surface_is_copied_into_the_ring_in_order() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 1920, 1080);
        let mut tickets = Vec::new();
        for _ in 0..4 {
            tickets.push(p.prepare(Some(s), &info(1920, 1080, SDR), &mut rec, &leaf()).unwrap());
        }
        // Three images in turn, the fourth flip is the first one's again (not the first copy any more).
        assert_eq!(tickets.iter().map(|t| t.index).collect::<Vec<_>>(), vec![0, 1, 2, 0]);
        assert_eq!(tickets[0].image, tickets[3].image);
        assert_ne!(tickets[0].image, tickets[1].image);
        let l = log.0.lock().clone();
        assert_eq!(l[0], "make A2B10G10R10_UNORM_PACK32 1920x1080");
        assert_eq!(l[1], "use 5 TransferSrc");
        assert_eq!(l[2], "copy cb77 5->1001 1920x1080 first=true");
        assert!(l.last().unwrap().ends_with("first=false"), "the fourth copy is into an image that has a layout: {l:?}");
        assert_eq!(l.iter().filter(|x| x.starts_with("make")).count(), 1, "one ring");
    }

    #[test]
    fn a_surface_no_command_wrote_is_present_not_written_and_records_nothing() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        assert_eq!(p.prepare(None, &info(1920, 1080, SDR), &mut rec, &leaf()), Err(name::PRESENT_NOT_WRITTEN));
        assert!(log.0.lock().is_empty());
    }

    #[test]
    fn a_size_a_format_or_a_format_word_that_does_not_prove_the_transfer_is_display_transfer() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let good = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 1280, 720);
        // The size differs.
        assert_eq!(p.prepare(Some(good), &info(1920, 1080, SDR), &mut rec, &leaf()), Err(name::DISPLAY_TRANSFER));
        // The format is not a display layout.
        assert_eq!(p.prepare(Some(surface(vk::Format::R32_SFLOAT, 1280, 720)), &info(1280, 720, SDR), &mut rec, &leaf()), Err("display_transfer:image_format"));
        assert_eq!(p.prepare(Some(surface(vk::Format::R8G8B8A8_SRGB, 1280, 720)), &info(1280, 720, SDR), &mut rec, &leaf()), Err("display_transfer:image_format"));
        // The format word is HDR and this device (the fake's default report) offers no HDR colour space: the named fallback.
        assert_eq!(p.prepare(Some(good), &info(1280, 720, HDR), &mut rec, &leaf()), Err("display_transfer:hdr_colour_space_not_offered"));
        assert!(log.0.lock().is_empty(), "nothing is made or recorded for a refusal");
        // The same surface under an SDR word of its size is copied.
        assert!(p.prepare(Some(good), &info(1280, 720, SDR), &mut rec, &leaf()).is_ok());
    }

    #[test]
    fn no_command_buffer_is_named_and_a_size_change_makes_another_ring() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32);
        assert_eq!(p.prepare(Some(s), &info(64, 32, SDR), &mut Rec(log.clone(), true), &leaf()), Err(name::PRESENT_NO_COMMAND_BUFFER));
        let a = p.prepare(Some(s), &info(64, 32, SDR), &mut Rec(log.clone(), false), &leaf()).unwrap();
        let b = p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 128, 32)), &info(128, 32, SDR), &mut Rec(log.clone(), false), &leaf()).unwrap();
        assert_ne!(a.image, b.image);
        assert_eq!((b.width, b.height), (128, 32));
    }

    #[test]
    fn a_copy_ends_the_open_rendering_instance_first() {
        let log = Arc::new(Log::default());
        let ended = Arc::new(Log::default());
        let e = ended.clone();
        let lf = RenderLeaf::new(Box::new(move |cb| e.0.lock().push(format!("end cb{}", cb.as_raw()))));
        lf.begin(vk::CommandBuffer::from_raw(77));
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 8, 8)), &info(8, 8, SDR), &mut Rec(log.clone(), false), &lf).unwrap();
        assert_eq!(*ended.0.lock(), vec!["end cb77".to_string()]);
        assert!(!lf.is_open(vk::CommandBuffer::from_raw(77)));
    }

    #[test]
    fn nshot_counts_flips_and_fires_once() {
        arm_nshot(3, PathBuf::from("x.png"));
        assert_eq!(nshot_due(), None);
        assert_eq!(nshot_due(), None);
        assert_eq!(nshot_due(), Some(PathBuf::from("x.png")));
        assert_eq!(nshot_due(), None);
    }

    #[test]
    fn the_saved_word_passes_and_a_word_outside_the_twelve_is_drawn_and_counted_not_refused() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 1280, 720);
        // The saved word: copied, with no note (it must change nothing; the counters are process-wide and other tests count, so the
        // decision's own notes are checked, not the totals).
        assert!(p.prepare(Some(s), &info(1280, 720, SDR), &mut rec, &leaf()).is_ok());
        assert_eq!(offscreen::decide_noted(SDR, s.format, &[vk::ColorSpaceKHR::SRGB_NONLINEAR]).1, offscreen::Notes::NONE);
        let before = offscreen::note_counts();
        // Every word of the table and of the game's other table words is copied under its image's own format and counted by note.
        for word in [0x8100_0000_2200_0001u64, 0x8100_0000_2300_0000, 0x8200_0000_2200_0000, 0x8101_0000_2200_0000, 0x8100_0001_2200_0000, 0x4800_0006_2200_0000, 0, u64::MAX] {
            assert!(p.prepare(Some(s), &info(1280, 720, word), &mut rec, &leaf()).is_ok(), "{word:#018x}");
        }
        let after = offscreen::note_counts();
        assert!(after[0] >= before[0] + 8, "display_word_unlisted counted per flip");
        assert!(refused_words().iter().all(|(w, _)| *w != SDR), "the saved word is never on the refused list");
        // HDR is still refused by its own name where the device offers no HDR10 colour space: nothing recorded for it.
        let n = log.0.lock().len();
        assert_eq!(p.prepare(Some(s), &info(1280, 720, HDR), &mut rec, &leaf()), Err("display_transfer:hdr_colour_space_not_offered"));
        assert_eq!(log.0.lock().len(), n, "nothing is made or recorded for a refusal");
        // A linear word is carried with the output pass's encode (no longer a refusal); a B-first linear float word with the swap too.
        let lin = p.prepare(Some(s), &info(1280, 720, 0x8100_0006_2200_0000), &mut rec, &leaf()).unwrap();
        assert_eq!((lin.output.space, lin.output.encode_srgb, lin.output.swap_rb), (vk::ColorSpaceKHR::SRGB_NONLINEAR, true, false));
        let f16 = surface(vk::Format::R16G16B16A16_SFLOAT, 64, 64);
        let lin_bgr = p.prepare(Some(f16), &info(64, 64, 0xC001_0006_0000_0000), &mut rec, &leaf()).unwrap();
        assert_eq!((lin_bgr.output.space, lin_bgr.output.encode_srgb, lin_bgr.output.swap_rb), (vk::ColorSpaceKHR::SRGB_NONLINEAR, true, true));
        // A float image under an unlisted word is plain SDR: copied (the image's own format).
        assert!(p.prepare(Some(f16), &info(64, 64, 0x4800_0000_2200_0000), &mut rec, &leaf()).is_ok());
        // The image's layout is the image's own: the saved word over another display layout is drawn and counted a mismatch.
        assert!(p.prepare(Some(surface(vk::Format::B8G8R8A8_UNORM, 1280, 720)), &info(1280, 720, SDR), &mut rec, &leaf()).is_ok());
    }

    /// A device that offers the HDR10 colour space: the HDR word is carried in it.
    struct HdrOps(Ops);

    impl PresentOps for HdrOps {
        fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
            self.0.make(format, w, h)
        }
        fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool) {
            self.0.copy(cb, src, dst, w, h, first)
        }
        fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
            vec![vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::HDR10_ST2084_EXT]
        }
    }

    #[test]
    fn an_hdr_word_on_a_device_that_offers_hdr10_is_carried_in_that_colour_space_and_the_live_path_agrees_with_the_final_copy() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(HdrOps(Ops(log.clone(), Mutex::new(0)))));
        let mut rec = Rec(log.clone(), false);
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 64);
        let t = p.prepare(Some(s), &info(64, 64, HDR), &mut rec, &leaf()).unwrap();
        assert_eq!(t.output, crate::gpu::vk::present::Output { space: vk::ColorSpaceKHR::HDR10_ST2084_EXT, encode_srgb: false, swap_rb: false });
        assert!(!t.output.pass().needed(), "the PQ values go to the HDR10 swapchain as they are");
        // Both paths take the one decision: for every word of a table, the live decision (the device's spaces) and the final copy's
        // (the picture's) agree on the layout, and differ only on the HDR word's device fallback.
        let table = [SDR, HDR, 0x8100_0000_2200_0001, 0x8100_0000_2300_0000, 0x8000_0000_2200_0000, 0x8101_0000_2200_0000, 0x8100_0001_2200_0000, 0, u64::MAX];
        for word in table {
            for format in [vk::Format::A2B10G10R10_UNORM_PACK32, vk::Format::R8G8B8A8_UNORM] {
                let copy = offscreen::display_for(word, format, &offscreen::PICTURE_SPACES);
                let live = offscreen::display_for(word, format, &[vk::ColorSpaceKHR::SRGB_NONLINEAR]);
                assert_eq!(copy, live, "{word:#018x} {format:?}");
            }
        }
    }

    /// A device whose colour spaces are those a made-up `vkGetPhysicalDeviceSurfaceFormatsKHR` answer names, through the same `spaces` code `VkPresentOps` uses.
    struct ReportedOps(Ops, spaces::Kept);

    impl PresentOps for ReportedOps {
        fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
            self.0.make(format, w, h)
        }
        fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool) {
            self.0.copy(cb, src, dst, w, h, first)
        }
        fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
            self.1.get().list
        }
    }

    #[test]
    fn the_surface_reports_decide_the_hdr_word_and_an_sdr_surface_gives_the_answer_it_always_did() {
        let f = |format, color_space| vk::SurfaceFormatKHR { format, color_space };
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        let sdr_report = [f(vk::Format::B8G8R8A8_UNORM, vk::ColorSpaceKHR::SRGB_NONLINEAR)];
        let hdr_report = [f(vk::Format::B8G8R8A8_UNORM, vk::ColorSpaceKHR::SRGB_NONLINEAR), f(a2b10, vk::ColorSpaceKHR::HDR10_ST2084_EXT)];
        let reports: [(&str, Option<spaces::Spaces>, [Result<(), &str>; 2]); 4] = [
            // The trait default (before the surface was asked) and an SDR-only surface: the HDR word is not offered, as it was.
            ("no surface asked", None, [Err("display_transfer:hdr_colour_space_not_offered"), Ok(())]),
            ("sdr only", Some(spaces::from_query(Ok(&sdr_report))), [Err("display_transfer:hdr_colour_space_not_offered"), Ok(())]),
            // An HDR10 surface: the colour space is offered and the word is carried in it.
            ("sdr and hdr10", Some(spaces::from_query(Ok(&hdr_report))), [Ok(()), Ok(())]),
            // A failed query: the named fallback, which is the SDR-only answer.
            ("query failed", Some(spaces::from_query(Err(vk::Result::ERROR_SURFACE_LOST_KHR))), [Err("display_transfer:hdr_colour_space_not_offered"), Ok(())]),
        ];
        for (what, report, want) in reports {
            for (word, want) in [HDR, SDR].into_iter().zip(want) {
                let log = Arc::new(Log::default());
                let kept = spaces::Kept::new();
                if let Some(r) = report.clone() {
                    kept.keep(r);
                }
                let mut p = Presenter::new(Box::new(ReportedOps(Ops(log.clone(), Mutex::new(0)), kept)));
                let mut rec = Rec(log.clone(), false);
                let got = p.prepare(Some(surface(a2b10, 64, 64)), &info(64, 64, word), &mut rec, &leaf()).map(|_| ());
                assert_eq!(got, want, "{what}, word {word:#018x}");
            }
        }
    }

    /// A device that offers exactly the colour spaces it is given (a made-up `vkGetPhysicalDeviceSurfaceFormatsKHR` answer).
    struct OfferOps(Ops, Vec<vk::ColorSpaceKHR>);

    impl PresentOps for OfferOps {
        fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
            self.0.make(format, w, h)
        }
        fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool) {
            self.0.copy(cb, src, dst, w, h, first)
        }
        fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
            self.1.clone()
        }
    }

    #[test]
    fn each_of_the_twelve_words_gets_its_colour_space_and_pass_on_devices_that_offer_sdr_only_scrgb_hdr10_or_both() {
        const S: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        const X: vk::ColorSpaceKHR = vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;
        const H: vk::ColorSpaceKHR = vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        type Shown = Result<(vk::ColorSpaceKHR, bool, bool), &'static str>;
        let reports: [(&str, Vec<vk::ColorSpaceKHR>); 4] = [("sdr only", vec![S]), ("scrgb", vec![S, X]), ("hdr10", vec![S, H]), ("both", vec![S, H, X])];
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        let a2r10 = vk::Format::A2R10G10B10_UNORM_PACK32;
        let f16 = vk::Format::R16G16B16A16_SFLOAT;
        let not_offered = Err("display_transfer:hdr_colour_space_not_offered");
        let not_carried = Err("display_transfer:hdr_not_carried");
        let all = |v: Shown| [v; 4];
        // (word, the image it names, the answer on each report in the order above)
        let table: [(u64, vk::Format, [Shown; 4]); 12] = [
            (0x8000_0000_2200_0000, vk::Format::R8G8B8A8_UNORM, all(Ok((S, false, false)))),
            (0x8000_0000_0000_0000, vk::Format::B8G8R8A8_UNORM, all(Ok((S, false, false)))),
            (0x8100_0006_2200_0000, a2b10, all(Ok((S, true, false)))),
            (0x8100_0006_0000_0000, a2r10, all(Ok((S, true, false)))),
            (0x8100_0000_2200_0000, a2b10, all(Ok((S, false, false)))),
            (0x8100_0000_0000_0000, a2r10, all(Ok((S, false, false)))),
            (0x8100_0704_2200_0000, a2b10, [not_offered, not_offered, Ok((H, false, false)), Ok((H, false, false))]),
            (0x8100_0704_0000_0000, a2r10, [not_offered, not_offered, Ok((H, false, false)), Ok((H, false, false))]),
            (0xC001_0006_2200_0000, f16, [Ok((S, true, false)), Ok((X, false, false)), Ok((S, true, false)), Ok((X, false, false))]),
            (0xC001_0006_0000_0000, f16, [Ok((S, true, true)), Ok((X, false, true)), Ok((S, true, true)), Ok((X, false, true))]),
            (0xC001_0707_2200_0000, f16, [not_carried, Ok((X, false, false)), not_carried, Ok((X, false, false))]),
            (0xC001_0707_0000_0000, f16, [not_carried, Ok((X, false, true)), not_carried, Ok((X, false, true))]),
        ];
        for (word, image, want) in table {
            for ((what, offered), want) in reports.iter().zip(want) {
                let log = Arc::new(Log::default());
                let mut p = Presenter::new(Box::new(OfferOps(Ops(log.clone(), Mutex::new(0)), offered.clone())));
                let mut rec = Rec(log.clone(), false);
                let got = p.prepare(Some(surface(image, 64, 64)), &info(64, 64, word), &mut rec, &leaf()).map(|t| (t.output.space, t.output.encode_srgb, t.output.swap_rb));
                assert_eq!(got, want, "{what}, word {word:#018x}");
                if let Ok(t) = p.prepare(Some(surface(image, 64, 64)), &info(64, 64, word), &mut rec, &leaf()) {
                    // The pass is asked for exactly when the encode or the swap is; the SDR words are the image as it is.
                    assert_eq!(t.output.pass().needed(), t.output.encode_srgb || t.output.swap_rb);
                    if (word >> 32) as u16 == 0 || word == 0x8000_0000_2200_0000 {
                        assert_eq!(t.output, crate::gpu::vk::present::Output::SDR, "{word:#018x} must change nothing");
                    }
                }
            }
        }
    }

    #[test]
    fn the_ring_images_and_the_recorded_work_of_an_sdr_word_do_not_depend_on_the_device_offer() {
        // Must change nothing: the same log (one ring, one use, one copy) on every report, and no pass.
        let mut logs = Vec::new();
        for offered in [vec![vk::ColorSpaceKHR::SRGB_NONLINEAR], vec![vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::HDR10_ST2084_EXT, vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT]] {
            let log = Arc::new(Log::default());
            let mut p = Presenter::new(Box::new(OfferOps(Ops(log.clone(), Mutex::new(0)), offered)));
            let t = p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 64)), &info(64, 64, SDR), &mut Rec(log.clone(), false), &leaf()).unwrap();
            assert_eq!(t.output, crate::gpu::vk::present::Output::SDR);
            logs.push(log.0.lock().clone());
        }
        assert_eq!(logs[0], logs[1]);
        assert_eq!(logs[0].len(), 3, "make, use, copy: nothing for an output pass in the ticket's batch");
    }

    #[test]
    fn the_row_names_each_lost_flip_after_the_swapchain_count_in_order() {
        let row = row();
        let names: Vec<&str> = row.split(' ').map(|t| t.split('=').next().unwrap()).collect();
        let tail = ["present_dropped", name::PRESENT_FLIP_REPLACED, name::PRESENT_FLIP_BLANK, name::PRESENT_FLIP_UNSIZED, name::PRESENT_FLIP_OVERSIZED];
        assert_eq!(&names[names.len() - 5..], &tail, "{row}");
        assert_eq!(&names[..6], ["present_ticketed", "present_not_written", "display_transfer", "present_ring_failed", "present_no_command_buffer", "presented"], "the earlier tokens keep their place: {row}");
        assert!(row.split(' ').all(|t| t.split_once('=').is_some_and(|(_, v)| v.parse::<u64>().is_ok())), "{row}");
    }
}
