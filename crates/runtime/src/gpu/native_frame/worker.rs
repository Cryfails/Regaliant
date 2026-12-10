//! Native frame worker: the thread that clears and presents at each game flip (step 1, no GPU work from the game).
//!
//! It owns its own command pool, command buffers and fences, one native image at the display size, and submits its
//! clear with `Ctx::submit` (no old executor batch). The swapchain, its acquire and its present are the old path's
//! (`vk::present::present` with `Source::Image`): the window, HDR, exclusive fullscreen, resize and overlay handling
//! stay in one place. What was transformed from `vk/present.rs`: the pool, command buffer and fence ring (`FRAMES`
//! slots, SIGNALED fences, wait, reset, one-time submit), the all-commands image `barrier`, and the one-queue submit.
//! Acquire and queue present time come from `vk::present::TIMED`/`present::last_times`.

use crate::gpu::native_frame::hostlife::vk_lost;
use super::livepresent::{self, Ticket};
use super::offscreen::{self, DisplayLayout};
use super::present::{self, Flip, FlipSink, Mailbox, PresentSink, PresentTimes};
use crate::gpu::vk::{self, ctx};
use ash::vk as avk;
use std::sync::Arc;
use std::time::Instant;

/// Command buffers and fences in the ring (the clear for flip n uses slot n % SLOTS).
const SLOTS: usize = 2;
/// The image's format: opaque 8-bit, linear-blittable on every device the old path presents from.
const FORMAT: avk::Format = avk::Format::R8G8B8A8_UNORM;

/// The running worker. Dropping it stops the thread and frees its Vulkan objects.
pub(crate) struct Worker {
    mailbox: Arc<Mailbox>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Starts the native frame's present worker and returns it with the reader's flip sink. None: `DS_NATIVE_FRAME` is
/// not 1 (nothing is created, nothing runs), or Vulkan or the presentation window is not up (refused by name in the log:
/// `vulkan_not_initialized`, `no_presentation_window`).
pub(crate) fn start() -> Option<(Worker, Arc<dyn FlipSink>)> {
    if !present::enabled() {
        return None;
    }
    start_forced()
}

/// `start` without the selector (tests, and the selector's own call once it has decided).
pub(crate) fn start_forced() -> Option<(Worker, Arc<dyn FlipSink>)> {
    if vk::try_ctx().is_none() {
        crate::error!("native frame: present refused: vulkan_not_initialized (no present worker; flips are not shown)");
        return None;
    }
    if !vk::present::active() {
        crate::error!("native frame: present refused: no_presentation_window (the window or its swapchain was not created; no present worker; flips are not shown)");
        return None;
    }
    let mailbox = Arc::new(Mailbox::new());
    let rx = mailbox.clone();
    let thread = std::thread::Builder::new()
        .name("native-frame-present".into())
        .spawn(move || run(rx))
        .map_err(|e| crate::error!("native frame: present refused: worker_thread_not_started ({e})"))
        .ok()?;
    present::mark_started(true);
    crate::info!("native frame: present worker started (DS_NATIVE_FRAME=1)");
    Some((Worker { mailbox: mailbox.clone(), thread: Some(thread) }, Arc::new(PresentSink::new(mailbox))))
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.mailbox.close();
        if let Some(t) = self.thread.take() {
            t.join().ok();
        }
        present::mark_started(false);
    }
}

fn run(mailbox: Arc<Mailbox>) {
    crate::log::set_thread_name("native-frame-present");
    super::flipstats::register_thread(super::flipstats::ROLE_PRESENT);
    let mut state = match Clearer::new() {
        Ok(s) => s,
        Err(e) => {
            crate::error!("native frame: present worker: {e}");
            // Keep taking flips so the reader never blocks on a full box; each one counts as dropped.
            while mailbox.take().is_some() {
                present::note_dropped();
            }
            return;
        }
    };
    vk::present::TIMED.store(true, std::sync::atomic::Ordering::Relaxed);
    while let Some(flip) = mailbox.take() {
        if !flip.sized() {
            present::note_dropped();
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::warn!("native frame: flip {} has display size {}x{}: not presented", flip.ordinal, flip.width, flip.height));
            continue;
        }
        // L4: a flip the live engine copied the display buffer for shows that native image; a flip it made no picture for (nothing wrote the
        // display surface, `present_not_written`) shows the last native picture again; with no native picture yet, and without a live engine,
        // the flip is the hue clear as before.
        let ok = match flip.ticket.or(state.last) {
            Some(t) => {
                state.last = Some(t);
                let shown = state.show(&t);
                if flip.ticket.is_some() {
                    if let Some(path) = livepresent::nshot_due() {
                        match state.shot(&t, &path) {
                            Ok(()) => crate::info!("native frame: nshot flip {} -> {}", flip.ordinal, path.display()),
                            Err(e) => crate::error!("native frame: nshot flip {}: {e}", flip.ordinal),
                        }
                    }
                }
                shown
            }
            None => match state.clear_and_present(&flip) {
                Ok(ok) => ok,
                Err(e) => {
                    crate::error!("native frame: flip {}: {e}", flip.ordinal);
                    false
                }
            },
        };
        let (acquire_us, present_us) = vk::present::last_times();
        // (The present call's two blocking parts, by site: the acquire of a swapchain image, and the queue's present.)
        super::flipstats::blocked(super::flipstats::SITE_PRESENT_ACQUIRE, u64::from(acquire_us) * 1000);
        super::flipstats::blocked(super::flipstats::SITE_PRESENT_QUEUE, u64::from(present_us) * 1000);
        present::note_present(ok, PresentTimes { acquire_us, present_us }, Instant::now());
    }
    vk::present::TIMED.store(false, std::sync::atomic::Ordering::Relaxed);
    state.destroy();
}

/// The native image the clear goes to (display size) with the memory behind it.
struct Target {
    image: avk::Image,
    memory: avk::DeviceMemory,
    width: u32,
    height: u32,
}

struct Clearer {
    pool: avk::CommandPool,
    cmds: Vec<avk::CommandBuffer>,
    fences: Vec<avk::Fence>,
    slot: usize,
    target: Option<Target>,
    /// Images replaced by a size change, with the present count after which no present still reads them.
    retired: Vec<(Target, u64)>,
    presents: u64,
    /// The last native picture shown (L4).
    last: Option<Ticket>,
}

impl Clearer {
    fn new() -> Result<Self, String> {
        let c = ctx();
        unsafe {
            let pool = c
                .device
                .create_command_pool(&avk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(avk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(vk_lost("vkCreateCommandPool"))
                .map_err(|e| format!("command pool: {e}"))?;
            let cmds = c
                .device
                .allocate_command_buffers(&avk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(SLOTS as u32)).map_err(vk_lost("vkAllocateCommandBuffers"))
                .map_err(|e| format!("command buffers: {e}"))?;
            let mut fences = Vec::new();
            for _ in 0..SLOTS {
                fences.push(
                    c.device.create_fence(&avk::FenceCreateInfo::default().flags(avk::FenceCreateFlags::SIGNALED), None).map_err(vk_lost("vkCreateFence")).map_err(|e| format!("fence: {e}"))?,
                );
            }
            Ok(Self { pool, cmds, fences, slot: 0, target: None, retired: Vec::new(), presents: 0, last: None })
        }
    }

    /// The image for `w`x`h`: the current one, or a new one (the old one retires; `present` waits for its own
    /// fences two presents back, so it is free after that many more presents).
    fn target(&mut self, w: u32, h: u32) -> Result<(avk::Image, u32, u32), String> {
        if let Some(t) = &self.target
            && (t.width, t.height) == (w, h)
        {
            return Ok((t.image, w, h));
        }
        let t = make_target(w, h)?;
        let image = t.image;
        if let Some(old) = self.target.replace(t) {
            self.retired.push((old, self.presents + RETIRE_AFTER));
        }
        crate::info!("native frame: display image {w}x{h}");
        Ok((image, w, h))
    }

    /// Records the clear for `flip`, submits it, presents the image. True: the swapchain took the frame.
    fn clear_and_present(&mut self, flip: &Flip) -> Result<bool, String> {
        let c = ctx();
        let (image, w, h) = self.target(flip.width, flip.height)?;
        let slot = self.slot;
        self.slot = (self.slot + 1) % SLOTS;
        let (cmd, fence) = (self.cmds[slot], self.fences[slot]);
        unsafe {
            let fence_t = Instant::now();
            let waited = c.device.wait_for_fences(&[fence], true, present::FENCE_WAIT.as_nanos() as u64).map_err(vk_lost("vkWaitForFences"));
            super::flipstats::blocked_since(super::flipstats::SITE_PRESENT_FENCE, fence_t);
            if waited.is_err() {
                return Err(format!("the clear's fence did not signal within {:?}: {waited:?}", present::FENCE_WAIT));
            }
            c.device.reset_fences(&[fence]).map_err(vk_lost("vkResetFences")).map_err(|e| format!("reset fence: {e}"))?;
            c.device.reset_command_buffer(cmd, avk::CommandBufferResetFlags::empty()).map_err(vk_lost("vkResetCommandBuffer")).map_err(|e| format!("reset cmd: {e}"))?;
            c.device
                .begin_command_buffer(cmd, &avk::CommandBufferBeginInfo::default().flags(avk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer"))
                .map_err(|e| format!("begin: {e}"))?;
            // (The clear covers the whole image: the old contents are not kept, so the old layout is UNDEFINED. The
            // barrier's all-commands source also orders this clear after the previous present's blit from the image.)
            barrier(cmd, image, avk::ImageLayout::UNDEFINED, avk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let colour = avk::ClearColorValue { float32: present::clear_colour(flip.ordinal) };
            let range = avk::ImageSubresourceRange { aspect_mask: avk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            c.device.cmd_clear_color_image(cmd, image, avk::ImageLayout::TRANSFER_DST_OPTIMAL, &colour, &[range]);
            barrier(cmd, image, avk::ImageLayout::TRANSFER_DST_OPTIMAL, avk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).map_err(|e| format!("end: {e}"))?;
        }
        c.submit(cmd, &[], &[], fence)?;
        let ok = vk::present::present(vk::present::Source::Image {
            image,
            format: FORMAT,
            layout: avk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            width: w,
            height: h,
            hdr: false,
        });
        self.presents += 1;
        let now = self.presents;
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].1 <= now {
                destroy_target(&self.retired.swap_remove(i).0);
            } else {
                i += 1;
            }
        }
        Ok(ok)
    }

    /// Presents the native image of a ticket: the live engine's copy of the display buffer, in GENERAL (blitted in place), ordered after the
    /// copy by the queue (`livepresent`). True: the swapchain took the frame.
    fn show(&mut self, t: &Ticket) -> bool {
        let ok = vk::present::present(vk::present::Source::Image {
            image: <avk::Image as avk::Handle>::from_raw(t.image),
            format: avk::Format::from_raw(t.format),
            layout: avk::ImageLayout::GENERAL,
            width: t.width,
            height: t.height,
            hdr: false,
        });
        self.presents += 1;
        ok
    }

    /// `nshot`: the ticket's image read back, converted by its display format (`offscreen::display_rgba8`) and written as a PNG. Test side: its own
    /// command buffer and fence, waited for here (the worker's thread; the reader never waits for it).
    fn shot(&mut self, t: &Ticket, path: &std::path::Path) -> Result<(), String> {
        let c = ctx();
        let format = avk::Format::from_raw(t.format);
        let layout = DisplayLayout::of(format).ok_or("not a display format")?;
        let bytes = 4 * t.width as u64 * t.height as u64;
        let (buf, mem, ptr) = c.host_buffer(bytes, avk::BufferUsageFlags::TRANSFER_DST)?;
        let image = <avk::Image as avk::Handle>::from_raw(t.image);
        let done = (|| unsafe {
            let cmd = c.device.allocate_command_buffers(&avk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).map_err(vk_lost("vkAllocateCommandBuffers")).map_err(|e| format!("shot cmd: {e}"))?[0];
            let fence = c.device.create_fence(&avk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")).map_err(|e| format!("shot fence: {e}"))?;
            let r = (|| {
                c.device.begin_command_buffer(cmd, &avk::CommandBufferBeginInfo::default().flags(avk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).map_err(|e| format!("begin: {e}"))?;
                // (The same barrier the present's blit takes: the copy's writes visible, GENERAL kept.)
                barrier(cmd, image, avk::ImageLayout::GENERAL, avk::ImageLayout::GENERAL);
                let region = avk::BufferImageCopy::default()
                    .image_subresource(avk::ImageSubresourceLayers { aspect_mask: avk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(avk::Extent3D { width: t.width, height: t.height, depth: 1 });
                c.device.cmd_copy_image_to_buffer(cmd, image, avk::ImageLayout::GENERAL, buf, &[region]);
                c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).map_err(|e| format!("end: {e}"))?;
                c.submit(cmd, &[], &[], fence)?;
                c.device.wait_for_fences(&[fence], true, present::FENCE_WAIT.as_nanos() as u64).map_err(vk_lost("vkWaitForFences")).map_err(|e| format!("shot fence wait: {e}"))
            })();
            if r.is_ok() {
                c.device.destroy_fence(fence, None);
                c.device.free_command_buffers(self.pool, &[cmd]);
            }
            r
        })();
        let out = done.map(|()| {
            let raw = unsafe { std::slice::from_raw_parts(ptr, bytes as usize) };
            offscreen::display_rgba8(layout, raw, t.width, t.height)
        });
        // (A buffer the device may still write is kept when the wait failed.)
        if out.is_ok() {
            unsafe {
                c.device.destroy_buffer(buf, None);
                c.device.free_memory(mem, None);
            }
        }
        let rgba = out?;
        std::fs::write(path, crate::gpu::png::encode(t.width, t.height, &rgba)).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// At stop: waits for the queue's work, then frees everything.
    fn destroy(&mut self) {
        let c = ctx();
        unsafe {
            {
                let q = c.queue.lock();
                c.device.queue_wait_idle(*q).map_err(vk_lost("vkQueueWaitIdle")).ok();
            }
            for (t, _) in self.retired.drain(..) {
                destroy_target(&t);
            }
            if let Some(t) = self.target.take() {
                destroy_target(&t);
            }
            for &f in &self.fences {
                c.device.destroy_fence(f, None);
            }
            c.device.destroy_command_pool(self.pool, None);
        }
    }
}

/// Presents after which an image replaced by a size change is not read any more: `present` waits for the fence of
/// the present two calls back before it records, so the present that read the image has finished by then.
const RETIRE_AFTER: u64 = 3;

fn make_target(w: u32, h: u32) -> Result<Target, String> {
    let c = ctx();
    unsafe {
        let ici = avk::ImageCreateInfo::default()
            .image_type(avk::ImageType::TYPE_2D)
            .format(FORMAT)
            .extent(avk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(avk::SampleCountFlags::TYPE_1)
            .tiling(avk::ImageTiling::OPTIMAL)
            .usage(avk::ImageUsageFlags::TRANSFER_DST | avk::ImageUsageFlags::TRANSFER_SRC);
        let image = c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")).map_err(|e| format!("create image {w}x{h}: {e}"))?;
        let memory = match c.alloc(c.device.get_image_memory_requirements(image), avk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        if let Err(e) = c.device.bind_image_memory(image, memory, 0).map_err(vk_lost("vkBindImageMemory")) {
            c.device.destroy_image(image, None);
            c.device.free_memory(memory, None);
            return Err(format!("bind image: {e}"));
        }
        Ok(Target { image, memory, width: w, height: h })
    }
}

fn destroy_target(t: &Target) {
    let c = ctx();
    unsafe {
        c.device.destroy_image(t.image, None);
        c.device.free_memory(t.memory, None);
    }
}

/// `vk/present.rs`'s image barrier (all commands to all commands, one colour mip).
fn barrier(cmd: avk::CommandBuffer, img: avk::Image, old: avk::ImageLayout, new: avk::ImageLayout) {
    let c = ctx();
    let b = avk::ImageMemoryBarrier::default()
        .src_access_mask(avk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(avk::AccessFlags::MEMORY_READ | avk::AccessFlags::MEMORY_WRITE)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(avk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(avk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(avk::ImageSubresourceRange { aspect_mask: avk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
    unsafe {
        c.device.cmd_pipeline_barrier(cmd, avk::PipelineStageFlags::ALL_COMMANDS, avk::PipelineStageFlags::ALL_COMMANDS, avk::DependencyFlags::empty(), &[], &[], &[b]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_off_starts_nothing() {
        // DS_NATIVE_FRAME is not set in the test environment: no worker, no thread, no started mark, no row.
        if present::enabled() {
            return;
        }
        assert!(start().is_none());
    }

    #[test]
    fn no_vulkan_no_worker() {
        // The unit tests never bring Vulkan up: even a forced start refuses (and says so) without a thread.
        if vk::try_ctx().is_some() {
            return;
        }
        assert!(start_forced().is_none());
    }
}
