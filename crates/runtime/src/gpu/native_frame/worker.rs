//! Native frame worker: presents the latest available display ticket at the configured rate.
//!
//! It owns its own command pool, command buffers and fences, one native image at the display size, and submits its
//! clear with `Ctx::submit` (no old executor batch). The swapchain uses the shared Vulkan presenter
//! (`vk::present::present_native` with `Source::Image`): the window, HDR, exclusive fullscreen, resize and overlay handling
//! stay in one place. What was transformed from `vk/present.rs`: the pool, command buffer and fence ring (`FRAMES`
//! slots, SIGNALED fences, wait, reset, one-time submit), the all-commands image `barrier`, and the one-queue submit.
//! Acquire and queue present time come from `vk::present::TIMED`/`present::last_times`.

use crate::gpu::native_frame::hostlife::vk_lost;
use super::images::SharedPlacer;
use super::livepresent::{self, Ticket};
use super::present::{self, Flip, FlipSink, Mailbox, PresentSink, PresentTimes};
use super::present::validation::{self, WindowEvent, WindowResult, WindowSource};
use crate::gpu::vk::{self, ctx};
use ash::vk as avk;
use std::sync::Arc;
use std::time::Instant;

pub(crate) use super::{output_settings, scheduling};

/// Command buffers and fences in the ring (the clear for flip n uses slot n % SLOTS).
const SLOTS: usize = 2;
/// The image's format: opaque 8-bit, linear-blittable on every device the old path presents from.
const FORMAT: avk::Format = avk::Format::R8G8B8A8_UNORM;

/// The running worker. Dropping it stops the thread and frees its Vulkan objects.
pub(crate) struct Worker {
    mailbox: Arc<Mailbox>,
    wake_pacer: Arc<crate::thread::Waker>,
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
    let wake_pacer = Arc::new(crate::thread::Waker::new());
    let pacer = wake_pacer.clone();
    let thread = std::thread::Builder::new()
        .name("native-frame-present".into())
        .spawn(move || run(rx, &pacer))
        .map_err(|e| crate::error!("native frame: present refused: worker_thread_not_started ({e})"))
        .ok()?;
    present::mark_started(true);
    crate::info!("native frame: present worker started (DS_NATIVE_FRAME=1)");
    Some((Worker { mailbox: mailbox.clone(), wake_pacer, thread: Some(thread) }, Arc::new(PresentSink::new(mailbox))))
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.mailbox.close();
        self.wake_pacer.wake();
        if let Some(t) = self.thread.take() {
            t.join().ok();
        }
        present::mark_started(false);
    }
}

fn run(mailbox: Arc<Mailbox>, wake_pacer: &crate::thread::Waker) {
    crate::log::set_thread_name("native-frame-present");
    super::flipstats::register_thread(super::flipstats::ROLE_PRESENT);
    let mut state = match Clearer::new() {
        Ok(s) => s,
        Err(e) => {
            crate::error!("native frame: present worker: {e}");
            // Keep taking flips so the reader never blocks on a full box; each one counts as dropped.
            while let Some(flip) = mailbox.take() {
                if validation::ENABLED {
                    flip.window_event(window_source(&flip, None).1).report(WindowResult::Failed);
                }
                present::note_dropped();
            }
            return;
        }
    };
    vk::present::TIMED.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut last_start = None;
    loop {
        if let Some(start) = last_start {
            let gap = crate::hle::libs::videoout::native_present_gap();
            if !gap.is_zero() {
                let wait = scheduling::remaining(start, gap, Instant::now());
                if !wait.is_zero() {
                    crate::thread::sleep_or_wake(wait, wake_pacer);
                }
            }
        }
        let Some(mut flip) = mailbox.take() else { break };
        // A flip with no display size to show (blank, unsized, oversized) is named, counted and logged once per kind; nothing is presented
        // for it, so the last picture stays (D200). One relaxed add on this thread.
        if present::refuse_unshowable(&flip) {
            continue;
        }
        let start = Instant::now();
        // L4: a flip the live engine copied the display buffer for shows that native image; a flip with a display address no command wrote and
        // no image held carries a ticket too: the game's memory there made into an image (counted apart as `presented_from_memory`), or, where
        // the address is not mapped at all, black (`display_unmapped`, `presented_unwritten_black`), so a run tells either from a game image;
        // a flip it made no picture for (no display address or size, a refused copy) shows the last native picture again;
        // with no native picture yet, and without a live engine, the flip is the hue clear as before.
        let (kind, source) = window_source(&flip, state.last.as_ref());
        let event = validation::ENABLED.then(|| flip.window_event(source));
        let ok = if let Some(t) = flip.ticket.take() {
            let shown = state.show(&t, flip.ordinal, event);
            if shown && let Some(path) = livepresent::nshot_due() {
                match super::lr::shot::shot_image(&t, &path) {
                    Ok(()) => crate::info!("native frame: nshot flip {} -> {}", flip.ordinal, path.display()),
                    Err(e) => crate::error!("native frame: nshot flip {}: {e}", flip.ordinal),
                }
            }
            remember(&mut state.last, t, shown);
            shown
        } else if let Some(t) = state.last.take() {
            let shown = state.show(&t, flip.ordinal, event);
            state.last = Some(t);
            shown
        } else {
            match state.clear_and_present(&flip, event) {
                Ok(ok) => ok,
                Err(e) => {
                    crate::error!("native frame: flip {}: {e}", flip.ordinal);
                    if let Some(event) = event {
                        event.report(WindowResult::Failed);
                    }
                    false
                }
            }
        };
        let (acquire_us, present_us) = vk::present::last_times();
        // (The present call's two blocking parts, by site: the acquire of a swapchain image, and the queue's present.)
        super::flipstats::blocked(super::flipstats::SITE_PRESENT_ACQUIRE, u64::from(acquire_us) * 1000);
        super::flipstats::blocked(super::flipstats::SITE_PRESENT_QUEUE, u64::from(present_us) * 1000);
        present::note_present(ok, PresentTimes { acquire_us, present_us }, Instant::now());
        if ok {
            last_start = Some(start);
        }
        livepresent::note_shown(kind, ok);
    }
    vk::present::TIMED.store(false, std::sync::atomic::Ordering::Relaxed);
    state.destroy();
}

fn window_source(flip: &Flip, last: Option<&Ticket>) -> (livepresent::Shown, WindowSource) {
    use livepresent::Shown;
    if let Some(ticket) = &flip.ticket {
        // A black ticket and a picture made from guest memory are fresh copies for the window's record, but not game-drawn images for the counters
        // (`presented_unwritten_black`, `presented_from_memory`, apart from `presented_new_picture`).
        let shown = if ticket.is_unwritten() {
            Shown::UnwrittenBlack
        } else if ticket.is_from_memory() {
            Shown::FromMemory
        } else {
            Shown::NewPicture
        };
        return (shown, ticket.validation_copy().map_or(WindowSource::Untracked, WindowSource::Fresh));
    }
    let Some(last) = last else { return (Shown::HueClear, WindowSource::Diagnostic) };
    match last.validation_copy() {
        Some(copy) if flip.repeat == Some(copy) => (Shown::GameRepeat, WindowSource::GameRepeat(copy)),
        Some(copy) => (Shown::RefusedRepeat, WindowSource::RefusedRepeat(copy)),
        None => (Shown::RefusedRepeat, WindowSource::Untracked),
    }
}

fn remember(last: &mut Option<Ticket>, ticket: Ticket, queued: bool) {
    if queued {
        // Keep the accepted copy leased for a possible repeat.
        *last = Some(ticket);
    }
}

#[cfg(test)]
#[test]
fn w8_a_black_ticket_is_counted_apart_from_a_game_picture_and_a_repeat_of_it_is_a_repeat() {
    use livepresent::Shown;
    let mailbox = Arc::new(Mailbox::new());
    let sink = PresentSink::new(mailbox.clone());
    let (black_info, black) = livepresent::tests::record_black_ticket();
    let [(game_info, game), _, _] = livepresent::tests::record_three_display_tickets();
    let post = |info: super::effects::FlipInfo, ticket| {
        sink.flip_with(info.display_ordinal, info.address, info.width, info.height, info.pixel_format as u32, Some(ticket));
    };
    post(black_info, black.clone());
    let flip = mailbox.take().unwrap();
    assert_eq!(window_source(&flip, None).0, Shown::UnwrittenBlack);
    post(game_info, game);
    let flip = mailbox.take().unwrap();
    assert_eq!(window_source(&flip, None).0, Shown::NewPicture, "a game picture is still a new picture");
    // A flip with no ticket after the black one repeats it (the worker's last picture), as it repeats any picture.
    sink.flip(3, black_info.address, black_info.width, black_info.height, black_info.pixel_format as u32);
    let again = mailbox.take().unwrap();
    assert_eq!(window_source(&again, Some(&black)).0, Shown::RefusedRepeat);
    // The counters keep it apart: the row has its own token for it (process-wide counters: other tests may add too, so only a rise is checked).
    let token = || livepresent::row().split(' ').find_map(|t| t.strip_prefix("presented_unwritten_black=")?.parse::<u64>().ok()).unwrap();
    let before = token();
    livepresent::note_shown(Shown::UnwrittenBlack, true);
    assert!(token() > before);
}

#[cfg(test)]
#[test]
fn w8_a_memory_ticket_is_counted_apart_from_a_game_picture_and_from_black_and_a_repeat_of_it_is_a_repeat() {
    use livepresent::Shown;
    let mailbox = Arc::new(Mailbox::new());
    let sink = PresentSink::new(mailbox.clone());
    let (memory_info, memory) = livepresent::tests::record_memory_ticket();
    let (black_info, black) = livepresent::tests::record_black_ticket();
    let [(game_info, game), _, _] = livepresent::tests::record_three_display_tickets();
    let post = |info: super::effects::FlipInfo, ticket| {
        sink.flip_with(info.display_ordinal, info.address, info.width, info.height, info.pixel_format as u32, Some(ticket));
    };
    post(memory_info, memory.clone());
    let flip = mailbox.take().unwrap();
    assert_eq!(window_source(&flip, None).0, Shown::FromMemory, "memory contents are not a game-drawn picture");
    post(black_info, black);
    let flip = mailbox.take().unwrap();
    assert_eq!(window_source(&flip, None).0, Shown::UnwrittenBlack, "and not black either");
    post(game_info, game);
    let flip = mailbox.take().unwrap();
    assert_eq!(window_source(&flip, None).0, Shown::NewPicture);
    // A flip with no ticket after the memory one repeats it, as it repeats any picture.
    sink.flip(4, memory_info.address, memory_info.width, memory_info.height, memory_info.pixel_format as u32);
    let again = mailbox.take().unwrap();
    assert_eq!(window_source(&again, Some(&memory)).0, Shown::RefusedRepeat);
    // The row has its own token (process-wide counters: other tests may add too, so only a rise is checked).
    let token = || livepresent::row().split(' ').find_map(|t| t.strip_prefix("presented_from_memory=")?.parse::<u64>().ok()).unwrap();
    let before = token();
    livepresent::note_shown(Shown::FromMemory, true);
    assert!(token() > before);
}

#[cfg(test)]
#[test]
fn w8_window_copies_replacement_failed_and_intentional_repeat() {
    use super::effects::FlipInfo;
    use livepresent::Shown;
    let mailbox = Arc::new(Mailbox::new());
    let sink = PresentSink::new(mailbox.clone());
    let [(a, first), (b, second), (c, third)] = livepresent::tests::record_three_display_tickets();
    assert_ne!(a.address, b.address);
    assert_eq!(a.address, c.address);
    let post = |info: FlipInfo, ticket| {
        sink.flip_with(info.display_ordinal, info.address, info.width, info.height, info.pixel_format as u32, Some(ticket));
    };
    let mut last = None;
    let copies = [&first, &second, &third].map(|ticket| ticket.validation_copy().unwrap());
    for ((info, ticket), copy) in [(a, first.clone()), (b, second.clone()), (c, third.clone())].into_iter().zip(copies) {
        post(info, ticket);
        let mut flip = mailbox.take().unwrap();
        assert_eq!(window_source(&flip, last.as_ref()), (Shown::NewPicture, WindowSource::Fresh(copy)));
        remember(&mut last, flip.ticket.take().unwrap(), true);
    }
    assert_ne!(copies[0], copies[2]);
    let mut replayed = c;
    replayed.display_ordinal += 1;
    post(replayed, third);
    // A reposted copy cannot replace the next genuine request.
    sink.flip(5, b.address, b.width, b.height, b.pixel_format as u32);
    assert_eq!(mailbox.take().unwrap().ordinal, 5);

    let [(a, failed), (b, replaced), (c, later)] = livepresent::tests::record_three_display_tickets();
    let failed_id = failed.validation_copy().unwrap();
    let a = FlipInfo { display_ordinal: 6, ..a };
    post(a, failed);
    let mut attempt = mailbox.take().unwrap();
    assert_eq!(window_source(&attempt, last.as_ref()).1, WindowSource::Fresh(failed_id));
    remember(&mut last, attempt.ticket.take().unwrap(), false);
    sink.repeat(7, a.address, a.width, a.height, a.pixel_format as u32, copies[2]);
    let repeat = mailbox.take().unwrap();
    assert_eq!(window_source(&repeat, last.as_ref()), (Shown::GameRepeat, WindowSource::GameRepeat(copies[2])));
    sink.repeat(8, a.address, a.width, a.height, a.pixel_format as u32, failed_id);
    let refused = mailbox.take().unwrap();
    assert_eq!(window_source(&refused, last.as_ref()), (Shown::RefusedRepeat, WindowSource::RefusedRepeat(copies[2])));
    assert_eq!(window_source(&refused, None), (Shown::HueClear, WindowSource::Diagnostic));

    let later_id = later.validation_copy().unwrap();
    post(FlipInfo { display_ordinal: 9, ..b }, replaced);
    post(FlipInfo { display_ordinal: 10, ..c }, later);
    let pending = mailbox.take().unwrap();
    assert_eq!(pending.ordinal, 10);
    assert_eq!(window_source(&pending, last.as_ref()).1, WindowSource::Fresh(later_id));
}

/// The native image the clear goes to (display size). Its memory is a range of a block of the shared image placer
/// (`images::SharedPlacer`), given back with the image.
struct Target {
    image: avk::Image,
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
    /// The last native picture taken (L4), kept for the repeated-picture path.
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
    fn clear_and_present(&mut self, flip: &Flip, event: Option<WindowEvent>) -> Result<bool, String> {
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
        let ok = vk::present::present_native(vk::present::Source::Image {
            image,
            format: FORMAT,
            layout: avk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            width: w,
            height: h,
            hdr: false,
        }, vk::present::Output::SDR, flip.ordinal, event);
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
    fn show(&mut self, t: &Ticket, ordinal: u64, event: Option<WindowEvent>) -> bool {
        let ok = vk::present::present_native(
            vk::present::Source::Image {
                image: <avk::Image as avk::Handle>::from_raw(t.image),
                format: avk::Format::from_raw(t.format),
                layout: avk::ImageLayout::GENERAL,
                width: t.width,
                height: t.height,
                hdr: false,
            },
            t.output,
            ordinal,
            event,
        );
        self.presents += 1;
        ok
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
        // Blocks no image is left in go back to the device (blocks of the store's images stay: the placer is shared).
        SharedPlacer::default().free_idle_on(c);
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
        // Device-local memory from the shared placer: a range of a block, or an allocation of its own where the device requires one.
        let placer = SharedPlacer::default();
        let placed = match placer.place_on(c, image) {
            Ok(p) => p,
            Err(e) => {
                super::bindless::destroy_owned_image(&c.device, image);
                return Err(e);
            }
        };
        if let Err(e) = c.device.bind_image_memory(image, placed.memory, placed.offset).map_err(vk_lost("vkBindImageMemory")) {
            super::bindless::destroy_owned_image(&c.device, image);
            placer.release_on(c, image);
            return Err(format!("bind image: {e}"));
        }
        Ok(Target { image, width: w, height: h })
    }
}

fn destroy_target(t: &Target) {
    let c = ctx();
    unsafe {
        super::bindless::destroy_owned_image(&c.device, t.image);
    }
    // The image is gone: its range goes back to its block (the block itself is freed at the worker's stop, `Clearer::destroy`).
    SharedPlacer::default().release_on(c, t.image);
}

/// `vk/present.rs`'s image barrier (all commands to all commands, one colour mip).
pub(crate) fn barrier(cmd: avk::CommandBuffer, img: avk::Image, old: avk::ImageLayout, new: avk::ImageLayout) {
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
