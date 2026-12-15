//! The executor's picture handed to another Vulkan device on this GPU without a copy through
//! the host (NATIVE-DESIGN.md 7h, 4): `SHARE_SLOTS` images whose memory is exported as Windows
//! handles (VK_KHR_external_memory_win32, dedicated allocations), for the translated renderer's
//! device to import. A picture is copied into a slot on the executor's queue, the slot then
//! released to the external queue family; the copy's submission signals the executor's own
//! timeline, which tells when the slot may be offered (`done`). Nothing here waits on the other
//! device, nor it on this one: which slot it has finished reading is the importer's to tell.

use super::images::NImage;
use super::{vkr, Exec};
use std::time::Instant;
use super::defer::Cmds;
use ash::vk;

/// Slots: one being written, one offered, one being read.
pub const SHARE_SLOTS: usize = 5;

/// The usage of the slots' images (the importer creates its own the same).
pub fn share_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED
}

/// A slot's exported memory: an NT handle (the importer closes it once imported) and the
/// allocation's size.
#[derive(Clone, Copy, Debug)]
pub struct SlotHandle {
    pub handle: isize,
    pub size: u64,
}

/// A local picture keeps its slot reserved even when reading the render
/// target directly. The presenter holds this lock from source selection
/// through queue submission. Never infer GPU completion from a dropped frame.
pub type PictureLease = std::sync::Arc<std::sync::Mutex<PictureSource>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PictureSource {
    Target(vk::Image),
    Snapshot(u64),
    Submitted(vk::Semaphore, u64),
}

struct Loan {
    image: vk::Image,
    slot: usize,
    bytes: u64,
    state: PictureLease,
}

fn picture_bytes(desc: super::ImageDesc) -> Option<u64> {
    use vk::Format as F;
    if desc.ty3d || desc.layers != 1 || desc.levels != 1 || desc.cube {
        return None;
    }
    match desc.format {
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 |
        F::B8G8R8A8_UNORM | F::R8G8B8A8_UNORM | F::B8G8R8A8_SRGB | F::R8G8B8A8_SRGB => {
            Some(u64::from(desc.width) * u64::from(desc.height) * 4)
        }
        _ => None,
    }
}

pub struct Share {
    loans: Vec<Loan>,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    images: Vec<vk::Image>,
    memories: Vec<vk::DeviceMemory>,
    /// Per slot: released to the external family by an earlier copy (a later one acquires it).
    released: Vec<bool>,
    /// Slots of this device's own (`share_open_local`): no export, no external family.
    local: bool,
    /// Frame generation's inputs beside each slot's picture (`share_open_fg`).
    fg: Option<FgSlots>,
    /// AMD frame generation's depth and motion vectors beside each slot's picture
    /// (`share_open_fgx`).
    fgx: Option<FgxSlots>,
}

/// AMD frame generation's inputs beside each local slot's picture (NATIVE-UPSCALERS.md, FSR
/// frame generation): the frame's depth (its depth aspect's 32-bit floats, `R32_SFLOAT`) and
/// motion vectors (`motion_format`), the share's size at most, copied from the buffers the
/// frame's TAA left them in with the picture (`share_copy`), for the presenter's prepare.
struct FgxSlots {
    depth: Vec<vk::Image>,
    motion: Vec<vk::Image>,
    memories: Vec<vk::DeviceMemory>,
    motion_format: vk::Format,
    /// Per slot: written by an earlier copy (in GENERAL since).
    written: Vec<bool>,
}

/// A picture's AMD frame generation inputs for `share_copy`: the buffers holding its depth and
/// motion vectors (tightly packed rows of `size`), written by the frame's work before the copy.
#[derive(Clone, Copy, Debug)]
pub struct FgxCopy {
    pub depth: vk::Buffer,
    pub motion: vk::Buffer,
    pub size: (u32, u32),
}

/// Frame generation's inputs beside each local slot's picture (NATIVE-UPSCALERS.md, DLSS-G): the
/// picture without the HUD (the slots' size and format) and the HUD's alpha (the slots' size,
/// `ui_format`), copied with the picture (`share_copy`).
struct FgSlots {
    hudless: Vec<vk::Image>,
    ui: Vec<vk::Image>,
    memories: Vec<vk::DeviceMemory>,
    ui_format: vk::Format,
    /// Per slot: written by an earlier copy (in GENERAL since).
    written: Vec<bool>,
}

fn loan_finished(state: &PictureLease, complete: impl FnOnce(vk::Semaphore, u64) -> bool) -> bool {
    let Ok(source) = state.try_lock() else { return false };
    match *source {
        PictureSource::Target(_) => std::sync::Arc::strong_count(state) == 1,
        PictureSource::Submitted(sem, n) => complete(sem, n),
        PictureSource::Snapshot(_) => false,
    }
}

#[test]
fn direct_picture_needs_the_actual_read_to_finish() {
    let state = PictureLease::new(std::sync::Mutex::new(PictureSource::Target(vk::Image::null())));
    let picture = state.clone();
    assert!(!loan_finished(&state, |_, _| true));
    drop(picture);
    assert!(loan_finished(&state, |_, _| false));
    let mut guard = state.lock().unwrap();
    *guard = PictureSource::Submitted(vk::Semaphore::null(), 8);
    assert!(!loan_finished(&state, |_, _| true));
    drop(guard);
    assert!(!loan_finished(&state, |_, n| 7 >= n));
    assert!(loan_finished(&state, |_, n| 8 >= n));
    *state.lock().unwrap() = PictureSource::Snapshot(42);
    assert!(!loan_finished(&state, |_, _| true));
}

#[test]
fn only_single_plane_pictures_use_the_direct_path() {
    let d = super::ImageDesc { width: 3840, height: 2160, format: vk::Format::A2B10G10R10_UNORM_PACK32, layers: 1, levels: 1, ty3d: false, cube: false };
    assert_eq!(picture_bytes(d), Some(33_177_600));
    assert_eq!(picture_bytes(super::ImageDesc { layers: 2, ..d }), None);
    assert_eq!(picture_bytes(super::ImageDesc { format: vk::Format::D32_SFLOAT, ..d }), None);
}

impl Exec {
    /// Opens the share: `SHARE_SLOTS` `width`x`height` `format` images with exportable memory,
    /// and their handles for the importer. Fails without VK_KHR_external_memory_win32.
    pub fn share_open(&mut self, width: u32, height: u32, format: vk::Format) -> Result<Vec<SlotHandle>, String> {
        let ext = self.gpu.ext_mem.clone().ok_or("the device lacks VK_KHR_external_memory_win32")?;
        if self.share.is_some() {
            return Err("the share is open already".into());
        }
        let mut sh = Share { loans: Vec::new(), width, height, format, images: Vec::new(), memories: Vec::new(), released: Vec::new(), local: false, fg: None, fgx: None };
        let mut handles = Vec::new();
        let r = (|| -> Result<(), String> {
            for _ in 0..SHARE_SLOTS {
                let mut ext_ci = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
                let ci = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(share_usage())
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .push_next(&mut ext_ci);
                let image = vkr(unsafe { self.gpu.device.create_image(&ci, None) }, "a shared image")?;
                sh.images.push(image);
                let req = unsafe { self.gpu.device.get_image_memory_requirements(image) };
                let mt = self.gpu.device_memory_type(req.memory_type_bits).ok_or("no memory type for a shared image")?;
                let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut export).push_next(&mut dedicated);
                let memory = vkr(unsafe { self.gpu.device.allocate_memory(&ai, None) }, "a shared image's memory")?;
                sh.memories.push(memory);
                vkr(unsafe { self.gpu.device.bind_image_memory(image, memory, 0) }, "bind a shared image")?;
                let handle = vkr(unsafe { ext.get_memory_win32_handle(&vk::MemoryGetWin32HandleInfoKHR::default().memory(memory).handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32)) }, "a shared image's handle")?;
                handles.push(SlotHandle { handle: handle as isize, size: req.size });
                sh.released.push(false);
            }
            Ok(())
        })();
        if let Err(e) = r {
            for h in &handles {
                unsafe { windows_sys::Win32::Foundation::CloseHandle(h.handle as _) };
            }
            Self::share_free(&self.gpu.device, &sh);
            return Err(e);
        }
        self.share = Some(sh);
        Ok(handles)
    }

    /// Opens the slots for this device's own presenter (the runtime's native presenter, native
    /// running on its own, NATIVE-DESIGN.md 7o): `SHARE_SLOTS` `width`x`height` `format` images
    /// in its video memory, nothing exported; their images, for the presenter to read.
    pub fn share_open_local(&mut self, width: u32, height: u32, format: vk::Format) -> Result<Vec<vk::Image>, String> {
        if self.share.is_some() {
            return Err("the share is open already".into());
        }
        let mut sh = Share { loans: Vec::new(), width, height, format, images: Vec::new(), memories: Vec::new(), released: Vec::new(), local: true, fg: None, fgx: None };
        let r = (|| -> Result<(), String> {
            for _ in 0..SHARE_SLOTS {
                let (image, memory) = self.slot_image(width, height, format)?;
                sh.images.push(image);
                sh.memories.push(memory);
                sh.released.push(false);
            }
            Ok(())
        })();
        if let Err(e) = r {
            Self::share_free(&self.gpu.device, &sh);
            return Err(e);
        }
        let images = sh.images.clone();
        self.share = Some(sh);
        Ok(images)
    }

    /// A local slot's image of `width`x`height` `format` in this device's video memory.
    fn slot_image(&self, width: u32, height: u32, format: vk::Format) -> Result<(vk::Image, vk::DeviceMemory), String> {
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(share_usage())
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = vkr(unsafe { self.gpu.device.create_image(&ci, None) }, "a picture slot")?;
        let req = unsafe { self.gpu.device.get_image_memory_requirements(image) };
        let made = self
            .gpu
            .device_memory_type(req.memory_type_bits)
            .ok_or_else(|| "no memory type for a picture slot".to_string())
            .and_then(|mt| vkr(unsafe { self.gpu.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) }, "a picture slot's memory"));
        let memory = match made {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.gpu.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        if let Err(e) = vkr(unsafe { self.gpu.device.bind_image_memory(image, memory, 0) }, "bind a picture slot") {
            unsafe {
                self.gpu.device.destroy_image(image, None);
                self.gpu.device.free_memory(memory, None);
            }
            return Err(e);
        }
        Ok((image, memory))
    }

    /// Frame generation's slots beside the local slots' pictures (made once per share, its
    /// size): the HUD-less pictures' (the share's format) and the UI alpha's (`ui_format`), for
    /// the presenter to read as it reads the pictures'.
    pub fn share_open_fg(&mut self, ui_format: vk::Format) -> Result<(Vec<vk::Image>, Vec<vk::Image>), String> {
        let (w, h, f) = {
            let sh = self.share.as_ref().ok_or("no share")?;
            if !sh.local {
                return Err("the slots are another device's".into());
            }
            if let Some(fg) = &sh.fg {
                return Ok((fg.hudless.clone(), fg.ui.clone()));
            }
            (sh.width, sh.height, sh.format)
        };
        let mut fg = FgSlots { hudless: Vec::new(), ui: Vec::new(), memories: Vec::new(), ui_format, written: Vec::new() };
        let r = (|| -> Result<(), String> {
            for _ in 0..SHARE_SLOTS {
                let (i, m) = self.slot_image(w, h, f)?;
                fg.hudless.push(i);
                fg.memories.push(m);
                let (i, m) = self.slot_image(w, h, ui_format)?;
                fg.ui.push(i);
                fg.memories.push(m);
                fg.written.push(false);
            }
            Ok(())
        })();
        if let Err(e) = r {
            Self::fg_free(&self.gpu.device, &fg);
            return Err(e);
        }
        let out = (fg.hudless.clone(), fg.ui.clone());
        if let Some(sh) = self.share.as_mut() {
            sh.fg = Some(fg);
        }
        Ok(out)
    }

    /// AMD frame generation's slots beside the local slots' pictures (made once per share, its
    /// size): the depth's (`R32_SFLOAT`) and the motion vectors' (`motion_format`), for the
    /// presenter to read as it reads the pictures'.
    pub fn share_open_fgx(&mut self, motion_format: vk::Format) -> Result<(Vec<vk::Image>, Vec<vk::Image>), String> {
        let (w, h) = {
            let sh = self.share.as_ref().ok_or("no share")?;
            if !sh.local {
                return Err("the slots are another device's".into());
            }
            if let Some(x) = &sh.fgx {
                if x.motion_format != motion_format {
                    return Err(format!("motion vectors in {motion_format:?} for slots of {:?}", x.motion_format));
                }
                return Ok((x.depth.clone(), x.motion.clone()));
            }
            (sh.width, sh.height)
        };
        let mut x = FgxSlots { depth: Vec::new(), motion: Vec::new(), memories: Vec::new(), motion_format, written: Vec::new() };
        let r = (|| -> Result<(), String> {
            for _ in 0..SHARE_SLOTS {
                let (i, m) = self.slot_image(w, h, vk::Format::R32_SFLOAT)?;
                x.depth.push(i);
                x.memories.push(m);
                let (i, m) = self.slot_image(w, h, motion_format)?;
                x.motion.push(i);
                x.memories.push(m);
                x.written.push(false);
            }
            Ok(())
        })();
        if let Err(e) = r {
            Self::fgx_free(&self.gpu.device, &x);
            return Err(e);
        }
        let out = (x.depth.clone(), x.motion.clone());
        if let Some(sh) = self.share.as_mut() {
            sh.fgx = Some(x);
        }
        Ok(out)
    }

    fn fgx_free(device: &ash::Device, x: &FgxSlots) {
        unsafe {
            for &i in x.depth.iter().chain(&x.motion) {
                device.destroy_image(i, None);
            }
            for &m in &x.memories {
                device.free_memory(m, None);
            }
        }
    }

    /// AMD frame generation's slots closed (it was turned off; the presenter reads them no
    /// more): freed once the GPU is past the work recorded so far.
    pub fn share_close_fgx(&mut self) {
        let Some(x) = self.share.as_mut().and_then(|s| s.fgx.take()) else { return };
        let device = self.gpu.device.clone();
        self.retire_fn(Box::new(move || Self::fgx_free(&device, &x)));
    }

    /// AMD frame generation's slots' motion vectors' format, if they are open.
    pub fn share_fgx_format(&self) -> Option<vk::Format> {
        self.share.as_ref().and_then(|s| s.fgx.as_ref()).map(|x| x.motion_format)
    }

    /// Frame generation's slots' UI format, if they are open.
    pub fn share_fg_ui_format(&self) -> Option<vk::Format> {
        self.share.as_ref().and_then(|s| s.fg.as_ref()).map(|f| f.ui_format)
    }

    fn fg_free(device: &ash::Device, fg: &FgSlots) {
        unsafe {
            for &i in fg.hudless.iter().chain(&fg.ui) {
                device.destroy_image(i, None);
            }
            for &m in &fg.memories {
                device.free_memory(m, None);
            }
        }
    }

    /// Closes the slots once this device is idle (the presenter done with them first: a size or
    /// format change of the pictures, `share_open_local` again after).
    pub fn share_close(&mut self) -> Result<(), String> {
        self.wait_idle()?;
        self.drop_share();
        Ok(())
    }

    /// The open share's size and format.
    pub fn share_desc(&self) -> Option<(u32, u32, vk::Format)> {
        self.share.as_ref().map(|s| (s.width, s.height, s.format))
    }

    /// No external memory, compute lane, extra inputs, or writable views.
    /// The registry checks views and guards future attachments and bindings.
    pub fn share_target(&mut self, src: &NImage, slot: usize) -> Result<Option<(u64, PictureLease)>, String> {
        let Some(bytes) = picture_bytes(src.desc) else { return Ok(None) };
        let Some(sh) = &self.share else { return Ok(None) };
        if !sh.local || src.shared || src.sparse.is_some() || src.aspect != vk::ImageAspectFlags::COLOR
            || (src.desc.width, src.desc.height, src.desc.format) != (sh.width, sh.height, sh.format)
            || slot >= sh.images.len() || self.lanes_active() || self.lane != 0
            || sh.loans.iter().any(|p| p.slot == slot)
        {
            return Ok(None);
        }
        // End even a deferred rendering batch. The submission signal makes
        // its writes available to the presenter's existing timeline wait.
        self.need_full();
        self.cb()?;
        self.flush()?;
        let state = PictureLease::new(std::sync::Mutex::new(PictureSource::Target(src.image)));
        self.share.as_mut().unwrap().loans.push(Loan { image: src.image, slot, bytes, state: state.clone() });
        Ok(Some((self.value, state)))
    }

    /// A slot may be recycled only when its picture has actually gone away
    /// or its read has completed. STALE_UPTO alone proves neither.
    pub fn picture_slot_free(&mut self, slot: usize) -> bool {
        let Some(sh) = &mut self.share else { return true };
        let Some(i) = sh.loans.iter().position(|p| p.slot == slot) else { return true };
        if !loan_finished(&sh.loans[i].state, |sem, n| unsafe {
            self.gpu.device.get_semaphore_counter_value(sem).is_ok_and(|done| done >= n)
        }) {
            return false;
        }
        self.stats.picture_saved += 2 * sh.loans.swap_remove(i).bytes;
        true
    }

    pub fn has_picture_loans(&self) -> bool {
        self.share.as_ref().is_some_and(|s| !s.loans.is_empty())
    }

    /// Before changing, exposing or retiring a display target. There are
    /// at most SHARE_SLOTS loans, including repeated flips of one image.
    pub fn before_picture_write(&mut self, img: &NImage) -> Result<(), String> {
        while let Some(i) = self.share.as_ref().and_then(|s| s.loans.iter().position(|p| p.image == img.image)) {
            let loan = &self.share.as_ref().unwrap().loans[i];
            let (slot, bytes) = (loan.slot, loan.bytes);
            let state = loan.state.clone();
            let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
            match *guard {
                PictureSource::Target(_) if std::sync::Arc::strong_count(&state) > 2 => {
                    // The window has not recorded a read. Save the original
                    // picture in its reserved slot before touching the source.
                    let ready = self.share_copy(img, slot, None, None)?;
                    // A shared queue must never wait on its own later
                    // submission (the submit thread may still hold it).
                    if self.gpu.pqueue.is_none() {
                        let start = Instant::now();
                        self.wait_value(self.submitted())?;
                        self.stats.picture_wait_ns += start.elapsed().as_nanos() as u64;
                    }
                    *guard = PictureSource::Snapshot(ready);
                    self.stats.late_snapshots += 1;
                }
                PictureSource::Submitted(sem, value) => {
                    // Only a successfully submitted read can get here.
                    let start = Instant::now();
                    let (sems, values) = ([sem], [value]);
                    let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values);
                    vkr(unsafe { self.gpu.device.wait_semaphores(&info, 20_000_000_000) }, "display target still in use")?;
                    self.stats.picture_wait_ns += start.elapsed().as_nanos() as u64;
                    self.stats.picture_saved += 2 * bytes;
                }
                PictureSource::Target(_) => self.stats.picture_saved += 2 * bytes, // dropped unshown
                PictureSource::Snapshot(_) => {}
            }
            self.share.as_mut().unwrap().loans.swap_remove(i);
        }
        Ok(())
    }

    /// Copies level 0 of `src` (the share's size and format) into slot `slot` after the work
    /// recorded so far, releases the slot to the external family and submits: the timeline
    /// value that tells the copy done (`done`). `fg`: frame generation's inputs of the same
    /// picture (the HUD-less picture, the UI alpha: images of the share's size in GENERAL),
    /// copied into the slot's own beside it (`share_open_fg`).
    ///
    /// `fgx`: AMD frame generation's depth and motion vectors of the same picture, from its
    /// buffers into the slot's own beside it (`share_open_fgx`).
    pub fn share_copy(&mut self, src: &NImage, slot: usize, fg: Option<(vk::Image, vk::Image)>, fgx: Option<FgxCopy>) -> Result<u64, String> {
        let (dst, released, w, h, local) = {
            let sh = self.share.as_ref().ok_or("no share")?;
            if (src.desc.width, src.desc.height, src.desc.format) != (sh.width, sh.height, sh.format) {
                return Err(format!("a {}x{} {:?} picture for {}x{} {:?} slots", src.desc.width, src.desc.height, src.desc.format, sh.width, sh.height, sh.format));
            }
            (*sh.images.get(slot).ok_or("no such slot")?, sh.released[slot], sh.width, sh.height, sh.local)
        };
        // (After everything recorded before it: a full barrier first.)
        self.need_full();
        let cb = self.cb()?;
        let family = self.gpu.family;
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        // The slot from the external family (once it has been there) for the copy.
        let acquire = vk::ImageMemoryBarrier::default()
            .image(dst)
            .subresource_range(range)
            .old_layout(if released { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED })
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(if released { vk::QUEUE_FAMILY_EXTERNAL } else { vk::QUEUE_FAMILY_IGNORED })
            .dst_queue_family_index(if released { family } else { vk::QUEUE_FAMILY_IGNORED })
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        let copy = vk::ImageCopy { src_subresource: layers, src_offset: vk::Offset3D::default(), dst_subresource: layers, dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: w, height: h, depth: 1 } };
        // Released to the external family, in GENERAL (the importer acquires it so).
        let release = vk::ImageMemoryBarrier::default()
            .image(dst)
            .subresource_range(range)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(family)
            .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        unsafe {
            let d = &self.rc;
            if local {
                // (This device's own presenter reads the slot on its queue of the same family after
                // a wait on this copy's timeline value: GENERAL throughout, no ownership to pass.
                // Its last read is done before the slot is offered again, `consumed`.)
                let to = vk::ImageMemoryBarrier::default()
                    .image(dst)
                    .subresource_range(range)
                    .old_layout(if released { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED })
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to]);
                d.cmd_copy_image(cb, src.image, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::GENERAL, &[copy]);
                // (Frame generation's inputs into the slot's own, the same way.)
                if let (Some((hl, ui)), Some(slots)) = (fg, self.share.as_ref().and_then(|s| s.fg.as_ref())) {
                    let old = if slots.written[slot] { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED };
                    let to: Vec<vk::ImageMemoryBarrier> = [slots.hudless[slot], slots.ui[slot]]
                        .iter()
                        .map(|&i| vk::ImageMemoryBarrier::default().image(i).subresource_range(range).old_layout(old).new_layout(vk::ImageLayout::GENERAL).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE))
                        .collect();
                    d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &to);
                    d.cmd_copy_image(cb, hl, vk::ImageLayout::GENERAL, slots.hudless[slot], vk::ImageLayout::GENERAL, &[copy]);
                    d.cmd_copy_image(cb, ui, vk::ImageLayout::GENERAL, slots.ui[slot], vk::ImageLayout::GENERAL, &[copy]);
                }
                // (AMD frame generation's depth and motion vectors from their buffers, the frame's
                // render size at the slots' corner.)
                if let (Some(c), Some(x)) = (fgx, self.share.as_ref().and_then(|s| s.fgx.as_ref())) {
                    let old = if x.written[slot] { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED };
                    let to: Vec<vk::ImageMemoryBarrier> = [x.depth[slot], x.motion[slot]]
                        .iter()
                        .map(|&i| vk::ImageMemoryBarrier::default().image(i).subresource_range(range).old_layout(old).new_layout(vk::ImageLayout::GENERAL).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE))
                        .collect();
                    d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &to);
                    let (rw, rh) = (c.size.0.min(w), c.size.1.min(h));
                    let region = vk::BufferImageCopy::default().buffer_row_length(c.size.0).image_subresource(layers).image_extent(vk::Extent3D { width: rw, height: rh, depth: 1 });
                    d.cmd_copy_buffer_to_image(cb, c.depth, x.depth[slot], vk::ImageLayout::GENERAL, &[region]);
                    d.cmd_copy_buffer_to_image(cb, c.motion, x.motion[slot], vk::ImageLayout::GENERAL, &[region]);
                }
            } else {
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[acquire]);
                d.cmd_copy_image(cb, src.image, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::GENERAL, &[copy]);
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), &[], &[], &[release]);
            }
        }
        self.need_full();
        self.flush()?;
        if let Some(sh) = self.share.as_mut() {
            sh.released[slot] = true;
            if let (Some(_), Some(f)) = (fg, sh.fg.as_mut()) {
                f.written[slot] = true;
            }
            if let (Some(_), Some(x)) = (fgx, sh.fgx.as_mut()) {
                x.written[slot] = true;
            }
        }
        self.stats.shared_copies += 1;
        Ok(self.value)
    }

    /// Its device and timeline semaphore, for another thread to tell its work done (the
    /// window's present takes a shared picture once its copy is: `done_by`).
    pub fn timeline_probe(&self) -> (ash::Device, vk::Semaphore) {
        (self.gpu.device.clone(), self.timeline)
    }

    /// The timeline value of the last submission (its work done once the timeline reaches it). With
    /// the lanes' join, the join's (both lanes' work), as `wait_value` and `done` take it; the shared
    /// pictures keep lane 0's (`share_copy`, `timeline_probe`).
    pub fn submitted(&self) -> u64 {
        self.guest_sem().1
    }

    /// Waits until the work submitted up to timeline value `v` is done.
    pub fn wait_value(&mut self, v: u64) -> Result<(), String> {
        if self.done(v) {
            return Ok(());
        }
        let t = Instant::now();
        let sems = [self.guest_sem().0];
        let vals = [v];
        vkr(unsafe { self.gpu.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 20_000_000_000) }, "wait for a frame's work")?;
        self.stats.wait_ns += t.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Whether the work submitted up to timeline value `v` is done (no wait).
    pub fn done(&self, v: u64) -> bool {
        unsafe { self.gpu.device.get_semaphore_counter_value(self.guest_sem().0) }.is_ok_and(|d| d >= v)
    }

    fn share_free(device: &ash::Device, sh: &Share) {
        if let Some(fg) = &sh.fg {
            Self::fg_free(device, fg);
        }
        if let Some(x) = &sh.fgx {
            Self::fgx_free(device, x);
        }
        unsafe {
            for &i in &sh.images {
                device.destroy_image(i, None);
            }
            for &m in &sh.memories {
                device.free_memory(m, None);
            }
        }
    }

    /// At the executor's end (its work done): the slots' images and memory.
    pub(super) fn drop_share(&mut self) {
        if let Some(sh) = self.share.take() {
            Self::share_free(&self.gpu.device, &sh);
        }
    }
}
