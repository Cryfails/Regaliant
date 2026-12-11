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

pub struct Share {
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

impl Exec {
    /// Opens the share: `SHARE_SLOTS` `width`x`height` `format` images with exportable memory,
    /// and their handles for the importer. Fails without VK_KHR_external_memory_win32.
    pub fn share_open(&mut self, width: u32, height: u32, format: vk::Format) -> Result<Vec<SlotHandle>, String> {
        let ext = self.gpu.ext_mem.clone().ok_or("the device lacks VK_KHR_external_memory_win32")?;
        if self.share.is_some() {
            return Err("the share is open already".into());
        }
        let mut sh = Share { width, height, format, images: Vec::new(), memories: Vec::new(), released: Vec::new(), local: false, fg: None };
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
        let mut sh = Share { width, height, format, images: Vec::new(), memories: Vec::new(), released: Vec::new(), local: true, fg: None };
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

    /// Copies level 0 of `src` (the share's size and format) into slot `slot` after the work
    /// recorded so far, releases the slot to the external family and submits: the timeline
    /// value that tells the copy done (`done`). `fg`: frame generation's inputs of the same
    /// picture (the HUD-less picture, the UI alpha: images of the share's size in GENERAL),
    /// copied into the slot's own beside it (`share_open_fg`).
    pub fn share_copy(&mut self, src: &NImage, slot: usize, fg: Option<(vk::Image, vk::Image)>) -> Result<u64, String> {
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
