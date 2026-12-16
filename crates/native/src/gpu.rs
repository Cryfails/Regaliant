//! The native GPU layer's first form (N1, docs/NATIVE-DESIGN.md): a Vulkan
//! 1.3 device with the features the native modules need, the bindless heap
//! (descriptor set `HEAP_SET` of `rdna::translate::native`), buffers by
//! device address, and compute pipelines made from native modules (timed:
//! the driver's compile is the preparation's cost per program).
//!
//! Standard Vulkan only where it can be: descriptor indexing, buffer device
//! addresses and timeline semaphores are core in 1.2, dynamic rendering and
//! synchronization2 in 1.3. Optional: fragment barycentrics, NVIDIA's
//! partitioned subgroups (modules that use them need them).

use ash::vk;
use rdna::translate::{native as nabi, BindingKind};

/// Heap sizes (indices) per binding: the float part, then the signed and the unsigned integer
/// parts (`rdna::translate::native::class_part`, 2026-12-06: before, one part of 1 << 16 and
/// 1 << 14).
pub const HEAP_SAMPLED_MAX: u32 = nabi::SAMPLED_FLOAT + 2 * nabi::SAMPLED_INT;
pub const HEAP_STORAGE_MAX: u32 = nabi::STORAGE_FLOAT + 2 * nabi::STORAGE_INT;
/// The top of each heap's float part the title's registry leaves free: indices the executor gives
/// T#s the title wrote after submitting (the runtime's `Reg::local_index`); of each integer part,
/// its top `HEAP_SAMPLED_INT_LOCAL` and `HEAP_STORAGE_INT_LOCAL`.
pub const HEAP_SAMPLED_LOCAL: u32 = 8192;
pub const HEAP_STORAGE_LOCAL: u32 = 2048;
pub const HEAP_SAMPLED_INT_LOCAL: u32 = 512;
pub const HEAP_STORAGE_INT_LOCAL: u32 = 512;

/// A heap's (`storage`) indices for views of `class` (`[start, end)`): the title's registry's,
/// given from the bottom, and the executor's own, given from the top.
pub fn heap_parts(storage: bool, class: rdna::translate::NumClass) -> ((u32, u32), (u32, u32)) {
    let (start, len) = nabi::class_part(storage, class);
    let local = match (storage, class) {
        (false, rdna::translate::NumClass::Float) => HEAP_SAMPLED_LOCAL,
        (true, rdna::translate::NumClass::Float) => HEAP_STORAGE_LOCAL,
        (false, _) => HEAP_SAMPLED_INT_LOCAL,
        (true, _) => HEAP_STORAGE_INT_LOCAL,
    };
    ((start.max(1), start + len - local), (start + len - local, start + len))
}
pub const HEAP_SAMPLERS_MAX: u32 = 1 << 11;
/// Push-constant bytes every pipeline layout declares.
pub const PUSH_BYTES: u32 = 128;

pub struct Gpu {
    pub(crate) maintenance8: bool,
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    /// `DS_NATIVE_SHARE_COMPUTE=1` (NATIVE-DESIGN.md 7m, measured first): a queue of the
    /// compute-only family beside `queue`, and the two families whose concurrent sharing the
    /// executor's buffers and its own images are made with (empty: exclusive to `family`).
    pub cqueue: Option<vk::Queue>,
    /// A second queue of that family (where it has two), on which the executor's lanes are joined
    /// (`Exec::join`): its submissions wait for both lanes and hold neither lane's queue.
    pub jqueue: Option<vk::Queue>,
    /// The queue of the executor's sparse binds where the device has one beside the graphics
    /// queue's (`bind_queue_from`; `DS_NATIVE_BIND_QUEUE=0`: None); `bind_queue` is the one to use.
    pub bqueue: Option<vk::Queue>,
    /// Which queue the binds go on and why (`bind_queue_from`), for the log once.
    pub bqueue_said: String,
    pub share_families: Vec<u32>,
    pub name: String,
    /// Every Vulkan device the loader listed, with what each lacks (`Gpu::new`'s pick).
    pub devices: String,
    /// The driver's version and pipeline cache UUID (hex): what a pipeline's driver data is made
    /// for (the preparation's notes, `libprep`).
    pub driver_id: String,
    pub subgroup_size: u32,
    /// Sparse buffers (the mirror) are available and enabled, with `SPARSE_SPACE_NEED` of
    /// sparse address space.
    pub sparse: bool,
    /// The device's sparse address space (`sparseAddressSpaceSize`), bytes.
    pub sparse_space: u64,
    /// Reads of a sparse buffer's unbound pages return zero (`residencyNonResidentStrict`).
    pub sparse_strict: bool,
    /// Sparse 2D images are available and enabled, their unbound parts read as zero: textures
    /// get video memory only for the parts the title has mapped (`Exec::make_texture`).
    pub sparse_image: bool,
    /// VK_EXT_image_view_min_lod is enabled: a view's lowest level (textures held without their
    /// top level, `exec::tex_less`).
    pub min_lod: bool,
    /// VK_NV_shader_subgroup_partitioned is enabled (store marks' partitioned form,
    /// `Spec::marks_part`).
    pub partitioned: bool,
    /// VK_EXT_external_memory_host (guest memory imported: alone mode's write-backs and copies
    /// in the GPU's order, `import_host`), and its pointers' and sizes' alignment.
    pub ext_host: Option<ash::ext::external_memory_host::Device>,
    pub import_align: u64,
    /// Every module declares maximal reconvergence (`decl`, `device_code`).
    pub max_reconv: bool,
    /// shaderDrawParameters is enabled: batched draws read their records by `DrawIndex`
    /// (`Exec::draw_items`).
    pub draw_params: bool,
    mem: vk::PhysicalDeviceMemoryProperties,
    pub heap_layout: vk::DescriptorSetLayout,
    heap_pool: vk::DescriptorPool,
    pub heap_set: vk::DescriptorSet,
    cmd_pool: vk::CommandPool,
    /// VK_EXT_conditional_rendering (the CP's COND_EXEC: draws and
    /// dispatches discarded when a word of the mirror is zero).
    pub cond: Option<ash::ext::conditional_rendering::Device>,
    /// VK_EXT_device_fault: what the driver says about a lost device.
    pub fault: Option<ash::ext::device_fault::Device>,
    /// VK_NV_device_diagnostic_checkpoints (on with `DS_NATIVE_EXEC_CHECKPOINTS=1`):
    /// a marker after each dispatch and draw, read back when its work does
    /// not end (`Exec::checkpoint_report`).
    pub ckpt: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    /// VK_AMD_buffer_marker: a value written once the work before has reached a stage, without
    /// a barrier (the title's labels at the end of the pipe, `DS_NATIVE_LABEL_MARKERS`).
    pub marker: Option<ash::amd::buffer_marker::Device>,
    /// The device's samplers may filter anisotropically and use
    /// `MIRROR_CLAMP_TO_EDGE` (both enabled when it has them).
    pub sampler_aniso: bool,
    pub mirror_clamp: bool,
    /// VK_KHR_external_memory_win32: images whose memory another device on
    /// this GPU imports (the picture handed to the translated renderer's
    /// device, `Exec::share_open`), and the GPU's id to tell it is the same.
    pub ext_mem: Option<ash::khr::external_memory_win32::Device>,
    pub device_uuid: [u8; 16],
    /// The window's surface functions (VK_KHR_surface, VK_KHR_win32_surface) and the swapchain's
    /// (VK_KHR_swapchain), where the loader and the device offer them: the native presenter
    /// (the runtime's `native_rt::present`, NATIVE-DESIGN.md 7o).
    pub surface_i: Option<ash::khr::surface::Instance>,
    pub win32_i: Option<ash::khr::win32_surface::Instance>,
    pub swapchain_d: Option<ash::khr::swapchain::Device>,
    /// VK_EXT_hdr_metadata where the device offers it: an HDR10 swapchain's mastering metadata.
    pub hdr_md: Option<ash::ext::hdr_metadata::Device>,
    /// VK_EXT_full_screen_exclusive where the device offers it: exclusive fullscreen held by the
    /// presenter for the PC setting Fullscreen, disallowed otherwise.
    pub fse: Option<ash::ext::full_screen_exclusive::Device>,
    /// An upscaler SDK's additions to the instance and the device (`Extras`): whether they were
    /// made (the present functions above then its proxies) and what happened to them.
    pub extras_on: bool,
    pub extras_said: String,
    /// The SDKs asked once the physical device was picked (`Ask`) whose additions the device was
    /// made with, and what happened to each.
    pub asks_on: Vec<&'static str>,
    pub asks_said: Vec<String>,
    /// The SDK's vkDeviceWaitIdle where it has the device (`device_idle`).
    pub wait_idle_proxy: Option<vk::PFN_vkDeviceWaitIdle>,
    /// A second queue of `family` for the presenter (None: the family has one queue, there is no
    /// swapchain, or `DS_NATIVE_PRESENT_SHARED=1`: the presenter then shares `queue`, its calls
    /// under `QUEUE_LOCK`).
    pub pqueue: Option<vk::Queue>,
    /// AMD's frame generation swapchain's own queues (`WANT_FG_QUEUES`), each (family, index,
    /// queue): its present queue, its image acquire queue, its async compute queue (None: not
    /// asked for, or the device lacks them: `fg_queues_said`).
    pub fg_queues: Option<[(u32, u32, vk::Queue); 3]>,
    pub fg_queues_said: String,
    /// VK_EXT_memory_budget is enabled (`device_budget`, `host_budget`).
    pub memory_budget: bool,
    /// Pageable device memory with priorities (VK_EXT_pageable_device_local_memory with
    /// VK_EXT_memory_priority, where the device offers both; `DS_NATIVE_PAGEABLE=0` off): a full
    /// card's driver may then move the lowest-priority memory to system memory instead of
    /// refusing an allocation. The mirror's blocks and the written-bit map's at the top priority
    /// (`top_priority`), the rest at the default.
    pub pageable: bool,
    /// Robust buffer access on the device: 0 off, 1 robustBufferAccess, 2 with robustness2's
    /// robustBufferAccess2 (`DS_NATIVE_ROBUST`).
    pub robust: u8,
    /// maintenance5's commands where robustness2 is on too (`want_m5`): the index buffers' sized
    /// binds.
    pub m5: Option<ash::khr::maintenance5::Device>,
    /// VK_KHR_pipeline_binary with VK_KHR_maintenance5 for its capture flag (`DS_NATIVE_PBIN=1`,
    /// where the device offers both): the pipeline store's binaries (NATIVE-DESIGN.md 9 step 3).
    /// `DS_NATIVE_PBIN_INTERNAL=0`: the driver's own cache off for the device.
    pub pbin: Option<std::sync::Arc<crate::pbin::Fns>>,
    /// VK_KHR_pipeline_executable_properties, with `DS_NATIVE_PIPE_STATS=1` where the device has
    /// it: the driver's statistics of a pipeline made with `CAPTURE_STATISTICS` (`native-gpu
    /// pipe-stats`: its registers and instructions for each form of a translation).
    pub exec_props: Option<ash::khr::pipeline_executable_properties::Device>,
    pub pbin_internal_off: bool,
    /// The driver's answers about pipeline binaries (`pbin::supported`), for the log.
    pub pbin_said: String,
    /// `pipelineCreationCacheControl` enabled: the store asks the driver whether a pipeline's
    /// data makes it (`store::Store::make`).
    pub cache_control: bool,
    /// The pipeline store (`open_store`), None without one (`DS_NATIVE_STORE=0`, cold boots,
    /// tools): pipelines are then made through `pcache`.
    pub store: Option<std::sync::Arc<crate::store::Store>>,
    /// Graphics pipelines by stage (`exec::GfxLibs`, NATIVE-DESIGN.md 9 step 4): where the device
    /// has pipeline libraries with fast linking and independent interpolation, unless
    /// `DS_NATIVE_GPL=0`.
    pub gfx_libs: Option<std::sync::Arc<crate::exec::GfxLibs>>,
    /// What the device said about pipeline libraries, for the log.
    pub gpl_said: String,
    /// The address book's messenger (`addrbook`), where the driver reports bindings.
    book: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// The pipeline cache (`load_pipeline_cache`, kept in a file), null
    /// without one, and whether pipelines were made since it was saved.
    pub pcache: vk::PipelineCache,
    pcache_path: Option<std::path::PathBuf>,
    pub pcache_dirty: std::sync::atomic::AtomicBool,
    /// A save of the pipeline cache under way (`save_pipeline_cache_async`).
    pcache_saver: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// This process's memory as the driver counts it (VK_EXT_memory_budget), for any thread
/// (`Gpu::budget`).
#[derive(Clone)]
pub struct Budget {
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    on: bool,
}

impl Budget {
    /// This process's usage of the largest device-local heap and its budget, bytes (every device
    /// of the process on this GPU together; None without VK_EXT_memory_budget).
    pub fn device(&self) -> Option<(u64, u64)> {
        self.heap(true)
    }

    /// The same for the largest heap that is not device-local (imported host memory and the
    /// system-memory fallback are there).
    pub fn host(&self) -> Option<(u64, u64)> {
        self.heap(false)
    }

    /// This process's usage of the largest device-local heap and the heap's size, bytes.
    pub fn device_and_size(&self) -> Option<(u64, u64)> {
        if !self.on {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let props = p2.memory_properties;
        let i = (0..props.memory_heap_count as usize).filter(|&i| props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| props.memory_heaps[i].size)?;
        Some((budget.heap_usage[i], props.memory_heaps[i].size))
    }

    /// This process's usage and budget of every heap, bytes, by heap index (None without
    /// VK_EXT_memory_budget): the form `rec_place` takes.
    pub fn heaps(&self) -> Option<Vec<(u64, u64)>> {
        if !self.on {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let n = p2.memory_properties.memory_heap_count as usize;
        Some((0..n).map(|i| (budget.heap_usage[i], budget.heap_budget[i])).collect())
    }

    fn heap(&self, local: bool) -> Option<(u64, u64)> {
        if !self.on {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let props = p2.memory_properties;
        let i = (0..props.memory_heap_count as usize).filter(|&i| props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) == local).max_by_key(|&i| props.memory_heaps[i].size)?;
        Some((budget.heap_usage[i], budget.heap_budget[i]))
    }
}

/// What made the video memory a driver refused (`ERROR_OUT_OF_DEVICE_MEMORY`, as a card's
/// driver does once the card is full, or refused on purpose past `DS_NATIVE_VRAM_REFUSE_MIB`).
#[derive(Clone, Copy)]
pub enum Refused {
    Slab,
    Own,
    Mirror,
    Marks,
    Buffer,
}

/// `Refused`'s kinds by name, in its order.
pub const REFUSED_KINDS: [&str; 5] = ["image slabs", "images' own memory", "the mirror's blocks", "the written-bit map's blocks", "buffers"];

/// By kind (`Refused`, three each): the refusals taken in system memory instead, their bytes (an
/// image slab's: the images' placed there), and those that failed as before (no memory type of
/// system memory for the resource, or that refused too: the command that needed it dropped).
pub static REFUSED: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

/// The memory type of system memory the mirror's blocks and the written-bit map's are taken in
/// when refused (`Mirror::sys_type`, `MarksMap::sys_type`), `u32::MAX` for none (they fail).
static SPARSE_SYS: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(u32::MAX) }; 2];

/// The refusals on purpose so far (`alloc`).
pub static REFUSED_ON_PURPOSE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The wave as one subgroup (`rdna::translate::Spec::wave_sg`, NATIVE-DESIGN.md 10) for the
/// programs lockstep mode takes: on where every compute subgroup of the device is 32 wide (its
/// least and largest subgroup sizes 32) with ballots and shuffles in compute shaders,
/// `DS_NATIVE_WAVESG=0` off. Set by `Gpu::new`, read by the runtime's compute specs.
pub static WAVE_SG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The device-local memory types, a bit each (`alloc`).
static LOCAL_TYPES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Device-local allocations refused on purpose once this process's use of video memory (the
/// budget probe) with them would pass `DS_NATIVE_VRAM_REFUSE_MIB`, as a full card's driver refuses
/// (one without pageable memory, `Gpu::pageable`; refused here with it too): the fallbacks tried
/// on a card that never refuses. Set with the device, None without it.
static REFUSE_PAST: std::sync::OnceLock<Option<(Budget, u64)>> = std::sync::OnceLock::new();

/// `DS_NATIVE_VRAM_FALLBACK=0` (diagnosis): a refused allocation fails as it did before, the
/// command that needed it dropped (`Gpu::system_memory_type` None).
pub fn fallback_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_VRAM_FALLBACK").ok().as_deref() != Some("0"))
}

/// Driver calls that may hold the driver's locks for long, by kind (0 sparse binds, 1 sparse
/// images made ahead, 2 memory allocations, 3 pipelines made): started and done, for the view
/// census's overlaps (`DS_NATIVE_VIEW_CENSUS`, the runtime's `native_rt::images`).
pub static DRIVER_CALLS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

/// What the pipeline store's crash lists held at its opening (`Gpu::open_store`), for the log.
pub static CRASH_SAID: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Checkpoints asked for by the runtime before the device is made (the last start lost its
/// device in its first frames): made as with `DS_NATIVE_EXEC_CHECKPOINTS=1`, where the driver
/// has them.
pub static CHECKPOINTS_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Checkpoints stopped (`Exec::checkpoint`): the start that asked for them passed its first frames
/// with its device (they cost the GPU ~5.5-7.5 ms a flip).
pub static CHECKPOINTS_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `f` counted in `DRIVER_CALLS` as kind `k`.
#[inline]
pub fn driver_call<T>(k: usize, f: impl FnOnce() -> T) -> T {
    DRIVER_CALLS[k][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let r = f();
    DRIVER_CALLS[k][1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    r
}

/// Writes `view` into the heap set `set` at `count` indices of `binding` from `from` (`Gpu::heap_fill`).
pub fn heap_fill(device: &ash::Device, set: vk::DescriptorSet, binding: u32, from: u32, count: u32, view: vk::ImageView) {
    let (ty, layout) = match binding {
        nabi::HEAP_SAMPLED => (vk::DescriptorType::SAMPLED_IMAGE, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        _ => (vk::DescriptorType::STORAGE_IMAGE, vk::ImageLayout::GENERAL),
    };
    let info = vec![vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: layout }; count as usize];
    let w = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).dst_array_element(from).descriptor_type(ty).image_info(&info);
    unsafe { device.update_descriptor_sets(&[w], &[]) };
}

/// Writes a view or sampler into the heap set `set` at `index` of `binding` (`Gpu::heap_put`; the
/// views made ahead write theirs from their thread, the heap's bindings updated after binding and
/// so each descriptor from any one thread).
pub fn heap_write(device: &ash::Device, set: vk::DescriptorSet, binding: u32, index: u32, view: vk::ImageView, sampler: vk::Sampler) {
    let (ty, layout) = match binding {
        nabi::HEAP_SAMPLED => (vk::DescriptorType::SAMPLED_IMAGE, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        nabi::HEAP_STORAGE => (vk::DescriptorType::STORAGE_IMAGE, vk::ImageLayout::GENERAL),
        _ => (vk::DescriptorType::SAMPLER, vk::ImageLayout::UNDEFINED),
    };
    let info = [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: layout }];
    let w = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).dst_array_element(index).descriptor_type(ty).image_info(&info);
    unsafe { device.update_descriptor_sets(&[w], &[]) };
}

/// `vkAllocateMemory`, refused on purpose past `DS_NATIVE_VRAM_REFUSE_MIB` (`REFUSE_PAST`).
pub fn alloc(d: &ash::Device, ai: &vk::MemoryAllocateInfo<'_>) -> Result<vk::DeviceMemory, vk::Result> {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(Some((b, past))) = REFUSE_PAST.get() {
        if is_local_type(ai.memory_type_index) && b.device().is_some_and(|(u, _)| u + ai.allocation_size > *past) {
            REFUSED_ON_PURPOSE.fetch_add(1, Relaxed);
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
    }
    driver_call(2, || unsafe { d.allocate_memory(ai, None) })
}

/// Whether memory type `mt` is device-local (`LOCAL_TYPES`).
pub fn is_local_type(mt: u32) -> bool {
    mt < 32 && LOCAL_TYPES.load(std::sync::atomic::Ordering::Relaxed) & (1 << mt) != 0
}

/// Memory from `make(mt)`, from `make(sys)` instead when the driver refuses it for want of video
/// memory and the resource can take a type of system memory (the GPU then reads it across the
/// bus): the memory and whether it is in system memory. A refusal is counted by `kind`.
pub fn or_system(kind: Refused, bytes: u64, mt: u32, sys: Option<u32>, make: impl Fn(u32) -> Result<vk::DeviceMemory, vk::Result>) -> Result<(vk::DeviceMemory, bool), vk::Result> {
    use std::sync::atomic::Ordering::Relaxed;
    let k = kind as usize * 3;
    match make(mt) {
        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => match sys.filter(|&t| t != mt).map(&make) {
            Some(Ok(m)) => {
                REFUSED[k].fetch_add(1, Relaxed);
                REFUSED[k + 1].fetch_add(bytes, Relaxed);
                Ok((m, true))
            }
            Some(Err(e)) => {
                REFUSED[k + 2].fetch_add(1, Relaxed);
                Err(e)
            }
            None => {
                REFUSED[k + 2].fetch_add(1, Relaxed);
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            }
        },
        r => r.map(|m| (m, false)),
    }
}

/// A refused allocation counted by `kind` (`REFUSED`) where the maker chose its fallback itself:
/// taken in system memory (`bytes`) or failed.
pub fn note_refused(kind: Refused, bytes: u64, fell_back: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let k = kind as usize * 3;
    if fell_back {
        REFUSED[k].fetch_add(1, Relaxed);
        REFUSED[k + 1].fetch_add(bytes, Relaxed);
    } else {
        REFUSED[k + 2].fetch_add(1, Relaxed);
    }
}

/// Every refusal so far, taken in system memory or failed (`REFUSED`).
pub fn refusals() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    (0..REFUSED_KINDS.len()).map(|k| REFUSED[3 * k].load(Relaxed) + REFUSED[3 * k + 2].load(Relaxed)).sum()
}

/// The refusals by kind for the memory line: "none", or each kind's taken in system memory (count,
/// MiB) and failed.
pub fn refused_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let v: Vec<String> = (0..REFUSED_KINDS.len())
        .filter_map(|k| {
            let (n, b, f) = (REFUSED[3 * k].load(Relaxed), REFUSED[3 * k + 1].load(Relaxed), REFUSED[3 * k + 2].load(Relaxed));
            (n + f > 0).then(|| format!("{} {n} taken in system memory ({} MiB), {f} failed", REFUSED_KINDS[k], b >> 20))
        })
        .collect();
    let purpose = REFUSED_ON_PURPOSE.load(Relaxed);
    let purpose = if purpose > 0 { format!("; {purpose} refused on purpose") } else { String::new() };
    let ty = |i: usize| match SPARSE_SYS[i].load(Relaxed) {
        u32::MAX => "none".to_string(),
        t => t.to_string(),
    };
    if v.is_empty() {
        "none".to_string()
    } else {
        format!("{}{purpose} (system memory's type for the mirror's blocks {}, the map's {})", v.join(", "), ty(0), ty(1))
    }
}

/// A memory type of `mem` among `bits` in system memory (not device-local, lazily allocated or
/// protected), one the CPU does not map first: where a refused allocation is taken instead.
fn system_type_in(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32) -> Option<u32> {
    let bad = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::LAZILY_ALLOCATED | vk::MemoryPropertyFlags::PROTECTED;
    let ok = |i: &u32| bits & (1 << i) != 0 && !mem.memory_types[*i as usize].property_flags.intersects(bad);
    (0..mem.memory_type_count).filter(ok).find(|&i| !mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).or_else(|| (0..mem.memory_type_count).find(ok))
}

/// Where the executor's record ring lives (`rec_place`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecPlace {
    /// The records written straight into memory type `.0`: device-local, host-visible and
    /// coherent, so the shaders read them at video memory's speed with no copy.
    InPlace(u32),
    /// The records written in system memory and copied to video memory by the GPU (the form
    /// before), and why not in place.
    Copy(&'static str),
}

/// How many rings the CPU-visible video memory heap must hold to be taken for the records: the
/// 256 MiB window of a card without a resizable BAR is not (the ring is 128 MiB).
pub const REC_HEAP_RINGS: u64 = 16;
/// How many rings of the heap's budget must be free (`VK_EXT_memory_budget`).
pub const REC_BUDGET_RINGS: u64 = 2;

/// The place for a record ring of `ring` bytes by what the device reports: `mem` its memory
/// types and heaps, `budget` each heap's (usage, budget) where VK_EXT_memory_budget is on,
/// `type_bits` the memory types a buffer with the ring's usage can take. In place only in a
/// device-local, host-visible, coherent type of such a type whose heap holds at least
/// `REC_HEAP_RINGS` rings and, with the budget known, has `REC_BUDGET_RINGS` rings of it free. A
/// card is never named: a resizable BAR, a unified memory device and a card with only the small
/// window report themselves through these.
pub fn rec_place(mem: &vk::PhysicalDeviceMemoryProperties, budget: Option<&[(u64, u64)]>, type_bits: u32, ring: u64) -> RecPlace {
    use vk::MemoryPropertyFlags as F;
    let (mut seen, mut coherent, mut big) = (false, false, false);
    for i in 0..mem.memory_type_count.min(32) {
        if type_bits & (1 << i) == 0 {
            continue;
        }
        let t = mem.memory_types[i as usize];
        if !t.property_flags.contains(F::DEVICE_LOCAL | F::HOST_VISIBLE) || t.property_flags.intersects(F::LAZILY_ALLOCATED | F::PROTECTED) {
            continue;
        }
        seen = true;
        if !t.property_flags.contains(F::HOST_COHERENT) {
            continue;
        }
        coherent = true;
        let h = t.heap_index as usize;
        if h >= mem.memory_heap_count as usize || mem.memory_heaps[h].size < ring.saturating_mul(REC_HEAP_RINGS) {
            continue;
        }
        big = true;
        if let Some(b) = budget {
            // (A heap the report leaves out is a budget unknown: taken as short.)
            match b.get(h) {
                Some(&(usage, limit)) if limit.saturating_sub(usage) >= ring.saturating_mul(REC_BUDGET_RINGS) => {}
                _ => continue,
            }
        }
        return RecPlace::InPlace(i);
    }
    RecPlace::Copy(if !seen {
        "no device-local host-visible memory type"
    } else if !coherent {
        "not coherent"
    } else if !big {
        "the CPU-visible video memory is the small window"
    } else {
        "the video memory budget is short"
    })
}

fn vkr<T>(r: Result<T, vk::Result>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

/// The span of guest addresses the executor's mirror covers (`Gpu::mirror`; the runtime's
/// `SPAN_BASE`..`SPAN_END`): one sparse buffer of 96 GiB.
pub const MIRROR_SPAN: u64 = 0x18_0000_0000;

/// The sparse address space a device needs for native: the mirror, the written-bit map (~1 GiB)
/// and 4 GiB of sparse textures (one refused is made whole). Players' AMD and Intel cards offered
/// 16-128 TiB (main's logs), NVIDIA's offer 1 TiB, and the hardware database lists Windows
/// devices with 2 to 60 GiB (NATIVE-HARDWARE.md 3).
pub const SPARSE_SPACE_NEED: u64 = MIRROR_SPAN + (5 << 30);

/// The executor's queue (`Gpu::queue`) used by one thread at a time (Vulkan keeps a queue's calls
/// apart): the submission thread, the executor's own submits and binds, and the native presenter
/// where it shares that queue (a graphics family with one queue, as AMD's and Intel's drivers
/// give, or `DS_NATIVE_PRESENT_SHARED=1`; `Gpu::pqueue` None).
pub static QUEUE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Native's queues by name, for other libraries' use of them in the log (`queue_name`): the
/// executor's, the presenter's, the compute queue and the second compute queue.
static QUEUE_NAMES: std::sync::Mutex<Vec<(u64, &'static str)>> = std::sync::Mutex::new(Vec::new());
const Q_EXEC: &str = "the executor's queue";
const Q_COMPUTE: &str = "the compute queue";
const Q_JOIN: &str = "the second compute queue";
const Q_BIND: &str = "the bind queue";

/// The device is made with AMD's frame generation swapchain's three queues (`Gpu::fg_queues`):
/// set by the runtime where that library is in the upscalers folder, before the device is made.
pub static WANT_FG_QUEUES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The three queues AMD's frame generation swapchain takes beside the game's, as its sample
/// picks them (FSR SDK 2.4, interface facts): (family, index) of its present queue (a graphics
/// and compute family that can present, else a transfer one), its image acquire queue (the
/// family with the fewest abilities) and its async compute queue (compute without graphics
/// where there is one), each a queue not yet taken in `counts`, which takes them; or why not.
fn fg_queues_from(families: &[vk::QueueFamilyProperties], counts: &mut Vec<(u32, u32)>, presents: &dyn Fn(u32) -> bool) -> Result<[(u32, u32); 3], String> {
    let used = |c: &[(u32, u32)], f: u32| c.iter().find(|q| q.0 == f).map_or(0, |q| q.1);
    let has = |f: u32, bits: vk::QueueFlags| families[f as usize].queue_flags.contains(bits);
    let pick = |c: &[(u32, u32)], ok: &dyn Fn(u32) -> bool| (0..families.len() as u32).find(|&f| ok(f) && families[f as usize].queue_count > used(c, f));
    let take = |c: &mut Vec<(u32, u32)>, f: u32| -> (u32, u32) {
        match c.iter_mut().find(|q| q.0 == f) {
            Some(q) => {
                q.1 += 1;
                (f, q.1 - 1)
            }
            None => {
                c.push((f, 1));
                (f, 0)
            }
        }
    };
    let mut c = counts.clone();
    let g = vk::QueueFlags::GRAPHICS;
    let k = vk::QueueFlags::COMPUTE;
    let t = vk::QueueFlags::TRANSFER;
    let present = pick(&c, &|f| has(f, g | k) && presents(f)).or_else(|| pick(&c, &|f| has(f, t) && presents(f))).ok_or("no family with a free queue that can present")?;
    let present = take(&mut c, present);
    let acquire = pick(&c, &|f| !has(f, k) && !has(f, g) && !has(f, t)).or_else(|| pick(&c, &|f| !has(f, k) && !has(f, g))).or_else(|| pick(&c, &|f| !has(f, g))).ok_or("no family without graphics with a free queue")?;
    let acquire = take(&mut c, acquire);
    let compute = pick(&c, &|f| has(f, k) && !has(f, g)).or_else(|| pick(&c, &|f| has(f, k))).ok_or("no compute family with a free queue")?;
    let compute = take(&mut c, compute);
    *counts = c;
    Ok([present, acquire, compute])
}

/// `DS_NATIVE_BIND_QUEUE=0`: the executor's sparse binds stay on the graphics queue (`Gpu::bqueue`
/// None), the A/B arm of the bind queue; on by default.
fn bind_queue_on() -> bool {
    std::env::var("DS_NATIVE_BIND_QUEUE").ok().as_deref() != Some("0")
}

/// The queue of its own for the executor's sparse binds (`Gpu::bind_queue`), from the device's
/// reported families (device facts only, no card or vendor keyed): the graphics family's next free
/// queue (`counts`: the queues already taken by family, which takes this one), else a family with
/// `SPARSE_BINDING` and no `GRAPHICS` bit that has a free queue (the lanes' compute family
/// among them: its queues taken in `counts` are the compute lane's and the join's), as
/// (family, index in it); None where neither has one (the named fallback: the binds stay on the
/// graphics queue). Every queue needs `SPARSE_BINDING` (`vkQueueBindSparse`'s queue). A queue of
/// another family than the resources' is allowed: a sparse bind is not an access that needs a
/// queue family's ownership, the spec says "As no operation to vkQueueBindSparse causes any
/// pipeline stage to access memory" (Sparse Resource API, binding resource memory), and the
/// work using the pages waits for the bind's timeline value in any case (`Exec::flush_lane`).
fn bind_queue_from(families: &[vk::QueueFamilyProperties], counts: &mut Vec<(u32, u32)>, graphics: u32) -> Option<(u32, u32)> {
    let sparse = vk::QueueFlags::SPARSE_BINDING;
    let used = |c: &[(u32, u32)], f: u32| c.iter().find(|q| q.0 == f).map_or(0, |q| q.1);
    let free = |c: &[(u32, u32)], f: u32| families.get(f as usize).is_some_and(|p| p.queue_flags.contains(sparse) && p.queue_count > used(c, f));
    let f = if free(counts, graphics) && families[graphics as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS) {
        graphics
    } else {
        (0..families.len() as u32).find(|&f| f != graphics && !families[f as usize].queue_flags.contains(vk::QueueFlags::GRAPHICS) && free(counts, f))?
    };
    match counts.iter_mut().find(|q| q.0 == f) {
        Some(q) => {
            q.1 += 1;
            Some((f, q.1 - 1))
        }
        None => {
            counts.push((f, 1));
            Some((f, 0))
        }
    }
}

/// What `q` is to native (None: none of its queues).
pub fn queue_name(q: vk::Queue) -> Option<&'static str> {
    use ash::vk::Handle;
    QUEUE_NAMES.lock().ok().and_then(|v| v.iter().find(|x| x.0 == q.as_raw()).map(|x| x.1))
}

/// The queues a device-wide wait of a routed library waits for one at a time
/// (`dlss::below::lib_device_wait_idle`), each with whether `QUEUE_LOCK` guards it: the
/// executor's (locked), the presenter's own and AMD's frame generation's. The executor's compute
/// lanes' queues are left out (only the executor's threads submit there, without the lock, and
/// no library's work goes there).
pub fn device_wait_queues() -> Vec<(vk::Queue, bool)> {
    use ash::vk::Handle;
    QUEUE_NAMES
        .lock()
        .map(|v| v.iter().filter(|x| x.1 != Q_COMPUTE && x.1 != Q_JOIN).map(|x| (vk::Queue::from_raw(x.0), x.1 == Q_EXEC || x.1 == Q_BIND)).collect())
        .unwrap_or_default()
}

/// Takes `QUEUE_LOCK` (a poisoned lock taken all the same: it guards no data).
pub fn queue_lock() -> std::sync::MutexGuard<'static, ()> {
    QUEUE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The native mirror of a guest span (NATIVE-DESIGN.md N2/N5, 7b): one
/// sparse buffer whose pages are bound to device memory at first use, so
/// guest addresses map linearly onto device addresses (`device_address`).
/// One thread uses it: claims add binds, `bind` submits them in one
/// `vkQueueBindSparse` and waits.
/// Diagnosis: the mirror's pages given back (`Mirror::unclaim`) and when, for `RECLAIMS`.
static GIVEN_AT: std::sync::Mutex<Option<std::collections::HashMap<u64, std::time::Instant>>> = std::sync::Mutex::new(None);
/// The mirror's pages claimed and bound: those given back before, by the time since (under
/// 0.25 s, 1 s, 4 s, 30 s, longer), and those never given back.
pub static RECLAIMS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// `RECLAIMS`' pages given back before, by the line of exec.rs that claimed them again.
pub static RECLAIM_SITES: std::sync::Mutex<Option<std::collections::HashMap<u32, u64>>> = std::sync::Mutex::new(None);

/// One pending change per sparse page, keyed by its byte offset in the buffer.
/// Keep the original residency until the batch is taken, even through a rebind.
#[derive(Default)]
struct PendingBinds {
    binds: Vec<vk::SparseMemoryBind>,
    by_page: std::collections::HashMap<u64, usize>,
    order: Vec<PendingBindOrder>,
    first: Option<usize>,
    last: Option<usize>,
    reordered: bool,
}

#[derive(Clone, Copy)]
struct PendingBindOrder {
    prev: Option<usize>,
    next: Option<usize>,
    was_resident: bool,
}

impl PendingBinds {
    fn contains(&self, offset: u64) -> bool {
        self.by_page.contains_key(&offset)
    }

    fn is_empty(&self) -> bool {
        self.binds.is_empty()
    }

    fn len(&self) -> usize {
        self.binds.len()
    }

    /// Stage the final mapping at the end of the batch. A page that started unbound
    /// and ends unbound needs no change. Replacing a bind must keep that first state.
    fn stage(&mut self, bind: vk::SparseMemoryBind, was_resident: bool) {
        let offset = bind.resource_offset;
        let was_resident = self.remove(offset).unwrap_or(was_resident);
        if !was_resident && bind.memory == vk::DeviceMemory::null() {
            return;
        }
        let index = self.binds.len();
        self.by_page.insert(offset, index);
        self.binds.push(bind);
        self.order.push(PendingBindOrder { prev: self.last, next: None, was_resident });
        self.link(self.last, Some(index));
        self.last = Some(index);
    }

    fn link(&mut self, prev: Option<usize>, next: Option<usize>) {
        if let Some(prev) = prev {
            self.order[prev].next = next;
        } else {
            self.first = next;
        }
        if let Some(next) = next {
            self.order[next].prev = prev;
        } else {
            self.last = prev;
        }
    }

    fn remove(&mut self, offset: u64) -> Option<bool> {
        let index = self.by_page.remove(&offset)?;
        let old = self.order[index];
        self.link(old.prev, old.next);
        self.order.swap_remove(index);
        self.binds.swap_remove(index);
        if index < self.binds.len() {
            let moved = self.order[index];
            self.link(moved.prev, Some(index));
            self.link(Some(index), moved.next);
            *self.by_page.get_mut(&self.binds[index].resource_offset).expect("moved pending page is indexed") = index;
            self.reordered = true;
        }
        Some(old.was_resident)
    }

    fn take(&mut self) -> Vec<vk::SparseMemoryBind> {
        let binds = if self.reordered {
            // Restore insertion order after a middle removal. Append-only batches
            // hand over their vector directly, as before.
            let mut ordered = Vec::with_capacity(self.binds.len());
            let mut next = self.first;
            while let Some(index) = next {
                ordered.push(self.binds[index]);
                next = self.order[index].next;
            }
            ordered
        } else {
            std::mem::take(&mut self.binds)
        };
        self.clear();
        binds
    }

    fn clear(&mut self) {
        self.binds.clear();
        self.by_page.clear();
        self.order.clear();
        self.first = None;
        self.last = None;
        self.reordered = false;
    }
}

pub struct Mirror {
    pub buffer: vk::Buffer,
    /// The device address of the span's first byte.
    pub address: u64,
    pub base: u64,
    pub size: u64,
    /// The sparse page (the memory requirements' alignment).
    pub page: u64,
    mem_type: u32,
    /// The memory type of system memory a block is taken in when the driver refuses video memory
    /// (`or_system`), where the sparse buffer takes one.
    pub sys_type: Option<u32>,
    blocks: Vec<vk::DeviceMemory>,
    /// The next free offset in the last block.
    next: u64,
    bound: Vec<u64>,
    pending: PendingBinds,
    /// Pages bound now.
    pub pages: u64,
    /// Each bound page's memory (its block's index, the offset there), each block's pages bound
    /// now, and each block's slots pages given back left (`unclaim`), taken before new memory:
    /// from the block with the most pages bound first (`fill`), so that the emptiest blocks
    /// empty as their pages are given back and are freed (`take_slot`).
    slot: std::collections::HashMap<u64, (u32, u64)>,
    live: Vec<u32>,
    free_by: Vec<Vec<u64>>,
    fill: Option<u32>,
    /// A plain buffer over each block's memory, for the GPU's copies of pages moved from block to
    /// block (`plan_moves`); null where it could not be made.
    block_bufs: Vec<vk::Buffer>,
    /// The written-bit map bound beside the mirror's pages (`MarksMap`), when it is sparse.
    pub marks: Option<MarksMap>,
    /// Pages `claim` bound since the last `take_zero_fills`, to be filled before any use
    /// (`mirror_fill`).
    zero: Vec<u64>,
    /// Pages given back and still bound (`retire`): the executor's submission after which no work
    /// reads them, and the same pages as bits beside `bound`'s. A claim takes one back as it is,
    /// else it is unbound once the GPU has passed that submission (`due`).
    limbo: std::collections::BTreeMap<u64, u64>,
    limbo_bits: Vec<u64>,
}

/// The mirror's pages given back through its limbo (`Mirror::retire`): retired, taken back by a
/// claim before their unbind, unbound, and the binds those unbinds were sent as.
pub static LIMBO: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Binds of neighbouring pages made one: pages in a row all unbound, or bound to memory in a row.
/// Each page a bind of its own cost 0.25-1 ms of a stalled GPU on players' PCs (Windows updates
/// the GPU's page tables a bind at a time, NATIVE-FINDINGS.md 2026-12-16).
fn merge_binds(mut v: Vec<vk::SparseMemoryBind>) -> Vec<vk::SparseMemoryBind> {
    v.sort_by_key(|b| b.resource_offset);
    let mut out: Vec<vk::SparseMemoryBind> = Vec::with_capacity(v.len());
    for b in v {
        if let Some(l) = out.last_mut() {
            let null = b.memory == vk::DeviceMemory::null();
            if l.resource_offset + l.size == b.resource_offset && l.memory == b.memory && l.flags == b.flags && (null || l.memory_offset + l.size == b.memory_offset) {
                l.size += b.size;
                continue;
            }
        }
        out.push(b);
    }
    out
}

/// The dword a mirror page newly bound by `Mirror::claim` is filled with before any use
/// (`Mirror::take_zero_fills`, the binding submission's first command buffer): zero, as fresh
/// device memory reads, which is what a page no take copies in is taken to hold (the claims past
/// the takes' ranges, `exec::GLOBAL_CLAIM_CAP`). The slot may hold another page's bytes, given
/// back before it (`unclaim`, the trim under memory pressure every 30 flips): work that read
/// such a page where no take had copied it read another page's words (the one-frame faults at
/// effects and a guest pointer overwritten by command words, NATIVE-FINDINGS.md 2026-12-12).
/// `DS_NATIVE_MIRROR_FILL=off`: no fill (as before); `=<hex>`: that dword (diagnosis: the reads
/// of pages no take copied show).
pub fn mirror_fill() -> Option<u32> {
    static F: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("DS_NATIVE_MIRROR_FILL").ok().as_deref().map(str::trim) {
        None | Some("") => Some(0),
        Some("off") => None,
        Some(v) => Some(u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap_or(0)),
    })
}

/// Device memory a mirror takes at once for its pages.
pub const MIRROR_BLOCK: u64 = 64 << 20;

/// The most pages bound in a block emptied by moving them (`Mirror::compact_blocks`): each is a
/// bind the GPU stands still for, 0.25-1 ms on players' PCs.
const COMPACT_PAGES: u32 = 64;

/// A mirror page's move from block to block (`Mirror::plan_moves`): its index from the mirror's
/// base, its slot (block, offset) now and the one it moves to.
pub struct PageMove {
    pub page: u64,
    pub from: (u32, u64),
    pub to: (u32, u64),
}

/// A plain buffer over a whole mirror block (`Mirror::block_bufs`), for the GPU's copies between
/// blocks; null if it cannot be made there.
fn block_buffer(gpu: &Gpu, m: vk::DeviceMemory, mt: u32) -> vk::Buffer {
    let ci = vk::BufferCreateInfo::default().size(MIRROR_BLOCK).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE);
    let Ok(b) = (unsafe { gpu.device.create_buffer(&ci, None) }) else { return vk::Buffer::null() };
    let req = unsafe { gpu.device.get_buffer_memory_requirements(b) };
    // (A block of system memory's type, `sys_type`, only where a plain buffer takes that type.)
    if req.size > MIRROR_BLOCK || req.memory_type_bits & (1 << mt) == 0 || unsafe { gpu.device.bind_buffer_memory(b, m, 0) }.is_err() {
        unsafe { gpu.device.destroy_buffer(b, None) };
        return vk::Buffer::null();
    }
    b
}

/// Device memory the written-bit map takes at once for its pages.
pub const MARKS_BLOCK: u64 = 16 << 20;

/// The written-bit map in a sparse buffer of its own (`Gpu::marks_map`, NATIVE-DESIGN.md 11):
/// its bit words (a bit a dword of guest memory from `window` on) bound for each mirror page
/// when that page is first bound, so a 64 KiB page of the map serves 2 MiB of the mirror, and
/// given back once none of those 2 MiB is bound (`uncover_window`; `DS_NATIVE_MARKS_TRIM=0`
/// keeps them: bound once, never given back, they held 176 MiB at a walk's peak for a mirror of
/// 2.3 GB); its tail (the page bits, the touched-page list and the rest) bound whole when it is
/// made. Pages newly bound are zeroed at the front of the executor's next submission
/// (`take_fills`), which waits for the bind that binds them. Made dense, the map took ~1 GiB of
/// video memory and as much commit (NATIVE-FINDINGS.md 2026-12-06 evening).
pub struct MarksMap {
    pub buffer: vk::Buffer,
    pub size: u64,
    /// The guest address of the map's first bit word's first dword.
    window: u64,
    page: u64,
    mem_type: u32,
    /// As the mirror's (`Mirror::sys_type`).
    pub sys_type: Option<u32>,
    blocks: Vec<vk::DeviceMemory>,
    next: u64,
    bound: Vec<u64>,
    pending: PendingBinds,
    fills: Vec<(u64, u64)>,
    /// The map's bytes bound now.
    pub bytes: u64,
    /// Each bit-word page bound now: its memory (block, offset); the slots pages given back left,
    /// taken before new memory; the map's offset where its tail begins (never given back); and
    /// the pages given back so far.
    slot: std::collections::HashMap<u64, (u32, u64)>,
    free: Vec<(u32, u64)>,
    tail: u64,
    pub given_back: u64,
}

impl MarksMap {
    /// The map's bytes [lo, hi) bound at the next bind (their pages, those not bound yet), each
    /// new page to be zeroed (`take_fills`).
    #[track_caller]
    fn cover(&mut self, gpu: &Gpu, lo: u64, hi: u64) -> Result<(), String> {
        let (mem_type, sys_type, caller) = (self.mem_type, self.sys_type, std::panic::Location::caller());
        self.cover_pages(lo, hi, || {
            let (m, sys) = vkr(
                or_system(Refused::Marks, MARKS_BLOCK, mem_type, sys_type, |t| {
                    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
                    alloc(&gpu.device, &gpu.top_priority(vk::MemoryAllocateInfo::default().allocation_size(MARKS_BLOCK).memory_type_index(t).push_next(&mut flags), &mut prio))
                }),
                "written-bit map block",
            )?;
            // (Counted with video memory's buffers when it is there.)
            if !sys {
                buf_note(m, false, MARKS_BLOCK, true, Some(caller));
            }
            Ok(m)
        })
    }

    fn cover_pages(&mut self, lo: u64, hi: u64, mut new_block: impl FnMut() -> Result<vk::DeviceMemory, String>) -> Result<(), String> {
        let (first, last) = (lo / self.page, (hi.max(lo + 1) - 1) / self.page);
        for mp in first..=last {
            let (w, b) = ((mp / 64) as usize, mp % 64);
            if w >= self.bound.len() || self.bound[w] & (1 << b) != 0 {
                continue;
            }
            let at = mp * self.page;
            let (bi, off) = match self.free.pop() {
                Some(s) => s,
                None => {
                    if self.next + self.page > MARKS_BLOCK {
                        let m = new_block()?;
                        self.blocks.push(m);
                        self.next = 0;
                    }
                    let off = self.next;
                    self.next += self.page;
                    ((self.blocks.len() - 1) as u32, off)
                }
            };
            let memory = *self.blocks.get(bi as usize).ok_or("no block")?;
            self.pending.stage(vk::SparseMemoryBind { resource_offset: at, size: self.page, memory, memory_offset: off, flags: vk::SparseMemoryBindFlags::empty() }, false);
            self.slot.insert(mp, (bi, off));
            self.bound[w] |= 1 << b;
            self.bytes += self.page;
            match self.fills.last_mut() {
                Some(f) if f.0 + f.1 == at => f.1 += self.page,
                _ => self.fills.push((at, self.page)),
            }
        }
        Ok(())
    }

    /// The bit words of guest bytes [guest, guest + len) bound (those inside the map's window).
    #[track_caller]
    fn cover_guest(&mut self, gpu: &Gpu, guest: u64, len: u64) -> Result<(), String> {
        let span = rdna::kernels::MARK_SPAN_BYTES;
        let (lo, hi) = (guest.max(self.window), (guest + len).min(self.window + span));
        if lo >= hi {
            return Ok(());
        }
        self.cover(gpu, (lo - self.window) / 32, (hi - self.window).div_ceil(32))
    }

    /// The map's ranges newly bound since the last call, (offset, bytes), to be zeroed: within
    /// the buffer (its tail's last page reaches past its end, where a fill of the whole page wrote
    /// 65,504 bytes past it: the validation layer, NATIVE-FINDINGS.md 2026-12-07 night).
    pub fn take_fills(&mut self) -> Vec<(u64, u64)> {
        let size = self.size;
        let mut f = std::mem::take(&mut self.fills);
        f.retain_mut(|x| {
            x.1 = x.1.min(size.saturating_sub(x.0)) & !3;
            x.1 > 0
        });
        f
    }

    /// The bit-word pages serving guest bytes [guest, guest + len) given back where `bound(lo,
    /// hi)` says no mirror page holding guest bytes of [lo, hi) is bound: unbound at the next
    /// bind, their slots taken by later pages. Not the tail, nor a page bound or to be zeroed in
    /// the batch not yet submitted (its fill would meet an unbound page).
    fn uncover_window(&mut self, guest: u64, len: u64, bound: impl Fn(u64, u64) -> bool) {
        let span = rdna::kernels::MARK_SPAN_BYTES;
        let (lo, hi) = (guest.max(self.window), (guest + len).min(self.window + span));
        if lo >= hi {
            return;
        }
        // (A map page's bytes serve 32 times as many guest bytes.)
        let serves = self.page * 32;
        let (first, last) = ((lo - self.window) / serves, (hi - 1 - self.window) / serves);
        for mp in first..=last {
            let (w, b) = ((mp / 64) as usize, mp % 64);
            let at = mp * self.page;
            if w >= self.bound.len() || self.bound[w] & (1 << b) == 0 || at + self.page > self.tail {
                continue;
            }
            let g0 = self.window + mp * serves;
            if bound(g0, g0 + serves) {
                continue;
            }
            if self.pending.contains(at) || self.fills.iter().any(|f| f.0 < at + self.page && at < f.0 + f.1) {
                continue;
            }
            let Some(s) = self.slot.remove(&mp) else { continue };
            self.pending.stage(vk::SparseMemoryBind { resource_offset: at, size: self.page, memory: vk::DeviceMemory::null(), memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() }, true);
            self.free.push(s);
            self.bound[w] &= !(1 << b);
            self.bytes -= self.page;
            self.given_back += 1;
        }
    }
}

/// `DS_NATIVE_MARKS_TRIM=0`: the written-bit map's pages never given back (`MarksMap`).
fn marks_trim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MARKS_TRIM").ok().as_deref() != Some("0"))
}

/// The mirror's binds and the written-bit map's, for one `vkQueueBindSparse`, and the sparse
/// textures' (their parts' and their mip tails').
#[derive(Default)]
pub struct SparseBinds {
    pub buffer: vk::Buffer,
    pub binds: Vec<vk::SparseMemoryBind>,
    pub marks: Option<(vk::Buffer, Vec<vk::SparseMemoryBind>)>,
    pub images: Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)>,
    pub tails: Vec<(vk::Image, Vec<vk::SparseMemoryBind>)>,
}

impl SparseBinds {
    /// The bind infos of the buffers with binds.
    pub fn infos(&self) -> Vec<vk::SparseBufferMemoryBindInfo<'_>> {
        let mut v = Vec::with_capacity(2);
        if !self.binds.is_empty() {
            v.push(vk::SparseBufferMemoryBindInfo::default().buffer(self.buffer).binds(&self.binds));
        }
        if let Some((b, binds)) = &self.marks {
            v.push(vk::SparseBufferMemoryBindInfo::default().buffer(*b).binds(binds));
        }
        v
    }

    /// The sparse textures' bind infos: their parts', and their mip tails' (opaque).
    pub fn image_infos(&self) -> (Vec<vk::SparseImageMemoryBindInfo<'_>>, Vec<vk::SparseImageOpaqueMemoryBindInfo<'_>>) {
        (self.images.iter().map(|(i, b)| vk::SparseImageMemoryBindInfo::default().image(*i).binds(b)).collect(), self.tails.iter().map(|(i, b)| vk::SparseImageOpaqueMemoryBindInfo::default().image(*i).binds(b)).collect())
    }

    pub fn is_empty(&self) -> bool {
        self.binds.is_empty() && self.marks.is_none() && self.images.is_empty() && self.tails.is_empty()
    }
}

impl Mirror {
    pub fn contains(&self, guest: u64, len: u64) -> bool {
        guest >= self.base && guest.saturating_add(len.max(1)) <= self.base + self.size
    }

    /// A slot pages given back left (`unclaim`): the block filled last while it has one, else
    /// the block with the most pages bound among those with one.
    fn take_slot(&mut self) -> Option<(u32, u64)> {
        let b = match self.fill.filter(|&b| !self.free_by[b as usize].is_empty()) {
            Some(b) => b,
            None => {
                let b = (0..self.free_by.len()).filter(|&i| !self.free_by[i].is_empty()).max_by_key(|&i| (self.live[i], std::cmp::Reverse(i)))? as u32;
                self.fill = Some(b);
                b
            }
        };
        self.free_by[b as usize].pop().map(|off| (b, off))
    }

    /// A new block of the mirror's memory, the last (new pages' bump block): the last block's slots
    /// left put in its free list.
    fn new_block(&mut self, gpu: &Gpu) -> Result<(), String> {
        if let Some(last) = self.blocks.len().checked_sub(1) {
            if self.blocks[last] != vk::DeviceMemory::null() {
                let mut o = self.next;
                while o + self.page <= MIRROR_BLOCK {
                    self.free_by[last].push(o);
                    o += self.page;
                }
            }
        }
        let (m, sys) = vkr(
            or_system(Refused::Mirror, MIRROR_BLOCK, self.mem_type, self.sys_type, |t| {
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
                alloc(&gpu.device, &gpu.top_priority(vk::MemoryAllocateInfo::default().allocation_size(MIRROR_BLOCK).memory_type_index(t).push_next(&mut flags), &mut prio))
            }),
            "mirror block",
        )?;
        self.blocks.push(m);
        self.block_bufs.push(block_buffer(gpu, m, if sys { self.sys_type.unwrap_or(self.mem_type) } else { self.mem_type }));
        self.live.push(0);
        self.free_by.push(Vec::new());
        self.next = 0;
        Ok(())
    }

    /// Whether the page holding `guest` is bound now (a lost device's faulting address).
    pub fn is_bound(&self, guest: u64) -> bool {
        if !self.contains(guest, 1) {
            return false;
        }
        let p = (guest - self.base) / self.page;
        self.bound.get((p / 64) as usize).is_some_and(|w| w & (1 << (p % 64)) != 0)
    }

    /// Pages given back (indices from the base): kept bound until the GPU has passed submission
    /// `value`, the last whose work may read them, then unbound (`due`, `unclaim`), unless a claim
    /// takes them back first. So no bind waits for the work before it: waiting for it drained the
    /// GPU at every give-back. The pages taken.
    pub fn retire(&mut self, pages: &[u64], value: u64) -> u64 {
        if self.limbo_bits.is_empty() {
            self.limbo_bits = vec![0; self.bound.len()];
        }
        let mut n = 0;
        for &p in pages {
            let (w, b) = ((p / 64) as usize, 1u64 << (p % 64));
            if w < self.bound.len() && self.bound[w] & b != 0 && self.limbo_bits[w] & b == 0 {
                self.limbo_bits[w] |= b;
                self.limbo.insert(p, value);
                n += 1;
            }
        }
        LIMBO[0].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        n
    }

    /// Pages in the limbo among [first, last] claimed again: bound as they are, with their own
    /// bytes of before (copied in again at their next take, as the give-back told the executor).
    fn recall(&mut self, first: u64, last: u64) {
        let (w0, w1) = ((first / 64) as usize, (last / 64) as usize);
        for w in w0..=w1.min(self.limbo_bits.len().saturating_sub(1)) {
            let lo = if w == w0 { first % 64 } else { 0 };
            let hi = if w == w1 { last % 64 } else { 63 };
            let mut m = self.limbo_bits[w] & ((u64::MAX >> (63 - (hi - lo))) << lo);
            self.limbo_bits[w] &= !m;
            while m != 0 {
                self.limbo.remove(&(w as u64 * 64 + m.trailing_zeros() as u64));
                LIMBO[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                m &= m - 1;
            }
        }
    }

    /// Pages in the limbo now.
    pub fn limbo_len(&self) -> usize {
        self.limbo.len()
    }

    /// The limbo's pages to unbind now, out of it: those whose submission the GPU has passed
    /// (`passed`), at most `runs` runs of neighbours of at most `per` pages. Not a page with a
    /// bind of its own still to be sent (a move, `commit_moves`).
    pub fn due(&mut self, passed: u64, runs: usize, per: usize) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::new();
        let (mut n, mut len) = (0, 0);
        for (&p, &v) in &self.limbo {
            if v > passed || self.pending.contains(p * self.page) {
                continue;
            }
            if out.last().is_some_and(|&l| l + 1 == p) && len < per {
                len += 1;
            } else {
                if n == runs {
                    break;
                }
                n += 1;
                len = 1;
            }
            out.push(p);
        }
        for p in &out {
            self.limbo.remove(p);
            self.limbo_bits[(p / 64) as usize] &= !(1 << (p % 64));
        }
        LIMBO[2].fetch_add(out.len() as u64, std::sync::atomic::Ordering::Relaxed);
        LIMBO[3].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        out
    }

    /// The device address of guest address `guest`.
    pub fn device_address(&self, guest: u64) -> u64 {
        self.address + (guest - self.base)
    }

    /// Claims the pages of [guest, guest + len): bound at the next `bind`.
    #[track_caller]
    pub fn claim(&mut self, gpu: &Gpu, guest: u64, len: u64) -> Result<(), String> {
        if !self.contains(guest, len) {
            return Err(format!("{guest:#x}+{len:#x} is outside the mirror"));
        }
        let (first, last) = ((guest - self.base) / self.page, (guest - self.base + len.max(1) - 1) / self.page);
        if !self.limbo.is_empty() {
            self.recall(first, last);
        }
        // (All bound already, told a word at a time: a record's buffers span thousands of pages,
        // claimed at every draw and dispatch, ~5% of the executor's thread page by page.)
        let (w0, w1) = ((first / 64) as usize, (last / 64) as usize);
        let all = (w0..=w1).all(|w| {
            let lo = if w == w0 { first % 64 } else { 0 };
            let hi = if w == w1 { last % 64 } else { 63 };
            let m = (u64::MAX >> (63 - (hi - lo))) << lo;
            self.bound[w] & m == m
        });
        if all {
            return Ok(());
        }
        for p in first..=last {
            let (w, b) = ((p / 64) as usize, p % 64);
            if self.bound[w] & (1 << b) != 0 {
                continue;
            }
            let (bi, off) = match self.take_slot() {
                Some(s) => s,
                None => {
                    if self.next + self.page > MIRROR_BLOCK {
                        self.new_block(gpu)?;
                    }
                    let off = self.next;
                    self.next += self.page;
                    ((self.blocks.len() - 1) as u32, off)
                }
            };
            let memory = self.blocks[bi as usize];
            self.pending.stage(vk::SparseMemoryBind { resource_offset: p * self.page, size: self.page, memory, memory_offset: off, flags: vk::SparseMemoryBindFlags::empty() }, false);
            {
                let given = GIVEN_AT.lock().ok().and_then(|mut g| g.as_mut().and_then(|m| m.remove(&p)));
                let k = given.map_or(5, |t| {
                    let e = t.elapsed().as_secs_f64();
                    if e < 0.25 { 0 } else if e < 1.0 { 1 } else if e < 4.0 { 2 } else if e < 30.0 { 3 } else { 4 }
                });
                RECLAIMS[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k < 5 {
                    if let Ok(mut g) = RECLAIM_SITES.lock() {
                        *g.get_or_insert_with(std::collections::HashMap::new).entry(std::panic::Location::caller().line()).or_insert(0) += 1;
                    }
                }
            }
            self.slot.insert(p, (bi, off));
            self.live[bi as usize] += 1;
            self.bound[w] |= 1 << b;
            self.pages += 1;
            if mirror_fill().is_some() {
                self.zero.push(p);
            }
            if let Some(m) = self.marks.as_mut() {
                m.cover_guest(gpu, self.base + p * self.page, self.page)?;
            }
        }
        Ok(())
    }

    /// The written-bit map made sparse (`Gpu::marks_map`) attached: its words for every page
    /// bound now bound too (zeroed by the fill the map is made with, its fills dropped).
    pub fn attach_marks(&mut self, gpu: &Gpu, mut m: MarksMap) -> Result<(), String> {
        let limbo: Vec<u64> = self.limbo.keys().copied().collect();
        for p in self.bound_pages().into_iter().chain(limbo) {
            m.cover_guest(gpu, self.base + p * self.page, self.page)?;
        }
        self.marks = Some(m);
        Ok(())
    }

    /// Pages (indices from the mirror's base) given back: unbound at the next bind, their slots
    /// taken by later pages; the blocks no page uses any more returned, to be freed once the GPU
    /// has passed the unbind (not the block new pages are taken from). Pages not bound are left.
    pub fn unclaim(&mut self, pages: &[u64]) -> Vec<(vk::DeviceMemory, vk::Buffer)> {
        // (Last page first: a run's slots are then taken again in their order, `merge_binds`.)
        for &p in pages.iter().rev() {
            let (w, b) = ((p / 64) as usize, p % 64);
            if w >= self.bound.len() || self.bound[w] & (1 << b) == 0 {
                continue;
            }
            let Some((bi, off)) = self.slot.remove(&p) else { continue };
            if let Ok(mut g) = GIVEN_AT.lock() {
                let m = g.get_or_insert_with(std::collections::HashMap::new);
                if m.len() < 1 << 20 {
                    m.insert(p, std::time::Instant::now());
                }
            }
            self.pending.stage(vk::SparseMemoryBind { resource_offset: p * self.page, size: self.page, memory: vk::DeviceMemory::null(), memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() }, true);
            self.bound[w] &= !(1 << b);
            self.pages -= 1;
            self.live[bi as usize] -= 1;
            self.free_by[bi as usize].push(off);
        }
        // (The written-bit map's pages that served only pages given back, given back too.)
        if marks_trim() {
            if let Some(mut m) = self.marks.take() {
                for &p in pages {
                    let g = self.base + p * self.page;
                    m.uncover_window(g, self.page, |lo, hi| self.any_bound(lo, hi));
                }
                self.marks = Some(m);
            }
        }
        self.free_empty()
    }

    /// Whether any page holding guest bytes of [lo, hi) is bound now.
    fn any_bound(&self, lo: u64, hi: u64) -> bool {
        let (lo, hi) = (lo.max(self.base), hi.min(self.base + self.size));
        if lo >= hi {
            return false;
        }
        let (first, last) = ((lo - self.base) / self.page, (hi - 1 - self.base) / self.page);
        let (w0, w1) = ((first / 64) as usize, (last / 64) as usize);
        (w0..=w1.min(self.bound.len().saturating_sub(1))).any(|w| {
            let a = if w == w0 { first % 64 } else { 0 };
            let z = if w == w1 { last % 64 } else { 63 };
            let m = (u64::MAX >> (63 - (z - a))) << a;
            self.bound[w] & m != 0
        })
    }

    /// The blocks no page uses any more but the last (new pages' bump block): out of the mirror,
    /// returned with their buffers to be freed once the GPU has passed the bind that unbinds them.
    fn free_empty(&mut self) -> Vec<(vk::DeviceMemory, vk::Buffer)> {
        let mut freed = Vec::new();
        let last = self.blocks.len().saturating_sub(1);
        for bi in 0..self.blocks.len() {
            if bi != last && self.live[bi] == 0 && self.blocks[bi] != vk::DeviceMemory::null() {
                freed.push((self.blocks[bi], std::mem::replace(&mut self.block_bufs[bi], vk::Buffer::null())));
                self.blocks[bi] = vk::DeviceMemory::null();
                self.free_by[bi].clear();
                if self.fill == Some(bi as u32) {
                    self.fill = None;
                }
            }
        }
        freed
    }

    /// Moves for the pages of blocks `from` (`compact_blocks`) into the other blocks' free slots,
    /// the block filled last first, then the fullest: each new slot taken now (out of its block's
    /// free list, counted live there), so nothing else takes it; fewer when those run out. The
    /// pages stay bound where they are until `commit_moves`, after the GPU's copies (`copies`).
    pub fn plan_moves(&mut self, from: &[u32]) -> Vec<PageMove> {
        let mut moves = Vec::new();
        let mut pages: Vec<(u64, (u32, u64))> = self.slot.iter().filter(|(_, s)| from.contains(&s.0)).map(|(&p, &s)| (p, s)).collect();
        pages.sort_unstable();
        for (page, at) in pages {
            if self.block_bufs.get(at.0 as usize).is_none_or(|b| *b == vk::Buffer::null()) {
                continue;
            }
            let to = self.fill.filter(|f| !from.contains(f) && !self.free_by[*f as usize].is_empty() && self.block_bufs[*f as usize] != vk::Buffer::null()).or_else(|| {
                (0..self.free_by.len()).filter(|&i| !from.contains(&(i as u32)) && !self.free_by[i].is_empty() && self.block_bufs[i] != vk::Buffer::null()).max_by_key(|&i| (self.live[i], std::cmp::Reverse(i))).map(|i| i as u32)
            });
            let Some(tb) = to else { break };
            self.fill = Some(tb);
            let Some(off) = self.free_by[tb as usize].pop() else { break };
            self.live[tb as usize] += 1;
            moves.push(PageMove { page, from: at, to: (tb, off) });
        }
        moves
    }

    /// The GPU's copies for `moves`: by (source block's buffer, destination block's buffer), their
    /// regions.
    pub fn copies(&self, moves: &[PageMove]) -> Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> {
        let mut out: Vec<(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
        for m in moves {
            let (s, d) = (self.block_bufs[m.from.0 as usize], self.block_bufs[m.to.0 as usize]);
            let r = vk::BufferCopy { src_offset: m.from.1, dst_offset: m.to.1, size: self.page };
            match out.iter_mut().find(|x| x.0 == s && x.1 == d) {
                Some(x) => x.2.push(r),
                None => out.push((s, d, vec![r])),
            }
        }
        out
    }

    /// `moves` made, their copies submitted: each page bound at its new slot at the next bind,
    /// which must wait for the work before it (the copies among it, `Exec::bind_after_work`), its
    /// old slot free; the blocks left empty returned with their buffers (`free_empty`).
    pub fn commit_moves(&mut self, moves: &[PageMove]) -> Vec<(vk::DeviceMemory, vk::Buffer)> {
        for m in moves {
            self.slot.insert(m.page, m.to);
            self.live[m.from.0 as usize] -= 1;
            self.free_by[m.from.0 as usize].push(m.from.1);
            self.pending.stage(vk::SparseMemoryBind { resource_offset: m.page * self.page, size: self.page, memory: self.blocks[m.to.0 as usize], memory_offset: m.to.1, flags: vk::SparseMemoryBindFlags::empty() }, true);
        }
        self.free_empty()
    }

    /// Whether the mirror has no pending changes to its own sparse mappings.
    pub fn pending_binds_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Free slots in the blocks held, bytes: pages given back leave them until new pages take
    /// them, and a block's memory goes only once none of its pages is left (`compact_blocks`).
    pub fn holes(&self) -> u64 {
        let last = self.blocks.len().saturating_sub(1);
        let mut n = 0u64;
        for b in 0..self.blocks.len() {
            if self.blocks[b] == vk::DeviceMemory::null() {
                continue;
            }
            n += self.free_by[b].len() as u64;
            if b == last {
                n += (MIRROR_BLOCK - self.next) / self.page;
            }
        }
        n * self.page
    }

    /// Blocks to empty so their memory can go (NATIVE-DESIGN.md 11): the emptiest first, not the
    /// block new pages are taken from nor the last one, while the other blocks' free slots hold
    /// their pages with a quarter block to spare; at most `max` blocks, each with its pages bound
    /// now (indices from the mirror's base). Their pages given back are copied in again at their
    /// next take into the fuller blocks' slots (`take_slot`).
    pub fn compact_blocks(&self, max: usize) -> Vec<(u32, Vec<u64>)> {
        let per = MIRROR_BLOCK / self.page;
        let last = self.blocks.len().saturating_sub(1);
        let mut cand: Vec<(u32, u32)> = (0..self.blocks.len()).filter(|&b| b != last && Some(b as u32) != self.fill && self.blocks[b] != vk::DeviceMemory::null() && self.live[b] > 0).map(|b| (self.live[b], b as u32)).collect();
        cand.sort_unstable();
        let mut free = self.free_slots();
        let mut out: Vec<u32> = Vec::new();
        for (live, b) in cand {
            if out.len() >= max {
                break;
            }
            let others = free.saturating_sub(self.free_by[b as usize].len() as u64);
            if others < live as u64 + per / 4 || live > COMPACT_PAGES {
                break;
            }
            free = others - live as u64;
            out.push(b);
        }
        if out.is_empty() {
            return Vec::new();
        }
        let mut pages: Vec<(u32, Vec<u64>)> = out.iter().map(|&b| (b, Vec::new())).collect();
        for (&p, &(b, _)) in &self.slot {
            if let Some(e) = pages.iter_mut().find(|e| e.0 == b) {
                e.1.push(p);
            }
        }
        pages
    }

    /// Free slots in the blocks, pages (the bump block's rest too, as `holes`).
    fn free_slots(&self) -> u64 {
        let last = self.blocks.len().saturating_sub(1);
        (0..self.blocks.len()).filter(|&b| self.blocks[b] != vk::DeviceMemory::null()).map(|b| self.free_by[b].len() as u64 + if b == last { (MIRROR_BLOCK - self.next) / self.page } else { 0 }).sum()
    }

    /// Walk at most `words` bitmap words, including empty ones. The cursor names the
    /// next bit, never a cached word. A claim or release between slices is visible
    /// on resumption. Returning false consumes the current page and ends the slice.
    pub(crate) fn scan_bound(&self, next: &mut Option<u64>, words: usize, mut visit: impl FnMut(u64) -> bool) {
        let Some(start) = *next else { return };
        let first = (start / 64) as usize;
        let end = first.saturating_add(words).min(self.bound.len());
        for w in first..end {
            let mut bits = self.bound[w];
            if w == first {
                bits &= u64::MAX << (start % 64);
            }
            while bits != 0 {
                let p = w as u64 * 64 + u64::from(bits.trailing_zeros());
                bits &= bits - 1;
                if !visit(p) {
                    *next = if bits != 0 {
                        Some(p + 1)
                    } else {
                        (w + 1 < self.bound.len()).then_some((w + 1) as u64 * 64)
                    };
                    return;
                }
            }
        }
        *next = (end < self.bound.len()).then_some(end as u64 * 64);
    }

    /// Reserve the mirror page and every marks page its release could uncover.
    /// Charge shared pages in full even if another mirror page will keep them.
    pub(crate) fn retirement_bytes(&self, p: u64) -> u64 {
        let Some(m) = &self.marks else { return self.page };
        let guest = self.base + p * self.page;
        let lo = guest.max(m.window);
        let hi = (guest + self.page).min(m.window + rdna::kernels::MARK_SPAN_BYTES);
        if lo >= hi {
            return self.page;
        }
        let serves = m.page * 32;
        let count = (hi - 1 - m.window) / serves - (lo - m.window) / serves + 1;
        self.page + count * m.page
    }

    /// A staged claim may still need its fill. Leave it to its original submission.
    /// A page in the limbo (`retire`) is already being given back: never retire it twice.
    pub(crate) fn can_retire(&self, p: u64) -> bool {
        let (w, b) = ((p / 64) as usize, 1u64 << (p % 64));
        self.bound.get(w).is_some_and(|x| x & b != 0)
            && self.limbo_bits.get(w).map_or(true, |x| x & b == 0)
            && !self.pending.contains(p * self.page)
            // (A claim whose bind went out early, `Exec::bind_ahead`, still waits for its fill in
            // the submission that takes it: `zero` is empty between windows, so this scan is free.)
            && (self.zero.is_empty() || !self.zero.contains(&p))
    }

    /// The pages bound now and not given back (indices from the mirror's base).
    pub fn bound_pages(&self) -> Vec<u64> {
        let mut v = Vec::with_capacity(self.pages as usize);
        for (w, &word) in self.bound.iter().enumerate() {
            let mut m = word & !self.limbo_bits.get(w).copied().unwrap_or(0);
            while m != 0 {
                v.push(w as u64 * 64 + m.trailing_zeros() as u64);
                m &= m - 1;
            }
        }
        v
    }

    /// Device memory the mirror holds now (its blocks), bytes.
    pub fn held_bytes(&self) -> u64 {
        self.blocks.iter().filter(|m| **m != vk::DeviceMemory::null()).count() as u64 * MIRROR_BLOCK
    }

    /// Changes to the mirror and written-bit map waiting for the next bind.
    pub fn pending_binds(&self) -> usize {
        self.pending.len() + self.marks.as_ref().map_or(0, |m| m.pending.len())
    }

    /// The pages `claim` bound since the last call and still bound, as runs (offset in the
    /// buffer, bytes): to be filled (`mirror_fill`) in the submission that takes their bind, before
    /// its work (one lane: with `DS_NATIVE_LANES=1` the other lane's work waits for the bind, not
    /// for the fill).
    pub fn take_zero_fills(&mut self) -> Vec<(u64, u64)> {
        let mut v = std::mem::take(&mut self.zero);
        v.sort_unstable();
        v.dedup();
        let mut out: Vec<(u64, u64)> = Vec::new();
        for p in v {
            if self.bound.get((p / 64) as usize).is_none_or(|w| w >> (p % 64) & 1 == 0) {
                continue;
            }
            let o = p * self.page;
            let n = self.page.min(self.size.saturating_sub(o)) & !3;
            if n == 0 {
                continue;
            }
            match out.last_mut() {
                Some(r) if r.0 + r.1 == o && r.1 % self.page == 0 => r.1 += n,
                _ => out.push((o, n)),
            }
        }
        out
    }

    /// The claimed pages' binds (and the released pages' unbinds) not done yet, and the
    /// written-bit map's (its buffer and binds), taken for a bind done elsewhere (the executor's
    /// submission thread, `exec::Submitter`); None when none.
    pub fn take_binds(&mut self) -> Option<SparseBinds> {
        let marks = self.marks.as_mut().filter(|m| !m.pending.is_empty()).map(|m| (m.buffer, merge_binds(m.pending.take())));
        if self.pending.is_empty() && marks.is_none() {
            None
        } else {
            Some(SparseBinds { buffer: self.buffer, binds: merge_binds(self.pending.take()), marks, ..Default::default() })
        }
    }

    /// Binds the claimed pages: one `vkQueueBindSparse`, waited for.
    pub fn bind(&mut self, gpu: &Gpu) -> Result<(), String> {
        let Some(sb) = self.take_binds() else { return Ok(()) };
        let bi = sb.infos();
        let info = [vk::BindSparseInfo::default().buffer_binds(&bi)];
        let fence = vkr(unsafe { gpu.device.create_fence(&vk::FenceCreateInfo::default(), None) }, "fence")?;
        let r = {
            let _q = queue_lock();
            unsafe { gpu.device.queue_bind_sparse(gpu.bind_queue(), &info, fence) }
        }
        .and_then(|_| unsafe { gpu.device.wait_for_fences(&[fence], true, 10_000_000_000) });
        unsafe { gpu.device.destroy_fence(fence, None) };
        vkr(r, "bind sparse")
    }

    /// Binds the claimed pages without waiting: the bind signals `sem` with
    /// `value` (a timeline semaphore), and work that uses the pages waits on
    /// it on the GPU. False when nothing was pending.
    pub fn bind_signal(&mut self, gpu: &Gpu, sem: vk::Semaphore, value: u64) -> Result<bool, String> {
        let Some(sb) = self.take_binds() else { return Ok(false) };
        let bi = sb.infos();
        let sems = [sem];
        let vals = [value];
        let mut ts = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let info = [vk::BindSparseInfo::default().buffer_binds(&bi).signal_semaphores(&sems).push_next(&mut ts)];
        vkr(
            {
                let _q = queue_lock();
                unsafe { gpu.device.queue_bind_sparse(gpu.bind_queue(), &info, vk::Fence::null()) }
            },
            "bind sparse",
        )?;
        Ok(true)
    }

    /// Copies `bytes` into the mirror at guest address `guest` (its pages
    /// claimed and bound first).
    pub fn upload(&mut self, gpu: &Gpu, guest: u64, bytes: &[u8]) -> Result<(), String> {
        self.claim(gpu, guest, bytes.len() as u64)?;
        let fills = self.take_zero_fills();
        self.bind(gpu)?;
        let staging = gpu.buffer(bytes.len() as u64, true)?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr, bytes.len()) };
        let (dst, at) = (self.buffer, guest - self.base);
        let value = mirror_fill().unwrap_or(0);
        let r = gpu.run(|d, cb| unsafe {
            for &(o, n) in &fills {
                d.cmd_fill_buffer(cb, dst, o, n, value);
            }
            if !fills.is_empty() {
                let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
            }
            d.cmd_copy_buffer(cb, staging.buffer, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: at, size: bytes.len() as u64 }]) });
        gpu.free_buffer(staging);
        r
    }

    /// Binds the mirror's pages over [guest, guest + len) to host memory [ptr, ptr + len) imported
    /// in place (VK_EXT_external_memory_host): the GPU then reads and writes that host memory
    /// through the mirror's addresses, the CPU's writes seen at the GPU's execution and the GPU's
    /// in host memory once it has passed them, with no copies. `guest`, `len` and `ptr` aligned to
    /// the sparse page and the import alignment; the pages must not be bound yet. Waits for the
    /// bind. Returns the import's memory, freed by the owner after unbinding it.
    pub fn bind_host(&mut self, gpu: &Gpu, guest: u64, ptr: u64, len: u64) -> Result<vk::DeviceMemory, String> {
        let ext = gpu.ext_host.as_ref().ok_or("VK_EXT_external_memory_host not available")?;
        let align = self.page.max(gpu.import_align);
        if !self.contains(guest, len) || (guest - self.base) % align != 0 || len % align != 0 || ptr % gpu.import_align != 0 || len == 0 {
            return Err(format!("host bind of {guest:#x}+{len:#x} from {ptr:#x} not aligned to {align:#x} or outside the mirror"));
        }
        let (first, last) = ((guest - self.base) / self.page, (guest - self.base + len - 1) / self.page);
        if (first..=last).any(|p| self.bound[(p / 64) as usize] >> (p % 64) & 1 != 0) {
            return Err(format!("host bind of {guest:#x}+{len:#x}: pages bound already"));
        }
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        let r = unsafe { (ext.fp().get_memory_host_pointer_properties_ext)(gpu.device.handle(), ht, ptr as *const std::ffi::c_void, &mut props) };
        if r != vk::Result::SUCCESS {
            return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {r}"));
        }
        let req = unsafe { gpu.device.get_buffer_memory_requirements(self.buffer) };
        let bits = req.memory_type_bits & props.memory_type_bits;
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(mt) = gpu.memory_type(bits, hv | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| gpu.memory_type(bits, hv)).or_else(|| gpu.memory_type(bits, vk::MemoryPropertyFlags::empty())) else {
            return Err(format!("no memory type both the mirror (bits {:#x}) and the host pointer (bits {:#x}) take", req.memory_type_bits, props.memory_type_bits));
        };
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(ptr as *mut std::ffi::c_void);
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(len).memory_type_index(mt).push_next(&mut imp).push_next(&mut fl);
        let memory = vkr(unsafe { gpu.device.allocate_memory(&ai, None) }, "host import for the mirror")?;
        let binds = [vk::SparseMemoryBind { resource_offset: guest - self.base, size: len, memory, memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() }];
        let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(self.buffer).binds(&binds)];
        let info = [vk::BindSparseInfo::default().buffer_binds(&bi)];
        let fence = vkr(unsafe { gpu.device.create_fence(&vk::FenceCreateInfo::default(), None) }, "fence")?;
        let r = {
            let _q = queue_lock();
            unsafe { gpu.device.queue_bind_sparse(gpu.bind_queue(), &info, fence) }
        }
        .and_then(|_| unsafe { gpu.device.wait_for_fences(&[fence], true, 10_000_000_000) });
        unsafe { gpu.device.destroy_fence(fence, None) };
        if let Err(e) = r {
            unsafe { gpu.device.free_memory(memory, None) };
            return Err(format!("bind sparse (host): {e}"));
        }
        for p in first..=last {
            self.bound[(p / 64) as usize] |= 1 << (p % 64);
        }
        Ok(memory)
    }

    /// Reads the mirror's bytes at guest address `guest` (bound pages only).
    pub fn read(&self, gpu: &Gpu, guest: u64, out: &mut [u8]) -> Result<(), String> {
        if !self.contains(guest, out.len() as u64) {
            return Err(format!("{guest:#x} is outside the mirror"));
        }
        let staging = gpu.buffer(out.len() as u64, true)?;
        let (src, at) = (self.buffer, guest - self.base);
        let r = gpu.run(|d, cb| unsafe { d.cmd_copy_buffer(cb, src, staging.buffer, &[vk::BufferCopy { src_offset: at, dst_offset: 0, size: out.len() as u64 }]) });
        if r.is_ok() {
            unsafe { std::ptr::copy_nonoverlapping(staging.ptr, out.as_mut_ptr(), out.len()) };
        }
        gpu.free_buffer(staging);
        r
    }

    pub fn free(mut self, gpu: &Gpu) {
        self.release(gpu);
    }

    /// Frees the mirror's buffer and memory in place (nothing is bound
    /// after it; for owners that drop it with themselves).
    pub fn release(&mut self, gpu: &Gpu) {
        unsafe {
            let _ = gpu.device_idle();
            if self.buffer != vk::Buffer::null() {
                gpu.device.destroy_buffer(self.buffer, None);
            }
            for b in self.block_bufs.drain(..) {
                if b != vk::Buffer::null() {
                    gpu.device.destroy_buffer(b, None);
                }
            }
            for m in self.blocks.drain(..) {
                if m != vk::DeviceMemory::null() {
                    gpu.device.free_memory(m, None);
                }
            }
        }
        self.buffer = vk::Buffer::null();
        self.pending.clear();
    }
}

#[cfg(test)]
pub(crate) mod pending_bind_tests {
    use super::{MARKS_BLOCK, MarksMap, Mirror, PageMove, PendingBinds};
    use ash::vk::{self, Handle};
    use std::collections::BTreeMap;

    const PAGE: u64 = 64 << 10;

    pub(crate) fn resident(n: u64, sparse_marks: bool) -> Mirror {
        let mut bound = vec![0; n.div_ceil(64) as usize];
        for p in 0..n {
            bound[(p / 64) as usize] |= 1 << (p % 64);
        }
        let mut map = marks();
        map.window = 0;
        Mirror {
            buffer: vk::Buffer::from_raw(1), address: 0, base: 0, size: n * PAGE,
            page: PAGE, mem_type: 0, sys_type: None, blocks: vec![vk::DeviceMemory::from_raw(1)],
            next: n * PAGE, bound, pending: PendingBinds::default(), pages: n,
            slot: (0..n).map(|p| (p, (0, p * PAGE))).collect(),
            live: vec![n as u32], free_by: vec![Vec::new()], fill: None,
            block_bufs: vec![vk::Buffer::null()], marks: sparse_marks.then_some(map), zero: Vec::new(),
            limbo: Default::default(), limbo_bits: Vec::new(),
        }
    }

    #[test]
    fn mirror_device_requirements_are_unchanged() {
        use super::{Gpu, SPARSE_SPACE_NEED};
        assert!(Gpu::check_mirror_space(true, SPARSE_SPACE_NEED, PAGE).is_ok());
        assert!(Gpu::check_mirror_space(false, SPARSE_SPACE_NEED, PAGE).unwrap_err().contains("no sparse buffers"));
        assert!(Gpu::check_mirror_space(true, SPARSE_SPACE_NEED - 1, PAGE).unwrap_err().contains("sparse address space"));
        assert!(Gpu::check_mirror_space(true, SPARSE_SPACE_NEED, SPARSE_SPACE_NEED + 1).is_err());
    }

    #[test]
    fn bounded_scan_counts_empty_words_and_reloads_the_resume_word() {
        let mut m = resident(0, false);
        let mut cursor = Some(0);
        m.scan_bound(&mut cursor, 1, |_| panic!("empty"));
        assert_eq!(cursor, None);
        m.bound = vec![0, 0, 1 | (1 << 63), 1, 0];
        cursor = Some(0);
        m.scan_bound(&mut cursor, 2, |_| panic!("past the word limit"));
        assert_eq!(cursor, Some(128));
        let mut seen = Vec::new();
        m.scan_bound(&mut cursor, 1, |p| { seen.push(p); false });
        assert_eq!(cursor, Some(129));
        m.bound[2] = 0b11 | (1 << 63);
        m.scan_bound(&mut cursor, 1, |p| { seen.push(p); true });
        assert_eq!(cursor, Some(192));
        m.scan_bound(&mut cursor, 2, |p| { seen.push(p); true });
        assert_eq!(seen, [128, 129, 191, 192]);
        assert_eq!(cursor, None);
    }

    // The slot reuse branch of claim, without a device or a new allocation.
    pub(crate) fn retake(m: &mut Mirror, p: u64) -> u64 {
        let (block, offset) = m.take_slot().unwrap();
        m.pending.stage(bind(p, m.blocks[block as usize].as_raw(), offset), false);
        assert!(m.slot.insert(p, (block, offset)).is_none());
        m.live[block as usize] += 1;
        m.pages += 1;
        m.bound[(p / 64) as usize] |= 1 << (p % 64);
        m.zero.push(p);
        offset
    }

    /// A claim whose bind went out early (`take_binds` before the window's end) may not be given
    /// back until its fill is taken, as before the early bind (the pending bind held it).
    #[test]
    fn an_early_bind_does_not_free_a_claim_from_its_fill() {
        let mut m = resident(2, false);
        assert!(m.unclaim(&[0]).is_empty());
        retake(&mut m, 0);
        assert!(!m.can_retire(0));
        assert!(m.take_binds().is_some());
        assert!(!m.can_retire(0));
        assert_eq!(m.take_zero_fills(), [(0, PAGE)]);
        assert!(m.can_retire(0));
        assert!(m.can_retire(1));
    }

    #[test]
    fn retirement_charges_crossing_marks_and_retake_replaces_unbind() {
        let mut m = resident(2, true);
        assert_eq!(m.retirement_bytes(0), 2 * PAGE);
        m.base = 32 * PAGE - 4;
        assert_eq!(m.retirement_bytes(0), 3 * PAGE);
        m.base = 0;
        m.marks.as_mut().unwrap().page = PAGE / 64;
        assert_eq!(m.retirement_bytes(1), PAGE + 2 * (PAGE / 64));
        m.marks = None;
        assert!(m.can_retire(0));
        assert!(m.unclaim(&[0]).is_empty());
        assert!(!m.can_retire(0));
        let offset = retake(&mut m, 0);
        assert!(!m.can_retire(0));
        assert_eq!(m.take_zero_fills(), [(0, PAGE)]);
        assert_eq!(mappings(&m.take_binds().unwrap().binds), [(0, 1, offset)]);
        assert!(m.can_retire(0));
        assert!(m.take_binds().is_none());
    }

    fn bind(page: u64, memory: u64, offset: u64) -> vk::SparseMemoryBind {
        vk::SparseMemoryBind {
            resource_offset: page * PAGE,
            size: PAGE,
            memory: vk::DeviceMemory::from_raw(memory),
            memory_offset: offset,
            flags: vk::SparseMemoryBindFlags::empty(),
        }
    }

    fn mappings(binds: &[vk::SparseMemoryBind]) -> Vec<(u64, u64, u64)> {
        binds.iter().map(|b| (b.resource_offset / PAGE, b.memory.as_raw(), b.memory_offset)).collect()
    }

    #[test]
    fn pending_binds_match_ordered_reference_across_batches() {
        let mut pending = PendingBinds::default();
        let mut submitted = BTreeMap::from([(0, (1, 0)), (4, (1, PAGE))]);
        let mut wanted = submitted.clone();
        let mut seed = 17u32;
        for batch in 0..32 {
            let mut order = Vec::new();
            let steps = if batch == 0 { 8 } else { 100 };
            for step in 0..steps {
                let (page, memory, offset) = match (batch, step) {
                    // Remove a middle entry, then change the page that swapped into its place.
                    (0, 0) => (3, 2, 0),
                    (0, 1) => (1, 2, PAGE),
                    (0, 2) => (7, 2, 2 * PAGE),
                    (0, 3) => (1, 0, 0),
                    (0, 4) => (7, 3, 3 * PAGE),
                    // A resident page is released, reclaimed into a different slot and released again.
                    (0, 5) => (4, 0, 0),
                    (0, 6) => (4, 4, PAGE),
                    (0, 7) => (4, 0, 0),
                    _ => {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let page = u64::from((seed >> 16) % 13);
                        let memory = u64::from((seed >> 24) % 4);
                        (page, memory, if memory == 0 { 0 } else { step * PAGE })
                    }
                };
                let was_bound = if memory == 0 {
                    if wanted.remove(&page).is_none() {
                        continue;
                    }
                    true
                } else {
                    wanted.insert(page, (memory, offset)).is_some()
                };
                pending.stage(bind(page, memory, offset), was_bound);
                order.retain(|&p| p != page);
                if memory != 0 || submitted.contains_key(&page) {
                    order.push(page);
                }
                assert_eq!(pending.len(), order.len());
                assert_eq!(pending.contains(page * PAGE), order.contains(&page));
            }

            let expected: Vec<_> = order.iter().map(|p| {
                let (memory, offset) = wanted.get(p).copied().unwrap_or_default();
                (*p, memory, offset)
            }).collect();
            assert_eq!(mappings(&pending.take()), expected);
            assert!(pending.take().is_empty());
            assert!(pending.by_page.is_empty());
            submitted.clone_from(&wanted);
        }

        pending.stage(bind(1, 1, 0), false);
        pending.clear();
        pending.stage(bind(1, 0, 0), true);
        assert_eq!(mappings(&pending.take()), [(1, 0, 0)]);
    }

    #[test]
    fn pending_mirror_move_then_release_detaches_original_and_clips_fills() {
        let mut mirror = Mirror {
            buffer: vk::Buffer::from_raw(1),
            address: 0,
            base: 0,
            size: 2 * PAGE + 15,
            page: PAGE,
            mem_type: 0,
            sys_type: None,
            blocks: vec![vk::DeviceMemory::from_raw(1), vk::DeviceMemory::from_raw(2)],
            next: 3 * PAGE,
            bound: vec![0b111],
            pending: PendingBinds::default(),
            pages: 3,
            slot: [(0, (0, 0)), (1, (1, 0)), (2, (1, PAGE))].into(),
            live: vec![1, 3],
            free_by: vec![Vec::new(), Vec::new()],
            fill: None,
            block_bufs: vec![vk::Buffer::from_raw(2), vk::Buffer::from_raw(3)],
            marks: None,
            zero: vec![1, 2, 2],
            limbo: Default::default(),
            limbo_bits: Vec::new(),
        };
        mirror.pending.stage(bind(1, 2, 0), false);
        let detached = mirror.commit_moves(&[PageMove { page: 0, from: (0, 0), to: (1, 2 * PAGE) }]);
        assert_eq!(detached, [(vk::DeviceMemory::from_raw(1), vk::Buffer::from_raw(2))]);
        assert_eq!(mirror.pending_binds(), 2);

        assert!(mirror.unclaim(&[0, 1, 1, 63]).is_empty());
        assert_eq!(mirror.bound_pages(), [2]);
        assert_eq!(mirror.pending_binds(), 1);
        assert_eq!(mirror.take_zero_fills(), [(2 * PAGE, 12)]);

        let mut map = marks();
        map.cover_pages(0, PAGE, || Ok(vk::DeviceMemory::from_raw(3))).unwrap();
        mirror.marks = Some(map);
        assert_eq!(mirror.pending_binds(), 2);
        let binds = mirror.take_binds().unwrap();
        assert_eq!(mappings(&binds.binds), [(0, 0, 0)]);
        let (buffer, mark_binds) = binds.marks.unwrap();
        assert_eq!(buffer, vk::Buffer::from_raw(4));
        assert_eq!(mappings(&mark_binds), [(0, 3, 0)]);
        assert!(mirror.pending_binds_empty());
        assert_eq!(mirror.pending_binds(), 0);
        assert!(mirror.take_binds().is_none());
    }

    fn marks() -> MarksMap {
        MarksMap {
            buffer: vk::Buffer::from_raw(4),
            size: 2 * PAGE + 15,
            window: 8 * PAGE,
            page: PAGE,
            mem_type: 0,
            sys_type: None,
            blocks: Vec::new(),
            next: MARKS_BLOCK,
            bound: vec![0],
            pending: PendingBinds::default(),
            fills: Vec::new(),
            bytes: 0,
            slot: Default::default(),
            free: Vec::new(),
            tail: 2 * PAGE,
            given_back: 0,
        }
    }

    #[test]
    fn pending_marks_keep_shared_pages_fills_and_dense_tail() {
        let mut map = marks();
        let window = map.window;
        map.cover_pages(0, map.size, || Ok(vk::DeviceMemory::from_raw(1))).unwrap();
        map.uncover_window(window, PAGE, |_, _| false);
        assert_eq!(map.bytes, 3 * PAGE);
        assert_eq!(mappings(&map.pending.take()), [(0, 1, 0), (1, 1, PAGE), (2, 1, 2 * PAGE)]);

        map.uncover_window(window, PAGE, |_, _| false);
        assert!(map.pending.is_empty());
        assert_eq!(map.take_fills(), [(0, 2 * PAGE + 12)]);
        let neighbour = window + PAGE;
        map.uncover_window(window, PAGE, |lo, hi| (lo..hi).contains(&neighbour));
        map.uncover_window(window + 2 * PAGE * 32, PAGE, |_, _| false);
        assert_eq!(map.bytes, 3 * PAGE);

        map.uncover_window(window, PAGE, |_, _| false);
        assert_eq!(map.bytes, 2 * PAGE);
        assert_eq!(map.given_back, 1);
        assert_eq!(mappings(&map.pending.take()), [(0, 0, 0)]);
    }

    #[test]
    fn pending_marks_failed_reclaim_keeps_the_unbind_until_a_slot_is_ready() {
        let mut map = marks();
        map.cover_pages(0, PAGE, || Ok(vk::DeviceMemory::from_raw(1))).unwrap();
        assert_eq!(mappings(&map.pending.take()), [(0, 1, 0)]);
        assert_eq!(map.take_fills(), [(0, PAGE)]);
        map.uncover_window(map.window, PAGE, |_, _| false);

        // Take page 0's old slot for page 1, and force the next claim to need a new block.
        map.cover_pages(PAGE, 2 * PAGE, || panic!("a free slot is available")).unwrap();
        map.next = MARKS_BLOCK;
        let err = map.cover_pages(0, PAGE, || Err("allocation failed".into())).unwrap_err();
        assert_eq!(err, "allocation failed");
        assert_eq!(map.bytes, PAGE);
        assert_eq!(map.bound, [0b10]);
        assert_eq!(mappings(&map.pending.binds), [(0, 0, 0), (1, 1, 0)]);

        map.cover_pages(0, PAGE, || Ok(vk::DeviceMemory::from_raw(2))).unwrap();
        assert_eq!(map.bound, [0b11]);
        assert_eq!(mappings(&map.pending.take()), [(1, 1, 0), (0, 2, 0)]);
        assert_eq!(map.take_fills(), [(PAGE, PAGE), (0, PAGE)]);
    }
}

/// An image with its memory.
pub struct Image {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
}

/// The Vulkan format of a gfx10 unified FORMAT the checks use.
pub fn vk_format(id: u16) -> Option<vk::Format> {
    Some(match id {
        1 => vk::Format::R8_UNORM,
        22 => vk::Format::R32_SFLOAT,
        56 => vk::Format::R8G8B8A8_UNORM,
        71 => vk::Format::R16G16B16A16_SFLOAT,
        77 => vk::Format::R32G32B32A32_SFLOAT,
        _ => return None,
    })
}

/// A buffer with its memory, device address and (host-visible) mapping.
/// The device's buffers in memory of their own (`buffer_in`), by kind: device-local (0) and mapped
/// (1), their bytes and count, for the memory line (`buffer_census`). At the level load the process
/// used 20-21.5 GB of the 4090's 23.4 GB budget, ~9 GB of it not named in the memory line, and
/// crossing 90% made the executor give back textures it made again (NATIVE-FINDINGS 2026-12-03).
static BUF_LIVE: std::sync::Mutex<Option<std::collections::HashMap<u64, (bool, u64, Option<&'static std::panic::Location<'static>>)>>> = std::sync::Mutex::new(None);
pub static BUF_CENSUS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `BUF_CENSUS`: (device-local bytes, count, mapped bytes, count).
pub fn buffer_census() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (BUF_CENSUS[0].load(Relaxed), BUF_CENSUS[1].load(Relaxed), BUF_CENSUS[2].load(Relaxed), BUF_CENSUS[3].load(Relaxed))
}

/// The largest live buffers (`BUF_LIVE`): their MiB, "m" for mapped ones, and the call site
/// that made them (16 MiB or more).
pub fn buffer_largest(n: usize) -> String {
    let g = BUF_LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let mut v: Vec<(u64, bool, Option<&'static std::panic::Location<'static>>)> = g.as_ref().map(|m| m.values().map(|&(mapped, size, at)| (size, mapped, at)).collect()).unwrap_or_default();
    v.sort_by(|a, b| b.0.cmp(&a.0));
    v.iter()
        .take(n)
        .map(|&(size, mapped, at)| {
            let site = at.filter(|_| size >= 16 << 20).map_or(String::new(), |l| format!(" {}:{}", l.file().rsplit(['/', '\\']).next().unwrap_or(""), l.line()));
            format!("{}{}{site}", size >> 20, if mapped { "m" } else { "" })
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn buf_note(memory: vk::DeviceMemory, mapped: bool, size: u64, add: bool, at: Option<&'static std::panic::Location<'static>>) {
    use std::sync::atomic::Ordering::Relaxed;
    let raw = vk::Handle::as_raw(memory);
    let mut g = BUF_LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let live = g.get_or_insert_with(Default::default);
    let (mapped, size) = if add {
        live.insert(raw, (mapped, size, at));
        (mapped, size)
    } else {
        match live.remove(&raw) {
            Some(x) => (x.0, x.1),
            None => return,
        }
    };
    let i = if mapped { 2 } else { 0 };
    if add {
        BUF_CENSUS[i].fetch_add(size, Relaxed);
        BUF_CENSUS[i + 1].fetch_add(1, Relaxed);
    } else {
        BUF_CENSUS[i].fetch_sub(size, Relaxed);
        BUF_CENSUS[i + 1].fetch_sub(1, Relaxed);
    }
}

/// The device's memory as its driver reports it (VK_EXT_device_memory_report, `mem_report_line`):
/// every allocation, ours and the driver's own (pipelines, pools, the swapchain, its internal
/// heaps), by kind of object and heap, so the process's video memory is named whole beside the
/// executor's own census (NATIVE-DESIGN.md 11). `DS_NATIVE_MEM_REPORT=0`: not asked for.
#[derive(Default)]
struct MemReport {
    /// Each live allocation's (kind of object, heap with bit 31 for imports, bytes).
    live: std::collections::HashMap<u64, (i32, u32, u64)>,
    /// Live bytes and allocations by (kind of object, heap with bit 31 for imports).
    by: std::collections::HashMap<(i32, u32), (u64, u64)>,
    /// The peak of each heap's live bytes (imports apart), and allocations the driver refused.
    peak: std::collections::HashMap<u32, u64>,
    now: std::collections::HashMap<u32, u64>,
    failed: u64,
    /// The pipelines' allocations: each one's pipeline, and each pipeline's live bytes
    /// (`pipeline_mem`).
    pipe_of: std::collections::HashMap<u64, u64>,
    by_pipe: std::collections::HashMap<u64, u64>,
}

static MEM_REPORT: std::sync::Mutex<Option<MemReport>> = std::sync::Mutex::new(None);

/// The device-local heaps (a bit each), for `mem_report_line`.
static LOCAL_HEAPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

unsafe extern "system" fn mem_report_cb(d: *const vk::DeviceMemoryReportCallbackDataEXT<'_>, _user: *mut std::ffi::c_void) {
    let Some(d) = (unsafe { d.as_ref() }) else { return };
    type E = vk::DeviceMemoryReportEventTypeEXT;
    let mut g = MEM_REPORT.lock().unwrap_or_else(|e| e.into_inner());
    let r = g.get_or_insert_with(MemReport::default);
    match d.ty {
        E::ALLOCATE | E::IMPORT => {
            let heap = d.heap_index | if d.ty == E::IMPORT { 1 << 31 } else { 0 };
            r.live.insert(d.memory_object_id, (d.object_type.as_raw(), heap, d.size));
            if d.object_type == vk::ObjectType::PIPELINE {
                r.pipe_of.insert(d.memory_object_id, d.object_handle);
                *r.by_pipe.entry(d.object_handle).or_default() += d.size;
            }
            let e = r.by.entry((d.object_type.as_raw(), heap)).or_default();
            e.0 += d.size;
            e.1 += 1;
            if d.ty == E::ALLOCATE {
                let n = r.now.entry(d.heap_index).or_default();
                *n += d.size;
                let n = *n;
                let p = r.peak.entry(d.heap_index).or_default();
                *p = (*p).max(n);
            }
        }
        E::FREE | E::UNIMPORT => {
            if let Some((t, heap, size)) = r.live.remove(&d.memory_object_id) {
                if let Some(h) = r.pipe_of.remove(&d.memory_object_id) {
                    let gone = r.by_pipe.get_mut(&h).is_some_and(|b| {
                        *b = b.saturating_sub(size);
                        *b == 0
                    });
                    if gone {
                        r.by_pipe.remove(&h);
                    }
                }
                if let Some(e) = r.by.get_mut(&(t, heap)) {
                    e.0 = e.0.saturating_sub(size);
                    e.1 = e.1.saturating_sub(1);
                }
                if heap >> 31 == 0 {
                    if let Some(n) = r.now.get_mut(&heap) {
                        *n = n.saturating_sub(size);
                    }
                }
            }
        }
        E::ALLOCATION_FAILED => r.failed += 1,
        _ => {}
    }
}

/// Diagnosis: the driver's live bytes of the pipelines `handles` and how many of them hold any,
/// and of every pipeline ((bytes, pipelines), (all bytes, all pipelines)), as its report names
/// them (`MemReport`).
pub fn pipeline_mem(handles: &[u64]) -> ((u64, u64), (u64, u64)) {
    let g = MEM_REPORT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(r) = g.as_ref() else { return ((0, 0), (0, 0)) };
    let (mut b, mut n) = (0, 0);
    for h in handles {
        if let Some(x) = r.by_pipe.get(h) {
            b += x;
            n += 1;
        }
    }
    ((b, n), (r.by_pipe.values().sum(), r.by_pipe.len() as u64))
}

/// The device-local heaps' live bytes and the highest they have been, as the driver reports them
/// (`MemReport`); None when not reported.
pub fn mem_report_vram() -> Option<(u64, u64)> {
    let g = MEM_REPORT.lock().unwrap_or_else(|e| e.into_inner());
    let r = g.as_ref()?;
    let local = LOCAL_HEAPS.load(std::sync::atomic::Ordering::Relaxed);
    let on = |h: u32| local >> (h & 31) & 1 != 0;
    let now = r.now.iter().filter(|(h, _)| on(**h)).map(|(_, n)| *n).sum();
    let peak = r.peak.iter().filter(|(h, _)| on(**h)).map(|(_, p)| *p).max().unwrap_or(0);
    Some((now, peak))
}

/// The device's memory as its driver reports it (`MemReport`): video memory by kind of object
/// (MiB and count, the largest first; the executor's own allocations are DEVICE_MEMORY), its peak,
/// the system memory heaps' total and the imports of host memory; None when not reported.
pub fn mem_report_line() -> Option<String> {
    let g = MEM_REPORT.lock().unwrap_or_else(|e| e.into_inner());
    let r = g.as_ref()?;
    let local = LOCAL_HEAPS.load(std::sync::atomic::Ordering::Relaxed);
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let mut vram: Vec<(u64, u64, i32)> = Vec::new();
    let (mut vsum, mut host, mut imports, mut nimp) = (0u64, 0u64, 0u64, 0u64);
    let mut kinds: std::collections::HashMap<i32, (u64, u64)> = std::collections::HashMap::new();
    for (&(t, heap), &(b, n)) in &r.by {
        if heap >> 31 != 0 {
            imports += b;
            nimp += n;
        } else if local >> (heap & 31) & 1 != 0 {
            vsum += b;
            let e = kinds.entry(t).or_default();
            e.0 += b;
            e.1 += n;
        } else {
            host += b;
        }
    }
    for (t, (b, n)) in kinds {
        if b > 0 {
            vram.push((b, n, t));
        }
    }
    vram.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let peak: u64 = r.peak.iter().filter(|(h, _)| local >> (**h & 31) & 1 != 0).map(|(_, p)| *p).max().unwrap_or(0);
    let v: Vec<String> = vram.iter().take(8).map(|&(b, n, t)| format!("{:?} {:.0} MiB ({n})", vk::ObjectType::from_raw(t), mib(b))).collect();
    Some(format!("video memory {:.0} MiB (at most {:.0} so far): {}; system memory {:.0} MiB; host memory imported {:.0} MiB ({nimp}); refused {}", mib(vsum), mib(peak), v.join(", "), mib(host), mib(imports), r.failed))
}

/// The stages `stage_info` requires 32-lane subgroups of (`Gpu::new`; raw flags).
static REQ32: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

struct Req32(vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>);
// SAFETY: a constant, read by the driver alone.
unsafe impl Sync for Req32 {}
static REQ32_INFO: std::sync::LazyLock<Req32> = std::sync::LazyLock::new(|| Req32(vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32)));

/// A pipeline's stage. The translation's cross-lane code (ballots, lane reads, the two halves of a
/// wave) and our own kernels are written for subgroups of 32 lanes, NVIDIA's only size: where the
/// device has others too (AMD 64 by default, Intel 8 to 32) the stages it lets a pipeline give a
/// size get 32. Main's renderer did; native gave every program the default until 2026-12-15, so on
/// AMD's and Intel's cards lanes read others' values and the lists made across lanes were wrong
/// (GitHub 68, right in 0.1.10; the fog's light loop ~200 ms a frame on an RX 9070 XT and an
/// RX 7800 XT).
pub fn stage_info(stage: vk::ShaderStageFlags, module: vk::ShaderModule) -> vk::PipelineShaderStageCreateInfo<'static> {
    let mut s = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
    if REQ32.load(std::sync::atomic::Ordering::Relaxed) & stage.as_raw() != 0 {
        s.p_next = (&REQ32_INFO.0 as *const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo).cast();
    }
    s
}

pub struct Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub address: u64,
    pub size: u64,
    pub ptr: *mut u8,
}

/// `Gpu::free_buffer` with the device alone (what frees a buffer once the GPU is past it, on
/// the executor's retire list).
pub fn free_buffer_on(device: &ash::Device, b: Buffer) {
    buf_note(b.memory, false, 0, false, None);
    unsafe {
        device.destroy_buffer(b.buffer, None);
        device.free_memory(b.memory, None);
    }
}

/// AMD's Windows driver without a card (`AMDVLK_NULL_GPU=NAVI21:gfx1030` with `VK_DRIVER_FILES`
/// naming its manifest): a device that compiles and has no queues, for checking every pipeline
/// with a player's own driver here (docs/NATIVE-TOOLS.md "AMD's driver without the card"). Its
/// queue families stand in as one that does everything, no queue is made or taken.
pub fn offline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("AMDVLK_NULL_GPU").is_some())
}

fn queue_families(instance: &ash::Instance, p: vk::PhysicalDevice) -> Vec<vk::QueueFamilyProperties> {
    let v = unsafe { instance.get_physical_device_queue_family_properties(p) };
    if v.is_empty() && offline() {
        return vec![vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, queue_count: 1, ..Default::default() }];
    }
    v
}

/// What device `p` lacks of what `Gpu::new` needs (Vulkan 1.3, a graphics and compute queue, the
/// modules' needed features), and whether it has sparse buffers on that queue's family.
fn device_lacks(instance: &ash::Instance, p: vk::PhysicalDevice, pr: &vk::PhysicalDeviceProperties) -> (Vec<&'static str>, bool) {
    if pr.api_version < vk::API_VERSION_1_3 {
        return (vec!["Vulkan 1.3"], false);
    }
    let families = queue_families(instance, p);
    let Some(f) = families.iter().find(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)) else { return (vec!["a graphics and compute queue"], false) };
    let mut have12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut have13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut have = vk::PhysicalDeviceFeatures2::default().push_next(&mut have12).push_next(&mut have13);
    unsafe { instance.get_physical_device_features2(p, &mut have) };
    let base = have.features;
    let checks = [
        (base.shader_int64, "shaderInt64"),
        (base.shader_storage_image_read_without_format, "shaderStorageImageReadWithoutFormat"),
        (base.shader_storage_image_write_without_format, "shaderStorageImageWriteWithoutFormat"),
        (have12.buffer_device_address, "bufferDeviceAddress"),
        (have12.runtime_descriptor_array, "runtimeDescriptorArray"),
        (have12.descriptor_binding_partially_bound, "descriptorBindingPartiallyBound"),
        (have12.descriptor_binding_sampled_image_update_after_bind, "descriptorBindingSampledImageUpdateAfterBind"),
        (have12.descriptor_binding_storage_image_update_after_bind, "descriptorBindingStorageImageUpdateAfterBind"),
        (have12.timeline_semaphore, "timelineSemaphore"),
        (have13.dynamic_rendering, "dynamicRendering"),
        (have13.synchronization2, "synchronization2"),
    ];
    let mut lacks: Vec<&'static str> = checks.iter().filter(|c| c.0 != vk::TRUE).map(|c| c.1).collect();
    // (Guest memory imported, and the uploads' and write-backs' copies in the GPU's order: without
    // it the picture broke and frames took ~117 ms, run -082333, NATIVE-HARDWARE.md 10. Every
    // player's card in the reports offers it.)
    let exts = unsafe { instance.enumerate_device_extension_properties(p) }.unwrap_or_default();
    if !exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|x| x == ash::ext::external_memory_host::NAME)) {
        lacks.push("VK_EXT_external_memory_host");
    }
    let sparse = base.sparse_binding == vk::TRUE && base.sparse_residency_buffer == vk::TRUE && f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) && pr.limits.sparse_address_space_size >= SPARSE_SPACE_NEED;
    (lacks, sparse)
}

/// The device `Gpu::new` takes of `pdevs` (`device_lacks`; of the usable ones one whose graphics
/// family can show a window (Windows' query `w32`, where the instance has it), then the card's own
/// driver before a layer's, one with sparse buffers, discrete before integrated, virtual and the
/// CPU's last, the same card listed twice the newer Vulkan version, then the first listed: the
/// loader's order, which follows Windows' graphics preference), and every device with what it
/// lacks and its driver's own version. (Issue #53's PC listed its card twice, Vulkan 1.4 and 1.3,
/// a second and older AMD driver beside the card's: the first listed was the newer, but nothing
/// held it so. Two cards of equal rank keep the loader's order: the review of 2026-12-13.)
fn pick_device(instance: &ash::Instance, pdevs: &[vk::PhysicalDevice], w32: Option<&ash::khr::win32_surface::Instance>) -> (Option<vk::PhysicalDevice>, String) {
    let mut report = Vec::new();
    let mut best: Option<((u32, u32, (u32, u32)), vk::PhysicalDevice)> = None;
    for (i, &p) in pdevs.iter().enumerate() {
        let pr = unsafe { instance.get_physical_device_properties(p) };
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        if pr.api_version >= vk::API_VERSION_1_2 {
            let mut pp = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
            unsafe { instance.get_physical_device_properties2(p, &mut pp) };
        }
        let (lacks, sparse) = device_lacks(&instance, p, &pr);
        let layer = matches!(drv.driver_id, vk::DriverId::MESA_DOZEN | vk::DriverId::MOLTENVK | vk::DriverId::MESA_VENUS);
        let ty = match pr.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 4,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
            vk::PhysicalDeviceType::CPU => 0,
            _ => 1,
        };
        // (A hybrid PC's card that cannot show a window ranks below one that can: the presenter
        // shows the picture through the graphics family, NATIVE-HARDWARE.md 12.)
        let shows = w32.is_none_or(|w| {
            let fams = queue_families(instance, p);
            fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).is_some_and(|i| unsafe { w.get_physical_device_win32_presentation_support(p, i as u32) })
        });
        let rank = (shows as u32) * 32 + (!layer as u32) * 16 + (sparse as u32) * 8 + ty;
        let name = pr.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let state = if lacks.is_empty() {
            let mut st = if sparse { "usable".to_string() } else { format!("usable, without sparse buffers or {} GiB of sparse address space (the executor's mirror needs them; it has {} GiB)", SPARSE_SPACE_NEED >> 30, pr.limits.sparse_address_space_size >> 30) };
            if !shows {
                st.push_str(", its graphics queue unable to show a window");
            }
            st
        } else {
            format!("lacks {}", lacks.join(", "))
        };
        // (The limits the executor's sparse mirror meets, `Gpu::mirror`: its span is 96 GiB of
        // one buffer; main's 32 GiB mirror was made on players' NVIDIA, AMD and Intel cards,
        // beyond the largest buffer most AMD and Intel drivers report: NATIVE-HARDWARE.md 3. In
        // the log, so a player's shows them.)
        let limits = if pr.api_version >= vk::API_VERSION_1_3 {
            let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
            let mut pp = vk::PhysicalDeviceProperties2::default().push_next(&mut m4);
            unsafe { instance.get_physical_device_properties2(p, &mut pp) };
            format!(", sparse address space {} GiB, largest buffer {} GiB", pr.limits.sparse_address_space_size >> 30, m4.max_buffer_size >> 30)
        } else {
            String::new()
        };
        let info = drv.driver_info_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let info = if info.is_empty() { String::new() } else { format!(" {info}") };
        report.push(format!("{i} {name} ({:?}, driver {:?}{info}{}, Vulkan {}.{}{limits}): {state}", pr.device_type, drv.driver_id, if layer { ", a layer over another API" } else { "" }, vk::api_version_major(pr.api_version), vk::api_version_minor(pr.api_version)));
        let api = vk::api_version_major(pr.api_version) << 16 | vk::api_version_minor(pr.api_version);
        let card = (pr.vendor_id, pr.device_id);
        if lacks.is_empty() && best.is_none_or(|((r, a, c), _)| rank > r || (rank == r && card == c && api > a)) {
            best = Some(((rank, api, card), p));
        }
    }
    (best.map(|b| b.1), report.join("; "))
}

/// Where the native crate's messages go (the runtime's log, set before the device is made): the
/// validation layer's (`validation_callback`).
pub static LOG: std::sync::OnceLock<fn(&str)> = std::sync::OnceLock::new();

/// `DS_NATIVE_VALIDATION` (a diagnosis, for the device losses' hunt, NATIVE-FINDINGS.md
/// 2026-12-07 night): the Khronos validation layer on the executor's device, its errors and
/// warnings logged (`validation_callback`). `1`: its default checks but the shaders' (the
/// translated modules, thousands, are checked by spvval; the layer's own reading of them made
/// boots slow); `sync`: its synchronization checks too; `gpuav`: its GPU-assisted checks of the
/// indirect draws' and dispatches' arguments, index buffers and copies, no shader instrumented;
/// `gpuav_shaders`: with every shader instrumented too (descriptors and device addresses
/// checked as they are used). 0 off (the default).
pub fn validation() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DS_NATIVE_VALIDATION").ok().as_deref() {
        Some("1") => 1,
        Some("sync") => 2,
        Some("gpuav") => 3,
        Some("gpuav_shaders") => 4,
        _ => 0,
    })
}

/// `DS_NATIVE_LABELS=<hash+...>|all` (a diagnosis, for Nsight Graphics' GPU Trace): the listed
/// programs' dispatches (direct, a stretch's indirect ones, a run's one dispatch) recorded inside
/// VK_EXT_debug_utils label ranges named `cs <hash>` (`Exec::dispatch`), so that a trace's export
/// names the time and the shader samples of each (local-data/native-tools/ngfxstall_n.py).
/// Off by default; the extension enabled only with it.
pub fn labels() -> Option<&'static (bool, std::collections::HashSet<u64>)> {
    static L: std::sync::OnceLock<Option<(bool, std::collections::HashSet<u64>)>> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_LABELS").ok().filter(|v| !v.is_empty() && v != "0")?;
        let set = v.split(['+', ';', ' ']).filter_map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()).collect();
        Some((v == "all", set))
    })
    .as_ref()
}

/// The label ranges' device functions (`labels`), set once the device is made with the extension.
pub static LABEL_FNS: std::sync::OnceLock<ash::ext::debug_utils::Device> = std::sync::OnceLock::new();

/// Whether program `hash`'s dispatches are recorded inside a label range (`labels`).
pub fn label_wanted(hash: u64) -> bool {
    LABEL_FNS.get().is_some() && labels().is_some_and(|(all, s)| *all || s.contains(&hash))
}

/// The newest copy of LunarG's SDK layers under the checkout's local-data/research/vulkan-sdk
/// (`<version>/Bin`, files only, nothing registered with the system), for `validation`.
fn sdk_layer_path() -> Option<std::path::PathBuf> {
    let mut d = std::env::current_exe().ok()?.parent()?.to_path_buf();
    loop {
        let sdk = d.join("local-data").join("research").join("vulkan-sdk");
        if let Ok(rd) = std::fs::read_dir(&sdk) {
            let mut vs: Vec<std::path::PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path().join("Bin")).filter(|p| p.join("VkLayer_khronos_validation.json").is_file()).collect();
            vs.sort();
            return vs.pop();
        }
        d = d.parent()?.to_path_buf();
    }
}

/// Each kind of the validation layer's messages seen so far (by its number), for `LOG`'s limit.
static VAL_SEEN: std::sync::Mutex<Option<std::collections::HashMap<i32, u64>>> = std::sync::Mutex::new(None);

/// The validation layer's messages (`validation`): each kind (its number) logged the first 5
/// times, then every 1,000th with its count.
unsafe extern "system" fn validation_callback(sev: vk::DebugUtilsMessageSeverityFlagsEXT, types: vk::DebugUtilsMessageTypeFlagsEXT, data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>, _user: *mut std::ffi::c_void) -> vk::Bool32 {
    if data.is_null() || !types.intersects(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE) {
        return vk::FALSE;
    }
    let d = unsafe { &*data };
    let n = {
        let mut g = VAL_SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let c = g.get_or_insert_with(Default::default).entry(d.message_id_number).or_insert(0);
        *c += 1;
        *c
    };
    if n > 5 && n % 1000 != 0 {
        return vk::FALSE;
    }
    let id = unsafe { d.message_id_name_as_c_str() }.map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let msg = unsafe { d.message_as_c_str() }.map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let msg: String = msg.chars().take(1200).collect();
    // (The command buffer's labels open at the command, innermost last, and the objects with
    // their names: with `DS_NATIVE_LABELS` the program's hash is among them.)
    let name = |p: *const std::ffi::c_char| if p.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned() };
    let labels: Vec<String> = if d.p_cmd_buf_labels.is_null() { Vec::new() } else { unsafe { std::slice::from_raw_parts(d.p_cmd_buf_labels, d.cmd_buf_label_count as usize) }.iter().map(|l| name(l.p_label_name)).collect() };
    let objects: Vec<String> = if d.p_objects.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(d.p_objects, d.object_count as usize) }
            .iter()
            .map(|o| {
                let nm = name(o.p_object_name);
                format!("{:?} {:#x}{}", o.object_type, o.object_handle, if nm.is_empty() { String::new() } else { format!(" {nm}") })
            })
            .collect()
    };
    let line = format!(
        "vulkan: {} {id} (#{n} of its kind): {msg}{}{}",
        if sev.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) { "error" } else { "warning" },
        if labels.is_empty() { String::new() } else { format!(" [labels: {}]", labels.join(" > ")) },
        if objects.is_empty() { String::new() } else { format!(" [objects: {}]", objects.join(", ")) }
    );
    if let Some(f) = LOG.get() {
        f(&line);
    }
    vk::FALSE
}

/// How the translated modules are given to the device (`decl`), decided once from the device
/// `Gpu::new` takes (NATIVE-DESIGN.md 11: what main's player reports showed, native's own code).
#[derive(Clone, Debug)]
pub struct Decl {
    /// The translation's lane modes by program (main's lists: per lane, without lockstep, as
    /// subgroup waves, with per-subgroup appends) are used: on the designs they were seen right on
    /// (`lanes_seen_right`). Elsewhere every compute program takes the mode its code alone gives
    /// (lockstep, wave masks), whose cross-lane work goes through workgroup memory and barriers.
    /// `DS_NATIVE_PORTABLE=1` takes that path here too, `=0` the lane modes anywhere.
    pub checked: bool,
    /// Every module declares maximal reconvergence, where the device offers it: the translation's
    /// cross-lane reads (DPP, lane reads, the lockstep votes' rounds) assume a subgroup's lanes are
    /// back together at each structured merge, which Vulkan promises only to such a module. On the
    /// designs not checked (`DS_NATIVE_MAX_RECONV=1` / `0` forces it).
    pub max_reconv: bool,
    /// The float widths every module declares `SignedZeroInfNanPreserve` for, of those it uses and
    /// the device allows (bit 0: 16, bit 1: 32, bit 2: 64): without it a compiler may take no
    /// value for a NaN or an infinity, where the title's code makes and tests them. On the designs
    /// not checked (`DS_NATIVE_NAN_PRESERVE=1` / `0` forces it).
    pub nan_widths: u32,
    /// What was decided, for the log.
    pub said: String,
}

static DECL: std::sync::OnceLock<Decl> = std::sync::OnceLock::new();

/// How the translated modules are given to this process's device (`Decl`): decided by `Gpu::new`
/// from the device it takes, or before any device is made from the device it will take (a Vulkan
/// instance of its own, gone after).
pub fn decl() -> &'static Decl {
    DECL.get_or_init(|| {
        let made = (|| -> Result<Decl, String> {
            let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader: {e}"))?;
            let app = vk::ApplicationInfo::default().application_name(c"regaliant-native").api_version(vk::API_VERSION_1_3);
            // (Windows' presentation query where the loader offers it, so the device is the one
            // `Gpu::new` picks.)
            let inst_exts = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
            let has = |n: &std::ffi::CStr| inst_exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|x| x == n));
            let surf = has(ash::khr::surface::NAME) && has(ash::khr::win32_surface::NAME);
            let exts = if surf { vec![ash::khr::surface::NAME.as_ptr(), ash::khr::win32_surface::NAME.as_ptr()] } else { Vec::new() };
            let instance = vkr(unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&exts), None) }, "instance")?;
            let w32 = surf.then(|| ash::khr::win32_surface::Instance::new(&entry, &instance));
            let d = vkr(unsafe { instance.enumerate_physical_devices() }, "devices").and_then(|pdevs| match pick_device(&instance, &pdevs, w32.as_ref()) {
                (Some(p), _) => Ok(decide(&instance, p)),
                (None, devices) => Err(format!("no usable Vulkan device ({devices})")),
            });
            unsafe { instance.destroy_instance(None) };
            d
        })();
        made.unwrap_or_else(|e| Decl { checked: false, max_reconv: false, nan_widths: 0, said: format!("no device to decide by ({e}): the portable modes") })
    })
}

/// Whether the translation's lane modes, and the driver bringing a subgroup's lanes back together
/// on its own, were seen right on `vendor`'s design `device`: NVIDIA's before the RTX 50 series,
/// whose device ids start at 0x2b80. Main's players drew right with those modes on the RTX 20, 30
/// and 40 series; on RTX 50 cards (drivers 621.24 and 621.35) the game's first tunnel was drawn
/// black until main took the portable modes there and declared maximal reconvergence and the NaN
/// rules (its issues #4 and #6, 2026-11-23 to 25). Native's were seen on an RTX 4090 alone.
/// AMD's and Intel's designs are not checked, nor NVIDIA's before Turing (Pascal, Volta and
/// Maxwell, device ids below 0x1e00: no player of main's saw them draw right with these modes,
/// its issue #34's cards could not start then; 2026-12-10, NATIVE-HARDWARE.md 4): those take
/// the portable modes. Turing's ids begin at 0x1e00, its GTX 16 cards' among them.
pub fn lanes_seen_right(vendor: u32, device: u32) -> bool {
    vendor == 0x10de && (0x1e00..0x2b80).contains(&device)
}

/// `Decl` for device `p`.
fn decide(instance: &ash::Instance, p: vk::PhysicalDevice) -> Decl {
    let forced = |n: &str| match std::env::var(n).ok().as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    };
    let pr = unsafe { instance.get_physical_device_properties(p) };
    let seen = lanes_seen_right(pr.vendor_id, pr.device_id);
    let checked = forced("DS_NATIVE_PORTABLE").map_or(seen, |portable| !portable);
    let exts = unsafe { instance.enumerate_device_extension_properties(p) }.unwrap_or_default();
    let has = |n: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|x| x == n));
    let mr_offered = has(ash::khr::shader_maximal_reconvergence::NAME) && has(ash::khr::shader_subgroup_uniform_control_flow::NAME) && {
        let mut mr = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
        let mut ucf = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut mr).push_next(&mut ucf);
        unsafe { instance.get_physical_device_features2(p, &mut f2) };
        mr.shader_maximal_reconvergence == vk::TRUE && ucf.shader_subgroup_uniform_control_flow == vk::TRUE
    };
    let max_reconv = forced("DS_NATIVE_MAX_RECONV").unwrap_or(!checked) && mr_offered;
    let mut fc = vk::PhysicalDeviceFloatControlsProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut fc);
    unsafe { instance.get_physical_device_properties2(p, &mut p2) };
    let nan_offered = (fc.shader_signed_zero_inf_nan_preserve_float16 == vk::TRUE) as u32 | ((fc.shader_signed_zero_inf_nan_preserve_float32 == vk::TRUE) as u32) << 1 | ((fc.shader_signed_zero_inf_nan_preserve_float64 == vk::TRUE) as u32) << 2;
    let nan_widths = if forced("DS_NATIVE_NAN_PRESERVE").unwrap_or(!checked) { nan_offered } else { 0 };
    let said = format!(
        "device {:04x}:{:04x} {} for the lane modes; {}; maximal reconvergence {} (offered: {mr_offered}); NaN rules declared for widths {nan_widths:#x} (offered: {nan_offered:#x})",
        pr.vendor_id,
        pr.device_id,
        if seen { "seen right" } else { "not checked" },
        if checked { "the lane modes by program" } else { "the portable modes" },
        if max_reconv { "declared" } else { "not declared" },
    );
    Decl { checked, max_reconv, nan_widths, said }
}

/// What an upscaler's SDK asks of the instance and the device beyond native's own (DLSS through
/// Streamline, `upscale::dlss`, NATIVE-UPSCALERS.md), given to `Gpu::new_with`: made only on
/// a device of `vendor` that offers all of it, else the device is made without them (said in
/// `Gpu::extras_said`).
pub struct Extras<'a> {
    /// The vendor whose devices take them (its PCI id: NVIDIA's 0x10de).
    pub vendor: u32,
    pub instance_exts: Vec<std::ffi::CString>,
    pub device_exts: Vec<std::ffi::CString>,
    /// VkPhysicalDeviceVulkan12Features' and 13Features' members to turn on, by their names.
    pub features12: Vec<String>,
    pub features13: Vec<String>,
    /// Queues for the SDK's own work after native's, of the graphics family and of a compute
    /// family.
    pub graphics_queues: u32,
    pub compute_queues: u32,
    /// Queues of an optical flow family of its own (DLSS-G's native optical flow: the first
    /// family with optical flow, from its first queue, with VK_NV_optical_flow and its feature;
    /// where the device has none the SDK runs its optical flow another way).
    pub optical_flow_queues: u32,
    /// vkCreateDevice is run inside it (the runtime's window for CUDA's address space).
    pub around_device: &'a dyn Fn(&mut dyn FnMut()),
    /// Told the device once it is made with them: the instance, the device, the physical device,
    /// the SDK's first graphics and compute queues (family, index) and its optical flow queue.
    /// Ok: the present functions are taken from `proxies`.
    pub made: &'a dyn Fn(vk::Instance, vk::Device, vk::PhysicalDevice, (u32, u32), (u32, u32), Option<(u32, u32)>) -> Result<(), String>,
    /// The vkGetInstanceProcAddr and vkGetDeviceProcAddr the surface's and the swapchain's
    /// functions come from (the SDK's hooks of them).
    pub proxies: (vk::PFN_vkGetInstanceProcAddr, vk::PFN_vkGetDeviceProcAddr),
}

/// What an upscaler SDK asks of the device on one physical device (`Ask::device`): its
/// extensions, its features by their structures' member names (1.0's, 1.2's, 1.3's) and the
/// mutable descriptor type's.
#[derive(Clone, Debug, Default)]
pub struct Needs {
    pub exts: Vec<std::ffi::CString>,
    pub features10: Vec<String>,
    pub features12: Vec<String>,
    pub features13: Vec<String>,
    pub mutable_descriptor_type: bool,
}

/// An upscaler SDK that asks only for instance extensions and, once the physical device is
/// picked, device extensions and features (XeSS, `upscale::xess`): turned on where the loader
/// and the device offer all of them, each SDK on its own, never failing the device (said in
/// `Gpu::asks_said`).
pub struct Ask<'a> {
    pub name: &'static str,
    pub instance_exts: Vec<std::ffi::CString>,
    /// Its needs on the picked physical device (Err: it is not offered there).
    pub device: &'a dyn Fn(vk::Instance, vk::PhysicalDevice) -> Result<Needs, String>,
}

/// VkPhysicalDeviceFeatures' members in their order (`bools10`).
pub const FEATURES10: [&str; 55] = [
    "robustBufferAccess", "fullDrawIndexUint32", "imageCubeArray", "independentBlend", "geometryShader", "tessellationShader", "sampleRateShading", "dualSrcBlend", "logicOp", "multiDrawIndirect",
    "drawIndirectFirstInstance", "depthClamp", "depthBiasClamp", "fillModeNonSolid", "depthBounds", "wideLines", "largePoints", "alphaToOne", "multiViewport", "samplerAnisotropy",
    "textureCompressionETC2", "textureCompressionASTC_LDR", "textureCompressionBC", "occlusionQueryPrecise", "pipelineStatisticsQuery", "vertexPipelineStoresAndAtomics", "fragmentStoresAndAtomics", "shaderTessellationAndGeometryPointSize", "shaderImageGatherExtended", "shaderStorageImageExtendedFormats",
    "shaderStorageImageMultisample", "shaderStorageImageReadWithoutFormat", "shaderStorageImageWriteWithoutFormat", "shaderUniformBufferArrayDynamicIndexing", "shaderSampledImageArrayDynamicIndexing", "shaderStorageBufferArrayDynamicIndexing", "shaderStorageImageArrayDynamicIndexing", "shaderClipDistance", "shaderCullDistance", "shaderFloat64",
    "shaderInt64", "shaderInt16", "shaderResourceResidency", "shaderResourceMinLod", "sparseBinding", "sparseResidencyBuffer", "sparseResidencyImage2D", "sparseResidencyImage3D", "sparseResidency2Samples", "sparseResidency4Samples",
    "sparseResidency8Samples", "sparseResidency16Samples", "sparseResidencyAliased", "variableMultisampleRate", "inheritedQueries",
];

/// The 1.0 features as a slice, in `FEATURES10`'s order.
pub fn bools10(f: &mut vk::PhysicalDeviceFeatures) -> &mut [vk::Bool32] {
    // SAFETY: the structure is its 55 Bool32 members in the specification's order, contiguous
    // (`the_feature_tables_match_ash`).
    unsafe { std::slice::from_raw_parts_mut(std::ptr::from_mut(f).cast::<vk::Bool32>(), FEATURES10.len()) }
}

/// VkPhysicalDeviceVulkan12Features' members in their order (`bools12`).
pub const FEATURES12: [&str; 47] = [
    "samplerMirrorClampToEdge", "drawIndirectCount", "storageBuffer8BitAccess", "uniformAndStorageBuffer8BitAccess", "storagePushConstant8", "shaderBufferInt64Atomics", "shaderSharedInt64Atomics", "shaderFloat16", "shaderInt8", "descriptorIndexing",
    "shaderInputAttachmentArrayDynamicIndexing", "shaderUniformTexelBufferArrayDynamicIndexing", "shaderStorageTexelBufferArrayDynamicIndexing", "shaderUniformBufferArrayNonUniformIndexing", "shaderSampledImageArrayNonUniformIndexing", "shaderStorageBufferArrayNonUniformIndexing", "shaderStorageImageArrayNonUniformIndexing", "shaderInputAttachmentArrayNonUniformIndexing", "shaderUniformTexelBufferArrayNonUniformIndexing", "shaderStorageTexelBufferArrayNonUniformIndexing",
    "descriptorBindingUniformBufferUpdateAfterBind", "descriptorBindingSampledImageUpdateAfterBind", "descriptorBindingStorageImageUpdateAfterBind", "descriptorBindingStorageBufferUpdateAfterBind", "descriptorBindingUniformTexelBufferUpdateAfterBind", "descriptorBindingStorageTexelBufferUpdateAfterBind", "descriptorBindingUpdateUnusedWhilePending", "descriptorBindingPartiallyBound", "descriptorBindingVariableDescriptorCount", "runtimeDescriptorArray",
    "samplerFilterMinmax", "scalarBlockLayout", "imagelessFramebuffer", "uniformBufferStandardLayout", "shaderSubgroupExtendedTypes", "separateDepthStencilLayouts", "hostQueryReset", "timelineSemaphore", "bufferDeviceAddress", "bufferDeviceAddressCaptureReplay",
    "bufferDeviceAddressMultiDevice", "vulkanMemoryModel", "vulkanMemoryModelDeviceScope", "vulkanMemoryModelAvailabilityVisibilityChains", "shaderOutputViewportIndex", "shaderOutputLayer", "subgroupBroadcastDynamicId",
];

/// VkPhysicalDeviceVulkan13Features' members in their order (`bools13`).
pub const FEATURES13: [&str; 15] = [
    "robustImageAccess", "inlineUniformBlock", "descriptorBindingInlineUniformBlockUpdateAfterBind", "pipelineCreationCacheControl", "privateData", "shaderDemoteToHelperInvocation", "shaderTerminateInvocation", "subgroupSizeControl", "computeFullSubgroups", "synchronization2",
    "textureCompressionASTC_HDR", "shaderZeroInitializeWorkgroupMemory", "dynamicRendering", "shaderIntegerDotProduct", "maintenance4",
];

/// The 1.2 features' members as a slice, in `FEATURES12`'s order.
pub fn bools12<'a>(f: &'a mut vk::PhysicalDeviceVulkan12Features<'_>) -> &'a mut [vk::Bool32] {
    // SAFETY: after sType and pNext the structure holds its 47 Bool32 members in the
    // specification's order, contiguous (`the_feature_tables_match_ash`).
    unsafe { std::slice::from_raw_parts_mut(std::ptr::from_mut(f).cast::<u8>().add(std::mem::offset_of!(vk::PhysicalDeviceVulkan12Features, sampler_mirror_clamp_to_edge)).cast::<vk::Bool32>(), FEATURES12.len()) }
}

/// The 1.3 features' members as a slice, in `FEATURES13`'s order.
pub fn bools13<'a>(f: &'a mut vk::PhysicalDeviceVulkan13Features<'_>) -> &'a mut [vk::Bool32] {
    // SAFETY: as `bools12`'s, 15 members.
    unsafe { std::slice::from_raw_parts_mut(std::ptr::from_mut(f).cast::<u8>().add(std::mem::offset_of!(vk::PhysicalDeviceVulkan13Features, robust_image_access)).cast::<vk::Bool32>(), FEATURES13.len()) }
}

/// `names` turned on in `on` where `have` offers them: the names it does not offer or know.
fn turn_on(names: &[String], table: &[&str], on: &mut [vk::Bool32], have: &[vk::Bool32]) -> Vec<String> {
    let mut lacking = Vec::new();
    for n in names {
        match table.iter().position(|t| t == n) {
            Some(i) if have[i] == vk::TRUE => on[i] = vk::TRUE,
            _ => lacking.push(n.clone()),
        }
    }
    lacking
}

// Keep preparation and play on the device features used by the existing
// pipeline store. Adding maintenance8 can force the driver to recompile
// even unchanged pipelines during a level load. Store devices already have
// the buffer path in Exec::copy_through for the same depth bits.
fn request_maintenance8(
    for_store: bool,
    advertised: bool,
    names: &mut Vec<*const std::ffi::c_char>,
    query: impl FnOnce() -> Option<crate::exec::Maintenance8>,
) -> Option<crate::exec::Maintenance8> {
    if for_store || !advertised {
        return None;
    }
    let feature = query()?;
    names.push(crate::exec::Maintenance8::NAME.as_ptr());
    Some(feature)
}

#[test]
fn prepared_pipelines_keep_the_same_device_even_when_maintenance8_is_available() {
    use crate::exec::Maintenance8;
    let existing = ash::khr::swapchain::NAME.as_ptr();
    for for_store in [true, false] {
        for advertised in [true, false] {
            for supported in [true, false] {
                let mut names = vec![existing];
                let feature = request_maintenance8(for_store, advertised, &mut names, || {
                    assert!(!for_store && advertised);
                    let mut f = Maintenance8::default();
                    f.enabled = vk::TRUE;
                    supported.then_some(f)
                });
                if !for_store && advertised && supported {
                    assert_eq!(feature.unwrap().enabled, vk::TRUE);
                    assert_eq!(names.len(), 2);
                    assert_eq!(names[0], existing);
                    // Both names are static Vulkan extension strings.
                    assert_eq!(unsafe { std::ffi::CStr::from_ptr(names[1]) }, Maintenance8::NAME);
                } else {
                    // Neither an extension name nor a feature in the device chain.
                    assert!(feature.is_none());
                    assert_eq!(names, [existing]);
                }
            }
        }
    }
}

impl Gpu {
    /// The queue the executor's sparse binds go on: `bqueue` where the device gave one, else the
    /// graphics queue (the named fallback, as before the bind queue). Every native bind uses it
    /// (`Submitter`, `Mirror::bind`, `bind_signal`, `bind_host`), so `BindOrder::chain` still
    /// orders them, and each call is under `queue_lock`.
    pub fn bind_queue(&self) -> vk::Queue {
        self.bqueue.unwrap_or(self.queue)
    }

    /// The device (`pick_device`), with the native modules' features.
    pub fn new() -> Result<Gpu, String> {
        Self::new_with(None)
    }

    /// `new`, with an upscaler SDK's additions where the device takes them (`Extras`).
    pub fn new_with(extras: Option<&Extras>) -> Result<Gpu, String> {
        Self::new_asking(extras, &[])
    }

    /// `new_with`, and the SDKs that ask once the physical device is picked (`Ask`).
    pub fn new_asking(extras: Option<&Extras>, asks: &[Ask]) -> Result<Gpu, String> {
        // (The validation layer's copy for the loader, `validation`.)
        if validation() > 0 && std::env::var_os("VK_ADD_LAYER_PATH").is_none() {
            if let Some(p) = sdk_layer_path() {
                // SAFETY: set before this process's Vulkan instance reads it, by the one thread
                // making the device.
                unsafe { std::env::set_var("VK_ADD_LAYER_PATH", &p) };
            }
        }
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().application_name(c"regaliant-native").api_version(vk::API_VERSION_1_3);
        // (The window's surface where the loader offers it: the native presenter shows the
        // executor's picture through this device's own swapchain, NATIVE-DESIGN.md 7o.)
        let inst_exts = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let inst_has = |n: &std::ffi::CStr| inst_exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|x| x == n));
        let want_surface = inst_has(ash::khr::surface::NAME) && inst_has(ash::khr::win32_surface::NAME);
        let mut iexts: Vec<*const std::ffi::c_char> = if want_surface { vec![ash::khr::surface::NAME.as_ptr(), ash::khr::win32_surface::NAME.as_ptr()] } else { Vec::new() };
        // (HDR10's colour space for the presenter's swapchain, the PC setting HDR, where the
        // loader offers it: without it a surface lists sRGB formats only.)
        if want_surface && inst_has(ash::ext::swapchain_colorspace::NAME) {
            iexts.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
        }
        // (Exclusive fullscreen's surface queries, which VK_EXT_full_screen_exclusive needs.)
        let want_caps2 = want_surface && inst_has(ash::khr::get_surface_capabilities2::NAME);
        if want_caps2 {
            iexts.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
        }
        // (The device's address bindings reported to the book through a messenger, `addrbook`.)
        let want_book = crate::addrbook::on() && inst_has(ash::ext::debug_utils::NAME);
        // (The validation layer, `validation`: its settings through VK_EXT_layer_settings, which
        // the layer itself offers.)
        let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let want_val = validation() > 0 && layers.iter().any(|l| l.layer_name_as_c_str().is_ok_and(|x| x == c"VK_LAYER_KHRONOS_validation"));
        if validation() > 0 {
            if let Some(f) = LOG.get() {
                f(&format!(
                    "vulkan: the validation layer {} (VK_ADD_LAYER_PATH {:?}){}",
                    if want_val { "on" } else { "asked for but not found" },
                    std::env::var_os("VK_ADD_LAYER_PATH"),
                    match validation() {
                        2 => ", with its synchronization checks",
                        3 => ", with its GPU-assisted checks of arguments and copies",
                        4 => ", with its GPU-assisted checks and every shader instrumented",
                        _ => "",
                    }
                ));
            }
        }
        let val_exts: Vec<ash::vk::ExtensionProperties> = if want_val { unsafe { entry.enumerate_instance_extension_properties(Some(c"VK_LAYER_KHRONOS_validation")) }.unwrap_or_default() } else { Vec::new() };
        let want_settings = val_exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|x| x == ash::ext::layer_settings::NAME));
        // (Label ranges for GPU Trace, `labels`.)
        let want_labels = labels().is_some() && inst_has(ash::ext::debug_utils::NAME);
        if want_book || want_val || want_labels {
            iexts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        if want_settings {
            iexts.push(ash::ext::layer_settings::NAME.as_ptr());
        }
        // (An upscaler SDK's instance extensions, `Extras`: all of them where the loader offers
        // them, else none of its additions.)
        let mut extras_why: Option<String> = None;
        if let Some(x) = extras {
            let missing: Vec<String> = x.instance_exts.iter().filter(|n| !inst_has(n)).map(|n| n.to_string_lossy().into_owned()).collect();
            if missing.is_empty() {
                for n in &x.instance_exts {
                    // SAFETY: the list's names are static or the extras' own strings.
                    if !iexts.iter().any(|&p| unsafe { std::ffi::CStr::from_ptr(p) } == n.as_c_str()) {
                        iexts.push(n.as_ptr());
                    }
                }
            } else {
                extras_why = Some(format!("the Vulkan loader lacks {}", missing.join(", ")));
            }
        }
        // (The asking SDKs' instance extensions: each SDK's all, else that SDK is left out.)
        let mut asks_said: Vec<String> = Vec::new();
        let mut ask_ok: Vec<bool> = Vec::new();
        for a in asks {
            let missing: Vec<String> = a.instance_exts.iter().filter(|n| !inst_has(n)).map(|n| n.to_string_lossy().into_owned()).collect();
            if missing.is_empty() {
                for n in &a.instance_exts {
                    // SAFETY: as the extras' names.
                    if !iexts.iter().any(|&p| unsafe { std::ffi::CStr::from_ptr(p) } == n.as_c_str()) {
                        iexts.push(n.as_ptr());
                    }
                }
                ask_ok.push(true);
            } else {
                asks_said.push(format!("{}: not made, the Vulkan loader lacks {}", a.name, missing.join(", ")));
                ask_ok.push(false);
            }
        }
        let layer_names = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let v = validation();
        let b = |x: bool| if x { vk::TRUE } else { vk::FALSE };
        let (f32b, t32b, sync32b, gpuav, shaders, limit) = (vk::FALSE, vk::TRUE, b(v == 2), b(v >= 3), b(v == 4), 0i32);
        let setting = |name: &'static std::ffi::CStr, ty: vk::LayerSettingTypeEXT, v: *const std::ffi::c_void| vk::LayerSettingEXT { p_layer_name: c"VK_LAYER_KHRONOS_validation".as_ptr(), p_setting_name: name.as_ptr(), ty, value_count: 1, p_values: v, ..Default::default() };
        let settings = [
            setting(c"check_shaders", vk::LayerSettingTypeEXT::BOOL32, (&f32b as *const u32).cast()),
            setting(c"validate_sync", vk::LayerSettingTypeEXT::BOOL32, (&sync32b as *const u32).cast()),
            setting(c"thread_safety", vk::LayerSettingTypeEXT::BOOL32, (&t32b as *const u32).cast()),
            setting(c"object_lifetime", vk::LayerSettingTypeEXT::BOOL32, (&t32b as *const u32).cast()),
            // (Its own limit off: `validation_callback` keeps the counts.)
            setting(c"enable_message_limit", vk::LayerSettingTypeEXT::BOOL32, (&f32b as *const u32).cast()),
            setting(c"duplicate_message_limit", vk::LayerSettingTypeEXT::INT32, (&limit as *const i32).cast()),
            // (GPU-assisted: the indirect arguments, index buffers and copies checked on the GPU;
            // with `gpuav_shaders` every shader instrumented, its sanitizer and shared-memory race
            // checks off.)
            setting(c"gpuav_enable", vk::LayerSettingTypeEXT::BOOL32, (&gpuav as *const u32).cast()),
            setting(c"gpuav_shader_instrumentation", vk::LayerSettingTypeEXT::BOOL32, (&shaders as *const u32).cast()),
            setting(c"gpuav_shader_sanitizer", vk::LayerSettingTypeEXT::BOOL32, (&f32b as *const u32).cast()),
            setting(c"gpuav_shared_memory_data_race", vk::LayerSettingTypeEXT::BOOL32, (&f32b as *const u32).cast()),
            setting(c"gpuav_vertex_attribute_fetch_oob", vk::LayerSettingTypeEXT::BOOL32, (&f32b as *const u32).cast()),
        ];
        let mut lsci = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
        let mut ici = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&iexts);
        if want_val {
            ici = ici.enabled_layer_names(&layer_names);
            if want_settings {
                ici = ici.push_next(&mut lsci);
            }
        }
        let instance = vkr(unsafe { entry.create_instance(&ici, None) }, "instance")?;
        let val_messenger = if want_val {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE)
                .pfn_user_callback(Some(validation_callback));
            unsafe { du.create_debug_utils_messenger(&ci, None) }.ok()
        } else {
            None
        };
        // (Never destroyed: the device's messages to the process's end.)
        let _ = val_messenger;
        let mut book = if want_book {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let sev = vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE | vk::DebugUtilsMessageSeverityFlagsEXT::INFO | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR;
            let ci = vk::DebugUtilsMessengerCreateInfoEXT::default().message_severity(sev).message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING).pfn_user_callback(Some(crate::addrbook::callback));
            unsafe { du.create_debug_utils_messenger(&ci, None) }.ok().map(|m| (du, m))
        } else {
            None
        };
        let pdevs = vkr(unsafe { instance.enumerate_physical_devices() }, "devices")?;
        // (The device, from what main's player reports showed (ideas only, NATIVE-DESIGN.md 11):
        // one with Vulkan 1.3, a graphics and compute queue, host-memory imports
        // (VK_EXT_external_memory_host) and the modules' needed features; of
        // those the card's own driver before a layer's (a Vulkan device over another API:
        // Direct3D 12's, Metal's, a virtual machine's), one with sparse buffers (the executor's
        // mirror needs them), discrete before integrated, virtual and the CPU's last; of equal
        // rank the first the loader lists; above all one whose graphics family can show a window.
        // Each device reported with what it lacks.)
        let w32_pick = want_surface.then(|| ash::khr::win32_surface::Instance::new(&entry, &instance));
        let (best, devices) = pick_device(&instance, &pdevs, w32_pick.as_ref());
        let Some(pick) = best else { return Err(format!("no usable Vulkan device ({devices})")) };
        // (How the translated modules are given to it, decided once: `decl`.)
        let lanes = DECL.get_or_init(|| decide(&instance, pick));
        let props = unsafe { instance.get_physical_device_properties(pick) };
        if props.api_version < vk::API_VERSION_1_3 {
            return Err("the device does not offer Vulkan 1.3".into());
        }
        let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let families = queue_families(&instance, pick);
        let family = families
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .ok_or("no graphics and compute queue")? as u32;
        // Features: what the device offers of what the modules use.
        let mut s11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut s13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut s11).push_next(&mut s13);
        unsafe { instance.get_physical_device_properties2(pick, &mut p2) };
        let subgroup_size = s11.subgroup_size;
        // (32-lane subgroups required of the stages that take a size, where they are not the
        // device's only ones: `stage_info`.)
        let req32 = {
            let mut f13s = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13s);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            let can = f13s.subgroup_size_control == vk::TRUE && s13.min_subgroup_size <= 32 && s13.max_subgroup_size >= 32;
            let wanted = match std::env::var("DS_NATIVE_SUBGROUP32").ok().as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => subgroup_size != 32 || s13.min_subgroup_size != 32 || s13.max_subgroup_size != 32,
            };
            if can && wanted { s13.required_subgroup_size_stages } else { vk::ShaderStageFlags::empty() }
        };
        REQ32.store(req32.as_raw(), std::sync::atomic::Ordering::Relaxed);
        let subgroups_said = format!("subgroups of {subgroup_size} lanes by default ({} to {}), 32 required of {}", s13.min_subgroup_size, s13.max_subgroup_size, if req32.is_empty() { "no stage".to_string() } else { format!("{req32:?}") });
        let sg_ops = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT | vk::SubgroupFeatureFlags::SHUFFLE;
        let wave_sg = subgroup_size == 32
            && s13.min_subgroup_size == 32
            && s13.max_subgroup_size == 32
            && s11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
            && s11.subgroup_supported_operations.contains(sg_ops)
            && std::env::var("DS_NATIVE_WAVESG").ok().as_deref() != Some("0");
        WAVE_SG.store(wave_sg, std::sync::atomic::Ordering::Relaxed);
        let mut have11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut have12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut have13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut have = vk::PhysicalDeviceFeatures2::default().push_next(&mut have11).push_next(&mut have12).push_next(&mut have13);
        unsafe { instance.get_physical_device_features2(pick, &mut have) };
        let base = have.features;
        // The mirror's sparse buffer: the features and a queue of this family that binds.
        let sparse_ok = base.sparse_binding == vk::TRUE && base.sparse_residency_buffer == vk::TRUE && families[family as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) && props.limits.sparse_address_space_size >= SPARSE_SPACE_NEED;
        // (Sparse textures: only where unbound parts read as zero, as the zeroed parts they stand
        // for; `DS_NATIVE_SPARSE_TEXTURES=0` off.)
        let sparse_img = sparse_ok && base.sparse_residency_image2_d == vk::TRUE && props.sparse_properties.residency_non_resident_strict == vk::TRUE && std::env::var("DS_NATIVE_SPARSE_TEXTURES").ok().as_deref() != Some("0");
        let need = |ok: vk::Bool32, what: &str| if ok == vk::TRUE { Ok(()) } else { Err(format!("the device lacks {what}")) };
        need(base.shader_int64, "shaderInt64")?;
        need(base.shader_storage_image_read_without_format, "shaderStorageImageReadWithoutFormat")?;
        need(base.shader_storage_image_write_without_format, "shaderStorageImageWriteWithoutFormat")?;
        need(have12.buffer_device_address, "bufferDeviceAddress")?;
        need(have12.runtime_descriptor_array, "runtimeDescriptorArray")?;
        need(have12.descriptor_binding_partially_bound, "descriptorBindingPartiallyBound")?;
        need(have12.descriptor_binding_sampled_image_update_after_bind, "descriptorBindingSampledImageUpdateAfterBind")?;
        need(have12.descriptor_binding_storage_image_update_after_bind, "descriptorBindingStorageImageUpdateAfterBind")?;
        need(have12.timeline_semaphore, "timelineSemaphore")?;
        need(have13.dynamic_rendering, "dynamicRendering")?;
        need(have13.synchronization2, "synchronization2")?;
        let mut features = vk::PhysicalDeviceFeatures {
            shader_int64: vk::TRUE,
            shader_int16: base.shader_int16,
            image_cube_array: base.image_cube_array,
            shader_image_gather_extended: base.shader_image_gather_extended,
            shader_storage_image_read_without_format: vk::TRUE,
            shader_storage_image_write_without_format: vk::TRUE,
            fragment_stores_and_atomics: base.fragment_stores_and_atomics,
            vertex_pipeline_stores_and_atomics: base.vertex_pipeline_stores_and_atomics,
            geometry_shader: base.geometry_shader,
            sparse_binding: sparse_ok as vk::Bool32,
            sparse_residency_buffer: sparse_ok as vk::Bool32,
            sparse_residency_image2_d: sparse_img as vk::Bool32,
            sampler_anisotropy: base.sampler_anisotropy,
            depth_clamp: base.depth_clamp,
            multi_draw_indirect: base.multi_draw_indirect,
            draw_indirect_first_instance: base.draw_indirect_first_instance,
            independent_blend: base.independent_blend,
            shader_sampled_image_array_dynamic_indexing: base.shader_sampled_image_array_dynamic_indexing,
            shader_storage_image_array_dynamic_indexing: base.shader_storage_image_array_dynamic_indexing,
            // Robust buffer access (2026-12-15): the translation's bound buffers are read and
            // written past their range as the title's buffers are (a load made before its check,
            // the last dword taken whole: `rdna::translate::mem`), which main's device covered
            // with robustBufferAccess and robustness2 and native's did not, so such an access did
            // what the driver liked (GPU-assisted validation, -083634: the probes' list copy past
            // its binding). `DS_NATIVE_ROBUST=0` off (an A/B).
            robust_buffer_access: (base.robust_buffer_access == vk::TRUE && std::env::var("DS_NATIVE_ROBUST").ok().as_deref() != Some("0")) as vk::Bool32,
            ..Default::default()
        };
        let robust1 = features.robust_buffer_access == vk::TRUE;
        // (The 16-bit, non-uniform indexing and subgroup-size features the upscalers' own programs
        // use where the device has them (FSR's Vulkan path chooses its programs by what the device
        // offers), turned on with it: NATIVE-UPSCALERS.md.)
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
            .shader_draw_parameters(have11.shader_draw_parameters == vk::TRUE)
            .storage_buffer16_bit_access(have11.storage_buffer16_bit_access == vk::TRUE)
            .uniform_and_storage_buffer16_bit_access(have11.uniform_and_storage_buffer16_bit_access == vk::TRUE);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .runtime_descriptor_array(true)
            .descriptor_indexing(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_storage_image_update_after_bind(true)
            .descriptor_binding_update_unused_while_pending(have12.descriptor_binding_update_unused_while_pending == vk::TRUE)
            .shader_sampled_image_array_non_uniform_indexing(have12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE)
            .shader_storage_image_array_non_uniform_indexing(have12.shader_storage_image_array_non_uniform_indexing == vk::TRUE)
            .timeline_semaphore(true)
            // (A depth-stencil image's depth alone in a barrier, as the upscalers' libraries
            // record them: without it the validation layer refuses those barriers, run -234717.)
            .separate_depth_stencil_layouts(have12.separate_depth_stencil_layouts == vk::TRUE)
            .draw_indirect_count(have12.draw_indirect_count == vk::TRUE)
            .scalar_block_layout(have12.scalar_block_layout == vk::TRUE)
            .sampler_mirror_clamp_to_edge(have12.sampler_mirror_clamp_to_edge == vk::TRUE)
            .shader_float16(have12.shader_float16 == vk::TRUE)
            .shader_storage_buffer_array_non_uniform_indexing(have12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE);
        let cache_control = have13.pipeline_creation_cache_control == vk::TRUE;
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .maintenance4(have13.maintenance4 == vk::TRUE)
            .pipeline_creation_cache_control(cache_control)
            .subgroup_size_control(have13.subgroup_size_control == vk::TRUE)
            .compute_full_subgroups(have13.compute_full_subgroups == vk::TRUE)
            // (Where offered: Streamline's start of NGX makes private data slots without asking
            // for the feature, VUID-vkCreatePrivateDataSlot-privateData-04564 under the
            // validation layer, NATIVE-FINDINGS.md 2026-12-11.)
            .private_data(have13.private_data == vk::TRUE);
        // Optional extensions the modules may use.
        let exts = vkr(unsafe { instance.enumerate_device_extension_properties(pick) }, "device extensions")?;
        let has_ext = |n: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|x| x == n));
        let mut ext_names: Vec<*const std::ffi::c_char> = Vec::new();
        let for_store = crate::store::device_for_store();
        let mut m8 = request_maintenance8(for_store, has_ext(crate::exec::Maintenance8::NAME), &mut ext_names, || {
            crate::exec::Maintenance8::query(&instance, pick)
        });
        let maintenance8 = m8.is_some();
        // (The asking SDKs' needs, kept while the device is made: their names are in `ext_names`.)
        let mut ask_names: Vec<Needs> = Vec::new();
        let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default().fragment_shader_barycentric(true);
        // (`DS_NATIVE_BARYCENTRIC=0` and `DS_NATIVE_PARTITIONED=0`, tests: the paths of cards
        // without them (Pascal and older NVIDIA cards, Intel's) on this one: the pixel programs'
        // per-vertex inputs through generated geometry shaders, the marks' plain form.)
        let off = |n: &str| std::env::var(n).ok().as_deref() == Some("0");
        let want_bary = !off("DS_NATIVE_BARYCENTRIC") && has_ext(ash::khr::fragment_shader_barycentric::NAME) && {
            let mut f = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            f.fragment_shader_barycentric == vk::TRUE
        };
        if want_bary {
            ext_names.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr());
        }
        // (The pixel programs declare them only where the device takes them.)
        crate::compile::set_barycentric(want_bary);
        // (robustness2's robustBufferAccess2 where offered: a read past a bound buffer's range
        // gives 0 and a write there is dropped, as the title's GPU does past a V#'s records.)
        let want_r2 = robust1 && has_ext(ash::ext::robustness2::NAME) && {
            let mut q = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            q.robust_buffer_access2 == vk::TRUE
        };
        if want_r2 {
            ext_names.push(ash::ext::robustness2::NAME.as_ptr());
        }
        let want_part = !off("DS_NATIVE_PARTITIONED") && has_ext(ash::nv::shader_subgroup_partitioned::NAME);
        if want_part {
            ext_names.push(ash::nv::shader_subgroup_partitioned::NAME.as_ptr());
        }
        let mut condf = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        let want_cond = has_ext(ash::ext::conditional_rendering::NAME);
        if want_cond {
            ext_names.push(ash::ext::conditional_rendering::NAME.as_ptr());
        }
        // (A lost device's fault report, where the driver gives one.)
        let mut faultf = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        let want_fault = has_ext(ash::ext::device_fault::NAME) && {
            let mut q = vk::PhysicalDeviceFaultFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            q.device_fault == vk::TRUE
        };
        if want_fault {
            ext_names.push(ash::ext::device_fault::NAME.as_ptr());
        }
        // (The address bindings, for the book's messenger: `addrbook`.)
        let mut abr = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default().report_address_binding(true);
        let want_abr = book.is_some() && has_ext(ash::ext::device_address_binding_report::NAME) && {
            let mut q = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            q.report_address_binding == vk::TRUE
        };
        if want_abr {
            ext_names.push(ash::ext::device_address_binding_report::NAME.as_ptr());
        }
        // (Only with `DS_NATIVE_EXEC_CHECKPOINTS=1`, for a hunt: a hang or a lost device then
        // names its dispatch or draw. On by default from 2026-11-28 to 2026-12-03, they cost the
        // GPU ~5.5-7.5 ms a flip: a checkpoint after each dispatch and draw made every one wait
        // for the one before, queue 0x50's chain of small dispatches 5.3 -> 1.6 ms without them,
        // NATIVE-FINDINGS.md 2026-12-03.)
        // (Also on, `CHECKPOINTS_ASKED`, the start after a device lost in its first frames: that
        // start's report then names the draw or dispatch, 2026-12-13, a GTX 1060's loss at its
        // first frame that no path of this card's reproduced.)
        let want_ckpt = has_ext(ash::nv::device_diagnostic_checkpoints::NAME) && (std::env::var("DS_NATIVE_EXEC_CHECKPOINTS").ok().as_deref() == Some("1") || CHECKPOINTS_ASKED.load(std::sync::atomic::Ordering::Relaxed));
        if want_ckpt {
            ext_names.push(ash::nv::device_diagnostic_checkpoints::NAME.as_ptr());
        }
        let want_marker = has_ext(ash::amd::buffer_marker::NAME);
        if want_marker {
            ext_names.push(ash::amd::buffer_marker::NAME.as_ptr());
        }
        let want_ext_mem = has_ext(ash::khr::external_memory_win32::NAME);
        if want_ext_mem {
            ext_names.push(ash::khr::external_memory_win32::NAME.as_ptr());
        }
        let want_host = has_ext(ash::ext::external_memory_host::NAME);
        if want_host {
            ext_names.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        // (The native presenter's swapchain, and this process's video memory and its budget as the
        // driver counts them, where the device offers them.)
        let want_swapchain = want_surface && has_ext(ash::khr::swapchain::NAME);
        if want_swapchain {
            ext_names.push(ash::khr::swapchain::NAME.as_ptr());
        }
        // (An HDR10 swapchain's mastering metadata, where the device offers it.)
        let want_hdr_md = want_swapchain && has_ext(ash::ext::hdr_metadata::NAME);
        if want_hdr_md {
            ext_names.push(ash::ext::hdr_metadata::NAME.as_ptr());
        }
        // (Exclusive fullscreen held by the presenter's swapchain for the PC setting Fullscreen,
        // and never taken by the driver on its own for a window, where the device offers it.)
        let want_fse = want_swapchain && want_caps2 && has_ext(ash::ext::full_screen_exclusive::NAME);
        if want_fse {
            ext_names.push(ash::ext::full_screen_exclusive::NAME.as_ptr());
        }
        let memory_budget = has_ext(ash::ext::memory_budget::NAME);
        if memory_budget {
            ext_names.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        // (The device's memory as its driver reports it, ours and its own: `mem_report_line`.)
        let want_report = has_ext(ash::ext::device_memory_report::NAME) && std::env::var("DS_NATIVE_MEM_REPORT").ok().as_deref() != Some("0") && {
            let mut q = vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            q.device_memory_report == vk::TRUE
        };
        if want_report {
            ext_names.push(ash::ext::device_memory_report::NAME.as_ptr());
            let mp = unsafe { instance.get_physical_device_memory_properties(pick) };
            let bits = (0..mp.memory_heap_count as usize).filter(|&i| mp.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).fold(0u32, |a, i| a | 1 << i);
            LOCAL_HEAPS.store(bits, std::sync::atomic::Ordering::Relaxed);
        }
        let mut report_f = vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT::default().device_memory_report(true);
        // (Pageable device memory with priorities where the device offers them, `Gpu::pageable`:
        // a refused mirror block drops the command that asked, and the title then reads what it
        // never wrote, NATIVE-FINDINGS.md 2026-12-07.)
        let want_pageable = std::env::var("DS_NATIVE_PAGEABLE").ok().as_deref() != Some("0") && has_ext(ash::ext::pageable_device_local_memory::NAME) && has_ext(ash::ext::memory_priority::NAME) && {
            let mut q = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
            let mut r = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q).push_next(&mut r);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            q.pageable_device_local_memory == vk::TRUE && r.memory_priority == vk::TRUE
        };
        if want_pageable {
            ext_names.push(ash::ext::pageable_device_local_memory::NAME.as_ptr());
            ext_names.push(ash::ext::memory_priority::NAME.as_ptr());
        }
        let mut pageable_f = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default().pageable_device_local_memory(true);
        let mut priority_f = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
        let mut report_ci = vk::DeviceDeviceMemoryReportCreateInfoEXT::default().pfn_user_callback(Some(mem_report_cb));
        // (A view's lowest level, VK_EXT_image_view_min_lod, where the device offers it: textures
        // held without their top level are sampled from their second, `exec::tex_less`. Enabled
        // whatever the setting since 2026-12-12, so that Texture Detail can change in play.)
        let want_min_lod = std::env::var("DS_NATIVE_MIN_LOD").ok().as_deref() != Some("0") && has_ext(ash::ext::image_view_min_lod::NAME) && {
            let mut q = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            q.min_lod == vk::TRUE
        };
        if want_min_lod {
            ext_names.push(ash::ext::image_view_min_lod::NAME.as_ptr());
        }
        let mut min_lod_f = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
        // Graphics pipeline libraries (VK_EXT_graphics_pipeline_library with VK_KHR_pipeline_library):
        // graphics pipelines by stage, `exec::GfxLibs` (NATIVE-DESIGN.md 9 step 4), where the
        // device links them fast and lets the stages' interpolation differ.
        let (want_gpl, gpl_said) = if std::env::var("DS_NATIVE_GPL").ok().as_deref() == Some("0") {
            (false, "off (DS_NATIVE_GPL=0)".to_string())
        } else if !(has_ext(ash::khr::pipeline_library::NAME) && has_ext(ash::ext::graphics_pipeline_library::NAME)) {
            (false, "not offered by the device".to_string())
        } else if pre_turing_nvidia(&instance, pick) && std::env::var("DS_NATIVE_GPL").ok().as_deref() != Some("1") {
            // (NVIDIA before Turing (Pascal, Maxwell): whole pipelines. A GTX 1060 and a GTX 1080 Ti
            // lost their device in their first frame with pipelines by stage, the only optional part
            // both logs show on, no faulting address; not reproduced on this RTX 40 card, which
            // runs every other path of theirs. `DS_NATIVE_GPL=1` takes stages there all the same.)
            (false, "off on NVIDIA before Turing (DS_NATIVE_GPL=1 takes them)".to_string())
        } else {
            let mut q = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            let mut pp = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pp);
            unsafe { instance.get_physical_device_properties2(pick, &mut p2) };
            let (feat, fast, interp) = (q.graphics_pipeline_library == vk::TRUE, pp.graphics_pipeline_library_fast_linking == vk::TRUE, pp.graphics_pipeline_library_independent_interpolation_decoration == vk::TRUE);
            (feat && fast && interp, format!("the device's pipeline libraries: {feat}, fast linking: {fast}, independent interpolation: {interp}"))
        };
        // (The optional parts the modules may use, in the log: a player's card without one runs
        // a path this PC runs only by its switch, 2026-12-13.)
        let gpl_said = format!(
            "{gpl_said}; {subgroups_said}; fragment barycentrics: {}, partitioned subgroups: {}",
            if want_bary { "on" } else { "off (per-vertex inputs through geometry shaders)" },
            if want_part { "on" } else { "off" }
        );
        if want_gpl {
            ext_names.push(ash::khr::pipeline_library::NAME.as_ptr());
            ext_names.push(ash::ext::graphics_pipeline_library::NAME.as_ptr());
        }
        let mut gpl_f = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default().graphics_pipeline_library(true);
        // Maximal reconvergence (VK_KHR_shader_maximal_reconvergence, with the subgroup uniform
        // control flow extension it needs) where every module declares it (`decl`: on the designs
        // not checked; on this RTX 4090, with the nested blocks on, the fog fault came in 1 of 2
        // runs with it, NATIVE-FINDINGS.md 2026-12-02, NVIDIA's compiler bringing a subgroup
        // together at the merges without it).
        let want_mr = lanes.max_reconv;
        if want_mr {
            ext_names.push(ash::khr::shader_subgroup_uniform_control_flow::NAME.as_ptr());
            ext_names.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr());
        }
        let mut mr_f = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
        // VK_KHR_pipeline_binary with VK_KHR_maintenance5 (its dependency, and the capture
        // flag), where the device offers both: for the pipeline store's device (NATIVE-DESIGN.md
        // 9 step 3, `store::device_for_store`) the driver's own cache off where the driver lets
        // it be, the store holding what it would and each pipeline's data then making it alone
        // (`DS_NATIVE_DRIVER_CACHE=1` leaves it on); with `DS_NATIVE_PBIN=1` the binaries'
        // commands too (`native-gpu pipe-bench`; `DS_NATIVE_PBIN_INTERNAL=0` the driver's cache
        // off there).
        let has_m5 = has_ext(ash::khr::maintenance5::NAME);
        let bins_asked = std::env::var("DS_NATIVE_PBIN").ok().as_deref() == Some("1");
        let (pb_ok, pbin_said) = if bins_asked || for_store { unsafe { crate::pbin::supported(&instance, pick) } } else { (false, "not asked for (DS_NATIVE_PBIN, no store)".to_string()) };
        let want_pbin = pb_ok && has_m5;
        let pb_control = want_pbin && unsafe { crate::pbin::internal_cache_control(&instance, pick) };
        let pbin_internal_off = pb_control && if bins_asked { std::env::var("DS_NATIVE_PBIN_INTERNAL").ok().as_deref() == Some("0") } else { std::env::var("DS_NATIVE_DRIVER_CACHE").ok().as_deref() != Some("1") };
        // (maintenance5 also for the index buffers' sized binds where robustness2 is on: an index
        // past the title's INDEX_BUFFER_SIZE then reads 0, as on the title's GPU.)
        let want_m5 = has_m5 && (want_pbin || want_r2);
        if want_m5 {
            ext_names.push(ash::khr::maintenance5::NAME.as_ptr());
        }
        if want_pbin {
            ext_names.push(crate::pbin::NAME.as_ptr());
        }
        let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
        let mut pb_feat = crate::pbin::Features { s_type: crate::pbin::ST_FEATURES, p_next: std::ptr::null_mut(), pipeline_binaries: 1 };
        let mut pb_cache = crate::pbin::CacheControl { s_type: crate::pbin::ST_CACHE_CONTROL, p_next: std::ptr::null(), disable_internal_cache: 1 };
        let mut ucf_f = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default().shader_subgroup_uniform_control_flow(true);
        let want_stats = std::env::var("DS_NATIVE_PIPE_STATS").ok().as_deref() == Some("1") && has_ext(ash::khr::pipeline_executable_properties::NAME);
        if want_stats {
            ext_names.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
        }
        let mut stats_f = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        let import_align = {
            let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
            unsafe { instance.get_physical_device_properties2(pick, &mut p2) };
            hp.min_imported_host_pointer_alignment.max(4096)
        };
        let device_uuid = {
            let mut idp = vk::PhysicalDeviceIDProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut idp);
            unsafe { instance.get_physical_device_properties2(pick, &mut p2) };
            idp.device_uuid
        };
        let cfam = if crate::exec::ac_reserved() {
            crate::exec::ac::family(&families)
        } else if std::env::var("DS_NATIVE_SHARE_COMPUTE").ok().as_deref() == Some("1") {
            families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)).map(|i| i as u32)
        } else {
            None
        };
        // (A second queue of that family where it has one: the lanes' join, `jqueue`.)
        let cq2 = cfam.is_some_and(|c| families[c as usize].queue_count >= 2);
        // (A second queue of the graphics family for the native presenter, where it has two: its
        // presents and their copies submitted beside the executor's work, neither waiting on the
        // other's thread for the queue. Else, or with `DS_NATIVE_PRESENT_SHARED=1` (a test of
        // that path here), the presenter shares `queue` under `QUEUE_LOCK`.)
        let pq = want_swapchain && families[family as usize].queue_count >= 2 && std::env::var("DS_NATIVE_PRESENT_SHARED").ok().as_deref() != Some("1");
        // (The queues by family: native's, then an upscaler SDK's (`Extras`) after them.)
        let mut counts: Vec<(u32, u32)> = vec![(family, if pq { 2 } else { 1 })];
        if let Some(c) = cfam {
            counts.push((c, if cq2 { 2 } else { 1 }));
        }
        let mut sl_queues = ((family, 0u32), (family, 0u32));
        let mut sl_of: Option<(u32, u32)> = None;
        let mut of_said = String::new();
        let mut sl_f12: Option<Vec<vk::Bool32>> = None;
        let mut sl_f13: Option<Vec<vk::Bool32>> = None;
        let mut want_pid = false;
        // (Streamline names both buffer device address extensions, which a device must not take
        // together: the core one alone where the device has it, native's own need anyway.)
        let bda_ext = |n: &std::ffi::CStr| n == ash::ext::buffer_device_address::NAME && has_ext(ash::khr::buffer_device_address::NAME);
        let use_extras = match extras {
            Some(x) if extras_why.is_none() => {
                let lacks: Vec<String> = x.device_exts.iter().filter(|n| !has_ext(n) && !bda_ext(n)).map(|n| n.to_string_lossy().into_owned()).collect();
                let have12_b = bools12(&mut have12).to_vec();
                let have13_b = bools13(&mut have13).to_vec();
                let mut on12 = bools12(&mut f12).to_vec();
                let mut on13 = bools13(&mut f13).to_vec();
                let mut lack_f = turn_on(&x.features12, &FEATURES12, &mut on12, &have12_b);
                lack_f.extend(turn_on(&x.features13, &FEATURES13, &mut on13, &have13_b));
                let mut c = counts.clone();
                let mut add = |fam: u32, n: u32| -> u32 {
                    match c.iter_mut().find(|q| q.0 == fam) {
                        Some(q) => {
                            q.1 += n;
                            q.1 - n
                        }
                        None => {
                            c.push((fam, n));
                            0
                        }
                    }
                };
                let sl_cfam = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)).map_or(family, |i| i as u32);
                let g0 = add(family, x.graphics_queues);
                let c0 = add(sl_cfam, x.compute_queues);
                let short = c.iter().any(|&(f, n)| n > families[f as usize].queue_count);
                if props.vendor_id != x.vendor {
                    extras_why = Some(format!("the device's vendor is {:#06x}", props.vendor_id));
                } else if !lacks.is_empty() {
                    extras_why = Some(format!("the device lacks {}", lacks.join(", ")));
                } else if !lack_f.is_empty() {
                    extras_why = Some(format!("the device lacks the features {}", lack_f.join(", ")));
                } else if short {
                    extras_why = Some(format!("too few queues for {} graphics and {} compute queues more", x.graphics_queues, x.compute_queues));
                }
                // (The optical flow queue: the first family with optical flow, its first queue, a
                // family none of native's own uses; with the extension and its feature.)
                let of_family = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::OPTICAL_FLOW_NV)).map(|i| i as u32);
                let of_ok = if x.optical_flow_queues == 0 {
                    false
                } else if let Some(of) = of_family {
                    let mut off = vk::PhysicalDeviceOpticalFlowFeaturesNV::default();
                    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut off);
                    if has_ext(ash::nv::optical_flow::NAME) {
                        unsafe { instance.get_physical_device_features2(pick, &mut f2) };
                    }
                    if !has_ext(ash::nv::optical_flow::NAME) || off.optical_flow != vk::TRUE {
                        of_said = format!("; optical flow its own way (the device lacks {})", if has_ext(ash::nv::optical_flow::NAME) { "the opticalFlow feature" } else { "VK_NV_optical_flow" });
                        false
                    } else if c.iter().any(|q| q.0 == of) || x.optical_flow_queues > families[of as usize].queue_count {
                        of_said = format!("; optical flow its own way (family {of} is native's or has too few queues)");
                        false
                    } else {
                        true
                    }
                } else {
                    of_said = "; optical flow its own way (no optical flow family)".to_string();
                    false
                };
                if of_ok && extras_why.is_none() {
                    let of = of_family.unwrap_or(0);
                    c.push((of, x.optical_flow_queues));
                    sl_of = Some((of, 0));
                    of_said = format!("; {} optical flow queue(s) of family {of}", x.optical_flow_queues);
                }
                if extras_why.is_none() {
                    counts = c;
                    sl_queues = ((family, g0), (sl_cfam, c0));
                    sl_f12 = Some(on12);
                    sl_f13 = Some(on13);
                    for n in &x.device_exts {
                        // SAFETY: as the instance's names.
                        if !bda_ext(n) && !ext_names.iter().any(|&p| unsafe { std::ffi::CStr::from_ptr(p) } == n.as_c_str()) {
                            ext_names.push(n.as_ptr());
                        }
                    }
                    // (VK_NV_low_latency2 needs VK_KHR_present_id, which Streamline leaves out:
                    // added where the device has it, its feature on where it has that.)
                    // SAFETY: as the instance's names.
                    let named = |names: &[*const std::ffi::c_char], n: &std::ffi::CStr| names.iter().any(|&p| unsafe { std::ffi::CStr::from_ptr(p) } == n);
                    if named(&ext_names, ash::nv::low_latency2::NAME) && !named(&ext_names, ash::khr::present_id::NAME) && has_ext(ash::khr::present_id::NAME) {
                        ext_names.push(ash::khr::present_id::NAME.as_ptr());
                        let mut f = vk::PhysicalDevicePresentIdFeaturesKHR::default();
                        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
                        // SAFETY: the picked device of this instance.
                        unsafe { instance.get_physical_device_features2(pick, &mut f2) };
                        want_pid = f.present_id == vk::TRUE;
                    }
                    if sl_of.is_some() && !ext_names.iter().any(|&p| unsafe { std::ffi::CStr::from_ptr(p) } == ash::nv::optical_flow::NAME) {
                        ext_names.push(ash::nv::optical_flow::NAME.as_ptr());
                    }
                }
                extras_why.is_none()
            }
            _ => false,
        };
        if let Some(on) = &sl_f12 {
            bools12(&mut f12).copy_from_slice(on);
        }
        if let Some(on) = &sl_f13 {
            bools13(&mut f13).copy_from_slice(on);
        }
        // (The asking SDKs' device needs on this device: each SDK's all, turned on, else none of
        // that SDK's.)
        let mut asks_on: Vec<&'static str> = Vec::new();
        let mut want_mutable = false;
        let mutable_have = has_ext(ash::ext::mutable_descriptor_type::NAME) && {
            let mut f = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { instance.get_physical_device_features2(pick, &mut f2) };
            f.mutable_descriptor_type == vk::TRUE
        };
        let mut have10 = base;
        let have10_b = bools10(&mut have10).to_vec();
        let have12_b = bools12(&mut have12).to_vec();
        let have13_b = bools13(&mut have13).to_vec();
        for (a, ok) in asks.iter().zip(&ask_ok) {
            if !ok {
                continue;
            }
            let needs = match (a.device)(instance.handle(), pick) {
                Ok(n) => n,
                Err(e) => {
                    asks_said.push(format!("{}: not made, {e}", a.name));
                    continue;
                }
            };
            let lacks: Vec<String> = needs.exts.iter().filter(|n| !has_ext(n)).map(|n| n.to_string_lossy().into_owned()).collect();
            let mut on10 = bools10(&mut features).to_vec();
            let mut on12 = bools12(&mut f12).to_vec();
            let mut on13 = bools13(&mut f13).to_vec();
            let mut lack_f = turn_on(&needs.features10, &FEATURES10, &mut on10, &have10_b);
            lack_f.extend(turn_on(&needs.features12, &FEATURES12, &mut on12, &have12_b));
            lack_f.extend(turn_on(&needs.features13, &FEATURES13, &mut on13, &have13_b));
            if needs.mutable_descriptor_type && !mutable_have {
                lack_f.push("mutableDescriptorType".into());
            }
            if !lacks.is_empty() || !lack_f.is_empty() {
                asks_said.push(format!("{}: not made, the device lacks {}", a.name, lacks.iter().chain(&lack_f).cloned().collect::<Vec<_>>().join(", ")));
                continue;
            }
            bools10(&mut features).copy_from_slice(&on10);
            bools12(&mut f12).copy_from_slice(&on12);
            bools13(&mut f13).copy_from_slice(&on13);
            want_mutable |= needs.mutable_descriptor_type;
            for n in &needs.exts {
                // SAFETY: as the instance's names; the needs are kept alive below (`ask_names`).
                if !ext_names.iter().any(|&p| unsafe { std::ffi::CStr::from_ptr(p) } == n.as_c_str()) {
                    ext_names.push(n.as_ptr());
                }
            }
            asks_said.push(format!("{}: made, the device extensions [{}], the features [{}] [{}] [{}]{}", a.name, needs.exts.iter().map(|c| c.to_string_lossy().into_owned()).collect::<Vec<_>>().join(", "), needs.features10.join(", "), needs.features12.join(", "), needs.features13.join(", "), if needs.mutable_descriptor_type { ", mutableDescriptorType" } else { "" }));
            asks_on.push(a.name);
            ask_names.push(needs);
        }
        let mut mutable_f = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
        // (AMD's frame generation swapchain's queues, after native's and an SDK's.)
        let (fg_at, fg_queues_said) = if !want_swapchain || !WANT_FG_QUEUES.load(std::sync::atomic::Ordering::Relaxed) {
            (None, "not asked for".to_string())
        } else {
            let w32 = want_surface.then(|| ash::khr::win32_surface::Instance::new(&entry, &instance));
            // SAFETY: a family index of the picked device.
            let presents = |f: u32| w32.as_ref().is_some_and(|w| unsafe { w.get_physical_device_win32_presentation_support(pick, f) });
            match fg_queues_from(&families, &mut counts, &presents) {
                Ok(a) => (Some(a), format!("its present queue {:?}, its image acquire queue {:?}, its async compute queue {:?} (family, index)", a[0], a[1], a[2])),
                Err(e) => (None, e),
            }
        };
        // (The sparse binds' queue of its own, after every other queue is counted.)
        let (bq_at, bqueue_said) = if !sparse_ok {
            (None, "no sparse binding: no binds".to_string())
        } else if !bind_queue_on() {
            (None, "DS_NATIVE_BIND_QUEUE=0: the graphics queue".to_string())
        } else {
            match bind_queue_from(&families, &mut counts, family) {
                Some((f, i)) => (Some((f, i)), format!("a queue of its own: family {f}, index {i}")),
                None => (None, "the device has no free queue with sparse binding: the graphics queue".to_string()),
            }
        };
        let prios: Vec<Vec<f32>> = counts.iter().map(|&(_, n)| vec![1.0f32; n as usize]).collect();
        let qinfo: Vec<vk::DeviceQueueCreateInfo> = counts.iter().zip(&prios).filter(|(c, _)| c.1 > 0 && !offline()).map(|(c, p)| vk::DeviceQueueCreateInfo::default().queue_family_index(c.0).queue_priorities(p)).collect();
        let mut dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).enabled_features(&features).enabled_extension_names(&ext_names).push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        if let Some(f) = m8.as_mut() {
            dinfo = dinfo.push_next(f);
        }
        let mut r2_f = vk::PhysicalDeviceRobustness2FeaturesEXT::default().robust_buffer_access2(true);
        if want_r2 {
            dinfo = dinfo.push_next(&mut r2_f);
        }
        let mut of_f = vk::PhysicalDeviceOpticalFlowFeaturesNV::default().optical_flow(true);
        if use_extras && sl_of.is_some() {
            dinfo = dinfo.push_next(&mut of_f);
        }
        let mut pid_f = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        if use_extras && want_pid {
            dinfo = dinfo.push_next(&mut pid_f);
        }
        if want_mutable {
            dinfo = dinfo.push_next(&mut mutable_f);
        }
        if want_bary {
            dinfo = dinfo.push_next(&mut bary);
        }
        if want_cond {
            dinfo = dinfo.push_next(&mut condf);
        }
        if want_fault {
            dinfo = dinfo.push_next(&mut faultf);
        }
        if want_abr {
            dinfo = dinfo.push_next(&mut abr);
        }
        if want_mr {
            dinfo = dinfo.push_next(&mut mr_f).push_next(&mut ucf_f);
        }
        if want_gpl {
            dinfo = dinfo.push_next(&mut gpl_f);
        }
        if want_pageable {
            dinfo = dinfo.push_next(&mut pageable_f).push_next(&mut priority_f);
        }
        if want_report {
            dinfo = dinfo.push_next(&mut report_f).push_next(&mut report_ci);
        }
        if want_min_lod {
            dinfo = dinfo.push_next(&mut min_lod_f);
        }
        if want_stats {
            dinfo = dinfo.push_next(&mut stats_f);
        }
        if want_m5 {
            dinfo = dinfo.push_next(&mut m5);
        }
        if want_pbin {
            // (The extension's own structures, chained by hand.)
            pb_feat.p_next = dinfo.p_next as *mut std::ffi::c_void;
            dinfo.p_next = &pb_feat as *const crate::pbin::Features as *const std::ffi::c_void;
            if pbin_internal_off {
                pb_cache.p_next = dinfo.p_next;
                dinfo.p_next = &pb_cache as *const crate::pbin::CacheControl as *const std::ffi::c_void;
            }
        }
        let mut made_dev = None;
        match extras.filter(|_| use_extras) {
            Some(x) => (x.around_device)(&mut || made_dev = Some(unsafe { instance.create_device(pick, &dinfo, None) })),
            None => made_dev = Some(unsafe { instance.create_device(pick, &dinfo, None) }),
        }
        let device = vkr(made_dev.ok_or("the device was not made")?, "device")?;
        let (extras_on, extras_said) = match (extras, use_extras) {
            (None, _) => (false, String::new()),
            (Some(x), true) => match (x.made)(instance.handle(), device.handle(), pick, sl_queues.0, sl_queues.1, sl_of) {
                Ok(()) => (true, format!("made: {} instance and {} device extensions, {} features, {} graphics and {} compute queues more{of_said}", x.instance_exts.len(), x.device_exts.len(), x.features12.len() + x.features13.len(), x.graphics_queues, x.compute_queues)),
                Err(e) => (false, format!("made, but {e}")),
            },
            (Some(_), false) => (false, format!("not made: {}", extras_why.unwrap_or_default())),
        };
        if want_labels {
            let _ = LABEL_FNS.set(ash::ext::debug_utils::Device::new(&instance, &device));
        }
        let exec_props = want_stats.then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device));
        if !want_abr {
            if let Some((du, m)) = book.take() {
                unsafe { du.destroy_debug_utils_messenger(m, None) };
            }
        }
        let pbin = if want_pbin && bins_asked { unsafe { crate::pbin::Fns::load(&instance, pick, device.handle(), &[if want_r2 { 2 } else { robust1 as u8 }]) }.map(std::sync::Arc::new) } else { None };
        let cond = want_cond.then(|| ash::ext::conditional_rendering::Device::new(&instance, &device));
        let fault = want_fault.then(|| ash::ext::device_fault::Device::new(&instance, &device));
        let ckpt = want_ckpt.then(|| ash::nv::device_diagnostic_checkpoints::Device::new(&instance, &device));
        let marker = want_marker.then(|| ash::amd::buffer_marker::Device::new(&instance, &device));
        let ext_mem = want_ext_mem.then(|| ash::khr::external_memory_win32::Device::new(&instance, &device));
        let ext_host = want_host.then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
        let queue = if offline() { vk::Queue::null() } else { unsafe { device.get_device_queue(family, 0) } };
        let pqueue = pq.then(|| unsafe { device.get_device_queue(family, 1) });
        // SAFETY: queues the device was made with (`fg_queues_from`).
        let fg_queues = fg_at.map(|a| a.map(|(f, i)| (f, i, unsafe { device.get_device_queue(f, i) })));
        // (The window's surface and the swapchain's functions: an upscaler SDK's proxies of them
        // where it took the device (its hooks of the presents), else the loader's.)
        let (surface_i, win32_i, swapchain_d, hdr_md, fse) = match extras.filter(|_| extras_on) {
            Some(x) => {
                let (gipa, gdpa) = x.proxies;
                let ih = instance.handle();
                // SAFETY: the SDK's loader functions, alive for the process; its own
                // vkGetDeviceProcAddr for that name, its vkGetInstanceProcAddr for the rest.
                let sl_entry = unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa }) };
                let sl_inst = unsafe { ash::Instance::load_with(|name| if name == c"vkGetDeviceProcAddr" { gdpa as *const std::ffi::c_void } else { std::mem::transmute::<vk::PFN_vkVoidFunction, *const std::ffi::c_void>(gipa(ih, name.as_ptr())) }, ih) };
                (want_surface.then(|| ash::khr::surface::Instance::new(&sl_entry, &sl_inst)), want_surface.then(|| ash::khr::win32_surface::Instance::new(&sl_entry, &sl_inst)), want_swapchain.then(|| ash::khr::swapchain::Device::new(&sl_inst, &device)), want_hdr_md.then(|| ash::ext::hdr_metadata::Device::new(&sl_inst, &device)), want_fse.then(|| ash::ext::full_screen_exclusive::Device::new(&sl_inst, &device)))
            }
            None => (want_surface.then(|| ash::khr::surface::Instance::new(&entry, &instance)), want_surface.then(|| ash::khr::win32_surface::Instance::new(&entry, &instance)), want_swapchain.then(|| ash::khr::swapchain::Device::new(&instance, &device)), want_hdr_md.then(|| ash::ext::hdr_metadata::Device::new(&instance, &device)), want_fse.then(|| ash::ext::full_screen_exclusive::Device::new(&instance, &device))),
        };
        // SAFETY: the SDK's vkGetDeviceProcAddr with this device; the name's function's type.
        let wait_idle_proxy = extras.filter(|_| extras_on).and_then(|x| unsafe { (x.proxies.1)(device.handle(), c"vkDeviceWaitIdle".as_ptr()) }).map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkDeviceWaitIdle>(f) });
        let cqueue = cfam.map(|c| unsafe { device.get_device_queue(c, 0) });
        let jqueue = cfam.filter(|_| cq2).map(|c| unsafe { device.get_device_queue(c, 1) });
        // SAFETY: a queue the device was made with (`bind_queue_from` took it in `counts`).
        let bqueue = bq_at.filter(|_| !offline()).map(|(f, i)| unsafe { device.get_device_queue(f, i) });
        if let Ok(mut v) = QUEUE_NAMES.lock() {
            use ash::vk::Handle;
            v.clear();
            v.extend([(Some(queue), Q_EXEC), (pqueue, "the presenter's queue"), (cqueue, Q_COMPUTE), (jqueue, Q_JOIN), (bqueue, Q_BIND)].into_iter().filter_map(|(q, n)| q.map(|q| (q.as_raw(), n))));
            if let Some(f) = &fg_queues {
                v.extend([(f[0].2.as_raw(), "AMD frame generation's present queue"), (f[1].2.as_raw(), "AMD frame generation's image acquire queue"), (f[2].2.as_raw(), "AMD frame generation's async compute queue")]);
            }
        }
        let share_families: Vec<u32> = cfam.map_or(Vec::new(), |c| vec![family, c]);
        let mem = unsafe { instance.get_physical_device_memory_properties(pick) };
        LOCAL_TYPES.store((0..mem.memory_type_count).filter(|&i| mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).fold(0, |m, i| m | 1 << i), std::sync::atomic::Ordering::Relaxed);
        let _ = REFUSE_PAST.set(std::env::var("DS_NATIVE_VRAM_REFUSE_MIB").ok().and_then(|v| v.parse::<u64>().ok()).filter(|_| memory_budget).map(|m| (Budget { instance: instance.clone(), pdev: pick, on: true }, m << 20)));
        // The heap.
        let bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(nabi::HEAP_SAMPLED).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(HEAP_SAMPLED_MAX).stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default().binding(nabi::HEAP_STORAGE).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(HEAP_STORAGE_MAX).stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default().binding(nabi::HEAP_SAMPLERS).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(HEAP_SAMPLERS_MAX).stage_flags(vk::ShaderStageFlags::ALL),
        ];
        let flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND; 3];
        let mut finfo = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let heap_layout = vkr(
            unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).bindings(&bindings).push_next(&mut finfo), None) },
            "heap layout",
        )?;
        let sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: HEAP_SAMPLED_MAX },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: HEAP_STORAGE_MAX },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: HEAP_SAMPLERS_MAX },
        ];
        let heap_pool = vkr(unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(1).pool_sizes(&sizes), None) }, "heap pool")?;
        let layouts = [heap_layout];
        let heap_set = vkr(unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(heap_pool).set_layouts(&layouts)) }, "heap set")?[0];
        let cmd_pool = if offline() { Ok(vk::CommandPool::null()) } else { unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) } };
        let cmd_pool = vkr(cmd_pool, "command pool")?;
        let (gfx_libs, gpl_said) = if want_gpl {
            match crate::exec::GfxLibs::new(&device, heap_layout, props.vendor_id == 0x1002) {
                Ok(l) => (Some(std::sync::Arc::new(l)), gpl_said),
                Err(e) => (None, format!("{gpl_said}; their layout not made: {e}")),
            }
        } else {
            (None, gpl_said)
        };
        let m5_fns = (want_m5 && want_r2).then(|| ash::khr::maintenance5::Device::new(&instance, &device));
        Ok(Gpu { maintenance8, _entry: entry, instance, pdev: pick, device, queue, family, cqueue, jqueue, bqueue, bqueue_said, share_families, name, devices, driver_id: format!("{:08x}-{}{}", props.driver_version, props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>(), format!("{}{}", if want_r2 { "-r2" } else if robust1 { "-r1" } else { "" }, if req32.is_empty() { String::new() } else { format!("-s{:x}", req32.as_raw()) })), subgroup_size, sparse: sparse_ok, sparse_space: props.limits.sparse_address_space_size, sparse_strict: sparse_ok && props.sparse_properties.residency_non_resident_strict == vk::TRUE, sparse_image: sparse_img, partitioned: want_part, ext_host, import_align, max_reconv: want_mr, draw_params: have11.shader_draw_parameters == vk::TRUE, mem, heap_layout, heap_pool, heap_set, cmd_pool, cond, fault, ckpt, marker, sampler_aniso: base.sampler_anisotropy == vk::TRUE, min_lod: want_min_lod, mirror_clamp: have12.sampler_mirror_clamp_to_edge == vk::TRUE, ext_mem, device_uuid, pcache: vk::PipelineCache::null(), pcache_path: None, pcache_dirty: std::sync::atomic::AtomicBool::new(false), pcache_saver: std::sync::Mutex::new(None), surface_i, win32_i, swapchain_d, hdr_md, fse, extras_on, extras_said, asks_on, asks_said, wait_idle_proxy, pqueue, fg_queues, fg_queues_said, memory_budget, pageable: want_pageable, robust: if want_r2 { 2 } else { robust1 as u8 }, m5: m5_fns, pbin, pbin_internal_off, pbin_said, cache_control, store: None, gfx_libs, gpl_said, book, exec_props })
    }

    /// vkDeviceWaitIdle, through an upscaler SDK's proxy where it has the device (`Extras`: its
    /// hooks list it).
    pub fn device_idle(&self) -> Result<(), vk::Result> {
        match self.wait_idle_proxy {
            // SAFETY: the SDK's vkDeviceWaitIdle for this device.
            Some(f) => unsafe { f(self.device.handle()) }.result(),
            None => unsafe { self.device.device_wait_idle() },
        }
    }

    /// Whether the driver reports the device's address bindings to the book (`addrbook`).
    pub fn book_on(&self) -> bool {
        self.book.is_some()
    }

    /// The video memory budget's probe, for another thread (`Budget`).
    pub fn budget(&self) -> Budget {
        Budget { instance: self.instance.clone(), pdev: self.pdev, on: self.memory_budget }
    }

    pub(crate) fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        memory_type_in(&self.mem, bits, want)
    }

    /// A device-local memory type among `bits`.
    pub fn device_memory_type(&self, bits: u32) -> Option<u32> {
        self.memory_type(bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    /// `ai` with `prio` (the top priority) where memory has priorities (`pageable`): what a full
    /// card's driver moves to system memory last.
    pub fn top_priority<'a>(&self, ai: vk::MemoryAllocateInfo<'a>, prio: &'a mut vk::MemoryPriorityAllocateInfoEXT<'a>) -> vk::MemoryAllocateInfo<'a> {
        if self.pageable {
            ai.push_next(prio)
        } else {
            ai
        }
    }

    /// A memory type of system memory among `bits`, where an allocation the driver refuses for
    /// want of video memory is taken instead (`or_system`); None where there is none or the
    /// fallback is off (`DS_NATIVE_VRAM_FALLBACK=0`).
    pub fn system_memory_type(&self, bits: u32) -> Option<u32> {
        if fallback_on() {
            system_type_in(&self.mem, bits)
        } else {
            None
        }
    }


    /// A buffer usable as storage and by device address; host-visible and
    /// mapped when `host`.
    #[track_caller]
    pub fn buffer(&self, size: u64, host: bool) -> Result<Buffer, String> {
        self.buffer_usage(size, host, vk::BufferUsageFlags::empty())
    }

    /// A buffer as `buffer` makes it, with `extra` usage beside (the guard's
    /// scratch: indirect commands read it).
    #[track_caller]
    pub fn buffer_usage(&self, size: u64, host: bool, extra: vk::BufferUsageFlags) -> Result<Buffer, String> {
        let want = if host { vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT } else { vk::MemoryPropertyFlags::DEVICE_LOCAL };
        self.buffer_in(size, want, host, extra)
    }

    /// A buffer as `buffer(_, true)` makes it, in cached host memory where there is such a type
    /// (whether it is): for what the CPU reads back. `buffer`'s first host-visible coherent type
    /// is the write-combined one here, read one uncached access at a time (~110 ns a dword: the
    /// write-backs' gather ring cost the guest thread 1-3.6 s a gather, NATIVE-FINDINGS.md
    /// 2026-12-04 morning).
    #[track_caller]
    pub fn buffer_cached(&self, size: u64) -> Result<(Buffer, bool), String> {
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED;
        match self.buffer_in(size, want, true, vk::BufferUsageFlags::empty()) {
            Ok(b) => Ok((b, true)),
            Err(_) => Ok((self.buffer(size, true)?, false)),
        }
    }

    /// A mapped buffer in video memory that the CPU writes across the bus (without a resizable
    /// BAR, a small heap of its own), when there is such a memory type with room. The shaders
    /// then read it at video memory's speed: in system memory every read crosses the bus. For
    /// what the CPU only writes, front to back (write-combined: reading it back is slow).
    #[track_caller]
    pub fn buffer_vram_mapped(&self, size: u64) -> Result<Buffer, String> {
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        self.buffer_in(size, want, true, vk::BufferUsageFlags::empty())
    }

    /// A buffer in system memory (host-visible, never a device-local type, not mapped), left out
    /// of the live census (`buf_note`, whose unmapped buffers are video memory's): what the GPU
    /// copies an image's content into and back from (`Exec::page_out`), freed by the executor.
    #[track_caller]
    pub fn buffer_system(&self, size: u64) -> Result<Buffer, String> {
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let b = self.buffer_avoiding(size, hv, vk::MemoryPropertyFlags::DEVICE_LOCAL, false, vk::BufferUsageFlags::empty())?;
        buf_note(b.memory, false, 0, false, None);
        Ok(b)
    }

    /// The memory type of a copy buffer in system memory (host-visible, never device-local, as
    /// `buffer_system`'s): the blocks pages are copied into, made on a thread of their own
    /// (`exec::images::PageArena`). Found with a probe buffer: a buffer's memory types depend on
    /// its usage and flags alone.
    pub fn system_copy_type(&self, usage: vk::BufferUsageFlags) -> Option<u32> {
        let ci = vk::BufferCreateInfo::default().size(1 << 16).usage(usage);
        let ci = if self.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share_families) } else { ci };
        let b = unsafe { self.device.create_buffer(&ci, None) }.ok()?;
        let req = unsafe { self.device.get_buffer_memory_requirements(b) };
        unsafe { self.device.destroy_buffer(b, None) };
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        (0..self.mem.memory_type_count).find(|&i| {
            let f = self.mem.memory_types[i as usize].property_flags;
            req.memory_type_bits & (1 << i) != 0 && f.contains(hv) && !f.intersects(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
    }

    /// Where the record ring of `ring` bytes goes on this device (`rec_place`), by the memory
    /// types a buffer with `buffer`'s usage can take (a probe buffer, as `system_copy_type`).
    pub fn rec_ring_place(&self, ring: u64) -> RecPlace {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::UNIFORM_BUFFER;
        let ci = vk::BufferCreateInfo::default().size(1 << 16).usage(usage);
        let ci = if self.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share_families) } else { ci };
        let Ok(b) = (unsafe { self.device.create_buffer(&ci, None) }) else { return RecPlace::Copy("the probe buffer was refused") };
        let req = unsafe { self.device.get_buffer_memory_requirements(b) };
        unsafe { self.device.destroy_buffer(b, None) };
        let heaps = self.budget().heaps();
        rec_place(&self.mem, heaps.as_deref(), req.memory_type_bits, ring)
    }

    /// A mapped buffer of `size` bytes in memory type `mt` (`rec_ring_place`'s: device-local,
    /// host-visible, coherent), as `buffer` makes one, never taken in system memory in its place:
    /// the record ring the CPU writes in place. The CPU only writes it (write-combined).
    #[track_caller]
    pub fn buffer_rec(&self, size: u64, mt: u32) -> Result<Buffer, String> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::UNIFORM_BUFFER;
        let ci = vk::BufferCreateInfo::default().size(size.max(4)).usage(usage);
        let ci = if self.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share_families) } else { ci };
        let buffer = vkr(unsafe { self.device.create_buffer(&ci, None) }, "buffer")?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        if mt >= self.mem.memory_type_count || req.memory_type_bits & (1 << mt) == 0 || !self.mem.memory_types[mt as usize].property_flags.contains(want) {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err("the record ring's memory type does not take the buffer".into());
        }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let memory = match vkr(alloc(&self.device, &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut flags)), "memory") {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        vkr(unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }, "bind")?;
        let at = std::panic::Location::caller();
        buf_note(memory, true, req.size, true, Some(at));
        crate::addrbook::name_of(buffer, || crate::addrbook::Name::Buffer { bytes: req.size, at });
        crate::addrbook::name_of(memory, || crate::addrbook::Name::Buffer { bytes: req.size, at });
        let address = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let ptr = vkr(unsafe { self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }, "map")? as *mut u8;
        Ok(Buffer { buffer, memory, address, size, ptr })
    }

    #[track_caller]
    fn buffer_in(&self, size: u64, want: vk::MemoryPropertyFlags, map: bool, extra: vk::BufferUsageFlags) -> Result<Buffer, String> {
        self.buffer_avoiding(size, want, vk::MemoryPropertyFlags::empty(), map, extra)
    }

    /// `buffer_in` in a memory type with `want` and none of `avoid`.
    #[track_caller]
    fn buffer_avoiding(&self, size: u64, want: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags, map: bool, extra: vk::BufferUsageFlags) -> Result<Buffer, String> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::UNIFORM_BUFFER | extra;
        let ci = vk::BufferCreateInfo::default().size(size.max(4)).usage(usage);
        let ci = if self.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share_families) } else { ci };
        let buffer = vkr(unsafe { self.device.create_buffer(&ci, None) }, "buffer")?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let pick = |want: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags| (0..self.mem.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(want) && !self.mem.memory_types[i as usize].property_flags.intersects(avoid));
        let Some(mt) = pick(want, avoid) else {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Err("no memory type".into());
        };
        // (Refused for want of video memory, a buffer meant for it is taken in system memory with
        // the rest of what it wants: `or_system`.)
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let sys = if want.contains(local) && fallback_on() { pick(want & !local, avoid | local | vk::MemoryPropertyFlags::LAZILY_ALLOCATED | vk::MemoryPropertyFlags::PROTECTED) } else { None };
        let made = or_system(Refused::Buffer, req.size, mt, sys, |t| {
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            alloc(&self.device, &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t).push_next(&mut flags))
        });
        let (memory, in_sys) = match vkr(made, "memory") {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        vkr(unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }, "bind")?;
        // (Counted for the memory line, the large ones named once each: `BUF_CENSUS`. One taken
        // in system memory, unmapped, is left out of video memory's count.)
        let at = std::panic::Location::caller();
        if !in_sys || map {
            buf_note(memory, map, req.size, true, Some(at));
        }
        crate::addrbook::name_of(buffer, || crate::addrbook::Name::Buffer { bytes: req.size, at });
        crate::addrbook::name_of(memory, || crate::addrbook::Name::Buffer { bytes: req.size, at });
        let address = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let ptr = if map { vkr(unsafe { self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }, "map")? as *mut u8 } else { std::ptr::null_mut() };
        Ok(Buffer { buffer, memory, address, size, ptr })
    }

    /// Host memory [ptr, ptr + size) (`import_align`ed, committed) imported as a buffer the GPU
    /// reads and writes in place, by device address and as a copy source or target
    /// (VK_EXT_external_memory_host). `ptr` is kept as the buffer's pointer; nothing is mapped.
    /// Freed with `free_buffer`, after the GPU's last use of it; the host memory must stay
    /// committed until then.
    pub fn import_host(&self, ptr: u64, size: u64) -> Result<Buffer, String> {
        self.host_importer().ok_or("VK_EXT_external_memory_host not available")?.import(ptr, size)
    }

    /// The device's part of `import_host` for another thread (none without the extension): alone
    /// mode's imports are made on a worker of their own.
    pub fn host_importer(&self) -> Option<HostImporter> {
        Some(HostImporter { device: self.device.clone(), ext: self.ext_host.clone()?, align: self.import_align, share_families: self.share_families.clone(), mem: self.mem })
    }

    pub fn free_buffer(&self, b: Buffer) {
        free_buffer_on(&self.device, b);
    }

    /// The pipeline layout of a native module: set 0 its own bindings
    /// (storage and uniform buffers), set 1 the heap, the push constants.
    pub fn module_layout(&self, bindings: &[rdna::translate::Binding]) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout), String> {
        module_layout_on(&self.device, self.heap_layout, bindings)
    }

    /// A descriptor set of `layout` with these storage or uniform buffers
    /// bound (binding, type, buffer, bytes), and its pool (freed with it).
    pub fn buffer_set(&self, layout: vk::DescriptorSetLayout, binds: &[(u32, vk::DescriptorType, vk::Buffer, u64)]) -> Result<(vk::DescriptorPool, vk::DescriptorSet), String> {
        let sizes = [
            // (32: the graphics libraries' shared set 0, `exec::GfxLibs`.)
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 32 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 4 },
        ];
        let pool = vkr(unsafe { self.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }, "set pool")?;
        let layouts = [layout];
        let set = vkr(unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) }, "set")?[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = binds.iter().map(|&(_, _, b, n)| [vk::DescriptorBufferInfo { buffer: b, offset: 0, range: n }]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = binds.iter().zip(&infos).map(|(&(bnd, ty, _, _), info)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(bnd).descriptor_type(ty).buffer_info(info)).collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok((pool, set))
    }

    /// A compute pipeline from a native module, and the driver's time to make it (through the
    /// store when there is one, keyed by the code alone: the executor's own pipelines, each
    /// code with its one layout).
    pub fn compute_pipeline(&self, spirv: &[u32], layout: vk::PipelineLayout) -> Result<(vk::Pipeline, std::time::Duration), String> {
        let spirv = device_code(spirv);
        let sm = vkr(unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv), None) }, "shader module")?;
        let stage = stage_info(vk::ShaderStageFlags::COMPUTE, sm);
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let t = std::time::Instant::now();
        let r = match &self.store {
            Some(s) => {
                let mut k = crate::store::Key::new(b"i1");
                k.words(&spirv);
                s.make(&self.device, 'i', k.get(), &|cache, flags| {
                    let mut i = info[0];
                    i.flags = flags;
                    unsafe { self.device.create_compute_pipelines(cache, &[i], None) }.map(|v| v[0]).map_err(|(_, e)| e)
                })
                .map(|(p, _)| p)
            }
            None => {
                self.pcache_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
                unsafe { self.device.create_compute_pipelines(self.pcache, &info, None) }.map(|v| v[0]).map_err(|(_, e)| e)
            }
        };
        let dt = t.elapsed();
        unsafe { self.device.destroy_shader_module(sm, None) };
        match r {
            Ok(p) => Ok((p, dt)),
            Err(e) => Err(format!("compute pipeline: {e:?}")),
        }
    }

    /// A graphics pipeline from a native vertex (NGG) and pixel module
    /// (dynamic rendering: the colour formats per target, a depth format if
    /// any), with the state that is not yet the title's (triangle lists, no
    /// culling, no blending, depth tested and written, viewport and scissor
    /// dynamic), and the driver's time to make it. The vertex stage fetches
    /// its own vertices: no vertex input state.
    pub fn graphics_pipeline(&self, vs: &[u32], ps: &[u32], layout: vk::PipelineLayout, colors: &[vk::Format], depth: Option<vk::Format>) -> Result<(vk::Pipeline, std::time::Duration), String> {
        let (vs, ps) = (device_code(vs), device_code(ps));
        let vm = vkr(unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs), None) }, "vertex module")?;
        let pm = match unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&ps), None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_shader_module(vm, None) };
                return Err(format!("pixel module: {e:?}"));
            }
        };
        let stages = [
            stage_info(vk::ShaderStageFlags::VERTEX, vm),
            stage_info(vk::ShaderStageFlags::FRAGMENT, pm),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(depth.is_some()).depth_write_enable(depth.is_some()).depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
        let att: Vec<vk::PipelineColorBlendAttachmentState> = colors.iter().map(|_| vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)).collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(colors).depth_attachment_format(depth.unwrap_or(vk::Format::UNDEFINED));
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rendering)];
        let t = std::time::Instant::now();
        let r = unsafe { self.device.create_graphics_pipelines(self.pcache, &info, None) };
        self.pcache_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        let dt = t.elapsed();
        unsafe {
            self.device.destroy_shader_module(vm, None);
            self.device.destroy_shader_module(pm, None);
        }
        match r {
            Ok(v) => Ok((v[0], dt)),
            Err((_, e)) => Err(format!("graphics pipeline: {e:?}")),
        }
    }

    /// The colour format a target of this SPI_SHADER_COL_FORMAT export
    /// format and number class (0 float, 1 sint, 2 uint) can take.
    pub fn export_format(export: u8, class: u8) -> Option<vk::Format> {
        use vk::Format as F;
        Some(match (export, class) {
            (0, _) => return None,
            (1, 2) => F::R32_UINT,
            (1, 1) => F::R32_SINT,
            (1, _) => F::R32_SFLOAT,
            (2 | 3, 2) => F::R32G32_UINT,
            (2 | 3, 1) => F::R32G32_SINT,
            (2 | 3, _) => F::R32G32_SFLOAT,
            (4, _) => F::R16G16B16A16_SFLOAT,
            (5, _) => F::R16G16B16A16_UNORM,
            (6, _) => F::R16G16B16A16_SNORM,
            (7, _) => F::R16G16B16A16_UINT,
            (8, _) => F::R16G16B16A16_SINT,
            (9, 2) => F::R32G32B32A32_UINT,
            (9, 1) => F::R32G32B32A32_SINT,
            (9, _) => F::R32G32B32A32_SFLOAT,
            _ => return None,
        })
    }

    /// A 2D image (one level, one layer) in device memory, sampled and
    /// copied into (and storage when `storage`).
    pub fn image_2d(&self, width: u32, height: u32, format: vk::Format, storage: bool) -> Result<Image, String> {
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        if storage {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let ci = if self.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share_families) } else { ci };
        let image = vkr(unsafe { self.device.create_image(&ci, None) }, "image")?;
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        let mt = self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no memory type for an image")?;
        let memory = vkr(unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) }, "image memory")?;
        vkr(unsafe { self.device.bind_image_memory(image, memory, 0) }, "bind image")?;
        Ok(Image { image, memory, format, width, height })
    }

    /// Copies tightly packed texels into `img` and leaves it in `layout`.
    pub fn upload_image(&self, img: &Image, bytes: &[u8], layout: vk::ImageLayout) -> Result<(), String> {
        let staging = self.buffer(bytes.len() as u64, true)?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr, bytes.len()) };
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let r = self.run(|d, cb| unsafe {
            let to_dst = vk::ImageMemoryBarrier::default().image(img.image).subresource_range(range).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_dst]);
            let copy = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: img.width, height: img.height, depth: 1 });
            d.cmd_copy_buffer_to_image(cb, staging.buffer, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
            let to_use = vk::ImageMemoryBarrier::default().image(img.image).subresource_range(range).old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(layout).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[to_use]);
        });
        self.free_buffer(staging);
        r
    }

    /// A 2D view of `img` in `format` with these component swizzles.
    pub fn view_2d(&self, img: &Image, format: vk::Format, components: vk::ComponentMapping, storage: bool) -> Result<vk::ImageView, String> {
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if storage { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::SAMPLED });
        let ci = vk::ImageViewCreateInfo::default().image(img.image).view_type(vk::ImageViewType::TYPE_2D).format(format).components(if storage { vk::ComponentMapping::default() } else { components }).subresource_range(range).push_next(&mut usage);
        vkr(unsafe { self.device.create_image_view(&ci, None) }, "image view")
    }

    /// The sampler an S# describes (`compare`: for depth-compare instructions),
    /// as the translated renderer reads S#s (main's `gpu::images::sampler`):
    /// anisotropic where the S# asks for it or the player's texture filtering
    /// (`aniso_pc`, main's `ANISO`: 0 the title's own) raises the title's
    /// mipmapped linear samplers, mirror-once as mirror-clamp, and a sampler
    /// without mip filtering held to its base level. (Without these the
    /// executor's surface textures came out softer than main's: the packed
    /// G-buffer's fine detail 7-13% weaker.) `bias16`: the upscalers' texture bias added to the
    /// same surface samplers' own, in 1/16 steps (0 without an upscaler).
    pub fn sampler_from(&self, s: &[u32; 4], compare: bool, aniso_pc: u32, bias16: i32) -> Result<vk::Sampler, String> {
        let b = |v: u32, lo: u32, n: u32| (v >> lo) & ((1 << n) - 1);
        let mirror_once = if self.mirror_clamp { vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE } else { vk::SamplerAddressMode::MIRRORED_REPEAT };
        let addr = |m: u32| match m {
            0 => vk::SamplerAddressMode::REPEAT,
            1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            2 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            3 => mirror_once,
            4 | 6 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            _ => mirror_once,
        };
        let filt = |m: u32| if m & 1 != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let mip = b(s[2], 26, 2);
        let border = match b(s[3], 30, 2) {
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        };
        let lod_bias = ((b(s[2], 0, 14) << 18) as i32 >> 18) as f32 / 256.0;
        // (`DS_CMP_ALWAYS=1`, diagnosis, as main's: every comparison passes, so depth-compare
        // samples read 1: no shadow from any shadow map.)
        static ALWAYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let always = *ALWAYS.get_or_init(|| std::env::var("DS_CMP_ALWAYS").ok().as_deref() == Some("1"));
        let cmp = match if always { 7 } else { b(s[0], 12, 3) } {
            1 => vk::CompareOp::LESS,
            2 => vk::CompareOp::EQUAL,
            3 => vk::CompareOp::LESS_OR_EQUAL,
            4 => vk::CompareOp::GREATER,
            5 => vk::CompareOp::NOT_EQUAL,
            6 => vk::CompareOp::GREATER_OR_EQUAL,
            7 => vk::CompareOp::ALWAYS,
            _ => vk::CompareOp::NEVER,
        };
        let aniso = b(s[0], 9, 3);
        // (The title's surface textures: mipmapped, filtered linearly, not compared.)
        let surface = !compare && mip == 2 && b(s[2], 22, 2) >= 1 && b(s[2], 20, 2) >= 1;
        let raise = aniso_pc > 1 && surface;
        let lod_bias = lod_bias + if surface { bias16 as f32 / 16.0 } else { 0.0 };
        let min_lod = b(s[1], 0, 12) as f32 / 256.0;
        let max_lod = b(s[1], 12, 12) as f32 / 256.0;
        let ci = vk::SamplerCreateInfo::default()
            .mag_filter(filt(b(s[2], 20, 2)))
            .min_filter(filt(b(s[2], 22, 2)))
            .mipmap_mode(if mip == 2 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .address_mode_u(addr(b(s[0], 0, 3)))
            .address_mode_v(addr(b(s[0], 3, 3)))
            .address_mode_w(addr(b(s[0], 6, 3)))
            .mip_lod_bias(lod_bias.clamp(-15.0, 15.0))
            .anisotropy_enable(self.sampler_aniso && ((aniso > 0 && b(s[2], 22, 2) >= 2) || raise))
            .max_anisotropy(((1u32 << aniso.min(4)) as f32).max(if raise { aniso_pc as f32 } else { 1.0 }))
            .compare_enable(compare)
            .compare_op(cmp)
            .min_lod(min_lod)
            .max_lod(if mip == 0 { min_lod + 0.25 } else { max_lod.max(min_lod) })
            .border_color(border);
        vkr(unsafe { self.device.create_sampler(&ci, None) }, "sampler")
    }

    /// Puts a view or sampler into the heap at `index` (`HEAP_SAMPLED`,
    /// `HEAP_STORAGE` or `HEAP_SAMPLERS`).
    pub fn heap_put(&self, binding: u32, index: u32, view: vk::ImageView, sampler: vk::Sampler) {
        heap_write(&self.device, self.heap_set, binding, index, view, sampler);
    }

    /// Puts `view` at `count` indices of the sampled or storage heap from `from` (`heap_fill`).
    pub fn heap_fill(&self, binding: u32, from: u32, count: u32, view: vk::ImageView) {
        heap_fill(&self.device, self.heap_set, binding, from, count, view);
    }

    fn check_mirror_space(sparse: bool, space: u64, size: u64) -> Result<(), String> {
        if space < SPARSE_SPACE_NEED.max(size) {
            return Err(format!("the graphics card offers {} GiB of sparse address space and the game's memory needs {} GiB", space >> 30, SPARSE_SPACE_NEED.max(size) >> 30));
        }
        if !sparse {
            return Err("the graphics card has no sparse buffers, which the game's memory needs".into());
        }
        Ok(())
    }

    /// A mirror of guest bytes [base, base + size) (sparse binding needed).
    pub fn mirror(&self, base: u64, size: u64) -> Result<Mirror, String> {
        Self::check_mirror_space(self.sparse, self.sparse_space, size)?;
        // (Index buffers and indirect arguments are read from it too.)
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER;
        // (And COND_EXEC's words: conditional rendering reads them.)
        if self.cond.is_some() {
            usage |= vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT;
        }
        let ci = vk::BufferCreateInfo::default().size(size).usage(usage).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        let ci = if self.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share_families) } else { ci };
        let buffer = vkr(unsafe { self.device.create_buffer(&ci, None) }, "mirror buffer")?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_type = self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no memory type for the mirror")?;
        let sys_type = self.system_memory_type(req.memory_type_bits);
        SPARSE_SYS[0].store(sys_type.unwrap_or(u32::MAX), std::sync::atomic::Ordering::Relaxed);
        let address = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let pages = size.div_ceil(req.alignment);
        Ok(Mirror { buffer, address, base, size, page: req.alignment, mem_type, sys_type, blocks: Vec::new(), next: MIRROR_BLOCK, bound: vec![0; pages.div_ceil(64) as usize], pending: PendingBinds::default(), pages: 0, slot: std::collections::HashMap::new(), live: Vec::new(), free_by: Vec::new(), fill: None, block_bufs: Vec::new(), marks: None, zero: Vec::new(), limbo: Default::default(), limbo_bits: Vec::new() })
    }

    /// The written-bit map of `size` bytes made sparse (`MarksMap`), its bytes from `dense_from`
    /// on bound at the next bind; `window` the guest address its first bit word starts at. None
    /// where the device does not read unbound pages as zeros or the map is to stay dense
    /// (`DS_NATIVE_SPARSE_MARKS=0`).
    #[track_caller]
    pub fn marks_map(&self, size: u64, dense_from: u64, window: u64) -> Result<Option<MarksMap>, String> {
        if !self.sparse_strict || std::env::var("DS_NATIVE_SPARSE_MARKS").ok().as_deref() == Some("0") {
            return Ok(None);
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER;
        let ci = vk::BufferCreateInfo::default().size(size).usage(usage).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        let ci = if self.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share_families) } else { ci };
        let buffer = vkr(unsafe { self.device.create_buffer(&ci, None) }, "written-bit map buffer")?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let Some(mem_type) = self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else {
            unsafe { self.device.destroy_buffer(buffer, None) };
            return Ok(None);
        };
        let pages = size.div_ceil(req.alignment);
        let sys_type = self.system_memory_type(req.memory_type_bits);
        SPARSE_SYS[1].store(sys_type.unwrap_or(u32::MAX), std::sync::atomic::Ordering::Relaxed);
        let mut m = MarksMap { buffer, size, window, page: req.alignment, mem_type, sys_type, blocks: Vec::new(), next: MARKS_BLOCK, bound: vec![0; pages.div_ceil(64) as usize], pending: PendingBinds::default(), fills: Vec::new(), bytes: 0, slot: std::collections::HashMap::new(), free: Vec::new(), tail: dense_from, given_back: 0 };
        m.cover(self, dense_from, size)?;
        Ok(Some(m))
    }

    /// Records with `f`, submits and waits.
    pub fn run(&self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<(), String> {
        let cb = vkr(unsafe { self.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.cmd_pool).command_buffer_count(1)) }, "command buffer")?[0];
        vkr(unsafe { self.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }, "begin")?;
        f(&self.device, cb);
        vkr(unsafe { self.device.end_command_buffer(cb) }, "end")?;
        let fence = vkr(unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None) }, "fence")?;
        let cbs = [cb];
        vkr(
            {
                let _q = queue_lock();
                unsafe { self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence) }
            },
            "submit",
        )?;
        let r = unsafe { self.device.wait_for_fences(&[fence], true, 10_000_000_000) };
        unsafe {
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.cmd_pool, &cbs);
        }
        vkr(r, "wait")
    }
}

impl Gpu {
    /// A pipeline cache kept at `path`: its last contents given to the driver
    /// (which takes nothing from another driver's or device's data), saved by
    /// `save_pipeline_cache`. Returns the bytes read.
    pub fn load_pipeline_cache(&mut self, path: std::path::PathBuf) -> usize {
        let data = std::fs::read(&path).unwrap_or_default();
        let make = |d: &[u8]| unsafe { self.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(d), None) };
        let Ok(c) = make(&data).or_else(|_| make(&[])) else { return 0 };
        if self.pcache != vk::PipelineCache::null() {
            unsafe { self.device.destroy_pipeline_cache(self.pcache, None) };
        }
        self.pcache = c;
        self.pcache_path = Some(path);
        data.len()
    }

    /// `load_pipeline_cache`, but a file over `cap` bytes is not read: the cache starts empty and
    /// its first save replaces the file with this run's pipelines only. The driver's cache never
    /// lets go of a pipeline, so the file kept every pipeline any build had made (2.06 GB by
    /// 2026-12-03: read whole at the start, and held whole in memory and written whole at every
    /// save, eight a boot). Returns the bytes read and whether the file was over the cap.
    pub fn load_pipeline_cache_capped(&mut self, path: std::path::PathBuf, cap: u64) -> (usize, bool) {
        if !std::fs::metadata(&path).is_ok_and(|m| m.len() > cap) {
            return (self.load_pipeline_cache(path), false);
        }
        let Ok(c) = (unsafe { self.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }) else { return (0, true) };
        if self.pcache != vk::PipelineCache::null() {
            unsafe { self.device.destroy_pipeline_cache(self.pcache, None) };
        }
        self.pcache = c;
        self.pcache_path = Some(path);
        self.pcache_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        (0, true)
    }

    /// The pipeline store in `dir` (`store::Store`), the pipelines made from then on through it;
    /// false when it could not be opened.
    pub fn open_store(&mut self, dir: std::path::PathBuf, budget: u64) -> bool {
        // (`DS_NATIVE_STORE_READONLY=1`: nothing written to it. For runs under a tool's layer
        // (Nsight Graphics' GPU Trace): there the driver refuses the store's data and compiles, and
        // the data written back was refused again by the plain driver, so the next preparation
        // compiled every program anew, NATIVE-FINDINGS.md 2026-12-08 afternoon.)
        let ro = std::env::var("DS_NATIVE_STORE_READONLY").ok().as_deref() == Some("1");
        self.store = crate::store::Store::open(dir.clone(), self.cache_control, ro, budget);
        // (The driver compiler's crash lists beside it, `store::set_crash_lists`.)
        if self.store.is_some() {
            let _ = CRASH_SAID.set(crate::store::set_crash_lists(&dir, &self.driver_id));
        }
        self.store.is_some()
    }

    /// The pipeline cache written to its file when pipelines were made since
    /// (through a file beside it renamed over it): the bytes written.
    pub fn save_pipeline_cache(&self) -> Option<usize> {
        let path = self.pcache_path.as_ref()?;
        if !self.pcache_dirty.swap(false, std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let data = unsafe { self.device.get_pipeline_cache_data(self.pcache) }.ok()?;
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &data).ok()?;
        std::fs::rename(&tmp, path).ok()?;
        Some(data.len())
    }

    /// `save_pipeline_cache` on a thread of its own (the cache's data, read and written
    /// there: on the executor's thread it would hold the frame), one at a time; `Drop` waits for
    /// it. False when nothing was made since the last save or one is under way.
    pub fn save_pipeline_cache_async(&self) -> bool {
        let Some(path) = self.pcache_path.clone() else { return false };
        let mut g = self.pcache_saver.lock().unwrap();
        if g.as_ref().is_some_and(|h| !h.is_finished()) || !self.pcache_dirty.swap(false, std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        let (device, cache) = (self.device.clone(), self.pcache);
        *g = std::thread::Builder::new()
            .name("native-pcache".into())
            .spawn(move || {
                let Ok(data) = (unsafe { device.get_pipeline_cache_data(cache) }) else { return };
                let tmp = path.with_extension("tmp");
                if std::fs::write(&tmp, &data).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
            })
            .ok();
        true
    }

    /// The faulting addresses the driver reports for the lost device (VK_EXT_device_fault).
    pub fn fault_addresses(&self) -> Vec<u64> {
        let Some(f) = &self.fault else { return Vec::new() };
        let get = f.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let r = fault_counts(|c| unsafe { get(self.device.handle(), c, std::ptr::null_mut()) }, &mut counts);
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            return Vec::new();
        }
        let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        counts.vendor_binary_size = 0;
        let mut info = vk::DeviceFaultInfoEXT::default();
        info.p_address_infos = addrs.as_mut_ptr();
        info.p_vendor_infos = vendors.as_mut_ptr();
        let r = unsafe { get(self.device.handle(), &mut counts, &mut info) };
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            return Vec::new();
        }
        addrs.iter().take(counts.address_info_count as usize).map(|a| a.reported_address).collect()
    }

    /// What the driver says about the lost device (VK_EXT_device_fault): its
    /// description, the faulting addresses and the vendor's codes.
    pub fn fault_report(&self) -> String {
        let Some(f) = &self.fault else { return "no fault report (VK_EXT_device_fault unavailable)".into() };
        let get = f.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        let r = fault_counts(|c| unsafe { get(self.device.handle(), c, std::ptr::null_mut()) }, &mut counts);
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            return format!("no fault report ({r:?}, asked 10 times over a second)");
        }
        let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        counts.vendor_binary_size = 0;
        let mut info = vk::DeviceFaultInfoEXT::default();
        info.p_address_infos = addrs.as_mut_ptr();
        info.p_vendor_infos = vendors.as_mut_ptr();
        let r = unsafe { get(self.device.handle(), &mut counts, &mut info) };
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            return format!("no fault report ({r:?})");
        }
        let text = |c: &[std::ffi::c_char]| unsafe { std::ffi::CStr::from_ptr(c.as_ptr()) }.to_string_lossy().into_owned();
        let a: Vec<String> = addrs.iter().take(counts.address_info_count as usize).map(|a| format!("{:?} {:#x} (within {:#x})", a.address_type, a.reported_address, a.address_precision)).collect();
        let v: Vec<String> = vendors.iter().take(counts.vendor_info_count as usize).map(|v| format!("\"{}\" code {:#x} data {:#x}", text(&v.description), v.vendor_fault_code, v.vendor_fault_data)).collect();
        format!("\"{}\"; addresses: {}; vendor: {}", text(&info.description), if a.is_empty() { "none".to_string() } else { a.join(", ") }, if v.is_empty() { "none".to_string() } else { v.join(", ") })
    }
}

/// The fault report's counts (VK_EXT_device_fault), asked again for up to a second while the
/// driver answers ERROR_UNKNOWN: it did so 4 ms after a loss whose shader faults it had logged
/// 10 s before, run -193155, where an earlier loss's report named its addresses.
fn fault_counts(mut ask: impl FnMut(&mut vk::DeviceFaultCountsEXT) -> vk::Result, counts: &mut vk::DeviceFaultCountsEXT) -> vk::Result {
    let mut r = vk::Result::ERROR_UNKNOWN;
    for k in 0..10 {
        if k > 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        *counts = vk::DeviceFaultCountsEXT::default();
        r = ask(counts);
        if r == vk::Result::SUCCESS || r == vk::Result::INCOMPLETE {
            break;
        }
    }
    r
}

/// What importing host memory needs from the device, for threads other than the device's owner
/// (`Gpu::host_importer`): the device is internally synchronized for these calls.
#[derive(Clone)]
pub struct HostImporter {
    device: ash::Device,
    ext: ash::ext::external_memory_host::Device,
    /// `Gpu::import_align`.
    pub align: u64,
    share_families: Vec<u32>,
    mem: vk::PhysicalDeviceMemoryProperties,
}

/// A memory type of `mem` among `bits` with the properties `want`.
fn memory_type_in(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..mem.memory_type_count).find(|&i| bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(want))
}

impl HostImporter {
    /// An import freed (`Gpu::free_buffer`), on whichever thread holds this.
    pub fn free(&self, b: Buffer) {
        buf_note(b.memory, false, 0, false, None);
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    /// `Gpu::import_host`.
    pub fn import(&self, ptr: u64, size: u64) -> Result<Buffer, String> {
        self.import_with(ptr, size, &mut |f| {
            f();
            true
        })?
        .ok_or_else(|| "not run".into())
    }

    /// `import`, the allocation that takes the pages (and checks each for writing, undoing a store
    /// made beside the check) run inside `around`, which keeps the memory still meanwhile; None
    /// where `around` did not run it.
    pub fn import_with(&self, ptr: u64, size: u64, around: &mut dyn FnMut(&mut dyn FnMut()) -> bool) -> Result<Option<Buffer>, String> {
        // (`DS_NATIVE_IMPORT_FAIL=1`, a test: every import refused, as by a driver that refuses
        // them.)
        static REFUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *REFUSE.get_or_init(|| std::env::var("DS_NATIVE_IMPORT_FAIL").ok().as_deref() == Some("1")) {
            return Err(format!("import of {ptr:#x}+{size:#x} refused (DS_NATIVE_IMPORT_FAIL=1)"));
        }
        if ptr % self.align != 0 || size % self.align != 0 || size == 0 {
            return Err(format!("import of {ptr:#x}+{size:#x} not aligned to {:#x}", self.align));
        }
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        unsafe {
            let mut props = vk::MemoryHostPointerPropertiesEXT::default();
            let r = (self.ext.fp().get_memory_host_pointer_properties_ext)(self.device.handle(), ht, ptr as *const std::ffi::c_void, &mut props);
            if r != vk::Result::SUCCESS {
                return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {r}"));
            }
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
            let ci = vk::BufferCreateInfo::default().size(size).usage(usage);
            let ci = if self.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.share_families) } else { ci };
            let buffer = vkr(self.device.create_buffer(&ci.push_next(&mut ebi), None), "imported buffer")?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let bits = req.memory_type_bits & props.memory_type_bits;
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let Some(mt) = memory_type_in(&self.mem, bits, hv | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| memory_type_in(&self.mem, bits, hv)).or_else(|| memory_type_in(&self.mem, bits, vk::MemoryPropertyFlags::empty())) else {
                self.device.destroy_buffer(buffer, None);
                return Err(format!("no memory type for imported host memory (bits {bits:#x})"));
            };
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(ptr as *mut std::ffi::c_void);
            let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(mt).push_next(&mut imp).push_next(&mut fl);
            let mut got = None;
            if !around(&mut || got = Some(self.device.allocate_memory(&ai, None))) {
                self.device.destroy_buffer(buffer, None);
                return Ok(None);
            }
            let memory = match got.ok_or("the import did not run")? {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(format!("vkAllocateMemory(import {ptr:#x}+{size:#x}): {e}"));
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buffer, memory, 0) {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
                return Err(format!("bind imported buffer: {e}"));
            }
            crate::addrbook::name_of(buffer, || crate::addrbook::Name::Import { ptr, bytes: size });
            crate::addrbook::name_of(memory, || crate::addrbook::Name::Import { ptr, bytes: size });
            let address = self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Ok(Some(Buffer { buffer, memory, address, size, ptr: ptr as *mut u8 }))
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // (A save under way finishes first: it reads the cache.)
        if let Some(h) = self.pcache_saver.lock().unwrap().take() {
            let _ = h.join();
        }
        let _ = self.device_idle();
        unsafe {
            let _ = self.save_pipeline_cache();
            if self.pcache != vk::PipelineCache::null() {
                self.device.destroy_pipeline_cache(self.pcache, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            if let Some(l) = &self.gfx_libs {
                l.destroy(&self.device);
            }
            self.device.destroy_descriptor_pool(self.heap_pool, None);
            self.device.destroy_descriptor_set_layout(self.heap_layout, None);
            self.device.destroy_device(None);
            if let Some((du, m)) = self.book.take() {
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// A native module's set 0 layout (its bindings) and its pipeline layout (set 1 the heap's), on any
/// thread (`Gpu::module_layout`; the pipelines built ahead on worker threads, `exec::build_gfx`).
pub fn module_layout_on(device: &ash::Device, heap_layout: vk::DescriptorSetLayout, bindings: &[rdna::translate::Binding]) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout), String> {
    let mut b0 = Vec::new();
    for b in bindings {
        let ty = match b.kind {
            BindingKind::SgprUniform => vk::DescriptorType::UNIFORM_BUFFER,
            BindingKind::SgprData | BindingKind::Buffer(_) | BindingKind::Gds | BindingKind::Debug | BindingKind::Watchdog | BindingKind::LodStats | BindingKind::Marks => vk::DescriptorType::STORAGE_BUFFER,
            BindingKind::Address(_) => continue,
            ref k => return Err(format!("binding {k:?} in a native module")),
        };
        b0.push(vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::ALL));
    }
    let set0 = vkr(unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b0), None) }, "set 0 layout")?;
    let sets = [set0, heap_layout];
    let pc = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: PUSH_BYTES }];
    let layout = match vkr(unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pc), None) }, "pipeline layout") {
        Ok(l) => l,
        Err(e) => {
            unsafe { device.destroy_descriptor_set_layout(set0, None) };
            return Err(e);
        }
    };
    Ok((set0, layout))
}

/// `DS_NATIVE_COLD=1` (a test): every module made unique to this boot (an `OpSourceExtension`
/// naming the process and its start, `cold_code`), so the driver's own caches (its disk cache, its
/// in-process one) miss and every pipeline is compiled as at a player's first run or after a
/// driver update. The pipeline cache's file is then neither read nor written (the executor's
/// start). The boot's nonce, or None.
pub fn cold() -> Option<u64> {
    static C: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        (std::env::var("DS_NATIVE_COLD").ok().as_deref() == Some("1")).then(|| {
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
            t ^ ((std::process::id() as u64) << 40)
        })
    })
}

/// A module as the device takes it under `cold`: unchanged unless `DS_NATIVE_COLD=1`.
pub fn cold_code(spirv: &[u32]) -> std::borrow::Cow<'_, [u32]> {
    match cold().and_then(|n| with_source_extension(spirv, &format!("dsnative-cold-{n:016x}"))) {
        Some(v) => std::borrow::Cow::Owned(v),
        None => std::borrow::Cow::Borrowed(spirv),
    }
}

/// `spirv` with an `OpSourceExtension` of `text` where its debug section starts (after the
/// capabilities, extensions, imports, memory model, entry points and modes); None when the
/// module does not read as expected.
fn with_source_extension(spirv: &[u32], text: &str) -> Option<Vec<u32>> {
    const OP_SOURCE_EXTENSION: u32 = 4;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return None;
    }
    let mut at = 5;
    while at < spirv.len() {
        let (wc, op) = ((spirv[at] >> 16) as usize, spirv[at] & 0xffff);
        if wc == 0 || at + wc > spirv.len() {
            return None;
        }
        // (OpCapability, OpExtension, OpExtInstImport, OpMemoryModel, OpEntryPoint,
        // OpExecutionMode, OpExecutionModeId.)
        if !matches!(op, 17 | 10 | 11 | 14 | 15 | 16 | 331) {
            break;
        }
        at += wc;
    }
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    let words: Vec<u32> = bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut out = Vec::with_capacity(spirv.len() + 1 + words.len());
    out.extend_from_slice(&spirv[..at]);
    out.push(((1 + words.len() as u32) << 16) | OP_SOURCE_EXTENSION);
    out.extend_from_slice(&words);
    out.extend_from_slice(&spirv[at..]);
    Some(out)
}

/// A module as this process's device takes it (`decl`): declaring maximal reconvergence and the
/// NaN rules where decided, else as translated. Every translated module passes here
/// (`exec::trcache::translate`), before the store keys it by its code.
pub fn device_code(spirv: &[u32]) -> std::borrow::Cow<'_, [u32]> {
    let d = decl();
    let mut code = std::borrow::Cow::Borrowed(spirv);
    if d.max_reconv && max_reconv_stage_ok(spirv) {
        if let Some(v) = declare_max_reconvergence(&code) {
            code = std::borrow::Cow::Owned(v);
        }
    }
    if d.nan_widths != 0 {
        if let Some(v) = declare_nan_rules(&code, d.nan_widths) {
            code = std::borrow::Cow::Owned(v);
        }
    }
    code
}

/// `DS_NATIVE_MAX_RECONV_STAGES=compute|graphics` (diagnosis, 2026-12-13: the RTX 50 path's colours
/// at the tutorial's lightning): where maximal reconvergence is declared, only on the compute
/// modules or only on the others (by the first entry point's execution model); all by default.
fn max_reconv_stage_ok(spirv: &[u32]) -> bool {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let want = *V.get_or_init(|| match std::env::var("DS_NATIVE_MAX_RECONV_STAGES").ok().as_deref() {
        Some("compute") => 1,
        Some("graphics") => 2,
        _ => 0,
    });
    if want == 0 {
        return true;
    }
    const OP_ENTRY_POINT: u32 = 15;
    const GL_COMPUTE: u32 = 5;
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 {
            return true;
        }
        if op == OP_ENTRY_POINT && i + 1 < spirv.len() {
            let compute = spirv[i + 1] == GL_COMPUTE;
            return compute == (want == 1);
        }
        i += wc;
    }
    true
}

/// `spirv` with the SPV_KHR_maximal_reconvergence extension and every entry point declaring
/// `MaximallyReconvergesKHR`; None when the module does not read as expected or declares it
/// already.
pub fn declare_max_reconvergence(spirv: &[u32]) -> Option<Vec<u32>> {
    with_declarations(spirv, None, Some("SPV_KHR_maximal_reconvergence"), &[(6023, None)])
}

/// `spirv` with every entry point declaring `SignedZeroInfNanPreserve` for each float width it
/// uses of `widths` (bit 0: 16, bit 1: 32, bit 2: 64; the capability, and SPV_KHR_float_controls
/// before SPIR-V 1.4); None when the module does not read as expected, uses none of those widths
/// or declares them already.
pub fn declare_nan_rules(spirv: &[u32], widths: u32) -> Option<Vec<u32>> {
    const OP_TYPE_FLOAT: u32 = 22;
    let mut used = 0;
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return None;
        }
        if op == OP_TYPE_FLOAT && wc >= 3 {
            used |= match spirv[i + 2] {
                16 => 1,
                32 => 2,
                64 => 4,
                _ => 0,
            };
        }
        i += wc;
    }
    let modes: Vec<(u32, Option<u32>)> = [(1, 16), (2, 32), (4, 64)].iter().filter(|(b, _)| used & widths & b != 0).map(|&(_, w)| (4461, Some(w))).collect();
    if modes.is_empty() || spirv.len() < 5 {
        return None;
    }
    let ext = (spirv[1] < 0x0001_0400).then_some("SPV_KHR_float_controls");
    with_declarations(spirv, Some(4466), ext, &modes)
}

/// `spirv` with capability `cap`, extension `ext` and, on every entry point, each execution mode
/// of `modes` (with its one literal operand, if any), those it does not declare already; None when
/// the module does not read as expected or declares every one of them.
fn with_declarations(spirv: &[u32], cap: Option<u32>, ext: Option<&str>, modes: &[(u32, Option<u32>)]) -> Option<Vec<u32>> {
    const OP_EXTENSION: u32 = 10;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return None;
    }
    // A capability goes after the capabilities, an extension after the extensions, the modes
    // after the entry points and the modes declared already (the debug and type sections follow).
    let (mut cap_at, mut ext_at, mut mode_at) = (None, None, None);
    let (mut has_cap, mut has_ext) = (cap.is_none(), ext.is_none());
    let mut entries = Vec::new();
    let mut declared: Vec<(u32, u32, Option<u32>)> = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return None;
        }
        match op {
            OP_CAPABILITY => {
                has_cap |= wc >= 2 && Some(spirv[i + 1]) == cap;
                cap_at = Some(i + wc);
                ext_at = Some(i + wc);
            }
            OP_EXTENSION => {
                let name: Vec<u8> = spirv[i + 1..i + wc].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
                has_ext |= ext.is_some_and(|e| name == e.as_bytes());
                ext_at = Some(i + wc);
            }
            OP_MEMORY_MODEL => mode_at = Some(i + wc),
            OP_ENTRY_POINT => {
                if wc < 3 {
                    return None;
                }
                entries.push(spirv[i + 2]);
                mode_at = Some(i + wc);
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                if wc >= 3 {
                    declared.push((spirv[i + 1], spirv[i + 2], (wc >= 4).then(|| spirv[i + 3])));
                }
                mode_at = Some(i + wc);
            }
            _ if mode_at.is_some() => break,
            _ => {}
        }
        i += wc;
    }
    let (cap_at, ext_at, mode_at) = (cap_at?, ext_at?, mode_at?);
    if entries.is_empty() || cap_at > ext_at || ext_at > mode_at {
        return None;
    }
    let mut new_modes = Vec::new();
    for &f in &entries {
        for &(m, operand) in modes {
            if !declared.iter().any(|&(e, dm, dop)| e == f && dm == m && (operand.is_none() || dop == operand)) {
                new_modes.push(match operand {
                    Some(o) => vec![(4 << 16) | OP_EXECUTION_MODE, f, m, o],
                    None => vec![(3 << 16) | OP_EXECUTION_MODE, f, m],
                });
            }
        }
    }
    if has_cap && has_ext && new_modes.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(spirv.len() + 16 + 4 * new_modes.len());
    out.extend_from_slice(&spirv[..cap_at]);
    if !has_cap {
        out.extend_from_slice(&[(2 << 16) | OP_CAPABILITY, cap.unwrap_or(0)]);
    }
    out.extend_from_slice(&spirv[cap_at..ext_at]);
    if let Some(e) = ext.filter(|_| !has_ext) {
        let mut name = e.as_bytes().to_vec();
        name.push(0);
        while name.len() % 4 != 0 {
            name.push(0);
        }
        out.push(((1 + name.len() as u32 / 4) << 16) | OP_EXTENSION);
        out.extend(name.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    out.extend_from_slice(&spirv[ext_at..mode_at]);
    for m in new_modes {
        out.extend_from_slice(&m);
    }
    out.extend_from_slice(&spirv[mode_at..]);
    Some(out)
}

#[cfg(test)]
mod decl_tests {
    use super::{FEATURES10, FEATURES12, FEATURES13, bools10, bools12, bools13};
    use ash::vk;

    /// The feature tables' names at their members' places in ash's structures, the members one
    /// Bool32 after another (`bools12`, `bools13`).
    #[test]
    fn the_feature_tables_match_ash() {
        use std::mem::offset_of;
        let at12 = |name: &str| offset_of!(vk::PhysicalDeviceVulkan12Features, sampler_mirror_clamp_to_edge) + 4 * FEATURES12.iter().position(|n| *n == name).unwrap();
        assert_eq!(at12("descriptorIndexing"), offset_of!(vk::PhysicalDeviceVulkan12Features, descriptor_indexing));
        assert_eq!(at12("descriptorBindingPartiallyBound"), offset_of!(vk::PhysicalDeviceVulkan12Features, descriptor_binding_partially_bound));
        assert_eq!(at12("separateDepthStencilLayouts"), offset_of!(vk::PhysicalDeviceVulkan12Features, separate_depth_stencil_layouts));
        assert_eq!(at12("timelineSemaphore"), offset_of!(vk::PhysicalDeviceVulkan12Features, timeline_semaphore));
        assert_eq!(at12("bufferDeviceAddress"), offset_of!(vk::PhysicalDeviceVulkan12Features, buffer_device_address));
        assert_eq!(at12("vulkanMemoryModel"), offset_of!(vk::PhysicalDeviceVulkan12Features, vulkan_memory_model));
        assert_eq!(at12("subgroupBroadcastDynamicId"), offset_of!(vk::PhysicalDeviceVulkan12Features, subgroup_broadcast_dynamic_id));
        let at13 = |name: &str| offset_of!(vk::PhysicalDeviceVulkan13Features, robust_image_access) + 4 * FEATURES13.iter().position(|n| *n == name).unwrap();
        assert_eq!(at13("pipelineCreationCacheControl"), offset_of!(vk::PhysicalDeviceVulkan13Features, pipeline_creation_cache_control));
        assert_eq!(at13("synchronization2"), offset_of!(vk::PhysicalDeviceVulkan13Features, synchronization2));
        assert_eq!(at13("dynamicRendering"), offset_of!(vk::PhysicalDeviceVulkan13Features, dynamic_rendering));
        assert_eq!(at13("maintenance4"), offset_of!(vk::PhysicalDeviceVulkan13Features, maintenance4));
        let mut f = vk::PhysicalDeviceVulkan12Features::default();
        bools12(&mut f)[37] = vk::TRUE;
        assert_eq!(f.timeline_semaphore, vk::TRUE);
        let mut f = vk::PhysicalDeviceVulkan13Features::default();
        bools13(&mut f)[14] = vk::TRUE;
        assert_eq!(f.maintenance4, vk::TRUE);
        let at10 = |name: &str| 4 * FEATURES10.iter().position(|n| *n == name).unwrap();
        assert_eq!(at10("samplerAnisotropy"), offset_of!(vk::PhysicalDeviceFeatures, sampler_anisotropy));
        assert_eq!(at10("shaderStorageImageWriteWithoutFormat"), offset_of!(vk::PhysicalDeviceFeatures, shader_storage_image_write_without_format));
        assert_eq!(at10("shaderInt16"), offset_of!(vk::PhysicalDeviceFeatures, shader_int16));
        assert_eq!(at10("inheritedQueries"), offset_of!(vk::PhysicalDeviceFeatures, inherited_queries));
        assert_eq!(std::mem::size_of::<vk::PhysicalDeviceFeatures>(), 4 * FEATURES10.len());
        let mut f = vk::PhysicalDeviceFeatures::default();
        bools10(&mut f)[41] = vk::TRUE;
        assert_eq!(f.shader_int16, vk::TRUE);
    }

    /// A compute module with 32-bit floats: `v_add_f32 v0, v0, v0; s_endpgm`, translated.
    fn float_module() -> Vec<u32> {
        let insts = rdna::decode_program(&[0x0600_0100, 0xbf81_0000]).expect("decodes");
        let plan = rdna::analysis::analyze(&insts, 0, 0);
        let spec = crate::compile::native_spec_plain(rdna::translate::Stage::Compute);
        rdna::translate::native::translate_native(&insts, &plan, &spec).expect("translates").0.spirv
    }

    /// Whether `m` has an instruction of opcode `op` whose words after the opcode start with
    /// `operands`.
    fn has(m: &[u32], op: u32, operands: &[u32]) -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < m.len() {
            let (wc, o) = ((m[i] >> 16) as usize, m[i] & 0xffff);
            if o == op && m[i + 1..i + wc].starts_with(operands) {
                n += 1;
            }
            i += wc.max(1);
        }
        n
    }

    #[test]
    fn the_declarations_are_added_once() {
        let m = float_module();
        let mr = super::declare_max_reconvergence(&m).expect("declared");
        assert!(super::declare_max_reconvergence(&mr).is_none());
        let both = super::declare_nan_rules(&mr, 7).expect("declared");
        assert!(super::declare_nan_rules(&both, 7).is_none());
        // (The capability, the extension before SPIR-V 1.4 and the 32-bit mode alone: the module
        // has no 16- or 64-bit floats.)
        assert_eq!(has(&both, 17, &[4466]), 1);
        assert_eq!(has(&both, 16, &[]), has(&m, 16, &[]) + 2);
        assert!(super::declare_nan_rules(&m, 5).is_none());
    }

    #[test]
    fn neighbouring_binds_are_made_one() {
        use ash::vk::{self, Handle};
        let (a, b, null) = (vk::DeviceMemory::from_raw(1), vk::DeviceMemory::from_raw(2), vk::DeviceMemory::null());
        let bind = |p: u64, memory, off: u64| vk::SparseMemoryBind { resource_offset: p << 16, size: 1 << 16, memory, memory_offset: off << 16, flags: vk::SparseMemoryBindFlags::empty() };
        // (Unbinds in a row whatever their order; binds only where their memory is in a row too.)
        let v = super::merge_binds(vec![bind(7, null, 0), bind(5, null, 0), bind(6, null, 0), bind(9, null, 0), bind(10, a, 3), bind(11, a, 4), bind(12, a, 6), bind(13, b, 7)]);
        let got: Vec<(u64, u64, vk::DeviceMemory, u64)> = v.iter().map(|x| (x.resource_offset >> 16, x.size >> 16, x.memory, x.memory_offset >> 16)).collect();
        assert_eq!(got, vec![(5, 3, null, 0), (9, 1, null, 0), (10, 2, a, 3), (12, 1, a, 6), (13, 1, b, 7)]);
    }

    #[test]
    fn the_lane_modes_only_where_seen_right() {
        assert!(super::lanes_seen_right(0x10de, 0x2684));
        // (Turing's first id and a GTX 16 card's; Pascal's GTX 1080 Ti and Maxwell's GTX 970.)
        assert!(super::lanes_seen_right(0x10de, 0x1e04));
        assert!(super::lanes_seen_right(0x10de, 0x2184));
        assert!(!super::lanes_seen_right(0x10de, 0x1b06));
        assert!(!super::lanes_seen_right(0x10de, 0x13c2));
        assert!(!super::lanes_seen_right(0x10de, 0x2b85));
        assert!(!super::lanes_seen_right(0x10de, 0x2c02));
        assert!(!super::lanes_seen_right(0x1002, 0x744c));
        assert!(!super::lanes_seen_right(0x8086, 0x56a0));
    }

    #[cfg(feature = "tools")]
    #[test]
    fn the_declared_modules_validate() {
        use spirv_tools::val::Validator;
        let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
        let m = float_module();
        let nan = super::declare_nan_rules(&m, 7).expect("declared");
        let both = super::declare_max_reconvergence(&nan).expect("declared");
        for (what, code) in [("as translated", &m), ("with the NaN rules", &nan), ("with both", &both)] {
            if let Err(e) = val.validate(code, None) {
                panic!("the module {what} does not validate: {e}");
            }
        }
    }
}

/// Whether `pick` is an NVIDIA card older than Turing (Pascal, Maxwell and before; Volta's GV100
/// apart), by its PCI device id: Turing's begin at 0x1E00.
fn pre_turing_nvidia(instance: &ash::Instance, pick: vk::PhysicalDevice) -> bool {
    let pr = unsafe { instance.get_physical_device_properties(pick) };
    pr.vendor_id == 0x10de && pr.device_id < 0x1e00 && !(0x1db0..=0x1dbf).contains(&pr.device_id)
}

#[cfg(test)]
mod bind_queue_tests {
    use super::bind_queue_from;
    use ash::vk;

    fn fam(flags: vk::QueueFlags, n: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties { queue_flags: flags, queue_count: n, ..Default::default() }
    }

    #[allow(non_snake_case)]
    fn G() -> vk::QueueFlags {
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING
    }

    #[allow(non_snake_case)]
    fn C() -> vk::QueueFlags {
        vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING
    }

    /// A made-up 16-queue graphics family (the executor's queue and the presenter's taken):
    /// the next index of the same family, counted in `counts`.
    #[test]
    fn many_graphics_queues_give_the_next_index_of_that_family() {
        let f = [fam(G(), 16), fam(C(), 8)];
        let mut counts = vec![(0, 2), (1, 2)];
        assert_eq!(bind_queue_from(&f, &mut counts, 0), Some((0, 2)));
        assert_eq!(counts, [(0, 3), (1, 2)]);
        // (A second ask takes the next one.)
        assert_eq!(bind_queue_from(&f, &mut counts, 0), Some((0, 3)));
    }

    /// A made-up AMD-like report: one graphics queue (taken), a compute family with sparse binding
    /// whose first two queues are the lanes' and the join's: its third.
    #[test]
    fn one_graphics_queue_takes_a_compute_familys_free_one() {
        let f = [fam(G(), 1), fam(C(), 4), fam(vk::QueueFlags::TRANSFER, 2)];
        let mut counts = vec![(0, 1), (1, 2)];
        assert_eq!(bind_queue_from(&f, &mut counts, 0), Some((1, 2)));
        assert_eq!(counts, [(0, 1), (1, 3)]);
        // (No lanes: that family not in `counts` yet.)
        let mut counts = vec![(0, 1)];
        assert_eq!(bind_queue_from(&f, &mut counts, 0), Some((1, 0)));
        assert_eq!(counts, [(0, 1), (1, 1)]);
    }

    /// One family with one queue, taken: None (the graphics queue stays the binds' queue).
    #[test]
    fn a_single_family_with_one_queue_gives_none() {
        let f = [fam(G(), 1)];
        let mut counts = vec![(0, 1)];
        assert_eq!(bind_queue_from(&f, &mut counts, 0), None);
        assert_eq!(counts, [(0, 1)]);
    }

    /// No other family has sparse binding (or all its queues are taken): None, counts unchanged.
    #[test]
    fn no_sparse_binding_elsewhere_gives_none() {
        let no_sparse = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
        let f = [fam(G(), 1), fam(no_sparse, 4), fam(vk::QueueFlags::TRANSFER, 2)];
        let mut counts = vec![(0, 1), (1, 2)];
        assert_eq!(bind_queue_from(&f, &mut counts, 0), None);
        assert_eq!(counts, [(0, 1), (1, 2)]);
        let f = [fam(G(), 1), fam(C(), 2)];
        let mut counts = vec![(0, 1), (1, 2)];
        assert_eq!(bind_queue_from(&f, &mut counts, 0), None);
    }

    /// A graphics family whose queues lack sparse binding is never the bind queue's family.
    #[test]
    fn a_graphics_family_without_sparse_binding_is_not_used() {
        let g = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let f = [fam(g, 4), fam(C(), 2)];
        let mut counts = vec![(0, 1)];
        assert_eq!(bind_queue_from(&f, &mut counts, 0), Some((1, 0)));
    }
}

#[cfg(test)]
mod rec_place_tests {
    use super::{RecPlace, rec_place};
    use ash::vk;
    use vk::MemoryPropertyFlags as F;

    const RING: u64 = 128 << 20;

    /// A made-up device report: the types as (flags, heap), the heaps' sizes.
    fn report(types: &[(F, u32)], heaps: &[u64]) -> vk::PhysicalDeviceMemoryProperties {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_type_count = types.len() as u32;
        for (i, &(f, h)) in types.iter().enumerate() {
            m.memory_types[i] = vk::MemoryType { property_flags: f, heap_index: h };
        }
        m.memory_heap_count = heaps.len() as u32;
        for (i, &s) in heaps.iter().enumerate() {
            m.memory_heaps[i] = vk::MemoryHeap { size: s, flags: vk::MemoryHeapFlags::empty() };
        }
        m
    }

    fn dl() -> F {
        F::DEVICE_LOCAL
    }
    fn dlhv() -> F {
        F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT
    }
    fn hv() -> F {
        F::HOST_VISIBLE | F::HOST_COHERENT
    }

    #[test]
    fn a_resizable_bar_card_is_in_place() {
        // video memory, system memory, and the CPU-visible video memory the size of the card
        let m = report(&[(dl(), 0), (hv(), 1), (dlhv(), 2)], &[16 << 30, 32 << 30, 16 << 30]);
        let b = [(1 << 30, 15 << 30), (0, 30 << 30), (1 << 30, 15 << 30)];
        assert_eq!(rec_place(&m, Some(&b), 0b111, RING), RecPlace::InPlace(2));
        assert_eq!(rec_place(&m, None, 0b111, RING), RecPlace::InPlace(2));
    }

    #[test]
    fn the_small_window_is_a_copy() {
        let m = report(&[(dl(), 0), (hv(), 1), (dlhv(), 2)], &[16 << 30, 32 << 30, 256 << 20]);
        assert_eq!(rec_place(&m, None, 0b111, RING), RecPlace::Copy("the CPU-visible video memory is the small window"));
        // exactly 16 rings is enough, one byte less is not
        let m = report(&[(dlhv(), 0)], &[16 * RING]);
        assert_eq!(rec_place(&m, None, 1, RING), RecPlace::InPlace(0));
        let m = report(&[(dlhv(), 0)], &[16 * RING - 1]);
        assert!(matches!(rec_place(&m, None, 1, RING), RecPlace::Copy(_)));
    }

    #[test]
    fn a_unified_memory_device_is_in_place() {
        // one heap, every type device-local and host-visible
        let m = report(&[(dlhv(), 0), (dlhv() | F::HOST_CACHED, 0)], &[24 << 30]);
        assert_eq!(rec_place(&m, None, 0b11, RING), RecPlace::InPlace(0));
        assert_eq!(rec_place(&m, Some(&[(4 << 30, 20 << 30)]), 0b11, RING), RecPlace::InPlace(0));
    }

    #[test]
    fn a_type_that_is_not_coherent_is_a_copy() {
        let m = report(&[(dl(), 0), (F::DEVICE_LOCAL | F::HOST_VISIBLE, 1)], &[16 << 30, 16 << 30]);
        assert_eq!(rec_place(&m, None, 0b11, RING), RecPlace::Copy("not coherent"));
    }

    #[test]
    fn a_short_budget_is_a_copy() {
        let m = report(&[(dl(), 0), (dlhv(), 1)], &[16 << 30, 16 << 30]);
        // under two rings free
        let b = [(0, 16 << 30), (16 << 30, (16 << 30) + 2 * RING - 1)];
        assert_eq!(rec_place(&m, Some(&b), 0b11, RING), RecPlace::Copy("the video memory budget is short"));
        let b = [(0, 16 << 30), (16 << 30, (16 << 30) + 2 * RING)];
        assert_eq!(rec_place(&m, Some(&b), 0b11, RING), RecPlace::InPlace(1));
        // usage past the budget does not wrap
        let b = [(0, 16 << 30), (20 << 30, 16 << 30)];
        assert!(matches!(rec_place(&m, Some(&b), 0b11, RING), RecPlace::Copy(_)));
        // a heap the report leaves out
        assert!(matches!(rec_place(&m, Some(&[(0, 16 << 30)]), 0b11, RING), RecPlace::Copy(_)));
    }

    #[test]
    fn no_such_type_is_a_copy() {
        let m = report(&[(dl(), 0), (hv(), 1)], &[16 << 30, 32 << 30]);
        assert_eq!(rec_place(&m, None, 0b11, RING), RecPlace::Copy("no device-local host-visible memory type"));
        assert_eq!(rec_place(&report(&[], &[]), None, 0, RING), RecPlace::Copy("no device-local host-visible memory type"));
    }

    #[test]
    fn a_type_outside_the_buffers_type_bits_is_a_copy() {
        let m = report(&[(dl(), 0), (dlhv(), 1)], &[16 << 30, 16 << 30]);
        assert_eq!(rec_place(&m, None, 0b01, RING), RecPlace::Copy("no device-local host-visible memory type"));
        assert_eq!(rec_place(&m, None, 0b10, RING), RecPlace::InPlace(1));
    }

    #[test]
    fn the_first_type_that_passes_is_taken() {
        // the first is the small window, the second the whole card's
        let m = report(&[(dlhv(), 0), (dlhv(), 1)], &[256 << 20, 16 << 30]);
        assert_eq!(rec_place(&m, None, 0b11, RING), RecPlace::InPlace(1));
    }
}
