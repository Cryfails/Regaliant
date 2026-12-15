//! The executor's images (stage 2, docs/NATIVE-DESIGN.md 7e): device images
//! in GENERAL layout (as the translated renderer keeps its own), their memory
//! taken from blocks of device memory a few at a time (thousands of images
//! would exhaust the driver's allocation count one by one), views for the
//! bindless heap, and texel copies in and out through the executor's staging
//! ring. What an image is (its format, size, levels, layers) is the caller's:
//! the in-game executor takes it from main's image cache's keys, so that a
//! native image and the translated renderer's image of the same T# hold the
//! same texels in the same layout.

use super::{vkr, Exec};
use super::defer::Cmds;
use ash::vk;

// VkPhysicalDeviceMaintenance8FeaturesKHR, newer than ash 1.3.281.
// Vulkan-Headers vk.xml, extension 575, offset 0. The feature must be queried
// AND chained into VkDeviceCreateInfo on the very same device.
#[repr(C)]
pub(crate) struct Maintenance8 {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    pub(crate) enabled: vk::Bool32,
}

// SAFETY: repr(C) has the Vulkan sType, pNext and VkBool32 layout.
// The extension permits this struct in both query and creation chains.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Maintenance8 {}
unsafe impl vk::ExtendsDeviceCreateInfo for Maintenance8 {}

impl Default for Maintenance8 {
    fn default() -> Self {
        Self { s_type: vk::StructureType::from_raw(1_000_574_000), p_next: std::ptr::null_mut(), enabled: vk::FALSE }
    }
}

impl Maintenance8 {
    pub(crate) const NAME: &'static std::ffi::CStr = c"VK_KHR_maintenance8";

    /// Call only for a physical device advertising NAME. Keep the returned
    /// feature alive through create_device, and record whether it was enabled.
    pub(crate) fn query(instance: &ash::Instance, pick: vk::PhysicalDevice) -> Option<Self> {
        let mut feature = Self::default();
        let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut feature);
        unsafe { instance.get_physical_device_features2(pick, &mut query) };
        (feature.enabled == vk::TRUE).then_some(feature)
    }
}

// Vulkan Formats, "Compatible Formats for Depth-Stencil to/from Color Copies".
// The feed is a bit copy, never a float conversion. A same-size RGBA image
// is NOT a compatible color plane. The destination's stencil stays untouched.
fn direct_depth(enabled: bool, src: ImageDesc, dst: ImageDesc, layers: u32, texel: u32) -> bool {
    use vk::Format as F;
    enabled && !src.ty3d && !dst.ty3d && layers != 0 && layers <= src.layers.min(dst.layers)
        && src.width == dst.width && src.height == dst.height
        && matches!((src.format, dst.format, texel),
            (F::R32_SFLOAT | F::R32_SINT | F::R32_UINT,
             F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT, 4)
            | (F::R16_SFLOAT | F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT,
               F::D16_UNORM | F::D16_UNORM_S8_UINT, 2))
}

// A depth feed can exceed the entire staging ring, even if one layer fits.
// Use whole rows so that each transfer is tightly packed at the same offset.
fn depth_strips(height: u32, layers: u32, row_bytes: u64, capacity: u64) -> Option<(u64, impl Iterator<Item = (u32, u32, u32)>)> {
    let rows = capacity.checked_div(row_bytes)?.min(u64::from(height)) as u32;
    if rows == 0 || layers == 0 {
        return None;
    }
    let strips = (0..layers).flat_map(move |layer| {
        (0..height).step_by(rows as usize).map(move |y| (layer, y, rows.min(height - y)))
    });
    Some((row_bytes * u64::from(rows), strips))
}

/// Device memory blocks images are placed in (each image whole in one).
const IMAGE_BLOCK: u64 = 256 << 20;

/// What a native image is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    /// Array layers (cube faces included), or the depth of a 3D image.
    pub layers: u32,
    pub levels: u32,
    pub ty3d: bool,
    pub cube: bool,
}

/// An image on the executor's device.
pub struct NImage {
    pub image: vk::Image,
    pub desc: ImageDesc,
    /// The aspect its copies and views use (depth for depth formats).
    pub aspect: vk::ImageAspectFlags,
    pub storage: bool,
    pub bytes: u64,
    /// Memory of its own (images of `DEDICATED_MIN` or more), freed with it; else null (a
    /// block's, freed with the blocks at a sync's release).
    pub mem: vk::DeviceMemory,
    /// Made over memory another device exported (`make_image_over`): its texels are that
    /// device's, never written here, its memory not this image's to free.
    pub shared: bool,
    /// The exporter's hold on that memory's region (its memory id and offset), given back once
    /// the image is destroyed, the GPU done with it (`Exec::take_released_pins`): not before,
    /// or the exporter gives the region to another image while work in flight still reads it.
    pub pin: Option<(u64, u64)>,
    /// Its range of a slab (the slab, offset, bytes), given back with it (`ImageArena`).
    pub slab: Option<(u32, u64, u64)>,
    /// A sparse texture's parts and memory (`Exec::make_texture`): None for a whole image.
    pub sparse: Option<Box<std::sync::Mutex<Sparse>>>,
}

/// A sparse texture (`Exec::make_texture`): video memory only for the parts (a level of a layer)
/// bound, those the title has mapped as they are filled (`Exec::bind_parts`), and its mip tail
/// (bound as it is made); a part never bound reads as zero (`Gpu::sparse_image`), as the zeroed
/// part it stands for. Its memory is ranges of the image slabs, given back with it.
pub struct Sparse {
    /// The sparse block's bytes and texels (width, height) in a level.
    page: u64,
    gran: (u32, u32),
    /// The levels from `tail_first` on are the mip tail's (bound as made).
    tail_first: u32,
    layers: u32,
    mt: u32,
    /// Where its parts go when the driver refuses a slab for want of video memory (`place`).
    sys: Option<u32>,
    /// The parts below the tail bound (level * layers + layer).
    bound: Vec<bool>,
    /// Every part bound (`Exec::make_resident`).
    whole: bool,
    ranges: Vec<(u32, u64, u64)>,
    /// The bytes bound, and those a whole image holds.
    held: u64,
    full: u64,
    /// Its top level never bound, its views sampling from the second (`tex_less`): until the
    /// GPU writes it (`Exec::make_resident`).
    top_left: bool,
}

impl NImage {
    /// Its video memory now: a sparse texture's bound bytes, else its own.
    pub fn held_bytes(&self) -> u64 {
        self.sparse.as_ref().map_or(self.bytes, |m| m.lock().unwrap_or_else(|e| e.into_inner()).held)
    }

    /// A texture held without its top level (`tex_less`).
    pub fn top_left(&self) -> bool {
        self.sparse.as_ref().is_some_and(|m| m.lock().unwrap_or_else(|e| e.into_inner()).top_left)
    }

    /// A sparse texture's bound bytes and those of a whole image of it.
    pub fn sparse_bytes(&self) -> Option<(u64, u64)> {
        self.sparse.as_ref().map(|m| {
            let sp = m.lock().unwrap_or_else(|e| e.into_inner());
            (sp.held, sp.full)
        })
    }

    /// The slab ranges it holds (slab, offset, bytes).
    pub fn slab_ranges(&self) -> Vec<(u32, u64, u64)> {
        match self.sparse.as_ref() {
            Some(m) => m.lock().unwrap_or_else(|e| e.into_inner()).ranges.clone(),
            None => self.slab.into_iter().collect(),
        }
    }
}

/// A sparse texture's parts get ranges of a slab of this many bytes at most (a larger part alone).
const SPARSE_RANGE: u64 = 4 << 20;

/// Images of this size or more get memory of their own, so that an image the executor no
/// longer uses gives its memory back (`Exec::retire_image`; every frame drawn, the gate's
/// textures took ~6 GiB of video memory beside main's copies of them).
const DEDICATED_MIN: u64 = 1 << 20;

/// Video memory of images in slabs (2026-12-06): an image of less than `OWN_MIN` is a range of a
/// slab, so making one costs no `vkAllocateMemory` on the executor's thread (an allocation of its
/// own took 2-4 ms at an image's first use in a new player's walk, the hitch census's image kind
/// 0.58 s in its windows, run -011538; main's records on this card: 2-17 ms each at arrivals,
/// 149 ms at worst). A helper thread makes the next slab of a memory type ahead whenever one is
/// taken, and frees a slab left empty while another of its type remains. A destroyed image's
/// range goes back to its slab (`give_back`), the GPU done with it. Bigger images, and those the
/// driver wants alone, keep memory of their own. `DS_NATIVE_IMAGE_SLABS=0`: as before, images of
/// 1 MiB or more memory of their own, smaller ones in blocks never given back.
const SLAB: u64 = 256 << 20;
const OWN_MIN: u64 = SLAB / 8;
/// A slab's bytes, for the registry's draining of the emptiest slabs (`Reg::evict_slabs`).
pub const SLAB_BYTES: u64 = SLAB;

/// The levels an image of `d`'s extent has at most (its whole chain down to 1x1): a T#'s MAX_MIP
/// may name more (a 4x4 texture of 7 levels), levels past the chain the hardware keeps as more
/// 1x1 levels in the texture's memory. Vulkan has none such: an image made with them was laid out
/// past its memory, and writes to them went past it. The executor's device was lost three times
/// on 2026-12-06 by a write just past the end of a slab where such an image lay last (runs -015638,
/// -020741, -022511: a 4x4 RGBA8 image of 7 levels, 1,536 bytes, at the slab's end, the address
/// book's report). The key keeps the T#'s count (its memory's layout depends on it); the device's
/// image, its views and its uploads keep to the chain.
pub fn chain_levels(d: &ImageDesc) -> u32 {
    let m = d.width.max(d.height).max(if d.ty3d { d.layers } else { 1 }).max(1);
    32 - m.leading_zeros()
}

fn slabs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_IMAGE_SLABS").ok().as_deref() != Some("0"))
}

/// A slab: its memory type and memory, its free ranges by offset (adjacent ones joined) and the
/// bytes given out.
struct Slab {
    mt: u32,
    mem: vk::DeviceMemory,
    free: std::collections::BTreeMap<u64, u64>,
    used: u64,
}

/// The smallest free range of `free` (offset to length) that `need` bytes at `align` fit in:
/// (its offset, its length, the place within it).
fn fit(free: &std::collections::BTreeMap<u64, u64>, need: u64, align: u64) -> Option<(u64, u64, u64)> {
    let mut best: Option<(u64, u64, u64)> = None;
    for (&off, &len) in free {
        let at = off.next_multiple_of(align.max(1));
        if at + need <= off + len && best.is_none_or(|b| len < b.1) {
            best = Some((off, len, at));
        }
    }
    best
}

/// `need` bytes at `at` taken from the free range at `off` of `len`: what is left of it before and
/// after stays free.
fn take_range(free: &mut std::collections::BTreeMap<u64, u64>, (off, len, at): (u64, u64, u64), need: u64) {
    free.remove(&off);
    if at > off {
        free.insert(off, at - off);
    }
    if at + need < off + len {
        free.insert(at + need, off + len - at - need);
    }
}

/// The range at `off` of `size` free again, joined with the free ranges beside it.
fn join_range(free: &mut std::collections::BTreeMap<u64, u64>, off: u64, size: u64) {
    let (mut start, mut len) = (off, size);
    if let Some((&p, &pl)) = free.range(..off).next_back() {
        if p + pl == off {
            free.remove(&p);
            start = p;
            len += pl;
        }
    }
    if let Some(nl) = free.remove(&(off + size)) {
        len += nl;
    }
    free.insert(start, len);
}

enum SlabJob {
    Make(u32),
    Free(vk::DeviceMemory),
}

/// The slabs' helper thread and the slabs it made ahead, one a memory type.
struct SlabHelper {
    tx: std::sync::mpsc::Sender<SlabJob>,
    ready: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u32, vk::DeviceMemory>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl SlabHelper {
    fn start(d: ash::Device) -> SlabHelper {
        let (tx, rx) = std::sync::mpsc::channel::<SlabJob>();
        let ready: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u32, vk::DeviceMemory>>> = Default::default();
        let r = ready.clone();
        let thread = std::thread::Builder::new()
            .name("native-image-slabs".into())
            .spawn(move || {
                for job in rx {
                    match job {
                        SlabJob::Make(mt) => {
                            if r.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&mt) {
                                continue;
                            }
                            if let Ok(m) = crate::gpu::alloc(&d, &vk::MemoryAllocateInfo::default().allocation_size(SLAB).memory_type_index(mt)) {
                                r.lock().unwrap_or_else(|e| e.into_inner()).insert(mt, m);
                            }
                        }
                        SlabJob::Free(m) => unsafe { d.free_memory(m, None) },
                    }
                }
            })
            .ok();
        SlabHelper { tx, ready, thread }
    }
}

/// A block of system memory pages are copied into (`PageArena`). A page is an image's levels: a
/// texture's few MiB, a 2560x1440 target of 8 bytes a texel 28 MiB. A larger page is made in a
/// buffer of its own.
const PAGE_BLOCK: u64 = 64 << 20;
/// The blocks held at most: the registry keeps 512 MiB of pages at most, dropping the longest
/// held past it, and a block more covers the gaps between ranges. Past it a page that finds no
/// room is made in a buffer of its own (the registry's dropping then gives ranges back).
const PAGE_BLOCKS_MAX: usize = 9;

fn page_usage() -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST
}

/// `DS_NATIVE_PAGE_ARENA=0`: every page in a buffer of its own, made on the executor's thread.
fn page_arena_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PAGE_ARENA").ok().as_deref() != Some("0"))
}

/// A block of the pages' arena: its id, buffer and memory, its free ranges by offset (adjacent
/// ones joined) and the bytes given out.
struct PageBlock {
    id: u32,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    free: std::collections::BTreeMap<u64, u64>,
    used: u64,
}

enum PageJob {
    Make,
    Free(vk::Buffer, vk::DeviceMemory),
}

/// The pages' helper thread: blocks made (a buffer bound to its memory) and freed off the
/// executor's thread, those made and not yet taken, and the blocks it could not make.
struct PageHelper {
    tx: std::sync::mpsc::Sender<PageJob>,
    ready: std::sync::Arc<std::sync::Mutex<Vec<(vk::Buffer, vk::DeviceMemory)>>>,
    failed: std::sync::Arc<std::sync::atomic::AtomicU64>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl PageHelper {
    fn start(d: ash::Device, families: Vec<u32>, mt: u32) -> PageHelper {
        let (tx, rx) = std::sync::mpsc::channel::<PageJob>();
        let ready: std::sync::Arc<std::sync::Mutex<Vec<(vk::Buffer, vk::DeviceMemory)>>> = Default::default();
        let failed: std::sync::Arc<std::sync::atomic::AtomicU64> = Default::default();
        let (r, fl) = (ready.clone(), failed.clone());
        let thread = std::thread::Builder::new()
            .name("native-page-blocks".into())
            .spawn(move || {
                for job in rx {
                    match job {
                        PageJob::Make => {
                            let ci = vk::BufferCreateInfo::default().size(PAGE_BLOCK).usage(page_usage());
                            let ci = if families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families) } else { ci };
                            let made = unsafe {
                                d.create_buffer(&ci, None).ok().and_then(|b| {
                                    let req = d.get_buffer_memory_requirements(b);
                                    match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) {
                                        Ok(m) if d.bind_buffer_memory(b, m, 0).is_ok() => Some((b, m)),
                                        Ok(m) => {
                                            d.destroy_buffer(b, None);
                                            d.free_memory(m, None);
                                            None
                                        }
                                        Err(_) => {
                                            d.destroy_buffer(b, None);
                                            None
                                        }
                                    }
                                })
                            };
                            match made {
                                Some(x) => r.lock().unwrap_or_else(|e| e.into_inner()).push(x),
                                None => {
                                    fl.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                        PageJob::Free(b, m) => unsafe {
                            d.destroy_buffer(b, None);
                            d.free_memory(m, None);
                        },
                    }
                }
            })
            .ok();
        PageHelper { tx, ready, failed, thread }
    }
}

/// Pages' system memory (`Exec::page_out`): blocks of `PAGE_BLOCK` bytes made on a thread of
/// their own, each page a range of one (the fullest block with room first, its smallest fitting
/// range), given back once the GPU has passed the page's last copy; a block left empty is freed
/// while another empty one stays. A page in a buffer of its own took the executor's thread about
/// 1 ms a MiB, the driver making system memory: a flip at the first arrival in an area, giving
/// back the images unused there, spent 220-645 ms on it in every walk (NATIVE-FINDINGS
/// 2026-12-07). A page that finds no room waits, its image kept a round more, while the helper
/// makes the blocks asked for.
#[derive(Default)]
pub struct PageArena {
    blocks: Vec<PageBlock>,
    helper: Option<PageHelper>,
    /// The blocks' memory type, once looked for (None in it: none found, every page then in a
    /// buffer of its own).
    mt: Option<Option<u32>>,
    next_id: u32,
    /// The blocks asked of the helper and not yet come, the helper's failures counted, and the
    /// bytes of the pages that found no room at flip `short.0`.
    asked: u32,
    failed_seen: u64,
    short: (u64, u64),
    /// Ranges given back since the last submission (block, offset, bytes), and those submitted
    /// with the timeline value after which the GPU is done with them.
    pending: Vec<(u32, u64, u64)>,
    queue: std::collections::VecDeque<(u64, (u32, u64, u64))>,
    /// The blocks' bytes, the bytes given out, and the blocks made and freed so far.
    pub bytes: u64,
    pub used: u64,
    pub made: u64,
    pub freed: u64,
    /// Page-outs that waited for a block, and those made in a buffer of their own (the arena
    /// off, a page larger than a block, or the blocks at their most).
    pub waited: u64,
    pub own: u64,
}

impl PageArena {
    /// The blocks the helper made, taken in.
    fn take_ready(&mut self) {
        let Some(h) = self.helper.as_ref() else { return };
        let f = h.failed.load(std::sync::atomic::Ordering::Relaxed);
        self.asked = self.asked.saturating_sub((f - self.failed_seen) as u32);
        self.failed_seen = f;
        let got = std::mem::take(&mut *h.ready.lock().unwrap_or_else(|e| e.into_inner()));
        for (buffer, memory) in got {
            let id = self.next_id;
            self.next_id += 1;
            crate::addrbook::name_of(buffer, || crate::addrbook::Name::PageBlock { id, bytes: PAGE_BLOCK });
            crate::addrbook::name_of(memory, || crate::addrbook::Name::PageBlock { id, bytes: PAGE_BLOCK });
            self.blocks.push(PageBlock { id, buffer, memory, free: std::collections::BTreeMap::from([(0, PAGE_BLOCK)]), used: 0 });
            self.bytes += PAGE_BLOCK;
            self.made += 1;
            self.asked = self.asked.saturating_sub(1);
        }
    }

    /// A range of `need` bytes for a page at flip `flip`: Ok(Some((block, offset, its buffer))),
    /// Ok(None) for a buffer of its own, Err when it waits for a block asked for.
    fn take(&mut self, gpu: &crate::gpu::Gpu, need: u64, flip: u64) -> Result<Option<(u32, u64, vk::Buffer)>, String> {
        if !page_arena_on() || need > PAGE_BLOCK {
            return Ok(None);
        }
        let Some(mt) = *self.mt.get_or_insert_with(|| gpu.system_copy_type(page_usage())) else { return Ok(None) };
        if self.helper.is_none() {
            self.helper = Some(PageHelper::start(gpu.device.clone(), gpu.share_families.clone(), mt));
        }
        self.take_ready();
        let mut best: Option<(usize, (u64, u64, u64), (std::cmp::Reverse<u64>, u64))> = None;
        for (i, b) in self.blocks.iter().enumerate() {
            if PAGE_BLOCK - b.used < need {
                continue;
            }
            if let Some(f) = fit(&b.free, need, 256) {
                let key = (std::cmp::Reverse(b.used), f.1);
                if best.is_none_or(|x| key < x.2) {
                    best = Some((i, f, key));
                }
            }
        }
        if let Some((i, f, _)) = best {
            let b = &mut self.blocks[i];
            take_range(&mut b.free, f, need);
            b.used += need;
            self.used += need;
            return Ok(Some((b.id, f.2, b.buffer)));
        }
        if self.blocks.len() >= PAGE_BLOCKS_MAX {
            return Ok(None);
        }
        // (The blocks this flip's pages without room want, those still coming counted.)
        if self.short.0 != flip {
            self.short = (flip, 0);
        }
        self.short.1 += need;
        let want = self.short.1.div_ceil(PAGE_BLOCK).min((PAGE_BLOCKS_MAX - self.blocks.len()) as u64) as u32;
        let Some(h) = self.helper.as_ref() else { return Ok(None) };
        while self.asked < want {
            if h.tx.send(PageJob::Make).is_err() {
                break;
            }
            self.asked += 1;
        }
        if self.asked == 0 {
            return Ok(None);
        }
        self.waited += 1;
        Err("waiting for a block of system memory".into())
    }

    /// A page's range back once the GPU has passed the work recorded so far.
    fn release(&mut self, r: (u32, u64, u64)) {
        self.pending.push(r);
    }

    /// The ranges given back since the last submission, submitted with timeline value `v`.
    pub fn submitted(&mut self, v: u64) {
        for r in self.pending.drain(..) {
            self.queue.push_back((v, r));
        }
    }

    /// The ranges whose submission the GPU has passed (`done`) back in their blocks: a block
    /// left empty freed by the helper while another empty one stays.
    pub fn passed(&mut self, done: u64) {
        while self.queue.front().is_some_and(|q| q.0 <= done) {
            let (_, (id, off, size)) = self.queue.pop_front().unwrap();
            let Some(i) = self.blocks.iter().position(|b| b.id == id) else { continue };
            let b = &mut self.blocks[i];
            b.used = b.used.saturating_sub(size);
            self.used = self.used.saturating_sub(size);
            join_range(&mut b.free, off, size);
            if b.used == 0 && self.blocks.iter().enumerate().any(|(j, x)| j != i && x.used == 0) {
                if let Some(h) = self.helper.as_ref() {
                    let b = self.blocks.swap_remove(i);
                    let _ = h.tx.send(PageJob::Free(b.buffer, b.memory));
                    self.bytes -= PAGE_BLOCK;
                    self.freed += 1;
                }
            }
        }
    }

    /// Everything freed (the GPU idle): the helper stopped, the blocks and the ranges to give
    /// back dropped.
    fn free(&mut self, d: &ash::Device) {
        if let Some(h) = self.helper.take() {
            drop(h.tx);
            if let Some(t) = h.thread {
                let _ = t.join();
            }
            for (b, m) in h.ready.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
                unsafe {
                    d.destroy_buffer(b, None);
                    d.free_memory(m, None);
                }
            }
        }
        for b in self.blocks.drain(..) {
            unsafe {
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
        }
        self.pending.clear();
        self.queue.clear();
        (self.bytes, self.used, self.asked, self.failed_seen, self.short) = (0, 0, 0, 0, (0, 0));
    }
}

/// Views made on the ahead thread (`SparseAhead`, `views_ahead_on`): its view jobs sent and
/// done (each a view made and written into the heap, or a view written), and a submission's wait
/// for those sent before it (`wait`), as `host_writes` for the copies' bytes.
pub mod views_ahead {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    static SENT: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    /// The threads waiting, counted under `LOCK` before they look again, so a job done meanwhile
    /// wakes them. (A flag hid one waiter from the notice once another's wait ended, leaving it to
    /// its 20 ms timeout.)
    static WAITING: AtomicU64 = AtomicU64::new(0);
    static LOCK: Mutex<()> = Mutex::new(());
    static CV: Condvar = Condvar::new();
    /// The waits that waited, their time and the longest (ns); the views made on the thread, their
    /// time and the longest (ns).
    pub static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    pub static MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    /// A job's number, sent next.
    pub(crate) fn next() -> u64 {
        SENT.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// The jobs sent so far: a submission's mark.
    pub fn mark() -> u64 {
        SENT.load(Ordering::SeqCst)
    }

    /// The jobs done so far.
    pub fn done() -> u64 {
        DONE.load(Ordering::SeqCst)
    }

    /// Job `n` done (the jobs are done in order).
    pub(crate) fn finish(n: u64) {
        DONE.fetch_max(n, Ordering::SeqCst);
        if WAITING.load(Ordering::SeqCst) != 0 {
            let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
            CV.notify_all();
        }
    }

    /// Waits until the jobs to `mark` are done. Whether it waited.
    pub fn wait(mark: u64) -> bool {
        if DONE.load(Ordering::SeqCst) >= mark {
            return false;
        }
        let t = Instant::now();
        let mut g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
        WAITING.fetch_add(1, Ordering::SeqCst);
        let mut said = false;
        while DONE.load(Ordering::SeqCst) < mark {
            g = CV.wait_timeout(g, Duration::from_millis(20)).unwrap_or_else(|p| p.into_inner()).0;
            if !said && t.elapsed() >= Duration::from_secs(5) {
                said = true;
                eprintln!("native exec: a submission waits {} s for the views made ahead (done to {} of {mark})", t.elapsed().as_secs(), DONE.load(Ordering::SeqCst));
            }
        }
        WAITING.fetch_sub(1, Ordering::SeqCst);
        drop(g);
        let ns = t.elapsed().as_nanos() as u64;
        WAITS[0].fetch_add(1, Ordering::Relaxed);
        WAITS[1].fetch_add(ns, Ordering::Relaxed);
        WAITS[2].fetch_max(ns, Ordering::Relaxed);
        true
    }
}

/// `DS_NATIVE_DRY_WHOLE=1`: a sparse texture with none of its shape made ahead is made whole, as
/// before (`Exec::make_image_as`).
fn dry_whole() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_DRY_WHOLE").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_VIEWS_AHEAD=0`: the executor makes its views and writes the heap itself, as before
/// (`SparseAhead`'s view jobs).
pub fn views_ahead_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_VIEWS_AHEAD").ok().as_deref() != Some("0"))
}

/// A view as `Exec::image_view` makes it, its parameters worked out (`Exec::view_make`).
#[derive(Clone, Copy)]
pub struct ViewMake {
    image: vk::Image,
    view_type: vk::ImageViewType,
    format: vk::Format,
    components: vk::ComponentMapping,
    range: vk::ImageSubresourceRange,
    storage: bool,
    /// A minimum level of detail of 1 (a texture held without its top level, `tex_less`).
    min_lod: bool,
}

impl ViewMake {
    fn make(&self, d: &ash::Device) -> Result<vk::ImageView, String> {
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if self.storage { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::SAMPLED });
        let mut ci = vk::ImageViewCreateInfo::default().image(self.image).view_type(self.view_type).format(self.format).components(if self.storage { vk::ComponentMapping::default() } else { self.components }).subresource_range(self.range).push_next(&mut usage);
        let mut min = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(1.0);
        if self.min_lod {
            ci = ci.push_next(&mut min);
        }
        vkr(unsafe { d.create_image_view(&ci, None) }, "image view")
    }
}

/// The ahead thread's jobs: a sparse texture's image of a shape, a view made and written into the
/// heap (`fallback` written where it cannot be made), a view written.
enum AheadJob {
    Sparse(ImageDesc, SparseCreate),
    View { n: u64, make: ViewMake, binding: u32, index: u32, fallback: vk::ImageView },
    Write { n: u64, binding: u32, index: u32, view: vk::ImageView },
}

/// What a sparse texture's image is made with (`SparseAhead`'s jobs).
#[derive(Clone, Copy)]
struct SparseCreate {
    flags: vk::ImageCreateFlags,
    extent: vk::Extent3D,
    layers: u32,
    usage: vk::ImageUsageFlags,
}

impl SparseCreate {
    /// The image's create info (shared by the queue families `families` where there are two).
    fn info<'a>(&self, desc: &ImageDesc, families: &'a [u32]) -> vk::ImageCreateInfo<'a> {
        let ci = vk::ImageCreateInfo::default()
            .flags(self.flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(desc.format)
            .extent(self.extent)
            .mip_levels(desc.levels.max(1))
            .array_layers(self.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(self.usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if families.len() > 1 {
            ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families)
        } else {
            ci
        }
    }
}

/// Sparse textures' images made ahead by shape on a thread of their own: creating one took the
/// executor's thread 0.35 ms on average and up to 26 ms (984 of the 1,020 ms it spent making
/// them in a walk, its requirements and its slab ranges the rest, run -234305), the driver
/// reserving the whole image's addresses. A shape met with none ready is made whole that time and
/// more of it asked for, twice as many each time it runs dry (32 at most), one again for each
/// taken. Made on the executor's thread, the flips of 100 ms or more were 24 and 33 in two walks
/// against 10 and 24 without sparse textures; made ahead 11 and 19 against 14 and 21 (runs
/// -232753 to -235813, NATIVE-FINDINGS.md 2026-12-07).
struct SparseAhead {
    tx: std::sync::mpsc::Sender<AheadJob>,
    ready: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<ImageDesc, Vec<vk::Image>>>>,
    /// The views made by the view jobs, not yet taken (`Exec::views_made`): each job's number and
    /// its view, or why it could not be made.
    views: std::sync::Arc<std::sync::Mutex<Vec<(u64, Result<vk::ImageView, String>)>>>,
    /// Each shape's spares wanted, and those asked for not yet taken (ready or being made).
    want: std::collections::HashMap<ImageDesc, (u32, u32)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl SparseAhead {
    fn start(d: ash::Device, families: Vec<u32>, heap: vk::DescriptorSet) -> SparseAhead {
        use std::sync::atomic::Ordering::Relaxed;
        let (tx, rx) = std::sync::mpsc::channel::<AheadJob>();
        let ready: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<ImageDesc, Vec<vk::Image>>>> = Default::default();
        let views: std::sync::Arc<std::sync::Mutex<Vec<(u64, Result<vk::ImageView, String>)>>> = Default::default();
        let (r, vs) = (ready.clone(), views.clone());
        let thread = std::thread::Builder::new()
            .name("native-sparse-ahead".into())
            .spawn(move || {
                // (The view jobs before the images: a view waits for no more than one image being
                // made. Made by the executor while this thread made an image, a view waited for the
                // driver's lock between them, ~0.27-0.35 ms against ~0.02 alone, ~0.9-1.0 s of the
                // executor's thread a walk, runs -165053 and -170030. But an image of a shape with
                // none left ready goes first, one a round: behind every view, 207 textures were
                // made whole for want of one against 71, run -171307.)
                let mut jobs: std::collections::VecDeque<AheadJob> = std::collections::VecDeque::new();
                let mut images: std::collections::VecDeque<(ImageDesc, SparseCreate)> = std::collections::VecDeque::new();
                let make_image = |desc: ImageDesc, c: SparseCreate| {
                    let ci = c.info(&desc, &families);
                    if let Ok(img) = crate::gpu::driver_call(1, || unsafe { d.create_image(&ci, None) }) {
                        r.lock().unwrap_or_else(|e| e.into_inner()).entry(desc).or_default().push(img);
                    }
                };
                loop {
                    if jobs.is_empty() && images.is_empty() {
                        match rx.recv() {
                            Ok(j) => jobs.push_back(j),
                            Err(_) => break,
                        }
                    }
                    while let Ok(j) = rx.try_recv() {
                        match j {
                            AheadJob::Sparse(desc, c) => images.push_back((desc, c)),
                            j => jobs.push_back(j),
                        }
                    }
                    let mut made = false;
                    if !jobs.is_empty() {
                        let none_ready = {
                            let g = r.lock().unwrap_or_else(|e| e.into_inner());
                            images.iter().position(|(d, _)| g.get(d).is_none_or(|v| v.is_empty()))
                        };
                        if let Some((desc, c)) = none_ready.and_then(|i| images.remove(i)) {
                            make_image(desc, c);
                            made = true;
                        }
                    }
                    while let Some(j) = jobs.pop_front() {
                        match j {
                            AheadJob::Sparse(desc, c) => images.push_back((desc, c)),
                            AheadJob::View { n, make, binding, index, fallback } => {
                                let t = std::time::Instant::now();
                                let v = make.make(&d);
                                let ns = t.elapsed().as_nanos() as u64;
                                views_ahead::MADE[0].fetch_add(1, Relaxed);
                                views_ahead::MADE[1].fetch_add(ns, Relaxed);
                                views_ahead::MADE[2].fetch_max(ns, Relaxed);
                                crate::gpu::heap_write(&d, heap, binding, index, *v.as_ref().unwrap_or(&fallback), vk::Sampler::null());
                                vs.lock().unwrap_or_else(|e| e.into_inner()).push((n, v));
                                views_ahead::finish(n);
                            }
                            AheadJob::Write { n, binding, index, view } => {
                                crate::gpu::heap_write(&d, heap, binding, index, view, vk::Sampler::null());
                                views_ahead::finish(n);
                            }
                        }
                    }
                    if !made {
                        if let Some((desc, c)) = images.pop_front() {
                            make_image(desc, c);
                        }
                    }
                }
            })
            .ok();
        SparseAhead { tx, ready, views, want: std::collections::HashMap::new(), thread }
    }

    /// A sparse image of `desc` made ahead, None when none is ready; more asked for either way.
    fn take(&mut self, desc: &ImageDesc, c: SparseCreate) -> Option<vk::Image> {
        let got = self.ready.lock().unwrap_or_else(|e| e.into_inner()).get_mut(desc).and_then(|v| v.pop());
        let w = self.want.entry(*desc).or_insert((0, 0));
        match got {
            Some(_) => w.1 = w.1.saturating_sub(1),
            None => w.0 = (w.0 * 2).clamp(2, 32),
        }
        while w.1 < w.0 {
            if self.tx.send(AheadJob::Sparse(*desc, c)).is_err() {
                break;
            }
            w.1 += 1;
        }
        got
    }

    fn free(self, d: &ash::Device) {
        drop(self.tx);
        if let Some(t) = self.thread {
            let _ = t.join();
        }
        for (_, v) in self.views.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
            if let Ok(v) = v {
                unsafe { d.destroy_image_view(v, None) };
            }
        }
        for (_, v) in self.ready.lock().unwrap_or_else(|e| e.into_inner()).drain() {
            for i in v {
                unsafe { d.destroy_image(i, None) };
            }
        }
    }
}

/// Image memory: slabs per memory type (`SLAB`), and with `DS_NATIVE_IMAGE_SLABS=0` blocks per
/// memory type, each filled from its start.
#[derive(Default)]
pub struct ImageArena {
    /// Set at device creation only. Advertising the extension is insufficient.
    pub(crate) maintenance8: bool,
    // One bounded graphics-queue scratch allocation. Don't retry a failed
    // allocation every flip. Oversize copies keep the original ring path.
    depth_bridge: Option<crate::gpu::Buffer>,
    bridge_limit: u64,
    blocks: Vec<(u32, vk::DeviceMemory, u64)>,
    /// The slabs by number (None: freed), the helper, the slabs' bytes now, and the slabs taken
    /// from the helper, made on the executor's thread, and freed empty.
    slabs: Vec<Option<Slab>>,
    helper: Option<SlabHelper>,
    /// Sparse textures' images made ahead (`SparseAhead`).
    sparse_ahead: Option<SparseAhead>,
    /// Sparse textures with none of their shape made ahead yet (made here, or whole with
    /// `DS_NATIVE_DRY_WHOLE=1`).
    pub sparse_unready: u64,
    /// The slab being drained (`set_draining`): no new image is placed there.
    draining: Option<u32>,
    /// The image made next gets memory of its own, not a slab's range (set by the registry
    /// around `make_image` for its dummies, kept for the run: one in a slab kept that slab from
    /// emptying, its draining stuck there, run -203956).
    pub own_next: bool,
    /// The texture made next is held without its top level where it can be (`make_texture`'s
    /// `less`), and the textures so held so far and the bytes their top levels would take.
    top_left_next: bool,
    pub top_left_made: u64,
    pub top_left_bytes: u64,
    /// No slab made ahead (`set_ahead`), and the spares freed unused so far.
    ahead_off: bool,
    pub ahead_freed: u64,
    /// The slabs' memory in video memory, and in system memory (a refusal's, `place`).
    pub slab_bytes: u64,
    pub sys_slab_bytes: u64,
    pub slab_counts: [u64; 3],
    /// New slabs by why none of the slabs held took the image (`place`): none of its memory type
    /// yet, the drained one had a range it fitted, the others' free bytes enough but no range of
    /// them, the others full; and the first of them described for the log (taken by the runtime).
    pub slab_why: [u64; 4],
    pub slab_notes: Vec<String>,
    slab_noted: u32,
    /// Images whose memory of their own was freed.
    pub own_freed: u64,
    /// Memory another device on this GPU exported, imported once each (by the exporter's id: its
    /// memory, bytes and whether it is video memory), and the images made over it now and their
    /// bytes (`make_image_over`).
    imports: std::collections::HashMap<u64, (vk::DeviceMemory, u64, bool)>,
    /// The bytes imported so far (given back ones too).
    pub imported_bytes: u64,
    /// The imports held now, bytes, and those in video memory: the driver counts these in the
    /// process's use of the device-local heap once more, for this device beside the exporter's
    /// (VK_EXT_memory_budget and Windows' own count alike; NATIVE-FINDINGS 2026-12-03).
    pub imports_held: u64,
    pub imports_local: u64,
    pub shared: u64,
    pub shared_bytes: u64,
    /// Images given memory of their own, and those retired (`retire_image`) and their bytes.
    pub dedicated: u64,
    pub retired: u64,
    pub retired_bytes: u64,
    pub bytes: u64,
    /// Pages' system memory (`PageArena`).
    pub pages: PageArena,
}

impl ImageArena {
    /// The blocks' and slabs' memory (bytes) and the imports held (count, bytes), for the memory
    /// line.
    pub fn census(&self) -> (u64, usize, u64) {
        (self.blocks.len() as u64 * IMAGE_BLOCK + self.slab_bytes, self.imports.len(), self.imports_held)
    }

    /// The slabs' bytes given out now, those in video memory.
    pub fn slab_used(&self) -> u64 {
        self.slabs.iter().flatten().filter(|s| crate::gpu::is_local_type(s.mt)).map(|s| s.used).sum()
    }

    /// The same of the slabs in system memory (a refusal's, `place`).
    pub fn sys_slab_used(&self) -> u64 {
        self.slabs.iter().flatten().filter(|s| !crate::gpu::is_local_type(s.mt)).map(|s| s.used).sum()
    }

    /// Whether slab `s` is in system memory (a refusal's, `place`).
    pub fn slab_in_system(&self, s: u32) -> bool {
        self.slabs.get(s as usize).and_then(|x| x.as_ref()).is_some_and(|x| !crate::gpu::is_local_type(x.mt))
    }

    /// Slab `s` drained from now on (None: none): `place` puts no new image there, so it empties
    /// as its images are given back and is freed (`give_back`).
    pub fn set_draining(&mut self, s: Option<u32>) {
        self.draining = s;
    }

    /// Slabs made ahead or not. Under video memory's pressure a spare slab (256 MiB a memory
    /// type, made ahead whenever one is taken) is video memory no image uses: off, the spares are
    /// freed and a slab is made when needed, on the executor's thread (2-4 ms each).
    pub fn set_ahead(&mut self, on: bool) {
        self.ahead_off = !on;
        if on {
            return;
        }
        if let Some(h) = self.helper.as_ref() {
            let spare: Vec<vk::DeviceMemory> = h.ready.lock().unwrap_or_else(|e| e.into_inner()).drain().map(|(_, m)| m).collect();
            for m in spare {
                let _ = h.tx.send(SlabJob::Free(m));
                self.ahead_freed += 1;
            }
        }
    }

    /// The slabs made ahead and not yet taken.
    pub fn ahead_now(&self) -> u64 {
        self.helper.as_ref().map_or(0, |h| h.ready.lock().unwrap_or_else(|e| e.into_inner()).len() as u64)
    }

    /// The slab being drained, while it stands.
    pub fn draining(&self) -> Option<u32> {
        self.draining.filter(|&s| self.slabs.get(s as usize).is_some_and(|x| x.is_some()))
    }

    /// Whether slab `s` is the only one of its memory type (freed only while another remains).
    pub fn slab_alone(&self, s: u32) -> bool {
        let Some(Some(x)) = self.slabs.get(s as usize) else { return true };
        !self.slabs.iter().enumerate().any(|(j, y)| j != s as usize && y.as_ref().is_some_and(|y| y.mt == x.mt))
    }

    pub fn free(&mut self, d: &ash::Device) {
        if let Some(a) = self.sparse_ahead.take() {
            a.free(d);
        }
        if let Some(b) = self.depth_bridge.take() {
            crate::gpu::free_buffer_on(d, b);
        }
        self.pages.free(d);
        if let Some(h) = self.helper.take() {
            drop(h.tx);
            if let Some(t) = h.thread {
                let _ = t.join();
            }
            for (_, m) in h.ready.lock().unwrap_or_else(|e| e.into_inner()).drain() {
                unsafe { d.free_memory(m, None) };
            }
        }
        for s in self.slabs.drain(..).flatten() {
            unsafe { d.free_memory(s.mem, None) };
        }
        self.slab_bytes = 0;
        self.sys_slab_bytes = 0;
        for (_, m, _) in self.blocks.drain(..) {
            unsafe { d.free_memory(m, None) };
        }
    }

    /// A range of `need` bytes at `align` in a slab of memory type `mt` (the smallest free range
    /// it fits), a new slab when none has one: the slab, the offset and its memory. When the
    /// driver refuses a new slab for want of video memory, in a slab of type `sys` instead (system
    /// memory's, `Gpu::system_memory_type`), those with room first.
    fn place(&mut self, d: &ash::Device, mt: u32, sys: Option<u32>, need: u64, align: u64) -> Result<(u32, u64, vk::DeviceMemory), String> {
        // (The fullest slab with room first, its smallest fitting range: the emptier slabs then
        // empty as their images are given back, and are freed, `give_back`. By the smallest range
        // alone, a nearly empty slab with a range that fitted kept taking new images.)
        let mut best: Option<(usize, (u64, u64, u64), (std::cmp::Reverse<u64>, u64))> = None;
        for (i, s) in self.slabs.iter().enumerate() {
            let Some(s) = s else { continue };
            if s.mt != mt || SLAB - s.used < need || self.draining == Some(i as u32) {
                continue;
            }
            if let Some(f) = fit(&s.free, need, align) {
                let key = (std::cmp::Reverse(s.used), f.1);
                if best.is_none_or(|b| key < b.2) {
                    best = Some((i, f, key));
                }
            }
        }
        let (i, range) = match best.map(|b| (b.0, b.1)) {
            Some(b) => b,
            None => {
                self.note_new_slab(mt, need, align);
                let helper = self.helper.get_or_insert_with(|| SlabHelper::start(d.clone()));
                let ahead = helper.ready.lock().unwrap_or_else(|e| e.into_inner()).remove(&mt);
                let mem = match ahead {
                    Some(m) => {
                        self.slab_counts[0] += 1;
                        m
                    }
                    None => match crate::gpu::alloc(d, &vk::MemoryAllocateInfo::default().allocation_size(SLAB).memory_type_index(mt)) {
                        Ok(m) => {
                            self.slab_counts[1] += 1;
                            m
                        }
                        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) if sys.is_some_and(|t| t != mt) => {
                            let r = self.place(d, sys.unwrap_or(mt), None, need, align);
                            crate::gpu::note_refused(crate::gpu::Refused::Slab, need, r.is_ok());
                            return r;
                        }
                        Err(e) => {
                            if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY {
                                crate::gpu::note_refused(crate::gpu::Refused::Slab, need, false);
                            }
                            return Err(format!("an image slab: {e:?}"));
                        }
                    },
                };
                // (Video memory's slabs alone made ahead: one of system memory's waits for a
                // refusal.)
                if !self.ahead_off && crate::gpu::is_local_type(mt) {
                    let _ = helper.tx.send(SlabJob::Make(mt));
                }
                if crate::gpu::is_local_type(mt) {
                    self.slab_bytes += SLAB;
                } else {
                    self.sys_slab_bytes += SLAB;
                }
                let s = Slab { mt, mem, free: std::collections::BTreeMap::from([(0, SLAB)]), used: 0 };
                let i = match self.slabs.iter().position(|s| s.is_none()) {
                    Some(i) => {
                        self.slabs[i] = Some(s);
                        i
                    }
                    None => {
                        self.slabs.push(Some(s));
                        self.slabs.len() - 1
                    }
                };
                crate::addrbook::name_of(mem, || crate::addrbook::Name::Slab { n: i as u32, mt });
                (i, (0, SLAB, 0))
            }
        };
        let s = self.slabs[i].as_mut().ok_or("a slab gone")?;
        take_range(&mut s.free, range, need);
        s.used += need;
        Ok((i as u32, range.2, s.mem))
    }

    /// Why a new slab of memory type `mt` is made for `need` bytes at `align` (`slab_why`), the
    /// first 24 described: the slabs held then (used, free and largest free range, MiB).
    fn note_new_slab(&mut self, mt: u32, need: u64, align: u64) {
        let same = || self.slabs.iter().enumerate().filter_map(|(i, s)| s.as_ref().filter(|s| s.mt == mt).map(|s| (i as u32, s)));
        let drained_fits = same().any(|(i, s)| self.draining == Some(i) && fit(&s.free, need, align).is_some());
        let free: u64 = same().filter(|(i, _)| self.draining != Some(*i)).map(|(_, s)| SLAB - s.used).sum();
        let why = if same().next().is_none() {
            0
        } else if drained_fits {
            1
        } else if free >= need {
            2
        } else {
            3
        };
        self.slab_why[why] += 1;
        if why > 0 && self.slab_noted < 24 {
            self.slab_noted += 1;
            let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
            let held: Vec<String> = same()
                .map(|(i, s)| {
                    let big = s.free.values().copied().max().unwrap_or(0);
                    format!("{i}: {:.1}/{:.1}/{:.1}{}", mib(s.used), mib(SLAB - s.used), mib(big), if self.draining == Some(i) { " drained" } else { "" })
                })
                .collect();
            let others: u64 = self.slabs.iter().flatten().filter(|s| s.mt != mt).map(|s| SLAB - s.used).sum();
            self.slab_notes.push(format!("a new slab of memory type {mt} for {:.2} MiB at {align:#x} ({}): its type's slabs (used/free/largest free range, MiB) {}; other types' free {:.1} MiB", mib(need), ["none of its type", "the drained slab had a range", "the free bytes enough, no range", "the slabs full"][why], held.join(", "), mib(others)));
        }
    }

    /// A range a destroyed image held, back to its slab (the GPU done with it): a slab left empty
    /// is freed by the helper while another slab of its type remains.
    pub fn give_back(&mut self, (slab, off, size): (u32, u64, u64)) {
        let Some(Some(s)) = self.slabs.get_mut(slab as usize) else { return };
        s.used = s.used.saturating_sub(size);
        join_range(&mut s.free, off, size);
        let (mt, empty) = (s.mt, s.used == 0);
        // (The last empty slab of its type kept for the next image, unless it is in system memory,
        // a refusal's: freed as soon as it empties.)
        if empty && (!crate::gpu::is_local_type(mt) || self.slabs.iter().enumerate().any(|(j, x)| j != slab as usize && x.as_ref().is_some_and(|x| x.mt == mt))) {
            if let (Some(s), Some(h)) = (self.slabs[slab as usize].take(), self.helper.as_ref()) {
                let _ = h.tx.send(SlabJob::Free(s.mem));
                if crate::gpu::is_local_type(s.mt) {
                    self.slab_bytes -= SLAB;
                } else {
                    self.sys_slab_bytes -= SLAB;
                }
                self.slab_counts[2] += 1;
                if self.draining == Some(slab) {
                    self.draining = None;
                }
            }
        }
    }
}

fn is_depth(f: vk::Format) -> bool {
    matches!(f, vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT)
}

/// An image's content in system memory (`Exec::page_out`): the buffer, its memory, its bytes and
/// the regions of its levels (their offsets in the buffer), and its range of a block of the
/// pages' arena (block, offset, bytes; the buffer then the block's, the memory null) or None
/// (a buffer of its own).
pub struct Paged {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub bytes: u64,
    pub regions: Vec<vk::BufferImageCopy>,
    range: Option<(u32, u64, u64)>,
}

/// Block-compressed formats: (block width, height, bytes).
pub fn block_of(f: vk::Format) -> Option<(u32, u32, u32)> {
    use vk::Format as F;
    match f {
        F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK | F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => Some((4, 4, 8)),
        F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK | F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK | F::BC5_UNORM_BLOCK | F::BC5_SNORM_BLOCK | F::BC6H_UFLOAT_BLOCK | F::BC6H_SFLOAT_BLOCK | F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK => Some((4, 4, 16)),
        _ => None,
    }
}

/// `DS_NATIVE_ZERO_IMAGES=0` off: every image the executor makes in its own video memory begins
/// zeroed (all its levels and layers; not block-compressed ones, which are textures filled from
/// main's cache), as the title's memory read where it first used it. An image no fill reaches
/// (written by the GPU alone, so main's cache never holds it) began with whatever the video memory
/// held: the suspected root of the level load's intermittent fault (the fog's scattering volume
/// NaN at its first frames over the level, kept by its frame-to-frame state; NATIVE.md), which
/// main's nested blocks made more frequent.
/// Texture Detail, the PC setting (`set_tex_detail`): 0 Automatic, 1 Full, 2 Reduced. Reduced, and
/// Automatic on a card whose video memory budget at the start is under `TEX_AUTO_BELOW_MIB`
/// (`set_tex_auto`): block-compressed textures of 512x512 and more held without their top level,
/// sampled from their second (a view's lowest level, VK_EXT_image_view_min_lod), the top level
/// neither filled nor given video memory: close up they look as the game's next level down. A
/// trade-off for cards of 6 GB: at the defaults the images the last 2 flips used are 3.0-3.8 GB,
/// with the mirror's and the driver's 4.3-5.3 GB, more than the ~4.8-5.3 GB Windows gives such a
/// card beside Chrome and Discord (NATIVE-FINDINGS.md 2026-12-07 and 2026-12-12).
/// `DS_NATIVE_TEX_LESS=1` or `=0` (tests) holds it on or off whatever the setting.
static TEX_DETAIL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static TEX_AUTO_LESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A budget under this many MiB at the start makes Automatic Reduced: an 8 GB card's is ~6.8-7.4
/// GB beside Chrome and Discord, a 6 GB card's ~4.8-5.6.
pub const TEX_AUTO_BELOW_MIB: u64 = 6144;

fn tex_less_forced() -> Option<bool> {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DS_NATIVE_TEX_LESS").ok().as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    })
}

pub fn tex_less() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    tex_less_forced().unwrap_or_else(|| match TEX_DETAIL.load(Relaxed) {
        1 => false,
        2 => true,
        _ => TEX_AUTO_LESS.load(Relaxed),
    })
}

/// Whether Texture Detail is Automatic (and no test switch forces a choice): only then may the
/// executor decide `tex_less` on its own (`set_tex_auto`).
pub fn tex_detail_automatic() -> bool {
    tex_less_forced().is_none() && TEX_DETAIL.load(std::sync::atomic::Ordering::Relaxed) == 0
}

/// The setting's choice (0 Automatic, 1 Full, 2 Reduced): whether `tex_less` changed with it.
pub fn set_tex_detail(choice: u8) -> bool {
    let was = tex_less();
    TEX_DETAIL.store(choice.min(2), std::sync::atomic::Ordering::Relaxed);
    was != tex_less()
}

/// Automatic's choice for this card (`TEX_AUTO_BELOW_MIB`): whether `tex_less` changed with it.
pub fn set_tex_auto(less: bool) -> bool {
    let was = tex_less();
    TEX_AUTO_LESS.store(less, std::sync::atomic::Ordering::Relaxed);
    was != tex_less()
}

/// Views of a texture held without its top level that asked for its top level alone (a view's
/// lowest level cannot lie past its last): given its second level instead (`image_view`).
pub static TOP_ALONE_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn zero_images() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ZERO_IMAGES").ok().as_deref() != Some("0"))
}

impl Exec {
    /// A device image of `d` (all its levels and layers), in GENERAL layout
    /// once the work recorded next runs: sampled and copied, storage where
    /// the device allows it for the format (its views may differ:
    /// MUTABLE_FORMAT with EXTENDED_USAGE, as the translated renderer's).
    pub fn make_image(&mut self, d: &ImageDesc) -> Result<NImage, String> {
        self.make_image_as(d, false)
    }

    /// A texture's image: with `sparse`, where the device and the format allow it, a sparse one
    /// (`Sparse`) whose parts get video memory only as they are filled (`bind_parts`): the mips
    /// the title has not streamed in take none. With `less` too (`tex_less`), its top level
    /// never bound and its views sampling from the second, where its top level lies below its
    /// mip tail. Else `make_image`'s.
    pub fn make_texture(&mut self, d: &ImageDesc, sparse: bool, less: bool) -> Result<NImage, String> {
        if sparse && self.gpu.sparse_image && super::submit_thread_on() {
            self.images.top_left_next = less && self.gpu.min_lod;
            let r = self.make_image_as(d, true);
            self.images.top_left_next = false;
            match r {
                Ok(n) => {
                    self.stats.sparse_made += 1;
                    return Ok(n);
                }
                Err(e) => {
                    self.stats.sparse_refused += 1;
                    *self.sparse_why.entry(e).or_insert(0) += 1;
                }
            }
        }
        self.make_image_as(d, false)
    }

    fn make_image_as(&mut self, d: &ImageDesc, sparse: bool) -> Result<NImage, String> {
        let chain = chain_levels(d);
        if d.levels > chain {
            self.stats.levels_clamped += 1;
        }
        let d = &ImageDesc { levels: d.levels.clamp(1, chain), ..*d };
        let depth = is_depth(d.format);
        let block = block_of(d.format).is_some();
        let mut flags = if depth { vk::ImageCreateFlags::empty() } else { vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE };
        if d.cube && d.layers % 6 == 0 && !d.ty3d {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if sparse {
            if d.ty3d || depth {
                return Err("a volume or depth".into());
            }
            flags |= vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY;
        }
        let (ty, extent, layers) = if d.ty3d {
            (vk::ImageType::TYPE_3D, vk::Extent3D { width: d.width, height: d.height, depth: d.layers.max(1) }, 1)
        } else {
            (vk::ImageType::TYPE_2D, vk::Extent3D { width: d.width, height: d.height, depth: 1 }, d.layers.max(1))
        };
        let base_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let wants: Vec<vk::ImageUsageFlags> = if depth {
            vec![base_usage | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, base_usage]
        } else if block {
            vec![base_usage]
        } else {
            vec![base_usage | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT, base_usage | vk::ImageUsageFlags::STORAGE, base_usage]
        };
        // (The first usage the device takes for this format and shape.)
        let mut usage = None;
        for u in wants {
            if let Ok(p) = unsafe { self.gpu.instance.get_physical_device_image_format_properties(self.gpu.pdev, d.format, ty, vk::ImageTiling::OPTIMAL, u, flags) } {
                usage = Some((u, p));
                break;
            }
        }
        let (usage, lim) = usage.ok_or_else(|| format!("no usage the device offers for {:?} {}x{}x{} ({} levels)", d.format, d.width, d.height, d.layers, d.levels))?;
        if sparse {
            let k = (d.format, usage, d.cube);
            let ok = match self.sparse_fmt.get(&k) {
                Some(&ok) => ok,
                None => {
                    let p = unsafe { self.gpu.instance.get_physical_device_sparse_image_format_properties(self.gpu.pdev, d.format, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, usage, vk::ImageTiling::OPTIMAL) };
                    let ok = p.iter().any(|q| q.aspect_mask.contains(vk::ImageAspectFlags::COLOR));
                    self.sparse_fmt.insert(k, ok);
                    ok
                }
            };
            if !ok {
                return Err(format!("the device has no sparse {:?} images", d.format));
            }
        }
        // (Past the device's limits for this format and shape an image is refused, not made:
        // one made past them is laid out past its memory, `chain_levels`.)
        if extent.width > lim.max_extent.width || extent.height > lim.max_extent.height || extent.depth > lim.max_extent.depth || layers > lim.max_array_layers || d.levels > lim.max_mip_levels {
            return Err(format!("{:?} {}x{}x{} ({} levels) {} for it ({}x{}x{}, {} layers, {} levels)", d.format, d.width, d.height, d.layers, d.levels, super::PAST_LIMITS, lim.max_extent.width, lim.max_extent.height, lim.max_extent.depth, lim.max_array_layers, lim.max_mip_levels));
        }
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(d.format)
            .extent(extent)
            .mip_levels(d.levels.max(1))
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let ci = if self.gpu.share_families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.gpu.share_families) } else { ci };
        let tc = std::time::Instant::now();
        if sparse {
            let c = SparseCreate { flags, extent, layers, usage };
            // (None of its shape ready: made here, sparse still, rather than whole: whole, its
            // levels not streamed in held video memory too. `DS_NATIVE_DRY_WHOLE=1` makes it whole,
            // as before: 71 textures a walk, 178-207 once the views went ahead of the images on
            // the ahead thread, runs -171307 and -171741.)
            let image = match self.ahead().take(d, c) {
                Some(image) => image,
                None if dry_whole() => {
                    self.images.sparse_unready += 1;
                    return Err("none of its shape made ahead yet".into());
                }
                None => {
                    self.images.sparse_unready += 1;
                    let ci = c.info(d, &self.gpu.share_families);
                    vkr(crate::gpu::driver_call(1, || unsafe { self.gpu.device.create_image(&ci, None) }), "sparse image")?
                }
            };
            self.stats.sparse_ns[0] += tc.elapsed().as_nanos() as u64;
            let r = self.sparse_setup(image, d, usage, depth);
            self.stats.sparse_ns[3] = self.stats.sparse_ns[3].max(tc.elapsed().as_nanos() as u64);
            return r;
        }
        let image = vkr(unsafe { self.gpu.device.create_image(&ci, None) }, "image")?;
        let mut alone = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut alone);
        unsafe { self.gpu.device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut req2) };
        let req = req2.memory_requirements;
        let must_alone = alone.requires_dedicated_allocation == vk::TRUE;
        let mut slab = None;
        let placed = (|| -> Result<vk::DeviceMemory, String> {
            let mt = self.gpu.device_memory_type(req.memory_type_bits).ok_or("no device memory type for an image")?;
            let sys = self.gpu.system_memory_type(req.memory_type_bits);
            let need = req.size;
            if slabs_on() && need < OWN_MIN && !must_alone && !self.images.own_next {
                let (i, at, memory) = self.images.place(&self.gpu.device, mt, sys, need, req.alignment)?;
                if let Err(e) = vkr(unsafe { self.gpu.device.bind_image_memory(image, memory, at) }, "bind image") {
                    self.images.give_back((i, at, need));
                    return Err(e);
                }
                slab = Some((i, at, need));
                return Ok(vk::DeviceMemory::null());
            }
            if need >= DEDICATED_MIN || slabs_on() {
                let mk = |t: u32| {
                    let mut ded = vk::MemoryDedicatedAllocateInfo::default().image(image);
                    crate::gpu::alloc(&self.gpu.device, &vk::MemoryAllocateInfo::default().allocation_size(need).memory_type_index(t).push_next(&mut ded))
                };
                let (m, _) = vkr(crate::gpu::or_system(crate::gpu::Refused::Own, need, mt, sys, mk), "image memory")?;
                if let Err(e) = vkr(unsafe { self.gpu.device.bind_image_memory(image, m, 0) }, "bind image") {
                    unsafe { self.gpu.device.free_memory(m, None) };
                    return Err(e);
                }
                self.images.dedicated += 1;
                return Ok(m);
            }
            let at = self.images.blocks.iter_mut().rev().find(|b| b.0 == mt && b.2.next_multiple_of(req.alignment) + need <= IMAGE_BLOCK.max(need));
            let (memory, offset) = match at {
                Some(b) => {
                    let o = b.2.next_multiple_of(req.alignment);
                    b.2 = o + need;
                    (b.1, o)
                }
                None => {
                    let size = IMAGE_BLOCK.max(need);
                    // (`DS_NATIVE_IMAGE_SLABS=0`, diagnosis: refused, it fails as before.)
                    let m = vkr(crate::gpu::alloc(&self.gpu.device, &vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(mt)), "image memory")?;
                    self.images.blocks.push((mt, m, need));
                    (m, 0)
                }
            };
            vkr(unsafe { self.gpu.device.bind_image_memory(image, memory, offset) }, "bind image")?;
            Ok(vk::DeviceMemory::null())
        })();
        let mem = match placed {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.gpu.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        self.images.bytes += req.size;
        crate::addrbook::name_of(image, || crate::addrbook::Name::Image { format: d.format, w: d.width, h: d.height, layers: d.layers, levels: d.levels, bytes: req.size, slab: slab.map(|(i, at, _)| (i, at)) });
        if mem != vk::DeviceMemory::null() {
            use ash::vk::Handle;
            crate::addrbook::name_of(mem, || crate::addrbook::Name::OwnMemory { image: image.as_raw(), bytes: req.size });
        }
        let aspect = self.made_general(image, d, depth, block)?;
        Ok(NImage { image, desc: *d, aspect, storage: usage.contains(vk::ImageUsageFlags::STORAGE), bytes: req.size, mem, shared: false, pin: None, slab, sparse: None })
    }

    /// A new image into GENERAL before any use (the barrier recorded in the next work), then
    /// zeroed (`zero_images`; not block-compressed ones): the aspect its copies and views use.
    fn made_general(&mut self, image: vk::Image, d: &ImageDesc, depth: bool, block: bool) -> Result<vk::ImageAspectFlags, String> {
        let aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let full = if d.format == vk::Format::D32_SFLOAT_S8_UINT || d.format == vk::Format::D24_UNORM_S8_UINT || d.format == vk::Format::D16_UNORM_S8_UINT { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { aspect };
        let range = vk::ImageSubresourceRange { aspect_mask: full, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS };
        // (A depth image's clear is the graphics queue's.)
        self.gfx_for(full)?;
        let cb = self.cb()?;
        let b = [vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(range)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        unsafe { self.rc.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b) };
        // (Zeroed after the change of layout, before any use: `zero_images`. A sparse texture's
        // clear reaches its bound mip tail only.)
        if zero_images() && !block {
            unsafe {
                if depth {
                    self.rc.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 }, &[range]);
                } else {
                    self.rc.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { uint32: [0; 4] }, &[range]);
                }
            }
            self.stats.images_zeroed += 1;
        }
        self.need_full();
        Ok(aspect)
    }

    /// `make_texture`'s sparse image made: its layout (the sparse block, its mip tail), its mip
    /// tail bound now (one slab range for every layer's), its parts left unbound.
    fn sparse_setup(&mut self, image: vk::Image, d: &ImageDesc, usage: vk::ImageUsageFlags, depth: bool) -> Result<NImage, String> {
        let dev = &self.gpu.device;
        let tr = std::time::Instant::now();
        let req = unsafe { dev.get_image_memory_requirements(image) };
        let sreq = unsafe { dev.get_image_sparse_memory_requirements(image) };
        self.stats.sparse_ns[1] += tr.elapsed().as_nanos() as u64;
        let color = sreq.iter().find(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::COLOR)).copied();
        let meta = sreq.iter().any(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::METADATA));
        let mt = self.gpu.device_memory_type(req.memory_type_bits);
        let (levels, layers) = (d.levels.max(1), d.layers.max(1));
        let page = req.alignment.max(1);
        let why = match (color, mt) {
            _ if meta => Some("its metadata would need binding".to_string()),
            (None, _) => Some("no sparse colour layout".to_string()),
            (_, None) => Some("no device memory type".to_string()),
            (Some(c), _) if c.image_mip_tail_first_lod == 0 => Some("all of it in the mip tail".to_string()),
            (Some(c), _) if c.format_properties.image_granularity.width == 0 || c.format_properties.image_granularity.height == 0 || page > SPARSE_RANGE => Some(format!("a sparse block of {page} bytes, {}x{}", c.format_properties.image_granularity.width, c.format_properties.image_granularity.height)),
            (Some(c), _) if (d.width.div_ceil(c.format_properties.image_granularity.width) as u64 * d.height.div_ceil(c.format_properties.image_granularity.height) as u64 * page) > SLAB / 2 => Some("a level larger than half a slab".to_string()),
            _ => None,
        };
        if let Some(w) = why {
            unsafe { dev.destroy_image(image, None) };
            return Err(w);
        }
        let (c, mt) = (color.unwrap_or_default(), mt.unwrap_or(0));
        let g = c.format_properties.image_granularity;
        let tail_first = c.image_mip_tail_first_lod.min(levels);
        // (Its top level left out: only below the mip tail and with a level after it.)
        let top_left = self.images.top_left_next && tail_first >= 1 && levels >= 2;
        if top_left {
            let (bw, bh) = (d.width.div_ceil(g.width) as u64, d.height.div_ceil(g.height) as u64);
            self.images.top_left_made += 1;
            self.images.top_left_bytes += bw * bh * page * layers as u64;
        }
        let sys = self.gpu.system_memory_type(req.memory_type_bits);
        let mut sp = Sparse { page, gran: (g.width, g.height), tail_first, layers, mt, sys, bound: vec![false; (tail_first * layers) as usize], whole: false, ranges: Vec::new(), held: 0, full: req.size, top_left };
        if tail_first < levels {
            let single = c.format_properties.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
            let n = if single { 1 } else { layers } as u64;
            let each = c.image_mip_tail_size.next_multiple_of(page);
            let need = each * n;
            let tp = std::time::Instant::now();
            let placed = if need <= SLAB { self.images.place(&self.gpu.device, mt, sp.sys, need, page) } else { Err(format!("a mip tail of {need} bytes")) };
            self.stats.sparse_ns[2] += tp.elapsed().as_nanos() as u64;
            let (slab, at, mem) = match placed {
                Ok(x) => x,
                Err(e) => {
                    unsafe { self.gpu.device.destroy_image(image, None) };
                    return Err(e);
                }
            };
            let binds: Vec<vk::SparseMemoryBind> = (0..n).map(|k| vk::SparseMemoryBind { resource_offset: c.image_mip_tail_offset + k * c.image_mip_tail_stride, size: c.image_mip_tail_size, memory: mem, memory_offset: at + k * each, flags: vk::SparseMemoryBindFlags::empty() }).collect();
            self.img_binds.1.push((image, binds));
            sp.ranges.push((slab, at, need));
            sp.held += need;
        }
        self.images.bytes += sp.held;
        crate::addrbook::name_of(image, || crate::addrbook::Name::Image { format: d.format, w: d.width, h: d.height, layers: d.layers, levels: d.levels, bytes: req.size, slab: sp.ranges.first().map(|&(i, at, _)| (i, at)) });
        let aspect = self.made_general(image, d, depth, block_of(d.format).is_some())?;
        Ok(NImage { image, desc: *d, aspect, storage: usage.contains(vk::ImageUsageFlags::STORAGE), bytes: req.size, mem: vk::DeviceMemory::null(), shared: false, pin: None, slab: None, sparse: Some(Box::new(std::sync::Mutex::new(sp))) })
    }

    /// Binds the parts (level, layer) of a sparse `img` not bound yet (those of its mip tail are),
    /// in slab ranges of `SPARSE_RANGE` bytes at most, the binds sent before the next submission
    /// (`img_binds`): the parts newly bound, their content undefined until written. None for a
    /// whole image.
    pub fn bind_parts(&mut self, img: &NImage, parts: &[(u32, u32)]) -> Result<Vec<(u32, u32)>, String> {
        let Some(m) = img.sparse.as_ref() else { return Ok(Vec::new()) };
        let mut sp = m.lock().unwrap_or_else(|e| e.into_inner());
        if sp.whole {
            return Ok(Vec::new());
        }
        let d = img.desc;
        let level_wh = |l: u32| ((d.width >> l).max(1), (d.height >> l).max(1));
        let mut todo: Vec<(u32, u32, u64)> = Vec::new();
        for &(l, y) in parts {
            if l >= sp.tail_first || y >= sp.layers || (l == 0 && sp.top_left) {
                continue;
            }
            let i = (l * sp.layers + y) as usize;
            if sp.bound[i] {
                continue;
            }
            sp.bound[i] = true;
            let (w, h) = level_wh(l);
            todo.push((l, y, w.div_ceil(sp.gran.0) as u64 * h.div_ceil(sp.gran.1) as u64 * sp.page));
        }
        let mut binds = Vec::with_capacity(todo.len());
        let mut k = 0;
        while k < todo.len() {
            let (mut j, mut need) = (k + 1, todo[k].2);
            while j < todo.len() && need + todo[j].2 <= SPARSE_RANGE {
                need += todo[j].2;
                j += 1;
            }
            let tp = std::time::Instant::now();
            let placed = self.images.place(&self.gpu.device, sp.mt, sp.sys, need, sp.page);
            self.stats.sparse_ns[2] += tp.elapsed().as_nanos() as u64;
            let (slab, at, mem) = match placed {
                Ok(x) => x,
                Err(e) => {
                    for &(l, y, _) in &todo[k..] {
                        let i = (l * sp.layers + y) as usize;
                        sp.bound[i] = false;
                    }
                    if !binds.is_empty() {
                        self.img_binds.0.push((img.image, binds));
                    }
                    return Err(e);
                }
            };
            sp.ranges.push((slab, at, need));
            sp.held += need;
            self.images.bytes += need;
            let mut off = at;
            for &(l, y, b) in &todo[k..j] {
                let (w, h) = level_wh(l);
                binds.push(vk::SparseImageMemoryBind { subresource: vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: l, array_layer: y }, offset: vk::Offset3D::default(), extent: vk::Extent3D { width: w, height: h, depth: 1 }, memory: mem, memory_offset: off, flags: vk::SparseMemoryBindFlags::empty() });
                off += b;
            }
            k = j;
        }
        if sp.bound.iter().all(|&b| b) {
            sp.whole = true;
        }
        if !binds.is_empty() {
            self.img_binds.0.push((img.image, binds));
        }
        self.stats.sparse_parts += todo.len() as u64;
        Ok(todo.into_iter().map(|t| (t.0, t.1)).collect())
    }

    /// A sparse `img` made whole before the GPU writes it (writes to a part not bound are lost):
    /// its parts not bound yet bound and zeroed, as a whole image holds them. Nothing for a whole
    /// image.
    pub fn make_resident(&mut self, img: &NImage) -> Result<(), String> {
        let Some(m) = img.sparse.as_ref() else { return Ok(()) };
        let rest: Vec<(u32, u32)> = {
            let mut sp = m.lock().unwrap_or_else(|e| e.into_inner());
            if sp.whole {
                return Ok(());
            }
            // (Written by the GPU: its top level held too, views made from here on sampling it.)
            sp.top_left = false;
            let n = sp.layers;
            (0..sp.tail_first).flat_map(|l| (0..n).map(move |y| (l, y))).filter(|&(l, y)| !sp.bound[(l * n + y) as usize]).collect()
        };
        let new = self.bind_parts(img, &rest)?;
        self.zero_bound(img, &new)?;
        if let Some(m) = img.sparse.as_ref() {
            m.lock().unwrap_or_else(|e| e.into_inner()).whole = true;
        }
        self.stats.sparse_resident += 1;
        Ok(())
    }

    /// Parts of `img` just bound zeroed after the work recorded so far (their memory was other
    /// images' before): from the zero page if block-compressed, else cleared.
    fn zero_bound(&mut self, img: &NImage, parts: &[(u32, u32)]) -> Result<(), String> {
        if parts.is_empty() {
            return Ok(());
        }
        if block_of(img.desc.format).is_some() {
            return self.zero_some(img, Some(parts), false).map(|_| ());
        }
        self.need_full();
        let cb = self.cb()?;
        let ranges: Vec<vk::ImageSubresourceRange> = parts.iter().map(|&(l, y)| vk::ImageSubresourceRange { aspect_mask: img.aspect, base_mip_level: l, level_count: 1, base_array_layer: y, layer_count: 1 }).collect();
        unsafe { self.rc.cmd_clear_color_image(cb, img.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { uint32: [0; 4] }, &ranges) };
        self.need_full();
        self.stats.clears += 1;
        Ok(())
    }

    /// Of `parts` (level, layer) of `img`, those with memory: a sparse texture's bound ones and its
    /// mip tail's, else all.
    pub fn with_memory(img: &NImage, parts: &[(u32, u32)]) -> Vec<(u32, u32)> {
        match img.sparse.as_ref() {
            None => parts.to_vec(),
            Some(m) => {
                let sp = m.lock().unwrap_or_else(|e| e.into_inner());
                parts.iter().filter(|&&(l, y)| sp.whole || l >= sp.tail_first || sp.bound.get((l * sp.layers + y) as usize).copied().unwrap_or(false)).copied().collect()
            }
        }
    }

    /// Every part (level, layer) of `img`.
    fn all_parts(img: &NImage) -> Vec<(u32, u32)> {
        let n = if img.desc.ty3d { 1 } else { img.desc.layers.max(1) };
        (0..img.desc.levels.max(1)).flat_map(|l| (0..n).map(move |y| (l, y))).collect()
    }

    /// Memory another device on this GPU exported (`handle`, a Windows handle the caller closes),
    /// `size` bytes of memory type `ty` (the same physical device's types), imported once for `id`.
    pub fn import_memory(&mut self, id: u64, handle: isize, size: u64, ty: u32) -> Result<vk::DeviceMemory, String> {
        if let Some(&(m, _, _)) = self.images.imports.get(&id) {
            return Ok(m);
        }
        let mut import = vk::ImportMemoryWin32HandleInfoKHR::default().handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32).handle(handle as vk::HANDLE);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut import);
        let m = vkr(unsafe { self.gpu.device.allocate_memory(&ai, None) }, "importing image memory")?;
        let local = self.gpu.memory_type(1 << ty, vk::MemoryPropertyFlags::DEVICE_LOCAL).is_some();
        self.images.imports.insert(id, (m, size, local));
        self.images.imported_bytes += size;
        self.images.imports_held += size;
        if local {
            self.images.imports_local += size;
        }
        Ok(m)
    }

    /// The memory imported for `id`, if any.
    pub fn imported(&self, id: u64) -> Option<vk::DeviceMemory> {
        self.images.imports.get(&id).map(|e| e.0)
    }

    /// Imports given back (their exporter freed them; no image over them is left), and how many.
    pub fn release_imports(&mut self, ids: &[u64]) -> u64 {
        let mut n = 0;
        for id in ids {
            if let Some((m, size, local)) = self.images.imports.remove(id) {
                unsafe { self.gpu.device.free_memory(m, None) };
                self.images.imports_held -= size;
                if local {
                    self.images.imports_local -= size;
                }
                n += 1;
            }
        }
        n
    }

    /// The ids of the imports held now.
    pub fn import_ids(&self) -> Vec<u64> {
        self.images.imports.keys().copied().collect()
    }

    /// An image of `d` over imported memory `memory` at `offset` (`size` bytes there), made as
    /// its exporter made it (`flags`, `usage`, `families`: concurrent between those queue
    /// families when two or more): it holds the exporter's texels, in GENERAL layout as the
    /// exporter keeps its images. No layout change is recorded (one from UNDEFINED may lose
    /// them), and the executor never writes it.
    #[allow(clippy::too_many_arguments)]
    pub fn make_image_over(&mut self, d: &ImageDesc, flags: vk::ImageCreateFlags, usage: vk::ImageUsageFlags, families: &[u32], memory: vk::DeviceMemory, offset: u64, size: u64) -> Result<NImage, String> {
        let (ty, extent, layers) = if d.ty3d {
            (vk::ImageType::TYPE_3D, vk::Extent3D { width: d.width, height: d.height, depth: d.layers.max(1) }, 1)
        } else {
            (vk::ImageType::TYPE_2D, vk::Extent3D { width: d.width, height: d.height, depth: 1 }, d.layers.max(1))
        };
        let mut ext_ci = vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(d.format)
            .extent(extent)
            .mip_levels(d.levels.max(1))
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let ci = if families.len() > 1 { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families) } else { ci };
        let ci = ci.push_next(&mut ext_ci);
        let image = vkr(unsafe { self.gpu.device.create_image(&ci, None) }, "an image over imported memory")?;
        let req = unsafe { self.gpu.device.get_image_memory_requirements(image) };
        if req.size > size || offset % req.alignment.max(1) != 0 {
            unsafe { self.gpu.device.destroy_image(image, None) };
            return Err(format!("an image over imported memory needs {} bytes aligned to {}, the exporter's has {size} at {offset:#x}", req.size, req.alignment));
        }
        if let Err(e) = vkr(unsafe { self.gpu.device.bind_image_memory(image, memory, offset) }, "bind an image over imported memory") {
            unsafe { self.gpu.device.destroy_image(image, None) };
            return Err(e);
        }
        self.images.shared += 1;
        self.images.shared_bytes += req.size;
        let aspect = if is_depth(d.format) { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        Ok(NImage { image, desc: *d, aspect, storage: usage.contains(vk::ImageUsageFlags::STORAGE), bytes: req.size, mem: vk::DeviceMemory::null(), shared: true, pin: None, slab: None, sparse: None })
    }

    /// An image and views of it no longer used: destroyed (its own memory freed) once the GPU has
    /// passed the work recorded so far (`flush`, `reclaim`).
    pub fn retire_image(&mut self, img: NImage, views: Vec<vk::ImageView>) {
        let held = img.held_bytes();
        if img.shared {
            self.images.shared = self.images.shared.saturating_sub(1);
            self.images.shared_bytes = self.images.shared_bytes.saturating_sub(img.bytes);
        } else {
            self.images.bytes = self.images.bytes.saturating_sub(held);
        }
        self.images.retired += 1;
        self.images.retired_bytes += held;
        self.retire_pending.push((img, views));
    }

    /// The pins (`NImage::pin`) of the images destroyed since the last call, to give back.
    pub fn take_released_pins(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.released_pins)
    }

    /// Destroys an image now (the GPU done with it), its own memory freed, its slab's range given
    /// back.
    pub fn destroy_image_now(&mut self, img: &NImage) {
        unsafe {
            self.gpu.device.destroy_image(img.image, None);
            if img.mem != vk::DeviceMemory::null() {
                self.gpu.device.free_memory(img.mem, None);
                self.images.own_freed += 1;
            }
        }
        if let Some(r) = img.slab {
            self.images.give_back(r);
        }
        if let Some(m) = img.sparse.as_ref() {
            let ranges = std::mem::take(&mut m.lock().unwrap_or_else(|e| e.into_inner()).ranges);
            for r in ranges {
                self.images.give_back(r);
            }
        }
    }

    /// A view of `img` (`storage`: a storage view, else sampled).
    #[allow(clippy::too_many_arguments)]
    pub fn image_view(&self, img: &NImage, view_type: vk::ImageViewType, format: vk::Format, components: vk::ComponentMapping, base_level: u32, levels: u32, base_layer: u32, layers: u32, storage: bool) -> Result<vk::ImageView, String> {
        self.view_make(img, view_type, format, components, base_level, levels, base_layer, layers, storage).make(&self.gpu.device)
    }

    /// `image_view`'s view made on the ahead thread and written into the heap at `index` of
    /// `binding` there (`fallback` where it cannot be made), before any submission sent after this
    /// (`views_ahead::wait`): its job's number (`views_made`).
    #[allow(clippy::too_many_arguments)]
    pub fn image_view_ahead(&mut self, img: &NImage, view_type: vk::ImageViewType, format: vk::Format, components: vk::ComponentMapping, base_level: u32, levels: u32, base_layer: u32, layers: u32, storage: bool, binding: u32, index: u32, fallback: vk::ImageView) -> Result<u64, String> {
        let make = self.view_make(img, view_type, format, components, base_level, levels, base_layer, layers, storage);
        let n = views_ahead::next();
        self.ahead().tx.send(AheadJob::View { n, make, binding, index, fallback }).map_err(|_| "the ahead thread is gone".to_string())?;
        Ok(n)
    }

    /// `heap_put`, the sampled and storage heaps' writes in order with the views made ahead
    /// (`views_ahead_on`).
    pub fn heap_put_ordered(&mut self, binding: u32, index: u32, view: vk::ImageView, sampler: vk::Sampler) {
        if views_ahead_on() && binding != rdna::translate::native::HEAP_SAMPLERS {
            let n = views_ahead::next();
            if self.ahead().tx.send(AheadJob::Write { n, binding, index, view }).is_ok() {
                return;
            }
            views_ahead::finish(n);
        }
        self.heap_put(binding, index, view, sampler);
    }

    /// The views the ahead thread made since the last call: each job's number and its view, or
    /// why it could not be made (`image_view_ahead`).
    pub fn views_made(&mut self) -> Vec<(u64, Result<vk::ImageView, String>)> {
        match &self.images.sparse_ahead {
            Some(a) => std::mem::take(&mut *a.views.lock().unwrap_or_else(|e| e.into_inner())),
            None => Vec::new(),
        }
    }

    /// The ahead thread, started at its first job.
    fn ahead(&mut self) -> &mut SparseAhead {
        let (dev, fam, heap) = (&self.gpu.device, &self.gpu.share_families, self.gpu.heap_set);
        self.images.sparse_ahead.get_or_insert_with(|| SparseAhead::start(dev.clone(), fam.clone(), heap))
    }

    /// `image_view`'s parameters worked out.
    #[allow(clippy::too_many_arguments)]
    fn view_make(&self, img: &NImage, view_type: vk::ImageViewType, format: vk::Format, components: vk::ComponentMapping, base_level: u32, levels: u32, base_layer: u32, layers: u32, storage: bool) -> ViewMake {
        // (Levels past the image's chain, `chain_levels`: its last level, as 1x1 as theirs.)
        let have = img.desc.levels.max(1);
        let base_level = base_level.min(have - 1);
        let levels = levels.clamp(1, have - base_level);
        // (A texture held without its top level, `tex_less`: sampled from its second, a view of
        // its top level alone given its second.)
        let top_left = self.gpu.min_lod && img.top_left() && have >= 2;
        let (base_level, levels) = if top_left && base_level == 0 && levels < 2 {
            TOP_ALONE_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (1, 1)
        } else {
            (base_level, levels)
        };
        let range = vk::ImageSubresourceRange { aspect_mask: img.aspect, base_mip_level: base_level, level_count: levels.max(1), base_array_layer: base_layer, layer_count: layers.max(1) };
        ViewMake { image: img.image, view_type, format, components, range, storage, min_lod: top_left && base_level == 0 }
    }

    /// A sampled view of a depth-stencil image's stencil aspect (read as an
    /// unsigned integer texture: the title samples its stencil plane).
    pub fn stencil_view(&self, img: &NImage, view_type: vk::ImageViewType, components: vk::ComponentMapping, base_layer: u32, layers: u32) -> Result<vk::ImageView, String> {
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::STENCIL, base_mip_level: 0, level_count: 1, base_array_layer: base_layer, layer_count: layers.max(1) };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let ci = vk::ImageViewCreateInfo::default().image(img.image).view_type(view_type).format(img.desc.format).components(components).subresource_range(range).push_next(&mut usage);
        vkr(unsafe { self.gpu.device.create_image_view(&ci, None) }, "stencil view")
    }

    /// The bytes of one level of `img` (layers [layer, layer + count) of a
    /// 2D image; a 3D image's level whole), tightly packed: texels, or blocks
    /// of block-compressed formats.
    pub fn level_bytes(img: &NImage, level: u32, count: u32, texel_bytes: u32) -> u64 {
        let d = &img.desc;
        let (w, h) = ((d.width >> level).max(1) as u64, (d.height >> level).max(1) as u64);
        let z = if d.ty3d { (d.layers >> level).max(1) as u64 } else { count.max(1) as u64 };
        match block_of(d.format) {
            Some((bw, bh, bb)) => w.div_ceil(bw as u64) * h.div_ceil(bh as u64) * bb as u64 * z,
            None => w * h * texel_bytes as u64 * z,
        }
    }

    fn level_region(img: &NImage, level: u32, layer: u32, count: u32, buffer_offset: u64) -> vk::BufferImageCopy {
        let d = &img.desc;
        let (w, h) = ((d.width >> level).max(1), (d.height >> level).max(1));
        let (depth, base, n) = if d.ty3d { ((d.layers >> level).max(1), 0, 1) } else { (1, layer, count.max(1)) };
        vk::BufferImageCopy::default()
            .buffer_offset(buffer_offset)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: img.aspect, mip_level: level, base_array_layer: base, layer_count: n })
            .image_extent(vk::Extent3D { width: w, height: h, depth })
    }

    /// Copies `bytes` (as `level_bytes` lays them out) into a level of `img`.
    pub fn upload_level(&mut self, img: &NImage, level: u32, layer: u32, count: u32, bytes: &[u8]) -> Result<(), String> {
        self.before_picture_write(img)?;
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(img.aspect)?;
        if bytes.is_empty() {
            return Ok(());
        }
        self.make_resident(img)?;
        if level >= img.desc.levels.max(1) {
            self.stats.past_chain += 1;
            return Ok(());
        }
        let at = self.staging_alloc(bytes.len() as u64)?;
        if bytes.len() as u64 > self.st_size {
            return Err(format!("a level of {} bytes", bytes.len()));
        }
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.staging.ptr.add(at as usize), bytes.len()) };
        self.need_full();
        let cb = self.cb()?;
        let region = [Self::level_region(img, level, layer, count, at)];
        unsafe { self.rc.cmd_copy_buffer_to_image(cb, self.staging.buffer, img.image, vk::ImageLayout::GENERAL, &region) };
        self.need_full();
        self.stats.upload_bytes += bytes.len() as u64;
        Ok(())
    }

    /// `texel` (one texel's bytes, or one block's of a block-compressed format) written into every
    /// texel of every level and layer of `img`: a fill whose bytes no clear writes (a compressed
    /// format's block, the title's fills of texture memory before it streams a texture in). One
    /// stretch of the staging ring holds the pattern, at most `FILL_PATTERN` bytes of it, and each
    /// level is copied from it in bands of whole rows of blocks (`upload_regions`: sparse images'
    /// parts bound, levels past the chain and a held top level left out).
    pub fn fill_texels(&mut self, img: &NImage, texel: &[u8]) -> Result<(), String> {
        self.before_picture_write(img)?;
        const FILL_PATTERN: u64 = 4 << 20;
        let unit = texel.len() as u64;
        if unit == 0 {
            return Ok(());
        }
        self.gfx_for(img.aspect)?;
        self.make_resident(img)?;
        let d = img.desc;
        let (bw, bh) = block_of(d.format).map(|(w, h, _)| (w, h)).unwrap_or((1, 1));
        // (A row of blocks of the widest level, and as many rows as the pattern holds.)
        let row = (d.width.max(1).div_ceil(bw) as u64) * unit;
        let len = Self::level_bytes(img, 0, 1, unit as u32).min(FILL_PATTERN).max(row).min(self.st_size);
        if row > len {
            return Err(format!("a row of {row} bytes"));
        }
        let len = len / unit * unit;
        let at = self.staging_alloc(len)?;
        let dst = unsafe { std::slice::from_raw_parts_mut(self.staging.ptr.add(at as usize), len as usize) };
        for c in dst.chunks_exact_mut(unit as usize) {
            c.copy_from_slice(texel);
        }
        let layers = if d.ty3d { 1 } else { d.layers.max(1) };
        let mut regions = Vec::new();
        for level in 0..d.levels.max(1) {
            let (w, h) = ((d.width >> level).max(1), (d.height >> level).max(1));
            let depth = if d.ty3d { (d.layers >> level).max(1) } else { 1 };
            let row = (w.div_ceil(bw) as u64) * unit;
            let rows = h.div_ceil(bh) as u64;
            // (A band of `step` rows of blocks per region, a slice of a 3D level each.)
            let step = (len / row).max(1);
            for z in 0..depth {
                let mut r0 = 0u64;
                while r0 < rows {
                    let n = step.min(rows - r0);
                    let y = (r0 as u32) * bh;
                    let hh = ((n as u32) * bh).min(h - y);
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(at)
                            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: img.aspect, mip_level: level, base_array_layer: 0, layer_count: layers })
                            .image_offset(vk::Offset3D { x: 0, y: y as i32, z: z as i32 })
                            .image_extent(vk::Extent3D { width: w, height: hh, depth: 1 }),
                    );
                    r0 += n;
                }
            }
        }
        // (Every layer of a band from the same bytes: a region's layers are read one after another
        // from its offset, so a band of several layers takes layers times its bytes.)
        if layers > 1 {
            let mut each = Vec::with_capacity(regions.len() * layers as usize);
            for r in regions {
                for y in 0..layers {
                    let mut r = r;
                    r.image_subresource.base_array_layer = y;
                    r.image_subresource.layer_count = 1;
                    each.push(r);
                }
            }
            regions = each;
        }
        self.upload_regions(img, &regions)
    }

    /// `len` bytes of the staging ring for an upload its caller writes itself (native textures,
    /// detiled straight into it): their offset in the staging buffer (for `upload_regions`) and a
    /// pointer to them, valid until the next use of the ring (written before that).
    pub fn staging_block(&mut self, len: u64) -> Result<(u64, *mut u8), String> {
        if len > self.st_size {
            return Err(format!("{len} bytes through the staging ring"));
        }
        let at = self.staging_alloc(len.max(1))?;
        Ok((at, unsafe { self.staging.ptr.add(at as usize) }))
    }

    /// Copies `regions` of the staging ring (their buffer offsets `staging_block`'s) into `img`,
    /// after the work recorded before and before the work after (native textures' uploads).
    pub fn upload_regions(&mut self, img: &NImage, regions: &[vk::BufferImageCopy]) -> Result<(), String> {
        self.before_picture_write(img)?;
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(img.aspect)?;
        // (Levels past the image's chain left out, `chain_levels`, and a texture's top level
        // held without it, `tex_less`.)
        let have = img.desc.levels.max(1);
        let low = u32::from(img.top_left());
        let kept: Vec<vk::BufferImageCopy>;
        let regions = if regions.iter().any(|r| r.image_subresource.mip_level >= have || r.image_subresource.mip_level < low) {
            kept = regions.iter().filter(|r| r.image_subresource.mip_level < have && r.image_subresource.mip_level >= low).copied().collect();
            self.stats.past_chain += regions.iter().filter(|r| r.image_subresource.mip_level >= have).count() as u64;
            &kept[..]
        } else {
            regions
        };
        if regions.is_empty() {
            return Ok(());
        }
        // (A depth image fed from guest memory, the runtime's `feed_from_cpu`: its regions, planned
        // as a texture's, through its depth aspect.)
        let deep: Vec<vk::BufferImageCopy>;
        let regions = if img.aspect != vk::ImageAspectFlags::COLOR {
            deep = regions.iter().map(|r| {
                let mut r = *r;
                r.image_subresource.aspect_mask = img.aspect;
                r
            }).collect();
            &deep[..]
        } else {
            regions
        };
        // (A sparse texture: the parts copied into bound first, those a copy covers only in part
        // zeroed first.)
        if img.sparse.is_some() {
            let parts: Vec<(u32, u32)> = regions.iter().flat_map(|r| {
                let s = r.image_subresource;
                (s.base_array_layer..s.base_array_layer + s.layer_count.max(1)).map(move |y| (s.mip_level, y))
            }).collect();
            let new = self.bind_parts(img, &parts)?;
            let d = img.desc;
            let covers = |r: &vk::BufferImageCopy, l: u32, y: u32| {
                let s = r.image_subresource;
                s.mip_level == l && (s.base_array_layer..s.base_array_layer + s.layer_count.max(1)).contains(&y) && r.image_offset.x == 0 && r.image_offset.y == 0 && r.image_extent.width >= (d.width >> l).max(1) && r.image_extent.height >= (d.height >> l).max(1)
            };
            let partial: Vec<(u32, u32)> = new.into_iter().filter(|&(l, y)| !regions.iter().any(|r| covers(r, l, y))).collect();
            self.zero_bound(img, &partial)?;
        }
        self.need_full();
        let cb = self.cb()?;
        unsafe { self.rc.cmd_copy_buffer_to_image(cb, self.staging.buffer, img.image, vk::ImageLayout::GENERAL, regions) };
        self.need_full();
        Ok(())
    }

    /// Writes `bytes` (one texel's) into each of `texels` (level, layer, x, y) of `img`: buffer
    /// stores that reached only some texels of an image's memory (a fill kernel's strided
    /// element), one region a texel.
    /// Whether `scatter_texels` can write texels of `unit` bytes into `img` (a colour image with
    /// storage, not a volume or block-compressed one, a texel of 1, 2, 4, 8 or 16 bytes); the
    /// coordinates' 16 bits are checked per list.
    pub fn can_scatter(img: &NImage, unit: usize) -> bool {
        matches!(unit, 1 | 2 | 4 | 8 | 16) && img.storage && !img.desc.ty3d && img.aspect == vk::ImageAspectFlags::COLOR && block_of(img.desc.format).is_none()
    }

    /// `bytes` written into every texel of `texels` ((level, layer, x, y)) of `img` by the texel
    /// scatter (`rdna::kernels::texel_scatter`): one dispatch for up to ~4 million texels, through
    /// a storage view of the raw unsigned format of the texel's size. Ok(false) when it cannot
    /// (no storage, a depth or volume image, a texel of another size, a coordinate past 16 bits):
    /// the caller's copies then (`store_texels`).
    pub fn scatter_texels(&mut self, img: &NImage, texels: &[(u32, u32, u32, u32)], bytes: &[u8]) -> Result<bool, String> {
        if !Self::can_scatter(img, bytes.len()) {
            return Ok(false);
        }
        let raw = match bytes.len() {
            1 => vk::Format::R8_UINT,
            2 => vk::Format::R16_UINT,
            4 => vk::Format::R32_UINT,
            8 => vk::Format::R32G32_UINT,
            16 => vk::Format::R32G32B32A32_UINT,
            _ => return Ok(false),
        };
        if !img.storage || img.desc.ty3d || img.aspect != vk::ImageAspectFlags::COLOR || block_of(img.desc.format).is_some() || texels.iter().any(|t| t.2 > 0xffff || t.3 > 0xffff) {
            return Ok(false);
        }
        if texels.is_empty() {
            return Ok(true);
        }
        let (pipeline, layout, set_layout) = match self.scatter {
            Some(x) => x,
            None => {
                let d = &self.gpu.device;
                let binds = [
                    vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                    vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                ];
                let sl = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None) }.map_err(|e| format!("the texel scatter's set layout: {e}"))?;
                let pc = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 20 }];
                let sls = [sl];
                let pl = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pc), None) }.map_err(|e| format!("the texel scatter's layout: {e}"))?;
                let (p, _) = self.gpu.compute_pipeline(&rdna::kernels::texel_scatter(), pl)?;
                self.scatter = Some((p, pl, sl));
                (p, pl, sl)
            }
        };
        self.make_resident(img)?;
        let mut words = [0u32; 4];
        for (k, c) in bytes.chunks(4).enumerate() {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            words[k] = u32::from_le_bytes(w);
        }
        let layers = img.desc.layers.max(1);
        let mut levels: Vec<u32> = texels.iter().map(|t| t.0).filter(|&l| l < img.desc.levels.max(1)).collect();
        levels.sort_unstable();
        levels.dedup();
        // (At most 65,535 groups a dispatch, and the coordinates through the staging ring.)
        let per = (65_535 * rdna::kernels::TEXEL_SCATTER_LOCAL as usize).min((self.st_size / 2 / 8) as usize).max(1);
        let mut views = Vec::with_capacity(levels.len());
        self.need_full();
        for level in levels {
            let view = self.image_view(img, vk::ImageViewType::TYPE_2D_ARRAY, raw, vk::ComponentMapping::default(), level, 1, 0, layers, true)?;
            views.push(view);
            let these: Vec<[u32; 2]> = texels.iter().filter(|t| t.0 == level).map(|t| [t.2 | t.3 << 16, t.1]).collect();
            for chunk in these.chunks(per) {
                let n = chunk.len();
                let at = self.staging_alloc(n as u64 * 8)?;
                unsafe { std::ptr::copy_nonoverlapping(chunk.as_ptr() as *const u8, self.staging.ptr.add(at as usize), n * 8) };
                let d = self.gpu.device.clone();
                let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }, vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 1 }];
                // (On a failure the views made so far retired and no pool left behind.)
                let pool = match unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) } {
                    Ok(p) => p,
                    Err(e) => {
                        self.retire_views(views);
                        return Err(format!("the texel scatter's pool: {e}"));
                    }
                };
                let sls = [set_layout];
                let set = match unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sls)) } {
                    Ok(v) => v[0],
                    Err(e) => {
                        unsafe { d.destroy_descriptor_pool(pool, None) };
                        self.retire_views(views);
                        return Err(format!("the texel scatter's set: {e}"));
                    }
                };
                let bi = [vk::DescriptorBufferInfo { buffer: self.staging.buffer, offset: at, range: n as u64 * 8 }];
                let ii = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }];
                let writes = [
                    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi),
                    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&ii),
                ];
                unsafe { d.update_descriptor_sets(&writes, &[]) };
                let cb = self.cb()?;
                let pcs: [u32; 5] = [n as u32, words[0], words[1], words[2], words[3]];
                let pcb: Vec<u8> = pcs.iter().flat_map(|w| w.to_le_bytes()).collect();
                unsafe {
                    self.rc.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                    self.rc.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                    self.rc.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pcb);
                    self.rc.cmd_dispatch(cb, (n as u32).div_ceil(rdna::kernels::TEXEL_SCATTER_LOCAL), 1, 1);
                }
                self.retire_fn(Box::new(move || unsafe { d.destroy_descriptor_pool(pool, None) }));
            }
        }
        // (Our pipeline and set bound: the executor's next dispatch binds its own again.)
        self.cbind = None;
        self.need_full();
        self.retire_views(views);
        self.stats.upload_bytes += (texels.len() * 8) as u64;
        Ok(true)
    }

    pub fn store_texels(&mut self, img: &NImage, texels: &[(u32, u32, u32, u32)], bytes: &[u8]) -> Result<(), String> {
        self.before_picture_write(img)?;
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(img.aspect)?;
        if texels.is_empty() || bytes.is_empty() {
            return Ok(());
        }
        self.make_resident(img)?;
        let at = self.staging_alloc(bytes.len() as u64)?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.staging.ptr.add(at as usize), bytes.len()) };
        self.need_full();
        let cb = self.cb()?;
        let have = img.desc.levels.max(1);
        for chunk in texels.chunks(8192) {
            let regions: Vec<vk::BufferImageCopy> = chunk
                .iter()
                .filter(|t| t.0 < have)
                .map(|&(level, layer, x, y)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(at)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: img.aspect, mip_level: level, base_array_layer: layer, layer_count: 1 })
                        .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: 0 })
                        .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
                })
                .collect();
            if !regions.is_empty() {
                unsafe { self.rc.cmd_copy_buffer_to_image(cb, self.staging.buffer, img.image, vk::ImageLayout::GENERAL, &regions) };
            }
        }
        self.need_full();
        self.stats.upload_bytes += (bytes.len() * texels.len()) as u64;
        Ok(())
    }

    /// Every level and layer of `img` (one aspect: no stencil plane) copied into a new buffer in
    /// system memory after the work recorded so far, `texel` bytes a texel: the content of a GPU's
    /// image kept while its own memory is given back, `page_in` putting it back.
    pub fn page_out(&mut self, img: &NImage, texel: u32) -> Result<Paged, String> {
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(img.aspect)?;
        let d = img.desc;
        if texel == 0 && block_of(d.format).is_none() {
            return Err(format!("no texel size for {:?}", d.format));
        }
        let layers = if d.ty3d { 1 } else { d.layers.max(1) };
        let mut regions = Vec::with_capacity(d.levels.max(1) as usize);
        let mut at = 0u64;
        for level in 0..d.levels.max(1) {
            regions.push(Self::level_region(img, level, 0, layers, at));
            at += Self::level_bytes(img, level, layers, texel).next_multiple_of(16);
        }
        // (A range of the pages' arena, its offset in the regions, or a buffer of its own; Err
        // while the arena's blocks asked for are being made.)
        let paged = match self.images.pages.take(&self.gpu, at, self.flip_now)? {
            Some((id, off, buffer)) => {
                for r in &mut regions {
                    r.buffer_offset += off;
                }
                Paged { buffer, memory: vk::DeviceMemory::null(), bytes: at, regions, range: Some((id, off, at)) }
            }
            None => {
                let b = self.gpu.buffer_system(at)?;
                self.images.pages.own += 1;
                Paged { buffer: b.buffer, memory: b.memory, bytes: at, regions, range: None }
            }
        };
        self.need_full();
        let cb = match self.cb() {
            Ok(cb) => cb,
            Err(e) => {
                self.free_page(paged);
                return Err(e);
            }
        };
        unsafe { self.rc.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::GENERAL, paged.buffer, &paged.regions) };
        self.need_full();
        self.stats.paged_out += 1;
        self.stats.paged_out_bytes += at;
        Ok(paged)
    }

    /// `page_out`'s copy put back into `img` (made again as it was) after the work recorded so
    /// far, its buffer freed once the GPU has passed it.
    pub fn page_in(&mut self, img: &NImage, p: Paged) -> Result<(), String> {
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(img.aspect)?;
        if let Err(e) = self.before_picture_write(img).and_then(|_| self.make_resident(img)) {
            self.free_page(p);
            return Err(e);
        }
        self.need_full();
        let r = self.cb().map(|cb| unsafe { self.rc.cmd_copy_buffer_to_image(cb, p.buffer, img.image, vk::ImageLayout::GENERAL, &p.regions) });
        self.need_full();
        self.free_page(p);
        self.stats.paged_in += 1;
        r
    }

    /// A page's memory given back once the GPU has passed the work recorded so far: its range
    /// to its block of the pages' arena, or its buffer of its own freed.
    fn free_page(&mut self, p: Paged) {
        match p.range {
            Some(r) => self.images.pages.release(r),
            None => self.retire_mem_pending.push((p.memory, p.buffer)),
        }
    }

    /// Part of a page copied into `img` by `regions` (in `img`'s terms) after the work recorded so
    /// far, the page kept: the blocks the GPU stored through an uncompressed view given back, into
    /// a block-compressed image of the same memory made later.
    pub fn page_copy(&mut self, img: &NImage, p: &Paged, regions: &[vk::BufferImageCopy]) -> Result<(), String> {
        self.before_picture_write(img)?;
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(img.aspect)?;
        self.make_resident(img)?;
        self.need_full();
        let cb = self.cb()?;
        unsafe { self.rc.cmd_copy_buffer_to_image(cb, p.buffer, img.image, vk::ImageLayout::GENERAL, regions) };
        self.need_full();
        self.stats.copies += 1;
        Ok(())
    }

    /// A page no longer needed (its image given up for good): freed once the GPU has passed the
    /// work recorded so far.
    pub fn drop_page(&mut self, p: Paged) {
        self.free_page(p);
    }

    /// Level 0 of `src` into level 0 of `dst` (the same size), `layers`
    /// layers of `texel` bytes a texel. Use one image copy for compatible
    /// color and depth planes on maintenance8, staging otherwise.
    pub fn copy_through(&mut self, src: &NImage, dst: &NImage, layers: u32, texel: u32) -> Result<(), String> {
        self.before_picture_write(dst)?;
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(src.aspect | dst.aspect)?;
        self.make_resident(dst)?;
        let len = Self::level_bytes(src, 0, layers, texel);
        if src.image != dst.image && src.aspect == vk::ImageAspectFlags::COLOR && dst.aspect == vk::ImageAspectFlags::DEPTH
            && direct_depth(self.images.maintenance8, src.desc, dst.desc, layers, texel)
        {
            self.need_full();
            let cb = self.cb()?;
            let a = Self::level_region(src, 0, 0, layers, 0);
            let b = Self::level_region(dst, 0, 0, layers, 0);
            let copy = vk::ImageCopy::default().src_subresource(a.image_subresource).dst_subresource(b.image_subresource).extent(a.image_extent);
            unsafe { self.rc.cmd_copy_image(cb, src.image, vk::ImageLayout::GENERAL, dst.image, vk::ImageLayout::GENERAL, &[copy]) };
            self.need_full();
            self.stats.copies += 1;
            self.stats.depth_direct += 1;
            self.stats.depth_saved += 2 * len;
            return Ok(());
        }
        if len > self.st_size {
            // A single allocation reused in queue order. Do not wrap the
            // staging ring and wait for the GPU between strips.
            if src.desc.ty3d || dst.desc.ty3d || block_of(src.desc.format).is_some() || block_of(dst.desc.format).is_some() {
                return Err(format!("a copy of {len} bytes"));
            }
            let row_bytes = u64::from(src.desc.width) * u64::from(texel);
            let (bytes, strips) = depth_strips(src.desc.height, layers, row_bytes, self.st_size.min(64 << 20))
                .ok_or_else(|| format!("a copy of {len} bytes"))?;
            let at = self.staging_alloc(bytes)?;
            for (layer, y, rows) in strips {
                let region = |img| {
                    let mut r = Self::level_region(img, 0, layer, 1, at);
                    r.image_offset.y = y as i32;
                    r.image_extent.height = rows;
                    r
                };
                self.depth_transfer(src.image, dst.image, self.staging.buffer, bytes, region(src), region(dst))?;
            }
            self.stats.depth_staged += 1;
            self.stats.copies += 1;
            return Ok(());
        }
        // Without maintenance8 the bit-preserving bridge still need not
        // use the mapped staging ring. Prefer device memory and retire the old
        // buffer after its last use. Only depth feeds on graphics use it.
        let arena = &mut self.images;
        if len > 0 && len <= 64 << 20 && (arena.bridge_limit == 0 || len < arena.bridge_limit)
            && arena.depth_bridge.as_ref().is_none_or(|b| b.size < len)
        {
            let size = len.next_power_of_two();
            match self.gpu.buffer(size, false) {
                Ok(b) => {
                    if let Some(old) = arena.depth_bridge.replace(b) {
                        let device = self.gpu.device.clone();
                        let (buffer, memory, size, address) = (old.buffer, old.memory, old.size, old.address);
                        self.retire_fn(Box::new(move || crate::gpu::free_buffer_on(&device, crate::gpu::Buffer {
                            buffer, memory, size, address, ptr: std::ptr::null_mut(),
                        })));
                    }
                }
                Err(_) => arena.bridge_limit = len,
            }
        }
        let (buffer, at) = match self.images.depth_bridge.as_ref().filter(|b| b.size >= len) {
            Some(b) => {
                self.stats.depth_scratch += 1;
                (b.buffer, 0)
            }
            None => (self.staging.buffer, self.staging_alloc(len)?),
        };
        let a = Self::level_region(src, 0, 0, layers, at);
        let b = Self::level_region(dst, 0, 0, layers, at);
        self.depth_transfer(src.image, dst.image, buffer, len, a, b)?;
        self.stats.depth_staged += 1;
        self.stats.copies += 1;
        Ok(())
    }

    fn depth_transfer(&mut self, src: vk::Image, dst: vk::Image, buffer: vk::Buffer, len: u64, a: vk::BufferImageCopy, b: vk::BufferImageCopy) -> Result<(), String> {
        self.need_full();
        let cb = self.cb()?;
        unsafe { self.rc.cmd_copy_image_to_buffer(cb, src, vk::ImageLayout::GENERAL, buffer, &[a]) };
        // Both transfers are in this command buffer. Only the staging bytes
        // pass between them. Keep the full orders around the pair.
        let bridge = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer).offset(a.buffer_offset).size(len);
        unsafe { self.rc.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[bridge], &[]) };
        unsafe { self.rc.cmd_copy_buffer_to_image(cb, buffer, dst, vk::ImageLayout::GENERAL, &[b]) };
        self.need_full();
        Ok(())
    }

    /// Levels [0, `levels`) and layers [0, `layers`) of `src`, an uncompressed image whose texels
    /// are `dst`'s blocks (the same bytes a texel as a block; `dst` four times its size), copied
    /// into `dst`, block-compressed: the GPU's block compression stores the blocks through such a
    /// view of the compressed image's memory, which here is an image of its own.
    pub fn copy_blocks(&mut self, src: &NImage, dst: &NImage, levels: u32, layers: u32) -> Result<(), String> {
        self.before_picture_write(dst)?;
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(src.aspect | dst.aspect)?;
        self.make_resident(dst)?;
        self.need_full();
        let cb = self.cb()?;
        let regions: Vec<vk::ImageCopy> = (0..levels.clamp(1, src.desc.levels.max(1).min(dst.desc.levels.max(1))))
            .map(|k| {
                let (w, h) = ((src.desc.width >> k).max(1), (src.desc.height >> k).max(1));
                let sub = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: k, base_array_layer: 0, layer_count: layers.max(1) };
                vk::ImageCopy::default().src_subresource(sub).dst_subresource(sub).extent(vk::Extent3D { width: w, height: h, depth: 1 })
            })
            .collect();
        unsafe { self.rc.cmd_copy_image(cb, src.image, vk::ImageLayout::GENERAL, dst.image, vk::ImageLayout::GENERAL, &regions) };
        self.need_full();
        self.stats.copies += 1;
        Ok(())
    }

    /// Clears layers [first, first + count) of `img` (every level): a depth
    /// image's depth and stencil to `depth`, else its colour to `color` (the
    /// title's fast clears).
    pub fn clear_image(&mut self, img: &NImage, depth: Option<(f32, u32)>, color: Option<vk::ClearColorValue>, first: u32, count: u32) -> Result<(), String> {
        self.before_picture_write(img)?;
        self.make_resident(img)?;
        if depth.is_some() {
            self.gfx_lane()?;
        }
        let clear = super::hazard::Clear::new(img.image, first, count);
        let (cb, track) = self.clear_commands(clear)?;
        let f = img.desc.format;
        let aspect = match depth {
            Some(_) if matches!(f, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            Some(_) => vk::ImageAspectFlags::DEPTH,
            None => vk::ImageAspectFlags::COLOR,
        };
        let range = [vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: first, layer_count: count }];
        unsafe {
            match (depth, color) {
                (Some((d, s)), _) => self.rc.cmd_clear_depth_stencil_image(cb, img.image, vk::ImageLayout::GENERAL, &vk::ClearDepthStencilValue { depth: d, stencil: s }, &range),
                (None, Some(c)) => self.rc.cmd_clear_color_image(cb, img.image, vk::ImageLayout::GENERAL, &c, &range),
                _ => {}
            }
        }
        self.after_clear(clear, track);
        self.stats.clears += 1;
        Ok(())
    }

    /// Zeros over every level and layer of a block-compressed `img` (a clear cannot take those
    /// formats), copied from the zero page (`ZERO_BYTES` a region, the page zeroed again first: a
    /// stray store through a null buffer may land there). With `poison` (diagnosis) the record
    /// ring's bytes instead: garbage blocks. The number of regions.
    pub fn zero_image(&mut self, img: &NImage, poison: bool) -> Result<u32, String> {
        self.before_picture_write(img)?;
        if img.sparse.is_some() {
            let parts = Self::with_memory(img, &Self::all_parts(img));
            return self.zero_some(img, Some(&parts), poison);
        }
        self.zero_some(img, None, poison)
    }

    /// The parts (level, layer) of `img` named zeroed after the work recorded so far: a
    /// block-compressed image's from the zero page as `zero_image`, another's cleared unless it
    /// was zeroed as made (`zero_images`): a texture's parts not mapped at its first fill, mips
    /// the title has not streamed in, without zeros staged and copied over the bus. The number
    /// of regions or ranges.
    pub fn zero_parts(&mut self, img: &NImage, parts: &[(u32, u32)]) -> Result<u32, String> {
        self.before_picture_write(img)?;
        let have = img.desc.levels.max(1);
        // (A sparse texture's parts not bound read as zero already.)
        let parts: Vec<(u32, u32)> = Self::with_memory(img, parts).into_iter().filter(|p| p.0 < have).collect();
        if parts.is_empty() {
            return Ok(0);
        }
        if block_of(img.desc.format).is_some() {
            return self.zero_some(img, Some(&parts), false);
        }
        if zero_images() || is_depth(img.desc.format) {
            return Ok(0);
        }
        self.need_full();
        let cb = self.cb()?;
        let ranges: Vec<vk::ImageSubresourceRange> = parts.iter().map(|&(l, y)| vk::ImageSubresourceRange { aspect_mask: img.aspect, base_mip_level: l, level_count: 1, base_array_layer: if img.desc.ty3d { 0 } else { y }, layer_count: 1 }).collect();
        unsafe { self.rc.cmd_clear_color_image(cb, img.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { uint32: [0; 4] }, &ranges) };
        self.need_full();
        self.stats.clears += 1;
        Ok(ranges.len() as u32)
    }

    /// `zero_image` of every part, or of `parts` (level, layer) only.
    fn zero_some(&mut self, img: &NImage, parts: Option<&[(u32, u32)]>, poison: bool) -> Result<u32, String> {
        let d = img.desc;
        let Some((bw, bh, bb)) = block_of(d.format) else { return Err(format!("{:?} is not block-compressed", d.format)) };
        let zb = super::ZERO_BYTES;
        let region = |level: u32, layer: u32, layers: u32, x: u32, y: u32, z: u32, w: u32, h: u32| {
            vk::BufferImageCopy::default()
                .buffer_offset(0)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: img.aspect, mip_level: level, base_array_layer: layer, layer_count: layers })
                .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })
        };
        let mut regions: Vec<vk::BufferImageCopy> = Vec::new();
        for level in 0..d.levels.max(1) {
            let (w, h) = ((d.width >> level).max(1), (d.height >> level).max(1));
            let (depth, layers) = if d.ty3d { ((d.layers >> level).max(1), 1) } else { (1, d.layers.max(1)) };
            let sel: Vec<u32> = match parts {
                None => (0..layers).collect(),
                Some(ps) => ps.iter().filter(|p| p.0 == level && p.1 < layers).map(|p| p.1).collect(),
            };
            if sel.is_empty() {
                continue;
            }
            let (bx, by) = (w.div_ceil(bw), h.div_ceil(bh));
            let row = bx as u64 * bb as u64;
            if parts.is_none() && depth == 1 && row * by as u64 * layers as u64 <= zb {
                regions.push(region(level, 0, layers, 0, 0, 0, w, h));
                continue;
            }
            for z in 0..depth {
                for &layer in &sel {
                    if row <= zb {
                        let rows = ((zb / row) as u32).max(1);
                        let mut y = 0;
                        while y < by {
                            let n = rows.min(by - y);
                            regions.push(region(level, layer, 1, 0, y * bh, z, w, ((y + n) * bh).min(h) - y * bh));
                            y += n;
                        }
                    } else {
                        let cols = ((zb / bb as u64) as u32).max(1);
                        for yb in 0..by {
                            let mut x = 0;
                            while x < bx {
                                let n = cols.min(bx - x);
                                regions.push(region(level, layer, 1, x * bw, yb * bh, z, ((x + n) * bw).min(w) - x * bw, ((yb + 1) * bh).min(h) - yb * bh));
                                x += n;
                            }
                        }
                    }
                }
            }
        }
        self.need_full();
        let cb = self.cb()?;
        let src = if poison { self.ring.buffer } else { self.zero.buffer };
        unsafe {
            if !poison {
                self.rc.cmd_fill_buffer(cb, self.zero.buffer, 0, zb, 0);
                let b = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                self.rc.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &b, &[], &[]);
            }
            self.rc.cmd_copy_buffer_to_image(cb, src, img.image, vk::ImageLayout::GENERAL, &regions);
        }
        self.need_full();
        self.stats.clears += 1;
        Ok(regions.len() as u32)
    }

    /// The bytes of a level of `img` once the work recorded so far is done.
    #[track_caller]
    pub fn read_level(&mut self, img: &NImage, level: u32, layer: u32, count: u32, len: u64) -> Result<Vec<u8>, String> {
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(img.aspect)?;
        if level >= img.desc.levels.max(1) {
            return Err(format!("level {level} past the image's {}", img.desc.levels));
        }
        if len > self.st_size {
            return Err(format!("a level of {len} bytes"));
        }
        let at = self.staging_alloc(len)?;
        // (After all the work recorded before it.)
        self.need_full();
        let cb = self.cb()?;
        let region = [Self::level_region(img, level, layer, count, at)];
        unsafe { self.rc.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::GENERAL, self.staging.buffer, &region) };
        self.need_full();
        self.wait_idle()?;
        let mut out = vec![0u8; len as usize];
        unsafe { std::ptr::copy_nonoverlapping(self.staging.ptr.add(at as usize), out.as_mut_ptr(), len as usize) };
        self.stats.readback_bytes += len;
        Ok(out)
    }

    /// Boxes of texels, each (image, level, layer, x, y, width, height, bytes a texel), once the
    /// work recorded so far is done, rows packed (diagnosis: `DS_NATIVE_PROBE`).
    pub fn read_boxes(&mut self, reqs: &[(&NImage, u32, u32, u32, u32, u32, u32, u32)]) -> Result<Vec<Vec<u8>>, String> {
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        let aspects = reqs.iter().fold(vk::ImageAspectFlags::empty(), |a, r| a | r.0.aspect);
        self.gfx_for(aspects)?;
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut at = Vec::with_capacity(reqs.len());
        for r in reqs {
            at.push(self.staging_alloc(r.5 as u64 * r.6 as u64 * r.7 as u64)?);
        }
        self.need_full();
        let cb = self.cb()?;
        for (r, &a) in reqs.iter().zip(&at) {
            let &(img, level, layer, x, y, w, h, _) = r;
            let d = &img.desc;
            let level = level.min(d.levels.max(1) - 1);
            let (lw, lh) = ((d.width >> level).max(1), (d.height >> level).max(1));
            let (x, y) = (x.min(lw - 1), y.min(lh - 1));
            let (w, h) = (w.min(lw - x).max(1), h.min(lh - y).max(1));
            let (z, base) = if d.ty3d { (layer.min((d.layers >> level).max(1) - 1), 0) } else { (0, layer) };
            let region = [vk::BufferImageCopy::default()
                .buffer_offset(a)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: img.aspect, mip_level: level, base_array_layer: base, layer_count: 1 })
                .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })];
            unsafe { self.rc.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::GENERAL, self.staging.buffer, &region) };
        }
        self.need_full();
        self.wait_idle()?;
        let mut out = Vec::with_capacity(reqs.len());
        for (r, &a) in reqs.iter().zip(&at) {
            let &(img, level, _, x, y, w, h, t) = r;
            let d = &img.desc;
            let level = level.min(d.levels.max(1) - 1);
            let (lw, lh) = ((d.width >> level).max(1), (d.height >> level).max(1));
            let (x, y) = (x.min(lw - 1), y.min(lh - 1));
            let n = (w.min(lw - x).max(1) * h.min(lh - y).max(1) * t) as usize;
            let mut v = vec![0u8; n];
            unsafe { std::ptr::copy_nonoverlapping(self.staging.ptr.add(a as usize), v.as_mut_ptr(), n) };
            self.stats.readback_bytes += n as u64;
            out.push(v);
        }
        Ok(out)
    }

    /// The stencil aspect of a level's layer of a depth-stencil image, a
    /// byte a texel, once the work recorded so far is done (diagnosis).
    pub fn read_stencil(&mut self, img: &NImage, level: u32, layer: u32) -> Result<Vec<u8>, String> {
        // (A depth or stencil image's copies are the graphics queue's, `Exec::gfx_lane`.)
        self.gfx_for(img.aspect)?;
        let d = &img.desc;
        if level >= d.levels.max(1) {
            return Err(format!("level {level} past the image's {}", d.levels));
        }
        let (w, h) = ((d.width >> level).max(1) as u64, (d.height >> level).max(1) as u64);
        let len = w * h;
        if len > self.st_size {
            return Err(format!("a stencil level of {len} bytes"));
        }
        let at = self.staging_alloc(len)?;
        self.need_full();
        let cb = self.cb()?;
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(at)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::STENCIL, mip_level: level, base_array_layer: layer, layer_count: 1 })
            .image_extent(vk::Extent3D { width: w as u32, height: h as u32, depth: 1 })];
        unsafe { self.rc.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::GENERAL, self.staging.buffer, &region) };
        self.need_full();
        self.wait_idle()?;
        let mut out = vec![0u8; len as usize];
        unsafe { std::ptr::copy_nonoverlapping(self.staging.ptr.add(at as usize), out.as_mut_ptr(), len as usize) };
        self.stats.readback_bytes += len;
        Ok(out)
    }

    /// Puts a view or sampler into the heap (`Gpu::heap_put`).
    /// `Gpu::heap_fill`, after the views made ahead so far are written (none is written over).
    pub fn heap_fill(&mut self, binding: u32, from: u32, count: u32, view: vk::ImageView) {
        views_ahead::wait(views_ahead::mark());
        self.gpu.heap_fill(binding, from, count, view);
    }

    pub fn heap_put(&self, binding: u32, index: u32, view: vk::ImageView, sampler: vk::Sampler) {
        self.gpu.heap_put(binding, index, view, sampler);
    }
}

#[cfg(test)]
mod slab_tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn oversized_depth_feeds_cover_every_row_once_without_ring_wrap() {
        for (width, height, layers, texel) in [(3840, 2160, 9, 4), (8192, 8193, 3, 2)] {
            let row = width * texel;
            let (bytes, strips) = depth_strips(height, layers, row, 64 << 20).unwrap();
            assert!(bytes <= 64 << 20);
            let mut next = 0;
            for (layer, y, rows) in strips {
                assert_eq!(layer * height + y, next);
                assert!(rows > 0 && rows <= height - y && u64::from(rows) * row <= bytes);
                next += rows;
            }
            assert_eq!(next, layers * height);
        }
        let (bytes, strips) = depth_strips(5, 1, 12, 60).unwrap();
        assert_eq!(bytes, 60);
        assert_eq!(strips.collect::<Vec<_>>(), [(0, 0, 5)]);
    }

    #[test]
    fn depth_feed_needs_enabled_feature_and_compatible_planes() {
        use vk::Format as F;
        let plane = |format| ImageDesc { format, width: 17, height: 9, layers: 3, levels: 1, ty3d: false, cube: false };
        for d in [F::D32_SFLOAT, F::D32_SFLOAT_S8_UINT, F::X8_D24_UNORM_PACK32, F::D24_UNORM_S8_UINT] {
            for s in [F::R32_SFLOAT, F::R32_SINT, F::R32_UINT] {
                assert!(direct_depth(true, plane(s), plane(d), 3, 4));
                assert!(!direct_depth(false, plane(s), plane(d), 3, 4));
            }
            assert!(!direct_depth(true, plane(F::R8G8B8A8_UNORM), plane(d), 1, 4));
        }
        for d in [F::D16_UNORM, F::D16_UNORM_S8_UINT] {
            for s in [F::R16_SFLOAT, F::R16_UNORM, F::R16_SNORM, F::R16_UINT, F::R16_SINT] {
                assert!(direct_depth(true, plane(s), plane(d), 2, 2));
                assert!(!direct_depth(true, plane(s), plane(d), 2, 4));
            }
        }
        let (s, d) = (plane(F::R32_UINT), plane(F::D32_SFLOAT));
        assert!(!direct_depth(true, s, d, 4, 4));
        assert!(!direct_depth(true, s, ImageDesc { height: 8, ..d }, 1, 4));
        assert!(!direct_depth(true, ImageDesc { ty3d: true, ..s }, d, 1, 4));
    }

    #[test]
    fn chain_levels_stop_at_one_texel() {
        let d = |w, h, layers, ty3d| ImageDesc { format: vk::Format::R8G8B8A8_UNORM, width: w, height: h, layers, levels: 7, ty3d, cube: false };
        assert_eq!(chain_levels(&d(4, 4, 1, false)), 3);
        assert_eq!(chain_levels(&d(1, 1, 6, false)), 1);
        assert_eq!(chain_levels(&d(5, 3, 1, false)), 3);
        assert_eq!(chain_levels(&d(2560, 1440, 1, false)), 12);
        assert_eq!(chain_levels(&d(4, 4, 64, true)), 7);
    }

    #[test]
    fn ranges_given_out_never_overlap_and_join_back() {
        let size = 1u64 << 20;
        let mut free = BTreeMap::from([(0u64, size)]);
        let mut taken: Vec<(u64, u64)> = Vec::new();
        let mut x: u64 = 12345;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for step in 0..4000 {
            if taken.len() > 3 && next() % 3 == 0 {
                let (at, n) = taken.swap_remove((next() % taken.len() as u64) as usize);
                join_range(&mut free, at, n);
            } else {
                let need = 256 + next() % 20000;
                let align = 1u64 << (8 + next() % 8);
                if let Some(r) = fit(&free, need, align) {
                    assert_eq!(r.2 % align, 0);
                    take_range(&mut free, r, need);
                    for &(a, n) in &taken {
                        assert!(r.2 + need <= a || a + n <= r.2, "step {step}: [{}, {}) overlaps [{a}, {})", r.2, r.2 + need, a + n);
                    }
                    taken.push((r.2, need));
                }
            }
            // The free ranges and the taken ones cover the whole, without overlap or neighbours
            // left apart.
            let mut all: Vec<(u64, u64)> = free.iter().map(|(&o, &l)| (o, l)).chain(taken.iter().copied()).collect();
            all.sort();
            let covered: u64 = all.iter().map(|r| r.1).sum();
            let gaps: u64 = all.windows(2).map(|w| w[1].0.saturating_sub(w[0].0 + w[0].1)).sum();
            assert!(all.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "step {step}: overlap");
            assert_eq!(covered + gaps + (size - all.last().map_or(0, |r| r.0 + r.1)), size);
            assert!(free.iter().zip(free.iter().skip(1)).all(|((&a, &al), (&b, _))| a + al < b), "step {step}: free neighbours not joined");
        }
        for (at, n) in taken.drain(..) {
            join_range(&mut free, at, n);
        }
        // (Alignment padding given to no image stays free, so all is one range again.)
        assert_eq!(free.into_iter().collect::<Vec<_>>(), vec![(0, size)]);
    }
}
