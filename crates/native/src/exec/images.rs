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
}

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
                            if let Ok(m) = unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(SLAB).memory_type_index(mt), None) } {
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

/// Image memory: slabs per memory type (`SLAB`), and with `DS_NATIVE_IMAGE_SLABS=0` blocks per
/// memory type, each filled from its start.
#[derive(Default)]
pub struct ImageArena {
    blocks: Vec<(u32, vk::DeviceMemory, u64)>,
    /// The slabs by number (None: freed), the helper, the slabs' bytes now, and the slabs taken
    /// from the helper, made on the executor's thread, and freed empty.
    slabs: Vec<Option<Slab>>,
    helper: Option<SlabHelper>,
    /// The slab being drained (`set_draining`): no new image is placed there.
    draining: Option<u32>,
    /// The image made next gets memory of its own, not a slab's range (set by the registry
    /// around `make_image` for its dummies, kept for the run: one in a slab kept that slab from
    /// emptying, its draining stuck there, run -203956).
    pub own_next: bool,
    /// No slab made ahead (`set_ahead`), and the spares freed unused so far.
    ahead_off: bool,
    pub ahead_freed: u64,
    pub slab_bytes: u64,
    pub slab_counts: [u64; 3],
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
}

impl ImageArena {
    /// The blocks' and slabs' memory (bytes) and the imports held (count, bytes), for the memory
    /// line.
    pub fn census(&self) -> (u64, usize, u64) {
        (self.blocks.len() as u64 * IMAGE_BLOCK + self.slab_bytes, self.imports.len(), self.imports_held)
    }

    /// The slabs' bytes given out now.
    pub fn slab_used(&self) -> u64 {
        self.slabs.iter().flatten().map(|s| s.used).sum()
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
        for (_, m, _) in self.blocks.drain(..) {
            unsafe { d.free_memory(m, None) };
        }
    }

    /// A range of `need` bytes at `align` in a slab of memory type `mt` (the smallest free range
    /// it fits), a new slab when none has one: the slab, the offset and its memory.
    fn place(&mut self, d: &ash::Device, mt: u32, need: u64, align: u64) -> Result<(u32, u64, vk::DeviceMemory), String> {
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
                let helper = self.helper.get_or_insert_with(|| SlabHelper::start(d.clone()));
                let ahead = helper.ready.lock().unwrap_or_else(|e| e.into_inner()).remove(&mt);
                let mem = match ahead {
                    Some(m) => {
                        self.slab_counts[0] += 1;
                        m
                    }
                    None => {
                        let m = super::vkr(unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(SLAB).memory_type_index(mt), None) }, "an image slab")?;
                        self.slab_counts[1] += 1;
                        m
                    }
                };
                if !self.ahead_off {
                    let _ = helper.tx.send(SlabJob::Make(mt));
                }
                self.slab_bytes += SLAB;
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

    /// A range a destroyed image held, back to its slab (the GPU done with it): a slab left empty
    /// is freed by the helper while another slab of its type remains.
    pub fn give_back(&mut self, (slab, off, size): (u32, u64, u64)) {
        let Some(Some(s)) = self.slabs.get_mut(slab as usize) else { return };
        s.used = s.used.saturating_sub(size);
        join_range(&mut s.free, off, size);
        let (mt, empty) = (s.mt, s.used == 0);
        if empty && self.slabs.iter().enumerate().any(|(j, x)| j != slab as usize && x.as_ref().is_some_and(|x| x.mt == mt)) {
            if let (Some(s), Some(h)) = (self.slabs[slab as usize].take(), self.helper.as_ref()) {
                let _ = h.tx.send(SlabJob::Free(s.mem));
                self.slab_bytes -= SLAB;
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
/// the regions of its levels.
pub struct Paged {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub bytes: u64,
    pub regions: Vec<vk::BufferImageCopy>,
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
        let image = vkr(unsafe { self.gpu.device.create_image(&ci, None) }, "image")?;
        let mut alone = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut alone);
        unsafe { self.gpu.device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut req2) };
        let req = req2.memory_requirements;
        let must_alone = alone.requires_dedicated_allocation == vk::TRUE;
        let mut slab = None;
        let placed = (|| -> Result<vk::DeviceMemory, String> {
            let mt = self.gpu.device_memory_type(req.memory_type_bits).ok_or("no device memory type for an image")?;
            let need = req.size;
            if slabs_on() && need < OWN_MIN && !must_alone && !self.images.own_next {
                let (i, at, memory) = self.images.place(&self.gpu.device, mt, need, req.alignment)?;
                if let Err(e) = vkr(unsafe { self.gpu.device.bind_image_memory(image, memory, at) }, "bind image") {
                    self.images.give_back((i, at, need));
                    return Err(e);
                }
                slab = Some((i, at, need));
                return Ok(vk::DeviceMemory::null());
            }
            if need >= DEDICATED_MIN || slabs_on() {
                let mut ded = vk::MemoryDedicatedAllocateInfo::default().image(image);
                let m = vkr(unsafe { self.gpu.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(need).memory_type_index(mt).push_next(&mut ded), None) }, "image memory")?;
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
                    let m = vkr(unsafe { self.gpu.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(mt), None) }, "image memory")?;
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
        let aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        // Into GENERAL before any use (the barrier recorded in the next work).
        let full = if d.format == vk::Format::D32_SFLOAT_S8_UINT || d.format == vk::Format::D24_UNORM_S8_UINT || d.format == vk::Format::D16_UNORM_S8_UINT { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { aspect };
        let range = vk::ImageSubresourceRange { aspect_mask: full, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS };
        let cb = self.cb()?;
        let b = [vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(range)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        unsafe { self.rc.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b) };
        // (Zeroed after the change of layout, before any use: `zero_images`.)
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
        Ok(NImage { image, desc: *d, aspect, storage: usage.contains(vk::ImageUsageFlags::STORAGE), bytes: req.size, mem, shared: false, pin: None, slab })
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
        Ok(NImage { image, desc: *d, aspect, storage: usage.contains(vk::ImageUsageFlags::STORAGE), bytes: req.size, mem: vk::DeviceMemory::null(), shared: true, pin: None, slab: None })
    }

    /// An image and views of it no longer used: destroyed (its own memory freed) once the GPU has
    /// passed the work recorded so far (`flush`, `reclaim`).
    pub fn retire_image(&mut self, img: NImage, views: Vec<vk::ImageView>) {
        if img.shared {
            self.images.shared = self.images.shared.saturating_sub(1);
            self.images.shared_bytes = self.images.shared_bytes.saturating_sub(img.bytes);
        } else {
            self.images.bytes = self.images.bytes.saturating_sub(img.bytes);
        }
        self.images.retired += 1;
        self.images.retired_bytes += img.bytes;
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
    }

    /// A view of `img` (`storage`: a storage view, else sampled).
    #[allow(clippy::too_many_arguments)]
    pub fn image_view(&self, img: &NImage, view_type: vk::ImageViewType, format: vk::Format, components: vk::ComponentMapping, base_level: u32, levels: u32, base_layer: u32, layers: u32, storage: bool) -> Result<vk::ImageView, String> {
        // (Levels past the image's chain, `chain_levels`: its last level, as 1x1 as theirs.)
        let have = img.desc.levels.max(1);
        let base_level = base_level.min(have - 1);
        let levels = levels.clamp(1, have - base_level);
        let range = vk::ImageSubresourceRange { aspect_mask: img.aspect, base_mip_level: base_level, level_count: levels.max(1), base_array_layer: base_layer, layer_count: layers.max(1) };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if storage { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::SAMPLED });
        let ci = vk::ImageViewCreateInfo::default().image(img.image).view_type(view_type).format(format).components(if storage { vk::ComponentMapping::default() } else { components }).subresource_range(range).push_next(&mut usage);
        vkr(unsafe { self.gpu.device.create_image_view(&ci, None) }, "image view")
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
        if bytes.is_empty() {
            return Ok(());
        }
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
        // (Levels past the image's chain left out, `chain_levels`.)
        let have = img.desc.levels.max(1);
        let kept: Vec<vk::BufferImageCopy>;
        let regions = if regions.iter().any(|r| r.image_subresource.mip_level >= have) {
            kept = regions.iter().filter(|r| r.image_subresource.mip_level < have).copied().collect();
            self.stats.past_chain += (regions.len() - kept.len()) as u64;
            &kept[..]
        } else {
            regions
        };
        if regions.is_empty() {
            return Ok(());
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
    pub fn store_texels(&mut self, img: &NImage, texels: &[(u32, u32, u32, u32)], bytes: &[u8]) -> Result<(), String> {
        if texels.is_empty() || bytes.is_empty() {
            return Ok(());
        }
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
        let b = self.gpu.buffer_system(at)?;
        let paged = Paged { buffer: b.buffer, memory: b.memory, bytes: at, regions };
        self.need_full();
        let cb = match self.cb() {
            Ok(cb) => cb,
            Err(e) => {
                self.retire_mem_pending.push((paged.memory, paged.buffer));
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
        self.need_full();
        let r = self.cb().map(|cb| unsafe { self.rc.cmd_copy_buffer_to_image(cb, p.buffer, img.image, vk::ImageLayout::GENERAL, &p.regions) });
        self.need_full();
        self.retire_mem_pending.push((p.memory, p.buffer));
        self.stats.paged_in += 1;
        r
    }

    /// Part of a page copied into `img` by `regions` (in `img`'s terms) after the work recorded so
    /// far, the page kept: the blocks the GPU stored through an uncompressed view given back, into
    /// a block-compressed image of the same memory made later.
    pub fn page_copy(&mut self, img: &NImage, p: &Paged, regions: &[vk::BufferImageCopy]) -> Result<(), String> {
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
        self.retire_mem_pending.push((p.memory, p.buffer));
    }

    /// Level 0 of `src` into level 0 of `dst` (the same size), `layers`
    /// layers of `texel` bytes a texel, each through its own aspect by way of
    /// the staging buffer: a colour image's texels into a depth image's depth
    /// plane (no image copy joins a colour and a depth format).
    pub fn copy_through(&mut self, src: &NImage, dst: &NImage, layers: u32, texel: u32) -> Result<(), String> {
        let len = Self::level_bytes(src, 0, layers, texel);
        if len > self.st_size {
            return Err(format!("a copy of {len} bytes"));
        }
        let at = self.staging_alloc(len)?;
        self.need_full();
        let cb = self.cb()?;
        let a = [Self::level_region(src, 0, 0, layers, at)];
        unsafe { self.rc.cmd_copy_image_to_buffer(cb, src.image, vk::ImageLayout::GENERAL, self.staging.buffer, &a) };
        // (The full barrier the next command buffer use records orders the two copies.)
        self.need_full();
        let cb = self.cb()?;
        let b = [Self::level_region(dst, 0, 0, layers, at)];
        unsafe { self.rc.cmd_copy_buffer_to_image(cb, self.staging.buffer, dst.image, vk::ImageLayout::GENERAL, &b) };
        self.need_full();
        self.stats.copies += 1;
        Ok(())
    }

    /// Levels [0, `levels`) and layers [0, `layers`) of `src`, an uncompressed image whose texels
    /// are `dst`'s blocks (the same bytes a texel as a block; `dst` four times its size), copied
    /// into `dst`, block-compressed: the GPU's block compression stores the blocks through such a
    /// view of the compressed image's memory, which here is an image of its own.
    pub fn copy_blocks(&mut self, src: &NImage, dst: &NImage, levels: u32, layers: u32) -> Result<(), String> {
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
        self.need_full();
        let cb = self.cb()?;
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
        self.need_full();
        self.stats.clears += 1;
        Ok(())
    }

    /// Zeros over every level and layer of a block-compressed `img` (a clear cannot take those
    /// formats), copied from the zero page (`ZERO_BYTES` a region, the page zeroed again first: a
    /// stray store through a null buffer may land there). With `poison` (diagnosis) the record
    /// ring's bytes instead: garbage blocks. The number of regions.
    pub fn zero_image(&mut self, img: &NImage, poison: bool) -> Result<u32, String> {
        self.zero_some(img, None, poison)
    }

    /// The parts (level, layer) of `img` named zeroed after the work recorded so far: a
    /// block-compressed image's from the zero page as `zero_image`, another's cleared unless it
    /// was zeroed as made (`zero_images`): a texture's parts not mapped at its first fill, mips
    /// the title has not streamed in, without zeros staged and copied over the bus. The number
    /// of regions or ranges.
    pub fn zero_parts(&mut self, img: &NImage, parts: &[(u32, u32)]) -> Result<u32, String> {
        let have = img.desc.levels.max(1);
        let parts: Vec<(u32, u32)> = parts.iter().filter(|p| p.0 < have).copied().collect();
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
    pub fn read_level(&mut self, img: &NImage, level: u32, layer: u32, count: u32, len: u64) -> Result<Vec<u8>, String> {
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
    pub fn heap_put(&self, binding: u32, index: u32, view: vk::ImageView, sampler: vk::Sampler) {
        self.gpu.heap_put(binding, index, view, sampler);
    }
}

#[cfg(test)]
mod slab_tests {
    use super::*;
    use std::collections::BTreeMap;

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
