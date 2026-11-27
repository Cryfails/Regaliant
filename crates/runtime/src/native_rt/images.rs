//! The verify executor's images (stage 2, docs/NATIVE-DESIGN.md 7e). The
//! title side's registry (`shadow`) gives every (T# identity, view) and S# its
//! heap index as the records are written; those indices come here and an
//! executed dispatch's handles name them. An index's view is made at its
//! first use by an executed dispatch, on an image keyed as main's image
//! cache keys the T# (`gpu::images::Images::key_of`: so the executor's image
//! and the translated renderer's of the same T# hold the same texels), and
//! the image is filled from main's cache then (`read_level_for`) and again
//! at every held sync, as buffers are filled from guest memory: render
//! targets and storage images never reach guest memory, textures are already
//! detiled there. Views follow main's rules (`Images::view_full`): the
//! shader's dimension picks the view type, the T#'s DST_SEL its swizzle,
//! storage views take one level and no sRGB format. At the held check the
//! images the executor's dispatches wrote are read back on both devices and
//! compared.

use ::native::exec::{Exec, ImageDesc, NImage};
use ::native::record::View;
use crate::gpu::desc::Tsharp;
use crate::gpu::images::{ImageKey, Images};
use ash::vk;
use rdna::translate::native::{HandleKind, Layout, HEAP_SAMPLED, HEAP_SAMPLERS, HEAP_STORAGE};
use rdna::translate::{ImageDim, NumClass, IMAGE_TABLE_LEN, MIP_VIEWS};
use std::collections::{BTreeMap, HashMap, HashSet};

/// One of the executor's images.
pub struct Img {
    pub n: NImage,
    /// Filled from main's cache at least once.
    pub synced: bool,
}

#[derive(Default, Clone, Copy)]
pub struct IStats {
    pub images: u64,
    pub views: u64,
    pub samplers: u64,
    pub failed: u64,
    pub first_syncs: u64,
    pub sync_failed: u64,
    pub dummies: u64,
    /// Sampled views made again over a depth surface made after them.
    pub depth_remakes: u64,
}

#[derive(Default)]
pub struct Reg {
    sampled: HashMap<u32, ([u32; 8], View)>,
    storage: HashMap<u32, ([u32; 8], View)>,
    samplers: HashMap<u32, ([u32; 4], bool)>,
    /// Indices made (true) or that could not be (false, with why).
    made: HashMap<(u32, u32), Result<(), String>>,
    pub images: HashMap<ImageKey, Img>,
    views: Vec<vk::ImageView>,
    /// Attachment views by (image, format, level, layer).
    att: HashMap<(ImageKey, i32, u32, u32), vk::ImageView>,
    made_samplers: Vec<vk::Sampler>,
    dummies: HashMap<(i32, bool, u8), (NImage, vk::ImageView)>,
    /// Images the executor's dispatches bound for storage since the last
    /// sync, and the program that last did.
    pub written: HashMap<ImageKey, u64>,
    /// Why views could not be made, counted.
    pub why: BTreeMap<String, u64>,
    pub stats: IStats,
}

/// The format of `class` a view of `f` takes (the shader's image variable
/// has that sampled type): the same layout as `f` where one exists.
fn class_format(f: vk::Format, class: NumClass) -> vk::Format {
    use vk::Format as F;
    let is_uint = |f: F| matches!(f, F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT | F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT | F::R32_UINT | F::R32G32_UINT | F::R32G32B32A32_UINT | F::A2B10G10R10_UINT_PACK32);
    let is_sint = |f: F| matches!(f, F::R8_SINT | F::R8G8_SINT | F::R8G8B8A8_SINT | F::R16_SINT | F::R16G16_SINT | F::R16G16B16A16_SINT | F::R32_SINT | F::R32G32_SINT | F::R32G32B32A32_SINT);
    let have = if is_uint(f) { NumClass::Uint } else if is_sint(f) { NumClass::Sint } else { NumClass::Float };
    if std::mem::discriminant(&have) == std::mem::discriminant(&class) {
        return f;
    }
    // (Each layout's three: float, uint, sint.)
    let fam: [(F, F, F); 11] = [
        (F::R8_UNORM, F::R8_UINT, F::R8_SINT),
        (F::R8G8_UNORM, F::R8G8_UINT, F::R8G8_SINT),
        (F::R8G8B8A8_UNORM, F::R8G8B8A8_UINT, F::R8G8B8A8_SINT),
        (F::R16_SFLOAT, F::R16_UINT, F::R16_SINT),
        (F::R16G16_SFLOAT, F::R16G16_UINT, F::R16G16_SINT),
        (F::R16G16B16A16_SFLOAT, F::R16G16B16A16_UINT, F::R16G16B16A16_SINT),
        (F::R32_SFLOAT, F::R32_UINT, F::R32_SINT),
        (F::R32G32_SFLOAT, F::R32G32_UINT, F::R32G32_SINT),
        (F::R32G32B32A32_SFLOAT, F::R32G32B32A32_UINT, F::R32G32B32A32_SINT),
        (F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_UINT_PACK32, F::R32_SINT),
        (F::B10G11R11_UFLOAT_PACK32, F::R32_UINT, F::R32_SINT),
    ];
    let float_of = |f: F| match f {
        F::R8_SRGB | F::R8_SNORM => F::R8_UNORM,
        F::R8G8_SRGB | F::R8G8_SNORM => F::R8G8_UNORM,
        F::R8G8B8A8_SRGB | F::R8G8B8A8_SNORM | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => F::R8G8B8A8_UNORM,
        F::R16_UNORM | F::R16_SNORM => F::R16_SFLOAT,
        F::R16G16_UNORM | F::R16G16_SNORM => F::R16G16_SFLOAT,
        F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM => F::R16G16B16A16_SFLOAT,
        x => x,
    };
    let g = float_of(f);
    for (fl, u, s) in fam {
        if g == fl || f == u || f == s {
            return match class {
                NumClass::Float => fl,
                NumClass::Uint => u,
                NumClass::Sint => s,
            };
        }
    }
    f
}

/// Storage views cannot be sRGB (main's `storage_format`).
fn storage_format(f: vk::Format) -> vk::Format {
    match f {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8_SRGB => vk::Format::R8G8_UNORM,
        vk::Format::R8_SRGB => vk::Format::R8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        x => x,
    }
}

/// New images filled from main's cache at once (`DS_NATIVE_EXEC_FIRST_FILL=1`);
/// else at the next held sync (a fill outside a hold holds main's image
/// cache and queue while main renders: the game crawled with draws on).
fn first_fills() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_FIRST_FILL").ok().as_deref() == Some("1"))
}

fn texel_size(f: vk::Format) -> u32 {
    crate::gpu::images::texel_bytes(f)
}

impl Reg {
    /// The indices the title side's registry gave since the last call.
    pub fn register(&mut self, views: Vec<(u32, [u32; 8], View)>, samplers: Vec<(u32, [u32; 4], bool)>) {
        for (i, t, v) in views {
            if v.storage {
                self.storage.insert(i, (t, v));
            } else {
                self.sampled.insert(i, (t, v));
            }
        }
        for (i, s, c) in samplers {
            self.samplers.insert(i, (s, c));
        }
    }

    /// The image of a T# (made and first filled from main's cache when new).
    fn image_for(&mut self, ex: &mut Exec, raw: &[u32; 8]) -> Result<ImageKey, String> {
        let t = Tsharp::decode(raw);
        let key = Images::key_of(&t).ok_or_else(|| format!("T# format {} unsupported", t.format))?;
        if self.images.contains_key(&key) {
            return Ok(key);
        }
        let d = ImageDesc { format: key.format, width: key.width, height: key.height, layers: key.layers, levels: key.levels, ty3d: key.ty3d, cube: key.cube };
        let n = ex.make_image(&d)?;
        self.stats.images += 1;
        self.images.insert(key, Img { n, synced: false });
        if first_fills() && self.sync_one(ex, &key).is_ok() {
            self.stats.first_syncs += 1;
        }
        Ok(key)
    }

    /// A 1x1 image of zeros and its view, for a handle whose view the image
    /// cannot give (a 3D view of a 2D texture: the module picks the other).
    fn dummy(&mut self, ex: &mut Exec, vt: vk::ImageViewType, storage: bool, class: NumClass) -> Result<vk::ImageView, String> {
        let c = match class {
            NumClass::Float => 0u8,
            NumClass::Uint => 1,
            NumClass::Sint => 2,
        };
        if let Some((_, v)) = self.dummies.get(&(vt.as_raw(), storage, c)) {
            return Ok(*v);
        }
        let format = match class {
            NumClass::Float => vk::Format::R32_SFLOAT,
            NumClass::Uint => vk::Format::R32_UINT,
            NumClass::Sint => vk::Format::R32_SINT,
        };
        let (ty3d, cube, layers) = match vt {
            vk::ImageViewType::TYPE_3D => (true, false, 1),
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => (false, true, 6),
            _ => (false, false, 1),
        };
        let n = ex.make_image(&ImageDesc { format, width: 1, height: 1, layers, levels: 1, ty3d, cube })?;
        let v = ex.image_view(&n, vt, format, vk::ComponentMapping::default(), 0, 1, 0, layers, storage)?;
        self.stats.dummies += 1;
        self.dummies.insert((vt.as_raw(), storage, c), (n, v));
        Ok(v)
    }

    /// Makes the view of heap index `i` (`storage`: of the storage heap) and
    /// puts it there; for a mips view the `MIP_VIEWS` consecutive ones.
    fn make_view(&mut self, ex: &mut Exec, i: u32, storage: bool) -> Result<(), String> {
        let (raw, view) = if storage { self.storage.get(&i) } else { self.sampled.get(&i) }.copied().ok_or_else(|| format!("index {i} not given by the registry"))?;
        if matches!(view.dim, ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
            return Err("multisampled".into());
        }
        let t = Tsharp::decode(&raw);
        let key = self.image_for(ex, &raw)?;
        // (A texture over a depth surface the executor draws: its depth aspect, as main samples
        // rendered depth; the image of the T#'s own format would never see those draws.)
        let depth_key = if storage { None } else { self.images.keys().find(|k| k.base == key.base && crate::gpu::images::is_depth(k.format) && k.width == key.width && k.height == key.height).copied() };
        let key = depth_key.unwrap_or(key);
        let img_storage = self.images[&key].n.storage;
        let fmt0 = if storage { storage_format(key.format) } else { key.format };
        let fmt = if depth_key.is_some() { key.format } else { class_format(fmt0, view.class) };
        // The view type the shader's variable has, with the T#'s layers.
        let (vt, base_layer, layers) = match view.dim {
            ImageDim::D3 => (vk::ImageViewType::TYPE_3D, 0, 1),
            ImageDim::Cube if !storage => (vk::ImageViewType::CUBE, 0, 6),
            ImageDim::CubeArray if !storage => (vk::ImageViewType::CUBE_ARRAY, 0, (t.depth / 6 * 6).max(6)),
            ImageDim::Cube | ImageDim::CubeArray | ImageDim::D2Array | ImageDim::D1Array => (vk::ImageViewType::TYPE_2D_ARRAY, if matches!(view.dim, ImageDim::Cube | ImageDim::CubeArray) { 0 } else { t.base_array }, if key.ty3d { 1 } else { key.layers.saturating_sub(if matches!(view.dim, ImageDim::Cube | ImageDim::CubeArray) { 0 } else { t.base_array }).max(1) }),
            _ => (vk::ImageViewType::TYPE_2D, t.base_array.min(key.layers.saturating_sub(1)), 1),
        };
        // (A view type the image cannot give: the module will not read it.)
        let fits = match vt {
            vk::ImageViewType::TYPE_3D => key.ty3d,
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => !key.ty3d && key.cube && key.layers >= base_layer + layers,
            _ => !key.ty3d && base_layer + layers <= key.layers,
        };
        let sel = |s: u16| -> vk::ComponentSwizzle {
            match s & 7 {
                0 => vk::ComponentSwizzle::ZERO,
                1 => vk::ComponentSwizzle::ONE,
                4 => vk::ComponentSwizzle::R,
                5 => vk::ComponentSwizzle::G,
                6 => vk::ComponentSwizzle::B,
                _ => vk::ComponentSwizzle::A,
            }
        };
        let comps = vk::ComponentMapping { r: sel(t.dst_sel), g: sel(t.dst_sel >> 3), b: sel(t.dst_sel >> 6), a: sel(t.dst_sel >> 9) };
        let levels_avail = key.levels.max(1);
        let base_level = t.base_level.min(levels_avail - 1);
        let binding = if storage { HEAP_STORAGE } else { HEAP_SAMPLED };
        let count = if view.mips { MIP_VIEWS } else { 1 };
        for k in 0..count {
            let v = if !fits || (storage && !img_storage) {
                self.dummy(ex, vt, storage, view.class)?
            } else {
                let img = &self.images[&key];
                let (bl, nl) = if storage {
                    ((base_level + k).min(levels_avail - 1), 1)
                } else {
                    let last = (t.last_level + 1).clamp(base_level + 1, levels_avail);
                    (base_level, last - base_level)
                };
                let v = ex.image_view(&img.n, vt, fmt, comps, bl, nl, base_layer, layers, storage)?;
                self.views.push(v);
                self.stats.views += 1;
                v
            };
            ex.heap_put(binding, i + k, v, vk::Sampler::null());
        }
        Ok(())
    }

    fn ensure_view(&mut self, ex: &mut Exec, i: u32, storage: bool) -> Result<(), String> {
        if i == 0 {
            return Ok(());
        }
        let k = (i, storage as u32);
        if let Some(r) = self.made.get(&k) {
            return r.clone();
        }
        let r = self.make_view(ex, i, storage);
        if let Err(e) = &r {
            self.stats.failed += 1;
            *self.why.entry(e.chars().take(60).collect()).or_insert(0) += 1;
        }
        self.made.insert(k, r.clone());
        r
    }

    fn ensure_sampler(&mut self, ex: &mut Exec, i: u32) -> Result<(), String> {
        let k = (i, 2);
        if let Some(r) = self.made.get(&k) {
            return r.clone();
        }
        let r: Result<(), String> = (|| {
            let (s, c) = self.samplers.get(&i).copied().ok_or_else(|| format!("sampler {i} not given by the registry"))?;
            let smp = ex.gpu.sampler_from(&s, c)?;
            ex.heap_put(HEAP_SAMPLERS, i, vk::ImageView::null(), smp);
            self.made_samplers.push(smp);
            self.stats.samplers += 1;
            Ok(())
        })();
        if let Err(e) = &r {
            self.stats.failed += 1;
            *self.why.entry(e.chars().take(60).collect()).or_insert(0) += 1;
        }
        self.made.insert(k, r.clone());
        r
    }

    /// Makes what a dispatch's handles name (its record's indices) and notes
    /// the images it binds for storage as written by `writer`.
    pub fn prepare(&mut self, ex: &mut Exec, layout: &Layout, rec: &[u32], writer: u64) -> Result<(), String> {
        for h in &layout.handles {
            let at = h.at as usize;
            let get = |k: usize| rec.get(at + k).copied().unwrap_or(0);
            match h.kind {
                HandleKind::Sampled { .. } => self.ensure_view(ex, get(0), false)?,
                HandleKind::Sampled3dOr2d { .. } => {
                    self.ensure_view(ex, get(0), false)?;
                    self.ensure_view(ex, get(1), false)?;
                }
                HandleKind::Storage { .. } | HandleKind::StorageMips { .. } => {
                    let i = get(0);
                    self.ensure_view(ex, i, true)?;
                    if let Some((raw, _)) = self.storage.get(&i) {
                        if let Some(key) = Images::key_of(&Tsharp::decode(raw)) {
                            self.written.insert(key, writer);
                        }
                    }
                }
                HandleKind::Table { .. } => {
                    for k in 0..IMAGE_TABLE_LEN as usize {
                        self.ensure_view(ex, get(k), false)?;
                    }
                }
                HandleKind::Sampler => {
                    self.ensure_sampler(ex, get(0))?;
                    self.ensure_sampler(ex, get(1))?;
                }
            }
        }
        Ok(())
    }

    /// Main's texels of an image's levels into the executor's image (the
    /// title held and main's queues idle, or as main has them now for a new
    /// image).
    pub fn sync_one(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<u64, String> {
        let Some(img) = self.images.get_mut(key) else { return Err("no such image".into()) };
        let count = if key.ty3d { 1 } else { key.layers.max(1) };
        let mut bytes = 0u64;
        for level in 0..key.levels.max(1) {
            let r = crate::gpu::images::with(|im| im.read_level_for(key, level, 0, count));
            let (data, main_key) = match r {
                Ok(x) => x,
                Err(e) => {
                    self.stats.sync_failed += 1;
                    *self.why.entry(format!("fill: {}", e.chars().take(40).collect::<String>())).or_insert(0) += 1;
                    if self.stats.sync_failed <= 12 {
                        crate::info!("native exec: image {:#x} {}x{}x{} {:?} ({} levels{}{}) not filled from main's cache: {e}; main has at that address: {}", key.base, key.width, key.height, key.layers, key.format, key.levels, if key.ty3d { ", 3D" } else { "" }, if key.cube { ", cube" } else { "" }, crate::gpu::images::with(|im| im.at_base_report(key.base)));
                    }
                    return Err(e);
                }
            };
            let same_layout = main_key.width == key.width && main_key.height == key.height && main_key.ty3d == key.ty3d && (key.ty3d || main_key.layers >= count) && {
                let a = texel_size(main_key.format);
                let b = texel_size(key.format);
                a == b || (crate::gpu::images::is_depth(main_key.format) && (b == 4 || (b == 1 && key.format == vk::Format::R8_UINT) || crate::gpu::images::is_depth(key.format)))
            };
            // (Depth formats: the depth aspect's bytes, as main's readback gives them.)
            let unit = match key.format {
                vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 2,
                f if crate::gpu::images::is_depth(f) => 4,
                f => texel_size(f),
            };
            let want = Exec::level_bytes(&img.n, level, count, unit);
            if !same_layout || data.len() as u64 != want {
                self.stats.sync_failed += 1;
                *self.why.entry(format!("fill: main's image differs ({:?} {}x{}x{} for {:?} {}x{}x{})", main_key.format, main_key.width, main_key.height, main_key.layers, key.format, key.width, key.height, key.layers)).or_insert(0) += 1;
                return Err(format!("main holds {:?} as {main_key:?} ({} bytes for {want})", key, data.len()));
            }
            ex.upload_level(&img.n, level, 0, count, &data)?;
            bytes += data.len() as u64;
        }
        img.synced = true;
        Ok(bytes)
    }

    /// Every image synced from main's cache (at a held sync): (images, bytes, failed).
    pub fn sync_all(&mut self, ex: &mut Exec) -> (u64, u64, u64) {
        let keys: Vec<ImageKey> = self.images.keys().copied().collect();
        let (mut n, mut bytes, mut failed) = (0u64, 0u64, 0u64);
        for k in keys {
            match self.sync_one(ex, &k) {
                Ok(b) => {
                    n += 1;
                    bytes += b;
                }
                Err(_) => failed += 1,
            }
            // (Staging in bounded pieces: each image's copies done before the next.)
            let _ = ex.wait_idle();
        }
        self.written.clear();
        (n, bytes, failed)
    }

    /// The images the executor's dispatches wrote since the last sync, each
    /// level against main's (the frame just checked): a report line.
    pub fn compare_written(&mut self, ex: &mut Exec, tainted: &HashSet<u64>) -> String {
        let (mut equal, mut differ, mut tainted_n, mut failed) = (0u64, 0u64, 0u64, 0u64);
        let mut by_writer: HashMap<u64, (u64, u64, u64, String)> = HashMap::new();
        let written: Vec<(ImageKey, u64)> = self.written.iter().map(|(k, w)| (*k, *w)).collect();
        for (key, writer) in written {
            if tainted.contains(&key.base) {
                tainted_n += 1;
                continue;
            }
            let Some(img) = self.images.get(&key) else { continue };
            let count = if key.ty3d { 1 } else { key.layers.max(1) };
            let mut same = true;
            let (mut dw, mut close) = (0u64, 0u64);
            let mut first = String::new();
            let mut ok = true;
            for level in 0..key.levels.max(1) {
                let len = Exec::level_bytes(&img.n, level, count, texel_size(key.format));
                let mine = match ex.read_level(&img.n, level, 0, count, len) {
                    Ok(m) => m,
                    Err(_) => {
                        ok = false;
                        break;
                    }
                };
                let theirs = match crate::gpu::images::with(|im| im.read_level_for(&key, level, 0, count)) {
                    Ok((d, _)) if d.len() == mine.len() => d,
                    _ => {
                        ok = false;
                        break;
                    }
                };
                if mine != theirs {
                    same = false;
                    let d = ::native::check::compare(&mine, &theirs);
                    dw += d.dwords as u64;
                    close += d.float_close as u64;
                    if first.is_empty() {
                        if let Some(i) = mine.chunks_exact(4).zip(theirs.chunks_exact(4)).position(|(a, b)| a != b) {
                            let rd = |b: &[u8]| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                            first = format!("level {level} dword {i}: native {:#x}, translated {:#x}", rd(&mine), rd(&theirs));
                        }
                    }
                }
            }
            if !ok {
                failed += 1;
                continue;
            }
            if same {
                equal += 1;
            } else {
                differ += 1;
                let e = by_writer.entry(writer).or_insert((0, 0, 0, String::new()));
                e.0 += 1;
                e.1 += dw;
                e.2 += close;
                if e.3.is_empty() {
                    e.3 = format!("{:#x} {}x{}x{} {:?}: {first}", key.base, key.width, key.height, key.layers, key.format);
                }
            }
        }
        let mut v: Vec<(u64, (u64, u64, u64, String))> = by_writer.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        let top: Vec<String> = v.iter().take(6).map(|(h, (n, d, c, ex))| format!("{h:016x} {n} images, {d} dwords, {c} within float tolerance ({ex})")).collect();
        format!(
            "images its dispatches wrote: {equal} equal, {differ} differ, {tainted_n} written by left-out work too, {failed} not compared{}",
            if top.is_empty() { String::new() } else { format!("; differing by last writer: {}", top.join("; ")) }
        )
    }

    /// The executor's image for a render target's key: the image of that
    /// key, else one at the same base of the same size and texel size (a
    /// texture's key of the same memory), else a new one filled from main's
    /// cache.
    fn target_image(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<ImageKey, String> {
        if self.images.contains_key(key) {
            return Ok(*key);
        }
        let tb = texel_size(key.format);
        let depth = crate::gpu::images::is_depth(key.format);
        if !depth {
            if let Some(k) = self.images.keys().find(|k| k.base == key.base && k.width == key.width && k.height == key.height && k.ty3d == key.ty3d && k.layers >= key.layers && texel_size(k.format) == tb && !crate::gpu::images::is_depth(k.format)) {
                return Ok(*k);
            }
        }
        let d = ImageDesc { format: key.format, width: key.width, height: key.height, layers: key.layers, levels: key.levels, ty3d: key.ty3d, cube: false };
        let n = ex.make_image(&d)?;
        self.stats.images += 1;
        self.images.insert(*key, Img { n, synced: false });
        if depth {
            // (Textures over this surface made before it are made again: their views read it now.)
            let base = key.base;
            let stale: Vec<u32> = self.sampled.iter().filter(|(_, (raw, _))| Tsharp::decode(raw).base == base).map(|(i, _)| *i).collect();
            for i in stale {
                if self.made.remove(&(i, 0)).is_some() {
                    self.stats.depth_remakes += 1;
                }
            }
        }
        if first_fills() && self.sync_one(ex, key).is_ok() {
            self.stats.first_syncs += 1;
        }
        Ok(*key)
    }

    /// The attachment view a draw's target needs.
    pub fn target_view(&mut self, ex: &mut Exec, s: &super::draws::Surface) -> Result<vk::ImageView, String> {
        let k = self.target_image(ex, &s.key)?;
        let img = &self.images[&k];
        let level = s.mip.min(k.levels.max(1) - 1);
        let layer = if k.ty3d { 0 } else { s.slice.min(k.layers.max(1) - 1) };
        let ak = (k, s.key.format.as_raw(), level, layer);
        if let Some(v) = self.att.get(&ak) {
            return Ok(*v);
        }
        let v = ex.attachment_view(&img.n, s.key.format, level, layer)?;
        self.att.insert(ak, v);
        Ok(v)
    }

    pub fn line(&self) -> String {
        let s = self.stats;
        let why: Vec<String> = self.why.iter().map(|(k, v)| format!("{k} {v}")).collect();
        format!(
            "{} images ({} MiB), {} views, {} samplers, {} dummy views, {} first filled from main's cache, {} fills failed, {} views or samplers not made{}",
            s.images,
            ex_bytes(self) >> 20,
            s.views,
            s.samplers,
            s.dummies,
            s.first_syncs,
            s.sync_failed,
            s.failed,
            if why.is_empty() { String::new() } else { format!(" ({})", why.join(", ")) }
        )
    }
}

fn ex_bytes(r: &Reg) -> u64 {
    r.images.values().map(|i| i.n.bytes).sum()
}
