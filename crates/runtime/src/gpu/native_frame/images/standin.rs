//! `--run-all` test stand-ins of the image store (replay test side only).
//!
//! The strict store refuses a fetch for what a surface was made as (another format, size or tiling than the reader's), for a
//! T# word it does not prove (resource level 0 outside the measured envelope, unread bits), for a plane a buffer write
//! covered, or for a binding kind it does not bind. Under `--run-all` the replay wants every command to run, so that the
//! next break shows. Each place that refuses checks `self.stand.on` (set only by `ImageStore::set_run_all`, which only the
//! replay's `Session::set_run_all` calls) and makes a stand-in instead. A stand-in names itself (`stand_in:<name>`) and the
//! hole it covers in `State::notes`; the consumer notes both as taint reasons of its command, so the command and everything
//! it writes is tainted for every later reader. Nothing here runs without `--run-all`: the strict path and the live game
//! never set `on`.
//!
//! What a stand-in uses is the game's own data as it stands and Vulkan as the spec defines it:
//! * a T# word the strict decode does not prove is read at face value (the decode's own fields);
//! * a reader of another description of a surface gets a new image of ITS description, filled from the surface's bytes with
//!   `vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage` where both planes have the same texel size (the buffer copy
//!   reinterprets the texels as the spec defines it), else from the arena bytes at the reader's address (the save's, as a
//!   new surface is made);
//! * a write through another description takes the surface out and makes it again as the writer describes it, with the old
//!   bytes copied over in the same way.

use super::*;

/// The state of the stand-ins: off unless `--run-all`.
#[derive(Default)]
pub(super) struct State {
    pub on: bool,
    /// (kind, address): `stand_in:<name>` and the hole it covers, drained by the consumer after each command.
    pub notes: Vec<(String, u64)>,
    /// A counter that grows with every recorded or noted write: a side image copied at an earlier value is stale.
    pub epoch: u64,
    pub side: HashMap<SideKey, Side>,
}

/// A reader's own image of a surface: what the reader describes, at the surface's base.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct SideKey {
    base: u64,
    format: i32,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    volume: bool,
    depth: u32,
    cube: bool,
}

pub(super) struct Side {
    pub entry: Entry,
    /// The epoch it was last filled at (`u64::MAX`: never copied).
    epoch: u64,
    copied: bool,
}

/// What a copy needs of an image.
#[derive(Clone, Copy)]
struct Img {
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    format: vk::Format,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
}

impl Img {
    fn of(e: &Entry) -> Img {
        Img { image: e.image, aspect: e.aspect, format: e.format, width: e.width, height: e.height, levels: e.levels, layers: e.layers }
    }
}

/// The plane a copy reads or writes in `format` and the bytes of one of its texels: the colour of a colour format, the depth
/// or the stencil of a depth format. 0 bytes: no plane this copy can reinterpret (compressed formats, 24-bit depth).
fn plane(format: vk::Format, stencil: bool) -> (vk::ImageAspectFlags, u32) {
    use vk::Format as F;
    if stencil {
        return (vk::ImageAspectFlags::STENCIL, if old::has_stencil(format) { 1 } else { 0 });
    }
    match format {
        F::S8_UINT => (vk::ImageAspectFlags::STENCIL, 1),
        F::D16_UNORM | F::D16_UNORM_S8_UINT => (vk::ImageAspectFlags::DEPTH, 2),
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => (vk::ImageAspectFlags::DEPTH, 4),
        F::D24_UNORM_S8_UINT => (vk::ImageAspectFlags::DEPTH, 0),
        f if is_compressed(f) => (vk::ImageAspectFlags::COLOR, 0),
        f => (vk::ImageAspectFlags::COLOR, old::texel_bytes(f)),
    }
}

impl NativeImages {
    /// A stand-in was made: `stand_in:<name>` and the hole it covers, both about `addr`.
    pub(super) fn stand_note(&mut self, name: &str, addr: u64, hole: &str) {
        self.stand.notes.push((format!("stand_in:{name}"), addr));
        self.stand.notes.push((hole.to_string(), addr));
    }

    /// The T# spec of a fetch. A T# word the strict decode refuses as not proven (resource level 0 outside the measured
    /// envelope, a bit the decode does not read) is, with the stand-ins on, taken at face value: the decode's own fields.
    /// Every other refusal (a type, format or mip range the decode cannot lay out) stands.
    pub(super) fn spec_face(&mut self, tsharp: &[u32; 8], uses: ImageUses) -> Result<TextureSpec, &'static str> {
        let strict = texture_spec_with(tsharp, self.lax_unread, uses);
        let Err(n) = strict else { return strict };
        if !self.stand.on || !(n.starts_with(name::TEXTURE_RESOURCE_LEVEL_ZERO) || n == name::TEXTURE_WORDS || n == name::TEXTURE_MIPS) {
            return Err(n);
        }
        let (mut s, mut notes) = match texture_spec_with(tsharp, true, uses) {
            Ok(s) => (s, Vec::new()),
            // The mip range names levels the resource does not have: the resource is taken to hold every level its size allows and
            // the view is clamped to them (Vulkan needs the view inside the image).
            Err(m) if m == name::TEXTURE_MIPS => {
                let mut s = texture_spec_levels(tsharp, true, true, uses)?;
                let last_level = s.levels - 1;
                let base = s.t.base_level.min(last_level);
                let last = s.t.last_level.clamp(base, last_level);
                s.t.base_level = base;
                s.t.last_level = last;
                s.base_level = base;
                s.view_levels = last - base + 1;
                (s, vec![("mip_range_clamped", name::TEXTURE_MIPS)])
            }
            Err(m) => return Err(m),
        };
        if n == name::TEXTURE_WORDS {
            notes.push(("t_words_face_value", n));
        } else if n != name::TEXTURE_MIPS {
            notes.push(("level_zero_face_value", n));
        }
        for (what, hole) in notes {
            self.stand_note(what, s.t.base, hole);
        }
        Ok(s)
    }

    /// `--run-all`: a read of a surface the command renders into. The reader gets its own image (`side_texture`), copied from the
    /// plane at the time of the fetch.
    pub(super) fn copy_for_target_read(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        if !self.stand.on {
            return Err("image_unresolved");
        }
        let s = self.spec_face(tsharp, uses)?;
        self.side_texture(io, &s, "texture_is_target")
    }

    /// Copies one plane of `src` over one plane of `dst` through a buffer (Vulkan spec, `vkCmdCopyImageToBuffer` and
    /// `vkCmdCopyBufferToImage`: the texels are written to the buffer in the source plane's format and read from it in the
    /// destination's, so the planes need the same texel size). Levels and layers both hold, over the part of each level
    /// both have. False: nothing was copied (the texel sizes differ, or no plane can be copied).
    fn copy_plane(&mut self, io: &mut Io<'_>, src: Img, src_plane: (vk::ImageAspectFlags, u32), dst: Img, dst_plane: (vk::ImageAspectFlags, u32)) -> bool {
        let bytes = u64::from(src_plane.1);
        if bytes == 0 || src_plane.1 != dst_plane.1 {
            return false;
        }
        let levels = src.levels.min(dst.levels);
        let layers = src.layers.min(dst.layers);
        let (mut from, mut to) = (Vec::new(), Vec::new());
        let mut at = 0u64;
        for level in 0..levels {
            let (w, h) = ((src.width >> level).max(1).min((dst.width >> level).max(1)), (src.height >> level).max(1).min((dst.height >> level).max(1)));
            let region = |aspect: vk::ImageAspectFlags| vk::BufferImageCopy::default()
                .buffer_offset(at)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: level, base_array_layer: 0, layer_count: layers })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            from.push(region(src_plane.0));
            to.push(region(dst_plane.0));
            at += (u64::from(w) * u64::from(h) * u64::from(layers) * bytes).next_multiple_of(16);
        }
        if at == 0 {
            return false;
        }
        let c = ctx();
        let Ok((buffer, memory, _)) = c.host_buffer(at, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST) else { return false };
        self.staging.push(Staging { buffer, memory });
        io.rec.image_use(src.image, src.aspect, Use::TransferSrc);
        io.rec.image_use(dst.image, dst.aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, src.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &from);
            let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            c.device.cmd_copy_buffer_to_image(cmd, buffer, dst.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &to);
        }
        true
    }

    /// The surface at `base` was taken out (`old`) and made again as a writer describes it: the old bytes are copied over the
    /// new image where the texel sizes allow, and the old image goes to the graveyard (a fetch that spans this sees the image
    /// it holds was replaced, as for `grow`).
    pub(super) fn stand_replaced(&mut self, io: &mut Io<'_>, old: Entry, base: u64, what: &str) {
        let new = self.surfaces.get(&base).map(Img::of);
        let copied = match new {
            Some(n) => {
                let o = Img::of(&old);
                self.copy_plane(io, o, plane(o.format, false), n, plane(n.format, false))
            }
            None => false,
        };
        self.graveyard.push(old);
        self.grown += 1;
        self.stand_note(&format!("{what}_{}", if copied { "copy" } else { "arena" }), base, name::SURFACE_ALIAS);
    }

    /// The 8-bit image a read made of a depth image's stencil plane memory was taken out: its bytes go to the depth image's
    /// stencil plane (one byte a texel on both sides).
    pub(super) fn stand_stencil_plane(&mut self, io: &mut Io<'_>, old: Entry, depth_base: u64, stencil_base: u64) {
        let new = self.surfaces.get(&depth_base).map(Img::of);
        let copied = match new {
            Some(n) => {
                let o = Img::of(&old);
                self.copy_plane(io, o, plane(o.format, false), n, plane(n.format, true))
            }
            None => false,
        };
        self.graveyard.push(old);
        self.grown += 1;
        self.stand_note(&format!("stencil_plane_{}", if copied { "copy" } else { "arena" }), stencil_base, name::SURFACE_ALIAS);
    }

    /// A reader of a surface made as another description: an image of the reader's own description at the same base, kept
    /// for the frame (by what it describes), filled from the surface's plane through a buffer where the texel sizes allow
    /// (again whenever something was written since), else from the arena bytes at the reader's address as a new surface is.
    /// `why`: the refusal it stands in for.
    pub(super) fn side_texture(&mut self, io: &mut Io<'_>, s: &TextureSpec, why: &'static str) -> Result<Surface, &'static str> {
        let t = &s.t;
        let key = SideKey { base: t.base, format: s.format.as_raw(), width: t.width, height: t.height, levels: s.levels, layers: s.layers, volume: s.dim == Dim::D3, depth: s.depth, cube: matches!(s.dim, Dim::Cube | Dim::CubeArray) };
        let epoch = self.stand.epoch;
        // The surface whose memory the reader reads: the image of this base, or the depth image whose stencil plane it is.
        let image_base = self.canon(t.base);
        let src = self.surfaces.get(&image_base).map(|e| (Img::of(e), plane(e.format, image_base != t.base)));
        if !self.stand.side.contains_key(&key) {
            let plan = Plan {
                base: t.base,
                format: s.format,
                width: t.width,
                height: t.height,
                levels: s.levels,
                layers: s.layers,
                cube: key.cube,
                volume: key.volume,
                depth: s.depth,
                made: Made::Texture,
                layout: s.layout.clone(),
                start_hole: None,
                stencil_hole: false,
                view: None,
                dcc_saved: false,
            };
            let (entry, _, names) = self.build(io, &plan, false)?;
            for n in names {
                self.stand.notes.push((n, t.base));
            }
            self.stand.side.insert(key, Side { entry, epoch: u64::MAX, copied: false });
        }
        let dst = self.stand.side.get(&key).map(|sd| (Img::of(&sd.entry), sd.epoch));
        let Some((dst, at)) = dst else { return Err(name::IMAGE_CREATE) };
        if at != epoch {
            let copied = match src {
                Some((o, p)) => self.copy_plane(io, o, p, dst, plane(dst.format, false)),
                None => false,
            };
            if let Some(sd) = self.stand.side.get_mut(&key) {
                sd.epoch = epoch;
                sd.copied = copied;
            }
        }
        let copied = self.stand.side.get(&key).is_some_and(|sd| sd.copied);
        self.stand_note(if copied { "alias_copy" } else { "alias_arena" }, t.base, why);
        let ty = match s.dim {
            Dim::D2 => vk::ImageViewType::TYPE_2D,
            Dim::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
            Dim::Cube => vk::ImageViewType::CUBE,
            Dim::CubeArray => vk::ImageViewType::CUBE_ARRAY,
            Dim::D3 => vk::ImageViewType::TYPE_3D,
        };
        let Some(sd) = self.stand.side.get_mut(&key) else { return Err(name::IMAGE_CREATE) };
        let aspect = sd.entry.aspect;
        let vk_key = ViewKey {
            ty: ty.as_raw(),
            format: s.format.as_raw(),
            aspect: aspect.as_raw(),
            comps: [s.swizzle.r.as_raw(), s.swizzle.g.as_raw(), s.swizzle.b.as_raw(), s.swizzle.a.as_raw()],
            levels: (s.base_level, s.view_levels),
            layers: (s.base_layer, s.view_layers),
            purpose: Purpose::Sampled,
        };
        let view = Self::view_in(&mut sd.entry, vk_key)?;
        let image = sd.entry.image;
        let extent = vk::Extent3D { width: (t.width >> s.base_level).max(1), height: (t.height >> s.base_level).max(1), depth: s.depth };
        Ok(Surface { base: t.base, image, view, format: s.format, extent, aspect, image_aspect: aspect })
    }

    /// One storage view per mip level of the T#, from its base level (the descriptor array a program that selects mip
    /// levels declares: Vulkan `STORAGE_IMAGE` with `count` descriptors), the last view repeated up to `count`.
    pub(super) fn mip_views(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses, count: usize) -> Result<(Surface, Vec<vk::ImageView>), &'static str> {
        if !self.stand.on {
            return Err("image_unresolved");
        }
        let surface = ImageStore::texture_used(self, io, tsharp, true, uses)?;
        let s = self.spec_face(tsharp, ImageUses { store: true, ..uses })?;
        let n = ((s.t.last_level.saturating_sub(s.t.base_level) + 1) as usize).min(count).max(1);
        let ty = match s.dim {
            Dim::D2 => vk::ImageViewType::TYPE_2D,
            Dim::D3 => vk::ImageViewType::TYPE_3D,
            _ => vk::ImageViewType::TYPE_2D_ARRAY,
        };
        let aspect = self.surfaces.get(&s.t.base).map(|e| e.aspect).ok_or(name::IMAGE_CREATE)?;
        let mut views = Vec::with_capacity(count);
        for k in 0..n as u32 {
            let key = ViewKey {
                ty: ty.as_raw(),
                format: s.format.as_raw(),
                aspect: aspect.as_raw(),
                comps: [IDENTITY.r.as_raw(), IDENTITY.g.as_raw(), IDENTITY.b.as_raw(), IDENTITY.a.as_raw()],
                levels: (s.base_level + k, 1),
                layers: (s.base_layer, s.view_layers),
                purpose: Purpose::Storage,
            };
            views.push(self.view(s.t.base, key)?);
        }
        while views.len() < count {
            let last = views[views.len() - 1];
            views.push(last);
        }
        self.stand_note("storage_mip_views", s.t.base, "storage_mips");
        Ok((surface, views))
    }

    /// A new frame: the images readers were given are of the last frame's memory; they are retired with the other images the
    /// recorder still knows.
    pub(super) fn stand_begin_frame(&mut self) {
        for (_, sd) in self.stand.side.drain() {
            self.graveyard.push(sd.entry);
        }
        self.stand.notes.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A T# that is inside the measured resource-level-0 envelope for a plain read and outside it for a store.
    fn level_zero_words() -> [u32; 8] {
        let mut w = LEVEL_ZERO_MEASURED[0];
        w[0] = 0x1000;
        w
    }

    #[test]
    fn stand_ins_are_off_by_default_and_a_strict_refusal_stands() {
        let mut imgs = NativeImages::new();
        let uses = ImageUses { store: true, ..ImageUses::default() };
        let strict = texture_spec_with(&level_zero_words(), false, uses).err();
        assert_eq!(strict, Some(name::TEXTURE_LEVEL_ZERO_OP));
        assert_eq!(imgs.spec_face(&level_zero_words(), uses).err(), strict, "off: the same refusal");
        assert!(imgs.take_stand_ins().is_empty());
    }

    #[test]
    fn with_stand_ins_on_a_level_zero_word_is_taken_at_face_value_and_named() {
        let mut imgs = NativeImages::new();
        imgs.set_run_all(true);
        let uses = ImageUses { store: true, ..ImageUses::default() };
        assert!(imgs.spec_face(&level_zero_words(), uses).is_ok());
        let notes = imgs.take_stand_ins();
        assert_eq!(notes[0].0, "stand_in:level_zero_face_value");
        assert_eq!(notes[1].0, name::TEXTURE_LEVEL_ZERO_OP, "the hole it covers");
        assert!(imgs.take_stand_ins().is_empty(), "drained");
    }

    #[test]
    fn a_plane_copy_needs_equal_texel_sizes() {
        assert_eq!(plane(vk::Format::R32_SFLOAT, false).1, plane(vk::Format::D32_SFLOAT_S8_UINT, false).1);
        assert_eq!(plane(vk::Format::R8_UINT, false).1, plane(vk::Format::D32_SFLOAT_S8_UINT, true).1);
        assert_eq!(plane(vk::Format::BC7_UNORM_BLOCK, false).1, 0);
    }
}
