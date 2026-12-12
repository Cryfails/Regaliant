//! `--run-all` test stand-ins of the image store (replay test side only).
//!
//! The strict store refuses a fetch for what a surface was made as (another format, size or tiling than the reader's), for a
//! T# word it does not prove (resource level 0 outside the measured envelope, unread bits), for a plane a buffer write
//! covered, or for a binding kind it does not bind. Under `--run-all` the replay wants every command to run, so that the
//! next break shows. Each place that refuses checks `self.stand.on` (set only by `ImageStore::set_run_all`, which only the
//! replay's `Session::with_diagnostics` calls) and makes a stand-in instead. A stand-in names itself (`stand_in:<name>`) and the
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

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::issue::seam::UnrunBook;
use crate::gpu::native_frame::issue::taint::STAND_IN;

/// The plane a draw samples and writes cannot be copied (the copy goes through a buffer, which needs the same texel size on both sides).
pub const PLANE_COPY_UNAVAILABLE: &str = "texture_is_target:depth_written:plane_copy_unavailable";
/// Census count, never a refusal: the plane copies a draw sampled instead of the plane it also writes (`pre_draw_copy`), one per copy made.
pub const PREDRAW_COPY: &str = "texture_is_target:predraw_copy";

/// The commands a read of `addr` that a refused or tainted writer owes comes from: the stand-in note of such a read
/// (`note_owed_read`: `stand_in:<what>_owed` and the `read_before_write` beside it) carries the roots of the surface at `addr`
/// (`UnrunBook::image_taint_roots`, every command that wrote it tainted or refused) and of the byte there (`UnrunBook::roots`).
/// Every other note has none. Cost: two book lookups per owed note; nothing for any other note.
pub(in crate::gpu::native_frame) fn owed_note_roots(unrun: &UnrunBook<'_>, kind: &str, addr: u64) -> Vec<u64> {
    let owed = kind == hole::READ_BEFORE_WRITE || kind.strip_prefix(STAND_IN).is_some_and(|what| what.ends_with("_owed"));
    if !owed {
        return Vec::new();
    }
    let mut roots = unrun.image_taint_roots(addr).unwrap_or_default();
    roots.extend(unrun.roots(GuestRange { base: addr, len: 1 }));
    roots.sort_unstable();
    roots.dedup();
    roots
}

/// `--run-all`: the image store's stand-in notes of the command being decided become its taint reasons, in the order the store made
/// them (the draw's and the dispatch's one rule). An owed read carries its writers' roots (`owed_note_roots`), so a command that reads
/// what a tainted writer owes is tainted by that writer.
pub(in crate::gpu::native_frame) fn note_stand_ins(unrun: &mut UnrunBook<'_>, notes: Vec<(String, u64)>) {
    for (kind, addr) in notes {
        let roots = owed_note_roots(unrun, &kind, addr);
        unrun.taint_note(&kind, addr, &roots);
    }
}

/// The state of the stand-ins: off unless `--run-all`.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct State {
    pub on: bool,
    /// (kind, address): `stand_in:<name>` and the hole it covers, drained by the consumer after each command.
    pub notes: Vec<(String, u64)>,
    /// A counter that grows with every recorded or noted write: a side image copied at an earlier value is stale.
    pub epoch: u64,
    pub side: HashMap<SideKey, Side>,
    /// The frame's census count of the pre-draw plane copies a draw sampled (`pre_draw_copy`, row `texture_is_target:predraw_copy`): kept only
    /// when the census tool asked, from zero each frame (`begin_frame`).
    pub predraw: u64,
    /// Reads of bytes a refused or tainted writer owes that a `&self` check let through (`owe_read`): noted as stand-ins with the other
    /// notes when the consumer drains them (`flush_owed`).
    pub owed: std::cell::RefCell<Vec<(&'static str, u64)>>,
}

/// A reader's own image of a surface: what the reader describes, at the surface's base.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::gpu::native_frame::images) struct SideKey {
    base: u64,
    format: i32,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    volume: bool,
    depth: u32,
    cube: bool,
    proven_source: Option<vk::Image>,
    plane_swizzle: Option<u32>,
}

pub(in crate::gpu::native_frame::images) struct Side {
    pub entry: Entry,
    /// The epoch it was last filled at (`u64::MAX`: never copied).
    epoch: u64,
    copied: bool,
}

/// What a copy needs of an image.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) struct Img {
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    format: vk::Format,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    samples: u32,
}

impl Img {
    fn of(e: &Entry) -> Img {
        Img { image: e.image, aspect: e.aspect, format: e.format, width: e.width, height: e.height, levels: e.levels, layers: e.layers, samples: e.samples }
    }
}

/// The plane a copy reads or writes in `format` and the bytes of one of its texels: the colour of a colour format, the depth
/// or the stencil of a depth format. 0 bytes: no plane this copy can reinterpret (compressed formats, 24-bit depth).
fn plane(format: vk::Format, stencil: bool) -> (vk::ImageAspectFlags, u32) {
    use vk::ImageAspectFlags as A;
    let aspects = vkformat::image_aspects(format);
    let aspect = if stencil || aspects == A::STENCIL {
        A::STENCIL
    } else if aspects.contains(A::DEPTH) {
        A::DEPTH
    } else {
        A::COLOR
    };
    let bytes = match aspect {
        A::DEPTH => depth_aspect_texel(format),
        A::COLOR => format_table::color(format).filter(|f| !f.compressed()).map(|f| f.block.bytes),
        _ => format_table::aspect_bytes(format, aspect),
    };
    (aspect, bytes.unwrap_or(0))
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A stand-in was made: `stand_in:<name>` and the hole it covers, both about `addr`.
    pub(in crate::gpu::native_frame::images) fn stand_note(&mut self, name: &str, addr: u64, hole: &str) {
        self.push_stand_note(format!("stand_in:{name}"), addr);
        self.push_stand_note(hole.to_string(), addr);
    }

    /// `--run-all`, owner G271: a read of bytes a refused or tainted writer owes (`read_before_write`) is a taint, never a refusal. The
    /// stand-in names itself (`stand_in:<what>`) beside the hole it covers; the consumer notes both as taint reasons of its command
    /// with the roots of the surface's writers (`take_stand_ins`). A rule for any tainted writer and any image kind: strict and live
    /// never reach it (`stand.on` is set by the replay's run-all only).
    pub(in crate::gpu::native_frame::images) fn note_owed_read(&mut self, what: &str, addr: u64) {
        self.stand_note(what, addr, hole::READ_BEFORE_WRITE);
    }

    /// A view of levels nothing filled (`view_levels_check`: `texture_view_unfilled`, or `read_before_write` when a refused or
    /// skipped writer owes a level). Strict refuses by `refusal`. `--run-all`: the view reads the hole pattern the levels hold, and the
    /// command is tainted by the refusal's name (owner G271). Any image kind: the check names levels, not a format.
    pub(in crate::gpu::native_frame::images) fn unfilled_view_or_taint(&mut self, base: u64, refusal: &'static str) -> Result<(), &'static str> {
        if !self.stand.on {
            return Err(refusal);
        }
        self.stand_note("view_unfilled_pattern", base, refusal);
        Ok(())
    }

    /// [`Self::note_owed_read`] from a check that only holds `&self`: kept until `flush_owed`. Cost: one push per owed read.
    pub(in crate::gpu::native_frame::images) fn owe_read(&self, what: &'static str, addr: u64) {
        self.stand.owed.borrow_mut().push((what, addr));
    }

    /// The owed reads `owe_read` kept become stand-in notes (the consumer's `take_stand_ins` calls it first).
    pub(in crate::gpu::native_frame::images) fn flush_owed(&mut self) {
        let owed = std::mem::take(&mut *self.stand.owed.borrow_mut());
        for (what, addr) in owed {
            self.note_owed_read(what, addr);
        }
    }

    fn push_stand_note(&mut self, kind: String, addr: u64) {
        if D::ENABLED {
            self.contents.ledger.diagnostics.record(|out| out.taints.push(kind.clone()));
        }
        self.stand.notes.push((kind, addr));
    }

    /// The T# spec of a fetch. A T# word the strict decode refuses as not proven (a bit the decode does not read, a mip range
    /// past the resource's chain) is, with the stand-ins on, taken at face value: the decode's own fields. Every other refusal
    /// (a type, format or mip range the decode cannot lay out) stands.
    pub(in crate::gpu::native_frame::images) fn spec_face(&mut self, tsharp: &[u32; 8], uses: ImageUses, write: bool) -> Result<TextureSpec, &'static str> {
        let lax = self.texture_decode.lax_unread;
        let stand_in = self.stand.on;
        let strict = if D::WHAT_IF && !lax && let Some(replay) = self.contents.ledger.diagnostics.range_replay()
            && let Some(input) = replay.texture.take()
        {
            let keep = std::cell::Cell::new(true);
            replay.batch.while_proved(|batch| {
                let mut evaluation = crate::gpu::native_frame::issue::allwhy::what_if::wifrange::command_evaluation(batch, input);
                let result = tsharp::texture_spec_evaluated(tsharp, false, false, write, uses,
                    vkformat::resolve, &mut evaluation);
                keep.set(!(stand_in && matches!(result, Err(name::TEXTURE_WORDS | name::TEXTURE_MIPS))));
                result
            }, || keep.get())
        } else {
            texture_spec_view(tsharp, lax, uses, write)
        };
        let Err(n) = strict else { return strict };
        if !self.stand.on || !(n == name::TEXTURE_WORDS || n == name::TEXTURE_MIPS) {
            return Err(n);
        }
        let (mut s, mut notes) = match texture_spec_view(tsharp, true, uses, write) {
            Ok(s) => (s, Vec::new()),
            // The mip range names levels the resource does not have: the resource is taken to hold every level its size allows and
            // the view is clamped to them (Vulkan needs the view inside the image).
            Err(m) if m == name::TEXTURE_MIPS => {
                let mut s = texture_spec_levels(tsharp, true, true, write, uses)?;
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
        }
        for (what, hole) in notes {
            self.stand_note(what, s.t.base, hole);
        }
        Ok(s)
    }

    /// `--run-all`: a read of a surface the command renders into. The reader gets its own image (`side_texture`), copied from the
    /// plane at the time of the fetch.
    pub(in crate::gpu::native_frame::images) fn copy_for_target_read(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        if !self.stand.on {
            return Err("image_unresolved");
        }
        if uses.degamma {
            return Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT);
        }
        let s = self.spec_face(tsharp, uses, false)?;
        // (Nor a UNORM view of an sRGB format: a skip-degamma use of a copy is refused the same way.)
        if uses.skip && is_srgb_format(s.format) {
            return Err(name::TEXTURE_SKIP_DEGAMMA_NO_VIEW_FORMAT);
        }
        self.side_texture(io, &s, "texture_is_target")
    }

    /// A read of a plane of the depth target the draw also writes (`draw::own_plane`, every such plane): the reader's own image,
    /// copied from the plane now (before the draw's rendering instance begins; the recorder orders the copy before the draw's own use of the
    /// target). The strict decode of the T# (no face-value words), no stand-in note and no taint: the copy is the plane's bytes as the
    /// draw's first fragment finds them, the best evidence of the value a read of the plane has (on the console it races the depth block's
    /// cache and has none; owner G391). A plane the copy cannot hold (the texel sizes differ, so `copy_plane` copied nothing) is refused:
    /// an image made from the arena would not be the plane. One census count (`PREDRAW_COPY`) per copy; the copy is one `vkCmdCopyImageToBuffer`
    /// and one `vkCmdCopyBufferToImage` over the plane's levels and layers, with one barrier between them.
    pub(in crate::gpu::native_frame::images) fn pre_draw_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        // (A copy has no sRGB view: a force-degamma use of it is refused, `texture_force_degamma_no_view_format`.)
        if uses.degamma {
            return Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT);
        }
        let s = texture_spec_view(tsharp, self.texture_decode.lax_unread, uses, false)?;
        if uses.skip && is_srgb_format(s.format) {
            return Err(name::TEXTURE_SKIP_DEGAMMA_NO_VIEW_FORMAT);
        }
        let (surface, copied) = self.side_image(io, &s, true)?;
        if !copied {
            return Err(PLANE_COPY_UNAVAILABLE);
        }
        if self.census_on() {
            self.stand.predraw += 1;
        }
        Ok(surface)
    }

    /// Copies one plane of `src` over one plane of `dst` through a buffer (Vulkan spec, `vkCmdCopyImageToBuffer` and
    /// `vkCmdCopyBufferToImage`: the texels are written to the buffer in the source plane's format and read from it in the
    /// destination's, so the planes need the same texel size). Levels and layers both hold, over the part of each level
    /// both have. False: nothing was copied (the texel sizes differ, or no plane can be copied).
    fn copy_plane(&mut self, io: &mut Io<'_>, src: Img, src_plane: (vk::ImageAspectFlags, u32), dst: Img, dst_plane: (vk::ImageAspectFlags, u32)) -> bool {
        depthcopy::scoped(io, |io| Ok(self.copy_plane_in(io, src, src_plane, dst, dst_plane))).unwrap_or(false)
    }

    fn copy_plane_in(&mut self, io: &mut Io<'_>, src: Img, src_plane: (vk::ImageAspectFlags, u32), dst: Img, dst_plane: (vk::ImageAspectFlags, u32)) -> bool {
        let bytes = u64::from(src_plane.1);
        // A multisampled image takes no buffer copy (Vulkan: `vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage` need a one-sample image).
        if bytes == 0 || src_plane.1 != dst_plane.1 || src.samples > 1 || dst.samples > 1 {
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
        // A depth or stencil plane's buffer copy is graphics-only work (VUID-vkCmdCopyBufferToImage-commandBuffer-07739, VUID-vkCmdCopyImageToBuffer-commandBuffer-10216):
        // where a live compute queue's device offers no side batch nothing is copied (the caller's named arena fallback).
        let plane_copy = depthcopy::is_plane(src_plane.0) || depthcopy::is_plane(dst_plane.0);
        if plane_copy && depthcopy::gate(&*io.rec).is_err() {
            return false;
        }
        let c = self.device();
        let Ok(buffer) = self.scratch_for(io, at) else { return false };
        if plane_copy && depthcopy::open(&mut *io.rec).is_err() {
            return false;
        }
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
    pub(in crate::gpu::native_frame::images) fn stand_replaced(&mut self, io: &mut Io<'_>, old: Entry, base: u64, what: &str) {
        let new = self.active.surfaces.get(&base).map(Img::of);
        let copied = match new {
            Some(n) => {
                let o = Img::of(&old);
                self.copy_plane(io, o, plane(o.format, false), n, plane(n.format, false))
            }
            None => false,
        };
        self.bury(old);
        self.contents.grown += 1;
        self.stand_note(&format!("{what}_{}", if copied { "copy" } else { "arena" }), base, name::SURFACE_ALIAS);
    }

    /// The 8-bit image a read made of a depth image's stencil plane memory was taken out: its bytes go to the depth image's
    /// stencil plane (one byte a texel on both sides).
    pub(in crate::gpu::native_frame::images) fn stand_stencil_plane(&mut self, io: &mut Io<'_>, old: Entry, depth_base: u64, stencil_base: u64) {
        let new = self.active.surfaces.get(&depth_base).map(Img::of);
        let copied = match new {
            Some(n) => {
                let o = Img::of(&old);
                self.copy_plane(io, o, plane(o.format, false), n, plane(n.format, true))
            }
            None => false,
        };
        self.bury(old);
        self.contents.grown += 1;
        self.stand_note(&format!("stencil_plane_{}", if copied { "copy" } else { "arena" }), stencil_base, name::SURFACE_ALIAS);
    }

    /// A reader of a surface made as another description: an image of the reader's own description at the same base, kept
    /// for the frame (by what it describes), filled from the surface's plane through a buffer where the texel sizes allow
    /// (again whenever something was written since), else from the arena bytes at the reader's address as a new surface is.
    /// `why`: the refusal it stands in for.
    pub(in crate::gpu::native_frame::images) fn side_texture(&mut self, io: &mut Io<'_>, s: &TextureSpec, why: &'static str) -> Result<Surface, &'static str> {
        let (surface, copied) = self.side_image(io, s, false)?;
        self.stand_note(if copied { "alias_copy" } else { "alias_arena" }, s.t.base, why);
        Ok(surface)
    }

    /// The proof of a strict plane copy's source. `--run-all` (`stand.on`), owner G271: bytes a refused or tainted writer owes
    /// (`read_before_write`: the plane's texels or HTILE, or a level the ledger names) are no refusal; the copy reads the plane as
    /// the image holds it and the read is a taint (`owe_read`, `pre_draw_copy_owed`) once every other check has passed. Strict and live
    /// (`stand.on` unset) get the same refusals as before. Cost: the checks it already made; one push per owed read.
    pub(in crate::gpu::native_frame::images) fn preflight_side_plane(&self, arena: &dyn Arena, s: &TextureSpec) -> Result<(Img, (vk::ImageAspectFlags, u32)), &'static str> {
        let owner = self.canon(s.t.base);
        let e = self.active.surfaces.get(&owner).ok_or(PLANE_COPY_UNAVAILABLE)?;
        let which = if owner == s.t.base { DsPlane::Depth } else { DsPlane::Stencil };
        if e.samples != 1 {
            return Err(name::IMAGE_MSAA_COPY);
        }
        let owed_ok = self.stand.on;
        let mut owed = false;
        if which == DsPlane::Depth {
            owed |= self.check_sampled_depth_owed(e, s, owed_ok)?;
        } else {
            e.check_texture_plane(which, s, false)?;
        }
        // The copy uses the source aspect's packed format (Vulkan Copy
        // Commands, Depth/Stencil Aspect Copy), over the complete destination.
        let levels = (0, s.levels);
        let layers = (0, s.layers);
        let backing = e.checked_plane(which, e.image, levels, layers)?;
        if which == DsPlane::Depth && e.native_only_depth_read(s, false)
            && ((s.base_level, s.view_levels) != levels || (s.base_layer, s.view_layers) != layers)
        {
            let range = backing.check(which, backing, levels, layers)?;
            owed |= self.held_depth_texels(e, owner, range, levels, layers, owed_ok)?;
        }
        if which == DsPlane::Stencil {
            e.check_stencil_read(arena, e.image, (0, s.levels), (0, s.layers))?;
        } else if e.depth_layout.is_some_and(|d| arena.gpu_written(d.depth.range())) {
            return Err(name::IMAGE_PLANE_BUFFER_WRITE);
        }
        match self.contents.ledger.unproven_of(owner, s.t.base, 0, s.levels - 1, (0, s.layers), e.holes_for_plane(which, (0, s.layers)), e.incomplete) {
            Some((hole::READ_BEFORE_WRITE, _)) if owed_ok => owed = true,
            Some((why, _)) => return Err(why),
            None => {}
        }
        let src_plane = plane(e.format, which == DsPlane::Stencil);
        if src_plane.1 == 0 || src_plane.1 != plane(s.format, false).1 {
            return Err(PLANE_COPY_UNAVAILABLE);
        }
        if owed {
            self.owe_read("pre_draw_copy_owed", s.t.base);
        }
        Ok((Img::of(e), src_plane))
    }

    /// The image `side_texture` hands out and whether it holds a copy of the surface's plane (else the arena's bytes), with no note.
    fn side_image(&mut self, io: &mut Io<'_>, s: &TextureSpec, strict: bool) -> Result<(Surface, bool), &'static str> {
        if s.samples > 1 {
            return Err(name::IMAGE_MSAA_COPY);
        }
        let t = &s.t;
        let image_base = self.canon(t.base);
        let strict_source = strict.then(|| self.preflight_side_plane(io.arena, s)).transpose()?;
        let key = SideKey {
            base: t.base, format: s.format.as_raw(), width: t.width, height: t.height, levels: s.levels,
            layers: s.layers, volume: s.dim == Dim::D3, depth: s.depth, cube: matches!(s.dim, Dim::Cube | Dim::CubeArray),
            proven_source: strict_source.map(|s| s.0.image), plane_swizzle: strict_source.map(|_| t.sw_mode),
        };
        let epoch = self.stand.epoch;
        let src = strict_source.or_else(|| self.active.surfaces.get(&image_base).map(|e| (Img::of(e), plane(e.format, image_base != t.base))));
        if src.is_some_and(|(image, _)| image.samples > 1) {
            // This path copies a rectangular plane through a buffer. Neither Vulkan buffer-copy
            // command accepts multisampled images, and a partial plane has no replacement history.
            return Err(name::IMAGE_MSAA_COPY);
        }
        if !self.stand.side.contains_key(&key) {
            let plan = Plan {
                base: t.base,
                format: s.format,
                width: t.width,
                height: t.height,
                levels: s.levels,
                layers: s.layers,
                sw_mode: t.sw_mode,
                cube: key.cube,
                volume: key.volume,
                depth: s.depth,
                made: Made::Texture,
                layout: s.layout.clone(),
                slice_extent: slice_extent(&s.layout, &s.desc),
                start_hole: None,
                stencil_hole: false,
                depth_layout: None,
                stencil_plane: None,
                view: None,
                dcc_saved: false,
                dcc_clear: None,
                // The checked copy supplies every subresource of this image.
                skip_layers: if strict { s.layers } else { 0 },
                samples: s.samples,
                locations: false,
            };
            let (entry, _, names, _) = self.build(io, &plan, false)?;
            for n in names {
                self.push_stand_note(n, t.base);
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
        let ty = match s.dim {
            Dim::D2 | Dim::D2Msaa => vk::ImageViewType::TYPE_2D,
            Dim::D2MsaaArray => vk::ImageViewType::TYPE_2D_ARRAY,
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
            min_lod: 0, slices: (0, 0),
            purpose: Purpose::Sampled,
        };
        let view = Self::view_in(&mut sd.entry, t.base, vk_key)?;
        let image = sd.entry.image;
        let extent = vk::Extent3D { width: (t.width >> s.base_level).max(1), height: (t.height >> s.base_level).max(1), depth: s.depth };
        Ok((Surface { base: t.base, image, view, format: s.format, extent, aspect, image_aspect: aspect }, copied))
    }

    /// A new frame: the images readers were given are of the last frame's memory; they are retired with the other images the
    /// recorder still knows.
    pub(in crate::gpu::native_frame::images) fn stand_begin_frame(&mut self) {
        let side: Vec<Side> = self.stand.side.drain().map(|(_, sd)| sd).collect();
        for sd in side {
            self.bury(sd.entry);
        }
        self.stand.notes.clear();
        self.stand.owed.borrow_mut().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plane_copy_needs_equal_texel_sizes() {
        assert_eq!(plane(vk::Format::R32_SFLOAT, false).1, plane(vk::Format::D32_SFLOAT_S8_UINT, false).1);
        assert_eq!(plane(vk::Format::R8_UINT, false).1, plane(vk::Format::D32_SFLOAT_S8_UINT, true).1);
        assert_eq!(plane(vk::Format::BC7_UNORM_BLOCK, false).1, 0);
    }
}
