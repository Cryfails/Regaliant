//! The moves of a multisampled surface's bytes between the guest's layer and its image, by route (`msaaroute`): the one place that records them (fixm6alias4m,
//! ALIAS-12K, 12D and 12F). Every caller (the first contents of a new image, the refill of a partner, the write back of a writer) gives the layers and the
//! guest bytes; the route decides the kernels.
//!
//! - `Route::Colour(Way::Storage)`: the fused kernels on the image's storage view, one dispatch per (layer, sample) (`msaaimg::record_guest`).
//! - `Route::Colour(Way::Attachment)`: the sample-masked pass into the integer view of the layer to write (`msaaattach`), the fetch kernel on the sampled
//!   integer view to read.
//! - `Route::DepthCopy(way)`: an unsigned integer scratch image of the plane's size and the image's extent and sample count, written or read the given way, and
//!   `vkCmdCopyImage` between its colour aspect and the depth aspect of the image (VK_KHR_maintenance8, "bit-wise copy operations"; "the sample count of
//!   srcImage and dstImage must match"). One scratch serves the layers of one call, retired with the frame's other scratch (`DepthMoves::retire_uint`).
//!
//! - `Route::StencilCopy(way)` (fixm6alias5m): the same, with an `R8_UINT` scratch and the stencil aspect of the image (`msaa_store_stencil_layers`; the stencil plane's own guest layout, `PlaneLayout::msaa_layout`).
//!   The refill direction only: the write back of the stencil aspect is `msaa_load_stencil_layers` (fixdwb1), which exports every sample through the engine's own pass (`plane_msaa`, Dir::Export) and not through `vkCmdCopyImage` out of the stencil aspect; `plane_load` serves the depth plane's.
//!
//! Bytes are moved, never converted. Cost per (layer, sample): one dispatch (or one draw) of the plane; a depth plane adds one copy of the layer and one scratch
//! image per call.

use crate::gpu::native_frame::hostlife::vk_lost;
use super::*;
use super::msaaroute::{Move, Route, Way};
use msaaimg::{Dir, Fill, GuestJob, Job};
use crate::gpu::native_frame::issue::seam::graphics_scoped;

/// What one layer of a read needs: where the guest layer's byte 0 is on the device and the layout's words for each (part, sample), part-major.
#[derive(Clone, Debug)]
pub(in crate::gpu::native_frame::images) struct LoadItem {
    pub layer: u32,
    pub dst: u64,
    pub words: Vec<[u32; 28]>,
}

/// The facts of a multisampled surface the moves need, copied out of the entry (so the entry can be borrowed again).
#[derive(Clone, Copy, Debug)]
struct Geo {
    width: u32,
    height: u32,
    frags: u32,
    elem_log2: u32,
    stride: u64,
}

impl Geo {
    fn of(ms: &detile::MsaaLayout) -> Geo {
        Geo { width: ms.width, height: ms.height, frags: ms.frags, elem_log2: ms.elem_log2, stride: msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2) }
    }
}

/// A fill as the kernels take it: fragment planes in the old store kernel's layout, or the layout's words for each sample.
enum Prep {
    Planes { layer: u32, addr: u64 },
    /// `step`: the bytes between the first byte of one sample's words and the next sample's (a plane buffer: the plane stride; the guest layout: 0, the
    /// samples are in the words).
    Words { layer: u32, addr: u64, step: u64, words: Vec<[u32; 28]> },
}

/// The words with which the fused kernels read one fragment plane of `MsaaLayout::detile_slice_into` (rows tight, the plane's first byte at the job's address):
/// a linear layout is the same arithmetic with a block of one element, no pattern masks and no slice word. None for a plane of 4 GiB or more.
pub(in crate::gpu::native_frame::images) fn linear_words(g: &detile::MsaaLayout) -> Option<[u32; 28]> {
    let bytes = u64::from(g.width) * u64::from(g.height) << g.elem_log2;
    if bytes >= 1 << 32 {
        return None;
    }
    let mut w = [0u32; 28];
    w[1] = g.width;
    w[2] = g.height;
    w[5] = g.width;
    w[6] = g.elem_log2 | g.elem_log2 << 24;
    w[7] = bytes.div_ceil(4) as u32;
    w[10] = bytes as u32;
    Some(w)
}

/// The fills as the kernels of `way` take them: the compute kernels move every sample of an element in one invocation (one set of words, `plane_words_all`), the
/// attachment pass one sample a draw (the words of each sample); CPU planes are the old store kernel's, or for the attachment pass a linear layout.
fn prepare(ms: &detile::MsaaLayout, fills: &[Fill], way: Way) -> Result<Vec<Prep>, &'static str> {
    let linear = way == Way::Attachment;
    fills.iter().map(|f| match f.window {
        Some((lo, hi)) if !linear => {
            let words = ms.plane_words_all(f.layer, lo, hi).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            Ok(Prep::Words { layer: f.layer, addr: f.addr, step: 0, words: vec![words] })
        }
        Some((lo, hi)) => {
            let words: Option<Vec<_>> = (0..ms.frags).map(|s| ms.plane_words(s, f.layer, lo, hi)).collect();
            Ok(Prep::Words { layer: f.layer, addr: f.addr, step: 0, words: words.ok_or(name::IMAGE_GPU_WRITTEN_RANGE)? })
        }
        None if linear => {
            let words: Option<Vec<_>> = (0..ms.frags).map(|_| linear_words(ms)).collect();
            Ok(Prep::Words { layer: f.layer, addr: f.addr, step: msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2), words: words.ok_or(name::IMAGE_GPU_WRITTEN_RANGE)? })
        }
        None => Ok(Prep::Planes { layer: f.layer, addr: f.addr }),
    }).collect()
}

/// The key of the unsigned integer view of one layer of the image, as a colour attachment.
fn attach_key(format: vk::Format, layers: u32, layer: u32) -> Result<ViewKey, &'static str> {
    Ok(ViewKey { ty: vk::ImageViewType::TYPE_2D_ARRAY.as_raw(), levels: (0, 1), layers: (layer, 1), purpose: Purpose::Color, ..msaaimg::storage_key(format, layers)? })
}

/// The key of the unsigned integer view of the whole array, as a sampled image.
fn sampled_key(format: vk::Format, layers: u32) -> Result<ViewKey, &'static str> {
    Ok(ViewKey { purpose: Purpose::Sampled, ..msaaimg::storage_key(format, layers)? })
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Writes the `fills` into the multisampled image already held at `base`, by its route (see the module text). The image is moved to the layout the route needs
    /// and the work follows what was recorded before. Cost: the views of the route once, then per layer and sample one dispatch or draw.
    pub(super) fn msaa_store_layers(&mut self, io: &mut Io<'_>, base: u64, fills: &[Fill]) -> Result<(), &'static str> {
        if fills.is_empty() {
            return Ok(());
        }
        let caps = self.transfer_caps();
        let (route, geo, image, aspect, preps) = {
            let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_CREATE)?;
            let ms = e.layout.as_ref().ok().and_then(|l| l.msaa.as_deref()).ok_or(name::IMAGE_MSAA_STORAGE)?;
            let route = msaaroute::route_for(e, caps, Move::ToImage)?;
            let way = match route { Route::Colour(w) | Route::DepthCopy(w) | Route::StencilCopy(w) => w };
            (route, Geo::of(ms), e.image, e.aspect, prepare(ms, fills, way)?)
        };
        match route {
            Route::Colour(way) => {
                let mut e = self.active.surfaces.remove(&base).ok_or(name::IMAGE_CREATE)?;
                let r = self.colour_store(io, &mut e, base, geo, way, &preps);
                self.active.surfaces.insert(base, e);
                r
            }
            Route::DepthCopy(way) => self.plane_store(io, image, aspect, vk::ImageAspectFlags::DEPTH, geo, way, &preps),
            // The stencil plane has its own entry (its own layout and base): `route_for` never gives it.
            Route::StencilCopy(_) => Err(name::IMAGE_MSAA_DEPTH),
        }
    }

    /// Writes the `fills` (the guest bytes of the stencil plane's layers: `MsaaLayout` of the plane, `PlaneLayout::msaa_layout`) into the stencil aspect of the
    /// multisampled depth-stencil image held at `base`, through an `R8_UINT` scratch and `vkCmdCopyImage` (`Route::StencilCopy`). The refusal is the route's
    /// (`msaaroute::stencil_route_for`); a layout the entry does not hold for its stencil plane is `target_stencil_layout_changed`. Cost per layer: one scratch fill
    /// (one dispatch per sample, or one draw) and one copy of the layer; one scratch image per call.
    pub(in crate::gpu::native_frame::images) fn msaa_store_stencil_layers(&mut self, io: &mut Io<'_>, base: u64, fills: &[Fill]) -> Result<(), &'static str> {
        if fills.is_empty() {
            return Ok(());
        }
        let (way, ms, image, aspect) = self.stencil_move_of(base)?;
        let preps = prepare(&ms, fills, way)?;
        self.plane_store(io, image, aspect, vk::ImageAspectFlags::STENCIL, Geo::of(&ms), way, &preps)
    }

    /// The way, the stencil plane's multisample layout, the image and its aspects for a move of the stencil plane of the image at `base`.
    pub(in crate::gpu::native_frame::images) fn stencil_move_of(&self, base: u64) -> Result<(Way, detile::MsaaLayout, vk::Image, vk::ImageAspectFlags), &'static str> {
        let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_CREATE)?;
        let Route::StencilCopy(way) = msaaroute::stencil_route_for(e, self.transfer_caps())? else { return Err(name::IMAGE_MSAA_DEPTH) };
        let ms = e.depth_layout.and_then(|d| d.stencil).and_then(|p| p.msaa_layout()).filter(|m| m.frags == e.samples && m.elem_log2 == 0)
            .ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
        Ok((way, ms, e.image, e.aspect))
    }

    /// The first contents of a multisampled colour image just made (it has no depth route: its contents are not offered).
    pub(in crate::gpu::native_frame::images) fn record_msaa_store(&mut self, io: &mut Io<'_>, e: &mut Entry, base: u64, ms: &detile::MsaaLayout, fills: &[Fill]) -> Result<(), &'static str> {
        let caps = self.transfer_caps();
        let route = msaaroute::route_for(e, caps, Move::ToImage)?;
        let Route::Colour(way) = route else { return Err(name::IMAGE_MSAA_DEPTH) };
        let preps = prepare(ms, fills, way)?;
        self.colour_store(io, e, base, Geo::of(ms), way, &preps)
    }

    fn colour_store(&mut self, io: &mut Io<'_>, e: &mut Entry, base: u64, g: Geo, way: Way, preps: &[Prep]) -> Result<(), &'static str> {
        let uint = msaaimg::storage_key(e.format, e.layers)?;
        match way {
            Way::Storage => {
                let view = Self::view_recorded(e, base, uint, &mut self.contents.ledger.diagnostics)?;
                io.rec.image_use(e.image, e.aspect, Use::Write);
                let (mut planes, mut guest) = (Vec::new(), Vec::new());
                for p in preps {
                    match p {
                        Prep::Planes { layer, addr } => planes.push(Job { view, addr: *addr, width: g.width, height: g.height, frags: g.frags, elem_log2: g.elem_log2, layer: *layer, stride: g.stride }),
                        Prep::Words { layer, addr, step, words } => {
                            for (sample, w) in words.iter().enumerate() {
                                guest.push(GuestJob { view, addr: addr + sample as u64 * step, words: *w, layer: *layer, sample: sample as u32 });
                            }
                        }
                    }
                }
                msaaimg::record(io.rec.cmd(), &planes, false)?;
                msaaimg::record_guest(io.rec.cmd(), &guest, Dir::Store)
            }
            Way::Attachment => {
                let format = vk::Format::from_raw(uint.format);
                let mut jobs = Vec::with_capacity(preps.len());
                for p in preps {
                    let Prep::Words { layer, addr, step, words } = p else { return Err(name::IMAGE_MSAA_STORAGE) };
                    let view = Self::view_recorded(e, base, attach_key(e.format, e.layers, *layer)?, &mut self.contents.ledger.diagnostics)?;
                    jobs.push(msaaattach::AttachJob { view, format, samples: g.frags, width: g.width, height: g.height, addr: *addr, step: *step, words: words.clone() });
                }
                // A render pass needs a graphics pool (VUID-vkCmdBeginRendering-commandBuffer-cmdpool): on a graphics queue as before; on a live compute
                // queue in a graphics side batch, or, where the device offers none, the named refusal (`image_msaa_move_graphics_queue`).
                queue_gate(&*io.rec)?;
                let (image, aspect) = (e.image, e.aspect);
                graphics_scoped(&mut *io.rec, |rec| attach_pass(rec, image, aspect, &jobs))
            }
        }
    }

    /// The scratch of a depth plane's move: an unsigned integer image of the plane's element size, the image's extent and sample count and one layer, made for
    /// `way` (a storage use, or a colour attachment use) and copies. Its one view is an array view of that layer.
    fn msaa_scratch(&mut self, g: Geo, way: Way) -> Result<depth_layout::depth_restore::UintScratch, &'static str> {
        let format = msaaimg::uint_format(1 << g.elem_log2).ok_or(name::IMAGE_MSAA_DEPTH)?;
        let samples = msaaimg::count_flag(g.frags).ok_or(name::IMAGE_MSAA_SAMPLES)?;
        self.depth_bindings.depth_moves.check_scratch_budget(u64::from(g.width) * u64::from(g.height) * u64::from(g.frags) << g.elem_log2)?;
        let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED
            | if way == Way::Storage { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::COLOR_ATTACHMENT };
        let extent = vk::Extent3D { width: g.width, height: g.height, depth: 1 };
        let spec = createinfo::CreateSpec {
            flags: vk::ImageCreateFlags::empty(), image_type: vk::ImageType::TYPE_2D, format, extent, mip_levels: 1, array_layers: 1, samples,
            tiling: vk::ImageTiling::OPTIMAL, usage, initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
        };
        let (image, _) = self.make_image(&spec, None, &None)?;
        let c = ctx();
        let bytes = self.active.placer.placed_of(&[image])[0].map_or(0, |p| p.size);
        let vi = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(format)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
        match unsafe { c.device.create_image_view(&vi, None).map_err(vk_lost("vkCreateImageView")) } {
            Ok(view) => Ok(depth_layout::depth_restore::UintScratch::of(image, bytes, view, extent)),
            Err(_) => {
                unsafe { bindless::destroy_owned_image(&c.device, image) };
                self.active.placer.release_on(c, image);
                Err(name::IMAGE_CREATE)
            }
        }
    }

    /// The refill of a depth or stencil plane (`plane`: the one aspect copied): per fill the guest bytes into the scratch (the colour image's own ways), then the
    /// scratch's colour aspect copied into the layer of that aspect.
    #[allow(clippy::too_many_arguments)]
    fn plane_store(&mut self, io: &mut Io<'_>, image: vk::Image, aspect: vk::ImageAspectFlags, plane: vk::ImageAspectFlags, g: Geo, way: Way, preps: &[Prep]) -> Result<(), &'static str> {
        // The copy between the scratch and the depth or stencil aspect of a multisample image, and the attachment way's pass, are graphics-only work
        // (VUID-vkCmdCopyImage-commandBuffer-12449, VUID-vkCmdBeginRendering-commandBuffer-cmdpool): the named refusal where a live compute queue's
        // device offers no graphics side batch, before the scratch is made.
        queue_gate(&*io.rec)?;
        let scratch = self.msaa_scratch(g, way)?;
        let result = (|| -> Result<(), &'static str> {
            let format = msaaimg::uint_format(1 << g.elem_log2).ok_or(name::IMAGE_MSAA_DEPTH)?;
            for p in preps {
                let (layer, addr, step, words) = match p {
                    Prep::Words { layer, addr, step, words } => (layer, addr, step, words),
                    // The staged planes of a CPU-held cell: the plane store kernel into the scratch's one layer, then the copy.
                    Prep::Planes { layer, addr } if way == Way::Storage => {
                        io.rec.image_use(scratch.image, vk::ImageAspectFlags::COLOR, Use::Write);
                        let job = Job { view: scratch.view(), addr: *addr, width: g.width, height: g.height, frags: g.frags, elem_log2: g.elem_log2, layer: 0, stride: g.stride };
                        msaaimg::record(io.rec.cmd(), &[job], false)?;
                        graphics_scoped(&mut *io.rec, |rec| copy_layer(rec, scratch.image, image, aspect, plane, *layer, (g.width, g.height), true))?;
                        continue;
                    }
                    Prep::Planes { .. } => return Err(name::IMAGE_MSAA_DEPTH),
                };
                match way {
                    Way::Storage => {
                        io.rec.image_use(scratch.image, vk::ImageAspectFlags::COLOR, Use::Write);
                        let jobs: Vec<GuestJob> = words.iter().enumerate().map(|(s, w)| GuestJob { view: scratch.view(), addr: addr + s as u64 * step, words: *w, layer: 0, sample: s as u32 }).collect();
                        msaaimg::record_guest(io.rec.cmd(), &jobs, Dir::Store)?;
                        graphics_scoped(&mut *io.rec, |rec| copy_layer(rec, scratch.image, image, aspect, plane, *layer, (g.width, g.height), true))?;
                    }
                    Way::Attachment => {
                        // The pass and the copy of the layer share one scope: one graphics side batch on a compute queue.
                        let job = msaaattach::AttachJob { view: scratch.view(), format, samples: g.frags, width: g.width, height: g.height, addr: *addr, step: *step, words: words.clone() };
                        graphics_scoped(&mut *io.rec, |rec| {
                            attach_pass(rec, scratch.image, vk::ImageAspectFlags::COLOR, &[job])?;
                            copy_layer(rec, scratch.image, image, aspect, plane, *layer, (g.width, g.height), true)
                        })?;
                    }
                }
            }
            Ok(())
        })();
        self.depth_bindings.depth_moves.retire_uint(scratch);
        result
    }

    /// The write back of the stencil plane of the multisampled depth-stencil image at `base` (fixdwb1): per layer of `items` every sample of the stencil aspect is
    /// exported into an `R8_UINT` scratch of the image's extent and sample count by the engine's own pass (`plane_msaa::record_pass`: sample-rate draw, else one
    /// sample-masked draw each; the stencil byte is exact through `R8_UINT`), and the fused guest kernel scatters the scratch into the guest layer in place
    /// (`Dir::Fetch`, the words of `PlaneLayout::msaa_layout`: `plane_words_all`). Not `vkCmdCopyImage` out of the stencil aspect: the pass is the route
    /// `plane_msaa::route` offers for the stencil plane (`plane_msaa.rs`, "The stencil copy"). The caller declared the guest ranges written (`buffer_use`) and proved the
    /// route (`stencil_export_refusal`). Cost per layer: one export draw at sample rate (else one per sample) and one fetch dispatch per part; one scratch image per call.
    pub(in crate::gpu::native_frame::images) fn msaa_load_stencil_layers(&mut self, io: &mut Io<'_>, base: u64, items: &[LoadItem]) -> Result<(), &'static str> {
        if items.is_empty() {
            return Ok(());
        }
        let offer = self.plane_msaa_offer();
        let (image, aspect, format, samples, width, height, geo) = {
            let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_CREATE)?;
            let ms = e.depth_layout.and_then(|d| d.stencil).and_then(|p| p.msaa_layout()).filter(|m| m.frags == e.samples && m.elem_log2 == 0).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
            (e.image, e.aspect, e.format, e.samples, e.width, e.height, Geo::of(&ms))
        };
        let plane_msaa::Route::Pass { sample_rate, stencil_ref: _ } = plane_msaa::route(offer, plane_msaa::Dir::Export, DsPlane::Stencil, format, vk::Format::R8_UINT, samples)? else {
            return Err(name::IMAGE_MSAA_COPY);
        };
        // One sampled view of the stencil aspect of each layer, through the entry's view cache (as `planes.rs::pass_views`).
        let sources: Result<Vec<vk::ImageView>, &'static str> = {
            let mut e = self.active.surfaces.remove(&base).ok_or(name::IMAGE_CREATE)?;
            let views = items.iter().map(|it| {
                let key = ViewKey {
                    ty: vk::ImageViewType::TYPE_2D.as_raw(), format: format.as_raw(), aspect: vk::ImageAspectFlags::STENCIL.as_raw(), comps: [0; 4],
                    levels: (0, 1), layers: (it.layer, 1), purpose: Purpose::Sampled, min_lod: 0, slices: (0, 0),
                };
                Self::view_recorded(&mut e, base, key, &mut self.contents.ledger.diagnostics)
            }).collect();
            self.active.surfaces.insert(base, e);
            views
        };
        let sources = sources?;
        let scratch = self.msaa_scratch(geo, Way::Attachment)?;
        let result = (|| -> Result<(), &'static str> {
            for (it, source) in items.iter().zip(sources) {
                plane_msaa::record_pass(io.rec, &plane_msaa::Pass {
                    dir: plane_msaa::Dir::Export, plane: DsPlane::Stencil,
                    depth: plane_msaa::Side { image, aspect, width, height, layers: 1 },
                    colour: plane_msaa::Side { image: scratch.image, aspect: vk::ImageAspectFlags::COLOR, width, height, layers: 1 },
                    depth_format: format, colour_format: vk::Format::R8_UINT, samples, sample_rate, stencil_ref: false, float32_exact: offer.float32_exact,
                    src_views: &[source], dst_views: &[scratch.view()], pattern: None,
                })?;
                io.rec.image_use(scratch.image, vk::ImageAspectFlags::COLOR, Use::Write);
                let jobs: Vec<GuestJob> = it.words.iter().enumerate()
                    .map(|(i, w)| GuestJob { view: scratch.view(), addr: it.dst, words: *w, layer: 0, sample: i as u32 % geo.frags }).collect();
                msaaimg::record_guest(io.rec.cmd(), &jobs, Dir::Fetch)?;
            }
            Ok(())
        })();
        self.depth_bindings.depth_moves.retire_uint(scratch);
        result
    }

    /// Reads the samples of `items` out of the multisampled image at `base` into the guest layers (`item.dst`), by its route. The caller declared the guest ranges
    /// written (`buffer_use`). Cost: per layer and sample one dispatch; a depth plane adds one copy of the layer.
    pub(in crate::gpu::native_frame::images) fn msaa_load_layers(&mut self, io: &mut Io<'_>, base: u64, items: &[LoadItem]) -> Result<(), &'static str> {
        if items.is_empty() {
            return Ok(());
        }
        let caps = self.transfer_caps();
        let (route, geo, image, aspect) = {
            let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_CREATE)?;
            let ms = e.layout.as_ref().ok().and_then(|l| l.msaa.as_deref()).ok_or(name::IMAGE_MSAA_STORAGE)?;
            (msaaroute::route_for(e, caps, Move::ToGuest)?, Geo::of(ms), e.image, e.aspect)
        };
        let jobs_of = |view: vk::ImageView, layer_of: &dyn Fn(u32) -> u32| -> Vec<GuestJob> {
            items.iter().flat_map(|it| it.words.iter().enumerate().map(move |(i, w)| (it, i, w)))
                .map(|(it, i, w)| GuestJob { view, addr: it.dst, words: *w, layer: layer_of(it.layer), sample: i as u32 % geo.frags }).collect()
        };
        match route {
            Route::Colour(way) => {
                let mut e = self.active.surfaces.remove(&base).ok_or(name::IMAGE_CREATE)?;
                let key = if way == Way::Storage { msaaimg::storage_key(e.format, e.layers) } else { sampled_key(e.format, e.layers) };
                let view = key.and_then(|k| Self::view_recorded(&mut e, base, k, &mut self.contents.ledger.diagnostics));
                self.active.surfaces.insert(base, e);
                let view = view?;
                // A multisampled image is read by a kernel binding it in `GENERAL` (a storage image, or a sampled image of the attachment route).
                io.rec.image_use(image, aspect, Use::Write);
                msaaimg::record_guest(io.rec.cmd(), &jobs_of(view, &|l| l), if way == Way::Storage { Dir::Load } else { Dir::Fetch })
            }
            Route::DepthCopy(way) => self.plane_load(io, image, aspect, vk::ImageAspectFlags::DEPTH, geo, way, items),
            // The stencil plane has its own entry: `route_for` never gives it.
            Route::StencilCopy(_) => Err(name::IMAGE_MSAA_DEPTH),
        }
    }

    /// The write back of a depth or stencil plane (`plane`: the aspect copied out): per layer the aspect copied into the scratch's colour aspect, then the
    /// scratch read into the guest layer the colour image's own way.
    #[allow(clippy::too_many_arguments)]
    fn plane_load(&mut self, io: &mut Io<'_>, image: vk::Image, aspect: vk::ImageAspectFlags, plane: vk::ImageAspectFlags, geo: Geo, way: Way, items: &[LoadItem]) -> Result<(), &'static str> {
        // Multisample plane copies use a graphics pool (VUID-vkCmdCopyImage-commandBuffer-12449).
        queue_gate(&*io.rec)?;
        let scratch = self.msaa_scratch(geo, way)?;
        let result = (|| -> Result<(), &'static str> {
            for it in items {
                graphics_scoped(&mut *io.rec, |rec| copy_layer(rec, scratch.image, image, aspect, plane, it.layer, (geo.width, geo.height), false))?;
                io.rec.image_use(scratch.image, vk::ImageAspectFlags::COLOR, Use::Write);
                let jobs: Vec<GuestJob> = it.words.iter().enumerate()
                    .map(|(i, w)| GuestJob { view: scratch.view(), addr: it.dst, words: *w, layer: 0, sample: i as u32 % geo.frags }).collect();
                msaaimg::record_guest(io.rec.cmd(), &jobs, if way == Way::Storage { Dir::Load } else { Dir::Fetch })?;
            }
            Ok(())
        })();
        self.depth_bindings.depth_moves.retire_uint(scratch);
        result
    }
}

/// Whether the graphics-only work of a multisample move (the attachment way's render pass, the depth plane's copy) can be recorded now or in a graphics side
/// batch (`Recorder::graphics_work_offered`: a graphics queue, a replay, or a live compute queue on a device that offers side batches); else the named
/// refusal `image_msaa_move_graphics_queue`, before anything of the move is recorded. Cost: one trait call.
pub(in crate::gpu::native_frame::images) fn queue_gate(rec: &dyn Recorder) -> Result<(), &'static str> {
    if rec.graphics_work_offered() { Ok(()) } else { Err(name::IMAGE_MSAA_MOVE_QUEUE) }
}

/// The sample-masked attachment pass of `jobs` on `image`, recorded inside a `graphics_scoped` scope: `graphics_work` opens the graphics side batch of a
/// live compute queue before the image is used (nothing of the pass was recorded before it). Vulkan: a render pass needs a pool that supports
/// VK_QUEUE_GRAPHICS_BIT (VUID-vkCmdBeginRendering-commandBuffer-cmdpool). A graphics queue and a replay recorder: the same calls as before, in the same order.
pub(in crate::gpu::native_frame::images) fn attach_pass(rec: &mut dyn Recorder, image: vk::Image, aspect: vk::ImageAspectFlags, jobs: &[msaaattach::AttachJob]) -> Result<(), &'static str> {
    if !rec.graphics_work() {
        return Err(rec.failed().unwrap_or(name::IMAGE_MSAA_MOVE_QUEUE));
    }
    rec.image_use(image, aspect, Use::Color);
    let cmd = rec.graphics_utility_cmd();
    if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
        return Err(why);
    }
    msaaattach::record_store(cmd, jobs)
}

/// `vkCmdCopyImage` of one layer between the scratch's colour aspect (layer 0) and the aspect `plane` (DEPTH or STENCIL, one bit) of `image`: scratch to the plane when
/// `to_plane`, else the plane to the scratch. Vulkan Formats, "Compatible Formats for Depth-Stencil to/from Color Copies": with VK_KHR_maintenance8 a 16-bit depth aspect is
/// copied bitwise with R16_UINT, a 32-bit one with R32_UINT and an 8-bit stencil aspect with R8_UINT; the images have the same sample count
/// (VUID-vkCmdCopyImage-srcImage-00136), and the depth-stencil side names one aspect (VUID-vkCmdCopyImage-srcSubresource-10214, -10215).
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_frame::images) fn copy_layer(rec: &mut dyn Recorder, scratch: vk::Image, image: vk::Image, aspect: vk::ImageAspectFlags, plane: vk::ImageAspectFlags, layer: u32, (width, height): (u32, u32), to_plane: bool) -> Result<(), &'static str> {
    let colour = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
    let plane_layers = vk::ImageSubresourceLayers::default().aspect_mask(plane).base_array_layer(layer).layer_count(1);
    let (src, dst) = if to_plane { ((scratch, vk::ImageAspectFlags::COLOR, colour), (image, aspect, plane_layers)) } else { ((image, aspect, plane_layers), (scratch, vk::ImageAspectFlags::COLOR, colour)) };
    // The copy touches a multisample depth or stencil aspect: a pool that supports GRAPHICS (VUID-vkCmdCopyImage-commandBuffer-12449). The caller's scope opens the
    // graphics side batch of a live compute queue here, before either image is used.
    if !rec.graphics_work() {
        return Err(rec.failed().unwrap_or(name::IMAGE_MSAA_MOVE_QUEUE));
    }
    rec.image_use(src.0, src.1, Use::TransferSrc);
    rec.image_use(dst.0, dst.1, Use::TransferDst);
    let cmd = rec.cmd();
    if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
        return Err(why);
    }
    let region = vk::ImageCopy::default().src_subresource(src.2).dst_subresource(dst.2).extent(vk::Extent3D { width, height, depth: 1 });
    unsafe { ctx().device.cmd_copy_image(cmd, src.0, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst.0, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::detile::{MsaaLayout, SurfaceDesc};

    /// Each way is given the words its kernel reads: the compute kernels one set a window fill (every sample of an element in one invocation), the attachment pass
    /// one set a sample, the staged planes of a CPU-held cell as the old plane kernel's fill or, for the attachment pass, a linear layout one plane stride apart.
    #[test]
    fn each_way_takes_the_words_its_kernel_reads() {
        for frags in [2u32, 4, 8] {
            let d = SurfaceDesc { sw_mode: 27, format: 64, width: 133, height: 71, levels: 1, slices: 2, linear_pitch: None };
            let l = MsaaLayout::for_game(&d, frags).unwrap();
            let fills = [Fill::guest(1, 0x4000, 16, 9000), Fill::planes(0, 0x8000)];
            let p = prepare(&l, &fills, Way::Storage).unwrap();
            match (&p[0], &p[1]) {
                (Prep::Words { layer: 1, addr: 0x4000, step: 0, words }, Prep::Planes { layer: 0, addr: 0x8000 }) => {
                    assert_eq!(words, &vec![l.plane_words_all(1, 16, 9000).unwrap()]);
                }
                _ => panic!("storage way, {frags} samples"),
            }
            let p = prepare(&l, &fills, Way::Attachment).unwrap();
            match (&p[0], &p[1]) {
                (Prep::Words { step: 0, words: a, layer: 1, addr: 0x4000 }, Prep::Words { step, words: b, layer: 0, addr: 0x8000 }) => {
                    assert_eq!(a.len(), frags as usize);
                    for (s, w) in a.iter().enumerate() {
                        assert_eq!(*w, l.plane_words(s as u32, 1, 16, 9000).unwrap(), "sample {s}");
                    }
                    assert_eq!((b.len(), *step), (frags as usize, msaaimg::plane_stride(133, 71, l.elem_log2)));
                    assert!(b.iter().all(|w| *w == linear_words(&l).unwrap()));
                }
                _ => panic!("attachment way, {frags} samples"),
            }
            // A window past the layer has no words: the named refusal on either way, nothing recorded.
            for way in [Way::Storage, Way::Attachment] {
                assert_eq!(prepare(&l, &[Fill::guest(0, 0, 0, l.slice_size + 1)], way).err(), Some(name::IMAGE_GPU_WRITTEN_RANGE), "{way:?}");
            }
        }
    }
}
