//! Unit N20-DC3 (fixlist L13d): the image a dispatch reads where Vulkan has no view of the T#'s own image in the type or class the stored program declares.
//!
//! Two forms ask for it (`ViewForm::Shadow`, `ViewForm::Class`, carried by `ImageUses::form`; `compute::volume_shadow_needed` and `compute::class_route` decide them):
//!
//! * `Shadow(dim)`: a volume (3D T#) the program reads as 2D or as a 2D array. Vulkan forbids a 2D array view of a 3D image in any descriptor
//!   (VUID-VkDescriptorImageInfo-imageView-06712), and a 2D view needs the device's `sampler2DViewOf3D` and a single level. The PC way is the engine's own image of the
//!   declared type: a 2D image with one array layer for each slice, filled by `vkCmdCopyImage` from the volume (VK_KHR_maintenance1, Vulkan 1.1: "if either image is of type
//!   VK_IMAGE_TYPE_3D, the layerCount of the 2D side is the depth of the region and the 3D side's is 1"). The copy is recorded when the volume's write version changed
//!   since the last copy (the version is the image handle and the ledger's latest write stamp of the base), in queue order, before the dispatch that reads it.
//! * `Class(format)`: an image the program reads or atomically updates in another number class than its T#'s. A format of the same compatibility class (a 32-bit
//!   one-channel format for a 32-bit atomic) is a view of the SAME image where the image was made viewable in it (`MUTABLE_FORMAT` and a format list that names it:
//!   Vulkan, VkImageViewCreateInfo valid usage, "the format must be compatible with the image's format, or the image must have MUTABLE_FORMAT and be in the format list").
//!   Where it was not and the use is a read, the engine's own image of that format is filled by `vkCmdCopyImage` between size-compatible formats, the same way as a volume's.
//!   An update through a copy would need a write-back; that is `class_view_image_not_mutable` (the image must be made viewable, see the report of this unit).
//!
//! No state outside this store: a shadow is keyed by (base, form), dropped (retired, freed once every queue is done with it: `RetireGate`) when its volume's image is
//! no longer the store's, and freed at teardown. Writes through a shadow are `image_shadow_write_unbuilt`: the write-back copy and the ledger of the writes recorded through an image that is
//! not the store's own are not built.
//!
//! Cost: nothing for a dispatch that names no such form. A shadowed read: one copy of the volume (about its bytes of GPU transfer) when its version changed since the last
//! copy, else a lookup; one image per (base, form), made once.

use super::*;
use rdna::translate::ImageDim;
use std::collections::HashMap;

/// The form is one the engine builds no shadow of (a multisample, depth or compressed source, another dimension, a class the format does not share).
pub(super) const SHAPE: &str = "image_shadow_shape_unserved";
/// The shadow is above the device's image limits (`maxImageDimension2D`, `3D`, `maxImageArrayLayers`).
pub(super) const OVER_LIMIT: &str = "image_shadow_over_limit";
/// The device does not offer the shadow's format for sampling and both transfers (`optimalTilingFeatures`).
pub(super) const UNOFFERED: &str = "image_shadow_format_unoffered";
/// The store holds no image at the base the form names.
pub(super) const UNKNOWN: &str = "image_shadow_source_unknown";
/// A store or an atomic through a shadow: its write-back is not built.
pub(super) const WRITE: &str = "image_shadow_write_unbuilt";
/// A class view of an image that was not made viewable in the class's format, for an update (a shadow copy would lose the update).
pub(super) const NOT_MUTABLE: &str = "class_view_image_not_mutable";

/// The facts of the source image a shadow is made from (plain values, so the shape and the copy are tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub volume: bool,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    pub format: vk::Format,
    /// One sample per pixel.
    pub single: bool,
    /// A colour image (not depth or stencil).
    pub color: bool,
}

/// The create shape of a shadow and the type of its view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub image_type: vk::ImageType,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub levels: u32,
    pub layers: u32,
    pub view: vk::ImageViewType,
}

/// The shape of the image a form asks for, from the source and the dimension of the T# (`own`). Pure.
/// * `Shadow(D2)` and `Shadow(D2Array)` of a volume: a 2D image of the volume's width and height and levels, one layer for each slice of level 0.
/// * `Class(f)` of a colour image whose format is of the compatibility class of `f` (`format_table::view_compatible`): the same shape in `f`.
/// Everything else is `SHAPE`.
pub(super) fn shadow_shape(form: ViewForm, own: Option<ImageDim>, src: &Source) -> Result<Shape, &'static str> {
    if !src.color || !src.single || src.levels == 0 {
        return Err(SHAPE);
    }
    let (w, h) = (src.width, src.height);
    match form {
        ViewForm::Shadow(dim) if src.volume => {
            let view = match dim {
                ImageDim::D2 => vk::ImageViewType::TYPE_2D,
                ImageDim::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
                _ => return Err(SHAPE),
            };
            Ok(Shape { image_type: vk::ImageType::TYPE_2D, format: src.format, extent: vk::Extent3D { width: w, height: h, depth: 1 }, levels: src.levels, layers: src.depth.max(1), view })
        }
        ViewForm::Class(f) => {
            if f == src.format || !format_table::view_compatible(src.format, f) {
                return Err(SHAPE);
            }
            match (own, src.volume) {
                (Some(ImageDim::D3), true) => Ok(Shape { image_type: vk::ImageType::TYPE_3D, format: f, extent: vk::Extent3D { width: w, height: h, depth: src.depth.max(1) }, levels: src.levels, layers: 1, view: vk::ImageViewType::TYPE_3D }),
                (Some(ImageDim::D2), false) => Ok(Shape { image_type: vk::ImageType::TYPE_2D, format: f, extent: vk::Extent3D { width: w, height: h, depth: 1 }, levels: src.levels, layers: src.layers.max(1), view: vk::ImageViewType::TYPE_2D }),
                (Some(ImageDim::D2Array), false) => Ok(Shape { image_type: vk::ImageType::TYPE_2D, format: f, extent: vk::Extent3D { width: w, height: h, depth: 1 }, levels: src.levels, layers: src.layers.max(1), view: vk::ImageViewType::TYPE_2D_ARRAY }),
                _ => Err(SHAPE),
            }
        }
        _ => Err(SHAPE),
    }
}

/// The copies that fill a shadow of `shape` from its source, one for each level. The level `l` of a volume is `max(1, depth >> l)` slices deep; a volume copied to a
/// 2D image names that many layers on the 2D side and exactly one on the 3D side (maintenance1), and the region's `extent.depth` is the slice count. Every other copy is
/// the same subresource of an image of the same shape. Pure.
pub(super) fn copy_regions(shape: &Shape, src: &Source) -> Vec<vk::ImageCopy> {
    let sub = |level: u32, layers: u32| vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: level, base_array_layer: 0, layer_count: layers };
    (0..shape.levels).map(|l| {
        let (w, h) = ((src.width >> l.min(31)).max(1), (src.height >> l.min(31)).max(1));
        if src.volume {
            let d = (src.depth >> l.min(31)).max(1);
            let dst_layers = if shape.image_type == vk::ImageType::TYPE_2D { d } else { 1 };
            vk::ImageCopy { src_subresource: sub(l, 1), src_offset: vk::Offset3D::default(), dst_subresource: sub(l, dst_layers), dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: w, height: h, depth: d } }
        } else {
            vk::ImageCopy { src_subresource: sub(l, src.layers.max(1)), src_offset: vk::Offset3D::default(), dst_subresource: sub(l, src.layers.max(1)), dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: w, height: h, depth: 1 } }
        }
    }).collect()
}

/// Whether the shadow must be filled again: it never was, or the source image or its latest write stamp is not what the last copy saw. Pure.
pub(super) fn needs_copy(copied: Option<(vk::Image, Option<u64>)>, image: vk::Image, stamp: Option<u64>) -> bool {
    copied != Some((image, stamp))
}

/// The levels and layers (first, count) a shadow's view covers, from the T#'s view range and layers. A volume's 2D read is slice 0 of the levels named; its 2D array
/// read is every slice. A class view of a 2D T# is the T#'s first layer; of an array T# its layers; of a volume its one layer. Clamped into the shape. Pure.
pub(super) fn view_window(form: ViewForm, shape: &Shape, range: (u32, u32), layers: (u32, u32)) -> ((u32, u32), (u32, u32)) {
    let top = shape.levels.saturating_sub(1);
    let lo = range.0.min(top);
    let hi = range.1.clamp(lo, top);
    let count_of = |first: u32, count: u32| {
        let first = first.min(shape.layers.saturating_sub(1));
        (first, count.max(1).min(shape.layers - first))
    };
    let window = match (form, shape.view) {
        (_, vk::ImageViewType::TYPE_2D) => count_of(layers.0, 1),
        (_, vk::ImageViewType::TYPE_3D) => (0, 1),
        (ViewForm::Shadow(_), _) => (0, shape.layers),
        _ => count_of(layers.0, layers.1),
    };
    ((lo, hi - lo + 1), window)
}

/// An engine-made image of a form, with the views made of it.
pub(super) struct Shadow {
    /// The source image the shadow was made from.
    own: vk::Image,
    image: vk::Image,
    shape: Shape,
    /// The (image, write stamp) the last copy saw.
    copied: Option<(vk::Image, Option<u64>)>,
    views: HashMap<[u32; 6], vk::ImageView>,
}

/// The shadows of one store: live by (base, form), and retired waiting for the queues.
#[derive(Default)]
pub(super) struct Shadows {
    live: HashMap<(u64, ViewForm), Shadow>,
    retired: Vec<Shadow>,
}

impl Shadows {
    pub(super) fn is_empty(&self) -> bool {
        self.live.is_empty() && self.retired.is_empty()
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The surface a form (`ViewForm::Shadow`, `ViewForm::Class`) of a T# is read or updated through: the T#'s own surface (`own`, already bound and registered) is kept
    /// as it is, and the surface returned has its base. See the module doc.
    pub(super) fn shadow_serve(&mut self, io: &mut Io<'_>, own: Surface, tsharp: &[u32; 8], form: ViewForm, write: bool) -> Result<Surface, &'static str> {
        if own.is_null() {
            return Ok(own);
        }
        let t = Tsharp::decode(tsharp);
        let dim = ImageDim::from_type(t.ty, t.depth);
        let e = self.active.surfaces.get(&own.base).filter(|e| e.image == own.image).ok_or(UNKNOWN)?;
        let src = Source { volume: e.volume, width: e.width, height: e.height, depth: e.depth, levels: e.levels, layers: e.layers, format: e.format, single: e.samples <= 1, color: e.aspect == vk::ImageAspectFlags::COLOR };
        let shape = shadow_shape(form, dim, &src)?;
        let range = view_range(&t);
        let layers = texture_layers(tsharp);
        let ((lo, count), (first, layer_count)) = view_window(form, &shape, range, layers);
        if let ViewForm::Class(format) = form {
            // The same image, where it was made viewable in the class's format: every record keyed by the image stays right (an atomic is exact on the word).
            let key = ViewKey {
                ty: shape.view.as_raw(), format: format.as_raw(), aspect: vk::ImageAspectFlags::COLOR.as_raw(),
                comps: if write { [0; 4] } else { swizzle_raw(t.dst_sel as u16) },
                levels: if write { (range.0.min(shape.levels - 1), 1) } else { (lo, count) }, layers: (first, layer_count),
                min_lod: 0, slices: (0, 0), purpose: if write { Purpose::Storage } else { Purpose::Sampled },
            };
            let entry = self.active.surfaces.get_mut(&own.base).filter(|e| e.image == own.image).ok_or(UNKNOWN)?;
            match Self::view_in(entry, own.base, key) {
                Ok(view) => return Ok(Surface { base: own.base, image: own.image, view, format, extent: own.extent, aspect: vk::ImageAspectFlags::COLOR, image_aspect: own.image_aspect }),
                Err(why) if why == name::IMAGE_FORMAT_USAGE => {
                    if write {
                        return Err(NOT_MUTABLE);
                    }
                }
                Err(why) => return Err(why),
            }
        }
        if write {
            return Err(WRITE);
        }
        let key = (own.base, form);
        if self.shadows.live.get(&key).is_some_and(|s| s.shape != shape || s.own != own.image) {
            if let Some(old) = self.shadows.live.remove(&key) {
                self.shadows.retired.push(old);
            }
        }
        if !self.shadows.live.contains_key(&key) {
            let made = self.shadow_make(own.image, shape)?;
            self.shadows.live.insert(key, made);
        }
        let stamp = self.contents.ledger.latest.get(&own.base).copied();
        let device = self.device();
        let shadow = self.shadows.live.get_mut(&key).ok_or(UNKNOWN)?;
        if needs_copy(shadow.copied, own.image, stamp) {
            let regions = copy_regions(&shape, &src);
            io.rec.image_use(own.image, own.image_aspect, Use::TransferSrc);
            io.rec.image_use(shadow.image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed() {
                return Err(why);
            }
            if cmd == vk::CommandBuffer::null() {
                return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
            }
            unsafe {
                device.device.cmd_copy_image(cmd, own.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, shadow.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions)
            };
            shadow.copied = Some((own.image, stamp));
        }
        let view_key = [lo, count, first, layer_count, u32::from(t.dst_sel as u16), shape.view.as_raw() as u32];
        let view = match shadow.views.get(&view_key) {
            Some(&v) => v,
            None => {
                let comps = swizzle_of(t.dst_sel as u16).ok_or(name::TEXTURE_DST_SEL)?;
                let ci = vk::ImageViewCreateInfo::default().image(shadow.image).view_type(shape.view).format(shape.format).components(comps)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: lo, level_count: count, base_array_layer: first, layer_count });
                let v = unsafe { device.device.create_image_view(&ci, None) }.map_err(|e| {
                    crate::warn!("native images: vkCreateImageView of a shadow {:?}: {e}", shape.format);
                    name::IMAGE_CREATE
                })?;
                bindless::note_view(v, bindless::ViewInfo { image: shadow.image, base: own.base, levels: (lo, count), layers: (first, layer_count), aspect: vk::ImageAspectFlags::COLOR.as_raw(), volume: shape.image_type == vk::ImageType::TYPE_3D });
                shadow.views.insert(view_key, v);
                v
            }
        };
        let extent = if shape.image_type == vk::ImageType::TYPE_2D && src.volume { shape.extent } else { own.extent };
        Ok(Surface { base: own.base, image: shadow.image, view, format: shape.format, extent, aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR })
    }

    /// Makes the shadow image of a shape: sampled and both transfers, one sample, optimal tiling, no flags. Refused by name where the device does not offer the format for
    /// them or the extent is above its limits.
    fn shadow_make(&mut self, own: vk::Image, shape: Shape) -> Result<Shadow, &'static str> {
        let need = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        if !vkformat::format_features(shape.format).contains(need) {
            return Err(UNOFFERED);
        }
        if let Some(offer) = crate::gpu::offer::current() && !offer.image_extent_fits(shape.image_type, false, [shape.extent.width, shape.extent.height, shape.extent.depth], shape.layers) {
            return Err(OVER_LIMIT);
        }
        let spec = createinfo::CreateSpec {
            flags: vk::ImageCreateFlags::empty(), image_type: shape.image_type, format: shape.format, extent: shape.extent, mip_levels: shape.levels, array_layers: shape.layers,
            samples: vk::SampleCountFlags::TYPE_1, tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
        };
        let (image, _) = self.make_image(&spec, None, &None)?;
        Ok(Shadow { own, image, shape, copied: None, views: HashMap::new() })
    }

    /// Retires the shadows whose source is no longer the store's image at their base, then frees every retired shadow the queues are done with
    /// (`depth_moves.reap`'s order: `passed`, `forget`, free). Cost: one pass over the live shadows.
    pub(super) fn shadow_reap(&mut self, gate: &dyn super::issue::seam::RetireGate) {
        if self.shadows.is_empty() {
            return;
        }
        let gone: Vec<(u64, ViewForm)> = self.shadows.live.iter()
            .filter(|((base, _), s)| self.active.surfaces.get(base).is_none_or(|e| e.image != s.own))
            .map(|(k, _)| *k).collect();
        for key in gone {
            if let Some(s) = self.shadows.live.remove(&key) {
                self.shadows.retired.push(s);
            }
        }
        let Some(c) = self.owned_device() else { return };
        let mut keep = Vec::new();
        for s in std::mem::take(&mut self.shadows.retired) {
            if gate.passed(s.image) {
                gate.forget(s.image);
                Self::shadow_free(c, &self.active.placer, s);
            } else {
                keep.push(s);
            }
        }
        self.shadows.retired = keep;
    }

    /// Frees every shadow at teardown (the device is idle).
    pub(super) fn shadow_free_all(&mut self, c: &'static crate::gpu::vk::Ctx) {
        let all: Vec<Shadow> = self.shadows.live.drain().map(|(_, s)| s).chain(self.shadows.retired.drain(..)).collect();
        for s in all {
            Self::shadow_free(c, &self.active.placer, s);
        }
    }

    fn shadow_free(c: &'static crate::gpu::vk::Ctx, placer: &memplace::SharedPlacer, s: Shadow) {
        unsafe {
            for v in s.views.values() {
                bindless::destroy_view(&c.device, *v);
            }
            bindless::destroy_owned_image(&c.device, s.image);
        }
        placer.release_on(c, s.image);
    }
}

/// The raw component mapping of a T#'s DST_SEL (the view key's `comps`); the identity where the selector has no mapping.
fn swizzle_raw(dst_sel: u16) -> [i32; 4] {
    let m = swizzle_of(dst_sel).unwrap_or_default();
    [m.r.as_raw(), m.g.as_raw(), m.b.as_raw(), m.a.as_raw()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(depth: u32, levels: u32) -> Source {
        Source { volume: true, width: 16, height: 8, depth, levels, layers: 1, format: vk::Format::R8G8B8A8_UNORM, single: true, color: true }
    }
    fn flat(layers: u32, format: vk::Format) -> Source {
        Source { volume: false, width: 16, height: 8, depth: 1, levels: 2, layers, format, single: true, color: true }
    }

    /// A volume read as 2D or as a 2D array is a 2D image with one layer for each slice and the volume's levels; another dimension, a depth plane, a multisample image
    /// and a 2D source are no shadow. Must change nothing: a 2D source with a form that needs a volume is `SHAPE`.
    #[test]
    fn a_volume_shadow_is_a_2d_image_with_a_layer_for_each_slice() {
        let s = volume(6, 3);
        let a = shadow_shape(ViewForm::Shadow(ImageDim::D2Array), Some(ImageDim::D3), &s).unwrap();
        assert_eq!((a.image_type, a.format, a.levels, a.layers, a.view), (vk::ImageType::TYPE_2D, s.format, 3, 6, vk::ImageViewType::TYPE_2D_ARRAY));
        assert_eq!((a.extent.width, a.extent.height, a.extent.depth), (16, 8, 1));
        let b = shadow_shape(ViewForm::Shadow(ImageDim::D2), Some(ImageDim::D3), &s).unwrap();
        assert_eq!((b.layers, b.view), (6, vk::ImageViewType::TYPE_2D));
        for dim in [ImageDim::D1, ImageDim::D3, ImageDim::Cube, ImageDim::D2Msaa, ImageDim::D3OrD2] {
            assert_eq!(shadow_shape(ViewForm::Shadow(dim), Some(ImageDim::D3), &s), Err(SHAPE), "{dim:?}");
        }
        assert_eq!(shadow_shape(ViewForm::Shadow(ImageDim::D2), Some(ImageDim::D3), &Source { single: false, ..s }), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::Shadow(ImageDim::D2), Some(ImageDim::D3), &Source { color: false, ..s }), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::Shadow(ImageDim::D2), Some(ImageDim::D2), &flat(1, vk::Format::R8G8B8A8_UNORM)), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::Unset, None, &s), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::As(ImageDim::D2), None, &s), Err(SHAPE));
    }

    /// The copy of a volume names the 2D side's layer count as the slice count of the level and the 3D side's as one (maintenance1), halving each level; a flat copy
    /// is the same subresource. Every level of the shape is covered once.
    #[test]
    fn a_volume_copy_maps_the_slices_of_each_level_to_layers() {
        let s = volume(6, 3);
        let shape = shadow_shape(ViewForm::Shadow(ImageDim::D2Array), Some(ImageDim::D3), &s).unwrap();
        let regions = copy_regions(&shape, &s);
        assert_eq!(regions.len(), 3);
        let depths: Vec<u32> = regions.iter().map(|r| r.extent.depth).collect();
        assert_eq!(depths, vec![6, 3, 1]);
        for (l, r) in regions.iter().enumerate() {
            assert_eq!((r.src_subresource.mip_level, r.dst_subresource.mip_level), (l as u32, l as u32));
            assert_eq!(r.src_subresource.layer_count, 1, "the 3D side has one layer");
            assert_eq!(r.dst_subresource.layer_count, r.extent.depth, "the 2D side's layers are the slices");
            assert_eq!((r.src_subresource.base_array_layer, r.dst_subresource.base_array_layer), (0, 0));
        }
        assert_eq!((regions[1].extent.width, regions[1].extent.height), (8, 4));
        assert_eq!((regions[2].extent.width, regions[2].extent.height), (4, 2));
        // A level deeper than the depth keeps one slice.
        let deep = copy_regions(&Shape { levels: 5, ..shape }, &volume(2, 5));
        assert_eq!(deep.iter().map(|r| r.extent.depth).collect::<Vec<_>>(), vec![2, 1, 1, 1, 1]);
        // Must change nothing: a flat image's copy is whole layers of the same level.
        let f = flat(3, vk::Format::R32_SFLOAT);
        let class = shadow_shape(ViewForm::Class(vk::Format::R32_UINT), Some(ImageDim::D2Array), &f).unwrap();
        let flat_regions = copy_regions(&class, &f);
        assert_eq!(flat_regions.len(), 2);
        assert!(flat_regions.iter().all(|r| r.src_subresource == r.dst_subresource && r.src_subresource.layer_count == 3 && r.extent.depth == 1));
        // A class copy of a volume is a volume to volume copy of the slices.
        let v = Source { format: vk::Format::R32_SFLOAT, ..volume(4, 2) };
        let vshape = shadow_shape(ViewForm::Class(vk::Format::R32_SINT), Some(ImageDim::D3), &v).unwrap();
        assert_eq!(vshape.image_type, vk::ImageType::TYPE_3D);
        let vr = copy_regions(&vshape, &v);
        assert_eq!(vr.iter().map(|r| (r.src_subresource.layer_count, r.dst_subresource.layer_count, r.extent.depth)).collect::<Vec<_>>(), vec![(1, 1, 4), (1, 1, 2)]);
    }

    /// A class form needs a format of the source's compatibility class (the size class: R32 float, uint and sint are one) and another format than the source's; a depth
    /// or multisample source and a dimension the shadow does not build are `SHAPE`.
    #[test]
    fn a_class_shadow_is_the_same_shape_in_a_size_compatible_format() {
        let f = flat(1, vk::Format::R32_SFLOAT);
        for to in [vk::Format::R32_UINT, vk::Format::R32_SINT] {
            let s = shadow_shape(ViewForm::Class(to), Some(ImageDim::D2), &f).unwrap();
            assert_eq!((s.format, s.levels, s.layers, s.view, s.image_type), (to, 2, 1, vk::ImageViewType::TYPE_2D, vk::ImageType::TYPE_2D));
        }
        // The same format is no class view; another size is not compatible; a cube or 1D T# is not built.
        assert_eq!(shadow_shape(ViewForm::Class(vk::Format::R32_SFLOAT), Some(ImageDim::D2), &f), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::Class(vk::Format::R16_UINT), Some(ImageDim::D2), &f), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::Class(vk::Format::R32_UINT), Some(ImageDim::Cube), &f), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::Class(vk::Format::R32_UINT), Some(ImageDim::D1), &f), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::Class(vk::Format::R32_UINT), Some(ImageDim::D2), &Source { single: false, ..f }), Err(SHAPE));
        assert_eq!(shadow_shape(ViewForm::Class(vk::Format::R32_UINT), Some(ImageDim::D3), &f), Err(SHAPE), "a volume T# of a flat image");
    }

    /// The copy is recorded when the image or its write stamp is not what the last copy saw, and only then.
    #[test]
    fn the_copy_follows_the_version_of_the_source() {
        use ash::vk::Handle;
        let (a, b) = (vk::Image::from_raw(1), vk::Image::from_raw(2));
        assert!(needs_copy(None, a, Some(3)));
        assert!(needs_copy(None, a, None));
        assert!(!needs_copy(Some((a, Some(3))), a, Some(3)));
        assert!(!needs_copy(Some((a, None)), a, None));
        assert!(needs_copy(Some((a, Some(3))), a, Some(4)), "a later write");
        assert!(needs_copy(Some((a, Some(3))), b, Some(3)), "another image of the base");
        assert!(needs_copy(Some((a, None)), a, Some(1)), "the first recorded write");
    }

    /// The view of a volume read as 2D is slice 0 of the T#'s levels; as a 2D array every slice; a class view of a 2D T# is one layer, of an array T# its layers, all
    /// clamped into the shape. Must change nothing: a range inside the shape is as the T# names it.
    #[test]
    fn a_shadow_view_covers_what_the_t_sharp_names() {
        let s = volume(6, 3);
        let arr = shadow_shape(ViewForm::Shadow(ImageDim::D2Array), Some(ImageDim::D3), &s).unwrap();
        let two = shadow_shape(ViewForm::Shadow(ImageDim::D2), Some(ImageDim::D3), &s).unwrap();
        assert_eq!(view_window(ViewForm::Shadow(ImageDim::D2Array), &arr, (0, 2), (0, 1)), ((0, 3), (0, 6)));
        assert_eq!(view_window(ViewForm::Shadow(ImageDim::D2), &two, (1, 9), (0, 1)), ((1, 2), (0, 1)));
        let f = flat(4, vk::Format::R32_SFLOAT);
        let class = shadow_shape(ViewForm::Class(vk::Format::R32_UINT), Some(ImageDim::D2Array), &f).unwrap();
        assert_eq!(view_window(ViewForm::Class(vk::Format::R32_UINT), &class, (0, 0), (1, 2)), ((0, 1), (1, 2)));
        assert_eq!(view_window(ViewForm::Class(vk::Format::R32_UINT), &class, (0, 0), (3, 9)), ((0, 1), (3, 1)), "clamped to the last layer");
        let one = shadow_shape(ViewForm::Class(vk::Format::R32_UINT), Some(ImageDim::D2), &f).unwrap();
        assert_eq!(view_window(ViewForm::Class(vk::Format::R32_UINT), &one, (0, 1), (2, 3)), ((0, 2), (2, 1)), "a 2D view is one layer");
    }
}
