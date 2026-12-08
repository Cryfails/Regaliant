//! M1 lane B: the colour and depth targets of a draw, from the CB and DB registers.
//!
//! Pure decoding, no device: which colour slots a draw writes, which depth and stencil aspects it tests or writes,
//! the formats (the native tables, `native_pass::tables`, which refuse what Vulkan cannot express), the pass identity
//! (consecutive draws with an equal [`Targets`] share one rendering instance), and the render area. The surfaces
//! themselves come from the seam's `ImageStore` (lane D); nothing here creates an image.
//!
//! Register addresses are the old core's, read from its draw path (`exec/draw.rs` `color_surface`, `depth_surface`,
//! `gfx_key_ahead`): CB_COLORn_BASE 0x28C60 + 0x3C n, _INFO +0x10, _VIEW +0xC (SLICE_START bits 10:0 and 12:11, SLICE_MAX bits 23:13 and 31:30), _BASE_EXT 0x28E40 + 4 n, _ATTRIB2 0x28EC0 + 4 n
//! (width and height), _ATTRIB3 0x28EE0 + 4 n (swizzle mode); DB_Z_INFO 0x28040, DB_STENCIL_INFO 0x28044,
//! DB_DEPTH_SIZE_XY 0x2801C, DB_Z_READ_BASE 0x28048 (+ HI 0x28068), DB_STENCIL_READ_BASE 0x2804C (+ HI 0x2806C).

#![allow(dead_code)]

use super::regs::Regs;
use crate::gpu::native_pass::direct::part::{stencil_consumed, DsFacts, DsRegs};
use crate::gpu::native_pass::tables;
use ash::vk;

pub const MAX_COLOR: usize = 8;

/// Refusal names of the target decode (stable: holes-<i>.txt is matched by them).
pub mod refusal {
    /// CB_COLOR_CONTROL.MODE is neither disabled nor normal (a metadata pass: eliminate, decompress, resolve).
    pub const CB_MODE_UNSUPPORTED: &str = "cb_mode_unsupported";
    /// A colour format, number type and swap pair the native table does not admit.
    pub const COLOR_FORMAT_UNMAPPED: &str = "color_format_unmapped";
    pub const DEPTH_FORMAT_UNMAPPED: &str = "depth_format_unmapped";
    /// Two written colour slots name one surface and an overlapping slice range (Vulkan has no defined result for one
    /// image subresource in two attachments). Slots on one base with disjoint slice ranges are layers of one array.
    pub const COLOR_SLOTS_ALIAS: &str = "color_slots_alias";
    /// More than one sample per pixel (PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES).
    pub const MSAA_UNSUPPORTED: &str = "msaa_unsupported";
    /// The draw is a depth or stencil clear (DB_RENDER_CONTROL): native has no clear of a region yet.
    pub const DEPTH_CLEAR_UNSUPPORTED: &str = "depth_clear_unsupported";
    /// No colour slot is written and no depth or stencil aspect is tested.
    pub const NO_TARGET: &str = "no_target";
    /// The pixel stage exports the stencil test or op value (DB_SHADER_CONTROL bits 1 and 2), stencil is tested, and the stencil
    /// test or an operation reads a reference value (not both faces ALWAYS with every operation KEEP).
    pub const STENCIL_EXPORT_UNSUPPORTED: &str = "stencil_export_unsupported";
    /// A render target larger than 16384 or of no size.
    pub const TARGET_SIZE: &str = "target_size";
}

/// Context register by byte address (0x28000..).
#[inline]
pub fn ctx(regs: &Regs, a: u32) -> u32 {
    a.checked_sub(0x28000).and_then(|o| regs.ctx.get((o / 4) as usize)).copied().unwrap_or(0)
}

/// What decides which colour slots a draw writes: CB_TARGET_MASK & CB_SHADER_MASK, SPI_SHADER_COL_FORMAT, and the
/// pixel stage's MRT mask (`Output::mrt_mask`). The old core's rule (`gfx_key_ahead`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorSelect {
    pub write_masks: u32,
    pub col_format: u32,
    pub mrt_mask: u32,
}

impl ColorSelect {
    pub fn of(regs: &Regs, mrt_mask: u32) -> ColorSelect {
        ColorSelect { write_masks: ctx(regs, 0x28238) & ctx(regs, 0x2823C), col_format: ctx(regs, 0x28714), mrt_mask }
    }

    /// The channels slot `i` writes (4 bits), 0: the slot is not drawn to.
    pub fn mask(&self, i: usize) -> u8 {
        if self.mrt_mask & (1 << i) == 0 || (self.col_format >> (4 * i)) & 0xF == 0 {
            return 0;
        }
        ((self.write_masks >> (4 * i)) & 0xF) as u8
    }
}

/// One colour attachment: what identifies its surface and what it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTarget {
    pub slot: u8,
    pub base: u64,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    /// CB_COLORn_ATTRIB3 swizzle mode (the surface identity, with the base).
    pub sw_mode: u32,
    /// CB_COLORn_VIEW SLICE_START and SLICE_MAX: the array layers the slot renders to (the pass identity, with the base).
    pub slices: (u32, u32),
}

/// The depth and stencil attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthTarget {
    pub base: u64,
    /// 0 when the surface has no stencil plane.
    pub stencil_base: u64,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub has_depth: bool,
    pub has_stencil: bool,
}

/// The attachments of one draw. Equal values share a rendering instance (a pass group).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Targets {
    pub colors: [Option<ColorTarget>; MAX_COLOR],
    pub depth: Option<DepthTarget>,
}

impl Targets {
    /// Highest written slot + 1 (the colour attachment count of the rendering, interior holes included).
    pub fn color_count(&self) -> usize {
        self.colors.iter().rposition(Option::is_some).map_or(0, |i| i + 1)
    }

    /// The render area: the smallest attachment extent (all of a draw's attachments have the pass's size).
    pub fn area(&self) -> Option<(u32, u32)> {
        let sizes = self.colors.iter().flatten().map(|c| (c.width, c.height)).chain(self.depth.map(|d| (d.width, d.height)));
        sizes.reduce(|a, b| (a.0.min(b.0), a.1.min(b.1)))
    }

    /// The guest base of the first surface (a hole's `Area::surface`).
    pub fn first_base(&self) -> Option<u64> {
        self.colors.iter().flatten().next().map(|c| c.base).or(self.depth.map(|d| d.base))
    }
}

/// The planes the draw's depth view makes read-only: DB_DEPTH_VIEW (0x28008) bit 24 `Z_READ_ONLY` and bit 25
/// `STENCIL_READ_ONLY` (AMD's register database, `gfx10.json` `DB_DEPTH_VIEW`). A read-only plane is tested and never written,
/// whatever DB_DEPTH_CONTROL and DB_STENCIL_CONTROL say: it is Vulkan's read-only attachment layout for that plane. Pure.
pub(in crate::gpu) fn depth_view_read_only(regs: &Regs) -> (bool, bool) {
    let view = ctx(regs, 0x28008);
    (view & (1 << 24) != 0, view & (1 << 25) != 0)
}

/// DB_STENCIL_CONTROL (0x2842C) as the draw's stencil operations: every operation KEEP (0) when the view makes the stencil
/// plane read-only (the test still runs; no operation writes).
pub(in crate::gpu) fn stencil_control(regs: &Regs) -> u32 {
    if depth_view_read_only(regs).1 { 0 } else { ctx(regs, 0x2842C) }
}

/// The depth and stencil registers of a draw as `DsRegs` takes them, for the bound format's aspects. A plane the depth view
/// makes read-only is not written: the depth write enable (DB_DEPTH_CONTROL bit 2) reads clear and the stencil operations
/// read KEEP.
pub(in crate::gpu) fn ds_regs(regs: &Regs, depth_aspect: bool, stencil_aspect: bool) -> DsRegs {
    let (z_ro, _) = depth_view_read_only(regs);
    let dctl = ctx(regs, 0x28800);
    DsRegs {
        depth_aspect,
        stencil_aspect,
        zinfo: ctx(regs, 0x28040),
        dctl: if z_ro { dctl & !4 } else { dctl },
        db_render: ctx(regs, 0x28000),
        sctl: stencil_control(regs),
        refm: ctx(regs, 0x28430),
        refm_bf: ctx(regs, 0x28434),
        shader_control: ctx(regs, 0x2880C),
        export_tune: false,
    }
}

/// The colour slots a draw writes. `Ok(all None)`: colour is disabled (CB_COLOR_CONTROL.MODE 0) or no slot is
/// written.
fn colors_of(regs: &Regs, sel: ColorSelect) -> Result<[Option<ColorTarget>; MAX_COLOR], &'static str> {
    let mut out = [None; MAX_COLOR];
    let cb_mode = (ctx(regs, 0x28808) >> 4) & 7;
    if cb_mode > 1 {
        return Err(refusal::CB_MODE_UNSUPPORTED);
    }
    if cb_mode == 0 {
        return Ok(out);
    }
    for (i, slot) in out.iter_mut().enumerate() {
        if sel.mask(i) == 0 {
            continue;
        }
        let n = i as u32;
        let info = ctx(regs, 0x28C70 + 0x3C * n);
        let fmt = (info >> 2) & 0x1F;
        if fmt == 0 {
            continue;
        }
        let format = tables::color_format(fmt, (info >> 8) & 7, (info >> 11) & 3).map_err(|_| refusal::COLOR_FORMAT_UNMAPPED)?;
        let a2 = ctx(regs, 0x28EC0 + 4 * n);
        let a3 = ctx(regs, 0x28EE0 + 4 * n);
        let (width, height) = (((a2 >> 14) & 0x3FFF) + 1, (a2 & 0x3FFF) + 1);
        *slot = Some(ColorTarget {
            slot: i as u8,
            base: ((ctx(regs, 0x28C60 + 0x3C * n) as u64) << 8) | ((ctx(regs, 0x28E40 + 4 * n) as u64 & 0xFF) << 40),
            width,
            height,
            format,
            sw_mode: (a3 >> 14) & 0x1F,
            slices: super::images::view_slices(ctx(regs, 0x28C6C + 0x3C * n)),
        });
    }
    // Two written slots on one surface and the same layers: the hole `color_slots_alias`. Slots on one base whose slice
    // ranges are disjoint render to different layers of one array image (the G-buffer: CB_COLORn_VIEW selects the
    // slice); `images::color_target_spec` sizes that image for every slice any slot on the base names.
    for i in 0..MAX_COLOR {
        for j in i + 1..MAX_COLOR {
            if let (Some(a), Some(b)) = (out[i], out[j]) {
                let layers_of_one_array = (a.format, a.width, a.height, a.sw_mode) == (b.format, b.width, b.height, b.sw_mode) && (a.slices.1 < b.slices.0 || b.slices.1 < a.slices.0);
                if a.base == b.base && !layers_of_one_array {
                    return Err(refusal::COLOR_SLOTS_ALIAS);
                }
            }
        }
    }
    Ok(out)
}

/// The depth and stencil surface, when the draw tests or writes one of its aspects.
fn depth_of(regs: &Regs) -> Result<(Option<DepthTarget>, DsFacts), &'static str> {
    let zinfo = ctx(regs, 0x28040);
    let sinfo = ctx(regs, 0x28044);
    let (zfmt, stencil) = (zinfo & 3, sinfo & 1 != 0);
    if zfmt == 0 && !stencil {
        // No depth surface bound: the facts of a draw with no aspect.
        return Ok((None, ds_regs(regs, false, false).facts()));
    }
    let format = tables::depth_format(zfmt, stencil).map_err(|_| refusal::DEPTH_FORMAT_UNMAPPED)?;
    let has_depth = zfmt != 0;
    let facts = ds_regs(regs, has_depth, stencil).facts();
    if facts.clear_z || facts.clear_s {
        return Err(refusal::DEPTH_CLEAR_UNSUPPORTED);
    }
    if !(facts.z_test || facts.s_test || facts.z_write || facts.s_write) {
        return Ok((None, facts));
    }
    // The exported test and op values reach a result only through the stencil test and its operations. With both faces
    // comparing ALWAYS and every operation KEEP (`stencil_consumed` false, the same case the native part proves), neither value
    // is read and the stencil planes and the test outcome are those of the game's words whatever the shader exports.
    // Otherwise the draw is refused: the NVIDIA device has no VK_EXT_shader_stencil_export, and the translation ignores the export.
    if facts.s_test && ctx(regs, 0x2880C) & 6 != 0 && stencil_consumed(ctx(regs, 0x28800), stencil_control(regs)) {
        return Err(refusal::STENCIL_EXPORT_UNSUPPORTED);
    }
    let size = ctx(regs, 0x2801C);
    let stencil_base = ((ctx(regs, 0x2804C) as u64) << 8) | ((ctx(regs, 0x2806C) as u64 & 0xFF) << 40);
    let base = if has_depth { ((ctx(regs, 0x28048) as u64) << 8) | ((ctx(regs, 0x28068) as u64 & 0xFF) << 40) } else { stencil_base };
    Ok((
        Some(DepthTarget {
            base,
            stencil_base: if stencil { stencil_base } else { 0 },
            width: (size & 0x3FFF) + 1,
            height: ((size >> 16) & 0x3FFF) + 1,
            format,
            has_depth,
            has_stencil: stencil,
        }),
        facts,
    ))
}

/// The attachments of a draw and its depth and stencil decision. Errors are hole names.
pub(in crate::gpu) fn decode(regs: &Regs, sel: ColorSelect) -> Result<(Targets, DsFacts), &'static str> {
    // MSAA: PA_SC_AA_CONFIG (0x28BE0) MSAA_NUM_SAMPLES in bits 2:0.
    if ctx(regs, 0x28BE0) & 7 != 0 {
        return Err(refusal::MSAA_UNSUPPORTED);
    }
    let colors = colors_of(regs, sel)?;
    let (depth, facts) = depth_of(regs)?;
    let t = Targets { colors, depth };
    let Some((w, h)) = t.area() else { return Err(refusal::NO_TARGET) };
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        return Err(refusal::TARGET_SIZE);
    }
    Ok((t, facts))
}

/// The rendering attachments a begin needs: each colour slot's view (None: a hole in the instance), and the
/// depth and stencil view with its aspects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassViews {
    pub area: (u32, u32),
    pub colors: Vec<Option<vk::ImageView>>,
    pub depth: Option<(vk::ImageView, bool, bool)>,
    /// How the depth and stencil attachment is held (the image is also sampled by the draws when it is not `Attachment`: `DescWrite::DepthRead`).
    pub depth_form: DepthForm,
}

/// How a rendering instance holds its depth and stencil attachment, by the planes the group samples of its own depth target.
/// Vulkan (Synchronization, "Depth/Stencil and Input Attachments"): "to read from depth while writing stencil, the attachment must
/// be in VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL (or equivalent), and depth write enable must be VK_FALSE";
/// to read stencil while writing depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL and a zero stencil write mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthForm {
    /// No plane of the depth target is sampled: the layout every use of a surface leaves it in (GENERAL).
    Attachment,
    /// A plane is sampled and the group writes neither plane: DEPTH_STENCIL_READ_ONLY_OPTIMAL, the form `depth_ro_probe` measured.
    ReadOnly,
    /// The depth plane is sampled, depth is not written, stencil is: DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL.
    StencilWritable,
    /// The stencil plane is sampled, stencil is not written, depth is: DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL.
    DepthWritable,
}

impl DepthForm {
    /// The form a group that samples `sampled` planes of its depth target is begun in, for a first draw writing the planes
    /// `(depth, stencil)`. A plane both sampled and written is no form (the caller refused it).
    pub fn of(sampled: vk::ImageAspectFlags, writes: (bool, bool)) -> DepthForm {
        if sampled.is_empty() {
            DepthForm::Attachment
        } else if sampled == vk::ImageAspectFlags::DEPTH && writes.1 {
            DepthForm::StencilWritable
        } else if sampled == vk::ImageAspectFlags::STENCIL && writes.0 {
            DepthForm::DepthWritable
        } else {
            DepthForm::ReadOnly
        }
    }

    /// Whether a draw writing the planes `(depth, stencil)` may join a group in this form: a plane the layout holds read-only is not written.
    pub fn admits(self, writes: (bool, bool)) -> bool {
        match self {
            DepthForm::Attachment => true,
            DepthForm::ReadOnly => !(writes.0 || writes.1),
            DepthForm::StencilWritable => !writes.0,
            DepthForm::DepthWritable => !writes.1,
        }
    }

    /// The layout the attachment info of the rendering instance names (None: GENERAL, as every other attachment).
    pub fn layout(self) -> Option<vk::ImageLayout> {
        match self {
            DepthForm::Attachment => None,
            DepthForm::ReadOnly => Some(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
            DepthForm::StencilWritable => Some(vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL),
            DepthForm::DepthWritable => Some(vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL),
        }
    }
}

/// The `VkRenderingAttachmentInfo` of an attachment: contents are loaded and stored (the surface holds the frame's
/// work so far). `layout` is the layout the recorder has the image in for this use (`issue::barrier::layout_of`: the one
/// source of an image's layout), so the rendering info and the barriers never disagree.
/// VUID-vkCmdBeginRendering-pRenderingInfo-09592: "For each element of pRenderingInfo->pColorAttachments, if imageView is not
/// VK_NULL_HANDLE, when that image view is accessed it must be in the layout specified by the imageLayout member of that same
/// element of pRenderingInfo->pColorAttachments" (the same rule holds for the depth and stencil attachments).
pub fn attachment(view: Option<vk::ImageView>, layout: vk::ImageLayout) -> vk::RenderingAttachmentInfo<'static> {
    match view {
        Some(v) => vk::RenderingAttachmentInfo::default()
            .image_view(v)
            .image_layout(layout)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE),
        None => vk::RenderingAttachmentInfo::default().image_view(vk::ImageView::null()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    /// RG16F colour 0 at 0x10d0980000, 3840x2160, mode 27, with the draw writing slot 0.
    fn color0(r: &mut Regs) {
        set(r, 0x28808, 0x00CC0010);
        set(r, 0x28238, 0xF);
        set(r, 0x2823C, 0xF);
        set(r, 0x28714, 0x4);
        set(r, 0x28C60, (0x10d0980000u64 >> 8) as u32);
        set(r, 0x28E40, (0x10d0980000u64 >> 40) as u32);
        set(r, 0x28C70, (5 << 2) | (7 << 8));
        set(r, 0x28EC0, ((3840 - 1) << 14) | (2160 - 1));
        set(r, 0x28EE0, 27 << 14);
    }

    fn sel(r: &Regs) -> ColorSelect {
        ColorSelect::of(r, 1)
    }

    #[test]
    fn a_written_colour_slot_decodes() {
        let mut r = Regs::new();
        color0(&mut r);
        let (t, _) = decode(&r, sel(&r)).unwrap();
        let c = t.colors[0].unwrap();
        assert_eq!((c.base, c.width, c.height, c.sw_mode), (0x10d0980000, 3840, 2160, 27));
        assert_eq!(c.format, vk::Format::R16G16_SFLOAT);
        assert!(t.colors[1..].iter().all(Option::is_none));
        assert_eq!((t.color_count(), t.area(), t.depth), (1, Some((3840, 2160)), None));
        assert_eq!(t.first_base(), Some(0x10d0980000));
    }

    #[test]
    fn the_old_cores_slot_rule_holds() {
        let mut r = Regs::new();
        color0(&mut r);
        // The pixel stage exports no MRT 0: no slot.
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::NO_TARGET));
        // SPI_SHADER_COL_FORMAT of slot 0 is zero: no slot.
        set(&mut r, 0x28714, 0);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::NO_TARGET));
        set(&mut r, 0x28714, 4);
        // The target mask names no channel: no slot.
        set(&mut r, 0x28238, 0);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::NO_TARGET));
        set(&mut r, 0x28238, 0xF);
        // Colour disabled by CB_COLOR_CONTROL.MODE 0.
        set(&mut r, 0x28808, 0x00CC0000);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::NO_TARGET));
        // A metadata mode is refused by name.
        set(&mut r, 0x28808, 0x00CC0030);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::CB_MODE_UNSUPPORTED));
    }

    #[test]
    fn interior_holes_keep_their_place_and_aliases_refuse() {
        let mut r = Regs::new();
        color0(&mut r);
        // Slot 2 on another surface (R32_UINT, number type 4), slot 1 unwritten.
        set(&mut r, 0x28238, 0xF0F);
        set(&mut r, 0x2823C, 0xFFF);
        set(&mut r, 0x28714, 0x404);
        let n = 2u32;
        set(&mut r, 0x28C60 + 0x3C * n, (0x10d9040000u64 >> 8) as u32);
        set(&mut r, 0x28E40 + 4 * n, (0x10d9040000u64 >> 40) as u32);
        set(&mut r, 0x28C70 + 0x3C * n, (4 << 2) | (4 << 8));
        set(&mut r, 0x28EC0 + 4 * n, ((3840 - 1) << 14) | (2160 - 1));
        let (t, _) = decode(&r, ColorSelect::of(&r, 0b101)).unwrap();
        assert!(t.colors[1].is_none() && t.colors[0].is_some() && t.colors[2].is_some());
        assert_eq!(t.color_count(), 3);
        assert_eq!(t.colors[2].unwrap().format, vk::Format::R32_UINT);
        // Slot 2 on slot 0's surface: refused.
        set(&mut r, 0x28C60 + 0x3C * n, (0x10d0980000u64 >> 8) as u32);
        set(&mut r, 0x28E40 + 4 * n, (0x10d0980000u64 >> 40) as u32);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0b101)), Err(refusal::COLOR_SLOTS_ALIAS));
    }

    /// Slots 0 and 1 on one R16G16B16A16 surface (`color0`), slot 1 with the view register `view1`.
    fn two_slots_one_base(view1: u32) -> Regs {
        let mut r = Regs::new();
        color0(&mut r);
        set(&mut r, 0x28238, 0xFF);
        set(&mut r, 0x2823C, 0xFF);
        set(&mut r, 0x28714, 0x44);
        let n = 1u32;
        set(&mut r, 0x28C60 + 0x3C * n, (0x10d0980000u64 >> 8) as u32);
        set(&mut r, 0x28E40 + 4 * n, (0x10d0980000u64 >> 40) as u32);
        set(&mut r, 0x28C70 + 0x3C * n, (5 << 2) | (7 << 8));
        set(&mut r, 0x28EC0 + 4 * n, ((3840 - 1) << 14) | (2160 - 1));
        set(&mut r, 0x28EE0 + 4 * n, 27 << 14);
        set(&mut r, 0x28C6C + 0x3C * n, view1);
        r
    }

    #[test]
    fn slots_on_one_base_with_disjoint_slices_are_layers_of_one_array() {
        // The game's G-buffer: slot n views slice n (SLICE_START n, SLICE_MAX n).
        let r = two_slots_one_base((1 << 13) | 1);
        let (t, _) = decode(&r, ColorSelect::of(&r, 0b11)).unwrap();
        let (a, b) = (t.colors[0].unwrap(), t.colors[1].unwrap());
        assert_eq!((a.base, a.slices, b.base, b.slices), (0x10d0980000, (0, 0), 0x10d0980000, (1, 1)));
        // The slice range is part of the pass identity.
        let r2 = two_slots_one_base((2 << 13) | 2);
        let (t2, _) = decode(&r2, ColorSelect::of(&r2, 0b11)).unwrap();
        assert_ne!(t, t2);
    }

    #[test]
    fn slots_on_one_base_with_overlapping_slices_or_another_layout_still_refuse() {
        // Slot 1 views slices 0 to 1, slot 0 slice 0: slice 0 is in both attachments.
        let r = two_slots_one_base(1 << 13);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0b11)), Err(refusal::COLOR_SLOTS_ALIAS));
        // Disjoint slices but another swizzle mode: not the same array.
        let mut r = two_slots_one_base((1 << 13) | 1);
        set(&mut r, 0x28EE0 + 4, 26 << 14);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0b11)), Err(refusal::COLOR_SLOTS_ALIAS));
    }

    #[test]
    fn an_unmapped_colour_format_is_named() {
        let mut r = Regs::new();
        color0(&mut r);
        // 16_16_16_16 with number type 2 (uscaled) is not admitted.
        set(&mut r, 0x28C70, (12 << 2) | (2 << 8));
        assert_eq!(decode(&r, sel(&r)), Err(refusal::COLOR_FORMAT_UNMAPPED));
    }

    #[test]
    fn depth_only_pass() {
        let mut r = Regs::new();
        // D32 + stencil 8 at 0x1102590000, 1024x512, depth test + write, no colour.
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x28048, (0x1102590000u64 >> 8) as u32);
        set(&mut r, 0x28068, (0x1102590000u64 >> 40) as u32);
        set(&mut r, 0x2804C, (0x1102790000u64 >> 8) as u32);
        set(&mut r, 0x2806C, (0x1102790000u64 >> 40) as u32);
        set(&mut r, 0x28800, 2 | 4 | (1 << 4));
        let (t, facts) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        let d = t.depth.unwrap();
        assert_eq!((d.base, d.stencil_base, d.width, d.height), (0x1102590000, 0x1102790000, 1024, 512));
        assert_eq!(d.format, vk::Format::D32_SFLOAT_S8_UINT);
        assert!(d.has_depth && d.has_stencil && facts.z_test && facts.z_write && !facts.s_test);
        assert_eq!((t.color_count(), t.area()), (0, Some((1024, 512))));
        // Neither tested nor written: no depth attachment, so no target at all.
        set(&mut r, 0x28800, 0);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::NO_TARGET));
        // Z_24 is not admitted.
        set(&mut r, 0x28040, 2);
        set(&mut r, 0x28044, 0);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::DEPTH_FORMAT_UNMAPPED));
    }

    #[test]
    fn a_plane_the_depth_view_makes_read_only_is_not_written() {
        let mut r = Regs::new();
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x28048, (0x1102590000u64 >> 8) as u32);
        set(&mut r, 0x2804C, (0x1102790000u64 >> 8) as u32);
        // Depth test and write, stencil enabled with a REPLACE operation (ZPASS) and a write mask: both planes are written.
        set(&mut r, 0x28800, 2 | 4 | 1);
        set(&mut r, 0x2842C, 3 << 4);
        set(&mut r, 0x28430, 0xFF << 16);
        let f = decode(&r, ColorSelect::of(&r, 0)).unwrap().1;
        assert!(f.z_write && f.s_write);
        // Z_READ_ONLY (DB_DEPTH_VIEW bit 24): the depth plane is tested, not written; the stencil plane still is.
        set(&mut r, 0x28008, 1 << 24);
        let f = decode(&r, ColorSelect::of(&r, 0)).unwrap().1;
        assert!(f.z_test && !f.z_write && f.s_write);
        // STENCIL_READ_ONLY (bit 25): the stencil plane is tested, every operation reads KEEP, depth is written.
        set(&mut r, 0x28008, 1 << 25);
        let f = decode(&r, ColorSelect::of(&r, 0)).unwrap().1;
        assert!(f.z_write && f.s_test && !f.s_write);
        assert_eq!(stencil_control(&r), 0);
        set(&mut r, 0x28008, 0);
        assert_eq!(stencil_control(&r), 3 << 4);
    }

    /// The registers of a draw of the 1-1 frame that samples a stencil plane while it writes it (`texture_is_target:depth_written`): the
    /// back face has its own operations (BACKFACE_ENABLE), every operation ZERO, with write mask 0x80; the front face keeps. The
    /// back faces are not culled (CULL_FRONT only), the colour write mask is empty, depth is tested and not written. The registers
    /// say the stencil plane is written (no read-only view): the named refusal stands, it is a feedback loop the game asks for.
    #[test]
    fn a_back_face_stencil_zero_with_a_write_mask_is_a_stencil_write() {
        let mut r = Regs::new();
        set(&mut r, 0x28040, 0xA000_0183);
        set(&mut r, 0x28044, 0x2000_0181);
        set(&mut r, 0x2801C, (2159 << 16) | 3839);
        set(&mut r, 0x28048, 0x10c7_8800);
        set(&mut r, 0x2804C, 0x10c9_8600);
        set(&mut r, 0x28800, 0x0060_07B3);
        set(&mut r, 0x2842C, 0x0011_1000);
        set(&mut r, 0x28430, 0x0180_C343);
        set(&mut r, 0x28434, 0x0180_C343);
        let f = decode(&r, ColorSelect::of(&r, 0)).unwrap().1;
        assert!(f.s_test && f.s_write && f.z_test && !f.z_write);
        // The front face's operations are all KEEP, the back face's are ZERO.
        assert_eq!(stencil_control(&r) & 0xFFF, 0);
        assert_eq!(stencil_control(&r) >> 12, 0x111);
        // A read-only stencil view is the only register that makes it a read.
        set(&mut r, 0x28008, 1 << 25);
        assert!(!decode(&r, ColorSelect::of(&r, 0)).unwrap().1.s_write);
    }

    #[test]
    fn depth_clears_and_stencil_exports_and_msaa_refuse_by_name() {
        let mut r = Regs::new();
        color0(&mut r);
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28800, 2);
        set(&mut r, 0x2801C, (2159 << 16) | 3839);
        set(&mut r, 0x28000, 1);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::DEPTH_CLEAR_UNSUPPORTED));
        set(&mut r, 0x28000, 0);
        assert!(decode(&r, sel(&r)).unwrap().0.depth.is_some());
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x28800, 1);
        set(&mut r, 0x2880C, 2);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        // Op value export, front face EQUAL: still read.
        set(&mut r, 0x2880C, 4);
        set(&mut r, 0x28800, 1 | (2 << 8));
        assert_eq!(decode(&r, sel(&r)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        // Both faces ALWAYS and every operation KEEP: the exported values are never read, the draw is not refused.
        set(&mut r, 0x2880C, 6);
        set(&mut r, 0x28800, 1 | (1 << 7) | (7 << 8) | (7 << 20));
        assert!(decode(&r, sel(&r)).is_ok());
        // The same with one operation REPLACE_TEST: read again.
        set(&mut r, 0x2842C, 3 << 4);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        set(&mut r, 0x2842C, 0);
        // Back face off: the back face's function field is not the front's, so the proof does not hold.
        set(&mut r, 0x28800, 1 | (7 << 8) | (7 << 20));
        assert_eq!(decode(&r, sel(&r)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        set(&mut r, 0x2880C, 0);
        set(&mut r, 0x28800, 1);
        set(&mut r, 0x28BE0, 2);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::MSAA_UNSUPPORTED));
    }

    #[test]
    fn equal_targets_are_one_pass_group() {
        let mut r = Regs::new();
        color0(&mut r);
        let a = decode(&r, sel(&r)).unwrap().0;
        // A different blend or write mask is state, not identity.
        set(&mut r, 0x28238, 0x7);
        let b = decode(&r, sel(&r)).unwrap().0;
        assert_eq!(a, b);
        set(&mut r, 0x28C60, (0x10bf900000u64 >> 8) as u32);
        assert_ne!(a, decode(&r, sel(&r)).unwrap().0);
    }

    #[test]
    fn attachments_load_and_store_in_the_layout_given() {
        let v = vk::ImageView::null();
        let a = attachment(Some(v), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!((a.load_op, a.store_op, a.image_layout), (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL));
        assert_eq!(attachment(None, vk::ImageLayout::GENERAL).image_view, vk::ImageView::null());
    }
}
