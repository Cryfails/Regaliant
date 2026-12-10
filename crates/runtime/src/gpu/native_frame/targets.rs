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
use crate::gpu::native_pass::direct::part::{scissor_of, stencil_consumed, DsFacts, DsRegs};
use crate::gpu::native_pass::tables;
use crate::gpu::offer_modes::Modes;
use ash::vk;

mod stencil_export;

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
    /// A draw with no attachment whose render area (the game's scissors) is larger than the device's maxFramebufferWidth or
    /// maxFramebufferHeight (VUID-VkRenderingInfo-renderArea-07815 and -07816).
    pub const ATTACHLESS_AREA_OVER_DEVICE: &str = "attachless_area_over_device";
    /// A draw with no attachment has DB_RENDER_CONTROL bits outside 4 to 6 set (a depth or stencil clear, a copy, DECOMPRESS_ENABLE): the
    /// registers act on a depth or stencil surface, and what they do with none bound is not proven, so the draw is not run as a plain one.
    pub const ATTACHLESS_DB_RENDER_CONTROL: &str = "attachless_db_render_control";
    /// The pixel stage exports the stencil test or op value (DB_SHADER_CONTROL bits 1 and 2), stencil is tested, and the stencil
    /// test or an operation reads a reference value (not both faces ALWAYS with every operation KEEP).
    pub const STENCIL_EXPORT_UNSUPPORTED: &str = "stencil_export_unsupported";
    /// The pixel stage exports the stencil test value alone (DB_SHADER_CONTROL bit 1) on a device that offers VK_EXT_shader_stencil_export,
    /// and a stencil operation that Vulkan makes a REPLACE (ONES, REPLACE_TEST, REPLACE_OP, a logic operation as REPLACE) can run with a
    /// nonzero write mask: Vulkan stores the exported reference there, AMD stores the register's op value (or 0xFF).
    pub const STENCIL_EXPORT_REPLACE_OPVAL: &str = "stencil_export_replace_opval";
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
    /// The render area of a draw with no attachment (a rendering instance with no colour, depth or stencil attachment), from the
    /// game's scissors (`attachless_area`). None for every draw that has an attachment, so those draws' equality, and with it their
    /// pass identity, is what it was.
    pub attachless: Option<(u32, u32)>,
}

impl Targets {
    /// Highest written slot + 1 (the colour attachment count of the rendering, interior holes included).
    pub fn color_count(&self) -> usize {
        self.colors.iter().rposition(Option::is_some).map_or(0, |i| i + 1)
    }

    /// The render area: the smallest attachment extent (all of a draw's attachments have the pass's size), or, for a draw with no
    /// attachment, the area its scissors give (`attachless_area`).
    pub fn area(&self) -> Option<(u32, u32)> {
        let sizes = self.colors.iter().flatten().map(|c| (c.width, c.height)).chain(self.depth.map(|d| (d.width, d.height)));
        sizes.reduce(|a, b| (a.0.min(b.0), a.1.min(b.1))).or(self.attachless)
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
fn depth_of(regs: &Regs, modes: &Modes) -> Result<(Option<DepthTarget>, DsFacts), &'static str> {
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
    // A plane the draw only bounds-tests is still bound: the depth bounds test reads the stored depth (Vulkan, Fragment Operations: it
    // is skipped only with no depth attachment), and DEPTH_BOUNDS_ENABLE is independent of Z_ENABLE (PAL `SetupDbDepthControl`).
    let bounds_only = has_depth && ctx(regs, 0x28800) & (1 << 3) != 0;
    if !(facts.z_test || facts.s_test || facts.z_write || facts.s_write || bounds_only) {
        return Ok((None, facts));
    }
    // The exported test and op values reach a result only through the stencil test and its operations. With both faces
    // comparing ALWAYS and every operation KEEP (`stencil_consumed` false, the same case the native part proves), neither value
    // is read and the stencil planes and the test outcome are those of the game's words whatever the shader exports.
    // Otherwise the form is the device's (`Modes::stencil_export`: the export kept where VK_EXT_shader_stencil_export is offered, dropped
    // for every program where it is not: `Spec::stencil_dropped`, one module per program on a device, never decided by this draw's state)
    // and `stencil_export::decide` runs the draw or refuses it by name: the test value export alone is `FragStencilRefEXT` and exact when no
    // operation that can run stores the reference; the op value export, a device without the extension and a REPLACE are named refusals.
    let shader_control = ctx(regs, 0x2880C);
    if facts.s_test && shader_control & 6 != 0 && stencil_consumed(ctx(regs, 0x28800), stencil_control(regs)) {
        let dctl = ctx(regs, 0x28800);
        // The draw's own words for `drawstate::stencil` (`draw::record`): the bounds bit from the planes bound.
        let stencil_dctl = (dctl & !(1 << 3)) | (u32::from(tests_can_reject_of(dctl, has_depth, stencil).bounds) << 3);
        let words = stencil_export::Words { shader_control, dctl: stencil_dctl, sctl: stencil_control(regs), refm: facts.refm, refm_bf: facts.refm_bf, z_test: facts.z_test };
        stencil_export::decide(&words, modes.stencil_export)?;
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

/// The scissor rectangles of a draw as `scissor_of` takes them: the (top-left, bottom-right) words of PA_SC_SCREEN_SCISSOR (0x28030),
/// the window (0x28204), generic (0x28240) and viewport-0 (0x28250) scissors, and whether the viewport scissor counts
/// (PA_SC_MODE_CNTL_0 bit 1). The one place a draw's scissor words are read.
pub(in crate::gpu) fn scissor_words(regs: &Regs) -> ([(u32, u32); 4], bool) {
    let rect_of = |tl: u32, br: u32| (ctx(regs, tl), ctx(regs, br));
    let vport = ctx(regs, 0x28A48) & 2 != 0;
    ([rect_of(0x28030, 0x28034), rect_of(0x28204, 0x28208), rect_of(0x28240, 0x28244), if vport { rect_of(0x28250, 0x28254) } else { (0, 0) }], vport)
}

/// The largest coordinate PA_SC_SCREEN_SCISSOR_BR holds: its X and Y fields are 16 bits wide (PAL, `gfx9_plus_merged_registers.h`
/// `PA_SC_SCREEN_SCISSOR_BR`, BR_X and BR_Y), the bound the screen scissor starts from when nothing narrower is programmed.
const SCISSOR_MAX: u32 = 65535;

/// The render area of a draw that has no attachment: Vulkan's `renderArea` is at offset 0 and its extent is the bottom-right of the
/// intersection of the game's enabled scissors (`scissor_of`, the same rectangles the draw's own scissor state is made from), from the
/// 16-bit field maximum. Rendering is restricted to the render area (Vulkan, `VkRenderingInfo`), so an area at least the scissor's
/// bottom-right loses no pixel the scissor would keep, and the draw's own scissor does the clipping inside it. An empty scissor gives a
/// zero or negative corner: the draw records nothing (`Recorded::Nothing`) and the area is never begun.
pub(in crate::gpu) fn attachless_area(regs: &Regs) -> (u32, u32) {
    let (rects, vport) = scissor_words(regs);
    let s = scissor_of(rects, vport, (SCISSOR_MAX, SCISSOR_MAX));
    (s.2.max(0) as u32, s.3.max(0) as u32)
}

/// The depth and stencil tests of a draw that can discard a fragment, for the planes its rendering instance binds
/// (`Targets::depth`). Vulkan (Fragment Operations): "If the depth bounds test is disabled, or if there is no depth attachment, the
/// coverage mask is unmodified by this operation"; "If there is no depth attachment then the depth test is skipped"; the stencil test
/// likewise leaves the coverage mask unmodified with no stencil attachment. A plane that is not bound therefore tests nothing, whatever
/// DB_DEPTH_CONTROL asks (AMD's own driver programs a null depth view with DB_Z_INFO and DB_STENCIL_INFO invalid and builds
/// DB_DEPTH_CONTROL from the depth-stencil state alone, PAL `gfx9UniversalCmdBuffer.cpp` `WriteNullDepthTarget` and
/// `gfx9DepthStencilState.cpp` `SetupDbDepthControl`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rejects {
    /// The depth test is on and its compare is not ALWAYS.
    pub depth: bool,
    /// The depth bounds test is on.
    pub bounds: bool,
    /// The stencil test is on and a face's compare is not ALWAYS (or the back face is not known to compare ALWAYS).
    pub stencil: bool,
}

impl Rejects {
    /// Whether any test can discard a fragment.
    pub fn any(self) -> bool {
        self.depth || self.bounds || self.stencil
    }
}

/// DB_DEPTH_CONTROL (PAL `gfx9_plus_merged_registers.h`, `DB_DEPTH_CONTROL`): STENCIL_ENABLE bit 0, Z_ENABLE bit 1, DEPTH_BOUNDS_ENABLE
/// bit 3, ZFUNC bits 6:4 (FRAG_ALWAYS = 7), BACKFACE_ENABLE bit 7, STENCILFUNC bits 10:8 and STENCILFUNC_BF bits 22:20 (REF_ALWAYS = 7).
/// With both stencil functions ALWAYS and BACKFACE_ENABLE set, the stencil compare passes for every face; with BACKFACE_ENABLE clear
/// the meaning of STENCILFUNC_BF is not proven here (PAL always sets the bit), so the test stays one that may reject. Pure.
pub fn tests_can_reject_of(dctl: u32, has_depth: bool, has_stencil: bool) -> Rejects {
    const STENCIL_ALWAYS_BOTH: u32 = 0x0070_0780;
    Rejects {
        depth: has_depth && dctl & 2 != 0 && (dctl >> 4) & 7 != 7,
        bounds: has_depth && dctl & (1 << 3) != 0,
        stencil: has_stencil && dctl & 1 != 0 && dctl & STENCIL_ALWAYS_BOTH != STENCIL_ALWAYS_BOTH,
    }
}

/// `tests_can_reject_of` for the planes the draw's `Targets` binds (none: nothing can reject).
pub fn tests_can_reject(dctl: u32, t: &Targets) -> Rejects {
    let (has_depth, has_stencil) = t.depth.map_or((false, false), |d| (d.has_depth, d.has_stencil));
    tests_can_reject_of(dctl, has_depth, has_stencil)
}

/// The attachments of a draw and its depth and stencil decision. Errors are hole names. A draw with no colour slot and no depth or
/// stencil plane to test or write is no refusal: it renders with no attachment (`Targets::attachless`).
pub(in crate::gpu) fn decode(regs: &Regs, sel: ColorSelect) -> Result<(Targets, DsFacts), &'static str> {
    decode_with(regs, sel, crate::gpu::offer_modes::current())
}

/// `decode` under the modes of a device (the device's: `offer_modes::current`; a test's: a made-up report's).
pub(in crate::gpu) fn decode_with(regs: &Regs, sel: ColorSelect, modes: &Modes) -> Result<(Targets, DsFacts), &'static str> {
    // MSAA: PA_SC_AA_CONFIG (0x28BE0) MSAA_NUM_SAMPLES in bits 2:0.
    if ctx(regs, 0x28BE0) & 7 != 0 {
        return Err(refusal::MSAA_UNSUPPORTED);
    }
    let colors = colors_of(regs, sel)?;
    let (depth, facts) = depth_of(regs, modes)?;
    let mut t = Targets { colors, depth, attachless: None };
    match t.area() {
        Some((w, h)) => {
            if w == 0 || h == 0 || w > 16384 || h > 16384 {
                return Err(refusal::TARGET_SIZE);
            }
        }
        // (One sample: the MSAA refusal above is the only sample count a draw has, so the instance's is one.)
        None => {
            // DB_RENDER_CONTROL (0x28000): only bits 4 to 6 (RESUMMARIZE_ENABLE, STENCIL_COMPRESS_DISABLE, DEPTH_COMPRESS_DISABLE) are
            // left out of the clears, copies and DECOMPRESS_ENABLE (the set `inert_regs` calls effects, AMD field names, gc_10_1_0_sh_mask.h).
            if ctx(regs, 0x28000) & !0x70 != 0 {
                return Err(refusal::ATTACHLESS_DB_RENDER_CONTROL);
            }
            t.attachless = Some(attachless_area(regs));
        }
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

    /// The game's screen scissor, 0 to `w` by `h`.
    fn screen_scissor(r: &mut Regs, w: u32, h: u32) {
        set(r, 0x28030, 0);
        set(r, 0x28034, (h << 16) | w);
    }

    /// A draw with no slot written and no plane bound renders with no attachment: no refusal, an area from the scissors.
    fn attachless(r: &Regs, sel: ColorSelect) -> Targets {
        let (t, _) = decode(r, sel).unwrap();
        assert_eq!((t.color_count(), t.depth, t.first_base()), (0, None, None));
        t
    }

    #[test]
    fn the_old_cores_slot_rule_holds() {
        let mut r = Regs::new();
        color0(&mut r);
        screen_scissor(&mut r, 3840, 2160);
        // The pixel stage exports no MRT 0: no slot, so no attachment.
        assert_eq!(attachless(&r, ColorSelect::of(&r, 0)).area(), Some((3840, 2160)));
        // SPI_SHADER_COL_FORMAT of slot 0 is zero: no slot.
        set(&mut r, 0x28714, 0);
        assert_eq!(attachless(&r, sel(&r)).attachless, Some((3840, 2160)));
        set(&mut r, 0x28714, 4);
        // The target mask names no channel: no slot.
        set(&mut r, 0x28238, 0);
        attachless(&r, sel(&r));
        set(&mut r, 0x28238, 0xF);
        // Colour disabled by CB_COLOR_CONTROL.MODE 0.
        set(&mut r, 0x28808, 0x00CC0000);
        attachless(&r, sel(&r));
        // A metadata mode is refused by name.
        set(&mut r, 0x28808, 0x00CC0030);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::CB_MODE_UNSUPPORTED));
        // CB_NORMAL with a written slot has its attachment and no attachless area.
        set(&mut r, 0x28808, 0x00CC0010);
        let (t, _) = decode(&r, sel(&r)).unwrap();
        assert_eq!((t.color_count(), t.attachless), (1, None));
    }

    #[test]
    fn a_draw_with_no_attachment_takes_its_area_from_the_scissors() {
        let mut r = Regs::new();
        // The title's two draws: DB_DEPTH_CONTROL 0x007007f3 (stencil and Z enabled, every compare ALWAYS), no plane bound, 3840x2160.
        set(&mut r, 0x28800, 0x007007f3);
        screen_scissor(&mut r, 3840, 2160);
        let (t, f) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert_eq!((t.colors, t.depth, t.attachless, t.area()), ([None; MAX_COLOR], None, Some((3840, 2160)), Some((3840, 2160))));
        assert!(!(f.has_z || f.has_s || f.z_test || f.s_test));
        // The bottom-right of the intersection of the enabled scissors: a narrower window scissor, then generic, then viewport 0 (only
        // with PA_SC_MODE_CNTL_0 bit 1).
        set(&mut r, 0x28204, 0);
        set(&mut r, 0x28208, (1000 << 16) | 2000);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.area(), Some((2000, 1000)));
        set(&mut r, 0x28240, (10 << 16) | 10);
        set(&mut r, 0x28244, (900 << 16) | 1500);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.area(), Some((1500, 900)));
        set(&mut r, 0x28250, 0);
        set(&mut r, 0x28254, (500 << 16) | 600);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.area(), Some((1500, 900)), "viewport 0 scissor counts only with its enable");
        set(&mut r, 0x28A48, 2);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.area(), Some((600, 500)));
        // Nothing programmed: the starting bound, the 16-bit field maximum (the device limit refuses it by name where it is over).
        let r = Regs::new();
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.attachless, Some((65535, 65535)));
        // Two scissors that do not meet: the corner is the smaller one's and the draw's own scissor is empty (it records nothing).
        let mut r = Regs::new();
        set(&mut r, 0x28204, 0);
        set(&mut r, 0x28208, (1 << 16) | 1);
        set(&mut r, 0x28240, 0x0003_0003);
        set(&mut r, 0x28244, 0x0005_0005);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.attachless, Some((1, 1)));
    }

    #[test]
    fn a_draw_with_no_attachment_and_db_render_control_effect_bits_refuses_by_name() {
        let mut r = Regs::new();
        screen_scissor(&mut r, 3840, 2160);
        // Bits 4 to 6 only (the title's resummarize word 0x10 among them) leave it a plain draw.
        for word in [0u32, 0x10, 0x20, 0x40, 0x70] {
            set(&mut r, 0x28000, word);
            assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok(), "DB_RENDER_CONTROL {word:#x}");
        }
        // A clear, a copy, a centroid or sample copy, DECOMPRESS_ENABLE: refused by name with no plane bound.
        for bit in [0x1u32, 0x2, 0x4, 0x8, 0x80, 0x100, 0x1000] {
            set(&mut r, 0x28000, 0x10 | bit);
            assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::ATTACHLESS_DB_RENDER_CONTROL), "DB_RENDER_CONTROL {:#x}", 0x10 | bit);
        }
        // Must change nothing for a draw with an attachment: the word is read as it was (a written colour slot).
        color0(&mut r);
        set(&mut r, 0x28000, 0x1000);
        assert!(decode(&r, sel(&r)).is_ok());
    }

    #[test]
    fn two_draws_with_one_attachless_area_are_one_pass_and_another_area_is_another() {
        let mut r = Regs::new();
        screen_scissor(&mut r, 3840, 2160);
        let a = decode(&r, ColorSelect::of(&r, 0)).unwrap().0;
        assert_eq!(a, decode(&r, ColorSelect::of(&r, 0)).unwrap().0);
        screen_scissor(&mut r, 1920, 1080);
        assert_ne!(a, decode(&r, ColorSelect::of(&r, 0)).unwrap().0);
        // A draw with an attachment never carries one, so the targets of such draws compare as they did.
        color0(&mut r);
        assert_eq!(decode(&r, sel(&r)).unwrap().0.attachless, None);
    }

    /// Every combination of the planes bound and DB_DEPTH_CONTROL: the tests that can reject (`tests_can_reject_of`).
    #[test]
    fn the_tests_that_can_reject_follow_the_planes_bound() {
        let always = |f: u32| (f << 8) | (f << 20);
        for (has_depth, has_stencil) in [(false, false), (true, false), (false, true), (true, true)] {
            for stencil_en in [0u32, 1] {
                for z_en in [0u32, 2] {
                    for bounds in [0u32, 8] {
                        for zfunc in 0..8u32 {
                            for back in [0u32, 0x80] {
                                for sfunc in [7u32, 3] {
                                    for sfunc_bf in [7u32, 3] {
                                        let dctl = stencil_en | z_en | bounds | (zfunc << 4) | back | (sfunc << 8) | (sfunc_bf << 20);
                                        let got = tests_can_reject_of(dctl, has_depth, has_stencil);
                                        let want = Rejects {
                                            depth: has_depth && z_en != 0 && zfunc != 7,
                                            bounds: has_depth && bounds != 0,
                                            stencil: has_stencil && stencil_en != 0 && !(back != 0 && sfunc == 7 && sfunc_bf == 7),
                                        };
                                        assert_eq!(got, want, "dctl {dctl:#x} depth {has_depth} stencil {has_stencil}");
                                        if !has_depth && !has_stencil {
                                            assert!(!got.any(), "no plane bound: nothing can reject, dctl {dctl:#x}");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Both stencil functions ALWAYS with the back face on: cannot reject. The back face off: not proven.
        assert!(!tests_can_reject_of(1 | 0x80 | always(7), false, true).any());
        assert!(tests_can_reject_of(1 | always(7), false, true).stencil);
        // The title's two draws: every enable bit set, no plane.
        assert!(!tests_can_reject_of(0x007007f3, false, false).any());
        // The same word over bound planes: ZFUNC ALWAYS, bounds off, both stencil functions ALWAYS with the back face on.
        assert!(!tests_can_reject_of(0x007007f3, true, true).any());
        // With the depth bounds bit (bit 3) set it can reject through the bounds, whatever the planes.
        assert_eq!(tests_can_reject_of(0x007007fb, true, true), Rejects { depth: false, bounds: true, stencil: false });
    }

    #[test]
    fn the_tests_that_can_reject_read_the_targets_planes() {
        let mut r = Regs::new();
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x28048, (0x1102590000u64 >> 8) as u32);
        set(&mut r, 0x2804C, (0x1102790000u64 >> 8) as u32);
        set(&mut r, 0x28800, 1 | 2 | (3 << 4));
        let (t, _) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert_eq!(tests_can_reject(ctx(&r, 0x28800), &t), Rejects { depth: true, bounds: false, stencil: true });
        // The same register word with no plane bound.
        let (t, _) = decode(&Regs::new(), ColorSelect::of(&Regs::new(), 0)).unwrap();
        assert!(!tests_can_reject(1 | 2 | (3 << 4) | 8, &t).any());
    }

    #[test]
    fn a_plane_only_bounds_tested_stays_bound() {
        let mut r = Regs::new();
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x28048, (0x1102590000u64 >> 8) as u32);
        // Z_ENABLE clear, ZFUNC ALWAYS, depth bounds on: the plane is bound, tested by the bounds only.
        set(&mut r, 0x28800, 8 | (7 << 4));
        let (t, f) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert!(t.depth.is_some() && !f.z_test && !f.z_write, "{t:?} {f:?}");
        assert_eq!(tests_can_reject(ctx(&r, 0x28800), &t), Rejects { depth: false, bounds: true, stencil: false });
        // Bounds off: the plane is dropped, as before, and the draw has no attachment.
        set(&mut r, 0x28800, 7 << 4);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.depth, None);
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
        // Neither tested nor written: no depth attachment, so no attachment at all (an attachless pass).
        set(&mut r, 0x28800, 0);
        set(&mut r, 0x28034, (512 << 16) | 1024);
        let (t, _) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert_eq!((t.depth, t.area()), (None, Some((1024, 512))));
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
        // The test value export alone, the stencil test reading it (NEVER on both faces): `FragStencilRefEXT` where the device offers the
        // extension, refused by name where it does not.
        set(&mut r, 0x2880C, 2);
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(false)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        // Op value export, front face EQUAL: no source for its channel, refused on every device.
        set(&mut r, 0x2880C, 4);
        set(&mut r, 0x28800, 1 | (2 << 8));
        for offered in [true, false] {
            assert_eq!(decode_with(&r, sel(&r), &modes_offering(offered)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        }
        // Both faces ALWAYS and every operation KEEP: the exported values are never read, the draw is not refused.
        set(&mut r, 0x2880C, 6);
        set(&mut r, 0x28800, 1 | (1 << 7) | (7 << 8) | (7 << 20));
        for offered in [true, false] {
            assert!(decode_with(&r, sel(&r), &modes_offering(offered)).is_ok());
        }
        // The same with one operation REPLACE_TEST: read again (both bits: the op value export is refused).
        set(&mut r, 0x2842C, 3 << 4);
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(true)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        // The test value alone with the write mask clear: REPLACE writes no bit, the draw runs; with a write mask it is the named refusal.
        set(&mut r, 0x2880C, 2);
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        set(&mut r, 0x28430, 0xFF << 16);
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(true)), Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL));
        set(&mut r, 0x28430, 0);
        set(&mut r, 0x2880C, 6);
        set(&mut r, 0x2842C, 0);
        // Back face off: the back face's function field is not the front's, so the proof does not hold.
        set(&mut r, 0x28800, 1 | (7 << 8) | (7 << 20));
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(true)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        set(&mut r, 0x2880C, 0);
        set(&mut r, 0x28800, 1);
        set(&mut r, 0x28BE0, 2);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::MSAA_UNSUPPORTED));
    }

    /// The modes of a made-up device report that does or does not offer VK_EXT_shader_stencil_export (the rest as the report gives it).
    fn modes_offering(stencil_export: bool) -> Modes {
        use crate::gpu::offer::{Offer, Report};
        let mut report = Report::everything();
        if !stencil_export {
            report.extensions.remove("VK_EXT_shader_stencil_export");
        }
        crate::gpu::offer_modes::modes(&Offer::from_report(report), &crate::gpu::spirv_code::FloatFacts::NONE)
    }

    /// The registers of a draw with a depth and stencil plane: DB_SHADER_CONTROL, DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_DEPTH_VIEW,
    /// DB_STENCILREFMASK and _BF.
    fn stencil_draw(dsc: u32, dctl: u32, sctl: u32, view: u32, refm: u32, refm_bf: u32) -> Regs {
        let mut r = Regs::new();
        color0(&mut r);
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (2159 << 16) | 3839);
        set(&mut r, 0x2880C, dsc);
        set(&mut r, 0x28800, dctl);
        set(&mut r, 0x2842C, sctl);
        set(&mut r, 0x28008, view);
        set(&mut r, 0x28430, refm);
        set(&mut r, 0x28434, refm_bf);
        r
    }

    /// The draw that consumes the exported stencil reference, in every state with no operation that stores a reference: every value of the
    /// two export bits (and the bits around them) against every stencil state (no plane, test off, a compare that reads the reference,
    /// ALWAYS with every operation KEEP, a read-only stencil view, with an operation REPLACE on a clear write mask). The op value export and
    /// a device without the extension are refused by name (`stencil_export_unsupported`); the test value export alone on a device that
    /// offers it runs; a draw whose program exports no stencil value is never refused for it, whatever the state and the device.
    #[test]
    fn a_draw_that_consumes_the_exported_reference_refuses_by_name_or_runs_by_the_device_and_the_bits() {
        const ENABLE: u32 = 1;
        const ALWAYS: u32 = ENABLE | 1 << 7 | 7 << 8 | 7 << 20;
        const EQUAL: u32 = ENABLE | 1 << 7 | 2 << 8 | 7 << 20;
        const REPLACE_TEST: u32 = 3 << 4;
        // (DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_DEPTH_VIEW, plane, whether the reference is read)
        let states = [
            (0, 0, 0, true, false),
            (2 | 4, 0x321, 0, true, false),
            (ENABLE, 0, 0, true, true),
            (EQUAL, 0, 0, true, true),
            (ALWAYS, 0, 0, true, false),
            (ALWAYS, REPLACE_TEST, 0, true, true),
            (ALWAYS, REPLACE_TEST << 12, 0, true, true),
            (ENABLE | 7 << 8 | 7 << 20, 0, 0, true, true),
            (ALWAYS, REPLACE_TEST, 1 << 25, true, false),
            (EQUAL, REPLACE_TEST, 1 << 25, true, true),
        ];
        let (offered, withheld) = (modes_offering(true), modes_offering(false));
        for dsc in [0u32, 1, 2, 4, 6, 3, 7, 1 << 6, 1 << 12, 2 | 1 << 12, 6 | 1 << 6 | 1 << 7, 0x10, 0x52, 0x810] {
            let exports = dsc & 6 != 0;
            for (dctl, sctl, view, plane, reads) in states {
                let mut r = stencil_draw(dsc, dctl, sctl, view, 0, 0);
                set(&mut r, 0x28044, u32::from(plane));
                let enabled = dctl & ENABLE != 0;
                for (name, modes) in [("offered", &offered), ("withheld", &withheld)] {
                    let out = decode_with(&r, sel(&r), modes).map(|_| ());
                    let refused = exports && enabled && reads && (dsc & 4 != 0 || name == "withheld");
                    assert_eq!(out, if refused { Err(refusal::STENCIL_EXPORT_UNSUPPORTED) } else { Ok(()) }, "{name} dsc {dsc:#x} dctl {dctl:#x} sctl {sctl:#x} view {view:#x}");
                }
            }
        }
    }

    /// The test value export alone on a device that offers the extension: the draw runs unless an operation that can run stores the
    /// reference. Every selector of every operation (the 16 values of the field), in each of the three events, on the front face and on the
    /// back face (own, and the front's copied), under every compare function (which events can run), a depth test that can and cannot
    /// fail, three write masks and three op values: the refusal is exactly a Vulkan REPLACE (by the draw's own stencil decision,
    /// `drawstate::stencil`) that runs under a nonzero write mask; a program that exports nothing runs in every one of them.
    #[test]
    fn the_test_value_export_alone_runs_unless_an_operation_stores_the_reference() {
        use super::super::drawstate as ds;
        const ENABLE: u32 = 1;
        let offered = modes_offering(true);
        let mut refused_count = 0u32;
        let mut ran_count = 0u32;
        for back_on in [false, true] {
            for func in 0..8u32 {
                // The depth test: off, on with ALWAYS (cannot fail), on with LESS (can fail).
                for zmode in 0..3u32 {
                    for sel_v in 0..16u32 {
                        for slot in 0..3u32 {
                            for write in [0u32, 0x0F, 0xFF] {
                                for opv in [0u32, 0x0F, 0xFF] {
                                    let ops = sel_v << (4 * slot);
                                    // The face under test is the front (back off: the back is its copy) or the back (the front all KEEP).
                                    let faces: &[(u32, u32)] = if back_on { &[(ops, 0), (0, ops << 12)] } else { &[(ops, 0)] };
                                    for &(front_ops, back_ops) in faces {
                                        let sctl = front_ops | back_ops;
                                        let (dctl, refm, refm_bf) = {
                                            // front function `func`, back function `func` too, so both faces can run the same events
                                            let z = [0, 2 | (7 << 4), 2 | (1 << 4)][zmode as usize];
                                            let base = ENABLE | z | (func << 8) | if back_on { (1 << 7) | (func << 20) } else { 0 };
                                            (base, (write << 16) | (opv << 24), (write << 16) | (opv << 24))
                                        };
                                        let r = stencil_draw(2, dctl, sctl, 0, refm, refm_bf);
                                        let got = decode_with(&r, sel(&r), &offered).map(|_| ());
                                        let silent = stencil_draw(0, dctl, sctl, 0, refm, refm_bf);
                                        assert!(decode_with(&silent, sel(&silent), &offered).is_ok(), "no export: sel {sel_v}");
                                        // Oracle: the draw's own mapping, and the events that can run.
                                        let bounds = false;
                                        let stencil_dctl = (dctl & !(1 << 3)) | (u32::from(bounds) << 3);
                                        let z_test = zmode > 0;
                                        let words = ds::stencil(stencil_dctl, sctl, refm, refm_bf, true, z_test);
                                        let depth_can_fail = zmode == 2;
                                        let reach = [func != 7, func != 0, func != 0 && depth_can_fail];
                                        let consumed = crate::gpu::native_pass::direct::part::stencil_consumed(dctl, sctl);
                                        let stores = |face: &crate::gpu::native_pass::direct::part::StencilWords| {
                                            let (f, p, zf, _) = face.ops;
                                            face.write_mask != 0 && [f, p, zf].iter().zip(reach).any(|(&o, on)| on && o == vk::StencilOp::REPLACE)
                                        };
                                        match (&words, consumed) {
                                            (_, false) => assert_eq!(got, Ok(()), "not consumed: sel {sel_v}"),
                                            (Ok(w), true) => {
                                                let expect = w.iter().any(stores);
                                                assert_eq!(got, if expect { Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL) } else { Ok(()) },
                                                    "sel {sel_v} slot {slot} func {func} z {zmode} back {back_on} write {write:#x} opv {opv:#x} face ops {front_ops:#x}/{back_ops:#x}");
                                                if expect { refused_count += 1 } else { ran_count += 1 }
                                            }
                                            // The draw's own stencil decision refuses this state by its name; the export decision may name it first.
                                            (Err(_), true) => {
                                                assert!(got == Ok(()) || got == Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL), "{got:?}");
                                                // The selectors that are REPLACE on their own (ONES, REPLACE_TEST, REPLACE_OP) are named whenever they can run.
                                                let any_replace = [front_ops, if back_on { back_ops >> 12 } else { front_ops }].iter().any(|o| (2..=4).contains(&((o >> (4 * slot)) & 0xF)));
                                                if any_replace && reach[slot as usize] && write != 0 {
                                                    assert_eq!(got, Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL), "sel {sel_v}");
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Both outcomes were exercised (the loops reach REPLACE under a mask and KEEP, INCR, INVERT and the rest).
        assert!(refused_count > 100 && ran_count > 100, "{refused_count} {ran_count}");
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
