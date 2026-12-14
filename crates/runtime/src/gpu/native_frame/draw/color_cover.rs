//! Colour slots a draw is proved to overwrite whole: their load is `DONT_CARE` (piece fixm6a1, strict root A part 2).
//!
//! Vulkan (Render Pass, Load Operations): "VK_ATTACHMENT_LOAD_OP_DONT_CARE specifies that the previous contents within the area
//! need not be preserved; the contents of the attachment will be poison inside the render area". A draw that writes every channel
//! of every sample of the whole render area, and whose result does not depend on the old bytes, leaves no poison behind, and the
//! PS5's result (the old bytes overwritten) is the same. So the target needs no refill. The proof must cover EVERY state that can
//! keep an old destination byte; a state this file does not prove keeps today's load (a census name, never a refusal).
//!
//! Each fact below is one `name` of this module. The draw's own cover rectangle is `coverproof::must_rect` through
//! `draw.rs::cover_of` (draw kind, vertex positions, kill, rasterizer discard, alpha to coverage, logic op, polygon mode,
//! sample mask, topology, cull, w, clip z, scissor, viewport and render area), and `coverproof::prove_pixel` (no EXEC write but
//! `s_wqm_b64` and a copy restore, no branch but a forward `s_cbranch_execz`), so the translator's own discard (an `OpKill` at
//! a VM export, only for inactive lanes) can never fire on a live lane.
//!
//! Cost: nothing per draw; one `prove` at the open of a rendering instance that has an uncleared bound colour slot. The register
//! facts are about 25 compares; `cover_of` is at most six vertex evaluations (the depth path's proof is reused when it was made).

use crate::gpu::native_frame::coverproof::{Pixel, StageCover};
use crate::gpu::native_frame::images::CoverRect;
use crate::gpu::native_frame::regs::Regs;
use crate::gpu::native_frame::targets::{ColorSelect, Targets, ctx};
use crate::gpu::native_pass::direct::part::EmitState;
use ash::vk;

use super::reads;

pub(super) fn intersection(a: CoverRect, b: CoverRect) -> Option<CoverRect> {
    let rect = (a.0.max(b.0), a.1.max(b.1), a.2.min(b.2), a.3.min(b.3));
    (rect.0 < rect.2 && rect.1 < rect.3).then_some(rect)
}

/// Guarantees apply only inside reach, in the original mip coordinates.
pub(super) fn write_coverage(
    proof: super::super::images::Must, reach: CoverRect, extent: (u32, u32),
) -> super::super::resource::Coverage {
    use super::super::{images::Must, resource::Coverage};
    match proof {
        Must::Nothing => Coverage::None,
        Must::Whole => Coverage::Whole,
        Must::Rect { rect, extent: proof_extent } if proof_extent == extent => match intersection(rect, reach) {
            Some(clipped) if clipped == reach => Coverage::Whole,
            Some(rect) => Coverage::Texels { rect, extent },
            None => Coverage::None,
        },
        Must::Rect { .. } => Coverage::None,
    }
}

#[cfg(test)]
#[test]
fn draw_receipt_clips_proven_texels_to_reach() {
    use super::super::{images::Must, resource::Coverage};

    let extent = (16, 16);
    let proof = Must::Rect { rect: (1, 2, 5, 7), extent };
    assert_eq!(write_coverage(proof, (3, 3, 4, 4), extent), Coverage::Whole);
    assert_eq!(write_coverage(proof, (3, 3, 8, 8), extent),
        Coverage::Texels { rect: (3, 3, 5, 7), extent });
    assert_eq!(write_coverage(proof, (5, 3, 8, 8), extent), Coverage::None);
    assert_eq!(write_coverage(proof, (3, 3, 8, 8), (8, 8)), Coverage::None);
    assert_eq!(write_coverage(Must::Nothing, (3, 3, 8, 8), extent), Coverage::None);
}

pub(in crate::gpu::native_frame) mod name {
    pub const PROVED: &str = "color_cover_proved";
    pub const TAINTED: &str = "color_cover_tainted";
    pub const EXPORT: &str = "color_cover_export";
    pub const DEPTH_STENCIL_TEST: &str = "color_cover_depth_stencil_test";
    pub const CB_MODE: &str = "color_cover_cb_mode";
    pub const DB_RENDER_CONTROL: &str = "color_cover_db_render_control";
    pub const SHADER_MASK: &str = "color_cover_shader_mask";
    pub const USER_CLIP: &str = "color_cover_user_clip";
    pub const LAYERED: &str = "color_cover_layered";
    pub const SAMPLES: &str = "color_cover_samples";
    pub const LOGIC_OP: &str = "color_cover_logic_op";
    pub const BLEND: &str = "color_cover_blend";
    pub const WRITE_MASK: &str = "color_cover_write_mask";
    pub const FEEDBACK: &str = "color_cover_feedback";
    pub const AREA: &str = "color_cover_area";
}

/// The colour slots one draw is proved to overwrite, and the rectangle it covers (the render area must lie inside it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct Overwrite {
    /// Bit i: slot i is proved overwritten.
    pub slots: u8,
    pub cover: CoverRect,
}

impl Overwrite {
    /// Nothing proved: every slot keeps the load the ledger decides.
    pub const NONE: Overwrite = Overwrite { slots: 0, cover: (0, 0, 0, 0) };

    pub fn has(&self, slot: usize) -> bool {
        self.slots & (1 << slot) != 0
    }

    /// Whether the rectangle lies inside the proved cover.
    pub fn holds(&self, r: CoverRect) -> bool {
        self.cover.0 <= r.0 && self.cover.1 <= r.1 && self.cover.2 >= r.2 && self.cover.3 >= r.3
    }
}

/// Before binding, only whole cells are candidates for replacing an old
/// allocation. A smaller render area may still earn DONT_CARE after binding.
pub(super) fn replacement_slots(
    draw: &Draw<'_>, outputs: u8, cover: impl FnOnce() -> Result<reads::Rect, &'static str>,
) -> u8 {
    let slots: [Option<Slot>; 8] = std::array::from_fn(|index| {
        let target = draw.tgt.colors[index]?;
        (outputs & (1 << index) != 0 && !target.volume && target.swz == 0 && draw.tgt.raster.samples == 1
            && draw.needed == (0, 0, target.width, target.height))
            .then_some(Slot { index, image: vk::Image::null(), format: target.format })
    });
    if draw.tainted { return 0; }
    let Ok(pixel) = draw_facts(draw.regs, draw.state, draw.tgt, draw.pixel, draw.writes_sample_mask) else { return 0 };
    let eligible = slots.into_iter().flatten().fold(0, |mask, slot| {
        if slot_facts(draw.regs, draw.state, draw.sel, pixel, slot, false).is_ok() {
            mask | (1 << slot.index)
        } else {
            mask
        }
    });
    if eligible == 0 { return 0; }
    let Ok((x0, y0, x1, y1)) = cover() else { return 0 };
    let (l, t, r, b) = draw.needed;
    if x0 <= i64::from(l) && y0 <= i64::from(t) && x1 >= i64::from(r) && y1 >= i64::from(b) {
        eligible
    } else {
        0
    }
}

/// One bound, uncleared colour slot of the instance.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct Slot {
    pub index: usize,
    pub image: vk::Image,
    pub format: vk::Format,
}

/// What `prove` tells: the overwrite, the draw-level outcome name, and for each slot the name of why it was not proved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct Proof {
    pub overwrite: Overwrite,
    /// Separate from whole-cell coverage. The caller must prove the failed
    /// LOAD is of a fresh, single-cell target before discarding old alpha.
    pub rgb: bool,
    pub draw: &'static str,
    pub slots: [Option<&'static str>; 8],
}

/// A register's word, or none when the register has not been written (a fact read from an unproven register proves nothing).
fn word(regs: &Regs, addr: u32) -> Option<u32> {
    regs.proven_addr(addr).then(|| ctx(regs, addr))
}

/// The facts of the draw that hold for every slot (1 to 10 of the plan): the pixel program, the depth and stencil tests, the
/// register modes, the clips, the layers and the samples. Returns the pixel program's export record.
pub(in crate::gpu::native_frame) fn draw_facts<'a>(
    regs: &Regs, state: &EmitState, tgt: &Targets, pixel: Option<&'a StageCover>, writes_sample_mask: bool,
) -> Result<&'a Pixel, &'static str> {
    // Vulkan Fragment Operations: with no fragment shader "poison may be written to all color attachment outputs".
    let pixel = match pixel {
        Some(StageCover::Pixel(Ok(p))) => p,
        _ => return Err(name::EXPORT),
    };
    // A failed depth, stencil or bounds test keeps the old pixel (Vulkan Fragment Operations: the fragment is discarded).
    if reads::can_discard(state, tgt) {
        return Err(name::DEPTH_STENCIL_TEST);
    }
    // Vulkan has no logic op that is proved blind to a poison destination (CLEAR, SET and COPY_INVERTED stay a load).
    if state.logic_enable || state.logic_op.is_some() {
        return Err(name::LOGIC_OP);
    }
    // CB_COLOR_CONTROL.MODE (bits 6:4, gfx103.json CBMode): only CB_NORMAL (1) is a draw that writes the pixel stage's colours.
    // CB_DISABLE (0) binds no slot, ELIMINATE_FAST_CLEAR (2), DECOMPRESS (4), FMASK_DECOMPRESS (5), DCC_DECOMPRESS (6) and
    // RESERVED (7) are metadata operations, and RESOLVE (3) takes the resolve path: none of them is an overwrite.
    if word(regs, 0x28808).is_none_or(|w| (w >> 4) & 7 != 1) {
        return Err(name::CB_MODE);
    }
    // DB_RENDER_CONTROL: bits 4 to 6 (RESUMMARIZE_ENABLE, STENCIL_COMPRESS_DISABLE, DEPTH_COMPRESS_DISABLE) act on HTILE only;
    // every other bit is a clear, a copy, DECOMPRESS_ENABLE (12) or PS_INVOKE_DISABLE (13): no colour write of the pixel stage.
    if word(regs, 0x28000).is_none_or(|w| w & !0x70 != 0) {
        return Err(name::DB_RENDER_CONTROL);
    }
    // DB_SHADER_CONTROL: KILL_ENABLE (6), COVERAGE_TO_MASK_ENABLE (7) and MASK_EXPORT_ENABLE (8) let the shader drop samples.
    if word(regs, 0x2880C).is_none_or(|w| w & 0x1C0 != 0) || writes_sample_mask {
        return Err(name::SHADER_MASK);
    }
    // PA_CL_CLIP_CNTL: UCP_ENA_0..5 (5:0) and DX_RASTERIZATION_KILL (22); PA_CL_VS_OUT_CNTL: CLIP_DIST_ENA_0..7 and
    // CULL_DIST_ENA_0..7 (15:0) and USE_VTX_KILL_FLAG (20). `must_rect` does not model clip distances or the vertex kill flag.
    let (clip, out) = (word(regs, 0x28810), word(regs, 0x2881C));
    if clip.is_none_or(|w| w & (0x3F | 1 << 22) != 0) || out.is_none_or(|w| w & (0xFFFF | 1 << 20) != 0) {
        return Err(name::USER_CLIP);
    }
    // One layer and one viewport: the cover proves layer 0 only. USE_VTX_RENDER_TARGET_INDX (18), USE_VTX_VIEWPORT_INDX (19).
    if tgt.layered.is_some() || !state.extra.is_empty() || out.is_none_or(|w| w & (3 << 18) != 0) {
        return Err(name::LAYERED);
    }
    let samples = tgt.raster.samples;
    if !matches!(samples, 1 | 2 | 4 | 8 | 16 | 32 | 64) || state.samples.as_raw() != samples {
        return Err(name::SAMPLES);
    }
    let all = if samples == 64 { u64::MAX } else { (1u64 << samples) - 1 };
    let enabled = u64::from(state.sample_mask[0]) | (u64::from(state.sample_mask[1]) << 32);
    // Nonuniform quad masks are applied in the prepared fragment form. Its
    // fixed-function mask is all ones even when some fragments lose samples.
    if enabled & all != all || super::super::pastate::aa_masks_differ(regs, samples) {
        return Err(name::SAMPLES);
    }
    // The registers `ColorSelect` reads must be written: CB_TARGET_MASK, CB_SHADER_MASK, SPI_SHADER_COL_FORMAT.
    if [0x28238, 0x2823C, 0x28714].iter().any(|&a| !regs.proven_addr(a)) {
        return Err(name::EXPORT);
    }
    Ok(pixel)
}

/// The CB_BLEND_RED..ALPHA words (f32 bits) the draw blends with: the state's, and only when the registers hold the same written words.
fn constants_of(regs: &Regs, state: &EmitState) -> Option<[u32; 4]> {
    let c = state.blend_constants?;
    ([0x28414u32, 0x28418, 0x2841C, 0x28420].map(|a| word(regs, a)) == c.map(Some)).then_some(c)
}

/// Whether channel `chan` (0 to 2 colour, 3 alpha) of one equation (source factor, destination factor, operation) is a function of the source and
/// the constants and nothing the destination holds (Vulkan, Framebuffer, Blending). The operation is ADD, SUBTRACT or REVERSE_SUBTRACT (MIN and MAX
/// read the destination whatever the factors are). The destination factor is exactly zero: ZERO, or a constant factor whose written constant is
/// +-0.0 (CONSTANT_*) or 1.0 (ONE_MINUS_CONSTANT_*); CONSTANT_COLOR is the constant of this channel, CONSTANT_ALPHA the alpha constant. The source
/// factor reads no destination component (DST_*; SRC_ALPHA_SATURATE is min(A_s, 1 - A_d) for colour and 1 for alpha) and no second source (SRC1_*:
/// the second export is no fact of this proof).
fn channel_blind(chan: usize, (fs, fd, op): (vk::BlendFactor, vk::BlendFactor, vk::BlendOp), constants: Option<[u32; 4]>) -> bool {
    use vk::BlendFactor as B;
    if !matches!(op, vk::BlendOp::ADD | vk::BlendOp::SUBTRACT | vk::BlendOp::REVERSE_SUBTRACT) {
        return false;
    }
    let (zero, one) = (|bits: u32| bits << 1 == 0, |bits: u32| bits == 1f32.to_bits());
    let dst_zero = match (fd, constants) {
        (B::ZERO, _) => true,
        (B::CONSTANT_COLOR, Some(c)) => zero(c[chan]),
        (B::ONE_MINUS_CONSTANT_COLOR, Some(c)) => one(c[chan]),
        (B::CONSTANT_ALPHA, Some(c)) => zero(c[3]),
        (B::ONE_MINUS_CONSTANT_ALPHA, Some(c)) => one(c[3]),
        _ => false,
    };
    let src_blind = match fs {
        B::ZERO | B::ONE | B::SRC_COLOR | B::ONE_MINUS_SRC_COLOR | B::SRC_ALPHA | B::ONE_MINUS_SRC_ALPHA
        | B::CONSTANT_COLOR | B::ONE_MINUS_CONSTANT_COLOR | B::CONSTANT_ALPHA | B::ONE_MINUS_CONSTANT_ALPHA => true,
        B::SRC_ALPHA_SATURATE => chan == 3,
        _ => false,
    };
    dst_zero && src_blind
}

/// The blend of slot `i` (CB_BLENDi_CONTROL.ENABLE, bit 30, and the decoded Vulkan equation, which must agree): Ok when the slot does not blend or
/// every stored channel's equation ignores the destination (`channel_blind`; the alpha equation only where the format stores alpha). The Ok value is
/// the source channels the factors read beyond the format's own (8: source alpha). A destination factor of zero times a stored value is zero only
/// where every stored pattern is a finite number: UNORM, SNORM and sRGB. A float slot (a stored NaN or infinity times 0 is NaN) or an unknown
/// format is no proof. Cost: at most four channel checks and four register compares.
pub(in crate::gpu::native_frame) fn blend_gate(regs: &Regs, state: &EmitState, i: usize, format: vk::Format) -> Result<u8, &'static str> {
    use rdna::format::Num;
    let blend = state.colors[i];
    let Some(reg) = word(regs, 0x28780 + 4 * i as u32) else { return Err(name::BLEND) };
    if (reg & (1 << 30) != 0) != blend.enable {
        return Err(name::BLEND);
    }
    if !blend.enable {
        return Ok(0);
    }
    if !crate::gpu::native_frame::images::format_table::color(format).is_some_and(|c| matches!(c.kind, Num::Unorm | Num::Snorm | Num::Srgb)) {
        return Err(name::BLEND);
    }
    let (req, constants) = (reads::format_channels(format), constants_of(regs, state));
    let mut source_alpha = false;
    for chan in (0..4usize).filter(|c| req >> c & 1 != 0) {
        let eq = if chan == 3 { blend.alpha } else { blend.color };
        if !channel_blind(chan, eq, constants) {
            return Err(name::BLEND);
        }
        source_alpha |= matches!(eq.0, vk::BlendFactor::SRC_ALPHA | vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
    }
    Ok(if source_alpha { 8 } else { 0 })
}

/// The facts of one colour slot (11 to 15 of the plan).
pub(in crate::gpu::native_frame) fn slot_facts(
    regs: &Regs, state: &EmitState, sel: ColorSelect, pixel: &Pixel, slot: Slot, feedback: bool,
) -> Result<(), &'static str> {
    let i = slot.index;
    let blend = state.colors[i];
    // CB_BLENDi_CONTROL.ENABLE and the decoded blend (`blend_gate`): off, or an equation whose result ignores the destination.
    let extra = blend_gate(regs, state, i, slot.format)?;
    // Every channel of the format must be selected (CB_TARGET_MASK & CB_SHADER_MASK, the export format, the program's MRT mask)
    // and enabled in the Vulkan write mask: a masked channel keeps its old value.
    let req = reads::format_channels(slot.format);
    if req == 0 || sel.mask(i) & req != req || blend.write_mask.as_raw() as u8 & req != req || blend.write_mask.as_raw() & !0xF != 0 {
        return Err(name::WRITE_MASK);
    }
    // The program exports every needed channel: SPI_SHADER_COL_FORMAT's nibble (SPI_SHADER_EX_FORMAT) against the EXP's EN bits.
    let col_format = ((sel.col_format >> (4 * i)) & 0xF) as u8;
    // A source alpha factor reads the program's alpha export even where the format stores none: it must be exported and enabled too.
    let need = req | extra;
    if extra != 0 && sel.mask(i) & need != need || !pixel.covers_color(i, col_format, sel.mask(i), need) {
        return Err(name::EXPORT);
    }
    // Vulkan Synchronization, Feedback Loops: the slot's image is also a texture or storage image of the instance.
    if feedback {
        return Err(name::FEEDBACK);
    }
    Ok(())
}

/// Everything `prove` reads of one draw.
pub(in crate::gpu::native_frame) struct Draw<'a> {
    pub regs: &'a Regs,
    pub state: &'a EmitState,
    pub tgt: &'a Targets,
    pub sel: ColorSelect,
    pub pixel: Option<&'a StageCover>,
    pub writes_sample_mask: bool,
    /// The draw ran on data nothing proved (run-all).
    pub tainted: bool,
    /// The render area the instance opens with.
    pub needed: CoverRect,
}

/// Which of the uncleared bound slots the draw overwrites whole. `cover` is asked at most once, and only after the cheap
/// register facts passed. `feedback(image)`: the instance reads or stores to that image through a texture or storage image.
pub(in crate::gpu::native_frame) fn prove(
    d: &Draw<'_>, slots: &[Slot], feedback: impl Fn(vk::Image) -> bool,
    cover: impl FnOnce() -> Result<reads::Rect, &'static str>,
) -> Proof {
    let none = |draw| Proof { overwrite: Overwrite::NONE, rgb: false, draw, slots: [None; 8] };
    if slots.is_empty() {
        return none(name::PROVED);
    }
    if d.tainted {
        return none(name::TAINTED);
    }
    let pixel = match draw_facts(d.regs, d.state, d.tgt, d.pixel, d.writes_sample_mask) {
        Ok(p) => p,
        Err(e) => return none(e),
    };
    let rect = match cover() {
        Ok(r) => r,
        Err(e) => return none(e),
    };
    let to = |v: i64| v.max(0) as u32;
    let overwrite = Overwrite { slots: 0, cover: (to(rect.0), to(rect.1), to(rect.2), to(rect.3)) };
    // The render area must lie inside what the draw is proved to cover: outside it a pixel keeps its old bytes.
    if !overwrite.holds(d.needed) {
        return none(name::AREA);
    }
    let mut out = Proof { overwrite, rgb: false, draw: name::PROVED, slots: [None; 8] };
    for &slot in slots {
        match slot_facts(d.regs, d.state, d.sel, pixel, slot, feedback(slot.image)) {
            Ok(()) => out.overwrite.slots |= 1 << slot.index,
            Err(e) => {
                out.slots[slot.index] = Some(e);
                // WRITE_MASK comes after the blend checks. Repeat the later
                // export and feedback tests for exactly RGB in identity order.
                if e == name::WRITE_MASK && slots.len() == 1 && slot.index == 0
                    && slot.format == vk::Format::R16G16B16A16_SFLOAT
                    && d.tgt.colors[0].is_some_and(|t| t.swz == 0 && t.mip == 0 && !t.volume
                        && t.slices == (0, 0) && t.format == slot.format
                        && d.needed == (0, 0, t.width, t.height))
                    && d.tgt.depth.is_none() && d.tgt.raster.samples == 1
                    && d.sel.mask(0) == 7 && d.state.colors[0].write_mask.as_raw() == 7
                    && pixel.covers_color(0, (d.sel.col_format & 15) as u8, 7, 7)
                    && blend_gate(d.regs, d.state, 0, slot.format) == Ok(0)
                    && !feedback(slot.image)
                {
                    out.rgb = true;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::coverproof::name as cover_name;
    use crate::gpu::native_frame::targets::ColorTarget;

    const RGBA16F: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
    const R8: vk::Format = vk::Format::R8_UNORM;
    const AREA: CoverRect = (0, 0, 64, 64);
    const FULL: reads::Rect = (0, 0, 64, 64);

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.ctx[((a - 0x28000) / 4) as usize] = v;
    }

    /// A draw that passes every fact: CB_NORMAL, ROP3 COPY, every channel selected, 32_ABGR export format, no clip, no blend.
    fn regs() -> Regs {
        let mut r = Regs::new();
        set(&mut r, 0x28808, (0xCC << 16) | (1 << 4));
        set(&mut r, 0x28238, 0xFFFF_FFFF);
        set(&mut r, 0x2823C, 0xFFFF_FFFF);
        set(&mut r, 0x28714, 0x9999_9999);
        r
    }

    fn state() -> EmitState {
        let mut s = EmitState::default();
        s.samples = vk::SampleCountFlags::TYPE_1;
        s.sample_mask = [!0; 2];
        s.colors[0].write_mask = vk::ColorComponentFlags::RGBA;
        s
    }

    fn target(format: vk::Format) -> ColorTarget {
        ColorTarget { slot: 0, base: 0x10_0000, width: 64, height: 64, format, swz: 0, sw_mode: 0, slices: (0, 0), mip: 0, volume: false }
    }

    fn targets(format: vk::Format) -> Targets {
        let mut t = Targets::default();
        t.colors[0] = Some(target(format));
        t
    }

    fn depth_target() -> crate::gpu::native_frame::targets::DepthTarget {
        crate::gpu::native_frame::targets::DepthTarget {
            base: 0x20_0000, stencil_base: 0x30_0000, width: 64, height: 64, format: vk::Format::D32_SFLOAT_S8_UINT, guest: vk::Format::D32_SFLOAT_S8_UINT,
            has_depth: true, has_stencil: true, slices: (0, 0), mip: 0, sw_modes: [0; 2], htile: None,
        }
    }

    fn full_export() -> StageCover {
        StageCover::Pixel(Ok(Pixel::default().test_export(0, false, 15)))
    }

    fn slot(format: vk::Format) -> Slot {
        Slot { index: 0, image: vk::Image::null(), format }
    }

    struct Rig {
        regs: Regs,
        state: EmitState,
        tgt: Targets,
        pixel: Option<StageCover>,
        sample_mask: bool,
        tainted: bool,
        needed: CoverRect,
        format: vk::Format,
        feedback: bool,
        cover: Result<reads::Rect, &'static str>,
    }

    impl Rig {
        fn new(format: vk::Format) -> Rig {
            Rig { regs: regs(), state: state(), tgt: targets(format), pixel: Some(full_export()), sample_mask: false, tainted: false,
                needed: AREA, format, feedback: false, cover: Ok(FULL) }
        }

        fn run(&self) -> Proof {
            let d = Draw { regs: &self.regs, state: &self.state, tgt: &self.tgt, sel: ColorSelect::of(&self.regs, 0xFF),
                pixel: self.pixel.as_ref(), writes_sample_mask: self.sample_mask, tainted: self.tainted, needed: self.needed };
            prove(&d, &[slot(self.format)], |_| self.feedback, || self.cover)
        }

        /// The first fact that failed (the draw's, else slot 0's), or None when slot 0 is proved.
        fn why(&self) -> Option<&'static str> {
            let p = self.run();
            if p.overwrite.has(0) { None } else if p.draw != name::PROVED { Some(p.draw) } else { p.slots[0] }
        }

        fn replacements(&self, outputs: u8) -> u8 {
            let draw = Draw { regs: &self.regs, state: &self.state, tgt: &self.tgt, sel: ColorSelect::of(&self.regs, 0xFF),
                pixel: self.pixel.as_ref(), writes_sample_mask: self.sample_mask, tainted: self.tainted, needed: self.needed };
            replacement_slots(&draw, outputs, || self.cover)
        }
    }

    #[test]
    fn w5_replacement_keeps_each_export_and_rejects_kill_and_partial_coverage() {
        let mut r = Rig::new(RGBA16F);
        r.tgt.colors[1] = Some(ColorTarget { slot: 1, base: 0x20_0000, ..target(vk::Format::R8G8B8A8_UNORM) });
        r.state.colors[1].write_mask = vk::ColorComponentFlags::RGBA;
        r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(0, false, 15).test_export(1, false, 15))));
        assert_eq!(r.replacements(3), 3);

        r.state.colors[1].write_mask = vk::ColorComponentFlags::R;
        assert_eq!(r.replacements(3), 1);
        assert_eq!(r.replacements(2), 0);

        set(&mut r.regs, 0x2880C, 1 << 6);
        assert_eq!(r.replacements(3), 0);
        set(&mut r.regs, 0x2880C, 0);

        r.cover = Ok((0, 0, 64, 63));
        assert_eq!(r.replacements(3), 0);
        r.cover = Ok(FULL);
        r.needed = (0, 0, 64, 63);
        assert_eq!(r.replacements(3), 0);
    }

    #[test]
    fn row_baseline_a_full_covering_draw_is_proved_and_nothing_else_is() {
        let p = Rig::new(RGBA16F).run();
        assert_eq!((p.overwrite, p.draw, p.slots), (Overwrite { slots: 1, cover: AREA }, name::PROVED, [None; 8]));
        let mut quad = Rig::new(RGBA16F);
        set(&mut quad.regs, 0x28C38, 0xffff_fffe);
        set(&mut quad.regs, 0x28C3C, !0);
        assert_eq!(quad.why(), Some(name::SAMPLES));
        // No bound uncleared slot: nothing is asked of the cover.
        let r = Rig::new(RGBA16F);
        let d = Draw { regs: &r.regs, state: &r.state, tgt: &r.tgt, sel: ColorSelect::of(&r.regs, 0xFF), pixel: None, writes_sample_mask: false, tainted: false, needed: AREA };
        let p = prove(&d, &[], |_| false, || panic!("the cover is not asked"));
        assert_eq!(p.overwrite, Overwrite::NONE);
    }

    #[test]
    fn rgb_proof_is_not_whole_cover_and_requires_full_geometry_and_export() {
        let mut r = Rig::new(RGBA16F);
        assert!(!r.run().rgb);
        set(&mut r.regs, 0x2823C, 7);
        set(&mut r.regs, 0x28714, 4);
        r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(0, true, 15))));
        r.state.colors[0].write_mask = vk::ColorComponentFlags::from_raw(7);
        let proof = r.run();
        assert!(proof.rgb);
        assert!(!proof.overwrite.has(0));
        r.feedback = true;
        assert!(!r.run().rgb);
        r.feedback = false;
        r.state.colors[0].enable = true;
        assert!(!r.run().rgb);
        r.state.colors[0].enable = false;
        r.needed = (0, 0, 63, 64);
        assert!(!r.run().rgb);
        r.needed = AREA;
        r.cover = Ok((1, 0, 64, 64));
        assert!(!r.run().rgb);
        r.cover = Ok(FULL);
        r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(0, true, 3))));
        assert!(!r.run().rgb);
    }

    #[test]
    fn row_01_blend_enable_off_passes_every_enabled_equation_fails() {
        use vk::{BlendFactor as F, BlendOp as O};
        let mut r = Rig::new(RGBA16F);
        assert_eq!(r.why(), None);
        let equations = [
            (F::ONE, F::ZERO, O::ADD), (F::ZERO, F::ZERO, O::ADD), (F::ONE, F::ONE, O::ADD), (F::SRC_ALPHA, F::ONE_MINUS_SRC_ALPHA, O::ADD),
            (F::ONE, F::ZERO, O::MIN), (F::ONE, F::ZERO, O::MAX), (F::ONE, F::ZERO, O::SUBTRACT), (F::ONE, F::ZERO, O::REVERSE_SUBTRACT),
            (F::ZERO, F::ZERO, O::MAX),
        ];
        for eq in equations {
            r.state.colors[0].enable = true;
            r.state.colors[0].color = eq;
            r.state.colors[0].alpha = eq;
            // RGBA16F stores floats: a stored NaN or infinity times a zero factor is not zero, so no equation is a proof there.
            set(&mut r.regs, 0x28780, 1 << 30);
            assert_eq!(r.why(), Some(name::BLEND), "{eq:?}");
        }
        // The decoded state says off but CB_BLEND0_CONTROL.ENABLE (bit 30) is set: not a proof.
        let mut r = Rig::new(RGBA16F);
        set(&mut r.regs, 0x28780, 1 << 30);
        assert_eq!(r.why(), Some(name::BLEND));
        set(&mut r.regs, 0x28780, !(1 << 30));
        assert_eq!(r.why(), None);
    }

    #[test]
    fn row_01b_a_blend_that_ignores_the_destination_overwrites_a_finite_format() {
        use vk::{BlendFactor as F, BlendOp as O};
        const RGBA8: vk::Format = vk::Format::R8G8B8A8_UNORM;
        const RG8: vk::Format = vk::Format::R8G8_UNORM;
        let one = 1f32.to_bits();
        let keep = (F::ONE, F::ZERO, O::ADD);
        let rig = |format: vk::Format, color: (F, F, O), alpha: (F, F, O), constants: Option<[u32; 4]>| {
            let mut r = Rig::new(format);
            set(&mut r.regs, 0x28780, 1 << 30);
            r.state.colors[0].enable = true;
            r.state.colors[0].color = color;
            r.state.colors[0].alpha = alpha;
            r.state.blend_constants = constants;
            for (a, w) in [0x28414u32, 0x28418, 0x2841C, 0x28420].into_iter().zip(constants.unwrap_or([0; 4])) {
                set(&mut r.regs, a, w);
            }
            r
        };
        // True positives: a zero destination factor, a source factor that reads no destination, on a format whose stored patterns are all finite.
        for format in [RGBA8, vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_SNORM] {
            for op in [O::ADD, O::SUBTRACT, O::REVERSE_SUBTRACT] {
                assert_eq!(rig(format, (F::ONE, F::ZERO, op), (F::ONE, F::ZERO, op), None).why(), None, "{format:?} {op:?}");
            }
            assert_eq!(rig(format, (F::SRC_ALPHA, F::ZERO, O::ADD), (F::SRC_ALPHA_SATURATE, F::ZERO, O::ADD), None).why(), None);
            assert_eq!(rig(format, (F::ONE, F::CONSTANT_COLOR, O::ADD), (F::ONE, F::CONSTANT_ALPHA, O::ADD), Some([0, 0x8000_0000, 0, 0])).why(), None);
            assert_eq!(rig(format, (F::ONE, F::ONE_MINUS_CONSTANT_COLOR, O::ADD), (F::ONE, F::ONE_MINUS_CONSTANT_ALPHA, O::ADD), Some([one; 4])).why(), None);
        }
        // A format without alpha: the alpha equation is not evaluated, and a source alpha factor needs the alpha export the format does not store.
        assert_eq!(rig(RG8, keep, (F::DST_ALPHA, F::DST_ALPHA, O::MAX), None).why(), None);
        let mut r = rig(RG8, (F::SRC_ALPHA, F::ZERO, O::ADD), keep, None);
        assert_eq!(r.why(), None);
        r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(0, false, 3))));
        assert_eq!(r.why(), Some(name::EXPORT));
        // True negatives: a destination term, MIN and MAX, a factor that reads the destination or the second source, a channel only the alpha equation reads.
        for (color, alpha) in [
            ((F::ONE, F::ONE, O::ADD), keep), ((F::ONE, F::ZERO, O::MIN), keep), ((F::ONE, F::ZERO, O::MAX), keep),
            ((F::DST_COLOR, F::ZERO, O::ADD), keep), ((F::ONE_MINUS_DST_ALPHA, F::ZERO, O::ADD), keep),
            ((F::SRC_ALPHA_SATURATE, F::ZERO, O::ADD), keep), ((F::SRC1_COLOR, F::ZERO, O::ADD), keep),
            ((F::SRC_ALPHA, F::ONE_MINUS_SRC_ALPHA, O::ADD), (F::SRC_ALPHA, F::ONE_MINUS_SRC_ALPHA, O::ADD)),
            (keep, (F::ONE, F::ONE, O::ADD)), (keep, (F::ONE, F::ZERO, O::MAX)), (keep, (F::DST_ALPHA, F::ZERO, O::ADD)),
            ((F::ONE, F::SRC_COLOR, O::ADD), keep),
        ] {
            assert_eq!(rig(RGBA8, color, alpha, None).why(), Some(name::BLEND), "{color:?} {alpha:?}");
        }
        // A float slot is no proof whatever the equation.
        assert_eq!(rig(RGBA16F, keep, keep, None).why(), Some(name::BLEND));
        // A constant factor is zero only for a written constant that makes it so, in every stored channel.
        for (fd, constants) in [(F::CONSTANT_COLOR, Some([0, 0, one, 0])), (F::CONSTANT_ALPHA, Some([0, 0, 0, one])),
            (F::ONE_MINUS_CONSTANT_COLOR, Some([one, one, 0, one])), (F::CONSTANT_COLOR, None), (F::CONSTANT_COLOR, Some([0, 0, 0, 0x3F00_0000]))] {
            assert_eq!(rig(RGBA8, (F::ONE, fd, O::ADD), (F::ONE, fd, O::ADD), constants).why(), Some(name::BLEND), "{fd:?} {constants:?}");
        }
        // The state's constants must equal the written registers.
        let mut r = rig(RGBA8, (F::ONE, F::CONSTANT_COLOR, O::ADD), (F::ONE, F::CONSTANT_ALPHA, O::ADD), Some([0; 4]));
        assert_eq!(r.why(), None);
        set(&mut r.regs, 0x28414, one);
        assert_eq!(r.why(), Some(name::BLEND));
    }

    #[test]
    fn row_02_rop3_copy_passes_each_of_the_fifteen_other_named_ops_fails() {
        // Since covcb2b2 (7a4a57b76) every one of the 256 ROP3 bytes is a Vulkan logic op (no byte is refused): with the pattern the pixel stage's
        // colour, byte b is the two-operand table c(S, D) = b(S, S, D), the bit at 6 * S + D. The bytes whose table is COPY (c = S: bits 0 and 1 clear,
        // bits 6 and 7 set, `b & 0xC3 == 0xC0`: 0xCC and fifteen more) are no logic op and overwrite; the other 240 keep the load.
        let mut copies = 0;
        for rop3 in 0..=0xFFu32 {
            let op = crate::gpu::native_frame::drawstate::logic_op(rop3).unwrap_or_else(|e| panic!("{rop3:#x}: {e}"));
            let copy = rop3 & 0xC3 == 0xC0;
            assert_eq!(op.is_none(), copy, "{rop3:#x}");
            copies += usize::from(copy);
            let mut r = Rig::new(RGBA16F);
            set(&mut r.regs, 0x28808, (rop3 << 16) | (1 << 4));
            r.state.logic_enable = op.is_some();
            r.state.logic_op = op;
            assert_eq!(r.why(), if copy { None } else { Some(name::LOGIC_OP) }, "{rop3:#x}");
        }
        assert_eq!(copies, 16);
    }

    #[test]
    fn row_03_04_the_target_write_mask_and_the_vulkan_write_mask_need_every_channel() {
        for (format, req) in [(RGBA16F, 0xFu32), (R8, 0x1), (vk::Format::R8G8_UNORM, 0x3)] {
            for nibble in 0..16u32 {
                let mut r = Rig::new(format);
                // CB_TARGET_MASK & CB_SHADER_MASK: slot 0's nibble.
                set(&mut r.regs, 0x28238, nibble);
                set(&mut r.regs, 0x2823C, 0xFFFF_FFFF);
                let want = nibble & req == req;
                assert_eq!(r.why().is_none(), want, "{format:?} nibble {nibble:#x}");
                if !want && nibble != 0 {
                    assert_eq!(r.why(), Some(name::WRITE_MASK));
                }
                // CB_SHADER_MASK alone.
                let mut r = Rig::new(format);
                set(&mut r.regs, 0x2823C, nibble);
                assert_eq!(r.why().is_none(), want);
                // The Vulkan colour write mask: a masked channel keeps its old value.
                let mut r = Rig::new(format);
                r.state.colors[0].write_mask = vk::ColorComponentFlags::from_raw(nibble);
                assert_eq!(r.why().is_none(), want);
            }
        }
    }

    #[test]
    fn row_05_every_export_format_against_the_exports_the_program_makes() {
        // SPI_SHADER_EX_FORMAT (gfx103.json): 0 ZERO, 1 32_R, 2 32_GR, 3 32_AR, 4..8 packed, 9 32_ABGR, 10..15 not defined.
        for (format, req) in [(RGBA16F, 0xFu32), (R8, 0x1)] {
            for col in 0..16u32 {
                for (compr, en) in [(false, 15u8), (true, 15)] {
                    let mut r = Rig::new(format);
                    set(&mut r.regs, 0x28714, col);
                    r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(0, compr, en))));
                    let want = match (col, compr) {
                        (9, false) => true,
                        (1 | 2 | 3, false) => req == 1,
                        (4..=8, true) => true,
                        _ => false,
                    };
                    assert_eq!(r.why().is_none(), want, "{format:?} col_format {col} compr {compr}");
                }
            }
        }
    }

    #[test]
    fn row_06_a_program_with_no_export_to_the_slot_or_a_short_en_fails() {
        let mut r = Rig::new(RGBA16F);
        r.pixel = Some(StageCover::Pixel(Ok(Pixel::default())));
        assert_eq!(r.why(), Some(name::EXPORT));
        // An export to another slot only.
        r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(1, false, 15))));
        assert_eq!(r.why(), Some(name::EXPORT));
        for en in [0u8, 1, 3, 7, 8, 12, 14] {
            r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(0, false, en))));
            assert_eq!(r.why(), Some(name::EXPORT), "EN {en:#x}");
        }
        // A packed export of the ABGR pair (EN 3 and 12 together are only seen as the last store: one value).
        r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(0, true, 3))));
        set(&mut r.regs, 0x28714, 4);
        assert_eq!(r.why(), Some(name::EXPORT));
        // The program's own MRT mask (ColorSelect::mrt_mask) leaves the slot out.
        let r = Rig::new(RGBA16F);
        let d = Draw { regs: &r.regs, state: &r.state, tgt: &r.tgt, sel: ColorSelect::of(&r.regs, 0), pixel: r.pixel.as_ref(), writes_sample_mask: false, tainted: false, needed: AREA };
        let p = prove(&d, &[slot(RGBA16F)], |_| false, || Ok(FULL));
        assert_eq!(p.slots[0], Some(name::WRITE_MASK));
    }

    #[test]
    fn row_07_a_program_that_can_discard_or_has_no_pixel_stage_fails() {
        // A v_cmpx program (PS_EXEC), a backward branch (PS_BRANCH): `prove_pixel` names them, `draw_facts` takes no proof of them.
        for e in [cover_name::PS_EXEC, cover_name::PS_BRANCH] {
            let mut r = Rig::new(RGBA16F);
            r.pixel = Some(StageCover::Pixel(Err(e)));
            assert_eq!(r.why(), Some(name::EXPORT));
        }
        // No fragment shader: Vulkan allows poison in every colour output.
        let mut r = Rig::new(RGBA16F);
        r.pixel = None;
        assert_eq!(r.why(), Some(name::EXPORT));
        r.pixel = Some(StageCover::Deferred);
        assert_eq!(r.why(), Some(name::EXPORT));
        r.pixel = Some(StageCover::Vertex(Err(cover_name::VS_LOAD)));
        assert_eq!(r.why(), Some(name::EXPORT));
    }

    #[test]
    fn row_08_09_kill_enable_coverage_to_mask_mask_export_and_a_sample_mask_output_fail() {
        for bit in [6, 7, 8] {
            let mut r = Rig::new(RGBA16F);
            set(&mut r.regs, 0x2880C, 1 << bit);
            assert_eq!(r.why(), Some(name::SHADER_MASK), "DB_SHADER_CONTROL bit {bit}");
        }
        // The other DB_SHADER_CONTROL bits (Z export, order, EXEC_ON_HIER_FAIL ...) do not drop a sample.
        let mut r = Rig::new(RGBA16F);
        set(&mut r.regs, 0x2880C, !0x1C0);
        assert_eq!(r.why(), None);
        let mut r = Rig::new(RGBA16F);
        r.sample_mask = true;
        assert_eq!(r.why(), Some(name::SHADER_MASK));
    }

    #[test]
    fn row_10_alpha_to_coverage_and_row_16_rasterizer_discard_fail() {
        let mut r = Rig::new(RGBA16F);
        r.state.alpha_to_coverage = true;
        assert_eq!(r.why(), Some(name::DEPTH_STENCIL_TEST));
        let mut r = Rig::new(RGBA16F);
        r.state.rasterizer_discard = true;
        assert_eq!(r.why(), Some(name::DEPTH_STENCIL_TEST));
        // PA_CL_CLIP_CNTL.DX_RASTERIZATION_KILL (22).
        let mut r = Rig::new(RGBA16F);
        set(&mut r.regs, 0x28810, 1 << 22);
        assert_eq!(r.why(), Some(name::USER_CLIP));
    }

    #[test]
    fn row_13_14_15_depth_bounds_and_stencil_tests_only_an_always_compare_or_no_plane_passes() {
        use vk::CompareOp as C;
        let ops = [C::NEVER, C::LESS, C::EQUAL, C::LESS_OR_EQUAL, C::GREATER, C::NOT_EQUAL, C::GREATER_OR_EQUAL, C::ALWAYS];
        for op in ops {
            let mut r = Rig::new(RGBA16F);
            r.tgt.depth = Some(depth_target());
            r.state.depth_test = true;
            r.state.depth_compare = op;
            assert_eq!(r.why(), if op == C::ALWAYS { None } else { Some(name::DEPTH_STENCIL_TEST) }, "{op:?}");
            // The same compare with the test off, or with no depth plane bound: the test cannot drop a pixel.
            r.state.depth_test = false;
            assert_eq!(r.why(), None);
            r.state.depth_test = true;
            r.tgt.depth = None;
            assert_eq!(r.why(), None);
        }
        // Depth bounds.
        let mut r = Rig::new(RGBA16F);
        r.tgt.depth = Some(depth_target());
        r.state.depth_bounds_test = true;
        assert_eq!(r.why(), Some(name::DEPTH_STENCIL_TEST));
        r.tgt.depth = None;
        assert_eq!(r.why(), None);
        // (The stencil compare of each face is decoded from DB_DEPTH_CONTROL: `colour_cover_lane`'s register test.)
    }

    #[test]
    fn row_17_a_render_area_outside_the_proved_cover_keeps_the_load() {
        for needed in [(0, 0, 65, 64), (0, 0, 64, 65), (0, 0, 64, 64)] {
            let mut r = Rig::new(RGBA16F);
            r.cover = Ok((0, 1, 64, 64));
            r.needed = needed;
            let p = r.run();
            assert_eq!((p.overwrite, p.draw), (Overwrite::NONE, name::AREA), "{needed:?}");
        }
        let mut r = Rig::new(RGBA16F);
        r.cover = Ok((0, 0, 64, 64));
        r.needed = (8, 8, 32, 32);
        assert_eq!(r.run().overwrite, Overwrite { slots: 1, cover: (0, 0, 64, 64) });
        // A cover with a negative edge is clamped, and still holds a needed area from 0.
        r.cover = Ok((-4, -4, 64, 64));
        r.needed = (0, 0, 64, 64);
        assert_eq!(r.run().overwrite.cover, (0, 0, 64, 64));
    }

    #[test]
    fn row_18_every_user_clip_cull_distance_and_the_vertex_kill_flag_fails() {
        // PA_CL_CLIP_CNTL.UCP_ENA_0..5.
        for bit in 0..6 {
            let mut r = Rig::new(RGBA16F);
            set(&mut r.regs, 0x28810, 1 << bit);
            assert_eq!(r.why(), Some(name::USER_CLIP), "UCP_ENA_{bit}");
        }
        // PA_CL_VS_OUT_CNTL.CLIP_DIST_ENA_0..7 (0..7), CULL_DIST_ENA_0..7 (8..15), USE_VTX_KILL_FLAG (20).
        for bit in (0..16).chain([20]) {
            let mut r = Rig::new(RGBA16F);
            set(&mut r.regs, 0x2881C, 1 << bit);
            assert_eq!(r.why(), Some(name::USER_CLIP), "PA_CL_VS_OUT_CNTL bit {bit}");
        }
        // The rest of both registers (the DX clip space (19), the point size (16 of VS_OUT) ...) is no clip.
        let mut r = Rig::new(RGBA16F);
        set(&mut r.regs, 0x28810, (1 << 19) | (1 << 16));
        set(&mut r.regs, 0x2881C, (1 << 16) | (1 << 17));
        assert_eq!(r.why(), None);
    }

    #[test]
    fn row_20_21_22_the_draw_cover_is_asked_once_and_its_own_name_is_kept() {
        for e in [cover_name::DRAW_KIND, cover_name::VS_LOAD, cover_name::STATE, cover_name::SAMPLE_EDGE, cover_name::CULL, cover_name::CLIP_Z,
            cover_name::PS_KILL, cover_name::SHAPE, cover_name::W] {
            let mut r = Rig::new(RGBA16F);
            r.cover = Err(e);
            let p = r.run();
            assert_eq!((p.overwrite, p.draw), (Overwrite::NONE, e));
        }
        // A failed register fact never asks for the cover.
        let mut r = Rig::new(RGBA16F);
        set(&mut r.regs, 0x28808, 0);
        let d = Draw { regs: &r.regs, state: &r.state, tgt: &r.tgt, sel: ColorSelect::of(&r.regs, 0xFF), pixel: r.pixel.as_ref(), writes_sample_mask: false, tainted: false, needed: AREA };
        let p = prove(&d, &[slot(RGBA16F)], |_| false, || panic!("the cover is not asked"));
        assert_eq!(p.draw, name::CB_MODE);
    }

    #[test]
    fn row_23_layers_viewports_and_the_vertex_stage_selecting_either_fail() {
        let mut r = Rig::new(RGBA16F);
        r.tgt.layered = Some(2);
        assert_eq!(r.why(), Some(name::LAYERED));
        let mut r = Rig::new(RGBA16F);
        r.state.extra.push((Default::default(), Default::default()));
        assert_eq!(r.why(), Some(name::LAYERED));
        // PA_CL_VS_OUT_CNTL.USE_VTX_RENDER_TARGET_INDX (18), USE_VTX_VIEWPORT_INDX (19).
        for bit in [18, 19] {
            let mut r = Rig::new(RGBA16F);
            set(&mut r.regs, 0x2881C, 1 << bit);
            assert_eq!(r.why(), Some(name::LAYERED), "bit {bit}");
        }
    }

    #[test]
    fn row_24_only_cb_normal_is_an_overwrite() {
        for mode in 0..8u32 {
            let mut r = Rig::new(RGBA16F);
            set(&mut r.regs, 0x28808, (0xCC << 16) | (mode << 4));
            assert_eq!(r.why(), if mode == 1 { None } else { Some(name::CB_MODE) }, "CB_COLOR_CONTROL.MODE {mode}");
        }
    }

    #[test]
    fn row_25_only_the_htile_bits_of_db_render_control_pass() {
        for bit in 0..32 {
            let mut r = Rig::new(RGBA16F);
            set(&mut r.regs, 0x28000, 1 << bit);
            assert_eq!(r.why(), if (4..=6).contains(&bit) { None } else { Some(name::DB_RENDER_CONTROL) }, "DB_RENDER_CONTROL bit {bit}");
        }
    }

    #[test]
    fn row_26_a_texture_or_storage_image_of_the_slot_fails() {
        let mut r = Rig::new(RGBA16F);
        r.feedback = true;
        assert_eq!(r.why(), Some(name::FEEDBACK));
        // Another slot's feedback does not fail this slot (the closure is asked per image).
        let r = Rig::new(RGBA16F);
        use ash::vk::Handle;
        let other = vk::Image::from_raw(7);
        let d = Draw { regs: &r.regs, state: &r.state, tgt: &r.tgt, sel: ColorSelect::of(&r.regs, 0xFF), pixel: r.pixel.as_ref(), writes_sample_mask: false, tainted: false, needed: AREA };
        let p = prove(&d, &[slot(RGBA16F)], |image| image == other, || Ok(FULL));
        assert!(p.overwrite.has(0));
    }

    #[test]
    fn row_27_28_29_a_tainted_draw_a_sample_count_mismatch_and_no_pixel_program_fail() {
        let mut r = Rig::new(RGBA16F);
        r.tainted = true;
        let p = r.run();
        assert_eq!((p.overwrite, p.draw), (Overwrite::NONE, name::TAINTED));
        for samples in [vk::SampleCountFlags::TYPE_2, vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::TYPE_8] {
            let mut r = Rig::new(RGBA16F);
            r.state.samples = samples;
            assert_eq!(r.why(), Some(name::SAMPLES));
            r.tgt.raster.samples = samples.as_raw();
            assert_eq!(r.why(), None);
        }
    }

    #[test]
    fn an_unwritten_register_proves_nothing() {
        for addr in [0x28808u32, 0x28000, 0x2880C, 0x28810, 0x2881C, 0x28238, 0x2823C, 0x28714, 0x28780] {
            let mut r = Rig::new(RGBA16F);
            let mut unwritten = Regs::unwritten();
            // Every register this proof reads but one is written (and so proven); the one under test is not.
            for a in [0x28808u32, 0x28000, 0x2880C, 0x28810, 0x2881C, 0x28238, 0x2823C, 0x28714, 0x28780].into_iter().filter(|&a| a != addr) {
                unwritten.set(crate::gpu::native_frame::regs::Space::Ctx, (a - 0x28000) / 4, ctx(&r.regs, a));
            }
            r.regs = unwritten;
            assert!(r.why().is_some(), "register {addr:#x} unwritten");
        }
    }

    #[test]
    fn one_slot_failing_leaves_the_other_proved_and_the_failure_named() {
        let mut r = Rig::new(RGBA16F);
        r.tgt.colors[1] = Some(ColorTarget { slot: 1, ..target(RGBA16F) });
        r.pixel = Some(StageCover::Pixel(Ok(Pixel::default().test_export(0, false, 15).test_export(1, false, 15))));
        r.state.colors[1].write_mask = vk::ColorComponentFlags::RGBA;
        r.state.colors[1].enable = true;
        let d = Draw { regs: &r.regs, state: &r.state, tgt: &r.tgt, sel: ColorSelect::of(&r.regs, 0xFF), pixel: r.pixel.as_ref(), writes_sample_mask: false, tainted: false, needed: AREA };
        let slots = [slot(RGBA16F), Slot { index: 1, ..slot(RGBA16F) }];
        let p = prove(&d, &slots, |_| false, || Ok(FULL));
        assert_eq!((p.overwrite.slots, p.slots[0], p.slots[1]), (1, None, Some(name::BLEND)));
    }
}
