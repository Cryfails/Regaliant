//! The position exports after POS0 (export targets 13 to 15: POS1 to POS3) by PA_CL_VS_OUT_CNTL.
//!
//! The ISA guide (RDNA 2, Table 56) names the targets "12-16 Position 0..4" and says what only POS0 carries (x, y, z, w). What the later
//! position exports carry is the vertex stage's AMD export ABI, whose layout is a register word of the draw, PA_CL_VS_OUT_CNTL
//! (Mesa `gfx103.json`, fields VS_OUT_MISC_VEC_ENA bit 21, VS_OUT_CCDIST0_VEC_ENA bit 22, VS_OUT_CCDIST1_VEC_ENA bit 23,
//! USE_VTX_POINT_SIZE bit 16, USE_VTX_EDGE_FLAG bit 17, USE_VTX_RENDER_TARGET_INDX bit 18, USE_VTX_VIEWPORT_INDX bit 19,
//! CLIP_DIST_ENA_0..7 bits 0..7, CULL_DIST_ENA_0..7 bits 8..15). The exports follow POS0 in this order, each only when its enable
//! bit is set, so the target a vector lands in depends on the enables before it (Mesa `ac_nir_export_position`, the AMD-authored
//! compiler code that writes both the exports and the register word, `radv_precompute_registers_hw_vs`):
//!
//! * the misc vector (VS_OUT_MISC_VEC_ENA): x the point size (USE_VTX_POINT_SIZE), y the edge flag (USE_VTX_EDGE_FLAG; the same
//!   channel also holds the shading rate, bit 28, which a draw refuses by name), z the layer in bits [10:0] (USE_VTX_RENDER_TARGET_INDX)
//!   and the viewport index in bits [19:16] (USE_VTX_VIEWPORT_INDX) ("GFX9 has the layer in [10:0] and the viewport index in [19:16]",
//!   `ac_nir_export_position`; before GFX9 the viewport index was in w), w nothing;
//! * CCDIST0 (VS_OUT_CCDIST0_VEC_ENA): distances 0 to 3; CCDIST1 (VS_OUT_CCDIST1_VEC_ENA): distances 4 to 7.
//!
//! Distance n is a clip distance when CLIP_DIST_ENA_n is set and a cull distance when only CULL_DIST_ENA_n is set. (RADV writes the
//! cull bit of every enabled distance, clip distances included: `total_mask << 8 | clip_dist_mask`, `radv_precompute_registers_hw_vs`;
//! radeonsi writes the cull bit of the cull distances only, `si_emit_clip_regs`. A distance with both bits set is a clip distance: a
//! primitive whose three vertices are all outside the plane is culled by it, and clipping removes exactly that primitive and
//! the rest of the outside as well, so the clip alone gives the result of both.) Vulkan: a clip distance is the array element of
//! `ClipDistance` and a primitive is clipped to the half-space where it is not negative; a primitive is discarded when a member of
//! `CullDistance` is negative at all of its vertices (chapters/interfaces.adoc, built-in variables ClipDistance and CullDistance).
//!
//! Everything else is a named refusal: an enabled distance whose vector is not enabled (`DISTANCE_VECTOR_OFF`), an export to a position
//! slot no enabled vector lands in, the channel of an enabled output that the export does not enable, a compressed export, and POS4
//! (target 16), which PA_CL_VS_OUT_CNTL gives no vector.

use super::EmissionHook;
use super::what_if::{Visit, pops_checks::{Observer, POSITION_MISSING}};
use crate::{Enc, Inst};
use crate::seal::{Evaluation, EvaluationPolicy, Input, WitnessBatch};

/// Bits of PA_CL_VS_OUT_CNTL the layout reads: the clip and cull enables (0..15), the four USE_VTX outputs (16..19) and the three
/// vector enables (21..23). The kill flag (20), the side bus (24), the GS cut flag (25), the line width (27) and the shading rate bits
/// (28..30) change no export here (a draw refuses the outputs it does not carry, `drawstate::assembly`).
pub const MASK: u32 = 0x00EF_FFFF;

/// The first position export after POS0.
pub const POS1: u32 = 13;
/// The last position target (POS4, target 16); no vector of PA_CL_VS_OUT_CNTL lands there.
pub const POS4: u32 = 16;

pub mod refusal {
    /// An enabled clip or cull distance (CLIP_DIST_ENA_n or CULL_DIST_ENA_n) whose vector enable is clear: the distance is in no export.
    pub const DISTANCE_VECTOR_OFF: &str = "vs_out_distance_vector_off";
    /// The device does not offer `shaderClipDistance`.
    pub const DEVICE_CLIP: &str = "vs_out_device:shaderClipDistance";
    /// The device does not offer `shaderCullDistance`.
    pub const DEVICE_CULL: &str = "vs_out_device:shaderCullDistance";
    /// The device does not offer `shaderOutputLayer`.
    pub const DEVICE_LAYER: &str = "vs_out_device:shaderOutputLayer";
    /// The device does not offer `shaderOutputViewportIndex`.
    pub const DEVICE_VIEWPORT: &str = "vs_out_device:shaderOutputViewportIndex";
    /// The device does not offer VK_EXT_shader_viewport_index_layer (the capability the SPIR-V 1.3 module declares).
    pub const DEVICE_VIEWPORT_LAYER_EXT: &str = "vs_out_device:VK_EXT_shader_viewport_index_layer";
    /// The device does not offer `multiViewport`: the capability `ShaderViewportIndexLayerEXT` implicitly declares `MultiViewport`
    /// (SPIR-V, Capability table: "ShaderViewportIndexLayerEXT ... Implicitly Declares MultiViewport"), and Vulkan's SPIR-V
    /// environment requires `VkPhysicalDeviceFeatures::multiViewport` for `MultiViewport` (spirvenv, capabilities).
    pub const DEVICE_MULTI_VIEWPORT: &str = "vs_out_device:multiViewport";
    /// The device's `maxViewports` is under the sixteen viewports the index field (PA_CL_VS_OUT_CNTL misc vector z[19:16], four bits) names.
    pub const DEVICE_MAX_VIEWPORTS: &str = "vs_out_device:maxViewports";
    /// The clip distances (the two Z planes of `Spec::clip_planes` and the stage's own) are more than `maxClipDistances`.
    pub const DEVICE_MAX_CLIP: &str = "vs_out_device:maxClipDistances";
    /// The cull distances are more than `maxCullDistances`.
    pub const DEVICE_MAX_CULL: &str = "vs_out_device:maxCullDistances";
    /// Clip and cull distances together are more than `maxCombinedClipAndCullDistances`.
    pub const DEVICE_MAX_COMBINED: &str = "vs_out_device:maxCombinedClipAndCullDistances";
}

/// What a device offers the vertex stage's outputs: Vulkan's reported features, properties and limits, nothing keyed to a card
/// (owner G372). All false and zero (a made-up device with nothing) refuses every output but the point size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Offer {
    /// `shaderClipDistance` (enabled).
    pub clip_distance: bool,
    /// `shaderCullDistance` (enabled).
    pub cull_distance: bool,
    /// `VkPhysicalDeviceVulkan12Features::shaderOutputLayer` (enabled).
    pub output_layer: bool,
    /// `VkPhysicalDeviceVulkan12Features::shaderOutputViewportIndex` (enabled).
    pub output_viewport_index: bool,
    /// VK_EXT_shader_viewport_index_layer (enabled): the `ShaderViewportIndexLayerEXT` capability, valid in a SPIR-V 1.3 module.
    pub viewport_index_layer_ext: bool,
    /// `VkPhysicalDeviceFeatures::multiViewport` (enabled): more than one viewport, and the `MultiViewport` capability.
    pub multi_viewport: bool,
    /// `VkPhysicalDeviceLimits::maxClipDistances`, `maxCullDistances` and `maxCombinedClipAndCullDistances`.
    pub max_clip: u32,
    pub max_cull: u32,
    pub max_combined: u32,
    /// `VkPhysicalDeviceLimits::maxViewports`: the viewports a draw whose stage writes `ViewportIndex` sets (sixteen).
    pub max_viewports: u32,
    /// `VkPhysicalDeviceLimits::maxFramebufferLayers`: the layers of a rendering whose stage writes `Layer`. Zero: a made-up report that
    /// states no limit (no layered rendering is offered).
    pub max_framebuffer_layers: u32,
}

/// The viewports a stage that writes `ViewportIndex` is drawn with: the field is four bits (misc vector z[19:16]).
pub const VIEWPORTS: u32 = 16;

/// The vector of a position export after POS0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vector {
    /// Point size, edge flag, layer and viewport index.
    Misc,
    /// Distances 0 to 3.
    CcDist0,
    /// Distances 4 to 7.
    CcDist1,
}

/// The layout of one draw's position exports: PA_CL_VS_OUT_CNTL under [`MASK`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout(pub u32);

impl Layout {
    pub fn of(word: u32) -> Layout {
        Layout(word & MASK)
    }

    fn bit(self, n: u32) -> bool {
        self.0 >> n & 1 != 0
    }

    /// The vector enables, misc first (bits 21, 22, 23).
    pub fn has(self, v: Vector) -> bool {
        self.bit(match v {
            Vector::Misc => 21,
            Vector::CcDist0 => 22,
            Vector::CcDist1 => 23,
        })
    }

    /// The vector that export target `target` (13 to 15) carries: the enabled vectors take POS1, POS2, POS3 in order.
    pub fn vector_at(self, target: u32) -> Option<Vector> {
        let enabled = [Vector::Misc, Vector::CcDist0, Vector::CcDist1].into_iter().filter(|&v| self.has(v));
        enabled.enumerate().find(|&(k, _)| POS1 + k as u32 == target).map(|(_, v)| v)
    }

    /// The target `v` is exported to, when it is enabled.
    pub fn target_of(self, v: Vector) -> Option<u32> {
        (POS1..POS4).find(|&t| self.vector_at(t) == Some(v))
    }

    /// USE_VTX_POINT_SIZE: the misc vector's x is the point size.
    pub fn point_size(self) -> bool {
        self.bit(16) && self.has(Vector::Misc)
    }

    /// USE_VTX_EDGE_FLAG: the misc vector's y is the edge flag.
    pub fn edge_flag(self) -> bool {
        self.bit(17) && self.has(Vector::Misc)
    }

    /// USE_VTX_RENDER_TARGET_INDX: the misc vector's z bits [10:0] are the layer.
    pub fn layer(self) -> bool {
        self.bit(18) && self.has(Vector::Misc)
    }

    /// USE_VTX_VIEWPORT_INDX: the misc vector's z bits [19:16] are the viewport index.
    pub fn viewport(self) -> bool {
        self.bit(19) && self.has(Vector::Misc)
    }

    /// The distances that clip (CLIP_DIST_ENA_n), as a mask over the eight slots.
    pub fn clip_slots(self) -> u8 {
        (self.0 & 0xFF) as u8
    }

    /// The distances that only cull (CULL_DIST_ENA_n without CLIP_DIST_ENA_n).
    pub fn cull_slots(self) -> u8 {
        ((self.0 >> 8 & 0xFF) as u8) & !self.clip_slots()
    }

    /// The distances either enabled bit names.
    pub fn slots(self) -> u8 {
        self.clip_slots() | self.cull_slots()
    }

    /// How many `ClipDistance` elements the stage's own clip distances take, and how many `CullDistance` elements.
    pub fn counts(self) -> (u32, u32) {
        (self.clip_slots().count_ones(), self.cull_slots().count_ones())
    }

    /// The `ClipDistance` element (after `base` elements before it) and the `CullDistance` element of distance `slot`: the
    /// enabled distances of a kind are packed in slot order.
    pub fn clip_index(self, slot: u32, base: u32) -> Option<u32> {
        (self.clip_slots() >> slot & 1 != 0).then(|| base + (self.clip_slots() & ((1u32 << slot) - 1) as u8).count_ones())
    }

    pub fn cull_index(self, slot: u32) -> Option<u32> {
        (self.cull_slots() >> slot & 1 != 0).then(|| (self.cull_slots() & ((1u32 << slot) - 1) as u8).count_ones())
    }

    /// The vector distance `slot` is in.
    pub fn distance_vector(slot: u32) -> Vector {
        if slot < 4 { Vector::CcDist0 } else { Vector::CcDist1 }
    }

    /// Whether the layout uses any output of the stage's exports after POS0 (a word with none only shifts nothing).
    pub fn used(self) -> bool {
        self.point_size() || self.layer() || self.viewport() || self.slots() != 0
    }

    /// The layout's own consistency: an enabled distance sits in an enabled vector.
    pub fn check(self) -> Result<(), &'static str> {
        self.check_evaluated(&mut Evaluation::off())
    }

    /// Check the recorded position layout while retaining its adopted decision.
    pub fn check_evaluated<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
        let result = self.decide_layout(evaluation);
        crate::consume_decision!(P, evaluation, "position.layout.consume", result)
    }

    #[inline(always)]
    fn decide_layout<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
        if self.distance_vectors_present() {
            crate::decide!(P, evaluation, "position.layout.pass", Ok(()))
        } else {
            crate::decide!(P, evaluation, "position.layout.fail", Err(refusal::DISTANCE_VECTOR_OFF))
        }
    }

    pub(super) fn distance_vectors_present(self) -> bool {
        let live = self.slots();
        (0..8).all(|n| live >> n & 1 == 0 || self.has(Layout::distance_vector(n)))
    }

    /// What the device must offer for this layout, as a named refusal of the first thing it lacks.
    /// The two Z planes count toward the device limits when the stage writes them.
    pub fn check_offer(self, offer: &Offer, planes: u32) -> Result<(), &'static str> {
        self.check_offer_native(offer, planes, &mut super::what_if::emit_checks::NoEmissionVisits)
    }

    pub fn check_offer_sealed(
        self, offer: &Offer, planes: u32, batch: &mut WitnessBatch, input: impl FnMut(&'static str, u64) -> Option<Input>,
    ) -> Result<(), &'static str> {
        let mut emission = super::emission_seal::input_trace(batch, input);
        self.check_offer_native(offer, planes, &mut emission)
    }

    #[inline(always)]
    fn check_offer_native(
        self, offer: &Offer, planes: u32, emission: &mut impl EmissionHook,
    ) -> Result<(), &'static str> {
        self.check_offer_with(offer, planes, |check, verdict| {
            let Some(offered) = verdict else { return Ok(()) };
            emission.evaluate(check.row(), u64::from(self.0), |evaluation| check.decide(evaluation, offered))
        })
    }

    fn check_offer_with(
        self,
        offer: &Offer,
        planes: u32,
        mut check: impl FnMut(OfferCheck, Option<bool>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        use OfferCheck::*;
        let (clips, culls) = self.counts();
        check(Clip, (clips > 0).then_some(offer.clip_distance))?;
        check(MaxClip, (clips > 0).then(|| planes + clips <= offer.max_clip))?;
        check(Cull, (culls > 0).then_some(offer.cull_distance))?;
        check(MaxCull, (culls > 0).then(|| culls <= offer.max_cull))?;
        check(Combined, ((clips > 0 || culls > 0) && offer.max_combined != 0)
            .then(|| planes + clips + culls <= offer.max_combined))?;
        check(Layer, self.layer().then_some(offer.output_layer))?;
        check(Viewport, self.viewport().then_some(offer.output_viewport_index))?;
        // The module's capability declares MultiViewport for either output.
        let layer_or_viewport = self.layer() || self.viewport();
        check(ViewportLayerExt, layer_or_viewport.then_some(offer.viewport_index_layer_ext))?;
        check(MultiViewport, layer_or_viewport.then_some(offer.multi_viewport))?;
        check(MaxViewports, self.viewport().then_some(offer.max_viewports >= VIEWPORTS))?;
        Ok(())
    }

    /// Observe every offer term under the same layout. No failed sibling
    /// suppresses another check. None means the layout does not use it.
    pub(super) fn visit_offer(self, offer: &Offer, planes: u32, mut visit: impl FnMut(OfferCheck, Option<bool>)) {
        let _ = self.check_offer_with(offer, planes, |check, verdict| {
            visit(check, verdict);
            Ok(())
        });
    }

}

#[derive(Clone, Copy)]
pub(super) enum OfferCheck {
    Clip,
    MaxClip,
    Cull,
    MaxCull,
    Combined,
    Layer,
    Viewport,
    ViewportLayerExt,
    MultiViewport,
    MaxViewports,
}

impl OfferCheck {
    #[inline(always)]
    fn row(self) -> &'static str {
        match self {
            Self::Clip => "site.906e5da653c8.1",
            Self::MaxClip => "site.3533311820a4.1",
            Self::Cull => "site.0d27375d91a3.1",
            Self::MaxCull => "site.e78b15ea2b5f.1",
            Self::Combined => "site.0e6c92a6630c.1",
            Self::Layer => "site.7c0715457389.1",
            Self::Viewport => "site.5adf44166e64.1",
            Self::ViewportLayerExt => "site.1ada4d437ceb.1",
            Self::MultiViewport => "site.25a1c0c1f4a6.1",
            Self::MaxViewports => "site.6f9a5ba6fa86.1",
        }
    }

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(self, evaluation: &mut Evaluation<'_, P>, offered: bool) -> Result<(), &'static str> {
        match (self, offered) {
            (Self::Clip, true) => crate::decide!(P, evaluation, "position.offer.clip.pass", Ok(())),
            (Self::Clip, false) => crate::decide!(P, evaluation, "position.offer.clip.fail", Err(refusal::DEVICE_CLIP)),
            (Self::MaxClip, true) => crate::decide!(P, evaluation, "position.offer.max_clip.pass", Ok(())),
            (Self::MaxClip, false) => crate::decide!(P, evaluation, "position.offer.max_clip.fail", Err(refusal::DEVICE_MAX_CLIP)),
            (Self::Cull, true) => crate::decide!(P, evaluation, "position.offer.cull.pass", Ok(())),
            (Self::Cull, false) => crate::decide!(P, evaluation, "position.offer.cull.fail", Err(refusal::DEVICE_CULL)),
            (Self::MaxCull, true) => crate::decide!(P, evaluation, "position.offer.max_cull.pass", Ok(())),
            (Self::MaxCull, false) => crate::decide!(P, evaluation, "position.offer.max_cull.fail", Err(refusal::DEVICE_MAX_CULL)),
            (Self::Combined, true) => crate::decide!(P, evaluation, "position.offer.combined.pass", Ok(())),
            (Self::Combined, false) => crate::decide!(P, evaluation, "position.offer.combined.fail", Err(refusal::DEVICE_MAX_COMBINED)),
            (Self::Layer, true) => crate::decide!(P, evaluation, "position.offer.layer.pass", Ok(())),
            (Self::Layer, false) => crate::decide!(P, evaluation, "position.offer.layer.fail", Err(refusal::DEVICE_LAYER)),
            (Self::Viewport, true) => crate::decide!(P, evaluation, "position.offer.viewport.pass", Ok(())),
            (Self::Viewport, false) => crate::decide!(P, evaluation, "position.offer.viewport.fail", Err(refusal::DEVICE_VIEWPORT)),
            (Self::ViewportLayerExt, true) => crate::decide!(P, evaluation, "position.offer.viewport_layer_ext.pass", Ok(())),
            (Self::ViewportLayerExt, false) => crate::decide!(P, evaluation, "position.offer.viewport_layer_ext.fail", Err(refusal::DEVICE_VIEWPORT_LAYER_EXT)),
            (Self::MultiViewport, true) => crate::decide!(P, evaluation, "position.offer.multi_viewport.pass", Ok(())),
            (Self::MultiViewport, false) => crate::decide!(P, evaluation, "position.offer.multi_viewport.fail", Err(refusal::DEVICE_MULTI_VIEWPORT)),
            (Self::MaxViewports, true) => crate::decide!(P, evaluation, "position.offer.max_viewports.pass", Ok(())),
            (Self::MaxViewports, false) => crate::decide!(P, evaluation, "position.offer.max_viewports.fail", Err(refusal::DEVICE_MAX_VIEWPORTS)),
        }
    }
}

/// Whether the program exports to a position target after POS0 (13 to 16): only such a program's translation depends on the layout.
pub fn exports_pos1(insts: &[Inst]) -> bool {
    insts.iter().any(|i| i.enc == Enc::Exp && (POS1..=POS4).contains(&i.exp_target()))
}

/// The layout a stage is translated for: `word` (PA_CL_VS_OUT_CNTL) under [`MASK`] when the program exports after POS0, else
/// none (its translation is the same whatever the word holds, so its spec and key stay as they were).
pub fn spec_word(insts: &[Inst], word: u32) -> Option<u32> {
    exports_pos1(insts).then_some(word & MASK)
}


// ---------------------------------------------------------------------------------------------
// The translation of an export
// ---------------------------------------------------------------------------------------------

use super::{e, ok, R, T};
use rspirv::spirv::{self, BuiltIn, StorageClass, Word};

/// Bits of `T::pos_seen`: distance slot n is bit n, then the point size, the layer and the viewport index.
const SEEN_PSIZE: u32 = 1 << 8;
const SEEN_LAYER: u32 = 1 << 9;
const SEEN_VIEWPORT: u32 = 1 << 10;

/// The stage's `ClipDistance` variable and its length: the two Z planes first when the stage has them (`Spec::clip_planes`,
/// elements 0 and 1), then the stage's own clip distances (`Spec::vs_out`) in slot order. One variable: a Vulkan entry point has one
/// `ClipDistance` array.
pub(super) fn clip_var<H: EmissionHook>(tr: &mut T<'_, H>) -> (Word, u32) {
    let planes = if tr.spec.clip_planes { 2 } else { 0 };
    let own = tr.spec.vs_out.map_or(0, |w| Layout::of(w).counts().0);
    // The vertex form's user planes and x, y planes follow the stage's own (`PaForm::clip_elements`).
    let len = planes + own + tr.spec.pa_form.clip_elements();
    if let Some(v) = tr.clip_var {
        return (v, len);
    }
    let f = tr.t.f32;
    let n = tr.u(len);
    let arr = tr.b.type_array(f, n);
    tr.b.capability(spirv::Capability::ClipDistance);
    let v = tr.output(arr, Some(BuiltIn::ClipDistance), None);
    tr.clip_var = Some(v);
    (v, len)
}

/// The stage's `CullDistance` variable and its length: the stage's own cull distances in slot order, then the vertex form's user planes when
/// they cull (`PaForm::cull_elements`). One variable per entry point.
pub(super) fn cull_var<H: EmissionHook>(tr: &mut T<'_, H>) -> (Word, u32) {
    let own = tr.spec.vs_out.map_or(0, |w| Layout::of(w).counts().1);
    let len = own + tr.spec.pa_form.cull_elements();
    if let Some(v) = tr.cull_var {
        return (v, len);
    }
    let f = tr.t.f32;
    let n = tr.u(len);
    let arr = tr.b.type_array(f, n);
    tr.b.capability(spirv::Capability::CullDistance);
    let v = tr.output(arr, Some(BuiltIn::CullDistance), None);
    tr.cull_var = Some(v);
    (v, len)
}

pub(super) fn uncompressed_position(ins: &Inst) -> bool {
    !ins.exp_compr()
}

pub(super) fn position_channel_enabled(en: u32, channel: u32) -> bool {
    en >> channel & 1 != 0
}

#[inline(always)]
fn compression<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, ins: &Inst) -> bool {
    if uncompressed_position(ins) {
        crate::decide!(P, evaluation, "position.compression.pass", true)
    } else {
        crate::decide!(P, evaluation, "position.compression.fail", false)
    }
}

#[inline(always)]
fn export_vector<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, layout: Layout, target: u32) -> Option<Vector> {
    match layout.vector_at(target) {
        Some(vector) => crate::decide!(P, evaluation, "position.vector.pass", Some(vector)),
        None => crate::decide!(P, evaluation, "position.vector.fail", None),
    }
}

#[inline(always)]
fn enabled_channel<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, en: u32, channel: u32) -> bool {
    if position_channel_enabled(en, channel) {
        crate::decide!(P, evaluation, "position.channel.pass", true)
    } else {
        crate::decide!(P, evaluation, "position.channel.fail", false)
    }
}

#[inline(always)]
fn output_written<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, seen: u32, bit: u32) -> bool {
    if seen & bit != 0 {
        crate::decide!(P, evaluation, "position.written.pass", true)
    } else {
        crate::decide!(P, evaluation, "position.written.fail", false)
    }
}

/// An export to POS1 to POS3 of a stage with a layout (`Spec::vs_out`): the vector the layout puts at that target, into the built-ins
/// it carries (the module's doc). Cost: no work beyond the stores of the outputs the layout names (one scalar store per enabled
/// distance, point size, layer and viewport index; a bit-field extract for the layer and the viewport index); a stage with no such
/// export has none of this.
pub(super) fn export<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, w: u32, vals: &[Word]) -> R<()> {
    let tgt = ins.exp_target();
    let l = Layout::of(w);
    let pos = tgt - POS1 + 1;
    if !tr.emission.evaluate("site.4d4f2f99cbe6.1", u64::from(ins.pc), |evaluation| compression(evaluation, ins)) {
        tr.warn(format!("{:#x}: export to pos{pos} is compressed: export_pos_compressed (the position exports are 32-bit)", ins.pc));
        return Ok(());
    }
    let Some(vector) = tr.emission.evaluate("site.dcbed3d88a89.1", u64::from(ins.pc), |evaluation| export_vector(evaluation, l, tgt)) else {
        tr.warn(format!(
            "{:#x}: export to pos{pos} ignored: export_pos_unconsumed (no vector of PA_CL_VS_OUT_CNTL {w:#x} lands in it)",
            ins.pc
        ));
        return Ok(());
    };
    let en = ins.exp_en();
    let channel = |tr: &mut T<'_, H>, c: u32, slot: u32, what: &str| {
        let on = tr.emission.evaluate("site.ea6acfba2747.1", u64::from((ins.pc << 4) | slot),
            |evaluation| enabled_channel(evaluation, en, c));
        if !on {
            tr.warn(format!("{:#x}: export to pos{pos} does not enable the channel of {what}: export_pos_channel_disabled", ins.pc));
        }
        on
    };
    match vector {
        Vector::Misc => {
            if l.point_size() && channel(tr, 0, 8, "the point size") {
                let var = point_size_var(tr);
                let x = tr.to_f(vals[0])?;
                ok(tr.b.store(var, x, None, []))?;
                tr.pos_seen |= SEEN_PSIZE;
            }
            // (The edge flag, channel 1, is no built-in: Vulkan has none ("VK_POLYGON_MODE_LINE specifies that polygon edges are drawn as
            // line segments", primsrast.adoc, Polygon Mode: every edge), so a draw takes it only where the polygon mode is fill, where it
            // is inert, `drawstate::vs_out_outputs`.)
            if l.layer() && channel(tr, 2, 9, "the layer") {
                let u = tr.t.u32;
                let var = match tr.out_layer {
                    Some(v) => v,
                    None => {
                        viewport_layer_capability(tr);
                        let v = tr.output(u, Some(BuiltIn::Layer), None);
                        tr.out_layer = Some(v);
                        v
                    }
                };
                let z = tr.to_u(vals[2])?;
                let (lo, n) = (tr.u(0), tr.u(11));
                let layer = e(tr.b.bit_field_u_extract(u, None, z, lo, n))?;
                ok(tr.b.store(var, layer, None, []))?;
                tr.pos_seen |= SEEN_LAYER;
            }
            if l.viewport() && channel(tr, 2, 10, "the viewport index") {
                let u = tr.t.u32;
                let var = match tr.out_viewport {
                    Some(v) => v,
                    None => {
                        viewport_layer_capability(tr);
                        let v = tr.output(u, Some(BuiltIn::ViewportIndex), None);
                        tr.out_viewport = Some(v);
                        v
                    }
                };
                let z = tr.to_u(vals[2])?;
                let (lo, n) = (tr.u(16), tr.u(4));
                let index = e(tr.b.bit_field_u_extract(u, None, z, lo, n))?;
                ok(tr.b.store(var, index, None, []))?;
                tr.pos_seen |= SEEN_VIEWPORT;
            }
        }
        Vector::CcDist0 | Vector::CcDist1 => {
            let k = if vector == Vector::CcDist0 { 0 } else { 1 };
            for c in 0..4u32 {
                let slot = 4 * k + c;
                let planes = if tr.spec.clip_planes { 2 } else { 0 };
                let (clip, cull) = (l.clip_index(slot, planes), l.cull_index(slot));
                if clip.is_none() && cull.is_none() {
                    continue;
                }
                if !channel(tr, c, slot, &format!("distance {slot}")) {
                    continue;
                }
                let f = tr.t.f32;
                let (var, at) = match (clip, cull) {
                    (Some(i), _) => (clip_var(tr).0, i),
                    (None, Some(j)) => {
                        (cull_var(tr).0, j)
                    }
                    (None, None) => unreachable!("skipped above"),
                };
                let value = tr.to_f(vals[c as usize])?;
                let p = tr.b.type_pointer(None, StorageClass::Output, f);
                let at = tr.u(at);
                let elem = e(tr.b.access_chain(p, None, var, [at]))?;
                ok(tr.b.store(elem, value, None, []))?;
                tr.pos_seen |= 1 << slot;
            }
        }
    }
    Ok(())
}

/// `ShaderViewportIndexLayerEXT` (SPV_EXT_shader_viewport_index_layer): the capability that lets a SPIR-V 1.3 vertex stage write
/// `Layer` and `ViewportIndex` (`ShaderLayer` and `ShaderViewportIndex` are SPIR-V 1.5 capabilities). Vulkan (VkPhysicalDeviceVulkan12Features
/// shaderOutputLayer and shaderOutputViewportIndex: "If this feature is not enabled, the Layer built-in decoration must not be used on
/// outputs in vertex or tessellation evaluation shaders"); the device must offer both and the extension (`Layout::check_offer`).
///
/// The capability implicitly declares `MultiViewport` (SPIR-V, Capability table), whose Vulkan feature is `multiViewport` (spirvenv,
/// capabilities): `Layout::check_offer` asks for it for either output (`DEVICE_MULTI_VIEWPORT`).
fn viewport_layer_capability<H: EmissionHook>(tr: &mut T<'_, H>) {
    tr.b.capability(spirv::Capability::ShaderViewportIndexLayerEXT);
    tr.b.extension("SPV_EXT_shader_viewport_index_layer");
}

/// The stage's one `PointSize` output, made at its first writer: the program's export of the size (USE_VTX_POINT_SIZE) or, where the layout does
/// not have it, the draw's size (`mem::point_size`, `Spec::clip_planes`). Vulkan has one `PointSize` per stage, so the two sources share it.
pub(super) fn point_size_var<H: EmissionHook>(tr: &mut T<'_, H>) -> Word {
    match tr.out_psize {
        Some(v) => v,
        None => {
            let f = tr.t.f32;
            let v = tr.output(f, Some(BuiltIn::PointSize), None);
            tr.out_psize = Some(v);
            v
        }
    }
}

/// Whether the stage's program is the source of its point size: PA_CL_VS_OUT_CNTL.USE_VTX_POINT_SIZE (bit 16) is set in the layout the draw gave
/// (`Spec::vs_out`). Then the position export writes `PointSize` and the draw's own size (`Spec::clip_planes`) is not written; without the bit
/// the program's misc vector, if exported, is not read for the size and the draw's size is the one write. Either way `PointSize` is written
/// once per stage.
pub fn program_sets_point_size(vs_out: Option<u32>) -> bool {
    vs_out.is_some_and(|w| Layout::of(w).point_size())
}

/// The end of a vertex stage's translation: an output the layout enables that no export wrote is a named refusal (the hardware would
/// read what the program never exported).
pub(super) fn finish<const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) {
    let Some(w) = tr.spec.vs_out else { return };
    let l = Layout::of(w);
    let seen = tr.pos_seen;
    let mut missing = Vec::new();
    for slot in 0..8u32 {
        if l.slots() >> slot & 1 != 0 && l.has(Layout::distance_vector(slot)) {
            let written = tr.emission.evaluate("site.fccd5fc08883.1", u64::from(slot),
                |evaluation| output_written(evaluation, seen, 1 << slot));
            if REPLAY {
                observer.check(POSITION_MISSING, u64::from(slot), written);
            }
            if !written {
                missing.push(format!("distance {slot}"));
            }
        }
    }
    for (on, bit, what) in [(l.point_size(), SEEN_PSIZE, "the point size"), (l.layer(), SEEN_LAYER, "the layer"), (l.viewport(), SEEN_VIEWPORT, "the viewport index")] {
        if on {
            let written = tr.emission.evaluate("site.fccd5fc08883.1", u64::from(bit.trailing_zeros()),
                |evaluation| output_written(evaluation, seen, bit));
            if REPLAY {
                observer.check(POSITION_MISSING, u64::from(bit.trailing_zeros()), written);
            }
            if !written {
                missing.push(what.to_string());
            }
        }
    }
    for what in missing {
        tr.warn(format!("PA_CL_VS_OUT_CNTL {w:#x} enables {what} and no export to the position slots wrote it: export_pos_missing"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MISC: u32 = 1 << 21;
    const CC0: u32 = 1 << 22;
    const CC1: u32 = 1 << 23;

    #[test]
    fn vectors_take_the_next_position_target_in_order() {
        let t = |w: u32| (POS1..=POS4).map(|g| Layout::of(w).vector_at(g)).collect::<Vec<_>>();
        use Vector::*;
        assert_eq!(t(0), [None; 4]);
        assert_eq!(t(MISC), [Some(Misc), None, None, None]);
        assert_eq!(t(CC0), [Some(CcDist0), None, None, None]);
        assert_eq!(t(CC1), [Some(CcDist1), None, None, None]);
        assert_eq!(t(MISC | CC0), [Some(Misc), Some(CcDist0), None, None]);
        assert_eq!(t(MISC | CC1), [Some(Misc), Some(CcDist1), None, None]);
        assert_eq!(t(CC0 | CC1), [Some(CcDist0), Some(CcDist1), None, None]);
        assert_eq!(t(MISC | CC0 | CC1), [Some(Misc), Some(CcDist0), Some(CcDist1), None]);
        for w in [MISC, CC0, MISC | CC1, MISC | CC0 | CC1] {
            let l = Layout::of(w);
            for v in [Misc, CcDist0, CcDist1] {
                assert_eq!(l.target_of(v).and_then(|g| l.vector_at(g)).is_some(), l.has(v), "{w:#x} {v:?}");
            }
        }
    }

    #[test]
    fn a_distance_is_a_clip_distance_a_cull_distance_or_none() {
        // RADV: the cull bit of every enabled distance, the clip bit of the clip distances.
        let radv = Layout::of(0x3F | 0x3F << 8 | CC0 | CC1);
        assert_eq!((radv.clip_slots(), radv.cull_slots()), (0x3F, 0));
        assert_eq!(radv.counts(), (6, 0));
        // radeonsi: clip distances 0 and 1, cull distances 2 and 3 with only their cull bits.
        let si = Layout::of(0b11 | 0b1100 << 8 | CC0);
        assert_eq!((si.clip_slots(), si.cull_slots()), (0b11, 0b1100));
        assert_eq!((si.clip_index(0, 2), si.clip_index(1, 2), si.clip_index(2, 2)), (Some(2), Some(3), None));
        assert_eq!((si.cull_index(2), si.cull_index(3), si.cull_index(0)), (Some(0), Some(1), None));
        // A sparse set packs in slot order.
        let sparse = Layout::of(0b1010_0101 | CC0 | CC1);
        assert_eq!([0, 2, 5, 7].map(|n| sparse.clip_index(n, 0)), [Some(0), Some(1), Some(2), Some(3)]);
        assert_eq!(Layout::of(0).counts(), (0, 0));
    }

    #[test]
    fn the_misc_outputs_need_the_misc_vector() {
        let all = 0xF << 16;
        let l = Layout::of(all);
        assert!(!l.point_size() && !l.edge_flag() && !l.layer() && !l.viewport() && !l.used());
        let l = Layout::of(all | MISC);
        assert!(l.point_size() && l.edge_flag() && l.layer() && l.viewport() && l.used());
        for (bit, f) in [(16, Layout::point_size as fn(Layout) -> bool), (17, Layout::edge_flag), (18, Layout::layer), (19, Layout::viewport)] {
            let l = Layout::of(1 << bit | MISC);
            assert!(f(l));
            assert!(!f(Layout::of(MISC)));
        }
    }

    #[test]
    fn an_enabled_distance_needs_its_vector() {
        assert_eq!(Layout::of(0).check(), Ok(()));
        assert_eq!(Layout::of(MISC | CC0 | CC1).check(), Ok(()));
        assert_eq!(Layout::of(CC0 | 0xF).check(), Ok(()));
        for n in 0..8u32 {
            let own = if n < 4 { CC0 } else { CC1 };
            let other = if n < 4 { CC1 } else { CC0 };
            assert_eq!(Layout::of(1 << n | own).check(), Ok(()), "clip {n}");
            assert_eq!(Layout::of(1 << (8 + n) | own).check(), Ok(()), "cull {n}");
            assert_eq!(Layout::of(1 << n | other).check(), Err(refusal::DISTANCE_VECTOR_OFF), "clip {n}");
            assert_eq!(Layout::of(1 << (8 + n) | MISC).check(), Err(refusal::DISTANCE_VECTOR_OFF), "cull {n}");
        }
    }

    // ---- the translation: each position export lands in the built-in its layout names ----

    use super::super::tests::cs_spec;
    use super::super::*;
    use rspirv::dr::{Module, Operand};
    use std::collections::BTreeMap;

    fn exp(target: u32, en: u32, compr: bool) -> [u32; 2] {
        [0xF800_0000 | (target << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100]
    }

    /// A vertex stage that exports `pos0` (POS0, all four channels) and then each of `exports` as (target, EN, compressed).
    fn vertex(word: Option<u32>, planes: bool, exports: &[(u32, u32, bool)]) -> Output {
        let (code, plan, spec) = vertex_inputs(word, planes, exports);
        translate(&code, &plan, &spec).unwrap()
    }

    fn vertex_inputs(word: Option<u32>, planes: bool, exports: &[(u32, u32, bool)]) -> (Vec<Inst>, Plan, Spec) {
        let mut words = exp(12, 0xF, false).to_vec();
        for &(t, en, c) in exports {
            words.extend(exp(t, en, c));
        }
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.clip_planes = planes;
        spec.vs_out = word;
        (code, plan, spec)
    }

    fn module(out: &Output) -> Module {
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        loader.module()
    }

    fn constant(m: &Module, id: u32) -> Option<u32> {
        m.types_global_values.iter().find(|i| i.result_id == Some(id) && i.class.opcode == spirv::Op::Constant).and_then(|i| match i.operands.first() {
            Some(Operand::LiteralBit32(v)) => Some(*v),
            _ => None,
        })
    }

    /// The built-in outputs of the module: the built-in and the length of its array (0 for a scalar).
    fn builtins(m: &Module) -> BTreeMap<String, u32> {
        let mut found = BTreeMap::new();
        for d in m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate) {
            let (Some(Operand::IdRef(var)), Some(Operand::BuiltIn(b))) = (d.operands.first(), d.operands.get(2)) else { continue };
            // The outputs only: the position, and the inputs of the vertex stage (its own ids, not this layout's).
            if matches!(b, spirv::BuiltIn::Position | spirv::BuiltIn::VertexIndex | spirv::BuiltIn::InstanceIndex | spirv::BuiltIn::BaseInstance) {
                continue;
            }
            let ptr = m.types_global_values.iter().find(|i| i.result_id == Some(*var)).and_then(|i| i.result_type).unwrap();
            let pointee = m.types_global_values.iter().find(|i| i.result_id == Some(ptr)).map(|i| match i.operands[1] {
                Operand::IdRef(t) => t,
                _ => panic!("pointer"),
            }).unwrap();
            let len = m.types_global_values.iter().find(|i| i.result_id == Some(pointee) && i.class.opcode == spirv::Op::TypeArray).map_or(0, |a| match a.operands[1] {
                Operand::IdRef(c) => constant(m, c).unwrap(),
                _ => 0,
            });
            found.insert(format!("{b:?}"), len);
        }
        found
    }

    fn capabilities(m: &Module) -> Vec<String> {
        m.capabilities.iter().filter_map(|c| match c.operands.first() {
            Some(Operand::Capability(c)) => Some(format!("{c:?}")),
            _ => None,
        }).collect()
    }

    fn extensions(m: &Module) -> Vec<String> {
        m.extensions.iter().filter_map(|c| match c.operands.first() {
            Some(Operand::LiteralString(s)) => Some(s.clone()),
            _ => None,
        }).collect()
    }

    fn want(list: &[(&str, u32)]) -> BTreeMap<String, u32> {
        list.iter().map(|&(k, v)| (k.to_string(), v)).collect()
    }

    /// POS1 to POS3 of every combination of the three vector enables land in the built-ins the layout names, in the order misc,
    /// CCDIST0, CCDIST1, each at the next target; nothing is left unwritten and nothing warns.
    #[test]
    fn every_vector_combination_lands_in_its_built_ins() {
        for combo in 0..8u32 {
            let (misc, cc0, cc1) = (combo & 1 != 0, combo & 2 != 0, combo & 4 != 0);
            // Point size, layer and viewport index in the misc vector; clip distances 0 and 1 in CCDIST0; clip distance 4 and cull
            // distance 6 (its cull bit alone, the radeonsi form) in CCDIST1. The USE_VTX bits are set whatever the vectors are: they
            // mean nothing without the misc vector.
            let word = 0xD0000 | u32::from(misc) << 21 | u32::from(cc0) << 22 | u32::from(cc1) << 23 | u32::from(cc0) * 0b11 | u32::from(cc1) * (1 << 4 | 1 << (8 + 6));
            let l = Layout::of(word);
            assert_eq!(l.check(), Ok(()), "combo {combo:03b}");
            let mut exports = Vec::new();
            if misc {
                exports.push((l.target_of(Vector::Misc).unwrap(), 0b0101, false));
            }
            if cc0 {
                exports.push((l.target_of(Vector::CcDist0).unwrap(), 0b0011, false));
            }
            if cc1 {
                exports.push((l.target_of(Vector::CcDist1).unwrap(), 0b0101, false));
            }
            let out = vertex(Some(word), false, &exports);
            assert!(out.warnings.is_empty(), "combo {combo:03b}: {:?}", out.warnings);
            let m = module(&out);
            let mut expect = Vec::new();
            if misc {
                expect.extend([("PointSize", 0), ("Layer", 0), ("ViewportIndex", 0)]);
            }
            let clips = u32::from(cc0) * 2 + u32::from(cc1);
            if clips > 0 {
                expect.push(("ClipDistance", clips));
            }
            if cc1 {
                expect.push(("CullDistance", 1));
            }
            assert_eq!(builtins(&m), want(&expect), "combo {combo:03b}");
            let (caps, exts) = (capabilities(&m), extensions(&m));
            assert_eq!(caps.contains(&"ShaderViewportIndexLayerEXT".to_string()), misc, "combo {combo:03b}");
            assert_eq!(exts.contains(&"SPV_EXT_shader_viewport_index_layer".to_string()), misc, "combo {combo:03b}");
            assert_eq!(caps.contains(&"ClipDistance".to_string()), clips > 0, "combo {combo:03b}");
            assert_eq!(caps.contains(&"CullDistance".to_string()), cc1, "combo {combo:03b}");
        }
    }

    /// Each misc output alone, and the shape of its value: the layer is bits [10:0] of z and the viewport index bits [19:16]
    /// (`ac_nir_export_position`), by a bit-field extract each.
    #[test]
    fn the_misc_outputs_take_their_bits_of_z() {
        let misc = 1 << 21;
        for (bit, name) in [(16u32, "PointSize"), (18, "Layer"), (19, "ViewportIndex")] {
            let out = vertex(Some(misc | 1 << bit), false, &[(13, 0b0101, false)]);
            assert!(out.warnings.is_empty(), "{name}: {:?}", out.warnings);
            assert_eq!(builtins(&module(&out)), want(&[(name, 0)]), "{name}");
        }
        // The edge flag is inert: no built-in, no warning.
        let out = vertex(Some(misc | 1 << 17), false, &[(13, 0b0101, false)]);
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert!(builtins(&module(&out)).is_empty());
        let m = module(&vertex(Some(misc | 3 << 18), false, &[(13, 0b0100, false)]));
        let mut fields = Vec::new();
        for f in m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter())).filter(|i| i.class.opcode == spirv::Op::BitFieldUExtract) {
            let k = |n: usize| match f.operands[n] {
                Operand::IdRef(c) => constant(&m, c).unwrap(),
                _ => panic!("operand"),
            };
            fields.push((k(1), k(2)));
        }
        fields.sort();
        assert_eq!(fields, [(0, 11), (16, 4)]);
    }

    /// A stage that has the two Z planes (`clip_planes`) and its own clip distances has one array: the planes first. Without own
    /// distances the module is the one it was (the same words as a stage with no layout).
    #[test]
    fn the_stages_own_clip_distances_follow_the_two_z_planes() {
        let word = 1 << 22 | 0b101;
        let m = module(&vertex(Some(word), true, &[(13, 0b0101, false)]));
        // (and the draw's `PointSize`, the same form's: no layout bit 16, so no program size)
        assert_eq!(builtins(&m), want(&[("ClipDistance", 4), ("PointSize", 0)]));
        // Where the layout has no distance the module is the stage's own, whatever the word holds.
        let plain = vertex(None, true, &[]);
        for w in [0, 1 << 21, 0xD0000 | 1 << 21] {
            let with = vertex(Some(w), true, &[]);
            if Layout::of(w).used() {
                assert!(with.warnings.iter().any(|x| x.contains("export_pos_missing")), "{w:#x}: {:?}", with.warnings);
            } else {
                assert_eq!(with.spirv, plain.spirv, "{w:#x}");
                assert!(with.warnings.is_empty());
            }
        }
        assert_eq!(builtins(&module(&plain)), want(&[("ClipDistance", 2), ("PointSize", 0)]));
        // Without the planes the stage's own distances are the whole array.
        assert_eq!(builtins(&module(&vertex(Some(word), false, &[(13, 0b0101, false)]))), want(&[("ClipDistance", 2)]));
    }

    /// The stores to the module's `PointSize` variables: (the number of variables, the number of stores to them).
    fn point_size_writes(m: &Module) -> (usize, usize) {
        let vars: Vec<u32> = m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate).filter_map(|d| match (d.operands.first(), d.operands.get(2)) {
            (Some(Operand::IdRef(v)), Some(Operand::BuiltIn(spirv::BuiltIn::PointSize))) => Some(*v),
            _ => None,
        }).collect();
        let stores = m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))
            .filter(|i| i.class.opcode == spirv::Op::Store && matches!(i.operands.first(), Some(Operand::IdRef(v)) if vars.contains(v))).count();
        (vars.len(), stores)
    }

    /// One `PointSize` write per vertex stage, whichever sources the stage has (the program's misc export under USE_VTX_POINT_SIZE, bit 16, and the
    /// draw's size under `clip_planes`): the program's where the bit is set (the draw's dword is not read for it), the draw's where it is not, none
    /// where neither applies; the one variable has one store.
    #[test]
    fn a_stage_with_both_point_size_sources_writes_one() {
        let misc = 1 << 21;
        let program = [(13, 0b0101, false)];
        for planes in [false, true] {
            // Bit 16 set: the program is the source, a draw size alongside it or not.
            let m = module(&vertex(Some(misc | 1 << 16), planes, &program));
            assert_eq!(point_size_writes(&m), (1, 1), "program size, planes {planes}");
            // Bit 16 clear (the misc vector enabled for the layer): the draw's size where the stage has it, else no PointSize.
            let out = vertex(Some(misc | 1 << 18), planes, &program);
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            assert_eq!(point_size_writes(&module(&out)), if planes { (1, 1) } else { (0, 0) }, "draw size, planes {planes}");
            // No layout at all: the draw's size alone.
            assert_eq!(point_size_writes(&module(&vertex(None, planes, &[]))), if planes { (1, 1) } else { (0, 0) }, "no layout, planes {planes}");
        }
        // The program's export enables no point size channel: a named warning, and the draw's size is not a stand-in for it.
        let out = vertex(Some(misc | 1 << 16), true, &[(13, 0b0100, false)]);
        assert!(out.warnings.iter().any(|w| w.contains("export_pos_channel_disabled")), "{:?}", out.warnings);
        assert!(out.warnings.iter().any(|w| w.contains("export_pos_missing")), "{:?}", out.warnings);
        assert_eq!(point_size_writes(&module(&out)), (0, 0));
        let with = module(&vertex(Some(misc | 1 << 16), true, &program));
        assert_eq!(builtins(&with).get("PointSize"), Some(&0));
        assert!(program_sets_point_size(Some(misc | 1 << 16)) && !program_sets_point_size(Some(misc)) && !program_sets_point_size(None));
    }


    #[test]
    fn position_finish_visits_enabled_outputs_after_native_emission() {
        use super::super::what_if::{Verdict, pops_checks, wave_checks::witnesses::Audit};

        let mut audit = Audit::default();
        // EXP Table 106: COMPR is one bit and EN is four. These affect
        // whether an enabled output's store was emitted. The four clip/cull
        // enable combinations for each distance reduce to the same predicate
        // once that distance's vector exists. The three vector enables only
        // route the vectors to POS1–POS3; test every route separately.
        for slot in 0..11 {
            let (vector, channel, enables) = match slot {
                0..=7 => (Layout::distance_vector(slot), slot % 4, vec![0, 1 << slot, 1 << (8 + slot), 0x101 << slot]),
                8 => (Vector::Misc, 0, vec![0, 1 << 16]),
                9 => (Vector::Misc, 2, vec![0, 1 << 18]),
                _ => (Vector::Misc, 2, vec![0, 1 << 19]),
            };
            for vectors in 0..8 {
                for &enable in &enables {
                    let word = vectors << 21 | enable;
                    let target = Layout::of(word).target_of(vector);
                    for (en, compr) in (0..16).flat_map(|en| [(en, false), (en, true)]) {
                        let exports = [(target.unwrap_or(POS4), en, compr)];
                        let (code, plan, mut spec) = vertex_inputs(Some(word), false, &exports);
                        spec.wave64 = vectors & 1 != 0;
                        let mut rows = Vec::new();
                        let result = pops_checks::translate(&code, &plan, &spec, SgFrame::Exact32, 32, false, |row| {
                            if row.site == POSITION_MISSING {
                                rows.push(row);
                                audit.visit(row);
                            }
                        });
                        // Table 106 reserves COMPR=1 encodings outside the
                        // packed channel pairs. A data target also needs EN.
                        let refusal = if compr && !matches!(en, 0 | 3 | 12 | 15) {
                            Some("export_compressed_enable_reserved")
                        } else if en == 0 {
                            Some("export_enable_empty_non_null")
                        } else {
                            None
                        };
                        if let Some(refusal) = refusal {
                            assert!(result.err().is_some_and(|error| error.starts_with(refusal)));
                            assert!(rows.is_empty(), "the export stopped before position finish");
                            continue;
                        }
                        let out = result.unwrap();
                        let applies = enable != 0 && target.is_some();
                        let pass = !compr && en & (1 << channel) != 0;
                        if applies {
                            assert_eq!(rows.len(), 1, "{word:x} {exports:?}");
                            let Verdict::Native(native) = rows[0].verdict else { panic!("{rows:?}") };
                            assert_eq!(rows[0].operand, Some(u64::from(slot)));
                            assert_eq!(native.passed(), pass, "{word:x} {exports:?}");
                        } else {
                            assert!(rows.is_empty(), "{word:x} {exports:?}: {rows:?}");
                        }
                        assert_eq!(out.warnings.iter().any(|w| w.contains("export_pos_missing")), applies && !pass);
                    }
                }
            }
        }
        audit.require_both(&[POSITION_MISSING]);
        for extra in [&[][..], &[(POS1, 1, false)][..]] {
            let (code, plan, spec) = vertex_inputs(Some(MISC | (1 << 16)), true, extra);
            let mut rows = Vec::new();
            let out = pops_checks::translate(&code, &plan, &spec, SgFrame::Exact32, 32, false, |row| rows.push(row)).unwrap();
            let native = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap();
            assert_eq!(out.spirv, native.spirv);
            assert_eq!(out.warnings, native.warnings);
        }
    }

    /// What no source defines is a named refusal: an export no enabled vector lands in, a channel the layout needs and the export does
    /// not enable, a compressed export, an output the layout enables and the program never exports, POS4, and any export with no layout.
    #[test]
    fn what_the_layout_does_not_define_is_named() {
        let said = |out: &Output, name: &str| out.warnings.iter().any(|w| w.contains(name));
        let misc_layer = 1 << 21 | 1 << 18;
        // POS2 with only the misc vector enabled.
        assert!(said(&vertex(Some(misc_layer), false, &[(13, 0b0100, false), (14, 0xF, false)]), "export_pos_unconsumed"));
        // The layer needs z: EN without bit 2.
        assert!(said(&vertex(Some(misc_layer), false, &[(13, 0b0011, false)]), "export_pos_channel_disabled"));
        // A distance whose channel the export leaves out.
        assert!(said(&vertex(Some(1 << 22 | 0b11), false, &[(13, 0b0001, false)]), "export_pos_channel_disabled"));
        // Compressed.
        assert!(said(&vertex(Some(misc_layer), false, &[(13, 0b0011, true)]), "export_pos_compressed"));
        // Enabled and never exported: the layer with no export after POS0, a distance in a vector the program never writes.
        assert!(said(&vertex(Some(misc_layer), false, &[]), "export_pos_missing"));
        assert!(said(&vertex(Some(1 << 22 | 1 << 23 | 0b1_0001), false, &[(13, 0b0001, false)]), "export_pos_missing"));
        // POS4, with and without a layout, and POS1 to POS3 without one.
        assert!(said(&vertex(Some(misc_layer), false, &[(13, 0b0100, false), (16, 0xF, false)]), "export_pos_channels_undefined"));
        for t in 13..=16 {
            assert!(said(&vertex(None, false, &[(t, 0xF, false)]), "export_pos_channels_undefined"), "{t}");
        }
        // The same program with a complete layout is clean.
        assert!(vertex(Some(misc_layer), false, &[(13, 0b0100, false)]).warnings.is_empty());
    }

    /// The layout is the spec's: it is in the words, the hash and the equality, and a program that exports nothing after POS0 has none.
    #[test]
    fn the_layout_is_part_of_the_spec_and_only_for_a_program_that_exports_after_pos0() {
        let mut a = cs_spec([1, 1, 1]);
        a.stage = Stage::Vertex;
        let mut b = a.clone();
        b.vs_out = Some(MASK & (1 << 21 | 1 << 18));
        assert_ne!(a, b);
        assert_ne!(a.to_words(), b.to_words());
        assert_eq!(Spec::from_words(&b.to_words()), Some(b.clone()));
        assert_eq!(Spec::from_words(&a.to_words()), Some(a.clone()));
        let hash = |s: &Spec| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        assert_ne!(hash(&a), hash(&b));
        let with = |ts: &[u32]| {
            let mut words = exp(12, 0xF, false).to_vec();
            for &t in ts {
                words.extend(exp(t, 0xF, false));
            }
            words.push(0xBF81_0000);
            crate::decode_program(&words).unwrap()
        };
        assert_eq!(spec_word(&with(&[]), 0xFFFF_FFFF), None);
        assert_eq!(spec_word(&with(&[32]), 0xFFFF_FFFF), None);
        for t in 13..=16 {
            assert_eq!(spec_word(&with(&[t]), 0xFFFF_FFFF), Some(MASK), "{t}");
        }
    }

    #[test]
    fn the_device_names_what_it_lacks() {
        let full = Offer { clip_distance: true, cull_distance: true, output_layer: true, output_viewport_index: true, viewport_index_layer_ext: true, multi_viewport: true, max_clip: 8, max_cull: 8, max_combined: 8, max_viewports: 16, max_framebuffer_layers: 256 };
        let none = Offer::default();
        let l = |w: u32| Layout::of(w);
        // Nothing asked for, nothing needed.
        assert_eq!(l(0).check_offer(&none, 2), Ok(()));
        assert_eq!(l(MISC | 1 << 16 | 1 << 17).check_offer(&none, 2), Ok(()));
        // Each output by its own feature.
        assert_eq!(l(MISC | 1 << 18).check_offer(&none, 2), Err(refusal::DEVICE_LAYER));
        assert_eq!(l(MISC | 1 << 19).check_offer(&none, 2), Err(refusal::DEVICE_VIEWPORT));
        assert_eq!(l(MISC | 1 << 18).check_offer(&Offer { output_layer: true, ..none }, 2), Err(refusal::DEVICE_VIEWPORT_LAYER_EXT));
        // The capability the module declares implies MultiViewport: the layer alone needs `multiViewport` too.
        let layer_dev = Offer { output_layer: true, viewport_index_layer_ext: true, ..none };
        assert_eq!(l(MISC | 1 << 18).check_offer(&layer_dev, 2), Err(refusal::DEVICE_MULTI_VIEWPORT));
        assert_eq!(l(MISC | 1 << 18).check_offer(&Offer { multi_viewport: true, ..layer_dev }, 2), Ok(()));
        assert_eq!(l(MISC | 1 << 19).check_offer(&Offer { multi_viewport: true, ..layer_dev }, 2), Err(refusal::DEVICE_VIEWPORT));
        // The viewport index names one of sixteen viewports: `maxViewports` below sixteen refuses it by name; the layer does not need them.
        let vp_dev = Offer { output_viewport_index: true, ..Offer { multi_viewport: true, ..layer_dev } };
        assert_eq!(l(MISC | 1 << 19).check_offer(&vp_dev, 2), Err(refusal::DEVICE_MAX_VIEWPORTS));
        assert_eq!(l(MISC | 1 << 19).check_offer(&Offer { max_viewports: 15, ..vp_dev }, 2), Err(refusal::DEVICE_MAX_VIEWPORTS));
        assert_eq!(l(MISC | 1 << 19).check_offer(&Offer { max_viewports: 16, ..vp_dev }, 2), Ok(()));
        assert_eq!(l(MISC | 1 << 18).check_offer(&Offer { max_viewports: 0, ..vp_dev }, 2), Ok(()), "the layer needs one viewport");
        // A made-up device without multiViewport refuses both, the full one takes both.
        assert_eq!(l(MISC | 3 << 18).check_offer(&Offer { multi_viewport: false, ..full }, 2), Err(refusal::DEVICE_MULTI_VIEWPORT));
        assert_eq!(l(MISC | 3 << 18).check_offer(&Offer { max_viewports: 8, ..full }, 2), Err(refusal::DEVICE_MAX_VIEWPORTS));
        assert_eq!(l(MISC | 3 << 18).check_offer(&full, 2), Ok(()));
        assert_eq!(l(CC0 | 1).check_offer(&none, 2), Err(refusal::DEVICE_CLIP));
        assert_eq!(l(CC0 | 1 << 8).check_offer(&none, 2), Err(refusal::DEVICE_CULL));
        assert_eq!(l(CC0 | 1).check_offer(&full, 2), Ok(()));
        assert_eq!(l(CC0 | 1 << 8).check_offer(&full, 2), Ok(()));
        // The limits: the two Z planes count with the stage's own clip distances.
        assert_eq!(l(CC0 | CC1 | 0x3F).check_offer(&full, 2), Ok(()));
        assert_eq!(l(CC0 | CC1 | 0x7F).check_offer(&full, 2), Err(refusal::DEVICE_MAX_CLIP));
        let wide = Offer { max_combined: 16, max_clip: 8, ..full };
        assert_eq!(l(CC0 | CC1 | 0x7F).check_offer(&wide, 2), Err(refusal::DEVICE_MAX_CLIP));
        assert_eq!(l(CC0 | CC1 | 0x3F).check_offer(&wide, 2), Ok(()));
        assert_eq!(l(CC0 | CC1 | 0xFF00).check_offer(&Offer { max_cull: 7, max_combined: 0, ..full }, 2), Err(refusal::DEVICE_MAX_CULL));
        assert_eq!(l(CC0 | CC1 | 0xFF00).check_offer(&Offer { max_combined: 0, ..full }, 2), Ok(()));
        // Four clip and four cull distances with the two planes: 10 together.
        assert_eq!(l(CC0 | CC1 | 0x0F | 0xF << 12).check_offer(&full, 2), Err(refusal::DEVICE_MAX_COMBINED));
        assert_eq!(l(CC0 | CC1 | 0x0F | 0xF << 12).check_offer(&Offer { max_combined: 10, ..full }, 2), Ok(()));
        // Without the Z planes (a stage not translated with clip_planes) the same distances fit.
        assert_eq!(l(CC0 | CC1 | 0xFF).check_offer(&full, 0), Ok(()));
        // A made-up device with limits of zero refuses any distance.
        assert_eq!(l(CC0 | 1).check_offer(&Offer { clip_distance: true, ..none }, 0), Err(refusal::DEVICE_MAX_CLIP));
    }
}
