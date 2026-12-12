//! Dynamic state and stage binding for graphics shader objects.

use super::device::Capabilities;
use super::derive::{DerivedRun, DerivedState, StencilFace};
use super::part::{DsFacts, RasterFacts, Seven};
use super::shaders::GraphicsShaders;
use crate::gpu::vk::defer::{self, ShaderState};
use ash::vk;
use crate::gpu::native_frame::msaa::{self, Locations};

/// Floating-point values are compared by their recorded bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Viewport(pub [u32; 6]);

impl From<vk::Viewport> for Viewport {
    fn from(v: vk::Viewport) -> Self {
        Self([v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits))
    }
}

impl From<Viewport> for vk::Viewport {
    fn from(v: Viewport) -> Self {
        let [x, y, width, height, min_depth, max_depth] = v.0.map(f32::from_bits);
        Self { x, y, width, height, min_depth, max_depth }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct BlendSlot {
    pub enable: bool,
    /// Source factor, destination factor and operation.
    pub color: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub alpha: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub write_mask: vk::ColorComponentFlags,
}

impl BlendSlot {
    fn equation(self) -> vk::ColorBlendEquationEXT {
        let (src_color_blend_factor, dst_color_blend_factor, color_blend_op) = self.color;
        let (src_alpha_blend_factor, dst_alpha_blend_factor, alpha_blend_op) = self.alpha;
        vk::ColorBlendEquationEXT { src_color_blend_factor, dst_color_blend_factor, color_blend_op, src_alpha_blend_factor, dst_alpha_blend_factor, alpha_blend_op }
    }
}

/// The fragment shading rate of a draw (covdbz4): the draw's own rate A (`GE_VRS_RATE` when `VGT_DRAW_PAYLOAD_CNTL.EN_VRS_RATE`, else 1x1), the
/// HTILE rate combiner (`PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE`, a `VkFragmentShadingRateCombinerOpKHR` value) and whether the draw has an
/// HTILE rate (a shading rate attachment of the pass). The default is full rate: 1x1 with no combiner, what every draw is without the extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Fsr {
    /// log2 of the draw's rate: 0 is 1, 1 is 2, 2 is 4, 3 is 8 (the game's 2-bit code, `GE_VRS_RATE.RATE_X` and `RATE_Y`).
    pub log2: [u8; 2],
    /// The HTILE rate combiner, 0 to 4 (PASSTHRU/KEEP, OVERRIDE/REPLACE, MIN, MAX, SATURATE/MUL).
    pub op: u8,
    /// The draw has an HTILE rate the pass's attachment holds: the combiner then reads it. Without one the HTILE rate is 1x1.
    pub htile: bool,
}

/// The census of the shading rates the device could not give (named fallbacks, owner G375 b): draws and passes counted once each.
pub(crate) static FSR_FULL_RATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static FSR_CLAMPED_FINER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static FSR_HTILE_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static FSR_MUL_NOT_STRICT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The census row of the shading-rate fallbacks: `vrs_rate_full=n vrs_rate_clamped_finer=n vrs_htile_rate_full=n vrs_htile_mul_not_strict=n`.
pub(crate) fn fsr_row() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!(
        " vrs_rate_full={} vrs_rate_clamped_finer={} vrs_htile_rate_full={} vrs_htile_mul_not_strict={}",
        FSR_FULL_RATE.load(Relaxed), FSR_CLAMPED_FINER.load(Relaxed), FSR_HTILE_FULL.load(Relaxed), FSR_MUL_NOT_STRICT.load(Relaxed)
    )
}

/// One stage of the combiner chain on log2 rates (Vulkan, Primitive Order and Fragment Shading Rates: `combine(A, B)` is A for KEEP, B for
/// REPLACE, the componentwise min for MIN and max for MAX, and the product (the sum of the log2s, at most 4x) for MUL).
pub(crate) fn combine_log2(op: u8, a: [u8; 2], b: [u8; 2]) -> [u8; 2] {
    let per = |a: u8, b: u8| match op {
        0 => a,
        1 => b,
        2 => a.min(b),
        3 => a.max(b),
        _ => (a + b).min(2),
    };
    [per(a[0], b[0]), per(a[1], b[1])]
}

/// The attachment texel size (8 x 8 pixels, the HTILE rate's own tile: one HTILE dword) a device takes a shading rate attachment of, from its
/// limits (Vulkan, VkPhysicalDeviceFragmentShadingRatePropertiesKHR `minFragmentShadingRateAttachmentTexelSize` and
/// `maxFragmentShadingRateAttachmentTexelSize`); None where the feature is off or 8 is outside [min, max] (`vrs_htile_rate_full`).
pub(crate) fn attachment_texel(caps: &crate::gpu::offer::FsrCaps) -> Option<u32> {
    let l = caps.limits;
    (caps.attachment && l.min_attachment_texel_size[0] <= 8 && l.min_attachment_texel_size[1] <= 8 && l.max_attachment_texel_size[0] >= 8 && l.max_attachment_texel_size[1] >= 8)
        .then_some(8)
}

/// A draw's HTILE rate could not be given by an attachment (no attachment on the device, a texel size other than 8, an HTILE layout no source
/// gives, a failed build): counted once, the draw shades at the HTILE rate 1x1 (`vrs_htile_rate_full`).
pub(crate) fn note_htile_full() {
    FSR_HTILE_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

impl Fsr {
    /// The attachment is usable for the combiner: the device offers it with a texel size, and the non-trivial ops where the op needs them.
    pub(crate) fn attachment_ok(&self, caps: &crate::gpu::offer::FsrCaps) -> bool {
        attachment_texel(caps).is_some() && (self.op <= 1 || caps.limits.non_trivial_combiner_ops)
    }

    /// What the device is told for this draw (`vkCmdSetFragmentShadingRateKHR`): None where it has no pipeline rate (every draw shades at
    /// full rate, named `vrs_rate_full` when the game asked for more), else the fragment size and the two combiner ops.
    ///
    /// Combiner 0 of Vulkan (pipeline with primitive) is KEEP: the game's vertex and primitive combiners are PASSTHRU (rows ctx-0640 and
    /// 0641) and its stages export no rate. Combiner 1 (with the attachment) is the game's HTILE combiner where the draw has an HTILE rate
    /// and the pass holds the attachment. A draw without an HTILE rate has H = 1x1 (RADV `radv_emit_fragment_shading_rate`: "the VRS rates
    /// are expected to be 1x1" with no attachment), so the combiner is folded into the size here and the ops are KEEP. A size the device does
    /// not shade at is the nearest finer one (`vrs_rate_clamped_finer`).
    pub(crate) fn resolve(&self, caps: &crate::gpu::offer::FsrCaps) -> Option<([u32; 2], [vk::FragmentShadingRateCombinerOpKHR; 2])> {
        use std::sync::atomic::Ordering::Relaxed;
        let keep = vk::FragmentShadingRateCombinerOpKHR::KEEP;
        let a = [1u32 << self.log2[0], 1u32 << self.log2[1]];
        if !caps.pipeline {
            if a != [1, 1] || (self.htile && self.op != 0) {
                FSR_FULL_RATE.fetch_add(1, Relaxed);
            }
            return None;
        }
        let (log2, op) = if self.htile && self.op != 0 {
            if !self.attachment_ok(caps) {
                FSR_HTILE_FULL.fetch_add(1, Relaxed);
                return Some(([1, 1], [keep; 2]));
            }
            if self.op == 4 && !caps.limits.strict_multiply_combiner {
                FSR_MUL_NOT_STRICT.fetch_add(1, Relaxed);
            }
            (self.log2, vk::FragmentShadingRateCombinerOpKHR::from_raw(i32::from(self.op)))
        } else if self.htile {
            (self.log2, keep)
        } else {
            (combine_log2(self.op, self.log2, [0, 0]), keep)
        };
        let want = [1u32 << log2[0], 1u32 << log2[1]];
        let size = caps.nearest_not_coarser(want);
        if size != want {
            FSR_CLAMPED_FINER.fetch_add(1, Relaxed);
        }
        Some((size, [keep, op]))
    }
}

/// The unit r of a draw's depth bias as the registers give it (PA_SU_POLY_OFFSET_DB_FMT_CNTL), against Vulkan's own r for the bound depth
/// attachment (Vulkan, Depth Bias Computation: the bias is `m * depthBiasSlopeFactor + r * depthBiasConstantFactor`, r the "minimum resolvable
/// difference" of the format). `resolve` makes the constant factor and the representation that give the same bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum BiasUnit {
    /// The hardware's r is Vulkan's own for the attachment: the offset is the constant factor as it is (the words RADV writes for Vulkan).
    #[default]
    Format,
    /// An unorm word (DB_IS_FLOAT_FMT 0): the hardware's r is the constant 2^`exp` (`exp` the signed NEG_NUM_DB_BITS, at most 0 for a unit
    /// of a depth step). `bits` is the bit count of a fixed-point attachment (Vulkan's r is 2^-bits there), 0 for a floating-point attachment.
    Constant { exp: i8, bits: u8 },
    /// A float word (DB_IS_FLOAT_FMT 1) on a floating-point attachment whose NEG_NUM_DB_BITS is not -23: the hardware's r is 2^(e + `exp`) for the
    /// largest exponent e of the primitive's depths, Vulkan's is 2^(e - 23): the constant factor is scaled by 2^(`exp` + 23).
    Mantissa { exp: i8 },
}

/// The unit of a depth bias that has no Vulkan form on this device (named: refusal `depth_bias_unorm_word_on_float`).
pub(crate) const BIAS_UNORM_ON_FLOAT: &str = "depth_bias_unorm_word_on_float";
/// A scaled constant factor that is not a finite f32 exactly (named).
pub(crate) const BIAS_UNIT_RANGE: &str = "depth_bias_unit_out_of_range";
/// Primitive restart on a list topology, on a device without `primitiveTopologyListRestart` (named device fallback).
pub(crate) const RESTART_LIST_UNOFFERED: &str = "primitive_restart_list_unoffered";
/// A point of another size than one pixel, on a device without `largePoints` (named device fallback).
pub(crate) const POINT_SIZE_UNOFFERED: &str = "point_size_unoffered";

/// A vertex-sourced point (PA_CL_VS_OUT_CNTL.USE_VTX_POINT_SIZE) whose clamp, PA_SU_POINT_MINMAX, is narrower than the device's own `pointSizeRange`:
/// Vulkan clamps the written size to that range alone (named refusal).
pub(crate) const POINT_SIZE_VERTEX_LIMITS: &str = "point_size_vertex_limits_narrower";

/// The point size of one pixel in PA_SU_POINT_SIZE's unit (12.4 fixed point of the half size: 8 is a half size of 0.5, a size of 1.0).
pub(crate) const POINT_SIZE_ONE: u16 = 8;
/// `State::point_size` of a draw whose points take the size the vertex stage's own program exports (PA_CL_VS_OUT_CNTL.USE_VTX_POINT_SIZE, bit 16;
/// `rdna::translate::posexport`): the size is the program's value, data the draw cannot read, so it is not one pixel (needs `largePoints`), and
/// no size of the registers applies (the raster rules refuse the size zero, so the value is free as a marker).
pub(crate) const POINT_SIZE_VERTEX: u16 = 0;

/// `offset * 2^k` exactly, or none when the result is not that value in an f32 (overflow, or bits lost in the denormal range).
fn scaled(offset: u32, k: i32) -> Option<u32> {
    let v = f32::from_bits(offset);
    if !v.is_finite() {
        // (A value `validate` refuses by its own name.)
        return Some(offset);
    }
    let r = (f64::from(v) * 2f64.powi(k)) as f32;
    (r.is_finite() && f64::from(r) == f64::from(v) * 2f64.powi(k)).then(|| r.to_bits())
}

impl BiasUnit {
    /// The constant factor (f32 bits) and whether it is in the FLOAT representation (a factor of r = 1, `vkCmdSetDepthBias2EXT`), for the
    /// offset the registers hold, on a device with these capabilities; or the name of the unit this device cannot express.
    ///
    /// Constant unit, FLOAT where the device offers it: factor = offset * 2^exp (Vulkan, VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT: "a factor of
    /// constant r equal to 1"). Else on a fixed-point attachment of n bits, whose r is 2^-n: factor = offset * 2^(exp + n), the same bias.
    /// On a floating-point attachment Vulkan's r follows the exponent: no constant r without the FLOAT representation.
    pub(crate) fn resolve(self, caps: Capabilities, offset: u32) -> Result<(u32, bool), &'static str> {
        match self {
            Self::Format => Ok((offset, false)),
            Self::Mantissa { exp } => scaled(offset, i32::from(exp) + 23).map(|c| (c, false)).ok_or(BIAS_UNIT_RANGE),
            Self::Constant { exp, bits } => {
                if caps.depth_bias_float {
                    scaled(offset, i32::from(exp)).map(|c| (c, true)).ok_or(BIAS_UNIT_RANGE)
                } else if bits > 0 {
                    scaled(offset, i32::from(exp) + i32::from(bits)).map(|c| (c, false)).ok_or(BIAS_UNIT_RANGE)
                } else {
                    Err(BIAS_UNORM_ON_FLOAT)
                }
            }
        }
    }
}

/// Full graphics state for the enabled device features. Empty vertex input
/// describes shader pulling. Colors include interior holes in the rendering
/// instance, and float fields use f32::to_bits.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct State {
    pub viewport: Viewport,
    pub scissor: vk::Rect2D,
    /// Viewports 1 and up with their scissors, for a draw whose vertex stage writes `ViewportIndex` (the console's sixteen viewports,
    /// `drawstate::vs_out_viewports`); empty for every other draw: one viewport and one scissor, set as they always were. The viewport count
    /// of the draw is `1 + extra.len()` (Vulkan: `vkCmdSetViewportWithCount` and `vkCmdSetScissorWithCount` with equal counts; more than one
    /// needs `multiViewport`, which the caller checked).
    pub extra: Vec<(Viewport, vk::Rect2D)>,
    pub topology: vk::PrimitiveTopology,
    pub primitive_restart: bool,
    pub rasterizer_discard: bool,
    pub polygon_mode: vk::PolygonMode,
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    pub line_width: u32,
    pub depth_bias_enable: bool,
    /// Constant factor, clamp and slope factor.
    pub depth_bias: [u32; 3],
    /// The unit of the constant factor (`BiasUnit::Format`: Vulkan's own, the factor as it is).
    pub bias_unit: BiasUnit,
    /// The size of a point (PA_SU_POINT_SIZE after PA_SU_POINT_MINMAX, 12.4 fixed point of the half size: 8 is one pixel), for the draws that
    /// rasterize points (a point list, the point polygon mode); 8 for any other. The vertex stage writes it to `PointSize` (the draw's own
    /// control dword, `rdna::translate::Spec::clip_planes`).
    ///
    /// `POINT_SIZE_VERTEX` when the vertex stage's program exports the size (its export is the one `PointSize` write of the stage; the draw's
    /// control dword is then not read for the size).
    pub point_size: u16,
    /// PA_SU_POINT_MINMAX's (MIN_SIZE, MAX_SIZE) of a draw whose size is the vertex stage's (`POINT_SIZE_VERTEX`): the hardware clamps the program's
    /// size to them (same 12.4 unit); Vulkan clamps it to `pointSizeRange` only, which is the same result where the pair covers that range
    /// (`validate`). Unused for any other draw.
    pub point_limits: (u16, u16),
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bounds_test: bool,
    pub depth_bounds: [u32; 2],
    pub depth_clamp: bool,
    pub depth_clip: bool,
    /// The clip volume is -w <= z <= w (PA_CL_CLIP_CNTL.DX_CLIP_SPACE_DEF clear), not 0 <= z <= w.
    pub clip_negative_one: bool,
    /// The provoking vertex of a primitive is its last (PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST), not its first.
    pub provoking_last: bool,
    /// The line rasterization mode (VK_EXT_line_rasterization; `DEFAULT` for a draw that does not rasterize lines and for the console's
    /// plain line state), set dynamically where the device offers the extension's dynamic state.
    pub line_mode: vk::LineRasterizationModeEXT,
    /// The depth clamp range when it is not the viewport's (PA_SC_VPORT_ZMIN_0 and ZMAX_0 as f32 bits).
    pub clamp_range: Option<[u32; 2]>,
    /// The draw's fragment shading rate (`Fsr`); full rate for every draw that sets nothing.
    pub fsr: Fsr,
    pub stencil_test: bool,
    /// Front, then back.
    pub stencil: [StencilFace; 2],
    pub samples: vk::SampleCountFlags,
    /// Where the samples are (VK_EXT_sample_locations when not `Standard`, `msaa::Locations`). `Standard` for every one-sample draw.
    pub sample_locations: Locations,
    /// A depth or stencil plane is attached to the rendering this draw is in (the device's framebuffer sample counts differ for colour and
    /// depth: `validate`). False for the old core's states, which are one sample.
    pub depth_attached: bool,
    pub sample_mask: [vk::SampleMask; 2],
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub colors: [BlendSlot; 8],
    pub color_count: u8,
    pub blend_constants: Option<[u32; 4]>,
    pub logic_enable: bool,
    pub logic_op: Option<vk::LogicOp>,
}

#[derive(Default)]
pub(crate) struct StateCalls {
    pub recorded: u64,
    pub skipped: u64,
}

pub(super) enum Command {
    /// Viewport 0, then viewports 1 and up (`State::extra`).
    Viewports(Viewport, Vec<Viewport>),
    /// Scissor 0, then scissors 1 and up.
    Scissors(vk::Rect2D, Vec<vk::Rect2D>),
    Topology(vk::PrimitiveTopology),
    PrimitiveRestart(bool),
    RasterizerDiscard(bool),
    Cull(vk::CullModeFlags),
    Front(vk::FrontFace),
    LineWidth(u32),
    DepthBiasEnable(bool),
    DepthBias([u32; 3]),
    DepthTest(bool),
    DepthWrite(bool),
    DepthCompare(vk::CompareOp),
    DepthBoundsTest(bool),
    DepthBounds([u32; 2]),
    StencilTest(bool),
    StencilOps(vk::StencilFaceFlags, (vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp)),
    StencilCompareMask(vk::StencilFaceFlags, u32),
    StencilWriteMask(vk::StencilFaceFlags, u32),
    StencilReference(vk::StencilFaceFlags, u32),
    BlendConstants([u32; 4]),
    VertexInput,
    Extension(ShaderState),
}

pub(in crate::gpu) struct RasterEmission {
    pub discard: bool,
    pub polygon: vk::PolygonMode,
    pub line_width: u32,
    pub samples: vk::SampleCountFlags,
}

impl State {
    pub(super) fn from_derived(state: &DerivedState, run: DerivedRun) -> Self {
        let fixed = state.fixed;
        let colors = state.colors.map(|blend| blend.map_or_else(BlendSlot::default, |blend| {
            let e = blend.equation;
            BlendSlot {
                enable: blend.enable,
                color: (e.src_color, e.dst_color, e.color_op),
                alpha: (e.src_alpha, e.dst_alpha, e.alpha_op),
                write_mask: blend.write_mask,
            }
        }));
        Self {
            viewport: Viewport(state.viewport), scissor: state.scissor, extra: Vec::new(), topology: state.topology,
            primitive_restart: fixed.primitive_restart, rasterizer_discard: fixed.rasterizer_discard,
            polygon_mode: fixed.polygon_mode, cull: run.cull, front: run.front,
            line_width: state.line_width, depth_bias_enable: state.depth_bias_enable, depth_bias: state.depth_bias,
            bias_unit: BiasUnit::Format, point_size: POINT_SIZE_ONE, point_limits: (0, u16::MAX),
            depth_test: state.depth_test, depth_write: state.depth_write, depth_compare: state.depth_compare,
            depth_bounds_test: fixed.depth_bounds_test, depth_bounds: state.depth_bounds,
            depth_clamp: fixed.depth_clamp, depth_clip: fixed.depth_clip, clip_negative_one: false, provoking_last: false, line_mode: vk::LineRasterizationModeEXT::DEFAULT, clamp_range: None, fsr: Fsr::default(),
            stencil_test: state.stencil_test, stencil: state.stencil,
            samples: state.samples, sample_locations: Locations::Standard, depth_attached: false, sample_mask: fixed.sample_mask,
            alpha_to_coverage: fixed.alpha_to_coverage, alpha_to_one: fixed.alpha_to_one,
            colors, color_count: state.color_count, blend_constants: state.blend_constants,
            logic_enable: fixed.logic_op_enable, logic_op: state.logic_op,
        }
    }

    /// The native part's State from the shared decisions (C2W.27): the values the old draw records through the same pure
    /// functions (`topology_of`, `viewport_of`, `scissor_of`, `DsRegs::facts`, `RasterRegs::facts`, `depth_clamp_of`), each
    /// over checked sources. The four raster outputs have already been resolved from those sources.
    /// The depth-only pass has no color attachments or blend constants.
    pub(in crate::gpu) fn from_facts(
        topology: vk::PrimitiveTopology, viewport: [u32; 6], scissor: vk::Rect2D, raster: &RasterFacts, ds: &DsFacts,
        depth_clamp: bool, seven: &Seven, emission: RasterEmission,
    ) -> Self {
        Self {
            viewport: Viewport(viewport), scissor, extra: Vec::new(), topology,
            primitive_restart: raster.restart, rasterizer_discard: emission.discard,
            polygon_mode: emission.polygon, cull: raster.cull, front: raster.front,
            line_width: emission.line_width, depth_bias_enable: raster.bias_on, depth_bias: raster.bias.unwrap_or([0; 3]),
            bias_unit: BiasUnit::Format, point_size: POINT_SIZE_ONE, point_limits: (0, u16::MAX),
            depth_test: ds.z_test, depth_write: ds.z_write, depth_compare: raster.zop,
            depth_bounds_test: seven.depth_bounds_test, depth_bounds: seven.depth_bounds,
            depth_clamp, depth_clip: seven.depth_clip, clip_negative_one: false, provoking_last: false, line_mode: vk::LineRasterizationModeEXT::DEFAULT, clamp_range: None, fsr: Fsr::default(),
            stencil_test: ds.s_test,
            stencil: raster.stencil.map(|face| StencilFace {
                ops: face.ops, compare_mask: face.compare_mask, write_mask: face.write_mask, reference: face.reference,
            }),
            samples: emission.samples, sample_locations: Locations::Standard, depth_attached: false, sample_mask: seven.sample_mask,
            alpha_to_coverage: seven.alpha_to_coverage, alpha_to_one: seven.alpha_to_one,
            colors: [BlendSlot::default(); 8], color_count: 0, blend_constants: None,
            logic_enable: seven.logic_enable, logic_op: seven.logic_op,
        }
    }

    /// Whether no scissor of the draw has a pixel: viewport 0's and every other viewport's are empty (the draw draws nothing).
    pub(in crate::gpu) fn scissors_empty(&self) -> bool {
        let empty = |r: &vk::Rect2D| r.extent.width == 0 || r.extent.height == 0;
        empty(&self.scissor) && self.extra.iter().all(|e| empty(&e.1))
    }

    /// The draw cut to the pixel rectangle `[x0, y0, x1, y1)` (covdbz4, a piece of a draw over a partially resident depth surface): every scissor of the
    /// draw intersected with it (an empty intersection is a scissor of no pixel). Vulkan Fragment Operations, Scissor Test: a fragment outside the
    /// scissor is discarded.
    pub(in crate::gpu) fn cut_to(&self, rect: [u32; 4]) -> State {
        let cut = |r: &vk::Rect2D| {
            let x0 = i64::from(r.offset.x).max(i64::from(rect[0]));
            let y0 = i64::from(r.offset.y).max(i64::from(rect[1]));
            let x1 = (i64::from(r.offset.x) + i64::from(r.extent.width)).min(i64::from(rect[2]));
            let y1 = (i64::from(r.offset.y) + i64::from(r.extent.height)).min(i64::from(rect[3]));
            if x1 <= x0 || y1 <= y0 {
                vk::Rect2D { offset: vk::Offset2D { x: x0.clamp(0, i64::from(i32::MAX)) as i32, y: y0.clamp(0, i64::from(i32::MAX)) as i32 }, extent: vk::Extent2D { width: 0, height: 0 } }
            } else {
                vk::Rect2D { offset: vk::Offset2D { x: x0 as i32, y: y0 as i32 }, extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 } }
            }
        };
        let mut out = self.clone();
        out.scissor = cut(&self.scissor);
        for e in &mut out.extra {
            e.1 = cut(&e.1);
        }
        out
    }

    /// The draw with the depth test (`z`) and the stencil test (`s`) forced to pass and their writes off (covdbz4, a piece over a plane whose
    /// FAULT_BEHAVIOR is FAULT_PASS: the test passes and a write to a page that is not resident is dropped). The compare op ALWAYS passes every
    /// fragment (Vulkan Fragment Operations, Depth Comparison and Stencil Comparison Operators); a depth write off and a stencil write mask of 0 write nothing.
    pub(in crate::gpu) fn forced_pass(&self, z: bool, s: bool) -> State {
        let mut out = self.clone();
        if z {
            out.depth_compare = vk::CompareOp::ALWAYS;
            out.depth_write = false;
        }
        if s {
            for f in &mut out.stencil {
                f.ops.3 = vk::CompareOp::ALWAYS;
                f.write_mask = 0;
            }
        }
        out
    }

    /// The draw with the writes of the plane (`z`: depth, `s`: stencil) off and its compare kept (covdbz5, a piece over a plane that reads the fault
    /// window's value one: the test is the hardware's own against the one, and a write to a page that is not resident is dropped). Vulkan Fragment
    /// Operations, Depth Attachment Writes: a depth value is written only when depth writes are enabled; a stencil write mask of 0 writes no bit.
    pub(in crate::gpu) fn kept(&self, z: bool, s: bool) -> State {
        let mut out = self.clone();
        if z {
            out.depth_write = false;
        }
        if s {
            for f in &mut out.stencil {
                f.write_mask = 0;
            }
        }
        out
    }

    /// The draw with the depth compare mirrored against the stored zero (covdbz5, a piece over a depth plane that reads the one where the image has no
    /// window): every viewport's depth range becomes `[1 - minDepth, 1 - maxDepth]` (Vulkan allows `minDepth > maxDepth`), so the fragment depth is
    /// `z' = 1 - z`, the compare op is mirrored (LESS and GREATER_OR_EQUAL swap with GREATER and LESS_OR_EQUAL, the others stay) and the depth write is off.
    /// `z <op> 1.0` is then `z' <op'> 0.0`; a sparse image's missing page reads zero. The caller checks the draw has no bias, bounds test, clamp range or
    /// depth export (`prtfault::Ask::mirror_ok`).
    pub(in crate::gpu) fn mirrored_depth(&self) -> State {
        let mut out = self.clone();
        out.depth_write = false;
        out.depth_compare = match self.depth_compare {
            vk::CompareOp::LESS => vk::CompareOp::GREATER,
            vk::CompareOp::GREATER => vk::CompareOp::LESS,
            vk::CompareOp::LESS_OR_EQUAL => vk::CompareOp::GREATER_OR_EQUAL,
            vk::CompareOp::GREATER_OR_EQUAL => vk::CompareOp::LESS_OR_EQUAL,
            other => other,
        };
        let mirror = |v: &mut Viewport| {
            for at in [4, 5] {
                v.0[at] = (1.0 - f32::from_bits(v.0[at])).to_bits();
            }
        };
        mirror(&mut out.viewport);
        for e in &mut out.extra {
            mirror(&mut e.0);
        }
        out
    }

    /// The draw with each stencil face's compare op a constant (covdbz5, a piece over a stencil plane that reads 0xFF, where the two faces get different
    /// results): ALWAYS for a face whose result is true, NEVER for one whose is false, and the stencil write mask 0 on both (a write to a page that is
    /// not resident is dropped). Faces are [front, back] as `stencil_values`. Vulkan Fragment Operations, Stencil Comparison Operators.
    pub(in crate::gpu) fn faces_const(&self, front: bool, back: bool) -> State {
        let mut out = self.clone();
        for (f, pass) in out.stencil.iter_mut().zip([front, back]) {
            f.ops.3 = if pass { vk::CompareOp::ALWAYS } else { vk::CompareOp::NEVER };
            f.write_mask = 0;
        }
        out
    }

    /// The pixel rectangle of every non-empty scissor of the draw together (x0, y0, x1, y1, the far edges outside): viewport 0's scissor
    /// alone for a draw with one viewport, the bounding box of them all for one with a viewport index. Empty (x1 <= x0) when all are.
    pub(in crate::gpu) fn scissor_bounds(&self) -> (i64, i64, i64, i64) {
        let rect = |r: &vk::Rect2D| {
            let (x0, y0) = (i64::from(r.offset.x.max(0)), i64::from(r.offset.y.max(0)));
            (x0, y0, x0 + i64::from(r.extent.width), y0 + i64::from(r.extent.height))
        };
        let first = rect(&self.scissor);
        self.extra.iter().map(|e| rect(&e.1)).filter(|r| r.2 > r.0 && r.3 > r.1).fold(first, |a, r| {
            if a.2 <= a.0 || a.3 <= a.1 { r } else { (a.0.min(r.0), a.1.min(r.1), a.2.max(r.2), a.3.max(r.3)) }
        })
    }

    /// Both stencil faces as plain values (ops, compare mask, write mask, reference), for code outside `direct`, where
    /// `StencilFace` is not nameable.
    pub(in crate::gpu) fn stencil_values(&self) -> [((vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp), u32, u32, u32); 2] {
        self.stencil.map(|f| (f.ops, f.compare_mask, f.write_mask, f.reference))
    }

    /// Check requirements that depend on the logical device before recording
    /// any part of a draw. The caller validates attachments and other Vulkan
    /// limits when preparing the draw.
    pub(in crate::gpu) fn validate(&self, caps: Capabilities, shader: GraphicsShaders) -> Result<(), &'static str> {
        self.validate_into(caps, shader, Err)
    }

    pub(in crate::gpu) fn observe_validation(&self, caps: Capabilities, shader: GraphicsShaders, mut observe: impl FnMut(&'static str)) {
        let _ = self.validate_into(caps, shader, |name| {
            observe(name);
            Ok(())
        });
    }

    fn validate_into(&self, caps: Capabilities, shader: GraphicsShaders, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<(), &'static str> {
        // The device's own limits (`offer::Offer`, read once at device creation; per draw: a few compares). Vulkan's valid usage of
        // vkCmdSetViewport: the size within maxViewportDimensions, the corners within viewportBoundsRange.
        let offer = crate::gpu::offer::current();
        // Valid usage of vkCmdSetViewport and vkCmdSetDepthBounds: the depth ranges are within [0, 1] unless
        // VK_EXT_depth_range_unrestricted is enabled.
        let unit = |v: f32| (0.0..=1.0).contains(&v);
        let fits = |offset: i32, size: u32| offset >= 0 && i64::from(offset) + i64::from(size) <= i64::from(i32::MAX);
        // Each viewport with its scissor: the draw's own, then the others of a draw that writes a viewport index.
        for (viewport, scissor) in std::iter::once((&self.viewport, &self.scissor)).chain(self.extra.iter().map(|(v, s)| (v, s))) {
            let vp = viewport.0.map(f32::from_bits);
            if !vp.iter().all(|v| v.is_finite()) || vp[2] <= 0.0 || vp[3] == 0.0 {
                refuse("dynamic.state.viewport")?;
            }
            if let Some(name) = offer.and_then(|o| o.viewport_refusal([vp[0], vp[1], vp[2], vp[3]])) {
                refuse(name)?;
            }
            if !caps.depth_range_unrestricted && (!unit(vp[4]) || !unit(vp[5])) {
                refuse("dynamic.state.viewport")?;
            }
            if !fits(scissor.offset.x, scissor.extent.width) || !fits(scissor.offset.y, scissor.extent.height) {
                refuse("dynamic.state.scissor")?;
            }
        }
        if !caps.depth_range_unrestricted {
            if self.depth_bounds_test && !self.depth_bounds.iter().all(|&b| unit(f32::from_bits(b))) {
                refuse("dynamic.state.depth_bounds")?;
            }
            if self.clamp_range.is_some_and(|r| !r.iter().all(|&b| unit(f32::from_bits(b)))) {
                refuse("dynamic.state.depth_clamp_range")?;
            }
        }
        let line_width = f32::from_bits(self.line_width);
        if !line_width.is_finite() || line_width <= 0.0 {
            refuse("dynamic.state.raster.line_width")?;
        }
        let bias = self.depth_bias.map(f32::from_bits);
        if !bias.iter().all(|v| v.is_finite()) || (!caps.depth_bias_clamp && bias[1] != 0.0) {
            refuse("dynamic.state.raster.depth_bias")?;
        }
        // The depth bias's unit, in the form this device has (`BiasUnit::resolve`).
        if self.depth_bias_enable {
            if let Err(name) = self.bias_unit.resolve(caps, self.depth_bias[0]) { refuse(name)?; }
        }
        // A restart on a list topology needs primitiveTopologyListRestart (Vulkan: VUID of the draw commands: "If the primitive topology is a list
        // type and primitiveRestartEnable is true, primitiveTopologyListRestart must be enabled"; the feature's text: "list type primitives ... can
        // use the primitive restart index value in index buffers").
        let strip_or_fan = matches!(
            self.topology,
            vk::PrimitiveTopology::LINE_STRIP | vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::TRIANGLE_FAN
                | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
        );
        if self.primitive_restart && !strip_or_fan && !caps.list_restart {
            refuse(RESTART_LIST_UNOFFERED)?;
        }
        if self.point_size != POINT_SIZE_ONE && !caps.large_points {
            refuse(POINT_SIZE_UNOFFERED)?;
        }
        // A size the program writes is clamped by the hardware to PA_SU_POINT_MINMAX (12.4 fixed point of the half size: pixels = value / 8) and by
        // Vulkan to pointSizeRange (VkPhysicalDeviceLimits: "the range [minimum,maximum] of supported sizes for points"): the same where the pair
        // covers the range.
        if self.point_size == POINT_SIZE_VERTEX {
            let (min, max) = (f32::from(self.point_limits.0) / 8.0, f32::from(self.point_limits.1) / 8.0);
            if min > caps.point_size_range[0] || max < caps.point_size_range[1] {
                refuse(POINT_SIZE_VERTEX_LIMITS)?;
            }
        }
        let valid_samples = self.samples.as_raw().count_ones() == 1 && self.samples.as_raw() <= 64;
        if !valid_samples {
            refuse("sample_count")?;
        }
        // A count the device offers for no attachment of the draw (`framebufferColorSampleCounts`, `framebufferDepthSampleCounts`,
        // `framebufferNoAttachmentsSampleCounts`, each for the attachments the draw has: a stricter test than the union of the colour and depth lists) is
        // refused `sample_count_not_offered` from the capability table, which also checks the sample locations; one sample is always offered.
        if valid_samples && self.samples != vk::SampleCountFlags::TYPE_1 {
            if let Err(name) = self.validate_samples(caps) { refuse(name)?; }
        }
        // Without independentBlend every attachment's blend state is the same (Vulkan valid usage of the colour blend state); the
        // holes between attachments are the default slot and are not attachments.
        if let Some(o) = offer {
            let mut real = self.colors.iter().take(self.color_count.into()).filter(|c| **c != BlendSlot::default());
            let differ = real.next().is_some_and(|first| real.any(|c| c != first));
            if let Some(name) = o.blend_state_refusal(differ) {
                refuse(name)?;
            }
        }
        if (!caps.depth_bounds && self.depth_bounds_test)
            || (!caps.depth_clamp && self.depth_clamp)
            || (!caps.depth_clip && self.depth_clip == self.depth_clamp)
            || (!caps.depth_clip_control && self.clip_negative_one)
            || (!caps.provoking_last && self.provoking_last)
            || (!caps.depth_clamp_control && self.clamp_range.is_some())
            || (!caps.alpha_to_one && self.alpha_to_one)
            || (!caps.logic_op && self.logic_enable)
            || (!caps.fill_mode_non_solid && self.polygon_mode != vk::PolygonMode::FILL)
            || (!caps.wide_lines && self.line_width != 1f32.to_bits())
        {
            refuse("state_feature_disabled")?;
        }
        // The line rasterization modes the device offers (`VK_EXT_line_rasterization`: `bresenhamLines`, `rectangularLines`, each with
        // the dynamic mode state): a mode it does not offer is a named stop; `DEFAULT` is always valid.
        if (self.line_mode == vk::LineRasterizationModeEXT::BRESENHAM && !caps.line_bresenham)
            || (self.line_mode == vk::LineRasterizationModeEXT::RECTANGULAR && !caps.line_rectangular)
        {
            refuse("line_rasterization_mode_unavailable")?;
        }
        if shader.vertex == vk::ShaderEXT::null() || (!caps.geometry_shader && shader.geometry != vk::ShaderEXT::null()) {
            refuse("shader_stage_unavailable")?;
        }
        Ok(())
    }

    /// What a multisampled draw asks of the device, each from the device's own report (`Capabilities`, never a card name). Vulkan: the
    /// rasterization sample count of a draw with attachments is the attachments' and one the device lists for the framebuffer
    /// (`framebufferColorSampleCounts`, `framebufferDepthSampleCounts` and `framebufferStencilSampleCounts`; with none,
    /// `framebufferNoAttachmentsSampleCounts`); custom sample locations need VK_EXT_sample_locations with the count in
    /// the device's sample location report. Fixed standard positions require `standardSampleLocations`.
    fn validate_samples(&self, caps: Capabilities) -> Result<(), &'static str> {
        let n = self.samples;
        let has = |c: vk::SampleCountFlags| c.contains(n);
        let counts_ok = if self.color_count == 0 && !self.depth_attached {
            has(caps.no_attachment_sample_counts)
        } else {
            (self.color_count == 0 || has(caps.color_sample_counts)) && (!self.depth_attached || has(caps.depth_sample_counts))
        };
        if !counts_ok {
            return Err("sample_count_not_offered");
        }
        if self.sample_locations == Locations::Standard && caps.standard_sample_locations {
            return Ok(());
        }
        let why = match self.sample_locations {
            Locations::Standard => "standard_sample_locations_not_offered",
            Locations::Custom { .. } => "sample_locations_not_offered",
        };
        // VUID-vkCmdSetSampleLocationsEXT-variableSampleLocations-01530 requires a matching
        // post-subpass declaration on non-variable devices. The shader-object path uses dynamic rendering.
        let Some((grid2, packed)) = self.locations_to_set(caps) else { return Err(why) };
        if caps.variable_sample_locations && msaa::locations_offered(caps, n.as_raw(), grid2, &packed) {
            Ok(())
        } else {
            Err(why)
        }
    }

    /// The custom locations to set for this draw, None for none: the game's own, or, on a device whose standard locations are not the
    /// Vulkan table's (`standardSampleLocations` false), the table itself. One sample: never.
    fn locations_to_set(&self, caps: Capabilities) -> Option<(bool, [u8; 32])> {
        msaa::locations_to_set(self.samples.as_raw(), &self.sample_locations, caps.standard_sample_locations)
    }

    /// The command that sets the depth bias: the plain one, or (a unit only the FLOAT representation expresses) `vkCmdSetDepthBias2EXT`. A
    /// unit this device cannot express is refused by `validate` first; the plain command is the fallback of the unreachable case.
    fn bias_command(&self, caps: Capabilities) -> Command {
        let [offset, clamp, slope] = self.depth_bias;
        match self.bias_unit.resolve(caps, offset) {
            Ok((constant, true)) => Command::Extension(ShaderState::DepthBiasFloat([constant, clamp, slope])),
            Ok((constant, false)) => Command::DepthBias([constant, clamp, slope]),
            Err(_) => Command::DepthBias(self.depth_bias),
        }
    }

    /// Records the commands that take a command buffer from `old` (None: nothing is known to be set) to `self`.
    /// The entry the native frame replay's draw lane (`native_frame::draw`) uses; the commands are `visit`'s.
    pub(in crate::gpu) unsafe fn record_changes(
        &self, old: Option<&State>, caps: Capabilities, cb: vk::CommandBuffer, d: &ash::Device, f: &ash::ext::shader_object::DeviceFn,
    ) -> u64 {
        self.visit(old, caps, |command| unsafe { command.record(cb, d, f) }).recorded
    }

    pub(super) fn visit(&self, old: Option<&State>, caps: Capabilities, mut record: impl FnMut(Command)) -> StateCalls {
        use Command as C;
        use ShaderState as S;

        let mut calls = StateCalls::default();
        macro_rules! change {
            ($field:ident => $command:expr) => {
                change!(old.is_some_and(|p| p.$field == self.$field), $command);
            };
            ($same:expr, $command:expr) => {
                if $same {
                    calls.skipped += 1;
                } else {
                    calls.recorded += 1;
                    record($command);
                }
            };
        }
        change!(old.is_some_and(|p| p.viewport == self.viewport && p.extra.len() == self.extra.len() && p.extra.iter().zip(&self.extra).all(|(a, b)| a.0 == b.0)),
            C::Viewports(self.viewport, self.extra.iter().map(|e| e.0).collect()));
        change!(old.is_some_and(|p| p.scissor == self.scissor && p.extra.len() == self.extra.len() && p.extra.iter().zip(&self.extra).all(|(a, b)| a.1 == b.1)),
            C::Scissors(self.scissor, self.extra.iter().map(|e| e.1).collect()));
        change!(topology => C::Topology(self.topology));
        change!(primitive_restart => C::PrimitiveRestart(self.primitive_restart));
        change!(rasterizer_discard => C::RasterizerDiscard(self.rasterizer_discard));
        change!(polygon_mode => C::Extension(S::PolygonMode(self.polygon_mode)));
        change!(cull => C::Cull(self.cull));
        change!(front => C::Front(self.front));
        change!(line_width => C::LineWidth(self.line_width));
        change!(depth_bias_enable => C::DepthBiasEnable(self.depth_bias_enable));
        change!(old.is_some_and(|p| p.depth_bias == self.depth_bias && p.bias_unit == self.bias_unit), self.bias_command(caps));
        change!(depth_test => C::DepthTest(self.depth_test));
        change!(depth_write => C::DepthWrite(self.depth_write));
        change!(depth_compare => C::DepthCompare(self.depth_compare));
        if caps.depth_bounds {
            change!(depth_bounds_test => C::DepthBoundsTest(self.depth_bounds_test));
            change!(depth_bounds => C::DepthBounds(self.depth_bounds));
        }
        if caps.depth_clamp {
            change!(depth_clamp => C::Extension(S::DepthClamp(self.depth_clamp.into())));
        }
        if caps.depth_clip {
            change!(depth_clip => C::Extension(S::DepthClip(self.depth_clip.into())));
        }
        if caps.depth_clip_control {
            change!(clip_negative_one => C::Extension(S::DepthClipNegativeOneToOne(self.clip_negative_one.into())));
        }
        if caps.provoking_last {
            change!(provoking_last => C::Extension(S::ProvokingVertex(if self.provoking_last { vk::ProvokingVertexModeEXT::LAST_VERTEX } else { vk::ProvokingVertexModeEXT::FIRST_VERTEX })));
        }
        if caps.line_modes() {
            change!(line_mode => C::Extension(S::LineRasterizationMode(self.line_mode)));
        }
        if caps.depth_clamp_control {
            change!(clamp_range => C::Extension(S::DepthClampRange(self.clamp_range)));
        }
        // Fragment shading rate (VK_KHR_fragment_shading_rate, covdbz4). A command buffer begins at full rate (`vk::fsr_default`, 1x1 with both
        // combiners KEEP, which a device that enabled the pipeline rate needs set before any draw), so a draw whose rate is that of the one before
        // it (or full rate with no draw before) records nothing: every draw of the saved frames, whose registers hold no rate, adds no command.
        if self.fsr != old.map_or(Fsr::default(), |p| p.fsr) {
            // (The sizes a device lists are those it shades at with one sample per pixel: a multisampled draw is shaded at full rate, with no HTILE rate.)
            let (mut fsr, mut fcaps) = (self.fsr, caps.fsr);
            if self.samples != vk::SampleCountFlags::TYPE_1 {
                fsr.htile = false;
                fcaps.rates = 1;
            }
            if let Some((size, ops)) = fsr.resolve(&fcaps) {
                change!(false, C::Extension(S::FragmentShadingRate(size, ops)));
            }
        }
        change!(stencil_test => C::StencilTest(self.stencil_test));
        for (i, face) in [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK].into_iter().enumerate() {
            let s = self.stencil[i];
            let p = old.map(|p| p.stencil[i]);
            change!(p.is_some_and(|p| p.ops == s.ops), C::StencilOps(face, s.ops));
            change!(p.is_some_and(|p| p.compare_mask == s.compare_mask), C::StencilCompareMask(face, s.compare_mask));
            change!(p.is_some_and(|p| p.write_mask == s.write_mask), C::StencilWriteMask(face, s.write_mask));
            change!(p.is_some_and(|p| p.reference == s.reference), C::StencilReference(face, s.reference));
        }
        change!(samples => C::Extension(S::RasterSamples(self.samples)));
        change!(
            old.is_some_and(|p| p.samples == self.samples && p.sample_mask == self.sample_mask),
            C::Extension(S::SampleMask(self.samples, self.sample_mask))
        );
        change!(alpha_to_coverage => C::Extension(S::AlphaToCoverage(self.alpha_to_coverage.into())));
        // Custom sample locations (VK_EXT_sample_locations): only a device that offers them has the state, then the enable is set where the
        // previous draw's differs (the first draw of a command buffer sets it), and the locations only while on.
        if caps.sample_locations {
            let new = self.locations_to_set(caps);
            let prev = old.map(|p| (p.locations_to_set(caps), p.samples));
            change!(prev.is_some_and(|(p, _)| p.is_some() == new.is_some()), C::Extension(S::SampleLocationsEnable(new.is_some().into())));
            if let Some((grid2, packed)) = new {
                change!(prev.is_some_and(|(p, s)| p == new && s == self.samples), C::Extension(S::SampleLocations { samples: self.samples, grid2, packed }));
            }
        }
        if caps.alpha_to_one {
            change!(alpha_to_one => C::Extension(S::AlphaToOne(self.alpha_to_one.into())));
        }
        if caps.logic_op {
            change!(logic_enable => C::Extension(S::LogicOpEnable(self.logic_enable.into())));
            if let Some(op) = self.logic_op {
                change!(logic_op => C::Extension(S::LogicOp(op)));
            }
        }
        for (i, color) in self.colors.iter().take(self.color_count.into()).enumerate() {
            let p = old.filter(|p| i < usize::from(p.color_count)).map(|p| &p.colors[i]);
            let slot = i as u32;
            change!(p.is_some_and(|p| p.enable == color.enable), C::Extension(S::BlendEnable(slot, color.enable.into())));
            change!(
                p.is_some_and(|p| p.color == color.color && p.alpha == color.alpha),
                C::Extension(S::BlendEquation(slot, color.equation()))
            );
            change!(p.is_some_and(|p| p.write_mask == color.write_mask), C::Extension(S::ColorWriteMask(slot, color.write_mask)));
        }
        if let Some(constants) = self.blend_constants {
            change!(blend_constants => C::BlendConstants(constants));
        }
        change!(old.is_some(), C::VertexInput);
        calls
    }
}

impl Command {
    pub(super) unsafe fn record(self, cb: vk::CommandBuffer, d: &ash::Device, f: &ash::ext::shader_object::DeviceFn) {
        unsafe {
            match self {
                Self::Viewports(vp, more) if more.is_empty() => defer::viewports_with_count(cb, d, &[vp.into()]),
                Self::Viewports(vp, more) => {
                    let all: Vec<vk::Viewport> = std::iter::once(vp).chain(more).map(Into::into).collect();
                    defer::viewports_with_count(cb, d, &all)
                }
                Self::Scissors(rect, more) if more.is_empty() => defer::scissors_with_count(cb, d, &[rect]),
                Self::Scissors(rect, more) => {
                    let all: Vec<vk::Rect2D> = std::iter::once(rect).chain(more).collect();
                    defer::scissors_with_count(cb, d, &all)
                }
                Self::Topology(value) => d.cmd_set_primitive_topology(cb, value),
                Self::PrimitiveRestart(value) => d.cmd_set_primitive_restart_enable(cb, value),
                Self::RasterizerDiscard(value) => d.cmd_set_rasterizer_discard_enable(cb, value),
                Self::Cull(value) => d.cmd_set_cull_mode(cb, value),
                Self::Front(value) => d.cmd_set_front_face(cb, value),
                Self::LineWidth(value) => d.cmd_set_line_width(cb, f32::from_bits(value)),
                Self::DepthBiasEnable(value) => d.cmd_set_depth_bias_enable(cb, value),
                Self::DepthBias(bias) => {
                    let [constant, clamp, slope] = bias.map(f32::from_bits);
                    d.cmd_set_depth_bias(cb, constant, clamp, slope);
                }
                Self::DepthTest(value) => d.cmd_set_depth_test_enable(cb, value),
                Self::DepthWrite(value) => d.cmd_set_depth_write_enable(cb, value),
                Self::DepthCompare(value) => d.cmd_set_depth_compare_op(cb, value),
                Self::DepthBoundsTest(value) => d.cmd_set_depth_bounds_test_enable(cb, value),
                Self::DepthBounds(bounds) => {
                    let [min, max] = bounds.map(f32::from_bits);
                    d.cmd_set_depth_bounds(cb, min, max);
                }
                Self::StencilTest(value) => d.cmd_set_stencil_test_enable(cb, value),
                Self::StencilOps(face, (fail, pass, depth_fail, compare)) => d.cmd_set_stencil_op(cb, face, fail, pass, depth_fail, compare),
                Self::StencilCompareMask(face, value) => d.cmd_set_stencil_compare_mask(cb, face, value),
                Self::StencilWriteMask(face, value) => d.cmd_set_stencil_write_mask(cb, face, value),
                Self::StencilReference(face, value) => d.cmd_set_stencil_reference(cb, face, value),
                Self::BlendConstants(constants) => d.cmd_set_blend_constants(cb, &constants.map(f32::from_bits)),
                Self::VertexInput => defer::vertex_input(cb, f, &[], &[]),
                Self::Extension(op) => defer::shader_state(cb, f, op),
            }
        }
    }
}

#[cfg(test)]
mod line_mode_tests {
    use super::*;
    use vk::LineRasterizationModeEXT as M;

    fn state(line_mode: M) -> State {
        let face = StencilFace { ops: (vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS), compare_mask: 0xFF, write_mask: 0xFF, reference: 0 };
        State {
            viewport: Viewport([0, 0, 1f32.to_bits(), 1f32.to_bits(), 0, 1f32.to_bits()]), scissor: vk::Rect2D::default(),
            topology: vk::PrimitiveTopology::LINE_LIST, primitive_restart: false, rasterizer_discard: false, polygon_mode: vk::PolygonMode::FILL,
            cull: vk::CullModeFlags::NONE, front: vk::FrontFace::COUNTER_CLOCKWISE, line_width: 1f32.to_bits(), depth_bias_enable: false, depth_bias: [0; 3],
            depth_test: false, depth_write: false, depth_compare: vk::CompareOp::ALWAYS, depth_bounds_test: false, depth_bounds: [0; 2],
            depth_clamp: false, depth_clip: true, clip_negative_one: false, provoking_last: false, line_mode, clamp_range: None, fsr: Fsr::default(),
            stencil_test: false, stencil: [face; 2], samples: vk::SampleCountFlags::TYPE_1, sample_locations: Locations::Standard, depth_attached: false, sample_mask: [!0; 2], alpha_to_coverage: false,
            alpha_to_one: false, colors: [BlendSlot::default(); 8], color_count: 0, blend_constants: None, logic_enable: false, logic_op: None,
            bias_unit: BiasUnit::Format, point_size: POINT_SIZE_ONE, point_limits: (0, u16::MAX), extra: Vec::new(),
        }
    }

    /// A made-up device report: `bresenham` and `rectangular` are the line modes it offers (the device module sets both only with
    /// the extension's feature and the extended dynamic state 3 command).
    fn caps(bresenham: bool, rectangular: bool) -> Capabilities {
        Capabilities {
            geometry_shader: false, depth_bounds: false, depth_clamp: false, depth_clip: true, alpha_to_one: false, logic_op: false,
            max_indirect_count: 1, draw_indirect_first_instance: false, depth_bias_clamp: false, fill_mode_non_solid: false, wide_lines: false,
            legacy_vertex_attributes: false, depth_range_unrestricted: false, depth_clip_control: false, provoking_last: false,
            depth_clamp_control: false, line_bresenham: bresenham, line_rectangular: rectangular,
            ..Capabilities::OFF
        }
    }

    fn shaders() -> GraphicsShaders {
        GraphicsShaders { vertex: <vk::ShaderEXT as ash::vk::Handle>::from_raw(1), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() }
    }

    fn line_commands(new: &State, old: Option<&State>, caps: Capabilities) -> Vec<M> {
        let mut found = Vec::new();
        new.visit(old, caps, |c| {
            if let Command::Extension(ShaderState::LineRasterizationMode(m)) = c {
                found.push(m);
            }
        });
        found
    }

    /// A mode the device offers validates; one it does not offer is a named stop; `DEFAULT` needs nothing of the device.
    #[test]
    fn a_line_mode_the_device_does_not_offer_is_a_named_stop() {
        let validate = |m: M, c: Capabilities| state(m).validate(c, shaders());
        assert_eq!(validate(M::DEFAULT, caps(false, false)), Ok(()));
        assert_eq!(validate(M::DEFAULT, caps(true, true)), Ok(()));
        assert_eq!(validate(M::BRESENHAM, caps(true, false)), Ok(()));
        assert_eq!(validate(M::BRESENHAM, caps(false, true)), Err("line_rasterization_mode_unavailable"));
        assert_eq!(validate(M::BRESENHAM, caps(false, false)), Err("line_rasterization_mode_unavailable"));
        assert_eq!(validate(M::RECTANGULAR, caps(false, true)), Ok(()));
        assert_eq!(validate(M::RECTANGULAR, caps(true, false)), Err("line_rasterization_mode_unavailable"));
        assert_eq!(validate(M::RECTANGULAR, caps(false, false)), Err("line_rasterization_mode_unavailable"));
    }

    /// The mode is one dynamic command, recorded when it changes (and at the first draw of a command buffer), and none on a device
    /// without the dynamic state: a draw whose mode does not change records nothing for it.
    #[test]
    fn the_line_mode_is_one_dynamic_command_when_it_changes() {
        let on = caps(true, true);
        let default = state(M::DEFAULT);
        let bres = state(M::BRESENHAM);
        assert_eq!(line_commands(&default, None, on), [M::DEFAULT]);
        assert_eq!(line_commands(&bres, None, on), [M::BRESENHAM]);
        assert_eq!(line_commands(&bres, Some(&default), on), [M::BRESENHAM]);
        assert_eq!(line_commands(&default, Some(&bres), on), [M::DEFAULT]);
        assert_eq!(line_commands(&bres, Some(&bres), on), Vec::<M>::new());
        assert_eq!(line_commands(&state(M::RECTANGULAR), Some(&bres), on), [M::RECTANGULAR]);
        // A device that offers neither mode has no dynamic state to set: nothing is recorded, whatever the mode.
        assert_eq!(line_commands(&bres, None, caps(false, false)), Vec::<M>::new());
        // Must change nothing: the other state is recorded as before (the same state twice records no command at all).
        let calls = default.visit(Some(&default), on, |_| {});
        assert_eq!(calls.recorded, 0);
        let first = default.visit(None, caps(false, false), |_| {}).recorded;
        assert_eq!(default.visit(None, on, |_| {}).recorded, first + 1);
    }
}

#[cfg(test)]
mod ms_tests {
    use super::*;

    fn face() -> StencilFace {
        StencilFace { ops: (vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS), compare_mask: 0xFF, write_mask: 0xFF, reference: 0 }
    }

    /// A one-sample state with one colour slot, the shape of every draw of the saved frames.
    fn base() -> State {
        State {
            viewport: Viewport([0, 0, 1f32.to_bits(), 1f32.to_bits(), 0, 1f32.to_bits()]),
            scissor: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 4, height: 4 } },
            topology: vk::PrimitiveTopology::TRIANGLE_LIST, primitive_restart: false, rasterizer_discard: false, polygon_mode: vk::PolygonMode::FILL,
            cull: vk::CullModeFlags::NONE, front: vk::FrontFace::CLOCKWISE, line_width: 1f32.to_bits(), depth_bias_enable: false, depth_bias: [0; 3],
            depth_test: false, depth_write: false, depth_compare: vk::CompareOp::ALWAYS, depth_bounds_test: false, depth_bounds: [0; 2],
            depth_clamp: false, depth_clip: true, clip_negative_one: false, provoking_last: false, line_mode: vk::LineRasterizationModeEXT::DEFAULT, clamp_range: None, fsr: Fsr::default(), stencil_test: false, stencil: [face(), face()],
            samples: vk::SampleCountFlags::TYPE_1, sample_locations: Locations::Standard, depth_attached: false, sample_mask: [!0; 2],
            alpha_to_coverage: false, alpha_to_one: false, colors: [BlendSlot::default(); 8], color_count: 1, blend_constants: None, logic_enable: false, logic_op: None,
            bias_unit: BiasUnit::Format, point_size: POINT_SIZE_ONE, point_limits: (0, u16::MAX), extra: Vec::new(),
        }
    }

    const ALL: vk::SampleCountFlags = vk::SampleCountFlags::from_raw(0b1_1111);
    use ash::vk::Handle as _;
    fn shaders() -> GraphicsShaders {
        GraphicsShaders { vertex: vk::ShaderEXT::from_raw(1), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() }
    }

    /// Device reports, made up: what a device lists and nothing else.
    fn report(color: vk::SampleCountFlags, depth: vk::SampleCountFlags, none: vk::SampleCountFlags, standard: bool, locs: Option<(vk::SampleCountFlags, u32)>) -> Capabilities {
        Capabilities {
            depth_clip: true, depth_range_unrestricted: true,
            color_sample_counts: color, depth_sample_counts: depth, no_attachment_sample_counts: none, standard_sample_locations: standard,
            sample_locations: locs.is_some(), sample_location_counts: locs.map_or(vk::SampleCountFlags::empty(), |l| l.0), sample_location_grid: locs.map_or([0, 0], |l| [l.1, l.1]),
            sample_location_grids: [[locs.map_or(0, |l| l.1); 2]; 5], sample_location_range: [0.0, 0.9375], sample_location_bits: 4, variable_sample_locations: true,
            ..Capabilities::OFF
        }
    }

    fn custom(grid2: bool) -> Locations {
        let mut packed = [0u8; 32];
        packed[0] = 0x13;
        Locations::Custom { grid2, packed }
    }

    fn commands(state: &State, old: Option<&State>, caps: Capabilities) -> (Vec<Command>, StateCalls) {
        let mut out = Vec::new();
        let calls = state.visit(old, caps, |c| out.push(c));
        (out, calls)
    }

    fn locs_commands(v: &[Command]) -> (usize, usize) {
        let e = v.iter().filter(|c| matches!(c, Command::Extension(ShaderState::SampleLocationsEnable(_)))).count();
        let l = v.iter().filter(|c| matches!(c, Command::Extension(ShaderState::SampleLocations { .. }))).count();
        (e, l)
    }

    #[test]
    fn a_made_up_report_decides_each_sample_count_by_its_own_lists() {
        for n in [2u32, 4, 8, 16] {
            let samples = vk::SampleCountFlags::from_raw(n);
            let mut s = base();
            s.samples = samples;
            // Colour only: the colour list decides; depth's does not.
            for (color, depth, ok) in [(ALL, vk::SampleCountFlags::empty(), true), (vk::SampleCountFlags::TYPE_1, ALL, false), (ALL ^ samples, ALL, false)] {
                let c = report(color, depth, vk::SampleCountFlags::empty(), true, None);
                assert_eq!(s.validate(c, shaders()), if ok { Ok(()) } else { Err("sample_count_not_offered") }, "{n} colour {color:?}");
            }
            // With a depth plane both lists decide.
            s.depth_attached = true;
            for (color, depth, ok) in [(ALL, ALL, true), (ALL, ALL ^ samples, false), (ALL ^ samples, ALL, false)] {
                let c = report(color, depth, vk::SampleCountFlags::empty(), true, None);
                assert_eq!(s.validate(c, shaders()), if ok { Ok(()) } else { Err("sample_count_not_offered") }, "{n} depth {depth:?}");
            }
            // No attachment at all: the no-attachment list decides.
            s.depth_attached = false;
            s.color_count = 0;
            for (none, ok) in [(ALL, true), (ALL ^ samples, false), (vk::SampleCountFlags::empty(), false)] {
                let c = report(ALL, ALL, none, true, None);
                assert_eq!(s.validate(c, shaders()), if ok { Ok(()) } else { Err("sample_count_not_offered") }, "{n} none {none:?}");
            }
        }
    }

    #[test]
    fn custom_locations_need_the_extension_the_count_and_the_grid_and_standard_ones_need_a_standard_device() {
        let four = vk::SampleCountFlags::TYPE_4;
        let mut s = base();
        s.samples = four;
        s.sample_locations = custom(false);
        // The extension absent, the count missing from its list, a grid too small: each by name.
        assert_eq!(s.validate(report(ALL, ALL, ALL, true, None), shaders()), Err("sample_locations_not_offered"));
        assert_eq!(s.validate(report(ALL, ALL, ALL, true, Some((vk::SampleCountFlags::TYPE_8, 1))), shaders()), Err("sample_locations_not_offered"));
        assert_eq!(s.validate(report(ALL, ALL, ALL, true, Some((ALL, 0))), shaders()), Err("sample_locations_not_offered"));
        assert_eq!(s.validate(report(ALL, ALL, ALL, true, Some((ALL, 1))), shaders()), Ok(()));
        s.sample_locations = custom(true);
        assert_eq!(s.validate(report(ALL, ALL, ALL, true, Some((ALL, 1))), shaders()), Err("sample_locations_not_offered"));
        assert_eq!(s.validate(report(ALL, ALL, ALL, true, Some((ALL, 2))), shaders()), Ok(()));
        // Standard locations: a device whose own locations are the standard ones needs nothing; one whose are not needs the extension to set them.
        s.sample_locations = Locations::Standard;
        assert_eq!(s.validate(report(ALL, ALL, ALL, true, None), shaders()), Ok(()));
        assert_eq!(s.validate(report(ALL, ALL, ALL, false, None), shaders()), Err("standard_sample_locations_not_offered"));
        assert_eq!(s.validate(report(ALL, ALL, ALL, false, Some((ALL, 1))), shaders()), Ok(()));
        assert_eq!(s.validate(report(ALL, ALL, ALL, false, Some((vk::SampleCountFlags::TYPE_2, 1))), shaders()), Err("standard_sample_locations_not_offered"));
    }

    #[test]
    fn msaa_device_offers_are_checked_on_the_actual_ordered_pattern() {
        let mut state = base();
        state.samples = vk::SampleCountFlags::TYPE_4;
        state.sample_locations = custom(true);
        let mut on = report(ALL, ALL, ALL, true, Some((ALL, 2)));
        on.sample_location_range = [0.5, 0.6875];
        assert_eq!(state.validate(on, shaders()), Ok(()), "only the coordinates the draw uses need to fit");
        let mut per_count_x = on;
        per_count_x.sample_location_grids[2][0] = 3;
        let mut per_count_y = on;
        per_count_y.sample_location_grids[2][1] = 3;
        for rejected in [
            Capabilities { sample_location_counts: vk::SampleCountFlags::TYPE_2, ..on },
            Capabilities { sample_location_grid: [1, 2], ..on },
            Capabilities { sample_location_grid: [2, 1], ..on },
            per_count_x,
            per_count_y,
            Capabilities { sample_location_range: [0.5625, 0.6875], ..on },
            Capabilities { sample_location_range: [0.5, 0.625], ..on },
            Capabilities { sample_location_bits: 3, ..on },
            Capabilities { variable_sample_locations: false, ..on },
        ] {
            assert_eq!(state.validate(rejected, shaders()), Err("sample_locations_not_offered"));
        }
        // Half-pixel positions are exactly representable with one subpixel bit.
        state.sample_locations = Locations::Custom { grid2: false, packed: [0; 32] };
        assert_eq!(state.validate(Capabilities { sample_location_range: [0.5; 2], sample_location_bits: 1, ..on }, shaders()), Ok(()));
        state.sample_locations = Locations::Standard;
        assert_eq!(state.validate(Capabilities { variable_sample_locations: false, ..on }, shaders()), Ok(()));
        assert_eq!(state.validate(Capabilities { standard_sample_locations: false, ..on }, shaders()), Err("standard_sample_locations_not_offered"));
        assert_eq!(state.validate(Capabilities { standard_sample_locations: false, sample_location_range: [0.0, 0.9375], ..on }, shaders()), Ok(()));
        state.samples = vk::SampleCountFlags::TYPE_1;
        assert_eq!(state.validate(report(vk::SampleCountFlags::empty(), vk::SampleCountFlags::empty(), vk::SampleCountFlags::empty(), false, None), shaders()), Ok(()));
    }

    #[test]
    fn the_locations_commands_follow_the_state_and_the_device() {
        let on = report(ALL, ALL, ALL, true, Some((ALL, 2)));
        let mut one = base();
        let mut four = base();
        four.samples = vk::SampleCountFlags::TYPE_4;
        // A device with the extension: the first draw of a command buffer sets the enable (off), later equal draws nothing.
        let (first, _) = commands(&one, None, on);
        assert_eq!(locs_commands(&first), (1, 0));
        assert!(first.iter().any(|c| matches!(c, Command::Extension(ShaderState::SampleLocationsEnable(0)))));
        let (again, _) = commands(&one, Some(&one), on);
        assert_eq!(locs_commands(&again), (0, 0));
        // Standard locations on a standard device: the enable stays off and no locations are set.
        let (std4, _) = commands(&four, Some(&one), on);
        assert_eq!(locs_commands(&std4), (0, 0));
        // Custom: the enable on and the locations, once; the same again nothing; back to one sample the enable off.
        four.sample_locations = custom(false);
        let (c1, _) = commands(&four, Some(&one), on);
        assert_eq!(locs_commands(&c1), (1, 1));
        assert!(c1.iter().any(|c| matches!(c, Command::Extension(ShaderState::SampleLocationsEnable(1)))));
        let (c2, _) = commands(&four, Some(&four), on);
        assert_eq!(locs_commands(&c2), (0, 0));
        let mut other = four.clone();
        other.sample_locations = custom(true);
        let (c3, _) = commands(&other, Some(&four), on);
        assert_eq!(locs_commands(&c3), (0, 1));
        let (back, _) = commands(&one, Some(&four), on);
        assert_eq!(locs_commands(&back), (1, 0));
        // A device whose standard locations are not the table's, with the extension: the standard table is set as the locations.
        let odd = report(ALL, ALL, ALL, false, Some((ALL, 1)));
        four.sample_locations = Locations::Standard;
        let (t, _) = commands(&four, Some(&one), odd);
        assert_eq!(locs_commands(&t), (1, 1));
        let set = t.iter().find_map(|c| match c { Command::Extension(ShaderState::SampleLocations { samples, grid2, packed }) => Some((*samples, *grid2, *packed)), _ => None }).unwrap();
        assert_eq!((set.0, set.1), (vk::SampleCountFlags::TYPE_4, false));
        assert_eq!(set.2[..4], msaa::standard(4).unwrap()[..4]);
        // Eight samples need all eight, sixteen all sixteen of their own table.
        one.samples = vk::SampleCountFlags::TYPE_8;
        let (e, _) = commands(&one, None, odd);
        assert_eq!(locs_commands(&e), (1, 1));
        one.samples = vk::SampleCountFlags::TYPE_16;
        let (s16, _) = commands(&one, None, odd);
        assert_eq!(locs_commands(&s16), (1, 1));
        let set = s16.iter().find_map(|c| match c { Command::Extension(ShaderState::SampleLocations { samples, grid2, packed }) => Some((*samples, *grid2, *packed)), _ => None }).unwrap();
        assert_eq!((set.0, set.1), (vk::SampleCountFlags::TYPE_16, false));
        assert_eq!(set.2[..16], msaa::standard(16).unwrap()[..16]);
        // A device that lists no 16-sample locations refuses the state by name, as for any count.
        let eight = report(ALL, ALL, ALL, false, Some((vk::SampleCountFlags::from_raw(0b1111), 1)));
        assert_eq!(one.validate(eight, shaders()), Err("standard_sample_locations_not_offered"));
    }

    #[test]
    fn a_one_sample_state_records_the_same_commands_as_before_on_a_device_without_the_extension() {
        let none = report(ALL, ALL, ALL, true, None);
        let one = base();
        // With the extension absent the state records no locations command whatever the state holds (a custom one is refused in `validate`).
        for s in [one.clone(), { let mut s = one.clone(); s.sample_locations = custom(true); s }] {
            let (v, calls) = commands(&s, None, none);
            assert_eq!(locs_commands(&v), (0, 0));
            assert_eq!(calls.skipped, 0);
            // Every command of the first draw plus none: the same count with the extension (one more: the enable) as without.
            let (w, _) = commands(&s, None, report(ALL, ALL, ALL, true, Some((ALL, 1))));
            assert_eq!(w.len(), v.len() + 1);
        }
        // A one-sample draw never sets locations even when the state asks for custom ones: the draw has no multisample state.
        let mut s = one.clone();
        s.sample_locations = custom(false);
        let (v, _) = commands(&s, None, report(ALL, ALL, ALL, true, Some((ALL, 2))));
        assert_eq!(locs_commands(&v), (1, 0));
        // And its validation is the old one: sample count one asks nothing of the multisample lists.
        assert_eq!(base().validate(report(vk::SampleCountFlags::empty(), vk::SampleCountFlags::empty(), vk::SampleCountFlags::empty(), false, None), shaders()), Ok(()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    /// A state `validate` accepts on a device with `caps()`.
    fn plain() -> State {
        State {
            viewport: Viewport::from(vk::Viewport { x: 0.0, y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }),
            scissor: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 64, height: 64 } },
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            line_width: 1f32.to_bits(),
            point_size: POINT_SIZE_ONE,
            point_limits: (0, u16::MAX),
            samples: vk::SampleCountFlags::TYPE_1,
            ..State::default()
        }
    }

    fn caps() -> Capabilities {
        Capabilities { depth_clip: true, depth_bias_clamp: true, ..Default::default() }
    }

    fn shaders() -> GraphicsShaders {
        GraphicsShaders { vertex: vk::ShaderEXT::from_raw(1), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() }
    }

    fn commands(state: &State, old: Option<&State>, caps: Capabilities) -> Vec<String> {
        let mut out = Vec::new();
        state.visit(old, caps, |c| {
            out.push(match c {
                Command::DepthBias(w) => format!("bias {:?}", w.map(f32::from_bits)),
                Command::Extension(ShaderState::DepthBiasFloat(w)) => format!("bias2-float {:?}", w.map(f32::from_bits)),
                _ => return,
            })
        });
        out
    }

    /// A restart on a list is the device's `primitiveTopologyListRestart`, a made-up device report with and without it; the strips and fans need none.
    #[test]
    fn a_list_restart_is_the_devices() {
        use vk::PrimitiveTopology as P;
        let with = Capabilities { list_restart: true, ..caps() };
        for (t, list) in [
            (P::POINT_LIST, true), (P::LINE_LIST, true), (P::TRIANGLE_LIST, true),
            (P::LINE_STRIP, false), (P::TRIANGLE_STRIP, false), (P::TRIANGLE_FAN, false),
        ] {
            let mut s = plain();
            s.topology = t;
            s.primitive_restart = true;
            assert_eq!(s.validate(caps(), shaders()), if list { Err(RESTART_LIST_UNOFFERED) } else { Ok(()) }, "{t:?} without");
            assert_eq!(s.validate(with, shaders()), Ok(()), "{t:?} with");
            // Must change nothing: no restart, on a device without the feature.
            s.primitive_restart = false;
            assert_eq!(s.validate(caps(), shaders()), Ok(()), "{t:?} off");
        }
    }

    /// A point whose size the vertex program writes is data the draw cannot read: it needs `largePoints` (a made-up device without it refuses, one
    /// size or another), and the hardware's clamp, PA_SU_POINT_MINMAX, must cover the device's `pointSizeRange` (the pair in the unit of 8 per pixel).
    #[test]
    fn a_vertex_written_point_needs_large_points_and_its_limits_to_cover_the_range() {
        let mut s = plain();
        s.point_size = POINT_SIZE_VERTEX;
        let dev = |large_points, range| Capabilities { large_points, point_size_range: range, ..caps() };
        for limits in [(0, u16::MAX), (8, 16380)] {
            s.point_limits = limits;
            assert_eq!(s.validate(dev(false, [1.0, 1.0]), shaders()), Err(POINT_SIZE_UNOFFERED), "{limits:?} without largePoints");
            assert_eq!(s.validate(dev(true, [1.0, 2047.5]), shaders()), Ok(()), "{limits:?}");
        }
        for (limits, range, ok) in [((9, 16380), [1.0, 2047.5], false), ((8, 16379), [1.0, 2047.5], false), ((8, 16380), [0.5, 2047.5], false), ((4, 16380), [0.5, 2047.5], true), ((0, 8), [1.0, 1.0], true)] {
            s.point_limits = limits;
            assert_eq!(s.validate(dev(true, range), shaders()), if ok { Ok(()) } else { Err(POINT_SIZE_VERTEX_LIMITS) }, "{limits:?} {range:?}");
        }
        // The registers' point (any other size) reads no limits here.
        s.point_size = 16;
        s.point_limits = (0, 0);
        assert_eq!(s.validate(dev(true, [1.0, 2047.5]), shaders()), Ok(()));
    }

    /// A point of another size than one pixel is the device's `largePoints`; one pixel needs nothing.
    #[test]
    fn a_large_point_is_the_devices() {
        let mut s = plain();
        assert_eq!(s.validate(caps(), shaders()), Ok(()));
        for size in [1u16, 7, 9, 16, 0xFFFF] {
            s.point_size = size;
            assert_eq!(s.validate(caps(), shaders()), Err(POINT_SIZE_UNOFFERED), "{size}");
            assert_eq!(s.validate(Capabilities { large_points: true, ..caps() }, shaders()), Ok(()), "{size}");
        }
    }

    /// The depth bias's unit in the form each made-up device has: Vulkan's own unit as it is, a constant r exactly through the FLOAT representation
    /// where the device offers it, rescaled on a fixed-point attachment, and refused on a float one without it.
    #[test]
    fn a_depth_bias_unit_is_exact_or_named() {
        let float = Capabilities { depth_bias_float: true, ..caps() };
        let off = 3f32.to_bits();
        // Vulkan's own unit: the same command with or without the extension, nothing recorded differently.
        for c in [caps(), float] {
            assert_eq!(BiasUnit::Format.resolve(c, off), Ok((off, false)));
        }
        // (-24, 0) on a D16: r = 2^-24, Vulkan's r there is 2^-16: factor 3 / 256 without the extension; 3 * 2^-24 in the FLOAT form with it.
        let d16 = BiasUnit::Constant { exp: -24, bits: 16 };
        assert_eq!(d16.resolve(caps(), off), Ok((0.01171875f32.to_bits(), false)));
        assert_eq!(d16.resolve(float, off), Ok(((3.0 * 2f32.powi(-24)).to_bits(), true)));
        // (-16, 0) on a D24: r = 2^-16, Vulkan's r is 2^-24: factor 3 * 256.
        assert_eq!(BiasUnit::Constant { exp: -16, bits: 24 }.resolve(caps(), off), Ok((768f32.to_bits(), false)));
        // (-24, 0) and (0, 0) on a D32 float: only the FLOAT form has a constant r.
        let d32 = BiasUnit::Constant { exp: -24, bits: 0 };
        assert_eq!(d32.resolve(caps(), off), Err(BIAS_UNORM_ON_FLOAT));
        assert_eq!(d32.resolve(float, off), Ok(((3.0 * 2f32.powi(-24)).to_bits(), true)));
        assert_eq!(BiasUnit::Constant { exp: 0, bits: 0 }.resolve(float, off), Ok((off, true)), "r = 1 is the FLOAT representation as it is");
        // A float word of another mantissa count on a float attachment: Vulkan's rule scaled by 2^(exp + 23), on any device.
        for c in [caps(), float] {
            assert_eq!(BiasUnit::Mantissa { exp: -20 }.resolve(c, off), Ok((24f32.to_bits(), false)));
            assert_eq!(BiasUnit::Mantissa { exp: -23 }.resolve(c, off), Ok((off, false)));
        }
        // A scaled factor that is not that value in an f32: named. A value that is not finite is `validate`'s own refusal.
        assert_eq!(BiasUnit::Constant { exp: 127, bits: 24 }.resolve(caps(), off), Err(BIAS_UNIT_RANGE));
        assert_eq!(BiasUnit::Constant { exp: -128, bits: 0 }.resolve(float, 1f32.to_bits()), Ok((1 << 21, true)), "2^-128 is an exact denormal");
        assert_eq!(BiasUnit::Constant { exp: -128, bits: 0 }.resolve(float, 2f32.powi(-30).to_bits()), Err(BIAS_UNIT_RANGE), "2^-158 is no f32");
        assert_eq!(BiasUnit::Constant { exp: -128, bits: 0 }.resolve(float, 0), Ok((0, true)), "zero scales to zero");
        assert_eq!(BiasUnit::Constant { exp: -24, bits: 16 }.resolve(caps(), f32::NAN.to_bits()), Ok((f32::NAN.to_bits(), false)));
        // Every NEG_NUM_DB_BITS on a unit-bit attachment: exact (the scaled value read back is the product) or named, never a wrong value.
        for exp in i8::MIN..=i8::MAX {
            for bits in [0u8, 16, 24] {
                for c in [caps(), float] {
                    match (BiasUnit::Constant { exp, bits }).resolve(c, off) {
                        Ok((v, true)) => assert_eq!(f64::from(f32::from_bits(v)), 3.0 * 2f64.powi(i32::from(exp)), "{exp} {bits}"),
                        Ok((v, false)) => assert_eq!(f64::from(f32::from_bits(v)), 3.0 * 2f64.powi(i32::from(exp) + i32::from(bits)), "{exp} {bits}"),
                        Err(e) => assert!(e == BIAS_UNIT_RANGE || (e == BIAS_UNORM_ON_FLOAT && bits == 0 && !c.depth_bias_float), "{exp} {bits}: {e}"),
                    }
                }
            }
        }
    }

    /// `validate` refuses the unit the device cannot express, and the recorder sets the FLOAT form only for the unit that needs it, again when the unit
    /// changes and not when nothing did.
    #[test]
    fn the_depth_bias_command_follows_the_unit() {
        let float = Capabilities { depth_bias_float: true, ..caps() };
        let mut s = plain();
        s.depth_bias_enable = true;
        s.depth_bias = [3f32.to_bits(), 0, 2f32.to_bits()];
        // Vulkan's own unit: the plain command, on both devices.
        for c in [caps(), float] {
            assert_eq!(s.validate(c, shaders()), Ok(()));
            assert_eq!(commands(&s, None, c), ["bias [3.0, 0.0, 2.0]"]);
        }
        // (-24, 0) on a D32 float.
        s.bias_unit = BiasUnit::Constant { exp: -24, bits: 0 };
        assert_eq!(s.validate(caps(), shaders()), Err(BIAS_UNORM_ON_FLOAT));
        assert_eq!(s.validate(float, shaders()), Ok(()));
        let float_bias = format!("bias2-float {:?}", [3.0 * 2f32.powi(-24), 0.0, 2.0]);
        assert_eq!(commands(&s, None, float), [float_bias.clone()]);
        // The same state again records nothing; the plain unit with the same words after the FLOAT one records the plain command again.
        assert!(commands(&s, Some(&s.clone()), float).is_empty());
        let mut back = s.clone();
        back.bias_unit = BiasUnit::Format;
        assert_eq!(commands(&back, Some(&s), float), ["bias [3.0, 0.0, 2.0]"]);
        // The disabled bias has no unit to refuse.
        s.depth_bias_enable = false;
        assert_eq!(s.validate(caps(), shaders()), Ok(()));
        // A (-24, 0) on a D16: rescaled by 2^-8 with no extension, a plain command.
        let mut d16 = plain();
        d16.depth_bias_enable = true;
        d16.depth_bias = [256f32.to_bits(), 0, 0];
        d16.bias_unit = BiasUnit::Constant { exp: -24, bits: 16 };
        assert_eq!(d16.validate(caps(), shaders()), Ok(()));
        assert_eq!(commands(&d16, None, caps()), ["bias [1.0, 0.0, 0.0]"]);
    }

    /// The shading-rate commands a state records (the size and the two ops), in order.
    fn rates(state: &State, old: Option<&State>, caps: Capabilities) -> Vec<([u32; 2], [i32; 2])> {
        let mut out = Vec::new();
        state.visit(old, caps, |c| {
            if let Command::Extension(ShaderState::FragmentShadingRate(size, ops)) = c {
                out.push((size, [ops[0].as_raw(), ops[1].as_raw()]));
            }
        });
        out
    }

    fn with_rate(fsr: Fsr) -> State {
        State { fsr, ..plain() }
    }

    fn fsr_caps(report: &crate::gpu::offer::Report) -> Capabilities {
        Capabilities { fsr: crate::gpu::offer::FsrCaps::of(report), ..caps() }
    }

    /// covdbz4, the draw's own rate (GE_VRS_RATE) and the HTILE combiner on made-up device reports. A draw that sets no rate records nothing on any
    /// device (the command buffer begins at full rate); a rate is set once and again only when it changes; a size the device does not shade at is
    /// the nearest finer one; a device without the pipeline rate records nothing at all and shades every draw at full rate.
    #[test]
    fn covdbz4_the_draws_rate_is_set_once_per_change_on_every_device() {
        const KEEP: i32 = 0;
        let everything = crate::gpu::offer::Report::everything();
        let on = fsr_caps(&everything);
        let none = with_rate(Fsr::default());
        // Must change nothing: the default rate, first draw or later, on a device that has the pipeline rate and on one that does not.
        assert!(rates(&none, None, on).is_empty());
        assert!(rates(&none, Some(&none), on).is_empty());
        assert!(rates(&none, None, caps()).is_empty());
        // 2x2 is set at its first draw and not again; back to full rate is a command, as the draw before it was not full.
        let two = with_rate(Fsr { log2: [1, 1], ..Fsr::default() });
        assert_eq!(rates(&two, None, on), [([2, 2], [KEEP, KEEP])]);
        assert!(rates(&two, Some(&two), on).is_empty());
        assert_eq!(rates(&none, Some(&two), on), [([1, 1], [KEEP, KEEP])]);
        // Every code of both fields on the device that offers every size to 4: the size the game's code names (1 << code, 8 held at 4).
        for x in 0..4u8 {
            for y in 0..4u8 {
                let s = with_rate(Fsr { log2: [x, y], ..Fsr::default() });
                let asked = [1u32 << x, 1u32 << y];
                let want = on.fsr.nearest_not_coarser(asked);
                assert!(on.fsr.shades_at(want) && want[0] <= asked[0] && want[1] <= asked[1], "codes {x} {y}: {want:?}");
                if (x, y) == (0, 0) {
                    assert!(rates(&s, None, on).is_empty());
                } else {
                    assert_eq!(rates(&s, None, on), [(want, [KEEP, KEEP])], "rate codes {x} {y}");
                }
            }
        }
        // A device that shades only at 1x1, 1x2, 2x1 and 2x2: 4x4 is the 2x2 (not coarser than asked), 4x1 the 2x1.
        let mut small = crate::gpu::offer::Report::everything();
        small.fragment_shading_rates.retain(|r| r.size[0] <= 2 && r.size[1] <= 2);
        let small = fsr_caps(&small);
        let four = with_rate(Fsr { log2: [2, 2], ..Fsr::default() });
        assert_eq!(rates(&four, None, small), [([2, 2], [KEEP, KEEP])]);
        assert_eq!(rates(&with_rate(Fsr { log2: [2, 0], ..Fsr::default() }), None, small), [([2, 1], [KEEP, KEEP])]);
        // A device that lists 1x1 alone shades full rate whatever is asked.
        let mut one = crate::gpu::offer::Report::everything();
        one.fragment_shading_rates.retain(|r| r.size == [1, 1]);
        assert_eq!(rates(&four, None, fsr_caps(&one)), [([1, 1], [KEEP, KEEP])]);
        // Without the extension in the report: nothing recorded (and the draw is counted as shaded at full rate).
        let mut absent = crate::gpu::offer::Report::everything();
        absent.extensions.remove("VK_KHR_fragment_shading_rate");
        assert!(rates(&four, None, fsr_caps(&absent)).is_empty());
        // The attachment is not offered, the pipeline rate is: the pass's attachment is not built, the HTILE combiner leaves the draw's rate whole.
        let mut no_att = crate::gpu::offer::Report::everything();
        no_att.features.attachment_fragment_shading_rate = false;
        let htile_max = with_rate(Fsr { log2: [1, 1], op: 3, htile: true });
        assert_eq!(rates(&htile_max, None, fsr_caps(&no_att)), [([1, 1], [KEEP, KEEP])]);
    }

    /// covdbz4, the HTILE rate combiner: the Vulkan op of the attachment stage is the register's value, the draw's own rate is the pipeline size; a
    /// draw with no HTILE rate has H = 1x1, folded into the size (MIN and REPLACE give 1x1, MAX and KEEP the draw's own rate, MUL the draw's rate).
    #[test]
    fn covdbz4_every_htile_combiner_with_and_without_a_rate() {
        let on = fsr_caps(&crate::gpu::offer::Report::everything());
        for op in 0..=4u8 {
            for (x, y) in [(0u8, 0u8), (1, 0), (0, 1), (1, 1), (2, 2)] {
                let a = [1u32 << x, 1u32 << y];
                // With an HTILE rate on a device that holds the attachment: the op is Vulkan's op of that value, the size the draw's.
                let s = with_rate(Fsr { log2: [x, y], op, htile: true });
                let got = rates(&s, None, on);
                if op == 0 && (x, y) == (0, 0) {
                    // (The draw decode never sets `htile` with the combiner at KEEP: `shading_rate::fsr_of`.)
                    assert_eq!(got, [([1, 1], [0, 0])]);
                } else {
                    assert_eq!(got, [(a, [0, i32::from(op)])], "op {op} A {a:?} with an HTILE rate");
                }
                // Without: the fold of the op with 1x1, ops KEEP.
                let s = with_rate(Fsr { log2: [x, y], op, htile: false });
                let folded = match op {
                    1 | 2 => [1, 1],
                    _ => a,
                };
                let got = rates(&s, None, on);
                if folded == [1, 1] {
                    assert!(got.is_empty() || got == [([1, 1], [0, 0])]);
                } else {
                    assert_eq!(got, [(folded, [0, 0])], "op {op} A {a:?} without an HTILE rate");
                }
            }
        }
        // Combiner values above 1 need the device's non-trivial ops; a device without them gets the draw at full rate.
        let mut trivial = crate::gpu::offer::Report::everything();
        trivial.limits.fsr.non_trivial_combiner_ops = false;
        let s = with_rate(Fsr { log2: [1, 1], op: 2, htile: true });
        assert_eq!(rates(&s, None, fsr_caps(&trivial)), [([1, 1], [0, 0])]);
        let s = with_rate(Fsr { log2: [1, 1], op: 1, htile: true });
        assert_eq!(rates(&s, None, fsr_caps(&trivial)), [([2, 2], [0, 1])]);
    }

    /// covdbz4, a piece of a draw over a partially resident depth surface: the scissors are cut to the piece (every viewport's), an empty cut is a scissor
    /// of no pixel, and the passing planes' tests are forced to pass with their writes off; a piece that forces nothing changes nothing else.
    #[test]
    fn covdbz4_a_piece_cuts_every_scissor_and_forces_the_tests_that_pass() {
        let rect = |x, y, w, h| vk::Rect2D { offset: vk::Offset2D { x, y }, extent: vk::Extent2D { width: w, height: h } };
        let face = StencilFace { ops: (vk::StencilOp::KEEP, vk::StencilOp::REPLACE, vk::StencilOp::KEEP, vk::CompareOp::LESS), compare_mask: 0xFF, write_mask: 0xFF, reference: 7 };
        let mut s = plain();
        s.scissor = rect(10, 20, 100, 50);
        s.extra = vec![(Viewport::default(), rect(0, 0, 30, 30)), (Viewport::default(), rect(200, 200, 5, 5))];
        s.depth_test = true;
        s.depth_write = true;
        s.depth_compare = vk::CompareOp::LESS;
        s.stencil_test = true;
        s.stencil = [face; 2];
        // The piece [40, 30, 90, 60): inside viewport 0's scissor wholly on x, cut on y (the scissor ends at 70, the piece at 60); viewport 1's has no pixel there, viewport 2's is outside.
        let cut = s.cut_to([40, 30, 90, 60]);
        assert_eq!(cut.scissor, rect(40, 30, 50, 30));
        assert_eq!((cut.extra[0].1.extent.width, cut.extra[0].1.extent.height), (0, 0));
        assert_eq!((cut.extra[1].1.extent.width, cut.extra[1].1.extent.height), (0, 0));
        assert!(!cut.scissors_empty() && cut.scissor_bounds() == (40, 30, 90, 60));
        assert!(s.cut_to([0, 0, 0, 0]).scissors_empty());
        // The whole-surface piece leaves the scissors as they are.
        assert_eq!(s.cut_to([0, 0, 1 << 20, 1 << 20]).scissor, s.scissor);
        // Everything else is untouched by a cut.
        let mut same = cut.clone();
        same.scissor = s.scissor;
        same.extra = s.extra.clone();
        assert_eq!(same, s);
        // Forcing: depth only, stencil only, both, neither.
        let z = s.forced_pass(true, false);
        assert_eq!((z.depth_compare, z.depth_write, z.stencil), (vk::CompareOp::ALWAYS, false, s.stencil));
        let st = s.forced_pass(false, true);
        assert_eq!((st.depth_compare, st.depth_write), (vk::CompareOp::LESS, true));
        for f in &st.stencil {
            assert_eq!((f.ops.3, f.write_mask, f.ops.0, f.ops.1, f.reference), (vk::CompareOp::ALWAYS, 0, vk::StencilOp::KEEP, vk::StencilOp::REPLACE, 7));
        }
        let both = s.forced_pass(true, true);
        assert_eq!((both.depth_compare, both.depth_write, both.stencil), (vk::CompareOp::ALWAYS, false, st.stencil));
        assert_eq!(s.forced_pass(false, false), s);
        // A forced piece is another state than the draw (the state diff then records the compare op and the write enable).
        assert_ne!(both, s);
        // Keeping (covdbz5): the compare stays, only the writes go: depth only, stencil only, both, neither.
        let kz = s.kept(true, false);
        assert_eq!((kz.depth_compare, kz.depth_write, kz.stencil), (vk::CompareOp::LESS, false, s.stencil));
        let ks = s.kept(false, true);
        assert_eq!((ks.depth_compare, ks.depth_write), (vk::CompareOp::LESS, true));
        for f in &ks.stencil {
            assert_eq!((f.ops.3, f.write_mask, f.ops.1, f.compare_mask, f.reference), (vk::CompareOp::LESS, 0, vk::StencilOp::REPLACE, 0xFF, 7));
        }
        let kb = s.kept(true, true);
        assert_eq!((kb.depth_compare, kb.depth_write, kb.stencil), (vk::CompareOp::LESS, false, ks.stencil));
        assert_eq!(s.kept(false, false), s);
        // Mirroring (covdbz5): the viewport's depth range, every extra viewport's too, the compare op and the write.
        let mut m = s.clone();
        m.viewport = Viewport::from(vk::Viewport { x: 0.0, y: 0.0, width: 10.0, height: 10.0, min_depth: 0.25, max_depth: 1.0 });
        m.extra = vec![(Viewport::from(vk::Viewport { x: 0.0, y: 0.0, width: 5.0, height: 5.0, min_depth: 0.0, max_depth: 0.5 }), rect(0, 0, 5, 5))];
        for (op, want) in [(vk::CompareOp::LESS, vk::CompareOp::GREATER), (vk::CompareOp::GREATER_OR_EQUAL, vk::CompareOp::LESS_OR_EQUAL), (vk::CompareOp::EQUAL, vk::CompareOp::EQUAL),
            (vk::CompareOp::NOT_EQUAL, vk::CompareOp::NOT_EQUAL), (vk::CompareOp::GREATER, vk::CompareOp::LESS), (vk::CompareOp::LESS_OR_EQUAL, vk::CompareOp::GREATER_OR_EQUAL)] {
            m.depth_compare = op;
            let mirrored = m.mirrored_depth();
            assert_eq!((mirrored.depth_compare, mirrored.depth_write, mirrored.depth_test), (want, false, true), "{op:?}");
            let (v, e) = (vk::Viewport::from(mirrored.viewport), vk::Viewport::from(mirrored.extra[0].0));
            assert_eq!((v.min_depth, v.max_depth, e.min_depth, e.max_depth), (0.75, 0.0, 1.0, 0.5));
            assert_eq!((v.x, v.width, e.width, mirrored.scissor, mirrored.stencil), (0.0, 10.0, 5.0, m.scissor, m.stencil));
            // Mirroring twice is the draw's compare and range again (the write stays off).
            let twice = mirrored.mirrored_depth();
            assert_eq!((twice.depth_compare, twice.viewport, twice.extra[0].0), (op, m.viewport, m.extra[0].0));
        }
        // Constant faces: front true and back false, back true and front false; the face ops and masks other than compare and write mask stay.
        let fc = s.faces_const(true, false);
        assert_eq!((fc.stencil[0].ops.3, fc.stencil[1].ops.3, fc.stencil[0].write_mask, fc.stencil[1].write_mask), (vk::CompareOp::ALWAYS, vk::CompareOp::NEVER, 0, 0));
        assert_eq!((fc.stencil[1].ops.1, fc.stencil[1].compare_mask, fc.stencil[0].reference, fc.depth_compare), (vk::StencilOp::REPLACE, 0xFF, 7, vk::CompareOp::LESS));
        let fc = s.faces_const(false, true);
        assert_eq!((fc.stencil[0].ops.3, fc.stencil[1].ops.3), (vk::CompareOp::NEVER, vk::CompareOp::ALWAYS));
        // One plane kept and the other forced is one piece's state, in either order.
        assert_eq!(s.forced_pass(true, false).kept(false, true), s.kept(false, true).forced_pass(true, false));
    }
}
