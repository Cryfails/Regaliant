//! Dynamic state and stage binding for graphics shader objects.

use super::device::Capabilities;
use super::derive::{DerivedRun, DerivedState, StencilFace};
use super::part::{DsFacts, RasterFacts, Seven};
use super::shaders::GraphicsShaders;
use crate::gpu::vk::defer::{self, ShaderState};
use ash::vk;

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

/// The point size of one pixel in PA_SU_POINT_SIZE's unit (12.4 fixed point of the half size: 8 is a half size of 0.5, a size of 1.0).
pub(crate) const POINT_SIZE_ONE: u16 = 8;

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
    pub point_size: u16,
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
    /// The depth clamp range when it is not the viewport's (PA_SC_VPORT_ZMIN_0 and ZMAX_0 as f32 bits).
    pub clamp_range: Option<[u32; 2]>,
    pub stencil_test: bool,
    /// Front, then back.
    pub stencil: [StencilFace; 2],
    pub samples: vk::SampleCountFlags,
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
    Viewports(Viewport),
    Scissors(vk::Rect2D),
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
            viewport: Viewport(state.viewport), scissor: state.scissor, topology: state.topology,
            primitive_restart: fixed.primitive_restart, rasterizer_discard: fixed.rasterizer_discard,
            polygon_mode: fixed.polygon_mode, cull: run.cull, front: run.front,
            line_width: state.line_width, depth_bias_enable: state.depth_bias_enable, depth_bias: state.depth_bias,
            bias_unit: BiasUnit::Format, point_size: POINT_SIZE_ONE,
            depth_test: state.depth_test, depth_write: state.depth_write, depth_compare: state.depth_compare,
            depth_bounds_test: fixed.depth_bounds_test, depth_bounds: state.depth_bounds,
            depth_clamp: fixed.depth_clamp, depth_clip: fixed.depth_clip, clip_negative_one: false, provoking_last: false, clamp_range: None,
            stencil_test: state.stencil_test, stencil: state.stencil,
            samples: state.samples, sample_mask: fixed.sample_mask,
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
            viewport: Viewport(viewport), scissor, topology,
            primitive_restart: raster.restart, rasterizer_discard: emission.discard,
            polygon_mode: emission.polygon, cull: raster.cull, front: raster.front,
            line_width: emission.line_width, depth_bias_enable: raster.bias_on, depth_bias: raster.bias.unwrap_or([0; 3]),
            bias_unit: BiasUnit::Format, point_size: POINT_SIZE_ONE,
            depth_test: ds.z_test, depth_write: ds.z_write, depth_compare: raster.zop,
            depth_bounds_test: seven.depth_bounds_test, depth_bounds: seven.depth_bounds,
            depth_clamp, depth_clip: seven.depth_clip, clip_negative_one: false, provoking_last: false, clamp_range: None,
            stencil_test: ds.s_test,
            stencil: raster.stencil.map(|face| StencilFace {
                ops: face.ops, compare_mask: face.compare_mask, write_mask: face.write_mask, reference: face.reference,
            }),
            samples: emission.samples, sample_mask: seven.sample_mask,
            alpha_to_coverage: seven.alpha_to_coverage, alpha_to_one: seven.alpha_to_one,
            colors: [BlendSlot::default(); 8], color_count: 0, blend_constants: None,
            logic_enable: seven.logic_enable, logic_op: seven.logic_op,
        }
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
        let vp = self.viewport.0.map(f32::from_bits);
        if !vp.iter().all(|v| v.is_finite()) || vp[2] <= 0.0 || vp[3] == 0.0
        {
            return Err("dynamic.state.viewport");
        }
        // Valid usage of vkCmdSetViewport and vkCmdSetDepthBounds: the depth ranges are within [0, 1] unless
        // VK_EXT_depth_range_unrestricted is enabled.
        let unit = |v: f32| (0.0..=1.0).contains(&v);
        if !caps.depth_range_unrestricted {
            if !unit(vp[4]) || !unit(vp[5]) {
                return Err("dynamic.state.viewport");
            }
            if self.depth_bounds_test && !self.depth_bounds.iter().all(|&b| unit(f32::from_bits(b))) {
                return Err("dynamic.state.depth_bounds");
            }
            if self.clamp_range.is_some_and(|r| !r.iter().all(|&b| unit(f32::from_bits(b)))) {
                return Err("dynamic.state.depth_clamp_range");
            }
        }
        let fits = |offset: i32, size: u32| offset >= 0 && i64::from(offset) + i64::from(size) <= i64::from(i32::MAX);
        if !fits(self.scissor.offset.x, self.scissor.extent.width) || !fits(self.scissor.offset.y, self.scissor.extent.height) {
            return Err("dynamic.state.scissor");
        }
        let line_width = f32::from_bits(self.line_width);
        if !line_width.is_finite() || line_width <= 0.0 {
            return Err("dynamic.state.raster.line_width");
        }
        let bias = self.depth_bias.map(f32::from_bits);
        if !bias.iter().all(|v| v.is_finite()) || (!caps.depth_bias_clamp && bias[1] != 0.0) {
            return Err("dynamic.state.raster.depth_bias");
        }
        // The depth bias's unit, in the form this device has (`BiasUnit::resolve`).
        if self.depth_bias_enable {
            self.bias_unit.resolve(caps, self.depth_bias[0])?;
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
            return Err(RESTART_LIST_UNOFFERED);
        }
        if self.point_size != POINT_SIZE_ONE && !caps.large_points {
            return Err(POINT_SIZE_UNOFFERED);
        }
        if self.samples.as_raw().count_ones() != 1 || self.samples.as_raw() > 64 {
            return Err("sample_count");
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
            return Err("state_feature_disabled");
        }
        if shader.vertex == vk::ShaderEXT::null() || (!caps.geometry_shader && shader.geometry != vk::ShaderEXT::null()) {
            return Err("shader_stage_unavailable");
        }
        Ok(())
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
        change!(viewport => C::Viewports(self.viewport));
        change!(scissor => C::Scissors(self.scissor));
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
        if caps.depth_clamp_control {
            change!(clamp_range => C::Extension(S::DepthClampRange(self.clamp_range)));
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
                Self::Viewports(vp) => defer::viewports_with_count(cb, d, &[vp.into()]),
                Self::Scissors(rect) => defer::scissors_with_count(cb, d, &[rect]),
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
}
