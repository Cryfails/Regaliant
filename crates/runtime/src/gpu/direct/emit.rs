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

/// Full graphics state for the enabled device features. Empty vertex input
/// describes shader pulling. Colors include interior holes in the rendering
/// instance, and float fields use f32::to_bits.
#[derive(Clone, Debug, PartialEq, Eq)]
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
            viewport: Viewport(viewport), scissor, extra: Vec::new(), topology,
            primitive_restart: raster.restart, rasterizer_discard: emission.discard,
            polygon_mode: emission.polygon, cull: raster.cull, front: raster.front,
            line_width: emission.line_width, depth_bias_enable: raster.bias_on, depth_bias: raster.bias.unwrap_or([0; 3]),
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

    /// Whether no scissor of the draw has a pixel: viewport 0's and every other viewport's are empty (the draw draws nothing).
    pub(in crate::gpu) fn scissors_empty(&self) -> bool {
        let empty = |r: &vk::Rect2D| r.extent.width == 0 || r.extent.height == 0;
        empty(&self.scissor) && self.extra.iter().all(|e| empty(&e.1))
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
        // Valid usage of vkCmdSetViewport and vkCmdSetDepthBounds: the depth ranges are within [0, 1] unless
        // VK_EXT_depth_range_unrestricted is enabled.
        let unit = |v: f32| (0.0..=1.0).contains(&v);
        let fits = |offset: i32, size: u32| offset >= 0 && i64::from(offset) + i64::from(size) <= i64::from(i32::MAX);
        // Each viewport with its scissor: the draw's own, then the others of a draw that writes a viewport index.
        for (viewport, scissor) in std::iter::once((&self.viewport, &self.scissor)).chain(self.extra.iter().map(|(v, s)| (v, s))) {
            let vp = viewport.0.map(f32::from_bits);
            if !vp.iter().all(|v| v.is_finite()) || vp[2] <= 0.0 || vp[3] == 0.0 {
                return Err("dynamic.state.viewport");
            }
            if !caps.depth_range_unrestricted && (!unit(vp[4]) || !unit(vp[5])) {
                return Err("dynamic.state.viewport");
            }
            if !fits(scissor.offset.x, scissor.extent.width) || !fits(scissor.offset.y, scissor.extent.height) {
                return Err("dynamic.state.scissor");
            }
        }
        if !caps.depth_range_unrestricted {
            if self.depth_bounds_test && !self.depth_bounds.iter().all(|&b| unit(f32::from_bits(b))) {
                return Err("dynamic.state.depth_bounds");
            }
            if self.clamp_range.is_some_and(|r| !r.iter().all(|&b| unit(f32::from_bits(b)))) {
                return Err("dynamic.state.depth_clamp_range");
            }
        }
        let line_width = f32::from_bits(self.line_width);
        if !line_width.is_finite() || line_width <= 0.0 {
            return Err("dynamic.state.raster.line_width");
        }
        let bias = self.depth_bias.map(f32::from_bits);
        if !bias.iter().all(|v| v.is_finite()) || (!caps.depth_bias_clamp && bias[1] != 0.0) {
            return Err("dynamic.state.raster.depth_bias");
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
        change!(depth_bias => C::DepthBias(self.depth_bias));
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
