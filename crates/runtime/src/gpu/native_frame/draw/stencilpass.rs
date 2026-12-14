//! The stencil export of a pixel program on a device without VK_EXT_shader_stencil_export, recorded as the passes of the plan
//! (`targets::stencil_export_plan`, L13a; unit N22-PS4).
//!
//! The pixel module the store holds on such a device has no stencil export (`Spec::stencil_dropped`). A draw whose stencil state reads the exported
//! value (a compare against it, or a REPLACE that stores it) is recorded as the plan says:
//!
//! * `StencilBitPlan`: the clearing pass and one pass for each bit of the write mask, each the draw's geometry, scissor and depth test with the depth write
//!   off and every colour write mask empty, the stencil operations REPLACE where the plan stores the exported value (KEEP elsewhere), the reference and
//!   write mask the pass names, and the pass's pixel module (`FormKey::with_stencil_pass`, kind `STENCIL_PASS`: it discards the fragments whose exported bit
//!   is clear). Then the draw itself with the module that has no export, its operations at the stores KEEP and everything else as the game has it.
//! * `StencilClassPlan`: the draw itself once for each class of exported values, with the stencil reference set to the class value on both faces and the
//!   module that discards the fragments outside the class.
//!
//! The order (`StencilOrder`): `PerDraw` runs every pass over the whole draw, `PerPrimitive` runs the passes primitive group after primitive group (exact for
//! every draw). The recorder splits a draw by primitive group where it can: a direct or indexed list draw of one instance (points, lines, triangles,
//! rectangles, the adjacency lists), the group's own vertices (`DrawCall::Direct`, for an indexed draw the index buffer bound to the group's own range). A
//! draw it cannot split (a strip, a fan, a loop, a patch list, a GPU-written count, a rewritten index range, more than one instance: the hardware's
//! instance order is instance first, and a Vulkan draw of one instance with a first instance of its own changes `InstanceIndex` minus `BaseInstance`) is
//! recorded per draw and counted: `stencil_pass_order_per_draw` (the order is inexact only where two fragments of different groups meet at a pixel and the
//! plan did not prove them uniform). A split draw whose calls would pass `MAX_CALLS` is recorded per draw too (`stencil_pass_calls_over_budget`).
//!
//! Stops (each a named refusal, nothing drawn): `stencil_pass_what_if_unmodeled` (the table probes bind their own shaders and know no pass), `stencil_pass_geometry_set`
//! (a tessellation chunk or a geometry set: the pass modules of those routes are not built), `stencil_pass_stage_writes_memory` (a stage whose program writes
//! memory runs once for each pass: no Vulkan draw runs the stores once and the export for every class), `stencil_pass_layout_differs` (a pass module the
//! store made with another layout).
//!
//! Cost: nothing for a draw that does not export a stencil value into a state that reads it. For one that does: `StencilExportPlan::draws_per_unit` draws
//! for each unit (the draw, or each primitive group), one `set_state` and one shader bind for each.

use super::*;
use crate::gpu::native_frame::targets::{StencilBitPass, StencilClassPass, StencilExportPlan, StencilExportShape, StencilOrder};

/// Stop names.
pub(super) mod name {
    pub const WHAT_IF: &str = "stencil_pass_what_if_unmodeled";
    pub const GEOMETRY_SET: &str = "stencil_pass_geometry_set";
    pub const STAGE_WRITES: &str = "stencil_pass_stage_writes_memory";
    pub const LAYOUT_DIFFERS: &str = "stencil_pass_layout_differs";
    /// Counted holes (the draw is recorded, per draw).
    pub const ORDER_PER_DRAW: &str = "stencil_pass_order_per_draw";
    pub const CALLS_OVER_BUDGET: &str = "stencil_pass_calls_over_budget";
}

/// The most Vulkan draws one stencil plan makes of a draw that is split by primitive group (`draws_per_unit` times the groups). Past it the draw is recorded
/// per draw, counted (`name::CALLS_OVER_BUDGET`): a cost bound, not a rule of the console.
pub(super) const MAX_CALLS: u64 = 1 << 18;

/// How a draw is split by primitive group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unit {
    /// The vertices (or indices) of one group.
    pub size: u32,
    /// The complete groups of the draw (a trailing incomplete group is dropped by the hardware).
    pub groups: u32,
}

/// What `draw_checked` records for a draw with a stencil plan.
pub(super) struct Run {
    /// A `Bits` or `Classes` plan (never `Single`).
    pub plan: StencilExportPlan,
    /// The pass modules, as `StencilBitPlan::passes` or `StencilClassPlan::passes` list the passes (a pass with no pass module is the draw's own program).
    pub forms: Vec<Arc<GraphicsProgram>>,
    /// Set when the order is per primitive group and the draw can be split.
    pub unit: Option<Unit>,
    /// Set when the plan asks for the per-primitive order and the draw is recorded per draw: the counted hole.
    pub hole: Option<&'static str>,
}

/// The vertices of one primitive group of a list topology (a rectangle list is three vertices a rectangle), None for a topology the recorder does not split.
pub(super) fn group_size(topology: vk::PrimitiveTopology, rect_list: bool) -> Option<u32> {
    if rect_list {
        return Some(3);
    }
    match topology {
        vk::PrimitiveTopology::POINT_LIST => Some(1),
        vk::PrimitiveTopology::LINE_LIST => Some(2),
        vk::PrimitiveTopology::TRIANGLE_LIST => Some(3),
        vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY => Some(4),
        vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY => Some(6),
        _ => None,
    }
}

/// The primitive groups of a draw as `StencilExportShape::primitive_groups` counts them: the primitives of every instance (fragments of two instances meet at a
/// pixel like those of two primitives). `u32::MAX` for a count not known at record time (`vertices` None: a GPU-written count, a rewritten index range) or a
/// topology whose primitives share vertices and are not counted here.
pub(super) fn primitive_groups(topology: vk::PrimitiveTopology, rect_list: bool, vertices: Option<u32>, instances: u32) -> u32 {
    let Some(v) = vertices else { return u32::MAX };
    let per_instance = match (group_size(topology, rect_list), topology) {
        (Some(size), _) => v / size,
        (None, vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::TRIANGLE_FAN) => v.saturating_sub(2),
        (None, vk::PrimitiveTopology::LINE_STRIP) => v.saturating_sub(1),
        _ => return u32::MAX,
    };
    per_instance.saturating_mul(instances)
}

/// The shape of a draw for the plan's order.
pub(super) fn shape_of(topology: vk::PrimitiveTopology, rect_list: bool, vertices: Option<u32>, instances: u32, value_uniform: bool) -> StencilExportShape {
    StencilExportShape { primitive_groups: primitive_groups(topology, rect_list, vertices, instances), value_uniform }
}

/// How a draw is split by primitive group, or the counted hole's name where it is not.
pub(super) fn split_unit(topology: vk::PrimitiveTopology, rect_list: bool, vertices: Option<u32>, instances: u32, draws_per_unit: u64) -> Result<Unit, &'static str> {
    let (Some(v), Some(size)) = (vertices, group_size(topology, rect_list)) else { return Err(name::ORDER_PER_DRAW) };
    if instances != 1 {
        return Err(name::ORDER_PER_DRAW);
    }
    let groups = v / size;
    if u64::from(groups) * draws_per_unit > MAX_CALLS {
        return Err(name::CALLS_OVER_BUDGET);
    }
    Ok(Unit { size, groups })
}

/// The bytes of one index of a type.
fn index_bytes(ty: vk::IndexType) -> u64 {
    match ty {
        vk::IndexType::UINT16 => 2,
        vk::IndexType::UINT32 => 4,
        _ => 1,
    }
}

/// The state of a bit pass: the game's state with the depth write off and every colour write mask empty, the stencil operations REPLACE where the plan
/// stores the exported value and KEEP elsewhere (the pass runs the compare as the game has it: NEVER or ALWAYS, which read no reference), the reference and
/// the write masks the pass names (both faces).
pub(super) fn bit_pass_state(game: &EmitState, pass: &StencilBitPass, stores: &[[bool; 3]; 2]) -> EmitState {
    let mut state = game.clone();
    state.depth_write = false;
    for slot in &mut state.colors {
        slot.write_mask = vk::ColorComponentFlags::empty();
    }
    for face in 0..2 {
        let op = |event: usize| if stores[face][event] { vk::StencilOp::REPLACE } else { vk::StencilOp::KEEP };
        let compare = state.stencil[face].ops.3;
        state.stencil[face].ops = (op(0), op(1), op(2), compare);
        state.stencil[face].reference = u32::from(pass.reference);
        state.stencil[face].write_mask = u32::from(pass.write_masks[face]);
    }
    state
}

/// The state of the draw itself after the bit passes: the game's state with the operations that store the exported value KEEP (the passes stored it).
pub(super) fn bit_final_state(game: &EmitState, stores: &[[bool; 3]; 2]) -> EmitState {
    let mut state = game.clone();
    for face in 0..2 {
        let (fail, pass, depth_fail, compare) = state.stencil[face].ops;
        let keep = |event: usize, op: vk::StencilOp| if stores[face][event] { vk::StencilOp::KEEP } else { op };
        state.stencil[face].ops = (keep(0, fail), keep(1, pass), keep(2, depth_fail), compare);
    }
    state
}

/// The state of a class pass: the game's whole state with the stencil reference of both faces the class value (the compare reads it, a REPLACE of the exported
/// value stores it).
pub(super) fn class_pass_state(game: &EmitState, pass: &StencilClassPass) -> EmitState {
    let mut state = game.clone();
    for face in &mut state.stencil {
        face.reference = u32::from(pass.reference());
    }
    state
}

/// One draw of the plan for one unit.
pub(super) struct Step {
    pub state: EmitState,
    /// The pass module (index into `Run::forms`), None for the draw's own program.
    pub form: Option<usize>,
    /// The step is the draw itself: the overlay trace sees it (a pass draws no colour).
    pub trace: bool,
}

/// The steps of a plan for a draw whose game state is `game`, in order.
pub(super) fn steps(plan: &StencilExportPlan, game: &EmitState) -> Vec<Step> {
    match plan {
        StencilExportPlan::Single(_) => vec![Step { state: game.clone(), form: None, trace: true }],
        StencilExportPlan::Bits(bits) => {
            let mut out: Vec<Step> = bits.passes().iter().enumerate()
                .map(|(i, pass)| Step { state: bit_pass_state(game, pass, &bits.stores), form: Some(i), trace: false })
                .collect();
            out.push(Step { state: bit_final_state(game, &bits.stores), form: None, trace: true });
            out
        }
        StencilExportPlan::Classes(classes) => {
            let passes = classes.passes();
            let last = passes.len().saturating_sub(1);
            passes.iter().enumerate().map(|(i, pass)| Step { state: class_pass_state(game, pass), form: Some(i), trace: i == last }).collect()
        }
    }
}

/// Whether a pass module can be recorded where the draw's own program is (the same layouts and the same way of binding).
pub(super) fn same_layout(a: &GraphicsProgram, b: &GraphicsProgram) -> bool {
    a.pipeline_layout == b.pipeline_layout && a.set_layout == b.set_layout && a.bindless == b.bindless && a.push == b.push
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawLane<C, P, W> {
    /// The plan a draw is recorded by, with the pass modules built (a pass module still being built is `form_pending`, as for every second form), or None for a
    /// draw that needs none: no pixel program that exports a stencil value, a device that has the export, a state that reads nothing of it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stencil_run<const OBSERVE: bool, const WHAT_IF: bool>(&self, cx: &Ctx<'_>, pair: &StagePair, stored: &Arc<GraphicsProgram>, key: &GraphicsKey,
        tgt: &Targets, facts: &DsFacts, state: &EmitState, sel: ColorSelect, at: &At, regs: &Regs, c: &CommandCtx<'_>, issue: &Issue, tess: bool,
        mut shadow: Option<&mut DrawVisit<'_>>,
    ) -> Result<Option<Run>, &'static str> {
        let modes = crate::gpu::offer_modes::current();
        let (Some(p), Some(d)) = (pair.pixel.as_ref(), tgt.depth.as_ref()) else { return Ok(None) };
        if pair.copy || !p.writes_stencil || modes.stencil_export || state.rasterizer_discard {
            return Ok(None);
        }
        let plan = targets::stencil_export_plan(regs, modes, facts, d.has_depth, d.has_stencil)?;
        let forms_wanted: Vec<rdna::translate::PaForm> = match &plan {
            StencilExportPlan::Single(_) => return Ok(None),
            StencilExportPlan::Bits(bits) => bits.passes().iter().map(StencilBitPass::pa_form).collect(),
            StencilExportPlan::Classes(classes) => classes.passes().iter().map(StencilClassPass::pa_form).collect(),
        };
        if WHAT_IF {
            return Err(name::WHAT_IF);
        }
        if tess || pair.vertex.mesh.is_some() {
            return Err(name::GEOMETRY_SET);
        }
        if pair.vertex.writes_memory == Some(true) || p.writes_memory == Some(true) {
            return Err(name::STAGE_WRITES);
        }
        let mut forms = Vec::with_capacity(forms_wanted.len());
        for pass in forms_wanted {
            let formed = self.second_form::<OBSERVE>(cx, pair, stored, key, tgt, facts, state, sel, at, regs, shadow.as_deref_mut(), Some(pass))?;
            forms.push(formed.unwrap_or_else(|| Arc::clone(stored)));
        }
        let rect = is_rect_list(regs);
        let vertices = match issue {
            Issue::Auto(v) => Some(*v),
            Issue::Indexed { count, ids: None, rewrite: None, .. } => Some(*count),
            _ => None,
        };
        let shape = shape_of(state.topology, rect, vertices, c.num_instances, p.fetch.stencil_export_uniform());
        let (unit, hole) = if plan.order(shape) == StencilOrder::PerPrimitive {
            match split_unit(state.topology, rect, vertices, c.num_instances, plan.draws_per_unit()) {
                Ok(unit) => (Some(unit), None),
                Err(hole) => (None, Some(hole)),
            }
        } else {
            (None, None)
        };
        Ok(Some(Run { plan, forms, unit, hole }))
    }

    /// Sets the device state to `next` (the state the last draw left is the one it differs from).
    fn stencil_set(&mut self, cb: vk::CommandBuffer, next: &EmitState) {
        let last = self.last.take().map(|(_, state)| state);
        self.dev.set_state(cb, last.as_ref(), next);
        self.last = Some((cb, next.clone()));
    }

    /// One step's state and shaders.
    fn stencil_step(&mut self, cb: vk::CommandBuffer, step: &Step, run: &Run, program: &GraphicsProgram, pair: &StagePair) {
        self.stencil_set(cb, &step.state);
        let module: &GraphicsProgram = match step.form {
            Some(i) => &run.forms[i],
            None => program,
        };
        self.dev.bind_shaders(cb, module.vertex, pair.bound_pixel(module), module.geometry.unwrap_or_default());
    }

    /// The draw `record_draw` records, or, for a draw with a stencil plan, the plan's passes then the draw (`stencil_run`). `program` is the draw's own program.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_variant<const WHAT_IF: bool>(&mut self, cb: vk::CommandBuffer, c: &CommandCtx<'_>, issue: &Issue, first: u32, mesh: Option<(u32, u32)>,
        indirect_at: Option<(vk::Buffer, u64, u64)>, index: Option<(BufRef, vk::IndexType)>, table: Option<&mut GraphicsTableRecording>,
        visit: Option<&mut DrawVisit<'_>>, packet: At, stencil: Option<(&Run, &GraphicsProgram, &StagePair)>,
    ) {
        match stencil {
            Some((run, program, pair)) if mesh.is_none() => self.record_stencil_plan(cb, c, issue, first, indirect_at, index, packet, run, program, pair),
            _ => self.record_draw::<WHAT_IF>(cb, c, issue, first, mesh, indirect_at, index, table, visit, packet),
        }
    }

    /// The plan's steps for the state the draw just set (`self.last`), for the whole draw or for each primitive group. The device state and the shaders the
    /// last step leaves are the next variant's `old`.
    #[allow(clippy::too_many_arguments)]
    fn record_stencil_plan(&mut self, cb: vk::CommandBuffer, c: &CommandCtx<'_>, issue: &Issue, first: u32, indirect_at: Option<(vk::Buffer, u64, u64)>,
        index: Option<(BufRef, vk::IndexType)>, packet: At, run: &Run, program: &GraphicsProgram, pair: &StagePair,
    ) {
        let game = self.last.as_ref().map(|(_, state)| state.clone()).expect("the draw's state was just set");
        let steps = steps(&run.plan, &game);
        let Some(unit) = run.unit else {
            for step in &steps {
                self.stencil_step(cb, step, run, program, pair);
                // A pass is no draw of the game's: the overlay trace sees the draw itself.
                let held = if step.trace { None } else { self.overlay_trace.take() };
                self.record_draw::<false>(cb, c, issue, first, None, indirect_at, index, None, None, packet);
                if held.is_some() {
                    self.overlay_trace = held;
                }
            }
            return;
        };
        let offset = index_offset_of(c.regs);
        let indexed = matches!(issue, Issue::Indexed { .. });
        if indexed && let Some(g) = self.group.as_mut() {
            g.index = None;
        }
        for group in 0..unit.groups {
            let call = match index.filter(|_| indexed) {
                Some((full, ty)) => {
                    // The group's own indices: the bound range starts at its first.
                    let bytes = index_bytes(ty);
                    let sub = BufRef { buffer: full.buffer, offset: full.offset + u64::from(group) * u64::from(unit.size) * bytes, len: u64::from(unit.size) * bytes };
                    self.dev.bind_index(cb, sub, ty);
                    DrawCall::Direct { indexed: true, vertices: unit.size, instances: 1, first, offset }
                }
                None => DrawCall::Direct { indexed: false, vertices: unit.size, instances: 1, first, offset: offset.wrapping_add((group * unit.size) as i32) },
            };
            for step in &steps {
                self.stencil_step(cb, step, run, program, pair);
                call.record(&mut *self.dev, cb);
                if step.trace && self.overlay_trace.is_some() {
                    let state = self.last.as_ref().map(|(_, state)| state);
                    overlay_trace::draw(self.group.as_ref(), state, packet, cb, call);
                }
            }
        }
        if let Some((full, ty)) = index.filter(|_| indexed) {
            self.dev.bind_index(cb, full, ty);
            if let Some(g) = self.group.as_mut() {
                g.index = Some((full, ty));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::targets::{StencilBitPlan, StencilClassPlan};

    const YES: bool = true;
    const NO: bool = false;

    fn game() -> EmitState {
        let mut state = EmitState::default();
        state.depth_write = true;
        for slot in &mut state.colors {
            slot.write_mask = vk::ColorComponentFlags::RGBA;
        }
        for face in &mut state.stencil {
            face.ops = (vk::StencilOp::REPLACE, vk::StencilOp::INCREMENT_AND_CLAMP, vk::StencilOp::REPLACE, vk::CompareOp::ALWAYS);
            face.compare_mask = 0x0F;
            face.write_mask = 0xF0;
            face.reference = 7;
        }
        state
    }

    fn bits() -> StencilBitPlan {
        StencilBitPlan { write_masks: [0xF0, 0xF0], stores: [[YES, NO, YES], [YES, NO, YES]], exact_when_uniform: false }
    }

    /// Group sizes: every list topology its own, a rectangle list three, every strip, fan, loop and patch none.
    #[test]
    fn n22ps4_group_size_of_each_topology() {
        use vk::PrimitiveTopology as T;
        assert_eq!(group_size(T::POINT_LIST, false), Some(1));
        assert_eq!(group_size(T::LINE_LIST, false), Some(2));
        assert_eq!(group_size(T::TRIANGLE_LIST, false), Some(3));
        assert_eq!(group_size(T::LINE_LIST_WITH_ADJACENCY, false), Some(4));
        assert_eq!(group_size(T::TRIANGLE_LIST_WITH_ADJACENCY, false), Some(6));
        assert_eq!(group_size(T::TRIANGLE_LIST, true), Some(3));
        for none in [T::LINE_STRIP, T::TRIANGLE_STRIP, T::TRIANGLE_FAN, T::PATCH_LIST, T::LINE_STRIP_WITH_ADJACENCY, T::TRIANGLE_STRIP_WITH_ADJACENCY] {
            assert_eq!(group_size(none, false), None, "{none:?}");
        }
    }

    /// The groups of a draw: complete groups of every instance; a strip's overlapping primitives; unknown counts and unlisted topologies are `u32::MAX`; a draw of
    /// one primitive is one group (the per-draw order is then exact).
    #[test]
    fn n22ps4_primitive_groups_of_a_draw() {
        use vk::PrimitiveTopology as T;
        assert_eq!(primitive_groups(T::TRIANGLE_LIST, false, Some(9), 1), 3);
        assert_eq!(primitive_groups(T::TRIANGLE_LIST, false, Some(10), 1), 3);
        assert_eq!(primitive_groups(T::TRIANGLE_LIST, false, Some(3), 1), 1);
        assert_eq!(primitive_groups(T::TRIANGLE_LIST, false, Some(3), 2), 2);
        assert_eq!(primitive_groups(T::TRIANGLE_LIST, false, Some(3), 0), 0);
        assert_eq!(primitive_groups(T::TRIANGLE_LIST, true, Some(3), 1), 1);
        assert_eq!(primitive_groups(T::TRIANGLE_STRIP, false, Some(5), 1), 3);
        assert_eq!(primitive_groups(T::TRIANGLE_FAN, false, Some(2), 1), 0);
        assert_eq!(primitive_groups(T::LINE_STRIP, false, Some(4), 1), 3);
        assert_eq!(primitive_groups(T::PATCH_LIST, false, Some(4), 1), u32::MAX);
        assert_eq!(primitive_groups(T::TRIANGLE_LIST, false, None, 1), u32::MAX);
        assert_eq!(primitive_groups(T::POINT_LIST, false, Some(u32::MAX), u32::MAX), u32::MAX);
    }

    /// Splitting: a list draw of one instance is split in its groups; every other draw is the counted hole by its name; the call budget is a counted hole too.
    #[test]
    fn n22ps4_split_unit_or_its_named_hole() {
        use vk::PrimitiveTopology as T;
        assert_eq!(split_unit(T::TRIANGLE_LIST, false, Some(9), 1, 3), Ok(Unit { size: 3, groups: 3 }));
        assert_eq!(split_unit(T::TRIANGLE_LIST, false, Some(10), 1, 3), Ok(Unit { size: 3, groups: 3 }));
        assert_eq!(split_unit(T::LINE_LIST, false, Some(0), 1, 3), Ok(Unit { size: 2, groups: 0 }));
        assert_eq!(split_unit(T::TRIANGLE_STRIP, false, Some(9), 1, 3), Err(name::ORDER_PER_DRAW));
        assert_eq!(split_unit(T::TRIANGLE_LIST, false, None, 1, 3), Err(name::ORDER_PER_DRAW));
        assert_eq!(split_unit(T::TRIANGLE_LIST, false, Some(9), 2, 3), Err(name::ORDER_PER_DRAW));
        let groups = (MAX_CALLS / 3) as u32;
        assert_eq!(split_unit(T::POINT_LIST, false, Some(groups), 1, 3).map(|u| u.groups), Ok(groups));
        assert_eq!(split_unit(T::POINT_LIST, false, Some(groups + 1), 1, 3), Err(name::CALLS_OVER_BUDGET));
    }

    /// A bit pass: depth write off, every colour mask empty, REPLACE exactly at the stores, the pass's reference and its write mask for each face; the compare,
    /// the compare mask and everything else are the game's.
    #[test]
    fn n22ps4_bit_pass_state_has_no_depth_or_colour_and_stores_by_the_plan() {
        let plan = bits();
        let passes = plan.passes();
        assert_eq!(passes.len(), 5);
        let g = game();
        for (i, pass) in passes.iter().enumerate() {
            let s = bit_pass_state(&g, pass, &plan.stores);
            assert!(!s.depth_write, "pass {i}");
            assert!(s.colors.iter().all(|slot| slot.write_mask.is_empty()), "pass {i}");
            for face in 0..2 {
                assert_eq!(s.stencil[face].ops, (vk::StencilOp::REPLACE, vk::StencilOp::KEEP, vk::StencilOp::REPLACE, vk::CompareOp::ALWAYS), "pass {i} face {face}");
                assert_eq!(s.stencil[face].reference, u32::from(pass.reference), "pass {i}");
                assert_eq!(s.stencil[face].write_mask, u32::from(pass.write_masks[face]), "pass {i}");
                assert_eq!(s.stencil[face].compare_mask, 0x0F);
            }
        }
        // The clearing pass stores 0 under the whole write mask; a bit pass stores 0xFF under its bit.
        assert_eq!((passes[0].reference, passes[0].write_masks), (0, [0xF0, 0xF0]));
        assert_eq!((passes[1].reference, passes[1].write_masks), (0xFF, [0x10, 0x10]));
        assert_eq!((passes[4].reference, passes[4].write_masks), (0xFF, [0x80, 0x80]));
    }

    /// The draw after the bit passes: the stores KEEP, every other operation, the depth write, the colour masks, the references and the masks the game's.
    #[test]
    fn n22ps4_bit_final_state_keeps_the_stores_only() {
        let plan = bits();
        let g = game();
        let s = bit_final_state(&g, &plan.stores);
        for face in 0..2 {
            assert_eq!(s.stencil[face].ops, (vk::StencilOp::KEEP, vk::StencilOp::INCREMENT_AND_CLAMP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS));
            assert_eq!((s.stencil[face].reference, s.stencil[face].write_mask, s.stencil[face].compare_mask), (7, 0xF0, 0x0F));
        }
        assert!(s.depth_write);
        assert!(s.colors.iter().all(|slot| slot.write_mask == vk::ColorComponentFlags::RGBA));
        // A plan with no store changes nothing.
        let none = [[NO; 3]; 2];
        assert_eq!(bit_final_state(&g, &none), g);
    }

    /// A class pass is the game's state with the reference of both faces the class value and nothing else changed.
    #[test]
    fn n22ps4_class_pass_state_sets_the_reference_only() {
        let g = game();
        for pass in (StencilClassPlan { mask: 0b0101 }).passes() {
            let s = class_pass_state(&g, &pass);
            let mut expected = g.clone();
            for face in &mut expected.stencil {
                face.reference = u32::from(pass.value);
            }
            assert_eq!(s, expected, "{pass:?}");
        }
    }

    /// The steps: a bit plan is its passes (no trace) then the draw (trace), a class plan is its passes with the trace on the last; the pass module of a step is the
    /// pass's index, the draw's own program is `None`.
    #[test]
    fn n22ps4_steps_of_each_plan() {
        let g = game();
        let bit = steps(&StencilExportPlan::Bits(bits()), &g);
        assert_eq!(bit.iter().map(|s| (s.form, s.trace)).collect::<Vec<_>>(),
            vec![(Some(0), false), (Some(1), false), (Some(2), false), (Some(3), false), (Some(4), false), (None, true)]);
        let class = steps(&StencilExportPlan::Classes(StencilClassPlan { mask: 0b11 }), &g);
        assert_eq!(class.iter().map(|s| (s.form, s.trace)).collect::<Vec<_>>(), vec![(Some(0), false), (Some(1), false), (Some(2), false), (Some(3), true)]);
        assert_eq!(class.iter().map(|s| s.state.stencil[0].reference).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        // A mask of 0 is one pass of the draw as it is.
        let flat = steps(&StencilExportPlan::Classes(StencilClassPlan { mask: 0 }), &g);
        assert_eq!(flat.len(), 1);
        assert_eq!(flat[0].state, g);
    }

    /// The order the plan asks for, as the shape gives it: one primitive per draw is per draw; many groups of non-uniform values are per primitive; uniform
    /// values are per draw in the states where that is exact.
    #[test]
    fn n22ps4_shape_gives_the_plan_its_order() {
        use vk::PrimitiveTopology as P;
        let plan = StencilExportPlan::Bits(StencilBitPlan { write_masks: [0xFF, 0xFF], stores: [[NO, YES, NO]; 2], exact_when_uniform: true });
        assert_eq!(plan.order(shape_of(P::TRIANGLE_LIST, false, Some(3), 1, false)), StencilOrder::PerDraw);
        assert_eq!(plan.order(shape_of(P::TRIANGLE_LIST, false, Some(30), 1, false)), StencilOrder::PerPrimitive);
        assert_eq!(plan.order(shape_of(P::TRIANGLE_LIST, false, Some(30), 1, true)), StencilOrder::PerDraw);
        assert_eq!(plan.order(shape_of(P::TRIANGLE_LIST, false, Some(3), 4, false)), StencilOrder::PerPrimitive);
        assert_eq!(plan.order(shape_of(P::TRIANGLE_STRIP, false, None, 1, false)), StencilOrder::PerPrimitive);
    }
}
