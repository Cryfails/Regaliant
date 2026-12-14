//! Depth and stencil read and overwrite facts for strict replay.
//! Colour pass setup uses the attachment ledger in color_pass.

use crate::gpu::native_frame::regs::Regs;
use crate::gpu::native_frame::targets::{Targets, ctx};
use crate::gpu::native_pass::direct::part::EmitState;
use ash::vk;
use super::{Ctx, Group, ImageUses, Item, StagePair, Surface, Tsharp};
use super::super::issue::seam::Span;

/// A storage destination only needs its old texels if the bound stage
/// reads them. A write-only descriptor still proves no initialization.
pub(super) fn storage_load(read: bool) -> super::super::resource::Coverage {
    use super::super::resource::Coverage;
    if read { Coverage::Whole } else { Coverage::None }
}

/// Both sampled and storage consumers use the requested view's mip origin.
/// A sampled view may reach the whole range. A storage view binds one level.
pub(super) fn image_levels(t: &crate::gpu::desc::Tsharp, uses: Option<super::ImageUses>) -> (u32, u32) {
    use super::super::images::{view_base_level, view_range};
    if let Some(uses) = uses {
        let (lo, hi) = view_range(t);
        uses.reach.levels(lo, hi, t.min_lod)
    } else {
        let level = view_base_level(t);
        (level, level)
    }
}

fn bound_view(surface: Surface, raw: &[u32; 8], sampled: Option<ImageUses>) -> Option<(Surface, Span)> {
    if surface.is_null() {
        return None;
    }
    let (lo, hi) = image_levels(&Tsharp::decode(raw), sampled);
    let (first, count) = super::super::images::texture_layers(raw);
    Some((surface, Span { base: surface.base, lo, hi, first, count }))
}

#[cfg(test)]
#[test]
fn w5_read_names_the_bound_aspect_and_sampled_mips_or_single_storage_mip() {
    use super::super::issue::seam::LevelReach;
    let raw = [0x10e91200, 0xc4700000, 0x010dc1df, 0x91b31fac, 0, 0x00700030, 0x307b0000, 0x0010ea73];
    let surface = Surface { base: 0x10e9120000, image: vk::Image::null(), view: vk::ImageView::null(),
        format: vk::Format::D32_SFLOAT, extent: vk::Extent3D { width: 1920, height: 1080, depth: 1 },
        aspect: vk::ImageAspectFlags::DEPTH, image_aspect: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL };
    let sampled = ImageUses { reach: LevelReach::WHOLE, ..Default::default() };
    assert_eq!(bound_view(surface, &raw, Some(sampled)), Some((surface,
        Span { base: surface.base, lo: 1, hi: 3, first: 0, count: 1 })));
    assert_eq!(bound_view(surface, &raw, None), Some((surface,
        Span { base: surface.base, lo: 1, hi: 1, first: 0, count: 1 })));
}

/// Resolve against this draw's instructions even when it joins an existing
/// pass. Another shader using the same T# may reach different mip levels.
pub(super) fn pin_draw_images(cx: &mut Ctx<'_>, at: super::At, group: &Group, pair: &StagePair,
    vertex: &[Item], pixel: &[Item], rasterizer_discard: bool,
) -> Result<(), &'static str> {
    let mut views = Vec::new();
    let mut push = |view| {
        if let Some(view) = view && !views.contains(&view) {
            views.push(view);
        }
    };
    for (stage, items) in [(Some(&pair.vertex), vertex), (pair.pixel.as_ref().filter(|_| !rasterizer_discard), pixel)] {
        let Some(stage) = stage else { continue };
        for item in items {
            match *item {
                Item::Image { res, .. } if stage.is_read(res) => {
                    let raw = stage.texture(res)?;
                    let uses = stage.image_uses_of(res);
                    let (_, surface) = group.textures.iter().find(|(key, _)| *key == (raw, uses.key_form()))
                        .ok_or(super::refusal::BINDING_MISMATCH)?;
                    push(bound_view(*surface, &raw, Some(uses)));
                }
                Item::ImageTable { res, .. } if stage.is_read(res) => {
                    let uses = stage.image_uses_of(res);
                    for entry in stage.table(res)?.iter().flatten() {
                        // A refused table row stays unbound. The table resolver
                        // cannot turn it into a version for a different entry.
                        if let Some((_, surface)) = group.textures.iter().find(|(key, _)| *key == (entry.raw, uses.key_form())) {
                            push(bound_view(*surface, &entry.raw, Some(uses)));
                        }
                    }
                }
                Item::StorageImage { res, .. } => {
                    // Shader analysis names the destination and whether it is read.
                    // Without a coordinate and control-flow proof, untouched texels
                    // of even a write-only destination must be preserved.
                    let raw = stage.storage_texture(res)?;
                    let (_, surface) = group.storage.iter().find(|(key, _)| *key == (raw, stage.image_uses_of(res).key_form()))
                        .ok_or(super::refusal::BINDING_MISMATCH)?;
                    push(bound_view(*surface, &raw, None));
                }
                _ => {}
            }
        }
    }
    if !rasterizer_discard && pair.copy && let (Some(copy), Some(depth), Some(target)) = (group.copy, group.depth, group.targets.depth) {
        let (first, count) = copy.layers;
        push(Some((Surface { base: copy.base, view: copy.view, aspect: copy.aspect, ..depth },
            Span { base: copy.base, lo: target.mip, hi: target.mip, first, count })));
    }
    if !views.is_empty() {
        let consumer = cx.io.rec.write_claims()?.operation(at, 1)?;
        if cx.unrun.carry() {
            // G487 carry: a region whose history pin answers with a proof name is a reason the draw is tainted (its base, the commands
            // behind it), not a refusal: the draw reads the image as it is in queue order, with no edge to a writer that never ran.
            // Any other name refuses as before. With no error this pins exactly what `pin_image_inputs` pins.
            let mut carried: Vec<(super::GuestRange, &'static str)> = Vec::new();
            super::super::resolve::pin_selected_images_carrying(cx.io.arena, cx.images, consumer,
                views.iter().map(|&(surface, span)| super::super::resolve::ImageInput { surface, span, depth_compare: false, expected: None }),
                None, &mut |region: super::super::resource::Region, why: &'static str| carried.push((region.bytes, why)))?;
            for (bytes, why) in carried {
                let roots = cx.unrun.roots_or_unknown(bytes);
                cx.unrun.taint_note(why, bytes.base, &roots);
            }
        } else {
            super::super::resolve::pin_image_inputs(cx.io.arena, cx.images, consumer, &views)?;
        }
    }
    Ok(())
}

/// Why a draw reads a target's old contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    DepthTest,
    DepthBounds,
    StencilTest,
}

/// What a draw reads of each of its targets' old contents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    pub depth: Option<Why>,
    pub stencil: Option<Why>,
}

impl Reads {
    #[cfg(test)]
    pub fn any(&self) -> bool {
        self.depth.is_some() || self.stencil.is_some()
    }
}

/// The channels (bit 0 red through bit 3 alpha) in the Vulkan colour
/// format. Unknown formats conservatively require the full write mask.
pub fn format_channels(format: vk::Format) -> u8 {
    crate::gpu::native_frame::images::format_table::color(format)
        .map_or(0b1111, |c| (1 << c.channels) - 1)
}

/// Whether a stencil face's result is independent of the old stencil value: the test always passes, every operation
/// writes a value that does not come from the old one, and all eight bits are written.
fn face_overwrites(face: &((vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp), u32, u32, u32)) -> bool {
    let ((fail, pass, depth_fail, compare), _compare_mask, write_mask, _reference) = *face;
    let blind = |op: vk::StencilOp| matches!(op, vk::StencilOp::ZERO | vk::StencilOp::REPLACE);
    compare == vk::CompareOp::ALWAYS && blind(fail) && blind(pass) && blind(depth_fail) && write_mask & 0xFF == 0xFF
}

/// Which depth and stencil planes the fixed-function tests read.
pub fn reads_of(state: &EmitState, tgt: &Targets) -> Reads {
    let mut r = Reads::default();
    if let Some(d) = tgt.depth {
        if d.has_depth {
            r.depth = if state.depth_bounds_test {
                Some(Why::DepthBounds)
            } else if state.depth_test && state.depth_compare != vk::CompareOp::ALWAYS {
                Some(Why::DepthTest)
            } else {
                None
            };
        }
        if d.has_stencil && state.stencil_test && !state.stencil_values().iter().all(face_overwrites) {
            r.stencil = Some(Why::StencilTest);
        }
    }
    r
}

/// The start hole names (the image store's, see `NativeImages::start_holes`) that matter to a read of one plane of a
/// depth surface. The save names the depth plane's contents `target_depth` and the stencil plane's `target_stencil`;
/// the others (`target_htile`, `read_before_write`, an arena gap, a refusal of the detile) are of the surface as a
/// whole, or of metadata that holds both planes.
pub fn plane_names(names: impl IntoIterator<Item = String>, stencil: bool) -> Vec<String> {
    names
        .into_iter()
        .filter(|n| match n.as_str() {
            "target_stencil" => stencil,
            "target_depth" => !stencil,
            _ => true,
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// What the frame's recorded draws overwrote
// ---------------------------------------------------------------------------------------------

/// Depth and stencil planes that can be written independently of their previous value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overwrites {
    pub depth: bool,
    pub stencil: bool,
}

/// Whether a fixed-function test of the draw can discard a pixel the geometry covers: the depth test with a compare
/// other than ALWAYS, the depth bounds test, a stencil compare other than ALWAYS, alpha to coverage, or no rasterization.
/// Such a draw overwrites nothing it can be said to cover.
pub(super) fn can_discard(state: &EmitState, tgt: &Targets) -> bool {
    let (has_depth, has_stencil) = tgt.depth.map_or((false, false), |d| (d.has_depth, d.has_stencil));
    state.rasterizer_discard
        || state.alpha_to_coverage
        || (has_depth && (state.depth_bounds_test || (state.depth_test && state.depth_compare != vk::CompareOp::ALWAYS)))
        || (has_stencil && state.stencil_test && state.stencil_values().iter().any(|f| f.0.3 != vk::CompareOp::ALWAYS))
}

pub fn overwrites_of(state: &EmitState, tgt: &Targets, reads: &Reads) -> Overwrites {
    let mut o = Overwrites::default();
    if can_discard(state, tgt) {
        return o;
    }
    if let Some(d) = tgt.depth {
        o.depth = d.has_depth && state.depth_test && state.depth_write && reads.depth.is_none();
        o.stencil = d.has_stencil && state.stencil_test && reads.stencil.is_none();
    }
    o
}

/// A plane of a surface a draw can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plane {
    Color,
    Depth,
    Stencil,
}

/// A pixel rectangle: x0, y0, x1, y1 (the far edges are outside).
pub type Rect = (i64, i64, i64, i64);

/// The draw's scissor as a rectangle (the bounding box of the scissors of its viewports).
pub fn rect_of(state: &EmitState) -> Rect {
    // (A draw that writes a viewport index has sixteen scissors: the box of them, which a read check covers.)
    state.scissor_bounds()
}

/// Why `viewport_reach` gives no box (census names, never a guess).
pub mod reach_why {
    /// Points, lines, line or point polygon mode, patches and anything else whose fragments Vulkan does not hold inside the viewport.
    pub const PRIMITIVE: &str = "viewport_reach_primitive";
    /// Overestimating conservative rasterization grows a primitive past the viewport edge.
    pub const CONSERVATIVE: &str = "viewport_reach_conservative";
    /// A viewport that is not a finite rectangle.
    pub const VIEWPORT: &str = "viewport_reach_viewport";
}

/// The pixels a viewport rectangle can touch: every pixel that overlaps `[x, x + width] x [y, y + height]` (a negative height is Vulkan's flipped
/// viewport), so a sample anywhere in the pixel, subpixel snapping included, is inside. `None` for a non-finite or absurd viewport.
fn viewport_pixels(v: vk::Viewport) -> Option<Rect> {
    let edge = |a: f32, len: f32| {
        let (lo, hi) = (f64::from(a), f64::from(a) + f64::from(len));
        (lo.is_finite() && hi.is_finite() && lo.abs() < 1e9 && hi.abs() < 1e9).then(|| (lo.min(hi).floor() as i64, lo.max(hi).ceil() as i64))
    };
    let ((x0, x1), (y0, y1)) = (edge(v.x, v.width)?, edge(v.y, v.height)?);
    Some((x0.max(0), y0.max(0), x1, y1))
}

/// The box of pixels the draw's primitives can write, from what the recorded Vulkan draw itself holds: its viewports and scissors (the second value,
/// `inside`, is always true: a bound, not a cover). Vulkan (Primitive Clipping, Controlling the Viewport): a triangle is clipped to the clip volume
/// before the viewport transform, so each of its fragments lies inside its viewport, and the scissor then bounds it; the viewport index of a draw
/// that writes one picks a pair, so the box of all pairs holds it. Points and lines are not held (a point has a size, a wide line a width), nor a
/// polygon mode of either, a patch (its tessellation may output them), nor overestimating conservative rasterization. Pixels outside the box are
/// not written by this draw, so a render area cut to it leaves them as they were, and only its own pixels need old contents
/// (VkRenderingInfo: renderArea is the area "affected by the render pass instance"). Independent of the vertex data: it answers where
/// `coverproof` cannot read the positions. Cost: a few float compares per viewport.
pub fn viewport_reach(state: &EmitState) -> Result<(Rect, bool), &'static str> {
    use vk::PrimitiveTopology as T;
    if state.polygon_mode != vk::PolygonMode::FILL
        || !matches!(state.topology, T::TRIANGLE_LIST | T::TRIANGLE_STRIP | T::TRIANGLE_FAN | T::TRIANGLE_LIST_WITH_ADJACENCY | T::TRIANGLE_STRIP_WITH_ADJACENCY)
    {
        return Err(reach_why::PRIMITIVE);
    }
    if state.pa.conservative == crate::gpu::native_pass::direct::part::Conservative::Over {
        return Err(reach_why::CONSERVATIVE);
    }
    let pair = |viewport: vk::Viewport, scissor: &vk::Rect2D| -> Result<Rect, &'static str> {
        let (vx0, vy0, vx1, vy1) = viewport_pixels(viewport).ok_or(reach_why::VIEWPORT)?;
        let (sx0, sy0) = (i64::from(scissor.offset.x).max(0), i64::from(scissor.offset.y).max(0));
        let (sx1, sy1) = (i64::from(scissor.offset.x) + i64::from(scissor.extent.width), i64::from(scissor.offset.y) + i64::from(scissor.extent.height));
        Ok((vx0.max(sx0), vy0.max(sy0), vx1.min(sx1), vy1.min(sy1)))
    };
    let mut reach: Rect = (0, 0, 0, 0);
    let pairs = std::iter::once((vk::Viewport::from(state.viewport), &state.scissor)).chain(state.extra.iter().map(|(v, s)| (vk::Viewport::from(*v), s)));
    for (viewport, scissor) in pairs {
        let r = pair(viewport, scissor)?;
        if r.2 > r.0 && r.3 > r.1 {
            reach = if reach.2 <= reach.0 || reach.3 <= reach.1 { r } else { (reach.0.min(r.0), reach.1.min(r.1), reach.2.max(r.2), reach.3.max(r.3)) };
        }
    }
    Ok((reach, true))
}

/// Fast negative check for the normal one-viewport draw. If its scissor
/// overlaps the viewport box, leave the precise reach to the load planner.
pub(super) fn viewport_scissor_empty(state: &EmitState) -> bool {
    let v = vk::Viewport::from(state.viewport);
    let s = state.scissor;
    let (x, y) = (f64::from(s.offset.x), f64::from(s.offset.y));
    let (vx, vy) = (f64::from(v.x), f64::from(v.y));
    let (ex, ey) = (vx + f64::from(v.width), vy + f64::from(v.height));
    let main_overlaps = vx.min(ex) < x + f64::from(s.extent.width) && vx.max(ex) > x
        && vy.min(ey) < y + f64::from(s.extent.height) && vy.max(ey) > y;
    !main_overlaps && matches!(viewport_reach(state), Ok(((l, t, r, b), true)) if l >= r || t >= b)
}

#[cfg(test)]
mod viewport_reach_tests {
    use super::*;

    fn draw(viewport: (f32, f32, f32, f32), scissor: (i32, i32, u32, u32)) -> EmitState {
        let mut s = EmitState::default();
        s.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
        s.viewport = vk::Viewport { x: viewport.0, y: viewport.1, width: viewport.2, height: viewport.3, min_depth: 0.0, max_depth: 1.0 }.into();
        s.scissor = vk::Rect2D { offset: vk::Offset2D { x: scissor.0, y: scissor.1 }, extent: vk::Extent2D { width: scissor.2, height: scissor.3 } };
        s
    }

    #[test]
    fn a_triangle_draw_is_held_by_its_viewport_inside_its_scissor() {
        let wide = (0, 0, 1920, 540);
        assert_eq!(viewport_reach(&draw((0.0, 0.0, 534.0, 98.0), wide)), Ok(((0, 0, 534, 98), true)));
        // A fractional edge reaches every pixel it overlaps; a flipped viewport and one hanging off the surface are clipped to the surface.
        assert_eq!(viewport_reach(&draw((10.5, 3.25, 20.25, 4.0), wide)), Ok(((10, 3, 31, 8), true)));
        assert_eq!(viewport_reach(&draw((0.0, 98.0, 534.0, -98.0), wide)), Ok(((0, 0, 534, 98), true)));
        assert_eq!(viewport_reach(&draw((-40.0, -5.0, 100.0, 50.0), wide)), Ok(((0, 0, 60, 45), true)));
        // The scissor bounds it when it is the smaller one.
        assert_eq!(viewport_reach(&draw((0.0, 0.0, 1920.0, 540.0), (16, 8, 100, 50))), Ok(((16, 8, 116, 58), true)));
        // Nothing inside the scissor: an empty box.
        assert_eq!(viewport_reach(&draw((0.0, 0.0, 10.0, 10.0), (20, 20, 5, 5))).map(|(r, _)| r.2 <= r.0), Ok(true));
    }

    #[test]
    fn a_draw_with_a_viewport_index_is_held_by_the_box_of_every_pair() {
        let mut s = draw((0.0, 0.0, 100.0, 100.0), (0, 0, 1920, 540));
        s.extra = vec![(vk::Viewport { x: 300.0, y: 200.0, width: 50.0, height: 40.0, min_depth: 0.0, max_depth: 1.0 }.into(),
            vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1920, height: 540 } })];
        assert_eq!(viewport_reach(&s), Ok(((0, 0, 350, 240), true)));
    }

    #[test]
    fn what_vulkan_does_not_hold_inside_the_viewport_gives_no_box() {
        let wide = (0, 0, 1920, 540);
        for topology in [vk::PrimitiveTopology::POINT_LIST, vk::PrimitiveTopology::LINE_LIST, vk::PrimitiveTopology::LINE_STRIP, vk::PrimitiveTopology::PATCH_LIST] {
            let mut s = draw((0.0, 0.0, 534.0, 98.0), wide);
            s.topology = topology;
            assert_eq!(viewport_reach(&s), Err(reach_why::PRIMITIVE), "{topology:?}");
        }
        for mode in [vk::PolygonMode::LINE, vk::PolygonMode::POINT] {
            let mut s = draw((0.0, 0.0, 534.0, 98.0), wide);
            s.polygon_mode = mode;
            assert_eq!(viewport_reach(&s), Err(reach_why::PRIMITIVE));
        }
        let mut s = draw((0.0, 0.0, 534.0, 98.0), wide);
        s.pa.conservative = crate::gpu::native_pass::direct::part::Conservative::Over;
        assert_eq!(viewport_reach(&s), Err(reach_why::CONSERVATIVE));
        s.pa.conservative = crate::gpu::native_pass::direct::part::Conservative::Under;
        assert!(viewport_reach(&s).is_ok());
        for bad in [(f32::NAN, 0.0, 8.0, 8.0), (0.0, 0.0, f32::INFINITY, 8.0), (0.0, 0.0, 8.0, f32::NAN)] {
            assert_eq!(viewport_reach(&draw(bad, wide)), Err(reach_why::VIEWPORT));
        }
    }
}

/// The register word that names which slices of a surface a target views (CB_COLORn_VIEW, DB_RENDER_VIEW): two draws
/// share what they wrote only when they view the same slices.
pub fn view_word(regs: &Regs, plane: Plane, slot: u32) -> u32 {
    match plane {
        Plane::Color => ctx(regs, 0x28C60 + 0x3C * slot + 0xC),
        Plane::Depth | Plane::Stencil => ctx(regs, 0x28008),
    }
}

/// What this frame's recorded draws overwrote, per surface, plane and view: the scissors of the draws that wrote the
/// plane without reading it. A later draw that reads the plane's old contents finds them proven (native's own) over
/// a scissor one of these covers. The notion of a recorded write is the image store's (`ImageStore::mark_written`):
/// the draw was recorded, whatever its geometry covered inside its scissor.
#[derive(Default)]
pub struct Wrote {
    list: Vec<(u64, Plane, u32, Rect)>,
}

impl Wrote {
    pub fn add(&mut self, base: u64, plane: Plane, view: u32, rect: Rect) {
        self.list.push((base, plane, view, rect));
    }

    /// Whether one earlier overwrite of this plane and view holds all of `rect` (an empty rect is held by anything).
    pub fn covers(&self, base: u64, plane: Plane, view: u32, rect: Rect) -> bool {
        let empty = rect.2 <= rect.0 || rect.3 <= rect.1;
        empty
            || self.list.iter().any(|&(b, p, v, r)| (b, p, v) == (base, plane, view) && r.0 <= rect.0 && r.1 <= rect.1 && r.2 >= rect.2 && r.3 >= rect.3)
    }

    pub fn clear(&mut self) {
        self.list.clear();
    }
}
