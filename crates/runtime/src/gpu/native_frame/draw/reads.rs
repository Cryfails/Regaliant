//! Depth and stencil read and overwrite facts for strict replay.
//! Colour pass setup uses the attachment ledger in color_pass.

use crate::gpu::native_frame::regs::Regs;
use crate::gpu::native_frame::targets::{Targets, ctx};
use crate::gpu::native_pass::direct::part::EmitState;
use ash::vk;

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
