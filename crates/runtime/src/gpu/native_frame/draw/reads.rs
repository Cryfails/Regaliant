//! M1 lane B: which old contents of its targets a draw reads (pure).
//!
//! A target the draw renders into is made by the image store with the frame-start holes the save names (colour
//! contents the GPU owns, DCC, depth, HTILE, stencil). Those holes matter only to a draw whose result depends on what
//! the target held before it: the draw lane names them, and refuses the draw, when it does. A draw whose result does
//! not depend on the old contents names nothing (the display buffer is first of them).
//!
//! STRICT: a draw reads the old contents of
//! * a colour slot when blending is enabled for it (whatever the factors: a zero factor times an infinite or NaN
//!   destination is not zero, so no factor is proven not to read), or when its write mask leaves a channel of the
//!   format out (that channel keeps the old value);
//! * the depth plane when the depth test is on with any compare other than ALWAYS (ALWAYS passes whatever the buffer
//!   holds and writes), or the depth bounds test is on (it compares the stored depth);
//! * the stencil plane when the stencil test is on, unless both faces compare with ALWAYS, every operation is ZERO or
//!   REPLACE (neither reads the old value) and the write mask is all eight bits.
//!
//! Vulkan's blend, depth and stencil stages are what the native draw runs; the register decode that fills
//! `EmitState` is the native part's (`emit::State::from_facts`).

use crate::gpu::native_frame::regs::Regs;
use crate::gpu::native_frame::targets::{ColorSelect, Targets, ctx};
use crate::gpu::native_pass::direct::part::EmitState;
use ash::vk;

/// Why a draw reads a target's old contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Blend,
    /// The write mask leaves a channel of the format out.
    PartialMask,
    DepthTest,
    DepthBounds,
    StencilTest,
}

impl Why {
    pub fn name(self) -> &'static str {
        match self {
            Why::Blend => "blend",
            Why::PartialMask => "partial_mask",
            Why::DepthTest => "depth_test",
            Why::DepthBounds => "depth_bounds",
            Why::StencilTest => "stencil_test",
        }
    }
}

/// What a draw reads of each of its targets' old contents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    pub color: [Option<Why>; 8],
    pub depth: Option<Why>,
    pub stencil: Option<Why>,
}

impl Reads {
    pub fn any(&self) -> bool {
        self.color.iter().any(Option::is_some) || self.depth.is_some() || self.stencil.is_some()
    }
}

/// The channels (bit 0 red .. bit 3 alpha) a colour format has: a write mask must hold all of them to write the
/// whole pixel. A format this table does not know needs all four.
pub fn format_channels(format: vk::Format) -> u8 {
    use vk::Format as F;
    match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::R8_SRGB | F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT | F::R16_SFLOAT
        | F::R32_UINT | F::R32_SINT | F::R32_SFLOAT => 0b0001,
        F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT | F::R8G8_SRGB | F::R16G16_UNORM | F::R16G16_SNORM | F::R16G16_UINT | F::R16G16_SINT
        | F::R16G16_SFLOAT | F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT => 0b0011,
        F::B10G11R11_UFLOAT_PACK32 | F::B5G6R5_UNORM_PACK16 => 0b0111,
        _ => 0b1111,
    }
}

/// Whether a stencil face's result is independent of the old stencil value: the test always passes, every operation
/// writes a value that does not come from the old one, and all eight bits are written.
fn face_overwrites(face: &((vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp), u32, u32, u32)) -> bool {
    let ((fail, pass, depth_fail, compare), _compare_mask, write_mask, _reference) = *face;
    let blind = |op: vk::StencilOp| matches!(op, vk::StencilOp::ZERO | vk::StencilOp::REPLACE);
    compare == vk::CompareOp::ALWAYS && blind(fail) && blind(pass) && blind(depth_fail) && write_mask & 0xFF == 0xFF
}

/// What the draw `state` (over targets `tgt` and the colour select `sel`) reads of the old contents.
pub fn reads_of(state: &EmitState, tgt: &Targets, sel: ColorSelect) -> Reads {
    let mut r = Reads::default();
    for (i, slot) in tgt.colors.iter().enumerate() {
        let Some(t) = slot else { continue };
        let blend = state.colors[i];
        let all = format_channels(t.format);
        r.color[i] = if blend.enable {
            Some(Why::Blend)
        } else if sel.mask(i) & all != all {
            Some(Why::PartialMask)
        } else {
            None
        };
    }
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

/// The planes a draw overwrites without reading their old contents (the colour slots it writes with every channel and
/// no blending, the depth plane when it writes depth under an ALWAYS compare, the stencil plane when its operations
/// write a value that does not come from the old one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overwrites {
    pub color: [bool; 8],
    pub depth: bool,
    pub stencil: bool,
}

/// Whether a fixed-function test of the draw can discard a pixel the geometry covers: the depth test with a compare
/// other than ALWAYS, the depth bounds test, a stencil compare other than ALWAYS, alpha to coverage, or no rasterization.
/// Such a draw overwrites nothing it can be said to cover.
fn can_discard(state: &EmitState, tgt: &Targets) -> bool {
    let (has_depth, has_stencil) = tgt.depth.map_or((false, false), |d| (d.has_depth, d.has_stencil));
    state.rasterizer_discard
        || state.alpha_to_coverage
        || (has_depth && (state.depth_bounds_test || (state.depth_test && state.depth_compare != vk::CompareOp::ALWAYS)))
        || (has_stencil && state.stencil_test && state.stencil_values().iter().any(|f| f.0.3 != vk::CompareOp::ALWAYS))
}

pub fn overwrites_of(state: &EmitState, tgt: &Targets, sel: ColorSelect, reads: &Reads) -> Overwrites {
    let mut o = Overwrites::default();
    if can_discard(state, tgt) {
        return o;
    }
    for (i, slot) in tgt.colors.iter().enumerate() {
        o.color[i] = slot.is_some() && reads.color[i].is_none() && sel.mask(i) != 0;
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
