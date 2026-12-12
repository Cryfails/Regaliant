//! covdbz4 and covdbz5, rows COVDBZ-0005, 0007, 0016, 0018: what a depth or stencil plane marked PARTIALLY_RESIDENT does where a page is not resident.
//!
//! Sources. Mesa `gfx103.json` enum `DbPRTFaultBehavior` and PAL `gfx9_plus_merged_enum.h` name the four values of DB_Z_INFO and
//! DB_STENCIL_INFO FAULT_BEHAVIOR (bits 10:9, with PARTIALLY_RESIDENT bit 12): 0 FAULT_ZERO, 1 FAULT_ONE, 2 FAULT_FAIL, 3 FAULT_PASS. No text gives
//! more than the names, so the meaning is the best evidence (owner G391), named: the behaviour acts only on a tile that is not resident and only where
//! the plane is read (its test is enabled, `prt_fault_acts_on_enabled_test`); ZERO: the plane reads 0 there; ONE: it reads one (depth 1.0, stencil the
//! full-scale 0xFF, `prt_fault_one_stencil_ff`); FAIL: that plane's test fails; PASS: it passes. A write to a non-resident tile is dropped on every value.
//!
//! The PC way. ZERO needs nothing here (a sparse image reads zero from a missing page and drops its writes, Vulkan Sparse Resources
//! `residencyNonResidentStrict`; the dense route holds zero bytes, its named price). FAIL and PASS (and ONE where its compare against the constant one
//! has a constant result) are a per-pixel-region rule: the non-resident tiles of each plane become pixel rectangles (`nonresident_rects`, the tile is the
//! layout's own 64 KiB block), the draw is cut into disjoint pieces over them (`pieces`) and each piece is drawn with its scissor intersected with
//! the piece's rectangle (Vulkan Fragment Operations, Scissor Test: "a fragment is discarded if its (x,y) is outside the scissor rectangle") and, where
//! a plane's test is forced to pass, with that plane's compare op ALWAYS and its writes off (the writes are dropped there anyway). A fragment that fails is
//! in no piece. The pieces are disjoint, so every fragment is shaded once.
//!
//! ONE against the depth compare: z lies in [0, 1] after the viewport transform (Vulkan Controlling the Viewport), so `z <op> 1.0` is constant for ALWAYS,
//! NEVER, GREATER (never) and LESS_OR_EQUAL (always) and those are cut as above. The stencil compare against 0xFF is constant when both faces agree
//! (reference and compare mask are the draw's own words): Vulkan Fragment Operations, Stencil Test: the test passes when `reference & compareMask`
//! compared with `stencil & compareMask` holds.
//!
//! Stencil faces that differ (covdbz5, `Effect::Faces`). The stencil compare against the stored 0xFF has a constant result per face (above), so two
//! faces that differ need no memory: the piece over the plane's non-resident pixels has each face's compare op ALWAYS (the face passes) or NEVER (it
//! fails), and the stencil write mask 0 (a write to a non-resident tile is dropped); the stencil ops of the face (its pass and fail ops) still run in
//! the face's own state. Every route; the front and back faces are the draw's two stencil states (Vulkan Stencil Test: front and back compare ops).
//!
//! The depth compare that depends on z (LESS, EQUAL, NOT_EQUAL, GREATER_OR_EQUAL against the stored 1.0) has two forms, by the image's route:
//! - The fault window (covdbz5, `Cut::fills`; an image whose memory holds every page with a known content under a missing one: the dense route only, `route_of`). The pixels of the depth plane's
//!   non-resident tiles hold 1.0 in the image's memory for the span of one rendering instance (opened by `vkCmdClearAttachments` over the rectangles,
//!   which "executes as a drawing command, rather than a transfer command", and cleared back to the value a missing page holds on the dense route, zero,
//!   before the instance ends, whoever ends it). The window supplies the value to the compare only. A write to a non-resident tile is dropped (best evidence
//!   G391), and a page that held the one would take it, so the pixels that read one are a piece of their own that KEEPS the compare and has the depth
//!   write off (`Piece::z_keep`; Vulkan Fragment Operations, Depth Attachment Writes: written only when depth writes are enabled). The window is therefore
//!   never changed by a draw it serves, and a draw that writes the plane there without being cut closes it first (draw.rs).
//! - The mirrored compare (`Cut::mirror`; a sparse image only, which has no memory under a missing page and reads zero there, Vulkan Sparse Resources
//!   `residencyNonResidentStrict`; `route_of`). The console tests `z <op> 1.0`. Vulkan allows a viewport whose minDepth is greater than its maxDepth
//!   (Controlling the Viewport: `z_f = (maxDepth - minDepth) * z_c + minDepth`), so with `minDepth' = 1 - minDepth` and `maxDepth' = 1 - maxDepth` the
//!   fragment depth is `z' = 1 - z_f`, and `z_f <op> 1.0` is `z' <op'> 0.0` for the stored zero, with LESS and GREATER_OR_EQUAL mirrored (`z < 1` is
//!   `z' > 0`, `z >= 1` is `z' <= 0`), EQUAL and NOT_EQUAL as they are (GREATER and LESS_OR_EQUAL are constant, above). It writes no memory and records no
//!   clear. What else reads the depth is carried by the mirror (`EmitState::mirrored_depth`): the depth bounds test tests the stored one, which is a
//!   constant (passes: off in the piece; fails: the piece has no coverage and is dropped), the depth clamp range is mirrored, and the depth bias is
//!   negated where its unit does not follow the depth (`EmitState::mirror_bias_exact`). Only a depth export by the pixel stage (an exported depth is not
//!   transformed by the viewport) and a bias on a float attachment whose unit follows the primitive's exponent are not served: `target_prt_fault_one_compare`
//!   (the pool pages route that would serve them, one non-aliased page bound to every missing block for the span of an instance, is not built: a sparse
//!   bind is a queue operation (`vkQueueBindSparse`, Vulkan Sparse Resources: it executes in submission order on the queue, with semaphores), it cannot be
//!   recorded in the command buffer between two draws of an instance, so the route is two binds around the instance and a split of the submission at
//!   each, a change of the submission structure of every command buffer that holds such an instance; named, with its cost, for the lead).
//!   A dense or plain image takes the window or no form at all (`route_of`): a draw that was not cut may have left a value under the page.
//!
//! Which blocks. A block of a plane is non-resident when its 64 KiB (or the layout's block) holds a non-resident byte span of the arena; a span that
//! cuts a block (the guest maps and unmaps by smaller pages) is refined to pixels: the pixels of the block whose first byte lies in a span (the
//! sample-0 byte of a multisampled pixel, best evidence G391: a partly mapped block faults per mapped page, the arena's span is the truth of residency),
//! merged to runs and rectangles. A multisampled plane's block index comes from (x, y) only and its samples sit in the XOR inside the block (addrlib
//! `ComputeSurfaceAddrFromCoordMacroTiled`, `detile/msaa.rs` rule 4), so every sample of a pixel is in one block and the scissor and the clears
//! act on whole pixels. No cap on pieces: the rectangles' edges lie on block edges (or on a refined pixel edge), the cut is an occupancy grid
//! (O(cells + covered cells)) and every draw issued beyond the first is counted (`prt_fault_extra_draws`, a count and not a refusal).
//!
//! Layers. A draw that exports no layer renders only the rendering's base layer (Vulkan Fragment Operations; `Targets::layered` is None): the draw
//! asks that layer's rectangles alone (`layers` is then (base, 1)). A draw whose vertex stage exports the layer is one issue over every layer of the
//! view, and a scissor is per viewport, never per layer: layers whose non-resident tiles differ stay `target_prt_fault_layers_differ`.
//!
//! Cost: nothing for a plane that is not asked (a bit test of two register words). For an asked plane one `non_resident_spans` query of its guest range
//! and one pass over its blocks per draw (pixels of cut blocks only); a draw is issued once per piece; the window is two clears per rendering instance
//! (not per draw) and adds no draw.
//!
//! Not done by name: layers whose non-resident tiles differ in a layer-exporting draw (`target_prt_fault_layers_differ`), a vertex stage that stores
//! when the draw would be issued more than once (`target_prt_fault_split_vertex_writes`, checked by the draw), a window on a route that cannot hold the
//! value (`target_prt_fault_one_compare`, `target_prt_fault_one_faces`), a window in an instance that holds the plane read only
//! (`target_prt_fault_one_read_only`, `target_prt_fault_one_sampled`; draw.rs).

use super::*;
use crate::gpu::native_frame::detile::NativeLayout;

pub mod name {
    /// A layout the rectangles cannot be taken from (no mip level, or an offset before the level).
    pub const LAYOUT_UNMODELED: &str = "target_prt_fault_layout_unmodeled";
    /// A layered target whose layers do not have the same non-resident tiles (a draw that exports the layer is one issue over every layer).
    pub const LAYERS_DIFFER: &str = "target_prt_fault_layers_differ";
    /// FAULT_ONE on a depth compare that depends on z (LESS, EQUAL, NOT_EQUAL, GREATER_OR_EQUAL) where neither of its two forms is open: the fault window
    /// (the dense route, whose memory holds every page with zero bytes under the missing ones, `Ask::fill_ok`) or the mirrored compare against the zero a
    /// missing page of a sparse image reads (`Ask::mirror_ok`: the draw has no depth export and no bias that follows the depth); a plain image has neither.
    pub const ONE_COMPARE: &str = "target_prt_fault_one_compare";
    /// FAULT_ONE that needs the window, in an instance that holds the plane in a read-only layout without sampling it (a fill is a write).
    pub const ONE_READ_ONLY: &str = "target_prt_fault_one_read_only";
    /// FAULT_ONE that needs the window, on a plane the instance samples: one memory serves the depth or stencil test (one) and the sampler (the console's
    /// sampler reads 0 from a missing page), so the window would show the sampler the one.
    pub const ONE_SAMPLED: &str = "target_prt_fault_one_sampled";
    /// The draw's vertex stage stores, so a draw issued once per piece would store more than once.
    pub const SPLIT_VERTEX_WRITES: &str = "target_prt_fault_split_vertex_writes";
}

/// The value a missing page gives a plane (`DbPRTFaultBehavior`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Zero,
    One,
    Fail,
    Pass,
}

impl Fault {
    /// The behaviour of a plane's info word: None where PARTIALLY_RESIDENT (bit 12) is clear (FAULT_BEHAVIOR, bits 10:9, is then inert).
    pub fn of_info(info: u32) -> Option<Fault> {
        (info & (1 << 12) != 0).then(|| match (info >> 9) & 3 {
            0 => Fault::Zero,
            1 => Fault::One,
            2 => Fault::Fail,
            _ => Fault::Pass,
        })
    }
}

/// A half-open pixel rectangle of the image's level 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Px {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

/// What a draw's registers say about the fault of the planes it tests.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    /// The depth plane's behaviour (None: not partially resident, or no depth plane), and whether the draw tests depth.
    pub z: Option<Fault>,
    pub z_test: bool,
    pub z_compare: vk::CompareOp,
    /// The stencil plane's behaviour and whether the draw tests stencil; per face (front, back) the compare op, reference and compare mask.
    pub s: Option<Fault>,
    pub s_test: bool,
    pub s_faces: [(vk::CompareOp, u32, u32); 2],
    /// The image's route can hold the value a missing page reads for the span of an instance (the fault window): FAULT_ONE on a compare that is not
    /// constant is then the hardware's compare against that value (`Effect::One`); without it that is a named stop.
    pub fill_ok: bool,
    /// The draw allows the mirrored compare (`EmitState::mirrored_depth`): its pixel stage exports no depth and its depth bias does not follow the depth
    /// (`EmitState::mirror_bias_exact`); the bounds test and the clamp range are carried by the mirror. Used only where the image is sparse (a missing page
    /// of a sparse image reads zero; `route_of` clears it for every other image).
    pub mirror_ok: bool,
}

impl Ask {
    /// Whether the fault of any plane can change the draw.
    pub fn acts(&self) -> bool {
        (self.z.is_some_and(|f| f != Fault::Zero) && self.z_test) || (self.s.is_some_and(|f| f != Fault::Zero) && self.s_test)
    }
}

/// One piece of a cut draw: its pixels, the planes whose test is forced to pass in it, the depth plane when it reads the one by its compare (`z_keep`: the
/// compare is kept, as the window or the mirror gives it, and the depth write is off), and the stencil plane when it reads 0xFF and the faces differ
/// (`s_faces`: the result of the front and the back face, each face's compare op becomes ALWAYS or NEVER and the stencil writes are off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub rect: Px,
    pub z_pass: bool,
    pub s_pass: bool,
    pub z_keep: bool,
    pub s_faces: Option<[bool; 2]>,
}

/// A rectangle of a plane that reads one (FAULT_ONE) where the compare is not constant: the window holds the value there (a clear of the rectangle
/// inside the instance, Vulkan `vkCmdClearAttachments`: it "executes as a drawing command, rather than a transfer command", so it is in order with the
/// draws of the instance and needs no barrier). The depth plane's value is 1.0 and the stencil plane's 0xFF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    pub stencil: bool,
    pub rect: Px,
}

/// What a draw is cut into: its pieces, and the rectangles the window holds for it. `mirror`: the depth plane's ONE is given by the mirrored compare
/// (`EmitState::mirrored_depth`, an image with no window), not the window (`fills` is then empty). `acts` says per plane (depth, stencil) whether this
/// draw's effect on the plane's non-resident tiles is one of FAIL, PASS or ONE, that is, whether the draw leaves them unwritten (a draw with the
/// plane's test off and its writes on writes them: the window is closed before such a draw).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    pub pieces: Vec<Piece>,
    pub fills: Vec<Fill>,
    pub mirror: bool,
    pub acts: [bool; 2],
}

impl Cut {
    /// The draws issued beyond the first (counted as `prt_fault_extra_draws`).
    pub fn extra_draws(&self) -> u64 {
        self.pieces.len().saturating_sub(1) as u64
    }
}

/// The census of the draws issued beyond the first for a cut (a count, not a refusal).
pub static EXTRA_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The census row of the fault cuts: ` prt_fault_extra_draws=n`.
pub fn census_row() -> String {
    format!(" prt_fault_extra_draws={}", EXTRA_DRAWS.load(std::sync::atomic::Ordering::Relaxed))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Effect {
    Nothing,
    Fail,
    Pass,
    /// The depth plane reads one and the compare against it is not constant: the pieces keep the compare and the window holds the value (`Fill`), or
    /// the compare is mirrored (`Cut::mirror`).
    One,
    /// The stencil plane reads 0xFF and the two faces get different constant results: each face's compare op is ALWAYS or NEVER.
    Faces([bool; 2]),
}

/// `z <op> 1.0` for every z in [0, 1]: Some(result) where it is constant.
fn z_one_constant(op: vk::CompareOp) -> Option<bool> {
    match op {
        vk::CompareOp::ALWAYS | vk::CompareOp::LESS_OR_EQUAL => Some(true),
        vk::CompareOp::NEVER | vk::CompareOp::GREATER => Some(false),
        _ => None,
    }
}

/// The stencil test of one face against a plane that reads 0xFF (Vulkan: `reference & compareMask` op `stencil & compareMask`).
fn s_one_result(op: vk::CompareOp, reference: u32, mask: u32) -> bool {
    let (r, s) = (reference & mask & 0xFF, 0xFF & mask);
    match op {
        vk::CompareOp::NEVER => false,
        vk::CompareOp::LESS => r < s,
        vk::CompareOp::EQUAL => r == s,
        vk::CompareOp::LESS_OR_EQUAL => r <= s,
        vk::CompareOp::GREATER => r > s,
        vk::CompareOp::NOT_EQUAL => r != s,
        vk::CompareOp::GREATER_OR_EQUAL => r >= s,
        _ => true,
    }
}

impl Ask {
    fn z_effect(&self) -> Result<Effect, &'static str> {
        match (self.z, self.z_test) {
            (None, _) | (_, false) | (Some(Fault::Zero), _) => Ok(Effect::Nothing),
            (Some(Fault::Fail), true) => Ok(Effect::Fail),
            (Some(Fault::Pass), true) => Ok(Effect::Pass),
            (Some(Fault::One), true) => match z_one_constant(self.z_compare) {
                Some(true) => Ok(Effect::Pass),
                Some(false) => Ok(Effect::Fail),
                None if self.fill_ok || self.mirror_ok => Ok(Effect::One),
                None => Err(name::ONE_COMPARE),
            },
        }
    }

    fn s_effect(&self) -> Result<Effect, &'static str> {
        match (self.s, self.s_test) {
            (None, _) | (_, false) | (Some(Fault::Zero), _) => Ok(Effect::Nothing),
            (Some(Fault::Fail), true) => Ok(Effect::Fail),
            (Some(Fault::Pass), true) => Ok(Effect::Pass),
            (Some(Fault::One), true) => {
                let [(fo, fr, fm), (bo, br, bm)] = self.s_faces;
                match (s_one_result(fo, fr, fm), s_one_result(bo, br, bm)) {
                    (true, true) => Ok(Effect::Pass),
                    (false, false) => Ok(Effect::Fail),
                    (f, b) => Ok(Effect::Faces([f, b])),
                }
            }
        }
    }
}

/// `spans` sorted and joined where they touch or overlap.
fn joined(spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = spans.iter().copied().filter(|s| s.0 < s.1).collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for s in v {
        match out.last_mut() {
            Some(last) if s.0 <= last.1 => last.1 = last.1.max(s.1),
            _ => out.push(s),
        }
    }
    out
}

/// Whether byte `b` lies in a span of `spans` (joined, sorted): one binary search.
fn in_spans(spans: &[(u64, u64)], b: u64) -> bool {
    let i = spans.partition_point(|s| s.0 <= b);
    i > 0 && spans[i - 1].1 > b
}

/// The bytes of `[start, end)` that `spans` (joined, sorted) cover.
fn covered_bytes(spans: &[(u64, u64)], start: u64, end: u64) -> u64 {
    let first = spans.partition_point(|s| s.1 <= start);
    spans[first..].iter().take_while(|s| s.0 < end).map(|s| s.1.min(end) - s.0.max(start)).sum()
}

/// One band of pixel rows `[y0, y1)` and the x runs of its non-resident pixels.
struct Band {
    y0: u32,
    y1: u32,
    runs: Vec<(u32, u32)>,
}

/// What a block of a block row is: wholly resident, wholly not, or cut by a span.
enum Cell {
    Resident,
    Gone,
    Cut,
}

/// The pixel rectangles of level 0, layer `layer`, that are not resident: `spans` are the non-resident byte ranges of the plane, `plane_base` its guest
/// address (the layout's offsets are relative to it). A block that no span touches is resident, one that a span covers whole is not, and one that a span
/// cuts is refined to the pixels whose first byte (sample 0 of a multisampled pixel) lies in a span. Blocks and runs are merged into rectangles (a run
/// along the block row, then equal runs of the rows below). A multisampled layout (`NativeLayout::msaa`) takes its addresses from `MsaaLayout::offset`
/// (the block index from (x, y) only). Cost: one binary search per block, and per pixel of a cut block only.
pub fn nonresident_rects(layout: &NativeLayout, plane_base: u64, layer: u32, spans: &[(u64, u64)]) -> Result<Vec<Px>, &'static str> {
    let Some(m) = layout.mips.first() else { return Err(name::LAYOUT_UNMODELED) };
    let spans = joined(spans);
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let (width, height) = (m.texel_w, m.texel_h);
    let elem = 1u64 << layout.elem_log2;
    let (bw, bh) = if layout.linear { (width, 1) } else if m.tail.is_some() { (width, height) } else { (layout.block_w, layout.block_h) };
    let block_bytes = if layout.linear { u64::from(width) * elem } else { 1u64 << layout.block_log2 };
    let mip_base = u64::from(layer) * layout.slice_size + m.offset;
    // The byte offset of the pixel's sample 0 in the plane.
    let at = |x: u32, y: u32| match layout.msaa.as_deref() {
        Some(ms) => ms.offset(layer, x, y, 0),
        None => layout.offset(0, layer, x, y),
    };
    let mut out: Vec<Px> = Vec::new();
    // The open rectangles of the band above, by their x range: (x0, x1) -> index in `out`.
    let mut above: Vec<((u32, u32), usize)> = Vec::new();
    let mut y0 = 0;
    while y0 < height {
        let y1 = height.min(y0 + bh);
        let mut cells: Vec<(u32, u32, Cell)> = Vec::new();
        let mut any_cut = false;
        let mut x0 = 0;
        while x0 < width {
            let x1 = width.min(x0 + bw);
            let rel = at(x0, y0).checked_sub(mip_base).ok_or(name::LAYOUT_UNMODELED)?;
            let start = plane_base + mip_base + if layout.linear { rel } else { rel & !(block_bytes - 1) };
            let covered = covered_bytes(&spans, start, start + block_bytes);
            let cell = if covered == 0 {
                Cell::Resident
            } else if covered == block_bytes {
                Cell::Gone
            } else {
                any_cut = true;
                Cell::Cut
            };
            cells.push((x0, x1, cell));
            x0 = x1;
        }
        let mut bands: Vec<Band> = Vec::new();
        if !any_cut {
            let mut runs: Vec<(u32, u32)> = Vec::new();
            for (x0, x1, cell) in &cells {
                if matches!(cell, Cell::Gone) {
                    match runs.last_mut() {
                        Some(last) if last.1 == *x0 => last.1 = *x1,
                        _ => runs.push((*x0, *x1)),
                    }
                }
            }
            bands.push(Band { y0, y1, runs });
        } else {
            for y in y0..y1 {
                let mut runs: Vec<(u32, u32)> = Vec::new();
                let mut push = |a: u32, b: u32| match runs.last_mut() {
                    Some(last) if last.1 == a => last.1 = b,
                    _ => runs.push((a, b)),
                };
                for (x0, x1, cell) in &cells {
                    match cell {
                        Cell::Resident => {}
                        Cell::Gone => push(*x0, *x1),
                        Cell::Cut => {
                            for x in *x0..*x1 {
                                if in_spans(&spans, plane_base + at(x, y)) {
                                    push(x, x + 1);
                                }
                            }
                        }
                    }
                }
                bands.push(Band { y0: y, y1: y + 1, runs });
            }
        }
        for band in bands {
            let mut next = Vec::new();
            for run in band.runs {
                let i = match above.iter().find(|(k, _)| *k == run) {
                    Some(&(_, i)) if out[i].y1 == band.y0 => {
                        out[i].y1 = band.y1;
                        i
                    }
                    _ => {
                        out.push(Px { x0: run.0, y0: band.y0, x1: run.1, y1: band.y1 });
                        out.len() - 1
                    }
                };
                next.push((run, i));
            }
            above = next;
        }
        y0 = y1;
    }
    out.sort();
    Ok(out)
}

/// The pieces a draw over `width` x `height` pixels is cut into by the non-resident rectangles of its depth plane (`z_rects`) and stencil plane
/// (`s_rects`) under `ask`, or None where no piece differs from the draw (no rectangle where a behaviour acts). A pixel where either plane's effect is
/// FAIL is in no piece; where a plane's is PASS the piece forces that plane's test to pass; where it is ONE the piece keeps the compare and turns the
/// plane's writes off. Adjacent cells of equal class are merged. No cap. Cost: an occupancy grid of the distinct edges of the rectangles, marked once
/// per rectangle (O(cells + covered cells)).
pub fn pieces(width: u32, height: u32, ask: &Ask, z_rects: &[Px], s_rects: &[Px]) -> Result<Option<Cut>, &'static str> {
    let (ze, se) = (ask.z_effect()?, ask.s_effect()?);
    let z_rects: &[Px] = if ze == Effect::Nothing { &[] } else { z_rects };
    let s_rects: &[Px] = if se == Effect::Nothing { &[] } else { s_rects };
    if z_rects.is_empty() && s_rects.is_empty() {
        return Ok(None);
    }
    let cut = |v: &mut Vec<u32>, edge: u32| {
        v.sort_unstable();
        v.dedup();
        v.retain(|&e| e <= edge);
    };
    let (mut xs, mut ys) = (vec![0, width], vec![0, height]);
    for r in z_rects.iter().chain(s_rects) {
        xs.extend([r.x0, r.x1]);
        ys.extend([r.y0, r.y1]);
    }
    cut(&mut xs, width);
    cut(&mut ys, height);
    // The cells are [xs[i], xs[i + 1]) x [ys[j], ys[j + 1]); each plane's rectangles mark the cells they cover once.
    let (nx, ny) = (xs.len() - 1, ys.len() - 1);
    let mark = |rects: &[Px]| -> Vec<bool> {
        let mut grid = vec![false; nx * ny];
        for r in rects {
            let (i0, i1) = (xs.partition_point(|&e| e < r.x0), xs.partition_point(|&e| e < r.x1).min(nx));
            let (j0, j1) = (ys.partition_point(|&e| e < r.y0), ys.partition_point(|&e| e < r.y1).min(ny));
            for j in j0..j1 {
                grid[j * nx + i0.min(i1)..j * nx + i1].fill(true);
            }
        }
        grid
    };
    let (zg, sg) = (mark(z_rects), mark(s_rects));
    // (drop, z_pass, s_pass, z_keep, s_faces) of cell (i, j).
    let class = |i: usize, j: usize| -> (bool, bool, bool, bool, Option<[bool; 2]>) {
        let (z, s) = (zg[j * nx + i], sg[j * nx + i]);
        let drop = (z && ze == Effect::Fail) || (s && se == Effect::Fail);
        let faces = match se {
            Effect::Faces(f) if s => Some(f),
            _ => None,
        };
        (drop, z && ze == Effect::Pass, s && se == Effect::Pass, z && ze == Effect::One, faces)
    };
    let mut out: Vec<Piece> = Vec::new();
    let mut open: Vec<usize> = Vec::new();
    for j in 0..ny {
        let (y0, y1) = (ys[j], ys[j + 1]);
        let mut row: Vec<Piece> = Vec::new();
        for i in 0..nx {
            let (x0, x1) = (xs[i], xs[i + 1]);
            let (drop, z_pass, s_pass, z_keep, s_faces) = class(i, j);
            if drop {
                continue;
            }
            match row.last_mut() {
                Some(last) if last.rect.x1 == x0 && last.z_pass == z_pass && last.s_pass == s_pass && last.z_keep == z_keep && last.s_faces == s_faces => last.rect.x1 = x1,
                _ => row.push(Piece { rect: Px { x0, y0, x1, y1 }, z_pass, s_pass, z_keep, s_faces }),
            }
        }
        let mut now = Vec::new();
        for p in row {
            let found = open.iter().copied().find(|&i| {
                let q = out[i];
                q.rect.y1 == y0 && q.rect.x0 == p.rect.x0 && q.rect.x1 == p.rect.x1
                    && (q.z_pass, q.s_pass, q.z_keep, q.s_faces) == (p.z_pass, p.s_pass, p.z_keep, p.s_faces)
            });
            match found {
                Some(i) => {
                    out[i].rect.y1 = y1;
                    now.push(i);
                }
                None => {
                    out.push(p);
                    now.push(out.len() - 1);
                }
            }
        }
        open = now;
    }
    // The compare is mirrored where the draw allows it (`mirror_ok`: no memory is written, no clear is recorded); the window holds the one for the draws
    // that do not (a depth bias, a bounds test, a clamp range or a depth export), where the image's memory can (`fill_ok`).
    let mirror = ze == Effect::One && ask.mirror_ok;
    let fills: Vec<Fill> = z_rects.iter().filter(|_| ze == Effect::One && !mirror).map(|&rect| Fill { stencil: false, rect }).collect();
    let acts = [ze != Effect::Nothing, se != Effect::Nothing];
    Ok(Some(Cut { pieces: out, fills, mirror, acts }))
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The pieces the next draw into the depth surface at `base` over the target layers `layers` (first, count) is cut into (`pieces_of`), or None where
    /// it is not cut: the surface holds no depth image, `ask` acts on no plane, or no asked plane has a non-resident tile.
    pub(in crate::gpu::native_frame) fn prt_fault_pieces(&self, arena: &dyn Arena, base: u64, layers: (u32, u32), ask: &Ask) -> Result<Option<Cut>, &'static str> {
        if !ask.acts() {
            return Ok(None);
        }
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(None) };
        let Some(dl) = e.depth_layout else { return Ok(None) };
        pieces_of(dl, e.samples, arena, layers, &route_of(e.sparse.is_some(), e.dense.is_some(), ask))
    }
}

/// The form FAULT_ONE takes on an image of this route (F2). The window holds the value in the image's memory for every non-resident page: only the dense
/// route has that memory with a known content (zero bytes under every non-resident span, which the window is cleared back to). A plain image holds
/// whatever its creation uploaded there and a later draw may have written, so no value is known to restore: `target_prt_fault_one_compare`, named. A sparse
/// image has no memory under a missing page and reads zero there where the device reports `residencyNonResidentStrict` (Vulkan Sparse Resources; the offer
/// is `SparseOffer::usable`, which requires it, so a device without it never makes the image sparse): its ONE is the mirrored compare (`Ask::mirror_ok`,
/// exact only there: on a dense or plain image a draw that was not cut may have left a value under the page, and the mirror would read it).
pub(super) fn route_of(sparse: bool, dense: bool, ask: &Ask) -> Ask {
    Ask { fill_ok: !sparse && dense, mirror_ok: ask.mirror_ok && sparse, ..*ask }
}

/// The pieces of a draw into a depth surface laid out as `dl`: each asked plane asks the arena for the non-resident spans of its guest range (the
/// image's route does not matter: the sparse record, the dense record and the plain image all leave the arena's mapping as the truth of what is
/// resident), turns them into rectangles (`nonresident_rects`), and the rectangles of the planes are cut into pieces (`pieces`). Layers must agree
/// on the rectangles (`target_prt_fault_layers_differ`); a draw that exports no layer asks for one (the base).
pub(super) fn pieces_of(dl: depth_layout::DepthLayout, samples: u32, arena: &dyn Arena, layers: (u32, u32), ask: &Ask) -> Result<Option<Cut>, &'static str> {
    let mut sets: [Vec<Px>; 2] = [Vec::new(), Vec::new()];
    for (slot, plane, p, on) in [(0, DsPlane::Depth, dl.depth, ask.z), (1, DsPlane::Stencil, dl.stencil, ask.s)] {
        let (Some(p), Some(f)) = (p, on) else { continue };
        if f == Fault::Zero {
            continue;
        }
        let range = p.range();
        let spans = arena.non_resident_spans(range);
        if spans.is_empty() {
            continue;
        }
        let layout = p.raw_db_layout(plane, samples > 1)?;
        let mut first: Option<Vec<Px>> = None;
        for layer in layers.0..layers.0.saturating_add(layers.1.max(1)) {
            let rects = nonresident_rects(&layout, range.base, layer, &spans)?;
            match &first {
                None => first = Some(rects),
                Some(f) if *f != rects => return Err(name::LAYERS_DIFFER),
                _ => {}
            }
        }
        sets[slot] = first.unwrap_or_default();
    }
    let anchor = dl.anchor();
    let layout = anchor.raw_db_layout(if dl.depth.is_some() { DsPlane::Depth } else { DsPlane::Stencil }, samples > 1)?;
    let m = layout.mips.first().ok_or(name::LAYOUT_UNMODELED)?;
    pieces(m.texel_w, m.texel_h, ask, &sets[0], &sets[1])
}
