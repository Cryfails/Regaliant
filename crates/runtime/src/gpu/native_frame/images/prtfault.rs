//! covdbz4, rows COVDBZ-0005, 0007, 0016, 0018: what a depth or stencil plane marked PARTIALLY_RESIDENT does where a page is not resident.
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
//! NEVER, GREATER (never) and LESS_OR_EQUAL (always); LESS, EQUAL, NOT_EQUAL and GREATER_OR_EQUAL depend on z and stay `target_prt_fault_one_compare`
//! (the exact form is a fill of the non-resident tiles with the value, route C, not built). The stencil compare against 0xFF is constant (reference and
//! compare mask are the draw's own words): Vulkan Fragment Operations, Stencil Test: the test passes when `reference & compareMask` compared with
//! `stencil & compareMask` holds; both faces agreeing is the constant, faces that differ are `target_prt_fault_one_faces`.
//!
//! Cost: nothing for a plane that is not asked (a bit test of two register words). For an asked plane one `non_resident_spans` query of its guest range
//! and one pass over its blocks per draw; a draw is issued once per piece (at most [`MAX_PIECES`], else `target_prt_fault_rects_over_cap`).
//!
//! Not done by name: a multisampled depth plane (`target_prt_fault_msaa`), layers whose non-resident tiles differ (`target_prt_fault_layers_differ`),
//! a span that cuts a block (`target_prt_fault_rects_unaligned`), a vertex stage that stores (the draw would store twice,
//! `target_prt_fault_split_vertex_writes`, checked by the draw), and ONE on the compares above.

use super::*;
use crate::gpu::native_frame::detile::NativeLayout;

pub const MAX_PIECES: usize = 64;

pub mod name {
    /// A multisampled depth or stencil plane with a non-resident tile and a fault behaviour that acts.
    pub const MSAA: &str = "target_prt_fault_msaa";
    /// A span of non-resident bytes that cuts a block (a block is wholly resident or wholly not).
    pub const UNALIGNED: &str = "target_prt_fault_rects_unaligned";
    /// More pieces than [`super::MAX_PIECES`].
    pub const OVER_CAP: &str = "target_prt_fault_rects_over_cap";
    /// A layered target whose layers do not have the same non-resident tiles.
    pub const LAYERS_DIFFER: &str = "target_prt_fault_layers_differ";
    /// FAULT_ONE on a depth compare that depends on z (LESS, EQUAL, NOT_EQUAL, GREATER_OR_EQUAL).
    pub const ONE_COMPARE: &str = "target_prt_fault_one_compare";
    /// FAULT_ONE on a stencil whose two faces get different results against 0xFF.
    pub const ONE_FACES: &str = "target_prt_fault_one_faces";
    /// FAULT_ONE where the pixels must be filled with the value, in a pass that holds that plane as a read-only attachment.
    pub const ONE_READ_ONLY: &str = "target_prt_fault_one_read_only";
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

impl Px {
    fn contains(self, x: u32, y: u32) -> bool {
        x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1
    }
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
    /// The image can hold the value a missing page reads (the dense route: its memory is there for every page): FAULT_ONE on a compare that is not
    /// constant is then given by filling the page's pixels with that value before the draw (`Fill`); without it that is a named stop.
    pub fill_ok: bool,
}

impl Ask {
    /// Whether the fault of any plane can change the draw.
    pub fn acts(&self) -> bool {
        (self.z.is_some_and(|f| f != Fault::Zero) && self.z_test) || (self.s.is_some_and(|f| f != Fault::Zero) && self.s_test)
    }
}

/// One piece of a cut draw: its pixels and the planes whose test is forced to pass in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub rect: Px,
    pub z_pass: bool,
    pub s_pass: bool,
}

/// A rectangle of a plane that reads one (FAULT_ONE) where the compare is not constant: the draw fills it with the value first (a clear of the
/// rectangle inside the pass, Vulkan `vkCmdClearAttachments`: it "executes as a drawing command, rather than a transfer command", so it is in order
/// with the draws of the pass and needs no barrier). The depth plane's value is 1.0 and the stencil plane's 0xFF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    pub stencil: bool,
    pub rect: Px,
}

/// What a draw is cut into: its pieces, and the rectangles filled before each of its draws.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    pub pieces: Vec<Piece>,
    pub fills: Vec<Fill>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Effect {
    Nothing,
    Fail,
    Pass,
    /// The plane reads one and the compare against it is not constant: the pixels are filled (`Fill`).
    One,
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
                None if self.fill_ok => Ok(Effect::One),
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
                    _ if self.fill_ok => Ok(Effect::One),
                    _ => Err(name::ONE_FACES),
                }
            }
        }
    }
}

/// The pixel rectangles of level 0, layer `layer`, whose block holds no resident byte: `spans` are the non-resident byte ranges of the plane,
/// `plane_base` its guest address (the layout's offsets are relative to it). A block that a span cuts is `target_prt_fault_rects_unaligned`. Blocks are
/// merged into maximal rectangles (a run along the block row, then equal runs of the rows below). Cost: one overlap test per block.
pub fn nonresident_rects(layout: &NativeLayout, plane_base: u64, layer: u32, spans: &[(u64, u64)]) -> Result<Vec<Px>, &'static str> {
    if layout.msaa.is_some() {
        return Err(name::MSAA);
    }
    let Some(m) = layout.mips.first() else { return Err(name::UNALIGNED) };
    let (width, height) = (m.texel_w, m.texel_h);
    let elem = 1u64 << layout.elem_log2;
    let (bw, bh) = if layout.linear { (width, 1) } else if m.tail.is_some() { (width, height) } else { (layout.block_w, layout.block_h) };
    let block_bytes = if layout.linear { u64::from(width) * elem } else { 1u64 << layout.block_log2 };
    let mip_base = u64::from(layer) * layout.slice_size + m.offset;
    let mut out: Vec<Px> = Vec::new();
    // The open rectangles of the block row above, by their x range: (x0, x1) -> index in `out`.
    let mut above: Vec<((u32, u32), usize)> = Vec::new();
    let mut y0 = 0;
    while y0 < height {
        let y1 = height.min(y0 + bh);
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let mut x0 = 0;
        while x0 < width {
            let x1 = width.min(x0 + bw);
            let at = layout.offset(0, layer, x0, y0);
            let rel = at.checked_sub(mip_base).ok_or(name::UNALIGNED)?;
            let start = plane_base + mip_base + if layout.linear { rel } else { rel & !(block_bytes - 1) };
            let end = start + block_bytes;
            let mut covered = 0u64;
            for &(lo, hi) in spans {
                let (a, b) = (lo.max(start), hi.min(end));
                if a < b {
                    covered += b - a;
                }
            }
            if covered != 0 {
                if covered != block_bytes {
                    return Err(name::UNALIGNED);
                }
                match runs.last_mut() {
                    Some(last) if last.1 == x0 => last.1 = x1,
                    _ => runs.push((x0, x1)),
                }
            }
            x0 = x1;
        }
        let mut next = Vec::new();
        for run in runs {
            let i = match above.iter().find(|(k, _)| *k == run) {
                Some(&(_, i)) if out[i].y1 == y0 => {
                    out[i].y1 = y1;
                    i
                }
                _ => {
                    out.push(Px { x0: run.0, y0, x1: run.1, y1 });
                    out.len() - 1
                }
            };
            next.push((run, i));
        }
        above = next;
        y0 = y1;
    }
    out.sort();
    Ok(out)
}

/// The pieces a draw over `width` x `height` pixels is cut into by the non-resident rectangles of its depth plane (`z_rects`) and stencil plane
/// (`s_rects`) under `ask`, or None where no piece differs from the draw (no rectangle where a behaviour acts). A pixel where either plane's effect is
/// FAIL is in no piece; where a plane's is PASS the piece forces that plane's test to pass. Adjacent cells of equal class are merged. At most
/// [`MAX_PIECES`] pieces, else `target_prt_fault_rects_over_cap`. Cost: a grid of (rectangles x 2 + 1) squared cells.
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
    // (drop, z_pass, s_pass) of the cell whose top-left pixel is (x, y).
    let class = |x: u32, y: u32| -> (bool, bool, bool) {
        let z = z_rects.iter().any(|r| r.contains(x, y));
        let s = s_rects.iter().any(|r| r.contains(x, y));
        let drop = (z && ze == Effect::Fail) || (s && se == Effect::Fail);
        (drop, z && ze == Effect::Pass, s && se == Effect::Pass)
    };
    let mut out: Vec<Piece> = Vec::new();
    let mut open: Vec<usize> = Vec::new();
    for yw in ys.windows(2) {
        let (y0, y1) = (yw[0], yw[1]);
        if y0 == y1 {
            continue;
        }
        let mut row: Vec<Piece> = Vec::new();
        for xw in xs.windows(2) {
            let (x0, x1) = (xw[0], xw[1]);
            if x0 == x1 {
                continue;
            }
            let (drop, z_pass, s_pass) = class(x0, y0);
            if drop {
                continue;
            }
            match row.last_mut() {
                Some(last) if last.rect.x1 == x0 && last.z_pass == z_pass && last.s_pass == s_pass => last.rect.x1 = x1,
                _ => row.push(Piece { rect: Px { x0, y0, x1, y1 }, z_pass, s_pass }),
            }
        }
        let mut now = Vec::new();
        for p in row {
            let found = open.iter().copied().find(|&i| {
                let q = out[i];
                q.rect.y1 == y0 && q.rect.x0 == p.rect.x0 && q.rect.x1 == p.rect.x1 && q.z_pass == p.z_pass && q.s_pass == p.s_pass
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
    if out.len() > MAX_PIECES {
        return Err(name::OVER_CAP);
    }
    let mut fills = Vec::new();
    fills.extend(z_rects.iter().filter(|_| ze == Effect::One).map(|&rect| Fill { stencil: false, rect }));
    fills.extend(s_rects.iter().filter(|_| se == Effect::One).map(|&rect| Fill { stencil: true, rect }));
    if fills.len() > MAX_PIECES {
        return Err(name::OVER_CAP);
    }
    Ok(Some(Cut { pieces: out, fills }))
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
        // Only the dense route holds a page's value for every page (its memory is there); the sparse route's missing pages read zero and drop writes.
        let ask = Ask { fill_ok: e.dense.is_some() && e.sparse.is_none(), ..*ask };
        pieces_of(dl, e.samples, arena, layers, &ask)
    }
}

/// The pieces of a draw into a depth surface laid out as `dl`: each asked plane asks the arena for the non-resident spans of its guest range (the
/// image's route does not matter: the sparse record, the dense record and the plain image all leave the arena's mapping as the truth of what is
/// resident), turns them into rectangles (`nonresident_rects`), and the rectangles of the planes are cut into pieces (`pieces`). Layers must agree
/// on the rectangles (`target_prt_fault_layers_differ`).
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
    let m = layout.mips.first().ok_or(name::UNALIGNED)?;
    pieces(m.texel_w, m.texel_h, ask, &sets[0], &sets[1])
}
