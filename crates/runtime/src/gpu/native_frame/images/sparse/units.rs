//! The residency units of a sparse image, from the game's own map state (DRAFT-B, piece prtb2make). Pure: no device, no arena.
//!
//! What a unit is, and where it comes from (Vulkan, Sparse Resources; each quote is from the specification):
//! - A sparse image is bound in sparse image blocks of `VkSparseImageFormatProperties::imageGranularity` ("the width, height, and depth of the
//!   sparse image block in texels or compressed texel blocks"), and its mip tail is bound as an opaque region ("Binding the mip tail for any
//!   aspect must only be performed using VkSparseImageOpaqueMemoryBindInfo"). `imageMipTailFirstLod` is "the first mip level at which image
//!   subresources are included in the mip tail region"; with `SINGLE_MIPTAIL` "the image uses a single mip tail region for all array layers",
//!   without it the tail is per layer at `imageMipTailOffset + layer * imageMipTailStride`.
//! - A bind of image blocks names an offset and an extent: "The extent must be a multiple of the sparse image block dimensions, except when
//!   binding sparse image blocks along the edge of an image subresource". So a whole level (its blocks, the last row and column cut by the
//!   edge) is one legal bind, and so is one block.
//! - The game's side: a guest level (or a 64 KiB tile of it) lies at fixed bytes of the layer's slice (`NativeLayout::level_bytes`,
//!   `MipLayout::offset`); the game maps and unmaps whole memory ranges. A unit is resident exactly when all of its guest bytes are mapped (no
//!   byte in a non-resident span) and non-resident when all are unmapped. A unit that is part mapped, part not, cannot be bound or unbound as
//!   it is: the image is not made sparse (`prt_bind_granularity`, the dense route).
//!
//! The two kinds of unit, by what the device reports and what the layout is (no format list, no card key):
//! - Level in layer: level `m` of layer `y`, bound as one region from offset 0 to the level's edge.
//! - 64 KiB block: where the layout is a 64 KiB swizzle (`NativeLayout::block_log2` 16: every address bit of the in-tile offset lies below
//!   bit 16, so the 64 KiB tile `t` of a level holds exactly the elements of the tile's own `block_w` x `block_h` rectangle, only permuted
//!   inside it), and the device's `imageGranularity` is that same rectangle (`NativeLayout::block_w`, `block_h`, in elements, the unit the
//!   layout counts in: texels, or 4x4 compressed blocks), the tile and the device block cover the same texels and a map edge on a tile edge is a
//!   block edge. The tiles of a level are in row-major order (`NativeLayout::offset`: `block_base`). Any other combination keeps the level as
//!   its unit.
//!
//! - 3D images (volumes, piece prtb8vol): a volume is one level of one layer whose guest bytes are the thick layout's (`NativeLayout::thick`: 64 KiB
//!   blocks of `block_w` x `block_h` x `block_d` elements, a slab of `block_d` slices a run of whole blocks, `NativeLayout::offset_3d`). The device
//!   reports the 3D block shape of the format in `imageGranularity` (its `depth` is the third member: "the width, height, and depth of the sparse image
//!   block"); where it is exactly the layout's block (`block_mode`: the layout's own 64 KiB block and the device's block cover the same texels, and a
//!   map edge on a block edge is a device block edge) a unit is one block at (x, y) of z block `slab`, and its guest bytes are that 64 KiB. Any other
//!   block shape keeps the whole volume as the one unit, bound as every device block that covers every z slice (`place_of`). A volume's tail (the
//!   device puts the level in the mip tail when it is smaller than a block) is the same opaque tail as a 2D image's, over the whole volume's bytes.
//!
//! Per-frame cost: none (a creation-time walk, once per image: one binary search over the spans for a layer, and for a layer the spans cut, one
//! per unit of it). Draws and dispatches never run this.

use super::super::name;
use super::{FormatSparse, Part, Residency, Tail, Unit};
use crate::gpu::native_frame::detile::NativeLayout;

/// How much of a byte range the non-resident spans cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Span {
    None,
    All,
    Part,
}

/// The cover of `[lo, hi)` by `spans` (sorted by start, disjoint; adjacent ones may stay separate). One binary search and one step per span met.
fn cover(spans: &[(u64, u64)], lo: u64, hi: u64) -> Span {
    if lo >= hi {
        return Span::None;
    }
    let first = spans.partition_point(|s| s.1 <= lo);
    let mut covered = 0u64;
    for s in &spans[first..] {
        if s.0 >= hi {
            break;
        }
        covered += s.1.min(hi) - s.0.max(lo);
    }
    match covered {
        0 => Span::None,
        n if n >= hi - lo => Span::All,
        _ => Span::Part,
    }
}

/// The first level in the mip tail: `imageMipTailFirstLod`, or `levels` (no tail) when the device reports a tail of no bytes or one that starts
/// past the last level.
pub fn tail_first(fs: &FormatSparse, levels: u32) -> u32 {
    if fs.tail_size == 0 || fs.first_tail_lod >= levels { levels } else { fs.first_tail_lod }
}

/// Whether the layout's 64 KiB tiles are the device's blocks (see the module text): a tiled 64 KiB swizzle whose tile rectangle is the reported
/// `imageGranularity`, on a format whose blocks are the standard ones. A volume's tile is its thick block: `block_w` x `block_h` x `block_d`
/// elements of 64 KiB (`NativeLayout::thick`), and the device's depth is the third member of `imageGranularity`.
pub fn block_mode(layout: &NativeLayout, fs: &FormatSparse) -> bool {
    if layout.linear || layout.block_log2 != 16 || fs.nonstandard_block() {
        return false;
    }
    match &layout.thick {
        None => fs.granularity == [layout.block_w, layout.block_h, 1],
        Some(t) => fs.granularity == [layout.block_w, layout.block_h, t.block_d] && (u64::from(layout.block_w) * u64::from(layout.block_h) * u64::from(t.block_d)) << layout.elem_log2 == 1u64 << layout.block_log2,
    }
}

/// The bytes (offset within a layer's slice, length) a level occupies in guest memory: `NativeLayout::level_bytes`, and for a volume (one level) its
/// whole padded volume, the layout's `slice_size`. None for a level the layout does not size.
pub fn level_range(layout: &NativeLayout, level: u32) -> Option<(u64, u64)> {
    if layout.thick.is_some() {
        return (level == 0 && layout.mips.len() == 1).then_some((0, layout.slice_size));
    }
    layout.level_bytes(level)
}

/// Whether the layout names the guest bytes of its first level, so units can be formed over it (`level_range`).
pub fn forms_units(layout: &NativeLayout) -> bool {
    level_range(layout, 0).is_some()
}

/// How many 64 KiB tiles level `level` has along x, y and z (z is the slabs of a volume, 1 for a 2D layout).
fn tile_counts(layout: &NativeLayout, level: u32) -> Option<(u32, u32, u32)> {
    let m = layout.mips.get(level as usize)?;
    let (tx, ty) = (m.pitch / layout.block_w.max(1), m.padded_height / layout.block_h.max(1));
    let tz = layout.thick.as_ref().map_or(1, |t| t.padded_depth / t.block_d.max(1));
    Some((tx, ty, tz))
}

/// The first byte, inside the layer's slice, of tile (`bx`, `by`) of z block `bz` of level `level` (a 64 KiB block of `layout`): a 2D layout's tiles
/// are in row-major order from the level's offset (`off`); a volume's slab `bz` is `pitch * padded_height * block_d` elements, its blocks row-major in it
/// (`NativeLayout::offset_3d`). None for a tile outside the level.
fn tile_start(layout: &NativeLayout, level: u32, off: u64, bx: u32, by: u32, bz: u32) -> Option<u64> {
    let (tx, ty, tz) = tile_counts(layout, level)?;
    if bx >= tx || by >= ty || bz >= tz {
        return None;
    }
    let in_slab = (u64::from(by) * u64::from(tx) + u64::from(bx)) << layout.block_log2;
    match &layout.thick {
        None => Some(off + in_slab),
        Some(t) => {
            let m = &layout.mips[level as usize];
            let slab_bytes = (u64::from(m.pitch) * u64::from(m.padded_height) * u64::from(t.block_d)) << layout.elem_log2;
            Some(u64::from(bz) * slab_bytes + in_slab)
        }
    }
}

/// The byte ranges (inside a layer's slice) of the levels `from..levels`, sorted and merged (the levels of the layout's own tail share one block).
fn tail_ranges(layout: &NativeLayout, from: u32, levels: u32) -> Option<Vec<(u64, u64)>> {
    let mut v: Vec<(u64, u64)> = Vec::new();
    for l in from..levels {
        let (o, n) = level_range(layout, l)?;
        v.push((o, o + n));
    }
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for r in v {
        match out.last_mut() {
            Some(last) if r.0 <= last.1 => last.1 = last.1.max(r.1),
            _ => out.push(r),
        }
    }
    Some(out)
}

/// The state of a set of byte ranges (relative to `at`) against `spans`: Resident when no byte is non-resident, NonResident when every byte is,
/// else the cut (None).
fn state_of(spans: &[(u64, u64)], at: u64, ranges: &[(u64, u64)]) -> Option<Residency> {
    let (mut any_res, mut any_non) = (false, false);
    for r in ranges {
        match cover(spans, at + r.0, at + r.1) {
            Span::None => any_res = true,
            Span::All => any_non = true,
            Span::Part => return None,
        }
    }
    match (any_res, any_non) {
        (true, true) => None,
        (false, true) => Some(Residency::NonResident),
        _ => Some(Residency::Resident),
    }
}

/// The units of an image of `layers` layers and `levels` levels at guest `base`, and whether each holds memory, from `spans`, the guest byte
/// ranges the game has not mapped (`Arena::non_resident_spans`: sorted, disjoint, each cut to the image). Per layer: its levels below the device's
/// mip tail as units (a level, or its 64 KiB blocks, `block_mode`), then the tail as one [`Tail`] (with `SINGLE_MIPTAIL` one tail, `layer` 0, at
/// the end).
///
/// Errors, each a named dense route (never a refusal of a read):
/// - `prt_bind_granularity`: a unit (or a layer's tail) is part mapped, part not; or the layout does not say what bytes a level holds (a thick
///   volume), so no unit can be formed.
/// - `prt_sparse_single_miptail`: the format has `SINGLE_MIPTAIL` and the layers' tails differ in residency (one tail cannot be per layer).
///
/// Cost: one binary search over `spans` for each layer; a layer wholly mapped or wholly unmapped needs no more; a cut layer one per unit.
pub fn units_of(layout: &NativeLayout, base: u64, layers: u32, levels: u32, spans: &[(u64, u64)], fs: &FormatSparse) -> Result<Vec<(Part, Residency)>, &'static str> {
    let mut out: Vec<(Part, Residency)> = Vec::new();
    if layers == 0 || levels == 0 {
        return Ok(out);
    }
    let tf = tail_first(fs, levels);
    let tail = if tf < levels { Some(tail_ranges(layout, tf, levels).ok_or(name::PRT_BIND_GRANULARITY)?) } else { None };
    let blocks = block_mode(layout, fs);
    let mut tails: Vec<Residency> = Vec::new();
    for layer in 0..layers {
        let at = base + layer as u64 * layout.slice_size;
        // One search settles a layer that is wholly mapped or wholly unmapped.
        let whole = match cover(spans, at, at + layout.slice_size) {
            Span::None => Some(Residency::Resident),
            Span::All => Some(Residency::NonResident),
            Span::Part => None,
        };
        for level in 0..tf {
            let (off, len) = level_range(layout, level).ok_or(name::PRT_BIND_GRANULARITY)?;
            let m = &layout.mips[level as usize];
            let (tx, ty, tz) = if blocks && m.tail.is_none() { tile_counts(layout, level).ok_or(name::PRT_BIND_GRANULARITY)? } else { (1, 1, 1) };
            if u64::from(tx) * u64::from(ty) * u64::from(tz) > 1 {
                for bz in 0..tz {
                    for by in 0..ty {
                        for bx in 0..tx {
                            let lo = tile_start(layout, level, off, bx, by, bz).ok_or(name::PRT_BIND_GRANULARITY)?;
                            let r = match whole {
                                Some(r) => r,
                                None => state_of(spans, at, &[(lo, lo + (1u64 << layout.block_log2))]).ok_or(name::PRT_BIND_GRANULARITY)?,
                            };
                            out.push((Part::Unit(Unit { layer, level, block: Some((bx, by)), slab: bz }), r));
                        }
                    }
                }
            } else {
                let r = match whole {
                    Some(r) => r,
                    None => state_of(spans, at, &[(off, off + len)]).ok_or(name::PRT_BIND_GRANULARITY)?,
                };
                out.push((Part::Unit(Unit { layer, level, block: None, slab: 0 }), r));
            }
        }
        if let Some(ranges) = &tail {
            let r = match whole {
                Some(r) => r,
                None => state_of(spans, at, ranges).ok_or(name::PRT_BIND_GRANULARITY)?,
            };
            if fs.single_miptail() {
                tails.push(r);
            } else {
                out.push((Part::Tail(Tail { layer }), r));
            }
        }
    }
    if tail.is_some() && fs.single_miptail() {
        // One tail for every layer: it holds memory when the layers' tails do, and the layers must agree.
        if tails.iter().any(|r| *r != tails[0]) {
            return Err(name::PRT_SPARSE_SINGLE_MIPTAIL);
        }
        out.push((Part::Tail(Tail { layer: 0 }), tails[0]));
    }
    Ok(out)
}

/// The guest bytes of `part` as one contiguous `[start, end)` (a level of a layer; a 64 KiB tile of one in `block_mode`; the hull of a layer's mip tail
/// levels, layer 0's with `SINGLE_MIPTAIL`): the change feed meets a map range against it. None for a part outside the image or a layout that does not
/// say what bytes a level holds. Cost: a few additions.
pub fn guest_extent(layout: &NativeLayout, base: u64, levels: u32, fs: &FormatSparse, block_mode: bool, part: Part) -> Option<(u64, u64)> {
    match part {
        Part::Unit(u) => {
            let at = base + u64::from(u.layer) * layout.slice_size;
            let (off, len) = level_range(layout, u.level)?;
            match u.block {
                None if u.slab == 0 => Some((at + off, at + off + len)),
                Some((bx, by)) if block_mode => {
                    let lo = at + tile_start(layout, u.level, off, bx, by, u.slab)?;
                    Some((lo, lo + (1u64 << layout.block_log2)))
                }
                _ => None,
            }
        }
        Part::Tail(t) => {
            let tf = tail_first(fs, levels);
            let ranges = tail_ranges(layout, tf, levels)?;
            let at = base + u64::from(t.layer) * layout.slice_size;
            Some((at + ranges.first()?.0, at + ranges.last()?.1))
        }
    }
}

/// The levels the part `part` holds, as `(first, last)`: a level for a unit, the levels from the tail's first for a tail.
pub fn part_levels(fs: &FormatSparse, levels: u32, part: Part) -> (u32, u32) {
    match part {
        Part::Unit(u) => (u.level, u.level),
        Part::Tail(_) => (tail_first(fs, levels), levels.saturating_sub(1)),
    }
}

/// Which levels of which layers hold memory: for the upload, which regions are copied (a write to a non-resident region is discarded, so it is
/// not made) and the ledger's per-layer view. A level of a layer is resident when any unit that holds it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelMask {
    levels: u32,
    layers: u32,
    bits: Vec<bool>,
}

impl LevelMask {
    /// The mask of `units` (`units_of`) for an image of `layers` x `levels`.
    pub fn of(units: &[(Part, Residency)], layers: u32, levels: u32, fs: &FormatSparse) -> LevelMask {
        let tf = tail_first(fs, levels);
        let mut bits = vec![false; layers as usize * levels as usize];
        let at = |layer: u32, level: u32| layer as usize * levels as usize + level as usize;
        for (part, r) in units {
            if *r != Residency::Resident {
                continue;
            }
            match part {
                Part::Unit(u) => {
                    if u.layer < layers && u.level < levels {
                        bits[at(u.layer, u.level)] = true;
                    }
                }
                Part::Tail(t) => {
                    let from = if fs.single_miptail() { 0 } else { t.layer };
                    let to = if fs.single_miptail() { layers } else { (t.layer + 1).min(layers) };
                    for layer in from..to {
                        for level in tf..levels {
                            bits[at(layer, level)] = true;
                        }
                    }
                }
            }
        }
        LevelMask { levels, layers, bits }
    }
    /// Level `level` of layer `layer` holds memory (false past the image).
    pub fn resident(&self, layer: u32, level: u32) -> bool {
        layer < self.layers && level < self.levels && self.bits[layer as usize * self.levels as usize + level as usize]
    }
    /// Any of the levels `lo..=hi` of layer `layer` holds memory.
    pub fn layer_any(&self, layer: u32, lo: u32, hi: u32) -> bool {
        (lo..=hi).any(|l| self.resident(layer, l))
    }
}

/// The size of a level of the layout as a bind sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelGeom {
    /// The level's size in texels (`MipLayout::texel_w`, `texel_h`).
    pub texel_w: u32,
    pub texel_h: u32,
    /// The level's size in the layout's elements (texels, or 4x4 compressed blocks): `imageGranularity` counts in these.
    pub width: u32,
    pub height: u32,
    /// The level's depth in slices: 1 for a 2D image's level, the volume's depth for a 3D image's one level (`Thick::depth`).
    pub depth: u32,
}

impl LevelGeom {
    pub fn of(layout: &NativeLayout) -> Vec<LevelGeom> {
        let depth = layout.thick.as_ref().map_or(1, |t| t.depth);
        layout.mips.iter().map(|m| LevelGeom { texel_w: m.texel_w, texel_h: m.texel_h, width: m.width, height: m.height, depth }).collect()
    }
}

/// Where a bind of a unit goes in the image (`VkSparseImageMemoryBind`: subresource, offset and extent in texels) and how much memory it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Image blocks of `array_layer`, `mip_level`: `offset` and `extent` in texels, x y z (an edge block's extent ends at the level's edge; z is 0 and 1
    /// for a 2D image), `bytes` of memory (a multiple of the sparse block size, `VkMemoryRequirements::alignment`: "the sparse block size in bytes for
    /// sparse buffers and fully-resident images").
    Blocks { mip_level: u32, array_layer: u32, offset: [u32; 3], extent: [u32; 3], bytes: u64 },
    /// The mip tail (`VkSparseImageOpaqueMemoryBind`): `resource_offset` (`FormatSparse::tail_offset_of`) and `bytes` (`imageMipTailSize`).
    Opaque { resource_offset: u64, bytes: u64 },
}

/// Where `part` goes, for `fs`, `geom` (the layout's levels), `block_bytes` (the sparse block size in bytes) and `compressed` (the layout's elements are
/// 4x4 texel blocks). None for a part outside the image or whose tail offset overflows.
pub fn place_of(part: Part, fs: &FormatSparse, geom: &[LevelGeom], block_bytes: u64, compressed: bool, block_mode: bool) -> Option<Place> {
    let tex = if compressed { 4u32 } else { 1u32 };
    match part {
        Part::Tail(t) => Some(Place::Opaque { resource_offset: fs.tail_offset_of(t.layer)?, bytes: fs.tail_size }),
        Part::Unit(u) => {
            let g = geom.get(u.level as usize)?;
            let (gx, gy, gz) = (fs.granularity[0].max(1), fs.granularity[1].max(1), fs.granularity[2].max(1));
            match u.block {
                Some((bx, by)) if block_mode => {
                    // The block's corner and size in texels (`imageGranularity` counts elements; only x and y are 4x4 blocks of a compressed layout).
                    let (ox, oy, oz) = (bx.checked_mul(gx)?.checked_mul(tex)?, by.checked_mul(gy)?.checked_mul(tex)?, u.slab.checked_mul(gz)?);
                    if ox >= g.texel_w || oy >= g.texel_h || oz >= g.depth.max(1) {
                        return None;
                    }
                    let (ex, ey, ez) = ((gx * tex).min(g.texel_w - ox), (gy * tex).min(g.texel_h - oy), gz.min(g.depth.max(1) - oz));
                    Some(Place::Blocks { mip_level: u.level, array_layer: u.layer, offset: [ox, oy, oz], extent: [ex, ey, ez], bytes: block_bytes })
                }
                Some(_) => None,
                // A whole level (of a volume: every z slice of it) is every device block that covers it.
                None if u.slab == 0 => {
                    let n = u64::from(g.width.div_ceil(gx)) * u64::from(g.height.div_ceil(gy)) * u64::from(g.depth.max(1).div_ceil(gz));
                    Some(Place::Blocks { mip_level: u.level, array_layer: u.layer, offset: [0, 0, 0], extent: [g.texel_w, g.texel_h, g.depth.max(1)], bytes: n * block_bytes })
                }
                None => None,
            }
        }
    }
}

impl Place {
    /// The memory the bind takes.
    pub fn bytes(&self) -> u64 {
        match self {
            Place::Blocks { bytes, .. } | Place::Opaque { bytes, .. } => *bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::detile::{NativeLayout, Pipes, SurfaceDesc};
    use ash::vk;

    const BC1: u16 = 170;
    const BC3: u16 = 174;
    const D32: u16 = 22;

    fn layout(sw: u32, format: u16, w: u32, h: u32, levels: u32, slices: u32) -> NativeLayout {
        NativeLayout::new_evidence(&SurfaceDesc { sw_mode: sw, format, width: w, height: h, levels, slices, linear_pitch: None }, Pipes::NonRbPlus { pipes_log2: 4 }).expect("layout")
    }

    fn fs(g: [u32; 2], flags: vk::SparseImageFormatFlags, first: u32, tail_size: u64, stride: u64) -> FormatSparse {
        FormatSparse { granularity: [g[0], g[1], 1], flags, first_tail_lod: first, tail_size, tail_offset: 0x100_0000, tail_stride: stride }
    }
    const NONE: vk::SparseImageFormatFlags = vk::SparseImageFormatFlags::empty();
    const BASE: u64 = 0x10_8a50_0000;

    /// The unmapped layers `first..layers` of an image whose slice is `slice` bytes: one span.
    fn spans_from(first: u32, layers: u32, slice: u64) -> Vec<(u64, u64)> {
        vec![(BASE + first as u64 * slice, BASE + layers as u64 * slice)]
    }

    fn count(u: &[(Part, Residency)], r: Residency) -> usize {
        u.iter().filter(|x| x.1 == r).count()
    }

    /// The BC3 1024 pool of the games' texture pools (11 levels, slice 0x160000, 256 layers, 64 KiB swizzle): the device blocks are 64x64 elements, the tail from level 3.
    fn bc3_1024() -> (NativeLayout, FormatSparse) {
        let l = layout(9, BC3, 1024, 1024, 11, 256);
        assert_eq!(l.slice_size, 0x16_0000);
        (l, fs([64, 64], NONE, 3, 0x1_0000, 0x1_0000))
    }

    #[test]
    fn a_whole_slot_pool_binds_its_resident_layers_and_leaves_the_rest_unbound() {
        // 256 layers, 24 mapped: layers 0..24 resident, 24..256 one unmapped span.
        let (l, f) = bc3_1024();
        let u = units_of(&l, BASE, 256, 11, &spans_from(24, 256, l.slice_size), &f).unwrap();
        // Per layer: level 0 as 16 blocks, level 1 as 4 blocks, level 2 as one level unit (one block), and the tail.
        let per_layer = 16 + 4 + 1 + 1;
        assert_eq!(u.len(), 256 * per_layer);
        assert_eq!(count(&u, Residency::Resident), 24 * per_layer);
        assert_eq!(count(&u, Residency::NonResident), 232 * per_layer);
        // Layers 0..24 are exactly the resident ones.
        for (p, r) in &u {
            let layer = match p {
                Part::Unit(x) => x.layer,
                Part::Tail(t) => t.layer,
            };
            assert_eq!(*r == Residency::Resident, layer < 24, "{p:?}");
        }
        // The mask agrees: every level of a resident layer, none of a non-resident one.
        let m = LevelMask::of(&u, 256, 11, &f);
        assert!((0..11).all(|v| m.resident(23, v)) && (0..11).all(|v| !m.resident(24, v)) && !m.resident(256, 0));
    }

    #[test]
    fn a_middle_hole_unbinds_exactly_the_freed_slots() {
        // The 4-2 shape: layers 0..134 mapped, 134 and 135 freed, 136..138 mapped, the rest unmapped.
        let (l, f) = bc3_1024();
        let s = l.slice_size;
        let spans = vec![(BASE + 134 * s, BASE + 136 * s), (BASE + 138 * s, BASE + 256 * s)];
        let u = units_of(&l, BASE, 256, 11, &spans, &f).unwrap();
        let non: std::collections::BTreeSet<u32> = u
            .iter()
            .filter(|x| x.1 == Residency::NonResident)
            .map(|x| match x.0 {
                Part::Unit(v) => v.layer,
                Part::Tail(t) => t.layer,
            })
            .collect();
        assert_eq!(non, (134..256).filter(|x| !(136..138).contains(x)).collect());
        let m = LevelMask::of(&u, 256, 11, &f);
        assert!(m.resident(136, 0) && m.resident(137, 10) && !m.resident(134, 0) && !m.resident(135, 3) && m.resident(133, 0));
    }

    #[test]
    fn a_pool_that_is_all_tail_has_one_tail_per_layer() {
        // BC3 128: the whole slice (0x10000) is the layout's tail block and the device's tail (first level 0).
        let l = layout(9, BC3, 128, 128, 8, 256);
        assert_eq!(l.slice_size, 0x1_0000);
        let f = fs([64, 64], NONE, 0, 0x1_0000, 0x1_0000);
        let u = units_of(&l, BASE, 256, 8, &spans_from(24, 256, l.slice_size), &f).unwrap();
        assert_eq!(u.len(), 256);
        assert!(u.iter().all(|x| matches!(x.0, Part::Tail(_))));
        assert_eq!(count(&u, Residency::Resident), 24);
        // Each layer's tail is at imageMipTailOffset + layer * stride.
        assert_eq!((f.tail_offset_of(0), f.tail_offset_of(255)), (Some(0x100_0000), Some(0x100_0000 + 255 * 0x1_0000)));
        // The mask: a level of a resident layer is resident through its tail.
        let m = LevelMask::of(&u, 256, 8, &f);
        assert!(m.resident(23, 7) && !m.resident(24, 0));
    }

    #[test]
    fn a_pool_with_no_resident_layer_has_every_unit_non_resident() {
        let l = layout(9, BC3, 128, 128, 8, 64);
        let f = fs([64, 64], NONE, 0, 0x1_0000, 0x1_0000);
        let u = units_of(&l, BASE, 64, 8, &spans_from(0, 64, l.slice_size), &f).unwrap();
        assert_eq!((u.len(), count(&u, Residency::NonResident)), (64, 64));
        let m = LevelMask::of(&u, 64, 8, &f);
        assert!(!m.layer_any(0, 0, 7));
    }

    #[test]
    fn a_map_edge_inside_a_block_is_a_bind_granularity_fallback() {
        let (l, f) = bc3_1024();
        // The unmapped span of layer 3 starts 4 KiB into level 0's second block (level 0 starts at offset 0x20000 after the tail block... the cut is inside a 64 KiB tile).
        let (off, _) = l.level_bytes(0).unwrap();
        let cut = BASE + 3 * l.slice_size + off + 0x1_0000 + 0x1000;
        let spans = vec![(cut, BASE + 4 * l.slice_size)];
        assert_eq!(units_of(&l, BASE, 256, 11, &spans, &f), Err("prt_bind_granularity"));
        // The same span moved onto the tile edge is whole blocks: no error, and the tiles before it stay resident.
        let edge = BASE + 3 * l.slice_size + off + 0x1_0000;
        let u = units_of(&l, BASE, 256, 11, &[(edge, BASE + 4 * l.slice_size)], &f).unwrap();
        let blocks = |layer: u32, r: Residency| u.iter().filter(|x| x.1 == r && matches!(x.0, Part::Unit(v) if v.layer == layer && v.level == 0)).count();
        assert_eq!((blocks(3, Residency::Resident), blocks(3, Residency::NonResident)), (1, 15));
        // A cut inside a layer's tail is a cut too.
        let tail_cut = BASE + 5 * l.slice_size + 0x2000;
        assert_eq!(units_of(&l, BASE, 256, 11, &[(tail_cut, tail_cut + 0x100)], &f), Err("prt_bind_granularity"));
    }

    #[test]
    fn without_a_matching_block_shape_the_level_is_the_unit() {
        let (l, _) = bc3_1024();
        // A device whose block is not the layout's tile (here 32x64 elements) keeps whole levels as units; a cut inside a level is then a cut.
        let f = fs([32, 64], NONE, 3, 0x1_0000, 0x1_0000);
        assert!(!block_mode(&l, &f));
        let u = units_of(&l, BASE, 4, 11, &[], &f).unwrap();
        assert_eq!(u.len(), 4 * (3 + 1));
        assert!(u.iter().all(|x| matches!(x.0, Part::Tail(_) | Part::Unit(Unit { block: None, .. }))));
        let (off, _) = l.level_bytes(0).unwrap();
        let cut = BASE + off + 0x1_0000;
        assert_eq!(units_of(&l, BASE, 4, 11, &[(cut, cut + 0x1_0000)], &f), Err("prt_bind_granularity"));
        // The same device with the nonstandard flag is never block mode even on the layout's own rectangle.
        assert!(!block_mode(&l, &fs([64, 64], vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE, 3, 0x1_0000, 0x1_0000)));
        assert!(block_mode(&l, &fs([64, 64], NONE, 3, 0x1_0000, 0x1_0000)));
    }

    #[test]
    fn a_single_miptail_with_layers_that_differ_is_named() {
        let l = layout(9, BC3, 128, 128, 8, 8);
        let f = fs([64, 64], vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0, 0x1_0000, 0);
        // Layers 0..4 mapped, 4..8 not: one tail cannot be both.
        assert_eq!(units_of(&l, BASE, 8, 8, &spans_from(4, 8, l.slice_size), &f), Err("prt_sparse_single_miptail"));
        // All mapped: one tail, layer 0, resident. All unmapped: one tail, non-resident.
        let all = units_of(&l, BASE, 8, 8, &[], &f).unwrap();
        assert_eq!(all, vec![(Part::Tail(Tail { layer: 0 }), Residency::Resident)]);
        let none = units_of(&l, BASE, 8, 8, &spans_from(0, 8, l.slice_size), &f).unwrap();
        assert_eq!(none, vec![(Part::Tail(Tail { layer: 0 }), Residency::NonResident)]);
        // The mask: a resident single tail holds every level of every layer.
        let m = LevelMask::of(&all, 8, 8, &f);
        assert!((0..8).all(|y| (0..8).all(|v| m.resident(y, v))));
        // Layers that differ below the tail but agree in the tail are not the single-tail case: the units differ, the one tail does not.
        let l2 = layout(9, BC3, 1024, 1024, 11, 4);
        let f2 = fs([64, 64], vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 3, 0x1_0000, 0);
        let (off0, _) = l2.level_bytes(0).unwrap();
        let s = BASE + 2 * l2.slice_size + off0;
        let u = units_of(&l2, BASE, 4, 11, &[(s, s + 0x1_0000)], &f2).unwrap();
        assert!(u.iter().any(|x| x.1 == Residency::NonResident && matches!(x.0, Part::Unit(v) if v.layer == 2)));
        assert_eq!(u.iter().filter(|x| matches!(x.0, Part::Tail(_))).count(), 1);
    }

    #[test]
    fn a_depth_array_in_a_24_mode_is_one_unit_per_block() {
        // D32 1024, one level, 80 layers, slice 0x400000 (64 blocks of 128x128 texels): 16 mapped layers, the rest unmapped.
        let l = layout(24, D32, 1024, 1024, 1, 80);
        assert_eq!(l.slice_size, 0x40_0000);
        let f = fs([128, 128], NONE, 1, 0, 0);
        assert!(block_mode(&l, &f));
        let u = units_of(&l, BASE, 80, 1, &spans_from(16, 80, l.slice_size), &f).unwrap();
        assert_eq!(u.len(), 80 * 64);
        assert_eq!(count(&u, Residency::Resident), 16 * 64);
        // No tail (size 0): no tail unit.
        assert!(u.iter().all(|x| matches!(x.0, Part::Unit(_))));
    }

    #[test]
    fn the_cube_array_pool_is_whole_layers_too() {
        // BC1 128 with 8 levels: 192 layers of 0x10000 (a whole-tail image), 12 mapped.
        let l = layout(9, BC1, 128, 128, 8, 192);
        assert_eq!(l.slice_size, 0x1_0000);
        let f = fs([128, 64], NONE, 0, 0x1_0000, 0x1_0000);
        let u = units_of(&l, BASE, 192, 8, &spans_from(12, 192, l.slice_size), &f).unwrap();
        assert_eq!((u.len(), count(&u, Residency::Resident)), (192, 12));
    }

    #[test]
    fn adjacent_spans_and_no_spans_are_the_same_as_one_span() {
        let (l, f) = bc3_1024();
        let s = l.slice_size;
        let one = units_of(&l, BASE, 8, 11, &[(BASE + 4 * s, BASE + 8 * s)], &f).unwrap();
        let two = units_of(&l, BASE, 8, 11, &[(BASE + 4 * s, BASE + 6 * s), (BASE + 6 * s, BASE + 8 * s)], &f).unwrap();
        assert_eq!(one, two);
        let none = units_of(&l, BASE, 8, 11, &[], &f).unwrap();
        assert!(none.iter().all(|x| x.1 == Residency::Resident));
        assert_eq!(units_of(&l, BASE, 0, 11, &[], &f), Ok(Vec::new()));
    }

    #[test]
    fn a_volume_layout_forms_units_over_its_whole_volume() {
        // 32x32x16 of 4-byte elements is one 64 KiB block: one unit, the whole volume (the full set is in `tests::sparse_volume`).
        let l = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 32, height: 32, levels: 1, slices: 16, linear_pitch: None }).unwrap();
        assert!(forms_units(&l) && level_range(&l, 0) == Some((0, l.slice_size)) && level_range(&l, 1).is_none());
        let f = FormatSparse { granularity: [32, 32, 16], flags: NONE, first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        assert_eq!(units_of(&l, BASE, 1, 1, &[], &f), Ok(vec![(Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 }), Residency::Resident)]));
        // A 2D layout's level range is its own.
        let l2 = layout(9, BC3, 128, 128, 8, 4);
        assert_eq!(level_range(&l2, 3), l2.level_bytes(3));
    }

    #[test]
    fn the_places_of_units_are_the_blocks_and_the_tail_of_the_format() {
        let (l, f) = bc3_1024();
        let g = LevelGeom::of(&l);
        let bb = 0x1_0000;
        // Level 0, block (2, 1): offset in texels (compressed blocks of 4), a whole block.
        let p = place_of(Part::Unit(Unit { layer: 5, level: 0, block: Some((2, 1)), slab: 0 }), &f, &g, bb, true, true).unwrap();
        assert_eq!(p, Place::Blocks { mip_level: 0, array_layer: 5, offset: [512, 256, 0], extent: [256, 256, 1], bytes: bb });
        // Level 1 (128x128 blocks wide... 512 texels): the whole level is 4 blocks of memory.
        let p = place_of(Part::Unit(Unit { layer: 0, level: 1, block: None, slab: 0 }), &f, &g, bb, true, true).unwrap();
        assert_eq!(p, Place::Blocks { mip_level: 1, array_layer: 0, offset: [0, 0, 0], extent: [512, 512, 1], bytes: 4 * bb });
        // Level 2: 256 texels = 64 blocks: one block of memory, though the level is exactly one block.
        let p = place_of(Part::Unit(Unit { layer: 0, level: 2, block: None, slab: 0 }), &f, &g, bb, true, true).unwrap();
        assert_eq!(p, Place::Blocks { mip_level: 2, array_layer: 0, offset: [0, 0, 0], extent: [256, 256, 1], bytes: bb });
        // The tail of layer 7: at the offset plus seven strides, size from the format.
        assert_eq!(place_of(Part::Tail(Tail { layer: 7 }), &f, &g, bb, true, true), Some(Place::Opaque { resource_offset: 0x100_0000 + 7 * 0x1_0000, bytes: 0x1_0000 }));
        // A block past the level, a block without block mode, and a level past the chain are none.
        assert_eq!(place_of(Part::Unit(Unit { layer: 0, level: 2, block: Some((1, 0)), slab: 0 }), &f, &g, bb, true, true), None);
        assert_eq!(place_of(Part::Unit(Unit { layer: 0, level: 0, block: Some((0, 0)), slab: 0 }), &f, &g, bb, true, false), None);
        assert_eq!(place_of(Part::Unit(Unit { layer: 0, level: 99, block: None, slab: 0 }), &f, &g, bb, true, true), None);
    }

    #[test]
    fn an_edge_block_ends_at_the_level_edge() {
        // 192x192 BC3 level 0 is 48x48 blocks; the device blocks of 32x32 blocks cut the right and bottom blocks at the edge.
        let f = fs([32, 32], NONE, 1, 0x1_0000, 0x1_0000);
        let g = [LevelGeom { texel_w: 192, texel_h: 192, width: 48, height: 48, depth: 1 }];
        let p = place_of(Part::Unit(Unit { layer: 0, level: 0, block: Some((1, 1)), slab: 0 }), &f, &g, 0x1_0000, true, true).unwrap();
        assert_eq!(p, Place::Blocks { mip_level: 0, array_layer: 0, offset: [128, 128, 0], extent: [64, 64, 1], bytes: 0x1_0000 });
    }

    #[test]
    fn the_cover_counts_bytes_not_spans() {
        let s = [(0x10u64, 0x20), (0x20, 0x30), (0x50, 0x60)];
        assert_eq!((cover(&s, 0x10, 0x30), cover(&s, 0x0, 0x10), cover(&s, 0x18, 0x40), cover(&s, 0x30, 0x50), cover(&s, 0x55, 0x58), cover(&s, 0x5, 0x5)), (Span::All, Span::None, Span::Part, Span::None, Span::All, Span::None));
    }

    #[test]
    fn the_tail_starts_where_the_device_says_and_never_past_the_chain() {
        assert_eq!(tail_first(&fs([64, 64], NONE, 3, 0x1_0000, 0), 11), 3);
        assert_eq!(tail_first(&fs([64, 64], NONE, 3, 0, 0), 11), 11, "a tail of no bytes is no tail");
        assert_eq!(tail_first(&fs([64, 64], NONE, 11, 0x1_0000, 0), 11), 11);
    }
}
