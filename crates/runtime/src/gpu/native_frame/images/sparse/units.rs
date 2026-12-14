//! The residency units of a sparse image, from the game's own map state (DRAFT-B, piece prtb2make). Pure: no device, no arena.
//!
//! What a unit is, and where it comes from (Vulkan, Sparse Resources; each quote is from the specification):
//! - A sparse image is bound in sparse image blocks of `VkSparseImageFormatProperties::imageGranularity` ("the width, height, and depth of the
//!   sparse image block in texels"), and its mip tail is bound as an opaque region ("Binding the mip tail for any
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
//!   inside it), and the device's `imageGranularity` is that same rectangle after converting `NativeLayout::block_w` and `block_h` from guest
//!   elements (texels or 4x4 compressed blocks) to texels, a map edge on a tile edge is a
//!   block edge. The tiles of a level are in row-major order (`NativeLayout::offset`: `block_base`). Any other combination keeps the level as
//!   its unit.
//!
//! Other aspects (piece prtb8ds): `vkGetImageSparseMemoryRequirements` has one entry for each aspect the device separates. The first entry's units are the
//! above. A depth image's stencil plane lies in memory of its own (one byte a texel): under an entry of its own it has units of its own over its own layout
//! (`Part::Stencil`, `Part::StencilTail`, [`units_of_planes`]); under one shared depth and stencil entry a block holds both aspects, so a part is resident
//! only when both planes' bytes are. The metadata aspect has no guest bytes: "All metadata is reported in the mip tail region of the metadata aspect" and
//! "All metadata must be bound prior to device use of the sparse image", so its parts ([`meta_parts`]) are resident from the image's creation.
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
use rdna::seal::{Evaluation, EvaluationPolicy, Off};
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
        None => {
            let Some(base) = layout.mips.first() else { return false };
            // Only the guest layout counts BC elements. A 1x1 image needs no tile subdivision.
            let texels_per_element = if base.width < base.texel_w || base.height < base.texel_h { 4 } else { 1 };
            let [gx, gy, _] = fs.granularity;
            let same_tile = fs.granularity == [layout.block_w * texels_per_element, layout.block_h * texels_per_element, 1];
            if !same_tile || texels_per_element == 1 || (base.texel_w.is_power_of_two() && base.texel_h.is_power_of_two()) {
                return same_tile;
            }
            // Guest mip padding can include a tile beyond the Vulkan mip's floor-sized extent.
            // In that case track whole levels so the map feed never generates a bind outside the image.
            (0..tail_first(fs, layout.mips.len() as u32)).all(|level| {
                let m = &layout.mips[level as usize];
                let [w, h, _] = super::bindcheck::level_extent([base.texel_w, base.texel_h, 1], level);
                m.tail.is_some() || (m.pitch / layout.block_w == w.div_ceil(gx) && m.padded_height / layout.block_h == h.div_ceil(gy))
            })
        },
        Some(t) => fs.granularity == [layout.block_w, layout.block_h, t.block_d] && (u64::from(layout.block_w) * u64::from(layout.block_h) * u64::from(t.block_d)) << layout.elem_log2 == 1u64 << layout.block_log2,
    }
}

/// The bytes (offset within a layer's slice, length) a level occupies in guest memory: `NativeLayout::level_bytes`, and for a volume (one level) or a
/// multisampled surface (one level of every fragment plane, `NativeLayout::for_game_msaa`) its whole padded slice, the layout's `slice_size`. None for a
/// level the layout does not size.
///
/// A multisampled surface's 64 KiB tiles are the units' blocks as a 2D layout's are (`msaa.rs` rule 4: `blkIdx = yb * (pitch / blockWidth) + xb`, the
/// block `blkIdx << 16` bytes in, row-major from the slice's first byte, a tile holding every fragment of its own `block_w` x `block_h` pixels), and the
/// device's block is a rectangle of texels (Vulkan, `VkSparseImageFormatProperties::imageGranularity`: "the width, height, and depth of the sparse image
/// block in texels"; a texel of a multisampled image is all of its samples). So where the device's block for the image's sample
/// count is exactly the tile's pixel rectangle (`block_mode`, from the device's own entry for the count) a map edge on a tile edge is a block edge, and
/// `tile_start` applies to it unchanged; any other block shape keeps the whole level as the one unit, as for a 2D image.
pub fn level_range(layout: &NativeLayout, level: u32) -> Option<(u64, u64)> {
    if layout.thick.is_some() || layout.msaa.is_some() {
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
pub(in crate::gpu::native_frame) fn state_of(spans: &[(u64, u64)], at: u64, ranges: &[(u64, u64)]) -> Option<Residency> {
    evaluate_state_of(&mut rdna::seal::Evaluation::<rdna::seal::Off>::off(), spans, at, ranges)
}

#[inline]
fn decide_state_of<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    spans: &[(u64, u64)],
    at: u64,
    ranges: &[(u64, u64)],
) -> Option<Residency> {
    let (mut any_res, mut any_non) = (false, false);
    for r in ranges {
        match cover(spans, at + r.0, at + r.1) {
            Span::None => any_res = true,
            Span::All => any_non = true,
            Span::Part => return rdna::decide!(P, evaluation, "image.map.unit.cut", None),
        }
    }
    match (any_res, any_non) {
        (true, true) => rdna::decide!(P, evaluation, "image.map.unit.split", None),
        (false, true) => rdna::decide!(P, evaluation, "image.map.unit.nonresident", Some(Residency::NonResident)),
        _ => rdna::decide!(P, evaluation, "image.map.unit.resident", Some(Residency::Resident)),
    }
}

#[inline]
pub(in crate::gpu::native_frame) fn evaluate_state_of<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    spans: &[(u64, u64)],
    at: u64,
    ranges: &[(u64, u64)],
) -> Option<Residency> {
    let result = decide_state_of(evaluation, spans, at, ranges);
    rdna::consume_decision!(P, evaluation, "image.map.unit.consume", result)
}

/// The units of an image of `layers` layers and `levels` levels at guest `base`, and whether each holds memory, from `spans`, the guest byte
/// ranges the game has not mapped (`Arena::non_resident_spans`: sorted, disjoint, each cut to the image). Per layer: its levels below the device's
/// mip tail as units (a level, or its 64 KiB blocks, `block_mode`), then the tail as one [`Tail`] (with `SINGLE_MIPTAIL` one tail, `layer` 0, at
/// the end).
///
/// Errors, each a named dense route (never a refusal of a read):
/// - `prt_bind_granularity`: a unit (or a layer's tail) is part mapped, part not; or the layout does not say what bytes a level holds (a thick
///   volume), so no unit can be formed.
///
/// The default plan has no per-layer uploads. It requires every layer of a shared region to agree.
///
/// Cost: one binary search over `spans` for each layer; a layer wholly mapped or wholly unmapped needs no more; a cut layer one per unit.
pub fn units_of(layout: &NativeLayout, base: u64, layers: u32, levels: u32, spans: &[(u64, u64)], fs: &FormatSparse) -> Result<Vec<(Part, Residency)>, &'static str> {
    units_of_with(layout, base, layers, levels, spans, fs, block_mode(layout, fs))
}

/// [`units_of`] with the unit kind given: `blocks` true forms a unit per 64 KiB block of a level ([`block_mode`]), false makes every level one unit.
pub fn units_of_with(layout: &NativeLayout, base: u64, layers: u32, levels: u32, spans: &[(u64, u64)], fs: &FormatSparse, blocks: bool) -> Result<Vec<(Part, Residency)>, &'static str> {
    let mut out: Vec<(Part, Residency)> = Vec::new();
    if layers == 0 || levels == 0 {
        return Ok(out);
    }
    if fs.granularity.contains(&0) || layout.slice_size == 0
        || layout.slice_size.checked_mul(u64::from(layers)).and_then(|len| base.checked_add(len)).is_none()
    {
        return Err(name::PRT_BIND_GRANULARITY);
    }
    let tf = tail_first(fs, levels);
    let tail = if tf < levels { Some(tail_ranges(layout, tf, levels).ok_or(name::PRT_BIND_GRANULARITY)?) } else { None };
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

/// One physical region, only for an explicitly tracked, read-only array wholly in the tail.
/// A layer must be wholly present or wholly absent. Its texels are refreshed by sparse_remap.
pub(super) fn followed_tail(layers: &[Residency]) -> (Part, Residency) {
    let state = if layers.contains(&Residency::Resident) { Residency::Resident } else { Residency::NonResident };
    (Part::Tail(Tail { layer: 0 }), state)
}

/// The units of an image whose shared tail follows its layers (`Feed::register_tail_layers`), from `generic`, what the evaluated generic route
/// ([`take_units_of_planes`] over the same spans) gave. The generic result stays authoritative: the tracked region replaces only the one refusal it exists
/// to lift, and only where the feed can serve it.
/// - `generic` refused with `prt_sparse_single_miptail` and `states` (one per layer, from the same spans) really differ: the one region, [`followed_tail`].
/// - `generic` formed exactly that region (the layers agree): the same units.
/// - Any other refusal is kept as it is (a part-mapped layer stays `prt_bind_granularity`).
/// - The feed follows a singleton, `img.state.len() == 1` in `requery`: a stencil plane, or a metadata aspect that has parts ([`meta_parts`]), would be a
///   second part it cannot follow, so the image keeps the named dense route. A metadata entry with no part (a tail of no bytes) adds nothing and does not
///   refuse.
///
/// Cost: a comparison of the layers' states.
pub(super) fn follow_shared_tail(
    generic: Result<Vec<(Part, Residency)>, &'static str>, states: &[Residency], stencil: bool, meta: Option<&FormatSparse>, layers: u32,
) -> Result<Vec<(Part, Residency)>, &'static str> {
    let region = followed_tail(states);
    let singleton = !stencil && !meta.is_some_and(|m| !meta_parts(m, layers).is_empty());
    match generic {
        Ok(units) if singleton && units == [region] => Ok(units),
        Ok(_) => Err(name::PRT_SPARSE_SINGLE_MIPTAIL),
        Err(why) if why == name::PRT_SPARSE_SINGLE_MIPTAIL => {
            if singleton && states.len() == layers as usize && shared_tail_differs(states) { Ok(vec![region]) } else { Err(why) }
        }
        Err(why) => Err(why),
    }
}

/// The residency of each layer's tail in the one tail region of a `SINGLE_MIPTAIL` image (the layers' guest tails lie in their own slices, the device
/// region is shared): `layers` states from the same `spans` as [`units_of`]. None when the image has no shared tail to follow (no `SINGLE_MIPTAIL`, one
/// layer, no tail, or a layout that does not size its levels). Cost: one binary search per layer and tail run.
pub fn shared_tail_layers(layout: &NativeLayout, base: u64, layers: u32, levels: u32, spans: &[(u64, u64)], fs: &FormatSparse) -> Option<Vec<Residency>> {
    let tf = tail_first(fs, levels);
    if !fs.single_miptail() || layers < 2 || tf >= levels {
        return None;
    }
    let ranges = tail_ranges(layout, tf, levels)?;
    (0..layers).map(|layer| state_of(spans, base + u64::from(layer) * layout.slice_size, &ranges)).collect()
}

/// Whether the layers of a shared tail are not all in one state: one region cannot give them one residency, so their texels need the per-layer follow.
pub fn shared_tail_differs(states: &[Residency]) -> bool {
    states.windows(2).any(|w| w[0] != w[1])
}

/// The layers whose shared-tail state `now` differs from `before`, with the new state; every layer of `now` when `before` is not the same length.
pub fn shared_tail_changes(before: &[Residency], now: &[Residency]) -> Vec<(u32, Residency)> {
    now.iter().enumerate().filter(|(i, r)| before.len() != now.len() || before[*i] != **r).map(|(i, r)| (i as u32, *r)).collect()
}

/// The guest bytes of `part` as one contiguous `[start, end)` (a level of a layer; a 64 KiB tile of one in `block_mode`; the hull of a layer's mip tail
/// levels, layer 0's with `SINGLE_MIPTAIL`): the change feed meets a map range against it. None for a part outside the image or a layout that does not
/// say what bytes a level holds. Cost: a few additions.
pub fn guest_extent(layout: &NativeLayout, base: u64, levels: u32, fs: &FormatSparse, block_mode: bool, part: Part) -> Option<(u64, u64)> {
    match part {
        Part::Unit(u) => {
            let at = u64::from(u.layer).checked_mul(layout.slice_size)?.checked_add(base)?;
            let (off, len) = level_range(layout, u.level)?;
            match u.block {
                None if u.slab == 0 => {
                    let lo = at.checked_add(off)?;
                    Some((lo, lo.checked_add(len)?))
                }
                Some((bx, by)) if block_mode => {
                    let lo = at.checked_add(tile_start(layout, u.level, off, bx, by, u.slab)?)?;
                    Some((lo, lo.checked_add(1u64.checked_shl(u32::from(layout.block_log2))?)?))
                }
                _ => None,
            }
        }
        Part::Tail(t) => {
            let tf = tail_first(fs, levels);
            let ranges = tail_ranges(layout, tf, levels)?;
            let at = u64::from(t.layer).checked_mul(layout.slice_size)?.checked_add(base)?;
            Some((at.checked_add(ranges.first()?.0)?, at.checked_add(ranges.last()?.1)?))
        }
        // The stencil aspect's parts lie in the stencil plane's own layout (`ImagePlanes::extent`); the metadata aspect has no guest bytes at all.
        Part::Stencil(_) | Part::StencilTail(_) | Part::Meta(_) => None,
    }
}

/// The levels the part `part` holds, as `(first, last)`: a level for a unit, the levels from the tail's first for a tail.
pub fn part_levels(fs: &FormatSparse, levels: u32, part: Part) -> (u32, u32) {
    match part {
        Part::Unit(u) | Part::Stencil(u) => (u.level, u.level),
        Part::Tail(_) | Part::StencilTail(_) => (tail_first(fs, levels), levels.saturating_sub(1)),
        // The metadata aspect holds no level of the image.
        Part::Meta(_) => (0, 0),
    }
}

/// Which levels of which layers hold memory: for the upload, which regions are copied (a write to a non-resident region is discarded, so it is
/// not made) and the ledger's per-layer view. A level of a layer is resident when any unit that holds it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelMask {
    levels: u32,
    layers: u32,
    bits: Vec<bool>,
    stencil: Option<Box<LevelMask>>,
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
                // The other aspects' parts hold no level of the colour or depth upload.
                Part::Stencil(_) | Part::StencilTail(_) | Part::Meta(_) => {}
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
        LevelMask { levels, layers, bits, stencil: None }
    }

    /// Vulkan sparse memory requirements give the stencil aspect its own
    /// blocks/tail when it is split. The shared entry keeps the primary mask.
    pub fn of_planes(units: &[(Part, Residency)], layers: u32, levels: u32, fs: &FormatSparse, extra: &Aspects) -> LevelMask {
        let mut mask = Self::of(units, layers, levels, fs);
        if let Some(s) = &extra.stencil {
            let stencil: Vec<_> = units.iter().filter_map(|&(part, resident)| {
                match part {
                    Part::Stencil(u) => Some((Part::Unit(u), resident)),
                    Part::StencilTail(t) => Some((Part::Tail(t), resident)),
                    _ => None,
                }
            }).collect();
            mask.stencil = Some(Box::new(Self::of(&stencil, layers, levels, &s.fs)));
        }
        mask
    }

    pub fn stencil_mask(&self) -> &Self {
        self.stencil.as_deref().unwrap_or(self)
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
    /// The level's size in the layout's elements (texels or 4x4 compressed blocks).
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
    /// The metadata aspect's mip tail region: an opaque bind with `VK_SPARSE_MEMORY_BIND_METADATA_BIT` ("the application must use the
    /// VK_SPARSE_MEMORY_BIND_METADATA_BIT in the VkSparseMemoryBind::flags field when binding memory" for the metadata aspect), at the metadata
    /// entry's `imageMipTailOffset` and `imageMipTailSize`.
    Meta { resource_offset: u64, bytes: u64 },
}

/// Where `part` goes in the image. The level extent and the sparse block shape are both in texels.
pub fn place_of(part: Part, fs: &FormatSparse, geom: &[LevelGeom], block_bytes: u64, _compressed: bool, block_mode: bool) -> Option<Place> {
    match part {
        Part::Tail(t) => Some(Place::Opaque { resource_offset: fs.tail_offset_of(t.layer)?, bytes: fs.tail_size }),
        // Another aspect's parts are placed by `place_of_in`.
        Part::Stencil(_) | Part::StencilTail(_) | Part::Meta(_) => None,
        Part::Unit(u) => {
            let g = geom.get(u.level as usize)?;
            let [gx, gy, gz] = fs.granularity;
            if fs.granularity.contains(&0) {
                return None;
            }
            match u.block {
                Some((bx, by)) if block_mode => {
                    let (ox, oy, oz) = (bx.checked_mul(gx)?, by.checked_mul(gy)?, u.slab.checked_mul(gz)?);
                    if ox >= g.texel_w || oy >= g.texel_h || oz >= g.depth.max(1) {
                        return None;
                    }
                    let (ex, ey, ez) = (gx.min(g.texel_w - ox), gy.min(g.texel_h - oy), gz.min(g.depth.max(1) - oz));
                    Some(Place::Blocks { mip_level: u.level, array_layer: u.layer, offset: [ox, oy, oz], extent: [ex, ey, ez], bytes: block_bytes })
                }
                Some(_) => None,
                // A whole level (of a volume: every z slice of it) is every device block that covers it.
                None if u.slab == 0 => {
                    let bytes = u64::from(g.texel_w.div_ceil(gx))
                        .checked_mul(u64::from(g.texel_h.div_ceil(gy)))?
                        .checked_mul(u64::from(g.depth.max(1).div_ceil(gz)))?
                        .checked_mul(block_bytes)?;
                    Some(Place::Blocks { mip_level: u.level, array_layer: u.layer, offset: [0, 0, 0], extent: [g.texel_w, g.texel_h, g.depth.max(1)], bytes })
                }
                None => None,
            }
        }
    }
}

/// The geometry of the stencil aspect's own entry (a device that reports depth and stencil as two entries): its requirements and the stencil plane's levels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneGeom {
    /// `VkImageAspectFlags` raw bits of the entry's `aspectMask` (STENCIL).
    pub aspect: u32,
    pub fs: FormatSparse,
    /// The stencil plane's levels (`LevelGeom::of` its layout): one byte a texel, never block compressed.
    pub levels: Vec<LevelGeom>,
    /// The stencil plane's 64 KiB tiles are this entry's blocks (`block_mode` of the stencil layout).
    pub block_mode: bool,
}

/// What an image's requirements hold besides its first entry: the stencil aspect's own entry and the metadata aspect's mip tail. Both None for the
/// image of one entry (a colour or a depth-only image, or depth and stencil under one shared entry).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Aspects {
    pub stencil: Option<PlaneGeom>,
    /// The metadata entry (`VK_IMAGE_ASPECT_METADATA_BIT`): its tail is the metadata, all of it ("All metadata is reported in the mip tail region of the metadata aspect").
    pub meta: Option<FormatSparse>,
}

/// [`place_of`] for every kind of part: the first entry's parts as `place_of`, the stencil entry's parts by its own requirements and levels, the metadata region as an opaque range of its own entry. None for a part the image does not have (no stencil
/// entry, no metadata), outside the image, or whose tail offset overflows.
pub fn place_of_in(part: Part, fs: &FormatSparse, geom: &[LevelGeom], block_bytes: u64, compressed: bool, block_mode: bool, extra: &Aspects) -> Option<Place> {
    match part {
        Part::Unit(_) | Part::Tail(_) => place_of(part, fs, geom, block_bytes, compressed, block_mode),
        Part::Stencil(u) => {
            let s = extra.stencil.as_ref()?;
            place_of(Part::Unit(u), &s.fs, &s.levels, block_bytes, false, s.block_mode)
        }
        Part::StencilTail(t) => {
            let s = extra.stencil.as_ref()?;
            place_of(Part::Tail(t), &s.fs, &s.levels, block_bytes, false, s.block_mode)
        }
        Part::Meta(t) => {
            let m = extra.meta.as_ref()?;
            Some(Place::Meta { resource_offset: m.tail_offset_of(t.layer)?, bytes: m.tail_size })
        }
    }
}

/// The stencil plane's guest side for the units of a depth and stencil image: where its bytes lie and what the device reports for them.
#[derive(Clone, Copy)]
pub struct StencilIn<'a> {
    /// The stencil plane's layout (one byte a texel, `levels` 1) and guest base.
    pub layout: &'a NativeLayout,
    pub base: u64,
    /// The stencil aspect's own entry; None when the device reports depth and stencil as one shared entry (one block holds both aspects).
    pub split: Option<&'a FormatSparse>,
}

/// The parts of the metadata aspect: one region with SINGLE_MIPTAIL (`layer` 0), else one per array layer (`imageMipTailStride`). Never part of the game's map:
/// "All metadata must be bound prior to device use of the sparse image", so each is resident from the image's creation to its release.
pub fn meta_parts(meta: &FormatSparse, layers: u32) -> Vec<Part> {
    if meta.tail_size == 0 {
        return Vec::new();
    }
    if meta.single_miptail() {
        return vec![Part::Meta(Tail { layer: 0 })];
    }
    (0..layers).map(|layer| Part::Meta(Tail { layer })).collect()
}

/// [`units_of`] for an image whose requirements have more than one entry. The first entry's units are `units_of` over the image's layout. The stencil
/// aspect, when the image has a stencil plane:
/// - Under its own entry (`split`): its units are `units_of` over the stencil plane's layout (`Part::Stencil`, `Part::StencilTail`).
/// - Under one shared entry: a block holds both aspects, so a part is resident only when its bytes in both planes are, and non-resident only when they
///   are in both; the stencil plane is read by level (`units_of_with` without blocks) and a part whose two planes differ is `prt_bind_granularity`
///   (the entry's `aspectMask` names both aspects, so one bind of a block gives memory to both and cannot give it to one only).
///
/// The metadata aspect, when `meta` is given: its parts, resident ([`meta_parts`]). `spans` holds the non-resident spans of every plane, sorted and disjoint
/// (the planes are disjoint memory). Cost: `units_of` once per plane, one linear merge for a shared entry.
pub fn units_of_planes(
    layout: &NativeLayout,
    base: u64,
    layers: u32,
    levels: u32,
    spans: &[(u64, u64)],
    fs: &FormatSparse,
    stencil: Option<StencilIn<'_>>,
    meta: Option<&FormatSparse>,
) -> Result<Vec<(Part, Residency)>, &'static str> {
    take_units_of_planes(&mut Evaluation::<Off>::off(), layout, base, layers, levels, spans, fs, stencil, meta)
}

#[inline]
pub(super) fn take_units_of_planes<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    layout: &NativeLayout,
    base: u64,
    layers: u32,
    levels: u32,
    spans: &[(u64, u64)],
    fs: &FormatSparse,
    stencil: Option<StencilIn<'_>>,
    meta: Option<&FormatSparse>,
) -> Result<Vec<(Part, Residency)>, &'static str> {
    let units = decide_units_of_planes(evaluation, layout, base, layers, levels, spans, fs, stencil, meta);
    rdna::consume_decision!(P, evaluation, "image.sparse.units.consume", units)
}

fn decide_units_of_planes<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    layout: &NativeLayout,
    base: u64,
    layers: u32,
    levels: u32,
    spans: &[(u64, u64)],
    fs: &FormatSparse,
    stencil: Option<StencilIn<'_>>,
    meta: Option<&FormatSparse>,
) -> Result<Vec<(Part, Residency)>, &'static str> {
    let mut out = match units_of(layout, base, layers, levels, spans, fs) {
        Ok(units) => units,
        Err(why) => return rdna::decide!(P, evaluation, "image.sparse.units.primary", Err(why)),
    };
    if let Some(s) = stencil {
        match s.split {
            Some(sfs) => {
                let split = match units_of(s.layout, s.base, layers, levels, spans, sfs) {
                    Ok(units) => units,
                    Err(why) => return rdna::decide!(P, evaluation, "image.sparse.units.split", Err(why)),
                };
                for (p, r) in split {
                    out.push((
                        match p {
                            Part::Unit(u) => Part::Stencil(u),
                            Part::Tail(t) => Part::StencilTail(t),
                            other => other,
                        },
                        r,
                    ));
                }
            }
            None => {
                let st = match units_of_with(s.layout, s.base, layers, levels, spans, fs, false) {
                    Ok(units) => units,
                    Err(why) => return rdna::decide!(P, evaluation, "image.sparse.units.shared", Err(why)),
                };
                for (p, r) in &out {
                    // The stencil plane's state of the same level of the same layer (or the same tail).
                    let key = match p {
                        Part::Unit(u) => Part::Unit(Unit { block: None, ..*u }),
                        other => *other,
                    };
                    match st.iter().find(|(q, _)| *q == key) {
                        Some((_, sr)) if sr == r => {}
                        _ => return rdna::decide!(P, evaluation, "image.sparse.units.disagree",
                            Err(name::PRT_BIND_GRANULARITY)),
                    }
                }
            }
        }
    }
    if let Some(m) = meta {
        out.extend(meta_parts(m, layers).into_iter().map(|p| (p, Residency::Resident)));
    }
    rdna::decide!(P, evaluation, "image.sparse.units.formed", Ok(out))
}

/// The byte sets used by saved-map diagnostics and late dense migration,
/// including non-contiguous tails in their actual mip layout.
pub(super) fn replay_unit_ranges(
    input: &super::host::ImagePlanes, part: Part,
) -> Option<Vec<(u64, u64)>> {
    let p = &input.primary;
    let ranges = |layout: &NativeLayout, base: u64, fs: &FormatSparse, part, block_mode| match part {
        Part::Tail(t) => {
            let first = tail_first(fs, p.levels);
            let levels = tail_ranges(layout, first, p.levels)?;
            let layers = if fs.single_miptail() { 0..p.layers } else { t.layer..t.layer.checked_add(1)? };
            let mut out = Vec::new();
            for layer in layers {
                let base = base.checked_add(u64::from(layer).checked_mul(layout.slice_size)?)?;
                for &(lo, hi) in &levels {
                    out.push((base.checked_add(lo)?, base.checked_add(hi)?));
                }
            }
            Some(out)
        }
        _ => guest_extent(layout, base, p.levels, fs, block_mode, part).map(|r| vec![r]),
    };
    match part {
        Part::Stencil(u) => {
            let st = input.stencil.as_ref()?;
            let fs = st.split.as_ref()?;
            ranges(&st.layout, st.base, fs, Part::Unit(u), block_mode(&st.layout, fs))
        }
        Part::StencilTail(t) => {
            let st = input.stencil.as_ref()?;
            let fs = st.split.as_ref()?;
            ranges(&st.layout, st.base, fs, Part::Tail(t), block_mode(&st.layout, fs))
        }
        Part::Meta(_) => None,
        _ => {
            let mut out = ranges(&p.layout, p.base, &p.fs, part, block_mode(&p.layout, &p.fs))?;
            if let Some(st) = input.stencil.as_ref().filter(|s| s.split.is_none()) {
                let part = match part {
                    Part::Unit(u) => Part::Unit(Unit { block: None, ..u }),
                    tail => tail,
                };
                out.extend(ranges(&st.layout, st.base, &p.fs, part, false)?);
            }
            Some(out)
        }
    }
}

impl Place {
    /// The memory the bind takes.
    pub fn bytes(&self) -> u64 {
        match self {
            Place::Blocks { bytes, .. } | Place::Opaque { bytes, .. } | Place::Meta { bytes, .. } => *bytes,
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

    /// The BC3 1024 pool of the games' texture pools (11 levels, slice 0x160000, 256 layers, 64 KiB swizzle): the device blocks are 256x256 texels, the tail from level 3.
    fn bc3_1024() -> (NativeLayout, FormatSparse) {
        let l = layout(9, BC3, 1024, 1024, 11, 256);
        assert_eq!(l.slice_size, 0x16_0000);
        (l, fs([256, 256], NONE, 3, 0x1_0000, 0x1_0000))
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
                other => panic!("{other:?}"),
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
                other => panic!("{other:?}"),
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
        let f = fs([256, 256], NONE, 0, 0x1_0000, 0x1_0000);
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
        let f = fs([256, 256], NONE, 0, 0x1_0000, 0x1_0000);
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
        // A device whose block is not the layout's tile (here 128x256 texels) keeps whole levels as units; a cut inside a level is then a cut.
        let f = fs([128, 256], NONE, 3, 0x1_0000, 0x1_0000);
        assert!(!block_mode(&l, &f));
        let u = units_of(&l, BASE, 4, 11, &[], &f).unwrap();
        assert_eq!(u.len(), 4 * (3 + 1));
        assert!(u.iter().all(|x| matches!(x.0, Part::Tail(_) | Part::Unit(Unit { block: None, .. }))));
        let (off, _) = l.level_bytes(0).unwrap();
        let cut = BASE + off + 0x1_0000;
        assert_eq!(units_of(&l, BASE, 4, 11, &[(cut, cut + 0x1_0000)], &f), Err("prt_bind_granularity"));
        // The same device with the nonstandard flag is never block mode even on the layout's own rectangle.
        assert!(!block_mode(&l, &fs([256, 256], vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE, 3, 0x1_0000, 0x1_0000)));
        assert!(block_mode(&l, &fs([256, 256], NONE, 3, 0x1_0000, 0x1_0000)));
    }

    #[test]
    fn compressed_level_padding_cannot_create_a_bind_past_the_device_mip() {
        let l = layout(9, BC1, 1025, 1024, 5, 1);
        let f = fs([512, 256], NONE, 3, 0x1_0000, 0x1_0000);
        // Guest L1 retains the tile containing the 513th texel. Vulkan L1 is 512 texels wide.
        assert_eq!(tile_counts(&l, 1), Some((2, 2, 1)));
        assert!(!block_mode(&l, &f));
        let u = units_of(&l, BASE, 1, 5, &[], &f).unwrap();
        assert_eq!(u.len(), 4);
        assert!(u.iter().all(|(part, _)| !matches!(part, Part::Unit(Unit { block: Some(_), .. }))));
    }

    #[test]
    fn a_single_miptail_with_layers_that_differ_is_named() {
        let l = layout(9, BC3, 128, 128, 8, 8);
        let f = fs([256, 256], vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0, 0x1_0000, 0);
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
        let f2 = fs([256, 256], vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 3, 0x1_0000, 0);
        let (off0, _) = l2.level_bytes(0).unwrap();
        let s = BASE + 2 * l2.slice_size + off0;
        let u = units_of(&l2, BASE, 4, 11, &[(s, s + 0x1_0000)], &f2).unwrap();
        assert!(u.iter().any(|x| x.1 == Residency::NonResident && matches!(x.0, Part::Unit(v) if v.layer == 2)));
        assert_eq!(u.iter().filter(|x| matches!(x.0, Part::Tail(_))).count(), 1);
    }

    #[test]
    fn a_shared_tail_follows_each_layer_from_the_real_spans() {
        let l = layout(9, BC3, 128, 128, 8, 8);
        let f = fs([256, 256], vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0, 0x1_0000, 0);
        let s = l.slice_size;
        let (res, non) = (Residency::Resident, Residency::NonResident);
        // Only layer 5 mapped: the region needs memory, and layer 5 is the only layer that holds a mapped byte.
        let only5 = vec![(BASE, BASE + 5 * s), (BASE + 6 * s, BASE + 8 * s)];
        assert_eq!(units_of(&l, BASE, 8, 8, &only5, &f), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert_eq!(shared_tail_layers(&l, BASE, 8, 8, &only5, &f), Some((0..8).map(|y| if y == 5 { res } else { non }).collect()));
        // Losing even one page of a layer cannot be represented by a single residency bit.
        let part = vec![(BASE + 2 * s + 0x100, BASE + 3 * s)];
        assert_eq!(shared_tail_layers(&l, BASE, 8, 8, &part, &f), None);
        assert_eq!(units_of(&l, BASE, 8, 8, &part, &f), Err(name::PRT_BIND_GRANULARITY));
        assert_eq!(units_of(&l, BASE, 1, 8, &[(BASE + 0x100, BASE + s)], &f), Err(name::PRT_BIND_GRANULARITY));
        let tracked = shared_tail_layers(&l, BASE, 8, 8, &only5, &f).unwrap();
        assert_eq!(followed_tail(&tracked), (Part::Tail(Tail { layer: 0 }), res));
        let whole = vec![(BASE + 2 * s, BASE + 3 * s)];
        let layers = shared_tail_layers(&l, BASE, 8, 8, &whole, &f).unwrap();
        assert_eq!((layers[1], layers[2], layers[3]), (res, non, res));
        // Every layer unmapped: one non-resident region, and the layers agree.
        let all = spans_from(0, 8, s);
        assert_eq!(units_of(&l, BASE, 8, 8, &all, &f), Ok(vec![(Part::Tail(Tail { layer: 0 }), non)]));
        assert!(!shared_tail_differs(&shared_tail_layers(&l, BASE, 8, 8, &all, &f).unwrap()));
        assert!(!shared_tail_differs(&shared_tail_layers(&l, BASE, 8, 8, &[], &f).unwrap()));
        // What a later map call changes: the layers whose own state moved, with the state they moved to.
        let before = shared_tail_layers(&l, BASE, 8, 8, &only5, &f).unwrap();
        let after = shared_tail_layers(&l, BASE, 8, 8, &spans_from(4, 8, s), &f).unwrap();
        assert_eq!(shared_tail_changes(&before, &after), vec![(0, res), (1, res), (2, res), (3, res), (5, non)]);
        assert_eq!(shared_tail_changes(&before, &before), Vec::<(u32, Residency)>::new());
        assert_eq!(shared_tail_changes(&[], &after).len(), 8, "no earlier state: every layer is a change");
        // Not a shared tail: a tail of each layer's own, one layer, no tail, or a tail that starts below the last level's lie outside the follow.
        let own = FormatSparse { flags: NONE, tail_stride: 0x1_0000, ..f };
        assert_eq!(shared_tail_layers(&l, BASE, 8, 8, &only5, &own), None);
        assert_eq!(shared_tail_layers(&l, BASE, 1, 8, &only5, &f), None);
        assert_eq!(shared_tail_layers(&l, BASE, 8, 8, &only5, &FormatSparse { tail_size: 0, ..f }), None);
        assert_eq!(shared_tail_layers(&l, BASE, 8, 8, &only5, &FormatSparse { first_tail_lod: 8, ..f }), None);
    }

    #[test]
    fn a_followed_shared_tail_lifts_only_the_refusal_the_generic_route_gave() {
        let l = layout(9, BC3, 128, 128, 8, 8);
        let f = fs([256, 256], vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0, 0x1_0000, 0);
        let s = l.slice_size;
        let region = |state| vec![(Part::Tail(Tail { layer: 0 }), state)];
        let (res, non) = (Residency::Resident, Residency::NonResident);
        let generic = |spans: &[(u64, u64)], meta: Option<&FormatSparse>| units_of_planes(&l, BASE, 8, 8, spans, &f, None, meta);
        let follow = |spans: &[(u64, u64)], stencil: bool, meta: Option<&FormatSparse>| {
            let states = shared_tail_layers(&l, BASE, 8, 8, spans, &f).unwrap();
            follow_shared_tail(generic(spans, meta), &states, stencil, meta, 8)
        };
        // Positive: layers that differ were refused by the generic route; the one region holds memory while any layer's tail does.
        let only5 = vec![(BASE, BASE + 5 * s), (BASE + 6 * s, BASE + 8 * s)];
        assert_eq!(generic(&only5, None), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert_eq!(follow(&only5, false, None), Ok(region(res)));
        let none_mapped_but_one = spans_from(1, 8, s);
        assert_eq!(follow(&none_mapped_but_one, false, None), Ok(region(res)));
        // Layers that agree: the generic units are the region already, whichever state.
        assert_eq!(follow(&[], false, None), Ok(region(res)));
        assert_eq!(follow(&spans_from(0, 8, s), false, None), Ok(region(non)));
        // Negative: a refusal the layers' tracking does not answer is kept (a part-mapped layer), as is a refusal for states that do not differ.
        let part = vec![(BASE + 2 * s + 0x100, BASE + 3 * s)];
        let tracked = shared_tail_layers(&l, BASE, 8, 8, &only5, &f).unwrap();
        assert_eq!(follow_shared_tail(generic(&part, None), &tracked, false, None, 8), Err(name::PRT_BIND_GRANULARITY));
        assert_eq!(follow_shared_tail(Err(name::PRT_SPARSE_SINGLE_MIPTAIL), &[res; 8], false, None, 8), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert_eq!(follow_shared_tail(Err(name::PRT_SPARSE_SINGLE_MIPTAIL), &tracked[..4], false, None, 8), Err(name::PRT_SPARSE_SINGLE_MIPTAIL),
            "one state for each layer");
        // The generic route's units must be the region itself: any other formed units, or a region of another state, are not admitted.
        assert_eq!(follow_shared_tail(generic(&[], None), &[non; 8], false, None, 8), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert_eq!(follow_shared_tail(Ok(vec![(Part::Tail(Tail { layer: 0 }), res), (Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 }), res)]),
            &[res; 8], false, None, 8), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        // The feed follows one part: a stencil plane, or a metadata aspect with parts, keeps the refusal for layers that differ and for layers that agree.
        let meta = fs([256, 256], vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0, 0x4_0000, 0);
        assert!(!meta_parts(&meta, 8).is_empty());
        assert_eq!(follow(&only5, true, None), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert_eq!(follow(&only5, false, Some(&meta)), Err(name::PRT_SPARSE_SINGLE_MIPTAIL));
        assert_eq!(follow(&[], false, Some(&meta)), Err(name::PRT_SPARSE_SINGLE_MIPTAIL), "the generic units hold a metadata part too");
        // A metadata entry with no part has nothing the feed could miss: it is provable, and admitted.
        let empty_meta = FormatSparse { tail_size: 0, ..meta };
        assert!(meta_parts(&empty_meta, 8).is_empty());
        assert_eq!(follow(&only5, false, Some(&empty_meta)), Ok(region(res)));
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
        let f = fs([512, 256], NONE, 0, 0x1_0000, 0x1_0000);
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
        // Level 0, block (2, 1): the device block's texel stride and extent.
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
        // The 128x128 texel block ends at the 192x192 BC3 mip's edge.
        let f = fs([128, 128], NONE, 1, 0x1_0000, 0x1_0000);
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
        assert_eq!(tail_first(&fs([256, 256], NONE, 3, 0x1_0000, 0), 11), 3);
        assert_eq!(tail_first(&fs([256, 256], NONE, 3, 0, 0), 11), 11, "a tail of no bytes is no tail");
        assert_eq!(tail_first(&fs([256, 256], NONE, 11, 0x1_0000, 0), 11), 11);
    }
}

/// The stencil and metadata aspects of an image's units (piece prtb8ds): a depth plane with its stencil plane in memory of its own, under one shared entry or
/// two, and the metadata aspect's tail.
#[cfg(test)]
mod aspect_tests {
    use super::*;
    use crate::gpu::native_frame::detile::{NativeLayout, Pipes, SurfaceDesc};
    use ash::vk;

    const D32: u16 = 22;
    const S8: u16 = 1;
    const NONE: vk::SparseImageFormatFlags = vk::SparseImageFormatFlags::empty();
    const BASE: u64 = 0x10_8a50_0000;
    /// The stencil plane's guest base: memory of its own, far from the depth plane.
    const SBASE: u64 = 0x11_0000_0000;
    const LAYERS: u32 = 4;

    fn layout(sw: u32, format: u16, side: u32) -> NativeLayout {
        NativeLayout::new_evidence(&SurfaceDesc { sw_mode: sw, format, width: side, height: side, levels: 1, slices: LAYERS, linear_pitch: None }, Pipes::NonRbPlus { pipes_log2: 4 }).expect("layout")
    }
    fn fs(g: u32, flags: vk::SparseImageFormatFlags, tail: u64, offset: u64) -> FormatSparse {
        FormatSparse { granularity: [g, g, 1], flags, first_tail_lod: 1, tail_size: tail, tail_offset: offset, tail_stride: 0x2_0000 }
    }
    /// 512 x 512 depth (D32, mode 24: 16 blocks of 128 x 128 a layer) and its stencil plane (mode 24, one byte a texel: 4 blocks of 256 x 256 a layer).
    fn planes() -> (NativeLayout, NativeLayout) {
        let (d, s) = (layout(24, D32, 512), layout(24, S8, 512));
        assert_eq!((d.slice_size, s.slice_size, d.block_w, s.block_w), (0x10_0000, 0x4_0000, 128, 256));
        (d, s)
    }
    fn span_of(base: u64, slice: u64, layer: u32) -> (u64, u64) {
        (base + u64::from(layer) * slice, base + u64::from(layer + 1) * slice)
    }
    fn count(u: &[(Part, Residency)], r: Residency, f: impl Fn(&Part) -> bool) -> usize {
        u.iter().filter(|x| x.1 == r && f(&x.0)).count()
    }

    #[test]
    fn a_stencil_entry_of_its_own_has_its_own_units_from_the_stencil_plane() {
        let (d, s) = planes();
        let (fd, fsn) = (fs(128, NONE, 0, 0), fs(256, NONE, 0, 0));
        assert!(block_mode(&d, &fd) && block_mode(&s, &fsn));
        let st = StencilIn { layout: &s, base: SBASE, split: Some(&fsn) };
        // Only the stencil plane's layer 2 is unmapped: the depth units are all resident, the stencil's four blocks of layer 2 are not.
        let u = units_of_planes(&d, BASE, LAYERS, 1, &[span_of(SBASE, s.slice_size, 2)], &fd, Some(st), None).unwrap();
        assert_eq!(count(&u, Residency::Resident, |p| matches!(p, Part::Unit(_))), 16 * 4);
        assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::Unit(_))), 0);
        assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::Stencil(v) if v.layer == 2 && v.block.is_some())), 4);
        assert_eq!(count(&u, Residency::Resident, |p| matches!(p, Part::Stencil(_))), 4 * 3);
        assert_eq!(u.len(), 16 * 4 + 4 * 4);
        // Only the depth plane's layer 0 is unmapped: the stencil units are all resident.
        let u = units_of_planes(&d, BASE, LAYERS, 1, &[span_of(BASE, d.slice_size, 0)], &fd, Some(st), None).unwrap();
        assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::Unit(v) if v.layer == 0)), 16);
        assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::Stencil(_))), 0);
        // Both planes' spans in one sorted list (the feed's query): each plane reads its own.
        let both = [span_of(BASE, d.slice_size, 1), span_of(SBASE, s.slice_size, 3)];
        let u = units_of_planes(&d, BASE, LAYERS, 1, &both, &fd, Some(st), None).unwrap();
        assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::Unit(v) if v.layer == 1)), 16);
        assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::Stencil(v) if v.layer == 3)), 4);
        assert_eq!(count(&u, Residency::NonResident, |_| true), 20);
        // A map edge inside a stencil block is the dense route, named.
        let cut = SBASE + 0x8000;
        assert_eq!(units_of_planes(&d, BASE, LAYERS, 1, &[(cut, cut + 0x1000)], &fd, Some(st), None), Err("prt_bind_granularity"));
    }

    #[test]
    fn a_stencil_tail_is_its_own_part_with_its_own_residency() {
        let (d, s) = planes();
        // The stencil entry's tail starts at level 0 (all of the plane), the depth entry has none.
        let fsn = FormatSparse { first_tail_lod: 0, ..fs(256, NONE, 0x1_0000, 0x30_0000) };
        let fd = fs(128, NONE, 0, 0);
        let st = StencilIn { layout: &s, base: SBASE, split: Some(&fsn) };
        let u = units_of_planes(&d, BASE, LAYERS, 1, &[span_of(SBASE, s.slice_size, 1)], &fd, Some(st), None).unwrap();
        assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::StencilTail(t) if t.layer == 1)), 1);
        assert_eq!(count(&u, Residency::Resident, |p| matches!(p, Part::StencilTail(_))), 3);
        assert_eq!(count(&u, Residency::Resident, |p| matches!(p, Part::Tail(_))), 0, "the depth entry has no tail here");
    }

    #[test]
    fn a_shared_depth_and_stencil_entry_is_resident_only_when_both_planes_are() {
        let (d, s) = planes();
        let f = fs(128, NONE, 0, 0);
        let st = StencilIn { layout: &s, base: SBASE, split: None };
        // Both planes mapped: exactly the depth plane's units, no part of a stencil entry.
        let all = units_of_planes(&d, BASE, LAYERS, 1, &[], &f, Some(st), None).unwrap();
        assert_eq!(all, units_of(&d, BASE, LAYERS, 1, &[], &f).unwrap());
        assert!(all.iter().all(|x| x.1 == Residency::Resident && matches!(x.0, Part::Unit(_))));
        // Both planes' layer 1 unmapped: the unit of every block of layer 1 is non-resident.
        let both = [span_of(BASE, d.slice_size, 1), span_of(SBASE, s.slice_size, 1)];
        let u = units_of_planes(&d, BASE, LAYERS, 1, &both, &f, Some(st), None).unwrap();
        assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::Unit(v) if v.layer == 1)), 16);
        assert_eq!(count(&u, Residency::NonResident, |_| true), 16);
        // One plane unmapped and not the other: one block cannot give memory to one aspect and not the other.
        assert_eq!(units_of_planes(&d, BASE, LAYERS, 1, &[span_of(SBASE, s.slice_size, 1)], &f, Some(st), None), Err("prt_bind_granularity"));
        assert_eq!(units_of_planes(&d, BASE, LAYERS, 1, &[span_of(BASE, d.slice_size, 1)], &f, Some(st), None), Err("prt_bind_granularity"));
        // A map edge inside the stencil level.
        let cut = SBASE + 0x8000;
        assert_eq!(units_of_planes(&d, BASE, LAYERS, 1, &[(cut, cut + 0x1000)], &f, Some(st), None), Err("prt_bind_granularity"));
    }

    #[test]
    fn a_metadata_aspect_is_resident_from_the_start_whatever_the_map_says() {
        let (d, _) = planes();
        let f = fs(128, NONE, 0, 0);
        let single = fs(64, vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0x4_0000, 0x80_0000);
        let per_layer = fs(64, NONE, 0x4_0000, 0x80_0000);
        for spans in [vec![], vec![span_of(BASE, d.slice_size, 0)], vec![(BASE, BASE + LAYERS as u64 * d.slice_size)]] {
            let u = units_of_planes(&d, BASE, LAYERS, 1, &spans, &f, None, Some(&single)).unwrap();
            assert_eq!(count(&u, Residency::Resident, |p| matches!(p, Part::Meta(Tail { layer: 0 }))), 1, "one region with SINGLE_MIPTAIL {spans:?}");
            assert_eq!(count(&u, Residency::NonResident, |p| matches!(p, Part::Meta(_))), 0);
            assert_eq!(u.iter().filter(|x| matches!(x.0, Part::Meta(_))).count(), 1);
            let u = units_of_planes(&d, BASE, LAYERS, 1, &spans, &f, None, Some(&per_layer)).unwrap();
            assert_eq!(count(&u, Residency::Resident, |p| matches!(p, Part::Meta(_))), LAYERS as usize, "a region a layer without it");
        }
        assert_eq!(meta_parts(&fs(64, NONE, 0, 0x80_0000), 4), Vec::<Part>::new(), "no bytes, nothing to bind");
        // Nothing asked of the other aspects: the units are `units_of`'s (must change nothing).
        let plain = units_of_planes(&d, BASE, LAYERS, 1, &[span_of(BASE, d.slice_size, 2)], &f, None, None).unwrap();
        assert_eq!(plain, units_of(&d, BASE, LAYERS, 1, &[span_of(BASE, d.slice_size, 2)], &f).unwrap());
    }

    #[test]
    fn the_places_of_the_stencil_and_metadata_parts_follow_their_own_entries() {
        let (d, s) = planes();
        let (fd, fsn) = (fs(128, NONE, 0, 0), FormatSparse { first_tail_lod: 0, ..fs(256, NONE, 0x1_0000, 0x30_0000) });
        let meta = fs(64, vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0x4_0000, 0x80_0000);
        let extra = Aspects { stencil: Some(PlaneGeom { aspect: vk::ImageAspectFlags::STENCIL.as_raw(), fs: FormatSparse { first_tail_lod: 1, ..fsn }, levels: LevelGeom::of(&s), block_mode: true }), meta: Some(meta) };
        let geom = LevelGeom::of(&d);
        let at = |p| place_of_in(p, &fd, &geom, 0x1_0000, false, true, &extra);
        // The first entry's parts are `place_of`'s.
        let u = Part::Unit(Unit { layer: 1, level: 0, block: Some((1, 2)), slab: 0 });
        assert_eq!(at(u), place_of(u, &fd, &geom, 0x1_0000, false, true));
        assert_eq!(at(u), Some(Place::Blocks { mip_level: 0, array_layer: 1, offset: [128, 256, 0], extent: [128, 128, 1], bytes: 0x1_0000 }));
        // A stencil block is 256 x 256 texels of the stencil plane, whatever the depth block is.
        let su = Part::Stencil(Unit { layer: 1, level: 0, block: Some((1, 1)), slab: 0 });
        assert_eq!(at(su), Some(Place::Blocks { mip_level: 0, array_layer: 1, offset: [256, 256, 0], extent: [256, 256, 1], bytes: 0x1_0000 }));
        // The stencil entry's tail and the metadata region are opaque ranges of their own entries (the metadata one with its own place kind).
        let ext = |p| place_of_in(p, &fd, &geom, 0x1_0000, false, true, &Aspects { stencil: Some(PlaneGeom { fs: fsn, ..extra.stencil.clone().unwrap() }), meta: Some(meta) });
        assert_eq!(ext(Part::StencilTail(Tail { layer: 2 })), Some(Place::Opaque { resource_offset: 0x30_0000 + 2 * 0x2_0000, bytes: 0x1_0000 }));
        assert_eq!(at(Part::Meta(Tail { layer: 0 })), Some(Place::Meta { resource_offset: 0x80_0000, bytes: 0x4_0000 }));
        assert_eq!(at(Part::Meta(Tail { layer: 0 })).map(|p| p.bytes()), Some(0x4_0000));
        // An image without a stencil entry or a metadata aspect has no such part; the first entry's parts do not read the other entries (must change nothing).
        let none = Aspects::default();
        assert_eq!(place_of_in(su, &fd, &geom, 0x1_0000, false, true, &none), None);
        assert_eq!(place_of_in(Part::StencilTail(Tail { layer: 0 }), &fd, &geom, 0x1_0000, false, true, &none), None);
        assert_eq!(place_of_in(Part::Meta(Tail { layer: 0 }), &fd, &geom, 0x1_0000, false, true, &none), None);
        assert_eq!(place_of_in(u, &fd, &geom, 0x1_0000, false, true, &none), place_of(u, &fd, &geom, 0x1_0000, false, true));
        assert_eq!(place_of(su, &fd, &geom, 0x1_0000, false, true), None, "place_of is the first entry's only");
    }
}
