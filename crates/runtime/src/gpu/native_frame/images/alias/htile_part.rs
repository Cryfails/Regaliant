//! ALIAS-07b, part of a layer: a write left a known HTILE word over only some of a layer's tiles.
//!
//! `htile.rs` reads a word a write left over the whole range the depth bind names. A colour draw, a CP fill or a DMA fill may leave its word over
//! part of the range only (the colour surface is smaller than the HTILE range of the layers, or a fill covers part of a layer): `Pending::find`
//! then says `Found::Partial`, which was the refusal `fill_partial`. The PS5's result is known tile by tile: Mesa (`ac_descriptors.h`,
//! `HTILE_Z_CLEAR_REG`: "This only clears HiZ and sets the Z/S state to cleared. The DB register contain the full clear values.";
//! `HTILE_Z_UNCOMPRESSED`: zmask 0xF, "meaning uncompressed") gives each word's meaning, and addrlib (`Gfx10Lib::HwlComputeHtileAddrFromCoord`,
//! `sparse/depth_remap.rs::htile_offset`) says which 8x8 tile a word belongs to. The PC way is a Vulkan clear of the tiles whose word says
//! cleared (`vkCmdClearAttachments` on the rectangles, Vulkan "Clear Commands": it clears the named rectangle of the attachment, and with
//! `LOAD`/`STORE` the rest of the image is kept), the plane bytes of the tiles whose word says uncompressed stand, and the tiles no fill reached
//! keep what they hold. The layer's mark is lifted only where the words alone had marked it and no command wrote the image (`htile_lift_ready`,
//! the rule of the whole-range read): any other state keeps `fill_partial`, counted by the reason below.
//!
//! The words are only read where addrlib's placement is proven: one sample, one level, a 32 KiB aligned pipe-aligned HTILE of a 64 KiB depth
//! swizzle (`PlaneLayout::raw_metadata`), HTILE without stencil results (the stencil nibble of a stencil-layout word is the stencil plane's own
//! clear, not routed per tile), and the whole image bound (no slice subset). Each other state is a named count (`alias_htile_partial_<why>`).
//!
//! Cost. Only when a bind found a partial HTILE fill whose layers are all owed by words alone (`Overlaps::htile_owed`): one walk of the layer's
//! 8x8 tiles per layer (32,400 tiles at 1080p, one `htile_offset` and one binary search each: about 0.2 ms once per such bind) and one
//! `vkCmdClearAttachments` per rectangle (strips of cleared tiles merged across rows).

use crate::gpu::native_frame::images::*;
use std::collections::BTreeMap;
use crate::gpu::native_frame::images::depth_layout::depth_restore::ClearRegion;
use crate::gpu::native_frame::images::sparse::depth_remap::{htile_offset, Rectangle};
use crate::gpu::native_frame::metaclear::{MetaFill, Part};

/// The reasons a partial fill keeps `fill_partial` (`Alias3::htile_partial_refused`, printed `alias_htile_partial_<why>`).
pub(in crate::gpu::native_frame::images) const REFUSALS: [&str; 8] = [
    "stencil_layout", "slices", "not_owed_by_words", "layout", "word_not_read", "no_tile_reached", "clear_failed", "other_kind",
];

mod why {
    pub const STENCIL_LAYOUT: usize = 0;
    pub const SLICES: usize = 1;
    pub const NOT_OWED: usize = 2;
    pub const LAYOUT: usize = 3;
    pub const WORD: usize = 4;
    pub const NO_TILE: usize = 5;
    pub const CLEAR: usize = 6;
    pub const KIND: usize = 7;
}

/// What the fills did to the tiles of one layer.
#[derive(Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct LayerPlan {
    /// The rectangles (in texels) of the tiles whose word says cleared, strips of a row merged and equal strips of the rows above merged.
    pub rects: Vec<vk::Rect2D>,
    pub clear_tiles: u32,
    pub plain_tiles: u32,
}

/// The tiles of the layer `layer` of a `(width, height)` image read through the fills `runs` (sorted, disjoint, over the layer's HTILE range
/// `range`): each tile's word is the run that holds its dword, read by `read` (`Part::Clear`, `Part::Plain` or the refusal); a tile no run
/// holds is untouched. Err: `EXTENT_UNPROVEN` (the placement is not proven for a tile) or `read`'s refusal. Pure. Cost: see the module text.
pub(in crate::gpu::native_frame::images) fn plan_layer(
    (width, height): (u32, u32), samples: u32, layer: u32, range: GuestRange, runs: &[MetaFill], read: &dyn Fn(u32) -> Result<Part, &'static str>,
) -> Result<LayerPlan, &'static str> {
    const TILE: u32 = 8;
    let extent = metaclear::name::EXTENT_UNPROVEN;
    let mut plan = LayerPlan::default();
    let mut above: BTreeMap<(i32, u32), usize> = BTreeMap::new();
    for by in (0..height.div_ceil(TILE)).map(|r| r * TILE) {
        let mut strips: Vec<vk::Rect2D> = Vec::new();
        let mut open = false;
        for bx in (0..width.div_ceil(TILE)).map(|c| c * TILE) {
            let off = htile_offset(width, samples, layer, bx, by).ok_or(extent)? as u64;
            if off.checked_add(4).is_none_or(|end| end > range.len) {
                return Err(extent);
            }
            let at = range.base + off;
            let i = runs.partition_point(|f| f.hi <= at);
            let part = match runs.get(i).filter(|f| f.lo <= at) {
                Some(f) => Some(read(f.word)?),
                None => None,
            };
            match part {
                Some(Part::Clear) => {
                    plan.clear_tiles += 1;
                    let (right, bottom) = ((bx + TILE).min(width), (by + TILE).min(height));
                    match strips.last_mut().filter(|_| open) {
                        Some(strip) => strip.extent.width += right - bx,
                        None => strips.push(vk::Rect2D {
                            offset: vk::Offset2D { x: bx as i32, y: by as i32 },
                            extent: vk::Extent2D { width: right - bx, height: bottom - by },
                        }),
                    }
                    open = true;
                }
                other => {
                    plan.plain_tiles += u32::from(other == Some(Part::Plain));
                    open = false;
                }
            }
        }
        let mut row: BTreeMap<(i32, u32), usize> = BTreeMap::new();
        for strip in strips {
            let key = (strip.offset.x, strip.extent.width);
            let index = match above.get(&key).copied() {
                Some(i) => {
                    plan.rects[i].extent.height += strip.extent.height;
                    i
                }
                None => {
                    plan.rects.push(strip);
                    plan.rects.len() - 1
                }
            };
            row.insert(key, index);
        }
        above = row;
    }
    Ok(plan)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The bind of the depth target `t` (HTILE `m`, covering `lo..lo + size`) found only part of its range filled (`Found::Partial`): where every
    /// layer is owed by words alone, each tile's word is read and the cleared tiles are cleared the Vulkan way (module text). Ok: the fills are
    /// taken and the layers' marks lifted. Err(index): the reason (`REFUSALS`), counted; the caller keeps `fill_partial`.
    pub(in crate::gpu::native_frame::images) fn htile_partial(&mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind, slices: Option<(u32, u32)>, lo: u64, size: u64) -> Result<(), &'static str> {
        match self.htile_partial_run(io, t, m, slices, lo, size) {
            Ok(()) => Ok(()),
            Err(index) => {
                self.refills.refill.alias3.htile_partial_refused[index] += 1;
                Err(REFUSALS[index])
            }
        }
    }

    fn htile_partial_run(&mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind, slices: Option<(u32, u32)>, lo: u64, size: u64) -> Result<(), usize> {
        let MetaKind::Htile { depth_bits, stencil_clear, tile_stencil_disabled } = m.kind else { return Err(why::KIND) };
        if !tile_stencil_disabled || t.stencil_tiled {
            return Err(why::STENCIL_LAYOUT);
        }
        if slices.is_some() {
            return Err(why::SLICES);
        }
        let layers = (0, t.layers);
        let depth = f32::from_bits(depth_bits);
        let (samples, proof) = {
            let Some(e) = self.active.surfaces.get(&t.base) else { return Err(why::LAYOUT) };
            if e.layers != t.layers || !self.htile_lift_ready(t.base, layers) {
                return Err(why::NOT_OWED);
            }
            if e.samples != 1 || e.check_htile_clear(m, t, layers, metaclear::DepthClear { depth, stencil: None }).is_err() {
                return Err(why::LAYOUT);
            }
            (e.samples, e.depth_layout.and_then(|layout| layout.depth).ok_or(why::LAYOUT)?)
        };
        let other = std::cell::Cell::new(None::<u32>);
        let format = t.format;
        let read = |word: u32| -> Result<Part, &'static str> {
            metaclear::htile_parts(word, depth_bits, stencil_clear, true, format).map(|p| p.depth).inspect_err(|why| {
                if *why == metaclear::name::HTILE_WORD {
                    other.set(Some(word));
                }
            })
        };
        let runs: Vec<MetaFill> = self.refills.meta.runs_meeting(lo, lo.saturating_add(size)).to_vec();
        let mut jobs: Vec<ClearRegion> = Vec::new();
        let (mut clear_tiles, mut plain_tiles) = (0u64, 0u64);
        for layer in layers.0..layers.0 + layers.1 {
            let Ok(Some((range, _))) = proof.raw_metadata(layer) else { return Err(why::LAYOUT) };
            match plan_layer((t.width, t.height), samples, layer, range, &runs, &read) {
                Ok(plan) => {
                    clear_tiles += u64::from(plan.clear_tiles);
                    plain_tiles += u64::from(plan.plain_tiles);
                    jobs.extend(plan.rects.into_iter().map(|rect| ClearRegion {
                        region: Rectangle { plane: DsPlane::Depth, layer, level: 0, rect },
                        value: depth_bits,
                    }));
                }
                Err(_) => {
                    if let Some(word) = other.get() {
                        self.count_htile_word_other(word, false);
                        return Err(why::WORD);
                    }
                    return Err(why::LAYOUT);
                }
            }
        }
        if clear_tiles + plain_tiles == 0 {
            return Err(why::NO_TILE);
        }
        if !jobs.is_empty() {
            // Vulkan, vkCmdClearAttachments: "clears all samples in the named rectangle and aspect" of the bound attachment.
            self.clear_regions_to_held(io, t.base, &jobs).map_err(|_| why::CLEAR)?;
        }
        let (mlo, mhi) = m.void_range();
        self.refills.meta.take(mlo, mhi);
        let _ = self.lift_htile_marks(t.base, layers);
        if !jobs.is_empty() {
            // A command wrote the image: its plane bytes are no longer its contents for a later word (`wrote`), and the partners over its
            // plane and words are marked as a whole-range clear marks them.
            self.contents.ledger.attempted.insert((t.base, 0));
            // The cleared regions are depth; the plane's tiles beside them are not proven untouched, so the row is a stencil row too.
            self.contents.ledger.note_stencil(t.base, 0);
            self.stand.epoch += 1;
            self.alias_depth_dependencies(t.base, layers, vk::ImageAspectFlags::DEPTH);
            self.alias_write_extent(t.base, Some((0, 0, layers)));
            self.fills_subtract_written(t.base, Some((0, 0, layers)));
        }
        self.refills.refill.alias3.htile_partial_rects += jobs.len() as u64;
        self.fill_line(format!("meta fill htile {lo:#x}+{size:#x}: target {:#x} {:?} part of each layer: {clear_tiles} tiles cleared to depth {depth} in {} rectangles, {plain_tiles} tiles left standing (the uncompressed word)",
            t.base, t.format, jobs.len()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(lo: u64, hi: u64, word: u32) -> MetaFill {
        MetaFill { lo, hi, word, index: 0 }
    }

    /// Reads 1 as the clear word, 2 as the uncompressed word, anything else is the refusal.
    fn read(word: u32) -> Result<Part, &'static str> {
        match word {
            1 => Ok(Part::Clear),
            2 => Ok(Part::Plain),
            _ => Err(metaclear::name::HTILE_WORD),
        }
    }

    const BASE: u64 = 0x2000_0000;

    /// The dword address of the tile at (x, y) of layer 0 of a width-wide image.
    fn at(width: u32, x: u32, y: u32) -> u64 {
        BASE + htile_offset(width, 1, 0, x, y).unwrap() as u64
    }

    #[test]
    fn a_fill_of_some_tiles_gives_the_rectangles_of_those_tiles_only() {
        let range = GuestRange { base: BASE, len: 0x8000 };
        // A 24x16 image: 3x2 tiles. Fill the words of the tiles (0,0), (8,0) with the clear word and (16,8) with the uncompressed word.
        let w = 24;
        let runs: Vec<MetaFill> = {
            let mut v = vec![fill(at(w, 0, 0), at(w, 0, 0) + 4, 1), fill(at(w, 8, 0), at(w, 8, 0) + 4, 1), fill(at(w, 16, 8), at(w, 16, 8) + 4, 2)];
            v.sort_by_key(|f| f.lo);
            v
        };
        let plan = plan_layer((24, 16), 1, 0, range, &runs, &read).unwrap();
        // Two neighbouring cleared tiles are one strip; the plain tile makes no rectangle; the others are untouched.
        assert_eq!(plan.rects, vec![vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 16, height: 8 } }]);
        assert_eq!((plan.clear_tiles, plan.plain_tiles), (2, 1));
    }

    #[test]
    fn strips_of_equal_x_and_width_merge_down_and_the_edge_tiles_are_clipped() {
        let range = GuestRange { base: BASE, len: 0x8000 };
        // A 20x12 image: 3x2 tiles, the right column 4 texels wide and the bottom row 4 texels high. Clear every word of both rows.
        let w = 20;
        let mut runs = Vec::new();
        for y in [0, 8] {
            for x in [0, 8, 16] {
                runs.push(fill(at(w, x, y), at(w, x, y) + 4, 1));
            }
        }
        runs.sort_by_key(|f| f.lo);
        let plan = plan_layer((20, 12), 1, 0, range, &runs, &read).unwrap();
        assert_eq!(plan.rects, vec![vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 20, height: 12 } }]);
        assert_eq!((plan.clear_tiles, plan.plain_tiles), (6, 0));
        // A gap in the lower row (its middle tile untouched) splits it, and the upper strip stays whole.
        runs.retain(|f| f.lo != at(w, 8, 8));
        let plan = plan_layer((20, 12), 1, 0, range, &runs, &read).unwrap();
        let mut got = plan.rects.clone();
        got.sort_by_key(|r| (r.offset.y, r.offset.x));
        assert_eq!(got, vec![
            vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 20, height: 8 } },
            vk::Rect2D { offset: vk::Offset2D { x: 0, y: 8 }, extent: vk::Extent2D { width: 8, height: 4 } },
            vk::Rect2D { offset: vk::Offset2D { x: 16, y: 8 }, extent: vk::Extent2D { width: 4, height: 4 } },
        ]);
    }

    #[test]
    fn a_word_no_rule_reads_and_a_word_outside_the_layers_range_are_refused() {
        let range = GuestRange { base: BASE, len: 0x8000 };
        let w = 16;
        let runs = vec![fill(at(w, 0, 0), at(w, 0, 0) + 4, 7)];
        assert_eq!(plan_layer((16, 16), 1, 0, range, &runs, &read), Err(metaclear::name::HTILE_WORD));
        // A range too short for the tile's dword: the placement is not proven.
        let short = GuestRange { base: BASE, len: 4 };
        assert_eq!(plan_layer((16, 16), 1, 0, short, &[], &read), Err(metaclear::name::EXTENT_UNPROVEN));
        // A sample count the placement table does not have.
        assert_eq!(plan_layer((16, 16), 3, 0, range, &[], &read), Err(metaclear::name::EXTENT_UNPROVEN));
        // No fill reaches any tile: nothing is cleared and nothing is plain (the caller refuses it as `no_tile_reached`).
        let none = plan_layer((16, 16), 1, 0, range, &[fill(BASE + 0x7000, BASE + 0x7004, 1)], &read).unwrap();
        assert_eq!((none.clear_tiles, none.plain_tiles, none.rects.len()), (0, 0, 0));
    }
}
