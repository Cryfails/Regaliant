//! What backs a reach of guest memory when some of its blocks are a sparse image's non-resident ones (unit FL, item 2).
//!
//! A sparse image's block that no memory is bound to is the device's own value (`residencyNonResidentStrict`: a read returns zero, a
//! write is dropped; Vulkan "Sparse Resources", "Sparse Resource Features"). The history already says so (`NativeImages::history_device_ranges`,
//! `ImageSource::device_value`). This module is the same rule for the callers of `NativeImages::resource_backing` that walk a reach run by run:
//! the runs of the bytes that have memory, the device ranges of the rest, and no byte of either taken for a gap.
//!
//! * [`ReachBacking`]: the bound runs and the device ranges of one reach, from ONE answer (`resource_backing_parts`), so the runs and the
//!   ranges cannot come from two different map states.
//! * [`pair_restore_cell`]: the depth-array restore (`planes.rs`) pairs each destination run with the source pieces over the same bytes;
//!   the source pieces over the device's value have no destination and are dropped.
//! * [`zero_fill_parts`]: the colour cell fill initialiser (`refill.rs`) reads the versions over the bound runs only.
//!
//! One job (one declared reach) is made for each run of bound bytes: a declared reach is covered by exactly its backing
//! (`write_claims::covered_backing`), and the device's value has none. A reach with no unbound block is one part equal to the reach, so
//! every job, store and backing is what it was.
//!
//! Cost: nothing on the frame path beyond what `resource_backing` did; for a reach with no unbound block, one empty-slice test per part.

use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::resource::{
    self as history, Access, Backing, CellPart, ClearValue, Content, Coverage, Evidence, Producer, Region, ResourceHistory, Store, VersionId,
    checked_end, split_by_device,
};
use super::alias::lies_in_device;
use super::depth_layout::planes::{ImageInitialization, backing_bytes};
use super::{hole, name};

/// The bytes of `reach` that are in none of `bound` (sorted, disjoint `(start, end)` pairs inside the reach): the device's value, sorted,
/// disjoint, in address order. A pair outside the reach or backwards is refused. Pure.
pub(super) fn unbound_parts(reach: GuestRange, bound: &[(u64, u64)]) -> Result<Vec<GuestRange>, &'static str> {
    let end = checked_end(reach)?;
    let mut out = Vec::new();
    let mut at = reach.base;
    for &(lo, hi) in bound {
        if lo < at || hi < lo || hi > end {
            return Err("resource_invalid_range");
        }
        if lo > at {
            out.push(GuestRange { base: at, len: lo - at });
        }
        at = hi;
    }
    if at < end {
        out.push(GuestRange { base: at, len: end - at });
    }
    Ok(out)
}

/// The backing of one reach: a run for each byte that has memory, and the device ranges of the bytes that have none because they lie in a
/// sparse image's non-resident block. `device` is empty for every reach that has no such block.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct ReachBacking {
    pub runs: Vec<Backing>,
    pub device: Vec<GuestRange>,
}

impl ReachBacking {
    /// The runs of `reach` a part at a time, in address order: each run of bound bytes with its backing clipped to it. The device's value
    /// is no part. With no device range the one part is `reach` itself and its runs are the runs as they are (so a fully bound reach is unchanged).
    pub(super) fn bound_parts(&self, reach: GuestRange) -> Result<Vec<(GuestRange, Vec<Backing>)>, &'static str> {
        let mut out = Vec::new();
        for part in split_by_device(reach, &self.device)? {
            let CellPart::Bound(bytes) = part else { continue };
            let stop = checked_end(bytes)?;
            let mut runs = Vec::new();
            for &run in &self.runs {
                let held = backing_bytes(run);
                let (lo, hi) = (held.base.max(bytes.base), checked_end(held)?.min(stop));
                if lo >= hi {
                    continue;
                }
                runs.push(if (lo, hi) == (held.base, checked_end(held)?) { run } else { run.clip(GuestRange { base: lo, len: hi - lo })? });
            }
            out.push((bytes, runs));
        }
        Ok(out)
    }
}

/// Drops the source pieces that lie over the device's value of the destination: pieces of `inputs` (the restore's source versions, in address
/// order) whose destination bytes are, from `from` up to `to`, wholly inside `device`. A piece that is not (it meets a bound byte, lies
/// before `from`, or reaches past `to`) stays, and the caller's own check names it. `src` is the source layer's bytes and `reach` the
/// destination's: byte `b` of the destination is byte `src.base + (b - reach.base)` of the source. Nothing happens with no device range.
fn drop_device_inputs<'a, I: Iterator<Item = &'a (Region, VersionId)>>(
    inputs: &mut std::iter::Peekable<I>, device: &[GuestRange], reach: GuestRange, src: GuestRange, from: u64, to: u64,
) {
    if device.is_empty() || from >= to {
        return;
    }
    while let Some(&&(piece, _)) = inputs.peek() {
        let place = |at: u64| at.checked_sub(src.base).and_then(|offset| reach.base.checked_add(offset));
        let (Some(first), Some(last)) = (place(piece.bytes.base), checked_end(piece.bytes).ok().and_then(place)) else { return };
        let lo = first.max(from);
        if last > to || lo >= last || !lies_in_device(device, GuestRange { base: lo, len: last - lo }) {
            return;
        }
        inputs.next();
    }
}

/// The initializations of one restored cell of the depth-array restore: for each run of bound bytes of the destination `reach`, the stores and
/// the backing that pair every destination run with the source pieces over the same bytes (`src` is the source layer's bytes). A source piece
/// over the device's value is dropped (nothing is written there), a destination run no source piece covers is `read_before_write`, and a
/// piece that is neither is `target_depth_layout_changed`, as before. `content` is the restore's own content. A cell with no bound byte gives
/// no job. With no device range the one job is the whole reach with the stores and backing the single loop made.
pub(super) fn pair_restore_cell<'a>(
    reach: Region, src: GuestRange, content: Content, backed: &ReachBacking,
    inputs: &mut std::iter::Peekable<std::slice::Iter<'a, (Region, VersionId)>>,
) -> Result<Vec<ImageInitialization>, &'static str> {
    let mut jobs = Vec::new();
    let mut handled = reach.bytes.base;
    for (part, runs) in backed.bound_parts(reach.bytes)? {
        drop_device_inputs(inputs, &backed.device, reach.bytes, src, handled, part.base);
        let mut stores = Vec::new();
        let mut backing = Vec::new();
        for destination in runs {
            let bytes = backing_bytes(destination);
            let end = checked_end(bytes)?;
            let mut cursor = bytes.base;
            while cursor < end {
                let &(piece, origin) = *inputs.peek().ok_or(hole::READ_BEFORE_WRITE)?;
                let source_at = src.base.checked_add(cursor - reach.bytes.base).ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)?;
                let source_end = checked_end(piece.bytes)?;
                if !(piece.bytes.base..source_end).contains(&source_at) { return Err(hole::READ_BEFORE_WRITE); }
                let len = (source_end - source_at).min(end - cursor);
                let bytes = GuestRange { base: cursor, len };
                let region = Region { bytes, ..reach };
                stores.push(Store { region, overwrite: Coverage::Whole, content, origin: Some(origin) });
                backing.push(destination.clip(bytes)?);
                cursor += len;
                if source_at + len == source_end { inputs.next(); }
            }
        }
        handled = checked_end(part)?;
        jobs.push(ImageInitialization { reach: Region { bytes: part, ..reach }, backing, stores });
    }
    drop_device_inputs(inputs, &backed.device, reach.bytes, src, handled, checked_end(reach.bytes)?);
    Ok(jobs)
}

/// The initializations of one colour cell a game fill of zero (a clear of the cell's own bytes, by a GPU write of a buffer) holds the
/// contents of: for each run of bound bytes of `reach`, the stores over the pieces of the fill's versions and the backing of each. A piece
/// that is not a GPU buffer write of a zero fill is `image_two_homes`, as before. The device's value is no part, so no store is made over it.
pub(super) fn zero_fill_parts<H: ResourceHistory + ?Sized>(
    versions: &H, reach: Region, backed: &ReachBacking, access: Access, content: Content,
) -> Result<Vec<ImageInitialization>, &'static str> {
    let mut jobs = Vec::new();
    for (part, runs) in backed.bound_parts(reach.bytes)? {
        let mut stores = Vec::new();
        let mut backing = Vec::new();
        let part_reach = Region { bytes: part, ..reach };
        versions.inspect(part_reach, &runs, access, &mut |region, evidence| {
            let Evidence::Version(version) = evidence else { return Err(name::IMAGE_TWO_HOMES) };
            if !matches!(version.region.resource, history::Resource::Buffer(_))
                || !matches!(version.producer, Producer::Gpu { .. })
                || version.content != Content::Clear(ClearValue::Fill(0))
            {
                return Err(name::IMAGE_TWO_HOMES);
            }
            let run = runs.iter().find_map(|run| run.clip(region.bytes).ok()).ok_or("resource_missing_backing")?;
            backing.push(run);
            stores.push(Store { region, overwrite: Coverage::Whole, content, origin: Some(version.id) });
            Ok(())
        })?;
        jobs.push(ImageInitialization { reach: part_reach, backing, stores });
    }
    Ok(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::{RangeMark, Span, Surface};
    use crate::gpu::native_frame::resource::{ImageId, Resource, Storage};
    use ash::vk::{self, Handle as _};

    const BASE: u64 = 0x10_0000_0000;
    const BLOCK: u64 = 0x1_0000;

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    fn run(base: u64, len: u64) -> Backing {
        Backing {
            allocation: 1, storage: Storage::Owned { bytes: range(base, len), offset: 0, lifetime: 1 },
            mark: RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 }, watch: 1,
        }
    }

    fn image(first: u32) -> Region {
        let surface = Surface {
            base: BASE, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1), format: vk::Format::D32_SFLOAT,
            aspect: vk::ImageAspectFlags::DEPTH, image_aspect: vk::ImageAspectFlags::DEPTH, extent: vk::Extent3D { width: 64, height: 64, depth: 1 },
        };
        Region {
            resource: Resource::Image { id: ImageId { logical: 1, incarnation: 1 }, surface, span: Span { base: BASE, lo: 0, hi: 0, first, count: 1 } },
            bytes: range(BASE, 4 * BLOCK), rect: None, z: None, samples: None,
        }
    }

    /// Four blocks of one cell; the second is the device's value.
    fn one_unbound() -> (ReachBacking, Region) {
        let backed = ReachBacking {
            runs: vec![run(BASE, BLOCK), run(BASE + 2 * BLOCK, 2 * BLOCK)],
            device: vec![range(BASE + BLOCK, BLOCK)],
        };
        (backed, image(0))
    }

    #[test]
    fn the_device_ranges_of_a_reach_are_the_bytes_no_bound_range_holds() {
        let reach = range(BASE, 4 * BLOCK);
        let end = BASE + 4 * BLOCK;
        // Every block bound: no device range.
        assert_eq!(unbound_parts(reach, &[(BASE, end)]), Ok(vec![]));
        // The second block unbound: it is the one device range, the bound runs on both sides stay.
        assert_eq!(unbound_parts(reach, &[(BASE, BASE + BLOCK), (BASE + 2 * BLOCK, end)]), Ok(vec![range(BASE + BLOCK, BLOCK)]));
        // The first and the last, and a hole between two bound blocks.
        assert_eq!(unbound_parts(reach, &[(BASE + BLOCK, BASE + 2 * BLOCK), (BASE + 3 * BLOCK, BASE + 3 * BLOCK + 8)]),
            Ok(vec![range(BASE, BLOCK), range(BASE + 2 * BLOCK, BLOCK), range(BASE + 3 * BLOCK + 8, BLOCK - 8)]));
        // Nothing bound: the whole reach is the device's.
        assert_eq!(unbound_parts(reach, &[]), Ok(vec![reach]));
        // An empty reach is no reach (`checked_end`); a pair outside the reach, backwards or out of order is refused, not guessed.
        assert_eq!(unbound_parts(range(BASE, 0), &[]), Err("resource_invalid_range"));
        for bad in [vec![(BASE - 1, BASE + 8)], vec![(BASE, end + 1)], vec![(BASE + 8, BASE)], vec![(BASE + 8, BASE + 16), (BASE, BASE + 4)]] {
            assert_eq!(unbound_parts(reach, &bad), Err("resource_invalid_range"), "{bad:x?}");
        }
    }

    #[test]
    fn a_partly_unbound_reach_gives_bound_parts_with_their_own_runs_and_the_device_ranges_beside_them() {
        let (backed, region) = one_unbound();
        let parts = backed.bound_parts(region.bytes).unwrap();
        assert_eq!(parts.iter().map(|(bytes, _)| *bytes).collect::<Vec<_>>(), [range(BASE, BLOCK), range(BASE + 2 * BLOCK, 2 * BLOCK)]);
        assert_eq!(parts[0].1, [run(BASE, BLOCK)]);
        assert_eq!(parts[1].1, [run(BASE + 2 * BLOCK, 2 * BLOCK)]);
        assert_eq!(backed.device, [range(BASE + BLOCK, BLOCK)]);
        // A run that crosses the cut is clipped to each side (a run is split at a VMA edge, not at a block).
        let crossing = ReachBacking { runs: vec![run(BASE, 4 * BLOCK)], device: vec![range(BASE + BLOCK, BLOCK)] };
        let parts = crossing.bound_parts(region.bytes).unwrap();
        assert_eq!(parts[0].1.iter().map(|r| backing_bytes(*r)).collect::<Vec<_>>(), [range(BASE, BLOCK)]);
        assert_eq!(parts[1].1.iter().map(|r| backing_bytes(*r)).collect::<Vec<_>>(), [range(BASE + 2 * BLOCK, 2 * BLOCK)]);
        // Every block unbound: no part at all.
        let none = ReachBacking { runs: vec![], device: vec![region.bytes] };
        assert_eq!(none.bound_parts(region.bytes), Ok(vec![]));
    }

    #[test]
    fn a_fully_bound_reach_is_one_part_with_its_runs_as_they_were() {
        let runs = vec![run(BASE, 2 * BLOCK), run(BASE + 2 * BLOCK, 2 * BLOCK)];
        let backed = ReachBacking { runs: runs.clone(), device: vec![] };
        assert_eq!(backed.bound_parts(range(BASE, 4 * BLOCK)), Ok(vec![(range(BASE, 4 * BLOCK), runs)]));
        // A device range that does not meet the reach changes nothing.
        let elsewhere = ReachBacking { runs: vec![run(BASE, 4 * BLOCK)], device: vec![range(BASE + 8 * BLOCK, BLOCK)] };
        assert_eq!(elsewhere.bound_parts(range(BASE, 4 * BLOCK)), Ok(vec![(range(BASE, 4 * BLOCK), vec![run(BASE, 4 * BLOCK)])]));
    }

    /// The source layer of the restore holds the same bytes at SRC, one version piece per block.
    const SRC: u64 = 0x20_0000_0000;

    fn source_pieces(pieces: &[(u64, u64)]) -> Vec<(Region, VersionId)> {
        pieces.iter().enumerate().map(|(i, &(lo, len))| {
            let mut piece = image(0);
            piece.bytes = range(SRC + lo, len);
            (piece, VersionId(i as u64 + 1))
        }).collect()
    }

    fn pair(backed: &ReachBacking, inputs: &[(Region, VersionId)]) -> (Result<Vec<ImageInitialization>, &'static str>, usize) {
        let mut inputs = inputs.iter().peekable();
        let out = pair_restore_cell(image(0), range(SRC, 4 * BLOCK), Content::Native, backed, &mut inputs);
        (out, inputs.count())
    }

    fn shape(jobs: &[ImageInitialization]) -> Vec<(GuestRange, Vec<GuestRange>, Vec<(GuestRange, u64)>)> {
        jobs.iter().map(|job| (
            job.reach.bytes,
            job.backing.iter().map(|b| backing_bytes(*b)).collect(),
            job.stores.iter().map(|s| (s.region.bytes, s.origin.unwrap().0)).collect(),
        )).collect()
    }

    #[test]
    fn the_restore_of_a_partly_unbound_cell_stores_over_the_bound_runs_and_drops_the_sources_over_the_device() {
        let (backed, _) = one_unbound();
        // One source version per block: the second is over the device's block and has no destination.
        let inputs = source_pieces(&[(0, BLOCK), (BLOCK, BLOCK), (2 * BLOCK, BLOCK), (3 * BLOCK, BLOCK)]);
        let (jobs, left) = pair(&backed, &inputs);
        assert_eq!(left, 0, "every source piece is used or dropped");
        assert_eq!(shape(&jobs.unwrap()), [
            (range(BASE, BLOCK), vec![range(BASE, BLOCK)], vec![(range(BASE, BLOCK), 1)]),
            (range(BASE + 2 * BLOCK, 2 * BLOCK), vec![range(BASE + 2 * BLOCK, BLOCK), range(BASE + 3 * BLOCK, BLOCK)],
                vec![(range(BASE + 2 * BLOCK, BLOCK), 3), (range(BASE + 3 * BLOCK, BLOCK), 4)]),
        ]);
        // One source version over the whole cell: the device's block is the middle of it; it is used on both sides, never dropped.
        let whole = source_pieces(&[(0, 4 * BLOCK)]);
        let (jobs, left) = pair(&backed, &whole);
        assert_eq!(left, 0);
        assert_eq!(shape(&jobs.unwrap()), [
            (range(BASE, BLOCK), vec![range(BASE, BLOCK)], vec![(range(BASE, BLOCK), 1)]),
            (range(BASE + 2 * BLOCK, 2 * BLOCK), vec![range(BASE + 2 * BLOCK, 2 * BLOCK)], vec![(range(BASE + 2 * BLOCK, 2 * BLOCK), 1)]),
        ]);
        // The device's block at the end: the trailing source piece is dropped so the next cell's pieces line up.
        let tail = ReachBacking { runs: vec![run(BASE, 3 * BLOCK)], device: vec![range(BASE + 3 * BLOCK, BLOCK)] };
        let inputs = source_pieces(&[(0, 3 * BLOCK), (3 * BLOCK, BLOCK), (4 * BLOCK, 4 * BLOCK)]);
        let (jobs, left) = pair(&tail, &inputs);
        assert_eq!((jobs.unwrap().len(), left), (1, 1), "the next cell's piece is left for it");
        // At the start.
        let head = ReachBacking { runs: vec![run(BASE + BLOCK, 3 * BLOCK)], device: vec![range(BASE, BLOCK)] };
        let inputs = source_pieces(&[(0, BLOCK), (BLOCK, 3 * BLOCK)]);
        let (jobs, left) = pair(&head, &inputs);
        assert_eq!((shape(&jobs.unwrap())[0].0, left), (range(BASE + BLOCK, 3 * BLOCK), 0));
        // Nothing bound: no job, and every source piece of the cell is dropped.
        let gone = ReachBacking { runs: vec![], device: vec![range(BASE, 4 * BLOCK)] };
        let inputs = source_pieces(&[(0, 2 * BLOCK), (2 * BLOCK, 2 * BLOCK)]);
        let (jobs, left) = pair(&gone, &inputs);
        assert_eq!((jobs.unwrap().len(), left), (0, 0));
    }

    #[test]
    fn a_source_piece_over_a_bound_byte_is_still_named_and_the_next_cells_pieces_are_never_taken() {
        let (backed, _) = one_unbound();
        // A source layer short of its last block: the destination run with no source is a read before write, as it always was.
        let short = source_pieces(&[(0, BLOCK), (BLOCK, BLOCK), (2 * BLOCK, BLOCK)]);
        assert_eq!(pair(&backed, &short).0.err(), Some(hole::READ_BEFORE_WRITE));
        // A source that starts late over a destination run: those bytes have no source.
        let skewed = source_pieces(&[(0, BLOCK), (BLOCK, BLOCK), (2 * BLOCK + 8, 2 * BLOCK - 8)]);
        assert_eq!(pair(&backed, &skewed).0.err(), Some(hole::READ_BEFORE_WRITE));
        // The next cell's first piece (past this cell's source layer) is left for it, not dropped as a device piece.
        let mut inputs = source_pieces(&[(0, BLOCK), (BLOCK, BLOCK), (2 * BLOCK, 2 * BLOCK), (4 * BLOCK, 4 * BLOCK)]);
        let (jobs, left) = pair(&backed, &inputs);
        assert_eq!((jobs.unwrap().len(), left), (2, 1));
        // Without a device range nothing is dropped at all: a stray piece in the middle is the old refusal.
        let plain = ReachBacking { runs: vec![run(BASE, 4 * BLOCK)], device: vec![] };
        inputs.remove(1);
        assert!(pair(&plain, &inputs).0.is_err());
    }

    #[test]
    fn a_fully_bound_restore_cell_is_one_job_over_the_whole_reach_as_before() {
        let plain = ReachBacking { runs: vec![run(BASE, 2 * BLOCK), run(BASE + 2 * BLOCK, 2 * BLOCK)], device: vec![] };
        let inputs = source_pieces(&[(0, BLOCK), (BLOCK, 3 * BLOCK)]);
        let (jobs, left) = pair(&plain, &inputs);
        let jobs = jobs.unwrap();
        assert_eq!(left, 0);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].reach, image(0));
        assert_eq!(shape(&jobs), [(
            range(BASE, 4 * BLOCK),
            vec![range(BASE, BLOCK), range(BASE + BLOCK, BLOCK), range(BASE + 2 * BLOCK, 2 * BLOCK)],
            vec![(range(BASE, BLOCK), 1), (range(BASE + BLOCK, BLOCK), 2), (range(BASE + 2 * BLOCK, 2 * BLOCK), 2)],
        )]);
    }
}
