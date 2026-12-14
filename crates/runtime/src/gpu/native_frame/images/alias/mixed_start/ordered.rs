//! Compose exactly covered live cells in private scratch. A live image and
//! a recorded fill can each supply a disjoint byte window. The image's own
//! swizzle places its rows, and the destination's swizzle reads the result.

use super::*;
use crate::gpu::native_frame::images::{ledger::homes::CELL_LIMIT, refill::Cell};

#[path = "ordered/padding.rs"]
mod padding;

#[path = "ordered/residency.rs"]
mod residency;

#[derive(Debug)]
enum Proof {
    Cell { range: GuestRange, image: vk::Image, layer_stamp: u64, home_stamp: u64 },
    Fill { range: GuestRange, home_stamp: u64, word: u32 },
    Backing { range: GuestRange, recorded: Box<issue::seam::RecordedFill> },
    /// G487 carry (live): bytes no receipt orders, copied as memory holds them in queue order. `current` asks only that they are still where they
    /// were found (the buffer the arena places them in).
    Located { range: GuestRange, buf: BufRef },
    /// G487 carry (live): the source cell of a piece, with no receipt that its clip is ordered. The cell's image is the newest home by the homes
    /// table and the plan checked it; there is nothing to check again.
    Carried,
}

/// The census name of an ordered refill planned and run with a missing receipt (`record_ordered_alias_refill`, G487 carry): `stand_in:ordered_alias_owed`.
pub const ORDERED_ALIAS_OWED: &str = "ordered_alias_owed";

/// The census name of an ordered refill whose cells, in part or whole, were made from the memory after the holders of their bytes were written back
/// (`record_ordered_alias_refill`, G487 carry, unit N2b): a piece whose home kind or receipts the copy route does not serve (a level above 0, an unknown or
/// whole-surface home, a stencil home, two writes no order is known between), `stand_in:ordered_alias_writeback_owed`.
pub const ORDERED_ALIAS_WRITEBACK_OWED: &str = "ordered_alias_writeback_owed";

/// The census name of an ordered refill planned or run with a fact of the target image, or a pin of a mapping or an image identity, not asked
/// (`record_ordered_alias_refill`, G487 carry, unit N2b): `stand_in:ordered_alias_state_owed`.
pub const ORDERED_ALIAS_STATE_OWED: &str = "ordered_alias_state_owed";

// A live import can be writable by the CPU. In that case we may not
// materialize a constant from the old command. Copy the current bytes
// only when their exact dispatch, binding and GPU order are still known.
fn fill_buffer(arena: &dyn Arena, range: GuestRange, recorded: issue::seam::RecordedFill) -> Option<BufRef> {
    let delta = range.base.checked_sub(recorded.range.base)?;
    let stop = delta.checked_add(range.len)?;
    let b = recorded.point.buffer;
    let offset = b.offset.checked_add(delta)?;
    if range.len == 0 || stop > recorded.range.len || stop > b.len || b.buffer == vk::Buffer::null()
        || (offset | range.len) & 3 != 0 || !arena.ordered_fill(recorded, range)
    {
        return None;
    }
    offset.checked_add(range.len)?;
    let current = BufRef { offset, len: range.len, ..b };
    (arena.locate(range).ok()? == current).then_some(current)
}

/// How many halvings one cell's `locate` may take (`carry_cell_pieces`): a cell the arena spreads over several buffers is read in at most this many pieces.
const CARRY_LOCATE_BUDGET: u32 = 64;

/// G487 carry (unit N2c): `[a, b)` placed in the arena in as few pieces as it takes. The whole range when the arena places it; else the two halves,
/// each tried the same way, so a range the arena spreads over several buffers (or over buffers with a gap no byte lies in) is read piece by piece, the way
/// a buffer copy of several regions does. False: some single byte is not placed, or the budget ran out. Pure; cost: at most `CARRY_LOCATE_BUDGET` extra lookups.
fn locate_pieces(arena: &dyn Arena, a: u64, b: u64, out: &mut Vec<(u64, BufRef)>, budget: &mut u32) -> bool {
    if a >= b {
        return true;
    }
    if let Ok(buf) = arena.locate(GuestRange { base: a, len: b - a }) {
        out.push((a, buf));
        return true;
    }
    if b - a < 2 || *budget == 0 {
        return false;
    }
    *budget -= 1;
    let mid = a + (b - a) / 2;
    locate_pieces(arena, a, mid, out, budget) && locate_pieces(arena, mid, b, out, budget)
}

/// G487 carry (unit N2c): where the bytes of the cell `[lo, hi)` are read from, in address order: (first byte, length, Some(arena buffer) or None for a part
/// the save names non-resident). A non-resident part has no memory behind it, so it takes the device's value, zero (owner G391, the value a strict device
/// gives a non-resident region, as a dense image's creation takes it), by a buffer fill in the scratch; every other part is copied byte for byte from the
/// arena's buffer (a copy of a buffer has no alignment rule). None: a part the arena does not place at all, or a non-resident part a fill of words cannot
/// cover (its edges are not multiples of four bytes). Pure; cost: the cell's `non_resident_spans` and at most `CARRY_LOCATE_BUDGET` lookups.
fn carry_cell_pieces(arena: &dyn Arena, lo: u64, hi: u64) -> Option<Vec<(u64, u64, Option<BufRef>)>> {
    let whole = GuestRange { base: lo, len: hi.checked_sub(lo)? };
    let spans = if arena.non_resident(whole) { arena.non_resident_spans(whole) } else { Vec::new() };
    let mut out: Vec<(u64, u64, Option<BufRef>)> = Vec::new();
    let mut budget = CARRY_LOCATE_BUDGET;
    let mut cursor = lo;
    for (x, y) in spans.into_iter().chain(std::iter::once((hi, hi))) {
        let (x, y) = (x.max(cursor), y.min(hi));
        let mut placed = Vec::new();
        if !locate_pieces(arena, cursor, x.max(cursor), &mut placed, &mut budget) {
            return None;
        }
        out.extend(placed.into_iter().map(|(at, buf)| (at, buf.len, Some(buf))));
        if x < y {
            if (x | y) & 3 != 0 {
                return None;
            }
            out.push((x, y - x, None));
        }
        cursor = cursor.max(y);
    }
    Some(out)
}

#[derive(Debug)]
pub(in crate::gpu::native_frame::images) struct OrderedAliasTransfer {
    transfer: Transfer,
    proofs: Vec<Proof>,
    dense: Option<MapPin>,
    pins: Vec<residency::CellPin>,
    // Compressed sources read as texels: (base, image) whose metadata was plain at planning.
    plain: Vec<(u64, vk::Image)>,
    // Image layers written after an arena piece's home and scattered over it (`unhomed_newer`): (base, layer, image, write stamp).
    newer: Vec<(u64, u32, vk::Image, u64)>,
    // G487 carry: some byte of the plan has no receipt (`Proof::Located`, `Proof::Carried`), so the refill is counted as an owed read.
    carried: bool,
    // The target image's base, for that count.
    target: u64,
    // G487 carry (unit N2b): the holders' ranges written back to the arena before the transfer reads it, oldest write first (`carry_holders`). Empty without carry.
    writebacks: Vec<GuestRange>,
    // G487 carry (unit N2b): a fact of the target image or a pin was not asked (counted `ORDERED_ALIAS_STATE_OWED`).
    state_owed: bool,
}

// A PRT cell can take an ordered copy only while all bytes remain
// mapped and no pending map update can replace the result. Keep the exact
// plan generation. A new generation must replan even after a remap to the
// same address. Every source still requires a separate writer receipt.
struct MapPin {
    whole: GuestRange,
    generation: u64,
    pending: std::sync::Arc<sparse::host::PendingMaps>,
}

impl std::fmt::Debug for MapPin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MapPin").field("whole", &self.whole).field("generation", &self.generation).finish()
    }
}

impl MapPin {
    fn current(&self, arena: &dyn Arena, generation: u64) -> bool {
        generation == self.generation && !self.pending.waiting() && !arena.non_resident(self.whole)
            && arena.non_resident_spans(self.whole).is_empty()
    }
}

impl OrderedAliasTransfer {
    fn current(&self, arena: &dyn Arena) -> bool {
        let Some(epoch) = arena.clip_epoch() else {
            return false;
        };
        if self.dense.as_ref().is_some_and(|d| !d.current(arena, epoch.1))
            || self.pins.iter().any(|p| !p.current(arena, epoch.1))
        {
            return false;
        }
        self.proofs.iter().all(|p| match *p {
            Proof::Cell { range, image, layer_stamp, home_stamp } => {
                arena.ordered_cell_clip(range, image, layer_stamp, home_stamp)
            }
            Proof::Fill { range, home_stamp, word } => arena.ordered_arena_word(range, home_stamp) == Some(word),
            Proof::Backing { range, ref recorded } => fill_buffer(arena, range, **recorded).is_some(),
            Proof::Located { range, buf } => arena.locate(range).ok() == Some(buf),
            Proof::Carried => true,
        }) && arena.clip_epoch() == Some(epoch)
    }
}

impl OrderedAliasTransfer {
    /// G487 carry (unit N2c): `current` where an order receipt that no longer matches is no reason to stop. A receipt (`Proof::Cell`, `Proof::Fill`) says
    /// the bytes were ordered when the plan was made; the copy reads the arena and the images as they stand when it is recorded, in queue order, so the
    /// bytes are the game's own whatever the receipt now says (counted, `ORDERED_ALIAS_STATE_OWED`). What stays is where the bytes are found: the
    /// mapping epoch, the pins, and every buffer a piece is copied from (`Located`, `Backing`): a buffer that moved would be read at the wrong place,
    /// and no PC way reads memory from where it no longer is. Pure.
    fn current_carry(&self, arena: &dyn Arena) -> bool {
        let Some(epoch) = arena.clip_epoch() else {
            return false;
        };
        if self.dense.as_ref().is_some_and(|d| !d.current(arena, epoch.1))
            || self.pins.iter().any(|p| !p.current(arena, epoch.1))
        {
            return false;
        }
        self.proofs.iter().all(|p| match *p {
            Proof::Cell { .. } | Proof::Fill { .. } | Proof::Carried => true,
            Proof::Backing { range, ref recorded } => fill_buffer(arena, range, **recorded).is_some(),
            Proof::Located { range, buf } => arena.locate(range).ok() == Some(buf),
        }) && arena.clip_epoch() == Some(epoch)
    }
}

#[derive(Clone)]
struct Source<'a> {
    image: vk::Image,
    layout: &'a NativeLayout,
    base: u64,
    windows: Vec<(u64, u64)>,
}

impl Entry {
    /// A level-zero array slice or one complete single-level volume.
    /// The layout and the ledger must agree on both its stride and its address.
    pub(in crate::gpu::native_frame::images) fn ordered_source_layer(&self, writer: u64, layer: u32) -> Option<GuestRange> {
        // Shape only. Callers check the physical binding of the selected
        // cell before publishing a receipt or reading this source.
        if self.compressed() { return None; }
        self.ordered_source_shape(writer, layer)
    }

    /// The same slice whatever the surface's compression. A caller that reads
    /// a compressed source as texels must hold its plain metadata.
    pub(in crate::gpu::native_frame::images) fn ordered_source_shape(&self, writer: u64, layer: u32) -> Option<GuestRange> {
        let layout = plain_layout(self).ok()?;
        if in_device_runs(&self.device_value, layer) { return None; }
        if self.levels != 1 || layer >= self.layers || layout.linear || layout.mips[0].tail.is_some() {
            return None;
        }
        if (layout.mips[0].texel_w, layout.mips[0].texel_h) != (self.width, self.height) {
            return None;
        }
        let len = layout.slice_size;
        let total = len.checked_mul(u64::from(self.layers))?;
        let base = writer.checked_add(len.checked_mul(u64::from(layer))?)?;
        let end = base.checked_add(len)?;
        (self.range == Some((writer, total)) && end <= writer.checked_add(total)? && self.cell_span(0, layer)? == (base, end))
            .then_some(GuestRange { base, len })
    }
}

/// Prove every byte of a layer-relative image clip has a texel. Each thin block
/// is a bijection over its padded coordinates. Check fully covered blocks
/// by their geometry, then exclude padding from the at most two cut blocks
/// using the same full-coordinate swizzle as the scatter.
fn occupied_clip(layout: &NativeLayout, layer: u32, lo: u64, hi: u64) -> Option<()> {
    // A thick layout is one whole volume with no array layer.
    if layout.thick.is_some() {
        return if layer == 0 { super::volume::occupied_clip(layout, lo, hi) } else { None };
    }
    let mip = 0;
    let m = layout.mips.get(mip)?;
    if layout.linear
        || layout.thick.is_some()
        || layout.msaa.is_some()
        || m.tail.is_some()
        || m.texel_w != m.width
        || m.texel_h != m.height
    {
        return None;
    }
    let bytes = 1u64.checked_shl(layout.block_log2)?;
    let elem = 1u64.checked_shl(layout.elem_log2)?;
    let (bw, bh) = (layout.block_w, layout.block_h);
    if u64::from(bw).checked_mul(u64::from(bh))?.checked_mul(elem)? != bytes {
        return None;
    }
    let start = lo.checked_sub(m.offset)?;
    let stop = hi.checked_sub(m.offset)?;
    let (_, mip_bytes) = layout.level_bytes(mip.try_into().ok()?)?;
    let pitch = u64::from(m.pitch / bw);
    if hi > layout.slice_size || stop > mip_bytes || start >= stop || pitch == 0 {
        return None;
    }
    let first_full = start.div_ceil(bytes);
    let full_end = stop / bytes;
    if first_full < full_end {
        let columns = u64::from(m.width / bw);
        let rows = u64::from(m.height / bh);
        let last = full_end - 1;
        let last_row = last / pitch;
        if last_row >= rows || (columns < pitch && (first_full / pitch != last_row || last % pitch >= columns)) {
            return None;
        }
    }

    let edge = |a: u64, b: u64| {
        let block = a / bytes;
        let x0 = u32::try_from((block % pitch) * u64::from(bw)).ok()?;
        let y0 = u32::try_from((block / pitch) * u64::from(bh)).ok()?;
        let x1 = x0.checked_add(bw)?;
        let y1 = y0.checked_add(bh)?;
        if x1 > m.pitch || y1 > m.padded_height {
            return None;
        }
        let w = m.width.min(x1).max(x0);
        let h = m.height.min(y1).max(y0);
        if w == x1 && h == y1 {
            return Some(());
        }
        if u64::from(w - x0) * u64::from(h - y0) * elem < b - a {
            return None;
        }
        // offset includes the layer stride and its in-block XOR. device_words
        // takes a clip relative to the same slice, including for edge padding.
        let origin = u64::from(layer).checked_mul(layout.slice_size)?.checked_add(m.offset)?;
        let a = origin.checked_add(a)?;
        let b = origin.checked_add(b)?;
        let intersects = |x, y| {
            let at = layout.offset(mip, layer, x, y);
            at < b && at + elem > a
        };
        let right = w < x1 && (y0..h).any(|y| (w..x1).any(|x| intersects(x, y)));
        let bottom = (h..y1).any(|y| (x0..x1).any(|x| intersects(x, y)));
        (!right && !bottom).then_some(())
    };
    if start % bytes != 0 {
        let end = stop.min(first_full * bytes);
        edge(start, end)?;
        if end == stop {
            return Some(());
        }
    }
    if stop % bytes != 0 {
        edge(full_end * bytes, stop)?;
    }
    Some(())
}

/// Records a bounded sample of every planning outcome. An exact target and
/// command can still be selected for a single record. Disabled by default.
fn new_target(seen: &mut std::collections::BTreeMap<&'static str, Vec<u64>>, phase: &'static str, base: u64) -> bool {
    let targets = seen.entry(phase).or_default();
    if targets.len() >= 4 || targets.contains(&base) {
        return false;
    }
    targets.push(base);
    true
}

#[cfg(test)]
#[test]
fn ordered_trace_keeps_new_phases_after_repeated_images() {
    let mut seen = std::collections::BTreeMap::new();
    assert!(new_target(&mut seen, "target_layout", 9));
    assert!(!new_target(&mut seen, "target_layout", 9));
    for base in 1..=3 {
        assert!(new_target(&mut seen, "target_layout", base));
    }
    assert!(!new_target(&mut seen, "target_layout", 5));
    assert!(new_target(&mut seen, "home_tail", 5));
    assert!(new_target(&mut seen, "planned", 9));
}

/// The drop record uses only planner state and the held image ledger.
struct RefillProbe<'a, D: ImageDiagnostics> {
    images: &'a NativeImages<D>,
    base: u64,
    cmd: String,
    phase: &'static str,
    cells: usize,
    cell: Option<(u32, u32)>,
    span: Option<(u64, u64)>,
    cursor: Option<u64>,
    piece: Option<crate::gpu::native_frame::images::ledger::homes::Piece>,
}

impl<'a, D: ImageDiagnostics> RefillProbe<'a, D> {
    fn select(images: &'a NativeImages<D>, base: u64, cells: usize) -> Option<Self> {
        use std::sync::{OnceLock, atomic::{AtomicBool, Ordering::Relaxed}};

        enum Filter { All, At(u64, String) }
        static FILTER: OnceLock<Option<Filter>> = OnceLock::new();
        static REPORTED: AtomicBool = AtomicBool::new(false);
        let selected = FILTER.get_or_init(|| {
            let raw = std::env::var("DS_LIVE_ORDERED_REFILL_TRACE").ok()?;
            if raw == "all" {
                return Some(Filter::All);
            }
            let (base, cmd) = raw.split_once(',')?;
            let base = u64::from_str_radix(base.strip_prefix("0x").unwrap_or(base), 16).ok()?;
            (!cmd.is_empty()).then(|| Filter::At(base, cmd.to_owned()))
        }).as_ref()?;
        let cmd = match selected {
            Filter::All => String::new(),
            Filter::At(wanted_base, wanted_cmd) => {
                if base != *wanted_base || REPORTED.load(Relaxed) {
                    return None;
                }
                let cmd = crate::gpu::native_frame::compute::cmd_name(images.contents.ledger.cmd);
                if cmd != *wanted_cmd || REPORTED.swap(true, Relaxed) {
                    return None;
                }
                cmd
            }
        };
        Some(Self { images, base, cmd, phase: "eligibility", cells, cell: None, span: None, cursor: None, piece: None })
    }

    #[inline]
    fn at(probe: &mut Option<Self>, phase: &'static str) {
        if let Some(probe) = probe {
            probe.phase = phase;
        }
    }
}

impl<D: ImageDiagnostics> Drop for RefillProbe<'_, D> {
    #[cold]
    fn drop(&mut self) {
        let images = self.images;
        let ledger = &images.contents.ledger;
        if self.cmd.is_empty() {
            static SEEN: std::sync::Mutex<std::collections::BTreeMap<&'static str, Vec<u64>>> =
                std::sync::Mutex::new(std::collections::BTreeMap::new());
            if !new_target(&mut SEEN.lock().unwrap_or_else(|e| e.into_inner()), self.phase, self.base) {
                return;
            }
            self.cmd = crate::gpu::native_frame::compute::cmd_name(ledger.cmd);
        }
        let source = self.piece.and_then(|(_, _, home, _)| match home {
            Home::Cell { base, layer, .. } => Some((
                images.active.surfaces.get(&base).map(|entry| (entry.image, entry.width, entry.height, entry.sw_mode, entry.slice)),
                ledger.latest_layer.get(&(base, layer)).copied(),
            )),
            _ => None,
        });
        let debt = self.piece.and_then(|(lo, _, _, _)| images.alias_record(self.base).and_then(|rec| {
            rec.alias.get(rec.alias.partition_point(|span| span.1 <= lo)).copied()
        }));
        // The generic unhomed_newer phase used to hide whether one competing surface,
        // lack of layer geometry, or two overlapping writers blocked an image piece.
        // Walk the existing store only after the once-per-target trace gate.
        let mut conflicts = Vec::new();
        if self.phase == "unhomed_newer" || self.phase == "cell_newer_writer" {
            if let Some((a, b, _, mark)) = self.piece {
                let target = images.active.surfaces.get(&self.base).map(|e| e.image);
                for (&owner, e) in &images.active.surfaces {
                    if owner == self.base || Some(e.image) == target { continue; }
                    let Some((lo, size)) = e.range else { continue };
                    let Some(hi) = lo.checked_add(size) else { continue };
                    let Some(&latest) = ledger.latest.get(&owner) else { continue };
                    if latest <= mark || a >= hi || b <= lo { continue; }
                    let slice = e.slice.filter(|&n| !e.volume && n != 0);
                    let layer = slice.and_then(|n| u32::try_from((a.max(lo) - lo) / n).ok());
                    let last = layer.and_then(|y| ledger.latest_layer.get(&(owner, y)).copied());
                    conflicts.push((owner, lo, hi, e.format, slice, layer, last, latest, e.volume));
                    if conflicts.len() == 8 { break; }
                }
            }
        }
        let reader = crate::gpu::native_frame::live::dcc_probe_reader();
        crate::info!("NFRAME LIVE ordered_refill {} reader={reader:x?} target={:#x} phase={} cells={} cell={:?} span={:x?} cursor={:x?} piece={:x?} source={source:x?} debt={debt:x?} near={conflicts:x?} live={} unplaced={}",
            self.cmd, self.base, self.phase, self.cells, self.cell, self.span, self.cursor, self.piece,
            images.retirement.live_retire, ledger.homes.unplaced);
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn plan_ordered_alias_refill(
        &self,
        arena: &dyn Arena,
        base: u64,
        cells: &[Cell],
        caps: TransferCaps,
    ) -> Option<OrderedAliasTransfer> {
        let mut probe = RefillProbe::select(self, base, cells.len());
        if !self.retirement.live_retire || cells.is_empty() {
            return None;
        }
        // G487 carry (unit N2b): a write the home table could not place (`unplaced`) leaves the table short, not the memory wrong: the holders are written back
        // by the layers they hold (`carry_holders`), so the plan goes on and is counted. Strict and replays stop as before.
        let carry = self.carrying();
        let mut state_owed = false;
        if self.contents.ledger.homes.unplaced != 0 {
            if !carry {
                return None;
            }
            state_owed = true;
        }
        // G487 carry (live): a piece whose receipt is missing is not a reason to stop. The source cell's image is the newest home by the homes table,
        // an arena piece is the memory's, and both are copied as they stand in queue order (the recorder orders each copy after the writes before it);
        // the refill is counted (`ORDERED_ALIAS_OWED`). Strict, replays and every other store keep the receipts as the only route.
        let mut carried = false;
        RefillProbe::at(&mut probe, "epoch");
        let epoch = arena.clip_epoch()?;
        RefillProbe::at(&mut probe, "target_entry");
        let dst = self.active.surfaces.get(&base)?;
        RefillProbe::at(&mut probe, "target_layout");
        let layout = match plain_layout(dst) {
            Ok(layout) => layout,
            Err(why) => {
                RefillProbe::at(&mut probe, why);
                return None;
            }
        };
        // Every target cell is rewritten whole by the native image's own copy, so no destination byte is read. A compressed
        // surface's data bytes are texels only where its metadata is current and plain (`meta_plain_of`, the refill gate's own
        // test): the fill words and source texels below are then composed as the plain bytes they are. A source passes the same test.
        RefillProbe::at(&mut probe, "target_compressed");
        // G487 carry (unit N2b): the target's cells are rewritten whole from the memory, so its own compression state and the facts that prove its old
        // contents (`stale`, `incomplete`, `prior_shape_wrote`, carried and deferred writers, an owed-every-cell record) are not asked: counted, not refused.
        if dst.compressed() && !self.meta_plain_of(base, dst) {
            if !carry {
                return None;
            }
            state_owed = true;
        }
        RefillProbe::at(&mut probe, "target_debt");
        let rec = self.alias_record(base)?;
        RefillProbe::at(&mut probe, "target_state");
        if dst.image == vk::Image::null() || (rec.alias.is_empty() && !(carry && rec.owes_every_cell())) {
            return None;
        }
        if dst.stale
            || dst.incomplete
            || dst.prior_shape_wrote
            || rec.owes_every_cell()
            || !dst.carried.is_empty()
            || !dst.deferred.is_empty()
        {
            if !carry {
                return None;
            }
            state_owed = true;
        }

        RefillProbe::at(&mut probe, "target_range");
        let (dst_base, dst_len) = dst.range?;
        let dst_end = dst_base.checked_add(dst_len)?;
        if dst_base != base || layout.slice_size.checked_mul(u64::from(dst.layers))? != dst_len {
            return None;
        }
        let dense = if let Some(d) = dst.dense.as_ref() {
            // G487 carry (unit N2b): a dense target whose bytes are not all mapped, or whose shape the pin does not take, is made without the pin; counted.
            let pin = 'dense: {
                RefillProbe::at(&mut probe, "target_dense_shape");
                if d.base != base || d.slice != layout.slice_size || d.layers != dst.layers
                    || d.view.is_some() || d.lo != 0 || d.hi != d.slice || d.mips != (0..layout.mips.len())
                    || d.depth_runs.is_some() || dst.depth_layout.is_some()
                {
                    break 'dense None;
                }
                RefillProbe::at(&mut probe, "target_dense_mapping");
                let Some(pending) = self.sparse.pending.as_ref() else { break 'dense None };
                let check = MapPin { whole: GuestRange { base, len: dst_len }, generation: epoch.1, pending: pending.clone() };
                if !d.spans.is_empty() || !check.current(arena, epoch.1) {
                    break 'dense None;
                }
                Some(check)
            };
            match pin {
                Some(check) => Some(check),
                None if carry => {
                    state_owed = true;
                    None
                }
                None => return None,
            }
        } else {
            None
        };
        let ledger = &self.contents.ledger;
        let mixed = cells.iter().any(|c| !rec.alias_only.contains(&(c.level, c.layer)));
        // The other held images meeting the target, for `unhomed_newer`. One walk of the surfaces per plan.
        let near: Vec<(u64, u64, u64)> = self.active.surfaces.iter().filter_map(|(&w, e)| {
            let (lo, len) = e.range?;
            let hi = lo.checked_add(len)?;
            (w != base && e.image != dst.image && lo < dst_end && base < hi).then_some((w, lo, hi))
        }).collect();
        let mut newer = Vec::new();
        let mut proofs = Vec::new();
        let mut pins = Vec::new();
        let mut plain = Vec::new();
        let mut sources: BTreeMap<(u64, u32), Source> = BTreeMap::new();
        let mut target = Vec::new();
        let mut fills = Vec::new();
        let mut reads = Vec::new();
        let mut scratch_base = u64::MAX;
        let mut scratch_end = 0;
        let mut holders: Vec<(u64, GuestRange)> = Vec::new();
        for c in cells {
            let key = (c.level, c.layer);
            if let Some(probe) = &mut probe {
                probe.phase = "target_cell";
                probe.cell = Some(key);
                probe.span = None;
                probe.cursor = None;
                probe.piece = None;
            }
            if c.layer >= dst.layers || (!rec.cells.contains(&key) && !(carry && rec.owes_every_cell())) {
                return None;
            }
            let layer_base = base.checked_add(u64::from(c.layer).checked_mul(layout.slice_size)?)?;
            let (lo, hi) = dst.cell_span(c.level, c.layer)?;
            if let Some(probe) = &mut probe {
                probe.span = Some((lo, hi));
            }
            let window = (lo.checked_sub(layer_base)?, hi.checked_sub(layer_base)?);
            let mip = layout.mips.get(c.level as usize)?;
            let mip_bytes = if dst.volume { layout.slice_size } else {
                u64::from(mip.pitch).checked_mul(u64::from(mip.padded_height))?
                    .checked_mul(1u64.checked_shl(layout.elem_log2)?)?
            };
            if lo >= hi
                || hi > dst_end
                || window != c.window
                || window != (mip.offset, mip.offset.checked_add(mip_bytes)?)
                || mip.tail.is_some()
                || mip.texel_w != mip.width
                || mip.texel_h != mip.height
                || in_device_runs(&dst.device_value, c.layer)
            {
                return None;
            }
            // G487 carry (unit N2b): bytes a skipped writer voided, and a colour store of the target cell not yet published, are the game's own memory and
            // the queue order of the recorder; counted.
            if self.refills.voided.overlaps(lo, hi) || ledger.pending_color_store((base, c.level, c.layer)) {
                if !carry {
                    return None;
                }
                state_owed = true;
            }
            let range = GuestRange { base: lo, len: hi - lo };
            if dst.sparse.is_some() {
                match self.pin_ordered_cell(arena, dst, base, key, range, epoch.1) {
                    Ok(pin) => pins.push(pin),
                    Err(why) => {
                        RefillProbe::at(&mut probe, why);
                        if !carry {
                            return None;
                        }
                        state_owed = true;
                    }
                }
            }
            RefillProbe::at(&mut probe, "target_backing");
            // A byte of a save's hole (a replay only: a live arena names none) is no byte of the game's: nothing exists there to read.
            if arena.save_hole(range).is_some() {
                return None;
            }
            // Unit N2c, G487 carry: a cell over non-resident memory, or over bytes another surface's metadata or a depth image's stencil plane holds, is not
            // a refusal. The pieces of the home table are not walked (they cannot say what a non-resident byte or an auxiliary byte holds): the cell is
            // made the way a PC engine reads memory, the holders of its bytes written back oldest first, then the arena read (the resident parts byte for
            // byte, the non-resident parts as the device's zero), counted. Strict and replays refuse as before.
            let force_whole = arena.non_resident(range) || !self.alias_transfer_aux_clear(range);
            if force_whole {
                if !carry {
                    return None;
                }
                state_owed = true;
            }
            // A mapping no pin proves: the memory is the game's as it is mapped now (the pins' own refusal names stay the strict answer).
            if (arena.prt_region(range) && dense.is_none() && dst.sparse.is_none()) || arena.unordered_sparse_map(range, false) {
                if !carry {
                    return None;
                }
                state_owed = true;
            }
            // G487 carry (unit N2b): every piece of the cell is tried by the receipts and copies below (`walk`). Where one cannot be (a home kind the copy has no
            // route for: a level above 0, an unknown or whole-surface home, a stencil home; two writes no order is known between; a source whose state or
            // pins are not proven), what the walk added is taken back and the whole cell is made the way a PC engine reads memory: the holders of its bytes are
            // written back to the arena, oldest write first (`carry_holders`), and the cell reads the arena. Strict and replays stop at the first piece as before.
            let mark = carry.then(|| (proofs.len(), reads.len(), fills.len(), newer.len(), plain.len(), pins.len(), sources.clone(), scratch_base, carried));
            let walked: Option<()> = (|| -> Option<()> {
                if force_whole {
                    return None;
                }
                let mut cursor = lo;
                let target_cell = BTreeSet::from([key]);
                for (a, b, home, home_stamp) in ledger.homes.pieces(lo, hi) {
                    // Every byte needs a current home, including source padding
                    // that aliases destination texels. Bound private scatter work.
                    if let Some(probe) = &mut probe {
                        probe.phase = "home_coverage";
                        probe.cursor = Some(cursor);
                        probe.piece = Some((a, b, home, home_stamp));
                    }
                    if (mixed && proofs.len() >= CELL_LIMIT) || a != cursor || b <= a || home_stamp == 0 {
                        return None;
                    }
                    let range = GuestRange { base: a, len: b - a };
                    // A held image layer written after this piece's home reached these bytes, yet the table never got that write
                    // (pm11si gfx#2064: the R32 layer 0x10cbb00000 written at 0x19b under the fill f9). Over an arena piece the
                    // receipted arena bytes seed the piece, padding included, and the layer's texels are scattered over them. Over
                    // another image's cell the two scatters would have no order: refused. A layer that cannot be read stops the plan.
                    RefillProbe::at(&mut probe, "unhomed_newer");
                    let unhomed = self.unhomed_newer(&near, (a, b), home_stamp)?;
                    match home {
                        Home::Arena => for &(w, y, window, stamp) in &unhomed {
                            RefillProbe::at(&mut probe, "unhomed_newer_source");
                            if mixed && proofs.len() + newer.len() >= CELL_LIMIT {
                                return None;
                            }
                            let source = self.active.surfaces.get(&w)?;
                            let slice = source.ordered_source_shape(w, y)?;
                            let key = (w, 0, y);
                            if source.image == vk::Image::null()
                                || source.stale
                                || source.incomplete
                                || source.prior_shape_wrote
                                || window.0 < slice.base
                                || window.1 > slice.base.checked_add(slice.len)?
                                || !ledger.recorded.contains(&key)
                                || !ledger.cover_full(&key)
                                || ledger.dropped.contains(&key)
                                || ledger.refused.contains(&key)
                                || ledger.pending_color_store(key)
                            {
                                return None;
                            }
                            if source.compressed() {
                                if source.aspect != vk::ImageAspectFlags::COLOR || !self.meta_plain_of(w, source) {
                                    return None;
                                }
                                if !plain.contains(&(w, source.image)) {
                                    plain.push((w, source.image));
                                }
                            }
                            if (source.sparse.is_some() || source.dense.is_some()) && !sources.contains_key(&(w, y)) {
                                match self.pin_ordered_cell(arena, source, w, (0, y), slice, epoch.1) {
                                    Ok(pin) => pins.push(pin),
                                    Err(why) => { RefillProbe::at(&mut probe, why); return None; }
                                }
                            }
                            let source_layout = source.layout.as_ref().ok()?;
                            if !self.ordered_creation_piece(base, dst, caps, w, source, y, window, &target_cell) {
                                return None;
                            }
                            sources
                                .entry((w, y))
                                .or_insert_with(|| Source { image: source.image, layout: source_layout, base: slice.base, windows: Vec::new() })
                                .windows
                                .push(window);
                            scratch_base = scratch_base.min(slice.base);
                            newer.push((w, y, source.image, stamp));
                        },
                        Home::Cell { base: writer, .. } => {
                            if unhomed.iter().any(|n| n.0 != writer) {
                                RefillProbe::at(&mut probe, "cell_newer_writer");
                                return None;
                            }
                        }
                        _ => {}
                    }
                    if let Some(probe) = &mut probe {
                        probe.phase = match home {
                            Home::Arena => "arena_alignment",
                            Home::Cell { level: 0, .. } => "cell_source_entry",
                            _ => "unsupported_home",
                        };
                    }
                    let proof = match home {
                        Home::Arena => {
                            // The receipt records a constant GPU fill. Replay the
                            // same word in private scratch without reading backing.
                            if (a | b) & 3 != 0 {
                                return None;
                            }
                            RefillProbe::at(&mut probe, "arena_word_receipt");
                            if let Some(word) = arena.ordered_arena_word(range, home_stamp) {
                                fills.push((a, b - a, word));
                                Proof::Fill { range, home_stamp, word }
                            } else {
                                RefillProbe::at(&mut probe, "arena_backing");
                                let fill = self.guest_reads.homes.lock().recorded_fill(home_stamp);
                                let backed = fill
                                    .filter(|fill| home_stamp > fill.point.start.before && proofs.len() < CELL_LIMIT)
                                    .and_then(|fill| Some((fill_buffer(arena, range, fill)?, fill)));
                                match backed {
                                    Some((buf, fill)) => {
                                        reads.push((a, buf));
                                        Proof::Backing { range, recorded: Box::new(fill) }
                                    }
                                    // G487 carry: no receipt orders the arena's bytes here, so they are copied as the arena holds them.
                                    None if carry && proofs.len() < CELL_LIMIT => {
                                        let buf = arena.locate(range).ok().filter(|b| (b.offset | b.len) & 3 == 0)?;
                                        carried = true;
                                        reads.push((a, buf));
                                        Proof::Located { range, buf }
                                    }
                                    None => return None,
                                }
                            }
                        }
                        Home::Cell { base: writer, level: 0, layer } => {
                            let source = self.active.surfaces.get(&writer)?;
                            RefillProbe::at(&mut probe, "cell_source_layout");
                            let slice = source.ordered_source_shape(writer, layer)?;
                            // A compressed source's data bytes are its texels only while its metadata is
                            // current and plain, the target's own test. The receipt is colour only. The
                            // plan pins the state and recording checks it again.
                            RefillProbe::at(&mut probe, "cell_source_compressed");
                            if source.compressed() {
                                if source.aspect != vk::ImageAspectFlags::COLOR || !self.meta_plain_of(writer, source) {
                                    return None;
                                }
                                if !plain.contains(&(writer, source.image)) {
                                    plain.push((writer, source.image));
                                }
                            }
                            if (source.sparse.is_some() || source.dense.is_some()) && !sources.contains_key(&(writer, layer)) {
                                match self.pin_ordered_cell(arena, source, writer, (0, layer), slice, epoch.1) {
                                    Ok(pin) => pins.push(pin),
                                    Err(why) => { RefillProbe::at(&mut probe, why); return None; }
                                }
                            }
                            let source_layout = source.layout.as_ref().ok()?;
                            let source_key = (writer, 0, layer);
                            RefillProbe::at(&mut probe, "cell_source_stamp");
                            let layer_stamp = ledger.latest_layer.get(&(writer, layer)).copied()?;
                            RefillProbe::at(&mut probe, "cell_alias_debt");
                            let debt = rec.alias.get(rec.alias.partition_point(|s| s.1 <= a))?;
                            RefillProbe::at(&mut probe, "cell_source_state");
                            if writer == base
                                || source.image == dst.image
                                || source.image == vk::Image::null()
                                || source.stale
                                || source.incomplete
                                || source.prior_shape_wrote
                                || a < slice.base
                                || b > slice.base.checked_add(slice.len)?
                                || debt.0 > a
                                || debt.1 < b
                                || debt.2 != writer
                                || layer_stamp < home_stamp
                                || !ledger.recorded.contains(&source_key)
                                || !ledger.cover_full(&source_key)
                                || ledger.dropped.contains(&source_key)
                                || ledger.refused.contains(&source_key)
                                || ledger.pending_color_store(source_key)
                            {
                                return None;
                            }
                            RefillProbe::at(&mut probe, "cell_transfer_legality");
                            if !self.ordered_creation_piece(base, dst, caps, writer, source, layer, (a, b), &target_cell) {
                                return None;
                            }
                            RefillProbe::at(&mut probe, "cell_occupied_bytes");
                            if occupied_clip(source_layout, layer, a - slice.base, b - slice.base).is_none() {
                                // Bytes the source layout skips still hold the arena write kept under the cell.
                                RefillProbe::at(&mut probe, "cell_source_padding");
                                match self.ordered_source_padding(arena, source_layout, layer, slice, (a, b), home_stamp) {
                                    Some(padding) => {
                                        if proofs.len() + padding.proofs.len() >= CELL_LIMIT {
                                            return None;
                                        }
                                        reads.extend(padding.reads);
                                        proofs.extend(padding.proofs);
                                    }
                                    // G487 carry: the bytes the source layout skips are the memory's. The clip is seeded from the arena as it holds
                                    // it and the cell's texels are scattered over it, so only those bytes are the image's.
                                    None if carry && proofs.len() < CELL_LIMIT => {
                                        let clip = GuestRange { base: a, len: b - a };
                                        let buf = arena.locate(clip).ok().filter(|r| (r.offset | r.len) & 3 == 0)?;
                                        carried = true;
                                        reads.push((a, buf));
                                        proofs.push(Proof::Located { range: clip, buf });
                                    }
                                    None => return None,
                                }
                            }
                            RefillProbe::at(&mut probe, "cell_ordered_receipt");
                            let receipted = arena.ordered_cell_clip(range, source.image, layer_stamp, home_stamp);
                            if !receipted && !carry {
                                if probe.is_some() {
                                    self.trace_home_conflict("ordered_cell_receipt", Some(base), (a, b), writer,
                                        (slice.base, slice.base + slice.len), Some(layer), Some(layer_stamp));
                                }
                                return None;
                            }
                            sources
                                .entry((writer, layer))
                                .or_insert_with(|| Source {
                                    image: source.image,
                                    layout: source_layout,
                                    base: slice.base,
                                    windows: Vec::new(),
                                })
                                .windows
                                .push((a, b));
                            scratch_base = scratch_base.min(slice.base);
                            if receipted {
                                Proof::Cell { range, image: source.image, layer_stamp, home_stamp }
                            } else {
                                carried = true;
                                Proof::Carried
                            }
                        }
                        _ => return None,
                    };
                    proofs.push(proof);
                    cursor = b;
                }
                if let Some(probe) = &mut probe {
                    probe.phase = "home_tail";
                    probe.cursor = Some(cursor);
                    probe.piece = None;
                }
                if cursor != hi {
                    return None;
                }
                Some(())
            })();
            if walked.is_none() {
                let (np, nr, nf, nn, npl, npi, saved, sb, was_carried) = mark?;
                proofs.truncate(np);
                reads.truncate(nr);
                fills.truncate(nf);
                newer.truncate(nn);
                plain.truncate(npl);
                pins.truncate(npi);
                sources = saved;
                scratch_base = sb;
                carried = was_carried;
                RefillProbe::at(&mut probe, "carry_written_back");
                // The cell's bytes as the arena holds them after the write-backs, in the pieces the arena places them in (`carry_cell_pieces`).
                for (at, len, buf) in carry_cell_pieces(arena, lo, hi)? {
                    match buf {
                        Some(buf) => {
                            reads.push((at, buf));
                            proofs.push(Proof::Located { range: GuestRange { base: at, len }, buf });
                        }
                        None => {
                            fills.push((at, len, 0));
                            proofs.push(Proof::Carried);
                        }
                    }
                }
                holders.extend(self.carry_holders(&near, (lo, hi)));
                carried = true;
            }
            target.push((lo, hi, layer_base, *c));
            scratch_base = scratch_base.min(layer_base);
            scratch_end = scratch_end.max(hi);
        }
        RefillProbe::at(&mut probe, "sources_or_epoch");
        // An earlier image debt can be entirely superseded by later
        // ordered arena writes. Every byte still needs the exact receipt
        // above, even when there is no image left to scatter.
        if proofs.is_empty() || arena.clip_epoch() != Some(epoch) {
            return None;
        }
        RefillProbe::at(&mut probe, "transfer_layout");
        target.sort_unstable_by_key(|t| t.0);
        if target.windows(2).any(|p| p[0].1 > p[1].0) {
            return None;
        }

        let mut transfer =
            Transfer { image: dst.image, guest_len: scratch_end.checked_sub(scratch_base)?, ..Transfer::default() };
        transfer.arena_fills.extend(fills.into_iter().map(|(at, len, word)| (at - scratch_base, len, word)));
        for (at, buf) in reads {
            let dst_offset = at.checked_sub(scratch_base)?;
            // A copy of a buffer has no alignment rule (Vulkan, vkCmdCopyBuffer): under carry a piece at any byte is placed where it lies (unit N2c). The fills and
            // the receipted pieces of the strict plan are words and stay four byte aligned.
            if (dst_offset & 3 != 0 && !carry) || dst_offset.checked_add(buf.len)? > transfer.guest_len {
                return None;
            }
            transfer.arena_copies.entry(buf.buffer).or_default().push(vk::BufferCopy {
                src_offset: buf.offset, dst_offset, size: buf.len,
            });
            transfer.arena_reads.push(buf);
        }
        let mut packed = 0;
        for ((_, layer), s) in sources {
            let m = &s.layout.mips[0];
            transfer.sources.entry(s.image).or_default().push(copy_region(Region {
                mip: 0,
                layer,
                buffer_offset: packed,
                width: m.texel_w,
                height: m.texel_h,
                depth: s.layout.thick.as_ref().map_or(1, |t| t.depth),
            }));
            let mut bytes = 0;
            for (a, b) in s.windows {
                let words = s.layout.device_words(0, layer, a - s.base, b - s.base)?;
                bytes = gpudetile::slot_bytes(words[7]);
                transfer.source_tiles.push(Tile { packed, guest: s.base - scratch_base, words });
            }
            packed = packed.checked_add(bytes)?;
        }
        let mut finish = 0u64;
        for (_, _, layer_base, c) in target {
            let m = layout.mips.get(c.level as usize)?;
            let words = layout.device_words(c.level as usize, c.layer, c.window.0, c.window.1)?;
            transfer.finish_copies.push(copy_region(Region {
                mip: c.level,
                layer: c.layer,
                buffer_offset: finish,
                width: m.texel_w,
                height: m.texel_h,
                depth: layout.thick.as_ref().map_or(1, |t| t.depth),
            }));
            transfer.finish_tiles.push(Tile { packed: finish, guest: layer_base - scratch_base, words });
            finish = finish.checked_add(gpudetile::slot_bytes(words[7]))?;
        }
        transfer.packed_len = packed.max(finish);
        RefillProbe::at(&mut probe, "planned");
        // The holders' write-backs, oldest write first, each range once.
        holders.sort_by_key(|h| h.0);
        let mut writebacks: Vec<GuestRange> = Vec::new();
        for (_, r) in holders {
            if !writebacks.contains(&r) {
                writebacks.push(r);
            }
        }
        Some(OrderedAliasTransfer { transfer, proofs, dense, pins, plain, newer, carried, target: base, writebacks, state_owed })
    }

    /// The layers of the `near` images (base, first byte, end) that meet `[a, b)` and were written after the piece's home was put
    /// (`latest_layer` newer than `home_stamp`): (base, layer, the layer's part of `[a, b)`, write stamp), in address order. Such a
    /// write reached the memory, but the homes table never got it, so the piece's home is not its newest bytes. None: a volume or a
    /// surface with no layer stride wrote there, or two such layers meet one byte (no order between the two images is known).
    /// Cost: two map lookups per near image, one per layer met.
    fn unhomed_newer(&self, near: &[(u64, u64, u64)], (a, b): (u64, u64), home_stamp: u64) -> Option<Vec<(u64, u32, (u64, u64), u64)>> {
        let ledger = &self.contents.ledger;
        let mut out = Vec::new();
        for &(w, lo, hi) in near {
            if hi <= a || b <= lo || ledger.latest.get(&w).is_none_or(|&s| s <= home_stamp) {
                continue;
            }
            let e = self.active.surfaces.get(&w)?;
            let slice = e.slice.filter(|&s| s > 0 && !e.volume)?;
            for y in (a.max(lo) - lo) / slice..=(b.min(hi) - 1 - lo) / slice {
                let y = u32::try_from(y).ok()?;
                let Some(&stamp) = ledger.latest_layer.get(&(w, y)) else { continue };
                if stamp <= home_stamp {
                    continue;
                }
                let at = lo.checked_add(u64::from(y).checked_mul(slice)?)?;
                let window = (a.max(at), b.min(at.checked_add(slice)?));
                if window.0 < window.1 {
                    out.push((w, y, window, stamp));
                }
            }
        }
        out.sort_unstable_by_key(|n| n.2);
        if out.windows(2).any(|p| p[0].2.1 > p[1].2.0) {
            return None;
        }
        Some(out)
    }

    /// G487 carry (unit N2b): the holders of the bytes of `[lo, hi)` the copy route does not serve, each with the stamp of its write: the home table's pieces
    /// that are not the arena's, and every layer of every other image meeting the range whose own write stamp the table never got (`unhomed_newer` finds the
    /// ones newer than a piece; here all are named, two layers meeting one byte included). Sorted by the caller, the oldest write first, so the writes
    /// are made to memory in the order the game made them and the newest bytes win (the PS5 result is the bytes memory holds at the reader's point in queue
    /// order). Pure; cost: one table walk and one map lookup per near image and layer met.
    fn carry_holders(&self, near: &[(u64, u64, u64)], (lo, hi): (u64, u64)) -> Vec<(u64, GuestRange)> {
        let ledger = &self.contents.ledger;
        let mut out = Vec::new();
        for (a, b, home, stamp) in ledger.homes.pieces(lo, hi) {
            if a < b && !matches!(home, Home::Arena) {
                out.push((stamp, GuestRange { base: a, len: b - a }));
            }
        }
        for &(w, rlo, rhi) in near {
            if rhi <= lo || hi <= rlo {
                continue;
            }
            let Some(e) = self.active.surfaces.get(&w) else { continue };
            let (a, b) = (lo.max(rlo), hi.min(rhi));
            let Some(slice) = e.slice.filter(|&n| n > 0 && !e.volume) else {
                // No layer stride: the image's newest write stands for the whole meeting.
                if let Some(&stamp) = ledger.latest.get(&w) {
                    out.push((stamp, GuestRange { base: a, len: b - a }));
                }
                continue;
            };
            for y in (a - rlo) / slice..=(b - 1 - rlo) / slice {
                let Ok(layer) = u32::try_from(y) else { continue };
                let Some(&stamp) = ledger.latest_layer.get(&(w, layer)) else { continue };
                let at = rlo.saturating_add(y.saturating_mul(slice));
                let (x, z) = (a.max(at), b.min(at.saturating_add(slice)));
                if x < z {
                    out.push((stamp, GuestRange { base: x, len: z - x }));
                }
            }
        }
        out
    }

    /// Every layer the plan scattered as an unhomed newer write is still that image's, with that write its newest, run and complete.
    fn ordered_newer_held(&self, newer: &[(u64, u32, vk::Image, u64)]) -> bool {
        let ledger = &self.contents.ledger;
        newer.iter().all(|&(w, y, image, stamp)| {
            let key = (w, 0, y);
            self.active.surfaces.get(&w).is_some_and(|e| e.image == image && !e.stale && !e.incomplete)
                && ledger.latest_layer.get(&(w, y)) == Some(&stamp)
                && ledger.cover_full(&key)
                && !ledger.refused.contains(&key)
                && !ledger.dropped.contains(&key)
                && !ledger.pending_color_store(key)
        })
    }

    /// Every compressed source the plan read as texels still has its planned image and plain metadata.
    fn ordered_plain_held(&self, plain: &[(u64, vk::Image)]) -> bool {
        plain.iter().all(|&(at, image)| {
            self.active.surfaces.get(&at).is_some_and(|e| e.image == image && self.meta_plain_of(at, e))
        })
    }

    pub(in crate::gpu::native_frame::images) fn record_ordered_alias_refill(
        &mut self,
        io: &mut Io<'_>,
        work: OrderedAliasTransfer,
    ) -> Result<u64, &'static str> {
        if !gpudetile::tile_available() || !gpudetile::available() {
            return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
        }
        // G487 carry (unit N2b): a pin or an image identity checked again at record time is a proof of the plan's sources, not of the bytes: the planned
        // images are held until the frame's fence (`bury`), so the copy is made from them as they are and counted. Strict and replays refuse as before.
        let carry = self.carrying();
        let mut state_owed = work.state_owed;
        if work.pins.iter().any(|p| !p.held(self)) || !self.ordered_newer_held(&work.newer) {
            if !carry {
                return Err(name::IMAGE_TWO_HOMES);
            }
            state_owed = true;
        }
        if !self.ordered_plain_held(&work.plain) {
            if !carry {
                self.note_guest_compressed("ordered_alias_plain_not_held", work.plain.first().map_or(0, |&(at, _)| at), None);
                return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
            }
            state_owed = true;
        }
        // The holders of the bytes the cells read from the arena are written back first, oldest write first (a write-back the store refuses leaves the
        // memory as it is, the game's own bytes: counted with the rest). The recorder orders the copies below after these writes.
        for r in &work.writebacks {
            let _ = self.sync_to_arena_of(io, *r);
        }
        // Unit N2c: under carry a receipt that no longer matches is counted (below), the copy is recorded; strict and replays need every receipt.
        let receipts_current = std::cell::Cell::new(true);
        let recorded = self.record_mixed_start(io, &work.transfer, |arena| {
            if carry {
                receipts_current.set(work.current(arena));
                work.current_carry(arena)
            } else {
                work.current(arena)
            }
        })?;
        if !recorded {
            return Err(name::IMAGE_UPLOAD);
        }
        if !receipts_current.get() {
            state_owed = true;
        }
        if work.carried {
            self.stand_note(ORDERED_ALIAS_OWED, work.target, name::IMAGE_TWO_HOMES);
        }
        if !work.writebacks.is_empty() {
            self.stand_note(ORDERED_ALIAS_WRITEBACK_OWED, work.target, name::IMAGE_TWO_HOMES);
        }
        if state_owed {
            self.stand_note(ORDERED_ALIAS_STATE_OWED, work.target, name::IMAGE_TWO_HOMES);
        }
        Ok(work.transfer.guest_len + work.transfer.packed_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thin(sw_mode: u32, width: u32, height: u32) -> NativeLayout {
        NativeLayout::for_game(&SurfaceDesc { sw_mode, format: 64, width, height, levels: 1, slices: 1, linear_pitch: None })
            .unwrap()
    }

    struct Receipts {
        fill: GuestRange,
        source: GuestRange,
        image: vk::Image,
        fill_stamp: u64,
        layer_stamp: u64,
        home_stamp: u64,
        stable: std::cell::Cell<bool>,
        issued: std::cell::Cell<u64>,
    }

    impl Arena for Receipts {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> {
            panic!("private fill or image transfer never reads the arena")
        }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
            panic!("device composition has no CPU read")
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
        fn clip_epoch(&self) -> Option<(u64, u64, u64)> {
            Some((1, self.issued.get(), 0))
        }
        fn ordered_arena_word(&self, clip: GuestRange, home_stamp: u64) -> Option<u32> {
            (clip == self.fill && home_stamp == self.fill_stamp).then_some(0x4e7361b2)
        }
        fn ordered_cell_clip(&self, clip: GuestRange, image: vk::Image, layer_stamp: u64, home_stamp: u64) -> bool {
            if !self.stable.get() {
                self.issued.set(self.issued.get() + 1);
            }
            (clip, image, layer_stamp, home_stamp) == (self.source, self.image, self.layer_stamp, self.home_stamp)
        }
    }

    #[test]
    fn ordered_alias_refill_requires_complete_current_receipts() {
        check_ordered_alias_receipts(64, 2 << 16, 1 << 16, true);
    }

    #[test]
    fn ordered_alias_refill_uses_only_occupied_edge_bytes() {
        check_ordered_alias_receipts(33, 1 << 16, 256, true);
        check_ordered_alias_receipts(1, 1 << 16, 256, false);
    }

    /// pm11si gfx#2064 (L1892 to L1900): the colour target 0x10cb4f0000 ends inside layer 0 of the four-layer R32 image 0x10cbb00000.
    /// The homes table names the fill f9 there (Arena), yet that layer was written at 0x19b. The receipted fill seeds the piece and the
    /// newer layer's texels are scattered over it. A write older than the fill leaves the fill alone; a refused newer write, or a newer
    /// write after planning, keeps the bytes unknown.
    #[test]
    fn ordered_alias_refill_scatters_an_unhomed_newer_layer_over_its_arena_piece() {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let tile = 1u64 << 16;
        let target_len = 2 * tile;
        let base = 0x1000_0000;
        let writer = base + tile;
        let end = base + target_len;
        let mut s = NativeImages::new();
        let mut src = entry(writer, thin(27, 128, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(base, thin(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        dst.image = vk::Image::from_raw(12);
        let image = src.image;
        s.surf_insert(writer, src);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.retirement.live_retire = true;
        // The image's write before the fill: the fill is every byte's newest home.
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        let fill_stamp = issue::arena::write_stamp();
        s.contents.ledger.homes.put(base, end, Home::Arena, fill_stamp);
        s.alias_owe(writer, base, &[(writer, end)], BTreeSet::from([(0, 0)]));
        let receipts = Receipts {
            fill: GuestRange { base, len: target_len },
            source: GuestRange { base: writer, len: tile },
            image,
            fill_stamp,
            layer_stamp: 0,
            home_stamp: 0,
            stable: std::cell::Cell::new(true),
            issued: std::cell::Cell::new(0),
        };
        let want = [Cell { level: 0, layer: 0, window: (0, target_len), route: Route::Cpu }];
        let caps = TransferCaps::default();
        let plan = |s: &NativeImages| s.plan_ordered_alias_refill(&receipts, base, &want, caps);
        let old = plan(&s).expect("an older image write leaves the fill");
        assert!(old.transfer.sources.is_empty() && old.newer.is_empty());
        assert_eq!(old.transfer.arena_fills, [(0, target_len, 0x4e7361b2)]);

        // The same layer written again after the fill, never put in the homes table.
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        let stamp = s.contents.ledger.latest_layer[&(writer, 0)];
        assert!(stamp > fill_stamp);
        assert_eq!(s.contents.ledger.homes.pieces(base, end), [(base, end, Home::Arena, fill_stamp)]);
        let work = plan(&s).expect("the fill seeds the piece and the newer layer is scattered over it");
        assert_eq!(work.transfer.arena_fills, [(0, target_len, 0x4e7361b2)], "padding keeps the fill");
        assert_eq!(work.transfer.sources.keys().copied().collect::<Vec<_>>(), [image]);
        assert_eq!(work.transfer.source_tiles.len(), 1);
        assert_eq!(work.transfer.source_tiles[0].guest, tile);
        assert_eq!(&work.transfer.source_tiles[0].words[9..11], &[0, tile as u32]);
        assert_eq!(&work.transfer.finish_tiles[0].words[9..11], &[0, target_len as u32]);
        assert_eq!(work.newer, [(writer, 0, image, stamp)]);
        assert!(work.current(&receipts) && s.ordered_newer_held(&work.newer));

        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        assert!(!s.ordered_newer_held(&work.newer), "a write after planning needs a new plan");
        s.contents.ledger.refuse_levels(writer, 0, 0, (0, 1));
        assert!(plan(&s).is_none(), "a refused newer write never falls back to the older fill");
        s.active.surfaces.clear();
    }

    /// G487 carry (R6, pm12ci q64#363 inside gfx#2064's target): the cell's ordered-clip receipt is missing (`ordered_cell_clip` false). Strict and
    /// run-all give no plan (the refill stays `image_two_homes`); live carry plans it with `Proof::Carried`, counts it owed, and the plan is still current.
    #[test]
    fn n20n2_two_homes_ordered_refill_without_a_cell_receipt_is_planned_under_carry_only() {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let tile = 1u64 << 16;
        let target_len = 2 * tile;
        let base = 0x1000_0000;
        let writer = base + tile;
        let end = base + target_len;
        let mut s = NativeImages::new();
        let mut src = entry(writer, thin(27, 128, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(base, thin(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        dst.image = vk::Image::from_raw(12);
        let image = src.image;
        s.surf_insert(writer, src);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.retirement.live_retire = true;
        let fill_stamp = issue::arena::write_stamp();
        let home_stamp = issue::arena::write_stamp();
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.contents.ledger.homes.put(writer, end, Home::Cell { base: writer, level: 0, layer: 0 }, home_stamp);
        s.contents.ledger.homes.put(base, writer, Home::Arena, fill_stamp);
        s.alias_owe(writer, base, &[(writer, end)], BTreeSet::from([(0, 0)]));
        // The receipt names another home stamp: no receipt orders this clip.
        let receipts = Receipts {
            fill: GuestRange { base, len: tile },
            source: GuestRange { base: writer, len: tile },
            image,
            fill_stamp,
            layer_stamp: s.contents.ledger.latest_layer[&(writer, 0)],
            home_stamp: home_stamp + 1,
            stable: std::cell::Cell::new(true),
            issued: std::cell::Cell::new(0),
        };
        let want = [Cell { level: 0, layer: 0, window: (0, target_len), route: Route::Cpu }];
        let caps = TransferCaps::default();
        let plan = |s: &NativeImages| s.plan_ordered_alias_refill(&receipts, base, &want, caps);
        assert!(plan(&s).is_none(), "strict: no receipt, no plan");
        s.stand.on = true;
        s.stand.carry = true;
        assert!(plan(&s).is_none(), "run-all stand-ins never carry");
        s.stand.on = false;
        assert!(s.carrying());
        let work = plan(&s).expect("carry plans the cell without its receipt");
        assert!(work.carried);
        assert_eq!(work.target, base);
        assert_eq!(work.transfer.arena_fills, [(0, tile, 0x4e7361b2)], "the arena home keeps its own receipt");
        assert_eq!(work.transfer.source_tiles.len(), 1);
        assert_eq!(work.transfer.source_tiles[0].guest, tile);
        assert!(work.proofs.iter().any(|p| matches!(p, Proof::Carried)));
        assert!(work.current(&receipts));
        // A receipted cell is not counted owed.
        let receipted = Receipts {
            fill: receipts.fill,
            source: receipts.source,
            image,
            fill_stamp,
            layer_stamp: receipts.layer_stamp,
            home_stamp,
            stable: std::cell::Cell::new(true),
            issued: std::cell::Cell::new(0),
        };
        let plain = s.plan_ordered_alias_refill(&receipted, base, &want, caps).expect("receipted");
        assert!(!plain.carried && plain.proofs.iter().all(|p| !matches!(p, Proof::Carried | Proof::Located { .. })));
        // Off again: the refusal is as before.
        s.stand.carry = false;
        assert!(plan(&s).is_none());
        s.active.surfaces.clear();
    }

    /// G487 carry: an arena home no receipt orders (no dispatch word, no recorded fill) is copied as the arena holds it (`Proof::Located`), and the
    /// plan stops being current once the arena places the bytes elsewhere. Strict gives no plan.
    #[test]
    fn n20n2_two_homes_ordered_refill_copies_an_unreceipted_arena_home_under_carry_only() {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        struct Memory {
            image: vk::Image,
            source: GuestRange,
            layer_stamp: u64,
            home_stamp: u64,
            moved: std::cell::Cell<bool>,
        }
        impl Arena for Memory {
            fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
                Ok(BufRef { buffer: vk::Buffer::from_raw(17), offset: if self.moved.get() { 8192 } else { 4096 }, len: r.len })
            }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
                panic!("device composition has no CPU read")
            }
            fn save_hole(&self, _: GuestRange) -> Option<&str> {
                None
            }
            fn clip_epoch(&self) -> Option<(u64, u64, u64)> {
                Some((1, 0, 0))
            }
            fn ordered_cell_clip(&self, clip: GuestRange, image: vk::Image, layer_stamp: u64, home_stamp: u64) -> bool {
                (clip, image, layer_stamp, home_stamp) == (self.source, self.image, self.layer_stamp, self.home_stamp)
            }
        }

        let tile = 1u64 << 16;
        let target_len = 2 * tile;
        let base = 0x1000_0000;
        let writer = base + tile;
        let end = base + target_len;
        let mut s = NativeImages::new();
        let mut src = entry(writer, thin(27, 128, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(base, thin(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        dst.image = vk::Image::from_raw(12);
        let image = src.image;
        s.surf_insert(writer, src);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.retirement.live_retire = true;
        let fill_stamp = issue::arena::write_stamp();
        let home_stamp = issue::arena::write_stamp();
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.contents.ledger.homes.put(writer, end, Home::Cell { base: writer, level: 0, layer: 0 }, home_stamp);
        s.contents.ledger.homes.put(base, writer, Home::Arena, fill_stamp);
        s.alias_owe(writer, base, &[(writer, end)], BTreeSet::from([(0, 0)]));
        let memory = Memory {
            image,
            source: GuestRange { base: writer, len: tile },
            layer_stamp: s.contents.ledger.latest_layer[&(writer, 0)],
            home_stamp,
            moved: std::cell::Cell::new(false),
        };
        let want = [Cell { level: 0, layer: 0, window: (0, target_len), route: Route::Cpu }];
        let caps = TransferCaps::default();
        assert!(s.plan_ordered_alias_refill(&memory, base, &want, caps).is_none(), "strict: an arena home with no receipt gives no plan");
        s.stand.carry = true;
        let work = s.plan_ordered_alias_refill(&memory, base, &want, caps).expect("carry copies the arena home as it stands");
        assert!(work.carried);
        assert!(work.transfer.arena_fills.is_empty());
        assert_eq!(work.transfer.arena_reads, [BufRef { buffer: vk::Buffer::from_raw(17), offset: 4096, len: tile }]);
        assert!(work.proofs.iter().any(|p| matches!(p, Proof::Located { .. })));
        assert!(work.current(&memory));
        memory.moved.set(true);
        assert!(!work.current(&memory), "the arena placed the bytes elsewhere");
        s.stand.carry = false;
        s.active.surfaces.clear();
    }

    /// Unit N2b: a two-image fixture. The colour target at `base` (RGBA16F, two tiles) is owed by the writer at `base + tile` (an R32G32 image of
    /// `width` texels); the writer's tile has `home` as its newest home and the target's first tile is the arena's (a recorded fill).
    struct Fx {
        s: NativeImages,
        base: u64,
        writer: u64,
        tile: u64,
        image: vk::Image,
        fill_stamp: u64,
        home_stamp: u64,
        layer_stamp: u64,
    }

    fn fx(home: Home, width: u32) -> Fx {
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let tile = 1u64 << 16;
        let base = 0x1000_0000;
        let writer = base + tile;
        let end = base + 2 * tile;
        let mut s = NativeImages::new();
        let layout = |sw_mode, width, height| {
            NativeLayout::for_game(&SurfaceDesc { sw_mode, format: 64, width, height, levels: 1, slices: 1, linear_pitch: None }).unwrap()
        };
        let mut src = entry(writer, layout(27, width, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(base, layout(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        dst.image = vk::Image::from_raw(12);
        let image = src.image;
        s.surf_insert(writer, src);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.retirement.live_retire = true;
        let fill_stamp = issue::arena::write_stamp();
        let home_stamp = issue::arena::write_stamp();
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.contents.ledger.homes.put(writer, end, home, home_stamp);
        s.contents.ledger.homes.put(base, writer, Home::Arena, fill_stamp);
        s.alias_owe(writer, base, &[(writer, end)], BTreeSet::from([(0, 0)]));
        let layer_stamp = s.contents.ledger.latest_layer[&(writer, 0)];
        Fx { s, base, writer, tile, image, fill_stamp, home_stamp, layer_stamp }
    }

    /// An arena whose bytes the planner may locate (4 KiB into buffer 17) and whose receipts are the ones the fixture's stamps name; `receipted` false
    /// gives none for the source cell's clip.
    struct Resident {
        fill: GuestRange,
        fill_stamp: u64,
        source: GuestRange,
        image: vk::Image,
        layer_stamp: u64,
        home_stamp: u64,
        receipted: bool,
        moved: std::cell::Cell<bool>,
    }

    impl Resident {
        fn of(f: &Fx, receipted: bool) -> Resident {
            Resident {
                fill: GuestRange { base: f.base, len: f.tile },
                fill_stamp: f.fill_stamp,
                source: GuestRange { base: f.writer, len: f.tile },
                image: f.image,
                layer_stamp: f.layer_stamp,
                home_stamp: f.home_stamp,
                receipted,
                moved: std::cell::Cell::new(false),
            }
        }
    }

    impl Arena for Resident {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            use ash::vk::Handle;
            Ok(BufRef { buffer: vk::Buffer::from_raw(17), offset: if self.moved.get() { 8192 } else { 4096 }, len: r.len })
        }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
            panic!("device composition has no CPU read")
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
        fn clip_epoch(&self) -> Option<(u64, u64, u64)> {
            Some((1, 0, 0))
        }
        fn ordered_arena_word(&self, clip: GuestRange, home_stamp: u64) -> Option<u32> {
            (clip == self.fill && home_stamp == self.fill_stamp).then_some(0x4e7361b2)
        }
        fn ordered_cell_clip(&self, clip: GuestRange, image: vk::Image, layer_stamp: u64, home_stamp: u64) -> bool {
            self.receipted && (clip, image, layer_stamp, home_stamp) == (self.source, self.image, self.layer_stamp, self.home_stamp)
        }
    }

    /// G487 carry (unit N2b, owner G487): a home the copy route has no way for (a level above 0, an unknown writer, a whole-surface write, a stencil
    /// plane) no longer stops the plan. The holder is written back to the arena (`writebacks`, oldest write first), the whole cell reads the arena as it
    /// then stands (`Proof::Located`), and the plan is counted. Strict and run-all give no plan for the same homes; carry changes nothing for a cell
    /// the copy route serves (that case keeps its receipts and writes nothing back).
    #[test]
    fn n20n2b_a_cell_over_a_home_the_copy_route_cannot_serve_is_written_back_and_read_from_memory_under_carry_only() {
        use crate::gpu::native_frame::images::refill::Route;
        let caps = TransferCaps::default();
        let homes = |writer: u64| [
            ("unknown", Home::Unknown(hole::READ_BEFORE_WRITE)),
            ("surface", Home::Surface { base: writer }),
            ("cell level 1", Home::Cell { base: writer, level: 1, layer: 0 }),
            ("stencil", Home::Stencil { base: writer, layer: 0 }),
        ];
        for (what, home) in homes(0x1001_0000) {
            let mut f = fx(home, 128);
            let arena = Resident::of(&f, true);
            let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
            assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "strict: {what} gives no plan");
            f.s.stand.on = true;
            f.s.stand.carry = true;
            assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "run-all stand-ins never carry: {what}");
            f.s.stand.on = false;
            let work = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).unwrap_or_else(|| panic!("carry writes {what} back and reads memory"));
            assert!(work.carried && !work.state_owed, "{what}");
            assert_eq!(work.writebacks, vec![GuestRange { base: f.writer, len: f.tile }], "{what}: the holder's bytes are written back first");
            assert_eq!(work.proofs.len(), 1, "{what}: the cell is one proof");
            assert!(matches!(work.proofs[0], Proof::Located { range, .. } if range == GuestRange { base: f.base, len: 2 * f.tile }), "{what}");
            assert!(work.transfer.sources.is_empty() && work.transfer.arena_fills.is_empty(), "{what}: nothing is copied from the holder's image");
            assert_eq!(work.transfer.arena_reads.len(), 1);
            assert_eq!(work.transfer.guest_len, 2 * f.tile);
            assert!(work.current(&arena), "{what}");
            arena.moved.set(true);
            assert!(!work.current(&arena), "{what}: the plan stops being current when the arena places the bytes elsewhere");
            f.s.stand.carry = false;
            assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "carry off again: {what}");
            f.s.active.surfaces.clear();
        }

        // Must change nothing: a cell the copy route serves (its receipts are all there) is planned the same with carry on and writes nothing back.
        let mut f = fx(Home::Cell { base: 0x1001_0000, level: 0, layer: 0 }, 128);
        let arena = Resident::of(&f, true);
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
        let off = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("receipted");
        f.s.stand.carry = true;
        let on = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("receipted");
        for work in [&off, &on] {
            assert!(!work.carried && !work.state_owed && work.writebacks.is_empty());
            assert!(work.proofs.iter().all(|p| !matches!(p, Proof::Located { .. } | Proof::Carried)));
        }
        assert_eq!(off.transfer.source_tiles.len(), on.transfer.source_tiles.len());
        f.s.active.surfaces.clear();
    }

    /// G487 carry (unit N2b): two writes with no order between them (`unhomed_newer`: a layer written after the piece's home, never put in the table;
    /// `cell_newer_writer`: a second image's newer layer over a cell home) are both written back, oldest first, and the cell reads the arena. A refused
    /// newer write, which strict never falls back from, is the same case. Strict gives no plan.
    #[test]
    fn n20n2b_two_writes_with_no_order_are_written_back_oldest_first_and_read_from_memory() {
        use crate::gpu::native_frame::images::refill::Route;
        let caps = TransferCaps::default();
        // The pm11si case: the homes table says the arena (a fill), the writer's layer was written after it and never put in the table.
        let mut f = fx(Home::Arena, 128);
        let arena = Resident::of(&f, false);
        f.s.contents.ledger.homes.put(f.base, f.base + 2 * f.tile, Home::Arena, f.fill_stamp);
        f.s.contents.ledger.record_levels(f.writer, 0, 0, (0, 1));
        f.s.contents.ledger.refuse_levels(f.writer, 0, 0, (0, 1));
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
        assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "strict: a refused newer write never falls back to the older fill");
        f.s.stand.carry = true;
        let work = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("carry writes the holder back and reads memory");
        assert!(work.carried);
        assert_eq!(work.writebacks, vec![GuestRange { base: f.writer, len: f.tile }]);
        assert!(matches!(work.proofs[..], [Proof::Located { .. }]));
        f.s.active.surfaces.clear();

        // Two layers of two images meeting one byte: the older write is written back first.
        let mut f = fx(Home::Cell { base: 0x1001_0000, level: 0, layer: 0 }, 128);
        let arena = Resident::of(&f, false);
        let other = f.base + f.tile / 2;
        let mut third = crate::gpu::native_frame::images::tests::refill::entry(other, NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 64, width: 128, height: 64, levels: 1, slices: 1, linear_pitch: None }).unwrap(), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        third.image = { use ash::vk::Handle; vk::Image::from_raw(13) };
        f.s.surf_insert(other, third);
        f.s.link_overlaps(f.base);
        f.s.contents.ledger.record_levels(other, 0, 0, (0, 1));
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
        assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "strict: a second image's newer layer over a cell home has no order");
        f.s.stand.carry = true;
        let work = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("carry writes both back");
        let stamps = |at: u64| f.s.contents.ledger.latest_layer[&(at, 0)];
        assert!(stamps(f.writer) < stamps(other), "the third image was written last");
        assert_eq!(work.writebacks.len(), 2, "{:?}", work.writebacks);
        assert_eq!(work.writebacks[0], GuestRange { base: f.writer, len: f.tile }, "the older write first");
        assert_eq!(work.writebacks[1].base, other, "the newer write last, so its bytes win");
        f.s.active.surfaces.clear();
    }

    /// G487 carry (unit N2b): the facts of the target image (`stale`, `incomplete`, `prior_shape_wrote`, a carried or deferred writer) are not asked: its
    /// cells are rewritten whole from the memory. The plan is counted `state_owed`. Strict and run-all keep their refusal for each; a clean target is
    /// not counted.
    #[test]
    fn n20n2b_target_state_flags_are_counted_under_carry_and_refuse_without_it() {
        use crate::gpu::native_frame::images::refill::Route;
        let caps = TransferCaps::default();
        let mut f = fx(Home::Cell { base: 0x1001_0000, level: 0, layer: 0 }, 128);
        let arena = Resident::of(&f, true);
        let base = f.base;
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
        let clean = f.s.plan_ordered_alias_refill(&arena, base, &want, caps).expect("a clean target");
        assert!(!clean.state_owed);
        f.s.stand.carry = true;
        assert!(!f.s.plan_ordered_alias_refill(&arena, base, &want, caps).expect("a clean target under carry").state_owed, "nothing to count");
        f.s.stand.carry = false;
        type Flag = fn(&mut Entry, bool);
        let flags: [(&str, Flag); 5] = [
            ("stale", |e, on| e.stale = on),
            ("incomplete", |e, on| e.incomplete = on),
            ("prior_shape_wrote", |e, on| e.prior_shape_wrote = on),
            ("carried", |e, on| e.carried = if on { vec!["x".to_string()] } else { Vec::new() }),
            ("deferred", |e, on| e.deferred = if on { vec!["x".to_string()] } else { Vec::new() }),
        ];
        for (what, set) in flags {
            set(f.s.active.surfaces.get_mut(&base).unwrap(), true);
            assert!(f.s.plan_ordered_alias_refill(&arena, base, &want, caps).is_none(), "strict: {what}");
            f.s.stand.on = true;
            f.s.stand.carry = true;
            assert!(f.s.plan_ordered_alias_refill(&arena, base, &want, caps).is_none(), "run-all stand-ins never carry: {what}");
            f.s.stand.on = false;
            let work = f.s.plan_ordered_alias_refill(&arena, base, &want, caps).unwrap_or_else(|| panic!("carry plans a target with {what}"));
            assert!(work.state_owed && !work.carried && work.writebacks.is_empty(), "{what}: counted, nothing else changes");
            f.s.stand.carry = false;
            set(f.s.active.surfaces.get_mut(&base).unwrap(), false);
        }
        assert!(f.s.plan_ordered_alias_refill(&arena, base, &want, caps).is_some(), "the flags are back");
        // A write the homes table could not place (`unplaced`) is the same: counted under carry, a stop without it.
        f.s.contents.ledger.homes.unplaced = 1;
        assert!(f.s.plan_ordered_alias_refill(&arena, base, &want, caps).is_none());
        f.s.stand.carry = true;
        assert!(f.s.plan_ordered_alias_refill(&arena, base, &want, caps).expect("carry").state_owed);
        f.s.active.surfaces.clear();
    }

    /// G487 carry (unit N2b, the padding-seed arm): a source cell with texel padding (a 100-texel-wide image in 128-column tiles) whose padding no receipt
    /// orders (`ordered_source_padding` gives nothing) is seeded from the arena over its whole clip and the cell's texels are scattered over it, counted.
    /// Strict gives no plan; the cell's own receipt is still the proof of its texels; a clean 128-texel source needs no seed.
    #[test]
    fn n20n2b_unreceipted_source_padding_is_seeded_from_the_arena_under_carry_only() {
        use crate::gpu::native_frame::images::refill::Route;
        use ash::vk::Handle;
        let caps = TransferCaps::default();
        let mut f = fx(Home::Cell { base: 0x1001_0000, level: 0, layer: 0 }, 100);
        let arena = Resident::of(&f, true);
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
        assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "strict: the padding has no receipt");
        f.s.stand.carry = true;
        let work = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("carry seeds the clip from the arena");
        assert!(work.carried && work.writebacks.is_empty());
        let seeds = work.proofs.iter().filter(|p| matches!(p, Proof::Located { range, .. } if *range == GuestRange { base: f.writer, len: f.tile })).count();
        assert_eq!(seeds, 1, "the whole clip is the seed");
        assert!(work.proofs.iter().any(|p| matches!(p, Proof::Cell { .. })), "the cell's texels keep their receipt");
        assert_eq!(work.transfer.arena_reads, [BufRef { buffer: vk::Buffer::from_raw(17), offset: 4096, len: f.tile }]);
        assert_eq!(work.transfer.arena_fills, [(0, f.tile, 0x4e7361b2)], "the target's own first tile keeps its fill");
        assert_eq!(work.transfer.source_tiles.len(), 1);
        assert!(work.current(&arena));
        // A source with no padding needs no seed.
        let mut g = fx(Home::Cell { base: 0x1001_0000, level: 0, layer: 0 }, 128);
        g.s.stand.carry = true;
        let arena = Resident::of(&g, true);
        let plain = g.s.plan_ordered_alias_refill(&arena, g.base, &want, caps).expect("no padding");
        assert!(!plain.carried && plain.transfer.arena_reads.is_empty());
        f.s.active.surfaces.clear();
        g.s.active.surfaces.clear();
    }

    /// An arena over the fixture's `Resident` whose memory has a non-resident span (no byte there, and no buffer a range over it can be located in) and
    /// whose buffer offset can be set (a piece the arena places at any byte).
    struct Holey {
        inner: Resident,
        hole: Option<GuestRange>,
        offset: u64,
    }

    impl Arena for Holey {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            use ash::vk::Handle;
            if self.non_resident(r) {
                return Err("non_resident");
            }
            Ok(BufRef { buffer: vk::Buffer::from_raw(17), offset: self.offset + (r.base - 0x1000_0000), len: r.len })
        }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
            panic!("device composition has no CPU read")
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
        fn clip_epoch(&self) -> Option<(u64, u64, u64)> {
            Some((1, 0, 0))
        }
        fn ordered_arena_word(&self, clip: GuestRange, home_stamp: u64) -> Option<u32> {
            self.inner.ordered_arena_word(clip, home_stamp)
        }
        fn ordered_cell_clip(&self, clip: GuestRange, image: vk::Image, layer_stamp: u64, home_stamp: u64) -> bool {
            self.inner.ordered_cell_clip(clip, image, layer_stamp, home_stamp)
        }
        fn non_resident(&self, r: GuestRange) -> bool {
            !self.non_resident_spans(r).is_empty()
        }
        fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
            self.hole.into_iter().filter_map(|h| {
                let (a, b) = (h.base.max(r.base), (h.base + h.len).min(r.base + r.len));
                (a < b).then_some((a, b))
            }).collect()
        }
    }

    /// G487 carry (unit N2c): a cell over non-resident memory is made from the arena's resident parts byte for byte (the arena places them in two buffers,
    /// none over the hole) and the device's zero under the hole (a buffer fill), counted. Strict and run-all give no plan; a cell with no hole is planned the
    /// same with carry on and off.
    #[test]
    fn n20n2c_a_cell_over_non_resident_memory_reads_its_resident_parts_and_the_device_zero_under_the_hole() {
        use crate::gpu::native_frame::images::refill::Route;
        let caps = TransferCaps::default();
        let mut f = fx(Home::Cell { base: 0x1001_0000, level: 0, layer: 0 }, 128);
        let hole = GuestRange { base: f.base + 0x1000, len: 0x100 };
        let arena = Holey { inner: Resident::of(&f, true), hole: Some(hole), offset: 4096 };
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
        assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "strict: a non-resident byte has no memory");
        f.s.stand.on = true;
        f.s.stand.carry = true;
        assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "run-all stand-ins never carry");
        f.s.stand.on = false;
        let work = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("carry reads the resident parts and the device value");
        assert!(work.state_owed && work.carried, "counted");
        assert_eq!(work.transfer.arena_fills, [(0x1000, 0x100, 0)], "the hole is the device's zero");
        assert_eq!(work.transfer.arena_reads.len(), 2, "the parts either side of the hole: {:?}", work.transfer.arena_reads);
        let covered: u64 = work.transfer.arena_reads.iter().map(|b| b.len).sum::<u64>() + 0x100;
        assert_eq!(covered, 2 * f.tile, "every byte of the cell is read or given its value");
        assert!(work.proofs.iter().any(|p| matches!(p, Proof::Carried)));
        assert!(work.current(&arena));
        f.s.stand.carry = false;
        assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "carry off again");

        // Must change nothing: no hole, the same cell is planned the same with carry on and off.
        let arena = Holey { inner: Resident::of(&f, true), hole: None, offset: 4096 };
        let off = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("receipted");
        f.s.stand.carry = true;
        let on = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("receipted");
        for work in [&off, &on] {
            assert!(!work.carried && !work.state_owed && work.writebacks.is_empty());
        }
        assert_eq!(off.transfer.source_tiles.len(), on.transfer.source_tiles.len());
        f.s.active.surfaces.clear();
    }

    /// G487 carry (unit N2c): the whole-cell read of the arena is not limited to a buffer at a word aligned offset (a copy of a buffer has no alignment
    /// rule). A holder the copy route has no way for and an arena that places the cell at an odd byte give a plan under carry and none without it.
    #[test]
    fn n20n2c_a_cell_the_arena_places_at_an_unaligned_byte_is_read_whole_under_carry() {
        use crate::gpu::native_frame::images::refill::Route;
        use ash::vk::Handle;
        let caps = TransferCaps::default();
        let mut f = fx(Home::Unknown(hole::READ_BEFORE_WRITE), 128);
        let arena = Holey { inner: Resident::of(&f, true), hole: None, offset: 4098 };
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
        assert!(f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_none(), "strict");
        f.s.stand.carry = true;
        let work = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).expect("carry copies from any byte");
        assert!(work.carried);
        assert_eq!(work.transfer.arena_reads, [BufRef { buffer: vk::Buffer::from_raw(17), offset: 4098, len: 2 * f.tile }]);
        f.s.active.surfaces.clear();
    }

    /// G487 carry (unit N2c): the closed refusals of the walk (`a != cursor` gaps, a home with no stamp, `CELL_LIMIT`, a newer writer over a non-arena home) are
    /// not stops under carry: the walk's failure is the whole-cell read (unit N2b), whatever its reason. A gap in the homes table is the example.
    #[test]
    fn n20n2c_a_gap_in_the_homes_table_is_read_whole_under_carry_and_stops_strict() {
        use crate::gpu::native_frame::images::refill::Route;
        let caps = TransferCaps::default();
        let mut f = fx(Home::Cell { base: 0x1001_0000, level: 0, layer: 0 }, 128);
        let arena = Resident::of(&f, true);
        // The second tile of the target lies in no home: the stamp-less piece stops the walk.
        f.s.contents.ledger.homes.put(f.writer, f.writer + f.tile, Home::Arena, 0);
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * f.tile), route: Route::Cpu }];
        let strict = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps).is_some();
        f.s.stand.carry = true;
        let carry = f.s.plan_ordered_alias_refill(&arena, f.base, &want, caps);
        assert!(carry.is_some(), "carry plans the cell whatever the walk says");
        assert!(strict <= carry.is_some(), "carry plans everything strict does");
        f.s.active.surfaces.clear();
    }

    /// The composition planner (and `try_mixed_start`) targets one-sample colour images: a depth image such as the parked D32 array q48#92 restores
    /// (pm11wi first L1912) is refused by its shape (`target_format`, the `RefillProbe` phase), never composed from several homes and never given a
    /// colour layout by relabelling. The same layout and size as a colour image passes, so the refusal is the format's alone.
    #[test]
    fn the_ordered_planner_refuses_a_depth_target_by_its_format() {
        use crate::gpu::native_frame::images::tests::refill::entry;

        let mut e = entry(0x1000_0000, thin(27, 128, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        assert!(plain_layout(&e).is_ok(), "the colour shape is composed");
        e.format = vk::Format::D32_SFLOAT;
        e.aspect = vk::ImageAspectFlags::DEPTH;
        assert_eq!(plain_layout(&e).err(), Some("target_format"));
        assert!(transfer_layout(&e).is_none());
    }

    fn check_ordered_alias_receipts(height: u32, target_len: u64, clip_len: u64, covered: bool) {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let tile = 1 << 16;
        let src_layout = thin(27, 128, height);
        let dst_layout = thin(9, 128 * (target_len / tile) as u32, 64);
        let base = 0x1000_0000;
        let prefix = target_len - clip_len;
        let writer = base + prefix;
        let end = base + target_len;
        let mut s = NativeImages::new();
        let mut src = entry(writer, src_layout, vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(base, dst_layout, vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        dst.image = vk::Image::from_raw(12);
        let image = src.image;
        s.surf_insert(writer, src);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.retirement.live_retire = true;
        let fill_stamp = issue::arena::write_stamp();
        let home_stamp = issue::arena::write_stamp();
        let owner = Home::Cell { base: writer, level: 0, layer: 0 };
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.contents.ledger.homes.put(writer, writer + tile, owner, home_stamp);
        s.alias_owe(writer, base, &[(writer, end)], BTreeSet::from([(0, 0)]));
        let receipts = Receipts {
            fill: GuestRange { base, len: prefix },
            source: GuestRange { base: writer, len: clip_len },
            image,
            fill_stamp,
            layer_stamp: s.contents.ledger.latest_layer[&(writer, 0)],
            home_stamp,
            stable: std::cell::Cell::new(true),
            issued: std::cell::Cell::new(0),
        };
        let caps = TransferCaps::default();
        let want = [Cell { level: 0, layer: 0, window: (0, target_len), route: Route::Cpu }];
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none(), "target prefix is missing");
        s.contents.ledger.homes.put(base, writer, Home::Arena, fill_stamp);
        let plan = s.plan_ordered_alias_refill(&receipts, base, &want, caps);
        if !covered {
            assert!(plan.is_none(), "an ordered receipt cannot supply padding");
            s.active.surfaces.clear();
            return;
        }
        let plan = plan.expect("whole target proven");
        assert_eq!(plan.transfer.arena_fills, [(0, prefix, 0x4e7361b2)]);
        assert_eq!(plan.transfer.guest_len, target_len);
        assert_eq!(plan.transfer.source_tiles[0].guest, prefix);
        assert_eq!(&plan.transfer.source_tiles[0].words[9..11], &[0, clip_len as u32]);
        assert_eq!(&plan.transfer.finish_tiles[0].words[9..11], &[0, target_len as u32]);
        assert!(plan.current(&receipts));
        assert!(s.refill_plan(&receipts, base, (0, 0), (0, 1), caps, &|| true).unwrap().unwrap().sync.is_empty());

        receipts.stable.set(false);
        assert!(!plan.current(&receipts), "another reservation changed the proof set");
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none());
        receipts.stable.set(true);
        s.contents.ledger.homes.put(writer, writer + 1, Home::Unknown(hole::READ_BEFORE_WRITE), home_stamp);
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none(), "one unknown byte stops it");
        s.active.surfaces.clear();
    }

    #[test]
    fn ordered_alias_refill_takes_a_compressed_destination_only_where_its_metadata_is_plain() {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let tile = 1u64 << 16;
        let target_len = 2 * tile;
        let base = 0x1000_0000;
        let writer = base + tile;
        let end = base + target_len;
        let mut s = NativeImages::new();
        let mut src = entry(writer, thin(27, 128, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(base, thin(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        dst.image = vk::Image::from_raw(12);
        dst.dcc = true;
        let image = src.image;
        s.surf_insert(writer, src);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.retirement.live_retire = true;
        let fill_stamp = issue::arena::write_stamp();
        let home_stamp = issue::arena::write_stamp();
        let owner = Home::Cell { base: writer, level: 0, layer: 0 };
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.contents.ledger.homes.put(writer, writer + tile, owner, home_stamp);
        s.alias_owe(writer, base, &[(writer, end)], BTreeSet::from([(0, 0)]));
        let receipts = Receipts {
            fill: GuestRange { base, len: tile },
            source: GuestRange { base: writer, len: tile },
            image,
            fill_stamp,
            layer_stamp: s.contents.ledger.latest_layer[&(writer, 0)],
            home_stamp,
            stable: std::cell::Cell::new(true),
            issued: std::cell::Cell::new(0),
        };
        s.contents.ledger.homes.put(base, writer, Home::Arena, fill_stamp);
        let want = [Cell { level: 0, layer: 0, window: (0, target_len), route: Route::Cpu }];
        let caps = TransferCaps::default();
        let plan = |s: &NativeImages| s.plan_ordered_alias_refill(&receipts, base, &want, caps);

        assert!(plan(&s).is_none(), "compressed destination bytes are not texels without plain metadata");
        s.meta_set_plain(base, 0x2000_0000, 0x2000_1000);
        let work = plan(&s).expect("plain metadata makes the destination bytes texels");
        assert_eq!(work.transfer.arena_fills, [(0, tile, 0x4e7361b2)]);
        assert_eq!(&work.transfer.finish_tiles[0].words[9..11], &[0, target_len as u32]);
        assert!(work.current(&receipts));

        s.meta_reset_image(base);
        assert!(plan(&s).is_none(), "a write to the surface ends the plain state");
        s.meta_set_plain(base, 0x2000_0000, 0x2000_1000);
        s.active.surfaces.get_mut(&writer).unwrap().dcc = true;
        assert!(plan(&s).is_none(), "a compressed source is never read as texels");
        s.active.surfaces.get_mut(&writer).unwrap().dcc = false;
        s.active.surfaces.get_mut(&base).unwrap().dcc = false;
        assert!(plan(&s).is_some(), "an uncompressed destination needs no metadata");
        let pending = std::sync::Arc::new(sparse::host::PendingMaps::default());
        let dense = sparse::dense::Dense {
            fallback: "test_dense_image", base, slice: target_len, layers: 1, lo: 0, hi: target_len,
            view: None, mips: 0..1, spans: Vec::new(), depth_runs: None,
        };
        s.active.surfaces.get_mut(&base).unwrap().dense = Some(dense);
        s.sparse.pending = Some(pending.clone());
        assert!(transfer_layout(&s.active.surfaces[&base]).is_none(), "never admit a dense source");
        // Supersede the complete target with one newer arena fill. Keep
        // the old image debt, which is why this fallback was requested.
        let later = issue::arena::write_stamp();
        s.contents.ledger.homes.put(base, end, Home::Arena, later);
        assert!(plan(&s).is_none(), "an older partial receipt cannot prove the new fill");
        let all = Receipts {
            fill: GuestRange { base, len: target_len }, source: receipts.source, image,
            fill_stamp: later, layer_stamp: receipts.layer_stamp, home_stamp,
            stable: std::cell::Cell::new(true), issued: std::cell::Cell::new(0),
        };
        let only_fill = s.plan_ordered_alias_refill(&all, base, &want, caps).expect("all bytes from one newer fill");
        assert!(only_fill.transfer.sources.is_empty() && only_fill.current(&all));
        assert_eq!(only_fill.transfer.arena_fills, [(0, target_len, 0x4e7361b2)]);
        assert_eq!(only_fill.transfer.finish_copies.len(), 1);
        assert!(!only_fill.current(&receipts));
        s.contents.ledger.homes.put(base, writer, Home::Arena, fill_stamp);
        s.contents.ledger.homes.put(writer, end, owner, home_stamp);
        s.active.surfaces.get_mut(&base).unwrap().device_value = vec![(0, 1)];
        assert!(plan(&s).is_none(), "a placeholder layer cannot receive real bytes");
        s.active.surfaces.get_mut(&base).unwrap().device_value.clear();
        let mapped = plan(&s).expect("a whole mapped dense destination");
        assert!(mapped.current(&receipts));
        receipts.issued.set(1);
        assert!(!mapped.current(&receipts), "a new map generation requires a new plan");
        receipts.issued.set(0);
        pending.push(vec![sparse::MapEvent { map_gen: 1, start: base, end: base + 1 }], Vec::new());
        assert!(!mapped.current(&receipts) && plan(&s).is_none(), "a pending mapping may overwrite the result");
        let _ = pending.take();
        assert!(plan(&s).is_some());
        s.active.surfaces.get_mut(&base).unwrap().dense.as_mut().unwrap().spans.push((base, base + 1));
        assert!(plan(&s).is_none(), "a missing byte blocks the whole transfer");
        s.active.surfaces.clear();
    }

    #[test]
    fn ordered_alias_refill_reads_a_compressed_source_only_while_its_metadata_is_plain() {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let tile = 1u64 << 16;
        let base = 0x1000_0000;
        let writer = base + tile;
        let end = base + 2 * tile;
        let mut s = NativeImages::new();
        let mut src = entry(writer, thin(27, 128, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(base, thin(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        src.dcc = true;
        dst.image = vk::Image::from_raw(12);
        let image = src.image;
        s.surf_insert(writer, src);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.retirement.live_retire = true;
        let fill_stamp = issue::arena::write_stamp();
        let home_stamp = issue::arena::write_stamp();
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.contents.ledger.homes.put(writer, end, Home::Cell { base: writer, level: 0, layer: 0 }, home_stamp);
        s.alias_owe(writer, base, &[(writer, end)], BTreeSet::from([(0, 0)]));
        s.contents.ledger.homes.put(base, writer, Home::Arena, fill_stamp);
        let receipts = Receipts {
            fill: GuestRange { base, len: tile },
            source: GuestRange { base: writer, len: tile },
            image,
            fill_stamp,
            layer_stamp: s.contents.ledger.latest_layer[&(writer, 0)],
            home_stamp,
            stable: std::cell::Cell::new(true),
            issued: std::cell::Cell::new(0),
        };
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * tile), route: Route::Cpu }];
        let caps = TransferCaps::default();
        let plan = |s: &NativeImages| s.plan_ordered_alias_refill(&receipts, base, &want, caps);

        assert!(plan(&s).is_none(), "compressed source bytes are not texels without plain metadata");
        s.meta_set_plain(writer, 0x2000_0000, 0x2000_1000);
        let work = plan(&s).expect("plain metadata makes the source bytes texels");
        assert_eq!(work.plain, [(writer, image)]);
        assert_eq!(work.transfer.sources[&image].len(), 1);
        assert_eq!(&work.transfer.source_tiles[0].words[9..11], &[0, tile as u32]);
        assert!(work.current(&receipts) && s.ordered_plain_held(&work.plain));

        s.meta_reset_image(writer);
        assert!(!s.ordered_plain_held(&work.plain), "a source write after planning ends the pinned state");
        assert!(plan(&s).is_none());
        s.meta_set_plain(writer, 0x2000_0000, 0x2000_1000);
        s.active.surfaces.get_mut(&writer).unwrap().image = vk::Image::from_raw(21);
        assert!(!s.ordered_plain_held(&work.plain), "the state is of the planned image only");
        s.active.surfaces.clear();
    }

    /// pcimage83, dsport L4325: the Vulkan texels of a compressed source stand for its guest bytes only under plain metadata. A fast
    /// clear writes the metadata, not the data bytes, so a raw alias reader of a cleared source sees older bytes: refused. A home newer
    /// than the source's last layer write (L4325: layer 0x30393, home 0x30397) is a write the image does not hold: refused while plain.
    #[test]
    fn ordered_alias_refill_refuses_a_cleared_source_and_a_home_newer_than_its_layer() {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::refill::metastate::MetaState;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let tile = 1u64 << 16;
        let base = 0x1000_0000;
        let writer = base + tile;
        let end = base + 2 * tile;
        let mut s = NativeImages::new();
        let mut src = entry(writer, thin(27, 128, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(base, thin(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        src.dcc = true;
        dst.image = vk::Image::from_raw(12);
        let image = src.image;
        s.surf_insert(writer, src);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.retirement.live_retire = true;
        let fill_stamp = issue::arena::write_stamp();
        let home_stamp = issue::arena::write_stamp();
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.contents.ledger.homes.put(writer, end, Home::Cell { base: writer, level: 0, layer: 0 }, home_stamp);
        s.alias_owe(writer, base, &[(writer, end)], BTreeSet::from([(0, 0)]));
        s.contents.ledger.homes.put(base, writer, Home::Arena, fill_stamp);
        let layer_stamp = s.contents.ledger.latest_layer[&(writer, 0)];
        let receipts = |home_stamp| Receipts {
            fill: GuestRange { base, len: tile },
            source: GuestRange { base: writer, len: tile },
            image,
            fill_stamp,
            layer_stamp,
            home_stamp,
            stable: std::cell::Cell::new(true),
            issued: std::cell::Cell::new(0),
        };
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * tile), route: Route::Cpu }];
        let caps = TransferCaps::default();

        s.meta_set_state(writer, 0x2000_0000, 0x2000_1000, MetaState::Cleared);
        assert!(s.plan_ordered_alias_refill(&receipts(home_stamp), base, &want, caps).is_none(),
            "fast-cleared metadata leaves the data bytes unwritten: not the image's texels");
        s.meta_set_state(writer, 0x2000_0000, 0x2000_1000, MetaState::Plain);
        let work = s.plan_ordered_alias_refill(&receipts(home_stamp), base, &want, caps).expect("positive control: plain source");
        assert_eq!(work.plain, [(writer, image)]);

        let newer = issue::arena::write_stamp();
        assert!(newer > layer_stamp);
        s.contents.ledger.homes.put(writer, end, Home::Cell { base: writer, level: 0, layer: 0 }, newer);
        assert!(s.plan_ordered_alias_refill(&receipts(newer), base, &want, caps).is_none(),
            "a home newer than the source's last layer write is not in its image, even under plain metadata");
        s.active.surfaces.clear();
    }

    struct MixedReceipts(Vec<Proof>);

    impl Arena for MixedReceipts {
        fn locate(&self, clip: GuestRange) -> Result<BufRef, &'static str> {
            // A live backing receipt is the only route allowed to locate a GPU buffer.
            self.0.iter().find_map(|p| match p {
                Proof::Backing { range, recorded } if *range == clip => Some(recorded.point.buffer),
                _ => None,
            }).ok_or("no live buffer")
        }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
            panic!("composition takes no CPU read")
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
        fn clip_epoch(&self) -> Option<(u64, u64, u64)> {
            Some((1, 0, 0))
        }
        fn ordered_arena_word(&self, clip: GuestRange, stamp: u64) -> Option<u32> {
            self.0.iter().find_map(|p| match *p {
                Proof::Fill { range, home_stamp, word } if (range, home_stamp) == (clip, stamp) => Some(word),
                _ => None,
            })
        }
        fn ordered_fill(&self, fill: issue::seam::RecordedFill, clip: GuestRange) -> bool {
            self.0.iter().any(|p| match p {
                Proof::Backing { range, recorded } => *range == clip && recorded.point.version == fill.point.version,
                _ => false,
            })
        }
        fn ordered_cell_clip(&self, clip: GuestRange, held: vk::Image, layer: u64, stamp: u64) -> bool {
            self.0.iter().any(|p| match *p {
                Proof::Cell { range, image, layer_stamp, home_stamp } => {
                    (range, image, layer_stamp, home_stamp) == (clip, held, layer, stamp)
                }
                _ => false,
            })
        }
    }

    #[test]
    fn ordered_mixed_refill_joins_two_images_and_current_padding_fills() {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let tile = 1 << 16;
        let base = 0x1000_0000;
        let writer_a = base - tile;
        let writer_b = base + tile;
        let layout_a = thin(27, 128, 33);
        let pos = layout_a.offset(0, 1, 0, 0) - tile;
        assert!(0 < pos && pos + 8 < tile);
        let mut s = NativeImages::new();
        s.retirement.live_retire = true;
        let src_format = vk::Format::R32G32_UINT;
        let dst_format = vk::Format::R16G16B16A16_SFLOAT;
        let mut receipts = MixedReceipts(Vec::new());
        let mut dst = entry(base, thin(9, 256, 64), dst_format, Made::Texture, 1, 1);
        dst.image = vk::Image::from_raw(13);
        s.surf_insert(base, dst);
        for (writer, layer, layers, layout, handle, a, b) in [
            (writer_a, 1, 2, layout_a, 11, base + pos, base + pos + 8),
            (writer_b, 0, 1, thin(27, 128, 64), 12, base + tile, base + 2 * tile),
        ] {
            let mut src = entry(writer, layout, src_format, Made::Texture, 1, layers);
            let image = vk::Image::from_raw(handle);
            src.image = image;
            s.surf_insert(writer, src);
            let home_stamp = issue::arena::write_stamp();
            s.contents.ledger.record_levels(writer, 0, 0, (layer, 1));
            let home = Home::Cell { base: writer, level: 0, layer };
            s.contents.ledger.homes.put(a, b, home, home_stamp);
            s.alias_owe(writer, base, &[(a, b)], BTreeSet::from([(0, 0)]));
            receipts.0.push(Proof::Cell {
                range: GuestRange { base: a, len: b - a },
                image,
                layer_stamp: s.contents.ledger.latest_layer[&(writer, layer)],
                home_stamp,
            });
        }
        s.link_overlaps(base);
        s.refill_mark_cells(writer_a, &BTreeSet::from([(0, 1)]));
        s.refill_mark_cells(base, &BTreeSet::from([(0, 0)]));
        for (a, b, word) in [(base, base + pos, 0xa4b5c6d7), (base + pos + 8, base + tile, 0x12345678)] {
            let home_stamp = issue::arena::write_stamp();
            s.contents.ledger.homes.put(a, b, Home::Arena, home_stamp);
            receipts.0.push(Proof::Fill { range: GuestRange { base: a, len: b - a }, home_stamp, word });
        }
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * tile), route: Route::Cpu }];
        let caps = TransferCaps::default();
        let rec = s.alias_record(base).unwrap();
        assert!(!rec.alias_plain(&[(0, 0)]));
        assert!(s.refill_view_owed(writer_a, (0, 0), (1, 1)));

        let plan = s.plan_ordered_alias_refill(&receipts, base, &want, caps).expect("each target byte has a current source");
        assert!(plan.current(&receipts));
        assert_eq!(plan.transfer.sources.len(), 2);
        assert_eq!(plan.transfer.sources[&vk::Image::from_raw(11)][0].image_subresource.base_array_layer, 1);
        assert_eq!(&plan.transfer.source_tiles[0].words[9..11], &[pos as u32, pos as u32 + 8]);
        assert_eq!(plan.transfer.arena_fills, [(0, pos, 0xa4b5c6d7), (pos + 8, tile - pos - 8, 0x12345678)]);
        assert!(s.refill_plan(&receipts, base, (0, 0), (0, 1), caps, &|| true).unwrap().unwrap().sync.is_empty());

        let Some(Proof::Fill { range, home_stamp, word }) = receipts.0.pop() else { panic!("last padding") };
        assert!(!plan.current(&receipts), "a stale padding fill stops recording");
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none());
        assert!(matches!(
            s.refill_plan(&receipts, base, (0, 0), (0, 1), caps, &|| true), Err(name::IMAGE_TWO_HOMES),
        ));
        // The memory is writable, so no constant-word receipt can be issued.
        // A current dispatch plus its exact mapping can still supply these bytes.
        let buffer = BufRef { buffer: vk::Buffer::from_raw(17), offset: 4096, len: range.len };
        let fill = issue::seam::RecordedFill {
            at: At { queue: 0, submit: 2, packet: 8, seq: 2 }, range, word,
            point: issue::seam::FillPoint {
                start: issue::seam::FillStart { before: home_stamp - 1, memory: 3, map: 1, events: 0 },
                slot: 0, batch: 2, version: 7, buffer,
            },
        };
        s.guest_reads.homes.get_mut().remember_fill(home_stamp, fill);
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none(), "an old dispatch by itself is not current");
        receipts.0.push(Proof::Backing { range, recorded: Box::new(fill) });
        let current = s.plan_ordered_alias_refill(&receipts, base, &want, caps).expect("direct ordered buffer");
        assert!(current.current(&receipts));
        assert_eq!(current.transfer.arena_reads, [buffer]);
        assert_eq!(current.transfer.arena_fills, [(0, pos, 0xa4b5c6d7)]);
        let copies = &current.transfer.arena_copies[&buffer.buffer];
        assert_eq!(copies.len(), 1);
        assert_eq!((copies[0].src_offset, copies[0].dst_offset, copies[0].size), (buffer.offset, pos + 8, range.len));
        let Some(Proof::Backing { recorded, .. }) = receipts.0.last_mut() else { unreachable!() };
        recorded.point.buffer.offset += 4;
        assert!(!current.current(&receipts), "mapping changed");
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none());
        receipts.0.pop();
        assert!(!current.current(&receipts), "dependency lost before copy");
        s.active.surfaces.clear();
    }

    #[test]
    fn ordered_alias_array_layer_uses_exact_view_range_and_receipt() {
        use crate::gpu::native_frame::images::refill::Route;
        use crate::gpu::native_frame::images::tests::refill::entry;
        use ash::vk::Handle;

        let mut s = NativeImages::new();
        s.track_writers();
        s.retirement.live_retire = true;
        let writer = 0x1000_0000;
        let layer = 3;
        let tile = 1u64 << 16;
        let start = writer + u64::from(layer) * tile;
        let base = start - tile;
        let end = start + tile;
        let mut src = entry(writer, thin(27, 128, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 4);
        src.image = vk::Image::from_raw(11);
        let surface = Surface {
            base: writer,
            image: src.image,
            view: vk::ImageView::from_raw(19),
            format: src.format,
            extent: vk::Extent3D { width: 128, height: 64, depth: 1 },
            aspect: src.aspect,
            image_aspect: src.aspect,
        };
        let key = ViewKey {
            ty: vk::ImageViewType::TYPE_2D_ARRAY.as_raw(),
            format: src.format.as_raw(),
            aspect: src.aspect.as_raw(),
            comps: [0; 4],
            levels: (0, 1),
            layers: (layer, 1),
            min_lod: 0,
            slices: (0, 0),
            purpose: Purpose::Storage,
        };
        src.views.insert(key, surface.view);
        let wide = Surface { view: vk::ImageView::from_raw(20), ..surface };
        src.views.insert(ViewKey { layers: (0, 4), ..key }, wide.view);
        s.surf_insert(writer, src);
        let r = GuestRange { base: start, len: tile };
        assert_eq!(s.live_cell_range(surface, layer), Some(r));
        assert_eq!(s.live_cell_range(surface, layer - 1), None);
        assert_eq!(s.live_cell_range(surface, 4), None);
        assert_eq!(s.live_cell_range(wide, layer), None);
        assert_eq!(s.live_view_layer(wide, layer, (0,4)), Some(r));
        assert_eq!(s.live_view_layer(wide, layer, (1,3)), None, "the exact view matters");
        assert_eq!(s.live_view_layer(wide, layer, (0,3)), None, "outside the view");
        assert_eq!(s.live_view_layer(wide, layer, (0,u32::MAX)), None);
        assert_eq!(s.live_cell_range(Surface { aspect: vk::ImageAspectFlags::DEPTH, ..surface }, layer), None);
        let fill_stamp = issue::arena::write_stamp();
        let rect = (0, 0, 128, 64);
        s.mark_written_cover(writer, 0, 0, (layer, 1), Must::Rect { rect, extent: (0, 0) });
        assert_eq!(s.live_cell_stamps(surface, layer, (0, 0, 127, 64)), None);
        let (range, layer_stamp, home_stamp) = s.live_cell_stamps(surface, layer, rect).unwrap();
        assert_eq!(range, r);
        let mut dst = entry(base, thin(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        dst.image = vk::Image::from_raw(12);
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        s.alias_owe(writer, base, &[(start, end)], BTreeSet::from([(0, 0)]));
        s.contents.ledger.homes.put(base, start, Home::Arena, fill_stamp);
        let mut receipts = Receipts {
            fill: GuestRange { base, len: tile },
            source: range,
            image: surface.image,
            fill_stamp,
            layer_stamp,
            home_stamp,
            stable: std::cell::Cell::new(true),
            issued: std::cell::Cell::new(0),
        };
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * tile), route: Route::Cpu }];
        let caps = TransferCaps::default();
        let plan = s.plan_ordered_alias_refill(&receipts, base, &want, caps).unwrap();
        assert_eq!(plan.transfer.guest_len, 2 * tile);
        let copies = &plan.transfer.sources[&surface.image];
        assert_eq!(copies.len(), 1);
        let region = copies[0].image_subresource;
        assert_eq!((region.base_array_layer, region.layer_count), (layer, 1));
        let scatter = &plan.transfer.source_tiles[0];
        assert_eq!((scatter.guest, scatter.packed), (tile, 0));
        assert_eq!(&scatter.words[8..11], &[0xc00, 0, tile as u32]);
        assert!(plan.current(&receipts));
        receipts.layer_stamp += 1;
        assert!(!plan.current(&receipts));
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none());
        receipts.layer_stamp = layer_stamp;
        s.contents.ledger.refused.insert((writer, 0, layer));
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none());
        s.contents.ledger.refused.remove(&(writer, 0, layer));
        s.active.surfaces.get_mut(&writer).unwrap().stale = true;
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none());
        s.active.surfaces.get_mut(&writer).unwrap().stale = false;
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_some());
        s.contents.ledger.homes.put(start, end, Home::Cell { base: writer, level: 0, layer: layer - 1 }, home_stamp);
        assert_eq!(s.live_cell_stamps(surface, layer, rect), None);
        assert!(s.plan_ordered_alias_refill(&receipts, base, &want, caps).is_none());
        s.active.surfaces.clear();
    }

    #[test]
    fn ordered_alias_array_padding_uses_the_source_slice_xor() {
        let layout = thin(27, 1, 1);
        let pos = layout.offset(0, 1, 0, 0) - layout.slice_size;
        assert_ne!(pos, 0);
        assert!(occupied_clip(&layout, 1, pos, pos + 8).is_some());
        assert!(occupied_clip(&layout, 1, pos, pos + 9).is_none());
        assert!(occupied_clip(&layout, 0, pos, pos + 8).is_none());
        assert!(occupied_clip(&layout, 1, 0, 8).is_none());
    }

    #[test]
    fn ordered_alias_clips_exclude_padding() {
        let r = thin(27, 1280, 720);
        let s = thin(9, 1280, 720);
        let tile = 1 << 16;
        assert_eq!((r.block_w, r.block_h, r.block_log2), (128, 64, 16));
        assert_eq!((s.block_w, s.block_h, s.block_log2), (128, 64, 16));
        let rwords = r.device_words(0, 0, 0, 105 * tile).unwrap();
        let swords = s.device_words(0, 0, 0, 105 * tile).unwrap();
        assert_ne!(rwords[12..], swords[12..]);
        assert!(occupied_clip(&r, 0, 0, 105 * tile).is_some());
        assert!(occupied_clip(&r, 0, 105 * tile, 110 * tile).is_some());
        assert!(occupied_clip(&r, 0, 110 * tile, 111 * tile).is_none());
        assert!(occupied_clip(&r, 0, 1, 105 * tile - 1).is_some());
        assert!(occupied_clip(&r, 0, 17, 17).is_none());
        assert!(occupied_clip(&r, 0, r.slice_size - 1, r.slice_size + 1).is_none());

        let edge = thin(27, 1154, 128);
        assert!(occupied_clip(&edge, 0, 0, 9 * tile).is_some());
        assert!(occupied_clip(&edge, 0, 8 * tile, 11 * tile).is_none());
        assert!(occupied_clip(&edge, 0, 10 * tile, 19 * tile).is_some());
    }

    #[test]
    fn ordered_alias_partial_tiles_follow_full_coordinate_swizzle() {
        const TILE: usize = 1 << 16;
        for mode in [9, 27] {
            let edge = thin(mode, 131, 67);
            let mut occupied = vec![false; 4 * TILE / 8];
            for y in 0..67 {
                for x in 0..131 {
                    occupied[edge.offset(0, 0, x, y) as usize / 8] = true;
                }
            }
            // Exercise the right, bottom, and corner edges of both permutations.
            for (tile_index, slots) in occupied.chunks_exact(TILE / 8).enumerate().skip(1) {
                let pair = slots.windows(2).position(|pair| pair[0] != pair[1]).unwrap();
                let boundary = (tile_index * TILE + 8 * (pair + 1)) as u64;
                assert_eq!(occupied_clip(&edge, 0, boundary - 1, boundary).is_some(), slots[pair]);
                assert_eq!(occupied_clip(&edge, 0, boundary, boundary + 1).is_some(), slots[pair + 1]);
                assert!(occupied_clip(&edge, 0, boundary - 1, boundary + 1).is_none());
            }
        }
    }
}
