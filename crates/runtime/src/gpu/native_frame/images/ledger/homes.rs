//! The homes table: which home holds the newest bytes of each guest span, in the order the engine recorded the writes.
//!
//! Guest memory stays the one source of bytes. Each `VkImage` is a copy of some (level, layer) cells of it, so a span of guest
//! memory has one newest home at a time: an image cell (a recorded draw, dispatch, copy or clear wrote it), the arena (a buffer,
//! CP, DMA, fill or CPU write), or nobody the engine can prove (a skipped or refused writer, a surface whose layout gives no
//! bytes). Vulkan, "Memory Aliasing": the contents one image shows of memory written through a differently shaped image are
//! not defined, so a native engine never relies on the bytes crossing: it copies explicitly from the home that is newest
//! (`vkCmdCopyImage` between size-compatible cells of one addressing, else image to arena to image). This table is only the
//! engine's own bookkeeping of its own writes, ordered by the one write clock (`arena::write_stamp`) that buffer writes and
//! image writes already share. Nothing reads GPU memory; there is no per-frame watch or audit.
//!
//! Cost. One insert per (level, layer) cell a distinct write reached: a map cut and an insert of 0.1 to 0.3 microseconds; a draw
//! writes 1 to 8 cells. A write that repeats the previous recorded write of the frame, with no other write in between, costs a
//! comparison (`is_repeat`). A query is one map walk inside the span. GPU: none. The table lives in the frame's `WriteLedger`
//! and goes with it at the frame's start, as the ledger's stamps do.

use super::super::*;

/// What holds the newest bytes of a span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Home {
    /// The arena: a buffer, CP, DMA, fill or CPU-page write the walk recorded.
    Arena,
    /// One (level, layer) of the image of the surface at `base`.
    Cell { base: u64, level: u32, layer: u32 },
    /// The stencil aspect of a depth image at `base`, in the guest layout of this layer.
    Stencil { base: u64, layer: u32 },
    /// Some cell of the surface at `base` (a write that named no level, or more cells than `CELL_LIMIT`): the whole span of the
    /// surface's range.
    Surface { base: u64 },
    /// Bytes nobody proves: a skipped or refused writer's span, or a surface whose layout gives no bytes. The name a reader of
    /// them is refused by.
    Unknown(&'static str),
}

/// More cells than this in one write are put as one `Home::Surface` span (bounds the cost of a write of a long chain of an array).
pub(in crate::gpu::native_frame::images) const CELL_LIMIT: usize = 256;

/// One piece of the table: `[start, end)`, its home and the stamp of the write that put it there.
pub(in crate::gpu::native_frame::images) type Piece = (u64, u64, Home, u64);

/// The table: sorted, disjoint spans of guest memory to their newest home.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct WriteHomes {
    map: BTreeMap<u64, (u64, Home, u64)>,
    /// The image write (surface, extent) put last, while nothing else was put since: a repeat of it changes no home.
    last: Option<(u64, Extent)>,
    /// Test and census only: spans put, and writes through a surface whose layout gives no bytes (no span to put).
    pub(in crate::gpu::native_frame::images) puts: u64,
    pub(in crate::gpu::native_frame::images) unplaced: u64,
    /// (cell stamp, cell start) to (cell end, the older arena pieces the cell was put over): `put_cell`, `under`.
    under: BTreeMap<(u64, u64), (u64, Vec<(u64, u64, u64)>)>,
}

/// The most arena pieces kept under one cell, and the most cells kept with them (the oldest stamp goes first).
const UNDER_PIECES: usize = 8;
const UNDER_LIMIT: usize = 4096;

impl WriteHomes {
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn assert_cold(&self) {
        let Self { map, last, puts, unplaced, under } = self;
        assert!(map.is_empty() && last.is_none() && under.is_empty());
        assert_eq!((*puts, *unplaced), (0, 0));
    }

    /// Whether `key` is the image write put last with no other write put since.
    pub(in crate::gpu::native_frame::images) fn is_repeat(&self, key: (u64, Extent)) -> bool {
        self.last == Some(key)
    }

    /// The last image write is no longer one a repeat of can be skipped: a partner served from its bytes (`alias_forfeit`, refill.rs) holds
    /// them as its own now, so the same write again reaches them again.
    pub(in crate::gpu::native_frame::images) fn forget_last(&mut self) {
        self.last = None;
    }

    /// Notes `key` as the image write put last (call after its spans were put).
    pub(in crate::gpu::native_frame::images) fn set_last(&mut self, key: (u64, Extent)) {
        self.last = Some(key);
    }

    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Puts `home` as the newest holder of `[start, end)` at `stamp`, over whatever held pieces of it before (a piece that
    /// straddles an edge is cut). A write of another home than the last recorded image write forgets that write.
    pub(in crate::gpu::native_frame::images) fn put(&mut self, start: u64, end: u64, home: Home, stamp: u64) {
        self.put_with_padding(start, end, home, stamp, false);
    }

    fn put_with_padding(&mut self, start: u64, end: u64, home: Home, stamp: u64, remember: bool) {
        if start >= end {
            return;
        }
        self.last = None;
        self.puts += 1;
        let from = self.map.range(..=start).next_back().map_or(0, |(&k, _)| k);
        let hit: Vec<(u64, (u64, Home, u64))> = self.map.range(from..end).filter(|(_, v)| v.0 > start).map(|(s, v)| (*s, *v)).collect();
        // The interval walk already has the exact overwritten rows. Keep
        // only older arena ranges for a padded cell. Never retain a prefix
        // of a fragmented set as if it were complete.
        if remember && stamp != 0 {
            let mut below = Vec::new();
            for &(s, (e, h, st)) in &hit {
                if h == Home::Arena && st != 0 && st < stamp {
                    if below.len() == UNDER_PIECES {
                        below.clear();
                        break;
                    }
                    below.push((s.max(start), e.min(end), st));
                }
            }
            if !below.is_empty() {
                if self.under.len() >= UNDER_LIMIT {
                    self.under.pop_first();
                }
                self.under.insert((stamp, start), (end, below));
            }
        }
        for (s, (e, h, st)) in hit {
            self.map.remove(&s);
            if s < start {
                self.map.insert(s, (start, h, st));
            }
            if e > end {
                self.map.insert(end, (e, h, st));
            }
        }
        self.map.insert(start, (end, home, stamp));
    }

    /// Record the previous arena pieces for a padded cell without a second
    /// walk. Only the current mapped fill can supply the untouched bytes.
    pub(in crate::gpu::native_frame::images) fn put_cell(&mut self, start: u64, end: u64, home: Home, stamp: u64) {
        self.put_with_padding(start, end, home, stamp, true);
    }

    /// The arena pieces `put_cell` kept under the cell put at `stamp`, cut to `[start, end)`, while that cell is the one home
    /// of every byte of it. None: no such cell, or a later write took part of the span.
    pub(in crate::gpu::native_frame::images) fn under(&self, start: u64, end: u64, stamp: u64) -> Option<Vec<(u64, u64, u64)>> {
        let pieces = self.pieces(start, end);
        let [(a, b, Home::Cell { .. }, s)] = pieces[..] else { return None };
        let (_, (stop, below)) = self.under.range((stamp, 0)..=(stamp, start)).next_back()?;
        if (a, b, s) != (start, end, stamp) || *stop < end {
            return None;
        }
        Some(below.iter().filter_map(|&(lo, hi, at)| {
            let (lo, hi) = (lo.max(start), hi.min(end));
            (lo < hi).then_some((lo, hi, at))
        }).collect())
    }

    /// First four clipped ownership intervals only, with explicit truncation.
    pub(in crate::gpu::native_frame::images) fn trace_sample(&self, start: u64, end: u64) -> (Vec<Piece>, bool) {
        let from = self.map.range(..=start).next_back().map_or(start, |(&k, _)| k);
        let mut rows = self.map.range(from..end).filter(|(_, v)| v.0 > start)
            .map(|(&s, &(e, h, st))| (s.max(start), e.min(end), h, st));
        let sample = rows.by_ref().take(4).collect();
        (sample, rows.next().is_some())
    }

    /// The pieces of the table inside `[start, end)`, cut to it, in address order. Bytes no home was put on are not listed.
    pub(in crate::gpu::native_frame::images) fn pieces(&self, start: u64, end: u64) -> Vec<Piece> {
        let mut out = Vec::new();
        if start >= end {
            return out;
        }
        let from = self.map.range(..=start).next_back().map_or(0, |(&k, _)| k);
        for (&s, &(e, h, st)) in self.map.range(from..end) {
            if e <= start {
                continue;
            }
            out.push((s.max(start), e.min(end), h, st));
        }
        out
    }

    /// The first name of an `Unknown` home inside `[start, end)`: the bytes there are nobody's the engine can prove.
    pub(in crate::gpu::native_frame::images) fn unknown_over(&self, start: u64, end: u64) -> Option<&'static str> {
        self.pieces(start, end).into_iter().find_map(|(_, _, h, _)| match h {
            Home::Unknown(n) => Some(n),
            _ => None,
        })
    }

    /// The newest home may be unknown from a skipped writer or from the
    /// native depth writer having no guest metadata bytes to export.
    pub(in crate::gpu::native_frame::images) fn has_skipped_writer(&self, start: u64, end: u64) -> bool {
        let from = self.map.range(..=start).next_back().map_or(start, |(&k, _)| k);
        self.map.range(from..end).any(|(_, &(e, home, _))| e > start && home == Home::Unknown(hole::READ_BEFORE_WRITE))
    }

    /// Whether every byte of `[start, end)` has a home and `pred` holds of each piece (the span is wholly one kind of home).
    pub(in crate::gpu::native_frame::images) fn all_of(&self, start: u64, end: u64, pred: impl Fn(&Home) -> bool) -> bool {
        let mut at = start;
        for (s, e, h, _) in self.pieces(start, end) {
            if s != at || !pred(&h) {
                return false;
            }
            at = e;
        }
        at >= end
    }

    /// The RGB store deliberately leaves an unknown byte home. The same
    /// unsplit interval and stamp must still be present. Any later write,
    /// even another unknown or an alias covering one byte, breaks this test.
    pub(in crate::gpu::native_frame::images) fn holds_rgb_marker(&self, start: u64, end: u64, stamp: u64) -> bool {
        start < end && self.map.get(&start) == Some(&(end, Home::Unknown(hole::IMAGE_CONTENTS_UNPROVEN), stamp))
    }

    /// A single, still intact arena write predates the image stamp. This does
    /// not prove the image copied that fill or that the arena has no pending work.
    pub(in crate::gpu::native_frame::images) fn intact_arena_before(&self, start: u64, end: u64, stamp: u64) -> bool {
        self.single_arena_stamp(start, end).is_some_and(|at| at < stamp)
    }

    /// The exact write still owns every byte in this clip.
    pub(in crate::gpu::native_frame::images) fn single_arena_stamp(&self, start: u64, end: u64) -> Option<u64> {
        if start >= end {
            return None;
        }
        let (_, &(stop, home, stamp)) = self.map.range(..=start).next_back()?;
        (stop >= end && home == Home::Arena && stamp != 0).then_some(stamp)
    }

    /// The greatest stamp of a piece inside `[start, end)` (the newest write that met it), None when no home was put there.
    pub(in crate::gpu::native_frame::images) fn newest_stamp(&self, start: u64, end: u64) -> Option<u64> {
        self.pieces(start, end).into_iter().map(|p| p.3).max()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const C0: Home = Home::Cell { base: 0x1000, level: 0, layer: 0 };
    const C1: Home = Home::Cell { base: 0x1000, level: 1, layer: 0 };

    #[test]
    fn a_later_write_takes_the_span_it_meets_and_cuts_the_edges() {
        let mut h = WriteHomes::default();
        h.put(0x1000, 0x3000, C0, 1);
        h.put(0x2000, 0x2800, Home::Arena, 2);
        assert_eq!(h.pieces(0x0, 0x4000), vec![(0x1000, 0x2000, C0, 1), (0x2000, 0x2800, Home::Arena, 2), (0x2800, 0x3000, C0, 1)]);
        // Over an edge: the cell loses its tail, the new piece is whole.
        h.put(0x2c00, 0x3400, C1, 3);
        assert_eq!(h.pieces(0x2800, 0x3400), vec![(0x2800, 0x2c00, C0, 1), (0x2c00, 0x3400, C1, 3)]);
        // A piece that wholly covers older ones takes them all.
        h.put(0x0800, 0x4000, Home::Unknown("read_before_write"), 4);
        assert_eq!(h.pieces(0x0, 0x5000), vec![(0x0800, 0x4000, Home::Unknown("read_before_write"), 4)]);
    }

    #[test]
    fn intact_arena_before_requires_one_older_home_without_a_cut() {
        let mut h = WriteHomes::default();
        h.put(8, 80, Home::Arena, 4);
        assert!(h.intact_arena_before(16, 64, 5));
        assert!(!h.intact_arena_before(16, 64, 4));
        assert!(!h.intact_arena_before(8, 81, 5));
        h.put(63, 64, Home::Unknown("skipped"), 6);
        assert!(!h.intact_arena_before(16, 64, 7));
        h.put(63, 64, Home::Arena, 8);
        assert!(!h.intact_arena_before(16, 64, 9));
        assert!(h.intact_arena_before(16, 63, 9));
    }

    #[test]
    fn stamps_order_the_homes_of_a_span_and_the_newest_is_found() {
        let mut h = WriteHomes::default();
        assert_eq!(h.newest_stamp(0, 0x10000), None);
        h.put(0x1000, 0x2000, C0, 5);
        h.put(0x1800, 0x2800, Home::Arena, 9);
        h.put(0x2000, 0x2400, C1, 7);
        assert_eq!(h.newest_stamp(0x1000, 0x1800), Some(5));
        assert_eq!(h.newest_stamp(0x1000, 0x1801), Some(9));
        assert_eq!(h.newest_stamp(0x2000, 0x2400), Some(7), "the cell put after the arena piece holds its part");
        assert_eq!(h.newest_stamp(0x2400, 0x2800), Some(9));
        assert_eq!(h.newest_stamp(0x2800, 0x3000), None);
    }

    #[test]
    fn a_span_is_one_kind_of_home_only_where_every_byte_has_it() {
        let mut h = WriteHomes::default();
        h.put(0x1000, 0x2000, Home::Arena, 1);
        h.put(0x2000, 0x3000, Home::Arena, 2);
        assert!(h.all_of(0x1000, 0x3000, |x| *x == Home::Arena), "two adjacent arena pieces are one span");
        assert!(!h.all_of(0x1000, 0x3001, |x| *x == Home::Arena), "a byte no home holds");
        h.put(0x2400, 0x2500, C0, 3);
        assert!(!h.all_of(0x1000, 0x3000, |x| *x == Home::Arena));
        assert!(h.all_of(0x2400, 0x2500, |x| matches!(x, Home::Cell { .. })));
        assert!(h.all_of(0x4000, 0x4000, |_| false), "an empty span is trivially so");
    }

    #[test]
    fn an_unknown_home_names_the_bytes_nobody_proves() {
        let mut h = WriteHomes::default();
        h.put(0x1000, 0x2000, C0, 1);
        assert_eq!(h.unknown_over(0, 0x10000), None);
        h.put(0x1800, 0x1c00, Home::Unknown("skipped_writer"), 2);
        assert_eq!(h.unknown_over(0x1000, 0x1800), None);
        assert_eq!(h.unknown_over(0x1000, 0x1801), Some("skipped_writer"));
        // A recorded write after it makes the bytes its own again.
        h.put(0x1000, 0x2000, C1, 3);
        assert_eq!(h.unknown_over(0, 0x10000), None);
    }

    #[test]
    fn a_repeat_of_the_last_image_write_is_known_until_another_home_is_put() {
        let mut h = WriteHomes::default();
        let key = (0x1000u64, Some((0u32, 0u32, (0u32, 1u32))));
        assert!(!h.is_repeat(key));
        h.put(0x1000, 0x2000, C0, 1);
        h.set_last(key);
        assert!(h.is_repeat(key));
        assert!(!h.is_repeat((0x1000, None)));
        h.put(0x9000, 0x9100, Home::Arena, 2);
        assert!(!h.is_repeat(key), "any other put forgets it");
    }

    /// Needs nothing but the CPU: `cargo test ... the_homes_path_costs -- --ignored --nocapture`. What the walk pays per write in the table
    /// (a debug build at opt-level 0 here: an upper bound, read the order of magnitude): 20 thousand buffer-sized puts over a table that
    /// already holds 2 thousand image cells, and 20 thousand repeats of one image write.
    #[test]
    #[ignore]
    fn the_homes_path_costs() {
        use std::time::Instant;
        let mut h = WriteHomes::default();
        for i in 0..2000u64 {
            h.put(0x1_0000_0000 + i * 0x4000, 0x1_0000_0000 + i * 0x4000 + 0x3000, Home::Cell { base: 0x1_0000_0000, level: (i % 8) as u32, layer: (i / 8) as u32 }, i + 1);
        }
        let t = Instant::now();
        for i in 0..20_000u64 {
            let a = 0x1_0000_0000 + (i * 0x9e37) % 0x800_0000;
            h.put(a, a + 0x100 + (i % 7) * 0x1000, Home::Arena, 3000 + i);
        }
        let per_put = t.elapsed().as_nanos() as f64 / 20_000.0;
        let key = (0x1_0000_0000u64, None);
        h.set_last(key);
        let t = Instant::now();
        let mut n = 0u32;
        for _ in 0..20_000 {
            n += u32::from(h.is_repeat(key));
        }
        let per_repeat = t.elapsed().as_nanos() as f64 / 20_000.0;
        println!("homes: {per_put:.0} ns per buffer-write put (table {} pieces), {per_repeat:.1} ns per repeat test ({n})", h.map.len());
    }

    #[test]
    fn empty_and_reversed_spans_put_nothing() {
        let mut h = WriteHomes::default();
        h.put(0x2000, 0x2000, Home::Arena, 1);
        h.put(0x3000, 0x2000, Home::Arena, 2);
        assert!(h.is_empty() && h.puts == 0);
        assert!(h.pieces(0x3000, 0x2000).is_empty());
    }

    #[test]
    fn fragmented_padding_requires_the_entire_history() {
        let mut homes = WriteHomes::default();
        for i in 0..=(UNDER_PIECES as u64) {
            homes.put(i * 4, i * 4 + 4, Home::Arena, i + 1);
        }
        let end = 4 * (UNDER_PIECES as u64 + 1);
        homes.put_cell(0, end, C0, 100);
        assert!(homes.under(0, end, 100).is_none());
        assert_eq!(homes.pieces(0, end), vec![(0, end, C0, 100)]);
    }

    #[test]
    fn a_cell_put_keeps_only_the_older_arena_pieces_under_it() {
        let mut h = WriteHomes::default();
        h.put(0x1000, 0x1800, Home::Arena, 1);
        h.put(0x1800, 0x1c00, C1, 2);
        h.put(0x1c00, 0x2000, Home::Arena, 3);
        h.put_cell(0x1000, 0x2000, C0, 4);
        assert_eq!(h.pieces(0x1000, 0x2000), vec![(0x1000, 0x2000, C0, 4)]);
        assert_eq!(h.under(0x1000, 0x2000, 4), Some(vec![(0x1000, 0x1800, 1), (0x1c00, 0x2000, 3)]));
        assert_eq!(h.under(0x1400, 0x1c00, 4), Some(vec![(0x1400, 0x1800, 1)]));
        assert_eq!(h.under(0x1000, 0x2000, 3), None, "only the cell put at that stamp");
        h.put(0x1f00, 0x2000, Home::Arena, 5);
        assert_eq!(h.under(0x1000, 0x2000, 4), None, "a later write took part of the cell");
        assert_eq!(h.under(0x1000, 0x1f00, 4), Some(vec![(0x1000, 0x1800, 1), (0x1c00, 0x1f00, 3)]));
        h.put_cell(0x1000, 0x1f00, C0, 6);
        assert_eq!(h.under(0x1000, 0x1f00, 6), None, "a rewrite of the cell keeps no older arena piece");
        assert_eq!(h.under(0x1000, 0x1f00, 4), None);
        h.put_cell(0x4000, 0x5000, C0, 7);
        assert_eq!(h.under(0x4000, 0x5000, 7), None, "bytes no write reached prove no padding");
    }
}
