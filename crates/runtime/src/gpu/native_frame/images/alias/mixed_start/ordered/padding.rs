//! Source padding under one written cell. An image write reaches its layout's texels only, so the guest bytes the layout
//! skips keep the arena write that was newest there when the cell was put (`WriteHomes::put_cell`). Seed a source clip from
//! the current backing of exactly those recorded fills, then the cell's texels are scattered over it; anything else stops.

use super::*;

/// Arena copies that seed one source clip before its texels are scattered, with the receipts `current` checks again.
pub(super) struct Padding {
    pub(super) reads: Vec<(u64, BufRef)>,
    pub(super) proofs: Vec<Proof>,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Every byte of `[a, b)`, a piece of the source `slice` whose one newest home is the cell put at `home_stamp`, is a texel of
    /// `layout`'s `layer` or lies in an arena piece kept under that cell whose exact recorded fill is still the ordered, current
    /// backing. Cost: one table walk, and per kept piece (at most `UNDER_PIECES`) one fill lookup and one arena check, plus the
    /// edge-block swizzle of `occupied_clip` for each gap between them.
    pub(super) fn ordered_source_padding(
        &self, arena: &dyn Arena, layout: &NativeLayout, layer: u32, slice: GuestRange, (a, b): (u64, u64), home_stamp: u64,
    ) -> Option<Padding> {
        let texels = |lo: u64, hi: u64| lo == hi || occupied_clip(layout, layer, lo - slice.base, hi - slice.base).is_some();
        let mut out = Padding { reads: Vec::new(), proofs: Vec::new() };
        let mut cursor = a;
        for (lo, hi, stamp) in self.contents.ledger.homes.under(a, b, home_stamp)? {
            let fill = self.guest_reads.homes.lock().recorded_fill(stamp)?;
            if lo < cursor || stamp >= home_stamp || stamp <= fill.point.start.before || !texels(cursor, lo) {
                return None;
            }
            let range = GuestRange { base: lo, len: hi - lo };
            out.reads.push((lo, fill_buffer(arena, range, fill)?));
            out.proofs.push(Proof::Backing { range, recorded: Box::new(fill) });
            cursor = hi;
        }
        (!out.reads.is_empty() && texels(cursor, b)).then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::images::refill::Route;
    use crate::gpu::native_frame::images::tests::refill::entry;
    use ash::vk::Handle;

    const TILE: u64 = 1 << 16;
    const BASE: u64 = 0x1000_0000;
    const WRITER: u64 = BASE + TILE;

    struct Kept {
        prefix: (GuestRange, u64),
        cell: (GuestRange, vk::Image, u64, u64),
        fill: BufRef,
        current: std::cell::Cell<bool>,
    }

    impl Arena for Kept {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            let delta = r.base.checked_sub(WRITER).filter(|d| d + r.len <= self.fill.len).ok_or("no live buffer")?;
            Ok(BufRef { offset: self.fill.offset + delta, len: r.len, ..self.fill })
        }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
            panic!("padding is copied on the device, never read on the CPU")
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
        fn clip_epoch(&self) -> Option<(u64, u64, u64)> {
            Some((1, 0, 0))
        }
        fn ordered_arena_word(&self, clip: GuestRange, stamp: u64) -> Option<u32> {
            ((clip, stamp) == self.prefix).then_some(0x4e7361b2)
        }
        fn ordered_cell_clip(&self, clip: GuestRange, image: vk::Image, layer: u64, stamp: u64) -> bool {
            (clip, image, layer, stamp) == self.cell
        }
        fn ordered_fill(&self, fill: issue::seam::RecordedFill, part: GuestRange) -> bool {
            self.current.get() && fill.point.buffer == self.fill && fill.range.base <= part.base
                && part.base + part.len <= fill.range.base + fill.range.len
        }
    }

    /// A 100-texel-wide source fills 100 of each tile row's 128 columns; its write never reaches the rest.
    fn fixture(kept: bool) -> (NativeImages, Kept) {
        let layout = |sw_mode, width, height| {
            NativeLayout::for_game(&SurfaceDesc { sw_mode, format: 64, width, height, levels: 1, slices: 1, linear_pitch: None })
                .unwrap()
        };
        let mut s = NativeImages::new();
        s.retirement.live_retire = true;
        let mut src = entry(WRITER, layout(27, 100, 64), vk::Format::R32G32_UINT, Made::Texture, 1, 1);
        let mut dst = entry(BASE, layout(9, 256, 64), vk::Format::R16G16B16A16_SFLOAT, Made::Texture, 1, 1);
        src.image = vk::Image::from_raw(11);
        dst.image = vk::Image::from_raw(12);
        let image = src.image;
        s.surf_insert(WRITER, src);
        s.surf_insert(BASE, dst);
        s.link_overlaps(BASE);
        let range = GuestRange { base: WRITER, len: TILE };
        let fill_stamp = issue::arena::write_stamp();
        s.contents.ledger.homes.put(WRITER, WRITER + TILE, Home::Arena, fill_stamp);
        let home_stamp = issue::arena::write_stamp();
        s.contents.ledger.record_levels(WRITER, 0, 0, (0, 1));
        let owner = Home::Cell { base: WRITER, level: 0, layer: 0 };
        if kept {
            s.contents.ledger.homes.put_cell(WRITER, WRITER + TILE, owner, home_stamp);
        } else {
            s.contents.ledger.homes.put(WRITER, WRITER + TILE, owner, home_stamp);
        }
        s.alias_owe(WRITER, BASE, &[(WRITER, BASE + 2 * TILE)], BTreeSet::from([(0, 0)]));
        let prefix_stamp = issue::arena::write_stamp();
        s.contents.ledger.homes.put(BASE, WRITER, Home::Arena, prefix_stamp);
        let buffer = BufRef { buffer: vk::Buffer::from_raw(17), offset: 4096, len: TILE };
        let fill = issue::seam::RecordedFill {
            at: At { queue: 0, submit: 2, packet: 8, seq: 2 }, range, word: 0x3c3c3c3c,
            point: issue::seam::FillPoint {
                start: issue::seam::FillStart { before: fill_stamp - 1, memory: 3, map: 1, events: 0 },
                slot: 0, batch: 2, version: 7, buffer,
            },
        };
        s.guest_reads.homes.get_mut().remember_fill(fill_stamp, fill);
        let arena = Kept {
            prefix: (GuestRange { base: BASE, len: TILE }, prefix_stamp),
            cell: (range, image, s.contents.ledger.latest_layer[&(WRITER, 0)], home_stamp),
            fill: buffer,
            current: std::cell::Cell::new(true),
        };
        (s, arena)
    }

    #[test]
    fn ordered_source_padding_comes_only_from_the_exact_fill_kept_under_the_cell() {
        let want = [Cell { level: 0, layer: 0, window: (0, 2 * TILE), route: Route::Cpu }];
        let caps = TransferCaps::default();

        let (mut s, arena) = fixture(false);
        assert!(s.plan_ordered_alias_refill(&arena, BASE, &want, caps).is_none(), "the homes table alone lost the padding's writer");
        s.active.surfaces.clear();

        let (mut s, arena) = fixture(true);
        let work = s.plan_ordered_alias_refill(&arena, BASE, &want, caps).expect("texels from the cell, padding from its fill");
        assert!(work.current(&arena));
        assert_eq!(work.transfer.guest_len, 2 * TILE);
        assert_eq!(work.transfer.arena_fills, [(0, TILE, 0x4e7361b2)]);
        assert_eq!(work.transfer.arena_reads, [arena.fill]);
        let copies = &work.transfer.arena_copies[&arena.fill.buffer];
        assert_eq!((copies.len(), copies[0].src_offset, copies[0].dst_offset, copies[0].size), (1, 4096, TILE, TILE));
        assert_eq!(&work.transfer.source_tiles[0].words[9..11], &[0, TILE as u32]);

        arena.current.set(false);
        assert!(!work.current(&arena), "the fill's bytes are no longer the current backing");
        assert!(s.plan_ordered_alias_refill(&arena, BASE, &want, caps).is_none());
        s.active.surfaces.clear();
    }
}
