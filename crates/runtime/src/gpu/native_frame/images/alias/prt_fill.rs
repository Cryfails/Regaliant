//! The backing under an ordered fill that crosses a shared range: memory inside a partially-resident-texture aperture
//! (`Arena::prt_region`) or bytes the map has non-resident now (`Arena::non_resident`). Two images over such memory (one
//! layer's tail the other's head) are ordered by the receipted fill newer than both (`guestsync.rs`, `fill_cover_why`); this
//! decides whether the bytes the fill left are the bytes a reader of that memory sees.
//!
//! An unmapped page discards writes and reads zero (PS5 PRT; Vulkan `residencyNonResidentStrict`), a mapped one holds the fill's
//! word, and the arena's device copy holds the word either way. Only a zero word gives the same bytes on every page, so only
//! that is accepted. `Arena::ordered_fill` still decides the order and pins the map generation the fill ran under (no map or
//! unmap since), so the residency it met is the one the reader meets. A save hole (the arena lacks the frame-start bytes) and
//! any other word keep the refusal.

use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::issue::seam::{Arena, RecordedFill};

/// A save hole under the piece: the arena does not hold the memory's bytes.
pub(in crate::gpu::native_frame::images) const SAVE_HOLE: &str = "backing";
/// A non-zero fill over PRT memory: an unmapped page reads zero, the arena holds the word.
pub(in crate::gpu::native_frame::images) const PRT_WORD: &str = "backing_prt_word";

/// Whether the arena's bytes of `part` after `fill` are the memory's, by its backing alone (the order is the caller's).
pub(in crate::gpu::native_frame::images) fn fill_backing(arena: &dyn Arena, fill: RecordedFill, part: GuestRange) -> Result<(), &'static str> {
    if arena.save_hole(part).is_some() { return Err(SAVE_HOLE); }
    if !(arena.non_resident(part) || arena.prt_region(part)) { return Ok(()); }
    if fill.word != 0 { return Err(PRT_WORD); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::{BufRef, FillPoint, FillStart};
    use crate::gpu::native_frame::compute::At;
    use ash::vk;

    struct Mem { hole: bool, prt: bool, unmapped: bool }
    impl Arena for Mem {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { self.hole.then_some("gpu_image_contents") }
        fn non_resident(&self, _: GuestRange) -> bool { self.unmapped }
        fn prt_region(&self, _: GuestRange) -> bool { self.prt }
    }

    fn fill(word: u32) -> RecordedFill {
        let range = GuestRange { base: 0x10cbb00000, len: 0xf00000 };
        RecordedFill {
            at: At { queue: 0, submit: 16, packet: 0x10017004e4, seq: 0x10f9 }, range, word,
            point: FillPoint {
                start: FillStart { before: 1, map: 1, events: 0, memory: 0 },
                slot: 0, batch: 7, version: 1,
                buffer: BufRef { buffer: vk::Buffer::null(), offset: 0, len: range.len },
            },
        }
    }

    #[test]
    fn a_zero_fill_over_prt_memory_is_the_memory_and_any_other_word_or_a_save_hole_is_not() {
        let part = GuestRange { base: 0x10cc3f0000, len: 0x610000 };
        let plain = Mem { hole: false, prt: false, unmapped: false };
        let aperture = Mem { hole: false, prt: true, unmapped: false };
        let unmapped = Mem { hole: false, prt: true, unmapped: true };
        // Control: ordinary memory holds whatever word the fill wrote.
        assert_eq!(fill_backing(&plain, fill(0x3c3c_3c3c), part), Ok(()));
        // The live case: a zero fill in a PRT aperture, mapped or not, reads zero on every page.
        assert_eq!(fill_backing(&aperture, fill(0), part), Ok(()));
        assert_eq!(fill_backing(&unmapped, fill(0), part), Ok(()));
        // A non-zero word: an unmapped page would read zero where the arena holds the word.
        assert_eq!(fill_backing(&aperture, fill(0x3c3c_3c3c), part), Err(PRT_WORD));
        assert_eq!(fill_backing(&unmapped, fill(1), part), Err(PRT_WORD));
        // A save hole is never covered, whatever the word.
        assert_eq!(fill_backing(&Mem { hole: true, prt: false, unmapped: false }, fill(0), part), Err(SAVE_HOLE));
        assert_eq!(fill_backing(&Mem { hole: true, prt: true, unmapped: true }, fill(0), part), Err(SAVE_HOLE));
    }
}
