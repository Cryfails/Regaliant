//! `reads_in_place_no_draw_time_copy` for a draw (rows L1-ex1-0129, 0130, 0132 to 0135, 0137, 0138): the vertex binding of a V# is the
//! arena run `placed` finds for its guest range, by the V#'s own base and bytes, whatever its size, count, first vertex or program. The
//! stage preparation is given no bytes of the buffer, so no copy of them can be bound. A child of the draw tests, which own the fakes.

use super::*;
use rdna::translate::fmtplan::{AttrFetch, Form, FormatPlan};

/// A stage whose one V# of `records` records of `stride` bytes (OOB_SELECT 0: the stated bytes are records times stride) is read as vertex attributes.
fn stage(code_hash: u64, base: u64, stride: u32, records: u32) -> StageIo {
    let v = Vsharp { base, stride, num_records: records, dst_sel: 0xFAC, format: 56, add_tid: false, deferred: 0, oob_select: 0, raw: [0; 4] };
    let mut s = io(code_hash, Vec::new(), vec![Resolved::Buffer(v)]);
    let a = AttrFetch { pc: 0, res: 0, location: 0, class: rdna::translate::NumClass::Float, comps: 4, instance: false, base: None, offset: 0, own_format: None };
    s.fmt = std::sync::Arc::new(FormatPlan { forms: vec![(0, Form::Attribute)], attrs: vec![a], ..Default::default() });
    s
}

/// The binding the preparation gives, with the guest ranges it asked `placed` for. `placed` hands out one device buffer for the arena run
/// (handle 77, the run at device offset 4096 for guest 0x1000) and is the preparation's only link to the guest's memory.
fn bind(s: &StageIo, first_instance: Option<u32>) -> (Result<Vec<(vk::Buffer, u64, u64)>, &'static str>, Vec<(u64, u64)>) {
    let asked = RefCell::new(Vec::new());
    let placed = |base: u64, len: u64| {
        asked.borrow_mut().push((base, len));
        (base >= 0x1000).then(|| BufRef { buffer: vk::Buffer::from_raw(77), offset: 4096 + (base - 0x1000), len })
    };
    let r = super::super::super::vtxin::of_stage(s, &super::super::super::fmtbuf::Limits::GUARANTEED, first_instance, &placed, &|_| true, false).map(|i| i.buffers);
    (r, asked.into_inner())
}

/// Every size the old core's copies were keyed on: 16 bytes (tiny, at most 256), 4 to 6 vertices (an immediate block), 64 KiB (the
/// constant limit), 256 KiB (the spike limit) and over it. The binding is the placed run of exactly the V#'s bytes each time, from the
/// guest address and nothing else; the program's hash, the first instance and the offset in the run do not change that.
#[test]
fn a_vertex_binding_is_the_placed_arena_run_of_the_v_sharps_bytes_at_every_size() {
    for records in [1u32, 4, 5, 6, 16, 4096, 16384, 16385, 100_000] {
        for hash in [1u64, 0x7536_75b8_fbec_e491] {
            for first in [None, Some(0)] {
                let (r, asked) = bind(&stage(hash, 0x1800, 16, records), first);
                let bytes = 16 * u64::from(records);
                assert_eq!(r, Ok(vec![(vk::Buffer::from_raw(77), 4096 + 0x800, bytes)]), "records {records} hash {hash:#x} first {first:?}");
                assert_eq!(asked, vec![(0x1800, bytes)], "records {records}: the only thing asked of the guest is the V#'s own range");
            }
        }
    }
}

/// A binding the arena has no run for is refused where it was, with no copy to fall back on; a V# of no bytes keeps the refusal it had.
#[test]
fn a_range_with_no_arena_run_is_refused_as_before_and_no_copy_stands_in() {
    let (r, asked) = bind(&stage(1, 0x800, 16, 8), None);
    assert!(r.is_err(), "{r:?}");
    assert_eq!(asked.len(), 1, "{asked:?}");
    let (ok, _) = bind(&stage(1, 0x1000, 16, 8), None);
    assert_eq!(ok, Ok(vec![(vk::Buffer::from_raw(77), 4096, 128)]));
}
