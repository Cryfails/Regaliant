//! DMA_DATA behind recorded GPU work (live engine, `lvcp`): every memory write the packet makes goes in the queue's command
//! stream, at its place after the GPU work before it, or is refused by name. The CPU never writes it ahead of that work.
//!
//! The fields, per AMD's PAL `PM4_ME_DMA_DATA` (the layout the walk already decodes in `Reader::dma_data`):
//! - ordinal2 `src_sel` 30:29 (`ME_DMA_DATA_src_sel_enum`: 0 src_addr_using_sas, 1 gds, 2 data, 3 src_addr_using_l2) and `dst_sel` 21:20
//!   (`ME_DMA_DATA_dst_sel_enum`: 0 dst_addr_using_das, 1 gds, 2 dst_nowhere, 3 dst_addr_using_l2);
//! - ordinal7 `byte_count` 25:0, `sas` 26 and `das` 27 (the source and destination address space: 0 memory, 1 register), `saic` 28 and
//!   `daic` 29 (the source and destination address do not increment: the same dword is read, or written, for every dword of the count).
//!
//! What each form becomes in the stream (`dma_data` picks the form, these are the ones with an increment flag or a register source):
//! - memory to memory, neither flag: `LiveCp::copy` of the whole range (in `dma_data`).
//! - `daic` only: the destination dword is written once per source dword, in order, so it ends holding the LAST source dword: one
//!   4 byte `LiveCp::copy`.
//! - `saic` only: the one source dword fills the destination range: a 4 byte `LiveCp::copy` and then copies of the destination onto
//!   itself that double the written part (`log2(dwords)` device copies, none overlapping).
//! - both flags: one 4 byte copy.
//! - a register source (`sas`): the value is the register file's at this packet (the file is the walk's own state, in packet order, as
//!   for COPY_DATA); it goes in the stream as one fill (`LiveCp::fill`), or as one word with `daic`.
//! - a GDS source: no value is proven; nothing is written (named `dma_data_src_register_or_gds`).
//!
//! A form whose source and destination ranges overlap is refused by name: the dword by dword order of the CPU loop would be
//! the result, and neither the device copy (`vkCmdCopyBuffer` forbids overlap) nor a source states what the hardware does.
//!
//! Cost per packet: the copy plan is a few words of arithmetic (`log2(dwords)` steps at most for `saic`); the device does one
//! copy or fill command per step instead of a CPU read and write per dword. Behind no recorded work none of this runs.

use super::LiveCp;
use crate::gpu::native_frame::reader::Reader;
use std::sync::Arc;

/// A DMA_DATA copy with an increment flag whose source and destination ranges overlap: no source states the result.
pub(super) const DMA_DATA_OVERLAP_UNMODELLED: &str = "dma_data_overlap_unmodelled";

/// One device copy of the plan: `(dst, src, bytes)`.
pub(super) type CopyStep = (u64, u64, u64);

fn overlaps(a: u64, alen: u64, b: u64, blen: u64) -> bool {
    a < b.saturating_add(blen) && b < a.saturating_add(alen)
}

/// The device copies that carry a DMA_DATA memory copy with `saic` or `daic` set, in order (each one runs after the one before it).
/// Only whole dwords are copied (`bytes / 4`), as the CPU loop does. Err: the ranges overlap (named). Neither flag set is not a
/// plan (the packet's plain copy is one device copy of `bytes`, made by `dma_data`).
pub(super) fn plan_copy(dst: u64, src: u64, bytes: u64, saic: bool, daic: bool) -> Result<Vec<CopyStep>, &'static str> {
    debug_assert!(saic || daic, "a plain copy is not planned here");
    let dwords = bytes / 4;
    if dwords == 0 {
        return Ok(Vec::new());
    }
    let total = dwords * 4;
    let src_len = if saic { 4 } else { total };
    let dst_len = if daic { 4 } else { total };
    if overlaps(dst, dst_len, src, src_len) {
        return Err(DMA_DATA_OVERLAP_UNMODELLED);
    }
    if daic {
        // The destination dword takes every source dword in turn (a fixed one when saic too): it ends with the last one.
        let last = if saic { src } else { src + total - 4 };
        return Ok(vec![(dst, last, 4)]);
    }
    // saic only: the source dword fills the whole destination range.
    let mut steps = vec![(dst, src, 4)];
    let mut done = 4;
    while done < total {
        let n = done.min(total - done);
        steps.push((dst + done, dst, n));
        done += n;
    }
    Ok(steps)
}

impl Reader {
    /// A DMA_DATA memory copy with `saic` or `daic` behind recorded GPU work: in the stream (see the module comment). A step the
    /// stream refuses is named and the steps after it are not recorded (the live queue books the destination it could not record).
    pub(super) fn dma_copy_in_stream(&mut self, l: &Arc<dyn LiveCp>, dst: u64, src: u64, bytes: u64, saic: bool, daic: bool) {
        let steps = match plan_copy(dst, src, bytes, saic, daic) {
            Ok(s) => s,
            Err(n) => {
                self.skips.note(n);
                return;
            }
        };
        for (d, s, n) in steps {
            if let Err(why) = l.copy(d, s, n) {
                self.skips.note(why);
                return;
            }
        }
    }

    /// A DMA_DATA fill of `dwords` dwords with a value the CPU holds (a register's) behind recorded GPU work: one device fill.
    pub(super) fn dma_fill_in_stream(&mut self, l: &Arc<dyn LiveCp>, dst: u64, value: u32, dwords: u64) {
        if let Err(why) = l.fill(dst, value, dwords * 4) {
            self.skips.note(why);
        }
    }
}
