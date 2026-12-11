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
//! - a GDS source (`src_sel` 1) without `sas`: refused by name, nothing is written (named `dma_data_src_register_or_gds`).
//! - `sas` with `src_sel` 1 (gds): refused by name, `dma_data_src_sel_sas_unmodelled:1`, nothing is written. This is the walk's own guard
//!   (`Reader::dma_data_source_defined`, which runs first and also covers a packet the checks below would refuse for another reason), so one
//!   rule holds with and without recorded work; `refuse_form` answers with the same name.
//! - `sas` with `src_sel` 3 (src_addr_using_l2): `sas` is not read. PAL's `ME_DMA_DATA_src_sel_enum` names the address space of the source for
//!   `src_addr_using_sas` (0) only; `src_addr_using_l2` (3) is a source address read through L2, which is memory (Linux `nvd.h`, `PACKET3_DMA_DATA_SRC_SEL`:
//!   "0 - SRC_ADDR using SAS ... 3 - SRC_ADDR using L2", and `PACKET3_DMA_DATA_CMD_SAS` "0 - memory 1 - register"). The packet is the memory
//!   copy of `sas` 0, counted `dma_data_sas_ignored:3` (best evidence, not proof: neither header has prose for the field).
//!
//! The field check (`refuse_form`, called once per packet by `dma_data` before any write). The layout is checked against
//! `gfx9_plus_merged_f32_me_pm4_packets.h` (`PM4_ME_DMA_DATA`, line 1224; `gfx9_plus_merged_f32_pfp_pm4_packets.h` `PM4_PFP_DMA_DATA` has the
//! same fields; the MEC header's `PM4_MEC_DMA_DATA` has them too, with `sas`/`das` defined as memory only). The lines quoted:
//! - ordinal2: `engine_sel : 1; src_indirect : 1; dst_indirect : 1; reserved1 : 10; src_cache_policy : 2; reserved2 : 5; dst_sel : 2;
//!   reserved3 : 3; dst_cache_policy : 2; reserved4 : 2; src_sel : 2; cp_sync : 1` (so `dst_sel` is 21:20 and `src_sel` 30:29);
//! - ordinal7: `byte_count : 26; sas : 1; das : 1; saic : 1; daic : 1; raw_wait : 1; dis_wc : 1` (so 25:0, 26, 27, 28, 29);
//! - `src_sel__me_dma_data__src_addr_using_sas = 0, __gds = 1, __data = 2, __src_addr_using_l2 = 3`; `dst_sel__me_dma_data__dst_addr_using_das = 0,
//!   __gds = 1, __dst_nowhere = 2, __dst_addr_using_l2 = 3`; `sas__me_dma_data__memory = 0, __register = 1` (`das` the same);
//!   `saic__me_dma_data__increment = 0, __no_increment = 1` (`daic` the same).
//! The bit positions the walk decodes match the header. A form no source defines is refused by name, never carried out with a guess.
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

/// `src_sel` 1 (`src_sel__me_dma_data__gds`) without `sas` is refused with the packet walk's own name (`name::DMA_DATA_SRC_REGISTER_OR_GDS`).
/// `sas` is the source address space of `src_sel` 0 only (`src_addr_using_sas`); with `src_sel` 1 (gds) the walk refuses it as
/// `dma_data_src_sel_sas_unmodelled:1` (the name below is the same string, so `refuse_form` and the walk agree), with `src_sel` 3
/// (`src_addr_using_l2`) it is not read (counted `dma_data_sas_ignored:3`), and with `src_sel` 2 (`data`) no source says what a set `sas` does.
pub(super) const DMA_DATA_SAS_WITH_SRC_SEL_GDS: &str = "dma_data_src_sel_sas_unmodelled:1";
/// `sas` with `src_sel` 3 (`src_addr_using_l2`): the packet runs as the memory copy and this is counted (not a refusal), once per packet.
pub(in crate::gpu::native_frame) const DMA_DATA_SAS_IGNORED_WITH_SRC_SEL_L2: &str = "dma_data_sas_ignored:3";
pub(super) const DMA_DATA_SAS_WITH_SRC_SEL_DATA: &str = "dma_data_sas_with_src_sel_data";
/// A fill, or a form with an increment flag, whose byte count is not whole dwords: the dword by dword forms have no source for the tail.
pub(super) const DMA_DATA_BYTE_COUNT_NOT_DWORD_MULTIPLE: &str = "dma_data_byte_count_not_dword_multiple";
/// A register source with `saic` 0 (`saic__me_dma_data__increment`) and more than one dword: the registers after the first would be read,
/// and no source gives the register address step; only the no-increment fill (`saic` 1) and the one dword are modelled.
pub(super) const DMA_DATA_SRC_REGISTER_INCREMENT_UNMODELLED: &str = "dma_data_src_register_increment_unmodelled";
/// A `src_sel` no source defines (the field is two bits wide, so only a caller passing a wider value can reach this).
pub(super) const DMA_DATA_SRC_SEL_UNDEFINED: &str = "dma_data_src_sel_undefined";

/// PAL `ME_DMA_DATA_src_sel_enum` (gfx9_plus_merged_f32_me_pm4_packets.h): `src_sel__me_dma_data__src_addr_using_sas = 0`, `__gds = 1`,
/// `__data = 2`, `__src_addr_using_l2 = 3` (the PFP header has the same four values and names).
pub(super) const SRC_SEL_SRC_ADDR_USING_SAS: u32 = 0;
pub(super) const SRC_SEL_GDS: u32 = 1;
pub(super) const SRC_SEL_DATA: u32 = 2;
pub(super) const SRC_SEL_SRC_ADDR_USING_L2: u32 = 3;

/// The source side of one DMA_DATA packet checked against the PAL layout, once per packet (a few compares, no allocation, no per-dword
/// work): `None` for a form that is modelled, else the name it is refused with. The destination side (`dst_sel`, `das`; PAL
/// `ME_DMA_DATA_dst_sel_enum` 0 dst_addr_using_das, 1 gds, 2 dst_nowhere, 3 dst_addr_using_l2, and `das__me_dma_data__register = 1`) is
/// decided by `dma_data` before this runs. `bytes` is the packet's `byte_count`; `saic`/`daic` are the raw bits (1 is
/// `saic__me_dma_data__no_increment` / `daic__me_dma_data__no_increment`).
///
/// - `src_sel` 0, `sas` 0 (`sas__me_dma_data__memory`): a memory copy. Plain copy: any byte count. With an increment flag the count must be dwords.
/// - `src_sel` 0, `sas` 1 (`sas__me_dma_data__register`): the register file's value; whole dwords; with `saic` 0 (increment) only one dword.
/// - `src_sel` 1 (`gds`): refused (with `sas`: `dma_data_src_sel_sas_unmodelled:1`). 2 (`data`): the immediate fill, whole dwords, `sas` must be 0.
///   3 (`src_addr_using_l2`): a memory copy whatever `sas` is (`sas` is not read for this source: the form is checked as `sas` 0; the walk counts
///   `dma_data_sas_ignored:3`).
pub(super) fn refuse_form(src_sel: u32, sas: bool, bytes: u64, saic: bool, daic: bool) -> Option<&'static str> {
    let form = SourceForm { src_sel, sas, bytes, saic, daic };
    if !form.known_selector() {
        Some(DMA_DATA_SRC_SEL_UNDEFINED)
    } else if let Some(name) = form.source_space_refusal() {
        Some(name)
    } else if !form.supports_source() {
        Some(crate::gpu::native_frame::name::DMA_DATA_SRC_REGISTER_OR_GDS)
    } else if form.needs_whole_dwords() && !form.whole_dwords() {
        Some(DMA_DATA_BYTE_COUNT_NOT_DWORD_MULTIPLE)
    } else if form.register_increment() {
        Some(DMA_DATA_SRC_REGISTER_INCREMENT_UNMODELLED)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct SourceForm {
    src_sel: u32,
    sas: bool,
    bytes: u64,
    saic: bool,
    daic: bool,
}

impl SourceForm {
    fn known_selector(self) -> bool {
        self.src_sel <= SRC_SEL_SRC_ADDR_USING_L2
    }

    fn source_space_refusal(self) -> Option<&'static str> {
        match (self.src_sel, self.sas) {
            (SRC_SEL_GDS, true) => Some(DMA_DATA_SAS_WITH_SRC_SEL_GDS),
            (SRC_SEL_DATA, true) => Some(DMA_DATA_SAS_WITH_SRC_SEL_DATA),
            _ => None,
        }
    }

    fn supports_source(self) -> bool {
        self.src_sel != SRC_SEL_GDS
    }

    fn register(self) -> bool {
        self.src_sel == SRC_SEL_SRC_ADDR_USING_SAS && self.sas
    }

    fn needs_whole_dwords(self) -> bool {
        self.src_sel == SRC_SEL_DATA || self.register()
            || (matches!(self.src_sel, SRC_SEL_SRC_ADDR_USING_SAS | SRC_SEL_SRC_ADDR_USING_L2) && (self.saic || self.daic))
    }

    fn whole_dwords(self) -> bool {
        self.bytes % 4 == 0
    }

    fn register_increment(self) -> bool {
        self.register() && !self.saic && self.bytes > 4
    }
}

/// PAL PM4_ME_DMA_DATA ordinal2 and ordinal7. Each sibling reads the original
/// packet fields, including an invalid combination that stops normal decoding.
pub(in crate::gpu::native_frame) fn what_if_dma_form(
    scope: &mut crate::gpu::native_frame::issue::allwhy::what_if::Scope,
    at: crate::gpu::native_frame::compute::At,
    control: u32,
    command: u32,
) {
    use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifcomp::{Check, Domain, NativePredicate}};
    let form = SourceForm {
        src_sel: (control >> 29) & 3,
        sas: command & (1 << 26) != 0,
        bytes: u64::from(command & 0x03ff_ffff),
        saic: command & (1 << 28) != 0,
        daic: command & (1 << 29) != 0,
    };
    let dst_sel = (control >> 20) & 3;
    let das = command & (1 << 27) != 0;
    let inapplicable = if form.bytes == 0 {
        Some("empty_dma")
    } else if dst_sel == 1 || das {
        Some("dma_destination_register_or_gds")
    } else if dst_sel == 2 {
        Some("dma_destination_nowhere")
    } else {
        None
    };
    let (space, space_predicate) = NativePredicate::evaluate(|| form.source_space_refusal());
    let space_outcome = match (form.src_sel, inapplicable) {
        (SRC_SEL_GDS, _) => Outcome::Exact(space.is_none()), // Reader's early SAS check.
        (_, Some(guard)) => Outcome::NotApplicable(guard),
        (SRC_SEL_DATA, None) => Outcome::Exact(space.is_none()),
        _ => Outcome::NotApplicable("source_space_has_no_refusal"),
    };
    scope.native(at, Check::DmaSpace.rule(), 0, space_outcome, Some(u64::from(form.sas)), space, space_predicate);
    if matches!(space_outcome, Outcome::Exact(_)) {
        let (pass, predicate) = NativePredicate::evaluate(|| {
            u64::from(SourceForm { sas: false, ..form }.source_space_refusal().is_none())
                | (u64::from(SourceForm { sas: true, ..form }.source_space_refusal().is_none()) << 1)
        });
        scope.native(at, Check::DmaSpace.rule(), 1, Outcome::Finite { encodings: 2, pass_bits: pass },
            None, Some("PAL_DMA_DATA_SAS"), predicate);
    }
    let (encoding, pe) = NativePredicate::evaluate(|| form.known_selector());
    let (gds, pg) = NativePredicate::evaluate(|| form.supports_source());
    let (dwords, pd) = NativePredicate::evaluate(|| form.whole_dwords());
    let (increment, pi) = NativePredicate::evaluate(|| !form.register_increment());
    for (rule, applies, pass, value, reason, predicate, domain) in [
        (Check::DmaEncoding, true, encoding, u64::from(form.src_sel), DMA_DATA_SRC_SEL_UNDEFINED, pe,
            Outcome::Finite { encodings: 4, pass_bits: 0b1111 }),
        (Check::DmaGds, true, gds, u64::from(form.src_sel), crate::gpu::native_frame::name::DMA_DATA_SRC_REGISTER_OR_GDS, pg,
            Outcome::Finite { encodings: 4, pass_bits: 0b1101 }),
        (Check::DmaDwords, form.needs_whole_dwords(), dwords, form.bytes, DMA_DATA_BYTE_COUNT_NOT_DWORD_MULTIPLE, pd,
            Outcome::MaskEqual { mask: 3, expected: 0 }),
        (Check::DmaRegIncrement, form.register(), increment, form.bytes, DMA_DATA_SRC_REGISTER_INCREMENT_UNMODELLED, pi,
            Outcome::WifComp(Domain::DmaRegisterCount)),
    ] {
        let outcome = if let Some(guard) = inapplicable {
            Outcome::NotApplicable(guard)
        } else if !applies {
            Outcome::NotApplicable("dma_source_form")
        } else {
            Outcome::Exact(pass)
        };
        scope.native(at, rule.rule(), 0, outcome, Some(value), Some(reason), predicate);
        if matches!(outcome, Outcome::Exact(_)) {
            scope.native(at, rule.rule(), 1, domain, None, Some(reason), predicate);
        }
    }
}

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

pub(super) fn wait_compare_outcome(stale: bool, met: bool) -> super::super::issue::allwhy::what_if::Outcome {
    use super::super::issue::allwhy::what_if::Outcome;
    if stale { Outcome::Unresolved("wait_current_word_unproved") } else { Outcome::Exact(met) }
}

impl<D: super::super::issue::allwhy::ReplayDiagnostics> Reader<D> {
    /// The range ledger describes possible writers, even when a booked copy later refused.
    pub(super) fn classify_dma_timeout(&mut self, a: u64, bytes: u64, stale: bool) -> &'static str {
        use super::dma_ranges::Coverage;
        use super::super::issue::allwhy::what_if::{Outcome, Policy, wifcomp::Check};
        use crate::gpu::native_frame::name;

        if stale {
            self.observe_dma_check(Check::DmaWaitLabel, 0, Outcome::NotApplicable("wait_value_stale"), Some(a));
            return name::WAIT_WORD_CPU_REWRITTEN;
        }
        let known = self.book.known(a);
        self.observe_dma_check(Check::DmaWaitLabel, 0, Outcome::Exact(known), Some(a));
        if known {
            self.observe_dma_check(Check::DmaRangeCovers, 0, Outcome::NotApplicable("wait_label_has_writer"), Some(a));
            return name::WAIT_TIMEOUT;
        }
        let may_cover = if <D::WhatIf as Policy>::ENABLED {
            let (coverage, end, nonempty) = self.book.block_written.lock().timeout_checks(a, bytes);
            self.observe_dma_check(Check::DmaRangeOverflow, 0, Outcome::Exact(coverage != Coverage::Overflowed), Some(a));
            self.observe_dma_check(Check::DmaRangeEnd, 0, Outcome::Exact(end), Some(bytes));
            self.observe_dma_check(Check::DmaRangeNonempty, 0, Outcome::Exact(nonempty), Some(bytes));
            let outcome = match coverage {
                Coverage::Overflowed => Outcome::Unresolved("dma_history_overflowed"),
                Coverage::Wrapped => Outcome::Unresolved("dma_range_wraps"),
                _ => Outcome::Exact(coverage.may_cover()),
            };
            self.observe_dma_check(Check::DmaRangeCovers, 0, outcome, Some(a));
            coverage.may_cover()
        } else {
            self.book.block_written(a, bytes)
        };
        if may_cover { name::DMA_LABEL_BOOK_NOT_REACHED } else { name::WAIT_WORD_NO_WRITER }
    }

    /// A DMA_DATA memory copy with `saic` or `daic` behind recorded GPU work: in the stream (see the module comment). A step the
    /// stream refuses is named and the steps after it are not recorded (the live queue books the destination it could not record).
    pub(super) fn dma_copy_in_stream(&mut self, l: &Arc<dyn LiveCp>, dst: u64, src: u64, bytes: u64, saic: bool, daic: bool) {
        let steps = match plan_copy(dst, src, bytes, saic, daic) {
            Ok(s) => s,
            Err(n) => {
                self.note_skip(n);
                return;
            }
        };
        for (d, s, n) in steps {
            if let Err(why) = l.copy(d, s, n) {
                self.note_skip(why);
                return;
            }
        }
    }

    /// A DMA_DATA fill of `dwords` dwords with a value the CPU holds (a register's) behind recorded GPU work: one device fill.
    pub(super) fn dma_fill_in_stream(&mut self, l: &Arc<dyn LiveCp>, dst: u64, value: u32, dwords: u64) {
        if let Err(why) = l.fill(dst, value, dwords * 4) {
            self.note_skip(why);
        }
    }
}
