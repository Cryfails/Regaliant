//! cmdscan (test side, CPU only): what the saved command streams and descriptors contain.
//!
//! No game, no Vulkan, no replay, no shader store. Run by `scripts/coverage/run-cmdscan.sh` as the ignored test
//! `cmdscan_run`, once per (save, frame); `scripts/coverage/merge-cmdscan.py` adds the runs up and decodes the register and
//! descriptor words into fields with the saved Mesa register databases (read as data). This file is compiled in test builds only
//! (`#[cfg(test)] mod cmdscan` in `mod.rs`); nothing of it is in the shipping binary and no shipping code was changed for it.
//!
//! One run of one frame does two walks.
//!
//! 1. The packet scan: every record of the frame's `cmd-<i>.nftrace` (the command buffers and indirect buffers as the
//!    title wrote them; the loader's old-writer wait conversion is NOT applied) is read packet by packet with the reader's own
//!    header rules (`reader.rs` `walk`): type 2 one dword, type 0 skipped by its count, type 1 ends the buffer, type 3 by
//!    count, a header-only NOP (count 0x3FFF), a chained indirect buffer ends the record's walk. For each type 3 packet the
//!    header bits, the payload length and every field of the packet layouts (PAL `gfx9_plus_merged_f32_*_pm4_packets.h`,
//!    quoted per row in `FIELDS`) are counted by value; every SET_*_REG write is counted by register and value; every
//!    WRITE_DATA, COPY_DATA, DMA_DATA and WAIT_REG_MEM that names a register by address is counted by register space.
//!    This walk reads no memory: a packet inside a buffer that a COND_EXEC would skip, or past a REWIND, is counted as written.
//! 2. The state walk: the native reader walks the frame (the census's walk, `census.rs`) over the frame's blocks mapped into
//!    this process, and at every draw and dispatch the register file in force is credited (every register, by value: what SET,
//!    LOAD, the seed and the clear-state defaults left there) and the native stage decode resolves the stages' descriptors
//!    (`stagedecode.rs`, the same code the replay runs): each T#, V# and S# the program reads is counted by its raw words. What
//!    the stage decode cannot resolve on the CPU is counted by name. A resolved descriptor of all zero words is counted apart
//!    (`stage_decode` places an all-zero one for a descriptor a shader of the frame wrote, and a real all-zero descriptor is
//!    the same words: the two cannot be told apart on the CPU).
//!
//! Output of one run (`DS_CMDSCAN_OUT`): tab separated lines, first field the tag:
//! `P op field value count` packet fields, `W space byte_address value count` register writes by SET packets,
//! `WO space byte_address count` writes past the value cap, `A kind space byte_address count` registers named by address in
//! WRITE_DATA/COPY_DATA/DMA_DATA/WAIT_REG_MEM, `I space byte_address value draws dispatches` value in force at commands,
//! `D stage kind flags words count` descriptors read, `N stage reason count` what could not be read, `R kind value count` joint
//! target facts, `T/S` the three named rows, `X key value` counters.
//!
//! Cost: nothing here is in a frame path. The state walk adds one memcmp of the register files per command to the census's
//! work; the packet scan is one pass over the saved words.

use super::census::{self, MirrorHost, UNSET, VersionedBlocks, clean_copy, map_frame, refusal_text};
use super::effects::{Host, LabelBook};
use super::file_host::{FileHost, Save};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::regs::{CTX_BASE, CTX_DWORDS, SH_BASE, SH_DWORDS, UC_BASE, UC_DWORDS};
use super::stagedecode::{self, NativeStages};
use super::trace;
use crate::gpu::desc::Resolved;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

/// Distinct values kept per (packet, field) and per register; later new values are counted as "other".
const DISTINCT_CAP: u32 = 4096;
const OTHER: u64 = u64::MAX;
/// Pseudo opcode of the header fields (a header is not a packet of one opcode).
const HDR: u32 = 0x1000;

/// One packet field: (opcode, name, payload dword, low bit, high bit). Layouts: PAL `PM4_ME_*` / `PM4_PFP_*` / `PM4_MEC_*` structs of
/// `gfx9_plus_merged_f32_{me,pfp,mec}_pm4_packets.h` (ordinal N of PAL is payload dword N - 2), the title's own command library for
/// the loads, the indirect draw layouts as `draw.rs` `plan_indirect` reads them. `dw` counts payload dwords from 0.
const FIELDS: &[(u32, &str, usize, u32, u32)] = &[
    // SET_BASE: base_index[3:0] of the first payload dword.
    (op::SET_BASE, "base_index", 0, 0, 3),
    (op::CLEAR_STATE, "cmd", 0, 0, 3),
    (op::CONTEXT_CONTROL, "dw1", 0, 0, 31),
    (op::CONTEXT_CONTROL, "dw2", 1, 0, 31),
    // ACQUIRE_MEM (PAL ME ordinals 2..8).
    (op::ACQUIRE_MEM, "coher_cntl", 0, 0, 30),
    (op::ACQUIRE_MEM, "engine_sel", 0, 31, 31),
    (op::ACQUIRE_MEM, "coher_size", 1, 0, 31),
    (op::ACQUIRE_MEM, "coher_size_hi", 2, 0, 7),
    (op::ACQUIRE_MEM, "coher_base_lo", 3, 0, 31),
    (op::ACQUIRE_MEM, "coher_base_hi", 4, 0, 23),
    (op::ACQUIRE_MEM, "poll_interval", 5, 0, 15),
    (op::ACQUIRE_MEM, "gcr_cntl", 6, 0, 18),
    // SET_PREDICATION control dword (the others are special: `predication_extra`).
    (op::SET_PREDICATION, "pred_bool", 0, 8, 8),
    (op::SET_PREDICATION, "hint", 0, 12, 12),
    (op::SET_PREDICATION, "pred_op", 0, 16, 18),
    (op::SET_PREDICATION, "continue_bit", 0, 31, 31),
    // COND_EXEC (this title's layout: exec_count in dword 3, reader.rs).
    (op::COND_EXEC, "exec_count", 3, 0, 13),
    (op::COND_EXEC, "cache_policy", 3, 25, 26),
    // INDIRECT_BUFFER control dword.
    (op::INDIRECT_BUFFER, "ib_size", 2, 0, 19),
    (op::INDIRECT_BUFFER, "chain", 2, 20, 20),
    (op::INDIRECT_BUFFER, "pre_ena", 2, 21, 21),
    (op::INDIRECT_BUFFER, "vmid", 2, 24, 27),
    (op::INDIRECT_BUFFER, "cache_policy", 2, 28, 29),
    (op::INDIRECT_BUFFER, "pre_resume", 2, 30, 30),
    (op::REWIND, "valid", 0, 31, 31),
    // WRITE_DATA control dword.
    (op::WRITE_DATA, "dst_sel", 0, 8, 11),
    (op::WRITE_DATA, "addr_incr", 0, 16, 16),
    (op::WRITE_DATA, "wr_confirm", 0, 20, 20),
    (op::WRITE_DATA, "cache_policy", 0, 25, 26),
    (op::WRITE_DATA, "engine_sel", 0, 30, 31),
    // COPY_DATA control dword.
    (op::COPY_DATA, "src_sel", 0, 0, 3),
    (op::COPY_DATA, "dst_sel", 0, 8, 11),
    (op::COPY_DATA, "src_cache_policy", 0, 13, 14),
    (op::COPY_DATA, "count_sel", 0, 16, 16),
    (op::COPY_DATA, "wr_confirm", 0, 20, 20),
    (op::COPY_DATA, "dst_cache_policy", 0, 25, 26),
    (op::COPY_DATA, "pq_exe_status", 0, 29, 29),
    (op::COPY_DATA, "engine_sel", 0, 30, 31),
    // DMA_DATA control dword and command dword (payload dword 5).
    (op::DMA_DATA, "engine_sel", 0, 0, 0),
    (op::DMA_DATA, "src_indirect", 0, 1, 1),
    (op::DMA_DATA, "dst_indirect", 0, 2, 2),
    (op::DMA_DATA, "src_cache_policy", 0, 13, 14),
    (op::DMA_DATA, "dst_sel", 0, 20, 21),
    (op::DMA_DATA, "dst_cache_policy", 0, 25, 26),
    (op::DMA_DATA, "src_sel", 0, 29, 30),
    (op::DMA_DATA, "cp_sync", 0, 31, 31),
    (op::DMA_DATA, "byte_count", 5, 0, 25),
    (op::DMA_DATA, "sas", 5, 26, 26),
    (op::DMA_DATA, "das", 5, 27, 27),
    (op::DMA_DATA, "saic", 5, 28, 28),
    (op::DMA_DATA, "daic", 5, 29, 29),
    (op::DMA_DATA, "raw_wait", 5, 30, 30),
    (op::DMA_DATA, "dis_wc", 5, 31, 31),
    // RELEASE_MEM (PAL ME ordinals 2 and 3; gfx10 view of ordinal 2).
    (op::RELEASE_MEM, "event_type", 0, 0, 5),
    (op::RELEASE_MEM, "wait_dma", 0, 7, 7),
    (op::RELEASE_MEM, "event_index", 0, 8, 11),
    (op::RELEASE_MEM, "gcr_cntl", 0, 12, 23),
    (op::RELEASE_MEM, "cache_policy", 0, 25, 26),
    (op::RELEASE_MEM, "execute", 0, 28, 28),
    (op::RELEASE_MEM, "dst_sel", 1, 16, 17),
    (op::RELEASE_MEM, "mes_intr_pipe", 1, 20, 21),
    (op::RELEASE_MEM, "mes_action_id", 1, 22, 23),
    (op::RELEASE_MEM, "int_sel", 1, 24, 26),
    (op::RELEASE_MEM, "data_sel", 1, 29, 31),
    // WAIT_REG_MEM and WAIT_REG_MEM64 control dword; poll interval of the 32-bit form.
    (op::WAIT_REG_MEM, "function", 0, 0, 2),
    (op::WAIT_REG_MEM, "mem_space", 0, 4, 5),
    (op::WAIT_REG_MEM, "operation", 0, 6, 7),
    (op::WAIT_REG_MEM, "engine_sel", 0, 8, 9),
    (op::WAIT_REG_MEM, "cache_policy", 0, 25, 26),
    (op::WAIT_REG_MEM, "poll_interval", 5, 0, 15),
    (op::WAIT_REG_MEM64, "function", 0, 0, 2),
    (op::WAIT_REG_MEM64, "mem_space", 0, 4, 5),
    (op::WAIT_REG_MEM64, "operation", 0, 6, 7),
    (op::WAIT_REG_MEM64, "engine_sel", 0, 8, 9),
    (op::WAIT_REG_MEM64, "cache_policy", 0, 25, 26),
    // EVENT_WRITE.
    (op::EVENT_WRITE, "event_type", 0, 0, 5),
    (op::EVENT_WRITE, "event_index", 0, 8, 11),
    // Register packets: reg_offset and the index forms' index (SET_*_REG_INDEX bits 31:28; SET_SH_REG_OFFSET bits 31:30).
    (op::SET_CONTEXT_REG, "reg_offset", 0, 0, 15),
    (op::SET_CONTEXT_REG_INDEX, "reg_offset", 0, 0, 15),
    (op::SET_CONTEXT_REG_INDEX, "index", 0, 28, 31),
    (op::SET_SH_REG, "reg_offset", 0, 0, 15),
    (op::SET_SH_REG, "vmid_shift", 0, 23, 27),
    (op::SET_SH_REG_INDEX, "reg_offset", 0, 0, 15),
    (op::SET_SH_REG_INDEX, "index", 0, 28, 31),
    (op::SET_UCONFIG_REG, "reg_offset", 0, 0, 15),
    (op::SET_UCONFIG_REG_INDEX, "reg_offset", 0, 0, 15),
    (op::SET_UCONFIG_REG_INDEX, "index", 0, 28, 31),
    (op::SET_CONFIG_REG, "reg_offset", 0, 0, 15),
    (op::SET_SH_REG_OFFSET, "index", 0, 30, 31),
    // The loads (this title's layout: address, address high, count; PAL's index and data_format sit in the same dwords).
    (op::LOAD_UCONFIG_REG, "dw1_index", 0, 0, 1),
    (op::LOAD_UCONFIG_REG, "dw3_data_format", 2, 31, 31),
    (op::LOAD_SH_REG_INDEX, "dw1_index", 0, 0, 1),
    (op::LOAD_SH_REG_INDEX, "dw3_data_format", 2, 31, 31),
    (op::LOAD_CONTEXT_REG_INDEX, "dw1_index", 0, 0, 1),
    (op::LOAD_CONTEXT_REG_INDEX, "dw3_data_format", 2, 31, 31),
    // Dispatch: dimensions and the initiator (PAL ordinals; direct: x y z initiator, indirect: offset initiator).
    (op::DISPATCH_DIRECT, "dim_x", 0, 0, 31),
    (op::DISPATCH_DIRECT, "dim_y", 1, 0, 31),
    (op::DISPATCH_DIRECT, "dim_z", 2, 0, 31),
    // Draws: counts and offsets that are not addresses.
    (op::DRAW_INDEX_2, "max_size", 0, 0, 31),
    (op::DRAW_INDEX_OFFSET_2, "max_size", 0, 0, 31),
    (op::DRAW_INDEX_OFFSET_2, "index_offset", 1, 0, 31),
    (op::DRAW_INDIRECT, "base_vtx_loc", 1, 0, 15),
    (op::DRAW_INDIRECT, "start_index_loc", 1, 16, 31),
    (op::DRAW_INDIRECT, "start_inst_loc", 2, 0, 15),
    (op::DRAW_INDIRECT, "start_index_enable", 2, 28, 28),
    (op::DRAW_INDEX_INDIRECT, "base_vtx_loc", 1, 0, 15),
    (op::DRAW_INDEX_INDIRECT, "start_index_loc", 1, 16, 31),
    (op::DRAW_INDEX_INDIRECT, "start_inst_loc", 2, 0, 15),
    (op::DRAW_INDEX_INDIRECT, "start_index_enable", 2, 28, 28),
    (op::DRAW_INDIRECT_MULTI, "base_vtx_loc", 1, 0, 15),
    (op::DRAW_INDIRECT_MULTI, "start_inst_loc", 2, 0, 15),
    (op::DRAW_INDIRECT_MULTI, "draw_index_loc", 3, 0, 15),
    (op::DRAW_INDIRECT_MULTI, "use_vgprs", 3, 27, 27),
    (op::DRAW_INDIRECT_MULTI, "start_indx_enable", 3, 28, 28),
    (op::DRAW_INDIRECT_MULTI, "thread_trace_marker_enable", 3, 29, 29),
    (op::DRAW_INDIRECT_MULTI, "count_indirect_enable", 3, 30, 30),
    (op::DRAW_INDIRECT_MULTI, "draw_index_enable", 3, 31, 31),
    (op::DRAW_INDEX_INDIRECT_MULTI, "base_vtx_loc", 1, 0, 15),
    (op::DRAW_INDEX_INDIRECT_MULTI, "start_inst_loc", 2, 0, 15),
    (op::DRAW_INDEX_INDIRECT_MULTI, "draw_index_loc", 3, 0, 15),
    (op::DRAW_INDEX_INDIRECT_MULTI, "use_vgprs", 3, 27, 27),
    (op::DRAW_INDEX_INDIRECT_MULTI, "start_indx_enable", 3, 28, 28),
    (op::DRAW_INDEX_INDIRECT_MULTI, "thread_trace_marker_enable", 3, 29, 29),
    (op::DRAW_INDEX_INDIRECT_MULTI, "count_indirect_enable", 3, 30, 30),
    (op::DRAW_INDEX_INDIRECT_MULTI, "draw_index_enable", 3, 31, 31),
    (op::DRAW_INDEX_MULTI_AUTO, "prim_count", 0, 0, 31),
];

/// The packet names the project's command library knows; the others are printed by number.
fn opcode_name(o: u32) -> &'static str {
    match o {
        op::NOP => "NOP",
        op::SET_BASE => "SET_BASE",
        op::CLEAR_STATE => "CLEAR_STATE",
        op::INDEX_BUFFER_SIZE => "INDEX_BUFFER_SIZE",
        op::DISPATCH_DIRECT => "DISPATCH_DIRECT",
        op::DISPATCH_INDIRECT => "DISPATCH_INDIRECT",
        op::SET_PREDICATION => "SET_PREDICATION",
        op::COND_EXEC => "COND_EXEC",
        op::DRAW_INDIRECT => "DRAW_INDIRECT",
        op::DRAW_INDEX_INDIRECT => "DRAW_INDEX_INDIRECT",
        op::INDEX_BASE => "INDEX_BASE",
        op::DRAW_INDEX_2 => "DRAW_INDEX_2",
        op::CONTEXT_CONTROL => "CONTEXT_CONTROL",
        op::INDEX_TYPE => "INDEX_TYPE",
        op::DRAW_INDIRECT_MULTI => "DRAW_INDIRECT_MULTI",
        op::DRAW_INDEX_AUTO => "DRAW_INDEX_AUTO",
        op::NUM_INSTANCES => "NUM_INSTANCES",
        op::DRAW_INDEX_MULTI_AUTO => "DRAW_INDEX_MULTI_AUTO",
        op::DRAW_INDEX_OFFSET_2 => "DRAW_INDEX_OFFSET_2",
        op::WRITE_DATA => "WRITE_DATA",
        op::DRAW_INDEX_INDIRECT_MULTI => "DRAW_INDEX_INDIRECT_MULTI",
        op::WAIT_REG_MEM => "WAIT_REG_MEM",
        op::INDIRECT_BUFFER => "INDIRECT_BUFFER",
        op::COPY_DATA => "COPY_DATA",
        op::PFP_SYNC_ME => "PFP_SYNC_ME",
        op::COND_WRITE => "COND_WRITE",
        op::EVENT_WRITE => "EVENT_WRITE",
        op::RELEASE_MEM => "RELEASE_MEM",
        op::DMA_DATA => "DMA_DATA",
        op::ACQUIRE_MEM => "ACQUIRE_MEM",
        op::REWIND => "REWIND",
        op::LOAD_UCONFIG_REG => "LOAD_UCONFIG_REG",
        op::LOAD_SH_REG => "LOAD_SH_REG",
        op::LOAD_CONTEXT_REG => "LOAD_CONTEXT_REG",
        op::LOAD_SH_REG_INDEX => "LOAD_SH_REG_INDEX",
        op::SET_CONFIG_REG => "SET_CONFIG_REG",
        op::SET_CONTEXT_REG => "SET_CONTEXT_REG",
        op::SET_CONTEXT_REG_INDEX => "SET_CONTEXT_REG_INDEX",
        op::SET_SH_REG => "SET_SH_REG",
        op::SET_SH_REG_OFFSET => "SET_SH_REG_OFFSET",
        op::SET_UCONFIG_REG => "SET_UCONFIG_REG",
        op::SET_UCONFIG_REG_INDEX => "SET_UCONFIG_REG_INDEX",
        op::WAIT_REG_MEM64 => "WAIT_REG_MEM64",
        op::SET_SH_REG_INDEX => "SET_SH_REG_INDEX",
        op::LOAD_CONTEXT_REG_INDEX => "LOAD_CONTEXT_REG_INDEX",
        HDR => "HEADER",
        _ => "",
    }
}

/// Register space of a byte address as `Regs::write_by_addr` takes it: (space 0 context, 1 SH, 2 uconfig; byte address; dword-offset
/// form), None for an address no space holds.
pub(super) fn reg_space(a: u32) -> Option<(u8, u32, bool)> {
    match a {
        0x28000..=0x2FFFF => Some((0, a, false)),
        0xB000..=0xBFFF => Some((1, a, false)),
        0x30000..=0x3FFFF => Some((2, a, false)),
        1..=0xFFFF => reg_space(a * 4).map(|(s, b, _)| (s, b, true)),
        _ => None,
    }
}

fn space_base(space: u8) -> u32 {
    [CTX_BASE, SH_BASE, UC_BASE][space as usize]
}

#[derive(Default)]
struct RegStat {
    values: HashMap<u32, u64>,
    overflow: u64,
}

#[derive(Default)]
pub(super) struct PacketScan {
    fields: HashMap<(u32, &'static str, u64), u64>,
    distinct: HashMap<(u32, &'static str), u32>,
    regs: BTreeMap<(u8, u32), RegStat>,
    /// Register writes made through LOAD_*_REG pair tables (`Reader::load_pairs`): (space, byte address) -> values. Read from the
    /// frame-start memory of `host` when one is set (`scan_frame`); the SET writes above stay apart.
    pairs: BTreeMap<(u8, u32), RegStat>,
    /// Pair tables read (`pair_tables`), not mapped (`pair_unmapped`), on a page the CPU rewrote in this frame (`pair_stale`, not credited).
    pair_tables: u64,
    pair_unmapped: u64,
    pair_stale: u64,
    /// Tables with an entry outside the register file of their space (`Regs::set` drops such an entry): not credited at all, whole table.
    pair_outside: u64,
    pair_outside_entries: u64,
    host: Option<Arc<dyn Host>>,
    by_addr: BTreeMap<(&'static str, u8, u32), u64>,
    bad_class: BTreeMap<&'static str, u64>,
    pub(super) packets: u64,
    pub(super) records: u64,
    pub(super) words: u64,
    pub(super) cut: u64,
    pub(super) after_chain_words: u64,
}

/// `bits` of `w`.
fn bits(w: u32, lo: u32, hi: u32) -> u32 {
    let width = hi - lo + 1;
    let v = w >> lo;
    if width >= 32 { v } else { v & ((1u32 << width) - 1) }
}

impl PacketScan {
    fn rec(&mut self, op: u32, field: &'static str, v: u64) {
        if let Some(c) = self.fields.get_mut(&(op, field, v)) {
            *c += 1;
            return;
        }
        let d = self.distinct.entry((op, field)).or_insert(0);
        if *d >= DISTINCT_CAP {
            *self.fields.entry((op, field, OTHER)).or_insert(0) += 1;
            return;
        }
        *d += 1;
        self.fields.insert((op, field, v), 1);
    }

    fn reg_write(&mut self, space: u8, index: u32, value: u32) {
        let st = self.regs.entry((space, index)).or_default();
        if let Some(c) = st.values.get_mut(&value) {
            *c += 1;
        } else if st.values.len() as u32 >= DISTINCT_CAP {
            st.overflow += 1;
        } else {
            st.values.insert(value, 1);
        }
    }

    /// The {register dword offset, value} pairs of a table, as `Reader::load_pairs` reads them: the offset is its low 16 bits and the
    /// register is that dword of the space. A table with an entry outside the register file of its space (the reader drops such an entry)
    /// is not a table this scan can tell from other memory, so none of its entries is credited; it is counted apart.
    fn record_pairs(&mut self, space: u8, n: u32, rd: &dyn Fn(u64) -> u32) {
        let base = space_base(space);
        let file = [CTX_DWORDS, SH_DWORDS, UC_DWORDS][space as usize] as u32;
        let pairs: Vec<(u32, u32)> = (0..u64::from(n)).map(|i| (rd(8 * i) & 0xFFFF, rd(8 * i + 4))).collect();
        let outside = pairs.iter().filter(|(o, _)| *o >= file).count() as u64;
        if outside > 0 {
            self.pair_outside += 1;
            self.pair_outside_entries += outside;
            return;
        }
        self.pair_tables += 1;
        for (o, v) in pairs {
            let st = self.pairs.entry((space, base + 4 * o)).or_default();
            if let Some(c) = st.values.get_mut(&v) {
                *c += 1;
            } else if st.values.len() as u32 >= DISTINCT_CAP {
                st.overflow += 1;
            } else {
                st.values.insert(v, 1);
            }
        }
    }

    /// A LOAD_*_REG pair table: counted when this scan has a host to read it from. A table the reader would refuse (not mapped) is
    /// counted apart; one on a page the CPU rewrote in this frame is read from the frame-start bytes by the state walk too, but its
    /// pairs are not credited here (the bytes may be an earlier version).
    fn pair_table(&mut self, space: u8, a: u64, n: u32) {
        let Some(host) = self.host.clone() else { return };
        if n == 0 {
            return;
        }
        let bytes = 8 * u64::from(n);
        if !host.mapped(a, bytes) {
            self.pair_unmapped += 1;
            return;
        }
        if host.frame_start_stale(a, bytes) {
            self.pair_stale += 1;
            return;
        }
        self.record_pairs(space, n, &|o| host.rd32(a + o));
    }

    fn by_addr_note(&mut self, kind: &'static str, a: u32) {
        match reg_space(a) {
            Some((s, b, dword_form)) => {
                *self.by_addr.entry((kind, s, b)).or_insert(0) += 1;
                if dword_form {
                    *self.by_addr.entry(("dword_form", s, b)).or_insert(0) += 1;
                }
            }
            None => *self.bad_class.entry(kind).or_insert(0) += 1,
        }
    }

    /// One buffer's words, packet by packet as `Reader::walk` reads them.
    pub(super) fn scan_buffer(&mut self, w: &[u32]) {
        self.records += 1;
        self.words += w.len() as u64;
        let mut i = 0usize;
        while i < w.len() {
            let h = w[i];
            self.rec(HDR, "type", u64::from(h >> 30));
            match h >> 30 {
                2 => {
                    i += 1;
                    continue;
                }
                0 => {
                    // A base register and (count + 1) values.
                    let n = ((h >> 16) & 0x3FFF) as usize + 1;
                    self.rec(HDR, "type0_count", n as u64);
                    i += n + 1;
                    continue;
                }
                3 => {}
                _ => break,
            }
            let count = (h >> 16) & 0x3FFF;
            let opcode = (h >> 8) & 0xFF;
            self.rec(HDR, "opcode", u64::from(opcode));
            self.rec(HDR, "predicate", u64::from(h & 1));
            self.rec(HDR, "shaderType", u64::from((h >> 1) & 1));
            self.rec(HDR, "resetFilterCam", u64::from((h >> 2) & 1));
            self.rec(HDR, "reserved_7_3", u64::from((h >> 3) & 0x1F));
            if count == 0x3FFF {
                self.rec(HDR, "count_header_only_nop", 1);
                i += 1;
                continue;
            }
            let n = count as usize + 1;
            let end = (i + 1 + n).min(w.len());
            if i + 1 + n > w.len() {
                self.cut += 1;
            }
            let payload = &w[i + 1..end];
            self.packets += 1;
            self.packet(opcode, h, payload);
            if opcode == op::INDIRECT_BUFFER && payload.len() >= 3 && payload[2] & (1 << 20) != 0 {
                // A chained buffer ends this buffer's walk: what the record holds after it is not read.
                self.after_chain_words += (w.len() - end) as u64;
                break;
            }
            i += n + 1;
        }
    }

    fn packet(&mut self, opcode: u32, h: u32, p: &[u32]) {
        self.rec(opcode, "packet", 0);
        self.rec(opcode, "payload_dwords", p.len() as u64);
        let g = |i: usize| p.get(i).copied();
        for &(o, name, dw, lo, hi) in FIELDS {
            if o == opcode {
                if let Some(w) = g(dw) {
                    self.rec(opcode, name, u64::from(bits(w, lo, hi)));
                }
            }
        }
        match opcode {
            op::NOP => {
                if g(0) == Some(DS_MAGIC) {
                    if let Some(operation) = g(1) {
                        self.rec(op::NOP, "private_op", u64::from(operation));
                        if let Some(a) = g(2) {
                            match operation {
                                11 => self.rec(op::NOP, "acb_reset_op", u64::from(a)),
                                12 => self.rec(op::NOP, "context_state_op", u64::from(a)),
                                8 => self.rec(op::NOP, "branch_mode_func", u64::from(a)),
                                10 => self.rec(op::NOP, "lod_stats_dw1", 0),
                                _ => {}
                            }
                        }
                    }
                } else {
                    self.rec(op::NOP, "plain_nop", 0);
                }
            }
            op::SET_BASE => {
                if let Some(w) = g(0) {
                    // base_index with the packet's shader type (bit 1 of the header): the pair the reader decodes.
                    self.rec(opcode, "base_index_shader", u64::from(w & 0xF) | u64::from((h >> 1) & 1) << 4);
                }
            }
            op::SET_PREDICATION => {
                if let Some(w) = g(0) {
                    const FIELDS_MASK: u32 = 7 << 16 | 1 << 12 | 1 << 8 | 1 << 31;
                    self.rec(opcode, "control_outside_fields", u64::from(w & !FIELDS_MASK != 0));
                    self.rec(opcode, "address_missing", u64::from(p.len() < 3));
                    if let Some(a) = g(1) {
                        self.rec(opcode, "address_low4_set", u64::from(a & 0xF != 0));
                    }
                }
            }
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_INDEX | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => {
                let space = match opcode {
                    op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => 0u8,
                    op::SET_SH_REG | op::SET_SH_REG_INDEX => 1,
                    _ => 2,
                };
                if let Some(first) = g(0) {
                    let first = first & 0xFFFF;
                    let base = space_base(space);
                    // The reader drops a write past its register file (`Regs::set`); the byte address is counted as it was named.
                    for (k, &v) in p[1..].iter().enumerate() {
                        self.reg_write(space, base + 4 * (first + k as u32), v);
                    }
                    self.rec(opcode, "values", (p.len() - 1) as u64);
                }
            }
            op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX | op::LOAD_UCONFIG_REG => {
                let space = match opcode {
                    op::LOAD_CONTEXT_REG_INDEX => 0u8,
                    op::LOAD_SH_REG_INDEX => 1,
                    _ => 2,
                };
                if let (Some(lo), Some(hi), Some(n)) = (g(0), g(1), g(2)) {
                    self.pair_table(space, super::effects::addr64(lo, hi), n);
                }
            }
            op::WRITE_DATA => {
                if let Some(c) = g(0) {
                    if (c >> 8) & 0xF == 0 {
                        // Register destination (the reader writes `write_by_addr(address + 4 i)`).
                        if let Some(a) = g(1) {
                            self.by_addr_note("write_data_dst", a);
                            let no_incr = (c >> 16) & 1 != 0;
                            for (k, &v) in p.iter().skip(3).enumerate() {
                                let r = a.wrapping_add(if no_incr { 0 } else { 4 * k as u32 });
                                if let Some((s, b, _)) = reg_space(r) {
                                    self.reg_write_via(s, b, v);
                                }
                            }
                        }
                    }
                }
            }
            op::COPY_DATA => {
                if let Some(c) = g(0) {
                    if c & 0xF == 0 {
                        if let Some(a) = g(1) {
                            self.by_addr_note("copy_data_src", a);
                        }
                    }
                    if (c >> 8) & 0xF == 0 {
                        if let Some(a) = g(3) {
                            self.by_addr_note("copy_data_dst", a);
                        }
                    }
                }
            }
            op::DMA_DATA => {
                if let (Some(c), Some(cmd)) = (g(0), g(5)) {
                    let (src_sel, sas, dst_sel, das) = ((c >> 29) & 3, (cmd >> 26) & 1, (c >> 20) & 3, (cmd >> 27) & 1);
                    self.rec(opcode, "src_sel_sas", u64::from(src_sel << 1 | sas));
                    self.rec(opcode, "dst_sel_das", u64::from(dst_sel << 1 | das));
                    if sas == 1 {
                        if let Some(a) = g(1) {
                            self.by_addr_note("dma_data_src", a);
                        }
                    }
                    if das == 1 {
                        if let Some(a) = g(3) {
                            self.by_addr_note("dma_data_dst", a);
                        }
                    }
                }
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
                if let Some(c) = g(0) {
                    if (c >> 4) & 3 == 0 {
                        if let Some(a) = g(1) {
                            self.by_addr_note("wait_reg_mem_reg", a);
                        }
                    }
                }
            }
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => {
                // Direct: [x, y, z, initiator]; indirect on a compute queue: [address lo, address hi, initiator]; on the graphics ring: [offset, initiator]
                // (`reader.rs` `cs_dispatch`). The compute form was read at index 1 (the address's high half) until 12-10.
                let at = if opcode == op::DISPATCH_DIRECT { 3 } else if p.len() >= 3 { 2 } else { 1 };
                match g(at) {
                    Some(init) => {
                        for b in 0..32u32 {
                            self.rec(opcode, BIT_NAMES[b as usize], u64::from((init >> b) & 1));
                        }
                        self.rec(opcode, "dispatch_initiator", u64::from(init));
                    }
                    None => self.rec(opcode, "dispatch_initiator_missing", 1),
                }
            }
            op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_MULTI_AUTO | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => {
                // The draw_initiator dword: PAL ordinal "draw_initiator"; its position as `draw.rs` reads each form.
                let at = match opcode {
                    op::DRAW_INDEX_2 => 4,
                    op::DRAW_INDEX_OFFSET_2 => 3,
                    op::DRAW_INDEX_AUTO => 1,
                    op::DRAW_INDEX_MULTI_AUTO => 1,
                    op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => 3,
                    _ => 8,
                };
                match g(at) {
                    Some(init) => {
                        self.rec(opcode, "draw_initiator", u64::from(init));
                        self.rec(opcode, "SOURCE_SELECT", u64::from(bits(init, 0, 1)));
                        self.rec(opcode, "MAJOR_MODE", u64::from(bits(init, 2, 3)));
                        self.rec(opcode, "SPRITE_EN_R6XX", u64::from(bits(init, 4, 4)));
                        self.rec(opcode, "NOT_EOP", u64::from(bits(init, 5, 5)));
                        self.rec(opcode, "USE_OPAQUE", u64::from(bits(init, 6, 6)));
                        self.rec(opcode, "REG_RT_INDEX", u64::from(bits(init, 29, 31)));
                    }
                    None => self.rec(opcode, "draw_initiator_missing", 1),
                }
                if opcode == op::DRAW_INDEX_2 || opcode == op::DRAW_INDEX_AUTO {
                    // The vertex or index count is data; its presence is counted by the packet row.
                }
            }
            _ => {}
        }
    }

    /// A register value written through WRITE_DATA (its value is known): counted as a write of that register.
    fn reg_write_via(&mut self, space: u8, byte_addr: u32, value: u32) {
        self.reg_write(space, byte_addr, value);
        *self.by_addr.entry(("write_data_value", space, byte_addr)).or_insert(0) += 1;
    }
}

const BIT_NAMES: [&str; 32] = [
    "initiator_bit0", "initiator_bit1", "initiator_bit2", "initiator_bit3", "initiator_bit4", "initiator_bit5", "initiator_bit6", "initiator_bit7",
    "initiator_bit8", "initiator_bit9", "initiator_bit10", "initiator_bit11", "initiator_bit12", "initiator_bit13", "initiator_bit14", "initiator_bit15",
    "initiator_bit16", "initiator_bit17", "initiator_bit18", "initiator_bit19", "initiator_bit20", "initiator_bit21", "initiator_bit22", "initiator_bit23",
    "initiator_bit24", "initiator_bit25", "initiator_bit26", "initiator_bit27", "initiator_bit28", "initiator_bit29", "initiator_bit30", "initiator_bit31",
];

// ---------------------------------------------------------------------------------------------
// The state walk: registers in force and descriptors at each draw and dispatch
// ---------------------------------------------------------------------------------------------

/// The registers in force at the commands of one queue, credited by value without a pass over the file per command: a register's
/// value is credited when it changes (the commands since it was set) and at the end.
struct Track {
    prev: [Vec<u32>; 3],
    since: [Vec<(u64, u64)>; 3],
    draws: u64,
    disps: u64,
    /// The context registers' origin (`Regs::wstat`) at the previous command and the draw count since which it has held.
    wprev: Vec<u8>,
    wsince: Vec<u64>,
}

impl Track {
    fn new(regs: &super::regs::Regs) -> Track {
        let prev = [regs.ctx.clone(), regs.sh.clone(), regs.uc.clone()];
        let since = [vec![(0, 0); regs.ctx.len()], vec![(0, 0); regs.sh.len()], vec![(0, 0); regs.uc.len()]];
        Track { prev, since, draws: 0, disps: 0, wprev: regs.wstat.clone(), wsince: vec![0; regs.wstat.len()] }
    }
}

#[derive(Default)]
struct ThreeS {
    uses: u64,
    cmds: u64,
    distinct: HashSet<[u32; 4]>,
}

#[derive(Default)]
pub(super) struct StateScan {
    /// (space, byte address, value) -> (draws, dispatches).
    inforce: BTreeMap<(u8, u32, u32), (u64, u64)>,
    inforce_overflow: BTreeMap<(u8, u32), (u64, u64)>,
    inforce_distinct: HashMap<(u8, u32), u32>,
    /// (stage, kind, flags, words) -> uses.
    desc: BTreeMap<(&'static str, &'static str, String, Vec<u32>), u64>,
    not_read: BTreeMap<(&'static str, String), u64>,
    /// (kind, value) -> count: joint target facts.
    rt: BTreeMap<(&'static str, String), u64>,
    commands: [u64; 2],
    t_total: u64,
    t_rl0_uses: u64,
    t_rl0_cmds: u64,
    t_rl0_distinct: HashSet<[u32; 8]>,
    s_total: u64,
    s_aniso: BTreeMap<u32, ThreeS>,
    s_trunc: BTreeMap<u32, ThreeS>,
    stage_programs: HashSet<(&'static str, u64)>,
}

struct Walk {
    stages: NativeStages,
    st: StateScan,
    tracks: HashMap<u32, Track>,
    headers: HashSet<u64>,
    /// Per context register: draws that saw it as (clear-state default, written, origin not known) (`Regs::wstat` 0, 1, 2).
    relied: Vec<[u64; 3]>,
    /// The command being walked (queue, title submission, packet number, packet address, opcode) and the program of the stage being read.
    cur: (u32, u64, u64, u64, u32),
    cur_code: Option<Arc<stagedecode::Code>>,
    /// Buffer descriptors with RESOURCE_LEVEL (word 3 bit 24) set: one text block per use.
    v1: Vec<String>,
    /// The frame's memory as the stage decode reads it, with the save's CPU page versions as the command's submission sees them (`VersionedBlocks`).
    mem: Arc<VersionedBlocks>,
}

fn stage_flags(r: &rdna::analysis::Resource) -> String {
    let mut s = String::new();
    for (on, c) in [(r.written, 'w'), (r.read, 'r'), (r.formatted, 'f'), (r.atomic, 'a'), (r.scalar, 's'), (r.table.is_some(), 't')] {
        if on {
            s.push(c);
        }
    }
    if s.is_empty() {
        s.push('-');
    }
    s
}

impl Walk {
    fn credit(st: &mut StateScan, space: u8, index: u32, value: u32, d: u64, c: u64) {
        if value == UNSET || (d == 0 && c == 0) {
            return;
        }
        let a = space_base(space) + 4 * index;
        if let Some(e) = st.inforce.get_mut(&(space, a, value)) {
            e.0 += d;
            e.1 += c;
            return;
        }
        let n = st.inforce_distinct.entry((space, a)).or_insert(0);
        if *n >= DISTINCT_CAP {
            let e = st.inforce_overflow.entry((space, a)).or_insert((0, 0));
            e.0 += d;
            e.1 += c;
            return;
        }
        *n += 1;
        st.inforce.insert((space, a, value), (d, c));
    }

    fn track_regs(&mut self, queue: u32, regs: &super::regs::Regs, is_draw: bool) {
        let tr = self.tracks.entry(queue).or_insert_with(|| {
            // The first command of the queue: the frame-start file is the baseline (its values are in force from command 0).
            Track::new(regs)
        });
        let now = [&regs.ctx, &regs.sh, &regs.uc];
        for s in 0..3 {
            if *now[s] != tr.prev[s] {
                for i in 0..now[s].len() {
                    if now[s][i] != tr.prev[s][i] {
                        let (sd, sc) = tr.since[s][i];
                        Self::credit(&mut self.st, s as u8, i as u32, tr.prev[s][i], tr.draws - sd, tr.disps - sc);
                        tr.prev[s][i] = now[s][i];
                        tr.since[s][i] = (tr.draws, tr.disps);
                    }
                }
            }
        }
        if tr.wprev != regs.wstat {
            for i in 0..regs.wstat.len() {
                if regs.wstat[i] != tr.wprev[i] {
                    self.relied[i][tr.wprev[i] as usize] += tr.draws - tr.wsince[i];
                    tr.wprev[i] = regs.wstat[i];
                    tr.wsince[i] = tr.draws;
                }
            }
        }
        if is_draw {
            tr.draws += 1;
        } else {
            tr.disps += 1;
        }
    }

    fn finish_regs(&mut self) {
        let queues: Vec<u32> = self.tracks.keys().copied().collect();
        for q in queues {
            let tr = self.tracks.get(&q).unwrap();
            let mut credits = Vec::new();
            for s in 0..3 {
                for i in 0..tr.prev[s].len() {
                    let (sd, sc) = tr.since[s][i];
                    credits.push((s as u8, i as u32, tr.prev[s][i], tr.draws - sd, tr.disps - sc));
                }
            }
            for (s, i, v, d, c) in credits {
                Self::credit(&mut self.st, s, i, v, d, c);
            }
            for i in 0..tr.wprev.len() {
                self.relied[i][tr.wprev[i] as usize] += tr.draws - tr.wsince[i];
            }
        }
    }

    fn note_resources(&mut self, stage: &'static str, plan: &rdna::analysis::Plan, res: &[Resolved], cmd_rl0: &mut bool, cmd_aniso: &mut BTreeMap<u32, ()>, cmd_trunc: &mut BTreeMap<u32, ()>) {
        for (i, r) in res.iter().enumerate() {
            let flags = plan.resources.get(i).map(stage_flags).unwrap_or_else(|| "?".into());
            let mut t_use = |me: &mut Walk, t: &crate::gpu::desc::Tsharp, kind: &'static str, flags: &str| {
                me.st.t_total += 1;
                // SQ_IMG_RSRC_WORD2.RESOURCE_LEVEL bits 31:31 (Mesa gfx10-rsrc.json).
                if t.raw[2] >> 31 == 0 {
                    me.st.t_rl0_uses += 1;
                    me.st.t_rl0_distinct.insert(t.raw);
                    *cmd_rl0 = true;
                }
                *me.st.desc.entry((stage, kind, flags.to_string(), t.raw.to_vec())).or_insert(0) += 1;
            };
            match r {
                Resolved::Buffer(v) => {
                    if v.raw == [0; 4] {
                        *self.st.not_read.entry((stage, "V#_all_zero_words".into())).or_insert(0) += 1;
                    } else {
                        // SQ_BUF_RSRC_WORD3.RESOURCE_LEVEL bit 24 (Mesa gfx10-rsrc.json): the uses with it set are written out whole.
                        if (v.raw[3] >> 24) & 1 == 1 {
                            self.note_level1(stage, i, &flags, plan, &v.raw);
                        }
                        *self.st.desc.entry((stage, "V#", flags, v.raw.to_vec())).or_insert(0) += 1;
                    }
                }
                Resolved::Global(_, extent) => {
                    *self.st.desc.entry((stage, "global", flags, Vec::new())).or_insert(0) += 1;
                    // A pointer no proof bounds takes the game's GPU-visible mapping holding its base (`ptrext`): counted as
                    // `buffer_unbounded_map_extent`, or `global_extent_none` with the rule's name where the rule refuses the base.
                    if let (None, Resolved::Global(base, _)) = (extent, r) {
                        let row = match super::ptrext::live_map_extent(*base, false) {
                            Ok(_) => super::ptrext::name::BUFFER_UNBOUNDED_MAP_EXTENT.to_string(),
                            Err(rule) => format!("global_extent_none {rule}"),
                        };
                        *self.st.not_read.entry((stage, row)).or_insert(0) += 1;
                    }
                }
                Resolved::Image(t) => {
                    if t.raw == [0; 8] {
                        *self.st.not_read.entry((stage, "T#_all_zero_words".into())).or_insert(0) += 1;
                    } else {
                        t_use(self, t, "T#", &flags);
                    }
                }
                Resolved::ImageTable(entries) => {
                    if entries.is_empty() {
                        *self.st.not_read.entry((stage, "image_table_empty(device_resolved_table)".into())).or_insert(0) += 1;
                    }
                    for e in entries {
                        match e {
                            Some(t) => t_use(self, t, "T#table", &flags),
                            None => *self.st.not_read.entry((stage, "image_table_entry_unusable".into())).or_insert(0) += 1,
                        }
                    }
                }
                Resolved::Sampler(s) => {
                    if *s == [0; 4] {
                        *self.st.not_read.entry((stage, "S#_all_zero_words".into())).or_insert(0) += 1;
                    } else {
                        self.st.s_total += 1;
                        *self.st.desc.entry((stage, "S#", flags, s.to_vec())).or_insert(0) += 1;
                        // SQ_IMG_SAMP_WORD0.ANISO_THRESHOLD bits 18:16 and TRUNC_COORD bit 27 (Mesa gfx10-rsrc.json).
                        let (at, tc) = ((s[0] >> 16) & 7, (s[0] >> 27) & 1);
                        let e = self.st.s_aniso.entry(at).or_default();
                        e.uses += 1;
                        e.distinct.insert(*s);
                        cmd_aniso.insert(at, ());
                        let e = self.st.s_trunc.entry(tc).or_default();
                        e.uses += 1;
                        e.distinct.insert(*s);
                        cmd_trunc.insert(tc, ());
                    }
                }
            }
        }
    }

    /// One V# use with RESOURCE_LEVEL set: where it is read (command), its words, and the program that reads it, disassembled
    /// (`rdna::disasm`, the instructions as the stage decode decoded them).
    fn note_level1(&mut self, stage: &str, index: usize, flags: &str, plan: &rdna::analysis::Plan, raw: &[u32; 4]) {
        let (q, sub, seq, at, opc) = self.cur;
        let mut t = String::new();
        let _ = writeln!(t, "V1	{stage}	resource {index}	flags {flags}	words {:08x},{:08x},{:08x},{:08x}	queue {q:#x}	submit {sub}	packet_seq {seq}	packet_addr {at:#x}	opcode {opc:#x}", raw[0], raw[1], raw[2], raw[3]);
        if let Some(r) = plan.resources.get(index) {
            let _ = writeln!(t, "V1R	{:?}", r);
        }
        if let Some(code) = &self.cur_code {
            let _ = writeln!(t, "V1P	program_hash {:#x}	words {}", code.hash, code.words.len());
            for inst in &code.insts {
                let _ = writeln!(t, "V1I	{}", rdna::disasm(inst));
            }
        }
        self.v1.push(t);
    }

    fn on_command(&mut self, c: &CommandCtx) {
        self.cur = (c.queue, c.submit, c.seq, c.at, c.opcode);
        let is_dispatch = matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT);
        self.st.commands[is_dispatch as usize] += 1;
        self.track_regs(c.queue, c.regs, !is_dispatch);
        let clean = clean_copy(c.regs);
        let versioned = self.mem.clone();
        let mem = versioned.mem(c.queue, c.submit);
        let mut cmd_rl0 = false;
        let (mut cmd_aniso, mut cmd_trunc) = (BTreeMap::new(), BTreeMap::new());
        let mut note_header = |me: &mut Walk, addr: u64| {
            if me.headers.insert(addr) {
                // The shader object header beside the code, registered as the census does (the stage decode reads the program size from it).
                let _ = census::locate_header(addr);
            }
        };
        if is_dispatch {
            let addr = stagedecode::compute_addr(&clean.0);
            if addr == 0 {
                *self.st.not_read.entry(("cs", "no_compute_program".into())).or_insert(0) += 1;
            } else {
                note_header(self, addr);
                match self.stages.dispatch_stage(&clean.0, &mem) {
                    Ok(d) => {
                        self.st.stage_programs.insert(("cs", d.code.hash));
                        self.cur_code = Some(d.code.clone());
                        self.note_resources("cs", &d.plan, &d.resources, &mut cmd_rl0, &mut cmd_aniso, &mut cmd_trunc);
                    }
                    Err(r) => *self.st.not_read.entry(("cs", format!("prepare_failed:{}", refusal_text(r)))).or_insert(0) += 1,
                }
            }
        } else {
            let es = stagedecode::vertex_addr(&clean.0);
            let ps = stagedecode::pixel_addr(&clean.0);
            if es != 0 {
                note_header(self, es);
                match self.stages.vertex_stage(&clean.0, &mem, None) {
                    Ok(s) => {
                        self.st.stage_programs.insert(("es", s.code.hash));
                        self.cur_code = Some(s.code.clone());
                        let plan = s.tr.plan.clone();
                        self.note_resources("es", &plan, &s.resources, &mut cmd_rl0, &mut cmd_aniso, &mut cmd_trunc);
                    }
                    Err(r) => *self.st.not_read.entry(("es", format!("prepare_failed:{}", refusal_text(r)))).or_insert(0) += 1,
                }
            } else {
                *self.st.not_read.entry(("es", "no_vertex_program".into())).or_insert(0) += 1;
            }
            if ps != 0 {
                note_header(self, ps);
                match self.stages.pixel_stage(&clean.0, &mem) {
                    Ok(Some(s)) => {
                        self.st.stage_programs.insert(("ps", s.code.hash));
                        self.cur_code = Some(s.code.clone());
                        let plan = s.tr.plan.clone();
                        self.note_resources("ps", &plan, &s.resources, &mut cmd_rl0, &mut cmd_aniso, &mut cmd_trunc);
                    }
                    Ok(None) => *self.st.not_read.entry(("ps", "no_pixel_program".into())).or_insert(0) += 1,
                    Err(r) => *self.st.not_read.entry(("ps", format!("prepare_failed:{}", refusal_text(r)))).or_insert(0) += 1,
                }
            }
            for (n, lo) in [("vs", 0x48u32), ("gs", 0x88), ("hs", 0x108), ("ls", 0x148)] {
                let a = ((clean.0.sh.get(lo as usize).copied().unwrap_or(0) as u64) | ((clean.0.sh.get(lo as usize + 1).copied().unwrap_or(0) as u64 & 0xFF) << 32)) << 8;
                if a != 0 {
                    *self.st.not_read.entry((n_name(n), "stage_not_decoded(vs_gs_hs_ls_program_address_set)".into())).or_insert(0) += 1;
                }
            }
            self.targets(&clean.0);
        }
        if cmd_rl0 {
            self.st.t_rl0_cmds += 1;
        }
        for k in cmd_aniso.keys() {
            self.st.s_aniso.entry(*k).or_default().cmds += 1;
        }
        for k in cmd_trunc.keys() {
            self.st.s_trunc.entry(*k).or_default().cmds += 1;
        }
    }

    /// The colour and depth targets a draw binds, as raw register values (the merge script decodes the fields): one count per
    /// bound colour slot (CB_COLORn_INFO, a bound slot has FORMAT != 0 and its CB_TARGET_MASK nibble set) and per depth or stencil plane.
    fn targets(&mut self, r: &super::regs::Regs) {
        let ctx = |a: u32| r.ctx.get(((a - CTX_BASE) / 4) as usize).copied().unwrap_or(0);
        let mask = ctx(0x28238);
        for i in 0..8u32 {
            let info = ctx(0x28C70 + 0x3C * i);
            if info == UNSET || (info >> 2) & 0x1F == 0 || mask != UNSET && (mask >> (4 * i)) & 0xF == 0 {
                continue;
            }
            *self.st.rt.entry(("color", format!("{info:#x}"))).or_insert(0) += 1;
        }
        let (z, s) = (ctx(0x28040), ctx(0x28044));
        let (z, s) = (if z == UNSET { 0 } else { z }, if s == UNSET { 0 } else { s });
        if z & 3 != 0 || s & 1 != 0 {
            *self.st.rt.entry(("depth", format!("{z:#x}:{s:#x}"))).or_insert(0) += 1;
        }
    }
}

fn n_name(n: &str) -> &'static str {
    match n {
        "vs" => "vs",
        "gs" => "gs",
        "hs" => "hs",
        _ => "ls",
    }
}

struct Hook {
    shared: Arc<Mutex<Walk>>,
}

impl CommandHook for Hook {
    fn command(&mut self, c: &CommandCtx) {
        self.shared.lock().on_command(c);
    }
}

/// The census's walk (`census.rs` `walk`) with this hook on every reader.
fn walk_records(records: &[trace::Record], host: Arc<dyn Host>, put: &dyn Fn(u64, &[u32]), shared: &Arc<Mutex<Walk>>, seeds: &[(u32, super::savefmt::RegSeed)]) {
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    for r in records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let name = if r.queue == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{:#x}", r.queue) };
                let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, host.clone(), book.clone());
                rd.regs.ctx.fill(UNSET);
                rd.regs.sh.fill(UNSET);
                rd.regs.uc.fill(UNSET);
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(Box::new(Hook { shared: shared.clone() }));
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            trace::KIND_SUBMISSION_START => readers[i].counts.submits += 1,
            trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                put(r.base, &r.words);
                if r.kind == trace::KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
    let _ = &readers;
}

// ---------------------------------------------------------------------------------------------
// One run and its text
// ---------------------------------------------------------------------------------------------

pub(super) fn scan_packets(records: &[trace::Record], pair_host: Option<Arc<dyn Host>>) -> PacketScan {
    let mut ps = PacketScan { host: pair_host, ..PacketScan::default() };
    for r in records {
        if r.kind == trace::KIND_SUBMISSION_BUFFER || r.kind == trace::KIND_INDIRECT_BUFFER {
            ps.scan_buffer(&r.words);
        }
    }
    ps
}

pub(super) fn packets_text(ps: &PacketScan, out: &mut String) {
    let mut keys: Vec<_> = ps.fields.iter().collect();
    keys.sort();
    for ((o, f, v), n) in keys {
        let value = if *v == OTHER { "other".to_string() } else { v.to_string() };
        let _ = writeln!(out, "P\t{o:#x}\t{f}\t{value}\t{n}");
    }
    for ((s, a), st) in &ps.regs {
        let mut vals: Vec<_> = st.values.iter().collect();
        vals.sort();
        for (v, n) in vals {
            let _ = writeln!(out, "W\t{s}\t{a:#x}\t{v:#x}\t{n}");
        }
        if st.overflow > 0 {
            let _ = writeln!(out, "WO\t{s}\t{a:#x}\t{}", st.overflow);
        }
    }
    // PW: register writes through LOAD_*_REG pair tables, same fields as W (a table is read when this run had a host).
    for ((s, a), st) in &ps.pairs {
        let mut vals: Vec<_> = st.values.iter().collect();
        vals.sort();
        for (v, n) in vals {
            let _ = writeln!(out, "PW\t{s}\t{a:#x}\t{v:#x}\t{n}");
        }
        if st.overflow > 0 {
            let _ = writeln!(out, "PWO\t{s}\t{a:#x}\t{}", st.overflow);
        }
    }
    let _ = writeln!(out, "X\tpair_tables_read\t{}", ps.pair_tables);
    let _ = writeln!(out, "X\tpair_tables_not_mapped\t{}", ps.pair_unmapped);
    let _ = writeln!(out, "X\tpair_tables_on_cpu_rewritten_pages\t{}", ps.pair_stale);
    let _ = writeln!(out, "X\tpair_tables_with_entries_outside_the_file\t{}", ps.pair_outside);
    let _ = writeln!(out, "X\tpair_entries_outside_the_file\t{}", ps.pair_outside_entries);
    for ((k, s, a), n) in &ps.by_addr {
        let _ = writeln!(out, "A\t{k}\t{s}\t{a:#x}\t{n}");
    }
    for (k, n) in &ps.bad_class {
        let _ = writeln!(out, "A\t{k}\tnone\t0x0\t{n}");
    }
    let _ = writeln!(out, "X\tpackets\t{}", ps.packets);
    let _ = writeln!(out, "X\trecords\t{}", ps.records);
    let _ = writeln!(out, "X\twords\t{}", ps.words);
    let _ = writeln!(out, "X\tpackets_cut_by_buffer_end\t{}", ps.cut);
    let _ = writeln!(out, "X\twords_after_chained_ib\t{}", ps.after_chain_words);
}

/// `CD byte_address draws_default draws_written draws_origin_not_known` for every context register a draw saw (`Regs::wstat`), and the
/// RESOURCE_LEVEL V# uses (`V1` blocks).
fn relied_text(w: &Walk, out: &mut String) {
    for (i, r) in w.relied.iter().enumerate() {
        if r.iter().any(|&n| n != 0) {
            let _ = writeln!(out, "CD	{:#x}	{}	{}	{}", CTX_BASE + 4 * i as u32, r[0], r[1], r[2]);
        }
    }
    for t in &w.v1 {
        out.push_str(t);
    }
}

fn state_text(st: &StateScan, out: &mut String) {
    for ((s, a, v), (d, c)) in &st.inforce {
        let _ = writeln!(out, "I\t{s}\t{a:#x}\t{v:#x}\t{d}\t{c}");
    }
    for ((s, a), (d, c)) in &st.inforce_overflow {
        let _ = writeln!(out, "IO\t{s}\t{a:#x}\t{d}\t{c}");
    }
    for ((stage, kind, flags, words), n) in &st.desc {
        let w: Vec<String> = words.iter().map(|x| format!("{x:08x}")).collect();
        let _ = writeln!(out, "D\t{stage}\t{kind}\t{flags}\t{}\t{n}", w.join(","));
    }
    for ((stage, why), n) in &st.not_read {
        let _ = writeln!(out, "N\t{stage}\t{why}\t{n}");
    }
    for ((k, v), n) in &st.rt {
        let _ = writeln!(out, "R\t{k}\t{v}\t{n}");
    }
    let _ = writeln!(out, "X\tdraws\t{}", st.commands[0]);
    let _ = writeln!(out, "X\tdispatches\t{}", st.commands[1]);
    let _ = writeln!(out, "X\tdistinct_programs_decoded\t{}", st.stage_programs.len());
    // The three named rows (positions: Mesa gfx10-rsrc.json, checked by the merge script against the saved file).
    let _ = writeln!(out, "C\tT#.RESOURCE_LEVEL\t2\t31\t31");
    let _ = writeln!(out, "C\tS#.ANISO_THRESHOLD\t0\t16\t18");
    let _ = writeln!(out, "C\tS#.TRUNC_COORD\t0\t27\t27");
    let _ = writeln!(out, "T\tRESOURCE_LEVEL=0\tT#_uses_total\t{}", st.t_total);
    let _ = writeln!(out, "T\tRESOURCE_LEVEL=0\tT#_uses_with_value\t{}", st.t_rl0_uses);
    let _ = writeln!(out, "T\tRESOURCE_LEVEL=0\tcommands_reading_one\t{}", st.t_rl0_cmds);
    let _ = writeln!(out, "T\tRESOURCE_LEVEL=0\tdistinct_T#\t{}", st.t_rl0_distinct.len());
    let _ = writeln!(out, "T\tS#_uses_total\tall\t{}", st.s_total);
    for (name, m) in [("ANISO_THRESHOLD", &st.s_aniso), ("TRUNC_COORD", &st.s_trunc)] {
        for (v, e) in m {
            let _ = writeln!(out, "S\t{name}\t{v}\t{}\t{}\t{}", e.uses, e.cmds, e.distinct.len());
        }
    }
}

/// Scans frame `frame` of the save in `dir`; the raw text of the run.
pub(super) fn scan_frame(dir: &Path, frame: usize) -> Result<String, String> {
    let save = Arc::new(Save::open(dir)?);
    if frame >= save.meta.frames {
        return Err(format!("frame {frame} is not in this save ({} frames)", save.meta.frames));
    }
    let mut out = String::new();
    let _ = writeln!(out, "X\tsave_format\t{:?}", save.meta.format);
    let _ = writeln!(out, "X\tsave_frames\t{}", save.meta.frames);
    // Walk 1: the packets of the raw trace file.
    let bytes = std::fs::read(save.trace_path(frame)).map_err(|e| format!("trace: {e}"))?;
    let raw = trace::parse(&bytes).map_err(|e| format!("trace: {e}"))?;
    // The pair tables of LOAD_*_REG packets are read from the frame-start memory of the file host (reset before the walk).
    let host = Arc::new(FileHost::new(save.clone(), frame)?);
    let (blocks, bytes_mapped, problems) = map_frame(&save, frame)?;
    host.reset(frame)?;
    let ps = scan_packets(&raw, Some(host.clone() as Arc<dyn Host>));
    packets_text(&ps, &mut out);
    drop(ps);
    drop(raw);
    drop(bytes);
    // Walk 2: the native reader over the mapped blocks, as the census does it.
    let _ = writeln!(out, "X\tblocks_mapped\t{blocks}");
    let _ = writeln!(out, "X\tbytes_mapped\t{bytes_mapped}");
    for p in &problems {
        let kind = p.split(' ').next().unwrap_or("map_problem");
        let _ = writeln!(out, "X\tmap_problem:{kind}\t1");
    }
    let records = save.records(frame).map_err(|e| format!("trace: {e}"))?;
    let mem = Arc::new(VersionedBlocks::of_frame(&save, frame, &records)?);
    let shared = Arc::new(Mutex::new(Walk { stages: NativeStages::with_device(false, stagedecode::DeviceFacts::default()), st: StateScan::default(), tracks: HashMap::new(), headers: HashSet::new(), relied: vec![[0; 3]; CTX_DWORDS], cur: (0, 0, 0, 0, 0), cur_code: None, v1: Vec::new(), mem }));
    let mirror: Arc<dyn Host> = Arc::new(MirrorHost { inner: host.clone() });
    let h2 = host.clone();
    let seeds = save.regs(frame)?;
    let _ = writeln!(out, "X\tregs_seeded\t{}", seeds.is_some() as u8);
    walk_records(&records, mirror, &move |a, w| h2.put(a, w), &shared, seeds.as_deref().unwrap_or(&[]));
    let mut walk = Arc::try_unwrap(shared).map_err(|_| "walk still shared".to_string())?.into_inner();
    walk.finish_regs();
    state_text(&walk.st, &mut out);
    relied_text(&walk, &mut out);
    let _ = writeln!(out, "X\tconverted_waits_text\t{}", save.converted_waits_text().replace('\t', " "));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr(opcode: u32, payload: usize) -> u32 {
        3 << 30 | ((payload as u32 - 1) & 0x3FFF) << 16 | opcode << 8
    }

    fn value(ps: &PacketScan, o: u32, f: &'static str, v: u64) -> u64 {
        ps.fields.get(&(o, f, v)).copied().unwrap_or(0)
    }

    /// A stream of every shape the walk reads: a type 2 filler, a type 0 packet (skipped by count), SET_CONTEXT_REG with two values, SET_SH_REG,
    /// an EVENT_WRITE, a RELEASE_MEM, a WAIT_REG_MEM, a header-only NOP, a private NOP, and a chained indirect buffer after which nothing is read.
    #[test]
    fn counts_every_packet_shape_and_stops_after_a_chain() {
        let w = vec![
            2 << 30,                                  // type 2
            0 << 30 | 1 << 16,                        // type 0: the reader skips count + 1 = 2 dwords after the header
            0x10, 0x20,
            hdr(op::SET_CONTEXT_REG, 3), 0x10, 0xAAAA, 0xBBBB, // register 0x28040 and 0x28044
            hdr(op::SET_SH_REG, 2), 0x0A, 0x1234,
            hdr(op::EVENT_WRITE, 1), 0x0000_0407,    // event_type 7, event_index 4
            hdr(op::RELEASE_MEM, 7), 0x0000_0514, 3 << 24 | 1 << 29, 0, 0, 0, 0, 0,
            hdr(op::WAIT_REG_MEM, 6), 3 | 1 << 4 | 1 << 6, 0, 0, 0, 0, 0xA,
            3 << 30 | 0x3FFF << 16 | op::NOP << 8,   // header-only NOP
            hdr(op::NOP, 3), DS_MAGIC, 12, 3,         // private CONTEXT_STATE op 3
            hdr(op::INDIRECT_BUFFER, 3), 0x1000, 0, 16 | 1 << 20, // chained: what follows is not read
            hdr(op::EVENT_WRITE, 1), 0x0000_0005,
        ];
        let mut ps = PacketScan::default();
        ps.scan_buffer(&w);
        assert_eq!(value(&ps, HDR, "type", 2), 1);
        assert_eq!(value(&ps, HDR, "type", 0), 1);
        assert_eq!(value(&ps, HDR, "count_header_only_nop", 1), 1);
        assert_eq!(value(&ps, op::EVENT_WRITE, "event_type", 7), 1);
        assert_eq!(value(&ps, op::EVENT_WRITE, "event_index", 4), 1);
        assert_eq!(value(&ps, op::EVENT_WRITE, "event_type", 5), 0, "the packet after a chain is not read");
        assert_eq!(value(&ps, op::RELEASE_MEM, "data_sel", 1), 1);
        assert_eq!(value(&ps, op::RELEASE_MEM, "int_sel", 3), 1);
        assert_eq!(value(&ps, op::WAIT_REG_MEM, "function", 3), 1);
        assert_eq!(value(&ps, op::WAIT_REG_MEM, "mem_space", 1), 1);
        assert_eq!(value(&ps, op::WAIT_REG_MEM, "operation", 1), 1);
        assert_eq!(value(&ps, op::NOP, "private_op", 12), 1);
        assert_eq!(value(&ps, op::NOP, "context_state_op", 3), 1);
        assert_eq!(value(&ps, op::INDIRECT_BUFFER, "chain", 1), 1);
        assert_eq!(ps.after_chain_words, 2);
        // Register writes: context registers 0x10 and 0x11 (byte 0x28040, 0x28044), SH register 0x0A (byte 0xB028).
        assert_eq!(ps.regs[&(0, 0x28040)].values[&0xAAAA], 1);
        assert_eq!(ps.regs[&(0, 0x28044)].values[&0xBBBB], 1);
        assert_eq!(ps.regs[&(1, 0xB028)].values[&0x1234], 1);
    }

    /// A pair table is {offset, value} dwords: the offset is its low 16 bits, the register is that dword of the space; a value of 0 is a
    /// write like any other, and the SET table stays apart.
    #[test]
    fn pair_table_writes_are_counted_with_zero_values() {
        let table: Vec<u32> = vec![0x24A, 0, 0x10, 0xAAAA, 0x24A, 0, 0x1_0010, 0xBBBB];
        let mut ps = PacketScan::default();
        ps.record_pairs(2, 4, &|o| table[(o / 4) as usize]);
        assert_eq!(ps.pairs[&(2, UC_BASE + 4 * 0x24A)].values[&0], 2);
        assert_eq!(ps.pairs[&(2, UC_BASE + 4 * 0x10)].values.len(), 2, "bits above 15 of the offset are dropped, as the reader does");
        assert!(ps.regs.is_empty(), "SET writes are a separate table");
        // A table with an entry past the register file of its space (SH has 0x400 dwords) is credited in none of its entries.
        let bad: Vec<u32> = vec![0x10, 0, 0x400, 7];
        let mut qs = PacketScan::default();
        qs.record_pairs(1, 2, &|o| bad[(o / 4) as usize]);
        assert!(qs.pairs.is_empty());
        assert_eq!((qs.pair_tables, qs.pair_outside, qs.pair_outside_entries), (0, 1, 1));
        // Without a host a LOAD packet counts nothing.
        let before = ps.pair_tables + ps.pair_unmapped + ps.pair_stale + ps.pair_outside;
        ps.scan_buffer(&[hdr(op::LOAD_UCONFIG_REG, 3), 0x1000, 0, 4]);
        assert_eq!(ps.pair_tables + ps.pair_unmapped + ps.pair_stale + ps.pair_outside, before);
    }

    /// The origin of a context register (`Regs::wstat`): the clear-state default after a clear, written after any write, restored with a pop.
    #[test]
    fn clear_state_origin_follows_writes_and_pushes() {
        use super::super::regs::{Regs, Space};
        let mut r = Regs::new();
        assert_eq!(r.wstat[5], 2, "never cleared, never written: origin not known");
        r.clear_context();
        assert_eq!((r.wstat[5], r.wstat[0x202]), (0, 0), "every register is a default after the clear, a non-zero one too");
        r.set(Space::Ctx, 5, 9);
        r.set(Space::Sh, 5, 9);
        assert_eq!((r.wstat[5], r.wstat[6]), (1, 0), "a write marks its own register only");
        r.set(Space::Ctx, 0x202, r.get(Space::Ctx, 0x202));
        assert_eq!(r.wstat[0x202], 1, "a write of the default value is still a write");
        let pushed = r.save_context();
        r.clear_context();
        assert_eq!(r.wstat[5], 0);
        r.restore_context(pushed);
        assert_eq!((r.wstat[5], r.wstat[0x202], r.wstat[6]), (1, 1, 0));
        r.mark_written(Space::Ctx, 6);
        assert_eq!(r.wstat[6], 1);
        r.mark_written(Space::Uc, 7);
        assert_eq!(r.wstat[7], 0);
    }

    #[test]
    fn register_addresses_by_space_and_form() {
        assert_eq!(reg_space(0x28000), Some((0, 0x28000, false)));
        assert_eq!(reg_space(0xB028), Some((1, 0xB028, false)));
        assert_eq!(reg_space(0x30000), Some((2, 0x30000, false)));
        // The dword-offset form: 0xA000 dwords is byte 0x28000.
        assert_eq!(reg_space(0xC00A), Some((2, 0x30028, true)));
        assert_eq!(reg_space(0x7000_0000), None);
        assert_eq!(bits(0xFFFF_FFFF, 0, 31), 0xFFFF_FFFF);
        assert_eq!(bits(0b1011_0000, 4, 7), 0b1011);
    }

    #[test]
    fn draw_initiators_are_read_at_each_forms_position() {
        let mut ps = PacketScan::default();
        // DRAW_INDEX_AUTO: count, initiator 2 | NOT_EOP.
        ps.scan_buffer(&[hdr(op::DRAW_INDEX_AUTO, 2), 3, 2 | 1 << 5]);
        assert_eq!(value(&ps, op::DRAW_INDEX_AUTO, "NOT_EOP", 1), 1);
        assert_eq!(value(&ps, op::DRAW_INDEX_AUTO, "SOURCE_SELECT", 2), 1);
        // DISPATCH_DIRECT: x y z initiator with COMPUTE_SHADER_EN and USE_THREAD_DIMENSIONS.
        ps.scan_buffer(&[hdr(op::DISPATCH_DIRECT, 4), 8, 1, 1, 1 | 1 << 5]);
        assert_eq!(value(&ps, op::DISPATCH_DIRECT, "initiator_bit0", 1), 1);
        assert_eq!(value(&ps, op::DISPATCH_DIRECT, "initiator_bit5", 1), 1);
        assert_eq!(value(&ps, op::DISPATCH_DIRECT, "initiator_bit1", 0), 1);
        // A multi indirect draw: the initiator is the ninth payload dword.
        ps.scan_buffer(&[hdr(op::DRAW_INDIRECT_MULTI, 9), 0, 0, 0, 1 << 30, 4, 0, 0, 16, 2]);
        assert_eq!(value(&ps, op::DRAW_INDIRECT_MULTI, "count_indirect_enable", 1), 1);
        assert_eq!(value(&ps, op::DRAW_INDIRECT_MULTI, "SOURCE_SELECT", 2), 1);
    }

    /// DISPATCH_INDIRECT: the compute-queue form is [address lo, address hi, initiator] and the graphics-ring form [offset, initiator]
    /// (`reader.rs` `decide_dispatch_packet`). The initiator is the last dword; reading index 1 of the compute form returned the address's high half
    /// (0x10 for a 0x10_xxxx_xxxx address) and made 2,916 packets of the r10b scan look like dispatches with COMPUTE_SHADER_EN clear.
    #[test]
    fn indirect_dispatch_initiator_is_the_last_dword_of_each_form() {
        let mut compute = PacketScan::default();
        compute.scan_buffer(&[hdr(op::DISPATCH_INDIRECT, 3), 0x0210_0D04, 0x10, 0x41]);
        assert_eq!(value(&compute, op::DISPATCH_INDIRECT, "dispatch_initiator", 0x41), 1);
        assert_eq!(value(&compute, op::DISPATCH_INDIRECT, "dispatch_initiator", 0x10), 0, "the address high word is not the initiator");
        assert_eq!(value(&compute, op::DISPATCH_INDIRECT, "initiator_bit0", 1), 1);
        assert_eq!(value(&compute, op::DISPATCH_INDIRECT, "initiator_bit4", 1), 0);
        assert_eq!(value(&compute, op::DISPATCH_INDIRECT, "initiator_bit6", 1), 1);
        let mut graphics = PacketScan::default();
        graphics.scan_buffer(&[hdr(op::DISPATCH_INDIRECT, 2), 16, 0x41 | 1 << 5]);
        assert_eq!(value(&graphics, op::DISPATCH_INDIRECT, "dispatch_initiator", 0x61), 1);
        assert_eq!(value(&graphics, op::DISPATCH_INDIRECT, "dispatch_initiator", 16), 0, "the offset is not the initiator");
        assert_eq!(value(&graphics, op::DISPATCH_INDIRECT, "initiator_bit5", 1), 1);
    }

    /// One real frame, only when `DS_CMDSCAN_SAVE` names a save: `DS_CMDSCAN_FRAME` (default 0), `DS_CMDSCAN_OUT` the raw text file.
    /// Ignored by default: it maps the frame's blocks into this process (up to 2 GB) and takes minutes.
    #[test]
    #[ignore]
    fn cmdscan_run() {
        let save = std::env::var("DS_CMDSCAN_SAVE").expect("DS_CMDSCAN_SAVE");
        let frame: usize = std::env::var("DS_CMDSCAN_FRAME").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let out = std::env::var("DS_CMDSCAN_OUT").expect("DS_CMDSCAN_OUT");
        let t = std::time::Instant::now();
        let text = scan_frame(Path::new(&save), frame).expect("scan");
        let tmp = format!("{out}.new");
        std::fs::write(&tmp, format!("{text}X\tscan_seconds\t{:.1}\n", t.elapsed().as_secs_f64())).expect("write");
        std::fs::rename(&tmp, &out).expect("rename");
    }
}
