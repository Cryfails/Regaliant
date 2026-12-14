//! libSceAgc command-buffer writers: `sceAgcDcb*` (graphics), `sceAgcAcb*`
//! (asynchronous compute), `sceAgcCb*` (either queue), their `*GetSize`
//! companions and the `*Patch*` helpers that edit written packets.
//!
//! Packets are genuine gfx10 PM4 type-3 packets wherever a hardware packet
//! expresses the operation (register writes, draws, dispatches, events,
//! RELEASE_MEM/ACQUIRE_MEM, WAIT_REG_MEM, WRITE_DATA, COPY_DATA, DMA_DATA,
//! COND_EXEC, INDIRECT_BUFFER, REWIND, ...): the title also writes PM4 inline
//! and the command processor (`crate::gpu::cp`) parses one format. Driver
//! level operations without a hardware packet (flips, workload tracking,
//! debug markers, the conditional branch) are PM4 NOPs carrying a private
//! payload: `[NOP header, DS_MAGIC, op, args...]` (see `private`).
//!
//! Register "indirect" writes (`Set*RegistersIndirect`) reference an array of
//! ShaderRegister {u32 offset, u32 value} pairs that the command processor
//! reads when it executes the packet (LOAD_*_REG-style opcodes, pair format).
//!
//! `*GetSize` functions return sizes in bytes (signatures and units per
//! public sources, see docs/PROVENANCE.md); every writer here emits exactly that
//! many bytes, and returns the address of its first packet (0 on failure).

use super::agc::{alloc_dw, alloc_dw_observed, cb as cb_field, old_core_active, pm4_hdr};
use crate::gpu::native_observe::{self as obs, Tag, U, code, upper};
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};

pub mod multi_instanced;

// PM4 type-3 opcodes (gfx10; AMD's open-source headers, see docs/PROVENANCE.md).
pub mod op {
    pub const NOP: u32 = 0x10;
    pub const SET_BASE: u32 = 0x11;
    pub const CLEAR_STATE: u32 = 0x12;
    pub const INDEX_BUFFER_SIZE: u32 = 0x13;
    pub const DISPATCH_DIRECT: u32 = 0x15;
    pub const DISPATCH_INDIRECT: u32 = 0x16;
    pub const SET_PREDICATION: u32 = 0x20;
    pub const COND_EXEC: u32 = 0x22;
    pub const DRAW_INDIRECT: u32 = 0x24;
    pub const DRAW_INDEX_INDIRECT: u32 = 0x25;
    pub const INDEX_BASE: u32 = 0x26;
    pub const DRAW_INDEX_2: u32 = 0x27;
    pub const CONTEXT_CONTROL: u32 = 0x28;
    pub const INDEX_TYPE: u32 = 0x2A;
    pub const DRAW_INDIRECT_MULTI: u32 = 0x2C;
    pub const DRAW_INDEX_AUTO: u32 = 0x2D;
    pub const NUM_INSTANCES: u32 = 0x2F;
    pub const DRAW_INDEX_MULTI_AUTO: u32 = 0x30;
    pub const DRAW_INDEX_OFFSET_2: u32 = 0x35;
    pub const WRITE_DATA: u32 = 0x37;
    pub const DRAW_INDEX_INDIRECT_MULTI: u32 = 0x38;
    pub const WAIT_REG_MEM: u32 = 0x3C;
    pub const INDIRECT_BUFFER: u32 = 0x3F;
    pub const COPY_DATA: u32 = 0x40;
    pub const PFP_SYNC_ME: u32 = 0x42;
    pub const COND_WRITE: u32 = 0x45;
    pub const EVENT_WRITE: u32 = 0x46;
    pub const RELEASE_MEM: u32 = 0x49;
    pub const DMA_DATA: u32 = 0x50;
    pub const ACQUIRE_MEM: u32 = 0x58;
    pub const REWIND: u32 = 0x59;
    pub const LOAD_UCONFIG_REG: u32 = 0x5E;
    pub const LOAD_SH_REG: u32 = 0x5F;
    pub const LOAD_CONTEXT_REG: u32 = 0x61;
    pub const LOAD_SH_REG_INDEX: u32 = 0x63;
    pub const SET_CONFIG_REG: u32 = 0x68;
    pub const SET_CONTEXT_REG: u32 = 0x69;
    pub const SET_CONTEXT_REG_INDEX: u32 = 0x6A;
    pub const SET_SH_REG: u32 = 0x76;
    pub const SET_SH_REG_OFFSET: u32 = 0x77;
    pub const SET_UCONFIG_REG: u32 = 0x79;
    pub const SET_UCONFIG_REG_INDEX: u32 = 0x7A;
    pub const WAIT_REG_MEM64: u32 = 0x93;
    pub const SET_SH_REG_INDEX: u32 = 0x9B;
    pub const LOAD_CONTEXT_REG_INDEX: u32 = 0x9F;
}

/// VGT_INDEX_TYPE (uconfig 0x3090C) as a uconfig dword index.
pub const REG_VGT_INDEX_TYPE: u32 = 0x243;

/// First payload dword of private NOP packets ("DSHP").
pub const DS_MAGIC: u32 = 0x5048_5344;

/// Private NOP payload operations (`[hdr, DS_MAGIC, op, args...]`).
pub mod pop {
    pub const FLIP: u32 = 1; // handle, index, mode, arg lo, arg hi
    pub const WAIT_SAFE_FOR_RENDERING: u32 = 2; // handle, index
    pub const WORKLOADS_ACTIVE: u32 = 3; // stream, count, ids...
    pub const WORKLOAD_COMPLETE: u32 = 4; // stream, id
    pub const PUSH_MARKER: u32 = 5; // color, chars...
    pub const SET_MARKER: u32 = 6; // color, chars...
    pub const POP_MARKER: u32 = 7;
    pub const BRANCH: u32 = 8; // mode|func<<8, cmp lo, hi, mask lo, hi, ref lo, hi, b1 lo, hi, size1|cp<<28, b2 lo, hi, size2|cp<<28
    pub const DRAW_INDEX_MULTI_INSTANCED: u32 = 9; // count, addr lo, hi, ids lo, hi, instances, initiator
    pub const LOD_STATS: u32 = 10; // buffer lo, hi, size, flags
    pub const ACB_RESET: u32 = 11; // op
    pub const CONTEXT_STATE: u32 = 12; // operation
}

const ACB: bool = true;
const DCB: bool = false;

fn hdr(opcode: u32, payload: u32, compute: bool) -> u32 {
    pm4_hdr(opcode, payload, compute)
}

/// Writes `dw` at the command buffer's cursor; returns its address or 0.
/// `DS_EMIT_CENSUS=1` (diagnosis): packets the title wrote through `emit`, and the direct
/// dispatches among them (`sceAgcCbDispatch`), for the status report (`emit_status`). Off by
/// default: the counters are shared by every thread of the title that writes packets.
static EMITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn emit_census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_EMIT_CENSUS").ok().as_deref() == Some("1"))
}

/// An explicit reference run can keep its capture hooks. Native shipping
/// imports require only the game mutations performed by the ordinary writers.
fn command_observation_allowed() -> bool {
    cfg!(any(test, debug_assertions)) || old_core_active()
}

/// For the status report: how much of the title's stream is written through these functions.
pub fn emit_status() -> String {
    if !command_observation_allowed() || !emit_census() {
        return String::new();
    }
    format!(
        "    agc: {} packets written by the title through the command functions' `emit`, {} of them direct dispatches (`sceAgcCbDispatch`)
",
        EMITS[0].load(std::sync::atomic::Ordering::Relaxed),
        EMITS[1].load(std::sync::atomic::Ordering::Relaxed)
    )
}

fn emit(cb: u64, dw: &[u32]) -> u64 {
    use crate::gpu::native_pass::clip::stamp;
    // Native frame (`DS_NATIVE_FRAME=1`): the dwords are written as they are; no clip stamp or handover write book is kept.
    let old_core = old_core_active();
    let observe = cfg!(any(test, debug_assertions)) || old_core;
    let epoch = if old_core { stamp::epoch() } else { 0 };
    if observe && emit_census() {
        EMITS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if observe && obs::capture(obs::group::CALLERS | obs::group::PACKETS) {
        return emit_observed(cb, dw, epoch);
    }
    let pin = if epoch != 0 { stamp::begin_emit(epoch, cb) } else { None };
    let p = alloc_dw(cb, dw.len() as u32);
    if p != 0 {
        #[cfg(test)]
        if let Some(after) = STAMP_AFTER_ALLOC.take() { after(); }
        use crate::gpu::native_pass::{handover_active, handover::{WriteOp, prepare_write}};
        let write = if old_core && handover_active() {
            prepare_write(Some(cb), p, dw.len() as u64 * 4, WriteOp::PacketCopy)
        } else {
            None
        };
        unsafe { std::ptr::copy_nonoverlapping(dw.as_ptr(), p as *mut u32, dw.len()) };
        if let Some(write) = write { write.complete(); }
        if epoch != 0 { stamp::finish_emit(pin, epoch, cb, p, dw); }
    }
    p
}

#[cfg(test)]
thread_local! {
    pub(crate) static STAMP_AFTER_ALLOC: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn stamp_test_emit_observed(cb: u64, dw: &[u32]) -> u64 {
    emit_observed(cb, dw, crate::gpu::native_pass::clip::stamp::epoch())
}

fn writer_kind(dw: &[u32]) -> (u64, Option<u64>) {
    let opcode = dw.first().map_or(0, |&hdr| (hdr >> 8) & 0xff);
    let (kind, target) = match opcode {
        op::DRAW_INDEX_2 => (code::kind::DRAW, sceAgcDcbDrawIndex as *const ()),
        op::DRAW_INDEX_AUTO => (code::kind::DRAW, sceAgcDcbDrawIndexAuto as *const ()),
        op::DRAW_INDEX_OFFSET_2 => (code::kind::DRAW, sceAgcDcbDrawIndexOffset as *const ()),
        op::DRAW_INDEX_INDIRECT => (code::kind::DRAW, draw_index_indirect_import() as *const ()),
        op::DRAW_INDIRECT => (code::kind::DRAW, sceAgcDcbDrawIndirect as *const ()),
        op::DRAW_INDIRECT_MULTI => (code::kind::DRAW, sceAgcDcbDrawIndirectMulti as *const ()),
        op::DRAW_INDEX_INDIRECT_MULTI => (code::kind::DRAW, sceAgcDcbDrawIndexIndirectMulti as *const ()),
        op::NOP if matches!(dw.get(1..3), Some([DS_MAGIC, pop::DRAW_INDEX_MULTI_INSTANCED])) => {
            (code::kind::DRAW, sceAgcDcbDrawIndexMultiInstanced as *const ())
        }
        op::DISPATCH_DIRECT => (code::kind::DISPATCH, sceAgcCbDispatch as *const ()),
        op::DISPATCH_INDIRECT if dw.len() == 3 => (code::kind::DISPATCH, sceAgcDcbDispatchIndirect as *const ()),
        op::DISPATCH_INDIRECT => (code::kind::DISPATCH, sceAgcAcbDispatchIndirect as *const ()),
        _ => return (code::kind::SIDE_EFFECT, None),
    };
    (kind, Some(target as u64))
}

#[inline(never)]
fn emit_observed(cb: u64, dw: &[u32], epoch: u64) -> u64 {
    use crate::gpu::native_pass::clip::stamp;
    let (kind, target) = writer_kind(dw);
    let collect = obs::isolated(obs::group::CALLERS);
    let counter = obs::CallerProbe::begin(collect);
    let packets = obs::capture(obs::group::PACKETS);
    let witness = if collect {
        let witness = upper::callers(target);
        if let Some(counter) = counter {
            counter.finish(kind, witness.totals());
        }
        witness
    } else {
        upper::CallerWitness::unknown()
    };
    let pin = if epoch != 0 { stamp::begin_emit(epoch, cb) } else { None };
    let (p, grew) = if packets { alloc_dw_observed(cb, dw.len() as u32) }
        else { (alloc_dw(cb, dw.len() as u32), false) };
    if p != 0 {
        #[cfg(test)]
        if let Some(after) = STAMP_AFTER_ALLOC.take() { after(); }
        use crate::gpu::native_pass::{handover_active, handover::{WriteOp, prepare_write}};
        let write = if old_core_active() && handover_active() {
            prepare_write(Some(cb), p, dw.len() as u64 * 4, WriteOp::PacketCopy)
        } else {
            None
        };
        unsafe { std::ptr::copy_nonoverlapping(dw.as_ptr(), p as *mut u32, dw.len()) };
        if let Some(write) = write { write.complete(); }
        if epoch != 0 { stamp::finish_emit(pin, epoch, cb, p, dw); }
    }
    if !packets {
        return p;
    }
    let width = (dw.len() as u64).checked_mul(4).unwrap_or(U);
    let (begin, end) = if p != 0 { (p, p.checked_add(width).unwrap_or(U)) } else { (U, U) };
    let (parent, fields) = witness.span(cb, begin, end, kind, p != 0);
    let id = obs::emit(Tag::Span, parent, fields);
    if id == 0 && !obs::isolated(obs::group::PACKETS) {
        return p;
    }
    witness.record(id);
    let mut args = [U; 11];
    args[0] = width;
    let n = dw.len().min(args.len() - 1);
    for (arg, &dword) in args[1..n + 1].iter_mut().zip(&dw[..n]) {
        *arg = u64::from(dword);
    }
    obs::words(id, code::words::ARGUMENTS, &args[..n + 1]);
    if !grew && p == 0 {
        return p;
    }
    let (bottom, top) = upper::pair64(cb, cb_field::BOTTOM as i64);
    upper::missing(id, witness.writer_rva, &[bottom, top]);
    if grew {
        let cursor = if p == 0 { upper::read64(cb, cb_field::CURSOR_UP as i64) } else { p };
        obs::emit(Tag::Buffer, id, [cb, bottom, top, cursor, U, code::buffer::POST_GROW, witness.stack.token(), U]);
    }
    if p != 0 {
        obs::emit(Tag::Buffer, id, [cb, bottom, top, end, U, code::buffer::ALLOC, witness.stack.token(), U]);
        if kind == code::kind::DRAW || kind == code::kind::DISPATCH {
            obs::emit(Tag::Gap, id, [code::upper::NO_ACTIVATION, witness.writer_rva, kind, U, U, begin, width, 1]);
        }
    }
    p
}

fn private(cb: u64, compute: bool, operation: u32, args: &[u32]) -> u64 {
    let mut v = Vec::with_capacity(3 + args.len());
    v.push(hdr(op::NOP, 2 + args.len() as u32, compute));
    v.push(DS_MAGIC);
    v.push(operation);
    v.extend_from_slice(args);
    emit(cb, &v)
}

fn lo(v: u64) -> u32 {
    v as u32
}
fn hi(v: u64) -> u32 {
    (v >> 32) as u32
}

/// ShaderRegister passed by value: {u32 offset (dword index in its space), u32 value}.
fn split_reg(r: u64) -> (u32, u32) {
    (r as u32, (r >> 32) as u32)
}

/// Draw initiator from an Agc draw modifier (bit 8 -> USE_OPAQUE; bit 32
/// selects a variant without it). Source select is added by each draw.
fn draw_initiator(modifier: u64, source_select: u32) -> u32 {
    // Each distinct modifier once (its layout is not fully known).
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<(u64, u32)>>> = parking_lot::Mutex::new(None);
    if SEEN.lock().get_or_insert_with(Default::default).insert((modifier, source_select)) {
        crate::info!("agc: draw modifier {modifier:#018x} (source select {source_select})");
    }
    let extra = if modifier & (1 << 32) != 0 { 0 } else { ((modifier as u32) >> 3) & 0x20 };
    source_select | extra
}

// The AGC indirect draw imports have no start-instance register argument.
// Their packet field is zero. A shader can still declare a user-data slot;
// the native issue path checks that declaration before using the record.
pub(crate) const INDIRECT_START_INSTANCE_NO_REGISTER: u32 = 0;
pub(crate) const INDIRECT_GS_USER_DATA_0: u32 = 0x8c;

/// Dispatch initiator: COMPUTE_SHADER_EN | FORCE_START_AT_000 | Agc flag bits
/// (ORDER_MODE, USE_THREAD_DIMENSIONS, ...).
fn dispatch_initiator(modifier: u32) -> u32 {
    (modifier & 0xA038) | 0x41
}

fn marker_payload(color: u32, s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    let mut v = vec![color];
    v.extend(bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    v
}

fn marker(cb: u64, compute: bool, operation: u32, s: *const u8, color: u32) -> u64 {
    let text: String = if s.is_null() { String::new() } else { unsafe { cstr(s) }.chars().take(255).collect() };
    if text == "BinkGPU" && std::env::var("DS_TRACE_SUBMIT").ok().as_deref() == Some("1") {
        // The cursor relative to the buffer start: the title resets it just
        // before pushing this marker.
        let rd = |o: u64| unsafe { std::ptr::read_volatile((cb + o) as *const u64) };
        let (bottom, top, up, down) = (rd(0), rd(8), rd(0x10), rd(0x18));
        crate::info!(
            "bink build: cb {cb:#x} (start {bottom:#x}, cursor +{} dw, top-down {} dw) by {}",
            (up.wrapping_sub(bottom) as i64) / 4,
            (top.wrapping_sub(down) as i64) / 4,
            crate::exception::current_guest_frames(10).join(" <- ")
        );
    }
    private(cb, compute, operation, &marker_payload(color, &text))
}

// ---- WAIT_REG_MEM: dw1 = function | mem_space(1)<<4 | operation<<6 |
// engine<<8 | cache_policy<<25; 32-bit: addr lo/hi, reference, mask,
// poll interval; 64-bit (WAIT_REG_MEM64): reference and mask lo/hi.
//
// The graphics-ring Agc writer takes one argument the compute-ring writer does not (`sceAgcAcbWaitRegMem` has no such
// argument), as `sceAgcDcbAcquireMem` and `sceAgcDcbDmaData` take an `engine` the Acb writers do not. It is written to
// the engine field (bits 9:8: 0 micro engine, 1 prefetch parser; AMD's PM4 packet headers define engine_sel there:
// PAL's PFP_WAIT_REG_MEM_engine_sel_enum, and the Linux amdgpu `WAIT_REG_MEM_ENGINE(x) ((x) << 8)` "0 - me, 1 - pfp").
// It is not the operation field (bits 7:6): the title's waits that carry the value 1 are memory-space waits on a label
// with a 40-bit address in dwords 2 and 3, which an operation-1 packet (write, wait, write register: the register
// addresses of dwords 2 and 3 are 18 bits each, the PM4 headers' `reg_write_addr1` and `reg_write_addr2`) cannot hold.
// The operation field is always written 0 here; an argument value outside 0 and 1 is written to bits 9:8 unchanged, and
// the reader (`native_frame/effects.rs`) names it instead of running it.
fn wait_reg_mem_control(func: u32, engine: u32, cache_policy: u32) -> u32 {
    (func & 7) | (1 << 4) | ((engine & 3) << 8) | ((cache_policy & 3) << 25)
}
fn wait_reg_mem(cb: u64, compute: bool, size: u32, func: u32, engine: u32, cache_policy: u32, addr: u64, reference: u64, mask: u64, poll: u32) -> u64 {
    let control = wait_reg_mem_control(func, engine, cache_policy);
    let poll = poll.clamp(1, 0xFFFF);
    let wide = size & 0xFF == 1;
    let packet = if wide {
        emit(cb, &[hdr(op::WAIT_REG_MEM64, 8, compute), control, lo(addr) & !7, hi(addr), lo(reference), hi(reference), lo(mask), hi(mask), poll])
    } else {
        emit(cb, &[hdr(op::WAIT_REG_MEM, 6, compute), control, lo(addr) & !3, hi(addr), lo(reference), lo(mask), poll])
    };
    use crate::gpu::native_pass::order;
    let epoch = if command_observation_allowed() { order::epoch() } else { 0 };
    if epoch != 0 && packet != 0 && func == 3 && reference == 1
        && addr != 0 && addr & if wide { 7 } else { 3 } == 0
    {
        order::wait(epoch, cb, packet, addr, reference, mask, wide);
    }
    packet
}

fn wait_size_bytes(size: u32) -> u64 {
    if size & 0xFF == 1 { 9 * 4 } else { 7 * 4 }
}

/// Agc data selectors (write/copy source and destination) encode
/// `(PM4 select << 1) | engine` (layout per public sources; the title's labels use
/// destination 4 = TC L2 memory).
fn agc_sel(v: u32) -> (u32, u32) {
    ((v >> 1) & 0xF, v & 1)
}

// ---- WRITE_DATA: dw1 = dst_sel<<8 | addr_incr<<16 (1 = no increment) |
// wr_confirm<<20 | cache_policy<<25 | engine<<30. The Agc `increment`
// argument is that bit (0 = increment), as the title's 64-bit label writes
// [value lo, value hi] require.
unsafe fn write_data(cb: u64, compute: bool, dst: u32, cache_policy: u32, addr: u64, data: *const u32, n: u32, increment: u32, confirm: u32) -> u64 {
    if n == 0 || n > 0x3FFC || data.is_null() {
        return 0;
    }
    let (sel, engine) = agc_sel(dst);
    let confirm = if sel == 0 { 0 } else { confirm & 1 };
    let control = (sel << 8) | ((increment & 1) << 16) | (confirm << 20) | ((cache_policy & 3) << 25) | (engine << 30);
    let mut v = vec![hdr(op::WRITE_DATA, 3 + n, compute), control, lo(addr), hi(addr)];
    v.extend_from_slice(unsafe { std::slice::from_raw_parts(data, n as usize) });
    let packet = emit(cb, &v);
    if command_observation_allowed() {
        crate::gpu::native_pass::readers::finish_acb_signal(cb, addr, data as u64, n, packet);
    }
    packet
}

// ---- COPY_DATA: dw1 = src_sel | dst_sel<<8 | src_cp<<13 | count_sel<<16 |
// wr_confirm<<20 | dst_cp<<25; then src lo/hi, dst lo/hi.
fn copy_data(cb: u64, compute: bool, dst: u32, dst_cp: u32, dst_addr: u64, src: u32, src_cp: u32, src_v: u64, item_size: u32, confirm: u32) -> u64 {
    let (ssel, engine) = agc_sel(src);
    let (dsel, _) = agc_sel(dst);
    let control = ssel | (dsel << 8) | ((src_cp & 3) << 13) | ((item_size & 1) << 16) | ((confirm & 1) << 20) | ((dst_cp & 3) << 25) | (engine << 30);
    emit(cb, &[hdr(op::COPY_DATA, 5, compute), control, lo(src_v), hi(src_v), lo(dst_addr), hi(dst_addr)])
}

// ---- DMA_DATA: dw1 = engine | src_cp<<13 | dst_sel<<20 | dst_cp<<25 |
// src_sel<<29 | cp_sync<<31; src lo/hi, dst lo/hi; dw6 = byte_count |
// sas<<26 | das<<27 | saic<<28 | daic<<29 | raw_wait<<30 | dis_wc<<31.
// Agc src/dst: bits[1:0] select, bit 2 register space, bit 3 no increment.
#[allow(clippy::too_many_arguments)]
fn dma_data(cb: u64, compute: bool, engine: u32, dst: u32, dst_cp: u32, dst_v: u64, src: u32, src_cp: u32, src_v: u64, bytes: u32, wait_prev: u32, confirm: u32, block: u32) -> u64 {
    let c1 = (engine & 1) | ((src_cp & 3) << 13) | ((dst & 3) << 20) | ((dst_cp & 3) << 25) | ((src & 3) << 29) | ((block & 1) << 31);
    let c6 = (bytes & 0x03FF_FFFF)
        | (((src >> 2) & 1) << 26)
        | (((dst >> 2) & 1) << 27)
        | (((src >> 3) & 1) << 28)
        | (((dst >> 3) & 1) << 29)
        | ((wait_prev & 1) << 30)
        | ((confirm & 1) << 31);
    let p = emit(cb, &[hdr(op::DMA_DATA, 6, compute), c1, lo(src_v), hi(src_v), lo(dst_v), hi(dst_v), c6]);
    if p != 0 && (src >> 4) != 0 {
        crate::hle::stub_log("agc: DMA_DATA from a special Agc source (register/counter) seen", src as i64);
    }
    p
}

// ---- ACQUIRE_MEM (gfx10, 8 dwords): coher_cntl (cb/db actions), size lo/hi
// (256-byte units), base lo/hi (256-byte units), poll interval, gcr_cntl.
fn acquire_mem(cb: u64, compute: bool, engine: u32, cb_db_op: u32, gcr_cntl: u32, base: u64, size: u64, poll: u32) -> u64 {
    let (b, s) = if size == 0 || size == u64::MAX { (0, u64::MAX >> 8) } else { (base >> 8, size.div_ceil(256)) };
    emit(
        cb,
        &[hdr(op::ACQUIRE_MEM, 7, compute), cb_db_op | ((engine & 1) << 31), lo(s), hi(s) & 0xFF, lo(b), hi(b) & 0xFF, (poll / 40).min(0xFFFF), gcr_cntl & 0x7FFFF],
    )
}

fn cond_exec(cb: u64, compute: bool, addr: u64, n: u32) -> u64 {
    if n > 0x3FFF {
        return 0;
    }
    emit(cb, &[hdr(op::COND_EXEC, 4, compute), lo(addr) & !3, hi(addr), 0, n])
}

fn jump(cb: u64, compute: bool, chain: u32, cache_policy: u32, target: u64, size: u32) -> u64 {
    let control = (size & 0xF_FFFF) | ((chain & 1) << 20) | (1 << 23) | ((cache_policy & 3) << 28);
    emit(cb, &[hdr(op::INDIRECT_BUFFER, 3, compute), lo(target) & !3, hi(target), control])
}

/// `DS_DRAW_TRACE=<index count>` (diagnosis): the guest call chains of the
/// first 16 draw-builder calls with that index count.
fn draw_trace(what: &str, count: u32) {
    if !command_observation_allowed() {
        return;
    }
    use std::sync::atomic::{AtomicU32, Ordering};
    static WANT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    static LEFT: AtomicU32 = AtomicU32::new(16);
    let Some(want) = *WANT.get_or_init(|| std::env::var("DS_DRAW_TRACE").ok().and_then(|v| v.trim().parse().ok())) else { return };
    if count == want && LEFT.load(Ordering::Relaxed) > 0 && LEFT.fetch_sub(1, Ordering::Relaxed) > 0 {
        // On a fiber, also the guest stack above the call: the callers'
        // saved registers (the render item, geometry, ...).
        let stack = match crate::hle::libs::fiber::guest_stack_words(96) {
            Some(w) => format!("; guest stack: {}", w.iter().map(|v| format!("{v:x}")).collect::<Vec<_>>().join(" ")),
            None => String::new(),
        };
        crate::info!("agc: {what} count {count}: {}{stack}", crate::exception::current_guest_frames(16).join(" <- "));
    }
}

/// `DS_INDIRECT_TRACE=1`: each distinct guest call chain of the indirect
/// draw builders, once (up to 32), with the guest stack above the call;
/// only the first 20000 calls are unwound (the unwinding is slow).
fn indirect_trace(what: &str, offset: u32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: parking_lot::Mutex<Vec<String>> = parking_lot::Mutex::new(Vec::new());
    static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !*ON.get_or_init(|| std::env::var_os("DS_INDIRECT_TRACE").is_some())
        || CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 20_000
        || SEEN.lock().len() >= 32
    {
        return;
    }
    let frames = crate::exception::current_guest_frames(12);
    let key = frames.iter().take(6).cloned().collect::<Vec<_>>().join(" <- ");
    {
        let mut g = SEEN.lock();
        if g.len() >= 32 || g.contains(&key) {
            return;
        }
        g.push(key);
    }
    let stack = match crate::hle::libs::fiber::guest_stack_words(64) {
        Some(w) => format!("; guest stack: {}", w.iter().map(|v| format!("{v:x}")).collect::<Vec<_>>().join(" ")),
        None => String::new(),
    };
    crate::info!("agc: {what} offset {offset:#x}: {}{stack}", frames.join(" <- "));
}

// ---- EVENT_WRITE: dw1 = event_type | event_index<<8, as the title's libSceAgc `sceAgcDcbEventWrite` writes it (the module the
// game ships, read from its code): with `wide = (t & 0xFE) == 0x38` the packet is 16 bytes (header, dw1, address lo, address hi)
// when `wide` and 8 bytes (header, dw1) otherwise; for t <= 0x39, the partial flushes 0x07 (CS), 0x0F (VS) and 0x10 (PS) carry
// event index 4, PIXEL_PIPE_STAT_CONTROL and PIXEL_PIPE_STAT_DUMP (0x38, 0x39) carry index 1 and the address (address lo with its low
// three bits cleared, address hi), and every other event type is written as `t & 0x3F` with index 0 and no address: ZPASS_DONE
// (0x15), PIXEL_PIPE_STAT_RESET (0x3a), SAMPLE_PIPELINESTAT (0x1e) and the timestamp and cache events included. A value past 0x39
// is written as `t & 0x3F`, index 0, and carries the address when `wide`.
fn event_write_words(compute: bool, t: u32, addr: u64) -> ([u32; 4], usize) {
    let wide = t & 0xFE == 0x38;
    let (dw1, address) = match t {
        0x07 | 0x0F | 0x10 => (t | 4 << 8, wide),
        0x38 | 0x39 => (t | 1 << 8, true),
        _ => (t & 0x3F, wide),
    };
    if address {
        ([hdr(op::EVENT_WRITE, 3, compute), dw1, lo(addr) & !7, hi(addr)], 4)
    } else {
        ([hdr(op::EVENT_WRITE, 1, compute), dw1, 0, 0], 2)
    }
}

fn predication_words(condition: u32, operation: u32, wait: u32, addr: u64) -> [u32; 4] {
    [hdr(op::SET_PREDICATION, 3, DCB), ((condition & 1) << 8) | ((wait & 1) << 12) | ((operation & 7) << 16), lo(addr) & !0xF, hi(addr)]
}

fn event_write(cb: u64, compute: bool, t: u32, addr: u64) -> u64 {
    let (dw, n) = event_write_words(compute, t, addr);
    emit(cb, &dw[..n])
}

fn event_write_size(t: u32) -> u64 {
    if t & 0xFE == 0x38 { 16 } else { 8 }
}

// ---- RELEASE_MEM (gfx10, 8 dwords): event_cntl = event_type | index<<8 |
// gcr_cntl<<12 | cache_policy<<25; data_cntl = dst_sel<<16 | int_sel<<24 |
// data_sel<<29; addr lo/hi, data lo/hi, int ctx id.
#[allow(clippy::too_many_arguments)]
fn release_mem(cb: u64, compute: bool, action: u32, gcr: u32, dst: u32, cache_policy: u32, addr: u64, data_sel: u32, data: u64, gds_off: u32, gds_size: u32, int_sel: u32, ctx: u32) -> u64 {
    let action = action & 0x3F;
    let index = if action >= 0x2F { 6 } else { 5 };
    let data = if data_sel & 7 == 5 { (gds_off as u64 & 0xFFFF) | ((gds_size as u64 & 0xFFFF) << 16) } else { data };
    emit(
        cb,
        &[
            hdr(op::RELEASE_MEM, 7, compute),
            action | (index << 8) | ((gcr & 0xFFF) << 12) | ((cache_policy & 3) << 25),
            ((dst & 3) << 16) | ((int_sel & 7) << 24) | ((data_sel & 7) << 29),
            // Leave the address intact for the reader's width and alignment checks.
            lo(addr),
            hi(addr),
            lo(data),
            hi(data),
            ctx & 0x07FF_FFFF,
        ],
    )
}

fn set_reg(cb: u64, compute: bool, opcode: u32, r: u64) -> u64 {
    let (off, val) = split_reg(r);
    emit(cb, &[hdr(opcode, 2, compute), off & 0xFFFF, val])
}

fn set_regs_indirect(cb: u64, compute: bool, opcode: u32, regs: u64, n: u32) -> u64 {
    emit(cb, &[hdr(opcode, 3, compute), lo(regs), hi(regs), n])
}

/// One SET_*_REG packet per register (ShaderRegister array).
unsafe fn set_regs_direct(cb: u64, compute: bool, opcode: u32, regs: *const u32, n: u32) -> u64 {
    if n == 0 || regs.is_null() {
        return 0;
    }
    let mut v = Vec::with_capacity(3 * n as usize);
    for i in 0..n as usize {
        let (off, val) = unsafe { (*regs.add(2 * i), *regs.add(2 * i + 1)) };
        v.extend_from_slice(&[hdr(opcode, 2, compute), off & 0xFFFF, val]);
    }
    emit(cb, &v)
}

/// With `values` NULL the packet is reserved (values zeroed) for the title to
/// fill through its payload address (eboot+0x1d0a6e0 does this for user data).
unsafe fn set_reg_range(cb: u64, compute: bool, opcode: u32, offset: u32, values: *const u32, n: u32) -> u64 {
    if n == 0 || n > 0x3FF0 {
        return 0;
    }
    let mut v = vec![hdr(opcode, 1 + n, compute), offset & 0xFFFF];
    if values.is_null() {
        v.resize(2 + n as usize, 0);
    } else {
        v.extend_from_slice(unsafe { std::slice::from_raw_parts(values, n as usize) });
    }
    let packet = emit(cb, &v);
    if values.is_null() && opcode == op::SET_SH_REG && command_observation_allowed()
        && crate::gpu::native_pass::witnesses_active()
    {
        crate::gpu::native_pass::reserve_sh_values(packet, n);
    }
    packet
}

/// Patch helpers receive the packet address returned by a writer.
unsafe fn dw(cmd: u64, i: u64) -> *mut u32 {
    (cmd + 4 * i) as *mut u32
}

fn payload_dwords(header: u32) -> u64 {
    ((header >> 16) & 0x3FFF) as u64 + 1
}

/// Packet size in dwords from a type-3 (or type-2 filler) header.
fn packet_dwords(header: u32) -> u64 {
    match header >> 30 {
        3 if (header >> 16) & 0x3FFF == 0x3FFF => 1, // header-only NOP
        3 => 1 + payload_dwords(header),
        _ => 1,
    }
}

/// Context state operation sizes in dwords (Clear 5, Push/Pop 27, PushClear
/// 32; per public sources).
fn context_state_dwords(operation: u32) -> u32 {
    match operation {
        0 => 5,
        1 | 2 => 27,
        3 => 32,
        _ => 0,
    }
}

const OK: i32 = 0;
const ERR_INVALID: i32 = 0x8A6C_0001u32 as i32;

#[inline(never)]
fn packet_edit(cmd: u64, offset: u64, op: u64, before: &[u64], after: &[u64]) {
    let Some(dest) = cmd.checked_add(offset) else { return };
    let bytes = after.len() as u64 * 4;
    if dest.checked_add(bytes).is_none() {
        return;
    }
    let before = obs::words(0, code::words::PATCH_BEFORE, before);
    let after = obs::words(0, code::words::PATCH_AFTER, after);
    obs::emit(Tag::Patch, 0, [cmd, U, dest, U, bytes, op,
        if before == 0 { U } else { before }, if after == 0 { U } else { after }]);
}

fn stamp_field(address: bool) -> crate::gpu::native_pass::clip::stamp::PatchField {
    use crate::gpu::native_pass::clip::stamp::PatchField;
    if address { PatchField::Address } else { PatchField::Count }
}

/// The clip stamp journals the title's in-place patch of a 0x9F header with the words it left (never the amount
/// added), in game order. `armed` is the stamp bit of the gate word `patch_mode_stamp` already loaded: stamp off
/// means no further load here, and the epoch is read only when the bit is set.
#[inline(always)]
fn stamp_patch(armed: bool, cmd: u64, field: crate::gpu::native_pass::clip::stamp::PatchField, words: [u32; 2]) {
    use crate::gpu::native_pass::clip::stamp;
    if !armed { return; }
    let epoch = stamp::epoch();
    if epoch != 0 { stamp::patch_header(epoch, cmd, field, words); }
}

#[inline(always)]
unsafe fn patch_reg_addr(cmd: u64, regs: u64) -> i32 {
    if cmd == 0 {
        return ERR_INVALID;
    }
    let diagnostics = command_observation_allowed();
    let observe = diagnostics && obs::capture(obs::group::PACKETS);
    let before = if observe { upper::pair32(cmd, 4) } else { (U, U) };
    let (low, high) = (lo(regs), hi(regs));
    use crate::gpu::native_pass::{WriterKind, patch_mode_stamp, handover::{WriteOp, prepare_write}};
    let address = cmd.saturating_add(4);
    let (handover, armed) = if diagnostics { patch_mode_stamp(address, 8, WriterKind::RegAddr) } else { (false, false) };
    let write = if handover {
        prepare_write(None, address, 8, WriteOp::Address)
    } else {
        None
    };
    unsafe {
        *dw(cmd, 1) = low;
        *dw(cmd, 2) = high;
    }
    if let Some(write) = write { write.complete(); }
    stamp_patch(armed, cmd, stamp_field(true), [low, high]);
    if observe {
        packet_edit(cmd, 4, code::patch::REG_ADDRESS, &[before.0, before.1], &[u64::from(low), u64::from(high)]);
    }
    OK
}

#[inline(always)]
unsafe fn patch_reg_count(cmd: u64, n: u32, add: bool) -> i32 {
    if cmd == 0 {
        return ERR_INVALID;
    }
    let diagnostics = command_observation_allowed();
    let observe = diagnostics && obs::capture(obs::group::PACKETS);
    use crate::gpu::native_pass::{WriterKind, patch_mode_stamp, handover::{WriteOp, prepare_write}};
    let address = cmd.saturating_add(12);
    let (handover, armed) = if diagnostics { patch_mode_stamp(address, 4, WriterKind::RegCount) } else { (false, false) };
    let write = if handover {
        let operation = if add { WriteOp::CountAdd } else { WriteOp::CountSet };
        prepare_write(None, address, 4, operation)
    } else {
        None
    };
    if add {
        let p = unsafe { dw(cmd, 3) };
        let before = unsafe { *p };
        let after = before + n;
        unsafe { *p = after };
        if let Some(write) = write { write.complete(); }
        stamp_patch(armed, cmd, stamp_field(false), [after, 0]);
        if observe {
            packet_edit(cmd, 12, code::patch::REG_ADD, &[u64::from(before)], &[u64::from(after)]);
        }
    } else {
        let before = if observe { upper::read32(cmd, 12) } else { U };
        unsafe { *dw(cmd, 3) = n };
        if let Some(write) = write { write.complete(); }
        stamp_patch(armed, cmd, stamp_field(false), [n, 0]);
        if observe {
            packet_edit(cmd, 12, code::patch::REG_COUNT, &[before], &[u64::from(n)]);
        }
    }
    OK
}

#[inline(always)]
unsafe fn write_predication(packet: u64, predicate: u32, observe: bool) -> u32 {
    let p = unsafe { dw(packet, 0) };
    let before = unsafe { *p };
    if before >> 30 != 3 {
        return before;
    }
    let after = (before & !1) | (predicate & 1);
    unsafe { *p = after };
    if observe {
        packet_edit(packet, 0, code::patch::PREDICATION, &[u64::from(before)], &[u64::from(after)]);
    }
    after
}

fn payload_query(addr: u64, size: u64) {
    obs::emit(Tag::Gap, 0, [code::upper::PAYLOAD_WRITE_UNPROVEN, U, code::kind::SIDE_EFFECT, U, U, addr, size, 1]);
}

sysv! {
    // ---- queue reset / pipeline sync
    fn sceAgcDcbResetQueue(cb: u64, operation: u32, state: u32) -> u64 {
        emit(cb, &[hdr(op::CLEAR_STATE, 1, DCB), state & 0xF])
    }
    fn sceAgcAcbResetQueue(cb: u64, operation: u32) -> u64 {
        private(cb, ACB, pop::ACB_RESET, &[operation])
    }
    fn sceAgcDcbStallCommandBufferParser(cb: u64) -> u64 { emit(cb, &[hdr(op::PFP_SYNC_ME, 1, DCB), 0]) }
    fn sceAgcDcbStallCommandBufferParserGetSize() -> u64 { 8 }
    fn sceAgcDcbContextStateOpGetSize(operation: u32) -> u64 { 4 * context_state_dwords(operation) as u64 }
    /// Unnamed export qj7QZpgr9Uw (context state operation; role per public sources,
    /// consistent with the title's call at eboot+0x1d225b8): one private
    /// packet of the documented size. 0 clear, 1 push, 2 pop, 3 push + clear.
    fn ds_agc_dcb_context_state_op(cb: u64, operation: u32) -> u64 {
        let n = context_state_dwords(operation);
        if n == 0 { return 0; }
        let mut v = vec![0u32; n as usize];
        v[0] = hdr(op::NOP, n - 1, DCB);
        v[1] = DS_MAGIC;
        v[2] = pop::CONTEXT_STATE;
        v[3] = operation;
        emit(cb, &v)
    }

    // ---- display synchronisation and workloads
    fn sceAgcDcbWaitUntilSafeForRendering(cb: u64, handle: u32, index: u32) -> u64 {
        private(cb, DCB, pop::WAIT_SAFE_FOR_RENDERING, &[handle, index])
    }
    fn sceAgcAcbWaitUntilSafeForRendering(cb: u64, handle: u32, index: u32) -> u64 {
        private(cb, ACB, pop::WAIT_SAFE_FOR_RENDERING, &[handle, index])
    }
    fn sceAgcDcbSetFlip(cb: u64, handle: u32, index: i32, mode: u32, arg: i64) -> u64 {
        private(cb, DCB, pop::FLIP, &[handle, index as u32, mode, lo(arg as u64), hi(arg as u64)])
    }
    fn sceAgcAcbSetFlip(cb: u64, handle: u32, index: i32, mode: u32, arg: i64) -> u64 {
        private(cb, ACB, pop::FLIP, &[handle, index as u32, mode, lo(arg as u64), hi(arg as u64)])
    }
    fn sceAgcDcbSetWorkloadsActive(cb: u64, stream: u32, ids: *const u32, count: u32) -> u64 {
        let mut a = vec![stream, count];
        if !ids.is_null() { a.extend_from_slice(std::slice::from_raw_parts(ids, count.min(64) as usize)); }
        private(cb, DCB, pop::WORKLOADS_ACTIVE, &a)
    }
    fn sceAgcAcbSetWorkloadsActive(cb: u64, stream: u32, ids: *const u32, count: u32) -> u64 {
        let mut a = vec![stream, count];
        if !ids.is_null() { a.extend_from_slice(std::slice::from_raw_parts(ids, count.min(64) as usize)); }
        private(cb, ACB, pop::WORKLOADS_ACTIVE, &a)
    }
    fn sceAgcDcbSetWorkloadComplete(cb: u64, stream: u32, id: u32) -> u64 {
        private(cb, DCB, pop::WORKLOAD_COMPLETE, &[stream, id])
    }
    fn sceAgcAcbSetWorkloadComplete(cb: u64, stream: u32, id: u32) -> u64 {
        private(cb, ACB, pop::WORKLOAD_COMPLETE, &[stream, id])
    }

    // ---- debug markers
    fn sceAgcDcbPushMarker(cb: u64, s: *const u8, color: u32) -> u64 { marker(cb, DCB, pop::PUSH_MARKER, s, color) }
    fn sceAgcDcbSetMarker(cb: u64, s: *const u8, color: u32) -> u64 { marker(cb, DCB, pop::SET_MARKER, s, color) }
    fn sceAgcDcbPopMarker(cb: u64) -> u64 { private(cb, DCB, pop::POP_MARKER, &[]) }
    fn sceAgcAcbPushMarker(cb: u64, s: *const u8, color: u32) -> u64 { marker(cb, ACB, pop::PUSH_MARKER, s, color) }
    fn sceAgcAcbSetMarker(cb: u64, s: *const u8, color: u32) -> u64 { marker(cb, ACB, pop::SET_MARKER, s, color) }
    fn sceAgcAcbPopMarker(cb: u64) -> u64 { private(cb, ACB, pop::POP_MARKER, &[]) }

    // ---- registers
    fn sceAgcDcbSetCxRegisterDirect(cb: u64, r: u64) -> u64 { set_reg(cb, DCB, op::SET_CONTEXT_REG, r) }
    fn sceAgcDcbSetCxRegisterDirectGetSize() -> u64 { 12 }
    fn sceAgcDcbSetShRegisterDirect(cb: u64, r: u64) -> u64 { set_reg(cb, DCB, op::SET_SH_REG, r) }
    fn sceAgcDcbSetShRegisterDirectGetSize() -> u64 { 12 }
    fn sceAgcDcbSetUcRegisterDirect(cb: u64, r: u64) -> u64 { set_reg(cb, DCB, op::SET_UCONFIG_REG, r) }
    fn sceAgcDcbSetUcRegisterDirectGetSize() -> u64 { 12 }
    fn sceAgcDcbSetCxRegistersIndirect(cb: u64, regs: u64, n: u32) -> u64 { set_regs_indirect(cb, DCB, op::LOAD_CONTEXT_REG_INDEX, regs, n) }
    fn sceAgcDcbSetCxRegistersIndirectGetSize() -> u64 { 16 }
    fn sceAgcDcbSetShRegistersIndirect(cb: u64, regs: u64, n: u32) -> u64 { set_regs_indirect(cb, DCB, op::LOAD_SH_REG_INDEX, regs, n) }
    fn sceAgcDcbSetShRegistersIndirectGetSize() -> u64 { 16 }
    fn sceAgcDcbSetUcRegistersIndirect(cb: u64, regs: u64, n: u32) -> u64 { set_regs_indirect(cb, DCB, op::LOAD_UCONFIG_REG, regs, n) }
    fn sceAgcDcbSetUcRegistersIndirectGetSize() -> u64 { 16 }
    fn sceAgcCbSetShRegisterRangeDirect(cb: u64, offset: u32, values: *const u32, n: u32) -> u64 { set_reg_range(cb, DCB, op::SET_SH_REG, offset, values, n) }
    fn sceAgcCbSetShRegisterRangeDirectGetSize(n: u32) -> u64 { 8 + 4 * n as u64 }
    fn sceAgcCbSetUcRegisterRangeDirect(cb: u64, offset: u32, values: *const u32, n: u32) -> u64 { set_reg_range(cb, DCB, op::SET_UCONFIG_REG, offset, values, n) }
    fn sceAgcCbSetUcRegisterRangeDirectGetSize(n: u32) -> u64 { 8 + 4 * n as u64 }
    fn sceAgcCbSetShRegistersDirect(cb: u64, regs: *const u32, n: u32) -> u64 { set_regs_direct(cb, DCB, op::SET_SH_REG, regs, n) }
    fn sceAgcCbSetShRegistersDirectGetSize(n: u32) -> u64 { 12 * n as u64 }
    fn sceAgcCbSetUcRegistersDirect(cb: u64, regs: *const u32, n: u32) -> u64 { set_regs_direct(cb, DCB, op::SET_UCONFIG_REG, regs, n) }
    fn sceAgcCbSetUcRegistersDirectGetSize(n: u32) -> u64 { 12 * n as u64 }

    fn sceAgcSetCxRegIndirectPatchSetAddress(cmd: u64, regs: u64) -> i32 { patch_reg_addr(cmd, regs) }
    fn sceAgcSetShRegIndirectPatchSetAddress(cmd: u64, regs: u64) -> i32 { patch_reg_addr(cmd, regs) }
    fn sceAgcSetUcRegIndirectPatchSetAddress(cmd: u64, regs: u64) -> i32 { patch_reg_addr(cmd, regs) }
    fn sceAgcSetCxRegIndirectPatchSetNumRegisters(cmd: u64, n: u32) -> i32 { patch_reg_count(cmd, n, false) }
    fn sceAgcSetShRegIndirectPatchSetNumRegisters(cmd: u64, n: u32) -> i32 { patch_reg_count(cmd, n, false) }
    fn sceAgcSetUcRegIndirectPatchSetNumRegisters(cmd: u64, n: u32) -> i32 { patch_reg_count(cmd, n, false) }
    fn sceAgcSetCxRegIndirectPatchAddRegisters(cmd: u64, n: u32) -> i32 { patch_reg_count(cmd, n, true) }
    fn sceAgcSetShRegIndirectPatchAddRegisters(cmd: u64, n: u32) -> i32 { patch_reg_count(cmd, n, true) }
    fn sceAgcSetUcRegIndirectPatchAddRegisters(cmd: u64, n: u32) -> i32 { patch_reg_count(cmd, n, true) }

    // ---- index state and draws
    /// gfx9+ form: SET_UCONFIG_REG_INDEX (index 2) on VGT_INDEX_TYPE.
    fn sceAgcDcbSetIndexSize(cb: u64, size: u32, cache_policy: u32) -> u64 {
        let v = (size & 3) | ((cache_policy & 3) << 6);
        note_index_type(emit(cb, &[hdr(op::SET_UCONFIG_REG_INDEX, 2, DCB), (2 << 28) | REG_VGT_INDEX_TYPE, v]), cb, v)
    }
    fn sceAgcDcbSetIndexSizeGetSize() -> u64 { 12 }
    /// Unnamed export -KRzWekV120: VGT_INDEX_TYPE with index type, buffer
    /// access policy and instance packing (field placement per public sources;
    /// called at eboot+0x9145c0).
    fn ds_agc_dcb_set_index_type(cb: u64, index_type: u32, policy: u32, disable_packing: u32) -> u64 {
        let v = (index_type & 3) | ((policy & 3) << 6) | ((disable_packing & 1) << 14);
        note_index_type(emit(cb, &[hdr(op::SET_UCONFIG_REG_INDEX, 2, DCB), (2 << 28) | REG_VGT_INDEX_TYPE, v]), cb, v)
    }
    fn sceAgcDcbSetIndexBuffer(cb: u64, addr: u64) -> u64 {
        let addr = crate::gpu::desc::index_buffer_address(addr);
        emit(cb, &[hdr(op::INDEX_BASE, 2, DCB), lo(addr), hi(addr)])
    }
    fn sceAgcDcbSetIndexBufferGetSize() -> u64 { 12 }
    fn sceAgcDcbSetIndexCount(cb: u64, n: u32) -> u64 { emit(cb, &[hdr(op::INDEX_BUFFER_SIZE, 1, DCB), n]) }
    fn sceAgcDcbSetIndexCountGetSize() -> u64 { 8 }
    fn sceAgcDcbSetNumInstances(cb: u64, n: u32) -> u64 { emit(cb, &[hdr(op::NUM_INSTANCES, 1, DCB), n]) }
    fn sceAgcDcbSetNumInstancesGetSize() -> u64 { 8 }
    fn sceAgcDcbDrawIndex(cb: u64, count: u32, addr: u64, modifier: u64) -> u64 {
        draw_trace("DrawIndex", count);
        let [max_size, index_lo, index_hi, count, initiator] = multi_instanced::draw_index_2(count, addr, draw_initiator(modifier, 0));
        site_bound(emit(cb, &[hdr(op::DRAW_INDEX_2, 5, DCB), max_size, index_lo, index_hi, count, initiator]))
    }
    fn sceAgcDcbDrawIndexGetSize() -> u64 { 24 }
    fn sceAgcDcbDrawIndexAuto(cb: u64, count: u32, modifier: u64) -> u64 {
        site_bound(feed_bound(emit(cb, &[hdr(op::DRAW_INDEX_AUTO, 2, DCB), count, draw_initiator(modifier, 2)]), cb, 0, count, 0))
    }
    fn sceAgcDcbDrawIndexAutoGetSize() -> u64 { 12 }
    fn sceAgcDcbDrawIndexOffset(cb: u64, offset: u32, count: u32, modifier: u64) -> u64 {
        draw_trace("DrawIndexOffset", count);
        site_bound(feed_bound(emit(cb, &[hdr(op::DRAW_INDEX_OFFSET_2, 4, DCB), offset.wrapping_add(count), offset, count, draw_initiator(modifier, 0)]), cb, 2, count, offset))
    }
    fn sceAgcDcbDrawIndexOffsetGetSize() -> u64 { 20 }
    /// The arguments are the SysV order the title's own guard passes (cb rdi, count esi, index address rdx, ids table rcx, instances r8d,
    /// modifier r9: the guard at eboot +0x1d0b120 tests `r9d` for the modifier's top three bits, as the other draw guards test theirs).
    /// The modifier is the draw initiator exactly as `sceAgcDcbDrawIndex` makes it (DMA index source, select 0), so the reader hands the
    /// draw to the consumer that draws DRAW_INDEX_2. Packet: [NOP header, DS_MAGIC, op, count, address lo, hi, ids lo, hi, instances, initiator].
    fn sceAgcDcbDrawIndexMultiInstanced(cb: u64, count: u32, addr: u64, ids: u64, instances: u32, modifier: u64) -> u64 {
        draw_trace("DrawIndexMultiInstanced", count);
        let draw = multi_instanced::MultiInstanced { count, index: addr, ids, instances, initiator: draw_initiator(modifier, 0) };
        site_bound(private(cb, DCB, pop::DRAW_INDEX_MULTI_INSTANCED, &draw.args()))
    }
    /// 10 dwords: the NOP header, the magic, the operation and seven arguments.
    fn sceAgcDcbDrawIndexMultiInstancedGetSize() -> u64 { 40 }
    /// SET_BASE base_index 1 = draw-indirect arguments (shader_type selects
    /// graphics/compute; compute uses index 2 here).
    fn sceAgcDcbSetBaseIndirectArgs(cb: u64, shader_type: u32, addr: u64) -> u64 {
        let compute = shader_type == 1;
        emit(cb, &[hdr(op::SET_BASE, 3, compute), if compute { 2 } else { 1 }, lo(addr), hi(addr)])
    }
    fn sceAgcDcbDrawIndexIndirect(cb: u64, offset: u32, modifier: u64) -> u64 {
        draw_index_indirect(cb, offset, modifier)
    }
    fn draw_index_indirect_identified(cb: u64, offset: u32, modifier: u64, bit: u64, guest_rbp: u64) -> u64 {
        let packet = draw_index_indirect(cb, offset, modifier);
        if packet != 0 {
            crate::gpu::native_pass::indexed_issue(cb, packet, bit, guest_rbp, offset, modifier);
        }
        packet
    }
    fn sceAgcDcbDrawIndexIndirectGetSize() -> u64 { 20 }
    fn sceAgcDcbDrawIndirect(cb: u64, offset: u32, modifier: u64) -> u64 {
        site_bound(feed_bound(emit(cb, &[hdr(op::DRAW_INDIRECT, 4, DCB), offset, 0, INDIRECT_START_INSTANCE_NO_REGISTER, draw_initiator(modifier, 2)]), cb, 3, 0, offset))
    }
    fn sceAgcDcbDrawIndirectGetSize() -> u64 { 20 }
    /// DRAW_INDIRECT_MULTI: offset, base vtx loc, start inst loc, flags
    /// (count_indirect_enable bit 30), count, count addr lo/hi, stride, initiator.
    fn sceAgcDcbDrawIndirectMulti(cb: u64, offset: u32, count_indirect: u32, max_count: u32, count_addr: u64, stride: u32, modifier: u64) -> u64 {
        site_bound(emit(cb, &[hdr(op::DRAW_INDIRECT_MULTI, 9, DCB), offset, 0, INDIRECT_START_INSTANCE_NO_REGISTER, (count_indirect & 1) << 30, max_count, lo(count_addr), hi(count_addr), stride, draw_initiator(modifier, 2)]))
    }
    fn sceAgcDcbDrawIndirectMultiGetSize() -> u64 { 40 }
    fn sceAgcDcbDrawIndexIndirectMulti(cb: u64, offset: u32, count_indirect: u32, max_count: u32, count_addr: u64, stride: u32, modifier: u64) -> u64 {
        if command_observation_allowed() {
            indirect_trace("DrawIndexIndirectMulti", offset);
        }
        site_bound(feed_bound(emit(cb, &[hdr(op::DRAW_INDEX_INDIRECT_MULTI, 9, DCB), offset, 0, INDIRECT_START_INSTANCE_NO_REGISTER, (count_indirect & 1) << 30, max_count, lo(count_addr), hi(count_addr), stride, draw_initiator(modifier, 0)]), cb, 5, 0, offset))
    }
    fn sceAgcDcbDrawIndexIndirectMultiGetSize() -> u64 { 40 }

    // ---- dispatches
    fn sceAgcCbDispatch(cb: u64, x: u32, y: u32, z: u32, modifier: u32) -> u64 {
        if command_observation_allowed() && emit_census() {
            EMITS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        dispatch_site_bound(emit(cb, &[hdr(op::DISPATCH_DIRECT, 4, ACB), x, y, z, dispatch_initiator(modifier)]))
    }
    fn sceAgcCbDispatchGetSize() -> u64 { 20 }
    fn sceAgcDcbDispatchIndirect(cb: u64, offset: u32, flags: u32) -> u64 {
        dispatch_site_bound(emit(cb, &[hdr(op::DISPATCH_INDIRECT, 2, ACB), offset, dispatch_initiator(flags)]))
    }
    fn sceAgcDcbDispatchIndirectGetSize() -> u64 { 12 }
    /// Compute queues take the argument address in the packet.
    fn sceAgcAcbDispatchIndirect(cb: u64, args: u64, modifier: u32) -> u64 {
        dispatch_site_bound(emit(cb, &[hdr(op::DISPATCH_INDIRECT, 3, ACB), lo(args), hi(args), dispatch_initiator(modifier)]))
    }
    fn sceAgcAcbDispatchIndirectGetSize() -> u64 { 16 }

    // ---- events, caches and synchronisation
    fn sceAgcDcbEventWrite(cb: u64, t: u32, addr: u64) -> u64 { event_write(cb, DCB, t, addr) }
    fn sceAgcDcbEventWriteGetSize(t: u32) -> u64 { event_write_size(t) }
    fn sceAgcAcbEventWrite(cb: u64, t: u32, addr: u64) -> u64 { event_write(cb, ACB, t, addr) }
    fn sceAgcAcbEventWriteGetSize(t: u32) -> u64 { event_write_size(t) }
    fn sceAgcDcbAcquireMem(cb: u64, engine: u32, cb_db_op: u32, gcr_cntl: u32, base: u64, size: u64, poll: u32) -> u64 {
        acquire_mem(cb, DCB, engine, cb_db_op, gcr_cntl, base, size, poll)
    }
    fn sceAgcDcbAcquireMemGetSize() -> u64 { 32 }
    fn sceAgcAcbAcquireMem(cb: u64, gcr_cntl: u32, base: u64, size: u64, poll: u32) -> u64 {
        acquire_mem(cb, ACB, 0, 0, gcr_cntl, base, size, poll)
    }
    fn sceAgcAcbAcquireMemGetSize() -> u64 { 32 }
    #[allow(clippy::too_many_arguments)]
    fn sceAgcCbReleaseMem(cb: u64, action: u32, gcr: u32, dst: u32, cache_policy: u32, addr: u64, data_sel: u32, data: u64, gds_off: u32, gds_size: u32, int_sel: u32, ctx: u32) -> u64 {
        release_mem(cb, DCB, action, gcr, dst, cache_policy, addr, data_sel, data, gds_off, gds_size, int_sel, ctx)
    }
    fn sceAgcCbReleaseMemGetSize() -> u64 { 32 }
    fn sceAgcCbQueueEndOfPipeActionGetSize() -> u64 { 32 }
    fn sceAgcQueueEndOfPipeActionPatchAddress(cmd: u64, label: u64) -> i32 { if cmd == 0 { return ERR_INVALID; } *dw(cmd, 3) = lo(label) & !3; *dw(cmd, 4) = hi(label); OK }
    fn sceAgcQueueEndOfPipeActionPatchData(cmd: u64, data: u64) -> i32 { if cmd == 0 { return ERR_INVALID; } *dw(cmd, 5) = lo(data); *dw(cmd, 6) = hi(data); OK }

    fn sceAgcDcbWaitRegMem(cb: u64, size: u32, func: u32, engine: u32, cache_policy: u32, addr: u64, reference: u64, mask: u64, poll: u32) -> u64 {
        wait_reg_mem(cb, DCB, size, func, engine, cache_policy, addr, reference, mask, poll)
    }
    fn sceAgcDcbWaitOnAddressGetSize(size: u32) -> u64 { wait_size_bytes(size) }
    fn sceAgcAcbWaitRegMem(cb: u64, size: u32, func: u32, cache_policy: u32, addr: u64, reference: u64, mask: u64, poll: u32) -> u64 {
        wait_reg_mem(cb, ACB, size, func, 0, cache_policy, addr, reference, mask, poll)
    }
    fn sceAgcAcbWaitOnAddressGetSize(size: u32) -> u64 { wait_size_bytes(size) }
    fn sceAgcWaitRegMemPatchAddress(cmd: u64, addr: u64) -> i32 { if cmd == 0 { return ERR_INVALID; } *dw(cmd, 2) = lo(addr) & !3; *dw(cmd, 3) = hi(addr); OK }
    fn sceAgcWaitRegMemPatchReference(cmd: u64, reference: u64) -> i32 {
        if cmd == 0 { return ERR_INVALID; }
        *dw(cmd, 4) = lo(reference);
        if (*dw(cmd, 0) >> 8) & 0xFF == op::WAIT_REG_MEM64 { *dw(cmd, 5) = hi(reference); }
        OK
    }

    fn sceAgcDcbCondExec(cb: u64, addr: u64, n: u32) -> u64 { cond_exec(cb, DCB, addr, n) }
    fn sceAgcDcbCondExecGetSize() -> u64 { 20 }
    fn sceAgcAcbCondExec(cb: u64, addr: u64, n: u32) -> u64 { cond_exec(cb, ACB, addr, n) }
    fn sceAgcAcbCondExecGetSize() -> u64 { 20 }
    /// End = first dword after the conditional block.
    fn sceAgcCondExecPatchSetEnd(cmd: u64, end: u64) -> i32 {
        if cmd == 0 || end < cmd + 20 { return ERR_INVALID; }
        *dw(cmd, 4) = ((end - (cmd + 20)) / 4) as u32;
        OK
    }
    fn sceAgcCondExecPatchSetCommandAddress(cmd: u64, addr: u64) -> i32 { if cmd == 0 { return ERR_INVALID; } *dw(cmd, 1) = lo(addr) & !3; *dw(cmd, 2) = hi(addr); OK }

    // ---- predication
    /// SET_PREDICATION: control (pred_op<<16 | wait<<12 | condition<<8), addr lo (low four bits cleared), addr hi: four dwords with
    /// the header, as the title's libSceAgc `sceAgcDcbSetPredication` writes them (read from its code: header 0xC0022000, no fourth
    /// payload dword). The last argument is not written anywhere.
    fn sceAgcDcbSetPredication(cb: u64, condition: u32, operation: u32, wait: u32, addr: u64, _unused: u32) -> u64 {
        emit(cb, &predication_words(condition, operation, wait, addr))
    }
    fn sceAgcSetPacketPredication(packet: u64, predicate: u32) -> i32 {
        if packet == 0 { return ERR_INVALID; }
        let observe = command_observation_allowed() && obs::capture(obs::group::PACKETS);
        write_predication(packet, predicate, observe);
        OK
    }
    fn sceAgcSetRangePredication(start: u64, end: u64, predicate: u32) -> i32 {
        if start == 0 || end < start { return ERR_INVALID; }
        let observe = command_observation_allowed() && obs::capture(obs::group::PACKETS);
        let mut p = start;
        while p < end {
            let h = write_predication(p, predicate, observe);
            p += 4 * packet_dwords(h);
        }
        OK
    }

    // ---- memory writes and copies
    fn sceAgcDcbWriteData(cb: u64, dst: u32, cache_policy: u32, addr: u64, data: *const u32, n: u32, increment: u32, confirm: u32) -> u64 {
        write_data(cb, DCB, dst, cache_policy, addr, data, n, increment, confirm)
    }
    fn sceAgcDcbWriteDataGetSize(n: u32) -> u64 { 16 + 4 * n as u64 }
    fn sceAgcAcbWriteData(cb: u64, dst: u32, cache_policy: u32, addr: u64, data: *const u32, n: u32, increment: u32, confirm: u32) -> u64 {
        write_data(cb, ACB, dst, cache_policy, addr, data, n, increment, confirm)
    }
    fn sceAgcAcbWriteDataGetSize(n: u32) -> u64 { 16 + 4 * n as u64 }
    fn sceAgcWriteDataPatchSetAddressOrOffset(cmd: u64, addr: u64) -> i32 { if cmd == 0 { return ERR_INVALID; } *dw(cmd, 2) = lo(addr); *dw(cmd, 3) = hi(addr); OK }
    fn sceAgcWriteDataPatchSetDst(cmd: u64, dst: u32) -> i32 {
        if cmd == 0 { return ERR_INVALID; }
        let (sel, engine) = agc_sel(dst);
        let c = dw(cmd, 1);
        *c = (*c & !(0xF00 | (1 << 30))) | (sel << 8) | (engine << 30);
        OK
    }

    fn sceAgcDcbCopyData(cb: u64, dst: u32, dst_cp: u32, dst_addr: u64, src: u32, src_cp: u32, src_v: u64, item_size: u32, confirm: u32) -> u64 {
        copy_data(cb, DCB, dst, dst_cp, dst_addr, src, src_cp, src_v, item_size, confirm)
    }
    fn sceAgcDcbCopyDataGetSize() -> u64 { 24 }
    fn sceAgcAcbCopyData(cb: u64, dst: u32, dst_cp: u32, dst_addr: u64, src: u32, src_cp: u32, src_v: u64, item_size: u32, confirm: u32) -> u64 {
        copy_data(cb, ACB, dst, dst_cp, dst_addr, src, src_cp, src_v, item_size, confirm)
    }
    fn sceAgcAcbCopyDataGetSize() -> u64 { 24 }

    #[allow(clippy::too_many_arguments)]
    fn sceAgcDcbDmaData(cb: u64, engine: u32, dst: u32, dst_cp: u32, dst_v: u64, src: u32, src_cp: u32, src_v: u64, bytes: u32, wait_prev: u32, confirm: u32, block: u32) -> u64 {
        dma_data(cb, DCB, engine, dst, dst_cp, dst_v, src, src_cp, src_v, bytes, wait_prev, confirm, block)
    }
    fn sceAgcDcbDmaDataGetSize() -> u64 { 28 }
    #[allow(clippy::too_many_arguments)]
    fn sceAgcAcbDmaData(cb: u64, dst: u32, dst_cp: u32, dst_v: u64, src: u32, src_cp: u32, src_v: u64, bytes: u32, wait_prev: u32, confirm: u32) -> u64 {
        dma_data(cb, ACB, 0, dst, dst_cp, dst_v, src, src_cp, src_v, bytes, wait_prev, confirm, 0)
    }
    fn sceAgcAcbDmaDataGetSize() -> u64 { 28 }
    fn sceAgcDmaDataPatchSetDstAddressOrOffset(cmd: u64, v: u64) -> i32 { if cmd == 0 { return ERR_INVALID; } *dw(cmd, 4) = lo(v); *dw(cmd, 5) = hi(v); OK }
    fn sceAgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate(cmd: u64, v: u64) -> i32 { if cmd == 0 { return ERR_INVALID; } *dw(cmd, 2) = lo(v); *dw(cmd, 3) = hi(v); OK }

    // ---- control flow
    /// mode 1 = chain (continue in the target), 0 = call and return.
    fn sceAgcDcbJump(cb: u64, mode: u32, cache_policy: u32, target: u64, size: u32) -> u64 { jump(cb, DCB, mode, cache_policy, target, size) }
    fn sceAgcDcbJumpGetSize() -> u64 { 16 }
    fn sceAgcAcbJump(cb: u64, cache_policy: u32, target: u64, size: u32) -> u64 { jump(cb, ACB, 1, cache_policy, target, size) }
    fn sceAgcAcbJumpGetSize() -> u64 { 16 }
    /// REWIND: the parser waits until bit 31 (valid) is set, then refetches.
    fn sceAgcDcbRewind(cb: u64, state: u32) -> u64 { emit(cb, &[hdr(op::REWIND, 1, DCB), (state & 1) << 31]) }
    fn sceAgcDcbRewindGetSize() -> u64 { 8 }
    fn sceAgcAcbRewind(cb: u64, state: u32) -> u64 { emit(cb, &[hdr(op::REWIND, 1, ACB), (state & 1) << 31]) }
    fn sceAgcAcbRewindGetSize() -> u64 { 8 }
    fn sceAgcRewindPatchSetRewindState(cmd: u64, state: u32) -> i32 { if cmd == 0 { return ERR_INVALID; } *dw(cmd, 1) = (state & 1) << 31; OK }
    #[allow(clippy::too_many_arguments)]
    fn sceAgcCbBranch(cb: u64, mode: u32, func: u32, cmp: u64, mask: u64, reference: u64, cp1: u32, b1: u64, s1: u32, cp2: u32, b2: u64, s2: u32) -> u64 {
        private(cb, DCB, pop::BRANCH, &[
            (mode & 3) | ((func & 7) << 8), lo(cmp) & !7, hi(cmp), lo(mask), hi(mask), lo(reference), hi(reference),
            lo(b1) & !3, hi(b1), (s1 & 0xF_FFFF) | ((cp1 & 3) << 28), lo(b2) & !3, hi(b2), (s2 & 0xF_FFFF) | ((cp2 & 3) << 28),
        ])
    }
    fn sceAgcCbBranchGetSize() -> u64 { 16 * 4 }
    fn sceAgcCbNop(cb: u64, n: u32) -> u64 {
        match n {
            0 => 0,
            1 => emit(cb, &[hdr(op::NOP, 1, DCB) | 0x3FFF_0000]),
            _ => {
                let mut v = vec![0u32; n as usize];
                v[0] = hdr(op::NOP, n - 1, DCB);
                emit(cb, &v)
            }
        }
    }
    fn sceAgcCbNopGetSize(n: u32) -> u64 { 4 * n as u64 }

    // ---- statistics
    fn sceAgcDcbGetLodStats(cb: u64, cache_policy: u32, buffer: u64, size: u32, reset_count: u32, force_reset: u32, report_and_reset: u32, interval: u32) -> u64 {
        let flags = ((cache_policy & 3) << 28) | ((report_and_reset & 1) << 19) | ((force_reset & 1) << 18) | ((reset_count & 0xFF) << 10) | ((interval & 0xFF) << 2);
        private(cb, DCB, pop::LOD_STATS, &[lo(buffer), hi(buffer), size, flags])
    }
    fn sceAgcDcbGetLodStatsGetSize() -> u64 { 7 * 4 }

    // ---- packet inspection
    /// Size of the packet at `packet`, in bytes.
    fn sceAgcGetPacketSize(packet: u64) -> u32 { if packet == 0 { 0 } else { 4 * packet_dwords(*dw(packet, 0)) as u32 } }
    /// Data packets are NOPs carrying a payload: type 0 = whole payload,
    /// otherwise the payload after its first dword. range = {base, size}.
    fn sceAgcGetDataPacketPayloadRange(range: *mut u64, cmd: u64, kind: i32) -> i32 {
        if range.is_null() || cmd == 0 { return ERR_INVALID; }
        let h = *dw(cmd, 0);
        let count4 = (((h >> 16) & 0x3FFF) * 4) as u64;
        let (exposed, bytes) = if kind != 0 {
            (cmd + 8, count4)
        } else if (h >> 16) & 0x3FFF == 0x3FFF {
            (0, 0)
        } else {
            (cmd + 4, count4 + 4)
        };
        *range = exposed;
        *range.add(1) = bytes;
        if command_observation_allowed() {
            crate::gpu::native_pass::exposed_payload_range(h, kind, exposed, bytes);
            if obs::capture(obs::group::PACKETS) {
                if kind != 0 {
                    payload_query(cmd.checked_add(8).unwrap_or(U), count4);
                } else if (h >> 16) & 0x3fff != 0x3fff {
                    payload_query(cmd.checked_add(4).unwrap_or(U), count4 + 4);
                }
            }
        }
        OK
    }
    /// Unnamed export V++UgBtQhn0: payload address of a data packet (type 0 =
    /// first payload dword, otherwise the dword after it). Role inferred from
    /// the title (eboot+0x1d0c64e fills reserved user-data packets through it).
    fn ds_agc_get_data_packet_payload_address(out: *mut u64, cmd: u64, kind: i32) -> i32 {
        if out.is_null() || cmd == 0 { return ERR_INVALID; }
        let addr = if kind != 0 { cmd + 8 } else { cmd + 4 };
        *out = addr;
        if command_observation_allowed() {
            crate::gpu::native_pass::exposed_payload_address(cmd, addr, kind);
            if obs::capture(obs::group::PACKETS) {
                payload_query(addr, U);
            }
        }
        OK
    }
    fn sceAgcSuspendPoint() -> i32 { 0 }
    fn sceAgcDebugRaiseException(id: u32) -> i32 {
        crate::warn!("sceAgcDebugRaiseException({id:#x}) (ignored)");
        0
    }
}

#[inline(always)]
fn draw_index_indirect(cb: u64, offset: u32, modifier: u64) -> u64 {
    if command_observation_allowed() {
        static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<u64>>> = parking_lot::Mutex::new(None);
        if SEEN.lock().get_or_insert_with(Default::default).insert(modifier) {
            crate::info!("agc: DrawIndexIndirect modifier {modifier:#018x}");
        }
        indirect_trace("DrawIndexIndirect", offset);
    }
    site_bound(feed_bound(emit(cb, &[hdr(op::DRAW_INDEX_INDIRECT, 4, DCB), offset, 0, INDIRECT_START_INSTANCE_NO_REGISTER, draw_initiator(modifier, 0)]), cb, 6, 0, offset))
}

// The known title wrapper tail-jumps to this import. Save the bit and walk
// frame before the Rust prologue can reuse r12 or rbp. Other callers keep
// the original entry and its argument registers.
const INDEXED_WITNESS_BITS: u32 = crate::gpu::native_pass::WITNESSES | crate::gpu::native_pass::ADMISSION;
const INDEXED_ENTRY_BITS: u32 = INDEXED_WITNESS_BITS | crate::gpu::native_pass::PACKET_WALKS | crate::gpu::native_pass::OLDCORE_WALKS;
const _: () = assert!(crate::gpu::native_pass::PACKET_WALKS > INDEXED_WITNESS_BITS);
const _: () = assert!(crate::gpu::native_pass::OLDCORE_WALKS > INDEXED_WITNESS_BITS);
// The startup registry chooses these wrappers only for the Spot capture.
// Take the guard before calling the writer because a buffer rollover can
// call back into the title.
macro_rules! spot_draw_imports {
    ($(fn $spot:ident => $normal:ident ($cb:ident $(, $arg:ident : $ty:ty)*);)*) => {
        $(
            unsafe extern "sysv64" fn $spot($cb: u64 $(, $arg: $ty)*) -> u64 {
                let finish = crate::gpu::native_pass::spotcap::take_guard($cb);
                // The guest supplies the same arguments and obeys the original import's contract.
                let packet = unsafe { $normal($cb $(, $arg)*) };
                finish(packet);
                packet
            }
        )*

        fn register_spot_draw_imports(r: &mut Registry) {
            $(r.func("libSceAgc", stringify!($normal), $spot as *const () as u64);)*
            r.func("libSceAgc", "sceAgcDcbDrawIndexIndirect", spot_index_indirect_entry as *const () as u64);
        }
    };
}
spot_draw_imports! {
    fn spot_index => sceAgcDcbDrawIndex(cb, count: u32, addr: u64, modifier: u64);
    fn spot_auto => sceAgcDcbDrawIndexAuto(cb, count: u32, modifier: u64);
    fn spot_offset => sceAgcDcbDrawIndexOffset(cb, offset: u32, count: u32, modifier: u64);
    fn spot_indirect => sceAgcDcbDrawIndirect(cb, offset: u32, modifier: u64);
    fn spot_indirect_multi => sceAgcDcbDrawIndirectMulti(cb, offset: u32, from_memory: u32, count: u32, count_addr: u64, stride: u32, modifier: u64);
    fn spot_index_indirect_multi => sceAgcDcbDrawIndexIndirectMulti(cb, offset: u32, from_memory: u32, count: u32, count_addr: u64, stride: u32, modifier: u64);
    fn spot_index_multi_instanced => sceAgcDcbDrawIndexMultiInstanced(cb, count: u32, addr: u64, ids: u64, instances: u32, modifier: u64);
    fn spot_index_indirect => sceAgcDcbDrawIndexIndirect(cb, offset: u32, modifier: u64);
}

unsafe extern "sysv64" fn spot_index_identified(cb: u64, offset: u32, modifier: u64, bit: u64, frame: u64) -> u64 {
    let finish = crate::gpu::native_pass::spotcap::take_guard(cb);
    let packet = unsafe { draw_index_indirect_identified(cb, offset, modifier, bit, frame) };
    finish(packet);
    packet
}

macro_rules! indexed_entry {
    ($entry:ident, $identified:ident, $original:ident) => {
        #[unsafe(naked)]
        unsafe extern "sysv64" fn $entry(_: u64, _: u32, _: u64) -> u64 {
            std::arch::naked_asm!(
        "mov eax, dword ptr [rip + {gate}]",
        "and eax, {entry_bits}",
        // Either standalone capture bit suffices. The legacy gate requires both witness bits.
        "cmp eax, {witnesses}",
        "jb 2f",
        "mov rax, qword ptr [rip + {caller}]",
        "cmp [rsp], rax",
        "jne 2f",
        "mov rcx, r12",
        "mov r8, rbp",
        "jmp {identified}",
        "2:",
        "jmp {original}",
        gate = sym crate::gpu::native_pass::GATE,
        entry_bits = const INDEXED_ENTRY_BITS,
        witnesses = const INDEXED_WITNESS_BITS,
        caller = sym crate::gpu::native_pass::INDEXED_ISSUE_RETURN,
                identified = sym $identified,
                original = sym $original,
            )
        }
    };
}
indexed_entry!(draw_index_indirect_entry, draw_index_indirect_identified, sceAgcDcbDrawIndexIndirect);
indexed_entry!(spot_index_indirect_entry, spot_index_identified, spot_index_indirect);

fn draw_index_indirect_import() -> unsafe extern "sysv64" fn(u64, u32, u64) -> u64 {
    if command_observation_allowed() && crate::gpu::native_pass::requested_at_boot() {
        draw_index_indirect_entry
    } else {
        sceAgcDcbDrawIndexIndirect
    }
}

/// The draw-layer feed (owner G488, units FW and FW2, `DS_LIVE_DRAWLAYER=1`): the packet a draw import wrote joins the record the title's draw
/// hook stated just before it, by the packet's address, the command buffer, the guard the import was entered through (`draw_sites::GUARDS`
/// order) and the import's own count or offset (`drawlayer::feed`). One relaxed load per draw with the layer off.
#[inline(always)]
fn feed_bound(packet: u64, cb: u64, guard: usize, count: u32, offset: u32) -> u64 {
    if crate::gpu::native_frame::drawlayer::installed() {
        crate::gpu::native_frame::drawlayer::feed::bind(packet, cb, guard, count, offset);
    }
    packet
}

/// The draw layer's note of what VGT_INDEX_TYPE now holds on command buffer `cb` (owner G488, unit FW2): every write of the register the
/// title makes goes through the two index type imports, so the last value written on `cb` in queue order, by any of the title's seven
/// sites, is what the next draw on it reads (`drawlayer::feed::note_index_type`). One relaxed load with the layer off. Returns `packet`.
#[inline(always)]
fn note_index_type(packet: u64, cb: u64, value: u32) -> u64 {
    if crate::gpu::native_frame::drawlayer::installed() {
        crate::gpu::native_frame::drawlayer::feed::note_index_type(cb, value);
    }
    packet
}

/// The title site token (owner G488, diagnostic, `DS_LIVE_REFUSAL_CENSUS=1`): the packet a draw import wrote is bound to the site its entry
/// noted (`draw_sites::token_bind`). One relaxed load per draw with the census off.
#[inline(always)]
fn site_bound(packet: u64) -> u64 {
    use crate::gpu::native_pass::draw_sites;
    if draw_sites::token_on() {
        draw_sites::token_bind(packet);
    }
    packet
}

/// The dispatch twin of `site_bound` (owner G488, row R21): the packet a dispatch import wrote is bound to the call its entry noted
/// (`draw_sites::dispatch_bind`). One relaxed load per dispatch with the census off.
#[inline(always)]
fn dispatch_site_bound(packet: u64) -> u64 {
    use crate::gpu::native_pass::draw_sites;
    if draw_sites::token_on() {
        draw_sites::dispatch_bind(packet);
    }
    packet
}

/// The draw imports as the registry would otherwise serve them, by guard index (`draw_sites::GUARDS`): the site token's wrappers jump to them.
static SITE_ENTRY: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

// Each wrapper hands `draw_sites::token_enter` the return address at the import's entry (the title's guard tail-jumps to the import, so it is
// the guard call's, which names the site) and the guard index, then goes on to the original import with every argument as it was: the six
// argument registers are saved around the call and the stack arguments are never touched. The call is made with the stack aligned.
macro_rules! site_token_entries {
    ($(fn $entry:ident = $guard:literal;)*) => {
        $(
            #[unsafe(naked)]
            unsafe extern "sysv64" fn $entry() {
                std::arch::naked_asm!(
                    "mov r10, qword ptr [rsp]",
                    "push rdi",
                    "push rsi",
                    "push rdx",
                    "push rcx",
                    "push r8",
                    "push r9",
                    "sub rsp, 8",
                    "mov rdi, r10",
                    "mov esi, {guard}",
                    "call {enter}",
                    "add rsp, 8",
                    "pop r9",
                    "pop r8",
                    "pop rcx",
                    "pop rdx",
                    "pop rsi",
                    "pop rdi",
                    "jmp qword ptr [rip + {original} + {offset}]",
                    guard = const $guard,
                    offset = const 8 * $guard,
                    enter = sym crate::gpu::native_pass::draw_sites::token_enter,
                    original = sym SITE_ENTRY,
                )
            }
        )*
    };
}
/// The dispatch imports as the registry would otherwise serve them, by import index (`draw_sites::DISPATCH_GUARDS`): CbDispatch,
/// DcbDispatchIndirect, AcbDispatchIndirect. The dispatch wrappers jump to them.
static DISPATCH_ENTRY: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

// The same wrappers for the three dispatch imports (owner G488, row R21): the dispatch import is entered with the return address of the title's
// call to its guard (the guard tail-jumps to the import, as for the draws); `draw_sites::dispatch_enter` reads the call before it. All three
// imports take at most five arguments, all in registers, so the six argument registers saved around the call are everything they need.
macro_rules! dispatch_token_entries {
    ($(fn $entry:ident = $import:literal;)*) => {
        $(
            #[unsafe(naked)]
            unsafe extern "sysv64" fn $entry() {
                std::arch::naked_asm!(
                    "mov r10, qword ptr [rsp]",
                    "push rdi",
                    "push rsi",
                    "push rdx",
                    "push rcx",
                    "push r8",
                    "push r9",
                    "sub rsp, 8",
                    "mov rdi, r10",
                    "mov esi, {import}",
                    "call {enter}",
                    "add rsp, 8",
                    "pop r9",
                    "pop r8",
                    "pop rcx",
                    "pop rdx",
                    "pop rsi",
                    "pop rdi",
                    "jmp qword ptr [rip + {original} + {offset}]",
                    import = const $import,
                    offset = const 8 * $import,
                    enter = sym crate::gpu::native_pass::draw_sites::dispatch_enter,
                    original = sym DISPATCH_ENTRY,
                )
            }
        )*
    };
}
dispatch_token_entries! {
    fn dispatch_entry_cb = 0;
    fn dispatch_entry_dcb_indirect = 1;
    fn dispatch_entry_acb_indirect = 2;
}

site_token_entries! {
    fn site_entry_auto = 0;
    fn site_entry_index = 1;
    fn site_entry_offset = 2;
    fn site_entry_indirect = 3;
    fn site_entry_indirect_multi = 4;
    fn site_entry_index_indirect_multi = 5;
    fn site_entry_index_indirect = 6;
    fn site_entry_index_multi_instanced = 7;
}

/// `DS_LIVE_REFUSAL_CENSUS=1`: serves the eight draw imports and the three dispatch imports through the site token's wrappers (the Spot
/// capture's wrappers, when it is on, take their place). The originals are what `register` chose for each.
fn register_site_token_imports(r: &mut Registry) {
    use std::sync::atomic::Ordering::Relaxed;
    let entries: [(&str, u64, u64); 8] = [
        ("sceAgcDcbDrawIndexAuto", site_entry_auto as *const () as u64, sceAgcDcbDrawIndexAuto as *const () as u64),
        ("sceAgcDcbDrawIndex", site_entry_index as *const () as u64, sceAgcDcbDrawIndex as *const () as u64),
        ("sceAgcDcbDrawIndexOffset", site_entry_offset as *const () as u64, sceAgcDcbDrawIndexOffset as *const () as u64),
        ("sceAgcDcbDrawIndirect", site_entry_indirect as *const () as u64, sceAgcDcbDrawIndirect as *const () as u64),
        ("sceAgcDcbDrawIndirectMulti", site_entry_indirect_multi as *const () as u64, sceAgcDcbDrawIndirectMulti as *const () as u64),
        ("sceAgcDcbDrawIndexIndirectMulti", site_entry_index_indirect_multi as *const () as u64, sceAgcDcbDrawIndexIndirectMulti as *const () as u64),
        ("sceAgcDcbDrawIndexIndirect", site_entry_index_indirect as *const () as u64, draw_index_indirect_import() as *const () as u64),
        ("sceAgcDcbDrawIndexMultiInstanced", site_entry_index_multi_instanced as *const () as u64, sceAgcDcbDrawIndexMultiInstanced as *const () as u64),
    ];
    for (index, (name, entry, original)) in entries.into_iter().enumerate() {
        SITE_ENTRY[index].store(original, Relaxed);
        r.func("libSceAgc", name, entry);
    }
    let dispatches: [(&str, u64, u64); 3] = [
        ("sceAgcCbDispatch", dispatch_entry_cb as *const () as u64, sceAgcCbDispatch as *const () as u64),
        ("sceAgcDcbDispatchIndirect", dispatch_entry_dcb_indirect as *const () as u64, sceAgcDcbDispatchIndirect as *const () as u64),
        ("sceAgcAcbDispatchIndirect", dispatch_entry_acb_indirect as *const () as u64, sceAgcAcbDispatchIndirect as *const () as u64),
    ];
    for (index, (name, entry, original)) in dispatches.into_iter().enumerate() {
        DISPATCH_ENTRY[index].store(original, Relaxed);
        r.func("libSceAgc", name, entry);
    }
    crate::gpu::native_pass::draw_sites::token_arm();
}

pub fn register(r: &mut Registry) {
    let entry = draw_index_indirect_import() as *const () as usize as u64;
    r.func("libSceAgc", "sceAgcDcbDrawIndexIndirect", entry);
    reg!(r, "libSceAgc", [
        sceAgcDcbResetQueue, sceAgcAcbResetQueue, sceAgcDcbStallCommandBufferParser, sceAgcDcbStallCommandBufferParserGetSize,
        sceAgcDcbContextStateOpGetSize,
        sceAgcDcbWaitUntilSafeForRendering, sceAgcAcbWaitUntilSafeForRendering, sceAgcDcbSetFlip, sceAgcAcbSetFlip,
        sceAgcDcbSetWorkloadsActive, sceAgcAcbSetWorkloadsActive, sceAgcDcbSetWorkloadComplete, sceAgcAcbSetWorkloadComplete,
        sceAgcDcbPushMarker, sceAgcDcbSetMarker, sceAgcDcbPopMarker, sceAgcAcbPushMarker, sceAgcAcbSetMarker, sceAgcAcbPopMarker,
        sceAgcDcbSetCxRegisterDirect, sceAgcDcbSetCxRegisterDirectGetSize, sceAgcDcbSetShRegisterDirect, sceAgcDcbSetShRegisterDirectGetSize,
        sceAgcDcbSetUcRegisterDirect, sceAgcDcbSetUcRegisterDirectGetSize, sceAgcDcbSetCxRegistersIndirect, sceAgcDcbSetCxRegistersIndirectGetSize,
        sceAgcDcbSetShRegistersIndirect, sceAgcDcbSetShRegistersIndirectGetSize, sceAgcDcbSetUcRegistersIndirect, sceAgcDcbSetUcRegistersIndirectGetSize,
        sceAgcCbSetShRegisterRangeDirect, sceAgcCbSetShRegisterRangeDirectGetSize, sceAgcCbSetUcRegisterRangeDirect, sceAgcCbSetUcRegisterRangeDirectGetSize,
        sceAgcCbSetShRegistersDirect, sceAgcCbSetShRegistersDirectGetSize, sceAgcCbSetUcRegistersDirect, sceAgcCbSetUcRegistersDirectGetSize,
        sceAgcSetCxRegIndirectPatchSetAddress, sceAgcSetShRegIndirectPatchSetAddress, sceAgcSetUcRegIndirectPatchSetAddress,
        sceAgcSetCxRegIndirectPatchSetNumRegisters, sceAgcSetShRegIndirectPatchSetNumRegisters, sceAgcSetUcRegIndirectPatchSetNumRegisters,
        sceAgcSetCxRegIndirectPatchAddRegisters, sceAgcSetShRegIndirectPatchAddRegisters, sceAgcSetUcRegIndirectPatchAddRegisters,
        sceAgcDcbSetIndexSize, sceAgcDcbSetIndexSizeGetSize, sceAgcDcbSetIndexBuffer, sceAgcDcbSetIndexBufferGetSize, sceAgcDcbSetIndexCount,
        sceAgcDcbSetIndexCountGetSize, sceAgcDcbSetNumInstances, sceAgcDcbSetNumInstancesGetSize, sceAgcDcbDrawIndex, sceAgcDcbDrawIndexGetSize,
        sceAgcDcbDrawIndexAuto, sceAgcDcbDrawIndexAutoGetSize, sceAgcDcbDrawIndexOffset, sceAgcDcbDrawIndexOffsetGetSize,
        sceAgcDcbDrawIndexMultiInstanced, sceAgcDcbDrawIndexMultiInstancedGetSize, sceAgcDcbSetBaseIndirectArgs,
        sceAgcDcbDrawIndexIndirectGetSize, sceAgcDcbDrawIndirect, sceAgcDcbDrawIndirectGetSize, sceAgcDcbDrawIndirectMulti,
        sceAgcDcbDrawIndirectMultiGetSize, sceAgcDcbDrawIndexIndirectMulti, sceAgcDcbDrawIndexIndirectMultiGetSize,
        sceAgcCbDispatch, sceAgcCbDispatchGetSize, sceAgcDcbDispatchIndirect, sceAgcDcbDispatchIndirectGetSize, sceAgcAcbDispatchIndirect,
        sceAgcAcbDispatchIndirectGetSize,
        sceAgcDcbEventWrite, sceAgcDcbEventWriteGetSize, sceAgcAcbEventWrite, sceAgcAcbEventWriteGetSize, sceAgcDcbAcquireMem,
        sceAgcDcbAcquireMemGetSize, sceAgcAcbAcquireMem, sceAgcAcbAcquireMemGetSize, sceAgcCbReleaseMem, sceAgcCbReleaseMemGetSize,
        sceAgcCbQueueEndOfPipeActionGetSize, sceAgcQueueEndOfPipeActionPatchAddress, sceAgcQueueEndOfPipeActionPatchData,
        sceAgcDcbWaitRegMem, sceAgcDcbWaitOnAddressGetSize, sceAgcAcbWaitRegMem, sceAgcAcbWaitOnAddressGetSize,
        sceAgcWaitRegMemPatchAddress, sceAgcWaitRegMemPatchReference,
        sceAgcDcbCondExec, sceAgcDcbCondExecGetSize, sceAgcAcbCondExec, sceAgcAcbCondExecGetSize, sceAgcCondExecPatchSetEnd,
        sceAgcCondExecPatchSetCommandAddress,
        sceAgcDcbSetPredication, sceAgcSetPacketPredication, sceAgcSetRangePredication,
        sceAgcDcbWriteData, sceAgcDcbWriteDataGetSize, sceAgcAcbWriteData, sceAgcAcbWriteDataGetSize, sceAgcWriteDataPatchSetAddressOrOffset,
        sceAgcWriteDataPatchSetDst, sceAgcDcbCopyData, sceAgcDcbCopyDataGetSize, sceAgcAcbCopyData, sceAgcAcbCopyDataGetSize,
        sceAgcDcbDmaData, sceAgcDcbDmaDataGetSize, sceAgcAcbDmaData, sceAgcAcbDmaDataGetSize, sceAgcDmaDataPatchSetDstAddressOrOffset,
        sceAgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate,
        sceAgcDcbJump, sceAgcDcbJumpGetSize, sceAgcAcbJump, sceAgcAcbJumpGetSize, sceAgcDcbRewind, sceAgcDcbRewindGetSize, sceAgcAcbRewind,
        sceAgcAcbRewindGetSize, sceAgcRewindPatchSetRewindState, sceAgcCbBranch, sceAgcCbBranchGetSize, sceAgcCbNop, sceAgcCbNopGetSize,
        sceAgcDcbGetLodStats, sceAgcDcbGetLodStatsGetSize, sceAgcGetPacketSize, sceAgcGetDataPacketPayloadRange, sceAgcSuspendPoint,
        sceAgcDebugRaiseException,
    ]);
    if command_observation_allowed() && crate::gpu::native_pass::spotcap::requested() {
        register_spot_draw_imports(r);
    } else if crate::gpu::native_frame::live::refusal_census_requested() {
        register_site_token_imports(r);
    }
    r.func_nid("libSceAgc", "-KRzWekV120", "-KRzWekV120 (unnamed: set VGT_INDEX_TYPE)", ds_agc_dcb_set_index_type as *const () as u64);
    r.func_nid("libSceAgc", "qj7QZpgr9Uw", "qj7QZpgr9Uw (unnamed: context state operation)", ds_agc_dcb_context_state_op as *const () as u64);
    r.func_nid("libSceAgc", "V++UgBtQhn0", "V++UgBtQhn0 (unnamed: data packet payload address)", ds_agc_get_data_packet_payload_address as *const () as u64);
}

#[cfg(test)]
mod native_writer_tests {
    use super::*;

    #[test]
    fn release_writer_preserves_the_label_address() {
        use crate::gpu::native_frame::{Host, Reader, SparseHost};
        use std::sync::Arc;

        let mut words = [0u32; 16];
        let bottom = words.as_mut_ptr() as u64;
        let top = bottom + 64;
        let mut cb = [bottom, top, bottom, top, 0, 0, 0];
        let command_buffer = cb.as_mut_ptr() as u64;
        const LABEL: u64 = 0x8000;
        for (address, value) in [(LABEL, 0x4275), (LABEL + 1, 0xffff)] {
            release_mem(command_buffer, DCB, 0x28, 0, 0, 0, address, 1, value, 0, 0, 0, 0);
        }
        assert_eq!(cb[2], top);
        assert_eq!(words[3], LABEL as u32);
        assert_eq!(words[11], (LABEL + 1) as u32);

        let host = Arc::new(SparseHost::new());
        host.put(0x1000, &words);
        let mut reader = Reader::new("release-label", 0, false, host.clone(), Default::default());
        reader.run_submission(&[(0x1000, words.len() as u32)]);
        assert!(reader.stops.is_empty(), "{:?}", reader.stops);
        assert_eq!(host.rd32(LABEL), 0x4275);
        assert_eq!(host.rd32(LABEL + 4), 0);
    }

    /// Must change nothing (owner G488, units FW and FW2): with the draw layer off (not installed) the feed passes the packet address
    /// through as it is, binds and notes nothing, and a draw import writes the same packet words as before.
    #[test]
    fn agc_cmd_feed_bound_is_the_identity_with_the_draw_layer_off() {
        assert!(!crate::gpu::native_frame::drawlayer::installed());
        assert_eq!(feed_bound(0x1234, 0x7f00_1000, 0, 6, 0), 0x1234);
        assert_eq!(feed_bound(0, 0, 6, 0, 64), 0);
        assert_eq!(note_index_type(0x1234, 0x7f00_1000, 1), 0x1234);
        assert_eq!(note_index_type(0, 0, 0), 0);
    }

    #[test]
    fn agc_cmd_draw_site_bound_is_the_identity_and_the_wrapper_writes_the_import_s_packet() {
        use std::sync::atomic::Ordering::Relaxed;
        use crate::gpu::native_pass::draw_sites;
        // With the token off (the default) the packet address passes through as it is.
        assert_eq!(site_bound(0x1234), 0x1234);
        assert_eq!(site_bound(0), 0);

        // The wrapper hands the import every argument as it was and tail-jumps to it: the same packet, the same returned offset.
        fn draw(entry: unsafe extern "sysv64" fn(u64, u32, u64) -> u64) -> ([u32; 16], u64) {
            let mut words = [0u32; 16];
            let bottom = words.as_mut_ptr() as u64;
            let top = bottom + 64;
            let mut cb = [bottom, top, bottom, top, 0, 0, 0];
            let packet = unsafe { entry(cb.as_mut_ptr() as u64, 0x77, 0x1_0000_0003) };
            (words, packet - bottom)
        }
        SITE_ENTRY[0].store(sceAgcDcbDrawIndexAuto as *const () as u64, Relaxed);
        let wrapper: unsafe extern "sysv64" fn(u64, u32, u64) -> u64 = unsafe {
            std::mem::transmute::<unsafe extern "sysv64" fn(), unsafe extern "sysv64" fn(u64, u32, u64) -> u64>(site_entry_auto)
        };
        let direct: unsafe extern "sysv64" fn(u64, u32, u64) -> u64 = sceAgcDcbDrawIndexAuto;
        assert_eq!(draw(wrapper), draw(direct));
        // The wrapper noted its entry: this return address is no title site (no title is loaded in a unit test), so the entry is unnamed.
        assert_eq!(draw_sites::token_pending(), Some(None));
    }

    /// Owner G488, row R21: the dispatch wrapper hands the import every argument as it was and tail-jumps to it, so the packet, the returned
    /// address and the cursor are the import's own; the unarmed `dispatch_site_bound` is the identity. Called through a real function pointer
    /// (the wrapper is a naked function: a call is the only way to run it).
    #[test]
    fn agc_cmd_dispatch_wrappers_write_the_import_s_packet_and_note_their_entry() {
        use std::sync::atomic::Ordering::Relaxed;
        use crate::gpu::native_pass::draw_sites;
        assert_eq!(dispatch_site_bound(0x1234), 0x1234);
        assert_eq!(dispatch_site_bound(0), 0);

        // Each import writes the packet it always did, whether it is entered directly or through its wrapper.
        fn run(entry: unsafe extern "sysv64" fn(u64, u64, u64, u64, u64) -> u64) -> ([u32; 16], u64) {
            let mut words = [0u32; 16];
            let bottom = words.as_mut_ptr() as u64;
            let top = bottom + 64;
            let mut cb = [bottom, top, bottom, top, 0, 0, 0];
            let packet = unsafe { entry(cb.as_mut_ptr() as u64, 3, 0x1_0000_0004, 5, 0x100) };
            (words, packet - bottom)
        }
        type Entry = unsafe extern "sysv64" fn(u64, u64, u64, u64, u64) -> u64;
        let as_entry = |f: unsafe extern "sysv64" fn()| unsafe { std::mem::transmute::<unsafe extern "sysv64" fn(), Entry>(f) };
        DISPATCH_ENTRY[0].store(sceAgcCbDispatch as *const () as u64, Relaxed);
        DISPATCH_ENTRY[1].store(sceAgcDcbDispatchIndirect as *const () as u64, Relaxed);
        DISPATCH_ENTRY[2].store(sceAgcAcbDispatchIndirect as *const () as u64, Relaxed);
        // (The three imports take 5, 3 and 3 arguments: the rest of the registers are whatever they were and are ignored by each.)
        let direct_cb: unsafe extern "sysv64" fn(u64, u32, u32, u32, u32) -> u64 = sceAgcCbDispatch;
        let direct_cb: Entry = unsafe { std::mem::transmute(direct_cb) };
        let direct_dcb: unsafe extern "sysv64" fn(u64, u32, u32) -> u64 = sceAgcDcbDispatchIndirect;
        let direct_dcb: Entry = unsafe { std::mem::transmute(direct_dcb) };
        let direct_acb: unsafe extern "sysv64" fn(u64, u64, u32) -> u64 = sceAgcAcbDispatchIndirect;
        let direct_acb: Entry = unsafe { std::mem::transmute(direct_acb) };
        let cases: [(unsafe extern "sysv64" fn(), Entry, usize); 3] = [
            (dispatch_entry_cb, direct_cb, 0),
            (dispatch_entry_dcb_indirect, direct_dcb, 1),
            (dispatch_entry_acb_indirect, direct_acb, 2),
        ];
        for (wrapper, direct, import) in cases {
            assert_eq!(run(as_entry(wrapper)), run(direct), "import {import}");
            // The wrapper noted its entry: this return address is no title site (no title is loaded in a unit test), so the entry is unnamed,
            // for the import it came through. Nothing was bound (the token is off), so the note is still pending and is taken here.
            assert_eq!(draw_sites::dispatch_pending(), Some((import, u32::MAX, 0)), "import {import}");
        }
        // The CbDispatch packet is the five dwords the import writes.
        let (words, _) = run(as_entry(dispatch_entry_cb));
        assert_eq!(words[..5], [hdr(op::DISPATCH_DIRECT, 4, ACB), 3, 4, 5, dispatch_initiator(0x100)]);
    }

    #[test]
    fn native_pass_unarmed_draw_entry_keeps_original_arguments() {
        use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};

        // The cold prefix writes only EAX, then jumps straight to the original import.
        let entry = draw_index_indirect_entry as *const u8;
        let bytes = unsafe { std::slice::from_raw_parts(entry, 32) };
        let mut decoder = Decoder::with_ip(64, bytes, entry as u64, DecoderOptions::NONE);
        for mnemonic in [Mnemonic::Mov, Mnemonic::And, Mnemonic::Cmp] {
            let instruction = decoder.decode();
            assert_eq!(instruction.mnemonic(), mnemonic);
            assert_eq!(instruction.op0_register(), Register::EAX);
        }
        let branch = decoder.decode();
        assert_eq!(branch.mnemonic(), Mnemonic::Jb);
        let original = branch.near_branch_target() as *const u8;
        let jump = Decoder::with_ip(64, unsafe { std::slice::from_raw_parts(original, 5) },
            original as u64, DecoderOptions::NONE).decode();
        assert_eq!(jump.mnemonic(), Mnemonic::Jmp);
        assert_eq!(jump.near_branch_target(), sceAgcDcbDrawIndexIndirect as *const () as u64);

        // Run the actual tail jump with the boot-default gate in a fresh process.
        const CHILD: &str = "NPASS_UNARMED_DRAW_ENTRY_FIXTURE";
        if std::env::var_os(CHILD).is_none() {
            let (_, test) = concat!(module_path!(), "::native_pass_unarmed_draw_entry_keeps_original_arguments")
                .split_once("::").unwrap();
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"]).env(CHILD, "1")
                .env_remove("DS_INDIRECT_TRACE").output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
            return;
        }
        assert_eq!(crate::gpu::native_pass::GATE.load(std::sync::atomic::Ordering::Relaxed), 0);
        let mut words = [0u32; 10];
        let bottom = words.as_mut_ptr() as u64;
        let top = bottom + 40;
        let mut cb = [bottom, top, bottom, top, 0, 0, 0];
        let cb_address = cb.as_mut_ptr() as u64;
        let offset = 0x1234_5678;
        let opaque = 0x100;
        let no_opaque = opaque | (1 << 32);
        unsafe {
            assert_eq!(draw_index_indirect_entry(cb_address, offset, opaque), bottom);
            assert_eq!(draw_index_indirect_entry(cb_address, offset, no_opaque), bottom + 20);
        }
        assert_eq!(cb[2], top);
        let header = hdr(op::DRAW_INDEX_INDIRECT, 4, DCB);
        assert_eq!(words, [header, offset, 0, 0, 0x20, header, offset, 0, 0, 0]);
    }

    /// `sceAgcDcbDrawIndexMultiInstanced` writes seven private arguments: count, the index address, the ids address, the instances and the
    /// modifier as the draw initiator exactly as `sceAgcDcbDrawIndex` makes it (the modifier's bit 8 reaches initiator bit 5 unless the
    /// modifier's bit 32 is set); its size query is the packet's 40 bytes. `sceAgcDcbDrawIndex` itself is unchanged.
    #[test]
    fn multi_instanced_writer_carries_the_modifier_as_the_draw_initiator() {
        // In a fresh process: the stamp epoch the other tests arm is a process-wide word the emit path reads.
        const CHILD: &str = "MULTI_INSTANCED_WRITER_FIXTURE";
        if std::env::var_os(CHILD).is_none() {
            let (_, test) = concat!(module_path!(), "::multi_instanced_writer_carries_the_modifier_as_the_draw_initiator").split_once("::").unwrap();
            let result = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", test, "--nocapture"]).env(CHILD, "1").output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
            return;
        }
        let written = |modifier: u64, size: usize| {
            let mut words = vec![0u32; size];
            let bottom = words.as_mut_ptr() as u64;
            let mut cb = [bottom, bottom + 4 * size as u64, bottom, bottom + 4 * size as u64, 0, 0, 0];
            let at = unsafe { sceAgcDcbDrawIndexMultiInstanced(cb.as_mut_ptr() as u64, 6, 0x1_2345_6780, 0x2_0000_1000, 3, modifier) };
            assert_eq!(at, bottom);
            words
        };
        let header = hdr(op::NOP, 9, DCB);
        let head = [header, DS_MAGIC, pop::DRAW_INDEX_MULTI_INSTANCED, 6, 0x2345_6780, 1, 0x1000, 2, 3];
        for (modifier, initiator) in [(0u64, 0u32), (0x100, 0x20), (0x100 | 1 << 32, 0), (1 << 32, 0)] {
            let words = written(modifier, 10);
            assert_eq!(words[..9], head, "modifier {modifier:#x}");
            assert_eq!(words[9], initiator, "modifier {modifier:#x}");
        }
        assert_eq!(unsafe { sceAgcDcbDrawIndexMultiInstancedGetSize() }, 4 * 10);
        // Must change nothing: DrawIndex writes its own five dwords as before (the plain modifier's initiator is 0).
        let mut words = [0u32; 6];
        let bottom = words.as_mut_ptr() as u64;
        let mut cb = [bottom, bottom + 24, bottom, bottom + 24, 0, 0, 0];
        unsafe { sceAgcDcbDrawIndex(cb.as_mut_ptr() as u64, 6, 0x1000, 0) };
        assert_eq!(words[..6], [hdr(op::DRAW_INDEX_2, 5, DCB), 6, 0x1000, 0, 6, 0]);
        assert_eq!(unsafe { sceAgcDcbDrawIndexGetSize() }, 24);
    }

    /// The graphics ring's wait argument goes to the PM4 engine field (bits 9:8), never to the operation field (bits 7:6),
    /// which is always 0 here; a value outside 0 and 1 is kept (not masked to a defined one) so the reader names it.
    #[test]
    fn wait_reg_mem_argument_is_the_engine_field_and_the_operation_stays_zero() {
        for engine in 0..4u32 {
            let c = wait_reg_mem_control(3, engine, 0);
            assert_eq!((c >> 6) & 3, 0, "operation, engine arg {engine}");
            assert_eq!((c >> 8) & 3, engine, "engine, engine arg {engine}");
            assert_eq!((c >> 4) & 3, 1, "memory space");
            assert_eq!(c & 7, 3, "function");
        }
        assert_eq!(wait_reg_mem_control(5, 1, 2) >> 25 & 3, 2, "cache policy");
    }

    /// The packets `sceAgcDcbEventWrite` and `sceAgcDcbSetPredication` write are the ones the title's own libSceAgc writes (read from
    /// the module's code): no address for ZPASS_DONE (0x15) or PIXEL_PIPE_STAT_RESET (0x3a), event index 0 for them, 4 for the partial
    /// flushes, 1 and the address for 0x38 and 0x39; the predication packet has three payload dwords and no count.
    #[test]
    fn event_and_predication_packets_are_the_title_library_s() {
        let at = 0x1234_5678_9ABC_DEF9u64;
        let (w, n) = event_write_words(false, 0x39, at);
        assert_eq!((&w[..n], event_write_size(0x39)), (&[0xC002_4600, 0x139, 0x9ABC_DEF8, 0x1234_5678][..], 16));
        let (w, n) = event_write_words(false, 0x38, at);
        assert_eq!((&w[..n], event_write_size(0x38)), (&[0xC002_4600, 0x138, 0x9ABC_DEF8, 0x1234_5678][..], 16));
        for t in [0x15u32, 0x3A, 0x1E, 0x28, 0x14, 0x04, 0x2F] {
            let (w, n) = event_write_words(false, t, at);
            assert_eq!((&w[..n], event_write_size(t)), (&[0xC000_4600, t][..], 8), "{t:#x}");
        }
        for t in [0x07u32, 0x0F, 0x10] {
            let (w, n) = event_write_words(false, t, at);
            assert_eq!(&w[..n], &[0xC000_4600, t | 0x400][..], "{t:#x}");
        }
        // A value past 0x39 with the size rule's bit pattern carries the address and no index.
        let (w, n) = event_write_words(false, 0x138, at);
        assert_eq!((&w[..n], event_write_size(0x138)), (&[0xC002_4600, 0x38, 0x9ABC_DEF8, 0x1234_5678][..], 16));
        assert_eq!(predication_words(1, 4, 1, at), [0xC002_2000, 1 << 8 | 1 << 12 | 4 << 16, 0x9ABC_DEF0, 0x1234_5678]);
    }

    #[test]
    fn side_effect_packets_are_classified_with_an_unknown_target() {
        let dw = [hdr(op::WRITE_DATA, 2, false), 0, 0];
        assert_eq!(writer_kind(&dw), (code::kind::SIDE_EFFECT, None));
        assert_eq!(upper::CallerWitness::unknown().totals(), [0; 3]);
    }
}
