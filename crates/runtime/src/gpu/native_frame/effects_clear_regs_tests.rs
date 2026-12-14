//! Integration B1a: the game's DB_DEPTH_CLEAR and DB_STENCIL_CLEAR as the command processor holds them for a DMA_DATA fill reach the
//! host before the fill (`Host::note_clear_regs`, then `fill32`) and the live stream (`LiveCp::fill_with`), so the image store keeps them with the
//! metadata fill (`ImageStore::meta_filled_with`). They are the registers of the fill's own packet: the register file the walk keeps in packet
//! order, never a draw's. No device, no game: a sparse memory and a recording `LiveCp`.
//!
//! Must change nothing: a packet before which the game wrote no DB_DEPTH_CLEAR tells `None`; the bytes written are the same.

use super::{Host, LabelBook, LiveCp, SparseHost, StreamWords};
use crate::gpu::GFX;
use crate::gpu::native_frame::compute::At;
use crate::gpu::native_frame::metaclear::ClearRegs;
use crate::gpu::native_frame::reader::Reader;
use crate::gpu::native_frame::regs::Regs;
use crate::gpu::native_frame::submit::Stop;
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::sync::Arc;

const BASE: u64 = 0x4_0000_0000;
const DST: u64 = BASE + 0x20_0000;
const PROGRAM: u64 = BASE + 0x40_0000;
/// DB_STENCIL_CLEAR and DB_DEPTH_CLEAR (`targets::depth_block`).
const DB_STENCIL_CLEAR: u32 = 0x28028;
const DB_DEPTH_CLEAR: u32 = 0x2802C;

/// A live CP that records each fill it is asked for with the registers it was told.
#[derive(Default)]
struct FillCp {
    fills: Mutex<Vec<(u64, u32, u64, Option<ClearRegs>)>>,
}

impl LiveCp for FillCp {
    fn recording(&self) -> bool {
        true
    }

    fn stream_words(&self, _at: At, words: &[(u64, u32)], _label: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> {
        Ok(StreamWords { recorded: words.len(), batch: Some(1), refused: None })
    }

    fn cpu_words(&self, _at: At, _words: &[(u64, u32)], _batch: u64, _stream: bool) -> Result<(), &'static str> {
        Ok(())
    }

    fn copy(&self, _at: At, _dst: u64, _src: u64, _bytes: u64) -> Result<(), &'static str> {
        Ok(())
    }

    fn fill(&self, _at: At, dst: u64, value: u32, bytes: u64) -> Result<(), &'static str> {
        self.fills.lock().push((dst, value, bytes, None));
        Ok(())
    }

    fn fill_with(&self, _at: At, dst: u64, value: u32, bytes: u64, regs: Option<ClearRegs>) -> Result<(), &'static str> {
        self.fills.lock().push((dst, value, bytes, regs));
        Ok(())
    }
}

fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
    v.extend_from_slice(payload);
    v
}

/// SET_CONTEXT_REG of one register.
fn context(register: u32, value: u32) -> Vec<u32> {
    pkt(op::SET_CONTEXT_REG, &[(register - 0x28000) / 4, value])
}

/// DMA_DATA filling `bytes` bytes at `DST` with the immediate `value` (src_sel 2, data).
fn fill_immediate(value: u32, bytes: u32) -> Vec<u32> {
    pkt(op::DMA_DATA, &[2 << 29, value, 0, DST as u32, (DST >> 32) as u32, bytes])
}

/// DMA_DATA writing the one dword of the register `register` at `DST` (src_sel 0 with `sas`: the source is a register; one dword needs no
/// increment flag).
fn fill_register(register: u32) -> Vec<u32> {
    pkt(op::DMA_DATA, &[0, register, 0, DST as u32, (DST >> 32) as u32, 4 | 1 << 26])
}

/// `unwritten`: the queue starts with no register written (a test build's `Regs::new` is every register proven at 0).
fn run(live: bool, unwritten: bool, host: &Arc<SparseHost>, packets: &[Vec<u32>]) -> Arc<FillCp> {
    let cp = Arc::new(FillCp::default());
    let mut reader = Reader::new("gpu-gfx", GFX, false, host.clone(), Arc::new(LabelBook::default()));
    if unwritten {
        reader.regs = Regs::unwritten();
    }
    if live {
        reader.live = Some(cp.clone());
    }
    let words: Vec<u32> = packets.iter().flatten().copied().collect();
    host.put(PROGRAM, &words);
    reader.run_submission(&[(PROGRAM, words.len() as u32)]);
    assert!(reader.stops.is_empty(), "{:?}", reader.stops);
    cp
}

fn regs(depth: f32, stencil: Option<u32>) -> ClearRegs {
    ClearRegs { depth_bits: depth.to_bits(), stencil_clear: stencil }
}

/// Behind recorded GPU work (the live stream): an immediate fill and a register-source fill each hand the registers of their own packet to
/// the stream, and a fill before the game wrote DB_DEPTH_CLEAR hands none. DB_STENCIL_CLEAR is None until written (bits 7:0 only).
#[test]
fn a_dma_fill_in_the_stream_carries_the_registers_of_its_own_packet() {
    let host = Arc::new(SparseHost::new());
    let cp = run(true, true, &host, &[
        fill_immediate(0x11, 16),
        context(DB_DEPTH_CLEAR, 0.5f32.to_bits()),
        fill_immediate(0x22, 16),
        context(DB_STENCIL_CLEAR, 0x1_07),
        fill_register(DB_DEPTH_CLEAR),
        context(DB_DEPTH_CLEAR, 1.0f32.to_bits()),
        fill_immediate(0x33, 8),
    ]);
    let fills = cp.fills.lock().clone();
    assert_eq!(fills, vec![
        (DST, 0x11, 16, None),
        (DST, 0x22, 16, Some(regs(0.5, None))),
        (DST, 0.5f32.to_bits(), 4, Some(regs(0.5, Some(7)))),
        (DST, 0x33, 8, Some(regs(1.0, Some(7)))),
    ]);
}

/// With no live engine the CPU writes the fill at once and tells the host the registers just before `fill32`: one per fill, `None` where the
/// game had written none, and the bytes land as before.
#[test]
fn a_dma_fill_on_the_cpu_tells_the_host_its_registers_before_the_fill() {
    let host = Arc::new(SparseHost::new());
    host.keep_clear_regs(true);
    run(false, true, &host, &[
        fill_immediate(0xAAAA, 8),
        context(DB_DEPTH_CLEAR, 0.25f32.to_bits()),
        context(DB_STENCIL_CLEAR, 3),
        fill_immediate(0xBBBB, 8),
    ]);
    assert_eq!(host.take_clear_regs(), vec![None, Some(regs(0.25, Some(3)))]);
    assert_eq!((host.get(DST), host.get(DST + 4)), (0xBBBB, 0xBBBB), "the last fill's bytes are the memory's, as before");
    // A host that keeps nothing is told nothing it keeps.
    let quiet = Arc::new(SparseHost::new());
    run(false, true, &quiet, &[context(DB_DEPTH_CLEAR, 1.0f32.to_bits()), fill_immediate(1, 4)]);
    assert!(quiet.take_clear_regs().is_empty());
    assert_eq!(quiet.get(DST), 1);
}

/// The default `Host::note_clear_regs` and `LiveCp::fill_with` drop the registers: a host or a CP that keeps no fills is unchanged.
#[test]
fn the_defaults_drop_the_registers_and_run_the_plain_fill() {
    struct Plain(Mutex<Vec<(u64, u32, u64)>>);
    impl LiveCp for Plain {
        fn recording(&self) -> bool { true }
        fn stream_words(&self, _: At, _: &[(u64, u32)], _: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> { unreachable!() }
        fn cpu_words(&self, _: At, _: &[(u64, u32)], _: u64, _: bool) -> Result<(), &'static str> { unreachable!() }
        fn copy(&self, _: At, _: u64, _: u64, _: u64) -> Result<(), &'static str> { unreachable!() }
        fn fill(&self, _: At, dst: u64, value: u32, bytes: u64) -> Result<(), &'static str> {
            self.0.lock().push((dst, value, bytes));
            Ok(())
        }
    }
    let plain = Plain(Mutex::new(Vec::new()));
    let at = At { queue: 0, submit: 0, packet: 0, seq: 1 };
    plain.fill_with(at, DST, 5, 8, Some(regs(0.5, Some(1)))).unwrap();
    assert_eq!(plain.0.lock().clone(), vec![(DST, 5, 8)]);
    let host = SparseHost::new();
    host.note_clear_regs(Some(regs(0.5, None)));
    host.fill32(DST, 9, 2);
    assert_eq!((host.get(DST), host.get(DST + 4)), (9, 9));
}
