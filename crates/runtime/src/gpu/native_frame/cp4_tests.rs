//! Tests that pin four reached command-processor rules which had no test (piece cp4tests). No rule is new and no behaviour changes.
//!
//! - Every CP write of a queue (PM4 WRITE_DATA, RELEASE_MEM data write, COPY_DATA, DMA_DATA fill and copy) reaches the image store's
//!   `memory_written` through `QueueHost` and `World::cp_op` (`issue/sched.rs`), before the write is placed on the device, so a fill
//!   proven earlier over the written bytes no longer holds (the proof itself is `ImageStore::memory_written` of `NativeImages`,
//!   tested in `images/tests/ledger.rs`).
//! - A saved frame has no display queue: `FileHost::display_busy` is false for every buffer.
//! - `videoout::buffer_busy` is true for the shown buffer and for a buffer in the flip queue, false for any other.
//! - The private CONTEXT_STATE operation 3 pushes the context registers then clears them.

use super::compute::GuestRange;
use super::effects::{Host, LabelBook, SparseHost};
use super::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
use super::file_host::{FileHost, Save};
use super::issue::arena::GpuArena;
use super::issue::sched::{Consumers, Item, QueueWork, SavedRegistry, Shared, World, walk};
use super::issue::seam::{ImageStore, Io, Surface};
use super::issue::barrier::VkRecorder;
use super::reader::Reader;
use super::regs::regdisp::{CLEAR_STATE_VALUES_UNSOURCED, class_of_addr, name_of};
use super::regs::regvalid::console::clear_state;
use super::regs::{CTX_BASE, CTX_DWORDS, Regs, Space};
use std::collections::BTreeMap;
use super::{name, Counts};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use parking_lot::Mutex;
use std::sync::Arc;

const BASE: u64 = 0x4_0000_0000;

fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
    v.extend_from_slice(payload);
    v
}

fn private(operation: u32, args: &[u32]) -> Vec<u32> {
    let mut payload = vec![DS_MAGIC, operation];
    payload.extend_from_slice(args);
    pkt(op::NOP, &payload)
}

fn lo(a: u64) -> u32 {
    a as u32
}

fn hi(a: u64) -> u32 {
    (a >> 32) as u32
}

fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.iter().flatten().copied().collect()
}

// ---------------------------------------------------------------------------------------------
// Row 0036: a CP write of a queue voids fill proofs over its range, through QueueHost
// ---------------------------------------------------------------------------------------------

/// What the walk told the image store about guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Told {
    /// `memory_written`: a recorded command wrote `len` bytes at `base` (a fill proven earlier no longer holds there).
    Written(u64, u64),
    /// `memory_write_unknown`: a writer of unknown extent (every fill proof void).
    Unknown,
    /// `skipped_wrote`: a skipped command would have written the range.
    Skipped(u64, u64),
}

/// An image store that keeps what the walk tells it about written memory, in order.
struct Spy(Arc<Mutex<Vec<Told>>>);

impl ImageStore for Spy {
    fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn sampler(&mut self, _s: &[u32; 4]) -> Result<ash::vk::Sampler, &'static str> {
        Err("sampler_unresolved")
    }
    fn written(&self, _base: u64) -> Option<Surface> {
        None
    }
    fn memory_written(&mut self, r: GuestRange) {
        self.0.lock().push(Told::Written(r.base, r.len));
    }
    fn memory_write_unknown(&mut self) {
        self.0.lock().push(Told::Unknown);
    }
    fn skipped_wrote(&mut self, r: GuestRange, _image: bool, _over: &[(u64, u64)]) {
        self.0.lock().push(Told::Skipped(r.base, r.len));
    }
}

/// One device test at a time (the queue is shared).
static DEVICE: Mutex<()> = Mutex::new(());

/// A one-frame test save (one 64 KiB block at `BASE`), a gfx queue that walks `stream` through `QueueHost` over the real arena and
/// recorder, and what the image store was told, in order.
fn walk_stream(tag: &str, stream: &[u32]) -> Option<Vec<Told>> {
    // The arena and the recorder are the real ones, on the card: a machine with no Vulkan device skips the test, as the other device tests do.
    if let Err(e) = crate::gpu::vk::init() {
        eprintln!("cp4 device test skipped: no Vulkan device ({e})");
        return None;
    }
    let dir = temp_dir(tag);
    write(&dir, "cp4", &[TestFrame { flip: 1, display: display(), trace: Vec::new(), blocks: vec![(BASE, vec![0x5Au8; 65536])] }], Deflate::Zlib);
    let host = Arc::new(FileHost::new(Arc::new(Save::open(&dir).unwrap()), 0).unwrap());
    let cmd = BASE + 0x10_0000;
    host.put(cmd, stream);
    let arena = GpuArena::build(&host, 0).unwrap();
    let rec = VkRecorder::new(arena.buffers(), arena.written.clone()).unwrap();
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut consumers = Consumers::not_drawn_yet();
    consumers.images = Box::new(Spy(told.clone()));
    let world = World::new(arena, rec, consumers);
    let registry = Arc::new(SavedRegistry::unframed(host.clone(), Vec::new()));
    let sh = Shared::new(world, host, 1, registry);
    let plan = [QueueWork { queue: crate::gpu::GFX, items: vec![Item::Start, Item::Run(cmd, stream.len() as u32)] }];
    walk(&sh, &plan, &[]);
    {
        let mut w = sh.world();
        w.flush_pending();
        w.rec.submit_wait().unwrap();
        assert!(w.holes.0.is_empty(), "the writes are all in the saved block: {:?}", w.holes.0);
    }
    drop(sh);
    let _ = std::fs::remove_dir_all(&dir);
    let v = told.lock().clone();
    Some(v)
}

/// PAL `PM4_ME_WRITE_DATA` (dst_sel bits 11:8: 0 register, 5 memory; address and count of data dwords), `PM4_ME_RELEASE_MEM` (data_sel bits
/// 31:29 of the second dword: 1 low 32 bits of the data, 2 the 64-bit data, 3 and 4 a timestamp), `PM4_ME_COPY_DATA` (src_sel bits 3:0: 5
/// immediate; dst_sel bits 11:8: 5 memory; count_sel bit 16 the 64-bit width) and `PM4_ME_DMA_DATA` (src_sel bits 30:29: 0 memory, 2 the
/// immediate data; the byte count in the last dword): every form that puts bytes in guest memory reaches the image store as one
/// `memory_written` of exactly the bytes written, in stream order; a register write, a read and a refused write tell it nothing. A RELEASE_MEM
/// timestamp (data_sel 3, `ME_RELEASE_MEM_data_sel_enum` send_gpu_clock_counter) is not such a write since `gamestamp`: its value is the
/// device's own clock, booked as a stamp effect and written when the batch completes, or, with no measured device (this walk), named
/// `gpu_stamp_not_measured` and not written at all (never a made-up value), so the image store is told nothing for it.
#[test]
fn cp_write_voids_fill_proof_through_queue_host() {
    let a = BASE + 0x1000; // WRITE_DATA, one dword
    let b = BASE + 0x2000; // WRITE_DATA, three dwords, address incrementing: one run
    let c = BASE + 0x3000; // RELEASE_MEM 64-bit data
    let d = BASE + 0x3010; // RELEASE_MEM 32-bit data
    let e = BASE + 0x3020; // RELEASE_MEM timestamp (data_sel 3): measured by the device, never written by the walk
    let f = BASE + 0x4000; // DMA_DATA fill, 32 bytes
    let g = BASE + 0x6000; // DMA_DATA copy destination, 16 bytes
    let h = BASE + 0x7000; // COPY_DATA immediate, 32-bit
    let i = BASE + 0x7010; // COPY_DATA immediate, 64-bit
    let j = BASE + 0x7100; // WRITE_DATA, address not incrementing, two dwords: the same dword written twice, each its own write
    let src = BASE + 0x5000;
    // PAL `PM4_ME_RELEASE_MEM` ordinal2 event_index 11:8: 5 end_of_pipe, 6 shader_done are the forms the engine carries out (`release_mem`).
    let release_at = |event_index: u32, addr: u64, data_sel: u32| pkt(op::RELEASE_MEM, &[event_index << 8, data_sel << 29, lo(addr), hi(addr), 0x1234, 0, 0]);
    let release = |addr: u64, data_sel: u32| release_at(5, addr, data_sel);
    let stream = cat(&[
        pkt(op::WRITE_DATA, &[5 << 8, lo(a), hi(a), 1]),
        pkt(op::WRITE_DATA, &[5 << 8, lo(b), hi(b), 1, 2, 3]),
        release(c, 2),
        release_at(6, d, 1),
        release(e, 3),
        pkt(op::DMA_DATA, &[2 << 29, 0xAB, 0, lo(f), hi(f), 32]),
        pkt(op::DMA_DATA, &[0, lo(src), hi(src), lo(g), hi(g), 16]),
        pkt(op::COPY_DATA, &[5 | (5 << 8), 0x77, 0, lo(h), hi(h)]),
        pkt(op::COPY_DATA, &[5 | (5 << 8) | (1 << 16), 0x77, 0, lo(i), hi(i)]),
        pkt(op::WRITE_DATA, &[(5 << 8) | (1 << 16), lo(j), hi(j), 1, 2]),
    ]);
    let _one = DEVICE.lock();
    let Some(told) = walk_stream("cp4write", &stream) else { return };
    assert_eq!(
        told,
        vec![
            Told::Written(a, 4),
            Told::Written(b, 12),
            Told::Written(c, 8),
            Told::Written(d, 4),
            Told::Written(f, 32),
            Told::Written(g, 16),
            Told::Written(h, 4),
            Told::Written(i, 8),
            Told::Written(j, 4),
            Told::Written(j, 4),
        ],
        "each CP write reaches the image store once, over exactly its bytes, in stream order"
    );

    // A write to memory the save has no block for is placed in the frame space; the image store is told first, whatever becomes of the
    // placement (`World::cp_op`: "whatever becomes of the write, a fill proven earlier no longer holds over it").
    let outside = BASE + 0x40_0000;
    let far = pkt(op::WRITE_DATA, &[5 << 8, lo(outside), hi(outside), 1]);
    assert_eq!(walk_stream("cp4far", &far), Some(vec![Told::Written(outside, 4)]));

    // Must change nothing: a register write by WRITE_DATA (dst_sel 0), a context register write, a COPY_DATA that only reads memory
    // into a register, a DMA_DATA of no bytes, a GPU timestamp with no measuring device and a wait: none of them writes guest memory, so the image store is told nothing.
    let quiet = cat(&[
        pkt(op::WRITE_DATA, &[0, 0x1000, 0, 7]),
        release_at(0, c, 2), // an event_index the engine does not carry out writes nothing
        release_at(7, d, 1),
        release(e, 3), // a timestamp the walk cannot measure is named, not written
        pkt(op::SET_CONTEXT_REG, &[5, 0x999]),
        pkt(op::COPY_DATA, &[2, lo(src), hi(src), 0x2000, 0]),
        pkt(op::DMA_DATA, &[2 << 29, 0xAB, 0, lo(f), hi(f), 0]),
        pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo(src), hi(src), 0x5A5A_5A5A, 0xFFFF_FFFF, 10]),
    ]);
    assert_eq!(walk_stream("cp4quiet", &quiet), Some(vec![]), "a stream that writes no guest memory tells the image store nothing");
}

// ---------------------------------------------------------------------------------------------
// Row 0109: a saved frame has no display queue
// ---------------------------------------------------------------------------------------------

/// A saved frame replays one frame's commands with no flip queue and no scan-out: `FileHost::display_busy` answers false whatever the
/// port handle and buffer index, so the private WAIT_SAFE_FOR_RENDERING (one per saved frame, counted as `display_waits`) never waits
/// and never ends in `display_buffer_wait_timeout`, even with the host's zero wait budget. A host whose buffer is busy does time out
/// at the same budget (the contrast: the test would see a busy answer).
#[test]
fn file_host_display_busy_is_false_for_every_buffer() {
    let dir = temp_dir("cp4busy");
    write(&dir, "cp4", &[TestFrame { flip: 1, display: display(), trace: Vec::new(), blocks: Vec::new() }], Deflate::Zlib);
    let host = Arc::new(FileHost::new(Arc::new(Save::open(&dir).unwrap()), 0).unwrap());
    for handle in [i32::MIN, -1, 0, 1, 2, i32::MAX] {
        for index in (-2..18).chain([i32::MAX, i32::MIN]) {
            assert!(!host.display_busy(handle, index), "handle {handle} index {index}");
        }
    }
    assert!(host.wait_budget().is_zero(), "a saved frame never polls: a busy answer would end the wait as a timeout at once");
    // The reader's wait on every buffer index of the port: counted, never refused, no flip made.
    let cmd = BASE + 0x10_0000;
    let waits: Vec<Vec<u32>> = (0..16).map(|index| private(pop::WAIT_SAFE_FOR_RENDERING, &[1, index])).collect();
    let stream = cat(&waits);
    host.put(cmd, &stream);
    let mut r = Reader::new("gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
    r.run(cmd, stream.len() as u32);
    let c: Counts = r.counts;
    assert_eq!((c.display_waits, c.flips), (16, 0));
    assert_eq!(r.skips.count(name::DISPLAY_BUFFER_WAIT_TIMEOUT), 0);
    assert!(r.skips.is_empty(), "{:?}", r.skips);
    assert!(host.holes().is_empty());
    // Contrast: a host that reports the buffer busy, at the same zero budget, is a named timeout.
    let busy = Arc::new(SparseHost::new());
    busy.set_display_busy(1, 4, 1_000_000);
    busy.set_wait_budget(std::time::Duration::ZERO);
    let mut r = Reader::new("gfx", crate::gpu::GFX, false, busy.clone(), Arc::new(LabelBook::default()));
    let at = BASE + 0x1000;
    let one = private(pop::WAIT_SAFE_FOR_RENDERING, &[1, 4]);
    busy.put(at, &one);
    r.run(at, one.len() as u32);
    assert_eq!(r.skips.count(name::DISPLAY_BUFFER_WAIT_TIMEOUT), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// Row 0122: private CONTEXT_STATE operation 3
// ---------------------------------------------------------------------------------------------

/// A reader over a sparse memory.
struct Rig {
    host: Arc<SparseHost>,
    reader: Reader,
    next: u64,
}

impl Rig {
    fn new() -> Rig {
        let host = Arc::new(SparseHost::new());
        let reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        Rig { host, reader, next: BASE }
    }

    fn run(&mut self, words: &[u32]) {
        let at = self.next;
        self.host.put(at, words);
        self.next += (4 * words.len() as u64 + 0x1FFF) & !0xFFF;
        self.reader.run(at, words.len() as u32);
    }

    fn ctx(&self, i: u32) -> u32 {
        self.reader.reg(Space::Ctx, i)
    }

    fn depth(&self) -> usize {
        self.reader.state().stack.len()
    }
}

/// The game's private CONTEXT_STATE packet (`hle/libs/agc_cmd.rs`: operation 0 clear, 1 push, 2 pop, 3 push and clear; the packet sizes are
/// 5, 27, 27 and 32 dwords for the four): operation 3 is a push of the context registers followed by a clear, so afterwards the stack is
/// one deeper holding the registers as they were, the context file is what operation 0 leaves (the clear values are the clear's own, not
/// asserted here), and a pop gives the pushed registers back. The SH and UC registers are not part of the pushed state. An operation
/// number the packet does not define is a named refusal that changes nothing.
#[test]
fn context_state_op_3_pushes_then_clears_and_pop_restores() {
    let set = |i: u32, v: u32| pkt(op::SET_CONTEXT_REG, &[i, v]);
    let reg_b = plain_ctx_reg();
    let mut rig = Rig::new();
    rig.run(&cat(&[set(5, 0x111), set(reg_b, 0x222), pkt(op::SET_SH_REG, &[9, 0x77])]));
    let before = rig.reader.state();
    assert_eq!((rig.ctx(5), rig.ctx(reg_b), rig.depth()), (0x111, 0x222, 0));

    // Operation 3.
    rig.run(&private(pop::CONTEXT_STATE, &[3]));
    let after = rig.reader.state();
    assert_eq!(after.stack, vec![before.ctx.clone()], "what was pushed is the context as it stood, one deep");
    assert_eq!((rig.ctx(5), rig.ctx(reg_b)), (0, 0), "the registers the packet set are cleared");
    assert_eq!(after.sh, before.sh, "the SH registers are not part of the pushed state and are not cleared");
    assert_eq!(after.uc, before.uc);
    // It is operation 1 then operation 0: another reader that runs them as two packets ends in the same state.
    let mut two = Rig::new();
    two.run(&cat(&[set(5, 0x111), set(reg_b, 0x222), pkt(op::SET_SH_REG, &[9, 0x77])]));
    two.run(&cat(&[private(pop::CONTEXT_STATE, &[1]), private(pop::CONTEXT_STATE, &[0])]));
    let want = two.reader.state();
    assert_eq!((after.ctx.clone(), after.stack.clone(), after.sh.clone(), after.uc.clone()), (want.ctx, want.stack, want.sh, want.uc));
    // A pop gives the pushed registers back.
    rig.run(&private(pop::CONTEXT_STATE, &[2]));
    assert_eq!((rig.ctx(5), rig.ctx(reg_b), rig.depth()), (0x111, 0x222, 0));
    assert_eq!(rig.reader.state().ctx, before.ctx);
    assert_eq!(census(&rig), clear_census(1), "the one clear is named by its own census and nothing else");

    // Two deep: each push keeps the registers of its own moment, and the pops come back in the reverse order.
    rig.run(&cat(&[private(pop::CONTEXT_STATE, &[3]), set(5, 0x333), private(pop::CONTEXT_STATE, &[3]), set(5, 0x444)]));
    assert_eq!((rig.ctx(5), rig.ctx(reg_b), rig.depth()), (0x444, 0, 2));
    rig.run(&private(pop::CONTEXT_STATE, &[2]));
    assert_eq!((rig.ctx(5), rig.ctx(reg_b), rig.depth()), (0x333, 0, 1), "the second push held 0x333, with the second register the first clear left");
    rig.run(&private(pop::CONTEXT_STATE, &[2]));
    assert_eq!((rig.ctx(5), rig.ctx(reg_b), rig.depth()), (0x111, 0x222, 0));
    assert_eq!(census(&rig), clear_census(3), "three clears in all, named by their own census and nothing else");
    rig.run(&private(pop::CONTEXT_STATE, &[2]));
    assert_eq!(rig.skip(name::CONTEXT_POP_EMPTY), 1, "a pop with nothing pushed is named");
    assert_eq!((rig.ctx(5), rig.depth()), (0x111, 0), "and changes nothing");

    // Must change nothing: an operation the packet does not define leaves the registers and the stack as they were (a named refusal).
    let held = rig.reader.state();
    rig.run(&private(pop::CONTEXT_STATE, &[4]));
    assert_eq!(rig.skip(name::CONTEXT_OP_UNKNOWN), 1);
    let now = rig.reader.state();
    assert_eq!((now.ctx, now.stack, now.sh), (held.ctx, held.stack, held.sh));

    // Must be named: a register write the table refuses is named by its address and keeps the value written; the clear does not hide it.
    let mut one = Rig::new();
    one.run(&set(UNLISTED_REG, 0x5));
    assert_eq!(one.ctx(UNLISTED_REG), 5);
    assert_eq!(census(&one), BTreeMap::from([("reg_unlisted_0x28018".to_string(), 1)]));
}

/// The register census one context clear adds (`regs::regdisp`, ctx-1070): the clear's values are not all from a primary source, so the clear
/// is named once (`clear_state_values_unsourced`), and each non-zero value the clear stores (`regvalid::console::clear_state`, which replaced
/// the old default table) to a register the disposition table refuses is named by its address, once per clear. The names come from the
/// engine's own clear tables and classes, not from a list here.
fn clear_census(clears: u64) -> BTreeMap<String, u64> {
    let mut want = BTreeMap::new();
    want.insert(CLEAR_STATE_VALUES_UNSOURCED.to_string(), clears);
    for &(i, _) in &clear_state().words {
        let i = u32::from(i);
        if let Some(c) = class_of_addr(CTX_BASE + 4 * i) {
            *want.entry(name_of(c, CTX_BASE + 4 * i).to_string()).or_insert(0) += clears;
        }
    }
    want
}

/// A context register the census does not name a write to and the clear leaves at zero, found by the engine's own tables: the lowest index
/// past the first 0x20 that is neither a refused class, nor a value the clear stores (`clear_state().words`: console and Mesa values), nor
/// one AMD's reset value gives a non-zero value (`clear_state().reset_words`). (Index 0x10, for one, clears to 0x8000_0200.)
fn plain_ctx_reg() -> u32 {
    let st = clear_state();
    let stored: std::collections::HashSet<u32> = st.words.iter().chain(st.reset_words.iter()).map(|d| u32::from(d.0)).collect();
    (0x20..CTX_DWORDS as u32).find(|&i| !stored.contains(&i) && class_of_addr(CTX_BASE + 4 * i).is_none()).expect("a plain context register")
}

fn census(rig: &Rig) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    rig.reader.skips.add_into(&mut out);
    out
}

/// An unlisted context register (`reg_unlisted_0x28018`: a write to it is named).
const UNLISTED_REG: u32 = 6;

impl Rig {
    fn skip(&self, n: &str) -> u64 {
        self.reader.skips.count(n)
    }
}
