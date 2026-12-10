//! Tests of the CP executor's CPU effect writes as events of the held-copy table (`Host::note_cpu_write`, `LiveHost::copy`,
//! `LiveHost::fill32`, the spine's `run_plain`): no game, no GPU. A recording host over a sparse memory for the reader's
//! calls, the live host over a heap buffer and a table of its own for the events, a fake device for the deferred words.

use super::super::copyfresh::{Basis, Cause, Freshness, Since, Source, Verdict};
use super::super::reader::Reader;
use super::super::submit::{Backend, BackendError, CmdId, Cfg, Effect, MAX_QUEUES, Spine, SubmitItem};
use super::{FlipInfo, Host, LabelBook, LiveCp, LiveHost, SparseHost, StreamWords, Stop};
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const BASE: u64 = 0x4_0000_0000;
const DST: u64 = BASE + 0x8000;
const SRC: u64 = BASE + 0x9000;

fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
    v.extend_from_slice(payload);
    v
}

fn lo(a: u64) -> u32 {
    a as u32
}

fn hi(a: u64) -> u32 {
    (a >> 32) as u32
}

/// WRITE_DATA to memory (destination 5) of `data`, with or without the address increment.
fn write_data(dst_sel: u32, no_incr: bool, a: u64, data: &[u32]) -> Vec<u32> {
    let mut p = vec![(dst_sel << 8) | ((no_incr as u32) << 16), lo(a), hi(a)];
    p.extend_from_slice(data);
    pkt(op::WRITE_DATA, &p)
}

/// DMA_DATA: `c1` carries the source and destination selects, `c6` the byte count and the flags (bits 26..29).
fn dma(c1: u32, src: u64, dst: u64, c6: u32) -> Vec<u32> {
    pkt(op::DMA_DATA, &[c1, lo(src), hi(src), lo(dst), hi(dst), c6])
}

const SAS: u32 = 1 << 26;
const DAS: u32 = 1 << 27;
const SAIC: u32 = 1 << 28;
const DAIC: u32 = 1 << 29;
/// Source select 2: the immediate dword in the source address word.
const FILL: u32 = 2 << 29;

// ---------------------------------------------------------------------------------------------
// A host that records what the reader asks of it
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    Copy(u64, u64, u64),
    Fill(u64, u32, u64),
    Note(u64, u64),
}

/// A sparse memory whose bulk calls are recorded (`LiveHost::copy` and `fill32` note their own range, `note_cpu_write` is
/// the call for the dword loops: both are listed, in order).
struct Probe {
    mem: SparseHost,
    calls: Mutex<Vec<Call>>,
}

impl Probe {
    fn new() -> Arc<Probe> {
        Arc::new(Probe { mem: SparseHost::new(), calls: Mutex::new(Vec::new()) })
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().clone()
    }
}

impl Host for Probe {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.mem.valid(a, len)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.mem.mapped(a, len)
    }
    fn rd32(&self, a: u64) -> u32 {
        self.mem.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.mem.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.mem.wr32(a, v)
    }
    fn wr64(&self, a: u64, v: u64) {
        self.mem.wr64(a, v)
    }
    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        self.mem.fill32(a, v, dwords);
        self.calls.lock().push(Call::Fill(a, v, dwords));
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.mem.copy(dst, src, bytes);
        self.calls.lock().push(Call::Copy(dst, src, bytes));
    }
    fn note_cpu_write(&self, a: u64, bytes: u64) {
        self.calls.lock().push(Call::Note(a, bytes));
    }
    fn clock(&self) -> u64 {
        self.mem.clock()
    }
    fn shutting_down(&self) -> bool {
        false
    }
    fn eop(&self, ctx: u32) {
        self.mem.eop(ctx)
    }
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        self.mem.flip(handle, index, arg)
    }
    fn display_busy(&self, handle: i32, index: i32) -> bool {
        self.mem.display_busy(handle, index)
    }
    fn note_flip(&self) -> u64 {
        self.mem.note_flip()
    }
    fn pause(&self, spins: u32) {
        self.mem.pause(spins)
    }
    fn wait_budget(&self) -> Duration {
        Duration::from_millis(10)
    }
}

struct Rig {
    host: Arc<Probe>,
    reader: Reader,
    next: u64,
}

impl Rig {
    fn new() -> Rig {
        let host = Probe::new();
        let reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        Rig { host, reader, next: BASE + 0x100_0000 }
    }

    fn run(&mut self, words: &[u32]) {
        let at = self.next;
        self.host.mem.put(at, words);
        self.next += 0x1000;
        self.reader.run(at, words.len() as u32);
    }
}

fn run(stream: Vec<u32>) -> (Vec<Call>, Rig) {
    let mut rig = Rig::new();
    rig.host.mem.put(SRC, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    rig.run(&stream);
    (rig.host.calls(), rig)
}

// ---------------------------------------------------------------------------------------------
// The reader, without a spine: WRITE_DATA and DMA_DATA run on the CPU
// ---------------------------------------------------------------------------------------------

#[test]
fn write_data_of_more_than_two_dwords_notes_its_run_once() {
    // PM4 WRITE_DATA (PAL `WriteDataIt`): destination select in bits 8..11, `wr_one_addr` (no increment) in bit 16.
    for (n, dst_sel) in [(3usize, 5u32), (4, 5), (7, 1), (4, 2)] {
        let data: Vec<u32> = (0..n as u32).map(|i| 0x100 + i).collect();
        let (calls, rig) = run(write_data(dst_sel, false, DST, &data));
        assert_eq!(calls, vec![Call::Note(DST, 4 * n as u64)], "{n} dwords, destination {dst_sel}");
        for (i, v) in data.iter().enumerate() {
            assert_eq!(rig.host.mem.get(DST + 4 * i as u64), *v, "the words are written before the note");
        }
        assert_eq!(rig.reader.counts.labels, 0, "a bulk run is not a label");
    }
}

#[test]
fn write_data_without_increment_notes_the_one_dword_it_writes() {
    for n in [2usize, 3, 5] {
        let data: Vec<u32> = (0..n as u32).map(|i| 0x200 + i).collect();
        let (calls, rig) = run(write_data(5, true, DST, &data));
        assert_eq!(calls, vec![Call::Note(DST, 4)], "{n} dwords with no increment");
        assert_eq!(rig.host.mem.get(DST), *data.last().unwrap(), "the last word stays");
    }
}

#[test]
fn a_label_class_write_data_notes_nothing() {
    // One dword (with or without increment), and two dwords with increment (a 64-bit value): the named hole (row 0014).
    for (no_incr, data) in [(false, vec![7u32]), (true, vec![7]), (false, vec![7, 8])] {
        let (calls, rig) = run(write_data(5, no_incr, DST, &data));
        assert_eq!(calls, vec![], "no_incr {no_incr}, {} dwords", data.len());
        assert_eq!(rig.reader.counts.labels, 1);
        assert_eq!(rig.host.mem.get(DST), 7);
    }
    // No data words at all.
    let (calls, _) = run(write_data(5, false, DST, &[]));
    assert_eq!(calls, vec![]);
}

#[test]
fn write_data_to_a_register_or_outside_memory_notes_nothing() {
    // Destination 0 is a register write; 7 is not a destination this executor runs (named); neither writes guest memory.
    for dst_sel in [0u32, 7] {
        let (calls, _) = run(write_data(dst_sel, false, DST, &[1, 2, 3, 4]));
        assert_eq!(calls, vec![], "destination {dst_sel}");
    }
    // A destination the host does not map: refused by name, nothing written, nothing noted.
    let mut rig = Rig::new();
    rig.host.mem.set_limits(u64::MAX, BASE + 0x1000_0000);
    rig.run(&write_data(5, false, BASE + 0x2000_0000, &[1, 2, 3, 4]));
    assert_eq!(rig.host.calls(), vec![]);
    assert_eq!(rig.reader.skips.count(super::name::WRITE_DATA_OUTSIDE_MEMORY), 1);
}

#[test]
fn dma_data_copy_asks_the_host_for_one_copy_which_notes_itself() {
    // Source select 0 (memory) and 3 (the port's DMA source mode): both copy memory to memory. The live host's `copy` is the
    // writer, and it notes (dst, bytes) itself, so the reader adds no second note.
    for src_sel in [0u32, 3] {
        let (calls, rig) = run(dma(src_sel << 29, SRC, DST, 64));
        assert_eq!(calls, vec![Call::Copy(DST, SRC, 64)], "source select {src_sel}");
        assert_eq!(rig.host.mem.get(DST + 60), 16);
    }
}

#[test]
fn dma_data_copy_by_dword_notes_a_destination_that_moves_and_not_one_that_stays() {
    // Source address constant, destination moving: 4 dwords written to 4 places: one note of the run after the loop.
    let (calls, rig) = run(dma(0, SRC, DST, 16 | SAIC));
    assert_eq!(calls, vec![Call::Note(DST, 16)]);
    assert_eq!(rig.host.mem.get(DST + 12), 1, "the constant source dword went to every place");
    // Destination constant: one dword written again and again: the label class (the named hole), no note.
    let (calls, _) = run(dma(0, SRC, DST, 16 | DAIC));
    assert_eq!(calls, vec![]);
    let (calls, _) = run(dma(0, SRC, DST, 16 | SAIC | DAIC));
    assert_eq!(calls, vec![]);
    // A run of less than a dword is nothing.
    let (calls, _) = run(dma(0, SRC, DST, 3 | SAIC));
    assert_eq!(calls, vec![]);
}

#[test]
fn dma_data_fill_asks_the_host_for_one_fill_and_a_constant_destination_is_a_dword() {
    let (calls, rig) = run(dma(FILL, 0xAB, DST, 64));
    assert_eq!(calls, vec![Call::Fill(DST, 0xAB, 16)]);
    assert_eq!(rig.host.mem.get(DST + 60), 0xAB);
    // A fill with a constant destination is one dword (the label class): a single write, no fill and no note.
    let (calls, rig) = run(dma(FILL, 0xAB, DST, 64 | DAIC));
    assert_eq!(calls, vec![]);
    assert_eq!(rig.host.mem.get(DST), 0xAB);
}

#[test]
fn dma_data_to_a_register_or_gds_or_from_a_register_source_changes_nothing_noted_about_memory() {
    // Destination select 1, or the destination-address-space bit: refused by name, nothing written.
    for c in [dma(1 << 20, SRC, DST, 64), dma(0, SRC, DST, 64 | DAS), dma(FILL, 5, DST, 0)] {
        let (calls, rig) = run(c);
        assert_eq!(calls, vec![]);
        assert_eq!(rig.host.mem.get(DST), 0);
    }
}

// ---------------------------------------------------------------------------------------------
// A queue with a spine: the words are written when the batch is done, and noted there
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct Dev {
    top: [AtomicU64; MAX_QUEUES],
}

impl Backend for Dev {
    fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(100)
    }
    fn wait_barrier(&self, _cmd: CmdId) {}
    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        for i in items {
            self.top[slot].fetch_max(i.value, Ordering::SeqCst);
        }
        Ok(())
    }
    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        Ok(self.top[slot].load(Ordering::SeqCst))
    }
    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
    }
}

struct SpineRig {
    host: Arc<Probe>,
    spine: Arc<Spine>,
    reader: Reader,
    slot: usize,
    next: u64,
}

impl SpineRig {
    fn new() -> SpineRig {
        let host = Probe::new();
        let spine = Spine::new(Arc::new(Dev::default()), host.clone(), Cfg::default());
        let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        reader.spine = Some((spine.clone(), slot));
        SpineRig { host, spine, reader, slot, next: BASE + 0x100_0000 }
    }

    /// A pending end-of-pipe effect ahead of everything the reader writes next: its words are deferred behind it.
    fn pend(&self) {
        self.spine.release(self.slot, vec![Effect::Label { addr: BASE + 0x7000, value: 1, wide: false }]).unwrap();
    }

    fn run(&mut self, words: &[u32]) {
        let at = self.next;
        self.host.mem.put(at, words);
        self.next += 0x1000;
        self.reader.run(at, words.len() as u32);
    }

    /// The submission ends, the device completes it, and the completion pass runs the effects.
    fn finish(&self) {
        self.spine.end_submission(self.slot, 1, true).unwrap();
        self.spine.step(Instant::now());
    }
}

#[test]
fn deferred_bulk_words_are_noted_when_they_are_written_and_not_before() {
    let mut r = SpineRig::new();
    r.pend();
    r.run(&write_data(5, false, DST, &[11, 12, 13, 14]));
    assert_eq!(r.host.mem.get(DST), 0, "the words wait behind the pending effect");
    assert_eq!(r.host.calls(), vec![], "no event until the memory changes");
    r.finish();
    assert_eq!(r.host.mem.get(DST + 12), 14);
    assert_eq!(r.host.calls(), vec![Call::Note(DST, 16)], "one event for the run, after the write");
}

#[test]
fn bulk_words_written_at_once_by_a_queue_are_noted_once() {
    let mut r = SpineRig::new();
    r.run(&write_data(5, false, DST, &[11, 12, 13]));
    assert_eq!(r.host.mem.get(DST + 8), 13);
    assert_eq!(r.host.calls(), vec![Call::Note(DST, 12)]);
    // No increment: the one dword.
    let mut r = SpineRig::new();
    r.pend();
    r.run(&write_data(5, true, DST, &[5, 6, 7]));
    r.finish();
    assert_eq!(r.host.mem.get(DST), 7);
    assert_eq!(r.host.calls(), vec![Call::Note(DST, 4)]);
}

#[test]
fn label_class_words_of_a_queue_note_nothing_written_at_once_or_deferred() {
    for pend in [false, true] {
        for (no_incr, data) in [(false, vec![7u32]), (true, vec![7]), (false, vec![7, 8])] {
            let mut r = SpineRig::new();
            if pend {
                r.pend();
            }
            r.run(&write_data(5, no_incr, DST, &data));
            r.finish();
            assert_eq!(r.host.mem.get(DST), 7, "pend {pend} no_incr {no_incr}");
            assert_eq!(r.host.calls(), vec![], "pend {pend} no_incr {no_incr} {} dwords", data.len());
        }
    }
}

#[test]
fn the_words_of_a_copy_data_immediate_a_cpu_effect_writes_are_the_label_class() {
    // COPY_DATA of an immediate (source select 5) to memory (destination 5), 64-bit: two words, no packet label. Behind a
    // pending effect of a live queue whose stream takes none of them, a CPU effect writes them: not a bulk run.
    let mut r = SpineRig::new();
    let live = Arc::new(StreamAll { recorded: 0, ops: Mutex::new(Vec::new()) });
    r.reader.live = Some(live.clone());
    r.pend();
    r.run(&pkt(op::COPY_DATA, &[5 | (5 << 8) | (1 << 16), 0xAAAA, 0xBBBB, lo(DST), hi(DST)]));
    r.finish();
    assert_eq!(*live.ops.lock(), vec!["words", "cpu_words"]);
    assert_eq!(r.host.mem.get(DST), 0xAAAA, "the CPU effect wrote them");
    assert_eq!(r.host.calls(), vec![]);
}

/// A live engine's CP interface that records every operation in the stream.
struct StreamAll {
    recorded: usize,
    ops: Mutex<Vec<&'static str>>,
}

impl LiveCp for StreamAll {
    fn recording(&self) -> bool {
        true
    }
    fn stream_words(&self, words: &[(u64, u32)], _label: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> {
        self.ops.lock().push("words");
        let recorded = self.recorded.min(words.len());
        Ok(StreamWords { recorded, batch: Some(1), refused: (recorded < words.len()).then_some("test_not_recorded") })
    }
    fn cpu_words(&self, _words: &[(u64, u32)], _batch: u64, _stream: bool) -> Result<(), &'static str> {
        self.ops.lock().push("cpu_words");
        Ok(())
    }
    fn copy(&self, _dst: u64, _src: u64, _bytes: u64) -> Result<(), &'static str> {
        self.ops.lock().push("copy");
        Ok(())
    }
    fn fill(&self, _dst: u64, _value: u32, _bytes: u64) -> Result<(), &'static str> {
        self.ops.lock().push("fill");
        Ok(())
    }
}

#[test]
fn packets_recorded_into_the_stream_note_nothing() {
    // The stream is their writer (a device write): WRITE_DATA words, a DMA copy and a DMA fill.
    let mut r = SpineRig::new();
    let live = Arc::new(StreamAll { recorded: usize::MAX, ops: Mutex::new(Vec::new()) });
    r.reader.live = Some(live.clone());
    r.pend();
    r.run(&write_data(5, false, DST, &[1, 2, 3, 4]));
    r.run(&dma(0, SRC, DST + 0x100, 64));
    r.run(&dma(FILL, 9, DST + 0x200, 64));
    r.finish();
    assert_eq!(*live.ops.lock(), vec!["words", "copy", "fill"]);
    assert_eq!(r.host.calls(), vec![], "the host copied, filled and noted nothing");
    assert_eq!(r.host.mem.get(DST), 0, "the CPU wrote none of it");
}

#[test]
fn a_run_the_stream_took_in_part_notes_only_the_words_the_cpu_wrote() {
    // The stream recorded the first two of four words; the other two are a CPU effect (the stream refused them, named).
    let mut r = SpineRig::new();
    let live = Arc::new(StreamAll { recorded: 2, ops: Mutex::new(Vec::new()) });
    r.reader.live = Some(live.clone());
    r.pend();
    r.run(&write_data(5, false, DST, &[1, 2, 3, 4]));
    r.finish();
    assert_eq!(*live.ops.lock(), vec!["words", "cpu_words"]);
    assert_eq!(r.host.mem.get(DST), 0, "the stream's words are not written by the CPU");
    assert_eq!(r.host.mem.get(DST + 8), 3);
    assert_eq!(r.host.calls(), vec![Call::Note(DST + 8, 8)]);
}

// ---------------------------------------------------------------------------------------------
// The live host: the events, with a table of its own
// ---------------------------------------------------------------------------------------------

fn table() -> &'static Freshness {
    let t: &'static Freshness = Box::leak(Box::new(Freshness::new()));
    t.wire(Source::PortWrites);
    t.wire(Source::ProtectionChanges);
    t
}

fn events(t: &Freshness) -> Vec<(u64, u64)> {
    match t.events_since(0) {
        Since::Ranges(v, _) => v,
        Since::Lost(_) => panic!("events lost"),
    }
}

const RO: &dyn Fn(&[(u64, u64)]) -> bool = &|_| true;

#[test]
fn live_host_copy_notes_its_destination_range_after_the_write() {
    let t = table();
    let host = LiveHost::with_table(t);
    let src: Vec<u8> = (0..64u8).collect();
    let mut dst = vec![0u8; 128];
    let d = dst.as_mut_ptr() as u64 + 16;
    host.copy(d, src.as_ptr() as u64, 64);
    assert_eq!(&dst[16..80], &src[..], "the bytes moved");
    assert_eq!(events(t), vec![(d, d + 64)], "one event, exactly the destination");
    // Overlapping, as memmove does: still the destination only.
    let t = table();
    let host = LiveHost::with_table(t);
    let s = dst.as_mut_ptr() as u64 + 16;
    host.copy(s + 8, s, 32);
    assert_eq!(events(t), vec![(s + 8, s + 40)]);
    // A copy of no bytes is no event.
    let t = table();
    LiveHost::with_table(t).copy(d, s, 0);
    assert_eq!(events(t), vec![]);
}

#[test]
fn live_host_fill32_is_one_fill_and_one_event_for_a_bulk_fill() {
    let t = table();
    let host = LiveHost::with_table(t);
    let mut mem = vec![0u8; 256];
    let a = mem.as_mut_ptr() as u64 + 4;
    host.fill32(a, 0xA1B2_C3D4, 16);
    for i in 0..16 {
        assert_eq!(&mem[4 + 4 * i..8 + 4 * i], &0xA1B2_C3D4u32.to_ne_bytes());
    }
    assert_eq!(mem[3], 0);
    assert_eq!(mem[68], 0, "one past the fill");
    assert_eq!(events(t), vec![(a, a + 64)], "one event, not one per dword");
    // Two dwords is bulk; one dword is the DMA dword class (a label by the packet's purpose: the named hole); none is nothing.
    let t = table();
    let host = LiveHost::with_table(t);
    host.fill32(a, 1, 2);
    assert_eq!(events(t), vec![(a, a + 8)]);
    let t = table();
    let host = LiveHost::with_table(t);
    host.fill32(a, 7, 1);
    host.fill32(a, 7, 0);
    assert_eq!(events(t), vec![]);
    assert_eq!(&mem[4..8], &7u32.to_ne_bytes(), "the one dword was written");
}

#[test]
fn live_host_note_cpu_write_is_one_range_event_and_an_empty_range_is_none() {
    let t = table();
    let host = LiveHost::with_table(t);
    host.note_cpu_write(0x6b00_0000_1000, 48);
    host.note_cpu_write(0x6b00_0000_2000, 0);
    assert_eq!(events(t), vec![(0x6b00_0000_1000, 0x6b00_0000_1030)]);
    // A host with no live consumers (the sparse memory) has no table: nothing happens.
    SparseHost::new().note_cpu_write(0x6b00_0000_1000, 48);
}

#[test]
fn a_copy_over_a_held_surface_retires_it_and_a_copy_elsewhere_changes_nothing() {
    let t = table();
    let host = LiveHost::with_table(t);
    let mut buf = vec![0u8; 0x400];
    let b = buf.as_mut_ptr() as u64;
    let src = vec![9u8; 0x100];
    // Two held copies: one over buf[0x100..0x180), one far from anything the host writes.
    let near = t.insert_copy(&[(b + 0x100, 0x80)], t.stamp(), Basis::ReadOnlyPages);
    let far = t.insert_copy(&[(0x6c00_0000_0000, 0x80)], t.stamp(), Basis::ReadOnlyPages);
    assert_eq!((t.reuse(near, RO), t.reuse(far, RO)), (Verdict::Fresh, Verdict::Fresh));
    // A copy next to the near one, not meeting it: both stay fresh (must change nothing).
    host.copy(b + 0x180, src.as_ptr() as u64, 0x80);
    host.fill32(b, 5, 16);
    assert_eq!((t.reuse(near, RO), t.reuse(far, RO)), (Verdict::Fresh, Verdict::Fresh));
    // A copy that reaches into it retires it, and only it.
    host.copy(b + 0x17C, src.as_ptr() as u64, 8);
    assert_eq!(t.reuse(near, RO), Verdict::Rebuild(Cause::Event));
    assert_eq!(t.reuse(far, RO), Verdict::Fresh);
    // So does a fill.
    let again = t.insert_copy(&[(b + 0x200, 0x40)], t.stamp(), Basis::ReadOnlyPages);
    assert_eq!(t.reuse(again, RO), Verdict::Fresh);
    host.fill32(b + 0x210, 3, 4);
    assert_eq!(t.reuse(again, RO), Verdict::Rebuild(Cause::Event));
}
