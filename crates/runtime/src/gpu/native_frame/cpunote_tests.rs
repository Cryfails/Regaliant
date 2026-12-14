//! Tests of the CP executor's CPU effect writes as events of the held-copy table (`Host::note_cpu_write`, `LiveHost::copy`,
//! `LiveHost::fill32`, the spine's `run_plain`) and of its label-class writes (`Host::note_cpu_label`: asked of the table, an event
//! only over a held copy; row `L1-trw-0014`): no game, no GPU. A recording host over a sparse memory for the reader's
//! calls, the live host over a heap buffer and a table of its own for the events, a fake device for the deferred words.

use super::super::copyfresh::{self, Basis, Cause, Event, Freshness, Since, Source, Verdict};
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
    /// A label-class write the host was told of (`note_cpu_label`).
    Label(u64, u64),
}

/// A sparse memory whose bulk calls are recorded (`LiveHost::copy` and `fill32` note their own range, `note_cpu_write` is
/// the call for the dword loops: both are listed, in order).
struct Probe {
    mem: SparseHost,
    calls: Mutex<Vec<Call>>,
    watched_io: Mutex<Vec<&'static str>>,
    /// The table the notes are events of, when the test wants the verdicts too (what `LiveHost` does with its own).
    table: Option<&'static Freshness>,
}

impl Probe {
    fn new() -> Arc<Probe> {
        Arc::new(Probe { mem: SparseHost::new(), calls: Mutex::new(Vec::new()), watched_io: Mutex::new(Vec::new()), table: None })
    }

    fn over(t: &'static Freshness) -> Arc<Probe> {
        Arc::new(Probe { mem: SparseHost::new(), calls: Mutex::new(Vec::new()), watched_io: Mutex::new(Vec::new()), table: Some(t) })
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().clone()
    }

    fn watch_destination(&self, addr: u64, op: &'static str) {
        if (DST..DST + 8).contains(&addr) {
            self.watched_io.lock().push(op);
        }
    }
}

impl Host for Probe {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.mem.valid(a, len)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.watch_destination(a, "mapped");
        self.mem.mapped(a, len)
    }
    fn rd32(&self, a: u64) -> u32 {
        self.watch_destination(a, "rd32");
        self.mem.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.watch_destination(a, "rd64");
        self.mem.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.watch_destination(a, "wr32");
        self.mem.wr32(a, v)
    }
    fn wr64(&self, a: u64, v: u64) {
        self.watch_destination(a, "wr64");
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
        if let Some(t) = self.table {
            t.invalidate(a, bytes, Event::PortWrite);
        }
    }
    fn note_cpu_label(&self, a: u64, bytes: u64) {
        self.calls.lock().push(Call::Label(a, bytes));
        if let Some(t) = self.table {
            t.invalidate_label(a, bytes, Event::PortWrite);
        }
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
        Rig::on(Probe::new())
    }

    fn on(host: Arc<Probe>) -> Rig {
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
fn a_label_class_write_data_is_told_as_a_label_and_not_as_a_bulk_run() {
    // One dword (with or without increment), and two dwords with increment (a 64-bit value): row 0014.
    for (dst_sel, no_incr, data) in [(5u32, false, vec![7u32]), (5, true, vec![7]), (5, false, vec![7, 8]), (1, false, vec![7]), (2, true, vec![7])] {
        let (calls, rig) = run(write_data(dst_sel, no_incr, DST, &data));
        let bytes = if data.len() == 2 { 8 } else { 4 };
        assert_eq!(calls, vec![Call::Label(DST, bytes)], "destination {dst_sel}, no_incr {no_incr}, {} dwords", data.len());
        assert_eq!(rig.reader.counts.labels, 1);
        assert_eq!(rig.host.mem.get(DST), 7);
    }
    // No data words at all.
    let (calls, rig) = run(write_data(5, false, DST, &[]));
    assert_eq!(calls, vec![]);
    assert!(rig.host.watched_io.lock().is_empty());
    assert_eq!(rig.reader.skips.count(super::name::WRITE_DATA_ZERO_TRANSFER_UNPROVEN), 1);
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
    // Destination constant: one dword written again and again: the label class, told as one dword.
    let (calls, _) = run(dma(0, SRC, DST, 16 | DAIC));
    assert_eq!(calls, vec![Call::Label(DST, 4)]);
    let (calls, _) = run(dma(0, SRC, DST, 16 | SAIC | DAIC));
    assert_eq!(calls, vec![Call::Label(DST, 4)]);
    // A run of less than a dword is nothing.
    let (calls, _) = run(dma(0, SRC, DST, 3 | SAIC));
    assert_eq!(calls, vec![]);
}

#[test]
fn dma_data_fill_asks_the_host_for_one_fill_and_a_constant_destination_is_a_dword() {
    let (calls, rig) = run(dma(FILL, 0xAB, DST, 64));
    assert_eq!(calls, vec![Call::Fill(DST, 0xAB, 16)]);
    assert_eq!(rig.host.mem.get(DST + 60), 0xAB);
    // A fill with a constant destination is one dword (the label class): a single write, no fill, told as a label.
    let (calls, rig) = run(dma(FILL, 0xAB, DST, 64 | DAIC));
    assert_eq!(calls, vec![Call::Label(DST, 4)]);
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

/// Where `SpineRig::pend` puts its label.
const PEND: u64 = BASE + 0x7000;

struct SpineRig {
    host: Arc<Probe>,
    spine: Arc<Spine>,
    reader: Reader,
    slot: usize,
    next: u64,
}

impl SpineRig {
    fn new() -> SpineRig {
        SpineRig::on(Probe::new())
    }

    fn on(host: Arc<Probe>) -> SpineRig {
        let spine = Spine::new(Arc::new(Dev::default()), host.clone(), Cfg::default());
        let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        reader.spine = Some((spine.clone(), slot));
        SpineRig { host, spine, reader, slot, next: BASE + 0x100_0000 }
    }

    /// A pending end-of-pipe effect ahead of everything the reader writes next: its words are deferred behind it.
    fn pend(&self) {
        self.spine.release(self.slot, vec![Effect::Label { addr: PEND, value: 1, wide: false }]).unwrap();
    }

    /// What the host was told, without the pending effect's own label.
    fn calls(&self) -> Vec<Call> {
        self.host.calls().into_iter().filter(|c| *c != Call::Label(PEND, 4)).collect()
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
fn cp3resid_empty_write_never_kicks_the_spine_and_data_forms_keep_their_effects() {
    for pending in [false, true] {
        for (fixed, data, expected) in [
            (false, vec![13], Call::Label(DST, 4)),
            (false, vec![13, 17], Call::Label(DST, 8)),
            (true, vec![13, 17], Call::Note(DST, 4)),
        ] {
            let mut r = SpineRig::new();
            if pending {
                r.pend();
            }
            r.run(&write_data(5, fixed, DST, &[]));
            assert!(r.calls().is_empty() && r.host.watched_io.lock().is_empty());
            assert_eq!(r.reader.counts.write_data, 0);
            assert_eq!(r.reader.skips.count(super::name::WRITE_DATA_ZERO_TRANSFER_UNPROVEN), 1);
            if pending {
                assert_eq!(r.host.mem.get(PEND), 0);
            }
            r.run(&write_data(5, fixed, DST, &data));
            if pending {
                assert!(r.calls().is_empty());
                r.finish();
            }
            assert_eq!(r.calls(), [expected]);
            assert_eq!(r.host.mem.get(DST), if fixed { 17 } else { 13 });
            assert_eq!(r.host.mem.get(DST + 4), if !fixed && data.len() == 2 { 17 } else { 0 });
            assert_eq!(r.reader.counts.write_data, 1);
        }
    }
}

#[test]
fn deferred_bulk_words_are_noted_when_they_are_written_and_not_before() {
    let mut r = SpineRig::new();
    r.pend();
    r.run(&write_data(5, false, DST, &[11, 12, 13, 14]));
    assert_eq!(r.host.mem.get(DST), 0, "the words wait behind the pending effect");
    assert_eq!(r.calls(), vec![], "no event until the memory changes");
    r.finish();
    assert_eq!(r.host.mem.get(DST + 12), 14);
    assert_eq!(r.calls(), vec![Call::Note(DST, 16)], "one event for the run, after the write");
}

#[test]
fn bulk_words_written_at_once_by_a_queue_are_noted_once() {
    let mut r = SpineRig::new();
    r.run(&write_data(5, false, DST, &[11, 12, 13]));
    assert_eq!(r.host.mem.get(DST + 8), 13);
    assert_eq!(r.calls(), vec![Call::Note(DST, 12)]);
    // No increment: the one dword.
    let mut r = SpineRig::new();
    r.pend();
    r.run(&write_data(5, true, DST, &[5, 6, 7]));
    r.finish();
    assert_eq!(r.host.mem.get(DST), 7);
    assert_eq!(r.calls(), vec![Call::Note(DST, 4)]);
}

#[test]
fn label_class_words_of_a_queue_are_told_as_labels_written_at_once_or_deferred() {
    for pend in [false, true] {
        for (no_incr, data) in [(false, vec![7u32]), (true, vec![7]), (false, vec![7, 8])] {
            let mut r = SpineRig::new();
            if pend {
                r.pend();
            }
            r.run(&write_data(5, no_incr, DST, &data));
            r.finish();
            assert_eq!(r.host.mem.get(DST), 7, "pend {pend} no_incr {no_incr}");
            let bytes = if data.len() == 2 { 8 } else { 4 };
            assert_eq!(r.calls(), vec![Call::Label(DST, bytes)], "pend {pend} no_incr {no_incr} {} dwords", data.len());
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
    assert_eq!(r.calls(), vec![Call::Label(DST, 8)], "a label class run: told as a label, not as a bulk run");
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
    fn stream_words(&self, _at: crate::gpu::native_frame::compute::At, words: &[(u64, u32)], _label: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> {
        self.ops.lock().push("words");
        let recorded = self.recorded.min(words.len());
        Ok(StreamWords { recorded, batch: Some(1), refused: (recorded < words.len()).then_some("test_not_recorded") })
    }
    fn cpu_words(&self, _at: crate::gpu::native_frame::compute::At, _words: &[(u64, u32)], _batch: u64, _stream: bool) -> Result<(), &'static str> {
        self.ops.lock().push("cpu_words");
        Ok(())
    }
    fn copy(&self, _at: crate::gpu::native_frame::compute::At, _dst: u64, _src: u64, _bytes: u64) -> Result<(), &'static str> {
        self.ops.lock().push("copy");
        Ok(())
    }
    fn fill(&self, _at: crate::gpu::native_frame::compute::At, _dst: u64, _value: u32, _bytes: u64) -> Result<(), &'static str> {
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
    assert_eq!(r.calls(), vec![], "the host copied, filled and noted nothing");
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
    assert_eq!(r.calls(), vec![Call::Note(DST + 8, 8)]);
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

// ---------------------------------------------------------------------------------------------
// Label-class writes (row L1-trw-0014): every form is told at its real writer; the table makes an event only over a held copy
// ---------------------------------------------------------------------------------------------

/// COPY_DATA: source select, destination select, 64-bit, the source value or address, the destination address.
fn copy_data(src: u32, dst: u32, wide: bool, src_v: u64, dst_a: u64) -> Vec<u32> {
    pkt(op::COPY_DATA, &[src | (dst << 8) | ((wide as u32) << 16), lo(src_v), hi(src_v), lo(dst_a), hi(dst_a)])
}

/// RELEASE_MEM: the data select (1 a 32-bit label, 2 a 64-bit label, 3 the GPU clock, 4 the system clock: no write) with no interrupt, event_index
/// 5 `end_of_pipe` (PAL `PM4_ME_RELEASE_MEM` ordinal2 bits 11:8; the reader carries out only 5 and 6).
fn release_mem(data_sel: u32, a: u64, data: u64) -> Vec<u32> {
    release_mem_at(5, data_sel, a, data)
}

/// RELEASE_MEM with a given event_index (ordinal2 bits 11:8).
fn release_mem_at(event_index: u32, data_sel: u32, a: u64, data: u64) -> Vec<u32> {
    pkt(op::RELEASE_MEM, &[event_index << 8, data_sel << 29, lo(a), hi(a), lo(data), hi(data), 0])
}

/// Every label form a CP effect writes on the CPU with no spine: the packet, and the guest bytes it writes.
fn label_forms() -> Vec<(&'static str, Vec<u32>, (u64, u64))> {
    let d = DST;
    let mut v = vec![
        ("write_data one dword", write_data(5, false, d, &[7]), (d, 4)),
        ("write_data one dword, no increment", write_data(5, true, d, &[7]), (d, 4)),
        ("write_data 64-bit pair", write_data(5, false, d, &[7, 8]), (d, 8)),
        ("write_data one dword, destination 1", write_data(1, false, d, &[7]), (d, 4)),
        ("write_data one dword, destination 2", write_data(2, false, d, &[7]), (d, 4)),
        ("dma_data copy by dword, constant destination", dma(0, SRC, d, 16 | DAIC), (d, 4)),
        ("dma_data copy, constant source and destination", dma(0, SRC, d, 16 | SAIC | DAIC), (d, 4)),
        ("dma_data fill, constant destination", dma(FILL, 0xAB, d, 64 | DAIC), (d, 4)),
        // A register source (PAL `src_addr_using_sas` 0 with `sas` 1: the source address is a register): its register file value is written; the
        // register is one of the file's windows. One dword: with the source incrementing (`saic` 0) more than one dword is refused by `refuse_form`.
        ("dma_data register source, constant destination", dma(0, REG_SRC, d, 4 | DAIC | SAS), (d, 4)),
    ];
    // COPY_DATA of every source the executor writes on the CPU (register 0, memory 1 and 2, immediate 5), 32 and 64 bits, to memory 1, 2, 5.
    // (The clock, source 9, is not a CPU write: the word is the device's timestamp, written at completion or not at all, `gamestamp`.)
    for (name, src, src_v) in [("register", 0u32, REG_SRC), ("memory 1", 1, SRC), ("memory 2", 2, SRC), ("immediate", 5, 0x77)] {
        for (wide, bytes) in [(false, 4u64), (true, 8)] {
            for dst in [1u32, 2, 5] {
                let n: &'static str = Box::leak(format!("copy_data {name} -> destination {dst}, {} bits", bytes * 8).into_boxed_str());
                v.push((n, copy_data(src, dst, wide, src_v, d), (d, bytes)));
            }
        }
    }
    // RELEASE_MEM: the 32-bit label and the 64-bit label (data select 3, the GPU clock, is the device's timestamp, and select 4 writes nothing).
    for (sel, bytes) in [(1u32, 4u64), (2, 8)] {
        let n: &'static str = Box::leak(format!("release_mem data select {sel}").into_boxed_str());
        v.push((n, release_mem(sel, d, 0xCAFE_F00D), (d, bytes)));
    }
    v
}

/// A register address inside the context window of the register file (a COPY_DATA register source or a DMA_DATA register source).
const REG_SRC: u64 = 0x28000;

/// A held copy over the page `DST` is in, and one far away.
fn held(t: &Freshness) -> (copyfresh::CopyId, copyfresh::CopyId) {
    let near = t.insert_copy(&[(DST & !0xFFF, 0x1000)], t.stamp(), Basis::ReadOnlyPages);
    let far = t.insert_copy(&[(0x6c00_0000_0000, 0x1000)], t.stamp(), Basis::ReadOnlyPages);
    (near, far)
}

#[test]
fn each_label_form_over_a_held_copy_invalidates_it_with_an_event_of_exactly_the_word() {
    for (name, packet, (a, bytes)) in label_forms() {
        let t = table();
        let (near, far) = held(t);
        let mut rig = Rig::on(Probe::over(t));
        rig.host.mem.put(SRC, &[1, 2, 3, 4]);
        rig.run(&packet);
        assert_eq!(t.reuse(near, RO), Verdict::Rebuild(Cause::Event), "{name}");
        assert_eq!(t.reuse(far, RO), Verdict::Fresh, "{name}");
        assert_eq!(events(t), vec![(a, a + bytes)], "{name}: one event, the bytes the packet wrote");
        assert_eq!(t.label_counts(), (1, 0), "{name}");
    }
}

#[test]
fn each_label_form_elsewhere_inserts_nothing() {
    for (name, packet, _) in label_forms() {
        let t = table();
        // The only held copies are far from the word.
        let far = t.insert_copy(&[(0x6c00_0000_0000, 0x2000)], t.stamp(), Basis::ReadOnlyPages);
        let mut rig = Rig::on(Probe::over(t));
        rig.host.mem.put(SRC, &[1, 2, 3, 4]);
        rig.run(&packet);
        assert_eq!(t.reuse(far, RO), Verdict::Fresh, "{name}");
        assert_eq!(events(t), vec![], "{name}: no event");
        assert_eq!(t.cost().0, 0, "{name}: no interval insert");
        assert_eq!(t.latest(), 0, "{name}: no cursor sees news");
        assert_eq!(t.label_counts(), (0, 1), "{name}: one skipped write");
        assert!(rig.host.calls().iter().all(|c| matches!(c, Call::Label(..))), "{name}: told as a label, never as a bulk run");
    }
}

#[test]
fn each_label_form_a_queue_writes_is_an_event_over_a_held_copy_and_none_elsewhere() {
    // Written at once and deferred behind a pending effect: the completion pass is the writer. The pending effect's own label is the
    // 4 bytes at PEND (a label too: a miss here, since nothing is held over it).
    let forms: Vec<(&str, Vec<u32>, (u64, u64))> = vec![
        ("write_data one dword", write_data(5, false, DST, &[7]), (DST, 4)),
        ("write_data one dword, no increment", write_data(5, true, DST, &[7]), (DST, 4)),
        ("write_data 64-bit pair", write_data(5, false, DST, &[7, 8]), (DST, 8)),
        ("release_mem 32-bit label", release_mem(1, DST, 5), (DST, 4)),
        ("release_mem 64-bit label", release_mem(2, DST, 5), (DST, 8)),
    ];
    for pend in [false, true] {
        for (name, packet, (a, bytes)) in &forms {
            // Over a held copy.
            let t = table();
            let (near, far) = held(t);
            let mut r = SpineRig::on(Probe::over(t));
            if pend {
                r.pend();
            }
            r.run(packet);
            r.finish();
            assert_eq!(t.reuse(near, RO), Verdict::Rebuild(Cause::Event), "{name}, pend {pend}");
            assert_eq!(t.reuse(far, RO), Verdict::Fresh, "{name}, pend {pend}");
            let ev = events(t);
            assert_eq!(ev.last(), Some(&(*a, a + bytes)), "{name}, pend {pend}: the event is the bytes written");
            assert_eq!(ev.len(), 1, "{name}, pend {pend}: one event for the one word (the pending label is a miss)");
            // Elsewhere.
            let t = table();
            let far = t.insert_copy(&[(0x6c00_0000_0000, 0x2000)], t.stamp(), Basis::ReadOnlyPages);
            let mut r = SpineRig::on(Probe::over(t));
            if pend {
                r.pend();
            }
            r.run(packet);
            r.finish();
            assert_eq!(t.reuse(far, RO), Verdict::Fresh, "{name}, pend {pend}");
            assert_eq!((events(t), t.cost().0), (vec![], 0), "{name}, pend {pend}: nothing inserted");
        }
    }
}

#[test]
fn a_label_class_run_the_cpu_writes_for_a_live_queue_is_asked_cheaply_too() {
    // COPY_DATA immediate and a constant-destination DMA fill behind pending work of a live queue whose stream takes none of them.
    for (name, packet, bytes) in [
        ("copy_data immediate, 64 bits", pkt(op::COPY_DATA, &[5 | (5 << 8) | (1 << 16), 0xAAAA, 0xBBBB, lo(DST), hi(DST)]), 8u64),
        ("copy_data immediate, 32 bits", pkt(op::COPY_DATA, &[5 | (5 << 8), 0xAAAA, 0, lo(DST), hi(DST)]), 4),
        ("dma_data fill, constant destination", dma(FILL, 0xAB, DST, 64 | DAIC), 4),
    ] {
        let t = table();
        let (near, far) = held(t);
        let mut r = SpineRig::on(Probe::over(t));
        r.reader.live = Some(Arc::new(StreamAll { recorded: 0, ops: Mutex::new(Vec::new()) }));
        r.pend();
        r.run(&packet);
        r.finish();
        assert_eq!(t.reuse(near, RO), Verdict::Rebuild(Cause::Event), "{name}");
        assert_eq!(t.reuse(far, RO), Verdict::Fresh, "{name}");
        assert_eq!(events(t).last(), Some(&(DST, DST + bytes)), "{name}");
    }
}

#[test]
fn a_label_form_that_writes_no_guest_memory_tells_nothing() {
    // A register destination, a destination outside memory, a release with no data (select 0) and one with the GDS data selects.
    let mut rig = Rig::new();
    rig.run(&copy_data(5, 0, false, 5, 0x2000));
    rig.run(&release_mem(0, DST, 1));
    rig.run(&release_mem(5, DST, 1));
    rig.run(&release_mem(6, DST, 1));
    rig.run(&write_data(0, false, DST, &[1]));
    // The system clock (data select 4: no source separates its value), an event_index the reader does not carry out (PAL: 5 end_of_pipe and 6
    // shader_done are; 0 and 7 have no layout here), and a DMA_DATA GDS source (`src_sel` 1, no `sas`: no value) write nothing.
    rig.run(&release_mem(4, DST, 1));
    // The GPU clock (RELEASE_MEM data select 3, COPY_DATA source 9) on a host with no live queue to measure it: the device's timestamp is not
    // available (`gamestamp_not_measured`), nothing is written, and so nothing is told (the written stamp of a live queue is a label told at its
    // write, `Effect::Stamp` in the spine).
    rig.run(&release_mem(3, DST, 1));
    for (wide, dst) in [(false, 1u32), (true, 2), (false, 5)] {
        rig.run(&copy_data(9, dst, wide, 0, DST));
    }
    rig.run(&release_mem_at(0, 1, DST, 1));
    rig.run(&release_mem_at(7, 2, DST, 1));
    rig.run(&dma(1 << 29, REG_SRC, DST, 16 | DAIC));
    rig.run(&dma(0, 0xFFFF_0000, DST, 16 | DAIC | SAS));
    assert_eq!(rig.host.calls(), vec![]);
    let mut rig = Rig::new();
    rig.host.mem.set_limits(u64::MAX, BASE + 0x1000_0000);
    rig.run(&copy_data(5, 5, false, 5, BASE + 0x2000_0000));
    rig.run(&release_mem(1, BASE + 0x2000_0000, 1));
    rig.run(&dma(FILL, 1, BASE + 0x2000_0000, 8 | DAIC));
    assert_eq!(rig.host.calls(), vec![]);
}

#[test]
fn the_bulk_forms_note_as_before_and_ask_no_label_question() {
    // Must change nothing: more than two dwords, no increment with two, a DMA copy that moves, a DMA fill of more than one dword.
    for (name, packet, note) in [
        ("write_data four dwords", write_data(5, false, DST, &[1, 2, 3, 4]), (DST, 16u64)),
        ("write_data two dwords, no increment", write_data(5, true, DST, &[1, 2]), (DST, 4)),
        ("dma_data copy by dword to a moving destination", dma(0, SRC, DST, 16 | SAIC), (DST, 16)),
    ] {
        let t = table();
        let mut rig = Rig::on(Probe::over(t));
        rig.host.mem.put(SRC, &[1, 2, 3, 4]);
        rig.run(&packet);
        assert_eq!(rig.host.calls(), vec![Call::Note(note.0, note.1)], "{name}");
        assert_eq!(events(t), vec![(note.0, note.0 + note.1)], "{name}: an event with no copy held at all");
        assert_eq!(t.label_counts(), (0, 0), "{name}: never asked as a label");
    }
    let t = table();
    let mut rig = Rig::on(Probe::over(t));
    rig.run(&dma(FILL, 0xAB, DST, 64));
    assert_eq!(rig.host.calls(), vec![Call::Fill(DST, 0xAB, 16)]);
    // On a queue: deferred bulk words stay one note of the run.
    let t = table();
    let mut r = SpineRig::on(Probe::over(t));
    r.pend();
    r.run(&write_data(5, false, DST, &[1, 2, 3]));
    r.finish();
    assert_eq!(r.calls(), vec![Call::Note(DST, 12)]);
    assert_eq!(t.label_counts(), (0, 1), "only the pending effect's own label was asked");
}

// ---------------------------------------------------------------------------------------------
// The table's question: held granules, hits, misses, the registration window
// ---------------------------------------------------------------------------------------------

#[test]
fn a_label_is_an_event_only_when_a_held_copy_covers_a_granule_of_it() {
    let t = table();
    let b = 0x7000_0000_0000u64;
    let id = t.insert_copy(&[(b + 0x1100, 0x200)], t.stamp(), Basis::ReadOnlyPages);
    // On the copy's bytes, at its edges, and across its first byte from the granule before.
    for (a, n) in [(b + 0x1100, 4u64), (b + 0x12FC, 4), (b + 0x1180, 8)] {
        let t = table();
        let id = t.insert_copy(&[(b + 0x1100, 0x200)], t.stamp(), Basis::ReadOnlyPages);
        assert!(t.invalidate_label(a, n, Event::PortWrite), "{a:#x}");
        assert_eq!(t.reuse(id, RO), Verdict::Rebuild(Cause::Event), "{a:#x}");
    }
    // In the same 4 KiB granule but not on its bytes: the table is asked and an event is made, the copy stays fresh (the event is exactly the word).
    assert!(t.invalidate_label(b + 0x1010, 4, Event::PortWrite));
    assert_eq!(t.reuse(id, RO), Verdict::Fresh);
    assert_eq!(events(t), vec![(b + 0x1010, b + 0x1014)]);
    // In the next granule: no event. Zero bytes: nothing at all.
    assert!(!t.invalidate_label(b + 0x2000, 4, Event::PortWrite));
    assert!(!t.invalidate_label(b + 0x1100, 0, Event::PortWrite));
    assert_eq!(events(t).len(), 1);
    assert_eq!(t.label_counts(), (1, 1));
    // A word that crosses into the held granule from the one before.
    let t = table();
    let id = t.insert_copy(&[(b + 0x1100, 0x200)], t.stamp(), Basis::ReadOnlyPages);
    assert!(t.invalidate_label(b + 0x0FFE, 4, Event::PortWrite));
    assert_eq!(t.reuse(id, RO), Verdict::Fresh, "it touched the granule, not the copy's bytes");
}

#[test]
fn held_granules_are_counted_per_copy_and_leave_with_the_copy() {
    let t = table();
    let b = 0x7100_0000_0000u64;
    assert_eq!(t.held_granules(), 0);
    let one = t.insert_copy(&[(b, 0x2000)], t.stamp(), Basis::ReadOnlyPages);
    let two = t.insert_copy(&[(b + 0x1000, 0x2000)], t.stamp(), Basis::ReadOnlyPages);
    assert_eq!(t.held_granules(), 3, "granules b, b+0x1000 (both copies), b+0x2000");
    t.release(one);
    assert!(t.invalidate_label(b + 0x1800, 4, Event::PortWrite), "still covered by the second copy");
    assert!(!t.invalidate_label(b + 0x80, 4, Event::PortWrite), "the first copy's own granule is gone");
    t.release(two);
    assert_eq!(t.held_granules(), 0);
    assert!(!t.invalidate_label(b + 0x1800, 4, Event::PortWrite));
    t.release(two);
    assert_eq!(t.held_granules(), 0, "a copy released twice changes nothing");
    // A copy of no bytes holds nothing.
    let nil = t.insert_copy(&[(b, 0)], t.stamp(), Basis::ReadOnlyPages);
    assert_eq!(t.held_granules(), 0);
    t.release(nil);
}

#[test]
fn a_label_that_missed_before_a_copy_was_held_makes_that_copy_stale_when_it_could_have_read_it() {
    let b = 0x7200_0000_0000u64;
    // The registration window: the stamp, the bytes read, a label written, the copy held.
    let t = table();
    let s = t.stamp();
    assert!(!t.invalidate_label(b + 0x40, 4, Event::PortWrite), "no copy yet: a miss");
    let (id, gap) = t.hold_copy(&[(b, 0x1000)], s, Basis::ReadOnlyPages);
    assert!(gap);
    assert_eq!(t.reuse(id, RO), Verdict::Rebuild(Cause::Event), "never fresh");
    // A miss over other bytes does not touch it.
    let t = table();
    let s = t.stamp();
    t.invalidate_label(b + 0x2040, 4, Event::PortWrite);
    let (id, gap) = t.hold_copy(&[(b, 0x1000)], s, Basis::ReadOnlyPages);
    assert!(!gap);
    assert_eq!(t.reuse(id, RO), Verdict::Fresh);
    // A miss before the stamp, with an event between, is older than the copy: not a gap. (A miss numbered the same as the stamp is
    // taken as after it: the safe side.)
    let t = table();
    t.invalidate_label(b + 0x40, 4, Event::PortWrite);
    t.invalidate(0x1000, 4, Event::PortWrite);
    let (_, gap) = t.hold_copy(&[(b, 0x1000)], t.stamp(), Basis::ReadOnlyPages);
    assert!(!gap);
    let t = table();
    t.invalidate_label(b + 0x40, 4, Event::PortWrite);
    let (_, gap) = t.hold_copy(&[(b, 0x1000)], t.stamp(), Basis::ReadOnlyPages);
    assert!(gap, "no event separates the miss from the stamp");
    // Once held, a label over it is an event and the copy is judged by the log as any other.
    let t = table();
    let (id, gap) = t.hold_copy(&[(b, 0x1000)], t.stamp(), Basis::ReadOnlyPages);
    assert!(!gap);
    assert!(t.invalidate_label(b + 0x40, 4, Event::PortWrite));
    assert_eq!(t.reuse(id, RO), Verdict::Rebuild(Cause::Event));
}

#[test]
fn a_ring_that_dropped_misses_since_a_stamp_makes_a_copy_registered_with_it_stale() {
    let b = 0x7300_0000_0000u64;
    let t = table();
    let s = t.stamp();
    for i in 0..(copyfresh::MISSES_MAX as u64 + 8) {
        // Distinct words far from the copy: the ring fills and drops its oldest.
        t.invalidate_label(0x7400_0000_0000 + 8 * i, 4, Event::PortWrite);
    }
    let (_, gap) = t.hold_copy(&[(b, 0x1000)], s, Basis::ReadOnlyPages);
    assert!(gap, "the ring cannot say it was not touched");
    // A stamp taken after an event that came after the drops is newer than everything dropped.
    t.invalidate(0x10, 4, Event::PortWrite);
    let (_, gap) = t.hold_copy(&[(b, 0x1000)], t.stamp(), Basis::ReadOnlyPages);
    assert!(!gap);
    // The same word written again and again is one slot, not a ring full.
    let t = table();
    for _ in 0..(3 * copyfresh::MISSES_MAX) {
        t.invalidate_label(0x7500_0000_0000, 4, Event::PortWrite);
    }
    let (_, gap) = t.hold_copy(&[(b, 0x1000)], 0, Basis::ReadOnlyPages);
    assert!(!gap);
    assert_eq!(t.label_counts(), (0, 3 * copyfresh::MISSES_MAX as u64));
}

#[test]
fn the_cost_of_a_label_write_is_a_lookup_on_a_miss_and_an_insert_on_a_hit() {
    let t = table();
    let b = 0x7600_0000_0000u64;
    t.insert_copy(&[(b, 0x4000)], t.stamp(), Basis::ReadOnlyPages);
    let (i0, _) = t.cost();
    for i in 0..1000u64 {
        t.invalidate_label(0x7700_0000_0000 + 8 * (i % 7), 8, Event::PortWrite);
    }
    assert_eq!(t.cost().0 - i0, 0, "1000 label writes elsewhere: no interval insert");
    assert_eq!(t.latest(), 0, "and no cursor wakes");
    for i in 0..10u64 {
        t.invalidate_label(b + 8 * i, 8, Event::PortWrite);
    }
    assert_eq!(t.cost().0 - i0, 10, "ten over the copy: one insert each");
    assert_eq!(t.label_counts(), (10, 1000));
    // The measured time of each (a debug build: only the order of the two matters).
    let n = 20_000u64;
    let t0 = Instant::now();
    for i in 0..n {
        t.invalidate_label(0x7700_0000_0000 + 8 * (i % 7), 8, Event::PortWrite);
    }
    let miss = t0.elapsed();
    let t0 = Instant::now();
    for i in 0..n {
        t.invalidate_label(b + 8 * (i % 512), 8, Event::PortWrite);
    }
    let hit = t0.elapsed();
    eprintln!("label write cost, debug build: miss {} ns, hit {} ns", miss.as_nanos() as u64 / n, hit.as_nanos() as u64 / n);
}

// ---------------------------------------------------------------------------------------------
// The live host, and the store's cursor that holds its pure copies
// ---------------------------------------------------------------------------------------------

#[test]
fn live_host_labels_are_events_over_a_held_copy_and_a_fill_of_one_dword_is_a_label() {
    let t = table();
    let host = LiveHost::with_table(t);
    let mut mem = vec![0u8; 0x3000];
    let a = (mem.as_mut_ptr() as u64 + 0xFFF) & !0xFFF;
    let off = (a - mem.as_ptr() as u64) as usize;
    let id = t.insert_copy(&[(a + 0x100, 0x40)], t.stamp(), Basis::ReadOnlyPages);
    // Elsewhere (the next granule): nothing. Over the copy: one event, the word.
    host.note_cpu_label(a + 0x1000, 4);
    assert_eq!(events(t), vec![]);
    assert_eq!(t.reuse(id, RO), Verdict::Fresh);
    host.note_cpu_label(a + 0x110, 8);
    assert_eq!(events(t), vec![(a + 0x110, a + 0x118)]);
    assert_eq!(t.reuse(id, RO), Verdict::Rebuild(Cause::Event));
    // A fill of one dword is a label (written, then asked); of two or more a bulk event whatever is held; of none nothing.
    let t = table();
    let host = LiveHost::with_table(t);
    let id = t.insert_copy(&[(a + 0x100, 0x40)], t.stamp(), Basis::ReadOnlyPages);
    host.fill32(a + 0x1000, 9, 1);
    assert_eq!(events(t), vec![]);
    host.fill32(a + 0x2000, 9, 0);
    host.fill32(a + 0x2000, 9, 2);
    assert_eq!(events(t), vec![(a + 0x2000, a + 0x2008)], "two dwords: the bulk event, with no question asked");
    host.fill32(a + 0x120, 7, 1);
    assert_eq!(t.reuse(id, RO), Verdict::Rebuild(Cause::Event));
    assert_eq!(&mem[off + 0x120..off + 0x124], &7u32.to_ne_bytes(), "written before it is told");
    assert_eq!(t.label_counts(), (1, 1));
}

#[test]
fn a_held_copy_restamped_at_a_flip_stops_holding_the_prune_back_and_a_label_after_it_still_names_it() {
    use super::super::streamnote::Cursor;
    let t = table();
    let host = LiveHost::with_table(t);
    let mut c = Cursor::over(t);
    let b = 0x7900_0000_0000u64;
    let ranges = [(b + 0x100, 0x400u64)];
    t.map_changed(0x10_0000, 0x10_1000);
    c.hold();
    c.born_now(b);
    let stamp = c.born_of(b);
    assert!(stamp > 0);
    assert!(!c.hold_copy(b, &ranges));
    t.map_changed(0x20_0000, 0x20_1000);
    t.map_changed(0x30_0000, 0x30_1000);
    let now = c.now();
    assert!(now > stamp);
    // The table's own copy holds the prune at its stamp, whatever the store's flip says it holds.
    assert_eq!(c.publish(Some(now), 0).through, stamp);
    // Judged at the flip and unnamed: re-stamped, so the prune goes through `now` (every interval at or below it).
    c.restamp(b, now);
    assert_eq!(c.born_of(b), now);
    assert_eq!(c.publish(Some(now), 0).through, now);
    // Must still name it: a label write over it after the re-stamp is an event past the new stamp.
    assert!(!c.changed_since(&ranges, now));
    host.note_cpu_label(b + 0x200, 4);
    assert!(c.changed_since(&ranges, now));
    // Must change nothing: a copy with stamp 0 (no use saw it made) and a base with no held copy keep their stamps.
    let mut d = Cursor::over(t);
    d.restamp(b, now);
    assert_eq!(d.born_of(b), 0);
}

#[test]
fn a_cursor_holds_its_pure_copy_so_a_label_over_it_is_stale_and_one_elsewhere_is_not() {
    use super::super::streamnote::Cursor;
    let t = table();
    let host = LiveHost::with_table(t);
    let mut c = Cursor::over(t);
    let b = 0x7800_0000_0000u64;
    let ranges = [(b + 0x100, 0x400u64), (b + 0x9000, 0x100)];
    // The store stamps before it reads the bytes, then makes the copy.
    c.born_now(b);
    let stamp = c.born_of(b);
    // The first judgement holds it (the registration window is checked there).
    assert!(!c.hold_copy(b, &ranges));
    assert!(!c.hold_copy(b, &ranges), "idempotent");
    assert_eq!(t.held(), 1);
    host.note_cpu_label(b + 0x5000, 4);
    assert!(!c.changed_since(&ranges, stamp), "a fence word elsewhere is no news");
    host.note_cpu_label(b + 0x9040, 4);
    assert!(c.changed_since(&ranges, stamp), "a label over the second range");
    // A new copy at the base lets the old registration go; pruning does too.
    c.born_now(b);
    assert_eq!(t.held(), 0);
    c.hold_copy(b, &ranges);
    assert_eq!(t.held(), 1);
    c.prune(&|_| false);
    assert_eq!(t.held(), 0);
    // A label that landed between the stamp and the first judgement: stale at that judgement, never fresh.
    let mut c = Cursor::over(t);
    c.born_now(b);
    host.note_cpu_label(b + 0x120, 4);
    assert!(c.hold_copy(b, &ranges));
    // Dropping the cursor releases what it held; a copy of no known extent is not held.
    assert_eq!(t.held(), 1);
    assert!(!c.hold_copy(b + 0x10_0000, &[]));
    drop(c);
    assert_eq!(t.held(), 0);
}
