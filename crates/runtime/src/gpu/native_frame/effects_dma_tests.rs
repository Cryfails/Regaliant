//! Tests of `lvcp` (CP memory writes in stream order): DMA_DATA behind recorded GPU work. No device, no game: a sparse memory, a
//! recording `LiveCp` that applies what it was given only when the test "finishes the batch", and the real `Spine` over a fake backend.
//!
//! The rows: L2-queue-007 (wr32), -008 (wr64), -009 (fill32), -010 (copy): each CP write behind recorded work is in the stream or
//! refused by name; memory is unchanged until the batch is done. Must change nothing: the same bytes land at once with no recorded work.

use super::dma_stream::{
    DMA_DATA_BYTE_COUNT_NOT_DWORD_MULTIPLE, DMA_DATA_OVERLAP_UNMODELLED, DMA_DATA_SAS_WITH_SRC_SEL_DATA, DMA_DATA_SAS_WITH_SRC_SEL_GDS,
    DMA_DATA_SAS_IGNORED_WITH_SRC_SEL_L2, DMA_DATA_SRC_REGISTER_INCREMENT_UNMODELLED, DMA_DATA_SRC_SEL_UNDEFINED, plan_copy, refuse_form,
};
use super::{Host, LabelBook, LiveCp, SparseHost, StreamWords};
use crate::gpu::GFX;
use crate::gpu::native_frame::reader::Reader;
use crate::gpu::native_frame::submit::{Backend, BackendError, Cfg, CmdId, MAX_QUEUES, Spine, Stop, SubmitItem};
use crate::gpu::native_frame::name;
use crate::gpu::native_frame::regs::regdisp;
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const BASE: u64 = 0x4_0000_0000;
const SRC: u64 = BASE + 0x10_0000;
const DST: u64 = BASE + 0x20_0000;
const LABEL: u64 = BASE + 0x30_0000;
const SENTINEL: u32 = 0xEEEE_EEEE;
const REF_REG: u32 = 0xB008; // SET_SH_REG offset 2
const REF_VAL: u32 = 0xFACE;
const WINDOW: u64 = 16; // dwords of memory compared

// ---------------------------------------------------------------------------------------------
// The fakes
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct NoDevice {
    vals: [AtomicU64; MAX_QUEUES],
    top: [AtomicU64; MAX_QUEUES],
    next: AtomicU64,
    /// Every device submit call: the queue and the batch values it carried, in call order.
    calls: Mutex<Vec<(usize, Vec<u64>)>>,
}

impl NoDevice {
    fn complete_all(&self) {
        for s in 0..MAX_QUEUES {
            self.vals[s].fetch_max(self.top[s].load(Ordering::SeqCst), Ordering::SeqCst);
        }
    }

    fn calls(&self) -> Vec<(usize, Vec<u64>)> {
        self.calls.lock().clone()
    }
}

impl Backend for NoDevice {
    fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
    }
    fn wait_barrier(&self, _cmd: CmdId) {}
    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        for i in items {
            self.top[slot].fetch_max(i.value, Ordering::SeqCst);
        }
        self.calls.lock().push((slot, items.iter().map(|i| i.value).collect()));
        Ok(())
    }
    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        Ok(self.vals[slot].load(Ordering::SeqCst))
    }
    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Rec {
    Words(Vec<(u64, u32)>),
    Copy { dst: u64, src: u64, bytes: u64 },
    Fill { dst: u64, value: u32, bytes: u64 },
}

/// A `LiveCp` whose stream is a list: nothing is written to memory until `settle` (the batch is done).
struct RecCp {
    recording: AtomicBool,
    refuse: Mutex<Option<&'static str>>,
    ops: Mutex<Vec<Rec>>,
}

impl RecCp {
    fn new(recording: bool) -> Arc<RecCp> {
        Arc::new(RecCp { recording: AtomicBool::new(recording), refuse: Mutex::new(None), ops: Mutex::new(Vec::new()) })
    }

    fn ops(&self) -> Vec<Rec> {
        self.ops.lock().clone()
    }

    /// The batch is done: the stream's operations run in order.
    fn settle(&self, host: &SparseHost) {
        for op in self.ops.lock().drain(..) {
            match op {
                Rec::Words(ws) => ws.iter().for_each(|&(a, v)| host.wr32(a, v)),
                Rec::Copy { dst, src, bytes } => host.copy(dst, src, bytes),
                Rec::Fill { dst, value, bytes } => host.fill32(dst, value, bytes / 4),
            }
        }
    }
}

impl LiveCp for RecCp {
    fn recording(&self) -> bool {
        self.recording.load(Ordering::SeqCst)
    }

    fn stream_words(&self, _at: crate::gpu::native_frame::compute::At, words: &[(u64, u32)], _label: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> {
        if let Some(n) = *self.refuse.lock() {
            return Ok(StreamWords { recorded: 0, batch: None, refused: Some(n) });
        }
        self.ops.lock().push(Rec::Words(words.to_vec()));
        Ok(StreamWords { recorded: words.len(), batch: Some(1), refused: None })
    }

    fn cpu_words(&self, _at: crate::gpu::native_frame::compute::At, _words: &[(u64, u32)], _batch: u64, _stream: bool) -> Result<(), &'static str> {
        Ok(())
    }

    fn copy(&self, _at: crate::gpu::native_frame::compute::At, dst: u64, src: u64, bytes: u64) -> Result<(), &'static str> {
        if let Some(n) = *self.refuse.lock() {
            return Err(n);
        }
        self.ops.lock().push(Rec::Copy { dst, src, bytes });
        Ok(())
    }

    fn fill(&self, _at: crate::gpu::native_frame::compute::At, dst: u64, value: u32, bytes: u64) -> Result<(), &'static str> {
        if let Some(n) = *self.refuse.lock() {
            return Err(n);
        }
        self.ops.lock().push(Rec::Fill { dst, value, bytes });
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The rig
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// No live engine, no spine: the saved host path.
    Plain,
    /// A live engine with a spine, no recorded GPU work: the CPU runs the packet at once.
    Idle,
    /// A live engine with a spine and recorded GPU work not done, and a label of the queue pending (so words defer).
    Recording,
}

struct H {
    host: Arc<SparseHost>,
    dev: Arc<NoDevice>,
    spine: Option<Arc<Spine>>,
    reader: Reader,
    cp: Arc<RecCp>,
    next: u64,
}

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

/// A label of the queue (RELEASE_MEM data_sel 1): pending until the batch is done.
fn label_release() -> Vec<u32> {
    pkt(op::RELEASE_MEM, &[0x28 | (5 << 8), 1 << 29, lo(LABEL), hi(LABEL), 7, 0, 0])
}

fn dma(src_sel: u32, dst_sel: u32, src: u64, dst: u64, bytes: u32, sas: bool, das: bool, saic: bool, daic: bool) -> Vec<u32> {
    let c6 = bytes | (sas as u32) << 26 | (das as u32) << 27 | (saic as u32) << 28 | (daic as u32) << 29;
    pkt(op::DMA_DATA, &[(src_sel << 29) | (dst_sel << 20), lo(src), hi(src), lo(dst), hi(dst), c6])
}

fn cat_all(packets: &[Vec<u32>]) -> Vec<u32> {
    packets.iter().flatten().copied().collect()
}

fn set_reg() -> Vec<u32> {
    pkt(op::SET_SH_REG, &[2, REF_VAL])
}

impl H {
    fn new(mode: Mode) -> H {
        let host = Arc::new(SparseHost::new());
        let dev = Arc::new(NoDevice::default());
        let mut reader = Reader::new("gpu-gfx", GFX, false, host.clone(), Arc::new(LabelBook::default()));
        let cp = RecCp::new(mode == Mode::Recording);
        let mut spine = None;
        if mode != Mode::Plain {
            let s = Spine::new(dev.clone(), host.clone(), Cfg::default());
            reader.attach_spine(s.clone());
            reader.live = Some(cp.clone());
            spine = Some(s);
        }
        let src: Vec<u32> = (0..WINDOW as u32).map(|i| 0x100 + i).collect();
        host.put(SRC, &src);
        host.put(DST, &[SENTINEL; WINDOW as usize]);
        H { host, dev, spine, reader, cp, next: BASE + 0x40_0000 }
    }

    fn submit(&mut self, words: &[u32]) {
        let at = self.next;
        self.host.put(at, words);
        self.next += (4 * words.len() as u64 + 0x1FFF) & !0xFFF;
        self.reader.run_submission(&[(at, words.len() as u32)]);
    }

    /// The batch is done: the spine publishes its effects, the stream's operations run.
    fn finish(&self) {
        if let Some(s) = &self.spine {
            self.dev.complete_all();
            s.step(Instant::now());
        }
        self.cp.settle(&self.host);
    }

    fn dst(&self) -> Vec<u32> {
        (0..WINDOW).map(|i| self.host.get(DST + 4 * i)).collect()
    }

    fn untouched(&self) -> bool {
        self.dst() == vec![SENTINEL; WINDOW as usize]
    }

    /// The refusals and names of the DMA and the stream. The register census lines (`regs::regdisp`, round R13: `reg_unlisted_0x0B008` for the
    /// SET_SH_REG write of `set_reg`) are a census of the registers the stream writes by the way, not a refusal of the DMA ("a census name, not a
    /// draw refusal"); they are read apart by `census` (the same split the reader tests make in `Rig::move_register_names`), so every assertion on
    /// `named` still names exactly the refusals the DMA gives and nothing else.
    fn named(&self) -> BTreeMap<String, u64> {
        let mut m = self.all_names();
        m.retain(|n, _| !regdisp::is_census_name(n));
        m
    }

    /// The register census lines alone.
    fn census(&self) -> BTreeMap<String, u64> {
        let mut m = self.all_names();
        m.retain(|n, _| regdisp::is_census_name(n));
        m
    }

    fn all_names(&self) -> BTreeMap<String, u64> {
        let mut m = BTreeMap::new();
        self.reader.skips.add_into(&mut m);
        m
    }
}

// ---------------------------------------------------------------------------------------------
// RELEASE_MEM labels: the batch goes to the device at the packet; the word is written only when it is done
// ---------------------------------------------------------------------------------------------

/// A 32-bit label (RELEASE_MEM data_sel 1) of `value` at `a`.
fn label_release_at(a: u64, value: u32) -> Vec<u32> {
    pkt(op::RELEASE_MEM, &[0x28 | (5 << 8), 1 << 29, lo(a), hi(a), value, 0, 0])
}

/// RELEASE_MEM with an interrupt and no write (data_sel 0, int_sel 2): an effect with no word.
fn interrupt_release() -> Vec<u32> {
    pkt(op::RELEASE_MEM, &[0x28 | (5 << 8), 2 << 24, lo(LABEL), hi(LABEL), 0, 0, 0])
}

fn call_values(h: &H) -> Vec<Vec<u64>> {
    h.dev.calls().into_iter().map(|c| c.1).collect()
}

#[test]
fn release_label_batch_is_submitted_at_its_packet_and_written_only_when_done() {
    let mut h = H::new(Mode::Recording);
    let other = LABEL + 0x100;
    h.submit(&cat_all(&[label_release(), label_release_at(other, 9)]));
    assert!(h.reader.stops.is_empty(), "{:?}", h.reader.stops);
    assert_eq!(call_values(&h), vec![vec![1], vec![2]], "each label's batch goes to the device at its own packet, in value order");
    let writer = h.dev.calls()[0].0;
    let foreign = (writer + 1) % MAX_QUEUES;
    let s = h.spine.clone().unwrap();
    // Submitted is not done: the CPU effect stays pending, memory keeps its bytes, a foreign GPU read of the word is refused.
    assert_eq!((h.host.get(LABEL), h.host.get(other)), (0, 0));
    assert!(s.gpu_read_hits_cp_effect(foreign, LABEL, LABEL + 4));
    assert!(s.gpu_read_hits_cp_effect(foreign, other, other + 4));
    h.finish();
    assert_eq!((h.host.get(LABEL), h.host.get(other)), (7, 9));
    assert!(!s.gpu_read_hits_cp_effect(foreign, LABEL, other + 4), "published once its batch is done");
}

#[test]
fn release_without_a_label_keeps_its_batch_for_the_submission_end() {
    let mut h = H::new(Mode::Recording);
    h.submit(&cat_all(&[interrupt_release(), interrupt_release()]));
    assert!(h.reader.stops.is_empty(), "{:?}", h.reader.stops);
    assert_eq!(call_values(&h), vec![vec![1, 2]], "no word to publish: one device call at the end of the submission");
}

#[test]
fn release_label_without_a_live_engine_keeps_its_batch_for_the_submission_end() {
    let mut h = H::new(Mode::Idle);
    h.reader.live = None;
    h.submit(&cat_all(&[label_release(), label_release_at(LABEL + 0x100, 9)]));
    assert!(h.reader.stops.is_empty(), "{:?}", h.reader.stops);
    assert_eq!(call_values(&h), vec![vec![1, 2]]);
    assert_eq!(h.host.get(LABEL), 0, "not written before its batch is done");
}

/// Runs `packets` behind a pending label in a recording rig, and the same without a live engine; returns both.
fn both(packets: &[Vec<u32>]) -> (H, H) {
    let mut rec = H::new(Mode::Recording);
    let mut words = label_release();
    packets.iter().for_each(|p| words.extend_from_slice(p));
    rec.submit(&words);
    let mut plain = H::new(Mode::Plain);
    plain.submit(&packets.iter().flatten().copied().collect::<Vec<u32>>());
    (rec, plain)
}

// ---------------------------------------------------------------------------------------------
// The plan (pure)
// ---------------------------------------------------------------------------------------------

/// The CPU loop of `dma_data` (the reference): one dword per destination dword.
fn cpu_loop(mem: &mut Vec<u8>, dst: usize, src: usize, bytes: usize, saic: bool, daic: bool) {
    for i in 0..bytes / 4 {
        let s = if saic { src } else { src + 4 * i };
        let d = if daic { dst } else { dst + 4 * i };
        let v: [u8; 4] = mem[s..s + 4].try_into().unwrap();
        mem[d..d + 4].copy_from_slice(&v);
    }
}

#[test]
fn plan_copy_of_every_flag_pair_gives_the_bytes_of_the_cpu_loop() {
    // Memory: source at 0.., destination at 256.., a distinct word at every dword.
    for &(saic, daic) in &[(false, true), (true, false), (true, true)] {
        for bytes in [0usize, 1, 3, 4, 5, 8, 12, 16, 20, 36, 64, 100, 128] {
            let mut base: Vec<u8> = Vec::new();
            for i in 0..128u32 {
                base.extend_from_slice(&(0x1000 + i).to_le_bytes());
            }
            let (mut want, mut got) = (base.clone(), base.clone());
            cpu_loop(&mut want, 256, 0, bytes, saic, daic);
            let steps = plan_copy(256, 0, bytes as u64, saic, daic).unwrap();
            for (d, s, n) in &steps {
                let (d, s, n) = (*d as usize, *s as usize, *n as usize);
                assert!(d + n <= s || s + n <= d, "a step never overlaps itself: {d} {s} {n}");
                let tmp = got[s..s + n].to_vec();
                got[d..d + n].copy_from_slice(&tmp);
            }
            assert_eq!(got, want, "saic {saic} daic {daic} bytes {bytes}");
            if bytes < 4 {
                assert!(steps.is_empty());
            } else if daic {
                assert_eq!(steps.len(), 1, "daic is one copy");
            } else {
                assert!(steps.len() <= 1 + (bytes as u64 / 4).ilog2() as usize + 1, "saic is log2 copies: {steps:?}");
            }
        }
    }
}

#[test]
fn plan_copy_of_overlapping_ranges_is_refused_by_name() {
    // saic: source dword inside the destination range; daic: destination dword inside the source range or on its last dword.
    assert_eq!(plan_copy(100, 108, 32, true, false), Err(DMA_DATA_OVERLAP_UNMODELLED));
}

#[test]
fn plan_copy_ranges_that_touch_without_overlap_are_carried() {
    // Source dword right before the destination range, and right after it.
    assert!(plan_copy(100, 96, 32, true, false).is_ok());
    assert!(plan_copy(100, 132, 32, true, false).is_ok());
    // A destination dword right after the source range.
    assert!(plan_copy(132, 100, 32, false, true).is_ok());
    assert_eq!(plan_copy(128, 100, 32, false, true), Err(DMA_DATA_OVERLAP_UNMODELLED), "the destination dword is the last source dword");
    assert_eq!(plan_copy(104, 104, 4, true, true), Err(DMA_DATA_OVERLAP_UNMODELLED));
    assert!(plan_copy(100, 104, 4, true, true).is_ok());
}

// ---------------------------------------------------------------------------------------------
// The packets behind recorded work
// ---------------------------------------------------------------------------------------------

#[test]
fn dma_copy_forms_behind_recorded_work_are_in_the_stream_and_land_as_the_cpu_loop() {
    // Every value of saic and daic (src_sel 0 and 3, dst_sel 0 and 3), whole-dword and ragged byte counts.
    for (saic, daic) in [(false, false), (false, true), (true, false), (true, true)] {
        for (src_sel, dst_sel) in [(0u32, 0u32), (3, 3), (0, 3), (3, 0)] {
            for bytes in [3u32, 4, 8, 12, 32, 36, 60] {
                let p = dma(src_sel, dst_sel, SRC, DST, bytes, false, false, saic, daic);
                let (rec, plain) = both(&[p]);
                let tag = format!("saic {saic} daic {daic} sel {src_sel}/{dst_sel} bytes {bytes}");
                assert!(rec.untouched(), "memory unchanged until the batch is done: {tag}");
                if (saic || daic) && bytes % 4 != 0 {
                    // A form with an increment flag takes whole dwords only (fulrlvcp): the ragged count is refused by name and writes nothing.
                    let want = BTreeMap::from([(DMA_DATA_BYTE_COUNT_NOT_DWORD_MULTIPLE.to_string(), 1u64)]);
                    assert_eq!(rec.named(), want, "{tag}");
                    assert_eq!(plain.named(), want, "{tag}");
                    assert!(rec.cp.ops().is_empty(), "{tag}");
                    rec.finish();
                    assert_eq!(rec.dst(), plain.dst(), "{tag}");
                    continue;
                }
                assert!(rec.reader.skips.is_empty(), "{tag}: {:?}", rec.named());
                assert!(plain.reader.skips.is_empty());
                let ops = rec.cp.ops();
                assert!(!ops.is_empty(), "{tag}: {ops:?}");
                assert!(ops.iter().all(|o| matches!(o, Rec::Copy { .. })), "{tag}: {ops:?}");
                if !saic && !daic {
                    assert_eq!(ops, vec![Rec::Copy { dst: DST, src: SRC, bytes: bytes as u64 }], "{tag}");
                }
                rec.finish();
                assert_eq!(rec.dst(), plain.dst(), "{tag}");
                assert_eq!(rec.host.get(LABEL), 7, "the pending label landed with the batch");
            }
        }
    }
}

#[test]
fn dma_daic_ends_with_the_last_source_dword_and_saic_fills_the_range() {
    let (rec, _) = both(&[dma(0, 0, SRC, DST, 20, false, false, false, true)]);
    assert_eq!(rec.cp.ops(), vec![Rec::Copy { dst: DST, src: SRC + 16, bytes: 4 }]);
    rec.finish();
    assert_eq!(rec.host.get(DST), 0x104);
    assert_eq!(rec.host.get(DST + 4), SENTINEL);
    let (rec, _) = both(&[dma(0, 0, SRC + 8, DST, 20, false, false, true, false)]);
    assert_eq!(
        rec.cp.ops(),
        vec![
            Rec::Copy { dst: DST, src: SRC + 8, bytes: 4 },
            Rec::Copy { dst: DST + 4, src: DST, bytes: 4 },
            Rec::Copy { dst: DST + 8, src: DST, bytes: 8 },
            Rec::Copy { dst: DST + 16, src: DST, bytes: 4 },
        ]
    );
    rec.finish();
    assert_eq!(&rec.dst()[..6], &[0x102, 0x102, 0x102, 0x102, 0x102, SENTINEL]);
}

#[test]
fn dma_copy_forms_with_overlapping_ranges_are_refused_by_name_and_write_nothing() {
    // saic: the source dword is inside the destination range; daic: the destination dword is the last source dword.
    for (saic, daic, src, dst) in [(true, false, DST + 8, DST), (false, true, DST - 12, DST), (true, true, DST, DST)] {
        let (rec, _) = both(&[dma(0, 0, src, dst, 16, false, false, saic, daic)]);
        assert_eq!(rec.reader.skips.count(DMA_DATA_OVERLAP_UNMODELLED), 1, "saic {saic} daic {daic}");
        assert!(rec.cp.ops().is_empty());
        rec.finish();
        assert!(rec.untouched());
    }
}

#[test]
fn dma_register_source_behind_recorded_work_is_one_fill_or_one_word_in_the_stream() {
    // A register source is `src_sel` 0 (`src_addr_using_sas`) with `sas` 1; `saic` 1 (no increment) reads the one register for every dword.
    for src_sel in [0u32] {
        // No daic: one device fill of the count (whole dwords), memory unchanged until the batch is done.
        for (bytes, dwords) in [(16u32, 4u64), (4, 1), (36, 9)] {
            let p = dma(src_sel, 0, REF_REG as u64, DST, bytes, true, false, true, false);
            let (rec, plain) = both(&[set_reg(), p]);
            assert_eq!(rec.cp.ops(), vec![Rec::Fill { dst: DST, value: REF_VAL, bytes: dwords * 4 }], "sel {src_sel} bytes {bytes}");
            assert!(rec.untouched());
            assert_eq!(rec.reader.skips.count(name::DMA_DATA_SRC_REGISTER_OR_GDS), 1);
            rec.finish();
            assert_eq!(rec.dst(), plain.dst(), "sel {src_sel} bytes {bytes}");
            assert_eq!(rec.host.get(DST), REF_VAL);
        }
        // daic: one word, in the stream, behind the label of the batch.
        let p = dma(src_sel, 0, REF_REG as u64, DST, 16, true, false, true, true);
        let (rec, plain) = both(&[set_reg(), p]);
        assert_eq!(rec.cp.ops(), vec![Rec::Words(vec![(DST, REF_VAL)])], "sel {src_sel}");
        assert!(rec.untouched());
        rec.finish();
        assert_eq!(rec.dst(), plain.dst());
        assert_eq!(rec.host.get(DST), REF_VAL);
    }
}

#[test]
fn dma_register_source_that_has_no_value_is_named_and_writes_nothing_even_with_recorded_work() {
    // The occlusion counters and an address outside the register windows.
    for reg in [0x30F04u64, 0x30FF8] {
        let (rec, _) = both(&[dma(0, 0, reg, DST, 16, true, false, true, false)]);
        assert_eq!(rec.reader.skips.count(name::OCCLUSION_COUNTER_NOT_MEASURED), 1, "{reg:#x}");
        assert!(rec.cp.ops().is_empty());
        rec.finish();
        assert!(rec.untouched());
    }
    let (rec, _) = both(&[dma(0, 0, 0x100, DST, 16, true, false, true, false)]);
    assert_eq!(rec.reader.skips.count(name::REG_BEYOND_FILE), 1);
    assert!(rec.cp.ops().is_empty());
    rec.finish();
    assert!(rec.untouched());
}

#[test]
fn dma_gds_source_is_named_and_writes_nothing_with_or_without_recorded_work() {
    for mode in [Mode::Plain, Mode::Idle, Mode::Recording] {
        let mut h = H::new(mode);
        h.submit(&dma(1, 0, 0, DST, 16, false, false, false, false));
        assert_eq!(h.reader.skips.count(name::DMA_DATA_SRC_REGISTER_OR_GDS), 1, "{mode:?}");
        assert!(h.cp.ops().is_empty(), "{mode:?}");
        h.finish();
        assert!(h.untouched(), "{mode:?}");
        // PAL `src_sel__me_dma_data__gds` with `sas` set: the merged rule names it `dma_data_src_sel_sas_unmodelled:1` and writes nothing (the
        // register file's value is not written: the lrlvcp gate's fault).
        let mut h = H::new(mode);
        h.submit(&cat_all(&[set_reg(), dma(1, 0, REF_REG as u64, DST, 16, true, false, true, false)]));
        assert_eq!(h.named(), BTreeMap::from([(DMA_DATA_SAS_WITH_SRC_SEL_GDS.to_string(), 1u64)]), "{mode:?} sas");
        assert!(h.cp.ops().is_empty(), "{mode:?} sas");
        h.finish();
        assert!(h.untouched(), "{mode:?} sas");
    }
}

#[test]
fn dma_immediate_fill_behind_recorded_work_is_in_the_stream() {
    // Not daic: a device fill (whole dwords of the count). daic: one word.
    let (rec, plain) = both(&[dma(2, 0, 0x5A5A, DST, 24, false, false, false, false)]);
    assert_eq!(rec.cp.ops(), vec![Rec::Fill { dst: DST, value: 0x5A5A, bytes: 24 }]);
    assert!(rec.untouched());
    rec.finish();
    assert_eq!(rec.dst(), plain.dst());
    let (rec, plain) = both(&[dma(2, 0, 0x5A5A, DST, 24, false, false, false, true)]);
    assert_eq!(rec.cp.ops(), vec![Rec::Words(vec![(DST, 0x5A5A)])]);
    assert!(rec.untouched());
    rec.finish();
    assert_eq!(rec.dst(), plain.dst());
}

#[test]
fn dma_forms_the_stream_refuses_are_named_and_never_done_on_the_cpu() {
    let why = "live_cp_not_recorded";
    let forms: Vec<(&str, Vec<Vec<u32>>)> = vec![
        ("plain copy", vec![dma(0, 0, SRC, DST, 16, false, false, false, false)]),
        ("saic copy", vec![dma(0, 0, SRC, DST, 16, false, false, true, false)]),
        ("daic copy", vec![dma(0, 0, SRC, DST, 16, false, false, false, true)]),
        ("register fill", vec![set_reg(), dma(0, 0, REF_REG as u64, DST, 16, true, false, true, false)]),
        ("immediate fill", vec![dma(2, 0, 7, DST, 16, false, false, false, false)]),
    ];
    for (tag, packets) in forms {
        let mut rec = H::new(Mode::Recording);
        *rec.cp.refuse.lock() = Some(why);
        let mut words = label_release();
        packets.iter().for_each(|p| words.extend_from_slice(p));
        rec.submit(&words);
        assert_eq!(rec.reader.skips.count(why), 1, "{tag}: {:?}", rec.named());
        assert!(rec.cp.ops().is_empty());
        assert!(rec.untouched(), "{tag}: not written ahead of the recorded work");
        rec.finish();
        assert!(rec.untouched(), "{tag}: not written at all");
    }
    // A word the stream refuses keeps the queue's CPU effect (a word the GPU does not write): it lands with the batch, not before.
    for (tag, p) in [
        ("register daic", vec![set_reg(), dma(0, 0, REF_REG as u64, DST, 4, true, false, true, true)]),
        ("immediate daic", vec![dma(2, 0, REF_VAL as u64, DST, 4, false, false, false, true)]),
    ] {
        let mut rec = H::new(Mode::Recording);
        *rec.cp.refuse.lock() = Some(why);
        let mut words = label_release();
        p.iter().for_each(|x| words.extend_from_slice(x));
        rec.submit(&words);
        assert_eq!(rec.reader.skips.count(why), 1, "{tag}");
        assert!(rec.untouched(), "{tag}: behind the batch");
        rec.finish();
        assert_eq!(rec.host.get(DST), REF_VAL, "{tag}");
    }
}

// ---------------------------------------------------------------------------------------------
// Must change nothing
// ---------------------------------------------------------------------------------------------

#[test]
fn register_census_line_of_the_register_the_dma_reads_is_one_per_write_and_not_a_dma_name() {
    // The register the DMA reads (SH 0xB008) is in no source's list, so the register table (R13) names its write in the census, once per
    // write, with the address; the value the game wrote is kept in the file and is what the DMA reads (never zero, never a default). A DMA
    // that reads it adds no census line, and the census line is no refusal of the DMA: `named` holds the DMA's own names only.
    let census = BTreeMap::from([("reg_unlisted_0x0B008".to_string(), 1u64)]);
    for mode in [Mode::Plain, Mode::Idle, Mode::Recording] {
        let mut h = H::new(mode);
        h.submit(&set_reg());
        assert_eq!(h.census(), census, "{mode:?}: one write, one census line");
        assert!(h.named().is_empty(), "{mode:?}: the census is no DMA name");
        h.submit(&dma(0, 0, REF_REG as u64, DST, 16, true, false, true, false));
        assert_eq!(h.census(), census, "{mode:?}: the DMA read adds no census line");
        h.finish();
        if mode != Mode::Recording {
            assert_eq!(&h.dst()[..4], &[REF_VAL; 4], "{mode:?}: the written word, not zero");
        }
    }
    // Two writes of the register are two census lines (one per write), and the DMA reads the last word written.
    let mut h = H::new(Mode::Plain);
    h.submit(&cat_all(&[set_reg(), pkt(op::SET_SH_REG, &[2, REF_VAL + 1]), dma(0, 0, REF_REG as u64, DST, 4, true, false, false, false)]));
    assert_eq!(h.census(), BTreeMap::from([("reg_unlisted_0x0B008".to_string(), 2u64)]));
    assert_eq!(h.dst()[0], REF_VAL + 1);
    // Must change nothing: a stream with no register write has no census line, and a memory copy has no census line.
    let mut h = H::new(Mode::Plain);
    h.submit(&dma(0, 0, SRC, DST, 16, false, false, false, false));
    assert!(h.census().is_empty() && h.named().is_empty());
}

#[test]
fn dma_with_no_recorded_work_lands_the_same_bytes_at_once() {
    // A live engine that holds no recorded work (and a host with no live engine at all) runs every form on the CPU as before.
    let forms: Vec<(&str, Vec<Vec<u32>>)> = vec![
        ("plain copy", vec![dma(0, 0, SRC, DST, 32, false, false, false, false)]),
        ("saic copy", vec![dma(0, 0, SRC + 4, DST, 32, false, false, true, false)]),
        ("daic copy", vec![dma(0, 0, SRC, DST, 32, false, false, false, true)]),
        ("saic daic copy", vec![dma(0, 0, SRC, DST, 32, false, false, true, true)]),
        ("register fill", vec![set_reg(), dma(0, 0, REF_REG as u64, DST, 32, true, false, true, false)]),
        ("register one dword", vec![set_reg(), dma(0, 0, REF_REG as u64, DST, 4, true, false, false, false)]),
        ("register daic", vec![set_reg(), dma(0, 0, REF_REG as u64, DST, 32, true, false, true, true)]),
        ("immediate fill", vec![dma(2, 0, 9, DST, 32, false, false, false, false)]),
        ("immediate daic", vec![dma(2, 0, 9, DST, 32, false, false, false, true)]),
    ];
    for (tag, packets) in forms {
        let all: Vec<u32> = packets.iter().flatten().copied().collect();
        let mut plain = H::new(Mode::Plain);
        plain.submit(&all);
        assert!(!plain.untouched(), "{tag}: the form writes");
        for mode in [Mode::Idle] {
            let mut h = H::new(mode);
            h.submit(&all);
            assert_eq!(h.dst(), plain.dst(), "{tag} {mode:?}: the same bytes at once, before any batch is done");
            assert!(h.cp.ops().is_empty(), "{tag} {mode:?}: nothing goes in a stream when no work is recorded");
            assert_eq!(h.named(), plain.named(), "{tag} {mode:?}");
        }
    }
}

#[test]
fn copy_data_behind_recorded_work_writes_no_word_on_the_cpu_wide_or_narrow() {
    // COPY_DATA: src 2 memory, dst 5 memory, wide bit 16. Memory to memory is one device copy of 4 or 8 bytes.
    for wide in [false, true] {
        let c = 2 | (5 << 8) | ((wide as u32) << 16);
        let (rec, plain) = both(&[pkt(op::COPY_DATA, &[c, lo(SRC), hi(SRC), lo(DST), hi(DST)])]);
        assert_eq!(rec.cp.ops(), vec![Rec::Copy { dst: DST, src: SRC, bytes: if wide { 8 } else { 4 } }], "wide {wide}");
        assert!(rec.untouched());
        rec.finish();
        assert_eq!(rec.dst(), plain.dst());
    }
    // An immediate (src 5) is words of the stream behind a pending label.
    for wide in [false, true] {
        let c = 5 | (5 << 8) | ((wide as u32) << 16);
        let (rec, plain) = both(&[pkt(op::COPY_DATA, &[c, 0x1111, 0x2222, lo(DST), hi(DST)])]);
        let want: Vec<(u64, u32)> = if wide { vec![(DST, 0x1111), (DST + 4, 0x2222)] } else { vec![(DST, 0x1111)] };
        assert_eq!(rec.cp.ops(), vec![Rec::Words(want)], "wide {wide}");
        assert!(rec.untouched());
        rec.finish();
        assert_eq!(rec.dst(), plain.dst());
    }
}

// ---------------------------------------------------------------------------------------------
// The fields against the PAL header (fulrlvcp): every value is modelled by its PAL name or refused by name
// ---------------------------------------------------------------------------------------------

const IMMEDIATE: u32 = 0x5A5A;

#[derive(Debug, PartialEq)]
enum Want {
    /// Nothing is written and nothing is named (`dst_nowhere`).
    Nothing,
    /// The destination holds this (a copy: the source window, a fill: the value).
    Copy,
    Fill(u32),
    Named(&'static str),
}

/// What the PAL header (`ME_DMA_DATA_{src_sel,dst_sel,sas,das}_enum`) and the packet walk say for a 16 byte packet with neither increment flag.
fn want(src_sel: u32, dst_sel: u32, sas: bool, das: bool) -> Want {
    // The walk's own guard (`Reader::dma_data_source_defined`, the merged rule) runs before every other check: `sas` with gds is named
    // `dma_data_src_sel_sas_unmodelled:1`, whatever the destination says. `sas` with l2 (3) is not read: the form is the `sas` 0 one
    // (`dma_data_sas_ignored:3` is counted on top and `check` leaves it out of the refusal names).
    let sas = sas && src_sel != 3;
    if src_sel == 1 && sas {
        return Want::Named(DMA_DATA_SAS_WITH_SRC_SEL_GDS);
    }
    if dst_sel == 1 || das {
        return Want::Named(name::DMA_DATA_DST_REGISTER_OR_GDS);
    }
    if dst_sel == 2 {
        return Want::Nothing;
    }
    match (src_sel, sas) {
        (0, false) | (3, false) => Want::Copy,
        (0, true) => Want::Named(DMA_DATA_SRC_REGISTER_INCREMENT_UNMODELLED),
        (1, _) => Want::Named(name::DMA_DATA_SRC_REGISTER_OR_GDS),
        (2, false) => Want::Fill(IMMEDIATE),
        (2, true) => Want::Named(DMA_DATA_SAS_WITH_SRC_SEL_DATA),
        (1, true) | (3, true) => unreachable!("named above"),
        _ => unreachable!(),
    }
}

/// The refusal names of `h`: the counted `dma_data_sas_ignored:3` is not a refusal, the sweep asserts it on its own.
fn refusals(h: &H) -> BTreeMap<String, u64> {
    let mut n = h.named();
    n.remove(DMA_DATA_SAS_IGNORED_WITH_SRC_SEL_L2);
    n
}

fn check(h: &H, w: &Want, tag: &str) {
    let dst = h.dst();
    match w {
        Want::Nothing => {
            assert!(h.untouched(), "{tag}");
            assert!(refusals(h).is_empty(), "{tag}: {:?}", refusals(h));
        }
        Want::Copy => {
            assert_eq!(&dst[..4], &[0x100, 0x101, 0x102, 0x103], "{tag}");
            assert_eq!(dst[4], SENTINEL, "{tag}");
            assert!(refusals(h).is_empty(), "{tag}: {:?}", refusals(h));
        }
        Want::Fill(v) => {
            assert_eq!(&dst[..4], &[*v; 4], "{tag}");
            assert_eq!(dst[4], SENTINEL, "{tag}");
            assert!(refusals(h).is_empty(), "{tag}: {:?}", refusals(h));
        }
        Want::Named(n) => {
            assert!(h.untouched(), "{tag}: refused forms write nothing");
            assert_eq!(refusals(h), BTreeMap::from([(n.to_string(), 1u64)]), "{tag}");
        }
    }
}

#[test]
fn dma_every_src_sel_and_dst_sel_value_is_modelled_with_its_pal_name_or_refused_by_name() {
    // PAL src_sel 0 src_addr_using_sas, 1 gds, 2 data, 3 src_addr_using_l2; dst_sel 0 dst_addr_using_das, 1 gds, 2 dst_nowhere, 3 dst_addr_using_l2;
    // sas and das 0 memory, 1 register. Every combination of the four fields is run, with no recorded work and behind a pending label.
    for dst_sel in 0..4u32 {
        for das in [false, true] {
            for src_sel in 0..4u32 {
                for sas in [false, true] {
                    let src = match (src_sel, sas) {
                        (2, _) => IMMEDIATE as u64,
                        (3, _) => SRC,
                        (_, true) => REF_REG as u64,
                        _ => SRC,
                    };
                    let tag = format!("src_sel {src_sel} sas {sas} dst_sel {dst_sel} das {das}");
                    let w = want(src_sel, dst_sel, sas, das);
                    let (rec, plain) = both(&[set_reg(), dma(src_sel, dst_sel, src, DST, 16, sas, das, false, false)]);
                    check(&plain, &w, &tag);
                    // `sas` with l2 is counted once per packet, whatever the destination says; no other form carries the count.
                    assert_eq!(plain.named().get(DMA_DATA_SAS_IGNORED_WITH_SRC_SEL_L2).copied(), (src_sel == 3 && sas).then_some(1), "{tag}");
                    // Behind recorded work the same bytes land (in the stream) once the batch is done, and the same names are given.
                    assert_eq!(rec.named(), plain.named(), "{tag}");
                    rec.finish();
                    assert_eq!(rec.dst(), plain.dst(), "{tag}");
                }
            }
        }
    }
}

#[test]
fn dma_src_sel_gds_refuses_by_name_with_and_without_sas_and_never_writes_the_register_value() {
    for sas in [false, true] {
        for (saic, daic) in [(false, false), (true, false), (false, true), (true, true)] {
            for bytes in [4u32, 16] {
                let (rec, plain) = both(&[set_reg(), dma(1, 0, REF_REG as u64, DST, bytes, sas, false, saic, daic)]);
                let named = if sas { DMA_DATA_SAS_WITH_SRC_SEL_GDS } else { name::DMA_DATA_SRC_REGISTER_OR_GDS };
                check(&plain, &Want::Named(named), "plain");
                assert_eq!(rec.named(), plain.named(), "sas {sas} saic {saic} daic {daic} bytes {bytes}");
                assert!(rec.cp.ops().is_empty());
                rec.finish();
                assert!(rec.untouched(), "sas {sas} saic {saic} daic {daic} bytes {bytes}");
            }
        }
    }
    // The pure decision: a value no source defines (the field is two bits, a wider value cannot come from a packet) is named too.
    assert_eq!(refuse_form(1, false, 16, true, false), Some(name::DMA_DATA_SRC_REGISTER_OR_GDS));
    assert_eq!(refuse_form(1, true, 16, true, false), Some(DMA_DATA_SAS_WITH_SRC_SEL_GDS));
    // src_sel 3: `sas` is not read, so every `sas` gives the answer of `sas` 0 (a plain copy; the dword forms need whole dwords, and a register source's
    // increment rule does not apply).
    for sas in [false, true] {
        for (bytes, saic, daic) in [(16u64, false, false), (16, true, false), (16, false, true), (16, true, true), (4, false, false), (3, false, false)] {
            assert_eq!(refuse_form(3, sas, bytes, saic, daic), refuse_form(3, false, bytes, saic, daic), "sas {sas} bytes {bytes} saic {saic} daic {daic}");
        }
        assert_eq!(refuse_form(3, sas, 16, false, false), None);
        assert_eq!(refuse_form(3, sas, 3, true, false), Some(DMA_DATA_BYTE_COUNT_NOT_DWORD_MULTIPLE));
    }
    assert_eq!(refuse_form(2, true, 16, false, false), Some(DMA_DATA_SAS_WITH_SRC_SEL_DATA));
    assert_eq!(refuse_form(4, false, 16, false, false), Some(DMA_DATA_SRC_SEL_UNDEFINED));
    assert_eq!(refuse_form(7, true, 0, true, true), Some(DMA_DATA_SRC_SEL_UNDEFINED));
}

#[test]
fn dma_fill_with_a_byte_count_that_is_not_whole_dwords_refuses_by_name_and_a_plain_copy_does_not() {
    for bytes in [1u32, 2, 3, 5, 6, 7, 10] {
        let forms: Vec<(&str, Vec<Vec<u32>>)> = vec![
            ("immediate fill", vec![dma(2, 0, IMMEDIATE as u64, DST, bytes, false, false, false, false)]),
            ("immediate daic", vec![dma(2, 0, IMMEDIATE as u64, DST, bytes, false, false, false, true)]),
            ("register fill", vec![set_reg(), dma(0, 0, REF_REG as u64, DST, bytes, true, false, true, false)]),
            ("register daic", vec![set_reg(), dma(0, 0, REF_REG as u64, DST, bytes, true, false, true, true)]),
            ("saic copy", vec![dma(0, 0, SRC, DST, bytes, false, false, true, false)]),
            ("daic copy", vec![dma(0, 0, SRC, DST, bytes, false, false, false, true)]),
            ("saic daic copy", vec![dma(3, 0, SRC, DST, bytes, false, false, true, true)]),
        ];
        for (tag, packets) in forms {
            let (rec, plain) = both(&packets);
            check(&plain, &Want::Named(DMA_DATA_BYTE_COUNT_NOT_DWORD_MULTIPLE), &format!("{tag} {bytes}"));
            assert!(rec.cp.ops().is_empty(), "{tag} {bytes}");
            rec.finish();
            assert!(rec.untouched(), "{tag} {bytes}");
            assert_eq!(rec.named(), plain.named(), "{tag} {bytes}");
        }
    }
    // Must change nothing: the plain memory copy has a byte count (PAL `byte_count`, 26 bits) and carries any count, as before.
    for src_sel in [0u32, 3] {
        let (rec, plain) = both(&[dma(src_sel, 0, SRC, DST, 6, false, false, false, false)]);
        assert_eq!(rec.cp.ops(), vec![Rec::Copy { dst: DST, src: SRC, bytes: 6 }], "sel {src_sel}");
        assert!(plain.named().is_empty());
        assert_eq!(plain.dst()[0], 0x100);
        assert_eq!(plain.dst()[1] & 0xFFFF, 0x101, "the 2 bytes of the tail are copied");
        assert_eq!(plain.dst()[1] >> 16, SENTINEL >> 16, "and no more");
        rec.finish();
        assert_eq!(rec.dst(), plain.dst());
    }
    // The whole-dword counts the forms carried before are carried still (the same commands as before).
    let (rec, _) = both(&[dma(2, 0, 7, DST, 24, false, false, false, false)]);
    assert_eq!(rec.cp.ops(), vec![Rec::Fill { dst: DST, value: 7, bytes: 24 }]);
    // A register source with no recorded work (the other mode of the walk) refuses a 6 byte fill the same way.
    let mut h = H::new(Mode::Idle);
    h.submit(&cat_all(&[set_reg(), dma(0, 0, REF_REG as u64, DST, 6, true, false, true, false)]));
    assert_eq!(h.named(), BTreeMap::from([(DMA_DATA_BYTE_COUNT_NOT_DWORD_MULTIPLE.to_string(), 1u64)]));
    assert!(h.untouched());
}

#[test]
fn dma_register_source_with_increment_is_modelled_for_one_dword_and_refused_by_name_for_more() {
    // PAL `saic__me_dma_data__increment` 0 / `no_increment` 1: with no increment the one register fills the range; with increment the
    // registers after the first would be read, and no source gives their address step.
    let one = [set_reg(), dma(0, 0, REF_REG as u64, DST, 4, true, false, false, false)];
    let (rec, plain) = both(&one);
    assert!(plain.named().len() == 1 && plain.reader.skips.count(name::DMA_DATA_SRC_REGISTER_OR_GDS) == 1);
    assert_eq!(rec.cp.ops(), vec![Rec::Fill { dst: DST, value: REF_VAL, bytes: 4 }]);
    rec.finish();
    assert_eq!(plain.dst()[0], REF_VAL);
    assert_eq!(rec.dst(), plain.dst());
    for (bytes, saic, daic) in [(8u32, false, false), (8, false, true), (36, false, false)] {
        let (rec, plain) = both(&[set_reg(), dma(0, 0, REF_REG as u64, DST, bytes, true, false, saic, daic)]);
        check(&plain, &Want::Named(DMA_DATA_SRC_REGISTER_INCREMENT_UNMODELLED), &format!("{bytes} {saic} {daic}"));
        assert!(rec.cp.ops().is_empty());
        rec.finish();
        assert!(rec.untouched());
    }
    // No increment: a fill of any whole number of dwords.
    let (rec, plain) = both(&[set_reg(), dma(0, 0, REF_REG as u64, DST, 8, true, false, true, false)]);
    assert_eq!(rec.cp.ops(), vec![Rec::Fill { dst: DST, value: REF_VAL, bytes: 8 }]);
    rec.finish();
    assert_eq!(&plain.dst()[..3], &[REF_VAL, REF_VAL, SENTINEL]);
    assert_eq!(rec.dst(), plain.dst());
    // A memory source with increment is untouched by this rule.
    let (rec, plain) = both(&[dma(0, 0, SRC, DST, 16, false, false, false, false)]);
    assert!(plain.named().is_empty());
    rec.finish();
    assert_eq!(rec.dst(), plain.dst());
}
