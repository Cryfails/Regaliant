//! Rule tests of the Spine side of the command processor's waits and memory packets (parts cp1, cp2 and cp3 of the owner's lists): a 64-bit wait is
//! met only by an 8-byte write or by the memory word, a counter past the reference meets a greater-or-equal or greater-than wait at once and by a
//! later write, WRITE_DATA books its label forms in the Spine, and the packets that name an unmapped address book nothing. A fake device whose
//! timelines never move; a sparse guest memory; hand-built PM4 streams for the reader path. No game, no GPU.
//!
//! No new rule: each case pins what the code does today against its primary source (PAL `gfx9_plus_merged_f32_pfp_pm4_packets.h`:
//! `PFP_WAIT_REG_MEM_function_enum`, `PM4_PFP_WAIT_REG_MEM64`, `PM4_PFP_WRITE_DATA` with `addr_incr` and `dst_sel`), with a case where the rule must
//! change nothing. Cost: none in the frame path (test code only).

use super::*;
use crate::gpu::GFX;
use crate::gpu::native_frame::effects::{LabelBook, SparseHost};
use crate::gpu::native_frame::reader::Reader;
use crate::hle::libs::agc_cmd::op;

const BASE: u64 = 0x4_0000_0000;
const A: u64 = BASE + 0x1000;

/// A device whose timelines never move: nothing completes, so every effect stays pending.
#[derive(Default)]
struct Fake {
    next_cmd: AtomicU64,
}

impl Backend for Fake {
    fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Ok(())
    }
    fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Ok(self.next_cmd.fetch_add(1, Ordering::SeqCst) + 100)
    }
    fn wait_barrier(&self, _cmd: CmdId) {}
    fn submit(&self, _slot: usize, _items: &[SubmitItem]) -> Result<(), BackendError> {
        Ok(())
    }
    fn value(&self, _slot: usize) -> Result<u64, BackendError> {
        Ok(0)
    }
    fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
        std::thread::sleep(Duration::from_millis(1));
        Ok(())
    }
}

fn quick() -> Cfg {
    Cfg {
        gpu_stall: Duration::from_millis(60),
        report: Duration::from_millis(90),
        ring_full: Duration::from_millis(60),
        progress_stall: Duration::from_millis(50),
        scan: Duration::from_millis(1),
        cycle_poll: Duration::from_millis(5),
    }
}

struct Rig {
    host: Arc<SparseHost>,
    spine: Arc<Spine>,
}

impl Rig {
    fn new() -> Rig {
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(Arc::new(Fake::default()), host.clone(), quick());
        Rig { host, spine }
    }

    fn gfx(&self) -> usize {
        self.spine.attach(GFX, "gfx").unwrap()
    }

    /// A reader of the graphics queue on this spine.
    fn reader(&self) -> Reader {
        let mut reader = Reader::new("gpu-gfx", GFX, false, self.host.clone(), Arc::new(LabelBook::default()));
        reader.attach_spine(self.spine.clone());
        reader
    }

    /// Puts the stream in memory and walks it.
    fn run(&self, reader: &mut Reader, at: u64, words: &[u32]) {
        self.host.put(at, words);
        reader.run(at, words.len() as u32);
    }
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

/// WRITE_DATA: `dst` is `dst_sel` (bits 11:8), `no_incr` is `addr_incr` (bit 16).
fn write_data(dst: u32, no_incr: bool, addr: u64, values: &[u32]) -> Vec<u32> {
    let mut payload = vec![(dst << 8) | ((no_incr as u32) << 16), lo(addr), hi(addr)];
    payload.extend_from_slice(values);
    pkt(op::WRITE_DATA, &payload)
}

fn release_mem(addr: u64, data: u64, data_sel: u32) -> Vec<u32> {
    pkt(op::RELEASE_MEM, &[0x28 | (5 << 8), data_sel << 29, lo(addr), hi(addr), lo(data), hi(data), 0])
}

fn req(addr: u64, wide: bool, func: u32, reference: u64, mask: u64) -> WaitReq {
    WaitReq { addr, wide, func, mask, reference }
}

/// Whether each function of PAL's enum is met by the value being below, equal to or above the reference.
const MET: [[bool; 3]; 7] = [[true, true, true], [true, false, false], [true, true, false], [false, true, false], [true, false, true], [false, true, true], [false, false, true]];

// ---------------------------------------------------------------------------------------------
// meets(): which write meets which wait
// ---------------------------------------------------------------------------------------------

/// A wait of 64 bits is met only by a value written as 8 bytes (its function and values do not matter: the 4-byte write cannot be the 64-bit word);
/// a wait of 32 bits is met by a 4-byte write and by the low dword of an 8-byte write; each by the table of PAL's functions on `value & mask`.
#[test]
fn cp_rules_meets_a_wide_wait_only_by_an_eight_byte_value() {
    // Wide wait, 4-byte effect: not met by any function, even the always-pass one and a value that would pass.
    for func in 0..=6u32 {
        for value in [4u64, 5, 6] {
            assert!(!Spine::meets(&req(A, true, func, 5, u64::MAX), value, false), "func {func} value {value}");
        }
    }
    // Wide wait, 8-byte effect: the table, on the whole 64 bits (the high dword decides where the low dwords order the other way).
    for (func, row) in MET.iter().enumerate() {
        for (case, value) in [0x1_FFFF_FFFFu64, 0x2_0000_0005, 0x3_0000_0000].into_iter().enumerate() {
            assert_eq!(Spine::meets(&req(A, true, func as u32, 0x2_0000_0005, u64::MAX), value, true), row[case], "func {func} value {value:#x}");
        }
    }
    // The 64-bit mask applies to both sides.
    assert!(Spine::meets(&req(A, true, 3, 0x2_0000_0005, 0xFFFF_FFFF), 0x9_0000_0005, true));
    assert!(!Spine::meets(&req(A, true, 3, 0x2_0000_0005, u64::MAX), 0x9_0000_0005, true));
    // Narrow wait, 4-byte effect: the table.
    for (func, row) in MET.iter().enumerate() {
        for (case, value) in [4u64, 5, 6].into_iter().enumerate() {
            assert_eq!(Spine::meets(&req(A, false, func as u32, 5, 0xFFFF_FFFF), value, false), row[case], "func {func} value {value}");
        }
    }
    // Narrow wait, 8-byte effect: only the low dword takes part.
    assert!(Spine::meets(&req(A, false, 3, 5, 0xFFFF_FFFF), 0x7_0000_0005, true));
    assert!(Spine::meets(&req(A, false, 6, 0, 0xFFFF_FFFF), 0x0_FFFF_FFFF, true));
    assert!(!Spine::meets(&req(A, false, 6, 5, 0xFFFF_FFFF), 0x9_0000_0003, true));
}

/// What the pending writes of the queue say of a wait: a 4-byte label does not meet a 64-bit wait (it falls to the memory word), an 8-byte label does;
/// the 4-byte label meets the 32-bit wait. Then the waits themselves: the 8-byte one is ordered after its writer at once, the 4-byte one against the
/// 64-bit wait does not end until the memory word holds the 8-byte value, and ends when it does.
#[test]
fn cp_rules_a_wide_wait_is_not_met_by_a_four_byte_label_until_memory_holds_the_eight_byte_value() {
    let wide = req(A, true, 3, 5, u64::MAX);
    let narrow = req(A, false, 3, 5, 0xFFFF_FFFF);
    {
        let rig = Rig::new();
        let g = rig.gfx();
        rig.spine.release(g, vec![Effect::Label { addr: A, value: 5, wide: false }]).unwrap();
        let p = rig.spine.pending_for(&wide);
        assert!((p.matching.is_none(), p.mask) == (true, 1 << g), "a 4-byte label of 5 does not meet the 64-bit wait for 5: {p:?}");
        assert!(rig.spine.pending_for(&narrow).matching.is_some(), "it meets the 32-bit wait for 5");
        // The 32-bit wait is ordered after the writer; nothing waits on the memory.
        assert_eq!(rig.spine.wait_mem(g, narrow, None), WaitEnd::Ordered);
    }

    // The 64-bit wait ends only when the memory holds the 8-byte word: a writer thread puts it after a while.
    let rig = Rig::new();
    let g = rig.gfx();
    rig.spine.release(g, vec![Effect::Label { addr: A, value: 5, wide: false }]).unwrap();
    let written = AtomicBool::new(false);
    let end = std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(30));
            written.store(true, Ordering::SeqCst);
            rig.host.wr64(A, 5);
        });
        rig.spine.wait_mem(g, wide, None)
    });
    assert!(written.load(Ordering::SeqCst), "the wait returned before the memory held the value: {end:?}");
    assert_eq!(end, WaitEnd::Met { polled: true });

    // An 8-byte label of the same value meets the 64-bit wait at once, ordered after its writer; a label of another value does not match.
    let rig = Rig::new();
    let g = rig.gfx();
    rig.spine.release(g, vec![Effect::Label { addr: A, value: 5, wide: true }]).unwrap();
    assert!(rig.spine.pending_for(&wide).matching.is_some());
    assert_eq!(rig.spine.wait_mem(g, wide, None), WaitEnd::Ordered);
    assert!(rig.spine.pending_for(&req(A, true, 3, 6, u64::MAX)).matching.is_none());
}

/// MF3: the dwords an effect puts on a wait's word (`Spine::effect_word`) and the compare over the word as it is and as it will be
/// (`WaitReq::matches_landed`). Pure. Must change nothing: with no write to land the compare is `matches_value` alone.
#[test]
fn cp_rules_the_overlay_of_a_write_on_the_wait_word_is_its_own_dwords() {
    let wide = req(A, true, 3, 5, u64::MAX);
    let narrow = req(A, false, 3, 5, 0xFFFF_FFFF);
    let label = |addr, value, wide| Effect::Label { addr, value, wide };
    let words = |words: Vec<(u64, u32)>| Effect::Words { words, label: None, gpu: false, note: false };
    // A 4-byte label of the word's low dword; an 8-byte label whole; a 4-byte label of the high dword (a 64-bit wait only).
    assert_eq!(Spine::effect_word(&label(A, 5, false), &wide), Some((0xFFFF_FFFF, 5)));
    assert_eq!(Spine::effect_word(&label(A, 0x7_0000_0005, true), &wide), Some((u64::MAX, 0x7_0000_0005)));
    assert_eq!(Spine::effect_word(&label(A + 4, 9, false), &wide), Some((0xFFFF_FFFF << 32, 9 << 32)));
    assert_eq!(Spine::effect_word(&label(A + 4, 9, false), &narrow), None, "the high dword is not a 32-bit wait's word");
    // An 8-byte label one dword below: its high dword is the 32-bit wait's word.
    assert_eq!(Spine::effect_word(&label(A - 4, 0x7_0000_0001, true), &narrow), Some((0xFFFF_FFFF, 7)));
    // WRITE_DATA words: the last write of a dword wins, other words are not the word's.
    assert_eq!(Spine::effect_word(&words(vec![(A, 1), (A + 0x100, 8), (A, 2)]), &wide), Some((0xFFFF_FFFF, 2)));
    assert_eq!(Spine::effect_word(&words(vec![(A + 0x100, 8)]), &wide), None);
    // A write whose bytes are not known here, a write off the word's dword places, and an effect that writes nothing: no overlay.
    assert_eq!(Spine::effect_word(&Effect::Stamp { addr: A, at: 0, wide: false }, &wide), None);
    assert_eq!(Spine::effect_word(&label(A + 2, 5, false), &wide), None, "not on the dword places");
    assert_eq!(Spine::effect_word(&Effect::Eop { ctx: 0 }, &wide), None);

    // The compare as the word is and as it will be: both must meet.
    assert!(wide.matches_landed(5, Some((0xFFFF_FFFF, 5))));
    assert!(!wide.matches_landed(5, Some((0xFFFF_FFFF, 3))), "the label would leave 3");
    assert!(!wide.matches_landed(3, Some((0xFFFF_FFFF, 5))), "the word is 3 now");
    let high = req(A, true, 3, 0x1_0000_0005, u64::MAX);
    assert!(high.matches_landed(0x1_0000_0005, Some((0xFFFF_FFFF, 5))), "the high dword the write does not touch is kept");
    assert!(!high.matches_landed(0x1_0000_0005, Some((0xFFFF_FFFF, 3))));
    // Must change nothing: with nothing to land, or a zero mask, it is the plain compare.
    for value in [4u64, 5, 6] {
        assert_eq!(wide.matches_landed(value, None), wide.matches_value(value));
        assert_eq!(wide.matches_landed(value, Some((0, 0))), wide.matches_value(value));
    }
}

/// MF3: the poll reads a word that has a submitted write over it (`Pending::lands`). It ends only when the word meets the compare as it is now and
/// as it will be once the write has landed: the 4-byte label of 5 over the CPU's 8-byte 5 leaves 5, so a 64-bit wait for 5 ends; the label of 3
/// over a memory 5 leaves 3, so the wait holds (must change nothing); the high dword the label does not write is kept; a write whose bytes are
/// not known (a stamp) holds; and so do the waiting queue's own WRITE_DATA words, which the CP made before the wait.
#[test]
fn cp_rules_a_poll_over_a_submitted_label_ends_only_when_the_word_meets_as_it_is_and_as_it_will_be() {
    let wide = req(A, true, 3, 5, u64::MAX);
    // The label of 5 is in flight (the fake device never completes it); the memory holds nothing yet, then the CPU's 8-byte 5.
    let rig = Rig::new();
    let g = rig.gfx();
    rig.spine.release(g, vec![Effect::Label { addr: A, value: 5, wide: false }]).unwrap();
    rig.spine.flush(g).unwrap();
    let p = rig.spine.pending_for(&wide);
    assert_eq!((p.mask, p.submitted, p.lands, p.ran_words), (1 << g, 1 << g, Some((0xFFFF_FFFF, 5)), 0), "{p:?}");
    assert_eq!(rig.spine.met_after_read(g, &wide, true, false), None, "the word is 0 now");
    rig.host.wr64(A, 5);
    assert_eq!(rig.spine.met_after_read(g, &wide, true, false), Some(WaitEnd::Met { polled: true }));
    // The first look (not polled) keeps queue order: any pending write holds it.
    assert_eq!(rig.spine.met_after_read(g, &wide, false, false), None);

    // The high dword the label does not write is part of the word either way.
    let high = req(A, true, 3, 0x1_0000_0005, u64::MAX);
    rig.host.wr64(A, 0x1_0000_0005);
    assert_eq!(rig.spine.met_after_read(g, &high, true, false), Some(WaitEnd::Met { polled: true }));

    // Must change nothing: the label of 3 over a memory that holds 5 leaves 3, which does not meet the wait for 5.
    let rig = Rig::new();
    let g = rig.gfx();
    rig.spine.release(g, vec![Effect::Label { addr: A, value: 3, wide: false }]).unwrap();
    rig.spine.flush(g).unwrap();
    rig.host.wr64(A, 5);
    let p = rig.spine.pending_for(&wide);
    assert_eq!(p.lands, Some((0xFFFF_FFFF, 3)));
    assert_eq!(rig.spine.met_after_read(g, &wide, true, false), None);

    // A write whose bytes are not known here (a stamp, written at completion) holds the poll though the memory holds the value.
    let rig = Rig::new();
    let g = rig.gfx();
    rig.spine.release(g, vec![Effect::Stamp { addr: A, at: 0, wide: false }]).unwrap();
    rig.spine.flush(g).unwrap();
    rig.host.wr64(A, 5);
    let p = rig.spine.pending_for(&wide);
    assert_eq!((p.submitted, p.lands), (1 << g, None), "{p:?}");
    assert_eq!(rig.spine.met_after_read(g, &wide, true, false), None);

    // The waiting queue's own WRITE_DATA words were made by the CP before the wait: the word must already hold them, so the poll holds until
    // they publish (its memory here holds the 8-byte 5 the label of the same value leaves).
    let rig = Rig::new();
    let g = rig.gfx();
    rig.spine.release(g, vec![Effect::Label { addr: A + 0x1000, value: 1, wide: false }]).unwrap();
    rig.spine.write_words(g, vec![(A, 5)], Some((A, 5, false))).unwrap();
    rig.spine.flush(g).unwrap();
    rig.host.wr64(A, 5);
    let p = rig.spine.pending_for(&wide);
    assert_eq!((p.lands, p.ran_words), (Some((0xFFFF_FFFF, 5)), 1 << g), "{p:?}");
    assert_eq!(rig.spine.met_after_read(g, &wide, true, false), None);
}

/// A counter already past the reference meets a greater-or-equal or a greater-than wait at the first read (`met_now`), 32 and 64-bit; a later write of
/// a value past the reference meets it as a pending writer (ordered after it), and a write of the reference itself does not meet a greater-than wait.
#[test]
fn cp_rules_a_counter_past_the_reference_meets_greater_waits_at_once_and_by_a_later_write() {
    // Met now: the memory word is 9.
    let rig = Rig::new();
    let g = rig.gfx();
    rig.host.put(A, &[9, 0]);
    for (func, reference) in [(5u32, 7u64), (5, 9), (6, 8), (4, 8), (2, 9)] {
        assert_eq!(rig.spine.wait_mem(g, req(A, false, func, reference, 0xFFFF_FFFF), None), WaitEnd::Met { polled: false }, "func {func} reference {reference}");
    }
    assert_eq!(rig.spine.q(g).stats.met_now, 5);
    // The 64-bit counter: 0x1_0000_0000 is past 0xFFFF_FFFF.
    rig.host.wr64(A + 8, 0x1_0000_0000);
    assert_eq!(rig.spine.wait_mem(g, req(A + 8, true, 6, 0xFFFF_FFFF, u64::MAX), None), WaitEnd::Met { polled: false });
    assert_eq!(rig.spine.wait_mem(g, req(A + 8, true, 5, 0xFFFF_FFFF, u64::MAX), None), WaitEnd::Met { polled: false });
    assert_eq!(rig.spine.q(g).stats.met_now, 7);
    // Nothing was submitted for them: the queue holds no work.
    assert_eq!(rig.spine.q(g).last_value, 0);

    // A later write past the reference: pending labels of 9 against >= 7, 8 against > 7 and a wide one past 32 bits.
    for (func, reference, label) in [(5u32, 7u64, 9u64), (6, 7, 8), (5, 7, 7)] {
        let rig = Rig::new();
        let g = rig.gfx();
        rig.spine.release(g, vec![Effect::Label { addr: A, value: label, wide: false }]).unwrap();
        assert_eq!(rig.spine.wait_mem(g, req(A, false, func, reference, 0xFFFF_FFFF), None), WaitEnd::Ordered, "func {func} reference {reference} label {label}");
    }
    let rig = Rig::new();
    let g = rig.gfx();
    rig.spine.release(g, vec![Effect::Label { addr: A, value: 0x1_0000_0000, wide: true }]).unwrap();
    assert_eq!(rig.spine.wait_mem(g, req(A, true, 6, 0xFFFF_FFFF, u64::MAX), None), WaitEnd::Ordered);
    // Must change nothing: a pending write of the reference itself does not meet "greater than".
    let rig = Rig::new();
    let g = rig.gfx();
    rig.spine.release(g, vec![Effect::Label { addr: A, value: 7, wide: false }]).unwrap();
    assert!(rig.spine.pending_for(&req(A, false, 6, 7, 0xFFFF_FFFF)).matching.is_none());
    assert!(rig.spine.pending_for(&req(A, false, 5, 7, 0xFFFF_FFFF)).matching.is_some());
}

// ---------------------------------------------------------------------------------------------
// WRITE_DATA's label forms in the Spine
// ---------------------------------------------------------------------------------------------

/// (address increment off, the values, the label the packet books: (value, wide), the word list the effect holds with the words at `at + 4 * offset`)
type Form = (bool, &'static [u32], Option<(u64, bool)>, &'static [(u64, u32)]);

const FORMS: [Form; 8] = [
    (false, &[0xA1], Some((0xA1, false)), &[(0, 0xA1)]),
    (true, &[0xA1], Some((0xA1, false)), &[(0, 0xA1)]),
    (false, &[0xA1, 0xA2], Some((0xA1 | 0xA2 << 32, true)), &[(0, 0xA1), (4, 0xA2)]),
    (true, &[0xA1, 0xA2], None, &[(0, 0xA1), (0, 0xA2)]),
    (false, &[0xA1, 0xA2, 0xA3], None, &[(0, 0xA1), (4, 0xA2), (8, 0xA3)]),
    (true, &[0xA1, 0xA2, 0xA3], None, &[(0, 0xA1), (0, 0xA2), (0, 0xA3)]),
    (false, &[0xA1, 0xA2, 0xA3, 0xA4, 0xA5], None, &[(0, 0xA1), (4, 0xA2), (8, 0xA3), (12, 0xA4), (16, 0xA5)]),
    (true, &[0xA1, 0xA2, 0xA3, 0xA4, 0xA5], None, &[(0, 0xA1), (0, 0xA2), (0, 0xA3), (0, 0xA4), (0, 0xA5)]),
];

/// WRITE_DATA to memory on an idle queue (written at once): the history holds a label for one value (32-bit) and for two values with the increment
/// (64-bit); two values without increment, and three or more values, are written as words and book no label (no history, no label write).
#[test]
fn cp_forms_write_data_books_its_label_in_the_spine_history() {
    for (i, (no_incr, values, label, _)) in FORMS.iter().enumerate() {
        let rig = Rig::new();
        let g = rig.gfx();
        let mut reader = rig.reader();
        let at = BASE + 0x10_0000 + 0x1000 * i as u64;
        rig.run(&mut reader, BASE + 0x2000, &write_data(5, *no_incr, at, values));
        let what = format!("no_incr {no_incr} values {values:x?}");
        assert!(reader.skips.is_empty(), "{what}: {:?}", reader.skips);
        let stats = rig.spine.q(g).stats;
        assert_eq!((stats.data_at_once, stats.data_deferred), (1, 0), "{what}");
        let hist = rig.spine.hist.lock();
        match label {
            Some((value, wide)) => {
                let h = hist.get(&at).unwrap_or_else(|| panic!("{what}: no history"));
                let w = h.recent[(h.n - 1) % HIST_DEPTH];
                assert_eq!((h.n, w.value, w.wide, stats.label_writes), (1, *value, *wide, 1), "{what}");
            }
            None => {
                assert!(hist.get(&at).is_none() && hist.get(&(at + 4)).is_none(), "{what}: a form with no label has no history");
                assert_eq!(stats.label_writes, 0, "{what}");
            }
        }
        drop(hist);
        // The memory holds the words in order (the last one of an unincremented run).
        let mut want = std::collections::BTreeMap::new();
        for &(off, v) in FORMS[i].3 {
            want.insert(off, v);
        }
        for (off, v) in want {
            assert_eq!(rig.host.get(at + off), v, "{what}: at +{off}");
        }
    }
}

/// WRITE_DATA to memory behind a pending effect (deferred): the effect the Spine holds is the word list in order, at consecutive addresses with the
/// increment and all at the one address without it, with the label of the same forms as above.
#[test]
fn cp_forms_write_data_hands_the_spine_the_word_list_and_the_label_of_each_form() {
    for (i, (no_incr, values, label, words)) in FORMS.iter().enumerate() {
        let rig = Rig::new();
        let g = rig.gfx();
        // A pending end-of-pipe effect ahead of the packet: its words wait for the queue.
        rig.spine.release(g, vec![Effect::Eop { ctx: 1 }]).unwrap();
        let mut reader = rig.reader();
        let at = BASE + 0x10_0000 + 0x1000 * i as u64;
        rig.run(&mut reader, BASE + 0x2000, &write_data(5, *no_incr, at, values));
        let what = format!("no_incr {no_incr} values {values:x?}");
        assert!(reader.skips.is_empty(), "{what}: {:?}", reader.skips);
        let q = rig.spine.q(g);
        assert_eq!(q.stats.data_deferred, 1, "{what}");
        let e = q.closed.back().and_then(|b| b.effects.last()).unwrap_or_else(|| panic!("{what}: no effect"));
        let want_words: Vec<(u64, u32)> = words.iter().map(|&(off, v)| (at + off, v)).collect();
        let want_label = label.map(|(v, wide)| (at, v, wide));
        assert_eq!(e, &Effect::Words { words: want_words, label: want_label, gpu: false, note: want_label.is_none() }, "{what}");
        drop(q);
        assert_eq!(rig.host.get(at), 0, "{what}: nothing is written before the batch completes");
    }
}

// ---------------------------------------------------------------------------------------------
// Addresses the host does not map
// ---------------------------------------------------------------------------------------------

/// WRITE_DATA and RELEASE_MEM at an address the host does not map are named and book nothing in the Spine (no effect, no history); the same packets at
/// a mapped address book their effect.
#[test]
fn cp_rules_packets_at_unmapped_memory_book_no_effect_in_the_spine() {
    let mapped_end = BASE + 0x10_0000;
    let rig = Rig::new();
    rig.host.set_limits(BASE + 0x20_0000, mapped_end);
    let g = rig.gfx();
    let mut reader = rig.reader();
    for (what, stream, name) in [
        ("WRITE_DATA valid and unmapped", write_data(5, false, mapped_end, &[1]), "write_data_outside_memory"),
        ("WRITE_DATA outside the space", write_data(5, false, BASE + 0x30_0000, &[1, 2]), "write_data_outside_memory"),
        ("WRITE_DATA straddling the end", write_data(5, false, mapped_end - 4, &[1, 2]), "write_data_outside_memory"),
        ("RELEASE_MEM 32-bit label", release_mem(mapped_end, 7, 1), "release_mem_outside_memory"),
        ("RELEASE_MEM 64-bit label", release_mem(BASE + 0x30_0000, 7, 2), "release_mem_outside_memory"),
        ("RELEASE_MEM clock", release_mem(mapped_end - 4, 0, 3), "release_mem_outside_memory"),
    ] {
        let before = reader.skips.count(name);
        rig.run(&mut reader, BASE + 0x2000, &stream);
        assert_eq!(reader.skips.count(name), before + 1, "{what}");
        let q = rig.spine.q(g);
        assert_eq!((q.pending, q.last_value, q.open.effects.len(), q.closed.len(), q.stats.label_writes), (0, 0, 0, 0, 0), "{what}");
    }
    assert!(rig.spine.hist.lock().is_empty());
    // Must change nothing: at a mapped address the WRITE_DATA label is booked (written at once, idle queue) and the RELEASE_MEM label is an effect.
    rig.run(&mut reader, BASE + 0x2000, &write_data(5, false, BASE + 0x8_0000, &[1]));
    assert!(rig.spine.hist.lock().contains_key(&(BASE + 0x8_0000)));
    rig.run(&mut reader, BASE + 0x2000, &release_mem(BASE + 0x8_1000, 7, 1));
    let q = rig.spine.q(g);
    assert_eq!((q.pending, q.closed.len()), (1, 1));
    assert_eq!(q.closed.back().unwrap().effects, vec![Effect::Label { addr: BASE + 0x8_1000, value: 7, wide: false }]);
}
