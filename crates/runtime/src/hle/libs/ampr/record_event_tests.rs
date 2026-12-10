//! Unit tests of the APR record write sites against the held-copy table (`copyfresh`): a record that writes the guest is an
//! event at its completion point; a record that writes no guest memory is none.
//!
//! A record that writes guest memory (the four `WRITE_ADDR*` opcodes: `wr64(a, value)` at the record's own address) is a
//! port write of 8 bytes. `WRITE_COUNTER` writes only the port's own counter table. The tests run `execute` on host memory
//! standing in for the guest (the code reads the address from the record and does not check it against any map).

use super::*;
use crate::gpu::native_frame::copyfresh::{self, Basis};

/// One 0x20-byte record: opcode, counter index (byte 1), address (bytes 8..16), value (bytes 16..24).
fn rec_fixed(opcode: u8, idx: u8, a: u64, v: u64) -> Vec<u8> {
    let mut r = vec![0u8; REC_FIXED as usize];
    r[0] = opcode;
    r[1] = idx;
    r[8..16].copy_from_slice(&a.to_le_bytes());
    r[16..24].copy_from_slice(&v.to_le_bytes());
    r
}

fn run(records: Vec<u8>) -> (i32, u32) {
    execute(&Submission { id: 1, cb: 0, records, result: 0 })
}

/// A host buffer standing in for guest memory: 0x4000 bytes, 8-byte aligned. `a` is the record's target inside it.
struct Guest {
    mem: Vec<u64>,
}
impl Guest {
    fn new() -> Guest {
        Guest { mem: vec![0u64; 0x800] }
    }
    fn base(&self) -> u64 {
        self.mem.as_ptr() as u64
    }
    fn target(&self) -> u64 {
        self.base() + 0x1000
    }
    fn word(&self, off: u64) -> u64 {
        unsafe { rd64(self.base() + off) }
    }
}

/// Copies held (stamp taken before the copy was made, as a reader does) over ranges relative to the target `a`:
/// [a-8, a) just before, [a, a+8) the word, [a+7, a+8) its last byte, [a-4, a+4) straddling its start, [a+8, a+16) just after.
fn held(g: &Guest) -> Vec<(&'static str, bool, (u64, u64), u64)> {
    let a = g.target();
    let fresh = copyfresh::global();
    let cases: [(&str, bool, (u64, u64)); 5] = [
        ("before", false, (a - 8, 8)),
        ("the word", true, (a, 8)),
        ("last byte", true, (a + 7, 1)),
        ("straddles the start", true, (a - 4, 8)),
        ("after", false, (a + 8, 8)),
    ];
    cases.iter().map(|&(n, hit, r)| (n, hit, r, fresh.stamp())).collect()
}

fn assert_events(held: &[(&'static str, bool, (u64, u64), u64)], what: &str) {
    let fresh = copyfresh::global();
    for &(name, hit, r, stamp) in held {
        assert_eq!(fresh.changed_since(&[r], stamp), hit, "{what}: held copy {name} {r:x?}");
    }
}

/// Where the change matters: each of the four opcodes that write the guest retires a held copy over its 8-byte target and
/// leaves the copies next to it (before, after) alone; the value written is the opcode's own.
#[test]
fn a_write_addr_record_retires_a_held_copy_over_its_target() {
    // (opcode, counter index, value in the record, expected word written)
    COUNTERS.words[40].store(0x1111_2222, Ordering::Release);
    COUNTERS.words[41].store(0x3333_4444, Ordering::Release);
    let forms: [(&str, u8, u8, u64, Option<u64>); 4] = [
        ("WRITE_ADDR", op::WRITE_ADDR, 0, 0xdead_beef_0123_4567, Some(0xdead_beef_0123_4567)),
        ("WRITE_ADDR_TIME", op::WRITE_ADDR_TIME, 0, 0, None),
        ("WRITE_ADDR_COUNTER", op::WRITE_ADDR_COUNTER, 40, 0, Some(0x1111_2222)),
        ("WRITE_ADDR_COUNTER_PAIR", op::WRITE_ADDR_COUNTER_PAIR, 40, 0, Some(0x3333_4444_1111_2222)),
    ];
    for (name, opcode, idx, v, want) in forms {
        let g = Guest::new();
        let a = g.target();
        let h = held(&g);
        // Nothing noted yet: every copy is still unchanged (the must-change-nothing side).
        assert!(h.iter().all(|&(_, _, r, stamp)| !copyfresh::global().changed_since(&[r], stamp)), "{name}: clean before");
        assert_eq!(run(rec_fixed(opcode, idx, a, v)), (0, 0), "{name}");
        match want {
            Some(w) => assert_eq!(g.word(0x1000), w, "{name}: value"),
            None => assert_ne!(g.word(0x1000), 0, "{name}: the time stamp counter is not zero"),
        }
        assert_eq!(g.word(0xff8), 0, "{name}: nothing before the target");
        assert_eq!(g.word(0x1008), 0, "{name}: nothing after the target");
        // The held copy over the target is retired; the ones before and after are not.
        assert_events(&h, name);
    }
}

/// The held copy is retired and a copy made after the record (new stamp) is fresh again; the old one stays stale.
#[test]
fn a_copy_made_after_the_record_is_not_retired_by_it() {
    let g = Guest::new();
    let a = g.target();
    let fresh = copyfresh::global();
    let s0 = fresh.stamp();
    let old = fresh.insert_copy(&[(a, 8)], s0, Basis::ReadOnlyPages);
    assert_eq!(run(rec_fixed(op::WRITE_ADDR, 0, a, 7)), (0, 0));
    let s1 = fresh.stamp();
    assert!(fresh.changed_since(&[(a, 8)], s0));
    assert!(!fresh.changed_since(&[(a, 8)], s1), "a copy read after the record sees the new word");
    fresh.release(old);
}

/// The must-change-nothing cases: `WRITE_COUNTER` writes no guest memory (its address bytes are not an address and are not
/// touched), and a truncated record fails before any write; neither notes anything.
#[test]
fn records_that_write_no_guest_memory_note_nothing() {
    let g = Guest::new();
    let a = g.target();
    let h = held(&g);
    // WRITE_COUNTER with the address field naming the buffer: the guest is not written, the counter is.
    COUNTERS.words[50].store(0, Ordering::Release);
    assert_eq!(run(rec_fixed(op::WRITE_COUNTER, 50, a, 0x55)), (0, 0));
    assert_eq!(COUNTERS.words[50].load(Ordering::Acquire), 0x55);
    assert_eq!(g.word(0x1000), 0, "WRITE_COUNTER does not write the address field");
    // Every other form of record that is not a guest write: NOP, MARKER, RESET_GS, MAP_END.
    let mut rest = Vec::new();
    for opcode in [op::NOP, op::MARKER] {
        rest.extend_from_slice(&[opcode, 0, 0, 0]);
    }
    rest.extend_from_slice(&[op::RESET_GS, 0, 0, 0]);
    rest.extend_from_slice(&[op::MAP_END, 0, 0, 0]);
    assert_eq!(run(rest), (0, 0));
    // A truncated WRITE_ADDR (shorter than its 0x20 bytes) is refused (EINVAL at its offset) before any write.
    let mut cut = rec_fixed(op::WRITE_ADDR, 0, a, 0x77);
    cut.truncate(REC_FIXED as usize - 1);
    assert_eq!(run(cut), (sce(EINVAL), 0));
    assert_eq!(g.word(0x1000), 0);
    // Nothing was noted over any of the held copies.
    for &(name, _, r, stamp) in &h {
        assert!(!copyfresh::global().changed_since(&[r], stamp), "held copy {name} {r:x?} is untouched");
    }
}

/// A submission with several records notes each target on its own: two targets in different pages, the copy over a third
/// place (never written) stays.
#[test]
fn each_record_of_a_submission_notes_its_own_target() {
    let g = Guest::new();
    let (a, b, c) = (g.base() + 0x100, g.base() + 0x2000, g.base() + 0x3000);
    let fresh = copyfresh::global();
    let stamps = (fresh.stamp(), fresh.stamp(), fresh.stamp());
    let mut recs = rec_fixed(op::WRITE_ADDR, 0, a, 1);
    recs.extend(rec_fixed(op::WRITE_ADDR, 0, b, 2));
    assert_eq!(run(recs), (0, 0));
    assert!(fresh.changed_since(&[(a, 8)], stamps.0));
    assert!(fresh.changed_since(&[(b, 8)], stamps.1));
    assert!(!fresh.changed_since(&[(c, 8)], stamps.2));
    assert_eq!((g.word(0x100), g.word(0x2000), g.word(0x3000)), (1, 2, 0));
}
