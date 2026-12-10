//! cp4refuse: the COPY_DATA 64-bit register form refused by name, and the FLIP mode word's census note. No game, no GPU.

use super::effects::{LabelBook, SparseHost};
use super::reader::Reader;
use super::{QueueWindow, Skips, WindowEnd, name, render_rows};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use std::sync::Arc;
use std::sync::atomic::Ordering;

const BASE: u64 = 0x4_0000_0000;
/// A register in the SH window (0xB000..0xBFFF).
const REG: u32 = 0xB000 + 8;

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

    fn named(&self) -> Vec<(String, u64)> {
        let mut m = std::collections::BTreeMap::new();
        self.reader.skips.add_into(&mut m);
        // The register census lines (`regs::regdisp`, round R13: `reg_unlisted_0x0B008` for the SET_SH_REG write below) are not refusals of the packet.
        m.retain(|n, _| !super::regs::regdisp::is_census_name(n));
        m.into_iter().collect()
    }
}

/// PAL `ME_COPY_DATA_count_sel_enum` 1 (64 bits) with `ME_COPY_DATA_dst_sel_enum` 0 (register): refused by name for every source select, nothing
/// is written (the register keeps its value, the memory beside it too).
#[test]
fn cp4_copy_data_wide_register_is_refused_for_every_source() {
    let (src, mem) = (BASE + 0x9_0000, BASE + 0x9_1000);
    for s in 0u32..16 {
        let mut rig = Rig::new();
        rig.host.put(src, &[0x77, 0x88]);
        rig.run(&pkt(op::SET_SH_REG, &[(REG - 0xB000) / 4, 0x1111]));
        let before = rig.reader.regs.by_addr(REG);
        rig.run(&pkt(op::COPY_DATA, &[s | (1 << 16), (src as u32), (src >> 32) as u32, REG, 0]));
        assert_eq!(rig.named(), vec![(name::COPY_DATA_WIDE_REGISTER.to_string(), 1)], "src {s}");
        assert_eq!(rig.reader.regs.by_addr(REG), before, "src {s}: nothing is written");
        assert_eq!(rig.host.get(mem), 0, "src {s}");
        assert_eq!(rig.reader.counts.copy_data, 1, "src {s}: the packet is counted");
    }
}

/// Must change nothing: the 32-bit register form writes the low dword as before; the 64-bit form to every other destination is not this refusal
/// (memory destinations still write both dwords, the others keep their own names).
#[test]
fn cp4_copy_data_other_forms_are_unchanged() {
    let (src, dst) = (BASE + 0x9_0000, BASE + 0x9_1000);
    // 32 bits to a register: written.
    let mut rig = Rig::new();
    rig.run(&pkt(op::COPY_DATA, &[5, 0x1234, 0, REG, 0]));
    assert!(rig.named().is_empty(), "{:?}", rig.named());
    assert_eq!(rig.reader.regs.by_addr(REG), 0x1234);
    // 64 bits to every destination select but 0.
    for d in 1u32..16 {
        let mut rig = Rig::new();
        rig.host.put(src, &[0x77, 0x88]);
        rig.run(&pkt(op::COPY_DATA, &[1 | (d << 8) | (1 << 16), src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32]));
        assert_eq!(rig.reader.skips.count(name::COPY_DATA_WIDE_REGISTER), 0, "dst {d}");
        if matches!(d, 1 | 2 | 5) {
            assert!(rig.named().is_empty(), "dst {d}: {:?}", rig.named());
            assert_eq!((rig.host.get(dst), rig.host.get(dst + 4)), (0x77, 0x88), "dst {d}: both dwords");
        } else {
            assert_eq!(rig.named(), vec![(format!("copy_data_dst_{d}"), 1)], "dst {d}");
        }
    }
}

/// The FLIP mode word (a(2)): one census note per distinct value (every value, including 0 and the largest), no refusal, the flip as before.
#[test]
fn cp4_flip_mode_is_noted_once_per_distinct_value_and_refuses_nothing() {
    let mut rig = Rig::new();
    let modes = [0u32, 1, 2, 3, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF];
    for m in modes {
        rig.run(&private(pop::FLIP, &[1, 0, m, 0, 0]));
    }
    // Every value again, and one value three times: no new note.
    for m in modes.iter().chain(&[2, 2, 2]) {
        rig.run(&private(pop::FLIP, &[1, 0, *m, 0, 0]));
    }
    let mut got = rig.reader.skips.notes_of(name::FLIP_MODE_UNREAD);
    got.sort_unstable();
    assert_eq!(got, modes.to_vec());
    assert!(rig.reader.skips.is_empty(), "a census note is no refusal: {:?}", rig.named());
    assert_eq!(rig.reader.counts.flips, 2 * modes.len() as u64 + 3);
    assert_eq!(rig.host.flips.load(Ordering::Relaxed), 2 * modes.len() as u64 + 3, "every flip reaches the port as before");
}

/// Must change nothing: a stream with no FLIP makes no note, and a window row without notes is the same as before; with notes the rows gain
/// `NFRAME NOTE` lines and the WINDOW skips total does not count them.
#[test]
fn cp4_flip_mode_notes_render_apart_from_the_skips() {
    let mut rig = Rig::new();
    rig.run(&pkt(op::NOP, &[0]));
    assert!(rig.reader.skips.notes_of(name::FLIP_MODE_UNREAD).is_empty());
    let mut skips = Skips::default();
    assert!(skips.note_once(name::FLIP_MODE_UNREAD, 7));
    assert!(!skips.note_once(name::FLIP_MODE_UNREAD, 7));
    assert!(skips.note_once(name::FLIP_MODE_UNREAD, 9));
    // since(): only the notes first made after the base.
    let mut later = skips.clone();
    later.note_once(name::FLIP_MODE_UNREAD, 11);
    let delta = later.since(&skips);
    assert_eq!(delta.notes_of(name::FLIP_MODE_UNREAD), vec![11]);
    let end = |skips: Skips| WindowEnd {
        label: "A".into(),
        epoch: 1,
        intervals: 8,
        flips: 1,
        queues: vec![QueueWindow { queue: "gfx".into(), counts: Default::default(), skips, cs: Default::default() }],
        stops: vec![],
    };
    let plain = render_rows(&end(Skips::default()));
    assert_eq!(plain.len(), 2, "{plain:?}");
    let rows = render_rows(&end(skips));
    assert_eq!(rows.len(), 4, "{rows:?}");
    assert_eq!(rows[1], "NFRAME NOTE name=flip_mode_unread:7");
    assert_eq!(rows[2], "NFRAME NOTE name=flip_mode_unread:9");
    assert!(rows[3].starts_with("NFRAME WINDOW flips=1 unknown_ops=0 skips=0 "), "{}", rows[3]);
}
