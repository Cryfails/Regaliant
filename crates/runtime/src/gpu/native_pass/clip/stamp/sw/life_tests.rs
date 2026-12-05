//! The getter for C2-W's LifeSource (`life.rs`): what the title side says about a construction without any record.
//! Every test runs with the fixture fully off and no record at submit, as production does: the fold refuses at
//! prepare, and the getter must answer from the construction's own state.

use super::*;
use crate::gpu::native_pass::direct::span::consumed::Storage;
use super::life::{TitleConstruction, claim, seal_children, title_child, title_construction};
use crate::hle::libs::agc::pm4_hdr;
use ue::serial::GameCall;

const E: u64 = 47;
const GFX: u32 = crate::gpu::GFX;
const PRODUCER: u64 = 7;
const CLIP: u32 = 0x0400_0000;
const DRAW: [u32; 3] = [pm4_hdr(op::DRAW_INDEX_AUTO, 2, false), 3, 2];

fn put32(at: u64, value: u32) { unsafe { (at as *mut u32).write_unaligned(value) } }
fn put64(at: u64, value: u64) { unsafe { (at as *mut u64).write_unaligned(value) } }
fn get32(at: u64) -> u32 { unsafe { (at as *const u32).read_unaligned() } }

struct Rig {
    base: u64,
    tables: Cell<u64>,
    /// The words of the submit calls, one array per call.
    calls: Cell<u64>,
}

/// A guest granule, armed, with the fixture off and the occurrence seams off: the production prepare.
fn rig(test: impl FnOnce(&Rig)) {
    crate::mem::np12_unarmed_fixture(|base, _| {
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, 0x10000); }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_test_seeds(&[]);
                legacy_fixture(false);
                fixture::occurrence(false);
                ue::submit::edge_seam(false);
                ue::serial::seam_producer(None);
                title_job(None);
                READY.store(true, Relaxed);
                LOST.store(false, Relaxed);
            }
        }
        let _reset = Reset;
        legacy_fixture(false);
        fixture::occurrence(false);
        ue::submit::edge_seam(false);
        title_job(Some(PRODUCER));
        ue::serial::seam_producer(Some(Some(100)));
        set_test_seeds(&[]);
        let data = base + 0xc000;
        put64(data, base + 0xc100);
        put64(data + 8, base + 0xcf00);
        put64(data + 24, base + 0xc100);
        arm(E, true);
        reach::install_all_zero();
        test(&Rig { base, tables: Cell::new(base + 0xc100), calls: Cell::new(base + 0xd000) });
        reach::install(None);
        stop();
    });
}

struct Cb {
    cb: u64,
    begin: u64,
    end: u64,
    encoder: u64,
    id: u64,
}

struct Block {
    packet: u64,
    table: u64,
    n: u32,
}

impl Rig {
    fn cb(&self, k: u64) -> Cb {
        let cb = self.base + 0x1000 + k * 0x300;
        let begin = self.base + 0x4000 + k * 0x400;
        let end = begin + 0x400;
        let encoder = self.base + 0x8000 + k * 0x100;
        for (at, value) in [(cb, begin), (cb + 8, end), (cb + 16, begin), (cb + 24, end), (cb + 0x200, self.base + 0xc000), (encoder, cb)] {
            put64(at, value);
        }
        construct(E, cb, begin, end);
        let table = TABLE.get().unwrap();
        let id = table.slots[table.probe(cb).unwrap()].generation.load(Relaxed);
        Cb { cb, begin, end, encoder, id }
    }

    /// The call the title made for these entries: the array form of `sceAgcDriverSubmitMultiDcbs`.
    fn call(&self, buffers: &[(u64, u32)]) -> GameCall {
        let at = self.calls.get();
        self.calls.set(at + 0x100);
        let (addrs, sizes) = (at, at + 0x80);
        for (i, &(base, words)) in buffers.iter().enumerate() {
            put64(addrs + 8 * i as u64, base);
            put32(sizes + 4 * i as u64, words);
        }
        GameCall::Array { addrs, sizes, count: buffers.len() as u32 }
    }

    /// `prepare` as the submit owner calls it, for the whole accepted span of each command buffer.
    fn prepare(&self, cbs: &[&Cb]) -> Prepared {
        let buffers: Vec<(u64, u32)> = cbs.iter().map(|cb| cb.entry()).collect();
        prepare_call(GFX, &buffers, self.call(&buffers))
    }
}

impl Cb {
    fn cursor(&self) -> u64 { u64::from(get32(self.cb + 16)) | u64::from(get32(self.cb + 20)) << 32 }
    fn entry(&self) -> (u64, u32) { (self.begin, ((self.cursor() - self.begin) / 4) as u32) }

    fn raw(&self, words: &[u32]) -> u64 {
        let at = self.cursor();
        for (i, &word) in words.iter().enumerate() { put32(at + i as u64 * 4, word); }
        put64(self.cb + 16, at + words.len() as u64 * 4);
        at
    }

    /// A packet the title wrote through an HLE function: written and emitted.
    fn hle(&self, words: &[u32]) -> u64 {
        let pin = begin_emit(E, self.cb);
        let at = self.raw(words);
        finish_emit(pin, E, self.cb, at, words);
        at
    }

    fn draw(&self) -> u64 { self.hle(&DRAW) }

    fn block(&self, rig: &Rig) -> Block {
        let table = rig.tables.get();
        rig.tables.set(table + 0x80);
        let packet = self.hle(&[pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), table as u32, (table >> 32) as u32, 0]);
        put64(self.cb + 0x218, packet);
        put64(self.cb + 0x220, table);
        Block { packet, table, n: 0 }
    }

    /// The title appends a pair: the helper stores the pair and the count (the title's patch writer journals it), and
    /// the hook site is its return address, so a hooked pair fires the hook after both stores.
    fn pair(&self, block: &mut Block, register: u32, word: u32, hooked: bool) {
        put32(block.table + u64::from(block.n) * 8, register);
        put32(block.table + u64::from(block.n) * 8 + 4, word);
        put32(block.packet + 12, block.n + 1);
        patch_header(E, block.packet, PatchField::Count, [block.n + 1, 0]);
        if hooked {
            put32(self.encoder + 0xfc, word);
            put32(self.cb + 0x218 + 0x24, 16 - (block.n + 1));
            put32(self.cb + 0x218 + 0x34, 16);
            hook(E, crate::gpu::native_pass::clip::RESET, self.encoder);
        }
        block.n += 1;
    }

    /// The setup block of a pass: the six viewport pairs.
    fn open(&self, rig: &Rig) -> Block {
        let mut block = self.block(rig);
        for i in 0..6 { self.pair(&mut block, 0x10f + i, 20 + i, false); }
        block
    }

    fn jump(&self, child: &Cb) -> u64 {
        let words = ((child.cursor() - child.begin) / 4) as u32;
        self.hle(&[pm4_hdr(op::INDIRECT_BUFFER, 3, false), child.begin as u32, (child.begin >> 32) as u32, words | 1 << 23])
    }

    fn words(&self) -> u32 { self.entry().1 }
}

fn accepted(sequence: u64, entry: u32) -> dp::Accepted { dp::Accepted { epoch: E, queue: GFX, submission: sequence, entry } }

fn slot_of(cb: u64) -> &'static Slot {
    let table = TABLE.get().unwrap();
    &table.slots[table.probe(cb).unwrap()]
}

fn generation(cb: u64) -> Arc<Generation> { record(slot_of(cb), E).unwrap() }

fn budgeted<T>(call: impl FnOnce() -> T) -> T {
    let mut budget = Budget::new(E);
    with_budget(&mut budget, call)
}

fn row(name: &str) -> Option<u64> {
    let mut out = String::new();
    append_row(&mut out, E, 1);
    out.split_whitespace().find_map(|word| word.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
}

impl Cb {
    fn set(&self) -> u64 { self.hle(&[pm4_hdr(op::SET_CONTEXT_REG, 2, false), 0x204, CLIP]) }

    /// The words of a pass with a clip write and a draw. The production fold refuses them as `shared_writer` (no
    /// record, no lease): that is not an unmapped entry, so the epoch's writes stay known.
    fn fill(&self) { self.set(); self.draw(); }
}

/// A command buffer with a clip write and a draw, constructed, prepared and applied as `sequence`.
fn submitted(rig: &Rig, k: u64, sequence: u64) -> Cb {
    let cb = rig.cb(k);
    cb.fill();
    let prepared = rig.prepare(&[&cb]);
    apply_walks(sequence, &prepared, &|_| {});
    cb
}

fn root_of(cb: &Cb, sequence: u64) -> Result<TitleConstruction, StampRefusal> {
    title_construction(E, cb.cb, cb.begin, cb.end, accepted(sequence, 0))
}

/// A root a test hands to `title_child`: the child getter reads the root's mapping and generation only.
fn stand_in_root() -> TitleConstruction {
    TitleConstruction {
        stamp_generation: 1 << 40, bounds: 0..0, accepted: 0..0, first_use: accepted(1, 0),
        storage: Storage { allocation: 0, generation: 1 << 40, mapping: 3, version: 0 },
    }
}

#[test]
fn the_getter_reaches_root_and_child_with_the_fixture_off_and_no_record() {
    rig(|rig| {
        let root = rig.cb(0);
        let child = rig.cb(1);
        let mut block = child.open(rig);
        child.pair(&mut block, 0x204, CLIP, true);
        let child_draw = child.draw();
        let root_draw = root.draw();
        root.jump(&child);
        let prepared = rig.prepare(&[&root]);
        apply_walks(1, &prepared, &|_| {});
        // Production: there is no record at submit, so the fold refuses the entry. The getter must not read that.
        assert!(prepared.entries[0].outcome.is_err());
        assert!(!writes_unknown(E));
        let life = root_of(&root, 1).expect("the root");
        assert_eq!(life.stamp_generation, root.id);
        assert_eq!(life.bounds, root.begin..root.end);
        assert_eq!(life.accepted, root.begin..root.cursor());
        assert_eq!(life.first_use, accepted(1, 0));
        assert_eq!((life.storage.allocation, life.storage.generation), (root.begin, root.id));
        let kid = title_child(E, child.begin, child.words(), &life).expect("the child");
        assert_eq!((kid.cb, kid.stamp_generation, kid.bounds.clone()), (child.cb, child.id, child.begin..child.end));
        assert_eq!((kid.storage.allocation, kid.storage.generation, kid.storage.mapping),
            (child.begin, child.id, life.storage.mapping));
        // The title's own history of both constructions is whole: no sticky failure came from the missing record.
        for cb in [&root, &child] {
            let found = title_life(E, cb.cb, cb.id).expect("the title's life");
            assert_eq!((found.producer, found.history), (PRODUCER, Ok(())));
        }
        // The two receipts the record's builder asks of the title.
        let packet = |at: u64, len: usize| (at..at + 4 * len as u64).step_by(4).map(get32).collect::<Vec<u32>>();
        assert!(emit_receipt(E, root.cb, root.id, root_draw, &packet(root_draw, 3)).is_ok());
        assert!(emit_receipt(E, child.cb, child.id, child_draw, &packet(child_draw, 3)).is_ok());
        assert!(setter_receipt(E, child.cb, child.id, block.packet, 6).is_ok());
    });
}

#[test]
fn a_loser_that_applies_first_refuses_the_winner_and_itself() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.fill();
        // Two threads prepare one buffer: the CAS winner is the first, but the queue takes the loser first.
        let winner = rig.prepare(&[&cb]);
        let loser = rig.prepare(&[&cb]);
        assert_eq!(loser.entries[0].outcome.as_ref().err(), Some(&StampRefusal::Resubmitted));
        apply_walks(1, &loser, &|_| {});
        apply_walks(2, &winner, &|_| {});
        assert_eq!(root_of(&cb, 2).err(), Some(StampRefusal::Resubmitted));
        assert_eq!(root_of(&cb, 1).err(), Some(StampRefusal::Resubmitted));
    });
}

#[test]
fn the_winner_that_applies_first_is_the_first_use() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.fill();
        let winner = rig.prepare(&[&cb]);
        let loser = rig.prepare(&[&cb]);
        apply_walks(1, &winner, &|_| {});
        apply_walks(2, &loser, &|_| {});
        assert!(root_of(&cb, 1).is_ok());
        // The later use of the same words is another submission: refused, whoever asks for it.
        assert_eq!(root_of(&cb, 2).err(), Some(StampRefusal::Resubmitted));
    });
}

#[test]
fn a_reconstruct_between_prepare_and_apply_does_not_move_the_old_claim() {
    rig(|rig| {
        let first = rig.cb(0);
        first.fill();
        let one = rig.prepare(&[&first]);
        // The title rebuilds the buffer (the same base, size and place in its array) before the queue applies `one`.
        let second = rig.cb(0);
        assert_ne!(first.id, second.id);
        second.fill();
        let two = rig.prepare(&[&second]);
        apply_walks(1, &one, &|_| {});
        apply_walks(2, &two, &|_| {});
        assert!(root_of(&second, 2).is_ok(), "the new generation's first use is its own submission");
        assert_eq!(root_of(&second, 1).err(), Some(StampRefusal::Resubmitted));
    });
}

#[test]
fn a_reset_between_the_load_and_the_claim_gives_the_new_generation_nothing() {
    rig(|rig| {
        let first = rig.cb(0);
        first.draw();
        let span = first.begin..first.cursor();
        let second = rig.cb(0);
        // The claim of the generation prepare loaded before the reset: the slot now holds another one.
        assert!(claim(slot_of(first.cb), E, first.id, span.clone(), true).is_none());
        assert!(claim(slot_of(second.cb), E, second.id, span, true).is_some());
        // With no claim nothing is first used: the new generation has no accepted entry.
        assert_eq!(root_of(&second, 1).err(), Some(StampRefusal::UnmappedEntry));
    });
}

#[test]
fn a_graphics_entry_that_starts_mid_construction_is_a_first_use_that_did_not_win() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.draw();
        cb.draw();
        let (begin, words) = cb.entry();
        // The queue runs the tail of the buffer first (its base is no construction's base), then the whole buffer.
        let tail = prepare_call(GFX, &[(begin + 12, words - 3)], rig.call(&[(begin + 12, words - 3)]));
        let whole = rig.prepare(&[&cb]);
        apply_walks(1, &tail, &|_| {});
        apply_walks(2, &whole, &|_| {});
        assert_eq!(root_of(&cb, 2).err(), Some(StampRefusal::Resubmitted));
        assert_eq!(root_of(&cb, 1).err(), Some(StampRefusal::Resubmitted));
    });
}

#[test]
fn a_compute_entry_over_the_buffer_is_a_first_use_that_did_not_win() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.fill();
        let (begin, words) = cb.entry();
        let compute = prepare_call(0x20, &[(begin, words)], GameCall::None);
        let graphics = rig.prepare(&[&cb]);
        apply_walks(1, &compute, &|_| {});
        apply_walks(2, &graphics, &|_| {});
        assert_eq!(root_of(&cb, 2).err(), Some(StampRefusal::Resubmitted));
    });
}

#[test]
fn another_live_cb_over_the_root_words_refuses_shared_writer() {
    rig(|rig| {
        let cb = submitted(rig, 0, 1);
        assert!(root_of(&cb, 1).is_ok());
        // Ring memory: another command buffer object, never reset, over the same words with another begin.
        construct(E, rig.base + 0xe000, cb.begin + 8, cb.end + 8);
        assert_eq!(root_of(&cb, 1).err(), Some(StampRefusal::SharedWriter));
    });
}

#[test]
fn a_child_has_exactly_one_live_construction_over_its_span() {
    rig(|rig| {
        let child = rig.cb(1);
        child.draw();
        budgeted(|| generation(child.cb).seal(true)).unwrap();
        let root = stand_in_root();
        let words = child.words();
        assert!(title_child(E, child.begin, words, &root).is_ok());
        // None at all, or a target inside the buffer rather than at its begin.
        assert_eq!(title_child(E, child.begin + 4, words - 1, &root).err(), Some(StampRefusal::SharedWriter));
        assert_eq!(title_child(E, rig.base + 0xa000, 4, &root).err(), Some(StampRefusal::UnmappedEntry));
        // Another cb, live, over part of the span, with another begin: a later title write to it lands in these words.
        construct(E, rig.base + 0xe000, child.begin + 4, child.end + 4);
        assert_eq!(title_child(E, child.begin, words, &root).err(), Some(StampRefusal::SharedWriter));
    });
}

#[test]
fn an_overlap_on_a_later_page_than_the_target_is_found() {
    rig(|rig| {
        // A wide buffer over three pages; the child span runs into the second, where another cb lives.
        let (xcb, begin) = (rig.base + 0xe000, rig.base + 0x4000);
        construct(E, xcb, begin, begin + 0x30000);
        budgeted(|| generation(xcb).seal(true)).unwrap();
        let root = stand_in_root();
        assert!(title_child(E, begin, 0x4000, &root).is_ok());
        construct(E, rig.base + 0xe400, begin + 0x14000, begin + 0x15000);
        assert_eq!(title_child(E, begin, 0x6000, &root).err(), Some(StampRefusal::SharedWriter));
        // Within the first page only the second cb is not in the span.
        assert!(title_child(E, begin, 0x4000, &root).is_ok());
    });
}

#[test]
fn a_busy_candidate_refuses_writes_unknown_and_is_never_skipped() {
    rig(|rig| {
        let child = rig.cb(1);
        child.draw();
        budgeted(|| generation(child.cb).seal(true)).unwrap();
        let other = rig.base + 0xe000;
        construct(E, other, child.begin + 4, child.end + 4);
        // Not the container and not overlapping the span: a busy slot of the same page is still a candidate.
        let held = slot_of(other).sw.lock();
        assert!(!writes_unknown(E));
        assert_eq!(title_child(E, child.begin, child.words(), &stand_in_root()).err(), Some(StampRefusal::WritesUnknown));
        assert!(writes_unknown(E));
        drop(held);
    });
}

#[test]
fn a_construction_the_page_index_cannot_hold_poisons_the_epoch() {
    rig(|rig| {
        assert!(!writes_unknown(E));
        // Too wide for the index.
        let wide = rig.base + 0xe000;
        construct(E, wide, rig.base + 0x4000, rig.base + 0x4000 + 300 * 0x10000);
        assert_eq!(generation(wide).failure.load(Acquire), StampRefusal::ReceiptOverflow as u32 + 1);
        assert!(writes_unknown(E), "an unindexed overlap would be invisible");
    });
    rig(|rig| {
        assert!(!writes_unknown(E));
        // A full bucket.
        let page = (rig.base + 0x4000) >> PAGE_SHIFT;
        for (i, cell) in bucket(page).iter().enumerate() { cell.store(cell_of(page, 1000 + i), Relaxed); }
        construct(E, rig.base + 0xe000, rig.base + 0x4000, rig.base + 0x4400);
        assert!(writes_unknown(E));
    });
}

#[test]
fn the_children_are_sealed_from_the_roots_words_two_levels_deep() {
    rig(|rig| {
        let (root, mid, leaf) = (rig.cb(0), rig.cb(1), rig.cb(2));
        leaf.draw();
        mid.jump(&leaf);
        root.jump(&mid);
        let span = root.begin..root.cursor();
        let sealed = |cb: &Cb| generation(cb.cb).phase.load(Acquire) & SEALED != 0;
        assert!(!sealed(&mid) && !sealed(&leaf));
        budgeted(|| seal_children(&generation(root.cb), &span, MAP_GEN.load(Acquire))).expect("sealed");
        assert!(sealed(&mid) && sealed(&leaf));
        assert_eq!(row("sw_child_sealed"), Some(2));
        // The same words again: the seal is idempotent.
        budgeted(|| seal_children(&generation(root.cb), &span, MAP_GEN.load(Acquire))).expect("sealed again");
        assert_eq!(row("sw_child_sealed"), Some(2));
        // A title write after the seal conflicts.
        assert!(begin_emit(E, leaf.cb).is_none());
    });
}

#[test]
fn sealing_a_child_under_a_live_pin_poisons_the_epoch_and_is_counted() {
    rig(|rig| {
        let (root, child) = (rig.cb(0), rig.cb(1));
        child.draw();
        root.jump(&child);
        let span = root.begin..root.cursor();
        let pin = begin_emit(E, child.cb).expect("a title writer is live");
        assert_eq!(row("sw_child_seal_busy"), Some(0));
        let refused = budgeted(|| seal_children(&generation(root.cb), &span, MAP_GEN.load(Acquire)));
        assert!(refused.is_err());
        assert_eq!(row("sw_child_seal_busy"), Some(1));
        assert!(writes_unknown(E));
        drop(pin);
    });
}

#[test]
fn a_child_overlapped_by_another_cb_is_not_sealed_and_refuses_the_entry() {
    rig(|rig| {
        let (root, child) = (rig.cb(0), rig.cb(1));
        child.draw();
        root.jump(&child);
        let span = root.begin..root.cursor();
        construct(E, rig.base + 0xe000, child.begin + 4, child.end + 4);
        let refused = budgeted(|| seal_children(&generation(root.cb), &span, MAP_GEN.load(Acquire)));
        assert_eq!(refused, Err(StampRefusal::SharedWriter));
        assert_eq!(generation(child.cb).phase.load(Acquire) & SEALED, 0);
    });
}

#[test]
fn a_hook_pair_with_no_record_refuses_unmapped_entry_and_keeps_the_history() {
    rig(|rig| {
        let cb = rig.cb(0);
        let mut block = cb.open(rig);
        cb.pair(&mut block, 0x204, CLIP, true);
        let found = generation(cb.cb);
        let refused = {
            let journal = found.journal.lock();
            assert_eq!(journal.pairs.len(), 1);
            budgeted(|| check_pairs(&found, &journal, None))
        };
        assert_eq!(refused, Err(StampRefusal::UnmappedEntry));
        // The record's absence is no evidence about the hook: no sticky failure.
        assert_eq!(found.failure.load(Acquire), 0);
        assert_eq!(title_life(E, cb.cb, cb.id).map(|life| life.history), Ok(Ok(())));
    });
}

#[test]
fn the_getter_refuses_by_name() {
    rig(|rig| {
        // No accepted entry yet.
        let idle = rig.cb(0);
        idle.fill();
        assert_eq!(root_of(&idle, 1).err(), Some(StampRefusal::UnmappedEntry));
        // The bounds the caller read are not the construction's.
        let moved = submitted(rig, 1, 1);
        assert_eq!(title_construction(E, moved.cb, moved.begin, moved.end + 4, accepted(1, 0)).err(), Some(StampRefusal::Grown));
        assert!(root_of(&moved, 1).is_ok());
        assert_eq!(root_of(&moved, 2).err(), Some(StampRefusal::Resubmitted));
        // A grow retires the generation.
        invalidate(E, moved.cb);
        assert_eq!(root_of(&moved, 1).err(), Some(StampRefusal::Grown));
        // A failure keeps its own name.
        let failed = submitted(rig, 2, 2);
        generation(failed.cb).fail(StampRefusal::ReceiptOverflow);
        assert_eq!(root_of(&failed, 2).err(), Some(StampRefusal::ReceiptOverflow));
        // The slot's own failure.
        let slotted = submitted(rig, 3, 3);
        slot_of(slotted.cb).fail(StampRefusal::TableFull);
        assert_eq!(root_of(&slotted, 3).err(), Some(StampRefusal::TableFull));
        // The window has no image, or lost a hook.
        let ok = submitted(rig, 4, 4);
        READY.store(false, Relaxed);
        assert_eq!(root_of(&ok, 4).err(), Some(StampRefusal::Image));
        READY.store(true, Relaxed);
        LOST.store(true, Relaxed);
        assert_eq!(root_of(&ok, 4).err(), Some(StampRefusal::HookLost));
        LOST.store(false, Relaxed);
        assert!(root_of(&ok, 4).is_ok());
        // A title write after the seal conflicts (and the epoch's writes are then unknown: the conflict is named first).
        let late = submitted(rig, 5, 5);
        generation(late.cb).busy_or_late();
        assert_eq!(root_of(&late, 5).err(), Some(StampRefusal::SharedWriter));
        // Writes the fold could not prove: every construction refuses, after its own checks.
        assert!(writes_unknown(E));
        assert_eq!(root_of(&ok, 4).err(), Some(StampRefusal::WritesUnknown));
        assert_eq!(root_of(&ok, 9).err(), Some(StampRefusal::Resubmitted));
    });
}

#[test]
fn an_unsealed_child_refuses_writes_unknown() {
    rig(|rig| {
        let child = rig.cb(1);
        child.draw();
        assert_eq!(title_child(E, child.begin, child.words(), &stand_in_root()).err(), Some(StampRefusal::WritesUnknown));
    });
}

#[test]
fn a_reused_child_slot_gives_the_new_generation_not_the_sealed_one() {
    rig(|rig| {
        let first = rig.cb(1);
        first.draw();
        budgeted(|| generation(first.cb).seal(true)).unwrap();
        let root = stand_in_root();
        let words = first.words();
        assert!(title_child(E, first.begin, words, &root).is_ok());
        let second = rig.cb(1);
        second.draw();
        // The old seal is gone with the old generation: the new one is unsealed.
        assert_eq!(title_child(E, second.begin, words, &root).err(), Some(StampRefusal::WritesUnknown));
    });
}

#[test]
fn off_is_zero_work_and_every_getter_is_unapplied() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.draw();
        let (begin, words) = cb.entry();
        let call = rig.call(&[(begin, words)]);
        stop();
        WORK.set([0; 6]);
        ue::serial::reset_touched();
        let prepared = prepare_call(GFX, &[(begin, words)], call);
        apply_walks(1, &prepared, &|_| {});
        assert!(prepared.entries.is_empty());
        assert_eq!(root_of(&cb, 1).err(), Some(StampRefusal::Unapplied));
        assert_eq!(title_child(E, begin, words, &stand_in_root()).err(), Some(StampRefusal::Unapplied));
        assert_eq!(WORK.get(), [0; 6], "the getter or the claims did work with the stamp off");
        assert_eq!(ue::serial::touched(), 0);
    });
}

/// A root with a hooked pair (the title's helper stored it and the hook fired) and a draw: with no record the fold
/// refuses it as the missing history (`clip_stamp_unmapped_entry`, F1).
fn hooked_root(rig: &Rig, k: u64) -> Cb {
    let root = rig.cb(k);
    let mut block = root.open(rig);
    root.pair(&mut block, 0x204, CLIP, true);
    root.draw();
    root
}

#[test]
fn a_record_less_sealed_root_folds_its_known_writes_and_the_next_root_gets_its_getter() {
    rig(|rig| {
        let root = hooked_root(rig, 0);
        let first = rig.prepare(&[&root]);
        assert_eq!(first.entries[0].outcome.as_ref().err(), Some(&StampRefusal::UnmappedEntry));
        // Its words are the game's own and were all read: the writes are known (a draw, no memory write).
        assert!(matches!(&first.entries[0].shadow, Some(Shadow::Known(writes, true)) if writes.is_empty()));
        apply_walks(1, &first, &|_| {});
        assert!(!writes_unknown(E));
        assert!(!ue::report_epoch(E).unwrap().writes_poisoned());
        assert!(root_of(&root, 1).is_ok());
        // The next root, in the same epoch, is not refused for the first one.
        let second = submitted(rig, 1, 2);
        assert!(root_of(&second, 2).is_ok());
        assert!(root_of(&root, 1).is_ok());
    });
}

#[test]
fn a_record_less_root_whose_shadow_is_unknown_still_poisons_the_epoch() {
    rig(|rig| {
        let root = rig.cb(0);
        let mut block = root.open(rig);
        root.pair(&mut block, 0x204, CLIP, true);
        // A wait that writes a register or memory (operation 1): the writes of these words are not provable.
        root.hle(&[pm4_hdr(op::WAIT_REG_MEM, 6, false), 1 << 6, 0, 0, 0, 0, 0]);
        root.draw();
        let prepared = rig.prepare(&[&root]);
        assert_eq!(prepared.entries[0].outcome.as_ref().err(), Some(&StampRefusal::UnmappedEntry));
        assert!(matches!(prepared.entries[0].shadow, Some(Shadow::Unknown)));
        assert!(!writes_unknown(E));
        apply_walks(1, &prepared, &|_| {});
        assert!(writes_unknown(E));
        assert!(ue::report_epoch(E).unwrap().writes_poisoned());
        assert_eq!(root_of(&root, 1).err(), Some(StampRefusal::WritesUnknown));
    });
}

#[test]
fn a_record_less_entry_that_is_no_won_claim_keeps_the_poison() {
    rig(|rig| {
        // The words are the same, but the entry starts mid-construction (no claim of its own, never a won one).
        let root = hooked_root(rig, 0);
        let (begin, words) = root.entry();
        let tail = prepare_call(GFX, &[(begin + 4, words - 1)], rig.call(&[(begin + 4, words - 1)]));
        assert_eq!(tail.entries[0].outcome.as_ref().err(), Some(&StampRefusal::UnmappedEntry));
        assert!(matches!(tail.entries[0].shadow, Some(Shadow::Unknown)));
        apply_walks(1, &tail, &|_| {});
        assert!(writes_unknown(E));
    });
}

#[test]
fn a_compute_entry_over_crowded_words_marks_every_construction_it_ran() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.fill();
        // Ring memory: another live command buffer object over part of the same words with another begin.
        let other = rig.base + 0xe000;
        construct(E, other, cb.begin + 8, cb.end + 8);
        let (begin, words) = cb.entry();
        let compute = prepare_call(0x20, &[(begin, words)], GameCall::None);
        let graphics = rig.prepare(&[&cb]);
        apply_walks(1, &compute, &|_| {});
        apply_walks(2, &graphics, &|_| {});
        // The compute entry ran these words first, whatever sat over them: neither was first used by its winner.
        assert!(!writes_unknown(E));
        assert_eq!(generation(cb.cb).first.get().map(|first| (first.submission, first.won)), Some((1, false)));
        assert_eq!(generation(other).first.get().map(|first| (first.submission, first.won)), Some((1, false)));
        assert_eq!(root_of(&cb, 2).err(), Some(StampRefusal::Resubmitted));
    });
}

#[test]
fn a_compute_entry_over_words_it_cannot_map_poisons_the_epoch() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.fill();
        let other = rig.base + 0xe000;
        construct(E, other, cb.begin + 8, cb.end + 8);
        // A busy slot: its generation cannot be marked without waiting, so the epoch's writes are unknown.
        let held = slot_of(other).sw.lock();
        let (begin, words) = cb.entry();
        assert!(!writes_unknown(E));
        let compute = prepare_call(0x20, &[(begin, words)], GameCall::None);
        drop(held);
        assert!(writes_unknown(E));
        apply_walks(1, &compute, &|_| {});
    });
}

fn first_use(submission: u64) -> life::FirstUse {
    life::FirstUse {
        submission, entry: 0, queue: GFX, span: 0..4, won: true, step: None, tail: ue::serial::Tail::UNKNOWN, map_gen: 1,
    }
}

#[test]
fn the_first_use_is_published_by_one_compare_and_swap_and_never_waits() {
    let cell = life::FirstCell::new();
    assert!(cell.get().is_none());
    assert!(cell.set(first_use(1)));
    assert!(!cell.set(first_use(2)));
    assert_eq!(cell.get().map(|first| first.submission), Some(1));
    // Eight threads race to set it: exactly one wins, and every reader sees that one.
    let cell = std::sync::Arc::new(life::FirstCell::new());
    let wins: Vec<bool> = std::thread::scope(|scope| {
        let threads: Vec<_> = (1..=8u64).map(|n| {
            let cell = std::sync::Arc::clone(&cell);
            scope.spawn(move || cell.set(first_use(n)))
        }).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    assert_eq!(wins.iter().filter(|won| **won).count(), 1);
    assert!(cell.get().is_some_and(|first| (1..=8).contains(&first.submission)));
}
