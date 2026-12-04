use super::*;
use crate::hle::libs::agc::pm4_hdr;
use crate::hle::libs::agc_cmd as cmd;
use std::cell::Cell;

const E: u64 = 41;
const CLOSED: u32 = 0x0400_0000;
const GFX: u32 = crate::gpu::GFX;

fn put32(at: u64, value: u32) { unsafe { (at as *mut u32).write_unaligned(value) } }
fn put64(at: u64, value: u64) { unsafe { (at as *mut u64).write_unaligned(value) } }
fn get32(at: u64) -> u32 { unsafe { (at as *const u32).read_unaligned() } }

/// One guest granule: command buffer objects, their storage, encoders and one
/// shared data window the pair tables come from.
struct Rig {
    base: u64,
    tables: Cell<u64>,
}

fn rig(test: impl FnOnce(&Rig)) {
    crate::mem::np12_unarmed_fixture(|base, _| {
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, 0x10000); }
        let data = base + 0xc000;
        put64(data, base + 0xc100);
        put64(data + 8, base + 0xcf00);
        put64(data + 24, base + 0xc100);
        arm(E, true);
        test(&Rig { base, tables: Cell::new(base + 0xc100) });
        stop();
    });
}

struct Cb<'a> {
    rig: &'a Rig,
    cb: u64,
    begin: u64,
    encoder: u64,
}

struct Block {
    packet: u64,
    table: u64,
    n: u32,
}

impl Rig {
    fn cb(&self, k: u64) -> Cb<'_> {
        let cb = self.base + 0x1000 + k * 0x300;
        let begin = self.base + 0x4000 + k * 0x400;
        let end = begin + 0x400;
        let encoder = self.base + 0x8000 + k * 0x100;
        for (at, value) in [(cb, begin), (cb + 8, end), (cb + 16, begin), (cb + 24, end), (cb + 0x200, self.base + 0xc000), (encoder, cb)] {
            put64(at, value);
        }
        construct(E, cb, begin, end);
        Cb { rig: self, cb, begin, encoder }
    }
}

impl Cb<'_> {
    fn cursor(&self) -> u64 { u64::from(get32(self.cb + 16)) | u64::from(get32(self.cb + 20)) << 32 }

    fn raw(&self, words: &[u32]) -> u64 {
        let at = self.cursor();
        for (i, &word) in words.iter().enumerate() { put32(at + i as u64 * 4, word); }
        put64(self.cb + 16, at + words.len() as u64 * 4);
        at
    }

    fn draw(&self) -> u64 { self.raw(&[0xc003_2500, 0, 0, 0, 0]) }
    fn raw_set(&self, register: u32, value: u32) -> u64 { self.raw(&[pm4_hdr(cmd::op::SET_CONTEXT_REG, 2, false), register, value]) }
    fn clear(&self) -> u64 { unsafe { cmd::sceAgcDcbResetQueue(self.cb, 0, 0) } }
    fn op(&self, operation: u32) -> u64 { unsafe { cmd::ds_agc_dcb_context_state_op(self.cb, operation) } }
    fn set(&self, register: u32, value: u32) -> u64 {
        unsafe { cmd::sceAgcDcbSetCxRegisterDirect(self.cb, u64::from(register) | u64::from(value) << 32) }
    }

    fn block(&self) -> Block {
        let table = self.rig.tables.get();
        self.rig.tables.set(table + 0x80);
        let packet = unsafe { cmd::sceAgcDcbSetCxRegistersIndirect(self.cb, table, 0) };
        put64(self.cb + 0x218, packet);
        put64(self.cb + 0x220, table);
        Block { packet, table, n: 0 }
    }

    /// The title appends a pair and its hook fires with the cached word.
    fn pair_with(&self, block: &mut Block, register: u32, word: u32, cached: Option<u32>) {
        put32(block.table + u64::from(block.n) * 8, register);
        put32(block.table + u64::from(block.n) * 8 + 4, word);
        put32(block.packet + 12, block.n + 1);
        if let Some(cached) = cached {
            put32(self.encoder + 0xfc, cached);
            put32(self.cb + 0x218 + 0x24, 16 - (block.n + 1));
            put32(self.cb + 0x218 + 0x34, 16);
            hook(E, crate::gpu::native_pass::clip::RESET, self.encoder);
        }
        block.n += 1;
    }

    fn pair(&self, block: &mut Block, register: u32, word: u32) { self.pair_with(block, register, word, Some(word)); }

    /// A block holding one received clip word.
    fn clip_block(&self, word: u32) -> Block {
        let mut block = self.block();
        self.pair(&mut block, 0x204, word);
        block
    }

    fn entry(&self) -> (u64, u32) { (self.begin, ((self.cursor() - self.begin) / 4) as u32) }
}

fn fold(sequence: u64, entries: &[(u64, u32)]) -> Vec<Resolved> {
    apply_entries(sequence, &prepare(GFX, entries))
}

fn cell(resolved: &[Resolved], ordinal: usize, span: Range<u64>) -> StampCell {
    let cell = StampCell::default();
    cell.set(walk_stamp(&resolved[ordinal], &span));
    cell
}

fn whole(cb: &Cb<'_>, resolved: &[Resolved]) -> StampCell {
    cell(resolved, 0, cb.begin..cb.cursor())
}

#[test]
fn stamp_cached_word_differs() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let mut block = cb.block();
        // The title's cached word is 0x04000000 and the table holds 0 at pair 0.
        cb.pair_with(&mut block, 0x204, 0, Some(CLOSED));
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::CachedWordDiffers));
        // No value is expected, none is guessed from either word.
        assert_eq!(StampRefusal::CachedWordDiffers.name(), "clip_cached_word_differs");
    });
}

#[test]
fn stamp_push_pop_restores() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        assert_ne!(cb.op(1), 0);
        cb.set(0x204, 0);
        let x = cb.draw();
        cb.op(2);
        let y = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!((cell.at(x), cell.at(y)), (Ok(0), Ok(1)));
        // Push and clear in one operation: the cleared state never scores, the pop restores.
        let cb = rig.cb(1);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.op(3);
        let cleared = cb.draw();
        cb.op(2);
        let restored = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!((cell.at(cleared), cell.at(restored)), (Err(StampRefusal::Default), Ok(1)));
    });
}

#[test]
fn stamp_pop_empty_refuses() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.op(2);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::PopEmpty));
    });
}

#[test]
fn stamp_clear_state_default_never_scored() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(cell.at(draw), Err(StampRefusal::Default));
        assert_eq!(StampRefusal::Default.name(), "clip_stamp_default");
        assert!(!cell.native_ok());
        // A buffer with no event of its own inherits the carried state.
        let cb = rig.cb(1);
        let draw = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::Default));
    });
}

#[test]
fn stamp_unseeded_before_the_first_clear() {
    rig(|rig| {
        let cb = rig.cb(0);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::Unseeded));
        assert_eq!(StampRefusal::Unseeded.name(), "clip_stamp_unseeded");
    });
}

#[test]
fn stamp_carry_follows_sequence_not_completion() {
    rig(|rig| {
        let (a, b, c) = (rig.cb(0), rig.cb(1), rig.cb(2));
        a.clear();
        let mut block = a.block();
        a.pair(&mut block, 0x204, CLOSED);
        let draw_a = a.draw();
        b.set(0x204, 0);
        let draw_b = b.draw();
        let draw_c = c.draw();
        let first = fold(1, &[a.entry()]);
        let second = fold(2, &[b.entry()]);
        let third = fold(3, &[c.entry()]);
        // Walks finish in reverse: the lookups run last to first.
        let (cell_c, cell_b, cell_a) = (whole(&c, &third), whole(&b, &second), whole(&a, &first));
        assert_eq!(cell_c.at(draw_c), Ok(0));
        assert_eq!(cell_b.at(draw_b), Ok(0));
        assert_eq!(cell_a.at(draw_a), Ok(1));
    });
}

#[test]
fn stamp_job_walk_inherits_after_clear_state() {
    rig(|rig| {
        let (first, job) = (rig.cb(0), rig.cb(1));
        first.clear();
        let block = first.clip_block(CLOSED);
        let draw_a = first.draw();
        let draw_b = job.draw();
        assert_ne!(block.packet, 0);
        let resolved = fold(1, &[first.entry(), job.entry()]);
        assert_eq!(whole(&first, &resolved).at(draw_a), Ok(1));
        let job_cell = cell(&resolved, 1, job.begin..job.cursor());
        assert_eq!(job_cell.at(draw_b), Ok(1), "the job's DCB has no event of its own and inherits");
    });
}

#[test]
fn stamp_pair_changed_between_accept_and_use() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.clip_block(CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(1), "an unchanged table passes the recheck");
        // The game rewrites a table after the stamp was taken and before the walk is used.
        let cb = rig.cb(1);
        cb.clear();
        let block = cb.clip_block(CLOSED);
        let draw = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        put32(block.table + 4, 0);
        assert_eq!(cell.at(draw), Err(StampRefusal::PairChangedAtUse));
        assert_eq!(StampRefusal::PairChangedAtUse.name(), "clip_pair_changed_at_use");
        assert!(!cell.native_ok());
    });
}

#[test]
fn stamp_conditional_region_refuses() {
    rig(|rig| {
        let cond = |cb: &Cb<'_>, skip: u32| cb.raw(&[pm4_hdr(cmd::op::COND_EXEC, 4, false), 0x1000, 0, 0, skip]);
        // A COND_EXEC over a clip write.
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        cond(&cb, 3);
        cb.raw_set(0x204, 0);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::Conditional));
        // The same condition over an unrelated register changes nothing.
        let cb = rig.cb(1);
        cb.clear();
        cb.set(0x204, CLOSED);
        cond(&cb, 3);
        cb.raw_set(0x205, 7);
        let draw = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(1));
        // A predicated 0x9F header.
        let cb = rig.cb(2);
        cb.clear();
        let block = cb.clip_block(CLOSED);
        put32(block.packet, get32(block.packet) | 1);
        let draw = cb.draw();
        let resolved = fold(3, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::Predicated));
    });
}

#[test]
fn stamp_register_address_forms_refuse() {
    rig(|rig| {
        let forms: [(&str, &[u32]); 4] = [
            ("write_data", &[pm4_hdr(cmd::op::WRITE_DATA, 4, false), 0, 0xa204, 0, 0]),
            ("write_data_byte_address", &[pm4_hdr(cmd::op::WRITE_DATA, 4, false), 0, 0x28810, 0, 0]),
            ("copy_data", &[pm4_hdr(cmd::op::COPY_DATA, 5, false), 0, 0, 0, 0xa204, 0]),
            ("load_context_reg", &[pm4_hdr(cmd::op::LOAD_CONTEXT_REG, 4, false), 0, 0, 0x204, 1]),
        ];
        for (k, (form, words)) in forms.into_iter().enumerate() {
            let cb = rig.cb(k as u64);
            cb.clear();
            cb.set(0x204, CLOSED);
            cb.raw(words);
            let draw = cb.draw();
            let resolved = fold(k as u64 + 1, &[cb.entry()]);
            assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::RegisterWrite), "{form}");
        }
        // A memory destination is not a register write.
        let cb = rig.cb(4);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.raw(&[pm4_hdr(cmd::op::WRITE_DATA, 4, false), 5 << 8, 0x1000, 0, 0]);
        let draw = cb.draw();
        let resolved = fold(5, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(1));
    });
}

#[test]
fn stamp_raw_gap_walked_and_misaligned_refused() {
    rig(|rig| {
        // The title writes a clip register inline between two HLE packets.
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let before = cb.draw();
        cb.raw(&[0x8000_0000]);
        cb.raw_set(0x204, 0);
        cb.raw(&[0xffff_1000]);
        let after = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!((cell.at(before), cell.at(after)), (Ok(1), Ok(0)));
        // A type-1 header cannot be walked: the whole entry is refused.
        let cb = rig.cb(1);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.raw(&[0x4000_0001]);
        let draw = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::GapMisaligned));
        // A raw packet that runs past its gap.
        let cb = rig.cb(2);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.raw(&[pm4_hdr(cmd::op::SET_CONTEXT_REG, 9, false), 0x204]);
        let draw = cb.draw();
        let resolved = fold(3, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::GapMisaligned));
    });
}

#[test]
fn stamp_unmapped_entry_and_sequence_gap() {
    rig(|rig| {
        // An entry no construction was seen for.
        let draw = rig.base + 0x4800;
        put32(draw, 0xc003_2500);
        let resolved = fold(1, &[(rig.base + 0x4800, 5)]);
        assert_eq!(cell(&resolved, 0, draw..draw + 20).at(draw), Err(StampRefusal::UnmappedEntry));
        // A skipped sequence loses the state, a clear makes it known again.
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let known = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(known), Ok(1));
        let next = rig.cb(1);
        let inherited = next.draw();
        let resolved = fold(4, &[next.entry()]);
        assert_eq!(whole(&next, &resolved).at(inherited), Err(StampRefusal::SequenceGap));
        assert_eq!(StampRefusal::SequenceGap.name(), "clip_stamp_sequence_gap");
        // A grown buffer and a resubmission are named.
        let cb = rig.cb(2);
        cb.clear();
        cb.set(0x204, CLOSED);
        let draw = cb.draw();
        invalidate(E, cb.cb);
        let resolved = fold(5, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::Grown));
        let cb = rig.cb(3);
        cb.clear();
        let draw = cb.draw();
        let resolved = fold(6, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::Default));
        let resolved = fold(7, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::Resubmitted));
    });
}

#[test]
fn stamp_0x205_changes_nothing() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let mut block = cb.block();
        cb.pair(&mut block, 0x204, CLOSED);
        // The next register is neither a clip write nor a receipt.
        cb.pair_with(&mut block, 0x205, 0x1234_5678, None);
        cb.set(0x205, 0);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(1));
        assert_eq!(COUNT[MATCHED].load(Relaxed), 1);
    });
}

#[test]
fn stamp_off_touches_nothing() {
    rig(|rig| {
        stop();
        let words = |cb: &Cb<'_>| (0..80).map(|i| get32(cb.begin + i * 4)).collect::<Vec<_>>();
        let build = |cb: &Cb<'_>| {
            cb.clear();
            cb.set(0x204, CLOSED);
            let mut block = cb.block();
            cb.pair_with(&mut block, 0x204, CLOSED, Some(CLOSED));
            cb.op(1);
            cb.op(2);
            cb.draw();
            cb.cursor() - cb.begin
        };
        // Everything below runs with the fold off: nothing is kept and nothing is prepared.
        let off = rig.cb(0);
        let (off_bytes, off_words) = (build(&off), words(&off));
        assert_eq!((slots_in_use(), receipts_in_use()), (0, 0));
        assert_eq!(prepare(GFX, &[off.entry()]).entries.len(), 0);
        // Armed, the same calls write the same packets.
        arm(E, true);
        let on = rig.cb(1);
        let (on_bytes, on_words) = (build(&on), words(&on));
        assert!(slots_in_use() != 0 && receipts_in_use() != 0, "the control kept receipts");
        assert_eq!(on_bytes, off_bytes);
        let (on_words, off_words): (Vec<_>, Vec<_>) = (on_words, off_words);
        assert_eq!(on_words.len(), off_words.len());
        // Addresses inside the packets differ per buffer; the 0x9F table address is the only one.
        let differing = on_words.iter().zip(&off_words).filter(|(a, b)| a != b).count();
        assert!(differing <= 2, "{differing} words differ");
    });
}

#[test]
fn stamp_emit_hook_ns() {
    rig(|rig| {
        let cb = rig.cb(0);
        let draw = [0xc003_2500u32, 0, 0, 0, 0];
        const EMITS: u64 = 1_000_000;
        let run = |epoch: u64| {
            let start = std::time::Instant::now();
            let mut at = cb.begin;
            for _ in 0..EMITS {
                emit(std::hint::black_box(epoch), cb.cb, at, std::hint::black_box(&draw));
                at += 20;
            }
            start.elapsed().as_nanos() as f64 / EMITS as f64
        };
        let armed = run(E);
        stop();
        let off = run(0);
        println!("stamp_emit_hook_ns armed={armed:.1} off={off:.1}");
        assert!(armed < 1000.0, "an emit costs {armed} ns");
    });
}

fn block_words(table: u64, count: u32) -> [u32; 4] {
    [pm4_hdr(cmd::op::LOAD_CONTEXT_REG_INDEX, 3, false), table as u32, (table >> 32) as u32, count]
}

#[test]
fn indirect_block_checked_read() {
    use super::indirect::{BlockRefusal, read_block, recheck};
    rig(|rig| {
        let table = rig.base + 0xc400;
        let packet = rig.base + 0x4000;
        let span = rig.base + 0x4000..rig.base + 0x4400;
        let mut out = Vec::new();
        // A table page the memory table does not know.
        assert_eq!(read_block(packet, block_words(0x1000, 1), span.clone(), &mut out), Err(BlockRefusal::Unreadable));
        assert_eq!(read_block(packet, block_words(table, 4097), span.clone(), &mut out), Err(BlockRefusal::Count));
        assert_eq!(read_block(packet, block_words(rig.base + 0x4100, 2), span.clone(), &mut out), Err(BlockRefusal::TableInSpan));
        let mut bad = block_words(table, 1);
        bad[0] ^= 0x100;
        assert_eq!(read_block(packet, bad, span.clone(), &mut out), Err(BlockRefusal::Header));
        let mut predicated = block_words(table, 1);
        predicated[0] |= 1;
        assert_eq!(read_block(packet, predicated, span.clone(), &mut out), Err(BlockRefusal::Predicated));
        // A good block returns the exact pairs and a changed table fails the recheck.
        for (i, (register, word)) in [(0x204u32, CLOSED), (0x205, 7), (0x204, 0)].into_iter().enumerate() {
            put32(table + i as u64 * 8, register | 0xabcd_0000);
            put32(table + i as u64 * 8 + 4, word);
        }
        put32(packet, block_words(table, 3)[0]);
        put32(packet + 4, table as u32);
        put32(packet + 8, (table >> 32) as u32);
        put32(packet + 12, 3);
        out.clear();
        let block = read_block(packet, block_words(table, 3), span, &mut out).unwrap();
        assert_eq!(out, [(0x204, CLOSED), (0x205, 7), (0x204, 0)]);
        assert_eq!((block.packet, block.table, block.count), (packet, table, 3));
        assert_eq!(recheck(&block), Ok(()));
        put32(table + 4, 1);
        assert_eq!(recheck(&block), Err(BlockRefusal::Changed));
        put32(table + 4, CLOSED);
        assert_eq!(recheck(&block), Ok(()));
        put32(packet + 12, 2);
        assert_eq!(recheck(&block), Err(BlockRefusal::Changed), "the header is part of the hash");
        assert_eq!([BlockRefusal::Unreadable.code(), BlockRefusal::Changed.code()], [1, 7]);
    });
}

#[test]
fn indirect_unknown_register_refused_by_name() {
    use super::indirect::{BlockRefusal, census_block};
    rig(|rig| {
        let table = rig.base + 0xc400;
        let span = rig.base + 0x4000..rig.base + 0x4400;
        for (i, register) in [0x204u32, 0x28c].into_iter().enumerate() {
            put32(table + i as u64 * 8, register);
            put32(table + i as u64 * 8 + 4, 0);
        }
        let words = block_words(table, 2);
        let refused = census_block(rig.base + 0x4000, words, span.clone(), &[]);
        assert_eq!(refused, Err(BlockRefusal::Register(0x28c)));
        assert_eq!(refused.unwrap_err().name(), "register");
        assert_eq!(census_block(rig.base + 0x4000, words, span.clone(), &[0x28c]).map(|block| block.count), Ok(2));
        // The clip register alone is always allowed.
        assert_eq!(census_block(rig.base + 0x4000, block_words(table, 1), span, &[]).map(|block| block.count), Ok(1));
    });
}

#[test]
fn stamp_audit_counts_an_in_place_edit_the_receipts_miss() {
    rig(|rig| {
        arm_audit(true);
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let mut block = cb.block();
        cb.pair(&mut block, 0x204, CLOSED);
        cb.raw_set(0x204, CLOSED);
        cb.draw();
        fold(1, &[cb.entry()]);
        assert_eq!((COUNT[AUDIT_ENTRIES].load(Relaxed), COUNT[AUDIT_MISMATCH].load(Relaxed)), (1, 0), "walking every header agrees");
        // The title edits an HLE packet in place into a clip write: only the full walk sees it.
        let cb = rig.cb(1);
        cb.clear();
        let other = cb.set(0x300, 0);
        cb.draw();
        put32(other + 4, 0x204);
        fold(2, &[cb.entry()]);
        assert_eq!((COUNT[AUDIT_ENTRIES].load(Relaxed), COUNT[AUDIT_MISMATCH].load(Relaxed)), (2, 1));
        let mut out = String::new();
        render(&mut out, "K2", Some(6), E, 1);
        assert!(out.contains(" clip_audit_mismatch=1 ") && out.contains(" audit_entries=2 "), "{out}");
    });
}

#[test]
fn stamp_second_writer_thread_and_receipt_overflow_refuse() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let (cb_addr, at) = (cb.cb, cb.cursor());
        // Another thread writes into the same buffer.
        std::thread::spawn(move || emit(E, cb_addr, at, &[0xc003_2500, 0, 0, 0, 0])).join().unwrap();
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::SharedWriter));
        let cb = rig.cb(1);
        cb.clear();
        // One more receipt than the cap.
        for i in 0..=RECEIPTS as u64 {
            emit(E, cb.cb, cb.begin + 0x100 + i * 8, &[pm4_hdr(cmd::op::CLEAR_STATE, 1, false), 0]);
        }
        let draw = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::ReceiptOverflow));
    });
}
