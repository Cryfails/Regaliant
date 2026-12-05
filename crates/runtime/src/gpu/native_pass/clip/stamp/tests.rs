use super::*;
use super::reach::{self, DrawKey, DrawWrites, WritableBinding};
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
        struct Seeds;
        impl Drop for Seeds { fn drop(&mut self) { set_test_seeds(&[]); } }
        let _seeds = Seeds;
        struct Legacy;
        impl Drop for Legacy { fn drop(&mut self) { sw::legacy_fixture(false); } }
        let _legacy = Legacy;
        sw::legacy_fixture(true);
        set_test_seeds(&[]);
        let data = base + 0xc000;
        put64(data, base + 0xc100);
        put64(data + 8, base + 0xcf00);
        put64(data + 24, base + 0xc100);
        arm(E, true);
        // The write facts a later P3a fills: here every draw is proven to write nothing, unless a test installs another.
        reach::install_all_zero();
        test(&Rig { base, tables: Cell::new(base + 0xc100) });
        reach::install(None);
        set_test_seeds(&[]);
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

    /// A packet the title wrote through an HLE function: written and emitted.
    fn hle(&self, words: &[u32]) -> u64 {
        let pin = begin_emit(E, self.cb);
        let at = self.raw(words);
        finish_emit(pin, E, self.cb, at, words);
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
        if let Some(cached) = cached {
            put32(self.encoder + 0xfc, cached);
            put32(self.cb + 0x218 + 0x24, 16 - (block.n + 1));
            put32(self.cb + 0x218 + 0x34, 16);
            hook(E, crate::gpu::native_pass::clip::RESET, self.encoder);
        }
        put32(block.table + u64::from(block.n) * 8, register);
        put32(block.table + u64::from(block.n) * 8 + 4, word);
        put32(block.packet + 12, block.n + 1);
        if sw::fixture::active() { sw::fixture::finish_hook(); }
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

impl StampCell {
    fn at_counted(&self, draw: u64, worker: bool, past: impl Into<Past>) -> Result<u8, StampRefusal> {
        self.at_member_counted(draw, worker, past.into(), || (false, None))
    }
}

/// One field of the CLIP_STAMP rows.
fn row(name: &str) -> Option<u64> {
    let mut out = String::new();
    render(&mut out, "K2", Some(6), E, 1);
    out.split_whitespace().find_map(|word| word.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
}

#[test]
fn counter_7b28_shared_writer() {
    rig(|rig| {
        let emit_cb = rig.cb(0);
        let hook_cb = rig.cb(1);
        emit_cb.clear();
        hook_cb.clear();
        let (cb, cursor, encoder) = (emit_cb.cb, emit_cb.cursor(), hook_cb.encoder);
        std::thread::scope(|scope| {
            std::thread::Builder::new().name("gpu-submit".into()).spawn_scoped(scope, || {
                sw::legacy_fixture(true);
                emit(E, cb, cursor, &[0xc003_2500, 0, 0, 0, 0]);
            }).unwrap().join().unwrap();
            std::thread::Builder::new().name("gpu-gfx-par0".into()).spawn_scoped(scope, || {
                sw::legacy_fixture(true);
                hook(E, crate::gpu::native_pass::clip::RESET, encoder);
            }).unwrap().join().unwrap();
        });
        let prepared = prepare(GFX, &[emit_cb.entry(), hook_cb.entry()]);
        assert!(prepared.entries.iter().all(|entry| matches!(entry.outcome, Err(StampRefusal::SharedWriter))));
        let mut out = String::new();
        render(&mut out, "K2", Some(6), E, 1);
        let row = out.lines().find(|line| line.starts_with("NPASS CLIP_STAMP ")).unwrap();
        for bucket in ["shared_writer_emit_submit_draw_index_indirect=1",
            "shared_writer_title_clip_hook_parallel_worker_none=1"]
        {
            assert!(row.split_whitespace().any(|field| field == bucket), "missing {bucket}\n{out}");
        }
    });
}

#[test]
fn counter_7b28_unmapped_entry() {
    rig(|rig| {
        let zero_generation = rig.cb(0);
        let table = TABLE.get().unwrap();
        table.slots[table.probe(zero_generation.cb).unwrap()].generation.store(0, Relaxed);
        let duplicate = rig.cb(1);
        construct(E, rig.base + 0x3900, duplicate.begin, duplicate.begin + 0x400);
        for (base, words) in [(rig.base, 0), (u64::MAX - 3, 1), (rig.base + 0x4f00, 1),
            (zero_generation.begin, 1), (duplicate.begin, 1)]
        {
            let result = prepare_entry(table, base, words, &mut Scratch::default());
            assert!(matches!(result.outcome, Err(StampRefusal::UnmappedEntry)));
        }
        for name in ["empty_span", "span_overflow", "no_live_slot", "zero_generation", "duplicate_base"] {
            assert_eq!(row(&format!("unmapped_{name}")), Some(1), "{name}");
        }
    });
}

#[test]
fn ue_regression_off_index_reservations() {
    rig(|rig| {
        let cb = rig.cb(0);
        let table = TABLE.get().unwrap();
        let slot = table.probe(cb.cb).unwrap();
        let before = table.by_base.iter().filter(|row| row[0].load(Relaxed) != 0).count();
        stop();
        let _ = table.index_base(cb.begin + 4, slot);
        let after = table.by_base.iter().filter(|row| row[0].load(Relaxed) != 0).count();
        assert_eq!(after, before, "off-state index reservation");
    });
}

#[test]
fn counter_7b28_reach_stages() {
    rig(|rig| {
        all_complete();
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let mut no_stream = walk_stamp(&resolved[0], &(cb.begin..cb.cursor()), reach::pin());
        no_stream.stream = None;
        let cell = StampCell::default();
        cell.set(no_stream);
        assert_eq!(cell.at_counted(draw, false, false), Err(StampRefusal::ShaderWriteUnknown));
        assert_eq!(whole(&cb, &resolved).at_counted(draw, false, false), Ok(1));
        assert_eq!(whole(&cb, &resolved).at_counted(draw, false, true), Err(StampRefusal::PastWait));
        assert_eq!(row("walk_reach_lookups"), Some(2));
        assert_eq!(row("shader_write_check_lookups"), Some(1));
    });
}

fn fold(sequence: u64, entries: &[(u64, u32)]) -> Vec<Resolved> {
    apply_entries(sequence, &prepare(GFX, entries))
}

fn cell(resolved: &[Resolved], ordinal: usize, span: Range<u64>) -> StampCell {
    let cell = StampCell::default();
    cell.set(walk_stamp(&resolved[ordinal], &span, reach::pin()));
    cell
}

fn whole(cb: &Cb<'_>, resolved: &[Resolved]) -> StampCell {
    cell(resolved, 0, cb.begin..cb.cursor())
}

// No title-producer, append-completion, or execution-stability witness is supplied here.
#[test]
fn sw_red_unattributed_equal_store() {
    rig(|rig| {
        sw::legacy_fixture(false);
        let cb = rig.cb(0);
        let packet = cb.set(0x204, CLOSED);
        put32(packet + 8, CLOSED);
        let draw = cb.draw();
        let cell = whole(&cb, &fold(1, &[cb.entry()]));
        assert_eq!(cell.at(draw), Err(StampRefusal::SharedWriter));
    });
    rig(|rig| {
        sw::legacy_fixture(false);
        sw::fixture::with(|version| {
            let cb = rig.cb(0);
            let packet = cb.set(0x204, CLOSED);
            put32(packet + 8, CLOSED);
            version.fetch_add(1, Release);
            let draw = cb.draw();
            assert_eq!(whole(&cb, &fold(1, &[cb.entry()])).at(draw), Err(StampRefusal::SharedWriter));
        });
    });
}

#[test]
fn sw_red_unwitnessed_child() {
    rig(|rig| {
        sw::legacy_fixture(false);
        let cb = rig.cb(0);
        let child = rig.cb(1);
        child.raw_set(0x204, CLOSED);
        cb.hle(&jump(child.begin, words_of(&child), false));
        let draw = cb.draw();
        assert_eq!(whole(&cb, &fold(1, &[cb.entry()])).at(draw), Err(StampRefusal::SharedWriter));
    });
}

#[test]
fn sw_red_unwitnessed_hook_completion() {
    rig(|rig| {
        sw::legacy_fixture(false);
        let cb = rig.cb(0);
        cb.clip_block(CLOSED);
        let draw = cb.draw();
        assert_eq!(whole(&cb, &fold(1, &[cb.entry()])).at(draw), Err(StampRefusal::SharedWriter));
    });
}

#[test]
fn sw_red_reused_generation() {
    rig(|rig| {
        sw::legacy_fixture(false);
        sw::fixture::with(|_| {
            let cb = rig.cb(0);
            cb.set(0x204, CLOSED);
            let draw = cb.draw();
            let cell = whole(&cb, &fold(1, &[cb.entry()]));
            assert_eq!(cell.at(draw), Ok(1));
            construct(E, cb.cb, cb.begin, cb.begin + 0x400);
            assert_eq!(cell.at_counted(draw, false, false), Err(StampRefusal::Grown));
            assert_eq!(cell.credit_at(draw), Err(StampRefusal::Grown));
        });
    });
}

#[test]
fn sw_red_unwitnessed_predecessor() {
    rig(|rig| {
        sw::legacy_fixture(false);
        let cb = rig.cb(0);
        let next = rig.cb(1);
        cb.set(0x204, CLOSED);
        cb.draw();
        let draw = next.draw();
        fold(1, &[cb.entry()]);
        assert_eq!(whole(&next, &fold(2, &[next.entry()])).at(draw), Err(StampRefusal::UnmappedEntry));
    });
}

#[test]
fn sw_red_stamp_off_lifecycle_work() {
    rig(|rig| {
        sw::legacy_fixture(false);
        let cb = rig.cb(0);
        stop();
        sw::WORK.set([0; 6]);
        let counts = COUNT.each_ref().map(|count| count.load(Relaxed));
        let slots = slots_in_use();
        construct(0, rig.base + 0x1000, rig.base + 0x4000, rig.base + 0x4400);
        invalidate(0, cb.cb);
        hook(0, crate::gpu::native_pass::clip::RESET, cb.encoder);
        let set = cb.set(0x204, CLOSED);
        assert_eq!(get32(set + 8), CLOSED);
        let observed = cmd::stamp_test_emit_observed(cb.cb, &[0x8000_0000]);
        assert_eq!(get32(observed), 0x8000_0000);
        cb.hle(&jump(cb.begin, 3, false));
        let prepared = prepare(GFX, &[cb.entry()]);
        apply(1, &prepared, &Default::default());
        let _ = StampCell::default().at_counted(set, false, false);
        assert_eq!(sw::WORK.get(), [0; 6]);
        assert_eq!((COUNT.each_ref().map(|count| count.load(Relaxed)), slots_in_use()), (counts, slots));
        for observed in [false, true] {
            let emit = |cb: &Cb<'_>| {
                if observed {
                    cmd::stamp_test_emit_observed(cb.cb, &[pm4_hdr(cmd::op::SET_CONTEXT_REG, 2, false), 0x204, CLOSED])
                } else {
                    cb.set(0x204, CLOSED)
                }
            };
            cmd::STAMP_AFTER_ALLOC.set(Some(|| arm(E, true)));
            let address = emit(&cb);
            assert_eq!(get32(address + 8), CLOSED);
            assert_eq!(sw::WORK.get(), [0; 6], "emit started off before arm");
            stop();
        }
        arm(E, true);
        let armed = rig.cb(1);
        armed.set(0x204, CLOSED);
        let _ = prepare(GFX, &[armed.entry()]);
        assert!(sw::WORK.get().iter().all(|&count| count > 0));
    });
}

#[test]
fn sw_producers_match_packets_in_game_order() {
    rig(|rig| {
        sw::legacy_fixture(false);
        sw::fixture::with(|_| {
            let cb = rig.cb(0);
            let words = [pm4_hdr(cmd::op::SET_CONTEXT_REG, 2, false), 0x204, CLOSED,
                0x8000_0000, pm4_hdr(cmd::op::SET_CONTEXT_REG, 2, false), 0x204, 0];
            let first = begin_emit(E, cb.cb);
            let at = cb.raw(&words);
            sw::fixture::PRODUCER.set(2);
            let secondary = begin_emit(E, cb.cb);
            let disjoint = cb.raw(&[0x8000_0000]);
            finish_emit(secondary, E, cb.cb, disjoint, &[0x8000_0000]);
            finish_emit(first, E, cb.cb, at, &words);
            let draw = cb.draw();
            assert_eq!(whole(&cb, &fold(1, &[cb.entry()])).at(draw), Ok(0));
        });
    });
}

#[test]
fn sw_secondary_set_and_saved_state_ops_are_refused() {
    for (opcode, payload) in [
        (cmd::op::SET_CONTEXT_REG, vec![0x203, 0, CLOSED]),
        (cmd::op::SET_CONTEXT_REG, vec![0x204, CLOSED, 0]),
        (cmd::op::CLEAR_STATE, vec![0]),
        (cmd::op::NOP, vec![DS_MAGIC, pop::CONTEXT_STATE, 0]),
        (cmd::op::NOP, vec![DS_MAGIC, pop::CONTEXT_STATE, 1]),
        (cmd::op::NOP, vec![DS_MAGIC, pop::CONTEXT_STATE, 2]),
        (cmd::op::NOP, vec![DS_MAGIC, pop::CONTEXT_STATE, 3]),
    ] {
        rig(|rig| {
            sw::legacy_fixture(false);
            sw::fixture::with(|_| {
                let cb = rig.cb(0);
                cb.set(0x204, CLOSED);
                sw::fixture::PRODUCER.set(2);
                let mut words = vec![pm4_hdr(opcode, payload.len() as u32, false)];
                words.extend(payload);
                cb.hle(&words);
                sw::fixture::PRODUCER.set(1);
                cb.op(2);
                let draw = cb.draw();
                assert_eq!(whole(&cb, &fold(1, &[cb.entry()])).at(draw), Err(StampRefusal::SwSecondaryClipWrite));
                assert_eq!(row("sw_secondary_clip_write"), Some(1));
            });
        });
    }
}

#[test]
fn sw_duplicate_receipt_and_raw_set_refuse() {
    rig(|rig| {
        sw::legacy_fixture(false);
        sw::fixture::with(|_| {
            let duplicate = rig.cb(0);
            let words = [pm4_hdr(cmd::op::SET_CONTEXT_REG, 2, false), 0x204, CLOSED];
            let at = duplicate.hle(&words);
            emit(E, duplicate.cb, at, &words);
            let draw = duplicate.draw();
            assert_eq!(whole(&duplicate, &fold(1, &[duplicate.entry()])).at(draw), Err(StampRefusal::SharedWriter));
            let raw = rig.cb(1);
            raw.raw_set(0x204, CLOSED);
            let draw = raw.draw();
            assert_eq!(whole(&raw, &fold(2, &[raw.entry()])).at(draw), Err(StampRefusal::SharedWriter));
        });
    });
}

#[test]
fn sw_committed_pair_order_and_warm_lease() {
    rig(|rig| {
        sw::legacy_fixture(false);
        sw::fixture::with(|version| {
            let cb = rig.cb(0);
            let mut block = cb.block();
            cb.pair(&mut block, 0x204, 0);
            cb.pair(&mut block, 0x204, CLOSED);
            let draw = cb.draw();
            let cell = whole(&cb, &fold(1, &[cb.entry()]));
            assert_eq!(cell.at(draw), Ok(1));
            assert_eq!(cell.credit_at(draw), Ok(1));
            put32(block.table + 4, CLOSED);
            put32(block.table + 4, 0);
            version.fetch_or(1 << 63, Release);
            assert_eq!(cell.at_counted(draw, false, false), Err(StampRefusal::PairChangedAtUse));
            assert_eq!(cell.credit_at(draw), Err(StampRefusal::PairChangedAtUse));
            assert_eq!(row("sw_pair_unstable"), Some(1));
        });
    });
}

#[test]
fn sw_child_call_chain_and_pair_receipt() {
    for (chained, missing_pair) in [(false, false), (true, false), (false, true)] {
        rig(|rig| {
            sw::legacy_fixture(false);
            sw::fixture::with(|_| {
                let parent = rig.cb(0);
                let child = rig.cb(1);
                let grandchild = rig.cb(2);
                let mut block = grandchild.block();
                grandchild.pair_with(&mut block, 0x204, CLOSED, (!missing_pair).then_some(CLOSED));
                child.set(0x204, 0);
                child.hle(&jump(grandchild.begin, words_of(&grandchild), chained));
                child.set(0x204, 0);
                parent.hle(&jump(child.begin, words_of(&child), false));
                let draw = parent.draw();
                let expected = if missing_pair { Err(StampRefusal::PairUnreceipted) } else { Ok(u8::from(chained)) };
                assert_eq!(whole(&parent, &fold(1, &[parent.entry()])).at(draw), expected);
                assert_eq!(row("sw_child_sealed"), Some(2));
            });
        });
    }
}

#[test]
fn sw_seal_while_hook_is_open_and_late_writer_stick() {
    rig(|rig| {
        sw::legacy_fixture(false);
        sw::fixture::with(|_| {
            let cb = rig.cb(0);
            let block = cb.block();
            put32(cb.encoder + 0xfc, CLOSED);
            put32(cb.cb + 0x218 + 0x24, 15);
            put32(cb.cb + 0x218 + 0x34, 16);
            hook(E, crate::gpu::native_pass::clip::RESET, cb.encoder);
            put32(block.table, 0x204);
            put32(block.table + 4, CLOSED);
            let draw = cb.draw();
            let cell = whole(&cb, &fold(1, &[cb.entry()]));
            assert_eq!(cell.at(draw), Err(StampRefusal::SharedWriter));
            put32(block.packet + 12, 1);
            sw::fixture::finish_hook();
            assert!(begin_emit(E, cb.cb).is_none());
            assert_eq!(cell.at(draw), Err(StampRefusal::SharedWriter));
            assert_eq!(row("sw_writer_busy_or_late"), Some(1));
        });
    });
}

#[test]
fn sw_consumer_missing_lease_refuses_before_publication() {
    rig(|rig| {
        sw::legacy_fixture(false);
        sw::fixture::with(|_| {
            sw::fixture::CONSUME.set(false);
            let cb = rig.cb(0);
            cb.set(0x204, CLOSED);
            let draw = cb.draw();
            assert_eq!(whole(&cb, &fold(1, &[cb.entry()])).at(draw), Err(StampRefusal::StreamChanged));
            assert_eq!(row("sw_stream_unstable"), Some(1));
            let other = rig.cb(1);
            other.clip_block(CLOSED);
            let draw = other.draw();
            assert_eq!(whole(&other, &fold(2, &[other.entry()])).at(draw), Err(StampRefusal::PairChangedAtUse));
            assert_eq!(row("sw_pair_unstable"), Some(1));
        });
    });
}

#[test]
fn sw_submit_budget_and_ordered_contention() {
    rig(|rig| {
        sw::legacy_fixture(false);
        let mut budget = sw::Budget::new(E);
        assert_eq!(budget.charge(65_536), Ok(()));
        assert_eq!(budget.charge(1), Err(StampRefusal::SwSubmitBudget));
        assert_eq!(budget.charge(1), Err(StampRefusal::SwSubmitBudget));
        assert_eq!(row("sw_submit_budget"), Some(1));
        let table = TABLE.get().unwrap();
        let entries = vec![(rig.base, 0); 65_537];
        let (prefix, _, suffix) = sw::prepare_bounded(table, GFX, &entries, E);
        assert!(prefix.len() < entries.len());
        assert_eq!(suffix, Some(StampRefusal::SwSubmitBudget));
        let _held = FOLD.lock();
        assert!(matches!(sw::try_ordered_fold(E), Err(StampRefusal::WritesUnknown)));
        assert!(sw::writes_unknown(E));
    });
}

#[test]
fn sw_next_wall_only_counts_family_one_with_all_gates() {
    rig(|_| {
        let reason = StampRefusal::ShaderWriteUnknown;
        let name = "sw_next_wall_shader_write_unknown";
        for gates in [
            sw::GatePasses { sw: false, ue: true, pw: true },
            sw::GatePasses { sw: true, ue: false, pw: true },
            sw::GatePasses { sw: true, ue: true, pw: false },
        ] {
            count_draw(E, Err(reason), gates, || (false, Some(1)), || true);
        }
        let all = sw::GatePasses { sw: true, ue: true, pw: true };
        count_draw(E, Ok(1), all, || unreachable!(), || unreachable!());
        count_draw(E, Err(reason), all, || (false, Some(2)), || unreachable!());
        assert_eq!(row(name), None);
        count_draw(E, Err(reason), all, || (false, Some(1)), || true);
        count_draw(E, Err(reason), sw::GatePasses::default(), || (false, Some(1)), || true);
        assert_eq!(row(name), Some(1));
    });
}

#[test]
fn stamp_7b35_merge_reports_ue_and_pw_after_stop() {
    rig(|rig| {
        sw::legacy_fixture(false);
        let cb = rig.cb(0);
        cb.draw();
        let prepared = prepare(GFX, &[cb.entry()]);
        assert!(matches!(prepared.entries[0].outcome, Err(StampRefusal::UnmappedEntry)));
        apply(1, &prepared, &Default::default());
        // A record-less entry of a sealed construction: its writes were walked (a draw, none to memory), so neither
        // SW nor UE publishes them as unknown (7B.50b). The identity refusal is counted all the same.
        assert!(!sw::writes_unknown(E));
        pw::record_cause(E, || pw::Cause::Promise);
        stop();

        assert_eq!(row("ue_identity_ambiguous"), Some(1));
        assert_eq!(row("ue_snapshot_words"), Some(0));
        assert_eq!(row("ue_shadow_unknown"), Some(0));
        assert_eq!(row("pw_cause_promise"), Some(1));
        let mut out = String::new();
        render(&mut out, "K2", Some(6), E, 1);
        let line = out.lines().next().unwrap();
        assert_eq!(line.matches(" ue_identity_ambiguous=").count(), 1);
        assert!(line.find(" sw_submit_budget=") < line.find(" ue_identity_ambiguous="));
        assert!(line.find(" ue_bind_us=") < line.find(" pw_wait_linked="));
    });
}

#[test]
fn stamp_7b33_walk_keys_match_visit_draws() {
    rig(|rig| {
        let (entry, cb, target) = (rig.cb(0), rig.cb(1), rig.cb(2));
        entry.clear();
        let first = target.draw();
        let second = target.draw();
        cb.draw();
        let caller = cb.hle(&jump(target.begin, words_of(&target), false));
        let end = cb.draw();
        let resolved = fold(7, &[entry.entry(), cb.entry()]);
        let stamp = walk_stamp(&resolved[1], &(caller..end), None);
        let stream = stamp.stream.as_ref().unwrap();
        let mut keys = Vec::new();
        assert!(stream.region.visit_draws(end, &stream.site(), &mut |key| {
            if key.is_some_and(|key| key.depth != 0) { keys.push(key); }
            true
        }));
        let mut members = Vec::new();
        assert!(stamp.walk_draw_keys(&mut |member, key| { members.push((member, key)); true }));
        assert_eq!(members.len(), 2);
        assert_eq!(members, [(0, keys[0]), (1, keys[1])]);
        for (member, packet) in [first, second].into_iter().enumerate() {
            let key = members[member].1.unwrap();
            assert_eq!((key.sequence, key.entry, key.packet, key.ordinal), (7, 1, packet, member as u32));
            assert_eq!((key.depth, key.callers[0]), (1, caller));
        }
        let mut visits = 0;
        assert!(!stamp.walk_draw_keys(&mut |member, _| {
            assert_eq!(member, 0);
            visits += 1;
            false
        }));
        assert_eq!(visits, 1);
    });
}

#[test]
fn stamp_7b33_walk_keys_are_none_past_path() {
    let base = 0x1000;
    let region = |parts| Arc::new(Region::new(base, base + 128, Sums::new(base, base + 128), parts));
    let leaf = region(Parts { draws: vec![base, base + 20], ..Parts::default() });
    let root = (0..=reach::PATH).fold(leaf, |child, _| {
        region(Parts { children: vec![(base, child)], ..Parts::default() })
    });
    let resolved = Resolved {
        start: Val::Default, effects: Vec::new(), seen: Vec::new(),
        stream: Some(Arc::new(Stream::new(root, 1, None, 3, 0, None))),
    };
    let stamp = walk_stamp(&resolved, &(base..base + 128), None);
    let mut members = Vec::new();
    assert!(stamp.walk_draw_keys(&mut |member, key| { members.push((member, key)); true }));
    assert_eq!(members, [(0, None), (1, None)]);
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
        assert!(!cell.native_ok(Some(Ok(NATIVE_BITS))));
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
        assert!(!cell.native_ok(Some(Ok(NATIVE_BITS))));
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
        all_complete();
        // An entry no construction was seen for.
        let draw = rig.base + 0x4800;
        put32(draw, 0xc003_2500);
        let resolved = fold(1, &[(rig.base + 0x4800, 5)]);
        assert_eq!(cell(&resolved, 0, draw..draw + 20).at(draw), Err(StampRefusal::UnmappedEntry));
        // The refused entry's scan has no execution-content lease. Even a
        // later direct SET cannot establish a value past its unknown writes.
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let blocked = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(blocked), Err(StampRefusal::WritesUnknown));
        // Rearm to exercise sequence loss independently of that write refusal.
        arm(E, true);
        all_complete();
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
        // The call site of agc_cmd.rs `emit`: one relaxed load, and the stamp's emit only when armed.
        let run = || {
            let start = std::time::Instant::now();
            let mut at = cb.begin;
            for _ in 0..EMITS {
                let stamp = std::hint::black_box(epoch());
                if stamp != 0 { emit(stamp, cb.cb, at, std::hint::black_box(&draw)); }
                at += 20;
            }
            start.elapsed().as_nanos() as f64 / EMITS as f64
        };
        // The hash alone, as emit takes it over the same five words.
        let hash_only = {
            let start = std::time::Instant::now();
            let mut at = cb.begin;
            let mut sum = 0u64;
            for _ in 0..EMITS {
                sum = sum.wrapping_add(words_hash(std::hint::black_box(at), std::hint::black_box(&draw)));
                at += 20;
            }
            std::hint::black_box(sum);
            start.elapsed().as_nanos() as f64 / EMITS as f64
        };
        // Armed with the run hash, and off.
        let armed = run();
        assert!(receipts_in_use() != 0, "the armed emits kept a run");
        stop();
        let off = run();
        println!("stamp_emit_hook_ns armed_hash={armed:.1} off={off:.1} hash_only={hash_only:.1}             armed_minus_off={:.1} (dev profile opt-level 1, per 5-word emit)", armed - off);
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
            put32(table + i as u64 * 8, register);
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
fn stamp_audit_agrees_with_the_run_hash_on_an_in_place_edit() {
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
        // The title edits an HLE packet in place into a clip write: the run hash sees it, so the audit agrees.
        let cb = rig.cb(1);
        cb.clear();
        let other = cb.set(0x300, 0);
        cb.draw();
        put32(other + 4, 0x204);
        fold(2, &[cb.entry()]);
        assert_eq!((COUNT[AUDIT_ENTRIES].load(Relaxed), COUNT[AUDIT_MISMATCH].load(Relaxed)), (2, 0));
        let mut out = String::new();
        render(&mut out, "K2", Some(6), E, 1);
        assert!(out.contains(" clip_audit_mismatch=0 ") && out.contains(" audit_entries=2 "), "{out}");
    });
}

#[test]
fn stamp_second_writer_thread_and_receipt_overflow_refuse() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let (cb_addr, at) = (cb.cb, cb.cursor());
        // Another thread writes into the same buffer.
        std::thread::spawn(move || {
            sw::legacy_fixture(true);
            emit(E, cb_addr, at, &[0xc003_2500, 0, 0, 0, 0]);
        }).join().unwrap();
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

// ---------------------------------------------------------------------------
// 7B.13: the four holes of the native check (hash of HLE runs, clip-free 0x9F blocks, memory writes, type 0).

fn write_data(dst: u64) -> Vec<u32> {
    vec![pm4_hdr(cmd::op::WRITE_DATA, 4, false), 5 << 8, dst as u32, (dst >> 32) as u32, 0]
}

fn copy_data(dst: u64) -> Vec<u32> {
    vec![pm4_hdr(cmd::op::COPY_DATA, 5, false), 5 << 8, 0x1000, 0, dst as u32, (dst >> 32) as u32]
}

fn dma_data(dst: u64) -> Vec<u32> {
    vec![pm4_hdr(cmd::op::DMA_DATA, 6, false), 0, 0x1000, 0, dst as u32, (dst >> 32) as u32, 16]
}

#[test]
fn stamp_hle_nop_edited_into_a_clip_write_is_seen() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let nop = unsafe { cmd::sceAgcCbNop(cb.cb, 3) };
        assert_ne!(nop, 0);
        let draw = cb.draw();
        // The title rewrites the NOP in place into SET_CONTEXT_REG 0x204 = 0.
        for (i, word) in [pm4_hdr(cmd::op::SET_CONTEXT_REG, 2, false), 0x204, 0].into_iter().enumerate() {
            put32(nop + i as u64 * 4, word);
        }
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(0), "the edited packet is the one that counts");
        assert_eq!(row("clip_stamp_run_rewritten"), Some(1));
    });
}

#[test]
fn stamp_hle_set_of_0x205_edited_to_0x204_is_seen() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let other = cb.set(0x205, 7);
        let draw = cb.draw();
        put32(other + 4, 0x204);
        put32(other + 8, 0);
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(0));
        assert_eq!(row("clip_stamp_run_rewritten"), Some(1));
    });
}

#[test]
fn stamp_clean_hle_runs_verify_and_are_not_rewritten() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        // The title's helper appends pairs and updates the count word of its own 0x9F block in place.
        let mut block = cb.block();
        cb.pair(&mut block, 0x204, 0);
        cb.pair_with(&mut block, 0x205, 7, None);
        cb.set(0x300, 1);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(0));
        assert_eq!(row("clip_stamp_run_rewritten"), Some(0), "a clean run, count word included, verifies");
        assert!(row("hle_runs").is_some_and(|runs| runs >= 1));
        let mut out = String::new();
        render(&mut out, "K2", Some(6), E, 4);
        assert!(out.contains(" mode=hash ") && out.contains(" verify_us=") && out.contains(" verify_us_per_flip="), "{out}");
    });
}

#[test]
fn stamp_rewritten_run_that_cannot_be_walked_refuses_by_name() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let other = cb.set(0x300, 0);
        let draw = cb.draw();
        put32(other, 0x4000_0001);
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::RunUnwalkable));
        assert_eq!(StampRefusal::RunUnwalkable.name(), "clip_stamp_run_unwalkable");
    });
}

#[test]
fn stamp_hash_mode_stamps_clean_input() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let mut block = cb.block();
        cb.pair(&mut block, 0x204, 0);
        cb.pair_with(&mut block, 0x205, 7, None);
        let d0 = cb.draw();
        cb.raw_set(0x204, CLOSED);
        let d1 = cb.draw();
        cb.op(1);
        cb.set(0x204, 0);
        let d2 = cb.draw();
        cb.op(2);
        let d3 = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!([d0, d1, d2, d3].map(|draw| cell.at(draw)), [Ok(0), Ok(1), Ok(0), Ok(1)]);
        assert_eq!((row("clip_stamp_run_rewritten"), row("hle_runs").is_some_and(|runs| runs != 0)), (Some(0), true));
        let mut out = String::new();
        render(&mut out, "K2", Some(6), E, 1);
        assert!(out.contains(" mode=hash "), "{out}");
    });
}

#[test]
fn stamp_clip_free_0x9f_block_is_rechecked_at_first_use() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        // A block with a 0x205 pair only: no clip pair, no receipt.
        let mut block = cb.block();
        cb.pair_with(&mut block, 0x205, 7, None);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        // The game turns the pair into a clip write after accept and before use.
        put32(block.table, 0x204);
        put32(block.table + 4, 0);
        assert_eq!(cell.at(draw), Err(StampRefusal::PairChangedAtUse));
        assert!(!cell.native_ok(Some(Ok(NATIVE_BITS))));
        // A clip-free block nobody touches passes.
        let cb = rig.cb(1);
        cb.clear();
        cb.set(0x204, CLOSED);
        let mut block = cb.block();
        cb.pair_with(&mut block, 0x205, 7, None);
        let draw = cb.draw();
        let resolved = fold(2, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(1));
    });
}

#[test]
fn stamp_walk_clip_rechecks_the_tables_at_each_credit() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let block = cb.clip_block(CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(cell.at(draw), Ok(1), "the compare path checks once, at first use");
        assert_eq!(walk_clip(&cell, [draw].into_iter(), Past::No), Ok(1));
        // A table that changes after first use: the compare against the old core's own word would show it,
        // and the native credit path never takes the cached answer.
        put32(block.table + 4, 0);
        assert_eq!(walk_clip(&cell, [draw].into_iter(), Past::No), Err(StampRefusal::PairChangedAtUse));
        assert_eq!(cell.at(draw), Err(StampRefusal::PairChangedAtUse), "a failed recheck sticks");
    });
}

#[test]
fn stamp_memory_write_over_a_pair_table_or_the_buffer_refuses() {
    rig(|rig| {
        let mut k = 0u64;
        for (form, build) in [("write_data", write_data as fn(u64) -> Vec<u32>), ("copy_data", copy_data), ("dma_data", dma_data)] {
            for hle in [false, true] {
                // Over the pair table the fold read.
                let cb = rig.cb(k);
                cb.clear();
                cb.set(0x204, CLOSED);
                let block = cb.clip_block(CLOSED);
                let words = build(block.table + 4);
                if hle { cb.hle(&words); } else { cb.raw(&words); }
                let draw = cb.draw();
                let resolved = fold(k + 1, &[cb.entry()]);
                assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::MemoryWrite), "{form} hle={hle} over a table");
                k += 1;
                // Over a later packet of the same buffer.
                let cb = rig.cb(k);
                cb.clear();
                cb.set(0x204, CLOSED);
                let target = cb.cursor() + build(0).len() as u64 * 4;
                let words = build(target);
                if hle { cb.hle(&words); } else { cb.raw(&words); }
                let draw = cb.draw();
                assert_eq!(draw, target);
                let resolved = fold(k + 1, &[cb.entry()]);
                assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::MemoryWrite), "{form} hle={hle} over the buffer");
                k += 1;
            }
        }
        assert_eq!(StampRefusal::MemoryWrite.name(), "clip_stamp_memory_write");
    });
}

#[test]
fn stamp_memory_write_elsewhere_is_allowed_and_counted() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.clip_block(CLOSED);
        let elsewhere = rig.base + 0xe000;
        cb.raw(&write_data(elsewhere));
        cb.hle(&copy_data(elsewhere + 0x100));
        cb.raw(&dma_data(elsewhere + 0x200));
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(1));
        assert_eq!(row("memory_writes"), Some(3));
    });
}

#[test]
fn stamp_memory_write_of_an_earlier_submission_over_a_later_table_refuses() {
    rig(|rig| {
        all_complete();
        let target = rig.tables.get();
        let a = rig.cb(0);
        a.clear();
        a.set(0x204, CLOSED);
        a.raw(&write_data(target + 4));
        let draw_a = a.draw();
        let resolved = fold(1, &[a.entry()]);
        assert_eq!(whole(&a, &resolved).at(draw_a), Ok(1), "the write alone touches nothing the buffer read");
        // The next submission reads a table the first one writes.
        let b = rig.cb(1);
        b.clear();
        let block = b.clip_block(CLOSED);
        assert_eq!(block.table, target);
        let draw_b = b.draw();
        let resolved = fold(2, &[b.entry()]);
        assert_eq!(whole(&b, &resolved).at(draw_b), Err(StampRefusal::MemoryWrite));
        // The refusal does not stick past a state the game sets again.
        let c = rig.cb(2);
        c.clear();
        c.set(0x204, 0);
        let draw_c = c.draw();
        let resolved = fold(3, &[c.entry()]);
        assert_eq!(whole(&c, &resolved).at(draw_c), Ok(0));
    });
}

#[test]
fn stamp_type0_header_in_a_gap_refuses_by_name() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        // The old core stops at a type-0 header. It is not skipped here.
        cb.raw(&[0x0000_0000, 0]);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Err(StampRefusal::Type0));
        assert_eq!(StampRefusal::Type0.name(), "clip_stamp_type0");
    });
}

#[test]
fn stamp_write_ranges_merge_hit_and_fail_closed_at_the_cap() {
    let mut writes = Writes::new();
    for range in [100..200, 300..400, 150..320, 1000..1004, 400..410] { writes.add(&range); }
    assert_eq!(writes.ranges, [(100, 410), (1000, 1004)]);
    assert!(writes.hits(&(409..500)) && writes.hits(&(0..101)) && writes.hits(&(1003..1010)));
    assert!(!writes.hits(&(410..1000)) && !writes.hits(&(0..100)) && !writes.hits(&(1004..2000)));
    // Past the bound nothing is provable: every read is a hit.
    let mut writes = Writes::new();
    for i in 0..=WRITE_RANGES as u64 { writes.add(&(i * 16..i * 16 + 4)); }
    assert!(writes.full && writes.hits(&(1 << 40..(1 << 40) + 4)));
}

// 7B.review.5: a rewound HLE run over an older one, and the writes of an entry refused for its own write.

#[test]
fn stamp_rewound_hle_run_over_an_older_run_is_seen() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let mark = cb.cursor();
        cb.set(0x300, 0);
        cb.set(0x301, 0);
        // The title moves its cursor back and the HLE writes a clip write over the older run.
        put64(cb.cb + 16, mark);
        assert_eq!(cb.set(0x204, 0), mark);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(whole(&cb, &resolved).at(draw), Ok(0), "the newer clip write is the one that counts");
    });
}

#[test]
fn stamp_writes_of_an_entry_refused_for_its_own_write_still_count() {
    rig(|rig| {
        let target = rig.tables.get();
        let a = rig.cb(0);
        a.clear();
        a.set(0x204, CLOSED);
        a.raw(&write_data(target + 4));
        // A write over a later packet of its own buffer refuses this entry.
        let over = a.cursor() + write_data(0).len() as u64 * 4;
        a.raw(&write_data(over));
        let draw_a = a.draw();
        assert_eq!(draw_a, over);
        let resolved = fold(1, &[a.entry()]);
        assert_eq!(whole(&a, &resolved).at(draw_a), Err(StampRefusal::MemoryWrite));
        // The next submission reads the table the refused entry writes.
        let b = rig.cb(1);
        b.clear();
        let block = b.clip_block(CLOSED);
        assert_eq!(block.table, target);
        let draw_b = b.draw();
        let resolved = fold(2, &[b.entry()]);
        assert_eq!(whole(&b, &resolved).at(draw_b), Err(StampRefusal::MemoryWrite));
    });
}

// ---------------------------------------------------------------------------
// 7B.14: the writes of refused and compute entries, the other packet writers, the recheck of the governing words.

/// The refusal by name, so the check reads the same against a build that does not know a refusal yet.
fn named(result: Result<u8, StampRefusal>) -> Result<u8, &'static str> { result.map_err(StampRefusal::name) }

fn fold_on(queue: u32, sequence: u64, entries: &[(u64, u32)]) -> Vec<Resolved> {
    apply_entries(sequence, &prepare(queue, entries))
}

const COMPUTE: u32 = GFX - 1;

#[test]
fn stamp_compute_apply_contended_live_list_keeps_new_timer_zero() {
    fn wait_until(ready: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ready() {
            assert!(std::time::Instant::now() < deadline, "timed out arranging overlapping arms");
            std::thread::yield_now();
        }
    }

    rig(|rig| {
        sw::legacy_fixture(false);
        let cb = rig.cb(0);
        cb.raw(&write_data(rig.base + 0x800));
        let compute = prepare(COMPUTE, &[cb.entry()]);
        count_draw(E, Err(StampRefusal::Unapplied), sw::GatePasses::default(), || (false, None), || false);
        std::thread::scope(|scope| {
            // Applying with a busy live list must return with the write veto.
            let hold = LIVE_UNLISTED.read();
            let (sender, receiver) = std::sync::mpsc::channel();
            scope.spawn(move || {
                apply(1, &compute, &Default::default());
                let _ = sender.send(());
            });
            assert!(receiver.recv_timeout(std::time::Duration::from_secs(10)).is_ok(),
                "compute apply waited for the live list");
            assert!(sw::writes_unknown(E));
            scope.spawn(|| arm(E + 1, true));
            wait_until(|| UNSTAMPED[StampRefusal::Unapplied as usize].load(Relaxed) == 0);
            drop(hold);
        });
        let mut out = String::new();
        assert!(!sw::writes_unknown(E + 1));
        render(&mut out, "K2", Some(6), E + 1, 1);
        let stamp = out.lines().find(|line| line.starts_with("NPASS CLIP_STAMP ")).unwrap();
        assert!(stamp.contains(" compute_apply_us=0.0 compute_apply_us_per_flip=0.000 reach_unlisted_queue=0 reach_hop_cap=0 "), "{out}");
        assert!(!stamp.contains(" lookup_unapplied_"), "{out}");
    });
}

#[test]
fn stamp_disjoint_submit_timers() {
    rig(|rig| {
        let timings = || {
            let mut out = String::new();
            render(&mut out, "K2", Some(6), E, 1);
            let keys = ["prepare", "blind", "apply", "lock_hold", "compute_blind", "gfx_shadow", "submit_total", "compute_apply"];
            keys.map(|key| {
                let prefix = format!("{key}_us_per_flip=");
                out.split_whitespace().find_map(|word| word.strip_prefix(&prefix))
                    .unwrap_or_else(|| panic!("missing {prefix} in {out}")).parse::<f64>().unwrap()
            })
        };
        let cb = rig.cb(0);
        cb.raw(&[0x4000_0001]);
        let entries = [cb.entry(); 32];
        let batch = crate::gpu::native_pass::packet::Batch::default();

        let gfx = prepare(GFX, &entries);
        assert_eq!(row("entries_refused"), Some(32));
        let [prepare_us, blind, _, _, compute_blind, gfx_shadow, total, compute_apply] = timings();
        assert!(gfx_shadow > 0.0 && prepare_us >= gfx_shadow);
        assert_eq!((blind, compute_blind, total, compute_apply), (gfx_shadow, 0.0, prepare_us, 0.0));

        let compute = prepare(COMPUTE, &entries);
        let [prepare_after, blind, gfx_apply, gfx_lock, compute_blind, shadow_after, total, compute_apply] = timings();
        assert!(compute_blind > 0.0);
        assert_eq!((prepare_after, shadow_after, compute_apply), (prepare_us, gfx_shadow, 0.0));
        // The row rounds each time independently to three decimal places.
        assert!((blind - gfx_shadow - compute_blind).abs() < 0.002);
        assert!((total - prepare_us - compute_blind).abs() < 0.002);

        apply(1, &compute, &batch);
        let after = timings();
        assert_eq!((after[2], after[3], after[6]), (gfx_apply, gfx_lock, total));
        assert!(after[7] > 0.0);
        apply(1, &gfx, &batch);
        assert_eq!(timings()[7], after[7]);

        arm(E, true);
        let old = prepare(COMPUTE, &entries);
        arm(E + 1, true);
        apply(2, &old, &batch);
        let mut out = String::new();
        render(&mut out, "K2", Some(6), E + 1, 1);
        assert!(out.contains(" compute_apply_us=0.0 compute_apply_us_per_flip=0.000 "), "{out}");
    });
}

fn release_mem(dst: u64, data_sel: u32) -> Vec<u32> {
    vec![pm4_hdr(cmd::op::RELEASE_MEM, 7, false), 0, data_sel << 29, dst as u32, (dst >> 32) as u32, 0, 0, 0]
}

fn event_write(dst: u64) -> Vec<u32> {
    vec![pm4_hdr(cmd::op::EVENT_WRITE, 3, false), 0x1e, dst as u32, (dst >> 32) as u32]
}

fn cond_write(dst: u64) -> Vec<u32> {
    vec![pm4_hdr(cmd::op::COND_WRITE, 8, false), 1 << 8, 0, 0, 0, 0, dst as u32, (dst >> 32) as u32, 0]
}

fn atomic_mem(dst: u64) -> Vec<u32> {
    vec![pm4_hdr(0x1e, 8, false), 0, dst as u32, (dst >> 32) as u32, 0, 0, 0, 0, 0]
}

fn lod_stats(dst: u64) -> Vec<u32> {
    vec![pm4_hdr(cmd::op::NOP, 6, false), cmd::DS_MAGIC, cmd::pop::LOD_STATS, dst as u32, (dst >> 32) as u32, 0x1000, 0]
}

#[test]
fn stamp_refused_entry_write_over_a_later_raw_set_is_kept() {
    rig(|rig| {
        // The later entry holds a raw SET of the clip register. It is built first so its address is known.
        let (first, later) = (rig.cb(0), rig.cb(1));
        later.clear();
        let set = later.raw_set(0x204, 0);
        let draw = later.draw();
        // The earlier entry writes over the SET's value word and is refused (its storage grew).
        first.clear();
        first.set(0x204, CLOSED);
        first.raw(&write_data(set + 8));
        let first_draw = first.draw();
        invalidate(E, first.cb);
        let resolved = fold(1, &[first.entry()]);
        assert_eq!(named(whole(&first, &resolved).at(first_draw)), Err("clip_stamp_grown"));
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(named(whole(&later, &resolved).at(draw)), Err("clip_stamp_memory_write"));
        assert_eq!(row("blind_walked"), Some(1));
        assert_eq!(row("blind_unknown"), Some(0));
    });
}

#[test]
fn stamp_refused_entry_write_elsewhere_blocks_nothing() {
    rig(|rig| {
        all_complete();
        let first = rig.cb(0);
        first.clear();
        first.raw(&write_data(rig.base + 0xe000));
        first.draw();
        invalidate(E, first.cb);
        fold(1, &[first.entry()]);
        // The refused entry's words were read and its one write is elsewhere: a later entry stands.
        let later = rig.cb(1);
        later.clear();
        later.set(0x204, CLOSED);
        let draw = later.draw();
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(whole(&later, &resolved).at(draw), Ok(1));
        assert_eq!(row("blind_unknown"), Some(0));
    });
}

#[test]
fn stamp_unreadable_refused_entry_leaves_the_writes_unknown_until_the_next_arm() {
    rig(|rig| {
        let seed = rig.cb(0);
        seed.clear();
        seed.set(0x204, CLOSED);
        let draw = seed.draw();
        let resolved = fold(1, &[seed.entry()]);
        assert_eq!(whole(&seed, &resolved).at(draw), Ok(1));
        // An entry nothing was constructed for, in memory nothing maps: refused, and its words cannot be read.
        fold(2, &[(0x2000, 8)]);
        for (k, sequence) in [(1u64, 3u64), (2, 4)] {
            let later = rig.cb(k);
            later.clear();
            later.set(0x204, CLOSED);
            let draw = later.draw();
            let resolved = fold(sequence, &[later.entry()]);
            assert_eq!(named(whole(&later, &resolved).at(draw)), Err("clip_stamp_writes_unknown"), "entry {k}");
        }
        assert_eq!(row("blind_unknown"), Some(1));
        // Nothing in the tree proves the unknown writes finished, so only a new arm clears it.
        arm(E, true);
        let fresh = rig.cb(3);
        fresh.clear();
        fresh.set(0x204, CLOSED);
        let draw = fresh.draw();
        let resolved = fold(1, &[fresh.entry()]);
        assert_eq!(whole(&fresh, &resolved).at(draw), Ok(1));
    });
}

#[test]
fn stamp_packet_writers_over_a_pair_table_refuse() {
    rig(|rig| {
        let forms: [(&str, fn(u64) -> Vec<u32>); 5] = [
            ("release_mem", |dst| release_mem(dst, 2)),
            ("event_write", event_write),
            ("cond_write", cond_write),
            ("atomic_mem", atomic_mem),
            ("lod_stats", lod_stats),
        ];
        for (form, build) in forms {
            for hle in [false, true] {
                // Every case starts a new arm: the rig has room for a dozen buffers.
                arm(E, true);
                let target = rig.tables.get();
                let writer = rig.cb(0);
                writer.clear();
                writer.set(0x204, CLOSED);
                // The packet's target lies inside the next table (one dword in; LOD stats start there).
                let words = build(target + 4);
                if hle { writer.hle(&words); } else { writer.raw(&words); }
                let draw = writer.draw();
                let resolved = fold(1, &[writer.entry()]);
                assert_eq!(whole(&writer, &resolved).at(draw), Ok(1), "{form} hle={hle}: the write alone reads nothing it hits");
                let reader = rig.cb(1);
                reader.clear();
                let block = reader.clip_block(CLOSED);
                assert_eq!(block.table, target);
                let draw = reader.draw();
                let resolved = fold(2, &[reader.entry()]);
                assert_eq!(named(whole(&reader, &resolved).at(draw)), Err("clip_stamp_memory_write"), "{form} hle={hle}");
            }
        }
    });
}

#[test]
fn stamp_unaligned_dma_covers_the_trailing_table_word() {
    rig(|rig| {
        for (offset, source, count, expected) in [
            (-4, 0, 4, Ok(1)),
            (-1, 0, 4, Err("clip_stamp_memory_write")),
            (-3, 1 << 29, 1, Err("clip_stamp_memory_write")),
            (-3, 2 << 29, 1 | (1 << 29), Err("clip_stamp_memory_write")),
            (0, 0, 0, Ok(1)),
        ] {
            arm(E, true);
            let cb = rig.cb(0);
            cb.clear();
            let table = rig.tables.get();
            let mut dma = dma_data(table.checked_add_signed(offset).unwrap());
            dma[1] = source;
            dma[2] = (rig.base + 0xe000) as u32;
            dma[3] = ((rig.base + 0xe000) >> 32) as u32;
            dma[6] = count;
            cb.raw(&dma);
            cb.clip_block(CLOSED);
            let draw = cb.draw();
            let resolved = fold(1, &[cb.entry()]);
            assert_eq!(named(whole(&cb, &resolved).at(draw)), expected, "offset {offset}, source {source:#x}, count word {count:#x}");
        }
    });
}

#[test]
fn stamp_release_mem_over_a_pair_table_refuses_and_without_data_writes_nothing() {
    rig(|rig| {
        all_complete();
        let target = rig.tables.get();
        let writer = rig.cb(0);
        writer.clear();
        writer.set(0x204, CLOSED);
        writer.raw(&release_mem(target + 4, 1));
        writer.draw();
        fold(1, &[writer.entry()]);
        let reader = rig.cb(1);
        reader.clear();
        let block = reader.clip_block(CLOSED);
        assert_eq!(block.table, target);
        let draw = reader.draw();
        let resolved = fold(2, &[reader.entry()]);
        assert_eq!(named(whole(&reader, &resolved).at(draw)), Err("clip_stamp_memory_write"));
        // The controls: a RELEASE_MEM with data_sel 0 and an event with only its event word write nothing.
        let target = rig.tables.get();
        let quiet = rig.cb(2);
        quiet.clear();
        quiet.set(0x204, CLOSED);
        quiet.raw(&release_mem(target + 4, 0));
        quiet.raw(&[pm4_hdr(cmd::op::EVENT_WRITE, 1, false), 0x1e]);
        quiet.draw();
        fold(3, &[quiet.entry()]);
        let reader = rig.cb(3);
        reader.clear();
        let block = reader.clip_block(CLOSED);
        assert_eq!(block.table, target);
        let draw = reader.draw();
        let resolved = fold(4, &[reader.entry()]);
        assert_eq!(whole(&reader, &resolved).at(draw), Ok(1));
    });
}

#[test]
fn stamp_release_mem_gds_store_over_a_pair_table_refuses() {
    rig(|rig| {
        // data_sel 5 stores GDS data to memory: it is a write, not "no data".
        let target = rig.tables.get();
        let writer = rig.cb(0);
        writer.clear();
        writer.set(0x204, CLOSED);
        writer.raw(&release_mem(target + 4, 5));
        writer.draw();
        fold(1, &[writer.entry()]);
        let reader = rig.cb(1);
        reader.clear();
        let block = reader.clip_block(CLOSED);
        assert_eq!(block.table, target);
        let draw = reader.draw();
        let resolved = fold(2, &[reader.entry()]);
        assert_eq!(named(whole(&reader, &resolved).at(draw)), Err("clip_stamp_memory_write"));
    });
}

#[test]
fn stamp_compute_entry_write_over_a_later_cb_word_or_table_refuses() {
    rig(|rig| {
        // A compute entry is never folded. Its write over a later graphics entry's SET word still counts.
        let (compute, later) = (rig.cb(0), rig.cb(1));
        later.clear();
        let set = later.raw_set(0x204, CLOSED);
        let draw = later.draw();
        compute.raw(&write_data(set + 8));
        fold_on(COMPUTE, 0, &[compute.entry()]);
        let resolved = fold(1, &[later.entry()]);
        assert_eq!(named(whole(&later, &resolved).at(draw)), Err("clip_stamp_memory_write"));
        assert_eq!(row("compute_entries"), Some(1));
        // The same over a table, with a RELEASE_MEM.
        let target = rig.tables.get();
        let compute = rig.cb(2);
        compute.raw(&release_mem(target + 4, 2));
        fold_on(COMPUTE, 0, &[compute.entry()]);
        let reader = rig.cb(3);
        reader.clear();
        let block = reader.clip_block(CLOSED);
        assert_eq!(block.table, target);
        let draw = reader.draw();
        let resolved = fold(2, &[reader.entry()]);
        assert_eq!(named(whole(&reader, &resolved).at(draw)), Err("clip_stamp_memory_write"));
    });
}

#[test]
fn stamp_compute_entry_that_cannot_be_walked_leaves_the_writes_unknown() {
    rig(|rig| {
        let seed = rig.cb(0);
        seed.clear();
        seed.set(0x204, CLOSED);
        seed.draw();
        fold(1, &[seed.entry()]);
        // A compute entry with a type-1 header: its packets cannot be told apart from the rest.
        let compute = rig.cb(1);
        compute.raw(&[0x4000_0001]);
        fold_on(COMPUTE, 0, &[compute.entry()]);
        let later = rig.cb(2);
        later.clear();
        later.set(0x204, CLOSED);
        let draw = later.draw();
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(named(whole(&later, &resolved).at(draw)), Err("clip_stamp_writes_unknown"));
        assert_eq!(row("blind_unknown"), Some(1));
    });
}

#[test]
fn stamp_compute_entry_without_writes_blocks_nothing() {
    rig(|rig| {
        let compute = rig.cb(0);
        compute.raw(&[pm4_hdr(cmd::op::DISPATCH_DIRECT, 4, true), 1, 1, 1, 0]);
        compute.raw(&write_data(rig.base + 0xe000));
        fold_on(COMPUTE, 0, &[compute.entry()]);
        let later = rig.cb(1);
        later.clear();
        later.set(0x204, CLOSED);
        let draw = later.draw();
        let resolved = fold(1, &[later.entry()]);
        assert_eq!(whole(&later, &resolved).at(draw), Ok(1));
    });
}

#[test]
fn stamp_indirect_buffer_in_an_entry_leaves_the_writes_unknown() {
    rig(|rig| {
        let first = rig.cb(0);
        first.clear();
        first.set(0x204, CLOSED);
        first.raw(&[pm4_hdr(cmd::op::INDIRECT_BUFFER, 3, false), 0x1000, 0, 4]);
        first.draw();
        fold(1, &[first.entry()]);
        let later = rig.cb(1);
        later.clear();
        later.set(0x204, CLOSED);
        let draw = later.draw();
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(named(whole(&later, &resolved).at(draw)), Err("clip_stamp_writes_unknown"));
        // The words after the indirect buffer, in its own entry, were not read before it ran either.
        arm(E, true);
        let own = rig.cb(2);
        own.clear();
        own.set(0x204, CLOSED);
        let before = own.draw();
        own.raw(&[pm4_hdr(cmd::op::INDIRECT_BUFFER, 3, false), 0x1000, 0, 4]);
        own.set(0x204, 0);
        let after = own.draw();
        let resolved = fold(1, &[own.entry()]);
        let cell = whole(&own, &resolved);
        assert_eq!((cell.at(before), named(cell.at(after))), (Ok(1), Err("clip_stamp_writes_unknown")));
    });
}

#[test]
fn stamp_governing_word_changed_before_use_refuses() {
    rig(|rig| {
        // An HLE SET, rewritten by the CPU after prepare and before the walk's first use.
        let cb = rig.cb(0);
        cb.clear();
        let set = cb.set(0x204, CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        put32(set + 8, 0);
        assert_eq!(named(cell.at(draw)), Err("clip_governing_changed_at_use"));
        assert!(!cell.native_ok(Some(Ok(NATIVE_BITS))));
        assert_eq!(named(walk_clip(&cell, [draw].into_iter(), Past::No)), Err("clip_governing_changed_at_use"));
        // A raw SET covering the register inside a longer range. (A new arm: the walk's start value is the
        // earlier buffer's word, which was just rewritten.)
        arm(E, true);
        let cb = rig.cb(1);
        cb.clear();
        let range = cb.raw(&[pm4_hdr(cmd::op::SET_CONTEXT_REG, 4, false), 0x203, 7, CLOSED, 9]);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(cell.at(draw), Ok(1), "unchanged words pass");
        let fresh = whole(&cb, &resolved);
        put32(range + 12, 0);
        assert_eq!(named(fresh.at(draw)), Err("clip_governing_changed_at_use"));
        // A neighbour of the governing word is not the word.
        arm(E, true);
        let cb = rig.cb(2);
        cb.clear();
        let range = cb.raw(&[pm4_hdr(cmd::op::SET_CONTEXT_REG, 4, false), 0x203, 7, CLOSED, 9]);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        put32(range + 8, 1);
        put32(range + 16, 1);
        // Not the governing word, but words of the walk's stream: the chunk holding them no longer matches.
        assert_eq!(named(cell.at(draw)), Err("clip_stream_changed_at_use"));
    });
}

#[test]
fn stamp_popped_and_inherited_values_keep_their_governing_word() {
    rig(|rig| {
        // The value a pop restores is the word its SET wrote: that word is read again at use.
        let cb = rig.cb(0);
        cb.clear();
        let pushed = cb.set(0x204, CLOSED);
        cb.op(1);
        cb.set(0x204, 0);
        cb.op(2);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        put32(pushed + 8, 0);
        assert_eq!(named(cell.at(draw)), Err("clip_governing_changed_at_use"));
        // A walk that starts from an earlier submission's value depends on that submission's word.
        let (first, second) = (rig.cb(1), rig.cb(2));
        first.clear();
        let word = first.set(0x204, CLOSED);
        first.draw();
        let inherits = second.draw();
        fold(2, &[first.entry()]);
        let resolved = fold(3, &[second.entry()]);
        let cell = whole(&second, &resolved);
        put32(word + 8, 0);
        assert_eq!(named(cell.at(inherits)), Err("clip_governing_changed_at_use"));
        // Untouched, the same inherited value passes.
        let (first, second) = (rig.cb(3), rig.cb(4));
        first.clear();
        first.set(0x204, CLOSED);
        first.draw();
        let inherits = second.draw();
        fold(4, &[first.entry()]);
        let resolved = fold(5, &[second.entry()]);
        assert_eq!(whole(&second, &resolved).at(inherits), Ok(1));
    });
}

// 7B.15: the recheck at every draw, the stretch from a value's origin, the opcodes proven write-free, and the
// indirect buffers, jumps and branches followed.

/// An INDIRECT_BUFFER packet: a chain continues in the target and never comes back, a call returns.
fn jump(target: u64, size: u32, chain: bool) -> Vec<u32> {
    vec![pm4_hdr(cmd::op::INDIRECT_BUFFER, 3, false), target as u32, (target >> 32) as u32, size | u32::from(chain) << 20 | 1 << 23]
}

fn words_of(cb: &Cb<'_>) -> u32 { ((cb.cursor() - cb.begin) / 4) as u32 }

#[test]
fn stamp_write_after_draw_one_changes_a_later_table_of_the_same_walk() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.clip_block(CLOSED);
        let first = cb.draw();
        let later = cb.clip_block(CLOSED);
        let second = cb.draw();
        let third = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(first)), Ok(1), "draw 1 is checked up to itself only");
        // Draw 1's shader, or a CPU label, writes the table of the block the walk reaches next: RELEASE_MEM and
        // WAIT_REG_MEM order it before that block, and the console's command processor reads the new pair.
        put32(later.table + 4, 0);
        assert_eq!(named(cell.at(second)), Err("clip_pair_changed_at_use"));
        assert_eq!(named(cell.at(third)), Err("clip_pair_changed_at_use"), "and every later draw");
        assert_eq!(named(cell.at(first)), Ok(1), "a draw before the change keeps its stamp");
    });
}

#[test]
fn stamp_write_to_a_later_set_word_of_the_walk_refuses_that_draw() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let first = cb.draw();
        let set = cb.set(0x204, 0);
        let second = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(first)), Ok(1));
        put32(set + 8, CLOSED);
        assert_eq!(named(cell.at(second)), Err("clip_governing_changed_at_use"));
        assert_eq!(named(cell.at(first)), Ok(1));
    });
}

#[test]
fn stamp_rewrite_between_the_value_origin_and_the_walk_start_refuses() {
    rig(|rig| {
        // The same entry: the value's origin, another register's SET, a clip-free block, then the walk.
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let other = cb.raw_set(0x205, 7);
        let mut free = cb.block();
        cb.pair_with(&mut free, 0x205, 7, None);
        let start = cb.cursor();
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        // An ordered rewrite turns the other register's SET into a clip write.
        put32(other + 4, 0x204);
        put32(other + 8, 0);
        let fresh = cell(&resolved, 0, start..cb.cursor());
        assert_eq!(named(fresh.at(draw)), Err("clip_stream_changed_at_use"));
        // The clip-free block's table gains a clip pair (a second fold: the first lookup above moved the cursor).
        arm(E, true);
        let cb = rig.cb(1);
        cb.clear();
        cb.set(0x204, CLOSED);
        let mut free = cb.block();
        cb.pair_with(&mut free, 0x205, 7, None);
        let start = cb.cursor();
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        put32(free.table, 0x204);
        put32(free.table + 4, 0);
        assert_eq!(named(cell(&resolved, 0, start..cb.cursor()).at(draw)), Err("clip_pair_changed_at_use"));
    });
}

#[test]
fn stamp_rewrite_in_an_entry_between_the_origin_and_the_walk_refuses() {
    rig(|rig| {
        // The origin is in the first entry, the walk in the third: the second entry is part of the stretch.
        let (origin, middle, last) = (rig.cb(0), rig.cb(1), rig.cb(2));
        origin.clear();
        origin.set(0x204, CLOSED);
        let origin_draw = origin.draw();
        let other = middle.raw_set(0x205, 7);
        let draw = last.draw();
        let resolved = fold(1, &[origin.entry(), middle.entry(), last.entry()]);
        let _ = origin_draw;
        put32(other + 4, 0x204);
        put32(other + 8, 0);
        assert_eq!(named(cell(&resolved, 2, last.begin..last.cursor()).at(draw)), Err("clip_stream_changed_at_use"));
    });
}

#[test]
fn stamp_unknown_opcode_in_a_gap_is_not_write_free() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let before = cb.draw();
        // An opcode nothing here names: it may write anywhere.
        cb.raw(&[pm4_hdr(0x55, 2, false), 0, 0]);
        let after = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!((named(cell.at(before)), named(cell.at(after))), (Ok(1), Err("clip_stamp_unknown_opcode")));
        let later = rig.cb(1);
        later.clear();
        later.set(0x204, CLOSED);
        let draw = later.draw();
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(named(whole(&later, &resolved).at(draw)), Err("clip_stamp_writes_unknown"));
        // An unknown private operation is the same.
        arm(E, true);
        let private = rig.cb(2);
        private.clear();
        private.set(0x204, CLOSED);
        private.raw(&[pm4_hdr(cmd::op::NOP, 3, false), cmd::DS_MAGIC, 0x7777, 0]);
        let draw = private.draw();
        let resolved = fold(1, &[private.entry()]);
        assert_eq!(named(whole(&private, &resolved).at(draw)), Err("clip_stamp_unknown_opcode"));
    });
}

#[test]
fn stamp_proven_write_free_opcodes_still_stamp() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.raw(&[pm4_hdr(cmd::op::PFP_SYNC_ME, 1, false), 0]);
        cb.raw(&[pm4_hdr(cmd::op::ACQUIRE_MEM, 7, false), 0, 0, 0, 0, 0, 0, 0]);
        cb.raw(&[pm4_hdr(cmd::op::WAIT_REG_MEM, 7, false), 0, 0, 0, 0, 0, 0, 0]);
        cb.raw(&[pm4_hdr(cmd::op::SET_SH_REG, 2, false), 0x10, 7]);
        cb.raw(&[pm4_hdr(cmd::op::NOP, 3, false), 1, 2, 3]);
        cb.raw(&[pm4_hdr(cmd::op::NOP, 3, false), cmd::DS_MAGIC, cmd::pop::WORKLOADS_ACTIVE, 0]);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(named(whole(&cb, &resolved).at(draw)), Ok(1));
        let later = rig.cb(1);
        later.draw();
        let inherited = later.draw();
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(named(cell(&resolved, 0, later.begin..later.cursor()).at(inherited)), Ok(1), "no write was assumed");
    });
}

#[test]
fn stamp_chained_indirect_buffer_to_a_readable_dcb_is_stamped() {
    rig(|rig| {
        let (first, target, later) = (rig.cb(0), rig.cb(1), rig.cb(2));
        target.set(0x204, CLOSED);
        let size = words_of(&target);
        first.clear();
        first.set(0x204, 0);
        let before = first.draw();
        // sceAgcDcbJump mode 1: the target runs and the words after the jump never do.
        first.hle(&jump(target.begin, size, true));
        first.raw_set(0x204, 0);
        let inherited = later.draw();
        let resolved = fold(1, &[first.entry(), later.entry()]);
        assert_eq!(named(whole(&first, &resolved).at(before)), Ok(0));
        assert_eq!(named(cell(&resolved, 1, later.begin..later.cursor()).at(inherited)), Ok(1), "the chained DCB's write is the state after it");
        assert_eq!(row("chains_followed"), Some(1));
        assert_eq!(row("chain_words"), Some(u64::from(size)));
    });
}

#[test]
fn stamp_called_indirect_buffer_returns_to_the_words_after_it() {
    rig(|rig| {
        let (cb, target) = (rig.cb(0), rig.cb(1));
        target.set(0x204, CLOSED);
        let size = words_of(&target);
        cb.clear();
        cb.set(0x204, 0);
        let before = cb.draw();
        cb.hle(&jump(target.begin, size, false));
        let after = cb.draw();
        cb.raw_set(0x204, 0);
        let last = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!((named(cell.at(before)), named(cell.at(after)), named(cell.at(last))), (Ok(0), Ok(1), Ok(0)));
        // A nested call and a 0x9F block inside the target are followed too.
        arm(E, true);
        let (outer, middle, inner) = (rig.cb(2), rig.cb(3), rig.cb(4));
        inner.clip_block(CLOSED);
        let inner_size = words_of(&inner);
        middle.hle(&jump(inner.begin, inner_size, false));
        let middle_size = words_of(&middle);
        outer.clear();
        outer.set(0x204, 0);
        outer.hle(&jump(middle.begin, middle_size, false));
        let draw = outer.draw();
        let resolved = fold(1, &[outer.entry()]);
        assert_eq!(named(whole(&outer, &resolved).at(draw)), Ok(1));
    });
}

#[test]
fn stamp_chain_depth_and_words_fail_closed_by_name() {
    rig(|rig| {
        // Nine buffers deep: every one calls the next.
        let cbs: Vec<_> = (0..10).map(|k| rig.cb(k)).collect();
        cbs[9].set(0x204, CLOSED);
        for k in (0..9).rev() {
            let size = words_of(&cbs[k + 1]);
            cbs[k].hle(&jump(cbs[k + 1].begin, size, false));
        }
        let top = rig.cb(10);
        top.clear();
        let size = words_of(&cbs[0]);
        top.hle(&jump(cbs[0].begin, size, false));
        let draw = top.draw();
        let resolved = fold(1, &[top.entry()]);
        assert_eq!(named(whole(&top, &resolved).at(draw)), Err("clip_stamp_chain_depth"));
        // A target past the word budget.
        arm(E, true);
        let (big, cb) = (rig.cb(11), rig.cb(12));
        cb.clear();
        cb.hle(&jump(big.begin, 0x50000, false));
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(named(whole(&cb, &resolved).at(draw)), Err("clip_stamp_chain_words"));
    });
}

#[test]
fn stamp_branch_is_refused_whatever_its_mask() {
    rig(|rig| {
        let target = rig.cb(1);
        target.set(0x204, CLOSED);
        let size = words_of(&target);
        let cmp = rig.base + 0xe000;
        // A zero mask and an always function: the old core takes the first target. The PS5 meaning of the mode
        // field is not proven, so the stamp does not follow it and the value after it is lost by name.
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, 0);
        unsafe { cmd::sceAgcCbBranch(cb.cb, 0, 0, cmp, 0, 0, 0, target.begin, size, 0, 0, 0); }
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(named(whole(&cb, &resolved).at(draw)), Err("clip_stamp_branch"));
        let later = rig.cb(4);
        later.clear();
        later.set(0x204, CLOSED);
        let draw = later.draw();
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(named(whole(&later, &resolved).at(draw)), Err("clip_stamp_writes_unknown"), "what it ran is unknown");
        // A comparison of a word the GPU may still write: the same refusal.
        arm(E, true);
        let cb = rig.cb(2);
        cb.clear();
        cb.set(0x204, 0);
        unsafe { cmd::sceAgcCbBranch(cb.cb, 0, 3, cmp, u64::MAX, 1, 0, target.begin, size, 0, 0, 0); }
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(named(whole(&cb, &resolved).at(draw)), Err("clip_stamp_branch"));
        let later = rig.cb(3);
        later.clear();
        later.set(0x204, CLOSED);
        let draw = later.draw();
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(named(whole(&later, &resolved).at(draw)), Err("clip_stamp_writes_unknown"));
    });
}

#[test]
fn stamp_unreadable_indirect_target_refuses_and_a_readable_one_does_not() {
    rig(|rig| {
        // A readable target that writes nothing blocks nothing.
        let (cb, target, later) = (rig.cb(0), rig.cb(1), rig.cb(2));
        target.raw(&[pm4_hdr(cmd::op::NOP, 2, false), 0, 0]);
        let size = words_of(&target);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.hle(&jump(target.begin, size, false));
        let draw = cb.draw();
        let inherited = later.draw();
        let resolved = fold(1, &[cb.entry(), later.entry()]);
        assert_eq!(named(whole(&cb, &resolved).at(draw)), Ok(1));
        assert_eq!(named(cell(&resolved, 1, later.begin..later.cursor()).at(inherited)), Ok(1));
        // Nothing maps there: the words after it, and every later entry, are unknown.
        arm(E, true);
        let (cb, later) = (rig.cb(3), rig.cb(4));
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.hle(&jump(0x1000, 4, false));
        let draw = cb.draw();
        let inherited = later.draw();
        let resolved = fold(1, &[cb.entry(), later.entry()]);
        assert_eq!(named(whole(&cb, &resolved).at(draw)), Err("clip_stamp_indirect"));
        assert_eq!(named(cell(&resolved, 1, later.begin..later.cursor()).at(inherited)), Err("clip_stamp_writes_unknown"));
    });
}

#[test]
fn stamp_worker_lookup_does_not_trust_the_main_frontier() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.clip_block(CLOSED);
        cb.draw();
        let later = cb.clip_block(CLOSED);
        let second = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let main = whole(&cb, &resolved);
        assert_eq!(named(main.at(second)), Ok(1));
        put32(later.table + 4, 0);
        assert_eq!(named(main.at(second)), Ok(1), "the main command processor passed these words before the write");
        // A lookup off the main processor may have run ahead of them: it reads the walk again from its start.
        let worker = whole(&cb, &resolved);
        assert_eq!(named(worker.at_counted(second, true, false)), Err("clip_pair_changed_at_use"));
    });
}

fn row_f(name: &str) -> Option<f64> {
    let mut out = String::new();
    render(&mut out, "K2", Some(6), E, 1);
    out.split(' ').find_map(|word| word.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
}

/// Prints the cost of the per-draw recheck and of following indirect buffers (run with --nocapture).
#[test]
fn stamp_draw_recheck_and_chain_follow_cost() {
    rig(|rig| {
        let (mut spent, mut draws) = (std::time::Duration::ZERO, 0u64);
        for _ in 0..300 {
            arm(E, true);
            let cb = rig.cb(0);
            cb.clear();
            let mut at = Vec::new();
            for k in 0..24 {
                cb.raw_set(0x204, if k % 2 == 0 { CLOSED } else { 0 });
                at.push(cb.draw());
            }
            let resolved = fold(1, &[cb.entry()]);
            let walk = whole(&cb, &resolved);
            let started = std::time::Instant::now();
            for &draw in &at { std::hint::black_box(walk.at(draw)); }
            spent += started.elapsed();
            draws += at.len() as u64;
        }
        let per_draw = spent.as_nanos() as f64 / draws as f64;
        println!("COST draw recheck: {per_draw:.0} ns per draw, first reads of a 24-draw walk (192 words)");
        assert!(per_draw < 50_000.0);
        // Following 16 called buffers of 3 words each, against the same entry without them.
        arm(E, true);
        let target = rig.cb(1);
        target.raw_set(0x204, CLOSED);
        let size = words_of(&target);
        let cb = rig.cb(2);
        cb.clear();
        for _ in 0..16 { cb.hle(&jump(target.begin, size, false)); }
        cb.draw();
        let started = std::time::Instant::now();
        fold(1, &[cb.entry()]);
        let whole_fold = started.elapsed();
        let followed = row("chains_followed").unwrap();
        let chain_us = row_f("chain_us").unwrap();
        println!("COST chain follow: {followed} buffers, {:.2} us each inside prepare ({:.2} us for the whole entry fold)", chain_us / followed as f64, whole_fold.as_secs_f64() * 1e6);
        assert_eq!(followed, 16);
        assert!(chain_us / (followed as f64) < 2_000.0);
    });
}

#[test]
fn stamp_trail_drop_is_not_recursive() {
    // A full trail of linked entries, dropped on a thread with a small stack: the unlink must be iterative.
    let handle = std::thread::Builder::new().stack_size(256 << 10).spawn(|| {
        let mut tail: Option<Arc<Stream>> = None;
        for ordinal in 1..=u64::from(TRAIL) {
            let region = Arc::new(Region::new(0x1000, 0x1004, Sums::new(0x1000, 0x1004), Parts::default()));
            tail = Some(Arc::new(Stream::new(region, ordinal, tail.take(), 1, 0, None)));
        }
        assert_eq!(tail.as_ref().map(|stream| stream.depth), Some(TRAIL - 1));
        drop(tail);
    }).unwrap();
    assert!(handle.join().is_ok());
}

#[test]
fn stamp_rewrite_after_a_draw_in_its_own_chunk_refuses_the_next_draw() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        // Pad so the first draw opens a chunk and the packet after it and the second draw share that chunk.
        let mut pad = ((CHUNK_BYTES - (cb.cursor() & (CHUNK_BYTES - 1))) / 4) as u32 % (CHUNK_BYTES as u32 / 4);
        if pad == 1 { pad += CHUNK_BYTES as u32 / 4; }
        if pad != 0 {
            let mut words = vec![0u32; pad as usize];
            words[0] = pm4_hdr(cmd::op::NOP, pad - 1, false);
            cb.raw(&words);
        }
        let first = cb.draw();
        let other = cb.raw_set(0x205, 7);
        let second = cb.draw();
        assert_eq!(first >> CHUNK_SHIFT, second >> CHUNK_SHIFT);
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(first)), Ok(1));
        // Ordered after draw 1 and before draw 2: the other register's SET becomes a clip write.
        put32(other + 4, 0x204);
        put32(other + 8, 0);
        assert_eq!(named(cell.at(second)), Err("clip_stream_changed_at_use"));
    });
}

// 7B.16: refusals for the four holes of the fourth check.

fn wait_reg_mem(opcode: u32, control: u32) -> Vec<u32> {
    vec![pm4_hdr(opcode, 6, false), control, 0, 0, 0, 0, 0]
}

#[test]
fn stamp_wait_reg_mem_with_a_write_operation_is_refused() {
    rig(|rig| {
        // PM4 WAIT_REG_MEM control word: bits 7:6 are the operation, 0 wait only, 1 write, wait, write a register.
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.raw(&wait_reg_mem(cmd::op::WAIT_REG_MEM, 0x3));
        let waits = cb.draw();
        cb.raw(&wait_reg_mem(cmd::op::WAIT_REG_MEM64, 0x13));
        let waits64 = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!((named(cell.at(waits)), named(cell.at(waits64))), (Ok(1), Ok(1)), "operation 0, both widths");
        let writes = rig.cb(1);
        writes.clear();
        writes.set(0x204, CLOSED);
        writes.raw(&wait_reg_mem(cmd::op::WAIT_REG_MEM, 1 << 6 | 0x3));
        let after = writes.draw();
        let resolved = fold(2, &[writes.entry()]);
        assert_eq!(named(whole(&writes, &resolved).at(after)), Err("clip_stamp_wait_write"));
        arm(E, true);
        let later = rig.cb(2);
        later.clear();
        later.set(0x204, CLOSED);
        later.raw(&wait_reg_mem(cmd::op::WAIT_REG_MEM64, 1 << 6));
        let after = later.draw();
        let resolved = fold(3, &[later.entry()]);
        assert_eq!(named(whole(&later, &resolved).at(after)), Err("clip_stamp_wait_write"), "the 64-bit wait too");
        // An HLE-emitted one is a receipt and refuses the same way.
        arm(E, true);
        let hle = rig.cb(3);
        hle.clear();
        hle.set(0x204, CLOSED);
        hle.hle(&wait_reg_mem(cmd::op::WAIT_REG_MEM, 2 << 6));
        let after = hle.draw();
        let resolved = fold(4, &[hle.entry()]);
        assert_eq!(named(whole(&hle, &resolved).at(after)), Err("clip_stamp_wait_write"));
    });
}

#[test]
fn stamp_walk_clip_moves_no_cursor() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, 0);
        for _ in 0..3 { cb.raw(&[pm4_hdr(cmd::op::NOP, 31, false)]); cb.raw(&[0; 31]); }
        cb.clip_block(CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(walk_clip(&cell, [draw].into_iter(), Past::No), Ok(1));
        let walk = cell.walk.get().unwrap();
        let stream = walk.stream.as_ref().unwrap();
        let region = &stream.region;
        assert_eq!(
            (region.chunks_done.load(Acquire), region.through_done.load(Acquire), region.blocks_done.load(Acquire),
                region.children_done.load(Acquire), walk.early_done.load(Acquire), walk.inside_done.load(Acquire)),
            (0, 0, 0, 0, false, 0),
            "the credit path reads and moves nothing the draws of the main command processor depend on"
        );
        // The failed mark is honored: a draw at or after a refused one is refused by name.
        stream.failed.store(draw << 8 | (StampRefusal::StreamChanged as u64 + 1), Release);
        assert_eq!(walk_clip(&cell, [draw].into_iter(), Past::No), Err(StampRefusal::StreamChanged));
    });
}

/// Fake write facts: per draw packet (or per packet and first caller), with a default for the others. Every key
/// asked is kept.
#[derive(Default)]
struct Facts {
    draws: std::collections::HashMap<u64, DrawWrites>,
    keyed: std::collections::HashMap<(u64, u64), DrawWrites>,
    others_zero: bool,
    complete: AtomicU64,
    epoch: AtomicU64,
    seen: Mutex<Vec<DrawKey>>,
}

/// A draw that writes nothing at all: no binding, no target, and no store through an address.
fn quiet() -> DrawWrites { DrawWrites { no_address_stores: true, ..DrawWrites::default() } }

impl reach::WriteFacts for Facts {
    fn epoch(&self) -> u64 { self.epoch.load(Acquire) }

    fn fill(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> bool {
        assert_eq!(epoch, self.epoch());
        self.seen.lock().push(*key);
        if let Some(writes) = self.keyed.get(&(key.packet, key.callers[0])) { *out = writes.clone(); return true; }
        match self.draws.get(&key.packet) {
            Some(writes) => { *out = writes.clone(); true }
            None if self.others_zero => { *out = quiet(); true }
            None => false,
        }
    }
    fn complete_through(&self, _queue: u32) -> u64 { self.complete.load(Relaxed) }
}

fn install(facts: Facts) -> Arc<Facts> {
    let facts = Arc::new(facts);
    install_shared(&facts);
    facts
}
fn install_shared(facts: &Arc<Facts>) { reach::install(Some(Arc::clone(facts) as Arc<dyn reach::WriteFacts>)); }

/// Every draw writes nothing and every earlier submission is proven complete: the draws of refused, dropped and
/// compute entries (listed in no trail) block nothing, so a test about something else sees only its own refusal.
fn all_complete() { install(Facts { others_zero: true, complete: AtomicU64::new(u64::MAX), ..Facts::default() }); }

fn writes_through(slot: u8, range: Range<u64>) -> DrawWrites {
    let mut writes = quiet();
    writes.write_bits[1] = 1 << slot;
    writes.bindings.push(WritableBinding { stage: 1, slot, range });
    writes
}

#[test]
fn stamp_7b33_lookup_and_credit_use_pinned_facts() {
    rig(|rig| {
        reach::install(None);
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let first = cb.draw();
        let second = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let absent = whole(&cb, &resolved);
        let facts = install(Facts { others_zero: true, epoch: AtomicU64::new(5), ..Facts::default() });
        let pinned = whole(&cb, &resolved);
        let reads = reach::PIN_READS.with(Cell::get);
        assert_eq!(absent.at(first), Ok(1));
        assert_eq!(absent.at(second), Err(StampRefusal::ShaderWriteUnknown));
        assert_eq!(absent.credit_at(second), Err(StampRefusal::ShaderWriteUnknown));
        reach::install(None);
        assert_eq!(pinned.at(second), Ok(1));
        assert_eq!(pinned.credit_at(second), Ok(1));
        let compute = rig.cb(1);
        compute.raw(&write_data(rig.base + 0xe000));
        fold_on(COMPUTE, 1, &[compute.entry()]);
        assert_eq!(pinned.at(second), Err(StampRefusal::ShaderWriteUnknown));
        facts.complete.store(1, Relaxed);
        assert_eq!(pinned.at(second), Ok(1));
        assert_eq!(pinned.credit_at(second), Ok(1));
        facts.epoch.store(6, Release);
        assert_eq!(pinned.at(second), Err(StampRefusal::ShaderWriteUnknown));
        assert_eq!(pinned.credit_at(second), Err(StampRefusal::ShaderWriteUnknown));
        assert_eq!(reach::PIN_READS.with(Cell::get), reads);
    });
}

/// A stand-in for C2-W's provider in the key-map window slot (the real one is tested over a real key map in
/// `c2w::writes`): it answers every key with `answer` and counts every call into it.
struct Ba {
    epoch: AtomicU64,
    answer: Mutex<Result<DrawWrites, reach::FillRefusal>>,
    calls: AtomicU64,
}

impl Ba {
    fn new(epoch: u64, answer: Result<DrawWrites, reach::FillRefusal>) -> Arc<Self> {
        Arc::new(Self { epoch: AtomicU64::new(epoch), answer: Mutex::new(answer), calls: AtomicU64::new(0) })
    }
}

impl reach::WriteFacts for Ba {
    fn epoch(&self) -> u64 {
        self.calls.fetch_add(1, Relaxed);
        self.epoch.load(Acquire)
    }

    fn fill(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> bool {
        self.fill_checked(key, epoch, out).is_ok()
    }

    fn fill_checked(&self, _key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Result<(), reach::FillRefusal> {
        self.calls.fetch_add(1, Relaxed);
        if epoch != self.epoch.load(Acquire) { return Err(reach::FillRefusal::Unknown); }
        let answer = self.answer.lock().clone()?;
        *out = answer;
        Ok(())
    }

    fn complete_through(&self, _queue: u32) -> u64 { 0 }
}

/// Arms the key-map window with `facts` and clears it again when dropped.
struct BaWindow;

impl BaWindow {
    fn arm(epoch: u64, facts: Option<Arc<Ba>>) -> Self {
        crate::gpu::native_pass::packet::keymap::arm_window_fixture(epoch, facts.map(|facts| facts as Arc<dyn reach::WriteFacts>));
        Self
    }
}

impl Drop for BaWindow {
    fn drop(&mut self) { crate::gpu::native_pass::packet::keymap::clear_window_fixture(); }
}

/// Two draws in a closed-clip buffer and the walk pinned now: the second has the first ordered before it.
fn ba_walk(rig: &Rig) -> (Cb<'_>, u64, u64, Vec<Resolved>) {
    let cb = rig.cb(0);
    cb.clear();
    cb.set(0x204, CLOSED);
    let first = cb.draw();
    let second = cb.draw();
    let resolved = fold(1, &[cb.entry()]);
    (cb, first, second, resolved)
}

#[test]
fn stamp_7b36_a_draw_the_provider_confirms_and_that_overlaps_nothing_passes() {
    rig(|rig| {
        // The facts slot holds all-zero (the rig's default); only the window's provider is told the binding.
        let (cb, _first, second, resolved) = ba_walk(rig);
        let elsewhere = rig.base + 0xe000..rig.base + 0xe100;
        let ba = Ba::new(E, Ok(writes_through(2, elsewhere)));
        let _window = BaWindow::arm(E, Some(Arc::clone(&ba)));
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at_counted(second, false, false)), Ok(1));
        assert_eq!(cell.credit_at(second), Ok(1));
        assert!(ba.calls.load(Relaxed) != 0, "the pinned source is the window's provider");
    });
}

#[test]
fn stamp_7b36_a_confirmed_write_over_what_is_reread_refuses_with_the_overlap_refusal() {
    rig(|rig| {
        let (cb, _first, second, resolved) = ba_walk(rig);
        // All-zero would accept; the window's provider says the draw writes the command buffer's own words.
        let ba = Ba::new(E, Ok(writes_through(0, cb.begin + 8..cb.begin + 12)));
        let _window = BaWindow::arm(E, Some(ba));
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at_counted(second, false, false)), Err("shader_write_unknown"));
        assert_eq!(named(whole(&cb, &resolved).credit_at(second)), Err("shader_write_unknown"));
        assert_eq!(row("unstamped_shader_write_unknown"), Some(1));
    });
}

#[test]
fn stamp_7b36_an_absent_or_unarmed_provider_refuses_shader_write_unknown() {
    rig(|rig| {
        let (cb, first, second, resolved) = ba_walk(rig);
        // No window and no facts: today's answer.
        reach::install(None);
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at_counted(first, false, false)), Ok(1));
        assert_eq!(named(cell.at_counted(second, false, false)), Err("shader_write_unknown"));
        // A window with no provider (C2-W off at boot): refuses even though an all-zero source is installed.
        reach::install_all_zero();
        let _window = BaWindow::arm(E, None);
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(second)), Err("shader_write_unknown"));
        assert_eq!(named(cell.credit_at(second)), Err("shader_write_unknown"));
    });
}

#[test]
fn stamp_7b36_a_provider_of_another_epoch_refuses_shader_write_unknown() {
    rig(|rig| {
        let (cb, _first, second, resolved) = ba_walk(rig);
        let ba = Ba::new(E + 1, Ok(quiet()));
        let _window = BaWindow::arm(E + 1, Some(Arc::clone(&ba)));
        assert_eq!(named(whole(&cb, &resolved).at(second)), Err("shader_write_unknown"));
        assert_eq!(ba.calls.load(Relaxed), 0, "a provider of another epoch is not asked");
        // Pinned in the right epoch, then replaced by a newer generation: refused at lookup and at credit.
        let ba = Ba::new(E, Ok(quiet()));
        let _window = BaWindow::arm(E, Some(Arc::clone(&ba)));
        let pinned = whole(&cb, &resolved);
        assert_eq!(pinned.at(second), Ok(1));
        ba.epoch.store(E + 1, Release);
        assert_eq!(named(pinned.at(second)), Err("shader_write_unknown"));
        assert_eq!(named(pinned.credit_at(second)), Err("shader_write_unknown"));
    });
}

#[test]
fn stamp_7b36_an_unproven_binding_range_refuses_by_its_own_name() {
    rig(|rig| {
        let (cb, _first, second, resolved) = ba_walk(rig);
        let ba = Ba::new(E, Err(reach::FillRefusal::BindingRange));
        let _window = BaWindow::arm(E, Some(ba));
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at_counted(second, false, false)), Err("binding_range_unproven"));
        assert_eq!(named(whole(&cb, &resolved).credit_at(second)), Err("binding_range_unproven"));
        assert_eq!(row("unstamped_binding_range_unproven"), Some(1));
        assert_eq!(row("unstamped_shader_write_unknown"), Some(0));
        assert_eq!(StampRefusal::BindingRangeUnproven.name(), "binding_range_unproven");
    });
}

#[test]
fn stamp_7b36_stamp_off_makes_no_call_into_the_provider() {
    rig(|rig| {
        let (cb, _first, _second, _resolved) = ba_walk(rig);
        let ba = Ba::new(E, Ok(quiet()));
        let _window = BaWindow::arm(E, Some(Arc::clone(&ba)));
        let prepared = prepare(GFX, &[cb.entry()]);
        // Positive control: with the stamp on, the apply pins the window's provider.
        apply(1, &prepared, &Default::default());
        let on = ba.calls.load(Relaxed);
        assert!(on != 0, "the counter sees the provider");
        stop();
        let (reads, calls) = (reach::PIN_READS.with(Cell::get), ba.calls.load(Relaxed));
        let off = prepare(GFX, &[cb.entry()]);
        apply(2, &off, &Default::default());
        assert_eq!((reach::PIN_READS.with(Cell::get), ba.calls.load(Relaxed)), (reads, calls));
    });
}

#[test]
fn stamp_an_earlier_draw_with_a_shader_is_shader_write_unknown_until_facts_exist() {
    rig(|rig| {
        reach::install(None);
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let first = cb.draw();
        let second = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at_counted(first, false, false)), Ok(1), "no draw is ordered before the first one");
        assert_eq!(named(cell.at_counted(second, false, false)), Err("shader_write_unknown"));
        assert_eq!(row("unstamped_shader_write_unknown"), Some(1));
        assert_eq!(StampRefusal::ShaderWriteUnknown.name(), "shader_write_unknown");
        // The source knows the draw but not the one before it: still unknown, and it says which it asked for.
        install(Facts { draws: [(second, DrawWrites::default())].into(), ..Facts::default() });
        assert_eq!(named(whole(&cb, &resolved).at(second)), Err("shader_write_unknown"));
        // A dispatch counts as a draw.
        arm(E, true);
        let dispatch = rig.cb(1);
        dispatch.clear();
        dispatch.set(0x204, CLOSED);
        dispatch.raw(&[pm4_hdr(cmd::op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 1]);
        let after = dispatch.draw();
        let resolved = fold(2, &[dispatch.entry()]);
        reach::install(None);
        assert_eq!(named(whole(&dispatch, &resolved).at(after)), Err("shader_write_unknown"));
    });
}

#[test]
fn stamp_filled_facts_with_zero_write_bits_are_proven_none_and_stamp() {
    rig(|rig| {
        install(Facts { others_zero: true, ..Facts::default() });
        let cb = rig.cb(0);
        cb.clear();
        cb.clip_block(CLOSED);
        let first = cb.draw();
        let second = cb.draw();
        let third = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let first_cell = whole(&cb, &resolved);
        assert_eq!([first, second, third].map(|draw| named(first_cell.at_counted(draw, false, false))), [Ok(1), Ok(1), Ok(1)]);
        assert_eq!(row("stamped"), Some(3));
        assert_eq!(row("unstamped_shader_write_unknown"), Some(0));
        assert_eq!(row("shader_reach_lookups"), Some(3), "none, one and two earlier draws");
        assert!(row_f("shader_reach_us").is_some());
        // A later entry's draw has the earlier entry's draws ordered before it.
        let later = rig.cb(1);
        let inherits = later.draw();
        let resolved = fold(2, &[later.entry()]);
        assert_eq!(named(cell(&resolved, 0, later.begin..later.cursor()).at(inherits)), Ok(1));
        assert_eq!(row("shader_reach_lookups"), Some(6), "and three more");
    });
}

#[test]
fn stamp_a_writable_binding_over_what_is_reread_is_unknown_and_a_disjoint_one_is_proven_none() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let block = cb.clip_block(CLOSED);
        let first = cb.draw();
        let second = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = || whole(&cb, &resolved);
        let elsewhere = rig.base + 0xe000..rig.base + 0xe100;
        // Disjoint from the entry's words and the pair table.
        install(Facts { draws: [(first, writes_through(2, elsewhere.clone()))].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at_counted(second, false, false)), Ok(1));
        assert_eq!(row("shader_reach_lookups"), Some(1));
        // Over the pair table the walk's value came from.
        install(Facts { draws: [(first, writes_through(2, block.table + 4..block.table + 8))].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at_counted(second, false, false)), Err("shader_write_unknown"));
        // Over the command buffer's own words.
        install(Facts { draws: [(first, writes_through(0, cb.begin + 8..cb.begin + 12))].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Err("shader_write_unknown"));
        // A write bit with no recorded binding: the range is not known.
        let mut unbound = DrawWrites::default();
        unbound.write_bits[0] = 1;
        install(Facts { draws: [(first, unbound)].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Err("shader_write_unknown"));
        // A recorded binding with no write bit writes nothing.
        let mut idle = writes_through(2, block.table..block.table + 8);
        idle.write_bits = [0; reach::STAGES];
        install(Facts { draws: [(first, idle)].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Ok(1));
        assert_eq!(row("unstamped_shader_write_unknown"), Some(1));
    });
}

#[test]
fn stamp_draws_emitted_through_the_hle_are_listed_too() {
    rig(|rig| {
        reach::install(None);
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let first = cb.hle(&[0xc003_2500, 0, 0, 0, 0]);
        let second = cb.hle(&[0xc003_2500, 0, 0, 0, 0]);
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(row("hle_runs").is_some_and(|runs| runs != 0), true);
        let cell = whole(&cb, &resolved);
        assert_eq!((named(cell.at(first)), named(cell.at(second))), (Ok(1), Err("shader_write_unknown")));
        // Too many for the list: the list is lost and the lookup refuses even with a source that knows every draw.
        reach::install_all_zero();
        arm(E, true);
        let many = rig.cb(1);
        many.clear();
        many.set(0x204, CLOSED);
        for _ in 0..DRAWS + 1 { many.hle(&[0xc003_2500, 0, 0, 0, 0]); }
        let last = many.draw();
        let resolved = fold(1, &[many.entry()]);
        assert_eq!(named(whole(&many, &resolved).at(last)), Err("shader_write_unknown"));
    });
}

#[test]
fn stamp_dispatches_and_older_draws_block_until_the_source_proves_them_complete() {
    rig(|rig| {
        // A compute queue's dispatch is listed in no trail.
        let compute = rig.cb(0);
        compute.raw(&[pm4_hdr(cmd::op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0]);
        fold_on(COMPUTE, 1, &[compute.entry()]);
        let cb = rig.cb(1);
        cb.clear();
        cb.set(0x204, CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let facts = install(Facts { others_zero: true, ..Facts::default() });
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(draw)), Err("shader_write_unknown"), "every draw is zero-bit, the dispatch has no facts");
        facts.complete.store(1, Relaxed);
        assert_eq!(named(cell.at(draw)), Ok(1), "the compute submission is proven complete");
        // Earlier entries of the graphics queue are skipped once their submission is complete.
        arm(E, true);
        let (older, newer) = (rig.cb(2), rig.cb(3));
        older.clear();
        older.set(0x204, CLOSED);
        older.draw();
        let inherits = newer.draw();
        let resolved = fold(1, &[older.entry()]);
        let second = fold(2, &[newer.entry()]);
        drop(resolved);
        let facts = install(Facts { others_zero: true, ..Facts::default() });
        let cell = cell_of(&second, newer.begin..newer.cursor());
        let before = row("shader_reach_lookups").unwrap();
        assert_eq!(named(cell.at(inherits)), Ok(1));
        assert_eq!(row("shader_reach_lookups"), Some(before + 1), "the older submission's draw is asked about");
        facts.complete.store(1, Relaxed);
        let before = row("shader_reach_lookups").unwrap();
        assert_eq!(named(cell.at(inherits)), Ok(1));
        assert_eq!(row("shader_reach_lookups"), Some(before), "and not once it is complete");
    });
}

/// A compute submission applied after a graphics entry was folded can still be ordered before that entry's draw
/// (a label wait the fold does not see). The check looks at every submission not yet proven complete when the
/// draw is looked up, not at the ones the entry's stream knew when it was made.
#[test]
fn stamp_a_compute_submission_applied_after_the_entry_blocks_its_draw_until_proven_complete() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let facts = install(Facts { others_zero: true, ..Facts::default() });
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(draw)), Ok(1), "nothing else has run yet, and the draw is the first");
        // The dispatch is applied after the entry's stream was made. It has no facts and is not complete.
        let compute = rig.cb(1);
        compute.raw(&[pm4_hdr(cmd::op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0]);
        fold_on(COMPUTE, 1, &[compute.entry()]);
        assert_eq!(named(cell.at(draw)), Err("shader_write_unknown"), "the dispatch may be ordered before the draw");
        // A source that proves nothing about the compute queue's submission keeps it blocked, and one that proves it complete frees the draw.
        facts.complete.store(1, Relaxed);
        assert_eq!(named(cell.at(draw)), Ok(1), "the compute submission is proven complete");
        // A newer submission of the same queue blocks again until it is proven complete.
        let newer = rig.cb(2);
        newer.raw(&[pm4_hdr(cmd::op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0]);
        fold_on(COMPUTE, 2, &[newer.entry()]);
        assert_eq!(named(cell.at(draw)), Err("shader_write_unknown"));
        facts.complete.store(2, Relaxed);
        assert_eq!(named(cell.at(draw)), Ok(1));
        // Nothing carries into the next window: a new arm drops what the last one listed.
        arm(E, true);
        let fresh = rig.cb(3);
        fresh.clear();
        fresh.set(0x204, CLOSED);
        let again = fresh.draw();
        let resolved = fold(1, &[fresh.entry()]);
        install(Facts { others_zero: true, ..Facts::default() });
        assert_eq!(named(whole(&fresh, &resolved).at(again)), Ok(1));
    });
}

#[test]
fn stamp_counts_reach_unlisted_queue_refusals() {
    rig(|rig| {
        reach::install(None);
        let gfx = rig.cb(0);
        gfx.clear();
        gfx.set(0x204, CLOSED);
        let first = gfx.draw();
        let second = gfx.draw();
        let resolved = fold(1, &[gfx.entry()]);
        let before_compute = whole(&gfx, &resolved);

        let compute = rig.cb(1);
        compute.raw(&[pm4_hdr(cmd::op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0]);
        fold_on(COMPUTE, 1, &[compute.entry()]);
        assert_eq!(before_compute.at_counted(first, false, false), Err(StampRefusal::ShaderWriteUnknown));
        assert_eq!(before_compute.at_counted(second, false, false), Err(StampRefusal::ShaderWriteUnknown));

        let later = rig.cb(2);
        let draw = later.draw();
        let resolved = fold(2, &[later.entry()]);
        let after_compute = whole(&later, &resolved);
        assert_eq!(after_compute.at_counted(draw, false, false), Err(StampRefusal::ShaderWriteUnknown));
        install(Facts { complete: AtomicU64::new(1), ..Facts::default() });
        assert_eq!(whole(&later, &resolved).at_counted(draw, false, false), Ok(1));

        assert_eq!(row("unstamped_shader_write_unknown"), Some(3));
        assert_eq!(row("reach_unlisted_queue"), Some(2), "live and saved listings, but the second draw stops at missing facts");
        assert_eq!(row("reach_hop_cap"), Some(0));
    });
}

#[test]
fn stamp_counts_reach_hop_cap_refusals() {
    rig(|rig| {
        reach::install(None);
        let older = rig.cb(0);
        older.clear();
        older.set(0x204, CLOSED);
        older.draw();
        fold(1, &[older.entry()]);

        let hops = u64::from(REACH_HOPS);
        for sequence in 2..=hops + 1 {
            let quiet = rig.cb(1);
            quiet.raw(&[0x8000_0000]);
            fold(sequence, &[quiet.entry()]);
        }
        let newer = rig.cb(2);
        newer.clear();
        newer.set(0x204, CLOSED);
        let draw = newer.draw();
        let resolved = fold(hops + 2, &[newer.entry()]);
        assert_eq!(row("entries_refused"), Some(0));
        let cell = whole(&newer, &resolved);
        assert_eq!(cell.at_counted(draw, false, false), Err(StampRefusal::ShaderWriteUnknown));
        install(Facts { complete: AtomicU64::new(1), ..Facts::default() });
        assert_eq!(whole(&newer, &resolved).at_counted(draw, false, false), Ok(1), "the older draw is complete after exactly REACH_HOPS entries");

        assert_eq!(row("unstamped_shader_write_unknown"), Some(1));
        assert_eq!(row("shader_reach_lookups"), Some(0));
        assert_eq!(row("reach_hop_cap"), Some(1));
        assert_eq!(row("reach_unlisted_queue"), Some(0));
    });
}

fn cell_of(resolved: &[Resolved], span: Range<u64>) -> StampCell { cell(resolved, 0, span) }

// ---------------------------------------------------------------------------
// 7B.19: native check 5 (N1 to N5 and the minor items).

/// N1: work submitted before the arm is listed as unlisted until the source proves it complete.
#[test]
fn stamp_work_submitted_before_the_arm_blocks_until_proven_complete() {
    rig(|rig| {
        // Two graphics submissions and one compute submission were made before this arm.
        set_test_seeds(&[(GFX, 2), (COMPUTE, 1)]);
        arm(E, true);
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let first = cb.draw();
        let resolved = fold(3, &[cb.entry()]);
        let facts = install(Facts { others_zero: true, ..Facts::default() });
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(first)), Err("shader_write_unknown"), "even the first draw: older submissions may still be running");
        facts.complete.store(1, Relaxed);
        assert_eq!(named(cell.at(first)), Err("shader_write_unknown"), "the second graphics submission is not complete");
        facts.complete.store(2, Relaxed);
        assert_eq!(named(cell.at(first)), Ok(1));
        // Nothing carries into the next arm.
        set_test_seeds(&[]);
        arm(E, true);
        let fresh = rig.cb(1);
        fresh.clear();
        fresh.set(0x204, CLOSED);
        let again = fresh.draw();
        let resolved = fold(1, &[fresh.entry()]);
        install(Facts { others_zero: true, ..Facts::default() });
        assert_eq!(named(whole(&fresh, &resolved).at(again)), Ok(1));
    });
}

/// N1: a submission prepared before the arm (epoch 0) and applied after it is listed too.
#[test]
fn stamp_a_submission_prepared_before_the_arm_and_applied_after_it_blocks() {
    rig(|rig| {
        let (compute, gfx) = (rig.cb(0), rig.cb(1));
        compute.raw(&[pm4_hdr(cmd::op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0]);
        gfx.raw(&[pm4_hdr(cmd::op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0]);
        let (compute_entry, gfx_entry) = (compute.entry(), gfx.entry());
        stop();
        let early_compute = prepare(COMPUTE, &[compute_entry]);
        let early_gfx = prepare(GFX, &[gfx_entry]);
        arm(E, true);
        apply_entries(5, &early_compute);
        apply_entries(6, &early_gfx);
        let cb = rig.cb(2);
        cb.clear();
        cb.set(0x204, CLOSED);
        let draw = cb.draw();
        let resolved = fold(7, &[cb.entry()]);
        let facts = install(Facts { others_zero: true, complete: AtomicU64::new(5), ..Facts::default() });
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(draw)), Err("shader_write_unknown"), "the graphics submission 6 is not complete");
        facts.complete.store(6, Relaxed);
        assert_eq!(named(cell.at(draw)), Ok(1));
    });
}

/// N2: a lookup made while the command processor is past a label wait or held refuses by name, and the refusal
/// is not sticky.
#[test]
fn stamp_a_lookup_past_a_label_wait_refuses() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.set(0x204, CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at_counted(draw, false, true)), Err("clip_stamp_past_wait"));
        assert_eq!(StampRefusal::PastWait.name(), "clip_stamp_past_wait");
        assert_eq!(row("unstamped_past_wait"), Some(1));
        assert_eq!(named(cell.at_counted(draw, false, false)), Ok(1), "not past a wait: the same draw stamps");
        assert_eq!(named(cell.at_counted(draw, true, true)), Err("clip_stamp_past_wait"), "a worker too");
        assert_eq!(row("unstamped_past_wait"), Some(2));
        assert_eq!(row("stamped"), Some(1));
    });
}

/// N2: a compute entry that writes memory and holds no dispatch is a listed writer.
#[test]
fn stamp_a_compute_entry_with_memory_writes_and_no_dispatch_is_listed() {
    rig(|rig| {
        let compute = rig.cb(0);
        compute.raw(&write_data(rig.base + 0xe000));
        fold_on(COMPUTE, 1, &[compute.entry()]);
        let cb = rig.cb(1);
        cb.clear();
        cb.set(0x204, CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let facts = install(Facts { others_zero: true, ..Facts::default() });
        let cell = whole(&cb, &resolved);
        assert_eq!(named(cell.at(draw)), Err("shader_write_unknown"), "the compute write may be ordered before the draw");
        facts.complete.store(1, Relaxed);
        assert_eq!(named(cell.at(draw)), Ok(1));
        // An entry with a label release that carries no data writes nothing and is not listed.
        arm(E, true);
        let quiet_cb = rig.cb(2);
        quiet_cb.raw(&release_mem(rig.base + 0xe100, 0));
        fold_on(COMPUTE, 1, &[quiet_cb.entry()]);
        let later = rig.cb(3);
        later.clear();
        later.set(0x204, CLOSED);
        let after = later.draw();
        let resolved = fold(1, &[later.entry()]);
        install(Facts { others_zero: true, ..Facts::default() });
        assert_eq!(named(whole(&later, &resolved).at(after)), Ok(1));
    });
}

fn private_draw() -> Vec<u32> {
    // [DS_MAGIC, operation, count, address lo, hi, ids lo, hi, instances, initiator]
    vec![pm4_hdr(cmd::op::NOP, 9, false), cmd::DS_MAGIC, cmd::pop::DRAW_INDEX_MULTI_INSTANCED, 1, 0, 0, 0, 0, 1, 0]
}

/// N3: the private DRAW_INDEX_MULTI_INSTANCED is a draw: listed, raw or emitted.
#[test]
fn stamp_the_private_multi_instanced_draw_is_listed() {
    rig(|rig| {
        reach::install(None);
        let raw = rig.cb(0);
        raw.clear();
        raw.set(0x204, CLOSED);
        raw.raw(&private_draw());
        let after = raw.draw();
        let resolved = fold(1, &[raw.entry()]);
        assert_eq!(named(whole(&raw, &resolved).at(after)), Err("shader_write_unknown"), "a raw walk names it");
        arm(E, true);
        reach::install(None);
        let emitted = rig.cb(1);
        emitted.clear();
        emitted.set(0x204, CLOSED);
        emitted.hle(&private_draw());
        let after = emitted.draw();
        let resolved = fold(1, &[emitted.entry()]);
        assert_eq!(row("hle_runs").is_some_and(|runs| runs != 0), true);
        assert_eq!(named(whole(&emitted, &resolved).at(after)), Err("shader_write_unknown"), "the emit records it");
        // A private marker is still write-free.
        arm(E, true);
        reach::install(None);
        let marker = rig.cb(2);
        marker.clear();
        marker.set(0x204, CLOSED);
        marker.hle(&[pm4_hdr(cmd::op::NOP, 2, false), cmd::DS_MAGIC, cmd::pop::PUSH_MARKER, 0]);
        let after = marker.draw();
        let resolved = fold(1, &[marker.entry()]);
        assert_eq!(named(whole(&marker, &resolved).at(after)), Ok(1));
    });
}

/// N4: the same indirect buffer called twice gives two keys, and each gets its own facts.
#[test]
fn stamp_facts_are_asked_per_execution_not_per_packet_address() {
    rig(|rig| {
        let (cb, target) = (rig.cb(0), rig.cb(1));
        let inner = target.draw();
        let size = words_of(&target);
        cb.clear();
        cb.set(0x204, CLOSED);
        let (first_call, second_call) = (cb.hle(&jump(target.begin, size, false)), cb.hle(&jump(target.begin, size, false)));
        let last = cb.draw();
        let resolved = fold(5, &[cb.entry()]);
        let cell = || whole(&cb, &resolved);
        // The second call's execution writes over the entry's own words; the first one's writes elsewhere.
        let facts = Arc::new(Facts {
            keyed: [((inner, second_call), writes_through(0, cb.begin..cb.begin + 8))].into(),
            others_zero: true,
            ..Facts::default()
        });
        install_shared(&facts);
        assert_eq!(named(cell().at(last)), Err("shader_write_unknown"));
        let seen = facts.seen.lock().clone();
        let inner_keys: Vec<&DrawKey> = seen.iter().filter(|key| key.packet == inner).collect();
        assert_eq!(inner_keys.len(), 2, "one key per execution of the packet");
        assert_ne!(inner_keys[0], inner_keys[1]);
        let callers: Vec<u64> = inner_keys.iter().map(|key| key.callers[0]).collect();
        assert!(callers.contains(&first_call) && callers.contains(&second_call));
        assert!(inner_keys.iter().all(|key| key.depth == 1 && key.sequence == 5 && key.entry == 0));
        // The first call alone is disjoint.
        let facts = Arc::new(Facts {
            keyed: [((inner, first_call), writes_through(0, rig.base + 0xe000..rig.base + 0xe100))].into(),
            others_zero: true,
            ..Facts::default()
        });
        install_shared(&facts);
        assert_eq!(named(cell().at(last)), Ok(1));
    });
}

/// N4: the submission sequence and the entry are part of the key.
#[test]
fn stamp_the_key_names_the_submission_and_the_entry() {
    rig(|rig| {
        let (older, newer) = (rig.cb(0), rig.cb(1));
        older.clear();
        older.set(0x204, CLOSED);
        let old_draw = older.draw();
        let new_draw = newer.draw();
        let late = newer.draw();
        let resolved = fold(4, &[older.entry()]);
        drop(resolved);
        let resolved = fold(5, &[newer.entry()]);
        let facts = Arc::new(Facts { others_zero: true, ..Facts::default() });
        install_shared(&facts);
        let cell = cell_of(&resolved, newer.begin..newer.cursor());
        let _ = cell.at(late);
        let seen = facts.seen.lock().clone();
        let find = |packet: u64| seen.iter().find(|key| key.packet == packet).copied();
        let (own, before) = (find(new_draw).unwrap(), find(old_draw).unwrap());
        assert_eq!((own.sequence, own.entry, own.ordinal, own.depth), (5, 0, 0, 0));
        assert_eq!((before.sequence, before.entry, before.ordinal, before.depth), (4, 0, 0, 0));
    });
}

/// N5: the draw's own targets are ranges the lookup rereads; a target over a table is unknown, a disjoint one is not.
#[test]
fn stamp_a_target_range_over_a_pair_table_is_unknown() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let block = cb.clip_block(CLOSED);
        let (first, second) = (cb.draw(), cb.draw());
        let resolved = fold(1, &[cb.entry()]);
        let cell = || whole(&cb, &resolved);
        let target = |range: Range<u64>| DrawWrites { targets: vec![range], ..quiet() };
        install(Facts { draws: [(first, target(rig.base + 0xe000..rig.base + 0xe100))].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Ok(1), "a target elsewhere");
        install(Facts { draws: [(first, target(block.table..block.table + 8))].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Err("shader_write_unknown"), "a target over the table the clip word came from");
        install(Facts { draws: [(first, target(cb.begin + 4..cb.begin + 8))].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Err("shader_write_unknown"), "a target over the entry's own words");
        // An empty range cannot be told from a lost one.
        install(Facts { draws: [(first, target(rig.base + 0xe000..rig.base + 0xe000))].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Err("shader_write_unknown"));
    });
}

/// N5: without the no-address-stores flag a draw may store anywhere, whatever bindings it lists.
#[test]
fn stamp_a_draw_without_the_no_address_stores_flag_is_unknown() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.clip_block(CLOSED);
        let (first, second) = (cb.draw(), cb.draw());
        let resolved = fold(1, &[cb.entry()]);
        let cell = || whole(&cb, &resolved);
        install(Facts { draws: [(first, DrawWrites::default())].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Err("shader_write_unknown"), "zero write bits and no flag");
        let mut bound = writes_through(2, rig.base + 0xe000..rig.base + 0xe100);
        bound.no_address_stores = false;
        install(Facts { draws: [(first, bound)].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Err("shader_write_unknown"), "a disjoint binding and no flag");
        install(Facts { draws: [(first, quiet())].into(), others_zero: true, ..Facts::default() });
        assert_eq!(named(cell().at(second)), Ok(1), "the flag set");
    });
}

/// Minor: a CONTEXT_STATE operation above 3 is not a known operation: the value and the stack are lost.
#[test]
fn stamp_a_context_op_above_three_is_lost_by_name() {
    rig(|rig| {
        for (k, operation) in [4u32, 0x7f, 0x0100_0001].into_iter().enumerate() {
            arm(E, true);
            let cb = rig.cb(k as u64);
            cb.clear();
            cb.set(0x204, CLOSED);
            cb.op(1);
            cb.raw(&[pm4_hdr(cmd::op::NOP, 3, false), cmd::DS_MAGIC, cmd::pop::CONTEXT_STATE, operation]);
            let draw = cb.draw();
            cb.op(2);
            let popped = cb.draw();
            let resolved = fold(1, &[cb.entry()]);
            let cell = whole(&cb, &resolved);
            assert_eq!(named(cell.at(draw)), Err("clip_stamp_context_op"), "operation {operation:#x}");
            assert_eq!(named(cell.at(popped)), Err("clip_stamp_context_op"), "the stack is lost with it");
        }
        assert_eq!(StampRefusal::ContextOp.name(), "clip_stamp_context_op");
        // Operations 0 to 3 are unchanged.
        arm(E, true);
        let cb = rig.cb(5);
        cb.clear();
        cb.set(0x204, CLOSED);
        cb.op(1);
        cb.op(2);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(named(whole(&cb, &resolved).at(draw)), Ok(1));
    });
}

/// Minor: a 0x9F pair whose offset word has bits above the register index is refused, not masked.
#[test]
fn stamp_a_0x9f_pair_with_high_offset_bits_is_refused() {
    use super::indirect::{BlockRefusal, read_block};
    rig(|rig| {
        let table = rig.base + 0xc400;
        let packet = rig.base + 0x4000;
        let span = rig.base + 0x4000..rig.base + 0x4400;
        put32(table, 0x0001_0204);
        put32(table + 4, CLOSED);
        let mut out = Vec::new();
        assert_eq!(read_block(packet, block_words(table, 1), span.clone(), &mut out), Err(BlockRefusal::Offset));
        assert_eq!(BlockRefusal::Offset.code(), 9);
        assert_eq!(super::indirect::code_name(BlockRefusal::Offset.code()), "offset");
        put32(table, 0x204);
        out.clear();
        assert!(read_block(packet, block_words(table, 1), span, &mut out).is_ok());
        // Through the fold: the block is unknown by name and no clip word is taken from it.
        let cb = rig.cb(0);
        cb.clear();
        let mut block = cb.block();
        cb.pair_with(&mut block, 0x0001_0204, CLOSED, None);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        assert_eq!(named(whole(&cb, &resolved).at(draw)), Err("clip_stamp_block_offset"));
    });
}

/// N2 (held runs): a lookup made on a worker command processor that records a chunk of a held or gated run
/// refuses by its own name, on the compare path and on the credit path, and it is not sticky.
#[test]
fn stamp_a_lookup_in_a_held_or_gated_run_refuses_by_name() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        cb.clip_block(CLOSED);
        let draw = cb.draw();
        let resolved = fold(1, &[cb.entry()]);
        let cell = whole(&cb, &resolved);
        assert_eq!(StampRefusal::HeldRun.name(), "clip_stamp_held_run");
        assert_eq!(named(cell.at_counted(draw, true, Past::HeldRun)), Err("clip_stamp_held_run"));
        assert_eq!(row("unstamped_held_run"), Some(1));
        assert_eq!(row("unstamped_past_wait"), Some(0), "its own row, not the main processor's");
        assert_eq!(walk_clip(&cell, [draw].into_iter(), Past::HeldRun), Err(StampRefusal::HeldRun));
        assert_eq!(walk_clip(&cell, [draw].into_iter(), Past::Wait), Err(StampRefusal::PastWait));
        assert_eq!(named(cell.at_counted(draw, true, Past::No)), Ok(1), "not sticky");
        assert_eq!(walk_clip(&cell, [draw].into_iter(), Past::No), Ok(1));
        assert_eq!(row("stamped"), Some(1));
    });
}

/// N2 (replay): a graphics submission that was enqueued and never applied (replay's `enqueue`) is listed as
/// unlisted until the source proves it complete.
#[test]
fn stamp_a_graphics_sequence_gap_lists_the_missing_submissions() {
    rig(|rig| {
        let facts = install(Facts { others_zero: true, complete: AtomicU64::new(1), ..Facts::default() });
        let first = rig.cb(0);
        first.clear();
        first.set(0x204, CLOSED);
        first.draw();
        fold(1, &[first.entry()]);
        // Submission 2 never reached `apply`.
        let next = rig.cb(1);
        next.clear();
        next.set(0x204, CLOSED);
        let draw = next.draw();
        let resolved = fold(3, &[next.entry()]);
        let cell = whole(&next, &resolved);
        assert_eq!(named(cell.at(draw)), Err("shader_write_unknown"), "submission 2 is not complete");
        facts.complete.store(2, Relaxed);
        assert_eq!(named(cell.at(draw)), Ok(1));
    });
}

/// N2 (replay): starting a replay stops the stamp, whose submitted counts replay's `enqueue` moves without an apply.
#[test]
fn stamp_replay_start_stops_the_stamp() {
    let source = include_str!("../../../replay.rs");
    let (_, body) = source.split_once("pub fn start(").expect("replay::start");
    let body = body.split("\npub fn ").next().unwrap().replace("\r\n", "\n");
    assert!(body.contains("report::stop_stamp_for_replay()"), "replay::start must stop the stamp");
    rig(|_| {
        crate::gpu::native_pass::report::stop_stamp_for_replay();
        assert_eq!(epoch(), 0);
    });
}

/// CONTEXT_CONTROL (PM4 IT_CONTEXT_CONTROL 0x28): payload dword 0 is the load control (enable bits), dword 1 the
/// shadow control. With shadowing on (any shadow bit), later SET packets also write the shadow memory.
#[test]
fn stamp_context_control_with_a_shadow_bit_refuses_by_name() {
    let context_control = |load: u32, shadow: Option<u32>| {
        let mut words = vec![pm4_hdr(cmd::op::CONTEXT_CONTROL, if shadow.is_some() { 2 } else { 1 }, false), load];
        words.extend(shadow);
        words
    };
    // Load bits alone, or a shadow word with no bit set: nothing is shadowed.
    for (load, shadow) in [(0x8000_0001, Some(0)), (0, Some(0)), (0x8001_8003, Some(0))] {
        for hle in [true, false] {
            rig(|rig| {
                let cb = rig.cb(0);
                cb.clear();
                cb.set(0x204, CLOSED);
                let words = context_control(load, shadow);
                if hle { cb.hle(&words); } else { cb.raw(&words); }
                let draw = cb.draw();
                let resolved = fold(1, &[cb.entry()]);
                assert_eq!(named(whole(&cb, &resolved).at(draw)), Ok(1), "load {load:#x} shadow {shadow:?} hle {hle}");
            });
        }
    }
    // Any shadow bit (per-context state, global config, global uconfig, graphics SH, compute SH, update enable), or
    // a packet too short to say.
    for shadow in [Some(1), Some(1 << 1), Some(1 << 15), Some(1 << 16), Some(1 << 24), Some(1 << 31), Some(0xffff_ffff), None] {
        for hle in [true, false] {
            rig(|rig| {
                let cb = rig.cb(0);
                cb.clear();
                cb.set(0x204, CLOSED);
                let words = context_control(0x8000_0001, shadow);
                if hle { cb.hle(&words); } else { cb.raw(&words); }
                let draw = cb.draw();
                let resolved = fold(1, &[cb.entry()]);
                assert_eq!(named(whole(&cb, &resolved).at_counted(draw, false, false)), Err("clip_stamp_shadowing"), "shadow {shadow:?} hle {hle}");
                assert_eq!(row("unstamped_shadowing"), Some(1));
                assert_eq!(StampRefusal::Shadowing.name(), "clip_stamp_shadowing");
            });
        }
    }
}

/// The diagnostic's line, whole, if the row printed one.
fn diag_line() -> Option<String> {
    let mut out = String::new();
    render(&mut out, "K2", Some(6), E, 1);
    out.lines().find(|line| line.starts_with("NPASS CLIP_STAMP_DIAG")).map(str::to_string)
}

/// The CLIP_STAMP row with its timers dropped (they differ run to run).
fn counts_row() -> String {
    let mut out = String::new();
    render(&mut out, "K2", Some(6), E, 1);
    out.lines().filter(|line| line.starts_with("NPASS CLIP_STAMP ")).flat_map(|line| line.split(' '))
        .filter(|word| !word.contains("_us")).collect::<Vec<_>>().join(" ")
}

/// The legacy diagnostic row shows zero comparisons and leaves the scored counts alone.
#[test]
fn stamp_diag_changes_no_other_row() {
    let scenario = |diag: bool| {
        let mut seen = None;
        rig(|rig| {
            arm_diag(diag);
            reach::install(None);
            let cb = rig.cb(0);
            cb.clear();
            cb.set(0x204, CLOSED);
            let draws = [cb.draw(), cb.draw(), cb.draw()];
            let resolved = fold(1, &[cb.entry()]);
            let cell = whole(&cb, &resolved);
            let unknown = Err(StampRefusal::ShaderWriteUnknown);
            for (draw, expected) in draws.into_iter().zip([Ok(1), unknown, unknown]) {
                assert_eq!(cell.at_counted(draw, false, false), expected);
            }
            seen = Some((counts_row(), diag_line()));
        });
        seen.unwrap()
    };
    let (off_row, off_line) = scenario(false);
    let (on_row, on_line) = scenario(true);
    assert_eq!(off_line, None, "off: no line");
    assert!(on_line.is_some_and(|line| line.ends_with(" equal=0 differ=0")));
    assert_eq!(off_row, on_row);
    assert!(off_row.contains("stamped=1") && off_row.contains("unstamped_shader_write_unknown=2"), "{off_row}");
}

// ---------------------------------------------------------------------------
// Split timers (7B.56): count-only, per thread, behind the live epoch.

use split::Kind;

fn split_row_f64(name: &str) -> f64 {
    let mut out = String::new();
    render(&mut out, "K2", Some(6), E, 1);
    out.split_whitespace().find_map(|word| word.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
        .unwrap_or_else(|| panic!("no {name} in {out}"))
}

/// S1: every `begin_emit` is one call; one in 16 is sampled and the sample is the begin and finish parts together.
#[test]
fn split_7b56_emit_counts_with_calls() {
    rig(|rig| {
        let cb = rig.cb(0);
        cb.clear();
        let before = split::mine_total(Kind::Emit);
        for n in 1..=40u64 {
            cb.hle(&[pm4_hdr(cmd::op::SET_CONTEXT_REG, 2, false), 0x204, n as u32]);
        }
        let (calls, ticks, samples) = split::mine_total(Kind::Emit);
        assert_eq!(calls - before.0, 40);
        assert_eq!(samples - before.2, calls / split::EVERY - before.0 / split::EVERY);
        assert!(ticks > before.1);
        assert_eq!(row("emit_calls"), Some(calls));
        assert_eq!(row("emit_samples"), Some(samples));
        // A begin without its finish adds a call and no sample, and leaves no part for a later finish.
        let _ = begin_emit(E, cb.cb);
        let _ = begin_emit(E, cb.cb);
        assert_eq!(split::mine_total(Kind::Emit), (calls + 2, ticks, samples));
    });
}

/// S2: every patch of a live epoch is one call, whether or not it finds its generation.
#[test]
fn split_7b56_patch_counts_with_calls() {
    rig(|rig| {
        let cb = rig.cb(0);
        let before = split::mine_total(Kind::Patch);
        for n in 0..33u64 {
            patch_header(E, cb.begin + n * 4 % 64, sw::PatchField::Count, [n as u32, 0]);
        }
        let (calls, ticks, samples) = split::mine_total(Kind::Patch);
        assert_eq!(calls - before.0, 33);
        assert_eq!(samples - before.2, calls / split::EVERY - before.0 / split::EVERY);
        assert!(ticks > before.1);
        assert_eq!(row("patch_calls"), Some(calls));
        assert_eq!(row("patch_samples"), Some(samples));
    });
}

/// S3: every construct is one call and is timed.
#[test]
fn split_7b56_construct_counts_with_calls() {
    rig(|rig| {
        let before = split::mine_total(Kind::Construct).0;
        for k in 0..7 { rig.cb(k); }
        let (calls, ticks, _) = split::mine_total(Kind::Construct);
        assert_eq!(calls - before, 7);
        assert!(ticks > 0);
        assert_eq!(row("construct_calls"), Some(calls));
        let hooks = [row("constructs"), row("construct_calls")];
        assert_eq!(hooks[0], hooks[1], "the older construct count agrees with the split count");
    });
}

/// S4: every pass of the submit subscriber loop is one call.
#[test]
fn split_7b56_submit_hook_counts_with_calls() {
    rig(|_| {
        let mut ran = 0;
        for _ in 0..9 { submit_scope(|| ran += 1); }
        assert_eq!(ran, 9);
        let (calls, ticks, _) = split::mine_total(Kind::SubmitHook);
        assert_eq!(calls, 9);
        assert!(ticks > 0);
        assert_eq!(row("submit_hook_calls"), Some(9));
    });
}

/// S5: every clip hook of a live epoch is one call.
#[test]
fn split_7b56_clip_hook_counts_with_calls() {
    rig(|rig| {
        let cb = rig.cb(0);
        for _ in 0..5 { hook(E, crate::gpu::native_pass::clip::RESET, cb.encoder); }
        let (calls, ticks, _) = split::mine_total(Kind::ClipHook);
        assert_eq!(calls, 5);
        assert!(ticks > 0);
        assert_eq!(row("clip_hook_calls"), Some(5));
        assert_eq!(row("hooks"), Some(5), "the older hook count agrees with the split count");
    });
}

/// S6 and the row: the new keys come last, in order, and submit_all covers submit_total.
#[test]
fn split_7b56_row_appends_keys_last() {
    rig(|_| {
        let mut out = String::new();
        render(&mut out, "K2", Some(6), E, 1);
        let line = out.lines().next().unwrap();
        let keys = ["emit_calls", "emit_us", "emit_samples", "patch_calls", "patch_us", "patch_samples", "construct_calls",
            "construct_us", "submit_hook_calls", "submit_hook_us", "clip_hook_calls", "clip_hook_us", "submit_all_us",
            "split_slots_overflow", "precheck_calls", "precheck_deferred", "precheck_refused"];
        let mut at = line.find(" ue_bind_us=").unwrap().max(line.find(" pw_wait_linked=").unwrap());
        for key in keys {
            let found = line.find(&format!(" {key}=")).unwrap_or_else(|| panic!("no {key}: {line}"));
            assert!(found > at, "{key} out of order: {line}");
            at = found;
        }
        assert!(line.contains(&format!(" split_slots_overflow={} precheck_calls=", split::overflow())));
        assert!(line.rsplit_once(" precheck_refused=").is_some_and(|(_, last)| last.bytes().all(|b| b.is_ascii_digit())));
        assert!(split_row_f64("submit_all_us") >= split_row_f64("submit_total_us"));
        assert_eq!(row("split_slots_overflow"), Some(0));
    });
}

/// The stamp off (no live epoch) counts nothing, times nothing and does not even claim a slot.
#[test]
fn split_7b56_off_does_zero_work() {
    crate::mem::np12_unarmed_fixture(|base, _| {
        stop();
        let ran = std::thread::spawn(move || {
            for epoch in [0, E] {
                construct(epoch, base + 0x1000, base + 0x4000, base + 0x4400);
                let pin = begin_emit(epoch, base + 0x1000);
                finish_emit(pin, epoch, base + 0x1000, base + 0x4000, &[0xc003_2500, 0, 0, 0, 0]);
                patch_header(epoch, base + 0x4000, sw::PatchField::Address, [1, 2]);
                hook(epoch, crate::gpu::native_pass::clip::RESET, base + 0x8000);
            }
            let mut ran = 0;
            for _ in 0..3 { submit_scope(|| ran += 1); }
            let none = [Kind::Emit, Kind::Patch, Kind::Construct, Kind::SubmitHook, Kind::ClipHook];
            (ran, !split::claimed_here(), none.map(split::mine_total))
        }).join().unwrap();
        assert_eq!(ran.0, 3, "the subscribers still run");
        assert!(ran.1, "no slot claimed");
        let spawned_none = ran.2.iter().all(|sum| sum.0 == 0 && sum.1 == 0 && sum.2 == 0);
        assert!(spawned_none, "no counts: {:?}", ran.2);
    });
}

/// Sampled splits scale by 16: 160 calls take 10 samples; the report prints their cycles times 16.
#[test]
fn split_7b56_sampling_scales_by_sixteen() {
    rig(|_| {
        let before = split::mine_total(Kind::Emit);
        let mut sampled = 0;
        for _ in 0..160 {
            if split::tick(Kind::Emit) {
                split::sample(Kind::Emit, 1000);
                sampled += 1;
            }
        }
        assert_eq!(sampled, 10);
        let after = split::mine_total(Kind::Emit);
        assert_eq!((after.0 - before.0, after.1 - before.1, after.2 - before.2), (160, 10_000, 10));
        assert_eq!(split::EVERY, 16);
        let expected = after.1 as f64 * 16.0 * 1e6 / crate::gpu::threadcpu::tsc_hz();
        assert!((split_row_f64("emit_us") - expected).abs() < 0.06, "{} vs {expected}", split_row_f64("emit_us"));
        assert_eq!(row("emit_samples"), Some(after.2));
    });
}
