//! Tests of the native reader: no game, no GPU; a sparse memory and hand-built PM4 streams.

use super::effects::{Host, LabelBook, SparseHost};
use super::reader::Reader;
use super::regs::{CTX_BASE, Space};
use super::trace::{self, SharedBuf, TraceWriter};
use super::{Counts, FlipSink, QueueWindow, Skips, WindowEnd, name, render_rows};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use parking_lot::Mutex;
use std::sync::Arc;

mod agc_packets;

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

fn indirect(addr: u64, size: u32, chain: bool) -> Vec<u32> {
    pkt(op::INDIRECT_BUFFER, &[lo(addr), hi(addr), size | if chain { 1 << 20 } else { 0 }])
}

fn wait_eq(addr: u64, value: u32) -> Vec<u32> {
    pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo(addr), hi(addr), value, 0xFFFF_FFFF, 10])
}

fn write_label(addr: u64, value: u32) -> Vec<u32> {
    pkt(op::WRITE_DATA, &[5 << 8, lo(addr), hi(addr), value])
}

fn release(addr: u64, data: u64, data_sel: u32, int_sel: u32, ctx: u32) -> Vec<u32> {
    pkt(op::RELEASE_MEM, &[0x28 | (5 << 8), (data_sel << 29) | (int_sel << 24), lo(addr), hi(addr), lo(data), hi(data), ctx])
}

fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.iter().flatten().copied().collect()
}

struct Rig {
    host: Arc<SparseHost>,
    reader: Reader,
    next: u64,
    /// The register census lines (round R13, `regs::regdisp`: `reg_unlisted_0x0B008` ...) of the registers these streams write by the way. `run` moves them
    /// here, out of `reader.skips`, so the tests of the packets keep asserting their own names; the R13 tests below read them.
    registers: Skips,
}

impl Rig {
    fn new() -> Rig {
        Self::named("gpu-gfx", crate::gpu::GFX)
    }

    fn named(name: &str, queue: u32) -> Rig {
        let host = Arc::new(SparseHost::new());
        let reader = Reader::new(name, queue, queue != crate::gpu::GFX, host.clone(), Arc::new(LabelBook::default()));
        Rig { host, reader, next: BASE, registers: Skips::default() }
    }

    /// Places a buffer in memory (page aligned) and returns its address.
    fn place(&mut self, words: &[u32]) -> u64 {
        let at = self.next;
        self.host.put(at, words);
        self.next += (4 * words.len() as u64 + 0x1FFF) & !0xFFF;
        at
    }

    fn run(&mut self, words: &[u32]) {
        let at = self.place(words);
        self.reader.run(at, words.len() as u32);
        self.move_register_names();
    }

    fn move_register_names(&mut self) {
        let keys: Vec<_> = self.reader.skips.map.keys().filter(|(n, _)| super::regs::regdisp::is_census_name(n)).copied().collect();
        for k in keys {
            let c = self.reader.skips.map.remove(&k).unwrap_or(0);
            *self.registers.map.entry(k).or_insert(0) += c;
        }
    }

    fn counts(&self) -> Counts {
        self.reader.counts
    }

    fn skip(&self, n: &str) -> u64 {
        self.reader.skips.count(n)
    }
}

#[test]
fn set_base_of_index_1_sets_the_graphics_or_the_compute_base_by_the_shader_type_bit_and_another_index_makes_both_unknown() {
    let mut rig = Rig::new();
    let (draw, dispatch) = (BASE + 0x1000, BASE + 0x2000);
    // PAL: base_index 1 (patch_table_base) in bits 3:0, the address in bits 31:3 of the next word; header bit 1 is the shader type.
    let compute = |mut v: Vec<u32>| {
        v[0] |= 2;
        v
    };
    rig.run(&cat(&[pkt(op::SET_BASE, &[1, lo(draw), hi(draw)]), compute(pkt(op::SET_BASE, &[1, lo(dispatch), hi(dispatch)]))]));
    let s = rig.reader.state();
    assert_eq!((s.draw_indirect_base, s.dispatch_indirect_base), (draw, dispatch));
    assert_eq!(rig.reader.bases_unknown, 0);
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    // The port's own command library writes the dispatch base of the graphics ring as index 2 with the compute shader type
    // (`sceAgcDcbSetBaseIndirectArgs`): that pair sets the dispatch base, and the draw base stays.
    let mut rig2 = Rig::new();
    rig2.run(&cat(&[pkt(op::SET_BASE, &[1, lo(draw), hi(draw)]), compute(pkt(op::SET_BASE, &[2, lo(dispatch), hi(dispatch)]))]));
    let s2 = rig2.reader.state();
    assert_eq!((s2.draw_indirect_base, s2.dispatch_indirect_base, rig2.reader.bases_unknown), (draw, dispatch, 0));
    assert!(rig2.reader.skips.is_empty(), "{:?}", rig2.reader.skips);
    // Index 2 of the graphics shader type, the other indices of PAL's enum, and a reserved address bit: no base changes, both are unknown.
    for words in [[2, lo(draw + 0x100), hi(draw)], [6, lo(draw + 0x100), hi(draw)], [1, lo(draw + 0x100) | 1, hi(draw)], [0x11, lo(draw + 0x100), hi(draw)]] {
        let mut rig = Rig::new();
        rig.run(&cat(&[pkt(op::SET_BASE, &[1, lo(draw), hi(draw)]), pkt(op::SET_BASE, &words)]));
        assert_eq!((rig.reader.state().draw_indirect_base, rig.reader.bases_unknown), (draw, 3), "{words:?}");
        assert_eq!(rig.skip(name::SET_BASE_UNKNOWN), 1, "{words:?}");
        // The next SET_BASE of index 1 sets one of them and clears its mark.
        rig.run(&pkt(op::SET_BASE, &[1, lo(draw), hi(draw)]));
        assert_eq!(rig.reader.bases_unknown, 2);
    }
}

/// An EVENT_WRITE of an event that counts or dumps the samples that pass the depth tests or the pixel pipe's statistics (PAL `VGT_EVENT_TYPE`:
/// ZPASS_DONE 0x15 on gfx10, PIXEL_PIPE_STAT_CONTROL 0x38, _DUMP 0x39, _RESET 0x3a) is named once, with its type; every other event type
/// (the flushes, the end-of-pipe and timestamp events) is only counted, as before. The event type is bits 5:0 of the first payload dword
/// (PAL `PM4_ME_EVENT_WRITE`), the index bits above it do not change it.
#[test]
fn an_event_that_counts_occlusion_samples_is_named_with_its_type_and_every_other_event_is_not() {
    let mut rig = Rig::new();
    let dummy = BASE + 0x8_0000;
    for (event, index) in [(0x15u32, 1u32), (0x38, 0), (0x39, 0), (0x3a, 0)] {
        let words = if event & 0x3E == 0x38 { pkt(op::EVENT_WRITE, &[event | index << 8, lo(dummy), hi(dummy)]) } else { pkt(op::EVENT_WRITE, &[event | index << 8]) };
        rig.run(&words);
    }
    let mut named = std::collections::BTreeMap::new();
    rig.reader.skips.add_into(&mut named);
    let names: Vec<(&str, u64)> = named.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    assert_eq!(
        names,
        vec![("occlusion_event_no_address:0x15", 1), ("occlusion_event_unmodelled:0x15", 1), ("occlusion_event_unmodelled:0x38", 1), ("occlusion_event_unmodelled:0x39", 1), ("occlusion_event_unmodelled:0x3a", 1)]
    );
    assert_eq!(rig.counts().events, 4);
    // The types the walk crosses or times, and the types either side of the named ones.
    let mut other = Rig::new();
    for event in [0x04u32, 0x07, 0x0F, 0x10, 0x14, 0x16, 0x1D, 0x1F, 0x28, 0x2F, 0x30, 0x37, 0x3B] {
        other.run(&pkt(op::EVENT_WRITE, &[event | 4 << 8]));
    }
    assert!(other.reader.skips.is_empty(), "{:?}", other.reader.skips);
    assert_eq!(other.counts().events, 13);
}

#[test]
fn native_frame_every_opcode_class_is_counted() {
    let mut rig = Rig::new();
    let label = BASE + 0x8_0000;
    let src = BASE + 0x9_0000;
    let dst = BASE + 0x9_1000;
    rig.host.put(src, &[1, 2, 3, 4]);
    let stream = cat(&[
        pkt(op::NOP, &[0]),
        pkt(op::SET_CONTEXT_REG, &[0x10, 0xAAAA, 0xBBBB]),
        pkt(op::SET_SH_REG, &[0x20, 0xCCCC]),
        pkt(op::SET_UCONFIG_REG, &[0x30, 0xDDDD]),
        pkt(op::INDEX_TYPE, &[1]),
        pkt(op::INDEX_BASE, &[lo(BASE), hi(BASE)]),
        pkt(op::INDEX_BUFFER_SIZE, &[64]),
        pkt(op::NUM_INSTANCES, &[3]),
        pkt(op::SET_BASE, &[1, lo(BASE), hi(BASE)]),
        pkt(op::SET_BASE, &[1, lo(BASE), hi(BASE)]),
        // The eight draw forms and the private multi-instanced draw.
        pkt(op::DRAW_INDEX_2, &[0, 0, 0, 6, 0]),
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
        pkt(op::DRAW_INDEX_OFFSET_2, &[0, 0, 6, 0]),
        pkt(op::DRAW_INDEX_MULTI_AUTO, &[0, 0, 0]),
        pkt(op::DRAW_INDIRECT, &[0, 0, 0, 0]),
        pkt(op::DRAW_INDEX_INDIRECT, &[0, 0, 0, 0]),
        pkt(op::DRAW_INDIRECT_MULTI, &[0, 0, 0, 0, 0, 0, 0, 0]),
        pkt(op::DRAW_INDEX_INDIRECT_MULTI, &[0, 0, 0, 0, 0, 0, 0, 0]),
        private(pop::DRAW_INDEX_MULTI_INSTANCED, &[1, 0, 0, 0, 0, 1, 0]),
        pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1]),
        pkt(op::DISPATCH_INDIRECT, &[0, 0]),
        pkt(op::EVENT_WRITE, &[0x14]),
        pkt(op::ACQUIRE_MEM, &[0, 0, 0, 0, 0, 0, 0]),
        write_label(label, 7),
        release(label + 8, 9, 1, 0, 0),
        release(label + 16, 0, 3, 0, 0),
        release(label + 24, 0, 0, 2, 5),
        wait_eq(label, 7),
        pkt(op::COPY_DATA, &[(2) | (5 << 8), lo(src), hi(src), lo(dst), hi(dst)]),
        pkt(op::DMA_DATA, &[0, lo(src), hi(src), lo(dst + 0x100), hi(dst + 0x100), 16]),
        pkt(op::DMA_DATA, &[2 << 29, 0xAB, 0, lo(dst + 0x200), hi(dst + 0x200), 32]),
        private(pop::FLIP, &[1, 0, 0, 0, 0]),
        private(pop::PUSH_MARKER, &[0, 0x6968]),
        private(pop::POP_MARKER, &[]),
        private(pop::WORKLOADS_ACTIVE, &[0, 0]),
    ]);
    rig.run(&stream);
    let c = rig.counts();
    assert_eq!(c.draws, 9, "eight packet forms and the multi-instanced private draw");
    assert_eq!((c.draw_index_2, c.draw_index_auto, c.draw_index_offset_2, c.draw_multi_auto), (1, 1, 1, 1));
    assert_eq!((c.draw_indirect, c.draw_index_indirect, c.draw_indirect_multi, c.draw_index_indirect_multi, c.draw_multi_instanced), (1, 1, 1, 1, 1));
    assert_eq!(c.indirect_draws, 4);
    assert_eq!((c.dispatches, c.indirect_dispatches), (2, 1));
    assert_eq!(c.events, 2);
    assert_eq!(c.write_data, 1);
    assert_eq!(c.release_mem, 3);
    assert_eq!(c.timestamps, 1);
    assert_eq!(c.eop_interrupts, 1);
    assert_eq!(rig.host.eops.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(rig.host.last_eop_ctx.load(std::sync::atomic::Ordering::Relaxed), 5);
    assert_eq!(c.labels, 2, "one WRITE_DATA label and one RELEASE_MEM data write");
    assert_eq!(c.waits, 1);
    assert_eq!(c.copy_data, 1);
    assert_eq!((c.copies, c.fills), (2, 1), "COPY_DATA and the copying DMA_DATA, and the fill");
    assert_eq!(c.dma_data, 2);
    assert_eq!(c.flips, 1);
    assert_eq!(rig.host.flips.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(c.packets, stream_packets(&stream));
    // The private multi-instanced draw has its seven arguments and is handed on (tests/multi_instanced.rs); the one GPU clock stamp, which no device
    // stream measures in this rig (`gpu_stamp_not_measured`, not written).
    assert_eq!(named_skips(&rig), vec![("gpu_stamp_not_measured".to_string(), 1)]);
    // Effects: the registers, the labels, the copy and the fill.
    assert_eq!(rig.reader.reg(Space::Ctx, 0x10), 0xAAAA);
    assert_eq!(rig.reader.reg(Space::Ctx, 0x11), 0xBBBB);
    assert_eq!(rig.reader.reg(Space::Sh, 0x20), 0xCCCC);
    assert_eq!(rig.reader.reg(Space::Uc, 0x30), 0xDDDD);
    assert_eq!(rig.reader.reg(Space::Uc, crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE), 1);
    assert_eq!(rig.host.get(label), 7);
    assert_eq!(rig.host.get(label + 8), 9);
    assert_eq!(rig.host.rd64(label + 16), 0, "no device stream measures the timestamp in this rig: no made-up clock is written");
    assert_eq!(rig.host.get(dst), 1);
    assert_eq!(rig.host.get(dst + 0x100 + 12), 4);
    assert_eq!(rig.host.get(dst + 0x200), 0xAB);
    assert_eq!(rig.host.get(dst + 0x200 + 28), 0xAB);
    assert_eq!(rig.host.get(dst + 0x200 + 32), 0);
    assert_eq!(rig.reader.release_kinds[(1 * 8) as usize], 1);
    assert_eq!(rig.reader.release_kinds[(0 * 8 + 2) as usize], 1);
}

/// Packets in a stream the way the walk counts them (type-3, no header-only NOP).
fn stream_packets(words: &[u32]) -> u64 {
    let (mut i, mut n) = (0usize, 0u64);
    while i < words.len() {
        let h = words[i];
        let count = (h >> 16) & 0x3FFF;
        assert_eq!(h >> 30, 3);
        n += 1;
        i += count as usize + 2;
    }
    n
}

#[test]
fn native_frame_wait_on_a_label_written_earlier_in_the_stream_passes() {
    let mut rig = Rig::new();
    let label = BASE + 0x8_0000;
    rig.host.set_wait_budget(std::time::Duration::from_millis(50));
    let stream = cat(&[write_label(label, 0x55), wait_eq(label, 0x55), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    rig.run(&stream);
    assert_eq!(rig.counts().waits, 1);
    assert_eq!(rig.counts().draws, 1, "the walk went on past the wait");
    assert_eq!(rig.skip(name::WAIT_TIMEOUT) + rig.skip(name::WAIT_WORD_NO_WRITER), 0);
    // A 64-bit wait on a RELEASE_MEM label.
    let l2 = label + 0x40;
    let wide = pkt(op::WAIT_REG_MEM64, &[(1 << 4) | 5, lo(l2), hi(l2), 0x1234, 0, 0xFFFF_FFFF, 0, 10]);
    rig.run(&cat(&[release(l2, 0x1234, 2, 0, 0), wide]));
    assert_eq!(rig.counts().waits, 2);
    assert_eq!(rig.skip(name::WAIT_TIMEOUT) + rig.skip(name::WAIT_WORD_NO_WRITER), 0);
}

#[test]
fn native_frame_wait_does_not_pass_on_a_word_the_cpu_rewrote_until_the_walk_writes_it() {
    let mut rig = Rig::new();
    let (stale, plain) = (BASE + 0x8_0200, BASE + 0x8_0300);
    rig.host.set_wait_budget(std::time::Duration::from_millis(50));
    // Both labels hold 1 from the frame's start; the first lies on a page the CPU rewrote (its reset is not in the save).
    rig.host.put(stale, &[1]);
    rig.host.put(plain, &[1]);
    rig.host.mark_stale(stale);
    // A word nothing in the frame writes is skipped by its own name (the CPU's value is not known); the other word is as saved.
    rig.run(&cat(&[wait_eq(stale, 1), wait_eq(plain, 1), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert_eq!(rig.skip(name::WAIT_WORD_CPU_REWRITTEN), 1);
    assert_eq!(rig.skip(name::WAIT_TIMEOUT) + rig.skip(name::WAIT_WORD_NO_WRITER), 0);
    assert_eq!(rig.counts().draws, 1, "the walk went on past the wait");
    // The walk's own write of the word is what the wait passes on.
    let mut rig = Rig::new();
    rig.host.set_wait_budget(std::time::Duration::from_millis(50));
    rig.host.put(stale, &[1]);
    rig.host.mark_stale(stale);
    rig.run(&cat(&[write_label(stale, 1), wait_eq(stale, 1), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert_eq!(rig.skip(name::WAIT_WORD_CPU_REWRITTEN), 0);
    assert_eq!(rig.counts().draws, 1);
}

#[test]
fn native_frame_wait_that_does_not_pass_is_refused_by_name() {
    let mut rig = Rig::new();
    let known = BASE + 0x8_0000;
    let never = BASE + 0x8_0100;
    // The known label holds another value; the other word nothing ever wrote.
    let stream = cat(&[write_label(known, 1), wait_eq(known, 2), wait_eq(never, 9), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    rig.run(&stream);
    assert_eq!(rig.skip(name::WAIT_TIMEOUT), 1, "a word a reader queue wrote");
    assert_eq!(rig.skip(name::WAIT_WORD_NO_WRITER), 1, "a word no reader queue wrote");
    assert_eq!(rig.counts().draws, 1, "the frame goes on");
    assert_eq!(rig.counts().waits, 2);
    assert!(rig.reader.stops.is_empty());
}

#[test]
fn native_frame_wait_passes_when_another_thread_writes_the_label() {
    let mut rig = Rig::new();
    let label = BASE + 0x8_0000;
    rig.host.set_wait_budget(std::time::Duration::from_secs(5));
    let host = rig.host.clone();
    let writer = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(30));
        host.wr32(label, 77);
    });
    rig.run(&cat(&[wait_eq(label, 77)]));
    writer.join().unwrap();
    assert_eq!(rig.skip(name::WAIT_TIMEOUT) + rig.skip(name::WAIT_WORD_NO_WRITER), 0);
    assert!(rig.counts().wait_ns > 0);
}

#[test]
fn native_frame_wait_on_a_register_is_evaluated_against_the_register_file() {
    let mut rig = Rig::new();
    let reg_addr = CTX_BASE + 4 * 7;
    let mut rig_stream = vec![];
    rig_stream.extend(pkt(op::SET_CONTEXT_REG, &[7, 0x42]));
    // Register space (bits 4-5 of the control are 0): the value matches, then does not.
    rig_stream.extend(pkt(op::WAIT_REG_MEM, &[3, reg_addr, 0, 0x42, 0xFFFF_FFFF, 1]));
    rig_stream.extend(pkt(op::WAIT_REG_MEM, &[3, reg_addr, 0, 0x43, 0xFFFF_FFFF, 1]));
    rig.run(&rig_stream);
    assert_eq!(rig.counts().waits, 2);
    assert_eq!(rig.skip(name::WAIT_REG_UNMATCHED), 1);
}

#[test]
fn native_frame_unknown_opcode_with_known_length_is_skipped_by_name() {
    let mut rig = Rig::new();
    let stream = cat(&[pkt(0x7E, &[1, 2, 3]), pkt(0x7E, &[1]), pkt(0x6F, &[9, 9]), pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1])]);
    rig.run(&stream);
    assert_eq!(rig.skip(name::UNKNOWN_OP_PREFIX), 3);
    assert_eq!(rig.reader.skips.unknown_ops(), 3);
    assert_eq!(rig.counts().dispatches, 1, "the walk went on at the next packet");
    assert!(rig.reader.stops.is_empty(), "an unknown opcode with a known length is not a stop");
    let mut named = std::collections::BTreeMap::new();
    rig.reader.skips.add_into(&mut named);
    assert_eq!(named.get("unknown_op_0x7e"), Some(&2));
    assert_eq!(named.get("unknown_op_0x6f"), Some(&1));
}

#[test]
fn native_frame_a_header_with_no_known_length_is_a_stop() {
    let mut rig = Rig::new();
    // A type-1 header: no length. The draw before it is counted, the one after it is not reached.
    let stream = cat(&[pkt(op::DRAW_INDEX_AUTO, &[3, 0]), vec![0x4000_0000], pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    rig.run(&stream);
    assert_eq!(rig.counts().draws, 1);
    assert_eq!(rig.reader.stops, vec![name::STOP_BAD_HEADER]);
    // The next buffer is read again (a stop ends the walk, not the reader).
    rig.run(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    assert_eq!(rig.counts().draws, 2);
}

#[test]
fn native_frame_unreadable_stream_is_a_stop_by_name() {
    // A packet reaching past the guest's address space.
    let mut rig = Rig::new();
    let at = rig.place(&cat(&[pkt(op::DRAW_INDEX_AUTO, &[3, 0]), pkt(op::DRAW_INDEX_2, &[0, 0, 0, 6, 0])]));
    // The buffer ends inside the second packet, whose header claims more dwords than the guest's space holds.
    rig.host.set_limits(at + 4 * 5, u64::MAX);
    rig.reader.run(at, 3 + 2);
    assert_eq!(rig.counts().draws, 1);
    assert_eq!(rig.reader.stops, vec![name::STOP_PACKET_OVERRUN]);

    // A command buffer that is not mapped.
    let mut rig = Rig::new();
    let at = rig.place(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    rig.host.set_limits(u64::MAX, at);
    rig.reader.run(at, 3);
    assert_eq!(rig.reader.stops, vec![name::STOP_BUFFER_UNREADABLE]);
    assert_eq!(rig.counts().packets, 0);

    // The target of an indirect buffer that is not mapped: nested and chained.
    for chain in [false, true] {
        let mut rig = Rig::new();
        let target = BASE + 0x20_0000;
        let at = rig.place(&cat(&[pkt(op::DRAW_INDEX_AUTO, &[3, 0]), indirect(target, 8, chain)]));
        rig.host.set_limits(u64::MAX, target);
        rig.reader.run(at, 3 + 4);
        assert_eq!(rig.counts().draws, 1);
        assert_eq!(rig.reader.stops, vec![name::STOP_INDIRECT_UNREADABLE], "chain {chain}");
    }
}

#[test]
fn native_frame_indirect_buffers_are_followed_nested_and_chained() {
    let mut rig = Rig::new();
    let nested_words = cat(&[pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    let nested = rig.place(&nested_words);
    let tail_words = cat(&[pkt(op::DRAW_INDEX_AUTO, &[3, 0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    let tail = rig.place(&tail_words);
    let head = cat(&[
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
        indirect(nested, nested_words.len() as u32, false),
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
        indirect(tail, tail_words.len() as u32, true),
        // Never reached: the chain replaces the rest of this buffer.
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
    ]);
    rig.run(&head);
    let c = rig.counts();
    // head: draw, nested (dispatch + draw), draw, chain (2 draws); the draw after the chain is not walked.
    assert_eq!(c.draws, 1 + 1 + 1 + 2);
    assert_eq!(c.dispatches, 1);
    assert_eq!(c.packets, 1 + 1 + 2 + 1 + 1 + 2, "the indirect-buffer packets count too");
    assert!(rig.reader.stops.is_empty(), "{:?}", rig.reader.stops);
}

#[test]
fn native_frame_a_broken_indirect_chain_is_a_stop() {
    let mut rig = Rig::new();
    // The target is outside guest memory for a live host; the sparse host maps everything, so break the chain by depth.
    let me = rig.next;
    rig.next += 0x1000;
    // A buffer that calls itself, nested: the nesting limit stops it.
    rig.host.put(me, &cat(&[indirect(me, 4, false)]));
    rig.reader.run(me, 4);
    assert_eq!(rig.reader.stops, vec![name::STOP_INDIRECT_DEPTH]);
}

#[test]
fn native_frame_cond_exec_skips_when_the_word_is_zero() {
    let mut rig = Rig::new();
    let w = BASE + 0x8_0000;
    // COND_EXEC: address, then 2 dwords reserved, then the count of dwords to skip.
    let skip_pkt = |addr: u64| pkt(op::COND_EXEC, &[lo(addr), hi(addr), 0, 6]);
    let stream = cat(&[skip_pkt(w), pkt(op::DRAW_INDEX_AUTO, &[3, 0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0]), pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1])]);
    // Zero: the next 6 dwords (the two draws, 3 each) are skipped.
    rig.host.put(w, &[0]);
    rig.run(&stream);
    assert_eq!(rig.counts().draws, 0, "the packets covered by the skip are not walked");
    assert_eq!(rig.counts().dispatches, 1);
    // Non-zero: nothing skipped.
    let mut rig = Rig::new();
    rig.host.put(w, &[1]);
    rig.run(&stream);
    assert_eq!(rig.counts().draws, 2);
    assert_eq!(rig.counts().dispatches, 1);
}

#[test]
fn native_frame_register_pairs_and_context_state_packets() {
    let mut rig = Rig::new();
    let table = BASE + 0xA_0000;
    rig.host.put(table, &[5, 0x111, 6, 0x222]);
    let stream = cat(&[
        pkt(op::LOAD_CONTEXT_REG_INDEX, &[lo(table), hi(table), 2]),
        private(pop::CONTEXT_STATE, &[1]), // push
        pkt(op::SET_CONTEXT_REG, &[5, 0x999]),
        private(pop::CONTEXT_STATE, &[2]), // pop
        pkt(op::SET_SH_REG, &[9, 0x77]),
        private(pop::ACB_RESET, &[0]),
    ]);
    rig.run(&stream);
    assert_eq!(rig.reader.reg(Space::Ctx, 5), 0x111, "the pop restored the loaded value");
    assert_eq!(rig.reader.reg(Space::Ctx, 6), 0x222);
    assert_eq!(rig.reader.reg(Space::Sh, 9), 0, "ACB_RESET cleared the SH registers");
    rig.run(&cat(&[private(pop::CONTEXT_STATE, &[2])]));
    assert_eq!(rig.skip(name::CONTEXT_POP_EMPTY), 1);
}

#[test]
fn native_frame_a_register_table_on_a_page_the_cpu_rewrote_is_read_as_its_submission_saw_it() {
    use super::savefmt::CpuVer;
    let page = BASE + 0xB_0000;
    let words = |a: u32, offset: u32, b: u32| {
        let mut bytes = vec![0u8; 4096];
        bytes[..16].copy_from_slice(&[5u32, a, offset, b].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        bytes
    };
    // The frame-start bytes are the first reader's (all zero here); submission 1 sees the CPU's later write; submission 0 the first.
    let vers = Arc::new(vec![
        CpuVer { page, first_sub: 0, last_sub: 0, bytes: words(0, 6, 0) },
        CpuVer { page, first_sub: 1, last_sub: 1, bytes: words(0x111, 6, 0x222) },
        CpuVer { page, first_sub: 2, last_sub: u32::MAX, bytes: words(0x333, 0xffff, 0x444) },
    ]);
    let holes = vec![("cpu_rewrote_between_reads".to_string(), page)];
    let subs: std::collections::HashMap<(u32, u64), u32> = [((crate::gpu::GFX, 1), 0), ((crate::gpu::GFX, 2), 1), ((crate::gpu::GFX, 3), 2)].into_iter().collect();
    let stream = pkt(op::LOAD_CONTEXT_REG_INDEX, &[lo(page), hi(page), 2]);
    for (submit, want, refused) in [(1u64, (0u32, 0u32), 0), (2, (0x111, 0x222), 0), (3, (17, 0), 1)] {
        let mut rig = Rig::new();
        rig.reader.regs.set(Space::Ctx, 5, 17);
        rig.host.put(page, &[5, 9, 6, 9]);
        rig.reader.cpu_pages = super::reader::CpuPages::new(vers.clone(), &holes, subs.clone()).map(Arc::new);
        assert!(rig.reader.cpu_pages.is_some());
        rig.reader.counts.submits = submit;
        rig.run(&stream);
        assert_eq!((rig.reader.reg(Space::Ctx, 5), rig.reader.reg(Space::Ctx, 6)), want, "submission {submit}");
        assert_eq!(rig.skip(name::REG_BEYOND_FILE), refused, "submission {submit}");
    }
    // A page the gate does not let through (a second hole kind names it) is read as the host holds it.
    let holes = vec![("cpu_rewrote_between_reads".to_string(), page), ("texture_unmapped".to_string(), page)];
    assert!(super::reader::CpuPages::new(vers, &holes, subs).is_none());
}

/// What the sink was called with: (ordinal, address, width, height, format).
type FlipCall = (u64, u64, u32, u32, u32);

#[derive(Default)]
struct Catch(Mutex<Vec<FlipCall>>);

impl FlipSink for Catch {
    fn flip(&self, ordinal: u64, address: u64, width: u32, height: u32, format: u32) {
        self.0.lock().push((ordinal, address, width, height, format));
    }
}

#[test]
fn native_frame_a_flip_reaches_the_flip_sink() {
    let mut rig = Rig::new();
    let sink = Arc::new(Catch::default());
    rig.reader.sink = Some(sink.clone());
    rig.run(&cat(&[private(pop::FLIP, &[1, 2, 0, 0x55, 0]), private(pop::FLIP, &[1, 3, 0, 0x66, 0])]));
    let got = sink.0.lock().clone();
    assert_eq!(got.len(), 2);
    assert_eq!((got[0].0, got[1].0), (1, 2), "ordinals count flips from 1");
    assert_eq!((got[0].2, got[0].3), (1920, 1080));
    assert_eq!(got[0].4, 0, "the format code");
    assert_ne!(got[0].1, got[1].1, "each flip names its own display buffer");
    assert_eq!(rig.host.flip_log.lock().as_slice(), &[(1, 2, 0x55), (1, 3, 0x66)]);
    // A flip the port refuses is a refusal by name, not a flip.
    let mut rig = Rig::new();
    let sink = Arc::new(Catch::default());
    rig.reader.sink = Some(sink.clone());
    rig.host.fail_flips(&[0x8029_0004u32 as i32]);
    rig.run(&private(pop::FLIP, &[1, 2, 0, 0, 0]));
    assert_eq!(rig.skip(name::FLIP_FAILED), 1);
    assert!(sink.0.lock().is_empty());
    assert_eq!(rig.counts().flips, 1, "the packet is counted");
}

#[test]
fn native_frame_a_full_flip_queue_waits_then_refuses_by_name() {
    let mut rig = Rig::new();
    let full = super::effects::ERR_FLIP_QUEUE_FULL;
    // The queue drains after three polls. The budget only has to outlast three scheduler yields, which on a loaded
    // machine take far longer than 100 ms; a budget that is never reached cannot change what the test checks.
    rig.host.set_wait_budget(std::time::Duration::from_secs(20));
    rig.host.fail_flips(&[full, full, full]);
    rig.run(&private(pop::FLIP, &[1, 0, 0, 0, 0]));
    assert_eq!(rig.skip(name::FLIP_QUEUE_FULL_TIMEOUT), 0, "the queue drained within the budget");
    assert_eq!(rig.host.flips.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[test]
fn native_frame_display_buffer_wait_ends_when_the_buffer_is_free() {
    let mut rig = Rig::new();
    // Free after three polls, each a scheduler yield: the budget is far above what a loaded machine takes for them.
    rig.host.set_wait_budget(std::time::Duration::from_secs(20));
    rig.host.set_display_busy(1, 4, 3);
    rig.run(&private(pop::WAIT_SAFE_FOR_RENDERING, &[1, 4]));
    assert_eq!(rig.counts().display_waits, 1);
    assert_eq!(rig.skip(name::DISPLAY_BUFFER_WAIT_TIMEOUT), 0);
    rig.host.set_display_busy(1, 5, 1_000_000);
    rig.host.set_wait_budget(std::time::Duration::from_millis(20));
    rig.run(&private(pop::WAIT_SAFE_FOR_RENDERING, &[1, 5]));
    assert_eq!(rig.skip(name::DISPLAY_BUFFER_WAIT_TIMEOUT), 1);
}

/// The LOD_STATS packet of a reader with a feedback sink (`lodfeed::LodSink`, a live engine's queue) goes to the sink with its words; what the
/// sink refuses is the reader's skip by the sink's name; no buffer goes nowhere; a reader without a sink keeps `lod_stats_not_written`.
#[test]
fn the_lod_stats_packet_goes_to_the_feedback_sink() {
    use super::lodfeed::LodSink;
    use std::sync::Mutex;
    struct Sink(Mutex<Vec<(u64, u32, u32)>>, Mutex<Result<(), &'static str>>, Mutex<Vec<super::compute::At>>);
    impl LodSink for Sink {
        fn lod_stats(&self, at: super::compute::At, addr: u64, size: u32, flags: u32) -> Result<(), &'static str> {
            self.2.lock().unwrap().push(at);
            self.0.lock().unwrap().push((addr, size, flags));
            *self.1.lock().unwrap()
        }
    }
    let sink = Arc::new(Sink(Mutex::new(Vec::new()), Mutex::new(Ok(())), Mutex::new(Vec::new())));
    let mut rig = Rig::new();
    rig.reader.lod = Some(sink.clone());
    rig.run(&cat(&[private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000, 0x80000]), private(pop::LOD_STATS, &[0, 0, 0x1000, 0x80000])]));
    assert_eq!(*sink.0.lock().unwrap(), vec![(BASE, 0x1000, 0x80000)]);
    // The sink gets the packet's own place: the reader's queue and the packet's address.
    let places = sink.2.lock().unwrap().clone();
    assert_eq!(places.len(), 1);
    assert!(places[0].queue == rig.reader.queue && places[0].packet != 0);
    assert_eq!(rig.skip(name::LOD_STATS_NOT_WRITTEN), 0);
    *sink.1.lock().unwrap() = Err("lod_stats_flags_unproven");
    rig.run(&private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000, 0]));
    assert_eq!(rig.skip("lod_stats_flags_unproven"), 1);
    assert_eq!(rig.skip(name::LOD_STATS_NOT_WRITTEN), 0);
    assert_eq!(sink.0.lock().unwrap().len(), 2);
}

/// A recording sink for the LOD_STATS packet tests.
struct CountingSink(std::sync::Mutex<Vec<(u64, u32, u32)>>);
impl super::lodfeed::LodSink for CountingSink {
    fn lod_stats(&self, _at: super::compute::At, addr: u64, size: u32, flags: u32) -> Result<(), &'static str> {
        self.0.lock().unwrap().push((addr, size, flags));
        Ok(())
    }
}

/// The private packets of the game's workload calls (ops 3 and 4) change nothing and name nothing; the LOD_STATS packet (op 10) reaches the
/// sink (the old skip is gone); a stream without op 10 shows the sink nothing and leaves every count where it was.
#[test]
fn private_ops_3_and_4_change_nothing_and_op_10_reaches_the_sink() {
    let sink = Arc::new(CountingSink(Default::default()));
    let mut rig = Rig::new();
    rig.reader.lod = Some(sink.clone());
    rig.run(&cat(&[
        private(pop::WORKLOADS_ACTIVE, &[1, 1, 2]),
        private(pop::WORKLOAD_COMPLETE, &[1, 3]),
        private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000, 0x80000]),
    ]));
    assert_eq!(*sink.0.lock().unwrap(), vec![(BASE, 0x1000, 0x80000)]);
    assert_eq!(rig.skip(name::LOD_STATS_NOT_WRITTEN), 0);
    let mut named = std::collections::BTreeMap::new();
    rig.reader.skips.add_into(&mut named);
    assert!(named.is_empty(), "nothing is named: {named:?}");
    // The same stream without op 10: the sink sees nothing and the skips are the same (none).
    let sink = Arc::new(CountingSink(Default::default()));
    let mut rig = Rig::new();
    rig.reader.lod = Some(sink.clone());
    rig.run(&cat(&[private(pop::WORKLOADS_ACTIVE, &[1, 1, 2]), private(pop::WORKLOAD_COMPLETE, &[1, 3])]));
    assert!(sink.0.lock().unwrap().is_empty());
    let mut named = std::collections::BTreeMap::new();
    rig.reader.skips.add_into(&mut named);
    assert!(named.is_empty(), "nothing is named: {named:?}");
}

/// The library writes four argument dwords; a LOD_STATS packet of another length is named and never reaches the sink (its words are
/// not the buffer, the size and the flags).
#[test]
fn a_lod_stats_packet_of_another_length_is_named() {
    let sink = Arc::new(CountingSink(Default::default()));
    let mut rig = Rig::new();
    rig.reader.lod = Some(sink.clone());
    rig.run(&cat(&[
        private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000]),
        private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000, 0x80000, 0]),
        private(pop::LOD_STATS, &[]),
    ]));
    assert!(sink.0.lock().unwrap().is_empty());
    assert_eq!(rig.skip(super::lodfeed::packet_name::LENGTH), 3);
    assert_eq!(rig.skip(name::LOD_STATS_NOT_WRITTEN), 0);
    // A reader without a sink names it the same way. The packet of four words is unchanged (named as not written).
    let mut rig = Rig::new();
    rig.run(&cat(&[private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000]), private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000, 0x80000])]));
    assert_eq!(rig.skip(super::lodfeed::packet_name::LENGTH), 1);
    assert_eq!(rig.skip(name::LOD_STATS_NOT_WRITTEN), 1);
}

#[test]
fn native_frame_refusals_of_the_memory_packets_are_named() {
    let mut rig = Rig::new();
    let stream = cat(&[
        pkt(op::WRITE_DATA, &[7 << 8, 0x1000, 0, 1]),
        pkt(op::COPY_DATA, &[3 | (5 << 8), 0, 0, lo(BASE), hi(BASE)]),
        pkt(op::COPY_DATA, &[0 | (3 << 8), 0x2_8000, 0, lo(BASE), hi(BASE)]),
        release(BASE + 0x100, 0, 7, 0, 0),
        private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000, 0]),
        private(99, &[]),
        pkt(op::SET_CONFIG_REG, &[0, 0]),
        pkt(op::SET_SH_REG_OFFSET, &[0, 0]),
    ]);
    rig.run(&stream);
    assert_eq!(rig.skip("write_data_dst_"), 1);
    assert_eq!(rig.skip("copy_data_src_"), 1);
    assert_eq!(rig.skip("copy_data_dst_"), 1);
    assert_eq!(rig.skip(name::RELEASE_MEM_GDS_DATA), 1);
    assert_eq!(rig.skip(name::LOD_STATS_NOT_WRITTEN), 1);
    assert_eq!(rig.skip(name::UNKNOWN_PRIVATE_PREFIX), 1);
    assert_eq!(rig.skip(name::SET_CONFIG_REG), 1);
    assert_eq!(rig.skip(name::SET_SH_REG_OFFSET), 1);
    let mut named = std::collections::BTreeMap::new();
    rig.reader.skips.add_into(&mut named);
    assert_eq!(named.get("write_data_dst_7"), Some(&1));
    assert_eq!(named.get("unknown_private_op_99"), Some(&1));
}

#[test]
fn native_frame_predicated_draws_are_counted_and_named() {
    let mut rig = Rig::new();
    let mut draw = pkt(op::DRAW_INDEX_AUTO, &[3, 0]);
    draw[0] |= 1;
    rig.run(&cat(&[draw.clone(), pkt(op::SET_PREDICATION, &[1 << 16, lo(BASE), hi(BASE), 4]), draw]));
    assert_eq!(rig.counts().draws, 2);
    assert_eq!(rig.skip(name::PREDICATION_NOT_APPLIED), 1, "only the draw after SET_PREDICATION");
}

fn named_skips(rig: &Rig) -> Vec<(String, u64)> {
    let mut named = std::collections::BTreeMap::new();
    rig.reader.skips.add_into(&mut named);
    named.into_iter().collect()
}

fn predicated(mut p: Vec<u32>) -> Vec<u32> {
    p[0] |= 1;
    p
}

/// A SET_PREDICATION in force names every packet that carries the predicate bit and is not a draw or a dispatch, with its opcode; the same
/// packet without the bit, or with no SET_PREDICATION in force, is not named; the draws and dispatches are named as before.
#[test]
fn a_predicated_packet_that_is_not_a_draw_or_dispatch_is_named_with_its_opcode_and_the_unpredicated_form_is_not() {
    let set = pkt(op::SET_PREDICATION, &[1 << 16, lo(BASE), hi(BASE), 4]);
    let others = || vec![pkt(op::SET_CONTEXT_REG, &[0x10, 0xAAAA]), pkt(op::WRITE_DATA, &[5 << 8, lo(BASE + 0x8_0000), hi(BASE + 0x8_0000), 7]), pkt(op::EVENT_WRITE, &[0x04 | 4 << 8])];
    let mut on = Rig::new();
    let mut parts = vec![set.clone()];
    parts.extend(others().into_iter().map(predicated));
    parts.push(predicated(pkt(op::DRAW_INDEX_AUTO, &[3, 0])));
    on.run(&cat(&parts));
    assert_eq!(
        named_skips(&on),
        vec![
            // (sorted by name: 0x37 WRITE_DATA, 0x46 EVENT_WRITE, 0x69 SET_CONTEXT_REG)
            (format!("predicated_packet_unmodelled:{:#04x}", op::WRITE_DATA), 1),
            (format!("predicated_packet_unmodelled:{:#04x}", op::EVENT_WRITE), 1),
            (format!("predicated_packet_unmodelled:{:#04x}", op::SET_CONTEXT_REG), 1),
            ("predication_not_applied".to_string(), 1),
        ]
    );
    // The same packets without the predicate bit, and the predicated ones with no SET_PREDICATION: nothing named.
    let mut plain = Rig::new();
    let mut parts = vec![set];
    parts.extend(others());
    plain.run(&cat(&parts));
    assert!(plain.reader.skips.is_empty(), "{:?}", plain.reader.skips);
    let mut none = Rig::new();
    none.run(&cat(&others().into_iter().map(predicated).collect::<Vec<_>>()));
    assert!(none.reader.skips.is_empty(), "{:?}", none.reader.skips);
    // A cleared predication (operation 0) is no predication.
    let mut cleared = Rig::new();
    cleared.run(&cat(&[pkt(op::SET_PREDICATION, &[1 << 16, lo(BASE), hi(BASE), 4]), pkt(op::SET_PREDICATION, &[0, 0, 0, 0]), predicated(pkt(op::SET_CONTEXT_REG, &[0x10, 1]))]));
    assert!(cleared.reader.skips.is_empty(), "{:?}", cleared.reader.skips);
}

/// PAL `VGT_EVENT_TYPE` `SAMPLE_PIPELINESTAT` (0x1e) is named; the event types either side of it are not.
#[test]
fn a_pipeline_statistics_event_is_named_and_its_neighbours_are_not() {
    let mut rig = Rig::new();
    rig.run(&pkt(op::EVENT_WRITE, &[0x1E | 2 << 8, lo(BASE + 0x8_0000), hi(BASE + 0x8_0000)]));
    assert_eq!(named_skips(&rig), vec![("pipeline_stat_event_unmodelled".to_string(), 1)]);
    let mut other = Rig::new();
    other.run(&cat(&[pkt(op::EVENT_WRITE, &[0x1D]), pkt(op::EVENT_WRITE, &[0x1F | 4 << 8])]));
    assert!(other.reader.skips.is_empty(), "{:?}", other.reader.skips);
}

/// An index-1 dump (ZPASS_DONE 0x15, PIXEL_PIPE_STAT_DUMP 0x39) with fewer than 3 payload dwords has no address and is named; with its
/// address words it is not (it is still `occlusion_event_unmodelled`); another event index is not named for the missing address.
#[test]
fn an_index_1_occlusion_dump_without_its_address_words_is_named() {
    let at = BASE + 0x8_0000;
    for event in [0x15u32, 0x39] {
        let mut bare = Rig::new();
        bare.run(&pkt(op::EVENT_WRITE, &[event | 1 << 8]));
        assert_eq!(bare.skip(name::OCCLUSION_EVENT_NO_ADDRESS), 1, "{event:#x}");
        let mut short = Rig::new();
        short.run(&pkt(op::EVENT_WRITE, &[event | 1 << 8, lo(at)]));
        assert_eq!(short.skip(name::OCCLUSION_EVENT_NO_ADDRESS), 1, "{event:#x}");
        let mut full = Rig::new();
        full.run(&pkt(op::EVENT_WRITE, &[event | 1 << 8, lo(at), hi(at)]));
        assert_eq!(full.skip(name::OCCLUSION_EVENT_NO_ADDRESS), 0, "{event:#x}");
        assert_eq!(full.skip(name::OCCLUSION_EVENT_UNMODELLED), 1);
        let mut other = Rig::new();
        other.run(&pkt(op::EVENT_WRITE, &[event | 2 << 8]));
        assert_eq!(other.skip(name::OCCLUSION_EVENT_NO_ADDRESS), 0, "{event:#x}");
    }
}

/// One rule for every event type that carries an address (Mesa `radv_emit_event_write`: ZPASS_DONE and PIXEL_PIPE_STAT_DUMP index 1,
/// SAMPLE_PIPELINESTAT index 2, SAMPLE_STREAMOUTSTATS and 1 to 3 index 3): with its index and under 3 payload dwords the missing address
/// is named; with its words and a high dword past bit 47 the address is named; PIXEL_PIPE_STAT_CONTROL (0x38, control words, no address),
/// PIXEL_PIPE_STAT_RESET (0x3a), and an event type with no address are never named for one. The streamout statistics events are named.
#[test]
fn every_event_type_that_carries_an_address_is_checked_by_one_rule() {
    let at = BASE + 0x8_0000;
    let wide = (0xFFFFu64 + 1) << 32;
    for (event, index) in [(0x15u32, 1u32), (0x39, 1), (0x1E, 2), (0x01, 3), (0x02, 3), (0x03, 3), (0x20, 3)] {
        let mut bare = Rig::new();
        bare.run(&pkt(op::EVENT_WRITE, &[event | index << 8]));
        assert_eq!(bare.skip(name::OCCLUSION_EVENT_NO_ADDRESS), 1, "{event:#x}");
        let mut full = Rig::new();
        full.run(&pkt(op::EVENT_WRITE, &[event | index << 8, lo(at), hi(at)]));
        assert_eq!((full.skip(name::OCCLUSION_EVENT_NO_ADDRESS), full.skip(name::EVENT_ADDRESS_HIGH_BITS)), (0, 0), "{event:#x}");
        let mut high = Rig::new();
        high.run(&pkt(op::EVENT_WRITE, &[event | index << 8, lo(at), hi(at | wide)]));
        assert_eq!((high.skip(name::OCCLUSION_EVENT_NO_ADDRESS), high.skip(name::EVENT_ADDRESS_HIGH_BITS)), (0, 1), "{event:#x}");
        // Bit 47 is the top bit of the address space; another index is not this rule's.
        let mut top = Rig::new();
        top.run(&pkt(op::EVENT_WRITE, &[event | index << 8, lo(at), 0x7FFF]));
        assert_eq!(top.skip(name::EVENT_ADDRESS_HIGH_BITS), 0, "{event:#x}");
        let mut other = Rig::new();
        other.run(&pkt(op::EVENT_WRITE, &[event | 5 << 8, lo(at), hi(at | wide)]));
        assert_eq!((other.skip(name::OCCLUSION_EVENT_NO_ADDRESS), other.skip(name::EVENT_ADDRESS_HIGH_BITS)), (0, 0), "{event:#x}");
    }
    for event in [0x01u32, 0x02, 0x03, 0x20] {
        let mut rig = Rig::new();
        rig.run(&pkt(op::EVENT_WRITE, &[event | 3 << 8, lo(at), hi(at)]));
        assert_eq!(named_skips(&rig), vec![(format!("streamout_stat_event_unmodelled:{event:#04x}"), 1)]);
    }
    // PIXEL_PIPE_STAT_CONTROL carries control words in ordinal3 and ordinal4 (no address, so no high dword to name); RESET has no rule.
    for event in [0x38u32, 0x3A] {
        for words in [vec![event | 1 << 8], vec![event | 1 << 8, 0x2_0000, 0xFFFF_FFFF]] {
            let mut rig = Rig::new();
            rig.run(&pkt(op::EVENT_WRITE, &words));
            assert_eq!(named_skips(&rig), vec![(format!("occlusion_event_unmodelled:{event:#x}"), 1)], "{event:#x} {words:x?}");
        }
    }
    // The type either side of the streamout types is not named.
    let mut near = Rig::new();
    near.run(&cat(&[pkt(op::EVENT_WRITE, &[0x00]), pkt(op::EVENT_WRITE, &[0x04 | 4 << 8]), pkt(op::EVENT_WRITE, &[0x1F]), pkt(op::EVENT_WRITE, &[0x21 | 4 << 8])]));
    assert!(near.reader.skips.is_empty(), "{:?}", near.reader.skips);
}

/// A SET_PREDICATION address high dword past bit 47 is named (field 5); bit 47 itself and the unpredicated clear are not.
#[test]
fn a_set_predication_address_past_bit_47_is_named() {
    let ctl = 2u32 << 16;
    let at = BASE + 0x1230;
    let mut high = Rig::new();
    high.run(&pkt(op::SET_PREDICATION, &[ctl, lo(at), hi(at) | 0x1_0000]));
    assert_eq!(named_skips(&high), vec![("predication_field_unmodelled:5".to_string(), 1)]);
    let mut top = Rig::new();
    top.run(&pkt(op::SET_PREDICATION, &[ctl, lo(at), hi(at) | 0x7FFF]));
    assert!(top.reader.skips.is_empty(), "{:?}", top.reader.skips);
    let mut clear = Rig::new();
    clear.run(&pkt(op::SET_PREDICATION, &[0, 0, 0xFFFF_FFFF]));
    assert!(clear.reader.skips.is_empty(), "{:?}", clear.reader.skips);
}

/// SET_PREDICATION keeps every field (operation, `pred_bool`, `hint`, `continue_bit`, address, the fourth dword) and names a value with
/// no rule; a packet with every field in range is not named.
#[test]
fn set_predication_keeps_every_field_and_a_value_with_no_rule_is_named() {
    let ctl = |op: u32, cond: u32, hint: u32, cont: u32| op << 16 | cond << 8 | hint << 12 | cont << 31;
    let at = BASE + 0x1230;
    let mut rig = Rig::new();
    rig.run(&pkt(op::SET_PREDICATION, &[ctl(3, 1, 1, 1), lo(at & !0xF), hi(at), 9]));
    let p = rig.reader.pred.unwrap();
    assert_eq!((p.op, p.cond, p.hint, p.cont, p.addr, p.count, p.has_count), (3, 1, 1, 1, at & !0xF, 9, true));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    // The state a seed carries is the same state (the packet's three-dword form has no fourth dword).
    let mut three = Rig::new();
    three.run(&pkt(op::SET_PREDICATION, &[ctl(4, 0, 0, 0), lo(at & !0xF), hi(at)]));
    let p = three.reader.pred.unwrap();
    assert_eq!((p.op, p.cond, p.hint, p.cont, p.count, p.has_count), (4, 0, 0, 0, 0, false));
    assert!(three.reader.skips.is_empty(), "{:?}", three.reader.skips);
    let seeded = three.reader.state();
    assert_eq!(seeded.pred, three.reader.pred);
    // Every operation 0 to 4 is in range; 5 to 7, a control bit outside the fields, a missing address and an unaligned one are named.
    for (words, field) in [
        (vec![ctl(5, 1, 0, 0), lo(at & !0xF), hi(at), 0], 2),
        (vec![ctl(7, 1, 0, 0), lo(at & !0xF), hi(at), 0], 2),
        (vec![ctl(2, 1, 0, 0) | 1 << 20, lo(at & !0xF), hi(at), 0], 1),
        (vec![ctl(2, 1, 0, 0) | 1, lo(at & !0xF), hi(at), 0], 1),
        (vec![ctl(2, 1, 0, 0)], 3),
        (vec![ctl(2, 1, 0, 0), lo(at | 4), hi(at), 0], 4),
    ] {
        let mut bad = Rig::new();
        bad.run(&pkt(op::SET_PREDICATION, &words));
        assert_eq!(named_skips(&bad), vec![(format!("predication_field_unmodelled:{field}"), 1)], "{words:x?}");
    }
    for o in 0..=4u32 {
        let mut ok = Rig::new();
        ok.run(&pkt(op::SET_PREDICATION, &[ctl(o, 0, 0, 0), lo(at & !0xF), hi(at), 0]));
        assert!(ok.reader.skips.is_empty(), "op {o}");
    }
}

/// A frame with none of these packets records exactly the same commands and names nothing new: draws, dispatches, ordinary events and
/// state packets with no SET_PREDICATION in force.
#[test]
fn a_stream_with_no_predication_and_no_such_event_names_nothing_and_counts_as_before() {
    let mut rig = Rig::new();
    rig.run(&cat(&[
        pkt(op::SET_CONTEXT_REG, &[0x10, 1]),
        pkt(op::EVENT_WRITE, &[0x04 | 4 << 8]),
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
        predicated(pkt(op::DRAW_INDEX_AUTO, &[3, 0])),
    ]));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    assert_eq!((rig.counts().draws, rig.counts().events), (2, 1));
}

#[test]
fn a_proven_fill_dispatch_wrote_its_filled_range_not_the_whole_binding() {
    use super::compute::{GuestRange, bytes_written};
    let r = |base, len| GuestRange { base, len };
    let placed = r(0x1000, 0x900);
    // Not a proven fill, or a fill that does not start where the binding does or reaches past it: the whole binding.
    assert_eq!(bytes_written(placed, None), placed);
    assert_eq!(bytes_written(placed, Some(r(0x1100, 0x100))), placed);
    assert_eq!(bytes_written(placed, Some(r(0x1000, 0xA00))), placed);
    // A proven fill of the start of the binding: its range alone (an earlier proven fill of the rest stands).
    assert_eq!(bytes_written(placed, Some(r(0x1000, 0x100))), r(0x1000, 0x100));
    assert_eq!(bytes_written(placed, Some(placed)), placed);
}

#[test]
fn native_frame_type0_and_filler_packets_are_not_packets() {
    let mut rig = Rig::new();
    // Type 0: base register + (count + 1) values (here count 1: two values); a type-2 filler.
    let type0 = vec![(0 << 30) | (1 << 16) | 0x100, 1, 2];
    let stream = cat(&[type0, vec![2 << 30], vec![(3 << 30) | (0x3FFF << 16)], pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1])]);
    rig.run(&stream);
    assert_eq!(rig.counts().packets, 1);
    assert_eq!(rig.counts().dispatches, 1);
    assert_eq!(rig.skip(name::TYPE0_PACKET), 1);
}

#[test]
fn native_frame_a_submission_counts_its_buffers_and_the_busy_time() {
    let mut rig = Rig::new();
    let a = rig.place(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    let b = rig.place(&pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1]));
    rig.reader.run_submission(&[(a, 3), (b, 5)]);
    assert_eq!(rig.counts().submits, 1);
    assert_eq!((rig.counts().draws, rig.counts().dispatches), (1, 1));
}

#[test]
fn native_frame_rows_have_a_stable_token_order() {
    let mut c = Counts::default();
    c.packets = 100;
    c.draws = 9;
    c.dispatches = 4;
    c.indirect_draws = 3;
    c.indirect_dispatches = 1;
    c.copies = 5;
    c.fills = 2;
    c.labels = 7;
    c.waits = 6;
    c.flips = 2;
    c.submits = 11;
    c.busy_ns = 4_000_000;
    let mut skips = Skips::default();
    skips.note_detail(name::UNKNOWN_OP_PREFIX, 0x45);
    skips.note_detail(name::UNKNOWN_OP_PREFIX, 0x45);
    skips.note(name::WAIT_TIMEOUT);
    let mut acb = c;
    acb.busy_ns = 1_000_000;
    let end = WindowEnd {
        label: "A".into(),
        epoch: 3,
        intervals: 128,
        flips: 2,
        queues: vec![
            QueueWindow { queue: "acb0x50".into(), counts: acb, skips: Skips::default(), cs: Default::default() },
            QueueWindow { queue: "gfx".into(), counts: c, skips, cs: Default::default() },
        ],
        stops: vec![("gfx".into(), name::STOP_BAD_HEADER.into())],
    };
    let rows = render_rows(&end);
    // The graphics queue first.
    assert!(rows[0].starts_with(
        "NFRAME READ queue=gfx packets=100 draws=9 dispatches=4 indirect_draws=3 indirect_dispatches=1 copies=5 fills=2 labels=7 waits=6 flips=2 submits=11 ms_per_flip=2.000 wait_ms=0.000 "
    ), "{}", rows[0]);
    assert!(rows[1].starts_with("NFRAME READ queue=acb0x50 packets=100 "), "{}", rows[1]);
    assert!(rows[1].contains(" ms_per_flip=0.500 "), "{}", rows[1]);
    assert_eq!(rows[2], "NFRAME SKIP name=unknown_op_0x45 count=2");
    assert_eq!(rows[3], "NFRAME SKIP name=wait_timeout count=1");
    assert_eq!(rows[4], "NFRAME STOP name=bad_packet_header queue=gfx");
    assert_eq!(rows[5], "NFRAME WINDOW flips=2 unknown_ops=2 skips=3 stops=1 label=A epoch=3 intervals=128");
    assert_eq!(rows.len(), 6);
    // The appended tokens come after ms_per_flip, in a fixed order.
    let tokens: Vec<&str> = rows[0].split(' ').skip(2).map(|t| t.split('=').next().unwrap()).collect();
    assert_eq!(
        tokens,
        [
            "queue", "packets", "draws", "dispatches", "indirect_draws", "indirect_dispatches", "copies", "fills", "labels", "waits", "flips", "submits", "ms_per_flip", "wait_ms",
            "draw_index_2", "draw_index_auto", "draw_index_offset_2", "draw_multi_auto", "draw_indirect", "draw_index_indirect", "draw_indirect_multi",
            "draw_index_indirect_multi", "draw_multi_instanced", "release_mem", "eop_interrupts", "timestamps", "write_data", "copy_data", "dma_data", "events", "display_waits",
            "gpu_clock_refclk_100mhz", "release_mem_system_clock_as_device_stamp", "copy_data_system_clock_as_device_stamp"
        ]
    );
}

#[test]
fn native_frame_trace_replays_to_the_same_counts() {
    let buf = SharedBuf::default();
    let writer = Arc::new(TraceWriter::with_writer(Box::new(buf.clone())).unwrap());
    writer.set_active(true);
    let mut rig = Rig::new();
    rig.reader.trace = Some(writer.clone());
    let label = BASE + 0x8_0000;
    let nested_words = cat(&[pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1]), write_label(label, 3)]);
    let nested = rig.place(&nested_words);
    let tail_words = pkt(op::DRAW_INDEX_AUTO, &[3, 0]);
    let tail = rig.place(&tail_words);
    let top = cat(&[
        pkt(op::SET_SH_REG, &[1, 2]),
        indirect(nested, nested_words.len() as u32, false),
        wait_eq(label, 3),
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
        pkt(0x7E, &[1]),
        indirect(tail, tail_words.len() as u32, true),
    ]);
    let top_at = rig.place(&top);
    rig.reader.run_submission(&[(top_at, top.len() as u32)]);
    writer.set_active(false);
    let live = rig.counts();
    assert_eq!(live.draws, 2);
    assert_eq!(live.dispatches, 1);

    let bytes = buf.0.lock().clone();
    let records = trace::parse(&bytes).expect("a trace parses");
    assert_eq!(records.iter().filter(|r| r.kind == trace::KIND_SUBMISSION_START).count(), 1);
    assert_eq!(records.iter().filter(|r| r.kind == trace::KIND_SUBMISSION_BUFFER).count(), 1);
    assert_eq!(records.iter().filter(|r| r.kind == trace::KIND_INDIRECT_BUFFER).count(), 2);
    assert_eq!(records.last().unwrap().kind, trace::KIND_SUBMISSION_BUFFER, "the buffer comes after the ones it reaches");
    assert_eq!(records.last().unwrap().base, top_at);
    assert_eq!(records.last().unwrap().words, top);

    let report = trace::replay(&records);
    let c = trace::counts_of(&report, "gfx");
    assert_eq!((c.packets, c.draws, c.dispatches, c.waits, c.labels, c.submits), (live.packets, live.draws, live.dispatches, live.waits, live.labels, live.submits));
    assert_eq!(trace::skips_of(&report, "gfx").unknown_ops(), 1);
    assert!(report.stops.is_empty());
    let rows = report.rows();
    assert!(rows[0].starts_with("NFRAME READ queue=gfx packets="), "{rows:?}");
    // The file form too.
    let path = std::env::temp_dir().join(format!("nframe-test-{}.trace", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let again = trace::replay_file(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(trace::counts_of(&again, "gfx").packets, live.packets);
    assert!(trace::parse(b"nope").is_err());
    assert!(trace::parse(&bytes[..bytes.len() - 2]).is_err());
}

#[test]
fn native_frame_trace_is_taken_only_while_the_window_is_armed() {
    let buf = SharedBuf::default();
    let writer = Arc::new(TraceWriter::with_writer(Box::new(buf.clone())).unwrap());
    let mut rig = Rig::new();
    rig.reader.trace = Some(writer.clone());
    rig.run(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    assert_eq!(buf.0.lock().len(), trace::MAGIC.len(), "inactive: only the magic");
    writer.set_active(true);
    rig.run(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    assert!(buf.0.lock().len() > trace::MAGIC.len());
}

#[test]
fn native_frame_a_trace_replays_each_queue_with_its_own_reader() {
    let buf = SharedBuf::default();
    let writer = Arc::new(TraceWriter::with_writer(Box::new(buf.clone())).unwrap());
    writer.set_active(true);
    let mut gfx = Rig::new();
    gfx.reader.trace = Some(writer.clone());
    let mut acb = Rig::named("gpu-acb0x50", 0x50);
    acb.reader.trace = Some(writer.clone());
    acb.next = BASE + 0x40_0000;
    gfx.run(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    acb.run(&cat(&[pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1]), pkt(op::DISPATCH_INDIRECT, &[0, 0])]));
    let report = trace::replay(&trace::parse(&buf.0.lock()).unwrap());
    assert_eq!(trace::counts_of(&report, "gfx").draws, 1);
    assert_eq!(trace::counts_of(&report, "acb0x50").dispatches, 2);
    assert_eq!(trace::counts_of(&report, "acb0x50").indirect_dispatches, 1);
}

/// Replays a real trace file when `DS_NATIVE_FRAME_REPLAY=<path>` is set (no game): prints its rows.
#[test]
fn native_frame_replay_of_a_trace_file_named_in_the_environment() {
    let Ok(path) = std::env::var("DS_NATIVE_FRAME_REPLAY") else { return };
    let report = trace::replay_file(std::path::Path::new(&path)).expect("the trace replays");
    for row in report.rows() {
        println!("{row}");
    }
    assert!(report.stops.is_empty(), "the trace holds a stop: {:?}", report.stops);
}

#[test]
fn live_frame_asks_for_the_shader_object_device_on_its_own() {
    use super::live_device_wanted_by as wanted;
    // DS_NATIVE_FRAME=1 with DS_NATIVE_STORE: the device gets the shader-object features, and the old native_pass level (DS_NATIVE_PASS=0,
    // no startup store, no old route) takes no part in it.
    assert!(wanted(Some("1"), Some("store")));
    assert!(crate::gpu::vk::direct_boot(false, wanted(Some("1"), Some("store")), false));
    // Must change nothing: with DS_NATIVE_FRAME unset (or not 1) the decision is the old one, whatever DS_NATIVE_STORE says.
    for frame in [None, Some(""), Some("0"), Some("true"), Some("2")] {
        for store in [None, Some(""), Some("  "), Some("store")] {
            assert!(!wanted(frame, store), "{frame:?} {store:?}");
        }
    }
    // The selected frame without live consumers asked for leaves the device as it was.
    assert!(!wanted(Some("1"), None) && !wanted(Some("1"), Some("")) && !wanted(Some("1"), Some("  ")));
    // The decision itself: each route on its own, none by default.
    for (tool, live, old) in [(false, false, false), (true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
        assert_eq!(crate::gpu::vk::direct_boot(tool, live, old), tool || live || old);
    }
    assert!(!crate::gpu::vk::direct_boot(false, wanted(None, Some("store")), false));
}

#[test]
fn native_frame_selector_off_changes_nothing() {
    // Only the value 1 selects the native reader.
    assert!(!super::enabled_by(None));
    assert!(!super::enabled_by(Some("")));
    assert!(!super::enabled_by(Some("0")));
    assert!(!super::enabled_by(Some("true")));
    assert!(!super::enabled_by(Some("2")));
    assert!(super::enabled_by(Some("1")));
    if std::env::var_os("DS_NATIVE_FRAME").is_none() {
        assert!(!super::selected());
    }
    // gpu/mod.rs holds four calls into this module (comments aside), in file order: the memory manager's import
    // lookup `imports_may_cover` (selector, native windows, old registry), the worker selector in `queue`, and in
    // `submit` the selector and the intake it routes to. The old worker is the other branch of the second; the old
    // preparation in `submit` follows the selector's early return, untouched.
    let gpu_mod = include_str!("../mod.rs");
    let calls: Vec<&str> = gpu_mod.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains("native_frame::")).map(str::trim).collect();
    assert_eq!(calls.len(), 4, "{calls:?}");
    let routed = "import_coverage(native_frame::selected(), base, len, native_frame::live::windows_may_cover, exec::imports_may_cover)";
    assert_eq!(calls[0], routed);
    assert!(calls[1].contains("if native_frame::selected() { native_frame::worker(q, &name) } else { worker(q, &name) }"), "{}", calls[1]);
    assert_eq!(calls[2], "if native_frame::selected() {");
    assert_eq!(calls[3], "native_frame::intake(queue_id, buffers);");
    assert_eq!(gpu_mod.lines().filter(|l| l.contains("mod native_frame;")).count(), 1);
    // The lookup's whole body is that one routed call: nothing before it, nothing combined with its answer.
    let head = "pub(crate) fn imports_may_cover(base: u64, len: u64) -> bool {";
    assert_eq!(gpu_mod.matches(head).count(), 1);
    let body = gpu_mod[gpu_mod.find(head).unwrap() + head.len()..].split("\n}").next().unwrap().trim();
    assert_eq!(body, routed);
    // The router picks exactly one side by the selector, forwards base and len to it, and names neither backend.
    let router = &gpu_mod[gpu_mod.find("fn import_coverage(").unwrap()..];
    let router = &router[..router.find("\n}").unwrap()];
    assert!(router.contains("if native { windows(base, len) } else { previous(base, len) }"), "{router}");
    assert!(!router.contains("native_frame") && !router.contains("exec::"), "{router}");
    // Each backend is named once in gpu/mod.rs code, as that argument: the old registry is not reached another way.
    for needle in ["exec::imports_may_cover", "live::windows_may_cover"] {
        let uses = gpu_mod.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains(needle)).count();
        assert_eq!(uses, 1, "{needle}");
    }
    let submit = &gpu_mod[gpu_mod.find("pub(crate) fn submit(").unwrap()..];
    let selector = submit.find("native_frame::selected()").unwrap();
    for old_prep in ["fe3_probe::note_submission", "native_pass::packet::prepare_submission", "native_pass::packet::whole::submit_cut",
        "native_pass::clip::stamp::prepare_call", "native_pass::span::prepare_submission", "replay::hold()", "scout::kick"] {
        let at = submit.find(old_prep).unwrap_or_else(|| panic!("{old_prep} left submit"));
        assert!(selector < at, "{old_prep} runs before the native selector");
    }
    // The reader never touches the old command processor, its executor or its statics.
    for (file, text) in [
        ("reader.rs", include_str!("reader.rs")),
        ("effects.rs", include_str!("effects.rs")),
        ("regs.rs", include_str!("regs.rs")),
        ("trace.rs", include_str!("trace.rs")),
    ] {
        for needle in ["cp::", "super::exec", "gpu::exec", "super::fe2", "super::precache", "native_pass::packet", "core2::"] {
            let code: String = text.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
            assert!(!code.contains(needle), "{file} uses {needle}");
        }
    }
    // The submit spine holds no 7B clip or stamp type (the removed `NativeFacts` adapter was the last tie).
    for (file, text) in [
        ("submit/mod.rs", include_str!("submit/mod.rs")),
        ("submit/binds.rs", include_str!("submit/binds.rs")),
        ("submit/device.rs", include_str!("submit/device.rs")),
        ("submit/family.rs", include_str!("submit/family.rs")),
        ("submit/hostbarrier.rs", include_str!("submit/hostbarrier.rs")),
        ("submit/pending.rs", include_str!("submit/pending.rs")),
        ("submit/rows.rs", include_str!("submit/rows.rs")),
        ("submit/waits.rs", include_str!("submit/waits.rs")),
    ] {
        let code: String = text.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
        for needle in ["native_pass::clip", "clip::stamp", "stamp::reach", "WriteFacts", "NativeFacts"] {
            assert!(!code.contains(needle), "{file} uses {needle}");
        }
    }
}

#[test]
fn native_frame_import_lookup_routes_by_the_selector_and_never_asks_the_other_side() {
    use std::cell::Cell;
    // Selector off: the old registry alone answers, with the caller's base and len. Selector on: the native windows
    // alone answer. Each side's answer is distinct from the other's, so a swap or a combined answer shows.
    for native in [false, true] {
        for (base, len) in [(0x10001u64, 0x40fffu64), (0, 0), (u64::MAX - 1, 1)] {
            for (windows_says, previous_says) in [(false, false), (false, true), (true, false), (true, true)] {
                let windows_calls: Cell<Vec<(u64, u64)>> = Cell::new(Vec::new());
                let previous_calls: Cell<Vec<(u64, u64)>> = Cell::new(Vec::new());
                let note = |cell: &Cell<Vec<(u64, u64)>>, args: (u64, u64)| {
                    let mut v = cell.take();
                    v.push(args);
                    cell.set(v);
                };
                let got = crate::gpu::import_coverage(
                    native, base, len,
                    |b, l| { note(&windows_calls, (b, l)); windows_says },
                    |b, l| { note(&previous_calls, (b, l)); previous_says },
                );
                let (windows_seen, previous_seen) = (windows_calls.take(), previous_calls.take());
                let tag = format!("native={native} {base:#x}+{len:#x} windows={windows_says} previous={previous_says}");
                if native {
                    assert_eq!(got, windows_says, "{tag}");
                    assert_eq!(windows_seen, vec![(base, len)], "{tag}");
                    assert!(previous_seen.is_empty(), "native selector asked the old registry: {tag}");
                } else {
                    assert_eq!(got, previous_says, "{tag}");
                    assert_eq!(previous_seen, vec![(base, len)], "{tag}");
                    assert!(windows_seen.is_empty(), "old selector asked the native windows: {tag}");
                }
            }
        }
    }
}

#[test]
fn native_frame_running_the_reader_leaves_the_old_counters_alone() {
    // The old command processor's totals are its own statics; a reader's counts are its own.
    let before = (crate::gpu::cp::DRAWS.load(std::sync::atomic::Ordering::Relaxed), crate::gpu::cp::PACKETS.load(std::sync::atomic::Ordering::Relaxed));
    let mut rig = Rig::new();
    rig.run(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    assert_eq!(rig.counts().draws, 1);
    // (Other tests of the old processor may run beside this one; the reader added nothing of its own.)
    let after = (crate::gpu::cp::DRAWS.load(std::sync::atomic::Ordering::Relaxed), crate::gpu::cp::PACKETS.load(std::sync::atomic::Ordering::Relaxed));
    assert!(after.0 >= before.0 && after.1 >= before.1);
}

#[test]
fn native_frame_counts_difference_and_skips_difference() {
    let mut a = Counts::default();
    a.draws = 10;
    a.packets = 50;
    let mut b = a;
    b.draws = 14;
    b.packets = 90;
    let d = b.since(&a);
    assert_eq!((d.draws, d.packets), (4, 40));
    let mut s0 = Skips::default();
    s0.note(name::WAIT_TIMEOUT);
    let mut s1 = s0.clone();
    s1.note(name::WAIT_TIMEOUT);
    s1.note(name::FLIP_FAILED);
    let ds = s1.since(&s0);
    assert_eq!(ds.count(name::WAIT_TIMEOUT), 1);
    assert_eq!(ds.count(name::FLIP_FAILED), 1);
    let mut sum = a;
    sum.add(&b);
    assert_eq!(sum.draws, 24);
}

#[test]
fn native_frame_the_flip_sink_is_a_noop_until_one_is_set() {
    // The process's sink: replaced and cleared again (other tests give their reader its own sink).
    struct Count(std::sync::atomic::AtomicU64);
    impl FlipSink for Count {
        fn flip(&self, _: u64, _: u64, _: u32, _: u32, _: u32) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let probe = Arc::new(Count(Default::default()));
    super::set_flip_sink(probe.clone());
    let mut rig = Rig::new();
    rig.run(&private(pop::FLIP, &[1, 0, 0, 0, 0]));
    super::clear_flip_sink();
    rig.run(&private(pop::FLIP, &[1, 0, 0, 0, 0]));
    assert!(probe.0.load(std::sync::atomic::Ordering::Relaxed) >= 1);
}

#[test]
fn native_frame_intake_numbers_and_queues_submissions_with_no_old_preparation() {
    let q = super::super::Queue {
        id: crate::gpu::GFX,
        pending: Default::default(),
        cv: Default::default(),
        done: Default::default(),
        submitted: Default::default(),
        done_cv: Default::default(),
        cp_waiting: Default::default(),
        tid: Default::default(),
    };
    assert_eq!(super::enqueue(&q, Vec::new()), None, "an empty submission is dropped, not numbered");
    assert_eq!(super::enqueue(&q, vec![(BASE, 4)]), Some(1));
    assert_eq!(super::enqueue(&q, vec![(BASE + 64, 8), (BASE + 128, 2)]), Some(2));
    let g = q.pending.lock();
    assert_eq!(g.len(), 2);
    assert_eq!((g[0].index, g[1].index), (1, 2));
    assert_eq!(g[1].bufs, vec![(BASE + 64, 8), (BASE + 128, 2)]);
    assert!(g.iter().all(|s| s.ctl.is_none() && s.native.is_none() && s.observed.is_none() && s.snap.is_none() && s.hashes.is_empty()));
}

/// The registry is one process-wide machine: the tests that drive it take turns.
pub(super) static REGISTRY_TURN: Mutex<()> = Mutex::new(());

fn submission(rig: &mut Rig, words: &[u32]) {
    let at = rig.place(words);
    rig.reader.run_submission(&[(at, words.len() as u32)]);
}

/// Parses a row the way the lane T scorer does: `NFRAME <KIND>` then `key=value` tokens.
fn fields(row: &str) -> (String, std::collections::HashMap<String, String>) {
    let rest = row.strip_prefix("NFRAME ").expect("an NFRAME row");
    let (kind, tail) = rest.split_once(' ').unwrap();
    (kind.to_string(), tail.split(' ').filter_map(|t| t.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect())
}

#[test]
fn native_frame_window_opens_on_the_arm_closes_at_its_flips_and_reports_once() {
    let _turn = REGISTRY_TURN.lock();
    super::reset_registry();
    let mut gfx = Rig::new();
    let mut acb = Rig::named("gpu-acb0x50", 0x50);
    let flip = || private(pop::FLIP, &[1, 0, 0, 0, 0]);
    let draw = || pkt(op::DRAW_INDEX_AUTO, &[3, 0]);
    // Before the window: a flip, draws, an unknown opcode (it stays in the cumulative skip list).
    submission(&mut gfx, &cat(&[draw(), draw(), pkt(0x45, &[1]), flip()]));
    let (rows, stops) = super::window_rows(&mut gfx.reader, true, 0, None);
    assert!(rows.is_empty() && stops.is_empty(), "no window is armed");
    // Armed: the next submission opens it (4 flips long, epoch 7).
    let armed = Some((7, "A", 4));
    let (rows, _) = super::window_rows(&mut gfx.reader, true, 7, armed);
    assert!(rows.is_empty(), "opening prints nothing");
    submission(&mut acb, &cat(&[pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1]), pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1])]));
    let (rows, _) = super::window_rows(&mut acb.reader, false, 7, armed);
    assert!(rows.is_empty(), "not at its flips yet");
    for n in 1..=4 {
        submission(&mut gfx, &cat(&[draw(), draw(), draw(), flip()]));
        let (rows, _) = super::window_rows(&mut gfx.reader, false, 7, armed);
        if n < 4 {
            assert!(rows.is_empty(), "flip {n} of 4");
            continue;
        }
        let parsed: Vec<_> = rows.iter().map(|r| fields(r)).collect();
        let reads: Vec<_> = parsed.iter().filter(|(k, _)| k == "READ").collect();
        let windows: Vec<_> = parsed.iter().filter(|(k, _)| k == "WINDOW").collect();
        assert_eq!(reads.len(), 2, "one READ row per queue: {rows:?}");
        assert_eq!(windows.len(), 1, "exactly one WINDOW row: {rows:?}");
        let g = &reads.iter().find(|(_, f)| f["queue"] == "gfx").unwrap().1;
        // Window totals: the pre-window draws and flip are not in the READ row.
        assert_eq!((g["draws"].as_str(), g["flips"].as_str(), g["submits"].as_str()), ("12", "4", "4"));
        let a = &reads.iter().find(|(_, f)| f["queue"] == "acb0x50").unwrap().1;
        assert_eq!((a["dispatches"].as_str(), a["draws"].as_str(), a["flips"].as_str()), ("2", "0", "0"));
        for key in ["packets", "draws", "dispatches", "indirect_draws", "indirect_dispatches", "copies", "fills", "labels", "waits", "flips", "submits", "ms_per_flip"] {
            assert!(g.contains_key(key), "READ lacks {key}");
        }
        // The counted skip list is cumulative: the unknown opcode met before the window is in it.
        let skip: Vec<_> = parsed.iter().filter(|(k, _)| k == "SKIP").collect();
        assert_eq!(skip.len(), 1);
        assert_eq!((skip[0].1["name"].as_str(), skip[0].1["count"].as_str()), ("unknown_op_0x45", "1"));
        assert_eq!((windows[0].1["flips"].as_str(), windows[0].1["unknown_ops"].as_str()), ("4", "1"));
        assert!(parsed.iter().all(|(k, _)| k != "STOP"));
    }
    // The window is reported: the same arm does not open it again, and no second WINDOW row appears.
    submission(&mut gfx, &cat(&[draw(), flip()]));
    assert!(super::window_rows(&mut gfx.reader, true, 7, armed).0.is_empty());
    submission(&mut gfx, &cat(&[draw(), flip()]));
    assert!(super::window_rows(&mut gfx.reader, false, 7, armed).0.is_empty());
    super::reset_registry();
}

#[test]
fn native_frame_a_stop_closes_the_window_at_once_and_prints_its_row() {
    let _turn = REGISTRY_TURN.lock();
    super::reset_registry();
    let mut gfx = Rig::new();
    let armed = Some((9, "A", 128));
    assert!(super::window_rows(&mut gfx.reader, true, 9, armed).0.is_empty());
    // A type-1 header: no known length, the stream cannot be followed.
    submission(&mut gfx, &[0x4000_0000]);
    let (rows, stops) = super::window_rows(&mut gfx.reader, false, 9, armed);
    assert!(stops.is_empty(), "inside a window the stop is a window row");
    let parsed: Vec<_> = rows.iter().map(|r| fields(r)).collect();
    let stop: Vec<_> = parsed.iter().filter(|(k, _)| k == "STOP").collect();
    assert_eq!(stop.len(), 1, "{rows:?}");
    assert_eq!(stop[0].1["name"], name::STOP_BAD_HEADER);
    assert_eq!(parsed.iter().filter(|(k, _)| k == "WINDOW").count(), 1);
    // Outside a window a stop is its own row.
    super::reset_registry();
    let mut gfx = Rig::new();
    submission(&mut gfx, &[0x4000_0000]);
    let (rows, stops) = super::window_rows(&mut gfx.reader, false, 0, None);
    assert!(rows.is_empty());
    assert_eq!(stops, vec![format!("NFRAME STOP name={} queue=gfx", name::STOP_BAD_HEADER)]);
    super::reset_registry();
}

#[test]
fn native_frame_status_rows_are_whole_boot_totals_in_the_scorers_shape() {
    let _turn = REGISTRY_TURN.lock();
    super::reset_registry();
    let mut gfx = Rig::new();
    let mut acb = Rig::named("gpu-acb0x50", 0x50);
    let flip = || private(pop::FLIP, &[1, 0, 0, 0, 0]);
    let draw = || pkt(op::DRAW_INDEX_AUTO, &[3, 0]);
    // No window is armed at all: the status rows still count from the boot's start.
    for _ in 0..3 {
        submission(&mut gfx, &cat(&[draw(), draw(), pkt(0x45, &[1]), flip()]));
        assert!(super::window_rows(&mut gfx.reader, false, 0, None).0.is_empty());
    }
    submission(&mut acb, &cat(&[pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1])]));
    let _ = super::window_rows(&mut acb.reader, false, 0, None);
    let rows = super::status_rows();
    let parsed: Vec<_> = rows.iter().map(|r| fields(r)).collect();
    let reads: Vec<_> = parsed.iter().filter(|(k, _)| k == "READ").collect();
    assert_eq!(reads.len(), 2, "{rows:?}");
    let g = &reads.iter().find(|(_, f)| f["queue"] == "gfx").unwrap().1;
    assert_eq!((g["draws"].as_str(), g["flips"].as_str(), g["submits"].as_str()), ("6", "3", "3"), "{rows:?}");
    let a = &reads.iter().find(|(_, f)| f["queue"] == "acb0x50").unwrap().1;
    assert_eq!((a["dispatches"].as_str(), a["submits"].as_str()), ("1", "1"));
    let skip: Vec<_> = parsed.iter().filter(|(k, _)| k == "SKIP").collect();
    assert_eq!((skip.len(), skip[0].1["name"].as_str(), skip[0].1["count"].as_str()), (1, "unknown_op_0x45", "3"));
    let windows: Vec<_> = parsed.iter().filter(|(k, _)| k == "WINDOW").collect();
    assert_eq!(windows.len(), 1, "exactly one WINDOW row");
    assert_eq!((windows[0].1["flips"].as_str(), windows[0].1["unknown_ops"].as_str()), ("3", "3"));
    // No present totals registered: no PRESENT row (a gap, not a made-up number), only a note the scorer does not read.
    assert!(parsed.iter().all(|(k, _)| k != "PRESENT"), "{rows:?}");
    assert!(rows.iter().any(|r| r.starts_with("NFRAME NOTE present_totals=unwired")));
    // With the worker's totals: PRESENT carries flips_seen (the sink calls), presented and dropped.
    super::set_present_totals(Arc::new(|| (5, 2)));
    let rows = super::status_rows();
    let present: Vec<_> = rows.iter().map(|r| fields(r)).filter(|(k, _)| k == "PRESENT").collect();
    assert_eq!(present.len(), 1, "{rows:?}");
    assert_eq!((present[0].1["presented"].as_str(), present[0].1["dropped"].as_str()), ("5", "2"));
    assert!(present[0].1["flips_seen"].parse::<u64>().unwrap() >= 3, "the sink was called for each flip");
    *super::PRESENT_TOTALS.write() = None;
    // A stop is in the totals for good.
    submission(&mut gfx, &[0x4000_0000]);
    let _ = super::window_rows(&mut gfx.reader, false, 0, None);
    assert!(super::status_rows().iter().any(|r| r == &format!("NFRAME STOP name={} queue=gfx", name::STOP_BAD_HEADER)));
    super::reset_registry();
}

#[test]
fn native_frame_agc_driver_submit_callers_skip_the_old_preparation_in_a_native_boot() {
    // hle/libs/agcdriver.rs: both callers of `gpu::submit` take the selector before any old-core preparation.
    let src = include_str!("../../hle/libs/agcdriver.rs");
    let one = &src[src.find("fn submit_one(").unwrap()..src.find("/// `submit_many` in a native frame").unwrap()];
    let many = &src[src.find("unsafe fn submit_many(").unwrap()..src.find("sysv! {").unwrap()];
    let common = ["sealing_active", "obs::lower", "obs::enabled", "TickPair"];
    for (which, body, extra) in [("submit_one", one, &["take_attempt"][..]), ("submit_many", many, &["submit_failed", "SubmitEntries"][..])] {
        let selector = body.find("native_frame::selected()").unwrap_or_else(|| panic!("{which} has no native selector"));
        for old in common.iter().chain(extra) {
            let at = body.find(old).unwrap_or_else(|| panic!("{which} lost {old}"));
            assert!(selector < at, "{which}: {old} runs before the native selector");
        }
    }
    // The native path itself calls none of them.
    let native = &src[src.find("unsafe fn submit_many_native(").unwrap()..src.find("unsafe fn submit_many(").unwrap()];
    for old in ["sealing_active", "take_attempt", "obs::", "np::", "TickPair"] {
        assert!(!native.contains(old), "submit_many_native uses {old}");
    }
    let selected_one = &one[one.find("native_frame::selected()").unwrap()..one.find("let entry;").unwrap()];
    assert!(selected_one.contains("return;") && !selected_one.contains("take_attempt"));
}

/// The text of `src` without comment lines.
fn code_only(src: &str) -> Vec<&str> {
    src.lines().filter(|l| !l.trim_start().starts_with("//")).collect()
}

#[test]
fn native_boot_gates_stay_down_by_name() {
    use super::boot::{down_by, Old};
    // The decision is the one switch: on in a native boot for every machine, off everywhere else (nothing changes then).
    for what in Old::ALL {
        assert!(down_by(true, what), "{what:?}");
        assert!(!down_by(false, what), "{what:?}");
    }
    // Each gate has its own named log line (`native_boot: ...`), and a bit of its own for the once-only log.
    let mut seen = std::collections::HashSet::new();
    for what in Old::ALL {
        assert!(what.line().starts_with("native_boot: "), "{what:?}");
        assert!(seen.insert(what.line()), "{what:?} shares a line");
    }
    // This test process never selected the native reader: a gate stays up and logs nothing.
    if std::env::var_os("DS_NATIVE_FRAME").is_none() {
        for what in Old::ALL {
            assert!(!super::boot::down(what));
        }
    }
}

#[test]
fn native_boot_reaches_no_old_machinery() {
    // Every start site of the old core's start-up machinery sits behind its `native_frame::boot` gate, so a native boot
    // (DS_NATIVE_FRAME=1) never opens the old pipeline cache, runs the startup preload, or starts the resident mirror or front end 2.
    const GATE: &str = "native_frame::boot::down(";
    // The sites by file: nothing else in the crate may call them.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut calls: Vec<(String, usize, String)> = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let name = p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
                // (Test files and the module that holds these names in its docs and strings are not start sites.)
                if name.ends_with("tests.rs") || name.contains("_tests.rs") || name.starts_with("gpu/native_frame/boot.rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&p).unwrap();
                for (i, l) in code_only(&text).iter().enumerate() {
                    for site in ["fe2::init()", "resident::init()", "preload::run()", "pcache::set_dir(", "pcache::set_identity("] {
                        if l.contains(site) {
                            calls.push((name.clone(), i, site.to_string()));
                        }
                    }
                }
            }
        }
    }
    let mut names: Vec<String> = calls.iter().map(|(f, _, s)| format!("{f} {s}")).collect();
    names.sort();
    names.dedup();
    assert_eq!(
        names,
        [
            "gpu/exec.rs fe2::init()",
            "gpu/exec.rs resident::init()",
            "gpu/vk/mod.rs pcache::set_identity(",
            "main.rs pcache::set_dir(",
            "main.rs preload::run()",
        ],
        "a start site was added or moved: gate it by `native_frame::boot` and list it here"
    );
    // main.rs: the pipeline store opens only inside `if !down(PipelineCache) {`; the preload runs only after its reason says no
    // (`skip_reason` names the native boot first).
    let main = code_only(include_str!("../../main.rs"));
    let gate = main.iter().position(|l| l.contains(GATE) && l.contains("Old::PipelineCache")).expect("main.rs lost the pipeline cache gate");
    assert!(main[gate].trim_start().starts_with("if !"), "{}", main[gate]);
    let close = gate + main[gate..].iter().position(|l| *l == "    }").expect("gate block end");
    for (f, i, s) in &calls {
        if f == "main.rs" && s == "pcache::set_dir(" {
            assert!(*i > gate && *i < close, "main.rs line {i}: pcache::set_dir outside the native boot gate");
        }
    }
    let pre = code_only(include_str!("../preload.rs"));
    let at = pre.iter().position(|l| l.contains("pub fn skip_reason(")).unwrap();
    assert!(pre[at + 1].contains(GATE) && pre[at + 1].contains("Old::StartupPreload"), "{}", pre[at + 1]);
    assert!(pre[at + 2].contains("native boot"), "the reason must say native boot: {}", pre[at + 2]);
    let run = main.iter().position(|l| l.contains("preload::run()")).unwrap();
    assert!(main[run - 2].contains("preload::skip_reason(") && main[run - 1].contains("Some(why)"), "preload::run is not behind skip_reason");
    // vk::init: the old store's identity and pipeline binaries are skipped in a native boot.
    let vk = code_only(include_str!("../vk/mod.rs"));
    let nb = vk.iter().position(|l| l.contains("let native_boot =")).expect("vk lost the native boot flag");
    assert!(vk[nb].contains(GATE) && vk[nb].contains("Old::PipelineCache"), "{}", vk[nb]);
    let ident = vk.iter().position(|l| l.contains("pcache::set_identity(")).unwrap();
    assert!(ident > nb && vk[ident - 1].trim() == "if !tool && !native_boot {", "set_identity is not behind the native boot flag");
    let pb = vk.iter().position(|l| l.contains("let want_pbins =")).unwrap();
    assert!(vk[pb].contains("!native_boot"), "{}", vk[pb]);
    // exec::enabled: resident (and its self-tests) and front end 2 start only when their gate is up.
    let exec = code_only(include_str!("../exec.rs"));
    let en = exec.iter().position(|l| l.contains("pub fn enabled() -> bool {")).unwrap();
    let body = &exec[en..en + 60];
    let at = |s: &str| body.iter().position(|l| l.contains(s)).unwrap_or_else(|| panic!("exec::enabled lost {s}"));
    let (r_down, f_down) = (at("let resident_down ="), at("let fe2_down ="));
    assert!(body[r_down].contains("Old::Resident") && body[f_down].contains("Old::FrontEnd2"));
    for (start, flag) in [("resident::init()", "if !resident_down {"), ("resident::section_test_maybe()", "if !resident_down {"), ("resident::mixed_test_maybe()", "if !resident_down {"), ("resident::protect_test_maybe()", "if !resident_down {"), ("fe2::init()", "if !fe2_down {")] {
        let s = at(start);
        let guard = body[..s].iter().rposition(|l| l.trim_start().starts_with("if ")).expect("an `if` before the start");
        assert_eq!(body[guard].trim(), flag, "{start} is not behind {flag}");
        assert!(guard > r_down.max(f_down), "{start}: its gate flag is taken after it");
    }
    // The old pipeline precompile threads: neither entry point queues a program or starts a worker in a native boot.
    let pc = code_only(include_str!("../precompile.rs"));
    for sig in ["pub fn created(addr: u64", "pub fn created_graphics(addr: u64"] {
        let at = pc.iter().position(|l| l.contains(sig)).unwrap_or_else(|| panic!("precompile lost {sig}"));
        assert!(pc[at + 1].contains(GATE) && pc[at + 1].contains("Old::Precompile"), "{sig}: {}", pc[at + 1]);
    }
    // The readback hooks (cullread) do not ask the old executor's table in a native boot.
    let cull = code_only(include_str!("../../cullread.rs"));
    // Both the simple wrapper and the observing read must use the same native result.
    let body_of = |name: &str| {
        let start = cull.iter().position(|l| l.starts_with(name)).unwrap_or_else(|| panic!("lost {name}"));
        let end = start + cull[start..].iter().position(|l| *l == "}").expect("read function end");
        &cull[start..end]
    };
    let wrapper = body_of("fn live_wait(");
    assert!(wrapper.iter().any(|l| l.trim() == "live_wait_observed(site, start, len, cached, |_| {})"), "live_wait must forward the observed result");
    let observed = body_of("fn live_wait_observed(");
    let arm = |text: &str| observed.iter().position(|l| l.trim() == text).unwrap_or_else(|| panic!("missing live_wait_observed arm {text}"));
    assert!(arm("None if crate::gpu::native_frame::selected() => Some(vis::NO_PENDING),") < arm("None => None,"), "native reads must never reach the old table");
}

// ---------------------------------------------------------------------------------------------
// Coverage round R12: command-stream packets, events, waits and flips (every test below names the rows it exercises)
// ---------------------------------------------------------------------------------------------

/// The opcodes of the never-seen rows pm4-8 to pm4-154 (PAL `gfx9_plus_merged_pm4_it_opcodes.h` and Mesa `sid.h` name them; the reader carries none out).
const R12_UNKNOWN_OPS: [u32; 111] = [0x17, 0x19, 0x1D, 0x1E, 0x1F, 0x21, 0x23, 0x2E, 0x32, 0x33, 0x34, 0x36, 0x39, 0x3A, 0x3B, 0x3D, 0x41, 0x43, 0x44, 0x45, 0x47, 0x48, 0x4A, 0x4C, 0x4D, 0x4E, 0x4F, 0x51, 0x52, 0x53, 0x54, 0x55, 0x57, 0x5A, 0x5B, 0x5C, 0x5D, 0x5F, 0x60, 0x61, 0x62, 0x64, 0x6B, 0x6C, 0x6D, 0x6E, 0x71, 0x72, 0x73, 0x74, 0x75, 0x78, 0x7C, 0x7D, 0x7E, 0x80, 0x81, 0x83, 0x84, 0x85, 0x86, 0x88, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F, 0x90, 0x91, 0x92, 0x94, 0x95, 0x98, 0x99, 0x9A, 0x9C, 0x9D, 0x9E, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF, 0xB1, 0xB2, 0xB3, 0xB4, 0xB7, 0xB8, 0xB9, 0xBA, 0xBB, 0xBD, 0xBE, 0xD0, 0xD1, 0xEF, 0xF0, 0xFE, 0xFF];

fn with_header_bits(mut v: Vec<u32>, bits: u32) -> Vec<u32> {
    v[0] |= bits;
    v
}

/// Rows pm4-8 .. pm4-154 (the opcodes without a rule): each is skipped by name with its own opcode, the walk goes on at the next packet, no register,
/// count or memory changes; and a stream without such an opcode names nothing (the must-change-nothing case).
#[test]
fn r12_every_opcode_without_a_rule_is_refused_by_name_with_its_opcode_and_changes_nothing() {
    for &opcode in &R12_UNKNOWN_OPS {
        let mut rig = Rig::new();
        let before = rig.reader.state();
        rig.run(&cat(&[pkt(opcode, &[0xDEAD_BEEF, 1, 2]), pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1])]));
        let want = format!("unknown_op_{opcode:#04x}");
        assert_eq!(named_skips(&rig), vec![(want, 1)], "{opcode:#x}");
        assert!(rig.reader.stops.is_empty(), "{opcode:#x}");
        let c = rig.counts();
        assert_eq!((c.packets, c.dispatches, c.draws, c.events), (2, 1, 0, 0), "{opcode:#x}");
        assert!(rig.reader.state() == before, "{opcode:#x}: no base or state changed");
        assert_eq!(rig.reader.reg(Space::Ctx, 0), 0);
    }
    // Must change nothing: the packets the reader has a rule for name nothing.
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::SET_CONTEXT_REG, &[0x10, 1]), pkt(op::EVENT_WRITE, &[0x14]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
}

/// Rows pm4-162 (header shaderType) and pm4-163 (header resetFilterCam): PAL's header bits 1 and 2. The reader reads shaderType only in SET_BASE
/// (where PAL and the title's library define it); a packet of any other kind with either bit set (or both) gives the same registers, memory,
/// counts and names as without.
#[test]
fn r12_the_header_bits_shader_type_and_reset_filter_cam_change_nothing_outside_set_base() {
    let at = BASE + 0x8_0000;
    let stream = |bits: u32| {
        cat(&[
            with_header_bits(pkt(op::SET_CONTEXT_REG, &[0x10, 0xAAAA, 0xBBBB]), bits),
            with_header_bits(pkt(op::SET_SH_REG, &[0x20, 0xCCCC]), bits),
            with_header_bits(pkt(op::SET_UCONFIG_REG, &[0x30, 0xDDDD]), bits),
            with_header_bits(pkt(op::WRITE_DATA, &[5 << 8, lo(at), hi(at), 7]), bits),
            with_header_bits(release(at + 8, 9, 1, 1, 3), bits),
            with_header_bits(pkt(op::EVENT_WRITE, &[0x14]), bits),
            with_header_bits(pkt(op::DRAW_INDEX_AUTO, &[3, 0]), bits),
        ])
    };
    let mut plain = Rig::new();
    plain.run(&stream(0));
    for bits in [2u32, 4, 6] {
        let mut rig = Rig::new();
        rig.run(&stream(bits));
        for (space, i) in [(Space::Ctx, 0x10), (Space::Ctx, 0x11), (Space::Sh, 0x20), (Space::Uc, 0x30)] {
            assert_eq!(rig.reader.reg(space, i), plain.reader.reg(space, i), "bits {bits}");
        }
        assert_eq!((rig.host.get(at), rig.host.get(at + 8)), (7, 9));
        assert_eq!(rig.counts().draws, plain.counts().draws);
        assert_eq!(named_skips(&rig), named_skips(&plain), "bits {bits}");
    }
}

/// Rows pm4-164, pm4-167 .. pm4-171 (SET_BASE base_index 0 and 3 to 15, and index 2 of the graphics type): every base_index of the 4-bit field in
/// both shader types: only (1, either), (2, compute) and (5, either: DMA_DATA's indirect base) set a base; every other pair is named `set_base_unknown` and makes both bases unknown.
#[test]
fn r12_every_set_base_index_in_both_shader_types_is_a_base_or_named() {
    let a = BASE + 0x1000;
    for index in 0u32..16 {
        for compute in [false, true] {
            let mut rig = Rig::new();
            let words = pkt(op::SET_BASE, &[index, lo(a), hi(a)]);
            rig.run(&if compute { with_header_bits(words, 2) } else { words });
            let defined = index == 1 || index == 5 || (index == 2 && compute);
            assert_eq!(rig.skip(name::SET_BASE_UNKNOWN), if defined { 0 } else { 1 }, "index {index} compute {compute}");
            assert_eq!(rig.reader.bases_unknown == 3, !defined, "index {index} compute {compute}");
            // base_index 5 (`indirect_data_base`) is its own base: it changes neither indirect-draw base.
            assert_eq!(rig.reader.indirect_data_base[compute as usize], if index == 5 { super::savefmt::DataBase::Set(a) } else { super::savefmt::DataBase::Absent }, "index {index} compute {compute}");
        }
    }
}

/// Rows pm4-173 .. pm4-176 (CLEAR_STATE.cmd): PAL `PFP_CLEAR_STATE_cmd_enum` 0 clear_state, 1 push_state, 2 pop_state, 3 push_clear_state; a value above 3
/// is named with its value and does nothing. (The values cleared to by cmd 0 and 3 are ctx-1070, round R13's question.)
#[test]
fn r12_clear_state_decodes_all_four_cmds_and_names_a_value_above_them() {
    let clear = |cmd: u32| pkt(op::CLEAR_STATE, &[cmd]);
    let set = |v: u32| pkt(op::SET_CONTEXT_REG, &[0x10, v]);
    // The value a clear leaves in the register is the file's reset value (round R13 owns those); here only that it is not the value set.
    let cleared = {
        let mut rig = Rig::new();
        rig.run(&clear(0));
        rig.reader.reg(Space::Ctx, 0x10)
    };
    assert_ne!(cleared, 5);
    // 1 push, change, 2 pop: the pushed value is back.
    let mut rig = Rig::new();
    rig.run(&cat(&[set(5), clear(1), set(9), clear(2)]));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x10), 5);
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    // 3 push then clear: the value is cleared, a pop brings it back.
    let mut rig = Rig::new();
    rig.run(&cat(&[set(5), clear(3)]));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x10), cleared);
    rig.run(&clear(2));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x10), 5);
    // 0 clears and pushes nothing: a pop after it has nothing to pop.
    let mut rig = Rig::new();
    rig.run(&cat(&[set(5), clear(0), clear(2)]));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x10), cleared);
    assert_eq!(rig.skip(name::CONTEXT_POP_EMPTY), 1);
    // The reserved bits above the field are not the command; a value above 3 is named and changes nothing.
    for cmd in 4u32..16 {
        let mut rig = Rig::new();
        rig.run(&cat(&[set(5), clear(cmd)]));
        assert_eq!(rig.reader.reg(Space::Ctx, 0x10), 5, "cmd {cmd}");
        assert_eq!(named_skips(&rig), vec![(format!("clear_state_cmd_unknown:{cmd}"), 1)]);
    }
    let mut rig = Rig::new();
    rig.run(&cat(&[set(5), clear(0xFFFF_FFF0)]));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x10), cleared, "bits 31:4 are reserved: the command is 0");
}

/// Rows pm4-197 .. pm4-200 (INDIRECT_BUFFER fields): size 19:0, chain 20, pre_ena 21, vmid 27:24, cache_policy 29:28, pre_resume 30 (PAL).
/// pre_ena and every cache_policy are followed as plain; a nonzero vmid or pre_resume is named and the buffer is not followed.
#[test]
fn r12_indirect_buffer_fields_are_followed_or_named() {
    let child = |rig: &mut Rig| rig.place(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
    let run = |control: u32| {
        let mut rig = Rig::new();
        let c = child(&mut rig);
        rig.run(&pkt(op::INDIRECT_BUFFER, &[lo(c), hi(c), control | 3]));
        rig
    };
    for control in [0u32, 1 << 21, 1 << 23, 1 << 28, 2 << 28, 3 << 28, (1 << 21) | (3 << 28)] {
        let rig = run(control);
        assert_eq!(rig.counts().draws, 1, "control {control:#x}");
        assert!(rig.reader.skips.is_empty(), "control {control:#x}");
    }
    for vmid in 1u32..16 {
        let rig = run(vmid << 24);
        assert_eq!(rig.counts().draws, 0, "vmid {vmid}");
        assert_eq!(named_skips(&rig), vec![("indirect_buffer_field_unmodelled:1".to_string(), 1)]);
    }
    let rig = run(1 << 30);
    assert_eq!(rig.counts().draws, 0);
    assert_eq!(named_skips(&rig), vec![("indirect_buffer_field_unmodelled:2".to_string(), 1)]);
}

/// Rows pm4-299 .. pm4-362, pm4-363, pm4-367, pm4-365, pm4-366, pm4-368, pm4-369 (EVENT_WRITE): every event type 0 to 63 with index 0 and 4 (PAL
/// `ME_EVENT_WRITE_event_index_enum`: no address word is defined for them) writes no memory and names nothing but the types the reader already names
/// (the occlusion, pipeline statistics and streamout statistics events); every other index is named `event_index_unmodelled` unless it is the one
/// the event type's own address form uses.
#[test]
fn r12_every_event_type_with_index_0_or_4_writes_nothing_and_every_other_index_is_named() {
    let at = BASE + 0x8_0000;
    let typed = |e: u32| matches!(e, 0x01..=0x03 | 0x15 | 0x1E | 0x20 | 0x38..=0x3A);
    for event in 0u32..64 {
        for index in [0u32, 4] {
            let mut rig = Rig::new();
            rig.run(&pkt(op::EVENT_WRITE, &[event | index << 8]));
            assert_eq!(rig.host.get(at), 0);
            assert_eq!(rig.counts().events, 1, "{event:#x}");
            assert_eq!(rig.skip(name::EVENT_INDEX_UNMODELLED), 0, "{event:#x}/{index}");
            assert_eq!(rig.reader.skips.is_empty(), !typed(event), "{event:#x}/{index}: only the typed events are named");
        }
        for index in [1u32, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            let mut rig = Rig::new();
            rig.run(&pkt(op::EVENT_WRITE, &[event | index << 8, lo(at), hi(at)]));
            let own_form = matches!((event, index), (0x15 | 0x39, 1) | (0x1E, 2) | (0x01..=0x03 | 0x20, 3));
            let want = if typed(event) || own_form { 0 } else { 1 };
            assert_eq!(rig.skip(name::EVENT_INDEX_UNMODELLED), want, "{event:#x}/{index}");
            assert_eq!(rig.host.get(at), 0, "an event writes nothing to memory");
        }
    }
    let mut rig = Rig::new();
    rig.run(&pkt(op::EVENT_WRITE, &[0x04 | 5 << 8]));
    assert_eq!(named_skips(&rig), vec![("event_index_unmodelled:5".to_string(), 1)]);
}

/// Rows pm4-178 .. pm4-183 (ACQUIRE_MEM): PAL's coher_cntl, coher_size, coher_base, poll_interval, gcr_cntl and engine_sel are cache actions and
/// polling; every bit of every dword gives the same state as the all-zero packet: no register, no memory, no name, one event counted.
#[test]
fn r12_acquire_mem_every_bit_of_every_field_changes_nothing() {
    let zero = [0u32; 7];
    let mut base = Rig::new();
    base.run(&pkt(op::ACQUIRE_MEM, &zero));
    for dw in 0..7 {
        for bit in 0..32 {
            let mut w = zero;
            w[dw] = 1 << bit;
            let mut rig = Rig::new();
            rig.run(&pkt(op::ACQUIRE_MEM, &w));
            assert!(rig.reader.skips.is_empty(), "dw {dw} bit {bit}");
            assert_eq!((rig.counts().events, rig.counts().packets), (base.counts().events, base.counts().packets), "dw {dw} bit {bit}");
            assert!(rig.reader.state() == base.reader.state(), "dw {dw} bit {bit}");
        }
    }
}

/// Rows pm4-202 .. pm4-215 and fix-21 (WRITE_DATA): dst_sel 0 register, 1, 2, 5 memory, the other values named; wr_confirm, every cache_policy and
/// engine_sel 0 and 1 do not change the words written; engine_sel 2 and 3 are named and write nothing; a register outside the windows is named.
#[test]
fn r12_write_data_selectors_and_hints() {
    let at = BASE + 0x8_0000;
    let write = |c: u32| {
        let mut rig = Rig::new();
        rig.run(&pkt(op::WRITE_DATA, &[c, lo(at), hi(at), 0x1234]));
        rig
    };
    for dst in 0u32..16 {
        let rig = write(dst << 8);
        let memory = matches!(dst, 1 | 2 | 5);
        assert_eq!(rig.host.get(at) == 0x1234, memory, "dst {dst}");
        if dst == 0 {
            // The address is a register address: BASE + 0x8_0000 is outside the three windows.
            assert_eq!(named_skips(&rig), vec![("reg_beyond_file:2".to_string(), 1)]);
        } else if !memory {
            assert_eq!(named_skips(&rig), vec![(format!("write_data_dst_{dst}"), 1)], "dst {dst}");
        } else {
            assert!(rig.reader.skips.is_empty());
        }
    }
    for hint in [0u32, 1 << 20, 1 << 25, 2 << 25, 3 << 25, (1 << 20) | (3 << 25)] {
        for engine in [0u32, 1] {
            let rig = write((5 << 8) | hint | (engine << 30));
            assert_eq!(rig.host.get(at), 0x1234, "hint {hint:#x} engine {engine}");
            assert!(rig.reader.skips.is_empty());
        }
    }
    for engine in [2u32, 3] {
        let rig = write((5 << 8) | (engine << 30));
        assert_eq!(rig.host.get(at), 0);
        assert_eq!(named_skips(&rig), vec![("cp_engine_sel_undefined:0x37".to_string(), 1)]);
    }
    // A register inside a window is written.
    let mut rig = Rig::new();
    rig.run(&pkt(op::WRITE_DATA, &[0, 0xB000 / 4 + 3, 0, 0x55]));
    assert_eq!(rig.reader.reg(Space::Sh, 3), 0x55);
    assert!(rig.reader.skips.is_empty());
}

/// Rows pm4-220 .. pm4-245 and the register rows: COPY_DATA src_sel 0 to 15 and dst_sel 0 to 15, the hints and engine_sel, pq_exe_status.
#[test]
fn r12_copy_data_selectors_and_hints() {
    let (src, dst) = (BASE + 0x9_0000, BASE + 0x9_1000);
    let copy = |c: u32, rig: &mut Rig| {
        rig.host.put(src, &[0x77, 0x88]);
        rig.run(&pkt(op::COPY_DATA, &[c, lo(src), hi(src), lo(dst), hi(dst)]));
    };
    for s in 0u32..16 {
        let mut rig = Rig::new();
        copy(s | (5 << 8), &mut rig);
        let ok = matches!(s, 1 | 2 | 5);
        let c = rig.counts();
        // The census labels (not refusals): sources 9 and 10 are the one device stamp, 10 also under its own label; no other source is counted.
        assert_eq!(
            (c.gpu_clock_refclk_100mhz, c.copy_data_system_clock_as_device_stamp, c.release_mem_system_clock_as_device_stamp),
            (matches!(s, 9 | 10) as u64, (s == 10) as u64, 0),
            "src {s}"
        );
        if s == 0 {
            // src is a register address: outside the windows here.
            assert_eq!(named_skips(&rig), vec![("reg_beyond_file:3".to_string(), 1)]);
            assert_eq!(rig.host.get(dst), 0);
        } else if s == 9 || s == 10 {
            // Sources 9 (gpu_clock_count) and 10 (system_clock_count) are one device timestamp: no device stream measures it in this rig, named and not
            // written; source 10 is no longer `copy_data_src_10`.
            assert_eq!(named_skips(&rig), vec![("gpu_stamp_not_measured".to_string(), 1)], "src {s}");
            assert_eq!(rig.host.get(dst), 0, "src {s}");
        } else if ok {
            assert_eq!(named_skips(&rig), vec![], "src {s}");
            assert_ne!(rig.host.get(dst), 0, "src {s}");
        } else {
            assert_eq!(named_skips(&rig), vec![(format!("copy_data_src_{s}"), 1)], "src {s}");
            assert_eq!(rig.host.get(dst), 0, "src {s}: nothing is written for a value no source defines");
        }
    }
    for d in 0u32..16 {
        let mut rig = Rig::new();
        copy(5 | (d << 8), &mut rig);
        let memory = matches!(d, 1 | 2 | 5);
        assert_eq!(rig.host.get(dst) != 0, memory, "dst {d}");
        if d == 0 {
            // The destination is a register address, outside the three windows here.
            assert_eq!(named_skips(&rig), vec![("reg_beyond_file:2".to_string(), 1)]);
        } else if !memory {
            assert_eq!(named_skips(&rig), vec![(format!("copy_data_dst_{d}"), 1)], "dst {d}");
        }
    }
    for hint in [0u32, 1 << 20, 1 << 13, 3 << 13, 3 << 25, (1 << 20) | (2 << 13) | (1 << 25)] {
        for engine in [0u32, 1] {
            let mut rig = Rig::new();
            copy(5 | (5 << 8) | hint | (engine << 30), &mut rig);
            assert_ne!(rig.host.get(dst), 0, "hint {hint:#x}");
            assert!(rig.reader.skips.is_empty());
        }
    }
    for engine in [2u32, 3] {
        let mut rig = Rig::new();
        copy(5 | (5 << 8) | (engine << 30), &mut rig);
        assert_eq!(named_skips(&rig), vec![("cp_engine_sel_undefined:0x40".to_string(), 1)]);
        assert_eq!(rig.host.get(dst), 0);
    }
    let mut rig = Rig::new();
    copy(5 | (5 << 8) | (1 << 29), &mut rig);
    assert_eq!(named_skips(&rig), vec![("copy_data_pq_exe_status_unmodelled".to_string(), 1)]);
    // A register in a window is copied; the occlusion counters (rows sh-0699 .. sh-0707, HI and LOW) are named and not read.
    let mut rig = Rig::new();
    rig.run(&pkt(op::SET_SH_REG, &[2, 0xFACE]));
    rig.run(&pkt(op::COPY_DATA, &[(5 << 8), 0xB000 + 8, 0, lo(dst), hi(dst)]));
    assert_eq!(rig.host.get(dst), 0xFACE);
    assert!(rig.reader.skips.is_empty());
    for counter in [0x30F00u32, 0x30F04, 0x30F0C, 0x30F14, 0x30F1C, 0x30FF8, 0x30FFC] {
        let mut rig = Rig::new();
        rig.run(&cat(&[pkt(op::SET_UCONFIG_REG, &[(counter - 0x30000) / 4, 0x1234]), pkt(op::COPY_DATA, &[(5 << 8), counter, 0, lo(dst), hi(dst)])]));
        assert_eq!(rig.host.get(dst), 0, "{counter:#x}");
        assert_eq!(named_skips(&rig), vec![("occlusion_counter_not_measured".to_string(), 1)], "{counter:#x}");
        // The neighbours are ordinary registers.
        let mut other = Rig::new();
        other.run(&cat(&[pkt(op::SET_UCONFIG_REG, &[(0x30F20 - 0x30000) / 4, 0x1234]), pkt(op::COPY_DATA, &[(5 << 8), 0x30F20, 0, lo(dst), hi(dst)])]));
        assert_eq!(other.host.get(dst), 0x1234);
    }
}

/// Rows pm4-247 .. pm4-260 (DMA_DATA): dst_sel 2 (dst_nowhere) writes nothing, the indirect bits and a GDS source are named, the hints are no change.
#[test]
fn r12_dma_data_selectors_and_hints() {
    let (src, dst) = (BASE + 0x9_0000, BASE + 0x9_1000);
    let run = |c1: u32, c6: u32| {
        let mut rig = Rig::new();
        rig.host.put(src, &[0x11, 0x22, 0x33, 0x44]);
        rig.run(&pkt(op::DMA_DATA, &[c1, lo(src), hi(src), lo(dst), hi(dst), c6]));
        rig
    };
    // dst_sel 0 and 3 are memory; 2 goes nowhere; 1 is GDS (named).
    for (dst_sel, wrote) in [(0u32, true), (3, true), (2, false)] {
        let rig = run(dst_sel << 20, 16);
        assert_eq!(rig.host.get(dst) == 0x11, wrote, "dst_sel {dst_sel}");
        assert!(rig.reader.skips.is_empty());
    }
    assert_eq!(named_skips(&run(1 << 20, 16)), vec![("dma_data_dst_register_or_gds".to_string(), 1)]);
    // The hints: cache policies, cp_sync, engine_sel, raw_wait, dis_wc.
    for (c1, c6) in [(1u32, 16u32), (3 << 13, 16), (3 << 25, 16), (1 << 31, 16), (0, 16 | 1 << 30), (0, 16 | 1 << 31)] {
        let rig = run(c1, c6);
        assert_eq!(rig.host.get(dst + 12), 0x44, "{c1:#x} {c6:#x}");
        assert!(rig.reader.skips.is_empty(), "{c1:#x} {c6:#x}");
    }
    for c1 in [2u32, 4, 6] {
        let rig = run(c1, 16);
        assert_eq!(rig.host.get(dst), 0);
        assert_eq!(named_skips(&rig), vec![("dma_data_indirect_no_base".to_string(), 1)]);
    }
    // A GDS source (src_sel 1) is named and writes nothing.
    let rig = run(1 << 29, 16);
    assert_eq!(rig.host.get(dst), 0);
    assert_eq!(named_skips(&rig), vec![("dma_data_src_register_or_gds".to_string(), 1)]);
    // A register source (sas): a counter register is named and not read; a register in a window is copied.
    let rig = run(0, 16 | 1 << 26);
    assert_eq!(rig.host.get(dst), 0, "{:?}", named_skips(&rig));
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::SET_UCONFIG_REG, &[0xC1, 9]), pkt(op::DMA_DATA, &[0, 0x30F04, 0, lo(dst), hi(dst), 4 | 1 << 26])]));
    assert_eq!(rig.host.get(dst), 0);
    assert_eq!(rig.skip(name::OCCLUSION_COUNTER_NOT_MEASURED), 1);
}

/// Rows pm4-265 .. pm4-277 and fix-24 (RELEASE_MEM): data_sel 0 to 7, int_sel 0 to 7, dst_sel 0 to 3.
#[test]
fn r12_release_mem_selectors() {
    let at = BASE + 0x8_0000;
    let run = |data_sel: u32, int_sel: u32, dst_sel: u32| {
        let mut rig = Rig::new();
        rig.run(&pkt(op::RELEASE_MEM, &[0x28 | (5 << 8), (data_sel << 29) | (int_sel << 24) | (dst_sel << 16), lo(at), hi(at), 0xCAFE, 0, 9]));
        rig
    };
    for data_sel in 0u32..8 {
        let rig = run(data_sel, 0, 1);
        let wrote = rig.host.rd64(at) != 0;
        // data_sel 3 and 4 are one device timestamp: no device stream measures it in this rig, named and not written; neither is a skip of its own.
        assert_eq!(wrote, matches!(data_sel, 1..=2), "data_sel {data_sel}");
        let c = rig.counts();
        assert_eq!(
            (c.timestamps, c.gpu_clock_refclk_100mhz, c.release_mem_system_clock_as_device_stamp, c.copy_data_system_clock_as_device_stamp),
            (matches!(data_sel, 3 | 4) as u64, matches!(data_sel, 3 | 4) as u64, (data_sel == 4) as u64, 0),
            "data_sel {data_sel}: one label count each"
        );
        match data_sel {
            3 | 4 => assert_eq!(named_skips(&rig), vec![("gpu_stamp_not_measured".to_string(), 1)], "data_sel {data_sel}"),
            5..=7 => assert_eq!(named_skips(&rig), vec![("release_mem_gds_data".to_string(), 1)], "data_sel {data_sel}"),
            _ => assert!(rig.reader.skips.is_empty()),
        }
    }
    // No made-up clock: data_sel 3 with dst_sel 0 writes nothing here either.
    let rig = run(3, 0, 0);
    assert_eq!(rig.host.rd64(at), 0);
    for int_sel in 0u32..8 {
        let rig = run(1, int_sel, 0);
        let sent = rig.host.eops.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(sent, matches!(int_sel, 1 | 2 | 4) as u64, "int_sel {int_sel}");
        assert_eq!(rig.host.get(at), 0xCAFE, "the data write does not depend on int_sel");
        if matches!(int_sel, 5..=7) {
            assert_eq!(named_skips(&rig), vec![(format!("release_mem_int_sel_unmodelled:{int_sel}"), 1)]);
        } else {
            assert!(rig.reader.skips.is_empty(), "int_sel {int_sel}");
        }
    }
    for dst_sel in 0u32..4 {
        let rig = run(1, 0, dst_sel);
        assert_eq!(rig.host.get(at) == 0xCAFE, dst_sel < 2, "dst_sel {dst_sel}");
        if dst_sel >= 2 {
            assert_eq!(named_skips(&rig), vec![(format!("release_mem_dst_sel_unmodelled:{dst_sel}"), 1)]);
        }
    }
    // Cache hints and the cache actions of dword 1 and the gcr bits of the later dwords change nothing (rows pm4-275 .. 277).
    let mut hint = Rig::new();
    hint.run(&pkt(op::RELEASE_MEM, &[(5 << 8) | 0x28 | (3 << 25), (1 << 29) | (1 << 24) | (1 << 16), lo(at), hi(at), 0xCAFE, 0, 9]));
    assert_eq!(hint.host.get(at), 0xCAFE);
    assert!(hint.reader.skips.is_empty(), "{:?}", hint.reader.skips);
}

/// Rows pm4-286, pm4-291, pm4-292, pm4-289, pm4-296, pm4-297 and fix-33, fix-34 (WAIT_REG_MEM): function 7 is refused at once (no wait budget is
/// spent), the cache hint and poll interval do not change a wait, register-space waits read the register file, the counter registers are named.
#[test]
fn r12_wait_reg_mem_function_hints_and_register_space() {
    let at = BASE + 0x8_0000;
    let wait = |ctl: u32, poll: u32| {
        let mut rig = Rig::new();
        rig.host.set_wait_budget(std::time::Duration::from_millis(3000));
        rig.host.put(at, &[5]);
        let started = std::time::Instant::now();
        rig.run(&pkt(op::WAIT_REG_MEM, &[ctl, lo(at), hi(at), 5, 0xFFFF_FFFF, poll]));
        (rig, started.elapsed())
    };
    let (rig, took) = wait((1 << 4) | 7, 10);
    assert_eq!(named_skips(&rig), vec![("wait_function_undefined".to_string(), 1)]);
    assert!(took < std::time::Duration::from_millis(1000), "no wait budget is spent on function 7: {took:?}");
    for func in 0u32..7 {
        let (rig, _) = wait((1 << 4) | func, 10);
        // Function 0 always, 3 equal, 2 less or equal, 5 greater or equal pass on the word 5 == 5; the others would wait their budget.
        if matches!(func, 0 | 2 | 3 | 5) {
            assert!(rig.reader.skips.is_empty(), "func {func}");
        }
    }
    for hint in [0u32, 1 << 25, 2 << 25, 3 << 25] {
        for poll in [0u32, 10, 400, 0xFFFF] {
            let (rig, _) = wait((1 << 4) | 3 | hint, poll);
            assert!(rig.reader.skips.is_empty(), "hint {hint:#x} poll {poll}");
        }
    }
    // Register space: equal passes, not equal is named; an address outside the windows and the counters are named.
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::SET_SH_REG, &[1, 7]), pkt(op::WAIT_REG_MEM, &[3, 0xB004, 0, 7, 0xFFFF_FFFF, 10])]));
    assert!(rig.reader.skips.is_empty());
    rig.run(&pkt(op::WAIT_REG_MEM, &[3, 0xB004, 0, 8, 0xFFFF_FFFF, 10]));
    assert_eq!(rig.skip(name::WAIT_REG_UNMATCHED), 1);
    rig.run(&pkt(op::WAIT_REG_MEM, &[3, 0x1234, 0, 8, 0xFFFF_FFFF, 10]));
    assert_eq!(rig.skip(name::REG_BEYOND_FILE), 1);
    rig.run(&pkt(op::WAIT_REG_MEM, &[3, 0x30FFC, 0, 0, 0xFFFF_FFFF, 10]));
    assert_eq!(rig.skip(name::OCCLUSION_COUNTER_NOT_MEASURED), 1);
    // Operation 1 in memory space, memory space 2, engine 2 are named and not carried out (rows pm4-291, 292, 289, 296).
    for (ctl, n) in [((1 << 4) | 3 | (1 << 6), "wait_op_write_reg_memory_space"), (2 << 4 | 3, "wait_space_unknown"), ((1 << 4) | 3 | (2 << 8), "wait_engine_unknown")] {
        let (rig, _) = wait(ctl, 10);
        assert_eq!(named_skips(&rig), vec![(n.to_string(), 1)], "{ctl:#x}");
    }
}

/// Row pm4-370 (SET_*_REG): one out-of-range index refuses the entire packet.
#[test]
fn r12_a_set_register_packet_past_the_file_is_refused_whole() {
    let mut rig = Rig::new();
    let last = crate::gpu::native_frame::regs::SH_DWORDS as u32 - 1;
    rig.run(&pkt(op::SET_SH_REG, &[last, 5, 6]));
    assert_eq!(rig.reader.reg(Space::Sh, last), 0);
    assert_eq!(named_skips(&rig), vec![("reg_beyond_file:1".to_string(), 1)]);
    let mut inside = Rig::new();
    inside.run(&cat(&[pkt(op::SET_SH_REG, &[last, 5]), pkt(op::SET_CONTEXT_REG, &[0x10, 1, 2, 3])]));
    assert!(inside.reader.skips.is_empty());
}

/// Rows pm4-413 / fix-65 (the private multi-instanced draw): counted as a draw; a packet of the six arguments an older library wrote has no
/// defined initiator field and is named with its argument count, handed to no consumer (the full rule: tests/multi_instanced.rs).
#[test]
fn r12_the_private_multi_instanced_draw_is_counted_and_a_short_one_is_named() {
    let mut rig = Rig::new();
    rig.run(&private(pop::DRAW_INDEX_MULTI_INSTANCED, &[4, 0, 0, 0, 0, 2]));
    assert_eq!((rig.counts().draws, rig.counts().draw_multi_instanced), (1, 1));
    assert_eq!(named_skips(&rig), vec![("draw_multi_instanced_layout:6".to_string(), 1)]);
}

/// Rows desc-63, desc-67, pm4-414 (LOD statistics): the private op names the unwritten counters when it has an address and only then.
#[test]
fn r12_the_lod_statistics_packet_names_the_counters_it_does_not_write() {
    let mut rig = Rig::new();
    rig.run(&private(pop::LOD_STATS, &[lo(BASE), hi(BASE), 0x1000, 0]));
    assert_eq!(named_skips(&rig), vec![("lod_stats_not_written".to_string(), 1)]);
    let mut none = Rig::new();
    none.run(&private(pop::LOD_STATS, &[0, 0, 0x1000, 0]));
    assert!(none.reader.skips.is_empty());
}

/// Row pm4-275 (RELEASE_MEM event_index): 5 end_of_pipe and 6 shader_done are carried out whatever the event type (the flush kinds seen in the saves
/// 0x14, 0x28, 0x2B, 0x2D, and every other 6-bit type); any other index is named and the packet is not carried out.
#[test]
fn r12_release_mem_event_type_and_index() {
    let at = BASE + 0x8_0000;
    let run = |first: u32| {
        let mut rig = Rig::new();
        rig.run(&pkt(op::RELEASE_MEM, &[first, 1 << 29, lo(at), hi(at), 0xCAFE, 0, 9]));
        rig
    };
    for event in 0u32..64 {
        for index in [5u32, 6] {
            let rig = run(event | index << 8);
            assert_eq!(rig.host.get(at), 0xCAFE, "{event:#x}/{index}");
            assert!(rig.reader.skips.is_empty(), "{event:#x}/{index}");
        }
    }
    for index in [0u32, 1, 2, 3, 4, 7, 8, 15] {
        let rig = run(0x28 | index << 8);
        assert_eq!(rig.host.get(at), 0, "index {index}");
        assert_eq!(named_skips(&rig), vec![(format!("release_mem_event_index_unmodelled:{index}"), 1)]);
    }
}

/// Row pm4-177 (CONTEXT_CONTROL): all zero does nothing and names nothing; every load or shadow enable bit of either dword is named once.
#[test]
fn r12_context_control_names_every_enable_bit_and_a_zero_packet_nothing() {
    let mut zero = Rig::new();
    zero.run(&pkt(op::CONTEXT_CONTROL, &[0, 0]));
    assert!(zero.reader.skips.is_empty());
    for dw in 0..2 {
        for bit in 0..32 {
            let mut w = [0u32; 2];
            w[dw] = 1 << bit;
            let mut rig = Rig::new();
            rig.run(&pkt(op::CONTEXT_CONTROL, &w));
            assert_eq!(named_skips(&rig), vec![("context_control_bits_unmodelled".to_string(), 1)], "dw {dw} bit {bit}");
        }
    }
}

/// Row pm4-195 (COND_EXEC cache_policy): every value of the hint leaves the skip decision to the word at the address.
#[test]
fn r12_cond_exec_cache_policy_does_not_change_the_decision() {
    let word = BASE + 0x8_0000;
    for hint in 0u32..4 {
        for value in [0u32, 1] {
            let mut rig = Rig::new();
            rig.host.put(word, &[value]);
            rig.run(&cat(&[pkt(op::COND_EXEC, &[lo(word), hi(word), hint << 25, 3]), pkt(op::DRAW_INDEX_AUTO, &[3, 0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
            assert_eq!(rig.counts().draws, if value == 0 { 1 } else { 2 }, "hint {hint} value {value}");
            assert!(rig.reader.skips.is_empty());
        }
    }
}

/// Rows pm4-371 and pm4-372 (the index field of SET_UCONFIG_REG_INDEX and the index and vmid_shift of SET_SH_REG and SET_SH_REG_INDEX): index 0 and 2
/// write the register, index 3 of the UCONFIG form also sets the instance count as NUM_INSTANCES does, every other value is named and writes nothing.
#[test]
fn r12_the_index_fields_of_the_register_packets() {
    for index in 0u32..16 {
        let mut rig = Rig::new();
        rig.run(&pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | index << 28, 7]));
        match index {
            0 | 2 | 3 => {
                assert_eq!(rig.reader.reg(Space::Uc, 0x30), 7, "index {index}");
                assert!(rig.reader.skips.is_empty());
                assert_eq!(rig.reader.state().num_instances, if index == 3 { 7 } else { 1 });
            }
            _ => {
                assert_eq!(rig.reader.reg(Space::Uc, 0x30), 0, "index {index}");
                assert_eq!(named_skips(&rig), vec![(format!("reg_index_unmodelled:{index}"), 1)]);
            }
        }
    }
    // SET_SH_REG and SET_SH_REG_INDEX: vmid_shift 27:23 and index 31:28 must be zero.
    for opcode in [op::SET_SH_REG, op::SET_SH_REG_INDEX] {
        let mut ok = Rig::new();
        ok.run(&pkt(opcode, &[0x20, 5]));
        assert_eq!(ok.reader.reg(Space::Sh, 0x20), 5);
        assert!(ok.reader.skips.is_empty());
        for field in [1u32 << 23, 1 << 27, 1 << 28, 3 << 28, 1 << 31] {
            let mut rig = Rig::new();
            rig.run(&pkt(opcode, &[0x20 | field, 5]));
            assert_eq!(rig.reader.reg(Space::Sh, 0x20), 0, "{opcode:#x} {field:#x}");
            assert_eq!(rig.skip(name::REG_INDEX_UNMODELLED), 1);
        }
    }
}

/// Rows fix-8, fix-9, fix-10, fix-34 (the walk's reads of the CPU's memory): a REWIND whose valid bit never comes ends the walk by name when the wait
/// budget is spent (here zero), one already valid goes on; a COND_EXEC, a private BRANCH and a WAIT_REG_MEM on an address that is not mapped are named
/// and the walk goes on without skipping or jumping; with the address mapped the same packets name nothing.
#[test]
fn r12_the_walks_reads_of_unmapped_memory_and_a_rewind_that_never_turns_valid_are_named() {
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::REWIND, &[0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert_eq!(rig.reader.stops, vec![name::STOP_REWIND_NEVER_VALID]);
    assert_eq!(rig.counts().draws, 0, "the walk ends at the rewind");
    let mut ok = Rig::new();
    ok.run(&cat(&[pkt(op::REWIND, &[1 << 31]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert!(ok.reader.stops.is_empty() && ok.reader.skips.is_empty());
    assert_eq!(ok.counts().draws, 1);

    let nowhere = BASE + 0x40_0000;
    let mut rig = Rig::new();
    rig.host.set_limits(u64::MAX, nowhere);
    rig.run(&cat(&[
        pkt(op::COND_EXEC, &[lo(nowhere), hi(nowhere), 0, 3]),
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
        private(pop::BRANCH, &[0, lo(nowhere), hi(nowhere), !0, !0, 0, 0, 0, 0, 0, 0, 0, 0]),
        wait_eq(nowhere, 1),
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
    ]));
    assert_eq!(rig.counts().draws, 2, "nothing is skipped after the unreadable COND_EXEC");
    assert_eq!(rig.skip(name::COND_EXEC_UNREADABLE), 1);
    assert_eq!(rig.skip(name::BRANCH_CONDITION_UNREADABLE), 1);
    assert_eq!(rig.skip(name::WAIT_LABEL_UNREADABLE), 1);
    assert!(rig.reader.stops.is_empty(), "{:?}", rig.reader.stops);

    let word = BASE + 0x8_0000;
    let mut rig = Rig::new();
    rig.host.put(word, &[1, 0]);
    rig.run(&cat(&[
        pkt(op::COND_EXEC, &[lo(word), hi(word), 0, 3]),
        pkt(op::DRAW_INDEX_AUTO, &[3, 0]),
        private(pop::BRANCH, &[0, lo(word), hi(word), !0, !0, 0, 0, 0, 0, 0, 0, 0, 0]),
        wait_eq(word, 1),
    ]));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    assert_eq!(rig.counts().draws, 1);
}

/// The AGC pair form and PAL direct, contiguous form share opcodes and use
/// different word counts and source layouts.
#[test]
fn native_reader_loads_pal_register_runs_and_preserves_agc_register_pairs() {
    let table = BASE + 0xA_0000;
    for (opcode, space) in [(op::LOAD_CONTEXT_REG_INDEX, Space::Ctx), (op::LOAD_SH_REG_INDEX, Space::Sh), (op::LOAD_UCONFIG_REG, Space::Uc)] {
        let load = |words: &[u32]| {
            let mut rig = Rig::new();
            // Rig starts with every register proven. This test needs a fresh
            // destination and a neighboring register with no prior writer.
            rig.reader.regs.unprove_range(space, 5, 3);
            rig.host.put(table, &[5, 0x111, 6, 0x222]);
            rig.run(&pkt(opcode, words));
            rig
        };
        let ok = load(&[lo(table), hi(table), 2]);
        assert_eq!((ok.reader.reg(space, 5), ok.reader.reg(space, 6)), (0x111, 0x222));
        assert!(ok.reader.skips.is_empty(), "{:?}", ok.reader.skips);
        let run = load(&[lo(table) + 4, hi(table), 5, 2]);
        assert_eq!((run.reader.reg(space, 5), run.reader.reg(space, 6)), (0x111, 6));
        assert!(run.reader.regs.proven(space, 5) && run.reader.regs.proven(space, 6));
        assert!(!run.reader.regs.proven(space, 7));
        assert!(run.reader.skips.is_empty(), "{:?}", run.reader.skips);

        for malformed in [
            [lo(table) | 1, hi(table), 5, 2], // Address-offset selector.
            [lo(table) | 2, hi(table), 5, 2], // Indirect-address selector or reserved bit.
            [lo(table), hi(table), (1 << 31) | 5, 2], // Other data format (reserved for UCONFIG).
            [lo(table), hi(table), (1 << 16) | 5, 2],
            [lo(table), hi(table), 5, 1 << 14],
            [lo(table), hi(table), 5, 0],
        ] {
            let rig = load(&malformed);
            assert_eq!(rig.reader.reg(space, 5), 0);
            assert_eq!(named_skips(&rig), vec![("load_packet_layout_unmodelled:4".to_string(), 1)]);
        }

        let mut unavailable = Rig::new();
        for index in 4..=6 {
            unavailable.reader.regs.set(space, index, 0xAAAA);
        }
        unavailable.run(&pkt(opcode, &[0xFFFF_FFFC, u32::MAX, 5, 2]));
        assert_eq!(unavailable.skip("load_register_run_unreadable"), 1);
        assert!(unavailable.reader.regs.proven(space, 4));
        assert!(!unavailable.reader.regs.proven(space, 5));
        assert!(!unavailable.reader.regs.proven(space, 6));
        assert_eq!(unavailable.reader.reg(space, 5), 0xAAAA);

        let out_of_range = load(&[lo(table), hi(table), 0xFFFF, 2]);
        assert_eq!(out_of_range.skip(name::REG_BEYOND_FILE), 1);
        assert!(!out_of_range.reader.regs.proven(space, 5));
        for payload in [1usize, 2, 5] {
            let mut words = vec![lo(table), hi(table), 2, 0, 0];
            words.truncate(payload);
            let rig = load(&words);
            assert_eq!(rig.reader.reg(space, 5), 0, "payload {payload}");
            assert_eq!(named_skips(&rig), vec![(format!("load_packet_layout_unmodelled:{payload}"), 1)]);
        }
        // The PAL index bits (1:0 of dword 1): 1 offset, 2 indirect_addr, 3 undefined: named, nothing loaded.
        for index in 1u32..4 {
            let rig = load(&[lo(table) | index, hi(table), 2]);
            assert_eq!(rig.reader.reg(space, 5), 0, "index {index}");
            assert_eq!(named_skips(&rig), vec![(format!("load_packet_index_unmodelled:{index}"), 1)]);
        }
    }
}

/// Row fix-40 (the flip queue stays full): once the wait budget is spent the flip is dropped and named, nothing is shown, the walk goes on; a queue that
/// drains inside the budget names nothing (`native_frame_a_full_flip_queue_waits_then_refuses_by_name`).
#[test]
fn r12_a_flip_queue_that_stays_full_is_refused_by_name_when_the_budget_is_spent() {
    let mut rig = Rig::new();
    rig.host.set_wait_budget(std::time::Duration::from_millis(20));
    rig.host.fail_flips(&vec![super::effects::ERR_FLIP_QUEUE_FULL; 500_000]);
    rig.run(&cat(&[private(pop::FLIP, &[1, 0, 0, 0, 0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert_eq!(named_skips(&rig), vec![("flip_queue_full_timeout".to_string(), 1)]);
    assert_eq!(rig.host.flips.load(std::sync::atomic::Ordering::Relaxed), 0, "no flip was queued");
    assert_eq!(rig.counts().draws, 1, "the walk goes on");
}

// Rule tests of the command processor packet forms and waits (owner G350 a): the cases are in tests/cp_forms.rs and tests/cp_rules.rs.
mod cp_fields;
mod covunk;
mod cp_forms;
mod multi_instanced;
mod cp_rules;

/// Round R13 (the register disposition table), through the reader: the registers a walk writes that the table names are counted in `reader.skips` once the
/// command buffer is done (`Reader::run` folds them), by the SET_*_REG forms, the LOAD_*_REG pair tables and the register-form WRITE_DATA alike, with the
/// address in the name; a write to an applied register names nothing. (These tests call `reader.run` themselves: `Rig::run` moves these lines aside.)
#[test]
fn r13_the_walk_names_the_registers_the_table_names_and_only_those() {
    let table = BASE + 0xA_0000;
    let mut rig = Rig::new();
    rig.host.put(table, &[0xDB, 7, 0x10, 9, 0x2000, 1]);
    let stream = cat(&[
        pkt(op::SET_CONTEXT_REG, &[0xDB, 5]), // CONTEXT_RESERVED_REG0: reg_reserved
        pkt(op::SET_CONTEXT_REG, &[0x10, 1]), // applied: nothing
        pkt(op::SET_UCONFIG_REG, &[0x249, 0]), // the unsourced register before GE_INDX_OFFSET: reg_value_unsourced
        pkt(op::SET_SH_REG, &[6, 0x55]),      // SPI_SHADER_PGM_CHKSUM_PS: no effect, nothing
        pkt(op::LOAD_CONTEXT_REG_INDEX, &[lo(table), hi(table), 3]), // 0xDB again, 0x10, and an index past the file
        pkt(op::WRITE_DATA, &[0, 0xB000 / 4, 0, 3]),                 // SH dword 0 by MMIO index: reg_unlisted
    ]);
    let at = rig.place(&stream);
    rig.reader.run(at, stream.len() as u32);
    let mut got = std::collections::BTreeMap::new();
    rig.reader.skips.add_into(&mut got);
    let want: std::collections::BTreeMap<String, u64> = [
        ("reg_reserved_0x2836C", 1),
        ("register_layout_one_table:0x2836C", 1), // gfx103.json names CONTEXT_RESERVED_REG0, gfx10.json has no register there
        ("reg_value_unsourced_0x30924", 1),
        ("reg_unlisted_0x0B000", 1),
        ("reg_beyond_file:4", 1),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    assert_eq!(got, want);
    assert!(rig.reader.regs.pending.is_empty(), "the fold empties the pending list");
    // The valid writes are kept. The refused LOAD packet has no effect.
    assert_eq!(rig.reader.reg(Space::Ctx, 0xDB), 5);
    assert_eq!(rig.reader.reg(Space::Sh, 0), 3);
    // `Rig::run` keeps these lines aside and leaves `reader.skips` to the packets' own names.
    let mut aside = Rig::new();
    aside.run(&pkt(op::SET_CONTEXT_REG, &[0xDB, 5]));
    assert!(aside.reader.skips.is_empty());
    assert_eq!(super::regs::regdisp::count(&aside.registers, super::regs::regdisp::Class::Reserved), 1);
}

/// Clearing can write known values to registers the disposition table names.
#[test]
fn r13_a_clear_names_its_register_dispositions_and_a_push_or_pop_does_not() {
    use super::regs::regdisp::{Class, class_of_addr, count};
    // The refused registers among the nonzero defaults, by class (the non-zero values CLEAR_STATE stores: `regvalid::console::clear_state`).
    let mut want = std::collections::HashMap::new();
    for &(i, _) in &super::regs::regvalid::console::clear_state().words {
        if let Some(c) = class_of_addr(CTX_BASE + 4 * u32::from(i)) {
            *want.entry(c).or_insert(0u64) += 1;
        }
    }
    for words in [pkt(op::CLEAR_STATE, &[0]), pkt(op::CLEAR_STATE, &[3]), private(pop::CONTEXT_STATE, &[0]), private(pop::CONTEXT_STATE, &[3])] {
        let mut rig = Rig::new();
        let at = rig.place(&words);
        rig.reader.run(at, words.len() as u32);
        for c in Class::IN_FILE {
            assert_eq!(count(&rig.reader.skips, c), want.get(&c).copied().unwrap_or(0), "{c:?}");
        }
    }
    for words in [pkt(op::CLEAR_STATE, &[1]), pkt(op::CLEAR_STATE, &[2]), private(pop::CONTEXT_STATE, &[1])] {
        let mut rig = Rig::new();
        let at = rig.place(&words);
        rig.reader.run(at, words.len() as u32);
        assert_eq!(count(&rig.reader.skips, Class::Reserved) + count(&rig.reader.skips, Class::Unlisted), 0);
    }
}

/// A saved frame's seed: the registers it holds that the table names are named once, when the reader is seeded and the first buffer is done.
#[test]
fn r13_a_seeded_reader_names_the_nonzero_refused_registers_it_starts_with() {
    let mut rig = Rig::new();
    let mut seed = rig.reader.state();
    seed.ctx[0xDB] = 0x2000;
    seed.ctx[0xEB] = 0xFF00_FF00;
    seed.sh[0x10C] = 9; // gated: not named
    seed.uc[0x2D3] = 1;
    rig.reader.seed(&seed);
    rig.run(&pkt(op::NOP, &[0]));
    let mut got = std::collections::BTreeMap::new();
    rig.registers.add_into(&mut got);
    let want: std::collections::BTreeMap<String, u64> = [("reg_reserved_0x2836C", 1), ("reg_unlisted_0x283AC", 1), ("reg_unlisted_0x30B4C", 1)]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    assert_eq!(got, want);
}
