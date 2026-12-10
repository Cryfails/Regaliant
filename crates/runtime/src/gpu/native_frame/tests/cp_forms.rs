//! Rule tests of the command processor's packet forms (parts cp1 and cp3 of the owner's lists): the register packets of one dword, INDEX_BASE,
//! INDEX_BUFFER_SIZE and NUM_INSTANCES read back, every WRITE_DATA form (memory with one, two and more values, with and without address
//! increment; a register with one value, a fixed address, or an unproven stride) and the packet fetch of a buffer read as it executes.
//!
//! These fixtures pin packet behavior against the primary sources, including refused forms and unchanged memory writes.
//!
//! Primary text (PAL `gfx9_plus_merged_f32_pfp_pm4_packets.h`):
//! * `PM4_PFP_WRITE_DATA` ordinal2 `dst_sel` bits 11:8 (`PFP_WRITE_DATA_dst_sel_enum`: 0 mem_mapped_register, 2 tc_l2, 5 memory) and `addr_incr`
//!   bit 16 (`PFP_WRITE_DATA_addr_incr_enum`: 0 increment_address, 1 do_not_increment_address); ordinal3 the register address (`dst_mmreg_addr`)
//!   or the memory address low dword, ordinal4 its high dword.
//! * `PM4_PFP_INDEX_BASE` (ordinal2 `index_base_lo`, ordinal3 `index_base_hi`), `PM4_PFP_INDEX_BUFFER_SIZE` (ordinal2 `index_buffer_size`) and
//!   `PM4_PFP_NUM_INSTANCES` (ordinal2 `num_instances`).
//! * The `SET_*_REG` packets: ordinal2 the register offset, the value dwords after it (`PM4_PFP_SET_CONTEXT_REG`, `_SET_SH_REG`, `_SET_UCONFIG_REG`).

use super::*;
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook};
use crate::gpu::native_frame::regs::{SH_BASE, UC_BASE};
use std::time::Duration;

/// WRITE_DATA: `dst` is `dst_sel` (bits 11:8), `no_incr` is `addr_incr` (bit 16), `addr` the register address or the memory address.
fn write_data(dst: u32, no_incr: bool, addr: u64, values: &[u32]) -> Vec<u32> {
    let mut payload = vec![(dst << 8) | ((no_incr as u32) << 16), lo(addr), hi(addr)];
    payload.extend_from_slice(values);
    pkt(op::WRITE_DATA, &payload)
}

/// The words of memory at `at`, `n` dwords.
fn words_at(rig: &Rig, at: u64, n: usize) -> Vec<u32> {
    (0..n as u64).map(|i| rig.host.get(at + 4 * i)).collect()
}

/// A hook that keeps what the reader held at each draw: (index base, index count, instance count).
struct Seen(Arc<Mutex<Vec<(u64, u32, u32)>>>);

impl CommandHook for Seen {
    fn command(&mut self, c: &CommandCtx) {
        self.0.lock().push((c.index_base, c.index_count, c.num_instances));
    }
}

// ---------------------------------------------------------------------------------------------
// Register packets and the three draw-state packets
// ---------------------------------------------------------------------------------------------

/// A register packet whose payload is the register offset alone carries no value dword: it writes nothing and names nothing (`set_range`
/// loops over the value dwords 1..n). The same stream with one and two value dwords writes one and two registers.
#[test]
fn cp_forms_a_register_packet_of_one_dword_writes_nothing_and_names_nothing() {
    let specs: [(u32, u32, Space); 3] = [(op::SET_CONTEXT_REG, 0x10, Space::Ctx), (op::SET_SH_REG, 0x20, Space::Sh), (op::SET_UCONFIG_REG, 0x30, Space::Uc)];
    for (opcode, first, space) in specs {
        let mut rig = Rig::new();
        // Values the registers hold before the packets.
        rig.run(&pkt(opcode, &[first, 0xAAAA, 0xBBBB]));
        assert_eq!((rig.reader.reg(space, first), rig.reader.reg(space, first + 1)), (0xAAAA, 0xBBBB), "opcode {opcode:#x}");
        // One dword of payload (the offset only): nothing is written, nothing is named.
        rig.run(&pkt(opcode, &[first]));
        rig.run(&pkt(opcode, &[first + 1]));
        assert_eq!((rig.reader.reg(space, first), rig.reader.reg(space, first + 1), rig.reader.reg(space, first + 2)), (0xAAAA, 0xBBBB, 0), "opcode {opcode:#x}");
        assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
        assert_eq!(rig.counts().packets, 3);
        // Must change nothing: one value dword writes one register, the next register stays.
        let mut one = Rig::new();
        one.run(&pkt(opcode, &[first, 0xCCCC]));
        assert_eq!((one.reader.reg(space, first), one.reader.reg(space, first + 1)), (0xCCCC, 0), "opcode {opcode:#x}");
        assert!(one.reader.skips.is_empty(), "{:?}", one.reader.skips);
    }
}

/// INDEX_BASE is the 64-bit address of its two dwords (PAL `index_base_lo` and `index_base_hi`), INDEX_BUFFER_SIZE its one dword, NUM_INSTANCES its
/// one dword but at least 1 (the draw takes it as the instance count of a direct draw). Read back through the reader's state and through what a
/// draw packet is handed. Another packet changes none of them; a later packet of each sets it again.
#[test]
fn cp_forms_index_base_index_buffer_size_and_num_instances_read_back() {
    let mut rig = Rig::new();
    let seen = Arc::new(Mutex::new(Vec::new()));
    rig.reader.hook = Some(Box::new(Seen(seen.clone())));
    // Before any packet: base 0, no elements, one instance.
    let s = rig.reader.state();
    assert_eq!((s.index_base, s.index_count, s.num_instances), (0, 0, 1));
    let base = 0x0000_0007_89AB_CDE0u64;
    rig.run(&cat(&[pkt(op::INDEX_BASE, &[lo(base), hi(base)]), pkt(op::INDEX_BUFFER_SIZE, &[0x1234]), pkt(op::NUM_INSTANCES, &[3]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    let s = rig.reader.state();
    assert_eq!((s.index_base, s.index_count, s.num_instances), (base, 0x1234, 3));
    // Another packet (the index type, a register write, a draw) changes none of them.
    rig.run(&cat(&[pkt(op::INDEX_TYPE, &[1]), pkt(op::SET_CONTEXT_REG, &[0x10, 1]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    let s = rig.reader.state();
    assert_eq!((s.index_base, s.index_count, s.num_instances), (base, 0x1234, 3));
    // Each packet sets its field again: INDEX_BASE replaces the whole 64 bits, the count takes every dword value, an instance count of 0 is 1.
    for (word, want) in [(0u32, 1u32), (1, 1), (2, 2), (5, 5), (u32::MAX, u32::MAX)] {
        rig.run(&pkt(op::NUM_INSTANCES, &[word]));
        assert_eq!(rig.reader.state().num_instances, want, "NUM_INSTANCES {word}");
    }
    for count in [0u32, 1, 64, u32::MAX] {
        rig.run(&pkt(op::INDEX_BUFFER_SIZE, &[count]));
        assert_eq!(rig.reader.state().index_count, count, "INDEX_BUFFER_SIZE {count}");
    }
    let low = 0x0000_0000_0000_1000u64;
    rig.run(&pkt(op::INDEX_BASE, &[lo(low), hi(low)]));
    assert_eq!(rig.reader.state().index_base, low, "the high dword is replaced too");
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    // What the draws were handed: the state at the draw.
    assert_eq!(seen.lock().as_slice(), &[(base, 0x1234, 3), (base, 0x1234, 3)]);
    // NUM_INSTANCES 0 then a draw is handed 1; 3 then a draw is handed 3.
    let mut draws = Rig::new();
    let seen = Arc::new(Mutex::new(Vec::new()));
    draws.reader.hook = Some(Box::new(Seen(seen.clone())));
    draws.run(&cat(&[pkt(op::NUM_INSTANCES, &[3]), pkt(op::DRAW_INDEX_AUTO, &[3, 0]), pkt(op::NUM_INSTANCES, &[0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert_eq!(seen.lock().iter().map(|d| d.2).collect::<Vec<_>>(), vec![3, 1]);
}

// ---------------------------------------------------------------------------------------------
// WRITE_DATA
// ---------------------------------------------------------------------------------------------

/// WRITE_DATA to memory (destination 1, 2 and 5): one value is a 32-bit label, two values with the address incrementing a 64-bit label, two values
/// without increment one word (the last stays, no label), three or more values one run of consecutive words (no label), without increment the last
/// stays. A write of no values writes nothing. Memory is checked over a window; the words past the run stay zero.
#[test]
fn cp_forms_write_data_to_memory_forms_and_which_of_them_are_labels() {
    // (increment off, values, the window of eight dwords after the write, whether the form is a label)
    let cases: [(bool, &[u32], [u32; 8], bool); 10] = [
        (false, &[0xA1], [0xA1, 0, 0, 0, 0, 0, 0, 0], true),
        (true, &[0xA1], [0xA1, 0, 0, 0, 0, 0, 0, 0], true),
        (false, &[0xA1, 0xA2], [0xA1, 0xA2, 0, 0, 0, 0, 0, 0], true),
        (true, &[0xA1, 0xA2], [0xA2, 0, 0, 0, 0, 0, 0, 0], false),
        (false, &[0xA1, 0xA2, 0xA3], [0xA1, 0xA2, 0xA3, 0, 0, 0, 0, 0], false),
        (true, &[0xA1, 0xA2, 0xA3], [0xA3, 0, 0, 0, 0, 0, 0, 0], false),
        (false, &[0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6], [0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0, 0], false),
        (true, &[0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6], [0xA6, 0, 0, 0, 0, 0, 0, 0], false),
        (false, &[], [0; 8], false),
        (true, &[], [0; 8], false),
    ];
    for dst in [1u32, 2, 5] {
        for (i, (no_incr, values, window, label)) in cases.iter().enumerate() {
            let mut rig = Rig::new();
            let at = BASE + 0x10_0000 + 0x1000 * i as u64;
            rig.run(&write_data(dst, *no_incr, at, values));
            let what = format!("dst {dst} no_incr {no_incr} values {values:x?}");
            assert_eq!(words_at(&rig, at, 8), window.to_vec(), "{what}");
            assert_eq!(rig.counts().write_data, u64::from(!values.is_empty()), "{what}");
            assert_eq!(rig.counts().labels, u64::from(*label), "{what}");
            assert_eq!(rig.reader.book.known(at), *label, "{what}");
            let expected = if values.is_empty() { vec![(name::WRITE_DATA_ZERO_TRANSFER_UNPROVEN.to_owned(), 1)] } else { vec![] };
            assert_eq!(named_skips(&rig), expected, "{what}");
        }
    }
    // A long run (past the 32 payload dwords the walk fetches): consecutive words in order with the increment, the last one at the address without.
    let values: Vec<u32> = (0..40).map(|i| 0x500 + i).collect();
    let at = BASE + 0x20_0000;
    let mut inc = Rig::new();
    inc.run(&write_data(5, false, at, &values));
    assert_eq!(words_at(&inc, at, 42), [values.clone(), vec![0, 0]].concat());
    assert_eq!((inc.counts().labels, inc.reader.skips.is_empty()), (0, true));
    let mut fixed = Rig::new();
    fixed.run(&write_data(5, true, at, &values));
    assert_eq!(words_at(&fixed, at, 4), vec![0x500 + 39, 0, 0, 0]);
    assert_eq!((fixed.counts().labels, fixed.reader.skips.is_empty()), (0, true));
}

/// A single value works with either selector. Several values either hold the one
/// MMIO destination or refuse before any write, since the increment stride is unproven.
#[test]
fn cp_forms_write_data_to_a_register_one_value_several_and_no_increment() {
    let windows = [(CTX_BASE, Space::Ctx), (SH_BASE, Space::Sh), (UC_BASE, Space::Uc)];
    let cases: [&[u32]; 4] = [&[], &[0xb1], &[0xb1, 0xb2], &[0xb1, 0xb2, 0xb3, 0xb4]];
    let r = 5; // An odd DWORD index is valid.
    for (base, space) in windows {
        for fixed in [false, true] {
            for values in cases {
                let addr = u64::from(base / 4 + r);
                let mut rig = Rig::new();
                let before = [0x11, 0x22, 0x33];
                for (i, value) in (r - 1..=r + 1).zip(before) {
                    rig.reader.regs.set(space, i, value);
                }
                rig.reader.regs.unprove_addr(base + 4 * r);
                let proof = rig.reader.regs.proof.clone();
                // The following register packet must still run after any refusal.
                let next = write_data(0, false, addr + 8, &[0x44]);
                rig.run(&cat(&[write_data(0, fixed, addr, values), next]));
                let denied = if values.is_empty() {
                    Some(name::WRITE_DATA_ZERO_TRANSFER_UNPROVEN)
                } else if !fixed && values.len() > 1 {
                    Some(name::WRITE_DATA_REGISTER_INCREMENT_STRIDE_UNPROVEN)
                } else {
                    None
                };
                let after = [rig.reader.reg(space, r - 1), rig.reader.reg(space, r), rig.reader.reg(space, r + 1)];
                if let Some(reason) = denied {
                    assert_eq!(after, before);
                    assert!(!rig.reader.regs.proven_addr(base + 4 * r));
                    assert_eq!(named_skips(&rig), vec![(reason.to_owned(), 1)]);
                } else {
                    assert_eq!(after, [before[0], *values.last().unwrap(), before[2]]);
                    assert!(rig.reader.regs.proven_addr(base + 4 * r));
                    assert!(rig.reader.skips.is_empty());
                }
                for neighbor in [r - 1, r + 1] {
                    assert_eq!(rig.reader.regs.proven(space, neighbor), proof.test(space, neighbor));
                }
                assert_eq!(rig.reader.reg(space, r + 8), 0x44);
                assert_eq!((rig.counts().write_data, rig.counts().labels), (1 + u64::from(!values.is_empty()), 0));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The packet fetch
// ---------------------------------------------------------------------------------------------

/// A host that rewrites guest memory the moment the reader asks whether a given address is mapped: the buffer the title rewrites while the command
/// processor is inside a handler (a handler that waits does so after it has taken its arguments). The rest is `SparseHost`.
struct RewriteHost {
    inner: SparseHost,
    /// (the `mapped` address that triggers it, where the words go, the words): taken at the first match.
    trigger: Mutex<Option<(u64, u64, Vec<u32>)>>,
}

impl Host for RewriteHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.inner.valid(a, len)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        let fire = {
            let mut g = self.trigger.lock();
            if g.as_ref().is_some_and(|t| t.0 == a) { g.take() } else { None }
        };
        if let Some((_, at, words)) = fire {
            self.inner.put(at, &words);
        }
        self.inner.mapped(a, len)
    }
    fn rd32(&self, a: u64) -> u32 {
        self.inner.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.inner.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.inner.wr32(a, v)
    }
    fn wr64(&self, a: u64, v: u64) {
        self.inner.wr64(a, v)
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.inner.copy(dst, src, bytes)
    }
    fn clock(&self) -> u64 {
        self.inner.clock()
    }
    fn shutting_down(&self) -> bool {
        false
    }
    fn eop(&self, ctx: u32) {
        self.inner.eop(ctx)
    }
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<super::super::effects::FlipInfo, i32> {
        self.inner.flip(handle, index, arg)
    }
    fn display_busy(&self, handle: i32, index: i32) -> bool {
        self.inner.display_busy(handle, index)
    }
    fn note_flip(&self) -> u64 {
        self.inner.note_flip()
    }
    fn pause(&self, spins: u32) {
        self.inner.pause(spins)
    }
    fn wait_budget(&self) -> Duration {
        self.inner.wait_budget()
    }
}

/// The arguments of a packet are those present when the reader reaches it: the first `PACKET_FETCH` (32) payload dwords of a packet of a buffer
/// read as it executes (a buffer larger than `FETCH_DWORDS`) are copied on reaching it, before the handler's own host calls; later dwords are read
/// live. Here the title rewrites the packet's value dwords during the handler (inside the host's `mapped` call that WRITE_DATA makes between its
/// control words and its values): the values in the first 32 payload dwords are those fetched, the values past them are the rewritten ones. A buffer
/// the reader copied whole (no larger than `FETCH_DWORDS`) is never read live: the same rewrite changes nothing there.
#[test]
fn cp_forms_the_first_32_payload_dwords_of_a_packet_are_those_present_when_the_reader_reaches_it() {
    use crate::gpu::native_frame::reader::{FETCH_DWORDS, PACKET_FETCH};
    let dest = BASE + 0x40_0000;
    let values: Vec<u32> = (0..40).map(|i| 0x100 + i).collect();
    let rewritten: Vec<u32> = (0..40).map(|i| 0x900 + i).collect();
    let packet = write_data(5, false, dest, &values);
    // The value words start at payload dword 3 (control, address low, address high), so values 0..PACKET_FETCH - 3 are the fetched ones.
    let fetched_values = PACKET_FETCH - 3;
    let run = |pad_dwords: usize, rewrite: bool| -> Vec<u32> {
        let host = Arc::new(RewriteHost { inner: SparseHost::new(), trigger: Mutex::new(None) });
        let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        let at = BASE + 0x1000;
        let mut stream = packet.clone();
        for _ in 0..pad_dwords / 2 {
            stream.extend(pkt(op::NOP, &[0]));
        }
        host.inner.put(at, &stream);
        if rewrite {
            // Where the packet's value dwords are: the header, then payload dword 3 onwards.
            *host.trigger.lock() = Some((dest, at + 4 * 4, rewritten.clone()));
        }
        reader.run(at, stream.len() as u32);
        assert!(reader.skips.is_empty(), "{:?}", reader.skips);
        (0..40).map(|i| host.inner.get(dest + 4 * i)).collect()
    };
    // A buffer larger than FETCH_DWORDS: the packet's first 32 payload dwords were fetched, the rest are read live.
    let big = run(FETCH_DWORDS as usize, true);
    assert_eq!(&big[..fetched_values], &values[..fetched_values], "the fetched values are the ones present when the packet was reached");
    assert_eq!(&big[fetched_values..], &rewritten[fetched_values..], "past the fetch the dwords are read live");
    // Must change nothing: with no rewrite the same buffer writes the packet's own values.
    assert_eq!(run(FETCH_DWORDS as usize, false), values);
    // A buffer copied whole: the rewrite is never seen.
    assert_eq!(run(0, true), values);
}
