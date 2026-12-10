//! Tests of the packet-shape refusals of `pm4_min` and their call sites in the reader (rows cp1-0023, -0024, -0026, -0027, -0030, -0031, -0034,
//! -0066, -0160): each refusal name with a made-up input, and the same packet in its defined form changing nothing.

use super::effects::{LabelBook, SparseHost};
use super::pm4_min::{PAYLOAD_MIN, private_args_min};
use super::reader::Reader;
use super::regs::Space;
use super::{Counts, name};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use std::sync::Arc;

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

fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.iter().flatten().copied().collect()
}

struct Rig {
    host: Arc<SparseHost>,
    reader: Reader,
    next: u64,
}

impl Rig {
    fn new() -> Rig {
        let host = Arc::new(SparseHost::new());
        host.set_wait_budget(std::time::Duration::from_millis(5));
        let reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        Rig { host, reader, next: BASE }
    }

    fn place(&mut self, words: &[u32]) -> u64 {
        let at = self.next;
        self.host.put(at, words);
        self.next += (4 * words.len() as u64 + 0x1FFF) & !0xFFF;
        at
    }

    /// Runs the stream as one buffer of `dwords` dwords (the whole stream when None).
    fn run_len(&mut self, words: &[u32], dwords: Option<usize>) {
        let at = self.place(words);
        self.reader.run(at, dwords.unwrap_or(words.len()) as u32);
    }

    fn run(&mut self, words: &[u32]) {
        self.run_len(words, None)
    }

    fn skip(&self, n: &str) -> u64 {
        self.reader.skips.count(n)
    }

    fn named(&self) -> Vec<(String, u64)> {
        let mut m = std::collections::BTreeMap::new();
        self.reader.skips.add_into(&mut m);
        m.into_iter().collect()
    }
}

#[test]
fn cp3resid_write_data_requires_a_proven_transfer_before_any_effect() {
    let register = 0x28408;
    let target = BASE + 0x100000;
    for compute in [false, true] {
        let controls = (0..16).map(|dst| (dst << 8, if dst == 0 { register } else { target }))
            .chain((0..4).map(|engine| (engine << 30 | 5 << 8, target)))
            .chain((0..4).map(|policy| (policy << 25 | 5 << 8, target)))
            .chain((0..=1).flat_map(|confirm| (0..=1).map(move |fixed| (confirm << 20 | fixed << 16 | 5 << 8, target))))
            .chain([(5 << 8, target + 0x10000), (3 << 30 | 5 << 8, target + 1)]);
        for (control, addr) in controls {
            let mut rig = Rig::new();
            rig.reader = Reader::new("cp3resid", 0x50, compute, rig.host.clone(), Arc::new(LabelBook::default()));
            rig.reader.regs.unprove_addr(register as u32);
            rig.host.set_limits(u64::MAX, target + 0x1000);
            rig.host.put(target, &[71, 0]);
            rig.run(&cat(&[
                pkt(op::WRITE_DATA, &[5 << 8, target as u32]),
                pkt(op::WRITE_DATA, &[control, addr as u32, (addr >> 32) as u32]),
                pkt(op::WRITE_DATA, &[5 << 8, target as u32 + 4, (target >> 32) as u32, 0xabcd]),
            ]));
            assert_eq!(rig.named(), [
                ("packet_payload_short:0x37".to_string(), 1),
                ("write_data_zero_transfer_unproven".to_string(), 1),
            ]);
            assert_eq!(rig.reader.counts.write_data, 1);
            assert_eq!(rig.reader.counts.labels, 1);
            assert!(!rig.reader.regs.proven_addr(register as u32));
            assert_eq!((rig.host.get(target), rig.host.get(target + 4)), (71, 0xabcd));
        }
    }
}

#[test]
fn cp3resid_nonempty_write_data_keeps_register_and_memory_dispositions() {
    let mut rig = Rig::new();
    let addr = BASE + 0x100000;
    rig.host.set_limits(u64::MAX, addr + 0x1000);
    let register = 0x28408;
    rig.reader.regs.unprove_addr(register);
    rig.run(&cat(&[
        pkt(op::WRITE_DATA, &[0, register / 4, 0, 7]),
        pkt(op::WRITE_DATA, &[5 << 8, addr as u32 | 1, (addr >> 32) as u32, 8]),
        pkt(op::WRITE_DATA, &[3 << 30 | 5 << 8, addr as u32, (addr >> 32) as u32, 9]),
        pkt(op::WRITE_DATA, &[4 << 8, addr as u32, (addr >> 32) as u32, 10]),
        pkt(op::WRITE_DATA, &[5 << 8, addr as u32 + 0x10000, (addr >> 32) as u32, 11]),
        pkt(op::WRITE_DATA, &[5 << 8 | 1 << 20, addr as u32, (addr >> 32) as u32, 12]),
        pkt(op::INDEX_BUFFER_SIZE, &[0x1234]),
    ]));
    assert_eq!(rig.reader.regs.by_addr(register), 7);
    assert!(rig.reader.regs.proven_addr(register));
    assert_eq!(rig.skip(name::WRITE_DATA_ADDRESS_RESERVED_BITS), 1);
    assert_eq!(rig.skip(name::WRITE_DATA_OUTSIDE_MEMORY), 1);
    let named = rig.named();
    assert!(named.iter().any(|(n, c)| n.starts_with(name::CP_ENGINE_SEL_UNDEFINED) && *c == 1));
    assert!(named.iter().any(|(n, c)| n.starts_with(name::WRITE_DATA_DST_UNSUPPORTED) && *c == 1));
    assert_eq!(rig.host.get(addr), 12);
    assert_eq!(rig.reader.state().index_count, 0x1234);
}

/// Row cp1-0023: a packet whose payload passes the end of its range is named `packet_past_range_end:<op>` and not run, whatever the opcode and by
/// how little (the old allowance of 0x4000 dwords is gone); the same packet ending exactly at the range end runs and names nothing.
#[test]
fn cp1_a_packet_past_the_end_of_its_range_is_named_and_not_run() {
    let at = BASE + 0x8_0000;
    let label = pkt(op::WRITE_DATA, &[5 << 8, at as u32, (at >> 32) as u32, 7]);
    // Each opcode form, one dword short of its end.
    for (words, opcode) in [
        (label.clone(), op::WRITE_DATA),
        (pkt(op::DRAW_INDEX_AUTO, &[3, 0]), op::DRAW_INDEX_AUTO),
        (pkt(op::SET_CONTEXT_REG, &[0x10, 5]), op::SET_CONTEXT_REG),
        (pkt(op::NOP, &[0; 8]), op::NOP),
    ] {
        let mut rig = Rig::new();
        rig.run_len(&words, Some(words.len() - 1));
        assert_eq!(rig.named(), vec![(format!("packet_past_range_end:{opcode:#04x}"), 1)], "{opcode:#x}");
        assert!(rig.reader.stops.is_empty(), "{:?}", rig.reader.stops);
        assert_eq!(rig.host.get(at), 0);
        let counted = Counts { busy_ns: 0, ..rig.reader.counts };
        assert_eq!(counted, Counts::default(), "{opcode:#x}: not run, not counted");
        assert_eq!(rig.reader.reg(Space::Ctx, 0x10), 0);
        // The same packet filling its range exactly.
        let mut ok = Rig::new();
        ok.run(&words);
        assert!(ok.reader.skips.is_empty(), "{opcode:#x} {:?}", ok.named());
        assert_eq!(ok.reader.counts.packets, 1);
    }
    let mut ok = Rig::new();
    ok.run(&label);
    assert_eq!(ok.host.get(at), 7);

    // A padding NOP that reaches 0x100 dwords past the end (the old allowance ran it): named.
    let mut rig = Rig::new();
    rig.run_len(&pkt(op::NOP, &vec![0; 0x100]), Some(4));
    assert_eq!(rig.named(), vec![("packet_past_range_end:0x10".to_string(), 1)]);

    // The earlier packets of the range ran, and the buffer's walk ended at the named one.
    let mut rig = Rig::new();
    let stream = cat(&[pkt(op::DRAW_INDEX_AUTO, &[3, 0]), label.clone(), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    rig.run_len(&stream, Some(3 + 3));
    assert_eq!(rig.reader.counts.draws, 1);
    assert_eq!(rig.skip(name::PACKET_PAST_RANGE_END), 1);
    assert_eq!(rig.host.get(at), 0);
}

/// Row cp1-0023, indirect buffers: a packet past the size an indirect buffer was given is named, the parent buffer's walk goes on; the same
/// buffer with its true size runs.
#[test]
fn cp1_a_packet_past_the_end_of_an_indirect_buffer_is_named_and_the_parent_goes_on() {
    for chain in [false, true] {
        let mut rig = Rig::new();
        let target = rig.place(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
        let size = |s: u32| pkt(op::INDIRECT_BUFFER, &[target as u32, (target >> 32) as u32, s | if chain { 1 << 20 } else { 0 }]);
        rig.run(&cat(&[size(2), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
        assert_eq!(rig.reader.counts.draws, if chain { 0 } else { 1 }, "chain {chain}: only the parent's own draw (a chain does not return)");
        assert_eq!(rig.named(), vec![("packet_past_range_end:0x2d".to_string(), 1)], "chain {chain}");
        let mut ok = Rig::new();
        let target = ok.place(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
        let size = |s: u32| pkt(op::INDIRECT_BUFFER, &[target as u32, (target >> 32) as u32, s | if chain { 1 << 20 } else { 0 }]);
        ok.run(&cat(&[size(3), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
        assert_eq!(ok.reader.counts.draws, if chain { 1 } else { 2 }, "chain {chain}");
        assert!(ok.reader.skips.is_empty());
    }
}

/// Rows cp1-0024, -0026, -0027, -0030, -0031: every opcode of the table with a payload one dword short is named `packet_payload_short:<op>` and
/// not run (nothing else is named or counted); with the minimum payload it is not named short. Opcodes with a minimum of 1 can never be short.
#[test]
fn cp1_every_opcode_with_a_minimum_payload_is_named_when_short_and_not_run() {
    let mut tested = 0;
    for opcode in 0..=255u32 {
        let min = PAYLOAD_MIN[opcode as usize] as usize;
        if min < 2 {
            continue;
        }
        tested += 1;
        let mut short = Rig::new();
        short.run(&cat(&[pkt(opcode, &vec![0; min - 1]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
        assert_eq!(short.named(), vec![(format!("packet_payload_short:{opcode:#04x}"), 1)], "{opcode:#x}");
        assert_eq!(short.reader.counts.draws, 1, "{opcode:#x}: the walk goes on at the next packet");
        let c = short.reader.counts;
        assert_eq!((c.write_data, c.copy_data, c.dma_data, c.release_mem, c.waits, c.events), (0, 0, 0, 0, 0, 0), "{opcode:#x}: not run");
        assert!(short.reader.stops.is_empty());
        let mut ok = Rig::new();
        ok.run(&pkt(opcode, &vec![0; min]));
        assert_eq!(ok.skip(name::PACKET_PAYLOAD_SHORT), 0, "{opcode:#x} at its minimum");
    }
    assert_eq!(tested, 12);
    // The minimums the rows name (PAL SIZEDW__CORE less the header).
    for (opcode, min) in [
        (op::WAIT_REG_MEM64, 8),
        (op::WAIT_REG_MEM, 6),
        (op::SET_BASE, 3),
        (op::WRITE_DATA, 3),
        (op::INDIRECT_BUFFER, 3),
        (op::INDEX_BASE, 2),
        (op::COND_EXEC, 4),
        (op::COPY_DATA, 5),
        (op::DMA_DATA, 6),
        (op::RELEASE_MEM, 7),
        (op::ACQUIRE_MEM, 7),
        (op::CONTEXT_CONTROL, 2),
    ] {
        assert_eq!(PAYLOAD_MIN[opcode as usize], min, "{opcode:#x}");
    }
    // Draws, dispatches, predication, loads and events keep their own rules: no minimum here.
    for opcode in [
        op::DRAW_INDEX_2, op::DRAW_INDEX_AUTO, op::DRAW_INDEX_OFFSET_2, op::DRAW_INDIRECT, op::DRAW_INDEX_INDIRECT, op::DRAW_INDIRECT_MULTI,
        op::DRAW_INDEX_INDIRECT_MULTI, op::DRAW_INDEX_MULTI_AUTO, op::DISPATCH_DIRECT, op::DISPATCH_INDIRECT, op::SET_PREDICATION,
        op::LOAD_CONTEXT_REG_INDEX, op::LOAD_SH_REG_INDEX, op::LOAD_UCONFIG_REG, op::EVENT_WRITE, op::NOP,
    ] {
        assert_eq!(PAYLOAD_MIN[opcode as usize], 0, "{opcode:#x}");
        let mut rig = Rig::new();
        rig.run(&pkt(opcode, &[0]));
        assert_eq!(rig.skip(name::PACKET_PAYLOAD_SHORT), 0, "{opcode:#x}");
    }
}

/// Rows cp1-0026 and -0027 with their effects: a one-dword-short wait does not wait on the words of the next packet; a defined one still waits and passes.
#[test]
fn cp1_a_short_wait_does_not_read_the_next_packet_and_a_full_one_waits() {
    let word = BASE + 0x9_0000;
    let (lo, hi) = (word as u32, (word >> 32) as u32);
    let mut rig = Rig::new();
    rig.host.put(word, &[1, 0]);
    // WAIT_REG_MEM with five payload dwords (6 are defined) followed by dwords that would complete it as a sixth.
    rig.run(&cat(&[pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo, hi, 1, 0xFFFF_FFFF]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert_eq!(rig.named(), vec![("packet_payload_short:0x3c".to_string(), 1)]);
    assert_eq!(rig.reader.counts.waits, 0);
    let mut ok = Rig::new();
    ok.host.put(word, &[1, 0]);
    ok.run(&pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo, hi, 1, 0xFFFF_FFFF, 10]));
    assert_eq!(ok.reader.counts.waits, 1);
    assert!(ok.reader.skips.is_empty());
    // WAIT_REG_MEM64: seven payload dwords (8 are defined) short, eight run.
    let mut rig = Rig::new();
    rig.host.put(word, &[1, 0, 0, 0]);
    rig.run(&pkt(op::WAIT_REG_MEM64, &[(1 << 4) | 3, lo, hi, 1, 0, !0, !0]));
    assert_eq!(rig.named(), vec![("packet_payload_short:0x93".to_string(), 1)]);
    assert_eq!(rig.reader.counts.waits, 0);
    let mut ok = Rig::new();
    ok.host.put(word, &[1, 0, 0, 0]);
    ok.run(&pkt(op::WAIT_REG_MEM64, &[(1 << 4) | 3, lo, hi, 1, 0, !0, !0, 10]));
    assert_eq!(ok.reader.counts.waits, 1);
    assert!(ok.reader.skips.is_empty(), "{:?}", ok.named());
}

/// Row cp1-0030, -0031 with their effects: INDEX_BASE and SET_BASE one dword short leave the bases as they were.
#[test]
fn cp1_short_index_base_and_set_base_change_no_base() {
    let a = BASE + 0x1000;
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::INDEX_BASE, &[a as u32]), pkt(op::SET_BASE, &[1, a as u32])]));
    let s = rig.reader.state();
    assert_eq!((s.index_base, s.draw_indirect_base, rig.reader.bases_unknown), (0, 0, 0), "neither packet ran");
    assert_eq!(rig.named(), vec![("packet_payload_short:0x11".to_string(), 1), ("packet_payload_short:0x26".to_string(), 1)]);
    let mut ok = Rig::new();
    ok.run(&cat(&[pkt(op::INDEX_BASE, &[a as u32, (a >> 32) as u32]), pkt(op::SET_BASE, &[1, a as u32, (a >> 32) as u32])]));
    let s = ok.reader.state();
    assert_eq!((s.index_base, s.draw_indirect_base), (a, a));
    assert!(ok.reader.skips.is_empty());
}

/// Rows cp1-0024: private operations with fewer arguments than the library writes are named `packet_payload_short:0x1<op>` and not run;
/// with their arguments they name nothing short.
#[test]
fn cp1_private_operations_with_too_few_arguments_are_named_and_not_run() {
    let mut tested = 0;
    for operation in 0..32u32 {
        let Some(min) = private_args_min(operation) else { continue };
        tested += 1;
        if min > 0 {
            let mut short = Rig::new();
            short.run(&cat(&[private(operation, &vec![0; min as usize - 1]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
            assert_eq!(short.named(), vec![(format!("packet_payload_short:{:#04x}", 0x100 | operation), 1)], "private {operation}");
            assert_eq!(short.reader.counts.draws, 1, "private {operation}: the walk goes on");
            assert_eq!(short.reader.counts.flips, 0);
            assert_eq!(short.reader.markers, 0);
        }
        let mut ok = Rig::new();
        ok.run(&private(operation, &vec![0; min as usize]));
        assert_eq!(ok.skip(name::PACKET_PAYLOAD_SHORT), 0, "private {operation} at its minimum");
    }
    // LOD_STATS uses an exact-length refusal, covered in a_lod_stats_packet_of_another_length_is_named.
    assert_eq!(tested, 11);
    // A marker with its color and text pushes one; a one-argument marker pushes none.
    let mut rig = Rig::new();
    rig.run(&cat(&[private(pop::PUSH_MARKER, &[0, 0x6968]), private(pop::PUSH_MARKER, &[0])]));
    assert_eq!(rig.reader.markers, 1);
    // A flip with five arguments is counted; with four it is not.
    let mut rig = Rig::new();
    rig.run(&private(pop::FLIP, &[1, 0, 0, 0]));
    assert_eq!(rig.reader.counts.flips, 0);
    // An unknown private operation keeps its own name.
    let mut rig = Rig::new();
    rig.run(&private(0x77, &[]));
    assert_eq!(rig.named(), vec![("unknown_private_op_119".to_string(), 1)]);
}

/// Row cp1-0034: SET_CONTEXT_REG with a reserved bit (31:16 of the first payload dword, PAL ordinal2 `reserved1`) set is named
/// `reg_index_unmodelled` with the field and writes nothing; every SET_CONTEXT_REG_INDEX is named whatever it holds; the plain form still writes.
#[test]
fn cp1_set_context_reg_reserved_bits_and_the_index_form_are_named_and_write_nothing() {
    for bit in 16..32u32 {
        let mut rig = Rig::new();
        rig.run(&pkt(op::SET_CONTEXT_REG, &[0x20 | (1 << bit), 9]));
        assert_eq!(rig.named(), vec![(format!("reg_index_unmodelled:{}", 0x1_0000 | (1u32 << (bit - 16))), 1)], "bit {bit}");
        assert_eq!(rig.reader.reg(Space::Ctx, 0x20), 0, "bit {bit}");
    }
    // All sixteen values of the index field (bits 31:28) and a zero field of the 0x6A form: named, nothing written.
    for index in 0..16u32 {
        let mut rig = Rig::new();
        rig.run(&pkt(op::SET_CONTEXT_REG_INDEX, &[0x20 | (index << 28), 9]));
        assert_eq!(rig.named(), vec![(format!("reg_index_unmodelled:{}", 0x2_0000 | (index << 12)), 1)], "index {index}");
        assert_eq!(rig.reader.reg(Space::Ctx, 0x20), 0, "index {index}");
    }
    // The defined form: the offset in 15:0, a run of registers.
    let mut ok = Rig::new();
    ok.run(&pkt(op::SET_CONTEXT_REG, &[0x20, 9, 10]));
    assert_eq!((ok.reader.reg(Space::Ctx, 0x20), ok.reader.reg(Space::Ctx, 0x21)), (9, 10));
    assert!(ok.reader.skips.is_empty());
}

fn branch(ctl: u32, cmp: u64, reference: u64, t1: (u64, u32), t2: (u64, u32)) -> Vec<u32> {
    private(pop::BRANCH, &[ctl, cmp as u32, (cmp >> 32) as u32, !0, !0, reference as u32, (reference >> 32) as u32, t1.0 as u32, (t1.0 >> 32) as u32, t1.1, t2.0 as u32, (t2.0 >> 32) as u32, t2.1])
}

/// Row cp1-0066: a BRANCH with a bit set in a word no source defines (control bits other than the function 10:8, target bits other than the size
/// 19:0 and the cache policy 29:28) is named `private_field_unmodelled:8` and neither target is walked; the defined forms (every function value, every
/// cache policy) run, and the target taken is the one the compare picks.
#[test]
fn cp1_branch_fields_no_source_defines_are_named_and_a_defined_branch_takes_the_right_target() {
    let word = BASE + 0x8_0000;
    let run = |ctl: u32, s1: u32, s2: u32, value: u32, reference: u64| {
        let mut rig = Rig::new();
        rig.host.put(word, &[value, 0]);
        let one = rig.place(&pkt(op::DRAW_INDEX_AUTO, &[3, 0]));
        let two = rig.place(&cat(&[pkt(op::DRAW_INDEX_AUTO, &[3, 0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
        rig.run(&branch(ctl, word, reference, (one, s1), (two, s2)));
        rig
    };
    // Taken (5 == 5, function 3): target one, one draw; not taken (5 != 6): target two, two draws.
    let taken = run(3 << 8, 3, 6, 5, 5);
    assert_eq!(taken.reader.counts.draws, 1);
    assert!(taken.reader.skips.is_empty(), "{:?}", taken.named());
    let not_taken = run(3 << 8, 3, 6, 5, 6);
    assert_eq!(not_taken.reader.counts.draws, 2);
    assert!(not_taken.reader.skips.is_empty());
    // Every function value 0..7 is the compare's own (none of them is a refusal); every cache policy of the targets runs.
    for func in 0..8u32 {
        assert_eq!(run(func << 8, 3, 6, 5, 5).skip(name::PRIVATE_FIELD_UNMODELLED), 0, "func {func}");
    }
    for cp in 0..4u32 {
        let r = run(3 << 8, 3 | cp << 28, 6 | cp << 28, 5, 5);
        assert_eq!((r.reader.counts.draws, r.reader.skips.is_empty()), (1, true), "cp {cp}");
    }
    // Every control bit outside the function field, one at a time. The mode bits 1:0 are the library's own: bit 0 (mode 1) is the chain (the compare picks
    // target one: one draw, counted `branch_mode_chain:1`), bit 1 (mode 2) has no meaning (`branch_mode_undefined:2`, no target walked); every other bit
    // is `private_field_unmodelled:8` and no target is walked.
    for bit in (0..8).chain(11..32) {
        let r = run(3 << 8 | 1 << bit, 3, 6, 5, 5);
        let (want, draws) = match bit {
            0 => ("branch_mode_chain:1".to_string(), 1),
            1 => ("branch_mode_undefined:2".to_string(), 0),
            _ => ("private_field_unmodelled:8".to_string(), 0),
        };
        assert_eq!(r.named(), vec![(want, 1)], "ctl bit {bit}");
        assert_eq!(r.reader.counts.draws, draws, "ctl bit {bit}");
    }
    // Every target-word bit outside size and cache policy, in either word.
    for bit in (20..28).chain(30..32) {
        for which in [0, 1] {
            let (s1, s2) = if which == 0 { (3 | 1 << bit, 6) } else { (3, 6 | 1 << bit) };
            let r = run(3 << 8, s1, s2, 5, 5);
            assert_eq!(r.named(), vec![("private_field_unmodelled:8".to_string(), 1)], "target bit {bit} word {which}");
            assert_eq!(r.reader.counts.draws, 0);
        }
    }
}

/// Row cp1-0160: a wait that times out on a word no label entry names says `wait_word_no_writer` while no DMA_DATA or COPY_DATA has written
/// memory, and `dma_label_book_not_reached` for a word a copy or fill wrote (the copy or fill may have written it; no label history book of them is kept); a word a
/// WRITE_DATA label wrote is still a plain `wait_timeout`. The copy and the fill themselves run as before.
#[test]
fn cp1_a_wait_on_an_unbooked_word_after_a_dma_or_copy_names_the_missing_book() {
    let (src, dst, never, known) = (BASE + 0x9_0000, BASE + 0x9_1000, BASE + 0x9_2000, BASE + 0x9_3000);
    let wait = |a: u64| pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, a as u32, (a >> 32) as u32, 9, 0xFFFF_FFFF, 10]);
    let label = pkt(op::WRITE_DATA, &[5 << 8, known as u32, (known >> 32) as u32, 1]);
    let dma_copy = pkt(op::DMA_DATA, &[0, src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32, 16]);
    let dma_fill = pkt(op::DMA_DATA, &[2 << 29, 0xAB, 0, dst as u32, (dst >> 32) as u32, 16]);
    let copy_data = pkt(op::COPY_DATA, &[(1 << 8) | 2, src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32]);
    // No block write: the old name.
    let mut rig = Rig::new();
    rig.run(&wait(never));
    assert_eq!(rig.named(), vec![("wait_word_no_writer".to_string(), 1)]);
    // After each block write, the new name, and the write was done.
    for (what, packets) in [("dma copy", dma_copy), ("dma fill", dma_fill), ("copy_data", copy_data)] {
        let mut rig = Rig::new();
        rig.host.put(src, &[0x11, 0x22, 0x33, 0x44]);
        rig.run(&cat(&[packets, wait(dst), wait(never)]));
        // (The word the copy wrote takes the new name; a word beyond it keeps the old one: see the fucp1dmaname test below.)
        assert_eq!(rig.named(), vec![("dma_label_book_not_reached".to_string(), 1), ("wait_word_no_writer".to_string(), 1)], "{what}");
        assert_ne!(rig.host.get(dst), 0, "{what} ran");
    }
    // A booked word and a block write that failed (destination not mapped) change nothing.
    let mut rig = Rig::new();
    rig.run(&cat(&[label.clone(), wait(known)]));
    assert_eq!(rig.named(), vec![("wait_timeout".to_string(), 1)]);
    let mut rig = Rig::new();
    let outside = BASE + 0x40_0000;
    rig.host.set_limits(u64::MAX, BASE + 0x20_0000);
    rig.run(&cat(&[pkt(op::DMA_DATA, &[0, src as u32, (src >> 32) as u32, outside as u32, (outside >> 32) as u32, 16]), wait(never)]));
    assert_eq!((rig.skip(name::DMA_LABEL_BOOK_NOT_REACHED), rig.skip(name::WAIT_WORD_NO_WRITER)), (0, 1), "{:?}", rig.named());
    let mut booked = Rig::new();
    booked.run(&cat(&[dma_fill_to(known), label, wait(known)]));
    assert_eq!(booked.named(), vec![("wait_timeout".to_string(), 1)], "a booked word keeps its name after a DMA");
}

/// Row cp1-0160 (fucp1dmaname): the DMA name is given only for a waited word a DMA_DATA or COPY_DATA wrote; a wait on another unbooked word
/// after a copy keeps `wait_word_no_writer`. Every form that writes: DMA copy, DMA fill, DMA with an indirect destination (one dword), COPY_DATA
/// of four and of eight bytes; the word below, at, past and straddling the written range edges.
#[test]
fn cp1_dma_name_only_for_a_word_a_copy_wrote() {
    let (src, dst, other) = (BASE + 0x9_0000, BASE + 0x9_1000, BASE + 0x9_2000);
    let wait = |a: u64| pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, a as u32, (a >> 32) as u32, 9, 0xFFFF_FFFF, 10]);
    let dma_copy = pkt(op::DMA_DATA, &[0, src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32, 16]);
    let dma_fill = pkt(op::DMA_DATA, &[2 << 29, 0xAB, 0, dst as u32, (dst >> 32) as u32, 16]);
    // dst_address_increment disabled (c6 bit 29): the copy writes one dword at the destination.
    let dma_daic = pkt(op::DMA_DATA, &[0, src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32, (1 << 29) | 16]);
    let copy4 = pkt(op::COPY_DATA, &[(1 << 8) | 2, src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32]);
    let copy8 = pkt(op::COPY_DATA, &[(1 << 16) | (1 << 8) | 2, src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32]);
    // (what, packet, written bytes at dst)
    for (what, packet, len) in [("dma copy", dma_copy, 16u64), ("dma fill", dma_fill, 16), ("copy_data 4", copy4, 4), ("copy_data 8", copy8, 8), ("dma daic", dma_daic, 4)] {
        let probe = |a: u64| {
            let mut rig = Rig::new();
            rig.host.put(src, &[0x11, 0x22, 0x33, 0x44]);
            rig.run(&cat(&[packet.clone(), wait(a)]));
            rig.named()
        };
        let dma = vec![("dma_label_book_not_reached".to_string(), 1)];
        let none = vec![("wait_word_no_writer".to_string(), 1)];
        assert_eq!(probe(dst), dma, "{what}: first written word");
        assert_eq!(probe(dst + len - 4), dma, "{what}: last written word");
        assert_eq!(probe(dst + len), none, "{what}: the word past the range");
        assert_eq!(probe(dst - 4), none, "{what}: the word below the range");
        assert_eq!(probe(other), none, "{what}: an unrelated word");
        assert_eq!(probe(dst + 0x800), none, "{what}: a word inside the page but away from the range");
    }
}

/// Must change nothing: with no copy written, a wait on an unbooked word keeps its name for any address; a booked word keeps `wait_timeout`
/// whether or not a copy wrote elsewhere; two copies at different places each name only their own range.
#[test]
fn cp1_dma_name_with_no_copy_or_other_copies_changes_nothing() {
    let (src, a, b, mid) = (BASE + 0x9_0000, BASE + 0x9_1000, BASE + 0x9_3000, BASE + 0x9_2000);
    let wait = |x: u64| pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, x as u32, (x >> 32) as u32, 9, 0xFFFF_FFFF, 10]);
    for x in [a, mid, b] {
        let mut rig = Rig::new();
        rig.run(&wait(x));
        assert_eq!(rig.named(), vec![("wait_word_no_writer".to_string(), 1)], "no copy at {x:#x}");
    }
    let mut rig = Rig::new();
    rig.host.put(src, &[1, 2, 3, 4]);
    rig.run(&cat(&[dma_fill_to(a), dma_fill_to(b), wait(a), wait(mid), wait(b)]));
    assert_eq!((rig.skip(name::DMA_LABEL_BOOK_NOT_REACHED), rig.skip(name::WAIT_WORD_NO_WRITER)), (2, 1), "{:?}", rig.named());
    // A label word stays a plain timeout with a copy elsewhere.
    let label = pkt(op::WRITE_DATA, &[5 << 8, mid as u32, (mid >> 32) as u32, 1]);
    let mut rig = Rig::new();
    rig.run(&cat(&[dma_fill_to(a), label, wait(mid)]));
    assert_eq!(rig.named(), vec![("wait_timeout".to_string(), 1)]);
}

/// The ranges a copy wrote merge when they touch or overlap (two adjacent fills cover the word at their join) and stay bounded
/// (see `dma_ranges` tests); a burst of far more disjoint copies than the set holds answers with the DMA name for any unbooked word.
#[test]
fn cp1_dma_ranges_merge_and_stay_bounded() {
    let wait = |x: u64| pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, x as u32, (x >> 32) as u32, 9, 0xFFFF_FFFF, 10]);
    let base = BASE + 0x9_1000;
    let mut rig = Rig::new();
    // Two fills of 16 bytes that touch: one range, the word at the join is written.
    rig.run(&cat(&[dma_fill_to(base), dma_fill_to(base + 16), wait(base + 12), wait(base + 16), wait(base + 32)]));
    assert_eq!((rig.skip(name::DMA_LABEL_BOOK_NOT_REACHED), rig.skip(name::WAIT_WORD_NO_WRITER)), (2, 1), "{:?}", rig.named());
    // Far more disjoint fills than the set holds: bounded, and past the bound the old, conservative name for an unbooked word.
    let mut rig = Rig::new();
    let n = super::effects::dma_ranges_max() as u64 + 8;
    let mut packets = Vec::new();
    for i in 0..n {
        packets.extend(dma_fill_to(base + 0x100 + i * 0x20));
    }
    let far = base + 0x100 + n * 0x20 + 0x1000;
    packets.extend(wait(far));
    rig.run(&packets);
    assert_eq!((rig.skip(name::DMA_LABEL_BOOK_NOT_REACHED), rig.skip(name::WAIT_WORD_NO_WRITER)), (1, 0), "{:?}", rig.named());
}

fn dma_fill_to(dst: u64) -> Vec<u32> {
    pkt(op::DMA_DATA, &[2 << 29, 0xAB, 0, dst as u32, (dst >> 32) as u32, 16])
}
