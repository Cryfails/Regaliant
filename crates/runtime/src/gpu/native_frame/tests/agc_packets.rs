//! Unit tests of R12 rules that exist and had no test: the WRITE_DATA `addr_incr` bit, the DMA_DATA `saic` and `daic` bits, the private packets
//! WORKLOADS_ACTIVE / WORKLOAD_COMPLETE / SET_MARKER (accepted with no effect) and the private BRANCH's choice of buffer. No behaviour changes here.

use super::*;

const SH_ADDR: u32 = 0xB000;

/// The counts without the two clocks (`busy_ns`, `wait_ns` are wall time, different on every run).
fn stable(c: Counts) -> Counts {
    Counts { busy_ns: 0, wait_ns: 0, ..c }
}

/// PAL `PM4_ME_WRITE_DATA` ordinal2 `addr_incr` bit 16 (`ME_WRITE_DATA_addr_incr_enum`: 0 increment_address, 1 do_not_increment_address; the PFP
/// packet has the same bit): with bit 16 clear a multi-dword WRITE_DATA writes dword i at address + 4 * i (memory) or register + i (register
/// destination); with it set every dword goes to the one address and the last one stays. A single dword and the packet's other effects do not depend on it.
#[test]
fn r12_write_data_addr_incr_bit_both_values_for_memory_and_register_destinations() {
    let at = BASE + 0x8_0000;
    let words = [0xA1u32, 0xA2, 0xA3, 0xA4];
    let write = |dst: u32, no_incr: bool, n: usize, addr: u64, words: &[u32]| {
        let mut rig = Rig::new();
        let mut payload = vec![(dst << 8) | ((no_incr as u32) << 16), lo(addr), hi(addr)];
        payload.extend_from_slice(&words[..n]);
        rig.run(&pkt(op::WRITE_DATA, &payload));
        rig
    };
    for dst in [1u32, 2, 5] {
        for n in 1..=4usize {
            // addr_incr 0: consecutive dwords, nothing beyond the count.
            let rig = write(dst, false, n, at, &words);
            for i in 0..4usize {
                assert_eq!(rig.host.get(at + 4 * i as u64), if i < n { words[i] } else { 0 }, "dst {dst} n {n} incr dword {i}");
            }
            assert!(rig.reader.skips.is_empty(), "dst {dst} n {n}: {:?}", rig.reader.skips);
            // addr_incr 1: the one address ends with the last dword; the next dwords are not touched.
            let rig = write(dst, true, n, at, &words);
            assert_eq!(rig.host.get(at), words[n - 1], "dst {dst} n {n} no-incr last dword");
            for i in 1..4u64 {
                assert_eq!(rig.host.get(at + 4 * i), 0, "dst {dst} n {n} no-incr dword {i} untouched");
            }
            assert!(rig.reader.skips.is_empty(), "dst {dst} n {n}: {:?}", rig.reader.skips);
            assert_eq!(rig.counts().write_data, 1);
        }
    }
    // A label is one dword, or two dwords of a 64-bit value at consecutive addresses: the second form only with addr_incr 0.
    assert_eq!(write(5, false, 1, at, &words).counts().labels, 1);
    assert_eq!(write(5, true, 1, at, &words).counts().labels, 1);
    assert_eq!(write(5, false, 2, at, &words).counts().labels, 1);
    assert_eq!(write(5, true, 2, at, &words).counts().labels, 0);
    assert_eq!(write(5, false, 3, at, &words).counts().labels, 0);
    assert_eq!(write(5, true, 3, at, &words).counts().labels, 0);
    // WRITE_DATA encodes a DWORD register index (PAL dst_mmreg_addr, AMD gfx_v10_0_write_data_to_reg).
    // Incr 0 writes registers r, r+1, r+2; incr 1 writes r three times, the last value stays.
    let reg = SH_ADDR / 4 + 3;
    let rig = write(0, false, 3, reg as u64, &words);
    assert_eq!((rig.reader.reg(Space::Sh, 3), rig.reader.reg(Space::Sh, 4), rig.reader.reg(Space::Sh, 5), rig.reader.reg(Space::Sh, 6)), (0xA1, 0xA2, 0xA3, 0));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    let rig = write(0, true, 3, reg as u64, &words);
    assert_eq!((rig.reader.reg(Space::Sh, 3), rig.reader.reg(Space::Sh, 4), rig.reader.reg(Space::Sh, 5)), (0xA3, 0, 0));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    // The bit is the only difference between the two walks: after the packet the walk goes on and the register file outside the written range is the same.
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::WRITE_DATA, &[(5 << 8) | (1 << 16), lo(at), hi(at), 1, 2]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    assert_eq!((rig.counts().draws, rig.host.get(at), rig.host.get(at + 4)), (1, 2, 0));
    // Must change nothing: one dword with the bit set or clear gives the same memory, the same registers, the same counts and no name.
    for dst in [1u32, 5] {
        let (a, b) = (write(dst, false, 1, at, &words), write(dst, true, 1, at, &words));
        assert_eq!((a.host.get(at), a.host.get(at + 4)), (b.host.get(at), b.host.get(at + 4)), "dst {dst}");
        assert!(a.reader.state() == b.reader.state(), "dst {dst}");
        assert_eq!(stable(a.counts()), stable(b.counts()), "dst {dst}");
        assert!(a.reader.skips.is_empty() && b.reader.skips.is_empty());
    }
    let (a, b) = (write(0, false, 1, reg as u64, &words), write(0, true, 1, reg as u64, &words));
    assert!(a.reader.state() == b.reader.state());
    assert_eq!(stable(a.counts()), stable(b.counts()));
}

/// PAL `PM4_ME_DMA_DATA` ordinal7 `saic` bit 28 and `daic` bit 29 (`ME_DMA_DATA_saic_enum` / `daic_enum`: 0 increment, 1 no_increment): a copy
/// (src_sel 0 or 3) goes dword by dword; with saic the source address stays (every dword read is the first one), with daic the destination
/// address stays (the last dword read ends there). The memory a copy needs is the 4 bytes of the one address, not the whole byte count.
/// An immediate fill (src_sel 2) ignores saic and, with daic, writes the one dword; a register source (sas) fills, and with daic writes one dword.
#[test]
fn r12_dma_data_saic_and_daic_bits_every_combination() {
    let (src, dst) = (BASE + 0x9_0000, BASE + 0x9_1000);
    let data = [0x11u32, 0x22, 0x33, 0x44];
    let run = |src_sel: u32, dst_sel: u32, saic: bool, daic: bool, bytes: u32| {
        let mut rig = Rig::new();
        rig.host.put(src, &data);
        let c6 = bytes | ((saic as u32) << 28) | ((daic as u32) << 29);
        rig.run(&pkt(op::DMA_DATA, &[(src_sel << 29) | (dst_sel << 20), lo(src), hi(src), lo(dst), hi(dst), c6]));
        rig
    };
    let dst_words = |rig: &Rig| [0u64, 4, 8, 12, 16].map(|o| rig.host.get(dst + o));
    for src_sel in [0u32, 3] {
        for dst_sel in [0u32, 3] {
            let ctx = format!("src_sel {src_sel} dst_sel {dst_sel}");
            let rig = run(src_sel, dst_sel, false, false, 16);
            assert_eq!(dst_words(&rig), [0x11, 0x22, 0x33, 0x44, 0], "{ctx} plain copy");
            let rig = run(src_sel, dst_sel, true, false, 16);
            assert_eq!(dst_words(&rig), [0x11, 0x11, 0x11, 0x11, 0], "{ctx} saic");
            let rig = run(src_sel, dst_sel, false, true, 16);
            assert_eq!(dst_words(&rig), [0x44, 0, 0, 0, 0], "{ctx} daic");
            let rig = run(src_sel, dst_sel, true, true, 16);
            assert_eq!(dst_words(&rig), [0x11, 0, 0, 0, 0], "{ctx} saic and daic");
            for (saic, daic) in [(false, false), (true, false), (false, true), (true, true)] {
                let rig = run(src_sel, dst_sel, saic, daic, 16);
                assert!(rig.reader.skips.is_empty(), "{ctx} {saic} {daic}: {:?}", rig.reader.skips);
                assert_eq!(rig.counts().dma_data, 1);
                assert_eq!(rig.counts().copies, 1);
            }
        }
    }
    // Must change nothing: a one-dword copy, and a copy to dst_nowhere (dst_sel 2), are the same with every combination of the two bits.
    for (saic, daic) in [(true, false), (false, true), (true, true)] {
        let (a, b) = (run(0, 0, false, false, 4), run(0, 0, saic, daic, 4));
        assert_eq!(dst_words(&a), dst_words(&b), "{saic} {daic}");
        assert_eq!(stable(a.counts()), stable(b.counts()));
        assert!(a.reader.state() == b.reader.state() && b.reader.skips.is_empty());
        let rig = run(0, 2, saic, daic, 16);
        assert_eq!(dst_words(&rig), [0; 5]);
        assert!(rig.reader.skips.is_empty());
    }
    // A zero byte count writes nothing with any combination.
    for (saic, daic) in [(true, true), (false, true)] {
        assert_eq!(dst_words(&run(0, 0, saic, daic, 0)), [0; 5]);
    }
    // Only the 4 bytes of the one address must be mapped: daic needs the destination dword, saic the source dword.
    let tight = |saic: bool, daic: bool, mapped_end: u64, dst_at: u64, src_at: u64| {
        let mut rig = Rig::new();
        rig.host.put(src_at, &data);
        rig.host.set_limits(u64::MAX, mapped_end);
        rig.run(&pkt(op::DMA_DATA, &[0, lo(src_at), hi(src_at), lo(dst_at), hi(dst_at), 16 | ((saic as u32) << 28) | ((daic as u32) << 29)]));
        rig
    };
    // The packet itself is placed at the base of memory, below both addresses; everything below mapped_end is mapped.
    let (low, high) = (BASE + 0x1_0000, BASE + 0x1_2000);
    // Destination end of mapped memory at dst + 4: only daic copes. The source is below it.
    let rig = tight(false, true, high + 4, high, low);
    assert_eq!(rig.host.get(high), 0x44);
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    let rig = tight(false, false, high + 4, high, low);
    assert_eq!(named_skips(&rig), vec![(name::DMA_DATA_DST_OUTSIDE_MEMORY.to_string(), 1)]);
    assert_eq!(rig.host.get(high), 0);
    // Source end of mapped memory at src + 4: only saic copes. The destination is below it.
    let rig = tight(true, false, high + 4, low, high);
    assert_eq!((rig.host.get(low), rig.host.get(low + 12)), (0x11, 0x11));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    let rig = tight(false, false, high + 4, low, high);
    assert_eq!(named_skips(&rig), vec![(name::DMA_DATA_SRC_OUTSIDE_MEMORY.to_string(), 1)]);
    assert_eq!(rig.host.get(low), 0);

    // An immediate fill (src_sel 2, the immediate is the low address word): saic has no source to hold, daic writes the one dword.
    for saic in [false, true] {
        let rig = run(2, 0, saic, false, 16);
        assert_eq!(dst_words(&rig), [lo(src), lo(src), lo(src), lo(src), 0], "fill saic {saic}");
        assert_eq!(rig.counts().fills, 1);
        let rig = run(2, 0, saic, true, 16);
        assert_eq!(dst_words(&rig), [lo(src), 0, 0, 0, 0], "fill daic saic {saic}");
        assert!(rig.reader.skips.is_empty());
    }
    // A register source (sas) with the register file's value and no increment (`saic` 1): a fill of every dword, with daic the one dword (the named
    // GDS/register-source skip is the same in both). With `saic` 0 (increment) and several dwords no source gives the register address step: named
    // (`dma_data_src_register_increment_unmodelled`), nothing written; the one rule is `effects_dma::refuse_form`, shared by every path.
    for daic in [false, true] {
        let mut rig = Rig::new();
        let reg_addr = 0x30000 + 4 * 0xC1;
        rig.run(&cat(&[pkt(op::SET_UCONFIG_REG, &[0xC1, 9]), pkt(op::DMA_DATA, &[0, reg_addr, 0, lo(dst), hi(dst), 16 | 1 << 26 | 1 << 28 | ((daic as u32) << 29)])]));
        assert_eq!(dst_words(&rig), if daic { [9, 0, 0, 0, 0] } else { [9, 9, 9, 9, 0] }, "register source daic {daic}");
        assert_eq!(named_skips(&rig), vec![(name::DMA_DATA_SRC_REGISTER_OR_GDS.to_string(), 1)]);
        let mut rig = Rig::new();
        rig.run(&cat(&[pkt(op::SET_UCONFIG_REG, &[0xC1, 9]), pkt(op::DMA_DATA, &[0, reg_addr, 0, lo(dst), hi(dst), 16 | 1 << 26 | ((daic as u32) << 29)])]));
        assert_eq!(dst_words(&rig), [0; 5], "register source with increment daic {daic}");
        assert_eq!(named_skips(&rig), vec![("dma_data_src_register_increment_unmodelled".to_string(), 1)]);
    }
}

/// The game library's private packets (`hle/libs/agc_cmd.rs` `pop`): WORKLOADS_ACTIVE (3), WORKLOAD_COMPLETE (4) and SET_MARKER (6) are accepted with
/// no effect on registers, memory, the marker depth or the counts of draws, name nothing and the walk goes on with the next packet. PUSH_MARKER (5)
/// and POP_MARKER (7) are the must-change case: they move the marker depth, SET_MARKER does not.
#[test]
fn r12_private_workload_and_set_marker_packets_are_accepted_with_no_effect() {
    let at = BASE + 0x8_0000;
    // Marker payload as `marker_payload` writes it: the colour, then the text with its terminator, little-endian packed.
    let text = [0x6C6C_6548u32, 0x0000_006F];
    let draw = || pkt(op::DRAW_INDEX_AUTO, &[3, 0]);
    let after = |packet: Vec<u32>| {
        let mut rig = Rig::new();
        rig.host.put(at, &[0x5555]);
        rig.run(&cat(&[packet, draw(), write_label(at + 8, 7)]));
        rig
    };
    let base = after(Vec::new());
    assert_eq!((base.counts().draws, base.host.get(at + 8), base.reader.markers), (1, 7, 0));
    let packets: Vec<(&str, Vec<u32>)> = vec![
        ("WORKLOADS_ACTIVE", private(pop::WORKLOADS_ACTIVE, &[0, 2, 5, 6])),
        ("WORKLOADS_ACTIVE with no ids", private(pop::WORKLOADS_ACTIVE, &[1, 0])),
        ("WORKLOAD_COMPLETE", private(pop::WORKLOAD_COMPLETE, &[0, 5])),
        ("WORKLOAD_COMPLETE other stream and id", private(pop::WORKLOAD_COMPLETE, &[3, 0xFFFF_FFFF])),
        ("SET_MARKER", private(pop::SET_MARKER, &[0xFF00_FF00, text[0], text[1]])),
        ("SET_MARKER empty text", private(pop::SET_MARKER, &[0, 0])),
    ];
    for (what, packet) in packets {
        let rig = after(packet);
        assert!(rig.reader.skips.is_empty(), "{what}: {:?}", rig.reader.skips);
        assert!(rig.reader.stops.is_empty(), "{what}: {:?}", rig.reader.stops);
        assert_eq!(rig.reader.markers, 0, "{what}");
        assert!(rig.reader.state() == base.reader.state(), "{what}: registers");
        assert_eq!(rig.host.get(at), 0x5555, "{what}: memory");
        // The walk goes on: the next draw is counted and the label after it is written.
        assert_eq!((rig.counts().draws, rig.host.get(at + 8)), (1, 7), "{what}");
        let mut expect = stable(base.counts());
        expect.packets = rig.counts().packets;
        assert_eq!(stable(rig.counts()), expect, "{what}: only the packet count differs from no packet");
    }
    // A packet shorter than the library writes it (WORKLOAD_COMPLETE and SET_MARKER with no arguments) is the stricter rule of `pm4_min::private_args_min`:
    // named `packet_payload_short:<0x100 | op>`, no effect, the walk goes on. (It was accepted before that rule; the refusal wins where the two disagree.)
    for operation in [pop::WORKLOAD_COMPLETE, pop::SET_MARKER] {
        let rig = after(private(operation, &[]));
        assert_eq!(named_skips(&rig), vec![(format!("packet_payload_short:{:#x}", 0x100 | operation), 1)], "op {operation}");
        assert_eq!((rig.reader.markers, rig.counts().draws, rig.host.get(at + 8)), (0, 1, 7), "op {operation}");
    }
    // Must-change case: the marker depth. PUSH_MARKER adds one, POP_MARKER takes it back, SET_MARKER between them leaves it where it was.
    let rig = after(cat(&[private(pop::PUSH_MARKER, &[0, text[0], text[1]]), private(pop::SET_MARKER, &[0, text[0], text[1]])]));
    assert_eq!(rig.reader.markers, 1);
    let rig = after(cat(&[private(pop::PUSH_MARKER, &[0, text[0], text[1]]), private(pop::SET_MARKER, &[0, text[0], text[1]]), private(pop::POP_MARKER, &[])]));
    assert_eq!(rig.reader.markers, 0);
    assert!(rig.reader.skips.is_empty());
}

/// The game library's private BRANCH (`hle/libs/agc_cmd.rs` `pop::BRANCH`, writer `sceAgcCbBranch`): dwords `mode | func << 8`, the address of a 64-bit
/// word, a 64-bit mask, a 64-bit reference, then buffer 1 (address, size | cache_policy << 28) taken when the comparison passes and buffer 2 otherwise.
/// The comparison is `(word & mask) func (reference & mask)` with func the WAIT_REG_MEM function (PAL `ME_WAIT_REG_MEM_function_enum`: 0 always, 1 <,
/// 2 <=, 3 ==, 4 !=, 5 >=, 6 >), all 64 bits unsigned. The chosen buffer is walked, then the walk goes on after the packet; the other buffer is not read.
#[test]
fn r12_private_branch_picks_buffer_1_or_2_from_the_64_bit_word_under_the_mask() {
    let (cond, l1, l2, after) = (BASE + 0x8_0000, BASE + 0x8_1000, BASE + 0x8_2000, BASE + 0x8_3000);
    // Each buffer writes its own label, so the memory says which one was walked; buffer 2 also draws twice.
    let buf1 = cat(&[write_label(l1, 0x11)]);
    let buf2 = cat(&[write_label(l2, 0x22), pkt(op::DRAW_INDEX_AUTO, &[3, 0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    // The oracle is written from the enum, not from the reader's own table: pass(func, value, reference).
    let expect = |func: u32, value: u64, reference: u64| match func {
        0 => true,
        1 => value < reference,
        2 => value <= reference,
        3 => value == reference,
        4 => value != reference,
        5 => value >= reference,
        6 => value > reference,
        _ => unreachable!(),
    };
    let branch = |func: u32, word: u64, mask: u64, reference: u64, cp1: u32, cp2: u32| {
        let mut rig = Rig::new();
        rig.host.put(cond, &[lo(word), hi(word)]);
        let (b1, b2) = (rig.place(&buf1), rig.place(&buf2));
        rig.run(&cat(&[
            private(
                pop::BRANCH,
                &[func << 8, lo(cond), hi(cond), lo(mask), hi(mask), lo(reference), hi(reference), lo(b1), hi(b1), buf1.len() as u32 | (cp1 << 28), lo(b2), hi(b2), buf2.len() as u32 | (cp2 << 28)],
            ),
            write_label(after, 0x33),
        ]));
        (rig, b1, b2)
    };
    let all = u64::MAX;
    // (word, mask, reference): below, equal and above the reference, with the difference in the low word, in the high word, and only outside the mask.
    let cases: [(u64, u64, u64); 9] = [
        (4, all, 5),
        (5, all, 5),
        (6, all, 5),
        (0x0000_0001_0000_0000, all, 0x0000_0002_0000_0000),
        (0x0000_0002_0000_0000, all, 0x0000_0002_0000_0000),
        (0x0000_0003_0000_0000, all, 0x0000_0002_0000_0000),
        // High word larger, low word smaller: a 64-bit unsigned compare says greater (a low-word-only compare would say less).
        (0x0000_0003_0000_0001, all, 0x0000_0002_0000_00FF),
        // Differences only outside the mask: equal under it.
        (0xFFFF_0000_0000_0007, 0x0000_0000_0000_00FF, 0x1234_0000_0000_0007),
        // Equal outside the mask is not enough when the masked bits differ.
        (0x0000_0000_0000_0107, 0x0000_0000_0000_01FF, 0x0000_0000_0000_0007),
    ];
    for func in 0u32..=6 {
        for (word, mask, reference) in cases {
            let want = expect(func, word & mask, reference & mask);
            let ctx = format!("func {func} word {word:#x} mask {mask:#x} ref {reference:#x}");
            let (rig, _, _) = branch(func, word, mask, reference, 0, 0);
            assert_eq!((rig.host.get(l1) == 0x11, rig.host.get(l2) == 0x22), (want, !want), "{ctx}: the chosen buffer");
            assert_eq!(rig.counts().draws, if want { 0 } else { 2 }, "{ctx}");
            assert_eq!(rig.host.get(after), 0x33, "{ctx}: the walk goes on after the packet");
            assert!(rig.reader.skips.is_empty() && rig.reader.stops.is_empty(), "{ctx}: {:?} {:?}", rig.reader.skips, rig.reader.stops);
            assert_eq!(rig.reader.markers, 0);
        }
    }
    // The cache policy bits above the size (cp1, cp2 in 29:28) change nothing.
    for cp in 0u32..4 {
        for pass in [true, false] {
            let (word, reference) = if pass { (5, 5) } else { (6, 5) };
            let (rig, _, _) = branch(3, word, all, reference, cp, 3 - cp);
            assert_eq!((rig.host.get(l1) == 0x11, rig.host.get(l2) == 0x22, rig.counts().draws), (pass, !pass, if pass { 0 } else { 2 }), "cp {cp} pass {pass}");
            assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
        }
    }
    // The branch changes nothing else: the registers after a branch are those of the same walk with the chosen buffer run directly.
    let (taken, _, _) = branch(3, 5, all, 5, 0, 0);
    let mut direct = Rig::new();
    direct.run(&cat(&[buf1.clone(), write_label(after, 0x33)]));
    assert!(taken.reader.state() == direct.reader.state());
    // A chosen buffer with no address or no size is walked as nothing (the other buffer is not taken instead) and the walk goes on without a name.
    for (pass, b1_addr_zero) in [(true, true), (false, false)] {
        let mut rig = Rig::new();
        rig.host.put(cond, &[5, 0]);
        let other = rig.place(&buf2);
        let (func_ref, zero_size) = if pass { (5u32, false) } else { (6u32, true) };
        let b1 = [if b1_addr_zero { 0 } else { lo(other) }, if b1_addr_zero { 0 } else { hi(other) }, buf2.len() as u32];
        let b2 = [0, 0, if zero_size { 0 } else { buf2.len() as u32 }];
        rig.run(&cat(&[
            private(pop::BRANCH, &[3 << 8, lo(cond), hi(cond), !0, !0, func_ref, 0, b1[0], b1[1], b1[2], b2[0], b2[1], b2[2]]),
            write_label(after, 0x33),
        ]));
        assert_eq!((rig.counts().draws, rig.host.get(l2), rig.host.get(after)), (0, 0, 0x33), "pass {pass}");
        assert!(rig.reader.skips.is_empty() && rig.reader.stops.is_empty());
    }
}

/// The private BRANCH's control dword is `mode | func << 8` (`sceAgcCbBranch` writes `mode & 3` and `func & 7`, so the game library can write func 7 and
/// any mode). PAL `ME_WAIT_REG_MEM_function_enum` defines the function values 0 to 6 only: func 7 refuses by name (`branch_function_unmodelled:7`), reads
/// no condition, takes neither buffer and the walk goes on after the packet. Mode 2 and 3 have no meaning (`sceAgcDcbJump`'s mode is the one-bit chain
/// flag) and refuse by name, `branch_mode_undefined:<mode>`; mode 1 (chain) is tested in `cp_fields.rs`. Must change nothing: funcs 0 to 6 with mode 0
/// choose a buffer as before and name nothing.
#[test]
fn fuagcbranch_func_7_and_nonzero_mode_refuse_by_name_and_take_no_buffer() {
    let (cond, l1, l2, after) = (BASE + 0x8_0000, BASE + 0x8_1000, BASE + 0x8_2000, BASE + 0x8_3000);
    let buf1 = cat(&[write_label(l1, 0x11)]);
    let buf2 = cat(&[write_label(l2, 0x22), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    let branch = |ctl: u32, word: u64, reference: u64| {
        let mut rig = Rig::new();
        rig.host.put(cond, &[lo(word), hi(word)]);
        let (b1, b2) = (rig.place(&buf1), rig.place(&buf2));
        rig.run(&cat(&[
            private(pop::BRANCH, &[ctl, lo(cond), hi(cond), !0, !0, lo(reference), hi(reference), lo(b1), hi(b1), buf1.len() as u32, lo(b2), hi(b2), buf2.len() as u32]),
            write_label(after, 0x33),
        ]));
        rig
    };
    let taken = |rig: &Rig| (rig.host.get(l1) == 0x11, rig.host.get(l2) == 0x22);
    // Func 7 with mode 0: both a word that is equal to and one that differs from the reference (the old answer was false, buffer 2, for both).
    for (word, reference) in [(5u64, 5u64), (6, 5), (4, 5)] {
        let rig = branch(7 << 8, word, reference);
        assert_eq!(taken(&rig), (false, false), "func 7 word {word}");
        assert_eq!(named_skips(&rig), vec![("branch_function_unmodelled:7".to_string(), 1)], "func 7 word {word}");
        assert_eq!((rig.counts().draws, rig.host.get(after)), (0, 0x33), "the walk goes on after the packet");
        assert!(rig.reader.stops.is_empty());
    }
    // Mode 2 and 3 with every function (0 to 6): refused by name, no condition read, neither buffer taken, the walk goes on after the packet;
    // function 7 refuses by its own name first and takes no buffer, and no mode name (the packet is not carried out).
    for mode in 2u32..=3 {
        for func in 0u32..=7 {
            let rig = branch((func << 8) | mode, 5, 5);
            let ctx = format!("func {func} mode {mode}");
            if func == 7 {
                assert_eq!(taken(&rig), (false, false), "{ctx}");
                assert_eq!(named_skips(&rig), vec![("branch_function_unmodelled:7".to_string(), 1)], "{ctx}");
                assert_eq!((rig.counts().draws, rig.host.get(after)), (0, 0x33));
                continue;
            }
            assert_eq!(taken(&rig), (false, false), "{ctx}");
            assert_eq!(named_skips(&rig), vec![(format!("branch_mode_undefined:{mode}"), 1u64)], "{ctx}");
            assert_eq!((rig.counts().draws, rig.host.get(after)), (0, 0x33), "{ctx}");
            assert!(rig.reader.stops.is_empty(), "{ctx}");
        }
    }
    // The refusal reads nothing: with an unmapped condition word func 7 names only itself, not the unreadable condition.
    let nowhere = BASE + 0x40_0000;
    let mut rig = Rig::new();
    rig.host.set_limits(u64::MAX, nowhere);
    rig.run(&private(pop::BRANCH, &[7 << 8, lo(nowhere), hi(nowhere), !0, !0, 0, 0, 0, 0, 0, 0, 0, 0]));
    assert_eq!(named_skips(&rig), vec![("branch_function_unmodelled:7".to_string(), 1)]);
    // Must change nothing: funcs 0 to 6 with mode 0 take buffer 1 or 2 by the comparison and name nothing.
    for func in 0u32..=6 {
        for (word, reference) in [(4u64, 5u64), (5, 5), (6, 5)] {
            let pass = match func {
                0 => true,
                1 => word < reference,
                2 => word <= reference,
                3 => word == reference,
                4 => word != reference,
                5 => word >= reference,
                _ => word > reference,
            };
            let rig = branch(func << 8, word, reference);
            assert_eq!(taken(&rig), (pass, !pass), "func {func} word {word}");
            assert!(rig.reader.skips.is_empty(), "func {func}: {:?}", rig.reader.skips);
            assert_eq!(rig.host.get(after), 0x33);
        }
    }
}

/// WRITE_DATA `dst_sel` (PAL `ME_WRITE_DATA_dst_sel_enum`, a 4-bit field: 0 mem_mapped_register, 1 memory_sync_across_grbm, 2 tc_l2, 3 gds, 5 memory;
/// 4 and 6 to 15 are not defined). The reader carries out 0, 1, 2 and 5; every other value names `write_data_dst_<value>` and writes nothing.
#[test]
fn fuagcbranch_write_data_every_dst_sel_value_is_carried_out_or_named() {
    let at = BASE + 0x8_0000;
    let reg = SH_ADDR / 4 + 3;
    for dst in 0u32..16 {
        let mut rig = Rig::new();
        let addr = if dst == 0 { reg as u64 } else { at };
        rig.run(&pkt(op::WRITE_DATA, &[dst << 8, lo(addr), hi(addr), 0x1234]));
        assert_eq!(rig.counts().write_data, 1, "dst {dst}");
        match dst {
            0 => {
                assert_eq!(rig.reader.reg(Space::Sh, 3), 0x1234, "dst 0 writes the register");
                assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
            }
            1 | 2 | 5 => {
                assert_eq!(rig.host.get(at), 0x1234, "dst {dst} writes memory");
                assert!(rig.reader.skips.is_empty(), "dst {dst}: {:?}", rig.reader.skips);
            }
            _ => {
                assert_eq!(rig.host.get(at), 0, "dst {dst} writes nothing");
                assert_eq!(rig.reader.reg(Space::Sh, 3), 0, "dst {dst} writes no register");
                assert_eq!(named_skips(&rig), vec![(format!("write_data_dst_{dst}"), 1)], "dst {dst}");
            }
        }
    }
}

/// DMA_DATA `src_sel` (dword 1 bits 30:29, PAL `ME_DMA_DATA_src_sel_enum`: 0 src_addr_using_sas, 1 gds, 2 data, 3 src_addr_using_l2) with `sas` (dword 6
/// bit 26: 0 memory, 1 register), and `dst_sel` (bits 21:20, `ME_DMA_DATA_dst_sel_enum`: 0 dst_addr_using_das, 1 gds, 2 dst_nowhere, 3 dst_addr_using_l2)
/// with `das` (bit 27). Carried out: src_sel 0 (memory or, with sas, the register file: `saic` 1 or one dword), 2 and 3 (memory); dst_sel 0 and 3
/// (memory), 2 (nowhere). Named: gds (src_sel 1, dst_sel 1) and a register destination (das); `sas` with src_sel 1 is a combination no source
/// defines and is named `dma_data_src_sel_sas_unmodelled:1`, with nothing written (it used to write the register file's value); `sas` with src_sel 3 is
/// not read (the memory copy, counted `dma_data_sas_ignored:3`); `sas` with src_sel 2 (data) is named `dma_data_sas_with_src_sel_data`; a register source over several dwords with `saic` 0 (increment) is named
/// `dma_data_src_register_increment_unmodelled`. One rule for every path (`effects_dma::refuse_form`).
#[test]
fn fuagcbranch_dma_data_every_src_sel_and_dst_sel_value_is_carried_out_or_named() {
    let (src, dst) = (BASE + 0x9_0000, BASE + 0x9_1000);
    let reg_addr = 0x30000 + 4 * 0xC1;
    // The packet: src_sel, dst_sel, sas, das; the source is memory words 0x11.. (or the immediate 0xAB for src_sel 2, or the register address for sas).
    let run = |src_sel: u32, dst_sel: u32, sas: bool, das: bool| {
        let mut rig = Rig::new();
        rig.host.put(src, &[0x11, 0x22, 0x33, 0x44]);
        let src_word = if src_sel == 2 { 0xAB } else if sas && src_sel != 3 { reg_addr } else { lo(src) };
        let c1 = (src_sel << 29) | (dst_sel << 20);
        let c6 = 16 | ((sas as u32) << 26) | ((das as u32) << 27);
        rig.run(&cat(&[pkt(op::SET_UCONFIG_REG, &[0xC1, 9]), pkt(op::DMA_DATA, &[c1, src_word, if src_sel == 2 || (sas && src_sel != 3) { 0 } else { hi(src) }, lo(dst), hi(dst), c6])]));
        rig
    };
    let words = |rig: &Rig| [rig.host.get(dst), rig.host.get(dst + 4), rig.host.get(dst + 8), rig.host.get(dst + 12)];
    let gds_or_register = ("dma_data_src_register_or_gds".to_string(), 1u64);
    for src_sel in 0u32..4 {
        for sas in [false, true] {
            let rig = run(src_sel, 0, sas, false);
            let ctx = format!("src_sel {src_sel} sas {sas}");
            assert_eq!(rig.counts().dma_data, 1, "{ctx}");
            match (src_sel, sas) {
                (0, false) | (3, false) => {
                    assert_eq!(words(&rig), [0x11, 0x22, 0x33, 0x44], "{ctx}: a memory copy");
                    assert!(rig.reader.skips.is_empty(), "{ctx}: {:?}", rig.reader.skips);
                }
                (3, true) => {
                    // `sas` is not read for src_addr_using_l2: the same memory copy, counted once.
                    assert_eq!(words(&rig), [0x11, 0x22, 0x33, 0x44], "{ctx}: a memory copy");
                    assert_eq!(named_skips(&rig), vec![("dma_data_sas_ignored:3".to_string(), 1)], "{ctx}");
                }
                (0, true) => {
                    // 16 bytes with `saic` 0 (`saic__me_dma_data__increment`): the registers after the first would be read and no source
                    // gives the register address step, so the one rule (`effects_dma::refuse_form`, the same for every path) names it.
                    assert_eq!(words(&rig), [0; 4], "{ctx}: increment over several registers is not carried out");
                    assert_eq!(named_skips(&rig), vec![("dma_data_src_register_increment_unmodelled".to_string(), 1)], "{ctx}");
                }
                (2, false) => {
                    assert_eq!(words(&rig), [0xAB; 4], "{ctx}: the immediate fill");
                    assert!(rig.reader.skips.is_empty(), "{ctx}: {:?}", rig.reader.skips);
                }
                (2, true) => {
                    // PAL ties `sas` to src_addr_using_sas only; no source says what it does with `data`: named, nothing written.
                    assert_eq!(words(&rig), [0; 4], "{ctx}: nothing written");
                    assert_eq!(named_skips(&rig), vec![("dma_data_sas_with_src_sel_data".to_string(), 1)], "{ctx}");
                }
                (1, false) => {
                    assert_eq!(words(&rig), [0; 4], "{ctx}: gds has no value");
                    assert_eq!(named_skips(&rig), vec![gds_or_register.clone()], "{ctx}");
                }
                (1, true) => {
                    assert_eq!(words(&rig), [0; 4], "{ctx}: nothing written");
                    assert_eq!(named_skips(&rig), vec![("dma_data_src_sel_sas_unmodelled:1".to_string(), 1)], "{ctx}");
                }
                _ => unreachable!(),
            }
        }
    }
    // The register source the one rule carries out (src_sel 0, sas 1): `saic` 1 (no increment) fills the range with the register file's value, and one
    // dword needs no increment; `daic` 1 writes the one dword. The register is read from the file at this packet (9 after the SET_UCONFIG_REG).
    let run_reg = |bytes: u32, saic: bool, daic: bool| {
        let mut rig = Rig::new();
        let c6 = bytes | 1 << 26 | ((saic as u32) << 28) | ((daic as u32) << 29);
        rig.run(&cat(&[pkt(op::SET_UCONFIG_REG, &[0xC1, 9]), pkt(op::DMA_DATA, &[0, reg_addr, 0, lo(dst), hi(dst), c6])]));
        rig
    };
    for (bytes, saic, daic, want) in [
        (16u32, true, false, [9u32, 9, 9, 9]),
        (16, true, true, [9, 0, 0, 0]),
        (4, false, false, [9, 0, 0, 0]),
        (4, false, true, [9, 0, 0, 0]),
        (4, true, false, [9, 0, 0, 0]),
    ] {
        let rig = run_reg(bytes, saic, daic);
        let ctx = format!("register source bytes {bytes} saic {saic} daic {daic}");
        assert_eq!(words(&rig), want, "{ctx}");
        assert_eq!(named_skips(&rig), vec![gds_or_register.clone()], "{ctx}");
    }
    for (bytes, saic, daic) in [(16u32, false, false), (16, false, true), (8, false, false)] {
        let rig = run_reg(bytes, saic, daic);
        let ctx = format!("register source bytes {bytes} saic {saic} daic {daic}");
        assert_eq!(words(&rig), [0; 4], "{ctx}: refused");
        assert_eq!(named_skips(&rig), vec![("dma_data_src_register_increment_unmodelled".to_string(), 1)], "{ctx}");
    }
    for dst_sel in 0u32..4 {
        for das in [false, true] {
            let rig = run(0, dst_sel, false, das);
            let ctx = format!("dst_sel {dst_sel} das {das}");
            match (dst_sel, das) {
                (0, false) | (3, false) => {
                    assert_eq!(words(&rig), [0x11, 0x22, 0x33, 0x44], "{ctx}");
                    assert!(rig.reader.skips.is_empty(), "{ctx}");
                }
                (2, false) => {
                    assert_eq!(words(&rig), [0; 4], "{ctx}: dst_nowhere");
                    assert!(rig.reader.skips.is_empty(), "{ctx}");
                }
                _ => {
                    assert_eq!(words(&rig), [0; 4], "{ctx}: nothing written");
                    assert_eq!(named_skips(&rig), vec![("dma_data_dst_register_or_gds".to_string(), 1)], "{ctx}");
                }
            }
        }
    }
}
