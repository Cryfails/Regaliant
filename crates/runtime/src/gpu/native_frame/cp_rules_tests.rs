//! Tests of the command-stream refusals of part cp2: reserved bits of the register packets (`reg_index_unmodelled`), reserved low bits of the CP packets'
//! memory addresses (`<packet>_address_reserved_bits`) and the draw on a queue whose NUM_INSTANCES was never set (`CommandCtx::num_instances_set`).
//! No game, no GPU: a sparse memory and hand-built PM4 streams. Every field value of each form is run, with a case that must change nothing.

use super::effects::{LabelBook, SparseHost};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::regs::Space;
use super::regs::regdisp::{self, Disp};
use super::savefmt::RegSeed;
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::sync::Arc;

const BASE: u64 = 0x4_0000_0000;
const DATA: u64 = BASE + 0x8_0000;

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

/// The census lines the register disposition table (R13, `regs/regdisp.rs`) gives a write to each register of `offsets` in `space`, as the walk names them
/// (`<class>_0x<byte address>`, count 1, in name order): a register the table marks `Refused` is kept in the file and named; every other disposition
/// (`Applied`, `Gated`, `NoEffect`) names nothing. The packet rules of cp2 do not change this: a packet that writes a register is named by the table's rule.
fn census(space: Space, offsets: &[u32]) -> Vec<(String, u64)> {
    let mut named: Vec<(String, u64)> = offsets
        .iter()
        .filter_map(|&o| {
            let addr = regdisp::base(space) + 4 * o;
            regdisp::class_of_addr(addr).map(|class| (regdisp::name_of(class, addr).to_string(), 1))
        })
        .collect();
    named.sort();
    named
}

/// The first register of `space` the table applies and the first it refuses (a census name): so the cases below hold both kinds whatever offsets they list.
fn applied_and_refused(space: Space) -> (u32, u32) {
    let ranges = regdisp::ranges(space);
    let applied = ranges.iter().find(|r| matches!(r.disp, Disp::Applied(_)) && r.hi > r.lo).expect("the table applies some register").lo.into();
    let refused = ranges.iter().find(|r| matches!(r.disp, Disp::Refused(_)) && r.hi > r.lo).expect("the table refuses some register").lo.into();
    (applied, refused)
}

struct Rig {
    host: Arc<SparseHost>,
    reader: Reader,
}

impl Rig {
    fn new() -> Rig {
        let host = Arc::new(SparseHost::new());
        let reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        Rig { host, reader }
    }

    fn run(&mut self, words: &[u32]) {
        self.host.put(BASE, words);
        self.reader.run(BASE, words.len() as u32);
    }

    fn count(&self, name: &str) -> u64 {
        self.reader.skips.count(name)
    }

    /// The names the walk gave, each with its count.
    fn names(&self) -> Vec<(String, u64)> {
        let mut named = std::collections::BTreeMap::new();
        self.reader.skips.add_into(&mut named);
        named.into_iter().collect()
    }

    fn only(&self, name: &str) -> bool {
        self.names() == vec![(name.to_string(), 1)]
    }
}

/// SET_CONTEXT_REG and SET_UCONFIG_REG (PAL `PM4_ME_SET_CONTEXT_REG`, `PM4_ME_SET_UCONFIG_REG` ordinal2: reg_offset 15:0, reserved1 31:16):
/// every single bit of the reserved half, and the whole half, names `reg_index_unmodelled` with the field and writes nothing; every reg_offset with the
/// reserved half clear writes the register and names nothing. The context form's detail carries the form's tag (`pm4_min::CTX_RESERVED_DETAIL`, the
/// walk's rule of cp1refuse that `pm4_min_tests` pins); SET_CONTEXT_REG_INDEX is that rule's own (named whatever it holds, nothing written), tested below.
#[test]
fn cp2_register_packets_refuse_every_reserved_bit_and_write_nothing() {
    for (opcode, space, tag) in [(op::SET_CONTEXT_REG, Space::Ctx, 0x1_0000u32), (op::SET_UCONFIG_REG, Space::Uc, 0)] {
        for bit in 16..32 {
            let mut rig = Rig::new();
            rig.run(&pkt(opcode, &[0x30 | 1 << bit, 7]));
            assert_eq!(rig.reader.reg(space, 0x30), 0, "{opcode:#x} bit {bit}");
            assert!(rig.only(&format!("reg_index_unmodelled:{}", tag | (1u32 << (bit - 16)))), "{opcode:#x} bit {bit}: {:?}", rig.names());
        }
        let mut all = Rig::new();
        all.run(&pkt(opcode, &[0x30 | 0xFFFF_0000, 7]));
        assert_eq!(all.reader.reg(space, 0x30), 0);
        assert!(all.only(&format!("reg_index_unmodelled:{}", tag | 0xFFFF)));
        // Must change nothing: every offset the field holds writes its register (kept whatever the table says). The only name is the table's own census line
        // for a register it refuses (R13: `reg_unlisted_0x..`, `reg_not_command_state_0x..`), never `reg_index_unmodelled`; an applied register names nothing.
        let (applied, refused) = applied_and_refused(space);
        assert!(census(space, &[applied, applied + 1]).is_empty() && !census(space, &[refused]).is_empty(), "{space:?}: the cases hold both kinds");
        for offset in [0u32, 1, 0x30, 0x7F, 0xFF, applied, refused] {
            let mut ok = Rig::new();
            ok.run(&pkt(opcode, &[offset, 9, 10]));
            assert_eq!(ok.reader.reg(space, offset), 9, "{opcode:#x} offset {offset:#x}");
            assert_eq!(ok.reader.reg(space, offset + 1), 10);
            assert_eq!(ok.names(), census(space, &[offset, offset + 1]), "{opcode:#x} offset {offset:#x}");
        }
    }
}

/// SET_CONTEXT_REG_INDEX (PAL lists the opcode and gives it no packet layout): every packet is named `reg_index_unmodelled` with the form's tag
/// (`pm4_min::CTX_INDEX_FORM_DETAIL`) and the dword's high half, and writes nothing, whether the reserved half of its first dword is clear or set.
#[test]
fn cp2_set_context_reg_index_is_named_whatever_its_first_dword_holds_and_writes_nothing() {
    for bit in 16..32 {
        let mut rig = Rig::new();
        rig.run(&pkt(op::SET_CONTEXT_REG_INDEX, &[0x30 | 1 << bit, 7]));
        assert_eq!(rig.reader.reg(Space::Ctx, 0x30), 0, "bit {bit}");
        assert!(rig.only(&format!("reg_index_unmodelled:{}", 0x2_0000 | (1u32 << (bit - 16)))), "bit {bit}: {:?}", rig.names());
    }
    // The reserved half clear is named too (nothing is written).
    let mut clear = Rig::new();
    clear.run(&pkt(op::SET_CONTEXT_REG_INDEX, &[0x30, 7]));
    assert_eq!(clear.reader.reg(Space::Ctx, 0x30), 0);
    assert!(clear.only("reg_index_unmodelled:131072"));
}

fn write_data(dst: u32, a: u64) -> Vec<u32> {
    pkt(op::WRITE_DATA, &[dst << 8, lo(a), hi(a), 0xABCD])
}

/// WRITE_DATA to memory (dst_sel 1, 2, 5; PAL `PM4_ME_WRITE_DATA` ordinal3: reserved3 1:0 below dst_mem_addr_lo): bits 1:0 refuse and write nothing, an
/// address with only bit 2 or higher set writes. A register destination (dst_sel 0) does not name it.
#[test]
fn cp2_write_data_refuses_reserved_address_bits_for_every_memory_destination() {
    for dst in [1u32, 2, 5] {
        for low in 1..4u64 {
            let mut rig = Rig::new();
            rig.run(&write_data(dst, DATA + low));
            assert_eq!(rig.count("write_data_address_reserved_bits"), 1, "dst {dst} low {low}");
            assert!(rig.only("write_data_address_reserved_bits"));
            for off in 0..8 {
                assert_eq!(rig.host.get(DATA + 4 * off), 0, "dst {dst} low {low}: nothing written");
            }
        }
        for ok in [0u64, 4, 8, 0x1000] {
            let mut rig = Rig::new();
            rig.run(&write_data(dst, DATA + ok));
            assert_eq!(rig.host.get(DATA + ok), 0xABCD, "dst {dst} at +{ok:#x}");
            assert!(rig.reader.skips.is_empty(), "{:?}", rig.names());
        }
    }
    let mut reg = Rig::new();
    reg.run(&write_data(0, 0x3));
    assert_eq!(reg.count("write_data_address_reserved_bits"), 0);
}

fn copy_data(src: u32, dst: u32, wide: bool, s: u64, d: u64) -> Vec<u32> {
    pkt(op::COPY_DATA, &[src | dst << 8 | (wide as u32) << 16, lo(s), hi(s), lo(d), hi(d)])
}

/// COPY_DATA between memory (PAL `PM4_ME_COPY_DATA`: `src_32b_addr_lo` / `dst_32b_addr_lo` reserve bits 1:0, the 64b forms bits 2:0): for count_sel 32 and 64
/// bits, every low-bit pattern of the source and the destination refuses exactly when it meets a reserved bit, and a refused packet writes nothing.
#[test]
fn cp2_copy_data_refuses_reserved_address_bits_of_either_memory_word_by_width() {
    let (src, dst) = (DATA, DATA + 0x1000);
    for (wide, reserved) in [(false, 3u64), (true, 7)] {
        for sel in [(1u32, 1u32), (2, 2), (2, 5)] {
            for slow in 0..8u64 {
                for dlow in 0..8u64 {
                    let mut rig = Rig::new();
                    rig.host.put(src & !7, &[0x1111, 0x2222, 0x3333, 0x4444]);
                    rig.run(&copy_data(sel.0, sel.1, wide, src + slow, dst + dlow));
                    let refused = slow & reserved != 0 || dlow & reserved != 0;
                    let tag = format!("wide {wide} sel {sel:?} src+{slow} dst+{dlow}");
                    if refused {
                        assert!(rig.only("copy_data_address_reserved_bits"), "{tag}: {:?}", rig.names());
                        assert_eq!(rig.host.get(dst & !7), 0, "{tag}");
                        assert_eq!(rig.host.get((dst & !7) + 4), 0, "{tag}");
                    } else {
                        assert!(rig.reader.skips.is_empty(), "{tag}: {:?}", rig.names());
                        assert_eq!(rig.host.get(dst + dlow), rig.host.get(src + slow), "{tag}");
                        assert_ne!(rig.host.get(dst + dlow), 0, "{tag}");
                    }
                }
            }
        }
    }
    // Must change nothing: an immediate source (src_sel 5) is not an address, and a register destination is not a memory word.
    let mut imm = Rig::new();
    imm.run(&copy_data(5, 2, false, 0x1235, dst));
    assert_eq!(imm.host.get(dst), 0x1235);
    assert!(imm.reader.skips.is_empty());
}

fn release(a: u64, data_sel: u32, int_sel: u32, data: u64) -> Vec<u32> {
    pkt(op::RELEASE_MEM, &[0x28 | (5 << 8), data_sel << 29 | int_sel << 24, lo(a), hi(a), lo(data), hi(data), 9])
}

/// RELEASE_MEM (PAL `PM4_ME_RELEASE_MEM` ordinal4: address_lo_32b reserves bits 1:0, address_lo_64b bits 2:0): data_sel 1 refuses bits 1:0, data_sel 2 (64-bit
/// data) bits 2:0, data_sel 3 bits 1:0; a refused packet writes no word and still sends the interrupt it asks for; data_sel 0 writes nothing and names nothing.
#[test]
fn cp2_release_mem_refuses_reserved_address_bits_by_data_sel_and_still_sends_the_interrupt() {
    for (data_sel, reserved) in [(1u32, 3u64), (2, 7), (3, 3)] {
        for low in 0..8u64 {
            let mut rig = Rig::new();
            rig.run(&release(DATA + low, data_sel, 2, 0xCAFE));
            let tag = format!("data_sel {data_sel} low {low}");
            assert_eq!(rig.counts_eop(), 1, "{tag}: the interrupt is sent whatever the address");
            if low & reserved != 0 {
                assert_eq!(rig.count("release_mem_address_reserved_bits"), 1, "{tag}: {:?}", rig.names());
                // (Only the address name: the clock counter of data_sel 3 is named where a stamp is written, `gamestamp`, and none is.)
                assert_eq!(rig.names().len(), 1, "{tag}: {:?}", rig.names());
                for off in 0..4 {
                    assert_eq!(rig.host.get((DATA & !7) + 4 * off), 0, "{tag}: nothing written");
                }
            } else {
                assert_eq!(rig.count("release_mem_address_reserved_bits"), 0, "{tag}");
                if data_sel != 3 {
                    assert!(rig.reader.skips.is_empty(), "{tag}: {:?}", rig.names());
                    assert_eq!(rig.host.get(DATA + low), 0xCAFE, "{tag}");
                }
            }
        }
    }
    // Must change nothing: no data (data_sel 0) does not read the address word.
    let mut none = Rig::new();
    none.run(&release(DATA + 3, 0, 0, 0));
    assert!(none.reader.skips.is_empty());
    assert_eq!(none.host.get(DATA & !3), 0);
}

impl Rig {
    fn counts_eop(&self) -> u64 {
        self.reader.counts.eop_interrupts
    }
}

/// EVENT_WRITE with an address (PAL `PM4_ME_EVENT_WRITE` ordinal3: reserved1 2:0 below address_lo): for each event type that carries one (SAMPLE_PIPELINESTAT
/// index 2, a streamout statistics event index 3) every low-bit pattern is named when bits 2:0 are set; an event with no address form does not name it.
#[test]
fn cp2_event_write_refuses_reserved_address_bits_of_the_address_carrying_events() {
    for (event, index) in [(0x1Eu32, 2u32), (0x01, 3), (0x02, 3), (0x03, 3), (0x20, 3)] {
        for low in 0..8u64 {
            let mut rig = Rig::new();
            rig.run(&pkt(op::EVENT_WRITE, &[event | index << 8, lo(DATA + low), hi(DATA)]));
            let want = if low != 0 { 1 } else { 0 };
            let named: Vec<_> = rig.names().into_iter().filter(|(n, _)| n.starts_with("event_write_address_reserved_bits")).collect();
            assert_eq!(named.len(), want, "event {event:#x} low {low}: {:?}", rig.names());
            if want == 1 {
                assert_eq!(named[0], (format!("event_write_address_reserved_bits:{event:#04x}"), 1));
            }
        }
    }
    // Must change nothing: an event with no address form (index 0), and a packet without the address words.
    let mut plain = Rig::new();
    plain.run(&pkt(op::EVENT_WRITE, &[0x28 | 5 << 8, 7, 0]));
    plain.run(&pkt(op::EVENT_WRITE, &[0x1E | 2 << 8]));
    assert!(plain.names().iter().all(|(n, _)| !n.starts_with("event_write_address_reserved_bits")), "{:?}", plain.names());
}

/// WAIT_REG_MEM and WAIT_REG_MEM64 on memory (PAL `mem_poll_addr_lo`: reserved1 1:0, and 2:0 for the 64-bit packet): a reserved bit refuses and spends no
/// wait; an aligned address whose word meets the compare passes without a note; a register-space wait is not named.
#[test]
fn cp2_wait_reg_mem_refuses_reserved_poll_address_bits_by_width() {
    for (wide, reserved) in [(false, 3u64), (true, 7)] {
        for low in 0..8u64 {
            let mut rig = Rig::new();
            rig.host.put(DATA, &[5; 8]);
            let words = if wide {
                pkt(op::WAIT_REG_MEM64, &[(1 << 4) | 3, lo(DATA + low), hi(DATA), 5, 0, 0xFFFF_FFFF, 0, 10])
            } else {
                pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, lo(DATA + low), hi(DATA), 5, 0xFFFF_FFFF, 10])
            };
            rig.run(&words);
            let tag = format!("wide {wide} low {low}");
            if low & reserved != 0 {
                assert!(rig.only("wait_reg_mem_address_reserved_bits"), "{tag}: {:?}", rig.names());
                assert_eq!(rig.reader.counts.wait_ns, 0, "{tag}");
            } else {
                assert!(rig.reader.skips.is_empty(), "{tag}: {:?}", rig.names());
            }
        }
    }
    let mut reg = Rig::new();
    reg.run(&pkt(op::WAIT_REG_MEM, &[3, 1, 0, 5, 0xFFFF_FFFF, 10]));
    assert_eq!(reg.count("wait_reg_mem_address_reserved_bits"), 0);
}

/// Records the `num_instances_set` flag each draw reached its consumer with.
struct Flags(Arc<Mutex<Vec<bool>>>);

impl CommandHook for Flags {
    fn command(&mut self, c: &CommandCtx) {
        self.0.lock().push(c.num_instances_set);
    }
}

fn draw() -> Vec<u32> {
    pkt(op::DRAW_INDEX_AUTO, &[3, 2])
}

fn flags_of(prefix: Vec<Vec<u32>>, seeded: bool) -> Vec<bool> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut rig = Rig::new();
    if seeded {
        rig.reader.seed(&RegSeed { num_instances: 1, ..Default::default() });
    }
    rig.reader.hook = Some(Box::new(Flags(seen.clone())));
    let mut words: Vec<u32> = prefix.into_iter().flatten().collect();
    words.extend(draw());
    rig.run(&words);
    let v = seen.lock().clone();
    v
}

/// A draw reaches its consumer with `num_instances_set` false until NUM_INSTANCES is set by its packet or by SET_UCONFIG_REG_INDEX index 3 (with a value
/// dword), or a saved frame's seed carries it; SET_UCONFIG_REG_INDEX index 0 and 2, and an index-3 packet with no value, do not set it.
#[test]
fn cp2_a_draw_before_any_num_instances_is_flagged_unset() {
    assert_eq!(flags_of(vec![], false), vec![false]);
    assert_eq!(flags_of(vec![pkt(op::NUM_INSTANCES, &[1])], false), vec![true]);
    assert_eq!(flags_of(vec![pkt(op::NUM_INSTANCES, &[4])], false), vec![true]);
    assert_eq!(flags_of(vec![pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | 3 << 28, 2])], false), vec![true]);
    for index in [0u32, 2] {
        assert_eq!(flags_of(vec![pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | index << 28, 2])], false), vec![false], "index {index}");
    }
    assert_eq!(flags_of(vec![pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | 3 << 28])], false), vec![false]);
    // Must change nothing: a seeded queue is set, and so are later draws on a queue set once.
    assert_eq!(flags_of(vec![], true), vec![true]);
    assert_eq!(flags_of(vec![pkt(op::NUM_INSTANCES, &[1]), draw()], false), vec![true, true]);
}

/// SET_UCONFIG_REG_INDEX (PAL `PM4_PFP_SET_UCONFIG_REG_INDEX` ordinal2: reg_offset 15:0, reserved1 27:16, index 31:28): every single bit 16..27, and the whole
/// reserved range, names `reg_index_unmodelled` with the field (dword 1 bits 27:16) and writes nothing, for every index (a refused index 3 sets no NUM_INSTANCES).
#[test]
fn cp2_set_uconfig_reg_index_refuses_every_reserved_bit_and_writes_nothing() {
    for index in [0u32, 2, 3] {
        for bit in 16..28 {
            let mut rig = Rig::new();
            rig.run(&pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | 1 << bit | index << 28, 7]));
            assert_eq!(rig.reader.reg(Space::Uc, 0x30), 0, "index {index} bit {bit}");
            assert!(rig.only(&format!("reg_index_unmodelled:{}", 1u32 << (bit - 16))), "index {index} bit {bit}: {:?}", rig.names());
            assert_eq!(rig.reader.state().num_instances, 1, "index {index} bit {bit}");
        }
        let mut all = Rig::new();
        all.run(&pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | 0x0FFF_0000 | index << 28, 7]));
        assert_eq!(all.reader.reg(Space::Uc, 0x30), 0);
        assert!(all.only("reg_index_unmodelled:4095"));
    }
}

/// Must change nothing: with the reserved range clear, index 0 and 2 write the register, index 3 with a value dword writes it and sets NUM_INSTANCES, every
/// reg_offset the field holds writes its register, and every index above 3 (bits 31:28) is still named by its own value and writes nothing.
#[test]
fn cp2_set_uconfig_reg_index_with_clear_reserved_bits_behaves_as_before() {
    // (The only names a written register can have are the register table's census lines for a register it refuses, R13; see `census`.)
    let (applied, refused) = applied_and_refused(Space::Uc);
    assert!(census(Space::Uc, &[applied, applied + 1]).is_empty() && !census(Space::Uc, &[refused]).is_empty(), "the cases hold both kinds");
    for index in [0u32, 2, 3] {
        for offset in [0u32, 1, 0x30, 0x7F, 0xFF, applied, refused] {
            let mut ok = Rig::new();
            ok.run(&pkt(op::SET_UCONFIG_REG_INDEX, &[offset | index << 28, 9, 10]));
            assert_eq!(ok.reader.reg(Space::Uc, offset), 9, "index {index} offset {offset:#x}");
            assert_eq!(ok.reader.reg(Space::Uc, offset + 1), 10);
            assert_eq!(ok.names(), census(Space::Uc, &[offset, offset + 1]), "index {index} offset {offset:#x}");
        }
    }
    let mut three = Rig::new();
    three.run(&pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | 3 << 28, 5]));
    assert_eq!(three.reader.state().num_instances, 5);
    assert_eq!(flags_of(vec![pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | 3 << 28, 5])], false), vec![true]);
    // A refused index 3 (a reserved bit set) leaves a draw's NUM_INSTANCES unset.
    assert_eq!(flags_of(vec![pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | 1 << 16 | 3 << 28, 5])], false), vec![false]);
    for index in (1u32..16).filter(|i| !matches!(i, 2 | 3)) {
        let mut rig = Rig::new();
        rig.run(&pkt(op::SET_UCONFIG_REG_INDEX, &[0x30 | index << 28, 7]));
        assert_eq!(rig.reader.reg(Space::Uc, 0x30), 0, "index {index}");
        assert!(rig.only(&format!("reg_index_unmodelled:{index}")), "index {index}: {:?}", rig.names());
    }
}
