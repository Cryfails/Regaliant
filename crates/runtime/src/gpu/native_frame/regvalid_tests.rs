//! Tests of the register proof bits (`regvalid`): the proof of every write path, of the clear state and of the context stack, and the gates of
//! a draw and a dispatch. No game, no GPU: a sparse memory, hand-built PM4 streams.

use super::*;

fn draw(regs: &Regs, opcode: u32) -> Result<(), &'static str> {
    super::draw(regs, opcode).map(|_| ())
}

fn draw_in(t: &Table, regs: &Regs, opcode: u32) -> Result<(), &'static str> {
    geometry_proof(t, regs, opcode).map(|_| ())
}

fn reset_reliance_in(t: &Table, regs: &Regs, opcode: u32) -> Vec<&'static str> {
    let mut notes = Vec::new();
    note_reset_defaults(t, regs, &Gates::of_draw(regs, opcode), &mut notes);
    notes
}

fn queue_start_reliance(regs: &Regs, opcode: u32) -> Vec<&'static str> {
    let mut notes = Vec::new();
    super::draw(regs, opcode).unwrap().note_defaults(regs, &mut notes);
    notes.retain(|n| n.starts_with(REGISTER_QUEUE_START_DEFAULT));
    notes
}
use crate::gpu::native_frame::compute::{At, DispatchPacket, DispatchSink, Lookup, ProgramRegistry, Verdict};
use crate::gpu::native_frame::effects::{LabelBook, SparseHost};
use crate::gpu::native_frame::reader::Reader;
use crate::gpu::native_frame::savefmt::RegSeed;
use crate::gpu::native_frame::name;
use crate::gpu::native_frame::regs::{ContextState, REG_VGT_INDEX_TYPE};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use std::sync::Arc;

#[path = "regvalid_scan.rs"]
mod scan;

const BASE: u64 = 0x4_0000_0000;

fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
    v.extend_from_slice(payload);
    v
}

/// A packet that carries the predicate bit (header bit 0).
fn predicated(mut v: Vec<u32>) -> Vec<u32> {
    v[0] |= 1;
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

fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.iter().flatten().copied().collect()
}

struct Rig {
    host: Arc<SparseHost>,
    reader: Reader,
    next: u64,
}

impl Rig {
    /// A reader of a queue that has written no register.
    fn new() -> Rig {
        let host = Arc::new(SparseHost::new());
        let mut reader = Reader::new("gpu-test", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
        reader.regs = Regs::unwritten();
        Rig { host, reader, next: BASE }
    }

    fn place(&mut self, words: &[u32]) -> u64 {
        let at = self.next;
        self.host.put(at, words);
        self.next += (4 * words.len() as u64 + 0x1FFF) & !0xFFF;
        at
    }

    fn run(&mut self, words: &[u32]) {
        let at = self.place(words);
        self.reader.run(at, words.len() as u32);
    }

    fn bits(&self, space: Space) -> Vec<u32> {
        bits(&self.reader.regs, space)
    }
}

fn file_len(space: Space) -> u32 {
    match space {
        Space::Ctx => CTX_DWORDS as u32,
        Space::Sh => SH_DWORDS as u32,
        Space::Uc => UC_DWORDS as u32,
    }
}

/// The registers of `space` whose proof bit is set.
fn bits(r: &Regs, space: Space) -> Vec<u32> {
    (0..file_len(space)).filter(|&i| r.proven(space, i)).collect()
}

fn ctx_index(addr: u32) -> u32 {
    (addr - CTX_BASE) / 4
}

fn space_of(addr: u32) -> (Space, u32) {
    match addr {
        0x28000..=0x2FFFF => (Space::Ctx, (addr - CTX_BASE) / 4),
        0xB000..=0xBFFF => (Space::Sh, (addr - SH_BASE) / 4),
        _ => (Space::Uc, (addr - UC_BASE) / 4),
    }
}

/// A register file in which every register a draw or dispatch applies (every gate) is written with the value 0.
fn all_applied() -> Regs {
    let mut r = Regs::unwritten();
    for e in DRAW_CTX.iter().chain(DRAW_SH).chain(DRAW_UC).chain(CS_SH) {
        assert!(r.write_by_addr(e.addr, 0), "{:#x}", e.addr);
    }
    r
}

fn put(r: &mut Regs, addr: u32, v: u32) {
    let (s, i) = space_of(addr);
    assert!(r.set(s, i, v));
}

fn unprove(r: &mut Regs, addr: u32) {
    let (s, i) = space_of(addr);
    r.proof.unset(s, i);
}

/// The addresses of the registers that `gate` asks for.
fn gated(gate: Gate) -> Vec<u32> {
    let all: Vec<u32> = DRAW_CTX.iter().chain(DRAW_SH).chain(DRAW_UC).filter(|e| e.gate == gate).map(|e| e.addr).collect();
    assert!(!all.is_empty(), "{gate:?}");
    all
}

/// The first UCONFIG register every draw applies (the one a fresh file's draw is refused by).
fn first_uc() -> &'static str {
    DRAW_UC.iter().find(|e| e.gate == Gate::Always).unwrap().name
}

/// `all_applied` with every condition of a draw open: the pixel stage on, polygon mode on (lines and points), every colour slot, a depth plane,
/// depth bounds, the viewport scissor, and 32 user words and 32 interpolants. (An indexed draw opcode opens the last one.)
fn all_open() -> Regs {
    let mut r = all_applied();
    put(&mut r, 0xB020, 0x1234);
    put(&mut r, 0xB22C, (0x1F << 1) | (1 << 27));
    put(&mut r, 0xB02C, (0x1F << 1) | (1 << 27));
    put(&mut r, 0x28814, 1 << 3);
    put(&mut r, 0x28238, !0);
    put(&mut r, 0x2823C, !0);
    put(&mut r, 0x28714, 0x1111_1111);
    put(&mut r, 0x28040, 1);
    put(&mut r, 0x28800, 1 << 3);
    put(&mut r, 0x28A48, 2);
    put(&mut r, 0x286D8, 32);
    put(&mut r, 0xB84C, 31 << 1);
    put(&mut r, 0x30908, 6);
    put(&mut r, 0x28A94, 1);
    put(&mut r, 0x28BE0, 4);
    r
}

#[test]
fn cp3resid_indexed_geometry_requires_both_vgt_words() {
    for opcode in [op::DRAW_INDEX_2, op::DRAW_INDEX_OFFSET_2, op::DRAW_INDEX_INDIRECT, op::DRAW_INDEX_INDIRECT_MULTI] {
        for (addr, reason) in [
            (0x28408, "register_unwritten:VGT_INDX_OFFSET"),
            (0x28a94, "register_unwritten:VGT_MULTI_PRIM_IB_RESET_EN"),
        ] {
            let mut r = all_applied();
            for stale in [0, 2] {
                put(&mut r, addr, stale);
                unprove(&mut r, addr);
                assert_eq!(draw(&r, opcode), Err(reason));
                assert_eq!(draw(&r, AUTO), Ok(()));
                assert_eq!(draw(&r, op::DRAW_INDIRECT), Ok(()));
            }
            put(&mut r, addr, 0);
            assert_eq!(draw(&r, opcode), Ok(()));
        }
    }
}

const INDEXED: u32 = op::DRAW_INDEX_2;
const AUTO: u32 = op::DRAW_INDEX_AUTO;

// ---------------------------------------------------------------------------------------------
// The gates
// ---------------------------------------------------------------------------------------------

/// A fresh register file refuses a draw by the first applied register's name (the primitive type, which the conditions read) and a dispatch by
/// the first of the compute registers; a file in which every applied register is written refuses neither; and each applied register of
/// every table, unwritten alone, refuses the draw or dispatch by its own name when its condition holds.
#[test]
fn a_fresh_file_refuses_by_name_and_each_applied_register_refuses_by_its_own_name() {
    let fresh = Regs::unwritten();
    assert_eq!(draw(&fresh, AUTO), Err(first_uc()));
    assert_eq!(dispatch(&fresh), Err("register_unwritten:COMPUTE_START_X"));
    let w = all_applied();
    assert_eq!(draw(&w, AUTO), Ok(()));
    assert_eq!(draw(&w, INDEXED), Ok(()));
    assert_eq!(dispatch(&w), Ok(()));
    // Every applied register of a draw, with every condition open.
    let open = all_open();
    assert_eq!(draw(&open, INDEXED), Ok(()));
    let mut seen = 0;
    for e in DRAW_CTX.iter().chain(DRAW_SH).chain(DRAW_UC) {
        let mut r = open.clone();
        unprove(&mut r, e.addr);
        assert_eq!(draw(&r, INDEXED), Err(e.name), "{:#x} {}", e.addr, e.name);
        seen += 1;
    }
    assert_eq!(seen, DRAW_CTX.len() + DRAW_SH.len() + DRAW_UC.len());
    // Every applied register of a dispatch.
    assert_eq!(dispatch(&open), Ok(()));
    for e in CS_SH {
        let mut r = open.clone();
        unprove(&mut r, e.addr);
        assert_eq!(dispatch(&r), Err(e.name), "{:#x} {}", e.addr, e.name);
    }
    // The order of the names of a file with more than one register unwritten: UCONFIG first, then SH, then context.
    let sh = DRAW_SH.iter().find(|e| e.gate == Gate::Always).unwrap();
    let cx = DRAW_CTX.iter().find(|e| e.gate == Gate::Always).unwrap();
    let mut r = open.clone();
    unprove(&mut r, cx.addr);
    assert_eq!(draw(&r, INDEXED), Err(cx.name));
    unprove(&mut r, sh.addr);
    assert_eq!(draw(&r, INDEXED), Err(sh.name));
    let uc = DRAW_UC.iter().find(|e| e.gate == Gate::Always).unwrap();
    unprove(&mut r, uc.addr);
    assert_eq!(draw(&r, INDEXED), Err(uc.name));
}

/// Must change nothing: a register whose condition does not hold is not asked for, whatever its bit, and a file with every applied register
/// written draws as before whatever the values (the values are never read by the gate beyond the conditions).
#[test]
fn a_register_whose_condition_does_not_hold_is_not_asked_for() {
    let closed = all_applied();
    for e in DRAW_CTX.iter().chain(DRAW_SH).chain(DRAW_UC) {
        if e.gate == Gate::Always {
            continue;
        }
        let mut r = closed.clone();
        unprove(&mut r, e.addr);
        // (The indexed form is the one condition that an opcode opens: a non-indexed draw does not ask for the index type.)
        assert_eq!(draw(&r, AUTO), Ok(()), "{:#x} {} {:?}", e.addr, e.name, e.gate);
    }
    // The same file with other values and every bit set is a draw too.
    let mut v = Regs::unwritten();
    v.prove_all();
    v.ctx.fill(0xDEAD_BEEF);
    v.sh.fill(0xDEAD_BEEF);
    v.uc.fill(0x3F);
    for opcode in [AUTO, INDEXED, op::DRAW_INDIRECT, op::DRAW_INDEX_INDIRECT_MULTI, op::DRAW_INDEX_MULTI_AUTO] {
        assert_eq!(draw(&v, opcode), Ok(()));
    }
    assert_eq!(dispatch(&v), Ok(()));
    // The test builds' `Regs::new` is proven (so the many tests that build a partial state by hand still draw); the shipping `Regs::new`
    // is `fresh`.
    assert_eq!(draw(&Regs::new(), AUTO), Ok(()));
}

/// The user-data count gates of the vertex stage, the pixel stage and the compute stage: for every count 0 to 31 (and the MSB form that makes 32
/// and the values above it) the register at count - 1 refuses and the register at count does not.
#[test]
fn the_user_data_counts_gate_exactly_their_registers() {
    // Draw: GS user data and PS user data.
    for (rsrc2, user0, ps) in [(0xB22C, 0xB230, false), (0xB02C, 0xB030, true)] {
        for field in 0..=0x3Fu32 {
            // The count is bits 5:1 and the MSB bit 27 (as a sixth bit), at most 32; the other bits of the word do not matter.
            let (low, msb) = (field & 0x1F, field >> 5);
            let word = (low << 1) | (msb << 27) | 0x0040_0000;
            let count = (low | (msb << 5)).min(32);
            let mut base = all_applied();
            put(&mut base, 0xB020, 0x40);
            put(&mut base, rsrc2, word);
            assert_eq!(draw(&base, AUTO), Ok(()));
            for i in 0..32u32 {
                let mut r = base.clone();
                unprove(&mut r, user0 + 4 * i);
                let want = if i < count { Err(if ps { ps_name(i) } else { gs_name(i) }) } else { Ok(()) };
                assert_eq!(draw(&r, AUTO), want, "ps {ps} field {field} register {i}");
            }
        }
    }
    // A pixel stage that does not run asks for none of its words (its program address is 0).
    let mut off = all_applied();
    put(&mut off, 0xB02C, 31 << 1);
    unprove(&mut off, 0xB030);
    unprove(&mut off, 0xB02C);
    assert_eq!(draw(&off, AUTO), Ok(()));
    // Dispatch: COMPUTE_USER_DATA, bits 5:1 of COMPUTE_PGM_RSRC2.
    for count in 0..=31u32 {
        let mut base = all_applied();
        put(&mut base, 0xB84C, (count << 1) | 0xFFFF_FFC0);
        for i in 0..31u32 {
            let mut r = base.clone();
            unprove(&mut r, 0xB900 + 4 * i);
            let want = if i < count { Err(cs_user_name(i)) } else { Ok(()) };
            assert_eq!(dispatch(&r), want, "count {count} register {i}");
        }
    }
}

fn gs_name(i: u32) -> &'static str {
    DRAW_SH.iter().find(|e| e.gate == Gate::GsUser(i as u8)).unwrap().name
}

fn ps_name(i: u32) -> &'static str {
    DRAW_SH.iter().find(|e| e.gate == Gate::PsUser(i as u8)).unwrap().name
}

fn cs_user_name(i: u32) -> &'static str {
    CS_SH.iter().find(|e| e.gate == Gate::CsUser(i as u8)).unwrap().name
}

/// The interpolant words: SPI_PS_INPUT_CNTL_i for i below SPI_PS_IN_CONTROL.NUM_INTERP (bits 5:0, at most 32), when the pixel stage runs.
#[test]
fn the_interpolant_count_gates_exactly_its_registers() {
    for n in 0..=63u32 {
        let mut base = all_applied();
        put(&mut base, 0xB020, 0x40);
        put(&mut base, 0x286D8, n);
        assert_eq!(draw(&base, AUTO), Ok(()));
        let count = n.min(32);
        for i in 0..32u32 {
            let mut r = base.clone();
            unprove(&mut r, 0x28644 + 4 * i);
            let want = if i < count { Err(DRAW_CTX.iter().find(|e| e.gate == Gate::PsIn(i as u8)).unwrap().name) } else { Ok(()) };
            assert_eq!(draw(&r, AUTO), want, "count {n} register {i}");
        }
    }
}

/// The line and point registers are asked for only by a line or point draw, for every VGT_PRIMITIVE_TYPE value and every polygon mode;
/// the index type only by an indexed opcode (every draw opcode); the depth, colour-slot and viewport-scissor registers by their conditions.
#[test]
fn the_conditions_of_the_line_point_index_depth_colour_and_scissor_registers() {
    let (line_regs, point_regs) = (gated(Gate::Lines), gated(Gate::Points));
    for poly in 0..4u32 {
        for prim in 0..64u32 {
            let mut base = all_applied();
            put(&mut base, 0x30908, prim);
            put(&mut base, 0x28814, poly << 3);
            let lines = matches!(prim, 2 | 3) || poly != 0;
            let points = prim == 1 || poly != 0;
            let mut r = base.clone();
            line_regs.iter().for_each(|&a| unprove(&mut r, a));
            assert_eq!(draw(&r, AUTO).is_err(), lines, "lines prim {prim} poly {poly}");
            let mut r = base.clone();
            point_regs.iter().for_each(|&a| unprove(&mut r, a));
            assert_eq!(draw(&r, AUTO).is_err(), points, "points prim {prim} poly {poly}");
        }
    }
    let index_regs = gated(Gate::Indexed);
    for opcode in 0..=0xFFu32 {
        let mut r = all_applied();
        index_regs.iter().for_each(|&a| unprove(&mut r, a));
        let indexed = matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI);
        assert_eq!(draw(&r, opcode).is_err(), indexed, "opcode {opcode:#x}");
    }
    // The colour slots: slot i is asked for by its nibble of CB_TARGET_MASK & CB_SHADER_MASK and of SPI_SHADER_COL_FORMAT.
    for i in 0..8u8 {
        let slot_regs = gated(Gate::Slot(i));
        for (mask, col, asks) in [(0xF, 0x1, true), (0x1, 0xF, true), (0xF, 0x0, false), (0x0, 0xF, false)] {
            let mut r = all_applied();
            put(&mut r, 0x28238, !0);
            put(&mut r, 0x2823C, mask << (4 * i));
            put(&mut r, 0x28714, col << (4 * i));
            slot_regs.iter().for_each(|&a| unprove(&mut r, a));
            assert_eq!(draw(&r, AUTO).is_err(), asks, "slot {i} mask {mask:#x} col {col:#x}");
        }
    }
    // Depth: a bound plane asks for the depth surface's registers, the bounds enable for the bounds, the vport bit for the viewport scissor.
    let depth_regs = gated(Gate::DepthBound);
    for (z, s, asks) in [(0, 0, false), (1, 0, true), (3, 0, true), (0, 1, true)] {
        let mut r = all_applied();
        put(&mut r, 0x28040, z);
        put(&mut r, 0x28044, s);
        depth_regs.iter().for_each(|&a| unprove(&mut r, a));
        assert_eq!(draw(&r, AUTO).is_err(), asks, "z {z} s {s}");
    }
    let bounds_regs = gated(Gate::DepthBoundsEn);
    for (dctl, asks) in [(0, false), (1 << 3, true), ((1 << 3) - 1, false)] {
        let mut r = all_applied();
        put(&mut r, 0x28800, dctl);
        bounds_regs.iter().for_each(|&a| unprove(&mut r, a));
        assert_eq!(draw(&r, AUTO).is_err(), asks, "dctl {dctl:#x}");
    }
    let vport_regs = gated(Gate::VportScissor);
    for (mode, asks) in [(0, false), (2, true), (1, false), (3, true)] {
        let mut r = all_applied();
        put(&mut r, 0x28A48, mode);
        vport_regs.iter().for_each(|&a| unprove(&mut r, a));
        assert_eq!(draw(&r, AUTO).is_err(), asks, "mode {mode}");
    }
    let color_regs = gated(Gate::ColorAny);
    for (mask, col, asks) in [(0, 0, false), (0xF, 0, false), (0, 0xF, false), (0x10, 0x10, true), (0xF, 0xF, true)] {
        let mut r = all_applied();
        put(&mut r, 0x28238, !0);
        put(&mut r, 0x2823C, mask);
        put(&mut r, 0x28714, col);
        color_regs.iter().for_each(|&a| unprove(&mut r, a));
        assert_eq!(draw(&r, AUTO).is_err(), asks, "mask {mask:#x} col {col:#x}");
    }
}

// ---------------------------------------------------------------------------------------------
// The tables
// ---------------------------------------------------------------------------------------------

/// Mesa `Gfx103ContextShadowRange` (`ac_shadowed_regs.c`): (first register, last register) of its 14 ranges, byte addresses.
const SHADOW: [(u32, u32); 14] = [
    (0x28000, 0x28084),
    (0x281E8, 0x2835C),
    (0x2840C, 0x28618),
    (0x28644, 0x28714),
    (0x28750, 0x2879C),
    (0x287D4, 0x287E0),
    (0x287FC, 0x28848),
    (0x28A00, 0x28A0C),
    (0x28A18, 0x28A1C),
    (0x28A40, 0x28A6C),
    (0x28A84, 0x28A84),
    (0x28A8C, 0x28A8C),
    (0x28A98, 0x28B98),
    (0x28BD4, 0x28EFC),
];

fn in_shadow(a: u32) -> bool {
    SHADOW.iter().any(|&(lo, hi)| a >= lo && a <= hi)
}

#[test]
fn the_tables_hold_the_sources_counts_and_are_consistent() {
    // CLEAR_STATE: the 645 registers of the 14 ranges, 81 of them nonzero (Mesa `gfx103_emulate_clear_state`).
    assert_eq!(CLEAR_103.len(), 645);
    let shadow: Vec<u32> = (0..CTX_DWORDS as u32).filter(|&i| in_shadow(CTX_BASE + 4 * i)).collect();
    assert_eq!(shadow.len(), 645);
    assert_eq!(CLEAR_103.iter().map(|e| e.0 as u32).collect::<Vec<_>>(), shadow);
    assert_eq!(CLEAR_103.iter().filter(|e| e.1 != 0).count(), 81);
    // Spot values: PA_SC_SCREEN_SCISSOR_BR 0x40004000, CB_COLOR_CONTROL (0x28808) and CB_TARGET_MASK (0x28238) as Mesa has them.
    let value = |a: u32| CLEAR_103.iter().find(|e| e.0 as u32 == ctx_index(a)).unwrap().1;
    assert_eq!(value(0x28034), 0x4000_4000);
    // The device's register (PA_SC_TILE_STEERING_OVERRIDE) is in the table and its bit is not proven by a clear.
    assert!(CLEAR_103.iter().any(|e| e.0 as u32 == ctx_index(0x2835C)));
    let mut r = Regs::unwritten();
    r.clear_context();
    let mut want = shadow.clone();
    want.retain(|&i| i != ctx_index(0x2835C));
    // CLEAR_STATE proves those 644 and the registers only the console defaults name (`clear_state_takes_console_values_first...`).
    let proven = bits(&r, Space::Ctx);
    assert!(want.iter().all(|i| proven.contains(i)));
    assert!(proven.len() > want.len());
    // Applied tables are sorted and identify each context register backed by a documented clear or reset source.
    for (list, space) in [(DRAW_CTX, Space::Ctx), (DRAW_SH, Space::Sh), (DRAW_UC, Space::Uc), (CS_SH, Space::Sh)] {
        assert!(list.windows(2).all(|w| w[0].addr < w[1].addr));
        assert!(list.iter().all(|e| e.name.starts_with("register_unwritten:") && e.name.len() > 19));
        assert!(list.iter().all(|e| index_of(space, e.addr) < file_len(space) && e.addr % 4 == 0));
        if space == Space::Ctx {
            let mut reset_only = Vec::new();
            for e in list.iter().filter(|e| !in_shadow(e.addr)) {
                let i = ctx_index(e.addr);
                assert!(r.proof.reset_test(i), "{:#x} {}", e.addr, e.name);
                reset_only.push(e.addr);
            }
            assert_eq!(reset_only, [0x28400, 0x28404, 0x28408, 0x28a14, 0x28a94]);
        }
    }
    let mut names: Vec<&str> = DRAW_CTX.iter().chain(DRAW_SH).chain(DRAW_UC).map(|e| e.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), DRAW_CTX.len() + DRAW_SH.len() + DRAW_UC.len());
    // The counted families are consecutive registers from element 0, with every element present (the run test reads them as one).
    let t = draw_table();
    for (list, space, run, make) in [
        (DRAW_CTX, Space::Ctx, t.ps_in, Gate::PsIn as fn(u8) -> Gate),
        (DRAW_SH, Space::Sh, t.gs_user, Gate::GsUser as fn(u8) -> Gate),
        (DRAW_SH, Space::Sh, t.ps_user, Gate::PsUser as fn(u8) -> Gate),
    ] {
        for i in 0..32u8 {
            let e = list.iter().find(|e| e.gate == make(i)).unwrap();
            assert_eq!(index_of(space, e.addr), run.first + i as u32);
        }
    }
    for i in 0..31u8 {
        let e = CS_SH.iter().find(|e| e.gate == Gate::CsUser(i)).unwrap();
        assert_eq!(index_of(Space::Sh, e.addr), cs_table().cs_user.first + i as u32);
    }
}

#[test]
fn cp3resid_issue_input_tables_match_their_register_proof_conditions() {
    use super::super::super::{compute, drawstate, targets};
    let has = |list: &[Ent], addr: u32, gate: Gate| {
        assert!(list.iter().any(|e| (e.addr, e.gate) == (addr, gate)), "{addr:#x} {gate:?}");
    };
    for f in drawstate::FIELDS.iter().filter(|f| matches!(f.kind, drawstate::Kind::Is(_) | drawstate::Kind::Mode)) {
        let gate = match f.when {
            drawstate::Need::Always => Gate::Always,
            drawstate::Need::Lines => Gate::Lines,
            drawstate::Need::Points => Gate::Points,
        };
        for i in 0..f.count {
            has(DRAW_CTX, f.addr + i * f.stride, gate);
        }
    }
    for f in compute::FIELDS.iter().filter(|f| !matches!(f.rule,
        compute::FieldRule::WaveOnly | compute::FieldRule::NoEffect | compute::FieldRule::Open)) {
        has(CS_SH, f.address(), Gate::Always);
    }
    for f in targets::FIELDS.iter().filter(|f| matches!(f.disp, targets::Disp::Applied(_) | targets::Disp::Refused(_))) {
        for n in 0..f.count {
            let addr = f.addr + n * f.stride;
            assert!(DRAW_CTX.iter().any(|e| e.addr == addr), "{} {addr:#x}", f.name);
        }
    }
    // The fully expanded target view and slot inputs are required even when the graphics masks and shader are off.
    let mut r = all_applied();
    put(&mut r, targets::CB_COLOR_CONTROL, targets::CB_MODE_RESOLVE << 4);
    for addr in targets::resolve_inputs().filter(|a| *a != targets::CB_COLOR_CONTROL) {
        let e = DRAW_CTX.iter().find(|e| e.addr == addr).unwrap();
        let mut missing = r.clone();
        unprove(&mut missing, addr);
        assert_eq!(draw(&missing, INDEXED), Err(e.name));
    }
    for slot in 0..8 {
        let info = super::super::super::images::color_info_addr(slot);
        let views = super::super::super::images::color_view_inputs(slot);
        for addr in views {
            let mut missing = r.clone();
            unprove(&mut missing, addr);
            assert_eq!(draw(&missing, INDEXED), Ok(()), "inactive view {addr:#x}");
            put(&mut missing, info, 10 << 2);
            let e = DRAW_CTX.iter().find(|e| e.addr == addr).unwrap();
            assert_eq!(draw(&missing, INDEXED), Err(e.name), "active view {addr:#x}");
        }
    }
    for addr in [0x28408, 0x28a94, 0xB020, 0x30908] {
        unprove(&mut r, addr);
    }
    assert!(super::draw(&r, INDEXED).unwrap().is_resolve());
}

#[test]
fn cp3resid_msaa_proves_only_the_active_location_and_centroid_words() {
    use super::super::super::msaa;
    for log2 in 0..=7 {
        let mut r = all_applied();
        put(&mut r, 0x28be0, log2);
        for (addr, active) in [0x28bd4, 0x28bd8].map(|a| (a, (1..=4).contains(&log2))).into_iter()
            .chain(msaa::LOCATION_BASES.into_iter().flat_map(|base| (0..4).map(move |word| {
                (base + 4 * word, (1..=4).contains(&log2) && word < (1u32 << log2).div_ceil(4))
            })))
        {
            let mut missing = r.clone();
            unprove(&mut missing, addr);
            let e = DRAW_CTX.iter().find(|e| e.addr == addr).unwrap();
            assert_eq!(draw(&missing, AUTO), if active { Err(e.name) } else { Ok(()) }, "log2 {log2}, {addr:#x}");
        }
        assert_eq!(draw(&r, AUTO), Ok(()));
    }
}

/// SET continues to prove only the range it actually wrote.
#[test]
fn a_set_register_run_sets_exactly_the_bits_of_its_registers() {
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::SET_CONTEXT_REG, &[0x10, 1, 2, 3]), pkt(op::SET_CONTEXT_REG_INDEX, &[0x200, 9])]));
    // SET_CONTEXT_REG_INDEX has no packet layout in any source: it is named (`reg_index_unmodelled`) and writes nothing (`pm4_min`).
    assert_eq!(rig.bits(Space::Ctx), [0x10, 0x11, 0x12]);
    assert_eq!(rig.reader.reg(Space::Ctx, 0x11), 2);
    rig.run(&pkt(op::SET_SH_REG, &[0x20C, 5, 6]));
    assert_eq!(rig.bits(Space::Sh), [0x20C, 0x20D]);
    rig.run(&cat(&[
        pkt(op::SET_UCONFIG_REG, &[0x242, 4]),
        // PAL `PFP_SET_UCONFIG_REG_INDEX_index_enum`: 0 default, 2 index_type, 3 num_instances.
        pkt(op::SET_UCONFIG_REG_INDEX, &[0x300, 1]),
        pkt(op::SET_UCONFIG_REG_INDEX, &[(2 << 28) | 0x243, 2]),
        pkt(op::SET_UCONFIG_REG_INDEX, &[(3 << 28) | 0x234, 3]),
    ]));
    assert_eq!(rig.bits(Space::Uc), [0x234, 0x242, 0x243, 0x300]);
    // The INDEX_TYPE packet writes VGT_INDEX_TYPE.
    let mut rig = Rig::new();
    rig.run(&pkt(op::INDEX_TYPE, &[2]));
    assert_eq!(rig.bits(Space::Uc), [REG_VGT_INDEX_TYPE]);
    assert!(rig.bits(Space::Ctx).is_empty() && rig.bits(Space::Sh).is_empty());
    // A run past the end of the file sets only the registers inside it (the others are named, not written).
    let mut rig = Rig::new();
    rig.run(&pkt(op::SET_SH_REG, &[SH_DWORDS as u32 - 2, 1, 2, 3, 4]));
    assert_eq!(rig.bits(Space::Sh), [SH_DWORDS as u32 - 2, SH_DWORDS as u32 - 1]);
    assert_eq!(rig.reader.skips.count(name::REG_BEYOND_FILE), 1);
}

#[test]
fn a_load_pair_table_sets_exactly_the_bits_of_its_offsets() {
    for (opcode, space) in [(op::LOAD_CONTEXT_REG_INDEX, Space::Ctx), (op::LOAD_SH_REG_INDEX, Space::Sh), (op::LOAD_UCONFIG_REG, Space::Uc)] {
        let mut rig = Rig::new();
        let end = file_len(space);
        // Offsets use the low 16 bits; a pair past the file is dropped.
        let table = rig.place(&[0x30, 111, 0x12_0031, 222, end + 5, 333, 0x7, 444]);
        rig.run(&pkt(opcode, &[lo(table), hi(table), 4]));
        assert_eq!(rig.bits(space), [0x7, 0x30, 0x31], "{space:?}");
        assert_eq!(rig.reader.reg(space, 0x31), 222);
    }
    // The same pass over a table the host views (`Regs::apply_pairs`), and the same pass when the packet is predicated (the values go in, the
    // bits do not).
    let mut r = Regs::unwritten();
    let words = [0x30u32, 111, 0x31, 222, 0xFFFF_FFFF, 5];
    r.apply_pairs(Space::Ctx, 3, |k| words[k]);
    assert_eq!((r.get(Space::Ctx, 0x30), r.get(Space::Ctx, 0x31)), (111, 222));
    assert_eq!(bits(&r, Space::Ctx), [0x30, 0x31]);
    r.unproven_writes = true;
    r.apply_pairs(Space::Ctx, 1, |k| words[k]);
    assert_eq!(bits(&r, Space::Ctx), [0x31]);
}

#[test]
fn a_load_the_walk_does_not_carry_out_clears_the_bits_of_its_file() {
    for (opcode, space) in [(op::LOAD_CONTEXT_REG_INDEX, Space::Ctx), (op::LOAD_SH_REG_INDEX, Space::Sh), (op::LOAD_UCONFIG_REG, Space::Uc)] {
        // A table in memory the host cannot read: the stream is below the mapped end, the table is not.
        let mut rig = Rig::new();
        let table_at = BASE + 0x10_0000;
        let stream = pkt(opcode, &[lo(table_at), hi(table_at), 2]);
        rig.host.put(BASE, &stream);
        rig.host.put(table_at, &[1, 2, 3, 4]);
        rig.host.set_limits(u64::MAX, table_at);
        rig.reader.regs.set(space, 4, 1);
        rig.reader.run(BASE, stream.len() as u32);
        assert!(rig.bits(space).is_empty(), "{space:?}");
        assert_eq!(rig.reader.skips.count(name::LOAD_PAIRS_UNREADABLE), 1);
        // Another payload layout, and an index in the address word (PAL's `index` bits): the registers it loads are not known.
        let table = lo(BASE + 0x1000);
        for payload in [vec![1u32, 2, 3, 4], vec![1, 2], vec![table | 1, 4, 1], vec![table | 2, 4, 1], vec![table | 3, 4, 1]] {
            let mut rig = Rig::new();
            rig.reader.regs.set(space, 4, 1);
            rig.run(&pkt(opcode, &payload));
            assert!(rig.bits(space).is_empty(), "{space:?} {payload:?}");
        }
    }
    // The other two files keep their bits.
    let mut rig = Rig::new();
    rig.reader.regs.set(Space::Sh, 4, 1);
    rig.reader.regs.set(Space::Uc, 5, 1);
    rig.run(&pkt(op::LOAD_CONTEXT_REG_INDEX, &[1, 2, 3, 4]));
    assert_eq!((rig.bits(Space::Sh), rig.bits(Space::Uc)), (vec![4], vec![5]));
}

/// The values of register `index` of the console defaults' file `space` (every def that names it; `table` 0 and 3 are the context file, 1 SH,
/// 2 UCONFIG), read straight from the tables: the model the reset tests check against.
fn console_values(space: Space, index: u32) -> Vec<u32> {
    use crate::hle::libs::agc_defaults::{INTERNAL, PUBLIC};
    let mut out = Vec::new();
    for def in PUBLIC.iter().chain(INTERNAL) {
        let here = match (def.table(), space) {
            (0 | 3, Space::Ctx) | (1, Space::Sh) | (2, Space::Uc) => true,
            _ => false,
        };
        if here {
            out.extend(def.regs.iter().filter(|r| r.0 == index).map(|r| r.1));
        }
    }
    out
}

/// A context register no source names (the console, Mesa's clear state and AMD's reset table all lack it): a clear leaves it 0 and unproven.
fn no_source_register() -> u32 {
    (0..CTX_DWORDS as u32)
        .find(|&i| console_values(Space::Ctx, i).is_empty() && !CLEAR_103.iter().any(|e| e.0 as u32 == i) && !RESET_CTX.iter().any(|e| e.0 as u32 == i))
        .unwrap()
}

/// What CLEAR_STATE leaves of context register `i` by the rule: the console's value when the defs agree on one, else Mesa's (but the device's
/// register, PA_SC_TILE_STEERING_OVERRIDE), else AMD's reset value (`RESET_CTX`), else 0 unproven. (value, proven)
fn expected_clear(i: u32) -> (u32, bool) {
    let c = console_values(Space::Ctx, i);
    if let Some(&v) = c.first() {
        if c.iter().all(|&x| x == v) {
            return (v, true);
        }
    }
    if i != ctx_index(0x2835C) && let Some(e) = CLEAR_103.iter().find(|e| e.0 as u32 == i) {
        return (e.1, true);
    }
    match RESET_CTX.iter().find(|e| e.0 as u32 == i) {
        Some(e) => (e.1, true),
        None => (0, false),
    }
}

/// The four forms of CLEAR_STATE: every context register the console defaults name holds that value and is proven (CB_TARGET_MASK and
/// PA_CL_VPORT_XSCALE_0 are two where Mesa says otherwise); the rest of Mesa's clear state holds Mesa's value and is proven; every register
/// neither names but AMD's reset table does holds AMD's reset value and is proven by it; every other register is 0 and unproven; the SH and
/// UCONFIG files are untouched. Every one of the 8,192 context registers is checked.
#[test]
fn clear_state_takes_console_values_first_then_mesas_and_proves_both() {
    for clear in [pkt(op::CLEAR_STATE, &[0]), private(pop::CONTEXT_STATE, &[0]), private(pop::CONTEXT_STATE, &[3]), pkt(op::CLEAR_STATE, &[3])] {
        let mut rig = Rig::new();
        rig.reader.regs.set(Space::Sh, 0x20C, 7);
        rig.reader.regs.set(Space::Uc, 0x242, 4);
        // A context register outside both tables is written, then the clear takes its value and its proof.
        rig.reader.regs.set(Space::Ctx, ctx_index(0x28A94), 1);
        rig.run(&clear);
        for i in 0..CTX_DWORDS as u32 {
            let (v, p) = expected_clear(i);
            assert_eq!((rig.reader.reg(Space::Ctx, i), rig.reader.regs.proven(Space::Ctx, i)), (v, p), "{i:#x}");
        }
        // The SH and UCONFIG files are untouched by it.
        assert_eq!((rig.bits(Space::Sh), rig.bits(Space::Uc)), (vec![0x20C], vec![0x242]));
        assert_eq!((rig.reader.reg(Space::Sh, 0x20C), rig.reader.reg(Space::Uc, 0x242)), (7, 4));
    }
    // The named cases. CB_TARGET_MASK and CB_SHADER_MASK: the console says 0, Mesa 0xFFFFFFFF. PA_CL_VPORT_XSCALE_0 (0x2843C): the console 1.0,
    // Mesa 0. PA_SC_SCREEN_SCISSOR_BR (0x28034), which both name, is 0x40004000.
    let mut r = Regs::unwritten();
    r.clear_context();
    let mesa = |a: u32| CLEAR_103.iter().find(|e| e.0 as u32 == ctx_index(a)).unwrap().1;
    for (addr, console, mesa_value) in [(0x28238, 0, 0xFFFF_FFFF), (0x2823C, 0, 0xFFFF_FFFF), (0x2843C, 0x3F80_0000, 0), (0x28034, 0x4000_4000, 0x4000_4000)] {
        assert_eq!(mesa(addr), mesa_value, "{addr:#x}");
        assert_eq!(console_values(Space::Ctx, ctx_index(addr)), [console], "{addr:#x}");
        assert_eq!((r.get(Space::Ctx, ctx_index(addr)), r.proven(Space::Ctx, ctx_index(addr))), (console, true), "{addr:#x}");
    }
    // A register only Mesa names (the console does not) takes Mesa's value (the first with a non-zero one):
    let only_mesa = CLEAR_103.iter().find(|e| e.1 != 0 && console_values(Space::Ctx, e.0 as u32).is_empty() && e.0 as u32 != ctx_index(0x2835C)).unwrap();
    assert_eq!((r.get(Space::Ctx, only_mesa.0 as u32), r.proven(Space::Ctx, only_mesa.0 as u32)), (only_mesa.1, true));
    // A register both name with two values has no console value: Mesa's (context indices 0x94 and 0x95) and a reserved register
    // that Mesa does not name (0xDB) takes AMD's reset value (0).
    for i in [0x94u32, 0x95] {
        let c = console_values(Space::Ctx, i);
        assert!(c.iter().any(|&x| x != c[0]), "{i:#x}");
        assert_eq!((r.get(Space::Ctx, i), r.proven(Space::Ctx, i)), (CLEAR_103.iter().find(|e| e.0 as u32 == i).unwrap().1, true));
    }
    assert!(!console_values(Space::Ctx, 0xDB).windows(2).all(|w| w[0] == w[1]));
    assert_eq!((r.get(Space::Ctx, 0xDB), r.proven(Space::Ctx, 0xDB), r.proof.reset_test(0xDB)), (0, true, true));
    // The device's register (Mesa's value is the device's) takes AMD's reset value; so does one neither the console nor Mesa names.
    assert_eq!((r.get(Space::Ctx, ctx_index(0x2835C)), r.proven(Space::Ctx, ctx_index(0x2835C)), r.proof.reset_test(ctx_index(0x2835C))), (0, true, true));
    assert!(r.proven(Space::Ctx, ctx_index(0x28A94)) && r.proof.reset_test(ctx_index(0x28A94)) && r.get(Space::Ctx, ctx_index(0x28A94)) == 0);
    // A register no source names (the console, Mesa and AMD's table all lack it) is 0 and unproven.
    let none = no_source_register();
    assert_eq!((r.get(Space::Ctx, none), r.proven(Space::Ctx, none), r.proof.reset_test(none)), (0, false, false));
    // The counts of the rule: registers that take a console value, a Mesa value, AMD's reset value, and are left unproven.
    let s = console::clear_state();
    assert_eq!((s.console, s.mesa, s.amd, s.unproven), (488, 165, 36, 7503));
    // The proof bits hold the written ones (console, Mesa); AMD's reset value is the other bitmap, and `proven` is both.
    assert_eq!(r.proof.ctx.iter().map(|w| w.count_ones() as usize).sum::<usize>(), s.console + s.mesa);
    assert_eq!(r.proof.ctx_reset.iter().map(|w| w.count_ones() as usize).sum::<usize>(), s.amd);
    assert_eq!(bits(&r, Space::Ctx).len(), s.console + s.mesa + s.amd);
    // A clear leaves a draw's registers proven that are in the clear state (the viewport scissor corner, the blend registers), and not a
    // register that is not (the UCONFIG primitive type, which a clear does not touch).
    let mut rig = Rig::new();
    rig.run(&pkt(op::CLEAR_STATE, &[0]));
    assert!(rig.reader.regs.proven(Space::Ctx, ctx_index(0x28034)));
    assert_eq!(draw(&rig.reader.regs, AUTO), Err(first_uc()));
}

/// Every applied draw register in the context file is proven after CLEAR_STATE (the tables Mesa and the console name together cover them): a
/// clear never leaves a context register refused that Mesa's clear state alone proved.
#[test]
fn clear_state_loses_no_proof_mesas_clear_state_gave() {
    let mut r = Regs::unwritten();
    r.clear_context();
    for e in CLEAR_103.iter() {
        assert!(r.proven(Space::Ctx, e.0 as u32), "{:#x}", e.0);
        if e.0 as u32 != ctx_index(0x2835C) {
            // Must change nothing: a register Mesa or the console names is proven by that, not by AMD's reset value.
            assert!(r.proof.written(Space::Ctx, e.0 as u32) && !r.proof.reset_test(e.0 as u32), "{:#x}", e.0);
        }
    }
    for e in DRAW_CTX {
        assert!(r.proven(Space::Ctx, ctx_index(e.addr)), "{}", e.name);
    }
}

/// A new queue (a live boot, no seed) holds the console defaults of all three files, proven, and the context registers the console does not
/// name at the queue-start default (`a_new_queue_takes_the_clear_states_three_tiers_and_counts_the_reliance`): in the SH and UCONFIG files every
/// register the console names has its console value and its bit, every other register is 0 and unproven; a dispatch with COMPUTE_START
/// unwritten is not refused for it, and a register in neither table (COMPUTE_NUM_THREAD_X, the first SH register after) still refuses by its
/// own name.
#[test]
fn a_new_queue_holds_the_console_defaults() {
    let r = Regs::fresh();
    for (space, len) in [(Space::Ctx, CTX_DWORDS), (Space::Sh, SH_DWORDS), (Space::Uc, UC_DWORDS)] {
        for i in 0..len as u32 {
            let c = console_values(space, i);
            let one = c.first().filter(|&&v| c.iter().all(|&x| x == v)).copied();
            let (v, p) = one.map_or((0, false), |v| (v, true));
            if space == Space::Ctx {
                // The console's registers are written ones (`ctx`); the others take the clear state's value and are proven apart.
                assert_eq!((r.get(space, i), r.proven(space, i)), expected_clear(i), "{space:?} {i:#x}");
                assert_eq!(r.proof.written(space, i), p, "{space:?} {i:#x}");
                if p {
                    assert_eq!(r.get(space, i), v, "{space:?} {i:#x}");
                }
            } else {
                assert_eq!((r.get(space, i), r.proven(space, i)), (v, p), "{space:?} {i:#x}");
            }
        }
    }
    // The three files hold the counts of the tables.
    assert_eq!(console::counts(), [488, 171, 56]);
    // COMPUTE_START_X/Y/Z, the program address, RSRC2 and the first 16 user words are named by the console (SH, as the INTERNAL table has them).
    let mut c = r.clone();
    assert_eq!(dispatch(&c), Err("register_unwritten:COMPUTE_NUM_THREAD_X"));
    for a in [0xB81Cu32, 0xB820, 0xB824] {
        put(&mut c, a, 4);
    }
    assert_eq!(dispatch(&c), Ok(()));
    // User data past the 16 the console names refuses by its own name; the 16 it names do not.
    put(&mut c, 0xB84C, 17 << 1);
    assert_eq!(dispatch(&c), Err("register_unwritten:COMPUTE_USER_DATA_16"));
    put(&mut c, 0xB84C, 16 << 1);
    assert_eq!(dispatch(&c), Ok(()));
    // A draw on it is refused by the first applied register nothing names (the SH ES/GS program's high word).
    assert_eq!(draw(&r, AUTO), Err("register_unwritten:SPI_SHADER_PGM_HI_ES_GS"));
    // The same queue after a clear state has the console values in the context file and the SH and UCONFIG files as they were.
    let mut after = r.clone();
    after.clear_context();
    assert_eq!((after.sh.clone(), after.uc.clone(), after.proof.sh, after.proof.uc), (r.sh.clone(), r.uc.clone(), r.proof.sh, r.proof.uc));
    // A short seed replaces seeded values and proves only the supplied words.
    let mut rig = Rig::new();
    rig.reader.regs = Regs::fresh();
    rig.reader.seed(&RegSeed { ctx: vec![7; 16], sh: vec![8; 4], uc: vec![9; 2], num_instances: 1, ..Default::default() });
    assert_eq!((rig.reader.reg(Space::Ctx, 15), rig.reader.reg(Space::Ctx, 16), rig.reader.reg(Space::Ctx, 0x2B)), (7, 0, 0));
    assert_eq!((rig.reader.reg(Space::Sh, 3), rig.reader.reg(Space::Sh, 4), rig.reader.reg(Space::Sh, 0x204), rig.reader.reg(Space::Sh, 0x107)), (8, 0, 0, 0));
    assert_eq!(rig.reader.reg(Space::Uc, 0x383), 0);
    assert_eq!((rig.bits(Space::Ctx).len(), rig.bits(Space::Sh).len(), rig.bits(Space::Uc).len()), (16, 4, 2));
}

/// The SH registers the console's default table names with one value (the set `Regs::fresh` proves), and the value each takes.
fn named_sh() -> Vec<(u32, u32)> {
    (0..SH_DWORDS as u32)
        .filter_map(|i| {
            let mut v = console_values(Space::Sh, i);
            v.sort_unstable();
            v.dedup();
            (v.len() == 1).then(|| (i, v[0]))
        })
        .collect()
}

/// ACB_RESET (owner's decision 12-09, "take the console default"): every SH register the console's default table names takes that default
/// (zero or not, 10 of them non-zero, 0x107 among them) and is proven as it, whatever the game wrote before; every other register, including one
/// the table names with two different values, is unproven and marked reset-unset (the refusal name). The other two files keep their values and bits.
#[test]
fn acb_reset_gives_the_console_default_to_every_register_the_console_names() {
    let named = named_sh();
    assert_eq!(named.len(), console::counts()[1]);
    assert_eq!(named.iter().filter(|e| e.1 != 0).count(), 10);
    assert!(named.contains(&(0x204, 0)) && named.iter().any(|e| e.0 == 0x107 && e.1 != 0));
    let mut rig = Rig::new();
    // The game wrote some of them before: a named register back to its default, an unnamed one lost.
    rig.reader.regs.set(Space::Sh, 0x204, 7);
    rig.reader.regs.set(Space::Sh, 0x107, 9);
    rig.reader.regs.set(Space::Sh, 0x20C, 7);
    rig.reader.regs.set(Space::Sh, 0x3FF, 3);
    rig.reader.regs.set(Space::Uc, 0x242, 4);
    rig.reader.regs.set(Space::Ctx, 0x40, 5);
    rig.run(&private(pop::ACB_RESET, &[0]));
    for i in 0..SH_DWORDS as u32 {
        match named.iter().find(|e| e.0 == i) {
            Some(&(_, v)) => {
                assert!(rig.reader.regs.proven(Space::Sh, i), "{i:#x}");
                assert!(!rig.reader.regs.proof.sh_reset_test(i), "{i:#x}");
                assert_eq!(rig.reader.reg(Space::Sh, i), v, "{i:#x}");
            }
            None => {
                assert!(!rig.reader.regs.proven(Space::Sh, i), "{i:#x}");
                assert!(rig.reader.regs.proof.sh_reset_test(i), "{i:#x}");
            }
        }
    }
    assert_eq!(rig.bits(Space::Sh), named.iter().map(|e| e.0).collect::<Vec<_>>());
    // The same state from a new queue, and the same as the new queue's own SH file (the engine applies the defaults it applies at queue start).
    let mut f = Regs::fresh();
    f.set(Space::Sh, 0x204, 7);
    f.clear_sh();
    assert_eq!(f.proof.sh, Regs::fresh().proof.sh);
    assert!((0..SH_DWORDS as u32).all(|i| f.get(Space::Sh, i) == Regs::fresh().get(Space::Sh, i) || !f.proven(Space::Sh, i)));
    assert_eq!((f.proof.ctx, f.proof.uc), (Regs::fresh().proof.ctx, Regs::fresh().proof.uc));
    // The other files keep their values and their bits.
    assert_eq!((rig.bits(Space::Uc), rig.bits(Space::Ctx)), (vec![0x242], vec![0x40]));
    assert_eq!((rig.reader.reg(Space::Uc, 0x242), rig.reader.reg(Space::Ctx, 0x40)), (4, 5));
}

/// After an ACB_RESET a register the game writes is proven as usual (and no longer reset-unset after a later loss of its proof); every write path
/// does it: SET_SH_REG, a LOAD_SH_REG_INDEX pair table, a register-form WRITE_DATA. A named register the game writes takes the game's value over the
/// default; a register not written stays reset-unset.
#[test]
fn a_register_written_after_acb_reset_is_proven_the_others_stay_unset() {
    let named: Vec<u32> = named_sh().iter().map(|e| e.0).collect();
    // COMPUTE_NUM_THREAD_X/Y/Z, a pair-table pair and a WRITE_DATA register are not named by the console.
    for i in [0x207u32, 0x208, 0x209, 0x300, 0x301, 0x310] {
        assert!(!named.contains(&i), "{i:#x}");
    }
    let with = |extra: &[u32]| {
        let mut v = named.clone();
        v.extend_from_slice(extra);
        v.sort_unstable();
        v
    };
    let mut rig = Rig::new();
    rig.run(&cat(&[private(pop::ACB_RESET, &[0]), pkt(op::SET_SH_REG, &[0x207, 1, 2, 3])]));
    assert_eq!(rig.bits(Space::Sh), with(&[0x207, 0x208, 0x209]));
    assert!(rig.reader.regs.proof.sh_reset_test(0x20A) && !rig.reader.regs.proof.sh_reset_test(0x207));
    // A named register the game writes takes the game's value.
    rig.run(&pkt(op::SET_SH_REG, &[0x204, 5]));
    assert_eq!((rig.reader.reg(Space::Sh, 0x204), rig.reader.regs.proven(Space::Sh, 0x204)), (5, true));
    // A pair table.
    let table = rig.place(&[0x300, 11, 0x301, 12]);
    rig.run(&pkt(op::LOAD_SH_REG_INDEX, &[lo(table), hi(table), 2]));
    assert_eq!(rig.bits(Space::Sh), with(&[0x207, 0x208, 0x209, 0x300, 0x301]));
    // A register-form WRITE_DATA (the register's byte address).
    rig.run(&pkt(op::WRITE_DATA, &[0, 0xB000 + 4 * 0x310, 0, 5]));
    assert!(rig.reader.regs.proven(Space::Sh, 0x310));
    // A second reset takes them all again: the named registers back to their default, the rest unproven.
    rig.run(&private(pop::ACB_RESET, &[0]));
    assert_eq!(rig.bits(Space::Sh), named);
    assert_eq!(rig.reader.reg(Space::Sh, 0x204), 0);
    assert!(rig.reader.regs.proof.sh_reset_test(0x207) && rig.reader.regs.proof.sh_reset_test(0x310) && !rig.reader.regs.proof.sh_reset_test(0x204));
}

/// A reset-unset register that later loses its proof for another reason (a predicated write that may not have run, a load the walk does not carry
/// out, a pair table written under the predicate) keeps the plain `register_unwritten` name: only what the reset left is named for it.
#[test]
fn a_register_unproven_after_the_reset_for_another_reason_keeps_the_plain_name() {
    let reset = |regs: &mut Regs| regs.clear_sh();
    for how in 0..5 {
        let mut r = Regs::fresh();
        reset(&mut r);
        // 0x208 (COMPUTE_NUM_THREAD_Y) and 0x300 are not named by the console: the reset leaves them unproven.
        assert!(r.proof.sh_reset_test(0x208) && r.proof.sh_reset_test(0x300));
        match how {
            0 => r.proof.unset(Space::Sh, 0x208),
            1 => r.unprove_range(Space::Sh, 0x200, 0x10),
            2 => r.unprove(Space::Sh),
            3 => r.unprove_addr(0xB000 + 4 * 0x208),
            _ => {
                r.unproven_writes = true;
                r.apply_pairs(Space::Sh, 1, |i| if i == 0 { 0x208 } else { 7 });
            }
        }
        assert!(!r.proof.sh_reset_test(0x208), "how {how}");
        // The file's other registers: kept by the single-register losses, gone with the range and the whole file.
        let other = r.proof.sh_reset_test(0x300);
        assert_eq!(other, how != 2, "how {how}");
        // A write proves it as usual; a predicated write loses it again with the plain name.
        r.unproven_writes = false;
        r.set(Space::Sh, 0x208, 1);
        assert!(r.proven(Space::Sh, 0x208));
    }
    // A predicated write after the reset: the register keeps its value and is unproven by the predicate, not by the reset.
    let mut rig = Rig::new();
    let set_pred = pkt(op::SET_PREDICATION, &[(1 << 16) | (1 << 8), (BASE + 0x100) as u32 & !0xF, 0]);
    rig.run(&cat(&[private(pop::ACB_RESET, &[0]), set_pred, predicated(pkt(op::SET_SH_REG, &[0x204, 9])), predicated(pkt(op::SET_SH_REG, &[0x208, 4]))]));
    // The named register (default 0) and the unnamed one: both keep the written value, both lose the proof for the predicate's reason, plain name.
    assert_eq!((rig.reader.reg(Space::Sh, 0x204), rig.reader.reg(Space::Sh, 0x208)), (9, 4));
    assert!(!rig.reader.regs.proven(Space::Sh, 0x204) && !rig.reader.regs.proof.sh_reset_test(0x204));
    assert!(!rig.reader.regs.proven(Space::Sh, 0x208) && !rig.reader.regs.proof.sh_reset_test(0x208));
    assert!(rig.reader.regs.proof.sh_reset_test(0x209));
}

#[test]
fn push_and_pop_carry_the_bits_with_the_values_and_an_empty_or_unknown_one_proves_nothing() {
    let mut rig = Rig::new();
    let outside = no_source_register();
    rig.run(&cat(&[pkt(op::SET_CONTEXT_REG, &[outside, 7]), private(pop::CONTEXT_STATE, &[1]), private(pop::CONTEXT_STATE, &[0])]));
    // After the clear the register outside the clear state is 0 and not proven; after the pop it is 7 and proven again.
    assert_eq!(rig.reader.reg(Space::Ctx, outside), 0);
    assert!(!rig.reader.regs.proven(Space::Ctx, outside));
    rig.run(&private(pop::CONTEXT_STATE, &[2]));
    assert_eq!(rig.reader.reg(Space::Ctx, outside), 7);
    assert_eq!(rig.bits(Space::Ctx), [outside]);
    // Push then clear (3): the pushed file comes back with its bits.
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::SET_CONTEXT_REG, &[outside, 7]), pkt(op::CLEAR_STATE, &[3])]));
    assert!(!rig.reader.regs.proven(Space::Ctx, outside) && rig.reader.regs.proven(Space::Ctx, 0xD));
    rig.run(&pkt(op::CLEAR_STATE, &[2]));
    assert_eq!(rig.bits(Space::Ctx), [outside]);
    // A pop of an empty stack and a clear-state command or context operation nobody defines: no context register is proven.
    for stream in [pkt(op::CLEAR_STATE, &[2]), pkt(op::CLEAR_STATE, &[9]), private(pop::CONTEXT_STATE, &[2]), private(pop::CONTEXT_STATE, &[77])] {
        let mut rig = Rig::new();
        rig.run(&pkt(op::CLEAR_STATE, &[0]));
        rig.reader.regs.set(Space::Sh, 3, 1);
        rig.run(&stream);
        assert!(rig.bits(Space::Ctx).is_empty(), "{stream:?}");
        assert_eq!(rig.bits(Space::Sh), [3], "the SH file is untouched");
    }
    // A predicated clear may not have run: the context registers are not proven afterwards.
    let mut rig = Rig::new();
    rig.run(&cat(&[pkt(op::SET_PREDICATION, &[(1 << 16) | (1 << 8), (BASE + 0x100) as u32 & !0xF, 0]), predicated(pkt(op::CLEAR_STATE, &[0]))]));
    assert!(rig.bits(Space::Ctx).is_empty());
}

#[test]
fn a_seeded_file_and_its_context_stack_are_proven() {
    let mut rig = Rig::new();
    let seed = RegSeed {
        ctx: vec![7; CTX_DWORDS],
        sh: vec![8; SH_DWORDS],
        uc: vec![9; UC_DWORDS],
        stack: vec![vec![1; 10]],
        num_instances: 1,
        ..Default::default()
    };
    rig.reader.seed(&seed);
    assert_eq!((rig.bits(Space::Ctx).len(), rig.bits(Space::Sh).len(), rig.bits(Space::Uc).len()), (CTX_DWORDS, SH_DWORDS, UC_DWORDS));
    // The short stack entry proves only its first ten words.
    rig.run(&private(pop::CONTEXT_STATE, &[2]));
    assert_eq!(rig.reader.reg(Space::Ctx, 0), 1);
    assert_eq!(rig.bits(Space::Ctx), (0..10).collect::<Vec<_>>());
    assert_eq!(draw(&rig.reader.regs, AUTO), Err("register_unwritten:PA_SC_SCREEN_SCISSOR_TL"));
    // Reseeding with shorter files cannot keep proof or values from the longer seed.
    rig.reader.seed(&RegSeed { ctx: vec![1; 65], sh: vec![2; 64], uc: vec![3], ..Default::default() });
    for (space, supplied) in [(Space::Ctx, 65), (Space::Sh, 64), (Space::Uc, 1)] {
        assert_eq!(rig.bits(space), (0..supplied).collect::<Vec<_>>());
        assert_eq!(rig.reader.reg(space, supplied), 0);
    }
    rig.reader.seed(&seed);
    assert_eq!(draw(&rig.reader.regs, AUTO), Ok(()));
    // `Reader::new` (no seed) starts unproven in the shipping build; in this build `Regs::new` is the proven file the other tests use.
    assert!(Regs::unwritten().proof == Proof::none());
    // The queue a live boot creates is the console defaults, proven (`a_new_queue_holds_the_console_defaults`).
    assert!(Regs::fresh().proof != Proof::none());
}

/// WRITE_DATA and COPY_DATA to a register (both address forms) set the bit; a COPY_DATA of a register nothing wrote copies nothing and
/// leaves its register destination unproven; WAIT_REG_MEM and DMA_DATA of one name it; a DMA_DATA to a register clears the registers it names.
#[test]
fn register_forms_of_write_data_copy_data_wait_and_dma_data() {
    let mut rig = Rig::new();
    // (Away from the streams `Rig::run` places from `BASE` up.)
    let mem = BASE + 0x40_0000;
    rig.host.put(mem, &[0x55, 0xAA]);
    // WRITE_DATA, destination 0 (register): byte address, and the MMIO dword offset (`write_by_addr`); two words increment.
    rig.run(&cat(&[
        pkt(op::WRITE_DATA, &[0, 0x28040, 0, 77, 78]),
        pkt(op::WRITE_DATA, &[0, (SH_BASE / 4 + 3) as u32, 0, 4]),
        pkt(op::WRITE_DATA, &[1 << 16, 0x30908, 0, 5, 6]),
    ]));
    assert_eq!(rig.bits(Space::Ctx), [0x10, 0x11]);
    assert_eq!(rig.bits(Space::Sh), [3]);
    assert_eq!(rig.bits(Space::Uc), [0x242]);
    assert_eq!(rig.reader.reg(Space::Uc, 0x242), 6);
    // COPY_DATA memory (1) to register (0): sets the bit and the value.
    rig.run(&pkt(op::COPY_DATA, &[1, lo(mem), hi(mem), 0x28048, 0]));
    assert!(rig.reader.regs.proven(Space::Ctx, 0x12));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x12), 0x55);
    // COPY_DATA register (0) to register (0): a proven source copies; an unproven source copies nothing and the destination is no longer proven.
    rig.run(&pkt(op::COPY_DATA, &[0, 0x28040, 0, 0x2804C, 0]));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x13), 77);
    assert!(rig.reader.regs.proven(Space::Ctx, 0x13));
    rig.run(&pkt(op::COPY_DATA, &[0, 0x28060, 0, 0x2804C, 0]));
    assert!(!rig.reader.regs.proven(Space::Ctx, 0x13));
    assert_eq!(rig.reader.skips.count(REGISTER_UNWRITTEN), 1);
    // COPY_DATA register (0) to memory (1, bits 11:8): an unproven register writes nothing; a proven one writes its value.
    rig.run(&pkt(op::COPY_DATA, &[1 << 8, 0x28060, 0, lo(mem + 8), hi(mem)]));
    assert_eq!(rig.host.get(mem + 8), 0);
    assert_eq!(rig.reader.skips.count(REGISTER_UNWRITTEN), 2);
    rig.run(&pkt(op::COPY_DATA, &[1 << 8, 0x28040, 0, lo(mem + 8), hi(mem)]));
    assert_eq!(rig.host.get(mem + 8), 77);
    // WAIT_REG_MEM on a register (space 0, function 3 equal): unproven is named and no compare is made; proven and unequal is the old name.
    rig.run(&pkt(op::WAIT_REG_MEM, &[3, 0x28060, 0, 0, 0xFFFF_FFFF, 10]));
    assert_eq!(rig.reader.skips.count(REGISTER_UNWRITTEN), 3);
    assert_eq!(rig.reader.skips.count(name::WAIT_REG_UNMATCHED), 0);
    rig.run(&pkt(op::WAIT_REG_MEM, &[3, 0x28040, 0, 1, 0xFFFF_FFFF, 10]));
    assert_eq!(rig.reader.skips.count(name::WAIT_REG_UNMATCHED), 1);
    rig.run(&pkt(op::WAIT_REG_MEM, &[3, 0x28040, 0, 77, 0xFFFF_FFFF, 10]));
    assert_eq!(rig.reader.skips.count(name::WAIT_REG_UNMATCHED), 1);
    // DMA_DATA from a register (source select 1, source address space register: bit 26 of the last dword): unproven names it and writes nothing.
    let dst = mem + 0x10;
    rig.run(&pkt(op::DMA_DATA, &[0, 0x28060, 0, lo(dst), hi(dst), (1 << 26) | 4]));
    assert_eq!(rig.host.get(dst), 0);
    assert_eq!(rig.reader.skips.count(REGISTER_UNWRITTEN), 4);
    rig.run(&pkt(op::DMA_DATA, &[0, 0x28040, 0, lo(dst), hi(dst), (1 << 26) | 4]));
    assert_eq!(rig.host.get(dst), 77);
    // DMA_DATA to a register (bit 27, `das`): two registers, byte address; the walk does not write them, so they are not proven.
    assert!(rig.reader.regs.proven(Space::Ctx, 0x10) && rig.reader.regs.proven(Space::Ctx, 0x11));
    rig.run(&pkt(op::DMA_DATA, &[2 << 29, 0x1234, 0, 0x28040, 0, (1 << 27) | 8]));
    assert!(!rig.reader.regs.proven(Space::Ctx, 0x10) && !rig.reader.regs.proven(Space::Ctx, 0x11));
    assert_eq!(rig.reader.skips.count(name::DMA_DATA_DST_REGISTER_OR_GDS), 1);
}

#[test]
fn a_write_the_walk_does_not_carry_out_clears_the_bits_it_would_have_changed() {
    let setup = |rig: &mut Rig| {
        for (space, i) in [(Space::Sh, 0x20C), (Space::Sh, 0x20D), (Space::Sh, 0x20E), (Space::Sh, 0x300), (Space::Uc, 0x300), (Space::Uc, 0x301), (Space::Uc, 0x302), (Space::Uc, 0x242), (Space::Ctx, 0x40)] {
            rig.reader.regs.set(space, i, 5);
        }
    };
    // SET_SH_REG with the vmid or the index bits (PAL ordinal2 27:23 and 31:28), every class: not written, not proven; others keep theirs.
    for hi in [1u32 << 23, 1 << 27, 1 << 28, 3 << 28, 0xF << 28, 0x1F << 23, 7 << 24] {
        let mut rig = Rig::new();
        setup(&mut rig);
        rig.run(&pkt(op::SET_SH_REG, &[0x20C | hi, 1, 2]));
        assert_eq!(rig.bits(Space::Sh), [0x20E, 0x300], "{hi:#x}");
        assert_eq!(rig.reader.reg(Space::Sh, 0x20C), 5, "the value is not written");
        assert_eq!(rig.reader.skips.count(name::REG_INDEX_UNMODELLED), 1);
        assert_eq!((rig.bits(Space::Uc).len(), rig.bits(Space::Ctx)), (4, vec![0x40]));
    }
    // SET_UCONFIG_REG_INDEX of an index PAL does not list (1, 4 to 15).
    for index in [1u32, 4, 5, 8, 15] {
        let mut rig = Rig::new();
        setup(&mut rig);
        rig.run(&pkt(op::SET_UCONFIG_REG_INDEX, &[(index << 28) | 0x300, 1, 2]));
        assert_eq!(rig.bits(Space::Uc), [0x242, 0x302], "index {index}");
        assert_eq!(rig.reader.reg(Space::Uc, 0x300), 5);
    }
    // SET_SH_REG_OFFSET: which registers it writes is not defined by the packet: no SH register is proven.
    let mut rig = Rig::new();
    setup(&mut rig);
    rig.run(&pkt(op::SET_SH_REG_OFFSET, &[0x20C, 0, 0]));
    assert!(rig.bits(Space::Sh).is_empty());
    assert_eq!((rig.bits(Space::Uc).len(), rig.bits(Space::Ctx)), (4, vec![0x40]));
    // CONTEXT_CONTROL (PAL ordinal2): load_per_context_state bit 1, load_global_uconfig 15, load_gfx_sh_regs 16, load_cs_sh_regs 24; the other
    // load bits and the shadow word (ordinal3) change no register of these files.
    for (word0, word1, ctx, sh, uc) in [
        (1u32 << 1, 0u32, true, false, false),
        (1 << 15, 0, false, false, true),
        (1 << 16, 0, false, true, false),
        (1 << 24, 0, false, true, false),
        ((1 << 1) | (1 << 15) | (1 << 16), 0, true, true, true),
        (1 << 0, 0, false, false, false),
        (1 << 28, 0, false, false, false),
        (1 << 31, 0, false, false, false),
        (0, !0, false, false, false),
    ] {
        let mut rig = Rig::new();
        setup(&mut rig);
        rig.run(&pkt(op::CONTEXT_CONTROL, &[word0, word1]));
        assert_eq!(rig.bits(Space::Ctx).is_empty(), ctx, "{word0:#x}");
        assert_eq!(rig.bits(Space::Sh).is_empty(), sh, "{word0:#x}");
        assert_eq!(rig.bits(Space::Uc).is_empty(), uc, "{word0:#x}");
    }
    // ACB_RESET: only the SH registers the console names are proven (as their default); the others stay.
    let mut rig = Rig::new();
    setup(&mut rig);
    rig.run(&private(pop::ACB_RESET, &[0]));
    assert_eq!(rig.bits(Space::Sh), named_sh().iter().map(|e| e.0).collect::<Vec<_>>());
    assert_eq!(rig.reader.reg(Space::Sh, 0x20C), 0);
    assert_eq!((rig.bits(Space::Uc).len(), rig.bits(Space::Ctx)), (4, vec![0x40]));
}

/// A register packet that carries the predicate bit under a SET_PREDICATION is applied as if it ran (the old behaviour: the value is
/// written) but whether it ran is not known: its registers lose their bits. Without a predication, or after one is cleared, it is a plain write.
#[test]
fn a_predicated_register_write_keeps_its_value_and_loses_its_proof() {
    let mut rig = Rig::new();
    let set_pred = pkt(op::SET_PREDICATION, &[(1 << 16) | (1 << 8), (BASE + 0x100) as u32 & !0xF, 0]);
    // The predicate bit with no predication in force is a plain write.
    rig.run(&predicated(pkt(op::SET_CONTEXT_REG, &[0x10, 1])));
    assert_eq!(rig.bits(Space::Ctx), [0x10]);
    rig.run(&cat(&[set_pred.clone(), predicated(pkt(op::SET_CONTEXT_REG, &[0x10, 2, 3])), predicated(pkt(op::SET_SH_REG, &[0x20C, 9])), predicated(pkt(op::SET_UCONFIG_REG, &[0x242, 4]))]));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x10), 2);
    assert_eq!(rig.reader.reg(Space::Ctx, 0x11), 3);
    assert_eq!(rig.reader.reg(Space::Sh, 0x20C), 9);
    assert!(rig.bits(Space::Ctx).is_empty() && rig.bits(Space::Sh).is_empty() && rig.bits(Space::Uc).is_empty());
    assert_eq!(rig.reader.skips.count(name::PREDICATED_PACKET_UNMODELLED), 3);
    // A packet without the bit is a plain write even under the predication; the flag does not stay on.
    rig.run(&cat(&[pkt(op::SET_CONTEXT_REG, &[0x10, 6]), predicated(pkt(op::WRITE_DATA, &[0, 0x28044, 0, 1]))]));
    assert_eq!(rig.bits(Space::Ctx), [0x10]);
    assert!(!rig.reader.regs.unproven_writes);
    // A pair table under it, too.
    let table = rig.place(&[0x30, 111]);
    rig.run(&predicated(pkt(op::LOAD_CONTEXT_REG_INDEX, &[lo(table), hi(table), 1])));
    assert_eq!(rig.reader.reg(Space::Ctx, 0x30), 111);
    assert_eq!(rig.bits(Space::Ctx), [0x10]);
    // The predication cleared: the packet is a plain write again.
    rig.run(&cat(&[pkt(op::SET_PREDICATION, &[0, 0, 0]), predicated(pkt(op::SET_CONTEXT_REG, &[0x10, 7]))]));
    assert_eq!(rig.bits(Space::Ctx), [0x10]);
    rig.run(&cat(&[set_pred, pkt(op::SET_PREDICATION, &[0, 0, 0]), predicated(pkt(op::SET_CONTEXT_REG, &[0x11, 7]))]));
    assert_eq!(rig.bits(Space::Ctx), [0x10, 0x11]);
}

// ---------------------------------------------------------------------------------------------
// A dispatch through the reader
// ---------------------------------------------------------------------------------------------

struct Registry(u64, usize);

impl ProgramRegistry for Registry {
    fn epoch(&self) -> u64 {
        1
    }

    fn lookup(&self, addr: u64) -> Lookup {
        if addr == self.0 { Lookup::Registered { number: 1, size: self.1 } } else { Lookup::Absent }
    }
}

struct Sink;

impl DispatchSink for Sink {
    fn dispatch(&mut self, _at: &At, _d: &DispatchPacket, _program: u64, _regs: &Regs) -> Verdict {
        Verdict::Done
    }
}

#[test]
fn cp3resid_dispatch_resource_proof_precedes_shader_identification_and_issue() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct SpyRegistry {
        address: u64,
        lookups: AtomicUsize,
    }
    impl ProgramRegistry for SpyRegistry {
        fn epoch(&self) -> u64 { 1 }
        fn lookup(&self, addr: u64) -> Lookup {
            self.lookups.fetch_add(1, Ordering::Relaxed);
            if addr == self.address { Lookup::Registered { number: 1, size: 4 } } else { Lookup::Absent }
        }
    }
    let program = BASE + 0x10_0000;
    for (compute, command) in [
        (true, pkt(op::DISPATCH_DIRECT, &[4, 1, 1, 1])),
        (true, pkt(op::DISPATCH_INDIRECT, &[0x100, 0, 1])),
        (false, pkt(op::DISPATCH_INDIRECT, &[0x100, 1])),
    ] {
        for (address, name) in [
            (0xb830, "register_unwritten:COMPUTE_PGM_LO"),
            (0xb834, "register_unwritten:COMPUTE_PGM_HI"),
            (0xb848, "register_unwritten:COMPUTE_PGM_RSRC1"),
            (0xb8a0, "register_unwritten:COMPUTE_PGM_RSRC3"),
        ] {
            let mut rig = Rig::new();
            rig.reader = Reader::new("cp3resid", 0x50, compute, rig.host.clone(), Arc::new(LabelBook::default()));
            rig.reader.regs = all_applied();
            put(&mut rig.reader.regs, 0xb830, (program >> 8) as u32);
            unprove(&mut rig.reader.regs, address);
            rig.host.put(program, &[0xBF81_0000]);
            let registry = Arc::new(SpyRegistry { address: program, lookups: AtomicUsize::new(0) });
            rig.reader.enable_compute(registry.clone());
            rig.reader.cs.as_mut().unwrap().sink = Some(Box::new(Sink));
            rig.run(&command);
            let c = &rig.reader.cs.as_ref().unwrap().pending;
            assert_eq!(c.refused.keys().map(|k| k.0).collect::<Vec<_>>(), [name]);
            assert_eq!((c.recorded, registry.lookups.load(Ordering::Relaxed)), (0, 0));
            put(&mut rig.reader.regs, address, if address == 0xb830 { (program >> 8) as u32 } else { 0 });
            unprove(&mut rig.reader.regs, 0xb854); // wave-only COMPUTE_RESOURCE_LIMITS
            unprove(&mut rig.reader.regs, 0xb904); // no user SGPRs requested
            rig.run(&command);
            assert_eq!(rig.reader.cs.as_ref().unwrap().pending.recorded, 1);
            assert_eq!(registry.lookups.load(Ordering::Relaxed), 1);
        }
    }
}

#[test]
fn cp3resid_vgt_proof_follows_clear_set_predication_and_context_restore() {
    let mut rig = Rig::new();
    rig.reader.regs = fresh_with_sh_and_uc_written();
    let added = [0x28400, 0x28404, 0x28408, 0x28a14, 0x28a94];
    for addr in added {
        assert_eq!(rig.reader.regs.by_addr(addr), 0);
        assert!(rig.reader.regs.proof.start_test(ctx_index(addr)));
    }
    let mut notes = Vec::new();
    super::draw(&rig.reader.regs, INDEXED).unwrap().note_defaults(&rig.reader.regs, &mut notes);
    assert!(notes.contains(&"register_queue_start_default:VGT_INDX_OFFSET"));
    assert!(notes.contains(&"register_queue_start_default:VGT_MULTI_PRIM_IB_RESET_EN"));
    rig.run(&pkt(op::CLEAR_STATE, &[0]));
    for addr in added {
        assert_eq!(rig.reader.regs.by_addr(addr), 0);
        assert!(rig.reader.regs.proof.reset_test(ctx_index(addr)));
    }
    let mut notes = Vec::new();
    super::draw(&rig.reader.regs, INDEXED).unwrap().note_defaults(&rig.reader.regs, &mut notes);
    assert!(notes.contains(&"register_reset_default:VGT_INDX_OFFSET"));
    assert!(notes.contains(&"register_reset_default:VGT_MULTI_PRIM_IB_RESET_EN"));
    rig.run(&private(pop::CONTEXT_STATE, &[1]));
    let pred_addr = BASE + 0x100;
    rig.run(&cat(&[
        pkt(op::SET_PREDICATION, &[(1 << 16) | (1 << 8), lo(pred_addr), hi(pred_addr)]),
        predicated(pkt(op::SET_CONTEXT_REG, &[0x102, 2])),
    ]));
    assert_eq!(rig.reader.regs.by_addr(0x28408), 2);
    assert_eq!(draw(&rig.reader.regs, INDEXED), Err("register_unwritten:VGT_INDX_OFFSET"));
    rig.run(&private(pop::CONTEXT_STATE, &[2]));
    assert!(rig.reader.regs.proof.reset_test(0x102));
    assert_eq!(draw(&rig.reader.regs, INDEXED), Ok(()));
    rig.run(&pkt(op::SET_CONTEXT_REG, &[0x102, 0]));
    assert!(rig.reader.regs.proof.written(Space::Ctx, 0x102));
    assert!(!rig.reader.regs.proof.reset_test(0x102));
    let name = "register_unwritten:VGT_INDX_OFFSET";
    let copy_zero = pkt(op::COPY_DATA, &[0, 0x28408, 0, 0x28a94, 0]);
    let register_write = pkt(op::WRITE_DATA, &[0, 0x28408, 0, 0]);
    let dma_register = pkt(op::DMA_DATA, &[2 << 29, 0, 0, 0x28408, 0, 1 << 27 | 4]);
    rig.run(&copy_zero);
    assert!(rig.reader.regs.proof.written(Space::Ctx, 0x2a5));
    rig.run(&dma_register);
    assert_eq!(draw(&rig.reader.regs, INDEXED), Err(name));
    rig.run(&register_write);
    assert_eq!(draw(&rig.reader.regs, INDEXED), Ok(()));
    rig.run(&dma_register);
    rig.run(&copy_zero);
    assert!(!rig.reader.regs.proven_addr(0x28a94));
    let pairs = rig.place(&[0x102, 0, 0x2a5, 0]);
    rig.run(&pkt(op::LOAD_CONTEXT_REG_INDEX, &[lo(pairs), hi(pairs), 2]));
    assert_eq!(draw(&rig.reader.regs, INDEXED), Ok(()));
}

/// The dispatch of a compute queue: with every compute register the dispatch applies written it reaches the consumer; with one unwritten
/// it is refused by that register's name (once its program is known), and after an ACB_RESET the registers are written (0) again.
#[test]
fn a_dispatch_whose_compute_registers_are_not_all_written_is_refused_by_the_register() {
    let mut rig = Rig::new();
    rig.reader = Reader::new("gpu-acb", 0x50, true, rig.host.clone(), Arc::new(LabelBook::default()));
    rig.reader.regs = Regs::unwritten();
    let program = BASE + 0x10_0000;
    rig.host.put(program, &[0xBF81_0000]);
    rig.reader.enable_compute(Arc::new(Registry(program, 4)));
    rig.reader.cs.as_mut().unwrap().sink = Some(Box::new(Sink));
    // COMPUTE_PGM_LO and HI are SH registers 0x20C and 0x20D.
    let pgm = || pkt(op::SET_SH_REG, &[0x20C, (program >> 8) as u32, ((program >> 40) as u32) & 0xFF]);
    let groups = || pkt(op::SET_SH_REG, &[0x204, 0, 0, 0, 4, 1, 1]);
    let go = || pkt(op::DISPATCH_DIRECT, &[4, 1, 1, 1]);
    let threads_only = || pkt(op::SET_SH_REG, &[0x207, 4, 1, 1]);
    let refused = |rig: &Rig| rig.reader.cs.as_ref().unwrap().pending.refused.keys().map(|k| k.0).collect::<Vec<_>>();
    let recorded = |rig: &Rig| rig.reader.cs.as_ref().unwrap().pending.recorded;
    // The program written and nothing else: refused by the first compute register.
    rig.run(&cat(&[pgm(), go()]));
    assert_eq!(refused(&rig), ["register_unwritten:COMPUTE_START_X"]);
    assert_eq!(recorded(&rig), 0);
    // The start and thread-count registers written, not RSRC2: refused by RSRC2.
    rig.run(&cat(&[groups(), pkt(op::SET_SH_REG, &[0x212, 0]), pkt(op::SET_SH_REG, &[0x228, 0]), go()]));
    assert!(refused(&rig).contains(&"register_unwritten:COMPUTE_PGM_RSRC2"), "{:?}", refused(&rig));
    assert_eq!(recorded(&rig), 0);
    // RSRC2 written (no user data): the dispatch reaches the consumer.
    rig.run(&cat(&[pkt(op::SET_SH_REG, &[0x213, 0]), go()]));
    assert_eq!(recorded(&rig), 1);
    // One user data word asked for and not written: refused by it; written: recorded.
    rig.run(&cat(&[pkt(op::SET_SH_REG, &[0x213, 1 << 1]), go()]));
    assert!(refused(&rig).contains(&"register_unwritten:COMPUTE_USER_DATA_0"), "{:?}", refused(&rig));
    assert_eq!(recorded(&rig), 1);
    rig.run(&cat(&[pkt(op::SET_SH_REG, &[0x240, 5]), go()]));
    assert_eq!(recorded(&rig), 2);
    // After the queue's reset only the registers the console names are proven (as their default: COMPUTE_START_X/Y/Z are 0): the dispatch is refused
    // by the first compute register the console does not name (COMPUTE_NUM_THREAD_X), named for the reset, and nothing reaches the consumer.
    // (A program is looked up first: with COMPUTE_PGM written again the first register the game did not write is the one named.)
    rig.run(&cat(&[private(pop::ACB_RESET, &[0]), pgm(), go()]));
    assert!(refused(&rig).contains(&"register_unset_after_acb_reset:COMPUTE_NUM_THREAD_X"), "{:?}", refused(&rig));
    assert!(!refused(&rig).contains(&"register_unset_after_acb_reset:COMPUTE_START_X"), "{:?}", refused(&rig));
    assert_eq!(recorded(&rig), 2);
    // The game writes what the dispatch needs, as before the reset: it runs again (the registers it wrote are proven as usual).
    rig.run(&cat(&[pgm(), groups(), pkt(op::SET_SH_REG, &[0x213, 0]), go()]));
    assert_eq!(recorded(&rig), 3);
    // RSRC2 and the 16 user data registers (0x240 to 0x24F) are named by the console too: after a reset with the program and the start and thread
    // registers written, it runs on RSRC2's default; and with user data asked for (RSRC2 written) it runs on the user data's console default, with
    // no refusal by the reset's name for either.
    rig.run(&cat(&[private(pop::ACB_RESET, &[0]), pgm(), groups(), go()]));
    assert!(!refused(&rig).contains(&"register_unset_after_acb_reset:COMPUTE_PGM_RSRC2"), "{:?}", refused(&rig));
    assert_eq!(recorded(&rig), 4);
    rig.run(&cat(&[pkt(op::SET_SH_REG, &[0x213, 1 << 1]), go()]));
    assert!(!refused(&rig).contains(&"register_unset_after_acb_reset:COMPUTE_USER_DATA_0"), "{:?}", refused(&rig));
    assert_eq!(recorded(&rig), 5);
    // A third reset, then only the program and the thread counts written (START never): it runs, and COMPUTE_START_X never took the reset's name.
    rig.run(&cat(&[private(pop::ACB_RESET, &[0]), pgm(), threads_only(), go()]));
    assert_eq!(recorded(&rig), 6);
    assert!(!refused(&rig).iter().any(|n| n.ends_with("COMPUTE_START_X") && n.starts_with("register_unset")), "{:?}", refused(&rig));
}

/// A compute queue that has written no START register (no save writes them): on a new queue (the console defaults) the dispatch is not refused by
/// COMPUTE_START_X, and a register the console does not name (COMPUTE_NUM_THREAD_X) still refuses it by name; after an ACB_RESET the registers the
/// console names take their console default again (START among them) so the dispatch runs once the game has written what the console does not
/// name, and one the console does not name refuses by the reset's name until the game writes it; a new queue is as before.
#[test]
fn a_dispatch_is_not_refused_for_compute_start_on_a_new_queue_or_after_a_reset() {
    let mut rig = Rig::new();
    rig.reader = Reader::new("gpu-acb2", 0x50, true, rig.host.clone(), Arc::new(LabelBook::default()));
    rig.reader.regs = Regs::fresh();
    let program = BASE + 0x10_0000;
    rig.host.put(program, &[0xBF81_0000]);
    rig.reader.enable_compute(Arc::new(Registry(program, 4)));
    rig.reader.cs.as_mut().unwrap().sink = Some(Box::new(Sink));
    let pgm = || pkt(op::SET_SH_REG, &[0x20C, (program >> 8) as u32, ((program >> 40) as u32) & 0xFF]);
    // COMPUTE_NUM_THREAD_X/Y/Z only (0x207 to 0x209); COMPUTE_START_X/Y/Z (0x204 to 0x206) and RSRC2 are not written.
    let threads = || pkt(op::SET_SH_REG, &[0x207, 4, 1, 1]);
    let go = || pkt(op::DISPATCH_DIRECT, &[4, 1, 1, 1]);
    let refused = |rig: &Rig| rig.reader.cs.as_ref().unwrap().pending.refused.keys().map(|k| k.0).collect::<Vec<_>>();
    let recorded = |rig: &Rig| rig.reader.cs.as_ref().unwrap().pending.recorded;
    // New queue: the thread counts are not named by the console, so without them the dispatch is refused by COMPUTE_NUM_THREAD_X, not START.
    rig.run(&cat(&[pgm(), go()]));
    assert_eq!(refused(&rig), ["register_unwritten:COMPUTE_NUM_THREAD_X"]);
    assert_eq!(recorded(&rig), 0);
    // With them written it reaches the consumer, START never written (the console names it).
    rig.run(&cat(&[threads(), go()]));
    assert_eq!(recorded(&rig), 1);
    assert_eq!(console_values(Space::Sh, 0x204), [0]);
    // After an ACB_RESET the console's registers hold their default again (START 0, RSRC2 as the console names it): the program alone is not enough,
    // the dispatch is refused by the first register the console does not name, by the reset's name, and no plain register_unwritten name is added.
    let before = refused(&rig);
    rig.run(&cat(&[private(pop::ACB_RESET, &[0]), pgm(), go()]));
    let added: Vec<_> = refused(&rig).into_iter().filter(|n| !before.contains(n)).collect();
    assert_eq!(added, ["register_unset_after_acb_reset:COMPUTE_NUM_THREAD_X"]);
    assert_eq!(recorded(&rig), 1);
    // The game writes the thread counts only (START and RSRC2 never written after the reset): it runs on the console defaults.
    rig.run(&cat(&[threads(), go()]));
    assert_eq!(recorded(&rig), 2);
    assert_eq!(rig.reader.reg(Space::Sh, 0x204), 0);
    // A second reset, then the same: the thread counts are lost again and the console's are back.
    rig.run(&cat(&[private(pop::ACB_RESET, &[0]), pgm(), threads(), go()]));
    assert_eq!(recorded(&rig), 3);
}

/// Must change nothing: a new queue and CLEAR_STATE keep the proof they had (the console defaults; context registers only), a dispatch on a queue
/// that never had an ACB_RESET is refused by the plain name, and an ACB_RESET of the compute queue leaves the context file and a later CLEAR_STATE alone.
#[test]
fn a_new_queue_and_clear_state_are_unchanged_and_never_take_the_reset_name() {
    let fresh = Regs::fresh();
    assert!((0..SH_DWORDS as u32).all(|i| !fresh.proof.sh_reset_test(i)));
    assert_eq!(fresh.proof.sh_reset, [0; SH_DWORDS / 64]);
    // The SH registers the console names are proven on a new queue; the unnamed ones refuse by the plain name.
    let named = (0..SH_DWORDS as u32).filter(|&i| fresh.proven(Space::Sh, i)).count();
    assert_eq!(named, console::counts()[1]);
    let miss = dispatch_missing(&fresh);
    assert!(!miss.is_empty() && miss.iter().all(|n| n.starts_with("register_unwritten:")), "{miss:?}");
    // CLEAR_STATE touches the context file only: SH proof and reset marks as they were, before and after a reset.
    let mut r = Regs::fresh();
    r.clear_context();
    assert_eq!((r.proof.sh, r.proof.sh_reset), (Regs::fresh().proof.sh, [0; SH_DWORDS / 64]));
    r.clear_sh();
    let (sh, mark) = (r.proof.sh, r.proof.sh_reset);
    r.clear_context();
    assert_eq!((r.proof.sh, r.proof.sh_reset), (sh, mark));
    assert_eq!(r.proof.ctx, console::clear_state().proof);
    // Neither a complete nor a short seed carries an ACB_RESET mark into the saved frame.
    let mut rig = Rig::new();
    rig.reader.regs = Regs::fresh();
    rig.reader.regs.clear_sh();
    rig.reader.seed(&RegSeed { ctx: vec![7; 16], sh: vec![8; SH_DWORDS], uc: vec![9; 2], num_instances: 1, ..Default::default() });
    assert_eq!(rig.reader.regs.proof.sh_reset, [0; SH_DWORDS / 64]);
    assert!(dispatch_missing(&rig.reader.regs).is_empty());
    rig.reader.seed(&RegSeed { sh: vec![8; 4], ..Default::default() });
    assert_eq!(rig.reader.regs.proof.sh_reset, [0; SH_DWORDS / 64]);
    assert_eq!(dispatch(&rig.reader.regs), Err("register_unwritten:COMPUTE_START_X"));
    // The draw path names an SH register after a reset by the reset (one queue, one proof), and a draw that wrote them again runs.
    let mut d = all_applied();
    assert_eq!(draw(&d, op::DRAW_INDEX_AUTO), Ok(()));
    d.clear_sh();
    // (the first register every draw applies that the console does not name: the console's own are proven by the reset)
    let first_sh = DRAW_SH.iter().find(|e| e.gate == Gate::Always && !Regs::fresh().proof.test(Space::Sh, index_of(Space::Sh, e.addr))).unwrap();
    let e = draw(&d, op::DRAW_INDEX_AUTO).unwrap_err();
    assert_eq!(e, format!("register_unset_after_acb_reset:{}", first_sh.name.strip_prefix("register_unwritten:").unwrap()));
    for e in DRAW_SH {
        d.write_by_addr(e.addr, 0);
    }
    assert_eq!(draw(&d, op::DRAW_INDEX_AUTO), Ok(()));
    // A context register unwritten is still the plain name after a reset.
    unprove(&mut d, DRAW_CTX.iter().find(|e| e.gate == Gate::Always).unwrap().addr);
    assert!(draw(&d, op::DRAW_INDEX_AUTO).unwrap_err().starts_with("register_unwritten:"));
}

// ---------------------------------------------------------------------------------------------
// AMD's reset value: the third source of what a CLEAR_STATE leaves (`regvalid_console.rs`)
// ---------------------------------------------------------------------------------------------

/// The table is Linux `gc_10_3_0_default.h`'s `gc_gfxdec0` block: 641 registers on 640 indices (CP_PIPEID and CP_RINGID share one), sorted, every
/// value 0 but the three listed; the registers the owner's brief names read 0.
#[test]
fn the_reset_table_holds_the_gfxdec0_block_and_its_three_non_zero_values() {
    assert_eq!(RESET_CTX.len(), 641);
    assert!(RESET_CTX.windows(2).all(|w| w[0].0 <= w[1].0));
    assert_eq!(RESET_CTX.iter().map(|e| e.0).collect::<std::collections::BTreeSet<_>>().len(), 640);
    assert!(RESET_CTX.iter().all(|e| (e.0 as usize) < 0x400));
    let named = |n: &str| RESET_CTX.iter().filter(|e| e.2 == n).map(|e| (e.0, e.1)).collect::<Vec<_>>();
    let nonzero: Vec<(&str, u32)> = RESET_CTX.iter().filter(|e| e.1 != 0).map(|e| (e.2, e.1)).collect();
    assert_eq!(nonzero.len(), RESET_NONZERO.len());
    for (n, v) in RESET_NONZERO {
        assert!(nonzero.contains(&(n, v)), "{n}");
    }
    // Spot checks against the header's own lines (mmCB_COLOR_CONTROL_DEFAULT, mmPA_SC_EDGERULE_DEFAULT, mmPA_SC_TILE_STEERING_OVERRIDE_DEFAULT: 0).
    assert_eq!(named("CB_COLOR_CONTROL"), [(0x202, 0)]);
    assert_eq!(named("PA_SC_EDGERULE"), [(0x8C, 0)]);
    assert_eq!(named("PA_SC_TILE_STEERING_OVERRIDE"), [(0xD7, 0)]);
    assert_eq!(named("PA_SC_RASTER_CONFIG"), [(0xD4, 0x2A00_126A)]);
    assert_eq!(named("CP_PIPEID"), [(0xD9, 0)]);
    assert_eq!(console::reset_default(0xD9).map(|e| e.0), Some(0));
    assert_eq!(console::reset_default(0x3C0), None);
}

/// CLEAR_STATE on the four forms: the registers neither the console nor Mesa names hold AMD's reset value, are proven by it (not as written), and
/// are exactly the table's registers less the other two sources (36). Must change nothing: every register the console or Mesa names keeps its
/// value and its written proof, and the three non-zero AMD values are Mesa's (0) there.
#[test]
fn clear_state_proves_the_registers_only_amds_table_names_by_the_reset_value() {
    for clear in [pkt(op::CLEAR_STATE, &[0]), private(pop::CONTEXT_STATE, &[0]), private(pop::CONTEXT_STATE, &[3]), pkt(op::CLEAR_STATE, &[3])] {
        let mut rig = Rig::new();
        rig.run(&clear);
        let r = &rig.reader.regs;
        let mut amd_only = 0;
        for &(i, v, name) in RESET_CTX.iter() {
            let i = u32::from(i);
            let other = !console_values(Space::Ctx, i).is_empty() && console_values(Space::Ctx, i).windows(2).all(|w| w[0] == w[1])
                || CLEAR_103.iter().any(|e| e.0 as u32 == i && i != ctx_index(0x2835C));
            if other {
                assert!(r.proof.written(Space::Ctx, i) && !r.proof.reset_test(i), "{name}");
            } else {
                assert_eq!((r.get(Space::Ctx, i), r.proof.written(Space::Ctx, i), r.proof.reset_test(i), r.proven(Space::Ctx, i)), (v, false, true, true), "{name}");
                amd_only += 1;
            }
        }
        // CP_PIPEID and CP_RINGID share an index: counted once.
        assert_eq!(amd_only, 37);
        assert_eq!(console::clear_state().amd, 36);
        // The three registers whose AMD value is not 0 are named by the console or Mesa too: their value is that source's, not AMD's.
        for (n, _) in RESET_NONZERO {
            let e = RESET_CTX.iter().find(|e| e.2 == n).unwrap();
            let (want, _) = expected_clear(u32::from(e.0));
            assert_eq!((r.get(Space::Ctx, u32::from(e.0)), r.proof.reset_test(u32::from(e.0))), (want, false), "{n}");
            assert!(r.proof.written(Space::Ctx, u32::from(e.0)), "{n}");
        }
    }
}

/// A register's own write, an unproven write, a pair table and a context pop each end the reset value's standing; a push and pop carries it.
#[test]
fn a_write_or_a_lost_proof_ends_the_reset_value_and_a_pushed_context_carries_it() {
    let amd_only = |r: &Regs| (0..CTX_DWORDS as u32).find(|&i| r.proof.reset_test(i)).unwrap();
    let mut r = Regs::unwritten();
    r.clear_context();
    let i = amd_only(&r);
    // A write: the game's value, proven as written.
    r.set(Space::Ctx, i, 7);
    assert_eq!((r.get(Space::Ctx, i), r.proof.written(Space::Ctx, i), r.proof.reset_test(i), r.proven(Space::Ctx, i)), (7, true, false, true));
    // A predicated write (not known to have run): neither the written nor the reset proof.
    r.clear_context();
    r.unproven_writes = true;
    r.set(Space::Ctx, i, 7);
    r.unproven_writes = false;
    assert_eq!((r.proof.written(Space::Ctx, i), r.proof.reset_test(i), r.proven(Space::Ctx, i)), (false, false, false));
    // A pair table (written and unwritten forms).
    r.clear_context();
    r.apply_pairs(Space::Ctx, 1, |k| [i, 9][k]);
    assert_eq!((r.get(Space::Ctx, i), r.proof.written(Space::Ctx, i), r.proof.reset_test(i)), (9, true, false));
    r.clear_context();
    r.unproven_writes = true;
    r.apply_pairs(Space::Ctx, 1, |k| [i, 9][k]);
    r.unproven_writes = false;
    assert_eq!((r.proof.written(Space::Ctx, i), r.proof.reset_test(i)), (false, false));
    // A lost proof of a run, of one register, of the file.
    for k in 0..3 {
        r.clear_context();
        assert!(r.proof.reset_test(i));
        match k {
            0 => r.unprove_range(Space::Ctx, i, 1),
            1 => r.unprove_addr(CTX_BASE + 4 * i),
            _ => r.unprove(Space::Ctx),
        }
        assert!(!r.proof.reset_test(i) && !r.proven(Space::Ctx, i), "{k}");
    }
    // A push before a write and a pop after it: the reset value stands again.
    r.clear_context();
    let saved = r.save_context();
    r.set(Space::Ctx, i, 5);
    assert!(!r.proof.reset_test(i));
    r.restore_context(saved);
    assert_eq!((r.get(Space::Ctx, i), r.proof.reset_test(i), r.proven(Space::Ctx, i)), (0, true, true));
    // A full saved context has written proof for all words and retains no reset defaults.
    r.restore_context(ContextState::from_words(vec![3; CTX_DWORDS]));
    assert!(r.proof.ctx_reset.iter().all(|&w| w == 0) && r.proof.ctx.iter().all(|&w| w == !0));
}

/// A table whose applied registers include `addr` (a context register only AMD's reset value proves), over the real tables.
fn table_with(extra: Ent) -> Table {
    let mut ctx = DRAW_CTX.to_vec();
    ctx.push(extra);
    compile(&[(Space::Ctx, &ctx[..]), (Space::Sh, DRAW_SH), (Space::Uc, DRAW_UC)], &console::clear_state().reset)
}

/// The first context register only AMD's reset value proves, as an applied register of every draw.
fn amd_only_ent(gate: Gate) -> Ent {
    let r = console::clear_state();
    let &(i, _, name) = RESET_CTX.iter().find(|&&(i, _, _)| {
        let index = usize::from(i);
        r.reset[index >> 6] >> (index & 63) & 1 != 0 && !DRAW_CTX.iter().any(|e| e.addr == CTX_BASE + 4 * index as u32)
    }).unwrap();
    let i = u32::from(i);
    Ent { addr: CTX_BASE + 4 * i, gate, name: Box::leak(format!("register_unwritten:{name}").into_boxed_str()) }
}

/// A draw after CLEAR_STATE that applies a register only the reset table covers draws with 0 and counts `register_reset_default:<NAME>` once per
/// draw; the game's own write ends it (no label, its value applied); an unwritten file refuses it by name; a register the console or Mesa covers
/// counts nothing; the condition of the register's gate decides whether it is applied.
#[test]
fn a_draw_that_applies_a_register_only_the_reset_table_covers_draws_with_its_value_and_counts_one_label() {
    let e = amd_only_ent(Gate::Always);
    let t = table_with(e);
    let label = format!("register_reset_default:{}", e.name.strip_prefix("register_unwritten:").unwrap());
    let i = ctx_index(e.addr);
    let mut r = all_applied();
    r.clear_context();
    assert_eq!(r.get(Space::Ctx, i), 0);
    // Draws with the reset value, one label each, whatever the draw count.
    for _ in 0..3 {
        assert_eq!(draw_in(&t, &r, AUTO), Ok(()));
        assert!(reset_reliance_in(&t, &r, AUTO).contains(&label.as_str()));
        assert_eq!(draw_in(&t, &r, INDEXED), Ok(()));
    }
    // The real table now has three reset-only inputs on a non-indexed draw. The synthetic row remains outside it.
    assert_eq!(draw(&r, AUTO), Ok(()));
    let mut labels = Vec::new();
    super::draw(&r, AUTO).unwrap().note_defaults(&r, &mut labels);
    assert_eq!(labels, [
        "register_reset_default:VGT_MAX_VTX_INDX",
        "register_reset_default:VGT_MIN_VTX_INDX",
        "register_reset_default:VGT_HOS_CNTL",
    ]);
    // Written by the game: its own value, no label.
    r.set(Space::Ctx, i, 0x55);
    assert_eq!((draw_in(&t, &r, AUTO), r.get(Space::Ctx, i)), (Ok(()), 0x55));
    assert!(!reset_reliance_in(&t, &r, AUTO).contains(&label.as_str()));
    // The next clear returns the register to the reset value, and the count with it.
    r.clear_context();
    assert_eq!(r.get(Space::Ctx, i), 0);
    assert!(reset_reliance_in(&t, &r, AUTO).contains(&label.as_str()));
    // A file no clear reached refuses by the register's name, as before.
    let mut w = all_applied();
    assert_eq!(draw_in(&t, &w, AUTO), Err(e.name));
    w.set(Space::Ctx, i, 1);
    assert_eq!(draw_in(&t, &w, AUTO), Ok(()));
    // A register the console or Mesa covers (the first applied one) is proven by that: never counted, with the extra register written too.
    let mut m = all_applied();
    m.clear_context();
    m.set(Space::Ctx, i, 1);
    assert_eq!(draw_in(&t, &m, AUTO), Ok(()));
    assert!(!reset_reliance_in(&t, &m, AUTO).contains(&label.as_str()));
    // A gated register: applied (and counted) only while its condition holds.
    let g = amd_only_ent(Gate::Points);
    let tg = table_with(g);
    let mut p = all_applied();
    p.clear_context();
    assert!(!reset_reliance_in(&tg, &p, AUTO).contains(&label.as_str()));
    p.set(Space::Ctx, ctx_index(0x28814), 1 << 3);
    assert!(reset_reliance_in(&tg, &p, AUTO).contains(&label.as_str()));
    // The refusal of an unproven gated register: only where it is applied.
    let mut q = all_applied();
    assert_eq!(draw_in(&tg, &q, AUTO), Ok(()));
    q.set(Space::Ctx, ctx_index(0x28814), 1 << 3);
    assert_eq!(draw_in(&tg, &q, AUTO), Err(g.name));
}

// ---------------------------------------------------------------------------------------------
// A new queue's context registers: the queue-start default (console, then Mesa, then AMD's reset value), counted
// ---------------------------------------------------------------------------------------------

/// A new queue whose SH and UCONFIG registers every draw and dispatch applies are written with 0, and nothing else: the context file is what
/// the queue started with.
fn fresh_with_sh_and_uc_written() -> Regs {
    let mut r = Regs::fresh();
    for e in DRAW_SH.iter().chain(DRAW_UC).chain(CS_SH) {
        assert!(r.write_by_addr(e.addr, 0), "{:#x}", e.addr);
    }
    r
}

/// The expected labels of a draw on such a queue: each applied context register no console default names and the game did not write, by the
/// label's own name (computed from the tables, not from the proof bits).
fn expected_start_labels(r: &Regs, opcode: u32, written: &[u32]) -> Vec<String> {
    let g = Gates::of_draw(r, opcode);
    let mut out: Vec<String> = Vec::new();
    for e in DRAW_CTX {
        let i = ctx_index(e.addr);
        let c = console_values(Space::Ctx, i);
        let console = c.first().is_some_and(|&v| c.iter().all(|&x| x == v));
        if g.applies(e) && !console && !written.contains(&i) {
            let l = format!("register_queue_start_default:{}", e.name.strip_prefix("register_unwritten:").unwrap());
            if !out.contains(&l) {
                out.push(l);
            }
        }
    }
    out
}

/// A new queue's context file is the state a CLEAR_STATE leaves, tier by tier: the console's registers are written ones (`ctx`), the Mesa and
/// AMD registers are proven apart (`ctx_start`, not `ctx_reset`), a register no source names is 0 and unproven. Every one of the 8,192 registers
/// is checked, for the value and for the bits; a CLEAR_STATE then ends the queue-start state and leaves what it always left.
#[test]
fn a_new_queue_takes_the_clear_states_three_tiers_and_counts_the_reliance() {
    let r = Regs::fresh();
    let s = console::clear_state();
    let mut cleared = r.clone();
    cleared.clear_context();
    let (mut console_n, mut start_n) = (0, 0);
    for i in 0..CTX_DWORDS as u32 {
        let (v, p) = expected_clear(i);
        let c = console_values(Space::Ctx, i);
        let named = c.first().is_some_and(|&v| c.iter().all(|&x| x == v));
        assert_eq!((r.get(Space::Ctx, i), r.proven(Space::Ctx, i)), (v, p), "{i:#x}");
        // The same value as the cleared file holds, whatever its tier.
        assert_eq!(r.get(Space::Ctx, i), cleared.get(Space::Ctx, i), "{i:#x}");
        assert_eq!((r.proof.written(Space::Ctx, i), r.proof.start_test(i), r.proof.reset_test(i)), (named, p && !named, false), "{i:#x}");
        console_n += usize::from(named);
        start_n += usize::from(p && !named);
    }
    assert_eq!((console_n, start_n), (s.console, s.mesa + s.amd));
    assert_eq!(r.proof.ctx.iter().map(|w| w.count_ones() as usize).sum::<usize>(), s.console);
    assert_eq!(r.proof.ctx_start.iter().map(|w| w.count_ones() as usize).sum::<usize>(), s.mesa + s.amd);
    assert!(r.proof.start_live && r.proof.ctx_reset.iter().all(|&w| w == 0));
    // Must change nothing: the clear leaves the proof it left before (`ctx` the console and Mesa, `ctx_reset` AMD's), and no queue-start bit.
    assert_eq!((cleared.proof.ctx, cleared.proof.ctx_reset), (s.proof, s.reset));
    assert!(!cleared.proof.start_live && cleared.proof.ctx_start.iter().all(|&w| w == 0));
    assert_eq!((cleared.proof.sh, cleared.proof.uc), (r.proof.sh, r.proof.uc));
    // The SH and UCONFIG files are the console's alone: the first applied SH register nothing names still refuses by name.
    assert_eq!(draw(&r, AUTO), Err("register_unwritten:SPI_SHADER_PGM_HI_ES_GS"));
    // A register no source names is 0 and unproven on a new queue.
    let none = no_source_register();
    assert_eq!((r.get(Space::Ctx, none), r.proven(Space::Ctx, none)), (0, false));
}

/// A draw on a queue that has had no CLEAR_STATE runs on the queue-start default and counts one `register_queue_start_default:<NAME>` for each
/// applied context register it relied on, once per draw: the same set whatever the draw count; a register the game writes is no longer one; a
/// register the console names is never one; a CLEAR_STATE ends them all (and `register_reset_default` is not used for them). Each gate that opens
/// more registers (an indexed draw, the pixel stage with 32 interpolants and user words, the colour slots) counts those too.
#[test]
fn a_draw_on_a_new_queue_runs_on_the_queue_start_default_and_counts_one_label_for_each_register_it_relied_on() {
    let mut r = fresh_with_sh_and_uc_written();
    assert_eq!(draw(&r, AUTO), Ok(()));
    let want = expected_start_labels(&r, AUTO, &[]);
    assert!(!want.is_empty());
    for _ in 0..3 {
        assert_eq!(queue_start_reliance(&r, AUTO), want.iter().map(String::as_str).collect::<Vec<_>>());
        assert_eq!(draw(&r, AUTO), Ok(()));
    }
    // The reset-default label is the other path's: nothing is counted there for the queue-start state.
    assert!(reset_reliance_in(draw_table(), &r, AUTO).is_empty());
    // A register the game writes is the game's value from then on: its label goes, the others stay (a register no condition reads, so the gates
    // stay as they were).
    let gate_regs = [0x28814u32, 0x28238, 0x2823C, 0x28714, 0x28040, 0x28044, 0x28800, 0x28A48, 0x286D8];
    let first = DRAW_CTX
        .iter()
        .find(|e| Gates::of_draw(&r, AUTO).applies(e) && !gate_regs.contains(&e.addr) && {
            let c = console_values(Space::Ctx, ctx_index(e.addr));
            !c.first().is_some_and(|&v| c.iter().all(|&x| x == v))
        })
        .unwrap();
    let i = ctx_index(first.addr);
    let gone = format!("register_queue_start_default:{}", first.name.strip_prefix("register_unwritten:").unwrap());
    assert!(want.contains(&gone));
    r.set(Space::Ctx, i, 0x1234_5678);
    assert_eq!(draw(&r, AUTO), Ok(()));
    let after = expected_start_labels(&r, AUTO, &[i]);
    assert_eq!(after.len() + 1, want.len());
    assert!(!after.contains(&gone));
    assert_eq!(queue_start_reliance(&r, AUTO), after.iter().map(String::as_str).collect::<Vec<_>>());
    // Every gate open: the indexed draw, the pixel stage, 32 interpolants and user words, every colour slot, depth, bounds, scissor, points and lines.
    let mut o = fresh_with_sh_and_uc_written();
    let conditions = [(0xB020u32, 0x1234u32), (0xB22C, (0x1F << 1) | (1 << 27)), (0xB02C, (0x1F << 1) | (1 << 27)), (0x28814, 1 << 3), (0x28238, !0), (0x2823C, !0),
        (0x28714, 0x1111_1111), (0x28040, 1), (0x28800, 1 << 3), (0x28A48, 2), (0x286D8, 32), (0xB84C, 31 << 1)];
    let mut written = Vec::new();
    for (a, v) in conditions {
        put(&mut o, a, v);
        if a >= CTX_BASE {
            written.push(ctx_index(a));
        }
    }
    assert_eq!(draw(&o, INDEXED), Ok(()));
    let all = expected_start_labels(&o, INDEXED, &written);
    assert!(all.iter().any(|l| !want.contains(l)), "the opened gates apply registers the closed ones do not");
    assert_eq!(queue_start_reliance(&o, INDEXED), all.iter().map(String::as_str).collect::<Vec<_>>());
    // A CLEAR_STATE ends the queue-start state: nothing counted, the cleared file's own rules, the draw still runs.
    let mut c = fresh_with_sh_and_uc_written();
    c.clear_context();
    assert_eq!((draw(&c, AUTO), draw(&c, INDEXED)), (Ok(()), Ok(())));
    assert!(queue_start_reliance(&c, AUTO).is_empty() && queue_start_reliance(&c, INDEXED).is_empty());
    // A register that nothing proves still refuses by its own name on a new queue (an applied one made unproven).
    let mut u = fresh_with_sh_and_uc_written();
    u.proof.unset(Space::Ctx, i);
    assert_eq!(draw(&u, AUTO), Err(first.name));
}

/// The queue-start default ends exactly as the reset value does: a write, an unproven write, a pair table (written and unwritten), a lost proof
/// of a run, of one register and of the file each end it for the registers they touch; a pushed new queue carries it and a pop of a saved frame's
/// context brings none; a seeded file has none (its supplied words are proven as written); the fast path of a cleared queue is untouched.
#[test]
fn a_write_or_a_lost_proof_ends_the_queue_start_default_and_a_pushed_context_carries_it() {
    let pick = |r: &Regs| (0..CTX_DWORDS as u32).find(|&i| r.proof.start_test(i) && r.get(Space::Ctx, i) == 0).unwrap();
    let mut r = Regs::fresh();
    let i = pick(&r);
    r.set(Space::Ctx, i, 7);
    assert_eq!((r.get(Space::Ctx, i), r.proof.written(Space::Ctx, i), r.proof.start_test(i), r.proven(Space::Ctx, i)), (7, true, false, true));
    // A predicated write: neither proof.
    let mut r = Regs::fresh();
    r.unproven_writes = true;
    r.set(Space::Ctx, i, 7);
    r.unproven_writes = false;
    assert_eq!((r.proof.written(Space::Ctx, i), r.proof.start_test(i), r.proven(Space::Ctx, i)), (false, false, false));
    // A pair table, written and not carried out.
    let mut r = Regs::fresh();
    r.apply_pairs(Space::Ctx, 1, |k| [i, 9][k]);
    assert_eq!((r.get(Space::Ctx, i), r.proof.written(Space::Ctx, i), r.proof.start_test(i)), (9, true, false));
    let mut r = Regs::fresh();
    r.unproven_writes = true;
    r.apply_pairs(Space::Ctx, 1, |k| [i, 9][k]);
    r.unproven_writes = false;
    assert_eq!((r.proof.written(Space::Ctx, i), r.proof.start_test(i)), (false, false));
    // A lost proof of a run, of one register, of the file.
    for k in 0..3 {
        let mut r = Regs::fresh();
        match k {
            0 => r.unprove_range(Space::Ctx, i, 1),
            1 => r.unprove_addr(CTX_BASE + 4 * i),
            _ => r.unprove(Space::Ctx),
        }
        assert!(!r.proof.start_test(i) && !r.proven(Space::Ctx, i), "{k}");
        assert_eq!(r.proof.start_live, k != 2, "{k}: only the whole file's loss ends the flag");
    }
    // A push before a write and a pop after it: the queue-start default stands again, with the flag.
    let mut r = Regs::fresh();
    let saved = r.save_context();
    r.set(Space::Ctx, i, 5);
    assert!(!r.proof.start_test(i));
    r.restore_context(saved);
    assert_eq!((r.get(Space::Ctx, i), r.proof.start_test(i), r.proven(Space::Ctx, i), r.proof.start_live), (0, true, true, true));
    // A short saved context proves the supplied prefix and carries no queue-start defaults.
    r.restore_context(ContextState::from_words(vec![3; 16]));
    assert!(r.proof.ctx_start.iter().all(|&w| w == 0) && !r.proof.start_live);
    assert_eq!(bits(&r, Space::Ctx), (0..16).collect::<Vec<_>>());
    // Must change nothing: a seeded reader started from a new queue holds its save, every register written, none a start default; and a pop
    // after a CLEAR_STATE brings the cleared state, not a queue start.
    let mut rig = Rig::new();
    rig.reader.regs = Regs::fresh();
    rig.reader.seed(&RegSeed { ctx: vec![7; 16], sh: vec![8; 4], uc: vec![9; 2], num_instances: 1, ..Default::default() });
    assert!(!rig.reader.regs.proof.start_live && rig.reader.regs.proof.ctx_start.iter().all(|&w| w == 0));
    let mut rig = Rig::new();
    rig.reader.regs = Regs::fresh();
    rig.run(&cat(&[private(pop::CONTEXT_STATE, &[1]), pkt(op::CLEAR_STATE, &[0])]));
    assert!(!rig.reader.regs.proof.start_live);
    rig.run(&private(pop::CONTEXT_STATE, &[2]));
    // The popped file is the pushed new queue's: its start defaults stand (the walk saw no CLEAR_STATE before the push).
    assert!(rig.reader.regs.proof.start_live && rig.reader.regs.proof.start_test(i));
}
