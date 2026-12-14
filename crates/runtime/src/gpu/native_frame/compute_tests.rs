//! Tests of the compute dispatch lane: program identification and counts (part 1), the consumer's
//! refusals and its path to a recording (part 2). No game, no GPU: a sparse memory, hand-built PM4
//! streams, mock registry, store, memory, completion, resolver and recorder.

use super::compute::*;

/// Research: which dispatches of a saved frame bind a counted T# and by what forms (an ignored test, not part of any frame).
mod lodscan;
use super::effects::{LabelBook, SparseHost};
use super::reader::Reader;
use super::regs::{PartialTail, Regs, Space};
use super::tests::REGISTRY_TURN;
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const BASE: u64 = 0x4_0000_0000;
/// A program: s_endpgm, then words that do not decode (the program stops at its first s_endpgm).
const ENDPGM: u32 = 0xBF81_0000;
/// s_nop 0: a program of two instructions, to tell it from the one-instruction program.
const NOP: u32 = 0xBF80_0000;

fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
    v.extend_from_slice(payload);
    v
}

fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.iter().flatten().copied().collect()
}

/// SET_SH_REG of COMPUTE_PGM_LO and HI naming the program at `addr`.
fn set_program(addr: u64) -> Vec<u32> {
    pkt(op::SET_SH_REG, &[REG_PGM_LO, (addr >> 8) as u32, (addr >> 40) as u32 & 0xFF])
}

fn direct() -> Vec<u32> {
    pkt(op::DISPATCH_DIRECT, &[4, 1, 1, 1])
}

/// The compute-queue form: [address lo, address hi, initiator].
fn indirect_cq() -> Vec<u32> {
    pkt(op::DISPATCH_INDIRECT, &[BASE as u32, (BASE >> 32) as u32, 1])
}

/// The graphics-ring form: [offset from the SET_BASE base, initiator].
fn indirect_gfx() -> Vec<u32> {
    pkt(op::DISPATCH_INDIRECT, &[0, 1])
}

#[derive(Default)]
struct MockRegistry {
    epoch: AtomicU64,
    map: Mutex<HashMap<u64, (u64, usize)>>,
    lookups: AtomicU64,
}

impl MockRegistry {
    fn register(&self, addr: u64, number: u64, bytes: usize) {
        self.map.lock().insert(addr, (number, bytes));
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }
}

impl ProgramRegistry for MockRegistry {
    fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    fn lookup(&self, addr: u64) -> Lookup {
        self.lookups.fetch_add(1, Ordering::SeqCst);
        match self.map.lock().get(&addr) {
            Some(&(number, size)) => Lookup::Registered { number, size },
            None => Lookup::Absent,
        }
    }
}

struct Rig {
    host: Arc<SparseHost>,
    reg: Arc<MockRegistry>,
    reader: Reader,
    next: u64,
}

impl Rig {
    fn new() -> Rig {
        Self::named("gpu-acb0x50", 0x50)
    }

    fn named(name: &str, queue: u32) -> Rig {
        let host = Arc::new(SparseHost::new());
        let reg = Arc::new(MockRegistry::default());
        let mut reader = Reader::new(name, queue, queue != crate::gpu::GFX, host.clone(), Arc::new(LabelBook::default()));
        reader.enable_compute(reg.clone());
        Rig { host, reg, reader, next: BASE + 0x10_0000 }
    }

    /// Places `words` at a fresh page-aligned address.
    fn place(&mut self, words: &[u32]) -> u64 {
        let at = self.next;
        self.host.put(at, words);
        self.next += (4 * words.len() as u64 + 0x1FFF) & !0xFFF;
        at
    }

    /// Places a program and registers it as the game's shader object.
    fn program(&mut self, words: &[u32], number: u64) -> u64 {
        let at = self.place(words);
        self.reg.register(at, number, 4 * words.len());
        at
    }

    fn run(&mut self, stream: &[u32]) {
        let at = self.place(stream);
        self.reader.run(at, stream.len() as u32);
    }

    fn pending(&self) -> &CsCounts {
        &self.reader.cs.as_ref().unwrap().pending
    }
}

// -------------------------------------------------------------------------------------------
// Part 1: identification and counts
// -------------------------------------------------------------------------------------------

#[test]
fn cs_the_hash_is_the_old_cores_registered_content_hash() {
    // Words after the first s_endpgm are not the program: the hash covers up to the last decoded instruction.
    let code = [ENDPGM, 0xFFFF_FFFF, 0xFFFF_FFFF];
    assert_eq!(program_extent(&code), Ok(1));
    let mut rig = Rig::new();
    let at = rig.program(&code, 1);
    let native = rig.reader.cs.as_mut().unwrap().identify(&*rig.host, at).unwrap();
    // The old core's own hash function over the same extent (a test may call it; the lane's code does not).
    assert_eq!(native, crate::gpu::shaders::hash_words(&code[..1]));
    assert_eq!(native, content_hash(&code[..1]));
    // A different program hashes differently; the same words at another address hash the same.
    let other = rig.program(&[NOP, ENDPGM], 2);
    let at2 = rig.program(&code, 3);
    let cs = rig.reader.cs.as_mut().unwrap();
    assert_ne!(cs.identify(&*rig.host, other).unwrap(), native);
    assert_eq!(cs.identify(&*rig.host, at2).unwrap(), native);
}

#[test]
fn cs_the_program_address_is_the_registers_lo_shifted_and_hi_low_byte() {
    let mut r = Regs::new();
    r.set(Space::Sh, REG_PGM_LO, 0x40_0100);
    r.set(Space::Sh, REG_PGM_LO + 1, 0x1FF);
    assert_eq!(program_address(&r), (0x40_0100u64 << 8) | (0xFFu64 << 40));
}

#[test]
fn cs_dispatches_are_counted_per_program_direct_and_indirect() {
    let mut rig = Rig::new();
    let a = rig.program(&[ENDPGM], 1);
    let b = rig.program(&[NOP, ENDPGM], 2);
    let ghost = rig.place(&[ENDPGM]); // never registered
    rig.run(&cat(&[
        set_program(a),
        direct(),
        direct(),
        indirect_cq(),
        indirect_gfx(),
        set_program(b),
        direct(),
        set_program(ghost),
        direct(),
        indirect_cq(),
    ]));
    let ha = content_hash(&[ENDPGM]);
    let hb = content_hash(&[NOP, ENDPGM]);
    let p = rig.pending();
    assert_eq!(p.of(ha), (2, 2));
    assert_eq!(p.of(hb), (1, 0));
    assert_eq!(p.unhashed[refusal::PGM_UNREGISTERED], (1, 1));
    assert_eq!(p.totals(), (4, 3));
    // The reader's own counts by form are what they were.
    let c = rig.reader.counts;
    assert_eq!((c.dispatches, c.indirect_dispatches), (7, 3));
}

#[test]
fn cs_a_short_dispatch_packet_is_counted_under_its_program_and_refused_by_name() {
    let mut rig = Rig::new();
    let a = rig.program(&[ENDPGM], 1);
    rig.run(&cat(&[set_program(a), pkt(op::DISPATCH_DIRECT, &[1, 1])]));
    assert_eq!(rig.pending().of(content_hash(&[ENDPGM])), (1, 0));
}

#[test]
fn cs_a_program_is_hashed_once_per_registration() {
    let mut rig = Rig::new();
    let a = rig.program(&[ENDPGM], 1);
    let stream = cat(&[set_program(a), direct(), direct(), direct(), direct()]);
    rig.run(&stream);
    rig.run(&stream);
    let lookups = rig.reg.lookups.load(Ordering::SeqCst);
    assert_eq!(rig.reader.cs.as_ref().unwrap().hashed, 1);
    assert_eq!(lookups, 1, "no registration since: the epoch check alone answers");
    // Another shader object registered (anywhere): the entry is checked once, its code not read again.
    rig.reg.register(BASE + 0x7000_0000, 9, 4);
    rig.run(&stream);
    assert_eq!(rig.reader.cs.as_ref().unwrap().hashed, 1);
    assert_eq!(rig.reg.lookups.load(Ordering::SeqCst), 2);
    // The same address registered again with new code: hashed again, and counted under the new hash.
    rig.host.put(a, &[NOP, ENDPGM]);
    rig.reg.register(a, 10, 8);
    rig.run(&stream);
    assert_eq!(rig.reader.cs.as_ref().unwrap().hashed, 2);
    assert_eq!(rig.pending().of(content_hash(&[NOP, ENDPGM])), (4, 0));
    assert_eq!(rig.pending().of(content_hash(&[ENDPGM])), (12, 0));
}

#[test]
fn cs_programs_that_cannot_be_hashed_are_counted_by_name() {
    let mut rig = Rig::new();
    let unreadable = rig.place(&[ENDPGM]);
    rig.reg.register(unreadable, 1, 0); // no code size: nothing to read
    // An undecodable program: 0xFFFFFFFF is no instruction.
    let junk = rig.program(&[0xFFFF_FFFF], 2);
    rig.run(&cat(&[set_program(unreadable), direct(), set_program(junk), direct(), direct()]));
    let p = rig.pending();
    assert_eq!(p.unhashed[refusal::PGM_UNREADABLE], (1, 0));
    assert_eq!(p.unhashed[refusal::PGM_UNDECODABLE], (2, 0));
    assert!(p.programs.is_empty());
}

#[test]
fn cs_a_reader_without_the_book_only_counts_by_form() {
    // DS_NATIVE_FRAME on but no compute book installed (the offline replay): the walk is what it was.
    let host = Arc::new(SparseHost::new());
    let mut reader = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
    let words = cat(&[direct(), indirect_cq(), indirect_gfx()]);
    host.put(BASE, &words);
    reader.run(BASE, words.len() as u32);
    assert!(reader.cs.is_none());
    assert_eq!((reader.counts.dispatches, reader.counts.indirect_dispatches), (3, 2));
}

#[test]
fn cs_rows_mark_the_seven_readback_programs_and_the_unregistered_ones() {
    let mut c = CsCounts::default();
    c.note(Ok(READBACK[0].1), false);
    c.note(Ok(READBACK[0].1), false);
    c.note(Ok(READBACK[1].1), true);
    c.note(Ok(0xABCD), false);
    c.note(Ok(0xABCD), true);
    c.note(Ok(0x1234), false);
    c.note(Err(refusal::PGM_UNREGISTERED), true);
    c.note(Err(refusal::PGM_UNREADABLE), false);
    let rows = c.rows();
    assert_eq!(rows[0], "NFRAME CS total decoded=8 direct=5 indirect=3 programs=4 unhashed=2 recorded=0 refused=0");
    assert_eq!(rows[1], "NFRAME CS program=6825ea61efbc0222 readback=P1 direct=2 indirect=0");
    assert_eq!(rows[2], "NFRAME CS program=4c2d416528595ddd readback=P2 direct=0 indirect=1");
    for (i, (mark, hash, _)) in READBACK.iter().enumerate() {
        assert_eq!(rows[1 + i], format!("NFRAME CS program={hash:016x} readback={mark} direct={} indirect={}", c.of(*hash).0, c.of(*hash).1));
    }
    assert_eq!(rows[8], "NFRAME CS program=cs_pgm_unregistered readback=- direct=0 indirect=1");
    assert_eq!(rows[9], "NFRAME CS program=cs_pgm_unreadable readback=- direct=1 indirect=0");
    // Other programs: most dispatches first.
    assert_eq!(rows[10], "NFRAME CS program=000000000000abcd readback=- direct=1 indirect=1");
    assert_eq!(rows[11], "NFRAME CS program=0000000000001234 readback=- direct=1 indirect=0");
    assert_eq!(rows.len(), 12);
    // Every one of the seven names appears once, in P order.
    let marks: Vec<&str> = rows[1..8].iter().map(|r| r.split("readback=").nth(1).unwrap().split(' ').next().unwrap()).collect();
    assert_eq!(marks, ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]);
    // Nothing counted: no rows (the old rows stay as they were).
    assert!(CsCounts::default().rows().is_empty());
}

#[test]
fn cs_rows_reach_the_window_report_cumulatively_over_all_queues() {
    let _turn = REGISTRY_TURN.lock();
    super::reset_registry();
    let mut gfx = Rig::named("gpu-gfx", crate::gpu::GFX);
    let mut acb = Rig::new();
    let ga = gfx.program(&[ENDPGM], 1);
    let aa = acb.program(&[ENDPGM], 1);
    let sub = |rig: &mut Rig, words: &[u32]| {
        let at = rig.place(words);
        rig.reader.run_submission(&[(at, words.len() as u32)]);
    };
    let armed = Some((5, "A", 2));
    // Dispatches before the window count too (the list is the whole boot's).
    sub(&mut gfx, &cat(&[set_program(ga), direct()]));
    let _ = super::window_rows(&mut gfx.reader, false, 0, None);
    assert!(super::window_rows(&mut gfx.reader, true, 5, armed).0.is_empty());
    sub(&mut acb, &cat(&[set_program(aa), direct(), indirect_cq()]));
    assert!(super::window_rows(&mut acb.reader, false, 5, armed).0.is_empty());
    let flip = || cat(&[direct(), pkt(op::NOP, &[crate::hle::libs::agc_cmd::DS_MAGIC, crate::hle::libs::agc_cmd::pop::FLIP, 1, 0, 0, 0, 0])]);
    let mut rows = Vec::new();
    for _ in 0..2 {
        sub(&mut gfx, &flip());
        rows = super::window_rows(&mut gfx.reader, false, 5, armed).0;
    }
    let h = content_hash(&[ENDPGM]);
    let cs: Vec<&String> = rows.iter().filter(|r| r.starts_with("NFRAME CS ")).collect();
    // gfx: 1 before + 2 in the window = 3 direct; acb: 1 direct + 1 indirect (4 direct, 1 indirect).
    assert_eq!(cs[0], "NFRAME CS total decoded=5 direct=4 indirect=1 programs=1 unhashed=0 recorded=0 refused=0", "{rows:?}");
    assert!(cs.iter().any(|r| **r == format!("NFRAME CS program={h:016x} readback=- direct=4 indirect=1")), "{cs:?}");
    assert!(rows.last().unwrap().starts_with("NFRAME WINDOW"));
    // The CS rows sit after the SKIP and NOTE rows and before the WINDOW row. NOTE rows (the FLIP mode census, `Skips::note_once`, rendered by
    // `render_rows` between SKIP and CS since cp4refuse) are not refusals; this stream's FLIPs carry mode 0, so one NOTE row precedes the CS rows.
    let first_cs = rows.iter().position(|r| r.starts_with("NFRAME CS ")).unwrap();
    assert!(rows[..first_cs].iter().all(|r| r.starts_with("NFRAME READ") || r.starts_with("NFRAME SKIP") || r.starts_with("NFRAME NOTE")));
    assert!(rows[..first_cs].iter().any(|r| r == "NFRAME NOTE name=flip_mode_unread:0"), "{rows:?}");
    super::reset_registry();
}

// -------------------------------------------------------------------------------------------
// Part 2: the consumer
// -------------------------------------------------------------------------------------------

const LOCAL: [u32; 3] = [64, 1, 1];
const RSRC2: u32 = (2 << 1) | (1 << 7);

struct OneStore(Option<CsProgram>);

impl ComputeStore for OneStore {
    fn compute(&self, _id: &ComputeId) -> Result<CsProgram, &'static str> {
        self.0.clone().ok_or(refusal::STORE_MISS)
    }
}

fn program(bindings: Vec<CsBinding>) -> CsProgram {
    CsProgram {
        object: ComputeObject {
            shader: Default::default(),
            set_layout: Default::default(),
            pipeline_layout: Default::default(),
            push: true,
            sgpr_pc: false,
            bindless: false,
            addresses: false,
            lod_stats: false,
            local_size: LOCAL,
        },
        bindings,
        rsrc2: RSRC2,
        rsrc1: RSRC1_BASELINE,
        // The program names v0 to v3: the allocation of VGPRS 0 (4 dwords encoded in wave64, 8 allocated) is enough.
        vgprs: Ok(rdna::vgprs::Extent { fixed: 4, relative: false }),
        uses: Ok(reguse::Uses::default()),
        denorm32_left: false,
        partial_tail: false,
    }
}

#[derive(Default)]
struct MemLog {
    settle: Option<Settle>,
    args: [u32; 3],
    reads: Vec<GuestRange>,
    writes: Vec<(u32, Tick, GuestRange)>,
}

struct MockMem(Arc<Mutex<MemLog>>);

impl GuestMem for MockMem {
    fn read(&mut self, r: GuestRange, out: &mut [u8]) -> Result<Gen, &'static str> {
        let mut g = self.0.lock();
        g.reads.push(r);
        for (i, w) in g.args.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        Ok(Gen(1))
    }

    fn settled(&self, _r: GuestRange) -> Settle {
        self.0.lock().settle.unwrap_or(Settle::Unknown(refusal::CPU_WRITE_UNKNOWN))
    }

    fn gpu_write(&mut self, q: u32, tick: Tick, r: GuestRange) {
        self.0.lock().writes.push((q, tick, r));
    }
}

struct MockCompletion(u64);

impl Completion for MockCompletion {
    fn complete_through(&self, _q: u32) -> u64 {
        self.0
    }
}

/// Resolves every resource to a buffer or image of its own index, with a guest range for buffers.
struct Resolves;

impl ResourceResolver for Resolves {
    fn resolve(&mut self, _at: &At, _regs: &Regs, _program: &CsProgram, b: &CsBinding) -> Result<Resolved, &'static str> {
        Ok(Resolved { res: b.res, kind: b.kind, handle: 100 + b.res as u64, offset: 0, size: 64, range: (b.kind == BindKind::Buffer).then_some(GuestRange { base: 0x1000 * (1 + b.res as u64), len: 64 }) })
    }
}

type Recorded = Arc<Mutex<Vec<([u32; 3], [u32; 3], Vec<u32>, usize, bool)>>>;

struct Records(Recorded, Result<Tick, &'static str>);

impl DispatchRecorder for Records {
    fn record(&mut self, r: &Recording<'_>) -> Result<Tick, &'static str> {
        self.0.lock().push((r.groups, r.start, r.user_data.to_vec(), r.bindings.len(), r.id.spec.wave64));
        self.1
    }
}

struct Parts {
    consumer: ComputeConsumer,
    mem: Arc<Mutex<MemLog>>,
    recorded: Recorded,
}

fn consumer(store: Option<CsProgram>, resolver: Box<dyn ResourceResolver>, completes: u64) -> Parts {
    let mem = Arc::new(Mutex::new(MemLog::default()));
    let recorded: Recorded = Default::default();
    let consumer = ComputeConsumer {
        store: Arc::new(OneStore(store)),
        mem: Box::new(MockMem(mem.clone())),
        completion: Arc::new(MockCompletion(completes)),
        resolver,
        recorder: Box::new(Records(recorded.clone(), Ok(Tick(7)))),
    };
    Parts { consumer, mem, recorded }
}

fn regs() -> Regs {
    let mut r = Regs::new();
    for k in 0..3 {
        r.set(Space::Sh, REG_NUM_THREAD_X + k, LOCAL[k as usize]);
    }
    r.set(Space::Sh, REG_RSRC2, RSRC2);
    r.set(Space::Sh, 0x212, RSRC1_BASELINE);
    r.set(Space::Sh, REG_USER_DATA, 0xAAAA);
    r.set(Space::Sh, REG_USER_DATA + 1, 0xBBBB);
    r.set(Space::Sh, REG_USER_DATA + 2, 0xCCCC);
    r
}

fn at() -> At {
    At { queue: 0x50, submit: 3, packet: BASE, seq: 9 }
}

fn direct_packet(groups: [u32; 3], initiator: u32) -> DispatchPacket {
    DispatchPacket { groups: Some(groups), indirect: None, initiator: initiator | INITIATOR_COMPUTE_SHADER_EN, predicated: false }
}

fn indirect_packet() -> DispatchPacket {
    DispatchPacket { groups: None, indirect: Some(GuestRange { base: BASE, len: 12 }), initiator: INITIATOR_COMPUTE_SHADER_EN, predicated: false }
}

const PROG: u64 = 0xABCD_EF01;

fn buffer(res: u32, writes: bool) -> CsBinding {
    CsBinding { res, kind: BindKind::Buffer, writes }
}

#[test]
fn cs_consumer_refuses_store_miss_while_the_store_has_no_compute() {
    let mut c = consumer(None, Box::new(Unresolved), 0);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &regs()), Verdict::Skip(refusal::STORE_MISS));
    // The default store is the one that has no compute form.
    assert_eq!(NoComputeStore.compute(&ComputeId { cs: std::num::NonZeroU64::new(PROG).unwrap(), spec: ComputeSpec { wave64: true } }).unwrap_err(), refusal::STORE_MISS);
    assert!(c.recorded.lock().is_empty());
}

#[test]
fn cs_consumer_refuses_buffers_until_lane_m_lands() {
    let mut c = consumer(Some(program(vec![buffer(0, false), buffer(1, true)])), Box::new(Unresolved), 0);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &regs()), Verdict::Skip(refusal::BUFFER_UNRESOLVED));
    let img = CsBinding { res: 0, kind: BindKind::Image, writes: false };
    let smp = CsBinding { res: 1, kind: BindKind::Sampler, writes: false };
    // This consumer keeps no ledger of what wrote an image: an image binding refuses as unproven contents.
    let mut c = consumer(Some(program(vec![img])), Box::new(Unresolved), 0);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &regs()), Verdict::Skip(crate::gpu::native_frame::issue::seam::hole::IMAGE_CONTENTS_UNPROVEN));
    let mut c = consumer(Some(program(vec![smp])), Box::new(Unresolved), 0);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &regs()), Verdict::Skip(refusal::SAMPLER_UNRESOLVED));
}

#[test]
fn cs_a_dispatch_with_an_image_binding_refuses_as_unproven_contents_before_any_buffer() {
    // This consumer keeps no ledger of what wrote an image: nothing proves its contents, whatever the program.
    let img = CsBinding { res: 4, kind: BindKind::Image, writes: false };
    let bindings = vec![buffer(0, false), img];
    for (mark, hash, _) in READBACK {
        let mut c = consumer(Some(program(bindings.clone())), Box::new(Unresolved), 0);
        let v = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), hash, &regs());
        assert_eq!(v, Verdict::Skip(crate::gpu::native_frame::issue::seam::hole::IMAGE_CONTENTS_UNPROVEN), "{mark}");
    }
    // Even a resolver that could bind it does not.
    let mut c = consumer(Some(program(bindings.clone())), Box::new(Resolves), 0);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &regs()), Verdict::Skip(crate::gpu::native_frame::issue::seam::hole::IMAGE_CONTENTS_UNPROVEN));
    // Where it must change nothing: a program with buffers only.
    let mut c = consumer(Some(program(vec![buffer(0, false), buffer(1, true)])), Box::new(Resolves), 0);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &regs()), Verdict::Done);
}

#[test]
fn cs_unknown_initiator_bits_and_registers_that_differ_from_the_header_refuse_by_name() {
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
    let bits = (1 << 8) | (1 << 9);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], bits | INITIATOR_W32), PROG, &regs()), Verdict::SkipDetail(refusal::INITIATOR_BITS_UNKNOWN, bits));
    // NUM_THREAD high half set: partial groups.
    let mut r = regs();
    r.set(Space::Sh, REG_NUM_THREAD_X + 1, 0x0001_0001);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Skip(refusal::PARTIAL_GROUP));
    // The live thread count or RSRC2 differs from the object's.
    let mut r = regs();
    r.set(Space::Sh, REG_NUM_THREAD_X, 32);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Skip(refusal::REGS_DIFFER_HEADER));
    let mut r = regs();
    r.set(Space::Sh, REG_RSRC2, RSRC2 | 1 << 20);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Skip(refusal::REGS_DIFFER_HEADER));
    // A header asking for more than 16 user dwords.
    let mut p = program(vec![]);
    p.rsrc2 = 17 << 1;
    let mut c = consumer(Some(p), Box::new(Resolves), 0);
    let mut r = regs();
    r.set(Space::Sh, REG_RSRC2, 17 << 1);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Skip(refusal::USER_SGPR_OVER_16));
    // A predicated dispatch is not run.
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
    let mut d = direct_packet([1, 1, 1], 0);
    d.predicated = true;
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &regs()), Verdict::Skip(refusal::PREDICATION_UNPROVEN));
    assert!(c.recorded.lock().is_empty());
}

/// The value COMPUTE_PGM_RSRC1 holds at every dispatch of the saved frames, VGPRS aside: FLOAT_MODE 192, DX10_CLAMP 1, MEM_ORDERED 1, the rest 0.
const RSRC1_BASELINE: u32 = (192 << 12) | (1 << 21) | (1 << 30);

/// A consumer with a program of no bindings, for the rules about registers and bits (rows R11).
fn plain() -> Parts {
    consumer(Some(program(vec![])), Box::new(Resolves), 0)
}

#[test]
fn cs_every_initiator_bit_is_accepted_or_refused_by_name_one_at_a_time() {
    // Rows pm4 379 to 392 and sh 186 to 198: COMPUTE_DISPATCH_INITIATOR bit by bit. Mesa gfx103.json names bits 0 to 6, 10, 11, 13 to 15 and
    // (RESERVED) 12. 0, 2, 5, 6, 10, 11, 13 and 15 are acted on or have no effect (`INITIATOR_*` docs); 1 needs the partial counts; 3 and 4 have no
    // effect on a program with no ordered-count instruction (this consumer reads no program: `ordered_append_program_unread`); 14 stays refused
    // as unknown, as do 7 to 9 (named by nothing), 12 and 16 to 31.
    let known = INITIATOR_USE_THREAD_DIMENSIONS
        | INITIATOR_W32
        | INITIATOR_COMPUTE_SHADER_EN
        | INITIATOR_ORDER_MODE
        | INITIATOR_PARTIAL_TG_EN
        | INITIATOR_FORCE_START_AT_000
        | INITIATOR_ORDERED_APPEND_ENBL
        | INITIATOR_ORDERED_APPEND_MODE
        | INITIATOR_TUNNEL_ENABLE
        | INITIATOR_SCALAR_L1_INV_VOL
        | INITIATOR_VECTOR_L1_INV_VOL
        | INITIATOR_RESERVED
        | INITIATOR_RESTORE;
    assert_eq!(INITIATOR_KNOWN, known);
    assert_eq!(known, 0xFC7F);
    for b in 0..32u32 {
        let mut c = plain();
        let mut d = direct_packet([1, 1, 1], 0);
        d.initiator = INITIATOR_COMPUTE_SHADER_EN | (1 << b);
        let v = c.consumer.dispatch(&at(), &d, PROG, &regs());
        if b == 1 {
            // PARTIAL_TG_EN with no partial count in any NUM_THREAD register: no source defines it.
            assert_eq!(v, Verdict::Skip(refusal::PARTIAL_TG_EN_WITHOUT_COUNTS));
            assert!(c.recorded.lock().is_empty());
        } else if b == 3 || b == 4 {
            assert_eq!(v, Verdict::Skip(refusal::ORDERED_APPEND_PROGRAM_UNREAD), "bit {b}");
            assert!(c.recorded.lock().is_empty(), "bit {b}");
        } else if known & (1 << b) != 0 {
            assert_eq!(v, Verdict::Done, "bit {b}");
            assert_eq!(c.recorded.lock().len(), 1, "bit {b}: 12 and 14 run as the dispatch without them");
        } else {
            assert_eq!(v, Verdict::SkipDetail(refusal::INITIATOR_BITS_UNKNOWN, 1 << b), "bit {b}");
            assert!(c.recorded.lock().is_empty(), "bit {b}");
        }
    }
    // Bits 12 (RESERVED) and 14 (RESTORE) are taken as no effect and counted (`launch_rule_notes`); 7 to 9 stay unknown, and every undefined bit at once is the detail.
    for (bit, row) in [(INITIATOR_RESERVED, crate::gpu::native_frame::images::name::DISPATCH_INITIATOR_RESERVED_INERT), (INITIATOR_RESTORE, crate::gpu::native_frame::images::name::DISPATCH_INITIATOR_RESTORE_INERT)] {
        let mut seen = Vec::new();
        launch_rule_notes(INITIATOR_COMPUTE_SHADER_EN | bit, &PartialTail::default(), false, |n| seen.push(n));
        assert_eq!(seen, vec![row]);
    }
    let mut none = Vec::new();
    launch_rule_notes(0x41, &PartialTail::default(), false, |n| none.push(n));
    assert!(none.is_empty(), "no bit, no note: {none:?}");
    assert_eq!(!known & 0xFFFF, (1 << 7) | (1 << 8) | (1 << 9));
    let mut c = plain();
    let mut d = direct_packet([1, 1, 1], 0);
    d.initiator = u32::MAX;
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &regs()), Verdict::SkipDetail(refusal::INITIATOR_BITS_UNKNOWN, !known));
    // PARTIAL_TG_EN with a partial count in a NUM_THREAD register reaches the partial-group rule (`partial_group`), as before.
    let mut c = plain();
    let mut r = regs();
    r.set(Space::Sh, REG_NUM_THREAD_X, LOCAL[0] | (3 << 16));
    let mut d = direct_packet([1, 1, 1], 0);
    d.initiator = INITIATOR_COMPUTE_SHADER_EN | INITIATOR_PARTIAL_TG_EN;
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &r), Verdict::Skip(refusal::PARTIAL_GROUP));
    // The two L1 invalidate bits change nothing: the dispatch is recorded as without them.
    let mut c = plain();
    let mut d = direct_packet([3, 2, 1], 0x41);
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &regs()), Verdict::Done);
    d.initiator = 0x41 | INITIATOR_SCALAR_L1_INV_VOL | INITIATOR_VECTOR_L1_INV_VOL;
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &regs()), Verdict::Done);
    let rec = c.recorded.lock();
    assert_eq!(rec.len(), 2);
    assert_eq!(rec[0], rec[1]);
}

#[test]
fn cs_a_dispatch_with_compute_shader_en_clear_launches_nothing_and_with_it_set_runs() {
    // Row sh 186 (COMPUTE_SHADER_EN): 1 is the dispatch itself, 0 launches no waves.
    let mut c = plain();
    let mut d = direct_packet([1, 1, 1], 0);
    d.initiator = 0;
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &regs()), Verdict::Done);
    d.initiator = INITIATOR_W32 | INITIATOR_ORDER_MODE | INITIATOR_USE_THREAD_DIMENSIONS;
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &regs()), Verdict::Done);
    assert!(c.recorded.lock().is_empty());
    assert!(c.mem.lock().writes.is_empty());
    // An undefined bit is named before the enable (the bits are the detail).
    d.initiator = 1 << 8;
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &regs()), Verdict::SkipDetail(refusal::INITIATOR_BITS_UNKNOWN, 1 << 8));
    // Where it must change nothing: the initiators of the saved frames, 0x41 and 0x61 and the indirect 0x41.
    for init in [0x41, 0x61, 0x41 | INITIATOR_W32] {
        d.initiator = init;
        assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &regs()), Verdict::Done, "{init:#x}");
    }
    assert_eq!(c.recorded.lock().len(), 3);
    assert_eq!(initiator_refusal(0x41), None);
    assert!(shader_en_clear_noop(0) && shader_en_clear_noop(INITIATOR_W32) && !shader_en_clear_noop(1) && !shader_en_clear_noop(1 << 8) && shader_en_clear_noop(INITIATOR_TUNNEL_ENABLE));
}

#[test]
fn cs_num_thread_partial_zero_passes_and_any_other_value_is_refused_partial_group() {
    // Rows sh 206, 208, 210 (COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL, bits 31:16).
    for k in 0..3u32 {
        for partial in [0u32, 1, 0x8000, 0xFFFF] {
            let mut c = plain();
            let mut r = regs();
            r.set(Space::Sh, REG_NUM_THREAD_X + k, LOCAL[k as usize] | (partial << 16));
            let v = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r);
            if partial == 0 {
                assert_eq!(v, Verdict::Done, "axis {k}");
            } else {
                assert_eq!(v, Verdict::Skip(refusal::PARTIAL_GROUP), "axis {k} partial {partial:#x}");
            }
        }
    }
}

/// `regs()` with one field of `f` set to `value` and the program object's RSRC2 following when the field is in it (a dispatch whose
/// RSRC2 differs from the object's is refused `cs_regs_differ_header` first).
fn with_field(f: &Field, value: u32) -> (Parts, Regs) {
    let mut r = regs();
    let word = (r.get(f.space, f.index) & !f.mask()) | ((value << f.lo) & f.mask());
    r.set(f.space, f.index, word);
    let mut p = program(vec![]);
    if f.space == Space::Sh && f.index == REG_RSRC2 {
        p.rsrc2 = word;
    }
    (consumer(Some(p), Box::new(Resolves), 0), r)
}

/// `regs()` with one field of `f` set to `value`; the program's own RSRC1 follows it when `follows` (the dispatch then runs the mode the
/// program was made for), else stays the saved frames' value.
fn with_program_field(f: &Field, value: u32, follows: bool) -> (Parts, Regs) {
    let mut r = regs();
    let word = (r.get(f.space, f.index) & !f.mask()) | ((value << f.lo) & f.mask());
    r.set(f.space, f.index, word);
    let mut p = program(vec![]);
    if follows {
        p.rsrc1 = word;
    }
    (consumer(Some(p), Box::new(Resolves), 0), r)
}

#[test]
fn cs_every_compute_register_field_follows_its_rule() {
    // Rows sh 211 to 289 and 718 to 768: every field of `FIELDS` with every class of value its rule names, through the consumer.
    for f in FIELDS {
        let top = if f.bits >= 32 { u32::MAX } else { (1u32 << f.bits) - 1 };
        let address = f.address();
        match f.rule {
            FieldRule::Undefined => {
                let (mut c, r) = with_field(f, 0);
                assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Done, "{} = 0", f.name);
                for v in [1, top, top >> 1, top & 0x5555_5555].into_iter().filter(|v| *v != 0) {
                    let (mut c, r) = with_field(f, v);
                    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::SkipDetail(refusal::REG_FIELD_UNDEFINED, address), "{} = {v:#x}", f.name);
                    assert!(c.recorded.lock().is_empty());
                }
            }
            FieldRule::Unmodeled(want) => {
                let (mut c, r) = with_field(f, want);
                assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Done, "{} = {want}", f.name);
                for v in [want ^ 1, want ^ top, 0, top].into_iter().filter(|v| *v != want) {
                    let (mut c, r) = with_field(f, v);
                    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::SkipDetail(refusal::REG_FIELD_UNMODELED, address), "{} = {v:#x}", f.name);
                    assert!(c.recorded.lock().is_empty());
                }
            }
            FieldRule::Program => {
                // Rows sh 220, 221, 222, 224: the dispatch's field must equal the program's own. Every value of the field passes when the
                // program holds it (the translation was made for it) and is refused `float_mode_differs_from_program` by name when
                // the program holds the saved frames' value and the field differs.
                let saved = (RSRC1_BASELINE & f.mask()) >> f.lo;
                for v in 0..=top.min(255) {
                    let (mut c, r) = with_program_field(f, v, true);
                    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Done, "{} = {v:#x} in both", f.name);
                    let (mut c, r) = with_program_field(f, v, false);
                    let got = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r);
                    if v == saved {
                        assert_eq!(got, Verdict::Done, "{} = {v:#x} saved value", f.name);
                    } else {
                        assert_eq!(got, Verdict::SkipDetail(refusal::FLOAT_MODE_DIFFERS, address), "{} = {v:#x}", f.name);
                        assert!(c.recorded.lock().is_empty());
                    }
                }
            }
            FieldRule::VgprAlloc => {
                // Row sh 229: the program fits the allocation, (VGPRS + 1) encoding granules (4 wave64, 8 wave32) rounded up to the
                // allocation granule (8, 16): exactly at its extent and not one past it.
                for wave64 in [true, false] {
                    for field in 0..=top {
                        let allocated = rdna::vgprs::Allocation::of_field(field, wave64).allocated;
                        for need in [0, 1, allocated - 1, allocated, allocated + 1, 256] {
                            let (mut c, r) = with_field(f, field);
                            let mut p = program(vec![]);
                            p.rsrc1 = r.get(Space::Sh, REG_RSRC1);
                            p.vgprs = Ok(rdna::vgprs::Extent { fixed: need, relative: false });
                            c.consumer.store = Arc::new(OneStore(Some(p)));
                            let d = direct_packet([1, 1, 1], if wave64 { 0 } else { INITIATOR_W32 });
                            let got = c.consumer.dispatch(&at(), &d, PROG, &r);
                            if need <= allocated {
                                assert_eq!(got, Verdict::Done, "VGPRS {field} wave64={wave64} extent {need}");
                            } else {
                                assert_eq!(got, Verdict::SkipDetail(refusal::VGPR_BEYOND_ALLOCATION, address), "VGPRS {field} wave64={wave64} extent {need}");
                                assert!(c.recorded.lock().is_empty());
                            }
                        }
                    }
                }
            }
            FieldRule::AtMost(max) => {
                for v in 0..=top {
                    let (mut c, r) = with_field(f, v);
                    let got = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r);
                    if v <= max {
                        assert_eq!(got, Verdict::Done, "{} = {v}", f.name);
                    } else {
                        assert_eq!(got, Verdict::SkipDetail(refusal::REG_FIELD_UNDEFINED, address), "{} = {v}", f.name);
                    }
                }
            }
            FieldRule::NoEffect | FieldRule::WaveOnly | FieldRule::NoEffectWithoutTrap | FieldRule::ProgramUse => {
                // Every value of the field leaves the launch exactly as the zero value does (an exception enable with TRAP_PRESENT clear:
                // the saved frames' RSRC2 has it clear; `cs_exception_enables_count_only_with_a_trap_handler` tests the set bit).
                let mut seen = Vec::new();
                for v in [0, 1, top, top >> 1, top & 0x5555_5555] {
                    let (mut c, r) = with_field(f, v);
                    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([3, 2, 1], 0), PROG, &r), Verdict::Done, "{} = {v:#x}", f.name);
                    let rec = c.recorded.lock();
                    assert_eq!(rec.len(), 1);
                    seen.push(format!("{:?}", rec[0]));
                }
                assert!(seen.windows(2).all(|w| w[0] == w[1]), "{}: {seen:?}", f.name);
            }
            FieldRule::Acted | FieldRule::Open => {}
        }
    }
}

/// Every value of COMPUTE_DISPATCH_TUNNEL.OFF_DELAY (10 bits) and IMMEDIATE (1 bit) leaves the launch exactly as 0 does, in each
/// field alone and in both, and the console's own default (0x4FF) is among them. (Rows sh-0288, sh-0289.)
#[test]
fn cs_dispatch_tunnel_every_value_of_both_fields_runs_the_dispatch_the_same() {
    let off = FIELDS.iter().find(|f| f.row == "sh-0289").unwrap();
    let imm = FIELDS.iter().find(|f| f.row == "sh-0288").unwrap();
    // (WaveOnly: the rule that takes every value, never reads the field and counts a nonzero one, `cs_wave_sizing_fields_take_every_value`.)
    assert_eq!((off.index, off.lo, off.bits, off.rule), (0x27D, 0, 10, FieldRule::WaveOnly));
    assert_eq!((imm.index, imm.lo, imm.bits, imm.rule), (0x27D, 10, 1, FieldRule::WaveOnly));
    assert_eq!(off.address(), 0xB9F4);
    let run = |word: u32| {
        let mut r = regs();
        r.set(Space::Sh, 0x27D, word);
        let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
        let v = c.consumer.dispatch(&at(), &direct_packet([3, 2, 1], 0), PROG, &r);
        let rec = c.recorded.lock();
        (v, rec.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>())
    };
    let zero = run(0);
    assert_eq!(zero.0, Verdict::Done);
    assert_eq!(zero.1.len(), 1);
    // All 2048 values of bits 10:0, and the register's other bits (the field table names none: a bit outside both fields is not read).
    for w in 0..=0x7FFu32 {
        assert_eq!(run(w), zero, "TUNNEL {w:#x}");
    }
    // The saved frames' state (the register 0) and the console default are the same verdict through `registers_refusal` too.
    let p = program(vec![]);
    for w in [0, 0x4FF, 0x7FF] {
        let mut r = regs();
        r.set(Space::Sh, 0x27D, w);
        assert_eq!(registers_refusal(&r, &p, true), None, "{w:#x}");
    }
}

/// The production state: a new queue (`Regs::fresh`) and a queue after ACB_RESET (`clear_sh`), with only the program, the thread counts and
/// the two RSRC words written, pass `regvalid::dispatch` (the proof) and `registers_refusal` (the field rules), and the dispatch reaches the
/// consumer. The test builds of `Regs::new` start proven and zero and never saw the console's SH defaults (the merge 72 fall).
#[test]
fn cs_a_dispatch_on_the_production_register_state_passes_the_proof_and_every_field_rule() {
    use crate::gpu::native_frame::regs::regvalid;
    let written = |mut r: Regs| {
        // The game's own writes: the program address, the thread counts, RSRC1 and RSRC2 (no user data: RSRC2 is 0 here).
        r.set(Space::Sh, REG_PGM_LO, 0x1234);
        r.set(Space::Sh, REG_PGM_LO + 1, 0);
        for k in 0..3 {
            r.set(Space::Sh, REG_NUM_THREAD_X + k, LOCAL[k as usize]);
        }
        r.set(Space::Sh, REG_RSRC1, RSRC1_BASELINE);
        r.set(Space::Sh, REG_RSRC2, 0);
        r
    };
    let mut p = program(vec![]);
    p.rsrc2 = 0;
    let fresh = Regs::fresh();
    let mut reset = Regs::fresh();
    reset.clear_sh();
    // A queue that was reset after it had written the game's registers, then wrote them again.
    let mut again = written(Regs::fresh());
    again.clear_sh();
    for (name, r) in [("fresh", fresh), ("after ACB_RESET", reset), ("reset, then written again", again)] {
        let r = written(r);
        assert_eq!(regvalid::dispatch(&r), Ok(()), "{name}: {:?}", regvalid::dispatch_missing(&r));
        assert_eq!(registers_refusal(&r, &p, true), None, "{name}");
        assert_eq!(registers_refusal(&r, &p, false), None, "{name} wave32");
        // The consumer takes it (through the field rules the production dispatch path runs).
        let mut c = consumer(Some(p.clone()), Box::new(Resolves), 0);
        assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Done, "{name}");
        assert_eq!(c.recorded.lock().len(), 1, "{name}");
    }
}

/// Every nonzero console default of the SH and UCONFIG files (`regvalid::console::fresh`, what a new queue holds; the ACB_RESET state is the
/// same list) met with every field rule of `FIELDS` on the baseline dispatch: none is refused. A default that met a refusing rule would refuse
/// every dispatch of a queue that never wrote the register (COMPUTE_DISPATCH_TUNNEL at 0x4FF did). Where it must change nothing: a register
/// the rules do not name (COMPUTE_DESTINATION_EN_SE0..3, RSRC3 and CHKSUM of the draw stages) is not read.
#[test]
fn every_nonzero_console_default_meets_the_compute_rules() {
    use crate::gpu::native_frame::regs::regvalid;
    let p = program(vec![]);
    let f = regvalid::console::fresh();
    assert_eq!(regvalid::acbreset::state().values, f.sh, "ACB_RESET restores the same SH list");
    let mut tested = 0;
    for &(i, v) in &f.sh {
        let mut r = regs();
        r.set(Space::Sh, u32::from(i), v);
        assert_eq!(registers_refusal(&r, &p, true), None, "SH {i:#x} default {v:#x}");
        tested += 1;
    }
    for &(i, v) in &f.uc {
        let mut r = regs();
        r.set(Space::Uc, u32::from(i), v);
        assert_eq!(registers_refusal(&r, &p, true), None, "UC {i:#x} default {v:#x}");
        tested += 1;
    }
    // Every default at once on the baseline: also none.
    let mut r = regs();
    for &(i, v) in &f.sh {
        r.set(Space::Sh, u32::from(i), v);
    }
    // (The baseline's own writes win over a default the game overwrites: RSRC1, RSRC2, the thread counts and the user data are not nonzero defaults.)
    assert_eq!(registers_refusal(&r, &p, true), None);
    assert!(tested >= 10, "{tested}");
    // The nonzero SH defaults are the ten named in the register list: the table covers the ones a dispatch reads and the rest are not read.
    let mut seen: Vec<u16> = f.sh.iter().map(|e| e.0).collect();
    seen.sort_unstable();
    assert_eq!(seen, [0x001, 0x007, 0x087, 0x100, 0x107, 0x216, 0x217, 0x219, 0x21A, 0x27D]);
}

#[test]
fn compute_register_rules_are_outside_the_context_clear_image() {
    use super::regs::regvalid;

    for f in FIELDS {
        assert!(matches!(f.space, Space::Sh | Space::Uc), "{} at {:#x}", f.name, f.address());
    }
    assert!(regvalid::CS_SH.iter().all(|entry| (0xB000..0xC000).contains(&entry.addr)));
    let p = program(vec![]);
    let mut r = regs();
    let proof = regvalid::dispatch(&r);
    assert_eq!(registers_refusal(&r, &p, true), None);
    r.clear_context();
    assert_eq!(registers_refusal(&r, &p, true), None);
    assert_eq!(regvalid::dispatch(&r), proof);
}

#[test]
fn cs_wave_sizing_fields_take_every_value_are_counted_and_the_saved_registers_count_nothing() {
    // Rows sh 211 to 289 (cgshdwavefields): a field that only sizes, places, paces or traces waves (`FieldRule::WaveOnly`, RDNA2 ISA 3.12) is
    // taken at every value, never changes the launch, and the census names it when nonzero. Where it must change nothing: the registers of
    // the saved frames carry none of them, so nothing is counted.
    assert_eq!(wave_only_nonzero(&regs()), Vec::<&str>::new());
    let mut n = 0;
    for f in FIELDS.iter().filter(|f| f.rule == FieldRule::WaveOnly) {
        n += 1;
        let top = if f.bits >= 32 { u32::MAX } else { (1u32 << f.bits) - 1 };
        let (mut c0, r0) = with_field(f, 0);
        assert_eq!(c0.consumer.dispatch(&at(), &direct_packet([3, 2, 1], 0), PROG, &r0), Verdict::Done, "{} = 0", f.name);
        assert!(wave_only_nonzero(&r0).is_empty(), "{}", f.name);
        let launch = format!("{:?}", c0.recorded.lock()[0]);
        for v in (0..f.bits.min(32)).map(|b| 1u32 << b).chain([top, top >> 1, top & 0x5555_5555]).filter(|v| *v != 0) {
            let (mut c, r) = with_field(f, v);
            assert_eq!(c.consumer.dispatch(&at(), &direct_packet([3, 2, 1], 0), PROG, &r), Verdict::Done, "{} = {v:#x}", f.name);
            assert_eq!(format!("{:?}", c.recorded.lock()[0]), launch, "{} = {v:#x}: the launch is the zero value's", f.name);
            assert_eq!(wave_only_nonzero(&r), vec![f.name], "{} = {v:#x} is counted by its own name", f.name);
        }
    }
    assert_eq!(n, 45, "the fields that size, place, pace or trace waves (WGP_MODE joined them)");
}

#[test]
fn cs_exception_enables_count_only_with_a_trap_handler_and_priv_and_the_rest_still_refuse() {
    // Rows sh 231, 232: RDNA2 ISA 3.10 (no trap handler: traps and exceptions are ignored). With TRAP_PRESENT (RSRC2 bit 6) clear every value
    // passes and is counted; with it set a nonzero value is refused `cs_reg_field_undefined` at the field's register. The program object's RSRC2
    // is the same word (a dispatch whose RSRC2 differs from the object's is refused `cs_regs_differ_header` first).
    let trap = rdna::translate::RSRC2_TRAP_PRESENT;
    for f in FIELDS.iter().filter(|f| f.rule == FieldRule::NoEffectWithoutTrap) {
        let top = if f.bits >= 32 { u32::MAX } else { (1u32 << f.bits) - 1 };
        for present in [false, true] {
            for v in (0..=top).take(128) {
                let word = RSRC2 | if present { trap } else { 0 } | (v << f.lo);
                let mut r = regs();
                r.set(Space::Sh, REG_RSRC2, word);
                let mut p = program(vec![]);
                p.rsrc2 = word;
                let mut c = consumer(Some(p), Box::new(Resolves), 0);
                let got = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r);
                if present && v != 0 {
                    assert_eq!(got, Verdict::SkipDetail(refusal::REG_FIELD_UNDEFINED, f.address()), "{} = {v:#x} with a trap handler", f.name);
                    assert!(c.recorded.lock().is_empty());
                } else {
                    assert_eq!(got, Verdict::Done, "{} = {v:#x} present {present}", f.name);
                }
                let counted = wave_only_nonzero(&r).contains(&f.name);
                assert_eq!(counted, !present && v != 0, "{} = {v:#x} present {present}", f.name);
            }
        }
    }
}

/// Rows sh-0227 PRIV, sh-0223 FWD_PROGRESS, sh-0234 SCRATCH_EN, sh-0276 SHARED_VGPR_CNT (`FieldRule::ProgramUse`): the value 1 passes for a
/// program whose code cannot see it and is refused by the rule's own name for one that can; 0 passes for every program (the game's value).
#[test]
fn cs_program_use_rules_priv_fwd_scratch_shared() {
    use reguse::Uses;
    let none = Uses::default();
    // (row, uses that make the field visible, the name, the detail address)
    let cases: [(&str, Uses, &str, u32); 5] = [
        ("sh-0227", Uses { names_ttmp: true, ..none }, refusal::PRIV_TRAP_HANDLER_MODE, 0xB848),
        ("sh-0227", Uses { reads_hw_state: true, ..none }, refusal::PRIV_TRAP_HANDLER_MODE, 0xB848),
        ("sh-0223", Uses { memory_read_loop: true, ..none }, refusal::FWD_PROGRESS_MEMORY_READ_LOOP, 0xB848),
        ("sh-0234", Uses { scratch_touched: true, ..none }, refusal::SCRATCH_OFFSET_READ, 0xB84C),
        ("sh-0276", none, refusal::SHARED_VGPR_REACHABLE, 0xB8A0),
    ];
    for (row, uses, name, addr) in cases {
        let f = FIELDS.iter().find(|f| f.row == row).unwrap();
        let top = f.mask() >> f.lo;
        for v in 0..=top {
            for visible in [false, true] {
                let (mut c, r) = with_field(f, v);
                let mut p = program(vec![]);
                p.rsrc2 = r.get(Space::Sh, REG_RSRC2);
                if row == "sh-0276" {
                    // SHARED_VGPR_CNT is visible only to a program that can index past its private VGPRs (M0-relative access).
                    p.vgprs = Ok(rdna::vgprs::Extent { fixed: 4, relative: visible });
                } else if visible {
                    p.uses = Ok(uses);
                }
                c.consumer.store = Arc::new(OneStore(Some(p)));
                let got = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r);
                if v != 0 && visible {
                    assert_eq!(got, Verdict::SkipDetail(name, addr), "{row} = {v} visible");
                    assert!(c.recorded.lock().is_empty());
                } else {
                    assert_eq!(got, Verdict::Done, "{row} = {v} visible {visible}");
                    assert_eq!(c.recorded.lock().len(), 1);
                }
            }
        }
    }
    // A program the scan could not read is refused by the scan's own name for the three code-dependent fields, never for SHARED_VGPR_CNT.
    for (row, addr) in [("sh-0227", 0xB848u32), ("sh-0223", 0xB848), ("sh-0234", 0xB84C)] {
        let f = FIELDS.iter().find(|f| f.row == row).unwrap();
        let (mut c, r) = with_field(f, 1);
        let mut p = program(vec![]);
        p.rsrc2 = r.get(Space::Sh, REG_RSRC2);
        p.uses = Err("program_use_decode_failed");
        c.consumer.store = Arc::new(OneStore(Some(p)));
        assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::SkipDetail("program_use_decode_failed", addr), "{row}");
    }
    let f = FIELDS.iter().find(|f| f.row == "sh-0276").unwrap();
    let (mut c, r) = with_field(f, 1);
    let mut p = program(vec![]);
    p.uses = Err("program_use_decode_failed");
    c.consumer.store = Arc::new(OneStore(Some(p)));
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Done);
    // The saved frames' words (all four fields zero) are never looked at: the same dispatch with every flag of the record set.
    let mut p = program(vec![]);
    p.uses = Ok(Uses { names_ttmp: true, reads_hw_state: true, scratch_touched: true, memory_read_loop: true, ..Default::default() });
    assert_eq!(registers_refusal(&regs(), &p, true), None);
    assert_eq!(program_use_refusal(&regs(), &p), None);
}

/// A source operand that is a trap temporary is refused whatever PRIV says (a launch gives TTMP0..15 no value, RDNA2 ISA 3.10, 3.12); a destination
/// operand is not (the write is ignored without PRIV and the translation drops it).
#[test]
fn cs_a_trap_temporary_read_is_refused_and_a_write_is_not() {
    use reguse::Uses;
    for (uses, refused) in [
        (Uses { ttmp_read: true, names_ttmp: true, ..Default::default() }, true),
        (Uses { ttmp_write: true, names_ttmp: true, ..Default::default() }, false),
        (Uses::default(), false),
    ] {
        let mut p = program(vec![]);
        p.uses = Ok(uses);
        let got = program_use_refusal(&regs(), &p);
        assert_eq!(got.map(|g| g.0), refused.then_some(refusal::TTMP_READ_UNPRIVILEGED));
        assert_eq!(registers_refusal(&regs(), &p, true).map(|g| g.0), refused.then_some(refusal::TTMP_READ_UNPRIVILEGED));
    }
}

/// Rows COMPUTE_DISPATCH_INITIATOR.PARTIAL_TG_EN and COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL (`whole_launch`): a partial count that
/// makes no partial group is the whole-group dispatch, a count that makes one is carried as the last group's thread counts (`Regs::tail`), and
/// every value no source defines is left to the consumer, which refuses it by name.
#[test]
fn cs_whole_launch_takes_a_partial_count_that_makes_no_partial_group() {
    let launch = |packet: DispatchPacket, r: &Regs| {
        let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
        let v = c.consumer.dispatch(&at(), &packet, PROG, r);
        let rec = format!("{:?}", c.recorded.lock());
        (v, rec)
    };
    let clean = launch(direct_packet([3, 2, 1], 0), &regs());
    assert_eq!(clean.0, Verdict::Done);
    let en = INITIATOR_PARTIAL_TG_EN;
    // The saved frames' words (no partial count anywhere): untouched, no copy of the register file.
    assert!(whole_launch(&Ok(direct_packet([3, 2, 1], 0)), &regs()).is_none());
    // PARTIAL_TG_EN with no count (covcomp4, best evidence `partial_count_zero_last_group_empty`): every axis' last group has no threads, one group less
    // on each, the bit dropped, the halves left clear.
    let (p, canonical) = whole_launch(&Ok(direct_packet([3, 2, 1], en)), &regs()).expect("PARTIAL_TG_EN with no count is a launch, not a refusal");
    assert_eq!(p.unwrap(), direct_packet([2, 1, 0], 0));
    assert_eq!(canonical.tail, PartialTail { empty_last: [true; 3], ..Default::default() });
    assert!(whole_launch(&Err(refusal::PACKET_SHORT), &regs()).is_none());
    // PARTIAL_TG_EN clear: the halves are not read (covcomp2: the bit is the enable; RADV writes the full count there). Any half is cleared from the
    // launch; one that is neither 0 nor the full count is counted (`inert_count`).
    for axis in 0..3usize {
        let full = LOCAL[axis];
        for count in [0u32, full, 1, full + 1, 0x7FFF, 0xFFFF] {
            let mut r = regs();
            r.set(Space::Sh, REG_NUM_THREAD_X + axis as u32, full | (count << 16));
            let packet = direct_packet([3, 2, 1], 0);
            let got = whole_launch(&Ok(packet), &r);
            if count == 0 {
                assert!(got.is_none(), "axis {axis}: no half, nothing to do");
                continue;
            }
            let (p, canonical) = got.unwrap_or_else(|| panic!("axis {axis} count {count:#x}"));
            assert_eq!(p.unwrap(), packet, "no initiator bit moves with the bit clear");
            assert_eq!(canonical.get(Space::Sh, REG_NUM_THREAD_X + axis as u32), full);
            assert_eq!(canonical.tail, PartialTail { counts: [0; 3], inert_count: count != full, ..Default::default() }, "axis {axis} count {count:#x}");
            assert_eq!(r.get(Space::Sh, REG_NUM_THREAD_X + axis as u32), full | (count << 16), "the reader's own registers are not touched");
            assert_eq!(launch(p.unwrap(), &canonical), clean, "axis {axis} count {count:#x}: the clean dispatch's launch");
        }
    }
    // PARTIAL_TG_EN set, every axis' count its full count: no partial group, the bit is dropped from the launch.
    let mut all = regs();
    for k in 0..3 {
        all.set(Space::Sh, REG_NUM_THREAD_X + k, LOCAL[k as usize] | (LOCAL[k as usize] << 16));
    }
    let (p, canonical) = whole_launch(&Ok(direct_packet([3, 2, 1], en)), &all).expect("every axis full");
    assert_eq!(p.unwrap(), direct_packet([3, 2, 1], 0));
    assert_eq!(canonical.tail, PartialTail::default());
    for k in 0..3 {
        assert_eq!(canonical.get(Space::Sh, REG_NUM_THREAD_X + k), LOCAL[k as usize]);
    }
    assert_eq!(launch(p.unwrap(), &canonical), clean);
    // A raw dispatch with the bit set and the counts is the consumer's `partial_group`, as before.
    assert_eq!(launch(direct_packet([3, 2, 1], en), &all).0, Verdict::Skip(refusal::PARTIAL_GROUP));
    for axis in 0..3u32 {
        let full = LOCAL[axis as usize];
        // Counts of 1 to the full count minus one are a real partial last group, carried; 0 and a count above the full count (no source) are not.
        for count in [0u32, 1, full - 1, full, full + 1, 0xFFFF] {
            let mut r = all.clone();
            r.set(Space::Sh, REG_NUM_THREAD_X + axis, full | (count << 16));
            let got = whole_launch(&Ok(direct_packet([3, 2, 1], en)), &r);
            if count > full {
                assert!(got.is_none(), "axis {axis} count {count}: above the full count no source defines the CP's result");
            } else if count == 0 {
                // A count of 0: this axis' last group has no threads (one group less on it), the other axes are whole.
                let (p, canonical) = got.unwrap_or_else(|| panic!("axis {axis} count 0"));
                let mut empty_last = [false; 3];
                empty_last[axis as usize] = true;
                assert_eq!(canonical.tail, PartialTail { empty_last, ..Default::default() }, "axis {axis}");
                let mut groups = [3u32, 2, 1];
                groups[axis as usize] -= 1;
                assert_eq!(p.unwrap(), direct_packet(groups, 0), "axis {axis}");
            } else {
                let (p, canonical) = got.unwrap_or_else(|| panic!("axis {axis} count {count}"));
                let mut counts = [0u32; 3];
                counts[axis as usize] = if count == full { 0 } else { count };
                assert_eq!(canonical.tail, PartialTail { counts, ..Default::default() }, "axis {axis} count {count}");
                assert_eq!(p.unwrap().initiator & en, 0);
                assert_eq!(canonical.get(Space::Sh, REG_NUM_THREAD_X + axis), full, "the halves are cleared");
                if counts != [0; 3] {
                    // This consumer (the M1 seam's) builds no launch: a partial last group stays refused there.
                    assert_eq!(launch(p.unwrap(), &canonical).0, Verdict::Skip(refusal::PARTIAL_GROUP), "axis {axis} count {count}");
                }
            }
        }
    }
    // USE_THREAD_DIMENSIONS: the last group of an axis has `dim mod full` threads (local 64 on X).
    let thread = INITIATOR_USE_THREAD_DIMENSIONS;
    for dim in [1u32, 63, 64, 65, 100, 128, 129, 1000] {
        let got = whole_launch(&Ok(direct_packet([dim, 3, 1], thread)), &regs());
        let rest = dim % 64;
        match got {
            None => assert_eq!(rest, 0, "dim {dim}: a whole last group needs no copy"),
            Some((p, canonical)) => {
                assert_ne!(rest, 0, "dim {dim}");
                assert_eq!(canonical.tail, PartialTail { counts: [rest, 0, 0], ..Default::default() }, "dim {dim}");
                assert_eq!(p.unwrap().initiator & thread, thread, "the dimensions stay in threads for `direct_launch`");
            }
        }
    }
    // Both: the dimension in threads decides (covcomp4, `thread_dimensions_decide_the_last_group`), so counts that agree and counts that do not give the
    // same last group, `dim mod full`, and the counts are not read (a zero or a count above the full count beside it changes nothing).
    let aligned = direct_packet([128, 3, 1], en | thread);
    let (packet, canonical) = whole_launch(&Ok(aligned), &regs()).expect("aligned thread dimensions");
    let packet = packet.unwrap();
    assert_eq!(packet.groups, aligned.groups);
    assert_eq!(packet.initiator & (en | thread), thread);
    assert_eq!(canonical.tail, PartialTail::default());
    assert!(whole_launch(&Ok(direct_packet([128, 3, 1], thread)), &regs()).is_none());
    let mut r = all.clone();
    r.set(Space::Sh, REG_NUM_THREAD_X, 64 | (36 << 16));
    let (_, canonical) = whole_launch(&Ok(direct_packet([100, 3, 1], en | thread)), &r).expect("agree");
    assert_eq!(canonical.tail.counts, [36, 0, 0]);
    let (_, canonical) = whole_launch(&Ok(direct_packet([101, 3, 1], en | thread)), &r).expect("disagree: the dimension decides");
    assert_eq!(canonical.tail, PartialTail { counts: [37, 0, 0], ..Default::default() });
    for half in [0u32, 65, 0xFFFF] {
        let mut odd = all.clone();
        odd.set(Space::Sh, REG_NUM_THREAD_X, 64 | (half << 16));
        let (_, canonical) = whole_launch(&Ok(direct_packet([101, 3, 1], en | thread)), &odd).expect("the dimension decides");
        assert_eq!(canonical.tail, PartialTail { counts: [37, 0, 0], ..Default::default() }, "half {half}");
    }
    // An indirect launch has dimensions only in GPU memory: PARTIAL_TG_EN counts apply to its last groups, its whole counts are the launch they were,
    // a count of 0 is an empty last group (the arguments job takes the group off), and with thread dimensions the device decides.
    let indirect = DispatchPacket { groups: None, indirect: Some(GuestRange { base: BASE, len: 12 }), initiator: INITIATOR_COMPUTE_SHADER_EN | en, predicated: false };
    assert!(whole_launch(&Ok(indirect), &r).is_some_and(|(p, c)| c.tail == PartialTail { counts: [36, 0, 0], ..Default::default() } && p.unwrap().groups.is_none()));
    assert!(whole_launch(&Ok(indirect), &all).is_some_and(|(p, c)| c.tail == PartialTail::default() && p.unwrap().initiator & en == 0));
    assert!(whole_launch(&Ok(indirect), &regs()).is_some_and(|(_, c)| c.tail == PartialTail { empty_last: [true; 3], ..Default::default() }));
    let indirect_threads = DispatchPacket { initiator: INITIATOR_COMPUTE_SHADER_EN | en | thread, ..indirect };
    assert!(whole_launch(&Ok(indirect_threads), &r).is_some_and(|(_, c)| c.tail == PartialTail { indirect_dims: true, ..Default::default() }));
}

/// Rows sh-0231 EXCP_EN, sh-0232 EXCP_EN_MSB: the header compare ignores the exception enables only where no trap handler is present
/// (RDNA2 ISA 3.10; `rsrc2_matches_header`), and every other bit, and both words with a trap handler, are compared whole.
#[test]
fn cs_rsrc2_header_compare_ignores_exception_enables_only_without_a_trap_handler() {
    let trap = rdna::translate::RSRC2_TRAP_PRESENT;
    for excp in [0u32, 1 << 24, 0x7F << 24, 3 << 13, (0x7F << 24) | (3 << 13), RSRC2_EXCP_BITS] {
        // The saved frames' header (no trap handler): any exception enables in force.
        assert!(rsrc2_matches_header(RSRC2 | excp, RSRC2), "{excp:#x}");
        assert!(rsrc2_matches_header(RSRC2, RSRC2 | excp), "{excp:#x}");
        // Another field still differs (user SGPRs, LDS size), and so does the trap bit alone.
        assert!(!rsrc2_matches_header((RSRC2 ^ 2) | excp, RSRC2), "{excp:#x}");
        assert!(!rsrc2_matches_header(RSRC2 | (1 << 15) | excp, RSRC2), "{excp:#x}");
        assert!(!rsrc2_matches_header(RSRC2 | trap | excp, RSRC2), "{excp:#x}");
        // A header with a trap handler: the whole word.
        assert_eq!(rsrc2_matches_header(RSRC2 | trap | excp, RSRC2 | trap), excp == 0, "{excp:#x}");
        // The consumer: the program runs under the different exception enables, and under a trap handler's differing ones it does not.
        let mut r = regs();
        r.set(Space::Sh, REG_RSRC2, RSRC2 | excp);
        let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
        assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Done, "{excp:#x}");
        let mut r = regs();
        r.set(Space::Sh, REG_RSRC2, RSRC2 | trap | excp);
        let mut p = program(vec![]);
        p.rsrc2 = RSRC2 | trap;
        let mut c = consumer(Some(p), Box::new(Resolves), 0);
        let got = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r);
        if excp == 0 {
            assert_eq!(got, Verdict::Done);
        } else {
            assert_eq!(got, Verdict::Skip(refusal::REGS_DIFFER_HEADER), "{excp:#x}");
        }
    }
    // Every bit of the mask is an exception enable: nothing the translation reads (user SGPRs 5:1, group ids 9:7, TG size 10, TIDIG 12:11,
    // LDS 23:15, trap 6) is inside it.
    assert_eq!(RSRC2_EXCP_BITS & ((0x1F << 1) | (7 << 7) | (1 << 10) | (3 << 11) | (0x1FF << 15) | rdna::translate::RSRC2_TRAP_PRESENT | 1), 0);
}

/// Rows sh-0230 WGP_MODE, sh-0225 MEM_ORDERED: both values pass with the same recorded launch.
#[test]
fn cs_wgp_mode_and_mem_ordered_take_both_values_with_one_launch() {
    let mut seen = Vec::new();
    for (row, bit) in [("sh-0230", 29u32), ("sh-0225", 30)] {
        let f = FIELDS.iter().find(|f| f.row == row).unwrap();
        assert_eq!(f.lo, bit);
        for v in [0, 1] {
            let (mut c, r) = with_field(f, v);
            assert_eq!(c.consumer.dispatch(&at(), &direct_packet([3, 2, 1], 0), PROG, &r), Verdict::Done, "{row} = {v}");
            let rec = c.recorded.lock();
            seen.push(format!("{:?}", rec[0]));
        }
        assert!(seen.windows(2).all(|w| w[0] == w[1]), "{row}: {seen:?}");
    }
}

#[test]
fn cs_a_program_the_vgpr_pass_could_not_size_is_refused_by_the_passs_name_and_a_relative_one_is_bounded_by_the_allocation() {
    // Row sh 229 and gap-0007: an M0-relative program (`Extent::relative`) passes on its explicit base registers, as any program does,
    // and its reach past them is the allocation's; a program the pass could not size is refused by the pass's own name.
    let run = |vgprs: Result<rdna::vgprs::Extent, &'static str>, field: u32| {
        let mut p = program(vec![]);
        p.vgprs = vgprs;
        let mut r = regs();
        r.set(Space::Sh, REG_RSRC1, RSRC1_BASELINE | field);
        p.rsrc1 = r.get(Space::Sh, REG_RSRC1);
        let mut c = consumer(Some(p), Box::new(Resolves), 0);
        c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r)
    };
    let relative = |fixed| Ok(rdna::vgprs::Extent { fixed, relative: true });
    assert_eq!(run(relative(8), 1), Verdict::Done, "bases v0..v7 inside (1 + 1) * 4 = 8");
    assert_eq!(run(relative(9), 1), Verdict::SkipDetail(refusal::VGPR_BEYOND_ALLOCATION, 0xB848), "a base v8 is outside 8");
    // VGPRS 0 encodes 4 and allocates 8 (wave64): bases up to v7 are inside the allocation, v8 is outside.
    assert_eq!(run(relative(8), 0), Verdict::Done, "VGPRS 0 allocates 8: bases v0..v7 inside");
    assert_eq!(run(relative(9), 0), Verdict::SkipDetail(refusal::VGPR_BEYOND_ALLOCATION, 0xB848), "a base v8 is outside 8");
    for name in ["vgpr_unknown_opcode", "vgpr_decode_failed", "vgpr_operand_past_v255", "vgpr_width_unlisted"] {
        assert_eq!(run(Err(name), 63), Verdict::SkipDetail(name, 0xB848), "{name}");
    }
}

#[test]
fn vgpr_replay_seals_only_the_selected_record_when_dispatch_checks_its_allocation() {
    use ash::vk::{self, Handle};
    use crate::seal_audit::translation_replay::{Capture, StoreVgprInputs};
    use rdna::seal::{Outcome, WitnessBatch};

    use super::issue::allwhy::what_if::{Off, Policy};
    type OffInputs = <Off as Policy>::StoreVgprs;
    assert_eq!(std::mem::size_of::<OffInputs>(), 0);
    let mut records = StoreVgprInputs::default();
    let offer = crate::gpu::offer_modes::Modes::NONE.digest_bits();
    let mut capture = Capture::default();
    let mut batch = WitnessBatch::default();
    let mut r = regs();
    let pass_words = [0x7e02_0300, ENDPGM]; // V_MOV_B32 v1, v0.
    let fail_words = [0x7e03_fe80, 0xc808_0001, ENDPGM]; // Reserved VOP1 precedes VINTRP.
    let mut pass = program(vec![]);
    pass.object.shader = vk::ShaderEXT::from_raw(1);
    pass.vgprs = rdna::vgprs::vgpr_extent_bounded_words(&pass_words).map_err(|r| r.name);
    let mut fail = pass.clone();
    fail.object.shader = vk::ShaderEXT::from_raw(2);
    fail.vgprs = rdna::vgprs::vgpr_extent_bounded_words(&fail_words).map_err(|r| r.name);
    assert_eq!(pass.vgprs.unwrap().fixed, 2);
    assert_eq!(fail.vgprs, Err("vgpr_unknown_opcode"));
    let pass_id = 0x8111_2233_4455_6677;
    let fail_id = 0x8222_3344_5566_7788;
    records.insert(pass_id, pass.object.shader, &pass_words);
    records.insert(fail_id, fail.object.shader, &fail_words);

    // An earlier RSRC1 float-mode refusal must not start the sizing evaluation.
    r.set(Space::Sh, REG_RSRC1, RSRC1_BASELINE ^ (1 << 12));
    let blocked = At { seq: 1, ..at() };
    assert!(registers_refusal(&r, &fail, false).is_some());
    assert_eq!(
        registers_refusal_what_if(&r, &fail, false, blocked, || offer, &records, &mut capture, &mut batch),
        registers_refusal(&r, &fail, false),
    );
    assert_eq!(batch.events().count(), 0);
    r.set(Space::Sh, REG_RSRC1, RSRC1_BASELINE);

    for (seq, selected, id, outcome, expected) in [
        (2, &pass, pass_id, Outcome::Pass, None),
        (3, &fail, fail_id, Outcome::Fail, Some(("vgpr_unknown_opcode", 0xB848))),
    ] {
        let command = At { seq, ..at() };
        assert_eq!(registers_refusal(&r, selected, false), expected);
        assert_eq!(
            registers_refusal_what_if(&r, selected, false, command, || offer, &records, &mut capture, &mut batch),
            expected,
        );
        assert!(batch.events().any(|(witness, _, input)| {
            input.occurrence.command == command.cmd() && input.occurrence.generation == id
                && input.device_offer == offer && input.row.check == "site.0f7ce1a1b1b7.1"
                && witness.outcome() == outcome && witness.consumption() == "vgpr.sizing.consume"
        }));
    }
    assert!(batch.events().all(|(witness, _, _)| witness.branch() != "vgpr.interp_opcode.pass"));
    let committed = batch.events().count();
    let unrecorded = program(vec![]);
    for selected in [&pass, &unrecorded] {
        assert_eq!(
            registers_refusal_what_if(&r, selected, false, at(), || offer, &records, &mut capture, &mut batch),
            registers_refusal(&r, selected, false),
        );
    }
    assert_eq!(batch.events().count(), committed);
    let mut report = String::new();
    capture.report(&batch, &mut report);
    assert!(report.contains("vgpr.unknown_opcode.pass outcome=Pass"), "{report}");
    assert!(report.contains("vgpr.unknown_opcode.fail outcome=Fail"), "{report}");
    assert!(report.contains("rejected=0"), "{report}");
}

#[test]
fn cs_a_relative_program_runs_only_under_the_allocation_it_was_translated_for() {
    // Row sh 229: the translation of an M0-relative access range checks the index against the allocation of the program's own header
    // (`Spec::vgprs`), so the VGPRS in force must be that one; a program without such an access does not read its allocation, so any
    // VGPRS that holds its registers passes (the fit rule above).
    let run = |relative: bool, header: u32, in_force: u32| {
        let mut p = program(vec![]);
        p.vgprs = Ok(rdna::vgprs::Extent { fixed: 4, relative });
        p.rsrc1 = RSRC1_BASELINE | header;
        let mut r = regs();
        r.set(Space::Sh, REG_RSRC1, RSRC1_BASELINE | in_force);
        let mut c = consumer(Some(p), Box::new(Resolves), 0);
        let verdict = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r);
        (verdict, c.recorded.lock().len())
    };
    for header in [0, 1, 7, 63] {
        for in_force in [0, 1, 7, 63] {
            let (verdict, recorded) = run(true, header, in_force);
            if header == in_force {
                assert_eq!((verdict, recorded), (Verdict::Done, 1), "header {header} in force {in_force}");
            } else {
                assert_eq!((verdict, recorded), (Verdict::SkipDetail(refusal::VGPR_ALLOCATION_DIFFERS, 0xB848), 0), "header {header} in force {in_force}");
            }
            // The control: the same dispatch of a program with no relative access is not asked for the same allocation.
            assert_eq!(run(false, header, in_force), (Verdict::Done, 1), "plain: header {header} in force {in_force}");
        }
    }
}

#[test]
fn cs_the_compute_register_table_names_each_row_once_and_the_baseline_passes() {
    // Where it must change nothing: the registers of the saved frames (RSRC1 baseline, every other field 0) pass, with the rows' fields
    // all named once. The row ids are the coverage list's notes [sh-NNNN].
    let mut rows: Vec<&str> = FIELDS.iter().map(|f| f.row).collect();
    rows.sort_unstable();
    rows.dedup();
    // 101 fields; USER_ACCUM_0 to _3 share one row (sh-0275).
    assert_eq!(FIELDS.len(), 101);
    assert_eq!(rows.len(), 98);
    let p = program(vec![]);
    assert_eq!(registers_refusal(&regs(), &p, true), None);
    let mut r = Regs::new();
    r.set(Space::Sh, REG_RSRC2, RSRC2);
    assert_eq!(registers_refusal(&r, &p, true), Some((refusal::FLOAT_MODE_DIFFERS, 0xB848)), "an RSRC1 of 0 differs from the program's own mode");
    // MEM_ORDERED 0 (bit 30, not a float field) is no longer refused: it changes nothing a program reads.
    let mut r = regs();
    r.set(Space::Sh, REG_RSRC1, RSRC1_BASELINE & !(1 << 30));
    let mut q = program(vec![]);
    q.rsrc1 = RSRC1_BASELINE & !(1 << 30);
    assert_eq!(registers_refusal(&r, &q, true), None);
    // Two program-use fields refused at once: the first in table order is the detail (RSRC1 FWD_PROGRESS before RSRC3 SHARED_VGPR_CNT).
    let mut q = program(vec![]);
    q.rsrc1 = RSRC1_BASELINE | 1 << 31;
    q.uses = Ok(reguse::Uses { memory_read_loop: true, ..Default::default() });
    q.vgprs = Ok(rdna::vgprs::Extent { fixed: 4, relative: true });
    let mut r = regs();
    r.set(Space::Sh, 0x212, RSRC1_BASELINE | 1 << 31);
    r.set(Space::Sh, 0x228, 1);
    assert_eq!(registers_refusal(&r, &q, true), Some((refusal::FWD_PROGRESS_MEMORY_READ_LOOP, 0xB848)));
    r.set(Space::Sh, 0x212, RSRC1_BASELINE);
    assert_eq!(registers_refusal(&r, &q, true), Some((refusal::SHARED_VGPR_REACHABLE, 0xB8A0)));
    // The sizing fields that only paced waves no longer refuse, however many are set at once.
    let mut r = regs();
    for f in FIELDS.iter().filter(|f| f.rule == FieldRule::WaveOnly) {
        r.set(Space::Sh, f.index, r.get(Space::Sh, f.index) | f.mask());
    }
    assert_eq!(registers_refusal(&r, &p, true), None);
    // The register words of a GDS field, set in the UCONFIG space, are never looked at.
    let mut r = regs();
    for f in FIELDS.iter().filter(|f| f.space == Space::Uc) {
        r.set(Space::Uc, f.index, u32::MAX);
    }
    assert_eq!(registers_refusal(&r, &p, true), None);
}

#[test]
fn cs_user_sgpr_count_zero_to_sixteen_is_read_and_above_sixteen_is_refused() {
    // Row sh 241 (COMPUTE_PGM_RSRC2.USER_SGPR, bits 5:1): the count of user-data dwords the launch hands the program.
    let f = FIELDS.iter().find(|f| f.row == "sh-0241").unwrap();
    for n in 0..=31u32 {
        let (mut c, r) = with_field(f, n);
        let v = c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r);
        if n <= MAX_USER_SGPRS {
            assert_eq!(v, Verdict::Done, "{n}");
            assert_eq!(c.recorded.lock()[0].2.len(), n as usize, "{n}");
        } else {
            assert_eq!(v, Verdict::Skip(refusal::USER_SGPR_OVER_16), "{n}");
        }
    }
}

#[test]
fn cs_tidig_comp_cnt_zero_one_two_seed_one_two_three_axes_and_three_is_refused() {
    // Row sh 239 (COMPUTE_PGM_RSRC2.TIDIG_COMP_CNT, bits 12:11): RDNA2 ISA 3.12.2 and the LLVM table name 0, 1 and 2 only.
    let tid = |c: u32| {
        let mut r = regs();
        r.set(Space::Sh, REG_RSRC2, RSRC2 | (c << 11));
        tid_seeds(&r).tid_max
    };
    assert_eq!(tid(0), [Some(63), None, None]);
    assert_eq!(tid(1), [Some(63), Some(0), None]);
    assert_eq!(tid(2), [Some(63), Some(0), Some(0)]);
    // 3 is not defined: the launch is refused before the analysis could claim only X.
    let f = FIELDS.iter().find(|f| f.row == "sh-0239").unwrap();
    let (mut c, r) = with_field(f, 3);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::SkipDetail(refusal::REG_FIELD_UNDEFINED, 0xB84C));
    for v in 0..=2 {
        let (mut c, r) = with_field(f, v);
        assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &r), Verdict::Done, "{v}");
    }
}

#[test]
fn cs_a_t_sharp_type_that_names_no_image_dimension_is_refused_image_type_unknown() {
    // Row proof 81: word 3 bits 31:28 (RDNA2 ISA T# TYPE): 8 to 15 name a dimension (`ImageDim::from_type`), 0 to 7 name none.
    for ty in 0..16u32 {
        let t = crate::gpu::desc::Tsharp::decode(&[0, 56 << 20, 0, ty << 28, 0, 0, 0, 0]);
        let got = image_spec(&t);
        if ty >= 8 {
            assert!(got.is_ok(), "type {ty}");
        } else {
            assert_eq!(got, Err(refusal::IMAGE_TYPE_UNKNOWN), "type {ty}");
        }
    }
}

#[test]
fn cs_a_pointer_with_bits_63_to_48_set_is_refused_and_one_below_them_is_taken_as_it_is() {
    // Row proof 139: the RDNA2 ISA defines no address for an `s_load` base with bits 63:48 set (`Guest::ptr_addr`).
    use super::guest::pointer_address;
    assert_eq!(pointer_address(0x0000_FFFF_FFFF_FFFF).map_err(|w| w.verdict), Ok(0x0000_FFFF_FFFF_FFFF));
    assert_eq!(pointer_address(0).map_err(|w| w.verdict), Ok(0));
    for v in [1u64 << 48, 0x8000_0000_0000_0000, 0x0010_0000_0000_1000, 0xFFFF_0000_0000_1000, 0xFFFE_8000_0000_1000] {
        let e = pointer_address(v).unwrap_err();
        assert_eq!((e.verdict, e.addr), (refusal::POINTER_HIGH_BITS, Some(v)));
    }
    // The canonical form (bits 63:48 all set, bit 47 set: amdgpu's sign-extended 48-bit GPU VA) is the address in bits 47:0.
    assert_eq!(pointer_address(0xFFFF_8000_0000_1000).map_err(|w| w.verdict), Ok(0x8000_0000_1000));
    assert_eq!(pointer_address(u64::MAX).map_err(|w| w.verdict), Ok(0xFFFF_FFFF_FFFF));
}

#[test]
fn cs_a_direct_dispatch_is_recorded_with_its_user_data_start_and_wave_size() {
    let mut c = consumer(Some(program(vec![buffer(0, false), buffer(1, true)])), Box::new(Resolves), 0);
    let r = regs();
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([3, 2, 1], 0), PROG, &r), Verdict::Done);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([3, 2, 1], INITIATOR_W32), PROG, &r), Verdict::Done);
    let rec = c.recorded.lock();
    // RSRC2 says 2 user dwords; COMPUTE_START is zero (a nonzero start is `direct_launch`'s).
    assert_eq!(rec[0], ([3, 2, 1], [0, 0, 0], vec![0xAAAA, 0xBBBB], 2, true));
    assert!(!rec[1].4, "CS_W32_EN set: not wave64");
    // The write is declared to the memory contract at the tick the recorder returned: only for the buffer it stores to.
    let mem = c.mem.lock();
    let w = &mem.writes;
    assert_eq!(w.len(), 2);
    assert_eq!(w[0], (0x50, Tick(7), GuestRange { base: 0x2000, len: 64 }));
}

#[test]
fn cs_a_direct_dispatch_with_a_start_launches_from_the_base_with_the_end_minus_start() {
    // RADV: with a start the packet's DIM are end values; Vulkan: WorkgroupId in [baseGroup, baseGroup + groupCount).
    let run = |start: [u32; 3], dim: [u32; 3], initiator: u32| {
        let mut c = consumer(Some(program(vec![buffer(0, false), buffer(1, true)])), Box::new(Resolves), 0);
        let mut r = regs();
        for k in 0..3 {
            r.set(Space::Sh, REG_START_X + k, start[k as usize]);
        }
        let v = c.consumer.dispatch(&at(), &direct_packet(dim, initiator), PROG, &r);
        let rec: Vec<_> = c.recorded.lock().iter().map(|r| (r.0, r.1)).collect();
        let writes = c.mem.lock().writes.len();
        (v, rec, writes)
    };
    // START (2, 1, 0), DIM (5, 3, 1): base (2, 1, 0), count (3, 2, 1).
    let (v, rec, writes) = run([2, 1, 0], [5, 3, 1], 0x41);
    assert_eq!((v, rec, writes), (Verdict::Done, vec![([3, 2, 1], [2, 1, 0])], 1));
    // Each axis alone, and a full-width start with a full-width end.
    assert_eq!(run([1, 0, 0], [3, 2, 1], 0x41).1, vec![([2, 2, 1], [1, 0, 0])]);
    assert_eq!(run([0, 5, 0], [3, 7, 1], 0x41).1, vec![([3, 2, 1], [0, 5, 0])]);
    assert_eq!(run([0, 0, 7], [3, 2, 9], 0x41).1, vec![([3, 2, 2], [0, 0, 7])]);
    assert_eq!(run([0xFFFF_FFFE, 0, 0], [0xFFFF_FFFF, 1, 1], 0x41).1, vec![([1, 1, 1], [0xFFFF_FFFE, 0, 0])]);
    // USE_THREAD_DIMENSIONS: START and DIM are threads (group size 64, 1, 1): base 128 / 64 = 2, end ceil(320 / 64) = 5.
    let (v, rec, _) = run([128, 1, 0], [320, 3, 1], 0x61);
    assert_eq!((v, rec), (Verdict::Done, vec![([3, 2, 1], [2, 1, 0])]));
    // A DIM that is not a whole group rounds the end up; a START that is not a whole group is refused by name.
    assert_eq!(run([64, 0, 0], [129, 1, 1], 0x61).1, vec![([2, 1, 1], [1, 0, 0])]);
    let (v, rec, writes) = run([65, 0, 0], [320, 1, 1], 0x61);
    assert_eq!((v, rec, writes), (Verdict::Skip(refusal::DISPATCH_START_NOT_GROUP_ALIGNED), vec![], 0));
    // FORCE_START_AT_000 (bit 2): base 0 and DIM are counts, whatever START holds.
    let (v, rec, _) = run([2, 1, 0], [5, 3, 1], 0x41 | INITIATOR_FORCE_START_AT_000);
    assert_eq!((v, rec), (Verdict::Done, vec![([5, 3, 1], [0, 0, 0])]));
    assert_eq!(run([128, 1, 0], [320, 3, 1], 0x61 | INITIATOR_FORCE_START_AT_000).1, vec![([5, 3, 1], [0, 0, 0])]);
    // DIM below START on any axis launches nothing (and nothing is written); DIM equal to START is zero groups, also nothing.
    for (start, dim) in [([4, 0, 0], [3, 1, 1]), ([0, 4, 0], [3, 3, 1]), ([0, 0, 2], [3, 1, 1]), ([2, 1, 0], [2, 3, 1])] {
        let (v, rec, writes) = run(start, dim, 0x41);
        assert_eq!((v, rec, writes), (Verdict::Done, vec![], 0), "{start:?} {dim:?}");
    }
    // Where it must change nothing: START zero is the plain launch, with or without FORCE_START_AT_000.
    assert_eq!(run([0; 3], [3, 2, 1], 0x41).1, vec![([3, 2, 1], [0; 3])]);
    assert_eq!(run([0; 3], [3, 2, 1], 0x41 | INITIATOR_FORCE_START_AT_000).1, vec![([3, 2, 1], [0; 3])]);
    // An indirect dispatch with a start is refused by name, with FORCE_START_AT_000 it launches from the origin.
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
    c.mem.lock().settle = Some(Settle::Proven(Gen(2)));
    c.mem.lock().args = [7, 8, 9];
    let mut r = regs();
    r.set(Space::Sh, REG_START_X, 2);
    assert_eq!(c.consumer.dispatch(&at(), &indirect_packet(), PROG, &r), Verdict::Skip(refusal::INDIRECT_DISPATCH_START_OFFSET));
    let mut d = indirect_packet();
    d.initiator |= INITIATOR_FORCE_START_AT_000;
    assert_eq!(c.consumer.dispatch(&at(), &d, PROG, &r), Verdict::Done);
    assert_eq!(c.recorded.lock()[0].0, [7, 8, 9]);
}

#[test]
fn cs_direct_launch_is_the_one_rule_for_every_form_with_the_device_limit() {
    let l = |dim, start, init, local, max| direct_launch(dim, start, init, local, max);
    let big = [65535; 3];
    let r = l([5, 3, 1], [2, 1, 0], 0x41, [64, 1, 1], big).unwrap();
    assert_eq!((r.base, r.end, r.count, r.past_end), ([2, 1, 0], [5, 3, 1], [3, 2, 1], false));
    let r = l([320, 3, 1], [128, 1, 0], 0x61, [64, 1, 1], big).unwrap();
    assert_eq!((r.base, r.end, r.count, r.whole_threads), ([2, 1, 0], [5, 3, 1], [3, 2, 1], true));
    assert!(!l([321, 3, 1], [0; 3], 0x61, [64, 1, 1], big).unwrap().whole_threads);
    // Vulkan valid usage of vkCmdDispatchBase: baseGroup < max and groupCount <= max - baseGroup.
    assert_eq!(l([65535, 1, 1], [1, 0, 0], 0x41, [64, 1, 1], big).unwrap().count, [65534, 1, 1]);
    assert_eq!(l([65536, 1, 1], [1, 0, 0], 0x41, [64, 1, 1], big), Err(refusal::DISPATCH_BASE_OVER_LIMIT));
    assert_eq!(l([70000, 1, 1], [65535, 0, 0], 0x41, [64, 1, 1], big), Err(refusal::DISPATCH_BASE_OVER_LIMIT));
    assert_eq!(l([1, 70000, 1], [0, 1, 0], 0x41, [64, 1, 1], big), Err(refusal::DISPATCH_BASE_OVER_LIMIT));
    // No base: the launch keeps the checks it always had (none here).
    assert_eq!(l([70000, 1, 1], [0; 3], 0x41, [64, 1, 1], big).unwrap().count, [70000, 1, 1]);
    // A launch past its start names nothing over a limit.
    assert!(l([1, 1, 1], [70000, 0, 0], 0x41, [64, 1, 1], big).unwrap().past_end);
}

#[test]
fn cs_use_thread_dimensions_converts_threads_to_groups_and_zero_groups_record_nothing() {
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([129, 3, 1], INITIATOR_USE_THREAD_DIMENSIONS), PROG, &regs()), Verdict::Done);
    assert_eq!(c.recorded.lock()[0].0, [3, 3, 1], "ceil(129 / 64), ceil(3 / 1), ceil(1 / 1)");
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([0, 1, 1], 0), PROG, &regs()), Verdict::Done);
    assert_eq!(c.recorded.lock().len(), 1, "a dispatch of zero groups is a no-op");
}

#[test]
fn cs_indirect_arguments_the_gpu_writes_are_read_only_when_their_writer_is_complete() {
    // Writer not complete: refused, nothing read.
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 4);
    c.mem.lock().settle = Some(Settle::Pending { q: 0x50, tick: Tick(5) });
    assert_eq!(c.consumer.dispatch(&at(), &indirect_packet(), PROG, &regs()), Verdict::Skip(refusal::DESC_GPU_WRITTEN_LOAD));
    assert!(c.mem.lock().reads.is_empty());
    // Complete through its tick: read, and the groups are the arguments.
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 5);
    {
        let mut m = c.mem.lock();
        m.settle = Some(Settle::Pending { q: 0x50, tick: Tick(5) });
        m.args = [7, 8, 9];
    }
    assert_eq!(c.consumer.dispatch(&at(), &indirect_packet(), PROG, &regs()), Verdict::Done);
    assert_eq!(c.recorded.lock()[0].0, [7, 8, 9]);
    assert_eq!(c.mem.lock().reads, vec![GuestRange { base: BASE, len: 12 }]);
    // Proven (no GPU writer): read.
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
    {
        let mut m = c.mem.lock();
        m.settle = Some(Settle::Proven(Gen(2)));
        m.args = [1, 1, 2];
    }
    assert_eq!(c.consumer.dispatch(&at(), &indirect_packet(), PROG, &regs()), Verdict::Done);
    // Unknown (no lane M yet): refused by the name the memory contract gives.
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
    assert_eq!(c.consumer.dispatch(&at(), &indirect_packet(), PROG, &regs()), Verdict::Skip(refusal::CPU_WRITE_UNKNOWN));
    let mut c = consumer(Some(program(vec![])), Box::new(Resolves), 0);
    c.mem.lock().settle = Some(Settle::Unknown("guest_fault"));
    assert_eq!(c.consumer.dispatch(&at(), &indirect_packet(), PROG, &regs()), Verdict::Skip("guest_fault"));
}

#[test]
fn cs_a_recorder_refusal_is_the_dispatchs_refusal_and_declares_no_write() {
    let mut c = consumer(Some(program(vec![buffer(0, true)])), Box::new(Resolves), 0);
    c.consumer.recorder = Box::new(Records(c.recorded.clone(), Err("queue_not_recording")));
    assert_eq!(c.consumer.dispatch(&at(), &direct_packet([1, 1, 1], 0), PROG, &regs()), Verdict::Skip("queue_not_recording"));
    assert!(c.mem.lock().writes.is_empty());
}

#[test]
fn cs_the_book_offers_identified_dispatches_to_the_consumer_and_counts_its_verdicts() {
    let mut rig = Rig::new();
    let a = rig.program(&[ENDPGM], 1);
    let ghost = rig.place(&[ENDPGM]);
    // The default consumer: no compute store, no memory, nothing resolves.
    let c = consumer(None, Box::new(Unresolved), 0);
    rig.reader.cs.as_mut().unwrap().sink = Some(Box::new(c.consumer));
    rig.run(&cat(&[set_program(a), direct(), direct(), indirect_cq(), pkt(op::DISPATCH_DIRECT, &[1, 1]), set_program(ghost), direct()]));
    let p = rig.pending();
    assert_eq!(p.recorded, 0);
    assert_eq!(p.refused[&(refusal::STORE_MISS, NO_DETAIL)], 3);
    assert_eq!(p.refused[&(refusal::PGM_UNREGISTERED, NO_DETAIL)], 1);
    assert_eq!(p.refused[&(refusal::PACKET_SHORT, NO_DETAIL)], 1);
    // Decoded = recorded + refused, and the rows say so.
    let rows = p.rows();
    assert!(rows[0].contains("decoded=5 ") && rows[0].contains("recorded=0 refused=5"), "{}", rows[0]);
    assert!(rows.contains(&"NFRAME SKIP class=dispatch by=compute name=store_miss count=3".to_string()), "{rows:?}");
}

// -------------------------------------------------------------------------------------------
// Strict, and the old behaviour
// -------------------------------------------------------------------------------------------

#[test]
fn cs_no_old_core_function_runs_in_the_lane() {
    // The lane's code (comments and the test file excluded) names no old-core module.
    let code: String = include_str!("compute.rs").lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
    for needle in ["cp::", "exec::", "gpu::exec", "shaders::", "precompile", "gfx_key", "pcache", "native_pass", "fe2", "core2::", "program_hash", "program_local", "guest_readable"] {
        assert!(!code.contains(needle), "compute.rs uses {needle}");
    }
    // The border table items reach the lane through `bordertable.rs`, which names `native_pass` only as `rres_sampler`: that module is shared native
    // code (a pure S# decode and a frozen map of the engine's own samplers; `source_wall.rs` lists it as a shared helper), and its code names no
    // old-core part (cp, exec, pipeline cache, shader store, core2, handover, span, packet, resident). Both facts are checked here, so a later
    // edit that pulls the old core into the module the lane reaches fails this guard.
    let code_of = |text: &str| -> String { text.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n") };
    let border = include_str!("bordertable.rs");
    let border = code_of(&border[..border.find("#[cfg(test)]").unwrap()]);
    assert_eq!(border.matches("native_pass").count(), border.matches("native_pass::rres_sampler").count(), "bordertable.rs names a native_pass part beside rres_sampler");
    let sampler = include_str!("../native_pass/rres_sampler.rs");
    let sampler = code_of(&sampler[..sampler.find("\nmod tests {").unwrap()]);
    for needle in ["cp::", "exec::", "gpu::exec", "shaders::", "precompile", "gfx_key", "pcache", "fe2", "core2::", "oldcore", "handover", "span::", "packet::", "resident::"] {
        assert!(!sampler.contains(needle), "rres_sampler.rs uses {needle}");
    }
    // The only outside reads are the HLE shader registry and the host's memory.
    assert!(code.contains("hle::libs::agc::shader_registrations"));
    // The reader's compute path calls only this lane.
    let reader: String = include_str!("reader.rs").lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
    for needle in ["shaders::", "precompile", "gfx_key", "exec::"] {
        assert!(!reader.contains(needle), "reader.rs uses {needle}");
    }
}

#[test]
fn cs_the_selector_off_path_keeps_the_old_core_untouched() {
    // Unset, nothing here runs: the compute book is installed only by the native worker.
    assert!(!super::enabled_by(None));
    let m = include_str!("mod.rs");
    assert_eq!(m.matches("compute::ComputeBook::live()").count(), 1);
    let worker = &m[m.find("pub(super) fn worker(").unwrap()..];
    assert!(worker.contains("compute::ComputeBook::live()"));
    // gpu/mod.rs gained nothing for this lane. Its `native_frame::` lines are the selector's own, each named here: the import-lifetime router
    // (`imports_may_cover`, which sends a native boot to the live windows and every other boot to the old registry), the shutdown that skips the
    // old core's measurement release, the queue start's choice of worker (`let native` and the native spawn), the submit gate with the host's
    // admitted intake, and status_ex. A line more, or one of these in another shape, fails.
    let gpu_mod = include_str!("../mod.rs");
    let lines: Vec<&str> = gpu_mod.lines().map(str::trim).filter(|l| l.contains("native_frame::")).collect();
    let selector_lines = [
        "import_coverage(native_frame::selected(), base, len, native_frame::live::windows_may_cover, exec::imports_may_cover)",
        "if !native_frame::selected() {",
        "let native = native_frame::selected();",
        ".spawn(move || native_frame::worker(q, &name)).expect(\"native GPU queue thread\");",
        "if native_frame::selected() {",
        "native_frame::runtime_host::services::admit(|| native_frame::intake(queue_id, buffers));",
        "let native = native_frame::selected();",
    ];
    assert_eq!(lines, selector_lines, "gpu/mod.rs names native_frame beyond the selector");
    assert!(!gpu_mod.contains("native_frame::compute"));
    // Negative control: the router's selector-off arm is the old registry alone, and the native arm never asks it.
    assert!(gpu_mod.contains("if native { windows(base, len) } else { previous(base, len) }"));
    // The old registry's one reach into the native lane is the live windows, which are empty until the native worker installs them.
    let exec = include_str!("../exec.rs").replace("\r\n", "\n");
    let exec = &exec[exec.find("pub(crate) fn imports_may_cover(").unwrap()..];
    assert!(exec[..exec.find("\n}\n").unwrap()].contains("super::native_frame::live::windows_may_cover(base, len)"));
    let live = include_str!("live.rs").replace("\r\n", "\n");
    let live = &live[live.find("pub fn windows_may_cover(").unwrap()..];
    assert!(live[..live.find("\n}\n").unwrap()].contains("LIVE_WINDOWS.get().is_some_and("));
    // Selector values: only `1` selects; the empty string, `0` and an unset variable leave the old core in charge.
    assert!(super::enabled_by(Some("1")));
    for off in [None, Some(""), Some("0"), Some("true"), Some("11")] {
        assert!(!super::enabled_by(off), "{off:?}");
    }
}

#[test]
fn cs_the_seven_readback_programs_hash_to_their_names_from_a_kept_code_file() {
    // `DS_CS_CODE_FILE`: the old store's code file (records of [hash u64, words u32, words...]). Unset: skipped.
    let Some(path) = std::env::var_os("DS_CS_CODE_FILE") else { return };
    let b = std::fs::read(path).expect("the code file");
    let mut seen = std::collections::HashSet::new();
    let mut at = 0;
    while at + 12 <= b.len() {
        let h = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let n = u32::from_le_bytes(b[at + 8..at + 12].try_into().unwrap()) as usize;
        let end = at + 12 + 4 * n;
        if end > b.len() {
            at += 4;
            continue;
        }
        if let Some(mark) = readback_mark(h) {
            let words: Vec<u32> = b[at + 12..end].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            // The kept words are the program's extent: the native extent and hash give the registered hash back.
            assert_eq!(program_extent(&words), Ok(words.len()), "{mark}");
            assert_eq!(content_hash(&words), h, "{mark}");
            seen.insert(mark);
        }
        at = end;
    }
    assert_eq!(seen.len(), 7, "{seen:?}");
}

// -------------------------------------------------------------------------------------------
// M1: the consumer on the seam (`SeamCompute`), with fakes for the arena, recorder, image store,
// store, slots and device
// -------------------------------------------------------------------------------------------

pub(super) mod seam_consumer {
    use super::super::issue::allwhy;
    use super::super::bindless::{TableExtent, TableLayout};
    use super::super::guest::Guest;
    use super::super::issue::seam::fakes::{HoleList, OneRun};
    use super::super::issue::seam::{
        Arena, BufRef, Ctx, DispatchConsumer, GraphicsKey, GraphicsProgram, ImageStore, Io, Recorder, ShaderStore, Surface, Use, hole,
    };
    use super::*;
    use ash::vk::{self, Handle};
    use crate::gpu::native_frame::prtpics::policy::{Off as PicturesOff, Policy as PicturePolicy};
    use crate::gpu::native_pass::rres_sampler::SampleUses;
    use rdna::translate as tr;
    use rdna::translate::{ImageDim, NumClass, ResSpec};
    use crate::gpu::native_frame::lodfeed::name as refusal_name;

    // The zero page of the address-mode reads: its place in the recorded stream (lane ex1fixedbufte).
    mod fixedbuf_order;

    #[path = "../../issue/allwhy/what_if/wifcomp_dispatch_witnesses.rs"]
    pub(in crate::gpu::native_frame) mod dispatch_witnesses;

    const MEM: u64 = 0x4_0000_0000;
    /// Reader: s_load_dwordx4 s[4:7], s[0:1], 0; s_load_dword s8, s[0:1], 0x10; buffer_load_dword v1, v0, s[4:7].
    const READER: [u32; 9] = [0xf4080100, 0xfa000000, 0xf4000200, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040208, 0xbf810000];
    /// Writer: s_load_dwordx4 s[4:7], s[0:1], 0; buffer_store_dword v1, v0, s[4:7].
    const WRITER: [u32; 6] = [0xf4080100, 0xfa000000, 0xbf8cc07f, 0xe0701000, 0x80010100, 0xbf810000];
    const READER_AT: u64 = MEM;
    const WRITER_AT: u64 = MEM + 0x400;
    const TABLE: u64 = MEM + 0x1000;
    const BUFFER: u64 = MEM + 0x2000;
    const ARGS: u64 = MEM + 0x3000;

    #[path = "../../readinplace_dispatch_tests.rs"]
    mod readinplace_dispatch_tests;

    #[path = "../../covunk_dispatch_tests.rs"]
    mod covunk_dispatch_tests;

    fn hash_of(words: &[u32]) -> u64 {
        content_hash(&words[..program_extent(words).unwrap()])
    }

    fn put(bytes: &mut [u8], at: u64, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            let o = (at - MEM) as usize + 4 * i;
            bytes[o..o + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    /// A V# of a raw buffer (no stride, bytes counted, no range check swizzle).
    fn vsharp(base: u64, bytes: u32) -> [u32; 4] {
        [base as u32, (base >> 32) as u32 & 0xFFFF, bytes, 3 << 28 | 4 << 12]
    }

    fn memory(holes: Vec<(GuestRange, String)>) -> OneRun {
        let mut bytes = vec![0u8; 0x4000];
        put(&mut bytes, READER_AT, &READER);
        put(&mut bytes, WRITER_AT, &WRITER);
        // The reader's table: its V#, then a data dword at +0x10.
        put(&mut bytes, TABLE, &vsharp(BUFFER, 64));
        put(&mut bytes, TABLE + 0x10, &[0x1234]);
        // The writer's table (at +0x800): a V# over the reader's table.
        put(&mut bytes, TABLE + 0x800, &vsharp(TABLE, 0x100));
        OneRun { base: MEM, bytes, save_holes: holes }
    }

    fn replay_resource(kind: rdna::analysis::ResKind, dwords: Vec<rdna::analysis::Prov>) -> rdna::analysis::Resource {
        rdna::analysis::Resource {
            kind, dwords, written: false, read: true, formatted: false, atomic: false,
            table: None, extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0,
            proven_soffset: 0, scalar: false,
        }
    }

    #[test]
    fn replay_compute_uses_every_tsharp_type_and_format_and_independent_sgpr_proof() {
        use super::super::resolve::Src;
        use rdna::analysis::{Plan, Prov, ResKind};
        use ReplayResourceSpec::{Device, Known, Refused};
        let mut t = rig(vec![]);
        let mut regs = Regs::unwritten();
        regs.set(Space::Sh, REG_RSRC2, 18);
        let mut texel = replay_resource(ResKind::Buffer, (0..4).map(Prov::User).collect());
        texel.formatted = true;
        let plan = Plan { resources: vec![
            texel,
            replay_resource(ResKind::Image, (1..=8).map(Prov::User).collect()),
            replay_resource(ResKind::Sampler, vec![]),
            replay_resource(ResKind::Global, vec![]),
        ], ..Plan::default() };
        let cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
        let cases = (0..16).flat_map(|ty| [6, 7].map(|layers| (ty, 56, layers)))
            .chain((0..512).map(|format| (9, format, 1)));
        for (ty, format, layers) in cases {
            let words = [0x1000, format << 20, 0, ty << 28, layers - 1, 0, 0, 0];
            for (i, word) in words.into_iter().enumerate() {
                regs.set(Space::Sh, REG_USER_DATA + 1 + i as u32, word);
            }
            let specs = t.c.what_if_resource_specs(&at(), &regs, &cx, &plan);
            assert_eq!(specs, [
                Known(ResSpec::Buffer { format: tr::FORMAT_NATIVE, dst_sel: 0 }),
                image_spec(&crate::gpu::desc::Tsharp::decode(&words)).map_or_else(Refused, Known),
                Known(ResSpec::Sampler), Known(ResSpec::Global),
            ], "TYPE={ty}, FORMAT={format}, layers={layers}");
        }
        regs.unprove_range(Space::Sh, REG_USER_DATA + 2, 1);
        let specs = t.c.what_if_resource_specs(&at(), &regs, &cx, &plan);
        let words = [0x1000, 511 << 20, 0, 9 << 28, 0, 0, 0, 0];
        let mut expected = words.map(|word| Ok(Src::Known(word)));
        expected[1] = Err("compute_descriptor_user_sgpr_unproved");
        assert_eq!(specs[1], Device(vec![expected]));
        assert_eq!(specs[0], Known(ResSpec::Buffer { format: tr::FORMAT_NATIVE, dst_sel: 0 }));
    }

    #[test]
    fn replay_compute_keeps_gpu_written_tsharp_words_as_native_chains() {
        use rdna::analysis::{Plan, Prov, Ptr, ResKind};
        use super::super::resolve::{Chain, Op, Src};
        let mut t = rig(vec![]);
        let mut regs = Regs::unwritten();
        regs.set(Space::Sh, REG_RSRC2, 4);
        regs.set(Space::Sh, REG_USER_DATA, TABLE as u32);
        regs.set(Space::Sh, REG_USER_DATA + 1, (TABLE >> 32) as u32);
        let words = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        put(&mut t.arena.bytes, TABLE, &words);
        let image = replay_resource(ResKind::Image, (0..8)
            .map(|i| Prov::Mem(Ptr::User(0), 4 * i)).collect());
        let plan = Plan { resources: vec![image], ..Plan::default() };
        let cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes },
            &mut t.images, &t.store, &mut t.unrun);
        let known = image_spec(&crate::gpu::desc::Tsharp::decode(&words)).unwrap();
        assert_eq!(t.c.what_if_resource_specs(&at(), &regs, &cx, &plan), [ReplayResourceSpec::Known(known)]);
        struct WithWriter<'a>(&'a OneRun);
        impl Arena for WithWriter<'_> {
            fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
                self.0.locate(range)
            }
            fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
                self.0.read(range, out)
            }
            fn save_hole(&self, range: GuestRange) -> Option<&str> {
                self.0.save_hole(range)
            }
            fn gpu_written(&self, range: GuestRange) -> bool {
                range.base < TABLE + 16 && range.base + range.len > TABLE + 12
            }
        }
        let arena = WithWriter(&t.arena);
        let cx = Ctx::replay(Io { arena: &arena, rec: &mut t.rec, holes: &mut t.holes },
            &mut t.images, &t.store, &mut t.unrun);
        let mut sources = words.map(|word| Ok(Src::Known(word)));
        sources[3] = Ok(Src::Chain(Chain { base: TABLE, ops: vec![Op::Deref32(12)] }));
        assert_eq!(t.c.what_if_resource_specs(&at(), &regs, &cx, &plan),
            [ReplayResourceSpec::Device(vec![sources])]);
    }

    #[test]
    fn replay_compute_table_uses_its_first_captured_entry_and_names_an_unrun_writer() {
        use super::super::resolve::Src;
        use rdna::analysis::{Plan, Prov, ResKind};
        use ReplayResourceSpec::{Device, Known};
        let _device = crate::gpu::offer_modes::test_scope::without_device();
        let mut t = rig(vec![]);
        let words = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        put(&mut t.arena.bytes, TABLE, &words);
        let later = [0x1000, 56 << 20, 0, 10 << 28, 0, 0, 0, 0];
        put(&mut t.arena.bytes, TABLE + 32, &later);
        let mut partial = words.map(|word| Ok(Src::Known(word)));
        partial[0] = Err(refusal::UNRUN_WRITER_READ);
        let mut table = replay_resource(ResKind::ImageTable, vsharp(TABLE, 64).into_iter().map(Prov::Const).collect());
        table.table = Some(0);
        let mut plan = Plan { resources: vec![table], ..Plan::default() };
        plan.table_grids.insert(0, 0);
        let regs = Regs::unwritten();
        for (written, expected) in [
            (false, Known(image_spec(&crate::gpu::desc::Tsharp::decode(&words)).unwrap())),
            (true, Device(vec![partial, later.map(|word| Ok(Src::Known(word)))])),
        ] {
            if written {
                t.unrun.note(GuestRange { base: TABLE, len: 4 });
            }
            let cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            assert_eq!(t.c.what_if_resource_specs(&at(), &regs, &cx, &plan), [expected]);
        }
    }

    /// Records what it is told; a read back answers with `back` (and `patch`: (byte offset, word) after it). The
    /// buffer ranges go through the recorder's own hazard rule, so `hazards.barriers` is the barriers it would record.
    #[derive(Default)]
    struct LogRec {
        log: Vec<String>,
        back: [u32; 3],
        patch: Vec<(usize, u32)>,
        /// (offset, words) of each `cp_write`.
        cp_writes: Vec<(u64, usize)>,
        recording_error: Option<&'static str>,
        read_error: Option<&'static str>,
        hazards: super::super::issue::barrier::Hazards,
    }

    impl Recorder for LogRec {
        fn failed(&self) -> Option<&'static str> {
            self.recording_error
        }
        fn cmd(&mut self) -> vk::CommandBuffer {
            vk::CommandBuffer::null()
        }
        fn buffer_use(&mut self, b: BufRef, u: Use) {
            self.log.push(format!("buffer {:#x}+{:#x} {u:?}", b.offset, b.len));
            self.hazards.note(b.buffer.as_raw(), b.offset, b.offset + b.len, u);
        }
        fn image_use(&mut self, image: vk::Image, _aspect: vk::ImageAspectFlags, u: Use) {
            self.log.push(format!("image {} {u:?}", image.as_raw()));
        }
        fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> {
            self.cp_writes.push((dst.offset, words.len()));
            Ok(())
        }
        fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> {
            Ok(())
        }
        fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> {
            self.log.push(format!("fill {:#x}+{:#x} {value}", dst.offset, dst.len));
            self.hazards.note(dst.buffer.as_raw(), dst.offset, dst.offset + dst.len, Use::TransferDst);
            Ok(())
        }
        fn read_back(&mut self, src: BufRef, out: &mut [u8]) -> Result<(), &'static str> {
            self.log.push(format!("read_back {:#x}+{:#x}", src.offset, src.len));
            if let Some(why) = self.read_error {
                return Err(why);
            }
            for (i, w) in self.back.iter().enumerate() {
                out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
            }
            for (at, w) in &self.patch {
                out[*at..*at + 4].copy_from_slice(&w.to_le_bytes());
            }
            Ok(())
        }
    }

    #[derive(Default)]
    struct Imgs {
        textures: Vec<([u32; 8], bool)>,
        survey_sampler_caps: Option<crate::gpu::native_pass::rres_sampler::SamplerCaps>,
        samplers: Vec<[u32; 4]>,
        /// The T#s a command that was not recorded would have stored through.
        unrun_stores: Vec<[u32; 8]>,
        /// The buffers the dispatch told the store it bound by an arena run (`ImageStore::note_arena_runs`).
        arena_runs: u32,
        /// The compute launch rows the dispatches counted (`ImageStore::note_compute_launch`).
        launch_notes: Vec<&'static str>,
    }

    impl ImageStore for Imgs {
        fn note_arena_runs(&mut self, n: u32) {
            self.arena_runs += n;
        }
        fn survey_sampler_compare(&self, words: &[u32; 4], compare: bool, uses: SampleUses) -> Option<&'static str> {
            use crate::gpu::native_pass::rres_sampler::{decode_for, refusal_name};
            let Some(caps) = self.survey_sampler_caps else {
                return compare.then_some("compare_sampler_unsupported");
            };
            decode_for(*words, compare, caps, uses).err().map(refusal_name)
        }
        fn sampler_compare(&mut self, words: &[u32; 4], compare: bool, uses: SampleUses) -> Result<vk::Sampler, &'static str> {
            if compare && *words != super::super::bindless::EMPTY_TABLE_COMPARE_SAMPLER {
                return Err("compare_sampler_unsupported");
            }
            self.sampler_used(words, uses)
        }
        fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
            self.textures.push((*t, write));
            // A NULL stand-in of an unbound resource: no image, as the image store answers it (covdesc2t4).
            if let Some(null) = crate::gpu::native_frame::images::null_stand_in(t)? {
                return Ok(null);
            }
            Ok(Surface {
                base: (t[0] as u64) << 8,
                image: vk::Image::from_raw(70),
                view: vk::ImageView::from_raw(80),
                format: vk::Format::R8G8B8A8_UNORM,
                extent: vk::Extent3D { width: 4, height: 4, depth: 1 },
                aspect: vk::ImageAspectFlags::COLOR,
                image_aspect: vk::ImageAspectFlags::COLOR,
            })
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            self.samplers.push(*s);
            Ok(vk::Sampler::from_raw(90))
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
        fn unrun_texture_write(&mut self, tsharp: &[u32; 8]) {
            self.unrun_stores.push(*tsharp);
        }
        fn note_compute_launch(&mut self, row: &'static str) {
            self.launch_notes.push(row);
        }
    }

    #[derive(Default)]
    struct Store(HashMap<u64, CsProgram>);

    impl ComputeStore for Store {
        fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
            self.0.get(&id.cs.get()).cloned().ok_or(refusal::STORE_MISS)
        }
    }

    impl ShaderStore for Store {
        fn graphics(&self, _key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
            Err(hole::STORE_MISS)
        }

        fn observe_compute(&self, id: &ComputeId, _: ComputeLookup<'_>) -> Result<CsProgram, &'static str> {
            self.compute(id)
        }
    }

    #[derive(Default)]
    struct Slots(HashMap<u64, ComputeSlots>);

    impl ComputeSlotSource for Slots {
        fn slots(&self, id: &ComputeId) -> Result<ComputeSlots, &'static str> {
            self.0.get(&id.cs.get()).cloned().ok_or(refusal::STORE_MISS)
        }
    }

    #[derive(Debug, Default, PartialEq)]
    struct GpuLog {
        blocks: Vec<Vec<u32>>,
        runs: Vec<(Vec<Desc>, Launch)>,
        storage_range: Option<u64>,
        null_storage: Option<bool>,
        /// The bindless table as the fake has it: the slot of each (view, layout) or sampler, and how many slots it made
        /// (each is one descriptor write).
        slots: HashMap<(u64, i32, u32), u32>,
        slot_writes: u32,
        /// (binding, layout, purpose) of each request, `bind_table` calls, and the ring pushes (seq, address).
        requests: Vec<(u32, i32, crate::gpu::native_frame::bindless::Purpose)>,
        binds: u32,
        pushes: Vec<(u32, u64)>,
        /// The descriptor checks recorded before a command (`CsGpu::resolve`): each call's jobs.
        resolved: Vec<Vec<crate::gpu::native_frame::resolve::Job>>,
        /// The next free byte of the fake indirect ring.
        args_at: u64,
        upload_error: Option<&'static str>,
        dispatch_error: Option<&'static str>,
        deny_null_storage: bool,
        /// The LOD feedback's device side as the fake gives it (`CsGpu::lod_feed`: the buffer's address, whether the device offers it), where a
        /// dispatch stands to the LOD_STATS packet (`lod_point`), and the taints of the interval a dispatch was told (`lod_note`).
        lod_feed: (u64, bool),
        lod_point: Option<(usize, u64)>,
        lod_notes: Vec<(&'static str, Option<(usize, u64)>)>,
    }

    impl GpuLog {
        fn slot(&mut self, view: u64, layout: i32, binding: u32, purpose: crate::gpu::native_frame::bindless::Purpose) -> crate::gpu::native_frame::bindless::Slot {
            self.requests.push((binding, layout, purpose));
            let next = self.slots.len() as u32 + 1;
            let writes = &mut self.slot_writes;
            let index = *self.slots.entry((view, layout, binding)).or_insert_with(|| {
                *writes += 1;
                next
            });
            crate::gpu::native_frame::bindless::Slot { binding, index }
        }
    }

    struct FakeGpu(Arc<Mutex<GpuLog>>);

    impl CsGpu for FakeGpu {
        fn storage_align(&self) -> u64 {
            256
        }
        fn max_range(&self) -> u64 {
            self.0.lock().storage_range.unwrap_or(1 << 28)
        }
        fn null_storage(&self) -> bool {
            let gpu = self.0.lock();
            !gpu.deny_null_storage && gpu.null_storage.unwrap_or(true)
        }
        fn lod_point(&self) -> Option<(usize, u64)> {
            self.0.lock().lod_point
        }
        fn lod_feed(&self) -> (u64, bool) {
            self.0.lock().lod_feed
        }
        fn lod_note(&self, why: &'static str, at: Option<(usize, u64)>) {
            self.0.lock().lod_notes.push((why, at));
        }
        fn upload(&mut self, _cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
            let mut g = self.0.lock();
            if let Some(why) = g.upload_error { return Err(why); }
            g.blocks.push(words.to_vec());
            Ok((vk::Buffer::from_raw(50), 0x100 * g.blocks.len() as u64))
        }
        fn dispatch(&mut self, _cb: vk::CommandBuffer, _object: &ComputeObject, descs: &[Desc], launch: Launch) -> Result<(), &'static str> {
            let mut g = self.0.lock();
            if let Some(why) = g.dispatch_error { return Err(why); }
            g.runs.push((descs.to_vec(), launch));
            Ok(())
        }
        fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
            Ok(vk::Buffer::from_raw(60))
        }
        fn reset(&mut self) {}
        fn bind_table(&mut self, _cb: vk::CommandBuffer, _object: &ComputeObject, _recording: u64) {
            self.0.lock().binds += 1;
        }
        fn push_fixed(&mut self, _cb: vk::CommandBuffer, _object: &ComputeObject, seq: u32, _queue: u32, ring: u64, _gate: u64, _sgpr: u64) {
            self.0.lock().pushes.push((seq, ring));
        }
        fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
            Ok(0x4_0000_0000 + buffer.as_raw())
        }
        fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
            let mut g = self.0.lock();
            let at = g.args_at.next_multiple_of(16);
            g.args_at = at + bytes;
            Ok((vk::Buffer::from_raw(51), at, 0x5_0000_0000 + at))
        }
        fn max_group_count(&self) -> [u32; 3] {
            [65535; 3]
        }
        fn zero_page(&mut self, _cb: vk::CommandBuffer) -> Result<u64, &'static str> {
            Ok(0x7000)
        }
        fn resolve(&mut self, _cb: vk::CommandBuffer, jobs: &[crate::gpu::native_frame::resolve::Job], _stamp: crate::gpu::native_frame::resolve::Stamp, _seq: u32, _queue: u32, _ring: u64, _runs: &crate::gpu::native_frame::issue::arena::DeviceRuns, _uses: bool) -> Result<bool, &'static str> {
            self.0.lock().resolved.push(jobs.to_vec());
            Ok(true)
        }
        fn slot_sampled(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32, key: crate::gpu::native_frame::bindless::Key) -> Result<crate::gpu::native_frame::bindless::Slot, &'static str> {
            Ok(self.0.lock().slot(view.as_raw(), layout.as_raw(), binding, key.purpose))
        }
        fn slot_storage(&mut self, view: vk::ImageView, binding: u32, key: crate::gpu::native_frame::bindless::Key) -> Result<crate::gpu::native_frame::bindless::Slot, &'static str> {
            Ok(self.0.lock().slot(view.as_raw(), vk::ImageLayout::GENERAL.as_raw(), binding, key.purpose))
        }
        fn slot_sampler(&mut self, sampler: vk::Sampler, key: crate::gpu::native_frame::bindless::Key) -> Result<crate::gpu::native_frame::bindless::Slot, &'static str> {
            Ok(self.0.lock().slot(sampler.as_raw(), -1, 0, key.purpose))
        }
    }

    struct Rig<C: allwhy::Census = allwhy::ReplayCensus, P: PicturePolicy = PicturesOff> {
        c: SeamCompute<C, P>,
        gpu: Arc<Mutex<GpuLog>>,
        store: Store,
        arena: OneRun,
        rec: LogRec,
        holes: HoleList,
        images: Imgs,
        unrun: crate::gpu::native_frame::issue::seam::Unrun,
        /// Dispatch through the live context (no unrun book) instead of the replay's.
        live: bool,
        /// The refusal ring's address and the notes of the frame's image tables, as the walk's context carries them.
        ring: u64,
        notes: Option<crate::gpu::native_frame::ring::Notes>,
    }

    fn slot(res: u32, binding: u32, spec: ResSpec) -> ResSlot {
        ResSlot { res, binding, spec, unsupported: None, mips: false, address: false }
    }

    fn raw_buffer() -> ResSpec {
        ResSpec::Buffer { format: 0, dst_sel: 0 }
    }

    fn rig(holes: Vec<(GuestRange, String)>) -> Rig {
        rig_with(holes)
    }

    fn rig_with<C: allwhy::Census>(holes: Vec<(GuestRange, String)>) -> Rig<C> {
        rig_with_pictures(holes)
    }

    fn rig_with_pictures<C: allwhy::Census, P: PicturePolicy>(holes: Vec<(GuestRange, String)>) -> Rig<C, P> {
        let gpu = Arc::new(Mutex::new(GpuLog::default()));
        let mut store = Store::default();
        let mut slots = Slots::default();
        store.0.insert(hash_of(&READER), program(vec![buffer(0, false)]));
        slots.0.insert(hash_of(&READER), ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: None, bindings: 2 });
        store.0.insert(hash_of(&WRITER), program(vec![buffer(0, true)]));
        slots.0.insert(hash_of(&WRITER), ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: None, bindings: 2 });
        let c = SeamCompute::with_census(Arc::new(slots), Box::new(FakeGpu(gpu.clone())));
        Rig { c, gpu, store, arena: memory(holes), rec: LogRec::default(), holes: HoleList::default(), images: Imgs::default(), unrun: Default::default(), live: false, ring: 0, notes: None }
    }

    /// Build a production-shaped dispatch fixture without a Vulkan device.
    pub(in crate::gpu::native_frame) fn with_table_witness_dispatch(
        f: impl FnOnce(&mut SeamCompute<allwhy::ReplayCensus>, &mut Ctx<'_>, &DispatchPacket, &Regs, u64),
    ) {
        let mut t = rig(vec![]);
        t.gpu.lock().deny_null_storage = true;
        let mut cx = Ctx::replay(
            Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes },
            &mut t.images, &t.store, &mut t.unrun,
        );
        f(&mut t.c, &mut cx, &direct_packet([4, 1, 1], 0), &regs_for(READER_AT, TABLE), hash_of(&READER));
        assert!(t.gpu.lock().runs.is_empty());
        assert!(t.rec.log.is_empty());
    }

    impl<C: allwhy::Census, P: PicturePolicy> Rig<C, P> {
        fn dispatch(&mut self, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
            self.dispatch_at(&at(), d, program, regs)
        }

        fn dispatch_at(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
            let io = Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes };
            let mut cx = if self.live { Ctx::live(io, &mut self.images, &self.store) } else { Ctx::replay(io, &mut self.images, &self.store, &mut self.unrun) };
            cx.ring = self.ring;
            cx.notes = self.notes.clone();
            self.c.dispatch(at, d, program, regs, &mut cx)
        }

        fn frame_end(&mut self) {
            let mut cx = Ctx::replay(Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, &mut self.images, &self.store, &mut self.unrun);
            self.c.frame_end(&mut cx);
        }

        /// The reader's program with a loop: its layout also has the watchdog's binding 2.
        fn with_loops(&mut self) {
            let mut s = Slots::default();
            s.0.insert(hash_of(&READER), ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: Some(2), bindings: 3 });
            self.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(self.gpu.clone())));
        }
    }

    /// Registers of a dispatch of the program at `addr` whose first two user dwords point at `ptr`.
    fn regs_for(addr: u64, ptr: u64) -> Regs {
        let mut r = regs();
        r.set(Space::Sh, REG_PGM_LO, (addr >> 8) as u32);
        r.set(Space::Sh, REG_PGM_LO + 1, (addr >> 40) as u32 & 0xFF);
        r.set(Space::Sh, REG_USER_DATA, ptr as u32);
        r.set(Space::Sh, REG_USER_DATA + 1, (ptr >> 32) as u32);
        r
    }

    #[test]
    fn a_read_dispatch_binds_its_buffer_and_builds_the_sgpr_block() {
        let mut t = rig(vec![]);
        let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Done, "{:?}", t.holes.0);
        assert!(t.holes.0.is_empty());
        assert_eq!(t.rec.log, vec!["buffer 0x2000+0x40 Read".to_string()]);
        let g = t.gpu.lock();
        let b = &g.blocks[0];
        // The plan: two scalar loads (the V# of 4 dwords, a data dword), one resource, the program's address.
        assert_eq!(b.len(), 52);
        assert_eq!(&b[..2], &[TABLE as u32, (TABLE >> 32) as u32]);
        assert_eq!(&b[32..36], &vsharp(BUFFER, 64));
        assert_eq!(b[36], 0x1234);
        // Resource info: bias 0 (the buffer's offset is aligned), stride 0, 64 bytes, no index limit.
        assert_eq!(&b[37..41], &[0, 0, 64, u32::MAX]);
        assert_eq!(&b[41..43], &[READER_AT as u32, (READER_AT >> 32) as u32]);
        let (descs, launch) = &g.runs[0];
        assert_eq!(*launch, Launch::Direct([4, 1, 1]));
        assert_eq!(descs[0], Desc::Uniform { binding: 0, buffer: vk::Buffer::from_raw(50), offset: 0x100, range: 52 * 4 });
        assert_eq!(descs[1], Desc::Storage { binding: 1, buffer: vk::Buffer::null(), offset: 0x2000, range: 64 });
    }

    #[test]
    fn fixtrem8_zero_work_consumes_the_exact_compute_lookup_once() {
        use allwhy::what_if::translation_seal::{Adopted, test_lowering_receipt};
        use allwhy::{CollectWithWhatIf, ReplayDiagnostics};
        use crate::gpu::native_frame::stagedecode::common_spec_of;

        #[derive(Clone, Copy)]
        enum Selection { Id, Header, Resources }

        struct ReceiptStore {
            selection: Selection,
            program: CsProgram,
            hash: u64,
            receipt: Option<Arc<Adopted>>,
        }

        impl ComputeStore for ReceiptStore {
            fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
                assert_eq!(id.cs.get(), self.hash);
                match self.selection {
                    Selection::Id => Ok(self.program.clone()),
                    Selection::Header => Err(refusal::STORE_HEADER_AMBIGUOUS),
                    Selection::Resources => Err(refusal::STORE_SPEC_AMBIGUOUS),
                }
            }

            fn compute_by_header(&self, _: &ComputeId, header: &DispatchHeader) -> Result<CsProgram, &'static str> {
                assert_eq!(*header, DispatchHeader { rsrc2: RSRC2, local: LOCAL });
                Ok(self.program.clone())
            }

            fn compute_for(&self, _: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<CsProgram, &'static str> {
                assert!(specs.is_empty() && !addresses);
                Ok(self.program.clone())
            }
        }

        impl ShaderStore for ReceiptStore {
            fn graphics(&self, _: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
                Err(hole::STORE_MISS)
            }

            fn what_if_bound_compute(&self, id: &ComputeId, form: ComputeLookup<'_>, shader: vk::ShaderEXT) -> Result<Arc<Adopted>, &'static str> {
                assert_eq!(id.cs.get(), self.hash);
                assert_eq!(shader, self.program.object.shader);
                match (self.selection, form) {
                    (Selection::Id, ComputeLookup::Id) => {}
                    (Selection::Header, ComputeLookup::Header(header)) => {
                        assert_eq!(*header, DispatchHeader { rsrc2: RSRC2, local: LOCAL });
                    }
                    (Selection::Resources, ComputeLookup::Specs(specs, addresses)) => {
                        assert!(specs.is_empty() && !addresses);
                    }
                    _ => panic!("receipt lookup lost the selected form"),
                }
                self.receipt.clone().ok_or("fixture_compute_receipt_absent")
            }
        }

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let code = MEM + 0x800;
        let shader = vk::ShaderEXT::from_raw(21);
        let spec = tr::Spec { cs_local_size: LOCAL, cs_rsrc2: RSRC2, user_sgprs: 2, wave64: true,
            ..common_spec_of(&Default::default(), tr::Stage::Compute) };
        let (hash, receipt) = test_lowering_receipt(&[ENDPGM], spec, shader);
        let mut program = program(vec![]);
        program.object.shader = shader;
        let at = at();
        for selection in [Selection::Id, Selection::Header, Selection::Resources] {
            for (start, dim, initiator, enabled, dispatches, present) in [
                ([2, 0, 0], [1, 1, 1], 0, true, 0, true), // DIM below START
                ([0, 2, 0], [1, 2, 1], 0, true, 0, true), // DIM equals START
                ([0, 0, 2], [64, 1, 1], INITIATOR_USE_THREAD_DIMENSIONS, true, 0, true),
                ([2, 0, 0], [0, 1, 1], INITIATOR_FORCE_START_AT_000, true, 0, false),
                ([0; 3], [1; 3], 0, true, 1, true), // Ordinary recording consumes once.
                ([0; 3], [1; 3], 0, false, 0, false), // COMPUTE_SHADER_EN clear selects nothing.
            ] {
                let make = || {
                    let mut t = rig(vec![]);
                    put(&mut t.arena.bytes, code, &[ENDPGM]);
                    let mut slots = Slots::default();
                    slots.0.insert(hash, ComputeSlots { sgpr: 0, res: vec![], watchdog: None, bindings: 1 });
                    t.c = SeamCompute::with_census(Arc::new(slots), Box::new(FakeGpu(t.gpu.clone())));
                    t
                };
                let mut regs = regs_for(code, TABLE);
                for (axis, group) in start.into_iter().enumerate() {
                    regs.set(Space::Sh, REG_START_X + axis as u32, group);
                }
                let mut packet = direct_packet(dim, initiator);
                if !enabled {
                    packet.initiator &= !INITIATOR_COMPUTE_SHADER_EN;
                }
                let store = ReceiptStore {
                    selection, program: program.clone(), hash,
                    receipt: present.then(|| Arc::clone(&receipt)),
                };
                let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
                let mut frame = CollectWithWhatIf::start(&totals, 0);
                let mut strict = make();
                let mut t = make();
                t.unrun.run_all = true;
                for (rig, what_if) in [(&mut strict, false), (&mut t, true)] {
                    let mut cx = Ctx::replay(
                        Io { arena: &rig.arena, rec: &mut rig.rec, holes: &mut rig.holes },
                        &mut rig.images, &store, &mut rig.unrun,
                    );
                    let verdict = if what_if {
                        rig.c.dispatch_what_if(&at, &packet, hash, &regs, &mut cx, &mut allwhy::Evidence::default(),
                            CollectWithWhatIf::what_if(&mut frame))
                    } else {
                        rig.c.dispatch(&at, &packet, hash, &regs, &mut cx)
                    };
                    assert_eq!(verdict, Verdict::Done, "{:?}", rig.holes.0);
                    assert!(rig.holes.0.is_empty());
                    assert_eq!(rig.gpu.lock().runs.len(), dispatches);
                }
                assert_eq!(*t.gpu.lock(), *strict.gpu.lock());
                assert_eq!(t.rec.log, strict.rec.log);
                let report = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
                // The run-all audit also names every unwitnessed catalogue branch (`seal_gap`, `seal_row`); only the checks count.
                let events = report.lines().filter(|line| !line.starts_with("seal_")).collect::<Vec<_>>().join("\n");
                assert_eq!(events.matches("branch=shader.receipt.lookup.present").count(), usize::from(present), "{report}");
                assert_eq!(events.matches("branch=shader.receipt.lookup.absent").count(), usize::from(enabled && !present), "{report}");
                if present {
                    assert!(report.contains(&format!("stage=Compute program={hash:016x}")), "{report}");
                } else if enabled {
                    assert!(report.contains("stage=Compute refusal=lowering_receipts_absent cause=fixture_compute_receipt_absent"), "{report}");
                }
            }
        }
    }

    #[test]
    fn wifrange_compute_storage_credit_requires_the_dispatch_binding() {
        use allwhy::what_if::wifrange::Capture;
        use allwhy::{CollectWithWhatIf, ReplayDiagnostics};

        // RDNA2 ISA 13.8.1 and Table 51: v1 = 0, then a dword load at
        // s[0:1] + v1 + 12. The shader proves a 16-byte global span.
        const GLOBAL: &[u32] = &[0x7e02_0280, 0xdc30_800c, 0x0100_0001, 0xbf81_0000];
        let at = at();
        let packet = direct_packet([1, 1, 1], INITIATOR_FORCE_START_AT_000);
        for (words, global, len) in [(READER.as_slice(), false, 64), (GLOBAL, true, 16)] {
            let p = hash_of(words);
            let code = MEM + 0x800;
            let base = BUFFER + 4;
            let regs = regs_for(code, if global { base } else { TABLE });
            for (stored, addressed, fits) in [(false, false, true), (true, false, true), (true, false, false), (true, true, false)] {
                let cap = len + if fits { 4 } else { 3 };
                let rig = || {
                    let mut t = rig(vec![]);
                    put(&mut t.arena.bytes, code, words);
                    put(&mut t.arena.bytes, TABLE, &vsharp(base, len as u32));
                    t.gpu.lock().storage_range = Some(cap);
                    let mut slots = Slots::default();
                    let spec = if global { ResSpec::Global } else { raw_buffer() };
                    let res = ResSlot { address: addressed, ..slot(0, 1, spec) };
                    let bindings = if addressed { 1 } else { 2 };
                    slots.0.insert(p, ComputeSlots { sgpr: 0, res: vec![res], watchdog: None, bindings });
                    t.c = SeamCompute::with_census(Arc::new(slots), Box::new(FakeGpu(t.gpu.clone())));
                    if stored {
                        let mut prog = program(vec![buffer(0, false)]);
                        prog.object.addresses = addressed;
                        t.store.0.insert(p, prog);
                    } else {
                        t.store.0.remove(&p);
                    }
                    t
                };

                let mut strict = rig();
                let expected = strict.dispatch(&packet, p, &regs);
                let mut t = rig();
                let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
                let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
                let mut frame = CollectWithWhatIf::start(&totals, 0);
                t.c.what_if_binding_ranges(&at, &packet, p, &regs, &mut cx, &Capture::new(at, CollectWithWhatIf::what_if(&mut frame), 1));
                let survey = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
                assert!(survey.contains("check=range.require_bytes "), "global={global}\n{survey}");
                assert!(!survey.contains("check=range.storage."), "global={global}\n{survey}");
                if !stored {
                    assert!(!survey.contains("check=binding.resource.placement "), "global={global}\n{survey}");
                }

                let mut frame = CollectWithWhatIf::start(&totals, 1);
                let scope = CollectWithWhatIf::what_if(&mut frame);
                let result = t.c.dispatch_what_if(&at, &packet, p, &regs, &mut cx, &mut allwhy::Evidence::default(), scope);
                let actual = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
                assert_eq!(result, expected);
                assert_eq!(*t.gpu.lock(), *strict.gpu.lock());
                assert_eq!(t.rec.log, strict.rec.log);
                if stored && !addressed {
                    let edge = if fits { "pass" } else { "fail" };
                    let decision = format!("predicate=storage_range_fits_device_limit branch={edge} binding=storage_buffer");
                    assert!(actual.lines().any(|line| line.starts_with("check=range.storage.limit ") && line.contains(&decision)), "global={global}\n{actual}");
                } else {
                    assert!(!actual.contains("check=range.storage."), "global={global}\n{actual}");
                }
                let gpu = t.gpu.lock();
                if stored && (fits || addressed) {
                    assert_eq!(result, Verdict::Done, "global={global}");
                    if addressed {
                        assert_eq!(gpu.runs[0].0.len(), 1);
                    } else {
                        assert_eq!(gpu.runs[0].0[1], Desc::Storage { binding: 1, buffer: vk::Buffer::null(), offset: 0x2000, range: len + 4 });
                    }
                } else {
                    assert!(gpu.runs.is_empty(), "global={global}");
                }
            }
        }
    }

    #[test]
    fn wifrange_compute_empty_binding_bypasses_storage_window() {
        use allwhy::what_if::wifrange::Capture;
        use allwhy::{CollectWithWhatIf, ReplayDiagnostics};

        let at = at();
        let packet = direct_packet([1, 1, 1], INITIATOR_FORCE_START_AT_000);
        let p = hash_of(&READER);
        let regs = regs_for(READER_AT, TABLE);
        for (len, addressed, null_storage) in [(0, false, true), (0, false, false), (0, true, false), (1, false, false)] {
            let setup = || {
                let mut t = rig(vec![]);
                let base = if len == 0 { MEM + 0x5004 } else { BUFFER + 4 };
                put(&mut t.arena.bytes, TABLE, &vsharp(base, len));
                t.gpu.lock().null_storage = Some(null_storage);
                if addressed {
                    let mut slots = Slots::default();
                    let res = ResSlot { address: true, ..slot(0, 1, raw_buffer()) };
                    slots.0.insert(p, ComputeSlots { sgpr: 0, res: vec![res], watchdog: None, bindings: 1 });
                    t.c = SeamCompute::with_census(Arc::new(slots), Box::new(FakeGpu(t.gpu.clone())));
                    t.store.0.get_mut(&p).unwrap().object.addresses = true;
                }
                t
            };
            let expected = if len == 0 && !addressed && !null_storage {
                Verdict::Skip("buffer_null_descriptor_unavailable")
            } else {
                Verdict::Done
            };
            let mut strict = setup();
            assert_eq!(strict.dispatch(&packet, p, &regs), expected);
            let mut t = setup();
            let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
            let mut frame = CollectWithWhatIf::start(&totals, 0);
            let capture = Capture::new(at, CollectWithWhatIf::what_if(&mut frame), 0);
            t.c.what_if_binding_ranges(&at, &packet, p, &regs, &mut cx, &capture);
            let verdict = t.c.dispatch_what_if(&at, &packet, p, &regs, &mut cx, &mut allwhy::Evidence::default(),
                CollectWithWhatIf::what_if(&mut frame));
            let report = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
            assert_eq!(verdict, expected);
            assert_eq!(*t.gpu.lock(), *strict.gpu.lock());
            assert_eq!(t.rec.log, strict.rec.log);
            assert_eq!(report.contains("check=range.storage."), len > 0, "{report}");
            assert_eq!(report.contains("check=binding.resource.null "), len == 0, "{report}");
            let gpu = t.gpu.lock();
            if verdict != Verdict::Done {
                assert!(gpu.runs.is_empty());
            } else if addressed {
                assert_eq!(gpu.runs[0].0.len(), 1);
            } else if len == 0 {
                assert_eq!(gpu.runs[0].0[1], Desc::Storage { binding: 1, buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE });
            }
        }
    }

    #[test]
    fn wifrange_compute_missing_storage_stops_at_each_placement_bound() {
        use allwhy::what_if::{
            Outcome as RangeOutcome,
            wifrange::{PredicateVisit, RangeRule as R, Watch},
        };
        use crate::gpu::native_frame::{
            file_host::BLOCK_BYTES,
            issue::arena::{FrameSpace, LiveTable, Place, RangeSet, RunTable},
            ranges::{GUEST_END, STORAGE_SUM, observe_missing_compute_storage},
        };

        #[derive(Clone, Copy)]
        struct Visits<'a>(&'a std::cell::RefCell<Vec<(R, RangeOutcome, PredicateVisit)>>);

        impl Watch for Visits<'_> {
            const ENABLED: bool = true;
            fn record(self, _: R, _: u8, _: RangeOutcome, _: Option<u64>, _: Option<&'static str>) {}
            fn record_predicate(self, rule: R, _: u8, outcome: RangeOutcome, _: Option<u64>, _: Option<&'static str>, visit: PredicateVisit) {
                self.0.borrow_mut().push((rule, outcome, visit));
            }
        }

        struct PlacementArena {
            table: LiveTable,
            space: FrameSpace,
            calls: std::cell::Cell<usize>,
        }

        impl Arena for PlacementArena {
            fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
                self.calls.set(self.calls.get() + 1);
                let offset = match self.space.place_read(&self.table, r)? {
                    Place::Run(_, offset) | Place::Space { offset, .. } => offset,
                };
                Ok(BufRef { buffer: vk::Buffer::null(), offset, len: r.len })
            }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("placement must not read bytes") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        }

        let t = rig(vec![]);
        let align = FakeGpu(t.gpu.clone()).storage_align().max(4);
        let shader_cap = u64::from(u32::MAX);
        let block_edge = 2 * BLOCK_BYTES - 16;
        for (case, base, cap, run_len, live_len, written, bound, refusal) in [
            ("guest span", GUEST_END - 16, 64, 32, 32, 0, 16, "buffer_range_out_of_address_space"),
            ("device", 0x10000, 16, 32, 32, 0, 16, "buffer_over_device_range"),
            ("shader width", 0x10000, u64::MAX, shader_cap + 1, shader_cap + 1, 0, shader_cap, "buffer_over_shader_range"),
            ("run extent", 0x10000, 64, 16, 32, 0, 16, hole::ARENA_GAP),
            ("listed extent", 0x10000, 64, 32, 16, 0, 16, hole::ARENA_GAP),
            ("frame-space writes", 0x10000, 64, 0, 0, 16, 16, hole::ARENA_GAP),
            // The range at the block edge also carries a 240-byte alignment bias.
            ("frame-space block", block_edge, 512, 0, 0, 32, 16, hole::ARENA_GAP),
            ("one byte", 0x10000, 64, 1, 1, 0, 1, hole::ARENA_GAP),
            ("invalid base", GUEST_END, 64, 32, 32, 0, 0, "buffer_range_out_of_address_space"),
            ("zero offer", 0x10000, 0, 32, 32, 0, 0, "buffer_over_device_range"),
            ("unmapped", 0x10000, 64, 0, 0, 0, 0, hole::ARENA_GAP),
        ] {
            t.gpu.lock().storage_range = Some(cap);
            let mut live = RangeSet::default();
            live.add(base, base + live_len);
            let runs = if run_len == 0 { vec![] } else { vec![(base, run_len)] };
            let mut space = FrameSpace::default();
            let table = LiveTable::new(Arc::new(RunTable::new(runs)), live);
            if written > 0 {
                let mut start = base;
                while start < base + written {
                    let block = start & !(BLOCK_BYTES - 1);
                    let end = (block + BLOCK_BYTES).min(base + written);
                    let range = GuestRange { base: start, len: end - start };
                    assert!(matches!(space.place_write(&table, range), Ok(Place::Space { .. })));
                    space.note_written(block, range);
                    start = end;
                }
            }
            let arena = PlacementArena { table, space, calls: Default::default() };
            let checks = std::cell::RefCell::new(Vec::new());
            let watch = Visits(&checks);
            observe_missing_compute_storage(&arena, base, align, cap, ());
            assert_eq!(arena.calls.get(), 0, "{case}");
            observe_missing_compute_storage(&arena, base, align, cap, watch);
            if bound == 0 {
                assert!(checks.borrow().is_empty(), "{case}");
            } else {
                assert!(checks.borrow().iter().any(|&(rule, outcome, visit)| {
                    rule == R::StorageSum
                        && outcome == (RangeOutcome::UnsignedWindow { lo: 0, hi: bound - 1, max: bound - 1 })
                        && matches!(visit, PredicateVisit::Partition { id: STORAGE_SUM, .. })
                }), "{case}");
            }
            assert!(checks.borrow().iter().all(|(_, _, visit)| matches!(visit, PredicateVisit::Partition { .. })));

            for len in [bound, bound + 1] {
                arena.calls.set(0);
                let result = t.c.place(&arena, GuestRange { base, len }, true);
                if len == bound && bound > 0 {
                    let placed = result.unwrap_or_else(|err| panic!("{case}: {err:?}"));
                    assert_eq!(placed.buf.unwrap().len, len, "{case}");
                    assert_eq!(arena.calls.get(), 1, "{case}");
                } else if len > 0 {
                    assert_eq!(result.err().unwrap().hole, refusal, "{case}");
                    assert_eq!(arena.calls.get(), usize::from(refusal == hole::ARENA_GAP), "{case}");
                } else {
                    assert_eq!(arena.calls.get(), 0, "{case}");
                }
            }
        }
    }

    #[test]
    fn wifrange_compute_survey_missing_length_uses_the_placed_offset() {
        use allwhy::what_if::wifrange::Capture;
        use allwhy::{CollectWithWhatIf, ReplayDiagnostics};

        // One global scalar load with a runtime offset, and one vector
        // buffer load with an unchecked offset (RDNA2 ISA Table 35).
        let global = [0xf408_0200, 0x0400_0000, 0xbf8c_c07f, 0xbf81_0000];
        let vector = [(0x38 << 26) | (12 << 18) | (1 << 12), 1 | 1 << 16 | 0x80 << 24, 0xbf8c_0f70, 0xbf81_0000];
        let rsrc2 = (8 << 1) | (1 << 7);
        let code = MEM + 0x800;
        let at = at();
        let packet = direct_packet([1, 1, 1], INITIATOR_FORCE_START_AT_000);
        for (words, spec, oob) in [
            (global, ResSpec::Global, None),
            (vector, raw_buffer(), Some(1)),
            (vector, raw_buffer(), Some(2)),
        ] {
            let p = hash_of(&words);
            for (base, addressed, stored, shadow) in [
                (BUFFER + 4, Some(false), Some(spec), true),
                (MEM + 0x5004, Some(false), Some(spec), false),
                (BUFFER + 4, Some(true), Some(spec), false),
                (BUFFER + 4, None, Some(spec), false),
                (BUFFER + 4, Some(false), None, false),
                (BUFFER + 4, Some(false), Some(ResSpec::Sampler), false),
            ] {
                let mut regs = regs_for(code, base);
                regs.set(Space::Sh, REG_RSRC2, rsrc2);
                if let Some(oob) = oob {
                    let mut v = vsharp(base, 16);
                    v[3] = oob << 28 | 4 << 12; // a bound format: FORMAT 0 is an unbound V# (covdesc R1)
                    for (i, word) in v.into_iter().enumerate() {
                        regs.set(Space::Sh, REG_USER_DATA + 4 + i as u32, word);
                    }
                }
                let resource_slots = stored.into_iter().map(|spec| slot(0, 3, spec)).collect();
                let mut t = bindless_rig(&words, p, rsrc2, vec![buffer(0, false)], resource_slots, 1);
                if let Some(addressed) = addressed {
                    t.store.0.get_mut(&p).unwrap().object.addresses = addressed;
                } else {
                    t.store.0.remove(&p);
                }
                t.gpu.lock().storage_range = Some(16);
                let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
                let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
                let mut frame = CollectWithWhatIf::start(&totals, 0);
                let capture = Capture::new(at, CollectWithWhatIf::what_if(&mut frame), 0);
                t.c.what_if_binding_ranges(&at, &packet, p, &regs, &mut cx, &capture);
                let survey = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
                assert!(survey.contains("check=range.require_bytes "), "{survey}");
                assert_eq!(survey.contains("check=range.storage.limit "), shadow, "{survey}");
                assert!(!survey.contains("binding=storage_buffer"), "{survey}");
                if shadow {
                    // Logical lengths 1..=16 enter the window. The offset's
                    // four-byte bias leaves lengths 1..=12 inside the device cap.
                    assert!(survey.contains("domain=0..=15 pass_if=0<=value<=11"), "{survey}");
                }
            }
        }
    }

    #[test]
    #[cfg(feature = "loop-watchdog")]
    fn a_program_with_a_loop_watchdog_gets_its_slot_of_the_scratch_buffer_at_its_binding() {
        let mut t = rig(vec![]);
        let p = hash_of(&READER);
        let mut s = Slots::default();
        s.0.insert(p, ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: Some(7), bindings: 3 });
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        let g = t.gpu.lock();
        let descs = &g.runs[0].0;
        assert_eq!(descs.last(), Some(&Desc::Storage { binding: 7, buffer: vk::Buffer::from_raw(60), offset: 0, range: u64::from(rdna::translate::WATCHDOG_DWORDS) * 4 }));
        assert_eq!(descs.len(), 3);
    }

    #[test]
    fn a_store_miss_is_a_named_hole() {
        let mut t = rig(vec![]);
        t.store.0.clear();
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Skip(refusal::STORE_MISS));
        assert_eq!(t.holes.0.len(), 1);
        assert_eq!(t.holes.0[0].to_string(), format!("hole store_miss {BASE:#x} q{} #{}", at().queue, at().seq));
        assert!(t.gpu.lock().runs.is_empty() && t.rec.log.is_empty());
    }

    #[test]
    fn a_store_miss_the_store_input_refused_is_named_by_that_refusal() {
        struct Refusing(Store);
        impl ComputeStore for Refusing {
            fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
                self.0.compute(id)
            }
        }
        impl ShaderStore for Refusing {
            fn graphics(&self, _key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
                Err(hole::STORE_MISS)
            }
            fn compute_refusal(&self, packet: u64) -> Option<&'static str> {
                (packet == BASE).then_some("wave_mode_unproven:per_lane")
            }
        }
        let mut t = rig(vec![]);
        t.store.0.clear();
        let store = Refusing(std::mem::take(&mut t.store));
        let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &store, &mut t.unrun);
        let v = t.c.dispatch(&at(), &direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE), &mut cx);
        assert_eq!(v, Verdict::Skip("wave_mode_unproven:per_lane"));
        assert_eq!(t.holes.0[0].to_string(), format!("hole wave_mode_unproven:per_lane {BASE:#x} q{} #{}", at().queue, at().seq));
        // A packet the input did not refuse stays a plain miss.
        let mut other = at();
        other.packet += 4;
        let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &store, &mut t.unrun);
        assert_eq!(t.c.dispatch(&other, &direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE), &mut cx), Verdict::Skip(refusal::STORE_MISS));
    }

    #[test]
    fn the_program_must_hash_to_the_name_the_walk_gave() {
        let mut t = rig(vec![]);
        let wrong = hash_of(&READER) ^ 1;
        t.store.0.insert(wrong, program(vec![buffer(0, false)]));
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), wrong, &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Skip(refusal::PGM_HASH_DIFFERS));
        assert_eq!(t.holes.0[0].name, refusal::PGM_HASH_DIFFERS);
    }

    #[test]
    fn a_program_that_ends_where_the_saved_memory_ends_is_still_read_and_hashed() {
        // The code reads come in fixed sizes; this program's last bytes are the last bytes the save holds (the program
        // register holds the address in 256-byte units), so the longer reads cannot be made whole: the longest prefix
        // that reads is used.
        let at = MEM + 0x3f00;
        let ending_here = |t: &mut Rig| {
            put(&mut t.arena.bytes, at, &READER);
            t.arena.bytes.truncate((at - MEM) as usize + 4 * READER.len());
        };
        let mut t = rig(vec![]);
        ending_here(&mut t);
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(at, TABLE)), Verdict::Done);
        // Where it must change nothing: a name that is not the code's hash still differs, and a program whose bytes
        // do not read at all is unreadable.
        let mut t = rig(vec![]);
        ending_here(&mut t);
        let wrong = hash_of(&READER) ^ 1;
        t.store.0.insert(wrong, program(vec![buffer(0, false)]));
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), wrong, &regs_for(at, TABLE)), Verdict::Skip(refusal::PGM_HASH_DIFFERS));
        let mut t = rig(vec![]);
        put(&mut t.arena.bytes, at, &[0xFFFF_FFFF]); // Unknown instruction encoding.
        t.arena.bytes.truncate((at - MEM) as usize + 4);
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(at, TABLE)), Verdict::Skip(refusal::PGM_UNDECODABLE));
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(MEM + 0x4000, TABLE)), Verdict::Skip(refusal::PGM_UNREADABLE));
    }

    #[test]
    fn a_plan_that_differs_from_the_stored_program_is_refused() {
        let mut t = rig(vec![]);
        // The store lowered the reader with its buffer written: the code says read.
        t.store.0.insert(hash_of(&READER), program(vec![buffer(0, true)]));
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Skip(refusal::PLAN_DIFFERS_STORE));
    }

    #[test]
    fn a_descriptor_in_a_save_hole_is_named_by_the_save_kind() {
        let mut t = rig(vec![(GuestRange { base: TABLE, len: 0x10 }, "cpu_write_during_frame".into())]);
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Skip(refusal::DESC_NOT_PROVEN));
        assert_eq!(t.holes.0[0].name, "cpu_write_during_frame");
        assert_eq!(t.holes.0[0].addr, TABLE);
        assert!(t.gpu.lock().runs.is_empty());
    }

    /// An arena over the run with the save's page versions and numbering (`cpuv-<i>.bin`): submission numbers are the
    /// `At::submit` of queue 0x50, and `besides` filters the run's holes by kind as the real arena does.
    struct VersionedArena {
        run: OneRun,
        vers: Vec<crate::gpu::native_frame::savefmt::CpuVer>,
        /// The version each page holds on the device after a swap.
        dev: std::cell::RefCell<std::collections::HashMap<u64, u32>>,
    }

    impl Arena for VersionedArena {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            self.run.locate(r)
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            self.run.read(r, out)
        }
        fn save_hole(&self, r: GuestRange) -> Option<&str> {
            self.run.save_hole(r)
        }
        fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
            self.run.save_holes.iter().find(|(h, n)| n != kind && h.base < r.base + r.len && r.base < h.base + h.len).map(|(_, n)| n.as_str())
        }
        fn submission(&self, queue: u32, submit: u64) -> Option<u32> {
            (queue == 0x50).then_some(submit as u32)
        }
        fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
            super::super::issue::arena::cpu_word_of(&self.vers, sub, addr)
        }
        fn cpu_page(&self, sub: u32, page: u64) -> Option<(u32, &[u8])> {
            super::super::issue::arena::cpu_page_of(&self.vers, sub, page)
        }
        fn cpu_on_device(&self, page: u64) -> Option<u32> {
            self.dev.borrow().get(&page).copied()
        }
        fn set_cpu_on_device(&self, page: u64, ver: u32) {
            self.dev.borrow_mut().insert(page, ver);
        }
    }

    #[test]
    fn a_descriptor_in_a_rewritten_page_is_the_version_its_submission_sees() {
        use crate::gpu::native_frame::savefmt::CpuVer;
        // The page's frame-start bytes in the arena are not the descriptor (the first read's version is not this one's).
        let mut run = memory(vec![(GuestRange { base: TABLE, len: 0x1000 }, "cpu_rewrote_between_reads".into())]);
        put(&mut run.bytes, TABLE, &[0; 8]);
        let mut page = vec![0u8; 4096];
        page[..16].copy_from_slice(&vsharp(BUFFER, 64).iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        page[0x10..0x14].copy_from_slice(&0x1234u32.to_le_bytes());
        let b = CpuVer { page: TABLE, first_sub: 2, last_sub: 4, bytes: page };
        let mut arena = VersionedArena { run, vers: vec![b], dev: Default::default() };
        let d = direct_packet([1, 1, 1], 0);
        let regs = regs_for(READER_AT, TABLE);
        let call = |t: &mut Rig, arena: &VersionedArena, at: &At| {
            let mut cx = Ctx::replay(Io { arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            t.c.dispatch(at, &d, hash_of(&READER), &regs, &mut cx)
        };
        // Submission 3 sees the version: the dispatch runs, on the version's descriptor.
        let mut t = rig(vec![]);
        assert_eq!(call(&mut t, &arena, &at()), Verdict::Done, "{:?}", t.holes.0);
        assert_eq!(t.gpu.lock().runs.len(), 1);
        // The same page for a submission the save holds no version for (5): the named refusal, as before.
        let mut t = rig(vec![]);
        assert_eq!(call(&mut t, &arena, &At { submit: 5, ..at() }), Verdict::Skip(refusal::DESC_NOT_PROVEN));
        assert_eq!((t.holes.0[0].name.as_str(), t.holes.0[0].addr), ("cpu_rewrote_between_reads", TABLE));
        assert!(t.gpu.lock().runs.is_empty());
        // A queue the save does not number: the same.
        let mut t = rig(vec![]);
        assert_eq!(call(&mut t, &arena, &At { queue: 0x51, ..at() }), Verdict::Skip(refusal::DESC_NOT_PROVEN));
        // Another hole over the page (a read after a wait the CPU releases): refused, never lifted by the versions.
        arena.run.save_holes.push((GuestRange { base: TABLE + 4, len: 4 }, "read_after_cpu_wait".into()));
        let mut t = rig(vec![]);
        assert_eq!(call(&mut t, &arena, &At { submit: 3, ..at() }), Verdict::Skip(refusal::DESC_NOT_PROVEN));
        assert_eq!(t.holes.0[0].name, "cpu_rewrote_between_reads");
        assert!(t.gpu.lock().runs.is_empty());
        // The strict default: an arena that does not say what else names the range lifts nothing.
        let strict = OneRun { base: MEM, bytes: vec![0; 16], save_holes: vec![(GuestRange { base: MEM, len: 16 }, "cpu_rewrote_between_reads".into())] };
        assert_eq!(strict.save_hole_besides(GuestRange { base: MEM, len: 4 }, "cpu_rewrote_between_reads"), Some("cpu_rewrote_between_reads"));
    }

    #[test]
    fn a_buffer_over_a_rewritten_page_is_swapped_to_its_submissions_version_only_when_the_version_changes() {
        use crate::gpu::native_frame::savefmt::CpuVer;
        // The buffer the reader binds lies in a page the CPU rewrote: version A for submissions 2 to 4, B for 5 to 6.
        let run = memory(vec![(GuestRange { base: BUFFER, len: 0x1000 }, "cpu_rewrote_between_reads".into())]);
        let ver = |first_sub, last_sub, w: u8| CpuVer { page: BUFFER, first_sub, last_sub, bytes: vec![w; 4096] };
        let mut arena = VersionedArena { run, vers: vec![ver(2, 4, 0xA), ver(5, 6, 0xB)], dev: Default::default() };
        let d = direct_packet([1, 1, 1], 0);
        let regs = regs_for(READER_AT, TABLE);
        let call = |t: &mut Rig, arena: &VersionedArena, submit: u64| {
            let mut cx = Ctx::replay(Io { arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            t.c.dispatch(&At { submit, ..at() }, &d, hash_of(&READER), &regs, &mut cx)
        };
        let mut t = rig(vec![]);
        // The first use puts version A on the device (the loaded bytes are no known version); no hole is noted.
        assert_eq!(call(&mut t, &arena, 3), Verdict::Done);
        assert_eq!(t.rec.cp_writes, vec![(BUFFER - MEM, 1024)]);
        assert!(t.holes.0.is_empty(), "{:?}", t.holes.0);
        // The same version again: no write. Another version: one write.
        assert_eq!(call(&mut t, &arena, 4), Verdict::Done);
        assert_eq!(t.rec.cp_writes.len(), 1);
        assert_eq!(call(&mut t, &arena, 5), Verdict::Done);
        assert_eq!(t.rec.cp_writes.len(), 2);
        assert!(t.holes.0.is_empty(), "{:?}", t.holes.0);
        // No version for the submission (9): the dispatch runs as before and names the hole; nothing is written.
        assert_eq!(call(&mut t, &arena, 9), Verdict::Done);
        assert_eq!(t.rec.cp_writes.len(), 2);
        assert_eq!(t.holes.0[0].name, "cpu_rewrote_between_reads");
        // Another hole beside it on the page: still the named hole, nothing written.
        arena.run.save_holes.push((GuestRange { base: BUFFER + 0x80, len: 4 }, "read_after_cpu_wait".into()));
        let mut t = rig(vec![]);
        assert_eq!(call(&mut t, &arena, 3), Verdict::Done);
        assert!(t.rec.cp_writes.is_empty());
        assert_eq!(t.holes.0.len(), 1);
    }

    #[test]
    fn a_read_of_unproven_buffer_bytes_still_runs_and_names_the_hole() {
        let mut t = rig(vec![(GuestRange { base: BUFFER + 0x10, len: 0x10 }, "gpu_image_contents".into())]);
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Done);
        assert_eq!(t.holes.0.len(), 1);
        assert_eq!((t.holes.0[0].name.as_str(), t.holes.0[0].addr), ("gpu_image_contents", BUFFER));
        assert_eq!(t.gpu.lock().runs.len(), 1);
    }

    /// The reader as a dyn_buffers program: its buffer is read by address (no descriptor of its own), so a V# a shader wrote can be
    /// resolved on the device.
    fn make_dyn(t: &mut Rig) {
        let p = hash_of(&READER);
        let mut prog = program(vec![buffer(0, false)]);
        prog.object.addresses = true;
        t.store.0.insert(p, prog);
        let mut s = Slots::default();
        s.0.insert(p, ComputeSlots { sgpr: 0, res: vec![ResSlot { res: 0, binding: 1, spec: raw_buffer(), unsupported: None, mips: false, address: true }], watchdog: None, bindings: 1 });
        s.0.insert(hash_of(&WRITER), ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: None, bindings: 2 });
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
    }

    #[test]
    fn a_descriptor_an_earlier_dispatch_wrote_is_resolved_on_the_device_and_never_read_here() {
        use crate::gpu::native_frame::resolve::Kind;
        let mut t = rig(vec![]);
        // The writer's V# covers the reader's table.
        let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800));
        assert_eq!(v, Verdict::Done, "{:?}", t.holes.0);
        assert_eq!(t.rec.log, vec!["buffer 0x1000+0x100 Write".to_string()]);
        assert!(t.gpu.lock().resolved.is_empty(), "a write resolves nothing");
        // A program that does not read its buffers by address cannot take a V# the CPU may not read: named.
        let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert!(matches!(v, Verdict::Skip(refusal::SPEC_DIFFERS) | Verdict::SkipDetail(refusal::SPEC_DIFFERS, _)), "{v:?}");
        assert!(t.gpu.lock().resolved.is_empty());
        // The dyn_buffers program (a new walk: the writer runs first again), but no refusal ring: skipped.
        let mut t = rig(vec![]);
        make_dyn(&mut t);
        assert_eq!(t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Done);
        let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Skip(refusal::RING_UNAVAILABLE));
        assert!(t.gpu.lock().resolved.is_empty());
        // With the ring the device resolves the V# and the scalar load's data word before the command.
        t.ring = 0x9000;
        t.holes.0.clear();
        let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Done, "{:?}", t.holes.0);
        assert!(t.holes.0.is_empty());
        let g = t.gpu.lock();
        assert_eq!(g.resolved.len(), 1);
        let kinds: Vec<Kind> = g.resolved[0].iter().map(|j| j.kind).collect();
        assert!(kinds.contains(&Kind::Buffer) && kinds.contains(&Kind::Load), "{kinds:?}");
        // The block's V# dwords are not the save's words: nothing the CPU read stands in the decision.
        assert!(g.resolved[0].iter().all(|j| j.block.0 == vk::Buffer::from_raw(50)));
    }

    /// An arena whose bytes in `stale` the walk holds as written by a shader of the frame.
    struct StaleArena {
        run: OneRun,
        stale: GuestRange,
    }

    impl Arena for StaleArena {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            self.run.locate(r)
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            if self.gpu_written(r) {
                return Err(refusal::DESC_GPU_WRITTEN_LOAD);
            }
            self.run.read(r, out)
        }
        fn gpu_written(&self, r: GuestRange) -> bool {
            r.base < self.stale.base + self.stale.len && self.stale.base < r.base + r.len
        }
        fn device_runs(&self) -> Option<crate::gpu::native_frame::issue::arena::DeviceRuns> {
            self.run.device_runs()
        }
        fn save_hole(&self, r: GuestRange) -> Option<&str> {
            self.run.save_hole(r)
        }
    }

    #[test]
    fn a_word_the_walk_holds_as_gpu_written_is_followed_on_the_device_not_refused_and_not_read() {
        use crate::gpu::native_frame::resolve::{Kind, Src};
        let mut t = rig(vec![]);
        make_dyn(&mut t);
        t.ring = 0x9000;
        let arena = StaleArena { run: memory(vec![]), stale: GuestRange { base: TABLE + 8, len: 8 } };
        let d = direct_packet([1, 1, 1], 0);
        let regs = regs_for(READER_AT, TABLE);
        let mut cx = Ctx::replay(Io { arena: &arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
        cx.ring = t.ring;
        assert_eq!(t.c.dispatch(&at(), &d, hash_of(&READER), &regs, &mut cx), Verdict::Done);
        assert!(t.holes.0.is_empty(), "{:?}", t.holes.0);
        let g = t.gpu.lock();
        // The V#'s words 2 and 3 are the shader's: the job names them by guest address (a chain with no pointer to follow),
        // the others are the save's own words. The scalar load's data word the shader reads is copied by the device.
        let buffer = g.resolved.iter().flatten().find(|j| j.kind == Kind::Buffer).expect("a buffer job");
        assert_eq!(buffer.words.len(), 4);
        assert!(matches!(buffer.words[2], Src::Chain(_)) && matches!(buffer.words[3], Src::Chain(_)), "{:?}", buffer.words);
        assert!(matches!(buffer.words[0], Src::Known(_)), "{:?}", buffer.words);
    }

    #[test]
    fn thread_dimensions_become_groups_and_zero_groups_run_nothing() {
        let mut t = rig(vec![]);
        let p = hash_of(&READER);
        assert_eq!(t.dispatch(&direct_packet([100, 3, 1], INITIATOR_USE_THREAD_DIMENSIONS), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.gpu.lock().runs[0].1, Launch::Direct([2, 3, 1]));
        assert_eq!(t.dispatch(&direct_packet([0, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.gpu.lock().runs.len(), 1);
    }

    /// The reference of the console's result for a partial last group: the thread of a group is a work-item unless the group is the last one on an
    /// axis with a count and the thread's id on that axis is at or past the count (the console's last group has `count` threads on the axis).
    fn console_valid(group: [u32; 3], lid: [u32; 3], end: [u32; 3], partial: [u32; 3]) -> bool {
        (0..3).all(|k| partial[k] == 0 || group[k] != end[k] - 1 || lid[k] < partial[k])
    }

    /// What the translated module does with the push word (`mem.rs`, the partial-tail block): an invocation is valid unless an axis has a count
    /// (0: the whole axis) and the thread id on it is at or past it. Fields of 10 bits, X first.
    fn module_valid(word: u32, lid: [u32; 3]) -> bool {
        (0..3).all(|k| {
            let count = (word >> (10 * k)) & 0x3FF;
            count == 0 || lid[k] < count
        })
    }

    /// Row COMPUTE_NUM_THREAD_PARTIAL (covcomp2): the split launch and the module's rule together run exactly the console's work-items, for every
    /// count of every axis alone and for pairs and triples of axes, with and without a start, and every group runs in exactly one sub-launch.
    #[test]
    fn cs_partial_tail_every_count() {
        let local = [8u32, 4, 2];
        for (start, count) in [([0u32, 0, 0], [3u32, 2, 2]), ([1, 2, 0], [3, 2, 3]), ([0, 0, 0], [1, 1, 1]), ([2, 0, 5], [1, 3, 1])] {
            let end = [start[0] + count[0], start[1] + count[1], start[2] + count[2]];
            let counts_of = |k: usize| (0..local[k]).collect::<Vec<_>>();
            // every combination of per-axis counts 0 (whole) to the full count minus one
            for cx in counts_of(0) {
                for cy in counts_of(1) {
                    for cz in counts_of(2) {
                        let partial = [cx, cy, cz];
                        let split = tail_split(start, count, partial);
                        let pieces: u32 = split.iter().map(|(_, n, _)| n[0] * n[1] * n[2]).sum();
                        assert_eq!(pieces, count[0] * count[1] * count[2], "{start:?} {count:?} {partial:?}: the sub-launches partition the launch");
                        assert!(split.len() <= 8);
                        for gx in start[0]..end[0] {
                            for gy in start[1]..end[1] {
                                for gz in start[2]..end[2] {
                                    let g = [gx, gy, gz];
                                    let holders: Vec<u32> = split.iter().filter(|(b, n, _)| (0..3).all(|k| g[k] >= b[k] && g[k] < b[k] + n[k])).map(|(_, _, w)| *w).collect();
                                    assert_eq!(holders.len(), 1, "{g:?} in {partial:?}");
                                    for lx in 0..local[0] {
                                        for ly in 0..local[1] {
                                            for lz in 0..local[2] {
                                                let lid = [lx, ly, lz];
                                                assert_eq!(module_valid(holders[0], lid), console_valid(g, lid, end, partial), "group {g:?} thread {lid:?} counts {partial:?}");
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if partial == [0; 3] {
                            assert_eq!(split, vec![(start, count, 0)], "a launch of whole groups is the one sub-launch with the word 0");
                        } else {
                            assert!(split.iter().position(|s| s.2 == 0).is_none_or(|at| at == 0), "the sub-launch with no last group, when there is one, comes first");
                        }
                    }
                }
            }
        }
        // The word's fields hold every count a last group can have (at most 1023 threads, a group having at most 1024).
        assert!(!module_valid(1023, [1023, 0, 0]) && module_valid(1023, [1022, 0, 0]));
        // A partial axis with one group has only the last group; the other axes' groups are all last groups too.
        assert_eq!(tail_split([0; 3], [1, 1, 1], [3, 0, 0]), vec![([0, 0, 0], [1, 1, 1], 3)]);
    }

    /// Rows PARTIAL_TG_EN, NUM_THREAD_PARTIAL X/Y/Z through the reader's canonical form and the seam consumer: a real partial last group is one
    /// `Launch::Tail`; whole counts, a bit with every count full, and a clear bit are the launch they were; a module that does not mask it, and a
    /// program whose result can depend on which invocations share a wave, are refused by name.
    #[test]
    fn a_partial_last_group_is_one_tail_launch_for_a_module_that_masks_it() {
        let p = hash_of(&READER);
        let en = INITIATOR_PARTIAL_TG_EN;
        let run = |masks: bool, lane_layout: bool, packet: DispatchPacket, regs: &Regs| {
            let mut t = rig(vec![]);
            {
                let program = t.store.0.get_mut(&p).expect("the reader's program");
                program.partial_tail = masks;
                program.uses = Ok(reguse::Uses { lane_layout, ..Default::default() });
            }
            let (packet, canonical) = match whole_launch(&Ok(packet), regs) {
                Some((packet, canonical)) => (packet.unwrap(), canonical),
                None => (packet, regs.clone()),
            };
            let v = t.dispatch(&packet, p, &canonical);
            let runs: Vec<Launch> = t.gpu.lock().runs.iter().map(|r| r.1).collect();
            (v, runs)
        };
        // RADV writes the thread count of the last group on every axis, the full count on a whole one (1 on the axes of one thread).
        let with_half = |x: u32| {
            let mut r = regs_for(READER_AT, TABLE);
            r.set(Space::Sh, REG_NUM_THREAD_X, LOCAL[0] | (x << 16));
            r.set(Space::Sh, REG_NUM_THREAD_X + 1, 1 | (1 << 16));
            r.set(Space::Sh, REG_NUM_THREAD_X + 2, 1 | (1 << 16));
            r
        };
        for x in 1..LOCAL[0] {
            let (v, runs) = run(true, false, direct_packet([5, 3, 1], en), &with_half(x));
            assert_eq!(v, Verdict::Done, "count {x}");
            assert_eq!(runs, vec![Launch::Tail { start: [0, 0, 0], count: [5, 3, 1], partial: [x, 0, 0] }], "count {x}");
        }
        // With a start: the last group is the end value minus one.
        let mut r = with_half(10);
        r.set(Space::Sh, REG_START_X, 2);
        let (v, runs) = run(true, false, direct_packet([5, 3, 1], en), &r);
        assert_eq!((v, runs), (Verdict::Done, vec![Launch::Tail { start: [2, 0, 0], count: [3, 3, 1], partial: [10, 0, 0] }]));
        assert_eq!(tail_split([2, 0, 0], [3, 3, 1], [10, 0, 0]), vec![([2, 0, 0], [2, 3, 1], 0), ([4, 0, 0], [1, 3, 1], 10)]);
        // Thread dimensions: 100 threads of 64 are two groups, the last of 36 threads.
        let (v, runs) = run(true, false, direct_packet([100, 3, 1], INITIATOR_USE_THREAD_DIMENSIONS), &regs_for(READER_AT, TABLE));
        assert_eq!((v, runs), (Verdict::Done, vec![Launch::Tail { start: [0, 0, 0], count: [2, 3, 1], partial: [36, 0, 0] }]));
        // Must change nothing: whole counts, the bit clear, a dimension that is a whole number of groups, a clear bit with a half.
        for (packet, regs, expected) in [
            (direct_packet([5, 3, 1], en), with_half(LOCAL[0]), Launch::Direct([5, 3, 1])),
            (direct_packet([5, 3, 1], 0), with_half(0), Launch::Direct([5, 3, 1])),
            (direct_packet([5, 3, 1], 0), with_half(7), Launch::Direct([5, 3, 1])),
            (direct_packet([128, 3, 1], INITIATOR_USE_THREAD_DIMENSIONS), regs_for(READER_AT, TABLE), Launch::Direct([2, 3, 1])),
        ] {
            for masks in [true, false] {
                let (v, runs) = run(masks, true, packet, &regs);
                assert_eq!((v, runs), (Verdict::Done, vec![expected]), "{packet:?} masks {masks}");
            }
        }
        // Refused by name, nothing recorded.
        assert_eq!(run(false, false, direct_packet([5, 3, 1], en), &with_half(3)), (Verdict::SkipDetail(refusal::PARTIAL_TAIL_MODULE_UNMASKED, 0), vec![]));
        // A program that reads the lane layout is launched like any other (covcomp3): the module gives the tail group its packed lanes and size word.
        assert_eq!(run(true, true, direct_packet([5, 3, 1], en), &with_half(3)), (Verdict::Done, vec![Launch::Tail { start: [0, 0, 0], count: [5, 3, 1], partial: [3, 0, 0] }]));
        assert_eq!(run(true, false, direct_packet([5, 3, 1], en), &with_half(LOCAL[0] + 1)), (Verdict::Skip(refusal::PARTIAL_GROUP), vec![]));
        // A count of 0 (covcomp4): the last group of X has no threads, the launch has one group less on it, and any program runs it (no tail group is left).
        for masks in [true, false] {
            assert_eq!(run(masks, false, direct_packet([5, 3, 1], en), &with_half(0)), (Verdict::Done, vec![Launch::Direct([4, 3, 1])]), "masks {masks}");
        }
        // PARTIAL_TG_EN with no count at all: an empty last group on every axis (the axes of one group have none left, so nothing runs).
        assert_eq!(run(true, false, direct_packet([5, 3, 2], en), &regs_for(READER_AT, TABLE)), (Verdict::Done, vec![Launch::Direct([4, 2, 1])]));
        assert_eq!(run(true, false, direct_packet([5, 3, 1], en), &regs_for(READER_AT, TABLE)), (Verdict::Done, vec![]));
        // A count and a count of 0 on another axis: the launch is the tail of the first on what is left of the second.
        let mut r = with_half(3);
        r.set(Space::Sh, REG_NUM_THREAD_X + 1, 1);
        assert_eq!(run(true, false, direct_packet([5, 3, 1], en), &r).1, vec![Launch::Tail { start: [0, 0, 0], count: [5, 2, 1], partial: [3, 0, 0] }]);
    }

    fn start_regs(start: [u32; 3]) -> Regs {
        let mut r = regs_for(READER_AT, TABLE);
        for k in 0..3 {
            r.set(Space::Sh, REG_START_X + k, start[k as usize]);
        }
        r
    }

    #[test]
    fn a_direct_dispatch_with_a_start_is_vk_cmd_dispatch_base_with_the_end_minus_start() {
        let p = hash_of(&READER);
        // START (2, 1, 0), DIM (5, 3, 1): base (2, 1, 0), count (3, 2, 1).
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([5, 3, 1], 0x41), p, &start_regs([2, 1, 0])), Verdict::Done);
        assert_eq!(t.gpu.lock().runs[0].1, Launch::Base { start: [2, 1, 0], count: [3, 2, 1] });
        // Each axis alone and all three; full-width values.
        for (start, dim, count) in [([1, 0, 0], [4, 3, 1], [3, 3, 1]), ([0, 5, 0], [4, 8, 1], [4, 3, 1]), ([0, 0, 7], [4, 3, 8], [4, 3, 1]), ([2, 3, 4], [4, 6, 8], [2, 3, 4])] {
            let mut t = rig(vec![]);
            assert_eq!(t.dispatch(&direct_packet(dim, 0x41), p, &start_regs(start)), Verdict::Done, "{start:?}");
            assert_eq!(t.gpu.lock().runs[0].1, Launch::Base { start, count }, "{start:?}");
        }
        // USE_THREAD_DIMENSIONS (group size 64, 1, 1): START 128 threads is group 2, DIM 320 threads end 5.
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([320, 3, 1], 0x61), p, &start_regs([128, 1, 0])), Verdict::Done);
        assert_eq!(t.gpu.lock().runs[0].1, Launch::Base { start: [2, 1, 0], count: [3, 2, 1] });
        // A START that is not a whole group of threads: refused by name, nothing recorded.
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([320, 3, 1], 0x61), p, &start_regs([100, 0, 0])), Verdict::Skip(refusal::DISPATCH_START_NOT_GROUP_ALIGNED));
        assert!(t.gpu.lock().runs.is_empty());
        // FORCE_START_AT_000: base 0 whatever START holds, the DIM are counts.
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([5, 3, 1], 0x41 | INITIATOR_FORCE_START_AT_000), p, &start_regs([2, 1, 0])), Verdict::Done);
        assert_eq!(t.gpu.lock().runs[0].1, Launch::Direct([5, 3, 1]));
        // DIM below START: nothing is launched or recorded, the dispatch is counted `dispatch_start_past_end`.
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([1, 3, 1], 0x41), p, &start_regs([2, 0, 0])), Verdict::Done);
        assert_eq!(t.dispatch(&direct_packet([2, 3, 1], 0x41), p, &start_regs([2, 0, 0])), Verdict::Done, "DIM equal to START is zero groups");
        assert!(t.gpu.lock().runs.is_empty());
        assert_eq!(t.images.launch_notes, vec![crate::gpu::native_frame::images::name::DISPATCH_START_PAST_END]);
        // The device limit of vkCmdDispatchBase (the fake's 65535): base + count past it is refused by name.
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([70000, 1, 1], 0x41), p, &start_regs([1, 0, 0])), Verdict::Skip(refusal::DISPATCH_BASE_OVER_LIMIT));
        assert!(t.gpu.lock().runs.is_empty());
        // Must change nothing: START zero launches as before, and an indirect dispatch with a start keeps its own refusal.
        let mut t = rig(vec![]);
        t.ring = 0x9000;
        assert_eq!(t.dispatch(&direct_packet([4, 3, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.gpu.lock().runs[0].1, Launch::Direct([4, 3, 1]));
        assert!(t.images.launch_notes.is_empty());
        let indirect = DispatchPacket { groups: None, indirect: Some(GuestRange { base: ARGS, len: 12 }), initiator: INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        assert_eq!(t.dispatch(&indirect, p, &start_regs([2, 0, 0])), Verdict::Skip(refusal::INDIRECT_DISPATCH_START_OFFSET));
        // An indirect dispatch with FORCE_START_AT_000 (what RADV writes for every indirect dispatch) launches by its arguments.
        let forced = DispatchPacket { initiator: INITIATOR_COMPUTE_SHADER_EN | INITIATOR_FORCE_START_AT_000, ..indirect };
        assert_eq!(t.dispatch(&forced, p, &start_regs([2, 0, 0])), Verdict::Done);
        assert!(matches!(t.gpu.lock().runs.last().unwrap().1, Launch::Indirect { .. }));
    }

    #[test]
    fn every_compute_object_is_made_with_the_dispatch_base_flag_and_the_store_key_names_it() {
        use crate::gpu::native_pass::direct::shaders::create_flags;
        let compute = create_flags(vk::ShaderStageFlags::COMPUTE, false);
        assert_eq!(compute, vk::ShaderCreateFlagsEXT::DISPATCH_BASE);
        assert_eq!(create_flags(vk::ShaderStageFlags::COMPUTE, true), vk::ShaderCreateFlagsEXT::DISPATCH_BASE | vk::ShaderCreateFlagsEXT::REQUIRE_FULL_SUBGROUPS);
        // Must change nothing: graphics stages keep their flags.
        assert_eq!(create_flags(vk::ShaderStageFlags::VERTEX, false), vk::ShaderCreateFlagsEXT::empty());
        assert_eq!(create_flags(vk::ShaderStageFlags::FRAGMENT, true), vk::ShaderCreateFlagsEXT::REQUIRE_FULL_SUBGROUPS);
        // VK_EXT_shader_object: VK_SHADER_CREATE_DISPATCH_BASE_BIT_EXT is 0x10.
        assert_eq!(vk::ShaderCreateFlagsEXT::DISPATCH_BASE.as_raw(), 0x10);
    }

    #[test]
    fn compute_shader_en_clear_launches_no_waves_and_is_counted_before_the_store_is_asked() {
        let p = hash_of(&READER);
        let mut t = rig(vec![]);
        let mut d = direct_packet([4, 3, 1], 0);
        d.initiator = 0;
        assert_eq!(t.dispatch(&d, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        d.initiator = INITIATOR_W32 | INITIATOR_ORDER_MODE | INITIATOR_USE_THREAD_DIMENSIONS;
        assert_eq!(t.dispatch(&d, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        // A program the store does not hold is no refusal for a launch of nothing.
        assert_eq!(t.dispatch(&d, p ^ 1, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert!(t.gpu.lock().runs.is_empty() && t.holes.0.is_empty());
        assert_eq!(t.images.launch_notes, vec![crate::gpu::native_frame::images::name::COMPUTE_SHADER_EN_CLEAR_NOOP; 3]);
        // An unknown bit is refused first, even with the enable clear.
        d.initiator = 1 << 8;
        assert_eq!(t.dispatch(&d, p, &regs_for(READER_AT, TABLE)), Verdict::SkipDetail(refusal::INITIATOR_BITS_UNKNOWN, 1 << 8));
        // Must change nothing: the enable set runs.
        assert_eq!(t.dispatch(&direct_packet([4, 3, 1], 0x41), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.gpu.lock().runs.len(), 1);
        assert_eq!(t.images.launch_notes.len(), 3);
    }

    #[test]
    fn partial_tg_en_needs_the_partial_counts_and_the_other_new_bits_are_taken_by_the_walks_consumer() {
        let p = hash_of(&READER);
        let mut t = rig(vec![]);
        let d = direct_packet([4, 3, 1], 0x41 | INITIATOR_PARTIAL_TG_EN);
        assert_eq!(t.dispatch(&d, p, &regs_for(READER_AT, TABLE)), Verdict::Skip(refusal::PARTIAL_TG_EN_WITHOUT_COUNTS));
        // The L1 invalidate bits have no effect.
        let d = direct_packet([4, 3, 1], 0x41 | INITIATOR_SCALAR_L1_INV_VOL | INITIATOR_VECTOR_L1_INV_VOL);
        assert_eq!(t.dispatch(&d, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.gpu.lock().runs[0].1, Launch::Direct([4, 3, 1]));
        // RESTORE stays an unknown bit (no source defines what it does).
        assert_eq!(t.dispatch(&direct_packet([4, 3, 1], 0x41 | 1 << 8), p, &regs_for(READER_AT, TABLE)), Verdict::SkipDetail(refusal::INITIATOR_BITS_UNKNOWN, 1 << 8));
        assert_eq!(t.gpu.lock().runs.len(), 1);
    }

    #[test]
    fn ordered_append_and_tunnel_bits_change_nothing_a_program_without_ordered_count_reads_and_are_counted() {
        use crate::gpu::native_frame::images::name;
        let p = hash_of(&READER);
        // Each bit alone, and both append bits: the launch is the plain one and the census rows name the bit.
        for (bits, rows) in [
            (INITIATOR_ORDERED_APPEND_ENBL, vec![name::DISPATCH_ORDERED_APPEND_NOOP]),
            (INITIATOR_ORDERED_APPEND_MODE, vec![name::DISPATCH_ORDERED_APPEND_NOOP]),
            (INITIATOR_ORDERED_APPEND, vec![name::DISPATCH_ORDERED_APPEND_NOOP]),
            (INITIATOR_TUNNEL_ENABLE, vec![name::DISPATCH_TUNNEL_NOOP]),
            (INITIATOR_ORDERED_APPEND | INITIATOR_TUNNEL_ENABLE, vec![name::DISPATCH_ORDERED_APPEND_NOOP, name::DISPATCH_TUNNEL_NOOP]),
        ] {
            let mut t = rig(vec![]);
            assert_eq!(t.dispatch(&direct_packet([4, 3, 1], 0x41 | bits), p, &regs_for(READER_AT, TABLE)), Verdict::Done, "{bits:#x}");
            assert_eq!(t.gpu.lock().runs[0].1, Launch::Direct([4, 3, 1]), "{bits:#x}");
            assert_eq!(t.images.launch_notes, rows, "{bits:#x}");
            assert!(t.holes.0.is_empty(), "{:?}", t.holes.0);
        }
        // Must change nothing: the initiators of the saved frames (0x41, 0x61) count nothing and launch as before.
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([4, 3, 1], 0x41), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.dispatch(&direct_packet([4, 3, 1], 0x61), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert!(t.images.launch_notes.is_empty());
        // An indirect dispatch takes the bits the same way and still launches by its arguments.
        let mut t = rig(vec![]);
        t.ring = 0x9000;
        let indirect = DispatchPacket { groups: None, indirect: Some(GuestRange { base: ARGS, len: 12 }), initiator: 0x41 | INITIATOR_ORDERED_APPEND | INITIATOR_TUNNEL_ENABLE, predicated: false };
        assert_eq!(t.dispatch(&indirect, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert!(matches!(t.gpu.lock().runs[0].1, Launch::Indirect { .. }));
        assert_eq!(t.images.launch_notes, vec![name::DISPATCH_ORDERED_APPEND_NOOP, name::DISPATCH_TUNNEL_NOOP]);
        // With the enable clear nothing launches and the bits count nothing (the dispatch is the no-op).
        let mut t = rig(vec![]);
        let mut d = direct_packet([4, 3, 1], 0);
        d.initiator = INITIATOR_ORDERED_APPEND | INITIATOR_TUNNEL_ENABLE;
        assert_eq!(t.dispatch(&d, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.images.launch_notes, vec![name::COMPUTE_SHADER_EN_CLEAR_NOOP]);
        assert!(t.gpu.lock().runs.is_empty());
    }

    #[test]
    fn ordered_append_with_a_gws_or_ordered_count_program_is_refused_on_any_queue_and_without_the_bits_runs_as_before() {
        let gfx = At { queue: crate::gpu::GFX, ..at() };
        let gws = [0xD800_0000 | 0x19 << 18 | 1 << 17, 0, 0xbf81_0000];
        for bit in [INITIATOR_ORDERED_APPEND_ENBL, INITIATOR_ORDERED_APPEND_MODE, INITIATOR_ORDERED_APPEND] {
            for (queue, name) in [(at(), refusal::ORDERED_APPEND_WITH_ORDERED_COUNT), (gfx, refusal::GFX_DISPATCH_ORDER_UNPROVEN)] {
                let (mut t, p) = atomic_rig(&gws);
                let v = t.dispatch_at(&queue, &direct_packet([1, 1, 1], 0x41 | bit), p, &regs_for(WRITER_AT, TABLE + 0x800));
                assert_eq!(v, Verdict::Skip(name), "{bit:#x} queue {}", queue.queue);
                assert_eq!((t.holes.0[0].name.as_str(), t.holes.0[0].addr), (name, WRITER_AT));
                assert!(t.gpu.lock().runs.is_empty(), "nothing was recorded");
                assert!(t.images.launch_notes.is_empty());
            }
        }
        // Must change nothing: the same program on a compute queue without the bits is not refused by the new name (it goes on to the checks it always had;
        // the store makes no program of a GWS instruction), and TUNNEL_ENABLE alone takes the same way and is counted.
        let (mut t, p) = atomic_rig(&gws);
        let v = t.dispatch(&direct_packet([1, 1, 1], 0x41), p, &regs_for(WRITER_AT, TABLE + 0x800));
        assert_ne!(v, Verdict::Skip(refusal::ORDERED_APPEND_WITH_ORDERED_COUNT));
        assert!(t.images.launch_notes.is_empty());
        let (mut t, p) = atomic_rig(&gws);
        let v = t.dispatch(&direct_packet([1, 1, 1], 0x41 | INITIATOR_TUNNEL_ENABLE), p, &regs_for(WRITER_AT, TABLE + 0x800));
        assert_ne!(v, Verdict::Skip(refusal::ORDERED_APPEND_WITH_ORDERED_COUNT));
        assert_eq!(t.images.launch_notes, vec![crate::gpu::native_frame::images::name::DISPATCH_TUNNEL_NOOP]);
    }

    #[test]
    fn an_indirect_dispatch_with_a_start_on_any_axis_stays_refused_by_name_and_with_the_start_forced_or_zero_launches_by_its_arguments() {
        let p = hash_of(&READER);
        let indirect = DispatchPacket { groups: None, indirect: Some(GuestRange { base: ARGS, len: 12 }), initiator: 0x41, predicated: false };
        let mut t = rig(vec![]);
        t.ring = 0x9000;
        for axis in 0..3u32 {
            let mut r = regs_for(READER_AT, TABLE);
            r.set(Space::Sh, REG_START_X + axis, 3);
            assert_eq!(t.dispatch(&indirect, p, &r), Verdict::Skip(refusal::INDIRECT_DISPATCH_START_OFFSET), "axis {axis}");
            // FORCE_START_AT_000 (PAL and RADV write it on every indirect dispatch) takes the start as zero: launched by the arguments.
            let forced = DispatchPacket { initiator: 0x41 | INITIATOR_FORCE_START_AT_000, ..indirect };
            assert_eq!(t.dispatch(&forced, p, &r), Verdict::Done, "axis {axis}");
        }
        assert_eq!(t.gpu.lock().runs.len(), 3);
        // Must change nothing: a zero start is the plain indirect launch.
        assert_eq!(t.dispatch(&indirect, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.gpu.lock().runs.len(), 4);
        assert!(t.gpu.lock().runs.iter().all(|r| matches!(r.1, Launch::Indirect { .. })));
    }

    #[test]
    fn an_indirect_dispatch_launches_from_the_engines_ring_and_its_arguments_are_never_read() {
        use crate::gpu::native_frame::resolve::Kind;
        let mut t = rig(vec![]);
        t.ring = 0x9000;
        let p = hash_of(&READER);
        let indirect = DispatchPacket { groups: None, indirect: Some(GuestRange { base: ARGS, len: 12 }), initiator: INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        assert_eq!(t.dispatch(&indirect, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        // The arguments are declared as an indirect read; the launch is from the ring (the fake's buffer 51), where the args job
        // writes them: the job names the arena place by its device address, 12-byte records, no thread dimensions.
        assert_eq!(t.rec.log, vec!["buffer 0x2000+0x40 Read".to_string(), "buffer 0x3000+0xc Indirect".to_string()]);
        assert_eq!(t.gpu.lock().runs[0].1, Launch::Indirect { buffer: vk::Buffer::from_raw(51), offset: 0, word: 0 });
        let job = t.gpu.lock().resolved.iter().flatten().find(|j| j.kind == Kind::Args).cloned().expect("an args job");
        let a = job.args.clone().unwrap();
        assert_eq!((a.form, a.count, a.flags, a.src_stride, a.dst_stride, a.guest, a.limits), (rdna::kernels::ARGS_FORM_DISPATCH, 1, 0, 12, 12, ARGS, [65535; 3]));
        assert_eq!((job.block.0, job.block.1), (vk::Buffer::from_raw(51), 0));
        // Thread dimensions: the job turns them into groups (the program's local size is the divisor); no CPU read of the words. The last group's
        // counts are made by the job too (covcomp3): it writes them to the dword of the command's SGPR block the module reads
        // (`ring::CS_TAIL_DWORD`), and the launch pushes the flags that tell the module to read them and to apply them in the last group only.
        t.store.0.get_mut(&p).expect("the reader's program").partial_tail = true;
        let d = DispatchPacket { initiator: INITIATOR_USE_THREAD_DIMENSIONS | INITIATOR_COMPUTE_SHADER_EN, ..indirect };
        // (The reader hands the consumer the canonical registers `whole_launch` makes: the last group's counts are in `Regs::tail`.)
        let canon = |packet: DispatchPacket, regs: &Regs| whole_launch(&Ok(packet), regs).map_or((packet, regs.clone()), |(p, c)| (p.unwrap(), c));
        let (dp, dr) = canon(d, &regs_for(READER_AT, TABLE));
        assert!(dr.tail.indirect_dims);
        assert_eq!(t.dispatch(&dp, p, &dr), Verdict::Done);
        assert_eq!(t.gpu.lock().runs[1].1, Launch::Indirect { buffer: vk::Buffer::from_raw(51), offset: 16, word: rdna::translate::ring::CS_PARTIAL_FROM_BLOCK | rdna::translate::ring::CS_PARTIAL_BY_LAST_GROUP });
        let jobs: Vec<_> = t.gpu.lock().resolved.iter().flatten().filter_map(|j| j.args.clone().map(|a| (a, j.block))).collect();
        let flags: Vec<u32> = jobs.iter().map(|(a, _)| a.flags).collect();
        assert_eq!(flags, vec![0, rdna::kernels::ARGS_THREAD_DIMS | rdna::kernels::ARGS_TAIL_WORD]);
        let (second, _) = &jobs[1];
        // (The fake uploads the second command's block to buffer 50 at 0x200: the dword is `CS_TAIL_DWORD` of that block, by device address.)
        assert_eq!(second.tail_dst, 0x4_0000_0000 + 50 + 0x200 + 4 * u64::from(rdna::translate::ring::CS_TAIL_DWORD), "the dword of the command's own SGPR block");
        assert_eq!(jobs[0].0.tail_dst, 0, "a launch with whole groups has no tail dword");
        // A program that was made without the word cannot take a launch whose tail the device makes: refused by name, nothing recorded.
        t.store.0.get_mut(&p).expect("the reader's program").partial_tail = false;
        assert_eq!(t.dispatch(&dp, p, &dr), Verdict::SkipDetail(refusal::PARTIAL_TAIL_MODULE_UNMASKED, 0));
        assert_eq!(t.gpu.lock().runs.len(), 2);
        t.store.0.get_mut(&p).expect("the reader's program").partial_tail = true;
        // PARTIAL_TG_EN counts on an indirect launch (covcomp3): the counts are the push word's, applied in the launch's last group on each axis
        // (the groups are the device's), and no job writes a tail dword.
        let mut r = regs_for(READER_AT, TABLE);
        r.set(Space::Sh, REG_NUM_THREAD_X, LOCAL[0] | (5 << 16));
        r.set(Space::Sh, REG_NUM_THREAD_X + 1, 1 | (1 << 16));
        r.set(Space::Sh, REG_NUM_THREAD_X + 2, 1 | (1 << 16));
        let counts = DispatchPacket { initiator: INITIATOR_PARTIAL_TG_EN | INITIATOR_COMPUTE_SHADER_EN, ..indirect };
        let (packet, canonical) = whole_launch(&Ok(counts), &r).map_or((counts, r.clone()), |(p, c)| (p.unwrap(), c));
        assert_eq!(t.dispatch(&packet, p, &canonical), Verdict::Done);
        assert_eq!(t.gpu.lock().runs[2].1, Launch::Indirect { buffer: vk::Buffer::from_raw(51), offset: 32, word: 5 | rdna::translate::ring::CS_PARTIAL_BY_LAST_GROUP });
        let last = t.gpu.lock().resolved.iter().flatten().filter_map(|j| j.args.clone()).last().unwrap();
        assert_eq!((last.flags, last.tail_dst), (0, 0));
        // A start offset cannot be an indirect dispatch (Vulkan has no indirect vkCmdDispatchBase): refused by name, nothing read.
        let mut r = regs_for(READER_AT, TABLE);
        r.set(Space::Sh, REG_START_X, 2);
        assert_eq!(t.dispatch(&indirect, p, &r), Verdict::Skip(refusal::INDIRECT_DISPATCH_START_OFFSET));
        assert_eq!(t.gpu.lock().runs.len(), 3);
        assert!(!t.rec.log.iter().any(|l| l.starts_with("read_back")), "{:?}", t.rec.log);
    }

    #[test]
    fn indirect_arguments_in_a_save_hole_are_refused_and_a_shaders_write_is_launched_by_the_device() {
        let indirect = DispatchPacket { groups: None, indirect: Some(GuestRange { base: ARGS, len: 12 }), initiator: INITIATOR_USE_THREAD_DIMENSIONS | INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        let p = hash_of(&READER);
        // A save hole: named by its kind, nothing recorded.
        let mut t = rig(vec![(GuestRange { base: ARGS + 4, len: 4 }, "cpu_write_during_frame".into())]);
        t.ring = 0x9000;
        assert_eq!(t.dispatch(&indirect, p, &regs_for(READER_AT, TABLE)), Verdict::Skip(refusal::DESC_NOT_PROVEN));
        assert_eq!((t.holes.0[0].name.as_str(), t.holes.0[0].addr), ("cpu_write_during_frame", ARGS));
        assert!(t.gpu.lock().runs.is_empty());
        // Written by an earlier dispatch (the writer's V# covers the arguments): the arguments are the device's own words, and
        // the launch is the indirect one, from the args job's copy. Nothing is read, not even as a hint.
        let mut t = rig(vec![]);
        t.ring = 0x9000;
        put(&mut t.arena.bytes, TABLE + 0x800, &vsharp(ARGS, 0x40));
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Done);
        assert_eq!(t.dispatch(&indirect, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert!(matches!(t.gpu.lock().runs.last().unwrap().1, Launch::Indirect { .. }));
        assert!(t.gpu.lock().resolved.iter().flatten().any(|j| j.args.is_some()), "the args job");
    }

    #[test]
    fn the_compute_consumer_does_not_read_back() {
        let compute = include_str!("compute.rs");
        let dispatch = include_str!("compute/dispatch_seal.rs");
        // The only read back is the loop watchdog's own buffer at the frame's end.
        assert_eq!(compute.matches(".read_back(").count(), 0);
        assert_eq!(dispatch.matches(".read_back(").count(), 1);
        assert!(compute.contains("self.gpu.watchdog().and_then(|buffer|"));
        assert!(compute.contains("dispatch_seal::read_watchdog_fence"));
        assert!(dispatch.split_once("fn decide_watchdog_fence").unwrap().1
            .split_once("pub(super) fn read_watchdog_fence").unwrap().0
            .contains("recorder.read_back(source, bytes)"));
    }

    #[test]
    fn predication_and_unknown_initiator_bits_refuse_before_anything_is_read() {
        let mut t = rig(vec![]);
        let p = hash_of(&READER);
        let mut d = direct_packet([1, 1, 1], 0);
        d.predicated = true;
        assert_eq!(t.dispatch(&d, p, &regs_for(READER_AT, TABLE)), Verdict::Skip(refusal::PREDICATION_UNPROVEN));
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 1 << 20), p, &regs_for(READER_AT, TABLE)), Verdict::SkipDetail(refusal::INITIATOR_BITS_UNKNOWN, 1 << 20));
        assert_eq!(t.holes.0.len(), 2);
    }

    #[test]
    fn the_enable_bit_clear_is_a_no_op_and_the_register_field_rules_refuse_through_the_walks_consumer_too() {
        // Rows sh 186, sh 211 to 289 (R11): the same rules as the plain consumer, with their detail, and the saved frames' registers pass.
        let mut t = rig(vec![]);
        let p = hash_of(&READER);
        let mut d = direct_packet([1, 1, 1], 0);
        d.initiator = 0;
        assert_eq!(t.dispatch(&d, p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        let mut r = regs_for(READER_AT, TABLE);
        r.set(Space::Sh, 0x212, 0);
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &r), Verdict::SkipDetail(refusal::FLOAT_MODE_DIFFERS, 0xB848));
        // A float-mode field that differs from the program's own refuses (the register-field rules are the same through this consumer).
        let mut r = regs_for(READER_AT, TABLE);
        r.set(Space::Sh, 0x212, RSRC1_BASELINE & !(1 << 21));
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &r), Verdict::SkipDetail(refusal::FLOAT_MODE_DIFFERS, 0xB848));
        assert_eq!(t.holes.0.len(), 2);
        assert!(t.gpu.lock().runs.is_empty());
        // Where it must change nothing: the registers of the saved frames run as before.
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
    }

    /// image_load v[4:7], v[0:2], s[0:7] dmask 0xf dim 2D; buffer_store_dwordx4 v[4:7], v0, s[8:11] idxen; s_endpgm.
    fn image_program() -> Vec<u32> {
        use rdna::tables::{MIMG, MUBUF};
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        vec![
            (0x3C << 26) | (op(MIMG, "image_load") << 18) | (0xF << 8) | (1 << 3),
            4 << 8,
            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 2 << 16 | 0x80 << 24,
            0xBF81_0000,
        ]
    }

    #[test]
    fn depthfix_native_depth_clear_feeds_a_plain_read_and_indirect_dispatch() {
        use crate::gpu::native_frame::images::{with_depthfix_clear, NativeImages};

        with_depthfix_clear(|images, tsharp, held| {
            let run = |t: &mut Rig, images: &mut NativeImages| {
                let words = image_program();
                let p = hash_of(&words);
                put_program(&mut t.arena, 0x800, &words);
                let (mut regs, _) = image_regs(&words);
                for (i, w) in tsharp.into_iter().chain(vsharp(ARGS, 64)).enumerate() {
                    regs.set(Space::Sh, REG_USER_DATA + i as u32, w);
                }
                let mut prog = program(vec![CsBinding { res: 0, kind: BindKind::Image, writes: false }, buffer(1, true)]);
                prog.rsrc2 = (12 << 1) | (1 << 7);
                t.store.0.insert(p, prog);
                let mut slots = Slots::default();
                slots.0.insert(p, ComputeSlots { sgpr: 0, res: vec![slot(0, 1, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }), slot(1, 2, raw_buffer())], watchdog: None, bindings: 3 });
                let reader = hash_of(&READER);
                slots.0.insert(reader, ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: None, bindings: 2 });
                t.c = SeamCompute::with_census(Arc::new(slots), Box::new(FakeGpu(t.gpu.clone())));

                let io = Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes };
                let mut cx = Ctx::replay(io, images, &t.store, &mut t.unrun);
                cx.ring = 0x9000;
                let write = t.c.dispatch(&at(), &direct_packet([1, 1, 1], 0), p, &regs, &mut cx);
                let args = GuestRange { base: ARGS, len: 12 };
                let indirect = DispatchPacket { groups: None, indirect: Some(args), initiator: INITIATOR_COMPUTE_SHADER_EN, predicated: false };
                let read = t.c.dispatch(&At { seq: at().seq + 1, ..at() }, &indirect, reader, &regs_for(READER_AT, TABLE), &mut cx);
                (write, read)
            };

            let mut t = rig(vec![]);
            assert_eq!(run(&mut t, images), (Verdict::Done, Verdict::Done), "{:?}", t.holes.0);
            assert!(t.rec.log.iter().any(|s| *s == format!("image {} Read", held.image.as_raw())));
            assert!(matches!(t.gpu.lock().runs.last().unwrap().1, Launch::Indirect { .. }));

            images.refused_write_levels(held.base, 0, 0, (0, 1));
            let mut t = rig(vec![]);
            let (writer, consumer) = run(&mut t, images);
            assert_ne!(writer, Verdict::Done);
            assert_eq!(consumer, Verdict::SkipDetail(refusal::INDIRECT_ARGS_UNRUN_WRITER, 0));
            assert!(t.gpu.lock().runs.is_empty());
        });
    }

    #[test]
    fn a_storage_image_and_a_written_buffer_come_through_the_image_store_and_the_arena() {
        let words = image_program();
        let p = hash_of(&words);
        let mut t = rig(vec![]);
        put_program(&mut t.arena, 0x800, &words);
        let rsrc2 = (12 << 1) | (1 << 7);
        let mut prog = program(vec![CsBinding { res: 0, kind: BindKind::Image, writes: false }, buffer(1, true)]);
        prog.rsrc2 = rsrc2;
        t.store.0.insert(p, prog);
        let class = NumClass::Float;
        let slots = ComputeSlots { sgpr: 0, res: vec![slot(0, 1, ResSpec::Image { dim: ImageDim::D2, class, depth: false }), slot(1, 2, raw_buffer())], watchdog: None, bindings: 3 };
        let mut s = Slots::default();
        s.0.insert(p, slots);
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        // T# in user dwords 0..8 (a 2D image), V# in 8..12.
        let mut r = regs_for(MEM + 0x800, 0);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        let tsharp = [0x1000u32, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        for (i, w) in tsharp.iter().chain(vsharp(BUFFER, 256).iter()).enumerate() {
            r.set(Space::Sh, REG_USER_DATA + i as u32, *w);
        }
        let v = t.dispatch(&direct_packet([2, 1, 1], 0), p, &r);
        assert_eq!(v, Verdict::Done, "{:?}", t.holes.0);
        assert_eq!(t.images.textures, vec![(tsharp, false)]);
        assert_eq!(t.rec.log, vec!["buffer 0x2000+0x100 Write".to_string(), "image 70 Read".to_string()]);
        let g = t.gpu.lock();
        assert_eq!(&g.blocks[0][..12], &tsharp.iter().chain(vsharp(BUFFER, 256).iter()).copied().collect::<Vec<_>>()[..]);
        let (descs, _) = &g.runs[0];
        assert_eq!(descs[1], Desc::Sampled { binding: 1, view: vk::ImageView::from_raw(80), layout: LAYOUT_READ });
        assert_eq!(descs[2], Desc::Storage { binding: 2, buffer: vk::Buffer::null(), offset: 0x2000, range: 256 });
        drop(g);
        // The lowering's dimension is not the descriptor's: refused, named.
        let mut s = Slots::default();
        s.0.insert(p, ComputeSlots { sgpr: 0, res: vec![slot(0, 1, ResSpec::Image { dim: ImageDim::D3, class, depth: false }), slot(1, 2, raw_buffer())], watchdog: None, bindings: 3 });
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Skip(refusal::SPEC_DIFFERS));
        // A 2D-or-3D lowering is not one the descriptor's type gives: refused as a differing spec.
        let mut s = Slots::default();
        s.0.insert(p, ComputeSlots { sgpr: 0, res: vec![slot(0, 1, ResSpec::Image { dim: ImageDim::D3OrD2, class, depth: false }), slot(1, 2, raw_buffer())], watchdog: None, bindings: 3 });
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Skip(refusal::SPEC_DIFFERS));
        // A lowering with a second view is refused by the lowering's own name.
        let mut s = Slots::default();
        let mut sl = ComputeSlots { sgpr: 0, res: vec![slot(0, 1, ResSpec::Image { dim: ImageDim::D2, class, depth: false }), slot(1, 2, raw_buffer())], watchdog: None, bindings: 3 };
        sl.res[0].unsupported = Some("image_alt");
        s.0.insert(p, sl);
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Skip(refusal::BINDING_UNSUPPORTED));
        assert_eq!(t.holes.0.last().unwrap().name, "image_alt");
    }

    /// The user dwords of the image program: its T# in 0..8, its V# in 8..12.
    fn image_regs(words: &[u32]) -> (Regs, [u32; 8]) {
        let rsrc2 = (12 << 1) | (1 << 7);
        let mut r = regs_for(MEM + 0x800, 0);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        let tsharp = [0x1000u32, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        for (i, w) in tsharp.iter().chain(vsharp(BUFFER, 256).iter()).enumerate() {
            r.set(Space::Sh, REG_USER_DATA + i as u32, *w);
        }
        let _ = words;
        (r, tsharp)
    }

    fn bindless_rig(words: &[u32], p: u64, rsrc2: u32, bindings: Vec<CsBinding>, res: Vec<ResSlot>, _own_bindings: u32) -> Rig {
        bindless_rig_with(words, p, rsrc2, bindings, res)
    }

    fn bindless_rig_with<C: allwhy::Census>(words: &[u32], p: u64, rsrc2: u32, bindings: Vec<CsBinding>, res: Vec<ResSlot>) -> Rig<C> {
        let mut t = rig_with(vec![]);
        put_program(&mut t.arena, 0x800, words);
        let mut prog = program(bindings);
        prog.rsrc2 = rsrc2;
        prog.object.bindless = true;
        // The fixed layout: buffers by device address, the SGPR block by a push constant, no binding of the set but the table.
        prog.object.addresses = true;
        t.store.0.insert(p, prog);
        let mut s = Slots::default();
        s.0.insert(p, ComputeSlots { sgpr: 0, res, watchdog: None, bindings: 0 });
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        t
    }

    #[test]
    fn bindless_plain_image_uses_the_declared_row_of_the_bound_class() {
        use rdna::translate as tr;
        let words = image_program();
        let p = hash_of(&words);
        let plan = rdna::analysis::analyze_opts(&rdna::decode_program(&words).unwrap(), 12, 0, false);
        let class_at = (tr::res_info_offset(&plan) + tr::IMAGE_CLASS_INFO) as usize;
        let any = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Any, depth: false };
        let classes = [NumClass::Float, NumClass::Sint, NumClass::Uint];
        for (format, class) in [(20, NumClass::Uint), (21, NumClass::Sint), (22, NumClass::Float)] {
            let (mut r, _) = image_regs(&words);
            r.set(Space::Sh, REG_USER_DATA + 1, format << 20);
            let mut rows: Vec<_> = classes.iter().map(|&c| slot(0, tr::bindless_sampled_binding(0, c), any)).collect();
            rows.push(slot(1, 2, raw_buffer()));
            let rig = |rows| bindless_rig(&words, p, (12 << 1) | (1 << 7),
                vec![CsBinding { res: 0, kind: BindKind::Image, writes: false }, buffer(1, true)], rows, 2);
            let mut t = rig(rows.clone());
            assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done, "{:?}", t.holes.0);
            let g = t.gpu.lock();
            assert_eq!(g.requests[0].0, tr::bindless_sampled_binding(0, class));
            assert_eq!(g.blocks[0][class_at], class.code());
            drop(g);
            // A different dimension is not the missing row, even for the same class.
            rows[class.code() as usize].binding = tr::bindless_sampled_binding(1, class);
            let mut t = rig(rows);
            assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r),
                Verdict::Skip(crate::gpu::native_frame::bindless::BINDING_DIFFERS));
            assert!(t.gpu.lock().requests.is_empty());
        }
    }

    #[test]
    fn a_bindless_dispatch_binds_its_image_through_the_table_and_writes_no_descriptor_for_it() {
        use crate::gpu::native_frame::bindless::Purpose;
        let words = image_program();
        let p = hash_of(&words);
        let (r, tsharp) = image_regs(&words);
        let array = rdna::translate::bindless_sampled_binding(0, NumClass::Float);
        let res = vec![slot(0, array, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }), slot(1, 2, raw_buffer())];
        let mut t = bindless_rig(&words, p, (12 << 1) | (1 << 7), vec![CsBinding { res: 0, kind: BindKind::Image, writes: false }, buffer(1, true)], res, 2);
        // The plan the program's code has, as the translator's SGPR data block counts it.
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 12, 0, false);
        let bind_at = rdna::translate::bind_info_offset(&plan) as usize;
        assert_eq!(plan.resources.len(), 2);
        for n in 0..3 {
            assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done, "{:?}", t.holes.0);
            let g = t.gpu.lock();
            let (descs, _) = &g.runs[n];
            // Only the SGPR block and the written buffer are pushed: no image descriptor, and no descriptor of the program's
            // own set for the view.
            assert!(descs.is_empty(), "{descs:?}");
            // The block is the plain block (same words) with the bind block after it: the view's index.
            let b = &g.blocks[n];
            assert_eq!(b.len(), (rdna::translate::sgpr_data_dwords_bindless(&plan) as usize).next_multiple_of(4));
            assert_eq!(&b[..12], &tsharp.iter().chain(vsharp(BUFFER, 256).iter()).copied().collect::<Vec<_>>()[..]);
            assert_eq!(b[bind_at], 1);
            assert_eq!(b[bind_at + rdna::translate::BIND_INFO_DWORDS as usize], 0, "the written buffer has no index");
            // The table is bound for each dispatch (the device binds it once for each recording), the ring is not pushed.
            assert_eq!((g.binds as usize, g.pushes.len()), (n + 1, n + 1));
        }
        let g = t.gpu.lock();
        // One slot, one descriptor write, for the three dispatches: a view already in the table is no write.
        assert_eq!(g.slot_writes, 1);
        assert_eq!(g.requests[0], (array, LAYOUT_READ.as_raw(), Purpose::SampledReadOnly));
        assert!(g.requests.iter().all(|r| *r == g.requests[0]));
        drop(g);
        // A view some binding of the dispatch writes is in the layout that allows both, with the key purpose of it.
        let mut t = bindless_rig(&words, p, (12 << 1) | (1 << 7), vec![CsBinding { res: 0, kind: BindKind::Image, writes: false }, buffer(1, true)],
            vec![slot(0, array, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }), slot(1, 2, raw_buffer())], 2);
        // A slot the table gives in another array than the stored translation declared is refused by name.
        t.c = {
            let mut s = Slots::default();
            s.0.insert(p, ComputeSlots { sgpr: 0, res: vec![slot(0, array + 3, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }), slot(1, 2, raw_buffer())], watchdog: None, bindings: 0 });
            SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())))
        };
        // (the fake gives the slot of the binding asked for: the stored binding it is asked in is the translation's own)
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done);
        assert_eq!(t.gpu.lock().requests[0].0, array + 3);
    }

    /// The program of `image_program` with an image atomic in place of the load: `glc` returns the value the memory held.
    fn image_atomic_program(glc: bool) -> Vec<u32> {
        use rdna::tables::{MIMG, MUBUF};
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        vec![
            (0x3C << 26) | (op(MIMG, "image_atomic_umax") << 18) | (1 << 8) | (1 << 3) | if glc { 1 << 13 } else { 0 },
            4 << 8,
            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 2 << 16 | 0x80 << 24,
            0xBF81_0000,
        ]
    }

    /// covdesc2t4 R3c (COVDESC-0003e): an atomic that returns the value on an unbound T# (all zeros) is bound as the NULL stand-in: the bind block holds 0 (element 0 of the array, the
    /// table's null descriptor: reads and returned values are zero, the atomic is discarded), no slot is asked of the table and no descriptor is written; a device without `nullDescriptor`
    /// refuses the dispatch. An atomic that returns nothing keeps its scratch image and its own slot (must change nothing).
    #[test]
    fn covdesc2t4_a_returning_atomic_on_an_unbound_t_sharp_binds_the_null_slot() {
        use crate::gpu::native_frame::images::{StandIn, unbound_null_words_of, unbound_words_of};
        let storage = rdna::translate::bindless_storage_binding(0, NumClass::Uint);
        for glc in [true, false] {
            let words = image_atomic_program(glc);
            let p = hash_of(&words);
            let (mut r, _) = image_regs(&words);
            // The unbound T#: all zeros.
            for i in 0..8 {
                r.set(Space::Sh, REG_USER_DATA + i, 0);
            }
            let res = vec![slot(0, storage, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Uint, depth: false }), slot(1, 2, raw_buffer())];
            let mut t = bindless_rig(&words, p, (12 << 1) | (1 << 7), vec![CsBinding { res: 0, kind: BindKind::Image, writes: true }, buffer(1, true)], res, 2);
            let insts = rdna::decode_program(&words).unwrap();
            let plan = rdna::analysis::analyze_opts(&insts, 12, 0, false);
            let bind_at = rdna::translate::bind_info_offset(&plan) as usize;
            // A device that has the feature: the null slot for the returning atomic, the scratch image for the other.
            crate::gpu::vk::made_up_null_descriptor(Some(true));
            assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done, "glc {glc}: {:?}", t.holes.0);
            let g = t.gpu.lock();
            assert!(g.runs[0].0.is_empty(), "no descriptor is written: {:?}", g.runs[0].0);
            if glc {
                assert_eq!(t.images.textures, vec![(unbound_null_words_of(StandIn::Uint, 9, 1), true)]);
                assert_eq!(g.blocks[0][bind_at], 0, "element 0 of the array: the null descriptor");
                assert!(g.requests.is_empty(), "the table is asked for no slot: {:?}", g.requests);
            } else {
                assert_eq!(t.images.textures, vec![(unbound_words_of(StandIn::Uint, 9, 1, true), true)]);
                assert_ne!(g.blocks[0][bind_at], 0, "the scratch image has its own slot");
                assert_eq!(g.requests.len(), 1);
            }
            drop(g);
            // A device without the feature refuses the returning atomic by the image store's name, and nothing is bound.
            if glc {
                let mut t = bindless_rig(&words, p, (12 << 1) | (1 << 7), vec![CsBinding { res: 0, kind: BindKind::Image, writes: true }, buffer(1, true)],
                    vec![slot(0, storage, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Uint, depth: false }), slot(1, 2, raw_buffer())], 2);
                crate::gpu::vk::made_up_null_descriptor(Some(false));
                assert!(matches!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Skip(_)));
                assert!(t.gpu.lock().runs.is_empty());
            }
            crate::gpu::vk::made_up_null_descriptor(None);
        }
    }


    /// A sample and store followed by 23 dwords of scalar loads from the buffer's base pair s[12:13], so the fixed block is 94 dwords.
    fn sample_program(form: &str) -> Vec<u32> {
        use rdna::tables::{MIMG, MUBUF};
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        vec![
            (0x3C << 26) | (op(MIMG, form) << 18) | (0xF << 8) | (1 << 3),
            4 << 8 | 2 << 21,
            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 3 << 16 | 0x80 << 24,
            // s_load_dwordx16, x4, x2, x1 into scratch SGPRs, from a part of the buffer the dispatch does not write.
            0xf410_0806, 0xfa00_0080,
            0xf408_0806, 0xfa00_00c0,
            0xf404_0806, 0xfa00_00d0,
            0xf400_0806, 0xfa00_00d8,
            // s_waitcnt; s_endpgm.
            0xbf8c_c07f,
            0xBF81_0000,
        ]
    }

    // Two DIM 2 images and a shared sampler. The first T# is supplied directly,
    // the other through s_load_dwordx8 s[16:23], s[12:13], 128.
    fn runtime_pair_rig(first: [u32; 8], second: [u32; 8], edit: impl FnOnce(&mut Vec<ResSlot>)) -> (Rig, Regs, u64, rdna::analysis::Plan) {
        let mut words = sample_program("image_sample_lz");
        words[0] = (words[0] & !(7 << 3)) | (2 << 3);
        let next = [0xf40c_0406, 0xfa00_0080, 0xbf8c_c07f, words[0], words[1] | (4 << 16)];
        words.splice(2..2, next);
        let p = hash_of(&words);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 16, 0, false);
        assert_eq!(runtime_sampled_images(&insts, &plan), [0, 2]);
        assert_eq!(tr::sampler_pairs(&plan), [(0, 1), (2, 1)]);
        let spec = ResSpec::Image { dim: ImageDim::D3OrD2, class: NumClass::Float, depth: false };
        let row = |i, dim| slot(i, tr::bindless_sampled_binding(tr::bindless_dim(dim), NumClass::Float), spec);
        let alt = |i| ResSlot { unsupported: Some("image_alt"), ..row(i, ImageDim::D2) };
        let mut rows = vec![row(0, ImageDim::D3), alt(0), slot(1, tr::BINDLESS_SAMPLERS, ResSpec::Sampler),
            row(2, ImageDim::D3), alt(2), slot(3, 3, raw_buffer())];
        edit(&mut rows);
        let bindings = vec![
            CsBinding { res: 0, kind: BindKind::Image, writes: false },
            CsBinding { res: 1, kind: BindKind::Sampler, writes: false },
            CsBinding { res: 2, kind: BindKind::Image, writes: false },
            buffer(3, true),
        ];
        let rsrc2 = (16 << 1) | (1 << 7);
        let mut t = bindless_rig(&words, p, rsrc2, bindings, rows, 0);
        put(&mut t.arena.bytes, BUFFER + 128, &second);
        let mut regs = regs_for(MEM + 0x800, 0);
        regs.set(Space::Sh, REG_RSRC2, rsrc2);
        let sampler = [1, 0, 0, 0];
        for (k, &w) in first.iter().chain(&sampler).chain(&vsharp(BUFFER, 256)).enumerate() {
            regs.set(Space::Sh, REG_USER_DATA + k as u32, w);
        }
        (t, regs, p, plan)
    }

    #[test]
    fn runtime_pair_images_write_only_the_selected_words_and_keep_shared_sampler_rows() {
        let d2 = [0x1000, (56 << 20) | (3 << 30), 3 << 14, (9 << 28) | (9 << 20) | 0xfac, 0, 0x0070_0000, 0, 0];
        let d3 = [0x2000, 56 << 20, 0, 10 << 28, 3, 0, 0, 0];
        for (first, second) in [(d2, d3), (d3, d2), (d2, d2)] {
            let (mut t, r, p, plan) = runtime_pair_rig(first, second, |_| {});
            assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done, "{:?}", t.holes.0);
            assert_eq!(t.images.textures, [(first, false), (second, false)]);
            let g = t.gpu.lock();
            let block = &g.blocks[0];
            let at = tr::bind_info_offset(&plan) as usize;
            let pairs = tr::sampler_pairs(&plan);
            for (k, words) in [first, second].into_iter().enumerate() {
                let (dim, active) = if words == d2 { (ImageDim::D2, 1) } else { (ImageDim::D3, 0) };
                let binding = tr::bindless_sampled_binding(tr::bindless_dim(dim), NumClass::Float);
                let index = g.slots[&(80, LAYOUT_READ.as_raw(), binding)];
                let row = at + tr::BIND_INFO_DWORDS as usize * (2 * k);
                assert_ne!(index, 0);
                assert_eq!((block[row + active], block[row + 1 - active]), (index, 0));
                let pair = tr::pair_row_offset(&plan, &pairs, k) as usize;
                assert_eq!(&block[pair..pair + 2], &[g.slots[&(90, -1, tr::BINDLESS_SAMPLERS)], 0]);
            }
        }
    }

    #[test]
    fn runtime_pair_images_refuse_incomplete_rows_wrong_types_and_nulls() {
        let d2 = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        for case in 0..12 {
            let mut first = d2;
            match case {
                0 => first[0] = 0,
                1 => first[1] = 0,
                2 => first[1] = 20 << 20,
                3 => first[3] = 13 << 28,
                4 => first[3] = 0,
                _ => {}
            }
            let (mut t, r, p, _) = runtime_pair_rig(first, d2, |rows| match case {
                5 => { rows.remove(1); }
                6 => rows[1].unsupported = None,
                7 => rows[1].binding = rows[0].binding,
                8 => rows[0].binding = rows[1].binding,
                9 => rows[1].mips = true,
                10 => rows.push(rows[1]),
                11 => rows[1].spec = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false },
                _ => {}
            });
            assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Skip(refusal::SPEC_DIFFERS), "case {case}");
            assert!(t.gpu.lock().runs.is_empty());
            assert!(t.images.textures.is_empty());
        }
    }

    #[test]
    fn runtime_pair_images_refuse_unproven_shared_sampler() {
        let d2 = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        let (mut t, mut r, p, _) = runtime_pair_rig(d2, d2, |_| {});
        r.unprove_range(Space::Sh, REG_USER_DATA + 8, 1);
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Skip(refusal::SPEC_DIFFERS));
        assert!(t.gpu.lock().runs.is_empty());
    }

    #[test]
    fn runtime_pair_images_preserve_fixed_d3_refusal_and_ordinary_d3_binding() {
        for ty in [9, 10] {
            let first = [0x1000, 56 << 20, 0, ty << 28, 0, 0, 0, 0];
            let (mut t, r, p, plan) = runtime_pair_rig(first, first, |rows| {
                rows.retain(|s| s.unsupported.is_none());
                for row in rows.iter_mut().filter(|s| s.res == 0 || s.res == 2) {
                    row.spec = ResSpec::Image { dim: ImageDim::D3, class: NumClass::Float, depth: false };
                }
            });
            let v = t.dispatch(&direct_packet([2, 1, 1], 0), p, &r);
            if ty == 9 {
                assert_eq!(v, Verdict::Skip(refusal::SPEC_DIFFERS));
            } else {
                assert_eq!(v, Verdict::Done, "{:?}", t.holes.0);
                let g = t.gpu.lock();
                let at = tr::bind_info_offset(&plan) as usize;
                assert_ne!(g.blocks[0][at], 0);
                assert_eq!(g.blocks[0][at + 1], 0);
            }
        }
    }

    /// The dispatch of `sample_program(form)` through a bindless rig whose stored program has the LOD feedback (`lod_stats`) or not, and the
    /// bound T# (`w5`, `w6`: its counter enable and bank). Returns the rig after one dispatch on `queue`, its verdict, and the plan.
    fn lod_dispatch(form: &str, lod_stats: bool, w5: u32, w6: u32, queue: u32, feed: (u64, bool)) -> (Rig, Verdict, rdna::analysis::Plan) {
        let words = sample_program(form);
        let p = hash_of(&words);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 16, 0, false);
        use rdna::analysis::ResKind;
        assert_eq!(plan.resources.iter().map(|r| r.kind).collect::<Vec<_>>(), vec![ResKind::Image, ResKind::Sampler, ResKind::Buffer]);
        let array = rdna::translate::bindless_sampled_binding(0, NumClass::Float);
        let rsrc2 = (16 << 1) | (1 << 7);
        let res = vec![slot(0, array, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }), slot(1, 0, ResSpec::Sampler), slot(2, 2, raw_buffer())];
        let bindings = vec![
            CsBinding { res: 0, kind: BindKind::Image, writes: false },
            CsBinding { res: 1, kind: BindKind::Sampler, writes: false },
            buffer(2, true),
        ];
        let mut t = bindless_rig(&words, p, rsrc2, bindings, res, 3);
        t.store.0.get_mut(&p).unwrap().object.lod_stats = lod_stats;
        {
            let mut g = t.gpu.lock();
            g.lod_feed = feed;
            g.lod_point = Some((7, 11));
        }
        let mut r = regs_for(MEM + 0x800, 0);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        // The T# (2D, 6 levels, the counter enable and bank asked for), an S#, the V# of the written buffer.
        let tsharp = [0x1000u32, 56 << 20, 0, 9 << 28 | 5 << 16, 0, w5, w6, 0];
        let sampler = [0x0000_0001u32, 0, 0, 0];
        for (i, w) in tsharp.iter().chain(sampler.iter()).chain(vsharp(BUFFER, 256).iter()).enumerate() {
            r.set(Space::Sh, REG_USER_DATA + i as u32, *w);
        }
        let v = t.dispatch_at(&At { queue, ..at() }, &direct_packet([2, 1, 1], 0), p, &r);
        (t, v, plan)
    }

    const FEED: u64 = 0x9_0000_1000;

    #[test]
    fn a_dispatch_of_a_program_with_the_feedback_gets_the_buffer_s_address_and_the_info_word_of_its_counted_t_sharp() {
        let counted = 1 << 25;
        for form in ["image_sample_l", "image_sample_lz"] {
            // The graphics queue, the device offers it: the address after the fixed layout's own dwords, the info word in the image's info block, no taint.
            for bank in [0u32, 1, 9, 128, 255] {
                let (t, v, plan) = lod_dispatch(form, true, counted, bank, crate::gpu::GFX, (FEED, true));
                assert_eq!(v, Verdict::Done, "{form}: {:?}", t.holes.0);
                let g = t.gpu.lock();
                let b = &g.blocks[0];
                let (feed_at, info_at) = (rdna::translate::lod_feed_offset(&plan) as usize, rdna::translate::res_info_offset(&plan) as usize);
                assert_eq!(rdna::translate::sgpr_data_dwords_bindless(&plan) + 2, 96, "the former padded length");
                assert_eq!(feed_at + 1, 96, "the high word that used to be out of bounds");
                assert_eq!(b.len(), 100, "{form}: the first four-dword boundary past both address words");
                assert_eq!((b[feed_at], b[feed_at + 1]), (FEED as u32, (FEED >> 32) as u32), "{form}");
                assert_eq!(b[info_at], rdna::translate::lodfeed::info_word(bank, 0, 6, 0), "{form} bank {bank}");
                assert!(g.lod_notes.is_empty(), "{form}: {:?}", g.lod_notes);
            }
            // The T# does not count: the address is there (the shader looks at the T#'s word), the image's info word is 0, nothing is named.
            let (t, v, plan) = lod_dispatch(form, true, 0, 5, crate::gpu::GFX, (FEED, true));
            assert_eq!(v, Verdict::Done);
            let g = t.gpu.lock();
            let b = &g.blocks[0];
            assert_eq!(b[rdna::translate::lod_feed_offset(&plan) as usize], FEED as u32);
            assert_eq!(b[rdna::translate::res_info_offset(&plan) as usize], 0);
            assert!(g.lod_notes.is_empty());
        }
    }

    #[test]
    fn a_counted_dispatch_of_another_queue_is_named_and_one_without_the_buffer_or_the_device_s_offer_counts_nothing() {
        let counted = 1 << 25;
        // A queue that is not the graphics queue: counted, and named for the packet by the dispatch's own point.
        let (t, v, plan) = lod_dispatch("image_sample_lz", true, counted, 3, 0x50, (FEED, true));
        assert_eq!(v, Verdict::Done);
        {
            let g = t.gpu.lock();
            assert_eq!(g.lod_notes, vec![(refusal_name::OTHER_QUEUE, Some((7, 11)))]);
            assert_eq!(g.blocks[0][rdna::translate::res_info_offset(&plan) as usize], rdna::translate::lodfeed::info_word(3, 0, 6, 0));
        }
        // The engine made no feedback buffer: the shader finds no address and counts nothing; the interval is named.
        let (t, v, plan) = lod_dispatch("image_sample_lz", true, counted, 3, crate::gpu::GFX, (0, true));
        assert_eq!(v, Verdict::Done);
        {
            let g = t.gpu.lock();
            assert_eq!(g.lod_notes, vec![(refusal_name::UNAVAILABLE, Some((7, 11)))]);
            assert_eq!(g.blocks[0][rdna::translate::lod_feed_offset(&plan) as usize], 0);
            assert_eq!(g.blocks[0][rdna::translate::res_info_offset(&plan) as usize], 0);
        }
        // A store of a device that offered it, run on one that does not: named by what the device lacks, no address, no info.
        let (t, v, plan) = lod_dispatch("image_sample_lz", true, counted, 3, crate::gpu::GFX, (FEED, false));
        assert_eq!(v, Verdict::Done);
        {
            let g = t.gpu.lock();
            assert_eq!(g.lod_notes, vec![(refusal_name::SUBGROUP_NOT_OFFERED, Some((7, 11)))]);
            assert_eq!(g.blocks[0][rdna::translate::lod_feed_offset(&plan) as usize], 0);
        }
    }

    /// Must change nothing: a program stored without the feedback has the block it always had, no address and no info word, and each counted T#
    /// it binds is named as before; one that binds no counted T# is not named at all.
    #[test]
    fn a_program_stored_without_the_feedback_is_the_dispatch_it_was() {
        let counted = 1 << 25;
        for queue in [crate::gpu::GFX, 0x50] {
            let (t, v, plan) = lod_dispatch("image_sample_lz", false, counted, 3, queue, (FEED, true));
            assert_eq!(v, Verdict::Done);
            let g = t.gpu.lock();
            let b = &g.blocks[0];
            assert_eq!(b.len(), (rdna::translate::sgpr_data_dwords_bindless(&plan) as usize).next_multiple_of(4));
            assert_eq!(b[rdna::translate::res_info_offset(&plan) as usize], 0);
            assert_eq!(g.lod_notes, vec![(refusal_name::FORM_NOT_FIXED, Some((7, 11)))]);
            drop(g);
            let (t, v, _) = lod_dispatch("image_sample_lz", false, 0, 3, queue, (FEED, true));
            assert_eq!(v, Verdict::Done);
            assert!(t.gpu.lock().lod_notes.is_empty());
        }
    }

    /// s_and_b32 s2, s2, 3; s_lshl_b32 s2, s2, 5; s_load_dwordx8 s[8:15], s[0:1], s2; s_waitcnt; image_load v[4:7], v[0:2], s[8:15]; buffer_store_dwordx4 v[4:7], v0, s[4:7].
    fn table_program() -> Vec<u32> {
        use rdna::tables::{MIMG, MUBUF};
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        vec![
            // s_and_b32 s2, s2, 3; s_lshl_b32 s2, s2, 5: the offset of the entry picked at run time is a whole number of entries, at
            // most three in (the proven extent: four entries, 128 bytes).
            (0b10 << 30) | (op(rdna::tables::SOP2, "s_and_b32") << 23) | (2 << 16) | ((128 + 3) << 8) | 2,
            (0b10 << 30) | (op(rdna::tables::SOP2, "s_lshl_b32") << 23) | (2 << 16) | ((128 + 5) << 8) | 2,
            0xf40c_0200, 0x0400_0000, 0xbf8c_c07f,
            (0x3C << 26) | (op(MIMG, "image_load") << 18) | (0xF << 8) | (1 << 3),
            4 << 8 | 2 << 16,
            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 1 << 16 | 0x80 << 24,
            0xBF81_0000,
        ]
    }

    #[test]
    fn a_bindless_dispatch_with_an_image_table_fills_its_table_block_and_notes_what_the_ring_will_name() {
        use crate::gpu::native_frame::ring::{self, Notes};
        let words = table_program();
        let p = hash_of(&words);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        use rdna::analysis::ResKind;
        assert_eq!(plan.resources.iter().map(|r| r.kind).collect::<Vec<_>>(), vec![ResKind::Global, ResKind::ImageTable, ResKind::Buffer]);
        let array = rdna::translate::bindless_sampled_binding(0, NumClass::Float);
        let float2d = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        let rsrc2 = (8 << 1) | (1 << 7);
        let make = || bindless_rig(&words, p, rsrc2,
            vec![buffer(0, false), CsBinding { res: 1, kind: BindKind::ImageTable, writes: false }, buffer(2, true)],
            vec![slot(0, 3, ResSpec::Global), slot(1, array, float2d), slot(2, 2, raw_buffer())], 3);
        let mut t = make();
        // The table in memory: a float 2D entry, a uint 2D one (not the stored program's kind of view), then no T# at all.
        let entries = TABLE + 0x200;
        put(&mut t.arena.bytes, entries, &[0x1000, 1 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        put(&mut t.arena.bytes, entries + 32, &[0x2000, 5 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        let mut r = regs_for(MEM + 0x800, entries);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        r.set(Space::Sh, REG_USER_DATA + 2, 70 * 32);
        for (i, w) in vsharp(BUFFER, 256).iter().enumerate() {
            r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
        }
        // With no ring in the context the dispatch is refused by name (the shader appends to the ring).
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Skip(refusal::RING_UNAVAILABLE));
        assert!(t.gpu.lock().runs.is_empty());
        // (a refused dispatch notes its writes as unrun, so the dispatch that follows is a fresh rig's)
        let mut t = make();
        put(&mut t.arena.bytes, entries, &[0x1000, 1 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        put(&mut t.arena.bytes, entries + 32, &[0x2000, 5 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        let notes = Notes::default();
        t.ring = 0xA000_0000;
        t.notes = Some(notes.clone());
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done, "{:?}", t.holes.0);
        let g = t.gpu.lock();
        assert_eq!(g.pushes, vec![(at().seq as u32, 0xA000_0000)]);
        let (descs, _) = &g.runs[0];
        assert!(descs.iter().all(|d| matches!(d, Desc::Uniform { .. } | Desc::Storage { .. })), "{descs:?}");
        // The table block: 64 dwords for the one table: entry 0 the view's slot, the rest the null slot.
        let at_table = rdna::translate::table_block_offset(&plan) as usize;
        let b = &g.blocks[0];
        assert_eq!(b.len(), (rdna::translate::sgpr_data_dwords_bindless(&plan) as usize).next_multiple_of(4));
        assert_eq!(b[at_table], 1);
        assert!(b[at_table + 1..at_table + 64].iter().all(|&w| w == 0), "{:?}", &b[at_table..at_table + 64]);
        assert_eq!(g.slot_writes, 1, "one view, one slot");
        assert_eq!(g.requests[0].0, array);
        drop(g);
        // What the shader left in the ring for lanes that selected index 70, entry 1 (the uint view) and entry 5: named from
        // the notes of the command.
        let mut ring_bytes = vec![0u8; ring::HEADER_BYTES + 8 * ring::ENTRY_BYTES];
        ring_bytes[0..4].copy_from_slice(&3u32.to_le_bytes());
        ring_bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
        for (i, (code, addr, extra)) in [(ring::CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, 70u64, 0u64), (ring::CODE_IMAGE_TABLE_ENTRY, 0, 1), (ring::CODE_IMAGE_TABLE_ENTRY, 0, 5)].into_iter().enumerate() {
            let o = ring::HEADER_BYTES + i * ring::ENTRY_BYTES;
            ring_bytes[o..o + 4].copy_from_slice(&(at().seq as u32).to_le_bytes());
            ring_bytes[o + 4..o + 8].copy_from_slice(&code.to_le_bytes());
            ring_bytes[o + 8..o + 16].copy_from_slice(&addr.to_le_bytes());
            ring_bytes[o + 20..o + 24].copy_from_slice(&ring::KIND_HOLE.to_le_bytes());
            ring_bytes[o + 24..o + 32].copy_from_slice(&extra.to_le_bytes());
        }
        let holes = ring::holes_from_bytes_with(&ring_bytes, &notes.take());
        assert_eq!(holes.iter().map(|h| (h.name.as_str(), h.addr)).collect::<Vec<_>>(), vec![
            ("image_table_index_out_of_range", 70),
            ("image_table_entry:resource_spec_differs", 0x2000 << 8),
            ("image_table_entry:beyond_entries", 0),
        ]);
        assert!(holes.iter().all(|h| h.at.is_some_and(|a| a.seq == at().seq)));
    }

    /// The entries of an image table are usable by the format the view will be made of: a format the old table maps (nothing asked of the
    /// device), or one the native map offers on the device (`vkformat::resolve`, the map the entry's view is made by, so the entry
    /// carries the format's channel order: 10_10_10_2 UNORM, UINT and SINT here). The scaled kinds and a device that offers nothing
    /// leave the entry unusable (None), as a T# with no Vulkan format always did.
    #[test]
    fn an_image_table_entry_in_a_format_the_native_map_offers_is_usable() {
        use crate::gpu::native_frame::images::vkformat::made_up_device;
        let words = table_program();
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&insts, 8, 0, &Default::default());
        let mut t = rig(vec![]);
        let entries = TABLE + 0x200;
        // Four 2D entries: RGBA8 (56, the old table), 10_10_10_2 UNORM (44), USCALED (46, no sampled Vulkan format), UINT (48).
        for (k, fmt) in [56u32, 44, 46, 48].into_iter().enumerate() {
            put(&mut t.arena.bytes, entries + 32 * k as u64, &[0x1000 * (k as u32 + 1), fmt << 20, 0, 9 << 28, 0, 0, 0, 0]);
        }
        let user = [entries as u32, (entries >> 32) as u32];
        let stale = crate::gpu::native_frame::issue::arena::RangeSet::default();
        let usable = |t: &Rig| -> Vec<bool> {
            let guest = Guest { arena: &t.arena, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
            let bindings = crate::gpu::native_frame::ranges::RecordedBindings::new(&plan);
            let source = table_source(&guest, &plan, 1, &bindings, &user, 0, &mut ()).unwrap();
            match read_table(&guest, source, false).unwrap_or_else(|e| panic!("{}", e.verdict)) {
                TableRead::Cpu(entries, _) => entries.iter().map(Option::is_some).collect(),
                TableRead::Device(_) => panic!("read on the device"),
            }
        };
        made_up_device(None);
        assert_eq!(usable(&t), vec![true, true, false, true]);
        // A device that offers nothing: the old table's entry stays usable, the native map's are not.
        made_up_device(Some((true, std::collections::HashMap::new())));
        assert_eq!(usable(&t), vec![true, false, false, false]);
        // A device that offers the unsigned normalized form only.
        let f = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
        made_up_device(Some((true, [(vk::Format::A2B10G10R10_UNORM_PACK32, f)].into_iter().collect())));
        assert_eq!(usable(&t), vec![true, true, false, false]);
        made_up_device(None);
    }

    /// A table of no one class (`NumClass::Any`): the stored translation has the table's array of each class, and an entry of any
    /// class is taken (the other spec test of the table above names the uint entry of a float table): each entry goes in the array of
    /// its own T#'s class and its table block word carries the class above `TABLE_CLASS_SHIFT`.
    #[test]
    fn a_table_of_no_one_class_takes_every_entry_in_the_array_of_its_class_and_names_the_class_in_the_word() {
        use crate::gpu::native_frame::ring::Notes;
        let words = table_program();
        let p = hash_of(&words);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        let rows: Vec<u32> = [NumClass::Float, NumClass::Sint, NumClass::Uint].iter().map(|&c| rdna::translate::bindless_sampled_binding(0, c)).collect();
        let any2d = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Any, depth: false };
        let rsrc2 = (8 << 1) | (1 << 7);
        let mut t = bindless_rig(&words, p, rsrc2,
            vec![buffer(0, false), CsBinding { res: 1, kind: BindKind::ImageTable, writes: false }, buffer(2, true)],
            vec![slot(0, 3, ResSpec::Global), slot(1, rows[0], any2d), slot(1, rows[1], any2d), slot(1, rows[2], any2d), slot(2, 2, raw_buffer())], 3);
        let entries = TABLE + 0x200;
        // A float 2D entry (format 1: 8_UNORM-like float class) and a uint 2D one (format 5), as the table above has them.
        put(&mut t.arena.bytes, entries, &[0x1000, 1 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        put(&mut t.arena.bytes, entries + 32, &[0x2000, 5 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        let mut r = regs_for(MEM + 0x800, entries);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        r.set(Space::Sh, REG_USER_DATA + 2, 70 * 32);
        for (i, w) in vsharp(BUFFER, 256).iter().enumerate() {
            r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
        }
        let notes = Notes::default();
        t.ring = 0xA000_0000;
        t.notes = Some(notes.clone());
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done, "{:?}", t.holes.0);
        let g = t.gpu.lock();
        let at_table = rdna::translate::table_block_offset(&plan) as usize;
        let b = &g.blocks[0];
        let class_of = |f: u16| crate::gpu::native_frame::compute::image_num_class(f).unwrap().code();
        let (c0, c1) = (class_of(1), class_of(5));
        assert_ne!(c0, c1, "the two entries are of two classes");
        assert_eq!(b[at_table] >> rdna::translate::TABLE_CLASS_SHIFT, c0);
        assert_eq!(b[at_table + 1] >> rdna::translate::TABLE_CLASS_SHIFT, c1);
        assert!(b[at_table] & ((1 << rdna::translate::TABLE_CLASS_SHIFT) - 1) != 0 && b[at_table + 1] & ((1 << rdna::translate::TABLE_CLASS_SHIFT) - 1) != 0);
        // Each was asked of the array of its own class; none refused.
        assert_eq!(g.requests.iter().map(|r| r.0).collect::<Vec<_>>(), vec![rows[c0 as usize], rows[c1 as usize]]);
        assert!(notes.take().iter().all(|n| n.failed.iter().all(|f| f.0 >= 2)), "no entry of the two is refused");
    }

    /// An entry that is a cube is taken by a table of the cube array form (the one form of a cube), of any class or of the float one.
    #[test]
    fn a_cube_entry_fits_the_cube_array_form_of_a_table() {
        let img = |dim, class| ResSpec::Image { dim, class, depth: false };
        assert!(spec_fits(img(ImageDim::CubeArray, NumClass::Any), img(ImageDim::Cube, NumClass::Uint)));
        assert!(spec_fits(img(ImageDim::CubeArray, NumClass::Float), img(ImageDim::Cube, NumClass::Float)));
        assert!(!spec_fits(img(ImageDim::CubeArray, NumClass::Float), img(ImageDim::Cube, NumClass::Uint)));
        assert!(!spec_fits(img(ImageDim::D2, NumClass::Any), img(ImageDim::Cube, NumClass::Float)));
        assert!(!spec_fits(img(ImageDim::Cube, NumClass::Any), img(ImageDim::D2, NumClass::Float)));
    }

    /// A plain image takes the T# its stored spec takes by the rule of a table's entries, and a 2D T# on a stored 2D-array form is the
    /// one-layer array view whatever its slices (each one the code does not prove is 0 takes Vulkan's layer clamp); everything else is a
    /// different spec.
    #[test]
    fn a_plain_image_fits_by_the_tables_rule_and_a_2d_t_number_on_a_2d_array_form_whatever_its_slices() {
        let img = |dim, class| ResSpec::Image { dim, class, depth: false };
        let facts = |dims: &[u8], clamped: u32| rdna::translate::MimgFacts { dims: dims.iter().copied().collect(), slice_clamped: clamped, ..Default::default() };
        let fit = |slot, have, f: Option<&rdna::translate::MimgFacts>| plain_image_fit(slot, have, f);
        // The same spec, a spec of no one class, a cube on the cube array form.
        assert_eq!(fit(img(ImageDim::D2, NumClass::Float), img(ImageDim::D2, NumClass::Float), None), PlainFit::Fits);
        assert_eq!(fit(img(ImageDim::D2, NumClass::Any), img(ImageDim::D2, NumClass::Uint), None), PlainFit::Fits);
        assert_eq!(fit(img(ImageDim::CubeArray, NumClass::Any), img(ImageDim::Cube, NumClass::Float), None), PlainFit::Fits);
        assert_eq!(fit(img(ImageDim::D2Array, NumClass::Any), img(ImageDim::D2Array, NumClass::Sint), None), PlainFit::Fits);
        // A class, a depth flag or a dimension the stored spec does not take.
        assert_eq!(fit(img(ImageDim::D2, NumClass::Float), img(ImageDim::D2, NumClass::Uint), None), PlainFit::No);
        // The depth flag is the code's (a depth-comparison sample): a T#'s own spec never has it, and a spec without it never takes a compared image.
        assert_eq!(fit(ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: true }, img(ImageDim::D2, NumClass::Float), None), PlainFit::Fits);
        assert_eq!(fit(ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: true }, img(ImageDim::D2, NumClass::Uint), None), PlainFit::No);
        assert_eq!(fit(img(ImageDim::D2, NumClass::Float), ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: true }, None), PlainFit::No);
        assert_eq!(fit(img(ImageDim::D2, NumClass::Any), img(ImageDim::D3, NumClass::Float), None), PlainFit::No);
        assert_eq!(fit(img(ImageDim::D2, NumClass::Any), img(ImageDim::D2Array, NumClass::Float), None), PlainFit::No);
        assert_eq!(fit(img(ImageDim::Cube, NumClass::Any), img(ImageDim::D2, NumClass::Float), None), PlainFit::No);
        // A 2D T# on a 2D-array form: the code names only DIM 5, its slices proven or clamped, one instruction or several.
        let (slot, t) = (img(ImageDim::D2Array, NumClass::Any), img(ImageDim::D2, NumClass::Float));
        for clamped in [0, 1, 4] {
            assert_eq!(fit(slot, t, Some(&facts(&[5], clamped))), PlainFit::ArrayOf2D, "{clamped}");
        }
        // Another dimension the code names, no facts: not the view.
        assert_eq!(fit(slot, t, Some(&facts(&[1, 5], 0))), PlainFit::Unguarded);
        assert_eq!(fit(slot, t, Some(&facts(&[1, 5], 2))), PlainFit::Unguarded);
        assert_eq!(fit(slot, t, None), PlainFit::Unguarded);
        // The array form's own class and depth still decide.
        assert_eq!(fit(img(ImageDim::D2Array, NumClass::Float), img(ImageDim::D2, NumClass::Uint), Some(&facts(&[5], 0))), PlainFit::No);
    }

    /// A table of more than `IMAGE_TABLE_LEN` entries has the rest of them after the block's fixed part: the table's row of the bind
    /// block holds its count and where the rest begin, the block is lengthened by exactly those entries, and a table of no more has
    /// a row with its count and nothing else.
    #[test]
    fn a_table_of_more_than_the_fixed_length_has_its_rest_after_the_fixed_part_of_the_block() {
        use crate::gpu::native_frame::bindless::TableLayout;
        let words = table_program();
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        let fixed = rdna::translate::sgpr_data_dwords_bindless(&plan) as usize;
        let row = rdna::translate::bind_info_offset(&plan) as usize + rdna::translate::BIND_INFO_DWORDS as usize;
        let n_fixed = rdna::translate::IMAGE_TABLE_LEN as usize;
        let mut block = vec![0u32; fixed.next_multiple_of(4)];
        let len = block.len();
        let layout = TableLayout::of(&plan, &[], 1);
        layout.reserve(&mut block, 8);
        assert_eq!((block[row + rdna::translate::TABLE_ROW_OVERFLOW as usize], block[row + rdna::translate::TABLE_ROW_LEN as usize]), (0, 8));
        assert_eq!(block.len(), len, "a table of up to the fixed length adds nothing");
        let entries = layout.entries(layout.reserve(&mut block, 100));
        assert_eq!((block[row + rdna::translate::TABLE_ROW_OVERFLOW as usize], block[row + rdna::translate::TABLE_ROW_LEN as usize]), (len as u32, 100));
        assert_eq!(block.len(), len + 100 - n_fixed);
        let at = rdna::translate::table_block_offset(&plan) as usize;
        assert_eq!(entries.at(0), at);
        assert_eq!(entries.at(n_fixed - 1), at + n_fixed - 1);
        assert_eq!(entries.at(n_fixed), len);
        assert_eq!(entries.at(99), len + 99 - n_fixed);
        // The most a table has is the most a block holds; more is refused by name.
        assert_eq!(table_entries(true, false, Some(32 * u64::from(rdna::translate::IMAGE_TABLE_MAX))), Ok(u64::from(rdna::translate::IMAGE_TABLE_MAX)));
        assert_eq!(table_entries(true, false, Some(32 * (u64::from(rdna::translate::IMAGE_TABLE_MAX) + 1))), Err(refusal::IMAGE_TABLE_OVER));
        assert_eq!(table_entries(true, false, Some(32 * 100)), Ok(100));
    }

    /// A table whose entries a shader of the frame wrote words of is resolved on the device over the extent the analysis proves: one
    /// job for each entry, the words the walk holds as the shader's chains and the others the save's own, each writing the slot index
    /// of its entry into the table block. Nothing is written to the table by the CPU and nothing of the shader's words is read.
    #[test]
    fn a_table_a_shader_wrote_is_resolved_on_the_device_over_the_proven_extent_and_its_words_are_not_read() {
        use crate::gpu::native_frame::resolve::{Kind, Src};
        let words = table_program();
        let p = hash_of(&words);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        let array = rdna::translate::bindless_sampled_binding(0, NumClass::Float);
        let float2d = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        let rsrc2 = (8 << 1) | (1 << 7);
        let mut t = bindless_rig(&words, p, rsrc2,
            vec![buffer(0, false), CsBinding { res: 1, kind: BindKind::ImageTable, writes: false }, buffer(2, true)],
            vec![slot(0, 3, ResSpec::Global), slot(1, array, float2d), slot(2, 2, raw_buffer())], 3);
        let entries = TABLE + 0x200;
        put(&mut t.arena.bytes, entries, &[0x1000, 1 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        let mut r = regs_for(MEM + 0x800, entries);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        r.set(Space::Sh, REG_USER_DATA + 2, 70 * 32);
        for (i, w) in vsharp(BUFFER, 256).iter().enumerate() {
            r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
        }
        t.ring = 0xA000_0000;
        // The second entry's words (32 bytes from entries + 32) are the ones a shader of the frame wrote.
        let run = std::mem::replace(&mut t.arena, memory(vec![]));
        let arena = StaleArena { run, stale: GuestRange { base: entries + 32, len: 32 } };
        let d = direct_packet([2, 1, 1], 0);
        {
            let mut cx = Ctx::replay(Io { arena: &arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            cx.ring = t.ring;
            assert_eq!(t.c.dispatch(&at(), &d, p, &r, &mut cx), Verdict::Done, "{:?}", t.holes.0);
        }
        let g = t.gpu.lock();
        // 128 bytes proven (the offset is at most 3 << 5, plus its entry): four entries, four jobs, one dispatch of the resolver.
        assert_eq!(g.resolved.len(), 1);
        let jobs: Vec<_> = g.resolved[0].iter().filter(|j| j.kind == Kind::Image).collect();
        assert_eq!(jobs.len(), 4, "{:?}", g.resolved[0].iter().map(|j| j.kind).collect::<Vec<_>>());
        let at_table = rdna::translate::table_block_offset(&plan);
        for (k, j) in jobs.iter().enumerate() {
            assert_eq!((j.out, j.expect, j.flags), (at_table + k as u32, array, rdna::kernels::JOB_FLAG_TABLE_ENTRY), "entry {k}");
            assert_eq!(j.words.len(), 8);
        }
        // Entries 0, 2 and 3: the save's words, as the CPU holds them. Entry 1: a chain each, the shader's.
        assert!(jobs[0].words.iter().all(|w| matches!(w, Src::Known(_))), "{:?}", jobs[0].words);
        assert!(jobs[1].words.iter().all(|w| matches!(w, Src::Chain(_))), "{:?}", jobs[1].words);
        assert!(jobs[2..].iter().all(|j| j.words.iter().all(|w| matches!(w, Src::Known(_)))));
        // The CPU wrote no slot of the table: the device does, and the block holds only what the jobs write.
        assert_eq!(g.slot_writes, 0);
        let b = &g.blocks[0];
        assert!(b[at_table as usize..at_table as usize + 64].iter().all(|&w| w == 0));
    }

    /// A table of no one class whose entries a shader wrote is resolved on the device by dimension: each job is flagged classed and
    /// names the program's dimension, so the device takes the view of the entry in whichever array of that dimension its own class
    /// puts it in (no variant of the program, no class read by the CPU from the words).
    #[test]
    fn a_table_of_no_one_class_a_shader_wrote_is_resolved_on_the_device_by_dimension() {
        use crate::gpu::native_frame::resolve::Kind;
        let words = table_program();
        let p = hash_of(&words);
        let array = rdna::translate::bindless_sampled_binding(0, NumClass::Float);
        let any2d = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Any, depth: false };
        let rsrc2 = (8 << 1) | (1 << 7);
        let mut t = bindless_rig(&words, p, rsrc2,
            vec![buffer(0, false), CsBinding { res: 1, kind: BindKind::ImageTable, writes: false }, buffer(2, true)],
            vec![slot(0, 3, ResSpec::Global), slot(1, array, any2d), slot(2, 2, raw_buffer())], 3);
        let entries = TABLE + 0x200;
        put(&mut t.arena.bytes, entries, &[0x1000, 1 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        let mut r = regs_for(MEM + 0x800, entries);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        r.set(Space::Sh, REG_USER_DATA + 2, 70 * 32);
        for (i, w) in vsharp(BUFFER, 256).iter().enumerate() {
            r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
        }
        t.ring = 0xA000_0000;
        let run = std::mem::replace(&mut t.arena, memory(vec![]));
        let arena = StaleArena { run, stale: GuestRange { base: entries + 32, len: 32 } };
        let d = direct_packet([2, 1, 1], 0);
        {
            let mut cx = Ctx::replay(Io { arena: &arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            cx.ring = t.ring;
            assert_eq!(t.c.dispatch(&at(), &d, p, &r, &mut cx), Verdict::Done, "{:?}", t.holes.0);
        }
        let g = t.gpu.lock();
        let jobs: Vec<_> = g.resolved[0].iter().filter(|j| j.kind == Kind::Image).collect();
        assert_eq!(jobs.len(), 4);
        let want = rdna::kernels::JOB_FLAG_TABLE_ENTRY | rdna::kernels::JOB_FLAG_TABLE_CLASSED;
        for (k, j) in jobs.iter().enumerate() {
            assert_eq!((j.expect, j.flags, j.out2), (array, want, rdna::translate::bindless_dim(ImageDim::D2)), "entry {k}");
        }
    }

    #[test]
    fn a_dispatch_with_an_unknown_extent_refuses_before_recording_or_runs_tainted_with_an_empty_table() {
        let words = table_program()[2..].to_vec();
        let p = hash_of(&words);
        let array = rdna::translate::bindless_sampled_binding(0, NumClass::Float);
        let float2d = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        let rsrc2 = (8 << 1) | (1 << 7);
        let make = || bindless_rig(&words, p, rsrc2,
            vec![buffer(0, false), CsBinding { res: 1, kind: BindKind::ImageTable, writes: false }, buffer(2, true)],
            vec![slot(0, 3, ResSpec::Global), slot(1, array, float2d), slot(2, 2, raw_buffer())], 3);
        let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        let d = direct_packet([2, 1, 1], 0);
        let mut t = make();
        t.ring = 0xA000_0000;
        assert_eq!(t.dispatch(&d, p, &r), Verdict::Skip(refusal::IMAGE_TABLE_EXTENT));
        assert_eq!(t.holes.0[0].name, refusal::IMAGE_TABLE_EXTENT);
        assert!(t.rec.log.is_empty() && t.rec.cp_writes.is_empty());
        {
            let gpu = t.gpu.lock();
            assert!(gpu.blocks.is_empty() && gpu.runs.is_empty());
        }
        assert_eq!(t.c.take_table_census().unwrap().rows().last(), Some(("image_table_extent_refused", 1)));

        let mut t = make();
        t.ring = 0xA000_0000;
        t.unrun.run_all = true;
        use allwhy::{CollectWithWhatIf, ReplayDiagnostics};
        let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
        let mut frame = CollectWithWhatIf::start(&totals, 0);
        {
            let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes },
                &mut t.images, &t.store, &mut t.unrun);
            cx.ring = t.ring;
            assert_eq!(t.c.dispatch_what_if(&at(), &d, p, &r, &mut cx, &mut allwhy::Evidence::default(),
                CollectWithWhatIf::what_if(&mut frame)), Verdict::Done, "{:?}", t.holes.0);
        }
        let report = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
        assert!(report.contains("stage=Compute provenance=substitute reason=image_table_empty"), "{report}");
        assert!(!report.contains("origin=store:"), "{report}");
        assert!(t.images.textures.is_empty());
        assert_eq!(t.c.take_table_census().unwrap().rows().last(), Some(("image_table_extent_refused", 1)));
        let reasons = &t.unrun.taint.cmds[&at().cmd()];
        assert!(reasons.iter().any(|r| r.kind == refusal::IMAGE_TABLE_EXTENT));
        assert!(reasons.iter().any(|r| r.kind == "stand_in:image_table_empty"));
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        let layout = TableLayout::of(&plan, &tr::sampler_pairs(&plan), 1);
        let gpu = t.gpu.lock();
        assert_eq!(gpu.runs.len(), 1);
        assert_eq!(TableExtent::read(&gpu.blocks[0], layout.bind).len, 0);
        assert!(gpu.resolved.is_empty());
        assert_eq!(t.images.arena_runs, 0);
        drop(gpu);

        // The same dispatch on the non-census path has the same refusal and no census calls.
        let mut live = bindless_rig_with::<crate::gpu::native_frame::images::NoDiag>(&words, p, rsrc2,
            vec![buffer(0, false), CsBinding { res: 1, kind: BindKind::ImageTable, writes: false }, buffer(2, true)],
            vec![slot(0, 3, ResSpec::Global), slot(1, array, float2d), slot(2, 2, raw_buffer())]);
        live.ring = t.ring;
        assert_eq!(live.dispatch(&d, p, &r), Verdict::Skip(refusal::IMAGE_TABLE_EXTENT));
        assert_eq!(live.c.take_table_census(), None);
    }

    #[test]
    fn an_empty_dispatch_table_keeps_a_comparing_sampler_for_dref() {
        let mut words = table_program()[2..].to_vec();
        // RDNA2 MIMG image_sample_c_lz, with the S# in user SGPRs 0 to 3.
        words[3] |= 0x2f << 18;
        let p = hash_of(&words);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        assert!(plan.inst_res.values().any(|&pair| pair == (1, Some(2))));
        let array = tr::bindless_sampled_binding(0, NumClass::Float);
        let float2d = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        let rsrc2 = (8 << 1) | (1 << 7);
        let sampler = ResSlot { unsupported: Some("compare_sampler"), ..slot(2, tr::BINDLESS_SAMPLERS, ResSpec::Sampler) };
        let mut t = bindless_rig(&words, p, rsrc2,
            vec![buffer(0, false), CsBinding { res: 1, kind: BindKind::ImageTable, writes: false },
                CsBinding { res: 2, kind: BindKind::Sampler, writes: false }, buffer(3, true)],
            vec![slot(0, 3, ResSpec::Global), slot(1, array, float2d), sampler, slot(3, 2, raw_buffer())], 3);
        let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        t.unrun.run_all = true;
        t.ring = 0xA000_0000;
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done, "{:?}", t.holes.0);
        assert_eq!(t.images.samplers, [super::super::bindless::EMPTY_TABLE_COMPARE_SAMPLER]);
        let gpu = t.gpu.lock();
        let pairs = tr::sampler_pairs(&plan);
        let plain = tr::pair_row_offset(&plan, &pairs, 0) as usize;
        assert_eq!(gpu.blocks[0][plain], 0);
        assert_ne!(gpu.blocks[0][plain + tr::IMAGE_TABLE_LEN as usize], 0);
    }

    fn table_pointer_through_vsharp_program(bounded: bool) -> Vec<u32> {
        // S_BUFFER_LOAD_DWORDX2 s[16:17], s[0:3], 8; S_WAITCNT; the table T# load
        // reads from s[16:17] with a 32-byte immediate before the dynamic offset.
        let mut words = vec![(0x3d << 26) | (9 << 18) | (16 << 6), (u32::from(rdna::OP_NULL) << 25) | 8, 0xbf8c_c07f];
        let mut table = table_program();
        table[2] |= 8;
        if bounded {
            table[3] |= 32;
        }
        words.extend_from_slice(if bounded { &table } else { &table[1..] });
        words
    }

    #[test]
    fn a_dispatch_binds_the_independent_target_view_and_taints_a_source_only_pointer() {
        let mut words = table_pointer_through_vsharp_program(false);
        // The dispatch has its own second V# at s[8:11]. S_BUFFER_LOAD_DWORD uses it before s[8:15] is overwritten by the T#.
        words.splice(3..3, [(0x3d << 26) | (8 << 18) | (18 << 6) | 4, u32::from(rdna::OP_NULL) << 25]);
        let p = hash_of(&words);
        let array = tr::bindless_sampled_binding(0, NumClass::Float);
        let float2d = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        let rsrc2 = (12 << 1) | (1 << 7);
        let code = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 12, 0, &Default::default());
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let (table, raw, _) = plan.table_backings[0];
        assert_eq!(plan.resources[table].proven_extent, None);
        let layout = TableLayout::of(&plan, &tr::sampler_pairs(&plan), table);
        let target = TABLE + 64;
        for (target_view, run_all, expected) in [(true, false, Some(3)), (false, false, None), (false, true, Some(0))] {
            let (bindings, slots) = plan.resources.iter().enumerate().map(|(i, res)| {
                let index = i as u32;
                if i == table {
                    (CsBinding { res: index, kind: BindKind::ImageTable, writes: false }, slot(index, array, float2d))
                } else {
                    (buffer(index, res.written), slot(index, 2 + index, if i == raw { ResSpec::Global } else { raw_buffer() }))
                }
            }).unzip();
            let mut t = bindless_rig(&words, p, rsrc2, bindings, slots, 5);
            t.ring = 0xA000_0000;
            t.unrun.run_all = run_all;
            put(&mut t.arena.bytes, TABLE + 8, &[target as u32, (target >> 32) as u32]);
            for k in 0..3 {
                put(&mut t.arena.bytes, target + 32 * k, &[0x1000 + k as u32, 56 << 20, 0, 9 << 28, 0, 0, 0, 0]);
            }
            let mut regs = regs_for(MEM + 0x800, TABLE);
            regs.set(Space::Sh, REG_RSRC2, rsrc2);
            let independent = if target_view { TABLE + 32 } else { BUFFER + 0x200 };
            for (i, word) in vsharp(TABLE, 10 * 32).into_iter().chain(vsharp(BUFFER, 256))
                .chain(vsharp(independent, 4 * 32 + 31)).enumerate()
            {
                regs.set(Space::Sh, REG_USER_DATA + i as u32, word);
            }
            let verdict = t.dispatch(&direct_packet([2, 1, 1], 0), p, &regs);
            let Some(entries) = expected else {
                assert_eq!(verdict, Verdict::Skip(refusal::IMAGE_TABLE_EXTENT));
                assert!(t.gpu.lock().runs.is_empty());
                continue;
            };
            assert_eq!(verdict, Verdict::Done, "{:?}", t.holes.0);
            assert_eq!(t.images.arena_runs, 0);
            let counts = t.c.take_table_census().unwrap().rows().map(|(_, count)| count).collect::<Vec<_>>();
            assert_eq!(counts, [0, u64::from(target_view), 0, u64::from(!target_view)]);
            if run_all {
                assert!(t.unrun.taint.cmds[&at().cmd()].iter().any(|reason| reason.kind == refusal::IMAGE_TABLE_EXTENT));
            }
            let gpu = t.gpu.lock();
            assert_eq!(TableExtent::read(&gpu.blocks[0], layout.bind).len, entries);
            let backing = (tr::addr_info_offset(&plan) + tr::ADDR_HEADER_DWORDS + tr::ADDR_INFO_DWORDS * raw as u32) as usize;
            assert_eq!(gpu.blocks[0][backing + 2], entries as u32 * 32);
        }
    }

    #[test]
    fn an_image_table_pointer_with_only_a_source_vsharp_needs_a_complete_shader_proof() {
        use rdna::analysis::{Prov, Ptr, ResKind};
        let plan = |bounded| {
            let code = rdna::decode_program(&table_pointer_through_vsharp_program(bounded)).unwrap();
            let plan = rdna::analysis::analyze_native(&code, 8, 0, &Default::default());
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            plan
        };
        let unbounded = plan(false);
        let bounded = plan(true);
        let (table, _, bias) = unbounded.table_backings[0];
        let r = &unbounded.resources[table];
        assert_eq!(r.kind, ResKind::ImageTable);
        assert!(matches!(&r.dwords[0], Prov::PtrLo(Ptr::Buffer(_, 8), 0)));
        assert_eq!(r.proven_extent, None);
        assert_eq!(bounded.resources[table].proven_extent, Some(4 * 32));
        assert_eq!(bias, 0);
        assert_eq!(unbounded.table_grids.get(&r.table.unwrap()), Some(&0));

        let mut counts = TableExtentCounts::default();
        let mut check = |target: u64, resource_bytes, plan: &rdna::analysis::Plan, bias, expected| {
            let mut arena = memory(vec![]);
            put(&mut arena.bytes, TABLE + 8, &[target as u32, (target >> 32) as u32]);
            for k in 0..4 {
                put(&mut arena.bytes, target + bias + 32 * k, &[0x1000 + k as u32, 56 << 20, 0, 9 << 28, 0, 0, 0, 0]);
            }
            let user = [TABLE as u32, (TABLE >> 32) as u32, resource_bytes, 3 << 28];
            let stale = Default::default();
            let guest = Guest { arena: &arena, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
            let bindings = crate::gpu::native_frame::ranges::RecordedBindings::new(plan);
            let source = table_source(&guest, plan, table, &bindings, &user, 0, &mut counts);
            let Some(n) = expected else {
                assert_eq!(source.err().unwrap().verdict, refusal::IMAGE_TABLE_EXTENT);
                return;
            };
            let source = source.unwrap();
            assert_eq!((source.base, source.entries), (target + bias, n));
            let TableRead::Cpu(entries, failed) = read_table(&guest, source, true).unwrap() else { panic!("CPU table expected") };
            assert!(failed.is_empty());
            assert_eq!(entries.into_iter().map(|e| e.unwrap().raw[0]).collect::<Vec<_>>(), (0x1000..0x1000 + n as u32).collect::<Vec<_>>());
        };
        check(TABLE + 64, 5 * 32 + 31, &unbounded, 0, None); // The source V# can prove reading the pointer slot only.
        check(TABLE + 32, 8 * 32, &bounded, 32, Some(4)); // The shader proof is unchanged inside the source.
        check(TABLE + 0x200, 8 * 32, &bounded, 32, Some(4)); // A pointer leaving the V# has only the shader bound.
        check(TABLE + 0x200, 8 * 32, &unbounded, 0, None); // Mapped bytes behind the pointer provide no proof.
        check(TABLE + 32, 15, &unbounded, 0, None); // Both pointer words must be inside their source V#.
        assert_eq!(counts.rows().collect::<Vec<_>>(), [
            ("image_table_extent_descriptor", 0), ("image_table_extent_resource", 0),
            ("image_table_extent_shader", 2), ("image_table_extent_refused", 3),
        ]);
    }

    #[test]
    fn a_device_owned_table_pointer_uses_shader_reach_without_a_host_read() {
        use super::super::resolve::{Chain, Op, Src};
        let mut arena = memory(vec![(GuestRange { base: TABLE + 8, len: 8 }, "never_read".into())]);
        // A CPU read would see a pointer with invalid high bits. The device route must keep the dereference.
        put(&mut arena.bytes, TABLE + 8, &[0, 0xcafe_0000]);
        let user = vsharp(TABLE, 256);
        let mut stale = Default::default();
        super::super::issue::arena::RangeSet::add(&mut stale, TABLE + 8, TABLE + 16);
        let guest = Guest { arena: &arena, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
        for bounded in [false, true] {
            let code = rdna::decode_program(&table_pointer_through_vsharp_program(bounded)).unwrap();
            let plan = rdna::analysis::analyze_native(&code, 8, 0, &Default::default());
            let i = plan.table_backings[0].0;
            let bindings = crate::gpu::native_frame::ranges::RecordedBindings::new(&plan);
            let source = table_source(&guest, &plan, i, &bindings, &user, 0, &mut ());
            if bounded {
                let TableRead::Device(entries) = read_table(&guest, source.unwrap(), true).unwrap() else { panic!("device table expected") };
                assert_eq!(entries.len(), 4);
                assert_eq!(entries[0][0], Src::Chain(Chain { base: TABLE, ops: vec![
                    Op::Deref64(8), Op::AlignedDeref32(32),
                ] }));
            } else {
                assert_eq!(source.err().unwrap().verdict, refusal::IMAGE_TABLE_EXTENT);
            }
        }
    }

    #[test]
    fn a_global_pointer_needs_an_independent_unambiguous_view_or_a_shader_bound() {
        use crate::gpu::native_frame::ranges::RecordedBindings;
        use rdna::analysis::{Plan, Prov, Ptr, ResKind, Resource};
        let src = std::array::from_fn(|i| Prov::User(i as u16));
        let ptr = Ptr::Buffer(Box::new(src.clone()), 8);
        let buffer = |word: u16, scalar| Resource {
            kind: ResKind::Buffer, dwords: (word..word + 4).map(Prov::User).collect(),
            read: true, written: false, formatted: false, atomic: false, scalar, table: None,
            extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0,
        };
        let global = Resource {
            kind: ResKind::Global, dwords: vec![Prov::PtrLo(ptr.clone(), 0), Prov::PtrHi(ptr, 0)], ..buffer(0, false)
        };
        let mut plan = Plan { resources: vec![global, buffer(0, true), buffer(4, false), buffer(8, true)], ..Plan::default() };
        let mut arena = memory(vec![]);
        let addr = TABLE + 64;
        put(&mut arena.bytes, TABLE + 8, &[addr as u32, (addr >> 32) as u32]);
        let stale = Default::default();
        let guest = Guest { arena: &arena, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
        let user = |oob: u32, alias, len| {
            let mut target = vsharp(TABLE + 32, len);
            target[3] = oob << 28 | 4 << 12;
            vsharp(TABLE, 256).into_iter().chain(target).chain(vsharp(alias, 128)).collect::<Vec<_>>()
        };
        let resolve = |plan: &Plan, user: &[u32]| RecordedBindings::new(plan).global_range(&guest, &plan.resources[0], user, 0, None);
        for oob in 0..4 {
            let target = resolve(&plan, &user(oob, BUFFER, 128)).unwrap();
            assert_eq!(target, (addr, matches!(oob, 0 | 3).then_some(96)));
        }
        for len in [0, 32] {
            assert_eq!(resolve(&plan, &user(3, BUFFER, len)).unwrap(), (addr, None));
        }
        let aliased = user(3, TABLE + 32, 128);
        assert_eq!(resolve(&plan, &aliased).unwrap(), (addr, None));
        plan.resources[0].proven_extent = Some(128);
        assert_eq!(resolve(&plan, &aliased).unwrap(), (addr, Some(128)));
        assert_eq!(resolve(&plan, &user(3, BUFFER, 128)).unwrap_err().verdict, "buffer_access_outside_binding");
    }

    /// G487 (ranges join): the slot word of a global pointer that a skipped writer covers. A live call carries it (the word is the game's memory, counted
    /// unproven by the dispatch): the global range resolves as it does for a clean reader, with the pointer read counted as authoritative. A `--run-all`
    /// replay's stand-in reader still refuses by `image_table_extent` (must change nothing), and a live reader whose book covers nothing is the clean answer.
    #[test]
    fn a_live_call_carries_a_global_pointer_slot_word_a_skipped_writer_covers_and_a_replay_stand_in_still_refuses() {
        use crate::gpu::native_frame::issue::seam::{BookRef, LiveBook, Unrun};
        use crate::gpu::native_frame::ranges::RecordedBindings;
        use rdna::analysis::{Plan, Prov, Ptr, ResKind, Resource};
        let src = std::array::from_fn(|i| Prov::User(i as u16));
        let ptr = Ptr::Buffer(Box::new(src.clone()), 8);
        let buffer = |word: u16, scalar| Resource {
            kind: ResKind::Buffer, dwords: (word..word + 4).map(Prov::User).collect(),
            read: true, written: false, formatted: false, atomic: false, scalar, table: None,
            extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0,
        };
        let global = Resource {
            kind: ResKind::Global, dwords: vec![Prov::PtrLo(ptr.clone(), 0), Prov::PtrHi(ptr, 0)], ..buffer(0, false)
        };
        let plan = Plan { resources: vec![global, buffer(0, true), buffer(4, false), buffer(8, true)], ..Plan::default() };
        let mut arena = memory(vec![]);
        let addr = TABLE + 64;
        put(&mut arena.bytes, TABLE + 8, &[addr as u32, (addr >> 32) as u32]);
        let stale = Default::default();
        // The same user data as the test above with oob 3: a V# over the pointer's table, the target view, an independent alias.
        let user: Vec<u32> = {
            let mut target = vsharp(TABLE + 32, 128);
            target[3] = 3 << 28 | 4 << 12;
            vsharp(TABLE, 256).into_iter().chain(target).chain(vsharp(BUFFER, 128)).collect()
        };
        let log = std::cell::RefCell::new(Vec::new());
        let covered = GuestRange { base: TABLE + 8, len: 8 };
        let reader = |book: BookRef<'_>, lax: bool| {
            let guest = Guest { arena: &arena, stale: &stale, unrun: Some(book), blanket: true, log: None, sub: None, lax: lax.then_some(&log), watch: () };
            RecordedBindings::new(&plan).global_range(&guest, &plan.resources[0], &user, 0, None)
        };
        let delta = Unrun::default();
        // A live call, skipped writer over the slot: carried. The word was noted, and the answer is the clean reader's.
        let covering = LiveBook::default();
        {
            let mut book = covering.write();
            book.cmd = 5;
            book.note(covered);
        }
        covering.mark();
        let live = reader(BookRef::Live(&covering, &delta), true).expect("a live call carries the pointer word");
        assert!(!log.borrow().is_empty(), "the carried word is noted");
        log.borrow_mut().clear();
        let clean = LiveBook::default();
        let untouched = reader(BookRef::Live(&clean, &delta), true).expect("nothing covered");
        assert!(log.borrow().is_empty(), "a clean live reader notes nothing");
        assert_eq!(live, untouched);
        assert_eq!(live.0, addr);
        // Must change nothing: a run-all replay's stand-in reader refuses by the same name as before.
        let mut replay_book = Unrun { run_all: true, ..Default::default() };
        replay_book.note(covered);
        log.borrow_mut().clear();
        let refused = reader(BookRef::Plain(&replay_book), true).expect_err("a stand-in word does not declare a view");
        assert_eq!(refused.verdict, refusal::IMAGE_TABLE_EXTENT);
    }

    /// The count of a table: a V#'s bytes or the length the analysis proves, up to the entries a command's block holds (`IMAGE_TABLE_MAX`;
    /// the rows past the translation's own `IMAGE_TABLE_LEN` follow the fixed block, `TABLE_ROW_OVERFLOW`); more than that is the named
    /// over-limit refusal, and no length at all is the pointer form's unknown extent.
    #[test]
    fn a_table_is_counted_up_to_what_a_commands_block_holds_and_one_with_no_length_is_named() {
        let (len, max) = (u64::from(rdna::translate::IMAGE_TABLE_LEN), u64::from(rdna::translate::IMAGE_TABLE_MAX));
        assert_eq!(table_entries(false, false, Some(32 * 3)), Ok(3));
        assert_eq!(table_entries(false, false, Some(32 * (len + 10))), Ok(len + 10));
        assert_eq!(table_entries(true, false, Some(32 * max)), Ok(max));
        assert_eq!(table_entries(true, false, Some(32 * (max + 1))), Err(refusal::IMAGE_TABLE_OVER));
        assert_eq!(table_entries(true, false, Some(31)), Err(refusal::IMAGE_TABLE_EMPTY));
        assert_eq!(table_entries(true, false, None), Err(refusal::IMAGE_TABLE_EXTENT));
        assert_eq!(table_entries(false, false, None), Err(refusal::IMAGE_TABLE_UNCHECKED));
    }

    #[test]
    fn wifrange_table_visits_later_words_and_rows_after_a_strict_refusal() {
        use allwhy::what_if::wifrange::{Capture, Watch};
        use allwhy::{CollectWithWhatIf, ReplayDiagnostics};
        let hole = GuestRange { base: TABLE + 24, len: 4 };
        let arena = memory(vec![(hole, "cpu_write_during_frame".into())]);
        let stale = Default::default();
        let plain = Guest { arena: &arena, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
        let code = table_program();
        let mut words = vec![(code[1] & !((0x7f << 16) | 0xff)) | (16 << 16) | 4];
        words.extend_from_slice(&code[2..]);
        words[1] += (11 - 3) << 18;
        words[2] = 16 << 25;
        let code = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 8, 0, &Default::default());
        let index = plan.resources.iter().position(|r| r.kind == rdna::analysis::ResKind::ImageTable).unwrap();
        let user = [TABLE as u32, (TABLE >> 32) as u32, 64, 2 << 28];
        let bindings = super::super::ranges::RecordedBindings::new(&plan);
        let table = || table_source(&plain, &plan, index, &bindings, &user, 0, &mut ()).unwrap();
        let Err(strict) = read_table(&plain, table(), true) else { panic!("unproved table dword should refuse") };
        assert_eq!(strict.verdict, refusal::DESC_NOT_PROVEN);
        let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
        let mut frame = CollectWithWhatIf::start(&totals, 0);
        {
            let capture = Capture::new(at(), CollectWithWhatIf::what_if(&mut frame), 1);
            (&capture).stage("compute");
            let shadow = super::super::guest::GuestReader::<true, _> {
                arena: &arena, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: &capture,
            };
            let Err(observed) = read_table(&shadow, table(), true) else { panic!("shadow keeps the first refusal") };
            assert_eq!((observed.verdict, observed.addr), (strict.verdict, strict.addr));
        }
        let report = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
        assert!(report.lines().any(|line| line.starts_with("check=table.read.word part=7 ") && line.ends_with("stage=compute row=1")), "{report}");

        // Make only the last table word device-owned. The table takes the
        // mixed source route, but keeps the same first refusal from the CPU.
        let mut stale = super::super::issue::arena::RangeSet::default();
        stale.add(TABLE + 60, TABLE + 64);
        let mixed = Guest { stale: &stale, ..plain };
        let Err(real) = read_table(&mixed, table(), true) else { panic!("mixed table should keep its refused dword") };
        let mut frame = CollectWithWhatIf::start(&totals, 1);
        {
            let capture = Capture::new(at(), CollectWithWhatIf::what_if(&mut frame), 1);
            (&capture).stage("compute");
            let shadow = super::super::guest::GuestReader::<true, _> {
                arena: &arena, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: &capture,
            };
            let Err(observed) = read_table(&shadow, table(), true) else { panic!("mixed shadow should keep the real refusal") };
            assert_eq!((observed.verdict, observed.addr), (real.verdict, real.addr));
        }
        let report = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
        assert!(report.lines().any(|line| line.starts_with("check=table.read.word part=7 ") && line.ends_with("stage=compute row=1")), "{report}");
        assert!(report.contains("reason=dword_payload_after_ordered_read"), "{report}");
    }

    #[test]
    fn a_table_through_a_v_sharp_uses_the_scalar_record_count_and_stride() {
        // Direct S_BUFFER_LOAD_DWORDX8 through s[0:3]. s4 is dynamically
        // aligned in s16 without changing either resource's words.
        let code = table_program();
        let mut words = vec![(code[1] & !((0x7f << 16) | 0xff)) | (16 << 16) | 4];
        words.extend_from_slice(&code[2..]);
        words[1] += (11 - 3) << 18;
        words[2] = 16 << 25;
        let code = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 8, 0, &Default::default());
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let table = plan.resources.iter().position(|r| r.kind == rdna::analysis::ResKind::ImageTable).unwrap();
        let arena = memory(vec![]);
        let stale = Default::default();
        let guest = Guest { arena: &arena, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
        let mut counts = TableExtentCounts::default();
        for oob in 0..4 {
            for (stride, records) in [(0, 2048), (32, 64), (16, 128)] {
                let user = [TABLE as u32, (TABLE >> 32) as u32 | (stride << 16), records, oob << 28];
                let bindings = crate::gpu::native_frame::ranges::RecordedBindings::new(&plan);
                let source = table_source(&guest, &plan, table, &bindings, &user, 0, &mut counts).unwrap();
                assert_eq!((source.base, source.entries), (TABLE, 64));
            }
        }
        let vsharp = [TABLE as u32, (TABLE >> 32) as u32, 0, 2 << 28];
        let bindings = crate::gpu::native_frame::ranges::RecordedBindings::new(&plan);
        assert_eq!(table_source(&guest, &plan, table, &bindings, &vsharp, 0, &mut counts).err().unwrap().verdict, refusal::IMAGE_TABLE_EMPTY);
        assert_eq!(counts.rows().next(), Some(("image_table_extent_descriptor", 12)));
        assert_eq!(counts.rows().last(), Some(("image_table_extent_refused", 0)));

        let mut invalid = plan.clone();
        invalid.table_grids.clear();
        let bindings = crate::gpu::native_frame::ranges::RecordedBindings::new(&invalid);
        let proven = [TABLE as u32, (TABLE >> 32) as u32, 2048, 2 << 28];
        assert_eq!(table_source(&guest, &invalid, table, &bindings, &proven, 0, &mut counts).err().unwrap().verdict, refusal::IMAGE_TABLE_GRID);
        assert_eq!(counts.rows().last(), Some(("image_table_extent_refused", 1)));
    }

    /// A buffer whose V# leaves the byte offset unchecked (RDNA2 ISA 8.1, Table 35, OOB_SELECT 1 and 2) is bound as far as its program's
    /// accesses reach where they are proven (here 16 bytes: the program's offset is a function of the thread id, and the dispatch's
    /// group size bounds the thread id: `Seeds`), else as far as the arena run behind its base (the hardware reads memory past the bytes
    /// it states: the memory's end, where it states 256), and
    /// its address entry carries the range kind word `ADDR_RANGE_UNCHECKED`, which the translation reads to name a lane past the run; a
    /// checked V# is bound by its bytes and has kind 0. Without the ring no lane can be named and the V# keeps its refusal.
    #[test]
    fn an_unchecked_buffer_is_bound_by_shader_reach_and_carries_the_range_kind() {
        let words = image_program();
        let p = hash_of(&words);
        let array = rdna::translate::bindless_sampled_binding(0, NumClass::Float);
        let float2d = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 12, 0, false);
        let kind_at = (rdna::translate::addr_info_offset(&plan) + rdna::translate::ADDR_HEADER_DWORDS + rdna::translate::ADDR_INFO_DWORDS + 4) as usize;
        let mk = || bindless_rig(&words, p, (12 << 1) | (1 << 7), vec![CsBinding { res: 0, kind: BindKind::Image, writes: false }, buffer(1, true)],
            vec![slot(0, array, float2d), slot(1, 2, raw_buffer())], 2);
        for (oob, kind, bound) in [(3u32, 0, 256), (2, rdna::translate::ADDR_RANGE_UNCHECKED, 16), (1, rdna::translate::ADDR_RANGE_UNCHECKED, 16)] {
            let mut t = mk();
            t.ring = 0xA000_0000;
            let (mut r, _) = image_regs(&words);
            let mut v = vsharp(BUFFER, 256);
            v[3] = oob << 28 | 4 << 12; // a bound format: FORMAT 0 is an unbound V# (covdesc R1)
            for (i, w) in v.iter().enumerate() {
                r.set(Space::Sh, REG_USER_DATA + 8 + i as u32, *w);
            }
            assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done, "oob {oob}: {:?}", t.holes.0);
            let g = t.gpu.lock();
            assert_eq!(g.blocks[0][kind_at], kind, "oob {oob}");
            assert_eq!(g.blocks[0][kind_at - 2], bound, "oob {oob}: the bytes bound (the stated 256, or what the accesses reach behind an unchecked V#)");
        }
        // No ring: an unchecked V# whose accesses the program bounds needs no lane to be named (the 16 bytes are what it reaches); the
        // refusal of one with no bound, without the ring, is checked by the tests below that bind a buffer
        // the program does not bound (`oob` 1 and 2: `BUFFER_UNBOUNDED`).
        let mut t = mk();
        t.ring = 0;
        let (mut r, _) = image_regs(&words);
        r.set(Space::Sh, REG_USER_DATA + 8 + 3, 2 << 28);
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done);
    }

    /// A global pointer no instruction bounds is read by address in the bindless form: the dispatch binds the arena run behind it
    /// and the translation names a lane past the run to the refusal ring (`global_out_of_extent`), so the strict dispatch runs where
    /// it once refused. Without the ring (no address to append to) the old refusal stands: the extent is never guessed.
    #[test]
    fn a_global_pointer_without_proof_refuses_with_or_without_a_ring() {
        // s_load_dwordx4 s[8:11], s[0:1], s2 (a run-time offset: no extent can be proven); s_waitcnt; s_endpgm.
        let words = vec![0xf408_0200, 0x0400_0000, 0xbf8c_c07f, 0xBF81_0000];
        let p = hash_of(&words);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        assert_eq!(plan.resources.len(), 1);
        assert!(rdna::translate::unproven_global(&plan.resources[0]));
        let rsrc2 = (8 << 1) | (1 << 7);
        let mk = || bindless_rig(&words, p, rsrc2, vec![buffer(0, false)], vec![slot(0, 3, ResSpec::Global)], 1);
        let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
        r.set(Space::Sh, REG_RSRC2, rsrc2);
        for ring in [0, 0xA000_0000] {
            let mut t = mk();
            t.ring = ring;
            assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &r), Verdict::Skip(crate::gpu::native_frame::draw::refusal::BUFFER_UNBOUNDED_GLOBAL));
            assert_eq!(t.images.arena_runs, 0);
        }
    }

    /// A buffer V# whose OOB_SELECT checks no offset (1, 2: RDNA 2 ISA, Table 35) is read by address in the bindless form: the dispatch
    /// binds the arena run behind its base and the translation names a lane past the run to the refusal ring (`buffer_out_of_extent`).
    /// Without the ring the old refusal stands; a V# that checks the offset (3, raw) needs neither.
    #[test]
    fn a_buffer_v_sharp_without_an_offset_bound_refuses_with_or_without_a_ring() {
        // buffer_load_dword v0, v1, s[4:7], 0 offen ; s_waitcnt ; s_endpgm. The V# is the user data's s[4:7].
        let words = vec![(0x38 << 26) | (12 << 18) | (1 << 12), 1 | 1 << 16 | 0x80 << 24, 0xBF8C_0F70, 0xBF81_0000];
        let p = hash_of(&words);
        let rsrc2 = (8 << 1) | (1 << 7);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        assert!(plan.errors.is_empty() && rdna::translate::maybe_unchecked_buffer(&plan.resources[0]), "{:?}", plan.resources);
        let run = |oob: u32, ring: u64| {
            let mut t = bindless_rig(&words, p, rsrc2, vec![buffer(0, false)], vec![slot(0, 3, raw_buffer())], 1);
            let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
            r.set(Space::Sh, REG_RSRC2, rsrc2);
            let mut v = vsharp(BUFFER, 16);
            v[3] = oob << 28 | 4 << 12; // a bound format: FORMAT 0 is an unbound V# (covdesc R1)
            for (i, w) in v.iter().enumerate() {
                r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
            }
            t.ring = ring;
            let verdict = t.dispatch(&direct_packet([1, 1, 1], 0), p, &r);
            let pushed = t.gpu.lock().pushes.last().map(|x| x.1);
            // (The buffers counted as bound by an arena run: the census row `buffer_unbounded_arena_run`.)
            (verdict, pushed, t.images.arena_runs)
        };
        for oob in [1, 2] {
            assert_eq!(run(oob, 0xA000_0000), (Verdict::Skip(crate::gpu::native_frame::draw::refusal::BUFFER_UNBOUNDED), None, 0), "oob {oob}");
            let refused = run(oob, 0);
            assert_eq!((refused.0, refused.2), (Verdict::Skip(crate::gpu::native_frame::draw::refusal::BUFFER_UNBOUNDED), 0), "oob {oob}");
        }
        // The V# that checks the offset: its 16 bytes are the range, with or without the ring, and nothing is counted.
        for ring in [0xA000_0000, 0] {
            let (v, _, n) = run(3, ring);
            assert_eq!((v, n), (Verdict::Done, 0), "ring {ring:#x}");
        }
    }

    /// covdesc2v2 (COVDESC-0041 and 0045, owner G398 "decide only what executes"): a V# whose TYPE is not 0 (RDNA2 ISA 8.1.8 Table 37, "Value == 0
    /// for buffer"), that has a word 3 bit no source lists (20:19, 25), or that a formatted access reads with a FORMAT no source names (Table 47
    /// ends at 77) gives no access a result by any source. The plan names a resource for every instruction, executed or not, so the dispatch no
    /// longer refuses at decode: it binds the V# undecided (no bytes, the kind word's `ADDR_NOT_DECIDED_*` bit) and a lane that runs an access
    /// names the refusal to the ring (`buffer_type_not_buffer` ...). Where no ring can name a lane (no ring buffer) the refusal stays at decode,
    /// by the same name. A V# whose fields are all listed is bound as it was (must change nothing).
    #[test]
    fn a_v_sharp_no_source_decides_is_named_by_the_lane_that_runs_it_not_by_the_dispatch() {
        use rdna::translate::{ADDR_HEADER_DWORDS, ADDR_NOT_DECIDED_TYPE, ADDR_NOT_DECIDED_WORDS};
        // buffer_load_dword v0, v1, s[4:7], 0 offen ; s_waitcnt ; s_endpgm. The V# is the user data's s[4:7].
        let words = vec![(0x38 << 26) | (12 << 18) | (1 << 12), 1 | 1 << 16 | 0x80 << 24, 0xBF8C_0F70, 0xBF81_0000];
        let p = hash_of(&words);
        let rsrc2 = (8 << 1) | (1 << 7);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        assert!(plan.errors.is_empty() && rdna::translate::maybe_unchecked_buffer(&plan.resources[0]), "{:?}", plan.resources);
        let kind_at = (rdna::translate::addr_info_offset(&plan) + ADDR_HEADER_DWORDS + 4) as usize;
        let run = |w3: u32, ring: u64| {
            let mut t = bindless_rig(&words, p, rsrc2, vec![buffer(0, false)], vec![slot(0, 3, raw_buffer())], 1);
            let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
            r.set(Space::Sh, REG_RSRC2, rsrc2);
            let mut v = vsharp(BUFFER, 16);
            v[3] = w3;
            for (i, w) in v.iter().enumerate() {
                r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
            }
            t.ring = ring;
            let verdict = t.dispatch(&direct_packet([1, 1, 1], 0), p, &r);
            let g = t.gpu.lock();
            // (The address entry: the bytes bound and the kind word.)
            let at = |k: usize| g.blocks.first().and_then(|b| b.get(k)).copied();
            (verdict, at(kind_at - 2), at(kind_at))
        };
        let ok3 = 3 << 28 | 4 << 12;
        for (w3, name, bit) in [
            (ok3 | 1 << 30, "buffer_type_not_buffer", ADDR_NOT_DECIDED_TYPE), (ok3 | 2 << 30, "buffer_type_not_buffer", ADDR_NOT_DECIDED_TYPE),
            (ok3 | 3 << 30, "buffer_type_not_buffer", ADDR_NOT_DECIDED_TYPE), (ok3 | 1 << 19, "buffer_words_unmapped", ADDR_NOT_DECIDED_WORDS),
            (ok3 | 1 << 20, "buffer_words_unmapped", ADDR_NOT_DECIDED_WORDS), (ok3 | 1 << 25, "buffer_words_unmapped", ADDR_NOT_DECIDED_WORDS),
        ] {
            assert_eq!(run(w3, 0xA000_0000), (Verdict::Done, Some(0), Some(bit)), "word 3 {w3:#x}: bound as no bytes, the lane that runs it names it");
            assert_eq!(run(w3, 0).0, Verdict::Skip(name), "word 3 {w3:#x}: no ring can name a lane, the refusal is the decode's");
        }
        // Must change nothing: a V# whose fields all are listed is the 16 bytes it states, with the ring or without.
        for ring in [0xA000_0000, 0] {
            assert_eq!(run(ok3, ring), (Verdict::Done, Some(16), Some(0)), "ring {ring:#x}");
        }
    }

    /// A buffer V# that checks no offset (OOB_SELECT 1 and 2) whose accesses the program's own address math bounds (here a constant
    /// `offset:8` and four bytes) is bound as the bytes they reach (`buffer_bytes`: RDNA 2 ISA 8.1.5, the address is the base plus the
    /// SGPR offset, the instruction offset and the VGPR offset), so it needs neither the arena run nor the ring: the strict dispatch runs
    /// with no ring where an unproven one (`..._and_is_refused_without_it`) is refused; a checked V# is bound by its own bytes as before.
    #[test]
    fn an_unchecked_buffer_whose_accesses_the_program_bounds_is_bound_by_what_they_reach() {
        // buffer_load_dword v0, v1, s[4:7], 0 offset:8 (no OFFEN) ; s_waitcnt ; s_endpgm. The V# is the user data's s[4:7].
        let words = vec![(0x38 << 26) | (12 << 18) | 8, 1 | 1 << 16 | 0x80 << 24, 0xBF8C_0F70, 0xBF81_0000];
        let p = hash_of(&words);
        let rsrc2 = (8 << 1) | (1 << 7);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        assert_eq!(plan.resources[0].proven_extent, Some(12), "{:?}", plan.resources);
        let run = |oob: u32, ring: u64| {
            let mut t = bindless_rig(&words, p, rsrc2, vec![buffer(0, false)], vec![slot(0, 3, raw_buffer())], 1);
            let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
            r.set(Space::Sh, REG_RSRC2, rsrc2);
            let mut v = vsharp(BUFFER, 16);
            v[3] = oob << 28 | 4 << 12; // a bound format: FORMAT 0 is an unbound V# (covdesc R1)
            for (i, w) in v.iter().enumerate() {
                r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
            }
            t.ring = ring;
            t.dispatch(&direct_packet([1, 1, 1], 0), p, &r)
        };
        for oob in [1, 2, 3] {
            for ring in [0xA000_0000, 0] {
                assert_eq!(run(oob, ring), Verdict::Done, "oob {oob} ring {ring:#x}");
            }
        }
    }

    /// An access with an index (`IDXEN`) of a V# that checks no offset is bound as the offset and bytes past `stride * index` plus the index
    /// the program bounds times the V#'s stride (RDNA 2 ISA 8.1.5, Table 30): here `v_and_b32 v1, 3, v1` bounds the index to 3 and the V#'s
    /// stride is 16, so `3 * 16 + 8` and the bytes the opcode moves, with no ring (the strict dispatch of an unproven access is refused).
    /// (The formatted and atomic forms' bytes are `analysis::tests::a_mubuf_access_reaches_its_offsets_and_the_bytes_it_moves`.)
    #[test]
    fn an_unchecked_buffer_read_at_a_bounded_index_is_bound_by_the_index_times_the_stride() {
        // v_and_b32 v1, 3, v1 ; <buffer op> v0, v1, s[4:7], 0 idxen offset:8 ; s_waitcnt ; s_endpgm. The V# is the user data's s[4:7].
        for (op, bytes) in [(12u32, 4u64), (0xd, 8)] {
            let words = vec![0x3602_0283, (0x38 << 26) | (op << 18) | (1 << 13) | 8, 1 | 1 << 16 | 0x80 << 24, 0xBF8C_0F70, 0xBF81_0000];
            let p = hash_of(&words);
            let rsrc2 = (8 << 1) | (1 << 7);
            let insts = rdna::decode_program(&words).unwrap();
            let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
            assert_eq!(plan.resources[0].reach(16), Some(3 * 16 + 8 + bytes), "op {op:#x} {:?}", plan.resources);
            let run = |ring: u64| {
                let mut t = bindless_rig(&words, p, rsrc2, vec![buffer(0, false)], vec![slot(0, 3, raw_buffer())], 1);
                let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
                r.set(Space::Sh, REG_RSRC2, rsrc2);
                let mut v = vsharp(BUFFER, 16);
                v[1] |= 16 << 16;
                v[3] = 1 << 28 | 4 << 12;
                for (i, w) in v.iter().enumerate() {
                    r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
                }
                t.ring = ring;
                t.dispatch(&direct_packet([1, 1, 1], 0), p, &r)
            };
            for ring in [0xA000_0000, 0] {
                assert_eq!(run(ring), Verdict::Done, "op {op:#x} ring {ring:#x}");
            }
        }
    }

    /// RDNA2 ISA §7.2.1: the scalar load ignores the vector's OOB_SELECT bits.
    #[test]
    fn a_scalar_load_bounds_its_v_sharp_under_every_vector_select() {
        // s_buffer_load_dword s0, s[4:7], s2 ; s_waitcnt ; s_endpgm. The V# is the user data's s[4:7].
        let words = vec![0xF420_0002, 0x0400_0000, 0xBF8C_C07F, 0xBF81_0000];
        let p = hash_of(&words);
        let rsrc2 = (8 << 1) | (1 << 7);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        assert!(plan.errors.is_empty() && plan.resources.len() == 1 && rdna::translate::maybe_unchecked_buffer(&plan.resources[0]), "{:?} {:?}", plan.errors, plan.resources);
        let kind_at = (rdna::translate::addr_info_offset(&plan) + rdna::translate::ADDR_HEADER_DWORDS + 4) as usize;
        let run = |oob: u32, ring: u64| {
            let mut t = bindless_rig(&words, p, rsrc2, vec![buffer(0, false)], vec![slot(0, 3, raw_buffer())], 1);
            let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
            r.set(Space::Sh, REG_RSRC2, rsrc2);
            let mut v = vsharp(BUFFER, 16);
            v[3] = oob << 28 | 4 << 12; // a bound format: FORMAT 0 is an unbound V# (covdesc R1)
            for (i, w) in v.iter().enumerate() {
                r.set(Space::Sh, REG_USER_DATA + 4 + i as u32, *w);
            }
            t.ring = ring;
            let verdict = t.dispatch(&direct_packet([1, 1, 1], 0), p, &r);
            let g = t.gpu.lock();
            let entry = g.blocks.first().map(|b| (b[kind_at], b[kind_at - 2]));
            (verdict, entry)
        };
        for oob in 0..4 {
            for ring in [0, 0xA000_0000] {
                assert_eq!(run(oob, ring), (Verdict::Done, Some((0, 16))), "oob {oob}, ring {ring:#x}");
            }
        }
    }

    #[test]
    fn a_plain_program_never_touches_the_table() {
        // The case that must change nothing: the plain form pushes its views, binds no table and pushes no ring.
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE)), Verdict::Done);
        let g = t.gpu.lock();
        assert_eq!((g.binds, g.slot_writes, g.pushes.len(), g.requests.len()), (0, 0, 0, 0));
        // A bindless program with no table binds the table and pushes no ring either.
        drop(g);
        let words = image_program();
        let p = hash_of(&words);
        let (r, _) = image_regs(&words);
        let array = rdna::translate::bindless_sampled_binding(0, NumClass::Float);
        let mut u = bindless_rig(&words, p, (12 << 1) | (1 << 7), vec![CsBinding { res: 0, kind: BindKind::Image, writes: false }, buffer(1, true)],
            vec![slot(0, array, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }), slot(1, 2, raw_buffer())], 2);
        assert_eq!(u.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Done);
        let g = u.gpu.lock();
        assert_eq!((g.binds, g.pushes.len()), (1, 1));
        // And the stored program of a plain store has no table: a dispatch whose code has one is refused as it was.
        drop(g);
        let words = table_program();
        let p = hash_of(&words);
        let mut v = rig(vec![]);
        put_program(&mut v.arena, 0x800, &words);
        let mut prog = program(vec![buffer(0, false), buffer(1, false), buffer(2, true)]);
        prog.rsrc2 = (8 << 1) | (1 << 7);
        v.store.0.insert(p, prog);
        let mut s = Slots::default();
        s.0.insert(p, ComputeSlots { sgpr: 0, res: vec![slot(0, 1, ResSpec::Global), slot(1, 2, ResSpec::Global), slot(2, 3, raw_buffer())], watchdog: None, bindings: 4 });
        v.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(v.gpu.clone())));
        let mut r = regs_for(MEM + 0x800, TABLE + 0x200);
        r.set(Space::Sh, REG_RSRC2, (8 << 1) | (1 << 7));
        assert_eq!(v.dispatch(&direct_packet([1, 1, 1], 0), p, &r), Verdict::Skip(refusal::IMAGE_TABLE));
    }

    #[test]
    #[cfg(feature = "loop-watchdog")]
    fn two_loop_dispatches_take_slots_zero_and_one_with_one_fill_and_no_barrier_between_them() {
        let mut t = rig(vec![]);
        t.with_loops();
        let p = hash_of(&READER);
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done, "{:?}", t.holes.0);
        let barriers = t.rec.hazards.barriers;
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done, "{:?}", t.holes.0);
        // One fill of the whole buffer, then each slot's own range.
        assert_eq!(t.rec.log, vec![
            "fill 0x0+0x40000 0".to_string(),
            "buffer 0x2000+0x40 Read".to_string(),
            "buffer 0x0+0x90 Write".to_string(),
            "buffer 0x2000+0x40 Read".to_string(),
            "buffer 0x100+0x90 Write".to_string(),
        ]);
        // The fill is the only writer the first slot meets; the second slot's range meets nothing.
        assert_eq!((barriers, t.rec.hazards.barriers), (1, 1));
        let g = t.gpu.lock();
        for (run, offset) in [(0, 0), (1, 256)] {
            assert_eq!(g.runs[run].0[2], Desc::Storage { binding: 2, buffer: vk::Buffer::from_raw(60), offset, range: 144 });
            assert_eq!(g.runs[run].0.len(), 3);
        }
    }

    #[test]
    #[cfg(feature = "loop-watchdog")]
    fn frame_end_names_a_stopped_loop_by_its_slot_and_a_clean_frame_names_none() {
        let mut t = rig(vec![]);
        t.with_loops();
        let p = hash_of(&READER);
        for _ in 0..2 {
            assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        }
        // All zero: nothing is named (the case that must change nothing).
        t.rec.log.clear();
        t.frame_end();
        assert_eq!(t.rec.log, vec!["read_back 0x0+0x200".to_string()]);
        assert!(t.holes.0.is_empty(), "{:?}", t.holes.0);
        // Slot 1 counted one stopped invocation and holds the program's address.
        t.rec.patch = vec![(256, 1), (260, 0x1234_5000), (264, 0x4)];
        t.frame_end();
        assert_eq!(t.holes.0.len(), 1, "{:?}", t.holes.0);
        assert_eq!(t.holes.0[0].name, LOOP_WATCHDOG_STOPPED);
        assert_eq!(t.holes.0[0].addr, 0x4_1234_5000);
        assert_eq!(t.holes.0[0].at, Some(at()));
        // A frame with no loop dispatch reads nothing back.
        let mut u = rig(vec![]);
        assert_eq!(u.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        u.frame_end();
        assert!(u.holes.0.is_empty() && u.rec.log.iter().all(|l| !l.starts_with("read_back")), "{:?}", u.rec.log);
    }

    #[test]
    fn a_layout_larger_than_the_pushed_set_refuses_binding_unfilled_before_anything_is_recorded() {
        let mut t = rig(vec![]);
        let mut s = Slots::default();
        // The layout has a third binding no resource of the plan, and no watchdog, fills.
        s.0.insert(hash_of(&READER), ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: None, bindings: 3 });
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Skip(refusal::BINDING_UNFILLED));
        assert_eq!(t.holes.0[0].name, refusal::BINDING_UNFILLED);
        assert!(t.rec.log.is_empty() && t.gpu.lock().runs.is_empty());
        // A watchdog binding the slots do not name counts the same way.
        #[cfg(feature = "loop-watchdog")]
        {
            let mut s = Slots::default();
            s.0.insert(hash_of(&READER), ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: Some(2), bindings: 2 });
            t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
            assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE)), Verdict::Skip(refusal::BINDING_UNFILLED));
        }
    }

    /// A default build binds no watchdog and reads none back: a program whose translation carries one is refused by
    /// name with nothing recorded, and the frame's end reads nothing (the case that must change nothing for a
    /// program without a loop is every other test of this file).
    #[test]
    #[cfg(not(feature = "loop-watchdog"))]
    fn a_default_build_refuses_a_program_with_a_watchdog_binding_by_name_and_reads_nothing_back() {
        let mut t = rig(vec![]);
        t.with_loops();
        let p = hash_of(&READER);
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Skip(refusal::LOOP_WATCHDOG_NOT_BUILT));
        assert_eq!(t.holes.0.last().unwrap().name, refusal::LOOP_WATCHDOG_NOT_BUILT);
        assert!(t.rec.log.is_empty() && t.gpu.lock().runs.is_empty(), "{:?}", t.rec.log);
        t.frame_end();
        assert!(t.rec.log.is_empty(), "{:?}", t.rec.log);
    }

    #[test]
    #[cfg(feature = "loop-watchdog")]
    fn the_watchdog_slots_run_out_by_name() {
        let mut t = rig(vec![]);
        t.with_loops();
        let p = hash_of(&READER);
        for _ in 0..WATCHDOG_SLOTS {
            assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        }
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Skip(refusal::WATCHDOG_SLOTS_FULL));
        assert_eq!(t.holes.0.last().unwrap().name, refusal::WATCHDOG_SLOTS_FULL);
        // A new frame starts the slots (and the fill) over.
        t.c.new_frame();
        t.rec.log.clear();
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.rec.log[0], "fill 0x0+0x40000 0");
    }

    #[test]
    fn a_buffer_spec_the_store_did_not_build_by_the_rule_is_refused() {
        let mut t = rig(vec![]);
        let mut s = Slots::default();
        // The old default of a raw buffer carried a swizzle; the rule gives (0, 0).
        s.0.insert(hash_of(&READER), ComputeSlots { sgpr: 0, res: vec![slot(0, 1, ResSpec::Buffer { format: 0, dst_sel: 0xFAC })], watchdog: None, bindings: 2 });
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Skip(refusal::SPEC_DIFFERS));
    }

    /// One program id stored under several resource specs: `compute` and `slots` cannot tell them apart, and
    /// `compute_for` and `slots_for` choose by the dispatch's own specs (exactly one match, else a named refusal).
    struct Candidates(Vec<(Vec<Option<ResSpec>>, CsProgram, ComputeSlots)>);

    impl Candidates {
        fn pick(&self, specs: &DispatchSpecs) -> Result<&(Vec<Option<ResSpec>>, CsProgram, ComputeSlots), &'static str> {
            let mut hits = self.0.iter().filter(|c| c.0.len() == specs.len() && specs.iter().zip(&c.0).all(|(want, have)| want.is_none() || want == have));
            match (hits.next(), hits.next()) {
                (None, _) => Err(refusal::STORE_SPEC_UNMATCHED),
                (Some(one), None) => Ok(one),
                _ => Err(refusal::STORE_SPEC_AMBIGUOUS),
            }
        }
    }

    impl ComputeStore for Candidates {
        fn compute(&self, _id: &ComputeId) -> Result<CsProgram, &'static str> {
            Err(refusal::STORE_SPEC_AMBIGUOUS)
        }
        fn compute_for(&self, _id: &ComputeId, specs: &DispatchSpecs, _addresses: bool) -> Result<CsProgram, &'static str> {
            self.pick(specs).map(|c| c.1.clone())
        }
    }

    impl ComputeSlotSource for Candidates {
        fn slots(&self, _id: &ComputeId) -> Result<ComputeSlots, &'static str> {
            Err(refusal::STORE_SPEC_AMBIGUOUS)
        }
        fn slots_for(&self, _id: &ComputeId, specs: &DispatchSpecs, _addresses: bool) -> Result<ComputeSlots, &'static str> {
            self.pick(specs).map(|c| c.2.clone())
        }
    }

    impl ShaderStore for Candidates {
        fn graphics(&self, _key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
            Err(hole::STORE_MISS)
        }
    }

    /// The reader dispatched against a store of candidates: (verdict, the rig for what it ran).
    fn dispatch_candidates(specs: Vec<ResSpec>) -> (Verdict, Rig) {
        let mut t = rig(vec![]);
        // Each candidate is the reader's one buffer under one spec, bound at its own binding (10 + its index).
        let store = Arc::new(Candidates(specs.iter().enumerate().map(|(i, s)| {
            (vec![Some(*s)], program(vec![buffer(0, false)]), ComputeSlots { sgpr: 0, res: vec![slot(0, 10 + i as u32, *s)], watchdog: None, bindings: 2 })
        }).collect()));
        t.c = SeamCompute::with_census(store.clone(), Box::new(FakeGpu(t.gpu.clone())));
        let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &*store, &mut t.unrun);
        let v = t.c.dispatch(&at(), &direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE), &mut cx);
        (v, t)
    }

    #[test]
    fn translation_seal_compute_reports_the_consumed_lookup_stop() {
        use allwhy::{CollectWithWhatIf, ReplayDiagnostics};

        struct LookupStop {
            id: Result<CsProgram, &'static str>,
        }

        impl ComputeStore for LookupStop {
            fn compute(&self, _: &ComputeId) -> Result<CsProgram, &'static str> {
                self.id.clone()
            }

            fn compute_by_header(&self, _: &ComputeId, _: &DispatchHeader) -> Result<CsProgram, &'static str> {
                Err(refusal::STORE_HEADER_UNMATCHED)
            }

            fn compute_for(&self, _: &ComputeId, _: &DispatchSpecs, _: bool) -> Result<CsProgram, &'static str> {
                Err(refusal::STORE_SPEC_UNMATCHED)
            }
        }

        impl ShaderStore for LookupStop {
            fn graphics(&self, _: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
                unreachable!()
            }
        }

        for (lookup, expected) in [
            (Err(refusal::STORE_MISS), refusal::STORE_MISS),
            (Err(refusal::STORE_HEADER_AMBIGUOUS), refusal::STORE_HEADER_UNMATCHED),
            (Err(refusal::STORE_SPEC_AMBIGUOUS), refusal::STORE_SPEC_UNMATCHED),
            (Ok(program(vec![buffer(0, false)])), refusal::STORE_MISS),
        ] {
            let run = |observe: bool| {
                let mut t = rig(vec![]);
                t.c = SeamCompute::with_census(Arc::new(Slots::default()), Box::new(FakeGpu(t.gpu.clone())));
                let store = LookupStop { id: lookup.clone() };
                let mut cx = Ctx::replay(
                    Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes },
                    &mut t.images, &store, &mut t.unrun,
                );
                let regs = regs_for(READER_AT, TABLE);
                let packet = direct_packet([1, 1, 1], 0);
                let p = hash_of(&READER);
                let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
                let mut frame = CollectWithWhatIf::start(&totals, 0);
                let verdict = if observe {
                    t.c.dispatch_what_if(&at(), &packet, p, &regs, &mut cx, &mut allwhy::Evidence::default(),
                        CollectWithWhatIf::what_if(&mut frame))
                } else {
                    t.c.dispatch(&at(), &packet, p, &regs, &mut cx)
                };
                let report = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
                assert!(t.gpu.lock().runs.is_empty());
                (verdict, report)
            };
            let (strict, strict_report) = run(false);
            let (observed, report) = run(true);
            assert_eq!(strict, Verdict::Skip(expected));
            assert_eq!(observed, strict);
            let stop = format!("stage=Compute refusal={expected}");
            assert!(report.lines().any(|line| line.starts_with("shader_seal_stop") && line.contains(&stop)),
                "{report}");
            let sealed: Vec<_> = report.lines().filter(|line| line.starts_with("sealed_check=")).collect();
            assert_eq!(sealed.len(), 1, "{report}");
            assert!(sealed[0].contains("sealed_check=shader.receipt.lookup")
                && sealed[0].contains("branch=shader.receipt.lookup.absent")
                && sealed[0].contains("outcome=Fail"), "{report}");
            assert!(!strict_report.contains("shader_seal_stop"));
            assert!(!strict_report.contains("sealed_check=shader.receipt.lookup"));
        }
    }

    #[test]
    fn a_dispatch_the_store_cannot_tell_apart_runs_the_candidate_its_own_descriptor_matches() {
        // The reader's buffer is raw: the rule gives (0, 0) whatever the V# holds. The candidate of that spec is the
        // second one; its binding (11) is the one filled.
        let other = ResSpec::Buffer { format: 5, dst_sel: 0xFAC };
        let (v, t) = dispatch_candidates(vec![other, raw_buffer()]);
        assert_eq!(v, Verdict::Done, "{:?}", t.holes.0);
        let g = t.gpu.lock();
        assert_eq!(g.runs.len(), 1);
        assert_eq!(g.runs[0].0[1], Desc::Storage { binding: 11, buffer: vk::Buffer::null(), offset: 0x2000, range: 64 });
    }

    #[test]
    fn a_dispatch_whose_descriptor_matches_no_candidate_or_two_is_refused_by_name() {
        let (a, b) = (ResSpec::Buffer { format: 5, dst_sel: 0xFAC }, ResSpec::Buffer { format: 6, dst_sel: 0xFAC });
        let (v, t) = dispatch_candidates(vec![a, b]);
        assert_eq!(v, Verdict::Skip(refusal::STORE_SPEC_UNMATCHED));
        assert_eq!(t.holes.0[0].name, refusal::STORE_SPEC_UNMATCHED);
        assert!(t.gpu.lock().runs.is_empty());
        // Two candidates of the dispatch's own spec stay ambiguous: never the first of them.
        let (v, t) = dispatch_candidates(vec![raw_buffer(), raw_buffer()]);
        assert_eq!(v, Verdict::Skip(refusal::STORE_SPEC_AMBIGUOUS));
        assert!(t.gpu.lock().runs.is_empty());
    }

    fn put_program(arena: &mut OneRun, at: u64, words: &[u32]) {
        put(&mut arena.bytes, MEM + at, words);
    }

    #[test]
    fn placement_uses_one_proven_span_even_if_the_mapping_grows() {
        use std::cell::Cell;
        struct ExactArena {
            tail: u64,
            calls: Cell<usize>,
        }
        impl Arena for ExactArena {
            fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
                self.calls.set(self.calls.get() + 1);
                assert_eq!(r, GuestRange { base: BUFFER, len: 20 });
                if r.len > self.tail {
                    return Err(hole::ARENA_GAP);
                }
                Ok(BufRef { buffer: vk::Buffer::null(), offset: 16, len: r.len })
            }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
                panic!("placement must not read mapped memory")
            }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        }
        let c = SeamCompute::<crate::gpu::native_frame::images::NoDiag>::with_census(Arc::new(Slots::default()), Box::new(FakeGpu(Default::default())));
        let range = GuestRange { base: BUFFER, len: 20 };
        for tail in [20, 4096] {
            let a = ExactArena { tail, calls: Cell::new(0) };
            let p = c.place(&a, range, true).unwrap();
            assert_eq!(p.range, range);
            assert_eq!(p.vk_range, 20 + p.bias);
            assert_eq!(a.calls.get(), 1);
        }
        let short = ExactArena { tail: 19, calls: Cell::new(0) };
        assert!(c.place(&short, range, true).is_err());
        assert_eq!(short.calls.get(), 1);
        let zero = c.place(&short, GuestRange { base: BUFFER, len: 0 }, true).unwrap();
        assert!(zero.buf.is_none());
        assert_eq!(short.calls.get(), 1);
    }

    /// Atomic program: s_load_dwordx4 s[4:7], s[0:1], 0; buffer_atomic_<op> v1, v0, s[4:7] (OFFEN; GLC returns the old value).
    fn atomic_words(op: u32, glc: bool) -> [u32; 6] {
        [0xf4080100, 0xfa000000, 0xbf8cc07f, 0xe0001000 | op << 18 | u32::from(glc) << 14, 0x80010100, 0xbf810000]
    }

    fn order_matters(words: &[u32]) -> bool {
        wave_order_can_matter(&rdna::decode_program(words).unwrap())
    }

    /// The buffer atomic opcodes (gfx10 MUBUF): 0x30 swap, 0x31 cmpswap, 0x32 add, 0x33 sub, 0x34 csub, 0x35 smin, 0x36
    /// umin, 0x37 smax, 0x38 umax, 0x39 and, 0x3a or, 0x3b xor, 0x3c inc, 0x3d dec, 0x3e fcmpswap, 0x3f fmin, 0x40 fmax,
    /// and the 64-bit forms 0x50 swap_x2, 0x51 cmpswap_x2, 0x52 add_x2.
    const FREE_OPS: [u32; 11] = [0x30, 0x31, 0x32, 0x33, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x3b];

    #[test]
    fn every_translator_mapped_32_bit_buffer_atomic_leaves_the_order_free_with_or_without_a_return() {
        for op in FREE_OPS {
            assert!(!order_matters(&atomic_words(op, false)), "op {op:#x} without a return value");
            assert!(!order_matters(&atomic_words(op, true)), "op {op:#x} with a return value");
        }
        // Any mix of kinds in one program, returned or not.
        let two = |a: (u32, bool), b: (u32, bool)| [atomic_words(a.0, a.1)[..5].to_vec(), atomic_words(b.0, b.1)[3..].to_vec()].concat();
        assert!(!order_matters(&two((0x32, true), (0x33, false))));
        assert!(!order_matters(&two((0x30, true), (0x31, true))));
        assert!(!order_matters(&two((0x35, false), (0x36, true))));
        assert!(!order_matters(&two((0x32, false), (0x32, false))), "a returnless single kind stays free");
        assert!(!order_matters(&WRITER) && !order_matters(&READER), "no atomic: nothing depends on the order");
    }

    #[test]
    fn what_the_translator_does_not_map_runs_in_any_order_and_gws_and_ordered_count_stay_refused() {
        // csub, inc, dec and the float atomics (no equal SPIR-V operation), the 64-bit forms (no 64-bit mapping): the order can matter,
        // and any order is a valid result.
        for op in [0x34, 0x3c, 0x3d, 0x3e, 0x3f, 0x40, 0x50, 0x51, 0x52] {
            assert!(order_matters(&atomic_words(op, false)), "op {op:#x}");
            assert!(order_matters(&atomic_words(op, true)), "op {op:#x} with a return value");
            assert_eq!(order_of(&atomic_words(op, false)), WaveOrder::AnyValid, "op {op:#x}");
            assert_eq!(order_of(&atomic_words(op, true)), WaveOrder::AnyValid, "op {op:#x} with a return value");
        }
        // One unproven atomic among free ones is enough.
        let mix = [atomic_words(0x32, true)[..5].to_vec(), atomic_words(0x52, false)[3..].to_vec()].concat();
        assert_eq!(order_of(&mix), WaveOrder::AnyValid);
        // Local data share: the ordered count and GWS stay refused (the ISA defines their order), the global data share is any-valid.
        let ds = |op: u32, gds: bool| [0xD800_0000 | op << 18 | u32::from(gds) << 17, 0, 0xbf81_0000];
        assert_eq!(order_of(&ds(0x3f, false)), WaveOrder::Refused, "ds_ordered_count");
        assert_eq!(order_of(&ds(0x3f, true)), WaveOrder::Refused, "ds_ordered_count on the global data share");
        assert_eq!(order_of(&ds(0x19, true)), WaveOrder::Refused, "ds_gws_init");
        assert_eq!(order_of(&ds(0x1d, true)), WaveOrder::Refused, "ds_gws_barrier");
        assert_eq!(order_of(&ds(0, true)), WaveOrder::AnyValid, "ds_add_u32 on the global data share");
        assert_eq!(order_of(&ds(0, false)), WaveOrder::Free, "ds_add_u32 on the local data share is the work-group's own");
        // A refused form among any-valid ones stays refused.
        let both: Vec<u32> = [atomic_words(0x52, false)[..5].to_vec(), ds(0x19, true)[..2].to_vec(), vec![0xbf81_0000]].concat();
        assert_eq!(order_of(&both), WaveOrder::Refused);
    }

    fn order_of(words: &[u32]) -> WaveOrder {
        wave_order(&rdna::decode_program(words).unwrap())
    }

    /// A rig whose program at WRITER_AT's slot is `words`; the program's hash.
    fn atomic_rig(words: &[u32]) -> (Rig, u64) {
        let mut t = rig(vec![]);
        let p = hash_of(words);
        put(&mut t.arena.bytes, WRITER_AT, words);
        t.store.0.insert(p, program(vec![buffer(0, true)]));
        let mut s = Slots::default();
        s.0.insert(p, ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: None, bindings: 2 });
        t.c = SeamCompute::with_census(Arc::new(s), Box::new(FakeGpu(t.gpu.clone())));
        (t, p)
    }

    #[test]
    fn a_graphics_queue_dispatch_with_an_order_dependent_atomic_runs_and_is_counted_and_gws_is_still_refused() {
        let gfx = At { queue: crate::gpu::GFX, ..at() };
        // A returned 64-bit add (0x52): the order its waves run in can reach the result; any order is a valid one, so it is launched
        // like any dispatch and counted `dispatch_order_any_valid`.
        let (mut t, p) = atomic_rig(&atomic_words(0x52, true));
        let v = t.dispatch_at(&gfx, &direct_packet([1, 1, 1], 0), p, &regs_for(WRITER_AT, TABLE + 0x800));
        assert_eq!(v, Verdict::Done);
        assert!(t.holes.0.is_empty(), "{:?}", t.holes.0);
        assert_eq!(t.gpu.lock().runs.len(), 1);
        assert_eq!(t.images.launch_notes, vec![crate::gpu::native_frame::images::name::DISPATCH_ORDER_ANY_VALID]);
        // The same program on an asynchronous compute queue runs the same way (and is counted too).
        let (mut t, p) = atomic_rig(&atomic_words(0x52, true));
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), p, &regs_for(WRITER_AT, TABLE + 0x800));
        assert_eq!(v, Verdict::Done);
        assert_eq!(t.gpu.lock().runs.len(), 1);
        assert_eq!(t.images.launch_notes, vec![crate::gpu::native_frame::images::name::DISPATCH_ORDER_ANY_VALID]);
        // A GWS program (ds_gws_init on the global data share): the graphics queue refuses it by the old name, nothing is recorded.
        let gws = [0xD800_0000 | 0x19 << 18 | 1 << 17, 0, 0xbf81_0000];
        let (mut t, p) = atomic_rig(&gws);
        let v = t.dispatch_at(&gfx, &direct_packet([1, 1, 1], 0), p, &regs_for(WRITER_AT, TABLE + 0x800));
        assert_eq!(v, Verdict::Skip(refusal::GFX_DISPATCH_ORDER_UNPROVEN));
        assert_eq!((t.holes.0[0].name.as_str(), t.holes.0[0].addr), (refusal::GFX_DISPATCH_ORDER_UNPROVEN, WRITER_AT));
        assert!(t.gpu.lock().runs.is_empty(), "nothing was recorded");
        assert!(t.images.launch_notes.is_empty());
    }

    #[test]
    fn a_graphics_queue_dispatch_with_the_returned_buffer_add_runs() {
        let gfx = At { queue: crate::gpu::GFX, ..at() };
        let (mut t, p) = atomic_rig(&atomic_words(0x32, true));
        let v = t.dispatch_at(&gfx, &direct_packet([1, 1, 1], 0), p, &regs_for(WRITER_AT, TABLE + 0x800));
        assert_eq!(v, Verdict::Done);
        assert_eq!(t.gpu.lock().runs.len(), 1);
    }

    /// The writer's V# (in its table at +0x800) pointed at `base`, `bytes` long.
    fn writer_over<C: allwhy::Census, P: PicturePolicy>(t: &mut Rig<C, P>, base: u64, bytes: u32) {
        put(&mut t.arena.bytes, TABLE + 0x800, &vsharp(base, bytes));
    }

    struct DispatchParity { cascade: bool }

    impl allwhy::ParityFixture for DispatchParity {
        type Outcome = (Vec<Verdict>, crate::gpu::native_frame::issue::sched::Tally, Vec<String>, Vec<(String, String)>,
            Vec<(u64, u64, u64, bool)>, crate::gpu::native_frame::issue::taint::Taint, Vec<&'static str>, Vec<String>, GpuLog);

        fn run<D: allwhy::ReplayDiagnostics, P: PicturePolicy>(&self, run_all: bool) -> Self::Outcome {
            use crate::gpu::native_frame::issue::{allwhy::first_hole, sched::Tally};
            let mut t = rig_with_pictures::<D::Census, P>(vec![]);
            writer_over(&mut t, BUFFER, 0x40);
            if self.cascade { t.store.0.remove(&hash_of(&WRITER)); }
            t.unrun.run_all = run_all;
            let mut totals = D::Totals::default();
            let mut frame = D::start(&totals, 2);
            let mut tally = Tally::default();
            let mut verdicts = Vec::new();
            let opcode = crate::hle::libs::agc_cmd::op::DISPATCH_DIRECT;
            for (seq, code, table) in [(1, WRITER_AT, TABLE + 0x800), (2, READER_AT, TABLE), (3, READER_AT, TABLE)] {
                if seq == 3 {
                    put(&mut t.arena.bytes, TABLE, &vsharp(BUFFER + 0x80, 64));
                }
                let writer = seq == 1;
                let packet = DispatchPacket { predicated: writer && self.cascade, ..direct_packet([1, 1, 1], 0) };
                let program = if writer { hash_of(&WRITER) } else { hash_of(&READER) };
                let at = At { queue: if writer { 0 } else { 1 }, seq, packet: MEM + 4 * seq, ..at() };
                let regs = regs_for(code, table);
                t.unrun.cmd = at.cmd();
                let start = t.holes.0.len();
                let verdict = if D::ENABLED {
                    let observed = D::collecting(&mut frame);
                    observed.update_writes(&t.unrun.log);
                    let mut evidence = std::mem::take(observed.start(at, opcode));
                    let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
                    let regs = regs_for(code, table);
                    let v = if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
                        let capture = allwhy::what_if::wifrange::Capture::new(at, D::what_if(&mut frame), seq);
                        t.c.what_if_binding_ranges(&at, &packet, program, &regs, &mut cx, &capture);
                        let shadow = D::what_if(&mut frame);
                        super::what_if_packet(at, &regs, &Ok(packet), t.c.what_if_group_limits(), shadow);
                        t.c.dispatch_what_if(&at, &packet, program, &regs, &mut cx, &mut evidence, shadow)
                    } else {
                        t.c.dispatch_observed(&at, &packet, program, &regs, &mut cx, &mut evidence)
                    };
                    let newly_named = &t.holes.0[start..];
                    evidence.actual_holes(at, newly_named);
                    let observed = D::collecting(&mut frame);
                    *observed.start(at, opcode) = evidence;
                    observed.finish(at, opcode, v, first_hole(newly_named, at, v), t.unrun.taint.is_tainted(at.cmd()), false);
                    v
                } else {
                    t.dispatch_at(&at, &packet, program, &regs)
                };
                tally.note_taint(verdict, t.unrun.taint.is_tainted(at.cmd()));
                verdicts.push(verdict);
            }
            if D::ENABLED {
                D::collecting(&mut frame).include_actual_holes(&t.holes.0);
            }
            let report = D::finish(frame, &mut totals);
            assert_eq!(report.is_some(), D::ENABLED);
            if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
                let text = report.as_ref().expect("WhatIf report");
                assert!(text.contains("check=dispatch.store.id "), "{text}");
                assert!(text.contains("check=dispatch.record.launch "), "{text}");
                assert!(text.contains("rule=descriptor.vsharp.type"), "{text}");
            }
            if let Some(report) = report.filter(|_| self.cascade) {
                assert!(report.contains(&format!("strict:{:?}", refusal::STORE_MISS)), "{report}");
                assert!(report.contains(&format!("root:{:?}", refusal::PREDICATION_UNPROVEN)), "{report}");
                assert!(D::text(&totals).unwrap().contains(&format!("root_writer {:?}", refusal::PREDICATION_UNPROVEN)));
            }
            if self.cascade {
                assert_eq!(verdicts[0], Verdict::Skip(refusal::PREDICATION_UNPROVEN));
                assert_eq!(tally.refused(), if run_all { 1 } else { 2 });
                assert_eq!(tally.tainted, u64::from(run_all));
            }
            assert_eq!(verdicts[2], Verdict::Done);
            assert_eq!(t.c.take_table_census().is_some(), <D::Census as allwhy::Census>::ENABLED);
            let named = t.holes.0.iter().map(ToString::to_string).collect::<Vec<_>>();
            let legacy = t.holes.1.iter().map(|r| (r.first_text(), r.text())).collect::<Vec<_>>();
            let gpu = std::mem::take(&mut *t.gpu.lock());
            (verdicts, tally, named, legacy, t.unrun.log, t.unrun.taint, t.images.launch_notes, t.rec.log, gpu)
        }
    }

    #[test]
    fn allwhy_dispatch_and_writer_cascade_preserve_native_operations_across_replay_policies() {
        allwhy::check_parity(DispatchParity { cascade: false });
        allwhy::check_parity(DispatchParity { cascade: true });
    }

    #[test]
    fn a_skipped_writer_notes_the_range_it_would_have_written_and_the_reads_of_it_are_refused() {
        let mut t = rig(vec![]);
        writer_over(&mut t, BUFFER, 0x40);
        // The writer's store misses: not recorded, its V# range is on the book, nothing is unknown.
        t.store.0.remove(&hash_of(&WRITER));
        t.unrun.cmd = 2044;
        assert_eq!(t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Skip(refusal::STORE_MISS));
        assert_eq!(t.unrun.unknown, 0, "{:?}", t.unrun.why);
        assert!(t.unrun.ranges.overlaps(BUFFER, BUFFER + 0x40) && !t.unrun.ranges.overlaps(BUFFER + 0x40, BUFFER + 0x80) && !t.unrun.ranges.overlaps(BUFFER - 0x40, BUFFER));
        // The reader's buffer is that range: refused by name, at the buffer, and nothing is recorded.
        // The detail is the command that noted the range (the skipped writer's number).
        t.unrun.cmd = 2045;
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::SkipDetail(refusal::UNRUN_WRITER_READ, 2044));
        assert_eq!((t.holes.0.last().unwrap().name.as_str(), t.holes.0.last().unwrap().addr), (refusal::UNRUN_WRITER_READ, BUFFER));
        assert!(t.gpu.lock().runs.is_empty() && t.rec.log.is_empty());
        // Where it must change nothing: the same reader over a buffer the skipped writer does not touch.
        let mut t = rig(vec![]);
        writer_over(&mut t, BUFFER + 0x80, 0x40);
        t.store.0.remove(&hash_of(&WRITER));
        t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800));
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.gpu.lock().runs.len(), 1);
    }

    /// A skipped dispatch's store through a T# is told to the image store (which voids the metadata fills pending over a DCC
    /// T#'s metadata, as a recorded store does); a skipped dispatch with only a buffer store tells it nothing.
    #[test]
    fn a_skipped_dispatch_that_stores_through_a_t_sharp_tells_the_image_store() {
        use rdna::tables::{MIMG, MUBUF};
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let words = vec![(0x3C << 26) | (op(MIMG, "image_store") << 18) | (0xF << 8) | (1 << 3), 4 << 8, 0xBF81_0000];
        let p = hash_of(&words);
        let mut t = rig(vec![]);
        put_program(&mut t.arena, 0x800, &words);
        let tsharp = [0x1000u32, 0, 0, 9 << 28, 0, 0, 1 << 21, 0];
        let mut r = regs_for(MEM + 0x800, 0);
        r.set(Space::Sh, REG_RSRC2, 12 << 1);
        for (i, w) in tsharp.iter().enumerate() {
            r.set(Space::Sh, REG_USER_DATA + i as u32, *w);
        }
        // The program is not in the store: the dispatch is skipped and its writes are noted from its plan.
        assert_eq!(t.dispatch(&direct_packet([2, 1, 1], 0), p, &r), Verdict::Skip(refusal::STORE_MISS));
        assert_eq!(t.images.unrun_stores, vec![tsharp]);
        // Where it must change nothing: a skipped buffer writer tells the image store no T#.
        let mut t = rig(vec![]);
        writer_over(&mut t, BUFFER, 0x40);
        t.store.0.remove(&hash_of(&WRITER));
        t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800));
        assert!(t.images.unrun_stores.is_empty());
        let _ = MUBUF;
    }

    #[test]
    fn a_graphics_queue_dispatch_without_a_returning_atomic_changes_nothing() {
        let gfx = At { queue: crate::gpu::GFX, ..at() };
        // A program with a returnless add: order free.
        let (mut t, p) = atomic_rig(&atomic_words(0x32, false));
        assert_eq!(t.dispatch_at(&gfx, &direct_packet([1, 1, 1], 0), p, &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Done);
        // A program with no atomic at all (the writer).
        let mut t = rig(vec![]);
        assert_eq!(t.dispatch_at(&gfx, &direct_packet([1, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Done);
        assert!(t.holes.0.is_empty());
    }

    #[test]
    fn a_live_context_keeps_no_book_and_a_dispatch_after_a_skipped_writer_is_not_checked() {
        // The replay's answer for the same two dispatches (the test above): the reader is refused as an unrun read.
        let mut t = rig(vec![]);
        t.live = true;
        writer_over(&mut t, BUFFER, 0x40);
        t.store.0.remove(&hash_of(&WRITER));
        assert_eq!(t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Skip(refusal::STORE_MISS));
        assert_eq!((t.unrun.unknown, t.unrun.ranges.len()), (0, 0), "the live context noted nothing");
        // An unknown writer on the replay's book is not looked at either.
        t.unrun.raise("test");
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE)), Verdict::Done);
        assert_eq!(t.gpu.lock().runs.len(), 1);
    }

    #[test]
    fn a_skipped_dispatch_with_a_store_no_descriptor_bounds_raises_by_the_stores_name() {
        // global_store_dword with SADDR NULL (the address is VGPR + offset): the plan names no resource for it.
        let words = [0xdc70_8000, 0x007d_0100, 0xbf81_0000];
        let mut t = rig(vec![]);
        put(&mut t.arena.bytes, WRITER_AT, &words);
        assert_eq!(t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&words), &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Skip(refusal::STORE_MISS));
        assert_eq!((t.unrun.unknown, t.unrun.why.get("store_global_vaddr")), (1, Some(&1)), "{:?}", t.unrun.why);
        // Where it must change nothing: the same skip with a buffer store (the writer) is bounded by its V#.
        let mut t = rig(vec![]);
        writer_over(&mut t, BUFFER, 0x40);
        t.store.0.remove(&hash_of(&WRITER));
        t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800));
        assert_eq!(t.unrun.unknown, 0, "{:?}", t.unrun.why);
    }

    #[test]
    fn a_skipped_dispatch_whose_descriptors_cannot_be_read_raises_unknown_by_its_cause_and_refuses_every_read_after() {
        // The writer's table lies in a save hole: its V# is not proven, so what it would have written is not known.
        let mut t = rig(vec![(GuestRange { base: TABLE + 0x800, len: 0x10 }, "cpu_write_during_frame".into())]);
        t.store.0.remove(&hash_of(&WRITER));
        assert_eq!(t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800)), Verdict::Skip(refusal::STORE_MISS));
        assert_eq!(t.unrun.unknown, 1);
        assert_eq!(t.unrun.why.get("cpu_write_during_frame"), Some(&1));
        assert_eq!(t.unrun.first, Some("cpu_write_during_frame"));
        // Any dispatch that follows reads memory the unknown writer may have written.
        assert_eq!(t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE)), Verdict::Skip(refusal::UNRUN_WRITER_READ));
        // That refusal is itself noted without making a second unknown of the reader (it writes nothing).
        assert_eq!(t.unrun.unknown, 1);
        // And a program whose code does not hash to its name cannot say what it writes.
        let mut t = rig(vec![]);
        t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&WRITER) ^ 1, &regs_for(WRITER_AT, TABLE + 0x800));
        assert_eq!((t.unrun.unknown, t.unrun.why.get(refusal::PGM_HASH_DIFFERS)), (1, Some(&1)));
    }

    #[test]
    fn a_dispatch_the_book_skipped_before_the_consumer_is_named_from_the_code_at_its_address() {
        let mut t = rig(vec![]);
        writer_over(&mut t, BUFFER, 0x40);
        {
            let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            t.c.skipped_before(&at(), WRITER_AT, &regs_for(WRITER_AT, TABLE + 0x800), refusal::PGM_UNREGISTERED, &mut cx);
        }
        assert_eq!(t.unrun.unknown, 0, "{:?}", t.unrun.why);
        assert!(t.unrun.ranges.overlaps(BUFFER, BUFFER + 0x40));
        // Code that is not in the saved memory at that address: unknown.
        {
            let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            t.c.skipped_before(&at(), MEM + 0x10000, &regs_for(MEM + 0x10000, TABLE), refusal::PGM_UNREGISTERED, &mut cx);
        }
        assert_eq!(t.unrun.unknown, 1);
    }

    #[test]
    fn a_dispatch_whose_packet_did_not_decode_is_noted_by_its_registered_program() {
        let mut t = rig(vec![]);
        writer_over(&mut t, BUFFER, 0x40);
        {
            let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            t.c.packet_refused_before(&at(), WRITER_AT, hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800), refusal::PACKET_SHORT, &mut cx);
        }
        assert_eq!(t.unrun.unknown, 0, "{:?}", t.unrun.why);
        assert!(t.unrun.ranges.overlaps(BUFFER, BUFFER + 0x40));
        // Code that is not the registered program's: the writes are unknown, as for a dispatch the consumer refused.
        {
            let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes }, &mut t.images, &t.store, &mut t.unrun);
            t.c.packet_refused_before(&at(), WRITER_AT, hash_of(&WRITER) ^ 1, &regs_for(WRITER_AT, TABLE + 0x800), refusal::PACKET_SHORT, &mut cx);
        }
        assert_eq!((t.unrun.unknown, t.unrun.why.get(refusal::PGM_HASH_DIFFERS)), (1, Some(&1)));
    }

    #[test]
    fn indirect_arguments_a_skipped_command_may_have_written_refuse_the_dispatch() {
        let indirect = DispatchPacket { groups: None, indirect: Some(GuestRange { base: ARGS, len: 12 }), initiator: INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        let mut t = rig(vec![]);
        t.unrun.note(GuestRange { base: ARGS + 8, len: 4 });
        assert_eq!(t.dispatch(&indirect, hash_of(&READER), &regs_for(READER_AT, TABLE)), Verdict::SkipDetail(refusal::INDIRECT_ARGS_UNRUN_WRITER, 0));
        // A range beside the arguments changes nothing.
        let mut t = rig(vec![]);
        t.ring = 0x9000;
        t.unrun.note(GuestRange { base: ARGS + 12, len: 4 });
        assert_eq!(t.dispatch(&indirect, hash_of(&READER), &regs_for(READER_AT, TABLE)), Verdict::Done);
    }

    #[test]
    fn a_descriptor_word_over_a_noted_range_is_not_the_saves_to_read() {
        let mut t = rig(vec![]);
        t.unrun.note(GuestRange { base: TABLE + 0x10, len: 4 });
        // The reader's scalar load of the data dword at TABLE + 0x10.
        let v = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE));
        assert_eq!(v, Verdict::Skip(refusal::UNRUN_WRITER_READ));
        assert_eq!(t.holes.0.last().unwrap().addr, TABLE + 0x10);
    }

    /// G487 (carry, unit C join): one dispatch through `Ctx::live_call` (the shared live book plus the call's own delta). A skipped writer (command 7)
    /// covers the buffer the READER reads. The strict and the replay answer is `unrun_writer_read` (the tests above); a live call runs: the verdict is
    /// `Done`, the device launch is recorded, the buffer is bound as the game's memory holds it, no hole is booked, and the command is tainted by
    /// `unrun_writer_read` with the skipped writer as its root. The book gates what a tainted live command publishes (`dispatch_writes` in
    /// `compute.rs`: live, not run-all, `!tainted_now() || publishes_tainted()`); the rig's arena has no `visibility()` (the default is an error), so
    /// the write itself is not observable here: the gate's inputs are asserted instead. The must-change-nothing case is the same dispatch with
    /// nothing skipped: it runs the same and notes nothing.
    #[test]
    fn a_live_dispatch_reading_a_skipped_writers_buffer_runs_and_notes_unrun_writer_read() {
        use crate::gpu::native_frame::issue::seam::{LiveBook, Unrun, UnrunBook};
        let go = |skipped_writer: bool| {
            let mut t = rig(vec![]);
            let shared = LiveBook::default();
            if skipped_writer {
                {
                    let mut book = shared.write();
                    book.cmd = 7;
                    book.note(GuestRange { base: BUFFER, len: 0x40 });
                }
                shared.mark();
            }
            let mut delta = Unrun::default();
            delta.cmd = at().cmd();
            {
                let book = UnrunBook::live_call(&shared, &mut delta);
                assert!(book.is_live() && book.carry() && book.publishes_tainted() && !book.run_all());
            }
            let verdict = {
                let io = Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes };
                let mut cx = Ctx::live_call(io, &mut t.images, &t.store, UnrunBook::live_call(&shared, &mut delta));
                t.c.dispatch(&at(), &direct_packet([1, 1, 1], 0), hash_of(&READER), &regs_for(READER_AT, TABLE), &mut cx)
            };
            let kinds: Vec<String> = delta.taint.cmds.get(&at().cmd()).map(|rs| rs.iter().map(|r| r.kind.clone()).collect()).unwrap_or_default();
            let roots: Vec<u64> = delta.taint.cmds.get(&at().cmd()).into_iter().flatten()
                .filter(|r| r.kind == refusal::UNRUN_WRITER_READ).flat_map(|r| r.roots.clone()).collect();
            let runs = t.gpu.lock().runs.len();
            (verdict, runs, kinds, roots, t.holes.0.len(), t.rec.log.clone())
        };
        let (verdict, runs, kinds, roots, holes, log) = go(true);
        assert_eq!(verdict, Verdict::Done, "a live call runs a dispatch whose input a skipped writer covers");
        assert_eq!(runs, 1, "the device launch is recorded");
        assert!(log.iter().any(|l| l == "buffer 0x2000+0x40 Read"), "the buffer is bound as the game's memory holds it: {log:?}");
        assert_eq!(holes, 0, "a carried proof books no hole");
        assert!(kinds.iter().any(|k| k == refusal::UNRUN_WRITER_READ), "{kinds:?}");
        assert!(roots.contains(&7), "the skipped writer is the root: {roots:?}");
        // Must change nothing: with nothing skipped the same dispatch is clean (same launch, no reason).
        let (verdict, runs, kinds, _, holes, log) = go(false);
        assert_eq!((verdict, runs, holes), (Verdict::Done, 1, 0));
        assert!(log.iter().any(|l| l == "buffer 0x2000+0x40 Read"), "{log:?}");
        assert!(kinds.is_empty(), "{kinds:?}");
    }

    /// The native range comes from the proof that covers every access.
    #[test]
    fn a_global_base_is_sized_by_the_proven_extent() {
        let res = |extent, proven_extent| rdna::analysis::Resource { kind: rdna::analysis::ResKind::Global, dwords: Vec::new(), written: false, read: true, formatted: false, atomic: false, table: None, extent, proven_extent, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false };
        assert_eq!(global_extent(&res(Some(64), Some(32))), Some(32));
        assert_eq!(global_extent(&res(Some(64), None)), None);
        assert_eq!(global_extent(&res(None, Some(816))), Some(816));
        assert_eq!(global_extent(&res(None, None)), None);
    }

    /// A storage image bound per mip level in the fixed layout: the mip block row holds the index of each level's storage view, the
    /// views past the T#'s last level repeat the last, and each view's entry is keyed by the T# words of its level.
    #[test]
    fn a_mip_block_row_holds_each_levels_view_index_and_repeats_the_last() {
        use crate::gpu::native_frame::bindless::{Purpose, Slot};
        let binding = rdna::translate::bindless_storage_binding(0, NumClass::Float);
        // A T# of 64x64 whose base level is 1, three levels (a level the size does not hold is clamped into the chain, `images::effective_mips`).
        let words = [0x1000u32, 3 << 30, 15 | (63 << 14), (9 << 28) | (1 << 12) | (3 << 16), 0, 0, 0, 0];
        let views: Vec<vk::ImageView> = (0..3).map(|k| vk::ImageView::from_raw(100 + k)).collect();
        let mut asked: Vec<(u64, [u32; 8], Purpose)> = Vec::new();
        let row = mip_block_row(&words, &views, binding, &mut |view, key| {
            asked.push((ash::vk::Handle::as_raw(view), key.words, key.purpose));
            Ok(Slot { binding, index: 10 + (ash::vk::Handle::as_raw(view) - 100) as u32 })
        }).unwrap();
        let mut want = [12u32; rdna::translate::MIP_VIEWS as usize];
        want[..3].copy_from_slice(&[10, 11, 12]);
        assert_eq!(row, want);
        // The level k view is keyed by the words with base level 1 + k, as a storage view.
        assert_eq!(asked.len(), 3);
        for (k, (_, w, p)) in asked.iter().enumerate() {
            assert_eq!((w[3] >> 12) & 0xf, 1 + k as u32);
            assert_eq!((w[3] & !(0xf << 12)), words[3] & !(0xf << 12));
            assert_eq!(*p, Purpose::Storage);
        }
        // A slot of another array than the stored translation declared is refused by name; a table with no room is that name.
        assert_eq!(mip_block_row(&words, &views, binding, &mut |_, _| Ok(Slot { binding: binding + 1, index: 1 })), Err(crate::gpu::native_frame::bindless::BINDING_DIFFERS));
        assert_eq!(mip_block_row(&words, &views, binding, &mut |_, _| Err("array_full")), Err("array_full"));
    }

    mod compare_dispatch;
}

#[test]
fn allwhy_keeps_independent_packet_and_missing_applied_compute_registers() {
    use super::issue::allwhy::Evidence;
    use super::regs::regvalid;
    let mut regs = Regs::default();
    regs.unprove_addr(0xb84c);
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x4000 };
    let first = regvalid::dispatch(&regs).expect_err("unset dispatch context");
    let mut evidence = Evidence::default();
    regvalid::observe_dispatch(&regs, &mut evidence);
    observe_packet(at, &regs, &Err(refusal::SET_BASE_UNKNOWN), &mut evidence);
    assert!(evidence.contains(first));
    assert!(evidence.contains(refusal::SET_BASE_UNKNOWN));
    assert_eq!(regvalid::dispatch(&regs), Err(first));
}

/// The extent of a pointer no proof bounds (`ptrext`): the game's own GPU-visible mapping run that holds its base, cut at the engine's
/// newer image, the device's reported limit, the shader's 32-bit length and the arena run; every refusal named.
mod ptrext_rule {
    use super::super::ptrext::{self, PointerBind, fixture::{MapArena, rec}, name, pointer_extent, map_run_extent};
    use super::super::compute::GuestRange;
    use super::super::issue::seam::{Arena, BufRef, hole};
    use crate::mem::{PROT_CPU_READ, PROT_CPU_WRITE, PROT_GPU_READ, PROT_GPU_WRITE};

    const A: u64 = 0x10_0000_0000;
    const GR: u32 = PROT_GPU_READ | PROT_CPU_READ;
    const GRW: u32 = PROT_GPU_READ | PROT_GPU_WRITE | PROT_CPU_READ | PROT_CPU_WRITE;
    const CPU: u32 = PROT_CPU_READ | PROT_CPU_WRITE;

    fn arena(recs: Vec<crate::mem::MapRec>) -> MapArena {
        MapArena { recs: Some(recs), run: (0, u64::MAX), image: None }
    }
    fn bind(a: &MapArena, base: u64, write: bool, cap: Option<u64>) -> Result<PointerBind, &'static str> {
        pointer_extent(a, &crate::gpu::native_frame::images::NativeImages::new(), base, write, cap)
    }

    #[test]
    fn ptrext_base_inside_a_gpu_readable_map() {
        let a = arena(vec![rec(A, 0x1_0000, GR)]);
        assert_eq!(bind(&a, A + 0x100, false, None), Ok(PointerBind { len: 0x1_0000 - 0x100, cut: None }));
        assert_eq!(bind(&a, A, false, None), Ok(PointerBind { len: 0x1_0000, cut: None }));
    }

    #[test]
    fn ptrext_gpu_neighbours_join_and_a_cpu_only_neighbour_or_gap_stops() {
        let recs = vec![rec(A, 0x1000, GR), rec(A + 0x1000, 0x2000, GRW), rec(A + 0x3000, 0x1000, CPU), rec(A + 0x4000, 0x1000, GR)];
        assert_eq!(map_run_extent(&recs, A + 0x10, false), Ok(0x3000 - 0x10));
        assert_eq!(map_run_extent(&recs, A + 0x4000, false), Ok(0x1000), "past the CPU-only map: its own run");
        let gap = vec![rec(A, 0x1000, GR), rec(A + 0x2000, 0x1000, GR)];
        assert_eq!(map_run_extent(&gap, A, false), Ok(0x1000), "a gap ends the run");
        let mut reserved = rec(A + 0x1000, 0x1000, GR);
        reserved.kind = crate::mem::VmaKind::Reserved.code();
        assert_eq!(map_run_extent(&[rec(A, 0x1000, GR), reserved], A, false), Ok(0x1000), "a reservation ends the run");
    }

    #[test]
    fn ptrext_a_write_needs_gpu_write() {
        let recs = vec![rec(A, 0x1000, GRW), rec(A + 0x1000, 0x1000, GR)];
        assert_eq!(map_run_extent(&recs, A, true), Ok(0x1000), "a read-only neighbour ends a written run");
        assert_eq!(map_run_extent(&recs, A, false), Ok(0x2000));
        assert_eq!(map_run_extent(&recs, A + 0x1000, true), Err(name::GLOBAL_BASE_UNMAPPED));
        assert_eq!(bind(&arena(recs), A + 0x1000, true, None), Err(name::GLOBAL_BASE_UNMAPPED));
    }

    #[test]
    fn ptrext_image_cut_shorter_than_the_map() {
        let mut a = arena(vec![rec(A, 0x10_0000, GR)]);
        a.image = Some(A + 0x400);
        assert_eq!(bind(&a, A, false, None), Ok(PointerBind { len: 0x400, cut: Some(name::GLOBAL_EXTENT_IMAGE_CUT) }));
        // An image above the run cuts nothing.
        a.image = Some(A + 0x20_0000);
        assert_eq!(bind(&a, A, false, None), Ok(PointerBind { len: 0x10_0000, cut: None }));
    }

    #[test]
    fn ptrext_base_in_a_gap_is_named() {
        let a = arena(vec![rec(A, 0x1000, GR), rec(A + 0x2000, 0x1000, GR)]);
        assert_eq!(bind(&a, A + 0x1800, false, None), Err(name::GLOBAL_BASE_UNMAPPED));
        assert_eq!(bind(&a, A - 4, false, None), Err(name::GLOBAL_BASE_UNMAPPED));
        assert_eq!(map_run_extent(&[], A, false), Err(name::GLOBAL_BASE_UNMAPPED));
        assert_eq!(bind(&arena(vec![rec(A, 0x1000, CPU)]), A, false, None), Err(name::GLOBAL_BASE_UNMAPPED), "CPU-only base");
    }

    #[test]
    fn ptrext_device_limit_clamp_with_a_made_up_device_report() {
        // A made-up device that reports maxStorageBufferRange = 0x1800 (not a power of two, no real card).
        struct Report { max_storage_buffer_range: u32 }
        let made_up = Report { max_storage_buffer_range: 0x1802 };
        let a = arena(vec![rec(A, 0x10_0000, GR)]);
        let cap = Some(u64::from(made_up.max_storage_buffer_range));
        assert_eq!(bind(&a, A, false, cap), Ok(PointerBind { len: 0x1800, cut: Some(name::GLOBAL_EXTENT_OVER_DEVICE_LIMIT) }), "clamped, whole dwords");
        // A limit above the run cuts nothing.
        assert_eq!(bind(&a, A, false, Some(1 << 30)), Ok(PointerBind { len: 0x10_0000, cut: None }));
    }

    #[test]
    fn ptrext_over_4g_clamps_to_the_shader_length() {
        let a = arena(vec![rec(A, 8 << 30, GR)]);
        assert_eq!(bind(&a, A, false, None), Ok(PointerBind { len: ptrext::SHADER_LEN_MAX, cut: Some(name::GLOBAL_EXTENT_OVER_4G) }));
    }

    #[test]
    fn ptrext_the_arena_run_end_cuts_as_arena_gap() {
        let mut a = arena(vec![rec(A, 0x10_0000, GR)]);
        a.run = (A - 0x1000, A + 0x2003);
        assert_eq!(bind(&a, A, false, None), Ok(PointerBind { len: 0x2000, cut: Some(name::ARENA_GAP) }));
        a.run = (A + 0x10, A + 0x2000);
        assert_eq!(bind(&a, A, false, None), Ok(PointerBind { len: 0, cut: Some(name::ARENA_GAP) }), "no device run behind the base: every lane named");
    }

    #[test]
    fn ptrext_no_map_table_refuses() {
        let a = MapArena { recs: None, run: (0, u64::MAX), image: None };
        assert_eq!(bind(&a, A, false, None), Err(name::GLOBAL_EXTENT_NO_MAP_TABLE));
        // The seam's default (an arena that has no table) is the same refusal.
        struct Bare;
        impl Arena for Bare {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err("none") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        }
        assert_eq!(Arena::pointer_extent(&Bare, A, false), Err(name::GLOBAL_EXTENT_NO_MAP_TABLE));
    }
}
