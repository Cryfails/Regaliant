use super::*;
use super::super::effects::dma_ranges::{DmaRanges, Insert, MAX_RANGES};
use super::super::issue::allwhy::what_if::Scope;
use core::fmt::Debug;

const AT: At = At { queue: 1, submit: 2, seq: 3, packet: 0x1000 };
const SRC: u64 = 0x1000_0000;
const DST: u64 = 0x2000_0000;
const RSRC2: u32 = (8 << 1) | (1 << 7);
const GROUPS: [u32; 3] = [1; 3];
const LOCAL: [u32; 3] = [4, 1, 1];

pub(in crate::gpu::native_frame) fn visit(mut record: impl FnMut(&Scope)) {
    dispatch_operands(&mut record);
    dispatch_invariants(&mut record);
    source_domains(&mut record);
    program_operands(&mut record);
    dma_intervals(&mut record);
}

pub(in crate::gpu::native_frame) fn copy_layout_seal_fixtures() -> (rdna::seal::WitnessBatch, Vec<rdna::seal::Input>) {
    use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

    let mut batch = WitnessBatch::default();
    let mut expected = Vec::new();
    let mut input = |check, prerequisite, class, facts| {
        let input = Input {
            row: RowKey { family: "wifcomp", owner: "copyproof.rs::dispatch_copy", check, part: "0", prerequisite },
            scenario: "copy-layout",
            class,
            occurrence: Occurrence { command: expected.len() as u64 + 1, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::Exact { facts },
            device_offer: 0,
            specialization: "native copy address proof",
        };
        expected.push(input.clone());
        input
    };

    // The native mixed-radix layout admits exactly positive multiples of
    // four. Sweep every remainder on both sides of zero.
    for coefficient in -8..=8 {
        let (class, accepted) = if coefficient <= 0 {
            ("nonpositive", false)
        } else if coefficient & 3 != 0 {
            ("unaligned", false)
        } else {
            ("dword", true)
        };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
            "dispatch.proof.copy.store_coefficient", "each varying lane axis", class, "proved affine lane coefficient",
        ));
        assert_eq!(store_coefficient_with(coefficient, &mut evaluation), accepted);
    }

    // Table 35. A native store writes one to four dwords. Once the
    // descriptor base is admitted, the first store ends at offset + width.
    for width in [4, 8, 12, 16] {
        for (offset, slack) in [0, u64::from(u32::MAX) - 16].into_iter().flat_map(|offset| {
            [-1, 0, 1].into_iter().map(move |slack| (offset, slack))
        }) {
            let extent = (offset + width).checked_add_signed(slack).unwrap();
            let class = if slack < 0 { "outside" } else { "fits" };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                "dispatch.proof.copy.store_descriptor_extent", "store starts within its address space",
                class, "checked base, dword width and descriptor extent",
            ));
            assert_eq!(first_store_in_extent_with(offset, width, extent, &mut evaluation), slack >= 0);
        }
    }

    // Slot zero contains the store at the lowest address. The other
    // three slots can be owned or missing. Assignment has already ruled
    // out overlap and writes outside the tile.
    for mask in (1..16u32).step_by(2) {
        let owner: [Option<(usize, usize)>; 4] = std::array::from_fn(|slot| {
            (mask & (1 << slot) != 0).then_some((0, slot))
        });
        let full = mask == 15;
        let class = if full { "full" } else { "hole" };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
            "dispatch.proof.copy.store_tile_complete", "each store dword assigned to a slot",
            class, "ownership of assigned tile dwords",
        ));
        let actual = store_tile_completion_with(owner.iter().all(Option::is_some), &mut evaluation);
        assert_eq!(actual, if full { Ok(()) } else { Err(why::STORES_GAP) });
    }
    (batch, expected)
}

/// This builds a specimen of the normal CopyShape input. Individually replacing
/// an operand probes a dispatch predicate even where prove() would reject the
/// original instruction first. Program forms themselves go through the decoder.
struct Specimen {
    b: Build,
    stores: Vec<StoreRec>,
    guards: Vec<Id>,
    tid: Id,
    zero: Id,
    offset: Id,
    src_base: Id,
    dst_base: Id,
    src_addr: Id,
}

impl Specimen {
    fn new() -> Self {
        let mut b = Build::new();
        let zero = b.konst(0);
        let four = b.konst(4);
        let tid = b.mk(Nd::Tid(0));
        let offset = b.mk(Nd::Mul64(tid, four));
        let src_base = b.mk(Nd::VBase(0));
        let dst_base = b.mk(Nd::VBase(4));
        let src_addr = b.mk(Nd::Add64(src_base, offset));
        let dst_addr = b.mk(Nd::Add64(dst_base, offset));
        let src_req = b.req(Req::Buf { vs: 0, off: offset, inner: zero, dwords: 1, idx: true, typed: false });
        let load = b.mk(Nd::Ld(src_addr, src_req));
        let guard = b.mk(Nd::Cmp(CmpOp::Lt, tid, four));
        let store = StoreRec {
            addr: dst_addr,
            req: Req::Buf { vs: 4, off: offset, inner: zero, dwords: 1, idx: true, typed: false },
            data: vec![load],
        };
        Self { b, stores: vec![store], guards: vec![guard], tid, zero, offset, src_base, dst_base, src_addr }
    }

    fn shape(self) -> CopyShape {
        CopyShape { nodes: self.b.nodes.into(), dep: self.b.dep.into(), reqs: self.b.reqs.into(),
            guards: self.guards, stores: self.stores }
    }

    fn source(&mut self, addr: Id, request: Req) {
        let req = self.b.req(request);
        self.stores[0].data[0] = self.b.mk(Nd::Ld(addr, req));
    }

    fn bounded_load(&mut self, vs: u16, off: Id, inner: Id, typed: bool) {
        self.source(self.src_addr, Req::Buf { vs, off, inner, dwords: 1, idx: true, typed });
    }
}

fn raw_vs(base: u64, stride: u32, bytes: u32) -> [u32; 4] {
    // AMD RDNA2 ISA Table 33 and Table 35: OOB_SELECT=3 counts raw bytes.
    [base as u32, (base >> 32) as u32 | stride << 16, bytes, 3 << 28]
}

fn user() -> [u32; 8] {
    let [s0, s1, s2, s3] = raw_vs(SRC, 4, 16);
    let [d0, d1, d2, d3] = raw_vs(DST, 4, 16);
    [s0, s1, s2, s3, d0, d1, d2, d3]
}

fn unread(_: u64) -> Result<u32, &'static str> {
    Err("copy_fixture_has_no_word")
}

fn run(
    scope: &mut Scope, specimen: Specimen, groups: [u32; 3], local: [u32; 3], user: &[u32],
    word: &dyn Fn(u64) -> Result<u32, &'static str>, expected: Result<(), &'static str>,
) {
    let shape = specimen.shape();
    let native = dispatch_copy(&shape, user, RSRC2, groups, local, true, word);
    let mut trace = Trace::<true>::new(Some(scope), AT);
    let observed = dispatch_copy_with(&shape, user, RSRC2, groups, local, true, word, &mut trace);
    assert_eq!(native.as_ref().map(|_| ()).map_err(|e| *e), expected);
    assert_eq!(observed.as_ref().map(|_| ()).map_err(|e| *e), expected);
    if let (Ok(native), Ok(observed)) = (native, observed) {
        assert_eq!((native.src, native.dst), (observed.src, observed.dst));
        for offset in [0, native.dst.len - 4] {
            let addr = native.dst.base + offset;
            assert_eq!(native.source_of(addr), observed.source_of(addr));
        }
    }

    let known = user.iter().copied().map(Some).collect::<Vec<_>>();
    trace.copy_proof(&shape, &known, RSRC2, groups, local, true, word);
}

fn dispatch_operands(record: &mut impl FnMut(&Scope)) {
    use why::*;
    let mut scope = Scope::default();
    let words = user();
    run(&mut scope, Specimen::new(), GROUPS, LOCAL, &words, &unread, Ok(()));

    // Each zero/nonzero combination of the three independent group axes.
    for mask in 1..8 {
        let groups = core::array::from_fn(|axis| u32::from(mask & (1 << axis) == 0));
        run(&mut scope, Specimen::new(), groups, LOCAL, &words, &unread, Err(EMPTY));
    }

    let mut empty = Specimen::new();
    empty.stores.clear();
    run(&mut scope, empty, GROUPS, LOCAL, &words, &unread, Err(STORE_LAYOUT));

    for (addr, failure) in [(UNK, EXPANSION), (1, WRAP), (2, STORE_LAYOUT), (3, STORE_LAYOUT)] {
        let mut s = Specimen::new();
        s.stores[0].addr = match addr {
            UNK => UNK,
            1 => {
                let max = s.b.konst(u64::MAX);
                s.b.mk(Nd::Mul64(s.tid, max))
            }
            2 => {
                let two = s.b.konst(2);
                s.b.mk(Nd::Mod(s.tid, two))
            }
            _ => s.b.konst(DST), // zero coefficient on the varying axis
        };
        run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(failure));
    }

    // The second store has a different term rather than a different base.
    let mut s = Specimen::new();
    let eight = s.b.konst(8);
    let mut second = s.stores[0].clone();
    second.addr = s.b.mk(Nd::Mul64(s.tid, eight));
    s.stores.push(second);
    run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(STORES_DIFFER));

    let mut s = Specimen::new();
    let y = s.b.mk(Nd::Tid(1));
    let twelve = s.b.konst(12);
    let y_bytes = s.b.mk(Nd::Mul64(y, twelve));
    s.stores[0].addr = s.b.mk(Nd::Add64(s.offset, y_bytes));
    // Three thread ID components are not necessary for this two-axis case.
    let shape = s.shape();
    let mut trace = Trace::<true>::new(Some(&mut scope), AT);
    let rsrc2 = RSRC2 | 1 << 11;
    for trace_enabled in [false, true] {
        let native = if trace_enabled {
            dispatch_copy_with(&shape, &words, rsrc2, GROUPS, [2, 2, 1], true, &unread, &mut trace)
        } else {
            dispatch_copy(&shape, &words, rsrc2, GROUPS, [2, 2, 1], true, &unread)
        };
        assert_eq!(native.unwrap_err(), STORE_LAYOUT);
    }

    // The first varying axis's step fits its endpoint, but not step*extent.
    let mut s = Specimen::new();
    let coeff = s.b.konst(1 << 63);
    s.stores[0].addr = s.b.mk(Nd::Mul64(s.tid, coeff));
    run(&mut scope, s, GROUPS, [2, 1, 1], &words, &unread, Err(WRAP));

    // A repeated dword, a misaligned dword, and one past the tile.
    for displacement in [0, 1, 4] {
        let mut s = Specimen::new();
        let disp = s.b.konst(displacement);
        let mut second = s.stores[0].clone();
        second.addr = s.b.mk(Nd::Add64(second.addr, disp));
        s.stores.push(second);
        run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(STORES_GAP));
    }

    // A native launch can reach the forwarding cap without issuing a GPU
    // dispatch. System SGPR 8 is workgroup X, and local size is 1024.
    for (groups, expected) in [(16_384, Ok(())), (16_385, Err(TOO_LARGE))] {
        let mut s = Specimen::new();
        let gid = s.b.mk(Nd::Sys(8));
        let width = s.b.konst(1024);
        let group_lane = s.b.mk(Nd::Mul64(gid, width));
        let rank = s.b.mk(Nd::Add64(group_lane, s.tid));
        let four = s.b.konst(4);
        let bytes = s.b.mk(Nd::Mul64(rank, four));
        s.stores[0].addr = s.b.mk(Nd::Add64(s.dst_base, bytes));
        s.stores[0].req = Req::None;
        s.guards.clear();
        s.source(s.src_base, Req::None);
        run(&mut scope, s, [groups, 1, 1], [1024, 1, 1], &words, &unread, expected);
    }

    for (base, result) in [(DST - 16, Ok(())), (DST - 4, Err(OVERLAP)), (DST, Err(OVERLAP)),
        (DST + 4, Err(OVERLAP)), (DST + 16, Ok(()))] {
        let mut words = words;
        words[..4].copy_from_slice(&raw_vs(base, 4, 16));
        run(&mut scope, Specimen::new(), GROUPS, LOCAL, &words, &unread, result);
    }

    // All four unsigned prefix comparison routes.
    for (op, flip, bound) in [(CmpOp::Lt, false, 4), (CmpOp::Le, false, 3),
        (CmpOp::Gt, true, 4), (CmpOp::Ge, true, 3)] {
        let mut s = Specimen::new();
        let bound = s.b.konst(bound);
        let (a, b) = if flip { (bound, s.tid) } else { (s.tid, bound) };
        s.guards[0] = s.b.mk(Nd::Cmp(op, a, b));
        run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Ok(()));
    }
    for (form, reason) in [(0, GUARD_RANK), (1, THREAD_ID), (2, GUARD_RANK), (3, NOT_UNIFORM), (4, WRAP), (5, EMPTY)] {
        let mut s = Specimen::new();
        let limit = s.b.konst(4);
        s.guards[0] = match form {
            0 => s.zero,
            1 => {
                let y = s.b.mk(Nd::Tid(1));
                s.b.mk(Nd::Cmp(CmpOp::Lt, y, limit))
            }
            2 => s.b.mk(Nd::Cmp(CmpOp::Lt, s.offset, limit)),
            3 => s.b.mk(Nd::Cmp(CmpOp::Lt, s.tid, s.tid)),
            4 => {
                let max = s.b.konst(u64::MAX);
                s.b.mk(Nd::Cmp(CmpOp::Le, s.tid, max))
            }
            _ => s.b.mk(Nd::Cmp(CmpOp::Lt, s.tid, s.zero)),
        };
        run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(reason));
    }

    for present in [false, true] {
        let mut s = Specimen::new();
        let req = s.b.req(Req::None);
        let addr = s.b.konst(0x4000);
        let read = s.b.mk(Nd::Rd(addr, req));
        s.guards[0] = s.b.mk(Nd::Cmp(CmpOp::Lt, s.tid, read));
        let word = |at| {
            assert_eq!(at, 0x4000);
            if present { Ok(4) } else { Err("version_absent") }
        };
        run(&mut scope, s, GROUPS, LOCAL, &words, &word,
            if present { Ok(()) } else { Err(CONSTANT_UNREAD) });
    }
    record(&scope);
}

fn dispatch_invariants(record: &mut impl FnMut(&Scope)) {
    let mut scope = Scope::default();
    let mut trace = Trace::<true>::new(Some(&mut scope), AT);
    // These malformed values cannot pass the preceding tiling and interval
    // checks. The exact native predicates still discriminate the two cases.
    assert_eq!(store_tiles_complete(&[Some((0, 0)), None], &mut trace), Err(why::STORES_GAP));
    assert_eq!(source_slot(None, 0, &mut trace), Err(why::STORES_GAP));
    for part in 0..2 {
        assert_eq!(source_endpoint(u128::from(u64::MAX), 0, part, &mut trace), Ok(u64::MAX));
        assert_eq!(source_endpoint(u128::from(u64::MAX) + 1, 0, part, &mut trace), Err(why::WRAP));
    }
    for (start, end, expected) in [(3, 4, Ok(())), (3, 3, Err(why::EMPTY)), (4, 3, Err(why::EMPTY))] {
        assert_eq!(source_nonempty(start, end, &mut trace), expected);
    }
    record(&scope);
}

fn source_domains(record: &mut impl FnMut(&Scope)) {
    use why::*;
    let mut scope = Scope::default();
    let words = user();

    let mut s = Specimen::new();
    let constant_dst = s.b.konst(DST);
    s.stores[0].addr = s.b.mk(Nd::Add64(constant_dst, s.offset));
    run(&mut scope, s, GROUPS, LOCAL, &words[..4], &unread, Err(USER_SHORT));

    let mut s = Specimen::new();
    let base = s.b.konst(DST - 4);
    s.stores[0].addr = s.b.mk(Nd::Add64(base, s.offset));
    run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(STORE_RANGE));

    let mut s = Specimen::new();
    s.stores[0].data[0] = s.zero;
    run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(EXPANSION));

    let mut s = Specimen::new();
    s.source(UNK, Req::None);
    run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(EXPANSION));

    let mut s = Specimen::new();
    let max = s.b.konst(u64::MAX);
    let addr = s.b.mk(Nd::Mul64(s.tid, max));
    s.source(addr, Req::None);
    run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(WRAP));

    let mut s = Specimen::new();
    s.bounded_load(8, s.offset, s.zero, false);
    run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(USER_SHORT));

    for inner in [false, true] {
        let mut s = Specimen::new();
        let (off, inner) = if inner { (s.offset, UNK) } else { (UNK, s.zero) };
        s.bounded_load(0, off, inner, false);
        run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(EXPANSION));
    }
    for offset in [false, true] {
        let mut s = Specimen::new();
        let max = s.b.konst(u64::MAX);
        let wrap = s.b.mk(Nd::Mul64(s.tid, max));
        let (off, inner) = if offset { (wrap, s.zero) } else { (s.offset, wrap) };
        s.bounded_load(0, off, inner, false);
        run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(WRAP));
    }

    for (source, reason) in [(true, SOURCE_RANGE), (false, STORE_RANGE)] {
        let mut s = Specimen::new();
        let byte = s.b.konst(1);
        if source {
            s.bounded_load(0, s.offset, byte, false);
        } else if let Req::Buf { ref mut inner, .. } = s.stores[0].req {
            *inner = byte;
        }
        run(&mut scope, s, GROUPS, LOCAL, &words, &unread, Err(reason));
    }

    // Address flags (two encoded swizzle bits and one ADD_TID bit) and the
    // byte boundary with exactly one dword of destination or four source dwords.
    for vs in [0, 4] {
        for flags in 0..8 {
            let mut words = words;
            words[vs + 1] |= (flags & 3) << 30;
            words[vs + 3] |= (flags >> 2) << 23;
            // (Flag bit 0 is CACHE_SWIZZLE, word 1 bit 30: inert, ISA Table 37 "swizzle texture cache TC L0 cache banks"; covdesc2v2, COVDESC-0034.)
            run(&mut scope, Specimen::new(), GROUPS, LOCAL, &words, &unread,
                if flags & !1 == 0 { Ok(()) } else { Err(ADDRESSING) });
        }
    }
    for (records, expected) in [(3, Err(EMPTY)), (4, Ok(())), (16, Ok(()))] {
        let mut words = words;
        words[6] = records;
        run(&mut scope, Specimen::new(), GROUPS, LOCAL, &words, &unread, expected);
    }
    for (records, expected) in [(15, Err(SOURCE_RANGE)), (16, Ok(())), (17, Ok(()))] {
        let mut words = words;
        words[2] = records;
        run(&mut scope, Specimen::new(), GROUPS, LOCAL, &words, &unread, expected);
    }

    // All ISA Table 35 OOB_SELECT values, including the empty-record case.
    for mode in 0..4 {
        for count in [0, 4, 16] {
            let mut s = Specimen::new();
            s.source(s.src_base, Req::SBuf { vs: 0, off: 0, dwords: 1 });
            let mut words = words;
            words[2] = count;
            words[3] = mode << 28;
            let expected = if count == 0 || matches!(mode, 1 | 2) { Err(CONSTANT_BUFFER) } else { Ok(()) };
            run(&mut scope, s, GROUPS, LOCAL, &words, &unread, expected);
        }
    }
    record(&scope);
}

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame) enum DescriptorOutcome {
    Pass,
    Refused(&'static str),
    OutOfExtent,
    UncheckedStride,
}

type Require<'a> = dyn FnMut(&Scope, Check, u8, DescriptorOutcome, &dyn Debug) + 'a;

pub(in crate::gpu::native_frame) fn descriptor_variants(mut require: impl FnMut(&Scope, Check, u8, DescriptorOutcome, &dyn Debug)) {
    for width in 1..=4 {
        format_and_swizzle_variants(width, &mut require);
        vector_extent_and_stride_variants(width, &mut require);
        descriptor_prerequisites(width, &mut require);
    }
    scalar_size_variants(&mut require);
}

// Table 37 gives the 7-bit format, four 3-bit selects, 14-bit byte stride,
// and two OOB bits. Table 47 supplies the encoding of 32-bit UINT/SINT at
// each arity. Keep these expectations independent of rdna::format::gfx10.
const UINT_FORMAT: [u32; 4] = [20, 62, 72, 75];
const IDENTITY: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;
const MAX_STRIDE: u32 = (1 << 14) - 1;

fn vector_words(width: u8) -> [u32; 8] {
    let stride = 4 * u32::from(width);
    let format = UINT_FORMAT[usize::from(width - 1)];
    let descriptor = |base: u64| [base as u32, stride << 16, 4, 1 << 24 | format << 12 | IDENTITY];
    let [s0, s1, s2, s3] = descriptor(SRC);
    let [d0, d1, d2, d3] = descriptor(DST);
    [s0, s1, s2, s3, d0, d1, d2, d3]
}

// Table 31: MUBUF FORMAT_* reads FORMAT and DST_SEL from the resource.
// Dword forms derive the format and use identity selects. MTBUF takes the
// format from the instruction and is outside this descriptor rule.
fn vector_shape(width: u8, formatted: bool, indexed: bool, offsets: [u32; 2]) -> CopyShape {
    vector_program(width, formatted, indexed, offsets, &[], 0)
}

fn vector_program(width: u8, formatted: bool, indexed: bool, offsets: [u32; 2], prefix: &[u32], index: u32) -> CopyShape {
    use super::tests::{insts, mubuf, prog, sopp};
    let form = if formatted {
        ["format_x", "format_xy", "format_xyz", "format_xyzw"]
    } else {
        ["dword", "dwordx2", "dwordx3", "dwordx4"]
    }[usize::from(width - 1)];
    let load = mubuf(&format!("buffer_load_{form}"), 4, 0, 0, indexed, false, offsets[0]);
    let store = mubuf(&format!("buffer_store_{form}"), 4, index, 4, indexed, false, offsets[1]);
    let wait = sopp("s_waitcnt", 0);
    let end = sopp("s_endpgm", 0);
    prove(&insts(&prog(&[prefix, &load, &[wait], &store, &[end]])), 8).unwrap()
}

fn variant_dispatch(
    shape: &CopyShape, words: &[u32], local: [u32; 3], expected: Result<(), &'static str>, case: &dyn Debug,
) -> Scope {
    variant_launch(shape, words, RSRC2, GROUPS, local, expected, case)
}

fn variant_launch(
    shape: &CopyShape, words: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3],
    expected: Result<(), &'static str>, case: &dyn Debug,
) -> Scope {
    let mut scope = Scope::default();
    scope.native_seal_capture = Some(0);
    let mut trace = Trace::<true>::new(Some(&mut scope), AT);
    let strict = dispatch_copy_with(shape, words, rsrc2, groups, local, true, &unread,
        &mut trace.native_decision_trace().unwrap());
    let known = words.iter().copied().map(Some).collect::<Vec<_>>();
    let replay = dispatch_copy_known(shape, &known, rsrc2, groups, local, true, &unread, &mut trace);
    assert_eq!(strict.as_ref().map(|_| ()).map_err(|e| *e), expected, "strict {case:?}");
    assert_eq!(replay.as_ref().map(|_| ()).map_err(|e| *e), expected, "replay {case:?}");
    if let (Ok(strict), Ok(replay)) = (strict, replay) {
        assert_eq!((strict.src, strict.dst), (replay.src, replay.dst), "ranges {case:?}");
        for offset in (0..strict.dst.len).step_by(4) {
            let addr = strict.dst.base + offset;
            assert_eq!(strict.source_of(addr), replay.source_of(addr), "mapping {case:?} offset {offset}");
        }
    }
    scope
}

fn flag_variant(require: &mut Require<'_>, shape: &CopyShape, words: &[u32], slot: usize,
    expected: Result<(), &'static str>, case: &dyn Debug,
) {
    // One lane isolates the descriptor-flag gate. A bad indexed store stride
    // can otherwise fail the earlier dense store layout before reaching it.
    let scope = variant_dispatch(shape, words, [1; 3], expected, case);
    let check = if slot == 0 { Check::CopySourceDescFlags } else { Check::CopyStoreDescFlags };
    require(&scope, check, 0, expected.map_or_else(DescriptorOutcome::Refused, |()| DescriptorOutcome::Pass), case);
}

fn format_and_swizzle_variants(width: u8, require: &mut Require<'_>) {
    let typed = vector_shape(width, true, true, [0; 2]);
    let raw = vector_shape(width, false, true, [0; 2]);
    let baseline = vector_words(width);
    let identity_format = UINT_FORMAT[usize::from(width - 1)];
    for slot in [0, 4] {
        for format in 0..128 {
            let mut words = baseline;
            words[slot + 3] = (words[slot + 3] & !(127 << 12)) | format << 12;
            let expected = if format == identity_format || format == identity_format + 1 { Ok(()) } else { Err(why::FORMAT) };
            flag_variant(require, &typed, &words, slot, expected, &("FORMAT", width, slot, format));
        }
        for channel in 0..4 {
            for select in 0..8 {
                let mut words = baseline;
                let shift = 3 * channel;
                words[slot + 3] = (words[slot + 3] & !(7 << shift)) | select << shift;
                let expected = if channel < u32::from(width) && select != 4 + channel { Err(why::SWIZZLE) } else { Ok(()) };
                flag_variant(require, &typed, &words, slot, expected, &("DST_SEL", width, slot, channel, select));
            }
        }
        for stride in 0..=MAX_STRIDE {
            let mut words = baseline;
            words[slot + 1] = stride << 16;
            let expected = if stride == 4 * u32::from(width) { Ok(()) } else { Err(why::STRIDE) };
            flag_variant(require, &typed, &words, slot, expected, &("typed STRIDE", width, slot, stride));
        }
        // Separate the address-flags short circuit from component swizzles.
        for flags in 0..8 {
            let mut words = baseline;
            words[slot + 1] |= (flags & 3) << 30;
            words[slot + 3] |= (flags >> 2) << 23;
            let expected = if flags & !1 == 0 { Ok(()) } else { Err(why::ADDRESSING) };
            flag_variant(require, &typed, &words, slot, expected, &("address flags", width, slot, flags));
        }

        // Raw dwords derive their format and select from the opcode. Use two
        // valid buffer format encodings with different widths and number kinds.
        let control = dispatch_copy(&raw, &baseline, RSRC2, GROUPS, LOCAL, true, &unread).unwrap();
        for (format, selects) in [(5, 0), (22, 0xfff)] {
            let mut words = baseline;
            words[slot + 3] = 1 << 24 | format << 12 | selects;
            flag_variant(require, &raw, &words, slot, Ok(()), &("raw invariant", width, slot, format, selects));
            let copy = dispatch_copy(&raw, &words, RSRC2, GROUPS, LOCAL, true, &unread).unwrap();
            assert_eq!((copy.src, copy.dst), (control.src, control.dst));
            for offset in (0..copy.dst.len).step_by(4) {
                let addr = copy.dst.base + offset;
                assert_eq!(copy.source_of(addr), control.source_of(addr));
            }
        }
    }
}

fn vector_extent_and_stride_variants(width: u8, require: &mut Require<'_>) {
    use Check::*;
    use DescriptorOutcome::*;
    let bytes = 4 * u32::from(width);
    let typed = vector_shape(width, true, true, [0; 2]);
    for mode in 0..4 {
        let mut words = vector_words(width);
        for slot in [0, 4] {
            words[slot + 3] |= mode << 28;
            words[slot + 2] = if mode <= 1 { 4 } else { 4 * bytes };
        }
        let case = ("vector extent", width, mode, "fits");
        let scope = variant_dispatch(&typed, &words, LOCAL, Ok(()), &case);
        require(&scope, CopyStoreExtent, 0, Pass, &case);
        require(&scope, CopySourceExtent, 1, Pass, &case);
        require(&scope, CopyElements, 0, Pass, &case);

        let mut short_source = words;
        short_source[2] -= 1;
        let case = ("vector extent", width, mode, "short source");
        let scope = variant_dispatch(&typed, &short_source, LOCAL, Err(why::SOURCE_RANGE), &case);
        require(&scope, CopySourceExtent, 1, Refused(why::SOURCE_RANGE), &case);

        words[6] = if mode <= 1 { 0 } else { bytes - 1 };
        let case = ("vector extent", width, mode, "first store dropped");
        let scope = variant_dispatch(&typed, &words, LOCAL, Err(why::EMPTY), &case);
        require(&scope, CopyStoreExtent, 0, OutOfExtent, &case);
        require(&scope, CopyElements, 0, Refused(why::EMPTY), &case);

        // Table 35 and the existing proof's indexed-access guard. An offset
        // that fits the whole buffer can still cross the end of one record.
        for indexed in [false, true] {
            for formatted in [false, true] {
                for (slot, check, part, reason) in [(0, CopySourceStride, 0, why::SOURCE_RANGE), (4, CopyStoreStride, 2, why::STORE_RANGE)] {
                    for offset in [0, 4] {
                        let offsets = if slot == 0 { [offset, 0] } else { [0, offset] };
                        let shape = vector_shape(width, formatted, indexed, offsets);
                        let raw_strides = [0, 1, bytes - 1, bytes, bytes + 3, bytes + 4, bytes + 5, MAX_STRIDE];
                        let strides = if formatted { &[bytes][..] } else { &raw_strides };
                        for &stride in strides {
                            let mut words = vector_words(width);
                            words[slot + 1] = stride << 16;
                            words[slot + 2] = 4 * bytes;
                            words[slot + 3] |= mode << 28;
                            let checked = stride != 0 && (indexed || mode == 0);
                            let (expected, outcome, part) = if !checked {
                                (Ok(()), UncheckedStride, 0)
                            } else if offset + bytes > stride {
                                (Err(reason), Refused(reason), part)
                            } else {
                                (Ok(()), Pass, part)
                            };
                            // A structured extent with stride 1 needs enough
                            // records to let the record test decide the case.
                            let case = ("record stride", width, mode, indexed, formatted, slot, offset, stride);
                            let scope = variant_dispatch(&shape, &words, [1; 3], expected, &case);
                            require(&scope, check, part, outcome, &case);
                        }
                    }
                }
            }
        }
    }
}

fn descriptor_prerequisites(width: u8, require: &mut Require<'_>) {
    use Check::*;
    use DescriptorOutcome::*;
    let typed = vector_shape(width, true, true, [0; 2]);
    let words = vector_words(width);
    let case = ("formatted descriptor prerequisites", width);
    let scope = variant_dispatch(&typed, &words, LOCAL, Ok(()), &case);
    for check in [CopyStoreDesc, CopyStoreBase, CopySourceDesc] {
        require(&scope, check, 0, Pass, &case);
    }

    // Keep address formation valid while invalidating the later prerequisite.
    // These are proof operands, so the refusal is checked at the actual gate.
    for check in [CopyStoreDesc, CopyStoreBase, CopySourceDesc, CopySourceBufferOffset] {
        let mut shape = typed.clone();
        let first = shape.stores[0].data[0];
        let Nd::Ld(_, req) = shape.nodes[first as usize] else { unreachable!() };
        let mut nodes = shape.nodes.to_vec();
        let mut reqs = shape.reqs.to_vec();
        let reason = match check {
            CopyStoreDesc => {
                let Req::Buf { vs, .. } = &mut shape.stores[0].req else { unreachable!() };
                *vs = 8;
                why::USER_SHORT
            }
            CopyStoreBase => {
                nodes[shape.stores[0].addr as usize] = Nd::Const(DST - 4);
                let mut deps = shape.dep.to_vec();
                deps[shape.stores[0].addr as usize] = false;
                shape.dep = deps.into();
                why::STORE_RANGE
            }
            CopySourceDesc => {
                let Req::Buf { vs, .. } = &mut reqs[req as usize] else { unreachable!() };
                *vs = 8;
                why::USER_SHORT
            }
            CopySourceBufferOffset => {
                let Req::Buf { off, .. } = &mut reqs[req as usize] else { unreachable!() };
                *off = UNK;
                why::EXPANSION
            }
            _ => unreachable!(),
        };
        // The record width and its controls remain the same as the passing case.
        shape.nodes = nodes.into();
        shape.reqs = reqs.into();
        let case = (case, check);
        let scope = variant_dispatch(&shape, &words, [1; 3], Err(reason), &case);
        if check != CopySourceBufferOffset {
            require(&scope, check, 0, Refused(reason), &case);
        }
    }
}

fn scalar_size_variants(require: &mut Require<'_>) {
    use DescriptorOutcome::*;
    for mode in 0..4 {
        for stride in [0, 4, 9, MAX_STRIDE] {
            for records in [0, 1, 3, 4, 16] {
                let mut specimen = Specimen::new();
                specimen.source(specimen.src_base, Req::SBuf { vs: 0, off: 0, dwords: 1 });
                let mut words = user();
                words[..4].copy_from_slice(&[SRC as u32, stride << 16, records, 1 << 24 | mode << 28]);
                let unbounded = records != 0 && matches!(mode, 1 | 2);
                let bytes = if mode == 0 && stride != 0 { records * stride } else { records };
                let expected = if unbounded || bytes < 4 { Err(why::CONSTANT_BUFFER) } else { Ok(()) };
                let case = ("scalar extent", mode, stride, records);
                let scope = variant_dispatch(&specimen.shape(), &words, LOCAL, expected, &case);
                let size = if unbounded { Refused(why::CONSTANT_BUFFER) } else { Pass };
                require(&scope, Check::CopySourceBufferSize, 0, size, &case);
                if !unbounded {
                    let extent = if bytes < 4 { Refused(why::CONSTANT_BUFFER) } else { Pass };
                    require(&scope, Check::CopySourceExtent, 0, extent, &case);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(in crate::gpu::native_frame) enum StrideClass {
    Zero,
    ShortAligned,
    ShortUnaligned,
    Equal,
    LongAligned,
    LongUnaligned,
}

impl StrideClass {
    pub(in crate::gpu::native_frame) const ALL: [Self; 6] = [
        Self::Zero, Self::ShortAligned, Self::ShortUnaligned,
        Self::Equal, Self::LongAligned, Self::LongUnaligned,
    ];

    pub(in crate::gpu::native_frame) fn of(stride: u32, dwords: u8) -> Self {
        let bytes = 4 * u32::from(dwords);
        match (stride, stride.cmp(&bytes), stride % 4 == 0) {
            (0, _, _) => Self::Zero,
            (_, std::cmp::Ordering::Equal, _) => Self::Equal,
            (_, std::cmp::Ordering::Less, true) => Self::ShortAligned,
            (_, std::cmp::Ordering::Less, false) => Self::ShortUnaligned,
            (_, std::cmp::Ordering::Greater, true) => Self::LongAligned,
            (_, std::cmp::Ordering::Greater, false) => Self::LongUnaligned,
        }
    }
}

type IndexedWitness<'a> = dyn FnMut(&Scope, u32, u8, u32, &'static str) + 'a;

pub(in crate::gpu::native_frame) fn indexed_store_variants(mut record: impl FnMut(&Scope, u32, u8, u32, &'static str)) {
    for wave in [32, 64] {
        for width in 1..=4 {
            direct_indexed_stores(wave, width, &mut record);
            let bytes = 4 * u32::from(width);
            for stride in [0, 4, bytes - 1, bytes, bytes + 4, bytes + 1] {
                indexed_store_prerequisites(wave, width, stride, &mut record);
            }
            for stride in [0, bytes, wave * bytes, wave * bytes + 1] {
                bounded_indexed_stores(wave, width, stride, &mut record);
            }
        }
        for stride in [0, 4, 7, 8, 12, 9] {
            indexed_store_digits(wave, stride, &mut record);
        }
        for stride in [0, 4, wave * 4, 6] {
            indexed_store_limit(wave, stride, &mut record);
        }
        indexed_store_maximum_step(wave, &mut record);
        missing_indexed_store_words(wave);
    }
}

fn indexed_words(width: u8, wave: u32, stride: u32) -> [u32; 8] {
    let mut words = vector_words(width);
    words[5] = stride << 16;
    words[2] = wave * 4 * u32::from(width);
    words[6] = words[2];
    words[3] |= 3 << 28;
    words[7] |= 3 << 28;
    words
}

fn branch(scope: &Scope, check: Check, part: u8, route: &'static str, taken: bool, reason: Option<&'static str>) -> bool {
    scope.native_copy_visits(check).any(|sample| sample.part == part
        && sample.outcome == (Outcome::Selector { route, taken }) && sample.reason == reason)
}

fn direct_indexed_stores(wave: u32, width: u8, record: &mut IndexedWitness<'_>) {
    use Check::*;
    let bytes = 4 * u32::from(width);
    let indexed = vector_shape(width, false, true, [0; 2]);
    let mut classes = [0; StrideClass::ALL.len()];

    // ISA §2.1: a full wave has 32 or 64 workitems. Tables 32 and 37:
    // IDXEN uses X and STRIDE is exactly 14 bits. Every encoded stride
    // is zero, equal to the payload, below it, or above it. The latter
    // two cases each split into dword-aligned and unaligned strides.
    for stride in 0..=MAX_STRIDE {
        use StrideClass::*;
        let class = StrideClass::of(stride, width);
        classes[class as usize] += 1;
        let aligned = matches!(class, ShortAligned | Equal | LongAligned);
        let expected = match class {
            Zero | ShortUnaligned | LongUnaligned => Err(why::STORE_LAYOUT),
            ShortAligned | LongAligned => Err(why::STORES_GAP),
            Equal => Ok(()),
        };
        let words = indexed_words(width, wave, stride);
        let case = ("direct indexed store", wave, width, stride);
        let scope = variant_dispatch(&indexed, &words, [wave, 1, 1], expected, &case);
        assert!(branch(&scope, CopyStoreCoeff, 0, "store_dword_coefficient", aligned,
            (!aligned).then_some(why::STORE_LAYOUT)), "{case:?}");
        if aligned {
            assert!(branch(&scope, CopyStoreStep, 1, "store_step_extent_fits", true, None), "{case:?}");
            assert!(branch(&scope, CopyStoreTile, 0, "store_tile_slot_available", true, None), "{case:?}");
            if class == ShortAligned {
                assert!(branch(&scope, CopyStoreTile, 0, "store_tile_slot_available", false, Some(why::STORES_GAP)), "{case:?}");
            } else {
                assert!(branch(&scope, CopyStoreHoles, 0, "store_tile_complete", class == Equal,
                    (class != Equal).then_some(why::STORES_GAP)), "{case:?}");
            }
        }
        if [0, 4, bytes - 1, bytes, bytes + 4, bytes + 1, MAX_STRIDE].contains(&stride) {
            record(&scope, wave, width, stride, "direct IDXEN sweep");
        }
    }
    // Exact cardinalities follow from counting multiples of four on
    // either side of the dword-sized payload.
    let short_aligned = u32::from(width) - 1;
    let long_aligned = MAX_STRIDE / 4 - u32::from(width);
    assert_eq!(classes, [1, short_aligned, bytes - 1 - short_aligned, 1,
        long_aligned, MAX_STRIDE - bytes - long_aligned]);
}

// Keep the decoder's V# base + index * stride + inner expression for
// composite variants. Both operands are passed through the native proof.
fn indexed_store(b: &mut Build, vs: u16, index: Id, inner: Id, typed: bool, data: Vec<Id>) -> StoreRec {
    let stride = b.mk(Nd::VStride(vs));
    let product = b.mk(Nd::Mul64(index, stride));
    let off = b.mk(Nd::Add64(product, inner));
    let base = b.mk(Nd::VBase(vs));
    let addr = b.mk(Nd::Add64(base, off));
    let dwords = data.len() as u8;
    StoreRec { addr, req: Req::Buf { vs, off, inner, dwords, idx: true, typed }, data }
}

fn indexed_specimen(width: u8) -> Specimen {
    let mut fixture = Specimen::new();
    fixture.guards.clear();
    let bytes = fixture.b.konst(4 * u64::from(width));
    fixture.offset = fixture.b.mk(Nd::Bin(Op::Mul, fixture.tid, bytes));
    let source = fixture.b.mk(Nd::Add64(fixture.src_base, fixture.offset));
    let req = fixture.b.req(Req::None);
    let data = (0..width).map(|i| {
        let offset = fixture.b.konst(4 * u64::from(i));
        let addr = fixture.b.mk(Nd::Add64(source, offset));
        fixture.b.mk(Nd::Ld(addr, req))
    }).collect();
    fixture.stores[0] = indexed_store(&mut fixture.b, 4, fixture.zero, fixture.offset, false, data);
    fixture
}

fn indexed_store_prerequisites(wave: u32, width: u8, stride: u32, record: &mut IndexedWitness<'_>) {
    use super::tests::vop3;
    let words = indexed_words(width, wave, stride);
    let class = StrideClass::of(stride, width);
    let local = [wave, 1, 1];
    let mut probe = |shape: &CopyShape, words: &[u32], expected, label| {
        let scope = variant_dispatch(shape, words, local, expected, &(wave, width, stride, label));
        record(&scope, wave, width, stride, label);
    };

    let disabled_y = vector_program(width, false, true, [0; 2], &[], 1);
    probe(&disabled_y, &words, Err(why::THREAD_ID), "index uses disabled Y");
    let mask = vop3("v_and_b32", 1, 256, 129, 0);
    let nonlinear = vector_program(width, false, true, [0; 2], &mask, 1);
    probe(&nonlinear, &words, Err(why::STORE_LAYOUT), "masked nonlinear index");

    let mut fixture = indexed_specimen(width);
    let max = fixture.b.konst(u64::from(u32::MAX));
    let wraps = fixture.b.mk(Nd::Bin(Op::Add, fixture.tid, max));
    let data = fixture.stores[0].data.clone();
    fixture.stores[0] = indexed_store(&mut fixture.b, 4, wraps, fixture.zero, false, data);
    probe(&fixture.shape(), &words, Err(why::WRAP), "index wraps u32");

    // Constant IDXEN plus OFFEN makes a dense tile even at strides
    // where the direct X index would stop before checking the descriptor.
    let shape = indexed_specimen(width).shape();
    let expected = if stride == 0 { Ok(()) } else { Err(why::STORE_RANGE) };
    probe(&shape, &words, expected, "dense offset spans all lanes");
    let plain = expected;
    let mut too_short = words;
    too_short[6] = 4 * u32::from(width) - 1;
    let expected = if stride == 0 { Err(why::EMPTY) } else { Err(why::STORE_RANGE) };
    probe(&shape, &too_short, expected, "first store outside byte extent");
    for addressing in [1 << 30, 2 << 30, 3 << 30, 0] {
        let mut changed = words;
        changed[5] |= addressing;
        if addressing == 0 {
            changed[7] |= 1 << 23;
        }
        // (CACHE_SWIZZLE alone, word 1 bit 30, is inert: the proof is the plain descriptor's; covdesc2v2, COVDESC-0034.)
        probe(&shape, &changed, if addressing == 1 << 30 { plain } else { Err(why::ADDRESSING) }, "descriptor swizzle or ADD_TID");
    }

    let mut fixture = indexed_specimen(width);
    let Req::Buf { ref mut typed, .. } = fixture.stores[0].req else { unreachable!() };
    *typed = true;
    let expected = if class == StrideClass::Equal { Err(why::STORE_RANGE) } else { Err(why::STRIDE) };
    probe(&fixture.shape(), &words, expected, "valid typed format and selects");

    let mut known = words.map(Some);
    known[7] = None;
    let mut scope = Scope::default();
    let mut trace = Trace::<true>::new(Some(&mut scope), AT);
    assert_eq!(dispatch_copy_known(&shape, &known, RSRC2, GROUPS, local, true, &unread, &mut trace)
        .unwrap_err(), why::USER_ABSENT);
    assert!(trace.has_outcome(Check::CopyStoreDesc, Outcome::Unresolved(why::USER_ABSENT)));
    assert!(!branch(&scope, Check::CopyStoreDesc, 0, "store_descriptor_read", false, Some(why::USER_ABSENT)));
}

fn bounded_indexed_stores(wave: u32, width: u8, stride: u32, record: &mut IndexedWitness<'_>) {
    let bytes = 4 * u32::from(width);
    let mut fixture = indexed_specimen(width);
    let local = [wave, 1, 1];
    if stride == bytes {
        let data = fixture.stores[0].data.clone();
        fixture.stores[0] = indexed_store(&mut fixture.b, 4, fixture.tid, fixture.zero, false, data);
    }
    let words = indexed_words(width, wave, stride);
    let shape = fixture.shape();
    for (count, source, expected, label) in [
        (words[6], SRC, Ok(()), "record and descriptor extent fit"),
        (bytes - 1, SRC, Err(why::EMPTY), "first store outside byte extent"),
        (words[6], DST, Err(why::OVERLAP), "source aliases destination"),
    ] {
        let mut changed = words;
        changed[0] = source as u32;
        changed[6] = count;
        let scope = variant_dispatch(&shape, &changed, local, expected, &(wave, width, stride, label));
        record(&scope, wave, width, stride, label);
    }

    if stride == bytes {
        // Must-change-nothing control: format and component selectors
        // are ignored by decoded raw dword instructions on both sides.
        let raw = vector_shape(width, false, true, [0; 2]);
        let result = dispatch_copy(&raw, &words, RSRC2, GROUPS, local, true, &unread).unwrap();
        for offset in (0..result.dst.len).step_by(4) {
            assert_eq!(result.source_of(DST + offset), SRC + offset);
        }
        let mut changed = words;
        for slot in [3, 7] {
            changed[slot] ^= IDENTITY | 0x7f << 12;
        }
        let same = dispatch_copy(&raw, &changed, RSRC2, GROUPS, local, true, &unread).unwrap();
        assert_eq!(same, result);
        variant_dispatch(&raw, &changed, local, Ok(()), &("raw control", wave, width));
    }
}

fn indexed_store_digits(wave: u32, stride: u32, record: &mut IndexedWitness<'_>) {
    let width = 2;
    let bytes = 4 * u32::from(width);
    let words = indexed_words(width, wave, stride);

    // Keep X dense and introduce a real Y digit so the dense-step
    // comparison can fail beyond the first digit for every stride class.
    for gap in [0, 4] {
        let mut fixture = indexed_specimen(width);
        let y = fixture.b.mk(Nd::Tid(1));
        let pitch = fixture.b.konst(u64::from(wave * bytes + gap));
        let row = fixture.b.mk(Nd::Bin(Op::Mul, y, pitch));
        let off = fixture.b.mk(Nd::Bin(Op::Add, fixture.offset, row));
        let data = fixture.stores[0].data.clone();
        fixture.stores[0] = indexed_store(&mut fixture.b, 4, fixture.zero, off, false, data);
        let expected = if gap != 0 { Err(why::STORE_LAYOUT) }
            else if stride != 0 { Err(why::STORE_RANGE) } else { Ok(()) };
        let scope = variant_launch(&fixture.shape(), &words, RSRC2 | 1 << 11, GROUPS, [wave, 2, 1],
            expected, &("two dense digits", wave, stride, gap));
        let label = if gap == 0 { "dense second digit" } else { "second digit leaves a gap" };
        record(&scope, wave, width, stride, label);
    }

    for (label, pitch, extra_store, expected) in [
        ("second store has different terms", bytes * 2, true, why::STORES_DIFFER),
        ("second store writes occupied slot", bytes, true, why::STORES_GAP),
        ("lane tile is sparse", bytes + 4, false, why::STORES_GAP),
        ("coefficient is not dword aligned", bytes + 1, false, why::STORE_LAYOUT),
    ] {
        let mut fixture = indexed_specimen(width);
        let scale = fixture.b.konst(u64::from(pitch));
        let offset = fixture.b.mk(Nd::Bin(Op::Mul, fixture.tid, scale));
        let data = fixture.stores[0].data.clone();
        let store = indexed_store(&mut fixture.b, 4, fixture.zero, offset, false, data);
        if extra_store {
            fixture.stores.push(store);
        } else {
            fixture.stores[0] = store;
        }
        let scope = variant_dispatch(&fixture.shape(), &words, [wave, 1, 1], Err(expected), &(wave, stride, label));
        record(&scope, wave, width, stride, label);
    }

    for doubled in [false, true] {
        let mut fixture = indexed_specimen(width);
        let bound = fixture.b.konst(u64::from(wave));
        let two = fixture.b.konst(2);
        let rank = if doubled { fixture.b.mk(Nd::Bin(Op::Mul, fixture.tid, two)) } else { fixture.tid };
        fixture.guards.push(fixture.b.mk(Nd::Cmp(CmpOp::Lt, rank, bound)));
        let expected = if doubled { Err(why::GUARD_RANK) }
            else if stride != 0 { Err(why::STORE_RANGE) } else { Ok(()) };
        let scope = variant_dispatch(&fixture.shape(), &words, [wave, 1, 1], expected, &("guard rank", wave, stride, doubled));
        let label = if doubled { "guard uses doubled rank" } else { "guard uses lane rank" };
        record(&scope, wave, width, stride, label);
    }
}

fn indexed_store_limit(wave: u32, stride: u32, record: &mut IndexedWitness<'_>) {
    let mut fixture = indexed_specimen(1);
    let user_sgprs = if stride == 6 { 12 } else { 8 };
    let rsrc2 = (u32::from(user_sgprs) << 1) | (1 << 7);
    let group = fixture.b.mk(Nd::Sys(user_sgprs));
    let lanes = fixture.b.konst(u64::from(wave));
    let group_rank = fixture.b.mk(Nd::Bin(Op::Mul, group, lanes));
    let rank = fixture.b.mk(Nd::Bin(Op::Add, group_rank, fixture.tid));
    let four = fixture.b.konst(4);
    let data = fixture.stores[0].data.clone();
    let mut words = indexed_words(1, wave, stride).to_vec();
    words[6] = u32::MAX;
    let mut elem = 4;
    let (index, inner) = match stride {
        0 => (fixture.zero, fixture.b.mk(Nd::Bin(Op::Mul, rank, four))),
        4 => (rank, fixture.zero),
        6 => {
            // Three dwords tile 12 bytes, two strides of six. Use a
            // second V# for the dword that would cross a record boundary.
            elem = 12;
            let one = fixture.b.konst(1);
            let two = fixture.b.konst(2);
            let index = fixture.b.mk(Nd::Bin(Op::Mul, rank, two));
            let next = fixture.b.mk(Nd::Bin(Op::Add, index, one));
            words.extend(raw_vs(DST + 4, stride, u32::MAX));
            fixture.stores.push(indexed_store(&mut fixture.b, 8, index, fixture.zero, false, data.clone()));
            fixture.stores.push(indexed_store(&mut fixture.b, 4, next, two, false, data.clone()));
            (index, fixture.zero)
        }
        _ => (group, fixture.offset),
    };
    fixture.stores[0] = indexed_store(&mut fixture.b, 4, index, inner, false, data);
    let groups = [(FORWARD_BYTES_MAX as u32 / elem / wave) + 1, 1, 1];
    let scope = variant_launch(&fixture.shape(), &words, rsrc2, groups, [wave, 1, 1], Err(why::TOO_LARGE),
        &("indexed forwarding limit", wave, stride));
    record(&scope, wave, 1, stride, "indexed prefix exceeds limit");
}

fn indexed_store_maximum_step(wave: u32, record: &mut IndexedWitness<'_>) {
    let mut fixture = indexed_specimen(1);
    let stride = MAX_STRIDE / (wave * 4) * wave * 4;
    let elem = fixture.b.konst(u64::from(stride / wave));
    let offset = fixture.b.mk(Nd::Bin(Op::Mul, fixture.tid, elem));
    let group = fixture.b.mk(Nd::Sys(8));
    let data = fixture.stores[0].data.clone();
    fixture.stores[0] = indexed_store(&mut fixture.b, 4, group, offset, false, data);
    let mut words = indexed_words(1, wave, stride);
    words[4] = u32::MAX;
    words[5] |= u32::from(u16::MAX);
    let scope = variant_launch(&fixture.shape(), &words, RSRC2, [u32::MAX, 1, 1], [wave, 1, 1],
        Err(why::STORES_GAP), &("largest dense indexed group step", wave, stride));
    assert!(scope.native_copy_visits(Check::CopyStoreStep).any(|sample|
        sample.part == 1 && sample.index == Some(3)
            && sample.outcome == (Outcome::Selector { route: "store_step_extent_fits", taken: true })));
    record(&scope, wave, 1, stride, "largest dense group step");
}

fn missing_indexed_store_words(wave: u32) {
    use Check::*;
    let shape = vector_shape(1, false, true, [0; 2]);
    let local = [wave, 1, 1];
    let words = indexed_words(1, wave, 4);
    for missing in [5, 6, 7] {
        let mut known = words.map(Some);
        known[missing] = None;
        let mut scope = Scope::default();
        let mut trace = Trace::<true>::new(Some(&mut scope), AT);
        let result = dispatch_copy_known(&shape, &known, RSRC2, GROUPS, local, true, &unread, &mut trace);
        assert_eq!(result.unwrap_err(), why::USER_ABSENT);
        let (check, outcome) = match missing {
            5 => (CopyStoreCoeff, Outcome::WifComp(Domain::CopyProof(CopyPartition::IndexedStrideCoefficient {
                reached: StrideSet::FULL, pass: StrideSet::new(1, CopyPartition::STRIDE_END, 1),
            }))),
            6 => (CopyStoreExtent, Outcome::WifComp(Domain::CopyProof(CopyPartition::FirstStoreCount(4)))),
            _ => (CopyStoreDesc, Outcome::Unresolved(why::USER_ABSENT)),
        };
        assert!(trace.has_outcome(check, outcome));
        assert!(!trace.has_outcome(check, Outcome::Exact(true)));
    }
    for count in [0, 3, 4, u32::MAX] {
        let mut words = words;
        words[6] = count;
        let expected = if count >= 4 { Ok(()) } else { Err(why::EMPTY) };
        let scope = variant_dispatch(&shape, &words, local, expected, &("count partition boundary", wave, count));
        assert!(branch(&scope, CopyStoreExtent, 0, "first_store_in_descriptor", count >= 4, None));
    }
}

fn shadow_store_stride(shape: &CopyShape, rsrc2: u32, local: [u32; 3]) -> Scope {
    let mut known = indexed_words(1, local[0], 4).map(Some);
    known[5] = None;
    let mut scope = Scope::default();
    let mut trace = Trace::<true>::new(Some(&mut scope), AT);
    let result = dispatch_copy_known(shape, &known, rsrc2, GROUPS, local, true, &unread, &mut trace);
    assert_eq!(result.unwrap_err(), why::USER_ABSENT);
    scope
}

fn affine_store_operand(fixture: &mut Specimen, wave: u32, step: i64) -> Id {
    let lane = if step < 0 {
        let last = fixture.b.konst(u64::from(wave - 1));
        fixture.b.mk(Nd::Bin(Op::Sub, last, fixture.tid))
    } else {
        fixture.tid
    };
    let scale = fixture.b.konst(step.unsigned_abs());
    fixture.b.mk(Nd::Bin(Op::Mul, lane, scale))
}

fn shadow_coefficient(scope: &Scope, axis: u64) -> CopyPartition {
    let mut partitions = scope.native_copy_visits(Check::CopyStoreCoeff).filter(|sample| sample.index == Some(axis)).map(|sample| {
        assert_eq!(sample.reason, Some(why::USER_ABSENT));
        let Outcome::WifComp(Domain::CopyProof(partition)) = sample.outcome else {
            panic!("shadow emitted a decisive or unrelated outcome: {:?}", sample.outcome);
        };
        partition
    });
    let partition = partitions.next().expect("missing stride partition");
    assert!(partitions.next().is_none());
    partition
}

#[test]
fn composite_index_stride_partitions_match_native_coefficient_branches() {
    use CopyPartition::IndexedStrideCoefficient;
    let end = CopyPartition::STRIDE_END;
    let route = "store_dword_coefficient";
    for wave in [32, 64] {
        for (a, b, start, stop, residues) in [
            (1, 0, 1, end, 0b0001),
            (4, 4, 0, end, 0b1111),
            (4, 1, 0, end, 0b0000),
            (2, 2, 0, end, 0b1010),
            (-1, 12, 0, 12, 0b0001),
            (1, -12, 13, end, 0b0001),
            (0, 4, 0, end, 0b1111),
            (-4, 4, 0, 1, 0b0001),
            (0, 0, end, end, 0b0000),
        ] {
            let mut fixture = indexed_specimen(1);
            let index = affine_store_operand(&mut fixture, wave, a);
            let inner = affine_store_operand(&mut fixture, wave, b);
            let data = fixture.stores[0].data.clone();
            fixture.stores[0] = indexed_store(&mut fixture.b, 4, index, inner, false, data);
            let shape = fixture.shape();
            let local = [wave, 1, 1];
            let shadow = shadow_store_stride(&shape, RSRC2, local);
            let partition = shadow_coefficient(&shadow, 0);
            let expected = StrideSet::new(start, stop, residues);
            assert_eq!(partition, IndexedStrideCoefficient { reached: StrideSet::FULL, pass: expected });

            // Enumerate Table 37's entire domain against the production
            // predicate. Then prove that each end and each residue of the
            // covering partition reaches the corresponding native branch.
            for s in 0..end {
                let accepts = expected.contains(s);
                assert_eq!(accepts, store_coefficient(i128::from(a) * i128::from(s) + i128::from(b)),
                    "wave{wave} coefficient {a}*{s}+{b}");
                if s < 4 || s >= end - 4 || s.abs_diff(start) <= 4 || s.abs_diff(stop) <= 4 {
                    let known = indexed_words(1, wave, u32::from(s)).map(Some);
                    let mut scope = Scope::default();
                    let mut trace = Trace::<true>::new(Some(&mut scope), AT);
                    let _ = dispatch_copy_known(&shape, &known, RSRC2, GROUPS, local, true, &unread, &mut trace);
                    assert!(branch(&scope, Check::CopyStoreCoeff, 0, route, accepts,
                        (!accepts).then_some(why::STORE_LAYOUT)), "wave{wave} coefficient {a}*{s}+{b}");
                }
            }
        }

        // Independent X and Y terms must keep their partitions and
        // decisive visits attached to the corresponding varying axis.
        let mut fixture = indexed_specimen(1);
        let y = fixture.b.mk(Nd::Tid(1));
        let two = fixture.b.konst(2);
        let y_scaled = fixture.b.mk(Nd::Bin(Op::Mul, y, two));
        let index = fixture.b.mk(Nd::Bin(Op::Add, fixture.offset, y_scaled));
        let data = fixture.stores[0].data.clone();
        fixture.stores[0] = indexed_store(&mut fixture.b, 4, index, index, false, data);
        let shape = fixture.shape();
        let rsrc2 = RSRC2 | 1 << 11;
        let local = [wave, 2, 1];
        let scope = shadow_store_stride(&shape, rsrc2, local);
        let odd = StrideSet::new(0, end, 0b1010);
        assert_eq!(shadow_coefficient(&scope, 0), IndexedStrideCoefficient { reached: StrideSet::FULL, pass: StrideSet::FULL });
        assert_eq!(shadow_coefficient(&scope, 1), IndexedStrideCoefficient { reached: StrideSet::FULL, pass: odd });
        for stride in 0..4 {
            let known = indexed_words(1, wave, stride).map(Some);
            let mut scope = Scope::default();
            let mut trace = Trace::<true>::new(Some(&mut scope), AT);
            let _ = dispatch_copy_known(&shape, &known, rsrc2, GROUPS, local, true, &unread, &mut trace);
            for (axis, pass) in [(0, true), (1, stride % 2 == 1)] {
                assert!(scope.native_copy_visits(Check::CopyStoreCoeff).any(|sample| sample.part == 0
                    && sample.index == Some(axis) && sample.outcome == (Outcome::Selector { route, taken: pass })),
                    "wave{wave} stride {stride} axis {axis}");
            }
        }

        // X = 2*(stride+1) passes on odd strides. Only those strides reach
        // Y = stride+1. Also check an X that blocks Y for every stride.
        for blocks_y in [false, true] {
            let mut fixture = indexed_specimen(1);
            let y = fixture.b.mk(Nd::Tid(1));
            let two = fixture.b.konst(2);
            let x = fixture.b.mk(Nd::Bin(Op::Mul, fixture.tid, two));
            let sum = fixture.b.mk(Nd::Bin(Op::Add, x, y));
            let (index, inner) = if blocks_y { (y, fixture.zero) } else { (sum, sum) };
            let data = fixture.stores[0].data.clone();
            fixture.stores[0] = indexed_store(&mut fixture.b, 4, index, inner, false, data);
            let shape = fixture.shape();
            let shadow = shadow_store_stride(&shape, rsrc2, local);
            let x_pass = if blocks_y { StrideSet::new(end, end, 0) } else { odd };
            assert_eq!(shadow_coefficient(&shadow, 0), IndexedStrideCoefficient { reached: StrideSet::FULL, pass: x_pass });
            let y_pass = StrideSet::new(0, end, 0b1000);
            if blocks_y {
                assert!(!shadow.native_copy_visits(Check::CopyStoreCoeff).any(|sample| sample.index == Some(1)));
            } else {
                let partition = shadow_coefficient(&shadow, 1);
                assert_eq!(partition, IndexedStrideCoefficient { reached: odd, pass: y_pass });
                assert!(partition.template(why::USER_ABSENT).contains("not_reached_if"));
            }
            for stride in 0..4 {
                let known = indexed_words(1, wave, stride).map(Some);
                let mut scope = Scope::default();
                let mut trace = Trace::<true>::new(Some(&mut scope), AT);
                let _ = dispatch_copy_known(&shape, &known, rsrc2, GROUPS, local, true, &unread, &mut trace);
                let outcomes: Vec<_> = scope.native_copy_visits(Check::CopyStoreCoeff)
                    .filter(|sample| sample.index == Some(1) && sample.part == 0).map(|sample| sample.outcome).collect();
                let stride = stride as u16;
                let expected = x_pass.contains(stride).then_some(Outcome::Selector { route, taken: y_pass.contains(stride) });
                assert_eq!(outcomes, expected.into_iter().collect::<Vec<_>>(), "wave{wave}, stride {stride}");
            }
        }

        // Unknown stride plus a nonlinear index or unproved store
        // agreement must identify the missing command-entry source.
        for nonlinear in [false, true] {
            let mut fixture = indexed_specimen(1);
            if nonlinear {
                let one = fixture.b.konst(1);
                let index = fixture.b.mk(Nd::Bin(Op::And, fixture.tid, one));
                let data = fixture.stores[0].data.clone();
                fixture.stores[0] = indexed_store(&mut fixture.b, 4, index, fixture.zero, false, data);
            } else {
                fixture.stores.push(fixture.stores[0].clone());
            }
            let scope = shadow_store_stride(&fixture.shape(), RSRC2, [wave, 1, 1]);
            let visits: Vec<_> = scope.native_copy_visits(Check::CopyStoreCoeff).collect();
            assert_eq!(visits.len(), if nonlinear { 1 } else { 2 });
            assert!(visits.iter().all(|sample| sample.outcome == Outcome::Unresolved(STORE_STRIDE_SOURCE)
                && sample.reason == Some(why::USER_ABSENT)));
        }
    }
}

fn program_operands(record: &mut impl FnMut(&Scope)) {
    use super::tests::{KERNEL, insts, lane_index, mubuf, prog, smem, sop1, sop2, sopp, vop1, vop3, vopc};
    let mut scope = Scope::default();
    let mut trace = Trace::<true>::new(Some(&mut scope), AT);

    let ld = smem("s_buffer_load_dword", 13, 8, 0);
    let load = mubuf("buffer_load_dwordx4", 2, 1, 0, true, false, 0);
    let store = mubuf("buffer_store_dwordx4", 2, 1, 4, true, false, 0);
    let compare = vopc("v_cmp_gt_u32", 13, 1);
    let save = sop1("s_and_saveexec_b32", 14, 106);
    let branch = sopp("s_cbranch_execz", 5);
    let wait = sopp("s_waitcnt", 0);
    let restore = sop2("s_or_b32", 126, 126, 14);
    let end = sopp("s_endpgm", 0);
    let lanes = lane_index();
    let valid = prog(&[&ld, &[wait], &lanes, &[compare, save, branch], &load, &[wait], &store, &[restore, end]]);
    let no_end = valid[..valid.len() - 1].to_vec();
    let opcode = [sopp("s_nop", 0), end];
    // RDNA2 ISA SOPC encoding and table: S_CMP_EQ_I32 with two inline zeros.
    let unsupported = insts(&[0xbf00_8080, end]);
    let mut clamped = vop3("v_lshl_add_u32", 1, 12, 134, 256);
    clamped[0] |= 1 << 15;
    let mut non_inline = ld;
    non_inline[1] = (non_inline[1] & ((1 << 25) - 1)) | 1 << 25;
    let mut invalid_memory = load;
    invalid_memory[0] |= 1 << 16;
    let cases = [
        (insts(&KERNEL), 12, true),
        (insts(&valid), 12, true),
        (insts(&no_end), 12, false),
        (unsupported, 12, false),
        (insts(&[branch, end]), 12, false),
        (insts(&[sop1("s_mov_b32", 126, 128), end]), 12, false),
        (insts(&[save, end]), 12, false),
        (insts(&prog(&[&clamped, &[end]])), 12, false),
        (insts(&[vop1("v_cvt_f32_i32", 0, 256), end]), 12, false),
        (insts(&prog(&[&non_inline, &[end]])), 12, false),
        (insts(&prog(&[&invalid_memory, &[end]])), 12, false),
        (insts(&prog(&[&store, &[end]])), 12, false),
        (insts(&opcode), 12, false),
    ];

    for (id, (instructions, sgprs, expected)) in cases.into_iter().enumerate() {
        assert_eq!(prove(&instructions, sgprs).is_ok(), expected, "program specimen {id}");
        trace.program_shapes(id as u64, 0, sgprs, || Ok(instructions));
    }
    record(&scope);
}

fn dma_intervals(record: &mut impl FnMut(&Scope)) {
    let mut scope = Scope::default();
    let mut ranges = DmaRanges::default();
    let mut insert = |ranges: &mut DmaRanges, base, len, expected| {
        let result = ranges.insert(base, len);
        assert_eq!(result, expected);
        result.record(&mut scope, AT, base, len);
    };
    insert(&mut ranges, 4, 0, Insert::Empty);
    for count in 0..MAX_RANGES {
        insert(&mut ranges, 4 + 8 * count as u64, 1, Insert::Disjoint);
    }
    insert(&mut ranges, 4, 2, Insert::Merged);
    assert!(!ranges.covers(6, 1));
    insert(&mut ranges, 4 + 8 * MAX_RANGES as u64, 1, Insert::CapacityOverflow);
    insert(&mut ranges, 4 + 16 * MAX_RANGES as u64, 1, Insert::AlreadyOverflowed);
    assert!(ranges.covers(6, 1));
    insert(&mut ranges, u64::MAX, 1, Insert::Wrapped);

    let fresh = DmaRanges::default();
    for ledger in [&fresh, &ranges] {
        for (base, size) in [(4, 0), (4, 1), (4, 4), (4, 8),
            (u64::MAX - 7, 7), (u64::MAX - 7, 8), (u64::MAX, 0)] {
            let checks = ledger.timeout_checks(base, size);
            assert_eq!(checks.may_cover(), ledger.covers(base, size));
            checks.record(&mut scope, AT, base, size);
        }
    }
    record(&scope);
}
