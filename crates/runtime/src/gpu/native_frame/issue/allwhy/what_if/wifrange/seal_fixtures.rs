//! Operand providers for the range rows of the shared seal audit.

use super::fixrangeb;
use crate::gpu::desc::Vsharp;
use crate::gpu::native_frame::{
    bindless, compute, draw::tests::witness_storage_binding_evaluated, guest, images::srgbpair,
    issue::arena::RangeSet, ranges,
};
use crate::seal_audit::{self, AuditMode, Direction, DomainProof, Proofs, Row};
use ash::vk::{self, Format as F};
use rdna::analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource};
use rdna::seal::{Evaluation, Input, Occurrence, Off, On, Provenance, Run, WitnessBatch, WriterInput};
use std::sync::OnceLock;

const CATALOGUE: &str = include_str!("../../catalogue/wifrange.tsv");
const CROSSWALK: &str = include_str!("../../catalogue/wifrange.seal.tsv");
const SCENARIO: &str = "native";

fn catalogue() -> &'static [Row<'static>] {
    static ROWS: OnceLock<Vec<Row<'static>>> = OnceLock::new();
    ROWS.get_or_init(|| seal_audit::catalogues::parse("wifrange", CATALOGUE).unwrap())
}

fn row(check: &str) -> Row<'static> {
    let mut found = catalogue().iter().copied().filter(|row| row.key.check == check);
    let row = found.next().expect("registered fixture row");
    assert!(found.next().is_none(), "fixture must specify full key for {check}");
    row
}

pub(in crate::gpu::native_frame) fn varied(
    check: &str, class: &'static str, domain: &'static str, preserved: &'static str, command: u64,
) -> Input {
    input(check, class, Provenance::Varied { domain, representative: class, preserved }, command)
}

fn input(check: &str, class: &'static str, provenance: Provenance, command: u64) -> Input {
    Input {
        row: row(check).key,
        scenario: SCENARIO,
        class,
        occurrence: Occurrence { command, version: 0, generation: 0 },
        run: Run::Fixture,
        provenance,
        device_offer: 0,
        specialization: "range fixture",
    }
}

fn bounds(batch: &mut WitnessBatch) {
    let end = ranges::GUEST_END;
    for (i, (base, class, fits)) in [
        (0, "address-in-guest", true),
        (end - 1, "address-in-guest", true),
        (end, "address-outside-guest", false),
        (u64::MAX, "address-outside-guest", false),
    ].into_iter().enumerate() {
        let mut evaluation = Evaluation::<On>::begin(batch, || varied(
            "range.address", class, "unsigned base split at 2^48", "unsigned address before validation", i as u64,
        ));
        assert_eq!(ranges::check_guest_address(base, &mut evaluation), fits);
        assert_eq!(ranges::check_guest_address(base, &mut Evaluation::off()), fits);
    }
    // At every admissible base the unsigned length cut moves to 2^48 - base.
    for (i, base) in [0, 1, end / 2, end - 1].into_iter().enumerate() {
        let room = end - base;
        for (j, (len, class, fits)) in [
            (0, "length-within-span", true),
            (room, "length-within-span", true),
            (room + 1, "length-exceeds-span", false),
            (u64::MAX, "length-exceeds-span", false),
        ].into_iter().enumerate() {
            let mut evaluation = Evaluation::<On>::begin(batch, || varied(
                "range.length", class, "unsigned length split at 2^48 minus valid base", "fixed valid guest base",
                (4 * i + j) as u64,
            ));
            assert_eq!(ranges::check_guest_length(base, len, &mut evaluation), fits);
            assert_eq!(ranges::check_guest_length(base, len, &mut Evaluation::off()), fits);
        }
    }
    for (i, (kind, size, class, answer)) in [
        (ResKind::Buffer, Some(0), "finite", Ok(0)),
        (ResKind::Global, Some(u64::MAX), "finite", Ok(u64::MAX)),
        (ResKind::Global, None, "global-unbounded", Err(crate::gpu::native_frame::draw::refusal::BUFFER_UNBOUNDED_GLOBAL)),
        (ResKind::Buffer, None, "buffer-unbounded", Err(crate::gpu::native_frame::draw::refusal::BUFFER_UNBOUNDED)),
    ].into_iter().enumerate() {
        let mut evaluation = Evaluation::<On>::begin(batch, || input("range.require_bytes", class, Provenance::Premise {
            missing: "a proved finite byte span for this resource",
            preserved: "resource kind and native extent result before placement",
        }, i as u64));
        assert_eq!(ranges::checked_bytes(size, kind, &mut evaluation), answer);
        assert_eq!(ranges::require_bytes(size, kind), answer);
    }
}

fn resource() -> Resource {
    Resource {
        kind: ResKind::Buffer, dwords: vec![], written: false, read: true,
        formatted: false, atomic: false, table: None, extent: None, proven_extent: None,
        proven_index: 0, proven_voffset: 4, proven_soffset: 0, scalar: false,
    }
}

fn descriptor_ranges(batch: &mut WitnessBatch) {
    for (seq, (base, stride, records)) in [
        (0, 0, 0), (ranges::GUEST_END - 4, 0, 4), (ranges::GUEST_END - 4, 1, 5),
        (ranges::GUEST_END - 4, 4, 1), (ranges::GUEST_END - 8, 0x3fff, 1),
        (0, 0x3fff, u32::MAX),
    ].into_iter().enumerate() {
        let v = Vsharp::decode(&[base as u32, (base >> 32) as u32 | stride << 16, records, 0]);
        let len = u64::from(records) * u64::from(stride.max(1));
        let fits = len <= ranges::GUEST_END - base;
        let mut evaluation = Evaluation::<On>::begin(batch, || varied(
            "range.scalar_span", if fits { "span-fits" } else { "span-wraps" },
            "aligned base plus NUM_RECORDS times max(STRIDE,1) compared against 2^48",
            "scalar format without layout modifiers", seq as u64,
        ));
        let actual = ranges::checked_scalar_span_evaluated(&v, (), &mut evaluation);
        assert_eq!(actual, fits.then_some(compute::GuestRange { base, len }));
        assert_eq!(actual, ranges::checked_scalar_span(&v, ()));
    }

    for records in [0, 1, u32::MAX] {
        for oob in 0..4 {
            let v = Vsharp::decode(&[0, 4 << 16, records, oob << 28]);
            for shader in [None, Some((4, 2))] {
                let has_descriptor_bound = records == 0 || matches!(oob, 0 | 3);
                let class = match (has_descriptor_bound, shader.is_some()) {
                    (true, _) => "descriptor-bounded",
                    (false, true) => "shader-bounded",
                    (false, false) => "neither-bounds",
                };
                let mut evaluation = Evaluation::<On>::begin(batch, || varied(
                    "range.linear_reach", class, "all OOB_SELECT modes crossed with zero/nonzero count and finite/missing reach",
                    "linear vector descriptor and its stride", u64::from(oob),
                ));
                let actual = ranges::linear_bytes_evaluated(&v, || {
                    assert!(!has_descriptor_bound, "a bounded descriptor must not ask for shader proof");
                    shader
                }, (), &mut evaluation);
                assert_eq!(actual, ranges::linear_bytes(&v, shader));
            }
        }
    }

    for (extent, class) in [(None, "missing-proof"), (Some(4), "finite-proof")] {
        let resource = Resource { proven_extent: extent, proven_index: 2, ..resource() };
        let mut evaluation = Evaluation::<On>::begin(batch, || input("range.vector_reach", class, Provenance::Premise {
            missing: "complete finite vector end and index proof", preserved: "vector resource selected after an unbounded descriptor",
        }, 0));
        assert_eq!(ranges::vector_access_evaluated(&resource, (), &mut evaluation), extent.map(|end| (end, 2)));
        assert_eq!(ranges::vector_access_with(&resource, ()), extent.map(|end| (end, 2)));
    }
}

fn guest_pointer_forms(batch: &mut WitnessBatch) {
    use super::witnesses::Memory;
    let mut memory = Memory::new();
    let base = 0x8000;
    memory.put(base, &[0x9000, 0, 0x9000, 0]);
    let stale = RangeSet::default();
    let reader = guest::GuestReader::<false, _> {
        arena: &memory, stale: &stale, unrun: None, blanket: false,
        log: None, sub: None, lax: None, watch: (),
    };

    for (seq, (raw, class, expected)) in [
        (0, "unsigned-low", Some((0, false))),
        (ranges::GUEST_END - 1, "unsigned-low", Some((ranges::GUEST_END - 1, false))),
        (ranges::GUEST_END, "reserved-high", None),
        (0xffff_7fff_ffff_ffff, "reserved-high", None),
        (0xffff_8000_0000_0000, "canonical-high", Some((1 << 47, true))),
        (u64::MAX, "canonical-high", Some((ranges::GUEST_END - 1, true))),
    ].into_iter().enumerate() {
        let mut evaluation = Evaluation::<On>::begin(batch, || varied(
            "guest.pointer.address_form", class, "all high 17-bit encodings in the pointer consumer",
            "low 47 payload bits forwarded unchanged", seq as u64,
        ));
        assert_eq!(guest::pointer_form_evaluated(raw, &mut evaluation).ok(), expected);
        assert_eq!(guest::pointer_form(raw).ok(), expected);
    }
    for control in 0..8u32 {
        let v = Vsharp::decode(&[base as u32, (control & 3) << 30, 16, (control >> 2) << 23]);
        let linear = control & 6 == 0;
        let mut evaluation = Evaluation::<On>::begin(batch, || varied(
            "descriptor.vsharp.scalar_linear", if linear { "linear" } else { "vector-layout" },
            "all Table 37 cache swizzle, swizzle enable and ADD_TID bits", "valid scalar V# before the span check",
            u64::from(control),
        ));
        // (A scalar read ignores the layout bits, ISA 7.2.1: valid scalar V#s pass whatever they say; the decision still names the layout.)
        let actual = guest::scalar_vsharp_range_evaluated(&v, (), |selected| assert!(selected), &mut evaluation);
        assert!(actual.is_ok());
        assert_eq!(actual.map_err(|why| why.verdict), guest::scalar_vsharp_range(&v).map_err(|why| why.verdict));
    }

    for (seq, (check, class, off, len)) in [
        ("guest.pointer.slot_aligned", "aligned", 0, 8),
        ("guest.pointer.slot_aligned", "misaligned", 1, 16),
        ("guest.pointer.slot_aligned", "misaligned", 2, 16),
        ("guest.pointer.slot_aligned", "misaligned", 3, 16),
        ("guest.pointer.slot_fits", "slot-fits", 8, 16),
        ("guest.pointer.slot_fits", "slot-beyond", 8, 15),
    ].into_iter().enumerate() {
        let mut evaluation = Evaluation::<On>::begin(batch, || varied(
            check, class, "all offset residues and two-dword reach cut", "one declared scalar V# span", seq as u64,
        ));
        let span = compute::GuestRange { base, len };
        let actual = reader.pointer_in_binding_evaluated(span, off, &mut evaluation);
        assert_eq!(actual.is_ok(), off % 4 == 0 && u64::from(off) + 8 <= len);
        assert_eq!(actual.map_err(|why| why.verdict), reader.pointer_in_binding(span, off).map_err(|why| why.verdict));
    }

    let plan = Plan {
        resources: vec![Resource {
            dwords: [base as u32, 0, 16, 0].map(Prov::Const).into(),
            scalar: true, ..resource()
        }],
        ..Default::default()
    };
    let bindings = ranges::RecordedBindings::new(&plan);
    let view = bindings.target(&reader, &[], &[], 0, base).unwrap();
    for (seq, (address, class, expected)) in [
        (base - 1, "outside-declaration", None),
        (base, "within-declaration", Some(16)),
        (base + 16, "within-declaration", Some(0)),
        (base + 17, "outside-declaration", None),
    ].into_iter().enumerate() {
        let mut evaluation = Evaluation::<On>::begin(batch, || varied(
            "range.target.remaining", class, "query below origin, within closed span or above endpoint",
            "independently decoded V# declaration", seq as u64,
        ));
        assert_eq!(view.remaining_evaluated(address, (), &mut evaluation), expected);
        assert_eq!(view.remaining(address), expected);
    }
}

fn global_pointer(batch: &mut WitnessBatch, expected: &mut Vec<Input>) {
    use crate::gpu::native_frame::issue::{arena::PageVersions, seam::{BookRef, Unrun}};
    let base = 0x8000;
    let position = compute::GuestRange { base, len: 8 };
    let plan = Plan::default();
    let global = Resource {
        kind: ResKind::Global,
        dwords: vec![Prov::Mem(Ptr::Pc(base), 0), Prov::Mem(Ptr::Pc(base), 4)],
        proven_extent: Some(8),
        ..resource()
    };

    for (i, (class, words, device_owned, answer)) in [
        ("writer-pointer-resolved", [0x9000, 0], false, Ok((0x9000, Some(8)))),
        ("writer-pointer-device-owned", [0x9000, 0], true, Err(compute::refusal::DESC_GPU_GLOBAL_POINTER)),
        ("writer-pointer-unavailable", [0x9000, 0x10000], false, Err(compute::refusal::POINTER_HIGH_BITS)),
    ].into_iter().enumerate() {
        let generation = 1 + i as u64;
        let mut taint = Unrun { cmd: 2 * generation, run_all: true, ..Default::default() };
        let clock = PageVersions::default();
        let mut memory = super::witnesses::Memory::new();
        let mut stale = RangeSet::default();
        // A fixture writer publishes actual bytes into this arena generation.
        // Use the same taint-finish and range-book operations as a tainted
        // dispatch, then let the regular guest reader retrieve its output.
        taint.taint.note("fixture_writer_input_tainted", base, &[]);
        memory.put(base, &words);
        clock.changed(base, base + position.len);
        if device_owned {
            stale.add(base, base + position.len);
        }
        assert!(taint.taint.finish(taint.cmd));
        taint.note(position);
        let writer = Occurrence {
            command: taint.writer(position).unwrap(),
            version: clock.stamp(),
            generation,
        };
        assert!(clock.unchanged(&[(base, position.len)], writer.version));
        let provenance = Provenance::Tainted(WriterInput {
            writer,
            bytes: base..base + position.len,
            fence_epoch: 0, // This synchronous fixture has no fence between publication and the consume.
            run: Run::Fixture,
        });
        let mut supplied = input("range.global.pointer", class, provenance, writer.command + 1);
        supplied.occurrence.version = writer.version;
        supplied.occurrence.generation = generation;
        expected.push(supplied.clone());

        let lax = std::cell::RefCell::default();
        let reader = guest::GuestReader::<false, _> {
            arena: &memory, stale: &stale, unrun: Some(BookRef::Plain(&taint)), blanket: true,
            log: None, sub: None, lax: Some(&lax), watch: (),
        };
        let bindings = ranges::RecordedBindings::new(&plan);
        let mut evaluation = Evaluation::<On>::begin(batch, || supplied);
        let actual = bindings.global_range_evaluated(&reader, &global, &[], 0, None, &mut evaluation);
        assert_eq!(actual.map_err(|why| why.verdict), answer);
        if !device_owned {
            assert_eq!(lax.borrow().as_slice(), &[
                (base, compute::refusal::UNRUN_WRITER_READ),
                (base + 4, compute::refusal::UNRUN_WRITER_READ),
            ]);
        }
        lax.borrow_mut().clear();
        assert_eq!(bindings.global_range(&reader, &global, &[], 0, None).map_err(|why| why.verdict), answer);
    }
}

fn pointer_halves(source: Ptr, bias: u32) -> Vec<Prov> {
    vec![Prov::PtrLo(source.clone(), bias), Prov::PtrHi(source, bias)]
}

fn range_fixture_input(check: &str, class: &'static str, seq: u64, preserved: &'static str) -> Input {
    let missing = match check {
        "range.pointer.source_pair" => "the halves share one buffer declaration, slot offset and bias",
        "range.pointer.source_proof" => "the scalar V# span and pointer slot contents are available without substitution",
        "range.global.empty_table" => "the sibling fold proved a zero-length span",
        "range.global.table" => "the sibling fold supplied a span disposition",
        "range.global.no_substitution" => "both pointer dwords come from the current ordered read without substitution",
        _ => return varied(check, class, "feasible native operands across the deciding comparison", preserved, seq),
    };
    input(check, class, Provenance::Premise { missing, preserved }, seq)
}

fn global_ranges(batch: &mut WitnessBatch) {
    use crate::gpu::native_frame::issue::seam::{BookRef, Unrun};
    let base = 0x8000;
    let target = 0x9000;
    let mem_pair = vec![Prov::Mem(Ptr::Pc(base), 0), Prov::Mem(Ptr::Pc(base), 4)];
    let mut memory = super::witnesses::Memory::new();
    memory.put(base, &[target as u32, 0]);
    let mut taint = Unrun { cmd: 1, run_all: true, ..Default::default() };
    taint.note(compute::GuestRange { base, len: 8 });
    let plan = Plan { resources: vec![Resource {
        dwords: [target as u32, 0, 16, 0].map(Prov::Const).into(), scalar: true, ..resource()
    }], ..Default::default() };
    let stale = RangeSet::default();
    let lax = std::cell::RefCell::default();
    let strict = guest::GuestReader::<false, _> {
        arena: &memory, stale: &stale, unrun: None, blanket: false,
        log: None, sub: None, lax: None, watch: (),
    };
    let substituted = guest::GuestReader {
        unrun: Some(BookRef::Plain(&taint)), lax: Some(&lax), ..strict
    };
    for (seq, (check, class, dwords, scalar, table, extent, replace)) in [
        ("range.global.empty_table", "empty-table", vec![], false, Some(Some(0)), None, false),
        ("range.global.empty_table", "other-table", pointer_halves(Ptr::Pc(target), 0), false, None, Some(4), false),
        ("range.global.bias", "biased-in-space", pointer_halves(Ptr::Pc(ranges::GUEST_END - 2), 1), false, None, Some(4), false),
        ("range.global.bias", "biased-outside", pointer_halves(Ptr::Pc(ranges::GUEST_END - 2), 2), false, None, Some(4), false),
        ("range.global.scalar_alignment", "dword-alignment", pointer_halves(Ptr::Pc(target + 3), 0), true, None, Some(4), false),
        ("range.global.scalar_alignment", "dword-alignment", pointer_halves(Ptr::Pc(target + 3), 0), false, Some(Some(16)), None, false),
        ("range.global.scalar_alignment", "dword-alignment", pointer_halves(Ptr::Pc(target + 3), 0), true, Some(Some(16)), None, false),
        ("range.global.scalar_alignment", "byte-alignment", pointer_halves(Ptr::Pc(target + 3), 0), false, None, Some(4), false),
        ("range.global.table", "fold-present", pointer_halves(Ptr::Pc(target), 0), false, Some(None), None, false),
        ("range.global.table", "fold-present", pointer_halves(Ptr::Pc(target), 0), false, Some(Some(16)), None, false),
        ("range.global.table", "fold-absent", pointer_halves(Ptr::Pc(target), 0), false, None, Some(4), false),
        ("range.global.no_substitution", "original-pointer", mem_pair.clone(), false, None, Some(4), false),
        ("range.global.no_substitution", "substituted-pointer", mem_pair, false, None, Some(4), true),
        ("range.global.extent", "extent-in-declaration", pointer_halves(Ptr::Pc(target), 0), false, None, Some(16), false),
        ("range.global.extent", "extent-beyond-declaration", pointer_halves(Ptr::Pc(target), 0), false, None, Some(17), false),
    ].into_iter().enumerate() {
        let global = Resource { dwords, scalar, proven_extent: extent, kind: ResKind::Global, ..resource() };
        let reader = if replace { &substituted } else { &strict };
        let mut evaluation = Evaluation::<On>::begin(batch, || range_fixture_input(check, class, seq as u64,
            "same guest memory permissions and independent V# view"));
        let actual = ranges::RecordedBindings::new(&plan)
            .global_range_evaluated(reader, &global, &[], 0, table, &mut evaluation)
            .map_err(|why| why.verdict);
        lax.borrow_mut().clear();
        assert_eq!(actual, ranges::RecordedBindings::new(&plan)
            .global_range(reader, &global, &[], 0, table).map_err(|why| why.verdict), "{class}");
        lax.borrow_mut().clear();
    }

    let source = [base as u32, 0, 16, 0].map(Prov::Const);
    for (seq, (check, class, prov, replace)) in [
        ("range.pointer.source_pair", "matching-buffer-halves", pointer_halves(Ptr::Buffer(Box::new(source.clone()), 0), 0), false),
        ("range.pointer.source_pair", "general-pointer-pair", pointer_halves(Ptr::Pc(target), 0), false),
        ("range.pointer.source_proof", "unproved-source-span", pointer_halves(Ptr::Buffer(Box::new(std::array::from_fn(|_| Prov::Unknown)), 0), 0), false),
        ("range.pointer.source_proof", "unproved-source-slot", pointer_halves(Ptr::Buffer(Box::new(source.clone()), 2), 0), false),
        ("range.pointer.source_proof", "substituted-source-word", pointer_halves(Ptr::Buffer(Box::new(source.clone()), 0), 0), true),
        ("range.pointer.source_proof", "proved-source-slot", pointer_halves(Ptr::Buffer(Box::new(source), 0), 0), false),
    ].into_iter().enumerate() {
        let reader = if replace { &substituted } else { &strict };
        let mut evaluation = Evaluation::<On>::begin(batch, || range_fixture_input(check, class, seq as u64,
            "native pointer form, current scalar declaration and memory"));
        let actual = ranges::RecordedBindings::new(&plan)
            .pointer_evaluated(reader, &prov, &[], 0, &mut evaluation).map_err(|why| why.verdict);
        lax.borrow_mut().clear();
        assert_eq!(actual, ranges::RecordedBindings::new(&plan)
            .pointer(reader, &prov, &[], 0).map_err(|why| why.verdict), "{class}");
        lax.borrow_mut().clear();
    }
}

fn backing_input(check: &str, class: &'static str, seq: u64) -> Input {
    let missing = match check {
        "range.backing.reach" => "a finite sibling reach and a table end representable in the analysis width",
        "range.backing.declarations_agree" => "the fresh declaration identifies the retained view and remainder",
        "range.backing.present" => "the plan lists this sibling backing slot",
        "range.backing.no_conflict" => "all declared views agree on the backing",
        "range.backing.extent_route" => "the sibling reach or the declared view supplies an extent",
        _ => return varied(check, class, "legal byte counts, sibling bias and ordered containment cuts",
            "same command, table backing and independent view", seq),
    };
    input(check, class, Provenance::Premise {
        missing,
        preserved: "one current plan and the independently decoded backing declarations",
    }, seq)
}

fn backing_folds(batch: &mut WitnessBatch) {
    use ranges::{RecordedBindings, TableBackings};
    use BackingReach::{Empty, End, Unknown};
    let make = |reach| Plan {
        resources: [0x8000, 0x9000].map(|base| Resource {
            dwords: [base, 0, 16, 0].map(Prov::Const).into(), scalar: true, ..resource()
        }).into(),
        table_siblings: vec![(0, reach)],
        ..Default::default()
    };
    for (seq, (check, class, prior, bias, entries)) in [
        ("range.backing.empty", "zero-entries", Empty, 0, 0),
        ("range.backing.empty", "positive-entries", Empty, 0, 1),
        ("range.backing.byte_width", "end-fits-dword", Empty, u32::MAX - 32, 1),
        ("range.backing.byte_width", "end-exceeds-dword", Empty, u32::MAX - 31, 1),
        ("range.backing.reach", "unbounded-sibling", Unknown, 0, 1),
        ("range.backing.reach", "end-exceeds-dword", End(16), u32::MAX - 31, 1),
        ("range.backing.reach", "extends-finite", End(16), 0, 1),
        ("range.backing.reach", "first-nonempty", Empty, 0, 1),
    ].into_iter().enumerate() {
        let plan = make(prior);
        let mut fold = TableBackings::new(&plan);
        let mut strict = TableBackings::new(&plan);
        let mut evaluation = Evaluation::<On>::begin(batch, || backing_input(check, class, seq as u64));
        fold.include_evaluated(0, bias, entries, (), &mut evaluation);
        strict.include(0, bias, entries);
        assert_eq!(fold.bytes(0), strict.bytes(0), "{class}");
    }

    let memory = super::witnesses::Memory::new();
    let stale = RangeSet::default();
    let reader = guest::GuestReader::<false, _> {
        arena: &memory, stale: &stale, unrun: None, blanket: false,
        log: None, sub: None, lax: None, watch: (),
    };
    let plan = make(Empty);
    let bindings = RecordedBindings::new(&plan);
    let view = bindings.target(&reader, &[], &[], 0, 0x8000).unwrap();
    let second = bindings.target(&reader, &[], &[], 0, 0x9000).unwrap();
    for (seq, (check, class, retained, base, bias)) in [
        ("range.backing.origin", "nonnegative-origin", None, 0x8004, 4),
        ("range.backing.origin", "negative-origin", None, 0x8000, 0x8001),
        ("range.backing.membership", "origin-in-declaration", None, 0x8010, 0),
        ("range.backing.membership", "origin-outside-declaration", None, 0x8011, 0),
        ("range.backing.declarations_agree", "declarations-agree", Some((0x8000, view)), 0x8000, 0),
        ("range.backing.declarations_agree", "declarations-conflict", Some((0x9000, second)), 0x8000, 0),
    ].into_iter().enumerate() {
        let mut fold = TableBackings::new(&plan);
        let mut strict = TableBackings::new(&plan);
        if let Some((base, declared)) = retained {
            fold.declare(0, base, 0, declared);
            strict.declare(0, base, 0, declared);
        }
        let mut evaluation = Evaluation::<On>::begin(batch, || backing_input(check, class, seq as u64));
        fold.declare_evaluated(0, base, bias, view, (), &mut evaluation);
        strict.declare(0, base, bias, view);
        assert_eq!(fold.bytes(0), strict.bytes(0), "{class}");
    }

    for (seq, (check, class, prior, declaration, conflict, entries, resource)) in [
        ("range.backing.present", "has-backing", Empty, false, false, 0, 0),
        ("range.backing.present", "no-backing", Empty, false, false, 0, 1),
        ("range.backing.no_conflict", "no-conflict", Empty, true, false, 0, 0),
        ("range.backing.no_conflict", "conflict", Empty, true, true, 0, 0),
        ("range.backing.table_fits", "table-within-declaration", Empty, true, false, 0, 0),
        ("range.backing.table_fits", "table-beyond-declaration", Empty, true, false, 1, 0),
        ("range.backing.reach_fits", "reach-within-declaration", End(16), true, false, 0, 0),
        ("range.backing.reach_fits", "reach-beyond-declaration", End(17), true, false, 0, 0),
        ("range.backing.extent_route", "empty-reach", Empty, true, false, 0, 0),
        ("range.backing.extent_route", "finite-reach", End(12), true, false, 0, 0),
        ("range.backing.extent_route", "independent-extent", Unknown, true, false, 0, 0),
        ("range.backing.extent_route", "no-extent", Unknown, false, false, 0, 0),
    ].into_iter().enumerate() {
        let plan = make(prior);
        let mut fold = TableBackings::new(&plan);
        if declaration {
            fold.declare(0, 0x8000, 0, view);
        }
        if conflict {
            fold.declare(0, 0x9000, 0, second);
        }
        fold.include(0, 0, entries);
        let mut evaluation = Evaluation::<On>::begin(batch, || backing_input(check, class, seq as u64));
        assert_eq!(fold.bytes_evaluated(resource, (), &mut evaluation), fold.bytes(resource), "{class}");
    }
}

const LIVE_STORAGE: &str = "positive length contained by the arena's VkBuffer; Vulkan storage alignment is a power of two no greater than 256 bytes";
const STORAGE_PROOFS: [(&str, &str, &str, &str); 4] = [
    ("range.storage.prefix_sum", "range.storage.prefix_sum.fits", "range.storage.prefix_sum.domain",
        "bias <= offset, and len <= buffer size - offset, so bias + len <= buffer size"),
    ("range.storage.prefix_width", "range.storage.prefix_width.fits", "range.storage.prefix_width.domain",
        "bias is the remainder modulo the offered alignment, at most 255"),
    ("range.storage.positive", "range.storage.positive.nonempty", "range.storage.positive.domain",
        "empty bindings exit before the window and adding a nonnegative bias cannot turn a positive length into zero"),
    ("range.storage.end", "range.storage.end.in_address_space", "range.storage.end.domain",
        "containment gives len <= buffer size - offset, so offset + len <= buffer size"),
];

fn legal_storage_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [(SCENARIO, "placed-positive")] || premises != LIVE_STORAGE {
        return false;
    }
    // The largest possible offset consistent with containment is MAX - len.
    // Smaller offsets only decrease the possible sum. For a fixed alignment,
    // every residue occurs once per full block and is less than the alignment.
    (0..=8).all(|power| {
        let align = 1u64 << power;
        (0..align).all(|bias| {
            let max_offset = u64::MAX - align;
            let offset = (max_offset & !(align - 1)) + bias;
            let ends = [1, u64::MAX - offset];
            ends.into_iter().all(|len| {
                bias <= offset && u32::try_from(bias).is_ok()
                    && bias.checked_add(len).is_some_and(|range| range > 0)
                    && offset.checked_add(len).is_some()
            })
        })
    })
}

const EXTENT_PREMISES: &str = "A V# whose TYPE and reserved word 3 bits are clear (refused before the extent is asked, `v_sharp_fields`), any stride, NumRecords, OOB_SELECT, SWIZZLE_ENABLE, ADD_TID and INDEX_STRIDE, with or without a proven reach, at 32 or 64 lanes";
const EXTENT_CLASSES: [(&str, &str); 8] = [
    (SCENARIO, "no-records"), (SCENARIO, "zero-structured-stride"), (SCENARIO, "structured-reach"), (SCENARIO, "index-with-reach"),
    (SCENARIO, "index-without-reach"), (SCENARIO, "raw-without-reach"), (SCENARIO, "raw-bounds-agree"), (SCENARIO, "raw-bounds-rule-b"),
];

/// The byte extent of a swizzled V# has no refusal of its own (covdesc2v2): every branch of `swizzled_bytes` that is not an `Err` of the field check
/// bound the access or leave it to the shader's end check (`ADDR_OFFSET_END_CHECKED`), so the row passes for all of its domain. The walk takes the
/// whole product of the V# fields' cuts and the reach cuts through the production function.
fn swizzled_extent_never_refuses(classes: &[(&str, &str)], premises: &str) -> bool {
    use crate::gpu::native_frame::fmtbuf::{SwzReach, swizzled_bytes};
    if classes != EXTENT_CLASSES || premises != EXTENT_PREMISES {
        return false;
    }
    let reaches = [None, Some(SwzReach { index: 0, voffset: 0, soffset: 0 }), Some(SwzReach { index: u32::MAX, voffset: u32::MAX, soffset: u32::MAX }),
        Some(SwzReach { index: 7, voffset: 15, soffset: 4 })];
    for select in 0..4u32 {
        for (sw, tid) in [(false, true), (true, false), (true, true), (false, false)] {
            for stride in [0u32, 1, 4, 16, 0x3fff] {
                for records in [0u32, 1, 5, 64, u32::MAX] {
                    for code in 0..4u32 {
                        let words = [0, (u32::from(sw) << 31) | (stride << 16), records, (select << 28) | (u32::from(tid) << 23) | (code << 21)];
                        let v = Vsharp::decode(&words);
                        for reach in reaches {
                            for wave in [32u32, 64] {
                                if swizzled_bytes(&v, reach, wave).is_err() {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    true
}

pub(crate) fn domains() -> Vec<DomainProof<'static>> {
    let extent = catalogue().iter().copied().find(|row| row.key.check == "descriptor.vsharp.byte_extent").expect("the byte extent row");
    let mut proofs: Vec<DomainProof<'static>> = vec![DomainProof {
        row: extent.key,
        direction: Direction::PassesForAll,
        predicate: "descriptor.vsharp.byte_extent",
        branch: "descriptor.byte_extent.no_records",
        source: extent.source,
        premises: EXTENT_PREMISES,
        classes: &EXTENT_CLASSES,
        exclusion: "swizzled_bytes returns Err only through the V# field check (TYPE, reserved bits), which the premises exclude; every select arm returns Ok",
        test: "descriptor.vsharp.byte_extent.domain",
        executable: swizzled_extent_never_refuses,
        earlier_stop: None,
        stop_inputs: &[],
    }];
    proofs.extend(STORAGE_PROOFS.into_iter().map(|(check, branch, test, exclusion)| DomainProof {
        row: row(check).key,
        direction: Direction::PassesForAll,
        predicate: check,
        branch,
        source: row(check).source,
        premises: LIVE_STORAGE,
        classes: &[(SCENARIO, "placed-positive")],
        exclusion,
        test,
        executable: legal_storage_domain,
        earlier_stop: None,
        stop_inputs: &[],
    }));
    proofs
}

fn storage(batch: &mut WitnessBatch) {
    let cap = 1 << 27;
    for (i, (check, class, offset, len)) in STORAGE_PROOFS.map(|(check, ..)| (check, "placed-positive", 4, u64::from(32u32)))
        .into_iter().chain([
            ("range.storage.limit", "biased-range-fits", 4, cap - 4),
            ("range.storage.limit", "biased-range-exceeds", 4, cap - 3),
        ]).enumerate()
    {
        let mut evaluation = Evaluation::<On>::begin(batch, || varied(
            check, class, "valid placements and the ordered storage window comparisons", LIVE_STORAGE, i as u64,
        ));
        let actual = witness_storage_binding_evaluated(offset, len, 256, cap, (), &mut evaluation);
        let expected = if offset + len <= cap { Ok((0, offset + len, offset as u32)) } else { Err("buffer_over_device_range") };
        assert_eq!(actual, expected);
        assert_eq!(witness_storage_binding_evaluated(offset, len, 256, cap, (), &mut Evaluation::<Off>::off()), expected);
    }
}

fn swizzled_extent(batch: &mut WitnessBatch) {
    let mut res = resource();
    for (wave, wave64) in [false, true].into_iter().enumerate() {
        for (i, (class, swizzle, add_tid, stride, records, mode, reach, expected)) in [
            ("no-records", true, false, 4, 0, 3, None, Ok(Some(0))),
            ("zero-structured-stride", true, false, 0, 1, 0, None, Ok(Some(0))),
            ("structured-reach", true, false, 4, 1, 0, Some(4), Ok(Some(4))),
            ("index-with-reach", true, false, 4, 1, 1, Some(4), Ok(Some(4))),
            ("index-without-reach", true, false, 4, 1, 2, None, Ok(None)),
            ("raw-without-reach", true, false, 4, 4, 3, None, Ok(None)),
            ("raw-bounds-agree", true, false, 4, 4, 3, Some(4), Ok(Some(4))),
            ("raw-bounds-rule-b", true, true, 0, 3, 3, Some(4), Ok(Some(32))),
        ].into_iter().enumerate() {
            res.proven_extent = reach;
            let v = Vsharp::decode(&[0x1000, (u32::from(swizzle) << 31) | (stride << 16), records,
                (mode << 28) | (u32::from(add_tid) << 23)]);
            let mut evaluation = Evaluation::<On>::begin(batch, || varied(
                "descriptor.vsharp.byte_extent", class, "RDNA2 Table 35 bounds routes and Table 37 swizzle fields",
                "native vector address route and command-local reach", (8 * wave + i) as u64,
            ));
            assert_eq!(compute::buffer_range_ranges(&v, &res, true, wave64, (), &mut evaluation), expected, "{class}");
            assert_eq!(compute::buffer_range(&v, &res, true, wave64), expected, "{class}");
        }
    }
}

fn table_offer(batch: &mut WitnessBatch) {
    let offered = bindless::TableFacts {
        nonuniform_sampled: true, update_after_bind_sampled: true, max_sampled: 16, max_samplers: 8,
    };
    let nonuniform_withheld = bindless::TableFacts { nonuniform_sampled: false, ..offered };
    let update_withheld = bindless::TableFacts { update_after_bind_sampled: false, ..offered };
    for (seq, (check, class, facts, images, samplers, accepted)) in [
        ("table.offer.sampled_nonuniform", "nonuniform-enabled", offered, 16, 8, true),
        ("table.offer.sampled_nonuniform", "nonuniform-withheld", nonuniform_withheld, 16, 8, false),
        ("table.offer.sampled_update_after_bind", "update-enabled", offered, 16, 8, true),
        ("table.offer.sampled_update_after_bind", "update-withheld", update_withheld, 16, 8, false),
        ("table.offer.sampled_limit", "images-fit", offered, 16, 8, true),
        ("table.offer.sampled_limit", "images-exceed", offered, 17, 8, false),
        ("table.offer.sampler_limit", "samplers-fit", offered, 16, 8, true),
        ("table.offer.sampler_limit", "samplers-exceed", offered, 16, 9, false),
        ("table.read.offer", "table-nonuniform-withheld", nonuniform_withheld, 16, 0, false),
        ("table.read.offer", "table-update-withheld", update_withheld, 16, 0, false),
        ("table.read.offer", "table-over-limit", offered, 17, 0, false),
        ("table.read.offer", "table-fits", offered, 16, 0, true),
    ].into_iter().enumerate() {
        let mut evaluation = Evaluation::<On>::begin(batch, || {
            if matches!(check, "table.offer.sampled_nonuniform" | "table.offer.sampled_update_after_bind") {
                input(check, class, Provenance::Exact { facts: "immutable Vulkan descriptor indexing offer supplied by the unit device fixture" }, seq as u64)
            } else {
                varied(check, class, "descriptor counts at and just above each offered limit, crossed with earlier feature guards",
                    "same accepted table shape and descriptor usage", seq as u64)
            }
        });
        let actual = bindless::table_gate_evaluated(&facts, images, samplers, &mut evaluation);
        assert_eq!(actual.is_ok(), accepted, "{class}");
        assert_eq!(actual, bindless::table_gate_of(&facts, images, samplers));
    }
}

fn srgb(batch: &mut WitnessBatch) {
    use crate::gpu::native_frame::images::{HeldSrgbImage, name};
    use srgbpair::HeldView;
    let (linear, twin) = (F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB);
    let usage = vk::ImageUsageFlags::SAMPLED;
    let plain = HeldSrgbImage {
        format: linear, pair: None, sparse: false, volume: false, samples: 1, color: true,
        cube_ok: false, bound_writer: false, shape: (16, 16, 1, 1),
    };
    let no_view = Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT);
    let existing = Ok(HeldView::Existing(twin));
    let mut seq = 0;
    let mut run = |class, requested, held_formats, image, list, offer, expected| {
        let mut evaluation = Evaluation::<On>::begin(batch, || input(
            "descriptor.tsharp.srgb_pair", class, Provenance::Exact {
                facts: "held image incarnation, view list, writer state, and its supplied Vulkan format-property result",
            }, seq,
        ));
        seq += 1;
        let verdict = srgbpair::held_view_decision(srgbpair::Want::Srgb, requested, Some(held_formats), |view, evaluation| {
            assert_eq!(view, twin);
            srgbpair::plan_held_remake_evaluated(image, || Some(list), |_, _| (offer, usage), evaluation)
        }, (), &mut evaluation);
        assert_eq!(srgbpair::adopt_held_view(verdict, &mut evaluation), expected, "{class}");
        let strict = srgbpair::held_view_format(requested, Some(held_formats), |_| {
            srgbpair::plan_held_remake(image, || Some(list), |_, _| (offer, usage))
        }, ());
        assert_eq!(strict, expected, "{class}");
    };
    let fitting = Ok(Some((16, 1, 1)));
    for (class, requested, held, expected) in [
        ("no-twin", F::R32_UINT, (linear, None), Err(name::TEXTURE_DEGAMMA_NO_PAIR)),
        ("own-format", linear, (twin, None), existing),
        ("declared-view", linear, (linear, Some(twin)), existing),
        ("undeclared-view", twin, (linear, None), Err(name::IMAGE_FORMAT_USAGE)),
        ("unrelated-image", linear, (F::D32_SFLOAT, None), no_view),
    ] {
        run(class, requested, held, plain, true, fitting, expected);
    }
    for (class, image, list, offer, expected) in [
        ("sparse", HeldSrgbImage { sparse: true, ..plain }, true, fitting, no_view),
        ("shape", HeldSrgbImage { volume: true, ..plain }, true, fitting, no_view),
        ("no-format-list", plain, false, fitting, no_view),
        ("unsupported-format", plain, true, Ok(None), no_view),
        ("query-failed", plain, true, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY), no_view),
        ("over-limits", plain, true, Ok(Some((15, 1, 1))), no_view),
        ("bound-writer", HeldSrgbImage { bound_writer: true, ..plain }, true, fitting, Err(name::SURFACE_ALIAS)),
        ("remake", plain, true, fitting, Ok(HeldView::Remake { format: twin, usage })),
    ] {
        run(class, linear, (linear, None), image, list, offer, expected);
    }
}

pub(crate) fn collect() -> (WitnessBatch, Vec<Input>) {
    let mut batch = WitnessBatch::default();
    let mut expected = Vec::new();
    bounds(&mut batch);
    descriptor_ranges(&mut batch);
    guest_pointer_forms(&mut batch);
    global_pointer(&mut batch, &mut expected);
    global_ranges(&mut batch);
    backing_folds(&mut batch);
    storage(&mut batch);
    swizzled_extent(&mut batch);
    srgb(&mut batch);
    table_offer(&mut batch);
    bindless::collect_texel_witnesses(&mut batch);
    (batch, expected)
}

#[test]
fn wifrange_seal_audit_native_decisions() {
    let mut entries = rdna::seal::registry::parse("wifrange", CROSSWALK).unwrap();
    // The shared GPU table capture also visits the compute family's table rows.
    let comp = seal_audit::catalogues::Catalogue::in_tree(seal_audit::catalogues::runtime_path(), "wifcomp").unwrap();
    entries.extend(comp.entries().unwrap());
    // fixm3b3: the graphics table capture also adopts its markers for the draw family's unobserved-selection row
    // (device observations and the ordered writer log's answer). That row is registered in wifdraw; audit it here
    // with its own catalogue row and every registered entry, so its evidence is matched, never skipped.
    let draw = seal_audit::catalogues::Catalogue::in_tree(seal_audit::catalogues::runtime_path(), "wifdraw").unwrap();
    let selection = |key: &rdna::seal::RowKey<'_>| key.family == "wifdraw" && key.owner == "draw/survey.rs::observe_stage_items"
        && key.check == "draw.stage.unobserved_device_selection";
    let draw_entries: Vec<_> = draw.entries().unwrap().into_iter().filter(|entry| selection(&entry.row)).collect();
    assert!(!draw_entries.is_empty(), "the unobserved-selection row is registered in wifdraw");
    entries.extend(draw_entries);
    let (batch, mut expected) = collect();
    let (range_b, range_b_expected) = fixrangeb::collect();
    expected.extend(range_b_expected);
    let mut proofs = domains();
    proofs.extend(fixrangeb::domains());
    proofs.extend(super::fixrangea_fixtures::domains());
    let range_a = super::fixrangea_fixtures::collect(&mut expected);
    let (gpu, gpu_inputs) = super::super::table_readback::tests::sealed_table_decisions();
    expected.extend_from_slice(gpu_inputs);
    let batches = [&batch, &range_a, &range_b, gpu];
    let mode = AuditMode::Unit { expected: &expected };
    let draw_rows: Vec<_> = draw.catalogue_rows().unwrap().into_iter().filter(|row| selection(&row.key)).collect();
    assert_eq!(draw_rows.len(), 1);
    let rows: Vec<_> = catalogue().iter().copied().chain(comp.catalogue_rows().unwrap()).chain(draw_rows).collect();
    let audit = seal_audit::verify(rows.iter().copied(), &entries, batches, mode,
        &Proofs { domains: &proofs, ..Default::default() }).unwrap();
    use std::io::Write;
    std::io::stdout().lock().write_all(audit.report().as_bytes()).unwrap();
    assert_eq!(audit.family_gap_rows("wifrange"), 0, "{}", audit.report());
    assert_eq!(audit.family_gap_rows("wifdraw"), 0, "the unobserved-selection row is witnessed: {}", audit.report());
}
