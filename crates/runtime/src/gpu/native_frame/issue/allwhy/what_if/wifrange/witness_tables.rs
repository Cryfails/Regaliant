use super::{AT, CATALOGUE, Capture, Memory, Outcome, Scope, WORDS, Watch, guest_checks};
use crate::gpu::desc::{Tsharp, Vsharp};
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::RangeRule as R;
use crate::gpu::native_frame::{
    bindless::TableFacts,
    compute::{self, GuestRange, ResSlot, TableRead, survey},
    compute_tests::seam_consumer::with_table_witness_dispatch,
    guest::{Addr, GuestReader},
    images::vkformat,
    issue::{
        allwhy::Evidence,
        arena::RangeSet,
        seam::{BookRef, Ctx, Io, Unrun},
    },
    ranges::{self, RecordedBindings, TableBackings},
    regs::Regs,
};
use ash::vk;
use rdna::{
    analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource, ScalarLoad},
    translate::{
        ImageDim, NumClass, ResSpec,
        fmtplan::{Form, FormatPlan, TexelAccess},
    },
};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
};

#[path = "witness_table_selector.rs"]
mod selector;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Decision {
    owner: &'static str,
    rule: R,
    branch: &'static str,
}

impl Decision {
    const fn new(owner: &'static str, rule: R, branch: &'static str) -> Self {
        Self {
            owner,
            rule,
            branch,
        }
    }
}

#[derive(Default)]
struct Partitions(BTreeMap<Decision, (usize, u8)>);

impl Partitions {
    // The denominator is specified from the operand widths and decision cuts
    // before driving the fixture iterator. Exercise must reach this exact
    // branch for each class unless a prerequisite prevents the decision.
    fn prove<T: Copy + std::fmt::Debug>(
        &mut self,
        watch: &DecisionWatch<'_, '_>,
        decision: Decision,
        covering_argument: &str,
        required_count: usize,
        cases: impl IntoIterator<Item = T>,
        exercise: impl FnMut(T) -> Option<bool>,
    ) {
        self.prove_edges(watch, decision, covering_argument, required_count, cases, exercise, 0b11);
    }

    // `prove` for a decision with only the edges `required` (bit 1 pass, bit 0 fail): the swizzled byte extent can no longer fail
    // (covdesc2v2: an OOB_SELECT 3 access the reach does not prove is `Ok(None)`), so its only edge is pass.
    #[allow(clippy::too_many_arguments)]
    fn prove_edges<T: Copy + std::fmt::Debug>(
        &mut self,
        watch: &DecisionWatch<'_, '_>,
        decision: Decision,
        covering_argument: &str,
        required_count: usize,
        cases: impl IntoIterator<Item = T>,
        mut exercise: impl FnMut(T) -> Option<bool>,
        required: u8,
    ) {
        let mut count = 0;
        let mut outcomes = 0;
        let mut uncovered = 0;
        let mut examples = Vec::new();
        for class in cases {
            let (expected, seen) = watch.sample(decision, || exercise(class));
            let edges = expected.map_or(0, |pass| 1 << u8::from(pass));
            if seen != edges {
                uncovered += 1;
                if examples.len() < 8 {
                    examples.push(format!("{class:?}: expected {edges:02b}, saw {seen:02b}"));
                }
            }
            count += 1;
            outcomes |= seen;
        }
        assert_eq!(count, required_count, "{decision:?}: fixture does not cover the required class inventory");
        assert!(
            count > 0 && uncovered == 0 && outcomes == required,
            "{decision:?}: {uncovered} uncovered of {count}, edges {outcomes:02b}\n\
             Covering argument: {covering_argument}\n{}",
            examples.join("\n"),
        );
        assert!(self.0.insert(decision, (count, outcomes)).is_none());
    }
}

struct DecisionAudit;

impl DecisionAudit {
    fn begin() -> Self {
        assert!(!compute::TABLE_DECISION_AUDIT.replace(true));
        Self
    }
}

impl Drop for DecisionAudit {
    fn drop(&mut self) {
        compute::TABLE_DECISION_AUDIT.set(false);
    }
}

// Each cut is the first value of a new comparison class. The disjoint
// intervals [start, next - 1] and the last interval [start, max] exhaust
// the unsigned domain. Exercise both ends so adjacent classes cannot share
// an off-by-one error. Cuts outside the field cannot introduce a class.
fn windows(max: u64, cuts: &[u64]) -> Vec<u64> {
    let mut starts = vec![0];
    starts.extend(cuts.iter().copied().filter(|&cut| cut <= max));
    starts.sort_unstable();
    starts.dedup();
    let mut points = Vec::new();
    for (i, &start) in starts.iter().enumerate() {
        points.push(start);
        let end = starts.get(i + 1).map_or(max, |next| next - 1);
        if end != start {
            points.push(end);
        }
    }
    points
}

// The two endpoints of every interval are 0, max, each legal cut and
// its predecessor. Set union makes singleton and coincident cuts count once.
fn window_endpoints<const N: usize>(max: u64, cuts: [u64; N]) -> BTreeSet<u64> {
    let mut points = BTreeSet::from([0, max]);
    for cut in cuts.into_iter().filter(|&cut| cut > 0 && cut <= max) {
        points.insert(cut);
        points.insert(cut - 1);
    }
    points
}

const DWORD_MAX: u64 = u32::MAX as u64;
const TS_FORMAT_BITS: u32 = 9;
const TS_TYPE_BITS: u32 = 4;
const TS_DEPTH_BITS: u32 = 13;
const TABLE_ROW_BYTES: u64 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableSpan {
    Descriptor,
    IndependentView,
    Shader,
    ShaderInView,
}

const POINTER_FORM: Decision = Decision::new(
    "guest.rs::GuestReader::ptr_addr",
    R::PointerForm,
    "guest_pointer_address_decodes",
);
const SLOT_ALIGNMENT: Decision = Decision::new(
    "guest.rs::GuestReader::pointer_slot",
    R::PointerAligned,
    "scalar_pointer_slot_is_dword_aligned",
);
const SLOT_FITS: Decision = Decision::new(
    "guest.rs::GuestReader::pointer_slot",
    R::PointerFits,
    "aligned_scalar_slot_contains_two_words",
);
const BYTE_EXTENT: Decision = Decision::new(
    "compute.rs::buffer_range",
    R::BufferRange,
    "swizzled_bytes_result",
);
const TABLE_SOURCE: &str = "compute.rs::prove_table_source";
const BIASED_POINTER: Decision = Decision::new(
    TABLE_SOURCE,
    R::TablePointer,
    "biased_table_base_in_guest_space",
);
const DECLARED_ROW: Decision = Decision::new(
    TABLE_SOURCE,
    R::TableNonempty,
    "declared_table_view_contains_a_row",
);
const REMAINING_ROW: Decision = Decision::new(
    TABLE_SOURCE,
    R::TableNonempty,
    "remaining_table_span_contains_a_row",
);
const TABLE_REACH: Decision =
    Decision::new(TABLE_SOURCE, R::TableFits, "shader_reach_inside_table_view");
const TABLE_CAPACITY: Decision = Decision::new(
    TABLE_SOURCE,
    R::TableCapacity,
    "nonempty_table_fits_selector_capacity",
);
const TABLE_READER: &str = "compute.rs::read_table";
const TABLE_OFFER: Decision = Decision::new(
    TABLE_READER,
    R::TableGate,
    "device_offer_accepts_table_descriptor_counts",
);
const CHAIN_OFFSET: Decision = Decision::new(
    TABLE_READER,
    R::TableOffset,
    "table_chain_offset_fits_dword",
);
const ROW_DIMENSION: Decision = Decision::new(
    TABLE_READER,
    R::TableRowDim,
    "table_row_dimension_matches_first_usable_row",
);
const ROW_FORMAT: Decision = Decision::new(
    TABLE_READER,
    R::TableRowFormat,
    "table_format_resolves_under_device_offer",
);
const ROW_SPEC: Decision = Decision::new(
    TABLE_READER,
    R::TableRowSpec,
    "table_row_matches_stored_image_spec",
);
const BACKING_BIAS: Decision = Decision::new(
    "compute.rs::TableSource::include_backing",
    R::TableBackingBias,
    "table_backing_bias_checked_add",
);
const STORAGE_LENGTH: Decision = Decision::new(
    "compute.rs::SeamCompute::place",
    R::ResourceStorageLength,
    "nonempty_storage_range_fits_device_limit",
);
const SHADER_LENGTH: Decision = Decision::new(
    "compute.rs::SeamCompute::place",
    R::ResourceShaderLength,
    "nonempty_buffer_length_fits_shader_dword",
);
const BUFFER_SPEC: Decision = Decision::new(
    "compute/survey.rs::survey_resources",
    R::ResourceSpec,
    "dispatch_buffer_spec_matches_stored_slot",
);

fn guest_predicates(watch: &DecisionWatch<'_, '_>, partitions: &mut Partitions) {
    guest_checks(watch);

    let mut memory = Memory::new();
    memory.put(WORDS, &[0x100, 0, 64, 3 << 28, 0x180, 0]);
    memory.holes.insert(WORDS, "fixture_descriptor_unproved");
    let mut stale = RangeSet::default();
    stale.add(WORDS + 64, WORDS + 72);
    let mut writers = Unrun {
        cmd: 1,
        run_all: true,
        ..Default::default()
    };
    writers.note(GuestRange {
        base: WORDS,
        len: 8,
    });
    let lax = RefCell::default();
    let strict = GuestReader::<true, _> {
        arena: &memory,
        stale: &stale,
        unrun: Some(BookRef::Plain(&writers)),
        blanket: true,
        log: None,
        sub: None,
        lax: None,
        watch,
    };
    for addr in [WORDS, WORDS + 4] {
        assert_eq!(
            strict.word(addr).unwrap_err().verdict,
            compute::refusal::UNRUN_WRITER_READ
        );
    }
    let guest = GuestReader {
        unrun: None,
        ..strict
    };
    let tainted = GuestReader {
        lax: Some(&lax),
        ..strict
    };
    assert_eq!(tainted.word(WORDS).unwrap(), 0x100);
    assert!(
        lax.borrow()
            .contains(&(WORDS, compute::refusal::UNRUN_WRITER_READ))
    );
    assert!(tainted.word(WORDS + 0x100).is_err());
    let native_run_all = GuestReader::<false, _> {
        arena: &memory,
        stale: &stale,
        unrun: Some(BookRef::Plain(&writers)),
        blanket: true,
        log: None,
        sub: None,
        lax: Some(&lax),
        watch: (),
    };
    assert_eq!(native_run_all.word(WORDS + 0x100).unwrap(), 0);
    let span = GuestRange {
        base: WORDS,
        len: 72,
    };
    assert!(matches!(
        guest.pointer_in_binding(span, 64),
        Ok(Addr::Gpu(_))
    ));
    let pair = Ptr::Mem(Box::new(Ptr::Pc(WORDS)), 0);
    // The same memory-pointer route must take its CPU branch as well.
    assert!(matches!(
        guest.chain_ptr(&Ptr::Mem(Box::new(Ptr::Pc(WORDS)), 16), &[], 0),
        Ok(Addr::Known(0x180))
    ));
    assert!(guest.word_src(WORDS).is_err());
    assert!(matches!(
        guest.word_src(WORDS + 64),
        Ok(crate::gpu::native_frame::resolve::Src::Chain(_))
    ));
    assert!(matches!(
        tainted.chain_ptr(&pair, &[], 0),
        Ok(Addr::Known(0x100))
    ));
    let pair = Ptr::Mem(Box::new(Ptr::Pc(WORDS)), 64);
    assert!(matches!(guest.chain_ptr(&pair, &[], 0), Ok(Addr::Gpu(_))));

    assert!(guest.ptr_addr(&Ptr::User(0), &[], 0).is_err());
    watch.user_mask(0b10);
    assert!(guest.ptr_addr(&Ptr::User(0), &[1, 0xffff_8000], 0).is_err());
    watch.user_mask(u32::MAX);
    assert_eq!(
        guest.ptr_addr(&Ptr::User(0), &[1, 0xffff_8000], 0).unwrap(),
        0x8000_0000_0001
    );
    assert!(guest.prov(&Prov::Unknown, &[], 0).is_err());
    assert_eq!(guest.prov(&Prov::Const(1), &[], 0).unwrap(), 1);

    let words = [
        Prov::Mem(Ptr::Pc(WORDS), 0),
        Prov::Const(0),
        Prov::Const(64),
        Prov::Const(3 << 28),
    ];
    assert!(tainted.scalar_binding(&words, &[], 0).is_err());
    assert!(guest.scalar_binding(&words, &[], 0).is_err());
    let all = [
        Prov::Const(0x100),
        Prov::Const(0),
        Prov::Const(32),
        Prov::Const(3 << 28),
    ];
    assert!(guest.binding_vsharp(&all, &[], 0).is_ok());
    assert!(guest.scalar_binding(&all, &[], 0).is_ok());
    for i in 0..4 {
        let mut incomplete = all.clone();
        incomplete[i] = Prov::Unknown;
        assert!(guest.binding_vsharp(&incomplete, &[], 0).is_err());
        assert!(guest.scalar_binding(&incomplete, &[], 0).is_err());
    }
    assert!(guest.pointer_in_binding(span, 16).is_ok());
    let guest_without_watch = GuestReader::<false, _> {
        arena: &memory,
        stale: &stale,
        unrun: None,
        blanket: false,
        log: None,
        sub: None,
        lax: None,
        watch: (),
    };
    // Guest canonicality reads bits 63:47, and returns bits 47:0.
    const PAYLOAD_BITS: u32 = 47;
    let address_classes = (0..1u32 << (u64::BITS - PAYLOAD_BITS))
        .flat_map(|top| [0, (1u64 << PAYLOAD_BITS) - 1].map(|payload| (top, payload)));
    partitions.prove(watch, POINTER_FORM,
        "Enumerate every high 17-bit pattern. The remaining bits are copied payload, so their two endpoints stand for all payloads.",
        2 << (u64::BITS - PAYLOAD_BITS), address_classes, |(top, payload)| {
        let encoded = (u64::from(top) << PAYLOAD_BITS) | payload;
        let result = guest.ptr_addr(&Ptr::User(0), &[encoded as u32, (encoded >> 32) as u32], 0);
        match top {
            0 | 1 => assert_eq!(result.unwrap(), encoded),
            0x1ffff => assert_eq!(result.unwrap(), encoded & (ranges::GUEST_END - 1)),
            _ => assert!(result.is_err()),
        }
        Some(matches!(top, 0 | 1 | 0x1ffff))
    });

    // §7.2.1 requires dword alignment; this slot holds two dwords.
    // Normalize the length comparison by subtracting the offset. For
    // every u32 offset, 0 <= off+8 <= GUEST_END-WORDS, so the length
    // comparison classes exist for every alignment class.
    let slot_classes = || {
        (0..4).flat_map(|low| {
            [0, 64, u32::MAX & !3].into_iter().flat_map(move |aligned| {
                let off = aligned | low;
                let fits = u64::from(off) + 8;
                windows(ranges::GUEST_END - WORDS, &[fits, fits + 1])
                    .into_iter()
                    .map(move |len| (off, len))
            })
        })
    };
    for decision in [SLOT_ALIGNMENT, SLOT_FITS] {
        partitions.prove(watch, decision,
            "Each low-two-bit offset residue, crossed with length below, at, and above offset + two dwords. The upper offset bits translate the length cut but do not affect either decision.",
            4 * 3 * 5, slot_classes(), |(off, len)| {
            let span = GuestRange { base: WORDS, len };
            let observed = guest
                .pointer_in_binding(span, off)
                .map_err(|why| why.verdict);
            assert_eq!(
                observed,
                guest_without_watch
                    .pointer_in_binding(span, off)
                    .map_err(|why| why.verdict)
            );
            let aligned = off % 4 == 0;
            if decision == SLOT_ALIGNMENT {
                Some(aligned)
            } else {
                aligned.then_some(u64::from(off) + 8 <= len)
            }
        });
    }

    // Table 37: swizzle enable, cache swizzle and ADD_TID. The shared
    // seal fixtures collect the admitted and refused scalar branches.
    for control in 0..8 {
        let raw = [
            WORDS as u32,
            (control & 3) << 30,
            64,
            (3 << 28) | ((control >> 2) << 23),
        ];
        let v = Vsharp::decode(&raw);
        let outcome = crate::gpu::native_frame::guest::scalar_vsharp_range_with(&v, watch);
        // A scalar read ignores SWIZZLE_ENABLE, CACHE_SWIZZLE and ADD_TID (ISA 7.2.1): every control value is a linear read.
        assert!(outcome.is_ok(), "{raw:?}");
        assert_eq!(
            outcome.map_err(|why| why.verdict),
            crate::gpu::native_frame::guest::scalar_vsharp_range(&v).map_err(|why| why.verdict)
        );
    }
}

fn resource(kind: ResKind, dwords: Vec<Prov>) -> Resource {
    Resource {
        kind,
        dwords,
        scalar: false,
        read: true,
        written: false,
        formatted: false,
        atomic: false,
        table: None,
        extent: None,
        proven_extent: None,
        proven_index: 0,
        proven_voffset: 0,
        proven_soffset: 0,
    }
}

fn table(words: Vec<Prov>) -> Resource {
    Resource {
        table: Some(4),
        scalar: true,
        ..resource(ResKind::ImageTable, words)
    }
}

fn vsharp(base: u64, len: u32) -> Vec<Prov> {
    strided_vsharp(base, 0, len)
}

fn strided_vsharp(base: u64, stride: u32, records: u32) -> Vec<Prov> {
    [
        base as u32,
        (base >> 32) as u32 | stride << 16,
        records,
        3 << 28,
    ]
    .into_iter()
    .map(Prov::Const)
    .collect()
}

fn test_offer(cap: u32) -> TableFacts {
    TableFacts {
        nonuniform_sampled: true,
        update_after_bind_sampled: true,
        max_sampled: cap,
        max_samplers: cap,
    }
}

struct FormatOffer;

impl FormatOffer {
    fn empty_extension_features() -> Self {
        vkformat::made_up_device(Some((true, Default::default())));
        Self
    }
}
impl Drop for FormatOffer {
    fn drop(&mut self) {
        vkformat::made_up_device(None);
    }
}

fn compute_predicates(watch: &DecisionWatch<'_, '_>, partitions: &mut Partitions) {
    compute::witness_checks(watch);
    let _formats = FormatOffer::empty_extension_features();
    let mut memory = Memory::new();
    memory.put(WORDS, &[1, 56 << 20, 0, 9 << 28, 0, 0, 0, 0]);
    memory.put(WORDS + 32, &[1, 511 << 20, 0, 9 << 28, 0, 0, 0, 0]);
    memory.put(WORDS + 64, &[1, 56 << 20, 0]); // Later words are unavailable.
    memory.put(WORDS + 96, &[1, 56 << 20, 0, 9 << 28, 0, 0, 0, 0]);
    memory
        .holes
        .insert(WORDS + 108, "fixture_table_type_unproved");
    memory.put(WORDS + 128, &[WORDS as u32, 0]);
    memory
        .holes
        .insert(WORDS + 128, "fixture_table_pointer_unproved");

    let stale = RangeSet::default();
    let lax = RefCell::default();
    let guest = GuestReader::<true, _> {
        arena: &memory,
        stale: &stale,
        unrun: None,
        blanket: false,
        log: None,
        sub: None,
        lax: None,
        watch,
    };
    let tainted = GuestReader {
        lax: Some(&lax),
        ..guest
    };
    let d2 = ResSpec::Image {
        dim: ImageDim::D2,
        class: NumClass::Float,
        depth: false,
    };

    for (bytes, limit) in [(32, 1), (96, 3), (96, 2)] {
        let mut plan = Plan {
            resources: vec![table(vsharp(WORDS, bytes))],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
        let bindings = RecordedBindings::new(&plan);
        let src = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
        let result = compute::read_table_with_offer(&guest, src, false, Some(d2), || {
            Some(test_offer(limit))
        });
        if bytes == 32 {
            assert!(
                matches!(result, Ok(TableRead::Cpu(rows, gaps)) if rows[0].is_some() && gaps.is_empty())
            );
        } else if limit == 3 {
            assert!(
                matches!(result, Ok(TableRead::Cpu(rows, gaps)) if rows[0].is_some() && rows[1].is_none() && rows[2].is_none() && gaps.len() == 1)
            );
        } else {
            assert!(result.is_err());
        }
    }

    // A valid source can request every count up to the selector capacity.
    // The table requests zero samplers, so every unsigned sampler limit
    // satisfies that comparison. Absence of a device report is unobserved.
    let offer_cases = (1..=u64::from(rdna::translate::IMAGE_TABLE_MAX)).flat_map(|images| {
        windows(DWORD_MAX, &[images, images + 1])
            .into_iter()
            .flat_map(move |limit| (0..4).map(move |bits| (images, Some((limit, bits)))))
            .chain(std::iter::once((images, None)))
    });
    partitions.prove(watch, TABLE_OFFER,
        "All reachable counts, absent offer or both feature bits, and the u32 limit intervals cut at images and images + 1. Zero samplers fit every unsigned sampler limit.",
        (rdna::translate::IMAGE_TABLE_MAX as usize - 1) * (5 * 4 + 1) + (4 * 4 + 1),
        offer_cases, |(images, facts)| {
        let Some((limit, bits)) = facts else {
            assert!(crate::gpu::native_frame::bindless::record_table_gate(images, 0, None, watch).is_none());
            return None;
        };
        let offer = TableFacts {
            nonuniform_sampled: bits & 1 != 0,
            update_after_bind_sampled: bits & 2 != 0,
            max_sampled: limit as u32,
            max_samplers: 0,
        };
        let actual = watch.under_predicate(TABLE_READER, || {
            crate::gpu::native_frame::bindless::record_table_gate(images, 0, Some(offer), watch)
                .unwrap()
        });
        let expected = bits == 3 && images <= limit;
        assert_eq!(actual.is_ok(), expected);
        assert_eq!(
            actual,
            crate::gpu::native_frame::bindless::table_gate_of(&offer, images, 0)
        );
        Some(expected)
    });

    let mut stale = RangeSet::default();
    stale.add(WORDS, WORDS + 32);
    let device = GuestReader {
        stale: &stale,
        ..guest
    };
    let mut plan = Plan {
        resources: vec![table(vsharp(WORDS, 32))],
        ..Default::default()
    };
    plan.table_grids.insert(4, 0);
    let bindings = RecordedBindings::new(&plan);
    let src = compute::table_source(&device, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
    assert!(matches!(
        compute::read_table_with_offer(&device, src, true, Some(d2), || Some(test_offer(1))),
        Ok(TableRead::Device(_))
    ));

    // Pointer table: distinguish an independent V# from the shader-only proof.
    for (view, extent) in [
        (Some(64), Some(32)),
        (Some(32), Some(32)),
        (Some(32), Some(33)),
        (Some(32), Some(64)),
        (None, Some(64)),
        (None, None),
    ] {
        let ptr = vec![Prov::Const(WORDS as u32), Prov::Const(0)];
        let mut plan = Plan {
            resources: vec![Resource {
                proven_extent: extent,
                ..table(ptr)
            }],
            ..Default::default()
        };
        plan.resources.push(resource(
            ResKind::Buffer,
            view.map_or_else(Vec::new, |view| vsharp(WORDS, view)),
        ));
        plan.table_siblings.push((1, BackingReach::End(0)));
        plan.table_grids.insert(4, 0);
        plan.table_backings.push((0, 1, 0));
        let bindings = RecordedBindings::new(&plan);
        let src = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ());
        assert_eq!(
            src.is_ok(),
            matches!(
                (view, extent),
                (Some(64), Some(32)) | (Some(32), Some(32)) | (None, Some(64))
            )
        );
        if let Ok(source) = src {
            source.include_backing_with(&mut TableBackings::new(&plan), &plan, 0, watch);
        }
    }
    // Remaining is the independent declared span minus the residue, after
    // the 32-byte minimum guard. It can exceed u32::MAX for a strided V#.
    // In that case the comparison is true for the entire reach domain.
    let reach_cases = (0..TABLE_ROW_BYTES as u8).flat_map(|residue| {
        windows(DWORD_MAX, &[TABLE_ROW_BYTES, DWORD_MAX])
            .into_iter()
            .map(|len| (0, len as u32))
            .chain([(2, u32::MAX)])
            .flat_map(move |(stride, records)| {
                let len = u64::from(stride.max(1)) * u64::from(records);
                let remaining = len.saturating_sub(u64::from(residue));
                std::iter::once(None)
                    .chain(
                        windows(DWORD_MAX, &[remaining, remaining + 1])
                            .into_iter()
                            .map(|reach| Some(reach as u32)),
                    )
                    .map(move |reach| (stride, records, len, residue, reach))
            })
    });
    let reach_classes = (0..TABLE_ROW_BYTES).map(|residue| {
        [0, TABLE_ROW_BYTES - 1, TABLE_ROW_BYTES, DWORD_MAX - 1, DWORD_MAX, 2 * DWORD_MAX]
            .into_iter().map(|len| {
                let remaining = len.saturating_sub(residue);
                1 + window_endpoints(DWORD_MAX, [remaining, remaining + 1]).len()
            }).sum::<usize>()
    }).sum();
    partitions.prove(watch, TABLE_REACH,
        "Each five-bit residue. No visit without both an eligible declared span and a shader reach. Remaining bytes translate the u32 reach cut; beyond u32::MAX the entire reach field fits.",
        reach_classes, reach_cases, |(stride, records, len, residue, reach)| {
        let mut plan = Plan {
            resources: vec![
                Resource {
                    proven_extent: reach,
                    ..table(vec![Prov::Const(WORDS as u32), Prov::Const(0)])
                },
                Resource {
                    scalar: true,
                    ..resource(ResKind::Buffer, strided_vsharp(WORDS, stride, records))
                },
            ],
            ..Default::default()
        };
        plan.table_siblings.push((1, BackingReach::End(0)));
        plan.table_grids.insert(4, residue);
        plan.table_backings.push((0, 1, 0));
        let bindings = RecordedBindings::new(&plan);
        let _ = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ());
        reach.filter(|_| len >= TABLE_ROW_BYTES)
            .map(|reach| u64::from(reach) <= len - u64::from(residue))
    });

    let mut plan = Plan {
        resources: vec![
            Resource {
                proven_extent: Some(32),
                ..table(vec![Prov::Const(WORDS as u32), Prov::Const(0)])
            },
            resource(ResKind::Buffer, vsharp(WORDS, 64)),
        ],
        ..Default::default()
    };
    plan.table_grids.insert(4, 4);
    plan.table_siblings.push((1, BackingReach::End(0)));
    plan.table_backings.push((0, 1, u32::MAX));
    let bindings = RecordedBindings::new(&plan);
    let src = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
    src.include_backing_with(&mut TableBackings::new(&plan), &plan, 0, watch);

    for (words, code, reader) in [
        (vec![Prov::Const(1)], 0, &guest),
        (
            vec![Prov::PtrLo(Ptr::Pc(0), 1), Prov::PtrHi(Ptr::Pc(0), 1)],
            ranges::GUEST_END - 1,
            &guest,
        ),
        (
            vec![Prov::Mem(Ptr::Pc(WORDS + 128), 0), Prov::Const(0)],
            0,
            &tainted,
        ),
    ] {
        let mut plan = Plan {
            resources: vec![table(words)],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
        let bindings = RecordedBindings::new(&plan);
        assert!(compute::table_source(reader, &plan, 0, &bindings, &[], code, &mut ()).is_err());
    }

    // Guest canonical decoding precedes this decision. The resolved base
    // is below GUEST_END and the bias is a u32. Thus addition has no u64
    // wrap and the legal bias interval ends at GUEST_END - base - 1.
    let pointer_cases = windows(
        ranges::GUEST_END - 1,
        &[ranges::GUEST_END - DWORD_MAX, ranges::GUEST_END - 1],
    )
    .into_iter()
    .flat_map(|base| {
        let cut = ranges::GUEST_END - base;
        windows(u64::from(u32::MAX), &[cut - 1, cut])
            .into_iter()
            .map(move |bias| (base, bias))
    });
    partitions.prove(watch, BIASED_POINTER,
        "A 48-bit resolved base and u32 bias cannot overflow u64. The cut GUEST_END - base is outside the bias field or splits it into below, equal and above.",
        window_endpoints(ranges::GUEST_END - 1, [ranges::GUEST_END - DWORD_MAX, ranges::GUEST_END - 1])
            .into_iter().map(|base| {
                let cut = ranges::GUEST_END - base;
                window_endpoints(DWORD_MAX, [cut - 1, cut]).len()
            }).sum(),
        pointer_cases, |(base, bias)| {
        let ptr = Ptr::Pc(0);
        let words = vec![
            Prov::PtrLo(ptr.clone(), bias as u32),
            Prov::PtrHi(ptr, bias as u32),
        ];
        let mut plan = Plan {
            resources: vec![Resource {
                proven_extent: Some(32),
                ..table(words)
            }],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
        let bindings = RecordedBindings::new(&plan);
        let _ = compute::table_source(&guest, &plan, 0, &bindings, &[], base, &mut ());
        Some(base + bias < ranges::GUEST_END)
    });

    // A V# declaration is checked before applying the residue. The span
    // is checked after applying it. Floor division by 32 means there is
    // exactly one capacity boundary at the start of the next whole row.
    let over = TABLE_ROW_BYTES * (u64::from(rdna::translate::IMAGE_TABLE_MAX) + 1);
    let length_cases = || {
        (0..TABLE_ROW_BYTES as u8).flat_map(|residue| {
            let shift = u64::from(residue);
            // Direct V#, pointer plus independent V#, pointer plus shader
            // reach, and pointer with both. A supplied shader reach is
            // already post-residue; the declared span is pre-residue.
            [
                TableSpan::Descriptor,
                TableSpan::IndependentView,
                TableSpan::Shader,
                TableSpan::ShaderInView,
            ]
            .into_iter()
            .flat_map(move |source| {
                let from_declaration =
                    matches!(source, TableSpan::Descriptor | TableSpan::IndependentView);
                let deducted = if from_declaration { shift } else { 0 };
                windows(
                    DWORD_MAX,
                    &[TABLE_ROW_BYTES, deducted + TABLE_ROW_BYTES, deducted + over],
                )
                .into_iter()
                .map(|len| (0, len as u32))
                .chain(from_declaration.then_some((0x3fff, u32::MAX)))
                .map(move |(stride, records)| (source, residue, stride, records))
            })
        })
    };
    for decision in [DECLARED_ROW, REMAINING_ROW, TABLE_CAPACITY] {
        partitions.prove(watch, decision,
            "Every source of bytes and every five-bit residue. Cuts are one declared row, one remaining row and the first byte of the first excess row; spans above u32::MAX are all above capacity.",
            2 * (TABLE_ROW_BYTES as usize * 6 + 7 + 8 + (TABLE_ROW_BYTES as usize - 2) * 9),
            length_cases(), |(source, residue, stride, records)| {
            let declaration = strided_vsharp(WORDS, stride, records);
            let len = u64::from(stride.max(1)) * u64::from(records);
            let residue = u64::from(residue);
            let mut table = if source == TableSpan::Descriptor {
                table(declaration.clone())
            } else {
                table(vec![Prov::Const(WORDS as u32), Prov::Const(0)])
            };
            // An independently resolved target must contain the pointer.
            // Length zero cannot supply one. Bound the mixed case with an
            // independent span long enough for the reach and residue.
            let backing = match source {
                TableSpan::IndependentView if len != 0 => Some(declaration),
                TableSpan::ShaderInView => Some(strided_vsharp(WORDS, 2, u32::MAX)),
                _ => None,
            };
            let (declared, left) = match source {
                TableSpan::Descriptor => (Some(len), len.saturating_sub(residue)),
                TableSpan::IndependentView => ((len != 0).then_some(len), len.saturating_sub(residue)),
                TableSpan::Shader => {
                    table.proven_extent = Some(records);
                    (None, len)
                }
                TableSpan::ShaderInView => {
                    table.proven_extent = Some(records);
                    (Some(2 * DWORD_MAX), len)
                }
            };
            let reaches_count = (source != TableSpan::IndependentView || len != 0)
                && declared.is_none_or(|len| len >= TABLE_ROW_BYTES);
            let mut plan = Plan {
                resources: vec![table],
                ..Default::default()
            };
            if let Some(dwords) = backing {
                plan.resources.push(Resource { scalar: true, ..resource(ResKind::Buffer, dwords) });
            }
            plan.table_grids.insert(4, residue as u8);
            let bindings = RecordedBindings::new(&plan);
            let actual = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ());
            assert_eq!(actual.is_ok(), reaches_count && (TABLE_ROW_BYTES..over).contains(&left));
            match decision {
                DECLARED_ROW => declared.map(|bytes| bytes >= TABLE_ROW_BYTES),
                REMAINING_ROW => reaches_count.then_some(left >= TABLE_ROW_BYTES),
                TABLE_CAPACITY => (reaches_count && left >= TABLE_ROW_BYTES).then_some(left < over),
                _ => unreachable!(),
            }
        });
    }

    // Once there is room for one more dereference, only the unsigned
    // dword conversion affects the offset decision.
    let depth_cases = (0..=rdna::kernels::RESOLVE_MAX_OPS + 1).flat_map(|depth| {
        windows(u64::MAX, &[u64::from(u32::MAX), 1 << 32])
            .into_iter()
            .map(move |off| (depth, off))
    });
    partitions.prove(watch, CHAIN_OFFSET,
        "A full resolver chain blocks the offset decision. On every shorter chain, offset fits exactly when its upper u32 is zero.",
        (rdna::kernels::RESOLVE_MAX_OPS + 2) * 5, depth_cases, |(depth, off)| {
        use crate::gpu::native_frame::resolve::{Chain, Op};
        let chain = Chain {
            base: WORDS,
            ops: vec![Op::Deref32(0); depth],
        };
        let has_room = depth < rdna::kernels::RESOLVE_MAX_OPS;
        let offset_fits = off < 1 << 32;
        assert_eq!(
            compute::table_chain_word(&chain, off, watch).is_ok(),
            has_room && offset_fits
        );
        has_room.then_some(offset_fits)
    });

    // The analysed byte residue has 32 possible values. The sibling
    // bias passes through u32::MAX - residue, inclusive, for each one.
    let bias_cases = (0..32u32).flat_map(|residue| {
        windows(u64::from(u32::MAX), &[u64::from(u32::MAX - residue) + 1])
            .into_iter()
            .map(move |bias| (residue, bias))
    });
    partitions.prove(watch, BACKING_BIAS,
        "For each of the 32 residues, the checked u32 add cuts the entire bias field after u32::MAX - residue.",
        2 + 3 + 30 * 4, bias_cases, |(residue, bias)| {
        let mut plan = Plan {
            resources: vec![
                Resource {
                    proven_extent: Some(32),
                    ..table(vec![Prov::Const(WORDS as u32), Prov::Const(0)])
                },
                resource(ResKind::Buffer, vsharp(WORDS, 96)),
            ],
            ..Default::default()
        };
        plan.table_grids.insert(4, residue as u8);
        plan.table_siblings.push((1, BackingReach::End(0)));
        plan.table_backings.push((0, 1, bias as u32));
        let bindings = RecordedBindings::new(&plan);
        let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
        source.include_backing_with(&mut TableBackings::new(&plan), &plan, 0, watch);
        Some(bias + u64::from(residue) <= u64::from(u32::MAX))
    });
    row_domains(watch, partitions);
    swizzled_extent(watch, partitions);
}

fn check_cpu_table<const OBSERVE: bool>(
    watch: impl Watch,
    candidate: [u32; 8],
    first: Option<[u32; 8]>,
    spec: ResSpec,
) -> bool {
    let stale = RangeSet::default();
    let mut memory = Memory::new();
    let n = if let Some(first) = first {
        memory.put(WORDS, &first);
        2
    } else {
        1
    };
    memory.put(WORDS + TABLE_ROW_BYTES * (n - 1), &candidate);
    let guest = GuestReader::<OBSERVE, _> {
        arena: &memory,
        stale: &stale,
        unrun: None,
        blanket: false,
        log: None,
        sub: None,
        lax: None,
        watch,
    };
    let mut plan = Plan {
        resources: vec![table(vsharp(WORDS, (TABLE_ROW_BYTES * n) as u32))],
        ..Default::default()
    };
    plan.table_grids.insert(4, 0);
    let bindings = RecordedBindings::new(&plan);
    let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
    let result = compute::read_table_with_offer(&guest, source, false, Some(spec), || {
        Some(test_offer(n as u32))
    });
    let Ok(TableRead::Cpu(rows, gaps)) = result else {
        panic!("complete CPU table row")
    };
    assert!(gaps.is_empty());
    rows.last().unwrap().is_some()
}

fn row_domains(watch: &DecisionWatch<'_, '_>, partitions: &mut Partitions) {
    let stale = RangeSet::default();
    let d2 = ResSpec::Image {
        dim: ImageDim::D2,
        class: NumClass::Float,
        depth: false,
    };
    let row = |format: u32, ty: u32, depth: u32| [1, format << 20, 0, ty << 28, depth - 1, 0, 0, 0];
    let check = |candidate: [u32; 8], first: Option<[u32; 8]>, spec: ResSpec| {
        let n = if first.is_some() { 2 } else { 1 };
        watch.probe_row.set(Some(n - 1));
        let result = check_cpu_table::<true>(watch, candidate, first, spec);
        watch.probe_row.set(None);
        result
    };

    // ISA Table 45 gives all nine FORMAT bits. The descriptor does not
    // encode an offer. For each encoding the row must follow the native
    // format resolver under the very same immutable device facts.
    let format_cases = [false, true].into_iter().flat_map(|extensions| {
        [false, true].into_iter().flat_map(move |strict| {
            (0..1u32 << TS_FORMAT_BITS).map(move |format| (extensions, strict, format))
        })
    });
    let mut offered_formats = [[[false; 1 << TS_FORMAT_BITS]; 2]; 2];
    partitions.prove(watch, ROW_FORMAT,
        "Enumerate all Table 45 FORMAT encodings. A complete non-null row sees only resolved, refused or unobserved, irrespective of why a device candidate passed or failed.",
        4 << TS_FORMAT_BITS, format_cases, |(extensions, strict, format)| {
        let covered = &mut offered_formats[usize::from(extensions)][usize::from(strict)][format as usize];
        assert!(!std::mem::replace(covered, true), "duplicate FORMAT class");
        // The no-report unit-test resolver offers every feature. The
        // explicit empty feature map drives the extension refusals.
        if format == 0 {
            vkformat::made_up_device((!extensions).then(|| (true, Default::default())));
        }
        let available = vkformat::resolve(format as u16).is_ok();
        let candidate = row(format, 9, 1);
        let accepted = if strict {
            // OBSERVE=false still has to reach the very same marker.
            check_cpu_table::<false>(watch, candidate, None, d2)
        } else {
            check(candidate, None, d2)
        };
        assert_eq!(accepted, available, "format {format}, strict {strict}");
        assert_eq!(accepted, check_cpu_table::<false>((), candidate, None, d2));
        Some(available)
    });
    assert!(offered_formats.into_iter().flatten().flatten().all(|covered| covered));
    for production in [false, true] {
        let mut null = row(56, 9, 1);
        null[0] = 0;
        let (accepted, marked) = watch.sample(ROW_FORMAT, || {
            if production {
                check_cpu_table::<false>(watch, null, None, d2)
            } else {
                check(null, None, d2)
            }
        });
        assert!(!accepted);
        assert_eq!(marked, 0, "a null T# must not decide format");
    }

    // These are every TYPE class and both cube layer-count classes
    // (ISA Table 45). Carry each possible first usable dimension as well
    // as absence into the actual row traversal.
    let dimension = |ty, depth| match ty {
        8 => Some(ImageDim::D1),
        9 => Some(ImageDim::D2),
        10 => Some(ImageDim::D3),
        11 if depth <= 6 => Some(ImageDim::Cube),
        11 => Some(ImageDim::CubeArray),
        12 => Some(ImageDim::D1Array),
        13 => Some(ImageDim::D2Array),
        14 => Some(ImageDim::D2Msaa),
        15 => Some(ImageDim::D2MsaaArray),
        _ => None,
    };
    let row_forms = || {
        (0..1u32 << TS_TYPE_BITS).flat_map(|ty| {
            // DEPTH encodes layers - 1. Six layers is the last cube.
            windows((1 << TS_DEPTH_BITS) - 1, &[6])
                .into_iter()
                .map(move |raw_depth| (ty, 1 + raw_depth as u32))
        })
    };
    let mut first_rows = vec![(None, None)];
    for (ty, depth) in row_forms() {
        let dim = dimension(ty, depth);
        if first_rows.iter().all(|&(seen, _)| dim != seen) {
            first_rows.push((dim, Some((ty, depth))));
        }
    }
    let dimension_cases = row_forms()
        .flat_map(|(ty, depth)| first_rows.iter().map(move |&(_, first)| (ty, depth, first)));
    partitions.prove(
        watch,
        ROW_DIMENSION,
        "Every four-bit TYPE and both intervals of 13-bit DEPTH at the cube cut. Cross their decoded dimensions with no first row or every possible first dimension.",
        (4 << TS_TYPE_BITS) * 10,
        dimension_cases,
        |(ty, depth, first)| {
            let dim = dimension(ty, depth);
            let fits = dim.is_some() && first.is_none_or(|(ty, depth)| dimension(ty, depth) == dim);
            assert_eq!(
                check(
                    row(56, ty, depth),
                    first.map(|(ty, depth)| row(56, ty, depth)),
                    d2
                ),
                fits
            );
            Some(fits)
        },
    );

    // The spec guard reads the dimension and number class decoded from the
    // T#. Use every TYPE/depth class and the complete FORMAT field. The
    // store's finite image dimensions, classes and depth flags are crossed
    // with each resulting shape. Non-image specs all fail the kind test.
    let dimensions = [
        ImageDim::D1,
        ImageDim::D2,
        ImageDim::D3,
        ImageDim::Cube,
        ImageDim::D1Array,
        ImageDim::D2Array,
        ImageDim::D2Msaa,
        ImageDim::D2MsaaArray,
        ImageDim::CubeArray,
        ImageDim::D3OrD2,
    ];
    let specs = dimensions
        .into_iter()
        .flat_map(|dim| {
            [
                NumClass::Float,
                NumClass::Sint,
                NumClass::Uint,
                NumClass::Any,
            ]
            .into_iter()
            .flat_map(move |class| [false, true].map(|depth| ResSpec::Image { dim, class, depth }))
        })
        .chain([
            ResSpec::Global,
            ResSpec::Sampler,
            ResSpec::Buffer {
                format: 0,
                dst_sel: 0,
            },
        ])
        .collect::<Vec<_>>();
    let mut formats_by_class = Vec::new();
    for raw_format in 0..1u32 << TS_FORMAT_BITS {
        // VkFormat's kind table maps FORMAT to a number class or a named
        // refusal without reading any other T# field. Group equal results.
        let class = compute::image_num_class(raw_format as u16);
        if !formats_by_class.iter().any(|&(seen, _)| seen == class) {
            formats_by_class.push((class, raw_format));
        }
    }
    let formats = formats_by_class
        .iter()
        .map(|&(_, format)| format)
        .collect::<Vec<_>>();
    let spec_cases = row_forms().flat_map(|(ty, depth)| {
        formats
            .iter()
            .copied()
            .flat_map(|format| {
                specs
                    .iter()
                    .copied()
                    .map(move |want| (ty, depth, format, want))
            })
            .collect::<Vec<_>>()
    });
    partitions.prove(watch, ROW_SPEC,
        "TYPE and DEPTH classes exhaust row dimensions. Scan every FORMAT and partition by its decoded number class or refusal. Cross with every stored image spec and the other resource kinds.",
        (4 << TS_TYPE_BITS) * specs.len() * formats_by_class.len(),
        spec_cases, |(ty, depth, format, want)| {
        let t = Tsharp::decode(&row(format, ty, depth));
        let expected = match (
            dimension(ty, depth),
            compute::image_num_class(format as u16),
            want,
        ) {
            (Some(have), Ok(kind), ResSpec::Image { dim, class, .. }) => {
                let shape_fits =
                    have == dim || (have == ImageDim::Cube && dim == ImageDim::CubeArray);
                shape_fits && (class == kind || class == NumClass::Any)
            }
            _ => false,
        };
        let result = watch.under_predicate(TABLE_READER, || compute::table_entry_spec(&t, want, watch));
        assert_eq!(result.is_ok(), expected, "{ty} {depth} {format} {want:?}");
        assert_eq!(result, compute::table_entry_spec(&t, want, ()));
        Some(expected)
    });

    // The replay row report traverses the same shared spec branch. The
    // underlying candidate list keeps the row for the binding consumer.
    for (want, edge) in [(d2, 0b10), (ResSpec::Sampler, 0b01)] {
        let (candidate, taken) = watch.sample(ROW_SPEC, || check(row(56, 9, 1), None, want));
        assert!(candidate);
        assert_eq!(taken, edge);
    }

    // Dropping one CPU dword refuses that position; all seven siblings
    // still run their reads. When a run-all writer supplied a value, the
    // same predicate uses that tainted value, including FORMAT and TYPE.
    for omitted in 0..8 {
        let mut memory = Memory::new();
        let words = row(56, 9, 1);
        for (i, &word) in words.iter().enumerate() {
            if i != omitted {
                memory.put(WORDS + 4 * i as u64, &[word]);
            }
        }
        let guest = GuestReader::<true, _> {
            arena: &memory,
            stale: &stale,
            unrun: None,
            blanket: false,
            log: None,
            sub: None,
            lax: None,
            watch,
        };
        let mut plan = Plan {
            resources: vec![table(vsharp(WORDS, 32))],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
        let bindings = RecordedBindings::new(&plan);
        let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
        let (result, marked) = watch.sample(ROW_FORMAT, || {
            compute::read_table_with_offer(&guest, source, false, Some(d2), || Some(test_offer(1)))
        });
        assert_eq!(
            marked,
            if omitted == 1 { 0b11 } else { 0 },
            "only an absent FORMAT dword runs the shadow admission checks"
        );
        assert!(
            matches!(result, Ok(TableRead::Cpu(rows, gaps)) if rows[0].is_none() && gaps.len() == 1)
        );
    }
    let mut memory = Memory::new();
    memory.put(WORDS, &row(56, 9, 1));
    let mut writers = Unrun {
        run_all: true,
        cmd: 1,
        ..Unrun::default()
    };
    let written = WORDS + 4;
    writers.note(GuestRange {
        base: written,
        len: 4,
    });
    let lax = RefCell::default();
    let guest = GuestReader::<true, _> {
        arena: &memory,
        stale: &stale,
        unrun: Some(BookRef::Plain(&writers)),
        blanket: true,
        log: None,
        sub: None,
        lax: Some(&lax),
        watch,
    };
    let mut plan = Plan {
        resources: vec![table(vsharp(WORDS, 32))],
        ..Default::default()
    };
    plan.table_grids.insert(4, 0);
    let bindings = RecordedBindings::new(&plan);
    let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
    let result =
        compute::read_table_with_offer(&guest, source, false, Some(d2), || Some(test_offer(1)));
    assert!(
        matches!(result, Ok(TableRead::Cpu(rows, gaps)) if rows[0].is_some_and(|t| t.format == 56) && gaps.is_empty())
    );
    assert!(
        lax.borrow()
            .contains(&(written, compute::refusal::UNRUN_WRITER_READ))
    );
}

#[test]
fn missing_table_format_writer_uses_both_shared_admission_edges() {
    use super::super::super::{Rule, template_for};

    let _audit = DecisionAudit::begin();
    let _device = FormatOffer::empty_extension_features();
    let mut plan = Plan {
        resources: vec![table(vsharp(WORDS, 64))],
        ..Default::default()
    };
    plan.table_grids.insert(4, 0);
    let bindings = RecordedBindings::new(&plan);
    let format_addr = WORDS + 4;
    let mut writers = Unrun { run_all: true, cmd: 1, ..Unrun::default() };
    writers.note(GuestRange { base: format_addr, len: 4 });
    for extensions in [false, true] {
        vkformat::made_up_device((!extensions).then(|| (true, Default::default())));
        for on_device in [false, true] {
            let mut stale = RangeSet::default();
            if on_device {
                stale.add(WORDS + 28, WORDS + 32);
            }
            for (missing_writer, sample) in [
                (true, None), (true, Some(56u16)), (true, Some(511)), (false, Some(56)),
            ] {
                let format = sample.unwrap_or(56);
                let mut memory = Memory::new();
                memory.put(WORDS, &[1, u32::from(format) << 20, 0, 9 << 28, 0, 0, 0, 0]);
                // A later D3 row is usable only when the D2 row did not
                // establish the dimension. Its own FORMAT word is known.
                memory.put(WORDS + 32, &[2, 56 << 20, 0, 10 << 28, 0, 0, 0, 0]);
                let mut scope = Scope::default();
                let capture = Capture::new(AT, &mut scope, 11);
                let lax = RefCell::default();
                let guest = GuestReader::<true, _> {
                    arena: &memory,
                    stale: &stale,
                    unrun: missing_writer.then_some(BookRef::Plain(&writers)),
                    blanket: true,
                    log: None,
                    sub: None,
                    lax: sample.is_some().then_some(&lax),
                    watch: &capture,
                };
                let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
                let result = compute::read_table_with_offer(&guest, source, true, None, || Some(test_offer(2)));
                let offered = vkformat::resolve(format).is_ok();
                if sample.is_none() {
                    assert!(matches!(result, Err(why) if why.verdict == compute::refusal::UNRUN_WRITER_READ));
                } else if on_device {
                    assert!(matches!(result, Ok(TableRead::Device(rows)) if rows.len() == 2));
                } else {
                    assert!(matches!(result, Ok(TableRead::Cpu(rows, gaps)) if gaps.is_empty()
                        && rows[0].is_some() == offered && rows[1].is_none() == offered));
                }

                let checks = &scope.checks[&AT];
                let row_checks = |row, rule| checks.iter().filter(move |check| {
                    check.rule == Rule::Range(rule) && check.site.is_some_and(|site| site.row == Some(row))
                });
                if !on_device && missing_writer {
                    for row in [0, 1] {
                        let usable = row_checks(row, R::TableRowUsable).map(|check| check.outcome).collect::<Vec<_>>();
                        assert_eq!(usable, [Outcome::Unresolved("table_row_inputs_unproved")]);
                        assert!(row_checks(row, R::TableSelection).any(|check| {
                            check.reason == Some("table_slot_requires_usable_descriptor_and_nonzero_registered_view")
                        }));
                    }
                    assert!(row_checks(1, R::TableRowDim).any(|check| {
                        check.outcome == Outcome::Unresolved("earlier_table_row_format_unproved")
                    }));
                } else if !on_device {
                    assert!(row_checks(1, R::TableRowDim).any(|check| check.outcome == Outcome::Exact(false)));
                }

                let mut masks = BTreeMap::new();
                let mut hits = [0u8; 1 << TS_FORMAT_BITS];
                let mut exact = 0;
                for check in row_checks(0, R::TableRowFormat) {
                    assert_eq!(check.site.unwrap().predicate, Some(ROW_FORMAT.owner));
                    match check.outcome {
                        Outcome::Selector { taken, route } => {
                            assert_eq!(route, ROW_FORMAT.branch);
                            assert_eq!(check.reason, Some("decisive_table_visit"));
                            let encoding = check.value.unwrap() as u16;
                            assert_eq!(taken, vkformat::resolve(encoding).is_ok(), "FORMAT {encoding}");
                            hits[usize::from(encoding)] += 1;
                        }
                        Outcome::Finite { encodings: 64, pass_bits } => {
                            assert!(check.assumption.is_none());
                            let base = u16::from(check.part) * 64;
                            assert_eq!(check.value, Some(u64::from(base)));
                            assert!(masks.insert(base, pass_bits).is_none());
                            let label = match pass_bits {
                                0 => "FAILS-FOR-ALL",
                                u64::MAX => "PASSES-FOR-ALL",
                                _ => "DEPENDS",
                            };
                            assert!(template_for(check.outcome, "-").contains(&format!("outcome={label} ")));
                        }
                        Outcome::Exact(pass) => {
                            assert_eq!(check.value, sample.map(u64::from));
                            assert_eq!(pass, offered);
                            assert_eq!(check.assumption, missing_writer.then_some("skipped_writers_leave_this_dword_unchanged"));
                            exact += 1;
                        }
                        other => panic!("unexpected FORMAT outcome: {other:?}"),
                    }
                }

                assert_eq!(exact, usize::from(sample.is_some()));
                assert_eq!(masks.len(), if missing_writer { 8 } else { 0 });
                for (encoding, hits) in hits.into_iter().enumerate() {
                    let encoding = encoding as u16;
                    let sampled_cpu_row = !on_device && sample == Some(encoding);
                    assert_eq!(hits, u8::from(missing_writer) + u8::from(sampled_cpu_row), "FORMAT {encoding}");
                    if missing_writer {
                        let mask = masks[&(encoding / 64 * 64)];
                        assert_eq!(mask & (1 << (encoding % 64)) != 0, vkformat::resolve(encoding).is_ok(), "FORMAT {encoding}");
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Swizzle {
    swizzled: bool,
    add_tid: bool,
    wave64: bool,
    group: u64,
    stride: u64,
    select: u32,
}

// RDNA 2 ISA §8.1.5 and Tables 33–37. INDEX_STRIDE has four
// encodings, STRIDE has 14 bits, and element size is fixed at 4 bytes.
const STRIDE_BITS: u32 = 14;
const INDEX_STRIDE_BITS: u32 = 2;
const ELEMENT_BYTES: u64 = 4;
const SWIZZLE_GROUPS: [u64; 1 << INDEX_STRIDE_BITS] = [8, 16, 32, 64];
const INDEX_MODES: [(bool, bool); 3] = [(false, false), (true, false), (true, true)];
const OOB_MODES: u32 = 4;
const STRIDE_VALUES: u64 = 1 << STRIDE_BITS;
const SWIZZLE_COVER: &str = "Each OOB_SELECT, every legal STRIDE, every INDEX_STRIDE and each effective index residue in consecutive groups, with ADD_TID off or on at either wave width. A group step adds INDEX_STRIDE * STRIDE; an offset stripe step adds INDEX_STRIDE * 4. For linear ADD_TID the byte end is affine in the effective index and INDEX_STRIDE is unused.";

impl Swizzle {
    fn descriptor(self, group_code: u32, count: u64) -> Vsharp {
        Vsharp::decode(&[
            WORDS as u32,
            (u32::from(self.swizzled) << 31) | ((self.stride as u32) << 16),
            count as u32,
            (self.select << 28) | (1 << 24) | (group_code << 21) | (u32::from(self.add_tid) << 23),
        ])
    }

    fn index(self, index: u32) -> u64 {
        u64::from(index)
            + match (self.add_tid, self.wave64) {
                (false, _) => 0,
                (true, false) => 31,
                (true, true) => 63,
            }
    }

    // RDNA 2 ISA §8.1.5, Swizzled Buffer Addressing. Lay out a group of
    // records as stripes of one dword from every record. Compute the
    // address of the final byte, then advance one byte for the extent.
    // SGPR offset shifts the address after swizzling.
    fn end(self, index: u64, bytes: u64, scalar: u64) -> u64 {
        if !self.swizzled {
            return scalar + self.stride * index + bytes;
        }
        let group_start = (index - index % self.group) * self.stride;
        let stripe = bytes.saturating_sub(1) / ELEMENT_BYTES;
        let stripe_start = stripe * ELEMENT_BYTES * self.group;
        let element_start = (index % self.group) * ELEMENT_BYTES;
        scalar + group_start + stripe_start + element_start + ELEMENT_BYTES
    }

    fn expected(
        self,
        count: u64,
        reach: Option<(u32, u32, u32)>,
    ) -> Result<Option<u64>, &'static str> {
        // (Every stride follows the 8.1.5 formula as written, and NumRecords of a linear ADD_TID V# under select 3 is in bytes, Table 33.)
        if count == 0 || (self.select == 0 && self.stride == 0) {
            return Ok(Some(0));
        }
        // Table 35 supplies the index and offset limits. For select 0
        // a permitted start offset can carry up to 16 bytes of payload.
        let reach = reach.map(|(index, vector, scalar)| {
            (self.index(index), u64::from(vector), u64::from(scalar))
        });
        match (self.select, reach) {
            (0, None) => Ok(Some(self.end(count - 1, self.stride - 1 + 16, 0))),
            (0, Some((index, vector, scalar))) => Ok(Some(self.end(
                index.min(count - 1),
                vector.min(self.stride - 1 + 16),
                scalar,
            ))),
            (1, Some((index, vector, scalar))) => {
                Ok(Some(self.end(index.min(count - 1), vector, scalar)))
            }
            (2, Some((index, vector, scalar))) => Ok(Some(self.end(index, vector, scalar))),
            (1 | 2, None) => Ok(None),
            (3, Some((index, vector, scalar))) => {
                // Table 35 select 3 is checked by the translated access at the end of the access (`ADDR_OFFSET_END_CHECKED`): a swizzled
                // strided V# checks the index against NumRecords and the offset plus payload against the stride (rule A), any other V# the
                // offset plus payload against NumRecords (bytes, reduced by the SGPR offset; rule B, no index check). The bytes bound are the
                // reach clipped by the V#'s own limit.
                if self.swizzled && self.stride != 0 {
                    Ok(Some(self.end(index.min(count - 1), vector.min(self.stride), scalar)))
                } else {
                    Ok(Some(self.end(index, vector.min(count.saturating_sub(scalar)), scalar)))
                }
            }
            // (No proof of the reach: the arena run behind the base, a lane past it names itself.)
            (3, None) => Ok(None),
            _ => unreachable!(),
        }
    }
}

fn swizzled_extent(watch: &DecisionWatch<'_, '_>, partitions: &mut Partitions) {
    let modes = (0..OOB_MODES).flat_map(|select| {
        SWIZZLE_GROUPS.into_iter().enumerate().map(move |(code, group)| (select, code as u32, group))
    });
    // Table 35 selects the effective operands. Force the index clamp in
    // modes 0 and 1, bound only the vector reach in mode 0, and supply the
    // smallest passing count in mode 3. The separate bounds cases below
    // cross each comparison with a changed input, including absent reach.
    let geometry = modes.clone().flat_map(|(select, code, group)| {
        INDEX_MODES.into_iter().enumerate().flat_map(move |(mode, (add_tid, wave64))| {
            (0..STRIDE_VALUES).step_by(ELEMENT_BYTES as usize).flat_map(move |stride| {
                let layout = Swizzle { swizzled: true, add_tid, wave64, group, stride, select };
                let tid = layout.index(0);
                let start = tid.div_ceil(group) * group;
                (start..start + 2 * group).map(move |index| {
                    let scalar = 4;
                    let vector = match select {
                        0 => stride + 16,
                        3 => stride,
                        _ => stride + ELEMENT_BYTES,
                    };
                    let count = match select {
                        0 | 1 => index + 1,
                        2 => 1,
                        _ => layout.end(index, vector, scalar).max(index + 1).max(vector + scalar),
                    };
                    let shader_index = index - tid + u64::from(select <= 1);
                    let reach = (shader_index as u32, vector as u32, scalar as u32);
                    (layout, code, count, Some(reach), Some((mode, start)))
                })
            })
        })
    });
    // With SWIZZLE_ENABLE clear and ADD_TID set, Table 37 gives the
    // linear expression stride * index + offset. The adjacent indices
    // check its slope for every stride; INDEX_STRIDE has no effect on
    // it. Test both wave widths, every encoding, and mode 3's refusal.
    let linear = modes.flat_map(|(select, code, group)| {
        [false, true].into_iter().flat_map(move |wave64| {
            (0..STRIDE_VALUES).flat_map(move |stride| {
                let layout = Swizzle { swizzled: false, add_tid: true, wave64, group, stride, select };
                [0, 1].map(|index| {
                    (layout, code, layout.index(1) + 1, Some((index, stride as u32 + 1, 4)), None)
                })
            })
        })
    });

    // The mode comparisons read: zero/nonzero count and stride, swizzle
    // and ADD_TID flags, optional finite reach, index below/at/above the
    // clamp, vector reach below/at/above the stride or payload limit,
    // and count below/at/above each of the select-3 bounds. Substitute
    // the actual operands in the cuts before partitioning the count.
    // Between cuts the comparisons are constant. The extent is affine
    // within each index group and offset stripe, so their quotient
    // changes translate the cuts and the remainder classes cover the
    // within-group/stripe terms. ADD_TID adds 0, 31 or 63 before this.
    let mut layouts = Vec::new();
    for (code, group) in SWIZZLE_GROUPS.into_iter().enumerate() {
        for select in 0..OOB_MODES {
            for wave64 in [false, true] {
                // For guard coverage, 0 is distinct. Nonzero stride
                // only affects legality modulo 4 and the translated cuts.
                let strides = (0..ELEMENT_BYTES).flat_map(|residue| {
                    [
                        residue,
                        ELEMENT_BYTES + residue,
                        STRIDE_VALUES - ELEMENT_BYTES + residue,
                    ]
                });
                for stride in strides {
                    for (swizzled, add_tid) in [(false, true), (true, false), (true, true)] {
                        let layout = Swizzle {
                            swizzled,
                            add_tid,
                            wave64,
                            group,
                            stride,
                            select,
                        };
                        layouts.push((layout, code as u32));
                    }
                }
            }
        }
    }
    let reach_axes = |layout: Swizzle| {
        let group = layout.group as u32;
        let stride = layout.stride as u32;
        let tid = layout.index(0) as u32;
        let next_group = (tid / group + 1) * group - tid;
        (
            [0, 1, 2, next_group - 1, next_group, next_group + 1, u32::MAX],
            [0, 1, 2, 3, 4, 5, stride.saturating_sub(1), stride, stride + 1,
                stride + 14, stride + 15, stride + 16, u32::MAX],
            [0, 1, u32::MAX],
        )
    };
    let count_cuts = |layout: Swizzle, reach| {
        let mut cuts = [1, 2, layout.group, layout.group + 1, 0, 0, 0, 0, 0, 0, 0];
        if let Some((index, vector, scalar)) = reach {
            let i = layout.index(index);
            let b = u64::from(vector);
            let s = u64::from(scalar);
            let end = layout.end(i, b, s);
            cuts[4..].copy_from_slice(&[i, i + 1, i + 2, end, end + 1, b + s, b + s + 1]);
        }
        cuts
    };
    assert_eq!(layouts.len(), SWIZZLE_GROUPS.len() * OOB_MODES as usize * 2 * 3 * 3 * ELEMENT_BYTES as usize);
    let mut bounds_count = 0;
    for &(layout, _) in &layouts {
        bounds_count += window_endpoints(DWORD_MAX, count_cuts(layout, None)).len();
        let (indices, vectors, scalars) = reach_axes(layout);
        for index in indices {
            for vector in vectors {
                for scalar in scalars {
                    bounds_count += window_endpoints(DWORD_MAX, count_cuts(layout, Some((index, vector, scalar)))).len();
                }
            }
        }
    }
    let geometry_count = OOB_MODES as usize * INDEX_MODES.len() * (STRIDE_VALUES / ELEMENT_BYTES) as usize
        * 2 * SWIZZLE_GROUPS.iter().sum::<u64>() as usize;
    let linear_count = OOB_MODES as usize * SWIZZLE_GROUPS.len() * 2 * STRIDE_VALUES as usize * 2;
    let bounds = layouts.into_iter().flat_map(|(layout, index_stride)| {
        let (indices, vectors, scalars) = reach_axes(layout);
        let mut case_list = Vec::new();
        for reach in std::iter::once(None).chain(
            indices.into_iter().flat_map(|index| vectors.into_iter()
                .flat_map(move |vector| scalars.map(|scalar| Some((index, vector, scalar))))),
        ) {
            for count in windows(DWORD_MAX, &count_cuts(layout, reach)) {
                case_list.push((layout, index_stride, count, reach, None));
            }
        }
        case_list
    });

    let mut res = resource(ResKind::Buffer, vec![]);
    let mut geometry_visits = std::array::from_fn::<_, { OOB_MODES as usize }, _>(|_| {
        INDEX_MODES.map(|_| vec![[[0u64; 2]; SWIZZLE_GROUPS.len()]; (STRIDE_VALUES / ELEMENT_BYTES) as usize])
    });
    partitions.prove_edges(
        watch,
        BYTE_EXTENT,
        SWIZZLE_COVER,
        geometry_count + linear_count + bounds_count,
        geometry.chain(linear).chain(bounds),
        |(layout, index_stride, count, reach, geometry)| {
            let v = layout.descriptor(index_stride, count);
            res.proven_extent = reach.map(|_| 32);
            (res.proven_index, res.proven_voffset, res.proven_soffset) = reach.unwrap_or_default();
            let actual = compute::buffer_range_watched(&v, &res, true, layout.wave64, watch);
            let expected = layout.expected(count, reach);
            assert_eq!(actual, expected, "{:?} {layout:?} reach {reach:?}", v.raw);
            if let Some((mode, start)) = geometry {
                let proof = reach.expect("geometry case has a finite reach");
                let index = if layout.select <= 1 { count - 1 } else { layout.index(proof.0) };
                geometry_visits[layout.select as usize][mode][(layout.stride / ELEMENT_BYTES) as usize]
                    [index_stride as usize][((index - start) / layout.group) as usize] |= 1 << (index % layout.group);
            }
            Some(expected.is_ok())
        },
        0b10,
    );
    // Independently require a bit for every residue in every legal
    // layout/stride pair, in two consecutive full groups for that ADD_TID.
    // A shortened fixture iterator must fail even if both edges still fire.
    for (select, modes) in geometry_visits.into_iter().enumerate() {
        for (mode, strides) in modes.into_iter().enumerate() {
            for (stride, groups) in strides.into_iter().enumerate() {
                for (index_stride, quotients) in groups.into_iter().enumerate() {
                    let group = SWIZZLE_GROUPS[index_stride];
                    let required = u64::MAX >> (64 - group);
                    for (quotient, covered) in quotients.into_iter().enumerate() {
                        let missing = required & !covered;
                        assert_eq!(
                            missing, 0,
                            "select {select}, index mode {mode}, stride {}, index stride {group}, group step {quotient}, missing residues {missing:#018x}\nCovering argument: {SWIZZLE_COVER}",
                            stride as u64 * ELEMENT_BYTES
                        );
                    }
                }
            }
        }
    }

    // A four-dword record in group 1, lane 2, second stripe, plus
    // eight scalar bytes ends at 128 + 8 + 32 + 4 + 8 = 180.
    let layout = Swizzle {
        swizzled: true,
        add_tid: false,
        wave64: false,
        group: 8,
        stride: 16,
        select: 2,
    };
    assert_eq!(layout.end(10, 8, 8), 180);
    let v = Vsharp::decode(&[WORDS as u32, (1 << 31) | (16 << 16), 16, 2 << 28]);
    res.proven_extent = Some(32);
    (res.proven_index, res.proven_voffset, res.proven_soffset) = (10, 8, 8);
    assert_eq!(compute::buffer_range(&v, &res, true, false), Ok(Some(180)));
    assert_eq!(
        compute::buffer_range_watched(&v, &res, false, true, watch),
        Err(crate::gpu::native_frame::fmtbuf::refusal::SWIZZLED_ADDRESSING)
    );

    // Table 37 CACHE_SWIZZLE changes the L0 cache bank, so it must not
    // change the byte extent or send a plain linear V# to this predicate.
    for select in 0..OOB_MODES {
        for code in 0..(1 << INDEX_STRIDE_BITS) {
            for (swizzled, add_tid) in [(false, false), (false, true), (true, false), (true, true)] {
                let layout = Swizzle { swizzled, add_tid, select, ..layout };
                let v = layout.descriptor(code, 128);
                let mut raw = v.raw;
                raw[1] |= 1 << 30;
                let cached = Vsharp::decode(&raw);
                assert!(cached.cache_swizzle());
                let original = compute::buffer_range(&v, &res, true, false);
                let (observed, edges) = watch.sample(BYTE_EXTENT, || {
                    compute::buffer_range_watched(&cached, &res, true, false, watch)
                });
                assert_eq!(observed, original);
                if !swizzled && !add_tid {
                    assert_eq!(edges, 0);
                    assert_eq!(observed, Ok(ranges::linear_bytes(&v, ranges::vector_access(&res))));
                }
            }
        }
    }
}

fn survey_predicates(watch: &DecisionWatch<'_, '_>, partitions: &mut Partitions) {
    let capture = watch.capture;
    with_table_witness_dispatch(|compute, cx, dispatch, regs, program| {
        compute.binding_ranges_for_dispatch(&AT, dispatch, program, regs, cx, capture);
        let wrong_program = program ^ 1;
        compute.binding_ranges_for_dispatch(&AT, dispatch, wrong_program, regs, cx, capture);
        compute.binding_ranges_for_dispatch(
            &AT,
            dispatch,
            program,
            &Regs::unwritten(),
            cx,
            capture,
        );

        let range = |base, len| GuestRange { base, len };
        let arena = Memory::new();
        let absent = Memory {
            resident: false,
            ..Memory::new()
        };
        assert!(
            compute
                .place_watched(&arena, range(WORDS, 32), true, capture)
                .is_ok()
        );
        assert!(
            compute
                .place_watched(&absent, range(WORDS, 32), true, capture)
                .is_err()
        );
        assert!(
            compute
                .place_watched(&arena, range(WORDS, 0), false, capture)
                .is_ok()
        );
        assert!(
            compute
                .place_watched(&arena, range(WORDS, 0), true, capture)
                .is_err()
        );
        assert!(
            compute
                .place_watched(&arena, range(WORDS, 1 << 29), true, capture)
                .is_err()
        );
        assert!(
            compute
                .place_watched(&arena, range(WORDS, 1 << 32), false, capture)
                .is_err()
        );

        // Normalize base and length by the guest aperture cut. For a
        // valid nonempty span, the storage route adds one device cap;
        // the shader's dword compare is reached only through that guard.
        // VUID-VkDescriptorBufferInfo-range-00342 and
        // VUID-VkWriteDescriptorSet-descriptorType-00333 apply to storage.
        let cap = 1 << 28; // The fixture's reported maxStorageBufferRange.
        let lengths = || {
            [false, true].into_iter().flat_map(|storage| {
                windows(u64::MAX, &[ranges::GUEST_END])
                    .into_iter()
                    .flat_map(move |base| {
                        let available = ranges::GUEST_END.saturating_sub(base);
                        windows(
                            u64::MAX,
                            &[
                                1,
                                available,
                                available + 1,
                                cap,
                                cap + 1,
                                DWORD_MAX,
                                DWORD_MAX + 1,
                            ],
                        )
                        .into_iter()
                        .map(move |len| (storage, base, len))
                    })
            })
        };
        for decision in [SHADER_LENGTH, STORAGE_LENGTH] {
            partitions.prove(watch, decision,
                "Lengths are u64. The guest span and empty length guard both decisions. A storage limit translates the first cut, and a passed storage check exposes the u32 length cut.",
                2 * window_endpoints(u64::MAX, [ranges::GUEST_END]).into_iter().map(|base| {
                    let available = ranges::GUEST_END.saturating_sub(base);
                    window_endpoints(u64::MAX, [1, available, available + 1, cap, cap + 1, DWORD_MAX, DWORD_MAX + 1]).len()
                }).sum::<usize>(),
                lengths(), |(storage, base, len)| {
                    let result = compute.place_watched(&arena, range(base, len), storage, watch);
                    let nonempty = base < ranges::GUEST_END && len != 0 && len <= ranges::GUEST_END - base;
                    let storage_fits = !storage || len <= cap;
                    let shader_fits = len <= DWORD_MAX;
                    if nonempty && base == 0 {
                        assert_eq!(result.is_ok(), storage_fits && shader_fits);
                    }
                    if decision == STORAGE_LENGTH {
                        nonempty.then_some(storage_fits)
                    } else {
                        (nonempty && storage_fits).then_some(shader_fits)
                    }
                });
        }

        let mut plan = Plan {
            resources: vec![
                resource(ResKind::Buffer, vsharp(WORDS, 32)),
                resource(ResKind::Buffer, vsharp(WORDS, 32)),
                resource(ResKind::Buffer, vec![Prov::Unknown; 4]),
                table(vsharp(WORDS, 32)),
                table(vec![Prov::Unknown; 2]),
                resource(ResKind::Buffer, vsharp(WORDS, 32)),
                resource(ResKind::Buffer, vsharp(WORDS, 32)),
                resource(ResKind::Buffer, vsharp(WORDS, 32)),
                resource(ResKind::Image, vec![Prov::Unknown; 8]),
                resource(
                    ResKind::Image,
                    [1, 56 << 20, 0, 9 << 28, 0, 0, 0, 0]
                        .into_iter()
                        .map(Prov::Const)
                        .collect(),
                ),
            ],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
        plan.resources[5].formatted = true;
        plan.resources[6].formatted = true;
        let slot = |res, format| ResSlot {
            res,
            binding: res + 1,
            spec: ResSpec::Buffer { format, dst_sel: 0 },
            unsupported: None,
            mips: false,
            address: false,
        };
        let slots = compute::ComputeSlots {
            sgpr: 0,
            res: vec![
                slot(0, 0),
                slot(1, rdna::translate::FORMAT_NATIVE),
                slot(5, rdna::translate::FORMAT_NATIVE),
                slot(6, 0),
                ResSlot {
                    spec: ResSpec::Global,
                    ..slot(7, 0)
                },
            ],
            watchdog: None,
            bindings: 9,
        };
        let mut evidence = Evidence::default();
        compute.survey_range_resources::<true>(
            &AT,
            regs,
            cx,
            &plan,
            &[],
            &[],
            Some(&slots),
            &Ok(FormatPlan::default()),
            0,
            0,
            Some(false),
            true,
            &mut Vec::new(),
            Some(&mut evidence),
            capture,
        );

        // The analysed bit selects either the raw or the native-format
        // stored buffer spec. An arbitrary different FORMAT, DST_SEL
        // or resource kind is a third equivalence class for equality.
        let native = rdna::translate::FORMAT_NATIVE;
        let spec_cases = [false, true].into_iter().flat_map(|formatted| {
            let native = u64::from(native);
            windows(u64::from(u8::MAX), &[1, native, native + 1])
                .into_iter()
                .flat_map(|format| {
                    windows(u64::from(u16::MAX), &[1])
                        .into_iter()
                        .map(move |dst_sel| ResSpec::Buffer {
                            format: format as u8,
                            dst_sel: dst_sel as u16,
                        })
                })
                .chain([
                    ResSpec::Global,
                    ResSpec::Sampler,
                    ResSpec::Image {
                        dim: ImageDim::D2,
                        class: NumClass::Float,
                        depth: false,
                    },
                ])
                .map(move |spec| (formatted, spec))
        });
        partitions.prove(watch, BUFFER_SPEC,
            "The shader bit chooses raw or native format. Cover both exact format equalities and their complement in u8, zero and nonzero DST_SEL in u16, and every other stored resource variant.",
            2 * (3 * window_endpoints(u64::from(u8::MAX), [1, u64::from(native), u64::from(native) + 1]).len() + 3),
            spec_cases, |(formatted, spec)| {
            let mut res = resource(ResKind::Buffer, vsharp(WORDS, 32));
            res.formatted = formatted;
            let plan = Plan {
                resources: vec![res],
                ..Default::default()
            };
            let slots = compute::ComputeSlots {
                res: vec![ResSlot { spec, ..slot(0, 0) }],
                sgpr: 0,
                watchdog: None,
                bindings: 2,
            };
            compute.survey_range_resources::<true>(
                &AT,
                regs,
                cx,
                &plan,
                &[],
                &[],
                Some(&slots),
                &Ok(FormatPlan::default()),
                0,
                0,
                Some(false),
                true,
                &mut Vec::new(),
                Some(&mut Evidence::default()),
                watch,
            );
            Some(
                spec == ResSpec::Buffer {
                    format: if formatted { native } else { 0 },
                    dst_sel: 0,
                },
            )
        });

        let source = WORDS + 128;
        let mut run_all_arena = Memory::new();
        run_all_arena.put(source, &[0x1234]);
        let mut writers = Unrun {
            cmd: 1,
            run_all: true,
            ..Unrun::default()
        };
        writers.note(range(source, 8));
        let mut run_all = Ctx::replay(
            Io {
                arena: &run_all_arena,
                rec: &mut *cx.io.rec,
                holes: &mut *cx.io.holes,
            },
            &mut *cx.images,
            cx.shaders,
            &mut writers,
        );
        let mut stand_in = Plan::default();
        for off in [0, 4] {
            let mut words = vsharp(WORDS, 32);
            words[0] = Prov::Mem(Ptr::Pc(source), off);
            stand_in.resources.push(resource(ResKind::Buffer, words));
        }
        compute.survey_range_resources::<true>(
            &AT,
            regs,
            &mut run_all,
            &stand_in,
            &[],
            &[],
            Some(&slots),
            &Ok(FormatPlan::default()),
            0,
            0,
            Some(false),
            true,
            &mut Vec::new(),
            Some(&mut Evidence::default()),
            capture,
        );

        let mut stale = RangeSet::default();
        stale.add(WORDS + 4, WORDS + 8);
        let load = ScalarLoad {
            ptr: Ptr::Pc(WORDS),
            offset: 0,
            dwords: 2,
        };
        let guest = GuestReader::<true, _> {
            arena: &arena,
            stale: &stale,
            unrun: None,
            blanket: false,
            log: None,
            sub: None,
            lax: None,
            watch: capture,
        };
        let cpu_load = ScalarLoad {
            ptr: Ptr::Pc(WORDS),
            offset: 0,
            dwords: 1,
        };
        survey::observe_dispatch_sgpr(&guest, &cpu_load, &[], 0);
        survey::observe_dispatch_sgpr(&guest, &load, &[], 0);
        survey::observe_dispatch_sgpr(
            &guest,
            &ScalarLoad {
                ptr: Ptr::Mem(Box::new(Ptr::Pc(WORDS)), 4),
                ..load
            },
            &[],
            0,
        );

        let fmt = Ok(FormatPlan {
            forms: vec![(0, Form::Texel)],
            texels: vec![TexelAccess {
                pc: 0,
                res: 0,
                store: false,
                class: NumClass::Float,
                comps: 1,
                idxen: true,
                offset: 0,
                dynamic: false,
                own_format: Some(1),
            }],
            ..Default::default()
        });
        // A bound format (the own format of the access): FORMAT 0 is an unbound V# and takes the null route (covdesc R1).
        let v = Vsharp::decode(&[WORDS as u32, 1 << 16, 32, 3 << 28 | 1 << 12]);
        for (features, addressed) in [(true, false), (false, true), (false, false)] {
            let placed = compute.place(&arena, range(WORDS, 32), false).unwrap();
            let supports = |_: vk::Format, _: vk::FormatFeatureFlags| features;
            compute.observe_texel_binding_with_offer(
                0,
                &v,
                placed,
                &fmt,
                None,
                Some(addressed),
                Some(&supports),
                capture,
            );
        }
    });
}
/// Keep one example of each real decision edge per row and part during
/// the exhaustive fixture loops. Preserve the original tainted words.
struct DecisionWatch<'a, 's> {
    capture: &'a Capture<'s>,
    producer: Cell<Option<&'static str>>,
    probe: Cell<Option<Decision>>,
    probe_edges: Cell<u8>,
    probe_row: Cell<Option<u64>>,
    row: Cell<Option<u64>>,
    seen: RefCell<BTreeSet<(&'static str, R, u8, &'static str, bool)>>,
}

impl DecisionWatch<'_, '_> {
    fn sample<T>(&self, decision: Decision, exercise: impl FnOnce() -> T) -> (T, u8) {
        assert!(self.probe.replace(Some(decision)).is_none());
        self.probe_edges.set(0);
        let expected = exercise();
        self.probe.set(None);
        (expected, self.probe_edges.get())
    }
}

#[test]
#[should_panic(expected = "2: expected 10, saw 00")]
fn table_partition_rejects_an_omitted_class_with_both_edges_present() {
    let _audit = DecisionAudit::begin();
    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    let watch = DecisionWatch {
        capture: &capture,
        producer: Cell::default(),
        probe: Cell::default(),
        probe_edges: Cell::default(),
        probe_row: Cell::default(),
        row: Cell::default(),
        seen: RefCell::default(),
    };
    // The two genuine visits below both reach the watched branch. An
    // encoding-only observation for the third required class cannot
    // substitute for reaching that branch with the third input.
    Partitions::default().prove(
        &watch,
        ROW_FORMAT,
        "The unsigned input is 0..=2; only zero fails.",
        3,
        0..=2u64,
        |input| {
            let pass = input != 0;
            watch.under_predicate(ROW_FORMAT.owner, || {
                if input == 2 {
                    (&watch).exact(ROW_FORMAT.rule, pass, Some(input));
                } else {
                    compute::decisive_table_visit(
                        &watch,
                        ROW_FORMAT.rule,
                        0,
                        ROW_FORMAT.branch,
                        pass,
                        Some(input),
                    );
                }
            });
            Some(pass)
        },
    );
}

#[test]
#[should_panic(expected = "fixture does not cover the required class inventory")]
fn wifrange_table_inventory_rejects_a_shortened_fixture_iterator() {
    let _audit = DecisionAudit::begin();
    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    let watch = DecisionWatch {
        capture: &capture,
        producer: Cell::default(),
        probe: Cell::default(),
        probe_edges: Cell::default(),
        probe_row: Cell::new(Some(0)),
        row: Cell::default(),
        seen: RefCell::default(),
    };
    let spec = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
    Partitions::default().prove(&watch, ROW_FORMAT,
        "The format field has nine bits, independently of the fixture driver.",
        1 << TS_FORMAT_BITS,
        (0..1u32 << TS_FORMAT_BITS).filter(|&format| format != 60),
        |format| {
            let row = [1, format << 20, 0, 9 << 28, 0, 0, 0, 0];
            let _ = check_cpu_table::<true>(&watch, row, None, spec);
            Some(vkformat::resolve(format as u16).is_ok())
        },
    );
}

impl Watch for &DecisionWatch<'_, '_> {
    const ENABLED: bool = true;

    fn row(self, row: u64) {
        self.row.set(Some(row));
        self.capture.row(row);
    }

    fn under_predicate<T>(self, producer: &'static str, f: impl FnOnce() -> T) -> T {
        let previous = self.producer.replace(Some(producer));
        let value = self.capture.under_predicate(producer, f);
        self.producer.set(previous);
        value
    }

    fn user_proven(self, index: usize) -> bool {
        self.capture.user_proven(index)
    }
    fn user_mask(self, mask: u32) {
        self.capture.user_mask(mask);
    }

    fn record(
        self,
        rule: R,
        part: u8,
        outcome: Outcome,
        value: Option<u64>,
        reason: Option<&'static str>,
    ) {
        match outcome {
            Outcome::Selector { taken, route } if reason == Some("decisive_table_visit") => {
                if let Some(producer) = self.producer.get() {
                    if part == 0
                        && self.probe.get() == Some(Decision::new(producer, rule, route))
                        && self
                            .probe_row
                            .get()
                            .is_none_or(|row| Some(row) == self.row.get())
                    {
                        self.probe_edges
                            .set(self.probe_edges.get() | (1 << u8::from(taken)));
                    }
                    if self
                        .seen
                        .borrow_mut()
                        .insert((producer, rule, part, route, taken))
                    {
                        self.capture.record(rule, part, outcome, value, reason);
                    }
                }
            }
            Outcome::TaintedWord(_) => self.capture.record(rule, part, outcome, value, reason),
            _ => {}
        }
    }
}

type Edges = BTreeMap<(&'static str, &'static str, &'static str, u8), (bool, bool)>;

fn observations(scope: &Scope) -> Edges {
    let mut rows = Edges::new();
    for check in scope.checks.values().flatten() {
        let Outcome::Selector { taken, route } = check.outcome else {
            continue;
        };
        if check.reason != Some("decisive_table_visit") {
            continue;
        }
        if let Some(producer) = check.site.and_then(|site| site.predicate) {
            let id = check.rule.metadata().0;
            let (pass, fail) = rows.entry((producer, id, route, check.part)).or_default();
            *pass |= taken;
            *fail |= !taken;
        }
    }
    rows
}

fn demonstrated(
    observed: &Edges,
    partitions: &Partitions,
    owner: &str,
    id: &str,
    mode: &str,
) -> bool {
    use selector::{INDEX_DECISION, SLOT_DECISION};
    let proven: &[Decision] = match (owner, id) {
        (_, "guest.pointer.address_form") => &[POINTER_FORM],
        (_, "guest.pointer.slot_aligned") => &[SLOT_ALIGNMENT],
        (_, "guest.pointer.slot_fits") => &[SLOT_FITS],
        (_, "descriptor.vsharp.byte_extent") => &[BYTE_EXTENT],
        (_, "table.source.pointer") => &[BIASED_POINTER],
        (_, "table.source.nonempty") => &[DECLARED_ROW, REMAINING_ROW],
        (_, "table.source.inside_binding") => &[TABLE_REACH],
        (_, "table.source.capacity") => &[TABLE_CAPACITY],
        (_, "table.read.offer") => &[TABLE_OFFER],
        (_, "table.read.chain_offset") => &[CHAIN_OFFSET],
        (_, "table.read.row_dimension") => &[ROW_DIMENSION],
        (_, "table.read.selected_slot") => &[SLOT_DECISION],
        (_, "table.read.row_format") => &[ROW_FORMAT],
        (_, "table.read.row_spec") => &[ROW_SPEC],
        (_, "table.select.index_domain") => &[INDEX_DECISION],
        (_, "table.backing.residue_bias") => &[BACKING_BIAS],
        (_, "binding.resource.spec") => &[BUFFER_SPEC],
        (_, "binding.resource.storage_length") => &[STORAGE_LENGTH],
        (_, "binding.resource.shader_length") => &[SHADER_LENGTH],
        _ => &[],
    };
    let has_edges = |branch, parts| {
        (0..parts).all(|part| observed.get(&(owner, id, branch, part)) == Some(&(true, true)))
    };
    if mode == "V" {
        return !proven.is_empty()
            && proven.iter().all(|decision| {
                decision.owner == owner
                    && decision.rule.metadata().0 == id
                    && partitions
                        .0
                        .get(decision)
                        .is_some_and(|&(count, edges)| count > 1 && edges == 0b11)
                    && has_edges(decision.branch, 1)
            });
    }

    // Each catalogue row names its production decision. Matching arbitrary
    // pass/fail markers under the producer cannot satisfy the row.
    let (branch, parts) = match (owner, id) {
        (_, "guest.word.writer") => ("ordered_read_has_no_unrun_writer", 1),
        ("guest.rs::GuestReader::word_src", "guest.word.device") => {
            ("table_word_uses_device_chain", 1)
        }
        (_, "guest.word.device") => ("ordered_read_uses_device_forwarding", 1),
        (_, "guest.word.forward_depth") => ("guest_forwarding_has_depth_budget", 1),
        (_, "guest.word.forward_source") => ("guest_forwarding_has_current_source", 1),
        (_, "guest.word.save_contents") => ("guest_read_requires_saved_page_version", 1),
        (_, "guest.word.contents_proved") => ("holed_word_has_proven_versioned_contents", 1),
        (_, "guest.word.save_version") => ("ordered_read_found_saved_page_version", 1),
        (_, "guest.word.arena_read") => ("arena_reads_current_guest_word", 1),
        (_, "guest.word.value") => ("ordered_guest_read_supplied_word", 1),
        (_, "guest.pointer.low_word") => ("pointer_user_low_word_available", 1),
        ("guest.rs::GuestReader::ptr_addr", "guest.pointer.high_word") => {
            ("guest_pointer_address_has_user_high_word", 1)
        }
        (_, "guest.pointer.high_word") => ("pointer_user_high_word_available", 1),
        (_, "guest.pointer.pair_form") => ("pointer_pair_resolves", 1),
        ("guest.rs::GuestReader::pointer_in_binding", "guest.pointer.device") => {
            ("validated_pointer_slot_uses_device_chain", 1)
        }
        (_, "guest.pointer.device") => ("memory_pointer_uses_device_chain", 1),
        (_, "guest.provenance.word") => ("word_provenance_supplied_value", 1),
        (_, "guest.provenance.address") => ("memory_provenance_resolves", 1),
        (_, "guest.vsharp.word") => ("descriptor_provenance_supplied_word", 4),
        (_, "guest.vsharp.no_substitution") => ("vsharp_has_no_substituted_word", 1),
        (_, "descriptor.vsharp.swizzled_addressed") => ("swizzled_buffer_has_device_address", 1),
        (_, "table.source.form") => ("table_source_selects_pointer_or_vsharp", 1),
        (_, "table.source.written") => ("table_source_is_read_only", 1),
        (_, "table.source.no_substitution") => ("table_source_uses_authoritative_words", 1),
        (_, "table.source.extent") => ("table_source_has_finite_extent", 1),
        (_, "table.source.grid") => ("table_source_has_analysed_grid", 1),
        (TABLE_SOURCE, "table.source.proof") => ("table_source_proof_result", 1),
        (_, "table.source.proof") => ("dispatch_table_source_allows_row_traversal", 1),
        (_, "table.read.device") => ("table_read_uses_device_resolver", 1),
        (_, "table.read.chain_depth") => ("table_chain_has_room_for_dereference", 1),
        (_, "table.read.word") => ("table_guest_read_supplied_word", 8),
        (_, "table.read.row") => ("cpu_table_row_has_all_words", 1),
        (_, "table.read.row_usable") => ("table_row_is_usable_candidate", 1),
        (_, "table.backing.declared_view") => ("table_backing_has_declaration", 1),
        (_, "binding.plan") => ("dispatch_program_plan_resolves", 1),
        (_, "binding.resource.slot") => ("dispatch_resource_has_stored_slot", 1),
        (_, "binding.resource.word") => ("dispatch_provenance_supplied_word", 8),
        (_, "binding.resource.placement") => ("arena_places_proved_guest_range", 1),
        (_, "binding.resource.null") => ("empty_resource_has_valid_storage_route", 1),
        (_, "binding.sgpr.device") => ("known_sgpr_span_requires_device_load", 1),
        (_, "binding.texel.route") => ("formatted_buffer_binding_route_available", 1),
        _ => return false,
    };
    has_edges(branch, parts)
}

pub(super) fn audit() {
    let _audit = DecisionAudit::begin();

    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    capture.under_predicate("guest.rs::GuestReader::unrun_check", || {
        // Even a matching producer, exact results and a relation do not
        // constitute a decisive visit. Split branch IDs also do not count.
        capture.exact(R::GuestWriter, true, None);
        capture.exact(R::GuestWriter, false, None);
        capture.record(
            R::GuestWriter,
            1,
            Outcome::Relation {
                domain: "fake",
                passes_if: "fake",
            },
            None,
            None,
        );
        compute::decisive_table_visit(
            &capture,
            R::GuestWriter,
            0,
            "ordered_read_has_no_unrun_writer",
            true,
            None,
        );
        for passed in [true, false] {
            compute::decisive_table_visit(
                &capture,
                R::GuestWriter,
                0,
                "wrong_writer_decision",
                passed,
                None,
            );
        }
    });
    capture.under_predicate("compute.rs::buffer_range", || {
        // Even the registered branch with matching pass/fail edges
        // cannot prove a V row's domain.
        for passed in [true, false] {
            compute::decisive_table_visit(
                &capture,
                R::BufferRange,
                0,
                BYTE_EXTENT.branch,
                passed,
                None,
            );
        }
        capture.record(
            R::BufferRange,
            1,
            Outcome::Relation {
                domain: "fake",
                passes_if: "fake",
            },
            None,
            None,
        );
    });
    capture.under_predicate("compute.rs::read_table", || {
        // These are plausible table masks, but they never ran a selector.
        capture.record(
            R::TableSelection,
            0,
            Outcome::Finite {
                encodings: 2,
                pass_bits: 2,
            },
            None,
            None,
        );
    });
    let edges = observations(&scope);
    let no_domains = Partitions::default();
    assert!(!demonstrated(
        &edges,
        &no_domains,
        "guest.rs::GuestReader::unrun_check",
        "guest.word.writer",
        "P",
    ));
    assert!(!demonstrated(
        &edges,
        &no_domains,
        "compute.rs::buffer_range",
        "descriptor.vsharp.byte_extent",
        "V"
    ));
    assert!(!demonstrated(
        &edges,
        &no_domains,
        "compute.rs::read_table",
        "table.read.selected_slot",
        "V"
    ));

    assert_eq!(windows(9, &[3, 4, 4, 10]), [0, 2, 3, 4, 9]);
    assert_eq!(windows(u64::MAX, &[u64::MAX]), [0, u64::MAX - 1, u64::MAX]);

    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    let decision_watch = DecisionWatch {
        capture: &capture,
        producer: Cell::default(),
        probe: Cell::default(),
        probe_edges: Cell::default(),
        probe_row: Cell::default(),
        row: Cell::default(),
        seen: RefCell::default(),
    };
    let mut partitions = Partitions::default();
    guest_predicates(&decision_watch, &mut partitions);
    compute_predicates(&decision_watch, &mut partitions);
    survey_predicates(&decision_watch, &mut partitions);
    selector::exercise(&decision_watch, &mut partitions);
    assert!(scope.checks[&AT].iter().any(|check| {
        matches!(check.rule, super::Rule::Range(R::TableWord))
            && check.part == 1
            && check.outcome == Outcome::TaintedWord(compute::refusal::UNRUN_WRITER_READ)
            && check.value == Some(56 << 20)
    }));

    assert!(scope.checks[&AT].iter().any(|check| {
        matches!(check.rule, super::Rule::Range(R::ResourceWord))
            && check.part == 0
            && check.outcome == Outcome::TaintedWord(compute::refusal::UNRUN_WRITER_READ)
            && check.value == Some(0x1234)
    }));
    assert!(!scope.checks[&AT].iter().any(|check| {
        matches!(check.rule, super::Rule::Range(R::ResourceWord))
            && check.part == 0
            && matches!(check.outcome, Outcome::TaintedWord(_))
            && check.value == Some(0)
    }));

    let observed = observations(&scope);
    let mut count = 0;
    let mut missing = Vec::new();
    for row in CATALOGUE.lines().skip(1) {
        let mut fields = row.split('\t');
        let (owner, id, mode) = (
            fields.next().unwrap(),
            fields.next().unwrap(),
            fields.nth(1).unwrap(),
        );
        if !matches!(
            owner.split("::").next().unwrap(),
            "guest.rs" | "compute.rs" | "compute/survey.rs"
        ) {
            continue;
        }
        count += 1;
        // (One-sided rows: scalar linearity, and the swizzled byte extent, which cannot refuse since covdesc2v2: its `PassesForAll` domain proof
        // is `seal_fixtures::swizzled_extent_never_refuses`, and its decision's one edge is proved by `prove_edges` above.)
        if id == "descriptor.vsharp.scalar_linear" || id == "descriptor.vsharp.byte_extent" {
            continue;
        }
        if !demonstrated(&observed, &partitions, owner, id, mode) {
            let seen: Vec<_> = observed
                .iter()
                .filter(|((producer, rule, _, _), _)| *producer == owner && *rule == id)
                .collect();
            missing.push(format!("{owner}\t{id}\t{mode}\t{seen:?}"));
        }
    }
    assert_eq!(count, 62);
    assert!(
        missing.is_empty(),
        "{} of {count} rows still open:\n{}",
        missing.len(),
        missing.join("\n")
    );
}
