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

// Drives every class and compares its expected outcome to a new, exact
// decision visit. Only a completed proof can enter the audit. A prerequisite
// that blocks the predicate expects no visit rather than a refusal.
impl Partitions {
    fn prove<T: Copy + std::fmt::Debug>(
        &mut self,
        watch: &DecisionWatch<'_, '_>,
        decision: Decision,
        classes: impl IntoIterator<Item = T>,
        mut exercise: impl FnMut(T) -> Option<bool>,
    ) {
        let mut count = 0;
        let mut outcomes = 0;
        for class in classes {
            let (expected, seen) = watch.sample(decision, || exercise(class));
            let edges = expected.map_or(0, |pass| 1 << u8::from(pass));
            assert_eq!(seen, edges, "{decision:?}, class {class:?}");
            count += 1;
            outcomes |= edges;
        }
        assert!(count > 0);
        assert!(self.0.insert(decision, (count, outcomes)).is_none());
    }
}

// The cut points are starts of integer intervals and the intervals exhaust
// [0, max]. Test both endpoints of each, including singleton equality classes.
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
const SCALAR_LAYOUT: Decision = Decision::new(
    "guest.rs::scalar_vsharp_range",
    R::BufferScalar,
    "scalar_vsharp_has_linear_layout",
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
    // The canonical-address decision reads only the upper 17 bits.
    // The other bits are arbitrary payload, including both endpoint patterns.
    let address_classes =
        (0..1u32 << 17).flat_map(|top| [0, (1u64 << 47) - 1].map(|payload| (top, payload)));
    partitions.prove(watch, POINTER_FORM, address_classes, |(top, payload)| {
        let encoded = (u64::from(top) << 47) | payload;
        let result = guest.ptr_addr(&Ptr::User(0), &[encoded as u32, (encoded >> 32) as u32], 0);
        match top {
            0 | 1 => assert_eq!(result.unwrap(), encoded),
            0x1ffff => assert_eq!(result.unwrap(), encoded & (ranges::GUEST_END - 1)),
            _ => assert!(result.is_err()),
        }
        Some(matches!(top, 0 | 1 | 0x1ffff))
    });

    // Alignment reads the two low bits. For each offset class, a span
    // below off+8 lacks a word and one at or above it contains both.
    let offsets = [0, 1, 2, 3, 64, u32::MAX - 3, u32::MAX];
    let slot_classes = || {
        offsets.into_iter().flat_map(|off| {
            windows(ranges::GUEST_END - WORDS, &[u64::from(off) + 8])
                .into_iter()
                .map(move |len| (off, len))
        })
    };
    for decision in [SLOT_ALIGNMENT, SLOT_FITS] {
        partitions.prove(watch, decision, slot_classes(), |(off, len)| {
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

    // Table 37: all combinations of swizzle enable, cache swizzle and ADD_TID.
    partitions.prove(watch, SCALAR_LAYOUT, 0..8u32, |control| {
        let raw = [
            WORDS as u32,
            (control & 3) << 30,
            64,
            (3 << 28) | ((control >> 2) << 23),
        ];
        let v = Vsharp::decode(&raw);
        let outcome = crate::gpu::native_frame::guest::scalar_vsharp_range_with(&v, watch);
        let linear = control & 6 == 0;
        assert_eq!(outcome.is_ok(), linear, "{raw:?}");
        assert_eq!(
            outcome.map_err(|why| why.verdict),
            crate::gpu::native_frame::guest::scalar_vsharp_range(&v).map_err(|why| why.verdict)
        );
        Some(linear)
    });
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
    [base as u32, (base >> 32) as u32, len, 3 << 28]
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

    // A table requests images, with zero samplers. The two flags are
    // exhaustive and the only numeric discriminator is images <= offered.
    let offer_cases = [1, u64::from(rdna::translate::IMAGE_TABLE_MAX)]
        .into_iter()
        .flat_map(|images| {
            windows(u64::from(u32::MAX), &[images, images + 1])
                .into_iter()
                .flat_map(move |limit| (0..4).map(move |bits| (images, limit, bits)))
        });
    partitions.prove(watch, TABLE_OFFER, offer_cases, |(images, limit, bits)| {
        let offer = TableFacts {
            nonuniform_sampled: bits & 1 != 0,
            update_after_bind_sampled: bits & 2 != 0,
            max_sampled: limit as u32,
            max_samplers: 0,
        };
        let actual = watch.predicate(TABLE_READER, || {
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
    // A present shader reach is an unsigned bound. The independent V#
    // only contributes its remaining size after the 5-bit byte residue.
    let reach_cases = [32, 64, u32::MAX].into_iter().flat_map(|len| {
        (0..32u8).flat_map(move |residue| {
            let remaining = u64::from(len) - u64::from(residue);
            windows(u64::from(u32::MAX), &[remaining, remaining + 1])
                .into_iter()
                .map(move |reach| (len, residue, reach))
        })
    });
    partitions.prove(watch, TABLE_REACH, reach_cases, |(len, residue, reach)| {
        let mut plan = Plan {
            resources: vec![
                Resource {
                    proven_extent: Some(reach as u32),
                    ..table(vec![Prov::Const(WORDS as u32), Prov::Const(0)])
                },
                resource(ResKind::Buffer, vsharp(WORDS, len)),
            ],
            ..Default::default()
        };
        plan.table_siblings.push((1, BackingReach::End(0)));
        plan.table_grids.insert(4, residue);
        plan.table_backings.push((0, 1, 0));
        let bindings = RecordedBindings::new(&plan);
        let _ = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ());
        Some(reach <= u64::from(len) - u64::from(residue))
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
    let pointer_cases = [
        WORDS,
        ranges::GUEST_END - u64::from(u32::MAX) - 4,
        ranges::GUEST_END - 64,
        ranges::GUEST_END - 4,
    ]
    .into_iter()
    .flat_map(|base| {
        let cut = ranges::GUEST_END - base;
        windows(u64::from(u32::MAX), &[cut - 1, cut])
            .into_iter()
            .map(move |bias| (base, bias))
    });
    partitions.prove(watch, BIASED_POINTER, pointer_cases, |(base, bias)| {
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
    let over = 32 * (u64::from(rdna::translate::IMAGE_TABLE_MAX) + 1);
    let length_cases = || {
        (0..32u8).flat_map(|residue| {
            let shift = u64::from(residue);
            windows(u64::from(u32::MAX), &[32, shift + 32, shift + over])
                .into_iter()
                .map(move |len| (residue, len))
        })
    };
    for decision in [DECLARED_ROW, REMAINING_ROW, TABLE_CAPACITY] {
        partitions.prove(watch, decision, length_cases(), |(residue, len)| {
            let mut plan = Plan {
                resources: vec![table(vsharp(WORDS, len as u32))],
                ..Default::default()
            };
            plan.table_grids.insert(4, residue);
            let bindings = RecordedBindings::new(&plan);
            let actual = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ());
            let left = len.saturating_sub(u64::from(residue));
            assert_eq!(actual.is_ok(), (32..over).contains(&left));
            match decision {
                DECLARED_ROW => Some(len >= 32),
                REMAINING_ROW => (len >= 32).then_some(left >= 32),
                TABLE_CAPACITY => (left >= 32).then_some(left < over),
                _ => unreachable!(),
            }
        });
    }

    // Once there is room for one more dereference, only the unsigned
    // dword conversion affects the offset decision.
    let depth_cases = [
        0,
        rdna::kernels::RESOLVE_MAX_OPS - 1,
        rdna::kernels::RESOLVE_MAX_OPS,
    ]
    .into_iter()
    .flat_map(|depth| {
        windows(u64::MAX, &[u64::from(u32::MAX), 1 << 32])
            .into_iter()
            .map(move |off| (depth, off))
    });
    partitions.prove(watch, CHAIN_OFFSET, depth_cases, |(depth, off)| {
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
    partitions.prove(watch, BACKING_BIAS, bias_cases, |(residue, bias)| {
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

fn row_domains(watch: &DecisionWatch<'_, '_>, partitions: &mut Partitions) {
    let stale = RangeSet::default();
    let d2 = ResSpec::Image {
        dim: ImageDim::D2,
        class: NumClass::Float,
        depth: false,
    };
    let row = |format: u32, ty: u32, depth: u32| [1, format << 20, 0, ty << 28, depth - 1, 0, 0, 0];
    let check = |candidate: [u32; 8], first: Option<[u32; 8]>, spec: ResSpec| {
        let mut memory = Memory::new();
        let n = if let Some(first) = first {
            memory.put(WORDS, &first);
            2
        } else {
            1
        };
        memory.put(WORDS + 32 * (n - 1), &candidate);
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
            resources: vec![table(vsharp(WORDS, 32 * n as u32))],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
        let bindings = RecordedBindings::new(&plan);
        let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
        watch.probe_row.set(Some(n - 1));
        let result = compute::read_table_with_offer(&guest, source, false, Some(spec), || {
            Some(test_offer(n as u32))
        });
        watch.probe_row.set(None);
        let Ok(TableRead::Cpu(rows, gaps)) = result else {
            panic!("complete CPU table row")
        };
        assert!(gaps.is_empty());
        rows.last().unwrap().is_some()
    };

    // ISA Table 45 gives all nine FORMAT bits. The descriptor does not
    // encode an offer. For each encoding the row must follow the native
    // format resolver under the very same immutable device facts.
    let format_cases = [false, true]
        .into_iter()
        .flat_map(|extensions| (0..512u32).map(move |format| (extensions, format)));
    partitions.prove(watch, ROW_FORMAT, format_cases, |(extensions, format)| {
        // The no-report unit-test resolver offers every feature. The
        // explicit empty feature map drives the extension refusals.
        if format == 0 {
            vkformat::made_up_device((!extensions).then(|| (true, Default::default())));
        }
        let available = vkformat::resolve(format as u16).is_ok();
        assert_eq!(
            check(row(format, 9, 1), None, d2),
            available,
            "format {format}"
        );
        Some(available)
    });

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
    let first_rows = [
        None,
        Some((8, 1)),
        Some((9, 1)),
        Some((10, 1)),
        Some((11, 6)),
        Some((11, 7)),
        Some((12, 1)),
        Some((13, 1)),
        Some((14, 1)),
        Some((15, 1)),
    ];
    let row_forms = || (0..16u32).flat_map(|ty| [1, 6, 7, 8192].map(|depth| (ty, depth)));
    let dimension_cases =
        row_forms().flat_map(|(ty, depth)| first_rows.map(|first| (ty, depth, first)));
    partitions.prove(
        watch,
        ROW_DIMENSION,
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
    for raw_format in 0..512u32 {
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
    partitions.prove(watch, ROW_SPEC, spec_cases, |(ty, depth, format, want)| {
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
        let result = watch.predicate(TABLE_READER, || compute::table_entry_spec(&t, want, watch));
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
        let result =
            compute::read_table_with_offer(&guest, source, false, Some(d2), || Some(test_offer(1)));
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

#[derive(Clone, Copy, Debug)]
struct Swizzle {
    swizzled: bool,
    add_tid: bool,
    wave64: bool,
    group: u64,
    stride: u64,
    select: u32,
}

impl Swizzle {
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
        let final_byte = (bytes.saturating_sub(1) & !3) | 3;
        let stripe_start = (final_byte & !3) * self.group;
        let dword_start = (index % self.group) << 2;
        scalar + group_start + stripe_start + dword_start + (final_byte & 3) + 1
    }

    fn expected(
        self,
        count: u64,
        reach: Option<(u32, u32, u32)>,
    ) -> Result<Option<u64>, &'static str> {
        use crate::gpu::native_frame::fmtbuf::refusal;
        if self.swizzled && self.stride % 4 != 0 {
            return Err(refusal::SWIZZLED_STRIDE);
        }
        if !self.swizzled && self.select == 3 {
            return Err(refusal::ADD_TID_RAW_UNITS);
        }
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
                let end = self.end(index, vector, scalar);
                let in_isa_bounds = if self.stride == 0 {
                    vector + scalar <= count
                } else {
                    index < count && vector <= self.stride
                };
                // Keep the engine's conservative intersection with the
                // GFX10 bound documented at fmtbuf::swizzled_bytes.
                if in_isa_bounds && end <= count {
                    Ok(Some(end))
                } else {
                    Err(refusal::SWIZZLED_BOUNDS_UNDECIDED)
                }
            }
            (3, None) => Err(refusal::SWIZZLED_BOUNDS_UNDECIDED),
            _ => unreachable!(),
        }
    }
}

fn swizzled_extent(watch: &DecisionWatch<'_, '_>, partitions: &mut Partitions) {
    // Table 37: each layout and OOB_SELECT, INDEX_STRIDE and wave form.
    // STRIDE has a zero case and four residue classes. Positive multiples
    // of four include a single dword, multiple dwords and the field limit.
    let mut layouts = Vec::new();
    for wave64 in [false, true] {
        for select in 0..4 {
            for index_stride in 0..4u32 {
                let group = 8 << index_stride;
                for stride in [0, 1, 2, 3, 4, 8, 16380, 16381, 16382, 16383] {
                    for (swizzled, add_tid) in [(false, true), (true, false), (true, true)] {
                        layouts.push((
                            Swizzle {
                                swizzled,
                                add_tid,
                                wave64,
                                group,
                                stride,
                                select,
                            },
                            index_stride,
                        ));
                    }
                }
            }
        }
    }

    // The branch and its returned extent read only:
    // - the effective index quotient/residue and its clamp at count - 1;
    // - the vector byte quotient/residue and its select-0 clamp;
    // - the scalar byte addend and the select-3 comparisons.
    // The endpoints drive both sides of each group, dword and clamp.
    // The count windows include both sides of *each* bound for the
    // selected reach. They also work when a cut falls outside the u32
    // count domain. Missing reach is a distinct case.
    let cases = layouts.into_iter().flat_map(|(layout, index_stride)| {
        let group = layout.group as u32;
        let stride = layout.stride as u32;
        let tid = layout.index(0) as u32;
        let next_group = (tid / group + 1) * group - tid;
        let mut case_list = Vec::new();
        for reach in std::iter::once(None).chain(
            [0, 1, next_group - 1, next_group, next_group + 1, u32::MAX]
                .into_iter()
                .flat_map(|index| {
                    [
                        0,
                        1,
                        2,
                        3,
                        4,
                        5,
                        stride.saturating_sub(1),
                        stride,
                        stride + 1,
                        stride + 14,
                        stride + 15,
                        stride + 16,
                        u32::MAX,
                    ]
                    .into_iter()
                    .flat_map(move |vector| {
                        [0, 1, u32::MAX].map(|scalar| Some((index, vector, scalar)))
                    })
                }),
        ) {
            let mut cuts = vec![1, 2, layout.group, layout.group + 1];
            if let Some((index, vector, scalar)) = reach {
                let i = layout.index(index);
                let b = u64::from(vector);
                let s = u64::from(scalar);
                let end = layout.end(i, b, s);
                cuts.extend([i, i + 1, end, end + 1, b + s, b + s + 1]);
            }
            for count in windows(u64::from(u32::MAX), &cuts) {
                case_list.push((layout, index_stride, count, reach));
            }
        }
        case_list
    });

    let mut res = resource(ResKind::Buffer, vec![]);
    partitions.prove(
        watch,
        BYTE_EXTENT,
        cases,
        |(layout, index_stride, count, reach)| {
            let raw = [
                WORDS as u32,
                (u32::from(layout.swizzled) << 31) | ((layout.stride as u32) << 16),
                count as u32,
                (layout.select << 28) | (index_stride << 21) | (u32::from(layout.add_tid) << 23),
            ];
            let v = Vsharp::decode(&raw);
            res.proven_extent = reach.map(|_| 32);
            (res.proven_index, res.proven_voffset, res.proven_soffset) = reach.unwrap_or_default();
            let actual = compute::buffer_range_with(&v, &res, true, layout.wave64, watch);
            let expected = layout.expected(count, reach);
            assert_eq!(actual, expected, "{raw:?} {layout:?} reach {reach:?}");
            Some(expected.is_ok())
        },
    );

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
        compute::buffer_range_with(&v, &res, false, true, watch),
        Err(crate::gpu::native_frame::fmtbuf::refusal::SWIZZLED_ADDRESSING)
    );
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
                .place_with(&arena, range(WORDS, 32), true, capture)
                .is_ok()
        );
        assert!(
            compute
                .place_with(&absent, range(WORDS, 32), true, capture)
                .is_err()
        );
        assert!(
            compute
                .place_with(&arena, range(WORDS, 0), false, capture)
                .is_ok()
        );
        assert!(
            compute
                .place_with(&arena, range(WORDS, 0), true, capture)
                .is_err()
        );
        assert!(
            compute
                .place_with(&arena, range(WORDS, 1 << 29), true, capture)
                .is_err()
        );
        assert!(
            compute
                .place_with(&arena, range(WORDS, 1 << 32), false, capture)
                .is_err()
        );

        // At this decision lengths are nonzero and the only scalar
        // input to each comparison is the corresponding fixed limit.
        // VUID-VkDescriptorBufferInfo-range-00342 and
        // VUID-VkWriteDescriptorSet-descriptorType-00333 apply to storage.
        for (decision, storage, limit) in [
            (SHADER_LENGTH, false, u64::from(u32::MAX)),
            (STORAGE_LENGTH, true, 1 << 28),
        ] {
            let lengths = windows(ranges::GUEST_END, &[1, limit, limit + 1]);
            partitions.prove(watch, decision, lengths, |len| {
                let result = compute.place_with(&arena, range(0, len), storage, watch);
                let fits = len <= limit;
                if len != 0 {
                    assert_eq!(result.is_ok(), fits);
                }
                (len != 0).then_some(fits)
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
        compute.survey_resources::<true>(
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
            [
                ResSpec::Buffer {
                    format: 0,
                    dst_sel: 0,
                },
                ResSpec::Buffer {
                    format: native,
                    dst_sel: 0,
                },
                ResSpec::Buffer {
                    format: 0,
                    dst_sel: 1,
                },
                ResSpec::Buffer {
                    format: native,
                    dst_sel: 1,
                },
                ResSpec::Buffer {
                    format: 1,
                    dst_sel: 0,
                },
                ResSpec::Buffer {
                    format: 1,
                    dst_sel: 1,
                },
                ResSpec::Global,
                ResSpec::Sampler,
                ResSpec::Image {
                    dim: ImageDim::D2,
                    class: NumClass::Float,
                    depth: false,
                },
            ]
            .map(|spec| (formatted, spec))
        });
        partitions.prove(watch, BUFFER_SPEC, spec_cases, |(formatted, spec)| {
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
            compute.survey_resources::<true>(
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
        compute.survey_resources::<true>(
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
        let v = Vsharp::decode(&[WORDS as u32, 1 << 16, 32, 3 << 28]);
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

impl Watch for &DecisionWatch<'_, '_> {
    const ENABLED: bool = true;

    fn row(self, row: u64) {
        self.row.set(Some(row));
        self.capture.row(row);
    }

    fn predicate<T>(self, producer: &'static str, f: impl FnOnce() -> T) -> T {
        let previous = self.producer.replace(Some(producer));
        let value = self.capture.predicate(producer, f);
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
        (_, "descriptor.vsharp.scalar_linear") => &[SCALAR_LAYOUT],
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
    struct AuditReset;
    impl Drop for AuditReset {
        fn drop(&mut self) {
            compute::TABLE_DECISION_AUDIT.set(false);
        }
    }
    assert!(!compute::TABLE_DECISION_AUDIT.replace(true));
    let _reset = AuditReset;

    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    capture.predicate("guest.rs::GuestReader::unrun_check", || {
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
    capture.predicate("compute.rs::buffer_range", || {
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
    capture.predicate("compute.rs::read_table", || {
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
