use super::{AT, CATALOGUE, Capture, Memory, Outcome, Scope, WORDS, Watch, guest_checks};
use crate::gpu::desc::Vsharp;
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

type Partitions = BTreeSet<&'static str>;

fn guest_predicates(watch: impl Watch, partitions: &mut Partitions) {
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
    // The upper 17 bits are the entire canonical-address discriminator.
    // Exercise all of them, keeping the low address and high-word payload
    // outside that field independent. The resolved address is checked too.
    for top in 0..(1u32 << 17) {
        let high = top << 15 | 3;
        let encoded = (u64::from(high) << 32) | 17;
        let result = guest.ptr_addr(&Ptr::User(0), &[17, high], 0);
        match top {
            0 | 1 => assert_eq!(result.unwrap(), encoded),
            0x1ffff => assert_eq!(result.unwrap(), encoded & (ranges::GUEST_END - 1)),
            _ => assert!(result.is_err()),
        }
    }
    partitions.insert("guest_pointer_address_decodes");

    // Within a declared span, the two checks depend solely on offset mod
    // four and its relation to len - 8. These points straddle the latter
    // for every possible span residue. A span shorter than 8 has no pass.
    for len in 0..=12u64 {
        let span = GuestRange { base: WORDS, len };
        for off in 0..=12 {
            let observed = guest
                .pointer_in_binding(span, off)
                .map_err(|why| why.verdict);
            let control = guest_without_watch
                .pointer_in_binding(span, off)
                .map_err(|why| why.verdict);
            assert_eq!(observed, control);
        }
    }
    for offset in [0, 1, 2, 3, 4, 60, 64, 68, u32::MAX] {
        assert_eq!(
            guest
                .pointer_in_binding(span, offset)
                .map_err(|why| why.verdict),
            guest_without_watch
                .pointer_in_binding(span, offset)
                .map_err(|why| why.verdict),
        );
    }
    partitions.extend([
        "scalar_pointer_slot_is_dword_aligned",
        "aligned_scalar_slot_contains_two_words",
    ]);

    // Table 37: all combinations of swizzle enable, cache swizzle and ADD_TID.
    for control in 0..8u32 {
        let raw = [
            WORDS as u32,
            (control & 3) << 30,
            64,
            (3 << 28) | ((control >> 2) << 23),
        ];
        let v = Vsharp::decode(&raw);
        let outcome = crate::gpu::native_frame::guest::scalar_vsharp_range_with(&v, watch);
        assert_eq!(outcome.is_ok(), control & 6 == 0, "{raw:?}");
        assert_eq!(
            outcome.map_err(|why| why.verdict),
            crate::gpu::native_frame::guest::scalar_vsharp_range(&v).map_err(|why| why.verdict)
        );
    }
    partitions.insert("scalar_vsharp_has_linear_layout");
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

fn compute_predicates(watch: impl Watch, partitions: &mut Partitions) {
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

    // The two feature bits are exhaustive. For the integer image budget,
    // only images <= max_sampled is read (one known image, zero samplers).
    // Capacities 0, 1 and MAX cover below, equality and above.
    for nonuniform_sampled in [false, true] {
        for update_after_bind_sampled in [false, true] {
            for cap in [0, 1, u32::MAX] {
                let mut plan = Plan {
                    resources: vec![table(vsharp(WORDS + 96, 32))],
                    ..Default::default()
                };
                plan.table_grids.insert(4, 0);
                let bindings = RecordedBindings::new(&plan);
                let src =
                    compute::table_source(&tainted, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
                let offer = TableFacts {
                    nonuniform_sampled,
                    update_after_bind_sampled,
                    ..test_offer(cap)
                };
                let result =
                    compute::read_table_with_offer(&tainted, src, false, Some(d2), || Some(offer));
                assert_eq!(
                    result.is_ok(),
                    nonuniform_sampled && update_after_bind_sampled && cap >= 1
                );
            }
        }
    }

    partitions.insert("device_offer_accepts_table_descriptor_counts");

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
    // At a fixed independent view, translated reach is a u32 compared
    // only to remaining bytes: below, equal, above, or absent.
    partitions.insert("shader_reach_inside_table_view");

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

    // Try both extremes and the neighbors of the maximum legal pointer
    // bias. Canonical form is proved by GuestReader before the check here.
    for (base, bias, valid) in [
        (WORDS, 0, true),
        (WORDS, u32::MAX, true),
        (ranges::GUEST_END - 3, 4, false),
        (ranges::GUEST_END - 64, 0, true),
        (ranges::GUEST_END - 64, 64, false),
    ] {
        let base_aligned = base & !3;
        let ptr = Ptr::Pc(0);
        let words = vec![Prov::PtrLo(ptr.clone(), bias), Prov::PtrHi(ptr, bias)];
        let mut plan = Plan {
            resources: vec![Resource {
                proven_extent: Some(32),
                ..table(words)
            }],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
        let bindings = RecordedBindings::new(&plan);
        let outcome =
            compute::table_source(&guest, &plan, 0, &bindings, &[], base_aligned, &mut ());
        assert_eq!(
            outcome.is_ok(),
            valid,
            "{base_aligned:#x} + {bias}: {:?}",
            outcome.err().map(|w| w.verdict)
        );
    }
    partitions.insert("biased_table_base_in_guest_space");

    // Complete rows alone count. The byte-length classes are bounded by
    // 32 and by 32*(IMAGE_TABLE_MAX + 1); low five bits only round down.
    let max_bytes = 32 * rdna::translate::IMAGE_TABLE_MAX;
    for (len, valid) in [
        (0, false),
        (31, false),
        (32, true),
        (33, true),
        (max_bytes - 1, true),
        (max_bytes, true),
        (max_bytes + 31, true),
        (max_bytes + 32, false),
        (u32::MAX, false),
    ] {
        let mut plan = Plan {
            resources: vec![table(vsharp(WORDS, len))],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
        let bindings = RecordedBindings::new(&plan);
        assert_eq!(
            compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).is_ok(),
            valid
        );
    }
    for len in [32, 35, 36, 37] {
        let mut plan = Plan {
            resources: vec![table(vsharp(WORDS, len))],
            ..Default::default()
        };
        plan.table_grids.insert(4, 4);
        let bindings = RecordedBindings::new(&plan);
        let reached = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).is_ok();
        assert_eq!(reached, len >= 36);
    }
    partitions.extend([
        "declared_table_view_contains_a_row",
        "remaining_table_span_contains_a_row",
        "nonempty_table_fits_selector_capacity",
    ]);

    // The resolver carries an unsigned dword byte offset. Fixture calls
    // both sides of the conversion, at depth zero, and the deepest prefix.
    let chain = crate::gpu::native_frame::resolve::Chain {
        base: WORDS,
        ops: vec![],
    };
    for off in [
        0,
        u64::from(u32::MAX) - 1,
        u64::from(u32::MAX),
        u64::from(u32::MAX) + 1,
        u64::MAX,
    ] {
        assert_eq!(
            compute::table_chain_word(&chain, off, watch).is_ok(),
            u32::try_from(off).is_ok()
        );
    }
    partitions.insert("table_chain_offset_fits_dword");

    // A u32 add overflows exactly above MAX - residue. Bias classes are
    // exercised under the same backing fold (residue 0 also has no fail).
    for residue in [0, 1, 4, 31] {
        for bias in [
            0,
            u32::MAX - residue,
            (u32::MAX - residue).saturating_add(1),
            u32::MAX,
        ] {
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
            plan.table_backings.push((0, 1, bias));
            let bindings = RecordedBindings::new(&plan);
            let source =
                compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
            source.include_backing_with(&mut TableBackings::new(&plan), &plan, 0, watch);
        }
    }
    partitions.insert("table_backing_bias_checked_add");
    row_domains(watch, partitions);
    swizzled_extent(watch, partitions);
}

fn row_domains(watch: impl Watch, partitions: &mut Partitions) {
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
        let result = compute::read_table_with_offer(&guest, source, false, Some(spec), || {
            Some(test_offer(n as u32))
        });
        let Ok(TableRead::Cpu(rows, gaps)) = result else {
            panic!("complete CPU table row")
        };
        assert!(gaps.is_empty());
        rows.last().unwrap().is_some()
    };

    // ISA Table 45 FORMAT uses nine bits. Traverse every encoding with
    // the same Vulkan report. A row with known 2D shape and nonzero base
    // then has a candidate exactly when the real format map supplies it.
    for format in 0..512 {
        let available = matches!(vkformat::what_if_resolve(format as u16), Ok(Some(_)));
        assert_eq!(
            check(row(format, 9, 1), None, d2),
            available,
            "format {format}"
        );
    }
    // TYPE uses four bits. Only the cube encoding distinguishes depth
    // <= 6 from > 6. With a first row, matching its resolved dimension
    // decides the result and a mismatch does not reorder the table.
    for ty in 0..16 {
        for depth in [1, 6, 7, 8192] {
            let dim = ImageDim::from_type(ty, depth);
            assert_eq!(check(row(56, ty, depth), None, d2), dim.is_some());
            assert_eq!(
                check(row(56, ty, depth), Some(row(56, 9, 1)), d2),
                dim == Some(ImageDim::D2)
            );
        }
    }
    // The store's type and component class are independent. Supplying
    // the same known T# to each request drives the real spec guard.
    for class in [
        NumClass::Float,
        NumClass::Sint,
        NumClass::Uint,
        NumClass::Any,
    ] {
        for depth in [false, true] {
            for dim in [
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
            ] {
                assert!(check(
                    row(56, 9, 1),
                    None,
                    ResSpec::Image { dim, class, depth }
                ));
            }
        }
    }
    for spec in [
        ResSpec::Global,
        ResSpec::Sampler,
        ResSpec::Buffer {
            format: 0,
            dst_sel: 0,
        },
    ] {
        assert!(check(row(56, 9, 1), None, spec));
    }
    let cube_array = ResSpec::Image {
        dim: ImageDim::CubeArray,
        class: NumClass::Float,
        depth: false,
    };
    assert!(check(row(56, 11, 6), None, cube_array));
    assert!(check(row(56, 11, 7), None, cube_array));
    partitions.extend([
        "table_format_resolves_under_device_offer",
        "table_row_dimension_matches_first_usable_row",
        "table_row_matches_stored_image_spec",
    ]);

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

fn swizzled_extent(watch: impl Watch, partitions: &mut Partitions) {
    // Reuse the actual V# extent predicate for the Table 37 fields the walk uses.
    let mut res = resource(ResKind::Buffer, vec![]);
    for wave64 in [false, true] {
        for oob in 0..4 {
            for index_stride in 0..4 {
                let group = 8u32 << index_stride;
                for stride in [0u32, 1, 2, 3, 4, 8, 16380, 16381, 16382, 16383] {
                    for (swizzle, add_tid) in [(false, true), (true, false), (true, true)] {
                        let tid = if add_tid {
                            if wave64 { 63 } else { 31 }
                        } else {
                            0
                        };
                        // The positive swizzled stride classes are its four
                        // residues modulo four. OOB 3's remaining predicates
                        // are i < records, byte reach <= stride, and physical
                        // end <= records (stride zero uses v + s <= records).
                        // Choose cases on both sides and at each threshold.
                        for (index, voffset, soffset) in [
                            (0, 1, 0),
                            (0, 4, 0),
                            (0, 5, 0),
                            (group - 1, stride.saturating_sub(1), 0),
                            (group, stride, 0),
                            (group + 1, stride + 1, 0),
                            (0, 1, 8),
                            (1, 0, 0),
                            (0, 0, u32::MAX),
                            (u32::MAX, u32::MAX, u32::MAX),
                        ] {
                            let i = u64::from(index) + tid;
                            let g = u64::from(group);
                            let b = u64::from(voffset);
                            let physical = u64::from(soffset)
                                + (i / g) * u64::from(stride) * g
                                + (i % g) * 4
                                + (b.max(1) - 1) / 4 * 4 * g
                                + 4;
                            let mut counts = vec![0, 1, 32, u32::MAX];
                            for threshold in [i + 1, physical, b + u64::from(soffset)] {
                                for neighbor in
                                    [threshold.saturating_sub(1), threshold, threshold + 1]
                                {
                                    if let Ok(records) = u32::try_from(neighbor) {
                                        counts.push(records);
                                    }
                                }
                            }
                            counts.sort_unstable();
                            counts.dedup();
                            for records in counts {
                                let raw = [
                                    WORDS as u32,
                                    (u32::from(swizzle) << 31) | (stride << 16),
                                    records,
                                    (oob << 28) | (index_stride << 21) | (u32::from(add_tid) << 23),
                                ];
                                let v = Vsharp::decode(&raw);
                                for reach in [None, Some(32)] {
                                    res.proven_extent = reach;
                                    res.proven_index = index;
                                    res.proven_voffset = voffset;
                                    res.proven_soffset = soffset;
                                    let observed =
                                        compute::buffer_range_with(&v, &res, true, wave64, watch);
                                    let nr = u64::from(records);
                                    let isa = if stride == 0 {
                                        b + u64::from(soffset) <= nr
                                    } else {
                                        i < nr && b <= u64::from(stride)
                                    };
                                    let expected = (!swizzle || stride % 4 == 0)
                                        && (swizzle || oob != 3)
                                        && (records == 0
                                            || oob != 3
                                            || (reach.is_some() && isa && physical <= nr));
                                    assert_eq!(
                                        observed.is_ok(),
                                        expected,
                                        "{raw:?} reach {reach:?} {index}/{voffset}/{soffset}"
                                    );
                                    assert_eq!(
                                        observed,
                                        compute::buffer_range(&v, &res, true, wave64)
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let v = Vsharp::decode(&[WORDS as u32, (1 << 31) | (4 << 16), 16, 0]);
    assert!(compute::buffer_range_with(&v, &res, false, true, watch).is_err());
    partitions.insert("swizzled_bytes_result");
}

fn survey_predicates(capture: &Capture<'_>, partitions: &mut Partitions) {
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

        // These checks compare length to one reported device limit or to
        // the shader's u32 length. Zero takes the separate null route.
        for (storage, limit) in [(false, u64::from(u32::MAX)), (true, 1 << 28)] {
            for len in [1, limit - 1, limit, limit + 1] {
                let expected = len <= limit;
                assert_eq!(
                    compute
                        .place_with(&arena, range(0, len), storage, capture)
                        .is_ok(),
                    expected
                );
            }
        }
        partitions.extend([
            "nonempty_storage_range_fits_device_limit",
            "nonempty_buffer_length_fits_shader_dword",
        ]);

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

        // Buffer spec is selected by the analysed formatted bit. Each
        // result is tested against both buffer forms and another kind.
        partitions.insert("dispatch_buffer_spec_matches_stored_slot");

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
    seen: RefCell<BTreeSet<(&'static str, R, u8, &'static str, bool)>>,
}

impl Watch for &DecisionWatch<'_, '_> {
    const ENABLED: bool = true;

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
                if let Some(producer) = self.producer.get()
                    && self
                        .seen
                        .borrow_mut()
                        .insert((producer, rule, part, route, taken))
                {
                    self.capture.record(rule, part, outcome, value, reason);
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
    let parts = if id == "table.read.word" {
        8
    } else if id == "guest.vsharp.word" {
        4
    } else {
        1
    };
    if id == "table.source.nonempty" {
        // The unshifted declaration and the remaining view can each
        // refuse before the table is read. Both need independent edges.
        return [
            "declared_table_view_contains_a_row",
            "remaining_table_span_contains_a_row",
        ]
        .into_iter()
        .all(|branch| {
            partitions.contains(branch)
                && observed
                    .iter()
                    .any(|(&(producer, rule, decision, part), &edges)| {
                        producer == owner
                            && rule == id
                            && decision == branch
                            && part == 0
                            && edges == (true, true)
                    })
        });
    }
    observed.iter().any(|(&(producer, rule, branch, _), _)| {
        owner == producer
            && id == rule
            && (mode != "V" || partitions.contains(branch))
            && (0..parts)
                .all(|part| observed.get(&(producer, rule, branch, part)) == Some(&(true, true)))
    })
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
        compute::decisive_table_visit(&capture, R::GuestWriter, 0, "fake_pass", true, None);
        compute::decisive_table_visit(&capture, R::GuestWriter, 0, "fake_fail", false, None);
    });
    capture.predicate("compute.rs::buffer_range", || {
        // Even matching pass/fail edges cannot prove a V row's domain.
        for passed in [true, false] {
            compute::decisive_table_visit(
                &capture,
                R::BufferRange,
                0,
                "unproved_split",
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
    let no_domains = Partitions::new();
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

    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    let decision_watch = DecisionWatch {
        capture: &capture,
        producer: Cell::default(),
        seen: RefCell::default(),
    };
    let mut partitions = Partitions::new();
    guest_predicates(&decision_watch, &mut partitions);
    compute_predicates(&decision_watch, &mut partitions);
    survey_predicates(&capture, &mut partitions);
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
