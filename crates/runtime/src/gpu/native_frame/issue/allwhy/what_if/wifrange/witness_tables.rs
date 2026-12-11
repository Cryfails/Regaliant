use super::{AT, CATALOGUE, Capture, Memory, Outcome, Scope, WORDS, Watch, guest_checks};
use crate::gpu::desc::Vsharp;
use crate::gpu::native_frame::{
    bindless::TableFacts,
    compute::{self, GuestRange, ResSlot, TableRead, survey},
    compute_tests::seam_consumer::with_table_witness_dispatch,
    guest::{Addr, GuestReader},
    images::vkformat,
    issue::{
        allwhy::Evidence,
        arena::RangeSet,
        seam::{BookRef, Unrun},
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
use std::{cell::RefCell, collections::BTreeMap};

fn guest_predicates(watch: impl Watch) {
    guest_checks(watch);

    let mut memory = Memory::new();
    memory.put(WORDS, &[0x100, 0, 64, 3 << 28]);
    memory.holes.insert(WORDS, "fixture_descriptor_unproved");
    let mut stale = RangeSet::default();
    stale.add(WORDS + 64, WORDS + 72);
    let mut writers = Unrun {
        cmd: 1,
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
        ..guest
    };
    let span = GuestRange {
        base: WORDS,
        len: 72,
    };
    assert!(matches!(
        guest.pointer_in_binding(span, 64),
        Ok(Addr::Gpu(_))
    ));
    let pair = Ptr::Mem(Box::new(Ptr::Pc(WORDS)), 0);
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

fn compute_predicates(watch: impl Watch) {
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
            matches!((view, extent), (Some(64), Some(32)) | (None, Some(64)))
        );
        if let Ok(source) = src {
            source.include_backing_with(&mut TableBackings::new(&plan), &plan, 0, watch);
        }
    }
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

    // Reuse the actual V# extent predicate for the Table 37 fields the walk uses.
    let mut res = resource(ResKind::Buffer, vec![]);
    for wave64 in [false, true] {
        for oob in 0..4 {
            for index_stride in 0..4 {
                for stride in [0, 1, 2, 3, 4, 16380, 16383] {
                    for records in [0, 1, 32, u32::MAX] {
                        for add_tid in [false, true] {
                            let raw = [
                                WORDS as u32,
                                (1 << 31) | (stride << 16),
                                records,
                                (oob << 28) | (index_stride << 21) | (u32::from(add_tid) << 23),
                            ];
                            let v = Vsharp::decode(&raw);
                            res.proven_extent = Some(32);
                            res.proven_voffset = 4;
                            let observed =
                                compute::buffer_range_with(&v, &res, true, wave64, watch);
                            assert_eq!(observed, compute::buffer_range(&v, &res, true, wave64));
                        }
                    }
                }
            }
        }
    }
    let v = Vsharp::decode(&[WORDS as u32, (1 << 31) | (4 << 16), 16, 0]);
    assert!(compute::buffer_range_with(&v, &res, false, true, watch).is_err());
}

fn survey_predicates(capture: &Capture<'_>) {
    with_table_witness_dispatch(|compute, cx, dispatch, regs, program| {
        compute.binding_ranges_for_dispatch(&AT, dispatch, program, regs, cx, capture);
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

        let mut plan = Plan {
            resources: vec![
                resource(ResKind::Buffer, vsharp(WORDS, 32)),
                resource(ResKind::Buffer, vsharp(WORDS, 32)),
                resource(ResKind::Buffer, vec![Prov::Unknown; 4]),
                table(vsharp(WORDS, 32)),
                table(vec![Prov::Unknown; 2]),
            ],
            ..Default::default()
        };
        plan.table_grids.insert(4, 0);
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
            res: vec![slot(0, 0), slot(1, rdna::translate::FORMAT_NATIVE)],
            watchdog: None,
            bindings: 3,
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
#[derive(Default)]
struct EvidenceForRow {
    pass: bool,
    fail: bool,
    quantified: bool,
}

impl EvidenceForRow {
    fn visit(&mut self, id: &str, outcome: Outcome) {
        match outcome {
            Outcome::Exact(pass)
            | Outcome::Assumed { pass, .. }
            | Outcome::Tainted { pass }
            | Outcome::Selector { taken: pass, .. } => self.mark(pass),
            Outcome::TaintedWord(_) => self.mark(true),
            Outcome::Interval { .. }
            | Outcome::MaskedInterval { .. }
            | Outcome::UnsignedWindow { .. }
            | Outcome::U32EdgeWindows { .. }
            | Outcome::PrefixOrMultiple { .. }
            | Outcome::Relation { .. }
            | Outcome::Finite { .. }
            | Outcome::MaskEqual { .. } => self.quantified = true,
            _ => {}
        }
        // The translated selector's only inputs are the indices and slot
        // classes represented by these complete finite/interval partitions.
        // For other predicates demand separate producer calls on both sides.
        if matches!(id, "table.read.selected_slot" | "table.select.index_domain") {
            match outcome {
                Outcome::UnsignedWindow { lo, hi, max } => {
                    self.pass |= lo <= hi.min(max);
                    self.fail |= lo != 0 || hi < max;
                }
                Outcome::Finite {
                    encodings: 2,
                    pass_bits,
                } => {
                    self.pass |= pass_bits & 3 != 0;
                    self.fail |= pass_bits & 3 != 3;
                }
                _ => {}
            }
        }
    }

    fn mark(&mut self, pass: bool) {
        self.pass |= pass;
        self.fail |= !pass;
    }
}

fn observations(scope: &Scope) -> BTreeMap<(&'static str, &'static str), EvidenceForRow> {
    let mut rows = BTreeMap::<_, EvidenceForRow>::new();
    for check in scope.checks.values().flatten() {
        if let Some(producer) = check.site.and_then(|site| site.predicate) {
            let id = check.rule.metadata().0;
            rows.entry((producer, id))
                .or_default()
                .visit(id, check.outcome);
        }
    }
    rows
}

pub(super) fn audit() {
    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    // An unmarked observation, even with both outcomes, cannot cover a row.
    capture.exact(super::R::GuestWriter, true, None);
    capture.exact(super::R::GuestWriter, false, None);
    assert!(observations(&scope).is_empty());

    let capture = Capture::new(AT, &mut scope, 11);
    guest_predicates(&capture);
    compute_predicates(&capture);
    survey_predicates(&capture);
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
        let empty = EvidenceForRow::default();
        let evidence = observed.get(&(owner, id)).unwrap_or(&empty);
        if !(evidence.pass && evidence.fail && (mode != "V" || evidence.quantified)) {
            missing.push(format!(
                "{owner}\t{id}\t{mode}\tpass={} fail={} domain={}",
                evidence.pass, evidence.fail, evidence.quantified
            ));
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
