//! Copy operand behavior regressions. Catalogue acceptance uses the sealed audit.

use super::*;
use crate::gpu::native_frame::copyproof;
use std::collections::{BTreeMap, BTreeSet};

const AT: At = At { queue: 1, submit: 2, seq: 3, packet: 0x1000 };

fn audit_descriptor_variants() -> BTreeSet<&'static str> {
    use copyproof::copy_witnesses::{DescriptorOutcome, descriptor_variants};
    let mut pairs = BTreeSet::new();
    descriptor_variants(|scope, check, part, expected, case| {
        let matches = scope.checks.values().flatten().any(|sample| {
            if !sample.native_copy_predicate || sample.rule != check.rule() || sample.part != part {
                return false;
            }
            match expected {
                DescriptorOutcome::Pass => matches!(sample.outcome, Outcome::Exact(true) | Outcome::Selector { taken: true, .. }),
                DescriptorOutcome::Refused(reason) => matches!(sample.outcome, Outcome::Exact(false) | Outcome::Selector { taken: false, .. })
                    && sample.reason == Some(reason),
                DescriptorOutcome::OutOfExtent => sample.outcome == Outcome::Selector { taken: false, route: "first_store_in_descriptor" },
                DescriptorOutcome::UncheckedStride => sample.outcome == Outcome::NotApplicable("descriptor_does_not_check_record_stride"),
            }
        });
        assert!(matches, "{case:?}: {} part {part} did not emit {expected:?}", check.rule().metadata().0);
        match expected {
            DescriptorOutcome::Pass => { pairs.insert((check, true)); }
            DescriptorOutcome::Refused(_) | DescriptorOutcome::OutOfExtent => { pairs.insert((check, false)); }
            DescriptorOutcome::UncheckedStride => {}
        }
    });

    use Check::*;
    // The descriptor is read at these gates. Elements uses the resulting
    // clipped prefix. Other copy and DMA rows keep their original audit.
    [CopyStoreDesc, CopyStoreDescFlags, CopyStoreBase, CopyStoreExtent, CopyStoreStride,
        CopyElements, CopySourceDesc, CopySourceDescFlags, CopySourceBufferSize,
        CopySourceExtent, CopySourceStride]
        .into_iter().map(|check| {
            let id = check.rule().metadata().0;
            assert!(pairs.contains(&(check, true)) && pairs.contains(&(check, false)), "{id}: missing descriptor variant pair");
            id
        }).collect()
}

pub(in crate::gpu::native_frame) struct NativeCopyVisit {
    pub part: u8,
    pub index: Option<u64>,
    pub outcome: Outcome,
    pub reason: Option<&'static str>,
}

impl Scope {
    pub(in crate::gpu::native_frame) fn native_copy_visits(&self, check: Check) -> impl Iterator<Item = NativeCopyVisit> + '_ {
        self.checks.values().flatten().filter(move |sample| sample.native_copy_predicate && sample.rule == check.rule())
            .map(|sample| NativeCopyVisit {
                part: sample.part, index: sample.value, outcome: sample.outcome, reason: sample.reason,
            })
    }
}

fn has_indexed_store_branch(
    scope: &Scope, check: Check, part: u8, route: &'static str, taken: bool,
) -> bool {
    let sealed_branch = match (check, part, route, taken) {
        (Check::CopyStoreAddress, 0, "store_address_lowered", true) => Some("wifcomp.copy.store_address.pass"),
        (Check::CopyStoreAddress, 0, "store_address_lowered", false) => Some("wifcomp.copy.store_address.fail"),
        (Check::CopyStoreSpan, 0, "store_address_span", true) => Some("wifcomp.copy.store_span.pass"),
        (Check::CopyStoreSpan, 0, "store_address_span", false) => Some("wifcomp.copy.store_span.fail"),
        _ => None,
    };
    if let Some(branch) = sealed_branch {
        let outcome = if taken { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail };
        return scope.sealed.events().any(|(event, _, input)| {
            input.row.check == check.rule().metadata().0
                && event.branch() == branch && event.outcome() == outcome
        });
    }
    scope.native_copy_visits(check).any(|sample|
        sample.part == part && sample.outcome == (Outcome::Selector { route, taken }))
}

#[test]
fn indexed_store_audit_rejects_unmarked_partitions_and_other_branches() {
    use copyproof::CopyPartition;
    let mut scope = Scope::default();
    let check = Check::CopyStoreStep;
    let route = "store_dense_step";
    scope.check(AT, check.rule(), 0, Outcome::Selector { route, taken: true }, None);
    assert!(!has_indexed_store_branch(&scope, check, 0, route, true));

    let mut trace = Trace::<true>::new(Some(&mut scope), AT);
    trace.copy_predicate(check, 0, 0, Outcome::WifComp(Domain::CopyProof(CopyPartition::Coefficient(4))), None);
    trace.copy_predicate(check, 0, 0, Outcome::Exact(true), None);
    trace.copy_predicate(check, 0, 1, Outcome::Selector { route: "store_step_extent_fits", taken: false }, Some(copyproof::why::WRAP));
    assert!(!has_indexed_store_branch(&scope, check, 0, route, true));
    assert!(!has_indexed_store_branch(&scope, check, 0, route, false));
}

#[derive(Clone, Copy)]
enum Reach {
    Both,
    Pass(&'static str),
    Fail(&'static str),
    Neither(&'static str),
}

fn indexed_store_decisions(class: copyproof::copy_witnesses::StrideClass) -> [(Check, u8, &'static str, Reach); 22] {
    use copyproof::copy_witnesses::StrideClass::*;
    use Check::*;
    use Reach::*;

    let checked_record = if class == Zero {
        Fail("IDXEN tests the record only at nonzero stride")
    } else {
        Pass("nonzero stride and IDXEN always select the record check")
    };
    let inner_check = |proof| if class == Zero { Neither("zero stride skips the record check") } else { Pass(proof) };
    let short = matches!(class, ShortAligned | ShortUnaligned);
    let after_record = if short {
        Neither("a positive stride shorter than the payload always stops at record fit")
    } else {
        Both
    };
    let record_fit = match class {
        Zero => Neither("zero stride skips the record check"),
        ShortAligned | ShortUnaligned => Fail("unsigned inner offset plus payload is at least the payload"),
        _ => Both,
    };
    let typed_stride = if class == Equal {
        Pass("the typed stride gate compares stride with the proved payload width")
    } else {
        Fail("the typed stride gate requires equality with the payload width")
    };

    [
        (CopyStoreAddress, 0, "store_address_lowered", Both),
        (CopyStoreSpan, 0, "store_address_span", Both),
        (CopyStoreAffine, 0, "store_address_affine", Both),
        (CopyStoreAgree, 0, "store_terms_agree", Both),
        (CopyStoreCoeff, 0, "store_dword_coefficient", Both),
        (CopyStoreStep, 0, "store_dense_step", Both),
        (CopyStoreStep, 1, "store_step_extent_fits", Pass(
            "a dense prefix step is its last lane offset plus one element, both bounded by the indexed address span limit below 2^49")),
        (CopyStoreTile, 0, "store_tile_slot_available", Both),
        (CopyStoreHoles, 0, "store_tile_complete", Both),
        (CopyGuardRank, 0, "guard_uses_store_lane_rank", Both),
        (CopyStoreDesc, 0, "store_descriptor_read", Pass(
            "the decoder requires four entry SGPR slots; a missing slot value is unresolved")),
        (CopyStoreDescFlags, 1, "plain_buffer_addressing", Both),
        (CopyStoreDescFlags, 2, "typed_buffer_fills_stride", typed_stride),
        (CopyStoreBase, 0, "store_at_or_above_base", Pass(
            "the affine constant evaluates at lane zero and adds an unsigned index*stride+offset to the same base")),
        (CopyStoreExtent, 0, "first_store_in_descriptor", Both),
        (CopyStoreStride, 0, "store_record_offset_lowered", inner_check(
            "lowering the earlier indexed address already lowered this same inner expression")),
        (CopyStoreStride, 1, "store_record_offset_span", inner_check(
            "the earlier indexed address span already bounded this expression over the same unclipped launch")),
        (CopyStoreStride, 2, "store_fits_record_stride", record_fit),
        (CopyStoreStride, 3, "store_checks_record_stride", checked_record),
        (CopyElements, 0, "store_prefix_nonempty", after_record),
        (CopyLimit, 0, "store_prefix_within_forward_limit", after_record),
        (CopyOverlap, 0, "store_source_disjoint", after_record),
    ]
}

fn audit_indexed_store_layout() -> BTreeSet<&'static str> {
    use copyproof::copy_witnesses::{StrideClass, indexed_store_variants};
    let mut reached = BTreeMap::new();
    indexed_store_variants(|scope, wave, width, stride, label| {
        let class = StrideClass::of(stride, width);
        for (check, part, route, _) in indexed_store_decisions(class) {
            for taken in [true, false] {
                if has_indexed_store_branch(scope, check, part, route, taken) {
                    reached.entry((wave, class, check, part, route, taken)).or_insert((width, stride, label));
                }
            }
        }
    });

    // ISA Tables 32, 33 and 37 bound every decoded indexed address to
    // 48-bit base + u32 index * 14-bit stride + u32 offset. After affine
    // agreement all surviving stores have the same positive dense steps.
    // In a varying prefix the last lane's displacement and the element
    // are each at most that address bound. Their sum fits in u64.
    let max_address = (1u128 << 48) - 1 + u128::from(u32::MAX) * ((1 << 14) - 1) + u128::from(u32::MAX);
    assert!(max_address < 1 << 49 && 2 * max_address < u128::from(u64::MAX));

    let mut rows = BTreeSet::new();
    println!("wave\tstride class\tpredicate\tpass fixture\tfail fixture\tunreachable-outcome proof");
    for wave in [32, 64] {
        for class in StrideClass::ALL {
            for (check, part, route, domain) in indexed_store_decisions(class) {
                let pass = reached.get(&(wave, class, check, part, route, true));
                let fail = reached.get(&(wave, class, check, part, route, false));
                let (expected, proof) = match domain {
                    Reach::Both => ((true, true), "-"),
                    Reach::Pass(proof) => ((true, false), proof),
                    Reach::Fail(proof) => ((false, true), proof),
                    Reach::Neither(proof) => ((false, false), proof),
                };
                assert_eq!((pass.is_some(), fail.is_some()), expected,
                    "wave{wave} {class:?} {} part {part} {route}: pass={pass:?}, fail={fail:?}, proof={proof}",
                    check.rule().metadata().0);
                let show = |fixture: Option<&(u8, u32, &'static str)>| {
                    fixture.map_or_else(|| "-".into(), |(width, stride, label)| format!("{label} ({width} dwords, stride {stride})"))
                };
                println!("{wave}\t{class:?}\t{route}\t{}\t{}\t{proof}", show(pass), show(fail));
                rows.insert(check.rule().metadata().0);
            }
        }
    }
    assert_eq!(rows.len(), 17);
    rows
}

#[test]
fn copy_operand_variants_preserve_descriptor_and_indexed_store_behavior() {
    audit_descriptor_variants();
    audit_indexed_store_layout();
}
