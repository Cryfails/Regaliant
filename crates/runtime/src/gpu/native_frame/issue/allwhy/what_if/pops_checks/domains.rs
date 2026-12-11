//! Source domains for the POPS and LOD audit. Fixture traces cannot change
//! the expected set or establish unreachability.
use super::{ExpectedOutcome, InputKind, registry};
use crate::gpu::native_frame::issue::allwhy::what_if::emission_checks::source_order as ordered;
use rdna::translate::{Stage, pops::seal_domain};
use std::collections::BTreeSet;

const POPS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/pops.rs"
));
const DECISIONS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/pops/decisions.rs"
));
const EMITTER: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/mod.rs"
));
const LOD: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../rdna/src/translate/lodfeed.rs"
));

pub(super) fn retained_special_use() -> bool {
    // No protocol: uses_special is false for every instruction. Protocol:
    // checked successors cannot enter the removed poll, and the stray guard
    // checks every instruction outside it except the one unique release.
    ordered(
        POPS,
        &[
            "uses_special |= poll || is_packer(i) || is_done(i)",
            "if !uses_special {",
            "check_reads(code, raw, None",
            "trace.check(RELEASE_SHAPE",
            "if (start..body).contains(&at) || at == release",
            "trace.check(STRAY_POP",
            "region.memory = prove_boundaries",
            "check_reads(code, raw, Some",
        ],
    ) && ordered(
        POPS,
        &[
            "matched.filter(|(r, _)| at == r.start)",
            "[Some(r.body), None]",
            "trace.check(VALID_USE",
        ],
    ) && ordered(
        DECISIONS,
        &[
            "if !(is_packer(instruction) || reads_exit(instruction) || is_done(instruction))",
            "region.is_some_and(|region| at == region.release)",
        ],
    ) && DECISIONS.contains(
        "!(region.start..region.body).contains(&next) || instruction.branch_target().is_none()",
    )
}

pub(super) fn entry_phase() -> bool {
    // Any path reaching the body takes the synthetic start->body edge.
    // Induct along the strict instruction order: before that edge a path
    // starts at phase zero, and neither the body nor release can update it.
    ordered(
        POPS,
        &[
            "states[0] = Some((0u8, 0u8))",
            "if at == region.start",
            "[Some(region.body), None]",
            "trace.check(FORWARD_FLOW",
            "if at == region.body",
            "trace.check(START_PHASE",
            "phase = 1",
            "if at == region.release",
            "phase = 2",
            "states[next] = Some((phase, outstanding))",
        ],
    ) && ordered(
        DECISIONS,
        &[
            "if release >= body",
            "if next > at",
            "next != region.body || at == region.start",
        ],
    )
}

pub(super) fn every_forward_path_terminates() -> bool {
    // A nonterminal reachable node has at least one strictly greater
    // successor in this finite decoded program. The maximal reachable node
    // therefore must be terminal. END_PHASE checks all such nodes before
    // completion, so arriving without setting completed is impossible.
    ordered(
        POPS,
        &[
            "states[0] = Some((0u8, 0u8))",
            "let mut completed = false",
            "trace.check(FORWARD_FLOW",
            "if i.is_endpgm()",
            "trace.check(END_PHASE",
            "completed = true",
            "trace.check(NEXT_EDGE",
            "states[next] = Some((phase, outstanding))",
            "trace.check(COMPLETED",
        ],
    ) && ordered(
        DECISIONS,
        &["if next > at", "if phase == 2", "if edges[0].is_some()"],
    ) && ordered(
        POPS,
        &[
            "fn successors",
            "let next = (at + 1 < code.len()).then_some(at + 1)",
            "Some(branch(i, code)?)",
            "Some([next, None])",
        ],
    )
}

pub(super) fn lod_offsets_are_total() -> bool {
    // Let S be the image_tables value set on past the declaration loop.
    // Sorting and deduplication preserve S for arbitrary PC values and
    // aliasing between resources. Allocation makes exactly one offset per
    // element of S. The only consumer selects its lookup PC from S.
    ordered(
        EMITTER,
        &[
            "tr.image_tables.insert(i, load)",
            "tr.image_tables.insert(i, load?)",
            "tr.image_tables.values().copied().collect()",
            "table_pcs.sort()",
            "table_pcs.dedup()",
            "for pc in table_pcs",
            "tr.table_offsets.insert(pc, v)",
            "emit_body::<",
        ],
    ) && EMITTER.matches("tr.image_tables.insert(").count() == 2
        && EMITTER.matches("tr.table_offsets.insert(").count() == 1
        && !EMITTER.contains("tr.image_tables.clear()")
        && !EMITTER.contains("tr.table_offsets.remove(")
        && ordered(
            LOD,
            &[
                "tr.image_tables.get(&r).copied()",
                "lod_offset(&tr.table_offsets, ins.pc, pc)",
            ],
        )
        && LOD.contains("match offsets.get(&pc)")
}

pub(super) fn validate_registry(entries: &[registry::Entry<'_>]) {
    use ExpectedOutcome::{Fail, Pass};
    let stages = [Stage::Vertex, Stage::Fragment, Stage::Compute];
    let mut checked = BTreeSet::new();
    for entry in entries {
        let predicate = entry.binding.predicate;
        if !(predicate.starts_with("pops.") || predicate.starts_with("lod."))
            || !checked.insert(predicate)
        {
            continue;
        }
        let expected: BTreeSet<_> = match predicate {
            // RDNA2 ISA §13.1.5, OP and the entire 16-bit immediate range.
            "pops.message" => {
                let mut classes = BTreeSet::new();
                for op in [0, 16, 17] {
                    let mut inst = rdna::decode(&[0xbf80_0000 | op << 16], 0).unwrap();
                    for immediate in 0..=u32::from(u16::MAX) {
                        inst.w0 = 0xbf80_0000 | op << 16 | immediate;
                        let outcome = match (op, immediate & 15, immediate) {
                            (16, 7, unaliased) if unaliased != 7 => Fail,
                            (17, 7, _) => Fail,
                            _ => Pass,
                        };
                        classes.insert((seal_domain::message_class(&inst), outcome));
                    }
                }
                classes
            }
            // Retained ordinary sources and the single special scalar
            // read are independent of the actual stage selector.
            "pops.exit_operand" => stages
                .into_iter()
                .flat_map(|stage| {
                    [false, true].map(|poll| {
                        (
                            seal_domain::exit_class(stage, poll),
                            if poll && stage != Stage::Fragment {
                                Fail
                            } else {
                                Pass
                            },
                        )
                    })
                })
                .collect(),
            "pops.protocol_stage" => stages
                .into_iter()
                .map(|stage| {
                    (
                        seal_domain::stage_class(stage),
                        if stage == Stage::Fragment { Pass } else { Fail },
                    )
                })
                .collect(),
            "pops.release_immediate" => {
                let mut combined = rdna::decode(&[0xbf9e_0000], 0).unwrap();
                let legacy = rdna::decode(&[0xbf90_0007], 0).unwrap();
                (0..=u32::from(u16::MAX))
                    .map(|immediate| {
                        combined.w0 = 0xbf9e_0000 | immediate;
                        (
                            seal_domain::release_class(&combined),
                            if immediate == 0 { Pass } else { Fail },
                        )
                    })
                    .chain([(seal_domain::release_class(&legacy), Pass)])
                    .collect()
            }
            "pops.early_termination" => (0..=2)
                .flat_map(|phase| {
                    [false, true].map(|active| {
                        (
                            seal_domain::termination_class(phase, active),
                            if active && phase < 2 { Fail } else { Pass },
                        )
                    })
                })
                .collect(),
            // LOAD_COLLISION_WAVEID is one independent register bit.
            "pops.delivery" => [("enabled", Pass), ("disabled", Fail)]
                .into_iter()
                .collect(),
            "pops.collision_range" => [("packed-collision-inputs", Pass)].into_iter().collect(),
            // MIMG's table loads and its separately classified storage
            // or atomic writes form the two uses of an analysed table.
            "lod.table_write" => [("sampled-table", Pass), ("written-table", Fail)]
                .into_iter()
                .collect(),
            "lod.table_offset" => [("s_load", Pass), ("s_buffer_load", Pass)]
                .into_iter()
                .collect(),
            "pops.valid_use" | "pops.start_phase" | "pops.completed" => {
                [("premise", Pass)].into_iter().collect()
            }
            _ => {
                assert_eq!(
                    entry.kind,
                    InputKind::Premise,
                    "{predicate} needs a varied domain"
                );
                [("premise", Pass), ("premise", Fail)].into_iter().collect()
            }
        };
        let registered: BTreeSet<_> = entries
            .iter()
            .filter(|other| other.binding.predicate == predicate)
            .map(|other| (other.class, other.binding.outcome))
            .collect();
        assert_eq!(expected, registered, "legal input classes for {predicate}");
    }
}
