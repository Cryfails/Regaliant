//! One-way comparison of frozen title predictions with terminal old-core receipts.

use std::fmt::{Debug, Write};
use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;

use parking_lot::Mutex;

use super::game::{GameField, TraceId};
use super::predict::PredictedWalk;
use super::witness::{self, Member, SettledWalk, WitnessField, WitnessGap};

const BANKS: usize = 4;
const PARTIAL_CAP: usize = 4096;

#[derive(Clone, Copy)]
struct Field {
    name: &'static str,
    trace: TraceId,
}

const fn field(name: &'static str, reason: &'static str, next_rva: u32) -> Field {
    Field {
        name,
        trace: TraceId { reason, next_rva },
    }
}

const FIELDS: [Field; 24] = [
    field("argument.base", "indirect_descriptor_base", 0xad8c77),
    field("argument.offset", "mask_or_pass_order", 0xad8ef4),
    field("argument.modifier", "selected_stage_version", 0x1d10b70),
    field("argument.index_count", "reaching_device_record", 0xad8f11),
    field(
        "argument.instance_count",
        "reaching_device_record",
        0xad8f11,
    ),
    field("argument.first_index", "reaching_device_record", 0xad8f11),
    field("argument.vertex_offset", "reaching_device_record", 0xad8f11),
    field(
        "argument.first_instance",
        "reaching_device_record",
        0xad8f11,
    ),
    field(
        "argument.instance_location",
        "programmed_instance_sgpr",
        0x1d0b110,
    ),
    field("stage.vertex", "registered_entry_and_inheritance", 0x914234),
    field("stage.pixel", "registered_entry_and_inheritance", 0x914237),
    field(
        "spec.vertex",
        "complete_user_registers_and_formats",
        0x914234,
    ),
    field(
        "spec.pixel",
        "complete_user_registers_and_formats",
        0x914237,
    ),
    field("pipeline.key", "effective_inherited_registers", 0x1d182f0),
    field(
        "pass.attachments",
        "attachment_and_rendering_instance",
        0x9113a0,
    ),
    field("dynamic.state", "effective_register_pairs", 0x911900),
    field("slot.layout", "independent_shader_load_plan", 0xa8248c),
    field("slot.generation", "last_descriptor_refresh", 0xa857ec),
    field(
        "slot.sampler_constants",
        "last_ordered_table_write",
        0xa00d6b,
    ),
    field(
        "stream.selection",
        "mesh_publication_and_compacted_buffer",
        0xada5f5,
    ),
    field("index.base", "prior_effective_index_setters", 0xad8e38),
    field("index.count", "prior_effective_index_count", 0xad8e75),
    field("index.width", "prior_effective_index_type", 0xad8e91),
    field(
        "exit.state",
        "authoritative_post_state_and_neighbor",
        0xad8f19,
    ),
];

#[derive(Clone, Copy, Default)]
struct Total {
    equal: u64,
    different: u64,
    not_readable: u64,
    coverage_gap: u64,
}

#[derive(Clone, Copy)]
enum Outcome {
    Equal,
    Different,
    NotReadable,
    Gap,
}

impl Total {
    fn count(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::Equal => self.equal += 1,
            Outcome::Different => self.different += 1,
            Outcome::NotReadable => self.not_readable += 1,
            Outcome::Gap => self.coverage_gap += 1,
        }
    }

    fn required(self) -> u64 {
        self.equal + self.different + self.not_readable + self.coverage_gap
    }
}

struct Example {
    key: super::span::WalkId,
    occurrence: super::witness::Occurrence,
    game: u64,
    witness: u64,
}

pub(super) struct Counts {
    leaves: [Total; FIELDS.len()],
    walks: [Total; FIELDS.len()],
    trace: [Option<TraceId>; FIELDS.len()],
    diff: [Option<Example>; FIELDS.len()],
    partial: Vec<Member>,
    issued: u64,
    executed: u64,
    zero_records: u64,
    with_issued: u64,
    upper_unmatched: u64,
    lower_unmatched: u64,
    partial_seen: u64,
    partial_drop: u64,
    incomplete: u64,
}

impl Counts {
    fn new() -> Self {
        Self {
            leaves: [Total::default(); FIELDS.len()],
            walks: [Total::default(); FIELDS.len()],
            trace: [None; FIELDS.len()],
            diff: std::array::from_fn(|_| None),
            partial: Vec::new(),
            issued: 0,
            executed: 0,
            zero_records: 0,
            with_issued: 0,
            upper_unmatched: 0,
            lower_unmatched: 0,
            partial_seen: 0,
            partial_drop: 0,
            incomplete: 0,
        }
    }
}

type Bank = Option<(u64, Counts)>;
static REPORTS: OnceLock<Mutex<[Bank; BANKS]>> = OnceLock::new();

pub(super) fn fold(predicted: &PredictedWalk, settled: &SettledWalk) {
    let reports = REPORTS.get_or_init(|| Mutex::new(std::array::from_fn(|_| None)));
    let Some(mut reports) = reports.try_lock() else {
        witness::DROPS.fetch_add(1, Relaxed);
        return;
    };
    let epoch = settled.id().epoch;
    let bank = &mut reports[epoch as usize % BANKS];
    if bank.as_ref().is_some_and(|(current, _)| *current > epoch) {
        witness::DROPS.fetch_add(1, Relaxed);
        return;
    }
    if bank.as_ref().is_none_or(|(current, _)| *current != epoch) {
        *bank = Some((epoch, Counts::new()));
    }
    if let Some((_, counts)) = bank {
        compare(predicted, settled, counts);
    }
}

/// Suppression is still unproved. Only the singleton with a covered span and
/// one executed member can be matched without inspecting the tested operands.
fn unique_pair(predicted: usize, settled: &SettledWalk) -> Option<&Member> {
    if settled.covered() && predicted == 1 && settled.issued() == 1 && settled.members().len() == 1
    {
        settled
            .members()
            .first()
            .filter(|member| !member.draw.clear_substitution)
    } else {
        None
    }
}

fn compare(predicted: &PredictedWalk, settled: &SettledWalk, out: &mut Counts) {
    out.issued += settled.issued();
    out.executed += settled.members().len() as u64;
    out.zero_records += settled.zero_records();
    out.with_issued += u64::from(settled.issued() != 0);
    out.incomplete += u64::from(!settled.covered());
    // The game attachment key is unavailable. Preserve actual lower evidence
    // in the tracing bucket without assigning a repetition/key identity.
    for witness in settled.members() {
        out.partial_seen += 1;
        if out.partial.len() < PARTIAL_CAP {
            out.partial.push(*witness);
        } else {
            out.partial_drop += 1;
        }
    }
    let Ok(members) = predicted.members().get() else {
        out.lower_unmatched += settled.issued();
        return;
    };
    let paired = unique_pair(members.len(), settled);
    out.upper_unmatched += members.len() as u64 - u64::from(paired.is_some());
    out.lower_unmatched += settled.issued().saturating_sub(u64::from(paired.is_some()));
    let mut rollup = [None; FIELDS.len()];
    for member in members {
        let arg = member.argument();
        let mut leaves = [Outcome::NotReadable; FIELDS.len()];
        let base = arg.base().get().copied();
        let offset = Ok(u64::from(arg.byte_offset()));
        let gap = WitnessField::Missing(WitnessGap::NoMember);
        let index_input = member.index();
        let actual = |value: Option<u64>| value.map_or_else(|| gap.clone(), WitnessField::Resolved);
        // The accepted extent and singleton establish correspondence on their
        // own. None of these operands selects a lower record.
        for (index, game, witness) in [
            (0, base, actual(paired.map(|m| m.operands.base))),
            (
                1,
                offset,
                actual(paired.map(|m| u64::from(m.operands.offset))),
            ),
            (
                20,
                index_input.base.get().copied(),
                actual(paired.map(|m| m.operands.index_base)),
            ),
            (
                21,
                index_input.count.get().map(|&v| u64::from(v)),
                actual(paired.map(|m| u64::from(m.operands.index_count))),
            ),
            (
                22,
                index_input.width.get().map(|&v| u64::from(v)),
                actual(paired.and_then(|m| m.operands.index_width.map(u64::from))),
            ),
        ] {
            leaves[index] = match (game, witness) {
                (Err(trace), _) => {
                    out.trace[index].get_or_insert(trace);
                    Outcome::NotReadable
                }
                (Ok(_), WitnessField::Missing(_)) => Outcome::Gap,
                (Ok(game), WitnessField::Resolved(witness)) if game == witness => Outcome::Equal,
                (Ok(game), WitnessField::Resolved(witness)) => {
                    let member = paired.unwrap();
                    out.diff[index].get_or_insert(Example {
                        key: settled.id(),
                        occurrence: member.occurrence,
                        game,
                        witness,
                    });
                    Outcome::Different
                }
            };
        }
        for (i, result) in leaves.into_iter().enumerate().take(FIELDS.len() - 1) {
            out.leaves[i].count(result);
            rollup[i] = Some(rollup[i].map_or(result, |previous| stronger(previous, result)));
        }
    }
    rollup[FIELDS.len() - 1] = Some(Outcome::NotReadable);
    for (i, result) in rollup.into_iter().enumerate() {
        if let Some(result) = result {
            out.walks[i].count(result);
        }
    }
}

fn stronger(a: Outcome, b: Outcome) -> Outcome {
    match (a, b) {
        (Outcome::Different, _) | (_, Outcome::Different) => Outcome::Different,
        (Outcome::NotReadable, _) | (_, Outcome::NotReadable) => Outcome::NotReadable,
        (Outcome::Gap, _) | (_, Outcome::Gap) => Outcome::Gap,
        _ => Outcome::Equal,
    }
}

pub(super) fn render(epoch: u64, rows: &mut String) {
    let read = REPORTS.get().and_then(|reports| reports.try_lock());
    let empty = Counts::new();
    let counts = read
        .as_ref()
        .and_then(|banks| banks[epoch as usize % BANKS].as_ref())
        .filter(|(stored, _)| *stored == epoch)
        .map_or(&empty, |(_, counts)| counts);
    let _ = writeln!(
        rows,
        "NPASS LOWER epoch={epoch} issued={} zero_record={} executed={} with_issued={} upper_unmatched={} lower_unmatched={} incomplete={} pending={} drops={} discarded={} failed={}",
        counts.issued,
        counts.zero_records,
        counts.executed,
        counts.with_issued,
        counts.upper_unmatched,
        counts.lower_unmatched,
        counts.incomplete,
        witness::PENDING.load(Relaxed),
        witness::DROPS.load(Relaxed),
        witness::DISCARDS.load(Relaxed),
        witness::FAILED.load(Relaxed)
    );
    let _ = writeln!(
        rows,
        "NPASS KEY complete=0 partial={} first=0 repeat=0 stable_repeat=0 changed_repeat=0 stability_unknown={} full_drop={}",
        counts.partial_seen, counts.partial_seen, counts.partial_drop
    );
    for (i, field) in FIELDS.iter().enumerate() {
        for (unit, value) in [("member", counts.leaves[i]), ("walk", counts.walks[i])] {
            let _ = writeln!(
                rows,
                "NPASS FIELD unit={unit} field={} required={} equal={} different={} not_readable={} coverage_gap={} absent=0 inapplicable=0",
                field.name,
                value.required(),
                value.equal,
                value.different,
                value.not_readable,
                value.coverage_gap
            );
        }
        let trace = counts.trace[i].unwrap_or(field.trace);
        let _ = writeln!(
            rows,
            "NPASS TRACE field={} reason={} count={} next_rva={:#x} example=0",
            field.name,
            trace.reason,
            counts.leaves[i]
                .not_readable
                .max(counts.walks[i].not_readable),
            trace.next_rva
        );
        if let Some(example) = &counts.diff[i] {
            let _ = writeln!(
                rows,
                "NPASS DIFF field={} key={:?} occurrence={:?} game={:#x} witness={:#x} count={}",
                field.name,
                example.key,
                example.occurrence,
                example.game,
                example.witness,
                counts.leaves[i].different
            );
        }
    }
}
