//! One-way comparison of frozen title predictions with terminal old-core receipts.

use std::fmt::{Debug, Write};
use std::sync::atomic::Ordering::Relaxed;

use parking_lot::Mutex;

use super::game::{GameField, TraceId};
use super::predict::PredictedWalk;
use super::witness::{self, Member, SettledWalk, WitnessField, WitnessGap};

const BANKS: usize = 4;
const PARTIAL_CAP: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum SourceClass {
    Title = 1,
    CardData = 2,
    Command = 3,
}

#[derive(Clone, Copy)]
struct Field {
    name: &'static str,
    trace: TraceId,
    class: SourceClass,
}

const fn field(name: &'static str, reason: &'static str, next_rva: u32) -> Field {
    Field {
        name,
        trace: TraceId { reason, next_rva },
        class: SourceClass::Title,
    }
}

const fn card_data(name: &'static str, reason: &'static str, next_rva: u32) -> Field {
    Field { class: SourceClass::CardData, ..field(name, reason, next_rva) }
}

const fn command(name: &'static str, next_rva: u32) -> Field {
    Field { class: SourceClass::Command, ..field(name, "command_word", next_rva) }
}

const FIELDS: [Field; 24] = [
    field("argument.base", "indirect_descriptor_base", 0xad8c77),
    field("argument.offset", "mask_or_pass_order", 0xad8ef4),
    field("argument.modifier", "selected_stage_version", 0x1d10b70),
    card_data("argument.index_count", "reaching_device_record", 0xad8f11),
    card_data(
        "argument.instance_count",
        "reaching_device_record",
        0xad8f11,
    ),
    card_data("argument.first_index", "reaching_device_record", 0xad8f11),
    card_data("argument.vertex_offset", "reaching_device_record", 0xad8f11),
    card_data(
        "argument.first_instance",
        "reaching_device_record",
        0xad8f11,
    ),
    command("argument.instance_location", 0x1d0b110),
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
    command("pipeline.key", 0x1d182f0),
    command("pass.attachments", 0x9113a0),
    command("dynamic.state", 0x911900),
    field("slot.layout", "independent_shader_load_plan", 0xa8248c),
    card_data("slot.generation", "last_descriptor_refresh", 0xa857ec),
    card_data(
        "slot.sampler_constants",
        "last_ordered_table_write",
        0xa00d6b,
    ),
    card_data(
        "stream.selection",
        "mesh_publication_and_compacted_buffer",
        0xada5f5,
    ),
    field("index.base", "prior_effective_index_setters", 0xad8e38),
    field("index.count", "prior_effective_index_count", 0xad8e75),
    field("index.width", "prior_effective_index_type", 0xad8e91),
    command("exit.state", 0xad8f19),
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
static REPORTS: Mutex<[Bank; BANKS]> = Mutex::new([const { None }; BANKS]);

pub(super) fn fold(predicted: &PredictedWalk, settled: &SettledWalk) {
    let Some(mut reports) = REPORTS.try_lock() else {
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

/// A qualifying title bit can issue at most one indexed packet. A complete
/// lower range with the same multiplicity proves order without using operands
/// as keys. A receipt's packet position also preserves any known zero record.
fn ordered_pairs(predicted: usize, settled: &SettledWalk) -> Option<&[usize]> {
    if !settled.covered() || settled.issued() != predicted as u64 {
        return None;
    }
    let positions = settled.positions()?;
    (positions.len() == settled.members().len()
        && positions.iter().all(|&index| index < predicted)
        && positions.windows(2).all(|pair| pair[0] < pair[1])
        && settled.members().windows(2).all(|pair| pair[0].occurrence < pair[1].occurrence)
        && settled.members().iter().all(|member| {
            member.occurrence.expanded_ordinal == 0 && !member.draw.clear_substitution
        })).then_some(positions)
}

pub(super) fn matched(predicted: &PredictedWalk, settled: &SettledWalk) -> u64 {
    predicted.members().get().ok()
        .and_then(|members| ordered_pairs(members.len(), settled))
        .map_or(0, |positions| positions.len() as u64)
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
    let positions = ordered_pairs(members.len(), settled).unwrap_or_default();
    out.upper_unmatched += members.len() as u64 - positions.len() as u64;
    out.lower_unmatched += settled.issued().saturating_sub(positions.len() as u64);
    let mut pairs = positions.iter().copied().zip(settled.members()).peekable();
    let mut rollup = [None; FIELDS.len()];
    for (ordinal, member) in members.iter().enumerate() {
        let paired = if pairs.peek().is_some_and(|&(position, _)| position == ordinal) {
            pairs.next().map(|(_, witness)| witness)
        } else {
            None
        };
        let arg = member.argument();
        let mut leaves = [Outcome::NotReadable; FIELDS.len()];
        let base = arg.base().get().copied();
        let offset = Ok(u64::from(arg.byte_offset()));
        let gap = WitnessField::Missing(WitnessGap::NoMember);
        let index_input = member.index();
        let actual = |value: Option<u64>| value.map_or_else(|| gap.clone(), WitnessField::Resolved);
        // Only the independently matched position selects a lower record.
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
    let read = REPORTS.try_lock();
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
        let trace = counts.trace[i].unwrap_or(field.trace);
        for (unit, value) in [("member", counts.leaves[i]), ("walk", counts.walks[i])] {
            let reason = if value.not_readable != 0 || field.class != SourceClass::Title {
                trace.reason
            } else {
                "none"
            };
            let _ = writeln!(
                rows,
                "NPASS FIELD unit={unit} field={} class={} reason={reason} next_rva={:#x} required={} equal={} different={} not_readable={} coverage_gap={} absent=0 inapplicable=0",
                field.name,
                field.class as u8,
                trace.next_rva,
                value.required(),
                value.equal,
                value.different,
                value.not_readable,
                value.coverage_gap
            );
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::game::{GameMemory, GameScope, read_walk};
    use crate::gpu::native_pass::predict::{GameMaps, predict};
    use crate::gpu::native_pass::witness::{DrawEvidence, IndirectOperands, Occurrence};

    fn prediction(base_available: bool) -> PredictedWalk {
        prediction_with_members(base_available, 1)
    }

    fn prediction_with_members(base_available: bool, count: u16) -> PredictedWalk {
        let read = |address, dest: &mut [u8]| {
            match address {
                0x10020 => dest.copy_from_slice(&[0; 8]),
                0x20064 => dest.copy_from_slice(&count.to_le_bytes()),
                0x30000 => dest.copy_from_slice(&((1u64 << count) - 1).to_le_bytes()),
                0x20040 if base_available => dest.copy_from_slice(&0x70000u64.to_le_bytes()),
                0x20050 => dest.copy_from_slice(&0x80000u64.to_le_bytes()),
                0x80000 => {
                    dest.fill(0);
                    dest[32..40].copy_from_slice(&0x90000u64.to_le_bytes());
                }
                0x90000 => dest.chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&1u32.to_le_bytes())),
                0x20060 => dest.copy_from_slice(&[0; 4]),
                _ => return None,
            }
            Some(())
        };
        let memory = GameMemory::new(&read);
        let scope =
            GameScope::single_mask_kind_zero(0x20000, 0x30000, 0x10000, 0x40000, &memory).unwrap();
        predict(&read_walk(&scope, &memory), &GameMaps)
    }

    fn lower(offset: u32) -> Member {
        Member {
            occurrence: Occurrence {
                queue: u32::MAX,
                submit: 1,
                original_ordinal: 1,
                accepted_ordinal: 0,
                invocation: 1,
                replay: 0,
                packet_offset: 0,
                expanded_ordinal: 0,
            },
            operands: IndirectOperands {
                base: 0x70000,
                offset,
                index_base: 0x80000,
                index_count: 9,
                index_width: Some(2),
                instance_location: None,
                words: Some([9, 1, 0, (-2i32) as u32, 5]),
            },
            draw: DrawEvidence::cached(Some((0x80000, 2))),
        }
    }

    #[test]
    fn poisoned_operand_cannot_change_prediction_or_hide_the_difference() {
        let predicted = prediction(true);
        let mut counts = Counts::new();
        compare(
            &predicted,
            &SettledWalk::fixture(true, vec![lower(0)]),
            &mut counts,
        );
        compare(
            &predicted,
            &SettledWalk::fixture(true, vec![lower(20)]),
            &mut counts,
        );
        compare(
            &predicted,
            &SettledWalk::fixture(false, Vec::new()),
            &mut counts,
        );
        assert_eq!(predicted, prediction(true));
        assert_eq!(counts.leaves[0].equal, 2);
        assert_eq!(counts.leaves[1].equal, 1);
        assert_eq!(counts.leaves[1].different, 1);
        assert_eq!(counts.leaves[1].coverage_gap, 1);
        assert_eq!(counts.leaves[1].required(), 3);
        assert_eq!(counts.walks[1].required(), 3);
    }

    #[test]
    fn covered_order_matches_multiple_members_without_using_offsets_as_keys() {
        let predicted = prediction_with_members(true, 2);
        let first = lower(0);
        let mut second = lower(400);
        second.occurrence.packet_offset = 20;
        let settled = SettledWalk::fixture(true, vec![first, second]);
        assert_eq!(matched(&predicted, &settled), 2);
        let mut counts = Counts::new();
        compare(&predicted, &settled, &mut counts);
        assert_eq!(counts.leaves[1].equal, 1);
        assert_eq!(counts.leaves[1].different, 1);
        assert_eq!(matched(&predicted, &SettledWalk::fixture(true, vec![first])), 0);
        assert_eq!(matched(&predicted, &SettledWalk::fixture(true, vec![first, first])), 0);
        assert_eq!(matched(&predicted, &SettledWalk::fixture(false, vec![first, second])), 0);
    }

    #[test]
    fn bounded_late_write_leaves_the_positional_member_comparable() {
        let predicted = prediction(true);
        let origin = super::super::span::edited_fixture_origin(predicted.clone());
        assert_eq!(origin.span_index(0x1000, 5), Some(0));
        assert_eq!(origin.span_index(0x1004, 5), None);
        let mut packet = lower(0);
        packet.occurrence.invocation = origin.number;
        let settled = SettledWalk::fixture(true, vec![packet]);
        let mut counts = Counts::new();
        compare(&predicted, &settled, &mut counts);
        assert_eq!(matched(&predicted, &settled), 1);
        assert_eq!(counts.issued, 1);
        assert_eq!(counts.leaves[1].equal, 1);
    }

    #[test]
    fn command_only_instance_location_stays_unreadable_with_a_legacy_receipt() {
        let mut legacy = lower(0);
        legacy.operands.instance_location = Some(0x8c);
        let settled = SettledWalk::fixture(true, vec![legacy]);
        let mut counts = Counts::new();
        compare(&prediction(true), &settled, &mut counts);
        assert_eq!(FIELDS[8].class, SourceClass::Command);
        assert_eq!(FIELDS[8].trace.reason, "command_word");
        assert_eq!(FIELDS[8].trace.next_rva, 0x1d0b110);
        assert_eq!(counts.leaves[8].not_readable, 1);
        assert_eq!(counts.leaves[8].equal, 0);
        assert_eq!(counts.leaves[1].equal, 1);
        assert_eq!(FIELDS[3].class, SourceClass::CardData);
        assert_eq!(counts.leaves[3].not_readable, 1);
    }

    #[test]
    fn a_witness_cannot_supply_a_missing_game_field() {
        let mut counts = Counts::new();
        compare(
            &prediction(false),
            &SettledWalk::fixture(true, vec![lower(0)]),
            &mut counts,
        );
        assert_eq!(counts.leaves[0].not_readable, 1);
        assert_eq!(counts.leaves[0].equal, 0);
        assert_eq!(counts.leaves[1].equal, 1);
        assert_eq!(counts.partial_seen, 1);
    }
}
