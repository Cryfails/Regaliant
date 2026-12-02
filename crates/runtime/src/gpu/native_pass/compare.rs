//! One-way comparison of frozen title predictions with terminal old-core receipts.

use std::fmt::{Debug, Write};
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::game::{TraceId, INSTANCE_BINDING};
use super::predict::PredictedWalk;
use super::span::{Mailbox, Submitted};
use super::witness::{self, JoinGap, Member, SettledWalk, WitnessField, WitnessGap};

const COMPLETIONS: usize = 4096;
const COMPLETION_PROBES: usize = 16;
const PARTIAL_CAP: usize = 4096;
const ARGUMENT_RECORD_FIELDS: std::ops::Range<usize> = 3..8;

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

const INSTANCE_LOCATION: usize = 8;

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
    field("argument.instance_location", INSTANCE_BINDING.reason, INSTANCE_BINDING.next_rva),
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
    unmatched: [u64; JoinGap::NAMES.len()],
    repeated_invocations: u64,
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
            unmatched: [0; JoinGap::NAMES.len()],
            repeated_invocations: 0,
        }
    }
}

struct Completion {
    submitted: Arc<Submitted>,
    span: usize,
    settled: SettledWalk,
}

impl Drop for Completion {
    fn drop(&mut self) {
        HELD_MEMBERS.fetch_sub(self.settled.members().len(), Relaxed);
    }
}

static INBOX: OnceLock<Box<[Mailbox<Completion>]>> = OnceLock::new();
static WRITE_NEXT: AtomicUsize = AtomicUsize::new(0);
static HELD_MEMBERS: AtomicUsize = AtomicUsize::new(0);
static FULL: AtomicUsize = AtomicUsize::new(0);

pub(super) fn prepare() {
    INBOX.get_or_init(|| (0..COMPLETIONS).map(|_| Mailbox::new()).collect());
}

pub(super) fn publish(submitted: Arc<Submitted>, span: usize, mut settled: SettledWalk) {
    let Some(inbox) = INBOX.get() else { return };
    if HELD_MEMBERS.fetch_update(Relaxed, Relaxed, |used| {
        used.checked_add(settled.members().len()).filter(|&total| total <= witness::MAX_MEMBERS as usize)
    }).is_err() {
        FULL.fetch_add(1, Relaxed);
        witness::DROPS.fetch_add(1, Relaxed);
        // A full member arena still has space for a small coverage receipt.
        // Keep issued and executed counts and remove comparisons requiring a
        // witness that was dropped.
        settled.release_report_members();
    }
    let epoch = settled.id().epoch;
    let mut completion = Completion { submitted, span, settled };
    let start = WRITE_NEXT.fetch_add(1, Relaxed);
    for i in 0..COMPLETION_PROBES {
        let slot = &inbox[start.wrapping_add(i) & (COMPLETIONS - 1)];
        let _ = slot.take_if(|prior| prior.settled.id().epoch < epoch);
        match slot.put(completion) {
            Ok(()) => return,
            Err(returned) => completion = returned,
        }
    }
    FULL.fetch_add(1, Relaxed);
    witness::DROPS.fetch_add(1, Relaxed);
}

fn drain(epoch: u64) -> Counts {
    let mut counts = Counts::new();
    let Some(inbox) = INBOX.get() else { return counts };
    let mut completed: Vec<_> = inbox.iter().filter_map(|slot| {
        slot.take_if(|completion| completion.settled.id().epoch <= epoch)
            .filter(|completion| completion.settled.id().epoch == epoch)
    }).collect();
    completed.sort_unstable_by_key(|record| {
        let settled = &record.settled;
        (settled.id().activation, settled.executed() == 0)
    });
    let mut completed = completed.into_iter().peekable();
    while let Some(mut record) = completed.next() {
        let id = record.settled.id();
        while completed.peek().is_some_and(|next| next.settled.id() == id) {
            let Some(replay) = completed.next() else { break };
            counts.repeated_invocations += 1;
            counts.issued += replay.settled.issued();
            counts.executed += replay.settled.executed();
            counts.zero_records += replay.settled.zero_records();
            counts.lower_unmatched += replay.settled.issued().max(replay.settled.executed());
            if replay.settled.executed() != 0 {
                // Two submitted draws claim the same upper walk. Preserve all
                // lower counts and withhold the disputed upper matches.
                record.settled.withhold_pairs(JoinGap::RepeatedInvocation);
            }
        }
        record.settled.price_matched();
        let walk = &record.submitted.spans[record.span].walk;
        if let Some(sample) = walk.sample {
            sample.record_counts(record.settled.issued(), record.settled.join().pairs.len() as u64);
        }
        if let Some(predicted) = &walk.predicted {
            compare(predicted, &record.settled, &mut counts);
        }
    }
    counts
}

fn compare(predicted: &PredictedWalk, settled: &SettledWalk, out: &mut Counts) {
    out.issued += settled.issued();
    out.executed += settled.executed();
    out.partial_seen += settled.executed();
    out.partial_drop += settled.executed() - settled.members().len() as u64;
    out.zero_records += settled.zero_records();
    out.with_issued += u64::from(settled.issued() != 0);
    let join = settled.join();
    out.incomplete += u64::from(join.gaps.iter().any(|&count| count != 0));
    for (total, gap) in out.unmatched.iter_mut().zip(join.gaps) {
        *total += gap;
    }
    // The game attachment key is unavailable. Preserve actual lower evidence
    // in the tracing bucket without assigning a repetition/key identity.
    for witness in settled.members() {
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
    out.upper_unmatched += (members.len() - join.pairs.len()) as u64;
    let lower = settled.issued().max(settled.executed());
    out.lower_unmatched += lower.saturating_sub(join.pairs.len() as u64);
    let mut pairs = join.pairs.iter().peekable();
    let mut rollup = [None; FIELDS.len()];
    // Fields without a reader contribute the same outcome for every member.
    for i in 2..20 {
        if ARGUMENT_RECORD_FIELDS.contains(&i) || i == INSTANCE_LOCATION {
            continue;
        }
        out.leaves[i].not_readable += members.len() as u64;
        if !members.is_empty() {
            rollup[i] = Some(Outcome::NotReadable);
        }
    }
    for (ordinal, member) in members.iter().enumerate() {
        let paired = if pairs.peek().is_some_and(|&&(position, _)| position == ordinal) {
            pairs.next().map(|&(_, lower)| &settled.members()[lower])
        } else {
            None
        };
        let arg = member.argument();
        let base = arg.base().get().copied();
        let offset = Ok(u64::from(arg.byte_offset()));
        let gap = WitnessField::Missing(WitnessGap::NoMember);
        let index_input = member.index();
        let actual = |value: Option<u64>| value.map_or_else(|| gap.clone(), WitnessField::Resolved);
        let game_record = arg.record().get();
        let lower_record = paired.map_or(WitnessField::Missing(WitnessGap::NoMember), Member::raw_words);
        let argument_fields = ARGUMENT_RECORD_FIELDS.enumerate().map(|(word, field)| {
            let game = game_record.map(|words| u64::from(words[word]));
            let witness = match lower_record {
                WitnessField::Resolved(words) => WitnessField::Resolved(u64::from(words[word])),
                WitnessField::Missing(gap) => WitnessField::Missing(gap),
            };
            (field, game, witness)
        });
        // Only the independently matched position selects a lower record.
        for (index, game, witness) in [
            (0, base, actual(paired.map(|m| m.operands.base))),
            (
                1,
                offset,
                actual(paired.map(|m| u64::from(m.operands.offset))),
            ),
            (
                INSTANCE_LOCATION,
                member.instance_location().get().map(|&v| u64::from(v)),
                actual(paired.and_then(|m| m.operands.instance_location.map(u64::from))),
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
        ]
        .into_iter()
        .chain(argument_fields)
        {
            let result = match (game, witness) {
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
            out.leaves[index].count(result);
            rollup[index] = Some(rollup[index].map_or(result, |previous| stronger(previous, result)));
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

pub(super) fn render(epoch: u64, rows: &mut String) -> u64 {
    let start = crate::gpu::flightrec::now();
    let counts = drain(epoch);
    let report_ticks = crate::gpu::flightrec::now().saturating_sub(start);
    let _ = write!(
        rows,
        "NPASS LOWER epoch={epoch} issued={} zero_record={} executed={} with_issued={} upper_unmatched={} lower_unmatched={} incomplete={} pending={} drops={} discarded={} failed={} report_full={} extra_invocations={} packet_full={} member_full={} pending_full={}",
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
        witness::FAILED.load(Relaxed),
        FULL.load(Relaxed),
        counts.repeated_invocations,
        witness::PACKET_FULL.load(Relaxed),
        witness::MEMBER_FULL.load(Relaxed),
        witness::PENDING_FULL.load(Relaxed),
    );
    for (name, count) in JoinGap::NAMES.into_iter().zip(counts.unmatched) {
        let _ = write!(rows, " unmatched_{name}={count}");
    }
    rows.push('\n');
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
    report_ticks
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use crate::gpu::native_pass::game::{GameField, GameMemory, GameScope, InstanceBinding, read_walk};
    use crate::gpu::native_pass::predict::{GameMaps, predict_with_cache};
    use crate::gpu::native_pass::witness::{DrawEvidence, IndirectOperands, Occurrence};

    fn prediction(base_available: bool) -> PredictedWalk {
        prediction_with_members(base_available, 1)
    }

    fn prediction_with_members(base_available: bool, count: u16) -> PredictedWalk {
        prediction_with_locations(base_available, count, &[])
    }

    fn prediction_with_locations(
        base_available: bool,
        count: u16,
        locations: &[(u16, GameField<u32>)],
    ) -> PredictedWalk {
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
        predict_with_cache(&read_walk(&scope, &memory), &GameMaps, None, locations)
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
        assert_eq!(settled.join().pairs.len(), 2);
        let mut counts = Counts::new();
        compare(&predicted, &settled, &mut counts);
        assert_eq!(counts.leaves[1].equal, 1);
        assert_eq!(counts.leaves[1].different, 1);
        assert_eq!(SettledWalk::fixture(true, vec![first, first]).join().pairs.len(), 0);
        assert_eq!(SettledWalk::fixture(false, vec![first, second]).join().pairs.len(), 0);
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
        assert_eq!(settled.join().pairs.len(), 1);
        assert_eq!(counts.issued, 1);
        assert_eq!(counts.leaves[1].equal, 1);
    }

    #[test]
    fn instance_location_follows_the_bound_type2_version() {
        const CB: u64 = 0x1000;
        const HEADER: u64 = 0x2000;
        const SPECIALS: u64 = 0x3000;
        const ENCODER: u64 = 0x4000;
        const VERTEX: u64 = 0x5000;
        const PIXEL: u64 = 0x6000;
        let bound = Cell::new(0u64);
        let cache_hit = Cell::new(false);
        let wrapper_reads = Cell::new(0);
        let selector = Cell::new(0);
        let version = Cell::new(5);
        let modifier = Cell::new(0x4010_0004u64);
        let end = Cell::new(3u16);
        let declarations = Cell::new(0);
        let read = |address, dest: &mut [u8]| {
            match address {
                0x4008 => dest.fill(0),
                0x41b0 => {
                    dest.fill(0);
                    if cache_hit.get() {
                        dest[..8].copy_from_slice(&PIXEL.to_le_bytes());
                        dest[8..].copy_from_slice(&VERTEX.to_le_bytes());
                    }
                }
                VERTEX => {
                    wrapper_reads.set(wrapper_reads.get() + 1);
                    dest.copy_from_slice(&HEADER.to_le_bytes());
                }
                0x1118 => dest.copy_from_slice(&bound.get().to_le_bytes()),
                0x11e0 => dest[0] = selector.get(),
                0x2028 => {
                    dest.fill(0);
                    dest[..8].copy_from_slice(&SPECIALS.to_le_bytes());
                    dest[0x32] = 2;
                }
                0x3016 => {
                    declarations.set(declarations.get() + 1);
                    dest[..2].copy_from_slice(&end.get().to_le_bytes());
                    dest[2..].copy_from_slice(&modifier.get().to_le_bytes());
                }
                _ => return None,
            }
            Some(())
        };
        let memory = GameMemory::new(&read);
        let mut binding = InstanceBinding::new();
        let generation = || version.get();
        let select = |binding: &mut InstanceBinding| {
            binding.select_material(&memory, ENCODER, CB, VERTEX, PIXEL, generation);
        };
        select(&mut binding);
        bound.set(HEADER);
        let first = binding.at_issue(&memory, CB, generation);
        cache_hit.set(true);
        select(&mut binding);
        let inherited = binding.at_issue(&memory, CB, generation);
        assert_eq!(first, GameField::Read(0x8e));
        assert_eq!(inherited, first);
        assert_eq!(declarations.get(), 1);
        assert_eq!(wrapper_reads.get(), 1);
        cache_hit.set(false);

        let mut shown = lower(0);
        shown.operands.instance_location = Some(0x8e);
        let settled = SettledWalk::fixture(true, vec![shown]);
        let mut counts = Counts::new();
        compare(&prediction_with_locations(true, 1, &[(0, first)]), &settled, &mut counts);
        assert_eq!(counts.leaves[INSTANCE_LOCATION].equal, 1);
        assert_eq!(counts.walks[INSTANCE_LOCATION].equal, 1);

        selector.set(1);
        assert!(binding.at_issue(&memory, CB, generation).get().is_err());
        selector.set(0);
        version.set(6);
        assert!(binding.at_issue(&memory, CB, generation).get().is_err());
        select(&mut binding);
        assert!(binding.at_issue(&memory, CB, generation).get().is_err());
        assert_eq!(declarations.get(), 1);

        // A new reaching bind can prove zero, both for a missing modifier
        // bit and for an out-of-range declaration.
        bound.set(0);
        modifier.set(0x4000_0000);
        select(&mut binding);
        bound.set(HEADER);
        assert_eq!(binding.at_issue(&memory, CB, generation), GameField::Read(0));
        bound.set(0);
        modifier.set(0x4010_0004);
        end.set(33);
        select(&mut binding);
        bound.set(HEADER);
        assert_eq!(binding.at_issue(&memory, CB, generation), GameField::Read(0));
        assert_eq!(declarations.get(), 3);
    }

    #[test]
    fn unproved_instance_location_stays_unreadable_with_a_legacy_receipt() {
        let mut legacy = lower(0);
        legacy.operands.instance_location = Some(0x8c);
        let settled = SettledWalk::fixture(true, vec![legacy]);
        let mut counts = Counts::new();
        compare(&prediction(true), &settled, &mut counts);
        assert_eq!(FIELDS[INSTANCE_LOCATION].class, SourceClass::Title);
        assert_eq!(counts.trace[INSTANCE_LOCATION], Some(INSTANCE_BINDING));
        assert_eq!(counts.leaves[INSTANCE_LOCATION].not_readable, 1);
        assert_eq!(counts.leaves[INSTANCE_LOCATION].equal, 0);
        assert_eq!(counts.leaves[1].equal, 1);
        assert_eq!(FIELDS[3].class, SourceClass::CardData);
        assert_eq!(counts.leaves[3].not_readable, 1);
    }

    #[test]
    fn submitted_arguments_compare_each_word_at_the_title_record_address() {
        use std::cell::RefCell;

        let mut predicted = prediction_with_members(true, 2);
        let first_words = [9, 1, 0, (-2i32) as u32, 5];
        let second_words = [12, 4, 3, (-7i32) as u32, 22];
        let reads = RefCell::new(Vec::new());
        let read = |address, dest: &mut [u8]| {
            reads.borrow_mut().push((address, dest.len()));
            let words = match address {
                0x70000 => first_words,
                0x70014 => second_words,
                _ => panic!("unexpected argument address {address:#x}"),
            };
            for (bytes, word) in dest.chunks_exact_mut(4).zip(words) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            Some(())
        };
        let mut second = lower(20);
        second.occurrence.packet_offset = 20;
        second.operands.words = Some(second_words);
        let settled = SettledWalk::fixture(true, vec![lower(0), second]);

        predicted.read_submitted_arguments(&GameMemory::new(&read));
        assert_eq!(*reads.borrow(), [(0x70000, 20), (0x70014, 20)]);
        let mut counts = Counts::new();
        compare(&predicted, &settled, &mut counts);
        for field in ARGUMENT_RECORD_FIELDS {
            assert_eq!(FIELDS[field].class, SourceClass::CardData);
            assert_eq!(counts.leaves[field].required(), 2);
            assert_eq!(counts.leaves[field].equal, 2);
            assert_eq!(counts.walks[field].equal, 1);
        }

        second.operands.words.as_mut().unwrap()[3] = (-8i32) as u32;
        compare(&predicted, &SettledWalk::fixture(true, vec![lower(0), second]), &mut counts);
        assert_eq!(counts.leaves[6].different, 1);
        assert_eq!(counts.walks[6].different, 1);
    }

    #[test]
    fn argument_record_stays_unreadable_without_a_title_address_or_successful_copy() {
        use std::cell::Cell;

        for base_available in [false, true] {
            let reads = Cell::new(0);
            let read = |address, dest: &mut [u8]| {
                assert_eq!((address, dest.len()), (0x70000, 20));
                reads.set(reads.get() + 1);
                None
            };
            let mut predicted = prediction(base_available);
            predicted.read_submitted_arguments(&GameMemory::new(&read));
            assert_eq!(reads.get(), base_available as usize);

            let mut counts = Counts::new();
            compare(&predicted, &SettledWalk::fixture(true, vec![lower(0)]), &mut counts);
            for field in ARGUMENT_RECORD_FIELDS {
                assert_eq!(counts.trace[field], Some(super::super::game::ARGUMENT_RECORD));
                assert_eq!(counts.leaves[field].not_readable, 1);
                assert_eq!(counts.leaves[field].required(), 1);
                assert_eq!(counts.walks[field].not_readable, 1);
            }
        }
    }

    #[test]
    fn report_member_overflow_preserves_field_denominators() {
        let mut settled = SettledWalk::fixture(true, vec![lower(0)]);
        settled.release_report_members();
        let mut counts = Counts::new();
        compare(&prediction(true), &settled, &mut counts);
        assert_eq!(counts.issued, 1);
        assert_eq!(counts.executed, 1);
        assert_eq!(counts.unmatched[JoinGap::ReportMemberFull as usize], 1);
        assert_eq!(counts.leaves[0].required(), 1);
        assert_eq!(counts.leaves[0].coverage_gap, 1);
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
