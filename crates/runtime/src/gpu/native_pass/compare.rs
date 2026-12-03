//! One-way comparison of frozen title predictions with terminal old-core receipts.

mod readers;

use std::fmt::{Debug, Write};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::game::{ATTACHMENT_SET, BlendInputs, COLOR_FORMATS, DEPTH_FORMAT, TraceId, INSTANCE_BINDING};
use super::predict::{
    DEPTH_CLAMP_TRACE, PIPELINE_INPUTS, PS_TRANSLATION_TRACE, PipelineInputs, PredictedWalk,
    TOPOLOGY_TRACE, VS_TRANSLATION_TRACE,
};
use super::span::{Mailbox, Submitted};
use crate::gpu::gfx_key::{GfxKey, GfxStageKey, GfxState, target_write_mask};
use super::witness::{self, JoinGap, Member, PixelFallback, SettledWalk, WitnessField, WitnessGap};

const COMPLETIONS: usize = super::members::CAPACITY;
const COMPLETION_PROBES: usize = 16;
const PARTIAL_CAP: usize = witness::MAX_MEMBERS as usize;
const ARGUMENT_RECORD_FIELDS: std::ops::Range<usize> = 3..8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceClass {
    Title,
    CardData,
    Command,
    Derived,
    Check,
}

impl SourceClass {
    const fn label(self) -> &'static str {
        match self {
            Self::Title => "1",
            Self::CardData => "2",
            Self::Command => "3",
            Self::Derived => "derived",
            Self::Check => "check",
        }
    }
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
const PIPELINE_KEY_CHECK: usize = 13;
const EXIT_STATE: usize = 23;
const BLEND_RECORD: usize = 24;
const WRITE_MASKS: usize = 25;
const PIPELINE_UNTRACED: std::ops::Range<usize> = 26..30;

const CONFIGURED_ATTACHMENTS: usize = 30;
const CONFIGURED_WITNESS_MISSING: &str = "configured_attachment_witness_missing";

const FIELDS: [Field; 33] = [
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
    Field {
        class: SourceClass::Check,
        ..field("pipeline.key.check", "pipeline_inputs", 0xa84e2f)
    },
    field(
        "pass.attachments",
        "effective_color_mode_write_masks_shader_exports_duplicate_views_depth_tests_load_store_clear",
        0x9113a0,
    ),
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
    field("blend.record", "selected_blend_record", 0xa84e2f),
    field("write.masks", "selected_target_write_mask", 0x91165a),
    command("pipeline.topology", TOPOLOGY_TRACE.next_rva),
    command("pipeline.depth_clamp", DEPTH_CLAMP_TRACE.next_rva),
    Field { name: "pipeline.vertex_translation", trace: VS_TRANSLATION_TRACE, class: SourceClass::Derived },
    Field { name: "pipeline.pixel_translation", trace: PS_TRANSLATION_TRACE, class: SourceClass::Derived },
    field("pass.attachments.configured", ATTACHMENT_SET.reason, ATTACHMENT_SET.next_rva),
    field("color.formats", COLOR_FORMATS.reason, COLOR_FORMATS.next_rva),
    field("depth.format", DEPTH_FORMAT.reason, DEPTH_FORMAT.next_rva),
];

#[derive(Clone, Copy, Default)]
struct Total {
    equal: u64,
    different: u64,
    not_readable: u64,
    coverage_gap: u64,
    unknown_since_enable: u64,
}

#[derive(Clone, Copy)]
enum Outcome {
    Equal,
    Different,
    NotReadable,
    Gap,
    UnknownSinceEnable,
}

impl Total {
    fn count(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::Equal => self.equal += 1,
            Outcome::Different => self.different += 1,
            Outcome::NotReadable => self.not_readable += 1,
            Outcome::Gap => self.coverage_gap += 1,
            Outcome::UnknownSinceEnable => self.unknown_since_enable += 1,
        }
    }

    fn required(self) -> u64 {
        self.equal + self.different + self.not_readable + self.coverage_gap + self.unknown_since_enable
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
    readers: readers::Rows,
    partial: usize,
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
    pipeline_readable: [u64; PIPELINE_INPUTS + 1],
    pipeline_fired: u64,
    pipeline_inherited: u64,
    pipeline_known: u64,
}

impl Counts {
    fn new() -> Self {
        Self {
            leaves: [Total::default(); FIELDS.len()],
            walks: [Total::default(); FIELDS.len()],
            trace: [None; FIELDS.len()],
            diff: std::array::from_fn(|_| None),
            readers: readers::Rows::default(),
            partial: 0,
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
            pipeline_readable: [0; PIPELINE_INPUTS + 1],
            pipeline_fired: 0,
            pipeline_inherited: 0,
            pipeline_known: 0,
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

pub(super) fn memory_usage() -> super::memory::Usage {
    INBOX.get().map_or_else(Default::default, |slots| {
        super::memory::Usage::new(slots.iter().filter(|slot| slot.occupied()).count(), size_of_val(&**slots))
    })
}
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

fn drain(
    epoch: u64,
    mut witness_counts: Option<&mut (super::rank::Ranking, super::runs::Runs)>,
    reader_capture: bool,
    lower_draw: bool,
    setters: super::setters::Summary,
) -> Counts {
    let mut counts = Counts::new();
    if reader_capture {
        counts.readers.enable(lower_draw, setters);
    }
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
        let mut ambiguous = false;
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
                ambiguous = true;
            }
        }
        record.settled.price_matched();
        let walk = &record.submitted.spans[record.span].walk;
        if let Some(sample) = walk.sample {
            sample.record_counts(record.settled.issued(), record.settled.join().pairs.len() as u64);
            if !ambiguous && let Some((ranking, runs)) = witness_counts.as_deref_mut() {
                ranking.walk(sample.ordinal(), record.settled.members());
                *runs += &record.settled.runs;
            }
        }
        if let Some(predicted) = &walk.predicted {
            compare(&predicted.walk, &record.settled, &mut counts);
        }
    }
    counts
}

fn compare(predicted: &PredictedWalk<Option<super::readers::Projection>>, settled: &SettledWalk, out: &mut Counts) {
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
    // The game attachment key is unavailable. This row only uses counts.
    let retained = settled.members().len().min(PARTIAL_CAP - out.partial);
    out.partial += retained;
    out.partial_drop += (settled.members().len() - retained) as u64;
    let Ok(members) = predicted.members().get() else {
        out.lower_unmatched += settled.issued();
        return;
    };
    out.upper_unmatched += (members.len() - join.pairs.len()) as u64;
    let lower = settled.issued().max(settled.executed());
    out.lower_unmatched += lower.saturating_sub(join.pairs.len() as u64);
    let mut pairs = join.pairs.iter().peekable();
    let mut rollup = [None; FIELDS.len()];
    let pipeline = predicted.pipeline();
    let migrated = out.readers.migrated();
    let mut reader_rollup = out.readers.rollup();
    let missing_blend = BlendInputs::unreadable(
        pipeline.blend_runs.get().err().unwrap_or(FIELDS[BLEND_RECORD].trace),
    );
    let mut blend = missing_blend;
    let mut blend_runs = pipeline.blend_runs.get().map(|runs| runs.iter()).unwrap_or_default().peekable();
    // Fields without a reader contribute the same outcome for every member.
    for i in (2..PIPELINE_KEY_CHECK).chain(PIPELINE_KEY_CHECK + 1..20).chain(PIPELINE_UNTRACED) {
        if migrated[i] || ARGUMENT_RECORD_FIELDS.contains(&i) || i == INSTANCE_LOCATION {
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
        if blend_runs.peek().is_some_and(|run| run.first == ordinal) {
            blend = blend_runs.next().unwrap().inputs;
        }
        out.readers.member(&mut reader_rollup, settled.id(), member, paired);
        compare_pipeline(pipeline, blend, paired, settled, &migrated, &mut rollup, out);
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
            if migrated[index] {
                continue;
            }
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
    if !members.is_empty() {
        // The old core receipt has one effective target address. It supplies
        // neither the configured owner IDs nor their format enums.
        let attachments = &predicted.attachments;
        for (offset, game) in [
            attachments.set.get().map(|_| ()),
            attachments.color_formats().map(|_| ()),
            attachments.depth_format().map(|_| ()),
        ]
        .into_iter()
        .enumerate()
        {
            let i = CONFIGURED_ATTACHMENTS + offset;
            if migrated[i] {
                continue;
            }
            let result = match game {
                Ok(()) => {
                    out.leaves[i].coverage_gap += members.len() as u64;
                    Outcome::Gap
                }
                Err(trace) => {
                    out.trace[i].get_or_insert(trace);
                    out.leaves[i].not_readable += members.len() as u64;
                    Outcome::NotReadable
                }
            };
            rollup[i] = Some(result);
        }
    }
    out.readers.finish_walk(reader_rollup);
    rollup[EXIT_STATE] = Some(Outcome::NotReadable);
    for (i, result) in rollup.into_iter().enumerate() {
        if let Some(result) = result {
            out.walks[i].count(result);
        }
    }
}

const BLEND_TAIL: TraceId = TraceId { reason: "inherited_blend_controls", next_rva: 0x91182d };

fn pipeline_key_check(pipeline: &PipelineInputs, inputs: BlendInputs) -> Result<GfxKey, TraceId> {
    let record = *inputs.record.get()?;
    let target_mask = *inputs.write_masks.get()?;
    let colors = *pipeline.color_formats.get()?;
    let depth = *pipeline.depth_format.get()?;
    let (topology_class, rect) = *pipeline.topology.get()?;
    let depth_clamp = *pipeline.depth_clamp.get()?;
    let vertex = *pipeline.vertex_translation.get()?;
    let pixel = *pipeline.pixel_translation.get()?;
    let mut blend = [0; 8];
    let mut masks = [0; 8];
    for (target, &format) in colors.iter().enumerate() {
        if format != ash::vk::Format::UNDEFINED.as_raw() {
            blend[target] = record.control(target).ok_or(BLEND_TAIL)?;
            masks[target] = target_write_mask(target_mask & pixel.shader_write_masks, target);
        }
    }
    let to_stage = |stage: super::predict::StageTranslation| GfxStageKey {
        translation: stage.translation,
        io_mask: stage.io_mask,
    };
    Ok(GfxKey::from_state(to_stage(vertex), pixel.stage.map(to_stage), &GfxState {
        rect,
        colors,
        blend,
        masks,
        depth,
        topology_class,
        depth_clamp,
    }))
}

fn compare_pipeline(
    pipeline: &PipelineInputs,
    blend: BlendInputs,
    paired: Option<&Member>,
    settled: &SettledWalk,
    migrated: &[bool; FIELDS.len()],
    rollup: &mut [Option<Outcome>; FIELDS.len()],
    out: &mut Counts,
) {
    let lower = paired.and_then(|member| member.draw.pipeline.as_ref());
    if let Some(actual) = lower {
        out.pipeline_known += 1;
        out.pipeline_fired += u64::from(actual.fallback == PixelFallback::Fired);
        out.pipeline_inherited += u64::from(actual.fallback == PixelFallback::Inherited);
    }
    out.pipeline_readable[pipeline.readable(blend)] += 1;
    let controls = blend.record.get().map(|record| {
        std::array::from_fn::<_, 8, _>(|slot| record.control(slot))
    });
    let actual_controls = lower.zip(controls.ok()).map(|(actual, controls)| {
        std::array::from_fn(|slot| controls[slot].map(|_| actual.blend[slot]))
    });
    let leaves = &mut out.leaves;
    let mut note = |index: usize, outcome: Outcome| {
        leaves[index].count(outcome);
        let walk = &mut rollup[index];
        *walk = Some(walk.map_or(outcome, |previous| stronger(previous, outcome)));
    };
    if !migrated[BLEND_RECORD] {
        note(BLEND_RECORD, compare_pipeline_field(
            controls, actual_controls, paired, settled, &mut out.trace[BLEND_RECORD],
            &mut out.diff[BLEND_RECORD], value_hash,
        ));
    }
    if !migrated[WRITE_MASKS] {
        note(WRITE_MASKS, compare_pipeline_field(
            blend.write_masks.get().copied(), lower.map(|actual| actual.write_masks), paired, settled,
            &mut out.trace[WRITE_MASKS], &mut out.diff[WRITE_MASKS], |&word| u64::from(word),
        ));
    }
    note(PIPELINE_KEY_CHECK, compare_pipeline_field(
        pipeline_key_check(pipeline, blend), lower.map(|actual| actual.key), paired, settled,
        &mut out.trace[PIPELINE_KEY_CHECK], &mut out.diff[PIPELINE_KEY_CHECK], value_hash,
    ));
}

fn value_hash(value: &impl Hash) -> u64 {
    let mut hash = DefaultHasher::new();
    value.hash(&mut hash);
    hash.finish()
}

fn compare_pipeline_field<T: Eq>(
    game: Result<T, TraceId>,
    witness: Option<T>,
    paired: Option<&Member>,
    settled: &SettledWalk,
    field_trace: &mut Option<TraceId>,
    example: &mut Option<Example>,
    diagnostic: fn(&T) -> u64,
) -> Outcome {
    match (game, witness) {
        (Err(trace), _) => {
            field_trace.get_or_insert(trace);
            Outcome::NotReadable
        }
        (Ok(_), None) => Outcome::Gap,
        (Ok(game), Some(witness)) if game == witness => Outcome::Equal,
        (Ok(game), Some(witness)) => {
            example.get_or_insert_with(|| Example {
                key: settled.id(),
                occurrence: paired.unwrap().occurrence,
                game: diagnostic(&game),
                witness: diagnostic(&witness),
            });
            Outcome::Different
        }
    }
}

fn stronger(a: Outcome, b: Outcome) -> Outcome {
    match (a, b) {
        (Outcome::Different, _) | (_, Outcome::Different) => Outcome::Different,
        (Outcome::NotReadable, _) | (_, Outcome::NotReadable) => Outcome::NotReadable,
        (Outcome::Gap, _) | (_, Outcome::Gap) => Outcome::Gap,
        (Outcome::UnknownSinceEnable, _) | (_, Outcome::UnknownSinceEnable) => Outcome::UnknownSinceEnable,
        _ => Outcome::Equal,
    }
}

pub(super) struct ReportCost {
    pub(super) ticks: u64,
    pub(super) reader_gaps: bool,
}

pub(super) fn render(
    epoch: u64, label: &str, enabled: bool, reader_capture: bool, lower_draw: bool, flips: usize, complete: bool,
    setters: super::setters::Summary, rows: &mut String,
) -> ReportCost {
    let start = crate::gpu::flightrec::now();
    let mut witness_counts = enabled.then(|| (super::rank::Ranking::new(), super::runs::Runs::default()));
    let counts = drain(epoch, witness_counts.as_mut(), reader_capture, lower_draw, setters);
    if let Some((ranking, runs)) = witness_counts {
        ranking.render(label, rows);
        runs.render(label, rows);
    }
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
    let pipeline_members: u64 = counts.pipeline_readable.iter().sum();
    let _ = writeln!(
        rows,
        "NPASS PIPELINE_FALLBACK sampled={pipeline_members} known={} fired={} inherited={} unknown={}",
        counts.pipeline_known, counts.pipeline_fired, counts.pipeline_inherited,
        pipeline_members - counts.pipeline_known,
    );
    for (i, field) in FIELDS.iter().enumerate() {
        if i != PIPELINE_KEY_CHECK && counts.readers.migrates(field.name) {
            continue;
        }
        let trace = counts.trace[i].unwrap_or(field.trace);
        for (unit, value) in [("member", counts.leaves[i]), ("walk", counts.walks[i])] {
            let reason = if value.not_readable != 0 || field.class != SourceClass::Title {
                trace.reason
            } else if i >= CONFIGURED_ATTACHMENTS && value.coverage_gap != 0 {
                CONFIGURED_WITNESS_MISSING
            } else {
                "none"
            };
            let _ = write!(
                rows,
                "NPASS FIELD unit={unit} field={} class={} reason={reason} next_rva={:#x} required={} equal={} different={} not_readable={} coverage_gap={} absent=0 inapplicable=0",
                field.name,
                field.class.label(),
                trace.next_rva,
                value.required(),
                value.equal,
                value.different,
                value.not_readable,
                value.coverage_gap
            );
            if i == PIPELINE_KEY_CHECK && unit == "member" {
                let _ = write!(rows, " inputs_total={PIPELINE_INPUTS}");
                for (readable, count) in counts.pipeline_readable.iter().enumerate() {
                    let _ = write!(rows, " inputs_readable_{readable}={count}");
                }
            }
            rows.push('\n');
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
    let reader_gaps = counts.readers.unresolved();
    counts.readers.render(label, epoch, flips, complete, rows);
    ReportCost { ticks: report_ticks, reader_gaps }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use crate::gpu::native_pass::game::{ConfiguredAttachments, GameField, GameMemory, GameScope, InstanceBinding, read_attachments, read_walk};
    use crate::gpu::native_pass::predict::{GameMaps, predict_with_projection};
    use crate::gpu::native_pass::readers::Projection;
    use crate::gpu::native_pass::witness::{DrawEvidence, IndirectOperands, Occurrence};

    #[test]
    fn complete_inputs_use_the_renderer_key_mapping() {
        use super::super::game::BlendRecord;
        use super::super::predict::{PixelTranslation, StageTranslation};
        let mut pipeline = PipelineInputs::unreadable();
        let mut colors = [0; 8];
        colors[2] = ash::vk::Format::R8G8B8A8_UNORM.as_raw();
        pipeline.color_formats = GameField::Read(colors);
        pipeline.depth_format = GameField::Read(0);
        pipeline.topology = GameField::Read((2, true));
        pipeline.depth_clamp = GameField::Read(true);
        let vertex = GfxStageKey { translation: 3, io_mask: 0xf };
        let pixel = GfxStageKey { translation: 7, io_mask: 3 };
        pipeline.vertex_translation = GameField::Read(StageTranslation {
            translation: vertex.translation, io_mask: vertex.io_mask,
        });
        pipeline.pixel_translation = GameField::Read(PixelTranslation {
            stage: Some(StageTranslation { translation: pixel.translation, io_mask: pixel.io_mask }),
            shader_write_masks: 0x500,
        });
        let game = BlendInputs {
            record: GameField::Read(BlendRecord::Broadcast(0x20000100)),
            write_masks: GameField::Read(0xb00),
        };
        let mut blend = [0; 8];
        blend[2] = 0x20000100;
        let mut masks = [0; 8];
        masks[2] = 1;
        let witness = GfxKey::from_state(vertex, Some(pixel), &GfxState {
            rect: true, colors, blend, masks, depth: 0, topology_class: 2, depth_clamp: true,
        });
        assert_eq!(pipeline.readable(game), 8);
        assert_eq!(pipeline_key_check(&pipeline, game), Ok(witness));
    }
    #[test]
    fn merged_member_rows_each_count_the_occurrence_once() {
        let predicted = prediction(true);
        let settled = SettledWalk::fixture(true, vec![lower(0)]);
        let mut counts = Counts::new();
        compare(&predicted, &settled, &mut counts);
        for (i, field) in FIELDS.iter().enumerate() {
            assert_eq!(counts.leaves[i].required(), u64::from(i != EXIT_STATE), "{}", field.name);
        }
    }

    #[test]
    fn check_row_has_its_own_class_and_field_names_are_unique() {
        for (i, field) in FIELDS.iter().enumerate() {
            assert!(!FIELDS[..i].iter().any(|previous| previous.name == field.name));
            assert_ne!(field.name, "pipeline.key");
        }
        assert_eq!(FIELDS[PIPELINE_KEY_CHECK].name, "pipeline.key.check");
        assert_eq!(FIELDS[PIPELINE_KEY_CHECK].class.label(), "check");
    }

    fn prediction(base_available: bool) -> PredictedWalk<Option<Projection>> {
        prediction_with_members(base_available, 1)
    }

    fn prediction_with_members(base_available: bool, count: u16) -> PredictedWalk<Option<Projection>> {
        prediction_with_locations(base_available, count, &[])
    }

    fn prediction_with_locations(
        base_available: bool,
        count: u16,
        locations: &[(u16, GameField<u32>)],
    ) -> PredictedWalk<Option<Projection>> {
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
        predict_with_projection(&read_walk(&scope, &memory), &GameMaps, None, locations, |_| None)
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
            shader_origins: [None; 2],
        }
    }

    #[test]
    fn sampled_blend_and_mask_match_but_the_key_stays_unreadable() {
        use crate::gpu::gfx_key::{GfxKey, GfxStageKey, GfxState};
        use crate::gpu::native_pass::game::{GameField, Member as GameMember, Visible, read_blend_runs};
        use crate::gpu::native_pass::witness::PipelineEvidence;

        let control = 0x2000_0100u32;
        let mask = 0xfedc_ba98u32;
        let read = |at, out: &mut [u8]| {
            match at {
                0x1020 => out.fill(0),
                0x4138 => out.copy_from_slice(&10i32.to_le_bytes()),
                0x4128 => out.copy_from_slice(&0x5000u64.to_le_bytes()),
                0x5004 => {
                    out[..4].copy_from_slice(&control.to_le_bytes());
                    out[4..].copy_from_slice(&mask.to_le_bytes());
                }
                _ => return None,
            }
            Some(())
        };
        let memory = GameMemory::new(&read);
        let scope = GameScope::single_mask_kind_zero(0x2000, 0x3000, 0x1000, 0x4000, &memory).unwrap();
        let members = GameField::Read(vec![GameMember {
            visible: Visible { bit: 0, ordinal: 0 },
            qualified: 0,
            run: 0,
        }]);
        let runs = read_blend_runs(&scope, &memory, &members, 0, 0, || 0);
        let predicted = prediction(true).with_blend_runs(Some(runs));
        let key = GfxKey::from_state(GfxStageKey { translation: 3, io_mask: 0 }, None, &GfxState {
            rect: false, colors: [0; 8], blend: [0; 8], masks: [0; 8], depth: 0,
            topology_class: 2, depth_clamp: false,
        });
        let mut witness = lower(0);
        witness.draw.pipeline = Some(PipelineEvidence {
            key,
            blend: [control; 8],
            write_masks: mask,
            fallback: PixelFallback::Fired,
            assembly: Default::default(),
            blend_constants: None,
        });
        let mut counts = Counts::new();
        compare(&predicted, &SettledWalk::fixture(true, vec![witness]), &mut counts);
        assert_eq!(counts.leaves[BLEND_RECORD].equal, 1);
        assert_eq!(counts.leaves[WRITE_MASKS].equal, 1);
        assert_eq!(counts.leaves[PIPELINE_KEY_CHECK].not_readable, 1);
        assert_eq!(counts.leaves[PIPELINE_KEY_CHECK].different, 0);
        assert_eq!(counts.pipeline_readable[2], 1);
        assert_eq!((counts.pipeline_fired, counts.pipeline_known), (1, 1));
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
    fn armed_fault_skips_first_family_outside_scored_window() {
        const CHILD: &str = "NPASS_FAULT_OUTSIDE_FIXTURE";
        if std::env::var_os(CHILD).is_none() {
            let (_, test) = concat!(module_path!(), "::armed_fault_skips_first_family_outside_scored_window")
                .split_once("::").unwrap();
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"]).env(CHILD, "1").output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
            return;
        }
        let origin = super::super::span::edited_fixture_origin(prediction(true));
        let _guard = super::super::span::OriginGuard::worker(&origin);
        assert_eq!(super::super::report::scored_epoch(), None);
        assert!(!super::super::span::fault_skip(0x1000, 5));
        super::super::fault::set("1").unwrap();
        crate::gpu::tune::store_native_pass(1);
        assert!(super::super::span::fault_skip(0x1000, 5));
        assert!(!super::super::span::fault_skip(0x1014, 5));
        crate::gpu::tune::store_native_pass(0);
        assert!(!super::super::span::fault_skip(0x1000, 5));
        assert_eq!(super::super::fault::skipped(), 0);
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

    #[test]
    fn bound_attachment_copy_keeps_slot_formats_and_withholds_effective_use() {
        let title = 0x8_0000_0000u64;
        let rbp = 0x40800u64;
        let rsp = rbp - 0x758;
        let colors = [0x50000u64, 0, 0, 0, 0, 0, 0, 0x50000];
        let depth = 0x60000u64;
        let flags = 1u32;
        let mut legacy = lower(0);
        legacy.draw.target0 = Some(colors[0]);
        let settled = SettledWalk::fixture(true, vec![legacy]);

        for (pass_return, frame_bytes, readable, depth_readable) in [
            (0xa0a78c, 0xa0, true, true),
            (0xa0a7a9, 0xa0, true, true),
            (0xa0a7c6, 0xa0, true, true),
            (0xa05666, 0xb0, true, false),
            (0xa08114, 0xb0, false, false),
        ] {
            let pass_rbp = rbp + frame_bytes;
            let read = |address, dest: &mut [u8]| {
                if address == rsp {
                    dest.copy_from_slice(&(title + 0xab630f).to_le_bytes());
                } else if address == rbp {
                    dest[..8].copy_from_slice(&pass_rbp.to_le_bytes());
                    dest[8..].copy_from_slice(&(title + pass_return).to_le_bytes());
                } else if address == pass_rbp - 0x80 {
                    for (slot, color) in dest[..0x40].chunks_exact_mut(8).zip(colors) {
                        slot.copy_from_slice(&color.to_le_bytes());
                    }
                    dest[0x40..0x48].copy_from_slice(&depth.to_le_bytes());
                    dest[0x48..0x4c].copy_from_slice(&flags.to_le_bytes());
                } else if address == colors[0] + 0x60 {
                    dest.copy_from_slice(&[27, 0, 1, 2]);
                } else if address == colors[0] + 0x264 {
                    dest[..4].copy_from_slice(&1920u32.to_le_bytes());
                    dest[4..].copy_from_slice(&1080u32.to_le_bytes());
                } else if address == depth + 0x60 && depth_readable {
                    dest.copy_from_slice(&[19, 0, 2, 0]);
                } else if address == depth + 0x264 && depth_readable {
                    dest[..4].copy_from_slice(&1920u32.to_le_bytes());
                    dest[4..].copy_from_slice(&1080u32.to_le_bytes());
                } else {
                    return None;
                }
                Some(())
            };
            let mut predicted = prediction(true);
            predicted.attachments = read_attachments(&GameMemory::new(&read), title, rsp, rbp);
            let mut counts = Counts::new();
            compare(&predicted, &settled, &mut counts);
            assert_eq!(counts.leaves[14].not_readable, 1);
            assert_eq!(counts.leaves[14].equal, 0);
            if readable {
                assert_eq!(
                    predicted.attachments.set.get(),
                    Ok(&ConfiguredAttachments { colors, depth, flags })
                );
                assert_eq!(
                    predicted.attachments.color_formats(),
                    Ok([Some(27), None, None, None, None, None, None, Some(27)])
                );
                assert_eq!(counts.leaves[CONFIGURED_ATTACHMENTS].coverage_gap, 1);
                assert_eq!(counts.leaves[CONFIGURED_ATTACHMENTS + 1].coverage_gap, 1);
                if depth_readable {
                    assert_eq!(predicted.attachments.depth_format(), Ok(Some(19)));
                    assert_eq!(counts.leaves[CONFIGURED_ATTACHMENTS + 2].coverage_gap, 1);
                } else {
                    assert_eq!(predicted.attachments.depth_format(), Err(DEPTH_FORMAT));
                    assert_eq!(counts.leaves[CONFIGURED_ATTACHMENTS + 2].not_readable, 1);
                }
            } else {
                assert_eq!(predicted.attachments.set.get(), Err(ATTACHMENT_SET));
                assert_eq!(counts.leaves[CONFIGURED_ATTACHMENTS].not_readable, 1);
                assert_eq!(counts.leaves[CONFIGURED_ATTACHMENTS + 1].not_readable, 1);
                assert_eq!(counts.leaves[CONFIGURED_ATTACHMENTS + 2].not_readable, 1);
            }
        }
    }
}
