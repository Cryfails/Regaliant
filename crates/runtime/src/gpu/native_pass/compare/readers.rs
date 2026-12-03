use std::collections::BTreeMap;
use std::fmt::Write;

use super::{FIELDS, Outcome, Total, stronger};
use crate::gpu::native_pass::game::{GameField, TraceId};
use crate::gpu::native_pass::predict::PredictedMember;
use crate::gpu::native_pass::readers::{self, Field, LowerLeaf, ProgramOrigin, Projection, ShaderStage, Source, Value};
use crate::gpu::native_pass::span::WalkId;
use crate::gpu::native_pass::setters;
use crate::gpu::native_pass::witness::{Member, Occurrence, ShaderOrigin};

mod lower_draw;
use lower_draw::LowerRows;

#[derive(Clone, Copy)]
struct First {
    walk: WalkId,
    generation: Option<u64>,
    bit: u16,
    occurrence: Option<Occurrence>,
}

struct Row {
    field: &'static Field,
    members: Total,
    walks: Total,
    reasons: BTreeMap<(&'static str, u32), (u64, First)>,
    difference: Option<(First, Value, Value)>,
}

#[derive(Default)]
struct HeaderCounts {
    members: u64,
    same_origin: u64,
    other_origin: u64,
    unreadable: u64,
}

impl HeaderCounts {
    fn compare(&mut self, expected: Option<ProgramOrigin>, actual: Option<ShaderOrigin>)
        -> (Outcome, Option<&'static str>)
    {
        self.members += 1;
        match expected.zip(actual) {
            Some((origin, actual)) if actual.header == origin.header
                && (origin.from..=origin.through).contains(&actual.at) => {
                self.same_origin += 1;
                (Outcome::Equal, None)
            }
            Some(_) => {
                self.other_origin += 1;
                (Outcome::Different, Some("header_pair_other_origin"))
            }
            None => {
                self.unreadable += 1;
                (Outcome::Gap, Some("header_pair_origin_unavailable"))
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Rows {
    rows: Vec<Row>,
    header: HeaderCounts,
    a10: readers::A10Comparison,
    lower_draw: Option<LowerRows>,
    setters: setters::Summary,
}

impl Rows {
    pub(super) fn enable(&mut self, lower_draw: bool, setters: setters::Summary) {
        self.setters = setters;
        self.lower_draw = lower_draw.then(LowerRows::default);
        self.rows = readers::fields().map(|field| Row {
            field, members: Total::default(), walks: Total::default(),
            reasons: BTreeMap::new(), difference: None,
        }).collect();
    }

    pub(super) fn migrated(&self) -> [bool; FIELDS.len()] {
        std::array::from_fn(|i| self.migrates(FIELDS[i].name))
    }

    pub(super) fn migrates(&self, name: &str) -> bool {
        self.rows.iter().any(|row| row.field.name == name)
    }

    pub(super) fn rollup(&self) -> Vec<Option<Outcome>> {
        vec![None; self.rows.len()]
    }

    pub(super) fn member(
        &mut self, rollup: &mut [Option<Outcome>], walk: WalkId,
        expected: &PredictedMember<Option<Projection>>, actual: Option<&Member>,
    ) {
        let a10_failure = expected.reader.as_ref().and_then(|projection| projection.indirect)
            .and_then(|copy| self.a10.compare(copy, expected.bit(), actual));
        for (i, row) in self.rows.iter_mut().enumerate() {
            let next_rva = row.field.next_rva;
            let first = First {
                walk, generation: expected.reader.as_ref().and_then(|p| p.generation), bit: expected.bit(),
                occurrence: actual.map(|member| member.occurrence),
            };
            let value = expected.reader.as_ref().map_or(
                GameField::Unreadable(TraceId { reason: "no_reader_snapshot", next_rva }),
                |projection| projection.value(i, row.field),
            );
            let game = value.get();
            let game = qualified_value(row.field, game, self.setters);
            let game = game.as_ref().map_err(|trace| *trace);
            let lower = self.lower_draw.as_mut().and_then(|rows| rows.member(row.field, first, game, actual));
            let (result, trace) = match game {
                Ok(Value::HeaderPair { stage, origin, .. }) => {
                    let witness = actual.and_then(|member| member.shader_origins[match stage {
                        ShaderStage::Vertex => 0,
                        ShaderStage::Pixel => 1,
                    }]);
                    let (outcome, reason) = self.header.compare(Some(*origin), witness);
                    (outcome, reason.map(|reason| TraceId { reason, next_rva }))
                }
                Err(trace) if trace.reason == "unknown_since_enable" => (Outcome::UnknownSinceEnable, Some(trace)),
                Err(trace) => (Outcome::NotReadable, Some(trace)),
                Ok(_) if matches!(row.field.lower, LowerLeaf::RawArgument(_)) && a10_failure.is_some() => {
                    (Outcome::Gap, Some(TraceId { reason: a10_failure.unwrap().name(), next_rva }))
                }
                Ok(game) => match lower.unwrap_or_else(|| lower_value(row.field.lower, actual)) {
                    Err(reason) => (Outcome::Gap, Some(TraceId { reason, next_rva })),
                    Ok(witness) if witness == *game => (Outcome::Equal, None),
                    Ok(witness) if std::mem::discriminant(&witness) != std::mem::discriminant(game) => {
                        (Outcome::Gap, Some(TraceId { reason: "witness_representation_mismatch", next_rva }))
                    }
                    Ok(witness) => {
                        row.difference.get_or_insert((first, *game, witness));
                        (Outcome::Different, None)
                    }
                },
            };
            if matches!(row.field.source, Source::HeaderPair) && game.is_err() {
                self.header.compare(None, None);
            }
            if let Some(trace) = trace {
                row.reasons.entry((trace.reason, trace.next_rva)).or_insert((0, first)).0 += 1;
            }
            row.members.count(result);
            let walk = &mut rollup[i];
            *walk = Some(walk.map_or(result, |prior| stronger(prior, result)));
        }
    }

    pub(super) fn finish_walk(&mut self, rollup: Vec<Option<Outcome>>) {
        for (row, outcome) in self.rows.iter_mut().zip(rollup) {
            if let Some(outcome) = outcome {
                row.walks.count(outcome);
            }
        }
    }

    pub(super) fn unresolved(&self) -> bool {
        self.rows.iter().any(|row| row.members.required() == 0
            || row.members.not_readable != 0 || row.members.unknown_since_enable != 0
            || row.members.different != 0 || row.members.coverage_gap != 0)
    }

    pub(super) fn render(self, label: &str, epoch: u64, flips: usize, complete: bool, out: &mut String) {
        if !self.rows.is_empty() {
            readers::render_a10(out, label, epoch, flips, complete, self.a10);
            readers::render_streams(out, label, epoch);
            let registers = readers::HEADER_PAIR_REGISTERS.map(|register| format!("{register:#x}")).join(",");
            let HeaderCounts { members, same_origin, other_origin, unreadable } = self.header;
            let fields = readers::HEADER_PAIR_GROUPS;
            let _ = writeln!(out, "NPASS HEADER_PAIR label={label} fields={fields} registers={registers} members={members} same_origin={same_origin} other_origin={other_origin} unreadable={unreadable}");
        }
        if let Some(lower) = self.lower_draw {
            lower.render(out, label, flips, complete);
        }
        for row in self.rows {
            let Field { name, source, slot, face, next_rva, .. } = *row.field;
            let (reason, next) = match row.reasons.len() {
                0 => ("none", next_rva),
                1 => *row.reasons.first_key_value().unwrap().0,
                _ => ("multiple", next_rva),
            };
            let annotation = match (source, row.field.lower) {
                (Source::HeaderPair, _) => " witness=same_origin".to_owned(),
                (Source::ConsoleReset(field), _) => format!(" source={:?}", field.reset().1),
                (_, LowerLeaf::RawArgument(_)) => " source=copy".to_owned(),
                _ => String::new(),
            };
            for (unit, value) in [("member", row.members), ("walk", row.walks)] {
                let _ = writeln!(out,
                    "NPASS FIELD unit={unit} field={name} class={} reason={reason} next_rva={next:#x} required={} equal={} different={} not_readable={} coverage_gap={} absent=0 inapplicable=0 unknown_since_enable={} slot={slot:?} face={face:?}{annotation}",
                    source.label(), value.required(), value.equal, value.different,
                    value.not_readable, value.coverage_gap, value.unknown_since_enable);
            }
            for ((reason, next), (count, first)) in row.reasons {
                let _ = writeln!(out,
                    "NPASS TRACE field={name} reason={reason} count={count} next_rva={next:#x} slot={slot:?} face={face:?} generation={:?} key={:?} bit={} occurrence={:?}",
                    first.generation, first.walk, first.bit, first.occurrence);
            }
            if let Some((first, game, witness)) = row.difference {
                let _ = writeln!(out,
                    "NPASS DIFF field={name} key={:?} occurrence={:?} game={game:?} witness={witness:?} count={} slot={slot:?} face={face:?} generation={:?} bit={}",
                    first.walk, first.occurrence, row.members.different, first.generation, first.bit);
            }
        }
    }
}

fn qualified_value(
    field: &Field, value: Result<&Value, TraceId>, census: setters::Summary,
) -> Result<Value, TraceId> {
    let Source::ConsoleReset(reset) = field.source else { return value.copied(); };
    let trace = |reason| TraceId { reason, next_rva: field.next_rva };
    census.allow(reset).map_err(trace)?;
    match value? {
        Value::ConsoleReset { value, source } if (*value as u64, *source) == reset.reset() => {
            Ok(Value::Bool(*value))
        }
        _ => Err(trace("console_reset_source_mismatch")),
    }
}

fn lower_value(leaf: LowerLeaf, member: Option<&Member>) -> Result<Value, &'static str> {
    let member = member.ok_or("no_joined_member")?;
    let render = || member.draw.rendering.ok_or("no_rendering_receipt");
    let operands = &member.operands;
    let assembly = || member.draw.pipeline.as_ref().map(|p| &p.assembly).ok_or("no_pipeline_receipt");
    match leaf {
        LowerLeaf::Missing(reason) => Err(reason),
        LowerLeaf::ColorFormats => Ok(Value::Formats(render()?.colors)),
        LowerLeaf::ColorFormat(slot) => render()?.colors.get(slot as usize).copied()
            .map(Value::Format).ok_or("invalid_color_slot"),
        LowerLeaf::DepthStencilFormat => Ok(Value::Format(render()?.depth_stencil)),
        LowerLeaf::RenderingExtent => {
            let (width, height) = render()?.area;
            Ok(Value::Extent(width, height))
        }
        LowerLeaf::IndexBase => Ok(Value::Address(operands.index_base)),
        LowerLeaf::IndexCount => Ok(Value::U32(operands.index_count)),
        LowerLeaf::IndexWidth => operands.index_width.map(Value::U32).ok_or("no_index_width_receipt"),
        LowerLeaf::ArgumentBase => Ok(Value::Address(operands.base)),
        LowerLeaf::ArgumentOffset => Ok(Value::U32(operands.offset)),
        LowerLeaf::RawArgument(index) => {
            let words = operands.words.ok_or("no_cpu_argument_read")?;
            let word = *words.get(index as usize).ok_or("invalid_indirect_word")?;
            Ok(if index == 3 { Value::I32(word as i32) } else { Value::U32(word) })
        }
        LowerLeaf::InstanceLocation => operands.instance_location.map(Value::U32)
            .ok_or("no_instance_location_receipt"),
        LowerLeaf::WriteMasks => member.draw.pipeline.map(|p| Value::U32(p.write_masks))
            .ok_or("no_pipeline_receipt"),
        LowerLeaf::Topology if member.draw.lower_draw.is_none() => Err("old_pipeline_class_groups_list_fan_strip"),
        LowerLeaf::Topology => assembly()?.topology.map(|v| Value::U32(v.as_raw() as u32))
            .ok_or("no_topology_receipt"),
        LowerLeaf::PrimitiveRestart => assembly()?.restart.map(Value::Bool).ok_or("no_restart_receipt"),
        LowerLeaf::RasterizerDiscard => assembly()?.discard.map(Value::Bool).ok_or("no_discard_receipt"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_armed_clean_census_can_admit_a_console_reset_for_comparison() {
        let reset = setters::Field::Restart;
        let field = readers::fields().find(|field| matches!(field.source, Source::ConsoleReset(r) if r == reset)).unwrap();
        let candidate = Value::ConsoleReset { value: false, source: reset.reset().1 };
        assert_eq!(qualified_value(field, Ok(&candidate), setters::Summary::fixture(None)), Ok(Value::Bool(false)));
        for (census, reason) in [
            (setters::Summary::fixture(Some(reset)), "console_reset_setter_seen"),
            (setters::Summary::default(), "console_reset_census_off"),
        ] {
            assert_eq!(qualified_value(field, Ok(&candidate), census).unwrap_err().reason, reason);
        }
    }

    #[test]
    fn shader_header_pair_checks_origin_and_creation() {
        let mut counts = HeaderCounts::default();
        let origin = ProgramOrigin { header: 0x1000, from: 10, through: 20 };
        let same = ShaderOrigin { header: 0x1000, at: 15 };
        assert!(matches!(counts.compare(Some(origin), Some(same)), (Outcome::Equal, None)));
        for other in [ShaderOrigin { header: 0x2000, ..same }, ShaderOrigin { at: 25, ..same }] {
            assert!(matches!(counts.compare(Some(origin), Some(other)),
                (Outcome::Different, Some("header_pair_other_origin"))));
        }
        assert!(matches!(counts.compare(Some(origin), None), (Outcome::Gap, _)));
        assert_eq!((counts.members, counts.same_origin, counts.other_origin, counts.unreadable), (4, 1, 2, 1));
    }
}
