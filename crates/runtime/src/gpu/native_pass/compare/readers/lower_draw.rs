use std::fmt::Write;

use super::{Field, First, LowerLeaf, Member, TraceId, Value, lower_value};
use crate::gpu::flightrec::{frequency_hz, now};
use crate::gpu::native_pass::witness::lower_draw::{Path, PositionStatus};

const LEAVES: [&str; 3] = [
    "pipeline.topology", "pipeline.primitive_restart", "pipeline.rasterizer_discard",
];

#[derive(Default)]
struct Counts {
    eligible: u64,
    fresh: u64,
    inherited: u64,
    wrong_position: u64,
    missing: u64,
    pending_order: u64,
    candidate_equal: u64,
    candidate_different: u64,
    native_unreadable: u64,
    first: Option<(&'static str, First, u32)>,
}

#[derive(Default)]
pub(super) struct LowerRows {
    counts: [[Counts; LEAVES.len()]; Path::NAMES.len()],
    hits: u64,
    ticks: u64,
}

impl LowerRows {
    pub(super) fn member(
        &mut self, field: &Field, first: First, native: Result<&Value, TraceId>, member: Option<&Member>,
    ) -> Option<Result<Value, &'static str>> {
        let leaf = match field.lower {
            LowerLeaf::Topology => 0,
            LowerLeaf::PrimitiveRestart => 1,
            LowerLeaf::RasterizerDiscard => 2,
            _ => return None,
        };
        let start = now();
        let stamp = member.and_then(|member| member.draw.lower_draw);
        let path = stamp.map_or(Path::UNJOINED, |stamp| stamp.path as usize);
        let position = stamp.map_or(PositionStatus::Unjoined, |stamp| {
            if stamp.epoch == first.walk.epoch { stamp.position } else { PositionStatus::Wrong }
        });
        let value = lower_value(field.lower, member);
        let counts = &mut self.counts[path][leaf];
        counts.eligible += 1;
        counts.native_unreadable += u64::from(native.is_err());
        match position {
            PositionStatus::Wrong => counts.wrong_position += 1,
            PositionStatus::Unjoined => counts.missing += 1,
            _ if value.is_err() => counts.missing += 1,
            PositionStatus::Accepted | PositionStatus::AwaitingOrder => {
                counts.pending_order += u64::from(position == PositionStatus::AwaitingOrder);
                if path == Path::FullBind as usize {
                    counts.fresh += 1;
                } else {
                    counts.inherited += 1;
                }
            }
        }
        let candidate_difference = position == PositionStatus::AwaitingOrder
            && matches!((native, value), (Ok(a), Ok(b)) if *a != b);
        counts.candidate_equal += u64::from(position == PositionStatus::AwaitingOrder
            && matches!((native, value), (Ok(a), Ok(b)) if *a == b));
        counts.candidate_different += u64::from(candidate_difference);
        let result = match position {
            PositionStatus::Wrong => Err("wrong_pipeline_position"),
            _ if value.is_err() => value,
            PositionStatus::Unjoined => Err("no_joined_pipeline_position"),
            PositionStatus::AwaitingOrder => Err("accepted_order_receipt_pending"),
            PositionStatus::Accepted => value,
        };
        if let Some(reason) = if candidate_difference { Some("candidate_difference") } else { result.err() } {
            counts.first.get_or_insert((reason, first, field.next_rva));
        }
        self.hits += 1;
        self.ticks += now().saturating_sub(start);
        Some(result)
    }

    pub(super) fn render(self, out: &mut String, label: &str, flips: usize, complete: bool) {
        for (path, counts) in Path::NAMES.into_iter().zip(self.counts) {
            for (leaf, row) in LEAVES.into_iter().zip(counts) {
                let Counts { eligible, fresh, inherited, wrong_position, missing, pending_order,
                    candidate_equal, candidate_different, native_unreadable, first } = row;
                let _ = write!(out,
                    "NPASS LOWER_DRAW label={label} family=static_xpr path={path} leaf={leaf} eligible={eligible} fresh={fresh} inherited={inherited} wrong_position={wrong_position} missing={missing} pending_order={pending_order} candidate_equal={candidate_equal} candidate_different={candidate_different} native_unreadable={native_unreadable} witness_fault=0 proven_absence=0");
                if let Some((reason, first, next_rva)) = first {
                    let _ = write!(out, " first_reason={reason} next_rva={next_rva:#x} generation={:?} key={:?} bit={} occurrence={:?}",
                        first.generation, first.walk, first.bit, first.occurrence);
                }
                out.push('\n');
            }
        }
        let Self { hits, ticks, .. } = self;
        let per_flip = if complete && flips != 0 && hits != 0 {
            format!("{:.3}", ticks as f64 * 1_000_000.0 / frequency_hz() as f64 / flips as f64)
        } else {
            "unavailable".to_owned()
        };
        let _ = writeln!(out,
            "NPASS COST label={label} group=witness_pipeline_projection hits={hits} ticks={ticks} per_flip_us={per_flip}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::gfx_key::{GfxKey, GfxStageKey, GfxState};
    use crate::gpu::native_pass::{
        readers::Source, span::WalkId,
        witness::{DrawEvidence, IndirectOperands, InputAssemblyEvidence, Occurrence,
            PipelineEvidence, PixelFallback, lower_draw::Stamp},
    };
    use ash::vk::PrimitiveTopology;

    #[test]
    fn a_candidate_difference_does_not_count_as_a_joined_comparison() {
        let field = Field { name: LEAVES[0], source: Source::Title, slot: None, face: None,
            next_rva: 0xab629c, lower: LowerLeaf::Topology, resolve: None };
        let occurrence = Occurrence { queue: 0, submit: 1, original_ordinal: 0, accepted_ordinal: 0,
            invocation: 8, replay: 0, packet_offset: 40, expanded_ordinal: 0 };
        let mut draw = DrawEvidence::cached(None);
        draw.lower_draw = Some(Stamp { epoch: 7, path: Path::Delta, position: PositionStatus::AwaitingOrder });
        draw.pipeline = Some(PipelineEvidence {
            key: GfxKey::from_state(GfxStageKey { translation: 1, io_mask: 0 }, None, &GfxState {
                rect: false, colors: [0; 8], masks: [0; 8], blend: [0; 8],
                depth: 0, topology_class: 2, depth_clamp: false,
            }),
            blend: [0; 8], write_masks: 0, fallback: PixelFallback::None,
            assembly: InputAssemblyEvidence { topology: Some(PrimitiveTopology::TRIANGLE_FAN),
                restart: Some(false), discard: Some(false) },
            blend_constants: None,
        });
        let mut member = Member { occurrence, draw, shader_origins: [None; 2], operands: IndirectOperands {
            base: 0, offset: 0, index_base: 0, index_count: 0, index_width: None,
            instance_location: None, words: None,
        }};
        let first = First { walk: WalkId { epoch: 7, producer: 1, activation: 1 },
            generation: Some(3), bit: 0, occurrence: Some(occurrence) };
        let mut rows = LowerRows::default();
        let native = Value::U32(PrimitiveTopology::TRIANGLE_LIST.as_raw() as u32);
        let fan = Value::U32(PrimitiveTopology::TRIANGLE_FAN.as_raw() as u32);
        assert_eq!(rows.member(&field, first, Ok(&native), Some(&member)),
            Some(Err("accepted_order_receipt_pending")));
        let counts = &rows.counts[Path::Delta as usize][0];
        assert_eq!((counts.pending_order, counts.candidate_different), (1, 1));
        member.draw.lower_draw.as_mut().unwrap().position = PositionStatus::Accepted;
        assert_eq!(rows.member(&field, first, Ok(&native), Some(&member)), Some(Ok(fan)));
        for (name, lower) in [(LEAVES[1], LowerLeaf::PrimitiveRestart), (LEAVES[2], LowerLeaf::RasterizerDiscard)] {
            let field = Field { name, lower, ..field };
            let unreadable = Err(TraceId { reason: "no_proved_title_setter", next_rva: field.next_rva });
            assert_eq!(rows.member(&field, first, unreadable, Some(&member)), Some(Ok(Value::Bool(false))));
        }
        assert_eq!(rows.counts[Path::Delta as usize][2].native_unreadable, 1);
    }
}
