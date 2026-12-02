//! Map captured title inputs without accessing the executing renderer.

use super::desc;
use super::game::{
    ARGUMENT_RECORD, AttachmentInputs, BlendInputs, BlendRun, GameField, GameMemory, INDEXED_INDIRECT_BYTES, IndexCache, TraceId, WalkInputs,
    INSTANCE_BINDING, read_argument_record,
};
use super::gfx_key::{GfxKey, GfxStageKey, GfxState, target_write_mask};

pub(super) struct GameMaps;

impl GameMaps {
    fn argument_base(&self, descriptor_address: u64) -> u64 {
        desc::buffer_address(descriptor_address as u32, (descriptor_address >> 32) as u32)
    }

    fn index_width(&self, high: u32) -> u32 {
        let wide = high & 0x3fff_0000 == 0x40000;
        desc::index_element_width(u32::from(wide)).expect("the title selects index type 0 or 1")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Argument {
    base: GameField<u64>,
    byte_offset: u32,
    record_bytes: u32,
    address_range: GameField<(u64, u64)>,
    record: GameField<[u32; 5]>,
}

impl Argument {
    pub(super) fn base(&self) -> &GameField<u64> {
        &self.base
    }

    pub(super) fn byte_offset(&self) -> u32 {
        self.byte_offset
    }

    pub(super) fn address_range(&self) -> &GameField<(u64, u64)> {
        &self.address_range
    }

    pub(super) fn record(&self) -> &GameField<[u32; 5]> {
        &self.record
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexSource {
    address: u64,
    table_count: u32,
    width_selector_bytes: u32,
}

const INDEX_INHERITED: TraceId = TraceId {
    reason: "inherited_index_setter_not_proved",
    next_rva: 0xad8e58,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Index {
    pub(super) base: GameField<u64>,
    pub(super) count: GameField<u32>,
    pub(super) width: GameField<u32>,
}

impl Index {
    fn unreadable(trace: TraceId) -> Self {
        Self {
            base: GameField::Unreadable(trace),
            count: GameField::Unreadable(trace),
            width: GameField::Unreadable(trace),
        }
    }
}

struct IndexHistory {
    cache: Option<IndexCache>,
    current_run: Option<u16>,
    effective: Index,
}

impl IndexHistory {
    fn advance(&mut self, run: u16, input: &IndexSource) -> Index {
        if self.current_run == Some(run) {
            return self.effective;
        }
        self.current_run = Some(run);
        if let Some(cache) = &mut self.cache {
            if cache.force || input.address != cache.address {
                self.effective.base = GameField::Read(desc::index_buffer_address(input.address));
                self.effective.count = GameField::Read(input.table_count);
                cache.address = input.address;
            }
            let width_selector = u8::from(input.width_selector_bytes == 4);
            if cache.force || width_selector != cache.width_selector {
                self.effective.width = GameField::Read(input.width_selector_bytes);
                cache.width_selector = width_selector;
            }
        }
        self.effective
    }

    fn gap(&mut self, trace: TraceId) -> Index {
        self.cache = self.cache.filter(|cache| cache.force);
        self.current_run = None;
        self.effective = Index::unreadable(trace);
        self.effective
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Exit {
    Identity,
    ArgumentBase(u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PredictedMember {
    bit: u16,
    visible_ordinal: u16,
    qualified_ordinal: u16,
    argument: Argument,
    // These are setter inputs. A cache hit can preserve a different effective count.
    source_index: GameField<IndexSource>,
    index: Index,
    instance_location: GameField<u32>,
}

impl PredictedMember {
    pub(super) fn bit(&self) -> u16 {
        self.bit
    }

    pub(super) fn argument(&self) -> &Argument {
        &self.argument
    }

    pub(super) fn instance_location(&self) -> &GameField<u32> {
        &self.instance_location
    }

    pub(super) fn index(&self) -> &Index {
        &self.index
    }
}

pub(super) const PIPELINE_INPUTS: usize = 8;
pub(super) const TOPOLOGY_TRACE: TraceId = TraceId { reason: "command_word", next_rva: 0xad8f03 };
pub(super) const DEPTH_CLAMP_TRACE: TraceId = TraceId { reason: "command_word", next_rva: 0xa84ed9 };
pub(super) const VS_TRANSLATION_TRACE: TraceId = TraceId {
    reason: "vertex_stage_and_spec", next_rva: 0xa84e18,
};
pub(super) const PS_TRANSLATION_TRACE: TraceId = TraceId {
    reason: "pixel_stage_spec_and_lod_selection", next_rva: 0xa84e1b,
};
const NO_BLEND: TraceId = TraceId { reason: "blend_source_unavailable", next_rva: 0xa84e2f };
const BLEND_TAIL: TraceId = TraceId { reason: "inherited_blend_controls", next_rva: 0x91182d };

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PixelTranslation {
    // The host selection must resolve the LOD fallback before this is readable.
    pub(super) stage: Option<GfxStageKey>,
    // The shader setter's mask is independent of the material's target mask.
    pub(super) shader_write_masks: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PipelineInputs {
    pub(super) blend_runs: GameField<Vec<BlendRun>>,
    // Lane 3 supplies formats. Key construction needs the effective formats
    // after target use, exports, and duplicate views have been resolved.
    pub(super) color_formats: GameField<[i32; 8]>,
    pub(super) depth_format: GameField<i32>,
    pub(super) topology: GameField<(u8, bool)>, // topology class and rectangle flag
    pub(super) depth_clamp: GameField<bool>,
    pub(super) vertex_translation: GameField<GfxStageKey>,
    pub(super) pixel_translation: GameField<PixelTranslation>,
}

impl PipelineInputs {
    fn unreadable() -> Self {
        Self {
            blend_runs: GameField::Unreadable(NO_BLEND),
            color_formats: GameField::Unreadable(TraceId {
                reason: "effective_color_formats", next_rva: 0x912080,
            }),
            depth_format: GameField::Unreadable(TraceId {
                reason: "effective_depth_format", next_rva: 0x912080,
            }),
            topology: GameField::Unreadable(TOPOLOGY_TRACE),
            depth_clamp: GameField::Unreadable(DEPTH_CLAMP_TRACE),
            vertex_translation: GameField::Unreadable(VS_TRANSLATION_TRACE),
            pixel_translation: GameField::Unreadable(PS_TRANSLATION_TRACE),
        }
    }

    pub(super) fn readable(&self, blend: BlendInputs) -> usize {
        [
            blend.record.get().is_ok(),
            blend.write_masks.get().is_ok(),
            self.color_formats.get().is_ok(),
            self.depth_format.get().is_ok(),
            self.topology.get().is_ok(),
            self.depth_clamp.get().is_ok(),
            self.vertex_translation.get().is_ok(),
            self.pixel_translation.get().is_ok(),
        ]
        .into_iter()
        .filter(|&readable| readable)
        .count()
    }

    pub(super) fn key(&self, inputs: BlendInputs) -> Result<GfxKey, TraceId> {
        let record = *inputs.record.get()?;
        let target_mask = *inputs.write_masks.get()?;
        let colors = *self.color_formats.get()?;
        let depth = *self.depth_format.get()?;
        let (topology_class, rect) = *self.topology.get()?;
        let depth_clamp = *self.depth_clamp.get()?;
        let vertex = *self.vertex_translation.get()?;
        let pixel = *self.pixel_translation.get()?;
        let mut blend = [0; 8];
        let mut masks = [0; 8];
        for (target, &format) in colors.iter().enumerate() {
            if format != ash::vk::Format::UNDEFINED.as_raw() {
                blend[target] = record.control(target).ok_or(BLEND_TAIL)?;
                masks[target] = target_write_mask(target_mask & pixel.shader_write_masks, target);
            }
        }
        Ok(GfxKey::from_state(vertex, pixel.stage, &GfxState {
            rect,
            colors,
            blend,
            masks,
            depth,
            topology_class,
            depth_clamp,
        }))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PredictedWalk {
    section: u64,
    draw_index: i32,
    members: GameField<Vec<PredictedMember>>,
    exit: GameField<Exit>,
    pipeline: PipelineInputs,
    pub(super) attachments: AttachmentInputs,
}

impl PredictedWalk {
    pub(super) fn members(&self) -> &GameField<Vec<PredictedMember>> {
        &self.members
    }

    pub(super) fn read_submitted_arguments(&mut self, memory: &GameMemory<'_>) {
        if let GameField::Read(members) = &mut self.members {
            for member in members {
                let argument = &mut member.argument;
                // The walk captured section+0x40 and selected the bit. The
                // record contents can change between that walk and submission.
                if let Ok(&(start, _)) = argument.address_range().get() {
                    argument.record = read_argument_record(memory, start);
                }
            }
        }
    }

    pub(super) fn with_blend_runs(mut self, runs: Option<GameField<Vec<BlendRun>>>) -> Self {
        if let Some(runs) = runs {
            self.pipeline.blend_runs = runs;
        }
        self
    }

    pub(super) fn pipeline(&self) -> &PipelineInputs {
        &self.pipeline
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::game::BlendRecord;

    #[test]
    fn complete_inputs_use_the_renderer_key_mapping() {
        let mut pipeline = PipelineInputs::unreadable();
        let mut colors = [0; 8];
        colors[2] = ash::vk::Format::R8G8B8A8_UNORM.as_raw();
        pipeline.color_formats = GameField::Read(colors);
        pipeline.depth_format = GameField::Read(0);
        pipeline.topology = GameField::Read((2, true));
        pipeline.depth_clamp = GameField::Read(true);
        let vertex = GfxStageKey { translation: 3, io_mask: 0xf };
        let pixel = GfxStageKey { translation: 7, io_mask: 3 };
        pipeline.vertex_translation = GameField::Read(vertex);
        pipeline.pixel_translation = GameField::Read(PixelTranslation {
            stage: Some(pixel), shader_write_masks: 0x500,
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
        assert_eq!(pipeline.key(game), Ok(witness));
    }
}

const MISSING_ARGUMENT: TraceId = TraceId {
    reason: "indirect_descriptor_base",
    next_rva: 0xad8c77,
};
const ARGUMENT_RANGE: TraceId = TraceId {
    reason: "indirect_record_address_overflow",
    next_rva: 0xad8ef4,
};

fn argument(input: &GameField<Option<u64>>, maps: &GameMaps, bit: u16) -> Argument {
    let base = match input {
        GameField::Read(Some(value)) => GameField::Read(maps.argument_base(*value)),
        GameField::Read(None) => GameField::Unreadable(MISSING_ARGUMENT),
        GameField::Unreadable(trace) => GameField::Unreadable(*trace),
    };
    let byte_offset = INDEXED_INDIRECT_BYTES * u32::from(bit);
    let address_range = match base.get() {
        Ok(&base) => base
            .checked_add(u64::from(byte_offset))
            .and_then(|start| Some((start, start.checked_add(u64::from(INDEXED_INDIRECT_BYTES))?)))
            .map_or(GameField::Unreadable(ARGUMENT_RANGE), GameField::Read),
        Err(trace) => GameField::Unreadable(trace),
    };
    Argument {
        base,
        byte_offset,
        record_bytes: INDEXED_INDIRECT_BYTES,
        address_range,
        record: GameField::Unreadable(ARGUMENT_RECORD),
    }
}

pub(super) fn predict(input: &WalkInputs, maps: &GameMaps) -> PredictedWalk {
    predict_with_cache(input, maps, None, &[])
}

pub(super) fn predict_with_cache(
    input: &WalkInputs,
    maps: &GameMaps,
    cache: Option<IndexCache>,
    instance_locations: &[(u16, GameField<u32>)],
) -> PredictedWalk {
    let mut instance_locations = instance_locations.iter().peekable();
    let mut index_history = IndexHistory {
        cache,
        current_run: None,
        effective: Index::unreadable(INDEX_INHERITED),
    };
    let members = match &input.members {
        GameField::Read(members) => GameField::Read(
            members
                .iter()
                .map(|member| {
                    let state = &input.runs[member.run].state;
                    let source_index = match state {
                        GameField::Read(state) => {
                            let high = state.dword(0xc);
                            GameField::Read(IndexSource {
                                address: desc::buffer_address(state.dword(0x8), high),
                                table_count: state.dword(0x10),
                                width_selector_bytes: maps.index_width(high),
                            })
                        }
                        GameField::Unreadable(trace) => GameField::Unreadable(*trace),
                    };
                    let index = match (state, &source_index) {
                        (GameField::Read(state), GameField::Read(input)) => {
                            index_history.advance(state.ordinal, input)
                        }
                        (_, GameField::Unreadable(trace)) => index_history.gap(*trace),
                        _ => index_history.gap(INDEX_INHERITED),
                    };
                    let bit = member.visible.bit;
                    while instance_locations.peek().is_some_and(|row| row.0 < bit) {
                        instance_locations.next();
                    }
                    let instance_location = instance_locations.next_if(|row| row.0 == bit)
                        .map_or(GameField::Unreadable(INSTANCE_BINDING), |row| row.1);
                    PredictedMember {
                        bit,
                        visible_ordinal: member.visible.ordinal,
                        qualified_ordinal: member.qualified,
                        argument: argument(&input.indirect_base, maps, member.visible.bit),
                        source_index,
                        index,
                        instance_location,
                    }
                })
                .collect::<Vec<_>>(),
        ),
        GameField::Unreadable(trace) => GameField::Unreadable(*trace),
    };
    let exit = match (&members, &input.indirect_base) {
        (GameField::Read(members), GameField::Read(None)) if members.is_empty() => {
            GameField::Read(Exit::Identity)
        }
        (GameField::Read(members), GameField::Read(Some(base))) if members.is_empty() => {
            GameField::Read(Exit::ArgumentBase(maps.argument_base(*base)))
        }
        _ => GameField::Unreadable(TraceId {
            reason: "remaining_title_exit_effects",
            next_rva: 0xad8f19,
        }),
    };
    PredictedWalk {
        section: input.section,
        draw_index: input.draw_index,
        members,
        exit,
        pipeline: PipelineInputs::unreadable(),
        attachments: AttachmentInputs::UNREADABLE,
    }
}
