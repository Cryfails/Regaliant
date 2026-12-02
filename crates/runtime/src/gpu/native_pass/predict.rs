//! Map captured title inputs without accessing the executing renderer.

use super::desc;
use super::game::{GameField, TraceId, WalkInputs};

const INDEXED_INDIRECT_BYTES: u32 = 20;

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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexSource {
    address: u64,
    table_count: u32,
    width_selector_bytes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PredictedMember {
    bit: u16,
    visible_ordinal: u16,
    qualified_ordinal: u16,
    argument: Argument,
    // These are setter inputs. A cache hit can preserve a different effective count.
    source_index: GameField<IndexSource>,
}

impl PredictedMember {
    pub(super) fn argument(&self) -> &Argument {
        &self.argument
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PredictedWalk {
    section: u64,
    draw_index: i32,
    members: GameField<Vec<PredictedMember>>,
}

impl PredictedWalk {
    pub(super) fn members(&self) -> &GameField<Vec<PredictedMember>> {
        &self.members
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
    }
}

pub(super) fn predict(input: &WalkInputs, maps: &GameMaps) -> PredictedWalk {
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
                    PredictedMember {
                        bit: member.visible.bit,
                        visible_ordinal: member.visible.ordinal,
                        qualified_ordinal: member.qualified,
                        argument: argument(&input.indirect_base, maps, member.visible.bit),
                        source_index,
                    }
                })
                .collect(),
        ),
        GameField::Unreadable(trace) => GameField::Unreadable(*trace),
    };
    PredictedWalk {
        section: input.section,
        draw_index: input.draw_index,
        members,
    }
}
