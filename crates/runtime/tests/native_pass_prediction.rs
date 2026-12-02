//! Link only the title readers, the predictor and pure mapping code.

#[path = "../src/gpu/desc.rs"]
mod desc;
#[path = "../src/gpu/native_pass/game.rs"]
mod game;
#[path = "../src/gpu/gfx_key.rs"]
mod gfx_key;
#[path = "../src/gpu/native_pass/predict.rs"]
mod predict;

use std::cell::RefCell;

use game::{GameField, GameMemory, GameScope, Visible, WalkInputs, read_walk};
use predict::{GameMaps, PredictedWalk, predict};

const DRAW: u64 = 0x10000;
const SECTION: u64 = 0x20000;
const MASK: u64 = 0x30000;
const CTX: u64 = 0x40000;
const META: u64 = 0x50000;
const MATERIAL_RUNS: u64 = 0x60000;
const MATERIALS: u64 = 0x70000;
const STATE_RUNS: u64 = 0x80000;
const STATES: u64 = 0x90000;
const PASSES: u64 = 0xa0000;
const ROOT: u64 = 0xb0000;
const MATERIAL_0: u64 = 0xc0000;
const MATERIAL_1: u64 = 0xd0000;
const ARGUMENT: u64 = 0x0000_1234_4321_0010;

#[derive(Default)]
struct Fixture {
    segments: Vec<(u64, Vec<u8>)>,
    reads: RefCell<Vec<(u64, usize)>>,
}

impl Fixture {
    fn write(&mut self, address: u64, bytes: impl Into<Vec<u8>>) {
        let bytes = bytes.into();
        assert!(self.segments.iter().all(|(base, existing)| {
            address + bytes.len() as u64 <= *base || *base + existing.len() as u64 <= address
        }));
        self.segments.push((address, bytes));
    }

    fn read(&self, address: u64, out: &mut [u8]) -> Option<()> {
        self.reads.borrow_mut().push((address, out.len()));
        let source = self.segments.iter().find_map(|(base, data)| {
            let offset = address.checked_sub(*base)? as usize;
            data.get(offset..offset.checked_add(out.len())?)
        })?;
        out.copy_from_slice(source);
        Some(())
    }

    fn run(&self) -> WalkInputs {
        let read = |address, out: &mut [u8]| self.read(address, out);
        let memory = GameMemory::new(&read);
        let scope = GameScope::single_mask_kind_zero(SECTION, MASK, DRAW, CTX, &memory).unwrap();
        read_walk(&scope, &memory)
    }
}

fn empty_base(count: u16) -> Fixture {
    let mut fixture = Fixture::default();
    fixture.write(
        DRAW + 0x20,
        [0i32.to_le_bytes(), (-7i32).to_le_bytes()].concat(),
    );
    fixture.write(SECTION + 0x64, count.to_le_bytes());
    fixture
}

fn sparse() -> Fixture {
    let mut fixture = empty_base(67);
    let first = (1u64 << 1) | (1u64 << 63);
    let second = (1u64 << 0) | (1u64 << 2) | (1u64 << 40);
    fixture.write(MASK, [first.to_le_bytes(), second.to_le_bytes()].concat());
    fixture.write(SECTION + 0x38, ROOT.to_le_bytes());
    fixture.write(SECTION + 0x40, (ARGUMENT | (0xfedcu64 << 48)).to_le_bytes());
    fixture.write(SECTION + 0x50, META.to_le_bytes());
    fixture.write(
        SECTION + 0x60,
        [2u16.to_le_bytes(), 2u16.to_le_bytes()].concat(),
    );
    fixture.write(CTX + 0x138, 2i32.to_le_bytes());
    let tables = [MATERIAL_RUNS, STATE_RUNS, MATERIALS, STATES, PASSES];
    fixture.write(META, tables.map(u64::to_le_bytes).concat());
    fixture.write(
        MATERIAL_RUNS,
        [0u16.to_le_bytes(), 50u16.to_le_bytes()].concat(),
    );
    fixture.write(
        STATE_RUNS,
        [0u16.to_le_bytes(), 65u16.to_le_bytes()].concat(),
    );
    fixture.write(
        MATERIALS,
        [MATERIAL_0.to_le_bytes(), MATERIAL_1.to_le_bytes()].concat(),
    );
    let mut passes = [0u32; 67];
    for bit in [1, 64, 66] {
        passes[bit] = 1;
    }
    passes[63] = 2;
    fixture.write(PASSES, passes.map(u32::to_le_bytes).concat());
    let mut states = [0u8; 64];
    states[0x18..0x1c].copy_from_slice(&0x20u32.to_le_bytes());
    states[0x38..0x3c].copy_from_slice(&0x40u32.to_le_bytes());
    states[0x28..0x2c].copy_from_slice(&0x1234_4320u32.to_le_bytes());
    states[0x2c..0x30].copy_from_slice(&0x0004_0012u32.to_le_bytes());
    states[0x30..0x34].copy_from_slice(&0x1000u32.to_le_bytes());
    fixture.write(STATES, states);
    let root_mask = (1u32 << 1) | (1 << 4) | (1 << 8);
    fixture.write(MATERIAL_0 + 0x3f4, root_mask.to_le_bytes());
    fixture.write(MATERIAL_1 + 0x3f4, (root_mask | (1 << 15)).to_le_bytes());
    fixture.write(
        ROOT + 0x80,
        [0xe0000u64, 0xf0000, 0x100000]
            .map(u64::to_le_bytes)
            .concat(),
    );
    fixture.write(
        ROOT + 0x100,
        [0x110000u64, 0x120000, 0x130000]
            .map(u64::to_le_bytes)
            .concat(),
    );
    fixture
}

#[test]
fn zero_count_skips_mask_and_metadata() {
    let fixture = empty_base(0);
    let input = fixture.run();
    assert_eq!(input.draw_index, -7);
    assert_eq!(input.indirect_base, GameField::Read(None));
    assert!(input.members.get().unwrap().is_empty());
    assert_eq!(
        *fixture.reads.borrow(),
        [(DRAW + 0x20, 8), (SECTION + 0x64, 2)]
    );
}

#[test]
fn dirty_padding_is_not_visible() {
    let mut fixture = empty_base(1);
    fixture.write(MASK, (1u64 << 1).to_le_bytes());
    let input = fixture.run();
    assert_eq!(input.mask_words, GameField::Read(vec![0]));
    assert_eq!(input.indirect_base, GameField::Read(None));
    assert!(input.members.get().unwrap().is_empty());
    assert_eq!(fixture.reads.borrow().last(), Some(&(MASK, 8)));
}

#[test]
fn all_zero_mask_reads_its_whole_extent_and_skips_metadata() {
    let mut fixture = empty_base(66);
    fixture.write(MASK, [0u8; 16]);
    let input = fixture.run();
    assert_eq!(input.indirect_base, GameField::Read(None));
    assert!(input.members.get().unwrap().is_empty());
    assert_eq!(fixture.reads.borrow().last(), Some(&(MASK, 16)));
}

#[test]
fn nonzero_kind_does_not_open_a_game_scope() {
    let mut fixture = Fixture::default();
    fixture.write(
        DRAW + 0x20,
        [(-1i32).to_le_bytes(), 7i32.to_le_bytes()].concat(),
    );
    let read = |address, out: &mut [u8]| fixture.read(address, out);
    let memory = GameMemory::new(&read);
    assert!(GameScope::single_mask_kind_zero(SECTION, MASK, DRAW, CTX, &memory).is_none());
}

#[test]
fn sparse_bits_use_independent_ordinals_runs_and_offsets() {
    let input = sparse().run();
    let actual: Vec<_> = input
        .pass_words
        .get()
        .unwrap()
        .iter()
        .map(|pass| pass.visible)
        .collect();
    assert_eq!(
        actual,
        [
            Visible { bit: 1, ordinal: 0 },
            Visible {
                bit: 63,
                ordinal: 1
            },
            Visible {
                bit: 64,
                ordinal: 2
            },
            Visible {
                bit: 66,
                ordinal: 3
            }
        ]
    );
    let members = input.members.get().unwrap();
    assert_eq!(
        members
            .iter()
            .map(|item| item.qualified)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(
        input.runs[members[1].run].material.get().unwrap().ordinal,
        1
    );
    assert_eq!(input.runs[members[1].run].state.get().unwrap().ordinal, 0);
    assert_eq!(input.runs[members[2].run].state.get().unwrap().ordinal, 1);
    let root = &input.runs[members[2].run].root;
    assert_eq!(root.unmodeled_bits, GameField::Read(1 << 15));
    let words = root.low_words.get().unwrap();
    assert_eq!(
        [words[1], words[4], words[8]],
        [Some(0x110000), Some(0x120000), Some(0x130000)]
    );
    let predicted: PredictedWalk = predict(&input, &GameMaps);
    let argument = predicted.members().get().unwrap()[1].argument();
    assert_eq!(argument.base(), &GameField::Read(ARGUMENT));
    assert_eq!(argument.byte_offset(), 1280);
    assert_eq!(
        argument.address_range(),
        &GameField::Read((ARGUMENT + 1280, ARGUMENT + 1300))
    );
}

#[test]
fn a_missing_base_does_not_hide_an_independent_offset() {
    let mut fixture = sparse();
    fixture.segments.retain(|&(base, _)| base != SECTION + 0x40);
    let predicted = predict(&fixture.run(), &GameMaps);
    let argument = predicted.members().get().unwrap()[2].argument();
    assert_eq!(argument.base().get().unwrap_err().next_rva, 0xad8c77);
    assert_eq!(argument.byte_offset(), 1320);
}

#[test]
fn all_rejected_visible_bits_still_reach_argument_base_setup() {
    let mut fixture = sparse();
    fixture
        .segments
        .iter_mut()
        .find(|(base, _)| *base == PASSES)
        .unwrap()
        .1
        .fill(0);
    let input = fixture.run();
    assert!(input.members.get().unwrap().is_empty());
    assert!(matches!(input.indirect_base, GameField::Read(Some(_))));
    assert!(input.runs.is_empty());
    let reads = fixture.reads.borrow();
    let base_read = reads
        .iter()
        .position(|&(base, _)| base == SECTION + 0x40)
        .unwrap();
    let pass_read = reads.iter().position(|&(base, _)| base == PASSES).unwrap();
    assert!(base_read < pass_read);
}

#[test]
fn invalid_material_order_preserves_the_state_run() {
    let mut fixture = sparse();
    fixture
        .segments
        .iter_mut()
        .find(|(base, _)| *base == MATERIAL_RUNS)
        .unwrap()
        .1 = [50u16.to_le_bytes(), 0u16.to_le_bytes()].concat();
    let input = fixture.run();
    let item = &input.runs[input.members.get().unwrap()[0].run];
    assert_eq!(item.material.get().unwrap_err().next_rva, 0xad8dd3);
    assert_eq!(item.state.get().unwrap().ordinal, 0);
}

#[test]
fn address_hit_preserves_the_earlier_effective_count_across_runs() {
    use game::IndexCache;
    use predict::predict_with_cache;

    let mut fixture = sparse();
    let records = &mut fixture
        .segments
        .iter_mut()
        .find(|(base, _)| *base == STATES)
        .unwrap()
        .1;
    let low = 0x1234_4321u32;
    records[8..12].copy_from_slice(&low.to_le_bytes());
    records[12..16].copy_from_slice(&0x12u32.to_le_bytes());
    records[16..20].copy_from_slice(&123u32.to_le_bytes());
    records[0x28..0x2c].copy_from_slice(&low.to_le_bytes());
    records[0x2c..0x30].copy_from_slice(&0x0004_0012u32.to_le_bytes());
    records[0x30..0x34].copy_from_slice(&321u32.to_le_bytes());
    let input = fixture.run();
    let prediction = predict_with_cache(
        &input,
        &GameMaps,
        Some(IndexCache {
            force: false,
            address: 0,
            width_selector: 1,
        }),
    );
    let members = prediction.members().get().unwrap();
    let first = members[0].index();
    let last = members[2].index();
    assert_eq!(first.base, GameField::Read(0x0012_1234_4320));
    assert_eq!(first.count, GameField::Read(123));
    assert_eq!(first.width, GameField::Read(2));
    assert_eq!(last.base, first.base);
    assert_eq!(last.count, GameField::Read(123));
    assert_eq!(last.width, GameField::Read(4));
    let forced = predict_with_cache(
        &input,
        &GameMaps,
        Some(IndexCache {
            force: true,
            address: 0,
            width_selector: 1,
        }),
    );
    assert_eq!(
        forced.members().get().unwrap()[2].index().count,
        GameField::Read(321)
    );

    let inherited = predict_with_cache(
        &input,
        &GameMaps,
        Some(IndexCache {
            force: false,
            address: 0x0012_1234_4321,
            width_selector: 0,
        }),
    );
    let first = inherited.members().get().unwrap()[0].index();
    assert!(first.count.get().is_err());
    assert!(first.width.get().is_err());
}
