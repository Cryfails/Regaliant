//! Tests of the register pairs a draw record states (`pairs`, owner G488, unit FW2, G398). Made-up records and register files: no title, no GPU.
//! Filters: `pairs_` (all of them), `pairs_viewport`, `pairs_targets`, `pairs_depth`, `pairs_blend`, `pairs_raster`, `pairs_index`,
//! `pairs_why`, `pairs_hook`. The must-change-nothing cases are named `pairs_nothing_*`.

use std::sync::Arc;

use super::handlers::{handle, Local, Regs, ViewportTemplateAt};
use super::pairs::{self, id, reason, ctx, registry, value_at, VGT_INDEX_TYPE};
use super::rings::ThreadRing;
use super::sites::Hook;
use super::state::{ColorSlot, DepthSlot, DrawKind, DrawRecord, Owner, State, Targets, Z_ALTERNATE, Z_RECT};

const CB: u64 = 0x7f00_1000;

fn bits(value: f32) -> u32 {
    value.to_bits()
}

fn record_of(state: State) -> DrawRecord {
    DrawRecord::new(1, 1, 1, DrawKind::Auto, 0x5000, CB, 4, 0, 3, 1, &state)
}

fn pairs_of(state: State) -> Vec<(u32, u32)> {
    pairs::record_pairs(&record_of(state))
}

const FLAGS: [u32; 2] = [0x8000_0000, 0x0000_8000];

fn viewport_state(rect: [i32; 4], flags: Option<[u32; 2]>) -> State {
    let mut state = State::default();
    state.set_viewport(rect[0], rect[1], rect[2], rect[3]);
    state.note_viewport_flags(flags);
    state
}

// ------------------------------------------------------------------------------------------------------------------- viewport

/// The ten viewport values of a full screen rectangle: scale half the extent (Y negative), offset half the extent, the title's Z pair, the
/// scissor words with the template's top bits, and the fixed depth range.
#[test]
fn pairs_viewport_a_full_screen_rectangle() {
    let values = pairs::viewport_values([0, 0, 1920, 1080], Z_RECT, FLAGS);
    assert_eq!(values[0], bits(960.0), "XSCALE");
    assert_eq!(values[1], bits(-540.0), "YSCALE is negative: the title's sign, not the rectangle's");
    assert_eq!(values[2], 0x3f80_0000, "ZSCALE");
    assert_eq!(values[3], bits(960.0), "XOFFSET");
    assert_eq!(values[4], bits(540.0), "YOFFSET");
    assert_eq!(values[5], 0, "ZOFFSET");
    assert_eq!(values[6], 0x8000_0000, "VPORT_SCISSOR_0_TL");
    assert_eq!(values[7], 0x0438_8780, "VPORT_SCISSOR_0_BR");
    assert_eq!(values[8], bits(0.0), "ZMIN");
    assert_eq!(values[9], bits(1.0), "ZMAX");
}

/// An offset rectangle, and the alternate viewport's 0.5 and 0.5 Z pair.
#[test]
fn pairs_viewport_an_offset_rectangle_and_the_alternate_z_pair() {
    let values = pairs::viewport_values([100, 40, 612, 296], Z_RECT, [0, 0]);
    assert_eq!((values[0], values[1], values[3], values[4]), (bits(256.0), bits(-128.0), bits(356.0), bits(168.0)));
    assert_eq!((values[6], values[7]), (100 | (40 << 16), 612 | (296 << 16)));
    let values = pairs::viewport_values([0, 0, 1280, 720], Z_ALTERNATE, [0, 0]);
    assert_eq!((values[2], values[5]), (0x3f00_0000, 0x3f00_0000));
}

/// The title's arithmetic for every i32: the extent is the 32 bit wrapping difference read as signed, the origin is read as unsigned, the
/// scissor words keep 15 bits of each edge.
#[test]
fn pairs_viewport_wrapping_extent_unsigned_origin_and_the_15_bit_scissor() {
    // x0 = i32::MAX and x1 = i32::MIN: the wrapping difference is 1, not -2^32.
    let values = pairs::viewport_values([i32::MAX, 0, i32::MIN, 0], Z_RECT, [0, 0]);
    assert_eq!(values[0], bits(0.5), "half of an extent of one");
    // A negative origin is read as an unsigned integer: -10 is 4294967286, which an f32 holds as 4294967296.
    let values = pairs::viewport_values([-10, -20, 50, 60], Z_RECT, [0, 0]);
    assert_eq!(values[0], bits(30.0), "XSCALE from the wrapped extent 60");
    assert_eq!(values[1], bits(-40.0), "YSCALE from the wrapped extent 80");
    assert_eq!(values[3], bits(4_294_967_296.0), "XOFFSET: 0.5 * 60 + 4294967286 rounds to 2^32");
    // Edges above 15 bits are cut (x at bits 0..15, y at bits 16..31).
    let values = pairs::viewport_values([0x8005, 0, 0x1_0000, 0x9000], Z_RECT, [0x8000_0000, 0]);
    assert_eq!(values[6], 5 | 0x8000_0000, "TL: x 0x8005 keeps 0x0005, y 0");
    assert_eq!(values[7], 0x1000 << 16, "BR: x 0x10000 keeps 0, y 0x9000 keeps 0x1000");
}

/// The block's other registers: VTE as the registry gives it, the screen offset in units of 16 pixels (X in bits 2..8, Y in bits 18..24, cut at
/// 0x1fc), and the two guard band clip adjusts (the two discard adjusts as the registry gives them).
#[test]
fn pairs_viewport_vte_screen_offset_and_guard_band() {
    let extra = pairs::viewport_extra_pairs([0, 0, 1920, 1080]);
    let at = |address: u32| value_at(&extra, address);
    assert_eq!(at(0x28818), Some(0x43f), "PA_CL_VTE_CNTL");
    // The offset is (960, 540): 960 / 16 + 0.5 = 60.5 -> 60 and 540 / 16 + 0.5 = 34.25 -> 34.
    assert_eq!(at(0x28234), Some((34 << 16) | 60), "PA_SU_HARDWARE_SCREEN_OFFSET");
    // The snapped offsets are (60 << 4) & !63 = 960 and (34 << 4) & !63 = 512. A = ((32767.99609375 - half) - offset) + snapped,
    // B = ((offset - half) - snapped) + 32768; the clip adjust is min(A, B) / half (B only when B < A).
    let vert = (32_199.996_093_75f32) / 540.0;
    let horz = (31_807.996_093_75f32) / 960.0;
    assert_eq!(at(0x28be8), Some(bits(vert)), "PA_CL_GB_VERT_CLIP_ADJ");
    assert_eq!(at(0x28bf0), Some(bits(horz)), "PA_CL_GB_HORZ_CLIP_ADJ");
    assert_eq!((at(0x28bec), at(0x28bf4)), (Some(0x3f80_0000), Some(0x3f80_0000)), "the discard adjusts are the registry's 1.0");
    // A huge rectangle cuts the offsets at 0x1fc (the title's `min`).
    let extra = pairs::viewport_extra_pairs([0, 0, i32::MAX, i32::MAX]);
    assert_eq!(value_at(&extra, 0x28234), Some(0x01fc_01fc));
}

/// A viewport whose template was not read states eight of its ten registers (everything but the two scissor words, which carry the template's
/// bits), and the reason names the template.
#[test]
fn pairs_viewport_without_the_template_states_all_but_the_scissor_words() {
    let state = viewport_state([0, 0, 640, 360], None);
    let pairs = pairs_of(state);
    assert_eq!(value_at(&pairs, 0x2843c), Some(bits(320.0)));
    assert_eq!(value_at(&pairs, 0x28444), Some(bits(-180.0)));
    assert_eq!(value_at(&pairs, 0x282d0), Some(bits(0.0)));
    assert_eq!(value_at(&pairs, 0x282d4), Some(bits(1.0)));
    assert_eq!((value_at(&pairs, 0x28250), value_at(&pairs, 0x28254)), (None, None));
    assert_eq!(pairs::why_unstated(&record_of(state), 0x28250, "PA_SC_VPORT_SCISSOR_0_TL"), reason::VIEWPORT_TEMPLATE_UNREAD);
    // With the template read, the scissor words are stated.
    let pairs = pairs_of(viewport_state([0, 0, 640, 360], Some(FLAGS)));
    assert_eq!(value_at(&pairs, 0x28250), Some(0x8000_0000));
    assert_eq!(value_at(&pairs, 0x28254), Some(640 | (360 << 16) | 0x8000));
}

/// The generic scissor is the scissor writers' (the viewport setter's second block, the override, the clip push and pop), not the viewport's:
/// an override changes it and leaves the viewport scissor at the viewport's rectangle.
#[test]
fn pairs_viewport_generic_scissor_follows_the_scissor_writers_and_the_viewport_scissor_does_not() {
    let mut state = viewport_state([8, 16, 1920, 1080], Some(FLAGS));
    state.note_scissor_flags(Some(FLAGS));
    let pairs = pairs_of(state);
    assert_eq!(value_at(&pairs, 0x28240), Some(0x8010_0008), "GENERIC_SCISSOR_TL from the viewport's rectangle");
    assert_eq!(value_at(&pairs, 0x28244), Some(0x0438_8780));
    assert_eq!(value_at(&pairs, 0x28250), Some(0x8010_0008), "VPORT_SCISSOR_0_TL from the viewport's rectangle");
    // An override: entry is x0, x1, y0, y1.
    state.set_scissor_override([100, 200, 50, 150], Some(FLAGS));
    let pairs = pairs_of(state);
    assert_eq!(value_at(&pairs, 0x28240), Some(100 | (50 << 16) | 0x8000_0000), "GENERIC_SCISSOR_TL follows the override");
    assert_eq!(value_at(&pairs, 0x28244), Some(200 | (150 << 16) | 0x8000));
    assert_eq!(value_at(&pairs, 0x28250), Some(0x8010_0008), "the viewport scissor is not the override's");
    // No scissor writer at all: none stated, with the reason.
    let record = record_of(State::default());
    assert_eq!(pairs::generic_scissor_words(&record.state), Err(reason::NO_SCISSOR));
}

// ---------------------------------------------------------------------------------------------------------------------- targets

fn bound_owner(address: u64) -> Owner {
    Owner { address, info: [0, 0, 1, 0, 0], info_read: true, ..Owner::default() }
}

fn block_of(base: u64) -> [u64; 16] {
    std::array::from_fn(|i| ((base + i as u64) << 32) | i as u64)
}

/// A bound colour slot sends its owner's block: sixteen registers (the registry's own indices for that slot) with the block's values; a slot
/// the setter passes 0 for sends the registry's values whole; a slot whose owner was not read states nothing.
#[test]
fn pairs_targets_color_slots_bound_null_and_unread() {
    let mut targets = Targets::default();
    targets.colors[0] = bound_owner(0x1000);
    targets.colors[1] = bound_owner(0x2000);
    // A usage byte that fails the setter's test (`(byte | 2) == 3`): 0 is passed, the null template goes out.
    targets.colors[3] = Owner { address: 0x4000, info: [0; 5], info_read: true, ..Owner::default() };
    // An owner whose bytes were not read: nothing is stated.
    targets.colors[4] = Owner { address: 0x5000, ..Owner::default() };
    let mut asked = Vec::new();
    targets.note_blocks(
        |address| {
            asked.push(address);
            Some(block_of(address))
        },
        |_| None,
    );
    assert_eq!(asked, [0x1000 + 0xdc, 0x2000 + 0xdc], "only bound owners' blocks are read, at owner+0xdc");
    assert_eq!(targets.bound, 0b11);
    assert!(matches!(targets.color_slot(0), ColorSlot::Bound(_)));
    assert!(matches!(targets.color_slot(2), ColorSlot::Null), "no owner: the null template");
    assert!(matches!(targets.color_slot(3), ColorSlot::Null));
    assert!(matches!(targets.color_slot(4), ColorSlot::Unread));

    let mut state = State::default();
    state.set_targets(targets);
    let pairs = pairs_of(state);
    let run = registry(id::COLOR_NULL);
    for i in 0..16 {
        assert_eq!(value_at(&pairs, ctx(run[i].0)), Some((0x1000 + 0xdc + i) as u32), "slot 0 register {i}");
        assert_eq!(value_at(&pairs, ctx(run[16 + i].0)), Some((0x2000 + 0xdc + i) as u32), "slot 1 register {i}");
        assert_eq!(value_at(&pairs, ctx(run[32 + i].0)), Some(run[32 + i].1), "slot 2 sends the registry's value");
        assert_eq!(value_at(&pairs, ctx(run[48 + i].0)), Some(run[48 + i].1), "slot 3 sends the registry's value");
        assert_eq!(value_at(&pairs, ctx(run[64 + i].0)), None, "slot 4 was not read");
    }
    // The first register of slot 0 is CB_COLOR0_BASE, the first of slot 1 is 15 registers later (CB_COLOR1_BASE).
    assert_eq!(ctx(run[0].0), 0x28c60);
    assert_eq!(ctx(run[16].0), 0x28c60 + 4 * 15);
    // PITCH and SLICE are in no slot's sixteen: the title never sends them.
    assert_eq!(value_at(&pairs, 0x28c64), None);
    assert_eq!(pairs::why_unstated(&record_of(state), 0x28c64, "CB_COLOR0_PITCH"), reason::NEVER_SENT);
    assert_eq!(pairs::why_unstated(&record_of(state), 0x28c68, "CB_COLOR0_SLICE"), reason::NEVER_SENT);
    assert_eq!(pairs::why_unstated(&record_of(state), ctx(run[64].0), "CB_COLOR4_BASE"), reason::OWNER_UNREAD);
}

/// The set's flag bit 0 moves the block to owner+0x15c.
#[test]
fn pairs_targets_the_flag_dword_moves_the_color_block() {
    let mut targets = Targets { flags: 1, ..Targets::default() };
    targets.colors[0] = bound_owner(0x1000);
    let mut asked = Vec::new();
    targets.note_blocks(
        |address| {
            asked.push(address);
            None
        },
        |_| None,
    );
    assert_eq!(asked, [0x1000 + 0x15c]);
    assert!(matches!(targets.color_slot(0), ColorSlot::Unread), "a block that could not be read states nothing");
}

/// A record without targets states no colour or depth register, and says why.
#[test]
fn pairs_nothing_a_record_with_no_targets_states_no_target_register() {
    let state = State::default();
    assert!(pairs_of(state).is_empty(), "a record that states nothing answers nothing");
    let record = record_of(state);
    assert_eq!(pairs::why_unstated(&record, 0x28c60, "CB_COLOR0_BASE"), reason::NO_TARGETS);
    assert_eq!(pairs::why_unstated(&record, 0x28040, "DB_Z_INFO"), reason::NO_TARGETS);
    assert_eq!(pairs::why_unstated(&record, 0x28b78, "PA_SU_POLY_OFFSET_DB_FMT_CNTL"), reason::NO_TARGETS);
}

// ------------------------------------------------------------------------------------------------------------------------ depth

fn depth_block(first_value: u32) -> [u64; 17] {
    let run = registry(id::DEPTH_NULL);
    std::array::from_fn(|i| {
        let value = if i == 0 { first_value } else { 0x2000 + i as u32 };
        (u64::from(value) << 32) | u64::from(run[i].0)
    })
}

fn depth_state(first_value: u32) -> State {
    let mut targets = Targets::default();
    targets.depth = Owner { address: 0x9000, ..Owner::default() };
    targets.note_blocks(|_| None, |address| {
        assert_eq!(address, 0x9000 + 0x1dc, "the depth block is at owner+0x1dc");
        Some(depth_block(first_value))
    });
    let mut state = State::default();
    state.set_targets(targets);
    state
}

/// The depth owner's 17 pairs go out at the registers their own low dwords name, and the format control follows the owner's format code.
#[test]
fn pairs_depth_owner_block_and_format_control() {
    // Format code 1 (the block's first value & 3): PA_SU_POLY_OFFSET_DB_FMT_CNTL = (0x1e9 & 0xfffffe06) | 0xf0.
    let pairs = pairs_of(depth_state(0x4001));
    let run = registry(id::DEPTH_NULL);
    assert_eq!(value_at(&pairs, ctx(run[0].0)), Some(0x4001), "DB_Z_INFO is the block's own word");
    for i in 1..17 {
        assert_eq!(value_at(&pairs, ctx(run[i].0)), Some(0x2000 + i as u32), "block pair {i}");
    }
    assert_eq!(value_at(&pairs, 0x28b78), Some(0xf0));
    // Format code 3.
    assert_eq!(value_at(&pairs_of(depth_state(0x4003)), 0x28b78), Some(0x1e9));
    // Codes 0 and 2: the title ORs an uninitialised stack dword in. Only the stream states it.
    for code in [0, 2] {
        let state = depth_state(0x4000 | code);
        assert_eq!(value_at(&pairs_of(state), 0x28b78), None, "code {code}");
        assert_eq!(pairs::why_unstated(&record_of(state), 0x28b78, "PA_SU_POLY_OFFSET_DB_FMT_CNTL"), reason::STACK_GARBAGE);
    }
    assert_eq!(pairs::depth_format_control(1), Some(0xf0));
    assert_eq!(pairs::depth_format_control(3), Some(0x1e9));
    assert_eq!((pairs::depth_format_control(0), pairs::depth_format_control(2)), (None, None));
}

/// No depth owner: the null template's 17 pairs. A depth owner whose block could not be read states nothing.
#[test]
fn pairs_depth_without_an_owner_sends_the_null_template_and_an_unread_block_sends_nothing() {
    let mut state = State::default();
    state.set_targets(Targets::default());
    let pairs = pairs_of(state);
    let run = registry(id::DEPTH_NULL);
    assert_eq!(run.len(), 17);
    for &(index, value) in run {
        assert_eq!(value_at(&pairs, ctx(index)), Some(value));
    }
    assert_eq!(value_at(&pairs, 0x28040), Some(0x8000_0180), "DB_Z_INFO of the null template");
    assert_eq!(pairs::why_unstated(&record_of(state), 0x28b78, "PA_SU_POLY_OFFSET_DB_FMT_CNTL"), reason::NO_DEPTH_OWNER);

    let mut targets = Targets::default();
    targets.depth = Owner { address: 0x9000, ..Owner::default() };
    targets.note_blocks(|_| None, |_| None);
    assert!(matches!(targets.depth_slot(), DepthSlot::Unread));
    let mut state = State::default();
    state.set_targets(targets);
    assert_eq!(value_at(&pairs_of(state), 0x28040), None);
    assert_eq!(pairs::why_unstated(&record_of(state), 0x28040, "DB_Z_INFO"), reason::OWNER_UNREAD);
}

// ------------------------------------------------------------------------------------------------------------ blend and depth control

fn control(value: u32) -> u64 {
    (u64::from(value) << 32) | 0x1e0
}

/// Each requested slot's control word is its qword's high dword, at CB_BLEND0_CONTROL + slot; a slot never requested is not stated; the target
/// mask is the request's mask dword.
#[test]
fn pairs_blend_controls_and_target_mask() {
    let mut state = State::default();
    state.set_blend_five([control(0x11), control(0x22), control(0x33), control(0x44), control(0x55)], 0xf0f);
    let pairs = pairs_of(state);
    for slot in 0..5u32 {
        assert_eq!(value_at(&pairs, 0x28780 + 4 * slot), Some(0x11 * (slot + 1)), "slot {slot}");
    }
    for slot in 5..8u32 {
        assert_eq!(value_at(&pairs, 0x28780 + 4 * slot), None, "slot {slot} was never requested");
    }
    assert_eq!(value_at(&pairs, 0x28238), Some(0xf0f), "CB_TARGET_MASK");
    assert_eq!(pairs::why_unstated(&record_of(state), 0x28794, "CB_BLEND5_CONTROL"), reason::NO_BLEND_SLOT);
    // One control word to all eight slots.
    let mut state = State::default();
    state.set_blend_all(control(0x77), 0xff);
    let pairs = pairs_of(state);
    assert!((0..8u32).all(|slot| value_at(&pairs, 0x28780 + 4 * slot) == Some(0x77)));
}

/// The prepared mode word is a register pair as it is; the polygon offsets follow the title's own pairing (the back scale uses the first bias).
#[test]
fn pairs_raster_mode_word_and_polygon_offset() {
    let mut state = State::default();
    state.set_raster((0x1234u64 << 32) | 0x205, [bits(2.0), bits(3.0)]);
    let pairs = pairs_of(state);
    assert_eq!(value_at(&pairs, 0x28814), Some(0x1234), "PA_SU_SC_MODE_CNTL");
    assert_eq!(value_at(&pairs, 0x28b80), Some(bits(48.0)), "FRONT_SCALE = 16 * second bias");
    assert_eq!(value_at(&pairs, 0x28b84), Some(bits(2.0)), "FRONT_OFFSET = first bias");
    assert_eq!(value_at(&pairs, 0x28b88), Some(bits(32.0)), "BACK_SCALE = 16 * first bias");
    assert_eq!(value_at(&pairs, 0x28b8c), Some(bits(2.0)), "BACK_OFFSET = first bias");
    assert_eq!(pairs::why_unstated(&record_of(State::default()), 0x28814, "PA_SU_SC_MODE_CNTL"), reason::NO_RASTER);
}

fn depth_words() -> [u64; 4] {
    [(0x66u64 << 32) | 0x200, (0x77u64 << 32) | 0x10b, (0xAABB_CCDDu64 << 32) | 0x10c, (0xAABB_CCDDu64 << 32) | 0x10d]
}

/// Depth and stencil control are the preset's pairs as they are; the two reference and mask registers have their high dword rebuilt as
/// `(high & 0x00ffff00) + reference + 0x01000000`; a stencil override stated after the depth request replaces the reference, and a depth request
/// stated after the override replaces the override again.
#[test]
fn pairs_depth_control_and_the_stencil_references() {
    let mut state = State::default();
    state.set_depth(depth_words(), 0x7f);
    let pairs = pairs_of(state);
    assert_eq!(value_at(&pairs, 0x28800), Some(0x66), "DB_DEPTH_CONTROL");
    assert_eq!(value_at(&pairs, 0x2842c), Some(0x77), "DB_STENCIL_CONTROL");
    assert_eq!(value_at(&pairs, 0x28430), Some(0x01BB_CC7F), "DB_STENCILREFMASK");
    assert_eq!(value_at(&pairs, 0x28434), Some(0x01BB_CC7F), "DB_STENCILREFMASK_BF");
    state.set_stencil_override(0x33);
    let pairs = pairs_of(state);
    assert_eq!((value_at(&pairs, 0x28430), value_at(&pairs, 0x28434)), (Some(0x01BB_CC33), Some(0x01BB_CC33)));
    // The next depth request sends its own references: the override is gone.
    state.set_depth(depth_words(), 0x41);
    assert_eq!(state.view.stencil_override, None);
    assert_eq!(state.have & super::state::STENCIL_OVERRIDE, 0);
    assert_eq!(value_at(&pairs_of(state), 0x28430), Some(0x01BB_CC41));
    assert_eq!(pairs::why_unstated(&record_of(State::default()), 0x28800, "DB_DEPTH_CONTROL"), reason::NO_DEPTH);
}

// ---------------------------------------------------------------------------------------------------------------- index type and users

/// VGT_INDEX_TYPE is the register word the import wrote; a record the join gave none states none.
#[test]
fn pairs_index_type_is_the_word_the_import_wrote() {
    let mut record = record_of(State::default());
    assert_eq!(value_at(&pairs::record_pairs(&record), VGT_INDEX_TYPE), None);
    assert_eq!(pairs::why_unstated(&record, VGT_INDEX_TYPE, "VGT_INDEX_TYPE"), reason::NO_INDEX_TYPE);
    record.index_type = Some(0x4001);
    assert_eq!(value_at(&pairs::record_pairs(&record), VGT_INDEX_TYPE), Some(0x4001));
}

/// User data is only ever in the stream: both binders write SET_SH_REG packets, so the record has none and the reason says so.
#[test]
fn pairs_why_user_data_is_only_in_the_stream() {
    let record = record_of(State::default());
    assert_eq!(pairs::why_unstated(&record, 0xb030, "SPI_SHADER_USER_DATA_PS_0"), reason::USER_DATA);
    assert_eq!(pairs::why_unstated(&record, 0xb210, "COMPUTE_USER_DATA_0"), reason::USER_DATA);
    assert_eq!(pairs::why_unstated(&record, 0x28000, "SOMETHING_ELSE"), reason::NO_FIELD);
}

// ------------------------------------------------------------------------------------------------------------------------- hooks

fn local() -> Local {
    Local::new(Arc::new(ThreadRing::new()), 9)
}

fn bank(values: &[(usize, u64)]) -> [u64; 16] {
    let mut bank = [0u64; 16];
    for &(index, value) in values {
        bank[index] = value;
    }
    bank
}

/// The viewport setter and the alternate viewport read the builder's template where the builder reads it, each time.
#[test]
fn pairs_hook_the_viewport_setters_read_the_builders_template_each_time() {
    const RDI: usize = 7;
    const RSI: usize = 6;
    const RDX: usize = 2;
    const RCX: usize = 1;
    const R8: usize = 8;
    let mut local = local();
    let object: Vec<u64> = {
        let mut object = vec![0u64; 0x40];
        object[0] = 0xE9;
        object
    };
    let e = object.as_ptr() as u64;
    let rect = bank(&[(RDI, e), (RSI, 1), (RDX, 2), (RCX, 640), (R8, 360)]);

    // No title base and no test template: the rectangle is recorded, the flags stay unread.
    handle(&mut local, Hook::Viewport, Regs::new(rect.as_ptr()), 5);
    assert_eq!(local.state(e, 0xE9).viewport.flags, None);

    let mut template = vec![0u8; 16];
    template[4..8].copy_from_slice(&0x8000_1234u32.to_le_bytes());
    template[12..16].copy_from_slice(&0x0000_8000u32.to_le_bytes());
    let _at = ViewportTemplateAt::set(template.as_ptr() as u64);
    handle(&mut local, Hook::Viewport, Regs::new(rect.as_ptr()), 5);
    let state = *local.state(e, 0xE9);
    assert_eq!(state.viewport.flags, Some([0x8000_0000, 0x0000_8000]), "only the top bits are the template's");
    assert_eq!(state.viewport.rect, [1, 2, 640, 360], "the rectangle is what it was");
    // Read again each time.
    template[12..16].copy_from_slice(&0x8000_8000u32.to_le_bytes());
    handle(&mut local, Hook::Viewport, Regs::new(rect.as_ptr()), 5);
    assert_eq!(local.state(e, 0xE9).viewport.flags, Some([0x8000_0000, 0x8000_8000]));
}
