//! The header a keyed draw's headerless stage takes from the object the game's executable places for its code (`placed_header`).

use super::*;
use crate::gpu::native_pass::direct::store::fromsave::{PlacedObject, PlacedObjects};

const CODE: u64 = 0x8_0272_1b00;
const HASH: u64 = 0xba65_51e3_2f0d_7b49;

fn object(kind: u8, instance_slot: Option<u8>) -> PlacedObject {
    PlacedObject { at: 0x8_0300_0000, kind, code_hash: HASH, record: vec![7; 0x1e], instance_slot }
}

fn stages_with(entries: Vec<(u64, Result<PlacedObject, &'static str>)>) -> NativeStages {
    let mut stages: NativeStages = NativeStages::with_device(false, DeviceFacts::default());
    stages.set_placed_objects(Arc::new(PlacedObjects::of_entries(entries)));
    stages
}

#[test]
fn a_placed_object_of_the_same_code_gives_its_header_and_record() {
    let mut stages = stages_with(vec![(CODE, Ok(object(2, None)))]);
    assert_eq!(stages.placed_header(CODE, HASH, NGG_PROGRAM_LO, 2), Ok(Some((0x8_0300_0000, 2))));
    assert_eq!(stages.book.placed_record(0x8_0300_0000, NGG_PROGRAM_LO), Some(&[7u8; 0x1e][..]));
    // Only for the program register it was placed for.
    assert_eq!(stages.book.placed_record(0x8_0300_0000, PS_PROGRAM_LO), None);
}

#[test]
fn a_placed_record_is_kept_for_the_frame_and_replaced_when_it_differs() {
    let mut stages = stages_with(vec![(CODE, Ok(object(2, None)))]);
    stages.place_record(0x8_0300_0000, NGG_PROGRAM_LO, &[7; 0x1e]);
    stages.place_record(0x8_0300_0000, NGG_PROGRAM_LO, &[7; 0x1e]);
    assert_eq!(stages.book.placed_record(0x8_0300_0000, NGG_PROGRAM_LO), Some(&[7u8; 0x1e][..]));
    // Other bytes for the same object and register are the book's record from then on: no stale record is kept.
    stages.place_record(0x8_0300_0000, NGG_PROGRAM_LO, &[9; 0x1e]);
    assert_eq!(stages.book.placed_record(0x8_0300_0000, NGG_PROGRAM_LO), Some(&[9u8; 0x1e][..]));
    // Nothing is placed for another register or another object.
    assert_eq!(stages.book.placed_record(0x8_0300_0000, PS_PROGRAM_LO), None);
    assert_eq!(stages.book.placed_record(0x8_0300_1000, NGG_PROGRAM_LO), None);
}

#[test]
fn a_placement_that_does_not_hold_for_the_draw_is_named_and_places_nothing() {
    // Unplaced code keeps the stage headerless.
    let mut stages = stages_with(vec![(CODE, Ok(object(2, None)))]);
    assert_eq!(stages.placed_header(CODE + 0x100, HASH, NGG_PROGRAM_LO, 2), Ok(None));
    // Other code at the address, another stage kind, another start-instance form, or an unresolved placement: refused by name.
    assert_eq!(stages.placed_header(CODE, HASH ^ 1, NGG_PROGRAM_LO, 2), Err(refusal::SHADER_HEADER_PROGRAM_DIFFERS));
    assert_eq!(stages.placed_header(CODE, HASH, PS_PROGRAM_LO, 1), Err("store_miss"));
    let mut slotted = stages_with(vec![(CODE, Ok(object(2, Some(3))))]);
    assert_eq!(slotted.placed_header(CODE, HASH, NGG_PROGRAM_LO, 2), Err("instance_form_differs"));
    let mut unresolved = stages_with(vec![(CODE, Err("eboot_object_unresolved"))]);
    assert_eq!(unresolved.placed_header(CODE, HASH, NGG_PROGRAM_LO, 2), Err("eboot_object_unresolved"));
    for s in [&stages, &slotted, &unresolved] {
        assert_eq!(s.book.placed_record(0x8_0300_0000, NGG_PROGRAM_LO), None);
    }
}

#[test]
fn a_placed_vertex_object_gives_the_form_its_object_names_with_its_record() {
    // The base-instance form of the slot the object names: the form the whole-game set builds the stage in.
    let mut slotted = stages_with(vec![(CODE, Ok(object(2, Some(3))))]);
    assert_eq!(slotted.placed_vertex(CODE, HASH), Ok(Some(((0x8_0300_0000, 2), Some(3)))));
    assert_eq!(slotted.placed_record(0x8_0300_0000, NGG_PROGRAM_LO), Some(vec![7; 0x1e]));
    // An object that names no slot is the plain form, proven by the object.
    let mut plain = stages_with(vec![(CODE, Ok(object(2, None)))]);
    assert_eq!(plain.placed_vertex(CODE, HASH), Ok(Some(((0x8_0300_0000, 2), None))));
    assert_eq!(plain.placed_vertex(CODE + 0x100, HASH), Ok(None));
}

#[test]
fn a_placed_vertex_object_that_is_not_this_programs_form_is_refused_and_places_nothing() {
    let mut other_code = stages_with(vec![(CODE, Ok(object(2, Some(3))))]);
    assert_eq!(other_code.placed_vertex(CODE, HASH ^ 1), Err(refusal::SHADER_HEADER_PROGRAM_DIFFERS));
    let mut pixel = stages_with(vec![(CODE, Ok(object(1, None)))]);
    assert_eq!(pixel.placed_vertex(CODE, HASH), Err("store_miss"));
    // A domain draw has no base-instance form: a slot-naming object is another form.
    let mut domain = stages_with(vec![(CODE, Ok(object(2, Some(3))))]);
    domain.tess_domain = true;
    assert_eq!(domain.placed_vertex(CODE, HASH), Err("instance_form_differs"));
    let mut unresolved = stages_with(vec![(CODE, Err("eboot_object_unresolved"))]);
    assert_eq!(unresolved.placed_vertex(CODE, HASH), Err("eboot_object_unresolved"));
    for s in [&other_code, &pixel, &domain, &unresolved] {
        assert_eq!(s.placed_record(0x8_0300_0000, NGG_PROGRAM_LO), None);
    }
    // A domain draw of an object that names no slot keeps the plain form.
    let mut domain_plain = stages_with(vec![(CODE, Ok(object(2, None)))]);
    domain_plain.tess_domain = true;
    assert_eq!(domain_plain.placed_vertex(CODE, HASH), Ok(Some(((0x8_0300_0000, 2), None))));
}
