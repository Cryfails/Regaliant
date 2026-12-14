//! Unit tests of the draw layer's front end. None needs the title image, a device or a running game: the handlers
//! are driven with a made-up register bank over host memory shaped like the title's own objects.
//!
//! Filter: `drawlayer` (every test name starts with it).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use ash::vk;

use super::handlers::{handle, owner_of, stage_of, Local, Regs, HEADER_BYTES};
use super::rings::{self, DescriptorCopy, ThreadRing, COPY_CAP, DRAW_CAP, LOADER};
use super::sites::{Group, Hook, Refused, FIRST_PART, GROUPS, SITES};
use super::state::{
    field_names, CopyEvent, DrawKind, DrawRecord, Owner, ShaderRef, State, Targets, BINDINGS, BLEND, DEPTH, INDEX, RASTER,
    SET_BYTES, SHADER, TARGETS, VIEWPORT,
};
use crate::titlefix::fnv1a;

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R14: usize = 14;

fn hex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

fn local() -> Local {
    Local::new(Arc::new(ThreadRing::new()), 7)
}

/// An encoder object as the title lays it out as far as the hooks read it: `[E]` the command buffer.
fn encoder(command_buffer: u64) -> Vec<u64> {
    let mut object = vec![0u64; 0x40];
    object[0] = command_buffer;
    object
}

fn bank() -> [u64; 16] {
    [0u64; 16]
}

fn hit(local: &mut Local, hook: Hook, regs: &[u64; 16]) -> Option<u32> {
    handle(local, hook, Regs::new(regs.as_ptr()), 3)
}

fn drained(local: &Local) -> Vec<DrawRecord> {
    let (mut draws, mut copies) = (Vec::new(), Vec::new());
    local.ring().take(&mut draws, &mut copies);
    draws
}

// ---------------------------------------------------------------- the site table

#[test]
fn drawlayer_site_table_is_in_hook_order_and_spans_never_overlap() {
    for (index, site) in SITES.iter().enumerate() {
        if index < FIRST_PART {
            // The first part's hooks are numbered by their position; the second part's share hooks across sites, and the
            // trampoline hands the handler the site's index.
            assert_eq!(site.hook as usize, index, "{:#x}", site.rva);
        }
        assert_eq!(Hook::from_index(index as u32), Some(site.hook));
        assert!(site.len >= 5, "a hook span is at least a jump: {:#x}", site.rva);
        // A hook's context window holds its own span.
        let (context, len, _) = site.context;
        assert!(context <= site.rva && site.rva + site.len as u64 <= context + len as u64, "{:#x}", site.rva);
    }
    assert_eq!(Hook::from_index(SITES.len() as u32), None);
    for (i, a) in SITES.iter().enumerate() {
        for b in &SITES[i + 1..] {
            assert!(
                a.rva + a.len as u64 <= b.rva || b.rva + b.len as u64 <= a.rva,
                "{:#x} overlaps {:#x}", a.rva, b.rva
            );
        }
    }
}

#[test]
fn drawlayer_span_fingerprints_match_the_documented_bytes() {
    let spans = [
        (0x914510, "554889e54157"), (0x914360, "554889e54157"), (0x914430, "554889e54157"),
        (0x914200, "554889e54157"), (0x914280, "554889e54156"), (0x912080, "554889e54157"),
        (0x911e70, "554889e54157"), (0x9113a0, "554889e54157"), (0x9116d0, "554889e54157"),
        (0x911900, "554889e54157"), (0x911ab0, "554889e54157"), (0x9142c0, "554889e54157"),
        (0x912e60, "554889e54157"), (0xa82534, "c5fc1087bc000000"), (0x905654, "4889412048895128"),
        (0xac1383, "4c8920807d9801"), (0x8b15d3, "5b415c415e"), (0x8aa45f, "48c7462000000000"),
    ];
    assert_eq!(spans.len(), FIRST_PART);
    for (site, (rva, bytes)) in SITES.iter().zip(spans) {
        let bytes = hex(bytes);
        assert_eq!((site.rva, site.len, site.hash), (rva, bytes.len(), fnv1a(&bytes)));
    }
}

#[test]
fn drawlayer_context_fingerprints_of_the_inner_sites_match_the_documented_bytes() {
    let contexts = [
        (Hook::TextureDescriptor, "488b3c32c5fc1087bc000000c5fc1104b04883c6084839f175e6"),
        (Hook::Sampler, "e807cfffff4883c420488b8b780500004889412048895128"),
        (Hook::MeshFactory, "488b85e0feffff4c8920807d9801"),
        (Hook::MeshReady, "0faef831c0488743605b415c415e415f5dc3"),
        (Hook::MeshFree, "554889e5415741564154534c8b762048c74620000000004d85f6"),
    ];
    for (hook, bytes) in contexts {
        let bytes = hex(bytes);
        let site = hook.site();
        assert_eq!((site.context.1, site.context.2), (bytes.len(), fnv1a(&bytes)), "{hook:?}");
    }
}

// ---------------------------------------------------------------- the plan and the install specs

/// Hashes of a title image that holds exactly the documented bytes.
fn documented() -> HashMap<(u64, usize), u64> {
    let mut map = HashMap::new();
    for site in SITES.iter() {
        map.insert((site.rva, site.len), site.hash);
        map.insert((site.context.0, site.context.1), site.context.2);
    }
    map
}

#[test]
fn drawlayer_plan_admits_the_documented_image_and_names_every_change() {
    let image = documented();
    let read = |rva: u64, len: usize| image.get(&(rva, len)).copied();
    let plan = super::plan_with(&read, &[]);
    for group in GROUPS {
        assert_eq!(plan.refused(group), None, "{group:?}");
    }

    // Changed displaced bytes: that group only, by name and address.
    let mut changed = documented();
    changed.insert((0xa82534, 8), 0);
    let read = |rva: u64, len: usize| changed.get(&(rva, len)).copied();
    let plan = super::plan_with(&read, &[]);
    assert_eq!(plan.refused(Group::Material), Some(&Refused::SpanChanged(0xa82534)));
    assert_eq!(plan.refused(Group::Encoder), None);
    assert_eq!(plan.refused(Group::Loader), None);

    // Changed surrounding code.
    let mut changed = documented();
    changed.insert((0x914200, 125), 1);
    let read = |rva: u64, len: usize| changed.get(&(rva, len)).copied();
    let plan = super::plan_with(&read, &[]);
    assert_eq!(plan.refused(Group::Encoder), Some(&Refused::ContextChanged(0x914200)));
    assert_eq!(plan.refused(Group::Loader), None);

    // An image too short to hold a site reads nothing.
    let nothing = |_: u64, _: usize| None;
    let plan = super::plan_with(&nothing, &[]);
    assert!(matches!(plan.refused(Group::Loader), Some(Refused::SpanChanged(_))));
}

#[test]
fn drawlayer_plan_refuses_a_span_another_hook_owns() {
    let image = documented();
    let read = |rva: u64, len: usize| image.get(&(rva, len)).copied();
    // A hook of the port over the first bytes of the viewport setter.
    let plan = super::plan_with(&read, &[(0x911e72, 4)]);
    assert_eq!(plan.refused(Group::Encoder), Some(&Refused::Reserved(0x911e70)));
    assert_eq!(plan.refused(Group::Material), None);
    // A span that only touches the edge is not an overlap.
    let plan = super::plan_with(&read, &[(0x911e76, 4)]);
    assert_eq!(plan.refused(Group::Encoder), None);
}

#[test]
fn drawlayer_install_specs_carry_the_hook_number_the_span_and_the_gate() {
    let specs = super::hook_specs(Group::Encoder);
    assert_eq!(specs.len(), 13);
    for spec in &specs {
        let site = SITES.iter().find(|site| site.rva == spec.rva).unwrap();
        assert_eq!((spec.len, spec.arg), (site.len, site.hook as u32));
        assert_eq!(spec.gate, Some((super::handlers::gate_address(), 1)));
        assert!(spec.timing.is_none());
    }
    assert_eq!(super::hook_specs(Group::Material).len(), 2);
    assert_eq!(super::hook_specs(Group::Loader).len(), 3);
}

// ---------------------------------------------------------------- state

#[test]
fn drawlayer_viewport_keeps_the_rect_and_its_low_fifteen_bits() {
    let mut state = State::default();
    state.set_viewport(0, 0, 1920, 1080);
    assert_eq!(state.viewport.rect, [0, 0, 1920, 1080]);
    assert_eq!(state.viewport.scissor, [0, 0, 1920, 1080]);
    state.set_viewport(-1, 0, 0x8001, 0x1_0000 + 5);
    assert_eq!(state.viewport.scissor, [0x7fff, 0, 1, 5]);
    assert_eq!(state.have, VIEWPORT);
}

#[test]
fn drawlayer_blend_all_covers_every_slot_and_five_covers_the_first_five() {
    let mut state = State::default();
    state.set_blend_all(0xAB, 0xF);
    assert_eq!((state.blend.controls, state.blend.seen, state.blend.write_mask), ([0xAB; 8], 0xff, 0xF));
    state.set_blend_five([1, 2, 3, 4, 5], 0x3);
    assert_eq!(state.blend.controls, [1, 2, 3, 4, 5, 0xAB, 0xAB, 0xAB]);
    assert_eq!(state.blend.write_mask, 0x3);

    let mut state = State::default();
    state.set_blend_five([9, 8, 7, 6, 5], 0xFF);
    assert_eq!((state.blend.seen, state.blend.controls[5]), (0x1f, 0));
    assert!(state.blend.mask_seen);
    assert_eq!(state.have, BLEND);
}

#[test]
fn drawlayer_index_request_splits_base_width_and_count() {
    let mut state = State::default();
    state.set_index(0x1000, 0x0004_0003, 77);
    assert_eq!((state.index.base, state.index.count, state.index.width), (0x3_0000_1000, 77, 4));
    state.set_index(0x1000, 0x0008_0003, 5);
    assert_eq!(state.index.width, 2);
    // Bits outside the 16-bit base field and the masked width field are ignored.
    state.set_index(0, 0xc004_ffff, 1);
    assert_eq!((state.index.base, state.index.width), (0xffff_0000_0000, 4));
    state.set_index(0, 0x0005_0000, 1);
    assert_eq!(state.index.width, 2);
    assert_eq!(state.have, INDEX);
}

#[test]
fn drawlayer_vertex_only_binding_leaves_the_pixel_stage_unbound() {
    let mut state = State::default();
    let stage = |wrapper| ShaderRef { wrapper, header: wrapper + 1, read: true, ..ShaderRef::default() };
    state.set_shader_pair(stage(0x10), stage(0x20));
    assert_eq!(state.wrappers(), Some((0x10, 0x20)));
    state.set_vertex_only(stage(0x30));
    assert_eq!(state.wrappers(), Some((0x30, 0)));
    assert_eq!(state.pixel, ShaderRef::default());
    assert_eq!(State::default().wrappers(), None);
}

#[test]
fn drawlayer_copy_events_keep_the_newest_four() {
    let mut state = State::default();
    assert!(state.recent_copies().is_empty());
    for n in 1..=6u64 {
        state.note_copy(CopyEvent { destination: n, source: n * 10, window: 0, dwords: n as u32 });
    }
    let seen: Vec<u64> = state.recent_copies().iter().map(|copy| copy.destination).collect();
    assert_eq!(seen, [6, 5, 4, 3]);
    assert_eq!(state.have, BINDINGS);
}

#[test]
fn drawlayer_header_and_owner_decoders_keep_what_they_read_and_name_what_they_did_not() {
    let mut header = [0u8; HEADER_BYTES];
    header[0..4].copy_from_slice(&0x3433_3231u32.to_le_bytes());
    header[4..8].copy_from_slice(&0x18u32.to_le_bytes());
    header[0x10..0x18].copy_from_slice(&0x1234_5000u64.to_le_bytes());
    header[0x44..0x48].copy_from_slice(&0x300u32.to_le_bytes());
    header[0x5a] = 2;
    let stage = stage_of(0x50, Some(0x9000), Some(&header));
    assert_eq!(
        stage,
        ShaderRef { wrapper: 0x50, header: 0x9000, entry: 0x1234_5000, size: 0x300, stage: 2, read: true, valid: true }
    );
    // Another magic is read but not valid.
    header[0] = 0;
    assert!(!stage_of(0x50, Some(0x9000), Some(&header)).valid);
    // A wrapper that holds no header is a read stage with no header (unbound), not an unread one.
    let unbound = stage_of(0x50, Some(0), None);
    assert_eq!((unbound.read, unbound.header, unbound.valid), (true, 0, false));
    // A wrapper or header that could not be read keeps only the wrapper.
    assert_eq!(stage_of(0x50, None, None), ShaderRef { wrapper: 0x50, ..ShaderRef::default() });
    let unread = stage_of(0x50, Some(0x9000), None);
    assert_eq!((unread.read, unread.valid, unread.entry), (true, false, 0));

    let owner = owner_of(0x70, Some([1, 2, 3, 4, 5]), Some([0x80, 0x07, 0, 0, 0x38, 0x04, 0, 0]));
    assert_eq!((owner.info, owner.width, owner.height), ([1, 2, 3, 4, 5], 1920, 1080));
    assert!(owner.info_read && owner.extent_read);
    let bare = owner_of(0x70, None, None);
    assert!(!bare.info_read && !bare.extent_read);
}

#[test]
fn drawlayer_targets_decode_reads_each_nonnull_owner_once_and_the_flag_word() {
    let mut set = [0u8; SET_BYTES];
    set[0..8].copy_from_slice(&0x1000u64.to_le_bytes());
    set[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    set[0x40..0x48].copy_from_slice(&0x3000u64.to_le_bytes());
    set[0x48..0x4c].copy_from_slice(&1u32.to_le_bytes());
    let mut asked = Vec::new();
    let targets = Targets::decode(&set, |address| {
        asked.push(address);
        owner_of(address, Some([0; 5]), None)
    });
    assert_eq!(asked, [0x1000, 0x2000, 0x3000]);
    assert_eq!(targets.colors[0].address, 0x1000);
    assert_eq!(targets.colors[1], Owner::default());
    assert_eq!(targets.colors[2].address, 0x2000);
    assert_eq!((targets.depth.address, targets.flags), (0x3000, 1));
}

// ---------------------------------------------------------------- draws and the records

#[test]
fn drawlayer_field_names_and_required_sets_by_draw_kind() {
    assert_eq!(field_names(0), "none");
    assert_eq!(field_names(SHADER | INDEX), "shader,index");
    assert_eq!(field_names(TARGETS | BINDINGS), "targets,bindings");
    let auto = DrawKind::Auto.required();
    assert_eq!(auto, SHADER | TARGETS | VIEWPORT | BLEND | RASTER | DEPTH);
    assert_eq!(DrawKind::IndexOffset.required(), auto | INDEX);
    assert_eq!(DrawKind::IndexOffsetInstanced.required(), auto | INDEX);
    assert_eq!(auto & BINDINGS, 0, "copies are informational, never required");
}

#[test]
fn drawlayer_a_draw_records_its_arguments_and_names_the_state_no_request_set() {
    let mut local = local();
    let object = encoder(0xCB00);
    let e = object.as_ptr() as u64;

    let mut regs = bank();
    regs[RDI] = e;
    // The upper halves of the argument registers are garbage: the title passes 32-bit values.
    regs[RSI] = 0xdead_0000_0000_0000 | 4;
    regs[RDX] = 0xdead_0000_0000_0000 | 3;
    assert_eq!(hit(&mut local, Hook::DrawAuto, &regs), Some(DrawKind::Auto.required()));

    let mut viewport = bank();
    viewport[RDI] = e;
    (viewport[RSI], viewport[RDX], viewport[RCX], viewport[R8]) = (0, 0, 1920, 1080);
    assert_eq!(hit(&mut local, Hook::Viewport, &viewport), None);
    assert_eq!(hit(&mut local, Hook::DrawAuto, &regs), Some(DrawKind::Auto.required() & !VIEWPORT));

    let records = drained(&local);
    assert_eq!(records.len(), 2);
    let record = &records[1];
    assert_eq!(
        (record.kind, record.encoder, record.command_buffer, record.primitive, record.first_index, record.count, record.instances),
        (DrawKind::Auto, e, 0xCB00, 4, 0, 3, 1)
    );
    assert_eq!(record.flip, 3);
    assert_eq!(record.thread, 7);
    assert_eq!(record.state.viewport.rect, [0, 0, 1920, 1080]);
    assert!(!record.complete());
    assert!(records[0].order < records[1].order);
}

#[test]
fn drawlayer_indexed_draws_take_offset_count_and_instances_from_the_right_registers() {
    let mut local = local();
    let object = encoder(1);
    let mut regs = bank();
    regs[RDI] = object.as_ptr() as u64;
    (regs[RSI], regs[RDX], regs[RCX], regs[R8]) = (4, 100, 36, 5);
    assert!(hit(&mut local, Hook::DrawIndex, &regs).is_some());
    assert!(hit(&mut local, Hook::DrawIndexInstanced, &regs).is_some());
    let records = drained(&local);
    assert_eq!(
        (records[0].kind, records[0].first_index, records[0].count, records[0].instances),
        (DrawKind::IndexOffset, 100, 36, 1)
    );
    assert_eq!(
        (records[1].kind, records[1].first_index, records[1].count, records[1].instances),
        (DrawKind::IndexOffsetInstanced, 100, 36, 5)
    );
    assert_eq!(records[0].missing & INDEX, INDEX);
}

#[test]
fn drawlayer_every_setter_lands_in_its_encoders_state_and_a_draw_copies_it() {
    let mut local = local();
    let object = encoder(0xCB);
    let e = object.as_ptr() as u64;
    let base = |hook: Hook, local: &mut Local, regs: &mut [u64; 16]| {
        regs[RDI] = e;
        assert_eq!(handle(local, hook, Regs::new(regs.as_ptr()), 1), None, "{hook:?}");
    };

    let mut regs = bank();
    (regs[RSI], regs[RDX], regs[RCX], regs[R8]) = (10, 20, 1930, 1100);
    base(Hook::Viewport, &mut local, &mut regs);

    let blend = [0x11u64, 0x0f];
    let mut regs = bank();
    regs[RSI] = blend.as_ptr() as u64;
    base(Hook::BlendAll, &mut local, &mut regs);

    let five = [1u64, 2, 3, 4, 5, 0x77];
    let mut regs = bank();
    regs[RSI] = five.as_ptr() as u64;
    base(Hook::BlendFive, &mut local, &mut regs);

    let raster = [0xAAu64, (0x3f80_0000u64 << 32) | 0x4000_0000];
    let mut regs = bank();
    regs[RSI] = raster.as_ptr() as u64;
    base(Hook::Raster, &mut local, &mut regs);

    let depth = [1u64, 2, 3, 4];
    let mut regs = bank();
    regs[RSI] = depth.as_ptr() as u64;
    regs[RDX] = 0xffff_ff80;
    base(Hook::Depth, &mut local, &mut regs);

    let index = [0x2000u32, 0x0004_0001, 99];
    let mut regs = bank();
    regs[RSI] = index.as_ptr() as u64;
    base(Hook::Index, &mut local, &mut regs);

    let mut regs = bank();
    (regs[RSI], regs[RDX], regs[RCX], regs[R8]) = (0xD0, 0x40, 0x50, 12);
    base(Hook::Copy, &mut local, &mut regs);

    let mut regs = bank();
    regs[RDI] = e;
    (regs[RSI], regs[RDX], regs[RCX]) = (4, 7, 6);
    let missing = handle(&mut local, Hook::DrawIndex, Regs::new(regs.as_ptr()), 9).unwrap();
    assert_eq!(missing, SHADER | TARGETS);

    let record = drained(&local).pop().unwrap();
    let state = record.state;
    assert_eq!(state.viewport.rect, [10, 20, 1930, 1100]);
    assert_eq!(state.blend.controls, [1, 2, 3, 4, 5, 0x11, 0x11, 0x11]);
    assert_eq!(state.blend.write_mask, 0x77u32);
    assert_eq!((state.raster.word, state.raster.bias), (0xAA, [0x4000_0000, 0x3f80_0000]));
    assert_eq!((state.depth.words, state.depth.reference), ([1, 2, 3, 4], 0x80));
    assert_eq!((state.index.base, state.index.high, state.index.count, state.index.width), (0x1_0000_2000, 0x0004_0001, 99, 4));
    assert_eq!(state.recent_copies(), [CopyEvent { destination: 0xD0, source: 0x50, window: 0x40, dwords: 12 }]);
    assert_eq!(record.flip, 9);
    assert_eq!(record.missing, SHADER | TARGETS);
    assert!(state.have & (VIEWPORT | BLEND | RASTER | DEPTH | INDEX | BINDINGS) == VIEWPORT | BLEND | RASTER | DEPTH | INDEX | BINDINGS);
}

#[test]
fn drawlayer_a_shader_request_the_encoder_already_holds_is_not_read_again() {
    let mut local = local();
    let object = encoder(0xCB);
    let e = object.as_ptr() as u64;
    let stage = |wrapper| ShaderRef { wrapper, header: 0x99, entry: 0x1000, read: true, valid: true, ..ShaderRef::default() };
    local.state(e, 0xCB).set_shader_pair(stage(0x5000), stage(0x6000));
    let mut regs = bank();
    (regs[RDI], regs[RSI], regs[RDX]) = (e, 0x5000, 0x6000);
    // The same wrappers with the title's force byte and dirty bit clear: nothing to read, the state stays as it was.
    assert_eq!(hit(&mut local, Hook::ShaderPair, &regs), None);
    assert_eq!(local.state(e, 0xCB).vertex.entry, 0x1000);
}

#[test]
fn drawlayer_an_encoders_state_starts_afresh_with_a_new_command_buffer_and_the_oldest_encoder_goes_first() {
    let mut local = local();
    local.state(0x10, 1).set_viewport(0, 0, 1, 1);
    assert_eq!(local.state(0x10, 1).have, VIEWPORT);
    assert_eq!(local.state(0x10, 2).have, 0, "a new command buffer on the same encoder");
    assert_eq!(local.state(0x10, 2).viewport, Default::default());

    // Nine encoders on a table of eight: the least recently used one is replaced, the others keep their state.
    for key in 1..=8u64 {
        local.state(key * 0x100, 1).set_viewport(key as i32, 0, 0, 0);
    }
    local.state(0x100, 1);
    local.state(0x900, 1);
    assert_eq!(local.state(0x100, 1).viewport.rect[0], 1, "kept: used last");
    assert_eq!(local.state(0x300, 1).viewport.rect[0], 3);
    assert_eq!(local.state(0x200, 1).have, 0, "replaced: the oldest");
}

#[test]
fn drawlayer_a_zero_encoder_is_ignored_and_the_topology_goes_through_the_existing_table() {
    let mut local = local();
    let regs = bank();
    assert_eq!(hit(&mut local, Hook::DrawAuto, &regs), None);
    assert!(drained(&local).is_empty());

    let state = State::default();
    let record = |primitive| DrawRecord::new(0, 0, 0, DrawKind::Auto, 1, 2, primitive, 0, 3, 1, &state);
    assert_eq!(record(4).topology(), Ok(vk::PrimitiveTopology::TRIANGLE_LIST));
    assert_eq!(record(6).topology(), Ok(vk::PrimitiveTopology::TRIANGLE_STRIP));
    // The rectangle list has no Vulkan topology: the table names it, the layer still records the draw.
    assert!(record(7).topology().is_err());
    assert_eq!(record(7).primitive, 7);
}

// ---------------------------------------------------------------- the rings

fn record_with_order(order: u64) -> DrawRecord {
    DrawRecord::new(order, 1, 1, DrawKind::Auto, 1, 1, 4, 0, 3, 1, &State::default())
}

#[test]
fn drawlayer_a_full_ring_drops_its_oldest_record_and_counts_it() {
    let ring = ThreadRing::new();
    for order in 0..DRAW_CAP as u64 {
        assert!(!ring.push_draw(record_with_order(order)));
    }
    assert!(ring.push_draw(record_with_order(DRAW_CAP as u64)));
    assert_eq!(ring.dropped(), (1, 0));
    assert_eq!(ring.held().0, DRAW_CAP);
    let (mut draws, mut copies) = (Vec::new(), Vec::new());
    ring.take(&mut draws, &mut copies);
    assert_eq!((draws.first().unwrap().order, draws.last().unwrap().order), (1, DRAW_CAP as u64));
    assert_eq!(ring.held(), (0, 0));

    for n in 0..=COPY_CAP as u64 {
        ring.push_copy(DescriptorCopy { destination: n, ..DescriptorCopy::default() });
    }
    assert_eq!(ring.dropped().1, 1);
}

#[test]
fn drawlayer_drain_collects_every_registered_ring_oldest_draw_first() {
    let a = rings::register();
    let b = rings::register();
    for order in [50_000_005, 50_000_009] {
        a.push_draw(record_with_order(order));
    }
    b.push_draw(record_with_order(50_000_003));
    let mut out = Vec::new();
    let added = rings::drain_draws(&mut out);
    let ours: Vec<u64> = out.iter().map(|record| record.order).filter(|&order| order >= 50_000_000).collect();
    assert_eq!(ours, [50_000_003, 50_000_005, 50_000_009]);
    assert!(added >= 3);
    // Taken means gone.
    let mut again = Vec::new();
    rings::drain_draws(&mut again);
    assert!(again.iter().all(|record| record.order < 50_000_000));
}

#[test]
fn drawlayer_the_flip_line_names_missing_fields_and_reads_none_when_complete() {
    assert_eq!(
        rings::line_text(12, 9, SHADER | INDEX, 440, 0),
        "NFRAME LIVE drawlayer draws=12 complete=9 missing=shader,index flip=440 dropped=0"
    );
    assert_eq!(
        rings::line_text(3, 3, 0, 441, 2),
        "NFRAME LIVE drawlayer draws=3 complete=3 missing=none flip=441 dropped=2"
    );
}

// ---------------------------------------------------------------- the material and loader hooks

#[test]
fn drawlayer_loader_hooks_count_and_the_descriptor_copy_reads_32_bytes_at_texture_plus_0xbc() {
    let mut local = local();
    let before = |counter: &std::sync::atomic::AtomicU64| counter.load(Relaxed);
    let (factory, ready, not_ready, freed, payloads, copies, samplers) = (
        before(&LOADER.factory), before(&LOADER.ready), before(&LOADER.not_ready), before(&LOADER.freed),
        before(&LOADER.freed_with_payload), before(&LOADER.descriptor_copies), before(&LOADER.samplers),
    );

    let regs = bank();
    assert_eq!(hit(&mut local, Hook::MeshFactory, &regs), None);

    // A wrapper whose state byte is 0x0b and whose payload is set is ready, anything else is not.
    let mut wrapper = vec![0u8; 0x80];
    wrapper[0x6c] = 0x0b;
    wrapper[0x20..0x28].copy_from_slice(&0x1234u64.to_le_bytes());
    let mut regs = bank();
    regs[RBX] = wrapper.as_ptr() as u64;
    hit(&mut local, Hook::MeshReady, &regs);
    wrapper[0x20..0x28].copy_from_slice(&0u64.to_le_bytes());
    let mut regs = bank();
    regs[RBX] = wrapper.as_ptr() as u64;
    hit(&mut local, Hook::MeshReady, &regs);
    wrapper[0x20..0x28].copy_from_slice(&0x1234u64.to_le_bytes());
    wrapper[0x6c] = 0x0a;
    let mut regs = bank();
    regs[RBX] = wrapper.as_ptr() as u64;
    hit(&mut local, Hook::MeshReady, &regs);

    let mut regs = bank();
    regs[R14] = 0x77;
    hit(&mut local, Hook::MeshFree, &regs);
    regs[R14] = 0;
    hit(&mut local, Hook::MeshFree, &regs);

    let mut texture = vec![0u8; 0x100];
    for (i, byte) in texture[0xbc..0xdc].iter_mut().enumerate() {
        *byte = i as u8;
    }
    let mut regs = bank();
    (regs[RDI], regs[RAX], regs[RSI]) = (texture.as_ptr() as u64, 0x5000, 8);
    hit(&mut local, Hook::TextureDescriptor, &regs);

    let mut regs = bank();
    (regs[RCX], regs[RAX], regs[RDX]) = (0x4000, 0x11, 0x22);
    hit(&mut local, Hook::Sampler, &regs);

    let after = |counter: &std::sync::atomic::AtomicU64, was: u64| counter.load(Relaxed) - was;
    assert_eq!(after(&LOADER.factory, factory), 1);
    assert_eq!((after(&LOADER.ready, ready), after(&LOADER.not_ready, not_ready)), (1, 2));
    assert_eq!((after(&LOADER.freed, freed), after(&LOADER.freed_with_payload, payloads)), (2, 1));
    assert_eq!(after(&LOADER.descriptor_copies, copies), 1);
    assert_eq!(after(&LOADER.samplers, samplers), 1);

    let (mut draws, mut descriptors) = (Vec::new(), Vec::new());
    local.ring().take(&mut draws, &mut descriptors);
    assert!(draws.is_empty());
    let copy = descriptors.pop().unwrap();
    assert_eq!((copy.destination, copy.texture), (0x5000 + 8 * 4, texture.as_ptr() as u64));
    assert_eq!(copy.words[0], u32::from_le_bytes([0, 1, 2, 3]));
    assert_eq!(copy.words[7], u32::from_le_bytes([28, 29, 30, 31]));
    assert!(rings::samplers().iter().any(|s| s.table == 0x4000 && s.words == [0x11, 0x22]));
}
