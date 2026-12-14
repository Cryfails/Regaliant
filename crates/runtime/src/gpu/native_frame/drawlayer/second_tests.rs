//! Unit tests of the draw layer's second part (unit F2): the call site draws, the command buffer level setters, the state
//! setters, the constructors and the sampler stores. None needs the title image, a device or a running game: the handlers
//! are driven with a made-up register bank over host memory shaped like the title's own objects.
//!
//! Filter: `drawlayer` (every test name starts with it).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::handlers::{
    alternate_extent, clip_depth, color_slot_mask, handle, handle_index, template_flags_of, Local, Regs, TemplateAt,
    RECT_LIST,
};
use super::presets;
use super::rings::{self, ClearRecord, ThreadRing, CLEAR_CAP};
use super::second_data_tests::{CONTEXTS, SPANS};
use super::sites::{
    store_base_and_disp, Group, Hook, Refused, Replay, Site, FIRST_PART, GROUPS, NO_SITE, SITES, SITE_COUNT,
};
use super::state::{
    entry_rect, field_names, intersect, CbState, ClearEvent, DepthInputs, DrawKind, DrawRecord, RasterInputs,
    ScissorWriter, State, ALT_VIEWPORT, BOUNDS, CLEAR, CLIP, DEPTH_INPUTS, EMPTY_CLIP, INDEX, RASTER_INPUTS,
    SCISSOR_OVERRIDE, STENCIL_OVERRIDE, VIEWPORT, Z_ALTERNATE, Z_RECT,
};
use crate::titlefix::fnv1a;

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R9: usize = 9;
const R15: usize = 15;

fn hex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

fn fresh() -> Local {
    Local::new(Arc::new(ThreadRing::new()), 9)
}

fn bank_with(values: &[(usize, u64)]) -> [u64; 16] {
    let mut bank = [0u64; 16];
    for &(index, value) in values {
        bank[index] = value;
    }
    bank
}

/// An encoder object as the hooks read it: `[E]` the command buffer, room for the colour slots (`+0x20`) and the depth
/// owner (`+0xa0`).
fn encoder(command_buffer: u64) -> Vec<u64> {
    let mut object = vec![0u64; 0x40];
    object[0] = command_buffer;
    object
}

fn index_of(rva: u64) -> usize {
    SITES.iter().position(|site| site.rva == rva).unwrap_or_else(|| panic!("no site at {rva:#x}"))
}

fn run_at(local: &mut Local, rva: u64, regs: &[u64; 16], flip: u64) -> Option<u32> {
    handle_index(local, index_of(rva), Regs::new(regs.as_ptr()), flip)
}

fn run(local: &mut Local, rva: u64, regs: &[u64; 16]) -> Option<u32> {
    run_at(local, rva, regs, 5)
}

fn run_vectors(local: &mut Local, rva: u64, regs: &[u64; 16], vectors: &[[u8; 16]; 8]) -> Option<u32> {
    handle_index(local, index_of(rva), Regs::with_vectors(regs.as_ptr(), vectors.as_ptr()), 5)
}

fn lanes(values: [u32; 4]) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    for (i, value) in values.into_iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn drained(local: &Local) -> Vec<DrawRecord> {
    let (mut draws, mut copies) = (Vec::new(), Vec::new());
    local.ring().take(&mut draws, &mut copies);
    draws
}

fn state_of(local: &mut Local, encoder: u64, command_buffer: u64) -> State {
    *local.state(encoder, command_buffer)
}

fn regs_for(e: u64, request: &[u64]) -> [u64; 16] {
    bank_with(&[(RDI, e), (RSI, request.as_ptr() as u64)])
}

// ---------------------------------------------------------------- the site table

#[test]
fn drawlayer_second_sites_match_the_documented_bytes_and_every_window_holds_its_span() {
    assert_eq!(SITES.len() - FIRST_PART, SPANS.len());
    assert_eq!(SITES.len(), SITE_COUNT);
    for ((site, (rva, bytes)), (start, window)) in SITES[FIRST_PART..].iter().zip(SPANS).zip(CONTEXTS) {
        let (bytes, window) = (hex(bytes), hex(window));
        assert_eq!((site.rva, site.len, site.hash), (rva, bytes.len(), fnv1a(&bytes)), "{rva:#x}");
        assert_eq!((site.context.0, site.context.1, site.context.2), (start, window.len(), fnv1a(&window)), "{rva:#x}");
        let at = (rva - start) as usize;
        assert_eq!(&window[at..at + bytes.len()], &bytes[..], "{rva:#x}");
        assert!(site.len >= 5, "a hook span is at least a jump: {rva:#x}");
        if site.replay == Replay::CallSite {
            // A call site is one near call and nothing else.
            assert_eq!((site.len, bytes[0]), (5, 0xe8), "{rva:#x}");
        }
    }
}

#[test]
fn drawlayer_every_one_of_the_titles_sixteen_draw_sites_has_a_hook() {
    // The sixteen sites of the native pass's draw table (`draw_sites::SITES`): three are the encoder layer functions the
    // first part hooks (`+914360`, `+914430`, `+914510`, each holding its guard call), thirteen are call sites hooked here.
    let call_sites = [
        0x913c7d, 0xa2a20a, 0xa417c2, 0xa4230e, 0xa578d1, 0xa9b9de, 0xa9ccd1, 0xad8f11, 0xad9587, 0xadae38, 0xadaeb8,
        0x1d21659, 0x1d25029,
    ];
    for rva in call_sites {
        let site = &SITES[index_of(rva)];
        assert_eq!((site.group, site.replay), (Group::Draws, Replay::CallSite), "{rva:#x}");
    }
    let draw_hooks = [
        Hook::DrawIndirect, Hook::DrawIndexIndirect, Hook::DrawIndexIndirectMulti, Hook::DrawIndexOffsetCall,
        Hook::DrawToolkit, Hook::DrawRect,
    ];
    assert_eq!(SITES.iter().filter(|site| draw_hooks.contains(&site.hook)).count(), 13);
    for hook in [Hook::DrawAuto, Hook::DrawIndex, Hook::DrawIndexInstanced] {
        assert_eq!(hook.site().group, Group::Encoder);
    }
}

#[test]
fn drawlayer_the_other_setters_and_toolkit_entries_are_all_in_the_table() {
    let expected = [
        (0x1d21410, Hook::ToolkitEntry), (0x1d24b00, Hook::ToolkitEntry), (0x1d0b1c0, Hook::SetBaseArgs),
        (0xab61ff, Hook::SetIndexBase), (0xad8e6f, Hook::SetIndexBase), (0xab620d, Hook::SetIndexCount),
        (0xad8e7a, Hook::SetIndexCount), (0xab623f, Hook::SetIndexType), (0xad8ebb, Hook::SetIndexType),
        (0x1d2163d, Hook::SetInstances), (0x1d2500d, Hook::SetInstances), (0x912040, Hook::TargetBounds),
        (0x913f10, Hook::AlternateViewport), (0x992fdf, Hook::ScissorOverride), (0xddb750, Hook::ClipPush),
        (0xddb990, Hook::ClipPop), (0x9133f0, Hook::Clear), (0x902357, Hook::RasterCtor), (0x90245b, Hook::DepthCtor),
        (0xa579f0, Hook::StencilOverride), (0x9023b9, Hook::RasterCtorReturn),
    ];
    for (rva, hook) in expected {
        assert_eq!(SITES[index_of(rva)].hook, hook, "{rva:#x}");
    }
    // The clear and the raster constructor entry read vector lanes, nothing else does (the return hook reads `rax`, `rdx`).
    assert_eq!(SITES[index_of(0x9133f0)].xmm, 0b111);
    assert_eq!(SITES[index_of(0x902357)].xmm, 0b11);
    assert_eq!(SITES.iter().filter(|site| site.xmm != 0).count(), 2);
}

#[test]
fn drawlayer_the_sampler_stores_are_the_45_call_sites_and_cover_the_20_renderer_slots() {
    let stores: Vec<&Site> = SITES.iter().filter(|site| site.hook == Hook::Sampler).collect();
    assert_eq!(stores.len(), 45);
    let mut slots: Vec<u32> = SITES
        .iter()
        .filter(|site| site.hook == Hook::Sampler && matches!(site.group, Group::Material | Group::Samplers))
        .map(|site| store_base_and_disp(site).1)
        .collect();
    slots.sort_unstable();
    assert_eq!(slots, (0..20).map(|slot| slot * 0x10).collect::<Vec<u32>>());
    assert_eq!(SITES.iter().filter(|site| site.group == Group::Samplers).count(), 19);
    assert_eq!(SITES.iter().filter(|site| site.group == Group::Tables).count(), 25);
}

/// The base register and displacement of the first store of a span (`mov [base+disp], rax`).
fn decode_store(bytes: &[u8]) -> (usize, u32) {
    let rex = bytes[0];
    assert!(rex == 0x48 || rex == 0x49, "{bytes:02x?}");
    assert_eq!(bytes[1], 0x89, "{bytes:02x?}");
    let modrm = bytes[2];
    assert_eq!((modrm >> 3) & 7, 0, "the first store takes rax: {bytes:02x?}");
    let (mode, rm) = (modrm >> 6, modrm & 7);
    let mut at = 3;
    if rm == 4 {
        assert_eq!(bytes[3], 0x24, "a SIB byte with the base alone: {bytes:02x?}");
        at += 1;
    }
    let disp = match mode {
        0 => 0,
        1 => u32::from(bytes[at]),
        2 => u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()),
        _ => panic!("not a memory store: {bytes:02x?}"),
    };
    (usize::from(rm) | (usize::from(rex & 1) << 3), disp)
}

#[test]
fn drawlayer_a_sampler_stores_base_and_displacement_are_the_ones_in_its_bytes() {
    assert_eq!(decode_store(&hex("4889412048895128")), (RCX, 0x20), "the first part's store at +905654");
    assert_eq!(store_base_and_disp(Hook::Sampler.site()), (RCX, 0x20));
    for (site, (rva, bytes)) in SITES[FIRST_PART..].iter().zip(SPANS) {
        if site.hook == Hook::Sampler {
            assert_eq!(decode_store(&hex(bytes)), store_base_and_disp(site), "{rva:#x}");
        }
    }
}

// ---------------------------------------------------------------- the plan and the install specs

fn documented() -> HashMap<(u64, usize), u64> {
    let mut map = HashMap::new();
    for site in SITES.iter() {
        map.insert((site.rva, site.len), site.hash);
        map.insert((site.context.0, site.context.1), site.context.2);
    }
    map
}

#[test]
fn drawlayer_second_groups_are_refused_one_at_a_time_by_name() {
    let image = documented();
    let read = |rva: u64, len: usize| image.get(&(rva, len)).copied();
    let plan = super::plan_with(&read, &[]);
    for group in GROUPS {
        assert_eq!(plan.refused(group), None, "{group:?}");
    }

    // Changed displaced bytes at a draw call site: the draws group only.
    let mut changed = documented();
    changed.insert((0xa2a20a, 5), 0);
    let read = |rva: u64, len: usize| changed.get(&(rva, len)).copied();
    let plan = super::plan_with(&read, &[]);
    assert_eq!(plan.refused(Group::Draws), Some(&Refused::SpanChanged(0xa2a20a)));
    for group in [Group::Encoder, Group::Material, Group::Loader, Group::State, Group::Samplers, Group::Tables] {
        assert_eq!(plan.refused(group), None, "{group:?}");
    }

    // Changed code around the clip push: the state group only.
    let mut changed = documented();
    changed.insert((0xddb750, 128), 1);
    let read = |rva: u64, len: usize| changed.get(&(rva, len)).copied();
    let plan = super::plan_with(&read, &[]);
    assert_eq!(plan.refused(Group::State), Some(&Refused::ContextChanged(0xddb750)));
    assert_eq!(plan.refused(Group::Draws), None);

    // A span another unit of the port owns, over the last renderer sampler store.
    let image = documented();
    let read = |rva: u64, len: usize| image.get(&(rva, len)).copied();
    let plan = super::plan_with(&read, &[(0x905aac, 4)]);
    assert_eq!(plan.refused(Group::Samplers), Some(&Refused::Reserved(0x905aaa)));
    assert_eq!(plan.refused(Group::Tables), None);
}

#[test]
fn drawlayer_second_install_specs_carry_the_site_index_the_span_the_gate_and_the_replay() {
    let count = |group| super::hook_specs(group).len();
    assert_eq!(
        (count(Group::Draws), count(Group::State), count(Group::Samplers), count(Group::Tables)),
        (24, 10, 19, 25)
    );
    for group in GROUPS {
        for spec in super::hook_specs(group) {
            let site = &SITES[spec.arg as usize];
            assert_eq!((spec.rva, spec.len, site.group), (site.rva, site.len, group));
            assert_eq!(spec.gate, Some((super::handlers::gate_address(), 1)));
            assert!(spec.timing.is_none());
            let call = matches!(super::replay_of(spec.rva), crate::patch::HookReplay::TailCall { prefix: 0 });
            assert_eq!(call, site.replay == Replay::CallSite, "{:#x}", spec.rva);
            let vectors = matches!(spec.handler, crate::patch::GatedHandler::Arguments { .. });
            assert_eq!(vectors, site.xmm != 0, "{:#x}", spec.rva);
        }
    }
    let clear = super::hook_specs(Group::State).into_iter().find(|spec| spec.rva == 0x9133f0).unwrap();
    assert!(matches!(
        clear.handler,
        crate::patch::GatedHandler::Arguments { xmm: 0b111, xmm_gate: 1, timing_mask: 0, .. }
    ));
    let raster = super::hook_specs(Group::State).into_iter().find(|spec| spec.rva == 0x902357).unwrap();
    assert!(matches!(raster.handler, crate::patch::GatedHandler::Arguments { xmm: 0b11, .. }));
}

// ---------------------------------------------------------------- draws outside the encoder layer

#[test]
fn drawlayer_the_rectangle_helpers_draw_takes_its_encoders_state_by_command_buffer() {
    let mut local = fresh();
    let object = encoder(0xCB);
    let e = object.as_ptr() as u64;
    let viewport = bank_with(&[(RDI, e), (RSI, 0), (RDX, 0), (RCX, 1280), (R8, 720)]);
    assert_eq!(handle(&mut local, Hook::Viewport, Regs::new(viewport.as_ptr()), 5), None);

    let modifier = 0xE000_0000_0000_1234u64;
    // The guard takes 32-bit counts: the upper halves of the registers are garbage.
    let regs = bank_with(&[(RDI, 0xCB), (RSI, 0xdead_0000_0000_0003), (RDX, modifier)]);
    let missing = run(&mut local, 0x913c7d, &regs).unwrap();
    assert_eq!(missing, DrawKind::Rect.required() & !VIEWPORT);
    let record = drained(&local).pop().unwrap();
    assert_eq!((record.kind, record.primitive, record.count, record.instances), (DrawKind::Rect, RECT_LIST, 3, 1));
    assert_eq!((record.encoder, record.command_buffer, record.flip, record.thread), (e, 0xCB, 5, 9));
    assert_eq!(record.state.viewport.rect, [0, 0, 1280, 720]);
    assert_eq!((record.extra.site as usize, record.extra.modifier), (index_of(0x913c7d), modifier));
    assert_eq!(record.extra.base_args, None);
}

#[test]
fn drawlayer_an_unknown_command_buffer_still_gets_its_draw_and_names_every_missing_piece() {
    let mut local = fresh();
    let regs = bank_with(&[(RDI, 0x1234), (RSI, 5), (RDX, 7)]);
    assert_eq!(run(&mut local, 0xa4230e, &regs), Some(DrawKind::Indirect.required()));
    let record = drained(&local).pop().unwrap();
    assert_eq!((record.kind, record.encoder, record.command_buffer), (DrawKind::Indirect, 0, 0x1234));
    // A zero command buffer matches no encoder either.
    let regs = bank_with(&[(RDI, 0), (RSI, 5), (RDX, 7)]);
    assert_eq!(run(&mut local, 0xa4230e, &regs), Some(DrawKind::Indirect.required()));
}

#[test]
fn drawlayer_indirect_draws_take_the_argument_buffer_and_the_index_the_command_buffer_was_told() {
    let mut local = fresh();
    let cb = 0xCB2;
    let modifier = 0xA000_0000_0000_0042u64;
    run(&mut local, 0x1d0b1c0, &bank_with(&[(RDI, cb), (RSI, 0x7000_0000)]));
    run(&mut local, 0xab61ff, &bank_with(&[(RDI, cb), (RSI, 0x1_0000_2000)]));
    run(&mut local, 0xab620d, &bank_with(&[(RDI, cb), (RSI, 0xdead_0000_01c0_0000)]));
    run(&mut local, 0xab623f, &bank_with(&[(RDI, cb), (RSI, 1)]));

    let draw = bank_with(&[(RDI, cb), (RSI, 0xdead_0000_0000_0028), (RDX, modifier)]);
    let missing = run(&mut local, 0xa417c2, &draw).unwrap();
    // No encoder here knows the command buffer: every encoder state is missing, the index is not.
    assert_eq!(missing, DrawKind::IndexIndirect.required() & !INDEX);
    let record = drained(&local).pop().unwrap();
    assert_eq!(record.kind, DrawKind::IndexIndirect);
    assert_eq!((record.extra.offset, record.extra.modifier, record.extra.base_args), (0x28, modifier, Some(0x7000_0000)));
    assert_eq!((record.extra.stride, record.extra.max_count, record.extra.count_address), (0, 0, 0));
    assert_eq!(
        (record.state.index.base, record.state.index.high, record.state.index.count, record.state.index.width),
        (0x1_0000_2000, 1, 0x01c0_0000, 4)
    );

    // The same guards of the second family, with a sixteen bit index.
    run(&mut local, 0xad8e6f, &bank_with(&[(RDI, 0xCB3), (RSI, 0x3000)]));
    run(&mut local, 0xad8e7a, &bank_with(&[(RDI, 0xCB3), (RSI, 12)]));
    run(&mut local, 0xad8ebb, &bank_with(&[(RDI, 0xCB3), (RSI, 0)]));
    run(&mut local, 0xad9587, &bank_with(&[(RDI, 0xCB3), (RSI, 4), (RDX, modifier)]));
    let record = drained(&local).pop().unwrap();
    assert_eq!((record.state.index.base, record.state.index.count, record.state.index.width), (0x3000, 12, 2));
    assert_eq!(record.extra.base_args, None, "another command buffer's argument buffer is not this one's");
}

#[test]
fn drawlayer_command_buffer_state_is_dropped_when_the_flip_changes() {
    let mut local = fresh();
    run_at(&mut local, 0x1d0b1c0, &bank_with(&[(RDI, 0xCB4), (RSI, 0x9000)]), 10);
    let draw = bank_with(&[(RDI, 0xCB4), (RSI, 0), (RDX, 1)]);
    run_at(&mut local, 0xa9b9de, &draw, 10);
    run_at(&mut local, 0xa9b9de, &draw, 11);
    let records = drained(&local);
    assert_eq!(records[0].extra.base_args, Some(0x9000));
    assert_eq!(records[1].extra.base_args, None);
    assert_eq!((records[0].flip, records[1].flip), (10, 11));
}

#[test]
fn drawlayer_the_multi_indirect_draw_keeps_its_count_address_and_stride_and_never_reads_the_count() {
    let mut local = fresh();
    let modifier = 0xC000_0000_0000_0001u64;
    // `+a2a1f2` to `+a2a20a`: esi offset, edx 3, ecx 0, r8d 0x14, r9 the modifier.
    let regs = bank_with(&[(RDI, 0xCB5), (RSI, 0xbeef_0000_0000_0010), (RDX, 3), (RCX, 0), (R8, 0x14), (R9, modifier)]);
    assert!(run(&mut local, 0xa2a20a, &regs).is_some());
    let record = drained(&local).pop().unwrap();
    assert_eq!(record.kind, DrawKind::IndexIndirectMulti);
    assert_eq!(
        (record.extra.offset, record.extra.max_count, record.extra.count_address, record.extra.stride, record.extra.modifier),
        (0x10, 3, 0, 0x14, modifier)
    );
    assert_eq!((record.count, record.first_index), (0, 0), "the count stays on the GPU");
    // A count address is kept as an address and not read.
    let regs = bank_with(&[(RDI, 0xCB5), (RSI, 0), (RDX, 8), (RCX, 0x7fff_0000_dead), (R8, 0x20), (R9, modifier)]);
    run(&mut local, 0xa2a20a, &regs);
    assert_eq!(drained(&local).pop().unwrap().extra.count_address, 0x7fff_0000_dead);
}

#[test]
fn drawlayer_decal_draws_take_offset_count_and_modifier_from_the_offset_guard() {
    let mut local = fresh();
    let modifier = 0x6000_0000_0000_0009u64;
    let regs = bank_with(&[(RDI, 0xCB6), (RSI, 0xaaaa_0000_0000_0100), (RDX, 0xbbbb_0000_0000_0024), (RCX, modifier)]);
    assert!(run(&mut local, 0xadae38, &regs).is_some());
    assert!(run(&mut local, 0xadaeb8, &regs).is_some());
    let records = drained(&local);
    assert_eq!(records.len(), 2);
    for (record, rva) in records.iter().zip([0xadae38, 0xadaeb8]) {
        assert_eq!((record.kind, record.first_index, record.count), (DrawKind::IndexOffset, 0x100, 0x24));
        assert_eq!((record.extra.modifier, record.extra.site as usize), (modifier, index_of(rva)));
    }
}

#[test]
fn drawlayer_toolkit_draws_keep_their_function_arguments_raw_and_need_no_encoder_state() {
    let mut local = fresh();
    let entry_a = bank_with(&[(RDI, 1), (RSI, 2), (RDX, 3), (RCX, 4), (R8, 5), (R9, 6)]);
    let entry_b = bank_with(&[(RDI, 11), (RSI, 12), (RDX, 13), (RCX, 14), (R8, 15), (R9, 16)]);
    assert_eq!(run(&mut local, 0x1d21410, &entry_a), None);
    assert_eq!(run(&mut local, 0x1d24b00, &entry_b), None);
    run(&mut local, 0x1d2163d, &bank_with(&[(RDI, 0xCB7), (RSI, 4)]));
    let modifier = 0x2000_0000_0000_0005u64;
    let first = bank_with(&[(RDI, 0xCB7), (RSI, 0xdead_0000_0000_0003), (RDX, modifier)]);
    assert_eq!(run(&mut local, 0x1d21659, &first), Some(0));
    run(&mut local, 0x1d2500d, &bank_with(&[(RDI, 0xCB8), (RSI, 2)]));
    assert_eq!(run(&mut local, 0x1d25029, &bank_with(&[(RDI, 0xCB8), (RSI, 6), (RDX, modifier)])), Some(0));

    let records = drained(&local);
    assert_eq!((records[0].kind, records[0].count, records[0].instances), (DrawKind::ToolkitAuto, 3, 4));
    assert_eq!(records[0].extra.toolkit.regs, [1, 2, 3, 4, 5, 6]);
    assert_eq!((records[1].count, records[1].instances), (6, 2));
    assert_eq!(records[1].extra.toolkit.regs, [11, 12, 13, 14, 15, 16], "the second function's own arguments");
    assert!(records[0].extra.toolkit.seen && records[1].extra.toolkit.seen);
    assert_eq!(DrawKind::ToolkitAuto.required(), 0);
    assert!(records[0].complete());
}

#[test]
fn drawlayer_instances_set_for_a_toolkit_draw_never_reach_another_draw_on_the_command_buffer() {
    let mut local = fresh();
    run(&mut local, 0x1d2163d, &bank_with(&[(RDI, 0xCB9), (RSI, 7)]));
    let regs = bank_with(&[(RDI, 0xCB9), (RSI, 1), (RDX, 1)]);
    run(&mut local, 0xadae38, &regs);
    assert_eq!(drained(&local).pop().unwrap().instances, 1);
}

#[test]
fn drawlayer_draws_outside_the_encoder_layer_leave_the_encoders_state_alone_and_first_part_draws_say_so() {
    let mut local = fresh();
    let object = encoder(0xCBA);
    let e = object.as_ptr() as u64;
    let viewport = bank_with(&[(RDI, e), (RSI, 1), (RDX, 2), (RCX, 3), (R8, 4)]);
    handle(&mut local, Hook::Viewport, Regs::new(viewport.as_ptr()), 5);
    let before = state_of(&mut local, e, 0xCBA);
    run(&mut local, 0x1d0b1c0, &bank_with(&[(RDI, 0xCBA), (RSI, 0x5000)]));
    run(&mut local, 0xa578d1, &bank_with(&[(RDI, 0xCBA), (RSI, 0), (RDX, 1)]));
    assert_eq!(state_of(&mut local, e, 0xCBA), before);
    let record = drained(&local).pop().unwrap();
    assert_eq!(record.state.viewport.rect, [1, 2, 3, 4]);

    let auto = bank_with(&[(RDI, e), (RSI, 4), (RDX, 3)]);
    handle(&mut local, Hook::DrawAuto, Regs::new(auto.as_ptr()), 5);
    let record = drained(&local).pop().unwrap();
    assert_eq!(record.extra.site, NO_SITE);
    assert_eq!(record.extra.modifier, 0);
}

// ---------------------------------------------------------------- the view and clip state

#[test]
fn drawlayer_target_bounds_keep_the_owners_size() {
    let mut local = fresh();
    let object = encoder(0xD1);
    let e = object.as_ptr() as u64;
    let mut owner = vec![0u8; 0x300];
    owner[0x264..0x268].copy_from_slice(&1920u32.to_le_bytes());
    owner[0x268..0x26c].copy_from_slice(&1080u32.to_le_bytes());
    assert_eq!(run(&mut local, 0x912040, &bank_with(&[(RDI, e), (RSI, owner.as_ptr() as u64)])), None);
    let state = state_of(&mut local, e, 0xD1);
    assert_eq!(state.view.bounds, [1920, 1080]);
    assert_eq!(state.have, BOUNDS);
    // Nothing else moved: no viewport, no scissor.
    assert_eq!((state.viewport, state.view.scissor.writer), (Default::default(), ScissorWriter::None));
}

#[test]
fn drawlayer_the_alternate_viewport_sets_zero_to_extent_with_half_z_only_when_the_owner_asks() {
    let mut local = fresh();
    let object = encoder(0xD2);
    let e = object.as_ptr() as u64;
    let mut owner = vec![0u8; 0x300];
    owner[0x250..0x254].copy_from_slice(&((719u32 << 16) | 1279).to_le_bytes());
    // Bit 5 of the owner's byte at +0x1e3 clear: the title's function declines and so does the hook.
    owner[0x1e3] = 0x1f;
    let regs = bank_with(&[(RDI, e), (RSI, owner.as_ptr() as u64)]);
    assert_eq!(run(&mut local, 0x913f10, &regs), None);
    assert_eq!(state_of(&mut local, e, 0xD2).have, 0);

    owner[0x1e3] = 0x20;
    let regs = bank_with(&[(RDI, e), (RSI, owner.as_ptr() as u64)]);
    assert_eq!(run(&mut local, 0x913f10, &regs), None);
    let state = state_of(&mut local, e, 0xD2);
    assert_eq!(state.viewport.rect, [0, 0, 1280, 720]);
    assert_eq!((state.viewport.z, state.viewport.alternate), (Z_ALTERNATE, true));
    assert_eq!(state.have, VIEWPORT | ALT_VIEWPORT);
    assert_eq!(state.view.scissor.writer, ScissorWriter::None, "the alternate viewport does not touch the scissor");

    // The rectangle setter's z is 1.0 and 0.0, and it does set the scissor writer.
    let rect = bank_with(&[(RDI, e), (RSI, 0), (RDX, 0), (RCX, 640), (R8, 360)]);
    handle(&mut local, Hook::Viewport, Regs::new(rect.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xD2);
    assert_eq!((state.viewport.z, state.viewport.alternate), (Z_RECT, false));
    assert_eq!((state.view.scissor.writer, state.view.scissor.rect), (ScissorWriter::Viewport, [0, 0, 640, 360]));
}

#[test]
fn drawlayer_the_scissor_override_keeps_its_rectangle_in_fifteen_bits_and_the_templates_top_bits() {
    let mut template = [0u8; 16];
    template[4..8].copy_from_slice(&0x8000_1234u32.to_le_bytes());
    template[12..16].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
    assert_eq!(template_flags_of(&template), [0x8000_0000, 0x8000_8000]);
    let _template = TemplateAt::set(template.as_ptr() as u64);

    let mut local = fresh();
    let object = encoder(0xD3);
    let e = object.as_ptr() as u64;
    // The override object: x0, x1, y0, y1 at +0x3c.
    let mut overrides = vec![0u8; 0x80];
    for (i, value) in [10u32, 1930, 20, 0x8000_0000 | 1100].into_iter().enumerate() {
        overrides[0x3c + i * 4..0x40 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    let regs = bank_with(&[(R15, e), (RAX, overrides.as_ptr() as u64)]);
    assert_eq!(run(&mut local, 0x992fdf, &regs), None);
    let state = state_of(&mut local, e, 0xD3);
    let scissor = state.view.scissor;
    assert_eq!((scissor.writer, scissor.rect), (ScissorWriter::Override, [10, 20, 1930, 1100]));
    assert_eq!((scissor.flags, scissor.flags_read), ([0x8000_0000, 0x8000_8000], true));
    assert_eq!(state.have, SCISSOR_OVERRIDE);
    assert_eq!(state.viewport, Default::default(), "the viewport is not the scissor's");
}

/// A clip stack owner with its entries and a holder naming an encoder.
struct Stack {
    owner: Vec<u8>,
    entries: Vec<u32>,
    holder: Vec<u64>,
}

impl Stack {
    fn new(e: u64) -> Stack {
        Stack { owner: vec![0u8; 0x200], entries: vec![0u32; 4 * 8], holder: vec![e] }
    }

    fn set(&mut self, entries: &[[u32; 4]]) {
        for (i, entry) in entries.iter().enumerate() {
            self.entries[i * 4..i * 4 + 4].copy_from_slice(entry);
        }
        let begin = self.entries.as_ptr() as u64;
        let end = begin + 16 * entries.len() as u64;
        self.owner[0x1e8..0x1f0].copy_from_slice(&begin.to_le_bytes());
        self.owner[0x1f0..0x1f8].copy_from_slice(&end.to_le_bytes());
    }

    fn owner(&self) -> u64 {
        self.owner.as_ptr() as u64
    }

    fn holder(&self) -> u64 {
        self.holder.as_ptr() as u64
    }
}

fn push_regs(stack: &Stack, x0: u32, x1: u32, y0: u32, y1: u32) -> [u64; 16] {
    bank_with(&[
        (RDI, stack.owner()), (RSI, u64::from(x0)), (RCX, u64::from(x1)), (RDX, u64::from(y0)), (R8, u64::from(y1)),
        (R9, stack.holder()),
    ])
}

#[test]
fn drawlayer_clip_pushes_intersect_with_the_top_and_pops_show_the_entry_below() {
    let mut template = [0u8; 16];
    template[4..8].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    template[12..16].copy_from_slice(&0x8000_8000u32.to_le_bytes());
    let _template = TemplateAt::set(template.as_ptr() as u64);
    let mut local = fresh();
    let object = encoder(0xD4);
    let e = object.as_ptr() as u64;
    let mut stack = Stack::new(e);

    // An empty stack: the pushed entry itself.
    stack.set(&[]);
    assert_eq!(run(&mut local, 0xddb750, &push_regs(&stack, 10, 500, 20, 400)), None);
    let state = state_of(&mut local, e, 0xD4);
    assert_eq!((state.view.scissor.writer, state.view.scissor.rect), (ScissorWriter::ClipPush, [10, 20, 500, 400]));
    assert_eq!((state.view.scissor.clip_depth, state.view.scissor.clip_unread, state.have), (1, false, CLIP));
    assert_eq!(state.view.scissor.flags, [0x8000_0000, 0x8000_8000]);

    // One entry on the stack: max of the low edges, min of the high edges.
    stack.set(&[[10, 500, 20, 400]]);
    run(&mut local, 0xddb750, &push_regs(&stack, 0, 300, 50, 1000));
    let scissor = state_of(&mut local, e, 0xD4).view.scissor;
    assert_eq!((scissor.rect, scissor.clip_depth), ([10, 50, 300, 400], 2));

    // Two entries: a pop shows the one below the top.
    stack.set(&[[10, 500, 20, 400], [10, 300, 50, 400]]);
    let pop = bank_with(&[(RDI, stack.owner()), (RSI, stack.holder())]);
    assert_eq!(run(&mut local, 0xddb990, &pop), None);
    let scissor = state_of(&mut local, e, 0xD4).view.scissor;
    assert_eq!((scissor.writer, scissor.rect, scissor.clip_depth), (ScissorWriter::ClipPop, [10, 20, 500, 400], 1));

    // One entry: the stack empties and the scissor is the whole 0x4000 square.
    stack.set(&[[10, 500, 20, 400]]);
    run(&mut local, 0xddb990, &pop);
    let scissor = state_of(&mut local, e, 0xD4).view.scissor;
    assert_eq!((scissor.rect, scissor.clip_depth), ([0, 0, 0x4000, 0x4000], 0));
    assert_eq!(entry_rect(EMPTY_CLIP), [0, 0, 0x4000, 0x4000]);
}

#[test]
fn drawlayer_a_clip_stack_that_is_not_a_stack_is_named_unread_and_a_zero_holder_is_ignored() {
    let mut local = fresh();
    let object = encoder(0xD5);
    let e = object.as_ptr() as u64;
    let mut stack = Stack::new(e);
    stack.set(&[]);
    // A pop of an empty stack.
    let pop = bank_with(&[(RDI, stack.owner()), (RSI, stack.holder())]);
    run(&mut local, 0xddb990, &pop);
    assert!(state_of(&mut local, e, 0xD5).view.scissor.clip_unread);

    // End below begin: not a stack.
    let begin = stack.entries.as_ptr() as u64;
    stack.owner[0x1e8..0x1f0].copy_from_slice(&begin.to_le_bytes());
    stack.owner[0x1f0..0x1f8].copy_from_slice(&(begin - 16).to_le_bytes());
    let object2 = encoder(0xD6);
    let e2 = object2.as_ptr() as u64;
    stack.holder[0] = e2;
    let push = push_regs(&stack, 1, 2, 3, 4);
    run(&mut local, 0xddb750, &push);
    let state = state_of(&mut local, e2, 0xD6);
    assert!(state.view.scissor.clip_unread);
    assert_eq!(state.view.scissor.writer, ScissorWriter::None, "no scissor is guessed");

    // A holder that names no encoder changes nothing.
    stack.holder[0] = 0;
    let before = state_of(&mut local, e2, 0xD6);
    run(&mut local, 0xddb750, &push);
    assert_eq!(state_of(&mut local, e2, 0xD6), before);
    let none = bank_with(&[(RDI, stack.owner()), (RSI, 0)]);
    assert_eq!(run(&mut local, 0xddb990, &none), None);
}

// ---------------------------------------------------------------- the clear

fn clear_vectors(color: [u32; 2], extra: [u32; 2], depth: u32) -> [[u8; 16]; 8] {
    let mut vectors = [[0u8; 16]; 8];
    vectors[0] = lanes([color[0], color[1], 0, 0]);
    vectors[1] = lanes([extra[0], extra[1], 0, 0]);
    vectors[2] = lanes([depth, 0, 0, 0]);
    vectors
}

#[test]
fn drawlayer_a_clear_keeps_its_flags_colour_depth_stencil_and_what_the_encoder_has_bound() {
    let mut local = fresh();
    let mut object = encoder(0xD7);
    object[4] = 0x1000; // colour slot 0 (+0x20)
    object[7] = 0x2000; // colour slot 3
    object[20] = 0x3000; // the depth owner (+0xa0)
    let e = object.as_ptr() as u64;
    // Colour lanes: [xmm0.l0, xmm1.l0, xmm0.l1, xmm1.l1].
    let vectors = clear_vectors([0x3f80_0000, 0x4000_0000], [0x4040_0000, 0x4080_0000], 0x3f00_0000);
    let regs = bank_with(&[(RDI, e), (RSI, 0xaaaa_0000_0000_0007), (RDX, 0xbbbb_0000_0000_007f)]);
    assert_eq!(run_vectors(&mut local, 0x9133f0, &regs, &vectors), None);
    let state = state_of(&mut local, e, 0xD7);
    let event = state.view.clear;
    assert_eq!(event.flags, 7);
    assert_eq!(event.color, [0x3f80_0000, 0x4040_0000, 0x4000_0000, 0x4080_0000]);
    assert_eq!((event.depth, event.stencil), (0x3f00_0000, 0x7f));
    assert_eq!((event.lanes_read, event.slots_read, event.depth_read), (true, true, true));
    assert_eq!((event.color_slots, event.depth_bound), (0b1001, true));
    assert!(event.color_cleared() && event.depth_cleared() && event.stencil_cleared());
    assert_eq!((state.view.clears, state.have), (1, CLEAR));

    let mut clears = Vec::new();
    local.ring().take_clears(&mut clears);
    assert_eq!(clears.len(), 1);
    assert_eq!((clears[0].encoder, clears[0].command_buffer, clears[0].flip, clears[0].thread), (e, 0xD7, 5, 9));
    assert_eq!(clears[0].event, event);
}

#[test]
fn drawlayer_a_clear_reads_only_what_its_flags_ask_for_and_a_negative_request_clears_nothing() {
    let mut local = fresh();
    let mut object = encoder(0xD8);
    object[4] = 0x1000;
    object[20] = 0;
    let e = object.as_ptr() as u64;
    // Colour only: the depth owner is not read.
    let vectors = clear_vectors([0, 0], [0, 0], 0xbf80_0000);
    let regs = bank_with(&[(RDI, e), (RSI, 1), (RDX, 0)]);
    run_vectors(&mut local, 0x9133f0, &regs, &vectors);
    let event = state_of(&mut local, e, 0xD8).view.clear;
    assert_eq!((event.slots_read, event.depth_read, event.color_slots), (true, false, 1));
    assert!(event.color_cleared() && !event.depth_cleared());

    // Depth and stencil with no depth owner bound: neither is cleared.
    let regs = bank_with(&[(RDI, e), (RSI, 6), (RDX, 1)]);
    run_vectors(&mut local, 0x9133f0, &regs, &clear_vectors([0; 2], [0; 2], 0x3f80_0000));
    let event = state_of(&mut local, e, 0xD8).view.clear;
    assert_eq!((event.depth_read, event.slots_read, event.depth_bound), (true, false, false));
    assert!(!event.depth_cleared() && !event.stencil_cleared());

    // A sign bit on the stencil argument and a negative or NaN depth each say "not this aspect".
    let mut bound = encoder(0xD9);
    bound[20] = 0x4000;
    let b = bound.as_ptr() as u64;
    let regs = bank_with(&[(RDI, b), (RSI, 6), (RDX, 0x8000_0005)]);
    run_vectors(&mut local, 0x9133f0, &regs, &clear_vectors([0; 2], [0; 2], 0xbf80_0000));
    let event = state_of(&mut local, b, 0xD9).view.clear;
    assert!(!event.depth_cleared() && !event.stencil_cleared());
    run_vectors(&mut local, 0x9133f0, &regs, &clear_vectors([0; 2], [0; 2], 0x7fc0_0000));
    assert!(!state_of(&mut local, b, 0xD9).view.clear.depth_cleared());
    let regs = bank_with(&[(RDI, b), (RSI, 6), (RDX, 5)]);
    run_vectors(&mut local, 0x9133f0, &regs, &clear_vectors([0; 2], [0; 2], 0));
    let event = state_of(&mut local, b, 0xD9).view.clear;
    assert!(event.depth_cleared() && event.stencil_cleared(), "a depth of zero is a request");

    // Without the lanes (a trampoline that did not hand them over) the event says so.
    run(&mut local, 0x9133f0, &regs);
    assert!(!state_of(&mut local, b, 0xD9).view.clear.lanes_read);
}

#[test]
fn drawlayer_clear_records_drain_from_every_ring_and_a_full_ring_keeps_its_newest() {
    let ring = rings::register();
    let record = |flip: u64| ClearRecord { thread: 1, flip, ..ClearRecord::default() };
    for n in 0..(CLEAR_CAP as u64 + 3) {
        ring.push_clear(record(90_000_000 + n));
    }
    let mut out = Vec::new();
    let added = rings::drain_clears(&mut out);
    let ours: Vec<u64> = out.iter().map(|clear| clear.flip).filter(|&flip| flip >= 90_000_000).collect();
    assert!(added >= CLEAR_CAP);
    assert_eq!(ours.len(), CLEAR_CAP);
    assert_eq!((ours[0], *ours.last().unwrap()), (90_000_003, 90_000_000 + CLEAR_CAP as u64 + 2));
    let mut again = Vec::new();
    rings::drain_clears(&mut again);
    assert!(again.iter().all(|clear| clear.flip < 90_000_000));
}

// ---------------------------------------------------------------- the constructors and the stencil override

/// A raster constructor call as the two hooks see it: the entry (mode, cull, the two bias floats in `xmm0.l0` and `xmm1.l0`)
/// and the return (`rax` the low dword, `rdx` the high dword already shifted up).
fn raster_ctor(local: &mut Local, mode: u32, cull: u32, bias: [u32; 2], word: u64) {
    let mut vectors = [[0u8; 16]; 8];
    vectors[0] = lanes([bias[0], 0x1111, 0, 0]);
    vectors[1] = lanes([bias[1], 0x2222, 0, 0]);
    let ctor = bank_with(&[(RSI, 0xcccc_0000_0000_0000 | u64::from(mode)), (RDX, 0xdddd_0000_0000_0000 | u64::from(cull))]);
    assert_eq!(run_vectors(local, 0x902357, &ctor, &vectors), None);
    let ret = bank_with(&[(RAX, word & 0xffff_ffff), (RDX, word & !0xffff_ffff)]);
    assert_eq!(run(local, 0x9023b9, &ret), None);
}

/// The raster request the title states for a preset: the returned word and the negated bias floats at `+8` and `+0xc`.
fn raster_request(word: u64, bias: [u32; 2]) -> [u64; 2] {
    [word, u64::from(bias[0] ^ 0x8000_0000) | (u64::from(bias[1] ^ 0x8000_0000) << 32)]
}

#[test]
fn drawlayer_a_raster_constructors_inputs_join_the_request_that_carries_its_returned_preset() {
    let mut local = fresh();
    let object = encoder(0xDA);
    let e = object.as_ptr() as u64;
    let word = 0x0100_1808_dead_0001u64;
    raster_ctor(&mut local, 2, 1, [0x3f00_0000, 0], word);

    let request = raster_request(word, [0x3f00_0000, 0]);
    assert_eq!(request[1], (0x8000_0000u64 << 32) | 0xbf00_0000);
    let regs = regs_for(e, &request);
    handle(&mut local, Hook::Raster, Regs::new(regs.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xDA);
    let expected = RasterInputs { mode: 2, cull: 1, bias: [0x3f00_0000, 0], word, ambiguous: false };
    assert_eq!(state.view.raster_inputs, Some(expected));
    assert_eq!(expected.request_bias(), [0xbf00_0000, 0x8000_0000]);
    assert_eq!(state.have & RASTER_INPUTS, RASTER_INPUTS);

    // The same bias bits with another word join nothing, and clear an older join.
    let other = raster_request(word ^ 0x10, [0x3f00_0000, 0]);
    let regs = regs_for(e, &other);
    handle(&mut local, Hook::Raster, Regs::new(regs.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xDA);
    assert_eq!((state.view.raster_inputs, state.have & RASTER_INPUTS), (None, 0));
    assert_eq!(state.raster.word, word ^ 0x10);

    // The join is process wide: another thread's setter finds the constructor call this thread made.
    let mut other_thread = fresh();
    let regs = regs_for(e, &request);
    handle(&mut other_thread, Hook::Raster, Regs::new(regs.as_ptr()), 5);
    assert_eq!(state_of(&mut other_thread, e, 0xDA).view.raster_inputs, Some(expected));
}

#[test]
fn drawlayer_a_raster_constructor_entry_with_no_vector_lanes_records_nothing_and_its_return_is_unpaired() {
    let mut local = fresh();
    let before = presets::stats().raster_unpaired;
    let ctor = bank_with(&[(RSI, 0xcccc_0000_0000_0002), (RDX, 1)]);
    assert_eq!(run(&mut local, 0x902357, &ctor), None);
    let word = 0x0100_1808_dead_0002u64;
    let ret = bank_with(&[(RAX, word & 0xffff_ffff), (RDX, word & !0xffff_ffff)]);
    assert_eq!(run(&mut local, 0x9023b9, &ret), None);
    assert!(presets::stats().raster_unpaired > before, "a return with no entry is counted");
    assert_eq!(presets::raster_for(word, [0x8000_0000, 0x8000_0000]), None, "no inputs were seen, so nothing is kept");
}

#[test]
fn drawlayer_the_presets_table_keeps_every_distinct_preset_and_never_forgets_the_oldest() {
    let mut local = fresh();
    let object = encoder(0xDC);
    let e = object.as_ptr() as u64;
    // Sixty presets built at setup (far more than the eight the first part's ring kept), stated later in any order.
    let base = 0x0100_1808_beef_0000u64;
    for n in 0..60u32 {
        raster_ctor(&mut local, n, n ^ 1, [n, n + 1], base | u64::from(n));
    }
    for n in [0u32, 1, 30, 59, 7] {
        let request = raster_request(base | u64::from(n), [n, n + 1]);
        let regs = regs_for(e, &request);
        handle(&mut local, Hook::Raster, Regs::new(regs.as_ptr()), 5);
        let inputs = state_of(&mut local, e, 0xDC).view.raster_inputs.expect("joined");
        assert_eq!((inputs.mode, inputs.cull, inputs.bias, inputs.word), (n, n ^ 1, [n, n + 1], base | u64::from(n)));
    }
}

#[test]
fn drawlayer_a_depth_constructors_selectors_join_the_request_at_its_output_address() {
    let mut local = fresh();
    let object = encoder(0xDB);
    let e = object.as_ptr() as u64;
    // The table is process wide and keyed by address: leaked memory is never reused by another test.
    let preset: &'static [u64; 4] = Box::leak(Box::new([1u64, 2, 3, 4]));
    let output = preset.as_ptr() as u64;
    let ctor = bank_with(&[
        (RDI, output), (RDX, 0xaaaa_0000_0000_0001), (RCX, 0xaaaa_0000_0000_0002), (R8, 3), (R9, 4),
    ]);
    assert_eq!(run(&mut local, 0x90245b, &ctor), None);
    let regs = bank_with(&[(RDI, e), (RSI, output), (RDX, 0x80)]);
    handle(&mut local, Hook::Depth, Regs::new(regs.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xDB);
    // The bank holds no stack pointer here, so the stack slots are named unread, not guessed.
    let expected = DepthInputs { output, selectors: [1, 2, 3, 4], stack: [0; 8], stack_read: false };
    assert_eq!(state.view.depth_inputs, Some(expected));
    assert_eq!(state.have & DEPTH_INPUTS, DEPTH_INPUTS);
    assert_eq!(state.depth.words, [1, 2, 3, 4], "the request's own words are still the ones kept");

    // Another request address joins nothing.
    let elsewhere: &'static [u64; 4] = Box::leak(Box::new([9u64, 9, 9, 9]));
    let regs = bank_with(&[(RDI, e), (RSI, elsewhere.as_ptr() as u64), (RDX, 0)]);
    handle(&mut local, Hook::Depth, Regs::new(regs.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xDB);
    assert_eq!((state.view.depth_inputs, state.have & DEPTH_INPUTS), (None, 0));
}

#[test]
fn drawlayer_the_stencil_override_is_kept_apart_from_the_depth_requests_reference() {
    let mut local = fresh();
    let object = encoder(0xDD);
    let e = object.as_ptr() as u64;
    let request = [1u64, 2, 3, 4];
    let depth = bank_with(&[(RDI, e), (RSI, request.as_ptr() as u64), (RDX, 0x11)]);
    handle(&mut local, Hook::Depth, Regs::new(depth.as_ptr()), 5);
    assert_eq!(run(&mut local, 0xa579f0, &bank_with(&[(RDI, e), (RSI, 0xdead_ff80)])), None);
    let state = state_of(&mut local, e, 0xDD);
    assert_eq!(state.view.stencil_override, Some(0x80));
    assert_eq!(state.depth.reference, 0x11, "the override is a separate fact");
    assert_eq!(state.have & STENCIL_OVERRIDE, STENCIL_OVERRIDE);
    // A zero encoder is ignored.
    assert_eq!(run(&mut local, 0xa579f0, &bank_with(&[(RSI, 1)])), None);
}

// ---------------------------------------------------------------- the sampler stores

#[test]
fn drawlayer_every_sampler_store_records_its_words_and_destination_from_its_own_base_register() {
    let mut local = fresh();
    let stores: Vec<usize> = (0..SITES.len()).filter(|&i| SITES[i].hook == Hook::Sampler).collect();
    assert_eq!(stores.len(), 45);
    for &index in &stores {
        let (base, _) = store_base_and_disp(&SITES[index]);
        assert!(base != RAX && base != RDX, "the words are the registers a store takes");
        let table = 0x5000_0000u64 + (index as u64) * 0x1000;
        let mut regs = bank_with(&[(RAX, 0x11), (RDX, 0x22)]);
        regs[base] = table;
        assert_eq!(handle_index(&mut local, index, Regs::new(regs.as_ptr()), 5), None);
    }
    let events = rings::samplers();
    for &index in &stores {
        let (_, disp) = store_base_and_disp(&SITES[index]);
        let table = 0x5000_0000u64 + (index as u64) * 0x1000;
        // The first 128 events are kept: a store of this test is among them unless other tests filled the table.
        if let Some(event) = events.iter().find(|event| event.site == index as u16 && event.table == table) {
            assert_eq!((event.offset, event.words), (disp, [0x11, 0x22]));
            assert_eq!(event.destination(), table + u64::from(disp));
        }
    }
    assert!(rings::LOADER.samplers.load(Relaxed) >= 45);
}

// ---------------------------------------------------------------- pure decoders

#[test]
fn drawlayer_clip_stack_depth_alternate_extent_and_colour_slots_decode_by_the_titles_rules() {
    assert_eq!(clip_depth(0x1000, 0x1000), Some(0));
    assert_eq!(clip_depth(0x1000, 0x1030), Some(3));
    assert_eq!(clip_depth(0x1000, 0x1008), None);
    assert_eq!(clip_depth(0x1000, 0xff0), None);
    assert_eq!(clip_depth(0, 16 * 4097), None);
    assert_eq!(clip_depth(0, 16 * 4096), Some(4096));
    assert_eq!(alternate_extent(0), (1, 1));
    assert_eq!(alternate_extent((719 << 16) | 1279), (1280, 720));
    assert_eq!(alternate_extent(0xffff_ffff), (0x4000, 0x4000));
    assert_eq!(color_slot_mask(&[0; 8]), 0);
    assert_eq!(color_slot_mask(&[1, 0, 0, 7, 0, 0, 0, 9]), 0b1000_1001);
    assert_eq!(entry_rect([1, 3, 2, 4]), [1, 2, 3, 4]);
    assert_eq!(entry_rect([0x8001, 0x1_0003, 0xffff, 4]), [1, 0x7fff, 3, 4]);
    assert_eq!(intersect([10, 500, 20, 400], [0, 300, 50, 1000]), [10, 300, 50, 400]);
    assert_eq!(intersect([0, 4, 0, 4], [5, 9, 5, 9]), [5, 4, 5, 4], "disjoint entries give an empty rectangle, as the title's");
}

#[test]
fn drawlayer_the_command_buffers_index_fills_an_encoder_that_made_no_index_request_and_never_overrides_one() {
    let cb = CbState { index_base: Some(0x1_0000_1000), index_count: Some(9), index_size: Some(0), ..CbState::default() };
    let mut state = State::default();
    state.adopt_cb_index(&cb);
    assert_eq!((state.index.base, state.index.high, state.index.count, state.index.width), (0x1_0000_1000, 1, 9, 2));
    assert_eq!(state.have, INDEX);

    let wide = CbState { index_size: Some(1), ..cb };
    let mut state = State::default();
    state.adopt_cb_index(&wide);
    assert_eq!(state.index.width, 4);

    // The encoder's own request wins.
    let mut state = State::default();
    state.set_index(0x2000, 0x0004_0001, 77);
    state.adopt_cb_index(&cb);
    assert_eq!((state.index.count, state.index.width), (77, 4));

    // A half stated index is not guessed.
    let mut state = State::default();
    state.adopt_cb_index(&CbState { index_base: Some(1), ..CbState::default() });
    assert_eq!(state, State::default());
}

#[test]
fn drawlayer_clear_aspects_follow_the_titles_sign_and_nan_rules() {
    let event = |flags: u32, depth: f32, stencil: u32, slots: u8, bound: bool| ClearEvent {
        flags, depth: depth.to_bits(), stencil, color_slots: slots, depth_bound: bound, ..ClearEvent::default()
    };
    let all = event(7, 0.5, 3, 1, true);
    assert!(all.color_cleared() && all.depth_cleared() && all.stencil_cleared());
    assert!(!event(7, 0.5, 3, 0, true).color_cleared(), "no colour slot bound");
    assert!(!event(6, -0.0001, 3, 0, true).depth_cleared());
    assert!(event(6, -0.0, 3, 0, true).depth_cleared(), "negative zero is not below zero");
    assert!(!event(6, f32::NAN, 3, 0, true).depth_cleared());
    assert!(!event(6, 0.5, 0x8000_0000, 0, true).stencil_cleared());
    assert!(!event(6, 0.5, 3, 0, false).depth_cleared());
    assert!(!event(1, 0.5, 3, 1, true).depth_cleared() && !event(1, 0.5, 3, 1, true).stencil_cleared());
}

#[test]
fn drawlayer_the_sites_line_names_every_hit_site_in_table_order() {
    let mut hits = vec![0u64; SITE_COUNT];
    assert_eq!(rings::sites_text(5, &hits), "NFRAME LIVE drawlayer sites flip=5 none");
    hits[index_of(0xa2a20a)] = 3;
    hits[index_of(0x9055d6)] = 1;
    hits[index_of(0x914510)] = 12;
    assert_eq!(
        rings::sites_text(77, &hits),
        "NFRAME LIVE drawlayer sites flip=77 DrawAuto@914510=12,DrawIndexIndirectMulti@a2a20a=3,Sampler@9055d6=1"
    );
}

#[test]
fn drawlayer_field_names_cover_the_second_parts_bits_once_each() {
    let all = BOUNDS | ALT_VIEWPORT | SCISSOR_OVERRIDE | CLIP | CLEAR | RASTER_INPUTS | DEPTH_INPUTS | STENCIL_OVERRIDE;
    assert_eq!(
        field_names(all),
        "bounds,alt_viewport,scissor_override,clip,clear,raster_inputs,depth_inputs,stencil_override"
    );
    // None of them is ever required by a draw kind: a draw is not "missing" a clear.
    for kind in [
        DrawKind::Auto, DrawKind::IndexOffset, DrawKind::IndexOffsetInstanced, DrawKind::Rect, DrawKind::ToolkitAuto,
        DrawKind::Indirect, DrawKind::IndexIndirect, DrawKind::IndexIndirectMulti,
    ] {
        assert_eq!(kind.required() & all, 0, "{kind:?}");
    }
    assert_eq!(DrawKind::Indirect.required(), DrawKind::Auto.required());
    assert_eq!(DrawKind::IndexIndirectMulti.required(), DrawKind::IndexOffset.required());
}
