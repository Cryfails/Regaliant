//! Unit tests of the draw layer's third part (unit F3): the toolkit entry and depth constructor stack arguments, the
//! constructor joins, the scissor template read at every hook, and the alternate viewport's raw extent word. None needs the
//! title image, a device or a running game: the handlers are driven with a made-up register bank over host memory shaped
//! like the title's own stack and objects.
//!
//! Filter: `drawlayer_third` (every test name starts with it). The first part's and the second part's tests (`drawlayer`)
//! are the must-change-nothing checks for everything this file does not touch.

use std::sync::Arc;

use super::handlers::{handle, handle_index, Local, Regs, TemplateAt};
use super::presets::{self, PresetStats, Presets, DEPTH_CAP, RASTER_CAP};
use super::rings::ThreadRing;
use super::sites::{self, Group, Hook, Replay, SITES};
use super::state::{
    DepthInputs, DrawRecord, RasterInputs, ScissorWriter, State, Viewport, ALTERNATE_IGNORED_BITS, ALT_VIEWPORT,
    DEPTH_INPUTS, RASTER_INPUTS, VIEWPORT,
};

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSP: usize = 4;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R9: usize = 9;
const R15: usize = 15;

/// What the trampoline of a plain register hook puts between the title's `rsp` and the `rsp` it saves: the 0x80 byte frame
/// and the eleven registers pushed before `rsp` (`handlers::REGISTERS_FRAME`, `PUSHES_BEFORE_RSP`).
const PLAIN_SAVED_BELOW: u64 = 0x80 + 11 * 8;
/// The same for a hook that hands over vectors (frame 0x88).
const VECTOR_SAVED_BELOW: u64 = 0x88 + 11 * 8;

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

/// An encoder object as the hooks read it: `[E]` the command buffer.
fn encoder(command_buffer: u64) -> Vec<u64> {
    let mut object = vec![0u64; 0x40];
    object[0] = command_buffer;
    object
}

fn index_of(rva: u64) -> usize {
    SITES.iter().position(|site| site.rva == rva).unwrap_or_else(|| panic!("no site at {rva:#x}"))
}

fn run(local: &mut Local, rva: u64, regs: &[u64; 16]) -> Option<u32> {
    handle_index(local, index_of(rva), Regs::new(regs.as_ptr()), 5)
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

/// Memory that is never freed, for the keys of the process wide table: no other test can get the same address.
fn leaked(words: [u64; 4]) -> u64 {
    let leaked: &'static [u64; 4] = Box::leak(Box::new(words));
    leaked.as_ptr() as u64
}

// ---------------------------------------------------------------- the stack slots a site reads

#[test]
fn drawlayer_third_only_the_toolkit_entry_b_and_the_depth_constructor_read_stack_slots_and_where() {
    for site in SITES.iter() {
        let expected = match site.rva {
            // `+1d24b00`: `mov r15d,[rbp+0x10]` and `mov esi,[rbp+0x18]` are `[rsp+8]` and `[rsp+0x10]` at its entry.
            0x1d24b00 => (2, 8),
            // `+90245b`: after three pushes, the eight slots the function reads are `[rsp+0x20]` to `[rsp+0x58]`.
            0x90245b => (8, 0x20),
            // `+1d21410` reads no `[rbp+n]` above 8 and no `[rsp+n]` in its whole body (up to its `ret` at `+1d216ff`).
            _ => (0, 0),
        };
        assert_eq!(sites::stack_args_of(site), expected, "{:#x}", site.rva);
    }
    // The toolkit entries keep their slot in the low bit: entry b is slot 1 and still reads two stack slots.
    assert_eq!(SITES[index_of(0x1d24b00)].detail & 1, 1);
    assert_eq!(SITES[index_of(0x1d21410)].detail & 1, 0);
    // A sampler store's displacement is in the low sixteen bits and must not read as a stack slot count.
    let store = SITES.iter().find(|site| site.hook == Hook::Sampler && site.detail & 0x300 != 0).unwrap();
    assert_eq!(sites::stack_args_of(store), (0, 0));
}

#[test]
fn drawlayer_third_the_trampolines_saved_rsp_gives_back_the_titles_rsp_for_both_hook_kinds() {
    let bank = bank_with(&[(RSP, 0x7000)]);
    assert_eq!(Regs::new(bank.as_ptr()).guest_rsp(), Some(0x7000 + PLAIN_SAVED_BELOW));
    let vectors = [[0u8; 16]; 8];
    assert_eq!(Regs::with_vectors(bank.as_ptr(), vectors.as_ptr()).guest_rsp(), Some(0x7000 + VECTOR_SAVED_BELOW));
    // A bank with no stack pointer is a made-up bank: no slot is read.
    let empty = bank_with(&[]);
    assert_eq!(Regs::new(empty.as_ptr()).guest_rsp(), None);
}

// ---------------------------------------------------------------- the toolkit entry's stack arguments

/// A title stack at a function's first instruction: the return address, then the stack arguments.
fn entry_stack(first: u64, second: u64) -> Vec<u64> {
    vec![0x7ff6_0000_1234, first, second, 0xdead_beef]
}

fn toolkit_bank(stack: &[u64], base: u64) -> [u64; 16] {
    let title_rsp = stack.as_ptr() as u64;
    bank_with(&[
        (RDI, base + 1), (RSI, base + 2), (RDX, base + 3), (RCX, base + 4), (R8, base + 5), (R9, base + 6),
        (RSP, title_rsp - PLAIN_SAVED_BELOW),
    ])
}

#[test]
fn drawlayer_third_the_toolkit_entry_reads_its_two_stack_arguments_at_entry_and_records_them_raw() {
    let mut local = fresh();
    // The upper halves are whatever the caller left: the function reads the low dwords, the record keeps the qwords.
    let stack = entry_stack(0xdead_0000_0000_0007, 0xbeef_0000_0000_0009);
    assert_eq!(run(&mut local, 0x1d24b00, &toolkit_bank(&stack, 10)), None);
    run(&mut local, 0x1d2500d, &bank_with(&[(RDI, 0xCB1), (RSI, 2)]));
    let draw = bank_with(&[(RDI, 0xCB1), (RSI, 6), (RDX, 0x2000_0000_0000_0005)]);
    assert_eq!(run(&mut local, 0x1d25029, &draw), Some(0));
    let record = drained(&local).pop().unwrap();
    let toolkit = record.extra.toolkit;
    assert_eq!(toolkit.regs, [11, 12, 13, 14, 15, 16]);
    assert_eq!((toolkit.stack_count, toolkit.stack_read), (2, true));
    assert_eq!(toolkit.stack, [0xdead_0000_0000_0007, 0xbeef_0000_0000_0009]);
    // The two values the function compares (`mov r15d,[rbp+0x10]`, `mov esi,[rbp+0x18]`).
    assert_eq!((toolkit.stack[0] as u32, toolkit.stack[1] as u32), (7, 9));
}

#[test]
fn drawlayer_third_the_other_toolkit_entry_has_no_stack_argument_and_reads_no_stack() {
    let mut local = fresh();
    // Even with a stack pointer in the bank, a function that reads none gets none read.
    let stack = entry_stack(0x1111, 0x2222);
    assert_eq!(run(&mut local, 0x1d21410, &toolkit_bank(&stack, 20)), None);
    run(&mut local, 0x1d2163d, &bank_with(&[(RDI, 0xCB2), (RSI, 4)]));
    let draw = bank_with(&[(RDI, 0xCB2), (RSI, 3), (RDX, 0x2000_0000_0000_0005)]);
    run(&mut local, 0x1d21659, &draw);
    let toolkit = drained(&local).pop().unwrap().extra.toolkit;
    assert_eq!(toolkit.regs, [21, 22, 23, 24, 25, 26]);
    assert_eq!((toolkit.stack_count, toolkit.stack_read, toolkit.stack), (0, false, [0, 0]));
}

#[test]
fn drawlayer_third_a_toolkit_entry_with_no_stack_pointer_names_its_slots_unread() {
    let mut local = fresh();
    let regs = bank_with(&[(RDI, 31)]);
    run(&mut local, 0x1d24b00, &regs);
    run(&mut local, 0x1d2500d, &bank_with(&[(RDI, 0xCB3), (RSI, 1)]));
    run(&mut local, 0x1d25029, &bank_with(&[(RDI, 0xCB3), (RSI, 6), (RDX, 5)]));
    let toolkit = drained(&local).pop().unwrap().extra.toolkit;
    assert_eq!((toolkit.seen, toolkit.stack_count, toolkit.stack_read, toolkit.stack), (true, 2, false, [0, 0]));
    assert_eq!(toolkit.regs[0], 31);
}

// ---------------------------------------------------------------- the depth constructor's stack arguments and join

#[test]
fn drawlayer_third_the_depth_constructor_records_its_eight_stack_arguments_and_the_setter_joins_them() {
    let mut local = fresh();
    let object = encoder(0xE1);
    let e = object.as_ptr() as u64;
    // The slots at `[rsp+0x20]` to `[rsp+0x58]` of the hooked instruction; the four qwords below are the pushes.
    let mut stack = vec![0u64; 12];
    for k in 0..8u64 {
        stack[4 + k as usize] = 0xaaaa_0000_0000_0100 + k;
    }
    stack[4 + 6] = 0xffff_ffff_ffff_ff05; // read as a byte (`movzx esi, byte [rsp+0x50]`)
    let output = leaked([1, 2, 3, 4]);
    let ctor = bank_with(&[
        (RDI, output), (RDX, 0xaaaa_0000_0000_0001), (RCX, 2), (R8, 3), (R9, 4),
        (RSP, stack.as_ptr() as u64 - PLAIN_SAVED_BELOW),
    ]);
    assert_eq!(run(&mut local, 0x90245b, &ctor), None);

    let request = bank_with(&[(RDI, e), (RSI, output), (RDX, 0x80)]);
    handle(&mut local, Hook::Depth, Regs::new(request.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xE1);
    assert_eq!(state.have & DEPTH_INPUTS, DEPTH_INPUTS);
    let inputs = state.view.depth_inputs.expect("joined by the output address");
    assert_eq!((inputs.output, inputs.selectors), (output, [1, 2, 3, 4]));
    assert!(inputs.stack_read);
    assert_eq!(inputs.stack[..], stack[4..12]);
    assert_eq!(inputs.stack_values(), [0x100, 0x101, 0x102, 0x103, 0x104, 0x105, 0x05, 0x107]);
}

#[test]
fn drawlayer_third_the_depth_join_survives_more_constructor_calls_than_any_ring_and_the_newest_call_wins() {
    let mut local = fresh();
    let object = encoder(0xE2);
    let e = object.as_ptr() as u64;
    let outputs: Vec<u64> = (0..40u64).map(|n| leaked([n, 0, 0, 0])).collect();
    for (n, &output) in outputs.iter().enumerate() {
        let ctor = bank_with(&[(RDI, output), (RDX, n as u64), (RCX, 0), (R8, 0), (R9, 0)]);
        run(&mut local, 0x90245b, &ctor);
    }
    // A later call that rebuilds the preset at the same address replaces the earlier one: memory holds the newest.
    let again = bank_with(&[(RDI, outputs[3]), (RDX, 99), (RCX, 0), (R8, 0), (R9, 0)]);
    run(&mut local, 0x90245b, &again);
    for (n, expected) in [(0usize, 0u32), (3, 99), (39, 39)] {
        let request = bank_with(&[(RDI, e), (RSI, outputs[n]), (RDX, 0)]);
        handle(&mut local, Hook::Depth, Regs::new(request.as_ptr()), 5);
        let inputs = state_of(&mut local, e, 0xE2).view.depth_inputs.expect("joined");
        assert_eq!(inputs.selectors[0], expected, "preset {n}");
    }
}

// ---------------------------------------------------------------- the raster join

/// A raster constructor call as the two hooks see it: the entry (`esi` mode, `edx` cull, the floats in `xmm0.l0` and
/// `xmm1.l0`) and the return (`rax` the low dword, `rdx` the high dword already shifted up).
fn raster_ctor(local: &mut Local, mode: u32, cull: u32, bias: [u32; 2], word: u64) {
    let mut vectors = [[0u8; 16]; 8];
    vectors[0] = lanes([bias[0], 0x1111, 0, 0]);
    vectors[1] = lanes([bias[1], 0x2222, 0, 0]);
    let entry = bank_with(&[(RSI, 0xcccc_0000_0000_0000 | u64::from(mode)), (RDX, 0xdddd_0000_0000_0000 | u64::from(cull))]);
    assert_eq!(run_vectors(local, 0x902357, &entry, &vectors), None);
    let ret = bank_with(&[(RAX, word & 0xffff_ffff), (RDX, word & !0xffff_ffff)]);
    assert_eq!(run(local, 0x9023b9, &ret), None);
}

/// The request the title states for a preset: the word, then the two floats negated.
fn raster_request(word: u64, bias: [u32; 2]) -> Vec<u64> {
    vec![word, u64::from(bias[0] ^ 0x8000_0000) | (u64::from(bias[1] ^ 0x8000_0000) << 32)]
}

fn state_the_raster_request(local: &mut Local, e: u64, command_buffer: u64, request: &[u64]) -> State {
    let regs = bank_with(&[(RDI, e), (RSI, request.as_ptr() as u64)]);
    handle(local, Hook::Raster, Regs::new(regs.as_ptr()), 5);
    state_of(local, e, command_buffer)
}

#[test]
fn drawlayer_third_two_raster_presets_with_equal_bias_bits_each_join_their_own_constructor_call() {
    let mut local = fresh();
    let object = encoder(0xE3);
    let e = object.as_ptr() as u64;
    // The common case: no bias at all, so every preset has the same bias bits. Only the word tells them apart.
    let (w1, w2) = (0x0100_1808_0300_0001u64, 0x0100_1808_0300_0002u64);
    raster_ctor(&mut local, 1, 0, [0, 0], w1);
    raster_ctor(&mut local, 2, 3, [0, 0], w2);

    let first = state_the_raster_request(&mut local, e, 0xE3, &raster_request(w1, [0, 0]));
    let inputs = first.view.raster_inputs.expect("joined");
    assert_eq!((inputs.mode, inputs.cull, inputs.word, inputs.ambiguous), (1, 0, w1, false));
    let second = state_the_raster_request(&mut local, e, 0xE3, &raster_request(w2, [0, 0]));
    let inputs = second.view.raster_inputs.expect("joined");
    assert_eq!((inputs.mode, inputs.cull, inputs.word, inputs.ambiguous), (2, 3, w2, false));
    assert_eq!(second.have & RASTER_INPUTS, RASTER_INPUTS);
}

#[test]
fn drawlayer_third_a_raster_request_nobody_built_joins_nothing_and_clears_an_older_join() {
    let mut local = fresh();
    let object = encoder(0xE4);
    let e = object.as_ptr() as u64;
    let word = 0x0100_1808_0400_0001u64;
    raster_ctor(&mut local, 5, 6, [0x3f80_0000, 0], word);
    let joined = state_the_raster_request(&mut local, e, 0xE4, &raster_request(word, [0x3f80_0000, 0]));
    assert!(joined.view.raster_inputs.is_some());
    // Same word, other bias: not the same preset.
    let other = state_the_raster_request(&mut local, e, 0xE4, &raster_request(word, [0x4000_0000, 0]));
    assert_eq!((other.view.raster_inputs, other.have & RASTER_INPUTS), (None, 0));
    assert_eq!(other.raster.word, word, "the request's own words are still the ones kept");
}

#[test]
fn drawlayer_third_a_return_with_no_entry_and_an_entry_with_no_return_are_counted_never_matched() {
    let mut local = fresh();
    let object = encoder(0xE5);
    let e = object.as_ptr() as u64;
    let before = presets::stats().raster_unpaired;
    // A return hook with no entry before it on this thread.
    let lone = 0x0100_1808_0500_0001u64;
    let ret = bank_with(&[(RAX, lone & 0xffff_ffff), (RDX, lone & !0xffff_ffff)]);
    run(&mut local, 0x9023b9, &ret);
    // Two entries with one return: the first entry is counted unpaired, the second is the one the return pairs with.
    let mut vectors = [[0u8; 16]; 8];
    vectors[0] = lanes([0, 0, 0, 0]);
    vectors[1] = lanes([0, 0, 0, 0]);
    run_vectors(&mut local, 0x902357, &bank_with(&[(RSI, 1), (RDX, 1)]), &vectors);
    run_vectors(&mut local, 0x902357, &bank_with(&[(RSI, 7), (RDX, 8)]), &vectors);
    let word = 0x0100_1808_0500_0002u64;
    run(&mut local, 0x9023b9, &bank_with(&[(RAX, word & 0xffff_ffff), (RDX, word & !0xffff_ffff)]));
    assert!(presets::stats().raster_unpaired >= before + 2);
    let joined = state_the_raster_request(&mut local, e, 0xE5, &raster_request(word, [0, 0]));
    let inputs = joined.view.raster_inputs.expect("joined");
    assert_eq!((inputs.mode, inputs.cull), (7, 8));
    // The lone return built nothing: nothing joins its word.
    let none = state_the_raster_request(&mut local, e, 0xE5, &raster_request(lone, [0, 0]));
    assert_eq!(none.view.raster_inputs, None);
}

#[test]
fn drawlayer_third_the_presets_table_marks_a_preset_two_input_pairs_built_and_keeps_the_newest() {
    let mut table = Presets::new();
    let call = |mode, cull| RasterInputs { mode, cull, bias: [0, 0], ..RasterInputs::default() };
    table.note_raster(0xA0, call(1, 2));
    assert_eq!(table.raster_for(0xA0, [0x8000_0000, 0x8000_0000]).map(|i| (i.mode, i.cull, i.ambiguous)), Some((1, 2, false)));
    // The same call again says the same thing: not ambiguous.
    table.note_raster(0xA0, call(1, 2));
    assert_eq!(table.raster_for(0xA0, [0x8000_0000, 0x8000_0000]).map(|i| i.ambiguous), Some(false));
    // Another input pair with the same returned content: ambiguous, newest inputs kept, counted once.
    table.note_raster(0xA0, call(3, 2));
    let inputs = table.raster_for(0xA0, [0x8000_0000, 0x8000_0000]).unwrap();
    assert_eq!((inputs.mode, inputs.cull, inputs.word, inputs.ambiguous), (3, 2, 0xA0, true));
    table.note_raster(0xA0, call(3, 2));
    assert!(table.raster_for(0xA0, [0x8000_0000, 0x8000_0000]).unwrap().ambiguous, "stays marked");
    assert_eq!(table.stats(), PresetStats { raster_calls: 4, raster_ambiguous: 1, ..PresetStats::default() });
    // Another word is another preset; the bias bits are part of the key.
    assert_eq!(table.raster_for(0xA1, [0x8000_0000, 0x8000_0000]), None);
    assert_eq!(table.raster_for(0xA0, [0x8000_0001, 0x8000_0000]), None);
}

#[test]
fn drawlayer_third_a_full_table_keeps_what_it_has_and_counts_what_it_drops() {
    let mut table = Presets::new();
    for n in 0..RASTER_CAP as u64 + 5 {
        table.note_raster(n, RasterInputs::default());
    }
    assert_eq!(table.stats().raster_dropped, 5);
    assert!(table.raster_for(0, [0x8000_0000, 0x8000_0000]).is_some());
    assert!(table.raster_for(RASTER_CAP as u64, [0x8000_0000, 0x8000_0000]).is_none());
    // A call that changes a known preset still lands in a full table.
    table.note_raster(7, RasterInputs { mode: 9, ..RasterInputs::default() });
    assert_eq!(table.raster_for(7, [0x8000_0000, 0x8000_0000]).map(|i| i.mode), Some(9));
    assert_eq!(table.stats().raster_dropped, 5);

    for n in 0..DEPTH_CAP as u64 + 3 {
        table.note_depth(DepthInputs { output: 0x1000 + n * 0x40, ..DepthInputs::default() });
    }
    assert_eq!(table.stats().depth_dropped, 3);
    assert!(table.depth_for(0x1000).is_some());
    assert!(table.depth_for(0x1000 + DEPTH_CAP as u64 * 0x40).is_none());
    table.note_depth(DepthInputs { output: 0x1000, selectors: [5, 0, 0, 0], ..DepthInputs::default() });
    assert_eq!(table.depth_for(0x1000).map(|i| i.selectors[0]), Some(5));
    assert_eq!(table.stats().depth_dropped, 3);
}

// ---------------------------------------------------------------- the scissor template, read every time

fn template_with(dword1: u32, dword3: u32) -> Vec<u8> {
    let mut template = vec![0u8; 16];
    template[4..8].copy_from_slice(&dword1.to_le_bytes());
    template[12..16].copy_from_slice(&dword3.to_le_bytes());
    template
}

fn override_object(rect: [u32; 4]) -> Vec<u8> {
    let mut object = vec![0u8; 0x80];
    for (i, value) in rect.into_iter().enumerate() {
        object[0x3c + i * 4..0x40 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    object
}

#[test]
fn drawlayer_third_the_scissor_template_is_read_at_every_hook_so_a_change_after_the_first_read_shows() {
    let mut template = template_with(0x8000_0000, 0x8000_8000);
    let _at = TemplateAt::set(template.as_ptr() as u64);
    let mut local = fresh();
    let object = encoder(0xE6);
    let e = object.as_ptr() as u64;
    let overrides = override_object([10, 20, 30, 40]);
    let regs = bank_with(&[(R15, e), (RAX, overrides.as_ptr() as u64)]);
    run(&mut local, 0x992fdf, &regs);
    let scissor = state_of(&mut local, e, 0xE6).view.scissor;
    assert_eq!((scissor.flags, scissor.flags_read), ([0x8000_0000, 0x8000_8000], true));

    // The title's registry loader wrote the template again (it cannot, once it has run, but a read each time does not
    // depend on that): the next hook sees the new words.
    template[4..8].copy_from_slice(&0u32.to_le_bytes());
    template[12..16].copy_from_slice(&0x0000_8000u32.to_le_bytes());
    run(&mut local, 0x992fdf, &regs);
    let scissor = state_of(&mut local, e, 0xE6).view.scissor;
    assert_eq!(scissor.flags, [0, 0x0000_8000]);
    // Only the top bits (`0x80008000`) are the template's contribution; the other bits of the dwords are not.
    template[4..8].copy_from_slice(&0x7fff_7fffu32.to_le_bytes());
    run(&mut local, 0x992fdf, &regs);
    assert_eq!(state_of(&mut local, e, 0xE6).view.scissor.flags[0], 0);
}

#[test]
fn drawlayer_third_the_viewport_setter_records_the_templates_top_bits_too_and_nothing_else_changes() {
    let mut local = fresh();
    let object = encoder(0xE7);
    let e = object.as_ptr() as u64;
    let rect = bank_with(&[(RDI, e), (RSI, 1), (RDX, 2), (RCX, 640), (R8, 360)]);

    // No template known (no title base, a made-up test): the viewport records its rectangle, the flags stay unread.
    handle(&mut local, Hook::Viewport, Regs::new(rect.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xE7);
    assert_eq!((state.viewport.rect, state.view.scissor.writer, state.view.scissor.rect), ([1, 2, 640, 360], ScissorWriter::Viewport, [1, 2, 640, 360]));
    assert_eq!((state.view.scissor.flags, state.view.scissor.flags_read), ([0, 0], false));
    assert_eq!(state.have, VIEWPORT);

    let mut template = template_with(0x8000_1234, 0x0000_8000);
    let _at = TemplateAt::set(template.as_ptr() as u64);
    handle(&mut local, Hook::Viewport, Regs::new(rect.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xE7);
    assert_eq!((state.view.scissor.flags, state.view.scissor.flags_read), ([0x8000_0000, 0x0000_8000], true));
    assert_eq!((state.viewport.rect, state.have), ([1, 2, 640, 360], VIEWPORT), "the rectangle is what it was");
    // Read again each time.
    template[12..16].copy_from_slice(&0x8000_8000u32.to_le_bytes());
    handle(&mut local, Hook::Viewport, Regs::new(rect.as_ptr()), 5);
    assert_eq!(state_of(&mut local, e, 0xE7).view.scissor.flags, [0x8000_0000, 0x8000_8000]);
}

#[test]
fn drawlayer_third_a_clip_push_reads_the_template_each_time_too() {
    let mut template = template_with(0x8000_0000, 0x8000_8000);
    let _at = TemplateAt::set(template.as_ptr() as u64);
    let mut local = fresh();
    let object = encoder(0xE8);
    let e = object.as_ptr() as u64;
    let mut owner = vec![0u8; 0x200];
    let entries = vec![0u32; 8];
    let begin = entries.as_ptr() as u64;
    owner[0x1e8..0x1f0].copy_from_slice(&begin.to_le_bytes());
    owner[0x1f0..0x1f8].copy_from_slice(&begin.to_le_bytes());
    let holder = vec![e];
    let push = bank_with(&[
        (RDI, owner.as_ptr() as u64), (RSI, 1), (RCX, 5), (RDX, 2), (R8, 6), (R9, holder.as_ptr() as u64),
    ]);
    run(&mut local, 0xddb750, &push);
    assert_eq!(state_of(&mut local, e, 0xE8).view.scissor.flags, [0x8000_0000, 0x8000_8000]);
    template[4..8].copy_from_slice(&0u32.to_le_bytes());
    run(&mut local, 0xddb750, &push);
    assert_eq!(state_of(&mut local, e, 0xE8).view.scissor.flags, [0, 0x8000_8000]);
}

// ---------------------------------------------------------------- the alternate viewport's extent word

fn alternate_with(word: u32, flag: u8) -> (Vec<u8>, [u64; 16], Vec<u64>) {
    let object = encoder(0xE9);
    let e = object.as_ptr() as u64;
    let mut owner = vec![0u8; 0x300];
    owner[0x250..0x254].copy_from_slice(&word.to_le_bytes());
    owner[0x1e3] = flag;
    let regs = bank_with(&[(RDI, e), (RSI, owner.as_ptr() as u64)]);
    (owner, regs, object)
}

#[test]
fn drawlayer_third_the_alternate_viewport_keeps_the_raw_extent_word_and_the_four_bits_the_title_ignores() {
    // Bits 14 and 15 of the width half and 30 and 31 of the height half: the title's `and 0x3fff` and its 14 bit `bextr`
    // drop them, so the extent is the title's own and the bits are recorded raw beside it.
    let word = (719u32 << 16) | 1279 | ALTERNATE_IGNORED_BITS;
    let (_owner, regs, object) = alternate_with(word, 0x20);
    let e = object.as_ptr() as u64;
    let mut local = fresh();
    run(&mut local, 0x913f10, &regs);
    let state = state_of(&mut local, e, 0xE9);
    assert_eq!(state.viewport.rect, [0, 0, 1280, 720], "the extent is the title's, without the four bits");
    assert_eq!(state.viewport.alternate_word, Some(word));
    assert_eq!(state.viewport.alternate_ignored(), ALTERNATE_IGNORED_BITS);
    assert_eq!(state.have, VIEWPORT | ALT_VIEWPORT);

    // Each of the four bits alone: recorded, and the extent is unchanged by it.
    for bit in [14u32, 15, 30, 31] {
        let word = (719u32 << 16) | 1279 | (1 << bit);
        let (_owner, regs, object) = alternate_with(word, 0x20);
        let e = object.as_ptr() as u64;
        let mut local = fresh();
        run(&mut local, 0x913f10, &regs);
        let state = state_of(&mut local, e, 0xE9);
        assert_eq!(state.viewport.rect, [0, 0, 1280, 720], "bit {bit}");
        assert_eq!(state.viewport.alternate_ignored(), 1 << bit, "bit {bit}");
    }
}

#[test]
fn drawlayer_third_an_alternate_viewport_without_the_ignored_bits_is_what_it_was_and_a_declined_one_records_nothing() {
    let word = (719u32 << 16) | 1279;
    let (_owner, regs, object) = alternate_with(word, 0x20);
    let e = object.as_ptr() as u64;
    let mut local = fresh();
    run(&mut local, 0x913f10, &regs);
    let state = state_of(&mut local, e, 0xE9);
    assert_eq!((state.viewport.rect, state.viewport.alternate), ([0, 0, 1280, 720], true));
    assert_eq!((state.viewport.alternate_word, state.viewport.alternate_ignored()), (Some(word), 0));

    // The owner's flag byte declines (bit 5 clear): the title's function does nothing and so does the hook.
    let (_owner, regs, object) = alternate_with(0xffff_ffff, 0x1f);
    let e = object.as_ptr() as u64;
    let mut local = fresh();
    run(&mut local, 0x913f10, &regs);
    let state = state_of(&mut local, e, 0xE9);
    assert_eq!((state.have, state.viewport), (0, Viewport::default()));

    // The rectangle setter after an alternate one drops the raw word: it is the alternate viewport's fact.
    let (_owner, alt, object) = alternate_with(word, 0x20);
    let e = object.as_ptr() as u64;
    let mut local = fresh();
    run(&mut local, 0x913f10, &alt);
    let rect = bank_with(&[(RDI, e), (RSI, 0), (RDX, 0), (RCX, 640), (R8, 360)]);
    handle(&mut local, Hook::Viewport, Regs::new(rect.as_ptr()), 5);
    let state = state_of(&mut local, e, 0xE9);
    assert_eq!((state.viewport.alternate, state.viewport.alternate_word), (false, None));
}

// ---------------------------------------------------------------- the new site

#[test]
fn drawlayer_third_the_raster_constructors_return_hook_is_one_plain_state_group_site_that_reads_no_vector() {
    let site = &SITES[index_of(0x9023b9)];
    assert_eq!((site.hook, site.group, site.replay, site.len, site.xmm), (Hook::RasterCtorReturn, Group::State, Replay::Plain, 7, 0));
    // Its span ends where the `ret` begins: `vxorps xmm0,xmm0,xmm1; or rax,rdx` and then `ret` at +9023c0.
    assert_eq!(site.rva + site.len as u64, 0x9023c0);
    // The entry hook is the only other raster constructor site, and it is the one that reads the two bias lanes.
    assert_eq!(SITES[index_of(0x902357)].xmm, 0b11);
    assert_eq!(SITES.iter().filter(|site| site.xmm != 0).count(), 2);
}

#[test]
fn drawlayer_third_the_presets_line_names_every_counter_and_the_total_tells_when_one_moved() {
    let stats = PresetStats { raster_calls: 27, raster_unpaired: 1, raster_ambiguous: 2, raster_dropped: 3, depth_calls: 27, depth_dropped: 4 };
    assert_eq!(
        stats.text(),
        "NFRAME LIVE drawlayer presets raster_calls=27 raster_unpaired=1 raster_ambiguous=2 raster_dropped=3 depth_calls=27 depth_dropped=4"
    );
    assert_eq!(stats.total(), 64);
    assert_eq!(PresetStats::default().total(), 0);
}
