//! Tests of the feed (the join of a record to its packet) and the register answers (unit FW, owner G488). Made-up records, packets
//! and register files: no title, no GPU. Filters: `feed_tests` (all), `feed_` (the join), `answer_` (the register answers and the carry).

use std::sync::Arc;

use super::answer::{self, reason, Unanswered};
use super::feed::{self, Feed, NAMES, PACKET_CAP, PER_PACKET};
use super::state::{DrawKind, DrawRecord, State};
use crate::gpu::native_frame::regs::regvalid::{self, REGISTER_UNWRITTEN};
use crate::gpu::native_frame::regs::{Regs, Space, CTX_BASE};
use crate::hle::libs::agc_cmd::op;

const CB: u64 = 0x7f00_1000;

fn record(kind: DrawKind, order: u64, count: u32, first: u32, offset: u32) -> Arc<DrawRecord> {
    let mut record = DrawRecord::new(order, 9, 3, kind, 0x5000, CB, 4, first, count, 1, &State::default());
    record.extra.offset = offset;
    Arc::new(record)
}

fn auto(order: u64, count: u32) -> Arc<DrawRecord> {
    record(DrawKind::Auto, order, count, 0, 0)
}

/// The nonzero counters by name.
fn counts(feed: &Feed) -> std::collections::BTreeMap<&'static str, u64> {
    NAMES.iter().copied().zip(feed.counts()).filter(|(_, count)| *count != 0).collect()
}

fn expect(pairs: &[(&'static str, u64)]) -> std::collections::BTreeMap<&'static str, u64> {
    pairs.iter().copied().collect()
}

/// The hook states a record, the import writes its packet, the reader decodes it: they join, and the table is left empty.
#[test]
fn feed_hook_import_reader_join() {
    let feed = Feed::new();
    feed.bind(Some(auto(1, 6)), 0x2000, CB, 0, 6, 0);
    assert_eq!(feed.held(), 1);
    let taken = feed.take(0x2000, op::DRAW_INDEX_AUTO, &[6, 2]).expect("the record of the packet");
    assert_eq!((taken.order, taken.count, taken.kind), (1, 6, DrawKind::Auto));
    assert_eq!(counts(&feed), expect(&[("bound", 1), ("taken", 1)]));
    assert_eq!(feed.held(), 0);
}

/// An import with no record behind it (a draw the hooks did not see) is counted and binds nothing.
#[test]
fn feed_import_without_record_is_counted() {
    let feed = Feed::new();
    feed.bind(None, 0x2000, CB, 0, 6, 0);
    assert_eq!(counts(&feed), expect(&[("import_without_record", 1)]));
    assert_eq!(feed.held(), 0);
    assert!(feed.take(0x2000, op::DRAW_INDEX_AUTO, &[6, 2]).is_none());
    assert_eq!(feed.counts()[6], 1, "the packet had no record");
}

/// A record whose command buffer, guard or arguments are not the import's is not bound, whatever else matches.
#[test]
fn feed_a_record_that_is_not_the_imports_is_a_bind_mismatch() {
    let feed = Feed::new();
    feed.bind(Some(auto(1, 6)), 0x2000, CB + 0x40, 0, 6, 0);
    feed.bind(Some(auto(2, 6)), 0x2000, CB, 2, 6, 0);
    feed.bind(Some(auto(3, 6)), 0x2000, CB, 0, 7, 0);
    feed.bind(Some(auto(4, 6)), 0, CB, 0, 6, 0);
    feed.bind(Some(record(DrawKind::IndexOffset, 5, 12, 30, 0)), 0x2000, CB, 2, 12, 31);
    feed.bind(Some(record(DrawKind::Indirect, 6, 0, 0, 64)), 0x2000, CB, 3, 0, 32);
    assert_eq!(counts(&feed), expect(&[("bind_mismatch", 6)]));
    assert_eq!(feed.held(), 0, "nothing was bound");
}

/// Packet memory is reused: two records bound at one packet are taken oldest first, and the second bind is counted `rebound`.
#[test]
fn feed_two_binds_at_one_packet_are_taken_oldest_first() {
    let feed = Feed::new();
    feed.bind(Some(auto(1, 6)), 0x2000, CB, 0, 6, 0);
    feed.bind(Some(auto(2, 6)), 0x2000, CB, 0, 6, 0);
    assert_eq!(feed.counts()[3], 1, "rebound");
    assert_eq!(feed.take(0x2000, op::DRAW_INDEX_AUTO, &[6, 2]).map(|r| r.order), Some(1));
    assert_eq!(feed.take(0x2000, op::DRAW_INDEX_AUTO, &[6, 2]).map(|r| r.order), Some(2));
    assert!(feed.take(0x2000, op::DRAW_INDEX_AUTO, &[6, 2]).is_none());
}

/// A packet decoded with another count or another opcode than the record's is not its record: counted, and the record is gone.
#[test]
fn feed_a_packet_with_other_arguments_is_a_take_mismatch() {
    let feed = Feed::new();
    feed.bind(Some(auto(1, 6)), 0x2000, CB, 0, 6, 0);
    assert!(feed.take(0x2000, op::DRAW_INDEX_AUTO, &[7, 2]).is_none());
    feed.bind(Some(auto(2, 6)), 0x2100, CB, 0, 6, 0);
    assert!(feed.take(0x2100, op::DRAW_INDEX_OFFSET_2, &[6, 2]).is_none());
    assert_eq!(feed.counts()[7], 2, "take_mismatch");
    assert_eq!(feed.held(), 0);
}

/// The fifth record at a packet pushes the oldest out, counted `stale`; the newest four stay in order.
#[test]
fn feed_more_than_four_records_at_a_packet_drop_the_oldest_as_stale() {
    let feed = Feed::new();
    for order in 1..=(PER_PACKET as u64 + 1) {
        feed.bind(Some(auto(order, 6)), 0x2000, CB, 0, 6, 0);
    }
    assert_eq!(feed.counts()[4], 1, "stale");
    assert_eq!(feed.take(0x2000, op::DRAW_INDEX_AUTO, &[6, 2]).map(|r| r.order), Some(2));
}

/// A full table is cleared and the records it held are counted `overflow`; the new one is kept.
#[test]
fn feed_a_full_table_is_cleared_and_counted_as_overflow() {
    let feed = Feed::new();
    let shared = auto(1, 6);
    for packet in 0..PACKET_CAP as u64 {
        feed.bind(Some(Arc::clone(&shared)), 0x10 + packet * 4, CB, 0, 6, 0);
    }
    assert_eq!(feed.held(), PACKET_CAP);
    feed.bind(Some(Arc::clone(&shared)), 0xdead_0000, CB, 0, 6, 0);
    assert_eq!(feed.counts()[8], PACKET_CAP as u64, "overflow");
    assert_eq!(feed.held(), 1);
}

/// Each kind joins through its own guard, opcode and payload dwords, and not through another kind's.
#[test]
fn feed_every_kind_joins_by_its_guard_opcode_and_payload() {
    // (kind, record count, first index, offset, guard, import count, import offset, opcode, payload)
    let rows: [(DrawKind, u32, u32, u32, usize, u32, u32, u32, [u32; 4]); 8] = [
        (DrawKind::Auto, 6, 0, 0, 0, 6, 0, op::DRAW_INDEX_AUTO, [6, 2, 0, 0]),
        (DrawKind::Rect, 3, 0, 0, 0, 3, 0, op::DRAW_INDEX_AUTO, [3, 2, 0, 0]),
        (DrawKind::ToolkitAuto, 4, 0, 0, 0, 4, 0, op::DRAW_INDEX_AUTO, [4, 2, 0, 0]),
        (DrawKind::IndexOffset, 12, 30, 0, 2, 12, 30, op::DRAW_INDEX_OFFSET_2, [42, 30, 12, 0]),
        (DrawKind::IndexOffsetInstanced, 12, 30, 0, 2, 12, 30, op::DRAW_INDEX_OFFSET_2, [42, 30, 12, 0]),
        (DrawKind::Indirect, 0, 0, 64, 3, 0, 64, op::DRAW_INDIRECT, [64, 0, 0, 0]),
        (DrawKind::IndexIndirect, 0, 0, 96, 6, 0, 96, op::DRAW_INDEX_INDIRECT, [96, 0, 0, 0]),
        (DrawKind::IndexIndirectMulti, 0, 0, 128, 5, 0, 128, op::DRAW_INDEX_INDIRECT_MULTI, [128, 0, 0, 0]),
    ];
    for (n, (kind, count, first, offset, guard, import_count, import_offset, opcode, payload)) in rows.into_iter().enumerate() {
        assert_eq!(feed::guard_of(kind), guard, "{kind:?}");
        let feed = Feed::new();
        feed.bind(Some(record(kind, n as u64, count, first, offset)), 0x3000, CB, guard, import_count, import_offset);
        let taken = feed.take(0x3000, opcode, &payload);
        assert_eq!(taken.map(|r| r.kind), Some(kind), "{kind:?} joins");
        // The other guards and another opcode do not join it.
        let wrong = Feed::new();
        wrong.bind(Some(record(kind, n as u64, count, first, offset)), 0x3000, CB, (guard + 1) % 8, import_count, import_offset);
        assert_eq!(wrong.counts()[2], 1, "{kind:?} bind_mismatch on another guard");
        let wrong = Feed::new();
        wrong.bind(Some(record(kind, n as u64, count, first, offset)), 0x3000, CB, guard, import_count, import_offset);
        assert!(wrong.take(0x3000, 0xff, &payload).is_none(), "{kind:?} take_mismatch on another opcode");
    }
}

/// The thread's pending record is the next import's, taken once: a second import with no new hook has none.
#[test]
fn feed_pend_is_taken_by_the_next_bind_once() {
    let pending = auto(77, 9);
    feed::pend(&pending);
    let before = feed::counts();
    feed::bind(0x7777_0000, CB, 0, 9, 0);
    feed::bind(0x7777_0040, CB, 0, 9, 0);
    let after = feed::counts();
    assert!(after[0] > before[0], "the first import bound the record");
    assert!(after[1] > before[1], "the second import had none");
    assert_eq!(feed::take(0x7777_0000, op::DRAW_INDEX_AUTO, &[9, 2]).map(|r| r.order), Some(77));
    assert!(feed::take(0x7777_0040, op::DRAW_INDEX_AUTO, &[9, 2]).is_none());
}

/// The per-flip line reports each counter's gain once, then nothing.
#[test]
fn feed_delta_reports_each_gain_once_and_the_line_names_every_counter() {
    let feed = Feed::new();
    feed.bind(Some(auto(1, 6)), 0x2000, CB, 0, 6, 0);
    assert_eq!(feed.delta()[0], 1);
    assert_eq!(feed.delta(), [0; 9]);
    let line = feed::line_text(12, &[1, 2, 3, 4, 5, 6, 7, 8, 9], "-", "DB_Z_INFO(record_states_no_targets)=2");
    for name in NAMES {
        assert!(line.contains(&format!("{name}=")), "{name}: {line}");
    }
    assert!(line.starts_with("NFRAME LIVE drawlayer feed flip=12 bound=1 import_without_record=2 bind_mismatch=3"), "{line}");
    assert!(line.contains("answered=- unanswered=DB_Z_INFO(record_states_no_targets)=2"), "{line}");
    assert_eq!(feed::named(&[1, 0, 0, 0, 0, 5, 0, 0, 0]), "bound=1,taken=5");
    assert_eq!(feed::named(&[0; 9]), "-");
}

/// Must change nothing with the layer off: the draw lane asks the feed only when the layer is installed, and the import calls it the
/// same way (one relaxed load); a table nothing bound into holds nothing.
#[test]
fn feed_the_draw_lane_asks_only_when_the_layer_is_installed() {
    let source = include_str!("../draw.rs").replace("\r\n", "\n");
    let at = source.find("fn draw(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {").expect("the live draw");
    let body = source.get(at..at + 1500).unwrap_or(&source[at..]);
    let installed = body.find("drawlayer::installed()").expect("guarded by installed()");
    let take = body.find("feed::take(").expect("takes the record");
    assert!(installed < take, "installed() is tested before the feed is asked");
    assert_eq!(Feed::new().held(), 0);
}

// -------------------------------------------------------------------------------------------------------------- index type

/// Every write of VGT_INDEX_TYPE the title makes goes through the two index type imports: the value the import noted last on the draw's command
/// buffer is the record's, whatever the encoder layer asked. A command buffer with no note gives none; another command buffer's note is not it.
#[test]
fn feed_index_type_the_last_write_on_the_command_buffer_is_the_records() {
    // The notes are per flip (`crate::gpu::FRAMES`), which other tests may advance: the sequence is run again from a fresh packet if it did.
    let mut seen = None;
    for attempt in 0..8u64 {
        let flip = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let this_cb = 0x7e57_1000 + attempt * 0x1000;
        let packet = 0x7e57_2000_0000 + attempt * 0x100;
        let pending = DrawRecord::new(5, 9, 3, DrawKind::Auto, 0x5000, this_cb, 4, 0, 6, 1, &State::default());
        feed::note_index_type(this_cb + 0x100, 0x1111);
        let other = feed::index_type_of(this_cb);
        feed::pend(&pending);
        feed::bind(packet, this_cb, 0, 6, 0);
        let none = feed::take(packet, op::DRAW_INDEX_AUTO, &[6, 2]).map(|r| r.index_type);

        feed::note_index_type(this_cb, 0x0001);
        feed::note_index_type(this_cb, 0x4001);
        let last = feed::index_type_of(this_cb);
        feed::pend(&pending);
        feed::bind(packet + 0x40, this_cb, 0, 6, 0);
        let some = feed::take(packet + 0x40, op::DRAW_INDEX_AUTO, &[6, 2]).map(|r| r.index_type);
        if crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed) == flip {
            seen = Some((other, none, last, some));
            break;
        }
    }
    let (other, none, last, some) = seen.expect("the flip counter held still for one attempt");
    assert_eq!(other, None, "another command buffer's note is not this one's");
    assert_eq!(none, Some(None), "no note: the record states no index type");
    assert_eq!(last, Some(0x4001), "the last write wins");
    assert_eq!(some, Some(Some(0x4001)), "the join attaches it to the record");
}

// ------------------------------------------------------------------------------------------------------------------ answers

fn viewport_record(state: State) -> DrawRecord {
    DrawRecord::new(1, 1, 1, DrawKind::Auto, 0x5000, CB, 4, 0, 3, 1, &state)
}

fn bits(value: f32) -> u32 {
    value.to_bits()
}

fn viewport_state(x1: i32, y1: i32) -> State {
    let mut state = State::default();
    state.set_viewport(0, 0, x1, y1);
    state.note_viewport_flags(Some([0x8000_0000, 0x0000_8000]));
    state
}

/// A register the record states is answered by its table row, by name, with the title's own value (the values are the `pairs_` tests').
#[test]
fn answer_the_registers_the_record_states_come_from_its_pairs() {
    let record = viewport_record(viewport_state(1920, 1080));
    let value = |name: &str| answer::mapped(&record, name).map(|m| (m.address, m.value));
    assert_eq!(value("PA_CL_VPORT_XSCALE"), Ok((0x2843c, bits(960.0))));
    assert_eq!(value("PA_CL_VPORT_YSCALE"), Ok((0x28444, bits(-540.0))), "stated: the title builds it, the sign is its own");
    assert_eq!(value("PA_CL_VPORT_XOFFSET"), Ok((0x28440, bits(960.0))));
    assert_eq!(value("PA_CL_VPORT_YOFFSET"), Ok((0x28448, bits(540.0))));
    assert_eq!(value("PA_CL_VPORT_ZSCALE"), Ok((0x2844c, 0x3f80_0000)));
    assert_eq!(value("PA_CL_VPORT_ZOFFSET"), Ok((0x28450, 0)));
    assert_eq!(value("PA_SC_VPORT_ZMIN_0"), Ok((0x282d0, 0)), "stated: the builder writes 0.0");
    assert_eq!(value("PA_SC_VPORT_ZMAX_0"), Ok((0x282d4, bits(1.0))), "stated: the builder writes 1.0");
    assert_eq!(value("PA_SC_VPORT_SCISSOR_0_TL"), Ok((0x28250, 0x8000_0000)));
    assert_eq!(value("PA_SC_VPORT_SCISSOR_0_BR"), Ok((0x28254, 0x0438_8780)));
    assert_eq!(value("PA_CL_VTE_CNTL"), Ok((0x28818, 0x43f)));
}

/// Must change nothing: a record that states no viewport answers none of its registers and names why.
#[test]
fn answer_a_record_without_a_viewport_states_none() {
    let record = viewport_record(State::default());
    for name in ["PA_CL_VPORT_XSCALE", "PA_CL_VPORT_YSCALE", "PA_CL_VPORT_ZSCALE", "PA_SC_VPORT_ZMIN_0", "PA_SC_VPORT_SCISSOR_0_TL", "PA_CL_VTE_CNTL"] {
        assert_eq!(answer::mapped(&record, name), Err(reason::NO_VIEWPORT), "{name}");
    }
    assert_eq!(answer::mapped(&record, "PA_SC_GENERIC_SCISSOR_TL"), Err(reason::NO_SCISSOR));
    assert_eq!(answer::mapped(&record, "SPI_SHADER_USER_DATA_PS_0"), Err(reason::USER_DATA));
    assert_eq!(answer::mapped(&record, "NOT_A_REGISTER"), Err(reason::NO_FIELD));
}

fn ctx_index(address: u32) -> u32 {
    (address - CTX_BASE) / 4
}

/// A register file with every register proven except `unproven` (context addresses).
fn regs_without(unproven: &[u32]) -> Regs {
    let mut regs = Regs::new().proven_for_test();
    for &address in unproven {
        regs.proof.unset(Space::Ctx, ctx_index(address));
    }
    regs
}

const VIEWPORT_REGS: [u32; 7] = [0x2843c, 0x28440, 0x28444, 0x28448, 0x2844c, 0x28450, 0x282d4];

/// The draw's unwritten viewport registers are written from the record, once, and the draw then proves: the answered names are the refusals
/// it would have had, the values are the record's, and nothing is carried.
#[test]
fn answer_regs_for_writes_every_register_the_record_states_and_the_draw_then_proves() {
    let record = viewport_record(viewport_state(1280, 720));
    let regs = regs_without(&VIEWPORT_REGS);
    assert!(regvalid::draw(&regs, op::DRAW_INDEX_AUTO).is_err(), "the test file leaves the draw refused");
    for carry in [false, true] {
        let prepared = answer::regs_for(Some(&record), &regs, op::DRAW_INDEX_AUTO, carry).expect("answered").expect("there was a refusal");
        assert_eq!(prepared.answered.len(), VIEWPORT_REGS.len(), "{:?}", prepared.answered);
        assert!(prepared.carried.is_empty(), "everything was stated, so nothing is carried (carry = {carry})");
        assert!(prepared.answered.iter().all(|name| name.starts_with(REGISTER_UNWRITTEN)), "{:?}", prepared.answered);
        assert!(regvalid::draw(&prepared.regs, op::DRAW_INDEX_AUTO).is_ok());
        assert_eq!(prepared.regs.get(Space::Ctx, ctx_index(0x2843c)), bits(640.0));
        assert_eq!(prepared.regs.get(Space::Ctx, ctx_index(0x28444)), bits(-360.0));
        assert_eq!(prepared.regs.get(Space::Ctx, ctx_index(0x28448)), bits(360.0));
        assert_eq!(prepared.regs.get(Space::Ctx, ctx_index(0x282d4)), bits(1.0));
    }
    // The stream's own register file is untouched.
    assert!(regvalid::draw(&regs, op::DRAW_INDEX_AUTO).is_err());
}

/// A strict replay stays as it was: a register the record does not state keeps the draw refused, and the answer names it and why.
#[test]
fn answer_a_strict_replay_still_refuses_what_the_record_does_not_state() {
    let record = viewport_record(viewport_state(1280, 720));
    let regs = regs_without(&[0x28040]);
    let refused = answer::regs_for(Some(&record), &regs, op::DRAW_INDEX_AUTO, false).err().expect("DB_Z_INFO is not stated");
    assert_eq!(refused, Unanswered { refusal: "register_unwritten:DB_Z_INFO", reason: reason::NO_TARGETS });
    // No record at all: the same.
    let refused = answer::regs_for(None, &regs, op::DRAW_INDEX_AUTO, false).err().expect("no record");
    assert_eq!((refused.refusal, refused.reason), ("register_unwritten:DB_Z_INFO", reason::NO_FIELD));
    // The lane's call with no record and no carry looks at nothing: no file is walked, cloned or counted.
    assert!(answer::attempt(None, &regs, op::DRAW_INDEX_AUTO, false).is_none());
}

/// G487: a call that carries does not skip the draw for a register nobody stated. The register is proven as the file holds it, the draw
/// proves, and the refusal name is carried (the lane notes the taint `register_carried:<NAME>`). A register the record does state is still
/// written exactly first.
#[test]
fn answer_a_carrying_call_proves_what_nobody_states_and_names_it() {
    let record = viewport_record(viewport_state(1280, 720));
    let mut unproven = VIEWPORT_REGS.to_vec();
    unproven.push(0x28040); // DB_Z_INFO: the record has no targets
    let regs = regs_without(&unproven);
    let held = regs.get(Space::Ctx, ctx_index(0x28040));
    let prepared = answer::regs_for(Some(&record), &regs, op::DRAW_INDEX_AUTO, true).expect("carried").expect("there was a refusal");
    assert_eq!(prepared.carried, ["register_unwritten:DB_Z_INFO"]);
    assert_eq!(prepared.answered.len(), VIEWPORT_REGS.len());
    assert!(regvalid::draw(&prepared.regs, op::DRAW_INDEX_AUTO).is_ok());
    assert_eq!(prepared.regs.get(Space::Ctx, ctx_index(0x28040)), held, "the register runs as the file holds it");
    assert_eq!(prepared.regs.get(Space::Ctx, ctx_index(0x2843c)), bits(640.0), "a stated register is the record's");
    // The same with no record at all (the layer off): the register carries too.
    let regs = regs_without(&[0x28040, 0x2843c]);
    let prepared = answer::regs_for(None, &regs, op::DRAW_INDEX_AUTO, true).expect("carried").expect("there was a refusal");
    assert_eq!(prepared.carried.len(), 2, "{:?}", prepared.carried);
    assert!(prepared.answered.is_empty());
    assert!(regvalid::draw(&prepared.regs, op::DRAW_INDEX_AUTO).is_ok());
    assert!(regvalid::draw(&regs, op::DRAW_INDEX_AUTO).is_err(), "the stream's file is untouched");
}

/// User data is carried like any register nobody states: the record holds none, the stream never wrote it.
#[test]
fn answer_user_data_the_stream_never_wrote_is_carried_with_its_reason() {
    use crate::gpu::native_frame::regs::SH_BASE;
    let record = viewport_record(State::default());
    for name in ["SPI_SHADER_USER_DATA_PS_0", "SPI_SHADER_USER_DATA_GS_3", "COMPUTE_USER_DATA_0"] {
        assert_eq!(answer::refused_reason(&record, name), reason::USER_DATA, "{name}");
    }
    // A draw that applies the register (a pixel stage that runs) is refused by it when the stream never wrote it; where the test file's
    // draw applies no pixel stage there is nothing to carry and the draw is clean.
    let mut regs = regs_without(&[]);
    regs.proof.unset(Space::Sh, (0xb030 - SH_BASE) / 4);
    if let Err(name) = regvalid::draw(&regs, op::DRAW_INDEX_AUTO) {
        assert!(regvalid::is_proof_refusal(name), "{name}");
        let prepared = answer::regs_for(None, &regs, op::DRAW_INDEX_AUTO, true).expect("carried").expect("a refusal");
        assert_eq!(prepared.carried, [name]);
        assert!(regvalid::draw(&prepared.regs, op::DRAW_INDEX_AUTO).is_ok());
        assert!(answer::regs_for(None, &regs, op::DRAW_INDEX_AUTO, false).is_err(), "a strict replay refuses it");
    }
}

/// Must change nothing: a draw whose registers are all proven has nothing to answer, and no register file is cloned or counted, with or
/// without a record, carrying or not.
#[test]
fn answer_a_draw_with_every_register_proven_is_left_as_it_is() {
    let record = viewport_record(viewport_state(1280, 720));
    let regs = regs_without(&[]);
    assert!(regvalid::draw(&regs, op::DRAW_INDEX_AUTO).is_ok());
    for carry in [false, true] {
        assert!(matches!(answer::regs_for(Some(&record), &regs, op::DRAW_INDEX_AUTO, carry), Ok(None)));
        assert!(matches!(answer::regs_for(None, &regs, op::DRAW_INDEX_AUTO, carry), Ok(None)));
        assert!(answer::attempt(Some(&record), &regs, op::DRAW_INDEX_AUTO, carry).is_none());
    }
}

/// The answers are counted by name: the answered registers, the carried ones (`carried:<NAME>`), and the refused ones with their reasons. One
/// test reads the global counts.
#[test]
fn answer_attempt_counts_answered_carried_and_unanswered_by_name() {
    let _ = answer::take_delta();
    let record = viewport_record(viewport_state(1280, 720));
    let regs = regs_without(&VIEWPORT_REGS);
    let prepared = answer::attempt(Some(&record), &regs, op::DRAW_INDEX_AUTO, false).expect("answered");
    assert!(regvalid::draw(&prepared.regs, op::DRAW_INDEX_AUTO).is_ok());
    let (answered, unanswered) = answer::take_delta();
    assert!(answered.contains("PA_CL_VPORT_XSCALE=1") && answered.contains("PA_CL_VPORT_YSCALE=1"), "{answered}");
    assert_eq!(unanswered, "-");

    let regs = regs_without(&[0x28040]);
    assert!(answer::attempt(Some(&record), &regs, op::DRAW_INDEX_AUTO, false).is_none());
    let (answered, unanswered) = answer::take_delta();
    assert_eq!(answered, "-");
    assert_eq!(unanswered, "DB_Z_INFO(record_states_no_targets)=1");

    assert!(answer::attempt(Some(&record), &regs, op::DRAW_INDEX_AUTO, true).is_some());
    let (answered, unanswered) = answer::take_delta();
    assert_eq!((answered.as_str(), unanswered.as_str()), ("carried:DB_Z_INFO=1", "-"));
    assert_eq!(answer::take_delta(), ("-".to_string(), "-".to_string()), "the counts are taken");
}

/// The lane's shape (a source check, the lane needs a device): the live draw and a carrying replay's draw prepare their registers with the call's
/// own carry flag before anything is booked, the carried names reach the draw's taint book right after it begins, and a strict replay's
/// observed draw is not prepared at all (must change nothing).
#[test]
fn answer_the_draw_lane_prepares_registers_with_the_calls_carry_flag_and_notes_the_taint_by_name() {
    let source = include_str!("../draw.rs").replace("\r\n", "\n");
    let window = |at: usize, len: usize| {
        let mut end = (at + len).min(source.len());
        while !source.is_char_boundary(end) {
            end -= 1;
        }
        &source[at..end]
    };
    let live = source.find("fn draw(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {").expect("the live draw");
    let live = window(live, 1800);
    assert!(live.contains("answer::attempt(record.as_deref(), c.regs, c.opcode, cx.unrun.carry())"), "the live draw passes its carry flag");
    assert!(live.find("self.carried_regs = prepared.carried;").unwrap() < live.find("self.draw_with::<false, false>(at, &answered").unwrap());
    let observed = source.find("fn draw_observed(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, evidence: &mut allwhy::Evidence) -> Verdict {").expect("observed draw");
    let observed = window(observed, 1400);
    assert!(observed.contains("if cx.unrun.carry() {"), "only a carrying replay is prepared");
    assert!(observed.contains("answer::attempt(record.as_deref(), c.regs, c.opcode, true)"));
    let with = source.find("cx.unrun.taint_begin();\n        // G487: a register the stream left unproven").expect("the taint notes follow the book's begin");
    let with = window(with, 500);
    assert!(with.contains("std::mem::take(&mut self.carried_regs)") && with.contains("register_carried:"));
}
