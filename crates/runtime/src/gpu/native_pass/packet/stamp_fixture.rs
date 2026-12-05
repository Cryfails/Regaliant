// Walks through the real packet path with the per-draw clip stamp armed. Included into `tests`.

use crate::gpu::native_pass::clip::stamp;
    use crate::hle::libs::agc_cmd as cmd;

const SF_CLOSED: u32 = clip::CLOSED_WORD;

fn sf_qword(f: &E1Fixture, at: u64) -> u64 {
    let mut bytes = [0; 8];
    f.copy(at, &mut bytes).unwrap();
    u64::from_le_bytes(bytes)
}

fn sf_cursor(f: &E1Fixture) -> u64 { sf_qword(f, f.cb + 16) }
fn sf_set_cursor(f: &E1Fixture, at: u64) { f.put(f.cb + 16, &at.to_le_bytes()); }

/// The title's pair space and the buffer's data window.
fn sf_data_window(f: &E1Fixture) -> u64 {
    let data = f.base + 0xc000;
    for (at, value) in [(data, f.base + 0xc100), (data + 8, f.base + 0xcf00), (data + 24, f.base + 0xc100)] {
        f.put(at, &value.to_le_bytes());
    }
    f.put(f.cb + 0x200, &data.to_le_bytes());
    f.base + 0xc100
}

fn sf_arm(f: &E1Fixture, on: bool) {
    stamp::sw::legacy_fixture(on);
    stop();
    stamp::stop();
    crate::gpu::tune::store_native_pass(1);
    if on {
        // Every draw writes nothing: the walks below are about the clip register, not shader stores.
        stamp::reach::install_all_zero();
        stamp::arm(FIXTURE_EPOCH, true);
        stamp::construct(FIXTURE_EPOCH, f.cb, f.begin, sf_qword(f, f.cb + 8));
    }
    arm(FIXTURE_EPOCH, true, true, true, false, false, "K2", true, false, false, None, Some(true), Some(true), true);
    f.bind(SPOT);
    note_viewport_emit(f.pool(), Some(f.producer), f.encoder, FIXTURE_EPOCH);
    capture_viewport_bound(f.encoder, FIXTURE_EPOCH);
    f.visibility(2, 3);
    sf_set_cursor(f, f.begin);
}

/// CLEAR_STATE, then an open 0x9F block the title fills with one clip word.
fn sf_prelude(f: &E1Fixture, word: u32) {
    let table = sf_data_window(f);
    unsafe {
        cmd::sceAgcDcbResetQueue(f.cb, 0, 0);
        let packet = cmd::sceAgcDcbSetCxRegistersIndirect(f.cb, table, 0);
        f.put(f.cb + 0x218, &packet.to_le_bytes());
        f.put(f.cb + 0x220, &table.to_le_bytes());
        f.put(table, &0x204u32.to_le_bytes());
        f.put(table + 4, &word.to_le_bytes());
        f.put(packet + 12, &1u32.to_le_bytes());
    }
    f.put(f.encoder + 0xfc, &word.to_le_bytes());
    f.put(f.cb + 0x218 + 0x24, &15u32.to_le_bytes());
    f.put(f.cb + 0x218 + 0x34, &16u32.to_le_bytes());
    stamp::hook(FIXTURE_EPOCH, clip::RESET, f.encoder);
}

/// One walk over the draws at `at`, member bits counting up from `bit`.
fn sf_walk(f: &E1Fixture, draws: &[u64], bit: u64) {
    sf_set_cursor(f, draws[0]);
    f.open(Memory::fixture(&|at, bytes| f.copy(at, bytes)));
    for (i, &at) in draws.iter().enumerate() { f.emit(at, bit + i as u64); }
    f.exit();
}

/// Submits the entry and consumes each draw as the old core would, with the
/// old core's own clip word. The fold sees the submission as the queue does.
fn sf_consume(f: &E1Fixture, sequence: u64, draws: &[u64], old: u32) {
    let entries = [(f.begin, ((sf_cursor(f) - f.begin) / 4) as u32)];
    let batch = prepare_submission(crate::gpu::GFX, &entries);
    let prepared = stamp::prepare(crate::gpu::GFX, &entries);
    stamp::apply(sequence, &prepared, &batch);
    let _buffer = batch.buffer(0, false).unwrap();
    for &at in draws {
        let _draw = begin_draw(at, true, || 0, || old).0.unwrap();
        clip(old);
        compare_draw(l2w_rendering(None));
    }
}

fn sf_clip_counts(f: &E1Fixture) -> [u64; 2] {
    e1_counts(&f.report("K2"), "NPASS PACKET_FIELD label=K2 field=raster.depth_clip ", &["equal", "different"])
        .try_into().unwrap()
}

#[test]
fn stamp_7b33_apply_reserves_before_publishing_and_only_when_on() {
    e1_test("stamp_7b33_apply_reserves_before_publishing_and_only_when_on", |f| {
        for on in [false, true] {
            sf_arm(f, on);
            sf_prelude(f, SF_CLOSED);
            let first = sf_cursor(f);
            let second = first + 20;
            sf_walk(f, &[first, second], 0);
            let entries = [(f.begin, ((sf_cursor(f) - f.begin) / 4) as u32)];
            let batch = prepare_submission(crate::gpu::GFX, &entries);
            let prepared = stamp::prepare(crate::gpu::GFX, &entries);
            let trace = stamp::keyseam::trace(|| stamp::apply(1, &prepared, &batch));
            assert_eq!(trace.armed_checks, usize::from(on));
            assert_eq!(trace.cells_set, usize::from(on));
            let expected = [first, second].into_iter().enumerate().map(|(i, packet)| {
                let key = stamp::reach::DrawKey { packet, sequence: 1, ordinal: i as u32, ..Default::default() };
                (0, i as u32, Some(key), 0)
            });
            assert!(trace.reservations.into_iter().eq(expected.take(if on { 2 } else { 0 })));
            stamp::reach::install(None);
            let mut walks = 0;
            batch.for_each_walk(|_, _, cell| {
                walks += 1;
                assert_eq!(cell.at(second), if on { Ok(1) } else { Err(stamp::StampRefusal::Unapplied) });
            });
            assert_eq!(walks, 1);
            stop();
        }
    });
}

#[test]
fn stamp_7b35_merge_sw_pins_dk_provider_before_publication() {
    e1_test("stamp_7b35_merge_sw_pins_dk_provider_before_publication", |f| {
        sf_arm(f, true);
        stamp::sw::legacy_fixture(false);
        stamp::sw::fixture::with(|_| {
            stamp::construct(FIXTURE_EPOCH, f.cb, f.begin, sf_qword(f, f.cb + 8));
            unsafe { cmd::sceAgcDcbSetCxRegisterDirect(f.cb, 0x204 | (u64::from(SF_CLOSED) << 32)); }
            let first = sf_cursor(f);
            let second = first + 20;
            sf_walk(f, &[first, second], 0);
            let entries = [(f.begin, ((sf_cursor(f) - f.begin) / 4) as u32)];
            let batch = prepare_submission(crate::gpu::GFX, &entries);
            let prepared = stamp::prepare(crate::gpu::GFX, &entries);
            let trace = stamp::keyseam::trace(|| stamp::apply(1, &prepared, &batch));
            assert_eq!((trace.armed_checks, trace.cells_set), (1, 1));
            assert!(trace.reservations.iter().map(|(_, _, key, set)| (key.unwrap().packet, *set))
                .eq([(first, 0), (second, 0)]));

            stamp::reach::install(None);
            let _buffer = batch.buffer(0, false).unwrap();
            let (draw, _) = begin_draw(second, false, || 0, || SF_CLOSED);
            assert_eq!(draw.unwrap().stamp, Some(Ok(1)));
        });
    });
}

#[test]
fn stamp_7b35_merge_next_wall_uses_the_counted_draws_proofs() {
    e1_test("stamp_7b35_merge_next_wall_uses_the_counted_draws_proofs", |f| {
        sf_arm(f, true);
        stamp::sw::legacy_fixture(false);
        stamp::reach::install(None);
        stamp::sw::fixture::with(|_| {
            stamp::construct(FIXTURE_EPOCH, f.cb, f.begin, sf_qword(f, f.cb + 8));
            unsafe { cmd::sceAgcDcbSetCxRegisterDirect(f.cb, 0x204 | (u64::from(SF_CLOSED) << 32)); }
            let first = sf_cursor(f);
            let second = first + 20;
            sf_walk(f, &[first, second], 0);
            let entries = [(f.begin, ((sf_cursor(f) - f.begin) / 4) as u32)];
            let batch = prepare_submission(crate::gpu::GFX, &entries);
            let prepared = stamp::prepare(crate::gpu::GFX, &entries);
            stamp::apply(1, &prepared, &batch);
            let _buffer = batch.buffer(0, false).unwrap();
            let (draw, _) = begin_draw_in(second, true, || stamp::Past::HeldRun, || 0, || SF_CLOSED);
            assert_eq!(draw.unwrap().stamp, Some(Err(stamp::StampRefusal::HeldRun)));
            for _ in 0..2 {
                let (draw, _) = begin_draw(second, false, || 0, || SF_CLOSED);
                assert_eq!(draw.unwrap().stamp, Some(Err(stamp::StampRefusal::ShaderWriteUnknown)));
            }
            batch.for_each_walk(|_, _, cell| {
                assert_eq!(cell.at(second), Err(stamp::StampRefusal::ShaderWriteUnknown));
            });
            let mut out = String::new();
            stamp::render(&mut out, "K2", Some(6), FIXTURE_EPOCH, 1);
            assert!(out.contains(" sw_next_wall_shader_write_unknown=1 "), "{out}");
            assert!(!out.contains(" sw_next_wall_held_run="), "{out}");
        });
    });
}

fn sf_direct_write_case(hle: bool) {
    e1_test(if hle { "stamp_direct_write_between_members_restamps_hle" } else { "stamp_direct_write_between_members_restamps" }, |f| {
        sf_arm(f, true);
        sf_prelude(f, SF_CLOSED);
        let a = sf_cursor(f);
        sf_walk(f, &[a], 0);
        // A direct write of the clip register between the members.
        let write = a + 20;
        sf_set_cursor(f, write);
        if hle {
            unsafe { cmd::sceAgcDcbSetCxRegisterDirect(f.cb, 0x204); }
        } else {
            for (i, value) in [crate::hle::libs::agc::pm4_hdr(cmd::op::SET_CONTEXT_REG, 2, false), 0x204, 0].into_iter().enumerate() {
                f.put(write + i as u64 * 4, &value.to_le_bytes());
            }
        }
        let b = write + 12;
        sf_walk(f, &[b], 1);
        sf_set_cursor(f, b + 20);
        // The old core shows 01 at both members. B was stamped 00.
        sf_consume(f, 1, &[a, b], SF_CLOSED);
        assert_eq!(sf_clip_counts(f), [1, 1], "A equals its stamp, B counts different");
        let row = f.report("K2");
        let mut out = String::new();
        stamp::render(&mut out, "K2", Some(6), FIXTURE_EPOCH, 1);
        assert!(out.starts_with("NPASS CLIP_STAMP "), "{row}");
        assert!(out.contains(" stamped=2 "), "{out}");
        stop();
    });
}

#[test]
fn stamp_direct_write_between_members_restamps() { sf_direct_write_case(false); }

#[test]
fn stamp_direct_write_between_members_restamps_hle() { sf_direct_write_case(true); }

#[test]
fn stamp_job_walk_inherits_after_clear_state() {
    e1_test("stamp_job_walk_inherits_after_clear_state", |f| {
        sf_arm(f, true);
        sf_prelude(f, SF_CLOSED);
        let a = sf_cursor(f);
        // A second walk with no clip event of its own, as a job's DCB records.
        sf_walk(f, &[a], 0);
        let b = a + 20;
        sf_walk(f, &[b], 1);
        sf_set_cursor(f, b + 20);
        sf_consume(f, 1, &[a, b], SF_CLOSED);
        assert_eq!(sf_clip_counts(f), [2, 0]);
        stop();
    });
}

#[test]
fn stamp_clear_state_default_never_scored() {
    e1_test("stamp_clear_state_default_never_scored", |f| {
        sf_arm(f, true);
        unsafe { cmd::sceAgcDcbResetQueue(f.cb, 0, 0); }
        let a = sf_cursor(f);
        sf_walk(f, &[a], 0);
        sf_set_cursor(f, a + 20);
        sf_consume(f, 1, &[a], 0);
        assert_eq!(sf_clip_counts(f), [0, 0], "the default state has no expected value");
        let mut out = String::new();
        stamp::render(&mut out, "K2", Some(6), FIXTURE_EPOCH, 1);
        assert!(out.contains(" default=1 ") && out.contains(" stamped=0 "), "{out}");
        stop();
    });
}

#[test]
fn stamp_armed_empty_cell_refuses_capture() {
    e1_test("stamp_armed_empty_cell_refuses_capture", |f| {
        for required in [true, false] {
            sf_arm(f, required);
            sf_prelude(f, SF_CLOSED);
            capture_clip(clip::RESET, f.encoder, FIXTURE_EPOCH);
            let at = sf_cursor(f);
            sf_walk(f, &[at], 0);
            let entries = [(f.begin, ((sf_cursor(f) - f.begin) / 4) as u32)];
            let batch = prepare_submission(crate::gpu::GFX, &entries);
            stamp::stop();
            let prepared = stamp::prepare(crate::gpu::GFX, &entries);
            if required { stamp::arm(FIXTURE_EPOCH, true); }
            stamp::apply(1, &prepared, &batch);
            let _buffer = batch.buffer(0, false).unwrap();

            let (draw, route) = begin_draw(at, false, || 0, || SF_CLOSED);
            assert_eq!(route, BeginRoute::Old);
            let draw = draw.unwrap();
            let unapplied = Some(Err(stamp::StampRefusal::Unapplied));
            assert_eq!(draw.stamp, if required { unapplied } else { None });
            drop(draw);

            // A C3 old-core settlement scope skips the already counted lookup.
            with_draw(at, DrawLookup::Begin { worker: false }, None, |hit| {
                hit.member.consumed.store(MEMBER_CLAIMED, Relaxed);
            }).unwrap();
            ACTIVE.fetch_or(C2W, Relaxed);
            let draw = begin_draw(at, false, || 0, || panic!("already witnessed")).0.unwrap();
            ACTIVE.fetch_xor(CLIP_STAMP, Relaxed);
            assert_eq!(current_capture_origin(at, Some(&draw)).is_none(), required,
                "admission must use the draw's original stamp requirement (required={required})");
            assert_eq!(draw.stamp, if required { unapplied } else { None });
        }
    });
}

#[test]
fn stamp_refused_draw_has_no_a7_capture_origin() {
    e1_test("stamp_refused_draw_has_no_a7_capture_origin", |f| {
        sf_arm(f, true);
        stamp::arm_diag(true);
        stamp::reach::install(None);
        sf_prelude(f, SF_CLOSED);
        capture_clip(clip::RESET, f.encoder, FIXTURE_EPOCH);
        let first = sf_cursor(f);
        let second = first + 20;
        sf_walk(f, &[first, second], 0);

        let entries = [(f.begin, ((sf_cursor(f) - f.begin) / 4) as u32)];
        let batch = prepare_submission(crate::gpu::GFX, &entries);
        let prepared = stamp::prepare(crate::gpu::GFX, &entries);
        stamp::apply(1, &prepared, &batch);
        let _buffer = batch.buffer(0, false).unwrap();

        {
            let _draw = begin_draw(first, false, || 0, || SF_CLOSED).0.unwrap();
            assert!(current_capture_origin(first, Some(&_draw)).is_some(), "draw 1 has an A7 origin");
            assert!(current_capture_origin(first, None).is_none(), "an armed draw needs a lookup verdict");
        }
        let _draw = begin_draw(second, false, || 0, || {
            panic!("shader_write_unknown must not read the old core's clip word")
        }).0.unwrap();
        let mut row = String::new();
        stamp::render(&mut row, "K2", Some(6), FIXTURE_EPOCH, 1);
        assert!(row.contains(" stamped=1 ") && row.contains(" unstamped_shader_write_unknown=1 "), "{row}");
        assert!(current_capture_origin(second, Some(&_draw)).is_none(), "draw 2 refused by shader_write_unknown has an A7 origin");
    });
}

#[test]
fn stamp_7b35_merge_pw_unknown_writes_veto_fx_capture_and_credit() {
    e1_test("stamp_7b35_merge_pw_unknown_writes_veto_fx_capture_and_credit", |f| {
        sf_arm(f, true);
        sf_prelude(f, SF_CLOSED);
        capture_clip(clip::RESET, f.encoder, FIXTURE_EPOCH);
        let at = sf_cursor(f);
        sf_walk(f, &[at], 0);
        let entries = [(f.begin, ((sf_cursor(f) - f.begin) / 4) as u32)];
        let batch = prepare_submission(crate::gpu::GFX, &entries);
        let prepared = stamp::prepare(crate::gpu::GFX, &entries);
        stamp::apply(1, &prepared, &batch);
        let _buffer = batch.buffer(0, false).unwrap();
        let (draw, _) = begin_draw(at, false, || 0, || SF_CLOSED);
        let draw = draw.unwrap();
        assert!(current_capture_origin(at, Some(&draw)).is_some());
        let mut timeline = stamp::pw::Timeline::default();
        assert_eq!(stamp::pw::record_wait(&mut timeline, at, false), FIXTURE_EPOCH);
        assert!(current_capture_origin(at, Some(&draw)).is_none());
        batch.for_each_walk(|_, _, cell| {
            assert_eq!(cell.at(at), Err(stamp::StampRefusal::WritesUnknown));
            assert_eq!(stamp::walk_clip(cell, [at].into_iter(), stamp::Past::No), Err(stamp::StampRefusal::WritesUnknown));
        });
        drop(draw);
        // The packet's earlier live wait veto still wins over the epoch-wide write veto.
        let (draw, _) = begin_draw_in(at, true, || stamp::Past::Wait, || 0, || SF_CLOSED);
        assert_eq!(draw.unwrap().stamp, Some(Err(stamp::StampRefusal::PastWait)));
    });
}

#[test]
fn counter_7b28_lookup_members() {
    e1_test("counter_7b28_lookup_members", |f| {
        sf_arm(f, true);
        unsafe { cmd::sceAgcDcbResetQueue(f.cb, 0, 0); }
        let first = sf_cursor(f);
        let draws = [first, first + 20];
        sf_walk(f, &draws, 0);
        sf_consume(f, 1, &draws, 0);
        let unapplied = stamp::StampCell::default();
        for (first_member, family) in [(true, Some(2)), (false, None)] {
            assert_eq!(unapplied.at_member_counted(first, false, stamp::Past::No, || (first_member, family)),
                Err(stamp::StampRefusal::Unapplied));
        }
        let mut out = String::new();
        stamp::render(&mut out, "K2", Some(6), FIXTURE_EPOCH, 1);
        let row = out.lines().find(|line| line.starts_with("NPASS CLIP_STAMP ")).unwrap();
        for (bucket, default, unapplied) in [("family_1_first", 1, 0), ("family_1_later", 1, 0),
            ("other_proven_first", 0, 1), ("other_proven_later", 0, 0), ("unknown_first", 0, 0), ("unknown_later", 0, 1)]
        {
            for (reason, count) in [("default", default), ("unapplied", unapplied)] {
                let expected = format!("lookup_{reason}_{bucket}={count}");
                assert!(row.split_whitespace().any(|field| field == expected), "missing {expected}\n{out}");
            }
        }
        stop();
    });
}

fn sf_is_stamp_free_row(line: &str) -> bool {
    !line.contains("raster.depth_clip")
        && !line.starts_with("NPASS CLIP_STAMP ")
}

#[test]
fn stamp_armed_k2_rows_equal_off() {
    e1_test("stamp_armed_k2_rows_equal_off", |f| {
        let mut reports = Vec::new();
        for on in [false, true] {
            sf_arm(f, on);
            sf_prelude(f, SF_CLOSED);
            let a = sf_cursor(f);
            sf_walk(f, &[a], 0);
            let b = a + 20;
            sf_walk(f, &[b], 1);
            sf_set_cursor(f, b + 20);
            sf_consume(f, 1, &[a, b], SF_CLOSED);
            let report = f.report("K2");
            // The pool's serial numbers keep counting across the two runs of one fixture, and ticks are clocks.
            reports.push(report.lines().filter(|line| sf_is_stamp_free_row(line))
                .map(|line| line.split(' ').filter(|word| !word.starts_with("largest_serial=") && !word.starts_with("ticks=")).collect::<Vec<_>>().join(" "))
                .collect::<Vec<_>>());
            stop();
        }
        assert_eq!(reports[0], reports[1], "arming the stamp changes only the clip rows");
        // The chunk rows are in this comparison too (only largest_serial and ticks are cut from it).
        for row in ["NPASS PACKET_MATCH ", "NPASS PACKET_POOL ", "NPASS PACKET_CHUNK ", "NPASS PACKET_CHUNK_START ",
            "NPASS PACKET_PART ", "NPASS PACKET_NEXT ", "NPASS PACKET_SETTLE ", "NPASS PACKET_EMPTY "]
        {
            assert!(reports[0].iter().any(|line| line.starts_with(row)), "{row}");
        }
    });
}

// The packet rows of the clip check fixture and the C3 rows of a walk with a foreign packet on trunk 8a5122c6.
// These fixture paths produce the same rows as d3b4c918. Clock fields are excluded below.
const SF_TRUNK_ROWS: &str = include_str!("stamp_off_trunk_rows_8a5122c6.txt");
const SF_CLIP_ROW: &str = "NPASS PACKET_CLIP label=K2 view=unavailable reset_emits=0 opens=0 closes=0 close_unmatched=0 window_nested=0 window_open_at_walk=0 changed_in_walk=0 witness_differs=0 image_mismatch=0 walks=1 candidate_route_covered=0 words_01=0 words_00=0 words_other=0 bit22=0";

#[test]
fn stamp_off_rows_match_base_trunk() {
    e1_test("stamp_off_rows_match_base_trunk", |f| {
        let mut actual = Vec::new();
        for clip_image in [None, Some(true)] {
            let report = clip_check_report(f, clip_image);
            // PACKET_POOL carries the peak chunks, the refusals and the largest walk; the PACKET_CHUNK, _CHUNK_START
            // and _PART rows the worker chunking. The rows with a clock in them (PACKET_CALLER) are left out.
            // Trunk has no PACKET_CLIP row. The row of the hook-free clip check is 7B's own and is the one 7B.8 wrote.
            let clip_rows: Vec<&str> = report.lines().filter(|line| line.starts_with("NPASS PACKET_CLIP ")).collect();
            assert_eq!(clip_rows, if clip_image.is_some() { vec![SF_CLIP_ROW] } else { Vec::new() });
            for line in report.lines().filter(|line| ["NPASS PACKET ", "NPASS PACKET_POOL ",
                "NPASS PACKET_VIEWPORT ", "NPASS PACKET_CHECK ", "NPASS PACKET_EMPTY ", "NPASS PACKET_MATCH ",
                "NPASS PACKET_CHUNK ", "NPASS PACKET_CHUNK_START ", "NPASS PACKET_PART ", "NPASS PACKET_NEXT ",
                "NPASS PACKET_SETTLE "].iter().any(|prefix| line.starts_with(prefix)))
            {
                actual.push(format!("{clip_image:?} {line}"));
            }
        }
        let [nine_f, other] = c3_between(f);
        for (tag, between) in [("C3_9F", nine_f), ("C3_OTHER", other)] {
            for row in c3_rows(f, &between, |f| f.arm_with_c2(true, false, true)) { actual.push(format!("{tag} {row}")); }
        }
        assert_eq!(stamp::epoch(), 0, "the stamp is off");
        let cut = |row: &str| row.split(' ').filter(|word| !word.contains("ticks")).collect::<Vec<_>>().join(" ");
        let expected: Vec<String> = SF_TRUNK_ROWS.lines().map(cut).collect();
        let actual: Vec<String> = actual.iter().map(|row| cut(row)).collect();
        assert_eq!(actual, expected);
    });
}

// C3 rows of a walk with a foreign packet in its span (shared text: the 7B fixture and the trunk capture).

/// One C3 window over a walk of two draws with `between` (a foreign packet) in the span between them. Returns the
/// C3 line and the walk refusals that counted, as `render_c3` printed them.
fn c3_rows(f: &E1Fixture, between: &[u32], arm: impl FnOnce(&E1Fixture)) -> Vec<String> {
    arm(f);
    f.bind(CASCADE);
    f.visibility(2, 3);
    let first = f.draw;
    let second = first + 20 + 4 * between.len() as u64;
    for (i, word) in between.iter().enumerate() { f.put(first + 20 + 4 * i as u64, &word.to_le_bytes()); }
    f.open(Memory::fixture(&|at, bytes| f.copy(at, bytes)));
    f.emit(first, 0);
    f.emit(second, 1);
    f.exit();
    drop(prepare_submission(crate::gpu::GFX, &[(f.begin, 1024)]));
    let score = c3::WINDOW.read().clone().expect("a C3 window");
    let mut out = String::new();
    render_c3(&mut out, "N", Some(6), 32, 0.0, &score);
    let rows = out.lines().filter(|row| row.starts_with("NPASS C3 label=N view=6 ")
        || (row.starts_with("NPASS C3_REFUSED ") && row.contains(" phase=walk ") && !row.contains(" walks=0 ")))
        .map(str::to_owned).collect();
    stop();
    rows
}

/// A 0x9F packet whose table holds the clip register alone, and a foreign packet that is not 0x9F.
fn c3_between(f: &E1Fixture) -> [Vec<u32>; 2] {
    use crate::hle::libs::agc::pm4_hdr;
    let table = f.base + 0xc100;
    f.put(table, &0x204u32.to_le_bytes());
    f.put(table + 4, &0x0400_0000u32.to_le_bytes());
    [vec![pm4_hdr(cmd::op::LOAD_CONTEXT_REG_INDEX, 3, false), table as u32, (table >> 32) as u32, 1],
        vec![pm4_hdr(0x25, 2, false), 0, 0]]
}

/// A C3 window with the stamp armed: the clip hooks are live and the stamp reads 0x9F blocks in the census.
fn sf_arm_c3(f: &E1Fixture) {
    stop();
    stamp::stop();
    crate::gpu::tune::store_native_pass(1);
    stamp::reach::install_all_zero();
    stamp::arm(FIXTURE_EPOCH, true);
    stamp::construct(FIXTURE_EPOCH, f.cb, f.begin, sf_qword(f, f.cb + 8));
    arm(FIXTURE_EPOCH, true, false, true, false, false, "N", false, false, false,
        Some(Arc::new(c3::Score::new(FIXTURE_EPOCH, c3::Mode::Native))), Some(true), None, true);
    f.reads.set(0);
    f.put(f.cb + 16, &f.draw.to_le_bytes());
}

#[test]
fn stamp_armed_c3_rows_equal_off_except_the_0x9f_census() {
    e1_test("stamp_armed_c3_rows_equal_off_except_the_0x9f_census", |f| {
        let [nine_f, other] = c3_between(f);
        let off = |between: &[u32]| c3_rows(f, between, |f| f.arm_with_c2(true, false, true));
        let armed = |between: &[u32]| c3_rows(f, between, sf_arm_c3);
        // A foreign packet that is not 0x9F: every C3 row is the same, the stamp armed or not.
        assert_eq!(armed(&other), off(&other));
        // A 0x9F block that holds the clip register alone: the armed census reads it and no longer refuses the
        // opcode as foreign, so the two span_foreign rows (the walk row and span_foreign:0x9f) leave. The walk goes
        // on to the checks after the census; check_walk refuses it there as store_unformed (its stage shaders are
        // not formed in this fixture), a row C3 would have printed for this walk had the opcode not stopped it
        // first. The C3 line is the same: the walk is counted as a legacy walk either way.
        let (off, armed) = (off(&nine_f), armed(&nine_f));
        assert_eq!(off.len(), 3, "{off:#?}");
        assert!(off[0].starts_with("NPASS C3 ") && off[1].contains("reason=span_foreign ") && off[2].contains("reason=span_foreign:0x9f "));
        let store = off[1].replace("reason=span_foreign ", "reason=store_unformed ");
        assert_eq!(armed, [off[0].clone(), store], "{armed:#?}");
    });
}
