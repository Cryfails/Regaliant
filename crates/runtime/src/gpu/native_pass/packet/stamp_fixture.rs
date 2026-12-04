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

fn sf_is_stamp_free_row(line: &str) -> bool {
    !line.contains("raster.depth_clip") && !line.starts_with("NPASS CLIP_STAMP ")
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

// The packet rows of the clip check fixture as trunk 5f086ee1 wrote them, which the stamp must not change
// when it is off (rows with a clock in them are cut).
const SF_TRUNK_ROWS: &str = include_str!("stamp_off_trunk_rows_5f086ee1.txt");

#[test]
fn stamp_off_rows_match_base_trunk() {
    e1_test("stamp_off_rows_match_base_trunk", |f| {
        let mut actual = Vec::new();
        for clip_image in [None, Some(true)] {
            let report = clip_check_report(f, clip_image);
            // PACKET_POOL carries the peak chunks, the refusals and the largest walk; the PACKET_CHUNK, _CHUNK_START
            // and _PART rows the worker chunking. The rows with a clock in them (PACKET_CALLER) are left out.
            for line in report.lines().filter(|line| ["NPASS PACKET ", "NPASS PACKET_POOL ", "NPASS PACKET_CLIP ",
                "NPASS PACKET_VIEWPORT ", "NPASS PACKET_CHECK ", "NPASS PACKET_EMPTY ", "NPASS PACKET_MATCH ",
                "NPASS PACKET_CHUNK ", "NPASS PACKET_CHUNK_START ", "NPASS PACKET_PART ", "NPASS PACKET_NEXT ",
                "NPASS PACKET_SETTLE "].iter().any(|prefix| line.starts_with(prefix)))
            {
                actual.push(format!("{clip_image:?} {line}"));
            }
        }
        assert_eq!(stamp::epoch(), 0, "the stamp is off");
        let cut = |row: &str| row.split(' ').filter(|word| !word.contains("ticks")).collect::<Vec<_>>().join(" ");
        let expected: Vec<String> = SF_TRUNK_ROWS.lines().map(cut).collect();
        let actual: Vec<String> = actual.iter().map(|row| cut(row)).collect();
        assert_eq!(actual, expected);
    });
}
