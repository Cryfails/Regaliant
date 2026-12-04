// The legacy and chunk arms take different arguments. Both fixture builds use
// the same workload and keep the score alive through the final member scan.
use crate::gpu::native_pass::{report as window_report, rres_w, rres_w2};

trait FixtureW2Arm<Args> {
    fn fixture_arm(self, epoch: u64) -> Arc<rres_w2::Score>;
}

impl<F: FnOnce(u64, usize) -> Arc<rres_w2::Score>> FixtureW2Arm<(u64, usize)> for F {
    fn fixture_arm(self, epoch: u64) -> Arc<rres_w2::Score> { self(epoch, SLOT_COUNT) }
}

impl<F: FnOnce(u64) -> Result<Arc<rres_w2::Score>, &'static str>> FixtureW2Arm<(u64,)> for F {
    fn fixture_arm(self, epoch: u64) -> Arc<rres_w2::Score> { self(epoch).unwrap() }
}

#[test]
fn packet_under_512_report() {
    e1_test("packet_under_512_report", |f| {
        crate::gpu::tune::store_native_pass(1);
        crate::hle::kernel::time::init();
        let mut report = String::new();
        for (i, label) in ["L", "K", "K2", "K2T", "R", "W", "W0", "W2"].into_iter().enumerate() {
            let epoch = FIXTURE_EPOCH + i as u64;
            let w = matches!(label, "W" | "W0");
            let w2 = (label == "W2").then(|| rres_w2::arm.fixture_arm(epoch));
            arm(epoch, label != "L", label == "K2", false, false, false, label,
                matches!(label, "K" | "K2"), w, w2.is_some(), None, None, None, false);
            window_report::score_fixture_entry(epoch);
            f.bind(SPOT);
            f.pool().producer(f.producer, false, |_, state| state.pass_epoch = epoch).unwrap();
            f.visibility(1, 1);
            f.put(f.frame - 0x90, &0u32.to_le_bytes());
            reader::packet_open_fixture(epoch, |_| {
                under_512_walks(f);
                // Take the meter cut while this arm and its deterministic clock are live.
                reader::fixture_phase_rows(&mut report, label);
                stop();
                if w2.is_some() { rres_w2::stop(); }
                let packet = f.report(label);
                assert!(!packet.lines().any(|line| line.starts_with("NPASS PACKET_CLIP ")
                    || line.starts_with("NPASS PACKET_VIEWPORT ") && line.contains(" binds=")
                    || line.starts_with("NPASS PACKET_WALK_FINAL")));
                assert_eq!(e1_counts(&packet, "NPASS PACKET ", &["walks_empty", "members"]), [1, 65]);
                assert_eq!(e1_counts(&packet, "NPASS PACKET_MATCH ", &["handed_over"]), [65]);
                report.push_str(&packet);
                render_memory(&mut report, label, 1);
                if label == "K2T" { render_header_window(&mut report, epoch, Some(1..2), true); }
                let submissions = rres_submission_status(epoch);
                if w { rres_w::render(&mut report, label, None, 1, submissions); }
                if let Some(score) = &w2 { rres_w2::render(&mut report, None, 1, score, submissions, rres_w2::Drain::Complete); }
            });
        }
        println!("BEGIN UNDER512\n{report}END UNDER512");
        for label in ["L", "K", "K2", "K2T", "R", "W", "W0", "W2"] {
            assert_eq!(e1_counts(&report, &format!("NPASS FIXTURE_PHASE label={label} group=packet_seal "),
                &["hits", "raw"]), [1, 1], "{label} submission seal");
            assert_eq!(e1_counts(&report, &format!("NPASS FIXTURE_PHASE label={label} group=packet_release "),
                &["hits", "raw"]), [1, 1], "{label} final owner return");
        }
    });
}

fn under_512_walks(f: &E1Fixture) {
    let start = f.base + 0xb000;
    let end = start + 513 * 20;
    for (at, value) in [
        (f.cb, start), (f.cb + 8, end), (f.cb + 16, start), (f.cb + 24, end),
        (f.frame - 0x58, start), (f.section + 0x40, start),
    ] {
        f.put(at, &value.to_le_bytes());
    }
    let copy = |at, bytes: &mut [u8]| f.copy(at, bytes);
    f.open(Memory::fixture(&copy));
    for i in 0..65u64 {
        if i == 32 { f.put(f.frame - 0x90, &1u32.to_le_bytes()); }
        let draw = start + i * 20;
        f.put(draw + 4, &(i as u32).to_le_bytes());
        f.emit(draw, i);
    }
    f.exit();
    {
        let batch = prepare_submission(crate::gpu::GFX, &[(start, 65 * 5)]);
        let _buffer = batch.buffer(0, false).unwrap();
        let _recording = rres_w::chunk(w_epoch(), start + 65 * 20);
        for i in 0..65 {
            let draw = start + i * 20;
            let _scope = begin_draw(draw, false, || 0, || panic!("clip check is off")).0.unwrap();
            begin_operands(draw, false, None);
            compare_draw(DrawEvidence::cached(None));
        }
    }

    // This walk submits no members, but the span telemetry must still see 513 draws.
    f.put(f.cb + 16, &start.to_le_bytes());
    f.open(Memory::fixture(&copy));
    for i in 0..513 { f.put(start + i * 20, &0xc003_2500u32.to_le_bytes()); }
    f.put(f.cb + 16, &end.to_le_bytes());
    f.exit();
}
