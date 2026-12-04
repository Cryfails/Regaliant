use super::*;
use crate::gpu::native_pass::direct::count_allocations;

// These fixtures exercise the process-wide W0 counters.
pub(super) static WINDOW_TESTS: Mutex<()> = Mutex::new(());

fn move_report(exercise: impl FnOnce()) -> String {
    let _test = WINDOW_TESTS.lock();
    let epoch = 45;
    let walk = (epoch, 1, 2);
    reset(epoch);
    arm_ranges(epoch);
    {
        let _recording = chunk(epoch, 0x2000).unwrap();
        start_part(walk, 0x1000, 0, true, 1, std::iter::empty());
        member(walk, 0, 0x1000, None, || (0, Ok(None)));
        let _packet = packet(0x1000, 0x25);
        batch(29, true);
        exercise();
    }
    let mut out = String::new();
    details::render(&mut out, "W0", "6", epoch, 1, TOTAL[MOVED].load(Relaxed));
    out
}

#[test]
fn rres_w_confirmed_reopen_counts_when_the_part_ends_immediately() {
    let report = move_report(|| {
        batch_close(29, "submit_for", "full");
        batch_open(30, true, 0);
    });
    assert!(report.contains("operation=reserve/full from_batch=29 to_batch=30"));
    assert!(report.contains("parts=1 events=1 detailed=1 unknown=0"), "{report}");
}

#[test]
fn rres_w_tracks_each_unattributed_batch_change_in_one_part() {
    let report = move_report(|| {
        batch(30, true);
        batch(31, true);
        batch(31, true);
    });
    assert!(report.contains("operation=unknown/unknown from_batch=29 to_batch=30"));
    assert!(report.contains("operation=unknown/unknown from_batch=30 to_batch=31"), "{report}");
    assert!(report.contains("parts=1 events=2 detailed=2 unknown=2"), "{report}");
}

#[test]
fn rres_review_short_cached_index_extent_does_not_score() {
    let range = IndexRange { base: 0x1000, bytes: 0x2000 };
    let mut scratch = Scratch::new();
    scratch.fill([(0, Ok(Some(range)))].into_iter());
    let (_, union) = scratch.unions.get_mut(0, &scratch.ids).unwrap();
    let member = scratch.ranges.get_mut(0, &scratch.ids).unwrap();
    for probe in [union, member] {
        let refuse = probe.record_answer(Ok(Handle([1, 0, 0x1000])));
        assert_eq!(refuse.map(Reason::name), Some("index_extent_short"));
        assert!(probe.answer.is_some_and(|answer| answer.is_err()));
        assert!(!probe.compared);
        let full = Handle([1, 0, range.bytes]);
        assert_eq!(probe.record_answer(Ok(full)), None);
        assert_eq!(probe.answer, Some(Ok(full)));
    }
}

#[test]
fn rres_w_index_ranges_are_checked_and_union_can_exceed_sixteen_pages() {
    let index = Some((0x1000, 64_000, 32));
    let a = index_range(index, Some([32, 1, 0, 0, 0])).unwrap().unwrap();
    let b = index_range(index, Some([32, 1, 16_384, 0, 0])).unwrap().unwrap();
    let union = IndexRange { base: a.base, bytes: b.end() - a.base };
    assert_eq!((a.pages(), b.pages(), union.pages()), (1, 1, 17));
    assert_eq!(index_range(index, None), Err(Reason::IndexUnsettled));
    assert_eq!(index_range(index, Some([1, 1, u32::MAX, 0, 0])), Err(Reason::IndexBounds));
    assert_eq!(index_range(index, Some([0, 1, 0, 0, 0])), Ok(None));
    assert_eq!(index_range(index, Some([1, 0, 0, 0, 0])), Ok(None));
}

#[test]
fn rres_w_warmed_tables_clear_after_one_full_part() {
    let mut s = Scratch::new();
    let mut keys = [None; PROBES];
    let mut found = 0;
    let mut overflow = None;
    for slot in 0..4096 {
        let key = Key { kind: VSHARP, program: 1, slot, variant: 0, words: [0; 8] };
        if unit_slot(&s, key).unwrap().0 == 0 {
            if found == PROBES { overflow = Some(key); break; }
            keys[found] = Some(key);
            found += 1;
        }
    }
    assert_eq!(found, PROBES);
    let ((), allocated) = count_allocations(|| {
        for key in keys.into_iter().flatten() {
            let i = unit_slot(&s, key).unwrap().0;
            s.units[i] = Some(Unit { key, answer: Ok(Handle([1, 2, 3])), compared: false, image_gen: 0 });
        }
        assert_eq!(s.units.iter().flatten().count(), PROBES);
        assert!(unit_slot(&s, overflow.unwrap()).is_none());
        s.clear();
        assert_eq!(unit_slot(&s, overflow.unwrap()), Some((0, false)));
    });
    assert_eq!(allocated, 0);
}

#[test]
fn rres_w_two_runs_repeat_and_delta_keep_provenance_separate() {
    let _test = WINDOW_TESTS.lock();
    const E: u64 = 32;
    let walk = (E, 1, 2);
    let sample = Key { kind: TSHARP, program: 1, slot: 1, variant: 0, words: [7; 8] };
    let selected = Handle([8, 0, 0]);
    let range = IndexRange { base: 0x1000, bytes: 4 };
    let inputs = || [(0, Ok(Some(range))), (0, Ok(Some(range))), (1, Ok(Some(range)))].into_iter();
    reset(E);
    let _chunk = chunk(E, 0x2000);
    assert_eq!(part_first(walk, 0), Some(0x2000));
    start_part(walk, 0x1000, 0, true, 1, inputs());
    let (_, allocations) = count_allocations(|| {
        member(walk, 0, 0x1000, Some(0x1014), || (0, Ok(None)));
        try_unit(sample, 0, || Ok(selected));
        compare_unit(sample, Some(selected));
        recorded(1, false);
        remember_full();
        finish_member(0x1000);

        member(walk, 1, 0x1014, Some(0x1028), || (0, Ok(None)));
        recorded(1, true);
        finish_member(0x1014);

        member(walk, 2, 0x1028, Some(0x103c), || (0, Ok(None)));
        try_unit(sample, 0, || panic!("delta should reuse the try answer in this part"));
        compare_unit(sample, Some(selected));
        recorded(1, false);
        finish_member(0x1028);

        member(walk, 3, 0x103c, None, || (0, Ok(None)));
        stopped();
        finish_member(0x103c);
    });
    assert_eq!(allocations, 0);
    let row = &CHECK[TSHARP];
    assert_eq!(row[UNIT_N].load(Relaxed), 1);
    assert_eq!(row[UNIT_OK].load(Relaxed), 1);
    assert_eq!(row[DIRECT].load(Relaxed), 2);
    assert_eq!(row[INHERITED].load(Relaxed), 0);
    assert_eq!(row[9 + Gap::RepeatWords as usize].load(Relaxed), 1);
    assert_eq!(row[9 + Gap::OldStopped as usize].load(Relaxed), 1);
    LOCAL.with_borrow(|l| assert_eq!(l.scratch.as_ref().unwrap().unions.len(), 2));
}
