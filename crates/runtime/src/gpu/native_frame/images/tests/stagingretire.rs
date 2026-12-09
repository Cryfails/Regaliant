//! The live upload queue (`images/stagingretire.rs`, im2 rows 0111 and 0113): the pure line and the shared book with a made-up timeline
//! (no device). What the spine's `Timeline` does (flush, host wait) is its own tests' ground; here a timeline whose counters a test moves.

use super::super::stagingretire::*;
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const MIB: u64 = 1 << 20;

/// A made-up timeline: what each queue has recorded, how far each counter is, whether the device is lost, and what a host wait does.
struct Fake {
    recorded: [AtomicU64; 8],
    done: [AtomicU64; 8],
    lost: Mutex<Option<&'static str>>,
    /// A wait ends with the counter at the value (the device finished it); false: the wait returns and the counter has not moved.
    reach: bool,
    /// A wait is refused by this name.
    refuse: Mutex<Option<&'static str>>,
    waits: Mutex<Vec<(usize, usize, u64)>>,
}

impl Fake {
    fn new(reach: bool) -> Arc<Fake> {
        Arc::new(Fake { recorded: Default::default(), done: Default::default(), lost: Mutex::new(None), reach, refuse: Mutex::new(None), waits: Mutex::new(Vec::new()) })
    }
    fn record(&self, slot: usize, v: u64) {
        self.recorded[slot].store(v, Ordering::Relaxed);
    }
    fn finish(&self, slot: usize, v: u64) {
        self.done[slot].store(v, Ordering::Relaxed);
    }
}

impl Timeline for Fake {
    fn recorded_through(&self, slot: usize) -> u64 {
        self.recorded[slot].load(Ordering::Relaxed)
    }
    fn done(&self, slot: usize) -> u64 {
        self.done[slot].load(Ordering::Relaxed)
    }
    fn lost(&self) -> Option<&'static str> {
        *self.lost.lock()
    }
    fn wait(&self, caller: usize, slot: usize, value: u64) -> Result<(), &'static str> {
        self.waits.lock().push((caller, slot, value));
        if let Some(n) = *self.refuse.lock() {
            return Err(n);
        }
        if self.reach {
            self.done[slot].fetch_max(value, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// A book over `fake` with a budget, which records what it frees (by bytes: each test upload has its own) and how often it waited for idle.
fn book(fake: &Arc<Fake>, budget: u64) -> (Arc<StagingBook>, Arc<Mutex<Vec<u64>>>, Arc<AtomicU64>) {
    let freed = Arc::new(Mutex::new(Vec::new()));
    let idle = Arc::new(AtomicU64::new(0));
    let (f, i) = (freed.clone(), idle.clone());
    let b = StagingBook::with(fake.clone(), budget, Box::new(move |h| f.lock().push(h.bytes)), Box::new(move || {
        i.fetch_add(1, Ordering::Relaxed);
    }));
    (Arc::new(b), freed, idle)
}

fn held(bytes: u64) -> Held {
    Held { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), bytes }
}

fn pop(r: &mut Retire<u32>, done: [u64; 8]) -> Vec<u32> {
    let mut out = Vec::new();
    r.pop_done(&|s| done[s], &mut out);
    out
}

#[test]
fn values_the_counter_reached_are_freed_and_the_rest_wait() {
    let mut r = Retire::new(u64::MAX);
    for (v, id) in [(3, 103u32), (5, 105), (9, 109)] {
        assert_eq!(r.push(0, v, 10, id), Push::Fits);
    }
    assert_eq!((r.len(), r.bytes()), (3, 30));
    // The counter reads 5: values 3 and 5 are done (a value is done when the counter has reached it), 9 is not.
    assert_eq!(pop(&mut r, [5, 0, 0, 0, 0, 0, 0, 0]), vec![103, 105]);
    assert_eq!((r.len(), r.bytes()), (1, 10));
    assert_eq!(pop(&mut r, [8, 0, 0, 0, 0, 0, 0, 0]), Vec::<u32>::new(), "8 is below 9");
    assert_eq!(pop(&mut r, [9, 0, 0, 0, 0, 0, 0, 0]), vec![109]);
    assert!(r.is_empty());
    assert_eq!(r.bytes(), 0);
}

#[test]
fn a_counter_that_has_not_moved_frees_nothing() {
    let mut r = Retire::new(u64::MAX);
    r.push(0, 3, 10, 1u32);
    r.push(1, 1, 10, 2u32);
    for _ in 0..3 {
        assert_eq!(pop(&mut r, [0; 8]), Vec::<u32>::new(), "counters at zero");
    }
    assert_eq!(pop(&mut r, [2, 0, 0, 0, 0, 0, 0, 0]), Vec::<u32>::new(), "queue 0 is below 3, queue 1 has not moved");
    assert_eq!((r.len(), r.bytes()), (2, 20));
}

#[test]
fn each_queue_has_its_own_counter() {
    let mut r = Retire::new(u64::MAX);
    r.push(0, 4, 1, 10u32);
    r.push(1, 4, 1, 11u32);
    r.push(7, 2, 1, 17u32);
    // Queue 0 has reached 4, queue 1 only 3, queue 7 is ahead: another queue's counter frees nothing of this one's.
    assert_eq!(pop(&mut r, [4, 3, 0, 0, 0, 0, 0, 100]), vec![10, 17]);
    assert_eq!(pop(&mut r, [100, 4, 0, 0, 0, 0, 0, 0]), vec![11]);
}

#[test]
fn an_upload_of_a_queue_the_spine_does_not_have_is_freed_by_no_counter_only_by_drain() {
    let mut r = Retire::new(u64::MAX);
    r.push(0, 1, 1, 1u32);
    r.push(8, 0, 1, 8u32);
    r.push(99, 0, 1, 99u32);
    assert_eq!(pop(&mut r, [u64::MAX; 8]), vec![1]);
    assert_eq!(r.oldest(), None, "nothing a counter can free is waiting");
    assert_eq!(r.len(), 2);
    assert_eq!(r.drain(), vec![8, 99], "in push order");
    assert!(r.is_empty());
    assert_eq!(r.bytes(), 0);
}

#[test]
fn the_budget_makes_a_push_report_back_pressure_at_the_oldest_value() {
    let mut r = Retire::new(100);
    // Within the budget, and exactly at it: no pressure.
    assert_eq!(r.push(1, 7, 60, 1u32), Push::Fits);
    assert_eq!(r.push(0, 2, 40, 2u32), Push::Fits);
    assert!(!r.over());
    // One byte over: the oldest is the first push (queue 1, value 7), though queue 0 holds a lower value.
    assert_eq!(r.push(0, 3, 1, 3u32), Push::BackPressure(Oldest { slot: 1, value: 7 }));
    assert!(r.over());
    // The upload that finished the oldest leaves the line within the budget; a pop that frees queue 0's two (bytes 41) does as well.
    assert_eq!(pop(&mut r, [3, 0, 0, 0, 0, 0, 0, 0]), vec![2, 3]);
    assert!(!r.over());
    assert_eq!(r.push(0, 4, 40, 4u32), Push::Fits, "60 + 40 is the budget");
}

#[test]
fn back_pressure_names_the_oldest_even_when_one_upload_alone_passes_the_budget() {
    let mut r = Retire::new(10);
    assert_eq!(r.push(2, 5, 11, 1u32), Push::BackPressure(Oldest { slot: 2, value: 5 }));
}

#[test]
fn a_lower_value_pushed_after_a_higher_one_is_freed_with_it_never_before() {
    let mut r = Retire::new(u64::MAX);
    r.push(0, 9, 1, 1u32);
    r.push(0, 5, 1, 2u32);
    assert_eq!(pop(&mut r, [5, 0, 0, 0, 0, 0, 0, 0]), Vec::<u32>::new());
    assert_eq!(pop(&mut r, [9, 0, 0, 0, 0, 0, 0, 0]), vec![1, 2]);
}

#[test]
fn the_book_stamps_an_upload_with_what_its_queue_has_recorded_and_frees_it_when_the_counter_reaches_it() {
    let fake = Fake::new(false);
    let (b, freed, _) = book(&fake, u64::MAX);
    fake.record(0, 4);
    assert_eq!(b.push(0, held(11)), Push::Fits);
    fake.record(0, 6);
    b.push(0, held(12));
    assert_eq!(b.waiting(), (23, 2));
    fake.finish(0, 3);
    assert_eq!(b.reap(), 0, "the counter is below 4");
    fake.finish(0, 4);
    assert_eq!(b.reap(), 1);
    assert_eq!(*freed.lock(), vec![11]);
    assert_eq!(b.waiting(), (12, 1));
    // The same counter again frees nothing more.
    assert_eq!(b.reap(), 0);
    fake.finish(0, 6);
    assert_eq!(b.reap(), 1);
    assert_eq!(*freed.lock(), vec![11, 12]);
    assert_eq!(b.waiting(), (0, 0));
}

#[test]
fn a_book_within_its_budget_waits_for_nothing() {
    let fake = Fake::new(true);
    let (b, freed, _) = book(&fake, 100);
    fake.record(0, 4);
    b.push(0, held(100));
    assert!(!b.over());
    assert_eq!(b.relieve(0), Ok(()));
    assert!(fake.waits.lock().is_empty(), "no wait under the budget");
    assert!(freed.lock().is_empty(), "nothing freed that was not finished");
    assert_eq!(b.waiting(), (100, 1));
}

#[test]
fn over_the_budget_the_next_command_waits_for_the_oldest_value_and_goes_on_under_the_budget() {
    let fake = Fake::new(true);
    let (b, freed, _) = book(&fake, 100);
    fake.record(0, 3);
    assert_eq!(b.push(0, held(60)), Push::Fits);
    fake.record(0, 5);
    assert_eq!(b.push(0, held(61)), Push::BackPressure(Oldest { slot: 0, value: 3 }));
    assert!(b.over());
    assert_eq!(b.relieve(0), Ok(()));
    assert_eq!(*fake.waits.lock(), vec![(0, 0, 3)], "one wait, for the oldest value, by the caller's queue");
    assert_eq!(*freed.lock(), vec![60]);
    assert!(!b.over());
    assert_eq!(b.waiting(), (61, 1));
    // It was done once: another command under the budget waits for nothing.
    assert_eq!(b.relieve(0), Ok(()));
    assert_eq!(fake.waits.lock().len(), 1);
}

#[test]
fn a_command_of_one_queue_waits_for_the_value_of_another_queue_and_keeps_waiting_until_the_budget_holds() {
    let fake = Fake::new(true);
    let (b, freed, _) = book(&fake, 100);
    fake.record(1, 2);
    b.push(1, held(70));
    fake.record(2, 8);
    b.push(2, held(70));
    fake.record(1, 4);
    b.push(1, held(70));
    assert!(b.over());
    // 210 bytes wait. Queue 0's command waits for queue 1's value 2 (the first push), which frees 70: 140 is still over, so it waits for the
    // next oldest, queue 2's value 8, and goes on with 70 waiting.
    assert_eq!(b.relieve(0), Ok(()));
    assert_eq!(*fake.waits.lock(), vec![(0, 1, 2), (0, 2, 8)]);
    assert_eq!(*freed.lock(), vec![70, 70]);
    assert_eq!(b.waiting(), (70, 1));
}

#[test]
fn a_lost_device_frees_nothing_and_the_command_is_refused_by_name() {
    let fake = Fake::new(true);
    let (b, freed, idle) = book(&fake, 10);
    fake.record(0, 1);
    b.push(0, held(50));
    fake.finish(0, 100);
    *fake.lost.lock() = Some("device_lost_test");
    assert_eq!(b.reap(), 0, "the counter says done, the device is gone: nothing is freed");
    assert_eq!(b.relieve(0), Err("device_lost_test"));
    assert!(fake.waits.lock().is_empty(), "no wait on a lost device");
    assert!(freed.lock().is_empty());
    assert_eq!(b.waiting(), (50, 1), "still held, for the device's teardown");
    assert_eq!(idle.load(Ordering::Relaxed), 0);
}

#[test]
fn a_wait_that_is_refused_stops_by_its_name_and_frees_nothing_that_was_not_finished() {
    let fake = Fake::new(true);
    let (b, freed, _) = book(&fake, 10);
    fake.record(0, 7);
    b.push(0, held(50));
    *fake.refuse.lock() = Some(WAIT_TIMEOUT);
    assert_eq!(b.relieve(0), Err(WAIT_TIMEOUT));
    assert!(freed.lock().is_empty());
    assert_eq!(b.waiting(), (50, 1));
    assert!(b.row().contains("staging_wait_timeouts=1"), "{}", b.row());
    assert!(b.row().contains("staging_back_pressure_waits=1"), "{}", b.row());
    // Another name (the spine's fatal one) is returned as it is and is not counted a timeout.
    *fake.refuse.lock() = Some("spine_stopped_test");
    assert_eq!(b.relieve(0), Err("spine_stopped_test"));
    assert!(b.row().contains("staging_wait_timeouts=1"), "{}", b.row());
}

#[test]
fn a_wait_that_returns_with_the_counter_not_moved_does_not_loop_for_ever() {
    let fake = Fake::new(false);
    let (b, freed, _) = book(&fake, 10);
    fake.record(0, 7);
    b.push(0, held(50));
    b.push(0, held(51));
    // Nothing the timeline does moves the counter: the command goes on after one wait for each upload that waits (the bound), freeing nothing.
    assert_eq!(b.relieve(0), Ok(()));
    assert!(fake.waits.lock().len() <= 3);
    assert!(freed.lock().is_empty());
}

#[test]
fn the_rest_of_the_line_is_freed_after_the_device_is_idle_when_the_book_goes() {
    let fake = Fake::new(false);
    let (b, freed, idle) = book(&fake, u64::MAX);
    fake.record(0, 5);
    b.push(0, held(21));
    b.push(0, held(22));
    drop(b);
    assert_eq!(idle.load(Ordering::Relaxed), 1, "one wait for the device");
    assert_eq!(*freed.lock(), vec![21, 22]);
    // An empty book waits for nothing.
    let (b, freed, idle) = book(&fake, u64::MAX);
    drop(b);
    assert_eq!(idle.load(Ordering::Relaxed), 0);
    assert!(freed.lock().is_empty());
}

#[test]
fn the_row_counts_what_the_line_did() {
    let fake = Fake::new(true);
    let (b, _, _) = book(&fake, 2 * MIB);
    fake.record(0, 1);
    b.push(0, held(MIB));
    b.push(0, held(2 * MIB));
    fake.finish(0, 1);
    b.reap();
    let row = b.row();
    for want in ["staging_pushed=2", "staging_freed=2", "staging_waiting=0", "staging_peak_mib=3", "staging_budget_mib=2", "staging_back_pressure_waits=0"] {
        assert!(row.contains(want), "{want} in {row}");
    }
}

#[test]
fn the_budget_is_the_replays() {
    assert_eq!(BUDGET, 1 << 30);
    assert_eq!(BUDGET, crate::gpu::native_frame::issue::sched::HELD_BUDGET);
}
