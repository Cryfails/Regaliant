//! Independent plane owners on graphics and the side batch of a compute slot. No device calls.
use super::{MAX_QUEUES, StagingBook, Timeline};
use crate::gpu::native_frame::{images::{ImageStore, NativeImages}, memstat};
use ash::vk::{Buffer, DeviceMemory, Handle};
use parking_lot::Mutex;
use std::sync::{Arc, atomic::{AtomicU64, Ordering::Relaxed}};

const COPY: u64 = 48 * 24 * 2;
const LARGE: u64 = (16 << 20) + 4;

#[derive(Default)]
struct Queues {
    done: [AtomicU64; 2],
}

impl Timeline for Queues {
    fn recorded_through(&self, slot: usize) -> u64 {
        // Graphics 7 is outstanding. Compute batch 3 -> side -> compute 4, including an otherwise empty join.
        [7, 4][slot]
    }

    fn done(&self, slot: usize) -> u64 { self.done[slot].load(Relaxed) }
    fn lost(&self) -> Option<&'static str> { None }
    fn wait(&self, _: usize, _: usize, _: u64) -> Result<(), &'static str> { panic!("unexpected wait") }
}

fn fake(id: u64) -> (Buffer, DeviceMemory) {
    (Buffer::from_raw(id), DeviceMemory::from_raw(id + 100))
}

#[test]
fn independent_planes_retire_only_after_their_own_slot_including_the_side_join() {
    let mut store = NativeImages::new();
    let queues = Arc::new(Queues::default());
    let freed = Arc::new(Mutex::new(Vec::new()));
    let log = freed.clone();
    let book = Arc::new(StagingBook::with(queues.clone(), u64::MAX, Box::new(move |h| {
        log.lock().push((h.buffer, h.memory));
        memstat::freed(h.bytes, 1);
    }), Box::new(|| {})));
    store.set_live_staging(book.clone());
    store.live_caller(0);
    let main = store.scratch_with(COPY, |size| { assert_eq!(size, 4096); Ok(fake(1)) }).unwrap();
    store.live_caller(1);
    let side = store.scratch_with(COPY, |size| { assert_eq!(size, 4096); Ok(fake(2)) }).unwrap();
    assert!(!main.reused && !side.reused);
    assert_ne!(main.buffer, side.buffer);

    let big = store.scratch_with(LARGE, |size| { assert_eq!(size, 32 << 20); Ok(fake(3)) }).unwrap();
    assert!(!big.reused);
    store.live_caller(0);
    assert_eq!(book.waiting(), (4096, 1));
    let again = store.scratch_with(COPY, |_| panic!("reallocated graphics")).unwrap();
    assert!(again.reused && again.buffer == main.buffer);
    store.scratch_with(LARGE, |_| Ok(fake(4))).unwrap();
    store.stamp_staging();
    assert_eq!(book.waiting(), (8192, 2));
    queues.done[0].store(6, Relaxed);
    queues.done[1].store(3, Relaxed);
    assert_eq!(book.reap(), 0, "the side work has no completed join yet");
    queues.done[1].store(4, Relaxed);
    assert_eq!(book.reap(), 1);
    assert_eq!(*freed.lock(), vec![fake(2)]);
    queues.done[0].store(7, Relaxed);
    assert_eq!(book.reap(), 1);
    assert_eq!(*freed.lock(), vec![fake(2), fake(1)]);
    store.transfers.scratch = None;
}

#[test]
fn same_slot_reuses_after_warmup_and_failed_growth_preserves_it() {
    let mut store = NativeImages::new();
    store.live_caller(MAX_QUEUES - 1);
    let first = store.scratch_with(COPY, |_| Ok(fake(1))).unwrap();
    assert!(!first.reused);
    assert!(store.scratch_with(LARGE, |_| Err("allocation failed".into())).is_err());
    for size in [COPY, 16, 4096] {
        let same = store.scratch_with(size, |_| panic!("unexpected allocation")).unwrap();
        assert!(same.reused && same.buffer == first.buffer);
    }
    assert!(store.scratch_with(u64::MAX, |_| panic!("oversized allocation")).is_err());
    store.live_caller(MAX_QUEUES);
    assert!(store.scratch_with(COPY, |_| panic!("unknown slot")).is_err());
    assert!(store.transfers.staging.is_empty());
    store.transfers.scratch = None;
}
