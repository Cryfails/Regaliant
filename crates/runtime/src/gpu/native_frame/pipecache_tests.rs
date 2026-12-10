//! Tests of the per-thread pipeline cache (`pipecache`): made-up keys and programs, no device.

use super::*;
use std::sync::mpsc;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

type Map = PipeMap<u64>;

fn key(vertex: u64) -> PipeKey {
    PipeKey { vertex, pixel: Some(vertex ^ 0x55), instance_slot: None, key: Some(vertex.wrapping_mul(7)), rt: None }
}

/// The answer the made-up store gives for a key: a refusal for every fifth vertex, else a program named by the key.
fn store_answer(k: &PipeKey) -> Answer<u64> {
    if k.vertex % 5 == 0 { Err("recipe_unsupported_mode:test") } else { Ok(Arc::new(k.vertex ^ k.pixel.unwrap_or(1) ^ k.key.unwrap_or(2))) }
}

fn local() -> RefCell<Slots<u64>> {
    RefCell::new(Slots::new())
}

fn same(a: &Answer<u64>, b: &Answer<u64>) -> bool {
    match (a, b) {
        (Ok(a), Ok(b)) => Arc::ptr_eq(a, b),
        (Err(a), Err(b)) => a == b,
        _ => false,
    }
}

#[test]
fn a_hit_returns_the_same_arc_without_taking_the_map_lock() {
    let _g = TEST_COUNTERS.read();
    let map = Arc::new(Map::new());
    let (to_main, from_thread) = mpsc::channel();
    let (to_thread, from_main) = mpsc::channel::<()>();
    let k = key(11);
    let m2 = map.clone();
    let t = std::thread::spawn(move || {
        let tl = local();
        let first = m2.lookup(&tl, &k, || store_answer(&k));
        to_main.send(first.clone()).unwrap();
        from_main.recv().unwrap(); // the main thread now holds the map's lock
        let again = m2.lookup(&tl, &k, || panic!("a hit must not ask the store"));
        to_main.send(again).unwrap();
        tl.borrow().hits()
    });
    let first = from_thread.recv().unwrap();
    let guard = map.map.lock(); // another thread holds the map lock
    to_thread.send(()).unwrap();
    let again = from_thread.recv_timeout(Duration::from_secs(10)).expect("the hit returned while the lock was held");
    drop(guard);
    assert!(same(&first, &again));
    assert_eq!(t.join().unwrap(), 1);
    // The map's own entry is the same Arc too (the single source of truth).
    assert!(same(&map.map.lock().get(&k).cloned().unwrap(), &first));
}

#[test]
fn a_miss_fills_the_slot_and_the_store_is_asked_once() {
    let _g = TEST_COUNTERS.read();
    let map = Map::new();
    let tl = local();
    let k = key(12);
    let asked = AtomicUsize::new(0);
    let a = map.lookup(&tl, &k, || {
        asked.fetch_add(1, Ordering::Relaxed);
        store_answer(&k)
    });
    assert_eq!(tl.borrow().live(map.generation()), 1);
    assert_eq!(tl.borrow().hits(), 0);
    for _ in 0..5 {
        let b = map.lookup(&tl, &k, || {
            asked.fetch_add(1, Ordering::Relaxed);
            store_answer(&k)
        });
        assert!(same(&a, &b));
    }
    assert_eq!(asked.load(Ordering::Relaxed), 1);
    assert_eq!(tl.borrow().hits(), 5);
}

/// Two keys found by search whose slots are equal.
fn colliding_pair() -> (PipeKey, PipeKey) {
    let first = key(1);
    let slot = first.slot();
    let other = (2u64..).map(key).find(|k| k.slot() == slot && *k != first).unwrap();
    (first, other)
}

#[test]
fn two_keys_of_one_slot_give_the_right_program_each_time() {
    let _g = TEST_COUNTERS.read();
    let (a, b) = colliding_pair();
    assert_eq!(a.slot(), b.slot());
    let map = Map::new();
    let tl = local();
    let asked = AtomicUsize::new(0);
    for round in 0..4 {
        for k in [&a, &b] {
            let got = map.lookup(&tl, k, || {
                asked.fetch_add(1, Ordering::Relaxed);
                store_answer(k)
            });
            // Never the other key's program, evicted or not.
            match (&got, store_answer(k)) {
                (Ok(g), Ok(want)) => assert_eq!(**g, *want, "round {round}"),
                (Err(g), Err(want)) => assert_eq!(*g, want),
                _ => panic!("kind differs"),
            }
        }
    }
    // Each eviction goes to the map (a read of an existing entry), never to the store a second time.
    assert_eq!(asked.load(Ordering::Relaxed), 2);
    assert_eq!(tl.borrow().live(map.generation()), 1);
    assert_eq!(tl.borrow().hits(), 0);
}

#[test]
fn a_refusal_is_cached_and_returns_its_name_with_no_second_ask() {
    let _g = TEST_COUNTERS.read();
    let map = Map::new();
    let tl = local();
    for name in ["store_miss", "pixel_input_control", "recipe_unsupported_mode:clause"] {
        let k = PipeKey { vertex: 5, pixel: Some(9), instance_slot: Some(3), key: None, rt: None };
        let k = PipeKey { vertex: k.vertex + name.len() as u64, ..k };
        let asked = AtomicUsize::new(0);
        for _ in 0..3 {
            let got = map.lookup(&tl, &k, || {
                asked.fetch_add(1, Ordering::Relaxed);
                Err(name)
            });
            assert_eq!(got.err(), Some(name));
        }
        assert_eq!(asked.load(Ordering::Relaxed), 1, "{name}");
    }
    assert_eq!(tl.borrow().hits(), 6);
}

#[test]
fn a_generation_bump_drops_every_slot_and_the_map() {
    let _g = TEST_COUNTERS.read();
    let map = Map::new();
    let tl = local();
    let keys: Vec<PipeKey> = (100..160).map(key).collect();
    let old: Vec<Answer<u64>> = keys.iter().map(|k| map.lookup(&tl, k, || store_answer(k))).collect();
    let epoch = map.generation();
    assert!(tl.borrow().live(epoch) > 0);
    map.bump();
    assert_ne!(map.generation(), epoch);
    assert_eq!(tl.borrow().live(map.generation()), 0);
    assert!(map.map.lock().is_empty());
    let asked = AtomicUsize::new(0);
    for (k, before) in keys.iter().zip(&old) {
        let got = map.lookup(&tl, k, || {
            asked.fetch_add(1, Ordering::Relaxed);
            store_answer(k)
        });
        // The reloaded store is asked again for every key (no stale slot answers), and gives a new program (a new Arc).
        if let (Ok(a), Ok(b)) = (&got, before) {
            assert!(!Arc::ptr_eq(a, b));
            assert_eq!(**a, **b);
        }
    }
    assert_eq!(asked.load(Ordering::Relaxed), keys.len());
}

#[test]
fn a_bump_while_the_answer_is_made_leaves_no_entry_behind() {
    let _g = TEST_COUNTERS.read();
    let map = Map::new();
    let tl = local();
    let k = key(33);
    let got = map.lookup(&tl, &k, || {
        map.bump();
        store_answer(&k)
    });
    assert!(got.is_ok());
    assert!(map.map.lock().is_empty());
    assert_eq!(tl.borrow().live(map.generation()), 0);
}

#[test]
fn another_store_never_answers_from_this_stores_slots() {
    let _g = TEST_COUNTERS.read();
    let (a, b) = (Map::new(), Map::new());
    assert_ne!(a.generation(), b.generation());
    let tl = local();
    let k = key(44);
    let from_a = a.lookup(&tl, &k, || Ok(Arc::new(1)));
    let from_b = b.lookup(&tl, &k, || Ok(Arc::new(2)));
    assert_eq!(*from_a.unwrap(), 1);
    assert_eq!(*from_b.unwrap(), 2);
}

#[test]
fn a_miss_that_waits_for_the_lock_is_counted_and_a_hit_is_not() {
    let _g = TEST_COUNTERS.write();
    let map = Arc::new(Map::new());
    let tl = local();
    let k = key(21);
    let _ = map.lookup(&tl, &k, || store_answer(&k)); // fills the slot
    let (_, w0, _) = stats();
    let guard = map.map.lock();
    // A hit while the lock is held: no wait, no map read.
    let _ = map.lookup(&tl, &k, || panic!("hit"));
    drop(guard);
    // A miss on another thread while this one holds the lock waits once.
    let guard = map.map.lock();
    let m2 = map.clone();
    let k2 = key(22);
    let t = std::thread::spawn(move || {
        let tl = local();
        m2.lookup(&tl, &k2, || store_answer(&k2)).is_ok()
    });
    std::thread::sleep(Duration::from_millis(100));
    drop(guard);
    assert!(t.join().unwrap());
    let (_, w1, ns1) = stats();
    assert!(w1 > w0, "the wait was counted");
    assert!(ns1 > 0);
    assert!(status_part().starts_with("pipe map "));
}

/// Every value of each field of the key makes a key of its own: a pair that differs in one field only never shares an answer.
#[test]
fn keys_differing_in_one_field_never_share_an_answer() {
    let _g = TEST_COUNTERS.read();
    let base = PipeKey { vertex: 1, pixel: Some(2), instance_slot: Some(3), key: Some(4), rt: Some(Ok(5)) };
    let variants = [
        PipeKey { vertex: 2, ..base },
        PipeKey { pixel: None, ..base },
        PipeKey { pixel: Some(0), ..base },
        PipeKey { pixel: Some(3), ..base },
        PipeKey { instance_slot: None, ..base },
        PipeKey { instance_slot: Some(0), ..base },
        PipeKey { instance_slot: Some(255), ..base },
        PipeKey { key: None, ..base },
        PipeKey { key: Some(0), ..base },
        PipeKey { key: Some(u64::MAX), ..base },
        PipeKey { rt: None, ..base },
        PipeKey { rt: Some(Ok(0)), ..base },
        PipeKey { rt: Some(Err("store_miss")), ..base },
        PipeKey { rt: Some(Err("pixel_input_control")), ..base },
    ];
    let map = Map::new();
    let tl = local();
    let tag = |k: &PipeKey| -> Answer<u64> { Ok(Arc::new(variants.iter().position(|v| v == k).map_or(1000, |i| i as u64))) };
    let mut all = vec![base];
    all.extend(variants);
    // Twice round: the second round is hits and evictions, and must give the same answer for each key.
    for _ in 0..2 {
        for k in &all {
            let got = map.lookup(&tl, k, || tag(k)).unwrap();
            assert_eq!(*got, *tag(k).unwrap(), "{k:?}");
        }
    }
    let mut seen: Vec<&PipeKey> = all.iter().collect();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), all.len());
}

#[test]
fn the_slot_is_in_range_and_the_same_for_the_same_key() {
    let _g = TEST_COUNTERS.read();
    for v in 0..2000u64 {
        let k = key(v);
        assert!(k.slot() < SLOTS);
        assert_eq!(k.slot(), key(v).slot());
    }
    // The keys spread over the table (not all in a few slots).
    let used: std::collections::BTreeSet<usize> = (0..2000u64).map(|v| key(v).slot()).collect();
    assert!(used.len() > SLOTS / 2, "{} slots used", used.len());
}

/// 10000 made-up keys over 4 threads, each walking them in its own order several times: every answer equals the map's
/// (and the uncached store's), refusals included, and the store is asked at most once a key in all.
#[test]
fn ten_thousand_keys_over_four_threads_give_the_answers_of_the_map() {
    let _g = TEST_COUNTERS.read();
    let map = Arc::new(Map::new());
    let asked = Arc::new(AtomicUsize::new(0));
    let keys: Arc<Vec<PipeKey>> = Arc::new(
        (0..10_000u64)
            .map(|v| PipeKey {
                vertex: v / 3,
                pixel: if v % 7 == 0 { None } else { Some(v % 97) },
                instance_slot: if v % 11 == 0 { Some((v % 5) as u8) } else { None },
                key: if v % 2 == 0 { Some(v) } else { None },
                rt: match v % 13 { 0 => Some(Err("store_miss")), 1 => Some(Ok(v)), _ => None },
            })
            .collect(),
    );
    let mut unique: Vec<PipeKey> = keys.to_vec();
    unique.sort();
    unique.dedup();
    let handles: Vec<_> = (0..4u64)
        .map(|t| {
            let (map, keys, asked) = (map.clone(), keys.clone(), asked.clone());
            std::thread::spawn(move || {
                let tl = local();
                let n = keys.len();
                let mut out = Vec::with_capacity(n * 3);
                for round in 0..3usize {
                    for i in 0..n {
                        let k = &keys[(i * (2 * t as usize + 1) + round * 17 + t as usize) % n];
                        let got = map.lookup(&tl, k, || {
                            asked.fetch_add(1, Ordering::Relaxed);
                            store_answer(k)
                        });
                        out.push((*k, got));
                    }
                }
                (out, tl.borrow().hits())
            })
        })
        .collect();
    let mut hits = 0;
    for h in handles {
        let (out, h_hits) = h.join().unwrap();
        hits += h_hits;
        for (k, got) in out {
            let in_map = map.map.lock().get(&k).cloned().expect("every asked key is in the map");
            assert!(same(&got, &in_map), "{k:?}");
            // Must change nothing: the same answer as the uncached store gives.
            match (&got, store_answer(&k)) {
                (Ok(g), Ok(w)) => assert_eq!(**g, *w),
                (Err(g), Err(w)) => assert_eq!(*g, w),
                _ => panic!("kind differs for {k:?}"),
            }
        }
    }
    // Four threads, so a key may be made by more than one at once, but never more than once a thread.
    assert!(asked.load(Ordering::Relaxed) <= unique.len() * 4);
    assert_eq!(map.map.lock().len(), unique.len());
    assert!(hits > 0);
}

#[test]
fn the_graphics_key_converts_field_for_field() {
    let _g = TEST_COUNTERS.read();
    let g = GraphicsKey { vertex: 9, pixel: Some(8), instance_slot: Some(7), key: Some(6), rt: Some(Err("store_miss")) };
    let k = PipeKey::from(&g);
    assert_eq!((k.vertex, k.pixel, k.instance_slot, k.key, k.rt), (9, Some(8), Some(7), Some(6), Some(Err("store_miss"))));
}
