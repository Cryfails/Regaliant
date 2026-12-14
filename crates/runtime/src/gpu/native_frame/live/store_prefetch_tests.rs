//! The device-ready store prefetch (`live::prefetch_store`): one load per process whoever asks first, never on the caller that starts it, the
//! same result for every asker, off unless `DS_LIVE_STORE_PREFETCH=1`. No device.

use super::{load_once, prefetch_wanted_by, start_once};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, OnceLock};
use std::time::Duration;

#[test]
fn store_prefetch_is_off_unless_asked_for_on_a_live_shader_object_device() {
    for v in [None, Some(""), Some("0"), Some("true"), Some("yes"), Some(" 1")] {
        assert!(!prefetch_wanted_by(v, true, true), "{v:?}");
    }
    assert!(prefetch_wanted_by(Some("1"), true, true));
    // (No native reader with a store asked for, or a device without the shader objects: the store loads at the install, as before.)
    assert!(!prefetch_wanted_by(Some("1"), false, true));
    assert!(!prefetch_wanted_by(Some("1"), true, false));
}

#[test]
fn store_prefetch_starts_one_load_for_concurrent_starts_and_never_on_the_caller() {
    let started = AtomicBool::new(false);
    let cell: Arc<OnceLock<Result<Arc<u32>, String>>> = Arc::new(OnceLock::new());
    let opens = Arc::new(AtomicUsize::new(0));
    let handles = Mutex::new(Vec::new());
    let gate = Barrier::new(8);
    let starts: usize = std::thread::scope(|s| {
        let hs: Vec<_> = (0..8).map(|_| s.spawn(|| {
            gate.wait();
            let (cell, opens, me) = (cell.clone(), opens.clone(), std::thread::current().id());
            start_once(&started, |f| {
                handles.lock().unwrap().push(std::thread::spawn(f));
                Ok(())
            }, Box::new(move || {
                assert_ne!(std::thread::current().id(), me, "the load ran on the caller");
                let _ = load_once(&cell, || {
                    opens.fetch_add(1, Ordering::SeqCst);
                    Ok(7)
                });
            })).unwrap() as usize
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    assert_eq!(starts, 1, "one start for racing callers");
    for h in handles.into_inner().unwrap() {
        h.join().unwrap();
    }
    assert_eq!(opens.load(Ordering::SeqCst), 1);
    // A later asker (the first install) gets the prefetched value and loads nothing; a later start starts nothing.
    assert_eq!(*load_once(&cell, || -> Result<u32, String> { panic!("loaded twice") }).unwrap(), 7);
    assert!(!start_once(&started, |_| panic!("spawned twice"), Box::new(|| {})).unwrap());
}

#[test]
fn store_prefetch_and_installs_share_one_load_and_its_arc() {
    let cell: OnceLock<Result<Arc<u32>, String>> = OnceLock::new();
    let opens = AtomicUsize::new(0);
    let gate = Barrier::new(6);
    let got: Vec<Arc<u32>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..6).map(|_| s.spawn(|| {
            gate.wait();
            load_once(&cell, || {
                opens.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(20));
                Ok(9)
            }).unwrap()
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(opens.load(Ordering::SeqCst), 1, "the waiters did not load again");
    assert!(got.iter().all(|a| Arc::ptr_eq(a, &got[0])), "one store for every asker");
}

#[test]
fn store_prefetch_failure_is_the_one_error_every_install_stops_with() {
    let cell: OnceLock<Result<Arc<u32>, String>> = OnceLock::new();
    let opens = AtomicUsize::new(0);
    let open = || {
        opens.fetch_add(1, Ordering::SeqCst);
        Err::<u32, String>("the whole-game set is not loaded: made-up reason".to_string())
    };
    let first = load_once(&cell, open).unwrap_err();
    let again = load_once(&cell, open).unwrap_err();
    assert_eq!(opens.load(Ordering::SeqCst), 1, "a failed store is not opened again");
    assert_eq!(first, again);
    // The boot's stop names the root and the load's own words, as without the prefetch.
    let why = super::super::boot::store_stop_reason_at(std::path::Path::new("made-up-prefetch-root"), &again);
    assert!(why.contains("made-up-prefetch-root") && why.contains("made-up reason"), "{why}");
}

#[test]
fn store_prefetch_without_a_thread_leaves_the_load_to_the_install() {
    let started = AtomicBool::new(false);
    let cell: Arc<OnceLock<Result<Arc<u32>, String>>> = Arc::new(OnceLock::new());
    let c = cell.clone();
    let r = start_once(&started, |_| Err(std::io::Error::other("no thread")), Box::new(move || {
        let _ = load_once(&c, || Ok(1));
    }));
    assert!(r.is_err());
    assert!(cell.get().is_none(), "nothing loaded on the caller");
    assert_eq!(*load_once(&cell, || Ok(2)).unwrap(), 2, "the install loads it, as with no prefetch");
}

#[test]
fn store_prefetch_hook_sits_after_the_device_and_the_build_reads_the_one_store() {
    // The reference executor's `exec::enabled` no longer starts the prefetch (a selected native frame never reaches it, and the device it would
    // follow is made by `vk::init` under the same call): the one start is where `vk::init_inner` publishes the device, pinned by the test below.
    let exec = include_str!("../../exec.rs");
    assert_eq!(exec.matches("prefetch_store(").count(), 0, "exec::enabled started the store load again");
    let live = include_str!("../live.rs");
    assert_eq!(live.matches("SavedStore::open_live(").count(), 1, "one opener of the live store: load_store");
    assert!(!live.contains("STORE.set("));
    // The loader's one caller outside a live game host; a live game host takes the runtime host's prepared store instead (`prepared_store`).
    assert_eq!(live.matches("load_store(&root)?").count(), 2, "the engine build and the start-up check read the one store through load_store");
    assert!(live.contains("super::runtime_host::services::prepared_store()"));
}

#[test]
fn store_prefetch_also_starts_where_the_device_is_published_for_the_live_frame() {
    let vk = include_str!("../../vk/mod.rs").replace("\r\n", "\n");
    let body = &vk[vk.find("fn init_inner<").unwrap()..];
    let at = |s: &str| body.find(s).unwrap_or_else(|| panic!("vk::init_inner lost {s}"));
    let (frame, set, types, pre) = (
        at("let live_frame = !tool && crate::gpu::native_frame::live_device_wanted();"),
        at("if CTX.set(ctx).is_err() {"),
        at("crate::info!(\"Vulkan memory types: {}\", ctx_types());"),
        at("if live_frame && native_needs.is_none() {\n            crate::gpu::native_frame::live::prefetch_store();\n        }"),
    );
    assert!(frame < set && set < types && types < pre, "prefetch_store runs for the live frame's device only, after it is published");
    assert!(body[pre..].trim_start_matches(|c: char| c != '}').contains("Ok(())"), "and before init returns");
    assert_eq!(vk.matches("prefetch_store(").count(), 1);
}
