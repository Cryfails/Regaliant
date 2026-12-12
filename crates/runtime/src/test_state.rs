//! (Tests only.) The locks and helpers that keep one test's process-wide state from reaching another test.
//!
//! Rule: one named lock per state group, defined once, here. Every test that touches the group (directly, or through the
//! code it calls) takes that lock, so two tests that share a global never run together. Tests that arm or switch process
//! state for a whole body run in a child process instead (`isolated`), so nothing they set reaches another test.
//!
//! One order, enforced by `GroupLock::lock` itself: group locks by rank (lowest first), then the engine MEM lock, never the
//! reverse. A wrong nesting panics on every run, not only on an unlucky schedule. `hold` takes several groups in rank order.
//! The `MEM_BODY` group stands for "the engine MEM lock across a test body": `np12_unarmed_fixture` and `mem_body` take it
//! first, then MEM, so a test that does not want MEM itself (its code calls MEM) can still exclude those tests.

use std::cell::{Cell, RefCell};

use parking_lot::Mutex;

/// One named test lock. `rank` is its place in the one documented order.
pub(crate) struct GroupLock {
    rank: u8,
    name: &'static str,
    m: Mutex<()>,
}

thread_local! {
    /// The (rank, name) of the groups this thread holds, in the order taken.
    static HELD: RefCell<Vec<(u8, &'static str)>> = const { RefCell::new(Vec::new()) };
    /// Nonzero while this thread holds the engine MEM lock for a test body (see `in_mem`).
    static IN_MEM: Cell<u32> = const { Cell::new(0) };
}

/// A held group lock. Dropping it (also on unwind) releases the lock and clears its rank.
pub(crate) struct GroupGuard {
    rank: u8,
    _g: parking_lot::MutexGuard<'static, ()>,
}

impl Drop for GroupGuard {
    fn drop(&mut self) {
        HELD.with(|h| {
            let mut h = h.borrow_mut();
            if let Some(at) = h.iter().rposition(|&(r, _)| r == self.rank) {
                h.remove(at);
            }
        });
    }
}

impl GroupLock {
    pub(crate) const fn new(rank: u8, name: &'static str) -> Self {
        Self { rank, name, m: Mutex::new(()) }
    }

    pub(crate) const fn name(&self) -> &'static str {
        self.name
    }

    fn check(&self) {
        if IN_MEM.with(Cell::get) > 0 {
            panic!("test lock {} taken while MEM is held", self.name);
        }
        HELD.with(|h| {
            if let Some(&(_, held)) = h.borrow().iter().find(|&&(r, _)| r >= self.rank) {
                panic!("test lock order: {} after {}", self.name, held);
            }
        });
    }

    /// Waits for the group. Panics when the order (lower rank first, MEM last) is broken.
    pub(crate) fn lock(&'static self) -> GroupGuard {
        self.check();
        let g = self.m.lock();
        HELD.with(|h| h.borrow_mut().push((self.rank, self.name)));
        GroupGuard { rank: self.rank, _g: g }
    }

    /// The group if it is free now (the order is still checked).
    pub(crate) fn try_lock(&'static self) -> Option<GroupGuard> {
        self.check();
        let g = self.m.try_lock()?;
        HELD.with(|h| h.borrow_mut().push((self.rank, self.name)));
        Some(GroupGuard { rank: self.rank, _g: g })
    }
}

/// Process-wide state of the report/arm window: `arm`, `arm_window`, `reset` and the counts they write
/// (direct/counts NEXT, NO_TABLE; lower_draw EPOCH).
pub(crate) static ARM: GroupLock = GroupLock::new(10, "ARM");
/// The c2w whole-pass counts, SPOT_EPOCH, ARMED, LEDGER, issues COUNTS, order/capture, span GATE, census ARMED CALLS RING_FULL.
pub(crate) static WHOLE: GroupLock = GroupLock::new(20, "WHOLE");
/// The packet recorder's ACTIVE set (`retain_for_replay` adds to it).
pub(crate) static PACKET: GroupLock = GroupLock::new(30, "PACKET");
/// The reader streams' TAG and ROW_GEN.
pub(crate) static STREAMS: GroupLock = GroupLock::new(40, "STREAMS");
/// The engine image table and its lookup generation, pending set and frame list (`images::IMAGES`).
pub(crate) static IMAGES: GroupLock = GroupLock::new(50, "IMAGES");
/// The rres backing arena.
pub(crate) static BACKING: GroupLock = GroupLock::new(60, "BACKING");
/// The save tool's debt and notes, and the replay ST / CPU_V it feeds.
pub(crate) static SAVE: GroupLock = GroupLock::new(70, "SAVE");
/// The exec write log.
pub(crate) static RANGE_LOG: GroupLock = GroupLock::new(80, "RANGE_LOG");
/// The pipeline cache's BLOCKS.
pub(crate) static PCACHE: GroupLock = GroupLock::new(90, "PCACHE");
/// A real Vulkan device (one at a time: its validation error list and its GPU timer are shared).
pub(crate) static DEVICE: GroupLock = GroupLock::new(120, "DEVICE");
/// The engine MEM lock across a test body (taken before MEM itself).
pub(crate) static MEM_BODY: GroupLock = GroupLock::new(200, "MEM_BODY");

/// Every group, lowest rank first.
pub(crate) static ALL: [&GroupLock; 11] =
    [&ARM, &WHOLE, &PACKET, &STREAMS, &IMAGES, &BACKING, &SAVE, &RANGE_LOG, &PCACHE, &DEVICE, &MEM_BODY];

/// The process device held for one test body: `DEVICE` (one test at a time uses a queue, the validation error list and the GPU timer) and
/// the made device. Vulkan, Threading Behavior: a VkQueue's submit, wait and present need external synchronization, and the engine's queue
/// locks keep one call at a time safe, not a test's whole sequence of submits and waits; two tests on one queue at once is how a parallel
/// run lost the device.
pub(crate) struct DeviceHold {
    _group: GroupGuard,
    pub(crate) ctx: &'static crate::gpu::vk::Ctx,
}

/// `DEVICE`, then the process device (`vk::init`, one `Ctx` per process however many tests ask), and the line every device run prints:
/// `DEVICE-RUN <what>: device '<name>'`. Err (printed as "skipped"): the machine has no usable device. First lock of a test after
/// `isolated`; a test that holds a lower-ranked group takes it before this one (`hold` order).
pub(crate) fn device(what: &str) -> Result<DeviceHold, String> {
    let group = DEVICE.lock();
    if let Err(why) = crate::gpu::vk::init() {
        eprintln!("{what} skipped: no Vulkan device ({why})");
        return Err(why);
    }
    let ctx = crate::gpu::vk::ctx();
    let props = unsafe { ctx.instance.get_physical_device_properties(ctx.pdev) };
    let name = props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    eprintln!("DEVICE-RUN {what}: device '{name}'");
    Ok(DeviceHold { _group: group, ctx })
}

/// Takes several groups in rank order, whatever order they are named in. Panics when one is named twice.
/// Two groups: one `hold` call, first line of the test.
pub(crate) fn hold(groups: &[&'static GroupLock]) -> Vec<GroupGuard> {
    let mut sorted: Vec<&'static GroupLock> = groups.to_vec();
    sorted.sort_by_key(|g| g.rank);
    for pair in sorted.windows(2) {
        assert!(pair[0].rank != pair[1].rank, "test lock {} named twice in one hold", pair[0].name);
    }
    sorted.into_iter().map(GroupLock::lock).collect()
}

/// The marker a test holds while it holds the engine MEM lock itself: no group lock may be taken inside it.
pub(crate) struct InMemGuard;

pub(crate) fn in_mem() -> InMemGuard {
    IN_MEM.with(|c| c.set(c.get() + 1));
    InMemGuard
}

impl Drop for InMemGuard {
    fn drop(&mut self) {
        IN_MEM.with(|c| c.set(c.get() - 1));
    }
}

/// The engine MEM lock held across a whole test body: `MEM_BODY`, then MEM, then the marker (dropped in the reverse order).
pub(crate) struct MemBody {
    _marker: InMemGuard,
    pub(crate) mem: parking_lot::MutexGuard<'static, crate::mem::MemState>,
    _body: GroupGuard,
}

impl std::ops::Deref for MemBody {
    type Target = crate::mem::MemState;
    fn deref(&self) -> &Self::Target {
        &self.mem
    }
}

impl std::ops::DerefMut for MemBody {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.mem
    }
}

/// `IMAGES` and the engine MEM body (the image-table tests that reach `MEM.try_lock`).
pub(crate) fn images() -> Vec<GroupGuard> {
    hold(&[&IMAGES, &MEM_BODY])
}

/// `IMAGES`, `BACKING` and the engine MEM body.
pub(crate) fn images_backing() -> Vec<GroupGuard> {
    hold(&[&IMAGES, &BACKING, &MEM_BODY])
}

/// `images()` if all of it is free now, else nothing (nothing stays held on a failure).
pub(crate) fn try_images() -> Option<Vec<GroupGuard>> {
    let images = IMAGES.try_lock()?;
    let body = MEM_BODY.try_lock()?;
    Some(vec![images, body])
}

/// `WHOLE` and the engine MEM body: the whole-pass tests render census rows, and the census reads MEM with `try_lock`.
pub(crate) fn whole() -> Vec<GroupGuard> {
    hold(&[&WHOLE, &MEM_BODY])
}

pub(crate) fn mem_body() -> MemBody {
    let body = MEM_BODY.lock();
    let mem = crate::mem::MEM.lock();
    MemBody { _marker: in_mem(), mem, _body: body }
}

/// Runs the test body in a child process of the test binary (`--exact <test>`): nothing the body sets reaches another
/// test and nothing another test sets reaches it. First line of the test, before any lock:
/// `if !test_state::isolated(concat!(module_path!(), "::<name>")) { return; }`.
/// Returns true in the child (run the body) and false in the parent (the child already passed; return).
pub(crate) fn isolated(test_path: &str) -> bool {
    isolated_with(test_path, &[])
}

/// `isolated` with extra environment words for the child only.
pub(crate) fn isolated_with(test_path: &str, envs: &[(&str, &str)]) -> bool {
    const CHILD: &str = "DS_TEST_CHILD";
    let (_, test) = test_path.split_once("::").expect("test path");
    if std::env::var(CHILD).as_deref() == Ok(test) {
        return true;
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture", "--test-threads=1", "--include-ignored"])
        .env(CHILD, test)
        .envs(envs.iter().copied())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&result.stdout);
    // A mistyped test name runs zero tests and succeeds: it must not pass.
    assert!(
        result.status.success() && stdout.contains("running 1 test"),
        "child of {test} failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
    false
}

/// A made-up device report for one thread (`vk::border_color_swizzle_from_image` answers it in a test build).
pub(crate) mod device_report {
    use std::cell::Cell;

    thread_local! {
        static BORDER_FROM_IMAGE: Cell<Option<bool>> = const { Cell::new(None) };
        static IMAGE_FORMAT_LIST: Cell<Option<bool>> = const { Cell::new(None) };
        static CUSTOM_BORDER: Cell<Option<(bool, bool, u32)>> = const { Cell::new(None) };
    }

    /// The made-up custom border colour report (`vk::custom_border_offer`): (offered, without format, max samplers), if this thread set one.
    pub(crate) fn custom_border() -> Option<(bool, bool, u32)> {
        CUSTOM_BORDER.with(Cell::get)
    }

    pub(crate) struct CustomBorderGuard(Option<(bool, bool, u32)>);

    /// This thread's device reports the custom border colour feature as `offered`, with or without `customBorderColorWithoutFormat`, and
    /// `max_samplers` as `maxCustomBorderColorSamplers`, until the guard drops.
    pub(crate) fn set_custom_border(offered: bool, without_format: bool, max_samplers: u32) -> CustomBorderGuard {
        CustomBorderGuard(CUSTOM_BORDER.with(|c| c.replace(Some((offered, without_format, max_samplers)))))
    }

    impl Drop for CustomBorderGuard {
        fn drop(&mut self) {
            CUSTOM_BORDER.with(|c| c.set(self.0));
        }
    }

    /// The made-up "image format lists are offered" report (`vk::image_format_list`), if this thread set one.
    pub(crate) fn image_format_list() -> Option<bool> {
        IMAGE_FORMAT_LIST.with(Cell::get)
    }

    pub(crate) struct ListGuard(Option<bool>);

    /// This thread's device reports image format lists as offered (`value`) or not until the guard drops.
    pub(crate) fn set_image_format_list(value: bool) -> ListGuard {
        ListGuard(IMAGE_FORMAT_LIST.with(|c| c.replace(Some(value))))
    }

    impl Drop for ListGuard {
        fn drop(&mut self) {
            IMAGE_FORMAT_LIST.with(|c| c.set(self.0));
        }
    }

    /// The made-up `borderColorSwizzleFromImage`, if this thread set one.
    pub(crate) fn border_from_image() -> Option<bool> {
        BORDER_FROM_IMAGE.with(Cell::get)
    }

    pub(crate) struct ReportGuard(Option<bool>);

    /// This thread reports `value` until the guard drops.
    pub(crate) fn set_border_from_image(value: bool) -> ReportGuard {
        ReportGuard(BORDER_FROM_IMAGE.with(|c| c.replace(Some(value))))
    }

    impl Drop for ReportGuard {
        fn drop(&mut self) {
            BORDER_FROM_IMAGE.with(|c| c.set(self.0));
        }
    }
}

/// The load-thread count a test asked for on this thread (`startup::load_threads` answers it before it reads `DS_LOAD_THREADS`).
pub(crate) fn load_threads() -> Option<usize> {
    LOAD_THREADS.with(Cell::get)
}

thread_local! {
    static LOAD_THREADS: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(crate) struct LoadThreadsGuard(Option<usize>);

/// This thread's shared loads run on `threads` threads until the guard drops.
pub(crate) fn set_load_threads(threads: usize) -> LoadThreadsGuard {
    LoadThreadsGuard(LOAD_THREADS.with(|c| c.replace(Some(threads))))
}

impl Drop for LoadThreadsGuard {
    fn drop(&mut self) {
        LOAD_THREADS.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TA: GroupLock = GroupLock::new(11, "TA");
    static TB: GroupLock = GroupLock::new(12, "TB");

    #[test]
    fn two_orders_cannot_deadlock() {
        // Two threads name the same two groups in opposite orders; `hold` takes them in rank order, so neither can wait on the other.
        let (tx, rx) = std::sync::mpsc::channel();
        for flipped in [false, true] {
            let tx = tx.clone();
            std::thread::spawn(move || {
                for _ in 0..2000 {
                    let _g = if flipped { hold(&[&TB, &TA]) } else { hold(&[&TA, &TB]) };
                }
                tx.send(flipped).unwrap();
            });
        }
        for _ in 0..2 {
            rx.recv_timeout(std::time::Duration::from_secs(20)).expect("a hold order deadlocked");
        }
    }

    #[test]
    fn a_lower_rank_inside_a_higher_one_panics() {
        let wrong = std::panic::catch_unwind(|| {
            let _b = TB.lock();
            let _a = TA.lock();
        });
        let message = *wrong.unwrap_err().downcast::<String>().unwrap();
        assert!(message.contains("test lock order: TA after TB"), "{message}");
        // The unwind cleared both ranks and released both locks.
        drop(TA.lock());
        drop(TB.lock());
        let _a = TA.lock();
        let _b = TB.lock();
        assert!(std::panic::catch_unwind(|| drop(hold(&[&TA, &TA]))).is_err());
        let again = std::panic::catch_unwind(|| {
            let _a = TA.lock();
            let _a2 = TA.lock();
        });
        assert!(again.is_err(), "the same lock twice must panic, not hang");
    }

    #[test]
    fn a_group_inside_mem_panics() {
        {
            let _mem = in_mem();
            let wrong = std::panic::catch_unwind(|| drop(TA.lock()));
            let message = *wrong.unwrap_err().downcast::<String>().unwrap();
            assert!(message.contains("test lock TA taken while MEM is held"), "{message}");
        }
        drop(TA.lock());
    }

    #[test]
    fn ranks_are_unique_and_ordered() {
        for pair in ALL.windows(2) {
            assert!(pair[0].rank < pair[1].rank, "{} then {}", pair[0].name, pair[1].name);
        }
        assert!(std::ptr::eq(ALL[ALL.len() - 1], &MEM_BODY));
        assert!(ALL.iter().all(|l| l.rank != TA.rank && l.rank != TB.rank));
    }

    static BODY_RAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    #[test]
    fn isolated_runs_the_body_in_a_child_only() {
        if !isolated(concat!(module_path!(), "::isolated_runs_the_body_in_a_child_only")) {
            // The parent: the child ran the body (it passed), and nothing it set is here.
            assert!(!BODY_RAN.load(std::sync::atomic::Ordering::SeqCst));
            return;
        }
        assert!(std::env::var("DS_TEST_CHILD").is_ok());
        BODY_RAN.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    #[test]
    fn a_failing_child_fails_the_parent() {
        // The child of the inner test panics on purpose (the env word is set for the child only), so `isolated` panics here.
        let failed = std::panic::catch_unwind(|| {
            isolated_with(
                concat!(module_path!(), "::the_inner_test_of_a_failing_child"),
                &[("DS_TEST_STATE_FAIL", "1")],
            )
        });
        assert!(failed.is_err());
        // A mistyped test name runs zero tests: that fails too.
        let nothing = std::panic::catch_unwind(|| isolated(concat!(module_path!(), "::no_such_test_here")));
        assert!(nothing.is_err());
    }

    #[test]
    fn the_inner_test_of_a_failing_child() {
        // Run on its own it does nothing; `a_failing_child_fails_the_parent` runs it in a child with the word set.
        assert!(std::env::var_os("DS_TEST_STATE_FAIL").is_none(), "the child body fails on purpose");
    }

    #[test]
    fn the_made_up_device_report_is_per_thread_and_restores() {
        assert_eq!(device_report::border_from_image(), None);
        {
            let _t = device_report::set_border_from_image(true);
            assert_eq!(device_report::border_from_image(), Some(true));
            {
                let _f = device_report::set_border_from_image(false);
                assert_eq!(device_report::border_from_image(), Some(false));
            }
            assert_eq!(device_report::border_from_image(), Some(true));
            std::thread::spawn(|| assert_eq!(device_report::border_from_image(), None)).join().unwrap();
        }
        assert_eq!(device_report::border_from_image(), None);
    }
}
