//! The upload staging lifetime and the settle rule of the walk (`sched.rs`: `HELD_BUDGET`, `over_budget`, `settle_held`,
//! `budget_from_mib`, which `World::settle_over_budget` calls between two commands).
//!
//! Rules (Vulkan spec, `vkDestroyBuffer` and `vkFreeMemory` valid usage; `vkWaitForFences`): a buffer or memory used by submitted
//! commands is destroyed or freed only after they have completed, so the host staging of an upload is kept until a submit that
//! read it has completed. The store counts what it holds (`ImageStore::held_bytes`), the walk settles (submit and wait) once the
//! count passes the budget (1 GiB), and the store frees what it held only after the settle completed (`ImageStore::settled`).
//!
//! `World` owns a `VkRecorder` (a device is needed to make one), so these tests drive the same functions `World::settle_over_budget`
//! calls with a fake store and a fake recorder; a test-only walk calls them before each command as `sched.rs` does.

use super::sched::{HELD_BUDGET, budget_from_mib, over_budget, settle_held};
use super::seam::{BufRef, ImageStore, Io, Recorder, Surface, Use};
use crate::gpu::native_frame::regs::Regs;
use ash::vk;

const MIB: u64 = 1 << 20;

/// A store that holds staging for its uploads until a settle completed (as `NativeImages::hold` and `release_staging` do).
#[derive(Default)]
struct UploadStore {
    held: Vec<u64>,
    /// Bytes ever held, and bytes freed by a settle.
    uploaded: u64,
    freed: u64,
    settled_calls: u32,
    peak: u64,
}

impl UploadStore {
    fn upload(&mut self, bytes: u64) {
        self.held.push(bytes);
        self.uploaded += bytes;
        self.peak = self.peak.max(self.held_bytes());
    }
}

impl ImageStore for UploadStore {
    fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        Err("sampler_unresolved")
    }
    fn written(&self, _base: u64) -> Option<Surface> {
        None
    }
    fn held_bytes(&self) -> u64 {
        self.held.iter().sum()
    }
    fn settled(&mut self, _rec: &mut dyn Recorder) {
        self.freed += self.held_bytes();
        self.held.clear();
        self.settled_calls += 1;
    }
}

/// Counts the settles it is asked for; fails them when `fail`.
#[derive(Default)]
struct SettleRecorder {
    settles: u32,
    fail: bool,
}

impl Recorder for SettleRecorder {
    fn cmd(&mut self) -> vk::CommandBuffer {
        vk::CommandBuffer::null()
    }
    fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
    fn image_use(&mut self, _image: vk::Image, _aspect: vk::ImageAspectFlags, _u: Use) {}
    fn cp_write(&mut self, _dst: BufRef, _words: &[u32]) -> Result<(), &'static str> {
        Ok(())
    }
    fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> {
        Ok(())
    }
    fn cp_fill(&mut self, _dst: BufRef, _value: u32) -> Result<(), &'static str> {
        Ok(())
    }
    fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> {
        Err("no_device")
    }
    fn settle(&mut self) -> Result<(), &'static str> {
        self.settles += 1;
        if self.fail { Err("vk_submit_failed") } else { Ok(()) }
    }
}

/// What the walk does before each command (`World::settle_over_budget`): settle when over the budget.
fn before_command(store: &mut UploadStore, rec: &mut SettleRecorder, budget: u64) -> bool {
    over_budget(store.held_bytes(), budget) && settle_held(store, rec)
}

/// A frame of `n` uploads whose sizes add up to `total` (the last one takes the remainder): the walk's check before each upload, as before each command.
fn frame(total: u64, n: u64, budget: u64) -> (UploadStore, SettleRecorder) {
    let (mut store, mut rec) = (UploadStore::default(), SettleRecorder::default());
    for i in 0..n {
        before_command(&mut store, &mut rec, budget);
        let each = total / n;
        store.upload(if i + 1 == n { total - each * (n - 1) } else { each });
    }
    (store, rec)
}

/// Below the budget and at it (equal is within), no settle call is made and nothing is freed: staging stays held until a submit has
/// completed. Cases: empty store, one byte, the budget less one, exactly the budget; and the measured frames of the title
/// (455 MiB in 11 images) and 4-2 (1003 MiB in 181 images) against the 1 GiB budget (`sched.rs`).
#[test]
fn no_settle_at_or_below_the_budget() {
    assert_eq!(HELD_BUDGET, 1 << 30, "1 GiB");
    let mut rec = SettleRecorder::default();
    for held in [0, 1, HELD_BUDGET - 1, HELD_BUDGET] {
        let mut store = UploadStore::default();
        if held > 0 {
            store.upload(held);
        }
        assert!(!over_budget(held, HELD_BUDGET), "{held} bytes held");
        assert!(!before_command(&mut store, &mut rec, HELD_BUDGET), "{held} bytes held");
        assert_eq!((rec.settles, store.settled_calls, store.freed), (0, 0, 0), "{held} bytes held: no submit, nothing freed");
        assert_eq!(store.held_bytes(), held, "still held");
    }
    for (name, total, n) in [("title", 455 * MIB, 11), ("4-2", 1003 * MIB, 181)] {
        let (store, rec) = frame(total, n, HELD_BUDGET);
        assert_eq!((rec.settles, store.settled_calls), (0, 0), "{name}: no settle at 1 GiB");
        assert_eq!((store.held_bytes(), store.freed), (total, 0), "{name}: the whole frame's staging is still held");
    }
}

/// One byte over the budget: the next command settles once (one submit and wait), the store is told, and its held bytes are zero
/// (everything it held is counted freed); a second check right after settles nothing. A settle that failed tells the store
/// nothing: it keeps its staging (Vulkan: not freed before the submit completed). The measured frame 3 of 1-1 (3161 MiB in 813 images)
/// settles each time the budget is passed: three times, and every uploaded byte is freed or still held.
#[test]
fn one_settle_above_it_and_the_held_bytes_are_freed() {
    let (mut store, mut rec) = (UploadStore::default(), SettleRecorder::default());
    store.upload(HELD_BUDGET + 1);
    assert!(over_budget(store.held_bytes(), HELD_BUDGET));
    assert!(before_command(&mut store, &mut rec, HELD_BUDGET));
    assert_eq!((rec.settles, store.settled_calls), (1, 1), "one settle, the store told once");
    assert_eq!((store.held_bytes(), store.freed), (0, HELD_BUDGET + 1));
    assert!(!before_command(&mut store, &mut rec, HELD_BUDGET), "nothing held: no second settle");
    assert_eq!(rec.settles, 1);

    // A failed submit or wait: the store is not told and holds on to everything.
    let (mut store, mut rec) = (UploadStore::default(), SettleRecorder { fail: true, ..Default::default() });
    store.upload(HELD_BUDGET + 1);
    assert!(!before_command(&mut store, &mut rec, HELD_BUDGET));
    assert_eq!((rec.settles, store.settled_calls, store.freed), (1, 0, 0), "asked once, nothing freed");
    assert_eq!(store.held_bytes(), HELD_BUDGET + 1);

    // 1-1: 3161 MiB in 813 uploads is three settles (floor of 3161 / 1024); the held bytes never pass the budget by more than one upload.
    let (store, rec) = frame(3161 * MIB, 813, HELD_BUDGET);
    assert_eq!((rec.settles, store.settled_calls), (3, 3));
    assert_eq!(store.freed + store.held_bytes(), 3161 * MIB, "every uploaded byte is freed by a settle or still held");
    assert!(store.peak <= HELD_BUDGET + 3161 * MIB / 813 + 1, "peak {} MiB", store.peak / MIB);
    assert!(store.held_bytes() <= HELD_BUDGET);
}

/// `DS_HELD_BUDGET_MIB=<n>`: every form of the value. Unset, empty, not a number, negative or fractional: the 1 GiB budget (nothing
/// changes). A whole number (spaces around it are trimmed): that many MiB; 0 settles on any held byte; a value too large for bytes is
/// the largest budget (never settles), not a wrapped small one. A small budget settles often on the frame that settles three times at
/// 1 GiB, and still frees every byte.
#[test]
fn a_small_budget_from_the_environment_settles_often() {
    for none in [None, Some(""), Some("abc"), Some("-1"), Some("1.5"), Some("0x10"), Some("18446744073709551616")] {
        assert_eq!(budget_from_mib(none), HELD_BUDGET, "{none:?}: the default");
    }
    assert_eq!(budget_from_mib(Some("256")), 256 * MIB);
    assert_eq!(budget_from_mib(Some(" 64 ")), 64 * MIB);
    assert_eq!(budget_from_mib(Some("0")), 0);
    assert_eq!(budget_from_mib(Some("1024")), HELD_BUDGET, "1024 MiB is 1 GiB");
    for huge in ["17592186044416", "18446744073709551615"] {
        assert_eq!(budget_from_mib(Some(huge)), u64::MAX, "{huge} MiB does not wrap");
    }

    let small = budget_from_mib(Some("8"));
    let (store, rec) = frame(3161 * MIB, 813, small);
    // Each upload is about 3.9 MiB: two are within 8 MiB, the third passes it, so the walk settles before every fourth upload (270 of 813).
    assert_eq!(rec.settles, 270, "an 8 MiB budget settles far more often than the 3 times of 1 GiB");
    assert_eq!(rec.settles, store.settled_calls);
    assert_eq!(store.freed + store.held_bytes(), 3161 * MIB);
    assert!(store.peak <= small + 3161 * MIB / 813 + 1, "the budget is passed by at most one upload");
    // Budget 0: every upload is settled before the next command.
    let (store, rec) = frame(100 * MIB, 10, budget_from_mib(Some("0")));
    assert_eq!((rec.settles, store.held.len()), (9, 1), "settled before each of the 9 later uploads, the last still held");
    // A huge budget never settles, even on the 1-1 frame.
    let (store, rec) = frame(3161 * MIB, 813, budget_from_mib(Some("18446744073709551615")));
    assert_eq!((rec.settles, store.held_bytes()), (0, 3161 * MIB));
}
