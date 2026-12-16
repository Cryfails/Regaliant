//! The native executor's GPU side (N4 on N1; docs/NATIVE-DESIGN.md 7a-7d):
//! one device queue, the mirror of the guest span as the memory every
//! command reads and writes by device address, a ring of command records
//! (the SGPR data: one binding for every command, each dispatch pushing its
//! record's dword offset), uploads through a staging ring, and the CP's
//! writes, fills and copies done in the mirror. One command buffer is
//! recorded at a time, with a full memory barrier at its start and before
//! any command that follows a write, and submitted at `flush` with a
//! timeline semaphore's next value.
//!
//! Its user (the in-game verify executor, `native_rt::exec`, and the offline
//! test, `native-gpu exec-test`) writes records with guest addresses and
//! calls [`Exec::place`] to point them at the mirror.

use crate::gpu::{Buffer, Gpu, Mirror};
use crate::record::Writer;

mod gfx;
mod guard;
mod hazard;
mod lc;
pub use lc::{lc_sets_enabled, set_lc_sets};
pub(crate) mod ac;
pub use ac::{ac_label, ac_label_enabled, ac_reserved, init_ac_label, set_ac_label};
mod precise;
pub use precise::{GuestSync, br_precise, set_br_precise};
pub use hazard::{br_clears_enabled, br_hazards_enabled, set_br_clears, set_br_hazards};
mod share;
mod images;
mod defer;
// (Translated modules kept on disk across runs and builds, NATIVE-DESIGN.md 8.1.)
pub mod trcache;
pub use guard::{guard_bytes, GUARD_DISPATCH, GUARD_DRAW};
pub use guard::{lc_gather_enabled, set_lc_gather};

/// Called first on the executor's own threads (the submission thread, the recording worker): its
/// user's placement of them (the runtime's `thread::pin_native`, `DS_NATIVE_AFFINITY`).
pub static THREAD_START: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Nanoseconds since the first call, one clock for every thread of the port's (the chain's stamps,
/// `native_rt::shadow::hand_clock_ns`).
pub fn clock_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + 1
}

/// When the submission thread handed the GPU the submission signalling each timeline value
/// (`clock_ns`), by the value's slot: the chain's GPU part split (`submitted_at`).
static SUB_VALUE: [std::sync::atomic::AtomicU64; 4096] = [const { std::sync::atomic::AtomicU64::new(0) }; 4096];
static SUB_NS: [std::sync::atomic::AtomicU64; 4096] = [const { std::sync::atomic::AtomicU64::new(0) }; 4096];

/// When the submission signalling timeline value `value` was handed to the GPU (`clock_ns`), if
/// it was and its slot holds it still.
pub fn submitted_at(value: u64) -> Option<u64> {
    use std::sync::atomic::Ordering;
    let i = (value % 4096) as usize;
    let t = SUB_NS[i].load(Ordering::Acquire);
    (SUB_VALUE[i].load(Ordering::Acquire) == value && t != 0).then_some(t)
}
pub use share::{PictureLease, PictureSource, share_usage, FgxCopy, SlotHandle, SHARE_SLOTS};
pub use defer::Hook;
pub use gfx::{build_gfx, gpl_in_play, shared_sets_on, BuiltGfx, RECT_PAD, DrawArgs, DynState, GfxDesc, GfxLibs, GfxPipe, Targets, JOIN_EXAMPLE, JOIN_WHY};
#[allow(unused_imports)] // referenced by the optional device creation path
pub(crate) use images::Maintenance8;
pub use images::{block_of, set_tex_auto, set_tex_detail, tex_detail_automatic, tex_less, views_ahead, views_ahead_on, ImageArena, ImageDesc, NImage, Paged, SLAB_BYTES, TEX_AUTO_BELOW_MIB, TOP_ALONE_VIEWS};
use ash::vk;
use std::sync::{Arc, atomic::AtomicU64};
use defer::Cmds;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// The record ring's bytes, and its copy's in video memory. 128 MiB from 2026-11-30 (64 before: a
/// heavy flip wrote ~21,500 records and the executor waited for the ring's room, run -045316);
/// 32 since 2026-12-07: what the GPU had not yet read was at most 6.2 MiB in a walk at the 8 GB
/// card's budget (`Stats::ring_peaks`, NATIVE-FINDINGS.md 2026-12-07).
pub fn ring_bytes() -> u64 {
    32 << 20
}

/// What an image's making says when its format and shape are past the device's limits (the
/// runtime binds a dummy view for it instead of leaving its command out).
pub const PAST_LIMITS: &str = "past the device's limits";
/// What `pipe` is doing (diagnosis, the runtime's watchdog): 0 nothing, 1 translating, 2 the
/// driver making the pipeline (left at 2 after it).
/// The submission thread's sparse binds (`QOp::Bind`): their calls, the time in them and the
/// longest (ns), and those of them with sparse textures' binds (calls, time).
pub static BIND_TIMES: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// `native set satwaits 0|1` (on unless `DS_NATIVE_SAT_WAITS=0`): take image-only and lane
/// waits on the host. Mirror and mixed batches stay on the GPU unless
/// `DS_NATIVE_MIRROR_GPU_WAIT=0` restores the host comparison. A submission
/// waiting for one held the GPU's signals of the submissions around it: the guest thread saw them
/// 0.5-4 ms after the GPU had ended them, and the title's next hand-over waited for that
/// (NATIVE-FINDINGS.md 2026-12-10).
pub static AB_SAT_WAITS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn sat_waits_on() -> bool {
    ab(&AB_SAT_WAITS, || std::env::var("DS_NATIVE_SAT_WAITS").ok().as_deref() != Some("0"))
}

/// `sat_waits_on`'s counts: the waits left out as passed, those waited for on the host, those
/// kept for the GPU (by policy or after a failed host wait), host time and longest wait (ns).
pub static SAT_WAITS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub static PIPE_PHASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The mirror's pages bound by the records' buffer claims (`Exec::place`), bytes: 0 by V#s'
/// ranges, 1 by global pointers with an extent the translator found, 2 by global pointers
/// without one (the writer's default 256 MiB, clamped to the registry's extent), 3 the part of 0
/// by V#s the program writes (all of it in the walks of 2026-12-07: the read-only ones' pages
/// the takes bind first).
pub static MIRROR_GROWN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The most of the mirror a read-only global pointer without an extent the translator found
/// claims (`Exec::place`): the pages the takes copy for it (the walk's `RANGE_CAP`, 64 MiB from
/// its base) and a page of slack for its base's alignment. Past them nothing copies a page in
/// for it, so a page no other claim binds reads zero either way: fresh device memory bound, or
/// nothing bound where the device reads unbound pages as zero (`Gpu::sparse_strict`, else
/// the whole extent is claimed as before). Written ones claim their whole extent (their
/// stores must land). `DS_NATIVE_GLOBAL_CLAIM_CAP=0`: the whole extent always.
pub const GLOBAL_CLAIM_CAP: u64 = (64 << 20) + 4096;

/// A V#'s claim (`Exec::place`) as a global pointer's: a buffer the program only reads claims at
/// most `GLOBAL_CLAIM_CAP` (the takes copy 64 MiB from its base, the same reasoning), a written
/// one at most this, the writer's default extent for a global pointer without one (and a page
/// of slack). The title binds V#s whose records are all but unbounded (4 GiB): claimed whole, one
/// run's three bound 12 GiB of the mirror past anything the takes fill, the video memory ran
/// out and images failed (run -003649, 2026-12-06). `DS_NATIVE_GLOBAL_CLAIM_CAP=0`: whole.
pub const WRITTEN_CLAIM_CAP: u64 = (256 << 20) + 4096;

/// The V#s' claims past `GLOBAL_CLAIM_CAP` (`Exec::place`): how many records claimed less than
/// their range (read-only, written), and the largest such range (guest address, bytes, written).
pub static BUFFER_CAPS: std::sync::Mutex<([u64; 2], (u64, u64, bool))> = std::sync::Mutex::new(([0; 2], (0, 0, false)));

fn global_claim_cap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GLOBAL_CLAIM_CAP").ok().as_deref() != Some("0"))
}

/// The mirror's pages given back unbound only after the work before them (`Exec::mirror_release`);
/// `DS_NATIVE_TRIM_AFTER_WORK=0`: with the next bind as it comes, as before 2026-12-12.
pub fn trim_after_work() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_TRIM_AFTER_WORK").ok().as_deref() != Some("0"))
}

/// The mirror's pages given back through its limbo (`Exec::mirror_release`);
/// `DS_NATIVE_MIRROR_LIMBO=0`: unbound at once by a bind that waits for all the work before it, as
/// before 2026-12-16.
fn mirror_limbo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MIRROR_LIMBO").ok().as_deref() != Some("0"))
}

/// Exact write-backs: a marked module (`Spec::write_marks`) of more blocks than this is made
/// unmarked instead, the runtime writing its stores back by range. (The NVIDIA driver took over
/// 90 s on every marked form of a 299-instruction program, 16,000-37,000 blocks, against 1.8 s
/// for its plain module of 4,627: `native-gpu mark-time`, 2026-11-29.)
pub const MARKED_BLOCKS_MAX: usize = 8000;

/// A module's blocks (its OpLabel instructions).
pub fn spv_blocks(w: &[u32]) -> usize {
    let (mut n, mut i) = (0, 5);
    while i < w.len() {
        let len = (w[i] >> 16) as usize;
        if len == 0 {
            break;
        }
        if w[i] & 0xffff == 248 {
            n += 1;
        }
        i += len;
    }
    n
}

/// The spec without store marks (`MARKED_BLOCKS_MAX`).
pub fn unmarked(spec: &rdna::translate::Spec) -> rdna::translate::Spec {
    let mut s = spec.clone();
    s.write_marks = false;
    s.touch_test = false;
    s.marks_part = false;
    s
}

/// The modules of the pipeline being made (diagnosis: the runtime's watchdog saves them when the
/// driver takes over 10 s on them).
pub static PIPE_MODULES: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new(Vec::new());

/// Alone mode's write-back ring (`wb_copy_many`).
const WB_BYTES: u64 = 32 << 20;
/// Exact write-backs: the gather's ring of records (`rdna::kernels::native_wb_gather`), a power of
/// two (~138 MB of host memory), all of it usable. The title's first gathers left ~23,000 records
/// unconsumed at once (a backlog of ~7,000 and a gather of ~16,000), the level's start fewer; 8,192
/// usable dropped pages there, the fault family's marker (NATIVE-FINDINGS.md 2026-12-04).
pub const WB_RING_RECORDS: u32 = 32768;

/// The runtime's hitch census (its `gpu::hitch`, NATIVE-DESIGN.md 9 step 1): a wait of the
/// executor's thread for its GPU, from `t0` to now, with what it waited for.
pub static HITCH_GPU_WAIT: std::sync::OnceLock<fn(Instant, &str)> = std::sync::OnceLock::new();

fn note_gpu_wait(t0: Instant, what: &str) {
    if let Some(f) = HITCH_GPU_WAIT.get() {
        f(t0, what);
    }
}

/// The runtime's hitch census: a submission's wait for host writes into the staging ring
/// (`host_writes`), from `t0` to now.
pub static HITCH_HOST_WAIT: std::sync::OnceLock<fn(Instant, &str)> = std::sync::OnceLock::new();

/// Host writes into the staging ring made on other threads after the copies that read them were
/// recorded (native textures' first fills, detiled by a thread of their own while the executor
/// goes on, the runtime's `tex::first_fill`): each holds a `HostWrite` until its bytes are
/// written, and a submission waits for those begun before it (`QOp::Submit`'s `host`).
pub mod host_writes {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex};

    static NEXT: AtomicU64 = AtomicU64::new(1);
    static PENDING: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
    static DONE: Condvar = Condvar::new();
    static WAITS: AtomicU64 = AtomicU64::new(0);
    static WAIT_NS: AtomicU64 = AtomicU64::new(0);

    /// A write begun: done when dropped (its thread's unwinding included).
    pub struct HostWrite(u64);

    impl Drop for HostWrite {
        fn drop(&mut self) {
            PENDING.lock().unwrap_or_else(|p| p.into_inner()).remove(&self.0);
            DONE.notify_all();
        }
    }

    /// A write begun now, before the submission of the copy that reads its bytes.
    pub fn begin() -> HostWrite {
        let id = NEXT.fetch_add(1, Ordering::SeqCst);
        PENDING.lock().unwrap_or_else(|p| p.into_inner()).insert(id);
        HostWrite(id)
    }

    /// The writes begun so far: a submission's mark.
    pub fn mark() -> u64 {
        NEXT.load(Ordering::SeqCst)
    }

    /// Waits until every write begun before `mark` is done: whether it waited.
    pub fn wait(mark: u64) -> bool {
        let mut g = PENDING.lock().unwrap_or_else(|p| p.into_inner());
        if g.first().is_none_or(|&f| f >= mark) {
            return false;
        }
        let t = std::time::Instant::now();
        while g.first().is_some_and(|&f| f < mark) {
            g = DONE.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        WAITS.fetch_add(1, Ordering::Relaxed);
        WAIT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }

    /// The submissions that waited and their time waiting, since boot.
    pub fn waited() -> (u64, u64) {
        (WAITS.load(Ordering::Relaxed), WAIT_NS.load(Ordering::Relaxed))
    }
}

/// A submission's wait for the host writes begun before `mark` (`host_writes`), noted for the
/// hitch census when it waited.
fn wait_host_writes(mark: u64) {
    let t = Instant::now();
    if host_writes::wait(mark) {
        if let Some(f) = HITCH_HOST_WAIT.get() {
            f(t, "a submission waiting for textures' fills");
        }
    }
}

/// The ring's records as made (`enable_marks`; a power of two): the guest thread's apply reads it.
pub static WB_RING_N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(WB_RING_RECORDS);
/// Whether the gather's ring is in cached host memory (`Gpu::buffer_cached`; logged by the runtime).
pub static WB_RING_CACHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The runtime's submit timeline (a diagnosis): while on, each submission's GPU span as its
/// timestamps give it (its timeline value, start and end in ns of the GPU's clock) kept for the
/// runtime to log (`take_gpu_spans`).
pub static TL_GPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TL_SPANS: std::sync::Mutex<Vec<(u64, u64, u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// The GPU spans kept while `TL_GPU` was on, since the last call.
/// While `TL_GPU` is on: each submission's value and the values it waits for (with one lane, the
/// binds' timeline), and each sparse bind's value on the binds' timeline with its clock (`clock_ns`)
/// before and after the call.
static TL_SUBS: std::sync::Mutex<Vec<(u64, Vec<u64>)>> = std::sync::Mutex::new(Vec::new());
static TL_BINDS: std::sync::Mutex<Vec<(u64, u64, u64, [usize; 5])>> = std::sync::Mutex::new(Vec::new());
pub fn take_gpu_subs() -> (Vec<(u64, Vec<u64>)>, Vec<(u64, u64, u64, [usize; 5])>) {
    (TL_SUBS.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default(), TL_BINDS.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default())
}
pub fn take_gpu_spans() -> Vec<(u64, u64, u64, u64)> {
    TL_SPANS.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default()
}

/// Exact write-backs: the gather's pipeline and its ring (host-visible: the header's head,
/// consumed, dropped and list count, then the records).
pub struct WbGather {
    pipeline: vk::Pipeline,
    vec4_pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    pub ring: Buffer,
    /// A bit a page of the map's window: the pages whose stores are written back (the host sets
    /// them, the gather reads them).
    pub wanted: Buffer,
    /// The ring's head right after each gather (`WB_HEADS` of them, by the gather's number): the
    /// records a gather's act may write to guest memory. (The head read when the act was made
    /// counted the slots of later gathers the GPU was running, not yet written.) Then as many of
    /// the landed list's head (`rdna::kernels::WB_LANDED_N`).
    pub heads: Buffer,
    /// Gathers recorded.
    pub n: u64,
    /// A u64 a `WB_TABLE_BLOCK` block of the window (host-visible, mapped): the device address of
    /// the block's guest memory imported, 0 none (the gather's binding 3: its pages' marked dwords
    /// stored straight into guest memory; the runtime's imports fill it).
    pub table: Buffer,
}

/// The gather's table's block (`WbGather::table`): the guest mappings' granularity.
pub const WB_TABLE_BLOCK: u64 = 16 << 10;

/// Exact write-backs: the gathers whose heads are kept (`WbGather::heads`).
pub const WB_HEADS: u64 = 4096;
/// The staging ring's bytes (uploads and readbacks; a texture's part larger than it is refused):
/// up to 255 MiB of them in flight at the arrivals' fills (NATIVE-FINDINGS.md 2026-12-07).
pub fn staging_bytes() -> u64 {
    256 << 20
}
/// A rendering instance's targets (`Exec::open_pass`): draws with equal keys share one.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PassKey {
    colors: [vk::ImageView; 8],
    n: usize,
    depth: vk::ImageView,
    stencil: bool,
    extent: (u32, u32),
}

/// A host-visible ring the GPU reads from (the staging ring, the records' ring): each submission
/// that used it, its (lap, the ring's head after it, timeline value). Bytes the lap before wrote
/// are written again once the submission that used them is done, not after all the executor's
/// work: a wait for all of it at every wrap was ~8 ms a flip of the staging ring at the main
/// menu (~25 MiB a flip through it), and ~33 ms every ~350 flips of the records' ring.
#[derive(Default)]
struct RingMarks {
    lap: u64,
    marked: u64,
    marks: VecDeque<(u64, u64, u64)>,
    /// The newest mark dropped as done (`passed`): its lap and head.
    done_at: (u64, u64),
}

impl RingMarks {
    /// A submission (timeline value `value`) used the ring up to `head`.
    fn submitted(&mut self, head: u64, value: u64) {
        if head != self.marked {
            self.marks.push_back((self.lap, head, value));
            self.marked = head;
        }
    }

    /// The ring starts its next lap.
    fn wrap(&mut self) {
        self.lap += 1;
        self.marked = 0;
    }

    /// The timeline value to wait for before writing up to `hi` this lap: the lap before's first
    /// submission whose head reached it (those before it are older), else its last.
    fn need(&self, hi: u64) -> Option<u64> {
        let prev = self.lap.wrapping_sub(1);
        self.marks.iter().find(|m| m.0 == prev && m.1 >= hi).or_else(|| self.marks.iter().rev().find(|m| m.0 < self.lap)).map(|m| m.2)
    }

    /// The marks older than `v` (done) dropped.
    fn passed(&mut self, v: u64) {
        while self.marks.front().is_some_and(|m| m.2 < v) {
            if let Some(m) = self.marks.pop_front() {
                self.done_at = (m.0, m.1);
            }
        }
    }

    /// The ring's bytes from the newest submission done by timeline value `done` to `head` (`size`
    /// a lap): those the GPU may still read or not yet handed to it (`Stats::ring_peaks`).
    fn in_flight(&self, head: u64, size: u64, done: u64) -> u64 {
        let (lap, at) = self.marks.iter().rev().find(|m| m.2 <= done).map_or(self.done_at, |m| (m.0, m.1));
        if lap == self.lap {
            head.saturating_sub(at)
        } else if lap + 1 == self.lap {
            // (The lap before's bytes from there to its last submission's head: a lap ends where
            // the next piece did not fit.)
            let end = self.marks.iter().rev().find(|m| m.0 == lap).map_or(at, |m| m.1).max(at);
            (end - at + head).min(size)
        } else {
            size
        }
    }
}

/// Probes (`Exec::probe`): host-visible slots for reads of the mirror that do not wait.
pub const PROBE_SLOTS: usize = 1024;
pub const PROBE_BYTES: u64 = 256;
/// The largest single copy through the staging ring.
const CHUNK: usize = 32 << 20;
/// The zero page (out-of-range reads).
pub const ZERO_BYTES: u64 = 64 << 10;
/// The LOD statistics past the zero page (`rdna::translate::native::NATIVE_LOD_STATS_AT`): each
/// bank's finest mip (dwords 0..256, 15: none), then the sampling lanes' counts.
pub const LOD_STATS_BYTES: u64 = rdna::translate::LOD_STATS_DWORDS as u64 * 4;
const LOD_MIN_BYTES: u64 = 256 * 4;
/// GetLodStats readback slots (as main's `lodstats::RING`).
pub const LOD_SLOTS: u64 = 16;
const _: () = assert!(ZERO_BYTES == rdna::translate::native::NATIVE_LOD_STATS_AT as u64);
/// The execution counts past the LOD statistics (`Spec::exec_counts`, diagnosis: four dwords a
/// slot, `rdna::translate::native::COUNT_SLOTS` slots), zero at the start and read back by
/// `counts_take`.
pub const COUNTS_BYTES: u64 = rdna::translate::native::COUNT_SLOTS as u64 * 16;
const _: () = assert!(ZERO_BYTES + LOD_STATS_BYTES == rdna::translate::native::NATIVE_COUNTS_AT as u64);

fn vkr<T>(r: Result<T, vk::Result>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

/// A compute program's pipeline for the executor (one per program, group
/// size, RSRC2 and wave size).
pub struct Pipe {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: lc::Set,
    /// The translation's and the driver's time to make it, and the translation's alone.
    pub made_in: Duration,
    pub translated_in: Duration,
    /// The modes the translation ran the program in (lockstep, wave masks,
    /// subgroup waves, per-subgroup appends, lanes known active).
    pub modes: String,
    /// Its stores mark their dwords (exact write-backs; false where the spec asked for none or
    /// the marked module was too big, `MARKED_BLOCKS_MAX`).
    pub marked: bool,
    /// The marked module's blocks when it was too big (0 otherwise).
    pub heavy: usize,
    /// Made in the translator's batched compute mode (`Spec::batched`): its direct dispatches of
    /// one row join a run (`CsRun`), any other gets `BATCH_SINGLE` with its record's offset.
    pub batched: bool,
    /// Translated with the wave as one subgroup (`Spec::wave_sg`): 32 invocations a workgroup.
    pub wave_sg: bool,
    /// Its set's bindings (lane 0's written-bit map at `marks_at`), and lane 1's set binding lane
    /// 1's map, made at its first dispatch there (`Exec::lane_set`).
    binds: Vec<(u32, vk::DescriptorType, vk::Buffer, u64)>,
    marks_at: Option<usize>,
    set1: std::cell::OnceCell<(vk::DescriptorPool, lc::Set)>,
}

/// What a compute pipeline needs from the device, for threads other than the executor's
/// (`Exec::pipe_factory`): pipelines built ahead of their first dispatch (`build_compute`). The
/// driver's cache is internally synchronized: pipelines made on several threads at once share it.
#[derive(Clone)]
pub struct PipeFactory {
    device: ash::Device,
    pcache: vk::PipelineCache,
    /// The pipeline store (`Gpu::store`): pipelines made from its files, else through `pcache`.
    store: Option<std::sync::Arc<crate::store::Store>>,
    heap_layout: vk::DescriptorSetLayout,
    /// `Gpu::gfx_libs`: graphics pipelines by stage.
    gfx_libs: Option<std::sync::Arc<GfxLibs>>,
}

/// The device's part of pipeline making for other threads (`Exec::pipe_factory`; the
/// preparation's, which makes no executor).
pub fn factory_of(g: &crate::gpu::Gpu) -> PipeFactory {
    PipeFactory { device: g.device.clone(), pcache: g.pcache, store: g.store.clone(), heap_layout: g.heap_layout, gfx_libs: g.gfx_libs.clone() }
}

impl PipeFactory {
    pub fn device(&self) -> &ash::Device {
        &self.device
    }
    /// Graphics pipelines by stage, where the device has them (`GfxLibs`).
    pub fn gfx_libs(&self) -> Option<&GfxLibs> {
        self.gfx_libs.as_deref()
    }
}

impl Built {
    /// Its pipeline and layouts destroyed (the preparation's: made for the store, not kept).
    pub fn destroy(self, d: &ash::Device) {
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// A compute pipeline made off the executor's thread, its descriptor set not yet made
/// (`Exec::pipe_from`, on the executor's thread: the set binds the executor's buffers).
pub struct Built {
    pub pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    bindings: Vec<rdna::translate::Binding>,
    pub made_in: Duration,
    pub translated_in: Duration,
    /// The worker thread's CPU time for it (its cycles, set by the runtime's workers; zero
    /// where made elsewhere).
    pub cpu_in: Duration,
    modes: String,
    marked: bool,
    heavy: usize,
    batched: bool,
    wave_sg: bool,
}

/// `DS_NATIVE_SPV_DUMP=<dir>` (diagnosis, 2026-12-13): each compute module the driver is given,
/// written there as `<kind><key>.spv` by its store key, so a pipeline a crash list or a driver
/// fault line names is found again (with `DS_NATIVE_PORTABLE=1 DS_NATIVE_WAVESG=0` this RTX 4090
/// translates as AMD's cards do); written once a key.
fn spv_dump(kind: char, key: u64, code: &[u32]) {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| std::env::var_os("DS_NATIVE_SPV_DUMP").map(std::path::PathBuf::from).filter(|d| std::fs::create_dir_all(d).is_ok())) else { return };
    let path = dir.join(format!("{kind}{key:016x}.spv"));
    if !path.exists() {
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = std::fs::write(path, bytes);
    }
}

/// A program's compute pipeline (`spec` carries its group size, RSRC2 and wave size): its native
/// module translated (made again unmarked when its marked form is too big, `MARKED_BLOCKS_MAX`),
/// its layouts and the pipeline made through the driver's cache. On any thread
/// (`PipeFactory`); its descriptor set is the executor's (`Exec::pipe_from`).
pub fn build_compute(f: &PipeFactory, hash: u64, insts: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec) -> Result<Built, String> {
    use rdna::translate::BindingKind as K;
    let t = Instant::now();
    // (Translated once ever: `trcache`.)
    let mut out = trcache::translate(hash, insts, plan, spec)?;
    let mut marked = out.bindings.iter().any(|b| matches!(b.kind, K::Marks));
    let mut heavy = 0;
    if marked && spv_blocks(&out.spirv) > MARKED_BLOCKS_MAX {
        heavy = spv_blocks(&out.spirv);
        out = trcache::translate(hash, insts, plan, &unmarked(spec))?;
        marked = false;
    }
    if let Ok(mut m) = PIPE_MODULES.lock() {
        *m = vec![out.spirv.clone()];
    }
    let translated_in = t.elapsed();
    let mut b0 = Vec::new();
    for b in &out.bindings {
        let ty = match b.kind {
            K::SgprUniform => vk::DescriptorType::UNIFORM_BUFFER,
            K::SgprData | K::Buffer(_) | K::Gds | K::Debug | K::Watchdog | K::LodStats | K::Marks => vk::DescriptorType::STORAGE_BUFFER,
            K::Address(_) => continue,
            ref k => return Err(format!("binding {k:?} in a native module")),
        };
        b0.push(vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::ALL));
    }
    let d = &f.device;
    let set_layout = vkr(unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b0), None) }, "set 0 layout")?;
    let sets = [set_layout, f.heap_layout];
    let pc = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: crate::gpu::PUSH_BYTES }];
    let layout = match vkr(unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pc), None) }, "pipeline layout") {
        Ok(l) => l,
        Err(e) => {
            unsafe { d.destroy_descriptor_set_layout(set_layout, None) };
            return Err(e);
        }
    };
    let made = (|| {
        // (The module as the device takes it already, `trcache::translate`; `DS_NATIVE_COLD=1`:
        // unique to the boot, `gpu::cold`.)
        let code = crate::gpu::cold_code(&out.spirv);
        let sm = vkr(unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }, "shader module")?;
        let stage = crate::gpu::stage_info(vk::ShaderStageFlags::COMPUTE, sm);
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let r = match &f.store {
            Some(s) => {
                // (Keyed by what the driver is given: the code, set 0's bindings, the push
                // constants; NATIVE-DESIGN.md 9 step 3.)
                let mut k = crate::store::Key::new(b"c1");
                k.words(&code);
                for b in &b0 {
                    k.u64(b.binding as u64);
                    k.u64(b.descriptor_type.as_raw() as u64);
                }
                k.u64(crate::gpu::PUSH_BYTES as u64);
                spv_dump('c', k.get(), &code);
                s.make(d, 'c', k.get(), &|cache, flags| {
                    let mut i = info[0];
                    i.flags = flags;
                    crate::gpu::driver_call(3, || unsafe { d.create_compute_pipelines(cache, &[i], None) }).map(|v| v[0]).map_err(|(_, e)| e)
                })
                .map(|(p, _)| p)
            }
            None => crate::gpu::driver_call(3, || unsafe { d.create_compute_pipelines(f.pcache, &info, None) }).map(|v| v[0]).map_err(|(_, e)| e),
        };
        unsafe { d.destroy_shader_module(sm, None) };
        r.map_err(|e| format!("compute pipeline: {e:?}"))
    })();
    match made {
        Ok(pipeline) => Ok(Built {
            pipeline,
            layout,
            set_layout,
            bindings: out.bindings.clone(),
            made_in: t.elapsed(),
            translated_in,
            cpu_in: Duration::ZERO,
            modes: format!("lockstep {}, wave masks {}, subgroup waves {}, the wave as one subgroup {}, subgroup appends {}, known active {}; warnings: {}", out.lockstep, out.wave_masks, out.sg_waves, out.wave_sg, out.sg_appends, out.known_active, if out.warnings.is_empty() { "none".to_string() } else { out.warnings.join("; ") }),
            marked,
            heavy,
            batched: spec.batched,
            wave_sg: out.wave_sg,
        }),
        Err(e) => {
            unsafe {
                d.destroy_pipeline_layout(layout, None);
                d.destroy_descriptor_set_layout(set_layout, None);
            }
            Err(e)
        }
    }
}

/// Consecutive direct dispatches of one row of a program made batched (`Pipe::batched`) kept for
/// one dispatch (`Exec::crun`): each workgroup's table entry (its command's record offset in
/// dwords, its x within that command) in the record ring, the copies of their records' loads, and
/// recorded as one dispatch of all their workgroups (`record_run`). Main's front end merges such
/// runs the same way; one-group dispatches by the thousand a heavy flip (two programs 1,300 times
/// each) ran one after another on the GPU, ~10 us each, ~30 ms a flip (run -235325).
pub(crate) struct CsRun {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: lc::Set,
    /// The table's byte offset in the ring, its workgroups so far.
    table: u64,
    groups: u32,
    copies: Vec<vk::BufferCopy>,
    /// The guest ranges its dispatches write (`Exec::disp_writes`).
    writes: Vec<(u64, u64)>,
    /// The last dispatch's checkpoint marker and program (`checkpoint`).
    marker: Option<u64>,
    hash: u64,
    /// Its program when its dispatch is recorded inside a label range (`Exec::label_next`), or 0.
    label: u64,
}

/// Indirect dispatches between two of the title's ordering points (`dispatch_stretch`), recorded
/// together when anything else is (`end_pass`): their records' copies, their guard passes, one
/// barrier, then the dispatches in order. A guard pass and its barrier a dispatch made each wait
/// for the one before (~30 us each, two stretches of 173 in a flip of Doran's walk, ~11 ms of the
/// GPU's time, run -214210's GPU profile), where the title lets them overlap.
pub(crate) struct IStretch {
    copies: Vec<vk::BufferCopy>,
    guards: Vec<guard::GuardJob>,
    items: Vec<IItem>,
    /// The guest ranges its dispatches write: a dispatch whose arguments or records' loads they
    /// hold begins a new stretch, after a full barrier.
    writes: Vec<(u64, u64)>,
}

/// One dispatch of a stretch: its pipeline, its record's offset pushed, its guarded arguments, its
/// checkpoint marker and program (`checkpoint`).
pub(crate) struct IItem {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: lc::Set,
    push: u32,
    buf: vk::Buffer,
    off: u64,
    marker: Option<u64>,
    hash: u64,
    /// Its program when it is recorded inside a label range (`Exec::label_next`), or 0.
    label: u64,
}

/// A stretch's dispatches at most.
const STRETCH_MAX: usize = 1024;

/// With the lanes, a wait across lanes submits the lane's work before it without the wait
/// (`Exec::lane_wait`); `DS_NATIVE_LANES_SPLIT=0`: that work waits too, in one submission with
/// the work after the wait.
pub fn lanes_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LANES_SPLIT").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_LANES_SERIAL=1`: the lanes' serial first form (every change of lane waits for the
/// other lane's last submission), for comparing with the waits of the title's order.
pub fn lanes_serial() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LANES_SERIAL").ok().as_deref() == Some("1"))
}

/// With the lanes (`DS_NATIVE_LANES=1`): their join at the guest points on a queue of its own
/// (`Exec::join`, `Gpu::jqueue`; `DS_NATIVE_LANES_JOIN=0` off). Without it lane 0's work after a
/// guest point waited for all of lane 1's work before it (its submission waited on lane 1's
/// timeline, so lane 0's value covered both): ~35-45 times a walking flip neither lane's work could
/// run beside the other's past that point. With it the guest points, the retirements, the probes
/// and the frames in flight are keyed by the join's timeline, which passes a value once both
/// lanes have passed what was submitted before it; the lanes' queues wait only where the title's
/// order needs it (`lane_wait`).
fn join_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LANES").ok().as_deref() == Some("1") && std::env::var("DS_NATIVE_LANES_JOIN").ok().as_deref() != Some("0"))
}

/// Binds `Exec::bind_ahead` sent early (counted, reported with the submission thread's interval).
pub static BINDS_AHEAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `DS_NATIVE_BIND_AHEAD=0`: the claims' bind only at the window's end (`Exec::flush_lane`), as
/// before 2026-12-16 (the A/B arm of the early bind); on by default.
fn bind_ahead_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_BIND_AHEAD").ok().as_deref() != Some("0"))
}

/// The bind queue's early send (`Exec::bind_ahead`): the claims of a submission window go out in one
/// bind at its end (`flush`), after the whole recording, and the submission then waits for it. The
/// window's first claims go out at once instead, on the bind queue, so the bind runs while the
/// rest is recorded; the later claims ride the flush's bind as before (neighbouring runs merge
/// there). At most one early bind a window.
#[derive(Default, Debug)]
struct BindWindow {
    sent: bool,
}

impl BindWindow {
    /// Whether a bind may go out early: with the submission thread, binds waiting, and none sent
    /// early in this window.
    fn allow(&self, thread: bool, pending: bool) -> bool {
        thread && pending && !self.sent
    }

    fn sent(&mut self) {
        self.sent = true;
    }

    /// The window ended (`flush`).
    fn reset(&mut self) {
        self.sent = false;
    }
}

/// The lanes' join (`join_on`): its timeline and the last value submitted.
struct Join {
    sem: vk::Semaphore,
    value: u64,
    ac_ready: bool,
    ac_routing: bool,
}

/// `DS_NATIVE_GUARD_FOLLOW=1`: a run's indirect records laid end to end by the guard pass
/// (`guard_alloc`'s `follow`). Off by default since 2026-12-01 ~06:25: after it came in, 3 of 6
/// short tests drew large flat-coloured shapes over the courtyard's walls (runs -045704, -050226,
/// -051629; none of ~25 before), as draws reading wrong records would; not yet explained.
pub(crate) fn guard_follow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GUARD_FOLLOW").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_MDI_CENSUS=1` (diagnosis): `Stats::mdi_draws` and the rest counted.
pub(crate) fn mdi_census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MDI_CENSUS").ok().as_deref() == Some("1"))
}

/// A draw's dynamic state as one number (`mdi_census`; slow, its `Debug` form hashed).
pub(crate) fn state_sig(s: &gfx::DynState) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    format!("{s:?}").hash(&mut h);
    h.finish()
}

/// The executor's queue operations, its submissions and the mirror's sparse binds, done in order on
/// a thread of their own (`Submitter`; on, `DS_NATIVE_SUBMIT_THREAD=0` off): a submission cost the
/// executor's thread ~70 us, ~2.7 ms of a walking flip's ~38 (NATIVE-FINDINGS.md 2026-12-02), and
/// the lanes (NATIVE-DESIGN.md 7m) need many more. Nothing else uses the queue while the executor
/// plays (`Gpu::run` and the waited binds are the tools' and the set-up's); the executor's end
/// stops the thread before it waits for the device.
pub fn submit_thread_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_SUBMIT_THREAD").ok().as_deref() != Some("0"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BindKind {
    Mirror,
    Image,
    Mixed,
}

impl BindKind {
    fn of(sb: &crate::gpu::SparseBinds) -> Self {
        if sb.binds.is_empty() && sb.marks.is_none() {
            Self::Image
        } else if sb.images.is_empty() && sb.tails.is_empty() {
            Self::Mirror
        } else {
            Self::Mixed
        }
    }

    fn gpu_wait(self, mirror_gpu: bool) -> bool {
        mirror_gpu && self != Self::Image
    }
}

// flush_lane sends each lane's latest bind value in FIFO order. Even after a host
// wait, keep its identity for the second lane. Joins use other semaphores.
#[derive(Default)]
struct BindOrder {
    latest: Option<(vk::Semaphore, u64, BindKind)>,
    pending: bool,
    /// The newest bind's proof record (`Ahead`), set by `note_ahead`.
    ahead: Option<(vk::Semaphore, u64, Ahead)>,
}

/// Why the submission thread waits on the CPU for a bind (the bind queue's proof counter): the
/// newest graphics submission queued before the bind (`work`) and whether it was still running when
/// the bind call returned (`pending`). A bind that is slow only because the driver runs it behind
/// the graphics work queued ahead of it shows `pending` at the call and `work` passed by the time
/// the host wait ends (`BindProof`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Ahead {
    work: Option<(vk::Semaphore, u64)>,
    pending: bool,
}

/// The proof counter's counts for a reporting interval: host waits made for a bind (`waited`),
/// those whose graphics work ahead was still pending when the bind call returned (`pending`), and
/// of those the ones where that work had passed when the wait ended (`after`: the bind passed only
/// after the work ahead did). `after` close to `pending` proves the driver runs binds behind the
/// graphics work queued before them; the bind queue is then the fix, else it is the wrong one.
#[derive(Default, Debug, PartialEq, Eq)]
struct BindProof {
    waited: u64,
    pending: u64,
    after: u64,
}

impl BindProof {
    /// A host wait for a bind with `ahead` ended; `work_passed` is whether its work ahead had
    /// passed by then.
    fn note(&mut self, ahead: Ahead, work_passed: bool) {
        self.waited += 1;
        if ahead.pending {
            self.pending += 1;
            if work_passed {
                self.after += 1;
            }
        }
    }
}

fn bind_proof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (A diagnostic: off in play, `DS_NATIVE_BIND_PROOF=1` for the boot that proves the cause.)
    *ON.get_or_init(|| std::env::var("DS_NATIVE_BIND_PROOF").ok().as_deref() == Some("1"))
}

/// Whether `sem` has passed `value` (a lost device's all-ones value is not a pass).
fn counter_passed(device: &ash::Device, sem: vk::Semaphore, value: u64) -> bool {
    unsafe { device.get_semaphore_counter_value(sem) }.is_ok_and(|c| c >= value && c != u64::MAX)
}

impl BindOrder {
    fn submitted(&mut self, sem: vk::Semaphore, value: u64, kind: BindKind) {
        self.latest = Some((sem, value, kind));
        self.pending = true;
    }

    fn note_ahead(&mut self, sem: vk::Semaphore, value: u64, a: Ahead) {
        self.ahead = Some((sem, value, a));
    }

    fn ahead_of(&self, sem: vk::Semaphore, value: u64) -> Option<Ahead> {
        self.ahead.filter(|&(s, v, _)| (s, v) == (sem, value)).map(|(_, _, a)| a)
    }

    fn kind(&self, sem: vk::Semaphore, value: u64) -> Option<BindKind> {
        self.latest.filter(|&(s, v, _)| (s, v) == (sem, value)).map(|(_, _, k)| k)
    }

    fn chain(&self, waits: &mut Vec<(vk::Semaphore, u64)>) {
        // Sparse batches can finish out of order. Order their timeline signals
        // independently of the work waits protecting moved or released pages.
        if let Some((s, v, _)) = self.latest.filter(|_| self.pending) {
            waits.push((s, v));
        }
    }

    // The host path returns None if already passed, otherwise its result
    // and elapsed ns. A timeout or failed verification must keep the GPU wait.
    fn keep_wait(
        &mut self, point: (vk::Semaphore, u64), sat: bool, mirror_gpu: bool,
        interval: &mut SubmitInterval, host: impl FnOnce() -> Option<(bool, u64)>,
    ) -> bool {
        let kind = self.kind(point.0, point.1);
        if sat && !kind.is_some_and(|k| k.gpu_wait(mirror_gpu)) {
            let attempt = host();
            if let (Some(k), Some((_, ns))) = (kind, attempt) {
                let c = interval.counts(k);
                c.host += 1;
                c.ns += ns;
            }
            if attempt.is_none_or(|(ok, _)| ok) {
                if kind.is_some() {
                    self.pending = false;
                }
                return false;
            }
        }
        if let Some(k) = kind {
            interval.counts(k).gpu += 1;
        }
        true
    }
}

#[derive(Default)]
struct BindCounts {
    host: u64,
    ns: u64,
    gpu: u64,
}

#[derive(Default)]
struct SubmitInterval {
    mirror: BindCounts,
    image: BindCounts,
    mixed: BindCounts,
    calls: u64,
    pairs: u64,
    proof: BindProof,
}

impl SubmitInterval {
    fn counts(&mut self, kind: BindKind) -> &mut BindCounts {
        match kind {
            BindKind::Mirror => &mut self.mirror,
            BindKind::Image => &mut self.image,
            BindKind::Mixed => &mut self.mixed,
        }
    }

    fn report(&mut self, flip: u64) {
        let s = std::mem::take(self);
        let line = format!(
            "native exec: 600 flips through {flip}, sparse host waits: mirror {} ({:.3} ms), image {} ({:.3} ms), mixed {} ({:.3} ms), GPU waits mirror/image/mixed {}/{}/{}, vkQueueSubmit calls {} ({} pairs), binds waited {}, work ahead at the call {}, passed only after it {}, binds sent ahead {}",
            s.mirror.host, s.mirror.ns as f64 / 1e6, s.image.host, s.image.ns as f64 / 1e6,
            s.mixed.host, s.mixed.ns as f64 / 1e6, s.mirror.gpu, s.image.gpu, s.mixed.gpu, s.calls, s.pairs,
            s.proof.waited, s.proof.pending, s.proof.after, BINDS_AHEAD.swap(0, std::sync::atomic::Ordering::Relaxed),
        );
        if let Some(log) = crate::gpu::LOG.get() {
            log(&line);
        } else {
            eprintln!("{line}");
        }
    }
}

/// A queue operation for the `Submitter`.
enum QOp {
    /// End of a reporting interval, after the preceding queue operations.
    Report(u64),
    /// The mirror's binds on `buffer` (the graphics queue's) and the sparse textures', signalling
    /// `sem` at `value`, after `waits` (none but for pages moved, `Exec::bind_after_work`).
    Bind { sb: crate::gpu::SparseBinds, sem: vk::Semaphore, value: u64, waits: Vec<(vk::Semaphore, u64)>, retirement: Option<Arc<AtomicU64>> },
    /// Command buffers on `queue` after `waits` (each before all commands), signalling `sem` at
    /// `value`, once the host writes begun before `host` are done (`host_writes`).
    /// (And once the views made ahead sent before `views` are written, `images::views_ahead`.)
    Submit { queue: vk::Queue, cbs: Vec<SubCb>, waits: Vec<(vk::Semaphore, u64)>, sem: vk::Semaphore, value: u64, host: u64, views: u64 },
    /// The recording worker's results (`RecWorker::rx`), handed over before the first submission
    /// with a batch of its: the thread waits for the batches, the executor goes on.
    Results(std::sync::mpsc::Receiver<(u64, Result<Vec<vk::CommandBuffer>, String>)>),
}

/// A submission's command buffer: one recorded, or a batch the recording worker records (its job),
/// taken by the submission thread from the worker's results before it submits. The executor waited
/// for them itself before: 8.1% of its thread at the level load (profile run -034057), most of
/// its ~3.8 ms a flip "submitting", NATIVE-FINDINGS.md 2026-12-03.
enum SubCb {
    Cb(vk::CommandBuffer),
    Job(u64),
}

type Recorded = Result<Vec<vk::CommandBuffer>, String>;

// At most one adjacent, ready submission. No new host or view dependencies,
// no joins or waits, no crossing a bind, queue change, or interval boundary.
// Leave a rejected operation and any prefetched results for the usual path.
fn ready_followup(
    next: &mut Option<QOp>, queue: vk::Queue, sem: vk::Semaphore, value: u64, host: u64, views: u64,
    results: Option<&std::sync::mpsc::Receiver<(u64, Recorded)>>,
    held: &mut std::collections::HashMap<u64, Recorded>,
) -> Option<(u64, Vec<vk::CommandBuffer>)> {
    let QOp::Submit { queue: q, sem: s, value: v, cbs, waits, host: h, views: w } = next.as_ref()? else { return None };
    if *q != queue || *s != sem || *v != value.checked_add(1)? || *h > host || *w > views || !waits.is_empty() || cbs.is_empty() {
        return None;
    }
    let mut ready = Vec::new();
    for part in cbs {
        match part {
            SubCb::Cb(cb) => ready.push(*cb),
            SubCb::Job(id) => {
                // Poll once per missing job. Never wait for the recorder here.
                if !held.contains_key(id) {
                    let (key, r) = results?.try_recv().ok()?;
                    held.insert(key, r);
                }
                ready.extend_from_slice(held.get(id)?.as_ref().ok()?);
            }
        }
    }
    let signal = *v;
    for part in cbs {
        if let SubCb::Job(id) = part {
            held.remove(id);
        }
    }
    *next = None;
    Some((signal, ready))
}

fn note_submitted(queue: vk::Queue, sem: vk::Semaphore, value: u64, waits: Vec<(vk::Semaphore, u64)>, at: u64) {
    use std::sync::atomic::Ordering;
    if TL_GPU.load(Ordering::Relaxed) {
        if let Ok(mut v) = TL_SUBS.lock() {
            if v.len() < 100_000 {
                v.push((value, waits.iter().map(|w| w.1).collect()));
            }
        }
    }
    sub_log(SubRec { queue, waits, sem, value, bind: false });
    let i = (value % 4096) as usize;
    SUB_VALUE[i].store(0, Ordering::Release);
    SUB_NS[i].store(at, Ordering::Release);
    SUB_VALUE[i].store(value, Ordering::Release);
}

/// With the lanes (`DS_NATIVE_LANES=1`): the submission thread's last 4,096 queue operations
/// (the queue, its waits, its signal, whether a bind), for `stall_report`.
struct SubRec {
    queue: vk::Queue,
    waits: Vec<(vk::Semaphore, u64)>,
    sem: vk::Semaphore,
    value: u64,
    bind: bool,
}
static SUB_LOG: std::sync::Mutex<std::collections::VecDeque<SubRec>> = std::sync::Mutex::new(std::collections::VecDeque::new());
/// The queues' and semaphores' names for `stall_report` (registered as they are made).
static SYNC_NAMES: std::sync::Mutex<Vec<(u64, &'static str)>> = std::sync::Mutex::new(Vec::new());

fn sub_log(r: SubRec) {
    if !lanes_named() {
        return;
    }
    let mut g = SUB_LOG.lock().unwrap_or_else(|p| p.into_inner());
    if g.len() >= 4096 {
        g.pop_front();
    }
    g.push_back(r);
}

fn lanes_named() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LANES").ok().as_deref() == Some("1"))
}

/// A queue or semaphore named for `stall_report`.
pub(crate) fn sync_name(raw: u64, name: &'static str) {
    if lanes_named() {
        SYNC_NAMES.lock().unwrap_or_else(|p| p.into_inner()).push((raw, name));
    }
}

/// A stalled GPU's account with the lanes (the guest thread's long wait): for each queue its first
/// logged operation not signalled yet, with each wait's semaphore now against the value it waits
/// for, and how many of its operations are not done.
pub fn stall_report(device: &ash::Device) -> String {
    use ash::vk::Handle;
    let names = SYNC_NAMES.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let name = |raw: u64| names.iter().find(|n| n.0 == raw).map_or(format!("{raw:#x}"), |n| n.1.to_string());
    let g = SUB_LOG.lock().unwrap_or_else(|p| p.into_inner());
    let now = |s: vk::Semaphore| unsafe { device.get_semaphore_counter_value(s) }.map_or("?".to_string(), |v| v.to_string());
    let mut first: Vec<(vk::Queue, usize, u32)> = Vec::new();
    for (i, r) in g.iter().enumerate() {
        let done = unsafe { device.get_semaphore_counter_value(r.sem) }.is_ok_and(|v| v >= r.value);
        if done {
            continue;
        }
        match first.iter_mut().find(|f| f.0 == r.queue) {
            Some(f) => f.2 += 1,
            None => first.push((r.queue, i, 1)),
        }
    }
    let mut out = Vec::new();
    for (q, i, n) in first {
        let r = &g[i];
        let waits: Vec<String> = r.waits.iter().map(|&(s, v)| format!("{} {} (now {})", name(s.as_raw()), v, now(s))).collect();
        out.push(format!("queue {}: {n} not done, the first a {} signalling {} {} (now {}), waiting for [{}]", name(q.as_raw()), if r.bind { "bind" } else { "submission" }, name(r.sem.as_raw()), r.value, now(r.sem), waits.join(", ")));
    }
    if out.is_empty() {
        "every logged operation done".to_string()
    } else {
        out.join("; ")
    }
}

/// The executor's submission thread (`submit_thread_on`): the operations sent, in order; how many
/// are done, its own time, and the first error it met (the executor's next send returns it, as
/// the failed submission would have).
struct Submitter {
    tx: Option<std::sync::mpsc::Sender<QOp>>,
    thread: Option<std::thread::JoinHandle<()>>,
    sent: u64,
    done: std::sync::Arc<std::sync::atomic::AtomicU64>,
    ns: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Its time waiting for the recording worker's batches (`SubCb::Job`), not in `ns`.
    jw: std::sync::Arc<std::sync::atomic::AtomicU64>,
    err: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

impl Submitter {
    fn start(device: ash::Device, bind_queue: vk::Queue, gfx_queue: vk::Queue, lanes: Option<[vk::Semaphore; 2]>) -> Result<Submitter, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Mutex};
        let (tx, rx) = std::sync::mpsc::channel::<QOp>();
        let done = Arc::new(AtomicU64::new(0));
        let ns = Arc::new(AtomicU64::new(0));
        let jw = Arc::new(AtomicU64::new(0));
        let err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let (d2, n2, j2, e2) = (done.clone(), ns.clone(), jw.clone(), err.clone());
        let thread = std::thread::Builder::new()
            .name("native-submit".into())
            .spawn(move || {
                if let Some(f) = THREAD_START.get() {
                    f();
                }
                // (The recording worker's results once handed over, and those taken ahead of their
                // submission.)
                let mut results: Option<std::sync::mpsc::Receiver<(u64, Recorded)>> = None;
                let mut held: std::collections::HashMap<u64, Recorded> = std::collections::HashMap::new();
                let mirror_gpu = std::env::var("DS_NATIVE_MIRROR_GPU_WAIT").ok().as_deref() == Some("1"); // 12-15: off by default (DLSS 1-1 misses 9.2 % on vs 1.2 % off)
                let pair = std::env::var("DS_NATIVE_SUBMIT_PAIR").ok().as_deref() == Some("1");
                let mut binds = BindOrder::default();
                let mut interval = SubmitInterval::default();
                // (The bind proof counter: the last graphics submission queued, and the counts
                // kept apart from `interval` while a wait's closure holds it.)
                let proof_on = bind_proof_on();
                let mut last_gfx: Option<(vk::Semaphore, u64)> = None;
                let mut proof = BindProof::default();
                // Reuse the wait arrays across driver calls. A GPU wait should
                // not add three allocations to each mirror submission.
                let mut wait_handles = Vec::with_capacity(3);
                let mut wait_values = Vec::with_capacity(3);
                let mut stages = Vec::with_capacity(2);
                let mut failed = false;
                let mut next = None;
                while let Some(op) = next.take().or_else(|| rx.recv().ok()) {
                    // Never enqueue a wait for a signal that failed to submit.
                    // Drain the inbox for stop(), keeping the recorder receiver alive.
                    if failed {
                        if let QOp::Results(r) = op {
                            results = Some(r);
                        }
                        d2.fetch_add(1, Ordering::Release);
                        continue;
                    }
                    let t0 = Instant::now();
                    let mut waited = 0u64;
                    let mut consumed = 1;
                    let r = match op {
                        QOp::Report(flip) => {
                            interval.proof = std::mem::take(&mut proof);
                            interval.report(flip);
                            Ok(())
                        }
                        QOp::Results(r) => {
                            results = Some(r);
                            Ok(())
                        }
                        QOp::Bind { sb, sem, value, mut waits, retirement } => {
                            binds.chain(&mut waits);
                            let bi = sb.infos();
                            let (ii, io) = sb.image_infos();
                            let (sems, vals) = ([sem], [value]);
                            wait_handles.clear();
                            wait_values.clear();
                            for &(s, v) in &waits {
                                wait_handles.push(s);
                                wait_values.push(v);
                            }
                            let mut ts = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals).wait_semaphore_values(&wait_values);
                            let info = [vk::BindSparseInfo::default().buffer_binds(&bi).image_binds(&ii).image_opaque_binds(&io).wait_semaphores(&wait_handles).signal_semaphores(&sems).push_next(&mut ts)];
                            let tb = Instant::now();
                            let r = crate::gpu::driver_call(0, || {
                                let _q = crate::gpu::queue_lock();
                                unsafe { device.queue_bind_sparse(bind_queue, &info, vk::Fence::null()) }
                            }).map_err(|e| format!("bind sparse: {e:?}"));
                            if r.is_ok() {
                                binds.submitted(sem, value, BindKind::of(&sb));
                                if proof_on {
                                    // (Was the graphics work queued before this bind still
                                    // running when the call returned?)
                                    let pending = last_gfx.is_some_and(|(s, v)| !counter_passed(&device, s, v));
                                    binds.note_ahead(sem, value, Ahead { work: last_gfx, pending });
                                }
                            }
                            // Renew credit only after the driver has consumed this batch.
                            drop(retirement);
                            sub_log(SubRec { queue: bind_queue, waits, sem, value, bind: true });
                            if TL_GPU.load(Ordering::Relaxed) {
                                if let Ok(mut v) = TL_BINDS.lock() {
                                    if v.len() < 100_000 {
                                        let n = [
                                            sb.binds.iter().filter(|b| b.memory != vk::DeviceMemory::null()).count(),
                                            sb.binds.iter().filter(|b| b.memory == vk::DeviceMemory::null()).count(),
                                            sb.marks.as_ref().map_or(0, |m| m.1.len()),
                                            sb.images.iter().map(|i| i.1.len()).sum(),
                                            sb.tails.iter().map(|i| i.1.len()).sum(),
                                        ];
                                        v.push((value, clock_ns() - tb.elapsed().as_nanos() as u64, clock_ns(), n));
                                    }
                                }
                            }
                            let ns = tb.elapsed().as_nanos() as u64;
                            BIND_TIMES[0].fetch_add(1, Ordering::Relaxed);
                            BIND_TIMES[1].fetch_add(ns, Ordering::Relaxed);
                            BIND_TIMES[2].fetch_max(ns, Ordering::Relaxed);
                            if !ii.is_empty() || !io.is_empty() {
                                BIND_TIMES[3].fetch_add(1, Ordering::Relaxed);
                                BIND_TIMES[4].fetch_add(ns, Ordering::Relaxed);
                            }
                            r
                        }
                        QOp::Submit { queue, cbs: parts, waits, sem, value, host, views } => (|| {
                            // (Its copies' bytes written first, and its views: waits not in the
                            // thread's own time.)
                            let th = Instant::now();
                            wait_host_writes(host);
                            images::views_ahead::wait(views);
                            waited += th.elapsed().as_nanos() as u64;
                            let mut cbs = Vec::with_capacity(parts.len());
                            for p in parts {
                                match p {
                                    SubCb::Cb(c) => cbs.push(c),
                                    SubCb::Job(id) => {
                                        let tw = Instant::now();
                                        let r = loop {
                                            if let Some(r) = held.remove(&id) {
                                                break r;
                                            }
                                            match results.as_ref().map(|x| x.recv()) {
                                                Some(Ok((k, r))) => {
                                                    held.insert(k, r);
                                                }
                                                _ => break Err("the recording worker is gone".to_string()),
                                            }
                                        };
                                        waited += tw.elapsed().as_nanos() as u64;
                                        cbs.extend(r?);
                                    }
                                }
                            }
                            // Keep the exact semaphore/value at ALL_COMMANDS for both lanes.
                            // No counter query or host wait for a batch touching the mirror.
                            let mut waits = waits;
                            let sat = !waits.is_empty() && sat_waits_on();
                            waits.retain(|&(s, v)| {
                                let host = ac::host_allowed(sat, lanes, s);
                                let ahead = binds.ahead_of(s, v);
                                let keep = binds.keep_wait((s, v), host, mirror_gpu, &mut interval, || {
                                    let passed = || unsafe { device.get_semaphore_counter_value(s) }.is_ok_and(|c| c >= v && c != u64::MAX);
                                    if passed() {
                                        SAT_WAITS[0].fetch_add(1, Ordering::Relaxed);
                                        return None;
                                    }
                                    let tw = Instant::now();
                                    let (ss, vv) = ([s], [v]);
                                    let ok = unsafe { device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&ss).values(&vv), 1_000_000_000) }.is_ok() && passed();
                                    let ns = tw.elapsed().as_nanos() as u64;
                                    waited += ns;
                                    if ok {
                                        SAT_WAITS[1].fetch_add(1, Ordering::Relaxed);
                                        if let Some(a) = ahead {
                                            let passed = a.work.is_some_and(|(ws, wv)| counter_passed(&device, ws, wv));
                                            proof.note(a, passed);
                                        }
                                    }
                                    SAT_WAITS[3].fetch_add(ns, Ordering::Relaxed);
                                    SAT_WAITS[4].fetch_max(ns, Ordering::Relaxed);
                                    Some((ok, ns))
                                });
                                if keep {
                                    SAT_WAITS[2].fetch_add(1, Ordering::Relaxed);
                                }
                                keep
                            });
                            wait_handles.clear();
                            wait_values.clear();
                            for &(s, v) in &waits {
                                wait_handles.push(s);
                                wait_values.push(v);
                            }
                            stages.resize(waits.len(), vk::PipelineStageFlags::ALL_COMMANDS);
                            let (sems, vals) = ([sem], [value]);
                            let mut ts = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals).wait_semaphore_values(&wait_values);
                            let mut si0 = vk::SubmitInfo::default().command_buffers(&cbs).signal_semaphores(&sems);
                            if !wait_handles.is_empty() {
                                si0 = si0.wait_semaphores(&wait_handles).wait_dst_stage_mask(&stages);
                            }
                            let first = si0.push_next(&mut ts);
                            let submit = |infos: &[vk::SubmitInfo<'_>]| {
                                let _q = crate::gpu::queue_lock();
                                unsafe { device.queue_submit(queue, infos, vk::Fence::null()) }
                            };
                            let follow = if pair && !cbs.is_empty() {
                                next = rx.try_recv().ok();
                                ready_followup(&mut next, queue, sem, value, host, views, results.as_ref(), &mut held)
                            } else {
                                None
                            };
                            // Distinct VkSubmitInfos preserve both ordered timeline
                            // signals and both command buffer boundaries in one call.
                            let r = if let Some((v, more)) = &follow {
                                consumed = 2;
                                interval.pairs += 1;
                                let values = [*v];
                                let mut timeline = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
                                let second = vk::SubmitInfo::default().command_buffers(more).signal_semaphores(&sems).push_next(&mut timeline);
                                submit(&[first, second])
                            } else {
                                submit(&[first])
                            }.map_err(|e| format!("submit: {e:?}"));
                            interval.calls += 1;
                            if r.is_ok() {
                                let at = clock_ns();
                                note_submitted(queue, sem, value, waits, at);
                                let mut newest = value;
                                if let Some((v, _)) = follow {
                                    note_submitted(queue, sem, v, Vec::new(), at);
                                    newest = v;
                                }
                                if queue == gfx_queue {
                                    last_gfx = Some((sem, newest));
                                }
                            }
                            r
                        })(),
                    };
                    if let Err(e) = r {
                        failed = true;
                        let mut g = e2.lock().unwrap_or_else(|p| p.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                    n2.fetch_add((t0.elapsed().as_nanos() as u64).saturating_sub(waited), Ordering::Relaxed);
                    j2.fetch_add(waited, Ordering::Relaxed);
                    d2.fetch_add(consumed, Ordering::Release);
                }
            })
            .map_err(|e| format!("the submission thread: {e}"))?;
        Ok(Submitter { tx: Some(tx), thread: Some(thread), sent: 0, done, ns, jw, err })
    }

    /// Hands `op` over; the first error the thread met before instead (a lost device).
    fn send(&mut self, op: QOp) -> Result<(), String> {
        if let Some(e) = self.err.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            return Err(e);
        }
        self.tx.as_ref().ok_or("no submission thread")?.send(op).map_err(|_| "the submission thread ended".to_string())?;
        self.sent += 1;
        Ok(())
    }

    /// Waits until every operation sent is done (or the thread is gone).
    fn drain(&self) {
        while self.done.load(std::sync::atomic::Ordering::Acquire) < self.sent {
            if self.thread.as_ref().is_none_or(|t| t.is_finished()) {
                break;
            }
            std::thread::yield_now();
        }
    }

    fn stop(&mut self) {
        self.drain();
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod mirror_submit_tests {
    use super::*;
    use ash::vk::Handle;

    fn followup(cbs: Vec<SubCb>) -> QOp {
        QOp::Submit {
            queue: vk::Queue::from_raw(1), sem: vk::Semaphore::from_raw(2),
            value: 8, cbs, waits: Vec::new(), host: 5, views: 6,
        }
    }

    #[test]
    fn pair_only_after_all_jobs_are_ready_and_keep_the_second_signal() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut held = std::collections::HashMap::new();
        let (a, b, c) = (vk::CommandBuffer::from_raw(1), vk::CommandBuffer::from_raw(2), vk::CommandBuffer::from_raw(3));
        let mut next = Some(followup(vec![SubCb::Cb(a), SubCb::Job(10), SubCb::Job(11)]));
        let mut poll = |op: &mut Option<QOp>| {
            ready_followup(op, vk::Queue::from_raw(1), vk::Semaphore::from_raw(2), 7, 5, 6, Some(&rx), &mut held)
        };
        tx.send((10, Ok(vec![b]))).unwrap();
        assert!(poll(&mut next).is_none());
        assert!(next.is_some());
        tx.send((11, Ok(vec![c]))).unwrap();
        assert_eq!(poll(&mut next), Some((8, vec![a, b, c])));
        assert!(next.is_none());
        assert!(held.is_empty());
    }

    #[test]
    fn never_pair_across_a_dependency_join_or_report() {
        let q = vk::Queue::from_raw(1);
        let s = vk::Semaphore::from_raw(2);
        let reject = |op, queue, sem, value, host, views| {
            let mut next = Some(op);
            assert!(ready_followup(&mut next, queue, sem, value, host, views, None, &mut Default::default()).is_none());
            assert!(next.is_some());
        };
        let op = || followup(vec![SubCb::Cb(vk::CommandBuffer::from_raw(4))]);
        reject(op(), vk::Queue::from_raw(3), s, 7, 5, 6);
        reject(op(), q, vk::Semaphore::from_raw(3), 7, 5, 6);
        reject(op(), q, s, 6, 5, 6);
        reject(op(), q, s, 7, 4, 6);
        reject(op(), q, s, 7, 5, 5);
        reject(followup(vec![]), q, s, 7, 5, 6);
        reject(QOp::Report(600), q, s, 7, 5, 6);
        let mut waiting = op();
        if let QOp::Submit { waits, .. } = &mut waiting {
            waits.push((vk::Semaphore::from_raw(9), 1));
        }
        reject(waiting, q, s, 7, 5, 6);
        reject(QOp::Bind {
            sb: Default::default(), sem: vk::Semaphore::from_raw(9), value: 1,
            waits: vec![], retirement: None,
        }, q, s, 7, 5, 6);
    }

    #[test]
    fn polling_an_unrelated_or_failed_job_leaves_the_fifo_intact() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut held = std::collections::HashMap::new();
        let mut next = Some(followup(vec![SubCb::Job(4)]));
        tx.send((3, Ok(vec![]))).unwrap();
        tx.send((4, Err("recording failed".to_string()))).unwrap();
        for _ in 0..2 {
            assert!(ready_followup(&mut next, vk::Queue::from_raw(1), vk::Semaphore::from_raw(2), 7, 5, 6, Some(&rx), &mut held).is_none());
            assert!(next.is_some());
        }
        assert!(held[&3].is_ok());
        assert!(held[&4].is_err());
    }

    #[test]
    fn both_lanes_keep_mirror_marks_and_mixed_waits_without_touching_the_host() {
        let mut sb = crate::gpu::SparseBinds::default();
        let sem = vk::Semaphore::from_raw(5);
        let mut order = BindOrder::default();
        let mut stats = SubmitInterval::default();
        for value in 1..=4 {
            match value {
                1 => sb.binds.push(vk::SparseMemoryBind::default()),
                2 => {
                    sb.binds.clear();
                    sb.marks = Some((vk::Buffer::from_raw(7), vec![vk::SparseMemoryBind::default()]));
                }
                3 => sb.tails.push((vk::Image::from_raw(8), vec![vk::SparseMemoryBind::default()])),
                _ => {
                    sb.tails.clear();
                    sb.images.push((vk::Image::from_raw(9), vec![vk::SparseImageMemoryBind::default()]));
                }
            }
            order.submitted(sem, value, BindKind::of(&sb));
            for _lane in 0..2 {
                assert!(order.keep_wait((sem, value), true, true, &mut stats, || panic!("host wait")));
            }
        }
        assert_eq!((stats.mirror.gpu, stats.mixed.gpu, stats.image.gpu), (4, 4, 0));
        assert_eq!((stats.mirror.host, stats.mixed.host), (0, 0));
    }

    #[test]
    fn chain_preserves_both_move_dependencies_and_ignores_unrelated_completions() {
        let (a, b, sem) = (vk::Semaphore::from_raw(1), vk::Semaphore::from_raw(2), vk::Semaphore::from_raw(3));
        let mut order = BindOrder::default();
        let mut stats = SubmitInterval::default();
        let mut waits = vec![(a, 8), (b, 4)];
        order.chain(&mut waits);
        assert_eq!(waits.len(), 2);
        order.submitted(sem, 7, BindKind::Mirror);
        assert!(!order.keep_wait((a, 7), true, true, &mut stats, || Some((true, 300))));
        assert!(!order.keep_wait((sem, 6), true, true, &mut stats, || None));
        order.chain(&mut waits);
        assert_eq!(waits, [(a, 8), (b, 4), (sem, 7)]);
        assert_eq!(stats.mirror.host, 0);
        order.submitted(sem, 8, BindKind::Mirror);
        assert!(!order.keep_wait((sem, 8), true, false, &mut stats, || Some((true, 200))));
        assert_eq!((stats.mirror.host, stats.mirror.ns), (1, 200));
        order.chain(&mut waits);
        assert_eq!(waits.len(), 3);
    }

    #[test]
    fn image_timeout_keeps_the_wait_and_a_passed_wait_is_free() {
        let mut sb = crate::gpu::SparseBinds::default();
        sb.tails.push((vk::Image::from_raw(2), vec![vk::SparseMemoryBind::default()]));
        let sem = vk::Semaphore::from_raw(1);
        let mut order = BindOrder::default();
        let mut stats = SubmitInterval::default();
        order.submitted(sem, 3, BindKind::of(&sb));
        assert!(order.keep_wait((sem, 3), true, true, &mut stats, || Some((false, 100))));
        assert!(order.pending);
        assert!(!order.keep_wait((sem, 3), true, true, &mut stats, || None));
        assert!(!order.pending);
        order.submitted(sem, 4, BindKind::Image);
        assert!(order.keep_wait((sem, 4), false, true, &mut stats, || panic!("satwaits off")));
        assert!(!order.keep_wait((sem, 4), true, true, &mut stats, || Some((true, 500))));
        assert_eq!((stats.image.host, stats.image.ns, stats.image.gpu), (2, 600, 2));
        assert_eq!((stats.mirror.host, stats.mixed.host), (0, 0));
    }
}

#[cfg(test)]
mod bind_ahead_tests {
    use super::*;
    use ash::vk::Handle;

    /// At most one early bind a window, only with the submission thread and binds waiting; the
    /// window's end lets the next one go.
    #[test]
    fn one_early_bind_per_window() {
        let mut w = BindWindow::default();
        let mut sent = 0;
        for _claim in 0..5 {
            if w.allow(true, true) {
                w.sent();
                sent += 1;
            }
        }
        assert_eq!(sent, 1);
        assert!(!w.allow(true, true));
        w.reset();
        assert!(w.allow(true, true));
        // (Nothing waiting, or no submission thread: nothing goes early.)
        assert!(!w.allow(true, false));
        assert!(!w.allow(false, true));
    }

    #[test]
    fn the_proof_counts_waits_by_whether_the_work_ahead_was_pending_and_passed() {
        let w = (vk::Semaphore::from_raw(4), 9);
        let mut p = BindProof::default();
        // (Work ahead still pending at the call, passed when the wait ended: the cause's mark.)
        p.note(Ahead { work: Some(w), pending: true }, true);
        p.note(Ahead { work: Some(w), pending: true }, true);
        // (Pending at the call, not passed when the wait ended: the bind did not wait for it.)
        p.note(Ahead { work: Some(w), pending: true }, false);
        // (Nothing ahead at the call.)
        p.note(Ahead { work: None, pending: false }, false);
        p.note(Ahead { work: Some(w), pending: false }, true);
        assert_eq!(p, BindProof { waited: 5, pending: 3, after: 2 });
    }

    #[test]
    fn a_bind_keeps_its_own_proof_record() {
        let (sem, other) = (vk::Semaphore::from_raw(1), vk::Semaphore::from_raw(2));
        let mut order = BindOrder::default();
        assert_eq!(order.ahead_of(sem, 1), None);
        let a = Ahead { work: Some((other, 3)), pending: true };
        order.submitted(sem, 1, BindKind::Mirror);
        order.note_ahead(sem, 1, a);
        assert_eq!(order.ahead_of(sem, 1), Some(a));
        // (Another bind's wait, or a later bind's, finds none.)
        assert_eq!(order.ahead_of(sem, 2), None);
        assert_eq!(order.ahead_of(other, 1), None);
        // (The send order is unchanged by the record: `chain` still waits for the latest bind.)
        let mut waits = vec![];
        order.chain(&mut waits);
        assert_eq!(waits, [(sem, 1)]);
    }
}

/// `DS_NATIVE_WB_OWNERS=1` (diagnosis for core system 2, NATIVE-DESIGN.md 7l): on the flips the
/// runtime picks (`Exec::wbc_on`), each gather's touched-page list (its count and first `WBC_PAGES`
/// pages) copied to the host as the gather reads it, for a census of what the gathers store by
/// engine allocator (`Exec::wbc_drain`).
pub fn wb_owners_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_WB_OWNERS").ok().as_deref() == Some("1"))
}

/// The pages of a gather's list the census copies (a larger list counted, its first pages read).
pub const WBC_PAGES: u64 = 16384;

/// `DS_NATIVE_GPU_PRIVATE` (core system 2, NATIVE-DESIGN.md 7l): the MiBs of the written-bit map's
/// span (from `PRIVATE_BASE`, 32 GiB) whose GPU stores set no marks (C5, `Spec::marks_held`), a
/// bit each, as the runtime last set them in the map's held region (`Exec::held_fill`). Their
/// GPU-written words stay in the mirror: the gathers never store them into guest memory.
pub static PRIVATE_MIBS: [std::sync::atomic::AtomicU64; 512] = [const { std::sync::atomic::AtomicU64::new(0) }; 512];
/// The span's first byte while any MiB is held (0: none).
pub static PRIVATE_BASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The censuses of what could read those MiBs' stale guest words or put them back over the
/// mirror's: the pages uploaded into the mirror from guest memory there (`upload_many`,
/// `copy_imports`), and the reads of guest memory there by the walk's and the records' threads
/// (the runtime's `shadow::Guest`).
pub static PRIVATE_UPLOADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PRIVATE_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `PRIVATE_UPLOADS` by the caller of `upload_many` or `copy_imports`: (its call site, pages, the
/// first such upload's guest address and bytes), 16 sites at most.
type PrivateSite = (&'static std::panic::Location<'static>, u64, u64, u64);
static PRIVATE_SITES: std::sync::Mutex<Vec<PrivateSite>> = std::sync::Mutex::new(Vec::new());

fn private_note(site: &'static std::panic::Location<'static>, guest: u64, n: u64) {
    let pages = n.div_ceil(4096);
    PRIVATE_UPLOADS.fetch_add(pages, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut v) = PRIVATE_SITES.lock() {
        if let Some(e) = v.iter_mut().find(|e| std::ptr::eq(e.0, site)) {
            e.1 += pages;
        } else if v.len() < 16 {
            v.push((site, pages, guest, n));
        }
    }
}

/// `PRIVATE_SITES` as (file:line, pages, first guest address, its bytes).
pub fn private_sites() -> Vec<(String, u64, u64, u64)> {
    PRIVATE_SITES.lock().map(|v| v.iter().map(|e| (format!("{}:{}", e.0.file().rsplit(['/', '\\']).next().unwrap_or(""), e.0.line()), e.1, e.2, e.3)).collect()).unwrap_or_default()
}

/// `DS_NATIVE_CLEAR_READS=1` (diagnosis, 2026-12-04): the pages the title's buffer clears
/// (`cs_memset32`) wrote, a bit a page from `CLEAR_BASE` (kept: the same buffers every frame), and
/// those of them the record writer read since the last report (`CLEAR_READ`).
pub static CLEAR_PAGES: [std::sync::atomic::AtomicU64; 131072] = [const { std::sync::atomic::AtomicU64::new(0) }; 131072];
pub static CLEAR_READ: [std::sync::atomic::AtomicU64; 131072] = [const { std::sync::atomic::AtomicU64::new(0) }; 131072];
/// `CLEAR_READ` since the boot (not cleared at the reports).
pub static CLEAR_READ_EVER: [std::sync::atomic::AtomicU64; 131072] = [const { std::sync::atomic::AtomicU64::new(0) }; 131072];
pub static CLEAR_BASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn clear_reads_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_CLEAR_READS").ok().as_deref() == Some("1"))
}

/// The first page of guest [a, a + n) in `CLEAR_PAGES` (its index from `CLEAR_BASE`), if any.
#[inline]
pub fn clear_hit(a: u64, n: u64) -> Option<u64> {
    use std::sync::atomic::Ordering::Relaxed;
    let base = CLEAR_BASE.load(Relaxed);
    if base == 0 || n == 0 || a.saturating_add(n) <= base {
        return None;
    }
    let (p0, p1) = ((a.max(base) - base) >> 12, ((a + n - 1 - base) >> 12).min(8_388_607));
    (p0..=p1).find(|&p| CLEAR_PAGES[(p / 64) as usize].load(Relaxed) >> (p % 64) & 1 != 0)
}

/// The runtime's held pages (`native_rt::hold`, NATIVE-DESIGN.md 7l): a bit a page of the
/// written-bit map's span from `HELD_BASE` (0 while none is held), set while the page's GPU stores
/// set no marks (its bit in the map's held region) and its guest memory is no-access through the
/// host, its newest words only in the mirror. Copies of guest memory over such a page are stale:
/// the uploads into the mirror pass over it (`held_pieces`), counted in `HELD_SKIPPED` (bytes).
pub static HELD_BITS: [std::sync::atomic::AtomicU64; 131072] = [const { std::sync::atomic::AtomicU64::new(0) }; 131072];
pub static HELD_BASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HELD_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether guest [a, a + n) touches a page of `HELD_BITS`.
#[inline]
pub fn held_any(a: u64, n: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let base = HELD_BASE.load(Relaxed);
    if base == 0 || n == 0 || a.saturating_add(n) <= base {
        return false;
    }
    let (p0, p1) = ((a.max(base) - base) >> 12, ((a + n - 1 - base) >> 12).min(8_388_607));
    if p0 > p1 {
        return false;
    }
    (p0 / 64..=p1 / 64).any(|w| {
        let mut bits = HELD_BITS[w as usize].load(Relaxed);
        if w == p0 / 64 {
            bits &= !0u64 << (p0 % 64);
        }
        if w == p1 / 64 {
            bits &= !0u64 >> (63 - p1 % 64);
        }
        bits != 0
    })
}

/// Whether guest page `a` (any address in it) is held.
#[inline]
pub fn held_page(a: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let base = HELD_BASE.load(Relaxed);
    if base == 0 || a < base {
        return false;
    }
    let p = (a - base) >> 12;
    p < 8_388_608 && HELD_BITS[(p / 64) as usize].load(Relaxed) >> (p % 64) & 1 != 0
}

/// The pieces of guest [a, a + n) outside held pages, in order, each given to `f` (start, end);
/// the bytes left out counted in `HELD_SKIPPED`.
pub fn held_pieces(a: u64, n: u64, mut f: impl FnMut(u64, u64)) {
    let end = a + n;
    let mut lo = a;
    let mut p = a & !4095;
    while p < end {
        let q = (p + 4096).min(end);
        if held_page(p) {
            let from = p.max(a);
            if from > lo {
                f(lo, from);
            }
            HELD_SKIPPED.fetch_add(q - from, std::sync::atomic::Ordering::Relaxed);
            lo = q;
        }
        p += 4096;
    }
    if end > lo {
        f(lo, end);
    }
}

/// Whether guest [a, a + n) touches a MiB of `PRIVATE_MIBS`.
#[inline]
pub fn private_hit(a: u64, n: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let base = PRIVATE_BASE.load(Relaxed);
    if base == 0 || n == 0 || a.saturating_add(n) <= base {
        return false;
    }
    let (m0, m1) = ((a.max(base) - base) >> 20, ((a + n - 1 - base) >> 20).min(32767));
    (m0..=m1).any(|m| PRIVATE_MIBS[(m / 64) as usize].load(Relaxed) >> (m % 64) & 1 != 0)
}
const WBC_SLOTS: u64 = 128;

/// `wb_owners_on`'s copies: a host-visible slot each (the list's 4 header words and its first
/// `WBC_PAGES` pages), the next slot, and those in flight (slot, timeline value, window, the
/// runtime's tag, `Exec::wbc_tag`).
struct WbCensus {
    buf: Buffer,
    next: u64,
    pending: VecDeque<(u64, u64, u64, u64)>,
}

/// The records' ring copied to video memory by the GPU (`Exec::ring_dev`; on, `DS_NATIVE_RING_COPY=0`
/// off). The CPU writes the records in system memory as before, each submission's first command
/// buffer copies what was written since the one before, and the shaders read them at video memory's
/// speed (the ring in mapped video memory measured the GPU 38.7 -> 33.7 ms a flip, the executor
/// 2-3.5 ms heavier for its writes across the bus; this form measured in Doran's walk at +4% to
/// +15% a boot, its GPU 1.7-4.6 ms a flip lighter, NATIVE-FINDINGS.md 2026-12-02). Replaces the
/// ring in mapped video memory chosen by `DS_NATIVE_RING_VRAM`, which is gone: `REC_INPLACE` writes
/// into video memory by what the device reports (`gpu::rec_place`) and copies where it does not.
fn ring_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_RING_COPY").ok().as_deref() != Some("0"))
}

static WB_VEC4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn init_wb_vec4() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        WB_VEC4.store(std::env::var("DS_NATIVE_WB_VEC4").as_deref() == Ok("1"), std::sync::atomic::Ordering::Relaxed);
    });
}

/// Select the gather pipeline at recording time. Both use identical bindings and state.
pub fn set_wb_vec4(on: bool) {
    init_wb_vec4();
    WB_VEC4.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn wb_vec4_enabled() -> bool {
    init_wb_vec4();
    WB_VEC4.load(std::sync::atomic::Ordering::Relaxed)
}

#[test]
fn wb_vec4_cpu_switch_survives_setup() {
    let initial = wb_vec4_enabled();
    set_wb_vec4(!initial);
    init_wb_vec4();
    assert_eq!(wb_vec4_enabled(), !initial);
    set_wb_vec4(initial);
    assert_eq!(wb_vec4_enabled(), initial);
}

static REC_INPLACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn init_rec_inplace() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        REC_INPLACE.store(std::env::var("DS_NATIVE_REC_INPLACE").as_deref() != Ok("0"), std::sync::atomic::Ordering::Relaxed);
    });
}

/// Write the records straight into the ring in video memory where the device offers one
/// (`Exec::ring_place`), with no copy command buffer in front of the submission. On by default
/// (`DS_NATIVE_REC_INPLACE=0` off); a lane takes a change only at its next submission's
/// boundary (`Exec::take_ring_copy`).
pub fn set_rec_inplace(on: bool) {
    init_rec_inplace();
    REC_INPLACE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn rec_inplace_enabled() -> bool {
    init_rec_inplace();
    REC_INPLACE.load(std::sync::atomic::Ordering::Relaxed)
}

/// A lane's records' ring copy at a submission's boundary, as a pure function. `in_place`: the
/// lane's records so far were written straight into the video memory ring; `want`: the switch
/// (`rec_inplace_enabled`) and the device now ask for that; `copied`, `head`, `base`: the lane's
/// copy mark, head and region start (`Exec::ring_copied`, `ring_head`, `ring_base`); `pending`:
/// regions left from a lap's end made in copy mode. Returns the regions to copy (system ring to
/// video memory ring), the lane's mode for the records written next and its new copy mark.
/// In copy mode (and `want` off) it is the copy as before: `pending`, then `copied..head`.
/// Copy to in place: that copy still goes first, the records after it are written in place.
/// In place to copy: nothing is owed (every record is already there), the mark is the head.
fn ring_copy_step(in_place: bool, want: bool, copied: u64, head: u64, base: u64, mut pending: Vec<vk::BufferCopy>) -> (Vec<vk::BufferCopy>, bool, u64) {
    if !in_place && copied < head {
        let at = base + copied;
        pending.push(vk::BufferCopy { src_offset: at, dst_offset: at, size: head - copied });
    }
    (pending, want, head)
}

#[cfg(test)]
mod rec_inplace_tests {
    use super::{ring_copy_step, vk};

    fn r(src: u64, size: u64) -> vk::BufferCopy {
        vk::BufferCopy { src_offset: src, dst_offset: src, size }
    }

    /// A region list as numbers (the copy's source, target, size): `BufferCopy` has no `PartialEq`.
    fn t(v: &[vk::BufferCopy]) -> Vec<(u64, u64, u64)> {
        v.iter().map(|c| (c.src_offset, c.dst_offset, c.size)).collect()
    }

    fn today(copied: u64, head: u64, base: u64, mut pending: Vec<vk::BufferCopy>) -> (Vec<vk::BufferCopy>, u64) {
        // the copy as `take_ring_copy` made it before the in-place path
        if copied < head {
            pending.push(r(base + copied, head - copied));
        }
        (pending, head)
    }

    /// The nochange case: in copy mode with the switch off, the regions and the mark are exactly
    /// the copy's before.
    #[test]
    fn copy_mode_with_the_switch_off_is_the_copy_as_before() {
        for (copied, head, base, pend) in [(0, 0, 0, vec![]), (0, 4096, 0, vec![]), (512, 4096, 1 << 20, vec![]), (4096, 4096, 1 << 20, vec![r(8, 16)]), (0, 256, 64, vec![r(0, 32), r(64, 8)])] {
            let (reg, copied2) = today(copied, head, base, pend.clone());
            let (got, mode, mark) = ring_copy_step(false, false, copied, head, base, pend);
            assert_eq!(t(&got), t(&reg));
            assert_eq!(mark, copied2);
            assert!(!mode);
        }
    }

    #[test]
    fn copy_to_in_place_still_copies_what_was_written_in_copy_mode() {
        let (got, mode, mark) = ring_copy_step(false, true, 256, 1024, 1 << 20, vec![r(0, 64)]);
        assert_eq!(t(&got), t(&[r(0, 64), r((1 << 20) + 256, 768)]));
        assert!(mode);
        assert_eq!(mark, 1024);
        // nothing owed once in place
        let (got, mode, mark) = ring_copy_step(true, true, mark, 4096, 1 << 20, Vec::new());
        assert!(got.is_empty());
        assert!(mode);
        assert_eq!(mark, 4096);
    }

    #[test]
    fn in_place_to_copy_owes_nothing_and_marks_the_head() {
        // the records so far were written in place: the mark was behind (it is not moved while in place)
        let (got, mode, mark) = ring_copy_step(true, false, 0, 8192, 0, Vec::new());
        assert!(got.is_empty());
        assert!(!mode);
        assert_eq!(mark, 8192);
        // the records written next, in copy mode, are copied from there
        let (got, mode, mark) = ring_copy_step(false, false, mark, 8192 + 512, 0, Vec::new());
        assert_eq!(t(&got), t(&[r(8192, 512)]));
        assert!(!mode);
        assert_eq!(mark, 8704);
    }

    #[test]
    fn a_lap_restart_in_copy_mode_is_copied_after_the_switch_to_in_place() {
        // the lap ended in copy mode: its tail was queued as pending, the head is back at 0
        let (got, mode, mark) = ring_copy_step(false, true, 0, 0, 0, vec![r(4096, 1024)]);
        assert_eq!(t(&got), t(&[r(4096, 1024)]));
        assert!(mode);
        assert_eq!(mark, 0);
    }

    #[test]
    fn a_second_lane_region_keeps_its_base() {
        let base = 64 << 20;
        let (got, _, mark) = ring_copy_step(false, false, 0, 2048, base, Vec::new());
        assert_eq!(t(&got), t(&[r(base, 2048)]));
        assert_eq!(mark, 2048);
    }
}

static RECCOPY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn init_reccopy() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        RECCOPY.store(std::env::var("DS_NATIVE_RECCOPY").as_deref() == Ok("1"), std::sync::atomic::Ordering::Relaxed);
    });
}

/// Share the main buffer's opening barrier with the record copy. Latched at flush.
pub fn set_reccopy(on: bool) {
    init_reccopy();
    RECCOPY.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn reccopy_enabled() -> bool {
    init_reccopy();
    RECCOPY.load(std::sync::atomic::Ordering::Relaxed)
}

/// `DS_NATIVE_BARRIER_SITES=1` (diagnosis): the full barriers counted by the code that first asked
/// for each (`Exec::need_full`'s caller, through `order_why`'s), for `barrier_sites`.
fn barrier_sites_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_BARRIER_SITES").ok().as_deref() == Some("1"))
}

static BARRIER_SITES: std::sync::Mutex<Vec<(&'static str, u32, u64)>> = std::sync::Mutex::new(Vec::new());

/// A code site as a GPU profile's barrier marks carry it: the line, plus 100,000 times the file's
/// number (1 exec.rs, 2 gfx.rs, 3 images.rs, 4 share.rs, 5 guard.rs, 9 another), plus 1,000,000
/// for a light barrier (`need_light`).
fn site_code(l: &'static std::panic::Location<'static>, light: bool) -> u32 {
    let f = l.file();
    let n = if f.ends_with("exec.rs") && !f.contains("native_rt") {
        1
    } else if f.ends_with("gfx.rs") {
        2
    } else if f.ends_with("images.rs") {
        3
    } else if f.ends_with("share.rs") {
        4
    } else if f.ends_with("guard.rs") {
        5
    } else {
        9
    };
    l.line() + n * 100_000 + if light { 1_000_000 } else { 0 }
}

fn note_barrier_site(l: &'static std::panic::Location<'static>) {
    let Ok(mut v) = BARRIER_SITES.lock() else { return };
    match v.iter_mut().find(|e| e.1 == l.line() && e.0 == l.file()) {
        Some(e) => e.2 += 1,
        None => v.push((l.file(), l.line(), 1)),
    }
}

/// The full barriers' first askers so far (`DS_NATIVE_BARRIER_SITES=1`): (file, line, count), most
/// first.
pub fn barrier_sites() -> Vec<(&'static str, u32, u64)> {
    let mut v = BARRIER_SITES.lock().map(|g| g.clone()).unwrap_or_default();
    v.sort_by(|a, b| b.2.cmp(&a.2));
    v
}

/// Switches an A/B test sets while the game runs (`native set <name> 0|1`): 0 off, 1 on, 2 not yet
/// read from the environment.
pub static AB_STRETCH: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// `native set slowgpu 0|1` (a diagnosis, off by default: how much of the flip a ms of the GPU's
/// work at the write-backs costs at a spot): each gather recorded after a fill of
/// `DS_NATIVE_SLOW_GPU_MIB` (16) MiB of a scratch buffer of its own, the gather waiting for it.
pub static AB_SLOW_GPU: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `native set cpjoin 0|1` (on by default, `DS_NATIVE_CP_JOIN=0` off): CP writes in a row that
/// overlap none of each other, the first recorded right after a full barrier, share the full
/// barrier after them (`Exec::write`). +1.0% at the save's place (cj3 -083222, the GPU 0.35 ms a
/// flip lighter), the same at window 2's spot (cj2 -082109, its first form), NATIVE-FINDINGS.md
/// 2026-12-10 (its first form's picture fault in NATIVE-TRIED.md).
pub static AB_CP_JOIN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// The CP writes recorded before the barrier an earlier one asked for (`AB_CP_JOIN`), so far.
pub static CP_JOINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn cp_join_on() -> bool {
    ab(&AB_CP_JOIN, || std::env::var("DS_NATIVE_CP_JOIN").ok().as_deref() != Some("0"))
}

/// A switch's state (`AB_*`), from the environment the first time.
pub fn ab(v: &std::sync::atomic::AtomicU8, env: impl Fn() -> bool) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match v.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = env();
            let _ = v.compare_exchange(2, on as u8, Relaxed, Relaxed);
            v.load(Relaxed) == 1
        }
    }
}

/// `DS_NATIVE_EXEC_STRETCH=0`: each indirect dispatch's guard pass and barrier recorded before it,
/// as before 2026-11-30 night (`native set stretch`).
fn stretch_on() -> bool {
    ab(&AB_STRETCH, || std::env::var("DS_NATIVE_EXEC_STRETCH").ok().as_deref() != Some("0"))
}

/// A run's workgroups at most (its table, `BATCH_ENTRY_DWORDS` each, allocated whole).
const RUN_GROUPS: u32 = 1024;
/// A dispatch joins a run with at most this many workgroups (main's `BATCH_SMALL`).
pub const RUN_SMALL: u32 = 64;

/// How a dispatch gets its groups.
#[derive(Clone, Copy, Debug)]
pub enum Groups {
    Direct([u32; 3]),
    /// Three dwords at this guest address (in the mirror).
    Indirect(u64),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub upload_saved: u64,
    pub upload_joins: u64,
    /// Pictures copied into the shared slots (`share_copy`).
    pub shared_copies: u64,
    pub picture_saved: u64,
    pub late_snapshots: u64,
    pub picture_wait_ns: u64,
    /// Logical transfer bytes avoided (read plus write), not memory bus counters.
    pub depth_saved: u64,
    pub depth_direct: u64,
    pub depth_staged: u64,
    pub depth_scratch: u64,
    /// Images put into system memory (`page_out`), their bytes, and those put back (`page_in`).
    pub paged_out: u64,
    pub paged_out_bytes: u64,
    pub paged_in: u64,
    /// Rendering instances begun (`draw`: consecutive draws with the same targets share one).
    pub passes: u64,
    pub dispatches: u64,
    pub draws: u64,
    pub indirect: u64,
    /// `DS_NATIVE_MDI_CENSUS=1` (NATIVE-DESIGN.md 8, the third core system's census): draws, those
    /// that could join the draw before them in one multi-draw (the same rendering instance,
    /// pipeline, set and dynamic state), indirect draws, those of them of the same shape too (one
    /// records' buffer and stride, no count, one index type), and of those the ones whose records
    /// follow the last one's end to end.
    pub mdi_draws: u64,
    pub mdi_joins: u64,
    pub mdi_indirect: u64,
    pub mdi_ind_joins: u64,
    pub mdi_contig: u64,
    /// Indirect commands whose records the guard pass copied (`guard_args`).
    pub guarded: u64,
    pub uploads: u64,
    pub upload_bytes: u64,
    pub writes: u64,
    pub fills: u64,
    /// Runs of a take's pages filled with zeros (`zero_runs`), and their bytes.
    pub zero_fills: u64,
    pub zero_fill_bytes: u64,
    pub copies: u64,
    pub submits: u64,
    /// Changes of lane (`Exec::set_lane`), and waits across the lanes (`Exec::lane_wait`).
    pub lane_changes: u64,
    pub lane_waits: u64,
    /// Submissions of a lane's work before a wait across lanes (`lane_wait`).
    pub lane_splits: u64,
    /// Ops of lane 1 finished on lane 0 for work only the graphics queue does (`gfx_lane`).
    pub lane_detours: u64,
    /// The lanes' joins (`Exec::submit_guest_join`).
    pub joins: u64,
    /// Barriers recorded: full ones, and the light ones after uploads (`need_light`).
    pub full_barriers: u64,
    /// Dependencies narrowed by resource tracking or guest packet scopes.
    pub scoped_barriers: u64,
    /// Full barriers by what first asked for them since the last (`order_why`): CP writes, fills,
    /// copies, waits, the title's barriers, the gathers.
    pub barrier_why: [u64; 6],
    /// Stretches of indirect dispatches recorded, their dispatches, and those begun anew for what
    /// an earlier dispatch of the stretch writes (`IStretch`).
    pub stretches: u64,
    pub stretch_dispatches: u64,
    pub stretch_breaks: u64,
    pub light_barriers: u64,
    /// Labels' dwords written as buffer markers (`write_marker`).
    pub markers: u64,
    /// Waits for all work because a ring wrapped.
    pub ring_waits: u64,
    /// The rings' bytes in flight at most after a submission (`Exec::note_rings`): the records',
    /// the staging's, the guard's. Their reader sets them back to zero.
    pub ring_peaks: [u64; 3],
    /// The guard's scratch ring's laps begun (`guard_alloc`).
    pub guard_laps: u64,
    pub readback_bytes: u64,
    /// Images made zeroed (`images::zero_images`).
    pub images_zeroed: u64,
    /// Images whose T# named more levels than their extent's chain has, made with the chain's
    /// (`images::chain_levels`), and the uploads, stores and copies aimed past it left out.
    pub levels_clamped: u64,
    pub past_chain: u64,
    /// Sparse textures (`make_texture`): made, refused by the device (made whole instead), made
    /// whole later (`make_resident`: written by the GPU), the submissions that took their binds,
    /// and their parts bound.
    pub sparse_made: u64,
    pub sparse_refused: u64,
    pub sparse_resident: u64,
    pub texture_binds: u64,
    pub sparse_parts: u64,
    /// The executor's time making sparse textures (ns): creating them, their requirements, their
    /// slab ranges (`place`), and the longest make.
    pub sparse_ns: [u64; 4],
    /// Time in `flush` (sparse binds and the submission), and the binds.
    pub flush_ns: u64,
    /// The submission thread's own time (`Submitter`), as of the last submission, and its time
    /// waiting for the recording worker's batches (`SubCb::Job`).
    pub submit_thread_ns: u64,
    pub submit_job_wait_ns: u64,
    /// Time waiting for the GPU (all work done: ring wraps, reads).
    pub wait_ns: u64,
    pub binds: u64,
    pub bind_ns: u64,
    /// Binds made to wait for the work submitted before them (`bind_after_work`), and the mirror's
    /// pages moved and blocks freed by `mirror_compact`.
    pub binds_after_work: u64,
    pub mirror_moved_pages: u64,
    pub mirror_blocks_freed: u64,
    /// Dispatches and draws recorded under a COND_EXEC's condition.
    pub conditional: u64,
    /// Record words copied from the mirror before their command (`rec_loads`).
    pub ring_loads: u64,
    /// Draws drawn as one multi-draw with records of their own (`draw_items`), and their records.
    pub item_draws: u64,
    pub item_records: u64,
    /// Guard passes over records gathered from anywhere (`guard_gather`): the joined draws whose
    /// records do not lie one stride apart or whose index buffers differ.
    pub guard_gathers: u64,
    /// Bytes of the records' ring copied to video memory (`ring_dev`).
    pub ring_copied_bytes: u64,
    /// Images cleared (`clear_image`).
    pub clears: u64,
    /// The GPU's time from each command buffer's start to its end, summed (`Exec::tq`), and the
    /// command buffers timed.
    pub gpu_busy_ns: u64,
    pub gpu_timed: u64,
    /// Dispatches joined into runs (`CsRun`), the runs recorded, and runs begun anew for a
    /// dispatch whose record's words an earlier dispatch of the open run writes.
    pub run_dispatches: u64,
    pub runs: u64,
    pub run_breaks: u64,
    /// Batches of draws begun (`gfx::draw`) for: no batch open (another command ended it), no
    /// command buffer, a barrier due, other targets, the open batch's draws writing memory.
    pub batch_why: [u64; 5],
    /// Alone mode's write-backs (`wb_copy_many`): ranges copied and their bytes, waits for older
    /// copies to be released (and their time), and copies left out after a wait's 5 s limit.
    pub wb_copies: u64,
    pub wb_bytes: u64,
    pub wb_waits: u64,
    pub wb_wait_ns: u64,
    pub wb_stuck: u64,
    /// The sparse written-bit map's bytes zeroed as its pages were bound (`marks_fill_cb`).
    pub marks_zeroed: u64,
    /// The mirror's bytes filled as its pages were bound (`mirror_fill_cb`, `gpu::mirror_fill`).
    pub mirror_zeroed: u64,
    /// Exact write-backs: gathers recorded (`wb_gather`).
    pub wb_gathers: u64,
    pub empty_gathers: u64,
    pub wb_header_saved: u64,
    /// `AB_SLOW_GPU`'s fills recorded.
    pub slow_fills: u64,
    /// Copies into the mirror from imported guest memory (`copy_imports`) and their bytes.
    pub import_copies: u64,
    pub import_bytes: u64,
}

/// The lane not being recorded (`Exec::lane_other`): its command pool and free command buffers, and
/// its regions of the records' and staging rings with their heads and marks (each lane's marks hold
/// its own timeline's values).
struct LaneParts {
    pool: vk::CommandPool,
    free: Vec<vk::CommandBuffer>,
    ring: (u64, u64, u64, RingMarks),
    /// Its region's copy to video memory (`Exec::ring_copied`, `ring_pending`) and whether its
    /// records are written in place (`Exec::rec_in`).
    ring_copy: (u64, Vec<vk::BufferCopy>, bool),
    st: (u64, u64, u64, RingMarks),
    /// Its written-bit map and gather (`make_lane_marks`; none without exact write-backs).
    wmarks: Option<Buffer>,
    wbg: Option<WbGather>,
    /// Its open recording (`LaneOpen`) and its region of the guard's ring.
    open: LaneOpen,
    guard: guard::GuardLane,
}

/// The recording of the lane not being recorded, kept open across changes of lane
/// (`Exec::switch_lane`, NATIVE-DESIGN.md 10 step 5): its command buffer (the deferred mark in
/// deferred mode, its list so far already with the worker) and whether deferred, the barrier
/// due, the markers' ranges since its last full barrier, the parts handed to the worker, its
/// timestamps' slot. Until 2026-12-09 each change of lane submitted the lane's work (~130 a flip
/// at a turn, NATIVE-TRIED.md).
#[derive(Default)]
struct LaneOpen {
    cb: Option<vk::CommandBuffer>,
    defer: bool,
    hazards: hazard::Tracker,
    precise: precise::State,
    dirty: bool,
    dirty_light: bool,
    dirty_site: u32,
    marks_open: Vec<(u64, u64)>,
    cp_open: Vec<(u64, u64)>,
    segs: Vec<Seg>,
    cb_slot: Option<u32>,
}

/// What a submission held, counted since the submission before, and the executor's flip then:
/// a heavy submission's report (`Exec::take_heavy`). The GPU's time of one flip at an arrival
/// reached 0.8 s, at the boot's first movie 0.7-1 s, and timing each command hid it.
#[derive(Clone, Copy, Default, Debug)]
pub struct SubWhat {
    pub flip: u64,
    pub cbs: u32,
    pub draws: u64,
    pub dispatches: u64,
    pub passes: u64,
    pub uploads: u64,
    pub upload_bytes: u64,
    pub copies: u64,
    pub clears: u64,
    pub barriers: u64,
    pub zeroed: u64,
    pub readback_bytes: u64,
    /// The sparse binds since the submission before (batches, their ms on the CPU), the
    /// semaphores it waited for, the write-backs' and imports' bytes copied, the ring's bytes
    /// copied to video memory, the CP writes and fills.
    pub binds: u64,
    pub bind_ns: u64,
    pub waits: u32,
    pub wb_bytes: u64,
    pub import_bytes: u64,
    pub ring_bytes: u64,
    pub writes: u64,
    pub fills: u64,
    /// The write-back gathers recorded (both lanes'), lane 0's gather numbers [from, to), and at
    /// its reclaim from their heads: the pages their touched-page lists held, the pages taken
    /// through the ring, the pages stored straight into imported guest memory.
    pub gathers: u64,
    pub gk: (u64, u64),
    pub listed: u64,
    pub records: u64,
    pub landed: u64,
    /// Its first dispatches' programs (0 past them): a heavy submission's are named in the log.
    pub progs: [u64; 10],
}

impl std::fmt::Display for SubWhat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "submitted at executor flip {}: {} command buffers, {} draws, {} dispatches, {} render passes, {} uploads ({} KiB), {} copies, {} clears, {} full barriers, {} images zeroed, {} KiB read back; {} sparse binds before it ({:.1} ms), {} semaphores waited for, write-backs {} KiB, imports {} KiB, the ring {} KiB, {} CP writes, {} fills, {} write-back gathers (lane 0's {}: {} pages listed, {} through the ring, {} stored straight)",
            self.flip,
            self.cbs,
            self.draws,
            self.dispatches,
            self.passes,
            self.uploads,
            self.upload_bytes >> 10,
            self.copies,
            self.clears,
            self.barriers,
            self.zeroed,
            self.readback_bytes >> 10,
            self.binds,
            self.bind_ns as f64 / 1e6,
            self.waits,
            self.wb_bytes >> 10,
            self.import_bytes >> 10,
            self.ring_bytes >> 10,
            self.writes,
            self.fills,
            self.gathers,
            self.gk.1 - self.gk.0,
            self.listed,
            self.records,
            self.landed
        )?;
        if self.progs[0] != 0 {
            write!(f, "; its first dispatches' programs")?;
            for p in self.progs.iter().take_while(|&&p| p != 0) {
                write!(f, " {p:016x}")?;
            }
        }
        Ok(())
    }
}

struct InFlight {
    value: u64,
    /// The executor's command buffers of the submission (its pool's), and the recording worker's
    /// jobs (their command buffers given back to it once the GPU has passed them).
    cbs: Vec<vk::CommandBuffer>,
    wjobs: Vec<u64>,
    /// Its GPU timestamps' pair (`Exec::tq`).
    slot: Option<u32>,
    what: SubWhat,
}

/// A part of the submission being recorded (`Exec::segs`): a command buffer of the executor's, ended,
/// or a batch of draws the recording worker records (its job).
enum Seg {
    Cb(vk::CommandBuffer),
    Job(u64),
}

/// Batches of draws recorded on a thread of their own (`Exec::end_pass`), each into a command buffer
/// of its own submitted in order between the executor's: their Vulkan recording was ~16% of the
/// executor's thread standing at Sec01's start (run -223424). On by default since 2026-12-01 ~03:45
/// (`DS_NATIVE_EXEC_REC_WORKER=0` or `native set recworker 0` off): with arming on, the executor
/// -1.2 ms a flip standing at Sec01's start and +2.5% flips (run -023512). Its earlier missing
/// geometry after it was switched off (run -232018) was not seen again once the takes put the CP's
/// labels back (`pending_labels`).
pub static AB_REC_WORKER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn rec_worker_on() -> bool {
    ab(&AB_REC_WORKER, || std::env::var("DS_NATIVE_EXEC_REC_WORKER").ok().as_deref() != Some("0"))
}

enum RecMsg {
    Job(u64, gfx::Batch, Option<(vk::Pipeline, vk::PipelineLayout)>),
    /// Deferred mode (`Exec::defer`): the executor's commands so far on lane `l` (its queue
    /// family's pool), recorded into lane `l`'s open command buffer (one begun if none).
    List(defer::DList, u8),
    /// Deferred mode: a batch recorded into the open command buffer.
    Batch(gfx::Batch, Option<(vk::Pipeline, vk::PipelineLayout)>),
    /// Deferred mode: the open command buffer ended as job `id` of lane `l` (an empty one if none
    /// was begun), after a command buffer of the records' ring's copy when given
    /// (`Exec::ring_copy_cb`'s).
    End(u64, Option<RingCopy>, u8),
    /// Jobs whose command buffers the GPU has passed (by number: the submission thread may have
    /// taken them, `SubCb::Job`).
    Recycle(Vec<u64>),
    Stop,
}

/// The records' ring's copy to video memory a submission begins with.
struct RingCopy {
    src: vk::Buffer,
    dst: vk::Buffer,
    regions: Vec<vk::BufferCopy>,
    share_barrier: bool,
}

impl RingCopy {
    fn new(src: vk::Buffer, dst: vk::Buffer, regions: Vec<vk::BufferCopy>) -> Self {
        Self { src, dst, regions, share_barrier: RECCOPY.load(std::sync::atomic::Ordering::Relaxed) }
    }

    fn record(&self, d: &impl Cmds, cb: vk::CommandBuffer) {
        unsafe { d.cmd_copy_buffer(cb, self.src, self.dst, &self.regions) };
        // The first main buffer on this same queue starts with cb_in's full barrier.
        // Only unrelated zero fills and query commands can precede it. Its source
        // includes this transfer write and its destination includes both the mirror
        // copies overwriting slots and the shaders reading records and guard tables.
        if !self.share_barrier {
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::UNIFORM_READ | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
            unsafe { d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb, &[], &[]) };
        }
    }
}

/// The recording worker (`rec_worker_on`): its thread, its jobs' channel and their results.
struct RecWorker {
    tx: std::sync::mpsc::Sender<RecMsg>,
    /// Its results (none once handed to the submission thread, `QOp::Results`).
    rx: Option<std::sync::mpsc::Receiver<(u64, Result<Vec<vk::CommandBuffer>, String>)>>,
    next: u64,
    done: std::collections::HashMap<u64, Result<Vec<vk::CommandBuffer>, String>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl RecWorker {
    /// Its thread with a command pool of its own on queue family `family`, and one on `cfam` (the
    /// lanes' compute family, lane 1's) made at lane 1's first command buffer.
    fn start(ctx: std::sync::Arc<gfx::RecCtx>, family: u32, cfam: Option<u32>) -> Result<RecWorker, String> {
        let pool = vkr(unsafe { ctx.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }, "the recording worker's command pool")?;
        let (tx, wrx) = std::sync::mpsc::channel::<RecMsg>();
        let (wtx, rx) = std::sync::mpsc::channel::<(u64, Result<Vec<vk::CommandBuffer>, String>)>();
        let thread = std::thread::Builder::new()
            .name("native-record".into())
            .spawn(move || {
                if let Some(f) = THREAD_START.get() {
                    f();
                }
                let d = ctx.device.clone();
                // (By lane: lane 0's pool, lane 1's once made.)
                let mut pools = [pool, vk::CommandPool::null()];
                let mut free: [Vec<vk::CommandBuffer>; 2] = [Vec::new(), Vec::new()];
                // (Its jobs' command buffers by number, with their lane, until given back.)
                let mut held: std::collections::HashMap<u64, (usize, Vec<vk::CommandBuffer>)> = std::collections::HashMap::new();
                let mut serial = 0u64;
                let mut cache = GfxCache::default();
                // (Deferred mode: each lane's submission's command buffer being recorded, and the
                // first error met in it, reported at its end. Both lanes' stay open across the
                // executor's changes of lane, NATIVE-DESIGN.md 10 step 5.)
                let mut open: [Option<vk::CommandBuffer>; 2] = [None, None];
                let mut failed: [Option<String>; 2] = [None, None];
                let begin = |pools: &mut [vk::CommandPool; 2], free: &mut [Vec<vk::CommandBuffer>; 2], l: usize| -> Result<vk::CommandBuffer, String> {
                    let cb = match free[l].pop() {
                        Some(c) => c,
                        None => {
                            if pools[l] == vk::CommandPool::null() {
                                let f = cfam.ok_or("lane 1's commands with no compute family")?;
                                pools[l] = vkr(unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(f).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }, "the recording worker's lane 1 pool")?;
                            }
                            vkr(unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pools[l]).command_buffer_count(1)) }, "command buffer")?[0]
                        }
                    };
                    vkr(unsafe { d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }, "begin")?;
                    Ok(cb)
                };
                while let Ok(m) = wrx.recv() {
                    match m {
                        RecMsg::Job(id, b, guard) => {
                            let r = (|| -> Result<Vec<vk::CommandBuffer>, String> {
                                let cb = begin(&mut pools, &mut free, 0)?;
                                serial += 1;
                                cache = GfxCache { serial, ..Default::default() };
                                gfx::record_batch_with(&ctx, guard, cb, &b, &mut cache, serial, &mut |_, _, _| {});
                                vkr(unsafe { d.end_command_buffer(cb) }, "end")?;
                                Ok(vec![cb])
                            })();
                            gfx::give_back(b);
                            if let Ok(v) = &r {
                                held.insert(id, (0, v.clone()));
                            }
                            if wtx.send((id, r)).is_err() {
                                break;
                            }
                        }
                        RecMsg::List(l, lane) => {
                            let lane = (lane as usize).min(1);
                            if failed[lane].is_none() {
                                let r = match open[lane] {
                                    Some(cb) => Ok(cb),
                                    None => begin(&mut pools, &mut free, lane),
                                };
                                match r {
                                    Ok(cb) => {
                                        open[lane] = Some(cb);
                                        unsafe { l.replay(&d, ctx.cond.as_ref(), ctx.ckpt.as_ref(), ctx.marker.as_ref(), cb) };
                                    }
                                    Err(e) => failed[lane] = Some(e),
                                }
                            }
                        }
                        RecMsg::Batch(b, guard) => {
                            // (Draws are the graphics queue's: lane 0.)
                            if failed[0].is_none() {
                                let r = match open[0] {
                                    Some(cb) => Ok(cb),
                                    None => begin(&mut pools, &mut free, 0),
                                };
                                match r {
                                    Ok(cb) => {
                                        open[0] = Some(cb);
                                        serial += 1;
                                        cache = GfxCache { serial, ..Default::default() };
                                        gfx::record_batch_with(&ctx, guard, cb, &b, &mut cache, serial, &mut |_, _, _| {});
                                    }
                                    Err(e) => failed[0] = Some(e),
                                }
                            }
                            gfx::give_back(b);
                        }
                        RecMsg::End(id, pre, lane) => {
                            let lane = (lane as usize).min(1);
                            let cur = open[lane].take();
                            let r = (|| -> Result<Vec<vk::CommandBuffer>, String> {
                                if let Some(e) = failed[lane].take() {
                                    return Err(e);
                                }
                                let mut out = Vec::with_capacity(2);
                                if let Some(p) = pre {
                                    let c = begin(&mut pools, &mut free, lane)?;
                                    p.record(&d, c);
                                    vkr(unsafe { d.end_command_buffer(c) }, "end")?;
                                    out.push(c);
                                }
                                let cb = match cur {
                                    Some(c) => c,
                                    None => begin(&mut pools, &mut free, lane)?,
                                };
                                vkr(unsafe { d.end_command_buffer(cb) }, "end")?;
                                out.push(cb);
                                Ok(out)
                            })();
                            if let Ok(v) = &r {
                                held.insert(id, (lane, v.clone()));
                            }
                            if wtx.send((id, r)).is_err() {
                                break;
                            }
                        }
                        RecMsg::Recycle(ids) => {
                            for (l, cbs) in ids.iter().filter_map(|id| held.remove(id)) {
                                for cb in cbs {
                                    if unsafe { d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }.is_ok() {
                                        free[l].push(cb);
                                    }
                                }
                            }
                        }
                        RecMsg::Stop => break,
                    }
                }
                // (The executor stops it once its GPU is idle: its command buffers go with the pools.)
                for p in pools.into_iter().filter(|&p| p != vk::CommandPool::null()) {
                    unsafe { d.destroy_command_pool(p, None) };
                }
            })
            .map_err(|e| format!("the recording worker's thread: {e}"))?;
        Ok(RecWorker { tx, rx: Some(rx), next: 0, done: std::collections::HashMap::new(), thread: Some(thread) })
    }

    /// Deferred mode: the executor's list so far on lane `lane`, then batch `b`, into the open
    /// command buffer.
    fn send_deferred(&mut self, l: defer::DList, b: Option<(gfx::Batch, Option<(vk::Pipeline, vk::PipelineLayout)>)>, lane: usize) -> Result<(), String> {
        if l.len() > 0 {
            self.tx.send(RecMsg::List(l, lane as u8)).map_err(|_| "the recording worker is gone".to_string())?;
        }
        if let Some((b, guard)) = b {
            self.tx.send(RecMsg::Batch(b, guard)).map_err(|_| "the recording worker is gone".to_string())?;
        }
        Ok(())
    }

    /// Deferred mode: the list's rest, and the open command buffer ended as a job of lane `lane`
    /// (after the ring's copy `pre`); the job's number.
    fn end(&mut self, l: defer::DList, pre: Option<RingCopy>, lane: usize) -> Result<u64, String> {
        self.send_deferred(l, None, lane)?;
        let id = self.next;
        self.next += 1;
        self.tx.send(RecMsg::End(id, pre, lane as u8)).map_err(|_| "the recording worker is gone".to_string())?;
        Ok(id)
    }

    fn send(&mut self, b: gfx::Batch, guard: Option<(vk::Pipeline, vk::PipelineLayout)>) -> Result<u64, String> {
        let id = self.next;
        self.next += 1;
        self.tx.send(RecMsg::Job(id, b, guard)).map_err(|_| "the recording worker is gone".to_string())?;
        Ok(id)
    }

    /// Job `id`'s command buffers, once recorded.
    fn wait(&mut self, id: u64) -> Result<Vec<vk::CommandBuffer>, String> {
        loop {
            if let Some(r) = self.done.remove(&id) {
                return r;
            }
            let (k, r) = self.rx.as_ref().ok_or("the recording worker's results are the submission thread's")?.recv().map_err(|_| "the recording worker is gone".to_string())?;
            self.done.insert(k, r);
        }
    }

    fn stop(&mut self) {
        let _ = self.tx.send(RecMsg::Stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The GPU timestamps' pairs (a command buffer's start and end each, `Exec::tq`).
const TQ_PAIRS: u32 = 4096;

/// A full barrier recorded into `cb`: what follows waits for everything before.
pub(crate) fn full_barrier_on<D: Cmds + ?Sized>(d: &D, cb: vk::CommandBuffer) {
    let mb = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::INDIRECT_COMMAND_READ)];
    unsafe { d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb, &[], &[]) };
}

/// A one-flip GPU profile (`gprof_begin`, `gmark`, `gprof_take`): a timestamp after every command
/// recorded, each with its kind and program; the time from one to the next is the later's. With
/// `DS_NATIVE_GPROF_SEGMENTS=1` (`gprof_segments`) only the marks that end a segment are
/// timestamped: the command buffers' starts and ends, barriers, gathers, guard passes and
/// uploads. A timestamp after every command keeps the GPU from running one command beside the
/// next and gives a draw's time to whatever follows it (NATIVE-FINDINGS.md 2026-12-03); between
/// barriers the work runs as it normally would, and each segment's time goes to the mark that
/// ends it, the marks inside it 0.
pub struct GProf {
    pool: vk::QueryPool,
    period: f64,
    /// (kind, program hash, groups of a direct dispatch (0: indirect or not one), the title's queue
    /// of the op being recorded, `Exec::gq`).
    marks: Vec<(u8, u64, u32, u32)>,
    /// Each mark's timestamp query (`u32::MAX`: none, a mark inside a segment).
    stamps: Vec<u32>,
    /// The queries written so far.
    used: u32,
    /// `gprof_segments`.
    segments: bool,
    /// The pool is reset in the command buffer being recorded (`gprof_begin`).
    reset: bool,
    /// The title's label releases and waits met while it runs (`Exec::gsync`): (the marks before
    /// it, 0 a release or 1 a wait, the label's address, the title's queue).
    syncs: Vec<(u32, u8, u64, u32)>,
    packets: Vec<(u32, u8, u64, u32)>,
}

/// The profile's timestamps at most.
pub const GPROF_QUERIES: u32 = 65536;
/// The profile's marks at most (`gprof_segments`: more marks than timestamps).
pub const GPROF_MARKS: usize = 1 << 20;

/// `DS_NATIVE_GPROF_SEGMENTS=1` (diagnosis): the GPU profile's timestamps only where a segment
/// ends (`GProf`).
pub fn gprof_segments() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GPROF_SEGMENTS").ok().as_deref() == Some("1"))
}
/// The profile's kinds of command (`GProf::marks`).
pub const GK_DISPATCH: u8 = 0;
pub const GK_DRAW: u8 = 1;
pub const GK_GUARD: u8 = 2;
pub const GK_COPY: u8 = 3;
pub const GK_BARRIER: u8 = 4;
pub const GK_GATHER: u8 = 5;
pub const GK_UPLOAD: u8 = 6;
pub const GK_START: u8 = 7;
pub const GK_END: u8 = 8;
/// Work recorded by a hook (`Exec::hook_tagged`, the upscalers'), with the full barrier before
/// it; its tag in the hash's place.
pub const GK_HOOK: u8 = 9;
pub const GK_NAMES: [&str; 10] = ["dispatches", "draws", "guard passes", "records' copies", "barriers", "write-back gathers", "uploads and imports' copies", "command buffers' starts (the idle before them)", "command buffers' ends", "hooks (the upscalers' work, with the barrier before)"];

/// The graphics state a command buffer holds, as `draw` last set it (`Exec::gfx_state`): what a
/// draw would set to the same values is left as it is. Reset for each command buffer begun.
#[derive(Default)]
pub(crate) struct GfxCache {
    pub(crate) serial: u64,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) sets: Option<(vk::PipelineLayout, vk::DescriptorSet, vk::DescriptorSet)>,
    pub(crate) fixed: bool,
    pub(crate) viewport: Option<[u32; 6]>,
    pub(crate) scissor: Option<(i32, i32, u32, u32)>,
    pub(crate) raster: Option<(vk::CullModeFlags, vk::FrontFace, vk::PrimitiveTopology, bool)>,
    pub(crate) depth: Option<(bool, bool, vk::CompareOp)>,
    pub(crate) stencil: Option<(bool, [(vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp, u32, u32, u32); 2])>,
    pub(crate) bias: Option<Option<[u32; 3]>>,
    pub(crate) blend: Option<[u32; 4]>,
}

/// The releases of held pages (the runtime's `native_rt::hold`, NATIVE-DESIGN.md 7l): its own
/// command pool, command buffers and fences, submitted on the executor's queue under `QUEUE_LOCK`,
/// so a release depends on neither the executor's thread nor the faulting one. In the queue's
/// order, what the work submitted before it stored in a held page is in the mirror when its copy
/// runs, and the work submitted after it finds the page's held bit as it left it.
pub struct Releaser {
    bridge: Option<ac::HoldBridge>,
    device: ash::Device,
    queue: vk::Queue,
    _pool: vk::CommandPool,
    /// Command buffers and their fences, used in turn, and whether each is in flight (a hold's
    /// words are not waited for).
    slots: Vec<(vk::CommandBuffer, vk::Fence, bool)>,
    next: usize,
    mirror: vk::Buffer,
    mirror_base: u64,
    marks: vk::Buffer,
    /// Submissions, and the longest wait for one (ns).
    pub runs: u64,
    pub wait_max_ns: u64,
}

fn skip_gather(tracks_draws: bool, marked: bool, diagnostic: bool) -> bool {
    tracks_draws && !marked && !diagnostic
}

#[test]
fn an_unknown_or_marked_producer_keeps_the_gather() {
    assert!(skip_gather(true, false, false));
    assert!(!skip_gather(false, false, false));
    assert!(!skip_gather(true, true, false));
    assert!(!skip_gather(true, false, true));
}

// A run of fully held (or released) words needs one fill. Never bridge
// a hole or overwrite any of the partially held words between runs.
fn held_runs(mut words: &[(u32, u32)], mut emit: impl FnMut(u32, u32, u32)) {
    while let Some((&(start, value), rest)) = words.split_first() {
        words = rest;
        if start >= rdna::kernels::MARK_HELD_WORDS {
            continue;
        }
        let mut end = start + 1;
        while end < rdna::kernels::MARK_HELD_WORDS && words.first() == Some(&(end, value)) {
            end += 1;
            words = &words[1..];
        }
        emit(start, end - start, value);
    }
}

#[test]
fn held_fills_join_only_consecutive_equal_words() {
    let mut runs = Vec::new();
    let limit = rdna::kernels::MARK_HELD_WORDS;
    held_runs(&[(2, 0), (3, 0), (4, 1), (6, 1), (limit - 1, 1), (limit, 1)], |a, n, v| runs.push((a, n, v)));
    assert_eq!(runs, [(2, 2, 0), (4, 1, 1), (6, 1, 1), (limit - 1, 1, 1)]);
}

impl Releaser {
    /// Waits for `f` (10 s at most), then resets it: the wait (ns).
    fn wait_fence(&mut self, f: vk::Fence) -> Result<u64, String> {
        let t = Instant::now();
        loop {
            match unsafe { self.device.wait_for_fences(&[f], true, 100_000_000) } {
                Ok(()) => break,
                Err(vk::Result::TIMEOUT) if t.elapsed() < Duration::from_secs(10) => {}
                Err(e) => return Err(format!("waiting for a release's submission: {e:?} after {:.1} s", t.elapsed().as_secs_f64())),
            }
        }
        vkr(unsafe { self.device.reset_fences(&[f]) }, "a release's fence reset")?;
        let ns = t.elapsed().as_nanos() as u64;
        self.wait_max_ns = self.wait_max_ns.max(ns);
        Ok(ns)
    }

    /// The written-bit map's held region's `words` set ((word, value): a bit a page, 32 pages a
    /// word), then `copies` ((guest address, bytes, import buffer, offset in it)) made from the
    /// mirror into guest memory through the imports, after all the work submitted before; with
    /// `wait`, until the GPU has done them (the wait in ns, else 0).
    pub fn run(&mut self, words: &[(u32, u32)], copies: &[(u64, u64, vk::Buffer, u64)], wait: bool) -> Result<u64, String> {
        if words.is_empty() && copies.is_empty() {
            return Ok(0);
        }
        let i = self.next;
        self.next = (self.next + 1) % self.slots.len();
        if self.slots[i].2 {
            let f = self.slots[i].1;
            self.wait_fence(f)?;
            self.slots[i].2 = false;
        }
        let (cb, fence, _) = self.slots[i];
        let d = self.device.clone();
        unsafe {
            vkr(d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()), "a release's command buffer reset")?;
            vkr(d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)), "a release's command buffer")?;
            // (After every command submitted before: their stores in the mirror.)
            let before = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[before], &[], &[]);
            held_runs(words, |w, n, v| {
                d.cmd_fill_buffer(cb, self.marks, (rdna::kernels::MARK_HELD_AT as u64 + w as u64) * 4, 4 * u64::from(n), v);
                if let Some(b) = &self.bridge {
                    d.cmd_fill_buffer(cb, b.marks, (rdna::kernels::MARK_HELD_AT as u64 + w as u64) * 4, 4 * u64::from(n), v);
                }
            });
            let mut k = 0;
            while k < copies.len() {
                let dst = copies[k].2;
                let mut regions: Vec<vk::BufferCopy> = Vec::new();
                while k < copies.len() && copies[k].2 == dst {
                    let (g, n, _, off) = copies[k];
                    match regions.last_mut() {
                        Some(r) if r.src_offset + r.size == g - self.mirror_base && r.dst_offset + r.size == off => r.size += n,
                        _ => regions.push(vk::BufferCopy { src_offset: g - self.mirror_base, dst_offset: off, size: n }),
                    }
                    k += 1;
                }
                d.cmd_copy_buffer(cb, self.mirror, dst, &regions);
            }
            // (Before every command submitted after, and the host's reads of what it copied.)
            let after = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[after], &[], &[]);
            vkr(d.end_command_buffer(cb), "a release's command buffer end")?;
            let cbs = [cb];
            let si = vk::SubmitInfo::default().command_buffers(&cbs);
            let _q = crate::gpu::queue_lock();
            if let Some(b) = &mut self.bridge {
                b.submit(&d, self.queue, cb, fence)?;
            } else {
                vkr(d.queue_submit(self.queue, &[si], fence), "a release's submission")?;
            }
        }
        self.slots[i].2 = true;
        self.runs += 1;
        if !wait {
            return Ok(0);
        }
        let ns = self.wait_fence(fence)?;
        self.slots[i].2 = false;
        Ok(ns)
    }
}

const TRIM_BYTES: u64 = 8 << 20;
const TRIM_WORDS: usize = 256;
const TRIM_NS: u64 = 200_000;

/// A single owner carries the extra reference from proposal through the walk,
/// ordered execution, pending binds and submission thread. Dropping a vetoed
/// offer returns credit, including when an entire queued operation is discarded.
pub struct MirrorOffer {
    credit: Arc<AtomicU64>,
    pages: Vec<u64>,
    stamps: Vec<u32>,
    pressure: bool,
    scheduled_flush: bool,
}

impl MirrorOffer {
    pub fn pages(&self) -> &[u64] {
        &self.pages
    }

    pub fn pressure(&self) -> bool {
        self.pressure
    }

    /// Compact both arrays in place. A later touch vetoes even a page that
    /// has become cold again while the offer was in transit.
    pub fn recheck(&mut self, touches: &[std::sync::atomic::AtomicU32], mut safe: impl FnMut(u64) -> bool) {
        use std::sync::atomic::Ordering::Relaxed;
        if Arc::strong_count(&self.credit) == 1 {
            // The executor that made this offer has shut down.
            self.pages.clear();
            self.stamps.clear();
            return;
        }
        let mut n = 0;
        for i in 0..self.pages.len() {
            let p = self.pages[i];
            if touches.get(p as usize).is_some_and(|t| t.load(Relaxed) == self.stamps[i]) && safe(p) {
                self.pages[n] = p;
                self.stamps[n] = self.stamps[i];
                n += 1;
            }
        }
        self.pages.truncate(n);
        self.stamps.truncate(n);
    }

    /// Count CPU work at each handoff, excluding time waiting in the queues.
    pub fn account(&self, elapsed: Duration) {
        if !self.pressure {
            self.credit.fetch_add(elapsed.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[derive(Default)]
struct MirrorRetirement {
    next: Option<u64>,
    again: bool,
    urgent: bool,
    blocked: bool,
    flush_due: bool,
    last_flip: Option<u64>,
    credit: Arc<AtomicU64>,
    pending: Option<Arc<AtomicU64>>,
    detached: Vec<(vk::DeviceMemory, vk::Buffer)>,
    quota: Option<usize>,
    previous: usize,
    scan_ns: u64,
}

impl MirrorRetirement {
    /// Nothing under way: no scan in progress and none asked for. An undue, unpressured flip
    /// then leaves every field as it is (`offer` returns before it changes one), so the order
    /// side may leave the call out (`Exec::mirror_trim_idle`).
    fn idle(&self) -> bool {
        self.next.is_none() && !self.again && !self.urgent
    }

    fn compatible(mirror: &Mirror, base: u64, page: u64, ordered: bool) -> bool {
        ordered && mirror.base == base && mirror.page == page && page != 0
    }

    fn take_credit(&mut self, mirror_batch: bool) -> Option<Arc<AtomicU64>> {
        if mirror_batch { self.pending.take() } else { None }
    }

    fn submitted(&mut self, mirror_batch: bool, pending: &mut Vec<(vk::DeviceMemory, vk::Buffer)>) {
        if mirror_batch {
            pending.append(&mut self.detached);
        }
    }

    fn budget(&mut self, page: u64) -> (usize, u64) {
        let ns = self.credit.swap(0, std::sync::atomic::Ordering::Relaxed);
        let limit = (TRIM_BYTES / page) as usize;
        let quota = if self.previous != 0 && ns > TRIM_NS {
            (self.previous / 2).max(1)
        } else {
            self.quota.unwrap_or(limit).saturating_add(1)
        }.min(limit);
        self.quota = Some(quota);
        // The clock already includes this slice's scan. Reserve only the
        // walk, order and lister work observed after the preceding scan.
        (quota, ns.saturating_sub(self.scan_ns) / self.previous.max(1) as u64)
    }

    fn offer(
        &mut self, mirror: &Mirror, flip: u64, due: bool, pressure: bool,
        now: u32, keep: u64, touches: &[std::sync::atomic::AtomicU32],
        mut busy: impl FnMut(u64) -> bool, mut elapsed_ns: impl FnMut() -> u64,
    ) -> Option<MirrorOffer> {
        use std::sync::atomic::Ordering::Relaxed;
        // Pressure preempts the scan. Remember a due round across a queued
        // bind, but never resume a pressure list once pressure has cleared.
        if pressure {
            self.next = None;
            self.again = false;
            self.blocked = false;
            self.flush_due = false;
            self.urgent |= due;
        } else {
            self.again |= due || self.urgent;
            self.flush_due |= due && self.blocked;
            self.urgent = false;
        }
        if self.last_flip == Some(flip) || Arc::strong_count(&self.credit) != 1 {
            return None;
        }
        let scheduled_flush = pressure || self.flush_due;
        if pressure {
            if !std::mem::take(&mut self.urgent) {
                return None;
            }
            self.next = Some(0);
        } else if self.next.is_none() {
            if !std::mem::take(&mut self.again) {
                return None;
            }
            self.next = Some(0);
        }
        self.last_flip = Some(flip);
        let (limit, reserve) = if pressure { (1 << 16, 0) } else { self.budget(mirror.page) };
        let mut offer = MirrorOffer {
            credit: self.credit.clone(), pages: Vec::new(), stamps: Vec::new(), pressure, scheduled_flush,
        };
        let mut left = TRIM_BYTES;
        let mut examined = 0usize;
        let mut retry = None;
        let words = if pressure { usize::MAX } else { TRIM_WORDS };
        mirror.scan_bound(&mut self.next, words, |p| {
            examined += 1;
            let stamp = touches.get(p as usize).map_or(0, |t| t.load(Relaxed));
            // The walk stamps flip + 1 in 32 bits. Keep zero and ambiguous
            // (including newer) stamps, even across the counter wrap.
            let age = now.wrapping_sub(stamp);
            if stamp != 0 && age < 1 << 31 && u64::from(age) > keep && !busy(p) && mirror.can_retire(p) {
                if !pressure {
                    let cost = mirror.retirement_bytes(p);
                    if cost > left {
                        if cost <= TRIM_BYTES {
                            retry = Some(p);
                            return false;
                        }
                        // No slice can accommodate this geometry. Keep backing.
                    } else {
                        left -= cost;
                        offer.pages.push(p);
                        offer.stamps.push(stamp);
                    }
                } else {
                    offer.pages.push(p);
                    offer.stamps.push(stamp);
                }
            }
            offer.pages.len() < limit && (pressure || (left >= mirror.page &&
                (examined % 8 != 0 || elapsed_ns().saturating_add(reserve.saturating_mul(offer.pages.len() as u64)) < TRIM_NS)))
        });
        if pressure {
            self.next = None;
        } else {
            self.next = retry.or(self.next);
            self.previous = offer.pages.len();
            self.scan_ns = elapsed_ns();
            self.credit.store(self.scan_ns, Relaxed);
        }
        (!offer.pages.is_empty()).then_some(offer)
    }

    fn admit(&mut self, offer: &MirrorOffer, here: bool, other: bool) -> bool {
        if !Arc::ptr_eq(&self.credit, &offer.credit) || offer.pages.is_empty() {
            return false;
        }
        if (here || other) && !offer.scheduled_flush {
            // Revisit from the first affected bit at the next flip. No confirmed
            // page or stamp survives this veto. The next full round may use the
            // original scheduled pre-release flush if both lanes stay busy.
            self.next = offer.pages.first().copied();
            self.blocked = true;
            self.flush_due |= self.again;
            return false;
        }
        self.blocked = false;
        self.flush_due = false;
        true
    }
}

#[cfg(test)]
mod retirement_tests {
    use super::{Arc, MirrorOffer, MirrorRetirement, TRIM_BYTES, TRIM_NS, vk};
    use crate::gpu::{Mirror, pending_bind_tests::{resident, retake}};
    use ash::vk::Handle;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    fn stamps(n: usize) -> Vec<AtomicU32> {
        (0..n).map(|_| AtomicU32::new(1)).collect()
    }

    fn slice(r: &mut MirrorRetirement, m: &Mirror, t: &[AtomicU32], flip: u64, due: bool) -> Option<MirrorOffer> {
        r.offer(m, flip, due, false, 2000, 1800, t, |_| false, || 0)
    }

    #[test]
    fn idle_retirement_changes_nothing_at_an_undue_flip() {
        let m = resident(4, false);
        let t = stamps(4);
        let mut r = MirrorRetirement::default();
        assert!(r.idle());
        assert!(slice(&mut r, &m, &t, 1, false).is_none());
        assert!(slice(&mut r, &m, &t, 2, false).is_none());
        assert!(r.idle() && !r.blocked && !r.flush_due && r.last_flip.is_none() && r.quota.is_none());
        // A due round, a pressure round's ask and a scan under way each make it busy.
        r.again = true;
        assert!(!r.idle());
        r.again = false;
        r.urgent = true;
        assert!(!r.idle());
        r.urgent = false;
        r.next = Some(0);
        assert!(!r.idle());
    }

    #[test]
    fn a_due_round_that_finds_nothing_leaves_it_idle_again() {
        let m = resident(4, false);
        let t = [0, 200, 1999, 2001].map(AtomicU32::new);
        let mut r = MirrorRetirement::default();
        assert!(slice(&mut r, &m, &t, 1, true).is_none());
        assert!(r.idle());
    }

    #[test]
    fn no_work_or_incompatible_geometry_keeps_backing() {
        let mut m = resident(4, false);
        assert!(MirrorRetirement::compatible(&m, m.base, m.page, true));
        assert!(!MirrorRetirement::compatible(&m, m.base, m.page / 2, true));
        assert!(!MirrorRetirement::compatible(&m, m.base + m.page, m.page, true));
        assert!(!MirrorRetirement::compatible(&m, m.base, m.page, false));
        let t = [0, 200, 1999, 2001].map(AtomicU32::new);
        let mut r = MirrorRetirement::default();
        assert!(slice(&mut r, &m, &t, 1, true).is_none());
        assert!(r.next.is_none());
        t[0].store(1, Relaxed);
        assert!(slice(&mut r, &m, &t, 2, false).is_none());
        assert!(m.take_binds().is_none());
        assert_eq!(m.bound_pages(), [0, 1, 2, 3]);
    }

    #[test]
    fn wrap_retouch_and_late_vetoes_are_conservative() {
        let m = resident(7, false);
        let t = [0, u32::MAX - 30, u32::MAX - 29, 2, 3, 4, 5].map(AtomicU32::new);
        let mut r = MirrorRetirement::default();
        let mut o = r.offer(&m, 1, true, false, 0, 30, &t, |_| false, || 0).unwrap();
        assert_eq!(o.pages(), &[1]);
        drop(o);
        let t = stamps(7);
        o = r.offer(&m, 2, true, false, 2000, 1800, &t, |g| g == 0, || 0).unwrap();
        t[1].store(2, Relaxed); // Still cold, but no longer the stamp proposed.
        o.recheck(&t, |g| g != 2); // Walk ownership.
        assert_eq!(o.pages(), &[3, 4, 5, 6]);
        o.recheck(&t, |g| g != 3 && g != 4); // Dirty or held at execution.
        t[5].store(2001, Relaxed); // Retouched before the lister runs.
        o.recheck(&t, |g| m.can_retire(g));
        assert_eq!(o.pages(), &[6]);
        o.recheck(&t, |_| false);
        assert!(!r.admit(&o, false, false));
        drop(o);
        assert!(slice(&mut r, &m, &t, 3, true).is_some());
    }

    #[test]
    fn budget_counts_rejects_and_recovers_after_a_slow_slice() {
        let m = resident(200, true);
        let t = stamps(200);
        let mut r = MirrorRetirement::default();
        let o = r.offer(&m, 1, true, false, 2000, 1800, &t, |p| p < 4, || TRIM_NS + 1).unwrap();
        assert_eq!(o.pages(), &[4, 5, 6, 7]);
        drop(o);
        assert_eq!(slice(&mut r, &m, &t, 2, false).unwrap().pages(), &[8, 9]);
        assert_eq!(slice(&mut r, &m, &t, 3, false).unwrap().pages(), &[10, 11, 12]);
        let mut r = MirrorRetirement::default();
        let o = slice(&mut r, &m, &t, 1, true).unwrap();
        assert_eq!(o.pages().len() as u64 * 2 * m.page, TRIM_BYTES);
        assert_eq!(r.next, Some(64));
    }

    #[test]
    fn open_lanes_retry_fresh_and_pressure_preempts_the_cursor() {
        let m = resident(200, false);
        let t = stamps(200);
        let mut r = MirrorRetirement::default();
        for (flip, a, b) in [(1, true, false), (2, false, true), (3, true, true)] {
            let o = slice(&mut r, &m, &t, flip, flip == 1).unwrap();
            assert_eq!(o.pages()[0], flip - 1);
            assert!(!r.admit(&o, a, b));
            t[(flip - 1) as usize].store(1999, Relaxed);
        }
        let queued = slice(&mut r, &m, &t, 300, false).unwrap();
        assert!(slice(&mut r, &m, &t, 301, true).is_none());
        assert!(!r.admit(&queued, true, false));
        drop(queued);
        let o = slice(&mut r, &m, &t, 302, false).unwrap();
        assert!(r.admit(&o, true, true) && o.scheduled_flush);
        assert!(r.offer(&m, 303, true, true, 2000, 30, &t, |_| false, || 0).is_none());
        drop(o);
        let urgent = r.offer(&m, 304, false, true, 2000, 30, &t, |_| false, || TRIM_NS).unwrap();
        assert!(urgent.pressure() && urgent.scheduled_flush);
        assert_eq!(urgent.pages().len(), 197);
        assert_eq!(urgent.pages()[0], 3);
        drop(urgent);
        assert!(slice(&mut r, &m, &t, 305, false).is_none());
    }

    #[test]
    fn credit_and_blocks_wait_for_the_covering_bind() {
        let mut m = resident(200, false);
        let t = stamps(200);
        let mut r = MirrorRetirement::default();
        let o = slice(&mut r, &m, &t, 1, true).unwrap();
        assert!(r.admit(&o, false, false));
        assert!(slice(&mut r, &m, &t, 2, false).is_none());
        m.unclaim(o.pages());
        r.pending = Some(o.credit);
        let block = (vk::DeviceMemory::from_raw(9), vk::Buffer::from_raw(4));
        r.detached.push(block);
        let mut pending = Vec::new();
        assert!(r.take_credit(false).is_none());
        r.submitted(false, &mut pending);
        assert!(pending.is_empty() && r.detached == [block]);
        assert!(slice(&mut r, &m, &t, 3, false).is_none());
        let batch = m.take_binds();
        let sent = r.take_credit(batch.is_some()).unwrap();
        assert!(Arc::ptr_eq(&sent, &r.credit));
        r.submitted(batch.is_some(), &mut pending);
        assert_eq!(pending, [block]);
        assert!(r.detached.is_empty());
        assert!(slice(&mut r, &m, &t, 4, false).is_none());
        drop(sent);
        assert_eq!(slice(&mut r, &m, &t, 5, false).unwrap().pages()[0], 128);
        assert!(slice(&mut r, &m, &t, 5, true).is_none());
    }

    #[test]
    fn abandoned_offer_cannot_invalidate_a_new_executor() {
        let m = resident(1, false);
        let t = stamps(1);
        let mut o = slice(&mut MirrorRetirement::default(), &m, &t, 1, true).unwrap();
        o.recheck(&t, |_| panic!("owner already gone"));
        assert!(o.pages().is_empty());
    }

    #[test]
    fn sliced_mappings_and_retained_bytes_match_bulk_after_drain() {
        let (mut bulk, mut sliced) = (resident(385, false), resident(385, false));
        let t = stamps(385);
        for i in (0..385).step_by(5) {
            t[i].store(1999, Relaxed);
        }
        let busy = |p: u64| p % 7 == 0;
        let cold: Vec<_> = bulk.bound_pages().into_iter().filter(|&p| !busy(p) && p % 5 != 0).collect();
        // Model a payload in each physical slot, independently of the virtual
        // mappings. Apply real sparse changes before fills on each submission.
        let mut slots: Vec<_> = (1..=385u64).map(|p| (p * 271).to_le_bytes()).collect();
        let mut mappings: Vec<_> = (0..slots.len()).map(Some).collect();
        let mut expected: Vec<_> = slots.iter().copied().map(Some).collect();
        bulk.unclaim(&cold);
        for b in bulk.take_binds().unwrap().binds {
            assert_eq!(b.memory, vk::DeviceMemory::null());
            // (Neighbouring unbinds merged into one, `merge_binds`: each page of it.)
            for i in 0..b.size / bulk.page {
                expected[(b.resource_offset / bulk.page + i) as usize] = None;
            }
        }
        // Retake a page from the first slice before its bind, then another
        // after the sweep. Neither must expose the previous occupant's bytes.
        for p in [1, 2] {
            retake(&mut bulk, p);
            expected[p as usize] = Some([0; 8]);
        }
        let mut r = MirrorRetirement::default();
        for flip in 1..=10 {
            if let Some(o) = r.offer(&sliced, flip, flip == 1, false, 2000, 1800, &t, busy, || 0) {
                assert!(r.admit(&o, false, false));
                sliced.unclaim(o.pages());
                if flip == 1 {
                    // (Which free slot comes back is the unclaim order's, last page first since
                    // upstream 0.2.3: a run's slots taken again in their order. The bytes check
                    // below is the test: the retake must never show the slot's previous bytes.)
                    retake(&mut sliced, 1);
                }
            } else if flip == 10 {
                retake(&mut sliced, 2);
            }
            let fills = sliced.take_zero_fills();
            if let Some(batch) = sliced.take_binds() {
                // (Neighbouring binds merged into one since upstream 0.2.3, `merge_binds`: each
                // page of a bind mapped in turn.)
                for b in batch.binds {
                    assert!(b.size != 0 && b.size % sliced.page == 0);
                    for i in 0..b.size / sliced.page {
                        mappings[(b.resource_offset / sliced.page + i) as usize] = match b.memory.as_raw() {
                            0 => None,
                            1 => Some((b.memory_offset / sliced.page + i) as usize),
                            _ => panic!("unexpected block"),
                        };
                    }
                }
            }
            for (offset, len) in fills {
                for p in offset / sliced.page..(offset + len) / sliced.page {
                    slots[mappings[p as usize].unwrap()] = [0; 8];
                }
            }
        }
        let actual: Vec<_> = mappings.into_iter().map(|s| s.map(|i| slots[i])).collect();
        assert!(r.next.is_none());
        assert_eq!(sliced.bound_pages(), bulk.bound_pages());
        assert_eq!(actual, expected);
        assert!(sliced.take_binds().is_none());
    }
}

// The staging allocator rounds up to 256. Use a preceding piece's
// unused tail only for a contiguous destination in this same batch.
// A wrap must record all previous copies before reusing their bytes.
fn upload_tail(last: Option<&vk::BufferCopy>, head: u64, dst: u64, size: u64, left: u64) -> u64 {
    let Some(r) = last else { return 0 };
    if r.dst_offset + r.size != dst {
        return 0;
    }
    let spare = head.saturating_sub(r.src_offset + r.size);
    if spare >= 256 || size.saturating_sub(spare).next_multiple_of(256) > left {
        return 0;
    }
    spare.min(size)
}

#[test]
fn adjacent_uploads_pack_without_crossing_wrap_or_a_gap() {
    let r = vk::BufferCopy { src_offset: 256, dst_offset: 40, size: 12 };
    assert_eq!(upload_tail(Some(&r), 512, 52, 4, 0), 4);
    assert_eq!(upload_tail(Some(&r), 512, 52, 260, 256), 244);
    assert_eq!(upload_tail(Some(&r), 512, 52, 260, 0), 0);
    assert_eq!(upload_tail(Some(&r), 512, 53, 4, 256), 0);
    assert_eq!(upload_tail(None, 512, 52, 4, 256), 0);
}

// The last immutable upload, kept only until the next recording, lane
// change, submission or sparse remap. Move the caller's storage here rather
// than copying it or reading back the GPU. Live imports never enter it.
#[derive(Default)]
struct UploadBatch<T>(Vec<(u64, T)>);

impl<T: AsRef<[u8]>> UploadBatch<T> {
    fn eligible(items: &[(u64, T)]) -> bool {
        if items.len() > 2048 {
            return false;
        }
        let (mut end, mut total) = (0, 0usize);
        for (addr, b) in items {
            let len = b.as_ref().len();
            if *addr < end || len == 0 || len > (8 << 20) - total {
                return false;
            }
            total += len;
            let Some(next) = addr.checked_add(len as u64) else { return false };
            end = next;
        }
        true
    }

    fn changed<'a>(&self, items: &'a [(u64, T)]) -> (Vec<(u64, &'a [u8])>, u64) {
        let mut keep = Vec::with_capacity(items.len());
        let (mut prev, mut saved) = (0usize, 0u64);
        for (addr, bytes) in items {
            let bytes = bytes.as_ref();
            while prev < self.0.len() && self.0[prev].0 < *addr {
                prev += 1;
            }
            let old = self.0.get(prev).filter(|(a, b)| a == addr && b.as_ref().len() == bytes.len());
            if let Some((_, prior)) = old {
                // Compare actual frozen bytes, including partial tails. Merge
                // consecutive changed pages so a hit never fragments a miss.
                let mut begin = 0;
                for (i, (a, b)) in bytes.chunks(4096).zip(prior.as_ref().chunks(4096)).enumerate() {
                    if a == b {
                        let end = i * 4096;
                        if begin < end {
                            keep.push((*addr + begin as u64, &bytes[begin..end]));
                        }
                        saved += a.len() as u64;
                        begin = end + a.len();
                    }
                }
                if begin < bytes.len() {
                    keep.push((*addr + begin as u64, &bytes[begin..]));
                }
            } else {
                keep.push((*addr, bytes));
            }
        }
        (keep, saved)
    }
}

#[test]
fn upload_reuse_keeps_changes_tails_and_unknown_ranges() {
    let mut prev = UploadBatch(vec![(16, vec![0u8; 8195])]);
    let mut next = prev.0.clone();
    assert_eq!(prev.changed(&next), (vec![], 8195));
    next[0].1[4097] = 1;
    assert_eq!(prev.changed(&next), (vec![(4112, &next[0].1[4096..8192])], 4099));
    next[0].1[8194] = 1;
    assert_eq!(prev.changed(&next), (vec![(4112, &next[0].1[4096..])], 4096));
    prev.0.clear();
    assert_eq!(prev.changed(&next), (vec![(16, &next[0].1[..])], 0));
    assert!(UploadBatch::eligible(&next));
    next.push((8192, vec![1]));
    assert!(!UploadBatch::eligible(&next));
}

pub struct Exec {
    frozen: UploadBatch<Vec<u8>>,
    snapshots: UploadBatch<std::sync::Arc<[u8]>>,
    pub gpu: Gpu,
    pub mirror: Mirror,
    ring: Buffer,
    ring_head: u64,
    staging: Buffer,
    st_head: u64,
    /// The staging ring's and the records' ring's submissions (`RingMarks`).
    st_marks: RingMarks,
    ring_marks: RingMarks,
    pub zero: Buffer,
    /// The zero page zeroed and the LOD statistics started (the first command buffer).
    zero_ready: bool,
    /// GetLodStats readback slots (`lod_stats_copy`), host-visible.
    lod_rb: Buffer,
    gds: Buffer,
    /// The loop watchdog's flag (non-zero once a module's loop gave up).
    pub watch: Buffer,
    debug: Buffer,
    pool: vk::CommandPool,
    cb: Option<vk::CommandBuffer>,
    hazards: hazard::Tracker,
    precise: precise::State,
    /// A command since the last barrier wrote memory, and whether only uploads did (`need_light`).
    dirty: bool,
    dirty_light: bool,
    /// While a GPU profile is under way: the code site that first asked for the barrier due
    /// (`site_code`), carried in the barrier's mark (its groups column).
    dirty_site: u32,
    /// Guest ranges written by buffer markers since the last full barrier (`write_marker`).
    marks_open: Vec<(u64, u64)>,
    /// The guest ranges of the CP writes recorded since the last barrier while only CP writes
    /// asked for the full barrier due (`write`, `cp_join_on`; any other ask empties it): a CP
    /// write overlapping none of them is recorded before that barrier, which serves them all.
    cp_open: Vec<(u64, u64)>,
    /// The barrier after uploads waits for their copies only (`DS_NATIVE_EXEC_LIGHT_UPLOADS=0`:
    /// a full barrier, as before 2026-11-28).
    pub light_uploads: bool,
    timeline: vk::Semaphore,
    value: u64,
    /// The mirror's sparse binds' own timeline and its last value (`flush`): a bind is not ordered
    /// against the command buffers submitted before it, and signalled on `timeline` it could pass a
    /// value ahead of one of them still running, so that what is freed by the timeline (retired
    /// images, the rings' space, dropped imports) was freed under running work.
    bind_timeline: vk::Semaphore,
    bind_value: u64,
    in_flight: VecDeque<InFlight>,
    /// Images retired since the last submission, and those submitted with the timeline value
    /// after which the GPU is done with them (`retire_image`).
    retire_pending: Vec<(NImage, Vec<vk::ImageView>)>,
    /// The pins of the images destroyed (`NImage::pin`), until `take_released_pins`.
    released_pins: Vec<(u64, u64)>,
    retire_queue: VecDeque<(u64, NImage, Vec<vk::ImageView>)>,
    /// Mirror blocks no page uses any more (`mirror_release`), freed once the GPU has passed the
    /// submission after their pages' unbind; and buffers retired (`retire_buffer`: a page of an
    /// image put back, `page_in`), destroyed with their memory (a null buffer for a block).
    retire_mem_pending: Vec<(vk::DeviceMemory, vk::Buffer)>,
    retirement: MirrorRetirement,
    retire_mem_queue: VecDeque<(u64, (vk::DeviceMemory, vk::Buffer))>,
    /// Ends of things a hook's work used (`retire_fn`: an upscaler's context), run once the GPU has
    /// passed the work recorded before them, as the images' and memory's.
    retire_fn_pending: Vec<Box<dyn FnOnce() + Send>>,
    /// The texel scatter's pipeline, its layout and its set's (`scatter_texels`), made at its
    /// first use.
    scatter: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout)>,
    retire_fn_queue: VecDeque<(u64, Box<dyn FnOnce() + Send>)>,
    free: Vec<vk::CommandBuffer>,
    pub stats: Stats,
    /// The memory of its images (`make_image`).
    pub images: ImageArena,
    /// The sparse textures' binds since the last submission (`make_texture`, `bind_parts`), sent
    /// with the mirror's before it: (their parts', their mip tails').
    pub(crate) img_binds: (Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)>, Vec<(vk::Image, Vec<vk::SparseMemoryBind>)>),
    /// The next bind waits for every lane's work submitted before it: the mirror's pages moved out
    /// of a block to empty it may still be read where they were (`Mirror::compact_blocks`).
    pub bind_after_work: bool,
    /// Formats and usages a sparse texture can be made of, as the device answered.
    pub(crate) sparse_fmt: std::collections::HashMap<(vk::Format, vk::ImageUsageFlags, bool), bool>,
    /// Why sparse textures were made whole instead (`make_texture`), and how often.
    pub sparse_why: std::collections::HashMap<String, u64>,
    /// A full barrier after every dispatch (else only where `order` asks
    /// for one: the title's own synchronization points).
    pub serial: bool,
    /// A full barrier after every dispatch only (diagnosis, `DS_NATIVE_EXEC_BARRIERS=dispatches`:
    /// whether the GPU overlaps consecutive dispatches at all).
    pub serial_dispatches: bool,
    /// The guest word the next dispatch or draw is conditional on (the CP's
    /// COND_EXEC: discarded when it holds zero), set by the caller.
    pub when: Option<u64>,
    /// The next dispatch's or draw's record words (its first record's, the
    /// pixel stage's second) loaded from memory its own work writes: (the
    /// record's dword, guest address, dwords), copied from the mirror into
    /// the record on the GPU right before the command, set by the caller.
    /// The title's work writes some constant blocks (a view's matrices) on
    /// the GPU before each pass, so guest memory when the walk resolves the
    /// record holds another pass's values.
    pub rec_loads: [Vec<(u32, u64, u32)>; 2],
    /// The next draw clears its stencil attachment's top-left 64x64 texels
    /// to 0x5A inside its rendering instance (diagnosis, set by the caller).
    pub stencil_probe: bool,
    /// The draws kept for one rendering instance (`gfx::Batch`): the next draw with the same
    /// targets joins it (`draw`); anything else recorded records it first (`end_pass`). A begin
    /// and end around every draw was ~9,800 rendering instances a frame at the gate, and around
    /// each indirect draw's guard pass and records' copies ~6,500 a heavy flip.
    batch: Option<gfx::Batch>,
    /// The next draw writes memory (its stages store): the batch it joins ends after it, so that no
    /// later draw's copies or guard pass are recorded before it (set by the caller).
    pub draw_writes: bool,
    /// The next draw's memory as the walk found it (`gfx::draw`'s batches): whether it may share
    /// a rendering instance with draws before it that write memory (it writes no image, and no
    /// buffer it also reads but by atomics), the span of the memory it reads (buffers, indices,
    /// indirect arguments, its records' loads) and of the buffers it writes.
    pub draw_join: (bool, Option<(u64, u64)>, Option<(u64, u64)>),
    /// The command buffers begun (a recording's serial), and the graphics state the current one
    /// holds (`draw` sets only what changed: ~30 calls a draw were ~6.4 us of it, ~9,800 draws a
    /// frame at the gate).
    cb_serial: u64,
    gfx_state: GfxCache,
    /// Alone mode's write-backs (`wb_copy`): a host-visible ring the GPU copies guest ranges of
    /// the mirror into after the work, its head, the copies not yet released by the thread that
    /// writes them to guest memory (ring bytes, the submission's timeline value, 0 not yet
    /// submitted), and the value that thread has released up to.
    wb: Option<Buffer>,
    /// Exact write-backs: the written-bit map the modules' store marks set (front end 2's layout,
    /// `rdna::kernels::MARK_*`), made by `enable_marks`.
    pub wmarks: Option<Buffer>,
    pub wbg: Option<WbGather>,
    /// `AB_SLOW_GPU`'s scratch buffer, made at its first use.
    slow_fill: Option<Buffer>,
    wb_head: u64,
    wb_inflight: VecDeque<(u64, u64, u64)>,
    wb_released: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The checkpoints' ring: the program, whether a draw and the lane of each
    /// marker, and the markers set (`checkpoint`).
    marks: Vec<(u64, bool, u8)>,
    marked: u64,
    /// The indirect arguments' guard (`guard_args`), made at its first use.
    guard: Option<guard::Guard>,
    /// The picture's slots shared with another device (`share_open`).
    share: Option<share::Share>,
    /// The probes' slots (`PROBE_SLOTS` of at least `PROBE_BYTES`) and those free.
    probes: Buffer,
    probe_free: Vec<usize>,
    /// GPU timestamps at each command buffer's start and end (`Stats::gpu_busy_ns`): the query
    /// pool and the timestamp period in ns, the next pair, the current command buffer's pair.
    tq: Option<(vk::QueryPool, f64)>,
    tq_next: u32,
    cb_slot: Option<u32>,
    /// The latest end timestamp counted (`Stats::gpu_busy_ns`: the spans' union).
    tq_covered: u64,
    /// The executor's flip (set by its owner at each), the counts at the last submission, and the
    /// heaviest timed submissions since `take_heavy` (the GPU's own ns, its span's, what it held).
    pub flip_now: u64,
    sub_at: SubWhat,
    /// The programs of the dispatches since the last submission (`note_prog`).
    sub_progs: [u64; 10],
    sub_gn: u64,
    heavy: Vec<(u64, u64, SubWhat)>,
    /// A one-flip GPU profile under way (`gprof_begin`).
    gprof: Option<GProf>,
    /// The last direct dispatch's groups (the GPU profile's marks).
    last_groups: u32,
    /// The compute pipeline and set the command buffer holds (its serial, the pipeline, the set):
    /// consecutive dispatches of a program bind them once.
    cbind: Option<lc::Bound>,
    compute_sets: lc::Classes,
    /// The open run of dispatches (`CsRun`): recorded, as the open batch of draws is, when anything
    /// else is (`end_pass`).
    crun: Option<CsRun>,
    /// The next dispatch's written guest ranges (set by the caller): a dispatch whose record loads
    /// words from a range an earlier dispatch of the open run writes begins a new run.
    pub disp_writes: Vec<(u64, u64)>,
    /// Batches' vectors kept for the next batches (`gfx::Batch`: emptied, their room kept; each
    /// rendering instance grew its own from nothing), and a draw's records' copies' scratch.
    batch_spare: Vec<(Vec<vk::BufferCopy>, Vec<guard::GuardJob>, Vec<gfx::BatchDraw>)>,
    draw_copies: Vec<vk::BufferCopy>,
    /// The title's queue of the op being recorded (set by the caller): the GPU profile's marks
    /// carry it.
    pub gq: u32,
    /// The open stretch of indirect dispatches (`IStretch`).
    istretch: Option<IStretch>,
    /// What recording a batch needs (`rec_ctx`), the recording worker (`RecWorker`), and the parts of
    /// the submission being recorded so far (`Seg`), submitted in order at `flush`.
    rec_ctx: Option<std::sync::Arc<gfx::RecCtx>>,
    rec: Option<RecWorker>,
    rec_failed: bool,
    /// An op of lane 1 being finished on lane 0 (`gfx_lane`): lane 1's next work waits for it.
    detour: bool,
    segs: Vec<Seg>,
    /// Lanes (NATIVE-DESIGN.md 7m, `set_lane`): the lane being recorded (0 the graphics queue's, 1
    /// the compute-family queue's), the other lane's command pool and free command buffers (swapped
    /// with `pool` and `free` at a change), lane 1's timeline, its last value and its command
    /// buffers in flight, and the other lane's last value the next submission waits for. Their
    /// first form is serial: every change of lane orders the new lane's work after the old one's,
    /// and `timeline`, `value` and everything keyed by them stay lane 0's (its submission after
    /// lane 1's work waits for it, so its value covers both).
    lane: usize,
    lane_other: Option<LaneParts>,
    /// The current lane's region of the records' ring and of the staging ring (lanes: each its
    /// half, `set_lane`; otherwise the whole of each).
    ring_base: u64,
    ring_size: u64,
    st_base: u64,
    st_size: u64,
    l1_timeline: vk::Semaphore,
    l1_value: u64,
    /// Each lane's timeline value last seen passed (`wait_ring`): a ring's mark at or below it
    /// is not asked of the driver again. After a ring's wrap every record placed met its lap's
    /// mark and asked (`wait_ring` ~2% of the executor's busy time, runs -144437 and -144610).
    tl_done: [u64; 2],
    /// The caller of `wait_idle` while it waits (the hitch census's note names it).
    idle_site: Option<&'static std::panic::Location<'static>>,
    l1_in_flight: VecDeque<(u64, Vec<vk::CommandBuffer>, Vec<u64>)>,
    /// Each lane's next submission's wait on the other lane's timeline (`lane_wait`, and in the
    /// serial form every change of lane), and the lane-1 value lane 0's submissions have waited
    /// for (`flush`'s join).
    waits: [Option<(vk::Semaphore, u64)>; 2],
    waited_l1: u64,
    /// The other lane's value each lane's submitted work has waited for (`lane_wait` passes over
    /// a wait it covers), and whether each lane's work marked its map since its last gather
    /// (`gather_lanes` gathers lane 1 only then).
    waited_sub: [u64; 2],
    marked_since: [bool; 2],
    /// The last draw's dynamic state's signature (`mdi_census`).
    mdi_last_sig: u64,
    /// Where the records' ring is on this device (`gpu::rec_place`): in place in mapped video
    /// memory, or the copy and why, for the log (`ring_place`).
    rec_why: String,
    /// Whether the current lane's records are written straight into `ring_dev`'s mapping
    /// (`rec_ptr`), latched at the lane's submission boundary (`take_ring_copy`); the other
    /// lane's is in `LaneParts::ring_copy`.
    rec_in: bool,
    /// The records' ring's copy in video memory that the shaders read and the records' slots'
    /// copies write (`ring_copy_on`); how far the current lane's region is copied (its head at
    /// the last submission, `flush_lane`); regions left for the next submission's copy (a lap's
    /// end met with nothing to submit, `ring_restart`).
    ring_dev: Option<Buffer>,
    ring_copied: u64,
    ring_pending: Vec<vk::BufferCopy>,
    /// The gathers' census (`wb_owners_on`), and whether this flip's gathers are copied for it
    /// (set by the runtime at each flip).
    wbc: Option<WbCensus>,
    pub wbc_on: bool,
    /// The census's tag for the next gather (the runtime's: its flip, point and queue).
    pub wbc_tag: u64,
    /// The submission thread (`submit_thread_on`), started at the first submission.
    sub: Option<Submitter>,
    /// The lanes' join (`join_on`).
    join: Option<Join>,
    /// The binds' value each lane's submissions have waited for (`flush_lane`): a lane's work after
    /// a bind the other lane's submission took waits for it too.
    bind_waited: [u64; 2],
    /// Whether this submission window's early bind went out (`bind_ahead`): at most one a window,
    /// reset at the window's end (`flush`).
    bind_win: BindWindow,
    /// The mirror blocks emptied before an early bind (`bind_ahead`): freed, like those of a
    /// bind at the flush, only once a submission has waited for that bind (`early_value`).
    early_blocks: Vec<(vk::DeviceMemory, vk::Buffer)>,
    early_value: u64,
    /// The executor's recorder (`defer::Recorder`: the device's calls, or into its list in deferred
    /// mode), and whether the submission being recorded is deferred (`defer_ok`): its command
    /// buffer is `defer::deferred_cb`, the worker records its list and batches into one.
    rc: defer::Recorder,
    defer: bool,
    /// The next dispatch's program when it is recorded inside a label range (`label_next`,
    /// `crate::gpu::labels`).
    label_next: Option<u64>,
    /// `DS_NATIVE_PROBE_SPIN` (a probe): the spin kernel's pipeline, layout, set and buffer (`spin`).
    spin: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet, Buffer)>,
    /// The linked graphics pipelines' set 0, one for each distinct set of bindings
    /// (`shared_set`), kept as long as the executor.
    #[allow(clippy::type_complexity)]
    shared_sets: std::sync::Mutex<std::collections::HashMap<(u64, Vec<(u32, i32, u64, u64)>), (vk::DescriptorPool, vk::DescriptorSet)>>,
}

impl Exec {
    /// The mapped GDS, for the dispatch capture (test tool).
    pub fn bench_gds(&self) -> Option<&Buffer> {
        Some(&self.gds)
    }

    /// Where the records' ring is, for the log.
    pub fn ring_place(&self) -> String {
        if self.ring_dev.is_none() {
            return "system memory (the copy to video memory is off)".to_string();
        }
        let now = if self.rec_in { "in place" } else { "copied" };
        if self.ring_dev.as_ref().is_some_and(|b| !b.ptr.is_null()) {
            format!("video memory the CPU writes in place ({}), now {now}; the system memory ring and a copy by the GPU at each submission where the switch is off", self.rec_why)
        } else {
            format!("system memory, copied to video memory by the GPU at each submission ({})", self.rec_why)
        }
    }

    /// Where the CPU writes the current lane's records: the video memory ring's mapping when the
    /// lane writes in place (`rec_in`), else the system memory ring (`ring_dev` is copied from
    /// it at the lane's next submission). GPU addresses, bindings and descriptors always name
    /// `ring_gpu`'s ring, so they do not change with the mode. The CPU only writes through it.
    #[inline]
    pub(crate) fn rec_ptr(&self) -> *mut u8 {
        match &self.ring_dev {
            Some(b) if self.rec_in && !b.ptr.is_null() => b.ptr,
            _ => self.ring.ptr,
        }
    }

    /// The records' ring as the GPU reads it and the records' slots' copies write it (`ring_dev`
    /// when copied to video memory).
    pub(crate) fn ring_gpu(&self) -> vk::Buffer {
        self.ring_dev.as_ref().map_or(self.ring.buffer, |b| b.buffer)
    }

    /// The executor on `gpu` with a mirror of guest bytes [base, base + size).
    pub fn new(gpu: Gpu, base: u64, size: u64) -> Result<Exec, String> {
        lc::init();
        guard::init_lc_gather();
        hazard::init();
        precise::init();
        let mirror = gpu.mirror(base, size)?;
        // (The records' ring in system memory, as before: the copy's source, the staging of the
        // GPU-written slots' neighbours, and the ring where the device offers no place in video
        // memory. With the copy on, the GPU's ring is one the device reports a device-local,
        // host-visible, coherent type with room for (`gpu::rec_place`; every command's shader
        // reads its record from it, the CPU only writes it) or a device-local buffer the copy
        // fills.)
        let ring = gpu.buffer(ring_bytes(), true)?;
        init_reccopy();
        init_rec_inplace();
        let (ring_dev, rec_why) = if ring_copy_on() {
            match gpu.rec_ring_place(ring_bytes()) {
                crate::gpu::RecPlace::InPlace(t) => match gpu.buffer_rec(ring_bytes(), t) {
                    Ok(b) => (Some(b), format!("memory type {t}")),
                    Err(e) => (Some(gpu.buffer(ring_bytes(), false)?), format!("copied: {e}")),
                },
                crate::gpu::RecPlace::Copy(why) => (Some(gpu.buffer(ring_bytes(), false)?), format!("copied: {why}")),
            }
        } else {
            (None, "off".to_string())
        };
        let rec_in = rec_inplace_enabled() && ring_dev.as_ref().is_some_and(|b| !b.ptr.is_null());
        let staging = gpu.buffer(staging_bytes(), true)?;
        // (In video memory: the LOD statistics' atomics past it. Zeroed, and the statistics started,
        // by the first command buffer, `cb_in`.)
        let zero = gpu.buffer(ZERO_BYTES + LOD_STATS_BYTES + COUNTS_BYTES, false)?;
        let lod_rb = gpu.buffer(LOD_SLOTS * LOD_STATS_BYTES, true)?;
        let gds = gpu.buffer(rdna::translate::GDS_BYTES as u64, true)?;
        let watch = gpu.buffer(4 * rdna::translate::WATCHDOG_DWORDS as u64, true)?;
        let debug = gpu.buffer(4096, true)?;
        // Research captures reserve wider slots at startup. Their stride stays fixed
        // even if recording is toggled with outstanding probes.
        let stride = if std::env::var_os("DS_NATIVE_READ_TARGETS").is_some() {
            16384
        } else if std::env::var_os("DS_NATIVE_READ_RANGES").is_some() {
            8192
        } else {
            PROBE_BYTES
        };
        let probes = gpu.buffer(PROBE_SLOTS as u64 * stride, true)?;
        unsafe {
            std::ptr::write_bytes(gds.ptr, 0, rdna::translate::GDS_BYTES as usize);
            std::ptr::write_bytes(watch.ptr, 0, 4 * rdna::translate::WATCHDOG_DWORDS as usize);
        }
        let pool = vkr(unsafe { gpu.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }, "command pool")?;
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let timeline = vkr(unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) }, "timeline")?;
        let mut ty2 = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let bind_timeline = vkr(unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty2), None) }, "the binds' timeline")?;
        // (The lanes' join from the start: the guest thread waits on the timeline the first guest
        // point names, `timeline_info`.)
        let join = if (join_on() || ac_reserved()) && gpu.jqueue.is_some() {
            let mut ty3 = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let sem = vkr(unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty3), None) }, "the lanes' join timeline")?;
            Some(Join { sem, value: 0, ac_ready: false, ac_routing: false })
        } else {
            None
        };
        {
            use ash::vk::Handle;
            sync_name(timeline.as_raw(), "lane 0's timeline");
            sync_name(bind_timeline.as_raw(), "the binds' timeline");
            sync_name(gpu.queue.as_raw(), "the graphics queue");
            if let Some(q) = gpu.bqueue {
                sync_name(q.as_raw(), "the bind queue");
            }
            let line = format!("native exec: the sparse binds' queue: {}", gpu.bqueue_said);
            if let Some(log) = crate::gpu::LOG.get() {
                log(&line);
            } else {
                eprintln!("{line}");
            }
            if let Some(j) = &join {
                sync_name(j.sem.as_raw(), "the join's timeline");
            }
            if let Some(q) = gpu.cqueue {
                sync_name(q.as_raw(), "the compute queue");
            }
            if let Some(q) = gpu.jqueue {
                sync_name(q.as_raw(), "the join's queue");
            }
        }
        // (The GPU's own time a command buffer: the title's frame waits for the GPU's results of the
        // work it just submitted, twice a heavy flip, run -233536.)
        let period = unsafe { gpu.instance.get_physical_device_properties(gpu.pdev) }.limits.timestamp_period as f64;
        let tq = unsafe { gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * TQ_PAIRS), None) }.ok().map(|p| (p, period));
        let rc = defer::Recorder::new(gpu.device.clone(), gpu.cond.clone(), gpu.ckpt.clone(), gpu.marker.clone());
        let mut images = ImageArena::default();
        images.maintenance8 = gpu.maintenance8;
        Ok(Exec { frozen: Default::default(), snapshots: Default::default(), gpu, mirror, ring, ring_head: 0, staging, st_head: 0, st_marks: RingMarks::default(), ring_marks: RingMarks::default(), zero, zero_ready: false, lod_rb, gds, watch, debug, pool, cb: None, hazards: Default::default(), precise: Default::default(), dirty: false, dirty_light: false, dirty_site: 0, marks_open: Vec::new(), cp_open: Vec::new(), light_uploads: true, timeline, value: 0, bind_timeline, bind_value: 0, in_flight: VecDeque::new(), retire_pending: Vec::new(), released_pins: Vec::new(), retire_queue: VecDeque::new(), retire_mem_pending: Vec::new(), retirement: MirrorRetirement::default(), retire_mem_queue: VecDeque::new(), retire_fn_pending: Vec::new(), retire_fn_queue: VecDeque::new(), scatter: None, free: Vec::new(), stats: Stats::default(), images, img_binds: (Vec::new(), Vec::new()), bind_after_work: false, sparse_fmt: std::collections::HashMap::new(), sparse_why: std::collections::HashMap::new(), serial: false, serial_dispatches: false, when: None, rec_loads: [Vec::new(), Vec::new()], stencil_probe: false, batch: None, draw_writes: false, draw_join: (false, None, None), cb_serial: 0, gfx_state: GfxCache::default(), wb: None, wmarks: None, wbg: None, slow_fill: None, wb_head: 0, wb_inflight: VecDeque::new(), wb_released: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)), marks: Vec::new(), marked: 0, guard: None, share: None, probes, probe_free: (0..PROBE_SLOTS).rev().collect(), tq, tq_next: 0, cb_slot: None, tq_covered: 0, flip_now: 0, sub_progs: [0; 10], sub_at: SubWhat::default(), sub_gn: 0, heavy: Vec::new(), gprof: None, last_groups: 0, cbind: None, compute_sets: Default::default(), crun: None, disp_writes: Vec::new(), gq: 0, batch_spare: Vec::new(), draw_copies: Vec::new(), istretch: None, rec_ctx: None, rec: None, rec_failed: false, detour: false, segs: Vec::new(), lane: 0, lane_other: None, ring_base: 0, ring_size: ring_bytes(), st_base: 0, st_size: staging_bytes(), l1_timeline: vk::Semaphore::null(), l1_value: 0, tl_done: [0; 2], idle_site: None, l1_in_flight: VecDeque::new(), waits: [None, None], waited_l1: 0, waited_sub: [0, 0], marked_since: [false, false], mdi_last_sig: 0, rec_why, rec_in, ring_dev, ring_copied: 0, ring_pending: Vec::new(), wbc: None, wbc_on: false, wbc_tag: 0, sub: None, join, bind_waited: [0, 0], bind_win: BindWindow::default(), early_blocks: Vec::new(), early_value: 0, rc, defer: false, label_next: None, spin: None, shared_sets: Default::default() })
    }

    /// The pipeline of a program for these group size, RSRC2 and wave size
    /// (`spec` carries them): its native module and set 0 bound to the
    /// executor's record ring and helper buffers.
    pub fn pipe(&self, hash: u64, insts: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec) -> Result<Pipe, String> {
        PIPE_PHASE.store(1, std::sync::atomic::Ordering::Relaxed);
        let r = build_compute(&self.pipe_factory(), hash, insts, plan, spec).and_then(|b| {
            PIPE_PHASE.store(2, std::sync::atomic::Ordering::Relaxed);
            self.pipe_from(b)
        });
        // (Back to none once made: left at 2, a later stall named the driver and saved the last
        // pipeline's modules as if it were stuck there, run -213859.)
        PIPE_PHASE.store(0, std::sync::atomic::Ordering::Relaxed);
        r
    }

    /// The device's part of pipeline making for other threads (`build_compute`).
    pub fn pipe_factory(&self) -> PipeFactory {
        factory_of(&self.gpu)
    }

    /// A pipeline built by `build_compute` made usable: its set 0 bound to the executor's record
    /// ring and helper buffers.
    pub fn pipe_from(&self, b: Built) -> Result<Pipe, String> {
        use rdna::translate::BindingKind as K;
        self.gpu.pcache_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        let Built { pipeline, layout, set_layout, bindings, made_in, translated_in, modes, marked, heavy, batched, wave_sg, .. } = b;
        let destroy = |g: &Gpu| unsafe {
            g.device.destroy_pipeline(pipeline, None);
            g.device.destroy_pipeline_layout(layout, None);
            g.device.destroy_descriptor_set_layout(set_layout, None);
        };
        let mut binds = Vec::new();
        let mut marks_at = None;
        for b in &bindings {
            match b.kind {
                K::SgprData => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.ring_gpu(), ring_bytes())),
                K::Gds => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.gds.buffer, self.gds.size)),
                K::Watchdog => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.watch.buffer, self.watch.size)),
                K::Debug => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.debug.buffer, self.debug.size)),
                // (Lane 0's map, whichever lane is recorded now: lane 1's set is `lane_set`'s.)
                K::Marks if self.lane_marks(0).is_some() => {
                    let m = self.lane_marks(0).unwrap();
                    marks_at = Some(binds.len());
                    binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, m.buffer, m.size));
                }
                K::Address(_) => {}
                ref k => {
                    destroy(&self.gpu);
                    return Err(format!("binding {k:?}"));
                }
            }
        }
        let (pool, set) = match self.gpu.buffer_set(set_layout, &binds) {
            Ok(x) => x,
            Err(e) => {
                destroy(&self.gpu);
                return Err(e);
            }
        };
        let set = self.compute_sets.identify(set, &binds);
        Ok(Pipe { pipeline, layout, set_layout, pool, set, made_in, translated_in, marked, heavy, batched, wave_sg, modes, binds, marks_at, set1: std::cell::OnceCell::new() })
    }

    /// A pipeline built by `build_compute` and never used, destroyed (the executor's thread).
    pub fn free_built(&self, b: Built) {
        unsafe {
            self.gpu.device.destroy_pipeline(b.pipeline, None);
            self.gpu.device.destroy_pipeline_layout(b.layout, None);
            self.gpu.device.destroy_descriptor_set_layout(b.set_layout, None);
        }
    }

    pub fn free_pipe(&self, p: Pipe) {
        unsafe {
            self.gpu.device.destroy_pipeline(p.pipeline, None);
            self.gpu.device.destroy_descriptor_pool(p.pool, None);
            if let Some((pool, _)) = p.set1.get() {
                self.gpu.device.destroy_descriptor_pool(*pool, None);
            }
            self.gpu.device.destroy_pipeline_layout(p.layout, None);
            self.gpu.device.destroy_descriptor_set_layout(p.set_layout, None);
        }
    }

    /// Points a record written with guest addresses at the mirror: its
    /// zero page and every buffer resource's address entry (0, or an address
    /// outside the mirror: the zero page), claiming the pages they name.
    /// The record writer must have had a registry that returns guest
    /// addresses (`address(a) = a`) and zero for the zero page.
    pub fn place(&mut self, w: &Writer, plan: &rdna::analysis::Plan, rec: &mut [u32]) -> Result<(), String> {
        let zero = self.zero.address;
        let at = w.address_entry(0) - rdna::translate::ADDR_HEADER_DWORDS as usize;
        if at + 1 < rec.len() {
            rec[at] = zero as u32;
            rec[at + 1] = (zero >> 32) as u32;
        }
        // (The mirror's device address at the translator's span base, for the loads a program reads
        // on the GPU, `Spec::gpu_loads` with `Spec::pt_linear`.)
        if at + 3 < rec.len() {
            let m = self.mirror.device_address(rdna::translate::PT_BASE);
            rec[at + 2] = m as u32;
            rec[at + 3] = (m >> 32) as u32;
        }
        for (r, res) in plan.resources.iter().enumerate() {
            self.place_one(w, res, r, rec)?;
        }
        // (The pages claimed so far bound at once, on the bind queue: `bind_ahead`.)
        self.bind_ahead()?;
        Ok(())
    }

    /// `place` for these resources alone: a run's member's own buffers (`record::MemberParts`),
    /// over its run's first record as `place` placed it.
    pub fn place_res(&mut self, w: &Writer, plan: &rdna::analysis::Plan, rec: &mut [u32], which: &[u32]) -> Result<(), String> {
        for &r in which {
            if let Some(res) = plan.resources.get(r as usize) {
                self.place_one(w, res, r as usize, rec)?;
            }
        }
        self.bind_ahead()?;
        Ok(())
    }

    /// Resource `r`'s address entry (`place`): a buffer's or global base's guest address made the
    /// mirror's device address, its pages claimed.
    fn place_one(&mut self, w: &Writer, res: &rdna::analysis::Resource, r: usize, rec: &mut [u32]) -> Result<(), String> {
        use rdna::analysis::ResKind;
        if !matches!(res.kind, ResKind::Buffer | ResKind::Global) {
            return Ok(());
        }
        let e = w.address_entry(r);
        if e + 2 >= rec.len() {
            return Ok(());
        }
        // (A buffer resolved on the GPU, `Spec::gpu_res` with `pt_linear`: the mirror's device
        // address of the translator's span base, where the shader adds the guest offset of what
        // it reads. Its pages are the takes' and their uploads' to claim.)
        if w.gpu_resolved(r) {
            let m = self.mirror.device_address(rdna::translate::PT_BASE);
            rec[e] = m as u32;
            rec[e + 1] = (m >> 32) as u32;
            return Ok(());
        }
        let zero = self.zero.address;
        let va = rec[e] as u64 | (rec[e + 1] as u64) << 32;
        let range = rec[e + 2] as u64;
        let dev = if va != 0 && self.mirror.contains(va, range.max(4)) {
            let before = self.mirror.pages;
            let capped = self.gpu.sparse_strict && global_claim_cap();
            let claim = match res.kind {
                ResKind::Global if res.extent.is_none() && !res.written && capped => range.min(GLOBAL_CLAIM_CAP),
                ResKind::Buffer if capped && range > GLOBAL_CLAIM_CAP => {
                    let cap = if res.written { WRITTEN_CLAIM_CAP } else { GLOBAL_CLAIM_CAP };
                    if range > cap {
                        let mut b = BUFFER_CAPS.lock().unwrap_or_else(|e| e.into_inner());
                        b.0[res.written as usize] += 1;
                        if range > b.1 .1 {
                            b.1 = (va, range, res.written);
                        }
                    }
                    range.min(cap)
                }
                _ => range,
            };
            self.mirror.claim(&self.gpu, va, claim.max(4))?;
            let grew = self.mirror.pages.saturating_sub(before);
            if grew > 0 {
                let k = if matches!(res.kind, ResKind::Buffer) { 0 } else if res.extent.is_some() { 1 } else { 2 };
                MIRROR_GROWN[k].fetch_add(grew * self.mirror.page, std::sync::atomic::Ordering::Relaxed);
                if k == 0 && res.written {
                    MIRROR_GROWN[3].fetch_add(grew * self.mirror.page, std::sync::atomic::Ordering::Relaxed);
                }
            }
            self.mirror.device_address(va)
        } else {
            zero
        };
        rec[e] = dev as u32;
        rec[e + 1] = (dev >> 32) as u32;
        Ok(())
    }

    /// Whether `mirror_offer` at a flip that is neither due nor under pressure would change
    /// nothing (no scan under way, none asked for): the order side then does not wait for the
    /// lister to make the call.
    pub fn mirror_trim_idle(&self) -> bool {
        self.retirement.idle()
    }

    /// Called once per flip at the existing lister handoff. Only a due round
    /// starts a scan. An unfinished round resumes independently of the cadence.
    pub fn mirror_offer(
        &mut self, due: bool, pressure: bool, now: u32, keep: u64, base: u64, page: u64,
        touches: &[std::sync::atomic::AtomicU32], busy: impl FnMut(u64) -> bool,
    ) -> Option<MirrorOffer> {
        if !MirrorRetirement::compatible(&self.mirror, base, page, trim_after_work() && submit_thread_on() && self.gpu.sparse) {
            return None;
        }
        let start = Instant::now();
        self.retirement.offer(&self.mirror, self.flip_now, due, pressure, now, keep, touches,
            busy, || start.elapsed().as_nanos() as u64)
    }

    /// At the ordered release, before the next take. Never defer confirmed
    /// pages into a later recording. The bind rides the next real submission.
    pub fn mirror_release_offer(
        &mut self, mut offer: MirrorOffer, touches: &[std::sync::atomic::AtomicU32],
    ) -> Result<u64, String> {
        let start = Instant::now();
        let open = (self.lane_open(), self.other_open());
        if !self.retirement.admit(&offer, open.0, open.1) {
            offer.account(start.elapsed());
            return Ok(0);
        }
        // With one lane, `mirror_limbo`: the pages stay bound until the GPU has passed the work
        // recorded so far, then `mirror_drain` unbinds them a few runs a flip, no bind waiting
        // for the work before it and no flush first (`mirror_release`).
        let limbo = mirror_limbo() && self.lane_other.is_none() && self.l1_value == 0;
        if !limbo && (offer.pressure || open.0 || open.1) {
            self.flush()?;
        }
        let m = &self.mirror;
        offer.recheck(touches, |p| m.can_retire(p) && !held_any(m.base + p * m.page, m.page));
        if offer.pages.is_empty() {
            offer.account(start.elapsed());
            return Ok(0);
        }
        if limbo {
            self.mirror.retire(&offer.pages, self.value + 1);
            offer.account(start.elapsed());
            return Ok(0);
        }
        let n = self.stage_mirror_release(&offer.pages, true);
        offer.account(start.elapsed());
        if n != 0 {
            self.retirement.pending = Some(offer.credit);
        }
        Ok(n)
    }

    /// Mirror pages (indices from its base) given back: unbound with the next submission's binds
    /// (no work since reads them: the caller's to ensure), the blocks they emptied freed once
    /// the GPU has passed it. The pages unbound.
    /// (`trim_after_work`: the work recorded so far submitted first, and the bind that unbinds
    /// them made to wait for every lane's work submitted before it, `bind_after_work`. A bind is
    /// unordered against the work submitted before it, and work recorded before the give-back
    /// went out in one submission with the work after it, so behind the bind: a page given back
    /// was unbound under work that could still read it, NATIVE-FINDINGS.md 2026-12-12.)
    /// (With one lane, `mirror_limbo`: kept bound until the GPU has passed the work recorded so
    /// far, then unbound a few at a time, `mirror_drain`, no bind waiting for anything. Waited
    /// for, a give-back drained the GPU every 30 flips, then unbound its hundreds of pages one by
    /// one: 0.07-2.6 s a round on players' PCs, 60-80% of their hitches, NATIVE-FINDINGS.md
    /// 2026-12-16.)
    pub fn mirror_release(&mut self, pages: &[u64]) -> Result<u64, String> {
        if mirror_limbo() && self.lane_other.is_none() && self.l1_value == 0 {
            self.mirror.retire(pages, self.value + 1);
            return Ok(0);
        }
        let (base, page) = (self.mirror.base, self.mirror.page);
        let after = trim_after_work() && submit_thread_on() && pages.iter().any(|&p| self.mirror.is_bound(base + p * page));
        if after {
            self.flush()?;
        }
        Ok(self.stage_mirror_release(pages, after))
    }

    fn stage_mirror_release(&mut self, pages: &[u64], after: bool) -> u64 {
        self.invalidate_uploads();
        let before = self.mirror.pages;
        let freed = self.mirror.unclaim(pages);
        self.retirement.detached.extend(freed);
        if after && self.mirror.pages < before {
            self.bind_after_work = true;
        }
        before - self.mirror.pages
    }

    /// The pages given back whose last work the GPU has passed (`Mirror::due`), unbound with the
    /// next submission's binds: at most `runs` runs of neighbours of at most 16 pages. The pages
    /// unbound.
    pub fn mirror_drain(&mut self, runs: usize) -> Result<u64, String> {
        if self.mirror.limbo_len() == 0 {
            return Ok(0);
        }
        let done = vkr(unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) }, "timeline value")?;
        // (A lost device reads as every value passed.)
        if done == u64::MAX {
            return Ok(0);
        }
        let pages = self.mirror.due(done, runs, 16);
        if pages.is_empty() {
            return Ok(0);
        }
        let before = self.mirror.pages;
        let freed = self.mirror.unclaim(&pages);
        self.retire_mem_pending.extend(freed);
        Ok(before - self.mirror.pages)
    }

    /// Under video memory's pressure (NATIVE-DESIGN.md 11): the mirror's emptiest blocks emptied
    /// by moving their pages on the GPU into the other blocks' free slots (at most `max` blocks,
    /// `Mirror::compact_blocks`): the work so far submitted, then the pages copied block to block
    /// in a submission of their own, then bound at their new slots by a bind that waits for all of
    /// that (`bind_after_work`), the blocks left empty freed once the GPU has passed it. Pages
    /// given back leave free slots only new pages fill, and a block's memory goes only once none
    /// of its pages is left: at an 8 GB card's budget the blocks held 0.13-0.67 GB more than the
    /// pages (run -234955). The pages keep their contents (the GPU's results among them) and
    /// their addresses. Returns the pages moved and the blocks freed.
    pub fn mirror_compact(&mut self, max: usize) -> Result<(u64, u64), String> {
        self.invalidate_uploads();
        if !submit_thread_on() {
            return Ok((0, 0));
        }
        let from: Vec<u32> = self.mirror.compact_blocks(max).into_iter().map(|(b, _)| b).collect();
        if from.is_empty() {
            return Ok((0, 0));
        }
        // (The work recorded so far submitted with its binds: the copies read what it wrote.)
        self.flush()?;
        let moves = self.mirror.plan_moves(&from);
        if moves.is_empty() {
            return Ok((0, 0));
        }
        let copies = self.mirror.copies(&moves);
        self.need_full();
        let cb = self.cb()?;
        unsafe {
            for (src, dst, regions) in &copies {
                self.rc.cmd_copy_buffer(cb, *src, *dst, regions);
            }
        }
        self.need_full();
        // (The copies submitted before the pages are bound anew: nothing reads or writes them in
        // between, the next bind waiting for both lanes' work, the next submissions for the bind.)
        self.flush()?;
        let freed = self.mirror.commit_moves(&moves);
        let n = freed.len() as u64;
        self.retirement.detached.extend(freed);
        self.bind_after_work = true;
        self.stats.mirror_moved_pages += moves.len() as u64;
        self.stats.mirror_blocks_freed += n;
        Ok((moves.len() as u64, n))
    }

    /// Lane `l`'s free command buffers (`lane`).
    fn lane_free(&mut self, l: usize) -> &mut Vec<vk::CommandBuffer> {
        if l == self.lane {
            &mut self.free
        } else {
            &mut self.lane_other.as_mut().expect("the other lane").free
        }
    }

    /// Lane 1's command buffers the GPU has passed back to its free list.
    fn reclaim_l1(&mut self) -> Result<(), String> {
        if self.l1_in_flight.is_empty() {
            return Ok(());
        }
        let done = vkr(unsafe { self.gpu.device.get_semaphore_counter_value(self.l1_timeline) }, "lane 1's timeline value")?;
        while self.l1_in_flight.front().is_some_and(|f| f.0 <= done) {
            let (_, cbs, wjobs) = self.l1_in_flight.pop_front().unwrap();
            for cb in cbs {
                vkr(unsafe { self.gpu.device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }, "reset")?;
                self.lane_free(1).push(cb);
            }
            // (Lane 1's deferred jobs back to the worker, as lane 0's are in `reclaim`.)
            if !wjobs.is_empty() {
                if let Some(w) = self.rec.as_ref() {
                    let _ = w.tx.send(RecMsg::Recycle(wjobs));
                }
            }
        }
        Ok(())
    }

    /// The lane recorded from here (`lane`): 0 the graphics queue's, 1 the compute-family queue's
    /// (`Gpu::cqueue`, `DS_NATIVE_SHARE_COMPUTE=1`; without it, or while a GPU profile runs, lane 0
    /// stays). Each lane's recording stays open across the change (`switch_lane`): a lane's work
    /// is submitted at a wait across lanes (`lane_wait`), at a guest point and at the flip
    /// (`flush`), not at each change.
    pub fn set_lane(&mut self, l: usize) -> Result<(), String> {
        // (An op finished on lane 0 (`gfx_lane`): its work submitted, lane 1's next work after it.)
        if self.detour {
            self.detour = false;
            if self.lane == 0 {
                self.flush_lane()?;
            }
            if self.value > 0 {
                self.add_wait(1, self.timeline, self.value);
            }
        }
        // (Lane 1 only with the recording worker: a command buffer an op holds while it finishes
        // on lane 0 is then the worker's list, which goes with the lane, `gfx_lane`.)
        if l == self.lane || (l == 1 && (self.gpu.cqueue.is_none() || self.gprof.is_some() || !rec_worker_on() || !submit_thread_on())) {
            return Ok(());
        }
        if self.lane_other.is_none() {
            // (The guard's ring made first if not yet: its halves the lanes'.)
            if self.guard.is_none() {
                let g = self.make_guard()?;
                self.guard = Some(g);
            }
            let cfam = self.gpu.share_families.iter().copied().find(|&f| f != self.gpu.family).ok_or("no compute family")?;
            let pool = vkr(unsafe { self.gpu.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(cfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }, "lane 1's command pool")?;
            let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            self.l1_timeline = vkr(unsafe { self.gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) }, "lane 1's timeline")?;
            sync_name(ash::vk::Handle::as_raw(self.l1_timeline), "lane 1's timeline");
            self.tl_done[1] = 0;
            // (The rings split: lane 0 keeps their first halves, from a new lap if its head is past
            // them; lane 1 takes the second halves, with marks of its own timeline, once lane 0's
            // work that may still read them is done: once a run.)
            self.flush_lane()?;
            self.reclaim(true)?;
            let (rh, sh) = (ring_bytes() / 2, staging_bytes() / 2);
            if self.ring_head > rh {
                self.ring_marks.wrap();
                self.ring_restart();
            }
            if self.st_head > sh {
                self.st_marks.wrap();
                self.st_head = 0;
            }
            self.ring_size = rh;
            self.st_size = sh;
            let (wmarks, wbg) = if self.wmarks.is_some() {
                let (m, g) = self.make_lane_marks()?;
                (Some(m), Some(g))
            } else {
                (None, None)
            };
            let guard = self.guard_split()?;
            self.lane_other = Some(LaneParts { pool, free: Vec::new(), ring: (rh, rh, 0, RingMarks::default()), ring_copy: (0, Vec::new(), self.rec_in), st: (sh, sh, 0, RingMarks::default()), wmarks, wbg, open: LaneOpen::default(), guard });
        }
        // (The serial form, a diagnosis: each change submits the old lane's work and the new
        // lane's next submission waits for it.)
        if lanes_serial() {
            self.flush_lane()?;
        }
        self.stats.lane_changes += 1;
        self.switch_lane(l)
    }

    /// Work only the graphics queue does (a draw, a depth or stencil image's clear or copy: Vulkan's
    /// compute queues have neither) asked for on lane 1: the rest of the op recorded on lane 0,
    /// after lane 1's work so far, and lane 1's next work after it (`detour`, ended at the next
    /// `set_lane`). Lane 0's open work goes first without the wait. Commands the op records through
    /// a command buffer it already holds go into the worker's list, which is lane 0's from here.
    pub fn gfx_lane(&mut self) -> Result<(), String> {
        if self.lane != 1 || self.lane_other.is_none() {
            return Ok(());
        }
        self.flush_lane()?;
        let v1 = self.l1_value;
        self.switch_lane(0)?;
        if self.lane_open() {
            self.flush_lane()?;
        }
        if v1 > 0 {
            self.add_wait(0, self.l1_timeline, v1);
        }
        self.detour = true;
        self.stats.lane_detours += 1;
        // (Lane 0's recording begun: the worker's list from here is lane 0's, also for a command
        // buffer the op already held, and goes with lane 0's next change or submission.)
        self.cb()?;
        Ok(())
    }

    /// `gfx_lane` where an image's aspects need it: a depth or stencil image's clears and copies.
    pub(crate) fn gfx_for(&mut self, aspect: vk::ImageAspectFlags) -> Result<(), String> {
        if self.lane == 1 && aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            self.gfx_lane()
        } else {
            Ok(())
        }
    }

    /// Whether the current lane has work recorded and not yet submitted.
    fn lane_open(&self) -> bool {
        self.cb.is_some() || !self.segs.is_empty()
    }

    /// Whether the other lane has work recorded and not yet submitted.
    fn other_open(&self) -> bool {
        self.lane_other.as_ref().is_some_and(|o| o.open.cb.is_some() || !o.open.segs.is_empty())
    }

    /// The lane `l` made current: the old lane's open pass ended (its batch, run or stretch
    /// recorded) and its deferred list so far sent to the worker, its recording kept open; the new
    /// lane's pool, free list, rings, maps and open recording swapped in. In the serial form
    /// (`DS_NATIVE_LANES_SERIAL=1`) its next submission waits for the old lane's last one;
    /// otherwise the waits are the title's order's (`lane_wait`). The bound pipelines and graphics
    /// state are bound again after a change (`cb_serial`).
    fn switch_lane(&mut self, l: usize) -> Result<(), String> {
        self.invalidate_uploads();
        if l == self.lane {
            return Ok(());
        }
        let (sem, val) = if self.lane == 0 { (self.timeline, self.value) } else { (self.l1_timeline, self.l1_value) };
        if val > 0 && lanes_serial() {
            self.add_wait(l, sem, val);
        }
        if let Some(cb) = self.cb {
            self.end_pass(cb);
        }
        if self.defer {
            let list = self.rc.take();
            if list.len() > 0 {
                let lane = self.lane;
                if self.rec.as_mut().is_none_or(|w| w.send_deferred(list, None, lane).is_err()) {
                    self.rec_failed = true;
                }
            }
        }
        let mut o = self.lane_other.take().ok_or("no second lane")?;
        let oo = std::mem::take(&mut o.open);
        let open = LaneOpen {
            cb: std::mem::replace(&mut self.cb, oo.cb),
            defer: std::mem::replace(&mut self.defer, oo.defer),
            precise: std::mem::replace(&mut self.precise, oo.precise),
            hazards: std::mem::replace(&mut self.hazards, oo.hazards),
            dirty: std::mem::replace(&mut self.dirty, oo.dirty),
            dirty_light: std::mem::replace(&mut self.dirty_light, oo.dirty_light),
            dirty_site: std::mem::replace(&mut self.dirty_site, oo.dirty_site),
            marks_open: std::mem::replace(&mut self.marks_open, oo.marks_open),
            cp_open: std::mem::replace(&mut self.cp_open, oo.cp_open),
            segs: std::mem::replace(&mut self.segs, oo.segs),
            cb_slot: std::mem::replace(&mut self.cb_slot, oo.cb_slot),
        };
        let guard = match self.guard.as_mut() {
            Some(g) => std::mem::replace(&mut g.lane, std::mem::take(&mut o.guard)),
            None => std::mem::take(&mut o.guard),
        };
        self.cb_serial += 1;
        let pool = std::mem::replace(&mut self.pool, o.pool);
        let free = std::mem::replace(&mut self.free, o.free);
        let (rb, rs, rhd, rm) = o.ring;
        let ring = (std::mem::replace(&mut self.ring_base, rb), std::mem::replace(&mut self.ring_size, rs), std::mem::replace(&mut self.ring_head, rhd), std::mem::replace(&mut self.ring_marks, rm));
        let (rcp, rpd, rin) = o.ring_copy;
        let ring_copy = (std::mem::replace(&mut self.ring_copied, rcp), std::mem::replace(&mut self.ring_pending, rpd), std::mem::replace(&mut self.rec_in, rin));
        let (sb, ss, shd, sm) = o.st;
        let st = (std::mem::replace(&mut self.st_base, sb), std::mem::replace(&mut self.st_size, ss), std::mem::replace(&mut self.st_head, shd), std::mem::replace(&mut self.st_marks, sm));
        let wmarks = std::mem::replace(&mut self.wmarks, o.wmarks);
        let wbg = std::mem::replace(&mut self.wbg, o.wbg);
        self.lane_other = Some(LaneParts { pool, free, ring, ring_copy, st, wmarks, wbg, open, guard });
        self.lane = l;
        Ok(())
    }

    /// Lane `l`'s next submission waits for `sem` to reach `v` (with what it waited for already).
    fn add_wait(&mut self, l: usize, sem: vk::Semaphore, v: u64) {
        let w = &mut self.waits[l];
        *w = Some(match *w {
            Some((s, x)) if s == sem => (s, x.max(v)),
            _ => (sem, v),
        });
    }

    /// Whether the second lane exists (`set_lane`).
    pub fn lanes_active(&self) -> bool {
        self.lane_other.is_some()
    }

    /// The lane being recorded.
    pub fn cur_lane(&self) -> usize {
        self.lane
    }

    /// The value lane `l`'s next submission signals: what is recorded on it now lands with it.
    pub fn lane_next_value(&self, l: usize) -> u64 {
        if l == 0 {
            self.value + 1
        } else {
            self.l1_value + 1
        }
    }

    /// The current lane's work from here waits for lane `other`'s value `v` (NATIVE-DESIGN.md 7m
    /// step d: a wait of the title's on a label the other lane released, or pages the other lane's
    /// takes copied): the other lane's work submitted first if `v` is still being recorded there,
    /// this lane's work so far submitted without the wait.
    pub fn lane_wait(&mut self, other: usize, v: u64) -> Result<(), String> {
        self.lane_wait_inner(other, v, false)
    }

    /// A precise label wait relies on a device memory dependency even
    /// when the host could already observe the producer's timeline.
    pub fn lane_wait_release(&mut self, other: usize, v: u64) -> Result<(), String> {
        self.lane_wait_inner(other, v, true)
    }

    fn lane_wait_inner(&mut self, other: usize, v: u64, require_memory: bool) -> Result<(), String> {
        if other == self.lane || self.lane_other.is_none() || v == 0 {
            return Ok(());
        }
        let here = self.lane;
        let sem = if other == 0 { self.timeline } else { self.l1_timeline };
        // (Covered already: this lane waits that far, or the GPU has passed it.)
        if self.waited_sub[here] >= v || self.waits[here].is_some_and(|(s, x)| s == sem && x >= v) {
            return Ok(());
        }
        if !require_memory && !ac_reserved() && unsafe { self.gpu.device.get_semaphore_counter_value(sem) }.is_ok_and(|d| d >= v) {
            return Ok(());
        }
        let submitted = if other == 0 { self.value } else { self.l1_value };
        if v > submitted {
            self.switch_lane(other)?;
            self.flush_lane()?;
            self.switch_lane(here)?;
        }
        if self.lane != here {
            return Ok(());
        }
        // (A value the other lane has not submitted even now: the producer recorded nothing there
        // since (a label's write outside the mirror records nothing), so its last submission
        // covers the work before it. A wait for the value itself waited for a submission that
        // might never come while the title waited for the GPU: the device lost in the first boot
        // of the lanes' open form, run -162235.)
        let v = v.min(if other == 0 { self.value } else { self.l1_value });
        if v == 0 || self.waited_sub[here] >= v || self.waits[here].is_some_and(|(s, x)| s == sem && x >= v) {
            return Ok(());
        }
        // (The work this lane recorded before the wait submitted without it, so the other lane's
        // work runs beside it; `DS_NATIVE_LANES_SPLIT=0`: in the same submission as the work after
        // the wait, waiting too.)
        if lanes_split() && self.lane_open() {
            self.flush_lane()?;
            self.stats.lane_splits += 1;
        }
        self.add_wait(here, sem, v);
        self.stats.lane_waits += 1;
        Ok(())
    }

    /// Lane 0's submission of no command buffers that waits for lane 1's last one (`waits`), so
    /// lane 0's value covers both lanes' work.
    fn submit_join(&mut self) -> Result<(), String> {
        if self.lane != 0 {
            return Ok(());
        }
        let Some((s, v)) = self.waits[0].take() else { return Ok(()) };
        if s == self.l1_timeline {
            self.waited_l1 = self.waited_l1.max(v);
            self.waited_sub[0] = self.waited_sub[0].max(v);
        }
        self.value += 1;
        if submit_thread_on() {
            let (queue, sem, value) = (self.gpu.queue, self.timeline, self.value);
            self.sub_send(QOp::Submit { queue, cbs: Vec::new(), waits: vec![(s, v)], sem, value, host: 0, views: 0 })?;
        } else {
            let (ws, wv, ss, sv) = ([s], [v], [self.timeline], [self.value]);
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let mut ts = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
            let si = [vk::SubmitInfo::default().wait_semaphores(&ws).wait_dst_stage_mask(&stages).signal_semaphores(&ss).push_next(&mut ts)];
            let _q = crate::gpu::queue_lock();
            vkr(unsafe { self.gpu.device.queue_submit(self.gpu.queue, &si, vk::Fence::null()) }, "submit (lanes' join)")?;
        }
        self.in_flight.push_back(InFlight { value: self.value, cbs: Vec::new(), wjobs: Vec::new(), slot: None, what: SubWhat::default() });
        for (img, views) in self.retire_pending.drain(..) {
            self.retire_queue.push_back((self.value, img, views));
        }
        for m in self.retire_mem_pending.drain(..) {
            self.retire_mem_queue.push_back((self.value, m));
        }
        for f in self.retire_fn_pending.drain(..) {
            self.retire_fn_queue.push_back((self.value, f));
        }
        self.images.pages.submitted(self.value);
        self.st_marks.submitted(self.st_head, self.value);
        self.ring_marks.submitted(self.ring_head, self.value);
        self.guard_submitted(self.value);
        self.note_rings();
        self.stats.submits += 1;
        Ok(())
    }

    /// The lanes' join (`join_on`): a submission on the join's queue that waits for what both lanes
    /// have submitted and signals its next value; the retirements asked for
    /// since are keyed by that value (both lanes past their last use).
    fn submit_guest_join(&mut self) -> Result<(), String> {
        let l1 = (self.l1_timeline != vk::Semaphore::null()).then_some((self.l1_timeline, self.l1_value));
        let (timeline, value) = (self.timeline, self.value);
        let queue = self.gpu.jqueue.ok_or("no join queue")?;
        let Some(j) = self.join.as_mut() else { return Ok(()) };
        // (Each join waits for both lanes' last values, those an earlier one waited for too: no join
        // signals its value before an earlier one's waits are met.)
        let mut waits: Vec<(vk::Semaphore, u64)> = Vec::with_capacity(2);
        if value > 0 {
            waits.push((timeline, value));
        }
        if let Some(w) = l1.filter(|&(_, v)| v > 0) {
            waits.push(w);
        }
        j.value += 1;
        let (sem, jv) = (j.sem, j.value);
        if submit_thread_on() {
            self.sub_send(QOp::Submit { queue, cbs: Vec::new(), waits, sem, value: jv, host: 0, views: 0 })?;
        } else {
            let ws: Vec<vk::Semaphore> = waits.iter().map(|w| w.0).collect();
            let wv: Vec<u64> = waits.iter().map(|w| w.1).collect();
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
            let (ss, sv) = ([sem], [jv]);
            let mut ts = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
            let mut si0 = vk::SubmitInfo::default().signal_semaphores(&ss);
            if !ws.is_empty() {
                si0 = si0.wait_semaphores(&ws).wait_dst_stage_mask(&stages);
            }
            let si = [si0.push_next(&mut ts)];
            let _q = crate::gpu::queue_lock();
            vkr(unsafe { self.gpu.device.queue_submit(queue, &si, vk::Fence::null()) }, "submit (the lanes' join)")?;
        }
        for (img, views) in self.retire_pending.drain(..) {
            self.retire_queue.push_back((jv, img, views));
        }
        for m in self.retire_mem_pending.drain(..) {
            self.retire_mem_queue.push_back((jv, m));
        }
        for f in self.retire_fn_pending.drain(..) {
            self.retire_fn_queue.push_back((jv, f));
        }
        self.images.pages.submitted(jv);
        self.stats.joins += 1;
        Ok(())
    }

    /// The value the guest's effects and the retirements are keyed by: the lanes' join's
    /// (`join_on`), else lane 0's timeline's.
    fn guest_sem(&self) -> (vk::Semaphore, u64) {
        match &self.join {
            Some(j) => (j.sem, j.value),
            None => (self.timeline, self.value),
        }
    }

    /// Command buffers of completed submissions back to the free list (all
    /// of them, waiting for the last, when `all`).
    /// The counts since the last submission (`SubWhat`), the last's moved here.
    fn sub_what(&mut self, cbs: usize, waits: usize) -> SubWhat {
        let s = &self.stats;
        let now = SubWhat { flip: self.flip_now, cbs: cbs as u32, draws: s.draws, dispatches: s.dispatches, passes: s.passes, uploads: s.uploads, upload_bytes: s.upload_bytes, copies: s.copies, clears: s.clears, barriers: s.full_barriers, zeroed: s.images_zeroed, readback_bytes: s.readback_bytes, binds: s.binds, bind_ns: s.bind_ns, waits: waits as u32, wb_bytes: s.wb_bytes, import_bytes: s.import_bytes, ring_bytes: s.ring_copied_bytes, writes: s.writes, fills: s.fills, gathers: s.wb_gathers, ..SubWhat::default() };
        let a = std::mem::replace(&mut self.sub_at, now);
        // (Lane 0's gathers go into lane 0's submissions only: their numbers since its last one.)
        let gk = if self.lane == 0 {
            let n = self.wbg.as_ref().map_or(0, |g| g.n);
            let r = (self.sub_gn.min(n), n);
            self.sub_gn = n;
            r
        } else {
            (0, 0)
        };
        SubWhat {
            draws: now.draws.saturating_sub(a.draws),
            dispatches: now.dispatches.saturating_sub(a.dispatches),
            passes: now.passes.saturating_sub(a.passes),
            uploads: now.uploads.saturating_sub(a.uploads),
            upload_bytes: now.upload_bytes.saturating_sub(a.upload_bytes),
            copies: now.copies.saturating_sub(a.copies),
            clears: now.clears.saturating_sub(a.clears),
            barriers: now.barriers.saturating_sub(a.barriers),
            zeroed: now.zeroed.saturating_sub(a.zeroed),
            readback_bytes: now.readback_bytes.saturating_sub(a.readback_bytes),
            binds: now.binds.saturating_sub(a.binds),
            bind_ns: now.bind_ns.saturating_sub(a.bind_ns),
            wb_bytes: now.wb_bytes.saturating_sub(a.wb_bytes),
            import_bytes: now.import_bytes.saturating_sub(a.import_bytes),
            ring_bytes: now.ring_bytes.saturating_sub(a.ring_bytes),
            writes: now.writes.saturating_sub(a.writes),
            fills: now.fills.saturating_sub(a.fills),
            gathers: now.gathers.saturating_sub(a.gathers),
            gk,
            progs: std::mem::take(&mut self.sub_progs),
            ..now
        }
    }

    /// A done submission's gathers counted from lane 0's heads (`SubWhat::gk`; the heads keep the
    /// last WB_HEADS gathers'): the touched-page lists' pages, the records, the pages landed.
    fn gather_counts(&self, mut w: SubWhat) -> SubWhat {
        let (a, b) = w.gk;
        if b <= a || b - a > WB_HEADS / 2 {
            return w;
        }
        let g = if self.lane == 0 { self.wbg.as_ref() } else { self.lane_other.as_ref().and_then(|o| o.wbg.as_ref()) };
        let Some(h) = g.map(|g| g.heads.ptr as *const u32) else { return w };
        let rd = |i: u64| unsafe { std::ptr::read_volatile(h.add(i as usize)) };
        let (r0, l0) = if a == 0 { (0, 0) } else { (rd((a - 1) % WB_HEADS), rd(WB_HEADS + (a - 1) % WB_HEADS)) };
        w.records = rd((b - 1) % WB_HEADS).wrapping_sub(r0) as u64;
        w.landed = rd(WB_HEADS + (b - 1) % WB_HEADS).wrapping_sub(l0) as u64;
        w.listed = (a..b).map(|k| rd(2 * WB_HEADS + k % WB_HEADS) as u64).sum();
        w
    }

    /// The program of the dispatch just recorded, for its submission's report (`SubWhat::progs`).
    pub fn note_prog(&mut self, hash: u64) {
        if let Some(p) = self.sub_progs.iter_mut().find(|p| **p == 0) {
            *p = hash;
        }
    }

    /// A timed submission's GPU time (its own, past the one before's end, and its span): the four
    /// heaviest kept until `take_heavy`.
    fn note_heavy(&mut self, own: u64, span: u64, what: SubWhat) {
        // (`DS_NATIVE_SUB_LOG=<draws>/<dispatches>`, diagnosis: every submission with these counts
        // reported, whatever its time: which one of ours a player's heavy one is.)
        static WANT: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
        let want = *WANT.get_or_init(|| std::env::var("DS_NATIVE_SUB_LOG").ok().and_then(|v| v.split_once('/').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))));
        if let Some((a, b)) = want {
            if (what.draws, what.dispatches) == (a, b) {
                self.heavy.push((own + 50_000_000, span, what));
            }
            return;
        }
        if self.heavy.len() < 4 {
            self.heavy.push((own, span, what));
        } else if let Some(m) = self.heavy.iter_mut().min_by_key(|h| h.0).filter(|m| m.0 < own) {
            *m = (own, span, what);
        }
    }

    /// The heaviest timed submissions reclaimed since the last call, heaviest first (the GPU's own
    /// ns, its span's, what it held).
    pub fn take_heavy(&mut self) -> Vec<(u64, u64, SubWhat)> {
        // Called once immediately after the runtime advances flip_now. Put
        // the boundary in the FIFO so pending work counts in its own window.
        if self.flip_now != 0 && self.flip_now % 600 == 0 {
            if let Some(sub) = &mut self.sub {
                let _ = sub.send(QOp::Report(self.flip_now));
            }
        }
        let mut h = std::mem::take(&mut self.heavy);
        h.sort_by(|a, b| b.0.cmp(&a.0));
        h
    }

    fn reclaim(&mut self, all: bool) -> Result<(), String> {
        if all {
            if let Some(last) = self.in_flight.back() {
                let t = Instant::now();
                let sems = [self.timeline];
                let vals = [last.value];
                vkr(unsafe { self.gpu.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 20_000_000_000) }, "wait for the executor's work")?;
                self.stats.wait_ns += t.elapsed().as_nanos() as u64;
                match self.idle_site {
                    Some(l) => note_gpu_wait(t, &format!("all of the executor's work done (its command buffers back), for {}:{}", l.file().rsplit(['/', '\\']).take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("/"), l.line())),
                    None => note_gpu_wait(t, "all of the executor's work done (its command buffers back)"),
                }
            }
            // (The join's last value: both lanes' work.)
            if let Some((s, v)) = self.join.as_ref().map(|j| (j.sem, j.value)).filter(|&(_, v)| v > 0) {
                let t = Instant::now();
                let (sems, vals) = ([s], [v]);
                vkr(unsafe { self.gpu.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 20_000_000_000) }, "wait for the lanes' work")?;
                self.stats.wait_ns += t.elapsed().as_nanos() as u64;
                note_gpu_wait(t, "the lanes' work done");
            }
        }
        let done = vkr(unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) }, "timeline value")?;
        self.note_done(0, done)?;
        // (Retirements keyed by the join's values when the lanes are joined there.)
        let rdone = match self.join.as_ref() {
            Some(j) => vkr(unsafe { self.gpu.device.get_semaphore_counter_value(j.sem) }, "the join's value")?,
            None => done,
        };
        while self.retire_fn_queue.front().is_some_and(|r| r.0 <= rdone) {
            let (_, f) = self.retire_fn_queue.pop_front().unwrap();
            f();
        }
        while self.retire_mem_queue.front().is_some_and(|r| r.0 <= rdone) {
            let (_, (m, b)) = self.retire_mem_queue.pop_front().unwrap();
            unsafe {
                if b != vk::Buffer::null() {
                    self.gpu.device.destroy_buffer(b, None);
                }
                self.gpu.device.free_memory(m, None);
            }
        }
        self.images.pages.passed(rdone);
        while self.retire_queue.front().is_some_and(|r| r.0 <= rdone) {
            let (_, img, views) = self.retire_queue.pop_front().unwrap();
            unsafe {
                for v in views {
                    self.gpu.device.destroy_image_view(v, None);
                }
            }
            self.destroy_image_now(&img);
            if let Some(p) = img.pin {
                self.released_pins.push(p);
            }
        }
        while let Some(f) = self.in_flight.front() {
            if f.value > done {
                break;
            }
            let f = self.in_flight.pop_front().unwrap();
            if let (Some(slot), Some((pool, period))) = (f.slot, self.tq) {
                let mut t = [0u64; 2];
                // (The union of the command buffers' spans: they overlap on the GPU, their sum was
                // more than the time between flips.)
                if unsafe { self.gpu.device.get_query_pool_results(pool, 2 * slot, &mut t, vk::QueryResultFlags::TYPE_64) }.is_ok() && t[1] >= t[0] {
                    if TL_GPU.load(std::sync::atomic::Ordering::Relaxed) {
                        if let Ok(mut v) = TL_SPANS.lock() {
                            if v.len() < 100_000 {
                                v.push((f.value, (t[0] as f64 * period) as u64, (t[1] as f64 * period) as u64, submitted_at(f.value).unwrap_or(0)));
                            }
                        }
                    }
                    let from = t[0].max(self.tq_covered);
                    if t[1] > from {
                        let own = ((t[1] - from) as f64 * period) as u64;
                        self.stats.gpu_busy_ns += own;
                        let what = self.gather_counts(f.what);
                        self.note_heavy(own, ((t[1] - t[0]) as f64 * period) as u64, what);
                    }
                    self.tq_covered = self.tq_covered.max(t[1]);
                    self.stats.gpu_timed += 1;
                }
            }
            for cb in f.cbs {
                vkr(unsafe { self.gpu.device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }, "reset")?;
                self.lane_free(0).push(cb);
            }
            if !f.wjobs.is_empty() {
                if let Some(w) = self.rec.as_ref() {
                    let _ = w.tx.send(RecMsg::Recycle(f.wjobs));
                }
            }
        }
        Ok(())
    }

    /// What is recorded next waits for everything recorded before (a full barrier).
    #[track_caller]
    fn need_full(&mut self) {
        self.precise.pending = None;
        self.hazards.end_clear_batch();
        self.hazards.soft = false;
        if !self.dirty || self.dirty_light {
            if barrier_sites_on() {
                note_barrier_site(std::panic::Location::caller());
            }
            if self.gprof.is_some() {
                self.dirty_site = site_code(std::panic::Location::caller(), false);
            }
        }
        self.dirty = true;
        self.dirty_light = false;
        self.cp_open.clear();
    }

    /// What is recorded next waits for the uploads' copies recorded before (a barrier from the
    /// transfer stage): the snapshots' uploads at a wait's mark, ~270 a flip at the main menu,
    /// each drained the GPU with a full barrier after it. Their ordering after the work before
    /// the wait is the wait's own (`order`).
    #[track_caller]
    fn need_light(&mut self) {
        self.precise.pending = None;
        self.hazards.end_clear_batch();
        self.hazards.soft = false;
        if !self.dirty {
            self.dirty_light = true;
            if self.gprof.is_some() {
                self.dirty_site = site_code(std::panic::Location::caller(), true);
            }
        }
        self.dirty = true;
        self.cp_open.clear();
    }

    /// The barrier `need_light` asks for.
    fn upload_barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::INDIRECT_COMMAND_READ)];
        unsafe { self.rc.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb, &[], &[]) };
    }

    /// A hook's work at this place among the executor's commands (the upscalers' evaluations,
    /// `defer::Hook`): after the open batch, run or stretch and a barrier over all the work before
    /// it, with a barrier over its own after it; the dispatches after it bind their pipelines and
    /// sets again (the hook's work binds its own).
    pub fn hook(&mut self, f: defer::Hook) -> Result<(), String> {
        self.hook_tagged(0, f)
    }

    /// `hook` with `tag` on its GPU profile mark (`GK_HOOK`).
    pub fn hook_tagged(&mut self, tag: u64, f: defer::Hook) -> Result<(), String> {
        let cb = self.cb()?;
        self.full_barrier(cb);
        unsafe { self.rc.cmd_hook(cb, f) };
        self.gmark(cb, GK_HOOK, tag);
        self.full_barrier(cb);
        self.stats.full_barriers += 2;
        self.cbind = None;
        Ok(())
    }

    /// `f` run once the GPU has passed the work recorded so far (an upscaler's context ended
    /// after the last evaluation recorded on it).
    pub fn retire_fn(&mut self, f: Box<dyn FnOnce() + Send>) {
        self.retire_fn_pending.push(f);
    }

    /// Views of images that are not the caller's (alive meanwhile) no longer used: destroyed once
    /// the GPU has passed the work recorded so far, as `retire_image`'s.
    pub fn retire_views(&mut self, views: Vec<vk::ImageView>) {
        if views.is_empty() {
            return;
        }
        let desc = ImageDesc { format: vk::Format::UNDEFINED, width: 0, height: 0, layers: 0, levels: 0, ty3d: false, cube: false };
        let none = NImage { image: vk::Image::null(), desc, aspect: vk::ImageAspectFlags::empty(), storage: false, bytes: 0, mem: vk::DeviceMemory::null(), shared: false, pin: None, slab: None, sparse: None };
        self.retire_pending.push((none, views));
    }

    /// The executor's device (the hooks' work records on it).
    pub fn device(&self) -> &ash::Device {
        &self.gpu.device
    }

    fn full_barrier(&self, cb: vk::CommandBuffer) {
        full_barrier_on(&self.rc, cb);
    }

    /// The lanes' compute family (lane 1's), if the compute-family queue is there.
    fn compute_family(&self) -> Option<u32> {
        self.gpu.cqueue?;
        self.gpu.share_families.iter().copied().find(|&f| f != self.gpu.family)
    }

    /// What recording a batch needs, made once (`gfx::RecCtx`).
    pub(crate) fn rec_ctx(&mut self) -> std::sync::Arc<gfx::RecCtx> {
        if self.rec_ctx.is_none() {
            self.rec_ctx = Some(std::sync::Arc::new(gfx::RecCtx { m5: self.gpu.m5.clone(), device: self.gpu.device.clone(), mirror: self.mirror.buffer, ring: self.ring_gpu(), heap_set: self.gpu.heap_set, ckpt: self.gpu.ckpt.clone(), cond: self.gpu.cond.clone(), marker: self.gpu.marker.clone() }));
        }
        self.rec_ctx.clone().unwrap()
    }

    /// The open batch handed to the recording worker (`rec_worker_on`): the command buffer `cb` ends
    /// here and the batch's own follows it in the submission; the next command begins another
    /// (`cb_in`). Returns the batch back when the worker cannot take it (recorded here then).
    fn hand_batch(&mut self, cb: vk::CommandBuffer, b: gfx::Batch) -> Option<gfx::Batch> {
        // (Deferred: the batch after the executor's list so far, into the submission's one command
        // buffer on the worker; the list goes on.)
        if self.defer {
            self.stats.passes += 1;
            self.defer_batch(b);
            return None;
        }
        if self.rec_failed || self.gprof.is_some() || !rec_worker_on() {
            return Some(b);
        }
        if self.rec.is_none() {
            let ctx = self.rec_ctx();
            match RecWorker::start(ctx, self.gpu.family, self.compute_family()) {
                Ok(w) => self.rec = Some(w),
                Err(e) => {
                    eprintln!("native exec: no recording worker: {e}");
                    self.rec_failed = true;
                    return Some(b);
                }
            }
        }
        if unsafe { self.gpu.device.end_command_buffer(cb) }.is_err() {
            self.rec_failed = true;
            return Some(b);
        }
        self.segs.push(Seg::Cb(cb));
        self.cb = None;
        if b.copies_or_guards() {
            self.stats.full_barriers += 1;
        }
        self.stats.passes += 1;
        let guard = self.guard_pipe();
        match self.rec.as_mut().map(|w| w.send(b, guard)) {
            Some(Ok(id)) => self.segs.push(Seg::Job(id)),
            _ => self.rec_failed = true,
        }
        None
    }

    /// Deferred mode (`defer`): batch `b` to the worker after the executor's list so far, both
    /// recorded into the submission's one command buffer there (`RecMsg::List`, `RecMsg::Batch`).
    pub(crate) fn defer_batch(&mut self, b: gfx::Batch) {
        if b.copies_or_guards() {
            self.stats.full_barriers += 1;
            // (Its guard passes bind the guard's pipeline: the compute binding is gone, as after
            // `record_batch`.)
            self.cbind = None;
        }
        let guard = self.guard_pipe();
        let list = self.rc.take();
        let lane = self.lane;
        if self.rec.as_mut().is_none_or(|w| w.send_deferred(list, Some((b, guard)), lane).is_err()) {
            self.rec_failed = true;
        }
    }

    /// Whether the submission begun now is deferred (the recording worker records it all, on either
    /// lane: not with a GPU profile or no worker), the worker started for it.
    fn defer_ok(&mut self) -> bool {
        if self.gprof.is_some() || self.rec_failed || !rec_worker_on() || !submit_thread_on() {
            return false;
        }
        if self.rec.is_none() {
            let ctx = self.rec_ctx();
            match RecWorker::start(ctx, self.gpu.family, self.compute_family()) {
                Ok(w) => self.rec = Some(w),
                Err(e) => {
                    eprintln!("native exec: no recording worker: {e}");
                    self.rec_failed = true;
                    return false;
                }
            }
        }
        true
    }

    /// The records' ring's regions written since the last submission (`ring_dev`), for its copy.
    ///
    /// The lane's mode for the records written next is latched here (`rec_in`, from
    /// `REC_INPLACE` and the device's place, `ring_copy_step`): written in place, a record is
    /// already in `ring_dev` and no copy is owed, so there is no copy command buffer and no
    /// transfer barrier; the submission's own full barrier (`cb_in`) orders it after the
    /// earlier ones on the queue.
    fn take_ring_copy(&mut self) -> Option<RingCopy> {
        let dst = self.ring_dev.as_ref()?.buffer;
        let mapped = self.ring_dev.as_ref().is_some_and(|b| !b.ptr.is_null());
        let want = mapped && rec_inplace_enabled();
        if self.rec_in {
            // (Write-combined stores are visible to the GPU once the queue submission runs, which
            // may be another thread's: drain this core's write-combining buffers first.)
            #[cfg(target_arch = "x86_64")]
            #[allow(unused_unsafe)]
            unsafe {
                std::arch::x86_64::_mm_sfence()
            }
        }
        let pending = std::mem::take(&mut self.ring_pending);
        let (regions, rec_in, copied) = ring_copy_step(self.rec_in, want, self.ring_copied, self.ring_head, self.ring_base, pending);
        self.rec_in = rec_in;
        self.ring_copied = copied;
        (!regions.is_empty()).then(|| RingCopy::new(self.ring.buffer, dst, regions))
    }

    /// A command buffer continuing the submission after a batch the worker records (`hand_batch`):
    /// no timestamps, no barrier of its own (what is due is `cb_in`'s).
    fn begin_cont(&mut self) -> Result<vk::CommandBuffer, String> {
        let cb = match self.free.pop() {
            Some(c) => c,
            None => vkr(unsafe { self.gpu.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) }, "command buffer")?[0],
        };
        vkr(unsafe { self.gpu.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }, "begin")?;
        self.cb_serial += 1;
        self.cb = Some(cb);
        Ok(cb)
    }

    /// The command buffer being recorded (begun with a full barrier: the
    /// work of earlier submissions comes first).
    fn cb(&mut self) -> Result<vk::CommandBuffer, String> {
        self.cb_in(false)
    }

    /// The timeline semaphore the submitted work signals, the value the last submission signals,
    /// and the device: for a thread that acts once the GPU has passed a value (the native line's
    /// alone mode writes the command processor's effects to guest memory so).
    pub fn timeline_info(&self) -> (ash::Device, vk::Semaphore, u64) {
        let (s, v) = self.guest_sem();
        (self.gpu.device.clone(), s, v)
    }

    /// The semaphore and value `wait_value` and `done` take for the work submitted so far (the
    /// lanes' join's with the join on): the order side keeps them per flip and waits on them
    /// itself, without the lister (`Run`'s frames in flight).
    pub fn timeline_mark(&self) -> (vk::Semaphore, u64) {
        self.guest_sem()
    }

    /// Alone mode's write-backs: guest ranges of the mirror copied, after the work recorded so far,
    /// into the write-back ring, all in one copy between two barriers; their (ring offset, guest
    /// address, bytes), those the mirror does not hold or the ring has no room for left out.
    /// Another thread reads them once the GPU passed the submission's value (`wb_assign`,
    /// `wb_info`) and releases them; a copy waits only for the older ones it overwrites. (One copy
    /// each between two full barriers: ~2,400 full barriers a gameplay flip.)
    pub fn wb_copy_many(&mut self, ranges: &[(u64, u64)]) -> Result<Vec<(u64, u64, u64)>, String> {
        let mut out = Vec::new();
        let mut regions = Vec::new();
        for &(guest, len) in ranges {
            if len == 0 || len > WB_BYTES / 8 || !self.mirror.contains(guest, len) {
                continue;
            }
            if self.wb.is_none() {
                self.wb = Some(self.gpu.buffer(WB_BYTES, true)?);
            }
            let n = len.next_multiple_of(16);
            let lo = if self.wb_head + n > WB_BYTES { 0 } else { self.wb_head };
            if !self.wb_room(lo, n) {
                continue;
            }
            regions.push(vk::BufferCopy { src_offset: guest - self.mirror.base, dst_offset: lo, size: len });
            self.wb_head = lo + n;
            self.wb_inflight.push_back((lo, lo + n, 0));
            out.push((lo, guest, len));
        }
        if !regions.is_empty() {
            self.need_full();
            let cb = self.cb()?;
            let dst = self.wb.as_ref().map(|b| b.buffer).unwrap();
            unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, dst, &regions) };
            self.need_full();
            self.stats.wb_copies += regions.len() as u64;
            self.stats.wb_bytes += regions.iter().map(|r| r.size).sum::<u64>();
        }
        Ok(out)
    }

    /// Ring bytes [lo, lo + n) free for a new write-back: the older copies there released first
    /// (the guest thread writes them to guest memory once the GPU passed them). Copies not handed
    /// over yet (the effect being made, value 0) are never waited for: false then. (A lap waited
    /// for the newest copies, the effect's own, handed over only after it: each lap sat out its
    /// 5 s limit, ~1.26 s a flip in the gate's load and gameplay, run -124307.)
    fn wb_room(&mut self, lo: u64, n: u64) -> bool {
        use std::sync::atomic::Ordering;
        loop {
            let rel = self.wb_released.load(Ordering::Acquire);
            while self.wb_inflight.front().is_some_and(|e| e.2 != 0 && e.2 <= rel) {
                self.wb_inflight.pop_front();
            }
            let Some(&(_, _, v)) = self.wb_inflight.iter().find(|e| e.0 < lo + n && lo < e.1) else { return true };
            if v == 0 {
                return false;
            }
            let t = Instant::now();
            while self.wb_released.load(Ordering::Acquire) < v {
                if t.elapsed() > std::time::Duration::from_secs(5) {
                    self.stats.wb_stuck += 1;
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            self.stats.wb_waits += 1;
            self.stats.wb_wait_ns += t.elapsed().as_nanos() as u64;
            note_gpu_wait(t, "a write-back's gather released");
        }
    }

    /// Exact write-backs: the written-bit map made and zeroed before any work that marks it;
    /// `window` the guest address its first bit word starts at. Sparse where the device reads
    /// unbound pages as zeros (`Gpu::marks_map`: its words bound beside the mirror's pages, ~1/32
    /// of them, and its 7 MiB tail), else dense (~1 GiB of video memory).
    pub fn enable_marks(&mut self, records: u32, window: u64) -> Result<(), String> {
        init_wb_vec4();
        let records = records.max(1024).next_power_of_two();
        WB_RING_N.store(records, std::sync::atomic::Ordering::Relaxed);
        if self.wmarks.is_some() {
            return Ok(());
        }
        let bytes = rdna::kernels::MARK_TOTAL_WORDS as u64 * 4;
        let b = match self.gpu.marks_map(bytes, rdna::kernels::MARK_PAGE_BITS_AT as u64 * 4, window)? {
            Some(m) => {
                let b = Buffer { buffer: m.buffer, memory: vk::DeviceMemory::null(), address: 0, size: bytes, ptr: std::ptr::null_mut() };
                self.mirror.attach_marks(&self.gpu, m)?;
                b
            }
            None => self.gpu.buffer_usage(bytes, false, vk::BufferUsageFlags::INDIRECT_BUFFER)?,
        };
        let cb = self.cb()?;
        // (Sparse: the ranges bound so far, the bind before this submission's work.)
        match self.mirror.marks.as_mut().map(|m| m.take_fills()) {
            Some(fills) => {
                for (o, n) in fills {
                    unsafe { self.rc.cmd_fill_buffer(cb, b.buffer, o, n, 0) };
                }
            }
            None => unsafe { self.rc.cmd_fill_buffer(cb, b.buffer, 0, vk::WHOLE_SIZE, 0) },
        }
        self.need_full();
        // (The touched-page list's header is an indirect dispatch's arguments: [count, 1, 1, 0].)
        let cb = self.cb()?;
        unsafe { self.rc.cmd_fill_buffer(cb, b.buffer, (rdna::kernels::MARK_LIST_AT as u64 + 1) * 4, 8, 1) };
        self.need_full();
        // The gather: its ring, layout, set and pipeline.
        let ring_bytes = (rdna::kernels::WB_GATHER_HEADER_DWORDS as u64 + records as u64 * rdna::kernels::WB_GATHER_RECORD_DWORDS as u64 + rdna::kernels::WB_LANDED_N as u64) * 4;
        let (ring, cached) = self.gpu.buffer_cached(ring_bytes)?;
        WB_RING_CACHED.store(cached, std::sync::atomic::Ordering::Relaxed);
        unsafe { std::ptr::write_bytes(ring.ptr, 0, 4 * rdna::kernels::WB_GATHER_HEADER_DWORDS as usize) };
        let wanted_bytes = rdna::kernels::MARK_SPAN_BYTES / 4096 / 8;
        let wanted = self.gpu.buffer(wanted_bytes, true)?;
        unsafe { std::ptr::write_bytes(wanted.ptr, 0, wanted_bytes as usize) };
        let table_bytes = rdna::kernels::MARK_SPAN_BYTES / WB_TABLE_BLOCK * 8;
        let table = self.gpu.buffer(table_bytes, true)?;
        unsafe { std::ptr::write_bytes(table.ptr, 0, table_bytes as usize) };
        let binds = [
            rdna::translate::Binding { binding: 0, kind: rdna::translate::BindingKind::Marks },
            rdna::translate::Binding { binding: 1, kind: rdna::translate::BindingKind::Debug },
            rdna::translate::Binding { binding: 2, kind: rdna::translate::BindingKind::Gds },
            rdna::translate::Binding { binding: 3, kind: rdna::translate::BindingKind::Watchdog },
        ];
        let (set_layout, layout) = self.gpu.module_layout(&binds)?;
        let (_pool, set) = self.gpu.buffer_set(set_layout, &[(0, vk::DescriptorType::STORAGE_BUFFER, b.buffer, b.size), (1, vk::DescriptorType::STORAGE_BUFFER, ring.buffer, ring.size), (2, vk::DescriptorType::STORAGE_BUFFER, wanted.buffer, wanted.size), (3, vk::DescriptorType::STORAGE_BUFFER, table.buffer, table.size)])?;
        let set_layout_kept = set_layout;
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
        unsafe { self.gpu.instance.get_physical_device_properties2(self.gpu.pdev, &mut props) };
        let ops = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::VOTE | vk::SubgroupFeatureFlags::BALLOT;
        let supported = sg.supported_stages.contains(vk::ShaderStageFlags::COMPUTE) && sg.supported_operations.contains(ops);
        // The pipeline store keys on the selected SPIR-V. Both lanes use this pipeline.
        let gather = rdna::kernels::native_wb_gather_for(sg.subgroup_size, supported);
        let (pipeline, _) = match self.gpu.compute_pipeline(&gather, layout) {
            Err(_) if supported && sg.subgroup_size >= rdna::kernels::GATHER_LOCAL_SIZE => {
                self.gpu.compute_pipeline(&rdna::kernels::native_wb_gather(), layout)?
            }
            result => result?,
        };
        let heads = self.gpu.buffer(WB_HEADS * 12, true)?;
        unsafe { std::ptr::write_bytes(heads.ptr, 0, (WB_HEADS * 12) as usize) };
        // Prepare both before recording. A switch never creates a pipeline or
        // changes the lifetime of one already referenced by a command buffer.
        let vec4_pipeline = rdna::kernels::wb_vec4_for(sg.subgroup_size, supported)
            .and_then(|code| self.gpu.compute_pipeline(&code, layout).ok())
            .map(|(p, _)| p)
            .unwrap_or_else(|| {
                eprintln!("native exec: WB_VEC4 unavailable, using original gather (subgroup {}, compute vote/ballot {supported})", sg.subgroup_size);
                pipeline
            });
        self.wmarks = Some(b);
        self.wbg = Some(WbGather { pipeline, vec4_pipeline, layout, set_layout: set_layout_kept, set, ring, wanted, heads, n: 0, table });
        Ok(())
    }

    /// Lane 1's written-bit map and gather (NATIVE-DESIGN.md 7m step c): a map of its own (~1 GiB,
    /// zeroed by the current lane's work, which lane 1's first submission waits for), its own
    /// records' ring and heads, the gather's pipeline, the host's wanted pages and the imports'
    /// table shared with lane 0's (the same buffers, never freed twice: the executor frees
    /// neither).
    fn make_lane_marks(&mut self) -> Result<(Buffer, WbGather), String> {
        let (pipeline, vec4_pipeline, layout, set_layout, wanted, table) = {
            let g = self.wbg.as_ref().ok_or("no gather")?;
            let cp = |b: &Buffer| Buffer { buffer: b.buffer, memory: b.memory, address: b.address, size: b.size, ptr: b.ptr };
            (g.pipeline, g.vec4_pipeline, g.layout, g.set_layout, cp(&g.wanted), cp(&g.table))
        };
        let bytes = rdna::kernels::MARK_TOTAL_WORDS as u64 * 4;
        let b = self.gpu.buffer_usage(bytes, false, vk::BufferUsageFlags::INDIRECT_BUFFER)?;
        let cb = self.cb()?;
        unsafe { self.rc.cmd_fill_buffer(cb, b.buffer, 0, vk::WHOLE_SIZE, 0) };
        self.need_full();
        let cb = self.cb()?;
        unsafe { self.rc.cmd_fill_buffer(cb, b.buffer, (rdna::kernels::MARK_LIST_AT as u64 + 1) * 4, 8, 1) };
        self.need_full();
        let records = WB_RING_N.load(std::sync::atomic::Ordering::Relaxed).max(1024) as u64;
        let ring_bytes = (rdna::kernels::WB_GATHER_HEADER_DWORDS as u64 + records * rdna::kernels::WB_GATHER_RECORD_DWORDS as u64 + rdna::kernels::WB_LANDED_N as u64) * 4;
        let (ring, cached) = self.gpu.buffer_cached(ring_bytes)?;
        WB_RING_CACHED.store(cached, std::sync::atomic::Ordering::Relaxed);
        unsafe { std::ptr::write_bytes(ring.ptr, 0, 4 * rdna::kernels::WB_GATHER_HEADER_DWORDS as usize) };
        let (_pool, set) = self.gpu.buffer_set(set_layout, &[(0, vk::DescriptorType::STORAGE_BUFFER, b.buffer, b.size), (1, vk::DescriptorType::STORAGE_BUFFER, ring.buffer, ring.size), (2, vk::DescriptorType::STORAGE_BUFFER, wanted.buffer, wanted.size), (3, vk::DescriptorType::STORAGE_BUFFER, table.buffer, table.size)])?;
        let heads = self.gpu.buffer(WB_HEADS * 12, true)?;
        unsafe { std::ptr::write_bytes(heads.ptr, 0, (WB_HEADS * 12) as usize) };
        Ok((b, WbGather { pipeline, vec4_pipeline, layout, set_layout, set, ring, wanted, heads, n: 0, table }))
    }

    /// The gathers of every lane that has a written-bit map, each on its own lane (each lane's
    /// stores marked its own map): (its ring's mapping, its heads' mapping, the gather's number),
    /// for the guest thread's acts (`wb_apply`). The caller's `flush` then ends on lane 0.
    pub fn gather_lanes(&mut self, window: u64) -> Result<Vec<(usize, usize, u64)>, String> {
        self.gather_active(window, false)
    }

    /// The runtime also reports every graphics pipeline before drawing.
    /// Graphics always binds lane zero's map. Compute tracks its own map.
    pub fn note_draw_marks(&mut self, pipe: &GfxPipe) {
        self.marked_since[0] |= pipe.marked;
    }

    pub fn gather_active(&mut self, window: u64, tracks_draws: bool) -> Result<Vec<(usize, usize, u64)>, String> {
        let mut out = Vec::with_capacity(2);
        let here = self.lane;
        // (Lane 1 gathered only when its work marked its map since its last gather.)
        let two = (self.lane_other.as_ref().is_some_and(|o| o.wbg.is_some()) || (self.lane == 1 && self.wbg.is_some())) && self.marked_since[1];
        let lanes: &[usize] = if two { &[1, 0] } else { &[0] };
        // (Each on its own lane, whichever lane the point came on: until 2026-12-09 lane 0's was
        // left out at a point made on lane 1 with lane 1 not marked since its last.)
        for &l in lanes {
            if self.lane_other.is_some() {
                self.switch_lane(l)?;
            }
            if self.lane != l {
                continue;
            }
            // An unmarked shader's range write-backs are independent. Keep
            // the point, even its leading order, for the other guest acts.
            let diagnostic = self.wbc_on || AB_SLOW_GPU.load(std::sync::atomic::Ordering::Relaxed) == 1;
            if skip_gather(tracks_draws, self.marked_since[l], diagnostic) {
                self.order_why(5);
                self.cb()?;
                self.stats.empty_gathers += 1;
                self.stats.wb_header_saved += 32; // list count, two heads and five ring words
                continue;
            }
            let k = self.wb_gather(window)?;
            self.marked_since[l] = false;
            let g = self.wbg.as_ref().ok_or("no gather")?;
            out.push((g.ring.ptr as usize, g.heads.ptr as usize, k));
        }
        if self.lane != here {
            self.switch_lane(here)?;
        }
        Ok(out)
    }

    /// The written-bit map of lane `l` (`lane_other` holds the other lane's).
    fn lane_marks(&self, l: usize) -> Option<&Buffer> {
        if l == self.lane {
            self.wmarks.as_ref()
        } else {
            self.lane_other.as_ref().and_then(|o| o.wmarks.as_ref())
        }
    }

    /// A compute pipeline's descriptor set for the current lane: lane 0's is made with the pipeline;
    /// lane 1's, binding lane 1's written-bit map instead, at its first dispatch there.
    fn lane_set(&self, p: &Pipe) -> Result<lc::Set, String> {
        let Some(at) = p.marks_at.filter(|_| self.lane == 1) else { return Ok(p.set) };
        if let Some(s) = p.set1.get() {
            return Ok(s.1);
        }
        let m = self.wmarks.as_ref().ok_or("lane 1 has no written-bit map")?;
        let mut binds = p.binds.clone();
        binds[at].2 = m.buffer;
        binds[at].3 = m.size;
        let (pool, raw) = self.gpu.buffer_set(p.set_layout, &binds)?;
        let made = (pool, self.compute_sets.identify(raw, &binds));
        let _ = p.set1.set(made);
        Ok(made.1)
    }

    /// Exact write-backs: the gather recorded after the work so far (an indirect dispatch over the
    /// touched-page list), then the list emptied; `window` the guest address of the map's first
    /// byte. The records land in the ring (`WbGather::ring`) once the GPU has run it.
    pub fn wb_gather(&mut self, window: u64) -> Result<u64, String> {
        let (Some(g), Some(m)) = (self.wbg.as_ref(), self.wmarks.as_ref()) else { return Err("no gather".into()) };
        let pipeline = if WB_VEC4.load(std::sync::atomic::Ordering::Relaxed) { g.vec4_pipeline } else { g.pipeline };
        let (layout, set, marks, ring, heads, k) = (g.layout, g.set, m.buffer, g.ring.buffer, g.heads.buffer, g.n);
        let at = self.mirror.address + (window - self.mirror.base);
        let pc = [WB_RING_N.load(std::sync::atomic::Ordering::Relaxed) - 1, at as u32, (at >> 32) as u32, 0];
        let pcb: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
        let list = rdna::kernels::MARK_LIST_AT as u64 * 4;
        self.order_why(5);
        let cb = self.cb()?;
        if AB_SLOW_GPU.load(std::sync::atomic::Ordering::Relaxed) == 1 {
            self.slow_gpu_fill(cb)?;
        }
        if self.wbc_on && self.lane == 0 {
            self.wbc_copy(cb, marks, list, window)?;
        }
        // (The list's count, read like the dispatch reads it, for the heavy report:
        // `gather_counts`.)
        unsafe { self.rc.cmd_copy_buffer(cb, marks, heads, &[vk::BufferCopy { src_offset: list, dst_offset: (2 * WB_HEADS + k % WB_HEADS) * 4, size: 4 }]) };
        let heap = self.gpu.heap_set;
        unsafe {
            let d = &self.rc;
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set, heap], &[]);
            self.cbind = None;
            d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, &pcb);
            d.cmd_dispatch_indirect(cb, marks, list);
        }
        self.gmark(cb, GK_GATHER, 0);
        // Finish both reads of the indirect count before resetting it.
        // Only the gather's shader writes feed the following transfers.
        let src = vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER;
        let edge = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        unsafe {
            self.rc.cmd_pipeline_barrier(cb, src, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[edge], &[], &[]);
            self.rc.cmd_fill_buffer(cb, marks, list, 4, 0);
            // wb_apply consumes the two per-gather heads. The periodic
            // report also reads the landed count from ring word 5.
            let landed = rdna::kernels::MARK_LANDED_AT as u64 * 4;
            // Keep skipped and peak at 4 and 6. The extra copies of the two
            // heads to words 0 and 7 have no consumer in this executor.
            let counts = rdna::kernels::MARK_COUNTS_AT as u64 * 4;
            self.rc.cmd_copy_buffer(cb, marks, heads, &[vk::BufferCopy { src_offset: counts + 4, dst_offset: (k % WB_HEADS) * 4, size: 4 }, vk::BufferCopy { src_offset: landed, dst_offset: (WB_HEADS + k % WB_HEADS) * 4, size: 4 }]);
            self.rc.cmd_copy_buffer(cb, marks, ring, &[vk::BufferCopy { src_offset: landed, dst_offset: 5 * 4, size: 4 }, vk::BufferCopy { src_offset: counts, dst_offset: 4 * 4, size: 4 }, vk::BufferCopy { src_offset: counts + 8, dst_offset: 6 * 4, size: 4 }]);
        }
        self.need_full();
        if let Some(g) = self.wbg.as_mut() {
            g.n += 1;
        }
        self.stats.wb_gathers += 1;
        self.stats.wb_header_saved += 8;
        Ok(k)
    }

    /// `AB_SLOW_GPU`: the scratch buffer filled between two full barriers, so the work after it
    /// waits for the fill.
    fn slow_gpu_fill(&mut self, cb: vk::CommandBuffer) -> Result<(), String> {
        static MIB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let mib = *MIB.get_or_init(|| std::env::var("DS_NATIVE_SLOW_GPU_MIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16));
        if self.slow_fill.is_none() {
            self.slow_fill = Some(self.gpu.buffer(mib.max(1) << 20, false)?);
        }
        let (b, n) = self.slow_fill.as_ref().map(|b| (b.buffer, b.size)).ok_or("no scratch")?;
        self.full_barrier(cb);
        unsafe { self.rc.cmd_fill_buffer(cb, b, 0, n, 0) };
        self.full_barrier(cb);
        self.stats.slow_fills += 1;
        Ok(())
    }

    /// A `Releaser` for the runtime's held pages: on this executor's queue and family, its mirror
    /// and lane 0's written-bit map, plus the reserved compute map for AC.
    pub fn releaser(&self) -> Result<Releaser, String> {
        let marks = self.lane_marks(0).map(|m| m.buffer).ok_or("no written-bit map")?;
        let bridge = ac::HoldBridge::new(self)?;
        let d = &self.gpu.device;
        let pool = vkr(unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }, "the releases' command pool")?;
        let cbs = vkr(unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(4)) }, "the releases' command buffers")?;
        let mut slots = Vec::new();
        for cb in cbs {
            let f = vkr(unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }, "a release's fence")?;
            slots.push((cb, f, false));
        }
        Ok(Releaser { bridge, device: d.clone(), queue: self.gpu.queue, _pool: pool, slots, next: 0, mirror: self.mirror.buffer, mirror_base: self.mirror.base, marks, runs: 0, wait_max_ns: 0 })
    }

    /// `DS_NATIVE_GPU_PRIVATE`: words [first, first + n) of the written-bit map's held region (C5,
    /// `MARK_HELD_AT`: a bit a page of the span) set to `value` after the work before it, the work
    /// after it ordered after the fill. Each reserved lane updates its own map.
    pub fn held_fill(&mut self, first: u32, n: u32, value: u32) -> Result<(), String> {
        self.held_fill_here(self.lane, first, n, value)?;
        if let Some(j) = self.join.as_ref().filter(|j| j.ac_ready) {
            let here = self.lane;
            // With routing off (including a GPU profile), all work is on
            // graphics. The transition orders both maps before reuse.
            if !j.ac_routing || self.gprof.is_some() {
                return self.held_fill_here(1 - here, first, n, value);
            }
            self.switch_lane(1 - here)?;
            let r = self.held_fill_here(1 - here, first, n, value);
            self.switch_lane(here)?;
            r?;
        }
        Ok(())
    }

    fn held_fill_here(&mut self, lane: usize, first: u32, n: u32, value: u32) -> Result<(), String> {
        let Some(m) = self.lane_marks(lane).map(|m| m.buffer) else { return Err("no written-bit map".into()) };
        if n == 0 || first + n > rdna::kernels::MARK_HELD_WORDS {
            return Ok(());
        }
        self.need_full();
        let cb = self.cb()?;
        unsafe { self.rc.cmd_fill_buffer(cb, m, (rdna::kernels::MARK_HELD_AT as u64 + first as u64) * 4, n as u64 * 4, value) };
        self.need_full();
        Ok(())
    }

    /// The gathers' census (`wb_owners_on`): the touched-page list at `list` in `marks` (its header
    /// and first `WBC_PAGES` pages) copied into the next free slot, where the gather recorded next
    /// reads it (after the same barrier). With every slot in flight the gather is left out.
    fn wbc_copy(&mut self, cb: vk::CommandBuffer, marks: vk::Buffer, list: u64, window: u64) -> Result<(), String> {
        if self.wbc.is_none() {
            let buf = self.gpu.buffer(WBC_SLOTS * (4 + WBC_PAGES) * 4, true)?;
            self.wbc = Some(WbCensus { buf, next: 0, pending: VecDeque::new() });
        }
        let v = self.guest_sem().1 + 1;
        let tag = self.wbc_tag;
        let w = self.wbc.as_mut().unwrap();
        if w.pending.len() as u64 >= WBC_SLOTS {
            return Ok(());
        }
        let slot = w.next % WBC_SLOTS;
        w.next += 1;
        let size = (4 + WBC_PAGES) * 4;
        unsafe { self.rc.cmd_copy_buffer(cb, marks, w.buf.buffer, &[vk::BufferCopy { src_offset: list, dst_offset: slot * size, size }]) };
        w.pending.push_back((slot, v, window, tag));
        Ok(())
    }

    /// The census's gathers whose copies the GPU has done, oldest first: `f(window, the list's
    /// count, its first pages as indices from the window, its tag)`.
    pub fn wbc_drain(&mut self, f: &mut dyn FnMut(u64, u32, &[u32], u64)) {
        let done = unsafe { self.gpu.device.get_semaphore_counter_value(self.guest_sem().0) }.unwrap_or(0);
        let Some(w) = self.wbc.as_mut() else { return };
        while w.pending.front().is_some_and(|p| p.1 <= done) {
            let (slot, _, window, tag) = w.pending.pop_front().unwrap();
            let size = (4 + WBC_PAGES) as usize;
            let words = unsafe { std::slice::from_raw_parts((w.buf.ptr as *const u32).add(slot as usize * size), size) };
            let count = words[0];
            let n = (count as usize).min(WBC_PAGES as usize);
            f(window, count, &words[4..4 + n], tag);
        }
    }

    /// Exact write-backs (diagnosis): word `i` of the written-bit map, after the work recorded so
    /// far (waits for it).
    pub fn marks_word(&mut self, i: u32) -> Result<u32, String> {
        let Some(m) = self.wmarks.as_ref().map(|b| b.buffer) else { return Err("no written-bit map".into()) };
        let at = self.staging_alloc(4)?;
        self.need_full();
        let cb = self.cb()?;
        unsafe { self.rc.cmd_copy_buffer(cb, m, self.staging.buffer, &[vk::BufferCopy { src_offset: 4 * i as u64, dst_offset: at, size: 4 }]) };
        self.need_full();
        self.wait_idle()?;
        let mut b = [0u8; 4];
        unsafe { std::ptr::copy_nonoverlapping(self.staging.ptr.add(at as usize), b.as_mut_ptr(), 4) };
        Ok(u32::from_le_bytes(b))
    }

    /// The write-backs copied since the last call belong to the submission signalling `v`.
    pub fn wb_assign(&mut self, v: u64) {
        for e in self.wb_inflight.iter_mut().filter(|e| e.2 == 0) {
            e.2 = v;
        }
    }

    /// The write-back ring's mapped address (0: none yet) and the value its reader released.
    pub fn wb_info(&self) -> (usize, std::sync::Arc<std::sync::atomic::AtomicU64>) {
        (self.wb.as_ref().map_or(0, |b| b.ptr as usize), self.wb_released.clone())
    }

    /// Records the open batch of draws (`batch`): its copies and guard passes, its rendering
    /// instance and its draws.
    fn end_pass(&mut self, cb: vk::CommandBuffer) {
        if let Some(b) = self.batch.take() {
            if let Some(b) = self.hand_batch(cb, b) {
                self.record_batch(cb, b);
            }
        }
        // (A batch, a run and a stretch are never open together; should one follow a batch the
        // worker took, a command buffer is begun for it.)
        if let Some(r) = self.crun.take() {
            let cb = match self.cb {
                Some(c) => c,
                None => match self.begin_cont() {
                    Ok(c) => c,
                    Err(_) => return,
                },
            };
            self.record_run(cb, r);
        }
        if let Some(st) = self.istretch.take() {
            let cb = match self.cb {
                Some(c) => c,
                None => match self.begin_cont() {
                    Ok(c) => c,
                    Err(_) => return,
                },
            };
            self.record_stretch(cb, st);
        }
    }

    /// Records a stretch of indirect dispatches (`IStretch`): their records' copies, their guard
    /// passes, one barrier, then the dispatches in order.
    fn record_stretch(&mut self, cb: vk::CommandBuffer, st: IStretch) {
        if !st.copies.is_empty() {
            unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, self.ring_gpu(), &st.copies) };
            self.gmark(cb, GK_COPY, 0);
        }
        self.record_stretch_guards(cb, &st.guards);
        self.gmark(cb, GK_GUARD, 0);
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ | vk::AccessFlags::UNIFORM_READ)];
        unsafe { self.rc.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]) };
        self.cbind = None;
        for it in &st.items {
            unsafe {
                self.bind_compute(cb, it.pipeline, it.layout, it.set);
                let d = &self.rc;
                d.cmd_push_constants(cb, it.layout, vk::ShaderStageFlags::ALL, 0, &it.push.to_le_bytes());
                if it.label != 0 {
                    d.cmd_label(cb, it.label);
                }
                d.cmd_dispatch_indirect(cb, it.buf, it.off);
                if it.label != 0 {
                    d.cmd_label_end(cb);
                }
            }
            if let Some(mk) = it.marker {
                unsafe { self.rc.cmd_set_checkpoint(cb, mk) };
            }
            if it.hash != 0 {
                self.gmark(cb, GK_DISPATCH, it.hash);
            }
        }
        self.stats.stretches += 1;
    }

    /// An indirect dispatch joined into the open stretch, or a new stretch begun (`IStretch`): its
    /// record into the ring, its guard pass's job, its records' copies.
    fn dispatch_stretch(&mut self, pipe: &Pipe, rec: &[u32], a: u64, label: Option<u64>) -> Result<(), String> {
        if !self.mirror.contains(a, 12) {
            return Err(format!("indirect arguments at {a:#x} outside the mirror"));
        }
        // (The ring and the guard's scratch first: either may record the open stretch and wait.)
        let at = self.ring_alloc(4 * rec.len() as u64)?;
        unsafe { std::ptr::copy_nonoverlapping(rec.as_ptr() as *const u8, self.rec_ptr().add(at as usize), 4 * rec.len()) };
        self.mirror.claim(&self.gpu, a, 12)?;
        self.bind_ahead()?;
        let (buf, off, job) = self.guard_alloc(a, 1, 12, 3, 1 << 24, guard::GUARD_DISPATCH, false)?;
        let mut copies: Vec<vk::BufferCopy> = Vec::new();
        let mut reads: Vec<(u64, u64)> = vec![(a, 12)];
        for &(d, x, n) in &self.rec_loads[0] {
            if n > 0 && x & 3 == 0 && self.mirror.contains(x, 4 * n as u64) {
                copies.push(vk::BufferCopy { src_offset: x - self.mirror.base, dst_offset: at + 4 * d as u64, size: 4 * n as u64 });
                reads.push((x, 4 * n as u64));
            }
        }
        self.rec_loads[0].clear();
        // (What an earlier dispatch of the stretch writes, its arguments or its records' words: a
        // new stretch after a full barrier, so its guard and copies see them.)
        let hazard = self.istretch.as_ref().is_some_and(|st| guard::previous_writer(&reads, &st.writes));
        if hazard {
            self.stats.stretch_breaks += 1;
            self.need_full();
        }
        let join = !hazard && self.cb.is_some() && !self.dirty && self.batch.is_none() && self.crun.is_none() && self.istretch.as_ref().is_some_and(|st| st.items.len() < STRETCH_MAX);
        if !join {
            self.cb_for(false, true)?;
            self.istretch = Some(IStretch { copies: Vec::new(), guards: Vec::new(), items: Vec::new(), writes: Vec::new() });
        }
        self.stats.ring_loads += copies.iter().map(|c| c.size / 4).sum::<u64>();
        let off32 = (at / 4) as u32;
        let push = if pipe.batched { rdna::translate::BATCH_SINGLE | off32 } else { off32 };
        let writes = std::mem::take(&mut self.disp_writes);
        let set = self.lane_set(pipe)?;
        let st = self.istretch.as_mut().ok_or("no stretch")?;
        st.copies.extend(copies);
        st.guards.push(job);
        st.items.push(IItem { pipeline: pipe.pipeline, layout: pipe.layout, set, push, buf, off, marker: None, hash: 0, label: label.unwrap_or(0) });
        st.writes.extend(writes);
        self.stats.indirect += 1;
        self.stats.dispatches += 1;
        self.stats.stretch_dispatches += 1;
        Ok(())
    }

    /// Records a run of dispatches (`CsRun`): its records' copies and a barrier, then one dispatch
    /// of all its workgroups reading the table.
    fn record_run(&mut self, cb: vk::CommandBuffer, r: CsRun) {
        // (Its records' copies after the work before it (a run may follow one whose dispatches
        // write their words), then a barrier before its dispatch.)
        if !r.copies.is_empty() {
            self.full_barrier(cb);
            unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, self.ring_gpu(), &r.copies) };
            self.full_barrier(cb);
            self.stats.full_barriers += 2;
        }
        self.bind_compute(cb, r.pipeline, r.layout, r.set);
        let d = &self.rc;
        unsafe {
            d.cmd_push_constants(cb, r.layout, vk::ShaderStageFlags::ALL, 0, &((r.table / 4) as u32).to_le_bytes());
            if r.label != 0 {
                d.cmd_label(cb, r.label);
            }
            d.cmd_dispatch(cb, r.groups, 1, 1);
            if r.label != 0 {
                d.cmd_label_end(cb);
            }
        }
        self.last_groups = r.groups;
        self.stats.runs += 1;
        if let Some(mk) = r.marker {
            unsafe { self.rc.cmd_set_checkpoint(cb, mk) };
        }
        if r.hash != 0 {
            self.gmark(cb, GK_DISPATCH, r.hash);
        }
    }

    /// A direct dispatch of one row of a batched program (`Pipe::batched`) joined into the open run,
    /// or a new run begun: its record into the ring, its table entries, its records' copies.
    fn dispatch_run(&mut self, pipe: &Pipe, rec: &[u32], gx: u32, label: Option<u64>) -> Result<(), String> {
        let at = self.ring_alloc(4 * rec.len() as u64)?;
        unsafe { std::ptr::copy_nonoverlapping(rec.as_ptr() as *const u8, self.rec_ptr().add(at as usize), 4 * rec.len()) };
        let mut copies: Vec<vk::BufferCopy> = Vec::new();
        let mut sources: Vec<(u64, u64)> = Vec::new();
        for &(d, a, n) in &self.rec_loads[0] {
            if n > 0 && a & 3 == 0 && self.mirror.contains(a, 4 * n as u64) {
                copies.push(vk::BufferCopy { src_offset: a - self.mirror.base, dst_offset: at + 4 * d as u64, size: 4 * n as u64 });
                sources.push((a, 4 * n as u64));
            }
        }
        self.rec_loads[0].clear();
        // (Another program, a barrier due, no command buffer, a full table, or its record's words
        // in a range an earlier dispatch of the run writes (its copy goes before the run's dispatch,
        // where those words are not yet written): the open batch or run recorded, the barrier
        // after it, and a new run.)
        let loads_written = |r: &CsRun| sources.iter().any(|&(a, n)| r.writes.iter().any(|&(b, m)| a < b + m && b < a + n));
        let join = self.cb.is_some() && !self.dirty && self.batch.is_none() && self.crun.as_ref().is_some_and(|r| r.pipeline == pipe.pipeline && r.set == pipe.set && r.groups + gx <= RUN_GROUPS && !loads_written(r));
        if self.crun.is_some() && !sources.is_empty() && self.crun.as_ref().is_some_and(|r| loads_written(r)) {
            self.stats.run_breaks += 1;
        }
        if !join {
            self.cb_for(false, true)?;
            let table = self.ring_alloc(4 * (rdna::translate::BATCH_ENTRY_DWORDS * RUN_GROUPS) as u64)?;
            let set = self.lane_set(pipe)?;
            self.crun = Some(CsRun { pipeline: pipe.pipeline, layout: pipe.layout, set, table, groups: 0, copies: Vec::new(), writes: Vec::new(), marker: None, hash: 0, label: label.unwrap_or(0) });
        }
        let item = (at / 4) as u32;
        let base = self.rec_ptr();
        let r = self.crun.as_mut().unwrap();
        unsafe {
            let t = base.add(r.table as usize) as *mut u32;
            for k in 0..gx {
                let e = t.add((rdna::translate::BATCH_ENTRY_DWORDS * (r.groups + k)) as usize);
                e.write(item);
                e.add(1).write(k);
            }
        }
        r.groups += gx;
        // (Each range once: a run's members bring their first's again, `record::MemberParts`.)
        for x in self.disp_writes.drain(..) {
            if !r.writes.contains(&x) {
                r.writes.push(x);
            }
        }
        self.stats.ring_loads += copies.iter().map(|c| c.size / 4).sum::<u64>();
        r.copies.extend(copies);
        self.stats.dispatches += 1;
        self.stats.run_dispatches += 1;
        Ok(())
    }

    /// `cb`; `keep_pass`: a draw that may continue the open rendering instance (ended all the
    /// same when a barrier is due: none is recorded inside one).
    fn cb_in(&mut self, keep_pass: bool) -> Result<vk::CommandBuffer, String> {
        self.cb_for(keep_pass, false)
    }

    fn cb_for(&mut self, keep_pass: bool, compute: bool) -> Result<vk::CommandBuffer, String> {
        self.hazards.invalidate();
        self.invalidate_uploads();
        if let Some(cb) = self.cb {
            if !keep_pass || self.dirty {
                self.end_pass(cb);
            }
            let cb = match self.cb {
                Some(c) => c,
                None => self.begin_cont()?,
            };
            if self.dirty {
                if self.dirty_light && self.light_uploads {
                    self.upload_barrier(cb);
                    self.stats.light_barriers += 1;
                } else if self.precise_barrier(cb) {
                    // A marker was included in both source stages when present.
                    self.marks_open.clear();
                } else {
                    self.full_barrier(cb);
                    if self.gprof.is_some() {
                        self.gsync(3, self.dirty_site as u64);
                    }
                    self.stats.full_barriers += 1;
                    self.hazards.boundary = true;
                    self.precise.compute_only = true;
                    // (The full barrier makes the buffer markers before it visible.)
                    self.marks_open.clear();
                }
                self.dirty = false;
                self.dirty_light = false;
                self.gmark(cb, GK_BARRIER, 0);
                self.handoff_deferred()?;
            }
            self.precise.compute_only &= compute;
            return Ok(cb);
        }
        self.reclaim(false)?;
        if self.lane == 1 {
            self.reclaim_l1()?;
        }
        // (Deferred: no command buffer here, the commands into the recorder's list.)
        let cb = if self.defer_ok() {
            self.defer = true;
            defer::deferred_cb()
        } else {
            let cb = match self.free.pop() {
                Some(c) => c,
                None => vkr(unsafe { self.gpu.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) }, "command buffer")?[0],
            };
            vkr(unsafe { self.gpu.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }, "begin")?;
            cb
        };
        // (The first command buffer: the zero page zeroed and the LOD statistics started, before
        // the full barrier below.)
        if !self.zero_ready {
            unsafe {
                let d = &self.rc;
                d.cmd_fill_buffer(cb, self.zero.buffer, 0, ZERO_BYTES, 0);
                d.cmd_fill_buffer(cb, self.zero.buffer, ZERO_BYTES, LOD_MIN_BYTES, 15);
                d.cmd_fill_buffer(cb, self.zero.buffer, ZERO_BYTES + LOD_MIN_BYTES, LOD_STATS_BYTES - LOD_MIN_BYTES, 0);
                d.cmd_fill_buffer(cb, self.zero.buffer, ZERO_BYTES + LOD_STATS_BYTES, COUNTS_BYTES, 0);
            }
            self.zero_ready = true;
        }
        if let Some((pool, _)) = self.tq.filter(|_| self.lane == 0) {
            let slot = self.tq_next;
            self.tq_next = (self.tq_next + 1) % TQ_PAIRS;
            unsafe {
                self.rc.cmd_reset_query_pool(cb, pool, 2 * slot, 2);
                self.rc.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 2 * slot);
            }
            self.cb_slot = Some(slot);
        }
        self.cb_serial += 1;
        if let Some(g) = self.gprof.as_mut().filter(|g| !g.reset) {
            unsafe { self.rc.cmd_reset_query_pool(cb, g.pool, 0, GPROF_QUERIES) };
            g.reset = true;
        }
        self.gmark(cb, GK_START, 0);
        if self.gprof.is_some() {
            self.gsync(6, 0);
        }
        self.precise.pending = None;
        self.precise.compute_only = compute;
        // Also publishes the preceding RingCopy when RECCOPY is on. Keep this
        // before any command that reads or patches a record on either lane.
        self.full_barrier(cb);
        self.stats.full_barriers += 1;
        self.hazards.boundary = true;
        self.dirty = false;
        self.dirty_light = false;
        self.marks_open.clear();
        self.cb = Some(cb);
        Ok(cb)
    }

    /// A checkpoint after the dispatch or draw just recorded (`Gpu::ckpt`):
    /// its marker the program's place in a ring of the last 65,536.
    pub fn checkpoint(&mut self, hash: u64, draw: bool) {
        const RING: usize = 65536;
        // (The GPU profile's mark: a dispatch's now, a kept draw's or a run's after it is recorded.)
        if self.gprof.is_some() {
            if let Some(d) = self.batch.as_mut().and_then(|b| b.draws.last_mut()).filter(|_| draw) {
                d.hash = hash;
            } else if let Some(r) = self.crun.as_mut().filter(|_| !draw) {
                r.hash = hash;
            } else if let Some(it) = self.istretch.as_mut().and_then(|st| st.items.last_mut()).filter(|_| !draw) {
                it.hash = hash;
            } else if let Some(cb) = self.cb {
                self.gmark(cb, if draw { GK_DRAW } else { GK_DISPATCH }, hash);
            }
        }
        let (Some(_), Some(cb)) = (&self.gpu.ckpt, self.cb) else { return };
        if crate::gpu::CHECKPOINTS_OFF.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if self.marks.len() < RING {
            self.marks.resize(RING, (0, false, 0));
        }
        self.marks[self.marked as usize % RING] = (hash, draw, self.lane as u8);
        self.marked += 1;
        // (A draw kept in the open batch: its marker recorded after it, `record_batch`; a dispatch in
        // the open run: after the run, `record_run`.)
        if let Some(d) = self.batch.as_mut().and_then(|b| b.draws.last_mut()).filter(|_| draw) {
            d.marker = Some(self.marked);
            return;
        }
        if let Some(r) = self.crun.as_mut().filter(|_| !draw) {
            r.marker = Some(self.marked);
            return;
        }
        if let Some(it) = self.istretch.as_mut().and_then(|st| st.items.last_mut()).filter(|_| !draw) {
            it.marker = Some(self.marked);
            return;
        }
        unsafe { self.rc.cmd_set_checkpoint(cb, self.marked) };
    }

    /// Lane `l`'s value `d` read done, kept in `tl_done`. A value past what the lane submitted is a
    /// lost device's (this driver reads its timelines as the largest value, so waits pass at once):
    /// an error naming the loss, before anything is retired by it. (The report of the work in
    /// flight, 20 s after the loss, showed lane 0 done to that value and only the last submission
    /// in flight, run -155703.)
    fn note_done(&mut self, l: usize, d: u64) -> Result<(), String> {
        let submitted = if l == 0 { self.value } else { self.l1_value };
        if d > submitted {
            return Err(format!("timeline value: ERROR_DEVICE_LOST (lane {l} read as {d}, past the {submitted} submitted)"));
        }
        self.tl_done[l] = self.tl_done[l].max(d);
        Ok(())
    }

    /// The flip of the oldest submission of lane 0 not seen done, else the flip being recorded:
    /// work from that flip on may still read the heap's views (the views' indices made again,
    /// `native_rt::images`).
    pub fn pending_from(&self) -> u64 {
        self.in_flight.iter().find(|f| f.value > self.tl_done[0]).map_or(self.flip_now, |f| f.what.flip)
    }

    /// The submissions not yet seen done, for a lost device's report: the last values seen done
    /// (both lanes') and the oldest 8 in flight with what each held (`SubWhat`). (A loss at an
    /// arrival with no fault reported, a full wait run out after 20 s, told nothing of the work
    /// it waited for, run -135450.)
    pub fn in_flight_report(&self) -> String {
        let v: Vec<String> = self.in_flight.iter().take(8).map(|f| format!("value {}: {}", f.value, f.what)).collect();
        format!(
            "lane 0 done to value {} of {} submitted, lane 1 to {} of {}; {} submissions in flight{}{}",
            self.tl_done[0],
            self.value,
            self.tl_done[1],
            self.l1_value,
            self.in_flight.len(),
            if v.is_empty() { String::new() } else { format!(", the oldest: {}", v.join("; ")) },
            if self.l1_in_flight.is_empty() { String::new() } else { format!("; lane 1's in flight: values {:?}", self.l1_in_flight.iter().take(8).map(|f| f.0).collect::<Vec<_>>()) }
        )
    }

    /// The last checkpoints the queue's work passed, by stage: the dispatch
    /// or draw it had reached.
    pub fn checkpoint_report(&self) -> String {
        let Some(c) = &self.gpu.ckpt else { return "no checkpoints (DS_NATIVE_EXEC_CHECKPOINTS=1 turns them on, where the driver has them)".into() };
        let ring = self.marks.len().max(1) as u64;
        // (With the lanes, the compute queue's too, and each queue's next markers of its lane after
        // the last it passed at its top: where its work stands.)
        let mut queues = vec![(self.gpu.queue, "the graphics queue", 0u8)];
        if let Some(q) = self.gpu.cqueue.filter(|_| self.lane_other.is_some()) {
            queues.push((q, "the compute queue", 1u8));
        }
        let at = |m: u64| -> Option<(u64, bool, u8)> { (m > 0 && m + ring > self.marked && m <= self.marked).then(|| self.marks[((m - 1) % ring) as usize]) };
        let what = |m: u64| -> String {
            match at(m) {
                Some((h, draw, l)) => format!("{} {h:016x} lane {l}", if draw { "draw" } else { "dispatch" }),
                None => "unknown".to_string(),
            }
        };
        let mut parts = Vec::new();
        for (q, name, lane) in queues {
            let n = unsafe { c.get_queue_checkpoint_data_len(q) };
            let mut out = vec![vk::CheckpointDataNV::default(); n];
            unsafe { c.get_queue_checkpoint_data(q, &mut out) };
            let mut top = 0u64;
            let mut v: Vec<String> = out
                .iter()
                .map(|d| {
                    let m = d.p_checkpoint_marker as usize as u64;
                    if d.stage == vk::PipelineStageFlags::TOP_OF_PIPE {
                        top = top.max(m);
                    }
                    format!("{:?}: #{m} of {} ({})", d.stage, self.marked, what(m))
                })
                .collect();
            if top > 0 {
                let next: Vec<String> = (top + 1..=self.marked).filter(|&m| at(m).is_some_and(|x| x.2 == lane)).take(4).map(|m| format!("#{m} {}", what(m))).collect();
                v.push(format!("its lane's next: {}", if next.is_empty() { "none".to_string() } else { next.join(", ") }));
            }
            parts.push(format!("{name}: {}", if v.is_empty() { "no checkpoint data".to_string() } else { v.join("; ") }));
        }
        parts.join(" | ")
    }

    /// Whether a command buffer is being recorded.
    pub fn recording(&self) -> bool {
        self.cb.is_some() || !self.segs.is_empty()
    }

    /// Submits the command buffer being recorded (the mirror's claimed pages
    /// bound first).
    /// Submits the work recorded so far; with lanes, lane 1's first and then lane 0's after it (an
    /// empty submission if lane 0 has none), so that `value` covers everything (`timeline_info`).
    pub fn flush(&mut self) -> Result<(), String> {
        let here = self.lane;
        // (Lanes: lane 1's open work submitted first, then lane 0's.)
        if here == 1 || self.other_open() {
            self.switch_lane(1)?;
            self.flush_lane()?;
            self.switch_lane(0)?;
        }
        if self.join.is_some() {
            // (Lane 0's work submitted without waiting for lane 1's, then the join after both: what
            // is keyed by the join's values holds for both lanes' work, `join_on`.)
            self.flush_lane()?;
            self.submit_guest_join()?;
        } else {
            // (Lane 0's next submission after lane 1's last: lane 0's value covers both, so what is
            // keyed by it (guest points, retirements) holds for lane 1's work too.)
            if self.lane_other.is_some() && self.l1_value > self.waited_l1 {
                self.add_wait(0, self.l1_timeline, self.l1_value);
            }
            self.flush_lane()?;
            self.submit_join()?;
        }
        // (Back on the lane it was called on: an op that flushes midway goes on there.)
        if here == 1 {
            self.switch_lane(1)?;
        }
        Ok(())
    }

    /// Submits the current lane's work recorded so far.
    fn flush_lane(&mut self) -> Result<(), String> {
        // (The window ends: the next claims may send a bind early again, `bind_ahead`.)
        self.bind_win.reset();
        self.precise = Default::default();
        self.hazards.invalidate();
        self.invalidate_uploads();
        if let Some(cb) = self.cb {
            self.end_pass(cb);
            self.gmark(cb, GK_END, 0);
        }
        // (A batch the worker took last: a command buffer after it for the end's timestamp.)
        if self.cb.is_none() && !self.segs.is_empty() {
            self.begin_cont()?;
        }
        let Some(cb) = self.cb.take() else { return Ok(()) };
        if self.gprof.is_some() {
            self.gsync(7, 0);
        }
        let t0 = Instant::now();
        self.dirty = false;
        let slot = self.cb_slot.take();
        if let (Some(s), Some((pool, _))) = (slot, self.tq) {
            unsafe { self.rc.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 2 * s + 1) };
        }
        // (The submission's parts in order: the executor's command buffers and the worker's batches.
        // With the submission thread, a batch is waited for there (`SubCb::Job`) and the executor
        // goes on; without it, here.)
        let hand = submit_thread_on();
        let (mut all, mut own, mut wjobs) = (Vec::new(), Vec::new(), Vec::new());
        // (`ring_dev`: the records written since the last submission copied to video memory
        // first, the commands' copies into their records' slots and their shaders' reads after
        // it. Every record is written before its submission: a run's table is filled as its
        // dispatches join, and `end_pass` above closed the run.)
        if std::mem::take(&mut self.defer) {
            // (Deferred: the list's rest and the ring's copy to the worker, which ends the
            // submission's command buffer as a job after its ring copy's.)
            let pre = self.take_ring_copy();
            if let Some(p) = &pre {
                self.stats.ring_copied_bytes += p.regions.iter().map(|r| r.size).sum::<u64>();
            }
            let list = self.rc.take();
            if self.rec_failed {
                return Err("the recording worker is gone".to_string());
            }
            let w = self.rec.as_mut().ok_or("no recording worker")?;
            let id = w.end(list, pre, self.lane)?;
            if hand {
                all.push(SubCb::Job(id));
            } else {
                all.extend(w.wait(id)?.into_iter().map(SubCb::Cb));
            }
            wjobs.push(id);
        } else {
            vkr(unsafe { self.gpu.device.end_command_buffer(cb) }, "end")?;
            self.segs.push(Seg::Cb(cb));
            for sg in std::mem::take(&mut self.segs) {
                match sg {
                    Seg::Cb(c) => {
                        all.push(SubCb::Cb(c));
                        own.push(c);
                    }
                    Seg::Job(id) => {
                        if hand {
                            all.push(SubCb::Job(id));
                        } else {
                            let v = self.rec.as_mut().ok_or("no recording worker")?.wait(id)?;
                            all.extend(v.into_iter().map(SubCb::Cb));
                        }
                        wjobs.push(id);
                    }
                }
            }
            if let Some(copy) = self.take_ring_copy() {
                let c = self.ring_copy_cb(&copy)?;
                self.stats.ring_copied_bytes += copy.regions.iter().map(|r| r.size).sum::<u64>();
                all.insert(0, SubCb::Cb(c));
                own.push(c);
            }
        }
        // (The sparse written-bit map's pages bound since the last submission zeroed first, this
        // submission waiting for the bind that binds them: lane 0's map, in lane 0's submissions.)
        if self.lane == 0 {
            if let Some(f) = self.mirror.marks.as_mut().map(|m| m.take_fills()).filter(|f| !f.is_empty()) {
                let c = self.marks_fill_cb(&f)?;
                all.insert(0, SubCb::Cb(c));
                own.push(c);
            }
        }
        // (The mirror's pages bound since the last submission filled first too, zero as fresh
        // memory reads, in the submission that takes their bind (below) and waits for it: a slot
        // another page gave back held that page's bytes, read where no take copied a page in,
        // `gpu::mirror_fill`.)
        let mut filled = false;
        if let Some(value) = crate::gpu::mirror_fill() {
            let f = self.mirror.take_zero_fills();
            if !f.is_empty() {
                filled = true;
                let c = self.mirror_fill_cb(&f, value)?;
                all.insert(0, SubCb::Cb(c));
                own.push(c);
            }
        }
        // (The claimed pages' bind, `send_binds`: those claims not sent early, `bind_ahead`.)
        let (_, mirror_batch) = self.send_binds()?;
        let (mut wait_sems, mut wait_vals) = (Vec::with_capacity(2), Vec::with_capacity(2));
        // (Each lane's work after the last bind, whichever lane's submission took it: claims made
        // while the other lane recorded may be what this lane's work reads. With one lane, the
        // submission that took the bind, as before.)
        if self.bind_value > self.bind_waited[self.lane] {
            wait_sems.push(self.bind_timeline);
            wait_vals.push(self.bind_value);
            self.bind_waited[self.lane] = self.bind_value;
        }
        // (Lanes: the other lane's work this lane's waits for, `lane_wait`, `flush`.)
        if let Some((s, v)) = self.waits[self.lane].take() {
            if self.lane == 0 && s == self.l1_timeline {
                self.waited_l1 = self.waited_l1.max(v);
            }
            self.waited_sub[self.lane] = self.waited_sub[self.lane].max(v);
            wait_sems.push(s);
            wait_vals.push(v);
        }
        let lane1 = self.lane == 1;
        let (queue, sem, val) = if lane1 {
            self.l1_value += 1;
            (self.gpu.cqueue.ok_or("no compute queue")?, self.l1_timeline, self.l1_value)
        } else {
            self.value += 1;
            (self.gpu.queue, self.timeline, self.value)
        };
        if submit_thread_on() {
            // (The worker's results to the submission thread before its first batch there.)
            if hand && !wjobs.is_empty() {
                if let Some(rx) = self.rec.as_mut().and_then(|w| w.rx.take()) {
                    self.sub_send(QOp::Results(rx))?;
                }
            }
            let waits: Vec<(vk::Semaphore, u64)> = wait_sems.iter().copied().zip(wait_vals.iter().copied()).collect();
            self.sub_send(QOp::Submit { queue, cbs: all, waits, sem, value: val, host: host_writes::mark(), views: views_ahead::mark() })?;
        } else {
            let all: Vec<vk::CommandBuffer> = all.into_iter().filter_map(|c| if let SubCb::Cb(c) = c { Some(c) } else { None }).collect();
            let vals = [val];
            let sems = [sem];
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_sems.len()];
            let mut ts = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals).wait_semaphore_values(&wait_vals);
            let mut si0 = vk::SubmitInfo::default().command_buffers(&all).signal_semaphores(&sems);
            if !wait_sems.is_empty() {
                si0 = si0.wait_semaphores(&wait_sems).wait_dst_stage_mask(&stages);
            }
            let si = [si0.push_next(&mut ts)];
            wait_host_writes(host_writes::mark());
            views_ahead::wait(views_ahead::mark());
            let _q = crate::gpu::queue_lock();
            vkr(unsafe { self.gpu.device.queue_submit(queue, &si, vk::Fence::null()) }, "submit")?;
        }
        // The sparse bind signal precedes the zero fills. A second lane
        // using these fresh pages needs the fill submission's signal too.
        if filled && self.lanes_active() && ac_reserved() {
            self.add_wait(1 - self.lane, sem, val);
        }
        // Only a submission waiting on the actual mirror/marks bind can
        // hand these blocks to normal completion accounting. An earlier
        // empty join or an image-only bind must leave them detached.
        self.retirement.submitted(mirror_batch, &mut self.retire_mem_pending);
        // (The blocks an early bind emptied: freed with this submission's value where it waited for
        // that bind, as those of a bind at the flush.)
        if !self.early_blocks.is_empty() && self.bind_waited[self.lane] >= self.early_value {
            self.retire_mem_pending.append(&mut self.early_blocks);
        }
        if lane1 {
            // (Its rings' regions marked with its own values; its retirements wait for lane 0's next
            // submission, which waits for this one.)
            self.st_marks.submitted(self.st_head, val);
            self.ring_marks.submitted(self.ring_head, val);
            self.guard_submitted(val);
            self.note_rings();
            // (Lane 1's work untimed: its counts not left to lane 0's next submission.)
            let _ = self.sub_what(0, 0);
            self.l1_in_flight.push_back((val, own, wjobs));
            self.stats.submits += 1;
            self.stats.flush_ns += t0.elapsed().as_nanos() as u64;
            return Ok(());
        }
        let what = self.sub_what(own.len() + wjobs.len(), wait_sems.len());
        self.in_flight.push_back(InFlight { value: self.value, cbs: own, wjobs, slot, what });
        // (With the lanes' join the retirements wait for it instead, `submit_guest_join`; with the
        // lanes and no join, for a submission after all of lane 1's work, `flush`'s.)
        if self.join.is_none() && (self.lane_other.is_none() || (self.waited_l1 >= self.l1_value && !self.other_open())) {
            for (img, views) in self.retire_pending.drain(..) {
                self.retire_queue.push_back((self.value, img, views));
            }
            for m in self.retire_mem_pending.drain(..) {
                self.retire_mem_queue.push_back((self.value, m));
            }
            for f in self.retire_fn_pending.drain(..) {
                self.retire_fn_queue.push_back((self.value, f));
            }
            self.images.pages.submitted(self.value);
        }
        self.st_marks.submitted(self.st_head, self.value);
        self.ring_marks.submitted(self.ring_head, self.value);
        self.guard_submitted(self.value);
        self.note_rings();
        self.stats.submits += 1;
        self.stats.flush_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// The value of lane `l`'s last submission (what was submitted on it is done once its timeline
    /// reaches it).
    pub fn lane_submitted(&self, l: usize) -> u64 {
        if l == 0 {
            self.value
        } else {
            self.l1_value
        }
    }

    /// A timestamp after the commands recorded so far in `cb`, of `kind` and program `hash`, when a
    /// GPU profile is under way (`gprof_begin`).
    pub(crate) fn gmark(&mut self, cb: vk::CommandBuffer, kind: u8, hash: u64) {
        let Some(g) = self.gprof.as_mut() else { return };
        // (Once the queries or the marks run out, no more marks: a segment's marks all or none.)
        if !g.reset || g.used >= GPROF_QUERIES || g.marks.len() >= GPROF_MARKS {
            return;
        }
        if !g.segments || matches!(kind, GK_START | GK_END | GK_BARRIER | GK_GATHER | GK_GUARD | GK_UPLOAD | GK_HOOK) {
            unsafe { self.rc.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, g.pool, g.used) };
            g.stamps.push(g.used);
            g.used += 1;
        } else {
            g.stamps.push(u32::MAX);
        }
        let groups = match kind {
            GK_DISPATCH => std::mem::take(&mut self.last_groups),
            GK_BARRIER => std::mem::take(&mut self.dirty_site),
            _ => 0,
        };
        g.marks.push((kind, hash, groups, self.gq));
    }

    /// A label release (`kind` 0) or wait (1) of the title's queue `gq` at `addr`, placed among the
    /// GPU profile's marks while one is under way: the order across the title's queues that the
    /// marks' times are read with (what of the compute queues' work could run beside the graphics
    /// ring's, NATIVE-DESIGN.md 7m).
    pub fn gsync(&mut self, kind: u8, addr: u64) {
        let gq = self.gq;
        let Some(g) = self.gprof.as_mut() else { return };
        if !g.reset {
            return;
        }
        let records = if kind < 3 { &mut g.syncs } else { &mut g.packets };
        if records.len() < GPROF_QUERIES as usize {
            records.push((g.marks.len() as u32, kind, addr, gq));
        } else if kind >= 3 && records.len() == GPROF_QUERIES as usize {
            records.push((g.marks.len() as u32, 0xff, 0, gq));
        }
    }

    pub fn gprof_packets(&mut self) -> Vec<(u32, u8, u64, u32)> {
        self.gprof.as_mut().map_or(Vec::new(), |g| std::mem::take(&mut g.packets))
    }

    /// The GPU profile's syncs (`gsync`), taken before `gprof_take`.
    pub fn gprof_syncs(&mut self) -> Vec<(u32, u8, u64, u32)> {
        self.gprof.as_mut().map_or(Vec::new(), |g| std::mem::take(&mut g.syncs))
    }

    /// Begins a GPU profile (`DS_NATIVE_EXEC_GPU_PROFILE`): from the next command buffer, a
    /// timestamp after every command.
    pub fn gprof_begin(&mut self) -> Result<(), String> {
        if self.gprof.is_some() {
            return Ok(());
        }
        let period = unsafe { self.gpu.instance.get_physical_device_properties(self.gpu.pdev) }.limits.timestamp_period as f64;
        let pool = vkr(unsafe { self.gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(GPROF_QUERIES), None) }, "the GPU profile's queries")?;
        // (The work so far submitted first: the pool is reset at the next command buffer's start.
        // The profile's work on lane 0, `set_lane`.)
        self.flush()?;
        self.switch_lane(0)?;
        self.gprof = Some(GProf { pool, period, marks: Vec::new(), stamps: Vec::new(), used: 0, segments: gprof_segments(), reset: false, syncs: Vec::new(), packets: Vec::new() });
        Ok(())
    }

    /// Ends the GPU profile: waits for its work, reads its timestamps and gives back each mark with
    /// the time from the timestamp before it: (kind, program hash, groups, ns, the title's queue), in
    /// order, from the second mark (`gprof_segments`: a mark without a timestamp 0).
    pub fn gprof_take(&mut self) -> Result<Vec<(u8, u64, u32, u64, u32)>, String> {
        let Some(g) = self.gprof.take() else { return Ok(Vec::new()) };
        let r = (|| {
            self.wait_idle()?;
            let n = g.used as usize;
            if n < 2 || g.marks.len() < 2 {
                return Ok(Vec::new());
            }
            let mut t = vec![0u64; n];
            vkr(unsafe { self.gpu.device.get_query_pool_results(g.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }, "the GPU profile's timestamps")?;
            let mut last: Option<u64> = None;
            let mut out = Vec::with_capacity(g.marks.len());
            for (i, m) in g.marks.iter().enumerate() {
                let ns = match g.stamps[i] {
                    u32::MAX => 0,
                    s => {
                        let ts = t[s as usize];
                        let d = last.map_or(0, |l| (ts.saturating_sub(l) as f64 * g.period) as u64);
                        last = Some(ts);
                        d
                    }
                };
                if i > 0 {
                    out.push((m.0, m.1, m.2, ns, m.3));
                }
            }
            Ok(out)
        })();
        unsafe { self.gpu.device.destroy_query_pool(g.pool, None) };
        r
    }

    /// Submits what is recorded and waits for all of it.
    #[track_caller]
    pub fn wait_idle(&mut self) -> Result<(), String> {
        self.idle_site = Some(std::panic::Location::caller());
        let r = self.flush().and_then(|()| self.reclaim(true));
        self.idle_site = None;
        r
    }

    /// Sends the claimed pages' binds (`Mirror::take_binds`, the sparse textures' `img_binds`) to the
    /// submission thread as one `QOp::Bind` on the bind queue (`Gpu::bind_queue`): whether a bind
    /// went out, and whether it holds the mirror's or its written-bit map's binds (not only
    /// textures'). `flush_lane` calls it before its submission, which waits for the bind's value
    /// (`bind_waited`); `bind_ahead` calls it earlier in the window.
    /// (The bind signals its own timeline (`bind_timeline`); the work waits for
    /// it on the GPU, the thread does not: a waited bind drained the GPU, ~16 ms each in
    /// gameplay. On the executor's timeline the bind, unordered against the command buffers
    /// before it, could pass a value ahead of one still running: the device lost three times in
    /// ~20 gate runs once the command buffers were handed over every 2 ms, each time by a GPU
    /// write past the mirror at the game's memory remaps, runs -030038, -034925, -041906.)
    /// (Every bind of a texture here binds memory, none unbinds: `images.rs`'s `img_binds` hold
    /// non-null memory only, so none needs `bind_after_work`.)
    fn send_binds(&mut self) -> Result<(bool, bool), String> {
        let tb = Instant::now();
        let mirror_batch;
        let bound = if submit_thread_on() {
            let mut sb = self.mirror.take_binds();
            mirror_batch = sb.is_some();
            if !self.img_binds.0.is_empty() || !self.img_binds.1.is_empty() {
                let s = sb.get_or_insert_with(crate::gpu::SparseBinds::default);
                s.images = std::mem::take(&mut self.img_binds.0);
                s.tails = std::mem::take(&mut self.img_binds.1);
                self.stats.texture_binds += 1;
            }
            match sb {
                Some(sb) => {
                    let (sem, value) = (self.bind_timeline, self.bind_value + 1);
                    // (Pages moved out of a block to empty it, `Mirror::compact_blocks`: unbound
                    // or bound elsewhere only after every lane's work submitted before them, which
                    // may still read them where they were. The bind queue runs no work in order
                    // after the graphics queue's, so these waits are the only order there is.)
                    let mut waits = Vec::new();
                    if std::mem::take(&mut self.bind_after_work) {
                        if self.value > 0 {
                            waits.push((self.timeline, self.value));
                        }
                        if self.l1_value > 0 && self.l1_timeline != vk::Semaphore::null() {
                            waits.push((self.l1_timeline, self.l1_value));
                        }
                        self.stats.binds_after_work += 1;
                    }
                    let retirement = self.retirement.take_credit(mirror_batch);
                    self.sub_send(QOp::Bind { sb, sem, value, waits, retirement })?;
                    true
                }
                None => false,
            }
        } else {
            mirror_batch = self.mirror.bind_signal(&self.gpu, self.bind_timeline, self.bind_value + 1)?;
            mirror_batch
        };
        if bound {
            self.bind_value += 1;
            self.stats.binds += 1;
            self.stats.bind_ns += tb.elapsed().as_nanos() as u64;
        }
        Ok((bound, mirror_batch))
    }

    /// Sends the claims made so far in this submission window as a bind now, on the bind queue,
    /// instead of at the window's end: the bind runs while the rest of the window is recorded, so
    /// the submission's wait for it (`Submitter`'s host wait) finds it passed. At most one a
    /// window (`BindWindow`); the later claims go with `flush_lane`'s bind as before, which
    /// merges neighbouring runs. Called after the claims (`place`, `place_res`, the uploads' and
    /// takes' claims). Every submission still waits for the latest bind value (`bind_waited`), so
    /// a page is bound before any work that reads it; the blocks a bind emptied are freed only at
    /// a submission that waited for it (`early_blocks`); the zero fills stay in the submission
    /// that waits for the bind (`flush_lane`). `DS_NATIVE_BIND_AHEAD=0`: off.
    fn bind_ahead(&mut self) -> Result<(), String> {
        if !bind_ahead_on() {
            return Ok(());
        }
        let pending = self.mirror.pending_binds() > 0 || !self.img_binds.0.is_empty() || !self.img_binds.1.is_empty();
        if !self.bind_win.allow(submit_thread_on(), pending) {
            return Ok(());
        }
        self.bind_win.sent();
        let (bound, mirror_batch) = self.send_binds()?;
        if bound {
            BINDS_AHEAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if bound && mirror_batch {
            // (The blocks emptied so far have their unbinds in this bind.)
            self.early_blocks.append(&mut self.retirement.detached);
            self.early_value = self.bind_value;
        }
        Ok(())
    }

    /// A queue operation handed to the submission thread (started at the first).
    fn sub_send(&mut self, op: QOp) -> Result<(), String> {
        if self.sub.is_none() {
            let lanes = (ac_reserved() && self.join.is_some()).then_some([self.timeline, self.l1_timeline]);
            self.sub = Some(Submitter::start(self.gpu.device.clone(), self.gpu.bind_queue(), self.gpu.queue, lanes)?);
        }
        let s = self.sub.as_mut().unwrap();
        let r = s.send(op);
        self.stats.submit_thread_ns = s.ns.load(std::sync::atomic::Ordering::Relaxed);
        self.stats.submit_job_wait_ns = s.jw.load(std::sync::atomic::Ordering::Relaxed);
        r
    }

    /// The current lane's records' ring back to its start (a lap's end, the lanes' split): what of
    /// the lap is not copied to video memory yet (`ring_dev`: nothing was submitted since) goes
    /// with the next submission's copy.
    fn ring_restart(&mut self) {
        // (Written in place, the lap is in `ring_dev` already: nothing is left to copy.)
        if self.ring_dev.is_some() && !self.rec_in && self.ring_copied < self.ring_head {
            let at = self.ring_base + self.ring_copied;
            self.ring_pending.push(vk::BufferCopy { src_offset: at, dst_offset: at, size: self.ring_head - self.ring_copied });
        }
        self.ring_head = 0;
        self.ring_copied = 0;
    }

    /// The record copy before the first main command buffer (direct recording).
    fn ring_copy_cb(&mut self, copy: &RingCopy) -> Result<vk::CommandBuffer, String> {
        let cb = match self.free.pop() {
            Some(c) => c,
            None => vkr(unsafe { self.gpu.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) }, "command buffer")?[0],
        };
        let d = &self.gpu.device;
        vkr(unsafe { d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }, "begin")?;
        copy.record(d, cb);
        vkr(unsafe { d.end_command_buffer(cb) }, "end")?;
        Ok(cb)
    }

    /// A command buffer zeroing the sparse written-bit map's ranges `fills` (offset, bytes), the
    /// work after it ordered after the fills.
    fn marks_fill_cb(&mut self, fills: &[(u64, u64)]) -> Result<vk::CommandBuffer, String> {
        let m = self.mirror.marks.as_ref().ok_or("no sparse written-bit map")?.buffer;
        let cb = match self.free.pop() {
            Some(c) => c,
            None => vkr(unsafe { self.gpu.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) }, "command buffer")?[0],
        };
        let d = &self.gpu.device;
        vkr(unsafe { d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }, "begin")?;
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::INDIRECT_COMMAND_READ)];
        unsafe {
            for &(o, n) in fills {
                d.cmd_fill_buffer(cb, m, o, n, 0);
            }
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb, &[], &[]);
        }
        vkr(unsafe { d.end_command_buffer(cb) }, "end")?;
        self.stats.marks_zeroed += fills.iter().map(|f| f.1).sum::<u64>();
        Ok(cb)
    }

    /// The mirror's pages just bound filled with `value` (`gpu::mirror_fill`), one barrier after
    /// them for every later use.
    fn mirror_fill_cb(&mut self, fills: &[(u64, u64)], value: u32) -> Result<vk::CommandBuffer, String> {
        let m = self.mirror.buffer;
        let cb = match self.free.pop() {
            Some(c) => c,
            None => vkr(unsafe { self.gpu.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) }, "command buffer")?[0],
        };
        let d = &self.gpu.device;
        vkr(unsafe { d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }, "begin")?;
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        unsafe {
            for &(o, n) in fills {
                d.cmd_fill_buffer(cb, m, o, n, value);
            }
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb, &[], &[]);
        }
        vkr(unsafe { d.end_command_buffer(cb) }, "end")?;
        self.stats.mirror_zeroed += fills.iter().map(|f| f.1).sum::<u64>();
        Ok(cb)
    }

    fn ring_alloc(&mut self, bytes: u64) -> Result<u64, String> {
        let n = bytes.next_multiple_of(256);
        if n > self.ring_size {
            return Err(format!("a record of {bytes} bytes"));
        }
        if self.ring_head + n > self.ring_size {
            // (The lap's last records submitted, then the next lap from the start.)
            self.flush_lane()?;
            self.ring_marks.wrap();
            self.ring_restart();
        }
        let (lo, hi) = (self.ring_head, self.ring_head + n);
        if let Some(v) = self.ring_marks.need(hi) {
            self.wait_ring(v)?;
            self.ring_marks.passed(v);
        }
        self.ring_head = hi;
        Ok(self.ring_base + lo)
    }

    fn staging_alloc(&mut self, bytes: u64) -> Result<u64, String> {
        let n = bytes.next_multiple_of(256);
        if n > self.st_size {
            return Err(format!("{bytes} bytes through the staging ring"));
        }
        if self.st_head + n > self.st_size {
            // (The lap's last uploads submitted, then the next lap from the start.)
            self.flush_lane()?;
            self.st_marks.wrap();
            self.st_head = 0;
        }
        let (lo, hi) = (self.st_head, self.st_head + n);
        if let Some(v) = self.st_marks.need(hi) {
            self.wait_ring(v)?;
            self.st_marks.passed(v);
        }
        self.st_head = hi;
        Ok(self.st_base + lo)
    }

    /// The rings' bytes in flight after a submission (`RingMarks::in_flight`, by the timeline
    /// value last read, so at most what they are), kept as their peaks (`Stats::ring_peaks`).
    fn note_rings(&mut self) {
        let done = self.tl_done[(self.lane == 1) as usize];
        let r = self.ring_marks.in_flight(self.ring_head, self.ring_size, done);
        let s = self.st_marks.in_flight(self.st_head, self.st_size, done);
        let g = self.guard_in_flight(done);
        let p = &mut self.stats.ring_peaks;
        p[0] = p[0].max(r);
        p[1] = p[1].max(s);
        p[2] = p[2].max(g);
    }

    /// Waits for timeline value `v` before a ring's bytes are written again (`RingMarks`).
    pub(crate) fn wait_ring(&mut self, v: u64) -> Result<(), String> {
        // (A lane's ring regions hold its own timeline's values.)
        let tl = if self.lane == 1 { self.l1_timeline } else { self.timeline };
        let l = (self.lane == 1) as usize;
        if self.tl_done[l] >= v {
            return Ok(());
        }
        if let Ok(d) = unsafe { self.gpu.device.get_semaphore_counter_value(tl) } {
            self.note_done(l, d)?;
            if d >= v {
                return Ok(());
            }
        }
        let t = Instant::now();
        let sems = [tl];
        let vals = [v];
        vkr(unsafe { self.gpu.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 20_000_000_000) }, "wait for a ring's bytes")?;
        self.tl_done[l] = self.tl_done[l].max(v);
        self.stats.wait_ns += t.elapsed().as_nanos() as u64;
        self.stats.ring_waits += 1;
        note_gpu_wait(t, "a ring's bytes free (the GPU behind)");
        Ok(())
    }

    #[inline]
    fn invalidate_uploads(&mut self) {
        if !self.frozen.0.is_empty() { self.frozen.0.clear(); }
        if !self.snapshots.0.is_empty() { self.snapshots.0.clear(); }
    }

    #[track_caller]
    pub fn upload_frozen(&mut self, items: Vec<(u64, Vec<u8>)>) -> Result<(), String> {
        self.upload_cached(items, |s| &mut s.frozen)
    }

    #[track_caller]
    pub fn upload_snapshots(&mut self, items: Vec<(u64, std::sync::Arc<[u8]>)>) -> Result<(), String> {
        self.upload_cached(items, |s| &mut s.snapshots)
    }

    #[track_caller]
    fn upload_cached<T: AsRef<[u8]> + 'static>(&mut self, items: Vec<(u64, T)>, batch: fn(&mut Self) -> &mut UploadBatch<T>) -> Result<(), String> {
        let reusable = !self.lanes_active() && UploadBatch::eligible(&items);
        if !reusable {
            self.invalidate_uploads();
            return self.upload_many(&items.iter().map(|(a, b)| (*a, b.as_ref())).collect::<Vec<_>>());
        }
        let (changed, saved) = batch(self).changed(&items);
        self.invalidate_uploads();
        if !changed.is_empty() {
            let src: Vec<_> = changed.iter().map(|&(g, b)| (g, b.as_ptr(), b.len())).collect();
            // SAFETY: the owned input is alive throughout upload_from.
            // Never cache a batch split around a held range.
            if !unsafe { self.upload_from(std::panic::Location::caller(), &src, None)? } {
                return Ok(());
            }
        }
        self.stats.upload_saved += saved;
        batch(self).0 = items;
        Ok(())
    }

    /// Copies guest bytes into the mirror: (guest address, bytes) each.
    #[track_caller]
    pub fn upload_many(&mut self, items: &[(u64, &[u8])]) -> Result<(), String> {
        let site = std::panic::Location::caller();
        let src: Vec<(u64, *const u8, usize)> = items.iter().map(|&(g, b)| (g, b.as_ptr(), b.len())).collect();
        // SAFETY: each source is a slice alive for the call.
        unsafe { self.upload_from(site, &src, None) }.map(|_| ())
    }

    /// Copies guest memory into the mirror in one copy, straight into the staging ring: each
    /// (guest address, bytes) read at the same address of the host's view of guest memory,
    /// `patch` given each piece's staging bytes after their copy (the takes' label overlays).
    /// Page by page into zeroed buffers and then into the ring, the takes' CPU pages were ~30%
    /// of the executor's samples in the arrival frames that uploads led (run -034051).
    ///
    /// # Safety
    /// Each range must be readable host memory at its guest address for the call.
    #[track_caller]
    pub unsafe fn upload_guest(&mut self, runs: &[(u64, u64)], patch: &mut dyn FnMut(u64, &mut [u8])) -> Result<(), String> {
        let site = std::panic::Location::caller();
        let src: Vec<(u64, *const u8, usize)> = runs.iter().map(|&(g, n)| (g, g as *const u8, n as usize)).collect();
        // SAFETY: the caller's.
        unsafe { self.upload_from(site, &src, Some(patch)) }.map(|_| ())
    }

    /// `upload_many`'s and `upload_guest`'s copies: (guest address, source,
    /// bytes) each. False when held ranges were excluded.
    ///
    /// # Safety
    /// Each source must be readable for its bytes for the call.
    unsafe fn upload_from(&mut self, site: &'static std::panic::Location<'static>, items: &[(u64, *const u8, usize)], mut patch: Option<&mut dyn FnMut(u64, &mut [u8])>) -> Result<bool, String> {
        // (Held pages passed over: their newest words are the mirror's, guest memory's stale and
        // no-access.)
        let split: Vec<(u64, *const u8, usize)>;
        let held = HELD_BASE.load(std::sync::atomic::Ordering::Relaxed) != 0 && items.iter().any(|&(g, _, n)| held_any(g, n as u64));
        let items = if held {
            let mut v = Vec::with_capacity(items.len() + 4);
            for &(g, src, n) in items {
                held_pieces(g, n as u64, |a, b| v.push((a, unsafe { src.add((a - g) as usize) }, (b - a) as usize)));
            }
            split = v;
            &split[..]
        } else {
            items
        };
        // (One copy command for them all, pieces next to each other in both the staging ring and
        // the mirror merged: a snapshot's pages, ~6,400 a flip at the main menu, were a command
        // each.)
        let mut regions: Vec<vk::BufferCopy> = Vec::new();
        if !self.marks_open.is_empty() {
            for &(guest, _, len) in items {
                self.after_marks(guest, guest + len as u64);
            }
        }
        for &(guest, src, len) in items {
            if private_hit(guest, len as u64) {
                private_note(site, guest, len as u64);
            }
            let mut k = 0usize;
            while k < len {
                let c = (len - k).min(CHUNK);
                let g = guest + k as u64;
                let n = c as u64;
                self.mirror.claim(&self.gpu, g, n)?;
                // (The copies so far recorded before the ring wraps: its wait submits them.)
                let dst = g - self.mirror.base;
                let head = self.st_base + self.st_head;
                let tail = upload_tail(regions.last(), head, dst, n, self.st_size - self.st_head);
                let at = if tail != 0 {
                    let last = regions.last().unwrap();
                    let end = last.src_offset + last.size;
                    if tail < n {
                        self.staging_alloc(n - tail)?;
                    }
                    self.stats.upload_joins += 1;
                    end
                } else {
                    if self.st_head + n.next_multiple_of(256) > self.st_size && !regions.is_empty() {
                        self.record_uploads(&mut regions)?;
                    }
                    self.staging_alloc(n)?
                };
                // SAFETY: `n` bytes of the staging ring, ours until the copy recorded below has
                // run; the source the caller's.
                let dstp = unsafe { self.staging.ptr.add(at as usize) };
                unsafe { std::ptr::copy_nonoverlapping(src.add(k), dstp, c) };
                if let Some(p) = patch.as_deref_mut() {
                    p(g, unsafe { std::slice::from_raw_parts_mut(dstp, c) });
                }
                match regions.last_mut() {
                    Some(r) if r.src_offset + r.size == at && r.dst_offset + r.size == dst => r.size += n,
                    _ => regions.push(vk::BufferCopy { src_offset: at, dst_offset: dst, size: n }),
                }
                self.stats.uploads += 1;
                self.stats.upload_bytes += n;
                k += c;
            }
        }
        self.record_uploads(&mut regions)?;
        self.bind_ahead()?;
        Ok(!held)
    }

    /// Copies into the mirror from imported guest memory, by the GPU in its order (alone mode's
    /// fast coherence, NATIVE-DESIGN.md 7k): each (imported buffer, offset in it, guest address,
    /// bytes), the mirror's pages claimed first; one light barrier after them, as `upload_many`.
    #[track_caller]
    pub fn copy_imports(&mut self, copies: &[(vk::Buffer, u64, u64, u64)]) -> Result<(), String> {
        let site = std::panic::Location::caller();
        if copies.is_empty() {
            return Ok(());
        }
        // (Held pages passed over, as `upload_from`.)
        let split: Vec<(vk::Buffer, u64, u64, u64)>;
        let copies = if HELD_BASE.load(std::sync::atomic::Ordering::Relaxed) != 0 && copies.iter().any(|&(_, _, g, n)| held_any(g, n)) {
            let mut v = Vec::with_capacity(copies.len() + 4);
            for &(b, so, g, n) in copies {
                held_pieces(g, n, |a, e| v.push((b, so + (a - g), a, e - a)));
            }
            split = v;
            if split.is_empty() {
                return Ok(());
            }
            &split[..]
        } else {
            copies
        };
        for &(_, _, g, n) in copies {
            self.mirror.claim(&self.gpu, g, n)?;
            if private_hit(g, n) {
                private_note(site, g, n);
            }
            self.after_marks(g, g + n);
        }
        self.bind_ahead()?;
        let cb = self.cb()?;
        let mut k = 0;
        let (mut bytes, mut nreg) = (0u64, 0u64);
        while k < copies.len() {
            let src = copies[k].0;
            let mut regions: Vec<vk::BufferCopy> = Vec::new();
            while k < copies.len() && copies[k].0 == src {
                let (_, so, g, n) = copies[k];
                let dst = g - self.mirror.base;
                match regions.last_mut() {
                    Some(r) if r.src_offset + r.size == so && r.dst_offset + r.size == dst => r.size += n,
                    _ => regions.push(vk::BufferCopy { src_offset: so, dst_offset: dst, size: n }),
                }
                self.stats.import_copies += 1;
                self.stats.import_bytes += n;
                bytes += n;
                k += 1;
            }
            nreg += regions.len() as u64;
            unsafe { self.rc.cmd_copy_buffer(cb, src, self.mirror.buffer, &regions) };
        }
        // (The mark's program column: the bytes copied above bit 24, the regions below.)
        self.gmark(cb, GK_UPLOAD, (bytes << 24) | nreg.min(0xff_ffff));
        self.need_light();
        Ok(())
    }

    /// Records the copies of staged uploads into the mirror (`upload_many`).
    fn record_uploads(&mut self, regions: &mut Vec<vk::BufferCopy>) -> Result<(), String> {
        if regions.is_empty() {
            return Ok(());
        }
        let cb = self.cb()?;
        unsafe { self.rc.cmd_copy_buffer(cb, self.staging.buffer, self.mirror.buffer, regions) };
        let bytes: u64 = regions.iter().map(|r| r.size).sum();
        self.gmark(cb, GK_UPLOAD, (bytes << 24) | (regions.len() as u64).min(0xff_ffff) | (1 << 23));
        regions.clear();
        // (The uploads are to disjoint pages: one barrier after them all, a light one: what
        // comes next waits for the copies only, `need_light`.)
        self.need_light();
        Ok(())
    }

    /// Records a dispatch: `rec` (placed, `place`) into the ring, the
    /// program's pipeline, its record's offset pushed.
    /// `rec_loads[k]` recorded for the record at ring offset `at` (bytes):
    /// copies from the mirror, then a barrier before the command reads it.
    fn copy_rec_loads(&mut self, cb: vk::CommandBuffer, k: usize, at: u64) -> bool {
        let loads = std::mem::take(&mut self.rec_loads[k]);
        let regions: Vec<vk::BufferCopy> = loads
            .iter()
            .filter(|&&(_, a, n)| n > 0 && a & 3 == 0 && self.mirror.contains(a, 4 * n as u64))
            .map(|&(d, a, n)| vk::BufferCopy { src_offset: a - self.mirror.base, dst_offset: at + 4 * d as u64, size: 4 * n as u64 })
            .collect();
        if regions.is_empty() {
            return false;
        }
        unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, self.ring_gpu(), &regions) };
        self.stats.ring_loads += regions.iter().map(|r| r.size / 4).sum::<u64>();
        true
    }

    /// Begins conditional rendering on the word at `when` (the CP's
    /// COND_EXEC: the work recorded until `end_when` is discarded when the
    /// mirror holds zero there); false without the extension or the word.
    fn begin_when(&mut self, cb: vk::CommandBuffer) -> Result<bool, String> {
        let Some(a) = self.when else { return Ok(false) };
        if self.gpu.cond.is_none() || a & 3 != 0 || !self.mirror.contains(a, 4) {
            return Ok(false);
        }
        unsafe { self.rc.cmd_begin_cond(cb, self.mirror.buffer, a - self.mirror.base) };
        self.stats.conditional += 1;
        Ok(true)
    }

    fn end_when(&self, cb: vk::CommandBuffer, begun: bool) {
        if begun {
            unsafe { self.rc.cmd_end_cond(cb) };
        }
    }

    /// The next dispatch is program `hash`'s: recorded inside a label range named by it when
    /// `crate::gpu::labels` asks for it (a stretch's dispatch alone, a run's one dispatch by the
    /// program of its first).
    pub fn label_next(&mut self, hash: u64) {
        self.label_next = crate::gpu::label_wanted(hash).then_some(hash);
    }

    pub fn dispatch(&mut self, pipe: &Pipe, rec: &[u32], groups: Groups) -> Result<(), String> {
        // A dispatch without placed bindings can join an open run without cb_in.
        self.hazards.invalidate();
        self.dispatch_inner(pipe, rec, groups)
    }

    fn dispatch_inner(&mut self, pipe: &Pipe, rec: &[u32], groups: Groups) -> Result<(), String> {
        let label = self.label_next.take();
        if pipe.marked {
            self.marked_since[self.lane] = true;
        }
        if let Groups::Direct(g) = groups {
            if g.contains(&0) {
                return Ok(());
            }
            if pipe.batched && g[1] == 1 && g[2] == 1 && g[0] <= RUN_SMALL && self.when.is_none() && !self.serial && !self.serial_dispatches {
                return self.dispatch_run(pipe, rec, g[0], label);
            }
        }
        if let Groups::Indirect(a) = groups {
            if stretch_on() && self.when.is_none() && !self.serial && !self.serial_dispatches {
                return self.dispatch_stretch(pipe, rec, a, label);
            }
        }
        let at = self.ring_alloc(4 * rec.len() as u64)?;
        unsafe { std::ptr::copy_nonoverlapping(rec.as_ptr() as *const u8, self.rec_ptr().add(at as usize), 4 * rec.len()) };
        if let Groups::Indirect(a) = groups {
            if !self.mirror.contains(a, 12) {
                return Err(format!("indirect arguments at {a:#x} outside the mirror"));
            }
            self.mirror.claim(&self.gpu, a, 12)?;
        }
        if let Some(a) = self.when {
            if self.mirror.contains(a & !3, 4) {
                self.mirror.claim(&self.gpu, a & !3, 4)?;
            }
        }
        self.bind_ahead()?;
        // (An indirect dispatch's group count through the guard pass: past 2^24 groups it
        // is not the console's work, and such a dispatch ran the executor's GPU for minutes.)
        let guarded = match groups {
            Groups::Indirect(a) => Some(self.guard_args(a, 1, 12, 3, 1 << 24, GUARD_DISPATCH)?),
            Groups::Direct(_) => None,
        };
        let cb = self.cb_for(false, self.when.is_none())?;
        if self.copy_rec_loads(cb, 0, at) {
            self.full_barrier(cb);
        }
        let begun = self.begin_when(cb)?;
        if let Some(h) = label {
            unsafe { self.rc.cmd_label(cb, h) };
        }
        let pset = self.lane_set(pipe)?;
        self.bind_compute(cb, pipe.pipeline, pipe.layout, pset);
        let d = &self.rc;
        let off = (at / 4) as u32;
        unsafe {
            // (A batched program's dispatch of its own: its record's offset flagged as one.)
            let pcw = if pipe.batched { rdna::translate::BATCH_SINGLE | off } else { off };
            d.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::ALL, 0, &pcw.to_le_bytes());
            match groups {
                Groups::Direct(g) => {
                    d.cmd_dispatch(cb, g[0], g[1], g[2]);
                    self.last_groups = g[0].saturating_mul(g[1]).saturating_mul(g[2]);
                }
                Groups::Indirect(a) => {
                    let (buf, off) = guarded.unwrap_or((self.mirror.buffer, a - self.mirror.base));
                    d.cmd_dispatch_indirect(cb, buf, off);
                    self.stats.indirect += 1;
                }
            }
            if label.is_some() {
                d.cmd_label_end(cb);
            }
        }
        self.end_when(cb, begun);
        // (Dispatches overlap as on the console unless the title orders them: `order`.)
        if self.serial || self.serial_dispatches {
            self.need_full();
        }
        self.stats.dispatches += 1;
        Ok(())
    }

    /// GetLodStats with statistics measured by the native modules (`Spec::lod_stats`): after the
    /// work recorded so far, the statistics copied into readback slot `slot` and, with `reset`,
    /// started again (no bank sampled). The slot's words are read (`lod_stats_words`) once the
    /// GPU has passed this work.
    pub fn lod_stats_copy(&mut self, slot: u64, reset: bool) -> Result<(), String> {
        self.need_full();
        let cb = self.cb()?;
        let (zero, rb) = (self.zero.buffer, self.lod_rb.buffer);
        unsafe {
            let d = &self.rc;
            d.cmd_copy_buffer(cb, zero, rb, &[vk::BufferCopy { src_offset: ZERO_BYTES, dst_offset: (slot % LOD_SLOTS) * LOD_STATS_BYTES, size: LOD_STATS_BYTES }]);
            if reset {
                // (The fills after the copy has read the counters.)
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[]);
                d.cmd_fill_buffer(cb, zero, ZERO_BYTES, LOD_MIN_BYTES, 15);
                d.cmd_fill_buffer(cb, zero, ZERO_BYTES + LOD_MIN_BYTES, LOD_STATS_BYTES - LOD_MIN_BYTES, 0);
            }
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb, &[], &[]);
        }
        self.need_full();
        self.stats.copies += 1;
        Ok(())
    }

    /// The execution counts so far (`Spec::exec_counts`, diagnosis): copied after the work recorded
    /// so far into a host buffer, waited for (all of the executor's work), read, and with `reset`
    /// started again. Two dwords a slot: the subgroups' executions of the instruction at 4 * slot
    /// and their lanes.
    pub fn counts_take(&mut self, reset: bool) -> Result<Vec<u32>, String> {
        let rb = self.gpu.buffer(COUNTS_BYTES, true)?;
        let r = (|| {
            self.need_full();
            let cb = self.cb()?;
            unsafe {
                let d = &self.rc;
                d.cmd_copy_buffer(cb, self.zero.buffer, rb.buffer, &[vk::BufferCopy { src_offset: ZERO_BYTES + LOD_STATS_BYTES, dst_offset: 0, size: COUNTS_BYTES }]);
                if reset {
                    d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[]);
                    d.cmd_fill_buffer(cb, self.zero.buffer, ZERO_BYTES + LOD_STATS_BYTES, COUNTS_BYTES, 0);
                }
                let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb, &[], &[]);
            }
            self.need_full();
            self.wait_idle()?;
            let n = (COUNTS_BYTES / 4) as usize;
            Ok(unsafe { std::slice::from_raw_parts(rb.ptr as *const u32, n) }.to_vec())
        })();
        self.gpu.free_buffer(rb);
        r
    }

    /// The host address of readback slot `slot`'s words (`lod_stats_copy`; `LOD_STATS_BYTES` of
    /// them), for the thread that reads them once the GPU passed the copy.
    pub fn lod_stats_slot(&self, slot: u64) -> usize {
        self.lod_rb.ptr as usize + ((slot % LOD_SLOTS) * LOD_STATS_BYTES) as usize
    }

    /// The work recorded so far comes before what is recorded next (a full
    /// memory barrier before the next command): the title's partial flushes,
    /// cache operations, label writes and passed waits.
    pub fn order(&mut self) {
        self.need_full();
    }

    /// `order`, counting why (`Stats::barrier_why`) when nothing asked for a full barrier since the
    /// last one.
    #[track_caller]
    pub fn order_why(&mut self, k: usize) {
        if !self.dirty || self.dirty_light {
            if let Some(c) = self.stats.barrier_why.get_mut(k) {
                *c += 1;
            }
        }
        // A second title request merges into the first. A wait, label,
        // upload, or any explicit executor fence always wins.
        let soft = k == 4 && self.hazards.known && (!self.dirty || self.hazards.soft);
        self.need_full();
        if soft {
            self.hazards.order();
        }
    }

    /// A CP write of dwords into the mirror.
    pub fn write(&mut self, guest: u64, dwords: &[u32]) -> Result<(), String> {
        if dwords.is_empty() {
            return Ok(());
        }
        let n = 4 * dwords.len() as u64;
        if guest & 3 != 0 || !self.mirror.contains(guest, n) || n > 65536 {
            return Err(format!("a CP write of {n} bytes at {guest:#x}"));
        }
        self.mirror.claim(&self.gpu, guest, n)?;
        self.bind_ahead()?;
        self.after_marks(guest, guest + n);
        // (Joined: the full barrier due asked for by CP writes alone, none of them overlapping
        // this one, the first of them recorded right after a barrier, the open command buffer
        // there: recorded before that barrier, after all the work before them as before. Each CP
        // write had its own full barrier, ~115 a flip back to back at the save's place, 0.46 ms
        // of the GPU's time where it sets the pace (NATIVE-FINDINGS.md 2026-12-10). A run begun
        // without a barrier before it, its later writes joined (run -082603), drew a torch's
        // glow as a pink square in window 4: a later write had overtaken work before the run.)
        let join = self.dirty
            && !self.dirty_light
            && self.cb.is_some()
            && !self.cp_open.is_empty()
            && !self.cp_open.iter().any(|&(x, y)| x < guest + n && guest < y)
            && cp_join_on();
        let mut open = if join { std::mem::take(&mut self.cp_open) } else { Vec::new() };
        let was_due = self.dirty && !self.dirty_light;
        let cb = if join { self.cb_mark()? } else { self.cb()? };
        // (A run begins only right after a full barrier recorded for it.)
        let after_barrier = join || (was_due && !self.dirty);
        let bytes: Vec<u8> = dwords.iter().flat_map(|d| d.to_le_bytes()).collect();
        unsafe { self.rc.cmd_update_buffer(cb, self.mirror.buffer, guest - self.mirror.base, &bytes) };
        self.need_full();
        if after_barrier && open.len() < 64 {
            open.push((guest, guest + n));
            self.cp_open = open;
        }
        if join {
            CP_JOINED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.stats.writes += 1;
        Ok(())
    }

    /// A probe (`DS_NATIVE_PROBE_SPIN=<steps>`): one workgroup of a dependent integer chain of
    /// `steps` steps (`rdna::kernels::latency_test`) between two full barriers, GPU time added
    /// where the caller records it.
    pub fn spin(&mut self, steps: u32) -> Result<(), String> {
        if self.spin.is_none() {
            let binds = [rdna::translate::Binding { binding: 0, kind: rdna::translate::BindingKind::Debug }];
            let (set_layout, layout) = self.gpu.module_layout(&binds)?;
            let b = self.gpu.buffer(4 * 64 * 2, false)?;
            let (_pool, set) = self.gpu.buffer_set(set_layout, &[(0, vk::DescriptorType::STORAGE_BUFFER, b.buffer, b.size)])?;
            let (pipeline, _) = self.gpu.compute_pipeline(&rdna::kernels::latency_test(0x5e1), layout)?;
            self.spin = Some((pipeline, layout, set, b));
        }
        let (pipeline, layout, set) = match self.spin.as_ref() {
            Some(s) => (s.0, s.1, s.2),
            None => return Err("no spin kernel".into()),
        };
        self.need_full();
        let cb = self.cb()?;
        let heap = self.gpu.heap_set;
        let pc: Vec<u8> = [steps, 0u32].iter().flat_map(|w| w.to_le_bytes()).collect();
        unsafe {
            let d = &self.rc;
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set, heap], &[]);
            self.cbind = None;
            d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, &pc);
            d.cmd_dispatch(cb, 1, 1, 1);
        }
        self.need_full();
        Ok(())
    }

    /// A full barrier asked for and not yet recorded.
    pub fn full_pending(&self) -> bool {
        self.dirty && !self.dirty_light && self.precise.pending.is_none()
    }

    /// A transfer into guest [a, b) where a buffer marker wrote since the last full barrier: a
    /// full barrier first (the marker lands once the work before it has finished, the transfer
    /// must land after it).
    fn after_marks(&mut self, a: u64, b: u64) {
        if self.marks_open.iter().any(|&(x, y)| x < b && a < y) {
            self.need_full();
        }
    }

    /// Whether labels can be written as buffer markers (`write_marker`).
    pub fn markers_ok(&self) -> bool {
        self.gpu.marker.is_some() && !self.lanes_active()
    }

    /// The command buffer for a buffer marker: the open batch, run or stretch recorded first (the
    /// marker follows their work), no barrier recorded (one asked for stays asked for the next
    /// command).
    fn cb_mark(&mut self) -> Result<vk::CommandBuffer, String> {
        self.hazards.invalidate();
        self.invalidate_uploads();
        if let Some(cb) = self.cb {
            self.end_pass(cb);
            return match self.cb {
                Some(c) => Ok(c),
                None => self.begin_cont(),
            };
        }
        // (A new command buffer begins with a full barrier; one asked for stays asked for after the
        // marker, so the next command sees it.)
        let was = self.dirty && !self.dirty_light;
        let cb = self.cb_in(false)?;
        if was {
            self.need_full();
        }
        Ok(cb)
    }

    /// A label written as the console's end-of-pipe writes land: a buffer marker a dword at the
    /// bottom of the pipe, written once all the work before has finished while the GPU goes on,
    /// with no barrier before or after it (the full barrier a wait on the label or the title's
    /// next ordering asks for makes it visible; `marks_open` puts one before a transfer over it;
    /// `markers_ok` first). Instead of a full barrier, `vkCmdUpdateBuffer` and another full
    /// barrier: the GPU ~1.6 ms a flip lighter (NATIVE-FINDINGS.md 2026-12-03).
    pub fn write_marker(&mut self, guest: u64, dwords: &[u32]) -> Result<(), String> {
        if dwords.is_empty() {
            return Ok(());
        }
        let n = 4 * dwords.len() as u64;
        if guest & 3 != 0 || !self.mirror.contains(guest, n) || n > 65536 {
            return Err(format!("a label of {n} bytes at {guest:#x}"));
        }
        self.mirror.claim(&self.gpu, guest, n)?;
        let cb = self.cb_mark()?;
        let at = guest - self.mirror.base;
        for (k, &v) in dwords.iter().enumerate() {
            unsafe { self.rc.cmd_write_marker(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.mirror.buffer, at + 4 * k as u64, v) };
        }
        self.marks_open.push((guest, guest + n));
        self.stats.writes += 1;
        self.stats.markers += dwords.len() as u64;
        Ok(())
    }

    /// A fill of `bytes` (a multiple of 4) at `guest` with `value`.
    pub fn fill(&mut self, guest: u64, bytes: u64, value: u32) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if guest & 3 != 0 || bytes & 3 != 0 || !self.mirror.contains(guest, bytes) {
            return Err(format!("a fill of {bytes} bytes at {guest:#x}"));
        }
        self.mirror.claim(&self.gpu, guest, bytes)?;
        self.bind_ahead()?;
        self.after_marks(guest, guest + bytes);
        let cb = self.cb()?;
        unsafe { self.rc.cmd_fill_buffer(cb, self.mirror.buffer, guest - self.mirror.base, bytes, value) };
        self.need_full();
        self.stats.fills += 1;
        Ok(())
    }

    /// Fills runs of the mirror with zeros (guest address, bytes each, whole dwords), by the GPU in
    /// its order, one light barrier after them, as the uploads: a take's pages still all zeros
    /// since their commit, whose copies from guest memory would read each page in at a fault.
    #[track_caller]
    pub fn zero_runs(&mut self, runs: &[(u64, u64)]) -> Result<(), String> {
        let site = std::panic::Location::caller();
        if runs.is_empty() {
            return Ok(());
        }
        // (Held pages passed over, as `upload_from`.)
        let split: Vec<(u64, u64)>;
        let runs = if HELD_BASE.load(std::sync::atomic::Ordering::Relaxed) != 0 && runs.iter().any(|&(g, n)| held_any(g, n)) {
            let mut v = Vec::with_capacity(runs.len() + 4);
            for &(g, n) in runs {
                held_pieces(g, n, |a, e| v.push((a, e - a)));
            }
            split = v;
            if split.is_empty() {
                return Ok(());
            }
            &split[..]
        } else {
            runs
        };
        for &(g, n) in runs {
            if g & 3 != 0 || n & 3 != 0 || n == 0 || !self.mirror.contains(g, n) {
                return Err(format!("a zero fill of {n} bytes at {g:#x}"));
            }
            self.mirror.claim(&self.gpu, g, n)?;
            if private_hit(g, n) {
                private_note(site, g, n);
            }
            self.after_marks(g, g + n);
        }
        self.bind_ahead()?;
        let cb = self.cb()?;
        for &(g, n) in runs {
            unsafe { self.rc.cmd_fill_buffer(cb, self.mirror.buffer, g - self.mirror.base, n, 0) };
            self.stats.zero_fill_bytes += n;
        }
        self.stats.zero_fills += runs.len() as u64;
        self.need_light();
        Ok(())
    }

    /// A copy of `bytes` from `src` to `dst` inside the mirror (through the
    /// staging ring when they overlap).
    pub fn copy(&mut self, src: u64, dst: u64, bytes: u64) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if !self.mirror.contains(src, bytes) || !self.mirror.contains(dst, bytes) || bytes > CHUNK as u64 {
            return Err(format!("a copy of {bytes} bytes from {src:#x} to {dst:#x}"));
        }
        self.mirror.claim(&self.gpu, src, bytes)?;
        self.mirror.claim(&self.gpu, dst, bytes)?;
        self.bind_ahead()?;
        self.after_marks(dst, dst + bytes);
        let (s, t) = (src - self.mirror.base, dst - self.mirror.base);
        let overlap = s < t + bytes && t < s + bytes;
        if overlap {
            let at = self.staging_alloc(bytes)?;
            let cb = self.cb()?;
            unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, self.staging.buffer, &[vk::BufferCopy { src_offset: s, dst_offset: at, size: bytes }]) };
            self.full_barrier(cb);
            unsafe { self.rc.cmd_copy_buffer(cb, self.staging.buffer, self.mirror.buffer, &[vk::BufferCopy { src_offset: at, dst_offset: t, size: bytes }]) };
        } else {
            let cb = self.cb()?;
            unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, self.mirror.buffer, &[vk::BufferCopy { src_offset: s, dst_offset: t, size: bytes }]) };
        }
        self.need_full();
        self.stats.copies += 1;
        Ok(())
    }

    /// Reads the mirror's bytes at `guest` once all work recorded so far is
    /// done (unbound pages read zero).
    #[track_caller]
    pub fn read(&mut self, guest: u64, out: &mut [u8]) -> Result<(), String> {
        if !self.mirror.contains(guest, out.len() as u64) {
            return Err(format!("a read of {} bytes at {guest:#x} outside the mirror", out.len()));
        }
        for (k, chunk) in out.chunks_mut(CHUNK).enumerate() {
            let g = guest + (k * CHUNK) as u64;
            let at = self.staging_alloc(chunk.len() as u64)?;
            // (After all the work recorded before it.)
            self.need_full();
            let cb = self.cb()?;
            unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, self.staging.buffer, &[vk::BufferCopy { src_offset: g - self.mirror.base, dst_offset: at, size: chunk.len() as u64 }]) };
            self.need_full();
            self.wait_idle()?;
            unsafe { std::ptr::copy_nonoverlapping(self.staging.ptr.add(at as usize), chunk.as_mut_ptr(), chunk.len()) };
            self.stats.readback_bytes += chunk.len() as u64;
        }
        Ok(())
    }

    /// Maximum bytes per slot and number of unreserved slots.
    pub fn probe_capacity(&self) -> (u64, usize) {
        (self.probes.size / PROBE_SLOTS as u64, self.probe_free.len())
    }

    /// Copies `len` (at most one slot) mirror bytes at `guest` into a probe slot after the
    /// work recorded before it, without waiting for it (`read` waits for all of it): the slot,
    /// and the timeline value once its bytes are there (`done`; `probe_bytes`, then
    /// `probe_release`).
    pub fn probe(&mut self, guest: u64, len: u64) -> Result<(usize, u64), String> {
        let stride = self.probe_capacity().0;
        if len > stride || !self.mirror.contains(guest, len) {
            return Err(format!("a probe of {len} bytes at {guest:#x}"));
        }
        let slot = self.probe_free.pop().ok_or("no probe slot free")?;
        self.need_full();
        let cb = match self.cb() {
            Ok(cb) => cb,
            Err(e) => {
                self.probe_free.push(slot);
                return Err(e);
            }
        };
        unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, self.probes.buffer, &[vk::BufferCopy { src_offset: guest - self.mirror.base, dst_offset: slot as u64 * stride, size: len }]) };
        self.need_full();
        // (The next submission signals the value after this one's, or the one after that when
        // a bind comes first. With the lanes' join, the next join's value, `done`.)
        match &self.join {
            Some(j) => Ok((slot, j.value + 1)),
            None => Ok((slot, self.value + 2)),
        }
    }

    /// A probe's bytes (its value done).
    pub fn probe_bytes(&self, slot: usize, len: usize) -> Vec<u8> {
        let stride = self.probe_capacity().0 as usize;
        unsafe { std::slice::from_raw_parts(self.probes.ptr.add(slot * stride), len.min(stride)).to_vec() }
    }

    pub fn probe_release(&mut self, slot: usize) {
        self.probe_free.push(slot);
    }

    /// Whether a module's loop watchdog fired since the last `clear_watchdog`.
    pub fn watchdog_fired(&self) -> bool {
        unsafe { std::ptr::read_volatile(self.watch.ptr as *const u32) != 0 }
    }

    pub fn clear_watchdog(&self) {
        unsafe { std::ptr::write_bytes(self.watch.ptr, 0, 4 * rdna::translate::WATCHDOG_DWORDS as usize) };
    }
}

impl Drop for Exec {
    fn drop(&mut self) {
        // (The staging ring's bytes outlive the writes into them.)
        host_writes::wait(host_writes::mark());
        let _ = self.wait_idle();
        if let Some(mut s) = self.sub.take() {
            s.stop();
        }
        let _ = self.gpu.device_idle();
        if let Some(mut w) = self.rec.take() {
            w.stop();
        }
        unsafe {
            let _ = self.gpu.device_idle();
            let d = &self.gpu.device;
            d.destroy_semaphore(self.timeline, None);
            d.destroy_semaphore(self.bind_timeline, None);
            d.destroy_command_pool(self.pool, None);
            if self.l1_timeline != vk::Semaphore::null() {
                d.destroy_semaphore(self.l1_timeline, None);
            }
            if let Some(j) = self.join.take() {
                d.destroy_semaphore(j.sem, None);
            }
            // The two lanes share the optional pipeline, or alias the baseline.
            if let Some(g) = self.wbg.as_ref().or_else(|| self.lane_other.as_ref()?.wbg.as_ref()) {
                if g.vec4_pipeline != g.pipeline {
                    d.destroy_pipeline(g.vec4_pipeline, None);
                }
            }
            if let Some(o) = self.lane_other.take() {
                d.destroy_command_pool(o.pool, None);
            }
            if let Some((pool, _)) = self.tq.take() {
                d.destroy_query_pool(pool, None);
            }
        }
        self.drop_guard();
        self.drop_share();
        // (Images themselves are their owner's to destroy first; their memory goes here.)
        self.images.free(&self.gpu.device);
        let g = &self.gpu;
        for b in [&self.ring, &self.staging, &self.zero, &self.lod_rb, &self.gds, &self.watch, &self.debug, &self.probes].into_iter().chain(self.ring_dev.as_ref()).chain(self.wbc.as_ref().map(|w| &w.buf)) {
            unsafe {
                g.device.destroy_buffer(b.buffer, None);
                g.device.free_memory(b.memory, None);
            }
        }
        for (_, (pool, _)) in std::mem::take(&mut *self.shared_sets.lock().unwrap_or_else(|e| e.into_inner())) {
            unsafe { g.device.destroy_descriptor_pool(pool, None) };
        }
        self.mirror.release(&self.gpu);
        // No command buffer may have followed the final unclaim. The sparse
        // buffer is gone and the queues are idle, so unsent blocks are safe.
        for (memory, buffer) in self.retirement.detached.drain(..).chain(self.early_blocks.drain(..)) {
            unsafe {
                if buffer != vk::Buffer::null() {
                    self.gpu.device.destroy_buffer(buffer, None);
                }
                self.gpu.device.free_memory(memory, None);
            }
        }
    }
}
