//! The verify executor's images (stage 2, docs/NATIVE-DESIGN.md 7e). The
//! title side's registry (`shadow`) gives every (T# identity, view) and S# its
//! heap index as the records are written; those indices come here and an
//! executed dispatch's handles name them. An index's view is made at its
//! first use by an executed dispatch, on an image keyed as main's image
//! cache keys the T# (`gpu::images::Images::key_of`: so the executor's image
//! and the translated renderer's of the same T# hold the same texels), and
//! the image is filled from main's cache then (`read_level_for`) and again
//! at every held sync, as buffers are filled from guest memory: render
//! targets and storage images never reach guest memory, textures are already
//! detiled there. Views follow main's rules (`Images::view_full`): the
//! shader's dimension picks the view type, the T#'s DST_SEL its swizzle,
//! storage views take one level and no sRGB format. At the held check the
//! images the executor's dispatches wrote are read back on both devices and
//! compared.

use ::native::exec::{Exec, ImageDesc, NImage};
use ::native::record::View;
use crate::gpu::desc::Tsharp;
use crate::gpu::images::{ImageKey, Images};
use ash::vk;
use rdna::translate::native::{HandleKind, Layout, HEAP_SAMPLED, HEAP_SAMPLERS, HEAP_STORAGE};
use rdna::translate::{ImageDim, NumClass, MIP_VIEWS};
use std::collections::BTreeMap;
// (The registry's maps hashed by main's fast hasher: keys are image keys, addresses and indices,
// looked up ~20 times a draw; SipHash was ~8% of the executor's thread in heavy views, run -224612.)
type HashMap<K, V> = crate::gpu::fx::Map<K, V>;
type HashSet<T> = crate::gpu::fx::Set<T>;

/// One of the executor's images.
pub struct Img {
    pub n: NImage,
    /// Filled from main's cache at least once.
    pub synced: bool,
    /// The title's flip it was last bound at (`Reg::title_flip`; `retex_recent`).
    pub last: u64,
    /// The title's flip it was made at (`retex_fresh`).
    pub first: u64,
}

/// Alone mode: textures re-asked of main's cache at the flips (`refresh_inner`) only while the
/// executor bound them in the last this many flips. All of them were, every texture the
/// executor had ever met: main stamped each as used every few flips and could never evict any (in
/// the 1-1 walk its cache held 7.6 GB, none unused, the process ~28 GB of video memory against a
/// 23 GB budget and stalled, run -114237). A texture bound again is asked again from then.
const RETEX_RECENT: u64 = 120;

/// Views the binder found named again (`shadow::IdRegistry::used_views`: heap index, storage),
/// for `Reg::tex_tick` to count their images bound now.
static USED_VIEWS: parking_lot::Mutex<Vec<(u32, bool)>> = parking_lot::Mutex::new(Vec::new());

/// The binder's views named again since its last hand-over (`USED_VIEWS`; past 2^18 waiting,
/// where no flip takes them, the rest dropped).
pub fn views_used(v: Vec<(u32, bool)>) {
    if !v.is_empty() {
        let mut g = USED_VIEWS.lock();
        if g.len() < 1 << 18 {
            g.extend(v);
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct IStats {
    pub images: u64,
    /// Depth surfaces made again with the layers a texture over them reads.
    pub depth_regrown: u64,
    pub views: u64,
    /// Views of depth images' stencil aspects (`note_stencil`).
    pub stencil_views: u64,
    /// Images released at the syncs, and made again there (`release_unused`).
    pub released: u64,
    /// Block-compressed images given the blocks GPU work stored through an uncompressed view of
    /// their memory (`feed_blocks`).
    pub block_feeds: u64,
    /// Dummy views reported (`make_view`).
    pub dummy_reports: u64,
    pub storage_dummy_reports: u64,
    pub remade: u64,
    pub samplers: u64,
    pub failed: u64,
    pub first_syncs: u64,
    /// Every frame drawn: new images filled from main's cache at first use (the cache's lock
    /// held only to find them), their bytes and time, and fills that found none there yet.
    pub now_fills: u64,
    pub now_bytes: u64,
    pub now_us: u64,
    pub now_missed: u64,
    /// Every frame drawn: images filled again because main wrote their texels again since (a
    /// texture the title rewrote), their bytes and time.
    pub refills: u64,
    /// Refills left part done at a flip, to go on at the next (`REFILL_FLIP_BYTES`).
    pub refill_pieces: u64,
    pub refill_bytes: u64,
    pub refill_us: u64,
    /// The checks for them (`refresh_changed`), refills included.
    pub refresh_us: u64,
    /// Flips whose textures were not handed to the refresh's thread, it being still on the last
    /// ones (`retex_thread`).
    pub retex_skipped: u64,
    pub sync_failed: u64,
    pub dummies: u64,
    /// Sampled views made again over a depth surface made after them.
    pub depth_remakes: u64,
    /// Heap indices kept on an image given up or replaced while work the GPU had not finished
    /// may read them (`Reg::lingering`): the rounds begun, the indices made again once the GPU
    /// was past, and the new views not written because the index had changed since.
    pub lingered: u64,
    pub linger_moved: u64,
    pub linger_skipped: u64,
    /// Images given up kept until heap indices whose new views wait in another round no longer
    /// hold their views (`retire_one`).
    pub linger_held: u64,
    /// Images replaced by a larger one of the same memory (more layers or
    /// levels than the title had shown when they were made).
    pub superseded: u64,
    /// Depth targets fed from a colour view's stores (`feed_depth`).
    pub feeds: u64,
    /// Every frame drawn: textures given back for want of use, and their bytes (`evict_unused`).
    pub evicted: u64,
    /// Views made null descriptors for a T# of no known format (`make_view`), and those of them for
    /// a base outside guest memory.
    pub null_tsharps: u64,
    pub outside_tsharps: u64,
    /// Views made dummies for an image past the device's limits (`make_view`).
    pub past_limits: u64,
    /// Views made dummies for a volume's or an array's T# whose first layer lies past its last
    /// (`make_view`).
    pub malformed: u64,
    /// Views made dummies for a volume's or an array's T# whose memory runs past the end of the
    /// title's allocation that holds its base (`make_view`).
    pub past_alloc: u64,
    /// Views made dummies for a T# whose MAX_MIP names more levels than its extent's chain
    /// (`levels_past_chain`).
    pub past_chain: u64,
    /// Views made dummies for a T# whose words 4-7 set the hardware's reserved bits (`reserved_bits`).
    pub reserved: u64,
    /// Sampled views naming more levels than the image of their memory has, given that image
    /// (`covering_fewer_levels`).
    pub fewer_levels: u64,
    /// Views left null for memory not readable then, made again at their next use (`ensure_view`).
    pub null_retries: u64,
    /// Heap indices the title's registry gave back and gave another view (`register`).
    pub views_recycled: u64,
    /// New images main's cache did not hold yet, cleared to zeros meanwhile (`fill_now`).
    pub unfilled_zeroed: u64,
    /// Sampled views of T#s with a MIN_LOD clamp (diagnosis, `make_view`).
    pub min_lod_views: u64,
    /// Alone mode: streamed chunks' texture bases noted (`note_streamed`), the asks they added
    /// beyond the flip's own and the textures of the executor's at those bases.
    pub streamed_notes: u64,
    pub streamed_asks: u64,
    pub streamed_known: u64,
    /// Every frame drawn, `exec::shares_textures`: images made over main's memory of a texture,
    /// those that could not be, those given up for a write of the executor's (`writable`) and
    /// for main's image of them gone or moved, and imports given back.
    pub shared: u64,
    pub not_shared: u64,
    pub promoted: u64,
    pub share_failed: u64,
    pub unshared: u64,
    pub share_dropped: u64,
    pub imports_released: u64,
    /// Images over main's memory given up (`retire_one`).
    pub share_retired: u64,
    pub evicted_bytes: u64,
    /// Textures made again after `evict_unused` or a slab's draining gave them back: by how soon
    /// (within 60, 300 and 1,800 flips, later), and their bytes by their whole sizes (`tex_new`;
    /// a sparse image's whole extent, not what was bound when it was given back).
    pub remade_after: [u64; 4],
    pub remade_bytes: u64,
    /// Images given back by `evict_slabs`, the slabs it began to drain and those it gave up.
    pub slab_drained: u64,
    pub slabs_draining: u64,
    pub drain_gaveup: u64,
}

/// Diagnosis, `DS_NATIVE_VIEW_CENSUS=1`: the views `make_view` made at each flip, their time in
/// `Exec::image_view`, how many were over an image made for them, at an index made before, and
/// alike a view alive over the same image (`alive`, by the image's handle: its views' parameters).
/// A flip of 32 views or 4 ms logged, the totals every 600 flips.
#[derive(Default)]
struct ViewCensus {
    made: u32,
    ns: u64,
    alike: u32,
    fresh: u32,
    again: u32,
    storage: u32,
    total: [u64; 6],
    heavy: u64,
    /// By the image's kind (sparse, over main's memory, a slab's, its own memory, other) and
    /// whether it was made for the view: views and their time; the slow ones (0.25 ms or more)
    /// counted the same way, the first logged.
    by_kind: [[u64; 3]; 10],
    slow_logged: u32,
    slow_early: u32,
    /// The views by the long driver calls in progress on other threads while each was made
    /// (`::native::gpu::DRIVER_CALLS`'s kinds, then none): views, their time, the slow ones.
    overlap: [[u64; 3]; 5],
    /// The slow views' time and the executor's thread's time on a CPU in them (ns).
    slow_on_cpu: [u64; 2],
    alive: HashMap<u64, Vec<[u32; 11]>>,
    seen: HashSet<(u32, bool)>,
}

/// The calling thread's time on a CPU so far, in time-stamp counter cycles (the view census's).
fn own_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut c = 0u64;
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// `::native::gpu::DRIVER_CALLS` now: each kind's calls done, then started.
fn driver_calls() -> [[u64; 2]; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    ::native::gpu::DRIVER_CALLS.each_ref().map(|k| {
        let done = k[1].load(Relaxed);
        [k[0].load(Relaxed), done]
    })
}

fn view_census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_VIEW_CENSUS").is_ok_and(|v| v == "1"))
}

/// `DS_NATIVE_LINGER=0`: a heap index whose image is given up or replaced made again at its next
/// use, as before 2026-12-12 (`Reg::lingering`).
fn linger_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LINGER").ok().as_deref() != Some("0"))
}

/// Heap indices whose image was given up or replaced while work the GPU had not finished may
/// read them (`Reg::lingering`). The heap is one descriptor set written at once, so a view
/// written there reaches the work already submitted: that work read the new image before its
/// fill and its first layout, which come after it in the queue (NATIVE-FINDINGS.md 2026-12-12).
/// So the indices keep the old views, and the old image is kept with them (`img`; none where it
/// lives on), until the views of their new images are made (`writes`, the first flip after,
/// `at`) and the GPU is past that flip's work: then they are written and the old image retired.
struct Linger {
    img: Option<(NImage, Vec<vk::ImageView>)>,
    slots: Vec<(u32, bool)>,
    /// The indices it began with: the old image is retired once none of them that a draw may
    /// use without making it again still holds its view (`Reg::slot_img`).
    all: Vec<(u32, bool)>,
    /// The new views to write (binding, index, view) and each index's image then (index,
    /// storage, image): written only if the index still holds that image's view as made.
    writes: Vec<(u32, u32, vk::ImageView)>,
    /// Each index's image and the number of heap entries its view takes from it (a storage mip
    /// chain's `MIP_VIEWS`, else 1: the plain storage indices beside it are others', the review
    /// of 2026-12-12).
    owners: Vec<(u32, bool, ImageKey, u32)>,
    at: Option<u64>,
    began: u64,
}

/// The views and samplers made at heap indices (Ok) or that could not be (Err, with why), by
/// (index, 0 sampled / 1 storage / 2 sampler); the made ones also flagged in dense tables by
/// index, which every handle of every draw and dispatch asks (`ensure_view`, `ensure_sampler`)
/// instead of the map.
#[derive(Default)]
struct Made {
    map: HashMap<(u32, u32), Result<(), String>>,
    ok: [Vec<bool>; 3],
}

impl Made {
    #[inline]
    fn is_ok(&self, i: u32, kind: u32) -> bool {
        self.ok[kind as usize].get(i as usize).copied().unwrap_or(false)
    }

    fn get(&self, k: &(u32, u32)) -> Option<&Result<(), String>> {
        self.map.get(k)
    }

    fn flag(ok: &mut [Vec<bool>; 3], k: (u32, u32), v: bool) {
        let d = &mut ok[k.1 as usize];
        if d.len() <= k.0 as usize {
            if !v {
                return;
            }
            d.resize((k.0 as usize + 1).next_power_of_two(), false);
        }
        d[k.0 as usize] = v;
    }

    fn insert(&mut self, k: (u32, u32), r: Result<(), String>) -> Option<Result<(), String>> {
        Self::flag(&mut self.ok, k, r.is_ok());
        self.map.insert(k, r)
    }

    fn remove(&mut self, k: &(u32, u32)) -> Option<Result<(), String>> {
        Self::flag(&mut self.ok, *k, false);
        self.map.remove(k)
    }

    fn retain(&mut self, mut f: impl FnMut(&(u32, u32), &mut Result<(), String>) -> bool) {
        let ok = &mut self.ok;
        self.map.retain(|k, v| {
            let keep = f(k, v);
            if !keep {
                Self::flag(ok, *k, false);
            }
            keep
        });
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

/// The flips a GPU's image must have been written in, each read within the flip that wrote it,
/// before it may be given back unused (`Reg::keeps_content`): a target drawn every flip, not a
/// bake.
const PER_FRAME_WRITES: u32 = 8;

/// The flips a texture that came back within 300 flips of its give-back is left by `evict_unused`
/// (`Reg::came_back`): 1,800 (`DS_NATIVE_CAME_BACK_HOLD=<flips>` for the A/B, 0 none).
fn came_back_hold() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_CAME_BACK_HOLD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1_800))
}

/// The system memory the GPU's images given back with their content may hold (`Reg::paged`):
/// past it the longest held is dropped (its image counted as lost, `lost_gpu`), so that the pages
/// of places left long ago do not keep the newest out.
const PAGED_MAX: u64 = 512 << 20;

/// `DS_NATIVE_FLIP_PROBE=<lo>-<hi>[+<base>...]` (diagnosis): at a flip whose frame has `lo` to
/// `hi` dispatches more than the frame before (the lister's), the centre 64x64 texels of the
/// flipped buffer's image and of the images at those bases read back (a wait for the GPU) and
/// logged with their largest colour and alpha and their NaNs (`Reg::flip_probe`): the warp's black
/// first frame, its inputs and output at its flip (2026-12-12).
pub(super) fn flip_probe_cfg() -> Option<&'static (u64, u64, Vec<u64>)> {
    static V: std::sync::OnceLock<Option<(u64, u64, Vec<u64>)>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_FLIP_PROBE").ok()?;
        let mut it = v.split('+');
        let (a, b) = it.next()?.split_once('-')?;
        let bases = it.filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect();
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?, bases))
    })
    .as_ref()
}

/// A probed box's largest colour channel and alpha, its NaNs and infinities, and its mean colour
/// (`Reg::flip_probe`).
fn texel_stats(format: vk::Format, data: &[u8]) -> String {
    let half = |c: &[u8]| crate::gpu::images::half_to_f32(u16::from_le_bytes([c[0], c[1]]));
    let (mut rgb, mut a, mut bad, mut sum, mut n) = (0f32, 0f32, 0u32, 0f64, 0u64);
    let mut add = |c: [f32; 3], al: f32| {
        for x in c {
            if x.is_finite() {
                rgb = rgb.max(x.abs());
                sum += x as f64;
                n += 1;
            } else {
                bad += 1;
            }
        }
        if al.is_finite() {
            a = a.max(al.abs());
        } else {
            bad += 1;
        }
    };
    match format {
        vk::Format::R16G16B16A16_SFLOAT => data.chunks_exact(8).for_each(|c| add([half(&c[0..]), half(&c[2..]), half(&c[4..])], half(&c[6..]))),
        vk::Format::A2B10G10R10_UNORM_PACK32 => data.chunks_exact(4).for_each(|c| {
            let x = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            add([(x & 0x3FF) as f32 / 1023.0, ((x >> 10) & 0x3FF) as f32 / 1023.0, ((x >> 20) & 0x3FF) as f32 / 1023.0], (x >> 30) as f32 / 3.0)
        }),
        f => {
            let (max, _, b, mean) = probe_stats(f, data);
            return format!("max {max:.4} nan/inf {b} mean {mean:.4}");
        }
    }
    format!("colour max {rgb:.4} alpha max {a:.4} nan/inf {bad} mean {:.4}", if n == 0 { 0.0 } else { sum / n as f64 })
}

/// `DS_NATIVE_FRAME_LISTS=<lo>-<hi>` (diagnosis): every frame's dispatches and draws listed as a
/// dumped frame's are (`Reg::note_frame_op`), and a frame the next of which has `lo` to `hi`
/// dispatches fewer (the lister's, as the bursts' rows) written to the run's `list-<flip>.txt`,
/// the next one's beside it. A level's warp transition's first frame comes before ~200-370 fewer,
/// and was black in 2 of 15 (2026-12-12).
pub(super) fn frame_lists() -> Option<(u64, u64)> {
    static V: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_FRAME_LISTS").ok()?;
        let (a, b) = v.split_once('-')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    })
}

#[derive(Default)]
pub struct Reg {
    /// Slabs `evict_slabs` gave up on, and the flip until which they are not drained again.
    drain_skip: HashMap<u32, u64>,
    /// The flip from which the slab being drained held none of the registry's images (it is
    /// given up 60 flips on if it still stands: memory made outside the registry keeps it).
    drain_empty_since: Option<(u32, u64)>,
    /// The program and handle `prepare` is at (kind: 0 sampled, 1 3D or 2D, 2 storage, 3 a
    /// table's entry; the entry), for `ensure_view`'s log of giant images.
    cur_writer: u64,
    cur_handle: (u8, u16),
    giants_logged: u32,
    /// `refresh_inner`'s parts this flip (diagnosis: a refresh over 50 ms logs them): the
    /// textures' asks handed over, main's changes taken, the shared images checked, the sequences
    /// read under main's lock, the refills.
    rparts: [std::time::Duration; 5],
    /// (base, program) pairs logged storing an uncompressed view over a block-compressed image.
    bc_over_seen: HashSet<(u64, u64)>,
    /// The texels a strided store reaches (`strided_texels`), by image, swizzle mode, stride and
    /// the image's offset from the store's start.
    strided: HashMap<(ImageKey, u32, u32, u64, usize), std::sync::Arc<Vec<(u32, u32, u32, u32)>>>,
    /// The guest memory an image spans, from a T# of it (`own_span`), by key.
    spans: HashMap<ImageKey, u64>,
    /// The images traced programs sample (`DS_NATIVE_EXEC_TRACE`), for `note_buffer_stores`.
    traced_inputs: HashSet<ImageKey>,

    /// Alone mode: the flips counted for the textures asked of main's cache in turn.
    retex_turn: usize,
    sampled: HashMap<u32, ([u32; 8], View)>,
    storage: HashMap<u32, ([u32; 8], View)>,
    /// The heap indices of `sampled` and `storage` (index, storage) by their T#s' base address
    /// (`t_insert`): the looks for an image's other T#s go there. Each of them decoded every T#
    /// registered, for every image made: 32% of the images' preparing in the arrivals' frames,
    /// run -054033.
    by_base: HashMap<u64, Vec<(u32, bool)>>,
    /// The samplers by heap index: their S# and kind (`shadow::IdRegistry`'s: 0 as it is, 1 with
    /// depth comparison, 2 without the upscalers' texture bias).
    samplers: HashMap<u32, ([u32; 4], u8)>,
    /// The same T#s and views by heap index in dense tables (the sampled heap's, the storage
    /// heap's), and the storage heap's image keys (`Images::key_of` of their T#s): the draws and
    /// dispatches read them for every handle (`registered`, `view_class`, `prepare`), where the
    /// maps' lookups and the storage handles' decodes were ~3% of the executor's thread at the
    /// level load (run -221505). The maps stay for the scans over every index.
    dense: [Vec<Option<([u32; 8], View)>>; 2],
    dense_key: Vec<Option<ImageKey>>,
    /// Indices made (true) or that could not be (false, with why).
    made: Made,
    /// Changes to the images, their aliases and bases, their sharing and the depth feeds' state
    /// (`feed_depth`'s gate).
    layout_gen: u64,
    /// `feed_depth`'s last full answer: the key asked, and `stores`, `layout_gen` and `now` then.
    feed_seen: Option<(ImageKey, u64, u64, u64)>,
    /// Indices whose view was left null for memory not readable when made: not kept in `made`.
    unreadable_view: HashSet<(u32, u32)>,
    pub images: HashMap<ImageKey, Img>,
    views: Vec<vk::ImageView>,
    /// Attachment views by (image, format, level, layer).
    att: HashMap<(ImageKey, i32, u32, u32), vk::ImageView>,
    made_samplers: Vec<vk::Sampler>,
    /// The player's texture filtering and the upscalers' texture bias the samplers were made
    /// for (`samplers_follow`).
    sampler_gen: (u32, i32),
    dummies: HashMap<(i32, bool, u8), (NImage, vk::ImageView)>,
    /// The heap indices (and whether storage) a dummy view was put at since
    /// the last sync (the trace's lines say so).
    dummy_at: HashSet<(u32, bool)>,
    /// Images the executor's dispatches bound for storage since the last
    /// sync, and the program that last did.
    pub written: HashMap<ImageKey, u64>,
    /// Why views could not be made, counted.
    pub why: BTreeMap<String, u64>,
    pub stats: IStats,
    vc: ViewCensus,
    /// The views made ahead not yet collected (`views_collect`): each job's image, heap index and
    /// whether storage; and each image's last job (`retire_one` waits for it).
    pending_views: HashMap<u64, (ImageKey, u32, bool)>,
    pending_by_key: HashMap<ImageKey, u64>,
    /// Images whose differing texels were written to the run's folder.
    dumped: HashSet<ImageKey>,
    /// The images at each base (one a class of format: `same_class`).
    at_base: HashMap<u64, Vec<ImageKey>>,
    /// The image each key the title gave resolved to (`resolve`).
    alias: HashMap<ImageKey, ImageKey>,
    /// The depth-stencil image each stencil plane the draws bind belongs to
    /// (`note_stencil`), as main's `stencil_of`.
    stencil_of: HashMap<u64, ImageKey>,
    /// The images bound, targeted or fed since the last sync: the working
    /// set `release_unused` keeps.
    used: HashSet<ImageKey>,
    /// Images a larger one replaced, kept until the end (views of them may
    /// be in flight).
    retired: Vec<Img>,
    /// A count of storage bindings, the last that bound each image, and the
    /// binding each depth image was last fed from (`feed_depth`).
    stores: u64,
    write_gen: HashMap<ImageKey, u64>,
    fed: HashMap<ImageKey, u64>,
    /// Every frame drawn: new images not yet filled from main's cache (it held none yet), and
    /// the flips each has been tried at; dropped once the executor draws or stores to them.
    unfilled: HashMap<ImageKey, u32>,
    /// The images over main's memory standing (retired ones not yet destroyed among them), by
    /// main's memory id: an import is given back only once none is left (`check_shared`).
    pins_by_import: HashMap<u64, u32>,
    /// Block-compressed images whose first fill found nothing in main's cache, by the title flip
    /// then (`block_miss`): their fill from main's cache, once it comes, logged with the wait.
    block_missed: HashMap<ImageKey, u64>,
    /// Main's content sequence of each image as the executor last filled it from main's cache,
    /// and the images it drew to (their content its own from then).
    seqs: HashMap<ImageKey, u64>,
    drawn: HashSet<ImageKey>,
    /// Every frame drawn: the executor's flip (set at its flips), the flip each heap index was
    /// last made ready at (`ensure_view`), and each image's views with the index each serves
    /// (`evict_unused`).
    pub now: u64,
    /// The title's flip of the executor's last flip (`exec`'s flip op).
    pub title_flip: u64,
    idx_flip: [Vec<u64>; 2],
    /// `idx_flip` stamped by handles other than a table's 256 views (`census_line`: the textures
    /// only tables keep in use).
    idx_direct: [Vec<u64>; 2],
    /// Images whose refill failed, tried again at the next flip (`refresh_inner`).
    refill_retry: HashSet<ImageKey>,
    /// Refills of large images in progress (`refresh_inner`, `REFILL_FLIP_BYTES`): main's sequence
    /// they bring and the next (level, layer) to copy.
    refilling: HashMap<ImageKey, (u64, u32, u32)>,
    /// Indices of the executor's own for T#s the title wrote after submitting (`local_index`),
    /// by T# identity and view, and the next free one from each heap's top (0: none taken).
    local: HashMap<([u32; 8], View), u32>,
    local_next: [[u32; 3]; 2],
    view_users: HashMap<ImageKey, Vec<(u32, bool, Vec<vk::ImageView>)>>,
    /// The image whose view each heap index holds now (sampled, storage): an index the title
    /// pointed at another texture since stays in the old one's `view_users` (its views are
    /// destroyed with it) but is no use of it (`idx_use`). Counted, it kept the old texture in
    /// use while the index's new one was used: the shadow atlas's 320 MiB colour twin, unused
    /// since the depth surface took its index, among them (run -204716).
    idx_owner: [Vec<Option<ImageKey>>; 2],
    /// Every frame drawn, `exec::shares_textures`: the images made over main's memory (main's
    /// allocation, the image's offset there), the keys the executor writes (made its own), and
    /// imports main freed, given back a few flips later (images over them may be in flight).
    shared: HashMap<ImageKey, (u64, u64)>,
    no_share: HashSet<ImageKey>,
    /// Alone mode: the T# each texture was asked of main's cache by (`new_image`), asked again at
    /// every flip (`refresh_inner`).
    alone_ts: HashMap<ImageKey, [u32; 8]>,
    /// Uncompressed images of 8- or 16-byte texels GPU work stored, by base: the blocks of a
    /// block-compressed image there when one is (`feed_blocks`).
    block_srcs: HashMap<u64, Vec<ImageKey>>,
    /// Bases the title streamed a texture into while the GPU held images there, with the flip of
    /// the note (`release_streamed`, `STREAM_RELEASE_AFTER` flips later).
    stream_release: Vec<(u64, u64)>,
    /// Bases whose GPU claims a streamed texture ended (`release_streamed`): an image made there
    /// is a texture filled from guest memory until the GPU writes there again (`note_written`).
    streamed_over: HashSet<u64>,
    /// Bases released so far and the images given up with them.
    streamed_released: (u64, u64),
    /// `native dumpframe` (diagnosis): the images stored to or drawn into during the frame being
    /// recorded, in the order first touched, and what wrote each (`frame_dump_tick`).
    frame_touched: Option<(Vec<ImageKey>, HashMap<ImageKey, u64>)>,
    /// `native dumpframe`: the dumped frame's dispatches and draws in order (`note_frame_op`),
    /// written beside its images as `programs.txt`.
    frame_progs: Vec<String>,
    /// `DS_NATIVE_FRAME_LISTS` (diagnosis): the frame before's list and its dispatches
    /// (`frame_lists`).
    frame_prev: (Vec<String>, u64),
    /// `native dumpframe`: the pixel program of the draw whose targets are being made
    /// (`target_view`), the writer a dumped frame's `images.txt` names for them (0: none).
    pub frame_draw_ps: u64,
    /// `DS_NATIVE_PROBE` (diagnosis): each probed image's box as last read, and the changes'
    /// lines (`probe_after`), written beside a dumped frame's images as `probe.txt`.
    probe_last: HashMap<ImageKey, Vec<u8>>,
    probe_lines: Vec<String>,
    /// `DS_NATIVE_PROBE_SAVE=1` (with `DS_NATIVE_PROBE`): each changed box's texels as read,
    /// written beside `probe.txt` as `probe-<op>-<base>-<format>-<w>x<h>x1.bin` (`dumppng.py`
    /// reads them): what a pass added where the dump's own images were cleared by the frame's end.
    probe_saves: Vec<(String, Vec<u8>)>,
    /// `DS_NATIVE_SNAP` (diagnosis): copies of images made on the GPU after the ops of a dumped
    /// frame that name their bases (`probe_after`), each with its op, written with the dump.
    snaps: Vec<(usize, ImageKey, NImage)>,
    import_release: Vec<(u64, u64)>,
    /// Images of the executor's own made when main had no image of theirs to share yet (or one
    /// in memory not exported), tried again at the flips (`promote`), with the tries so far.
    share_later: std::collections::VecDeque<(ImageKey, u32)>,
    /// The executor's flip of each image's last draw to it or depth feed into it (`evict_unused`).
    last_drawn: HashMap<ImageKey, u64>,
    /// The executor's flip of each image's last write by the GPU (a draw to it, a store, a depth
    /// feed), for `keeps_content`.
    written_at: HashMap<ImageKey, u64>,
    /// The GPU's images given back by `evict_unused` or a slab's draining (base, width, height),
    /// for the report when one is made again zeroed (`tex_new`), and the count of those.
    lost_gpu: HashSet<(u64, u32, u32)>,
    lost_gpu_remade: u64,
    /// Textures given back by `evict_unused` or a slab's draining, with the flip (`remade_after`).
    evicted_at: HashMap<ImageKey, u64>,
    /// Textures made again within 300 flips of their give-back, with the flip they came back:
    /// `evict_unused` leaves them for 1,800 flips (`came_back_hold`). On an 8 GB card under
    /// pressure 10,300 of 19,900 textures given back in 32 minutes came back that soon, each one
    /// filled again on the executor's thread for memory it took again at once (a 3070 Ti's log,
    /// 2026-12-13).
    came_back: HashMap<ImageKey, u64>,
    /// Diagnosis: the GPU's images made again zeroed, until the GPU writes them (the flip made
    /// again), and the count of those a sampled view read first (directly, named in a table of
    /// views): content lost on screen (`zeroed_check`).
    zeroed_unread: HashMap<ImageKey, u64>,
    zeroed_read: [u64; 2],
    /// Diagnosis, the one-frame coloured noise over effects (NATIVE-FINDINGS.md 2026-12-12): the
    /// image each heap index's view was last made of (sampled, storage; its handle), the flip of
    /// the index's use before the one being made ready (`ensure_view`), and the indices made
    /// again with another image's view while work the GPU had not finished may read the old one
    /// (`slot_check`).
    slot_img: [Vec<u64>; 2],
    prev_use: u64,
    slot_swaps: [u64; 2],
    /// The indices kept on images given up or replaced (`Linger`), and where `make_view` puts
    /// its heap writes while their new views are made (`linger_tick`).
    lingering: Vec<Linger>,
    defer_writes: Option<Vec<(u32, u32, vk::ImageView)>>,
    /// The GPU's images a sampled view read in a flip after the one that last wrote them, kept
    /// once seen: a history read before its write in the same flip would else look unread at
    /// that flip's end (`keeps_content`).
    carried: HashSet<ImageKey>,
    /// The flips in which the GPU wrote each of its images (a draw, a store, a depth or block
    /// feed), 1 at the first: one written in a single flip may be a bake the game samples much
    /// later (`keeps_content`).
    write_flips: HashMap<ImageKey, u32>,
    /// The GPU's images given back while they may hold content a later flip reads
    /// (`keeps_content`): their content in system memory (`Exec::page_out`), put back when they
    /// are made again (`tex_new`), and the bytes held so (at most `PAGED_MAX`).
    paged: HashMap<ImageKey, ::native::exec::Paged>,
    paged_bytes: u64,
    /// Each page's flip of giving back, and the pages dropped at `PAGED_MAX` so far.
    paged_at: HashMap<ImageKey, u64>,
    paged_dropped: u64,
    /// Pages put back into an image made again under another key over the same memory, and the
    /// GPU's images made again zeroed beside a page of their memory they could not take
    /// (`page_for`).
    paged_other: u64,
    /// Textures filled from guest memory where the GPU made images before (`tex_new`).
    tex_over_gpu: u64,
    paged_unfit: u64,
    /// Block-compressed images given their blocks as they were made (`feed_new`): from the
    /// uncompressed view held, and from its content in system memory.
    fed_at_make: [u64; 2],
    /// Native textures (`super::tex`): the textures the executor fills from guest memory itself.
    ntex: HashMap<ImageKey, super::tex::NTex>,
    /// Native textures: the memory (base, width, height) and kind of format of every image the
    /// executor wrote this session (`gpu_mem`), kept through evictions: never filled from guest
    /// memory again (`tex_new`).
    gpu_made: HashSet<(u64, u32, u32, u32)>,
    /// Native textures given up since the checking thread's last batch (key, generation).
    ntex_forgot: Vec<(ImageKey, u64)>,
    /// Native textures: `new_image`'s caller makes the image to write it (a target, a storage
    /// view), and the T# `image_for` resolves (a fill is planned by it).
    for_write: bool,
    cur_raw: Option<[u32; 8]>,
    /// Native textures: the flips counted for the checks' turns.
    ntex_turn: usize,
    /// Depth images the title also samples as textures, fed from guest memory
    /// (`feed_from_cpu`): their first fill, then the parts the title's CPU writes, by the
    /// textures' checks. Their own generations (`ntex_forgot` when given up).
    cpu_fed: HashMap<ImageKey, super::tex::NTex>,
    /// Depth images fed so far (filled at their making, put back with their content), and the
    /// checks' parts copied into them.
    cpu_fed_made: [u64; 2],
    cpu_fed_parts: u64,
}

/// Formats one executor image of a memory serves: one depth format; colour
/// of one texel size, block-compressed of one class or not compressed.
/// Whether a texture of format `color` reads a depth surface of format `depth` (the title samples
/// rendered depth through a colour format of its size: R32_SFLOAT for 32-bit depth, R16_UNORM for
/// 16-bit).
fn depth_view_format(depth: vk::Format, color: vk::Format) -> bool {
    use vk::Format as F;
    match depth {
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => matches!(color, F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT),
        F::D16_UNORM | F::D16_UNORM_S8_UINT => matches!(color, F::R16_UNORM | F::R16_SFLOAT | F::D16_UNORM | F::D16_UNORM_S8_UINT),
        _ => false,
    }
}

/// `Reg::gpu_made`'s key of `key`: its memory (base, width, height) and kind of format (a
/// block-compressed family, else the bytes a texel). A texture the title streams later into
/// memory the GPU drew at, of that size but another kind, is not the GPU's: the reflection
/// probes' BC6H cubes over 256x256 RGBA8 targets' memory were made zeroed for the GPU's writes,
/// never filled, and read so, runs -224328 to -225244.
fn gpu_mem(key: &ImageKey) -> (u64, u32, u32, u32) {
    let (r, lo, hi) = (key.format.as_raw(), vk::Format::BC1_RGB_UNORM_BLOCK.as_raw(), vk::Format::BC7_SRGB_BLOCK.as_raw());
    let kind = if (lo..=hi).contains(&r) { 1000 + ((r - lo) / 2) as u32 } else { texel_size(key.format) };
    (key.base, key.width, key.height, kind)
}

fn same_class(a: vk::Format, b: vk::Format) -> bool {
    use crate::gpu::images::is_depth;
    if is_depth(a) || is_depth(b) {
        return a == b;
    }
    let bc = |f: vk::Format| {
        let r = f.as_raw();
        (vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()..=vk::Format::BC7_SRGB_BLOCK.as_raw()).contains(&r).then(|| (r - vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()) / 2)
    };
    match (bc(a), bc(b)) {
        (Some(x), Some(y)) => x == y,
        (None, None) => texel_size(a) != 0 && texel_size(a) == texel_size(b),
        _ => false,
    }
}

/// Alone mode: the textures asked of main's cache at each flip (`Reg::refresh_inner`) on a thread
/// of its own, main's cache hashing their parts and uploading those the title wrote: on the
/// executor's thread that was ~2.5-4 ms of each heavy flip (`refresh_us`, run -064532), with the
/// executor the frame's pace since the walk's records are written ahead. What main changes reaches
/// the executor at its next flip as before; its read-backs of main's textures wait for the
/// refresh's batch (`MAIN_TEX`).
/// `DS_NATIVE_ALONE_RETEX_THREAD=0`: on the executor's thread, as before 2026-11-30.
fn retex_thread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_RETEX_THREAD").ok().as_deref() != Some("0"))
}

/// The refresh's thread's hand-over: a flip's textures and main's frame then (`retex_thread`).
static RETEX_TX: std::sync::OnceLock<std::sync::mpsc::SyncSender<(Vec<[u32; 8]>, u64)>> = std::sync::OnceLock::new();

/// Main's textures' state kept in order between the refresh's thread and the executor's
/// read-backs of main's textures (`read_main_unlocked`: its source looked up, then copied, outside
/// main's lock): each holds this throughout.
static MAIN_TEX: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

/// Main's cache asked for each texture of `list` (its view made again where the title wrote its
/// texels), its uploads then waited for.
fn retex_ask(list: &[[u32; 8]], frame: u64) {
    let _order = MAIN_TEX.lock();
    // (In batches, main's image lock taken for each: held for the whole list (hundreds of
    // textures, each hashed in part), it kept the executor's flip waiting in `check_shared`
    // ~0.6-0.9 ms a flip at the level load, on the chain before the next frame's first group
    // (the profile -081213: 93% of the refresh's samples in that wait).)
    for batch in list.chunks(retex_batch()) {
        crate::gpu::images::with(|im| {
            for raw in batch {
                let _ = im.view_as(&Tsharp::decode(raw), false, frame, None);
            }
        });
    }
    crate::gpu::images::flush_uploads_wait();
}

/// The textures `retex_ask` asks of main's cache under one hold of its lock
/// (`DS_NATIVE_RETEX_BATCH=<n>`, 0: the whole list at once, as before 2026-12-04).
fn retex_batch() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *N.get_or_init(|| std::env::var("DS_NATIVE_RETEX_BATCH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8));
    if n == 0 { usize::MAX } else { n }
}

/// `DS_NATIVE_EXEC_ALIAS_LOG=1` (diagnosis): a program sampling an image while another image of
/// the executor's at the same base (another format class or size) was stored to by GPU work after
/// it: the sampled one never sees those stores (the images here do not share memory). Logged once
/// a pair, 300 at most.
fn alias_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_ALIAS_LOG").ok().as_deref() == Some("1"))
}

/// Alone mode: the bases of textures the title's streaming completed a chunk of since the last flip
/// (`engine::tex_chunk_hook`, right after its memcpy into the texture's memory): asked of main's
/// cache at the next flip whatever their turn (`Reg::refresh_inner`; NATIVE-DESIGN.md 8.4, the
/// textures streamed where the engine streams them). Bounded: past it the oldest are dropped.
static STREAMED_BASES: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());

/// A streamed texture chunk of the texture at guest address `base` is complete (the title's thread,
/// inside its streaming: cheap).
pub fn note_streamed(base: u64) {
    if !super::exec::alone() {
        return;
    }
    let mut g = STREAMED_BASES.lock();
    if g.len() >= 1 << 16 {
        g.remove(0);
    }
    g.push(base);
}

/// Flips between the note of a texture streamed into the GPU's memory and the end of the GPU's
/// claims there (`release_streamed`): past the title's frames in flight at the note.
const STREAM_RELEASE_AFTER: u64 = 8;

/// `DS_NATIVE_STREAM_RELEASE=0`: the GPU's claims on memory the title streams a texture into
/// kept (`release_streamed` never runs, as before 2026-12-11; for A/Bs).
fn stream_release_off() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_NATIVE_STREAM_RELEASE").ok().as_deref() == Some("0"))
}

/// Alone mode: textures asked of main's cache at every flip for this many flips after they were
/// made, beside the others' turns (`Reg::refresh_inner`): their streamed texels reach the executor
/// within a flip or two. `DS_NATIVE_RETEX_FRESH=<flips>` (0: in turn only, as before 2026-12-01).
fn retex_fresh() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_RETEX_FRESH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(100))
}

/// `DS_NATIVE_FILL_SCAN=1` (diagnosis): fills from main's cache scanned for NaN, infinities and
/// huge values in float formats (`sync_with`).
fn fill_scan() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_FILL_SCAN").ok().as_deref() == Some("1"))
}

/// NaN, infinite and huge (magnitude 4096 or more) values in a float format's bytes; zeros for
/// other formats.
fn float_scan(format: vk::Format, data: &[u8]) -> (u64, u64, u64) {
    let (mut nan, mut inf, mut huge) = (0u64, 0u64, 0u64);
    let half = |h: u16, nan: &mut u64, inf: &mut u64, huge: &mut u64| {
        let e = (h >> 10) & 0x1F;
        if e == 0x1F {
            if h & 0x3FF != 0 { *nan += 1 } else { *inf += 1 }
        } else if e >= 27 {
            *huge += 1;
        }
    };
    match format {
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16_SFLOAT => {
            for c in data.chunks_exact(2) {
                half(u16::from_le_bytes([c[0], c[1]]), &mut nan, &mut inf, &mut huge);
            }
        }
        vk::Format::R32G32B32A32_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32_SFLOAT => {
            for c in data.chunks_exact(4) {
                let x = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if x & 0x7F80_0000 == 0x7F80_0000 {
                    if x & 0x7F_FFFF != 0 { nan += 1 } else { inf += 1 }
                } else if f32::from_bits(x).abs() >= 4096.0 {
                    huge += 1;
                }
            }
        }
        vk::Format::B10G11R11_UFLOAT_PACK32 => {
            for c in data.chunks_exact(4) {
                let x = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                // (Red and green 11 bits, blue 10, each a 5-bit exponent over its mantissa.)
                for (v, m) in [(x & 0x7FF, 6), ((x >> 11) & 0x7FF, 6), ((x >> 22) & 0x3FF, 5)] {
                    let e = v >> m;
                    if e == 0x1F {
                        if v & ((1 << m) - 1) != 0 { nan += 1 } else { inf += 1 }
                    } else if e >= 27 {
                        huge += 1;
                    }
                }
            }
        }
        _ => {}
    }
    (nan, inf, huge)
}

/// `DS_NATIVE_ALONE_RETEX=0` (diagnosis): alone mode's textures asked of main's cache at their
/// first use only (`Reg::refresh_inner`).
fn alone_retex() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_RETEX").ok().as_deref() != Some("0"))
}

/// The programs whose images each use logs (`DS_NATIVE_EXEC_TRACE=<hash>,...`).
pub fn traced(h: u64) -> bool {
    static T: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    T.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE").unwrap_or_default().split([',', '+']).filter_map(|s| u64::from_str_radix(s.trim(), 16).ok()).collect()).contains(&h)
}

/// `DS_NATIVE_EXEC_TRACE_FROM=<flip>`: traced programs' images logged from that flip of the
/// executor's on (`prepare`); `native watchfrom` (control) sets it to the executor's next flip
/// (`WATCH_FROM`).
/// `DS_NATIVE_EXEC_TRACE_AT_NAN=1` (diagnosis): traced programs logged only from the flip after the
/// NaN watch first saw texels NaN in some of their channels (the exec's NaN watch sets it): their
/// inputs as the fog's first computed NaN appears, the traces' 400 dispatches not spent before.
pub static TRACE_ONSET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn trace_at_nan() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_AT_NAN").ok().as_deref() == Some("1"))
}

/// Whether the traces log at the title's flip `flip`: from `trace_from`, and with
/// `DS_NATIVE_EXEC_TRACE_AT_NAN=1` for 3 flips only (each traced use reads its images back).
pub fn trace_now(flip: u64) -> bool {
    let from = trace_from();
    flip >= from && (!trace_at_nan() || flip < from.saturating_add(3))
}

pub fn trace_from() -> u64 {
    if trace_at_nan() {
        let o = TRACE_ONSET.load(std::sync::atomic::Ordering::Relaxed);
        return if o == 0 { u64::MAX } else { o };
    }
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let w = WATCH_FROM.load(std::sync::atomic::Ordering::Relaxed);
    if w != 0 {
        return w;
    }
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The executor's flip `native watchfrom` asked the traces and the NaN watch to start at (0: their
/// switches' own).
pub static WATCH_FROM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lines `DS_NATIVE_EXEC_IMAGE_USERS` has written (at most 400, from `DS_NATIVE_EXEC_TRACE_FROM`).
static USERS_LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A block-compressed format (BC1-BC7): images of it cannot be cleared.
fn block_format(f: vk::Format) -> bool {
    (vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()..=vk::Format::BC7_SRGB_BLOCK.as_raw()).contains(&f.as_raw())
}

/// A block-compressed format's bytes a 4x4 block: 8 for BC1 and BC4, else 16.
fn bc_block_bytes(f: vk::Format) -> u32 {
    use vk::Format as F;
    match f {
        F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK | F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => 8,
        _ => 16,
    }
}

/// Whether main's cache holds an image of exactly `key` (its memory may be given back since).
fn main_holds(key: &ImageKey) -> bool {
    if super::tex::on() {
        return false;
    }
    crate::gpu::images::with(|im| im.keys_at(key.base).iter().any(|k| k.width == key.width && k.height == key.height && k.ty3d == key.ty3d && k.layers >= key.layers && same_class(k.format, key.format)))
}

/// Programs whose every bound image is logged at each use (`DS_NATIVE_EXEC_PROG_BINDS=<hash>+<hash>`,
/// `prepare`; diagnosis, the menu's unlit character preview, 2026-12-11).
fn prog_binds() -> &'static [u64] {
    static B: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    B.get_or_init(|| std::env::var("DS_NATIVE_EXEC_PROG_BINDS").unwrap_or_default().split(['+', ',']).filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect())
}

/// Lines `DS_NATIVE_EXEC_PROG_BINDS` has written (at most 600).
static BINDS_LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Image bases whose users are logged (`DS_NATIVE_EXEC_IMAGE_USERS`, `prepare`).
fn image_users() -> &'static [u64] {
    static B: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    B.get_or_init(|| std::env::var("DS_NATIVE_EXEC_IMAGE_USERS").unwrap_or_default().split(['+', ',']).filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect())
}

/// Images to dump at the checks whether or not the frame wrote them
/// (`DS_NATIVE_EXEC_DUMP_BASES=<hex base>+<hex base>...`, with
/// `DS_NATIVE_EXEC_DUMP_IMAGES=1`): a program's inputs beside its output.
fn dump_bases() -> &'static [u64] {
    static B: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    B.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DUMP_BASES").unwrap_or_default().split(['+', ',']).filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect())
}

/// The traced depth surface's comparison at the last check (the executor's
/// depth nearer than main's, farther, main's cleared, texels), for the depth
/// bisection (`exec::depth_bisect_on`).
static DEPTH_MEASURE: std::sync::Mutex<Option<(u64, u64, u64, u64)>> = std::sync::Mutex::new(None);

pub(super) fn take_depth_measure() -> Option<(u64, u64, u64, u64)> {
    DEPTH_MEASURE.lock().ok().and_then(|mut m| m.take())
}

/// Counts of the traced depth surface's texels (32-bit floats, reversed
/// depth: larger is nearer): (the executor's nearer, farther, main's zero, all).
fn depth_measure(mine: &[u8], theirs: &[u8]) -> (u64, u64, u64, u64) {
    let (mut nearer, mut farther, mut zero, mut n) = (0u64, 0u64, 0u64, 0u64);
    for (a, b) in mine.chunks_exact(4).zip(theirs.chunks_exact(4)) {
        let x = f32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64;
        let y = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
        n += 1;
        if y == 0.0 {
            zero += 1;
        }
        let tol = 1e-4 * y.abs() + 1e-7;
        if x > y + tol {
            nearer += 1;
        } else if x < y - tol {
            farther += 1;
        }
    }
    (nearer, farther, zero, n)
}

/// A check writes each differing image's first level, native and
/// translated, to the run's folder once (`DS_NATIVE_EXEC_DUMP_IMAGES=1`),
/// from the flip `DS_NATIVE_EXEC_DUMP_FROM` on (default 0: the loading
/// screens' checks find the scene's surfaces cleared).
/// `DS_NATIVE_EXEC_DUMP_SAMPLED=1` (diagnosis): frame dumps take the float images programs only
/// sample too (`Reg::prepare`).
fn dump_sampled() -> bool {
    dump_sampled_kind() > 0
}

/// A T# whose MAX_MIP names more levels than its extent's chain (down to 1x1, a volume's depth
/// counted): words 4-7 other data, never a resource's, as addrlib lays no resource out with more
/// (a slot its program samples only under a flag of its data that is off, beside the real T# of
/// the same memory in words 0-3). Multisampled T#s hold the sample count there instead.
/// A T# whose words 4-7 set bits the hardware reserves: word 4's top three (above BASE_ARRAY) or
/// word 5's bits 27-30 (between PRT_DEFAULT and the top bit). Other data, floats or pointers, read
/// from a table's entry its program does not index or a slot it samples only under a flag of its
/// data: every such T# of 2026-12-12's runs set one, the title's own leave them clear (word 5
/// 0x00700000). Multisampled T#s' words are laid out the same.
fn reserved_bits(raw: &[u32; 8]) -> bool {
    raw[4] & 0xE000_0000 != 0 || raw[5] & 0x7800_0000 != 0
}

fn levels_past_chain(t: &Tsharp) -> bool {
    if matches!(t.ty, 14 | 15) {
        return false;
    }
    let m = t.width.max(t.height).max(if t.ty == 10 { t.depth } else { 1 }).max(1);
    t.max_mip + 1 > 32 - m.leading_zeros()
}

/// `DS_NATIVE_EXEC_DUMP_SAMPLED`: 1 the float images a program only samples, 2 every colour image
/// (the luminance chain and the menus' captures among them).
fn dump_sampled_kind() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DUMP_SAMPLED").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `DS_NATIVE_EXEC_DUMP_LEVELS=1` (diagnosis): a frame dump writes every level of each image, not
/// only its first (`-L<level>.bin`).
fn dump_levels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DUMP_LEVELS").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_PROBE=<x0>,<x1>,<y0>,<y1>,<base>+<base>...` (diagnosis): in a dumped frame (`native
/// dumpframe`), the box [x0, x1) x [y0, y1) (fractions of the width and height) of the executor's
/// images at those bases (level 0, layer 0, every format held there) read after every draw and
/// dispatch, and each change written with the op that made it (`probe.txt` beside the dump): its
/// largest value, its texels over 30 and its NaN or infinite ones, its mean. A wait for the GPU
/// after each op: the frame takes seconds.
fn probe_cfg() -> Option<&'static (f32, f32, f32, f32, Vec<u64>)> {
    static V: std::sync::OnceLock<Option<(f32, f32, f32, f32, Vec<u64>)>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let s = std::env::var("DS_NATIVE_PROBE").ok()?;
        // (Colons as well as commas: the boot drivers split their variables at commas.)
        let v: Vec<&str> = s.split([',', ':']).collect();
        if v.len() != 5 {
            return None;
        }
        let f = |i: usize| v[i].trim().parse::<f32>().ok();
        let bases: Vec<u64> = v[4].split('+').filter_map(|b| u64::from_str_radix(b.trim().trim_start_matches("0x"), 16).ok()).collect();
        Some((f(0)?, f(1)?, f(2)?, f(3)?, bases)).filter(|c| !c.4.is_empty())
    })
    .as_ref()
}

/// `DS_NATIVE_SNAP=<base>+<base>...` (diagnosis, 2026-12-13: the opening lightning's colour
/// blocks): in a frame dump, after every op whose line names one of those bases with its format
/// and size (a draw's targets), the executor's image there copied on the GPU, with no wait for it
/// (`DS_NATIVE_PROBE` waits for the GPU after every op, which hides a race), the copies written
/// with the dump as `snap-<op>-<base>-<format>-<w>x<h>x1.bin` (at most 24 a dump).
fn snap_cfg() -> &'static [u64] {
    static V: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("DS_NATIVE_SNAP").ok().map(|s| s.split(['+', ',', ':']).filter_map(|b| u64::from_str_radix(b.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default()
    })
}

/// `DS_NATIVE_WATCH_INIT=<base>+<base>...` (diagnosis): how the executor's images at those bases
/// get contents other than the GPU's work, each with the title's flip: made (over main's memory,
/// with main's bytes as they stand, or its own), filled from main's cache (each piece's largest
/// value, texels over 30, NaN or infinite values, non-zero bytes), not filled (zeroed at a first
/// miss), given up for its own, promoted over main's memory.
pub(super) fn watch_init(base: u64) -> bool {
    static V: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| std::env::var("DS_NATIVE_WATCH_INIT").ok().map(|s| s.split(['+', ':', ',']).filter_map(|b| u64::from_str_radix(b.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default());
    !v.is_empty() && v.contains(&base)
}

/// `watch_init`'s summary of bytes of `format`: `probe_stats` and the share of non-zero bytes.
pub(super) fn watch_stats(format: vk::Format, data: &[u8]) -> String {
    let (max, hot, bad, mean) = probe_stats(format, data);
    let nz = data.iter().filter(|&&b| b != 0).count();
    format!("max {max:.3} hot {hot} nan/inf {bad} mean {mean:.4} non-zero bytes {:.1}%", 100.0 * nz as f64 / data.len().max(1) as f64)
}

/// A probed box's texels (`probe_cfg`): the largest finite value, the texels with a value over 30,
/// the NaN or infinite values, the mean of the finite ones (colour channels; integer formats as
/// numbers).
fn probe_stats(format: vk::Format, data: &[u8]) -> (f32, u32, u32, f32) {
    let (mut max, mut hot, mut bad, mut sum, mut n) = (0f32, 0u32, 0u32, 0f64, 0u64);
    let mut texel = |vals: &[f32]| {
        let mut h = false;
        for &x in vals {
            if !x.is_finite() {
                bad += 1;
                continue;
            }
            max = max.max(x.abs());
            h |= x.abs() > 30.0;
            sum += x as f64;
            n += 1;
        }
        hot += h as u32;
    };
    let half = |c: &[u8]| crate::gpu::images::half_to_f32(u16::from_le_bytes([c[0], c[1]]));
    let word = |c: &[u8]| u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    match format {
        vk::Format::R16G16B16A16_SFLOAT => data.chunks_exact(8).for_each(|c| texel(&[half(&c[0..]), half(&c[2..]), half(&c[4..])])),
        vk::Format::R16G16_SFLOAT => data.chunks_exact(4).for_each(|c| texel(&[half(&c[0..]), half(&c[2..])])),
        vk::Format::R16_SFLOAT => data.chunks_exact(2).for_each(|c| texel(&[half(c)])),
        vk::Format::R32G32B32A32_SFLOAT => data.chunks_exact(16).for_each(|c| texel(&[f32::from_bits(word(&c[0..])), f32::from_bits(word(&c[4..])), f32::from_bits(word(&c[8..]))])),
        vk::Format::R32G32_SFLOAT => data.chunks_exact(8).for_each(|c| texel(&[f32::from_bits(word(&c[0..])), f32::from_bits(word(&c[4..]))])),
        vk::Format::R32_SFLOAT | vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => data.chunks_exact(4).for_each(|c| texel(&[f32::from_bits(word(c))])),
        vk::Format::B10G11R11_UFLOAT_PACK32 => data.chunks_exact(4).for_each(|c| {
            let x = word(c);
            let f = |v: u32, m: u32| {
                let (e, mant) = (v >> m, v & ((1 << m) - 1));
                if e == 0x1F {
                    if mant != 0 { f32::NAN } else { f32::INFINITY }
                } else if e == 0 {
                    mant as f32 / (1 << m) as f32 * 2f32.powi(-14)
                } else {
                    (1.0 + mant as f32 / (1 << m) as f32) * 2f32.powi(e as i32 - 15)
                }
            };
            texel(&[f(x & 0x7FF, 6), f((x >> 11) & 0x7FF, 6), f((x >> 22) & 0x3FF, 5)])
        }),
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => data.chunks_exact(4).for_each(|c| texel(&[c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0])),
        vk::Format::R8G8_UNORM => data.chunks_exact(2).for_each(|c| texel(&[c[0] as f32 / 255.0, c[1] as f32 / 255.0])),
        vk::Format::R8_UNORM => data.iter().for_each(|&c| texel(&[c as f32 / 255.0])),
        vk::Format::R32_UINT => data.chunks_exact(4).for_each(|c| texel(&[word(c) as f32])),
        vk::Format::R32G32_UINT => data.chunks_exact(8).for_each(|c| texel(&[word(&c[0..]) as f32, word(&c[4..]) as f32])),
        _ => {}
    }
    (max, hot, bad, if n == 0 { 0.0 } else { (sum / n as f64) as f32 })
}

/// `DS_NATIVE_EXEC_BC_LOG=1` (diagnosis): block-compressed images sampled where uncompressed views
/// were stored, and uncompressed views stored over block-compressed images, logged (`prepare`).
/// Off by default: their scans over every image written and held, at every sampled and stored
/// handle, were ~3% of the executor's thread in heavy views (run -224612).
fn bc_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_BC_LOG").ok().as_deref() == Some("1"))
}

fn dump_images() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DUMP_IMAGES").ok().as_deref() == Some("1"))
        && crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) >= *FROM.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DUMP_FROM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The format of `class` a view of `f` takes (the shader's image variable
/// has that sampled type): the same layout as `f` where one exists.
fn class_format(f: vk::Format, class: NumClass) -> vk::Format {
    use vk::Format as F;
    let is_uint = |f: F| matches!(f, F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT | F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT | F::R32_UINT | F::R32G32_UINT | F::R32G32B32A32_UINT | F::A2B10G10R10_UINT_PACK32);
    let is_sint = |f: F| matches!(f, F::R8_SINT | F::R8G8_SINT | F::R8G8B8A8_SINT | F::R16_SINT | F::R16G16_SINT | F::R16G16B16A16_SINT | F::R32_SINT | F::R32G32_SINT | F::R32G32B32A32_SINT);
    let have = if is_uint(f) { NumClass::Uint } else if is_sint(f) { NumClass::Sint } else { NumClass::Float };
    if std::mem::discriminant(&have) == std::mem::discriminant(&class) {
        return f;
    }
    // (Each layout's three: float, uint, sint.)
    let fam: [(F, F, F); 11] = [
        (F::R8_UNORM, F::R8_UINT, F::R8_SINT),
        (F::R8G8_UNORM, F::R8G8_UINT, F::R8G8_SINT),
        (F::R8G8B8A8_UNORM, F::R8G8B8A8_UINT, F::R8G8B8A8_SINT),
        (F::R16_SFLOAT, F::R16_UINT, F::R16_SINT),
        (F::R16G16_SFLOAT, F::R16G16_UINT, F::R16G16_SINT),
        (F::R16G16B16A16_SFLOAT, F::R16G16B16A16_UINT, F::R16G16B16A16_SINT),
        (F::R32_SFLOAT, F::R32_UINT, F::R32_SINT),
        (F::R32G32_SFLOAT, F::R32G32_UINT, F::R32G32_SINT),
        (F::R32G32B32A32_SFLOAT, F::R32G32B32A32_UINT, F::R32G32B32A32_SINT),
        (F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_UINT_PACK32, F::R32_SINT),
        (F::B10G11R11_UFLOAT_PACK32, F::R32_UINT, F::R32_SINT),
    ];
    let float_of = |f: F| match f {
        F::R8_SRGB | F::R8_SNORM => F::R8_UNORM,
        F::R8G8_SRGB | F::R8G8_SNORM => F::R8G8_UNORM,
        F::R8G8B8A8_SRGB | F::R8G8B8A8_SNORM | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => F::R8G8B8A8_UNORM,
        F::R16_UNORM | F::R16_SNORM => F::R16_SFLOAT,
        F::R16G16_UNORM | F::R16G16_SNORM => F::R16G16_SFLOAT,
        F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM => F::R16G16B16A16_SFLOAT,
        x => x,
    };
    let g = float_of(f);
    for (fl, u, s) in fam {
        if g == fl || f == u || f == s {
            return match class {
                NumClass::Float => fl,
                NumClass::Uint => u,
                NumClass::Sint => s,
            };
        }
    }
    f
}

/// Storage views cannot be sRGB (main's `storage_format`).
/// A format's numeric class: integer formats are read and written as
/// integers (`IdRegistry::image`).
pub(super) fn natural_class(f: vk::Format) -> NumClass {
    use vk::Format as F;
    match f {
        F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT | F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT | F::R32_UINT | F::R32G32_UINT | F::R32G32B32A32_UINT | F::A2B10G10R10_UINT_PACK32 => NumClass::Uint,
        F::R8_SINT | F::R8G8_SINT | F::R8G8B8A8_SINT | F::R16_SINT | F::R16G16_SINT | F::R16G16B16A16_SINT | F::R32_SINT | F::R32G32_SINT | F::R32G32B32A32_SINT => NumClass::Sint,
        _ => NumClass::Float,
    }
}

fn storage_format(f: vk::Format) -> vk::Format {
    match f {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8_SRGB => vk::Format::R8G8_UNORM,
        vk::Format::R8_SRGB => vk::Format::R8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        x => x,
    }
}

/// New images filled from main's cache at once (`DS_NATIVE_EXEC_FIRST_FILL=1`);
/// else at the next held sync (a fill outside a hold holds main's image
/// cache and queue while main renders: the game crawled with draws on).
fn first_fills() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_FIRST_FILL").ok().as_deref() == Some("1"))
}

fn texel_size(f: vk::Format) -> u32 {
    crate::gpu::images::texel_bytes(f)
}

/// The bytes a texel of `f` takes in a level read or written whole: a
/// depth format's depth aspect, as main's readback gives it.
fn unit_of(f: vk::Format) -> u32 {
    match f {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 2,
        f if crate::gpu::images::is_depth(f) => 4,
        f => texel_size(f),
    }
}

impl Reg {
    pub(super) fn bench_dummy(&self, ty: i32, class: u8) -> Option<&NImage> {
        self.dummies.get(&(ty, true, class)).map(|p| &p.0)
    }

    /// The indices the title side's registry gave since the last call.
    pub fn register(&mut self, views: Vec<(u32, [u32; 8], View)>, samplers: Vec<(u32, [u32; 4], u8)>) {
        for (i, t, v) in views {
            let prev = self.t_insert(i, t, v);
            self.dense_set(i, t, v);
            // (An index the title's registry gave back and gave again, `shadow::IdRegistry::recycle`:
            // its view made again at its next use. The old view stays with its image's views, given
            // up with the image.)
            if let Some(p) = prev.filter(|p| *p != (t, v)) {
                let n = if v.mips || p.1.mips { MIP_VIEWS } else { 1 };
                for k in 0..n {
                    self.made.remove(&(i + k, v.storage as u32));
                    self.dummy_at.remove(&(i + k, v.storage));
                    self.unreadable_view.remove(&(i + k, v.storage as u32));
                }
                self.linger_drop(i, v.storage);
                self.stats.views_recycled += 1;
            }
        }
        for (i, s, c) in samplers {
            self.samplers.insert(i, (s, c));
        }
    }

    /// The image of a T# (made and first filled from main's cache when new).
    fn image_for(&mut self, ex: &mut Exec, raw: &[u32; 8]) -> Result<ImageKey, String> {
        let t = Tsharp::decode(raw);
        let key = Images::key_of(&t).ok_or_else(|| format!("T# format {} unsupported", t.format))?;
        // (No image for a T# whose base is not guest memory: `make_view`.)
        if !crate::gpu::cp::guest_readable(key.base, 4) && !main_holds(&key) {
            return Err(format!("T# base {:#x} outside guest memory", key.base));
        }
        self.cur_raw = Some(*raw);
        let k = self.resolve(ex, &key);
        self.cur_raw = None;
        k
    }

    /// The image of a key's memory: one image a class of format at a base
    /// (`covering`), made when there is none. The title gives one memory
    /// several keys (a layered surface's slices give a key each: the shadow
    /// atlas's draws gave five, each its own image, which their readers
    /// never saw).
    fn resolve(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<ImageKey, String> {
        let tf = self.title_flip;
        if let Some(k) = self.alias.get(key).copied() {
            if let Some(img) = self.images.get_mut(&k) {
                img.last = tf;
                self.used.insert(k);
                return Ok(k);
            }
        }
        let k = match self.covering(key).or_else(|| self.covering_fewer_levels(key)) {
            Some(k) => k,
            None => self.new_image(ex, key)?,
        };
        self.alias.insert(*key, k);
        self.layout_gen += 1;
        if let Some(img) = self.images.get_mut(&k) {
            img.last = tf;
        }
        self.used.insert(k);
        Ok(k)
    }

    /// At a held sync (the executor idle, main's queues idle): every image,
    /// view, attachment view and dummy released and the memory they took
    /// freed, then the images the frames since the last sync bound made
    /// again and filled from main's cache, the state a sync gives them. The
    /// executor's memory stays its working set instead of every image it
    /// ever made: ~6 GB after a tour, and main's own front end then ran out
    /// of video memory and its frames were damaged.
    /// (`DS_NATIVE_EXEC_KEEP_IMAGES=1`: every image kept and synced, as
    /// before.)
    /// The working set forgotten: the next `release_unused` keeps nothing (the executor sitting
    /// out frames for memory gives its images back).
    pub fn clear_used(&mut self) {
        self.used.clear();
    }

    /// Whether `note_frame_op` records this frame's operations (so their lines are worth making).
    pub fn frame_noting(&self) -> bool {
        ((self.frame_touched.is_some() && !super::exec::dump_rolling()) || frame_lists().is_some()) && self.frame_progs.len() < 200_000
    }

    /// A dispatch or draw of the frame being dumped (`native dumpframe`), for its `programs.txt`.
    pub fn note_frame_op(&mut self, line: impl FnOnce() -> String) {
        if ((self.frame_touched.is_some() && !super::exec::dump_rolling()) || frame_lists().is_some()) && self.frame_progs.len() < 200_000 {
            self.frame_progs.push(line());
        }
    }

    /// After a draw or dispatch of the frame being dumped (`DS_NATIVE_PROBE`): the probed boxes
    /// read, each change noted with the op (the last one `note_frame_op` took).
    pub fn probe_after(&mut self, ex: &mut Exec) {
        // (`DS_NATIVE_DUMP_AFTER=<hash>:0` records every frame: neither probes nor copies there.)
        if self.frame_touched.is_none() || super::exec::dump_rolling() {
            return;
        }
        let snap = snap_cfg();
        if !snap.is_empty() && self.snaps.len() < 24 {
            if let Some(line) = self.frame_progs.last() {
                let op = self.frame_progs.len() - 1;
                let keys: Vec<ImageKey> = self
                    .images
                    .keys()
                    .filter(|k| snap.contains(&k.base) && !block_format(k.format) && !crate::gpu::images::is_depth(k.format) && line.contains(&format!("{:#x} {:?} {}x{} ", k.base, k.format, k.width, k.height)))
                    .copied()
                    .collect();
                for k in keys {
                    if self.snaps.len() >= 24 {
                        break;
                    }
                    let made = {
                        let src = &self.images[&k].n;
                        let desc = ::native::exec::ImageDesc { levels: 1, ..src.desc };
                        ex.make_image(&desc).and_then(|dst| match ex.copy_blocks(src, &dst, 1, 1) {
                            Ok(()) => Ok(dst),
                            Err(e) => {
                                ex.retire_image(dst, Vec::new());
                                Err(e)
                            }
                        })
                    };
                    match made {
                        Ok(dst) => self.snaps.push((op, k, dst)),
                        Err(e) => self.probe_lines.push(format!("op {op}: no copy of {:#x} {:?} {}x{} ({e})", k.base, k.format, k.width, k.height)),
                    }
                }
            }
        }
        let Some((x0, x1, y0, y1, bases)) = probe_cfg() else { return };
        let mut keys: Vec<ImageKey> = self.images.keys().filter(|k| bases.contains(&k.base) && !block_format(k.format)).copied().collect();
        keys.sort_by_key(|k| (k.base, k.format.as_raw(), k.width, k.height));
        let boxes: Vec<(u32, u32, u32, u32)> = keys
            .iter()
            .map(|k| {
                let (w, h) = (k.width.max(1) as f32, k.height.max(1) as f32);
                let (bx, by) = ((x0 * w) as u32, (y0 * h) as u32);
                (bx, by, (((x1 - x0) * w) as u32).max(1), (((y1 - y0) * h) as u32).max(1))
            })
            .collect();
        let reqs: Vec<(&NImage, u32, u32, u32, u32, u32, u32, u32)> = keys.iter().zip(&boxes).map(|(k, b)| (&self.images[k].n, 0, 0, b.0, b.1, b.2, b.3, unit_of(k.format))).collect();
        let vals = match ex.read_boxes(&reqs) {
            Ok(v) => v,
            Err(e) => {
                self.probe_lines.push(format!("op {}: not read ({e})", self.frame_progs.len().saturating_sub(1)));
                return;
            }
        };
        let op = self.frame_progs.len().saturating_sub(1);
        let save = std::env::var("DS_NATIVE_PROBE_SAVE").ok().as_deref() == Some("1");
        for ((k, v), b) in keys.iter().zip(vals).zip(&boxes) {
            if self.probe_last.get(k) == Some(&v) {
                continue;
            }
            let first = !self.probe_last.contains_key(k);
            let (max, hot, bad, mean) = probe_stats(k.format, &v);
            self.probe_lines.push(format!("op {op} ({}){}: {:#x} {:?} {}x{}: max {max:.3} hot {hot} nan/inf {bad} mean {mean:.4}", self.frame_progs.last().map_or("-", |s| s.as_str()), if first { " first read" } else { "" }, k.base, k.format, k.width, k.height));
            if save && self.probe_saves.len() < 400 {
                self.probe_saves.push((format!("probe-{op:05}-{:x}-{:?}-{}x{}x1.bin", k.base, k.format, b.2, b.3), v.clone()));
            }
            self.probe_last.insert(*k, v);
        }
    }

    pub fn release_unused(&mut self, ex: &mut Exec) -> (u64, u64, u64) {
        if ex.has_picture_loans() {
            // The caller already waited for the executor, but a late
            // snapshot here may have submitted another read of an image.
            for img in self.images.values().chain(self.retired.iter()) {
                if let Err(e) = ex.before_picture_write(&img.n) {
                    crate::warn!("native present: keeping display images after failed handoff: {e}");
                    return (0, 0, 0);
                }
            }
            if ex.wait_idle().is_err() {
                return (0, 0, 0);
            }
        }
        if !self.pending_views.is_empty() {
            ::native::exec::views_ahead::wait(::native::exec::views_ahead::mark());
            self.views_collect(ex);
        }
        let keep: Vec<ImageKey> = self.used.drain().filter(|k| self.images.contains_key(k)).collect();
        let released = self.images.len() as u64;
        unsafe {
            let d = &ex.gpu.device;
            for v in self.views.drain(..) {
                d.destroy_image_view(v, None);
            }
            for (_, v) in self.att.drain() {
                d.destroy_image_view(v, None);
            }
            for (_, (n, v)) in self.dummies.drain() {
                d.destroy_image_view(v, None);
                d.destroy_image(n.image, None);
            }
            self.dummy_at.clear();
        }
        let mut pins: Vec<(u64, u64)> = Vec::new();
        // (The rounds of `Linger` end with the rest, their old images destroyed now as the others
        // are; their new views go with their images' own.)
        for l in std::mem::take(&mut self.lingering) {
            if let Some((n, views)) = l.img {
                for v in views {
                    unsafe { ex.gpu.device.destroy_image_view(v, None) };
                }
                ex.destroy_image_now(&n);
                pins.extend(n.pin);
            }
        }
        for (_, img) in self.images.drain() {
            self.layout_gen += 1;
            ex.destroy_image_now(&img.n);
            pins.extend(img.n.pin);
        }
        for img in self.retired.drain(..) {
            ex.destroy_image_now(&img.n);
            pins.extend(img.n.pin);
        }
        for p in pins {
            self.unpin(p, false);
        }
        self.view_users.clear();
        self.vc.alive.clear();
        self.idx_owner = Default::default();
        self.written_at.clear();
        self.carried.clear();
        self.write_flips.clear();
        self.zeroed_unread.clear();
        for (_, p) in self.paged.drain() {
            ex.drop_page(p);
        }
        self.paged_bytes = 0;
        self.paged_at.clear();
        ex.images.free(&ex.gpu.device);
        ex.images.bytes = 0;
        // (Samplers stay: views are made again as handles bind them.)
        self.made.retain(|&(_, kind), _| kind == 2);
        // (The images over main's memory are gone with the rest: their regions unpinned above.)
        self.shared.clear();
        self.at_base.clear();
        self.alias.clear();
        self.written.clear();
        self.write_gen.clear();
        self.fed.clear();
        self.layout_gen += 1;
        self.stats.released += released;
        let (mut n, mut bytes, mut failed) = (0u64, 0u64, 0u64);
        for k in keep {
            match self.resolve(ex, &k).and_then(|rk| self.sync_one(ex, &rk)) {
                Ok(b) => {
                    n += 1;
                    bytes += b;
                }
                Err(_) => failed += 1,
            }
            let _ = ex.wait_idle();
        }
        self.stats.remade += n;
        // (The next frames' own working set.)
        self.used.clear();
        self.written.clear();
        self.write_gen.clear();
        self.fed.clear();
        self.layout_gen += 1;
        (n, bytes, failed)
    }

    /// A depth target over memory a dispatch stored through a colour view of
    /// the same base and size since the target was last fed (the title
    /// builds its half-resolution depth with a compute shader, R32 float
    /// storage, then depth-tests particles against it as a D32 surface):
    /// the view's texels copied into the depth plane first, once a binding,
    /// as main's `depth_copies` does (images here do not share memory).
    pub fn feed_depth(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<(), String> {
        // (Asked again in the same flip with no image stored and no image made, retired, shared or
        // fed since, the answer stands: ~5 lookups by image key every draw were ~6% of the draws'
        // time at the level load, run -221505.)
        if self.feed_seen == Some((*key, self.stores, self.layout_gen, self.now)) {
            return Ok(());
        }
        let r = self.feed_depth_inner(ex, key);
        if r.is_ok() {
            self.feed_seen = Some((*key, self.stores, self.layout_gen, self.now));
        }
        r
    }

    fn feed_depth_inner(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<(), String> {
        let k = self.resolved(key);
        let k = if self.shared.contains_key(&k) { self.writable(ex, &k)? } else { k };
        let (feed, texel) = match k.format {
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => (vk::Format::R32_SFLOAT, 4),
            vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => (vk::Format::R16_UNORM, 2),
            _ => return Ok(()),
        };
        if k.ty3d || !self.images.contains_key(&k) {
            return Ok(());
        }
        let fed = self.fed.get(&k).copied().unwrap_or(0);
        let wg = &self.write_gen;
        let src = self.at_base.get(&k.base).and_then(|v| v.iter().filter(|o| !o.ty3d && o.width == k.width && o.height == k.height && same_class(o.format, feed) && wg.get(o).is_some_and(|&g| g > fed)).max_by_key(|o| wg[o]).copied());
        let Some(src) = src else { return Ok(()) };
        let g = self.write_gen[&src];
        self.used.insert(src);
        self.used.insert(k);
        let layers = k.layers.min(src.layers).max(1);
        let (s, d) = (&self.images[&src].n, &self.images[&k].n);
        ex.copy_through(s, d, layers, texel)?;
        self.fed.insert(k, g);
        self.last_drawn.insert(k, self.now);
        self.note_written(k);
        self.stats.feeds += 1;
        Ok(())
    }

    /// A depth target's stencil plane at `plane` belongs to the image of
    /// `key`: textures there sample its stencil aspect, as main samples a
    /// rendered stencil (an R8_UINT image of their own would never see the
    /// draws' stencil). Views made over the plane before are made again.
    pub fn note_stencil(&mut self, plane: u64, key: &ImageKey) {
        let k = self.resolved(key);
        if plane == 0 || self.stencil_of.get(&plane) == Some(&k) {
            return;
        }
        self.stencil_of.insert(plane, k);
        let stale: Vec<u32> = self.by_base.get(&plane).into_iter().flatten().filter(|e| !e.1).map(|e| e.0).collect();
        for i in stale {
            self.made.remove(&(i, 0));
        }
    }

    /// The image `key` resolved to (itself when it never did).
    pub fn resolved(&self, key: &ImageKey) -> ImageKey {
        self.alias.get(key).copied().unwrap_or(*key)
    }

    /// The largest image at the key's base that holds it: the same size and
    /// kind, a class of format `same_class`, enough layers and levels.
    fn covering(&self, key: &ImageKey) -> Option<ImageKey> {
        self.at_base.get(&key.base)?.iter().filter(|k| k.width == key.width && k.height == key.height && k.ty3d == key.ty3d && (if key.ty3d { k.layers == key.layers } else { k.layers >= key.layers }) && k.levels >= key.levels && (!key.cube || k.cube) && same_class(k.format, key.format)).max_by_key(|k| (k.layers, k.levels)).copied()
    }

    /// For a sampled view's key naming more levels than the image of its memory and extent: that
    /// image, the view clamped to the levels it has (`make_view`). MAX_MIP describes the resource,
    /// and a resource keeps its levels: a T# of the same memory and extent naming more holds other
    /// data in words 4-7, where its program samples it only under a flag of its data or not at all.
    /// Such keys made images of their own before 2026-12-12 and retired the image they covered:
    /// the menus' placeholder texture read from the title's heap, a 1280x720 image the GPU writes
    /// made again empty (NATIVE-FINDINGS.md 2026-12-12). Each such view is logged (the first 24,
    /// then at powers of two), its program and handle.
    fn covering_fewer_levels(&mut self, key: &ImageKey) -> Option<ImageKey> {
        if self.cur_raw.is_none() || self.for_write {
            return None;
        }
        let k = self.at_base.get(&key.base)?.iter().filter(|k| k.width == key.width && k.height == key.height && k.ty3d == key.ty3d && (if key.ty3d { k.layers == key.layers } else { k.layers >= key.layers }) && k.levels < key.levels && (!key.cube || k.cube) && same_class(k.format, key.format)).max_by_key(|k| (k.layers, k.levels)).copied()?;
        self.stats.fewer_levels += 1;
        let n = self.stats.fewer_levels;
        if n <= 24 || n.is_power_of_two() {
            let gpu = self.gpu_made.contains(&gpu_mem(&k)) || self.written.contains_key(&k);
            crate::info!("native exec: a view of program {:016x} (handle kind {}, entry {}) at flip {} names {} levels of {:#x} {}x{}x{} {:?}, whose image ({}) has {}: viewed with those ({n} so far), its T# {:08x?}", self.cur_writer, self.cur_handle.0, self.cur_handle.1, self.title_flip, key.levels, key.base, key.width, key.height, key.layers, key.format, if gpu { "the GPU's" } else { "a texture" }, k.levels, self.cur_raw.unwrap_or_default());
        }
        Some(k)
    }

    /// A new image for `key`'s memory, as large as the title has shown that
    /// memory (main's cache's images of it, else the registered T#s of it):
    /// later keys of other slices or levels then find it. Images of the
    /// memory it replaces are retired, and the views, attachments and keys
    /// of the base are made again over the images now there.
    fn new_image(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<ImageKey, String> {
        let (mut layers, mut levels) = (key.layers.max(1), key.levels.max(1));
        if !key.ty3d {
            let fits = |k: &ImageKey| k.width == key.width && k.height == key.height && !k.ty3d && same_class(k.format, key.format);
            let main: Vec<ImageKey> = if super::tex::on() { Vec::new() } else { crate::gpu::images::with(|im| im.keys_at(key.base)) };
            let mut from_main = false;
            for k in main.iter().filter(|k| fits(k)) {
                layers = layers.max(k.layers);
                levels = levels.max(k.levels);
                from_main = true;
            }
            // (A depth surface: the layers of a texture over it too, in its depth's colour format,
            // as the title samples rendered depth. The shadow atlas is drawn some layers at a time
            // and sampled as 1024x1024x80 R32_SFLOAT: made with the layers its first target named,
            // 6 or 16, the rest were missing, and alone mode's scene stood in shadow, run -140601.)
            let over = |k: &ImageKey| crate::gpu::images::is_depth(key.format) && k.width == key.width && k.height == key.height && !k.ty3d && depth_view_format(key.format, k.format);
            for k in main.iter().filter(|k| over(k)) {
                layers = layers.max(k.layers);
            }
            let mut fewer: Option<[u32; 8]> = None;
            for (_, (raw, _)) in self.ts_at(key.base) {
                let t = Tsharp::decode(raw);
                // (A T# of other data in words 4-7 grows nothing: `make_view`'s dummies.)
                if levels_past_chain(&t) || reserved_bits(raw) || (matches!(t.ty, 10 | 12 | 13 | 15) && t.base_array >= t.depth) {
                    continue;
                }
                if fewer.is_none() && t.base == key.base && t.max_mip + 1 < key.levels && Images::key_of(&t).is_some_and(|k| fits(&k)) {
                    fewer = Some(*raw);
                }
                if t.base == key.base {
                    if let Some(k) = Images::key_of(&t) {
                        if (!from_main && fits(&k)) || over(&k) {
                            layers = layers.max(k.layers);
                        }
                    }
                }
            }
            // (Diagnosis, the other order of `covering_fewer_levels`: a view's T# naming more levels
            // than another T# of the same memory and extent makes the image first. Logged, the first
            // 24: which of the two holds other data the T#s do not say.)
            if let (Some(other), Some(mine)) = (fewer, self.cur_raw.filter(|_| !self.for_write)) {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                    crate::info!("native exec: {:#x} {}x{}x{} {:?} made with {} levels for a view of program {:016x} (handle kind {}, entry {}) at flip {}, while another T# of it names {}: {:08x?} and {:08x?}", key.base, key.width, key.height, key.layers, key.format, key.levels, self.cur_writer, self.cur_handle.0, self.cur_handle.1, self.title_flip, Tsharp::decode(&other).max_mip + 1, mine, other);
                }
            }
        }
        // (A square array is keyed cube, so that a cube T# of its memory finds it, only where it can
        // be one (6n layers: made cube-compatible then) and main does not hold it as an array (with
        // native textures main holds none). Keyed
        // cube whatever its layers, main's arrays of 64-256 layers (the level's material arrays, the
        // shadow atlas) matched no image of main's to be made over: each was the executor's own
        // copy, refilled whole through host memory at every chunk the title streamed into it, ~1.6
        // s of the executor's thread from the arrival to the level load and ~1 GB of video memory
        // twice, run -010536. `DS_NATIVE_CUBE_GUESS=1`: that old keying.)
        let square = !key.ty3d && key.width == key.height && layers >= 6;
        let cube = key.cube
            || (square
                && (cube_guess()
                    || (layers % 6 == 0 && (super::tex::on() || !crate::gpu::images::with(|im| im.keys_at(key.base)).contains(&ImageKey { layers, levels, cube: false, ..*key })))));
        let grown = ImageKey { layers, levels, cube, ..*key };
        let d = ImageDesc { format: grown.format, width: grown.width, height: grown.height, layers, levels, ty3d: grown.ty3d, cube };
        // (Every frame drawn, `exec::shares_textures`: a texture main uploaded is an image over
        // main's memory of it: no copy, no fill. One the executor writes gets its own first,
        // `writable`.)
        // (Alone mode: main's cache makes no image on its own, nothing drawing through it: asked
        // for this texture from a T# of it the title registered, its uploads submitted and waited
        // for, so that it can be shared. Not for images the executor writes.)
        if super::exec::alone() && super::exec::shares_textures() && !self.no_share.contains(&grown) && !self.written.contains_key(&grown) {
            let raw = self.ts_at(key.base).filter(|(st, _)| !st).map(|(_, (r, _))| *r).find(|r| {
                let t = Tsharp::decode(r);
                t.base == key.base && Images::key_of(&t).is_some_and(|k| k.width == key.width && k.height == key.height && k.format == key.format)
            });
            if let Some(raw) = raw {
                let t = Tsharp::decode(&raw);
                let frame = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
                let made = crate::gpu::images::with(|im| im.view_as(&t, false, frame, None).is_ok());
                if made {
                    crate::gpu::images::flush_uploads_wait();
                    self.alone_ts.insert(grown, raw);
                }
                static LOADED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = LOADED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 10 || n.is_power_of_two() {
                    crate::info!("native exec: alone mode: texture {:#x} {}x{} {:?} asked of main's cache ({}; {} so far)", key.base, key.width, key.height, key.format, if made { "made" } else { "not made" }, n + 1);
                }
            }
        }
        let t_made = std::time::Instant::now();
        let shared_from = if super::exec::shares_textures() && !self.no_share.contains(&grown) { Some(self.share(ex, &grown, &d, false)) } else { None };
        let (n, share_at) = match shared_from {
            Some(Ok((n, at))) => (n, Some(at)),
            Some(Err(later)) => {
                if later {
                    self.share_later.push_back((grown, 0));
                }
                (self.make_new(ex, &grown, &d)?, None)
            }
            None => (self.make_new(ex, &grown, &d)?, None),
        };
        // (The hitch census, NATIVE-DESIGN.md 9 step 1: an image made at its first use.)
        crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Image, t_made, || format!("{:#x} {}x{}x{} {:?} ({} levels) made at flip {}", grown.base, grown.width, grown.height, grown.layers, grown.format, grown.levels, self.title_flip));
        // (Images of 32 MiB or more, in memory of their own, named: at the spot where the rainbow
        // fault came back, run -035022 held one more of them than -033446 and 2 GB more images.)
        if n.mem != ash::vk::DeviceMemory::null() && n.bytes >= 32 << 20 {
            static OWN_SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if OWN_SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                // (A 3D one with its T#'s words: the rainbow fault's walks each made one of a known
                // image's base, format and size with a depth of 257-7,310, NATIVE-FINDINGS.md
                // 2026-12-06.)
                let words = if grown.ty3d { self.cur_raw.map_or(String::new(), |r| format!(", its T# {r:08x?}")) } else { String::new() };
                crate::info!("native exec: an image in memory of its own: {:#x} {}x{}x{} {:?} ({} levels{}, {} MiB) made at flip {}{words}", grown.base, grown.width, grown.height, grown.layers, grown.format, grown.levels, if grown.ty3d { ", 3D" } else { "" }, n.bytes >> 20, self.title_flip);
            }
        }
        self.stats.images += 1;
        let base = key.base;
        let others = self.at_base.get(&base).cloned().unwrap_or_default();
        if !others.is_empty() {
            for o in others.iter().filter(|o| o.width == grown.width && o.height == grown.height && o.ty3d == grown.ty3d && same_class(o.format, grown.format) && o.layers <= grown.layers && o.levels <= grown.levels) {
                if let Some(img) = self.images.get(o) {
                    ex.before_picture_write(&img.n)?;
                }
                if let Some(img) = self.images.remove(o) {
                    self.retired.push(img);
                    self.stats.superseded += 1;
                    // (Which images a new key retires, and the program whose view asked: a T# of other
                    // data in words 4-7 retired the image of its memory, NATIVE-FINDINGS.md 2026-12-12.)
                    if self.stats.superseded <= 24 || self.stats.superseded.is_power_of_two() {
                        let gpu = self.gpu_made.contains(&gpu_mem(o)) || self.written.contains_key(o);
                        crate::info!("native exec: {:#x} {}x{}x{} {:?} ({} levels) retired at flip {} by {}x{}x{} ({} levels) for a view of program {:016x} (handle kind {}, entry {}; {}; {} so far){}", o.base, o.width, o.height, o.layers, o.format, o.levels, self.title_flip, grown.width, grown.height, grown.layers, grown.levels, self.cur_writer, self.cur_handle.0, self.cur_handle.1, if gpu { "the GPU's" } else { "a texture" }, self.stats.superseded, self.cur_raw.map_or(String::new(), |r| format!(", its T# {r:08x?}")));
                    }
                }
                self.tex_forget(o);
            }
            let images = &self.images;
            self.at_base.get_mut(&base).unwrap().retain(|o| images.contains_key(o));
        }
        if !others.is_empty() || crate::gpu::images::is_depth(grown.format) {
            // (Views of this memory made before it are made again: they read the image now here.)
            let (sampled, storage) = (&self.sampled, &self.storage);
            let at = |i: u32, st: u32| -> bool {
                let raw = match st {
                    0 => sampled.get(&i),
                    1 => storage.get(&i),
                    _ => None,
                };
                raw.is_some_and(|(r, _)| Tsharp::decode(r).base == base)
            };
            // (Those work the GPU has not finished may read keep their views until it is past
            // the flip their new ones are made at: `Linger`. The images they view live on.)
            let from = ex.pending_from().saturating_sub(1);
            let (lf, linger) = (&self.idx_flip, linger_on());
            let mut busy: Vec<(u32, bool)> = Vec::new();
            let before = self.made.len();
            self.made.retain(|&(i, st), _| {
                if !at(i, st) {
                    return true;
                }
                if linger && st < 2 && lf[st as usize].get(i as usize).is_some_and(|&f| f > 0 && f >= from) {
                    busy.push((i, st == 1));
                    return true;
                }
                false
            });
            self.stats.depth_remakes += (before - self.made.len()) as u64;
            if !busy.is_empty() {
                for &(i, st) in &busy {
                    self.linger_drop(i, st);
                }
                self.linger_begin(None, busy, "a new image of their memory");
            }
            self.att.retain(|(k, ..), _| k.base != base);
            self.alias.retain(|_, v| v.base != base);
        }
        self.images.insert(grown, Img { n, synced: false, last: self.title_flip, first: self.title_flip });
        self.layout_gen += 1;
        self.at_base.entry(base).or_default().push(grown);
        if watch_init(grown.base) {
            let what = if share_at.is_some() {
                let img = &self.images[&grown];
                let len = Exec::level_bytes(&img.n, 0, 1, unit_of(grown.format));
                match ex.read_level(&img.n, 0, 0, 1, len) {
                    Ok(b) => format!("over main's memory, its level 0 now: {}", watch_stats(grown.format, &b)),
                    Err(e) => format!("over main's memory (not read: {e})"),
                }
            } else {
                "the executor's own".to_string()
            };
            crate::info!("native exec: watch init: {:#x} {:?} {}x{}x{} ({} levels) made at title flip {} ({} superseded): {what}; main has at that address: {}", grown.base, grown.format, grown.width, grown.height, grown.layers, grown.levels, self.title_flip, others.len(), if super::own() { "nothing (native on its own)".to_string() } else { crate::gpu::images::with(|im| im.at_base_report(grown.base)) });
            // (The T#s registered over the base, their words and fields: the level count's source.)
            for (st, (raw, _)) in self.ts_at(base).take(8) {
                let t = Tsharp::decode(raw);
                crate::info!("native exec: watch init: {:#x} T# {} {:08x?}: {}x{} type {} levels {}..{} max_mip {} sw {} format {}", base, if st { "storage" } else { "sampled" }, raw, t.width, t.height, t.ty, t.base_level, t.last_level, t.max_mip, t.sw_mode, t.format);
            }
        }
        if let Some(at) = share_at {
            self.shared_insert(grown, at);
            self.stats.shared += 1;
            if self.stats.shared <= 4 {
                crate::info!("native exec: image {:#x} {}x{}x{} {:?} ({} levels) made over main's memory of it (shared, no fill)", grown.base, grown.width, grown.height, grown.layers, grown.format, grown.levels);
            }
            return Ok(grown);
        }
        if super::tex::on() {
            self.tex_new(ex, &grown);
            return Ok(grown);
        }
        if first_fills() && self.sync_one(ex, &grown).is_ok() {
            self.stats.first_syncs += 1;
        } else if super::exec::continuous() {
            // (Every frame drawn: filled now from main's cache, not at the next hold. The main
            // menu's highlight was missing from the native picture for 526 flips, from its
            // texture's first use to the next sync, NATIVE-FINDINGS 2026-11-28.)
            self.fill_now(ex, &grown);
        }
        Ok(grown)
    }

    /// A new image of `key` (`d`): sparse where it is a texture the title has not mapped all of
    /// (mips not streamed in), so that those parts take no video memory (`Exec::make_texture`;
    /// 1.8-2.7 GB of the textures' 3.3-4.6 GB on the 8 GB card's budget, NATIVE-FINDINGS.md
    /// 2026-12-06), else whole. Not one the GPU writes or may be given blocks or a page of
    /// (`for_gpu`, `feed_new`, `page_for`): those whole from the start. With `tex_less` a
    /// block-compressed texture of 512x512 or more is sparse, mapped all or not, and held
    /// without its top level.
    fn make_new(&mut self, ex: &mut Exec, key: &ImageKey, d: &ImageDesc) -> Result<NImage, String> {
        let can = super::tex::on()
            && ex.gpu.sparse_image
            && !key.ty3d
            && !crate::gpu::images::is_depth(key.format)
            && !self.for_gpu(key)
            && !self.block_srcs.contains_key(&key.base)
            && self.page_for(key).is_none();
        let less = can && ::native::exec::tex_less() && ex.gpu.min_lod && block_format(key.format) && key.width >= 512 && key.height >= 512 && key.levels >= 2;
        let sparse = can && self.tex_raw(key).and_then(|r| super::tex::Plan::of(key, &Tsharp::decode(&r)).ok()).is_some_and(|p| less || !super::tex::whole_mapped(key.base, &p));
        ex.make_texture(d, sparse, less)
    }

    /// An image of `key` (`d`) over main's memory of it (`Images::share_source`), main's
    /// allocation imported once: None when main has no such texture to share (the caller makes
    /// one of the executor's own then).
    /// (`quiet`: a try again, `promote`, not counted. Err(true): main may have one to share later.)
    fn share(&mut self, ex: &mut Exec, key: &ImageKey, d: &ImageDesc, quiet: bool) -> Result<(NImage, (u64, u64)), bool> {
        let src = match crate::gpu::images::with(|im| im.share_source(key)) {
            Ok(s) => s,
            Err(why) => {
                let later = why == "main has no image of that key" || why == "its memory is not exported";
                if !quiet {
                    *self.why.entry(format!("not shared: {why}")).or_insert(0) += 1;
                    self.stats.not_shared += 1;
                    if why == "main has no image of that key" && self.stats.not_shared <= 6 {
                        crate::info!("native exec: image {:#x} {}x{}x{} {:?} ({} levels{}) not shared: {why}; main has at that address: {}", key.base, key.width, key.height, key.layers, key.format, key.levels, if key.cube { ", cube" } else { "" }, crate::gpu::images::with(|im| im.at_base_report(key.base)));
                    }
                }
                return Err(later);
            }
        };
        let id = vk::Handle::as_raw(src.memory);
        let memory = match ex.imported(id) {
            Some(m) => m,
            None => {
                let h = match crate::gpu::images::export_handle(src.memory) {
                    Ok(h) => h,
                    Err(e) => {
                        self.share_fail(&e);
                        return Err(false);
                    }
                };
                let r = ex.import_memory(id, h, src.block_size, src.mem_type);
                unsafe { windows_sys::Win32::Foundation::CloseHandle(h as _) };
                match r {
                    Ok(m) => m,
                    Err(e) => {
                        self.share_fail(&e);
                        return Err(false);
                    }
                }
            }
        };
        match ex.make_image_over(d, src.flags, src.usage, &src.families, memory, src.offset, src.size) {
            Ok(mut n) => {
                // (Main's region held for as long as the image stands, given back once the
                // executor destroyed it, the GPU done with it (`release_pins`): given back at its
                // retirement, main could give the region to another texture while the work in
                // flight still read it.)
                crate::gpu::images::native_pin(id, src.offset);
                *self.pins_by_import.entry(id).or_insert(0) += 1;
                n.pin = Some((id, src.offset));
                Ok((n, (id, src.offset)))
            }
            Err(e) => {
                self.share_fail(&e);
                Err(false)
            }
        }
    }

    /// Every frame drawn, at a flip: images of the executor's own made before main had one to
    /// share (`share_later`), a few a flip, made over main's memory once it has (the executor's
    /// copy given back), unless the executor wrote them since. Each is tried at most 120 times.
    fn promote(&mut self, ex: &mut Exec) {
        let n = self.share_later.len().min(24);
        for _ in 0..n {
            let Some((k, tries)) = self.share_later.pop_front() else { break };
            if !self.images.contains_key(&k) || self.shared.contains_key(&k) || self.no_share.contains(&k) || self.written.contains_key(&k) || self.drawn.contains(&k) || self.fed.contains_key(&k) || self.stencil_of.values().any(|d| *d == k) {
                continue;
            }
            let d = self.images[&k].n.desc;
            match self.share(ex, &k, &d, true) {
                Ok((n, at)) => {
                    self.retire_one(ex, k, "its own copy made over main's");
                    self.images.insert(k, Img { n, synced: true, last: self.title_flip, first: self.title_flip });
                    self.layout_gen += 1;
                    self.at_base.entry(k.base).or_default().push(k);
                    self.shared_insert(k, at);
                    self.unfilled.remove(&k);
                    self.stats.promoted += 1;
                    if watch_init(k.base) {
                        crate::info!("native exec: watch init: {:#x} {:?} {}x{}x{} promoted over main's memory at title flip {}", k.base, k.format, k.width, k.height, k.layers, self.title_flip);
                    }
                    self.stats.shared += 1;
                }
                Err(true) if tries < 120 => self.share_later.push_back((k, tries + 1)),
                Err(_) => {}
            }
        }
    }

    fn share_fail(&mut self, e: &str) {
        self.stats.share_failed += 1;
        *self.why.entry(format!("share: {}", e.chars().take(48).collect::<String>())).or_insert(0) += 1;
        if self.stats.share_failed <= 8 {
            crate::info!("native exec: a texture not shared with main: {e}");
        }
    }

    /// The executor's own images (not over main's memory) in short: by what it did with them,
    /// and the largest.
    pub fn private_report(&self) -> String {
        let mut by: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
        let mut list: Vec<(u64, ImageKey, &'static str)> = Vec::new();
        let later: HashSet<ImageKey> = self.share_later.iter().map(|(k, _)| *k).collect();
        for (k, img) in &self.images {
            if img.n.shared {
                continue;
            }
            let kind = if self.last_drawn.contains_key(k) || self.drawn.contains(k) {
                "drawn to"
            } else if self.written.contains_key(k) {
                "stored to"
            } else if self.fed.contains_key(k) {
                "fed"
            } else if self.no_share.contains(k) {
                "written once"
            } else if later.contains(k) {
                "waiting to share"
            } else if self.unfilled.contains_key(k) {
                "unfilled"
            } else {
                "sampled only"
            };
            let e = by.entry(kind).or_insert((0, 0));
            e.0 += 1;
            e.1 += img.n.held_bytes();
            list.push((img.n.held_bytes(), *k, kind));
        }
        list.sort_by(|a, b| b.0.cmp(&a.0));
        format!(
            "by use: {}; the largest: {}",
            by.iter().map(|(k, (n, b))| format!("{k} {n} ({} MiB)", b >> 20)).collect::<Vec<_>>().join(", "),
            list.iter().take(10).map(|(b, k, kind)| format!("{:#x} {}x{}x{} {:?} {} levels {} MiB {kind}", k.base, k.width, k.height, k.layers, k.format, k.levels, b >> 20)).collect::<Vec<_>>().join("; ")
        )
    }

    /// Whether the image of `key` is made over main's memory (`share`).
    /// An image made over main's memory at `at` (memory, offset): that region pinned in main's
    /// cache while it stands (`gpu::images::native_pin`).
    fn shared_insert(&mut self, k: ImageKey, at: (u64, u64)) {
        if self.shared.insert(k, at).is_some() {
            self.layout_gen += 1;
        }
    }

    fn shared_remove(&mut self, k: &ImageKey) {
        if self.shared.remove(k).is_some() {
            self.layout_gen += 1;
        }
    }

    /// Main's regions held by images the executor destroyed since (`NImage::pin`) given back.
    fn release_pins(&mut self, ex: &mut Exec) {
        for p in ex.take_released_pins() {
            self.unpin(p, true);
        }
    }

    /// (`retired`: an image `retire_one` gave up, `gpu::images::native_pin_retired`.)
    fn unpin(&mut self, p: (u64, u64), retired: bool) {
        crate::gpu::images::native_unpin(p.0, p.1, retired);
        self.import_unheld(p.0);
    }

    fn import_unheld(&mut self, id: u64) {
        if let Some(n) = self.pins_by_import.get_mut(&id) {
            *n -= 1;
            if *n == 0 {
                self.pins_by_import.remove(&id);
            }
        }
    }

    pub fn is_shared(&self, key: &ImageKey) -> bool {
        self.shared.contains_key(key)
    }

    /// The image of `key` for the executor to write (a target, a storage view, a depth feed): an
    /// image over main's memory is given up first for one of the executor's own, filled from
    /// main's cache, its views made again at their next use: the executor never writes main's
    /// textures.
    pub fn writable(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<ImageKey, String> {
        // (Native textures: the image the GPU's from now on, never filled from guest memory again.)
        if super::tex::on() {
            self.invalidate_texture_preparation(key);
            if watch_init(key.base) && !self.gpu_made.contains(&gpu_mem(key)) {
                crate::info!("native exec: watch init: {:#x} {:?} {}x{}x{} written by the GPU from title flip {} on ({})", key.base, key.format, key.width, key.height, key.layers, self.title_flip, if self.ntex.contains_key(key) { "filled from guest memory before" } else { "not filled from guest memory" });
            }
            self.gpu_made.insert(gpu_mem(key));
            self.tex_forget(key);
            // (A sparse texture made whole: the GPU's writes to a part not bound would be lost.)
            if let Some(img) = self.images.get(key).filter(|i| i.n.sparse.is_some()) {
                ex.make_resident(&img.n)?;
            }
            return Ok(*key);
        }
        if !self.shared.contains_key(key) {
            return Ok(*key);
        }
        if watch_init(key.base) {
            crate::info!("native exec: watch init: {:#x} {:?} {}x{}x{} over main's memory is written by the executor at title flip {}: made its own", key.base, key.format, key.width, key.height, key.layers, self.title_flip);
        }
        self.retire_one(ex, *key, "written by the executor");
        self.no_share.insert(*key);
        self.stats.unshared += 1;
        if self.stats.unshared <= 200 {
            crate::info!("native exec: image {:#x} {}x{}x{} {:?} made over main's memory is written by the executor at title flip {}: made its own ({} so far)", key.base, key.width, key.height, key.layers, key.format, self.title_flip, self.stats.unshared);
        }
        self.resolve(ex, key)
    }

    /// `writable` for buffer stores that reach an image's texels (a fill kernel's): with native
    /// textures the image stays a texture, its memory getting the same stores (the executor's
    /// write-backs, which its checks follow).
    pub fn writable_texels(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<ImageKey, String> {
        if super::tex::on() {
            return Ok(*key);
        }
        self.writable(ex, key)
    }

    /// Whether a new image of `key` is the GPU's (`tex_new`): one made to be written, a depth image
    /// or one over a depth image's memory, one whose memory the executor wrote before, or one a
    /// registered storage T# writes.
    fn for_gpu(&self, key: &ImageKey) -> bool {
        if self.for_write || crate::gpu::images::is_depth(key.format) {
            return true;
        }
        // (The title streamed a texture into this memory since the GPU last wrote there: its
        // bytes are the texture's, `release_streamed`.)
        if self.streamed_over.contains(&key.base) {
            return false;
        }
        self.gpu_made.contains(&gpu_mem(key))
            || self.storage_writes(key)
            || self.at_base.get(&key.base).is_some_and(|v| v.iter().any(|o| crate::gpu::images::is_depth(o.format)))
    }

    /// Native textures: a new image filled from guest memory when it is a texture, else left
    /// zeroed for the GPU's writes (`make_image` zeroes all but block-compressed images: those
    /// zeroed here): one made to be written, a depth image or one over a depth image's memory,
    /// one whose memory the executor wrote before, or one a registered storage T# writes.
    fn tex_new(&mut self, ex: &mut Exec, key: &ImageKey) {
        let gpu = self.for_gpu(key);
        if let Some(at) = self.evicted_at.remove(key) {
            let age = self.now.saturating_sub(at);
            self.stats.remade_after[if age < 60 { 0 } else if age < 300 { 1 } else if age < 1_800 { 2 } else { 3 }] += 1;
            self.stats.remade_bytes += self.images.get(key).map_or(0, |i| i.n.bytes);
            if age < 300 {
                self.came_back.insert(*key, self.now);
                if self.came_back.len() > 65_536 {
                    let cut = self.now.saturating_sub(came_back_hold());
                    self.came_back.retain(|_, f| *f >= cut);
                }
            }
        }
        if gpu && watch_init(key.base) {
            crate::info!("native exec: watch init: {:#x} {:?} {}x{}x{} made zeroed for the GPU's writes at title flip {} (to be written {}, depth {}, written before {}, a storage T# {})", key.base, key.format, key.width, key.height, key.layers, self.title_flip, self.for_write, crate::gpu::images::is_depth(key.format), self.gpu_made.contains(&gpu_mem(key)), self.storage_writes(key));
        }
        // (A GPU image given back with its content in system memory: put back, the GPU's own. Made
        // again under its own key or under another over the same memory (another format of its
        // class, other levels or layers): giving it back took the aliases of the keys the title
        // samples it by, and the first of them to come back made it again zeroed, its content
        // never put back. The character's face, compressed on the GPU as BC7 and sampled under
        // another key, was given back at the title screen and came back black, runs -221052 to
        // -221815.)
        let page = self.page_for(key);
        if let Some(pk) = page {
            if let Some(mut p) = self.paged.remove(&pk) {
                self.paged_bytes -= p.bytes;
                self.paged_at.remove(&pk);
                let whole = pk == *key || (pk.levels >= key.levels && (key.ty3d || pk.layers >= key.layers));
                let r = match self.images.get(key) {
                    Some(img) => {
                        if pk != *key {
                            let (lv, ly) = (key.levels.max(1), if key.ty3d { u32::MAX } else { key.layers.max(1) });
                            p.regions.retain(|r| r.image_subresource.mip_level < lv);
                            for r in &mut p.regions {
                                r.image_subresource.layer_count = r.image_subresource.layer_count.min(ly);
                            }
                        }
                        // (A block-compressed image is made with its memory as it was: the levels
                        // or layers its page does not hold zeroed first.)
                        let zeroed = if !whole && block_format(key.format) { ex.zero_image(&img.n, false).map(|_| ()) } else { Ok(()) };
                        zeroed.and_then(|()| ex.page_in(&img.n, p))
                    }
                    None => {
                        ex.drop_page(p);
                        Err("no image".into())
                    }
                };
                match r {
                    Ok(()) => {
                        let n = ex.stats.paged_in;
                        if pk != *key {
                            self.paged_other += 1;
                            if self.paged_other <= 20 || self.paged_other.is_power_of_two() {
                                crate::info!("native exec: the GPU's image {:#x} {}x{}x{} {:?} ({} levels) made again at flip {} as {:?} {}x{}x{} ({} levels), its content put back from system memory{} ({} so far under another key)", pk.base, pk.width, pk.height, pk.layers, pk.format, pk.levels, self.now, key.format, key.width, key.height, key.layers, key.levels, if whole { "" } else { " for the levels and layers it held" }, self.paged_other);
                            }
                        } else if n <= 20 || n.is_power_of_two() {
                            crate::info!("native exec: the GPU's image {:#x} {}x{}x{} {:?} made again at flip {}, its content put back from system memory ({n} so far)", key.base, key.width, key.height, key.layers, key.format, self.now);
                        }
                        self.lost_gpu.remove(&(key.base, key.width, key.height));
                        self.gpu_made.insert(gpu_mem(key));
                        self.drawn.insert(*key);
                        self.carried.insert(*key);
                        // (Its content put back: fed again from here on, no fill.)
                        if gpu && whole {
                            self.feed_from_cpu(ex, key, false);
                        }
                        return;
                    }
                    Err(e) => *self.why.entry(format!("page in: {}", e.chars().take(60).collect::<String>())).or_insert(0) += 1,
                }
            }
        }
        // (A block-compressed image made where the GPU stored its blocks through an uncompressed
        // view: given them now, from the view or its content in system memory if it was given
        // back, as the flip's feed (`feed_blocks`) would have from the view itself. The view of
        // the character's face, compressed at the load, was given back before the face was first
        // drawn, and the face never got its blocks: black, run -222723.)
        if block_format(key.format) && !key.ty3d && self.feed_new(ex, key) {
            return;
        }
        if page.is_none() && gpu && !self.paged.is_empty() && self.paged.keys().any(|p| p.base == key.base) {
            // (Made again zeroed beside a page of its memory it cannot take: counted and its reads
            // watched, `zeroed_unread`, as a GPU image made again without its content.)
            self.paged_unfit += 1;
            if self.paged_unfit <= 20 || self.paged_unfit.is_power_of_two() {
                let there: Vec<String> = self.paged.keys().filter(|p| p.base == key.base).take(3).map(|p| format!("{:?} {}x{}x{} ({} levels{})", p.format, p.width, p.height, p.layers, p.levels, if self.block_srcs.get(&key.base).is_some_and(|v| v.contains(p)) { ", a block view" } else { "" })).collect();
                crate::info!("native exec: the GPU's image {:#x} {}x{}x{} {:?} ({} levels) made again zeroed at flip {} beside content of its memory in system memory it does not fit: {} ({} so far)", key.base, key.width, key.height, key.layers, key.format, key.levels, self.now, there.join(", "), self.paged_unfit);
            }
            self.zeroed_unread.insert(*key, self.now);
        }
        // (A GPU image given back, made again zeroed: its content lost unless the GPU writes it all
        // again before it is read, `keeps_content`.)
        if gpu && self.lost_gpu.remove(&(key.base, key.width, key.height)) {
            self.lost_gpu_remade += 1;
            if self.lost_gpu_remade <= 40 || self.lost_gpu_remade.is_power_of_two() {
                crate::info!("native exec: the GPU's image {:#x} {}x{}x{} {:?}, given back, made again zeroed at flip {} ({} so far)", key.base, key.width, key.height, key.layers, key.format, self.now, self.lost_gpu_remade);
            }
            self.zeroed_unread.insert(*key, self.now);
        }
        if gpu && self.feed_from_cpu(ex, key, true) {
            return;
        }
        // (A texture filled from guest memory where the GPU made images before, under another
        // size or format: guest memory holds none of the GPU's writes there. Logged, the first 40.)
        if !gpu && !self.streamed_over.contains(&key.base) && self.gpu_made.iter().any(|m| m.0 == key.base) {
            self.tex_over_gpu += 1;
            if self.tex_over_gpu <= 40 || self.tex_over_gpu.is_power_of_two() {
                let there: Vec<String> = self.gpu_made.iter().filter(|m| m.0 == key.base).take(4).map(|m| format!("{}x{} kind {}", m.1, m.2, m.3)).collect();
                let live: Vec<String> = self.at_base.get(&key.base).map(|v| v.iter().filter(|k| self.images.contains_key(k)).take(4).map(|k| format!("{:?} {}x{}x{}", k.format, k.width, k.height, k.layers)).collect()).unwrap_or_default();
                crate::info!("native exec: {:#x} {}x{}x{} {:?} ({} levels) made at flip {} as a texture filled from guest memory where the GPU made {} (live there: {}; paged there {}) ({} so far)", key.base, key.width, key.height, key.layers, key.format, key.levels, self.now, there.join(", "), if live.is_empty() { "none".into() } else { live.join(", ") }, self.paged.keys().filter(|p| p.base == key.base).count(), self.tex_over_gpu);
            }
        }
        let raw = if gpu { None } else { self.tex_raw(key) };
        // (A texture held without its top level, `tex_less`: its parts from its second level.)
        let low = u32::from(self.images.get(key).is_some_and(|i| i.n.top_left()));
        let planned = raw.ok_or_else(|| "no T# of it".to_string()).and_then(|r| super::tex::Plan::of(key, &Tsharp::decode(&r)).map(|p| (r, std::sync::Arc::new(p.from_level(low)))));
        let filled = planned.and_then(|(raw, plan)| {
            let region = super::watch::watch(key.base, plan.size).ok_or("its memory not watchable")?;
            let img = &self.images.get(key).ok_or("no image")?.n;
            let t_fill = std::time::Instant::now();
            let prepared = (super::tex::preparation_saw_hints()
                && (self.streamed_over.contains(&key.base) || !self.gpu_made.iter().any(|m| m.0 == key.base)))
                .then_some(&raw);
            let r = super::tex::first_fill(ex, img, key, &plan, region, prepared);
            crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Upload, t_fill, || format!("texture {:#x} {}x{}x{} {:?} filled at its first use at flip {}", key.base, key.width, key.height, key.layers, key.format, self.title_flip));
            match r {
                Ok(zeroed) => Ok((raw, plan, region, zeroed)),
                Err(e) => {
                    super::watch::unwatch(region);
                    Err(format!("not filled: {e}"))
                }
            }
        });
        match filled {
            Ok((raw, plan, region, zeroed)) => {
                if watch_init(key.base) {
                    crate::info!("native exec: watch init: {:#x} {:?} {}x{}x{} ({} levels) filled from guest memory at title flip {} as a texture", key.base, key.format, key.width, key.height, key.layers, key.levels, self.title_flip);
                }
                if let Some(img) = self.images.get_mut(key) {
                    img.synced = true;
                }
                self.ntex.insert(*key, super::tex::NTex { raw, plan, region, generation: super::tex::next_gen(), zeroed: std::sync::Arc::new(zeroed) });
            }
            Err(e) => {
                if block_format(key.format) {
                    if let Some(img) = self.images.get(key) {
                        let _ = ex.zero_image(&img.n, false);
                    }
                }
                if gpu {
                    super::tex::note_gpu_zeroed();
                } else {
                    super::tex::note_not_filled();
                    *self.why.entry(format!("native texture zeroed: {}", e.chars().take(60).collect::<String>())).or_insert(0) += 1;
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                        crate::info!("native exec: native texture {:#x} {}x{}x{} {:?} ({} levels{}) left zeroed: {e}", key.base, key.width, key.height, key.layers, key.format, key.levels, if key.ty3d { ", 3D" } else { "" });
                    }
                }
            }
        }
    }

    /// A depth image the title also samples as a texture (a sampled T# of its memory, its size, of
    /// a colour format that reads it, `depth_view_format`, no more layers): fed from guest memory
    /// as a texture is, the GPU's draws apart. On the PS5 the title's CPU writes land in the memory
    /// the GPU draws into, and a texture of it reads both. With `fill`, made zeroed now: filled
    /// whole first (no GPU image of its memory has drawn yet, or its content was lost), then the
    /// parts the CPU writes copied in by the textures' checks (`tex_tick`), parts it does not
    /// write never (the GPU's). Without, its content put back: only the checks. False when it is
    /// not such an image, the feed is off (`DS_NATIVE_DEPTH_FEED=0`) or it failed.
    /// (The local lights' shadow atlas, 1024x1024x80: shadow maps written by the CPU into layers
    /// the GPU never draws (11 and up at window 2's spot), which the lights' lookups read beside
    /// the drawn layers', the darker of the two taken. Made zeroed, those layers cast no shadow.
    /// Window 2's spot is as bright with the feed as without, NATIVE-FINDINGS.md 2026-12-09.)
    fn feed_from_cpu(&mut self, ex: &mut Exec, key: &ImageKey, fill: bool) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("DS_NATIVE_DEPTH_FEED").ok().as_deref() != Some("0")) {
            return false;
        }
        if !crate::gpu::images::is_depth(key.format) || key.ty3d || key.levels > 1 {
            return false;
        }
        let raw = self.ts_at(key.base).filter(|(st, _)| !st).map(|(_, (r, _))| *r).find(|r| {
            let t = Tsharp::decode(r);
            t.base == key.base && Images::key_of(&t).is_some_and(|k| k.width == key.width && k.height == key.height && !k.ty3d && k.layers <= key.layers && k.levels <= 1 && depth_view_format(key.format, k.format))
        });
        let Some(raw) = raw else { return false };
        let plan = match super::tex::Plan::of(key, &Tsharp::decode(&raw)) {
            Ok(p) => std::sync::Arc::new(p),
            Err(e) => {
                *self.why.entry(format!("depth feed: {}", e.chars().take(60).collect::<String>())).or_insert(0) += 1;
                return false;
            }
        };
        let Some(region) = super::watch::watch(key.base, plan.size) else { return false };
        let zeroed = if fill {
            let Some(img) = self.images.get(key) else {
                super::watch::unwatch(region);
                return false;
            };
            let t_fill = std::time::Instant::now();
            let prepared = (super::tex::preparation_saw_hints()
                && !self.gpu_written(key)
                && !self.gpu_made.iter().any(|m| m.0 == key.base)
                && !self.storage_writes(key)).then_some(&raw);
            let r = super::tex::first_fill(ex, &img.n, key, &plan, region, prepared);
            crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Upload, t_fill, || format!("depth image {:#x} {}x{}x{} {:?} filled from guest memory at flip {}", key.base, key.width, key.height, key.layers, key.format, self.title_flip));
            match r {
                Ok(z) => z,
                Err(e) => {
                    super::watch::unwatch(region);
                    *self.why.entry(format!("depth feed: {}", e.chars().take(60).collect::<String>())).or_insert(0) += 1;
                    return false;
                }
            }
        } else {
            Vec::new()
        };
        if let Some(old) = self.cpu_fed.remove(key) {
            super::watch::unwatch(old.region);
            self.ntex_forgot.push((*key, old.generation));
        }
        self.cpu_fed_made[usize::from(!fill)] += 1;
        let n = self.cpu_fed_made[0] + self.cpu_fed_made[1];
        if n <= 20 || n.is_power_of_two() {
            crate::info!("native exec: depth image {:#x} {}x{}x{} {:?} fed from guest memory at flip {} ({}; its T# {:?} {} layers; {n} so far)", key.base, key.width, key.height, key.layers, key.format, self.title_flip, if fill { "filled whole" } else { "its content put back, the checks only" }, Images::key_of(&Tsharp::decode(&raw)).map(|k| k.format), Images::key_of(&Tsharp::decode(&raw)).map_or(0, |k| k.layers));
        }
        self.cpu_fed.insert(*key, super::tex::NTex { raw, plan, region, generation: super::tex::next_gen(), zeroed: std::sync::Arc::new(zeroed) });
        true
    }

    /// Native textures: a registered T# of `key`'s memory to plan its fill by (the one being
    /// resolved first, else a sampled one of the same base, size and class of format).
    fn tex_raw(&self, key: &ImageKey) -> Option<[u32; 8]> {
        let fits = |r: &[u32; 8]| {
            let t = Tsharp::decode(r);
            t.base == key.base && Images::key_of(&t).is_some_and(|k| k.width == key.width && k.height == key.height && k.ty3d == key.ty3d && same_class(k.format, key.format))
        };
        if let Some(r) = self.cur_raw.filter(|r| fits(r)) {
            return Some(r);
        }
        self.ts_at(key.base).filter(|(st, _)| !st).map(|(_, (r, _))| *r).find(|r| fits(r))
    }

    /// Native textures: whether a storage T# the title registered writes `key`'s memory at level
    /// 0 (its size, or its blocks' for a block-compressed image): the GPU makes that image.
    fn storage_writes(&self, key: &ImageKey) -> bool {
        let block = block_format(key.format);
        self.ts_at(key.base).filter(|(st, _)| *st).any(|(_, (r, _))| {
            let t = Tsharp::decode(r);
            if t.base != key.base || t.base_level != 0 {
                return false;
            }
            // (Of its kind of format too: the storage T# of a 256x256 RGBA8 target, registered
            // still, made the reflection probes' BC6H cubes the title streamed later into that
            // memory the GPU's, zeroed, never filled, run -230357.)
            let Some(k) = Images::key_of(&t) else { return false };
            (t.width == key.width && t.height == key.height && same_class(k.format, key.format)) || (block && t.width == key.width.div_ceil(4) && t.height == key.height.div_ceil(4) && texel_size(k.format) == bc_block_bytes(key.format))
        })
    }

    /// The title streamed a texture into `b`, the GPU's memory before (`tex_tick`): the GPU's
    /// claims there end. The blocks its stores left there for block-compressed images and its
    /// images' content kept in system memory are dropped, its marks of that memory as its own
    /// cleared, and the images there native does not fill from guest memory given up: made again
    /// at their next use, a texture filled from guest memory (`for_gpu`, `streamed_over`), until
    /// the GPU writes there again (`note_written`).
    fn release_streamed(&mut self, ex: &mut Exec, b: u64) {
        self.block_srcs.remove(&b);
        let pk: Vec<ImageKey> = self.paged.keys().filter(|p| p.base == b).copied().collect();
        for p in pk {
            if let Some(pg) = self.paged.remove(&p) {
                self.paged_bytes -= pg.bytes;
                self.paged_at.remove(&p);
                ex.drop_page(pg);
            }
        }
        self.gpu_made.retain(|m| m.0 != b);
        self.lost_gpu.retain(|m| m.0 != b);
        let gone: Vec<ImageKey> = self.at_base.get(&b).map(|v| v.iter().filter(|k| self.images.contains_key(k) && !self.ntex.contains_key(k) && !self.cpu_fed.contains_key(k)).copied().collect()).unwrap_or_default();
        for k in &gone {
            self.drawn.remove(k);
            self.write_gen.remove(k);
            self.last_drawn.remove(k);
            self.fed.remove(k);
            self.written.remove(k);
            self.unfilled.remove(k);
            self.retire_one(ex, *k, "the title streamed a texture into its memory");
        }
        self.streamed_over.insert(b);
        self.streamed_released.0 += 1;
        self.streamed_released.1 += gone.len() as u64;
        let n = self.streamed_released.0;
        if n <= 40 || n.is_power_of_two() {
            let names: Vec<String> = gone.iter().take(4).map(|k| format!("{:?} {}x{}x{}", k.format, k.width, k.height, k.layers)).collect();
            crate::info!("native exec: {b:#x}: the title streamed a texture into the GPU's memory there: its claims ended at flip {} ({} images given up: {}; {n} bases so far, {} images)", self.now, gone.len(), names.join(", "), self.streamed_released.1);
        }
    }

    /// Native textures: `k` no longer filled from guest memory (retired, or the GPU's now).
    fn tex_forget(&mut self, k: &ImageKey) {
        if let Some(n) = self.ntex.remove(k) {
            super::watch::unwatch(n.region);
            self.ntex_forgot.push((*k, n.generation));
        }
    }

    /// A fed depth image (`feed_from_cpu`) given up: no longer fed.
    fn depth_forget(&mut self, k: &ImageKey) {
        if let Some(n) = self.cpu_fed.remove(k) {
            super::watch::unwatch(n.region);
            self.ntex_forgot.push((*k, n.generation));
        }
    }

    /// Native textures, at a flip: the checking thread's changed parts copied in, then the next
    /// textures handed to it (`super::tex`): those bound in the last `RETEX_RECENT` title flips in
    /// turns of `DS_NATIVE_ALONE_RETEX_EVERY` (4), and at every flip the new ones (`retex_fresh`)
    /// and those the title's streaming completed a chunk of (`note_streamed`).
    fn tex_tick(&mut self, ex: &mut Exec) {
        // First-fill speculation ages out independently. Refresh results continue to use
        // the live image generation and its existing dirty union.
        super::tex::expire_prepared();
        for r in super::tex::take_ready() {
            let (Some(n), Some(img)) = (self.ntex.get(&r.key).or_else(|| self.cpu_fed.get(&r.key)), self.images.get(&r.key)) else { continue };
            if n.generation != r.generation {
                continue;
            }
            if self.cpu_fed.contains_key(&r.key) {
                self.cpu_fed_parts += r.parts_len() as u64;
            }
            let t_apply = std::time::Instant::now();
            let applied = super::tex::apply(ex, &img.n, &n.plan, &r);
            crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Upload, t_apply, || format!("texture {:#x} {}x{}x{} {:?}: its changed parts copied in", r.key.base, r.key.width, r.key.height, r.key.layers, r.key.format));
            if let Err(e) = applied {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                    crate::warn!("native exec: native texture {:#x} {}x{}x{} {:?}: its changed parts not copied in: {e}", r.key.base, r.key.width, r.key.height, r.key.layers, r.key.format);
                }
            }
        }
        static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let every = (*EVERY.get_or_init(|| std::env::var("DS_NATIVE_ALONE_RETEX_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(4))).max(1);
        self.ntex_turn = self.ntex_turn.wrapping_add(1);
        let phase = self.ntex_turn % every;
        let (tf, fresh) = (self.title_flip, retex_fresh());
        let streamed: HashSet<u64> = std::mem::take(&mut *STREAMED_BASES.lock()).into_iter().collect();
        if !streamed.is_empty() {
            self.stats.streamed_notes += streamed.len() as u64;
            self.stats.streamed_known += self.ntex.keys().filter(|k| streamed.contains(&k.base)).count() as u64;
            // (A texture streamed into memory where the GPU holds images, or held them, that
            // native does not fill from guest memory: the title gave that memory to the texture,
            // so the GPU's claims on it end once the executor has passed the title's frames in
            // flight, `release_streamed`. Before 2026-12-11 such a texture kept the GPU's old
            // content there: blocks the GPU had compressed, or a target's content put back from
            // system memory (the user's green floor after a reload through the title).)
            let claimed_bases: HashSet<u64> = self.gpu_made.iter().map(|m| m.0).chain(self.paged.keys().map(|p| p.base)).chain(self.block_srcs.keys().copied()).filter(|b| streamed.contains(b)).collect();
            for b in &streamed {
                let held = claimed_bases.contains(b) || self.at_base.get(b).is_some_and(|v| v.iter().any(|k| self.images.contains_key(k) && !self.ntex.contains_key(k) && !self.cpu_fed.contains_key(k)));
                if held && !stream_release_off() && !self.stream_release.iter().any(|(x, _)| x == b) {
                    self.stream_release.push((*b, self.now));
                }
            }
        }
        if !self.stream_release.is_empty() {
            let now = self.now;
            let due: Vec<u64> = self.stream_release.iter().filter(|(_, at)| now >= at + STREAM_RELEASE_AFTER).map(|(b, _)| *b).collect();
            if !due.is_empty() {
                self.stream_release.retain(|(_, at)| now < at + STREAM_RELEASE_AFTER);
                for b in due {
                    self.release_streamed(ex, b);
                }
            }
        }
        let images = &self.images;
        let jobs: Vec<super::tex::Job> = self
            .ntex
            .iter()
            .chain(self.cpu_fed.iter())
            .enumerate()
            .filter_map(|(i, (k, n))| {
                let img = images.get(k)?;
                let due = (tf.saturating_sub(img.last) <= RETEX_RECENT && i % every == phase) || tf.saturating_sub(img.first) <= fresh || streamed.contains(&k.base);
                due.then(|| super::tex::Job { key: *k, generation: n.generation, base: k.base, plan: n.plan.clone(), region: n.region, zeroed: n.zeroed.clone() })
            })
            .collect();
        let forget = std::mem::take(&mut self.ntex_forgot);
        if jobs.is_empty() && forget.is_empty() {
            return;
        }
        // (The thread still on the last batch: these again at the next flip.)
        if let Err(forget) = super::tex::send(jobs, forget) {
            self.ntex_forgot = forget;
            self.ntex_turn = self.ntex_turn.wrapping_sub(1);
        }
    }

    /// Image `k` given up: retired once the GPU is past the work recorded so far, the heap
    /// indices and attachment views over it made again at their next use. Its bytes, if any.
    /// (`why`: logged for an image over main's memory.)
    fn retire_one(&mut self, ex: &mut Exec, k: ImageKey, why: &str) -> Option<u64> {
        // (Its views made ahead not yet collected: waited for, so that they go with it.)
        if let Some(&n) = self.pending_by_key.get(&k) {
            ::native::exec::views_ahead::wait(n);
            self.views_collect(ex);
        }
        if ex.has_picture_loans() {
            ex.before_picture_write(&self.images.get(&k)?.n).ok()?;
        }
        let img = self.images.remove(&k)?;
        self.layout_gen += 1;
        self.written_at.remove(&k);
        self.zeroed_unread.remove(&k);
        self.carried.remove(&k);
        self.write_flips.remove(&k);
        self.shared_remove(&k);
        self.tex_forget(&k);
        self.depth_forget(&k);
        if let Some(p) = img.n.pin {
            crate::gpu::images::native_pin_retired(p.0, p.1);
            self.stats.share_retired += 1;
            let n = self.stats.share_retired;
            if n <= 60 || n % 500 == 0 {
                crate::info!("native exec: image {:#x} {}x{}x{} {:?} over main's memory (region {:#x}+{:#x}) retired at title flip {} ({why}; {n} so far)", k.base, k.width, k.height, k.layers, k.format, p.0, p.1, self.title_flip);
            }
        }
        let users = self.view_users.remove(&k).unwrap_or_default();
        let raw = vk::Handle::as_raw(img.n.image);
        // (Its indices that work the GPU has not finished may read: kept holding its views, and it
        // kept with them, until the GPU is past the flip their new views are made at, `Linger`.
        // An index whose new view waits in a round already, this image's, goes the old way.)
        let from = ex.pending_from().saturating_sub(1);
        let mut busy = false;
        for &(i, st, _) in &users {
            if self.idx_owner[st as usize].get(i as usize) != Some(&Some(k)) {
                continue;
            }
            if self.linger_drop(i, st) {
                continue;
            }
            busy |= linger_on() && self.idx_flip[st as usize].get(i as usize).is_some_and(|&f| f > 0 && f >= from);
        }
        let mut views = Vec::new();
        let mut slots = Vec::new();
        for (i, st, vs) in users {
            // (An index holding another image's view now keeps it, `idx_owner`.)
            if let Some(o) = self.idx_owner[st as usize].get_mut(i as usize).filter(|o| **o == Some(k)) {
                *o = None;
                if busy {
                    slots.push((i, st));
                } else {
                    self.made.remove(&(i, st as u32));
                }
            }
            views.extend(vs);
        }
        let att: Vec<(ImageKey, i32, u32, u32)> = self.att.keys().filter(|a| a.0 == k).copied().collect();
        for a in att {
            if let Some(v) = self.att.remove(&a) {
                views.push(v);
            }
        }
        views.sort_unstable_by_key(|v| vk::Handle::as_raw(*v));
        views.dedup();
        self.alias.retain(|_, v| *v != k);
        if let Some(v) = self.at_base.get_mut(&k.base) {
            v.retain(|x| *x != k);
        }
        self.seqs.remove(&k);
        self.used.remove(&k);
        let gone: HashSet<vk::ImageView> = views.iter().copied().collect();
        self.views.retain(|v| !gone.contains(v));
        let bytes = img.n.held_bytes();
        if view_census() {
            self.vc.alive.remove(&vk::Handle::as_raw(img.n.image));
        }
        // (Indices it no longer owns whose heap entry still holds its view, a draw free to use them
        // as they are: a round of `Linger` begun by a new image of their memory moved their owner
        // and holds no image, their new views written at its end. Destroyed now, work recorded
        // before that end would read a destroyed view: it is kept until none is left, the review
        // of 2026-12-12.)
        let held: Vec<(u32, bool)> = if self.lingering.is_empty() {
            Vec::new()
        } else {
            let mut h: Vec<(u32, bool)> = Vec::new();
            for l in &self.lingering {
                for &(i, st) in &l.all {
                    if self.slot_img[st as usize].get(i as usize) == Some(&raw) && self.made.is_ok(i, st as u32) && !h.contains(&(i, st)) {
                        h.push((i, st));
                    }
                }
            }
            h
        };
        if !held.is_empty() {
            self.stats.linger_held += 1;
            let n = self.stats.linger_held;
            if n <= 20 || n.is_power_of_two() {
                crate::info!("native exec: image {:#x} {}x{}x{} {:?} given up at flip {} kept until {} heap indices whose new views wait in another round no longer hold its view (the first {:?}; {why}; {n} so far)", k.base, k.width, k.height, k.layers, k.format, self.now, held.len(), held.first());
            }
        }
        if busy && !slots.is_empty() {
            self.linger_begin(Some((img.n, views)), slots, why);
            if let Some(l) = self.lingering.last_mut() {
                for x in held {
                    if !l.all.contains(&x) {
                        l.all.push(x);
                    }
                }
            }
        } else if !held.is_empty() {
            self.lingering.push(Linger { img: Some((img.n, views)), slots: Vec::new(), all: held, writes: Vec::new(), owners: Vec::new(), at: Some(self.now), began: self.now });
        } else {
            ex.retire_image(img.n, views);
        }
        Some(bytes)
    }

    /// A round of `Linger` begun for `slots` (`img`: the image given up, kept until its end).
    fn linger_begin(&mut self, img: Option<(NImage, Vec<vk::ImageView>)>, slots: Vec<(u32, bool)>, why: &str) {
        self.stats.lingered += 1;
        let n = self.stats.lingered;
        if n <= 20 || n.is_power_of_two() {
            crate::info!("native exec: {} heap indices (the first {:?}) kept on their views at flip {} until the GPU is past the work that may read them ({why}; {n} rounds so far, {} indices moved, {} not written)", slots.len(), slots.first(), self.now, self.stats.linger_moved, self.stats.linger_skipped);
        }
        let all = slots.clone();
        self.lingering.push(Linger { img, slots, all, writes: Vec::new(), owners: Vec::new(), at: None, began: self.now });
    }

    /// Index `i`'s new view waiting in a round dropped (its image given up, or the index given to
    /// another T#): whether one was.
    fn linger_drop(&mut self, i: u32, st: bool) -> bool {
        let mut dropped = false;
        for l in &mut self.lingering {
            if let Some(p) = l.owners.iter().position(|o| o.0 == i && o.1 == st) {
                let n = l.owners.remove(p).3;
                let binding = if st { HEAP_STORAGE } else { HEAP_SAMPLED };
                l.writes.retain(|w| !(w.0 == binding && w.1 >= i && w.1 < i + n));
                dropped = true;
            }
            l.slots.retain(|s| *s != (i, st));
        }
        dropped
    }

    /// Every frame drawn, at a flip: the rounds of `Linger`. A new one's indices get the views of
    /// their new images made (their images made and filled now), held from the heap; once the GPU
    /// is past the flip after, the views are written and the old image retired.
    fn linger_tick(&mut self, ex: &mut Exec) {
        if self.lingering.is_empty() {
            return;
        }
        let from = ex.pending_from();
        let mut k = 0;
        while k < self.lingering.len() {
            match self.lingering[k].at {
                None => {
                    let slots = self.lingering[k].slots.clone();
                    let (mut writes, mut owners) = (Vec::new(), Vec::new());
                    for (i, st) in slots {
                        self.made.remove(&(i, st as u32));
                        self.defer_writes = Some(Vec::new());
                        self.cur_handle = (0, 0);
                        let r = self.ensure_view(ex, i, st);
                        let w = self.defer_writes.take().unwrap_or_default();
                        let owner = self.idx_owner[st as usize].get(i as usize).copied().flatten();
                        match (r, owner) {
                            (Ok(()), Some(o)) if !w.is_empty() => {
                                let n = w.len() as u32;
                                writes.extend(w);
                                owners.push((i, st, o, n));
                            }
                            // (A dummy or no view: its own write went to the heap, made now.)
                            _ => {}
                        }
                    }
                    let l = &mut self.lingering[k];
                    l.writes = writes;
                    l.owners = owners;
                    l.at = Some(self.now);
                    k += 1;
                }
                Some(at) if from > at + 1 => {
                    let l = self.lingering.swap_remove(k);
                    for &(i, st, o, n) in &l.owners {
                        let binding = if st { HEAP_STORAGE } else { HEAP_SAMPLED };
                        if self.idx_owner[st as usize].get(i as usize) == Some(&Some(o)) && self.made.is_ok(i, st as u32) {
                            for w in l.writes.iter().filter(|w| w.0 == binding && w.1 >= i && w.1 < i + n) {
                                ex.heap_put_ordered(w.0, w.1, w.2, vk::Sampler::null());
                            }
                            if let Some(img) = self.images.get(&o) {
                                let v = &mut self.slot_img[st as usize];
                                if v.len() > i as usize {
                                    v[i as usize] = vk::Handle::as_raw(img.n.image);
                                }
                            }
                            self.stats.linger_moved += 1;
                        } else {
                            self.stats.linger_skipped += 1;
                        }
                    }
                    // (An index it began with that still holds the old image's view, and that a draw
                    // may use as it is: its new view waits in another round, the old image with it.)
                    let still = l.img.as_ref().is_some_and(|(n, _)| {
                        let raw = vk::Handle::as_raw(n.image);
                        l.all.iter().any(|&(i, st)| self.slot_img[st as usize].get(i as usize) == Some(&raw) && self.made.is_ok(i, st as u32))
                    });
                    if still && self.now < l.began + 600 {
                        self.lingering.push(Linger { writes: Vec::new(), owners: Vec::new(), slots: Vec::new(), at: Some(self.now), ..l });
                        continue;
                    }
                    if let Some((n, views)) = l.img {
                        ex.retire_image(n, views);
                    }
                }
                Some(_) => k += 1,
            }
        }
    }

    /// Every frame drawn, at a flip: the images over main's memory at the bases main changed
    /// (`bases`, `all`: every one) checked against main's images now; one whose image main
    /// dropped or moved is given up (made again at its next use), and imports of memory main
    /// freed are given back a few flips later.
    fn check_shared(&mut self, ex: &mut Exec, bases: &[u64], all: bool) {
        let freed = crate::gpu::slab::take_freed();
        if self.shared.is_empty() && freed.is_empty() && self.import_release.is_empty() {
            return;
        }
        let set: HashSet<u64> = bases.iter().copied().collect();
        let fset: HashSet<u64> = freed.iter().copied().collect();
        let keys: Vec<ImageKey> = self.shared.iter().filter(|(k, at)| all || set.contains(&k.base) || fset.contains(&at.0)).map(|(k, _)| *k).collect();
        if !keys.is_empty() {
            let now: Vec<Option<(u64, u64)>> = crate::gpu::images::with(|im| keys.iter().map(|k| im.share_source(k).ok().map(|s| (vk::Handle::as_raw(s.memory), s.offset))).collect());
            for (k, n) in keys.iter().zip(now) {
                if n.is_none() || n != self.shared.get(k).copied() {
                    self.retire_one(ex, *k, if n.is_none() { "main dropped it" } else { "main moved it" });
                    self.stats.share_dropped += 1;
                    // (The first 40 and every 200th: main's region stays held until the executor
                    // destroyed the image, `NImage::pin`.)
                    if self.stats.share_dropped <= 40 || self.stats.share_dropped % 200 == 0 {
                        crate::info!("native exec: image {:#x} {}x{}x{} {:?} ({} levels{}) over main's memory given up at title flip {} (main {} it; {} so far)", k.base, k.width, k.height, k.layers, k.format, k.levels, if k.cube { ", cube" } else { "" }, self.title_flip, if n.is_none() { "dropped" } else { "moved" }, self.stats.share_dropped);
                    }
                }
            }
        }
        let held: HashSet<u64> = ex.import_ids().into_iter().collect();
        for id in freed {
            if held.contains(&id) {
                self.import_release.push((id, self.now + 8));
            }
        }
        // (Nor while an image over it stands, retired ones the GPU may still read included.)
        let due: Vec<u64> = self.import_release.iter().filter(|(id, at)| *at <= self.now && !self.shared.values().any(|s| s.0 == *id) && !self.pins_by_import.contains_key(id)).map(|(id, _)| *id).collect();
        if !due.is_empty() {
            self.import_release.retain(|(id, _)| !due.contains(id));
            self.stats.imports_released += ex.release_imports(&due);
        }
    }

    /// A 1x1 image of zeros and its view, for a handle whose view the image
    /// cannot give (a 3D view of a 2D texture: the module picks the other).
    fn dummy(&mut self, ex: &mut Exec, vt: vk::ImageViewType, storage: bool, class: NumClass) -> Result<vk::ImageView, String> {
        let c = match class {
            NumClass::Float => 0u8,
            NumClass::Uint => 1,
            NumClass::Sint => 2,
        };
        if let Some((_, v)) = self.dummies.get(&(vt.as_raw(), storage, c)) {
            return Ok(*v);
        }
        let format = match class {
            NumClass::Float => vk::Format::R32_SFLOAT,
            NumClass::Uint => vk::Format::R32_UINT,
            NumClass::Sint => vk::Format::R32_SINT,
        };
        let (ty3d, cube, layers) = match vt {
            vk::ImageViewType::TYPE_3D => (true, false, 1),
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => (false, true, 6),
            _ => (false, false, 1),
        };
        // (In memory of its own, `ImageArena::own_next`: kept for the run, a dummy in a slab kept
        // that slab from emptying, its draining stuck there, run -203956.)
        ex.images.own_next = true;
        let n = ex.make_image(&ImageDesc { format, width: 1, height: 1, layers, levels: 1, ty3d, cube });
        ex.images.own_next = false;
        let n = n?;
        // (Zero, as main's dummies: an image's memory is the executor's earlier images', and a
        // dummy read what they left, NaNs among it.)
        ex.clear_image(&n, None, Some(vk::ClearColorValue { uint32: [0; 4] }), 0, layers)?;
        let v = ex.image_view(&n, vt, format, vk::ComponentMapping::default(), 0, 1, 0, layers, storage)?;
        self.stats.dummies += 1;
        self.dummies.insert((vt.as_raw(), storage, c), (n, v));
        Ok(v)
    }

    /// Every index of the sampled and storage heaps holding a 2D view of zeros of its part's number
    /// class, once at the run's start (2026-12-15): an index no view was put at had an unwritten
    /// descriptor, which a program read where its handle named none (index 0, which the registry
    /// leaves out: GPU-assisted validation, -083634, the wind simulation's update), and Vulkan
    /// leaves such a read to the driver. The title's GPU reads zeros through an empty T#. Real views
    /// are put over these as before.
    pub fn fill_heap(&mut self, ex: &mut Exec) -> Result<(), String> {
        let mut n = 0u64;
        for storage in [false, true] {
            for class in [NumClass::Float, NumClass::Uint, NumClass::Sint] {
                let (start, len) = rdna::translate::native::class_part(storage, class);
                // (The sampled float part's of a depth format: a program may compare-sample an
                // index before the title's depth view is there, which R32_SFLOAT does not allow,
                // -094647. Sampled without comparison it reads its zeros all the same.)
                let v = if !storage && class == NumClass::Float { self.dummy_depth(ex, vk::ImageViewType::TYPE_2D)? } else { self.dummy(ex, vk::ImageViewType::TYPE_2D, storage, class)? };
                ex.heap_fill(if storage { HEAP_STORAGE } else { HEAP_SAMPLED }, start, len, v);
                n += len as u64;
            }
        }
        crate::info!("native exec: the heaps' {n} image indices hold views of zeros until the title's views are put there");
        Ok(())
    }

    /// A sampled view (`vt`: 2D or 2D array) of a 1x1 D32_SFLOAT image of depth 0 (`fill_heap`,
    /// a depth handle's `dummy_view`), made once a type.
    fn dummy_depth(&mut self, ex: &mut Exec, vt: vk::ImageViewType) -> Result<vk::ImageView, String> {
        let key = (vt.as_raw(), false, 3u8);
        if let Some((_, v)) = self.dummies.get(&key) {
            return Ok(*v);
        }
        let format = vk::Format::D32_SFLOAT;
        ex.images.own_next = true;
        let n = ex.make_image(&ImageDesc { format, width: 1, height: 1, layers: 1, levels: 1, ty3d: false, cube: false });
        ex.images.own_next = false;
        let n = n?;
        ex.clear_image(&n, Some((0.0, 0)), None, 0, 1)?;
        let v = ex.image_view(&n, vt, format, vk::ComponentMapping::default(), 0, 1, 0, 1, false)?;
        self.stats.dummies += 1;
        self.dummies.insert(key, (n, v));
        Ok(v)
    }

    /// A dummy view of zeros at heap index `i` (`storage`: of the storage heap) of the type the
    /// handle's view has, for each of a mips view's `MIP_VIEWS` (`dummy`).
    fn dummy_view(&mut self, ex: &mut Exec, i: u32, storage: bool, view: View) -> Result<(), String> {
        let vt = match view.dim {
            ImageDim::D3 => vk::ImageViewType::TYPE_3D,
            ImageDim::Cube if !storage => vk::ImageViewType::CUBE,
            ImageDim::CubeArray if !storage => vk::ImageViewType::CUBE_ARRAY,
            ImageDim::Cube | ImageDim::CubeArray | ImageDim::D2Array | ImageDim::D1Array => vk::ImageViewType::TYPE_2D_ARRAY,
            _ => vk::ImageViewType::TYPE_2D,
        };
        // (A depth handle's of a depth format, which a compare-sample takes: R32_SFLOAT is not
        // one, -125810.)
        let v = if view.depth && !storage && matches!(vt, vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY) { self.dummy_depth(ex, vt)? } else { self.dummy(ex, vt, storage, view.class)? };
        let binding = if storage { HEAP_STORAGE } else { HEAP_SAMPLED };
        for k in 0..if view.mips { MIP_VIEWS } else { 1 } {
            ex.heap_put_ordered(binding, i + k, v, vk::Sampler::null());
        }
        self.dummy_at.insert((i, storage));
        self.idx_owner_clear(i, storage);
        Ok(())
    }

    /// Heap index `i` holds no image's view now (a dummy's, a stencil plane's): `idx_owner`.
    fn idx_owner_clear(&mut self, i: u32, storage: bool) {
        if let Some(o) = self.idx_owner[storage as usize].get_mut(i as usize) {
            *o = None;
        }
        // (Nor in the heap: a round of `Linger` keeps no image for it, the review of 2026-12-12.)
        if let Some(x) = self.slot_img[storage as usize].get_mut(i as usize) {
            *x = 0;
        }
    }

    /// Makes the view of heap index `i` (`storage`: of the storage heap) and
    /// puts it there; for a mips view the `MIP_VIEWS` consecutive ones.
    fn make_view(&mut self, ex: &mut Exec, i: u32, storage: bool) -> Result<(), String> {
        let imgs0 = self.stats.images;
        let (raw, view) = if storage { self.storage.get(&i) } else { self.sampled.get(&i) }.copied().ok_or_else(|| format!("index {i} not given by the registry"))?;
        if matches!(view.dim, ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
            return Err("multisampled".into());
        }
        let t = Tsharp::decode(&raw);
        // (A T# whose base is not guest memory names no image either: garbage read as a
        // descriptor. At the gate's first gameplay frames such T#s (bases like 0x24c18f130500,
        // 15898x3212 R16G16_UINT) made ~6 GB of images in ten seconds and video memory ran out,
        // run -192652; main's cache gives them its dummy.)
        // (Or main holds an image of the T#'s own key: a texture whose guest memory was given back
        // while main's cache keeps it and main's draws sample it; the executor's view of it was a
        // null one, a 128x128x64 BC7 array a material pass samples, run -005727.)
        let in_guest = crate::gpu::cp::guest_readable(t.base, 4) || Images::key_of(&t).is_some_and(|k| main_holds(&k));
        if !in_guest {
            self.stats.outside_tsharps += 1;
        }
        // (Nor one of no image type (8-15): other data read as a T#, given the null view.)
        let Some(tformat) = Images::key_of(&t).map(|k| k.format).filter(|_| in_guest && t.ty >= 8) else {
            // (A T# of no format the executor knows: a null descriptor, its reads zeros, as a
            // view of nothing reads on the GPU. Failing it failed the whole draw: at the gate's load
            // the fog's vertex program (d0e2c01d5d45f0a9) was left out and the scene under the fog
            // showed black, run -174146.)
            self.dummy_view(ex, i, storage, view)?;
            self.stats.null_tsharps += 1;
            // (The all-zero T# names no image for good, `IdRegistry::none`: its view is kept, not
            // written again at each use while the GPU may read it.)
            if !in_guest && raw != [0; 8] {
                self.unreadable_view.insert((i, storage as u32));
            }
            return Ok(());
        };
        // (Nor a volume's or an array's whose first layer lies past its last: words 4-7 other data,
        // read where its program samples the T# only under a flag of its data that is off. Two
        // walks of 2026-12-06 evening made a 3D image of 256x256x3554 of such words, 1-2 GB of
        // video memory each: floats in words 4-7, a base layer of 7,855, NATIVE-FINDINGS.md.
        // Cubes are left as they are: their layers' units are not checked here.)
        if matches!(t.ty, 10 | 12 | 13 | 15) && t.base_array >= t.depth {
            self.dummy_view(ex, i, storage, view)?;
            self.stats.malformed += 1;
            if self.stats.malformed <= 16 {
                crate::info!("native exec: view {i} of program {:016x} (handle kind {}, entry {}) a dummy at flip {}: its T# names layer {} first of {} ({:#x} {}x{} {:?}, type {}; words {:08x?})", self.cur_writer, self.cur_handle.0, self.cur_handle.1, self.title_flip, t.base_array, t.depth, t.base, t.width, t.height, tformat, t.ty, raw);
            }
            return Ok(());
        }
        // (Nor a volume's or an array's whose memory runs well past the end of the title's
        // allocation that holds its base, by the engine's own records (more than twice what is
        // left of it from its base, and a MiB or more: a layout counted a little larger than the
        // title's never trips it): words 4-7 other data whose first layer happens to lie before
        // its last. A 256x256x4768 R32_SFLOAT volume of a known 256x256x4 one, floats in words
        // 5-6, was made in 1,362 MiB of video memory of its own, NATIVE-FINDINGS.md 2026-12-07.
        // `DS_NATIVE_PAST_ALLOC=0` makes them.)
        if matches!(t.ty, 10 | 12 | 13 | 15) && past_alloc_check() {
            let past = |&(size, end): &(u64, u64)| end > t.base && size > 2 * (end - t.base) && t.base + size >= end + (1 << 20);
            if let Some((size, end)) = crate::gpu::images::guest_size(&t).zip(crate::engine::record_extent(t.base)).filter(past) {
                self.dummy_view(ex, i, storage, view)?;
                self.stats.past_alloc += 1;
                if self.stats.past_alloc <= 16 {
                    crate::info!("native exec: view {i} of program {:016x} a dummy at flip {}: its T# runs {:#x} past the end of its allocation at {end:#x} ({:#x} {}x{}x{} {:?}, type {}, {} MiB; words {:08x?})", self.cur_writer, self.title_flip, t.base + size - end, t.base, t.width, t.height, t.depth, tformat, t.ty, size >> 20, raw);
                }
                return Ok(());
            }
        }
        // (Nor one whose MAX_MIP names more levels than its extent's chain: words 4-7 other data,
        // `levels_past_chain`. Made, such a T# grew the image of its base to that many levels and
        // its level 0 was read from where that chain puts it: the 4x4 placeholder texture of the
        // menus' backdrop, 12 or 13 levels by floats in words 4-7, was read 32 or 64 KiB past its
        // memory, in the title's heap, NATIVE-FINDINGS.md 2026-12-12.)
        if levels_past_chain(&t) {
            self.dummy_view(ex, i, storage, view)?;
            self.stats.past_chain += 1;
            if self.stats.past_chain <= 16 {
                crate::info!("native exec: view {i} of program {:016x} (handle kind {}, entry {}) a dummy at flip {}: its T# names {} levels for {}x{}x{} ({:#x} {:?}, type {}; words {:08x?})", self.cur_writer, self.cur_handle.0, self.cur_handle.1, self.title_flip, t.max_mip + 1, t.width, t.height, t.depth, t.base, tformat, t.ty, raw);
            }
            return Ok(());
        }
        // (Nor one whose words 4-7 set the hardware's reserved bits: other data, `reserved_bits`. A
        // table's entry of the particle program named 9 layers of a 4-layer depth array the GPU
        // draws, which was made again with 9 and its content lost, run -010541.)
        if reserved_bits(&raw) {
            self.dummy_view(ex, i, storage, view)?;
            self.stats.reserved += 1;
            if self.stats.reserved <= 24 || self.stats.reserved.is_power_of_two() {
                crate::info!("native exec: view {i} of program {:016x} (handle kind {}, entry {}) a dummy at flip {}: its T# sets reserved bits ({:#x} {}x{}x{} {:?}, type {}, {} levels; words {:08x?}; {} so far)", self.cur_writer, self.cur_handle.0, self.cur_handle.1, self.title_flip, t.base, t.width, t.height, t.depth, tformat, t.ty, t.max_mip + 1, raw, self.stats.reserved);
            }
            return Ok(());
        }
        // (A stencil plane the draws bind, sampled as R8_UINT: the depth image's stencil aspect.)
        if !storage && tformat == vk::Format::R8_UINT {
            if let Some(dk) = self.stencil_of.get(&t.base).copied().filter(|k| self.images.contains_key(k)) {
                let sel = |s: u16| -> vk::ComponentSwizzle {
                    match s & 7 {
                        0 => vk::ComponentSwizzle::ZERO,
                        1 => vk::ComponentSwizzle::ONE,
                        4 => vk::ComponentSwizzle::R,
                        5 => vk::ComponentSwizzle::G,
                        6 => vk::ComponentSwizzle::B,
                        _ => vk::ComponentSwizzle::A,
                    }
                };
                let comps = vk::ComponentMapping { r: sel(t.dst_sel), g: sel(t.dst_sel >> 3), b: sel(t.dst_sel >> 6), a: sel(t.dst_sel >> 9) };
                let (vt, base_layer, layers) = match view.dim {
                    ImageDim::D2Array | ImageDim::D1Array => (vk::ImageViewType::TYPE_2D_ARRAY, 0, dk.layers.max(1)),
                    _ => (vk::ImageViewType::TYPE_2D, t.base_array.min(dk.layers.saturating_sub(1)), 1),
                };
                self.used.insert(dk);
                let v = ex.stencil_view(&self.images[&dk].n, vt, comps, base_layer, layers)?;
                self.views.push(v);
                self.stats.views += 1;
                self.stats.stencil_views += 1;
                ex.heap_put_ordered(HEAP_SAMPLED, i, v, vk::Sampler::null());
                self.idx_owner_clear(i, false);
                return Ok(());
            }
        }
        // (A texture over a depth surface the executor draws: its depth aspect, as main samples
        // rendered depth; the image of the T#'s own format would never see those draws. Found
        // before that image is made: the shadow atlas's R32 image, 1024x1024x80, took 320 MiB
        // and a fill from main's cache, and nothing read it.)
        let depth_key = if storage {
            None
        } else {
            Images::key_of(&t).and_then(|tk| self.at_base.get(&tk.base).and_then(|v| v.iter().filter(|k| crate::gpu::images::is_depth(k.format) && k.width == tk.width && k.height == tk.height && self.images.contains_key(k)).max_by_key(|k| k.layers).copied()))
        };
        // (One with fewer layers than the texture reads, made with the drawn layers only: made again
        // with the texture's, the smaller retired; its views and attachments follow, `new_image`.)
        let depth_key = match (depth_key, Images::key_of(&t)) {
            (Some(dk), Some(tk)) if !dk.ty3d && tk.layers > dk.layers && depth_view_format(dk.format, tk.format) => {
                let want = ImageKey { layers: tk.layers, ..dk };
                let k = self.new_image(ex, &want)?;
                self.stats.depth_regrown += 1;
                if self.stats.depth_regrown <= 8 {
                    crate::info!("native exec: depth surface {:#x} {}x{}x{} {:?} made again with the {} layers a texture over it reads ({:?}; program {:016x}, handle kind {}, entry {}, its T# {:08x?})", dk.base, dk.width, dk.height, dk.layers, dk.format, tk.layers, tk.format, self.cur_writer, self.cur_handle.0, self.cur_handle.1, raw);
                }
                Some(k)
            }
            (d, _) => d,
        };
        if let Some(dk) = depth_key {
            static ROUTED: std::sync::Mutex<Option<HashSet<u64>>> = std::sync::Mutex::new(None);
            if ROUTED.lock().map(|mut g| g.get_or_insert_with(HashSet::default).insert(dk.base)).unwrap_or(false) {
                crate::info!("native exec: view {i} (a {:?} {}x{}x{} texture) reads the depth surface {:#x} {}x{}x{} {:?}", tformat, t.width, t.height, t.depth, dk.base, dk.width, dk.height, dk.layers, dk.format);
            }
        }
        let key = match depth_key {
            Some(k) => k,
            None => {
                // (Native textures: an image made to be stored to is the GPU's, not filled.)
                self.for_write = storage;
                let key = self.image_for(ex, &raw);
                self.for_write = false;
                let key = match key {
                    // (An image past the device's limits: a dummy view, zeros read and stores lost,
                    // instead of its command left out. A particle program's T# of 7,505 layers,
                    // other data read where a flag its data left off skips the sample, left out
                    // eight programs' dispatches at once, run -093119.)
                    Err(e) if e.contains(::native::exec::PAST_LIMITS) => {
                        self.dummy_view(ex, i, storage, view)?;
                        self.stats.past_limits += 1;
                        if self.stats.past_limits <= 16 {
                            crate::info!("native exec: view {i} of program {:016x} a dummy at flip {}: {e}", self.cur_writer, self.title_flip);
                        }
                        return Ok(());
                    }
                    k => k?,
                };
                // (Stored to: the executor's own image, never main's texture's memory.)
                if storage { self.writable(ex, &key)? } else { key }
            }
        };
        self.used.insert(key);
        ex.before_picture_write(&self.images[&key].n)?;
        let img_storage = self.images[&key].n.storage;
        let fmt0 = if storage { storage_format(tformat) } else { tformat };
        let fmt = if depth_key.is_some() { key.format } else { class_format(fmt0, view.class) };
        // The view type the shader's variable has, with the T#'s layers.
        let (vt, base_layer, layers) = match view.dim {
            ImageDim::D3 => (vk::ImageViewType::TYPE_3D, 0, 1),
            ImageDim::Cube if !storage => (vk::ImageViewType::CUBE, 0, 6),
            ImageDim::CubeArray if !storage => (vk::ImageViewType::CUBE_ARRAY, 0, (t.depth / 6 * 6).max(6)),
            ImageDim::Cube | ImageDim::CubeArray | ImageDim::D2Array | ImageDim::D1Array => (vk::ImageViewType::TYPE_2D_ARRAY, if matches!(view.dim, ImageDim::Cube | ImageDim::CubeArray) { 0 } else { t.base_array }, if key.ty3d { 1 } else { key.layers.saturating_sub(if matches!(view.dim, ImageDim::Cube | ImageDim::CubeArray) { 0 } else { t.base_array }).max(1) }),
            _ => (vk::ImageViewType::TYPE_2D, t.base_array.min(key.layers.saturating_sub(1)), 1),
        };
        // (A view type the image cannot give: the module will not read it.)
        let fits = match vt {
            vk::ImageViewType::TYPE_3D => key.ty3d,
            vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => !key.ty3d && key.cube && key.layers >= base_layer + layers,
            _ => !key.ty3d && base_layer + layers <= key.layers,
        };
        let sel = |s: u16| -> vk::ComponentSwizzle {
            match s & 7 {
                0 => vk::ComponentSwizzle::ZERO,
                1 => vk::ComponentSwizzle::ONE,
                4 => vk::ComponentSwizzle::R,
                5 => vk::ComponentSwizzle::G,
                6 => vk::ComponentSwizzle::B,
                _ => vk::ComponentSwizzle::A,
            }
        };
        let comps = vk::ComponentMapping { r: sel(t.dst_sel), g: sel(t.dst_sel >> 3), b: sel(t.dst_sel >> 6), a: sel(t.dst_sel >> 9) };
        let levels_avail = key.levels.max(1);
        let base_level = t.base_level.min(levels_avail - 1);
        // (Diagnosis, the black patches after loads and teleports: sampled views of T#s that clamp
        // their mips by MIN_LOD (word 1, 4.8 fixed point), which the views do not apply. The first
        // ones logged, all counted.)
        if !storage && t.min_lod > 0 {
            self.stats.min_lod_views += 1;
            if self.stats.min_lod_views <= 24 || self.stats.min_lod_views.is_power_of_two() {
                crate::info!("native exec: view {i} of {:#x} {}x{} {:?} ({} levels, view levels {}..={}): its T# clamps MIN_LOD at {:.2} ({} such views so far)", key.base, key.width, key.height, key.format, levels_avail, base_level, t.last_level, t.min_lod as f32 / 256.0, self.stats.min_lod_views);
            }
        }
        let binding = if storage { HEAP_STORAGE } else { HEAP_SAMPLED };
        let count = if view.mips { MIP_VIEWS } else { 1 };
        let mut made_views: Vec<vk::ImageView> = Vec::new();
        for k in 0..count {
            let v = if !fits || (storage && !img_storage) {
                // (Which views fall back to a dummy and why: stores to one land nowhere.)
                // (Storage dummies, where stores vanish, have their own count: the sampled cube
                // dummy of every checked frame had used up the shared one.)
                let shown = if storage { self.stats.storage_dummy_reports < 64 } else { self.stats.dummy_reports < 24 };
                if k == 0 && shown {
                    if storage {
                        self.stats.storage_dummy_reports += 1;
                    } else {
                        self.stats.dummy_reports += 1;
                    }
                    crate::info!("native exec: view {i} ({}) of {:#x} {}x{}x{} {:?} made a dummy: view type {vt:?} fits {fits}, the image {}", if storage { "storage" } else { "sampled" }, key.base, key.width, key.height, key.layers, key.format, if img_storage { "takes storage" } else { "takes no storage" });
                }
                self.dummy_at.insert((i + k, storage));
                self.dummy(ex, vt, storage, view.class)?
            } else {
                // (Not ahead while a round of `Linger` holds its writes: the ahead thread writes the
                // heap itself.)
                let ahead = ::native::exec::views_ahead_on() && self.defer_writes.is_none();
                let fallback = if ahead { self.dummy(ex, vt, storage, view.class)? } else { vk::ImageView::null() };
                let img = &self.images[&key];
                let (bl, nl) = if storage {
                    ((base_level + k).min(levels_avail - 1), 1)
                } else {
                    let last = (t.last_level + 1).clamp(base_level + 1, levels_avail);
                    (base_level, last - base_level)
                };
                // (Made on the ahead thread and written into the heap there, the dummy of its type
                // where it cannot be made; it joins its image's views at the next collection,
                // `views_collect`.)
                if ahead {
                    let tq = super::exec::Tick::now();
                    let n = ex.image_view_ahead(&img.n, vt, fmt, comps, bl, nl, base_layer, layers, storage, binding, i + k, fallback)?;
                    self.pending_views.insert(n, (key, i, storage));
                    self.pending_by_key.insert(key, n);
                    self.stats.views += 1;
                    if view_census() {
                        let c = if storage { [0; 4] } else { [comps.r, comps.g, comps.b, comps.a].map(|c| c.as_raw() as u32) };
                        let p = [vt.as_raw() as u32, fmt.as_raw() as u32, c[0], c[1], c[2], c[3], bl, nl, base_layer, layers, storage as u32];
                        let vimg = vk::Handle::as_raw(self.images[&key].n.image);
                        self.vc_note(vimg, p, tq.elapsed().as_nanos() as u64, self.stats.images != imgs0, i + k, storage);
                    }
                    continue;
                }
                let (dc0, cy0, tsc0) = if view_census() { (driver_calls(), own_cycles(), unsafe { core::arch::x86_64::_rdtsc() }) } else { ([[0; 2]; 4], 0, 0) };
                let (vimg, tv) = (vk::Handle::as_raw(img.n.image), super::exec::Tick::now());
                let v = ex.image_view(&img.n, vt, fmt, comps, bl, nl, base_layer, layers, storage)?;
                if view_census() {
                    let (dc1, cy1, tsc1) = (driver_calls(), own_cycles(), unsafe { core::arch::x86_64::_rdtsc() });
                    // (The thread's cycles against the counter's over the call: its share on a CPU.)
                    let on_cpu = (cy1.saturating_sub(cy0) as f64 / tsc1.saturating_sub(tsc0).max(1) as f64).min(1.0);
                    let over: Vec<usize> = (0..4).filter(|&k| dc0[k][0] > dc0[k][1] || dc1[k][0] > dc0[k][0]).collect();
                    let c = if storage { [0; 4] } else { [comps.r, comps.g, comps.b, comps.a].map(|c| c.as_raw() as u32) };
                    let p = [vt.as_raw() as u32, fmt.as_raw() as u32, c[0], c[1], c[2], c[3], bl, nl, base_layer, layers, storage as u32];
                    let ns = tv.elapsed().as_nanos() as u64;
                    let fresh = self.stats.images != imgs0;
                    let n = &self.images[&key].n;
                    let kind = if n.sparse.is_some() {
                        0
                    } else if n.pin.is_some() || n.shared {
                        1
                    } else if n.slab.is_some() {
                        2
                    } else if n.mem != vk::DeviceMemory::null() {
                        3
                    } else {
                        4
                    };
                    let slow = ns >= 250_000;
                    for k in if over.is_empty() { vec![4] } else { over.clone() } {
                        let o = &mut self.vc.overlap[k];
                        o[0] += 1;
                        o[1] += ns;
                        o[2] += slow as u64;
                    }
                    let e = &mut self.vc.by_kind[kind * 2 + fresh as usize];
                    e[0] += 1;
                    e[1] += ns;
                    if slow {
                        e[2] += 1;
                        self.vc.slow_on_cpu[0] += ns;
                        self.vc.slow_on_cpu[1] += (ns as f64 * on_cpu) as u64;
                        // (The boot's first flips' few, the rest for play.)
                        let early = self.now < 60;
                        if (early && self.vc.slow_early < 12) || (!early && self.vc.slow_logged < 80) {
                            if early {
                                self.vc.slow_early += 1;
                            } else {
                                self.vc.slow_logged += 1;
                            }
                            let d = n.desc;
                            let names = ["sparse binds", "sparse images made ahead", "memory allocations", "pipelines made"];
                            let during: Vec<&str> = over.iter().map(|&k| names[k]).collect();
                            crate::info!("native exec: a slow view: {:.2} ms, index {}{} at flip {}, {} image {:#x} {}x{}x{} {:?} ({} levels, {} bytes, {}), view {vt:?} {fmt:?} levels {bl}+{nl} layers {base_layer}+{layers}; on a CPU {:.0}% of it; during {}", ns as f64 / 1e6, i + k, if storage { " (storage)" } else { "" }, self.now, ["a sparse", "main's memory's", "a slab's", "an own memory's", "an"][kind], key.base, d.width, d.height, d.layers, d.format, d.levels, n.bytes, if fresh { "made for it" } else { "made before" }, on_cpu * 100.0, if during.is_empty() { "no long driver call".to_string() } else { during.join(", ") });
                        }
                    }
                    self.vc_note(vimg, p, ns, fresh, i + k, storage);
                }
                self.views.push(v);
                made_views.push(v);
                self.stats.views += 1;
                v
            };
            match self.defer_writes.as_mut() {
                Some(w) => w.push((binding, i + k, v)),
                None => ex.heap_put_ordered(binding, i + k, v, vk::Sampler::null()),
            }
        }
        if self.defer_writes.is_none() {
            self.slot_check(ex, i, storage, &key);
        }
        let owners = &mut self.idx_owner[storage as usize];
        if owners.len() <= i as usize {
            owners.resize((i as usize + 1).next_power_of_two(), None);
        }
        owners[i as usize] = Some(key);
        let users = self.view_users.entry(key).or_default();
        match users.iter_mut().find(|e| e.0 == i && e.1 == storage) {
            Some(e) => e.2.extend(made_views),
            None => users.push((i, storage, made_views)),
        }
        Ok(())
    }

    /// Whether the GPU's image `k` may hold content a later flip reads: one of its sampled views
    /// used after the flip of its last write (a texture the GPU made once, a history), or written
    /// in fewer than `PER_FRAME_WRITES` flips so far (a bake read later: 256x256 tiles written in
    /// one flip, given back, were read again before any write, runs -211550 and -211857; one
    /// written in two flips or more, run -212401). Given back, that content is lost: made again
    /// it is zeroed (`tex_new`), and the character's face drew black in every walk at an 8 GB
    /// card's budget (runs -202051 to -205503). So only a target drawn in many flips, each read
    /// within the flip that drew it, goes.
    fn keeps_content(&self, k: &ImageKey) -> bool {
        self.carried.contains(k) || self.write_flips.get(k).copied().unwrap_or(0) < PER_FRAME_WRITES || self.sampled_after(k, self.written_at.get(k).copied().unwrap_or(0))
    }

    /// The page (`paged`) a new image of `key` takes: its own, else that of an image given back
    /// over the same memory, of its size, kind and class of format (as `covering` would have
    /// found the image itself), the one holding the most of its layers and levels.
    fn page_for(&self, key: &ImageKey) -> Option<ImageKey> {
        if self.paged.is_empty() {
            return None;
        }
        if self.paged.contains_key(key) {
            return Some(*key);
        }
        self.paged
            .keys()
            .filter(|p| p.base == key.base && p.width == key.width && p.height == key.height && p.ty3d == key.ty3d && (!key.ty3d || p.layers == key.layers) && same_class(p.format, key.format))
            .max_by_key(|p| (p.layers.min(key.layers), p.levels.min(key.levels), p.layers, p.levels))
            .copied()
    }

    /// A new block-compressed image `key` given the blocks the GPU stored through an uncompressed
    /// view of its memory (`block_srcs`, a texel a block): from the view itself while it is held,
    /// else from its content in system memory (`paged`, kept for the view), the levels the view
    /// has, the rest zeroed. True when fed so.
    fn feed_new(&mut self, ex: &mut Exec, key: &ImageKey) -> bool {
        let bb = bc_block_bytes(key.format);
        let fits = |s: &ImageKey| s.base == key.base && !block_format(s.format) && !s.ty3d && texel_size(s.format) == bb && s.width == key.width.div_ceil(4) && s.height == key.height.div_ceil(4);
        let Some(srcs) = self.block_srcs.get(&key.base) else { return false };
        // (Held: written through, or put back from system memory, `gpu_written`.)
        let held = srcs.iter().filter(|s| fits(*s) && self.images.contains_key(*s) && self.gpu_written(s)).max_by_key(|s| self.write_gen.get(*s).copied().unwrap_or(0)).copied();
        let paged = if held.is_some() { None } else { srcs.iter().filter(|s| fits(*s) && self.paged.contains_key(*s)).max_by_key(|s| self.paged_at.get(*s).copied().unwrap_or(0)).copied() };
        if held.is_none() && paged.is_none() {
            return false;
        }
        let Some(img) = self.images.get(key) else { return false };
        // (Made with its memory as it was: zeroed first, block-compressed images are not.)
        let mut r = ex.zero_image(&img.n, false).map(|_| ());
        let (lv, ly) = (key.levels.max(1), key.layers.max(1));
        if let Some(src) = held {
            let s = &self.images[&src].n;
            r = r.and_then(|()| ex.copy_blocks(s, &img.n, src.levels.min(lv).max(1), src.layers.min(ly).max(1)));
        } else if let Some(src) = paged {
            let p = &self.paged[&src];
            let regions: Vec<vk::BufferImageCopy> = p
                .regions
                .iter()
                .filter(|g| g.image_subresource.mip_level < lv)
                .filter_map(|g| {
                    let i = g.image_subresource.mip_level;
                    let (w, h) = ((key.width >> i).max(1), (key.height >> i).max(1));
                    (w.div_ceil(4) == g.image_extent.width && h.div_ceil(4) == g.image_extent.height).then(|| vk::BufferImageCopy {
                        buffer_offset: g.buffer_offset,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: i, base_array_layer: 0, layer_count: g.image_subresource.layer_count.min(ly) },
                        image_offset: vk::Offset3D::default(),
                        image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
                    })
                })
                .collect();
            r = if regions.is_empty() { Err("no level of the view fits".into()) } else { r.and_then(|()| ex.page_copy(&img.n, p, &regions)) };
        }
        let src = held.or(paged).unwrap_or(*key);
        if let Err(e) = r {
            *self.why.entry(format!("blocks at a make: {}", e.chars().take(60).collect::<String>())).or_insert(0) += 1;
            return false;
        }
        // (As `feed_blocks` marks a feed: a later store through the view feeds it again.)
        self.fed.insert(*key, self.stores);
        self.note_written(*key);
        let by = self.written.get(&src).copied().unwrap_or(0);
        self.written.insert(*key, by);
        self.gpu_made.insert(gpu_mem(key));
        self.lost_gpu.remove(&(key.base, key.width, key.height));
        self.stats.block_feeds += 1;
        self.fed_at_make[held.is_none() as usize] += 1;
        let n = self.fed_at_make[0] + self.fed_at_make[1];
        if n <= 20 || n.is_power_of_two() {
            crate::info!("native exec: {:?} {}x{} ({} levels) at {:#x} made at flip {} with the blocks stored as {:?} {}x{} ({} levels){} ({n} so far)", key.format, key.width, key.height, key.levels, key.base, self.now, src.format, src.width, src.height, src.levels, if held.is_none() { ", from its content in system memory" } else { "" });
        }
        true
    }

    /// Whether the GPU's image `k` can be given back with its content kept in system memory
    /// (`Exec::page_out`): one aspect (no stencil plane), under `PAGED_MAX` itself.
    fn pageable(&self, k: &ImageKey) -> bool {
        !crate::gpu::images::has_stencil(k.format) && self.images.get(k).is_some_and(|img| !img.n.shared && img.n.bytes <= PAGED_MAX)
    }

    /// The GPU's image `k`, given back next while it may hold content, put into system memory
    /// first: false when that failed (it is then kept).
    fn page_out(&mut self, ex: &mut Exec, k: ImageKey) -> bool {
        let Some(img) = self.images.get(&k) else { return false };
        match ex.page_out(&img.n, unit_of(k.format)) {
            Ok(p) => {
                if let Some(old) = self.paged.remove(&k) {
                    self.paged_bytes -= old.bytes;
                    ex.drop_page(old);
                }
                // (Past `PAGED_MAX`: the longest held dropped first.)
                while self.paged_bytes + p.bytes > PAGED_MAX {
                    let Some(o) = self.paged_at.iter().min_by_key(|e| *e.1).map(|e| *e.0) else { break };
                    self.paged_at.remove(&o);
                    if let Some(old) = self.paged.remove(&o) {
                        self.paged_bytes -= old.bytes;
                        ex.drop_page(old);
                        self.lost_gpu.insert((o.base, o.width, o.height));
                        self.paged_dropped += 1;
                        if self.paged_dropped <= 10 || self.paged_dropped.is_power_of_two() {
                            crate::info!("native exec: the GPU's image {:#x} {}x{}x{} {:?}: its content in system memory dropped at flip {} for room ({} so far)", o.base, o.width, o.height, o.layers, o.format, self.now, self.paged_dropped);
                        }
                    }
                }
                self.paged_bytes += p.bytes;
                let b = p.bytes;
                self.paged.insert(k, p);
                self.paged_at.insert(k, self.now);
                let n = ex.stats.paged_out;
                if n <= 20 || n.is_power_of_two() {
                    crate::info!("native exec: the GPU's image {:#x} {}x{}x{} {:?}, given back at flip {}, its content put into system memory ({} KiB; {n} so far, {} MiB held)", k.base, k.width, k.height, k.layers, k.format, self.now, b >> 10, self.paged_bytes >> 20);
                }
                true
            }
            Err(e) => {
                *self.why.entry(format!("page out: {}", e.chars().take(60).collect::<String>())).or_insert(0) += 1;
                false
            }
        }
    }

    /// Whether a sampled view of image `k` was used after flip `w`.
    fn sampled_after(&self, k: &ImageKey, w: u64) -> bool {
        self.view_users.get(k).is_some_and(|v| v.iter().any(|e| !e.1 && self.idx_use(k, e.0, false) > w))
    }

    /// The GPU wrote image `k` (a draw to it, a store, a depth feed): its write's flip, and kept
    /// as `carried` when a sampled view read it after its previous write's flip.
    fn note_written(&mut self, k: ImageKey) {
        self.invalidate_texture_preparation(&k);
        if !self.streamed_over.is_empty() {
            self.streamed_over.remove(&k.base);
        }
        let now = self.now;
        match self.written_at.insert(k, now) {
            Some(p) if p < now => {
                let n = self.write_flips.entry(k).or_insert(1);
                *n = n.saturating_add(1);
                if !self.carried.contains(&k) && self.sampled_after(&k, p) {
                    self.carried.insert(k);
                }
            }
            Some(_) => {}
            None => {
                self.write_flips.insert(k, 1);
            }
        }
        if !self.zeroed_unread.is_empty() {
            self.zeroed_unread.remove(&k);
        }
    }

    fn invalidate_texture_preparation(&mut self, key: &ImageKey) {
        if super::tex::preparation_active() && crate::gpu::cp::valid(key.base, 1) {
            // If the writer's extent is unknown, conservatively invalidate candidates
            // the writer could overlap. Demand fills keep their established path.
            let size = self.own_span(key).unwrap_or(crate::mem::GUEST_END - key.base);
            super::watch::invalidate_prepared(key.base, size);
        }
    }

    /// The flip heap index `i` (`st`: of the storage heap) was last made ready, as a use of image
    /// `k`: 0 when the index holds another image's view now (`idx_owner`).
    fn idx_use(&self, k: &ImageKey, i: u32, st: bool) -> u64 {
        if self.idx_owner[st as usize].get(i as usize).copied().flatten() != Some(*k) {
            return 0;
        }
        self.idx_flip[st as usize].get(i as usize).copied().unwrap_or(0)
    }

    /// Every texture given back at once (the PC setting Texture Detail changed what it gives,
    /// `::native::exec::tex_less`): each made again under the new choice at its next use. The
    /// GPU's images stay. In use or not: a retired image waits for the GPU's work on it
    /// (`Exec::retire_image`).
    pub fn evict_textures_all(&mut self, ex: &mut Exec) -> (u64, u64) {
        let keys: Vec<ImageKey> = self
            .images
            .keys()
            .filter(|k| !self.gpu_written(k) && !self.unfilled.contains_key(k) && !self.stencil_of.values().any(|d| d == *k))
            .copied()
            .collect();
        let (mut n, mut bytes) = (0u64, 0u64);
        for k in keys {
            if let Some(b) = self.retire_one(ex, k, "Texture Detail changed") {
                self.written.remove(&k);
                self.drawn.remove(&k);
                self.fed.remove(&k);
                self.layout_gen += 1;
                self.write_gen.remove(&k);
                self.last_drawn.remove(&k);
                self.written_at.remove(&k);
                n += 1;
                bytes += b;
            }
        }
        (n, bytes)
    }

    /// Every frame drawn: the images not used in the last `keep` flips given back (their views and
    /// image retired once the GPU passes the work recorded so far; a later use makes them again,
    /// filled from main's cache or over main's memory). A use: a heap index of one of its views
    /// made ready, or a draw to it or a depth feed into it (`last_drawn`). Not a depth image whose
    /// stencil plane the draws sample (its stencil views are not the image's view users), nor
    /// one not yet filled. Returns the images and bytes given back.
    /// At most `max` a call, the longest unused first.
    /// (`max_bytes`: given back the longest unused first until that many bytes, under the budget's
    /// pressure alone; `u64::MAX` gives back every one found, at most `max` of them.)
    pub fn evict_unused(&mut self, ex: &mut Exec, keep: u64, max: usize, max_bytes: u64) -> (u64, u64) {
        let now = self.now;
        if now <= keep {
            return (0, 0);
        }
        // (Images the executor drew or stored to are judged by their last use too: kept until a
        // sync before, and with checks rare there is none, the load's passing targets held ~5.7
        // GB at the gate's first gameplay frames and video memory ran out, run -191612. Their
        // attachment views go with them, `retire_one`; a drift check's hold once gave back
        // targets whose cached attachment views later draws used, run -162812.)
        let mut victims: Vec<(u64, ImageKey)> = self
            .images
            .keys()
            .filter(|k| !self.unfilled.contains_key(k) && !self.stencil_of.values().any(|d| d == *k))
            // (Not a texture that came back soon after its last give-back, for a while: `came_back`.)
            .filter(|k| self.came_back.get(k).is_none_or(|&f| f + came_back_hold() <= now))
            // (The GPU's images that may hold content a later flip reads, `keeps_content`, only
            // when that content can be kept in system memory, `pageable`.)
            .filter(|k| !(self.gpu_written(k) && self.keeps_content(k) && !self.pageable(k)))
            .filter_map(|k| {
                let v = self.view_users.get(k).and_then(|v| v.iter().map(|e| self.idx_use(k, e.0, e.1)).max());
                let d = self.last_drawn.get(k).copied();
                let at = v.unwrap_or(0).max(d.unwrap_or(0));
                ((v.is_some() || d.is_some()) && at + keep < now).then_some((at, *k))
            })
            .collect();
        if victims.is_empty() {
            return (0, 0);
        }
        if max_bytes < u64::MAX {
            victims.sort_unstable_by_key(|v| v.0);
        } else if victims.len() > max {
            victims.select_nth_unstable_by_key(max, |v| v.0);
            victims.truncate(max);
        }
        let (mut n, mut bytes) = (0u64, 0u64);
        for (_, k) in victims {
            if bytes >= max_bytes || n as usize >= max {
                break;
            }
            let gw = self.gpu_written(&k);
            let kept = gw && self.keeps_content(&k);
            if kept && !(self.pageable(&k) && self.page_out(ex, k)) {
                continue;
            }
            if let Some(b) = self.retire_one(ex, k, "unused") {
                self.written.remove(&k);
                self.drawn.remove(&k);
                self.fed.remove(&k);
                self.layout_gen += 1;
                self.write_gen.remove(&k);
                self.last_drawn.remove(&k);
                self.written_at.remove(&k);
                if gw && !kept {
                    self.lost_gpu.insert((k.base, k.width, k.height));
                }
                if !gw {
                    self.evicted_at.insert(k, now);
                }
                n += 1;
                bytes += b;
            }
        }
        if self.evicted_at.len() > 65_536 {
            let cut = now.saturating_sub(3_600);
            self.evicted_at.retain(|_, f| *f >= cut);
        }
        self.stats.evicted += n;
        self.stats.evicted_bytes += bytes;
        (n, bytes)
    }
    /// The executor's flip of image `k`'s last use: a view of it made ready, or a draw to it or a
    /// depth feed into it (0: none).
    fn last_use(&self, k: &ImageKey) -> u64 {
        let v = self.view_users.get(k).and_then(|v| v.iter().map(|e| self.idx_use(k, e.0, e.1)).max()).unwrap_or(0);
        v.max(self.last_drawn.get(k).copied().unwrap_or(0))
    }

    /// Whether the executor wrote image `k` (drew to it, stored to it or fed depth into it): its
    /// content is then its own, never filled from guest memory again.
    fn gpu_written(&self, k: &ImageKey) -> bool {
        self.drawn.contains(k) || self.write_gen.contains_key(k) || self.last_drawn.contains_key(k) || self.fed.contains_key(k)
    }

    /// `DS_NATIVE_IMAGE_CENSUS=1` (diagnosis): each image's guest span with a known extent (its
    /// base, its end, written by the GPU), for the mirror's pages inside images.
    pub fn guest_spans(&mut self) -> Vec<(u64, u64, bool)> {
        let keys: Vec<ImageKey> = self.images.iter().filter(|(_, i)| !i.n.shared).map(|(k, _)| *k).collect();
        let mut v = Vec::with_capacity(keys.len());
        for k in keys {
            if let Some(s) = self.own_span(&k) {
                v.push((k.base, k.base + s, self.gpu_written(&k)));
            }
        }
        v
    }

    /// `DS_NATIVE_IMAGE_CENSUS=1` (diagnosis): the executor's images by kind, a line: written by
    /// the GPU (targets, stores, depth fed) or textures (filled from guest memory), those of the
    /// latter unused for `keep` flips, in slabs or memory of their own, by format, and the
    /// largest.
    pub fn census_line(&self, keep: u64) -> String {
        let now = self.now;
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        let (mut n, mut all, mut slab, mut own, mut shared) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut wn, mut wb, mut tn, mut tb, mut cn, mut cb) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut zn, mut zb) = (0u64, 0u64);
        // (Sparse textures: their bytes bound and those whole images of them would hold.)
        let (mut pn, mut pb, mut pf) = (0u64, 0u64, 0u64);
        // (Textures in use whose handles in the last `keep` flips were tables' only.)
        let (mut on, mut ob) = (0u64, 0u64);
        // (The GPU's images holding content a later flip read, kept, `keeps_content`.)
        let (mut kn, mut kb) = (0u64, 0u64);
        // (Of those, kept as written in a single flip so far.)
        let (mut sn, mut sb) = (0u64, 0u64);
        // (The GPU's images no sampled view of which was used: depth, targets read otherwise.)
        let (mut un, mut ub) = (0u64, 0u64);
        let direct = |k: &ImageKey| self.view_users.get(k).and_then(|v| v.iter().filter(|e| self.idx_use(k, e.0, e.1) > 0).map(|e| self.idx_direct[e.1 as usize].get(e.0 as usize).copied().unwrap_or(0)).max()).unwrap_or(0);
        let mut by_fmt: HashMap<i32, (u64, u64)> = HashMap::default();
        let mut big: Vec<(u64, ImageKey)> = Vec::new();
        // (The working set: the bytes of the images used in the last 2 and 8 flips.)
        let (mut r2, mut r8) = (0u64, 0u64);
        for (k, img) in &self.images {
            let b = img.n.held_bytes();
            n += 1;
            all += b;
            if img.n.shared {
                shared += b;
                continue;
            }
            if img.n.slab.is_some() || img.n.sparse.is_some() { slab += b } else { own += b }
            if let Some((h, f)) = img.n.sparse_bytes() {
                pn += 1;
                pb += h;
                pf += f;
            }
            let lu = self.last_use(k);
            if lu > 0 && lu + 2 >= now {
                r2 += b;
            }
            if lu > 0 && lu + 8 >= now {
                r8 += b;
            }
            if self.gpu_written(k) {
                wn += 1;
                wb += b;
                if self.keeps_content(k) {
                    kn += 1;
                    kb += b;
                    if self.write_flips.get(k).copied().unwrap_or(0) < PER_FRAME_WRITES && !self.carried.contains(k) {
                        sn += 1;
                        sb += b;
                    }
                } else if !self.sampled_after(k, 0) {
                    un += 1;
                    ub += b;
                }
            } else {
                tn += 1;
                tb += b;
                if let Some(z) = self.ntex.get(k).map(super::tex::zeroed_bytes).filter(|&z| z > 0) {
                    zn += 1;
                    zb += z;
                }
                if self.last_use(k) + keep < now {
                    cn += 1;
                    cb += b;
                } else if direct(k) + keep < now {
                    on += 1;
                    ob += b;
                }
            }
            let e = by_fmt.entry(img.n.desc.format.as_raw()).or_insert((0, 0));
            e.0 += 1;
            e.1 += b;
            big.push((b, *k));
        }
        let mut fmts: Vec<(i32, (u64, u64))> = by_fmt.into_iter().collect();
        fmts.sort_unstable_by(|a, b| b.1 .1.cmp(&a.1 .1));
        let fmts: Vec<String> = fmts.iter().take(8).map(|(f, (c, b))| format!("{:?} {:.0} MiB ({c})", ash::vk::Format::from_raw(*f), mib(*b))).collect();
        big.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let big: Vec<String> = big
            .iter()
            .take(12)
            .filter_map(|(b, k)| {
                let img = self.images.get(k)?;
                let d = &img.n.desc;
                let lu = self.last_use(k);
                // (Its views: by heap index, sampled or storage, the latest used first.)
                let mut vu: Vec<(u64, u32, bool)> = self.view_users.get(k).map(|v| v.iter().map(|e| (self.idx_use(k, e.0, e.1), e.0, e.1)).collect()).unwrap_or_default();
                vu.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                let views: Vec<String> = vu.iter().take(3).map(|&(f, i, st)| if f == 0 { format!("{}{i} another's now", if st { "storage " } else { "" }) } else { format!("{}{i} at {}", if st { "storage " } else { "" }, now.saturating_sub(f)) }).collect();
                Some(format!("{:?} {:#x} {}x{}x{}{} {} levels {:.0} MiB {} {} (views {}: {})", d.format, k.base, d.width, d.height, d.layers, if d.ty3d { " 3d" } else if d.cube { " cube" } else { "" }, d.levels, mib(*b), if self.gpu_written(k) { "written" } else { "texture" }, if lu == 0 { "never used".to_string() } else { format!("used {} flips ago", now.saturating_sub(lu)) }, vu.len(), views.join(", ")))
            })
            .collect();
        format!("{n} images, {:.0} MiB ({:.0} in slabs, {:.0} of their own, {:.0} over another device's; used in the last 2 flips {:.0} MiB, the last 8 {:.0}); written by the GPU {wn} ({:.0} MiB; of them holding content a later flip may read {kn}, {:.0} MiB ({} seen read so, {sn} written in fewer flips than {PER_FRAME_WRITES}, {:.0} MiB), never sampled {un}, {:.0} MiB; in system memory {} ({:.0} MiB; put back under another key so far {}, made again zeroed beside one they did not fit {}; block-compressed images given their blocks as made {}, {} of them from there); given back and made again zeroed so far {}, read before the GPU wrote them again {} directly and {} named in tables; depth images fed from guest memory {} (made so far {}, put back {}, parts the CPU wrote copied in since {})), textures {tn} ({:.0} MiB; of it parts not mapped at their first fill, mips not streamed in then, {:.0} MiB in {zn}; sparse {pn}, {:.0} MiB bound of {:.0} MiB whole), of them unused for {keep} flips {cn} ({:.0} MiB) and used only through tables of views {on} ({:.0} MiB); by format: {}; the largest: {}", mib(all), mib(slab), mib(own), mib(shared), mib(r2), mib(r8), mib(wb), mib(kb), self.carried.len(), mib(sb), mib(ub), self.paged.len(), mib(self.paged_bytes), self.paged_other, self.paged_unfit, self.fed_at_make[0] + self.fed_at_make[1], self.fed_at_make[1], self.lost_gpu_remade, self.zeroed_read[0], self.zeroed_read[1], self.cpu_fed.len(), self.cpu_fed_made[0], self.cpu_fed_made[1], self.cpu_fed_parts, mib(tb), mib(zb), mib(pb), mib(pf), mib(cb), mib(ob), fmts.join(", "), big.join("; "))
    }

    /// Under video memory's pressure, after `evict_unused`: one slab drained at a time. Images
    /// given back one by one leave a slab's memory held by the few still in it (an 8 GB card's
    /// budget on this one, runs -190635 and -191659: the slabs 4.6 GB with 3.1 GB of it free,
    /// video memory 12.6-12.7 GB against a budget of 7.3; draining only slabs whose images were
    /// all unused for 8 flips gave back 7 images, nearly every slab holding one in use; at -203104
    /// the draining stopped after 7 slabs, a slab kept by a dummy made outside the registry, 1.7
    /// GB of holes at the walk's end: such a slab is given up since, `drain_empty_since`). While
    /// the slabs' free bytes come to more than a slab and a quarter of those given out, the
    /// emptiest slab holding no image the executor wrote and used in the last `keep` flips is
    /// drained: no new image is placed there (`ImageArena::set_draining`) and its images are given
    /// back, the longest unused first, at most `max_bytes` and `max_images` a call. Those in use
    /// are made again at their next use, in another slab; the slab is freed once empty. Not an
    /// image not yet filled, nor a depth image whose stencil the draws sample: a slab left with
    /// only such, or whose written image comes into use, is given up for 600 flips. Returns the
    /// images and bytes given back.
    pub fn evict_slabs(&mut self, ex: &mut Exec, keep: u64, max_bytes: u64, max_images: usize) -> (u64, u64) {
        let now = self.now;
        let stencils: HashSet<ImageKey> = self.stencil_of.values().copied().collect();
        let target = match ex.images.draining() {
            Some(s) => s,
            None => {
                let (held, used) = (ex.images.slab_bytes, ex.images.slab_used());
                // (From a slab's worth of holes while the eviction rounds give back nothing then,
                // `exec::slab_drain_first`; before 2026-12-14 from a slab and a quarter of those
                // given out, which held 790 MiB of holes at an 8 GB budget undrained, run -104124.)
                let floor = if super::exec::slab_drain_first() { 0 } else { used / 4 };
                if held.saturating_sub(used) < ::native::exec::SLAB_BYTES + floor {
                    return (0, 0);
                }
                let mut per: HashMap<u32, (u64, bool)> = HashMap::default();
                for (k, img) in &self.images {
                    for (s, _, size) in img.n.slab_ranges() {
                        let e = per.entry(s).or_insert((0, false));
                        e.0 += size;
                        if !e.1 && (self.unfilled.contains_key(k) || stencils.contains(k) || (self.gpu_written(k) && (self.last_use(k) + keep >= now || (self.keeps_content(k) && !self.pageable(k))))) {
                            e.1 = true;
                        }
                    }
                }
                // (Not a slab in system memory, a refusal's: draining it frees no video memory.)
                let pick = per.into_iter().filter(|(s, (_, bad))| !*bad && self.drain_skip.get(s).is_none_or(|&u| u <= now) && !ex.images.slab_alone(*s) && !ex.images.slab_in_system(*s)).min_by_key(|(_, (used, _))| *used).map(|(s, _)| s);
                let Some(s) = pick else { return (0, 0) };
                ex.images.set_draining(Some(s));
                self.stats.slabs_draining += 1;
                s
            }
        };
        let (mut imgs, mut stuck) = (Vec::new(), 0u32);
        for (k, img) in &self.images {
            if !img.n.slab_ranges().iter().any(|x| x.0 == target) {
                continue;
            }
            if self.unfilled.contains_key(k) || stencils.contains(k) {
                stuck += 1;
                continue;
            }
            let at = self.last_use(k);
            if self.gpu_written(k) && (at + keep >= now || (self.keeps_content(k) && !self.pageable(k))) {
                stuck = u32::MAX;
                break;
            }
            imgs.push((at, *k));
        }
        // (None of the registry's images left in it, yet the slab stands: given up once their
        // ranges are long back, `drain_empty_since`.)
        let stranded = imgs.is_empty() && stuck == 0 && {
            let since = match self.drain_empty_since {
                Some((s, f)) if s == target => f,
                _ => {
                    self.drain_empty_since = Some((target, now));
                    now
                }
            };
            now > since + 60
        };
        if stuck == u32::MAX || (imgs.is_empty() && stuck > 0) || stranded {
            ex.images.set_draining(None);
            self.drain_skip.insert(target, now + 600);
            self.stats.drain_gaveup += 1;
            return (0, 0);
        }
        imgs.sort_unstable_by_key(|x| x.0);
        let (mut n, mut bytes) = (0u64, 0u64);
        for (_, k) in imgs {
            if n as usize >= max_images || bytes >= max_bytes {
                break;
            }
            let gw = self.gpu_written(&k);
            let kept = gw && self.keeps_content(&k);
            if kept && !(self.pageable(&k) && self.page_out(ex, k)) {
                continue;
            }
            if let Some(b) = self.retire_one(ex, k, "a slab drained") {
                self.written.remove(&k);
                self.drawn.remove(&k);
                self.fed.remove(&k);
                self.layout_gen += 1;
                self.write_gen.remove(&k);
                self.last_drawn.remove(&k);
                self.written_at.remove(&k);
                if gw && !kept {
                    self.lost_gpu.insert((k.base, k.width, k.height));
                }
                if !gw {
                    self.evicted_at.insert(k, now);
                }
                n += 1;
                bytes += b;
            }
        }
        if self.evicted_at.len() > 65_536 {
            let cut = now.saturating_sub(3_600);
            self.evicted_at.retain(|_, f| *f >= cut);
        }
        self.stats.evicted += n;
        self.stats.evicted_bytes += bytes;
        self.stats.slab_drained += n;
        (n, bytes)
    }

    /// The T# and view registered at heap index `i` (`storage`: the storage heap's).
    pub fn registered(&self, i: u32, storage: bool) -> Option<([u32; 8], View)> {
        self.dense_get(i, storage).copied()
    }

    /// `registered`'s dense table.
    #[inline]
    fn dense_get(&self, i: u32, storage: bool) -> Option<&([u32; 8], View)> {
        self.dense[storage as usize].get(i as usize).and_then(|x| x.as_ref())
    }

    /// A T# and view registered at heap index `i` (`register`, `local_index`) into `sampled` or
    /// `storage`, and its index under its base in `by_base` (out of its old one's): the entry it
    /// replaced.
    fn t_insert(&mut self, i: u32, raw: [u32; 8], v: View) -> Option<([u32; 8], View)> {
        let prev = if v.storage { self.storage.insert(i, (raw, v)) } else { self.sampled.insert(i, (raw, v)) };
        if !v.storage && prev.is_none_or(|(r, _)| r != raw) {
            super::tex::prepare_view(raw);
        }
        let base = Tsharp::decode(&raw).base;
        let e = (i, v.storage);
        if let Some((p, _)) = prev {
            let old = Tsharp::decode(&p).base;
            if old == base {
                return prev;
            }
            if let Some(l) = self.by_base.get_mut(&old) {
                l.retain(|&x| x != e);
                if l.is_empty() {
                    self.by_base.remove(&old);
                }
            }
        }
        let l = self.by_base.entry(base).or_default();
        if !l.contains(&e) {
            l.push(e);
        }
        prev
    }

    /// The T#s registered with base `base` (`by_base`): (storage, T# and view) each.
    fn ts_at(&self, base: u64) -> impl Iterator<Item = (bool, &([u32; 8], View))> + '_ {
        self.by_base.get(&base).into_iter().flatten().filter_map(move |&(i, st)| if st { self.storage.get(&i) } else { self.sampled.get(&i) }.map(|x| (st, x)))
    }

    /// A T# and view registered at heap index `i` into the dense tables (`register`,
    /// `local_index`), with a storage view's image key.
    fn dense_set(&mut self, i: u32, raw: [u32; 8], v: View) {
        let d = &mut self.dense[v.storage as usize];
        if d.len() <= i as usize {
            d.resize((i as usize + 1).next_power_of_two(), None);
        }
        d[i as usize] = Some((raw, v));
        if v.storage {
            if self.dense_key.len() <= i as usize {
                self.dense_key.resize((i as usize + 1).next_power_of_two(), None);
            }
            self.dense_key[i as usize] = Images::key_of(&Tsharp::decode(&raw));
        }
    }

    /// An index of the executor's own for a T# the title wrote after submitting
    /// (`exec::Run::redo_tsharps`), from the top of the view's heap, which the title's registry
    /// leaves free (`HEAP_SAMPLED_LOCAL`, `HEAP_STORAGE_LOCAL`): the same T# and view, the same
    /// index. None once that part is full.
    pub fn local_index(&mut self, raw: [u32; 8], view: View) -> Option<u32> {
        let key = (::native::record::image_identity(&raw), view);
        if let Some(&i) = self.local.get(&key) {
            return Some(i);
        }
        let (s, c) = (view.storage as usize, super::shadow::class_slot(view.class));
        let n = if view.mips { MIP_VIEWS } else { 1 };
        let (_, (floor, top)) = ::native::gpu::heap_parts(view.storage, view.class);
        let next = if self.local_next[s][c] == 0 { top } else { self.local_next[s][c] };
        if next < floor + n {
            return None;
        }
        let i = next - n;
        self.local_next[s][c] = i;
        self.t_insert(i, raw, view);
        self.dense_set(i, raw, view);
        self.local.insert(key, i);
        Some(i)
    }

    /// An index of the executor's own part of the heap (`local_index`'s, from the top) for a
    /// view of native's own images (the upscalers' stage B): no T# behind it, so nothing of the
    /// title's names it but the records native patches. None once that part is full.
    pub fn own_index(&mut self, storage: bool, class: rdna::translate::NumClass) -> Option<u32> {
        let (s, c) = (storage as usize, super::shadow::class_slot(class));
        let (_, (floor, top)) = ::native::gpu::heap_parts(storage, class);
        let next = if self.local_next[s][c] == 0 { top } else { self.local_next[s][c] };
        if next < floor + 1 {
            return None;
        }
        let i = next - 1;
        self.local_next[s][c] = i;
        Some(i)
    }

    /// Whether sampled heap index `i` holds a depth view made and current (`make_view`'s depth
    /// surfaces; a made view is not made again by `prepare`): a depth-compare program's command
    /// binding it takes its variant that compares on the GPU's sampler (`exec::Run::depth_entries`).
    pub fn view_is_depth(&self, i: u32) -> bool {
        i != 0 && self.made.is_ok(i, 0) && self.idx_owner[0].get(i as usize).copied().flatten().is_some_and(|k| crate::gpu::images::is_depth(k.format))
    }

    /// The image sampled heap index `i`'s view was made of, and whether that view is made and
    /// current (diagnosis: `DS_NATIVE_CMP_LOG`, the images compares read).
    pub fn view_owner(&self, i: u32) -> (Option<ImageKey>, bool) {
        (self.idx_owner[0].get(i as usize).copied().flatten(), i != 0 && self.made.is_ok(i, 0))
    }

    /// When the GPU last wrote image `k` (the executor's flip, `note_written`) and the program
    /// that last stored to it, if any (diagnosis, `DS_NATIVE_CMP_LOG`).
    pub fn gpu_writes(&self, k: &ImageKey) -> (Option<u64>, Option<u64>) {
        (self.written_at.get(k).copied(), self.written.get(k).copied())
    }

    /// The image heap index `i`'s view was made of (`storage`: a storage view's), if it holds one
    /// (diagnosis: `native stalescan`).
    pub fn view_owner_of(&self, i: u32, storage: bool) -> Option<ImageKey> {
        if i == 0 {
            return None;
        }
        self.idx_owner[storage as usize].get(i as usize).copied().flatten()
    }

    /// The latest other image the executor holds at `k`'s base that the GPU wrote more than a flip
    /// after `k`'s last GPU write (or ever, where the GPU never wrote `k`), with its flip and
    /// `k`'s: content a read of `k` misses when the two stand for one surface (diagnosis: `native
    /// stalescan`).
    pub fn written_beside(&self, k: &ImageKey) -> Option<(ImageKey, u64, Option<u64>)> {
        let wk = self.written_at.get(k).copied();
        self.at_base
            .get(&k.base)?
            .iter()
            .filter(|x| *x != k && self.images.contains_key(*x))
            .filter_map(|x| self.written_at.get(x).map(|&w| (*x, w)))
            .filter(|&(_, w)| w > wk.unwrap_or(0) + 1)
            .max_by_key(|&(_, w)| w)
            .map(|(x, w)| (x, w, wk))
    }

    /// The executor's image behind heap index `i`'s view (`storage`: a storage view's) and its
    /// key: the T# registered there, resolved (the upscalers' inputs and outputs, found by a
    /// record's handles).
    pub fn image_at(&self, i: u32, storage: bool) -> Option<(ImageKey, &::native::exec::NImage)> {
        if i == 0 {
            return None;
        }
        let (raw, _) = self.registered(i, storage)?;
        let k = Images::key_of(&Tsharp::decode(&raw))?;
        // (A texture over a depth surface reads that surface's depth, as its view is made (the
        // view route's `depth_key`): that image. Until 2026-12-11 the image of the texture's own
        // format was given where one had been made before the surface (the scene's depth read
        // as R32_SFLOAT at 2560x1440: an image no draw wrote, the upscaler's depth), and none
        // where none had (after a change of the render size: FSR passed over, run -234212).)
        if !storage {
            let depth = self.at_base.get(&k.base).and_then(|v| v.iter().filter(|d| crate::gpu::images::is_depth(d.format) && d.width == k.width && d.height == k.height && self.images.contains_key(d)).max_by_key(|d| d.layers).copied());
            if let Some(dk) = depth {
                return self.images.get(&dk).map(|img| (dk, &img.n));
            }
        }
        let rk = self.resolved(&k);
        self.images.get(&rk).map(|img| (rk, &img.n))
    }

    /// Why `image_at` found no image at heap index `i` (diagnosis): the step that failed, the key,
    /// what it resolves to and the images at its base.
    pub fn image_at_why(&self, i: u32, storage: bool) -> String {
        let Some((raw, _)) = self.registered(i, storage) else { return format!("index {i}: nothing registered") };
        let Some(k) = Images::key_of(&Tsharp::decode(&raw)) else { return format!("index {i}: its T# has no key ({raw:08x?})") };
        let rk = self.resolved(&k);
        let fmt = |k: &ImageKey| format!("{:#x} {:?} {}x{} l{} m{}", k.base, k.format, k.width, k.height, k.layers, k.levels);
        let here: Vec<String> = self.at_base.get(&k.base).map(|v| v.iter().map(|x| format!("{}{}", fmt(x), if self.images.contains_key(x) { "" } else { " (not made)" })).collect()).unwrap_or_default();
        format!("index {i}: key {}{}, {}; at its base: [{}]", fmt(&k), if rk != k { format!(" resolved to {}", fmt(&rk)) } else { String::new() }, if self.images.contains_key(&rk) { "made" } else { "not made" }, here.join("; "))
    }

    /// The class of the view registered at heap index `i` (`exec::Run::image_classes`).
    pub fn view_class(&self, i: u32, storage: bool) -> Option<NumClass> {
        if i == 0 {
            return None;
        }
        self.dense_get(i, storage).map(|(_, v)| v.class)
    }

    /// The views made ahead since the last call (`Exec::image_view_ahead`) put with their images'
    /// (`view_users`, destroyed with them); one that could not be made is made again at its
    /// index's next use, the dummy written there meanwhile.
    pub fn views_collect(&mut self, ex: &mut Exec) {
        if self.pending_views.is_empty() {
            return;
        }
        for (n, r) in ex.views_made() {
            let Some((key, i, st)) = self.pending_views.remove(&n) else {
                continue;
            };
            if self.pending_by_key.get(&key).is_some_and(|&m| m <= n) {
                self.pending_by_key.remove(&key);
            }
            match r {
                Ok(v) => {
                    self.views.push(v);
                    let users = self.view_users.entry(key).or_default();
                    match users.iter_mut().find(|e| e.0 == i && e.1 == st) {
                        Some(e) => e.2.push(v),
                        None => users.push((i, st, vec![v])),
                    }
                }
                Err(e) => {
                    self.stats.failed += 1;
                    *self.why.entry(e.chars().take(60).collect()).or_insert(0) += 1;
                    if self.stats.failed <= 16 {
                        crate::warn!("native exec: a view made ahead at index {i}{} not made: {e}", if st { " (storage)" } else { "" });
                    }
                    self.made.remove(&(i, st as u32));
                }
            }
        }
    }

    /// A view `make_view` made, in the census (`view_census`).
    fn vc_note(&mut self, image: u64, p: [u32; 11], ns: u64, fresh: bool, i: u32, storage: bool) {
        let vc = &mut self.vc;
        vc.made += 1;
        vc.ns += ns;
        vc.fresh += fresh as u32;
        vc.storage += storage as u32;
        if !vc.seen.insert((i, storage)) {
            vc.again += 1;
        }
        let a = vc.alive.entry(image).or_default();
        if a.contains(&p) {
            vc.alike += 1;
        } else {
            a.push(p);
        }
    }

    /// At each flip, the census's (`view_census`): the views made since the last, logged when
    /// many or slow, and the totals every 600 flips.
    pub fn census_flip(&mut self, whole: u64, sparse: u64) {
        if !view_census() {
            return;
        }
        let vc = &mut self.vc;
        let now = self.now;
        if vc.made >= 32 || vc.ns >= 4_000_000 {
            vc.heavy += 1;
            crate::info!("native exec: views at flip {now} (title flip {}): {} made in {:.2} ms ({} storage), {} over images made for them, {} at indices made before, {} alike a view alive", self.title_flip, vc.made, vc.ns as f64 / 1e6, vc.storage, vc.fresh, vc.again, vc.alike);
        }
        let flip = [vc.made as u64, vc.ns, vc.fresh as u64, vc.again as u64, vc.alike as u64, vc.storage as u64];
        for (t, x) in vc.total.iter_mut().zip(flip) {
            *t += x;
        }
        (vc.made, vc.ns, vc.fresh, vc.again, vc.alike, vc.storage) = (0, 0, 0, 0, 0, 0);
        if now % 600 == 0 && vc.total[0] > 0 {
            let t = vc.total;
            crate::info!("native exec: views by flip {now}: {} made in {:.1} ms ({} storage; {} flips of many), {} over images made for them, {} at indices made before, {} alike a view alive; {} images with views", t[0], t[1] as f64 / 1e6, t[5], vc.heavy, t[2], t[3], t[4], vc.alive.len());
            let kinds = ["sparse", "main's memory", "slab", "own memory", "other"];
            let by: Vec<String> = (0..10).filter(|&j| vc.by_kind[j][0] > 0).map(|j| format!("{} {}: {} in {:.1} ms ({} slow)", kinds[j / 2], if j % 2 == 1 { "made for it" } else { "made before" }, vc.by_kind[j][0], vc.by_kind[j][1] as f64 / 1e6, vc.by_kind[j][2])).collect();
            crate::info!("native exec: views by flip {now}, by image: {}", by.join(", "));
            let names = ["sparse binds", "sparse images made ahead", "memory allocations", "pipelines made", "no long driver call"];
            let ov: Vec<String> = (0..5).filter(|&j| vc.overlap[j][0] > 0).map(|j| format!("{}: {} in {:.1} ms ({} slow)", names[j], vc.overlap[j][0], vc.overlap[j][1] as f64 / 1e6, vc.overlap[j][2])).collect();
            crate::info!("native exec: views by flip {now}, by the driver calls on other threads during them: {}; the slow ones on a CPU {:.1} ms of {:.1}", ov.join(", "), vc.slow_on_cpu[1] as f64 / 1e6, vc.slow_on_cpu[0] as f64 / 1e6);
            let ld = |a: &[std::sync::atomic::AtomicU64; 3]| a.each_ref().map(|x| x.load(std::sync::atomic::Ordering::Relaxed));
            let (m, w) = (ld(&::native::exec::views_ahead::MADE), ld(&::native::exec::views_ahead::WAITS));
            crate::info!("native exec: views by flip {now}: sparse textures made {sparse}, {whole} of them with none of their shape made ahead; views made ahead {} in {:.1} ms ({:.2} at most), the submissions' waits for them {} in {:.1} ms ({:.2} at most)", m[0], m[1] as f64 / 1e6, m[2] as f64 / 1e6, w[0], w[1] as f64 / 1e6, w[2] as f64 / 1e6);
        }
    }

    fn ensure_view(&mut self, ex: &mut Exec, i: u32, storage: bool) -> Result<(), String> {
        if i == 0 {
            return Ok(());
        }
        let k = (i, storage as u32);
        let slots = &mut self.idx_flip[storage as usize];
        if slots.len() <= i as usize {
            slots.resize((i as usize + 1).next_power_of_two(), 0);
        }
        self.prev_use = slots[i as usize];
        slots[i as usize] = self.now;
        if self.cur_handle.0 != 3 {
            let d = &mut self.idx_direct[storage as usize];
            if d.len() <= i as usize {
                d.resize((i as usize + 1).next_power_of_two(), 0);
            }
            d[i as usize] = self.now;
        }
        if !storage && !self.zeroed_unread.is_empty() {
            self.zeroed_check(i);
        }
        if self.made.is_ok(i, k.1) {
            return Ok(());
        }
        if let Some(r) = self.made.get(&k) {
            return r.clone();
        }
        let r = self.make_view(ex, i, storage);
        if !storage && r.is_ok() && !self.zeroed_unread.is_empty() {
            self.zeroed_check(i);
        }
        if let Err(e) = &r {
            self.stats.failed += 1;
            *self.why.entry(e.chars().take(60).collect()).or_insert(0) += 1;
        }
        // (Diagnosis: a view of an image wider or taller than 8192, its T#, heap index, handle and
        // program; a T# of floats made 0.56-2.6 GB images at the level load, NATIVE-FINDINGS
        // 2026-12-03.)
        if self.giants_logged < 24 {
            let raw = if storage { self.storage.get(&i) } else { self.sampled.get(&i) }.map(|(r, _)| *r);
            if let Some((raw, key)) = raw.and_then(|r| Images::key_of(&Tsharp::decode(&r)).map(|k| (r, k))) {
                if (key.width > 8192 || key.height > 8192) && !self.dummy_at.contains(&(i, storage)) {
                    self.giants_logged += 1;
                    crate::info!("native exec: a giant view: index {i}{} of program {:016x} (handle kind {}, entry {}) at flip {}: {:#x} {}x{}x{} {:?}, T# {:08x?} ({})", if storage { " (storage)" } else { "" }, self.cur_writer, self.cur_handle.0, self.cur_handle.1, self.title_flip, key.base, key.width, key.height, key.layers, key.format, raw, if r.is_ok() { "made" } else { "not made" });
                }
            }
        }
        // (A view left null for memory not readable then is made again at its next use: a
        // streamed texture's memory is mapped later, and its view made before stayed a null one
        // for good, a 128x128x64 BC7 array a material pass samples among them, run -005118.)
        if !self.unreadable_view.remove(&k) {
            self.made.insert(k, r.clone());
        } else {
            self.stats.null_retries += 1;
        }
        r
    }

    /// Diagnosis: heap index `i` given a view of `key`'s image where it held another image's
    /// view that work the GPU has not finished may read (the index used at or after the oldest
    /// submission not seen done): the heap is written at once, so that work reads the new view,
    /// of an image whose fill and first layout come after it. Counted and logged.
    fn slot_check(&mut self, ex: &Exec, i: u32, storage: bool, key: &ImageKey) {
        let Some(img) = self.images.get(key) else { return };
        let raw = vk::Handle::as_raw(img.n.image);
        let v = &mut self.slot_img[storage as usize];
        if v.len() <= i as usize {
            v.resize((i as usize + 1).next_power_of_two(), 0);
        }
        let old = std::mem::replace(&mut v[i as usize], raw);
        let from = ex.pending_from().saturating_sub(1);
        if old == 0 || old == raw || self.prev_use == 0 || self.prev_use < from {
            return;
        }
        self.slot_swaps[storage as usize] += 1;
        let n = self.slot_swaps[0] + self.slot_swaps[1];
        if n <= 40 || n.is_power_of_two() {
            crate::info!("native exec: heap index {i}{} made again at flip {} with a view of another image, {:#x} {}x{}x{} {:?} ({} levels), while work from flip {from} on may still read the old one (the index last used at flip {}; program {:016x}, handle kind {}, entry {}; {n} so far)", if storage { " (storage)" } else { "" }, self.now, key.base, key.width, key.height, key.layers, key.format, key.levels, self.prev_use, self.cur_writer, self.cur_handle.0, self.cur_handle.1);
        }
    }

    /// Diagnosis: sampled heap index `i` made ready while its image is one of the GPU's made
    /// again zeroed and not written since (`zeroed_unread`): a read of lost content, logged.
    fn zeroed_check(&mut self, i: u32) {
        let Some(k) = self.idx_owner[0].get(i as usize).copied().flatten() else { return };
        let Some(at) = self.zeroed_unread.remove(&k) else { return };
        let table = self.cur_handle.0 == 3;
        self.zeroed_read[table as usize] += 1;
        let n = self.zeroed_read[0] + self.zeroed_read[1];
        if n <= 40 || n.is_power_of_two() {
            crate::info!("native exec: the GPU's image {:#x} {}x{}x{} {:?}, made again zeroed at flip {at}, read at flip {} before the GPU wrote it ({}, program {:016x}): its content lost ({n} so far)", k.base, k.width, k.height, k.layers, k.format, self.now, if table { "named in a table of views" } else { "directly" }, self.cur_writer);
        }
    }

    fn ensure_sampler(&mut self, ex: &mut Exec, i: u32) -> Result<(), String> {
        let k = (i, 2);
        if self.made.is_ok(i, 2) {
            return Ok(());
        }
        if let Some(r) = self.made.get(&k) {
            return r.clone();
        }
        let r: Result<(), String> = (|| {
            let (s, kind) = self.samplers.get(&i).copied().ok_or_else(|| format!("sampler {i} not given by the registry"))?;
            // (The player's texture filtering and the upscalers' bias they were made for; none for
            // a program's explicit-level samples, `Handle::unbiased`.)
            let (aniso_pc, bias16) = self.sampler_gen;
            let smp = ex.gpu.sampler_from(&s, kind == 1, aniso_pc, if kind == 2 { 0 } else { bias16 })?;
            ex.heap_put(HEAP_SAMPLERS, i, vk::ImageView::null(), smp);
            self.made_samplers.push(smp);
            self.stats.samplers += 1;
            Ok(())
        })();
        if let Err(e) = &r {
            self.stats.failed += 1;
            *self.why.entry(e.chars().take(60).collect()).or_insert(0) += 1;
        }
        self.made.insert(k, r.clone());
        r
    }

    /// Makes what a dispatch's handles name (its record's indices) and notes
    /// the images it binds for storage as written by `writer`.
    /// `alias_log`: sampled view `idx` against the images stored to at its base since its image was.
    /// A dispatch's buffer stores into the memory of an image named by `DS_NATIVE_EXEC_IMAGE_USERS`
    /// (diagnosis), logged at the store: texels the executor's image of it never sees (its images
    /// are their own, apart from the mirror).
    /// The texels (level, layer, x, y) of `k` whose first byte a strided store reaches: an element
    /// of `size` bytes every `stride` bytes from `from`, placed by the image's swizzle (its T#'s,
    /// from the views bound so far, `sw_mode_of`): the texels starting `sub` bytes into an element
    /// (an element of several texels written a position at a time, two 4-byte ints over an R32
    /// image or 8 bytes over an R8 one among them: until
    /// 2026-12-14 only an element of one texel, the others' fills left out, the history kept old
    /// bytes in three faulty players' sessions). None when its T# or layout is unknown, the element
    /// is not whole texels, or the image is 3D, block-compressed or depth other than D32 (a depth
    /// chain's level reset so, 12-11's runs and an RTX 5070 Ti's flickering session). Cached: the title resets
    /// the same history images this way again and again.
    /// Why `strided_texels` gives none for these (its first failing condition), for the log.
    pub fn strided_why(&mut self, k: &ImageKey, stride: u32, size: usize, unit: usize) -> String {
        if k.ty3d {
            return "a volume image".into();
        }
        if unit == 0 || !unit.is_power_of_two() || size % unit != 0 || stride as usize % unit != 0 {
            return format!("its element ({size} bytes every {stride}) not whole texels of {unit} bytes");
        }
        if (k.width as u64) * (k.height as u64) * (k.layers.max(1) as u64) > 1 << 24 {
            return "more than 16 M texels".into();
        }
        let Some(sw) = self.sw_mode_of(k) else { return "its swizzle not known (no T# of it bound so far)".into() };
        if crate::gpu::tiling::layout(sw, unit.trailing_zeros(), k.width, k.height, k.levels.max(1), false).is_none() {
            return format!("no layout for its swizzle mode {sw}");
        }
        "more than 16 M texels at one position".into()
    }

    pub fn strided_texels(&mut self, k: &ImageKey, from: u64, stride: u32, size: usize, unit: usize, sub: usize) -> Option<std::sync::Arc<Vec<(u32, u32, u32, u32)>>> {
        if k.ty3d || unit == 0 || size % unit != 0 || size == 0 || size > stride as usize || sub % unit.max(1) != 0 || sub >= size || !unit.is_power_of_two() || stride == 0 || stride as usize % unit != 0 || k.base < from || block_format(k.format) || (crate::gpu::images::is_depth(k.format) && !(super::exec::fill_wide() && k.format == ash::vk::Format::D32_SFLOAT)) {
            return None;
        }
        // (At most 16 M texels scanned a position: a large image's fill left out past it.)
        if (k.width as u64) * (k.height as u64) * (k.layers.max(1) as u64) > 1 << 24 {
            return None;
        }
        let sw = self.sw_mode_of(k)?;
        let rel = k.base - from;
        let key = (*k, sw, stride, rel, sub);
        if let Some(v) = self.strided.get(&key) {
            return Some(v.clone());
        }
        let lay = crate::gpu::tiling::layout(sw, unit.trailing_zeros(), k.width, k.height, k.levels.max(1), false)?;
        let mut out = Vec::new();
        for level in 0..k.levels.max(1) {
            let (w, h) = ((k.width >> level).max(1), (k.height >> level).max(1));
            for layer in 0..k.layers.max(1) {
                for y in 0..h {
                    for x in 0..w {
                        if (lay.offset(level as usize, layer, x, y) + rel) % (stride as u64) == sub as u64 {
                            out.push((level, layer, x, y));
                        }
                    }
                }
                // (As many as the scan: the texel scatter writes any count, 2026-12-15.)
                if out.len() > 1 << 24 {
                    return None;
                }
            }
        }
        let v = std::sync::Arc::new(out);
        if self.strided.len() > 64 {
            self.strided.clear();
        }
        self.strided.insert(key, v.clone());
        Some(v)
    }

    /// The bytes of guest memory `k` spans, from a T# of it among the views bound so far
    /// (`gpu::images::guest_size`, as main works out its own images' spans): the executor's fills
    /// find an image's extent so when main's cache keeps no record of it. Main forgets the GPU's own
    /// images at a level's reload and, in alone mode, never meets them again: every clear of the
    /// fog's froxel volume was then left out (no span), the fog's additive draws piled up frame on
    /// frame and the picture went to a flat fog after a death or a forced reload (2026-11-30).
    pub fn own_span(&mut self, k: &ImageKey) -> Option<u64> {
        if let Some(&s) = self.spans.get(k) {
            return Some(s);
        }
        let mut found = None;
        for (_, (raw, _)) in self.ts_at(k.base) {
            let t = Tsharp::decode(raw);
            let Some(kk) = Images::key_of(&t) else { continue };
            if kk.base != k.base || kk.width != k.width || kk.height != k.height || kk.ty3d != k.ty3d || kk.layers < k.layers {
                continue;
            }
            if let Some(s) = crate::gpu::images::guest_size(&t) {
                if kk == *k {
                    found = Some(s);
                    break;
                }
                found = found.or(Some(s));
            }
        }
        if let Some(s) = found {
            if self.spans.len() > 8192 {
                self.spans.clear();
            }
            self.spans.insert(*k, s);
        }
        found
    }

    /// The swizzle mode of `k`'s T# among the views bound so far (the same format first).
    fn sw_mode_of(&self, k: &ImageKey) -> Option<u32> {
        let mut any = None;
        for (_, (raw, _)) in self.ts_at(k.base) {
            let t = Tsharp::decode(raw);
            if let Some(kk) = Images::key_of(&t) {
                if kk.base == k.base && kk.width == k.width && kk.height == k.height && kk.ty3d == k.ty3d {
                    if kk.format == k.format {
                        return Some(t.sw_mode);
                    }
                    any = Some(t.sw_mode);
                }
            }
        }
        any
    }

    pub fn note_buffer_stores(&mut self, ranges: &[(u64, u64)], writer: u64) {
        if (image_users().is_empty() && self.traced_inputs.is_empty()) || ranges.is_empty() || self.title_flip < trace_from() {
            return;
        }
        let mut keys: Vec<ImageKey> = self.traced_inputs.iter().copied().collect();
        for &b in image_users() {
            if let Some(k) = self.images.keys().find(|k| k.base == b).copied() {
                keys.push(k);
            }
        }
        for k in keys {
            let bytes = k.width as u64 * k.height as u64 * k.layers.max(1) as u64 * texel_size(k.format).max(1) as u64;
            for &(a, n) in ranges {
                if a < k.base + bytes.max(1) && k.base < a.saturating_add(n) {
                    static NB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if NB.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 300 {
                        crate::info!("native exec: buffer store at flip {}: program {writer:016x} stores {a:#x}+{n:#x} into the memory of image {:#x} {}x{}x{} {:?}", self.title_flip, k.base, k.width, k.height, k.layers, k.format);
                    }
                }
            }
        }
    }

    fn alias_check(&mut self, idx: u32, writer: u64) {
        if idx == 0 || self.bc_over_seen.len() > 600 {
            return;
        }
        let Some(key) = self.sampled.get(&idx).and_then(|(raw, _)| Images::key_of(&Tsharp::decode(raw))) else { return };
        let k = self.resolved(&key);
        let mine = self.write_gen.get(&k).copied().unwrap_or(0);
        let newer: Vec<ImageKey> = self.at_base.get(&k.base).map(|v| v.iter().filter(|o| **o != k && self.write_gen.get(*o).is_some_and(|&g| g > mine)).copied().collect()).unwrap_or_default();
        for o in newer {
            let tag = (k.base ^ (o.width as u64) << 40 ^ (o.format.as_raw() as u64) << 48, writer ^ 0xA11A5);
            if self.bc_over_seen.insert(tag) {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 300 {
                    let by = self.written.get(&o).copied().unwrap_or(0);
                    crate::info!("native exec: alias at flip {}: program {writer:016x} samples {:#x} {}x{}x{} {:?} ({} levels; its last store {}) while {}x{}x{} {:?} ({} levels) at that base was stored after it by {by:016x}", self.title_flip, k.base, k.width, k.height, k.layers, k.format, k.levels, if mine == 0 { "none".to_string() } else { format!("#{mine}") }, o.width, o.height, o.layers, o.format, o.levels);
                }
            }
        }
    }

    pub fn prepare(&mut self, ex: &mut Exec, layout: &Layout, rec: &[u32], writer: u64) -> Result<(), String> {
        // (`DS_NATIVE_EXEC_IMAGE_USERS=<base>+<base>`: every program that samples or stores
        // those images, a line each time, in the executor's order.)
        if !image_users().is_empty() && self.title_flip >= trace_from() && USERS_LOGGED.load(std::sync::atomic::Ordering::Relaxed) < 400 {
            for h in &layout.handles {
                let idx = rec.get(h.at as usize).copied().unwrap_or(0);
                let storage = matches!(h.kind, HandleKind::Storage { .. } | HandleKind::StorageMips { .. });
                let raw = if storage { self.storage.get(&idx) } else { self.sampled.get(&idx) }.map(|(r, _)| *r);
                if let Some(k) = raw.and_then(|r| Images::key_of(&Tsharp::decode(&r))) {
                    if image_users().contains(&k.base) {
                        USERS_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::info!("native exec: image {:#x} {}x{}x{} {:?} {} by {writer:016x} at flip {} (view {idx}{})", k.base, k.width, k.height, k.layers, k.format, if storage { "stored" } else { "sampled" }, self.title_flip, if self.dummy_at.contains(&(idx, storage)) { ", a dummy" } else { "" });
                    }
                }
            }
        }
        if !prog_binds().is_empty() && prog_binds().contains(&writer) && BINDS_LOGGED.load(std::sync::atomic::Ordering::Relaxed) < 600 {
            let mut parts = Vec::new();
            for h in &layout.handles {
                if !matches!(h.kind, HandleKind::Sampled { .. } | HandleKind::Sampled3dOr2d { .. } | HandleKind::Storage { .. } | HandleKind::StorageMips { .. }) {
                    continue;
                }
                let idx = rec.get(h.at as usize).copied().unwrap_or(0);
                let storage = matches!(h.kind, HandleKind::Storage { .. } | HandleKind::StorageMips { .. });
                let raw = if storage { self.storage.get(&idx) } else { self.sampled.get(&idx) }.map(|(r, _)| *r);
                match raw.and_then(|r| Images::key_of(&Tsharp::decode(&r))) {
                    Some(k) => {
                        // (The image it resolves to, when another: `resolve`'s aliases.)
                        let r = self.resolved(&k);
                        let to = if r != k { format!(" -> {:#x} {}x{}x{} {:?}", r.base, r.width, r.height, r.layers, r.format) } else { String::new() };
                        parts.push(format!("{}{idx} {:#x} {}x{}x{} {:?}{to}", if storage { "s" } else { "t" }, k.base, k.width, k.height, k.layers, k.format));
                    }
                    None => parts.push(format!("{}{idx} none", if storage { "s" } else { "t" })),
                }
            }
            // (A line for each set of images the program is met with, once: the TAA's history
            // images alternate.)
            static SEEN: parking_lot::Mutex<Option<HashSet<(u64, String)>>> = parking_lot::Mutex::new(None);
            let line = parts.join("; ");
            let mut g = SEEN.lock();
            let m = g.get_or_insert_with(HashSet::default);
            if m.insert((writer, line.clone())) {
                BINDS_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::info!("native exec: binds of {writer:016x} at flip {}: {line}", self.title_flip);
            }
        }
        self.cur_writer = writer;
        for h in &layout.handles {
            let at = h.at as usize;
            let get = |k: usize| rec.get(at + k).copied().unwrap_or(0);
            match h.kind {
                HandleKind::Sampled { .. } => {
                    self.cur_handle = (0, 0);
                    self.ensure_view(ex, get(0), false)?;
                    if alias_log() {
                        self.alias_check(get(0), writer);
                    }
                    // (A traced program's inputs, for `note_buffer_stores`.)
                    if traced(writer) && self.traced_inputs.len() < 64 {
                        if let Some(key) = self.sampled.get(&get(0)).and_then(|(raw, _)| Images::key_of(&Tsharp::decode(raw))) {
                            let k = self.resolved(&key);
                            self.traced_inputs.insert(k);
                        }
                    }
                    // (The other order: a block-compressed image sampled where a program stored an
                    // uncompressed view before.)
                    if let Some(key) = bc_log().then(|| self.sampled.get(&get(0))).flatten().and_then(|(raw, _)| Images::key_of(&Tsharp::decode(raw))).filter(|k| block_format(k.format)) {
                        let stored: Vec<(ImageKey, u64)> = self.written.iter().filter(|(o, _)| o.base == key.base && !block_format(o.format)).map(|(o, w)| (*o, *w)).collect();
                        if !stored.is_empty() && self.bc_over_seen.insert((key.base, writer ^ 0x5A)) && self.bc_over_seen.len() <= 200 {
                            crate::info!("native exec: program {writer:016x} samples {:?} {}x{}x{} ({} levels) at {:#x} where uncompressed views were stored: {}", key.format, key.width, key.height, key.layers, key.levels, key.base, stored.iter().map(|(o, w)| format!("{:?} {}x{}x{} by {w:016x}", o.format, o.width, o.height, o.layers)).collect::<Vec<_>>().join(", "));
                        }
                    }
                    // (`DS_NATIVE_EXEC_DUMP_SAMPLED=1`, diagnosis: a frame dump takes the float
                    // images a program only samples too, its first sampler's program as the writer
                    // with the top bit set: a pass's inputs beside its outputs.)
                    if self.frame_touched.is_some() && dump_sampled() {
                        if let Some((raw, _)) = self.sampled.get(&get(0)) {
                            if let Some(key) = Images::key_of(&Tsharp::decode(raw)).filter(|k| matches!(k.format, vk::Format::R16G16B16A16_SFLOAT | vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::R32G32B32A32_SFLOAT) || (dump_sampled_kind() >= 2 && !crate::gpu::images::is_depth(k.format) && !block_format(k.format))) {
                                let k = self.resolved(&key);
                                if let Some((order, by)) = self.frame_touched.as_mut() {
                                    if by.insert(k, writer | (1 << 63)).is_none() {
                                        order.push(k);
                                    }
                                }
                            }
                        }
                    }
                }
                HandleKind::Sampled3dOr2d { .. } => {
                    self.cur_handle = (1, 0);
                    self.ensure_view(ex, get(0), false)?;
                    self.cur_handle = (1, 1);
                    self.ensure_view(ex, get(1), false)?;
                    if alias_log() {
                        self.alias_check(get(0), writer);
                        self.alias_check(get(1), writer);
                    }
                }
                HandleKind::Storage { .. } | HandleKind::StorageMips { .. } => {
                    let i = get(0);
                    self.cur_handle = (2, 0);
                    self.ensure_view(ex, i, true)?;
                    if let Some(key) = self.dense_key.get(i as usize).copied().flatten().filter(|_| i != 0) {
                        // (A program storing an uncompressed view over memory a block-compressed
                        // image holds: GPU block compression, each texel a 4x4 block. The two
                        // are separate images here, so the compressed one never gets the
                        // blocks: logged once a base and program, 200 at most.)
                        if bc_log() && !block_format(key.format) {
                            let over: Vec<ImageKey> = self.images.keys().filter(|o| o.base == key.base && block_format(o.format)).copied().collect();
                            if !over.is_empty() && self.bc_over_seen.insert((key.base, writer)) && self.bc_over_seen.len() <= 200 {
                                crate::info!("native exec: program {writer:016x} stores {:?} {}x{}x{} over block-compressed image(s) at {:#x}: {}", key.format, key.width, key.height, key.layers, key.base, over.iter().map(|o| format!("{:?} {}x{}x{} ({} levels)", o.format, o.width, o.height, o.layers, o.levels)).collect::<Vec<_>>().join(", "));
                            }
                        }
                        let k = self.resolved(&key);
                        self.written.insert(k, writer);
                        self.stores += 1;
                        self.write_gen.insert(k, self.stores);
                        self.note_written(k);
                        if !block_format(k.format) && !k.ty3d && matches!(texel_size(k.format), 8 | 16) {
                            let v = self.block_srcs.entry(k.base).or_default();
                            if !v.contains(&k) {
                                v.push(k);
                            }
                        }
                        if let Some((order, by)) = self.frame_touched.as_mut() {
                            if by.insert(k, writer).is_none() {
                                order.push(k);
                            }
                        }
                    }
                }
                HandleKind::Table { .. } => {
                    for k in 0..::native::record::TABLE_LEN as usize {
                        self.cur_handle = (3, k as u16);
                        self.ensure_view(ex, get(k), false)?;
                        if alias_log() {
                            self.alias_check(get(k), writer);
                        }
                    }
                }
                HandleKind::Sampler => {
                    for k in 0..h.dwords.min(3) as usize {
                        self.ensure_sampler(ex, get(k))?;
                    }
                }
            }
        }
        if traced(writer) && trace_now(self.title_flip) {
            let mut v: Vec<String> = Vec::new();
            for h in &layout.handles {
                let at = h.at as usize;
                let get = |k: usize| rec.get(at + k).copied().unwrap_or(0);
                let (indices, storage): (Vec<u32>, bool) = match h.kind {
                    HandleKind::Sampled { .. } => (vec![get(0)], false),
                    HandleKind::Sampled3dOr2d { .. } => (vec![get(0), get(1)], false),
                    HandleKind::Storage { .. } | HandleKind::StorageMips { .. } => (vec![get(0)], true),
                    HandleKind::Table { .. } => ((0..::native::record::TABLE_LEN as usize).map(get).collect(), false),
                    HandleKind::Sampler => continue,
                };
                for i in indices.into_iter().filter(|&i| i != 0) {
                    let raw = if storage { self.storage.get(&i) } else { self.sampled.get(&i) }.map(|(r, _)| *r);
                    let what = match raw.map(|r| Images::key_of(&Tsharp::decode(&r))) {
                        Some(Some(k)) => {
                            let held: Vec<String> = self.images.keys().filter(|o| o.base == k.base).map(|o| format!("{:?} {}x{}x{}", o.format, o.width, o.height, o.layers)).collect();
                            // (`DS_NATIVE_EXEC_TRACE_READ=1`: the executor's image's first level now,
                            // before the traced program runs: its share of non-zero bytes.)
                            let mut now = String::new();
                            if std::env::var("DS_NATIVE_EXEC_TRACE_READ").ok().as_deref() == Some("1") {
                                let rk = self.resolved(&k);
                                if let Some(img) = self.images.get(&rk) {
                                    let count = if rk.ty3d { 1 } else { rk.layers.max(1) };
                                    let len = Exec::level_bytes(&img.n, 0, count, unit_of(rk.format));
                                    if len <= (128 << 20) {
                                        if let Ok(b) = ex.read_level(&img.n, 0, 0, count, len) {
                                            let nz = b.iter().filter(|&&x| x != 0).count();
                                            // (Beside main's level 0 of the same image, up to 64 MB: the
                                            // bytes that differ, and the layers holding them.)
                                            let theirs = if len <= (64 << 20) && !super::own() { crate::gpu::images::with(|im| im.read_level_for(&rk, 0, 0, count)).ok() } else { None };
                                            let cmp = match theirs {
                                                Some((t, _)) if t.len() == b.len() => {
                                                    let per = (b.len() / count.max(1) as usize).max(1);
                                                    let differ = b.iter().zip(&t).filter(|(x, y)| x != y).count();
                                                    let layers: Vec<String> = (0..count as usize).filter(|&l| b[l * per..(l + 1) * per] != t[l * per..(l + 1) * per]).take(12).map(|l| l.to_string()).collect();
                                                    format!(", {differ} bytes unlike main's (layers {})", layers.join(" "))
                                                }
                                                Some((t, _)) => format!(", main's {} bytes", t.len()),
                                                None => String::new(),
                                            };
                                            // (Float images: their NaN and infinite values.)
                                            let bad = match rk.format {
                                                vk::Format::R16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16G16B16A16_SFLOAT => {
                                                    let (mut nan, mut inf) = (0u64, 0u64);
                                                    for c in b.chunks_exact(2) {
                                                        let x = u16::from_le_bytes([c[0], c[1]]);
                                                        if x & 0x7C00 == 0x7C00 {
                                                            if x & 0x3FF != 0 { nan += 1 } else { inf += 1 }
                                                        }
                                                    }
                                                    format!(", {nan} NaN and {inf} infinite halves")
                                                }
                                                vk::Format::R32_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32G32B32A32_SFLOAT => {
                                                    let (mut nan, mut inf) = (0u64, 0u64);
                                                    for c in b.chunks_exact(4) {
                                                        let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                                                        if x.is_nan() { nan += 1 } else if x.is_infinite() { inf += 1 }
                                                    }
                                                    format!(", {nan} NaN and {inf} infinite floats")
                                                }
                                                _ => String::new(),
                                            };
                                            now = format!("; now {nz} of {} bytes non-zero in the executor's {:?} {}x{}x{}{bad}{cmp}", b.len(), rk.format, rk.width, rk.height, rk.layers);
                                        }
                                    }
                                }
                            }
                            // (A stencil plane: the values of the depth image's stencil on this side and
                            // of main's image at the plane, the most frequent first.)
                            if now.is_empty() && std::env::var("DS_NATIVE_EXEC_TRACE_READ").ok().as_deref() == Some("1") {
                                if let Some(dk) = self.stencil_of.get(&k.base).copied() {
                                    let hist = |b: &[u8]| {
                                        let mut h = [0u64; 256];
                                        for &x in b {
                                            h[x as usize] += 1;
                                        }
                                        let mut top: Vec<(usize, u64)> = h.iter().copied().enumerate().filter(|&(_, n)| n > 0).collect();
                                        top.sort_by(|a, b| b.1.cmp(&a.1));
                                        top.iter().take(8).map(|(v, n)| format!("{v:#x}: {n}")).collect::<Vec<_>>().join(", ")
                                    };
                                    let mine = self.images.get(&dk).and_then(|img| ex.read_stencil(&img.n, 0, 0).ok()).map_or("unread".to_string(), |b| hist(&b));
                                    let theirs = if super::own() { "none (native on its own)".to_string() } else { crate::gpu::images::with(|im| im.read_level_for(&k, 0, 0, 1)).ok().map_or("unread".to_string(), |(b, _)| hist(&b)) };
                                    now = format!("; the stencil of {:#x} now: {mine}; main's image at the plane: {theirs}", dk.base);
                                }
                            }
                            format!("{:#x} {}x{}x{} {:?} ({} levels; the executor holds at that base: {}{now})", k.base, k.width, k.height, k.layers, k.format, k.levels, held.join(", "))
                        }
                        Some(None) => "no key".to_string(),
                        None => "not registered".to_string(),
                    };
                    // (The T#'s swizzle, x y z w: 0 zero, 1 one, 4-7 its R G B A.)
                    let sel = raw.map(|r| Tsharp::decode(&r)).map_or(String::new(), |t| format!(", dst_sel {} {} {} {}, type {}", t.dst_sel & 7, (t.dst_sel >> 3) & 7, (t.dst_sel >> 6) & 7, (t.dst_sel >> 9) & 7, t.ty));
                    let dummy = if self.dummy_at.contains(&(i, storage)) { " (a dummy view)" } else { "" };
                    v.push(format!("{} {i} at {}: {what}{sel}{dummy}", if storage { "storage" } else { "sampled" }, h.at));
                }
            }
            crate::info!("native exec: trace {writer:016x}: {}", v.join("; "));
        }
        Ok(())
    }

    /// `native cmpprog <hash>` (diagnosis): each image the dispatch samples, as the executor holds
    /// it before the dispatch runs, beside guest memory's bytes of it now (`cmp_guest`).
    pub fn cmp_sampled(&mut self, ex: &mut Exec, layout: &Layout, rec: &[u32]) {
        let mut keys: Vec<ImageKey> = Vec::new();
        for h in &layout.handles {
            let at = h.at as usize;
            let get = |k: usize| rec.get(at + k).copied().unwrap_or(0);
            let indices: Vec<u32> = match h.kind {
                HandleKind::Sampled { .. } => vec![get(0)],
                HandleKind::Sampled3dOr2d { .. } => vec![get(0), get(1)],
                HandleKind::Table { .. } => (0..::native::record::TABLE_LEN as usize).map(get).collect(),
                _ => continue,
            };
            for i in indices.into_iter().filter(|&i| i != 0) {
                let Some(raw) = self.sampled.get(&i).map(|(r, _)| *r) else { continue };
                let Some(k) = Images::key_of(&Tsharp::decode(&raw)) else { continue };
                let rk = self.resolved(&k);
                if !keys.contains(&rk) {
                    // (The T#'s metadata words: COMPRESSION_EN, word 6 bit 21, and the metadata's
                    // address, word 6's top byte and word 7: whether the texture unit reads the
                    // image through its HTILE or DCC.)
                    let meta = ((raw[7] as u64) << 16) | (((raw[6] >> 24) as u64) << 8);
                    crate::info!("native exec: cmpprog's T# of {:#x} {:?} {}x{}x{}: {:08x?}: compression {}, write compression {}, metadata {meta:#x}", k.base, k.format, k.width, k.height, k.layers, raw, (raw[6] >> 21) & 1, (raw[6] >> 20) & 1);
                    keys.push(rk);
                }
            }
        }
        for k in keys {
            self.cmp_guest(ex, &k);
        }
    }

    /// The executor's image `k` beside guest memory's bytes of it detiled now, part by part (a
    /// level of a layer, a volume whole), 256 MiB at most: the parts and texels unlike and the
    /// first of them. A texture filled from guest memory matches once the title's writes reached
    /// it; an image the GPU writes is its own (diagnosis).
    fn cmp_guest(&mut self, ex: &mut Exec, k: &ImageKey) {
        let flip = self.title_flip;
        let name = format!("{:#x} {:?} {}x{}x{} ({} levels{})", k.base, k.format, k.width, k.height, k.layers, k.levels, if k.ty3d { ", 3D" } else { "" });
        let Some(img) = self.images.get(k) else {
            crate::info!("native exec: cmpimage {name} at title flip {flip}: no image of the executor's");
            return;
        };
        let (plan, how) = match self.ntex.get(k) {
            Some(t) => (t.plan.clone(), format!("a texture filled from guest memory (generation {}, {} parts zeroed at its first fill)", t.generation, t.zeroed.len())),
            None => match self.tex_raw(k).and_then(|r| super::tex::Plan::of(k, &Tsharp::decode(&r)).ok()) {
                Some(p) => (std::sync::Arc::new(p), format!("not filled from guest memory (the GPU's {}, written by the GPU {})", self.for_gpu(k), self.gpu_written(k))),
                None => {
                    crate::info!("native exec: cmpimage {name} at title flip {flip}: not filled from guest memory, no plan of its memory");
                    return;
                }
            },
        };
        // (Its last writer, and the other images of the executor's at its base with theirs: a
        // store through another view of the memory never reaches this one.)
        let wname = |o: &ImageKey| format!("{:?} {}x{}x{} ({} levels; its last writer {:016x}, store #{})", o.format, o.width, o.height, o.layers, o.levels, self.written.get(o).copied().unwrap_or(0), self.write_gen.get(o).copied().unwrap_or(0));
        let how = format!(
            "{how}; this image: {}; the others at its base: {}",
            wname(k),
            self.at_base.get(&k.base).map(|v| v.iter().filter(|o| *o != k).map(&wname).collect::<Vec<_>>().join(", ")).filter(|x| !x.is_empty()).unwrap_or_else(|| "none".into())
        );
        let unit = unit_of(k.format).max(1);
        let elem = if block_format(k.format) { bc_block_bytes(k.format) as usize } else { unit as usize };
        let hx = |s: &[u8]| s.iter().rev().map(|b| format!("{b:02x}")).collect::<String>();
        // (The executor's bytes of it, parts in order, written to the run's folder:
        // cmpimage-<base>-<format>-<w>x<h>x<layers>-f<title flip>.bin, uncompressed formats
        // only.)
        let mut dump: Option<Vec<u8>> = (!block_format(k.format)).then(Vec::new);
        let n = plan.parts();
        let (mut compared, mut unlike, mut unmapped, mut unread) = (0usize, 0usize, 0usize, 0usize);
        let (mut texels, mut differ, mut bytes) = (0u64, 0u64, 0u64);
        let mut parts_unlike: Vec<String> = Vec::new();
        let mut firsts: Vec<String> = Vec::new();
        let mut i = 0usize;
        while i < n && bytes < (256 << 20) {
            let (level, layer) = plan.level_layer(i);
            let lay = if k.ty3d { 1 } else { k.layers.max(1) };
            let per = Exec::level_bytes(&img.n, level, 1, unit).max(1);
            // (The layers of a level read back together, 64 MiB at most.)
            let count = lay.saturating_sub(layer).max(1).min(((64u64 << 20) / per).max(1) as u32);
            let len = Exec::level_bytes(&img.n, level, count, unit);
            let idx: Vec<usize> = (i..(i + count as usize).min(n)).collect();
            let guest = super::tex::guest_parts(k.base, &plan, &idx);
            match ex.read_level(&img.n, level, layer, count, len) {
                Err(e) => {
                    unread += idx.len();
                    if firsts.len() < 8 {
                        firsts.push(format!("level {level} layers {layer}+{count} not read back: {e}"));
                    }
                }
                Ok(b) => {
                    if let Some(d) = dump.as_mut() {
                        d.extend_from_slice(&b);
                    }
                    for (j, g) in guest.iter().enumerate() {
                        let Some(g) = g else {
                            unmapped += 1;
                            continue;
                        };
                        let from = (j as u64 * per) as usize;
                        let mine = &b[from.min(b.len())..(from + per as usize).min(b.len())];
                        compared += 1;
                        let m = mine.len().min(g.len());
                        texels += (m / elem) as u64;
                        let mut d = 0u64;
                        for (t, (x, y)) in mine[..m].chunks_exact(elem).zip(g[..m].chunks_exact(elem)).enumerate() {
                            if x != y {
                                d += 1;
                                if firsts.len() < 8 {
                                    firsts.push(format!("level {level} layer {} texel {t}: here {} guest {}", layer + j as u32, hx(x), hx(y)));
                                }
                            }
                        }
                        if d > 0 || mine.len() != g.len() {
                            unlike += 1;
                            differ += d;
                            if parts_unlike.len() < 24 {
                                let sizes = if mine.len() != g.len() { format!(" ({} bytes here, {} detiled)", mine.len(), g.len()) } else { String::new() };
                                parts_unlike.push(format!("{level}/{}: {d}{sizes}", layer + j as u32));
                            }
                        }
                    }
                    bytes += len;
                }
            }
            i += count as usize;
        }
        let dumped = match (dump, crate::run_dir()) {
            (Some(d), Some(dir)) if !d.is_empty() => {
                let f = dir.join(format!("cmpimage-{:x}-{:?}-{}x{}x{}-f{}.bin", k.base, k.format, k.width, k.height, k.layers, self.title_flip));
                match std::fs::write(&f, &d) {
                    Ok(()) => format!("; its bytes in {}", f.display()),
                    Err(e) => format!("; its bytes not written: {e}"),
                }
            }
            _ => String::new(),
        };
        crate::info!(
            "native exec: cmpimage {name} at title flip {flip}: {how}; {compared} of {n} parts compared ({unmapped} not mapped, {unread} not read back), {unlike} unlike: {differ} of {texels} texels; the parts unlike (level/layer: texels): {}; the first texels unlike: {}{dumped}",
            parts_unlike.join(", "),
            firsts.join("; ")
        );
    }

    /// The images the executor holds at `base` (diagnosis): size, format, levels, layers.
    pub fn at_base(&self, base: u64) -> String {
        let mut v: Vec<String> = self.images.keys().filter(|k| k.base == base).map(|k| format!("{}x{}x{} {:?} {} levels{}", k.width, k.height, k.layers, k.format, k.levels, if k.ty3d { " 3D" } else { "" })).collect();
        v.sort();
        if v.is_empty() {
            "none".into()
        } else {
            v.join(", ")
        }
    }

    /// `DS_NATIVE_FLIP_PROBE`: the centre 64x64 texels of the image of the flipped buffer `buffer`
    /// and of the images at the switch's bases read back now (a wait for the GPU) and logged.
    pub fn flip_probe(&mut self, ex: &mut Exec, buffer: u64, flip: u64, rise: u64) {
        let Some((_, _, bases)) = flip_probe_cfg() else { return };
        let mut keys: Vec<ImageKey> = self.images.keys().filter(|k| (k.base == buffer || bases.contains(&k.base)) && !k.ty3d && !block_format(k.format)).copied().collect();
        keys.sort_by_key(|k| (k.base != buffer, k.base, k.format.as_raw(), k.width, k.height));
        let boxes: Vec<(u32, u32, u32, u32)> = keys
            .iter()
            .map(|k| {
                let (w, h) = (k.width.clamp(1, 64), k.height.clamp(1, 64));
                ((k.width - w) / 2, (k.height - h) / 2, w, h)
            })
            .collect();
        let reqs: Vec<(&NImage, u32, u32, u32, u32, u32, u32, u32)> = keys.iter().zip(&boxes).map(|(k, b)| (&self.images[k].n, 0, 0, b.0, b.1, b.2, b.3, unit_of(k.format))).collect();
        match ex.read_boxes(&reqs) {
            Ok(vals) => {
                let parts: Vec<String> = keys.iter().zip(&vals).map(|(k, v)| format!("{:#x} {:?} {}x{}: {}", k.base, k.format, k.width, k.height, texel_stats(k.format, v))).collect();
                crate::info!("native exec: flip probe at flip {flip} (dispatches +{rise}): {}", parts.join("; "));
            }
            Err(e) => crate::info!("native exec: flip probe at flip {flip}: not read ({e})"),
        }
    }

    /// The images at the display buffer `base`, each with its Vulkan image and the title flips it
    /// was made and last bound at (`DS_NATIVE_FRAME_LISTS`' line at each flip).
    pub fn display_desc(&self, base: u64) -> String {
        let mut v: Vec<String> = self
            .images
            .iter()
            .filter(|(k, _)| k.base == base && !k.ty3d)
            .map(|(k, i)| {
                use ash::vk::Handle;
                format!("{}x{} {:?} image {:#x} made at {} bound at {}", k.width, k.height, k.format, i.n.image.as_raw(), i.first, i.last)
            })
            .collect();
        v.sort();
        if v.is_empty() {
            "no image".into()
        } else {
            v.join("; ")
        }
    }

    /// The executor's image of the display buffer at `base` (the largest 2D one there).
    pub fn display_image(&self, base: u64) -> Option<&::native::exec::NImage> {
        self.display_source(base).map(|(img, _)| img)
    }

    /// Only lend a private attachment never exposed through the descriptor
    /// heap. Even a sampled binding can feed an upscaler's storage view.
    pub fn display_source(&self, base: u64) -> Option<(&NImage, bool)> {
        let key = self.images.keys().filter(|k| k.base == base && !k.ty3d).max_by_key(|k| k.width as u64 * k.height as u64)?;
        let eligible = self.last_drawn.contains_key(key) && !self.view_users.contains_key(key)
            && !self.pending_by_key.contains_key(key) && !self.ntex.contains_key(key) && !self.shared.contains_key(key);
        Some((&self.images.get(key)?.n, eligible))
    }

    /// The executor's image of the display buffer at `base` as linear BGRA8 (an
    /// A2B10G10R10, RGBA8 or BGRA8 image, its first layer and level), read back
    /// now: the native picture (`present`).
    pub fn picture_at(&mut self, ex: &mut Exec, base: u64) -> Option<(u32, u32, Vec<u8>)> {
        let key = self.images.keys().filter(|k| k.base == base && !k.ty3d).max_by_key(|k| k.width as u64 * k.height as u64).copied()?;
        let img = self.images.get(&key)?;
        let len = Exec::level_bytes(&img.n, 0, 1, unit_of(key.format));
        let b = ex.read_level(&img.n, 0, 0, 1, len).ok()?;
        let n = (key.width as usize) * (key.height as usize);
        if b.len() < 4 * n {
            return None;
        }
        let mut out = vec![0u8; 4 * n];
        match key.format {
            vk::Format::A2B10G10R10_UNORM_PACK32 => {
                for (o, c) in out.chunks_exact_mut(4).zip(b.chunks_exact(4)) {
                    let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    o[0] = (v >> 22) as u8;
                    o[1] = (v >> 12) as u8;
                    o[2] = (v >> 2) as u8;
                    o[3] = 255;
                }
            }
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
                for (o, c) in out.chunks_exact_mut(4).zip(b.chunks_exact(4)) {
                    o.copy_from_slice(&[c[2], c[1], c[0], 255]);
                }
            }
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => out.copy_from_slice(&b[..4 * n]),
            _ => return None,
        }
        Some((key.width, key.height, out))
    }

    /// After a traced program ran (`DS_NATIVE_EXEC_TRACE_READ=1`): its storage
    /// images' first level, the share of non-zero bytes (a store that left
    /// zeros, or a later clear, told apart).
    pub fn trace_after(&mut self, ex: &mut Exec, layout: &Layout, rec: &[u32], writer: u64) {
        if !traced(writer) || !trace_now(self.title_flip) || std::env::var("DS_NATIVE_EXEC_TRACE_READ").ok().as_deref() != Some("1") {
            return;
        }
        // (`DS_NATIVE_EXEC_TRACE_DUMP=1`: the storage images' texels as the traced program left them,
        // into the run's folder, 16 dumps a run, the reads ending with them: beside the translated
        // renderer's capture of the same pass.)
        static DUMPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let dump = std::env::var("DS_NATIVE_EXEC_TRACE_DUMP").ok().as_deref() == Some("1");
        if dump && DUMPS.load(std::sync::atomic::Ordering::Relaxed) >= 16 {
            return;
        }
        let mut v: Vec<String> = Vec::new();
        for h in &layout.handles {
            if !matches!(h.kind, HandleKind::Storage { .. } | HandleKind::StorageMips { .. }) {
                continue;
            }
            let i = rec.get(h.at as usize).copied().unwrap_or(0);
            let Some(raw) = self.storage.get(&i).map(|(r, _)| *r) else { continue };
            let Some(k) = Images::key_of(&Tsharp::decode(&raw)) else { continue };
            let rk = self.resolved(&k);
            let Some(img) = self.images.get(&rk) else { continue };
            let count = if rk.ty3d { 1 } else { rk.layers.max(1) };
            let len = Exec::level_bytes(&img.n, 0, count, unit_of(rk.format));
            if len > (128 << 20) {
                continue;
            }
            if let Ok(b) = ex.read_level(&img.n, 0, 0, count, len) {
                let nz = b.iter().filter(|&&x| x != 0).count();
                // (Float images: their NaN and infinite values, half or single.)
                let bad = match rk.format {
                    vk::Format::R16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16G16B16A16_SFLOAT => {
                        let h = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]));
                        let (mut nan, mut inf) = (0u64, 0u64);
                        for x in h {
                            if x & 0x7C00 == 0x7C00 {
                                if x & 0x3FF != 0 { nan += 1 } else { inf += 1 }
                            }
                        }
                        format!(", {nan} NaN and {inf} infinite halves")
                    }
                    vk::Format::R32_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32G32B32A32_SFLOAT => {
                        let f = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                        let (mut nan, mut inf) = (0u64, 0u64);
                        for x in f {
                            if x.is_nan() { nan += 1 } else if x.is_infinite() { inf += 1 }
                        }
                        format!(", {nan} NaN and {inf} infinite floats")
                    }
                    _ => String::new(),
                };
                v.push(format!("storage {i} {:#x} {}x{} {:?}: {nz} of {} bytes non-zero{bad}", rk.base, rk.width, rk.height, rk.format, b.len()));
                if dump && DUMPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    if let Some(d) = crate::run_dir() {
                        let _ = std::fs::write(d.join(format!("trace-{writer:016x}-{:x}-{:?}-{}x{}x{count}-f{}.bin", rk.base, rk.format, rk.width, rk.height, self.title_flip)), &b);
                    }
                }
            }
        }
        crate::info!("native exec: trace {writer:016x} after it ran: {}", v.join("; "));
    }

    /// Main's texels of an image's levels into the executor's image (the
    /// title held and main's queues idle, or as main has them now for a new
    /// image).
    pub fn sync_one(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<u64, String> {
        self.sync_with(ex, key, |key, level, layer, n| {
            crate::gpu::images::with(|im| {
                let (data, k) = im.read_level_for(key, level, layer, n)?;
                let seq = im.content_seq_for(key).map_or(0, |s| s.0);
                Ok((data, k, seq))
            })
        })
    }

    /// `sync_one` with the levels read by `read`.
    fn sync_with(&mut self, ex: &mut Exec, key: &ImageKey, read: impl Fn(&ImageKey, u32, u32, u32) -> Result<(Vec<u8>, ImageKey, u64), String>) -> Result<u64, String> {
        self.sync_range(ex, key, read, (0, 0), u64::MAX).map(|(b, _)| b)
    }

    /// `sync_with` from level and layer `from`, stopping once `budget` bytes are copied: the bytes
    /// and the (level, layer) to go on from, or None when the image is whole (its sequence taken
    /// then only).
    fn sync_range(&mut self, ex: &mut Exec, key: &ImageKey, read: impl Fn(&ImageKey, u32, u32, u32) -> Result<(Vec<u8>, ImageKey, u64), String>, from: (u32, u32), budget: u64) -> Result<(u64, Option<(u32, u32)>), String> {
        // (Over main's memory: main's texels already.)
        if self.shared.contains_key(key) {
            return Ok((0, None));
        }
        let mut seq = None;
        let Some(img) = self.images.get_mut(key) else { return Err("no such image".into()) };
        let count = if key.ty3d { 1 } else { key.layers.max(1) };
        // (Depth formats: the depth aspect's bytes, as main's readback gives them.)
        let unit = unit_of(key.format);
        let mut bytes = 0u64;
        for level in from.0..key.levels.max(1) {
            // (In pieces of layers of at most 64 MiB: the shadow atlas's 80 layers take 320,
            // past the staging buffer.)
            let per = Exec::level_bytes(&img.n, level, 1, unit).max(1);
            let step = if key.ty3d { 1 } else { ((64u64 << 20) / per).clamp(1, count as u64) as u32 };
            let mut layer = if level == from.0 { from.1.min(count) } else { 0 };
            while layer < count {
                // (The budget spent: the rest at a later call.)
                if bytes >= budget {
                    return Ok((bytes, Some((level, layer))));
                }
                let n = step.min(count - layer);
                let r = read(key, level, layer, n);
                let (data, main_key) = match r {
                    Ok((d, k, s)) => {
                        seq.get_or_insert(s);
                        (d, k)
                    }
                    Err(e) => {
                        self.stats.sync_failed += 1;
                        *self.why.entry(format!("fill: {}", e.chars().take(40).collect::<String>())).or_insert(0) += 1;
                        if self.stats.sync_failed <= 12 {
                            crate::info!("native exec: image {:#x} {}x{}x{} {:?} ({} levels{}{}) not filled from main's cache: {e}; main has at that address: {}", key.base, key.width, key.height, key.layers, key.format, key.levels, if key.ty3d { ", 3D" } else { "" }, if key.cube { ", cube" } else { "" }, crate::gpu::images::with(|im| im.at_base_report(key.base)));
                        }
                        return Err(e);
                    }
                };
                let same_layout = main_key.width == key.width && main_key.height == key.height && main_key.ty3d == key.ty3d && (key.ty3d || main_key.layers >= layer + n) && {
                    let a = texel_size(main_key.format);
                    let b = texel_size(key.format);
                    a == b || (crate::gpu::images::is_depth(main_key.format) && (b == 4 || (b == 1 && key.format == vk::Format::R8_UINT) || crate::gpu::images::is_depth(key.format)))
                };
                let want = Exec::level_bytes(&img.n, level, n, unit);
                if !same_layout || data.len() as u64 != want {
                    self.stats.sync_failed += 1;
                    *self.why.entry(format!("fill: main's image differs ({:?} {}x{}x{} for {:?} {}x{}x{})", main_key.format, main_key.width, main_key.height, main_key.layers, key.format, key.width, key.height, key.layers)).or_insert(0) += 1;
                    return Err(format!("main holds {:?} as {main_key:?} ({} bytes for {want})", key, data.len()));
                }
                // (`DS_NATIVE_FILL_SCAN=1`, diagnosis: a float image's fill from main's cache that
                // brings NaN, infinities or huge values (4096 or more) logged: in alone mode main's
                // cache holds guest memory's bytes for the images only the GPU writes.)
                if fill_scan() {
                    let (nan, inf, huge) = float_scan(key.format, &data);
                    if nan + inf + huge > 0 {
                        static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 60 {
                            crate::info!("native exec: fill scan: image {:#x} {}x{}x{} {:?} level {level} layers {layer}..{} from main's cache ({}) holds {nan} NaN, {inf} infinite and {huge} huge values; written by the executor before: {}, drawn: {}", key.base, key.width, key.height, key.layers, key.format, layer + n, if img.synced { "a refill" } else { "its first fill" }, self.written.contains_key(key), self.drawn.contains(key));
                        }
                    }
                }
                if watch_init(key.base) {
                    crate::info!("native exec: watch init: {:#x} {:?} {}x{}x{} level {level} layers {layer}..{} filled from main's cache at title flip {} ({}): {}", key.base, key.format, key.width, key.height, key.layers, layer + n, self.title_flip, if img.synced { "a refill" } else { "its first fill" }, watch_stats(key.format, &data));
                }
                if let Err(e) = ex.upload_level(&img.n, level, layer, n, &data) {
                    self.stats.sync_failed += 1;
                    *self.why.entry(format!("fill: {}", e.chars().take(40).collect::<String>())).or_insert(0) += 1;
                    return Err(e);
                }
                // (No wait for all the executor's work after each piece: the staging ring keeps
                // its bytes until the submission that read them is done. A wait each made the
                // first frame after the first sync take ~0.8 s.)
                bytes += data.len() as u64;
                layer += n;
            }
        }
        img.synced = true;
        if let Some(s) = seq {
            self.seqs.insert(*key, s);
        }
        self.drawn.remove(key);
        Ok((bytes, None))
    }

    /// Every frame drawn: a new image filled from main's cache now, the cache's lock held only to
    /// find it (`read_main_unlocked`); kept to be tried again at the flips when the cache holds
    /// none yet.
    fn fill_now(&mut self, ex: &mut Exec, key: &ImageKey) -> bool {
        let t0 = std::time::Instant::now();
        let p0 = read_parts_now();
        for w in &READ_WAITS {
            w.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        match self.sync_with(ex, key, read_main_unlocked) {
            Ok(b) => {
                self.stats.now_fills += 1;
                self.stats.now_bytes += b;
                self.stats.now_us += t0.elapsed().as_micros() as u64;
                self.unfilled.remove(key);
                if let Some(f) = self.block_missed.remove(key) {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 60 {
                        crate::info!("native exec: block image {:#x} {}x{}x{} {:?} ({} levels{}) filled from main's cache at title flip {}, {} title flips after its first fill missed", key.base, key.width, key.height, key.layers, key.format, key.levels, if key.cube { ", cube" } else { "" }, self.title_flip, self.title_flip.saturating_sub(f));
                    }
                }
                // (And those of 50 ms or more, the first 40: the level's first frame filled one for
                // 120-337 ms, runs -053005 and -053136.)
                static SLOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let slow = t0.elapsed() >= std::time::Duration::from_millis(50) && SLOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40;
                if slow {
                    read_parts_note(&p0, &format!("the slow fill of {:#x} {}x{}x{}", key.base, key.width, key.height, key.layers));
                }
                // (And the first 300 of a render target's size, with the title flip: the rainbow fault's
                // loop may take one from main's copy of memory the GPU wrote.)
                static BIG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let big = key.width as u64 * key.height as u64 >= 512 * 512 && !block_format(key.format) && BIG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 300;
                if self.stats.now_fills <= 8 || slow || big {
                    crate::info!("native exec: new image {:#x} {}x{}x{} {:?} ({} levels) filled from main's cache at its first use at title flip {} ({} KiB, {:.2} ms)", key.base, key.width, key.height, key.layers, key.format, key.levels, self.title_flip, b >> 10, t0.elapsed().as_secs_f64() * 1e3);
                }
                true
            }
            Err(_) => {
                self.stats.now_missed += 1;
                let first_miss = !self.unfilled.contains_key(key);
                *self.unfilled.entry(*key).or_insert(0) += 1;
                if watch_init(key.base) {
                    crate::info!("native exec: watch init: {:#x} {:?} {}x{}x{} not filled from main's cache at title flip {} ({})", key.base, key.format, key.width, key.height, key.layers, self.title_flip, if first_miss && !block_format(key.format) { "its first miss: zeroed" } else { "missed again" });
                }
                // (Zeros until main's cache holds it, as guest memory gives main's own new images:
                // the memory a new image is given held the executor's earlier images', NaN among
                // it, and a volume the sky's scattering program reads back and accumulates into kept
                // that NaN for good, run -013905. Block-compressed textures are left: they cannot
                // be cleared, and main uploads them.)
                if first_miss && !block_format(key.format) {
                    if let Some(img) = self.images.get(key) {
                        let r = if crate::gpu::images::is_depth(key.format) {
                            ex.clear_image(&img.n, Some((0.0, 0)), None, 0, vk::REMAINING_ARRAY_LAYERS)
                        } else {
                            ex.clear_image(&img.n, None, Some(vk::ClearColorValue { uint32: [0; 4] }), 0, vk::REMAINING_ARRAY_LAYERS)
                        };
                        if r.is_ok() {
                            self.stats.unfilled_zeroed += 1;
                        }
                    }
                }
                // (A block-compressed one cannot be cleared: its memory held other images' bytes,
                // read as blocks until main's cache had it. Zero blocks copied over it instead.)
                if first_miss && block_format(key.format) {
                    let r = match self.images.get(key) {
                        Some(img) => ex.zero_image(&img.n, false).map(Some),
                        None => Ok(None),
                    };
                    self.block_missed.insert(*key, self.title_flip);
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 60 {
                        crate::info!("native exec: block image {:#x} {}x{}x{} {:?} ({} levels{}) not in main's cache at its first fill (title flip {}): {}", key.base, key.width, key.height, key.layers, key.format, key.levels, if key.cube { ", cube" } else { "" }, self.title_flip, match r {
                            Ok(Some(n)) => format!("zeroed ({n} regions)"),
                            Ok(None) => "not found".to_string(),
                            Err(e) => format!("not zeroed: {e}"),
                        });
                    }
                }
                false
            }
        }
    }

    /// Every frame drawn, at a flip: the images main wrote again since the executor filled them
    /// (`Image::content_seq`: a texture the title rewrote, streamed levels), filled again, unless
    /// the executor drew or stored to them. Main's cache is locked once for all of them.
    /// `native dumpframe` (control, diagnosis), at every flip: once asked, the next frame's images
    /// stored to or drawn into are recorded, and at the flip after it each one's first level
    /// (layers up to 64 MiB) is written raw to the run's `frame-<flip>/` folder, named by its
    /// order in the frame, base, format and size, with `images.txt` listing them and the first
    /// writer (a draw's target: its pixel program, 0 without one): the same frame of an alone run
    /// and a verify run at one place compared pass by pass. `programs.txt` lists the frame's
    /// dispatches and draws in order, each draw with its targets, blend words and write masks.
    /// At each flip: the samplers made again from their next use when the player's texture
    /// filtering or the upscalers' texture bias changed (`upscale::mip_bias16`), so that either
    /// takes effect at once; the old ones destroyed once the GPU is past the work recorded so far.
    /// (Until 2026-12-11 a sampler was made once: a Texture Filtering change reached only those
    /// made after it.)
    pub fn samplers_follow(&mut self, ex: &mut Exec) {
        let want = (crate::gpu::images::ANISO.load(std::sync::atomic::Ordering::Relaxed) as u32, super::upscale::mip_bias16());
        if want == self.sampler_gen {
            return;
        }
        let was = std::mem::replace(&mut self.sampler_gen, want);
        let old = std::mem::take(&mut self.made_samplers);
        self.made.retain(|k, _| k.1 != 2);
        if !old.is_empty() {
            crate::info!("native exec: {} sampler(s) made again from their next use: texture filtering {} -> {}, the upscalers' texture bias {:+.2} -> {:+.2}", old.len(), was.0, want.0, was.1 as f32 / 16.0, want.1 as f32 / 16.0);
            let device = ex.gpu.device.clone();
            ex.retire_fn(Box::new(move || {
                for s in old {
                    // SAFETY: the GPU is past every use (`retire_fn`); the heap's entries are
                    // made again with new samplers before their next use.
                    unsafe { device.destroy_sampler(s, None) };
                }
            }));
        }
    }

    pub fn frame_dump_tick(&mut self, ex: &mut Exec, flip: u64) {
        if let Some((lo, hi)) = frame_lists().filter(|_| self.frame_touched.is_none()) {
            let cur = std::mem::take(&mut self.frame_progs);
            let now = super::exec::flip_counts(flip).map_or(0, |c| c.1);
            let before = flip.checked_sub(1).and_then(super::exec::flip_counts).map_or(0, |c| c.1);
            if now > 0 && before >= now + lo && before <= now + hi {
                if let Some(dir) = crate::run_dir() {
                    let _ = std::fs::write(dir.join(format!("list-{}.txt", flip - 1)), self.frame_prev.0.join("\n") + "\n");
                    let _ = std::fs::write(dir.join(format!("list-{flip}-after.txt")), cur.join("\n") + "\n");
                    crate::info!("native exec: frame lists: flip {}'s {} ops written, its dispatches {before} and the next flip's {now}", flip - 1, self.frame_prev.0.len());
                }
            }
            self.frame_prev = (cur, now);
        }
        // (`DS_NATIVE_DUMP_AFTER=<hash>:0`: every frame recorded, the one that held the program's
        // first dispatch dumped at its own flip and the next frame recorded as a dump of its own.)
        let mut roll_dump = false;
        if super::exec::dump_rolling() {
            if super::exec::take_frame_dump_request() {
                roll_dump = true;
                super::exec::roll_done();
            } else {
                self.frame_touched = Some((Vec::new(), HashMap::default()));
                self.frame_progs.clear();
                self.probe_lines.clear();
                self.probe_saves.clear();
                self.probe_last.clear();
                return;
            }
        }
        if let Some((order, by)) = self.frame_touched.take() {
            let Some(dir) = crate::run_dir() else { return };
            let dir = dir.join(format!("frame-{flip}"));
            let _ = std::fs::create_dir_all(&dir);
            let mut list = String::new();
            let (mut n, mut bytes) = (0u64, 0u64);
            for (i, key) in order.iter().enumerate() {
                let Some(img) = self.images.get(key) else { continue };
                let unit = unit_of(key.format);
                let per = Exec::level_bytes(&img.n, 0, 1, unit).max(1);
                let count = if key.ty3d { 1 } else { (((64u64 << 20) / per).max(1) as u32).min(key.layers.max(1)) };
                // (The layers past the first piece, in pieces of as many: `-from<layer>.part`.)
                let mut first = count;
                while !key.ty3d && first < key.layers.max(1) && bytes < (2u64 << 30) {
                    let c = count.min(key.layers - first);
                    let len = Exec::level_bytes(&img.n, 0, c, unit);
                    if let Ok(b) = ex.read_level(&img.n, 0, first, c, len) {
                        let _ = std::fs::write(dir.join(format!("{i:03}-{:x}-{:?}-{}x{}x{}-from{first}.part", key.base, key.format, key.width, key.height, c)), &b);
                        bytes += b.len() as u64;
                    }
                    first += c;
                }
                // (`DS_NATIVE_EXEC_DUMP_LEVELS=1`: the levels past the first, as many layers.)
                if dump_levels() && !key.ty3d {
                    for level in 1..key.levels.max(1) {
                        let len = Exec::level_bytes(&img.n, level, count, unit);
                        if let Ok(b) = ex.read_level(&img.n, level, 0, count, len) {
                            let (w, h) = ((key.width >> level).max(1), (key.height >> level).max(1));
                            let _ = std::fs::write(dir.join(format!("{i:03}-{:x}-{:?}-{w}x{h}x{count}-L{level}.bin", key.base, key.format)), &b);
                            bytes += b.len() as u64;
                        }
                    }
                }
                let len = Exec::level_bytes(&img.n, 0, count, unit);
                match ex.read_level(&img.n, 0, 0, count, len) {
                    Ok(b) => {
                        let name = format!("{i:03}-{:x}-{:?}-{}x{}x{}.bin", key.base, key.format, key.width, key.height, count);
                        let _ = std::fs::write(dir.join(&name), &b);
                        list.push_str(&format!("{name} writer {:016x} levels {} layers {}{}\n", by.get(key).copied().unwrap_or(0), key.levels, key.layers, if key.ty3d { " 3D" } else { "" }));
                        n += 1;
                        bytes += b.len() as u64;
                    }
                    Err(e) => list.push_str(&format!("{i:03}-{:x}-{:?}: not read ({e})\n", key.base, key.format)),
                }
            }
            let _ = std::fs::write(dir.join("images.txt"), list);
            let progs = std::mem::take(&mut self.frame_progs);
            let _ = std::fs::write(dir.join("programs.txt"), progs.join("\n") + "\n");
            if !self.probe_lines.is_empty() {
                let _ = std::fs::write(dir.join("probe.txt"), std::mem::take(&mut self.probe_lines).join("\n") + "\n");
            }
            for (name, b) in std::mem::take(&mut self.probe_saves) {
                let _ = std::fs::write(dir.join(name), b);
            }
            for (op, key, img) in std::mem::take(&mut self.snaps) {
                let len = Exec::level_bytes(&img, 0, 1, unit_of(key.format));
                match ex.read_level(&img, 0, 0, 1, len) {
                    Ok(b) => {
                        let _ = std::fs::write(dir.join(format!("snap-{op:04}-{:x}-{:?}-{}x{}x1.bin", key.base, key.format, key.width, key.height)), &b);
                    }
                    Err(e) => crate::warn!("native exec: frame dump: the copy after op {op} not read: {e}"),
                }
                ex.retire_image(img, Vec::new());
            }
            self.probe_last.clear();
            crate::info!("native exec: frame dump at flip {flip}: {n} images ({} MiB) in {}", bytes >> 20, dir.display());
            if roll_dump {
                self.frame_touched = Some((Vec::new(), HashMap::default()));
                crate::info!("native exec: frame dump: the frame after flip {flip} recorded");
            }
            return;
        }
        let clears = super::exec::take_clear_images_request();
        let sizes = super::exec::take_clear_sizes_request();
        if !clears.is_empty() || !sizes.is_empty() {
            let keys: Vec<ImageKey> = self.images.keys().filter(|k| (clears.contains(&k.base) || sizes.contains(&(k.width, k.height, k.layers))) && !block_format(k.format)).copied().collect();
            for k in &keys {
                let img = &self.images[k];
                let r = if crate::gpu::images::is_depth(k.format) {
                    ex.clear_image(&img.n, Some((0.0, 0)), None, 0, vk::REMAINING_ARRAY_LAYERS)
                } else {
                    ex.clear_image(&img.n, None, Some(vk::ClearColorValue { uint32: [0; 4] }), 0, vk::REMAINING_ARRAY_LAYERS)
                };
                crate::info!("native exec: native clearimage: {:#x} {:?} {}x{}x{} ({} levels) cleared at flip {flip}: {}", k.base, k.format, k.width, k.height, k.layers, k.levels, if r.is_ok() { "done".to_string() } else { format!("{r:?}") });
            }
            if keys.is_empty() {
                crate::info!("native exec: native clearimage: no image of the executor's at {clears:x?} or of the sizes {sizes:?}");
            }
        }
        if super::exec::take_frame_dump_request() {
            self.frame_touched = Some((Vec::new(), HashMap::default()));
            self.frame_progs.clear();
            self.probe_lines.clear();
            self.probe_saves.clear();
            self.probe_last.clear();
            crate::info!("native exec: frame dump: the frame after flip {flip} recorded");
        }
    }

    /// At a flip: every block-compressed image at a base where GPU work stored an uncompressed view
    /// of its blocks since it was last fed (the same bytes a texel as a block, a quarter its size)
    /// gets those levels (`Exec::copy_blocks`), and is marked written so that main's copy of its
    /// memory, which never sees the GPU's stores, does not replace them (`refresh_inner`). The
    /// title compresses some textures on the GPU (the character's face among them: 2048x2048 BC7
    /// and BC3 stored as 512x512 RGBA32_UINT, run -083541), which here were never seen: the face
    /// showed garbage blocks.
    pub fn feed_blocks(&mut self, ex: &mut Exec) -> Result<(), String> {
        if self.block_srcs.is_empty() {
            return Ok(());
        }
        let mut todo: Vec<(ImageKey, ImageKey, u64)> = Vec::new();
        for (base, srcs) in &self.block_srcs {
            let Some(others) = self.at_base.get(base) else { continue };
            for src in srcs {
                let Some(&g) = self.write_gen.get(src) else { continue };
                for k in others.iter().filter(|k| block_format(k.format) && !k.ty3d && bc_block_bytes(k.format) == texel_size(src.format) && k.width.div_ceil(4) == src.width && k.height.div_ceil(4) == src.height) {
                    if self.fed.get(k).is_none_or(|&f| f < g) && self.images.contains_key(k) && self.images.contains_key(src) {
                        todo.push((*src, *k, g));
                    }
                }
            }
        }
        for (src, k, g) in todo {
            // (A texture made over main's memory, as most are: made the executor's own first, as a
            // depth image fed so is, `writable`.)
            let k = self.writable(ex, &k)?;
            if !self.images.contains_key(&k) || !self.images.contains_key(&src) {
                continue;
            }
            let (s, d) = (&self.images[&src].n, &self.images[&k].n);
            let levels = src.levels.min(k.levels).max(1);
            let layers = src.layers.min(k.layers).max(1);
            ex.copy_blocks(s, d, levels, layers)?;
            self.fed.insert(k, g);
            self.note_written(k);
            let by = self.written.get(&src).copied().unwrap_or(0);
            self.written.insert(k, by);
            self.stats.block_feeds += 1;
            if self.stats.block_feeds <= 16 {
                crate::info!("native exec: {:?} {}x{} ({} levels) at {:#x} given {} levels of the blocks {by:016x} stored as {:?} {}x{}", k.format, k.width, k.height, k.levels, k.base, levels, src.format, src.width, src.height);
            }
        }
        Ok(())
    }

    pub fn refresh_changed(&mut self, ex: &mut Exec) {
        let t_all = std::time::Instant::now();
        self.linger_tick(ex);
        self.rparts = [std::time::Duration::ZERO; 5];
        // (The images of the views the binder found named again: bound now, so that a texture in
        // steady use stays among those checked, `shadow::IdRegistry::used_views`.)
        let used = std::mem::take(&mut *USED_VIEWS.lock());
        if !used.is_empty() {
            let tf = self.title_flip;
            for (i, st) in used {
                if let Some(k) = self.idx_owner[st as usize].get(i as usize).copied().flatten() {
                    if let Some(img) = self.images.get_mut(&k) {
                        img.last = img.last.max(tf);
                    }
                }
            }
        }
        if super::tex::on() {
            self.tex_tick(ex);
        } else {
            self.refresh_inner(ex);
        }
        let all = t_all.elapsed();
        self.stats.refresh_us += all.as_micros() as u64;
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if all >= std::time::Duration::from_millis(50) && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 100 {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            let p = self.rparts;
            crate::info!("native exec: a long refresh of main's changed images ({:.1} ms): the asks handed over {:.1}, main's changes taken {:.1}, the shared images checked {:.1}, the sequences read under main's lock {:.1}, the refills {:.1}", ms(all), ms(p[0]), ms(p[1]), ms(p[2]), ms(p[3]), ms(p[4]));
        }
    }

    fn refresh_inner(&mut self, ex: &mut Exec) {
        // (Alone mode: main's cache uploads a texture again after the CPU wrote its memory only when
        // it is asked for it, as main's renderer does at each use: each texture asked of it is asked
        // again at every flip, so that the glyphs the title draws into its font textures and the
        // mips it streams in later reach the executor. Asked at its first use only, the area name's
        // text, the counters and the arrival's flames stayed blank or black, runs -130828, -131035.)
        // (A quarter of them at each flip, in turn (`DS_NATIVE_ALONE_RETEX_EVERY`, default 4): all
        // of them at every flip, main's cache hashing their parts, took ~10% of the executor's time,
        // run -221700. A glyph or a streamed mip reaches the executor up to three flips later.)
        let tp = std::time::Instant::now();
        if super::exec::alone() && alone_retex() && !self.alone_ts.is_empty() {
            let frame = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
            static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let every = (*EVERY.get_or_init(|| std::env::var("DS_NATIVE_ALONE_RETEX_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(4))).max(1);
            self.retex_turn = self.retex_turn.wrapping_add(1);
            let phase = self.retex_turn % every;
            let tf = self.title_flip;
            let images = &self.images;
            // (Textures made in the last `retex_fresh` flips asked at every flip, in turn or not: a
            // texture first used before the title's streaming wrote its texels, as at the arrival
            // after a teleport, stayed black in the executor until its turn came and the refresh's
            // thread got to it, ~0.6 s, while main's renderer, which asks for each texture at each
            // draw, showed it as the texels came: the near pillars at Doran's arrival, run -080507
            // against -081026.)
            let fresh = retex_fresh();
            // (And the textures the title's streaming completed a chunk of since the last flip, at
            // once: `note_streamed`.)
            let streamed: HashSet<u64> = std::mem::take(&mut *STREAMED_BASES.lock()).into_iter().collect();
            let mut list: Vec<[u32; 8]> = self.alone_ts.iter().filter(|(k, _)| images.get(k).is_some_and(|i| tf.saturating_sub(i.last) <= RETEX_RECENT)).enumerate().filter(|(i, (k, _))| i % every == phase || images.get(k).is_some_and(|img| tf.saturating_sub(img.first) <= fresh)).map(|(_, (_, r))| *r).collect();
            if !streamed.is_empty() {
                self.stats.streamed_notes += streamed.len() as u64;
                let before = list.len();
                for (k, r) in self.alone_ts.iter() {
                    if streamed.contains(&k.base) && !list.contains(r) {
                        list.push(*r);
                    }
                }
                self.stats.streamed_asks += (list.len() - before) as u64;
                self.stats.streamed_known += self.alone_ts.keys().filter(|k| streamed.contains(&k.base)).count() as u64;
            }
            if retex_thread() {
                let tx = RETEX_TX.get_or_init(|| {
                    let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<[u32; 8]>, u64)>(1);
                    std::thread::Builder::new()
                        .name("native-retex".into())
                        .spawn(move || {
                            crate::thread::pin_native();
                            while let Ok((list, frame)) = rx.recv() {
                                retex_ask(&list, frame);
                            }
                        })
                        .expect("the native texture refresh's thread");
                    crate::info!("native exec: alone mode: textures asked of main's cache on a thread of their own");
                    tx
                });
                // (Its thread still on the last ones: this quarter again at the next flip.)
                if let Err(std::sync::mpsc::TrySendError::Full(_)) = tx.try_send((list, frame)) {
                    self.retex_turn = self.retex_turn.wrapping_sub(1);
                    self.stats.retex_skipped += 1;
                }
            } else {
                retex_ask(&list, frame);
            }
        }
        // (Only the images at the bases main changed since the last flip, and those whose refill
        // failed: every image's sequence read under main's lock at each flip was ~120 ms a flip
        // at the gate's load.)
        self.rparts[0] = tp.elapsed();
        let tp = std::time::Instant::now();
        let (bases, all) = crate::gpu::images::take_content_changes();
        self.release_pins(ex);
        self.rparts[1] = tp.elapsed();
        let tp = std::time::Instant::now();
        if super::exec::shares_textures() {
            self.check_shared(ex, &bases, all);
            self.promote(ex);
        }
        self.rparts[2] = tp.elapsed();
        if bases.is_empty() && !all && self.refill_retry.is_empty() {
            return;
        }
        let set: HashSet<u64> = bases.into_iter().collect();
        let retry = std::mem::take(&mut self.refill_retry);
        let keys: Vec<ImageKey> = self.seqs.keys().filter(|k| (all || set.contains(&k.base) || retry.contains(*k)) && self.images.contains_key(k) && !self.written.contains_key(k) && !self.drawn.contains(k)).copied().collect();
        if keys.is_empty() {
            return;
        }
        // (The refresh's thread on a batch: these read back at a later flip rather than wait for
        // it (`MAIN_TEX`). Waited for, the flips' op took 50-170 ms while it re-uploaded large
        // textures at the route's streaming, heavy views ~9 flips a second there, run -092953.)
        if retex_thread() && MAIN_TEX.is_locked() {
            self.refill_retry.extend(keys);
            self.stats.retex_skipped += 1;
            return;
        }
        let tp = std::time::Instant::now();
        let now: Vec<Option<(u64, bool)>> = crate::gpu::images::with(|im| keys.iter().map(|k| im.content_seq_for(k)).collect());
        self.rparts[3] = tp.elapsed();
        let tp = std::time::Instant::now();
        let mut flip_bytes = 0u64;
        for (k, n) in keys.iter().zip(now) {
            let Some((seq, gpu)) = n else { continue };
            if gpu || self.seqs.get(k) == Some(&seq) {
                continue;
            }
            let t0 = std::time::Instant::now();
            let before = self.seqs.get(k).copied();
            // (At most `REFILL_FLIP_BYTES` a flip, a large image in pieces over several flips: at
            // 1-1's level load whole texture arrays refilled at once held flips 100-200 ms, the
            // shadow atlas's 320 MiB 106 ms, run -040858. An image's other refills wait for the
            // next flip once the budget is spent.)
            if flip_bytes >= refill_flip_bytes() {
                self.refill_retry.insert(*k);
                continue;
            }
            let from = match self.refilling.get(k) {
                Some(&(target, level, layer)) if target == seq => (level, layer),
                _ => (0, 0),
            };
            let refill = self.sync_range(ex, k, read_main_unlocked, from, refill_flip_bytes().saturating_sub(flip_bytes));
            if refill_log() {
                if let Ok((b, _)) = &refill {
                    if *b >= 1 << 20 {
                        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 400 {
                            let src = crate::gpu::images::with(|im| im.share_source(k).map(|s| format!("main's memory {:#x}+{:#x}", vk::Handle::as_raw(s.memory), s.offset)).unwrap_or_else(|e| format!("not shareable: {e}")));
                            crate::info!("native exec: refill at flip {}: {:#x} {}x{}x{} {:?} ({} levels{}) {} KiB in {:.2} ms (its sequence {:?} -> {seq}); given up sharing: {}; written by the executor: {}; {src}", self.title_flip, k.base, k.width, k.height, k.layers, k.format, k.levels, if k.ty3d { ", 3D" } else { "" }, b >> 10, t0.elapsed().as_secs_f64() * 1e3, before, self.no_share.contains(k), self.write_gen.contains_key(k));
                        }
                    }
                }
            }
            match refill {
                Ok((b, Some((level, layer)))) => {
                    flip_bytes += b;
                    self.refilling.insert(*k, (seq, level, layer));
                    self.refill_retry.insert(*k);
                    self.stats.refill_bytes += b;
                    self.stats.refill_us += t0.elapsed().as_micros() as u64;
                    self.stats.refill_pieces += 1;
                }
                Ok((b, None)) => {
                    flip_bytes += b;
                    self.refilling.remove(k);
                    self.stats.refills += 1;
                    self.stats.refill_bytes += b;
                    self.stats.refill_us += t0.elapsed().as_micros() as u64;
                    static SLOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let slow = t0.elapsed() >= std::time::Duration::from_millis(50) && SLOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40;
                    if self.stats.refills <= 8 || slow {
                        // (Tiny images: their bytes now, main's.)
                        let bytes = if b <= 64 { crate::gpu::images::with(|im| im.read_level_for(k, 0, 0, 1)).map_or(String::new(), |(d, _)| format!("; main's bytes now {:02x?}", &d[..d.len().min(16)])) } else { String::new() };
                        crate::info!("native exec: image {:#x} {}x{}x{} {:?} filled again: main wrote its texels again (its sequence {before:?} -> {seq}, {} KiB, {:.2} ms{bytes})", k.base, k.width, k.height, k.layers, k.format, b >> 10, t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                Err(_) => {
                    // (Tried again at the next flip.)
                    self.refill_retry.insert(*k);
                }
            }
        }
        self.rparts[4] = tp.elapsed();
    }

    /// Every frame drawn, at a flip: the new images not yet filled tried again (up to 120
    /// flips each), unless the executor has drawn or stored to them since.
    pub fn fill_pending(&mut self, ex: &mut Exec) {
        if self.unfilled.is_empty() {
            return;
        }
        let keys: Vec<ImageKey> = self.unfilled.keys().copied().collect();
        for k in keys {
            if !self.images.contains_key(&k) || self.written.contains_key(&k) || self.drawn.contains(&k) || self.unfilled.get(&k).is_some_and(|&n| n >= 120) {
                self.unfilled.remove(&k);
                continue;
            }
            self.fill_now(ex, &k);
        }
    }

    /// Every image synced from main's cache (at a held sync): (images, bytes, failed).
    pub fn sync_all(&mut self, ex: &mut Exec) -> (u64, u64, u64) {
        let keys: Vec<ImageKey> = self.images.keys().copied().collect();
        let (mut n, mut bytes, mut failed) = (0u64, 0u64, 0u64);
        for k in keys {
            match self.sync_one(ex, &k) {
                Ok(b) => {
                    n += 1;
                    bytes += b;
                }
                Err(_) => failed += 1,
            }
            // (Staging in bounded pieces: each image's copies done before the next.)
            let _ = ex.wait_idle();
        }
        self.written.clear();
        self.drawn.clear();
        // (Every image as main has it: none is newer than another.)
        self.write_gen.clear();
        self.fed.clear();
        self.layout_gen += 1;
        (n, bytes, failed)
    }

    /// The images the executor's dispatches wrote since the last sync, each
    /// level against main's (the frame just checked): a report line.
    pub fn compare_written(&mut self, ex: &mut Exec, tainted: &std::collections::HashSet<u64>) -> (String, Vec<u64>) {
        // (Native on its own: main's renderer, the other side, not started.)
        if super::own() {
            return ("images not compared: native on its own, main's renderer not started".to_string(), Vec::new());
        }
        let (mut equal, mut differ, mut tainted_n, mut failed) = (0u64, 0u64, 0u64, 0u64);
        let mut by_writer: HashMap<u64, (u64, u64, u64, String)> = HashMap::default();
        let mut lines: Vec<String> = Vec::new();
        // (In the order of their last store in the frame, `write_gen`: the first wrong one nearest the
        // cause.)
        let mut written: Vec<(ImageKey, u64)> = self.written.iter().map(|(k, w)| (*k, *w)).collect();
        written.sort_by_key(|(k, _)| self.write_gen.get(k).copied().unwrap_or(u64::MAX));
        for (key, writer) in written {
            if tainted.contains(&key.base) {
                tainted_n += 1;
                lines.push(format!("#{} {:#x} {}x{}x{} {:?} by {writer:016x}: tainted", self.write_gen.get(&key).copied().unwrap_or(0), key.base, key.width, key.height, key.layers, key.format));
                // (Not in the frame an image was made in: unfilled, it holds only that frame's work.)
                if dump_images() && self.images.get(&key).is_some_and(|i| i.synced) && self.dumped.insert(key) {
                    if let (Some(img), Some(dir)) = (self.images.get(&key), crate::run_dir()) {
                        let count = if key.ty3d { 1 } else { key.layers.max(1) };
                        let len = Exec::level_bytes(&img.n, 0, count, unit_of(key.format));
                        if let (Ok(mine), Ok((theirs, _))) = (ex.read_level(&img.n, 0, 0, count, len), crate::gpu::images::with(|im| im.read_level_for(&key, 0, 0, count))) {
                            let dir = dir.join("images");
                            let _ = std::fs::create_dir_all(&dir);
                            let name = format!("{:x}-{:?}-{}x{}x{}-tainted", key.base, key.format, key.width, key.height, count);
                            let _ = std::fs::write(dir.join(format!("{name}-native.bin")), &mine);
                            let _ = std::fs::write(dir.join(format!("{name}-translated.bin")), &theirs);
                        }
                    }
                }
                continue;
            }
            let Some(img) = self.images.get(&key) else { continue };
            let synced = img.synced;
            let count = if key.ty3d { 1 } else { key.layers.max(1) };
            let mut same = true;
            let (mut dw, mut close) = (0u64, 0u64);
            let mut first = String::new();
            let mut ok = true;
            for level in 0..key.levels.max(1) {
                // (Read in pieces of layers of at most 64 MiB: the shadow atlas's 80 layers
                // take 320.)
                let unit = unit_of(key.format);
                let per = Exec::level_bytes(&img.n, level, 1, unit).max(1);
                let step = if key.ty3d { 1 } else { ((64u64 << 20) / per).clamp(1, count as u64) as u32 };
                let (mut mine, mut theirs) = (Vec::new(), Vec::new());
                let mut layer = 0;
                while layer < count {
                    let n = step.min(count - layer);
                    let len = Exec::level_bytes(&img.n, level, n, unit);
                    let Ok(a) = ex.read_level(&img.n, level, layer, n, len) else {
                        ok = false;
                        break;
                    };
                    match crate::gpu::images::with(|im| im.read_level_for(&key, level, layer, n)) {
                        Ok((b, _)) if b.len() == a.len() => {
                            mine.extend_from_slice(&a);
                            theirs.extend_from_slice(&b);
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                    layer += n;
                }
                if !ok {
                    break;
                }
                if level == 0 && key.base == super::exec::trace_depth() && crate::gpu::images::is_depth(key.format) {
                    if let Ok(mut m) = DEPTH_MEASURE.lock() {
                        *m = Some(depth_measure(&mine, &theirs));
                    }
                }
                if mine != theirs {
                    same = false;
                    let d = ::native::check::compare(&mine, &theirs);
                    dw += d.dwords as u64;
                    close += d.float_close as u64;
                    if level == 0 {
                        // (A 10-bit output image: the mean absolute difference over its colour
                        // channels in 8-bit units and the share of texels off by more than 4/255,
                        // the picture's measure where noise makes most dwords differ.)
                        let visual = if key.format == vk::Format::A2B10G10R10_UNORM_PACK32 && mine.len() == theirs.len() {
                            let (mut sum, mut far, mut n) = (0f64, 0u64, 0u64);
                            for (a, b) in mine.chunks_exact(4).zip(theirs.chunks_exact(4)) {
                                let (x, y) = (u32::from_le_bytes([a[0], a[1], a[2], a[3]]), u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                                let mut worst = 0f64;
                                for sh in [0, 10, 20] {
                                    let dv = (((x >> sh) & 0x3FF) as f64 - ((y >> sh) & 0x3FF) as f64).abs() * 255.0 / 1023.0;
                                    sum += dv;
                                    worst = worst.max(dv);
                                }
                                far += (worst > 4.0) as u64;
                                n += 1;
                            }
                            format!(" (mean {:.2}/255, {:.1}% of texels off by more than 4/255)", sum / (3 * n.max(1)) as f64, 100.0 * far as f64 / n.max(1) as f64)
                        } else {
                            String::new()
                        };
                        lines.push(format!("#{} {:#x} {}x{}x{} {:?} ({} levels) by {writer:016x}: {} of {} dwords{visual}", self.write_gen.get(&key).copied().unwrap_or(0), key.base, key.width, key.height, key.layers, key.format, key.levels, d.dwords, mine.len() / 4));
                        if dump_images() && synced && self.dumped.insert(key) {
                            if let Some(dir) = crate::run_dir() {
                                let dir = dir.join("images");
                                let _ = std::fs::create_dir_all(&dir);
                                let name = format!("{:x}-{:?}-{}x{}x{}", key.base, key.format, key.width, key.height, count);
                                let _ = std::fs::write(dir.join(format!("{name}-native.bin")), &mine);
                                let _ = std::fs::write(dir.join(format!("{name}-translated.bin")), &theirs);
                            }
                        }
                    }
                    if first.is_empty() {
                        if let Some(i) = mine.chunks_exact(4).zip(theirs.chunks_exact(4)).position(|(a, b)| a != b) {
                            let rd = |b: &[u8]| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                            first = format!("level {level} dword {i}: native {:#x}, translated {:#x}", rd(&mine), rd(&theirs));
                        }
                    }
                }
            }
            if !ok {
                failed += 1;
                continue;
            }
            if same {
                equal += 1;
                lines.push(format!("#{} {:#x} {}x{}x{} {:?} ({} levels) by {writer:016x}: equal", self.write_gen.get(&key).copied().unwrap_or(0), key.base, key.width, key.height, key.layers, key.format, key.levels));
            } else {
                differ += 1;
                let e = by_writer.entry(writer).or_insert((0, 0, 0, String::new()));
                e.0 += 1;
                e.1 += dw;
                e.2 += close;
                if e.3.is_empty() {
                    e.3 = format!("{:#x} {}x{}x{} {:?}: {first}", key.base, key.width, key.height, key.layers, key.format);
                }
            }
        }
        // (`DS_NATIVE_EXEC_DUMP_BASES`: every image the executor holds at those bases, once, as
        // `<name>-input-native.bin` and `-translated.bin`.)
        if dump_images() {
            for &b in dump_bases() {
                let keys: Vec<ImageKey> = self.images.keys().filter(|k| k.base == b).copied().collect();
                for key in keys {
                    if !self.dumped.insert(key) {
                        continue;
                    }
                    let (Some(img), Some(dir)) = (self.images.get(&key), crate::run_dir()) else { continue };
                    let count = if key.ty3d { 1 } else { key.layers.max(1) };
                    let len = Exec::level_bytes(&img.n, 0, count, unit_of(key.format));
                    if len > (256 << 20) {
                        continue;
                    }
                    if let (Ok(mine), Ok((theirs, _))) = (ex.read_level(&img.n, 0, 0, count, len), crate::gpu::images::with(|im| im.read_level_for(&key, 0, 0, count))) {
                        let dir = dir.join("images");
                        let _ = std::fs::create_dir_all(&dir);
                        let name = format!("{:x}-{:?}-{}x{}x{}-input", key.base, key.format, key.width, key.height, count);
                        let _ = std::fs::write(dir.join(format!("{name}-native.bin")), &mine);
                        let _ = std::fs::write(dir.join(format!("{name}-translated.bin")), &theirs);
                    }
                }
            }
        }
        let mut v: Vec<(u64, (u64, u64, u64, String))> = by_writer.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        let top: Vec<String> = v.iter().take(6).map(|(h, (n, d, c, ex))| format!("{h:016x} {n} images, {d} dwords, {c} within float tolerance ({ex})")).collect();
        if !lines.is_empty() {
            crate::info!("native exec: images written in the checked frame (level 0 where they differ): {}", lines.join("; "));
        }
        let writers: Vec<u64> = v.iter().map(|(h, _)| *h).take(8).collect();
        (
            format!(
                "images its dispatches wrote: {equal} equal, {differ} differ, {tainted_n} written by left-out work too, {failed} not compared{}",
                if top.is_empty() { String::new() } else { format!("; differing by last writer: {}", top.join("; ")) }
            ),
            writers,
        )
    }

    /// The executor's image for a render target's key: the image of that
    /// key, else one at the same base of the same size and texel size (a
    /// texture's key of the same memory), else a new one filled from main's
    /// cache.
    fn target_image(&mut self, ex: &mut Exec, key: &ImageKey) -> Result<ImageKey, String> {
        self.resolve(ex, key)
    }

    /// The attachment view a draw's target needs.
    pub fn target_view(&mut self, ex: &mut Exec, s: &super::draws::Surface) -> Result<vk::ImageView, String> {
        self.for_write = true;
        let k = self.target_image(ex, &s.key);
        self.for_write = false;
        let k = self.writable(ex, &k?)?;
        ex.before_picture_write(&self.images[&k].n)?;
        self.unfilled.remove(&k);
        self.drawn.insert(k);
        self.last_drawn.insert(k, self.now);
        self.note_written(k);
        if let Some((order, by)) = self.frame_touched.as_mut() {
            if by.insert(k, self.frame_draw_ps).is_none() {
                order.push(k);
            }
        }
        let img = &self.images[&k];
        let level = s.mip.min(k.levels.max(1) - 1);
        let layer = if k.ty3d { 0 } else { s.slice.min(k.layers.max(1) - 1) };
        let ak = (k, s.key.format.as_raw(), level, layer);
        if let Some(v) = self.att.get(&ak) {
            return Ok(*v);
        }
        let v = ex.attachment_view(&img.n, s.key.format, level, layer)?;
        self.att.insert(ak, v);
        Ok(v)
    }

    pub fn line(&self) -> String {
        let s = self.stats;
        let why: Vec<String> = self.why.iter().map(|(k, v)| format!("{k} {v}")).collect();
        format!(
            "{} images ({} MiB; {} replaced by a larger one of their memory, {} views made again over a new image of theirs, {} depth targets fed from colour stores), {} views ({} of stencil planes), {} images released at the syncs and {} made again, {} samplers, {} dummy views, {} first filled from main's cache, {} filled at their first use between holds ({} MiB, {:.1} ms; {} tries found none in main's cache, {} images left so), {} filled again as main wrote them again ({} MiB, {:.1} ms), {} fills failed, {} views or samplers not made{}",
            s.images,
            ex_bytes(self) >> 20,
            s.superseded,
            s.depth_remakes,
            s.feeds,
            s.views,
            s.stencil_views,
            s.released,
            s.remade,
            s.samplers,
            s.dummies,
            s.first_syncs,
            s.now_fills,
            s.now_bytes >> 20,
            s.now_us as f64 / 1e3,
            s.now_missed,
            self.unfilled.len(),
            s.refills,
            s.refill_bytes >> 20,
            s.refill_us as f64 / 1e3,
            s.sync_failed,
            s.failed,
            if why.is_empty() { String::new() } else { format!(" ({})", why.join(", ")) }
        )
    }
}

fn ex_bytes(r: &Reg) -> u64 {
    r.images.values().map(|i| i.n.held_bytes()).sum()
}

/// Main's texels of an image's level (layers `layer`..+`count`), read with main's image cache
/// locked only to find them (`level_source`): the copy, on main's queue, and its wait outside the
/// lock. (`sync_one`'s readback holds the cache and main's queue through the wait: filled so at
/// first use, a draw cost 213 us instead of 4.2, 298cc403.)
/// `read_main_unlocked`'s time by part (ns, all run; diagnosis, read around a slow fill by
/// `read_parts_note`): the order lock (`MAIN_TEX`), main's cache's lock with the level's source,
/// the host buffer, the copy on main's queue with its wait, the readback; and its calls.
static READ_PARTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// A fill's first and longest single copy wait (ns; reset by `read_parts_now`'s caller at a fill).
static READ_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn read_part(i: usize, d: std::time::Duration) {
    READ_PARTS[i].fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

fn read_parts_now() -> [u64; 6] {
    std::array::from_fn(|i| READ_PARTS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// A slow fill's parts since `from` (`read_parts_now`), logged.
fn read_parts_note(from: &[u64; 6], what: &str) {
    let now = read_parts_now();
    let ms = |i: usize| now[i].saturating_sub(from[i]) as f64 / 1e6;
    let w = |i: usize| READ_WAITS[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
    crate::info!("native exec: {what}: its reads of main's cache by part (ms): the order lock {:.1}, main's cache's lock and the level's source {:.1}, a host buffer {:.1}, the copy on main's queue and its wait {:.1} (the first {:.1}, the longest {:.1}), the readback {:.1}; {} reads", ms(0), ms(1), ms(2), ms(3), w(0), w(1), ms(4), now[5].saturating_sub(from[5]));
}

fn read_main_unlocked(key: &ImageKey, level: u32, layer: u32, count: u32) -> Result<(Vec<u8>, ImageKey, u64), String> {
    use parking_lot::Mutex;
    struct Reader(vk::CommandBuffer, vk::Fence);
    unsafe impl Send for Reader {}
    static READER: Mutex<Option<Reader>> = Mutex::new(None);
    READ_PARTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    let _order = MAIN_TEX.lock();
    let t1 = std::time::Instant::now();
    read_part(0, t1 - t0);
    let src = crate::gpu::images::with(|im| im.level_source(key, level, layer, count));
    let t2 = std::time::Instant::now();
    read_part(1, t2 - t1);
    let src = src?;
    let c = crate::gpu::vk::ctx();
    let mut g = READER.lock();
    if g.is_none() {
        unsafe {
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| e.to_string())?;
            let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            *g = Some(Reader(cmd, fence));
        }
    }
    let Reader(cmd, fence) = *g.as_ref().unwrap();
    let (buf, mem, ptr) = c.host_buffer(src.size, vk::BufferUsageFlags::TRANSFER_DST)?;
    let t3 = std::time::Instant::now();
    read_part(2, t3 - t2);
    let free = || unsafe {
        c.device.destroy_buffer(buf, None);
        c.device.unmap_memory(mem);
        c.device.free_memory(mem, None);
    };
    unsafe {
        let r = (|| -> Result<(), String> {
            c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| e.to_string())?;
            c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: src.aspect, mip_level: level, base_array_layer: src.layer, layer_count: src.layers })
                .image_extent(vk::Extent3D { width: src.width, height: src.height, depth: src.depth });
            c.device.cmd_copy_image_to_buffer(cmd, src.image, vk::ImageLayout::GENERAL, buf, &[region]);
            let hb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[hb], &[], &[]);
            c.device.end_command_buffer(cmd).map_err(|e| e.to_string())?;
            c.submit(cmd, &[], &[], fence)
        })();
        if let Err(e) = r {
            free();
            return Err(e);
        }
        if let Err(e) = c.device.wait_for_fences(&[fence], true, 5_000_000_000) {
            // (Still in flight: its buffer is left, not freed under the GPU.)
            return Err(format!("main's copy of a level did not end: {e}"));
        }
        let _ = c.device.reset_fences(&[fence]);
    }
    let t4 = std::time::Instant::now();
    read_part(3, t4 - t3);
    let d = (t4 - t3).as_nanos() as u64;
    let _ = READ_WAITS[0].compare_exchange(0, d, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed);
    READ_WAITS[1].fetch_max(d, std::sync::atomic::Ordering::Relaxed);
    let out = unsafe { std::slice::from_raw_parts(ptr, src.size as usize).to_vec() };
    free();
    read_part(4, t4.elapsed());
    Ok((out, src.key, src.content_seq))
}

/// The most bytes a flip refills from main's cache (`Reg::refresh_inner`): a larger image goes on
/// at the next flips (~20 ms a flip at ~3 GB/s). Off unless `DS_NATIVE_REFILL_PIECES=1`
/// (2026-12-01 ~06:30): two short tests in a row drew garbage over the courtyard's walls (runs
/// -045704, -050226), likely layers a refill never reached: when main's sequence changes before a
/// refill's last piece the refill starts again at layer 0 (`refilling`), so a large array main
/// keeps writing may never be whole; to be fixed (a pass always finished, its sequence the one at
/// its start) and seen right before it is on again.
/// `DS_NATIVE_REFILL_LOG=1` (diagnosis): refills of main's changed images of 1 MiB or more logged
/// (`Reg::refresh_inner`), the first 400.
fn refill_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_REFILL_LOG").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_CUBE_GUESS=1`: every square array of 6 or more layers keyed cube, as before
/// 2026-12-04 (`Reg::new_image`), for an A/B.
fn cube_guess() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_CUBE_GUESS").ok().as_deref() == Some("1"))
}

fn refill_flip_bytes() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| if std::env::var("DS_NATIVE_REFILL_PIECES").ok().as_deref() == Some("1") { 64 << 20 } else { u64::MAX })
}

/// `DS_NATIVE_PAST_ALLOC=0`: a volume's or an array's T# whose memory runs past its allocation's
/// end gets its image made as named (`make_view`).
fn past_alloc_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PAST_ALLOC").ok().as_deref() != Some("0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(width: u32, height: u32, ty: u32, depth: u32, max_mip: u32) -> Tsharp {
        let mut t = Tsharp::decode(&[0; 8]);
        (t.width, t.height, t.ty, t.depth, t.max_mip) = (width, height, ty, depth, max_mip);
        t
    }

    #[test]
    fn levels_past_chain_names_other_data() {
        // The menus' placeholder: one level, and the particle program's words 4-7 naming 12-15.
        assert!(!levels_past_chain(&t(4, 4, 9, 1, 0)));
        assert!(!levels_past_chain(&t(4, 4, 9, 1, 2)));
        assert!(levels_past_chain(&t(4, 4, 9, 1, 3)));
        assert!(levels_past_chain(&t(4, 4, 9, 3554, 11)));
        // A whole chain, and the 1280x720 pyramid named with 13.
        assert!(!levels_past_chain(&t(2048, 2048, 9, 1, 11)));
        assert!(levels_past_chain(&t(2048, 2048, 9, 1, 12)));
        assert!(!levels_past_chain(&t(1280, 720, 9, 1, 10)));
        assert!(levels_past_chain(&t(1280, 720, 9, 737, 12)));
        // A volume's depth counts, an array's layers do not, multisampling holds samples there.
        assert!(!levels_past_chain(&t(16, 16, 10, 256, 8)));
        assert!(levels_past_chain(&t(16, 16, 13, 256, 8)));
        assert!(!levels_past_chain(&t(16, 16, 14, 1, 3)));
    }
}
