//! Images across queues (L3 of the live plan). The live engine records each game queue into its own command buffers, and the order in
//! which two queues record is not the order in which the device runs them. A layout kept per queue is then wrong whenever two queues
//! touch one image: the second queue would take the image for new (`UNDEFINED`, its contents dropped) or in the layout the first queue
//! left it in at record time, not at run time. The rules here are the ones a PC engine uses for an image shared by queues:
//!
//! * Sharing (Vulkan, `VkSharingMode`): an `EXCLUSIVE` image "must only be accessed by queues in the queue family that has ownership",
//!   and taking it into another family without a transfer makes its contents undefined. The live engine's compute queues run on a
//!   family of their own on a device that has one, so with more than one family in use an image is made `CONCURRENT` over exactly the
//!   families in use (`sharing_families`, a pure function of the live switch and the families). An ownership transfer is not used:
//!   its release must be recorded on the source family in the batch that last used the image, and a live command arrives as the game
//!   submits it, so that batch has usually been closed before the next use is known. One family in use, and every replay, stay
//!   `EXCLUSIVE`.
//! * Every image has a HOME layout by aspect (`home_of`): the one layout every bindless descriptor of that aspect names. Colour:
//!   `GENERAL` (Vulkan, "Image Layouts": it "supports all types of device access"). Depth and stencil:
//!   `DEPTH_STENCIL_READ_ONLY_OPTIMAL` (the layout a depth read descriptor names). Outside a batch's own commands an image is in it: a
//!   batch's first use of an image starts from HOME, and every batch returns the images it used to HOME before it closes
//!   (`close_batch`, called by the spine for the batch's command buffer), in ONE `vkCmdPipelineBarrier2` per batch.
//! * An image is new only at its first use anywhere (`born`): a second queue's first use is not a use of a new image.
//! * A queue claims an image (`enter`) only when every other queue's last use of it is at or below what the queue already waits for
//!   (the batch is done, or a timeline wait on it is already recorded: `covered`). The check and the claim are one step under one lock,
//!   so two queues cannot both pass the check and then both change the image's layout with no wait between them. When a use is not
//!   covered `enter` returns what is still needed (`Need`): the recorder records the GPU-side timeline wait (`Spine::gpu_wait`) and
//!   asks again. The same-queue order of the two batches is the device's order, so HOME is true when the wait passes, and the
//!   semaphore wait is the memory dependency that makes the writes visible.
//! * A shader that wrote a descriptor can reach any image: a command through one (`sync_unbounded_images` of the recorder) waits for
//!   every other queue's newest batch that wrote an image (`image_writer`), and the images this queue holds in a layout such a
//!   descriptor does not name go to the layout it names, in one barrier call (`take_moves`).
//! * A retired image (`retire`: its range decommitted or a different description made at its base) is forgotten here and names the
//!   batch value of every queue's last use of it: it, and its bindless slot, are freed once every queue has passed those values.
//!
//! Cost per image use: one lock of this table (a leaf lock: nothing in it calls the spine or the device while held, except the one
//! barrier call of `close_batch` after the lock is dropped) and about three hash operations, plus one more lock and look-up for the
//! recorder's look before it opens its command buffer (`needs`); per batch: one barrier call for all the images the batch left in
//! another layout. A queue's repeated use of an image inside one batch costs no device work beyond `image_step`'s own. The counters
//! are plain adds under the lock or relaxed atomics on events that are not per use.

use super::issue::barrier::{DepthLocations, Held as Locations, ImgState, ImgStep, Retake, Seen, Watch, image_step, watch_of, writes};
use super::issue::seam::Use;
use super::live::CmdOps;
use super::submit::MAX_QUEUES;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The layout an image of `aspect` rests in between batches.
pub fn home_of(aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
    if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::GENERAL
    }
}

/// The queue families an image is made `CONCURRENT` over: `Some(the distinct families)` when the live engine is on and more than one
/// family is in use, else `None` (`EXCLUSIVE`: one family, or a replay, which records into one queue).
pub fn sharing_families(live: bool, families: &[u32]) -> Option<Vec<u32>> {
    let mut out: Vec<u32> = Vec::new();
    for &f in families {
        if !out.contains(&f) {
            out.push(f);
        }
    }
    (live && out.len() > 1).then_some(out)
}

/// The name a use of a replaced image is refused by (`Refuse::Buried`): a queue that fetched the surface before another queue grew or replaced
/// it, and used it after. By the game's own synchronisation the use races the reshape; the image it names is no longer the surface's.
pub const USED_AFTER_RESHAPE: &str = "surface_used_after_reshape";

/// The stop name of a carry or a claim that did not settle within `live::CARRY_MAX` tries (two queues that keep taking one image from
/// each other inside one command; never expected: counted in the row as `image_carry_unsettled`).
pub const CARRY_UNSETTLED: &str = "image_carry_unsettled";

static MADE_CONCURRENT: AtomicU64 = AtomicU64::new(0);
static MADE_EXCLUSIVE: AtomicU64 = AtomicU64::new(0);
static FAMILIES_NOTE: Mutex<String> = Mutex::new(String::new());

/// An image was made: `sharing` is what `sharing_families` said for it (the `NFRAME LIVE` row counts them).
pub fn note_made(sharing: &Option<Vec<u32>>) {
    match sharing {
        Some(f) => {
            if MADE_CONCURRENT.fetch_add(1, Ordering::Relaxed) == 0 {
                *FAMILIES_NOTE.lock() = f.iter().map(u32::to_string).collect::<Vec<_>>().join("+");
            }
        }
        None => {
            MADE_EXCLUSIVE.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// What a use of an image still needs before it: the batch of another queue it must wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Need {
    pub slot: usize,
    pub value: u64,
    /// That batch wrote the image (false: it only read it; a read after a read waits only to find the image at home).
    pub wrote: bool,
}

/// Which images a descriptor a shader wrote can reach (the bindless table).
pub trait Reach {
    fn any(&self, images: &[vk::Image]) -> Vec<vk::Image>;
    fn storage(&self, images: &[vk::Image]) -> Vec<vk::Image>;
    fn depth(&self, images: &[vk::Image]) -> Vec<vk::Image>;
}

/// [`Reach`] on the process's bindless table.
pub struct BindlessReach;

impl Reach for BindlessReach {
    fn any(&self, images: &[vk::Image]) -> Vec<vk::Image> {
        super::bindless::reachable_among(images.iter().copied())
    }
    fn storage(&self, images: &[vk::Image]) -> Vec<vk::Image> {
        super::bindless::reachable_storage_among(images.iter().copied())
    }
    fn depth(&self, images: &[vk::Image]) -> Vec<vk::Image> {
        super::bindless::reachable_depth_among(images.iter().copied())
    }
}

struct Held {
    state: ImgState,
    aspect: vk::ImageAspectFlags,
}

/// The images a queue's open batch holds in a layout a descriptor a shader wrote may not name, by what they would need (the live
/// form of the replay's `Watched`): colour images in an attachment or copy layout, colour images in `SHADER_READ_ONLY_OPTIMAL`, depth
/// or stencil images in any layout but `DEPTH_STENCIL_READ_ONLY_OPTIMAL`.
#[derive(Default)]
struct Marks {
    attach: HashMap<vk::Image, vk::ImageAspectFlags>,
    read_only: HashMap<vk::Image, vk::ImageAspectFlags>,
    depth: HashMap<vk::Image, vk::ImageAspectFlags>,
}

impl Marks {
    fn note(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, layout: vk::ImageLayout) {
        self.attach.remove(&image);
        self.read_only.remove(&image);
        self.depth.remove(&image);
        match watch_of(aspect, layout) {
            Watch::None => {}
            Watch::Attach => {
                self.attach.insert(image, aspect);
            }
            Watch::ReadOnly => {
                self.read_only.insert(image, aspect);
            }
            Watch::Depth => {
                self.depth.insert(image, aspect);
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.attach.is_empty() && self.read_only.is_empty() && self.depth.is_empty()
    }

    fn clear(&mut self) {
        self.attach.clear();
        self.read_only.clear();
        self.depth.clear();
    }
}

/// Each queue's newest batch that used an image, and whether that batch wrote it.
#[derive(Clone, Copy, Default)]
struct LastUse {
    value: [u64; MAX_QUEUES],
    /// Bit `s`: queue `s`'s newest batch wrote the image.
    wrote: u8,
    /// The image was replaced by another (grown, made again, its plane taken): it is buried at the current epoch and freed once every queue
    /// has passed its last use. Any use of it from now on is refused (`USED_AFTER_RESHAPE`). Cleared with the entry when the image is
    /// destroyed (`retire`).
    buried: bool,
}

/// An image use that is refused (`ImageLife::enter`).
#[derive(Debug, PartialEq)]
pub enum Refuse {
    /// Another queue's use of the image is not covered: the batches to wait for.
    Need(Vec<Need>),
    /// The image was replaced by a reshape (`ImageLife::bury`): a use of it after that races the reshape and is refused by name.
    Buried,
}

#[derive(Default)]
struct State {
    /// Images some queue has used: their contents are defined and, between batches, in their home layout.
    born: HashSet<vk::Image>,
    last: HashMap<vk::Image, LastUse>,
    /// Per queue: the images its open batch has used, with their state in that batch.
    held: Vec<HashMap<vk::Image, Held>>,
    /// Per queue: the held images a descriptor a shader wrote may not name.
    marks: Vec<Marks>,
    /// Per queue: the newest batch that wrote an image (a declared write, or a write through a descriptor no command named).
    image_writer: [u64; MAX_QUEUES],
    ops: Vec<Option<Arc<dyn CmdOps>>>,
    /// Image uses entered (the carried ones included).
    uses: u64,
    /// The sample locations each depth image was last rendered under (`ImageLife::set_locations`): its layout transitions, whichever queue records
    /// them, chain them (the replay recorder's book, `issue/barrier.rs`). Empty in every frame of one-sample images and standard locations.
    locs: DepthLocations,
    /// The images used before that were just rendered under other locations (`Some(now)`, None: the standard ones): the next use takes each again from
    /// UNDEFINED with them (`Retake`), once, before its own transition.
    retake: HashMap<vk::Image, Option<Locations>>,
}

/// What the `NFRAME LIVE` row says of images across queues. The recorder adds to these on events that are not per use.
#[derive(Default)]
pub struct Stats {
    /// A use that had to wait for another queue's batch (one per queue waited for), and how many of them were a read after a read.
    pub cross_waits: AtomicU64,
    pub cross_waits_read_after_read: AtomicU64,
    /// A wait that closed the queue's open batch.
    pub batch_splits: AtomicU64,
    /// Uses re-entered in the new batch after a split.
    pub carried: AtomicU64,
    /// Images returned home, and the barrier calls that did it.
    pub home_images: AtomicU64,
    pub home_calls: AtomicU64,
    /// Commands that reached images through a descriptor a shader wrote, the batches of other queues they waited for, and the images
    /// they moved.
    pub unbounded_syncs: AtomicU64,
    pub unbounded_waits: AtomicU64,
    pub unbounded_moves: AtomicU64,
    /// A carry that could not settle (see `live::CARRY_MAX`); a stop by name, never expected.
    pub carry_unsettled: AtomicU64,
    /// Uses of an image a reshape replaced, refused (`USED_AFTER_RESHAPE`), and the images buried by a reshape.
    pub used_after_reshape: AtomicU64,
    pub buried: AtomicU64,
}

pub struct ImageLife {
    st: Mutex<State>,
    stats: Stats,
}

impl Default for ImageLife {
    fn default() -> ImageLife {
        ImageLife::new()
    }
}

impl ImageLife {
    pub fn new() -> ImageLife {
        let st = State {
            held: (0..MAX_QUEUES).map(|_| HashMap::new()).collect(),
            marks: (0..MAX_QUEUES).map(|_| Marks::default()).collect(),
            ops: (0..MAX_QUEUES).map(|_| None).collect(),
            ..State::default()
        };
        ImageLife { st: Mutex::new(st), stats: Stats::default() }
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The device calls queue `slot`'s batches are recorded with (the home return at a batch's end uses them).
    pub fn attach(&self, slot: usize, ops: Arc<dyn CmdOps>) {
        if let Some(o) = self.st.lock().ops.get_mut(slot) {
            *o = Some(ops);
        }
    }

    /// The (queue, batch value) of every OTHER queue's newest use of `image`: what a use by `slot` has to wait for.
    pub fn others_last(&self, slot: usize, image: vk::Image) -> Vec<(usize, u64)> {
        let st = self.st.lock();
        match st.last.get(&image) {
            Some(l) => l.value.iter().enumerate().filter(|&(s, &v)| s != slot && v != 0).map(|(s, &v)| (s, v)).collect(),
            None => Vec::new(),
        }
    }

    fn needs_of(l: &LastUse, slot: usize, covered: &dyn Fn(usize, u64) -> bool) -> Vec<Need> {
        let mut out = Vec::new();
        for (s, &v) in l.value.iter().enumerate() {
            if s != slot && v != 0 && !covered(s, v) {
                out.push(Need { slot: s, value: v, wrote: l.wrote & (1 << s) != 0 });
            }
        }
        out
    }

    /// What a use of `image` by queue `slot` still has to wait for (a pure look: nothing is claimed). `covered(queue, value)`: the
    /// batch is done, or the queue already waits for it.
    pub fn needs(&self, slot: usize, image: vk::Image, covered: &dyn Fn(usize, u64) -> bool) -> Vec<Need> {
        let st = self.st.lock();
        match st.last.get(&image) {
            Some(l) => Self::needs_of(l, slot, covered),
            None => Vec::new(),
        }
    }

    /// The depth `image` is now rendered under sample locations `locations` of `samples` fragments (`msaa::locations_to_set`; None: the standard ones),
    /// as the draw lane tells the recorder before the image's use (`Recorder::image_locations`): the book of the replay recorder, `DepthLocations`, with
    /// its semantics: standard after custom retakes the image without a structure and every later transition chains none, custom chains them on every
    /// later transition, the same locations again change nothing. An image no queue has used has no layout to take it from: its first transition carries
    /// them. Cost: one lock and one hash lookup per multisampled rendering instance; never asked for a one-sample draw.
    pub fn set_locations(&self, image: vk::Image, samples: u32, locations: Option<(bool, [u8; 32])>) {
        let mut st = self.st.lock();
        let Seen::Now(now) = st.locs.set(image, locations.map(|(grid2, packed)| (samples, grid2, packed))) else { return };
        if st.born.contains(&image) {
            st.retake.insert(image, now);
        }
    }

    /// Queue `slot`'s open batch (it signals `value` when it closes) uses `image` as `u`. Ok: the image is claimed and the barrier the
    /// use needs before it, if any. Err: another queue's use of it is not covered (see `Need`); nothing is claimed. The check and
    /// the claim are one step under one lock.
    pub fn enter(&self, slot: usize, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, value: u64, covered: &dyn Fn(usize, u64) -> bool) -> Result<Option<ImgStep>, Refuse> {
        let mut st = self.st.lock();
        if let Some(l) = st.last.get(&image) {
            // (One flag check inside the lock the use takes anyway.)
            if l.buried {
                self.stats.used_after_reshape.fetch_add(1, Ordering::Relaxed);
                return Err(Refuse::Buried);
            }
            let need = Self::needs_of(l, slot, covered);
            if !need.is_empty() {
                return Err(Refuse::Need(need));
            }
        }
        st.uses += 1;
        let prior = match st.held[slot].get(&image) {
            Some(h) => Some(h.state),
            None if st.born.contains(&image) => Some(ImgState { layout: home_of(aspect), last: None }),
            None => None,
        };
        let (mut step, after) = image_step(prior, u, aspect);
        // A depth image rendered under custom sample locations says which in its transition, and one just rendered under other locations is taken
        // again first (`Retake`); with no such image anywhere both are one emptiness check each.
        if let (false, Some(s)) = (st.locs.is_empty(), step.as_mut()) {
            s.locations = st.locs.of(image, aspect);
        }
        if !st.retake.is_empty() {
            if let (Some(now), Some(p)) = (st.retake.remove(&image), prior) {
                let then_step = step.is_some();
                let mut s = step.unwrap_or(ImgStep { old: p.layout, new: p.layout, after_write: false, locations: None, retake: None });
                s.locations = st.locs.of(image, aspect);
                s.retake = Some(Retake { locations: now, then_step });
                step = Some(s);
            }
        }
        // The marks change only when the old or the new layout is one a descriptor a shader wrote may not name.
        if prior.is_some_and(|p| watch_of(aspect, p.layout) != Watch::None) || watch_of(aspect, after.layout) != Watch::None {
            st.marks[slot].note(image, aspect, after.layout);
        }
        st.held[slot].insert(image, Held { state: after, aspect });
        st.born.insert(image);
        let wrote = writes(u);
        {
            let l = st.last.entry(image).or_default();
            if l.value[slot] != value {
                l.value[slot] = value;
                l.wrote &= !(1 << slot);
            }
            if wrote {
                l.wrote |= 1 << slot;
            }
        }
        if wrote {
            st.image_writer[slot] = st.image_writer[slot].max(value);
        }
        Ok(step)
    }

    /// Queue `slot`'s batch is closing with command buffer `cb`: every image it left in another layout than its home goes home, in one
    /// barrier call. Returns how many images went.
    pub fn close_batch(&self, slot: usize, cb: vk::CommandBuffer) -> usize {
        let (mut list, ops) = {
            let mut st = self.st.lock();
            let held = std::mem::take(&mut st.held[slot]);
            st.marks[slot].clear();
            let locs = &st.locs;
            let list: Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)> = held
                .into_iter()
                .filter(|(_, h)| h.state.layout != home_of(h.aspect))
                .map(|(image, h)| (image, h.aspect, ImgStep { old: h.state.layout, new: home_of(h.aspect), after_write: true, locations: locs.of(image, h.aspect), retake: None }))
                .collect();
            (list, st.ops[slot].clone())
        };
        if list.is_empty() {
            return 0;
        }
        list.sort_by_key(|(image, ..)| ash::vk::Handle::as_raw(*image));
        self.stats.home_images.fetch_add(list.len() as u64, Ordering::Relaxed);
        self.stats.home_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(ops) = ops {
            ops.images_home(cb, &list);
        }
        list.len()
    }

    /// The images queue `slot` holds that a descriptor a shader wrote can reach, in a layout it does not name, and the layout it
    /// names. The candidates are looked up under the lock and the table is asked outside it.
    fn reachable(&self, slot: usize, storage: bool, reach: &dyn Reach) -> Vec<(vk::Image, vk::ImageAspectFlags, vk::ImageLayout)> {
        type Cand = Vec<(vk::Image, vk::ImageAspectFlags)>;
        let (att, ro, dp): (Cand, Cand, Cand) = {
            let st = self.st.lock();
            let m = &st.marks[slot];
            if m.is_empty() {
                return Vec::new();
            }
            let all = |h: &HashMap<vk::Image, vk::ImageAspectFlags>| h.iter().map(|(&i, &a)| (i, a)).collect::<Cand>();
            (all(&m.attach), if storage { all(&m.read_only) } else { Vec::new() }, all(&m.depth))
        };
        let images = |c: &Cand| c.iter().map(|&(i, _)| i).collect::<Vec<_>>();
        let aspect = |c: &Cand, i: vk::Image| c.iter().find(|&&(x, _)| x == i).map_or(vk::ImageAspectFlags::COLOR, |&(_, a)| a);
        let mut out = Vec::new();
        if !att.is_empty() {
            out.extend(reach.any(&images(&att)).into_iter().map(|i| (i, aspect(&att, i), vk::ImageLayout::GENERAL)));
        }
        if !ro.is_empty() {
            out.extend(reach.storage(&images(&ro)).into_iter().map(|i| (i, aspect(&ro, i), vk::ImageLayout::GENERAL)));
        }
        if !dp.is_empty() {
            out.extend(reach.depth(&images(&dp)).into_iter().map(|i| (i, aspect(&dp, i), vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)));
        }
        out
    }

    /// Whether a command through a descriptor a shader wrote would have images to move first (a pure look).
    pub fn would_move(&self, slot: usize, storage: bool, reach: &dyn Reach) -> bool {
        !self.reachable(slot, storage, reach).is_empty()
    }

    /// The images queue `slot` holds that a command through a descriptor a shader wrote can reach, moved to the layout the descriptor
    /// names (the images are noted in it): what the recorder puts in one barrier call before the command.
    pub fn take_moves(&self, slot: usize, storage: bool, reach: &dyn Reach) -> Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)> {
        let moves = self.reachable(slot, storage, reach);
        if moves.is_empty() {
            return Vec::new();
        }
        let mut st = self.st.lock();
        let st = &mut *st;
        let mut out = Vec::with_capacity(moves.len());
        for (image, aspect, new) in moves {
            let Some(h) = st.held[slot].get_mut(&image) else { continue };
            if h.state.layout == new {
                continue;
            }
            out.push((image, aspect, ImgStep { old: h.state.layout, new, after_write: true, locations: st.locs.of(image, aspect), retake: None }));
            h.state = ImgState { layout: new, last: Some(Use::Write) };
            st.marks[slot].note(image, aspect, new);
        }
        out.sort_by_key(|(image, ..)| ash::vk::Handle::as_raw(*image));
        out
    }

    /// The other queues' newest batches that wrote an image and are not covered: what a command through a descriptor a shader wrote
    /// waits for (it may read any image).
    pub fn unbounded_needs(&self, slot: usize, covered: &dyn Fn(usize, u64) -> bool) -> Vec<Need> {
        let st = self.st.lock();
        st.image_writer.iter().enumerate().filter(|&(s, &v)| s != slot && v != 0 && !covered(s, v)).map(|(s, &v)| Need { slot: s, value: v, wrote: true }).collect()
    }

    /// A command of queue `slot`'s batch `value` wrote through a descriptor a shader wrote: it may have written any image, so every
    /// other queue's later command through such a descriptor waits for the batch.
    pub fn note_unbounded_write(&self, slot: usize, value: u64) {
        let mut st = self.st.lock();
        st.image_writer[slot] = st.image_writer[slot].max(value);
    }

    /// `image` was replaced by a reshape (grown, made again, its plane taken) at the current epoch: every use of it from now on is refused
    /// (`USED_AFTER_RESHAPE`). The copy that moved its contents was recorded before this (through `enter`, so it waited on the GPU for every
    /// other queue's recorded last use). The image is freed by the epoch rule (`retire`, once every queue has passed its last use).
    pub fn bury(&self, image: vk::Image) {
        self.st.lock().last.entry(image).or_default().buried = true;
        self.stats.buried.fetch_add(1, Ordering::Relaxed);
    }

    /// `image` is retired (its range decommitted, or a different description made at its base): forgotten here, so a new image of the
    /// same handle is new. Returns the batch value of each queue's last use of it: free it once `all_passed`.
    pub fn retire(&self, image: vk::Image) -> [u64; MAX_QUEUES] {
        let mut st = self.st.lock();
        st.born.remove(&image);
        st.locs.forget(image);
        st.retake.remove(&image);
        st.last.remove(&image).unwrap_or_default().value
    }

    /// The batch value of each queue's newest use of `image` without forgetting it (all zero: no queue used it).
    pub fn last_of(&self, image: vk::Image) -> [u64; MAX_QUEUES] {
        self.st.lock().last.get(&image).map_or([0; MAX_QUEUES], |l| l.value)
    }

    /// Every queue's done value has reached the last use of a retired image.
    pub fn all_passed(last: &[u64; MAX_QUEUES], done: &dyn Fn(usize) -> u64) -> bool {
        last.iter().enumerate().all(|(s, &v)| v == 0 || done(s) >= v)
    }

    /// The `NFRAME LIVE` fields of images across queues. `flips`: the flips seen (for the per-flip numbers).
    pub fn row(&self, flips: u64) -> String {
        let uses = self.st.lock().uses;
        let s = &self.stats;
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let f = flips.max(1) as f64;
        let per = |n: u64| format!("{:.2}", n as f64 / f);
        let (conc, excl) = (MADE_CONCURRENT.load(Ordering::Relaxed), MADE_EXCLUSIVE.load(Ordering::Relaxed));
        let fam = FAMILIES_NOTE.lock().clone();
        format!(
            "image_sharing={} image_families={} images_made_concurrent={conc} images_made_exclusive={excl} image_uses={uses} image_uses_per_flip={} image_cross_waits={} image_cross_waits_per_flip={} image_cross_waits_read_after_read={} image_batch_splits={} image_batch_splits_per_flip={} images_carried={} images_carried_per_flip={} home_return_images={} home_return_calls={} home_return_calls_per_flip={} unbounded_image_syncs={} unbounded_image_syncs_per_flip={} unbounded_image_waits={} unbounded_image_moves={} image_carry_unsettled={} surface_used_after_reshape={} surface_used_after_reshape_per_flip={} images_buried_by_reshape={}",
            if conc > 0 { "concurrent" } else { "exclusive" },
            if fam.is_empty() { "none".into() } else { fam },
            per(uses),
            g(&s.cross_waits),
            per(g(&s.cross_waits)),
            g(&s.cross_waits_read_after_read),
            g(&s.batch_splits),
            per(g(&s.batch_splits)),
            g(&s.carried),
            per(g(&s.carried)),
            g(&s.home_images),
            g(&s.home_calls),
            per(g(&s.home_calls)),
            g(&s.unbounded_syncs),
            per(g(&s.unbounded_syncs)),
            g(&s.unbounded_waits),
            g(&s.unbounded_moves),
            g(&s.carry_unsettled),
            g(&s.used_after_reshape),
            per(g(&s.used_after_reshape)),
            g(&s.buried),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    struct Log(Mutex<Vec<(u64, usize)>>);

    impl CmdOps for Log {
        fn barrier_all(&self, _cb: vk::CommandBuffer) {}
        fn barrier_cp(&self, _cb: vk::CommandBuffer) {}
        fn image_barrier(&self, _cb: vk::CommandBuffer, _i: vk::Image, _a: vk::ImageAspectFlags, _s: ImgStep) {}
        fn images_home(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
            assert!(images.iter().all(|(_, a, s)| s.new == home_of(*a) && s.old != home_of(*a)));
            self.0.lock().push((cb.as_raw(), images.len()));
        }
        fn update_buffer(&self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _d: &[u8]) {}
        fn copy_buffer(&self, _cb: vk::CommandBuffer, _s: vk::Buffer, _d: vk::Buffer, _so: u64, _do: u64, _n: u64) {}
        fn fill_buffer(&self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _s: u64, _v: u32) {}
    }

    const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;

    fn img(n: u64) -> vk::Image {
        vk::Image::from_raw(n)
    }

    /// Nothing is covered: another queue's use that is still there is always a need.
    fn none(_s: usize, _v: u64) -> bool {
        false
    }

    /// Everything is covered: the use is claimed whatever another queue did.
    fn all(_s: usize, _v: u64) -> bool {
        true
    }

    /// `enter` where the use is covered.
    fn go(life: &ImageLife, slot: usize, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, value: u64) -> Option<ImgStep> {
        life.enter(slot, image, aspect, u, value, &all).expect("covered")
    }

    #[test]
    fn a_first_use_anywhere_is_new_and_a_second_queues_first_use_is_not() {
        let life = ImageLife::new();
        let a = img(1);
        // Queue 0 makes the image: from UNDEFINED.
        let s = go(&life, 0, a, COLOR, Use::Write, 1).unwrap();
        assert_eq!((s.old, s.new), (vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL));
        // Queue 1's first use: the image has contents; it starts from the home layout, never UNDEFINED.
        let s = go(&life, 1, a, COLOR, Use::Read, 1).unwrap();
        assert_eq!((s.old, s.new), (home_of(COLOR), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL));
    }

    #[test]
    fn a_batch_returns_what_it_moved_to_home_in_one_call_and_the_next_batch_starts_from_home() {
        let life = ImageLife::new();
        let log = Arc::new(Log(Mutex::new(Vec::new())));
        life.attach(0, log.clone());
        let (a, b, c) = (img(1), img(2), img(3));
        go(&life, 0, a, COLOR, Use::Color, 1);
        go(&life, 0, b, COLOR, Use::Read, 1);
        go(&life, 0, c, COLOR, Use::Write, 1); // GENERAL is home already
        // A second use inside the batch is the recorder's own step (the batch holds the state).
        assert!(go(&life, 0, b, COLOR, Use::Read, 1).is_none());
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(77)), 2, "a and b left home, c did not");
        assert_eq!(log.0.lock().as_slice(), &[(77, 2)], "one call for the batch");
        assert_eq!(life.stats().home_images.load(Ordering::Relaxed), 2);
        assert_eq!(life.stats().home_calls.load(Ordering::Relaxed), 1);
        // The next batch of the queue starts from home: a read of b needs the change again, a use of c none.
        let s = go(&life, 0, b, COLOR, Use::Read, 2).unwrap();
        assert_eq!(s.old, home_of(COLOR));
        assert!(go(&life, 0, c, COLOR, Use::Write, 2).is_none());
        // A batch that moved nothing home calls nothing.
        assert_eq!(life.close_batch(1, vk::CommandBuffer::from_raw(78)), 0);
        assert_eq!(log.0.lock().len(), 1);
    }

    /// (b) A depth image rests in `DEPTH_STENCIL_READ_ONLY_OPTIMAL` (the layout a depth read descriptor names), not `GENERAL`: its next
    /// read needs no barrier, and a write goes back to it at the batch's end.
    #[test]
    fn a_depth_image_goes_home_to_the_depth_read_layout_and_its_next_read_needs_no_barrier() {
        let life = ImageLife::new();
        let log = Arc::new(Log(Mutex::new(Vec::new())));
        life.attach(0, log.clone());
        assert_eq!(home_of(DEPTH), vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!(home_of(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL), vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!(home_of(vk::ImageAspectFlags::STENCIL), vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        let d = img(9);
        let s = go(&life, 0, d, DEPTH, Use::Depth { write: true }, 1).unwrap();
        assert_eq!(s.new, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(5)), 1, "the attachment layout is not home");
        // The next batch, and another queue: a read of the depth image is in the layout already.
        assert!(go(&life, 0, d, DEPTH, Use::Read, 2).is_none(), "home to read: same layout, nothing written since");
        assert!(go(&life, 1, d, DEPTH, Use::Read, 1).is_none());
        // A depth read leaves it at home: nothing to return.
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(6)), 0);
        // Colour still rests in GENERAL.
        let c = img(10);
        go(&life, 0, c, COLOR, Use::Write, 3);
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(7)), 0);
    }

    #[test]
    fn another_queues_last_use_is_what_a_use_waits_for() {
        let life = ImageLife::new();
        let a = img(5);
        assert!(life.others_last(1, a).is_empty(), "an image no queue used");
        go(&life, 0, a, COLOR, Use::Write, 4);
        assert_eq!(life.others_last(1, a), vec![(0, 4)]);
        assert!(life.others_last(0, a).is_empty(), "a queue never waits for itself");
        go(&life, 1, a, COLOR, Use::Read, 9);
        assert_eq!(life.others_last(0, a), vec![(1, 9)]);
        assert_eq!(life.others_last(1, a), vec![(0, 4)]);
    }

    #[test]
    fn a_use_the_queue_already_waits_for_or_whose_batch_is_done_is_claimed_and_any_other_is_a_need() {
        let life = ImageLife::new();
        let a = img(11);
        go(&life, 0, a, COLOR, Use::Write, 4);
        // Not covered: nothing is claimed, the need names the batch and whether it wrote.
        let need = life.enter(1, a, COLOR, Use::Read, 2, &none).unwrap_err();
        assert_eq!(need, Refuse::Need(vec![Need { slot: 0, value: 4, wrote: true }]));
        let need = match need {
            Refuse::Need(n) => n,
            Refuse::Buried => unreachable!(),
        };
        assert_eq!(life.needs(1, a, &none), need, "the look says the same");
        assert!(life.others_last(0, a).is_empty(), "queue 1 claimed nothing");
        // Covered by a wait already recorded (value 4 or more) or by the done value.
        assert!(life.needs(1, a, &|s, v| s == 0 && v <= 4).is_empty());
        assert!(life.enter(1, a, COLOR, Use::Read, 2, &|s, v| s == 0 && 4 >= v).is_ok());
        // Queue 1's read is now the newest use: queue 0's next use needs it, and it was only a read.
        let need = life.enter(0, a, COLOR, Use::Read, 5, &none).unwrap_err();
        assert_eq!(need, Refuse::Need(vec![Need { slot: 1, value: 2, wrote: false }]));
    }

    /// (c) Two threads enter one image at once: exactly one claims it and the other is told to wait for that one.
    #[test]
    fn two_threads_entering_one_image_exactly_one_waits_for_the_other() {
        for round in 0..300u64 {
            let life = Arc::new(ImageLife::new());
            let a = img(100 + round);
            let gate = Arc::new(std::sync::Barrier::new(2));
            let spawn = |slot: usize| {
                let (l, g) = (life.clone(), gate.clone());
                std::thread::spawn(move || {
                    g.wait();
                    l.enter(slot, a, COLOR, Use::Write, 10 + slot as u64, &none)
                })
            };
            let (t0, t1) = (spawn(0), spawn(1));
            let (r0, r1) = (t0.join().unwrap(), t1.join().unwrap());
            match (r0, r1) {
                (Ok(_), Err(need)) => assert_eq!(need, Refuse::Need(vec![Need { slot: 0, value: 10, wrote: true }])),
                (Err(need), Ok(_)) => assert_eq!(need, Refuse::Need(vec![Need { slot: 1, value: 11, wrote: true }])),
                other => panic!("round {round}: exactly one waits: {other:?}"),
            }
        }
    }

    #[test]
    fn a_retired_image_names_every_queues_last_use_and_is_new_again() {
        let life = ImageLife::new();
        let a = img(6);
        go(&life, 0, a, COLOR, Use::Write, 3);
        go(&life, 2, a, COLOR, Use::Read, 8);
        let last = life.retire(a);
        assert_eq!((last[0], last[1], last[2]), (3, 0, 8));
        assert!(!ImageLife::all_passed(&last, &|s| [3, 0, 7][s]), "queue 2 has not reached 8");
        assert!(ImageLife::all_passed(&last, &|s| [3, 0, 8][s]));
        // A new image of the same handle starts from UNDEFINED, and nothing waits for the old one.
        assert!(life.others_last(1, a).is_empty());
        life.close_batch(0, vk::CommandBuffer::from_raw(1));
        life.close_batch(2, vk::CommandBuffer::from_raw(1));
        let s = go(&life, 1, a, COLOR, Use::Write, 1).unwrap();
        assert_eq!(s.old, vk::ImageLayout::UNDEFINED);
    }

    /// A reshape buries the old image: every later use of it, by any queue, is refused by name and counted, the use that was before is
    /// not touched, and destroying the image (`retire`) clears the flag so a new image of the same handle is usable.
    #[test]
    fn a_buried_image_refuses_every_later_use_until_it_is_destroyed() {
        let life = ImageLife::new();
        let a = img(21);
        go(&life, 0, a, COLOR, Use::Write, 4);
        life.bury(a);
        assert_eq!(life.enter(1, a, COLOR, Use::Read, 2, &all).unwrap_err(), Refuse::Buried);
        assert_eq!(life.enter(0, a, COLOR, Use::Write, 5, &all).unwrap_err(), Refuse::Buried, "the queue that made the reshape may not use it either");
        assert_eq!(life.stats().used_after_reshape.load(Ordering::Relaxed), 2);
        // It is freed by the epoch rule: its last use is still what it was.
        let last = life.retire(a);
        assert_eq!(last[0], 4);
        assert!(go(&life, 1, a, COLOR, Use::Write, 1).is_some(), "a new image of the handle is usable");
        // A buried image nothing ever used is also refused (and retired cleanly).
        let b = img(22);
        life.bury(b);
        assert_eq!(life.enter(0, b, COLOR, Use::Read, 1, &all).unwrap_err(), Refuse::Buried);
        life.retire(b);
        assert!(life.enter(0, b, COLOR, Use::Read, 1, &all).is_ok());
    }

    /// (e) The sharing rule: one family in use, or a replay, is `EXCLUSIVE`; more than one family in a live engine is `CONCURRENT` over
    /// exactly those families, each once.
    #[test]
    fn the_sharing_rule_is_a_function_of_the_live_switch_and_the_families_in_use() {
        assert_eq!(sharing_families(true, &[0]), None, "one family");
        assert_eq!(sharing_families(true, &[0, 0]), None, "the same family twice is one");
        assert_eq!(sharing_families(true, &[0, 2]), Some(vec![0, 2]));
        assert_eq!(sharing_families(true, &[2, 0, 2]), Some(vec![2, 0]));
        assert_eq!(sharing_families(true, &[0, 1, 2]), Some(vec![0, 1, 2]));
        assert_eq!(sharing_families(false, &[0]), None);
        assert_eq!(sharing_families(false, &[0, 2]), None, "a replay records into one queue");
        assert_eq!(sharing_families(false, &[0, 1, 2]), None);
        assert_eq!(sharing_families(true, &[]), None);
    }

    struct Table {
        color: Vec<vk::Image>,
        storage: Vec<vk::Image>,
        depth: Vec<vk::Image>,
    }

    impl Reach for Table {
        fn any(&self, images: &[vk::Image]) -> Vec<vk::Image> {
            images.iter().copied().filter(|i| self.color.contains(i)).collect()
        }
        fn storage(&self, images: &[vk::Image]) -> Vec<vk::Image> {
            images.iter().copied().filter(|i| self.storage.contains(i)).collect()
        }
        fn depth(&self, images: &[vk::Image]) -> Vec<vk::Image> {
            images.iter().copied().filter(|i| self.depth.contains(i)).collect()
        }
    }

    /// (d, the images) A command through a descriptor a shader wrote moves the held images the table can reach to the layout the
    /// descriptor names, all in one list, and only those.
    #[test]
    fn the_held_images_a_descriptor_can_reach_are_moved_to_the_layout_it_names_once() {
        let life = ImageLife::new();
        let (target, other, sampled, deep, deep_other) = (img(20), img(21), img(22), img(23), img(24));
        go(&life, 0, target, COLOR, Use::Color, 1);
        go(&life, 0, other, COLOR, Use::Color, 1);
        go(&life, 0, sampled, COLOR, Use::Read, 1);
        go(&life, 0, deep, DEPTH, Use::Depth { write: true }, 1);
        go(&life, 0, deep_other, DEPTH, Use::Depth { write: true }, 1);
        let reach = Table { color: vec![target], storage: vec![sampled], depth: vec![deep] };
        assert!(life.would_move(0, false, &reach));
        assert!(!life.would_move(1, false, &reach), "another queue holds nothing");
        // Without a store through the descriptor: the colour target and the depth image; the sampled one may stay read-only.
        let moves = life.take_moves(0, false, &reach);
        let by = |i: vk::Image| moves.iter().find(|m| m.0 == i).map(|m| (m.2.old, m.2.new));
        assert_eq!(moves.len(), 2);
        assert_eq!(by(target), Some((vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::GENERAL)));
        assert_eq!(by(deep), Some((vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)));
        assert!(moves.iter().all(|m| m.2.after_write));
        assert!(life.take_moves(0, false, &reach).is_empty(), "moved once");
        // A store through the descriptor: the sampled colour image with a storage view goes to GENERAL too.
        let moves = life.take_moves(0, true, &reach);
        assert_eq!(moves.len(), 1);
        assert_eq!((moves[0].0, moves[0].2.old, moves[0].2.new), (sampled, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL));
        // The batch's end returns what is still out of its home: `other` and `deep_other` (the moved ones are home or noted in the new layout).
        let log = Arc::new(Log(Mutex::new(Vec::new())));
        life.attach(0, log.clone());
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(3)), 2, "other and deep_other");
        assert!(!life.would_move(0, true, &reach), "a closed batch holds nothing");
    }

    #[test]
    fn a_write_through_a_descriptor_no_command_named_is_what_another_queues_unbounded_command_waits_for() {
        let life = ImageLife::new();
        go(&life, 0, img(30), COLOR, Use::Write, 7);
        go(&life, 1, img(31), COLOR, Use::Read, 3);
        life.note_unbounded_write(2, 9);
        assert_eq!(life.unbounded_needs(0, &none), vec![Need { slot: 2, value: 9, wrote: true }], "queue 1 only read");
        assert_eq!(life.unbounded_needs(1, &none), vec![Need { slot: 0, value: 7, wrote: true }, Need { slot: 2, value: 9, wrote: true }]);
        assert_eq!(life.unbounded_needs(1, &|s, v| s == 0 && v <= 7), vec![Need { slot: 2, value: 9, wrote: true }]);
        assert!(life.unbounded_needs(1, &all).is_empty());
    }

    /// A command declares its image uses, then takes its command buffer: a wait inside a use may close the batch, and a command buffer
    /// taken before it would be the closed batch's. In every source file of the native frame, no command buffer bound before an `image_use` is
    /// used after it (until the name is bound again).
    #[test]
    fn every_image_use_site_fetches_its_command_buffer_after_its_uses() {
        fn is_fn(line: &str) -> bool {
            let t = line.trim_start();
            let t = t.strip_prefix("pub(crate) ").or_else(|| t.strip_prefix("pub(super) ")).or_else(|| t.strip_prefix("pub ")).unwrap_or(t);
            let t = t.strip_prefix("unsafe ").unwrap_or(t);
            t.starts_with("fn ")
        }
        fn word_in(line: &str, name: &str) -> bool {
            let bytes = line.as_bytes();
            let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
            // (A name after a dot is a method or field of something else: `io.rec.cmd()` is not a use of a binding `cmd`.)
            line.match_indices(name).any(|(i, _)| (i == 0 || (!ident(bytes[i - 1]) && bytes[i - 1] != b'.')) && bytes.get(i + name.len()).is_none_or(|&c| !ident(c)))
        }
        // `let cb = ....cmd();` -> "cb"
        fn binding(line: &str) -> Option<&str> {
            let t = line.trim_start().strip_prefix("let ")?;
            let t = t.strip_prefix("mut ").unwrap_or(t);
            let (name, rest) = t.split_once(" = ")?;
            (rest.contains(".cmd()") && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then_some(name)
        }
        // Every file of the native frame that records image uses, found in the source tree (not a hand list): a use site that moves to
        // another file, or into a new one, stays under the rule. Test files and this file (which holds the pattern in its own text) are not sites.
        fn source_files(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<(String, String)>) {
            let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
            entries.sort();
            for p in entries {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                if p.is_dir() {
                    if name != "tests" && name != "fixtures" {
                        source_files(&p, root, out);
                    }
                } else if name.ends_with(".rs") && name != "tests.rs" && !name.ends_with("_tests.rs") && name != "imagelife.rs" {
                    let rel = p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                    out.push((rel, std::fs::read_to_string(&p).unwrap()));
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("gpu").join("native_frame");
        let mut files = Vec::new();
        source_files(&root, &root, &mut files);
        assert!(files.iter().any(|(f, _)| f == "compute.rs") && files.iter().any(|(f, _)| f == "images/create.rs"), "the scan lists the native frame's source tree");
        let mut sites = 0;
        for (file, src) in files.iter().map(|(f, s)| (f.as_str(), s.as_str())) {
            let lines: Vec<&str> = src.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                if !line.contains("rec.image_use(") || line.trim_start().starts_with("//") {
                    continue;
                }
                sites += 1;
                let start = (0..=i).rev().find(|&j| is_fn(lines[j])).unwrap_or(0);
                let end = (i + 1..lines.len()).find(|&j| is_fn(lines[j])).unwrap_or(lines.len());
                for j in start..i {
                    let Some(name) = binding(lines[j]) else { continue };
                    for m in i + 1..end {
                        if binding(lines[m]) == Some(name) {
                            break;
                        }
                        assert!(!word_in(lines[m], name), "{file}:{}: `{name}` (a command buffer fetched at line {}) is used after the image use at line {}", m + 1, j + 1, i + 1);
                    }
                }
            }
        }
        assert!(sites >= 10, "found {sites} image_use sites");
    }

    // ---- depth sample locations: the live queues' transitions chain them as the replay recorder's do (`set_locations`, `ImgStep::locations`, `Retake`) ----

    use super::super::issue::barrier::step_barriers;
    use vk::ImageLayout as L;

    /// Custom locations as the draw lane tells them (`Recorder::image_locations`), and the same as the book holds them for 4 samples.
    fn custom(seed: u8) -> Option<(bool, [u8; 32])> {
        let mut packed = [0u8; 32];
        packed[0] = seed;
        Some((false, packed))
    }

    fn held(seed: u8) -> Option<Locations> {
        custom(seed).map(|(grid2, packed)| (4, grid2, packed))
    }

    /// Every barrier a step records, as (old, new, locations): what the device calls make of it.
    fn seq(s: Option<ImgStep>) -> Vec<(L, L, Option<Locations>)> {
        s.into_iter().flat_map(step_barriers).map(|(o, n, _, l)| (o, n, l)).collect()
    }

    /// Records the steps a batch's end returns home with.
    struct Cap(Mutex<Vec<(vk::Image, ImgStep)>>);

    impl CmdOps for Cap {
        fn barrier_all(&self, _cb: vk::CommandBuffer) {}
        fn barrier_cp(&self, _cb: vk::CommandBuffer) {}
        fn image_barrier(&self, _cb: vk::CommandBuffer, i: vk::Image, _a: vk::ImageAspectFlags, s: ImgStep) {
            self.0.lock().push((i, s));
        }
        fn update_buffer(&self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _d: &[u8]) {}
        fn copy_buffer(&self, _cb: vk::CommandBuffer, _s: vk::Buffer, _d: vk::Buffer, _so: u64, _do: u64, _n: u64) {}
        fn fill_buffer(&self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _s: u64, _v: u32) {}
    }

    const ATTACH: L = L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    const READ: L = L::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const DW: Use = Use::Depth { write: true };

    /// Custom after standard, and standard after custom, on an image a command has used (Vulkan, VK_EXT_sample_locations: a transition says the locations
    /// the image was last rendered with; a change takes it again from UNDEFINED, once): the retake comes at the next use, the same locations again change
    /// nothing, and the transitions after the standard ones name none.
    #[test]
    fn a_change_of_depth_sample_locations_retakes_the_image_once_at_its_next_use_in_both_orders() {
        let life = ImageLife::new();
        let d = img(40);
        assert_eq!(seq(go(&life, 0, d, DEPTH, DW, 1)), [(L::UNDEFINED, ATTACH, None)], "first use: no locations anywhere");
        // Standard locations of a multisampled draw, nothing held: the same.
        life.set_locations(d, 4, None);
        assert_eq!(seq(go(&life, 0, d, DEPTH, DW, 1)), Vec::new());
        // Custom after standard: the image is taken again in the layout it is in, with them (the use itself needs no barrier).
        life.set_locations(d, 4, custom(0x13));
        let s = go(&life, 0, d, DEPTH, DW, 1).expect("the retake");
        assert_eq!(s.retake, Some(Retake { locations: held(0x13), then_step: false }));
        assert_eq!(seq(Some(s)), [(L::UNDEFINED, ATTACH, held(0x13))]);
        assert_eq!(seq(go(&life, 0, d, DEPTH, DW, 1)), Vec::new(), "once");
        // The same locations again: nothing.
        life.set_locations(d, 4, custom(0x13));
        assert_eq!(seq(go(&life, 0, d, DEPTH, DW, 1)), Vec::new());
        // Every later transition of the image chains them: a read.
        assert_eq!(seq(go(&life, 0, d, DEPTH, Use::Read, 1)), [(ATTACH, READ, held(0x13))]);
        // Standard after custom: retaken without a structure, and the transitions after it name none.
        life.set_locations(d, 4, None);
        assert_eq!(seq(go(&life, 0, d, DEPTH, Use::Read, 1)), [(L::UNDEFINED, READ, None)]);
        assert_eq!(seq(go(&life, 0, d, DEPTH, DW, 1)), [(READ, ATTACH, None)]);
        // Other custom locations replace the earlier ones, with the use's own transition after the retake.
        life.set_locations(d, 4, custom(0x13));
        assert_eq!(seq(go(&life, 0, d, DEPTH, Use::Read, 1)), [(L::UNDEFINED, ATTACH, held(0x13)), (ATTACH, READ, held(0x13))]);
        life.set_locations(d, 4, custom(0x24));
        let s = go(&life, 0, d, DEPTH, DW, 1).unwrap();
        assert_eq!(s.retake.map(|r| r.then_step), Some(true));
        assert_eq!(seq(Some(s)), [(L::UNDEFINED, READ, held(0x24)), (READ, ATTACH, held(0x24))]);
        // The same words under another sample count are other locations.
        life.set_locations(d, 8, custom(0x24));
        assert_eq!(seq(go(&life, 0, d, DEPTH, DW, 1)), [(L::UNDEFINED, ATTACH, Some((8, false, held(0x24).unwrap().2)))]);
    }

    /// The batch's end and the move before a command through a descriptor a shader wrote are transitions of the image too: they chain what it was last
    /// rendered under, and after standard locations nothing.
    #[test]
    fn the_home_return_and_the_descriptor_move_chain_the_depth_images_locations() {
        let life = ImageLife::new();
        let (d, e) = (img(41), img(42));
        let cap = Arc::new(Cap(Mutex::new(Vec::new())));
        life.attach(0, cap.clone());
        go(&life, 0, d, DEPTH, DW, 1);
        go(&life, 0, e, DEPTH, DW, 1);
        life.set_locations(d, 4, custom(0x31));
        go(&life, 0, d, DEPTH, DW, 1);
        let reach = Table { color: vec![], storage: vec![], depth: vec![d] };
        let moves = life.take_moves(0, false, &reach);
        assert_eq!(moves.len(), 1);
        assert_eq!(seq(moves.first().map(|m| m.2)), [(ATTACH, READ, held(0x31))], "the move");
        // Home return: d is home already (the move), e is not and was never rendered under custom ones.
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(1)), 1);
        assert_eq!(cap.0.lock().iter().map(|(i, s)| (*i, s.locations)).collect::<Vec<_>>(), [(e, None)], "an image of standard locations: as it was");
        // A batch that leaves the custom image out of home returns it with the locations; one that left it after standard ones, without.
        cap.0.lock().clear();
        go(&life, 0, d, DEPTH, DW, 2);
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(2)), 1);
        assert_eq!(cap.0.lock().iter().map(|(i, s)| (*i, s.locations)).collect::<Vec<_>>(), [(d, held(0x31))]);
        cap.0.lock().clear();
        life.set_locations(d, 4, None);
        go(&life, 0, d, DEPTH, DW, 3);
        assert_eq!(life.close_batch(0, vk::CommandBuffer::from_raw(3)), 1);
        assert_eq!(cap.0.lock().iter().map(|(i, s)| (*i, s.locations)).collect::<Vec<_>>(), [(d, None)]);
    }

    /// An image no queue has used has no layout to take again: its first transition carries the locations, and nothing is retaken. A colour image, a
    /// one-sample image (never asked) and an image of standard locations only are what they were.
    #[test]
    fn a_new_depth_image_carries_the_locations_in_its_first_transition_and_other_images_are_unchanged() {
        let life = ImageLife::new();
        let (d, c, plain) = (img(43), img(44), img(45));
        life.set_locations(d, 4, custom(0x55));
        let s = go(&life, 0, d, DEPTH, DW, 1).unwrap();
        assert_eq!((s.retake, seq(Some(s))), (None, vec![(L::UNDEFINED, ATTACH, held(0x55))]));
        // The colour aspect of a handle the book holds chains nothing (the structure is for a depth aspect).
        let s = go(&life, 0, d, COLOR, Use::Read, 1);
        assert!(s.is_none_or(|s| s.locations.is_none()));
        // Colour and a depth image never asked: the steps of the replay's `image_step`, nothing more.
        let s = go(&life, 0, c, COLOR, Use::Color, 1).unwrap();
        assert_eq!(s, ImgStep { old: L::UNDEFINED, new: L::COLOR_ATTACHMENT_OPTIMAL, after_write: false, locations: None, retake: None });
        for _ in 0..2 {
            life.set_locations(plain, 4, None); // standard locations of a multisampled draw: the book holds nothing for it
        }
        let s = go(&life, 0, plain, DEPTH, DW, 1).unwrap();
        assert_eq!(s, ImgStep { old: L::UNDEFINED, new: ATTACH, after_write: false, locations: None, retake: None });
        assert_eq!(go(&life, 0, plain, DEPTH, DW, 1), None);
        assert!(!life.st.lock().locs.is_empty() && life.st.lock().retake.is_empty());
    }

    /// An image handle made again is a new image: the book forgets the locations and a pending retake with it (`retire`).
    #[test]
    fn a_retired_images_locations_are_forgotten_with_it() {
        let life = ImageLife::new();
        let d = img(46);
        go(&life, 0, d, DEPTH, DW, 1);
        life.set_locations(d, 4, custom(0x66));
        assert!(!life.st.lock().retake.is_empty());
        life.retire(d);
        {
            let st = life.st.lock();
            assert!(st.locs.is_empty() && st.retake.is_empty());
        }
        assert_eq!(seq(go(&life, 1, d, DEPTH, DW, 1)), [(L::UNDEFINED, ATTACH, None)]);
    }
}
