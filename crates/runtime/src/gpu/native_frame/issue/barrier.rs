//! Lane A: the recorder (the seam's [`Recorder`]): one command buffer on the device's queue, the frame's work in walk
//! order, with the barriers between a writer and a later reader (or writer) of the same range or image.
//!
//! Simple and correct first (M1-PLAN section 1, step 3): a hazard on any buffer range puts one global memory barrier
//! (all commands to all commands) and forgets every range recorded before it, so the cost is one barrier per hazard,
//! never one per use. An image keeps its layout and its last use: a change of layout, a read after a write, or a write
//! after a use puts an image barrier. Nothing is recorded in a way the later work could see differently from the
//! walk's order: the walk's order is the order on the card.

use super::arena::{RangeSet, Written};
use super::seam::{BufRef, Recorder, Use};
use crate::gpu::native_frame::msaa;
use crate::gpu::native_frame::ring::Ring;
use crate::gpu::vk::ctx;
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::Arc;

/// The named stop of a device the driver lost (the live path's `submit::name::STOP_DEVICE_LOST`): a loop that never ends
/// is one, and a default build does not cap loops.
const DEVICE_LOST: &str = super::super::submit::name::STOP_DEVICE_LOST;

// ---------------------------------------------------------------------------------------------
// Hazards (pure)
// ---------------------------------------------------------------------------------------------

/// A buffer range: (buffer handle, start, end).
type Span = (u64, u64, u64);

fn meet(a: &Span, b: &Span) -> bool {
    a.0 == b.0 && a.1 < b.2 && b.1 < a.2
}

/// Whether a use writes what it touches.
pub fn writes(u: Use) -> bool {
    matches!(u, Use::Write | Use::Color | Use::Depth { write: true } | Use::DepthSplit { .. } | Use::TransferDst)
}

/// The buffer ranges used since the last barrier.
#[derive(Default, Debug)]
pub struct Hazards {
    wrote: Vec<Span>,
    read: Vec<Span>,
    /// An image was written (attachment, storage or transfer use) since the last global memory barrier: a command that reads an
    /// image by a descriptor a shader wrote (no use of it is declared) waits for it.
    image_wrote: bool,
    /// Barriers asked for so far.
    pub barriers: u64,
}

impl Hazards {
    /// Whether noting this use would need a barrier before it (the pure part of [`Hazards::note`]: nothing changes).
    /// Notes the use of an image: a write is owed to a later read by a descriptor no command declared.
    pub fn note_image(&mut self, u: Use) {
        if writes(u) {
            self.image_wrote = true;
        }
    }

    /// Whether a global memory barrier is owed before a command that reads images no use declares.
    pub fn image_sync_owed(&self) -> bool {
        self.image_wrote
    }

    pub fn would(&self, buffer: u64, start: u64, end: u64, u: Use) -> bool {
        let s = (buffer, start, end);
        self.wrote.iter().any(|x| meet(x, &s)) || (writes(u) && self.read.iter().any(|x| meet(x, &s)))
    }

    /// Notes a use; true when a barrier must come before it (an earlier write meets this use, or an earlier read meets
    /// this write). The barrier clears everything noted before it.
    pub fn note(&mut self, buffer: u64, start: u64, end: u64, u: Use) -> bool {
        let s = (buffer, start, end);
        let w = writes(u);
        let hazard = self.would(buffer, start, end, u);
        if hazard {
            self.wrote.clear();
            self.read.clear();
            self.image_wrote = false;
            self.barriers += 1;
        }
        let list = if w { &mut self.wrote } else { &mut self.read };
        // (A repeated use of the same range is kept once.)
        if !list.contains(&s) {
            list.push(s);
        }
        hazard
    }

    /// A barrier recorded for another reason (a new command buffer after a submit): nothing before it counts.
    pub fn reset(&mut self) {
        self.wrote.clear();
        self.read.clear();
        self.image_wrote = false;
    }
}

/// What a recorder owes after commands that touch memory no range names (a descriptor or an argument a shader wrote, resolved on
/// the device), and the count of the writes it was asked to order. The replay recorder ([`VkRecorder`]) and the live recorder
/// both keep exactly this state and answer from it, so the two judge a later use the same way.
///
/// Vulkan synchronization2 ("Memory Dependencies"): a write is visible to a later access, and a read is ordered before a later
/// write, only through a dependency between them. A command that touched memory by an address no range names declares nothing a
/// per-range hazard table could meet, so the recorder owes one global memory barrier (all commands to all commands) instead:
/// * after a write (`write_unbounded`): before the next buffer or image use of any kind (a later read or write may meet the bytes);
/// * after a read (`read_unbounded`): before the next use that writes (a later write must not overtake the read).
///
/// The epoch counts the writes to buffers (`Recorder::write_epoch`): a descriptor resolve batched across commands is valid only while
/// it holds still, so every write that could change a word a resolve read moves it (a shader or transfer write the recorder was
/// asked to order, a CP write, a write through an address no range names).
/// Cost: one counter add per buffer write, two flag reads per buffer or image use; nothing is recorded unless a flag is set.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unbounded {
    /// A command read memory no range names: the next write (a buffer's or an image's) waits for it.
    read: bool,
    /// A command recorded since the last barrier may have written any byte of the arena.
    write: bool,
    /// The writes to buffers this recorder was asked to order.
    epoch: u64,
}

impl Unbounded {
    /// The writes counted so far (`Recorder::write_epoch`).
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// A buffer use `u` was declared: a writing use moves the epoch.
    pub fn count_use(&mut self, u: Use) {
        if writes(u) {
            self.epoch += 1;
        }
    }

    /// `Recorder::read_unbounded`.
    pub fn read_unbounded(&mut self) {
        self.read = true;
    }

    /// `Recorder::write_unbounded`: every write of the arena counts as one (the resolves of descriptor words batched across commands
    /// stop at it), and the next use starts with a global barrier.
    pub fn write_unbounded(&mut self) {
        self.epoch += 1;
        self.write = true;
    }

    /// Whether a global barrier is owed before the next use (of anything) for a write through an address no range names. Taking it
    /// settles the debt: the caller records the barrier.
    pub fn take_write(&mut self) -> bool {
        std::mem::take(&mut self.write)
    }

    /// Whether a global barrier is owed before this use `u` for a read through an address no range names (only a writing use
    /// waits for it). Taking it settles the debt: the caller records the barrier.
    pub fn take_read_for(&mut self, u: Use) -> bool {
        writes(u) && std::mem::take(&mut self.read)
    }

    /// The write debt is asked, not taken (a command through a descriptor a shader wrote asks whether it would have to sync).
    pub fn write_owed(&self) -> bool {
        self.write
    }

    /// Whether a use `u` would start with a global barrier (the pure part of `take_write` and `take_read_for`).
    pub fn would(&self, u: Use) -> bool {
        self.write || (self.read && writes(u))
    }

    /// A global barrier was recorded that covers both debts (a new command buffer begins with one): the epoch is not touched.
    pub fn settle(&mut self) {
        self.read = false;
        self.write = false;
    }

    /// A new frame of a session: nothing is open, the write debt is forgotten (the last frame was submitted and waited for).
    pub fn clear_write(&mut self) {
        self.write = false;
    }
}

/// The recorder put `image` in `layout`: told to the bindless key table (`layout_ok`), by the replay recorder and the live one alike.
pub(crate) fn note_layout(image: vk::Image, layout: vk::ImageLayout) {
    #[cfg(test)]
    tests_seen::push(image, layout);
    super::super::bindless::note_layout(image, layout);
}

/// Test only: every layout a recorder told the key table, in order (keyed by image handle, so tests that use handles of their own
/// do not meet each other's).
#[cfg(test)]
pub(crate) mod tests_seen {
    use ash::vk;
    use ash::vk::Handle;
    use std::sync::Mutex;

    static SEEN: Mutex<Vec<(u64, vk::ImageLayout)>> = Mutex::new(Vec::new());

    pub(crate) fn push(image: vk::Image, layout: vk::ImageLayout) {
        SEEN.lock().unwrap().push((image.as_raw(), layout));
    }

    /// The layouts told for `image`, in the order told.
    pub(crate) fn of(image: vk::Image) -> Vec<vk::ImageLayout> {
        SEEN.lock().unwrap().iter().filter(|s| s.0 == image.as_raw()).map(|s| s.1).collect()
    }
}

/// One image's state: its layout and what last used it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImgState {
    pub layout: vk::ImageLayout,
    pub last: Option<Use>,
}

/// The layout a use of an image with these aspects needs. A shader read of a depth or stencil image is in
/// DEPTH_STENCIL_READ_ONLY_OPTIMAL: the layout a read-only depth attachment is in, so a draw that reads a plane of its
/// own depth target and a dispatch that reads it need no change between them.
pub fn layout_of(u: Use, aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
    match u {
        Use::Read if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        Use::Read => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        Use::Write | Use::Indirect => vk::ImageLayout::GENERAL,
        Use::Color => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        Use::Depth { write: true } => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        Use::Depth { write: false } => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        // Vulkan, "Depth/Stencil and Input Attachments": one aspect read through a descriptor while the other is written.
        Use::DepthSplit { depth_writes: false } => vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
        Use::DepthSplit { depth_writes: true } => vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
        Use::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        Use::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
    }
}

/// What a use of an image needs before it: the layout change (old, new) and whether memory must be made visible.
/// None: nothing (the same layout, a read after a read, or the first use of a new image in its layout needs only the
/// transition from UNDEFINED, which is a change of layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImgStep {
    pub old: vk::ImageLayout,
    pub new: vk::ImageLayout,
    /// An earlier write must be visible to this use.
    pub after_write: bool,
    /// The sample locations the depth image was last rendered under (`DepthLocations::of`): chained to this transition's barrier. None: the standard
    /// locations, a one-sample or colour image, an image never rendered under custom ones (nothing is chained: the barrier is what it was).
    pub locations: Option<Held>,
    /// The image was just rendered under other locations than before (`Retake`): the barrier that takes it again comes first.
    pub retake: Option<Retake>,
}

/// A change of an image's sample locations (`DepthLocations::set` said `Seen::Now`): the image is taken again from UNDEFINED in the layout it is in, with
/// the new locations (none for the standard ones), before its use (Vulkan, VK_EXT_sample_locations: the contents were made under the old ones; a game that
/// changes locations clears the depth first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Retake {
    pub locations: Option<Held>,
    /// The use has a barrier of its own after this one (the step's `old` to `new`); false: the use needs only this one and the step is no change.
    pub then_step: bool,
}

/// The step an image takes for use `u`, and its state after it.
pub fn image_step(state: Option<ImgState>, u: Use, aspect: vk::ImageAspectFlags) -> (Option<ImgStep>, ImgState) {
    let new = layout_of(u, aspect);
    let st = state.unwrap_or(ImgState { layout: vk::ImageLayout::UNDEFINED, last: None });
    let after = ImgState { layout: new, last: Some(u) };
    let after_write = st.last.is_some_and(writes);
    // A target used as a target again (the next draw's pass): the rendering order is the walk's, no barrier in between.
    let same_target = st.layout == new
        && match (st.last, u) {
            (Some(Use::Color), Use::Color) | (Some(Use::Depth { write: true }), Use::Depth { write: true }) => true,
            (Some(Use::DepthSplit { depth_writes: a }), Use::DepthSplit { depth_writes: b }) => a == b,
            _ => false,
        };
    let hazard = st.last.is_some() && (after_write || writes(u));
    let step = if st.layout != new || (hazard && !same_target) { Some(ImgStep { old: st.layout, new, after_write, locations: None, retake: None }) } else { None };
    (step, after)
}

// ---------------------------------------------------------------------------------------------
// The recorder on the device
// ---------------------------------------------------------------------------------------------

/// The images the recorder holds in a layout a descriptor a shader wrote may not name, by what they would need.
///
/// A descriptor of the bindless table names a layout (`bindless::Table`): a sampled color view `SHADER_READ_ONLY_OPTIMAL` or `GENERAL`,
/// a storage view `GENERAL`, a depth read view `DEPTH_STENCIL_READ_ONLY_OPTIMAL`. A command that reaches an image through a
/// descriptor a shader wrote declares no use of it, so the image must already be in a layout such a descriptor names.
#[derive(Default)]
pub(crate) struct Watched {
    /// Color images in an attachment or copy layout: no descriptor names it; `GENERAL` is the layout every kind names.
    attach: HashMap<vk::Image, vk::ImageAspectFlags>,
    /// Color images in `SHADER_READ_ONLY_OPTIMAL`: a storage descriptor does not name it.
    read_only: HashMap<vk::Image, vk::ImageAspectFlags>,
    /// Depth or stencil images in any layout but `DEPTH_STENCIL_READ_ONLY_OPTIMAL`.
    depth: HashMap<vk::Image, vk::ImageAspectFlags>,
}

/// Which watch set an image in `layout` belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Watch {
    None,
    Attach,
    ReadOnly,
    Depth,
}

/// The watch set of an image of `aspect` resting in `layout`.
pub(crate) fn watch_of(aspect: vk::ImageAspectFlags, layout: vk::ImageLayout) -> Watch {
    if aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        return if layout == vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL { Watch::None } else { Watch::Depth };
    }
    match layout {
        vk::ImageLayout::GENERAL => Watch::None,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => Watch::ReadOnly,
        _ => Watch::Attach,
    }
}

impl Watched {
    /// The image is now in `layout`.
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

    /// The images to move before a command that reaches images through descriptors a shader wrote, with their aspect and the layout
    /// to move them to (see [`VkRecorder::sync_unbounded_images`]). Empty when nothing the table can reach is out of its layout.
    fn moves(&self, storage: bool) -> Vec<(vk::Image, vk::ImageAspectFlags, vk::ImageLayout)> {
        use super::super::bindless::{reachable_among, reachable_depth_among, reachable_storage_among};
        let mut out = Vec::new();
        if !self.attach.is_empty() {
            out.extend(reachable_among(self.attach.keys().copied()).into_iter().map(|i| (i, self.attach[&i], vk::ImageLayout::GENERAL)));
        }
        if storage && !self.read_only.is_empty() {
            out.extend(reachable_storage_among(self.read_only.keys().copied()).into_iter().map(|i| (i, self.read_only[&i], vk::ImageLayout::GENERAL)));
        }
        if !self.depth.is_empty() {
            out.extend(reachable_depth_among(self.depth.keys().copied()).into_iter().map(|i| (i, self.depth[&i], vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)));
        }
        out
    }

    fn take_moves(&mut self, storage: bool) -> Vec<(vk::Image, vk::ImageAspectFlags, vk::ImageLayout)> {
        let moves = self.moves(storage);
        for &(image, aspect, layout) in &moves {
            self.note(image, aspect, layout);
        }
        moves
    }
}

/// The sample locations a depth image was last rendered under: (samples per pixel, 2x2 grid, the hardware's words), as `msaa::locations_to_set` gives them.
pub type Held = (u32, bool, [u8; 32]);

/// What a depth image's layout transitions say about its sample locations (Vulkan, VK_EXT_sample_locations, `VkSampleLocationsInfoEXT`: the structure can
/// "specify the set of sample locations an image subresource has been last rendered with" in a layout transition of a depth image made with
/// `SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT`). The locations each such image was last rendered under, until it is rendered under the standard ones
/// (which a transition names by chaining nothing). Pure bookkeeping; one hash lookup of an image per depth barrier, and nothing is stored for a
/// one-sample image or one only ever rendered under the standard locations, so their barriers are what they were.
#[derive(Default)]
pub struct DepthLocations {
    held: HashMap<vk::Image, Held>,
}

/// What a draw's locations did to the image's book.
#[derive(Debug, PartialEq, Eq)]
pub enum Seen {
    /// The image was last rendered under these already (or under the standard ones, as it still is).
    Same,
    /// The image is now rendered under these (`Some`) or under the standard locations (`None`) and was not: its contents were made under others.
    Now(Option<Held>),
}

impl DepthLocations {
    /// The draw renders `image` under `now` (None: the standard locations, which the structure never names).
    pub fn set(&mut self, image: vk::Image, now: Option<Held>) -> Seen {
        match now {
            Some(new) if self.held.get(&image) == Some(&new) => Seen::Same,
            Some(new) => {
                self.held.insert(image, new);
                Seen::Now(Some(new))
            }
            None if self.held.remove(&image).is_some() => Seen::Now(None),
            None => Seen::Same,
        }
    }

    /// The image is gone (destroyed, or its handle made again for another image): nothing is held for it.
    pub fn forget(&mut self, image: vk::Image) {
        self.held.remove(&image);
    }

    /// No image is held under custom locations (every frame of one-sample images or standard locations): `of` finds nothing without a lookup.
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// The locations a layout transition of the `aspect` of `image` carries: only a depth aspect, only an image rendered under custom locations.
    pub fn of(&self, image: vk::Image, aspect: vk::ImageAspectFlags) -> Option<Held> {
        if self.held.is_empty() || !aspect.contains(vk::ImageAspectFlags::DEPTH) {
            return None;
        }
        self.held.get(&image).copied()
    }
}

/// The words of a `VkSampleLocationsInfoEXT` of `Held`, kept alive beside the barrier that chains it.
pub struct LocChain {
    locs: [vk::SampleLocationEXT; 32],
    count: usize,
    samples: u32,
    grid: u32,
}

impl LocChain {
    pub fn new((samples, grid2, packed): Held) -> Self {
        let (locs, count) = msaa::vulkan_locations(samples, grid2, &packed);
        LocChain { locs, count, samples, grid: if grid2 { 2 } else { 1 } }
    }

    pub fn info(&self) -> vk::SampleLocationsInfoEXT<'_> {
        vk::SampleLocationsInfoEXT::default()
            .sample_locations_per_pixel(vk::SampleCountFlags::from_raw(self.samples))
            .sample_location_grid_size(vk::Extent2D { width: self.grid, height: self.grid })
            .sample_locations(&self.locs[..self.count])
    }
}

/// One image memory barrier for the whole of `image`'s `aspect`, with the sample locations it was last rendered under chained when it has any
/// (`VkSampleLocationsInfoEXT`, VK_EXT_sample_locations). The one place a depth image's transition is recorded: the replay recorder's uses and retakes
/// and the live queues' steps (`record_step`) all come here. `after_write`: an earlier write must be visible (source access MEMORY_WRITE).
/// Cost: one barrier call; the chained structure is built on the stack only when `locations` is Some.
pub fn record_image_barrier(cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, old: vk::ImageLayout, new: vk::ImageLayout, after_write: bool, locations: Option<Held>) {
    let src_access = if after_write { vk::AccessFlags2::MEMORY_WRITE } else { vk::AccessFlags2::empty() };
    let chain = locations.map(LocChain::new);
    let mut info = chain.as_ref().map(LocChain::info);
    let mut b = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS });
    if let Some(info) = info.as_mut() {
        b = b.push_next(info);
    }
    let ib = [b];
    unsafe { ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&ib)) };
}

/// The barriers a step records, in order, as (old, new, after_write, locations): the retake first when the image was just rendered under other locations
/// (UNDEFINED to the layout it is in, with the new ones), then the step's own transition unless the retake stands for it. The same sequence the replay
/// recorder records for `Recorder::image_locations` followed by `Recorder::image_use`.
pub fn step_barriers(s: ImgStep) -> impl Iterator<Item = (vk::ImageLayout, vk::ImageLayout, bool, Option<Held>)> {
    let retake = s.retake.map(|r| (vk::ImageLayout::UNDEFINED, s.old, true, r.locations));
    let own = if s.retake.is_none_or(|r| r.then_step) { Some((s.old, s.new, s.after_write, s.locations)) } else { None };
    retake.into_iter().chain(own)
}

/// Records a step of `image` (see `step_barriers`): one barrier call each.
pub fn record_step(cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, s: ImgStep) {
    for (old, new, after_write, locations) in step_barriers(s) {
        record_image_barrier(cb, image, aspect, old, new, after_write, locations);
    }
}

pub struct VkRecorder {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    open: bool,
    /// A command buffer was submitted before this one: its first command is a barrier.
    submitted: bool,
    hazards: Hazards,
    images: HashMap<vk::Image, ImgState>,
    /// The sample locations (count, grid 2x2, words) each depth image was last rendered under (`Recorder::image_locations`): its layout transitions carry them.
    locs: DepthLocations,
    /// The images now in a layout the descriptor a shader wrote may not name (`Watched`): the ones the bindless table can reach are
    /// moved to the layout their descriptor names before a command that reads or writes through a descriptor a shader wrote.
    watched: Watched,
    /// (buffer, guest base, length) of each arena run.
    runs: Vec<(vk::Buffer, u64, u64)>,
    written: Arc<Written>,
    /// Every guest range the recorded work wrote (shader and draw writes, CP writes, fills, copy destinations) since
    /// the last [`VkRecorder::take_dirty`]: the device bytes there are no longer the save's.
    dirty: RangeSet,
    staging: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
    /// Submits made (a read back, the final copy).
    pub submits: u64,
    /// The GPU refusal ring (`ring.rs`): reset in the frame's first command buffer, read after the final fence.
    ring: Ring,
    /// The ring has not been reset for the frame being recorded.
    ring_reset: bool,
    /// What the recorder owes after a read or a write through an address no range names, and the write epoch (`Unbounded`).
    unb: Unbounded,
    /// `dirty` already holds every run of the arena (`write_unbounded` made it so once).
    all_dirty: bool,
    /// `written` already holds the whole arena (this frame's).
    all_written: bool,
    /// Replay test tool (`--compare-gimg`), None otherwise: the frame-start snapshots (see [`Snaps`]).
    snaps: Option<Snaps>,
    /// Replay test tool (`--gpu-time`), None otherwise: the timestamps of each submission (`gputime.rs`). None: no query pool exists and nothing is recorded.
    gpu: Option<super::gputime::Stamps>,
}

/// Replay test tool (`--compare-gimg`): what each saved image's native image held when it was made, to tell the texels the frame
/// changed from the frame-start state no command touched (`gimgcmp.rs`). One device-local buffer per image made this frame whose
/// guest base the save holds, filled by one `vkCmdCopyImageToBuffer` recorded right after the image's first contents (the clear or
/// upload of `NativeImages::create`) and before any command that writes it. Cost: one image-to-buffer copy per saved image made
/// (device memory the size of the image's texels, freed after the comparison), none per draw or dispatch; nothing without
/// `--compare-gimg`.
struct Snaps {
    bases: std::collections::BTreeSet<u64>,
    map: HashMap<vk::Image, (vk::Buffer, vk::DeviceMemory, u64)>,
    total: u64,
}

/// The most device memory the snapshots may hold (the rest of the saved images are compared without a frame-start split and say so).
const SNAP_BUDGET: u64 = 6 << 30;

// SAFETY: the mapped pointer is the recorder's own staging memory; the walk is the only user.
unsafe impl Send for VkRecorder {}

impl VkRecorder {
    pub fn new(runs: Vec<(vk::Buffer, u64, u64)>, written: Arc<Written>) -> Result<VkRecorder, String> {
        let c = ctx();
        unsafe {
            let pool = c
                .device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(|e| format!("recorder command pool: {e}"))?;
            let cmd = match c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) {
                Ok(v) => v[0],
                Err(e) => {
                    c.device.destroy_command_pool(pool, None);
                    return Err(format!("recorder command buffer: {e}"));
                }
            };
            let fence = match c.device.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(f) => f,
                Err(e) => {
                    c.device.destroy_command_pool(pool, None);
                    return Err(format!("recorder fence: {e}"));
                }
            };
            let ring = match Ring::create() {
                Ok(r) => r,
                Err(e) => {
                    c.device.destroy_fence(fence, None);
                    c.device.destroy_command_pool(pool, None);
                    return Err(format!("recorder ring: {e}"));
                }
            };
            Ok(VkRecorder { pool, cmd, fence, open: false, submitted: false, hazards: Hazards::default(), images: HashMap::new(), locs: DepthLocations::default(), watched: Watched::default(), runs, written, dirty: RangeSet::default(), staging: None, submits: 0, ring, ring_reset: true, unb: Unbounded::default(), all_dirty: false, all_written: false, snaps: None, gpu: None })
        }
    }

    /// Maps another buffer (a frame-space block) to guest memory, so shader writes into it are marked `Written`.
    pub fn add_run(&mut self, buffer: vk::Buffer, base: u64, len: u64) {
        self.runs.push((buffer, base, len));
    }

    /// Starts the next frame of a session: nothing is open (the last frame was submitted and waited for), the hazards
    /// are forgotten, and shader writes are noted in the new frame's `written`. The images keep their layouts: a
    /// recorder made anew would start them UNDEFINED and discard their contents.
    pub fn begin_frame(&mut self, written: Arc<Written>) {
        assert!(!self.open, "a frame starts after the last one was submitted");
        self.hazards.reset();
        self.unb.clear_write();
        self.all_written = false;
        self.written = written;
        self.ring_reset = true;
        // A snapshot belongs to the frame it was taken in.
        self.free_snapshots();
    }

    /// Replay test tool (`--compare-gimg`): the guest bases whose images get a frame-start snapshot when they are made.
    pub fn set_snapshot_bases(&mut self, bases: std::collections::BTreeSet<u64>) {
        self.free_snapshots();
        self.snaps = Some(Snaps { bases, map: HashMap::new(), total: 0 });
    }

    /// Replay test tool (`--compare-gimg`): the frame-start bytes of `image` (tightly packed, level-major then layer, the layout of
    /// `read_image_regions`), or None when no snapshot was taken (not a saved base, made before the frame, over the budget). Called
    /// only after the frame's final submit.
    pub fn read_snapshot(&mut self, image: vk::Image) -> Result<Option<Vec<u8>>, &'static str> {
        let Some((buf, _, bytes)) = self.snaps.as_ref().and_then(|s| s.map.get(&image)).copied() else { return Ok(None) };
        let (sbuf, ptr) = self.staging(bytes)?;
        self.begin();
        let cmd = self.cmd;
        let c = ctx();
        unsafe {
            c.device.cmd_copy_buffer(cmd, buf, sbuf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
        }
        self.to_host();
        self.submit_wait()?;
        let mut out = vec![0u8; bytes as usize];
        unsafe { std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), bytes as usize) };
        Ok(Some(out))
    }

    /// Frees the snapshots (after the comparison, at the next frame, on drop).
    pub fn free_snapshots(&mut self) {
        let Some(s) = self.snaps.as_mut() else { return };
        if s.map.is_empty() {
            return;
        }
        let c = ctx();
        for (_, (b, m, _)) in s.map.drain() {
            unsafe {
                c.device.destroy_buffer(b, None);
                c.device.free_memory(m, None);
            }
        }
        s.total = 0;
    }

    /// The refusal ring: its device address goes to the shaders (`Ctx::ring`), its holes are read after the final fence.
    pub fn ring(&self) -> &Ring {
        &self.ring
    }

    /// The guest ranges written since the last call (and forgets them).
    pub fn take_dirty(&mut self) -> RangeSet {
        self.all_dirty = false;
        std::mem::take(&mut self.dirty)
    }

    fn begin(&mut self) {
        if self.open {
            return;
        }
        let c = ctx();
        unsafe {
            c.device.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("vkBeginCommandBuffer");
        }
        self.open = true;
        if let Some(g) = self.gpu.as_mut() {
            g.on_begin(self.cmd);
        }
        if self.submitted {
            // The earlier submission's writes are visible to this one.
            self.memory_barrier();
            self.hazards.reset();
        }
        if self.ring_reset {
            self.ring_reset = false;
            self.ring.reset(self.cmd);
        }
    }

    /// The first use after a command that may have written any byte: one global barrier (the same as `memory_barrier`), and what
    /// the hazard table held is settled by it.
    fn after_unbounded_write(&mut self) {
        if self.unb.take_write() {
            self.memory_barrier();
            self.hazards.reset();
        }
    }

    fn memory_barrier(&self) {
        let c = ctx();
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe { c.device.cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    /// Replay test tool (`--gpu-time`): from now on each submission is stamped. Before the first command is recorded.
    pub fn enable_gpu_time(&mut self) -> Result<(), String> {
        assert!(!self.open, "the timestamps start with a command buffer");
        self.gpu = Some(super::gputime::Stamps::new(&super::gputime::Stamps::report(), ctx().queue_family)?);
        Ok(())
    }

    /// The frame's `gpu_time` lines (empty without `--gpu-time`), after its final submit; the next frame starts empty.
    pub fn take_gpu_time(&mut self, frame: usize) -> String {
        self.gpu.as_mut().map_or_else(String::new, |g| g.take(frame))
    }

    /// Forgets the stamps of the submissions after the frame's final one (the replay's dumps).
    pub fn discard_gpu_time(&mut self) {
        if let Some(g) = self.gpu.as_mut() {
            g.discard();
        }
    }

    /// Submits everything recorded and waits for it.
    pub fn submit_wait(&mut self) -> Result<(), &'static str> {
        self.begin();
        let c = ctx();
        // The ring's shader writes are visible to the host once this submit's fence is waited for.
        self.ring.to_host(self.cmd);
        if let Some(g) = self.gpu.as_mut() {
            g.on_end(self.cmd);
        }
        unsafe {
            if let Err(e) = c.device.end_command_buffer(self.cmd) {
                crate::error!("native issue: vkEndCommandBuffer: {e}");
                return Err("vk_end_failed");
            }
            self.open = false;
            if let Err(e) = c.device.reset_fences(&[self.fence]) {
                crate::error!("native issue: vkResetFences: {e}");
                return Err("vk_submit_failed");
            }
            if let Err(e) = c.submit(self.cmd, &[], &[], self.fence) {
                crate::error!("native issue: submit: {e}");
                return Err(if e.contains("ERROR_DEVICE_LOST") { DEVICE_LOST } else { "vk_submit_failed" });
            }
            self.submits += 1;
            self.submitted = true;
            if let Err(e) = c.device.wait_for_fences(&[self.fence], true, 120_000_000_000) {
                crate::error!("native issue: the frame's work did not finish in 120 s: {e}");
                // A loop that never ends is the driver's device loss, named as the live path names it.
                return Err(if e == vk::Result::ERROR_DEVICE_LOST { DEVICE_LOST } else { "vk_wait_failed" });
            }
            if let Some(g) = self.gpu.as_mut() {
                g.after_wait();
            }
            if let Err(e) = c.device.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()) {
                crate::error!("native issue: vkResetCommandBuffer: {e}");
                return Err("vk_submit_failed");
            }
        }
        Ok(())
    }

    fn staging(&mut self, bytes: u64) -> Result<(vk::Buffer, *mut u8), &'static str> {
        if let Some((b, _, p, n)) = self.staging {
            if n >= bytes {
                return Ok((b, p));
            }
        }
        self.free_staging();
        let n = bytes.next_power_of_two().max(1 << 16);
        match ctx().host_buffer(n, vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC) {
            Ok((b, m, p)) => {
                self.staging = Some((b, m, p, n));
                Ok((b, p))
            }
            Err(e) => {
                crate::error!("native issue: staging buffer of {n} bytes: {e}");
                Err("vk_alloc_failed")
            }
        }
    }

    fn free_staging(&mut self) {
        // (The snapshots are freed by `free_snapshots`, which the drop calls first.)
        if let Some((b, m, _, _)) = self.staging.take() {
            let c = ctx();
            unsafe {
                c.device.destroy_buffer(b, None);
                c.device.free_memory(m, None);
            }
        }
    }

    /// Copies an image's `aspect` (mip 0, layer 0) of the given size to the CPU: `bytes` bytes, row after row. The
    /// image is moved to the transfer-source layout and everything recorded so far is submitted.
    pub fn read_image(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, extent: vk::Extent3D, bytes: u64) -> Result<Vec<u8>, &'static str> {
        self.image_use(image, aspect, Use::TransferSrc);
        let (buf, ptr) = self.staging(bytes)?;
        let cmd = self.cmd();
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(extent);
        let c = ctx();
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
        }
        self.to_host();
        self.submit_wait()?;
        let mut out = vec![0u8; bytes as usize];
        unsafe { std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), bytes as usize) };
        Ok(out)
    }

    /// Replay test tool (`--dump-image`): copies one mip level and one array layer of an image to the CPU, `bytes` bytes,
    /// row after row. `image_aspect` is every aspect of the image (the recorder keeps one layout per image: it takes the
    /// image barrier), `copy_aspect` the one aspect copied. Called only after the frame's final submit, outside any
    /// rendering instance. A volume's slice 0 is copied (extent depth 1).
    #[allow(clippy::too_many_arguments)]
    pub fn read_image_sub(&mut self, image: vk::Image, image_aspect: vk::ImageAspectFlags, copy_aspect: vk::ImageAspectFlags, level: u32, layer: u32, width: u32, height: u32, bytes: u64) -> Result<Vec<u8>, &'static str> {
        self.image_use(image, image_aspect, Use::TransferSrc);
        let (buf, ptr) = self.staging(bytes)?;
        let cmd = self.cmd();
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy_aspect, mip_level: level, base_array_layer: layer, layer_count: 1 })
            .image_extent(vk::Extent3D { width, height, depth: 1 });
        let c = ctx();
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
        }
        self.to_host();
        self.submit_wait()?;
        let mut out = vec![0u8; bytes as usize];
        unsafe { std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), bytes as usize) };
        Ok(out)
    }

    /// Replay test tool (`--compare-gimg`): copies many subresources of one image in one submit: each region is
    /// (level, layer, width, height, byte offset into the returned bytes) of the one `copy_aspect`; `bytes` is the total.
    /// Called only after the frame's final submit, outside any rendering instance.
    #[allow(clippy::too_many_arguments)]
    pub fn read_image_regions(&mut self, image: vk::Image, image_aspect: vk::ImageAspectFlags, copy_aspect: vk::ImageAspectFlags, regions: &[(u32, u32, u32, u32, u64)], bytes: u64) -> Result<Vec<u8>, &'static str> {
        self.image_use(image, image_aspect, Use::TransferSrc);
        let (buf, ptr) = self.staging(bytes)?;
        let cmd = self.cmd();
        let copies: Vec<vk::BufferImageCopy> = regions
            .iter()
            .map(|&(level, layer, w, h, off)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(off)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy_aspect, mip_level: level, base_array_layer: layer, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })
            })
            .collect();
        let c = ctx();
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &copies);
        }
        self.to_host();
        self.submit_wait()?;
        let mut out = vec![0u8; bytes as usize];
        unsafe { std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), bytes as usize) };
        Ok(out)
    }

    /// Frees the staging buffer (a test tool that read many images does not keep the largest).
    pub fn release_read_staging(&mut self) {
        self.free_staging();
    }

    fn to_host(&mut self) {
        let c = ctx();
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe { c.device.cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    /// Barriers asked for since the start (hazards on buffer ranges).
    pub fn buffer_barriers(&self) -> u64 {
        self.hazards.barriers
    }
}

impl Drop for VkRecorder {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.wait_idle();
        }
        self.free_snapshots();
        self.free_staging();
        unsafe {
            c.device.destroy_fence(self.fence, None);
            c.device.destroy_command_pool(self.pool, None);
        }
    }
}

/// What a use of an arena buffer range writes in guest memory: every write makes the device bytes differ from the
/// save's (`dirty`); a shader or draw write also makes the CPU view stale (`written`). A buffer that is not an arena
/// run notes nothing.
fn note_write(runs: &[(vk::Buffer, u64, u64)], b: &BufRef, u: Use, dirty: &mut RangeSet, written: &Written) {
    if !writes(u) {
        return;
    }
    let Some(&(_, base, len)) = runs.iter().find(|r| r.0 == b.buffer) else { return };
    let Some(end) = b.offset.checked_add(b.len).filter(|e| *e <= len) else { return };
    dirty.add(base + b.offset, base + end);
    if matches!(u, Use::Write) {
        written.add(base + b.offset, base + end);
    }
}

/// The offset and size of a CP op must be dword aligned (vkCmdUpdateBuffer, vkCmdCopyBuffer, vkCmdFillBuffer).
const CP_UNALIGNED: &str = "cp_unaligned";

impl Recorder for VkRecorder {
    fn frame_start_snapshot(&mut self, base: u64, image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags, width: u32, height: u32, levels: u32, layers: u32) {
        if !self.snaps.as_ref().is_some_and(|s| s.bases.contains(&base)) {
            return;
        }
        let Some(tb) = super::super::gimgcmp::texel_bytes(format) else { return };
        let mut regions = Vec::new();
        let mut off = 0u64;
        for l in 0..levels {
            let (lw, lh) = super::super::savefmt::level_extent(width, height, l);
            for y in 0..layers {
                regions.push((l, y, lw, lh, off));
                off += lw as u64 * lh as u64 * tb as u64;
            }
        }
        let total = self.snaps.as_ref().map_or(0, |s| s.total);
        if off == 0 || total + off > SNAP_BUDGET {
            return;
        }
        let c = ctx();
        let (buf, mem) = match c.device_buffer(off, vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC) {
            Ok(b) => b,
            Err(e) => {
                crate::warn!("native issue: frame-start snapshot of {base:#x} ({off} bytes): {e}");
                return;
            }
        };
        let depth = matches!(format, vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT);
        let copy_aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        self.image_use(image, aspect, Use::TransferSrc);
        let cmd = self.cmd();
        let copies: Vec<vk::BufferImageCopy> = regions
            .iter()
            .map(|&(level, layer, w, h, o)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(o)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy_aspect, mip_level: level, base_array_layer: layer, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })
            })
            .collect();
        unsafe { c.device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &copies) };
        if let Some(s) = self.snaps.as_mut() {
            s.total += off;
            if let Some((ob, om, _)) = s.map.insert(image, (buf, mem, off)) {
                unsafe {
                    c.device.destroy_buffer(ob, None);
                    c.device.free_memory(om, None);
                }
            }
        }
    }

    fn cmd(&mut self) -> vk::CommandBuffer {
        self.begin();
        self.cmd
    }

    fn recording(&self) -> u64 {
        self.submits
    }

    fn write_epoch(&self) -> u64 {
        self.unb.epoch()
    }

    fn buffer_use(&mut self, b: BufRef, u: Use) {
        self.begin();
        self.after_unbounded_write();
        self.unb.count_use(u);
        if self.unb.take_read_for(u) {
            // Something recorded earlier read memory by an address a resolver kernel found: this write waits for all of it.
            self.memory_barrier();
            self.hazards.reset();
        }
        let handle = b.buffer.as_raw();
        if self.hazards.note(handle, b.offset, b.offset + b.len, u) {
            self.memory_barrier();
        }
        note_write(&self.runs, &b, u, &mut self.dirty, &self.written);
    }

    fn read_unbounded(&mut self) {
        self.unb.read_unbounded();
    }

    fn write_unbounded(&mut self, follow: bool) {
        self.begin();
        // Every write of the arena counts as one (the resolves of descriptor words batched across commands stop at it).
        self.unb.write_unbounded();
        if let (Some(lo), Some(hi)) = (self.runs.iter().map(|r| r.1).min(), self.runs.iter().map(|r| r.1 + r.2).max()) {
            if !self.all_dirty {
                self.all_dirty = true;
                self.dirty.add(lo, hi);
            }
            // One range for the whole arena: a bulk change in the version clock (every memo of reads is stale, one stamp), the
            // gaps between runs hold no byte a read could see (`arena_gap`).
            if follow && !self.all_written {
                self.all_written = true;
                self.written.add_unbounded(lo, hi);
            }
        }
    }

    fn would_sync_unbounded_images(&self, storage: bool) -> bool {
        self.hazards.image_sync_owed() || !self.watched.moves(storage).is_empty()
    }

    /// Vulkan, "Memory Dependencies": a write is visible to a later read only through a dependency between them. A command that
    /// reads an image by a descriptor a shader wrote declares no use of it, so the per-image barriers of `image_use` never
    /// cover that read; one global barrier (all writes to all reads and writes, the images being in one layout) does, and only
    /// when an image was written since the last one.
    ///
    /// The layout of what such a descriptor reaches: the descriptor says the layout (`bindless::Table::image`), and Vulkan requires
    /// the image to be in it at the access. The images the table can reach are moved here, all in one `vkCmdPipelineBarrier2`
    /// outside any rendering instance, before the command declares its own uses (`Watched::moves`):
    /// * a color image in an attachment or copy layout, to `GENERAL` (a sampled view has a slot in it and in
    ///   `SHADER_READ_ONLY_OPTIMAL`; Vulkan, "Image Layouts": `GENERAL` "supports all types of device access");
    /// * with `storage` (the command stores through such a descriptor), a color image in `SHADER_READ_ONLY_OPTIMAL` that has a
    ///   storage view, to `GENERAL` (Vulkan, "Storage Image": "The image subresources for a storage image must be in the
    ///   VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR or VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM or VK_IMAGE_LAYOUT_GENERAL layout in order to
    ///   access its data in a shader");
    /// * a depth or stencil image that has a depth read slot, in any layout but `DEPTH_STENCIL_READ_ONLY_OPTIMAL`, to it (Vulkan,
    ///   "Image Layouts": that layout allows read only access "in shaders as a sampled image"; the attachment layout allows
    ///   access "as a depth/stencil attachment" only).
    /// Cost: one barrier per such command with images to move (none when nothing is: the sets are empty), and a layout change back
    /// at the image's next use, which the walk records as for any change of use.
    fn sync_unbounded_images(&mut self, storage: bool) {
        let moved = self.watched.take_moves(storage);
        if self.hazards.image_sync_owed() || !moved.is_empty() {
            self.begin();
            self.memory_barrier();
            self.hazards.reset();
        }
        if moved.is_empty() {
            return;
        }
        // A depth image rendered under sample locations says which in its transition here as in `image_use` (`DepthLocations::of`); with none held
        // (every frame without custom locations) the two vectors stay empty and the barriers are what they were.
        let chains: Vec<Option<LocChain>> = if self.locs.held.is_empty() { Vec::new() } else { moved.iter().map(|&(image, aspect, _)| self.locs.of(image, aspect).map(LocChain::new)).collect() };
        let mut infos: Vec<Option<vk::SampleLocationsInfoEXT>> = chains.iter().map(|c| c.as_ref().map(LocChain::info)).collect();
        let mut slots = infos.iter_mut();
        let mut ib: Vec<vk::ImageMemoryBarrier2> = Vec::with_capacity(moved.len());
        for &(image, aspect, new) in &moved {
            let old = self.images.get(&image).map_or(vk::ImageLayout::UNDEFINED, |s| s.layout);
            let mut b = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS });
            if let Some(Some(info)) = slots.next() {
                b = b.push_next(info);
            }
            ib.push(b);
        }
        unsafe { ctx().device.cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().image_memory_barriers(&ib)) };
        for &(image, aspect, new) in &moved {
            self.images.insert(image, ImgState { layout: new, last: Some(Use::Write) });
            self.watched.note(image, aspect, new);
            note_layout(image, new);
        }
    }

    fn would_barrier(&self, b: BufRef, u: Use) -> bool {
        if self.unb.would(u) {
            return true;
        }
        // The first command of a new command buffer after a submit is a barrier (`begin`); the draw lane asks with
        // the command buffer open, so only the hazards decide.
        self.hazards.would(b.buffer.as_raw(), b.offset, b.offset + b.len, u)
    }

    fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        self.begin();
        self.after_unbounded_write();
        if self.unb.take_read_for(u) {
            self.memory_barrier();
            self.hazards.reset();
        }
        let (step, after) = image_step(self.images.get(&image).copied(), u, aspect);
        self.images.insert(image, after);
        self.hazards.note_image(u);
        // The bindless key table tracks each slot's image layout (`layout_ok`), from the order recorded.
        note_layout(image, after.layout);
        // An image in a layout a descriptor a shader wrote may not name is watched (see `sync_unbounded_images`).
        self.watched.note(image, aspect, after.layout);
        let Some(s) = step else { return };
        // A depth image rendered under sample locations says which in the transition (`image_locations`); every other image's barrier is as it was.
        record_image_barrier(self.cmd, image, aspect, s.old, s.new, s.after_write, self.locs.of(image, aspect));
    }

    fn image_locations(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, samples: u32, locations: Option<(bool, [u8; 32])>) {
        // None is the standard locations: an image last rendered under custom ones is rendered under none now (a standard draw after custom ones keeps
        // no custom locations in its barriers); an image never rendered under custom ones costs this one lookup and nothing else.
        let Seen::Now(now) = self.locs.set(image, locations.map(|(grid2, packed)| (samples, grid2, packed))) else { return };
        // The image made under other locations (or under none, and now rendered under these; or under custom ones, and now under none) holds what the
        // locations made it hold: it is taken again in the layout it is in, with the new locations (none for the standard ones), its contents undefined
        // (Vulkan, VK_EXT_sample_locations: a game that changes locations clears the depth first). An image no command has used has no layout to take
        // it from: its first transition carries them.
        let Some(layout) = self.images.get(&image).map(|s| s.layout).filter(|l| *l != vk::ImageLayout::UNDEFINED) else { return };
        self.begin();
        record_image_barrier(self.cmd, image, aspect, vk::ImageLayout::UNDEFINED, layout, true, now);
    }

    fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> {
        if words.is_empty() {
            return Ok(());
        }
        if dst.offset % 4 != 0 || dst.len != 4 * words.len() as u64 {
            return Err(CP_UNALIGNED);
        }
        self.buffer_use(dst, Use::TransferDst);
        let c = ctx();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for (k, chunk) in bytes.chunks(65536).enumerate() {
            unsafe { c.device.cmd_update_buffer(self.cmd, dst.buffer, dst.offset + 65536 * k as u64, chunk) };
        }
        Ok(())
    }

    fn cp_copy(&mut self, src: BufRef, dst: BufRef) -> Result<(), &'static str> {
        if src.len != dst.len || src.len == 0 {
            return Err("cp_copy_length");
        }
        if src.offset % 4 != 0 || dst.offset % 4 != 0 || src.len % 4 != 0 {
            return Err(CP_UNALIGNED);
        }
        if src.buffer == dst.buffer && src.offset < dst.offset + dst.len && dst.offset < src.offset + src.len {
            // vkCmdCopyBuffer does not allow overlapping regions; a CP copy of overlapping ranges is not done yet.
            return Err("cp_copy_overlap");
        }
        self.buffer_use(src, Use::TransferSrc);
        self.buffer_use(dst, Use::TransferDst);
        let c = ctx();
        unsafe { c.device.cmd_copy_buffer(self.cmd, src.buffer, dst.buffer, &[vk::BufferCopy { src_offset: src.offset, dst_offset: dst.offset, size: src.len }]) };
        Ok(())
    }

    fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> {
        if dst.len == 0 {
            return Ok(());
        }
        if dst.offset % 4 != 0 || dst.len % 4 != 0 {
            return Err(CP_UNALIGNED);
        }
        self.buffer_use(dst, Use::TransferDst);
        let c = ctx();
        unsafe { c.device.cmd_fill_buffer(self.cmd, dst.buffer, dst.offset, dst.len, value) };
        Ok(())
    }

    fn settle(&mut self) -> Result<(), &'static str> {
        self.submit_wait()
    }

    fn read_back(&mut self, src: BufRef, out: &mut [u8]) -> Result<(), &'static str> {
        if out.len() as u64 != src.len {
            return Err("read_back_length");
        }
        if src.len == 0 {
            return Ok(());
        }
        self.buffer_use(src, Use::TransferSrc);
        let (buf, ptr) = self.staging(src.len)?;
        let c = ctx();
        unsafe { c.device.cmd_copy_buffer(self.cmd, src.buffer, buf, &[vk::BufferCopy { src_offset: src.offset, dst_offset: 0, size: src.len }]) };
        self.to_host();
        self.submit_wait()?;
        unsafe { std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(n: u64) -> vk::Image {
        vk::Image::from_raw(n)
    }

    fn custom(seed: u8) -> Held {
        let mut packed = [0u8; 32];
        packed[0] = seed;
        (4, false, packed)
    }

    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;

    /// Custom locations, then the standard ones, then custom again (Vulkan, VK_EXT_sample_locations: a transition says the locations the image was last
    /// rendered with): each change is told once, and after the standard draw the transitions name none.
    #[test]
    fn a_standard_draw_after_custom_ones_stops_the_transitions_naming_them_and_custom_after_standard_names_them_again() {
        let mut book = DepthLocations::default();
        let (a, b) = (custom(0x13), custom(0x24));
        assert_eq!(book.set(img(1), Some(a)), Seen::Now(Some(a)));
        assert_eq!(book.of(img(1), DEPTH), Some(a));
        assert_eq!(book.set(img(1), Some(a)), Seen::Same, "the same locations again");
        // The standard locations after custom ones: the image is retaken without a structure, and its next transitions chain nothing.
        assert_eq!(book.set(img(1), None), Seen::Now(None));
        assert_eq!(book.of(img(1), DEPTH), None);
        assert_eq!(book.set(img(1), None), Seen::Same, "a second standard draw changes nothing");
        // Custom after standard: held again.
        assert_eq!(book.set(img(1), Some(b)), Seen::Now(Some(b)));
        assert_eq!(book.of(img(1), DEPTH), Some(b));
        // Other custom locations replace them.
        assert_eq!(book.set(img(1), Some(a)), Seen::Now(Some(a)));
        assert_eq!(book.of(img(1), DEPTH), Some(a));
        // The same words under another sample count are other locations.
        assert_eq!(book.set(img(1), Some((8, false, a.2))), Seen::Now(Some((8, false, a.2))));
        // A 2x2 grid of the same words is another set too.
        assert_eq!(book.set(img(1), Some((8, true, a.2))), Seen::Now(Some((8, true, a.2))));
    }

    /// Must change nothing: an image only ever drawn under the standard locations, and one-sample images (never asked), hold nothing and their
    /// transitions chain nothing; one image's locations are not another's.
    #[test]
    fn images_never_rendered_under_custom_locations_keep_their_barriers_as_they_were() {
        let mut book = DepthLocations::default();
        for _ in 0..3 {
            assert_eq!(book.set(img(7), None), Seen::Same);
        }
        assert!(book.held.is_empty(), "nothing is stored for a standard-only image");
        assert_eq!(book.of(img(7), DEPTH), None);
        assert_eq!(book.of(img(8), DEPTH | vk::ImageAspectFlags::STENCIL), None, "an image the book has never heard of");
        let a = custom(0x13);
        assert_eq!(book.set(img(1), Some(a)), Seen::Now(Some(a)));
        assert_eq!(book.of(img(2), DEPTH), None, "another image");
        assert_eq!(book.set(img(2), None), Seen::Same, "a standard draw of another image does not retake this one");
        assert_eq!(book.of(img(1), DEPTH), Some(a));
    }

    /// Only a depth aspect carries the structure: a colour image or a stencil-only view of the book's image chains nothing.
    #[test]
    fn only_a_depth_aspect_is_told_the_locations() {
        let mut book = DepthLocations::default();
        let a = custom(0x13);
        book.set(img(1), Some(a));
        assert_eq!(book.of(img(1), vk::ImageAspectFlags::COLOR), None);
        assert_eq!(book.of(img(1), vk::ImageAspectFlags::STENCIL), None);
        assert_eq!(book.of(img(1), DEPTH), Some(a));
        assert_eq!(book.of(img(1), DEPTH | vk::ImageAspectFlags::STENCIL), Some(a));
    }

    /// The structure a transition chains holds the count per pixel, the grid, and one location per sample per pixel of the grid.
    #[test]
    fn the_chained_structure_holds_every_sample_of_every_pixel_of_the_grid() {
        for (samples, grid2) in [(2u32, false), (4, false), (8, false), (2, true), (4, true), (8, true)] {
            let mut packed = [0u8; 32];
            for (k, w) in packed.iter_mut().enumerate() {
                *w = k as u8 + 1;
            }
            let chain = LocChain::new((samples, grid2, packed));
            let info = chain.info();
            let g = if grid2 { 2 } else { 1 };
            assert_eq!(info.sample_locations_per_pixel, vk::SampleCountFlags::from_raw(samples));
            assert_eq!((info.sample_location_grid_size.width, info.sample_location_grid_size.height), (g, g));
            assert_eq!(info.sample_locations_count, samples * g * g, "{samples} samples, grid {g}");
        }
    }

    #[test]
    fn a_read_after_a_write_of_the_same_range_needs_a_barrier_and_forgets_what_came_before() {
        let mut h = Hazards::default();
        assert!(!h.note(1, 0, 64, Use::Write), "the first use");
        assert!(!h.note(1, 64, 128, Use::Read), "a read of another range of the same buffer");
        assert!(!h.note(2, 0, 64, Use::Read), "another buffer");
        assert!(h.note(1, 32, 96, Use::Read), "overlaps the earlier write");
        // The barrier cleared the lists: reading the same range again is free, and so is a write elsewhere.
        assert!(!h.note(1, 32, 96, Use::Read));
        assert!(!h.note(1, 0, 64, Use::Read), "the write was before the barrier");
        assert_eq!(h.barriers, 1);
    }

    /// Depth read through a descriptor while stencil is written: the image is in the split layout, and a second draw in the same split
    /// form needs no barrier; the other split form or a plain attachment is a layout change.
    #[test]
    fn the_split_depth_stencil_uses_take_their_layouts_and_join_only_their_own_form() {
        use vk::ImageLayout as L;
        let a = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let (_, s1) = image_step(None, Use::DepthSplit { depth_writes: false }, a);
        assert_eq!(s1.layout, L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL);
        assert!(writes(Use::DepthSplit { depth_writes: false }) && writes(Use::DepthSplit { depth_writes: true }));
        let (again, _) = image_step(Some(s1), Use::DepthSplit { depth_writes: false }, a);
        assert_eq!(again, None, "the next draw of the same split form");
        let (other, s2) = image_step(Some(s1), Use::DepthSplit { depth_writes: true }, a);
        assert_eq!(other.map(|x| (x.old, x.new)), Some((L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL)));
        let (back, _) = image_step(Some(s2), Use::Depth { write: true }, a);
        assert_eq!(back.map(|x| x.new), Some(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
    }

    #[test]
    fn a_write_after_a_read_needs_a_barrier_two_writes_too() {
        let mut h = Hazards::default();
        assert!(!h.note(7, 0, 16, Use::Read));
        assert!(h.note(7, 8, 24, Use::TransferDst), "write after read");
        assert!(h.note(7, 8, 24, Use::Write), "write after write");
        assert!(!h.note(7, 100, 116, Use::Indirect), "indirect arguments are reads of another range");
        assert!(h.note(7, 8, 24, Use::Color), "a colour target is a write");
        assert_eq!(h.barriers, 3);
        h.reset();
        assert!(!h.note(7, 8, 24, Use::Read), "a reset forgets all");
    }

    #[test]
    fn would_is_the_pure_part_of_note() {
        let mut h = Hazards::default();
        assert!(!h.would(1, 0, 64, Use::Read));
        h.note(1, 0, 64, Use::Write);
        // A read of the written range would need a barrier; asking changes nothing.
        assert!(h.would(1, 32, 96, Use::Indirect));
        assert!(h.would(1, 32, 96, Use::Indirect), "asking twice gives the same answer");
        assert!(!h.would(1, 64, 128, Use::Indirect), "another range of the buffer");
        assert!(!h.would(2, 0, 64, Use::Indirect), "another buffer");
        assert_eq!(h.barriers, 0);
        assert!(h.note(1, 32, 96, Use::Indirect), "note agrees with would");
        assert!(!h.would(1, 32, 96, Use::Indirect), "and clears after the barrier");
        // A read noted, then a write of it: write after read.
        assert!(h.would(1, 32, 96, Use::Write));
    }

    /// A command that reads an image by a descriptor a shader wrote declares no use of it, so only an image write since the last
    /// global memory barrier is owed a barrier before it (Vulkan, "Memory Dependencies": a write is visible to a later read only
    /// through a dependency between them).
    #[test]
    fn an_image_write_since_the_last_global_barrier_is_owed_one_before_an_undeclared_read() {
        let mut h = Hazards::default();
        assert!(!h.image_sync_owed(), "nothing written");
        h.note_image(Use::Read);
        h.note_image(Use::TransferSrc);
        assert!(!h.image_sync_owed(), "reads owe nothing");
        for u in [Use::Color, Use::Write, Use::Depth { write: true }, Use::TransferDst] {
            let mut h = Hazards::default();
            h.note_image(u);
            assert!(h.image_sync_owed(), "{u:?} writes an image");
            h.reset();
            assert!(!h.image_sync_owed(), "a global barrier was recorded: it covers the write");
        }
        let mut h = Hazards::default();
        h.note_image(Use::Color);
        assert!(!h.note(1, 0, 64, Use::Write));
        assert!(h.image_sync_owed(), "a buffer use without a hazard records no barrier");
        assert!(h.note(1, 0, 64, Use::Read), "a buffer hazard records a global barrier");
        assert!(!h.image_sync_owed(), "which covers the image write too");
        h.note_image(Use::Depth { write: false });
        assert!(!h.image_sync_owed(), "a read-only depth use writes nothing");
    }

    #[test]
    fn layouts_by_use() {
        const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        assert_eq!(layout_of(Use::Read, C), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(layout_of(Use::Write, C), vk::ImageLayout::GENERAL);
        assert_eq!(layout_of(Use::Depth { write: false }, C), vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!(layout_of(Use::TransferDst, C), vk::ImageLayout::TRANSFER_DST_OPTIMAL);
    }

    /// A shader read of a depth or stencil image is in the read-only depth layout, the one a read-only depth attachment
    /// has, so a draw reading its own depth plane and a dispatch reading it need no layout change between them.
    #[test]
    fn a_shader_read_of_a_depth_or_stencil_image_is_in_the_read_only_depth_layout() {
        let ds = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        for a in [ds, vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
            assert_eq!(layout_of(Use::Read, a), vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        }
        assert_eq!(layout_of(Use::Read, vk::ImageAspectFlags::COLOR), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        // The clear of a new depth image, then a read, then a read-only depth pass: one change, none after it.
        let (s, st) = image_step(None, Use::TransferDst, ds);
        assert_eq!(s.map(|x| x.new), Some(vk::ImageLayout::TRANSFER_DST_OPTIMAL));
        let (s, st) = image_step(Some(st), Use::Read, ds);
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::TRANSFER_DST_OPTIMAL, new: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, after_write: true, locations: None, retake: None }));
        let (s, st) = image_step(Some(st), Use::Depth { write: false }, ds);
        assert_eq!(s, None);
        let (s, _) = image_step(Some(st), Use::Read, ds);
        assert_eq!(s, None);
    }

    #[test]
    fn an_image_changes_layout_and_waits_for_a_write_only_when_it_must() {
        const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        // First use as a transfer destination: the move out of UNDEFINED, no earlier write to wait for.
        let (s, st) = image_step(None, Use::TransferDst, C);
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::UNDEFINED, new: vk::ImageLayout::TRANSFER_DST_OPTIMAL, after_write: false, locations: None, retake: None }));
        // Then sampled: the upload is a write the read waits for.
        let (s, st) = image_step(Some(st), Use::Read, C);
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::TRANSFER_DST_OPTIMAL, new: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, after_write: true, locations: None, retake: None }));
        // Sampled again: nothing.
        let (s, st) = image_step(Some(st), Use::Read, C);
        assert_eq!(s, None);
        // A storage write after reads: layout change, no write to see.
        let (s, st) = image_step(Some(st), Use::Write, C);
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, new: vk::ImageLayout::GENERAL, after_write: false, locations: None, retake: None }));
        // A second storage write in the same layout still waits for the first.
        let (s, st) = image_step(Some(st), Use::Write, C);
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::GENERAL, new: vk::ImageLayout::GENERAL, after_write: true, locations: None, retake: None }));
        // Storage write then colour target: a layout change that waits.
        let (s, _) = image_step(Some(st), Use::Color, C);
        assert_eq!(s.map(|x| x.after_write), Some(true));
    }

    #[test]
    fn a_target_used_as_a_target_again_needs_no_barrier() {
        const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        let (_, st) = image_step(None, Use::Color, C);
        let (s, st) = image_step(Some(st), Use::Color, C);
        assert_eq!(s, None, "the next draw's pass on the same target");
        let (s, _) = image_step(Some(st), Use::Read, C);
        assert_eq!(s.map(|x| (x.old, x.new, x.after_write)), Some((vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, true)));
        let (_, d) = image_step(None, Use::Depth { write: true }, C);
        let (s, _) = image_step(Some(d), Use::Depth { write: false }, C);
        assert_eq!(s.map(|x| x.after_write), Some(true), "a depth test after depth writes");
    }

    #[test]
    fn take_dirty_has_every_recorded_write() {
        let (a, b) = (vk::Buffer::from_raw(1), vk::Buffer::from_raw(2));
        let runs = [(a, 0x10_0000u64, 0x1000u64), (b, 0x40_0000, 0x1000)];
        let (mut dirty, written) = (RangeSet::default(), Written::default());
        let at = |buffer, offset, len| BufRef { buffer, offset, len };
        // A shader write is dirty and stale for the CPU view; a CP write, fill or copy destination (TransferDst) is dirty only.
        note_write(&runs, &at(a, 0x100, 0x20), Use::Write, &mut dirty, &written);
        note_write(&runs, &at(b, 0x0, 0x10), Use::TransferDst, &mut dirty, &written);
        // Reads and sources write nothing; a buffer that is no run notes nothing; a range past its run notes nothing.
        note_write(&runs, &at(a, 0x400, 0x10), Use::Read, &mut dirty, &written);
        note_write(&runs, &at(a, 0x500, 0x10), Use::TransferSrc, &mut dirty, &written);
        note_write(&runs, &at(vk::Buffer::from_raw(9), 0, 8), Use::Write, &mut dirty, &written);
        note_write(&runs, &at(a, 0xff8, 0x10), Use::Write, &mut dirty, &written);
        assert_eq!(dirty.ranges(), vec![(0x10_0100, 0x10_0120), (0x40_0000, 0x40_0010)]);
        assert!(written.overlaps(0x10_0100, 0x10_0120) && !written.overlaps(0x40_0000, 0x40_0010), "only a shader write makes the CPU view stale");
    }

    /// Which images the recorder watches for a descriptor a shader wrote: a color image in an attachment or copy layout, a color
    /// image in `SHADER_READ_ONLY_OPTIMAL` (a storage descriptor does not name it), a depth or stencil image in any layout but
    /// `DEPTH_STENCIL_READ_ONLY_OPTIMAL`; an image in `GENERAL` (every color descriptor names it) or in the depth read layout is not.
    #[test]
    fn the_watch_set_of_an_image_follows_the_layouts_its_descriptors_can_name() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::the_watch_set_of_an_image_follows_the_layouts_its_descriptors_can_name")) {
            return;
        }
        use vk::ImageLayout as L;
        let (color, depth, both) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        for l in [L::COLOR_ATTACHMENT_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, L::TRANSFER_DST_OPTIMAL, L::UNDEFINED] {
            assert_eq!(watch_of(color, l), Watch::Attach, "{l:?}");
        }
        assert_eq!(watch_of(color, L::SHADER_READ_ONLY_OPTIMAL), Watch::ReadOnly);
        assert_eq!(watch_of(color, L::GENERAL), Watch::None);
        for aspect in [depth, both] {
            for l in [L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, L::TRANSFER_DST_OPTIMAL, L::GENERAL, L::SHADER_READ_ONLY_OPTIMAL] {
                assert_eq!(watch_of(aspect, l), Watch::Depth, "{l:?}");
            }
            assert_eq!(watch_of(aspect, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL), Watch::None);
        }
        // The layout a recorded use leaves an image in is the one the watch is taken from: a read of a depth image is the read-only
        // layout (not watched), a depth write the attachment one (watched), a shader write of color GENERAL (not watched).
        assert_eq!(watch_of(both, layout_of(Use::Read, both)), Watch::None);
        assert_eq!(watch_of(both, layout_of(Use::Depth { write: true }, both)), Watch::Depth);
        assert_eq!(watch_of(color, layout_of(Use::Write, color)), Watch::None);
        assert_eq!(watch_of(color, layout_of(Use::Read, color)), Watch::ReadOnly);
        // An image is in one set at a time, and a table that reaches nothing moves nothing.
        let mut w = Watched::default();
        let (a, b) = (vk::Image::from_raw(1), vk::Image::from_raw(2));
        w.note(a, color, L::COLOR_ATTACHMENT_OPTIMAL);
        w.note(b, both, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        assert_eq!((w.attach.len(), w.read_only.len(), w.depth.len()), (1, 0, 1));
        w.note(a, color, L::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!((w.attach.len(), w.read_only.len(), w.depth.len()), (0, 1, 1));
        w.note(a, color, L::GENERAL);
        w.note(b, both, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!((w.attach.len(), w.read_only.len(), w.depth.len()), (0, 0, 0));
        w.note(a, color, L::SHADER_READ_ONLY_OPTIMAL);
        assert!(w.moves(true).is_empty() && w.moves(false).is_empty(), "no table: nothing is reachable");
    }

    /// Every form the shared debt state takes, against the rules the replay recorder kept in its own fields before the state was
    /// shared (the must-change-nothing case: `VkRecorder` answers from this state alone).
    #[test]
    fn the_unbounded_state_answers_as_the_replay_recorder_always_did() {
        let all = [Use::Read, Use::Write, Use::Indirect, Use::TransferSrc, Use::TransferDst, Use::Color, Use::Depth { write: true }, Use::Depth { write: false }, Use::DepthSplit { depth_writes: false }, Use::DepthSplit { depth_writes: true }];
        // Nothing owed: nothing waits, nothing is taken.
        for u in all {
            let mut s = Unbounded::default();
            assert!(!s.would(u) && !s.take_write() && !s.take_read_for(u) && !s.write_owed(), "{u:?}");
            // The epoch moves for a writing use and for no other.
            s.count_use(u);
            assert_eq!(s.epoch(), u64::from(writes(u)), "{u:?}");
        }
        // A read through an address no range names: only a writing use waits for it, and taking it settles it.
        for u in all {
            let mut s = Unbounded::default();
            s.read_unbounded();
            assert_eq!(s.would(u), writes(u), "{u:?}");
            assert!(!s.write_owed() && !s.take_write(), "a read owes no write debt");
            assert_eq!(s.take_read_for(u), writes(u), "{u:?}");
            // A use that reads leaves the debt; a use that writes pays it once.
            assert_eq!(s.would(Use::Write), !writes(u), "{u:?}");
            assert_eq!(s.take_read_for(Use::Write), !writes(u), "{u:?}");
            assert_eq!(s.epoch(), 0, "a read moves no epoch");
        }
        // A write through an address no range names: every use waits for it, once; the epoch moves once per such write.
        for u in all {
            let mut s = Unbounded::default();
            s.write_unbounded();
            s.write_unbounded();
            assert_eq!(s.epoch(), 2);
            assert!(s.would(u) && s.write_owed(), "{u:?}");
            assert!(!s.take_read_for(u), "a write debt is not a read debt");
            assert!(s.take_write() && !s.take_write() && !s.would(u) && !s.write_owed(), "{u:?}");
            assert_eq!(s.epoch(), 2, "paying moves no epoch");
        }
        // Both owed: a global barrier that begins a command buffer covers both, never the epoch; a new frame forgets the write debt only.
        let mut s = Unbounded::default();
        s.read_unbounded();
        s.write_unbounded();
        let mut t = s;
        t.clear_write();
        assert!(!t.write_owed() && t.would(Use::Write) && !t.would(Use::Read), "the read debt stays across a frame");
        s.settle();
        assert!(!s.would(Use::Write) && !s.would(Use::Read) && s.epoch() == 1);
    }

    /// Not a check of the suite (needs a device): the hazard rules through the seam on the replay recorder, as the live recorder runs
    /// them on a fake device (`live.rs` tests). `cargo test ... recorder_hazard_rules_on_the_device -- --ignored`.
    #[test]
    #[ignore]
    fn recorder_hazard_rules_on_the_device() {
        crate::gpu::vk::init().unwrap();
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let (buf, mem) = c.device_buffer(4096, usage).unwrap();
        let at = |off, len| BufRef { buffer: buf, offset: off, len };
        let new = || VkRecorder::new(vec![(buf, 0x1000_0000, 4096)], Arc::new(Written::default())).unwrap();
        hazard_rules::epoch_rules(&mut new(), at(0, 64), at(128, 8));
        hazard_rules::read_debt_rules(&mut new(), [at(0, 64), at(256, 64), at(512, 64)], None, None);
        hazard_rules::write_debt_rules(&mut new(), [at(0, 64), at(256, 64), at(512, 64)], None, None);
        unsafe {
            c.device.destroy_buffer(buf, None);
            c.device.free_memory(mem, None);
        }
    }

    /// Not a check of the suite (needs a device): `cargo test ... recorder_on_the_device -- --ignored`. CP writes, a
    /// fill and a copy are recorded, read back, and a second read back after more writes sees them (two submits).
    #[test]
    #[ignore]
    fn recorder_on_the_device() {
        crate::gpu::vk::init().unwrap();
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let (buf, mem) = c.device_buffer(4096, usage).unwrap();
        let written = Arc::new(Written::default());
        let mut r = VkRecorder::new(vec![(buf, 0x1000_0000, 4096)], written.clone()).unwrap();
        let at = |off, len| BufRef { buffer: buf, offset: off, len };
        r.cp_fill(at(0, 64), 0xAAAA_5555).unwrap();
        r.cp_write(at(8, 8), &[1, 2]).unwrap();
        r.cp_copy(at(0, 16), at(256, 16)).unwrap();
        r.buffer_use(at(512, 16), Use::Write);
        assert!(written.overlaps(0x1000_0200, 0x1000_0210), "a shader write is noted in guest addresses");
        let mut out = [0u8; 16];
        r.read_back(at(256, 16), &mut out).unwrap();
        let w: Vec<u32> = out.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(w, vec![0xAAAA_5555, 0xAAAA_5555, 1, 2], "the copy waits for the writes before it");
        r.cp_write(at(8, 4), &[7]).unwrap();
        let mut one = [0u8; 4];
        r.read_back(at(8, 4), &mut one).unwrap();
        assert_eq!(u32::from_le_bytes(one), 7);
        assert_eq!(r.cp_copy(at(0, 32), at(16, 32)), Err("cp_copy_overlap"));
        assert_eq!(r.submits, 2);
        drop(r);
        unsafe {
            c.device.destroy_buffer(buf, None);
            c.device.free_memory(mem, None);
        }
    }
}

/// The hazard rules every recorder keeps, as checks any recorder runs through the seam (`Recorder`): the replay recorder on the device
/// (`recorder_hazard_rules_on_the_device`, needs one) and the live recorder on a fake device (`live.rs` tests) answer the same.
/// Each check takes a recorder that has recorded nothing yet. `barriers`: the global memory barriers the recorder has recorded so far
/// (None: the recorder cannot be asked, the counts are not checked).
#[cfg(test)]
pub(crate) mod hazard_rules {
    use super::super::seam::{BufRef, Recorder, Use};
    use ash::vk;

    /// Every use a buffer takes.
    pub(crate) const BUFFER_USES: [Use; 5] = [Use::Read, Use::Write, Use::Indirect, Use::TransferSrc, Use::TransferDst];

    pub(crate) type Barriers<'a> = Option<&'a dyn Fn() -> usize>;

    fn count(b: Barriers<'_>) -> usize {
        b.map_or(0, |f| f())
    }

    /// Checks the number of barriers recorded since `base` (a recorder that cannot be asked passes).
    fn since(b: Barriers<'_>, base: usize, want: usize, what: &str) {
        if b.is_some() {
            assert_eq!(count(b) - base, want, "{what}");
        }
    }

    /// The write epoch (`Recorder::write_epoch`): a writing buffer use, a CP write and a write through an address no range names move
    /// it; a read, a refused CP write and a read through an address no range names do not.
    /// `cp`: an aligned 8-byte range of a buffer the recorder knows.
    pub(crate) fn epoch_rules(r: &mut dyn Recorder, a: BufRef, cp: BufRef) {
        r.cmd();
        let mut e = r.write_epoch();
        for u in BUFFER_USES {
            r.buffer_use(a, u);
            let moves = matches!(u, Use::Write | Use::TransferDst);
            assert_eq!(r.write_epoch(), e + u64::from(moves), "{u:?}");
            e = r.write_epoch();
        }
        r.read_unbounded();
        assert_eq!(r.write_epoch(), e, "a read through an address no range names writes nothing");
        for follow in [true, false] {
            r.write_unbounded(follow);
            assert_eq!(r.write_epoch(), e + 1, "a write through an address no range names (follow {follow})");
            e = r.write_epoch();
        }
        assert!(cp.len == 8 && cp.offset % 4 == 0, "the check's own range");
        r.cp_write(cp, &[1, 2]).unwrap();
        assert_eq!(r.write_epoch(), e + 1, "a CP write");
        e = r.write_epoch();
        r.cp_write(cp, &[]).unwrap();
        assert_eq!(r.write_epoch(), e, "a CP write of no words writes nothing");
        assert!(r.cp_write(BufRef { offset: cp.offset + 1, ..cp }, &[1, 2]).is_err());
        assert!(r.cp_write(BufRef { len: 4, ..cp }, &[1, 2]).is_err());
        assert_eq!(r.write_epoch(), e, "a refused CP write writes nothing");
    }

    /// A read through an address no range names (`read_unbounded`): only a later write waits for it, with one global barrier, and
    /// `would_barrier` says so before it is recorded. `a`, `b`, `c`: ranges that do not meet. `img`: an image never used (None: the
    /// recorder cannot be given a made-up one).
    pub(crate) fn read_debt_rules(r: &mut dyn Recorder, [a, b, c]: [BufRef; 3], img: Option<vk::Image>, barriers: Barriers<'_>) {
        r.cmd();
        let n0 = count(barriers);
        r.buffer_use(a, Use::Read);
        assert!(!r.would_barrier(b, Use::Write), "no debt yet");
        r.read_unbounded();
        for u in BUFFER_USES {
            let writes = matches!(u, Use::Write | Use::TransferDst);
            assert_eq!(r.would_barrier(b, u), writes, "{u:?} after a read through an address no range names");
        }
        // Reads settle nothing.
        r.buffer_use(b, Use::Read);
        since(barriers, n0, 0, "a read after the read");
        if let Some(img) = img {
            r.image_use(img, vk::ImageAspectFlags::COLOR, Use::Read);
            since(barriers, n0, 0, "an image read after the read");
        }
        assert!(r.would_barrier(c, Use::Write), "the debt is still owed");
        // A writing use pays, once, and what was noted before the barrier is forgotten.
        r.buffer_use(c, Use::Write);
        since(barriers, n0, 1, "a write after the read");
        assert!(!r.would_barrier(a, Use::Write) && !r.would_barrier(b, Use::Write), "the barrier covers the earlier reads");
        r.buffer_use(b, Use::TransferDst);
        since(barriers, n0, 1, "the debt was paid");
        // The same debt paid by an image write.
        if let Some(img) = img {
            r.read_unbounded();
            r.image_use(img, vk::ImageAspectFlags::COLOR, Use::Read);
            since(barriers, n0, 1, "an image read does not pay");
            r.image_use(img, vk::ImageAspectFlags::COLOR, Use::Write);
            since(barriers, n0, 2, "an image write after the read");
        }
    }

    /// A write through an address no range names (`write_unbounded`): the next use of anything waits for it with one global barrier,
    /// and `would_barrier` says so for every use before it is recorded.
    pub(crate) fn write_debt_rules(r: &mut dyn Recorder, [a, b, c]: [BufRef; 3], img: Option<vk::Image>, barriers: Barriers<'_>) {
        r.cmd();
        let n0 = count(barriers);
        r.buffer_use(a, Use::Read);
        since(barriers, n0, 0, "no debt yet");
        r.write_unbounded(true);
        for u in BUFFER_USES {
            assert!(r.would_barrier(b, u), "{u:?} after a write through an address no range names");
        }
        r.buffer_use(b, Use::Read);
        since(barriers, n0, 1, "a read after the write");
        assert!(!r.would_barrier(a, Use::Write), "the barrier covers the earlier read");
        assert!(!r.would_barrier(c, Use::Read), "and the debt is paid");
        r.buffer_use(c, Use::Read);
        since(barriers, n0, 1, "the debt was paid once");
        // Every kind of use pays for it, whatever `follow` says.
        for (k, u) in BUFFER_USES.into_iter().enumerate() {
            r.write_unbounded(k % 2 == 0);
            r.buffer_use(a, u);
            since(barriers, n0, 2 + k, &format!("{u:?} pays"));
        }
        if let Some(img) = img {
            let before = count(barriers);
            r.write_unbounded(false);
            r.image_use(img, vk::ImageAspectFlags::COLOR, Use::Read);
            since(barriers, before, 1, "an image use after the write");
            r.image_use(img, vk::ImageAspectFlags::COLOR, Use::Read);
            since(barriers, before, 1, "and once");
        }
    }
}
