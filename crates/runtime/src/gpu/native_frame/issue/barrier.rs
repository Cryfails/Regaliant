//! Lane A: the recorder (the seam's [`Recorder`]): one command buffer on the device's queue, the frame's work in walk
//! order, with the barriers between a writer and a later reader (or writer) of the same range or image.
//!
//! Simple and correct first (M1-PLAN section 1, step 3): a hazard on any buffer range puts one global memory barrier
//! (all commands to all commands) and forgets every range recorded before it, so the cost is one barrier per hazard,
//! never one per use. An image keeps its layout and its last use: a change of layout, a read after a write, or a write
//! after a use puts an image barrier. Nothing is recorded in a way the later work could see differently from the
//! walk's order: the walk's order is the order on the card.

use super::super::fixcompc as seal;
use rdna::seal::{Evaluation, EvaluationPolicy, On};
#[cfg(test)]
use crate::gpu::vk::test_failure::{Call as VkTestCall, take as vk_test_failure};
use super::super::prtpics::policy::{Off as PicturesOff, Policy as PicturePolicy};
use crate::gpu::native_frame::hostlife::vk_lost;
use super::super::draw;
use super::allwhy::what_if::{self, Scope};
use super::arena::{RangeSet, Written};
use super::allwhy::writer_log::WriterFence;
use super::seam::{BufRef, ImageUse, Recorder, Use};
use crate::gpu::native_frame::msaa;
use crate::gpu::native_frame::ring::Ring;
use crate::gpu::vk::ctx;
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(test)]
#[path = "barrier/parity_fence_tests.rs"]
pub(super) mod parity_fence;

/// The named stop of a device the driver lost (the live path's `submit::name::STOP_DEVICE_LOST`): a loop that never ends
/// is one, and a default build does not cap loops.
const DEVICE_LOST: &str = super::super::submit::name::STOP_DEVICE_LOST;

/// The stop name of a failed `vkQueueSubmit2` of `submit_wait` (`c.submit_typed` returns the Vulkan result, not text): a lost
/// device is reported to `hostlife` (Vulkan spec VK_ERROR_DEVICE_LOST: the logical device is lost, every later call may return it).
/// The decision is by the code: `ash` formats `ERROR_DEVICE_LOST` as "The logical device has been lost ...", never with its
/// name, so a match on the formatted error finds nothing.
pub(crate) fn submit_stop(e: vk::Result, report: impl FnOnce(&str) -> bool) -> &'static str {
    super::super::hostlife::stop_when_lost(super::super::hostlife::is_lost_code(e), "vkQueueSubmit2 (recorder)", report, DEVICE_LOST, "vk_submit_failed")
}

/// The stop name of a failed `vkWaitForFences` of `submit_wait`: the same rule for the fence wait.
pub(crate) fn wait_stop(e: vk::Result, report: impl FnOnce(&str) -> bool) -> &'static str {
    super::super::hostlife::stop_when_lost(e == vk::Result::ERROR_DEVICE_LOST, "vkWaitForFences (recorder)", report, DEVICE_LOST, "vk_wait_failed")
}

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

/// Layouts are still tracked for the whole image. While a colour image stays
/// in its attachment layout, only the (level, layer) cells used by earlier passes
/// can conflict with another attachment pass: a range is keyed `level << 14 | layer`, so two levels
/// never intersect (a layer end is at most 8192, below `1 << 14`). The usual single interval is inline.
pub struct TrackedImage {
    pub state: ImgState,
    color_layers: Option<ColorLayers>,
}

struct ColorLayers {
    first: (u32, u32),
    more: Vec<(u32, u32)>,
}

impl ColorLayers {
    fn add(&mut self, mut range: (u32, u32)) -> bool {
        let mut intersects = false;
        let mut merge = |&(lo, hi): &(u32, u32)| {
            intersects |= lo < range.1 && range.0 < hi;
            if lo <= range.1 && range.0 <= hi {
                range = (lo.min(range.0), hi.max(range.1));
                true
            } else {
                false
            }
        };
        let joined_first = merge(&self.first);
        self.more.retain(|old| !merge(old));
        if joined_first {
            self.first = range;
        } else {
            self.more.push(range);
        }
        intersects
    }
}

impl TrackedImage {
    pub fn new(state: ImgState) -> Self {
        Self { state, color_layers: None }
    }

    pub fn use_as(&mut self, u: Use, aspect: vk::ImageAspectFlags, intent: ImageIntent) -> Option<ImgStep> {
        let (mut step, after) = intent.step(Some(self.state), u, aspect);
        // (A colour attachment held in the feedback loop layout is a shared one too: the same ordering rule below.)
        let attached = match intent {
            ImageIntent::ColorAttachment { level, first, count, general } => Some((level, first, count, general)),
            ImageIntent::ColorLoopOptimal { level, first, count } => Some((level, first, count, true)),
            _ => None,
        };
        if let Some((level, first, count, general)) = attached {
            let key = level << 14;
            let layers = (key | first, key | (first + count));
            // A step that changes the layout orders every subresource of the image (its range is the whole image), and a pass whose image is
            // also sampled on other cells (`general`) is ordered after the passes that wrote the cells it samples, which the attachment cells
            // do not name: neither is ever dropped for being on other cells, and the cells restart from this pass.
            let ordering = general || step.is_some_and(|s| s.old != s.new);
            if self.state.last == Some(Use::Color) && !ordering {
                // An unbounded declaration covers the whole image. With exact
                // ranges, order just the conflicting attachment subresources.
                if self.color_layers.as_mut().is_none_or(|prior| prior.add(layers)) {
                    if let Some(s) = step.as_mut().filter(|s| s.old == s.new) {
                        s.range = Subresources { mip: level, levels: 1, layer: first, layers: count };
                    }
                } else {
                    step = None;
                }
            } else {
                self.color_layers = Some(ColorLayers { first: layers, more: Vec::new() });
            }
        } else {
            self.color_layers = None;
        }
        self.state = after;
        step
    }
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

mod depth;
pub use depth::{ClearEvidence, DepthLocations, Initialize, Steps, Subresources};
#[cfg(test)]
pub use depth::PATTERN_CHANGE;

#[derive(Clone, Copy, Debug)]
pub enum ImageIntent {
    Preserve,
    Initialize(Initialize),
    AttachmentClear,
    /// The attachment's one level, first layer and layer count (`ImageUse::color_level`). `general`: the draw also samples (or stores to) other
    /// cells of the image, so the image is held in GENERAL, the layout both uses may name (`ImageUse::shared`, `draw::Group::shared`).
    ColorAttachment { level: u32, first: u32, count: u32, general: bool },
    /// The depth and stencil attachment of an instance whose draws also sample other levels or layers of the image than the one rendered: the
    /// image is held in GENERAL (Vulkan, Resource Creation, "Image layout is per-image subresource": GENERAL supports every kind of device
    /// access, and a subresource other than the attachment's is no overlap, Render Pass, "Non-Overlapping Access Between Resources"). The step
    /// before it is never dropped for being the same layout: the pass before wrote a level this one may read (`DepthForm::General`).
    DepthGeneral,
    /// A colour attachment of an image the draws of the instance read on the cell they render into, on a device without `unifiedImageLayouts`
    /// (`Capabilities::feedback_loop_optimal`): the image is held in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, the layout whose use as the attachment enables the
    /// feedback loop (Vulkan, Render Pass, "Non-Overlapping Access Between Resources"). The ordering is that of `ColorAttachment { general: true }`.
    ColorLoopOptimal { level: u32, first: u32, count: u32 },
    /// The depth and stencil attachment of an instance whose draws read a plane on the cell they render into, on such a device: the image is held in
    /// ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT. Ordered as `DepthGeneral` is.
    DepthLoopOptimal,
}

impl ImageIntent {
    /// The layout the use `u` of an image with these aspects is made in under this intent: `layout_of(u, aspect)`, or the layout the image is held in for
    /// the instance (GENERAL, or ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT).
    pub fn layout(self, u: Use, aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
        match self {
            Self::ColorAttachment { general: true, .. } | Self::DepthGeneral => vk::ImageLayout::GENERAL,
            Self::ColorLoopOptimal { .. } | Self::DepthLoopOptimal => vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
            _ => layout_of(u, aspect),
        }
    }

    pub fn step(self, state: Option<ImgState>, u: Use, aspect: vk::ImageAspectFlags) -> (Option<ImgStep>, ImgState) {
        if let Self::DepthGeneral | Self::DepthLoopOptimal = self {
            let held = if let Self::DepthGeneral = self { vk::ImageLayout::GENERAL } else { vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT };
            let st = state.unwrap_or(ImgState { layout: vk::ImageLayout::UNDEFINED, last: None });
            let after = ImgState { layout: held, last: Some(u) };
            let step = (st.layout != held || st.last.is_some())
                .then_some(ImgStep { old: st.layout, new: held, after_write: st.last.is_some_and(writes), locations: None, range: Subresources::WHOLE });
            return (step, after);
        }
        let layout = self.layout(u, aspect);
        let (step, after) = image_step_in(state, u, layout);
        // A new render instance clearing an attachment must be ordered after earlier writes
        // even when the attachment stays in the same layout.
        let step = step.or_else(|| match (self, state) {
            (Self::AttachmentClear, Some(prior)) => Some(ImgStep { old: prior.layout, new: after.layout, after_write: true, locations: None, range: Subresources::WHOLE }),
            _ => None,
        });
        (step, after)
    }

    pub fn initialization(self) -> Option<Initialize> {
        match self {
            Self::Initialize(init) => Some(init),
            Self::Preserve | Self::AttachmentClear | Self::ColorAttachment { .. } | Self::DepthGeneral | Self::ColorLoopOptimal { .. } | Self::DepthLoopOptimal => None,
        }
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
    /// The locations used by the contents before the transition, including fixed standard locations.
    pub locations: Option<Held>,
    pub range: Subresources,
}

/// The step an image takes for use `u`, and its state after it.
pub fn image_step(state: Option<ImgState>, u: Use, aspect: vk::ImageAspectFlags) -> (Option<ImgStep>, ImgState) {
    image_step_in(state, u, layout_of(u, aspect))
}

/// [`image_step`] into `new`, the layout the use is made in (`layout_of(u)`, or GENERAL for a colour attachment that shares its image with a
/// sampled or stored use: Vulkan, Image Layouts, "GENERAL supports all types of device access", and VUID-VkRenderingAttachmentInfo-imageView-06135
/// lists only the layouts an attachment cannot be in).
fn image_step_in(state: Option<ImgState>, u: Use, new: vk::ImageLayout) -> (Option<ImgStep>, ImgState) {
    let st = state.unwrap_or(ImgState { layout: vk::ImageLayout::UNDEFINED, last: None });
    let after = ImgState { layout: new, last: Some(u) };
    let after_write = st.last.is_some_and(writes);
    // Vulkan Synchronization and Cache Control, Execution and Memory
    // Dependencies: "Read-after-write and write-after-write hazards need
    // appropriate memory dependencies". Ending dynamic rendering does not
    // supply one. Draws inside an open instance never declare a new colour use.
    let same_target = st.layout == new
        && match (st.last, u) {
            (Some(Use::Depth { write: true }), Use::Depth { write: true }) => true,
            (Some(Use::DepthSplit { depth_writes: a }), Use::DepthSplit { depth_writes: b }) => a == b,
            _ => false,
        };
    let hazard = st.last.is_some() && (after_write || writes(u));
    let step = if st.layout != new || (hazard && !same_target) { Some(ImgStep { old: st.layout, new, after_write, locations: None, range: Subresources::WHOLE }) } else { None };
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
    fn forget(&mut self, image: vk::Image) {
        self.attach.remove(&image);
        self.read_only.remove(&image);
        self.depth.remove(&image);
    }

    /// The image is now in `layout`.
    fn note(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, layout: vk::ImageLayout) {
        self.forget(image);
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

/// One image memory barrier; keep the chained location data alive until recording returns.
fn image_barrier(image: vk::Image, aspect: vk::ImageAspectFlags, step: ImgStep) -> vk::ImageMemoryBarrier2<'static> {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let (mut src_stage, mut src_access) = (S::ALL_COMMANDS, A::MEMORY_WRITE);
    let (mut dst_stage, mut dst_access) = (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
    if aspect == vk::ImageAspectFlags::COLOR && (step.old == L::COLOR_ATTACHMENT_OPTIMAL || step.new == L::COLOR_ATTACHMENT_OPTIMAL) {
        // Vulkan Render Pass, Load/Store and Multisample Resolve Operations:
        // colour loads, stores and fixed-function resolves "execute in the
        // VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT pipeline stage".
        // Resolve reads its source and writes its destination.
        (src_stage, src_access) = match step.old {
            L::COLOR_ATTACHMENT_OPTIMAL => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE),
            L::TRANSFER_DST_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_WRITE),
            L::TRANSFER_SRC_OPTIMAL => (S::ALL_TRANSFER, A::empty()),
            _ => (src_stage, src_access),
        };
        (dst_stage, dst_access) = match step.new {
            L::COLOR_ATTACHMENT_OPTIMAL => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE),
            L::SHADER_READ_ONLY_OPTIMAL => (S::ALL_COMMANDS, A::SHADER_SAMPLED_READ | A::INPUT_ATTACHMENT_READ),
            L::TRANSFER_SRC_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_READ),
            L::TRANSFER_DST_OPTIMAL => (S::ALL_TRANSFER, A::TRANSFER_WRITE),
            _ => (dst_stage, dst_access),
        };
    }
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(if step.after_write { src_access } else { A::empty() })
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(step.old)
        .new_layout(step.new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(step.range.vk(aspect))
}

fn with_image_barrier(image: vk::Image, aspect: vk::ImageAspectFlags, step: ImgStep, record: impl FnOnce(vk::ImageMemoryBarrier2<'_>)) {
    let chain = step.locations.map(LocChain::new);
    let mut info = chain.as_ref().map(LocChain::info);
    let mut barrier = image_barrier(image, aspect, step);
    if let Some(info) = info.as_mut() {
        barrier = barrier.push_next(info);
    }
    record(barrier);
}

pub fn record_step(cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, step: ImgStep) {
    with_image_barrier(image, aspect, step, |barrier| unsafe {
        ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&[barrier]));
    });
}

pub fn record_steps(cb: vk::CommandBuffer, steps: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
    match steps {
        [] => return,
        [(image, aspect, step)] => return record_step(cb, *image, *aspect, *step),
        _ => {}
    }
    let chains: Vec<_> = if steps.iter().any(|(.., step)| step.locations.is_some()) {
        steps.iter().map(|(.., step)| step.locations.map(LocChain::new)).collect()
    } else {
        Vec::new()
    };
    let mut infos: Vec<_> = chains.iter().map(|c| c.as_ref().map(LocChain::info)).collect();
    let mut slots = infos.iter_mut();
    let barriers: Vec<_> = steps.iter().map(|&(image, aspect, step)| {
        let barrier = image_barrier(image, aspect, step);
        match slots.next() {
            Some(Some(info)) => barrier.push_next(info),
            _ => barrier,
        }
    }).collect();
    unsafe { ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers)) };
}

pub struct VkRecorder<P: PicturePolicy = PicturesOff, F: WriterFence = ()> {
    pub(super) writer_fence: F,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    open: bool,
    /// A command buffer was submitted before this one: its first command is a barrier.
    submitted: bool,
    #[cfg(test)]
    fail_next_cp_wait: bool,
    #[cfg(test)]
    draw_recording_fault: Option<(&'static str, vk::Result)>,
    hazards: Hazards,
    images: HashMap<vk::Image, TrackedImage>,
    /// Multisampled depth contents and the sample locations that go with their layout.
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
    recording_epoch: u64,
    /// The GPU refusal ring (`ring.rs`): reset in the frame's first command buffer, read after the final fence.
    ring: Ring,
    picture_descriptors: P::Ring,
    #[cfg(test)]
    picture_wait_error: Option<vk::Result>,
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
    replay_binds: Option<super::super::images::sparse::host::ReplayBind>,
    waited_bind: u64,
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

#[inline(always)]
fn decide_picture_fence<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, waited: Result<(), vk::Result>,
) -> Result<(), &'static str> {
    match waited {
        Ok(()) => rdna::decide!(P, evaluation, "image.picture.intermediate_fence.completed", Ok(())),
        Err(error) => {
            crate::error!("native issue: the frame's work did not finish in 120 s: {error}");
            // A loop that never ends is the driver's device loss.
            rdna::decide!(P, evaluation, "image.picture.intermediate_fence.failed",
                Err(wait_stop(error, super::super::hostlife::device_lost)))
        }
    }
}

#[inline(always)]
fn take_picture_fence<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, waited: Result<(), vk::Result>,
) -> Result<(), &'static str> {
    let waited = decide_picture_fence(evaluation, waited);
    rdna::consume_decision!(P, evaluation, "image.picture.intermediate_fence.consume", waited)
}

// SAFETY: the mapped pointer is the recorder's own staging memory; the walk is the only user.
unsafe impl<P: PicturePolicy, F: WriterFence> Send for VkRecorder<P, F> {}

impl VkRecorder {
    pub fn new(runs: Vec<(vk::Buffer, u64, u64)>, written: Arc<Written>) -> Result<Self, String> {
        Self::with_pictures(runs, written)
    }
}

#[cfg(test)]
impl VkRecorder<super::super::prtpics::policy::Record> {
    pub(in crate::gpu::native_frame) fn set_test_picture_descriptors(&mut self, ring: super::super::prtpics::descriptor::Ring) {
        self.picture_descriptors.install_test_ring(ring);
    }

    pub(in crate::gpu::native_frame) fn fail_next_picture_wait(&mut self) {
        self.picture_wait_error = Some(vk::Result::TIMEOUT);
    }
}

impl<P: PicturePolicy> VkRecorder<P> {
    pub(in crate::gpu::native_frame) fn with_pictures(runs: Vec<(vk::Buffer, u64, u64)>, written: Arc<Written>) -> Result<Self, String> {
        Self::with_writer_fences_and_queue(runs, written, None)
    }

    pub(in crate::gpu::native_frame) fn with_pictures_and_queue(
        runs: Vec<(vk::Buffer, u64, u64)>, written: Arc<Written>, queue: Option<&mut Evaluation<'_, On>>,
    ) -> Result<Self, String> {
        Self::with_writer_fences_and_queue(runs, written, queue)
    }
}

impl<P: PicturePolicy, F: WriterFence> VkRecorder<P, F> {
    pub(in crate::gpu::native_frame) fn with_writer_fences(runs: Vec<(vk::Buffer, u64, u64)>, written: Arc<Written>) -> Result<Self, String> {
        Self::with_writer_fences_and_queue(runs, written, None)
    }

    pub(in crate::gpu::native_frame) fn with_writer_fences_and_queue(
        runs: Vec<(vk::Buffer, u64, u64)>, written: Arc<Written>,
        queue: Option<&mut rdna::seal::Evaluation<'_, rdna::seal::On>>,
    ) -> Result<Self, String> {
        let c = ctx();
        unsafe {
            let pool = c
                .device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(vk_lost("vkCreateCommandPool"))
                .map_err(|e| format!("recorder command pool: {e}"))?;
            if let Some(queue) = queue {
                // This CP command pool accepted the queue chosen at device initialization.
                let _ = crate::gpu::vk::adopt_cp_queue_family(Ok(c.queue_family), queue);
            }
            let cmd = match c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(vk_lost("vkAllocateCommandBuffers")) {
                Ok(v) => v[0],
                Err(e) => {
                    c.device.destroy_command_pool(pool, None);
                    return Err(format!("recorder command buffer: {e}"));
                }
            };
            let fence = match c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")) {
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
            Ok(VkRecorder { writer_fence: F::default(), pool, cmd, fence, open: false, submitted: false, #[cfg(test)] fail_next_cp_wait: false, hazards: Hazards::default(), images: HashMap::new(), locs: DepthLocations::default(), watched: Watched::default(), runs, written, dirty: RangeSet::default(), staging: None, submits: 0, recording_epoch: 0, ring, picture_descriptors: Default::default(), ring_reset: true, unb: Unbounded::default(), all_dirty: false, all_written: false, snaps: None, gpu: None,
                replay_binds: None, waited_bind: 0,
                #[cfg(test)]
                picture_wait_error: None,
                #[cfg(test)]
                draw_recording_fault: None,
            })
        }
    }

    pub(super) fn set_replay_binds(&mut self, binds: super::super::images::sparse::host::ReplayBind) {
        self.replay_binds = Some(binds);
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

    pub(in crate::gpu::native_frame) fn reset_picture_descriptors(&mut self) {
        P::reset_ring(&mut self.picture_descriptors, self.ring.address());
    }

    pub(super) fn note_picture_setup(&self, frame: &mut P::Frame) {
        P::note_setup(frame, &self.picture_descriptors);
    }

    pub(in crate::gpu::native_frame) fn picture_descriptors(&mut self) -> Option<&mut super::super::prtpics::descriptor::Ring> {
        P::ring_mut(&mut self.picture_descriptors)
    }

    /// The guest ranges written since the last call (and forgets them).
    pub fn take_dirty(&mut self) -> RangeSet {
        self.all_dirty = false;
        std::mem::take(&mut self.dirty)
    }

    pub(super) fn picture_range_timing(&self, base: u64, bytes: u64) -> super::super::prtpics::ReferenceTiming {
        picture_range_timing(&self.dirty, self.all_dirty, base, bytes)
    }

    fn begin(&mut self) {
        if self.open {
            return;
        }
        let c = ctx();
        unsafe {
            c.device.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).expect("vkBeginCommandBuffer");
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

    fn use_image(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, intent: ImageIntent) {
        match self.plan_image(image, aspect, u, intent) {
            Steps::None => {}
            Steps::One(s) => record_step(self.cmd, image, aspect, s),
            steps @ Steps::Split(_) => {
                let mut list = Vec::new();
                steps.append(&mut list, image, aspect);
                record_steps(self.cmd, &list);
            }
        }
    }

    fn plan_image(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, intent: ImageIntent) -> Steps {
        self.begin();
        self.after_unbounded_write();
        if self.unb.take_read_for(u) {
            self.memory_barrier();
            self.hazards.reset();
        }
        let tracked = self.images.entry(image).or_insert_with(|| TrackedImage::new(ImgState { layout: vk::ImageLayout::UNDEFINED, last: None }));
        let step = tracked.use_as(u, aspect, intent);
        let layout = tracked.state.layout;
        self.hazards.note_image(u);
        note_layout(image, layout);
        self.watched.note(image, aspect, layout);
        self.locs.steps(image, aspect, step, intent.initialization())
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

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn fail_next_cp_wait(&mut self) {
        self.fail_next_cp_wait = true;
    }

    pub(in crate::gpu::native_frame) fn submit_wait_observed(
        &mut self,
    ) -> (Result<(), &'static str>, super::allwhy::what_if::wifcomp::NativePredicate) {
        super::allwhy::what_if::wifcomp::NativePredicate::evaluate(|| self.submit_wait())
    }

    pub(super) fn submit_wait_draw_observed<Q: EvaluationPolicy>(
        &mut self, scope: &mut Scope, visits: Option<&mut super::allwhy::what_if::wifimg::Visits>,
        evaluation: &mut Evaluation<'_, Q>,
    ) -> (Result<(), &'static str>, super::allwhy::what_if::wifcomp::NativePredicate) {
        super::allwhy::what_if::wifcomp::NativePredicate::evaluate(|| {
            match visits {
                Some(visits) => self.adopt_fence::<what_if::On, Q, true>(Some(scope), Some(visits), evaluation),
                None => self.adopt_fence::<what_if::On, Q, false>(Some(scope), None, evaluation),
            }
        })
    }

    /// Submits everything recorded and waits for it.
    pub fn submit_wait(&mut self) -> Result<(), &'static str> {
        self.submit_wait_evaluated(&mut Evaluation::off())
    }

    pub(in crate::gpu::native_frame) fn submit_wait_with_draw_seal<W: what_if::Policy>(
        &mut self, scope: Option<&mut Scope>,
    ) -> Result<(), &'static str> {
        self.adopt_fence::<W, _, false>(scope, None, &mut Evaluation::off())
    }

    pub(in crate::gpu::native_frame) fn submit_wait_with_image_seal(
        &mut self, visits: &mut super::allwhy::what_if::wifimg::Visits,
    ) -> Result<(), &'static str> {
        self.adopt_fence::<what_if::Off, _, true>(None, Some(visits), &mut Evaluation::off())
    }

    pub(in crate::gpu::native_frame) fn submit_wait_evaluated<Q: EvaluationPolicy>(
        &mut self, evaluation: &mut Evaluation<'_, Q>,
    ) -> Result<(), &'static str> {
        self.adopt_fence::<what_if::Off, Q, false>(None, None, evaluation)
    }

    fn adopt_fence<W: what_if::Policy, Q: EvaluationPolicy, const IMAGE_SEAL: bool>(
        &mut self, scope: Option<&mut Scope>,
        visits: Option<&mut super::allwhy::what_if::wifimg::Visits>, evaluation: &mut Evaluation<'_, Q>,
    ) -> Result<(), &'static str> {
        let result = self.decide_fence::<W, Q, IMAGE_SEAL>(scope, visits, evaluation);
        rdna::consume_decision!(Q, evaluation, "wifcomp.fixcompc.fence.use", result)
    }

    fn decide_fence<W: what_if::Policy, Q: EvaluationPolicy, const IMAGE_SEAL: bool>(
        &mut self, mut scope: Option<&mut Scope>,
        visits: Option<&mut super::allwhy::what_if::wifimg::Visits>, evaluation: &mut Evaluation<'_, Q>,
    ) -> Result<(), &'static str> {
        self.begin();
        let c = ctx();
        let offer = if W::ENABLED && scope.is_some() { draw_recording_device_offer(c) } else { 0 };
        // The ring's shader writes are visible to the host once this submit's fence is waited for.
        self.ring.to_host(self.cmd);
        if let Some(g) = self.gpu.as_mut() {
            g.on_end(self.cmd);
        }
        unsafe {
            #[cfg(test)]
            let injected_end = vk_test_failure(VkTestCall::CpEndCommand).or_else(|| self.draw_recording_fault("vkEndCommandBuffer"));
            #[cfg(not(test))]
            let injected_end: Option<vk::Result> = None;
            let ended = if let Some(error) = injected_end {
                Err(error)
            } else {
                c.device.end_command_buffer(self.cmd).map_err(vk_lost("vkEndCommandBuffer"))
            };
            let adopted = if W::ENABLED && let Some(mut evaluation) = scope.as_deref_mut().and_then(|scope| {
                scope.draw_batch_result("vkEndCommandBuffer", ended, self.recording_epoch, offer)
            })
            {
                draw::adopt_end_recording_result(&mut evaluation, ended)
            } else {
                draw::adopt_end_recording_result(&mut rdna::seal::Evaluation::off(), ended)
            };
            if let Err(reason) = adopted {
                self.writer_fence.finish(false);
                return rdna::decide!(Q, evaluation, "wifcomp.fixcompc.fence.end_failed", Err(reason));
            }
            self.open = false;
            let api = || c.device.reset_fences(&[self.fence]).map_err(vk_lost("vkResetFences"));
            #[cfg(test)]
            let api = || vk_test_failure(VkTestCall::CpResetFence).map_or_else(api, Err);
            if let Err(e) = api() {
                crate::error!("native issue: vkResetFences: {e}");
                self.writer_fence.finish(false);
                return rdna::decide!(Q, evaluation, "wifcomp.fixcompc.fence.reset_fence_failed", Err("vk_submit_failed"));
            }
            let dependency = match &self.replay_binds {
                Some(binds) => match binds.wait_after(self.waited_bind) {
                    Ok(wait) => wait,
                    Err(reason) => {
                        self.writer_fence.finish(false);
                        return Err(reason);
                    }
                },
                None => None,
            };
            #[cfg(test)]
            let injected_submit = vk_test_failure(VkTestCall::CpSubmit).or_else(|| self.draw_recording_fault("vkQueueSubmit2"));
            #[cfg(not(test))]
            let injected_submit: Option<vk::Result> = None;
            let submitted = if let Some(error) = injected_submit {
                Err(error)
            } else {
                match dependency {
                Some((semaphore, value)) => {
                    // Vulkan Sparse Resources: "sparse binding operations are not automatically ordered against command buffer execution, even within a single queue."
                    let wait = vk::SemaphoreSubmitInfo::default().semaphore(semaphore).value(value)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                    c.submit_cmds_with_waits_typed(&[self.cmd], &[wait], &[], self.fence)
                }
                None => c.submit_typed(self.cmd, &[], &[], self.fence),
            }
            };
            let adopted = if W::ENABLED && let Some(mut evaluation) = scope.as_deref_mut().and_then(|scope| {
                scope.draw_batch_result("vkQueueSubmit2", submitted, self.recording_epoch, offer)
            })
            {
                draw::adopt_queue_submit_result(&mut evaluation, submitted, super::super::hostlife::device_lost)
            } else {
                draw::adopt_queue_submit_result(&mut rdna::seal::Evaluation::off(), submitted, super::super::hostlife::device_lost)
            };
            if let Err(reason) = adopted {
                self.writer_fence.finish(false);
                return rdna::decide!(Q, evaluation, "wifcomp.fixcompc.fence.submit_failed", Err(reason));
            }
            if let Some((_, value)) = dependency {
                self.waited_bind = value;
            }
            self.submits += 1;
            self.recording_epoch = self.recording_epoch.wrapping_add(1);
            self.submitted = true;
            let result = c.device.wait_for_fences(&[self.fence], true, 120_000_000_000).map_err(vk_lost("vkWaitForFences"));
            // Keep fixture resources valid: the real wait runs before the
            // one-shot fault is injected at the Vulkan return boundary.
            #[cfg(test)]
            let result = if std::mem::take(&mut self.fail_next_cp_wait) {
                result.and(Err(vk::Result::TIMEOUT))
            } else {
                result
            };
            #[cfg(test)]
            let result = parity_fence::maybe_timeout(&c.device, result);
            #[cfg(test)]
            let result = result.and_then(|()| self.picture_wait_error.take().map_or(Ok(()), Err));
            let mut visits = visits;
            let mut receipt = None;
            let waited = if IMAGE_SEAL {
                let visits = visits.as_deref_mut().expect("enabled picture fence seal");
                if let Some(mut input) = visits.intermediate_picture_wait_input(super::super::resolve::PICTURE_INTERMEDIATE_ROW) {
                    input.class = "intermediate_fence";
                    let mut batch = rdna::seal::WitnessBatch::default();
                    let waited = take_picture_fence(
                        &mut rdna::seal::Evaluation::<rdna::seal::On>::begin(&mut batch, || input), result,
                    );
                    receipt = Some(batch);
                    waited
                } else {
                    take_picture_fence(&mut rdna::seal::Evaluation::<rdna::seal::Off>::off(), result)
                }
            } else {
                take_picture_fence(&mut rdna::seal::Evaluation::<rdna::seal::Off>::off(), result)
            };
            if IMAGE_SEAL && let Some(batch) = receipt {
                visits.as_deref_mut().expect("enabled picture fence seal").push_image_batch(batch);
            }
            self.writer_fence.finish(waited.is_ok());
            if let Err(reason) = waited {
                return rdna::decide!(Q, evaluation, "wifcomp.fixcompc.fence.wait_failed", Err(reason));
            }
            if IMAGE_SEAL {
                if let Some(ring) = P::ring_mut(&mut self.picture_descriptors) {
                    ring.drain_after_fence_observed(visits.expect("enabled picture fence seal"), self.recording_epoch);
                }
            } else {
                P::drain(&mut self.picture_descriptors);
            }
            if let Some(g) = self.gpu.as_mut() {
                g.after_wait();
            }
            let api = || c.device.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()).map_err(vk_lost("vkResetCommandBuffer"));
            #[cfg(test)]
            let api = || vk_test_failure(VkTestCall::CpResetCommand).map_or_else(api, Err);
            if let Err(e) = api() {
                crate::error!("native issue: vkResetCommandBuffer: {e}");
                return rdna::decide!(Q, evaluation, "wifcomp.fixcompc.fence.reset_command_failed", Err("vk_submit_failed"));
            }
        }
        rdna::decide!(Q, evaluation, "wifcomp.fixcompc.fence.complete", Ok(()))
    }

    #[inline(always)]
    pub(super) fn cp_transfer_with<Q: seal::TracePolicy>(
        &mut self, dst: BufRef, command: CpTransfer<'_>, trace: &mut seal::Trace<'_, Q>,
    ) -> Result<(), &'static str> {
        let command = self.prepare_cp_transfer(dst, command, trace);
        let evaluation = &mut trace.entry(&seal::CP_RECORD, || self.write_epoch());
        let recorded = self.decide_cp_record(dst, command, evaluation);
        rdna::consume_decision!(Q, evaluation, "wifcomp.fixcompc.cp_record.use", recorded)
    }

    #[inline(always)]
    fn prepare_cp_transfer<'a, Q: seal::TracePolicy>(
        &self, dst: BufRef, command: CpTransfer<'a>, trace: &mut seal::Trace<'_, Q>,
    ) -> Result<Option<CpTransfer<'a>>, &'static str> {
        match command {
            CpTransfer::Write(words) => {
                if words.is_empty() {
                    return Ok(None);
                }
                if !write_alignment_with(dst, words, &mut trace.entry(&seal::WRITE_ALIGNMENT, || self.write_epoch())) {
                    return Err(CP_UNALIGNED);
                }
            }
            CpTransfer::Copy(src) => {
                if !copy_length_with(src, dst, &mut trace.entry(&seal::COPY_LENGTH, || self.write_epoch())) {
                    return Err("cp_copy_length");
                }
                if !copy_source_alignment_with(src.offset, &mut trace.entry(&seal::COPY_SOURCE_ALIGNMENT, || self.write_epoch()))
                    || !copy_destination_alignment_with(dst.offset, &mut trace.entry(&seal::COPY_DESTINATION_ALIGNMENT, || self.write_epoch()))
                    || !copy_length_alignment_with(src.len, &mut trace.entry(&seal::COPY_LENGTH_ALIGNMENT, || self.write_epoch()))
                {
                    return Err(CP_UNALIGNED);
                }
                if !copy_overlap_with(src, dst, &mut trace.entry(&seal::COPY_OVERLAP, || self.write_epoch())) {
                    return Err("cp_copy_overlap");
                }
            }
            CpTransfer::Fill(_) => {
                if !fill_zero_with(dst.len, &mut trace.entry(&seal::FILL_ZERO, || self.write_epoch())) {
                    return Ok(None);
                }
                // VUID-vkCmdFillBuffer-dstOffset-00025 and size-00028:
                // dstOffset and an explicit size must be multiples of 4.
                if !fill_alignment_with(dst, &mut trace.entry(&seal::FILL_ALIGNMENT, || self.write_epoch())) {
                    return Err(CP_UNALIGNED);
                }
                let value = fill_word_with(command, &mut trace.entry(&seal::FILL_WORD, || self.write_epoch()))
                    .expect("the accepted command is a fill");
                return Ok(Some(CpTransfer::Fill(value)));
            }
        }
        Ok(Some(command))
    }

    #[inline(always)]
    fn decide_cp_record<Q: EvaluationPolicy>(
        &mut self, dst: BufRef, command: Result<Option<CpTransfer<'_>>, &'static str>, evaluation: &mut Evaluation<'_, Q>,
    ) -> Result<(), &'static str> {
        let command = match command {
            Ok(Some(command)) => command,
            Ok(None) => return rdna::decide!(Q, evaluation, "wifcomp.fixcompc.cp_record.empty", Ok(())),
            Err(name) => return rdna::decide!(Q, evaluation, "wifcomp.fixcompc.cp_record.refused", Err(name)),
        };
        match command {
            CpTransfer::Write(words) => {
                self.buffer_use(dst, Use::TransferDst);
                let c = ctx();
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                for (k, chunk) in bytes.chunks(65536).enumerate() {
                    unsafe { c.device.cmd_update_buffer(self.cmd, dst.buffer, dst.offset + 65536 * k as u64, chunk) };
                }
            }
            CpTransfer::Copy(src) => {
                self.buffer_use(src, Use::TransferSrc);
                self.buffer_use(dst, Use::TransferDst);
                let c = ctx();
                unsafe { c.device.cmd_copy_buffer(self.cmd, src.buffer, dst.buffer, &[vk::BufferCopy { src_offset: src.offset, dst_offset: dst.offset, size: src.len }]) };
            }
            CpTransfer::Fill(value) => {
                self.buffer_use(dst, Use::TransferDst);
                let c = ctx();
                unsafe { c.device.cmd_fill_buffer(self.cmd, dst.buffer, dst.offset, dst.len, value) };
            }
        }
        rdna::decide!(Q, evaluation, "wifcomp.fixcompc.cp_record.accepted", Ok(()))
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn fail_next_draw_recording(&mut self, api: &'static str, error: vk::Result) {
        self.draw_recording_fault = Some((api, error));
    }

    #[cfg(test)]
    fn draw_recording_fault(&mut self, api: &str) -> Option<vk::Result> {
        if self.draw_recording_fault.is_some_and(|(name, _)| name == api) {
            self.draw_recording_fault.take().map(|(_, error)| error)
        } else {
            None
        }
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

fn draw_recording_device_offer(c: &crate::gpu::vk::Ctx) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hash = std::hash::DefaultHasher::new();
    c.device_digest.hash(&mut hash);
    c.queue_family.hash(&mut hash);
    hash.finish()
}

impl<P: PicturePolicy, F: WriterFence> Drop for VkRecorder<P, F> {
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

#[cfg(test)]
#[test]
fn fixrsparse_empty_strict_frame_keeps_its_submission_count() {
    let _device = crate::mem::test_state::DEVICE.lock();
    use super::super::images::sparse::host::ReplayBind;

    let _stream = super::super::bindless::one_stream();
    if crate::gpu::vk::init().is_err() {
        return;
    }
    let run = |binds| {
        let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        if let Some(binds) = binds {
            recorder.set_replay_binds(binds);
        }
        recorder.submit_wait().unwrap();
        (recorder.submits, recorder.waited_bind)
    };
    assert_eq!(run(None), (1, 0));
    assert_eq!(run(Some(ReplayBind::default())), (1, 0));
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

fn picture_range_timing(dirty: &RangeSet, unbounded: bool, base: u64, bytes: u64) -> super::super::prtpics::ReferenceTiming {
    use super::super::prtpics::ReferenceTiming;
    match (dirty.overlaps(base, base.saturating_add(bytes)), unbounded) {
        (false, _) => ReferenceTiming::FrameStart,
        (true, false) => ReferenceTiming::BeforeWrite,
        (true, true) => ReferenceTiming::Unproven,
    }
}

#[derive(Clone, Copy)]
pub(super) enum CpTransfer<'a> {
    Write(&'a [u32]),
    Copy(BufRef),
    Fill(u32),
}

/// The native CP recorder requires dword geometry. Vulkan requires that
/// alignment for vkCmdUpdateBuffer and vkCmdFillBuffer.
pub(super) const CP_UNALIGNED: &str = "cp_unaligned";

#[inline(always)]
pub(super) fn cp_dword_aligned(byte_offset_or_len: u64) -> bool {
    byte_offset_or_len % 4 == 0
}

#[inline(always)]
pub(super) fn cp_fill_empty(len: u64) -> bool {
    len == 0
}

#[inline(always)]
pub(super) fn cp_fill_aligned(offset: u64, len: u64) -> bool {
    cp_dword_aligned(offset) && cp_dword_aligned(len)
}

#[inline(always)]
pub(super) fn cp_write_fits(offset: u64, len: u64, words: usize) -> bool {
    cp_dword_aligned(offset) && len == 4 * words as u64
}

#[inline(always)]
pub(super) fn cp_copy_length(src: u64, dst: u64) -> bool {
    src == dst && src != 0
}

#[inline(always)]
pub(super) fn cp_copy_overlaps(src: BufRef, dst: BufRef) -> bool {
    // VUID-vkCmdCopyBuffer-pRegions-00117: each accessed location "must not
    // be accessed by both a source region and a destination region".
    src.buffer == dst.buffer && src.offset < dst.offset + dst.len && dst.offset < src.offset + src.len
}


#[inline(always)]
fn write_alignment_with<P: EvaluationPolicy>(dst: BufRef, words: &[u32], evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_write_alignment(dst, words, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.write_alignment.use", result)
}

#[inline(always)]
fn decide_write_alignment<P: EvaluationPolicy>(dst: BufRef, words: &[u32], evaluation: &mut Evaluation<'_, P>) -> bool {
    if cp_write_fits(dst.offset, dst.len, words.len()) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.write_alignment.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.write_alignment.refused", false)
}

#[inline(always)]
fn copy_length_with<P: EvaluationPolicy>(src: BufRef, dst: BufRef, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_copy_length(src, dst, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.copy_length.use", result)
}

#[inline(always)]
fn decide_copy_length<P: EvaluationPolicy>(src: BufRef, dst: BufRef, evaluation: &mut Evaluation<'_, P>) -> bool {
    if cp_copy_length(src.len, dst.len) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_length.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_length.refused", false)
}

#[inline(always)]
fn copy_source_alignment_with<P: EvaluationPolicy>(value: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_copy_source_alignment(value, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.copy_source_alignment.use", result)
}

#[inline(always)]
fn decide_copy_source_alignment<P: EvaluationPolicy>(value: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if cp_dword_aligned(value) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_source_alignment.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_source_alignment.refused", false)
}

#[inline(always)]
fn copy_destination_alignment_with<P: EvaluationPolicy>(value: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_copy_destination_alignment(value, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.copy_destination_alignment.use", result)
}

#[inline(always)]
fn decide_copy_destination_alignment<P: EvaluationPolicy>(value: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if cp_dword_aligned(value) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_destination_alignment.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_destination_alignment.refused", false)
}

#[inline(always)]
fn copy_length_alignment_with<P: EvaluationPolicy>(value: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_copy_length_alignment(value, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.copy_length_alignment.use", result)
}

#[inline(always)]
fn decide_copy_length_alignment<P: EvaluationPolicy>(value: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if cp_dword_aligned(value) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_length_alignment.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_length_alignment.refused", false)
}

#[inline(always)]
fn copy_overlap_with<P: EvaluationPolicy>(src: BufRef, dst: BufRef, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_copy_overlap(src, dst, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.copy_overlap.use", result)
}

#[inline(always)]
fn decide_copy_overlap<P: EvaluationPolicy>(src: BufRef, dst: BufRef, evaluation: &mut Evaluation<'_, P>) -> bool {
    if !cp_copy_overlaps(src, dst) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_overlap.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_overlap.refused", false)
}

#[inline(always)]
fn fill_zero_with<P: EvaluationPolicy>(len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_fill_zero(len, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.fill_zero.use", result)
}

#[inline(always)]
fn decide_fill_zero<P: EvaluationPolicy>(len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if !cp_fill_empty(len) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.fill_zero.nonempty", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.fill_zero.empty", false)
}

#[inline(always)]
fn fill_alignment_with<P: EvaluationPolicy>(dst: BufRef, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_fill_alignment(dst, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.fill_alignment.use", result)
}

#[inline(always)]
fn decide_fill_alignment<P: EvaluationPolicy>(dst: BufRef, evaluation: &mut Evaluation<'_, P>) -> bool {
    if cp_fill_aligned(dst.offset, dst.len) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.fill_alignment.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.fill_alignment.refused", false)
}

#[inline(always)]
pub(super) fn fill_word_with<P: EvaluationPolicy>(command: CpTransfer<'_>, evaluation: &mut Evaluation<'_, P>) -> Option<u32> {
    let result = decide_fill_word(command, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.fill_word.use", result)
}

#[inline(always)]
fn decide_fill_word<P: EvaluationPolicy>(command: CpTransfer<'_>, evaluation: &mut Evaluation<'_, P>) -> Option<u32> {
    match command {
        CpTransfer::Fill(value) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.fill_word.uint32", Some(value)),
        CpTransfer::Write(_) | CpTransfer::Copy(_) => None,
    }
}

impl<P: PicturePolicy, F: WriterFence> Recorder for VkRecorder<P, F> {
    fn writer_log(&self) -> Option<&super::allwhy::writer_log::WriterFences> {
        self.writer_fence.writer_log()
    }

    fn what_if_transfer_cmd(&self) -> Option<vk::CommandBuffer> {
        // Only queried outside rendering, after the caller has closed the
        // preceding draw. Never open or submit a canonical recording here.
        self.open.then_some(self.cmd)
    }

    fn frame_start_snapshot(&mut self, base: u64, image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags, width: u32, height: u32, levels: u32, layers: u32) {
        if !self.snaps.as_ref().is_some_and(|s| s.bases.contains(&base)) {
            return;
        }
        let Some((copy_aspect, tb)) = super::super::images::format_table::snapshot_plane(format) else { return };
        if !aspect.contains(copy_aspect) {
            return;
        }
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
        self.recording_epoch
    }

    fn graphics_utility_cmd(&mut self) -> vk::CommandBuffer {
        self.recording_epoch = self.recording_epoch.wrapping_add(1);
        self.cmd()
    }

    fn picture_resolve_jobs(&self) -> Option<usize> {
        P::ring(&self.picture_descriptors).map(|ring| ring.job_limit())
    }

    fn begin_picture_resolve(&mut self) -> Result<u64, &'static str> {
        P::ring_mut(&mut self.picture_descriptors).expect("enabled picture resolver").begin_batch()
    }

    fn begin_picture_resolve_sealed(
        &mut self, visits: &mut super::allwhy::what_if::wifimg::Visits,
    ) -> Result<u64, &'static str> {
        P::ring_mut(&mut self.picture_descriptors).expect("enabled picture resolver").begin_batch_observed(visits)
    }

    fn wait_picture_resolve(&mut self) -> Result<(), &'static str> {
        self.submit_wait()
    }

    fn wait_picture_resolve_sealed(
        &mut self, visits: &mut super::allwhy::what_if::wifimg::Visits,
    ) -> Result<(), &'static str> {
        self.submit_wait_with_image_seal(visits)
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
        let mut steps = Vec::with_capacity(moved.len());
        for &(image, aspect, new) in &moved {
            let old = self.images.get(&image).map_or(vk::ImageLayout::UNDEFINED, |s| s.state.layout);
            let step = ImgStep { old, new, after_write: true, locations: None, range: Subresources::WHOLE };
            self.locs.steps(image, aspect, Some(step), None).append(&mut steps, image, aspect);
        }
        record_steps(self.cmd, &steps);
        for &(image, aspect, new) in &moved {
            self.images.insert(image, TrackedImage::new(ImgState { layout: new, last: Some(Use::Write) }));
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
        self.use_image(image, aspect, u, ImageIntent::Preserve);
    }

    fn image_uses(&mut self, uses: &[ImageUse]) {
        let mut steps = Vec::new();
        for &ImageUse { image, aspect, usage, intent } in uses {
            self.plan_image(image, aspect, usage, intent).append(&mut steps, image, aspect);
        }
        record_steps(self.cmd, &steps);
    }

    fn image_initialize(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, init: Initialize) {
        self.use_image(image, aspect, Use::TransferDst, ImageIntent::Initialize(init));
    }

    fn depth_attachment_clear(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        self.use_image(image, aspect, u, ImageIntent::AttachmentClear);
    }

    fn depth_image_created(&mut self, image: vk::Image, range: Subresources, compatible: bool, initial: Option<Held>) {
        self.images.remove(&image);
        self.watched.forget(image);
        self.locs.register(image, range, compatible, initial);
    }

    fn depth_image_initial(&self, image: vk::Image) -> Option<Held> {
        self.locs.initial(image)
    }

    fn depth_copy_locations_offered(&self, image: vk::Image, caps: crate::gpu::native_pass::direct::device::Capabilities) -> bool {
        self.locs.copy_locations_offered(image, caps)
    }

    fn depth_pattern_check(&self, image: vk::Image, range: Subresources, pattern: Held, evidence: ClearEvidence) -> Result<Option<f32>, &'static str> {
        self.locs.check(image, range, pattern, evidence)
    }

    fn depth_image_cleared(&mut self, image: vk::Image, init: Initialize, depth: Option<f32>) {
        self.locs.cleared(image, init, depth);
    }

    fn depth_image_rendered(&mut self, image: vk::Image, range: Subresources, pattern: Held, written: vk::ImageAspectFlags) {
        self.locs.rendered(image, range, pattern, written);
    }

    fn depth_image_copied(&mut self, src: vk::Image, dst: vk::Image, range: Subresources) {
        self.locs.copied(src, dst, range);
    }

    fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> {
        self.cp_transfer_with(dst, CpTransfer::Write(words), &mut seal::Trace::off(&mut ()))
    }

    fn cp_copy(&mut self, src: BufRef, dst: BufRef) -> Result<(), &'static str> {
        self.cp_transfer_with(dst, CpTransfer::Copy(src), &mut seal::Trace::off(&mut ()))
    }

    fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> {
        self.cp_transfer_with(dst, CpTransfer::Fill(value), &mut seal::Trace::off(&mut ()))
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

    #[test]
    fn recorder_serializes_the_old_ordered_locations_in_both_directions() {
        let standard = msaa::depth_pattern(4, &msaa::Locations::Standard).unwrap();
        let mut custom = standard;
        custom.2.swap(0, 1);
        let image = img(1);
        let aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let range = Subresources { mip: 0, levels: 1, layer: 0, layers: 1 };
        for (prior, requested) in [(standard, custom), (custom, standard)] {
            let mut book = DepthLocations::default();
            book.register(image, range, true, Some(prior));
            book.rendered(image, range, prior, aspect);
            assert_eq!(book.check(image, range, requested, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
            let old = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            let (step, _) = ImageIntent::AttachmentClear.step(Some(ImgState { layout: old, last: Some(Use::TransferDst) }), Use::Depth { write: true }, aspect);
            let Steps::One(s) = book.steps(image, aspect, step, None) else { panic!("uniform range") };
            with_image_barrier(image, aspect, s, |barrier| {
                assert_eq!(barrier.old_layout, old);
                assert_eq!(barrier.subresource_range.aspect_mask, aspect);
                assert!(!barrier.p_next.is_null());
                let locations = unsafe { &*barrier.p_next.cast::<vk::SampleLocationsInfoEXT>() };
                assert_eq!(locations.sample_locations_count, 4);
                let actual = unsafe { std::slice::from_raw_parts(locations.p_sample_locations, 4) };
                let (expected, _) = msaa::vulkan_locations(4, false, &prior.2);
                for (actual, expected) in actual.iter().zip(expected) {
                    assert_eq!((actual.x, actual.y), (expected.x, expected.y));
                }
            });
        }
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
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::TRANSFER_DST_OPTIMAL, new: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, after_write: true, locations: None, range: Subresources::WHOLE }));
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
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::UNDEFINED, new: vk::ImageLayout::TRANSFER_DST_OPTIMAL, after_write: false, locations: None, range: Subresources::WHOLE }));
        // Then sampled: the upload is a write the read waits for.
        let (s, st) = image_step(Some(st), Use::Read, C);
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::TRANSFER_DST_OPTIMAL, new: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, after_write: true, locations: None, range: Subresources::WHOLE }));
        // Sampled again: nothing.
        let (s, st) = image_step(Some(st), Use::Read, C);
        assert_eq!(s, None);
        // A storage write after reads: layout change, no write to see.
        let (s, st) = image_step(Some(st), Use::Write, C);
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, new: vk::ImageLayout::GENERAL, after_write: false, locations: None, range: Subresources::WHOLE }));
        // A second storage write in the same layout still waits for the first.
        let (s, st) = image_step(Some(st), Use::Write, C);
        assert_eq!(s, Some(ImgStep { old: vk::ImageLayout::GENERAL, new: vk::ImageLayout::GENERAL, after_write: true, locations: None, range: Subresources::WHOLE }));
        // Storage write then colour target: a layout change that waits.
        let (s, _) = image_step(Some(st), Use::Color, C);
        assert_eq!(s.map(|x| x.after_write), Some(true));
    }

    /// covcb2t2m3 R5: a depth attachment held in GENERAL (`ImageIntent::DepthGeneral`, another level of it is sampled): the first use changes the layout, a pass
    /// after a pass in the same layout still waits for the level the earlier one wrote (the plain depth-only rule would drop it), and the next use of another
    /// kind changes the layout back and waits. A plain depth image is unchanged (above).
    #[test]
    fn covcb2t2m3_a_general_depth_pass_after_a_general_depth_pass_keeps_its_step() {
        const D: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
        let write = Use::Depth { write: true };
        let g = vk::ImageLayout::GENERAL;
        let (first, st) = ImageIntent::DepthGeneral.step(None, write, D);
        assert_eq!(first, Some(ImgStep { old: vk::ImageLayout::UNDEFINED, new: g, after_write: false, locations: None, range: Subresources::WHOLE }));
        assert_eq!(st, ImgState { layout: g, last: Some(write) });
        let (second, st) = ImageIntent::DepthGeneral.step(Some(st), write, D);
        assert_eq!(second, Some(ImgStep { old: g, new: g, after_write: true, locations: None, range: Subresources::WHOLE }), "the same layout is no reason to drop it");
        let (back, _) = ImageIntent::Preserve.step(Some(st), write, D);
        assert_eq!(back.map(|x| (x.old, x.new, x.after_write)), Some((g, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, true)));
        // A plain depth pass after a plain depth pass is dropped, as before.
        let (_, d) = ImageIntent::Preserve.step(None, write, D);
        assert!(ImageIntent::Preserve.step(Some(d), write, D).0.is_none());
    }

    #[test]
    fn separate_color_passes_need_a_memory_dependency_without_a_layout_change() {
        const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        let (_, st) = image_step(None, Use::Color, C);
        let (step, st) = image_step(Some(st), Use::Color, C);
        let barrier = image_barrier(vk::Image::null(), C, step.expect("attachment store before next load"));
        use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
        assert_eq!((barrier.old_layout, barrier.new_layout), (L::COLOR_ATTACHMENT_OPTIMAL, L::COLOR_ATTACHMENT_OPTIMAL));
        assert_eq!((barrier.src_stage_mask, barrier.src_access_mask), (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE));
        assert_eq!((barrier.dst_stage_mask, barrier.dst_access_mask), (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE));
        let (s, _) = image_step(Some(st), Use::Read, C);
        assert_eq!(s.map(|x| (x.old, x.new, x.after_write)), Some((vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, true)));
        let (_, d) = image_step(None, Use::Depth { write: true }, C);
        assert!(image_step(Some(d), Use::Depth { write: true }, C).0.is_none(), "unchanged depth-only rule");
        let (s, _) = image_step(Some(d), Use::Depth { write: false }, C);
        assert_eq!(s.map(|x| x.after_write), Some(true), "a depth test after depth writes");
    }

    #[test]
    fn color_attachment_dependencies_follow_touched_layers_and_consumer_access() {
        use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
        const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        let mut image = TrackedImage::new(ImgState { layout: L::UNDEFINED, last: None });
        let attachment = |first, count| ImageIntent::ColorAttachment { level: 0, first, count, general: false };
        let first = image.use_as(Use::Color, C, attachment(4, 2)).unwrap();
        assert_eq!((first.old, first.range, first.after_write), (L::UNDEFINED, Subresources::WHOLE, false));
        assert!(image.use_as(Use::Color, C, attachment(0, 2)).is_none(), "disjoint pass");
        assert!(image.use_as(Use::Color, C, attachment(2, 2)).is_none(), "adjacent pass");
        for layer in 0..6 {
            let step = image.use_as(Use::Color, C, attachment(layer, 1)).expect("a prior pass stored this layer");
            assert_eq!(step.range, Subresources { mip: 0, levels: 1, layer, layers: 1 });
            assert_eq!((step.old, step.new, step.after_write), (L::COLOR_ATTACHMENT_OPTIMAL, L::COLOR_ATTACHMENT_OPTIMAL, true));
        }
        assert!(image.use_as(Use::Color, C, attachment(7, 1)).is_none());
        for (usage, stage, access) in [
            (Use::Read, S::ALL_COMMANDS, A::SHADER_SAMPLED_READ | A::INPUT_ATTACHMENT_READ),
            (Use::TransferSrc, S::ALL_TRANSFER, A::TRANSFER_READ),
            (Use::TransferDst, S::ALL_TRANSFER, A::TRANSFER_WRITE),
            (Use::Write, S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
        ] {
            let (step, _) = image_step(Some(image.state), usage, C);
            let barrier = image_barrier(vk::Image::null(), C, step.unwrap());
            assert_eq!((barrier.src_stage_mask, barrier.src_access_mask), (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE));
            assert_eq!((barrier.dst_stage_mask, barrier.dst_access_mask), (stage, access));
        }
        for (producer, stage, access) in [
            (Use::Write, S::ALL_COMMANDS, A::MEMORY_WRITE),
            (Use::TransferDst, S::ALL_TRANSFER, A::TRANSFER_WRITE),
        ] {
            image.use_as(producer, C, ImageIntent::Preserve);
            let barrier = image_barrier(vk::Image::null(), C, image.use_as(Use::Color, C, attachment(4, 1)).unwrap());
            assert_eq!((barrier.src_stage_mask, barrier.src_access_mask), (stage, access));
            assert_eq!((barrier.dst_stage_mask, barrier.dst_access_mask), (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE));
            assert_eq!(barrier.subresource_range.layer_count, vk::REMAINING_ARRAY_LAYERS);
        }
        image.use_as(Use::Read, C, ImageIntent::Preserve).unwrap();
        assert!(image.use_as(Use::Read, C, ImageIntent::Preserve).is_none());
    }

    /// covcb2t2m2f R6: a colour pass whose image the draw also samples on other cells holds the image in GENERAL, and is never ordered away for
    /// being on other cells: the pass before wrote the cells it samples. Plain passes around it keep their steps as before.
    #[test]
    fn covcb2t2m2f_shared_step_never_dropped() {
        use vk::ImageLayout as L;
        const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        let mut image = TrackedImage::new(ImgState { layout: L::UNDEFINED, last: None });
        let at = |level, general| ImageIntent::ColorAttachment { level, first: 0, count: 1, general };
        let first = image.use_as(Use::Color, C, at(0, false)).unwrap();
        assert_eq!((first.old, first.new), (L::UNDEFINED, L::COLOR_ATTACHMENT_OPTIMAL));
        // Level 1 rendered from level 0, level 2 from level 1: a downsample chain.
        let s1 = image.use_as(Use::Color, C, at(1, true)).expect("level 0 was written by the pass before: its write is made visible");
        assert_eq!((s1.old, s1.new, s1.after_write, s1.range), (L::COLOR_ATTACHMENT_OPTIMAL, L::GENERAL, true, Subresources::WHOLE));
        let s2 = image.use_as(Use::Color, C, at(2, true)).expect("level 1 was written by the pass before");
        assert_eq!((s2.old, s2.new, s2.after_write), (L::GENERAL, L::GENERAL, true));
        // A plain pass on level 3 follows: the layout changes back, so its step stays though its cells are new.
        let s3 = image.use_as(Use::Color, C, at(3, false)).expect("GENERAL to the attachment layout");
        assert_eq!((s3.old, s3.new, s3.after_write), (L::GENERAL, L::COLOR_ATTACHMENT_OPTIMAL, true));
        // And plain passes on disjoint cells need none, as before.
        assert!(image.use_as(Use::Color, C, at(4, false)).is_none());
        assert!(image.use_as(Use::Color, C, at(5, false)).is_none());
        // The barrier's masks cover the fragment read and the attachment write: the all-commands dependency.
        let barrier = image_barrier(vk::Image::null(), C, s2);
        assert_eq!((barrier.old_layout, barrier.new_layout), (L::GENERAL, L::GENERAL));
        assert_eq!(barrier.dst_access_mask, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        assert_eq!(barrier.src_access_mask, vk::AccessFlags2::MEMORY_WRITE);
        // A read of the image after the shared pass moves it from GENERAL, after the write.
        let read = image.use_as(Use::Color, C, at(6, true)).unwrap();
        assert_eq!((read.old, read.new), (L::COLOR_ATTACHMENT_OPTIMAL, L::GENERAL));
        let r = image.use_as(Use::Read, C, ImageIntent::Preserve).unwrap();
        assert_eq!((r.old, r.new, r.after_write), (L::GENERAL, L::SHADER_READ_ONLY_OPTIMAL, true));
        // Must change nothing: no shared flag, no change: a plain pass over a fresh image.
        let mut plain = TrackedImage::new(ImgState { layout: L::UNDEFINED, last: None });
        plain.use_as(Use::Color, C, at(0, false)).unwrap();
        assert!(plain.use_as(Use::Color, C, at(1, false)).is_none());
        // A non-colour intent never takes the shared layout.
        let (step, after) = ImageIntent::Preserve.step(None, Use::Read, C);
        assert_eq!((step.unwrap().new, after.layout), (L::SHADER_READ_ONLY_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL));
    }

    /// covcb2t2m4: the attachments of the feedback loop on a device without `unifiedImageLayouts` are held in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT (Vulkan, Render Pass: "The
    /// corresponding attachment is in the ... layout" enables the loop). The colour pass is ordered as a shared one is (never dropped), the depth pass as the
    /// GENERAL depth pass is; `layout` names the held layout of every intent, which the key table is told; any other intent is unchanged.
    #[test]
    fn covcb2t2m4_loop_optimal_intents_hold_the_loop_layout() {
        use ash::vk::Handle;
        use vk::ImageLayout as L;
        const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        const D: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
        const LOOP: L = L::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        let lp = |level| ImageIntent::ColorLoopOptimal { level, first: 0, count: 1 };
        let mut image = TrackedImage::new(ImgState { layout: L::UNDEFINED, last: None });
        let first = image.use_as(Use::Color, C, lp(1)).unwrap();
        assert_eq!((first.old, first.new), (L::UNDEFINED, LOOP));
        // The same pass again: the cells restart and the step is kept (the pass before wrote the cell the next reads), the layout the same.
        let second = image.use_as(Use::Color, C, lp(1)).expect("never dropped");
        assert_eq!((second.old, second.new, second.after_write), (LOOP, LOOP, true));
        // A plain colour pass after it changes the layout back after the write; a read of the image goes to the read layout.
        let back = image.use_as(Use::Color, C, ImageIntent::ColorAttachment { level: 2, first: 0, count: 1, general: false }).unwrap();
        assert_eq!((back.old, back.new, back.after_write), (LOOP, L::COLOR_ATTACHMENT_OPTIMAL, true));
        // Depth: the first use changes the layout, the same layout again keeps its step, the plain depth intent changes it back and waits.
        let write = Use::Depth { write: true };
        let (first, st) = ImageIntent::DepthLoopOptimal.step(None, write, D);
        assert_eq!(first, Some(ImgStep { old: L::UNDEFINED, new: LOOP, after_write: false, locations: None, range: Subresources::WHOLE }));
        assert_eq!(st, ImgState { layout: LOOP, last: Some(write) });
        let (second, st) = ImageIntent::DepthLoopOptimal.step(Some(st), write, D);
        assert_eq!(second, Some(ImgStep { old: LOOP, new: LOOP, after_write: true, locations: None, range: Subresources::WHOLE }));
        let (back, _) = ImageIntent::Preserve.step(Some(st), write, D);
        assert_eq!(back.map(|x| (x.old, x.new, x.after_write)), Some((LOOP, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, true)));
        // `layout` of every intent: the held layouts, else `layout_of`.
        assert_eq!(lp(0).layout(Use::Color, C), LOOP);
        assert_eq!(ImageIntent::DepthLoopOptimal.layout(write, D), LOOP);
        assert_eq!(ImageIntent::DepthGeneral.layout(write, D), L::GENERAL);
        assert_eq!(ImageIntent::ColorAttachment { level: 0, first: 0, count: 1, general: true }.layout(Use::Color, C), L::GENERAL);
        assert_eq!(ImageIntent::ColorAttachment { level: 0, first: 0, count: 1, general: false }.layout(Use::Color, C), L::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(ImageIntent::Preserve.layout(Use::Read, C), L::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(ImageIntent::AttachmentClear.layout(write, D), L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        // The recorder's use of a colour attachment, made loop-optimal by `ImageUse::loop_optimal` after `shared`, and nothing else.
        let img = vk::Image::from_raw(7);
        let u = super::super::seam::ImageUse::color_level(img, 1, (0, 1));
        assert!(matches!(u.shared().loop_optimal().intent, ImageIntent::ColorLoopOptimal { level: 1, first: 0, count: 1 }));
        assert!(matches!(u.loop_optimal().intent, ImageIntent::ColorLoopOptimal { .. }), "a plain colour use takes it too");
        assert!(matches!(super::super::seam::ImageUse::new(img, C, Use::Read).loop_optimal().intent, ImageIntent::Preserve), "any other use is unchanged");
        assert!(matches!(super::super::seam::ImageUse::depth_loop_optimal(img, D).intent, ImageIntent::DepthLoopOptimal));
    }

    /// covcb2t2m R6/R7: the attachments of two levels of one chain are disjoint subresources (no step between them); a second pass over the
    /// same (level, layer) is ordered, and its step names that level.
    #[test]
    fn covcb2t2m_barrier_levels_disjoint() {
        use vk::ImageLayout as L;
        const C: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        let mut image = TrackedImage::new(ImgState { layout: L::UNDEFINED, last: None });
        let at = |level, first, count| ImageIntent::ColorAttachment { level, first, count, general: false };
        image.use_as(Use::Color, C, at(0, 0, 1)).unwrap();
        assert!(image.use_as(Use::Color, C, at(1, 0, 1)).is_none(), "level 1 layer 0 is no part of level 0 layer 0");
        assert!(image.use_as(Use::Color, C, at(2, 0, 1)).is_none(), "level 2 layer 0 is no part of the other two");
        let step = image.use_as(Use::Color, C, at(1, 0, 1)).expect("a prior pass stored level 1");
        assert_eq!(step.range, Subresources { mip: 1, levels: 1, layer: 0, layers: 1 });
        let step = image.use_as(Use::Color, C, at(0, 0, 1)).expect("a prior pass stored level 0");
        assert_eq!(step.range, Subresources { mip: 0, levels: 1, layer: 0, layers: 1 });
        // A level 0 pass of a layer past the first never meets a level 1 pass of the layer index it shares the number with.
        assert!(image.use_as(Use::Color, C, at(0, 1, 1)).is_none());
        assert!(image.use_as(Use::Color, C, at(1, 1, 1)).is_none());
    }

    #[test]
    fn saved_picture_timing_distinguishes_proven_writes_possible_writes_and_disjoint_ranges() {
        use super::super::super::prtpics::ReferenceTiming;
        let mut dirty = RangeSet::default();
        dirty.add(10, 20);
        for (unbounded, expected) in [(false, ReferenceTiming::BeforeWrite), (true, ReferenceTiming::Unproven)] {
            assert!(picture_range_timing(&dirty, unbounded, 5, 6) == expected);
            assert!(picture_range_timing(&dirty, unbounded, 5, 5) == ReferenceTiming::FrameStart);
            assert!(picture_range_timing(&dirty, unbounded, 20, 5) == ReferenceTiming::FrameStart);
        }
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
        let _device = crate::mem::test_state::DEVICE.lock();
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
        let _device = crate::mem::test_state::DEVICE.lock();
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
