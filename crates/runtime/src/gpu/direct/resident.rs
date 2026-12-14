//! The live R-RES adapter (`ResourceResolver`) for the direct walk: the native Vulkan buffers, image views, depth and color
//! attachments and samplers the producer made from the game's own descriptors, each with the version of the guest bytes it
//! holds. The producer publishes homes off the recording thread and seals them at the walk's point (after the game submitted
//! the walked commands) against the guest page versions and the ranges recorded device work wrote. A stale, unordered,
//! ambiguous or unsafe home stays in the table under its refusal name, so a lookup misses by that name and never binds bytes
//! the game did not write. Lookups are binary searches of the sealed slices: no lock, wait or allocation while recording.
//! A buffer range no registered home touches is the live window over the game's memory (`windows`, `Residents::live`): one
//! window lookup (a list lock, an import when none holds the range) and a pin kept with the set, refused by name where
//! recorded device work wrote the range. The walk resolves at selection, before anything is recorded.
//! A view or sampler binds only while its owner holds it (`owners`, `Residents::owners`): seal refuses a destroyed or recycled view
//! and a sampler no owner holds, and adds the samplers the owner holds for S# words alone.
//! An image the store filled whole from guest bytes is a home once its upload's queue counter has passed the batch holding the copies
//! (`uploaded_images`, `owners::UploadedImages`), in the layout the walk's queue claimed it in (`owners::ImageLayouts`); a home the store
//! withdraws after seal no longer binds.
//!
//! Data access (the guest range a home stands for), recording (the walk binding it) and GPU completion (the writer's tick) are
//! separate facts: a handle alone resolves nothing, every home carries the content it holds and seal checks that content.

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::sync::Arc;

use ash::vk;

#[path = "resident/owners.rs"]
pub mod owners;
#[path = "resident/windows.rs"]
pub mod windows;
pub use owners::{ImageLayouts, Owners, UploadedImages};
pub use windows::GuestWindows;

use super::bindings::{INFO_DWORDS, Resolved, ResolvedView, ResourceResolver};
use super::derive::Index;
use super::record::View;
use crate::gpu::desc::{Tsharp, Vsharp};
use crate::gpu::native_frame::images::stagingretire::{ImageHomeRecord, Timeline};
use crate::gpu::native_frame::issue::arena::{PageVersions, Written};
use crate::gpu::native_frame::submit::MAX_QUEUES;

pub mod refusal {
    pub const ALIGN: &str = "resident_align";
    pub const BUFFER_HANDLE: &str = "resident_buffer_handle";
    pub const BUFFER_MISSING: &str = "resident_buffer_missing";
    pub const BUFFER_TWO_HOMES: &str = "resident_buffer_two_homes";
    pub const BUFFER_EMPTY: &str = "resident_buffer_empty";
    pub const VSHARP_UNDECIDED: &str = "resident_vsharp_undecided";
    pub const INDEX_SHAPE: &str = "resident_index_shape";
    pub const INDEX_ALIGNMENT: &str = "resident_index_alignment";
    pub const IMAGE_HANDLE: &str = "resident_image_handle";
    pub const IMAGE_MISSING: &str = "resident_image_missing";
    pub const IMAGE_TWO_HOMES: &str = "resident_image_two_homes";
    /// The view's owner does not hold it over the home's guest image (destroyed, recycled for another image, or never the owner's).
    pub const IMAGE_UNOWNED: &str = "resident_image_unowned";
    /// The view's owner withdrew it after seal (destroyed, or its handle noted for a new view): it is no longer the view sealed.
    pub const IMAGE_WITHDRAWN: &str = "resident_image_withdrawn";
    /// No claim on the walk's queue says which layout an uploaded image is in where the walk samples it (`owners::ImageLayouts`).
    pub const IMAGE_LAYOUT_UNKNOWN: &str = "resident_image_layout_unknown";
    /// The image store withdrew the uploaded home after seal (its image forgotten or written, or the view published for other words).
    pub const IMAGE_HOME_WITHDRAWN: &str = "resident_image_home_withdrawn";
    /// No queue counter says any upload is done (the device is lost): no uploaded home was read.
    pub const IMAGE_COUNTERS_LOST: &str = "resident_image_counters_lost";
    pub const SAMPLER_HANDLE: &str = "resident_sampler_handle";
    pub const SAMPLER_MISSING: &str = "resident_sampler_missing";
    pub const SAMPLER_TWO_HOMES: &str = "resident_sampler_two_homes";
    /// No owner holds this sampler for these S# words and compare mode.
    pub const SAMPLER_UNOWNED: &str = "resident_sampler_unowned";
    /// An owner withdrew a sampler after seal (it may be destroyed): the set's sampler handles are no longer known to exist.
    pub const SAMPLER_WITHDRAWN: &str = "resident_sampler_withdrawn";
    pub const ATTACHMENT_HANDLE: &str = "resident_attachment_handle";
    pub const ATTACHMENT_MISSING: &str = "resident_attachment_missing";
    pub const ATTACHMENT_IDENTITY: &str = "resident_attachment_identity";
    pub const ATTACHMENT_TWO_HOMES: &str = "resident_attachment_two_homes";
    /// A page of the range changed after the home was filled from it.
    pub const GUEST_CHANGED: &str = "resident_guest_changed";
    /// Recorded device work wrote into the range after the home was filled from the guest bytes.
    pub const DEVICE_WRITTEN: &str = "resident_device_written";
    /// The device writer is not recorded before the walk on its queue (or was never recorded).
    pub const WRITER_UNORDERED: &str = "resident_writer_unordered";
    /// The CPU changed the range after the device writer was recorded.
    pub const CPU_OVERWROTE: &str = "resident_cpu_overwrote";
    /// No live engine is installed: there are no windows over the game's memory.
    pub const WINDOWS_UNAVAILABLE: &str = "resident_windows_unavailable";
    /// The trackers do not say which ranges recorded device work wrote, so a window's guest bytes are not known to be the game's.
    pub const WRITTEN_UNKNOWN: &str = "resident_written_unknown";
}

/// What a home's bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Content {
    /// Copied from the guest bytes of its range, read after page version `stamp` was taken (`PageVersions::stamp`).
    Guest { stamp: u64 },
    /// Written by recorded device work: the writer's queue tick, and the page version taken when it was recorded.
    Device { tick: u64, stamp: u64 },
}

/// A guest buffer range held in a native buffer: guest `base..base + len` is `buffer` at `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferHome {
    pub base: u64,
    pub len: u64,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub content: Content,
}

/// A native view made for one T# (matched by its words; the LOD counter bits only feed the info word). `guest` is the image's
/// guest byte range, `class` the view's numeric class for the info block (`rdna::translate::IMAGE_CLASS_INFO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageHome {
    pub tsharp: [u32; 8],
    pub guest: (u64, u64),
    pub view: vk::ImageView,
    pub layout: vk::ImageLayout,
    pub class: u32,
    pub content: Content,
}

/// A native sampler made for one S# and compare mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerHome {
    pub ssharp: [u32; 4],
    pub compare: bool,
    pub sampler: vk::Sampler,
}

/// A color or depth/stencil target view: the record names it by handle and backing, so both must still be this home's.
/// Its contents are the render pass's (load proofs belong to the pass), not checked here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentHome {
    pub view: vk::ImageView,
    pub backing: u64,
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
    pub layout: vk::ImageLayout,
}

/// Where seal reads whether a home's content is still the game's.
pub trait Freshness {
    /// No page of `base..base + len` changed after `stamp`.
    fn unchanged(&self, base: u64, len: u64, stamp: u64) -> bool;
    /// Recorded device work wrote somewhere in `base..base + len`.
    fn device_written(&self, base: u64, len: u64) -> bool;
    /// Every range recorded device work wrote, as `(start, end)` (None: not known). Read once at seal for window homes.
    fn written_pieces(&self) -> Option<Vec<(u64, u64)>> {
        None
    }
}

/// The native frame's own trackers: guest page versions and the ranges recorded device work wrote.
pub struct GuestFresh<'a> {
    pub versions: &'a PageVersions,
    pub written: &'a Written,
}

impl Freshness for GuestFresh<'_> {
    fn unchanged(&self, base: u64, len: u64, stamp: u64) -> bool {
        self.versions.unchanged(&[(base, len)], stamp)
    }
    fn device_written(&self, base: u64, len: u64) -> bool {
        self.written.overlaps(base, base.saturating_add(len))
    }
    fn written_pieces(&self) -> Option<Vec<(u64, u64)>> {
        Some(self.written.pieces(0, u64::MAX))
    }
}

type Hold = Arc<dyn Any + Send + Sync>;

/// The producer's homes before seal. Every handle must be retained by `hold` (or longer) until the walk's work completes.
#[derive(Default)]
pub struct Residents {
    buffers: Vec<BufferHome>,
    /// Each image home, the store's record it was read from (None: registered by `image`), and a refusal it was read with.
    images: Vec<(ImageHome, Option<ImageHomeRecord>, Result<(), &'static str>)>,
    samplers: Vec<SamplerHome>,
    attachments: Vec<AttachmentHome>,
    holds: Vec<Hold>,
    windows: Option<Arc<dyn GuestWindows>>,
    owners: Option<Arc<dyn Owners>>,
    /// Where the uploaded homes were read, and its withdrawal count read before them.
    uploads: Option<(Arc<dyn UploadedImages>, u64)>,
    /// Why no uploaded home was read: an image lookup that finds no home misses by this name.
    images_unread: Option<&'static str>,
}

impl Residents {
    /// A live walk's homes: the live engine's windows over the game's memory answer every buffer range no native home was
    /// registered for (`windows`), and the image store's records vouch for every view and sampler (`owners`). Refused
    /// `resident_windows_unavailable` before the live engine is installed. The store's uploaded images are read on the spine's
    /// counters, each refused `resident_image_layout_unknown` (no claim on the walk's queue: `live_claimed`).
    pub fn live() -> Result<Residents, &'static str> {
        Self::live_claimed(&owners::Unclaimed)
    }

    /// `live`, with the uploaded images in the layouts the walk's queue claimed them in (`layouts`).
    pub fn live_claimed(layouts: &dyn ImageLayouts) -> Result<Residents, &'static str> {
        let mut r = Residents::default();
        r.windows(windows::live()?);
        r.owners(Arc::new(owners::Live));
        // The windows exist only once the engine was built on the process's spine, so this reads that spine (it makes none).
        let spine = crate::gpu::native_frame::submit::global()?;
        r.uploaded_images(Arc::new(owners::LiveUploads), &*spine, layouts);
        Ok(r)
    }

    /// Adds, once, every home `source` published whose upload copies are done on the device: queue `slot`'s counter on `timeline` has
    /// reached the value of the batch holding them (checked here again, whatever `source` filtered; a home not done yet is left out, as
    /// a later read finds it). Each holds `Content::Guest` at the stamp its bytes were read after, in the layout `layouts` says (else
    /// refused by its name). A lost device reads none: image lookups then miss `resident_image_counters_lost`.
    pub fn uploaded_images(&mut self, source: Arc<dyn UploadedImages>, timeline: &dyn Timeline, layouts: &dyn ImageLayouts) {
        let ready = if timeline.lost().is_some() { None } else { source.ready_on(timeline) };
        let Some((count, records)) = ready else {
            self.images_unread = Some(refusal::IMAGE_COUNTERS_LOST);
            return;
        };
        for rec in records {
            // (Value 0 is no batch; a slot past the spine's queues has no counter.)
            if rec.value == 0 || rec.slot >= MAX_QUEUES || timeline.done(rec.slot) < rec.value {
                continue;
            }
            let (layout, state) = match layouts.sampled(rec.image, rec.view) {
                Ok(layout) => (layout, Ok(())),
                Err(why) => (vk::ImageLayout::UNDEFINED, Err(why)),
            };
            let home = ImageHome { tsharp: rec.tsharp, guest: rec.guest, view: rec.view, layout, class: rec.class, content: Content::Guest { stamp: rec.stamp } };
            self.images.push((home, Some(rec), state));
        }
        self.uploads = Some((source, count));
    }

    /// Seal binds a registered view or sampler only while `owners` holds it, and adds every sampler home `owners` holds.
    pub fn owners(&mut self, owners: Arc<dyn Owners>) {
        self.owners = Some(owners);
    }

    /// Buffer ranges no registered home touches are looked up (and pinned) in `windows` when the walk resolves them.
    pub fn windows(&mut self, windows: Arc<dyn GuestWindows>) {
        self.windows = Some(windows);
    }
    pub fn buffer(&mut self, home: BufferHome) {
        self.buffers.push(home);
    }
    pub fn image(&mut self, home: ImageHome) {
        self.images.push((home, None, Ok(())));
    }
    pub fn sampler(&mut self, home: SamplerHome) {
        self.samplers.push(home);
    }
    pub fn attachment(&mut self, home: AttachmentHome) {
        self.attachments.push(home);
    }
    /// Keeps the objects behind the handles alive with the sealed set (`Sealed::retire`).
    pub fn hold(&mut self, hold: Hold) {
        self.holds.push(hold);
    }

    /// Checks every home's content at the walk's point. `ordered_through` is the last device tick recorded before the walk on
    /// its queue; `align` the device's buffer offset alignment (the larger of the storage and uniform minimums).
    pub fn seal(self, fresh: &impl Freshness, ordered_through: u64, align: u64) -> Result<Sealed, &'static str> {
        if align == 0 || !align.is_power_of_two() {
            return Err(refusal::ALIGN);
        }
        let mut buffers: Vec<(BufferHome, Result<(), &'static str>)> = self
            .buffers
            .into_iter()
            .map(|h| {
                let ok = if h.buffer == vk::Buffer::null() || h.len == 0 || h.offset.checked_add(h.len).is_none()
                    || h.base.checked_add(h.len).is_none()
                {
                    Err(refusal::BUFFER_HANDLE)
                } else {
                    content_state(fresh, h.content, h.base, h.len, ordered_through)
                };
                (h, ok)
            })
            .collect();
        buffers.sort_by_key(|(h, _)| h.base);
        for i in 1..buffers.len() {
            let (prev, next) = (buffers[i - 1].0, buffers[i].0);
            if next.base < prev.base.saturating_add(prev.len) {
                buffers[i - 1].1 = Err(refusal::BUFFER_TWO_HOMES);
                buffers[i].1 = Err(refusal::BUFFER_TWO_HOMES);
            }
        }
        let owners = self.owners;
        // An owner that numbers its views: its withdrawal count, read before the records, so a view withdrawn after its record was read
        // is caught at lookup (one atomic load, then that view's record only once the count moved).
        let numbered = owners.as_ref().and_then(|o| o.views_withdrawn().map(|count| (o.clone(), count)));
        let mut images: Vec<([u32; 8], ImageHome, Result<(), &'static str>, Option<u64>, Option<ImageHomeRecord>)> = self
            .images
            .into_iter()
            .map(|(h, record, read)| {
                let mut serial = None;
                let ok = if let Err(why) = read {
                    Err(why)
                } else if h.view == vk::ImageView::null() || !readable(h.layout) {
                    Err(refusal::IMAGE_HANDLE)
                } else if let Some((o, _)) = &numbered {
                    // One read of the record: its base and serial are of the same view.
                    match o.view_serial(h.view) {
                        Some((base, s)) if base == h.guest.0 => {
                            serial = Some(s);
                            content_state(fresh, h.content, h.guest.0, h.guest.1, ordered_through)
                        }
                        _ => Err(refusal::IMAGE_UNOWNED),
                    }
                } else if owners.as_ref().is_some_and(|o| o.view_base(h.view) != Some(h.guest.0)) {
                    Err(refusal::IMAGE_UNOWNED)
                } else {
                    content_state(fresh, h.content, h.guest.0, h.guest.1, ordered_through)
                };
                (image_key(h.tsharp), h, ok, serial, record)
            })
            .collect();
        images.sort_by_key(|(k, _, _, _, _)| *k);
        mark_twins(&mut images, |a, b| a.0 == b.0 && a.1.view != b.1.view, |e| e.2 = Err(refusal::IMAGE_TWO_HOMES));
        // The owners' sampler homes, read once after the withdrawal count: a withdrawal after that count voids them at lookup.
        let held = owners.as_ref().and_then(|o| o.samplers().map(|(count, homes)| (o.clone(), count, homes)));
        let mut samplers: Vec<(([u32; 4], bool), SamplerHome, Result<(), &'static str>)> = self
            .samplers
            .into_iter()
            .map(|h| {
                let ok = if h.sampler == vk::Sampler::null() {
                    Err(refusal::SAMPLER_HANDLE)
                } else if held.as_ref().is_some_and(|(_, _, homes)| !homes.contains(&h)) {
                    Err(refusal::SAMPLER_UNOWNED)
                } else {
                    Ok(())
                };
                ((h.ssharp, h.compare), h, ok)
            })
            .collect();
        let sampler_count = held.map(|(o, count, homes)| {
            for h in homes.into_iter().filter(|h| h.sampler != vk::Sampler::null()) {
                if !samplers.iter().any(|(_, s, _)| *s == h) {
                    samplers.push(((h.ssharp, h.compare), h, Ok(())));
                }
            }
            (o, count)
        });
        samplers.sort_by_key(|(k, _, _)| *k);
        mark_twins(&mut samplers, |a, b| a.0 == b.0 && a.1.sampler != b.1.sampler, |e| e.2 = Err(refusal::SAMPLER_TWO_HOMES));
        let mut attachments: Vec<(u64, AttachmentHome, Result<(), &'static str>)> = self
            .attachments
            .into_iter()
            .map(|h| {
                let ok = if h.view == vk::ImageView::null() || !attachable(h.layout) {
                    Err(refusal::ATTACHMENT_HANDLE)
                } else {
                    Ok(())
                };
                (vk::Handle::as_raw(h.view), h, ok)
            })
            .collect();
        attachments.sort_by_key(|(k, _, _)| *k);
        mark_twins(&mut attachments, |a, b| a.0 == b.0 && a.1 != b.1, |e| e.2 = Err(refusal::ATTACHMENT_TWO_HOMES));
        // A window holds the game's bytes only where no recorded device work wrote: those ranges are read once, here.
        let written = self.windows.as_ref().and_then(|_| fresh.written_pieces()).map(|mut w| {
            // Sorted and merged, so a lookup is one binary search by end.
            w.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(w.len());
            for (s, e) in w.into_iter().filter(|(s, e)| s < e) {
                match merged.last_mut() {
                    Some(last) if s <= last.1 => last.1 = last.1.max(e),
                    _ => merged.push((s, e)),
                }
            }
            merged
        });
        Ok(Sealed {
            buffers,
            images,
            samplers,
            attachments,
            holds: self.holds,
            windows: self.windows,
            written,
            sampler_count,
            view_count: numbered,
            uploads: self.uploads,
            held_uploads: RefCell::new(None),
            images_unread: self.images_unread,
            pinned: RefCell::new(Vec::new()),
            align,
            miss: Cell::new(None),
        })
    }
}

fn content_state(fresh: &impl Freshness, content: Content, base: u64, len: u64, ordered_through: u64) -> Result<(), &'static str> {
    match content {
        Content::Guest { stamp } => {
            if !fresh.unchanged(base, len, stamp) {
                Err(refusal::GUEST_CHANGED)
            } else if fresh.device_written(base, len) {
                Err(refusal::DEVICE_WRITTEN)
            } else {
                Ok(())
            }
        }
        Content::Device { tick, stamp } => {
            if tick == 0 || tick > ordered_through {
                Err(refusal::WRITER_UNORDERED)
            } else if !fresh.unchanged(base, len, stamp) {
                Err(refusal::CPU_OVERWROTE)
            } else {
                Ok(())
            }
        }
    }
}

/// Marks both of every adjacent pair (in key order) that `twins` names.
fn mark_twins<T>(entries: &mut [T], twins: impl Fn(&T, &T) -> bool, mark: impl Fn(&mut T)) {
    for i in 1..entries.len() {
        if twins(&entries[i - 1], &entries[i]) {
            mark(&mut entries[i - 1]);
            mark(&mut entries[i]);
        }
    }
}

fn readable(layout: vk::ImageLayout) -> bool {
    matches!(
        layout,
        vk::ImageLayout::GENERAL
            | vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            | vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            | vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
            | vk::ImageLayout::READ_ONLY_OPTIMAL
    )
}

fn attachable(layout: vk::ImageLayout) -> bool {
    !matches!(layout, vk::ImageLayout::UNDEFINED | vk::ImageLayout::PREINITIALIZED | vk::ImageLayout::PRESENT_SRC_KHR)
}

/// The T# words that select the view: all but the LOD counter enable (word 5 bit 25) and bank (word 6 bits 0..7), which only
/// feed the info word (`lodstats::info`).
fn image_key(t: [u32; 8]) -> [u32; 8] {
    let mut k = t;
    k[5] &= !(1 << 25);
    k[6] &= !0xFF;
    k
}

/// Home kinds a `Census` tells apart. An uploaded image (the image store's record, read on the device's counters) is told from
/// an image registered by hand: only the first carries a claim question (`refusal::IMAGE_LAYOUT_UNKNOWN`).
pub mod kind {
    pub const BUFFER: &str = "buffer";
    pub const IMAGE_UPLOADED: &str = "image_uploaded";
    pub const IMAGE_REGISTERED: &str = "image_registered";
    pub const SAMPLER: &str = "sampler";
    pub const ATTACHMENT: &str = "attachment";
    /// The windows over the game's memory (one home, whose answer is whether device-written ranges are known).
    pub const WINDOW: &str = "window";
}

/// What a seal found, home by home: whether each would bind and, if not, by which refusal. A handling result (nothing about
/// recording, the device or presentation), read at the moment of the seal.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Census {
    /// (kind, homes that bind).
    pub bound: Vec<(&'static str, usize)>,
    /// (kind, refusal, homes refused by it).
    pub refused: Vec<(&'static str, &'static str, usize)>,
}

impl Census {
    fn note(&mut self, kind: &'static str, state: Result<(), &'static str>) {
        match state {
            Ok(()) => match self.bound.iter_mut().find(|(k, _)| *k == kind) {
                Some((_, n)) => *n += 1,
                None => self.bound.push((kind, 1)),
            },
            Err(why) => match self.refused.iter_mut().find(|(k, w, _)| *k == kind && *w == why) {
                Some((_, _, n)) => *n += 1,
                None => self.refused.push((kind, why, 1)),
            },
        }
    }

    /// Homes of `kind` that bind.
    #[cfg(test)]
    pub fn bound_of(&self, kind: &str) -> usize {
        self.bound.iter().filter(|(k, _)| *k == kind).map(|(_, n)| n).sum()
    }

    /// Homes of `kind` refused by `why`.
    #[cfg(test)]
    pub fn refused_by(&self, kind: &str, why: &str) -> usize {
        self.refused.iter().filter(|(k, w, _)| *k == kind && *w == why).map(|(_, _, n)| n).sum()
    }
}

/// The sealed homes the walk resolves against. Keep it (`retire`) until the walk's work completes.
pub struct Sealed {
    buffers: Vec<(BufferHome, Result<(), &'static str>)>,
    /// Each image home with the serial its owner noted the view under at seal (None: the owner does not number views), and the store's
    /// record of an uploaded home.
    images: Vec<([u32; 8], ImageHome, Result<(), &'static str>, Option<u64>, Option<ImageHomeRecord>)>,
    samplers: Vec<(([u32; 4], bool), SamplerHome, Result<(), &'static str>)>,
    attachments: Vec<(u64, AttachmentHome, Result<(), &'static str>)>,
    holds: Vec<Hold>,
    windows: Option<Arc<dyn GuestWindows>>,
    /// The owner's view withdrawal count as of seal (None: no owner numbers views); once it moved, a view lookup reads its own record.
    view_count: Option<(Arc<dyn Owners>, u64)>,
    /// Where the uploaded homes were read and its withdrawal count as of that read; once it moved, an uploaded home binds only while
    /// the store still holds its record (`held_uploads`, read again once per count).
    uploads: Option<(Arc<dyn UploadedImages>, u64)>,
    held_uploads: RefCell<Option<(u64, Vec<ImageHomeRecord>)>>,
    images_unread: Option<&'static str>,
    /// The ranges recorded device work wrote, sorted and disjoint, as of seal (None: not known; windows then answer nothing).
    written: Option<Vec<(u64, u64)>>,
    /// The owners' sampler withdrawal count as of seal (None: no owner says); a sampler lookup refuses once it moved.
    sampler_count: Option<(Arc<dyn Owners>, u64)>,
    /// The windows the walk resolved a range in: one pin per buffer, retired with the holds.
    pinned: RefCell<Vec<(u64, Hold)>>,
    align: u64,
    miss: Cell<Option<&'static str>>,
}

impl Sealed {
    /// The name of the last lookup that missed (the walk itself reports `resolver_*`).
    pub fn last_miss(&self) -> Option<&'static str> {
        self.miss.get()
    }

    /// Every home's state as sealed, counted by kind and refusal. Nothing is looked up or pinned. Uploaded images the store read
    /// with no counters (`resident_image_counters_lost`) count as one refused uploaded home, and windows count as one home that
    /// binds only where the trackers named the ranges recorded device work wrote.
    pub fn census(&self) -> Census {
        let mut c = Census::default();
        for (_, state) in &self.buffers {
            c.note(kind::BUFFER, *state);
        }
        for (_, _, state, _, record) in &self.images {
            c.note(if record.is_some() { kind::IMAGE_UPLOADED } else { kind::IMAGE_REGISTERED }, *state);
        }
        if let Some(why) = self.images_unread {
            c.note(kind::IMAGE_UPLOADED, Err(why));
        }
        for (_, _, state) in &self.samplers {
            c.note(kind::SAMPLER, *state);
        }
        for (_, _, state) in &self.attachments {
            c.note(kind::ATTACHMENT, *state);
        }
        if self.windows.is_some() {
            c.note(kind::WINDOW, if self.written.is_some() { Ok(()) } else { Err(refusal::WRITTEN_UNKNOWN) });
        }
        c
    }

    /// The holds (and the pins of the windows the walk resolved in), for the submission to keep until its completion.
    pub fn retire(self) -> Vec<Hold> {
        let mut holds = self.holds;
        holds.extend(self.pinned.into_inner().into_iter().map(|(_, pin)| pin));
        holds
    }

    fn missed<T>(&self, why: &'static str) -> Option<T> {
        self.miss.set(Some(why));
        None
    }

    /// Whether the store still holds the uploaded home `rec`: one atomic load while nothing was withdrawn since it was read, else the
    /// store's records, read once per withdrawal count (a lock and a copy).
    fn upload_held(&self, rec: &ImageHomeRecord) -> bool {
        let Some((source, count)) = &self.uploads else { return false };
        let now = source.withdrawn();
        if now == *count {
            return true;
        }
        let mut held = self.held_uploads.borrow_mut();
        if held.as_ref().is_none_or(|(c, _)| *c != now) {
            *held = Some(source.held());
        }
        held.as_ref().is_some_and(|(_, homes)| homes.contains(rec))
    }

    /// The buffer holding guest `base..base + bytes`, and the byte offset of `base` in it: a registered home, else (when no
    /// registered home touches the range) the window over the game's memory that holds it.
    fn home(&self, base: u64, bytes: u64) -> Result<(vk::Buffer, u64), &'static str> {
        let end = base.checked_add(bytes).ok_or(refusal::BUFFER_MISSING)?;
        let at = self.buffers.partition_point(|(h, _)| h.base <= base);
        if let Some((home, state)) = at.checked_sub(1).map(|i| self.buffers[i]) {
            if end <= home.base.saturating_add(home.len) {
                state?;
                return Ok((home.buffer, home.offset + (base - home.base)));
            }
        }
        self.window_home(base, end, at)
    }

    /// Guest `base..end` in a window, pinned for this set. Not over a registered home (the bytes would have two homes) nor over
    /// a range recorded device work wrote (the guest pages do not hold its result).
    fn window_home(&self, base: u64, end: u64, at: usize) -> Result<(vk::Buffer, u64), &'static str> {
        let Some(windows) = &self.windows else { return Err(refusal::BUFFER_MISSING) };
        let before = at.checked_sub(1).is_some_and(|i| self.buffers[i].0.base.saturating_add(self.buffers[i].0.len) > base);
        if before || self.buffers.get(at).is_some_and(|(h, _)| h.base < end) {
            return Err(refusal::BUFFER_TWO_HOMES);
        }
        let Some(written) = &self.written else { return Err(refusal::WRITTEN_UNKNOWN) };
        let w = written.partition_point(|&(_, e)| e <= base);
        if written.get(w).is_some_and(|&(s, _)| s < end) {
            return Err(refusal::DEVICE_WRITTEN);
        }
        let (home, pin) = windows.pin(base, end - base)?;
        let raw = vk::Handle::as_raw(home.buffer);
        let mut pinned = self.pinned.borrow_mut();
        if !pinned.iter().any(|(b, _)| *b == raw) {
            pinned.push((raw, pin));
        }
        Ok((home.buffer, home.offset))
    }
}

impl ResourceResolver for Sealed {
    fn buffer(&self, vsharp: [u32; 4]) -> Option<Resolved<vk::DescriptorBufferInfo>> {
        let v = Vsharp::decode(&vsharp);
        if v.undecided_reason(false).is_some() {
            return self.missed(refusal::VSHARP_UNDECIDED);
        }
        // The bytes the V# states; an access the range check leaves unbounded is named by the translated shader.
        let bytes = v.extent();
        if bytes == 0 {
            return self.missed(refusal::BUFFER_EMPTY);
        }
        let (buffer, start) = match self.home(v.base, bytes) {
            Ok(found) => found,
            Err(why) => return self.missed(why),
        };
        let bound = start & !(self.align - 1);
        let bias = start - bound;
        let (Ok(bias32), Ok(bytes32)) = (u32::try_from(bias), u32::try_from(bytes)) else {
            return self.missed(refusal::BUFFER_HANDLE);
        };
        let mut info = [0u32; INFO_DWORDS];
        info[..4].copy_from_slice(&[bias32, v.stride, bytes32, v.index_limit()]);
        Some(Resolved {
            descriptor: vk::DescriptorBufferInfo { buffer, offset: bound, range: bias + bytes },
            info,
        })
    }

    fn image(&self, tsharp: [u32; 8]) -> Option<Resolved<ResolvedView>> {
        let key = image_key(tsharp);
        let Ok(i) = self.images.binary_search_by(|(k, _, _, _, _)| k.cmp(&key)) else {
            return self.missed(self.images_unread.unwrap_or(refusal::IMAGE_MISSING));
        };
        let (_, home, state, serial, record) = self.images[i];
        if let Err(why) = state {
            return self.missed(why);
        }
        if record.is_some_and(|rec| !self.upload_held(&rec)) {
            return self.missed(refusal::IMAGE_HOME_WITHDRAWN);
        }
        if let Some((owners, count)) = &self.view_count
            && owners.views_withdrawn() != Some(*count)
            && (serial.is_none() || owners.view_serial(home.view) != serial.map(|s| (home.guest.0, s)))
        {
            return self.missed(refusal::IMAGE_WITHDRAWN);
        }
        let mut info = [0u32; INFO_DWORDS];
        info[..4].copy_from_slice(&[crate::gpu::lodstats::info(&Tsharp::decode(&tsharp)), home.class, 0, u32::MAX]);
        Some(Resolved { descriptor: ResolvedView { handle: home.view, layout: home.layout }, info })
    }

    fn sampler(&self, ssharp: [u32; 4], compare: bool) -> Option<Resolved<vk::Sampler>> {
        let Ok(i) = self.samplers.binary_search_by(|(k, _, _)| k.cmp(&(ssharp, compare))) else {
            return self.missed(refusal::SAMPLER_MISSING);
        };
        let (_, home, state) = self.samplers[i];
        if let Err(why) = state {
            return self.missed(why);
        }
        if let Some((owners, count)) = &self.sampler_count
            && owners.samplers_withdrawn() != Some(*count)
        {
            return self.missed(refusal::SAMPLER_WITHDRAWN);
        }
        let mut info = [0u32; INFO_DWORDS];
        info[3] = u32::MAX;
        Some(Resolved { descriptor: home.sampler, info })
    }

    fn index(&self, range: Index) -> Option<vk::DescriptorBufferInfo> {
        let width = u64::from(range.width);
        if !matches!(width, 2 | 4) || range.count == 0 {
            return self.missed(refusal::INDEX_SHAPE);
        }
        let bytes = u64::from(range.count) * width;
        let (buffer, offset) = match self.home(range.base, bytes) {
            Ok(found) => found,
            Err(why) => return self.missed(why),
        };
        if offset % width != 0 {
            return self.missed(refusal::INDEX_ALIGNMENT);
        }
        Some(vk::DescriptorBufferInfo { buffer, offset, range: bytes })
    }

    fn attachment(&self, view: View) -> Option<ResolvedView> {
        let Ok(i) = self.attachments.binary_search_by(|(k, _, _)| k.cmp(&view.view)) else {
            return self.missed(refusal::ATTACHMENT_MISSING);
        };
        let (_, home, state) = self.attachments[i];
        if let Err(why) = state {
            return self.missed(why);
        }
        if home.backing != view.backing || home.format != view.format || !home.aspects.contains(view.aspects) {
            return self.missed(refusal::ATTACHMENT_IDENTITY);
        }
        Some(ResolvedView { handle: home.view, layout: home.layout })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    /// Pages changed after stamp 5 in `changed`; device writes in `written`.
    struct Fresh {
        changed: &'static [(u64, u64)],
        written: &'static [(u64, u64)],
    }

    fn hit(ranges: &[(u64, u64)], base: u64, len: u64) -> bool {
        ranges.iter().any(|&(s, e)| s < base + len && base < e)
    }

    impl Freshness for Fresh {
        fn unchanged(&self, base: u64, len: u64, stamp: u64) -> bool {
            stamp >= 5 || !hit(self.changed, base, len)
        }
        fn device_written(&self, base: u64, len: u64) -> bool {
            hit(self.written, base, len)
        }
    }

    const CLEAN: Fresh = Fresh { changed: &[], written: &[] };

    /// A raw (OOB_SELECT 3) V# of `bytes` bytes at `base`, format 4.
    fn vsharp(base: u64, bytes: u32) -> [u32; 4] {
        [base as u32, (base >> 32) as u32 & 0xFFFF, bytes, 0x3000_4000]
    }

    fn buffer_home(base: u64, len: u64, offset: u64, content: Content) -> BufferHome {
        BufferHome { base, len, buffer: vk::Buffer::from_raw(7), offset, content }
    }

    const T: [u32; 8] = [0x100, 0, 0, 0, 0, 1 << 25, 0x33, 0];

    fn image_home(content: Content) -> ImageHome {
        ImageHome {
            tsharp: T,
            guest: (0x1_0000, 0x4000),
            view: vk::ImageView::from_raw(21),
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            class: 2,
            content,
        }
    }

    fn depth_home() -> AttachmentHome {
        AttachmentHome {
            view: vk::ImageView::from_raw(31),
            backing: 0x8000,
            format: vk::Format::D32_SFLOAT_S8_UINT,
            aspects: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        }
    }

    fn depth_view() -> View {
        View { view: 31, backing: 0x8000, format: vk::Format::D32_SFLOAT_S8_UINT, aspects: vk::ImageAspectFlags::DEPTH }
    }

    #[test]
    fn fresh_homes_resolve_with_their_bytes() {
        let mut r = Residents::default();
        r.buffer(buffer_home(0x2000, 0x1000, 0x40, Content::Guest { stamp: 1 }));
        r.image(image_home(Content::Device { tick: 3, stamp: 2 }));
        r.sampler(SamplerHome { ssharp: [1, 2, 3, 4], compare: true, sampler: vk::Sampler::from_raw(41) });
        r.attachment(depth_home());
        let s = r.seal(&CLEAN, 3, 256).unwrap();

        // Guest 0x2010 is buffer byte 0x50: bound at 0, biased by 0x50.
        let b = s.buffer(vsharp(0x2010, 0x100)).unwrap();
        assert_eq!((b.descriptor.buffer.as_raw(), b.descriptor.offset, b.descriptor.range), (7, 0, 0x150));
        assert_eq!(b.info, [0x50, 0, 0x100, u32::MAX]);

        let i = s.image(T).unwrap();
        assert_eq!(i.descriptor, ResolvedView { handle: vk::ImageView::from_raw(21), layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL });
        assert_eq!(i.info, [rdna::translate::LOD_INFO_ENABLED | 0x33, 2, 0, u32::MAX]);
        // The LOD counter bits pick no other view.
        let mut quiet = T;
        quiet[5] = 0;
        quiet[6] = 0;
        assert_eq!(s.image(quiet).unwrap().info[0], 0);

        assert_eq!(s.sampler([1, 2, 3, 4], true).unwrap().descriptor.as_raw(), 41);
        let ix = s.index(Index { base: 0x2100, count: 8, width: 2 }).unwrap();
        assert_eq!((ix.offset, ix.range), (0x140, 16));
        assert_eq!(s.attachment(depth_view()).unwrap().handle.as_raw(), 31);
        assert_eq!(s.last_miss(), None);
    }

    #[test]
    fn stale_or_unordered_content_refuses_by_name() {
        let fresh = Fresh { changed: &[(0x2000, 0x2100)], written: &[(0x3000, 0x3010)] };
        let mut r = Residents::default();
        r.buffer(buffer_home(0x2000, 0x1000, 0, Content::Guest { stamp: 1 }));
        r.buffer(buffer_home(0x3000, 0x1000, 0x1000, Content::Guest { stamp: 1 }));
        r.buffer(buffer_home(0x4000, 0x1000, 0x2000, Content::Device { tick: 9, stamp: 6 }));
        r.buffer(buffer_home(0x5000, 0x1000, 0x3000, Content::Device { tick: 0, stamp: 6 }));
        r.image(image_home(Content::Device { tick: 2, stamp: 1 }));
        let s = r.seal(&Fresh { changed: &[(0x2000, 0x2100), (0x1_0000, 0x1_0010)], ..fresh }, 4, 16).unwrap();
        for (base, why) in [
            (0x2000, refusal::GUEST_CHANGED),
            (0x3000, refusal::DEVICE_WRITTEN),
            (0x4000, refusal::WRITER_UNORDERED),
            (0x5000, refusal::WRITER_UNORDERED),
        ] {
            assert!(s.buffer(vsharp(base, 16)).is_none());
            assert_eq!(s.last_miss(), Some(why), "{base:#x}");
        }
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::CPU_OVERWROTE));
    }

    #[test]
    fn missing_ambiguous_or_mismatched_homes_refuse() {
        let mut r = Residents::default();
        r.buffer(buffer_home(0x2000, 0x1000, 0, Content::Guest { stamp: 1 }));
        r.buffer(buffer_home(0x2800, 0x1000, 0x1000, Content::Guest { stamp: 1 }));
        r.buffer(buffer_home(0x6000, 0x100, 0x2001, Content::Guest { stamp: 1 }));
        r.image(image_home(Content::Guest { stamp: 1 }));
        r.image(ImageHome { view: vk::ImageView::from_raw(22), ..image_home(Content::Guest { stamp: 1 }) });
        r.sampler(SamplerHome { ssharp: [1, 2, 3, 4], compare: false, sampler: vk::Sampler::from_raw(41) });
        r.attachment(depth_home());
        r.attachment(AttachmentHome { view: vk::ImageView::from_raw(32), layout: vk::ImageLayout::UNDEFINED, ..depth_home() });
        let s = r.seal(&CLEAN, 0, 16).unwrap();

        let miss = |hit: bool, why| {
            assert!(!hit);
            assert_eq!(s.last_miss(), Some(why));
        };
        miss(s.buffer(vsharp(0x2000, 16)).is_some(), refusal::BUFFER_TWO_HOMES);
        miss(s.buffer(vsharp(0x1000, 16)).is_some(), refusal::BUFFER_MISSING);
        miss(s.buffer(vsharp(0x6000, 0x200)).is_some(), refusal::BUFFER_MISSING);
        miss(s.buffer(vsharp(0x6000, 0)).is_some(), refusal::BUFFER_EMPTY);
        let mut not_buffer = vsharp(0x6000, 16);
        not_buffer[3] |= 1 << 30;
        miss(s.buffer(not_buffer).is_some(), refusal::VSHARP_UNDECIDED);
        miss(s.index(Index { base: 0x6000, count: 4, width: 2 }).is_some(), refusal::INDEX_ALIGNMENT);
        miss(s.index(Index { base: 0x6000, count: 4, width: 1 }).is_some(), refusal::INDEX_SHAPE);
        miss(s.image(T).is_some(), refusal::IMAGE_TWO_HOMES);
        let mut other = T;
        other[2] = 1;
        miss(s.image(other).is_some(), refusal::IMAGE_MISSING);
        miss(s.sampler([1, 2, 3, 4], true).is_some(), refusal::SAMPLER_MISSING);
        miss(s.attachment(View { backing: 0x9000, ..depth_view() }).is_some(), refusal::ATTACHMENT_IDENTITY);
        miss(s.attachment(View { aspects: vk::ImageAspectFlags::COLOR, ..depth_view() }).is_some(), refusal::ATTACHMENT_IDENTITY);
        miss(s.attachment(View { view: 32, ..depth_view() }).is_some(), refusal::ATTACHMENT_HANDLE);
        miss(s.attachment(View { view: 33, ..depth_view() }).is_some(), refusal::ATTACHMENT_MISSING);
        // The one fresh, single home still resolves.
        assert!(s.attachment(depth_view()).is_some());
    }

    #[test]
    fn null_handles_and_bad_alignment_refuse() {
        assert_eq!(Residents::default().seal(&CLEAN, 0, 24).err(), Some(refusal::ALIGN));
        let mut r = Residents::default();
        r.buffer(BufferHome { buffer: vk::Buffer::null(), ..buffer_home(0x2000, 0x100, 0, Content::Guest { stamp: 1 }) });
        r.image(ImageHome { layout: vk::ImageLayout::UNDEFINED, ..image_home(Content::Guest { stamp: 1 }) });
        r.sampler(SamplerHome { ssharp: [0; 4], compare: false, sampler: vk::Sampler::null() });
        let s = r.seal(&CLEAN, 0, 16).unwrap();
        assert!(s.buffer(vsharp(0x2000, 16)).is_none());
        assert_eq!(s.last_miss(), Some(refusal::BUFFER_HANDLE));
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_HANDLE));
        assert!(s.sampler([0; 4], false).is_none());
        assert_eq!(s.last_miss(), Some(refusal::SAMPLER_HANDLE));
    }

    #[test]
    fn native_trackers_void_a_changed_or_device_written_home() {
        let versions = Arc::new(PageVersions::default());
        let written = Written::tracked(versions.clone());
        let stamp = versions.stamp();
        let seal = |versions: &PageVersions, written: &Written| {
            let mut r = Residents::default();
            r.buffer(buffer_home(0x2_0000, 0x1000, 0, Content::Guest { stamp }));
            r.seal(&GuestFresh { versions, written }, 0, 16).unwrap()
        };
        assert!(seal(&versions, &written).buffer(vsharp(0x2_0000, 16)).is_some());
        // A change outside the range keeps it.
        versions.changed(0x9_0000, 0x9_0010);
        assert!(seal(&versions, &written).buffer(vsharp(0x2_0000, 16)).is_some());
        written.add(0x2_0800, 0x2_0810);
        let s = seal(&versions, &written);
        assert!(s.buffer(vsharp(0x2_0000, 16)).is_none());
        assert!(matches!(s.last_miss(), Some(refusal::DEVICE_WRITTEN | refusal::GUEST_CHANGED)));
        let fresh_versions = PageVersions::default();
        let quiet = Written::default();
        let stamp0 = fresh_versions.stamp();
        fresh_versions.changed(0x2_0000, 0x2_0004);
        let mut r = Residents::default();
        r.buffer(buffer_home(0x2_0000, 0x1000, 0, Content::Guest { stamp: stamp0 }));
        let s = r.seal(&GuestFresh { versions: &fresh_versions, written: &quiet }, 0, 16).unwrap();
        assert!(s.buffer(vsharp(0x2_0000, 16)).is_none());
        assert_eq!(s.last_miss(), Some(refusal::GUEST_CHANGED));
    }

    use super::windows::WindowHome;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    /// One window over guest `0x10_0000..0x20_0000` (buffer 70); every pin alive is counted in `pins`.
    #[derive(Default)]
    struct FakeWindows {
        pins: Arc<AtomicUsize>,
        asked: std::sync::Mutex<Vec<(u64, u64)>>,
    }

    struct Pin(Arc<AtomicUsize>);

    impl Drop for Pin {
        fn drop(&mut self) {
            self.0.fetch_sub(1, SeqCst);
        }
    }

    impl GuestWindows for FakeWindows {
        fn pin(&self, base: u64, len: u64) -> Result<(WindowHome, Hold), &'static str> {
            self.asked.lock().unwrap().push((base, len));
            if base < 0x10_0000 || base + len > 0x20_0000 {
                return Err("arena_gap");
            }
            self.pins.fetch_add(1, SeqCst);
            let home = WindowHome { buffer: vk::Buffer::from_raw(70), offset: base - 0x10_0000, in_place: true };
            Ok((home, Arc::new(Pin(self.pins.clone()))))
        }
    }

    /// No page changed; device work wrote the given ranges (None: the trackers do not say).
    struct Pieces(Option<Vec<(u64, u64)>>);

    impl Freshness for Pieces {
        fn unchanged(&self, _base: u64, _len: u64, _stamp: u64) -> bool {
            true
        }
        fn device_written(&self, base: u64, len: u64) -> bool {
            self.0.as_ref().is_some_and(|w| hit(w, base, len))
        }
        fn written_pieces(&self) -> Option<Vec<(u64, u64)>> {
            self.0.clone()
        }
    }

    #[test]
    fn a_range_no_home_holds_resolves_in_its_pinned_window_until_retired() {
        let windows = Arc::new(FakeWindows::default());
        let mut r = Residents::default();
        r.windows(windows.clone());
        let s = r.seal(&Pieces(Some(vec![])), 0, 256).unwrap();
        // Guest 0x10_2010 is window byte 0x2010: bound at 0x2000, biased by 0x10.
        let b = s.buffer(vsharp(0x10_2010, 0x100)).unwrap();
        assert_eq!((b.descriptor.buffer.as_raw(), b.descriptor.offset, b.descriptor.range), (70, 0x2000, 0x110));
        assert_eq!(b.info, [0x10, 0, 0x100, u32::MAX]);
        let ix = s.index(Index { base: 0x10_3000, count: 8, width: 4 }).unwrap();
        assert_eq!((ix.buffer.as_raw(), ix.offset, ix.range), (70, 0x3000, 32));
        assert_eq!(s.last_miss(), None);
        assert_eq!(*windows.asked.lock().unwrap(), vec![(0x10_2010, 0x100), (0x10_3000, 32)]);
        // One pin per window, kept by the retired holds until the submission lets them go.
        assert_eq!(windows.pins.load(SeqCst), 1);
        let holds = s.retire();
        assert_eq!((holds.len(), windows.pins.load(SeqCst)), (1, 1));
        drop(holds);
        assert_eq!(windows.pins.load(SeqCst), 0);
    }

    #[test]
    fn a_window_never_answers_device_written_homed_or_unknown_bytes() {
        let windows = Arc::new(FakeWindows::default());
        let sealed = |pieces: Option<Vec<(u64, u64)>>| {
            let mut r = Residents::default();
            r.buffer(buffer_home(0x10_8000, 0x1000, 0, Content::Guest { stamp: 1 }));
            r.windows(windows.clone());
            r.seal(&Pieces(pieces), 0, 16).unwrap()
        };
        let s = sealed(Some(vec![(0x10_5008, 0x10_5010)]));
        for (base, why) in [
            (0x10_5000, refusal::DEVICE_WRITTEN),
            (0x10_7FF8, refusal::BUFFER_TWO_HOMES),
            (0x30_0000, "arena_gap"),
        ] {
            assert!(s.buffer(vsharp(base, 16)).is_none());
            assert_eq!(s.last_miss(), Some(why), "{base:#x}");
        }
        // Only the range past the registered home and the written bytes was asked of the windows (and refused there).
        assert_eq!(*windows.asked.lock().unwrap(), vec![(0x30_0000, 16)]);
        // Must change nothing else: the registered home, and window bytes past the written ones, still resolve.
        assert_eq!(s.buffer(vsharp(0x10_8010, 16)).unwrap().descriptor.buffer.as_raw(), 7);
        assert_eq!(s.buffer(vsharp(0x10_5010, 16)).unwrap().descriptor.buffer.as_raw(), 70);
        // A set dropped unrecorded lets its pins go.
        assert_eq!(windows.pins.load(SeqCst), 1);
        drop(s);
        assert_eq!(windows.pins.load(SeqCst), 0);
        // Device writes not known: no window is asked.
        let s = sealed(None);
        assert!(s.buffer(vsharp(0x10_5100, 16)).is_none());
        assert_eq!(s.last_miss(), Some(refusal::WRITTEN_UNKNOWN));
        assert_eq!(windows.asked.lock().unwrap().len(), 2);
        // Without windows a range no home holds is missing, as before.
        let s = Residents::default().seal(&Pieces(Some(vec![])), 0, 16).unwrap();
        assert!(s.buffer(vsharp(0x10_5100, 16)).is_none());
        assert_eq!(s.last_miss(), Some(refusal::BUFFER_MISSING));
    }

    use std::sync::atomic::AtomicU64;

    /// Views 21 (over guest 0x1_0000) and 22 (over 0x5_0000) exist; `homes` are the samplers held (None: the owner does not say),
    /// `count` the withdrawals.
    struct FakeOwners {
        homes: Option<Vec<SamplerHome>>,
        count: AtomicU64,
    }

    impl Owners for FakeOwners {
        fn view_base(&self, view: vk::ImageView) -> Option<u64> {
            match view.as_raw() {
                21 => Some(0x1_0000),
                22 => Some(0x5_0000),
                _ => None,
            }
        }
        fn samplers(&self) -> Option<(u64, Vec<SamplerHome>)> {
            self.homes.clone().map(|h| (self.count.load(SeqCst), h))
        }
        fn samplers_withdrawn(&self) -> Option<u64> {
            self.homes.as_ref().map(|_| self.count.load(SeqCst))
        }
    }

    fn held() -> SamplerHome {
        SamplerHome { ssharp: [5, 6, 7, 8], compare: false, sampler: vk::Sampler::from_raw(0x51) }
    }

    fn owners(homes: Option<Vec<SamplerHome>>) -> Arc<FakeOwners> {
        Arc::new(FakeOwners { homes, count: AtomicU64::new(0) })
    }

    #[test]
    fn owned_views_and_held_samplers_resolve_until_withdrawn() {
        let o = owners(Some(vec![held()]));
        let mut r = Residents::default();
        r.owners(o.clone());
        r.image(image_home(Content::Guest { stamp: 1 }));
        // An explicit home the owner also holds is the same home.
        r.sampler(held());
        let s = r.seal(&CLEAN, 0, 16).unwrap();
        assert_eq!(s.image(T).unwrap().descriptor.handle.as_raw(), 21);
        assert_eq!(s.sampler([5, 6, 7, 8], false).unwrap().descriptor.as_raw(), 0x51);
        assert_eq!(s.last_miss(), None);
        // A home only the owner published resolves without registration.
        let mut r = Residents::default();
        r.owners(o.clone());
        let s = r.seal(&CLEAN, 0, 16).unwrap();
        assert_eq!(s.sampler([5, 6, 7, 8], false).unwrap().descriptor.as_raw(), 0x51);
        // The owner withdrew a sampler (about to destroy it): the set's sampler handles no longer bind.
        o.count.fetch_add(1, SeqCst);
        assert!(s.sampler([5, 6, 7, 8], false).is_none());
        assert_eq!(s.last_miss(), Some(refusal::SAMPLER_WITHDRAWN));
        // A set sealed after the withdrawal binds what is held then.
        let mut r = Residents::default();
        r.owners(o);
        assert!(r.seal(&CLEAN, 0, 16).unwrap().sampler([5, 6, 7, 8], false).is_some());
    }

    #[test]
    fn destroyed_recycled_or_unheld_handles_refuse() {
        let mut r = Residents::default();
        r.owners(owners(Some(vec![held()])));
        // View 22 now belongs to the image at 0x5_0000, not this home's; view 23 is destroyed.
        r.image(ImageHome { tsharp: [0x200, 0, 0, 0, 0, 0, 0, 0], view: vk::ImageView::from_raw(22), ..image_home(Content::Guest { stamp: 1 }) });
        r.image(ImageHome { tsharp: [0x300, 0, 0, 0, 0, 0, 0, 0], view: vk::ImageView::from_raw(23), ..image_home(Content::Guest { stamp: 1 }) });
        // Words the owner holds with another handle, and a handle the owner holds for other words.
        r.sampler(SamplerHome { sampler: vk::Sampler::from_raw(0x52), ..held() });
        r.sampler(SamplerHome { ssharp: [9; 4], ..held() });
        let s = r.seal(&CLEAN, 0, 16).unwrap();
        for t in [[0x200, 0, 0, 0, 0, 0, 0, 0], [0x300, 0, 0, 0, 0, 0, 0, 0]] {
            assert!(s.image(t).is_none());
            assert_eq!(s.last_miss(), Some(refusal::IMAGE_UNOWNED), "{t:x?}");
        }
        assert!(s.sampler([9; 4], false).is_none());
        assert_eq!(s.last_miss(), Some(refusal::SAMPLER_UNOWNED));
        // The unheld handle and the held one are two homes of the same words: neither binds.
        assert!(s.sampler([5, 6, 7, 8], false).is_none());
        assert!(matches!(s.last_miss(), Some(refusal::SAMPLER_UNOWNED | refusal::SAMPLER_TWO_HOMES)));
        // Control: an owner that does not say about samplers leaves explicit homes as they were, and adds none.
        let mut r = Residents::default();
        r.owners(owners(None));
        r.sampler(SamplerHome { ssharp: [9; 4], ..held() });
        let s = r.seal(&CLEAN, 0, 16).unwrap();
        assert!(s.sampler([9; 4], false).is_some());
        assert!(s.sampler([5, 6, 7, 8], false).is_none());
        assert_eq!(s.last_miss(), Some(refusal::SAMPLER_MISSING));
        // Without owners a view is checked as before.
        let mut r = Residents::default();
        r.image(ImageHome { view: vk::ImageView::from_raw(23), ..image_home(Content::Guest { stamp: 1 }) });
        assert!(r.seal(&CLEAN, 0, 16).unwrap().image(T).is_some());
    }

    /// An owner that numbers its views: `views` maps a held view to its guest base and serial; `count` the withdrawals, `reads` the
    /// record reads.
    struct NumberedOwners {
        views: std::sync::Mutex<Vec<(u64, u64, u64)>>,
        count: AtomicU64,
        reads: AtomicUsize,
    }

    impl NumberedOwners {
        fn new(views: Vec<(u64, u64, u64)>) -> Arc<Self> {
            Arc::new(NumberedOwners { views: std::sync::Mutex::new(views), count: AtomicU64::new(0), reads: AtomicUsize::new(0) })
        }
        /// The owner stops holding `view` (destroyed), or (with `base`) notes its handle again for a new view.
        fn withdraw(&self, view: u64, renote: Option<u64>) {
            let mut views = self.views.lock().unwrap();
            views.retain(|v| v.0 != view);
            if let Some(base) = renote {
                views.push((view, base, 100 + self.count.load(SeqCst)));
            }
            self.count.fetch_add(1, SeqCst);
        }
    }

    impl Owners for NumberedOwners {
        fn view_base(&self, view: vk::ImageView) -> Option<u64> {
            self.view_serial(view).map(|v| v.0)
        }
        fn samplers(&self) -> Option<(u64, Vec<SamplerHome>)> {
            None
        }
        fn samplers_withdrawn(&self) -> Option<u64> {
            None
        }
        fn view_serial(&self, view: vk::ImageView) -> Option<(u64, u64)> {
            self.reads.fetch_add(1, SeqCst);
            self.views.lock().unwrap().iter().find(|v| v.0 == view.as_raw()).map(|v| (v.1, v.2))
        }
        fn views_withdrawn(&self) -> Option<u64> {
            Some(self.count.load(SeqCst))
        }
    }

    const U: [u32; 8] = [0x400, 0, 0, 0, 0, 0, 0, 0];

    fn sealed_views(o: &Arc<NumberedOwners>) -> Sealed {
        let mut r = Residents::default();
        r.owners(o.clone());
        r.image(image_home(Content::Guest { stamp: 1 }));
        r.image(ImageHome { tsharp: U, view: vk::ImageView::from_raw(24), guest: (0x2_0000, 0x1000), ..image_home(Content::Guest { stamp: 1 }) });
        r.seal(&CLEAN, 0, 16).unwrap()
    }

    #[test]
    fn a_view_withdrawn_after_seal_no_longer_binds_and_an_untouched_one_does() {
        let o = NumberedOwners::new(vec![(21, 0x1_0000, 1), (24, 0x2_0000, 2)]);
        let s = sealed_views(&o);
        let reads = o.reads.load(SeqCst);
        assert_eq!(s.image(T).unwrap().descriptor.handle.as_raw(), 21);
        assert_eq!(s.image(U).unwrap().descriptor.handle.as_raw(), 24);
        // While nothing was withdrawn a lookup reads no record.
        assert_eq!(o.reads.load(SeqCst), reads);
        // View 24 destroyed: its lookup refuses; view 21, which its owner still holds under its sealed serial, still binds.
        o.withdraw(24, None);
        assert!(s.image(U).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_WITHDRAWN));
        assert_eq!(s.image(T).unwrap().descriptor.handle.as_raw(), 21);
        // View 21's handle noted again for a new view over the same surface: not the view sealed.
        o.withdraw(21, Some(0x1_0000));
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_WITHDRAWN));
        // A set sealed now binds the new view, and refuses the destroyed one at seal.
        let s = sealed_views(&o);
        assert_eq!(s.image(T).unwrap().descriptor.handle.as_raw(), 21);
        assert!(s.image(U).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_UNOWNED));
    }

    /// The store's uploaded homes as published, done or not (the resident read must hold back the ones whose copies are not done).
    struct Uploads {
        homes: std::sync::Mutex<Vec<ImageHomeRecord>>,
        count: AtomicU64,
    }

    impl Uploads {
        fn new(homes: Vec<ImageHomeRecord>) -> Arc<Self> {
            Arc::new(Uploads { homes: std::sync::Mutex::new(homes), count: AtomicU64::new(0) })
        }
        /// The store forgets the image of `view` (evicted, or a storage view made of it).
        fn withdraw(&self, view: u64) {
            self.homes.lock().unwrap().retain(|h| h.view.as_raw() != view);
            self.count.fetch_add(1, SeqCst);
        }
    }

    impl UploadedImages for Uploads {
        fn ready_on(&self, timeline: &dyn Timeline) -> Option<(u64, Vec<ImageHomeRecord>)> {
            timeline.lost().is_none().then(|| self.held())
        }
        fn withdrawn(&self) -> u64 {
            self.count.load(SeqCst)
        }
        fn held(&self) -> (u64, Vec<ImageHomeRecord>) {
            (self.count.load(SeqCst), self.homes.lock().unwrap().clone())
        }
    }

    /// Each queue's counter (`done`), or a lost device.
    struct Counters {
        done: [u64; 2],
        lost: bool,
    }

    impl Timeline for Counters {
        fn recorded_through(&self, _slot: usize) -> u64 {
            0
        }
        fn done(&self, slot: usize) -> u64 {
            self.done.get(slot).copied().unwrap_or(0)
        }
        fn lost(&self) -> Option<&'static str> {
            self.lost.then_some("device_lost")
        }
        fn wait(&self, _caller: usize, _slot: usize, _value: u64) -> Result<(), &'static str> {
            Err("no_wait")
        }
    }

    /// The walk's queue claimed every read in `0`.
    struct Claimed(vk::ImageLayout);

    impl ImageLayouts for Claimed {
        fn sampled(&self, _image: vk::Image, _view: vk::ImageView) -> Result<vk::ImageLayout, &'static str> {
            Ok(self.0)
        }
    }

    /// T's home over view 21 (copies in queue 1's batch 9) and U's over view 24 (queue 0's batch 3).
    fn uploads() -> Vec<ImageHomeRecord> {
        let rec = |tsharp, view, image, guest, slot, value| ImageHomeRecord {
            tsharp,
            guest,
            image: vk::Image::from_raw(image),
            view: vk::ImageView::from_raw(view),
            class: 2,
            stamp: 1,
            slot,
            value,
        };
        vec![rec(T, 21, 0x51, (0x1_0000, 0x4000), 1, 9), rec(U, 24, 0x54, (0x2_0000, 0x1000), 0, 3)]
    }

    fn sealed_uploads(source: &Arc<Uploads>, timeline: &Counters, layouts: &dyn ImageLayouts, fresh: &Fresh) -> Sealed {
        let mut r = Residents::default();
        r.uploaded_images(source.clone(), timeline, layouts);
        r.seal(fresh, 0, 16).unwrap()
    }

    #[test]
    fn an_uploaded_home_binds_once_its_copies_are_done_in_the_claimed_layout() {
        let source = Uploads::new(uploads());
        let general = Claimed(vk::ImageLayout::GENERAL);
        // Queue 1 has not passed batch 9: T's home is left out (its view is not bound before its copies are done); U's is done.
        let s = sealed_uploads(&source, &Counters { done: [3, 8], lost: false }, &general, &CLEAN);
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_MISSING));
        let u = s.image(U).unwrap();
        assert_eq!(u.descriptor, ResolvedView { handle: vk::ImageView::from_raw(24), layout: vk::ImageLayout::GENERAL });
        assert_eq!(u.info[1], 2);
        // Once it has, T binds its own view in the claimed layout, with the class the store recorded.
        let s = sealed_uploads(&source, &Counters { done: [3, 9], lost: false }, &general, &CLEAN);
        let t = s.image(T).unwrap();
        assert_eq!(t.descriptor, ResolvedView { handle: vk::ImageView::from_raw(21), layout: vk::ImageLayout::GENERAL });
        assert_eq!(t.info[1], 2);
    }

    #[test]
    fn an_uploaded_home_is_refused_without_a_claim_counters_or_its_guest_bytes() {
        let source = Uploads::new(uploads());
        let done = Counters { done: [3, 9], lost: false };
        // No claim on the walk's queue: no layout is named, so nothing binds.
        let s = sealed_uploads(&source, &done, &owners::Unclaimed, &CLEAN);
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_LAYOUT_UNKNOWN));
        // A claim naming a layout a sampled descriptor cannot name is refused at seal.
        let s = sealed_uploads(&source, &done, &Claimed(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL), &CLEAN);
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_HANDLE));
        // A lost device: no counter says anything is done, and a lookup says so.
        let s = sealed_uploads(&source, &Counters { done: [3, 9], lost: true }, &Claimed(vk::ImageLayout::GENERAL), &CLEAN);
        assert!(s.image(U).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_COUNTERS_LOST));
        // The guest pages changed after the stamp the bytes were read after, or device work wrote the range: not the game's bytes.
        let changed = Fresh { changed: &[(0x1_0000, 0x1_0001)], written: &[(0x2_0000, 0x2_0001)] };
        let s = sealed_uploads(&source, &done, &Claimed(vk::ImageLayout::GENERAL), &changed);
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::GUEST_CHANGED));
        assert!(s.image(U).is_none());
        assert_eq!(s.last_miss(), Some(refusal::DEVICE_WRITTEN));
        // Value 0 (no batch) and a slot past the spine's queues never become homes, whatever the counters say.
        let odd = Uploads::new(uploads().into_iter().zip([0usize, MAX_QUEUES]).map(|(h, s)| ImageHomeRecord { value: if s == 0 { 0 } else { h.value }, slot: s, ..h }).collect());
        let s = sealed_uploads(&odd, &Counters { done: [u64::MAX, u64::MAX], lost: false }, &Claimed(vk::ImageLayout::GENERAL), &CLEAN);
        assert!(s.image(T).is_none() && s.image(U).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_MISSING));
    }

    #[test]
    fn a_census_tells_unclaimed_changed_and_lost_uploaded_homes_apart() {
        let source = Uploads::new(uploads());
        let done = Counters { done: [3, 9], lost: false };
        // Claimed and clean: both uploaded homes bind, nothing is refused.
        let c = sealed_uploads(&source, &done, &Claimed(vk::ImageLayout::GENERAL), &CLEAN).census();
        assert_eq!((c.bound_of(kind::IMAGE_UPLOADED), c.refused.len()), (2, 0));
        // No claim on the walk's queue: refused by that name, which is not a change of the bytes.
        let c = sealed_uploads(&source, &done, &owners::Unclaimed, &CLEAN).census();
        assert_eq!(c.bound_of(kind::IMAGE_UPLOADED), 0);
        assert_eq!(c.refused_by(kind::IMAGE_UPLOADED, refusal::IMAGE_LAYOUT_UNKNOWN), 2);
        assert_eq!(c.refused_by(kind::IMAGE_UPLOADED, refusal::GUEST_CHANGED), 0);
        // Claimed, but the pages moved after T's stamp and device work wrote U's range.
        let changed = Fresh { changed: &[(0x1_0000, 0x1_0001)], written: &[(0x2_0000, 0x2_0001)] };
        let c = sealed_uploads(&source, &done, &Claimed(vk::ImageLayout::GENERAL), &changed).census();
        assert_eq!(c.bound_of(kind::IMAGE_UPLOADED), 0);
        assert_eq!(c.refused_by(kind::IMAGE_UPLOADED, refusal::GUEST_CHANGED), 1);
        assert_eq!(c.refused_by(kind::IMAGE_UPLOADED, refusal::DEVICE_WRITTEN), 1);
        // A lost device read no upload: one named refusal, none bound.
        let c = sealed_uploads(&source, &Counters { done: [3, 9], lost: true }, &Claimed(vk::ImageLayout::GENERAL), &CLEAN).census();
        assert_eq!(c.bound_of(kind::IMAGE_UPLOADED), 0);
        assert_eq!(c.refused_by(kind::IMAGE_UPLOADED, refusal::IMAGE_COUNTERS_LOST), 1);
    }

    #[test]
    fn a_census_counts_registered_homes_by_kind_and_refusal() {
        let fresh = Fresh { changed: &[(0x2000, 0x2100)], written: &[(0x3000, 0x3010)] };
        let mut r = Residents::default();
        r.buffer(buffer_home(0x2000, 0x1000, 0, Content::Guest { stamp: 1 }));
        r.buffer(buffer_home(0x3000, 0x1000, 0x1000, Content::Guest { stamp: 1 }));
        r.buffer(buffer_home(0x6000, 0x1000, 0x2000, Content::Guest { stamp: 1 }));
        r.image(image_home(Content::Guest { stamp: 1 }));
        r.sampler(SamplerHome { ssharp: [1, 2, 3, 4], compare: true, sampler: vk::Sampler::from_raw(41) });
        r.attachment(depth_home());
        let c = r.seal(&fresh, 0, 16).unwrap().census();
        assert_eq!(c.bound_of(kind::BUFFER), 1);
        assert_eq!(c.refused_by(kind::BUFFER, refusal::GUEST_CHANGED), 1);
        assert_eq!(c.refused_by(kind::BUFFER, refusal::DEVICE_WRITTEN), 1);
        // A hand-registered image is not an uploaded one.
        assert_eq!((c.bound_of(kind::IMAGE_REGISTERED), c.bound_of(kind::IMAGE_UPLOADED)), (1, 0));
        assert_eq!((c.bound_of(kind::SAMPLER), c.bound_of(kind::ATTACHMENT)), (1, 1));
        // No windows were given: none is counted.
        assert_eq!(c.bound_of(kind::WINDOW) + c.refused.iter().filter(|(k, _, _)| *k == kind::WINDOW).count(), 0);
    }

    #[test]
    fn an_uploaded_home_withdrawn_after_seal_no_longer_binds_and_the_other_does() {
        let source = Uploads::new(uploads());
        let s = sealed_uploads(&source, &Counters { done: [3, 9], lost: false }, &Claimed(vk::ImageLayout::GENERAL), &CLEAN);
        assert!(s.image(T).is_some() && s.image(U).is_some());
        source.withdraw(21);
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_HOME_WITHDRAWN));
        // Control: the home the store still holds keeps binding.
        assert_eq!(s.image(U).unwrap().descriptor.handle.as_raw(), 24);
        // A registered (not uploaded) home is not the store's to withdraw.
        let mut r = Residents::default();
        r.uploaded_images(source.clone(), &Counters { done: [3, 9], lost: false }, &Claimed(vk::ImageLayout::GENERAL));
        r.image(image_home(Content::Guest { stamp: 1 }));
        let s = r.seal(&CLEAN, 0, 16).unwrap();
        source.withdraw(24);
        assert_eq!(s.image(T).unwrap().descriptor.handle.as_raw(), 21);
        assert!(s.image(U).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_HOME_WITHDRAWN));
    }

    #[test]
    fn a_view_handle_held_for_another_surface_at_seal_is_unowned() {
        let o = NumberedOwners::new(vec![(21, 0x9_0000, 1), (24, 0x2_0000, 2)]);
        let s = sealed_views(&o);
        assert!(s.image(T).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_UNOWNED));
        // Control: the one held over its own surface binds, and keeps binding when another view is withdrawn.
        assert!(s.image(U).is_some());
        o.withdraw(21, None);
        assert_eq!(s.image(U).unwrap().descriptor.handle.as_raw(), 24);
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_UNOWNED));
    }
}
