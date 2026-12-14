//! L4 (live present): the display buffer of a flip, copied inside the flip's own batch into a ring of engine-owned images that the
//! present worker blits to the swapchain.
//!
//! At a flip the gfx reader asks the image store for the surface of the display buffer (`ImageStore::written`: a command of the engine
//! wrote it). A surface of a format the display conversion knows ([`offscreen::DisplayLayout`]), of the display's size, under a format word that decodes
//! (`offscreen::display_for`: the word cut into fields whose values a source defines, the layout it names the image's, an HDR word only where the device offers its colour space), is copied with `vkCmdCopyImage` (same format both sides) into the next of
//! three present images, left in GENERAL, in the batch the flip closes. The ticket names that image; the worker blits it
//! (`vk::present::present`, which blits a GENERAL image in place).
//!
//! Why a copy and not the game's own image: the copy is the picture as it was at the flip, whatever the worker's timing and whatever the
//! next frame's draws do to the surface. Nothing is read back by the CPU.
//!
//! Output: the display word's decision (`offscreen::decide_noted`) rides with the ticket as `vk::present::Output` (the swapchain colour
//! space and the output pass's two switches: the sRGB encode of a linear word, the red-blue swap of a B-first float word). The worker
//! makes the swapchain in that space (`EXTENDED_SRGB_LINEAR_EXT` and `HDR10_ST2084_EXT` where the surface lists them, else the named
//! fallbacks of the decision) and runs the output pass (`vk::output`) only when a switch is set: a word that needs neither (the twelve SDR
//! words, an HDR10 word) presents with no extra work. Cost on the reader's flip path: the decision is a few compares; the device's colour
//! spaces are asked (a lock and a clone of a short list) only for a word that is not plain SDR.
//!
//! Order (Vulkan, vkCmdPipelineBarrier2: the scopes are "applied to operations that occurred earlier in submission order", and
//! queue submissions to one VkQueue start in order): the copy is in a batch the spine submits on the main queue before the sink is
//! called (`Spine::at_flip` waits for the submit), and the worker's present is submitted to the same VkQueue after it; its barrier makes the copy's
//! writes visible to the blit. A ticket keeps its ring slot leased until the consumer has queued its last read. The barrier before the
//! next copy then orders it after that read, even if the present worker took the ticket and waited a long time to acquire a swapchain image.
//!
//! No surface (G487, N8): a flip whose display address no command wrote and no image held is not a refusal any more. The PS5 scans out what
//! display memory holds, and nothing the engine can name is there, so the flip presents black: the ring image is cleared (`vkCmdClearColorImage`,
//! in the flip's own batch, in the ring's current format and size, or `R8G8B8A8_UNORM` where no ring of that size exists) and counted under
//! `display_unwritten`. The worker counts those apart (`presented_unwritten_black`, not `presented_new_picture`), so a run tells a game
//! image from this black. A flip with no display address or no showable size (the title's index -1 flip) still shows the last picture again.
//!
//! A display image of another size than the flip (G487, N8): the scan-out reads the registered rectangle, so the overlap (the smaller side
//! of each axis) is copied and the rest of the ring image is black (`display_size_overlap` counts those). An image of the flip's own size
//! copies exactly as before, with no clear.
//!
//! Memory (G487, N8 round 2): black is invented data, so a flip whose display address has no engine image is no longer shown as black when its
//! bytes can be read. The bytes at the address are the game's (a CPU or the movie decoder may have written them): the image store makes the
//! display image from guest memory by the flip's own size, pixel format word and tiling mode (`images::display_memory`, through its existing
//! texture upload and detile path) and `prepare_picked` copies it with [`Source::Memory`]. Counted `display_from_memory` (unproven: no command
//! that ran wrote it) and shown as `presented_from_memory`, apart from a game-drawn picture (`presented_new_picture`). Black stays only where the
//! address is not mapped at all (`prepare_unmapped`, counted `display_unmapped`). A display address inside a larger image, or a volume image,
//! is read by that image's own layout: `SrcAt` is where the picture starts (x, y, slice or layer), `Source::Window` marks it (`display_window`).
//!
//! Direct (N8c): a display buffer a descriptor cannot hold (a base that is not a multiple of 256, a linear pitch that is not a multiple of 256
//! bytes) is read at its exact byte address by the image store (`images::display_memory::display_direct`) into a buffer, and the present copies
//! that buffer into its ring image (`PresentOps::copy_buffer`, `vkCmdCopyBufferToImage` with the buffer's own row length: the copy at the byte
//! offset a PC engine would do). It is the same kind of picture as one made from memory (`display_from_memory`, shown as `presented_from_memory`) and
//! is also counted `display_direct`.
//!
//! Refusals, by name and counted: `present_not_written` (no command wrote the display surface; counted for every such flip, whether it then
//! presented black or, with no address or size, showed the last picture again),
//! Every `present_not_written` flip is also counted under one `display_absent_*` reason (`Absence`: no address, no image, an image of another base only, no writer, a writer that recorded nothing, authority of an earlier frame), told by the image store's own state; none is answered with another image.
//! `display_transfer` (a format not in `DisplayLayout`, a base that differs, an image with no handle or more than one depth slice, or a word the live present cannot carry: named by the field, `display_transfer:<field>`, as
//! `offscreen/display_word.rs` has it; a word outside the twelve public ones is not a refusal: it is drawn by the image's own format and counted `display_word_unlisted`), `present_ring_failed` (the images could not be made, or the sizes changed too often), `present_no_command_buffer`.

use crate::gpu::native_frame::hostlife::vk_lost;
use super::effects::FlipInfo;
use super::images::display_memory::Staged;
use super::issue::seam::{Recorder, Surface, Use};
use super::live_draw::RenderLeaf;
use super::offscreen;
use super::present::validation;
pub mod spaces;
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Refusal names of the live present.
pub mod name {
    pub const PRESENT_NOT_WRITTEN: &str = "present_not_written";
    /// A flip with a display address and a showable size but no surface: the ring image is cleared black and presented (counted, not a refusal).
    pub const DISPLAY_UNWRITTEN: &str = "display_unwritten";
    /// A flip whose display image has another size than the flip: the overlap is copied, the rest of the ring image is black.
    pub const DISPLAY_SIZE_OVERLAP: &str = "display_size_overlap";
    /// A flip with no engine image at its display address, shown from the bytes of guest memory there (unproven: no command that ran wrote them).
    pub const DISPLAY_FROM_MEMORY: &str = "display_from_memory";
    /// A flip whose display address is not mapped at all: nothing to read, the ring image is black.
    pub const DISPLAY_UNMAPPED: &str = "display_unmapped";
    /// A flip whose display address lies inside a larger image, or is a volume image's slice 0: copied from that image's own coordinates.
    pub const DISPLAY_WINDOW: &str = "display_window";
    /// A flip whose bytes could not be read as a display image by name (`note_memory_refused`).
    pub const DISPLAY_MEMORY_REFUSED: &str = "display_memory_refused";
    pub const DISPLAY_TRANSFER: &str = super::super::issue::seam::hole::DISPLAY_TRANSFER;
    pub const PRESENT_RING_FAILED: &str = "present_ring_failed";
    pub const PRESENT_NO_COMMAND_BUFFER: &str = "present_no_command_buffer";
    /// A flip whose display surface a command wrote, but whose contents the image store does not prove (`ImageStore::display_source` named why: a
    /// color load hole). No copy is recorded and the worker shows the last picture again. Apart from `present_not_written` (no command wrote it).
    pub const PRESENT_DISPLAY_UNPROVEN: &str = "present_display_unproven";
    /// A new copy would replace the picture of a ticket a consumer still holds.
    pub const PRESENT_RING_BUSY: &str = "present_ring_busy";
    /// A flip a newer one replaced in the latest-wins mailbox before the worker took it.
    pub const PRESENT_FLIP_REPLACED: &str = "present_flip_replaced";
    /// A flip with no display buffer (index -1): nothing is presented, the last picture stays.
    pub const PRESENT_FLIP_BLANK: &str = "present_flip_blank";
    /// A flip whose buffer has no width or no height.
    pub const PRESENT_FLIP_UNSIZED: &str = "present_flip_unsized";
    /// A flip with a side beyond `present::MAX_SIDE`.
    pub const PRESENT_FLIP_OVERSIZED: &str = "present_flip_oversized";
}

/// A present image the flip's batch copied the display buffer into: what the worker blits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ticket {
    /// The raw `VkImage` of the ring's image, left in GENERAL.
    pub image: u64,
    /// The raw `VkFormat` of both images.
    pub format: i32,
    pub width: u32,
    pub height: u32,
    /// The ring index (0..`RING`).
    pub index: u8,
    /// How the worker shows the image: the swapchain colour space and the output pass the display word's decision asks for
    /// (`offscreen::Decision`). `Output::SDR` (the saved word's) is the image as it is, with no pass.
    pub output: crate::gpu::vk::present::Output,
    // Each slot has one owner in the ring. A ticket pins it while a consumer may still queue reads.
    pub(super) lease: Option<Arc<SlotLease>>,
}

#[derive(Debug, Default)]
pub(super) struct SlotLease {
    copy: Option<validation::CopyId>,
    associated_flip: AtomicU64,
    /// What the slot's picture is (`KIND_*`), set at each ticket: a copy of a game image, the black of a flip with no display surface, a picture
    /// made from guest memory, or the black of an unmapped address.
    kind: std::sync::atomic::AtomicU8,
    #[cfg(test)]
    source: Option<DisplayRead>,
}

impl PartialEq for SlotLease {
    fn eq(&self, other: &Self) -> bool {
        self.copy == other.copy
    }
}

impl Eq for SlotLease {}

impl Ticket {
    pub(crate) fn validation_copy(&self) -> Option<validation::CopyId> {
        self.lease.as_ref().and_then(|lease| lease.copy)
    }

    /// True: this ticket is the black picture of a flip no command wrote a display surface for, or of one whose address is not mapped (not a
    /// game image, not memory contents).
    pub(crate) fn is_unwritten(&self) -> bool {
        self.lease.as_ref().is_some_and(|lease| matches!(lease.kind.load(Ordering::Relaxed), KIND_BLACK | KIND_UNMAPPED))
    }

    /// True: this ticket is a picture made from the game's memory at the display address (`display_from_memory`): no command that ran wrote it,
    /// so it is not a game-drawn picture, and it is not black either.
    pub(crate) fn is_from_memory(&self) -> bool {
        self.lease.as_ref().is_some_and(|lease| lease.kind.load(Ordering::Relaxed) == KIND_MEMORY)
    }

    pub(super) fn associate(&self, flip: u64, address: u64, width: u32, height: u32) -> bool {
        let Some(copy) = self.validation_copy() else { return true };
        if flip == 0 || !copy.matches(address, width, height) {
            copy.rejected("present_copy_flip_mismatch");
            return false;
        }
        let lease = self.lease.as_ref().expect("a copy ID belongs to a lease");
        if lease.associated_flip.compare_exchange(0, flip, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            copy.rejected("present_copy_already_associated");
            return false;
        }
        copy.associate(flip, address, width, height);
        #[cfg(test)]
        if let Some(proof) = &lease.source {
            use super::resource::fixtures::joined::proof::{Event, observe};
            observe(|| Event::Display {
                copy, ordinal: flip, address, operation: proof.operation, source: proof.versions.clone(),
            });
        }
        true
    }
}

/// The exact ordered read used by a display copy, before creating an ID for it.
#[derive(Debug)]
pub(crate) struct DisplayRead {
    surface: Surface,
    operation: super::resource::Operation,
    versions: Vec<super::resource::VersionId>,
}

impl DisplayRead {
    pub(crate) fn pin(
        arena: &dyn super::issue::seam::Arena,
        images: &mut dyn super::issue::seam::ImageStore,
        region: super::resource::Region,
        operation: super::resource::Operation,
    ) -> Result<Self, &'static str> {
        use super::resource::{Access, Dependency, Producer, Resource};
        let Resource::Image { surface, span, .. } = region.resource else {
            return Err("display_source_image_required");
        };
        if (span.lo, span.hi, span.first, span.count) != (0, 0, 0, 1)
            || region.rect.is_some() || region.z.is_some() || region.samples.is_some()
            || surface.aspect != vk::ImageAspectFlags::COLOR
        {
            return Err("display_source_view_incomplete");
        }
        let access = Access::Gpu { op: operation, usage: Use::TransferSrc };
        let runs = super::resolve::resident_runs(arena, images, region)?;
        if arena.visibility()?.check(access, region, &runs)? != Dependency::Ready {
            return Err("present_source_dependency_pending");
        }
        let mut pieces = Vec::new();
        images.with_history(&mut |history| history.inspect_image(region, &runs, access, None, &mut |piece, version| {
            let writer = match &version.producer {
                Producer::Gpu { write, .. } => Some(write.declaration().op),
                Producer::Host { .. } => None,
            };
            pieces.push((piece, version.id, writer));
            Ok(())
        }))?;
        if pieces.is_empty() {
            return Err("display_source_version_missing");
        }
        let order = arena.queue_order()?;
        for &(_, _, writer) in &pieces {
            if let Some(writer) = writer && order.dependency(writer, access).map_err(|stop| stop.0)? != Dependency::Ready {
                return Err("present_source_dependency_pending");
            }
        }
        let mut versions = Vec::new();
        images.with_history(&mut |history| {
            for &(piece, id, _) in &pieces {
                let end = super::resource::checked_end(piece.bytes)?;
                for &run in &runs {
                    let bytes = super::resolve::backing_bytes(run);
                    let base = piece.bytes.base.max(bytes.base);
                    let end = end.min(super::resource::checked_end(bytes)?);
                    if base < end {
                        let bytes = super::compute::GuestRange { base, len: end - base };
                        history.revalidate(id, super::resource::Region { bytes, ..piece }, run.clip(bytes)?, access)?;
                    }
                }
                history.retain(id, operation.batch)?;
                versions.push(id);
            }
            Ok(())
        })?;
        versions.sort_unstable_by_key(|id| id.0);
        versions.dedup();
        Ok(Self { surface, operation, versions })
    }
}

/// What a ring slot's picture is (`SlotLease::kind`).
const KIND_GAME: u8 = 0;
const KIND_BLACK: u8 = 1;
const KIND_MEMORY: u8 = 2;
const KIND_UNMAPPED: u8 = 3;

/// Where in the image behind a display surface the picture starts: the texel (x, y) of level 0, and the array layer or volume slice. All zero
/// is the corner of the first layer or slice, which is where every copy before this one started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SrcAt {
    pub x: u32,
    pub y: u32,
    /// The slice of a volume image (a 3D image: its slice 0 is the display).
    pub z: u32,
    /// The layer of an array image.
    pub layer: u32,
}

/// Where the bytes of a picture came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// An engine image at the display address: a command that ran wrote it, or the store held it (the display as before).
    Game,
    /// An image the store made from guest memory at the display address (no engine image covered it): unproven, counted `display_from_memory`.
    Memory,
    /// An image of another base holds the display address inside it: the picture is its sub-rectangle at `SrcAt` (`display_window`).
    Window,
}

/// Images in the ring: the worker may still blit one while the next flip's copy fills another and a third waits.
pub const RING: usize = 3;
/// Rings made in a process (one per display format and size; an old ring stays alive because a blit queued from it may not be done).
const RINGS_MAX: usize = 4;

static TICKETED: AtomicU64 = AtomicU64::new(0);
static NOT_WRITTEN: AtomicU64 = AtomicU64::new(0);
static TRANSFER: AtomicU64 = AtomicU64::new(0);
static RING_FAILED: AtomicU64 = AtomicU64::new(0);
static NO_CB: AtomicU64 = AtomicU64::new(0);
static RING_BUSY: AtomicU64 = AtomicU64::new(0);
static UNPROVEN: AtomicU64 = AtomicU64::new(0);
static UNWRITTEN: AtomicU64 = AtomicU64::new(0);
static SIZE_OVERLAP: AtomicU64 = AtomicU64::new(0);
static FROM_MEMORY: AtomicU64 = AtomicU64::new(0);
static UNMAPPED: AtomicU64 = AtomicU64::new(0);
static WINDOW: AtomicU64 = AtomicU64::new(0);
static VOLUME_SLICE: AtomicU64 = AtomicU64::new(0);
static MEMORY_REFUSED: AtomicU64 = AtomicU64::new(0);
static DIRECT: AtomicU64 = AtomicU64::new(0);

/// Why the image store holds no surface to copy at a flip's display address (`ImageStore::display_source` answered `Ok(None)`: the flips
/// `present_not_written` counts). The store's own state tells them apart; every one presents black (`display_unwritten`) and none is ever
/// replaced by another image (an image of another base, another size or an earlier frame is not this flip's display buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Absence {
    /// The flip names address 0: there is no display address to look up.
    NoAddress,
    /// No image of the store is at the address, and none holds it inside its backing: nothing made it.
    NoImage,
    /// No image is at the address, but one of another base holds it inside its backing. Not an identical backing, so never the picture.
    OtherBase,
    /// An image is at the address and nothing fetched it for writing, in this frame or an earlier one.
    NoWriter,
    /// An image is at the address and a command fetched it for writing this frame, but no recorded work wrote it (the writer was refused or skipped).
    WriterUnrecorded,
    /// An image is at the address, no command of this frame recorded a write, and what it holds comes from an earlier frame or a shape that
    /// wrote its bytes before (or the save's bytes differ from the ones it was filled from): authority of another time, not of this flip.
    StaleAuthority,
}

/// What the image store knows about a flip's display address when it has no recorded surface there (`Absence::classify`'s input).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayFacts {
    pub address: u64,
    /// An image is at exactly this base and has a bound surface.
    pub image: bool,
    /// An image of another base has this address inside its backing range.
    pub inside_other: bool,
    /// A command fetched the image for writing this frame, or a refused or skipped one would have written it.
    pub attempted: bool,
    /// The image was written by recorded work of an earlier frame or shape, or its saved bytes differ from the ones it was filled from.
    pub earlier_authority: bool,
}

impl Absence {
    pub const ALL: [Absence; 6] = [Absence::NoAddress, Absence::NoImage, Absence::OtherBase, Absence::NoWriter, Absence::WriterUnrecorded, Absence::StaleAuthority];

    /// The one reason the facts give. A writer of this frame outranks an older authority, which outranks no writer at all.
    pub fn classify(f: DisplayFacts) -> Absence {
        if f.address == 0 {
            Absence::NoAddress
        } else if !f.image {
            if f.inside_other { Absence::OtherBase } else { Absence::NoImage }
        } else if f.attempted {
            Absence::WriterUnrecorded
        } else if f.earlier_authority {
            Absence::StaleAuthority
        } else {
            Absence::NoWriter
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Absence::NoAddress => "display_absent_no_address",
            Absence::NoImage => "display_absent_no_image",
            Absence::OtherBase => "display_absent_other_base",
            Absence::NoWriter => "display_absent_no_writer",
            Absence::WriterUnrecorded => "display_absent_writer_unrecorded",
            Absence::StaleAuthority => "display_absent_stale_authority",
        }
    }
}

static ABSENT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A flip whose display address has no recorded surface, counted under its reason (one relaxed add, on the absence path only). Told by the
/// image store as it answers; the ticket path is not entered, so nothing is recorded and no picture is made.
pub fn note_absence(a: Absence) {
    ABSENT[a as usize].fetch_add(1, Ordering::Relaxed);
}

/// The flips counted under each [`Absence`], in the order of `Absence::ALL`.
pub fn absence_counts() -> [u64; 6] {
    std::array::from_fn(|i| ABSENT[i].load(Ordering::Relaxed))
}

fn absence_tokens() -> String {
    let counts = absence_counts();
    Absence::ALL.iter().zip(counts).map(|(a, n)| format!("{}={n}", a.name())).collect::<Vec<_>>().join(" ")
}

/// What the present worker handed to the swapchain for one flip. `presented` counts every flip the swapchain took, whatever it showed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    /// The picture a ticket carried: the copy of this flip's display buffer, recorded by the live engine.
    NewPicture,
    /// The last native picture again (a flip with no display address or showable size, or one whose copy was refused): no new picture, no new game data.
    RepeatPicture,
    /// A repeat explicitly requested by the game.
    GameRepeat,
    /// The previous image presented because the requested fresh copy was refused.
    RefusedRepeat,
    /// The hue clear: no native picture existed yet, so the worker made one. Not a game image.
    HueClear,
    /// The black picture of a flip no command wrote a display surface for (`display_unwritten`), or whose address is not mapped
    /// (`display_unmapped`). Not a game image.
    UnwrittenBlack,
    /// A picture made from the game's memory at the display address (`display_from_memory`): the bytes are the game's, but no command that ran
    /// wrote them. Not a game-drawn image and not black.
    FromMemory,
}

static SHOWN_NEW: AtomicU64 = AtomicU64::new(0);
static SHOWN_REPEAT: AtomicU64 = AtomicU64::new(0);
static SHOWN_GAME_REPEAT: AtomicU64 = AtomicU64::new(0);
static SHOWN_REFUSED_REPEAT: AtomicU64 = AtomicU64::new(0);
static SHOWN_CLEAR: AtomicU64 = AtomicU64::new(0);
static SHOWN_BLACK: AtomicU64 = AtomicU64::new(0);
static SHOWN_MEMORY: AtomicU64 = AtomicU64::new(0);
static SHOWN_FAILED: AtomicU64 = AtomicU64::new(0);

/// The present worker's flip ended: `ok` is that the swapchain took the frame (its present was queued; no wait for the display). Counted by
/// what was shown, so `presented` can be read against the pictures that came from the game.
pub fn note_shown(kind: Shown, ok: bool) {
    let counter = if !ok {
        &SHOWN_FAILED
    } else {
        match kind {
            Shown::NewPicture => &SHOWN_NEW,
            Shown::RepeatPicture => &SHOWN_REPEAT,
            Shown::GameRepeat => &SHOWN_GAME_REPEAT,
            Shown::RefusedRepeat => &SHOWN_REFUSED_REPEAT,
            Shown::HueClear => &SHOWN_CLEAR,
            Shown::UnwrittenBlack => &SHOWN_BLACK,
            Shown::FromMemory => &SHOWN_MEMORY,
        }
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// The flips of each kind the swapchain took, and the ones it did not: (new picture, repeated picture, hue clear, failed). A new picture is
/// a copy of a game image; the black of `display_unwritten` is counted apart (`SHOWN_BLACK`, the row's `presented_unwritten_black`).
pub fn shown_counts() -> (u64, u64, u64, u64) {
    let (unknown, game, refused) = repeat_counts();
    (SHOWN_NEW.load(Ordering::Relaxed), unknown + game + refused, SHOWN_CLEAR.load(Ordering::Relaxed), SHOWN_FAILED.load(Ordering::Relaxed))
}

fn repeat_counts() -> (u64, u64, u64) {
    (
        SHOWN_REPEAT.load(Ordering::Relaxed),
        SHOWN_GAME_REPEAT.load(Ordering::Relaxed),
        SHOWN_REFUSED_REPEAT.load(Ordering::Relaxed),
    )
}

/// The `NFRAME LIVE` row's present part: copies ticketed, flips shown again (nothing wrote the display surface), refused transfers, the
/// ring's failures, the swapchain's own count of flips lost (`present_dropped`), and the flips the display does not show by name
/// (`present_flip_replaced`, `present_flip_blank`, `present_flip_unsized`, `present_flip_oversized`; `present::Lost`).
pub fn row() -> String {
    let (presented, dropped) = (*super::present::totals())();
    let (unknown, game, refused) = repeat_counts();
    let repeat = unknown + game + refused;
    let new_picture = SHOWN_NEW.load(Ordering::Relaxed);
    let clear = SHOWN_CLEAR.load(Ordering::Relaxed);
    let failed = SHOWN_FAILED.load(Ordering::Relaxed);
    let black = SHOWN_BLACK.load(Ordering::Relaxed);
    let from_memory = SHOWN_MEMORY.load(Ordering::Relaxed);
    let volume_slice = VOLUME_SLICE.load(Ordering::Relaxed);
    let direct = DIRECT.load(Ordering::Relaxed);
    format!(
        "present_ticketed={} present_not_written={} display_transfer={} present_ring_failed={} present_no_command_buffer={} presented={presented} presented_new_picture={new_picture} presented_repeat_picture={repeat} presented_hue_clear={clear} present_attempt_failed={failed} {}={} {}={} {}={} {}={} {}={} {}={} {}={} {}={} display_volume_slice={volume_slice} display_direct={direct} presented_unwritten_black={black} presented_from_memory={from_memory} {} {} presented_game_repeat={game} presented_refused_repeat={refused} presented_unclassified_repeat={unknown} present_dropped={dropped} {}",
        TICKETED.load(Ordering::Relaxed),
        NOT_WRITTEN.load(Ordering::Relaxed),
        TRANSFER.load(Ordering::Relaxed),
        RING_FAILED.load(Ordering::Relaxed),
        NO_CB.load(Ordering::Relaxed),
        name::PRESENT_RING_BUSY,
        RING_BUSY.load(Ordering::Relaxed),
        name::PRESENT_DISPLAY_UNPROVEN,
        UNPROVEN.load(Ordering::Relaxed),
        name::DISPLAY_UNWRITTEN,
        UNWRITTEN.load(Ordering::Relaxed),
        name::DISPLAY_SIZE_OVERLAP,
        SIZE_OVERLAP.load(Ordering::Relaxed),
        name::DISPLAY_FROM_MEMORY,
        FROM_MEMORY.load(Ordering::Relaxed),
        name::DISPLAY_UNMAPPED,
        UNMAPPED.load(Ordering::Relaxed),
        name::DISPLAY_WINDOW,
        WINDOW.load(Ordering::Relaxed),
        name::DISPLAY_MEMORY_REFUSED,
        MEMORY_REFUSED.load(Ordering::Relaxed),
        absence_tokens(),
        offscreen::note_tokens(),
        super::present::lost_tokens(super::present::lost_counts())
    )
}

/// Format words refused `display_transfer:<field>`: (word, flips refused), the first `REFUSED_WORDS_MAX` distinct ones.
static REFUSED_WORDS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// A flip whose display surface has no proof of its contents, counted under `present_display_unproven`, once per flip: the store accepted
/// it under G487 carry (a colour load hole, or the image held where no command that ran wrote), the strict store refused it by name, or
/// the N8 pick of a display with no engine image was unproven. A missing proof in the ordered display read (`DisplayRead::pin`) does not
/// count it again: the flip still records its copy from the engine's own image, and the hole is noted by name. A flip whose copy cannot
/// be recorded (no command buffer, a recording that is not the copy's own) has no ticket and is in its hole's name. One relaxed add.
pub fn note_display_unproven() {
    UNPROVEN.fetch_add(1, Ordering::Relaxed);
}
const REFUSED_WORDS_MAX: usize = 8;

/// A flip whose bytes the image store could not read as a display image, by name (a pixel word with no size class, a tiling mode the SDK does
/// not define, an address a descriptor cannot hold, or the store's own refusal of the texture): counted under `display_memory_refused`, and
/// each distinct name logged once. The flip shows the last picture again. The refusing reader's own holes carry the same name.
pub fn note_memory_refused(why: &'static str) {
    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    MEMORY_REFUSED.fetch_add(1, Ordering::Relaxed);
    let mut seen = SEEN.lock();
    if seen.len() < 16 && !seen.contains(&why) {
        seen.push(why);
        crate::info!("live present: a display address with no engine image could not be read from memory: {why} (display_memory_refused)");
    }
}

/// A flip under a format word that was refused by field `field`: counted under its own word, the first time logged by word and field.
fn note_refused_word(word: u64, field: offscreen::Field) {
    let mut g = REFUSED_WORDS.lock();
    if let Some(e) = g.iter_mut().find(|(w, _)| *w == word) {
        e.1 += 1;
    } else if g.len() < REFUSED_WORDS_MAX {
        g.push((word, 1));
        drop(g);
        crate::warn!("live present: display format word {word:#018x} is refused ({}): its flips show the last picture", field.name());
    }
}

/// The refused format words with their flip counts, in the order first seen.
pub fn refused_words() -> Vec<(u64, u64)> {
    REFUSED_WORDS.lock().clone()
}

/// The device calls of the present (a fake in the tests).
pub trait PresentOps: Send + Sync {
    /// `RING` images of `format`, `w` x `h` (transfer source and destination), not in any layout yet.
    fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String>;
    /// Copies the `w` x `h` texels of `src` (in TRANSFER_SRC_OPTIMAL) that start at `at` (the texel, and the layer or volume slice: all zero is the
    /// corner of the first layer) to the corner of `dst` (left in GENERAL) in `cb`, outside a rendering instance. `first`: the image has no
    /// layout yet (UNDEFINED).
    fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool, at: SrcAt);
    /// Copies the `w` x `h` texels of the buffer `src` that start at byte `offset` to the corner of `dst` (left in GENERAL) in `cb`, outside a
    /// rendering instance. `row_length` is the distance in texels between two rows of the buffer (`VkBufferImageCopy::bufferRowLength`; 0 means
    /// tightly packed); `offset` is a multiple of the texel size. `first`: the image has no layout yet (UNDEFINED).
    #[allow(clippy::too_many_arguments)]
    fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, offset: u64, dst: vk::Image, w: u32, h: u32, row_length: u32, first: bool);
    /// Clears all of `dst` to opaque black (left in GENERAL) in `cb`, outside a rendering instance: the picture of a flip with no display
    /// surface, and the part of a ring image outside a smaller display image's copy. `first`: the image has no layout yet (UNDEFINED).
    fn clear(&self, cb: vk::CommandBuffer, dst: vk::Image, first: bool);
    /// The swapchain colour spaces the device offers (asked only for a word that is HDR). The default is the one every surface has,
    /// `SRGB_NONLINEAR`: an HDR word then gets its named fallback. `VkPresentOps` answers what the present surface offers.
    fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
        vec![vk::ColorSpaceKHR::SRGB_NONLINEAR]
    }
}

/// [`PresentOps`] on the process's Vulkan device.
pub struct VkPresentOps;

impl PresentOps for VkPresentOps {
    /// What `vkGetPhysicalDeviceSurfaceFormatsKHR` reported for the present surface (`spaces`), `SRGB_NONLINEAR` by name where it was not asked or failed.
    fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
        spaces::offered()
    }

    fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
        let c = crate::gpu::vk::ctx();
        let mut out = Vec::with_capacity(RING);
        for _ in 0..RING {
            let ici = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
            // (The ring lives as long as the process, as the engine's other long-lived images do not: no handle to free it with is kept.)
            let image = unsafe { c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")) }.map_err(|e| format!("create present image {w}x{h}: {e}"))?;
            // Device-local memory from the shared image placer (a range of a block, or an allocation of its own where the device requires one).
            if let Err(e) = super::images::SharedPlacer::default().bind_on(c, image) {
                unsafe { super::bindless::destroy_owned_image(&c.device, image) };
                return Err(format!("present image memory: {e}"));
            }
            out.push(image);
        }
        Ok(out)
    }

    fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool, at: SrcAt) {
        let c = crate::gpu::vk::ctx();
        let dst_layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        // The source's layer is the array layer of an array image (a volume image has one layer and takes its slice in the offset's z). Vulkan
        // vkCmdCopyImage: a copy between a 3D and a 2D image takes layerCount 1 and an extent depth of 1 for the slice.
        let src_layers = vk::ImageSubresourceLayers { base_array_layer: at.layer, ..dst_layers };
        let region = vk::ImageCopy {
            src_subresource: src_layers, src_offset: vk::Offset3D { x: at.x as i32, y: at.y as i32, z: at.z as i32 },
            dst_subresource: dst_layers, dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: w, height: h, depth: 1 },
        };
        let before = ring_before(dst, first);
        let after = ring_after(dst);
        unsafe {
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&before));
            c.device.cmd_copy_image(cb, src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::GENERAL, &[region]);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&after));
        }
    }

    fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, offset: u64, dst: vk::Image, w: u32, h: u32, row_length: u32, first: bool) {
        let c = crate::gpu::vk::ctx();
        // Vulkan, `VkBufferImageCopy`: "bufferRowLength and bufferImageHeight specify in texels a subregion of a larger two- or three-dimensional
        // image in buffer memory"; a row length of 0 is `imageExtent.width`, and a non-zero one must be at least that. The image is in GENERAL.
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .buffer_row_length(row_length)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_offset(vk::Offset3D::default())
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        let before = ring_before(dst, first);
        let after = ring_after(dst);
        unsafe {
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&before));
            c.device.cmd_copy_buffer_to_image(cb, src, dst, vk::ImageLayout::GENERAL, &[region]);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&after));
        }
    }

    fn clear(&self, cb: vk::CommandBuffer, dst: vk::Image, first: bool) {
        let c = crate::gpu::vk::ctx();
        let before = ring_before(dst, first);
        let after = ring_after(dst);
        // Opaque black, as the display shows memory no one wrote. (vkCmdClearColorImage: the image has TRANSFER_DST usage and is in GENERAL.)
        let black = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
        unsafe {
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&before));
            c.device.cmd_clear_color_image(cb, dst, vk::ImageLayout::GENERAL, &black, &[ring_range()]);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&after));
        }
    }
}

fn ring_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

/// Before a write to a ring image: every earlier use of the image (an earlier copy or clear, the worker's blit of it) is done; the write is
/// ordered after. `first`: the image has no layout yet.
fn ring_before(dst: vk::Image, first: bool) -> [vk::ImageMemoryBarrier2<'static>; 1] {
    [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(if first { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL })
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(dst)
        .subresource_range(ring_range())]
}

/// After a write to a ring image: the write is visible to every later command (the next write, the worker's blit, on the same queue).
fn ring_after(dst: vk::Image) -> [vk::ImageMemoryBarrier2<'static>; 1] {
    [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(dst)
        .subresource_range(ring_range())]
}

struct Ring {
    format: vk::Format,
    w: u32,
    h: u32,
    images: Vec<vk::Image>,
    /// Which images have been copied into (the first copy leaves UNDEFINED).
    used: [bool; RING],
    leases: [Arc<SlotLease>; RING],
}

/// The gfx queue's present: the ring and the rule that decides what a flip shows.
pub struct Presenter {
    ops: Box<dyn PresentOps>,
    rings: Vec<Ring>,
    cur: Option<usize>,
    next: usize,
    /// The swapchain colour space of the last picture ticketed: a black picture is shown in it, so a no-surface flip between HDR pictures does
    /// not make the worker remake the swapchain (black is black in every space; SDR until a ticket says otherwise).
    last_space: vk::ColorSpaceKHR,
    #[cfg(test)]
    observe_copies: bool,
}

/// What a flip's ring image is filled with.
#[derive(Clone, Copy)]
enum Fill {
    /// All black: the flip has no display surface and nothing was read from memory for it.
    Black,
    /// All black: the display address is not mapped at all (nothing to read).
    Unmapped,
    /// A copy of `src` (the image behind the display surface, of guest base `base`), `overlap` texels wide and high, from `at`; the rest
    /// of the ring image is black when the overlap is smaller than the flip.
    Copy { src: vk::Image, aspect: vk::ImageAspectFlags, base: u64, overlap: (u32, u32), at: SrcAt, from: Source },
    /// A copy of the buffer `Staged` names (the bytes the image store read at the exact display address, `display_direct`), the flip's size or
    /// the part of it the buffer covers; the rest of the ring image is black.
    Staged(Staged),
}

/// The format of a black picture's ring when no ring of the flip's size exists yet: opaque 8-bit, blittable on every device (the worker's own
/// clear image uses it too).
const BLACK_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

impl Presenter {
    pub fn new(ops: Box<dyn PresentOps>) -> Presenter {
        Presenter {
            ops, rings: Vec::new(), cur: None, next: 0, last_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            #[cfg(test)]
            observe_copies: false,
        }
    }

    /// The ring of this format and size: the current one, one made before for it, or a new one.
    fn ring_for(&mut self, format: vk::Format, w: u32, h: u32) -> Result<usize, &'static str> {
        if let Some(i) = self.cur.filter(|&i| (self.rings[i].format, self.rings[i].w, self.rings[i].h) == (format, w, h)) {
            return Ok(i);
        }
        if let Some(i) = self.rings.iter().position(|r| (r.format, r.w, r.h) == (format, w, h)) {
            self.cur = Some(i);
            return Ok(i);
        }
        if self.rings.len() >= RINGS_MAX {
            RING_FAILED.fetch_add(1, Ordering::Relaxed);
            return Err(name::PRESENT_RING_FAILED);
        }
        match self.ops.make(format, w, h) {
            Ok(images) if images.len() == RING => {
                self.rings.push(Ring { format, w, h, images, used: [false; RING], leases: std::array::from_fn(|_| Arc::new(SlotLease::default())) });
                self.cur = Some(self.rings.len() - 1);
                Ok(self.rings.len() - 1)
            }
            other => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("live present: {}", other.err().unwrap_or_else(|| "the ring has the wrong number of images".into())));
                RING_FAILED.fetch_add(1, Ordering::Relaxed);
                Err(name::PRESENT_RING_FAILED)
            }
        }
    }

    /// The ring a black picture of this size goes into: the current ring or any ring of the size (whatever its format: black is black), else
    /// a new one in `BLACK_FORMAT`. No new ring where one fits, so a flip with no surface does not use up `RINGS_MAX`.
    fn ring_for_size(&mut self, w: u32, h: u32) -> Result<usize, &'static str> {
        if let Some(i) = self.cur.filter(|&i| (self.rings[i].w, self.rings[i].h) == (w, h)) {
            return Ok(i);
        }
        if let Some(i) = self.rings.iter().position(|r| (r.w, r.h) == (w, h)) {
            self.cur = Some(i);
            return Ok(i);
        }
        self.ring_for(BLACK_FORMAT, w, h)
    }

    /// The flip's picture: `surface` is what the image store holds as written at the display buffer's address. Records the copy into
    /// `rec`'s open batch and returns the ticket, or names why the flip shows no new picture. Nothing is recorded for a refusal.
    pub fn prepare(&mut self, surface: Option<Surface>, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        self.prepare_source(Ok(surface), info, rec, leaf)
    }

    /// Accept only the image store's proven display source. Preserve its
    /// original refusal when coverage or a producer is missing.
    pub(crate) fn prepare_source(&mut self, source: Result<Option<Surface>, &'static str>, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        let surface = source.inspect_err(|_| note_display_unproven())?;
        self.prepare_copy(surface, info, rec, leaf, None, SrcAt::default(), Source::Game)
    }

    pub(crate) fn prepare_ordered(&mut self, source: DisplayRead, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        self.prepare_copy(Some(source.surface), info, rec, leaf, Some(source), SrcAt::default(), Source::Game)
    }

    /// The picture the image store chose when no engine image was written at the display address (`images::display_memory`): `surface` is an
    /// image the store made from the game's memory there (`Source::Memory`: unproven, counted `display_from_memory`), or an image of another
    /// base that holds the address inside it, read from `at` by its own layout (`Source::Window`: counted `display_window`). `Source::Game` is
    /// `prepare`'s own case. One flip, one copy, in the flip's batch; no CPU read.
    pub(crate) fn prepare_picked(&mut self, surface: Surface, at: SrcAt, from: Source, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        if from != Source::Game {
            // No command that ran wrote the display surface: `present_not_written` keeps its meaning for every such flip.
            NOT_WRITTEN.fetch_add(1, Ordering::Relaxed);
        }
        self.prepare_copy(Some(surface), info, rec, leaf, None, at, from)
    }

    /// The picture the image store read at the exact display address (`images::display_memory::display_direct`: a base or a linear pitch a
    /// descriptor cannot hold): `staged` names the buffer, copied into the ring image with the buffer's own row length. The same decision as a
    /// picture made from memory (`prepare_copy`, `Source::Memory`): a B-first word is the red-first image through the red-blue swap, the word's
    /// field is refused by name where the device cannot show it. Counted `display_from_memory` and `display_direct`. One flip, one copy, in the
    /// flip's batch; no CPU read here.
    pub(in crate::gpu::native_frame) fn prepare_staged(&mut self, staged: Staged, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        // No command that ran wrote the display surface: `present_not_written` keeps its meaning for every such flip.
        NOT_WRITTEN.fetch_add(1, Ordering::Relaxed);
        let b_first = (info.pixel_format >> 24) & 0xFF == 0x00;
        let word = if b_first { (info.pixel_format & !(0xFFu64 << 24)) | (0x22u64 << 24) } else { info.pixel_format };
        let (mut decided, mut notes) = offscreen::decide_noted(word, staged.format, &[vk::ColorSpaceKHR::SRGB_NONLINEAR]);
        if matches!(decided, Err(offscreen::Field::HdrNotOffered | offscreen::Field::HdrNotCarried)) || decided.is_ok_and(|d| d.encode_srgb) {
            (decided, notes) = offscreen::decide_noted(word, staged.format, &self.ops.colour_spaces());
        }
        if decided.is_err() || staged.buffer == vk::Buffer::null() || staged.width == 0 || staged.height == 0 {
            TRANSFER.fetch_add(1, Ordering::Relaxed);
            return Err(match decided {
                Err(f) => {
                    if f != offscreen::Field::ImageFormat {
                        note_refused_word(info.pixel_format, f);
                    }
                    f.name()
                }
                Ok(_) => name::DISPLAY_TRANSFER,
            });
        }
        offscreen::count_notes(notes);
        let ring = self.ring_for(staged.format, info.width, info.height)?;
        let output = decided.map_or(crate::gpu::vk::present::Output::SDR, |d| crate::gpu::vk::present::Output { space: d.space, encode_srgb: d.encode_srgb, swap_rb: d.swap_rb || b_first });
        self.issue(ring, info, Fill::Staged(staged), output, rec, leaf, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_copy(&mut self, surface: Option<Surface>, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf, source: Option<DisplayRead>, at: SrcAt, from: Source) -> Result<Ticket, &'static str> {
        let Some(s) = surface else {
            NOT_WRITTEN.fetch_add(1, Ordering::Relaxed);
            return self.prepare_black(info, rec, leaf);
        };
        // A surface written, but its format is not the display's, or the word cannot be shown for it (the decision `final_copy`
        // takes too, `offscreen::decide_noted`): a refused word is named by its field and counted under its own word, on the refusal path
        // only. The SDR spaces are all a word needs unless it is HDR or linear float, so the device is asked only then. A word outside the
        // twelve public ones is drawn by the image's own format and counted (`display_word_unlisted` and the field notes), once per flip.
        // A size that differs is not a refusal (N8): the scan-out reads the registered rectangle, so the overlap is copied (below).
        // A volume image (depth above 1) shows its slice `at.z` (slice 0 for a display at its base): a 3D to 2D copy of one slice. A window
        // (`Source::Window`) is an image of another base: its picture starts at `at` and is not at the display address by definition.
        let window = from == Source::Window;
        let fits = (s.base == info.address || window) && s.image != vk::Image::null()
            && s.extent.depth >= 1 && s.extent.width > 0 && s.extent.height > 0
            && at.x < s.extent.width && at.y < s.extent.height && at.z < s.extent.depth;
        // A memory image holds the bytes in the word's layout with the first two channels as a T# of that size class reads them (red first): a
        // B-first word is the same image shown through the red-blue swap of the output pass, whatever the size class. The decision is made on
        // the red-first form of the word, so the word does not count as a mismatch of its image (`display_word_image_mismatch`).
        let b_first = from == Source::Memory && (info.pixel_format >> 24) & 0xFF == 0x00;
        let word = if b_first { (info.pixel_format & !(0xFFu64 << 24)) | (0x22u64 << 24) } else { info.pixel_format };
        let (mut decided, mut notes) = offscreen::decide_noted(word, s.format, &[vk::ColorSpaceKHR::SRGB_NONLINEAR]);
        if matches!(decided, Err(offscreen::Field::HdrNotOffered | offscreen::Field::HdrNotCarried)) || decided.is_ok_and(|d| d.encode_srgb) {
            (decided, notes) = offscreen::decide_noted(word, s.format, &self.ops.colour_spaces());
        }
        // The live present carries every decision: the swapchain colour space and the output pass (the sRGB encode, the red-blue swap) go
        // with the ticket to the worker, which makes the swapchain in that space and runs the pass only when the decision asks for it.
        if decided.is_err() || !fits || s.aspect != vk::ImageAspectFlags::COLOR {
            TRANSFER.fetch_add(1, Ordering::Relaxed);
            return Err(match decided {
                Err(f) => {
                    // The word itself is named only when the word is what was refused (not its image's format).
                    if f != offscreen::Field::ImageFormat {
                        note_refused_word(info.pixel_format, f);
                    }
                    f.name()
                }
                Ok(_) => name::DISPLAY_TRANSFER,
            });
        }
        offscreen::count_notes(notes);
        let ring = self.ring_for(s.format, info.width, info.height)?;
        // What the picture can read: the image from `at` on, each axis. The flip's rectangle is filled from the corner by that much.
        let avail = (s.extent.width - at.x, s.extent.height - at.y);
        let overlap = (avail.0.min(info.width), avail.1.min(info.height));
        let output = decided.map_or(crate::gpu::vk::present::Output::SDR, |d| crate::gpu::vk::present::Output { space: d.space, encode_srgb: d.encode_srgb, swap_rb: d.swap_rb || b_first });
        if s.extent.depth > 1 {
            VOLUME_SLICE.fetch_add(1, Ordering::Relaxed);
        }
        self.issue(ring, info, Fill::Copy { src: s.image, aspect: s.image_aspect, base: s.base, overlap, at, from }, output, rec, leaf, source)
    }

    /// A flip no command wrote a display surface for, and no image held (`display_source` answered `Ok(None)`), and nothing was read from
    /// memory for it (the caller made no memory picture: strict mode, or a caller that has no way to read memory): the PS5 scans out what display
    /// memory holds and the engine has nothing it can name there, so the picture is black (counted `display_unwritten`), not the last picture
    /// again. Not for a flip with no display address or no showable size (the title's index -1 flip: `Flip::refusal`), which still shows the
    /// last picture; that one is `present_not_written` only.
    fn prepare_black(&mut self, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        self.prepare_flat(Fill::Black, info, rec, leaf)
    }

    /// A flip whose display address is not mapped at all (`images::display_memory`: the first and the last byte of the buffer are outside every
    /// block of memory): there is nothing to read, so the ring image is black, counted `display_unmapped` (not `display_unwritten`). The same
    /// guard as `prepare_black` for a flip with no address or size.
    pub(crate) fn prepare_unmapped(&mut self, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        NOT_WRITTEN.fetch_add(1, Ordering::Relaxed);
        self.prepare_flat(Fill::Unmapped, info, rec, leaf)
    }

    fn prepare_flat(&mut self, fill: Fill, info: &FlipInfo, rec: &mut dyn Recorder, leaf: &RenderLeaf) -> Result<Ticket, &'static str> {
        let side = 1..=super::present::MAX_SIDE;
        if info.address == 0 || !side.contains(&info.width) || !side.contains(&info.height) {
            return Err(name::PRESENT_NOT_WRITTEN);
        }
        let ring = self.ring_for_size(info.width, info.height)?;
        let output = crate::gpu::vk::present::Output { space: self.last_space, encode_srgb: false, swap_rb: false };
        self.issue(ring, info, fill, output, rec, leaf, None)
    }

    #[allow(clippy::too_many_arguments)]
    /// Records the fill of the next free slot of ring `ring` in the flip's open batch and returns the ticket. Nothing is recorded when the
    /// ring is busy or there is no command buffer.
    fn issue(&mut self, ring: usize, info: &FlipInfo, fill: Fill, output: crate::gpu::vk::present::Output, rec: &mut dyn Recorder, leaf: &RenderLeaf, source: Option<DisplayRead>) -> Result<Ticket, &'static str> {
        let r = &mut self.rings[ring];
        // The producer is the only owner that can issue the first ticket for a slot. Other threads can only
        // clone tickets they already hold. With the ring as sole owner it can reuse the image without waiting.
        let Some(idx) = (0..RING).map(|offset| (self.next + offset) % RING).find(|&idx| Arc::strong_count(&r.leases[idx]) == 1) else {
            RING_BUSY.fetch_add(1, Ordering::Relaxed);
            return Err(name::PRESENT_RING_BUSY);
        };
        // The surface goes to the layout a copy reads (a barrier from its writes, outside a rendering instance), and then the copy.
        if let Fill::Copy { src, aspect, .. } = fill {
            rec.image_use(src, aspect, Use::TransferSrc);
        }
        let cb = rec.cmd();
        if rec.failed().is_some() || cb == vk::CommandBuffer::null() {
            NO_CB.fetch_add(1, Ordering::Relaxed);
            return Err(name::PRESENT_NO_COMMAND_BUFFER);
        }
        leaf.close_if(cb);
        if let Some(proof) = &source {
            let op = proof.operation;
            if rec.write_claims()?.operation(op.at, op.ordinal)? != op || rec.recording() != op.recording {
                return Err("display_copy_recording_mismatch");
            }
        }
        self.next = (idx + 1) % RING;
        let first = !r.used[idx];
        r.used[idx] = true;
        #[cfg(test)]
        let observe = validation::ENABLED || self.observe_copies;
        #[cfg(not(test))]
        let observe = validation::ENABLED;
        let recording = observe.then(|| rec.recording());
        let dst = r.images[idx];
        let (base, kind) = match fill {
            Fill::Black => {
                self.ops.clear(cb, dst, first);
                UNWRITTEN.fetch_add(1, Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::info!("live present: display address {:#x} {}x{} has no surface a command wrote and no image held: presenting black (display_unwritten)", info.address, info.width, info.height));
                (info.address, KIND_BLACK)
            }
            Fill::Unmapped => {
                self.ops.clear(cb, dst, first);
                UNMAPPED.fetch_add(1, Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::info!("live present: display address {:#x} {}x{} is not mapped: nothing to read, presenting black (display_unmapped)", info.address, info.width, info.height));
                (info.address, KIND_UNMAPPED)
            }
            Fill::Copy { src, base, overlap, at, from, .. } => {
                let mut first = first;
                if overlap != (info.width, info.height) {
                    // A display image of another size: the overlap is the picture, the rest of the registered rectangle is black.
                    self.ops.clear(cb, dst, first);
                    first = false;
                    SIZE_OVERLAP.fetch_add(1, Ordering::Relaxed);
                }
                self.ops.copy(cb, src, dst, overlap.0, overlap.1, first, at);
                match from {
                    Source::Memory => {
                        FROM_MEMORY.fetch_add(1, Ordering::Relaxed);
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| crate::info!("live present: display address {:#x} {}x{} has no engine image: presenting the game's memory there (display_from_memory, unproven)", info.address, info.width, info.height));
                    }
                    Source::Window => {
                        WINDOW.fetch_add(1, Ordering::Relaxed);
                    }
                    Source::Game => {}
                }
                // The copy record names the flip's own address (a window's source image has another base).
                (if from == Source::Window { info.address } else { base }, if from == Source::Memory { KIND_MEMORY } else { KIND_GAME })
            }
            Fill::Staged(s) => {
                let mut first = first;
                let overlap = (s.width.min(info.width), s.height.min(info.height));
                if overlap != (info.width, info.height) {
                    // A buffer smaller than the flip: what it covers is the picture, the rest of the registered rectangle is black.
                    self.ops.clear(cb, dst, first);
                    first = false;
                    SIZE_OVERLAP.fetch_add(1, Ordering::Relaxed);
                }
                self.ops.copy_buffer(cb, s.buffer, s.offset, dst, overlap.0, overlap.1, s.row_length, first);
                FROM_MEMORY.fetch_add(1, Ordering::Relaxed);
                DIRECT.fetch_add(1, Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::info!("live present: display address {:#x} {}x{} has no engine image and is not a buffer a descriptor holds: presenting the game's memory read at its exact byte address (display_from_memory, display_direct, unproven)", info.address, info.width, info.height));
                (info.address, KIND_MEMORY)
            }
        };
        r.leases[idx].kind.store(kind, Ordering::Relaxed);
        if let Some(recording) = recording {
            // The ring was the sole owner at slot selection and has never
            // issued a Weak lease. No consumer can acquire it mid-recording.
            let lease = Arc::get_mut(&mut r.leases[idx]).expect("free present slot");
            lease.associated_flip.store(0, Ordering::Relaxed);
            let id = validation::CopyId::record(base, info.width, info.height, recording, source.as_ref().map(|proof| proof.operation.batch));
            if let Some(proof) = &source {
                id.source(&proof.versions);
            }
            #[cfg(test)]
            { lease.source = source; }
            lease.copy = Some(id);
        }
        if matches!(fill, Fill::Copy { from: Source::Game | Source::Window, .. }) {
            TICKETED.fetch_add(1, Ordering::Relaxed);
        }
        self.last_space = output.space;
        Ok(Ticket { image: dst.as_raw(), format: r.format.as_raw(), width: info.width, height: info.height, index: idx as u8, output, lease: Some(r.leases[idx].clone()) })
    }
}

// ---------------------------------------------------------------------------------------------
// The test-side picture: `nshot <n> <path>` (control file)
// ---------------------------------------------------------------------------------------------

/// `nshot <n> <path>`: the native present image of the n-th flip from now (1: the next one the worker shows), written as a PNG by the
/// present worker (its own thread: nothing on the reader's flip path reads it). One at a time.
static NSHOT: Mutex<Option<(u64, PathBuf)>> = Mutex::new(None);
/// The worker's flips shown since a shot was armed; checked by the worker once per flip it takes.
static NSHOT_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arms a shot of the `n`-th flip the worker shows from now (n >= 1) to `path`.
pub fn arm_nshot(n: u64, path: PathBuf) {
    *NSHOT.lock() = Some((n.max(1), path));
    NSHOT_ARMED.store(true, Ordering::Release);
}

/// The worker took a flip with a ticket: the path to write when it is the armed one. (One relaxed load per flip the worker takes.)
pub fn nshot_due() -> Option<PathBuf> {
    if !NSHOT_ARMED.load(Ordering::Relaxed) {
        return None;
    }
    let mut g = NSHOT.lock();
    let (left, _) = g.as_mut()?;
    *left -= 1;
    if *left == 0 {
        NSHOT_ARMED.store(false, Ordering::Release);
        return g.take().map(|(_, p)| p);
    }
    None
}

#[cfg(test)]
pub(in crate::gpu::native_frame) mod tests {
    use super::super::issue::seam::BufRef;
    use super::*;
    use std::sync::Arc;

    static DISPLAY_REFUSAL_TEST: Mutex<()> = Mutex::new(());

    #[derive(Default)]
    struct Log(Mutex<Vec<String>>, AtomicU64);

    struct Ops(Arc<Log>, Mutex<u64>);

    impl PresentOps for Ops {
        fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
            self.0.0.lock().push(format!("make {format:?} {w}x{h}"));
            let mut n = self.1.lock();
            Ok((0..RING).map(|_| { *n += 1; vk::Image::from_raw(1000 + *n) }).collect())
        }

        fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool, at: SrcAt) {
            // The corner of the first layer logs as it always did; any other start is named after the size.
            let from = if at == SrcAt::default() { String::new() } else { format!(" at {},{},{},{}", at.x, at.y, at.z, at.layer) };
            self.0.0.lock().push(format!("copy cb{} {}->{} {w}x{h} first={first}{from}", cb.as_raw(), src.as_raw(), dst.as_raw()));
        }

        fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, offset: u64, dst: vk::Image, w: u32, h: u32, row_length: u32, first: bool) {
            self.0.0.lock().push(format!("copy_buffer cb{} buf{}+{offset} ->{} {w}x{h} row={row_length} first={first}", cb.as_raw(), src.as_raw(), dst.as_raw()));
        }

        fn clear(&self, cb: vk::CommandBuffer, dst: vk::Image, first: bool) {
            self.0.0.lock().push(format!("clear cb{} {} first={first}", cb.as_raw(), dst.as_raw()));
        }
    }

    struct Rec(Arc<Log>, bool);

    impl Recorder for Rec {
        fn cmd(&mut self) -> vk::CommandBuffer {
            vk::CommandBuffer::from_raw(if self.1 { 0 } else { 77 })
        }
        fn recording(&self) -> u64 {
            self.0.1.load(Ordering::Relaxed)
        }
        fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
        fn image_use(&mut self, image: vk::Image, _aspect: vk::ImageAspectFlags, u: Use) {
            self.0.0.lock().push(format!("use {} {u:?}", image.as_raw()));
        }
        fn cp_write(&mut self, _d: BufRef, _w: &[u32]) -> Result<(), &'static str> {
            Ok(())
        }
        fn cp_copy(&mut self, _s: BufRef, _d: BufRef) -> Result<(), &'static str> {
            Ok(())
        }
        fn cp_fill(&mut self, _d: BufRef, _v: u32) -> Result<(), &'static str> {
            Ok(())
        }
        fn read_back(&mut self, _s: BufRef, _o: &mut [u8]) -> Result<(), &'static str> {
            Err("no")
        }
    }

    fn surface(format: vk::Format, w: u32, h: u32) -> Surface {
        Surface { base: 0x1000, image: vk::Image::from_raw(5), view: vk::ImageView::null(), format, extent: vk::Extent3D { width: w, height: h, depth: 1 }, aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR }
    }

    fn info(w: u32, h: u32, word: u64) -> FlipInfo {
        FlipInfo { display_ordinal: 1, address: 0x1000, width: w, height: h, pitch: 4 * w, pixel_format: word }
    }

    const SDR: u64 = 0x8100_0000_2200_0000;
    const HDR: u64 = 0x8100_0704_2200_0000;

    fn leaf() -> RenderLeaf {
        RenderLeaf::new(Box::new(|_| {}))
    }

    pub(in crate::gpu::native_frame) fn record_three_display_tickets() -> [(FlipInfo, Ticket); 3] {
        let log = Arc::new(Log::default());
        let mut presenter = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        presenter.observe_copies = true;
        let mut rec = Rec(log.clone(), false);
        let tickets = std::array::from_fn(|i| {
            let recording = i as u64 + 1;
            log.1.store(recording, Ordering::Relaxed);
            let mut info = info(64, 32, SDR);
            info.address += (i as u64 % 2) * 0x1000;
            info.display_ordinal = recording;
            let source = Surface {
                base: info.address,
                image: vk::Image::from_raw(100 + recording),
                ..surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32)
            };
            (info, presenter.prepare_source(Ok(Some(source)), &info, &mut rec, &leaf()).unwrap())
        });
        assert_eq!(tickets.each_ref().map(|(_, ticket)| ticket.index), [0, 1, 2]);
        tickets
    }

    pub(in crate::gpu::native_frame) fn record_three_display_copies() -> [validation::CopyId; 3] {
        record_three_display_tickets().map(|(_, ticket)| ticket.validation_copy().unwrap())
    }

    pub(in crate::gpu::native_frame) fn display_fixture() {
        use super::super::present::{Flip, Mailbox};

        let _test = DISPLAY_REFUSAL_TEST.lock();
        let log = Arc::new(Log::default());
        let mut presenter = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        presenter.observe_copies = true;
        let mut rec = Rec(log.clone(), false);
        let mut source = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32);
        let info = info(64, 32, SDR);
        let leaf = leaf();
        let copy = |presenter: &mut Presenter, rec: &mut Rec, source| {
            presenter.prepare_source(source, &info, rec, &leaf)
        };

        // Incomplete coverage and a refused final writer preserve their exact reason before touching the recorder. (A stale source,
        // `Ok(None)`, is not a refusal any more: it presents black, `a_flip_with_no_surface_presents_black_and_counts_display_unwritten`.)
        for (source, reason) in [
            (Err(super::super::draw::refusal::COLOR_LOAD_UNPROVEN), "color_attachment_load_unproven"),
            (Err(super::super::issue::seam::hole::READ_BEFORE_WRITE), "read_before_write"),
        ] {
            assert_eq!(copy(&mut presenter, &mut rec, source), Err(reason));
        }
        source.base += 4;
        assert_eq!(copy(&mut presenter, &mut rec, Ok(Some(source))), Err(name::DISPLAY_TRANSFER));
        source.base = info.address;
        assert!(log.0.lock().is_empty());

        let mailbox = Mailbox::new();
        let first = copy(&mut presenter, &mut rec, Ok(Some(source))).unwrap();
        let first_id = first.validation_copy().unwrap();
        let old_slot = first.index;
        assert!(!mailbox.post(Flip { ordinal: 1, address: info.address, width: info.width,
            height: info.height, format: SDR as u32, ticket: Some(first), repeat: None }));
        let later_a = copy(&mut presenter, &mut rec, Ok(Some(source))).unwrap();
        let later_b = copy(&mut presenter, &mut rec, Ok(Some(source))).unwrap();
        assert_eq!(copy(&mut presenter, &mut rec, Ok(Some(source))), Err(name::PRESENT_RING_BUSY));

        let delayed = mailbox.take().unwrap().ticket.unwrap();
        assert_eq!(delayed.validation_copy(), Some(first_id));
        let same_picture = delayed.clone();
        assert_eq!(same_picture.validation_copy(), Some(first_id));
        drop(delayed);
        assert_eq!(copy(&mut presenter, &mut rec, Ok(Some(source))), Err(name::PRESENT_RING_BUSY));
        drop(same_picture);
        let wrapped = copy(&mut presenter, &mut rec, Ok(Some(source))).unwrap();
        assert_eq!(wrapped.index, old_slot);
        for ticket in [later_a, later_b, wrapped] {
            assert_ne!(ticket.validation_copy(), Some(first_id));
        }
        assert_eq!(log.0.lock().iter().filter(|line| line.starts_with("copy ")).count(), 4);
    }

    #[test]
    fn a_written_display_surface_is_copied_into_the_ring_in_order() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 1920, 1080);
        let mut copies = Vec::new();
        for _ in 0..4 {
            let ticket = p.prepare(Some(s), &info(1920, 1080, SDR), &mut rec, &leaf()).unwrap();
            copies.push((ticket.index, ticket.image));
        }
        // Each consumer releases the ticket before the next flip. The three slots rotate unchanged.
        assert_eq!(copies, [(0, 1001), (1, 1002), (2, 1003), (0, 1001)]);
        let l = log.0.lock().clone();
        assert_eq!(l[0], "make A2B10G10R10_UNORM_PACK32 1920x1080");
        assert_eq!(l[1], "use 5 TransferSrc");
        assert_eq!(l[2], "copy cb77 5->1001 1920x1080 first=true");
        assert!(l.last().unwrap().ends_with("first=false"), "the fourth copy is into an image that has a layout: {l:?}");
        assert_eq!(l.iter().filter(|x| x.starts_with("make")).count(), 1, "one ring");
    }

    #[test]
    fn a_delayed_consumer_keeps_its_picture_when_the_copy_ring_wraps() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 1920, 1080);
        let leaf = leaf();
        let info = info(1920, 1080, SDR);
        let mut copy = || p.prepare(Some(s), &info, &mut rec, &leaf);
        let delayed = copy().unwrap();
        let replaced = copy().unwrap();
        let pending = copy().unwrap();
        let commands = log.0.lock().len();
        assert_eq!(copy(), Err(name::PRESENT_RING_BUSY));
        assert_eq!(log.0.lock().len(), commands, "no read or copy without a free slot");
        drop(replaced);
        let newer = copy().unwrap();
        assert_eq!((delayed.index, newer.index, pending.index), (0, 1, 2));
        assert!(log.0.lock().last().unwrap().contains("->1002 "), "the pending read of slot 0 still has its own picture");
        drop(delayed);
        assert_eq!(copy().unwrap().index, 0, "slot 0 can be written after the consumer releases it");
    }

    fn token(key: &str) -> u64 {
        row().split(' ').find_map(|t| t.strip_prefix(key)?.strip_prefix('=')?.parse::<u64>().ok()).unwrap()
    }

    /// A black ticket from a flip with no surface (for the worker's test).
    pub(in crate::gpu::native_frame) fn record_black_ticket() -> (FlipInfo, Ticket) {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let info = info(64, 32, SDR);
        (info, p.prepare(None, &info, &mut Rec(log, false), &leaf()).unwrap())
    }

    #[test]
    fn a_flip_with_no_surface_presents_black_and_counts_display_unwritten() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let (unwritten, not_written, ticketed) = (token(name::DISPLAY_UNWRITTEN), token(name::PRESENT_NOT_WRITTEN), token("present_ticketed"));
        let t = p.prepare(None, &info(1920, 1080, SDR), &mut rec, &leaf()).unwrap();
        // The ring is the flip's size in the black format; the slot is cleared (no image use, no copy) in the open batch; SDR output.
        assert!(t.is_unwritten());
        assert_eq!((t.width, t.height, t.index, t.image), (1920, 1080, 0, 1001));
        assert_eq!(t.format, vk::Format::R8G8B8A8_UNORM.as_raw());
        assert_eq!(t.output, crate::gpu::vk::present::Output::SDR);
        assert_eq!(*log.0.lock(), ["make R8G8B8A8_UNORM 1920x1080", "clear cb77 1001 first=true"]);
        // Counted: the process-wide counters may rise from other tests too.
        assert!(token(name::DISPLAY_UNWRITTEN) > unwritten && token(name::PRESENT_NOT_WRITTEN) > not_written, "{}", row());
        // It is not a copy of a game image: present_ticketed counts copies. (Other tests may copy at the same time: only checked as not lower.)
        assert!(token("present_ticketed") >= ticketed);
        // The next slot rotates as a copy's does, and a second black flip reuses the ring.
        let u = p.prepare(None, &info(1920, 1080, SDR), &mut rec, &leaf()).unwrap();
        assert_eq!((u.index, u.image), (1, 1002));
        assert_eq!(log.0.lock().iter().filter(|l| l.starts_with("make")).count(), 1);
    }

    #[test]
    fn a_black_flip_uses_the_ring_of_its_size_in_whatever_format_and_a_game_picture_after_it_is_not_black() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let game = p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32)), &info(64, 32, SDR), &mut rec, &leaf()).unwrap();
        assert!(!game.is_unwritten());
        drop(game);
        let black = p.prepare(None, &info(64, 32, SDR), &mut rec, &leaf()).unwrap();
        assert!(black.is_unwritten());
        assert_eq!(black.format, vk::Format::A2B10G10R10_UNORM_PACK32.as_raw(), "the ring of the size is used: no new ring, no RINGS_MAX use");
        assert_eq!(log.0.lock().iter().filter(|l| l.starts_with("make")).count(), 1);
        // The slot the black ticket used is cleared, not copied into, and it is a game picture again after the next copy into the same slot.
        let last = log.0.lock().last().cloned().unwrap();
        assert_eq!(last, "clear cb77 1002 first=true");
        let slot = black.index;
        drop(black);
        let mut later = Vec::new();
        for _ in 0..RING {
            let t = p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32)), &info(64, 32, SDR), &mut rec, &leaf()).unwrap();
            assert!(!t.is_unwritten());
            if t.index == slot {
                later.push(t.is_unwritten());
            }
        }
        assert_eq!(later, [false]);
        // A size no ring has: a new ring in the black format (the old ring stays).
        let other = p.prepare(None, &info(128, 64, SDR), &mut rec, &leaf()).unwrap();
        assert_eq!((other.format, other.width, other.height), (vk::Format::R8G8B8A8_UNORM.as_raw(), 128, 64));
    }

    #[test]
    fn a_black_flip_after_an_hdr_picture_stays_in_its_colour_space_and_one_with_no_address_or_size_stays_the_last_picture() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(OfferOps(Ops(log.clone(), Mutex::new(0)), vec![vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::HDR10_ST2084_EXT])));
        let mut rec = Rec(log.clone(), false);
        let hdr = p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32)), &info(64, 32, HDR), &mut rec, &leaf()).unwrap();
        assert_eq!(hdr.output.space, vk::ColorSpaceKHR::HDR10_ST2084_EXT);
        let black = p.prepare(None, &info(64, 32, HDR), &mut rec, &leaf()).unwrap();
        assert_eq!(black.output, crate::gpu::vk::present::Output { space: vk::ColorSpaceKHR::HDR10_ST2084_EXT, encode_srgb: false, swap_rb: false });
        assert!(black.is_unwritten());
        // The title's blank flip (no address, no size), an unsized flip and an oversized one are not scanned out: no ticket, nothing recorded,
        // the last picture stays (`present_not_written` is counted, `display_unwritten` is not).
        let n = log.0.lock().len();
        let not_written = token(name::PRESENT_NOT_WRITTEN);
        let big = super::super::present::MAX_SIDE + 1;
        for info in [
            FlipInfo { address: 0, width: 0, height: 0, ..info(64, 32, SDR) },
            FlipInfo { address: 0, ..info(64, 32, SDR) },
            FlipInfo { width: 0, ..info(64, 32, SDR) },
            FlipInfo { height: 0, ..info(64, 32, SDR) },
            FlipInfo { width: big, ..info(64, 32, SDR) },
            FlipInfo { height: big, ..info(64, 32, SDR) },
        ] {
            assert_eq!(p.prepare(None, &info, &mut rec, &leaf()), Err(name::PRESENT_NOT_WRITTEN), "{info:?}");
        }
        assert_eq!(log.0.lock().len(), n, "nothing is made or recorded");
        assert!(token(name::PRESENT_NOT_WRITTEN) >= not_written + 6);
    }

    #[test]
    fn a_black_flip_is_refused_by_name_when_the_ring_is_busy_or_there_is_no_command_buffer() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        assert_eq!(p.prepare(None, &info(64, 32, SDR), &mut Rec(log.clone(), true), &leaf()), Err(name::PRESENT_NO_COMMAND_BUFFER));
        let mut rec = Rec(log.clone(), false);
        let held: Vec<Ticket> = (0..RING).map(|_| p.prepare(None, &info(64, 32, SDR), &mut rec, &leaf()).unwrap()).collect();
        let n = log.0.lock().len();
        assert_eq!(p.prepare(None, &info(64, 32, SDR), &mut rec, &leaf()), Err(name::PRESENT_RING_BUSY));
        assert_eq!(log.0.lock().len(), n, "no clear without a free slot");
        drop(held);
    }

    #[test]
    fn a_written_but_unproven_display_surface_is_counted_apart_from_not_written() {
        let _test = DISPLAY_REFUSAL_TEST.lock();
        let token = |key: &str| row().split(' ').find_map(|t| t.strip_prefix(key)?.strip_prefix('=')?.parse::<u64>().ok()).unwrap();
        let before = token(name::PRESENT_DISPLAY_UNPROVEN);
        note_display_unproven();
        assert_eq!(token(name::PRESENT_DISPLAY_UNPROVEN), before + 1);
        // A flip with no surface (presented black), a refused transfer and a copy leave this counter alone (only the reader's refusal of a written surface adds).
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        assert!(p.prepare(None, &info(64, 32, SDR), &mut rec, &leaf()).unwrap().is_unwritten());
        assert_eq!(p.prepare(Some(surface(vk::Format::R32_SFLOAT, 64, 32)), &info(64, 32, SDR), &mut rec, &leaf()), Err("display_transfer:image_format"));
        assert!(p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32)), &info(64, 32, SDR), &mut rec, &leaf()).is_ok());
        assert_eq!(token(name::PRESENT_DISPLAY_UNPROVEN), before + 1);
    }

    #[test]
    fn a_flip_with_a_missing_proof_is_copied_from_the_engine_image_and_counted_unproven_once() {
        // G487 (L1): the flip's source was accepted unproven (counted once, by `display_source`), the ordered read then found a proof missing:
        // the live flip falls through to this plain copy. One ticket, the copy recorded after the TransferSrc barrier, no second count.
        let _test = DISPLAY_REFUSAL_TEST.lock();
        let token = |key: &str| row().split(' ').find_map(|t| t.strip_prefix(key)?.strip_prefix('=')?.parse::<u64>().ok()).unwrap();
        let (ticketed, unproven) = (token("present_ticketed"), token(name::PRESENT_DISPLAY_UNPROVEN));
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let good = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32);
        // A flip with no command buffer cannot record any copy: it is refused by name and nothing is recorded.
        assert_eq!(p.prepare(Some(good), &info(64, 32, SDR), &mut Rec(log.clone(), true), &leaf()), Err(name::PRESENT_NO_COMMAND_BUFFER));
        assert!(log.0.lock().iter().all(|line| !line.starts_with("copy ")), "no copy without a command buffer");
        log.0.lock().clear();
        let mut rec = Rec(log.clone(), false);
        let ticket = p.prepare(Some(good), &info(64, 32, SDR), &mut rec, &leaf()).expect("a missing proof does not drop the flip");
        assert!(!ticket.is_from_memory() && !ticket.is_unwritten());
        let lines = log.0.lock().clone();
        let barrier = lines.iter().position(|l| l == "use 5 TransferSrc").expect("the engine image goes to the transfer layout");
        let copy = lines.iter().position(|l| l.starts_with("copy cb77 5->")).expect("one copy from the engine's own image");
        assert!(barrier < copy, "{lines:?}");
        assert_eq!(token("present_ticketed"), ticketed + 1);
        assert_eq!(token(name::PRESENT_DISPLAY_UNPROVEN), unproven, "the copy does not count the flip unproven again");
    }

    #[test]
    fn a_size_a_format_or_a_format_word_that_does_not_prove_the_transfer_is_display_transfer() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let good = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 1280, 720);
        // The base differs (a game surface of another base is not the display; only a window is, below), or the image has no handle or no depth:
        // not a display image.
        let mut moved = good;
        moved.base += 4;
        assert_eq!(p.prepare(Some(moved), &info(1280, 720, SDR), &mut rec, &leaf()), Err(name::DISPLAY_TRANSFER));
        assert_eq!(p.prepare(Some(Surface { image: vk::Image::null(), ..good }), &info(1280, 720, SDR), &mut rec, &leaf()), Err(name::DISPLAY_TRANSFER));
        assert_eq!(p.prepare(Some(Surface { extent: vk::Extent3D { width: 1280, height: 720, depth: 0 }, ..good }), &info(1280, 720, SDR), &mut rec, &leaf()), Err(name::DISPLAY_TRANSFER));
        // The format is not a display layout.
        assert_eq!(p.prepare(Some(surface(vk::Format::R32_SFLOAT, 1280, 720)), &info(1280, 720, SDR), &mut rec, &leaf()), Err("display_transfer:image_format"));
        assert_eq!(p.prepare(Some(surface(vk::Format::R8G8B8A8_SRGB, 1280, 720)), &info(1280, 720, SDR), &mut rec, &leaf()), Err("display_transfer:image_format"));
        // The format word is HDR and this device (the fake's default report) offers no HDR colour space: the named fallback.
        assert_eq!(p.prepare(Some(good), &info(1280, 720, HDR), &mut rec, &leaf()), Err("display_transfer:hdr_colour_space_not_offered"));
        assert!(log.0.lock().is_empty(), "nothing is made or recorded for a refusal");
        // The same surface under an SDR word of its size is copied.
        assert!(p.prepare(Some(good), &info(1280, 720, SDR), &mut rec, &leaf()).is_ok());
    }

    #[test]
    fn a_display_image_of_another_size_copies_its_overlap_and_an_exact_fit_copies_as_it_did() {
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        let one = |w: u32, h: u32, flip_w: u32, flip_h: u32| {
            let log = Arc::new(Log::default());
            let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
            let t = p.prepare(Some(surface(a2b10, w, h)), &info(flip_w, flip_h, SDR), &mut Rec(log.clone(), false), &leaf()).unwrap();
            assert!(!t.is_unwritten());
            assert_eq!((t.width, t.height), (flip_w, flip_h), "the ticket is the flip's size");
            let l = log.0.lock().clone();
            l
        };
        let make = |w: u32, h: u32| format!("make A2B10G10R10_UNORM_PACK32 {w}x{h}");
        // Exact fit: as it was (make, use, copy; no clear).
        assert_eq!(one(1920, 1080, 1920, 1080), [make(1920, 1080), "use 5 TransferSrc".into(), "copy cb77 5->1001 1920x1080 first=true".into()]);
        // Smaller image: the overlap is copied into a cleared ring image (the clear first, then the copy into the cleared image).
        let before = token(name::DISPLAY_SIZE_OVERLAP);
        assert_eq!(one(1280, 720, 1920, 1080), [make(1920, 1080), "use 5 TransferSrc".into(), "clear cb77 1001 first=true".into(), "copy cb77 5->1001 1280x720 first=false".into()]);
        assert!(token(name::DISPLAY_SIZE_OVERLAP) > before);
        // Wider but shorter: the smaller side of each axis.
        assert_eq!(one(2560, 540, 1920, 1080), [make(1920, 1080), "use 5 TransferSrc".into(), "clear cb77 1001 first=true".into(), "copy cb77 5->1001 1920x540 first=false".into()]);
        // Larger on both axes: the whole flip rectangle is covered, so nothing is cleared.
        assert_eq!(one(3840, 2160, 1920, 1080), [make(1920, 1080), "use 5 TransferSrc".into(), "copy cb77 5->1001 1920x1080 first=true".into()]);
        // Bigger display than the image on one axis only.
        assert_eq!(one(3840, 720, 1920, 1080), [make(1920, 1080), "use 5 TransferSrc".into(), "clear cb77 1001 first=true".into(), "copy cb77 5->1001 1920x720 first=false".into()]);
        // The second ticket of a ring slot (an image with a layout) clears and copies with `first=false` both times.
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        for _ in 0..RING + 1 {
            p.prepare(Some(surface(a2b10, 640, 360)), &info(1280, 720, SDR), &mut rec, &leaf()).unwrap();
        }
        let l = log.0.lock().clone();
        assert_eq!(&l[l.len() - 2..], ["clear cb77 1001 first=false", "copy cb77 5->1001 640x360 first=false"]);
    }

    /// A ticket for a picture made from guest memory (for the worker's test).
    pub(in crate::gpu::native_frame) fn record_memory_ticket() -> (FlipInfo, Ticket) {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let info = info(64, 32, SDR);
        let ticket = p.prepare_picked(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32), SrcAt::default(), Source::Memory, &info, &mut Rec(log, false), &leaf()).unwrap();
        (info, ticket)
    }

    #[test]
    fn a_picture_made_from_memory_is_copied_counted_display_from_memory_and_is_neither_a_game_picture_nor_black() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let (memory, not_written) = (token(name::DISPLAY_FROM_MEMORY), token(name::PRESENT_NOT_WRITTEN));
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        let t = p.prepare_picked(surface(a2b10, 64, 32), SrcAt::default(), Source::Memory, &info(64, 32, SDR), &mut rec, &leaf()).unwrap();
        assert!(t.is_from_memory() && !t.is_unwritten());
        assert_eq!((t.width, t.height, t.output), (64, 32, crate::gpu::vk::present::Output::SDR));
        // One ring in the image's format, the surface read as a copy source, one copy from the corner: the same commands as a game picture.
        assert_eq!(*log.0.lock(), ["make A2B10G10R10_UNORM_PACK32 64x32", "use 5 TransferSrc", "copy cb77 5->1001 64x32 first=true"]);
        assert!(token(name::DISPLAY_FROM_MEMORY) > memory, "{}", row());
        assert!(token(name::PRESENT_NOT_WRITTEN) > not_written, "no command wrote it: the same count as every other no-writer flip");
        // The slot is a game picture again after a game copy into it (the kind is set at every ticket).
        let slot = t.index;
        drop(t);
        for _ in 0..RING {
            let g = p.prepare(Some(surface(a2b10, 64, 32)), &info(64, 32, SDR), &mut rec, &leaf()).unwrap();
            assert!(!g.is_from_memory() && !g.is_unwritten(), "slot {} of a game copy", g.index);
            if g.index == slot {
                break;
            }
        }
    }

    #[test]
    fn a_memory_picture_of_a_b_first_word_is_the_red_first_image_through_the_red_blue_swap() {
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        let one = |from: Source, word: u64, format: vk::Format| {
            let log = Arc::new(Log::default());
            let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
            p.prepare_picked(surface(format, 64, 32), SrcAt::default(), from, &info(64, 32, word), &mut Rec(log, false), &leaf()).unwrap().output
        };
        // The twelve public words' first byte pair: tag 0x81 10-bit, 0x80 8-bit, 0xC0 float. B first = pixel byte 0x00, R first = 0x22.
        assert!(!one(Source::Memory, SDR, a2b10).swap_rb, "red first: as it is");
        assert!(one(Source::Memory, 0x8100_0000_0000_0000, a2b10).swap_rb, "10-bit blue first from memory: swapped, and no image mismatch refusal");
        assert!(one(Source::Memory, 0x8000_0000_0000_0000, vk::Format::R8G8B8A8_UNORM).swap_rb, "8-bit blue first from memory");
        assert!(one(Source::Memory, 0xC001_0006_0000_0000, vk::Format::R16G16B16A16_SFLOAT).swap_rb, "float blue first from memory (the decision's own swap)");
        assert!(!one(Source::Memory, 0xC001_0006_2200_0000, vk::Format::R16G16B16A16_SFLOAT).swap_rb);
        // A game image under the same B-first word is not swapped by the memory rule: it is the image's own layout (unchanged from before).
        assert!(!one(Source::Game, 0x8000_0000_0000_0000, vk::Format::B8G8R8A8_UNORM).swap_rb);
        // HDR10 PQ from memory is carried in its colour space only where the device offers it (the same fallback as a game picture).
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        assert_eq!(p.prepare_picked(surface(a2b10, 64, 32), SrcAt::default(), Source::Memory, &info(64, 32, HDR), &mut Rec(log, false), &leaf()), Err("display_transfer:hdr_colour_space_not_offered"));
    }

    #[test]
    fn a_flip_whose_address_is_not_mapped_is_black_counted_display_unmapped_and_a_flip_with_no_address_is_not_scanned_out() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let unmapped = token(name::DISPLAY_UNMAPPED);
        let t = p.prepare_unmapped(&info(1920, 1080, SDR), &mut rec, &leaf()).unwrap();
        assert!(t.is_unwritten() && !t.is_from_memory());
        assert_eq!(*log.0.lock(), ["make R8G8B8A8_UNORM 1920x1080", "clear cb77 1001 first=true"]);
        assert!(token(name::DISPLAY_UNMAPPED) > unmapped, "{}", row());
        let n = log.0.lock().len();
        for flip in [FlipInfo { address: 0, ..info(64, 32, SDR) }, FlipInfo { width: 0, ..info(64, 32, SDR) }, FlipInfo { height: super::super::present::MAX_SIDE + 1, ..info(64, 32, SDR) }] {
            assert_eq!(p.prepare_unmapped(&flip, &mut rec, &leaf()), Err(name::PRESENT_NOT_WRITTEN), "{flip:?}");
        }
        assert_eq!(log.0.lock().len(), n, "nothing is made or recorded");
    }

    #[test]
    fn a_display_address_inside_a_larger_image_is_copied_from_that_images_own_texel_and_a_volume_shows_its_slice() {
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        let make = "make A2B10G10R10_UNORM_PACK32 64x32".to_string();
        let use5 = "use 5 TransferSrc".to_string();
        let one = |s: Surface, at: SrcAt, from: Source| {
            let log = Arc::new(Log::default());
            let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
            let r = p.prepare_picked(s, at, from, &info(64, 32, SDR), &mut Rec(log.clone(), false), &leaf());
            let l = log.0.lock().clone();
            (r.map(|t| (t.is_from_memory(), t.is_unwritten())), l)
        };
        let image = |w: u32, h: u32| Surface { base: 0x2000, ..surface(a2b10, w, h) };
        let at = SrcAt { x: 128, y: 64, z: 0, layer: 0 };
        let window = token(name::DISPLAY_WINDOW);
        // The image is large enough from the start texel on: the flip's whole rectangle is read from there, nothing cleared.
        let (r, l) = one(image(256, 128), at, Source::Window);
        assert_eq!(r, Ok((false, false)));
        assert_eq!(l, [make.clone(), use5.clone(), "copy cb77 5->1001 64x32 first=true at 128,64,0,0".into()]);
        assert!(token(name::DISPLAY_WINDOW) > window);
        // Not large enough: the part that is there is read from the start texel (32 x 16 of it), the rest of the flip is black.
        let (r, l) = one(image(160, 80), at, Source::Window);
        assert_eq!(r, Ok((false, false)));
        assert_eq!(l, [make.clone(), use5.clone(), "clear cb77 1001 first=true".into(), "copy cb77 5->1001 32x16 first=false at 128,64,0,0".into()]);
        // A start texel outside the image, or a window that is not a window (a game surface of another base), is not a display image.
        assert_eq!(one(image(128, 128), at, Source::Window).0, Err(name::DISPLAY_TRANSFER));
        assert_eq!(one(image(256, 64), at, Source::Window).0, Err(name::DISPLAY_TRANSFER));
        assert_eq!(one(image(256, 128), at, Source::Game).0, Err(name::DISPLAY_TRANSFER));
        assert!(one(image(256, 128), at, Source::Window).1.len() == 3);
        // The layer of an array image: the same copy, from that layer.
        let (r, l) = one(image(64, 32), SrcAt { layer: 1, ..SrcAt::default() }, Source::Window);
        assert_eq!(r, Ok((false, false)));
        assert_eq!(l.last().unwrap(), "copy cb77 5->1001 64x32 first=true at 0,0,0,1");
        // A volume image at the display base: its slice 0 is the picture (a 3D to 2D copy of one slice, the same commands as a plain copy).
        let volume = Surface { extent: vk::Extent3D { width: 64, height: 32, depth: 4 }, ..surface(a2b10, 64, 32) };
        let slices = token("display_volume_slice");
        let (r, l) = one(volume, SrcAt::default(), Source::Game);
        assert_eq!(r, Ok((false, false)));
        assert_eq!(l, [make.clone(), use5.clone(), "copy cb77 5->1001 64x32 first=true".into()]);
        assert!(token("display_volume_slice") > slices);
        // A slice of a volume the window names, and one past the last slice.
        let (r, l) = one(Surface { base: 0x2000, ..volume }, SrcAt { z: 2, ..SrcAt::default() }, Source::Window);
        assert_eq!(r, Ok((false, false)));
        assert_eq!(l.last().unwrap(), "copy cb77 5->1001 64x32 first=true at 0,0,2,0");
        assert_eq!(one(Surface { base: 0x2000, ..volume }, SrcAt { z: 4, ..SrcAt::default() }, Source::Window).0, Err(name::DISPLAY_TRANSFER));
    }

    /// A buffer the image store read at the exact display address (`display_direct`): the buffer 9 at byte 12 on a given row length.
    fn staged(w: u32, h: u32, row_length: u32, format: vk::Format) -> Staged {
        Staged { buffer: vk::Buffer::from_raw(9), offset: 12, format, width: w, height: h, row_length }
    }

    #[test]
    fn a_buffer_read_at_the_exact_address_is_copied_with_its_own_row_length_counted_display_direct_and_is_a_memory_picture() {
        const RGBA: u64 = 0x8000_0000_2200_0000;
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let (direct, memory, not_written) = (token("display_direct"), token(name::DISPLAY_FROM_MEMORY), token(name::PRESENT_NOT_WRITTEN));
        let t = p.prepare_staged(staged(64, 32, 70, vk::Format::R8G8B8A8_UNORM), &info(64, 32, RGBA), &mut rec, &leaf()).unwrap();
        // The picture of memory: not a game image, not black; the ring is in the buffer's format; one copy of the buffer from its byte offset
        // with its own row length (a row pitch the descriptor could not hold), and no image use (the source is a buffer).
        assert!(t.is_from_memory() && !t.is_unwritten());
        assert_eq!((t.width, t.height, t.output), (64, 32, crate::gpu::vk::present::Output::SDR));
        assert_eq!(*log.0.lock(), ["make R8G8B8A8_UNORM 64x32", "copy_buffer cb77 buf9+12 ->1001 64x32 row=70 first=true"]);
        assert!(token("display_direct") > direct && token(name::DISPLAY_FROM_MEMORY) > memory && token(name::PRESENT_NOT_WRITTEN) > not_written, "{}", row());
        drop(t);
        // A B-first word is the red-first image through the red-blue swap, as for every picture made from memory.
        let b = p.prepare_staged(staged(64, 32, 64, vk::Format::R8G8B8A8_UNORM), &info(64, 32, 0x8000_0000_0000_0000), &mut rec, &leaf()).unwrap();
        assert!(b.output.swap_rb && b.is_from_memory());
        drop(b);
        // The other two size classes ride in their own ring format.
        let f = p.prepare_staged(staged(64, 32, 64, vk::Format::R16G16B16A16_SFLOAT), &info(64, 32, 0xC001_0006_2200_0000), &mut rec, &leaf()).unwrap();
        assert_eq!(f.format, vk::Format::R16G16B16A16_SFLOAT.as_raw());
        drop(f);
        let a = p.prepare_staged(staged(64, 32, 64, vk::Format::A2B10G10R10_UNORM_PACK32), &info(64, 32, SDR), &mut rec, &leaf()).unwrap();
        assert_eq!(a.format, vk::Format::A2B10G10R10_UNORM_PACK32.as_raw());
        drop(a);
        // A buffer smaller than the flip covers part of it: the ring image is cleared first, then the part is copied.
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let overlap = token(name::DISPLAY_SIZE_OVERLAP);
        p.prepare_staged(staged(32, 16, 40, vk::Format::R8G8B8A8_UNORM), &info(64, 32, RGBA), &mut Rec(log.clone(), false), &leaf()).unwrap();
        assert_eq!(*log.0.lock(), ["make R8G8B8A8_UNORM 64x32", "clear cb77 1001 first=true", "copy_buffer cb77 buf9+12 ->1001 32x16 row=40 first=false"]);
        assert!(token(name::DISPLAY_SIZE_OVERLAP) > overlap);
    }

    #[test]
    fn a_buffer_picture_the_device_cannot_show_is_refused_by_name_and_nothing_is_recorded() {
        const RGBA: u64 = 0x8000_0000_2200_0000;
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        // HDR on a device with no HDR colour space: the same named fallback as a picture made from memory.
        assert_eq!(p.prepare_staged(staged(64, 32, 64, a2b10), &info(64, 32, HDR), &mut rec, &leaf()), Err("display_transfer:hdr_colour_space_not_offered"));
        // A format that is no display layout, no buffer, no size.
        assert_eq!(p.prepare_staged(staged(64, 32, 64, vk::Format::R32_SFLOAT), &info(64, 32, SDR), &mut rec, &leaf()), Err("display_transfer:image_format"));
        assert_eq!(p.prepare_staged(Staged { buffer: vk::Buffer::null(), ..staged(64, 32, 64, vk::Format::R8G8B8A8_UNORM) }, &info(64, 32, RGBA), &mut rec, &leaf()), Err(name::DISPLAY_TRANSFER));
        assert_eq!(p.prepare_staged(staged(0, 32, 64, vk::Format::R8G8B8A8_UNORM), &info(64, 32, RGBA), &mut rec, &leaf()), Err(name::DISPLAY_TRANSFER));
        assert_eq!(p.prepare_staged(staged(64, 0, 64, vk::Format::R8G8B8A8_UNORM), &info(64, 32, RGBA), &mut rec, &leaf()), Err(name::DISPLAY_TRANSFER));
        assert!(log.0.lock().is_empty(), "nothing is made or recorded for a refusal: {:?}", log.0.lock());
        // No command buffer: named, nothing recorded.
        assert_eq!(p.prepare_staged(staged(64, 32, 64, vk::Format::R8G8B8A8_UNORM), &info(64, 32, RGBA), &mut Rec(log.clone(), true), &leaf()), Err(name::PRESENT_NO_COMMAND_BUFFER));
    }

    #[test]
    fn the_row_has_the_memory_tokens_and_a_refused_memory_flip_is_counted_by_name() {
        let row = row();
        for key in [name::DISPLAY_FROM_MEMORY, name::DISPLAY_UNMAPPED, name::DISPLAY_WINDOW, name::DISPLAY_MEMORY_REFUSED, "display_volume_slice", "display_direct", "presented_from_memory", "presented_unwritten_black"] {
            assert!(row.split(' ').any(|t| t.starts_with(&format!("{key}="))), "{key} in {row}");
        }
        let before = token(name::DISPLAY_MEMORY_REFUSED);
        note_memory_refused("display_memory_tiling_unknown");
        note_memory_refused("display_memory_tiling_unknown");
        assert!(token(name::DISPLAY_MEMORY_REFUSED) >= before + 2);
    }

    #[test]
    fn no_command_buffer_is_named_and_a_size_change_makes_another_ring() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32);
        assert_eq!(p.prepare(Some(s), &info(64, 32, SDR), &mut Rec(log.clone(), true), &leaf()), Err(name::PRESENT_NO_COMMAND_BUFFER));
        let a = p.prepare(Some(s), &info(64, 32, SDR), &mut Rec(log.clone(), false), &leaf()).unwrap();
        let b = p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 128, 32)), &info(128, 32, SDR), &mut Rec(log.clone(), false), &leaf()).unwrap();
        assert_ne!(a.image, b.image);
        assert_eq!((b.width, b.height), (128, 32));
    }

    #[test]
    fn a_copy_ends_the_open_rendering_instance_first() {
        let log = Arc::new(Log::default());
        let ended = Arc::new(Log::default());
        let e = ended.clone();
        let lf = RenderLeaf::new(Box::new(move |cb| e.0.lock().push(format!("end cb{}", cb.as_raw()))));
        lf.begin(vk::CommandBuffer::from_raw(77));
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 8, 8)), &info(8, 8, SDR), &mut Rec(log.clone(), false), &lf).unwrap();
        assert_eq!(*ended.0.lock(), vec!["end cb77".to_string()]);
        assert!(!lf.is_open(vk::CommandBuffer::from_raw(77)));
    }

    #[test]
    fn nshot_counts_flips_and_fires_once() {
        arm_nshot(3, PathBuf::from("x.png"));
        assert_eq!(nshot_due(), None);
        assert_eq!(nshot_due(), None);
        assert_eq!(nshot_due(), Some(PathBuf::from("x.png")));
        assert_eq!(nshot_due(), None);
    }

    #[test]
    fn the_saved_word_passes_and_a_word_outside_the_twelve_is_drawn_and_counted_not_refused() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 1280, 720);
        // The saved word: copied, with no note (it must change nothing; the counters are process-wide and other tests count, so the
        // decision's own notes are checked, not the totals).
        assert!(p.prepare(Some(s), &info(1280, 720, SDR), &mut rec, &leaf()).is_ok());
        assert_eq!(offscreen::decide_noted(SDR, s.format, &[vk::ColorSpaceKHR::SRGB_NONLINEAR]).1, offscreen::Notes::NONE);
        let before = offscreen::note_counts();
        // Every word of the table and of the game's other table words is copied under its image's own format and counted by note.
        for word in [0x8100_0000_2200_0001u64, 0x8100_0000_2300_0000, 0x8200_0000_2200_0000, 0x8101_0000_2200_0000, 0x8100_0001_2200_0000, 0x4800_0006_2200_0000, 0, u64::MAX] {
            assert!(p.prepare(Some(s), &info(1280, 720, word), &mut rec, &leaf()).is_ok(), "{word:#018x}");
        }
        let after = offscreen::note_counts();
        assert!(after[0] >= before[0] + 8, "display_word_unlisted counted per flip");
        assert!(refused_words().iter().all(|(w, _)| *w != SDR), "the saved word is never on the refused list");
        // HDR is still refused by its own name where the device offers no HDR10 colour space: nothing recorded for it.
        let n = log.0.lock().len();
        assert_eq!(p.prepare(Some(s), &info(1280, 720, HDR), &mut rec, &leaf()), Err("display_transfer:hdr_colour_space_not_offered"));
        assert_eq!(log.0.lock().len(), n, "nothing is made or recorded for a refusal");
        // A linear word is carried with the output pass's encode (no longer a refusal); a B-first linear float word with the swap too.
        let lin = p.prepare(Some(s), &info(1280, 720, 0x8100_0006_2200_0000), &mut rec, &leaf()).unwrap();
        assert_eq!((lin.output.space, lin.output.encode_srgb, lin.output.swap_rb), (vk::ColorSpaceKHR::SRGB_NONLINEAR, true, false));
        let f16 = surface(vk::Format::R16G16B16A16_SFLOAT, 64, 64);
        let lin_bgr = p.prepare(Some(f16), &info(64, 64, 0xC001_0006_0000_0000), &mut rec, &leaf()).unwrap();
        assert_eq!((lin_bgr.output.space, lin_bgr.output.encode_srgb, lin_bgr.output.swap_rb), (vk::ColorSpaceKHR::SRGB_NONLINEAR, true, true));
        // A float image under an unlisted word is plain SDR: copied (the image's own format).
        assert!(p.prepare(Some(f16), &info(64, 64, 0x4800_0000_2200_0000), &mut rec, &leaf()).is_ok());
        // The image's layout is the image's own: the saved word over another display layout is drawn and counted a mismatch.
        assert!(p.prepare(Some(surface(vk::Format::B8G8R8A8_UNORM, 1280, 720)), &info(1280, 720, SDR), &mut rec, &leaf()).is_ok());
    }

    /// A device that offers the HDR10 colour space: the HDR word is carried in it.
    struct HdrOps(Ops);

    impl PresentOps for HdrOps {
        fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
            self.0.make(format, w, h)
        }
        fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool, at: SrcAt) {
            self.0.copy(cb, src, dst, w, h, first, at)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, offset: u64, dst: vk::Image, w: u32, h: u32, row_length: u32, first: bool) {
            self.0.copy_buffer(cb, src, offset, dst, w, h, row_length, first)
        }
        fn clear(&self, cb: vk::CommandBuffer, dst: vk::Image, first: bool) {
            self.0.clear(cb, dst, first)
        }
        fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
            vec![vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::HDR10_ST2084_EXT]
        }
    }

    #[test]
    fn an_hdr_word_on_a_device_that_offers_hdr10_is_carried_in_that_colour_space_and_the_live_path_agrees_with_the_final_copy() {
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(HdrOps(Ops(log.clone(), Mutex::new(0)))));
        let mut rec = Rec(log.clone(), false);
        let s = surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 64);
        let t = p.prepare(Some(s), &info(64, 64, HDR), &mut rec, &leaf()).unwrap();
        assert_eq!(t.output, crate::gpu::vk::present::Output { space: vk::ColorSpaceKHR::HDR10_ST2084_EXT, encode_srgb: false, swap_rb: false });
        assert!(!t.output.pass().needed(), "the PQ values go to the HDR10 swapchain as they are");
        // Both paths take the one decision: for every word of a table, the live decision (the device's spaces) and the final copy's
        // (the picture's) agree on the layout, and differ only on the HDR word's device fallback.
        let table = [SDR, HDR, 0x8100_0000_2200_0001, 0x8100_0000_2300_0000, 0x8000_0000_2200_0000, 0x8101_0000_2200_0000, 0x8100_0001_2200_0000, 0, u64::MAX];
        for word in table {
            for format in [vk::Format::A2B10G10R10_UNORM_PACK32, vk::Format::R8G8B8A8_UNORM] {
                let copy = offscreen::display_for(word, format, &offscreen::PICTURE_SPACES);
                let live = offscreen::display_for(word, format, &[vk::ColorSpaceKHR::SRGB_NONLINEAR]);
                assert_eq!(copy, live, "{word:#018x} {format:?}");
            }
        }
    }

    /// A device whose colour spaces are those a made-up `vkGetPhysicalDeviceSurfaceFormatsKHR` answer names, through the same `spaces` code `VkPresentOps` uses.
    struct ReportedOps(Ops, spaces::Kept);

    impl PresentOps for ReportedOps {
        fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
            self.0.make(format, w, h)
        }
        fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool, at: SrcAt) {
            self.0.copy(cb, src, dst, w, h, first, at)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, offset: u64, dst: vk::Image, w: u32, h: u32, row_length: u32, first: bool) {
            self.0.copy_buffer(cb, src, offset, dst, w, h, row_length, first)
        }
        fn clear(&self, cb: vk::CommandBuffer, dst: vk::Image, first: bool) {
            self.0.clear(cb, dst, first)
        }
        fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
            self.1.get().list
        }
    }

    #[test]
    fn the_surface_reports_decide_the_hdr_word_and_an_sdr_surface_gives_the_answer_it_always_did() {
        let f = |format, color_space| vk::SurfaceFormatKHR { format, color_space };
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        let sdr_report = [f(vk::Format::B8G8R8A8_UNORM, vk::ColorSpaceKHR::SRGB_NONLINEAR)];
        let hdr_report = [f(vk::Format::B8G8R8A8_UNORM, vk::ColorSpaceKHR::SRGB_NONLINEAR), f(a2b10, vk::ColorSpaceKHR::HDR10_ST2084_EXT)];
        let reports: [(&str, Option<spaces::Spaces>, [Result<(), &str>; 2]); 4] = [
            // The trait default (before the surface was asked) and an SDR-only surface: the HDR word is not offered, as it was.
            ("no surface asked", None, [Err("display_transfer:hdr_colour_space_not_offered"), Ok(())]),
            ("sdr only", Some(spaces::from_query(Ok(&sdr_report))), [Err("display_transfer:hdr_colour_space_not_offered"), Ok(())]),
            // An HDR10 surface: the colour space is offered and the word is carried in it.
            ("sdr and hdr10", Some(spaces::from_query(Ok(&hdr_report))), [Ok(()), Ok(())]),
            // A failed query: the named fallback, which is the SDR-only answer.
            ("query failed", Some(spaces::from_query(Err(vk::Result::ERROR_SURFACE_LOST_KHR))), [Err("display_transfer:hdr_colour_space_not_offered"), Ok(())]),
        ];
        for (what, report, want) in reports {
            for (word, want) in [HDR, SDR].into_iter().zip(want) {
                let log = Arc::new(Log::default());
                let kept = spaces::Kept::new();
                if let Some(r) = report.clone() {
                    kept.keep(r);
                }
                let mut p = Presenter::new(Box::new(ReportedOps(Ops(log.clone(), Mutex::new(0)), kept)));
                let mut rec = Rec(log.clone(), false);
                let got = p.prepare(Some(surface(a2b10, 64, 64)), &info(64, 64, word), &mut rec, &leaf()).map(|_| ());
                assert_eq!(got, want, "{what}, word {word:#018x}");
            }
        }
    }

    /// A device that offers exactly the colour spaces it is given (a made-up `vkGetPhysicalDeviceSurfaceFormatsKHR` answer).
    struct OfferOps(Ops, Vec<vk::ColorSpaceKHR>);

    impl PresentOps for OfferOps {
        fn make(&self, format: vk::Format, w: u32, h: u32) -> Result<Vec<vk::Image>, String> {
            self.0.make(format, w, h)
        }
        fn copy(&self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32, first: bool, at: SrcAt) {
            self.0.copy(cb, src, dst, w, h, first, at)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, offset: u64, dst: vk::Image, w: u32, h: u32, row_length: u32, first: bool) {
            self.0.copy_buffer(cb, src, offset, dst, w, h, row_length, first)
        }
        fn clear(&self, cb: vk::CommandBuffer, dst: vk::Image, first: bool) {
            self.0.clear(cb, dst, first)
        }
        fn colour_spaces(&self) -> Vec<vk::ColorSpaceKHR> {
            self.1.clone()
        }
    }

    #[test]
    fn each_of_the_twelve_words_gets_its_colour_space_and_pass_on_devices_that_offer_sdr_only_scrgb_hdr10_or_both() {
        const S: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        const X: vk::ColorSpaceKHR = vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;
        const H: vk::ColorSpaceKHR = vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        type Shown = Result<(vk::ColorSpaceKHR, bool, bool), &'static str>;
        let reports: [(&str, Vec<vk::ColorSpaceKHR>); 4] = [("sdr only", vec![S]), ("scrgb", vec![S, X]), ("hdr10", vec![S, H]), ("both", vec![S, H, X])];
        let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
        let a2r10 = vk::Format::A2R10G10B10_UNORM_PACK32;
        let f16 = vk::Format::R16G16B16A16_SFLOAT;
        let not_offered = Err("display_transfer:hdr_colour_space_not_offered");
        let not_carried = Err("display_transfer:hdr_not_carried");
        let all = |v: Shown| [v; 4];
        // (word, the image it names, the answer on each report in the order above)
        let table: [(u64, vk::Format, [Shown; 4]); 12] = [
            (0x8000_0000_2200_0000, vk::Format::R8G8B8A8_UNORM, all(Ok((S, false, false)))),
            (0x8000_0000_0000_0000, vk::Format::B8G8R8A8_UNORM, all(Ok((S, false, false)))),
            (0x8100_0006_2200_0000, a2b10, all(Ok((S, true, false)))),
            (0x8100_0006_0000_0000, a2r10, all(Ok((S, true, false)))),
            (0x8100_0000_2200_0000, a2b10, all(Ok((S, false, false)))),
            (0x8100_0000_0000_0000, a2r10, all(Ok((S, false, false)))),
            (0x8100_0704_2200_0000, a2b10, [not_offered, not_offered, Ok((H, false, false)), Ok((H, false, false))]),
            (0x8100_0704_0000_0000, a2r10, [not_offered, not_offered, Ok((H, false, false)), Ok((H, false, false))]),
            (0xC001_0006_2200_0000, f16, [Ok((S, true, false)), Ok((X, false, false)), Ok((S, true, false)), Ok((X, false, false))]),
            (0xC001_0006_0000_0000, f16, [Ok((S, true, true)), Ok((X, false, true)), Ok((S, true, true)), Ok((X, false, true))]),
            (0xC001_0707_2200_0000, f16, [not_carried, Ok((X, false, false)), not_carried, Ok((X, false, false))]),
            (0xC001_0707_0000_0000, f16, [not_carried, Ok((X, false, true)), not_carried, Ok((X, false, true))]),
        ];
        for (word, image, want) in table {
            for ((what, offered), want) in reports.iter().zip(want) {
                let log = Arc::new(Log::default());
                let mut p = Presenter::new(Box::new(OfferOps(Ops(log.clone(), Mutex::new(0)), offered.clone())));
                let mut rec = Rec(log.clone(), false);
                let got = p.prepare(Some(surface(image, 64, 64)), &info(64, 64, word), &mut rec, &leaf()).map(|t| (t.output.space, t.output.encode_srgb, t.output.swap_rb));
                assert_eq!(got, want, "{what}, word {word:#018x}");
                if let Ok(t) = p.prepare(Some(surface(image, 64, 64)), &info(64, 64, word), &mut rec, &leaf()) {
                    // The pass is asked for exactly when the encode or the swap is; the SDR words are the image as it is.
                    assert_eq!(t.output.pass().needed(), t.output.encode_srgb || t.output.swap_rb);
                    if (word >> 32) as u16 == 0 || word == 0x8000_0000_2200_0000 {
                        assert_eq!(t.output, crate::gpu::vk::present::Output::SDR, "{word:#018x} must change nothing");
                    }
                }
            }
        }
    }

    #[test]
    fn the_ring_images_and_the_recorded_work_of_an_sdr_word_do_not_depend_on_the_device_offer() {
        // Must change nothing: the same log (one ring, one use, one copy) on every report, and no pass.
        let mut logs = Vec::new();
        for offered in [vec![vk::ColorSpaceKHR::SRGB_NONLINEAR], vec![vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::HDR10_ST2084_EXT, vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT]] {
            let log = Arc::new(Log::default());
            let mut p = Presenter::new(Box::new(OfferOps(Ops(log.clone(), Mutex::new(0)), offered)));
            let t = p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 64)), &info(64, 64, SDR), &mut Rec(log.clone(), false), &leaf()).unwrap();
            assert_eq!(t.output, crate::gpu::vk::present::Output::SDR);
            logs.push(log.0.lock().clone());
        }
        assert_eq!(logs[0], logs[1]);
        assert_eq!(logs[0].len(), 3, "make, use, copy: nothing for an output pass in the ticket's batch");
    }

    #[test]
    fn a_flip_the_swapchain_took_is_counted_by_what_it_showed_and_a_failed_present_is_no_picture() {
        let before = shown_counts();
        let repeat_before = repeat_counts();
        note_shown(Shown::NewPicture, true);
        note_shown(Shown::RepeatPicture, true);
        note_shown(Shown::RepeatPicture, true);
        note_shown(Shown::GameRepeat, true);
        note_shown(Shown::RefusedRepeat, true);
        note_shown(Shown::HueClear, true);
        // A failed present of a new picture counts as a failure, under no kind of picture.
        note_shown(Shown::NewPicture, false);
        let after = shown_counts();
        assert_eq!((after.0 - before.0, after.1 - before.1, after.2 - before.2, after.3 - before.3), (1, 4, 1, 1));
        let repeat_after = repeat_counts();
        assert_eq!((repeat_after.0 - repeat_before.0, repeat_after.1 - repeat_before.1, repeat_after.2 - repeat_before.2), (2, 1, 1));
        let row = row();
        for token in ["presented_new_picture", "presented_repeat_picture", "presented_hue_clear", "present_attempt_failed"] {
            assert!(row.split(' ').any(|t| t.split('=').next() == Some(token)), "{token} in {row}");
        }
    }

    #[test]
    fn the_row_names_each_lost_flip_after_the_swapchain_count_in_order() {
        let row = row();
        let names: Vec<&str> = row.split(' ').map(|t| t.split('=').next().unwrap()).collect();
        let tail = ["present_dropped", name::PRESENT_FLIP_REPLACED, name::PRESENT_FLIP_BLANK, name::PRESENT_FLIP_UNSIZED, name::PRESENT_FLIP_OVERSIZED];
        assert_eq!(&names[names.len() - 5..], &tail, "{row}");
        assert_eq!(&names[..6], ["present_ticketed", "present_not_written", "display_transfer", "present_ring_failed", "present_no_command_buffer", "presented"], "the earlier tokens keep their place: {row}");
        assert!(row.split(' ').all(|t| t.split_once('=').is_some_and(|(_, v)| v.parse::<u64>().is_ok())), "{row}");
    }

    fn facts(address: u64, image: bool, inside_other: bool, attempted: bool, earlier_authority: bool) -> DisplayFacts {
        DisplayFacts { address, image, inside_other, attempted, earlier_authority }
    }

    #[test]
    fn the_store_state_at_a_display_address_names_one_reason_and_never_another_image() {
        const A: u64 = 0x1019f00000;
        let cases = [
            // The pm11wi flips: an image is at the display base, a draw fetched it for writing and none recorded.
            (facts(A, true, false, true, false), Absence::WriterUnrecorded),
            (facts(A, true, false, false, false), Absence::NoWriter),
            (facts(A, true, false, false, true), Absence::StaleAuthority),
            // A writer of this frame outranks authority from before: the picture would be this frame's, not the old one.
            (facts(A, true, false, true, true), Absence::WriterUnrecorded),
            (facts(A, false, false, false, false), Absence::NoImage),
            // An image of another base holding the address is named, never taken for the display buffer.
            (facts(A, false, true, false, false), Absence::OtherBase),
            // Facts of an image that is not at the address do not leak into its reason.
            (facts(A, false, false, true, true), Absence::NoImage),
            (facts(A, false, true, true, true), Absence::OtherBase),
            // An overlap does not matter once an image is at the address itself.
            (facts(A, true, true, false, false), Absence::NoWriter),
            (facts(0, true, true, true, true), Absence::NoAddress),
            (DisplayFacts::default(), Absence::NoAddress),
        ];
        for (f, want) in cases {
            assert_eq!(Absence::classify(f), want, "{f:?}");
        }
        let names: std::collections::BTreeSet<_> = Absence::ALL.iter().map(|a| a.name()).collect();
        assert_eq!(names.len(), Absence::ALL.len(), "each reason has its own name");
        assert!(Absence::ALL.iter().enumerate().all(|(i, a)| *a as usize == i), "the counters follow `ALL`");
    }

    #[test]
    fn an_absent_display_is_counted_under_its_reason_in_the_row_and_the_ticket_path_leaves_the_counters_alone() {
        let token = |key: &str| row().split(' ').find_map(|t| t.strip_prefix(key)?.strip_prefix('=')?.parse::<u64>().ok()).unwrap();
        let before: Vec<u64> = Absence::ALL.iter().map(|a| token(a.name())).collect();
        note_absence(Absence::WriterUnrecorded);
        note_absence(Absence::WriterUnrecorded);
        note_absence(Absence::StaleAuthority);
        let after: Vec<u64> = Absence::ALL.iter().map(|a| token(a.name())).collect();
        let rise: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
        // The counters are process-wide and other tests may count too: each told reason rose by at least what was told.
        assert!(rise[Absence::WriterUnrecorded as usize] >= 2 && rise[Absence::StaleAuthority as usize] >= 1, "{rise:?}");
        // The present's own copy and refusal do not count an absence (only the image store's answer does): no counter falls, and the tokens stay in the row.
        let mid = absence_counts();
        let log = Arc::new(Log::default());
        let mut p = Presenter::new(Box::new(Ops(log.clone(), Mutex::new(0))));
        let mut rec = Rec(log.clone(), false);
        assert!(p.prepare(Some(surface(vk::Format::A2B10G10R10_UNORM_PACK32, 64, 32)), &info(64, 32, SDR), &mut rec, &leaf()).is_ok());
        assert_eq!(p.prepare(Some(surface(vk::Format::R32_SFLOAT, 64, 32)), &info(64, 32, SDR), &mut rec, &leaf()), Err("display_transfer:image_format"));
        assert!(mid.iter().zip(absence_counts()).all(|(m, n)| n >= *m));
        assert!(Absence::ALL.iter().all(|a| row().contains(&format!("{}=", a.name()))), "{}", row());
    }
}
