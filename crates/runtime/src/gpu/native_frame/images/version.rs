//! A owns the authoritative interval and subresource index in Ledger.
//! Preserve live versions across flips. Split overlaps and retain unaffected
//! bytes, rectangles, planes, layers and parked incarnations. Index physical
//! runs as well as virtual ranges. Never infer ownership from a base, image
//! handle, declared write, map stamp or dense allocation alone.
//!
//! A version describes one uniform piece. Split at backing, aspect, level,
//! layer, sample, coverage, content or producer changes. A texel receipt
//! does not initialize padding. Inspect every requested piece before using
//! any. Missing, stale, unordered, partially known or unmapped inputs refuse
//! at the consumer. History is the only publisher, including for transfers.
//!
//! B submits recorded pieces. H supplies alias cuts and remaps. E supplies
//! per-region content. D asks for the exact previous incarnation through
//! inspect/revalidate. Neither a parked lookup nor fresh.rs may bypass them.

use super::super::{
    compute::GuestRange,
    detile::NativeLayout,
    issue::seam::{BufRef, RangeMark, Span, Surface},
    resource::{Access, Batch, Destination, Invalidation, Operation, Phase, RecordedWrite, UnresolvedDestination},
};
use super::CoverRect;
use crate::mem::BackingRun;
use ash::vk;
use std::sync::Arc;

/// Stable identity assigned by A. Never recycle across flips, retirement or
/// address reuse. Multiple native representations can share a logical id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ImageId {
    pub logical: u64,
    pub incarnation: u64,
}

/// Full layout of a single aspect. Reuse the decoded layout including mip
/// offsets, tail, padding and volume rules. Keep the actual layer stride,
/// sample count and metadata dependencies even for a small requested view.
/// Store once per incarnation/plane. A missing layout cannot prove a reshape.
#[derive(Clone, Debug)]
pub(crate) struct ImageLayout {
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    pub layers: u32,
    pub samples: u32,
    pub stride: u64,
    pub layout: Arc<NativeLayout>,
    pub plane: GuestRange,
    pub metadata: Arc<[GuestRange]>,
}

/// One actual binding. Span is finite, one mip and a nonempty layer range.
/// Surface supplies image, view, format and exactly one aspect. Split mixed
/// depth/stencil access. Metadata bytes have an independent game buffer.
/// Host bytes require a completed real write before an upload can use them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resource {
    Image { id: ImageId, surface: Surface, span: Span },
    Buffer(BufRef),
    Metadata(BufRef),
    Host,
}

/// Half-open bytes and optional texel clip within one binding. For an
/// image bytes bound the subresource, not proof of linear texel addressing.
/// None means all texels of the selected subresource or a byte-only region.
/// A volume uses z slices. Split nonuniform samples into separate masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub resource: Resource,
    pub bytes: GuestRange,
    pub rect: Option<CoverRect>,
    pub z: Option<(u32, u32)>,
    pub samples: Option<u64>,
}

/// Reject empty and wrapped intervals before lookup, cutting or publication.
pub(crate) fn checked_end(range: GuestRange) -> Result<u64, &'static str> {
    range
        .base
        .checked_add(range.len)
        .filter(|&end| end > range.base)
        .ok_or("resource_invalid_range")
}

/// A physical interval, either a direct allocation or an independently
/// tracked native allocation. Use Owned only with proven exclusive identity
/// and lifetime. All aliases of that storage use the same allocation id
/// and offsets. An unknown mapping cannot be promoted to Owned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Storage {
    Direct(BackingRun),
    Owned {
        bytes: GuestRange,
        offset: u64,
        lifetime: u64,
    },
}

impl Storage {
    /// Virtual span and underlying storage offset. Both ends must exist.
    fn bounds(self) -> Result<(GuestRange, u64), &'static str> {
        let (bytes, offset) = match self {
            Self::Direct(r) => (
                GuestRange {
                    base: r.guest,
                    len: r.backing.len,
                },
                r.backing.physical,
            ),
            Self::Owned { bytes, offset, .. } => (bytes, offset),
        };
        checked_end(bytes)?;
        offset.checked_add(bytes.len).ok_or("resource_physical_overflow")?;
        Ok((bytes, offset))
    }
}

/// Physical identity and CPU history at capture. One run per piece, split
/// arrays and sparse mappings at run boundaries. RangeMark.map is the map
/// generation. BackingRun carries physical address, lifetime, exposure and
/// writer protection. watch is the CPU reset-ledger cursor. Allocation is
/// the game's allocation occurrence, independent of its virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Backing {
    pub allocation: u64,
    pub storage: Storage,
    pub mark: RangeMark,
    pub watch: u64,
}

impl Backing {
    /// Clip without weakening lifetime or CPU evidence. The caller must
    /// separately validate mapping, exposure, aliases and intervening writes.
    pub(crate) fn clip(self, bytes: GuestRange) -> Result<Self, &'static str> {
        let end = checked_end(bytes)?;
        let (held, base) = self.storage.bounds()?;
        if bytes.base < held.base || end > checked_end(held)? {
            return Err("resource_missing_backing");
        }
        let offset = base + (bytes.base - held.base);
        let storage = match self.storage {
            Storage::Direct(mut run) => {
                run.backing.physical = offset;
                run.guest = bytes.base;
                run.backing.len = bytes.len;
                Storage::Direct(run)
            }
            Storage::Owned { lifetime, .. } => Storage::Owned {
                bytes,
                offset,
                lifetime,
            },
        };
        Ok(Self { storage, ..self })
    }

    /// Physical overlap for two already revalidated, clipped runs. A changed
    /// lifetime on shared bytes invalidates the old claim, never proves reuse.
    pub(crate) fn overlaps(self, other: Self) -> Result<bool, &'static str> {
        let ((a, x), (b, y)) = (self.storage.bounds()?, other.storage.bounds()?);
        match (self.storage, other.storage) {
            (Storage::Direct(_), Storage::Direct(_)) => (),
            (Storage::Owned { .. }, Storage::Owned { .. }) if self.allocation == other.allocation => (),
            (Storage::Owned { .. }, Storage::Owned { .. }) => return Ok(false),
            _ => return Err("resource_alias_unproven"),
        }
        Ok(x < y + b.len && y < x + a.len)
    }
}

/// Immutable receipt key, allocated once by A. A transfer retains the source
/// id as provenance. This key is neither a queue time nor a reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VersionId(pub u64);

/// Actual clear payload in the producing format. Color words are the exact
/// ClearColorValue bits, depth holds f32 bits. Never infer these from a flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClearValue {
    Color { format: vk::Format, words: [u32; 4] },
    Depth(u32),
    Stencil(u8),
    Fill(u32),
}

/// E classifies each uniform region independently. Plain means actual game
/// bytes. Native retains logical image contents without compression decoding.
/// Pending and Unknown are unreadable until replaced by a real producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Content {
    Clear(ClearValue),
    Plain,
    Native,
    Pending { source: VersionId, resolve: Operation },
    Unknown(&'static str),
}

/// Recorded work retains its exact declaration and batch through completion.
/// A completed host upload has no invented GPU queue.
#[derive(Clone, Debug)]
pub(crate) enum Producer {
    Gpu { write: Arc<RecordedWrite>, phase: Phase },
    Host { event: u64 },
}

/// One authoritative piece. A recorded producer still needs J's dependency
/// check at use. origin links a conversion, mirror, resolve or depth export.
#[derive(Clone, Debug)]
pub(crate) struct ResourceVersion {
    pub id: VersionId,
    pub region: Region,
    pub backing: Backing,
    pub producer: Producer,
    pub content: Content,
    pub origin: Option<VersionId>,
}

/// A blocker cannot publish. Skipped is a known failed operation with known
/// reach. Possible covers bounded or unbounded uncertainty until I resolves
/// the descriptor. Preserve the original cause when splitting either kind.
#[derive(Clone, Debug)]
pub(crate) enum Blocker {
    Skipped {
        at: super::At,
        region: Region,
        backing: Option<Backing>,
        why: &'static str,
    },
    Possible(UnresolvedDestination),
}

/// Borrowed evidence for one requested clip, before consumer validation.
/// The source can be at a different virtual address. Do not treat a gap or
/// a failed iteration as an empty successful plan.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Evidence<'a> {
    Version(&'a ResourceVersion),
    Blocked(&'a Blocker),
    Missing(&'static str),
}

/// A implements this on the persistent ledger. All methods run under the
/// store lock, with no waits or reentrant callbacks. Index by affected pieces.
/// A failed mutation must leave no partial publication. If tracking fails,
/// retain a protective blocker or stop the affected work by name.
pub(crate) trait ResourceHistory {
    /// Register an immutable layout before first use. A conflicting change
    /// requires a new incarnation. Link an existing logical resource only
    /// with proven provenance. Never infer size from a minimum read.
    fn register(
        &mut self,
        image: vk::Image,
        related: Option<ImageId>,
        layout: Arc<ImageLayout>,
    ) -> Result<ImageId, &'static str>;
    /// Resolve the active image and view before declaring any output.
    /// Retired, parked or replaced views cannot claim the current binding.
    fn identity(&self, surface: Surface) -> Result<ImageId, &'static str>;
    /// Retrieve the complete layout, including for parked images.
    fn layout(&self, id: ImageId, aspect: vk::ImageAspectFlags) -> Result<&ImageLayout, &'static str>;
    /// Visit an exact partition in consumer coordinates, including gaps.
    /// Select by game order, rejecting unordered conflicting candidates.
    fn inspect(
        &self,
        request: Region,
        runs: &[Backing],
        access: Access,
        visit: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str>;
    /// Check the same producer, physical clip, CPU history and incarnation
    /// again after a wait, split, remap or unlocked recording interval.
    fn revalidate(
        &self,
        id: VersionId,
        region: Region,
        current: Backing,
        access: Access,
    ) -> Result<&ResourceVersion, &'static str>;
    /// Commit all actual outputs and alias cuts atomically. Check source ids,
    /// tickets and old contents first. B has checked the GPU lookup results.
    /// Drain the records on success, leaving
    /// reusable scratch. Push one id per drained record (one uniform piece,
    /// never split at publish), in input order. Never replay a claim.
    fn publish(
        &mut self,
        writes: super::super::resource::VerifiedWrites<'_>,
        cuts: &[Invalidation],
        ids: &mut Vec<VersionId>,
    ) -> Result<(), &'static str>;
    /// Record real host bytes after CPU publication and write-watch capture.
    fn host_write(
        &mut self,
        region: Region,
        backing: Backing,
        event: u64,
        cuts: &[Invalidation],
    ) -> Result<VersionId, &'static str>;
    /// Insert a refusal. Only a resolved disjoint reach or a later proven
    /// ordered overwrite can release the affected pieces.
    fn block(&mut self, cause: Blocker) -> Result<(), &'static str>;
    /// B calls this from Visibility::narrow. Compare the original occurrence,
    /// descriptor version and mapping before replacing its possible reach.
    /// A failed comparison keeps the blocker. Resolution never creates data.
    fn narrow(&mut self, previous: &UnresolvedDestination, resolved: Destination) -> Result<(), &'static str>;
    /// Apply remaps or external alias changes without minting contents.
    fn invalidate(&mut self, cuts: &[Invalidation]) -> Result<(), &'static str>;
    /// Pin a consumed version until this dependent batch completes.
    fn retain(&mut self, id: VersionId, until: Batch) -> Result<(), &'static str>;
    /// Advance only on J's observed progress. Reclaim superseded versions
    /// after all consumers, including side and sparse dependencies, finish.
    fn progress(&mut self, batch: Batch, phase: Phase) -> Result<(), &'static str>;
}
