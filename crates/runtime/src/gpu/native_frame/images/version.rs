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
    issue::seam::{BufRef, RangeMark, Span, Surface, Use},
    resource::{
        Access, Batch, Coverage, CpuWriteHistory, Destination, Invalidation, LookupTicket, Operation, Phase,
        RecordedWrite, UnresolvedDestination, VerifiedWrites, WriteDeclaration,
    },
};
use super::CoverRect;
use crate::mem::BackingRun;
use ash::vk;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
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

impl Region {
    /// G487 (unit NA): a report that names no image. A history lookup that fails before an image id exists (`is_lookup_miss`: the image,
    /// its view or its layout is not in the history) cannot build a `Region`, which needs an id. The carried note of such a miss is this
    /// one: the surface's guest `base` (one byte, so the range is never empty) and no image, no rect, no layer and no samples. Its
    /// `resource` is `Resource::Host`, the one variant that names no image or buffer. Every reader of a carried report takes only
    /// `bytes` (the base for the taint note, the range for its roots) and the reason name, never the resource.
    pub(crate) fn bare(base: u64) -> Region {
        Region { resource: Resource::Host, bytes: GuestRange { base, len: 1 }, rect: None, z: None, samples: None }
    }
}

/// The three names of a history lookup that failed before an image id existed (`ResourceHistory::retained_identity` and `layout`):
/// the image is not registered, the registered image holds another view under the same view handle, the image holds no layout for the
/// aspect. G487: under a live book the command runs on what the game's memory holds and the miss is counted unproven with a
/// region-less note (`Region::bare`); a strict replay refuses each name as before. The binding of the command does not come from the
/// history: it takes the view the descriptor states (the `Surface` the image store built from the T# or the target registers), so a view
/// or layout the history has not registered or has registered differently changes nothing about what is bound.
pub(crate) fn is_lookup_miss(why: &str) -> bool {
    matches!(why, "resource_image_unknown" | "resource_view_changed" | "resource_image_layout_unknown")
}

/// Reject empty and wrapped intervals before lookup, cutting or publication.
pub(crate) fn checked_end(range: GuestRange) -> Result<u64, &'static str> {
    range
        .base
        .checked_add(range.len)
        .filter(|&end| end > range.base)
        .ok_or("resource_invalid_range")
}

/// Visit the exact layout window of each selected layer of one mip.
pub(super) fn visit_image_cells(
    layout: &ImageLayout,
    request: Region,
    mut visit: impl FnMut(Region) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let Resource::Image { id, surface, span } = request.resource else {
        return Err("resource_image_binding_required");
    };
    let invalid = "resource_invalid_subresource";
    let last = span.first.checked_add(span.count).ok_or(invalid)?;
    let end = checked_end(request.bytes)?;
    if span.count == 0 || last > layout.layers || span.lo != span.hi
        || span.lo as usize >= layout.layout.mips.len()
        || request.bytes.base < layout.plane.base || end > checked_end(layout.plane)?
    {
        return Err(invalid);
    }
    let (offset, len) = layout.layout.level_bytes(span.lo).unwrap_or((0, layout.stride));
    if len == 0 || offset.checked_add(len).is_none_or(|end| end > layout.stride) {
        return Err(invalid);
    }
    let layer_start = |layer: u32| {
        layout.stride.checked_mul(layer.into())
            .and_then(|delta| layout.plane.base.checked_add(delta))
            .and_then(|start| start.checked_add(offset))
            .ok_or(invalid)
    };
    let start = layer_start(span.first)?;
    let stop = layer_start(last - 1)?.checked_add(len).ok_or(invalid)?;
    if start < request.bytes.base || stop > end {
        return Err("resource_missing_backing");
    }
    for layer in span.first..last {
        visit(Region {
            resource: Resource::Image { id, surface, span: Span { first: layer, count: 1, ..span } },
            bytes: GuestRange { base: layer_start(layer)?, len },
            ..request
        })?;
    }
    Ok(())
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
    pub(crate) fn guest_range(self) -> GuestRange {
        match self.storage {
            Storage::Direct(run) => GuestRange { base: run.guest, len: run.backing.len },
            Storage::Owned { bytes, .. } => bytes,
        }
    }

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
    ///
    /// A Direct run and an Owned run of different allocations share no byte: Direct bytes are blocks of the game's direct memory,
    /// Owned bytes are one runtime allocation with one view (`mem::resource_backing_aliases`), and the two kinds are separate
    /// domains in the physical index (`physical`, `Domain`), which never compares across domains. Both allocation ids come from
    /// one counter (`mem::next_backing_lifetime`), so no Direct and Owned run of the engine's own records ever share an id. One
    /// that does contradicts the records and stays refused.
    pub(crate) fn overlaps(self, other: Self) -> Result<bool, &'static str> {
        let ((a, x), (b, y)) = (self.storage.bounds()?, other.storage.bounds()?);
        match (self.storage, other.storage) {
            (Storage::Direct(_), Storage::Direct(_)) => (),
            (Storage::Owned { lifetime: left, .. }, Storage::Owned { lifetime: right, .. })
                if self.allocation == other.allocation && left == right => (),
            (Storage::Owned { .. }, Storage::Owned { .. }) => return Ok(false),
            _ if self.allocation != other.allocation => return Ok(false),
            _ => return Err(crate::mem::alias_unproven(
                "version.overlaps.one_allocation_two_kinds", None,
                || format!("{}+{}", self.kind(), other.kind()),
                || format!("{:#x}+{:#x}/{:#x}+{:#x} allocation={} lifetime={}/{}", a.base, a.len, b.base, b.len,
                    self.allocation, self.storage_lifetime(), other.storage_lifetime()),
            )),
        }
        Ok(x < y + b.len && y < x + a.len)
    }

    /// `direct` or `owned`, for the refusal lines.
    pub(crate) fn kind(self) -> &'static str {
        match self.storage { Storage::Direct(_) => "direct", Storage::Owned { .. } => "owned" }
    }

    fn storage_lifetime(self) -> u64 {
        match self.storage { Storage::Direct(run) => run.backing.lifetime, Storage::Owned { lifetime, .. } => lifetime }
    }
}

/// Immutable receipt key, allocated once by A. A transfer retains the source
/// id as provenance. This key is neither a queue time nor a reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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

/// Where the bytes of one retained source clip come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceFrom {
    /// A history version. The current backing is kept separately from the producer's saved cursor.
    Version { backing: Backing, version: VersionId },
    /// A block of a sparse image no memory is bound to: the device's non-resident value (Vulkan, Sparse Resources: with
    /// `residencyNonResidentStrict` an unbound region reads as zeros). No guest backing, no version and no producer stand behind it; the
    /// consumer samples or copies the sparse image itself. The sparse route is offered only where the device reports that property
    /// (`images/create.rs`), so no other device reaches this form.
    DeviceValue,
}

/// One retained source clip and the producer edge the consumer must order (`writer`: the GPU producer of the version, None for a host
/// version and for the device's value, which has no producer to wait for).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageSource {
    pub region: Region,
    pub from: SourceFrom,
    pub writer: Option<Operation>,
}

impl ImageSource {
    pub(crate) fn of_version(region: Region, backing: Backing, version: VersionId, writer: Option<Operation>) -> Self {
        Self { region, from: SourceFrom::Version { backing, version }, writer }
    }

    pub(crate) fn device_value(region: Region) -> Self {
        Self { region, from: SourceFrom::DeviceValue, writer: None }
    }

    /// The version this clip reads; None for the device's value.
    pub(crate) fn version(&self) -> Option<VersionId> {
        match self.from {
            SourceFrom::Version { version, .. } => Some(version),
            SourceFrom::DeviceValue => None,
        }
    }

    pub(crate) fn is_device_value(&self) -> bool {
        matches!(self.from, SourceFrom::DeviceValue)
    }

    /// The refusal for a retained source that no longer holds (a version changed under it, or a block that was the device's value has
    /// been bound since).
    pub(crate) const CHANGED: &'static str = "resource_version_changed";
}

/// One part of the bytes of a cell, in address order: bytes some memory is bound to (history versions and runs describe them) or bytes of a
/// sparse image's non-resident block (the device's value; nothing describes them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CellPart {
    Bound(GuestRange),
    Device(GuestRange),
}

/// Cut `bytes` by the sorted, disjoint `device` ranges: the parts in address order, covering `bytes` exactly. No device range met: one
/// `Bound` part of `bytes` itself. A range that is empty or wraps is refused (`resource_invalid_range`). Pure.
pub(crate) fn split_by_device(bytes: GuestRange, device: &[GuestRange]) -> Result<Vec<CellPart>, &'static str> {
    let end = checked_end(bytes)?;
    let mut parts = Vec::with_capacity(1);
    let mut at = bytes.base;
    for &range in device {
        let stop = checked_end(range)?;
        let (lo, hi) = (range.base.max(at), stop.min(end));
        if lo >= hi {
            continue;
        }
        if lo > at {
            parts.push(CellPart::Bound(GuestRange { base: at, len: lo - at }));
        }
        parts.push(CellPart::Device(GuestRange { base: lo, len: hi - lo }));
        at = hi;
    }
    if at < end {
        parts.push(CellPart::Bound(GuestRange { base: at, len: end - at }));
    }
    Ok(parts)
}

/// A blocker cannot publish. Skipped is a known failed operation with known
/// reach. Possible covers bounded or unbounded uncertainty until I resolves
/// the descriptor. Preserve the original cause when splitting either kind.
///
/// A command whose store can reach several separate parts (the bound parts of a partially resident texture's aperture, or the images an
/// image table names) has one `Possible` for each part, with its own `(at, output)` key (`compute::part_output`): the history blocks the
/// union of their pieces and the command's blockers are counted together (`destination_runs`, `track_destinations`), so a read of any
/// other byte is not blocked by the command (n20xq items 2 and 3).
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
    /// Resolve a known view for a read. Parking preserves the registration
    /// until retirement, while publication still requires active identity.
    fn retained_identity(&self, surface: Surface) -> Result<ImageId, &'static str> {
        self.identity(surface)
    }
    /// Retrieve the complete layout, including for parked images.
    fn layout(&self, id: ImageId, aspect: vk::ImageAspectFlags) -> Result<&ImageLayout, &'static str>;
    /// Whether a color store of this image has published fewer bytes than its declared cell (the allocation padding of a
    /// texel store, `AliasInvalidation::resident_stores`). Only then can a whole-cell read of it find padding with no version
    /// of its own, and `inspect_image` limits the read to the bytes the texels occupy. Any other image keeps the whole-cell
    /// read it always had.
    fn padding_unpublished(&self, _id: ImageId) -> bool {
        false
    }
    /// Visit an exact partition in consumer coordinates, including gaps.
    /// Select by game order, rejecting unordered conflicting candidates.
    fn inspect(
        &self,
        request: Region,
        runs: &[Backing],
        access: Access,
        visit: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str>;
    /// Resolve the native contents of this exact image plane, including a
    /// registered parked incarnation. H/O supply the current backing runs
    /// for every selected mip and layer.
    /// For previous-picture inputs, pass only the receipt ids of the
    /// previous operation's history output. The game selects the allocation
    /// through `request`. Stage the pieces until the entire visit succeeds,
    /// and use J's order check before recording a read.
    fn inspect_image(
        &self,
        request: Region,
        runs: &[Backing],
        access: Access,
        expected: Option<&[VersionId]>,
        visit: &mut dyn FnMut(Region, &ResourceVersion) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.inspect_image_device(request, runs, &[], access, expected, visit, &mut |_| Err("resource_missing_backing"))
    }
    /// `inspect_image` where the bytes of some blocks of a sparse image are the device's value: each cell is cut by the sorted, disjoint
    /// `device` ranges (guest bytes of blocks no memory is bound to, `NativeImages::sparse_reach`); a device part goes to `visit_device` with
    /// no version and needs no run, every other part is inspected against `runs` exactly as `inspect_image` does. An empty `device` is
    /// `inspect_image` exactly. A cell with a device part is never taken as padding-limited texel bytes in that part.
    #[allow(clippy::too_many_arguments)]
    fn inspect_image_device(
        &self,
        request: Region,
        runs: &[Backing],
        device: &[GuestRange],
        access: Access,
        expected: Option<&[VersionId]>,
        visit: &mut dyn FnMut(Region, &ResourceVersion) -> Result<(), &'static str>,
        visit_device: &mut dyn FnMut(Region) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let Resource::Image { id, surface, .. } = request.resource else {
            return Err("resource_image_binding_required");
        };
        if expected.is_some_and(|ids| ids.is_empty()) {
            return Err("resource_history_version_missing");
        }
        let mut accept = |region, evidence: Evidence<'_>| {
            let version = match evidence {
                Evidence::Version(version) => version,
                Evidence::Blocked(Blocker::Skipped { why, .. }) => return Err(*why),
                Evidence::Blocked(Blocker::Possible(store)) => return Err(store.why),
                Evidence::Missing(why) => return Err(why),
            };
            if !same_plane(request.resource, version.region.resource)
                || !native_image_content(surface, version.content)
            {
                return Err("resource_image_contents_unproven");
            }
            if expected.is_some_and(|ids| !ids.contains(&version.id)) {
                return Err("resource_history_version_changed");
            }
            visit(region, version)
        };
        let layout = self.layout(id, surface.aspect)?;
        let padded = self.padding_unpublished(id);
        visit_image_cells(layout, request, |whole| {
            for part in split_by_device(whole.bytes, device)? {
                let cell = match part {
                    CellPart::Device(bytes) => {
                        visit_device(Region { bytes, ..whole })?;
                        continue;
                    }
                    CellPart::Bound(bytes) => Region { bytes, ..whole },
                };
                let texels = if padded {
                    super::super::draw::color_pass::attachment_store_bytes(layout, cell)?
                } else {
                    None
                };
                let Some(texels) = texels else {
                    self.inspect(cell, runs, access, &mut accept)?;
                    continue;
                };
                for bytes in texels {
                    self.inspect(Region { bytes, ..cell }, runs, access, &mut accept)?;
                }
            }
            Ok(())
        })
    }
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
    /// `host_write` where a completed GPU buffer version may give way to the host bytes only if `replaces` agrees to its write
    /// (the GPU wrote the memory itself, in place, so the memory holds what it wrote). A pending GPU version, an image's version
    /// and a host version that is not older never give way. A history that does not tell completed from pending refuses.
    fn host_write_over(
        &mut self,
        region: Region,
        backing: Backing,
        event: u64,
        cuts: &[Invalidation],
        replaces: &dyn Fn(&RecordedWrite) -> bool,
    ) -> Result<VersionId, &'static str> {
        let _ = replaces;
        self.host_write(region, backing, event, cuts)
    }
    /// Whether `host_write_over` of the same arguments would be accepted now, changing nothing. A caller that must record device
    /// work (an upload of the bytes into an owned allocation) before the history takes the host version asks here first, so the
    /// device is never written for a version the history would refuse. The default refuses: a history that cannot say stays out.
    fn host_write_fits(
        &self,
        region: Region,
        backing: Backing,
        event: u64,
        cuts: &[Invalidation],
        replaces: &dyn Fn(&RecordedWrite) -> bool,
    ) -> Result<(), &'static str> {
        let _ = (region, backing, event, cuts, replaces);
        Err("resource_unordered_writers")
    }
    /// Insert a refusal. Only a resolved disjoint reach or a later proven
    /// ordered overwrite can release the affected pieces.
    fn block(&mut self, cause: Blocker) -> Result<(), &'static str>;
    /// Protect the exact guarded declaration before its receipts become
    /// visible. Keep the ticket across flips and validate its result before
    /// publishing. Failed results and unrecorded parts stay protected.
    fn block_lookup(
        &mut self,
        declaration: WriteDeclaration,
        ticket: &LookupTicket,
        runs: &[Backing],
    ) -> Result<(), &'static str> {
        let _ = (declaration, ticket, runs);
        Err("resource_history_unavailable")
    }
    /// B calls this from Visibility::narrow. Compare the original occurrence,
    /// descriptor version and mapping before replacing its possible reach.
    /// A failed comparison keeps the blocker. Resolution never creates data.
    fn narrow(&mut self, previous: &UnresolvedDestination, resolved: Destination) -> Result<(), &'static str>;
    /// Apply remaps or external alias changes without minting contents.
    /// Remaining possible stores of an occurrence whose full output list was
    /// registered. None still protects every byte. An empty list has retired.
    fn destination_runs(&self, _at: super::At, _expected: Option<usize>) -> Result<Option<Vec<Backing>>, &'static str> {
        Err("resource_destination_unproven")
    }

    fn invalidate(&mut self, cuts: &[Invalidation]) -> Result<(), &'static str>;
    /// Pin a consumed version until this dependent batch completes.
    fn retain(&mut self, id: VersionId, until: Batch) -> Result<(), &'static str>;
    /// Advance only on J's observed progress. Reclaim superseded versions
    /// after all consumers, including side and sparse dependencies, finish.
    fn progress(&mut self, batch: Batch, phase: Phase) -> Result<(), &'static str>;
}

/// Axes in order: bytes, layers, x, y and z. Bytes describe backing while
/// the other axes describe native image coverage. One cannot stand for the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Clip {
    axes: [(u64, u64); 5],
    samples: u64,
}

impl Clip {
    fn intersect(self, other: Self) -> Option<Self> {
        let mut result = self;
        for (axis, (lo, hi)) in result.axes.iter_mut().zip(other.axes) {
            *axis = (axis.0.max(lo), axis.1.min(hi));
            if axis.0 >= axis.1 {
                return None;
            }
        }
        result.samples &= other.samples;
        (result.samples != 0).then_some(result)
    }

    fn subtract(mut self, inside: Self, mut push: impl FnMut(Self)) {
        for (index, (lo, hi)) in inside.axes.into_iter().enumerate() {
            let (start, end) = self.axes[index];
            if start < lo {
                let mut piece = self;
                piece.axes[index].1 = lo;
                push(piece);
                self.axes[index].0 = lo;
            }
            if hi < end {
                let mut piece = self;
                piece.axes[index].0 = hi;
                push(piece);
                self.axes[index].1 = hi;
            }
        }
        self.samples &= !inside.samples;
        if self.samples != 0 {
            push(self);
        }
    }

    fn region(self, template: Clip, mut region: Region) -> Region {
        let [(begin, end), (first, last), (x, r), (y, b), (z, back)] = self.axes;
        if let Resource::Image {
            id,
            surface,
            mut span,
        } = region.resource
        {
            span.first = first as u32;
            span.count = (last - first) as u32;
            region.resource = Resource::Image { id, surface, span };
            if self.axes[2..4] != template.axes[2..4] {
                region.rect = Some((x as u32, y as u32, r as u32, b as u32));
            }
            if self.axes[4] != template.axes[4] {
                region.z = Some((z as u32, back as u32));
            }
            if self.samples != template.samples {
                region.samples = Some(self.samples);
            }
        } else if let Resource::Buffer(ref mut buffer) | Resource::Metadata(ref mut buffer) =
            region.resource
        {
            buffer.offset += begin - region.bytes.base;
            buffer.len = end - begin;
        }
        region.bytes = GuestRange {
            base: begin,
            len: end - begin,
        };
        region
    }
}

// A split's byte edges are emitted before its middle geometry, exactly as
// Clip::subtract does. Disjoint cuts only edit the node for their byte span;
// they never walk the fragments from earlier cuts.
#[derive(Clone, Copy)]
enum ByteFragment {
    Whole(Clip),
    Split { left: Option<usize>, right: Option<usize>, middle: Clip, cut: Clip },
}

fn split_disjoint_bytes(original: Clip, changes: &[Clip]) -> Vec<Clip> {
    let mut leaves = BTreeMap::from([(original.axes[0].0, 0)]);
    let mut fragments = vec![ByteFragment::Whole(original)];
    for cut in changes {
        let (lo, hi) = cut.axes[0];
        let (&start, &index) = leaves.range(..=lo).next_back().expect("validated disjoint cut");
        let ByteFragment::Whole(mut middle) = fragments[index] else { unreachable!("only unsplit leaves are indexed") };
        let end = middle.axes[0].1;
        leaves.remove(&start);
        let mut edge = |begin, end| {
            if begin == end {
                return None;
            }
            let index = fragments.len();
            let mut part = middle;
            part.axes[0] = (begin, end);
            leaves.insert(begin, index);
            fragments.push(ByteFragment::Whole(part));
            Some(index)
        };
        let left = edge(start, lo);
        let right = edge(hi, end);
        middle.axes[0] = (lo, hi);
        fragments[index] = ByteFragment::Split { left, right, middle, cut: *cut };
    }
    let mut out = Vec::new();
    let mut todo = vec![(0, false)];
    while let Some((index, emit_middle)) = todo.pop() {
        match fragments[index] {
            ByteFragment::Whole(clip) => out.push(clip),
            ByteFragment::Split { middle, cut, .. } if emit_middle => middle.subtract(cut, |part| out.push(part)),
            ByteFragment::Split { left, right, .. } => {
                todo.push((index, true));
                if let Some(right) = right {
                    todo.push((right, false));
                }
                if let Some(left) = left {
                    todo.push((left, false));
                }
            }
        }
    }
    out
}

fn subtract_changes(original: Clip, changes: &[Clip]) -> Vec<Clip> {
    if let [cut] = changes {
        let mut out = Vec::new();
        original.subtract(*cut, |part| out.push(part));
        return out;
    }
    if changes.is_empty() {
        return vec![original];
    }
    let mut sorted = changes.to_vec();
    sorted.sort_unstable_by_key(|clip| (clip.axes, clip.samples));
    sorted.dedup();
    if sorted.windows(2).all(|pair| pair[0].axes[0].1 <= pair[1].axes[0].0) {
        if sorted.iter().any(|clip| clip.axes[1..] != original.axes[1..] || clip.samples != original.samples) {
            // Preserve the original fragment order, including the ordering
            // of samples and rectangles from distinct byte windows.
            let mut seen = BTreeSet::new();
            let ordered: Vec<_> = changes.iter().copied().filter(|cut| seen.insert((cut.axes, cut.samples))).collect();
            return split_disjoint_bytes(original, &ordered);
        }
        let mut out = Vec::new();
        let mut rest = original;
        for cut in sorted {
            let (lo, hi) = cut.axes[0];
            if rest.axes[0].0 < lo {
                let mut prefix = rest;
                prefix.axes[0].1 = lo;
                out.push(prefix);
            }
            rest.axes[0].0 = hi;
        }
        if rest.axes[0].0 < rest.axes[0].1 {
            out.push(rest);
        }
        return out;
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut remaining = vec![original];
    for cut in changes {
        if !seen.insert((cut.axes, cut.samples)) {
            continue;
        }
        out.clear();
        for rest in remaining.drain(..) {
            match rest.intersect(*cut) {
                Some(hit) => rest.subtract(hit, |part| out.push(part)),
                None => out.push(rest),
            }
        }
        std::mem::swap(&mut remaining, &mut out);
    }
    remaining
}

type PieceChanges = BTreeMap<VersionId, BTreeMap<usize, Vec<Clip>>>;

// Virtual coverage of an original version. The physical index alone could
// conceal old backing that changed over the same guest clip.
struct VersionCoverage(Vec<(u64, u64, usize)>);

impl VersionCoverage {
    fn new(pieces: &[ResourceVersion]) -> Self {
        let mut coverage: Vec<_> = pieces.iter().enumerate().map(|(ordinal, piece)| {
            let bytes = piece.region.bytes;
            (bytes.base, bytes.base + bytes.len, ordinal)
        }).collect();
        coverage.sort_unstable();
        let mut end = 0;
        for (_, high, _) in &mut coverage {
            end = end.max(*high);
            *high = end;
        }
        Self(coverage)
    }

    fn intersecting(&self, (lo, hi): (u64, u64)) -> impl Iterator<Item = usize> + '_ {
        let first = self.0.partition_point(|&(_, end, _)| end <= lo);
        self.0[first..].iter().take_while(move |&&(start, _, _)| start < hi).map(|&(_, _, ordinal)| ordinal)
    }
}

#[derive(Clone, Copy, Default)]
struct PublicationCosts {
    cuts: u64,
    candidate_pieces: u64,
    output_pairs: u64,
    fragments: u64,
    replacements: u64,
}

type TimelineKey = (u8, usize);

fn timeline_key(batch: Batch) -> TimelineKey {
    use super::super::resource::Timeline;
    match batch.timeline {
        Timeline::Queue(slot) => (0, slot),
        Timeline::GraphicsSide(slot) => (1, slot),
        Timeline::SparseBind => (2, 0),
    }
}

fn ordered_before(first: Operation, second: Operation) -> bool {
    if first.at.queue != second.at.queue || first.batch.timeline != second.batch.timeline {
        return false;
    }
    if first.at == second.at {
        return first.batch == second.batch
            && first.recording == second.recording
            && first.ordinal < second.ordinal;
    }
    first.at.seq < second.at.seq
        && first.at.submit <= second.at.submit
        && (first.batch.value < second.batch.value
            || (first.batch == second.batch && first.recording == second.recording))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Domain {
    Direct,
    Owned(u64, u64),
}

fn physical(backing: Backing) -> (Domain, u64, u64) {
    match backing.storage {
        Storage::Direct(run) => (
            Domain::Direct,
            run.backing.physical,
            run.backing.physical + run.backing.len,
        ),
        Storage::Owned { bytes, offset, lifetime } => (
            Domain::Owned(backing.allocation, lifetime),
            offset,
            offset + bytes.len,
        ),
    }
}

/// Interval starts grouped by size. Each interval lives in one tree. For a
/// size class, only starts at most that class's maximum length before the
/// requested start can intersect it.
#[derive(Default)]
struct Index<I>(BTreeMap<Domain, BTreeMap<u32, BTreeSet<(u64, u64, I)>>>);

impl<I: Copy + Ord + Default> Index<I> {
    fn insert(&mut self, backing: Backing, id: I) {
        let (domain, lo, hi) = physical(backing);
        self.0
            .entry(domain)
            .or_default()
            .entry((hi - lo).ilog2())
            .or_default()
            .insert((lo, hi, id));
    }

    fn remove(&mut self, backing: Backing, id: I) {
        let (domain, lo, hi) = physical(backing);
        let size = (hi - lo).ilog2();
        let Some(classes) = self.0.get_mut(&domain) else {
            return;
        };
        if let Some(entries) = classes.get_mut(&size) {
            entries.remove(&(lo, hi, id));
            if entries.is_empty() {
                classes.remove(&size);
            }
        }
        if classes.is_empty() {
            self.0.remove(&domain);
        }
    }

    fn visit(&self, backing: Backing, mut visit: impl FnMut(I)) {
        let (domain, lo, hi) = physical(backing);
        if let Some(classes) = self.0.get(&domain) {
            for (&size, entries) in classes {
                let width = (2u128 << size) - 1;
                let start = lo.saturating_sub(width as u64 - 1);
                for &(_, end, id) in entries.range((start, 0, I::default())..(hi, 0, I::default())) {
                    if lo < end {
                        visit(id);
                    }
                }
            }
        }
    }
}

pub(in crate::gpu::native_frame::images) fn same_plane(a: Resource, b: Resource) -> bool {
    match (a, b) {
        (
            Resource::Image {
                id: ai,
                surface: av,
                span: ar,
            },
            Resource::Image {
                id: bi,
                surface: bv,
                span: br,
            },
        ) => ai == bi && av.image == bv.image && av.aspect == bv.aspect && ar.lo == br.lo,
        (Resource::Buffer(a), Resource::Buffer(b))
        | (Resource::Metadata(a), Resource::Metadata(b)) => a.buffer == b.buffer,
        (Resource::Host, Resource::Host) => true,
        _ => false,
    }
}

/// Translate a physical intersection to the reader's virtual address. Only
/// the same image plane can use the writer's texel coordinates.
fn project(
    reader: Region,
    clip: Clip,
    run: Backing,
    writer: Region,
    mut piece: Clip,
    source: Backing,
) -> Option<Clip> {
    let (domain, lo, hi) = physical(run);
    let (other_domain, start, end) = physical(source);
    let (begin, limit) = (lo.max(start), hi.min(end));
    if domain != other_domain || begin >= limit {
        return None;
    }
    if !same_plane(reader.resource, writer.resource) {
        piece = clip;
    }
    piece.axes[0] = (
        reader.bytes.base + (begin - lo),
        reader.bytes.base + (limit - lo),
    );
    clip.intersect(piece)
}

fn same_backing(old: Backing, current: Backing) -> bool {
    old.allocation == current.allocation
        && match (old.storage, current.storage) {
            (Storage::Direct(a), Storage::Direct(b)) => {
                a.backing == b.backing && a.writer_protected == b.writer_protected
            }
            (
                Storage::Owned {
                    offset: a,
                    lifetime: l,
                    ..
                },
                Storage::Owned {
                    offset: b,
                    lifetime: r,
                    ..
                },
            ) => a == b && l == r,
            _ => false,
        }
}

fn lifetime(backing: Backing) -> u64 {
    match backing.storage {
        Storage::Direct(run) => run.backing.lifetime,
        Storage::Owned { lifetime, .. } => lifetime,
    }
}

struct ImageRecord {
    image: vk::Image,
    active: bool,
    views: BTreeMap<(vk::ImageView, u32), Surface>,
    layouts: HashMap<vk::ImageAspectFlags, Arc<ImageLayout>>,
    versions: BTreeSet<VersionId>,
}

struct Record {
    pieces: Vec<ResourceVersion>,
    retired: Option<ResourceVersion>,
    original: Region,
    original_backing: Backing,
    pending: BTreeMap<TimelineKey, u64>,
    image: Option<ImageId>,
    producer: Option<Batch>,
}

/// What `History::plan_host_write` decided: the host event is already a version, or the id it takes and the pieces it cuts.
enum HostPlan {
    Published(VersionId),
    New { id: VersionId, planned: BTreeMap<VersionId, Vec<ResourceVersion>> },
}

/// One piece of an image's own history over a range of guest memory (`History::image_pieces_over`).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ImagePiece {
    pub version: VersionId,
    pub bytes: GuestRange,
    pub op: Operation,
    pub phase: Phase,
    pub content: Content,
    /// No later writer, in queue order, covers the piece over the asked range (`History::image_holds_current` counts the piece).
    pub current: bool,
}

#[derive(Clone)]
struct BlockPiece {
    region: Region,
    clip: Clip,
    backing: Backing,
}

struct BlockRecord {
    cause: Blocker,
    pieces: Vec<BlockPiece>,
    lookup: Option<(WriteDeclaration, LookupTicket)>,
}

struct StagedWrite {
    region: Region,
    clip: Clip,
    backing: Backing,
    releases: Option<(Region, Clip, Backing)>,
}

/// A proposed history edit. The caller keeps the store locked from prepare
/// through install and retains the same verified receipts throughout.
pub(super) struct PreparedPublication {
    versions: BTreeMap<VersionId, Vec<ResourceVersion>>,
    blockers: BTreeMap<u64, Vec<BlockPiece>>,
    writes: Vec<StagedWrite>,
    outputs: Index<usize>,
    costs: PublicationCosts,
    carried: Vec<(Region, &'static str)>,
    last: u64,
}

/// The persistent portion of Ledger. Flipping the per-frame books moves
/// this field unchanged. Index entries refer only to current pieces.
#[derive(Default)]
pub(super) struct History {
    live_cpu: bool,
    /// G487 carry (`set_carry`): a publication whose old contents have no version goes ahead on the memory as it stands.
    carry: bool,
    /// The publication pieces of this history that carried their old contents (the static `PUBLICATION_PREVIOUS_CARRIED` is the process total).
    #[allow(dead_code)] // read by the tests only
    carried_pieces: u64,
    #[cfg(test)]
    last_publication_costs: PublicationCosts,
    cpu: Option<Arc<dyn CpuWriteHistory + Send + Sync>>,
    next_image: u64,
    next_version: u64,
    next_blocker: u64,
    images: HashMap<ImageId, ImageRecord>,
    handles: HashMap<vk::Image, ImageId>,
    versions: BTreeMap<VersionId, Record>,
    current: Index<(u64, usize)>,
    copy_marks: BTreeMap<u64, usize>,
    blockers: BTreeMap<u64, BlockRecord>,
    blocked: Index<u64>,
    unbounded: BTreeSet<u64>,
    unresolved: BTreeMap<(super::At, u32), u64>,
    lookups: BTreeMap<(super::At, u32), BTreeSet<u64>>,
    pending: BTreeMap<TimelineKey, BTreeMap<u64, BTreeSet<VersionId>>>,
    producing: BTreeMap<TimelineKey, BTreeMap<u64, BTreeSet<VersionId>>>,
    phases: BTreeMap<TimelineKey, (u64, u64)>,
    /// The images with a color store that published fewer bytes than its cell (`ResourceHistory::padding_unpublished`).
    /// Never cleared; an image not in it reads whole cells.
    padding_unpublished: HashSet<ImageId>,
}

static PUBLICATION_COSTS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn note_publication_costs(costs: PublicationCosts) {
    for (counter, value) in PUBLICATION_COSTS.iter().zip([
        costs.cuts, costs.candidate_pieces, costs.output_pairs, costs.fragments, costs.replacements,
    ]) {
        if value != 0 {
            counter.fetch_add(value, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

pub(in crate::gpu::native_frame) fn publication_cost_row() -> String {
    let [cuts, candidates, pairs, fragments, replacements] =
        PUBLICATION_COSTS.each_ref().map(|counter| counter.load(std::sync::atomic::Ordering::Relaxed));
    format!("alias_cuts={cuts} alias_candidate_pieces={candidates} alias_output_pairs={pairs} alias_fragments={fragments} alias_changed_versions={replacements} alias_replacement_vectors={replacements}")
}

/// G487: the publications that went ahead without a version for their old contents (`publication_previous_contents_carried`), one per
/// published piece. Shown by `previous_contents_carried_row`.
pub static PUBLICATION_PREVIOUS_CARRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The most lines `note_previous_contents_carried` prints.
const PREVIOUS_CARRIED_LINE_CAP: u64 = 16;

/// One count for a publication piece that carried its old contents, and one capped line naming the resource, its bytes and the evidence.
/// Cost: one relaxed add; a line only for the first `PREVIOUS_CARRIED_LINE_CAP` pieces.
fn note_previous_contents_carried(region: Region, why: &'static str) {
    let before = PUBLICATION_PREVIOUS_CARRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if before < PREVIOUS_CARRIED_LINE_CAP {
        let kind = if matches!(region.resource, Resource::Image { .. }) { "image" } else { "bytes" };
        crate::info!("NFRAME LIVE publication_previous_contents_carried {kind} {:#x}+{:#x} evidence={why}", region.bytes.base, region.bytes.len);
    } else if before == PREVIOUS_CARRIED_LINE_CAP {
        crate::info!("NFRAME LIVE publication_previous_contents_carried: {PREVIOUS_CARRIED_LINE_CAP} lines printed, later ones are not (cap)");
    }
}

/// The `NFRAME LIVE` status row part of the carry above (leading space, as the row's other parts have): one relaxed load per print.
#[allow(dead_code)] // the live status row (`live.rs`) appends it where it appends `dcc_carry_row`
pub fn previous_contents_carried_row() -> String {
    format!(" publication_previous_contents_carried={}", PUBLICATION_PREVIOUS_CARRIED.load(std::sync::atomic::Ordering::Relaxed))
}

/// Adds to `padded` every image with a claim whose color stores leave bytes of its declared cell unpublished (allocation
/// padding of a texel store).
fn leaves_padding(writes: &[RecordedWrite], padded: &mut HashSet<ImageId>) {
    let mut totals: Vec<(super::super::resource::Claim, ImageId, u64, u64)> = Vec::new();
    for write in writes {
        let declaration = write.declaration();
        let Resource::Image { id, .. } = declaration.reach.resource else { continue };
        if declaration.usage != Use::Color {
            continue;
        }
        let stored = write.store().region.bytes.len;
        match totals.iter_mut().find(|total| total.0 == write.claim()) {
            Some(total) => total.3 += stored,
            None => totals.push((write.claim(), id, declaration.reach.bytes.len, stored)),
        }
    }
    for (_, id, cell, stored) in totals {
        if stored < cell {
            padded.insert(id);
        }
    }
}

impl History {
    pub(super) fn use_live_cpu(&mut self) {
        if self.live_cpu {
            return;
        }
        for piece in self.versions.values().flat_map(|record| &record.pieces) {
            *self.copy_marks.entry(piece.backing.mark.copies).or_default() += 1;
        }
        self.live_cpu = true;
    }

    pub(super) fn set_cpu(&mut self, cpu: Arc<dyn CpuWriteHistory + Send + Sync>) {
        self.cpu = Some(cpu);
    }

    /// G487 carry mode of the history, as the image store's (`ImageStore::set_carry`). Off: the publication's previous-contents check
    /// refuses as before (a strict replay). Cost: one field write.
    #[allow(dead_code)] // the image store forwards its own `set_carry` here when that file next changes; the live engine is carry through `carries_old_contents`
    pub(super) fn set_carry(&mut self, on: bool) {
        self.carry = on;
    }

    /// Whether `publish` carries the old contents of a store that has no version for them (G487). True when the carry mode was set, and for
    /// every live call: the live history is the one that reads the live CPU write kernel (`use_live_cpu`, no saved cursor installed by
    /// `set_cpu`), and `BookRef::Live` is carry in every call. A saved replay (strict or run-all) installs its own cursor and keeps its
    /// own answer. Cost: two field reads per publication piece that needs old contents.
    fn carries_old_contents(&self) -> bool {
        self.carry || (self.live_cpu && self.cpu.is_none())
    }

    pub(super) fn oldest_copy_mark(&self) -> Option<u64> {
        self.copy_marks.first_key_value().map(|(&mark, _)| mark)
    }

    pub(super) fn has_image_versions(&self, image: vk::Image) -> bool {
        self.handles.get(&image).is_some_and(|id| !self.images[id].versions.is_empty())
    }

    fn check_fresh(&self, old: Backing, current: Backing) -> Result<(), &'static str> {
        if !same_backing(old, current) {
            return Err("cpu_write_mapping_changed");
        }
        let cpu = self.cpu.as_deref().map(|cpu| cpu as &dyn CpuWriteHistory)
            .or_else(|| self.live_cpu.then_some(&super::super::cpu_writes::CpuWrites as &dyn CpuWriteHistory));
        let live = self.live_cpu && self.cpu.is_none();
        if let (Some(cpu), Storage::Owned { bytes, .. }) = (cpu, old.storage) {
            if current.mark.map < old.mark.map || current.mark.copies < old.mark.copies
                || current.watch < old.watch
            {
                return Err("cpu_write_history_regressed");
            }
            let checked = super::super::cpu_writes::revalidate_cpu_clip(
                cpu, super::super::resource::WriteCursor { run: old }, bytes,
            )?.run;
            if checked.mark.map < current.mark.map || checked.watch < current.watch {
                return Err("resource_cpu_history_unproven");
            }
            if live {
                let table = super::super::copyfresh::global();
                let now = table.latest();
                if now < current.mark.copies
                    || (now != old.mark.copies && table.changed_since(&[(bytes.base, bytes.len)], old.mark.copies))
                {
                    return Err("cpu_write_clip_changed");
                }
            } else if old.mark.copies != current.mark.copies {
                return Err("resource_cpu_history_unproven");
            }
            return Ok(());
        }
        super::fresh::check_resource_cpu_cursor(old, current, cpu, live)
    }

    pub(super) fn register_view_layout(
        &mut self, image: vk::Image, related: Option<ImageId>, layout: Arc<ImageLayout>,
    ) -> Result<ImageId, &'static str> {
        if let Some(&id) = self.handles.get(&image)
            && let Some(existing) = self.images[&id].layouts.get(&layout.aspect)
        {
            if related.is_some_and(|source| source.logical != id.logical)
                || existing.format != layout.format || existing.extent != layout.extent
                || existing.plane != layout.plane || existing.layers != layout.layers
                || existing.samples != layout.samples || existing.stride != layout.stride
            {
                return Err("resource_image_layout_changed");
            }
            return Ok(id);
        }
        self.register(image, related, layout)
    }

    /// The image store calls this after creating or finding the real VkImageView.
    pub(crate) fn bind_view(&mut self, id: ImageId, surface: Surface) -> Result<(), &'static str> {
        let layout = self.layout(id, surface.aspect)?;
        if surface.view == vk::ImageView::null()
            || !surface.image_aspect.contains(surface.aspect)
            || surface.format == vk::Format::UNDEFINED
            || surface.extent.width == 0
            || surface.extent.height == 0
            || surface.extent.depth == 0
            || surface.extent.width > layout.extent.width
            || surface.extent.height > layout.extent.height
            || surface.extent.depth > layout.extent.depth
        {
            return Err("resource_invalid_view");
        }
        let image = self.images.get_mut(&id).ok_or("resource_image_unknown")?;
        if image.image != surface.image || !image.active {
            return Err("resource_image_inactive");
        }
        if let Some(old) = image.views.get(&(surface.view, surface.aspect.as_raw())) {
            if *old != surface {
                return Err("resource_view_changed");
            }
        } else {
            image.views.insert((surface.view, surface.aspect.as_raw()), surface);
        }
        Ok(())
    }

    pub(in crate::gpu::native_frame::images) fn registered_surface(
        &self, image: vk::Image, aspect: vk::ImageAspectFlags,
    ) -> Option<(ImageId, Surface)> {
        let id = *self.handles.get(&image)?;
        let held = self.images.get(&id)?;
        let layout = held.layouts.get(&aspect)?;
        held.views.values().find(|view| view.aspect == aspect && view.format == layout.format
            && view.extent == layout.extent).map(|&view| (id, view))
    }

    pub(super) fn set_active(&mut self, image: vk::Image, active: bool) {
        if let Some(id) = self.handles.get(&image) {
            self.images.get_mut(id).expect("registered image").active = active;
        }
    }

    pub(super) fn retire_image(&mut self, image: vk::Image) {
        let Some(id) = self.handles.remove(&image) else {
            return;
        };
        let registration = self.images.get_mut(&id).expect("registered image");
        registration.active = false;
        let versions = registration.versions.clone();
        for version in versions {
            self.replace_pieces(version, Vec::new());
        }
        if self
            .images
            .get(&id)
            .is_some_and(|entry| entry.versions.is_empty())
        {
            self.images.remove(&id);
        }
    }

    fn clip(&self, region: Region) -> Result<Clip, &'static str> {
        let end = checked_end(region.bytes)?;
        let mut clip = Clip {
            axes: [(0, 1); 5],
            samples: 1,
        };
        clip.axes[0] = (region.bytes.base, end);
        if let Resource::Image { id, surface, span } = region.resource {
            let record = self.images.get(&id).ok_or("resource_image_unknown")?;
            if record.views.get(&(surface.view, surface.aspect.as_raw())) != Some(&surface) {
                return Err("resource_view_changed");
            }
            let layout = self.layout(id, surface.aspect)?;
            let last = span
                .first
                .checked_add(span.count)
                .ok_or("resource_invalid_subresource")?;
            if span.base != surface.base
                || span.lo != span.hi
                || span.count == 0
                || last > layout.layers
                || span.lo as usize >= layout.layout.mips.len()
                || region.bytes.base < layout.plane.base
                || end > checked_end(layout.plane)?
            {
                return Err("resource_invalid_subresource");
            }
            let dimension = |value: u32| value.checked_shr(span.lo).unwrap_or(0).max(1);
            let full = (
                dimension(layout.extent.width),
                dimension(layout.extent.height),
                dimension(layout.extent.depth),
            );
            let (x, y, r, b) = region.rect.unwrap_or((0, 0, full.0, full.1));
            let (z, back) = region.z.unwrap_or((0, full.2));
            let mask = u64::MAX >> (64 - layout.samples);
            clip.samples = region.samples.unwrap_or(mask);
            if x >= r
                || y >= b
                || z >= back
                || r > full.0
                || b > full.1
                || back > full.2
                || clip.samples == 0
                || clip.samples & !mask != 0
            {
                return Err("resource_invalid_coverage");
            }
            clip.axes[1..].copy_from_slice(&[
                (span.first.into(), last.into()),
                (x.into(), r.into()),
                (y.into(), b.into()),
                (z.into(), back.into()),
            ]);
        } else {
            if region.rect.is_some() || region.z.is_some() || region.samples.is_some() {
                return Err("resource_invalid_coverage");
            }
            if let Resource::Buffer(buf) | Resource::Metadata(buf) = region.resource {
                if buf.buffer == vk::Buffer::null()
                    || buf.len < region.bytes.len
                    || buf.offset.checked_add(buf.len).is_none()
                {
                    return Err("resource_invalid_buffer");
                }
            }
        }
        Ok(clip)
    }

    pub(super) fn prepare_publication(
        &self, writes: &VerifiedWrites<'_>, cuts: &[Invalidation],
    ) -> Result<PreparedPublication, &'static str> {
        let mut costs = PublicationCosts::default();
        let mut changes = self.cut_changes(cuts, &mut costs)?;
        let mut released = BTreeMap::new();
        let last = self
            .next_version
            .checked_add(writes.pieces().len() as u64)
            .ok_or("resource_version_ids_exhausted")?;
        let mut staged: Vec<StagedWrite> = Vec::with_capacity(writes.pieces().len());
        let mut outputs = Index::<usize>::default();
        // The pieces that carry their old contents (G487), counted when the publication commits, never for one that refuses.
        let mut carried_notes: Vec<(Region, &'static str)> = Vec::new();
        for write in writes.pieces() {
            let store = write.store();
            let declaration = write.declaration();
            declaration.validate()?;
            let region = store.region;
            if let Resource::Image { id, surface, .. } = region.resource {
                if self.identity(surface)? != id {
                    return Err("resource_image_identity_changed");
                }
            }
            let clip = self.clip(region)?;
            let reach = self.clip(declaration.reach)?;
            if !same_binding(region, declaration.reach) || reach.intersect(clip) != Some(clip) {
                return Err("publication_outside_reach");
            }
            let backing = write.backing().clip(region.bytes)?;
            let own_pending = write
                .lookup()
                .map(|ticket| {
                    self.plan_lookup_release(
                        *declaration,
                        ticket,
                        region,
                        clip,
                        backing,
                        &mut released,
                    )
                })
                .transpose()?;
            if (matches!(region.resource, Resource::Image { .. })
                && matches!(store.overwrite, Coverage::Bytes(_)))
                || (!matches!(region.resource, Resource::Image { .. })
                    && matches!(store.overwrite, Coverage::Texels { .. }))
            {
                return Err("write_coverage_outside_reach");
            }
            let overwrite = coverage_clip(clip, store.overwrite)?;
            let declared = coverage_clip(reach, declaration.overwrite)?;
            if let Some(proved) = overwrite {
                if declared.and_then(|area| area.intersect(proved)) != Some(proved) {
                    return Err("publication_overwrite_undeclared");
                }
            }
            let overwrites = overwrite == Some(clip);
            let mut load =
                coverage_clip(reach, declaration.load)?.and_then(|area| clip.intersect(area));
            if !overwrites
                && !matches!(store.content, Content::Pending { .. } | Content::Unknown(_))
            {
                load = Some(clip);
            }
            if let Some(load) = load {
                let need = load.region(clip, region);
                let carry = self.carries_old_contents();
                let mut carried: Option<&'static str> = None;
                self.inspect_without(
                    need,
                    &[backing],
                    Access::Gpu {
                        op: declaration.op,
                        usage: declaration.usage,
                    },
                    own_pending,
                    &mut |_, evidence| match evidence {
                        Evidence::Version(version)
                            if same_plane(region.resource, version.region.resource) =>
                        {
                            Ok(())
                        }
                        // Bytes the CPU wrote are the old contents of a store of bytes, whatever binding names them
                        // (`Resource::Host` is the memory itself, `adopt_host_bytes`). An image's old contents are its own.
                        Evidence::Version(version)
                            if !matches!(region.resource, Resource::Image { .. })
                                && version.region.resource == Resource::Host
                                && matches!(version.producer, Producer::Host { .. }) =>
                        {
                            Ok(())
                        }
                        // G487: the old contents have no version of this plane (no writer, a writer that did not run, a blocker, or
                        // another plane's bytes). A LOAD pass keeps the texels the memory holds and a partial store keeps the rest of
                        // its bytes: the publication goes ahead on the memory as it stands, and the first reason is counted and named.
                        Evidence::Version(_) if carry => {
                            carried.get_or_insert("other_plane");
                            Ok(())
                        }
                        Evidence::Blocked(_) if carry => {
                            carried.get_or_insert("blocked");
                            Ok(())
                        }
                        Evidence::Missing(why) if carry => {
                            carried.get_or_insert(why);
                            Ok(())
                        }
                        _ => Err("publication_previous_contents_unproven"),
                    },
                )?;
                if let Some(why) = carried {
                    carried_notes.push((region, why));
                }
            }
            if let Some(origin) = store.origin {
                self.check_transfer_source(
                    origin,
                    backing,
                    Access::Gpu {
                        op: declaration.op,
                        usage: declaration.usage,
                    },
                    own_pending,
                )?;
            }
            let mut overlap = false;
            outputs.visit(backing, |index| {
                costs.output_pairs += 1;
                let other = &staged[index];
                overlap |= project(region, clip, backing, other.region, other.clip, other.backing).is_some();
            });
            if overlap {
                return Err("publication_overlapping_outputs");
            }
            for (id, ordinal) in self.candidate_pieces(backing) {
                costs.candidate_pieces += 1;
                let piece = &self.versions[&id].pieces[ordinal];
                let shape = self.clip(piece.region)?;
                let Some(cut) = project(piece.region, shape, piece.backing, region, clip, backing) else {
                    continue;
                };
                if store.origin == Some(id) && !same_plane(piece.region.resource, region.resource) {
                    continue;
                }
                let piece_changes = changes.entry(id).or_default().entry(ordinal).or_default();
                if !matches!(&piece.producer,
                    Producer::Gpu { write, .. } if ordered_before(write.declaration().op, declaration.op))
                {
                    // Earlier cuts can have removed this intersection already.
                    if subtract_changes(shape, piece_changes).iter().any(|part| part.intersect(cut).is_some()) {
                        return Err("resource_unordered_writers");
                    }
                    continue;
                }
                piece_changes.push(cut);
            }
            outputs.insert(backing, staged.len());
            let released = if matches!(store.content, Content::Pending { .. } | Content::Unknown(_)) {
                None
            } else {
                overwrite.map(|area| {
                    let region = area.region(clip, region);
                    Ok::<_, &'static str>((region, area, backing.clip(region.bytes)?))
                }).transpose()?
            };
            staged.push(StagedWrite { region, clip, backing, releases: released });
        }
        changes.retain(|_, pieces| {
            pieces.retain(|_, cuts| !cuts.is_empty());
            !pieces.is_empty()
        });
        let planned = self.replace_for_changes(changes, &mut costs)?;
        for (write, staged) in writes.pieces().iter().zip(&staged) {
            if let Some((region, clip, backing)) = staged.releases {
                self.plan_blocker_releases(region, clip, backing, write.declaration().op.at, &mut released);
            }
        }
        Ok(PreparedPublication {
            versions: planned, blockers: released, writes: staged, outputs, costs, carried: carried_notes, last,
        })
    }

    /// Test the ownership handoff against the proposed version and blocker
    /// vectors. Receipt IDs are local to this proposal until install.
    pub(super) fn validate_color_receipt(
        &self, plan: &PreparedPublication, writes: &VerifiedWrites<'_>,
        declaration: WriteDeclaration, runs: &[Backing],
    ) -> Result<(), &'static str> {
        let request = declaration.reach;
        let Resource::Image { id, surface, .. } = request.resource else {
            return Err("resource_image_binding_required");
        };
        if self.retained_identity(surface)? != id {
            return Err("resource_image_identity_changed");
        }
        let ordinal = declaration.op.ordinal.checked_add(1).ok_or("color_attachment_receipt_missing")?;
        let access = Access::Gpu { op: Operation { ordinal, ..declaration.op }, usage: Use::Read };
        let layout = self.layout(id, surface.aspect)?;
        let first_id = self.next_version + 1;
        let inspect = |request: Region, require_native: bool| {
            let clip = self.clip(request)?;
            self.runs(request, clip, runs, |region, clip, backing| {
                let backing = backing.ok_or("resource_missing_backing")?;
                let mut cells = vec![(clip, None)];
                let mut add = |piece: ColorProof, source: Backing, shape: Clip| {
                    let Some(hit) = project(region, clip, backing, piece.region, shape, source) else {
                        return Ok(());
                    };
                    let evidence = self.piece_freshness(piece.op, piece.content, region, clip, hit,
                        piece.region.bytes.base, source, backing, access)?
                        .map_or(ColorEvidence::Version(piece), ColorEvidence::Missing);
                    overlay_cells(&mut cells, hit, evidence, |prior, incoming| choose_color(prior, incoming, region.resource));
                    Ok::<_, &'static str>(())
                };
                let mut replaced = None;
                for (id, ordinal) in self.candidate_pieces(backing) {
                    let pieces = match plan.versions.get(&id) {
                        Some(_) if replaced == Some(id) => continue,
                        Some(pieces) => {
                            replaced = Some(id);
                            pieces.as_slice()
                        }
                        None => std::slice::from_ref(&self.versions[&id].pieces[ordinal]),
                    };
                    for piece in pieces {
                        let op = match &piece.producer {
                            Producer::Gpu { write, .. } => Some(write.declaration().op),
                            Producer::Host { .. } => None,
                        };
                        add(ColorProof { id, region: piece.region, op, origin: piece.origin, content: piece.content },
                            piece.backing, self.clip(piece.region)?)?;
                    }
                }
                let mut receipts = BTreeSet::new();
                plan.outputs.visit(backing, |index| { receipts.insert(index); });
                for index in receipts {
                    let staged = &plan.writes[index];
                    let write = &writes.pieces()[index];
                    add(ColorProof {
                        id: VersionId(first_id + index as u64),
                        region: staged.region,
                        op: Some(write.declaration().op),
                        origin: write.store().origin,
                        content: write.store().content,
                    }, staged.backing, staged.clip)?;
                }
                let mut blocked = BTreeSet::new();
                self.blocked.visit(backing, |id| { blocked.insert(id); });
                for id in blocked {
                    let record = &self.blockers[&id];
                    let pieces = plan.blockers.get(&id).unwrap_or(&record.pieces);
                    if pieces.iter().any(|piece| project(region, clip, backing, piece.region, piece.clip, piece.backing).is_some()) {
                        return Err("color_attachment_receipt_missing");
                    }
                }
                if !self.operation_after_unbounded(declaration.op.at) {
                    return Err("color_attachment_receipt_missing");
                }
                cells.sort_unstable_by_key(|(area, _)| area.axes);
                for (_, evidence) in cells {
                    let piece = match evidence {
                        Some(ColorEvidence::Version(piece)) => piece,
                        Some(ColorEvidence::Missing(why)) => return Err(why),
                        None => return Err("read_before_write"),
                    };
                    if require_native && !native_image_content(surface, piece.content) {
                        return Err("resource_image_contents_unproven");
                    }
                    let index = piece.id.0.checked_sub(first_id).and_then(|i| usize::try_from(i).ok());
                    let receipt = index.and_then(|i| writes.pieces().get(i));
                    if receipt.is_none_or(|write| *write.declaration() != declaration) {
                        return Err("color_attachment_receipt_missing");
                    }
                }
                Ok(())
            })
        };
        let texel_bytes = super::super::draw::color_pass::attachment_store_bytes;
        if let Some(occupied) = texel_bytes(layout, request)? {
            for bytes in occupied {
                inspect(Region { bytes, ..request }, false)?;
            }
            return Ok(());
        }
        let mut padded = HashSet::new();
        leaves_padding(writes.pieces(), &mut padded);
        let padded = self.padding_unpublished(id) || padded.contains(&id);
        visit_image_cells(layout, request, |cell| {
            if padded && let Some(occupied) = texel_bytes(layout, cell)? {
                for bytes in occupied {
                    inspect(Region { bytes, ..cell }, true)?;
                }
                Ok(())
            } else {
                inspect(cell, true)
            }
        })
    }

    pub(super) fn install_publication(
        &mut self, writes: VerifiedWrites<'_>, plan: PreparedPublication, ids: &mut Vec<VersionId>,
    ) {
        let PreparedPublication { versions, blockers, writes: staged, costs, carried, last, .. } = plan;
        #[cfg(test)]
        { self.last_publication_costs = costs; }
        note_publication_costs(costs);
        leaves_padding(writes.pieces(), &mut self.padding_unpublished);
        for write in writes.pieces() {
            if let Some(origin) = write.store().origin {
                self.pin(origin, write.declaration().op.batch);
            }
        }
        self.apply_cuts(versions);
        for (id, remaining) in blockers {
            self.replace_blocked(id, remaining);
        }
        let first = self.next_version + 1;
        self.next_version = last;
        for (index, (write, staged)) in writes.drain().zip(staged).enumerate() {
            let id = VersionId(first + index as u64);
            let op = write.declaration().op;
            let version = ResourceVersion {
                id,
                region: staged.region,
                backing: staged.backing,
                content: write.store().content,
                origin: write.store().origin,
                producer: Producer::Gpu {
                    phase: self.phase_of(op.batch),
                    write: Arc::new(write),
                },
            };
            #[cfg(test)]
            super::super::resource::fixtures::joined::proof::observe(|| {
                super::super::resource::fixtures::joined::proof::Event::Published(version.clone())
            });
            self.insert_version(version);
            ids.push(id);
        }
        for (region, why) in carried {
            self.carried_pieces += 1;
            note_previous_contents_carried(region, why);
        }
    }

    fn insert_version(&mut self, version: ResourceVersion) {
        let id = version.id;
        let image = match version.region.resource {
            Resource::Image { id, .. } => Some(id),
            _ => None,
        };
        let producer = match &version.producer {
            Producer::Gpu { write, .. } => Some(write.declaration().op.batch),
            Producer::Host { .. } => None,
        };
        if let Some(image) = image {
            self.images
                .get_mut(&image)
                .expect("validated version")
                .versions
                .insert(id);
        }
        self.current.insert(version.backing, (id.0, 0));
        if self.live_cpu {
            *self.copy_marks.entry(version.backing.mark.copies).or_default() += 1;
        }
        let original = version.region;
        let original_backing = version.backing;
        self.versions.insert(
            id,
            Record {
                pieces: vec![version],
                retired: None,
                original,
                original_backing,
                pending: BTreeMap::new(),
                image,
                producer,
            },
        );
        if let Some(batch) = producer {
            self.pin(id, batch);
            let key = timeline_key(batch);
            if self.phase_of(batch) != Phase::Completed {
                self.producing
                    .entry(key)
                    .or_default()
                    .entry(batch.value)
                    .or_default()
                    .insert(id);
            }
        }
    }

    fn replace_pieces(&mut self, id: VersionId, pieces: Vec<ResourceVersion>) {
        let record = self.versions.get_mut(&id).expect("validated version");
        for (piece, old) in record.pieces.iter().enumerate() {
            self.current.remove(old.backing, (id.0, piece));
            let mark = old.backing.mark.copies;
            if self.live_cpu && let Some(count) = self.copy_marks.get_mut(&mark)
            {
                *count -= 1;
                if *count == 0 {
                    self.copy_marks.remove(&mark);
                }
            }
        }
        for (index, piece) in pieces.iter().enumerate() {
            self.current.insert(piece.backing, (id.0, index));
            if self.live_cpu {
                *self.copy_marks.entry(piece.backing.mark.copies).or_default() += 1;
            }
        }
        if pieces.is_empty() && record.retired.is_none() {
            record.retired = record.pieces.pop();
        }
        record.pieces = pieces;
        self.reap(id);
    }

    fn reap(&mut self, id: VersionId) {
        let record = &self.versions[&id];
        if record.pieces.is_empty() && record.pending.is_empty() {
            if let Some(image_id) = record.image {
                let image = self
                    .images
                    .get_mut(&image_id)
                    .expect("version holds registration");
                image.versions.remove(&id);
                if image.versions.is_empty() && self.handles.get(&image.image) != Some(&image_id) {
                    self.images.remove(&image_id);
                }
            }
            self.versions.remove(&id);
        }
    }

    fn pin(&mut self, id: VersionId, batch: Batch) {
        let key = timeline_key(batch);
        if self
            .phases
            .get(&key)
            .is_some_and(|&(_, completed)| completed >= batch.value)
        {
            return;
        }
        let record = self.versions.get_mut(&id).expect("validated pin");
        let value = record.pending.entry(key).or_default();
        if *value < batch.value {
            // Keep only the greatest use on each timeline.
            let queue = self.pending.entry(key).or_default();
            if let Some(ids) = queue.get_mut(value) {
                ids.remove(&id);
                if ids.is_empty() {
                    queue.remove(value);
                }
            }
            *value = batch.value;
            queue.entry(batch.value).or_default().insert(id);
        }
    }

    fn phase_of(&self, batch: Batch) -> Phase {
        match self.phases.get(&timeline_key(batch)) {
            Some(&(_, completed)) if batch.value <= completed => Phase::Completed,
            Some(&(submitted, _)) if batch.value <= submitted => Phase::Submitted,
            _ => Phase::Recorded,
        }
    }

    /// Whether `piece` is ordered before a host write numbered `event`, so the host bytes may cut it. A host version is when it is
    /// older. A GPU version of bytes (a buffer's or the game's metadata buffer's, never an image's: an image's contents live in the image) is when its batch is
    /// complete, so no write of it is still to come, and `replaces` agrees that the memory holds what it wrote.
    fn ordered_before_host(&self, piece: &ResourceVersion, event: u64, replaces: &dyn Fn(&RecordedWrite) -> bool) -> bool {
        match &piece.producer {
            Producer::Host { event: old } => *old < event,
            Producer::Gpu { write, .. } => {
                matches!(piece.region.resource, Resource::Buffer(_) | Resource::Metadata(_) | Resource::Host)
                    && self.phase_of(write.declaration().op.batch) == Phase::Completed
                    && replaces(write)
            }
        }
    }

    /// Whether `version` was written after the command of every unbounded blocker, in that command's own queue. The blocker's
    /// command never ran, so its possible writes are as if they came first: a later writer of the same queue holds the bytes it
    /// wrote. A host version, a writer of another queue or one that cannot be placed after the command does not.
    fn after_unbounded_blockers(&self, version: &ResourceVersion) -> bool {
        let Producer::Gpu { write, .. } = &version.producer else { return false };
        self.operation_after_unbounded(write.declaration().op.at)
    }

    fn operation_after_unbounded(&self, at: super::At) -> bool {
        self.unbounded.iter().all(|id| {
            let blocked = match &self.blockers[id].cause {
                Blocker::Skipped { at, .. } => *at,
                Blocker::Possible(store) => store.at,
            };
            at.queue == blocked.queue && at.seq > blocked.seq && at.submit >= blocked.submit
        })
    }

    fn split_version(
        &self,
        piece: &ResourceVersion,
        clip: Clip,
        cut: Clip,
        output: &mut Vec<ResourceVersion>,
    ) {
        clip.subtract(cut, |outside| {
            let region = outside.region(clip, piece.region);
            let backing = piece
                .backing
                .clip(region.bytes)
                .expect("subrange of validated piece");
            output.push(ResourceVersion {
                region,
                backing,
                ..piece.clone()
            });
        });
    }

    fn cut_changes(&self, cuts: &[Invalidation], costs: &mut PublicationCosts) -> Result<PieceChanges, &'static str> {
        let mut changes = PieceChanges::new();
        let mut coverage = BTreeMap::new();
        for cut in cuts {
            costs.cuts += 1;
            let affected = self.clip(cut.affected)?;
            let old = cut.old.clip(cut.affected.bytes)?;
            if let Some(new) = cut.new {
                new.clip(cut.affected.bytes)?;
            }
            let record = self.versions.get(&cut.previous).ok_or("resource_version_changed")?;
            let index = coverage.entry(cut.previous).or_insert_with(|| VersionCoverage::new(&record.pieces));
            let mut proof = Vec::new();
            for ordinal in index.intersecting(affected.axes[0]) {
                costs.candidate_pieces += 1;
                let piece = &record.pieces[ordinal];
                if !same_plane(piece.region.resource, cut.affected.resource) {
                    continue;
                }
                let Some(inside) = self.clip(piece.region)?.intersect(affected) else { continue };
                let bytes = inside.region(affected, cut.affected).bytes;
                if piece.backing.clip(bytes)? != old.clip(bytes)? {
                    return Err("resource_invalidation_backing_changed");
                }
                proof.push(inside);
                changes.entry(cut.previous).or_default().entry(ordinal).or_default().push(inside);
            }
            if !subtract_changes(affected, &proof).is_empty() {
                return Err("resource_invalidation_outside_version");
            }
        }
        Ok(changes)
    }

    fn replace_for_changes(
        &self, changes: PieceChanges, costs: &mut PublicationCosts,
    ) -> Result<BTreeMap<VersionId, Vec<ResourceVersion>>, &'static str> {
        let mut versions = BTreeMap::new();
        for (id, changed) in changes {
            let original = &self.versions[&id].pieces;
            let mut output = Vec::with_capacity(original.len());
            let mut changed = changed.into_iter().peekable();
            for (ordinal, piece) in original.iter().enumerate() {
                if changed.peek().is_some_and(|(index, _)| *index == ordinal) {
                    let (_, clips) = changed.next().expect("pending piece change");
                    let shape = self.clip(piece.region)?;
                    for part in subtract_changes(shape, &clips) {
                        let region = part.region(shape, piece.region);
                        output.push(ResourceVersion { region, backing: piece.backing.clip(region.bytes)?, ..piece.clone() });
                        costs.fragments += 1;
                    }
                } else {
                    output.push(piece.clone());
                }
            }
            costs.replacements += 1;
            versions.insert(id, output);
        }
        Ok(versions)
    }

    fn plan_cuts(&self, cuts: &[Invalidation]) -> Result<BTreeMap<VersionId, Vec<ResourceVersion>>, &'static str> {
        let mut costs = PublicationCosts::default();
        let changes = self.cut_changes(cuts, &mut costs)?;
        self.replace_for_changes(changes, &mut costs)
    }

    fn apply_cuts(&mut self, planned: BTreeMap<VersionId, Vec<ResourceVersion>>) {
        for (id, pieces) in planned {
            self.replace_pieces(id, pieces);
        }
    }

    /// O seals the old allocation before calling. Check every last use
    /// against J's previously published progress before removing its clips.
    pub(super) fn retire_backing(
        &mut self,
        retirement: &super::super::resource::Retirement,
    ) -> Result<(), &'static str> {
        retirement.check(|batch| Ok(self.phase_of(batch)))?;
        let backing = retirement.run;
        let bytes = backing.storage.bounds()?.0;
        let region = Region {
            resource: Resource::Host,
            bytes,
            rect: None,
            z: None,
            samples: None,
        };
        let clip = self.clip(region)?;
        let belongs = |other: Backing| {
            other.allocation == backing.allocation && lifetime(other) == lifetime(backing)
        };
        // A replacement takes a piece out of the current index but a
        // previously recorded batch can still own a use of that piece.
        for &id in self.pending.values().flat_map(|timeline| timeline.values().flatten()) {
            let original = self.versions[&id].original_backing;
            if belongs(original) && original.overlaps(backing)? {
                return Err("allocation_gpu_use_pending");
            }
        }
        let mut cuts = Vec::new();
        for id in self.candidates(backing) {
            let record = &self.versions[&id];
            for piece in record.pieces.iter().filter(|p| belongs(p.backing)) {
                let shape = self.clip(piece.region)?;
                if let Some(cut) =
                    project(piece.region, shape, piece.backing, region, clip, backing)
                {
                    let affected = cut.region(shape, piece.region);
                    cuts.push(Invalidation {
                        previous: id,
                        affected,
                        old: piece.backing.clip(affected.bytes)?,
                        new: None,
                    });
                }
            }
        }
        self.invalidate(&cuts)?;
        let mut blockers = BTreeSet::new();
        self.blocked.visit(backing, |id| {
            blockers.insert(id);
        });
        for id in blockers {
            let mut remaining = Vec::new();
            for piece in &self.blockers[&id].pieces {
                if belongs(piece.backing)
                    && let Some(cut) = project(
                        piece.region,
                        piece.clip,
                        piece.backing,
                        region,
                        clip,
                        backing,
                    )
                {
                    piece.clip.subtract(cut, |keep| {
                        let region = keep.region(piece.clip, piece.region);
                        let backing = piece
                            .backing
                            .clip(region.bytes)
                            .expect("known blocker clip");
                        remaining.push(BlockPiece {
                            region,
                            clip: keep,
                            backing,
                        });
                    });
                } else {
                    remaining.push(piece.clone());
                }
            }
            self.replace_blocked(id, remaining);
        }
        Ok(())
    }

    pub(super) fn refresh_backing(
        &mut self,
        id: VersionId,
        region: Region,
        old: Backing,
        next: Backing,
    ) -> Result<(), &'static str> {
        let old = old.clip(region.bytes)?;
        let next = next.clip(region.bytes)?;
        let mut cursor = super::super::resource::WriteCursor { run: old };
        cursor.advance(next, old.watch, old.mapping())?;
        if next.mark.copies < old.mark.copies {
            return Err("cpu_write_history_regressed");
        }
        if self.live_cpu || self.cpu.is_some() {
            self.check_fresh(old, next)?;
        }
        let affected = self.clip(region)?;
        let mut planned = self.plan_cuts(&[Invalidation {
            previous: id,
            affected: region,
            old,
            new: Some(next),
        }])?;
        let pieces = planned.get_mut(&id).expect("validated refresh");
        for version in &self.versions[&id].pieces {
            if !same_plane(version.region.resource, region.resource) {
                continue;
            }
            let clip = self.clip(version.region)?;
            if let Some(inside) = clip.intersect(affected) {
                let region = inside.region(clip, version.region);
                pieces.push(ResourceVersion {
                    region,
                    backing: next.clip(region.bytes)?,
                    ..version.clone()
                });
            }
        }
        self.apply_cuts(planned);
        Ok(())
    }

    pub(super) fn visit_backed(
        &self, backing: Backing,
        visit: &mut dyn FnMut(&ResourceVersion) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        for (id, ordinal) in self.candidate_pieces(backing) {
            let piece = &self.versions[&id].pieces[ordinal];
            if piece.backing.overlaps(backing)? {
                visit(piece)?;
            }
        }
        Ok(())
    }

    /// Whether `image` holds bytes of `[lo, hi)` that nothing later has replaced: a current GPU-written piece of it over those bytes
    /// that no later writer, in queue order, covers (a later image or buffer write over the same memory supersedes it, as `publish`
    /// does). Such bytes are only in the image, so a read of them from the game's memory would miss them (`image_two_homes`). A writer
    /// the history cannot order against the piece (another queue, no edge) does not cover it. Memory the history cannot compare is
    /// not covered either. Cost: the image's own current pieces, and for each one that meets the range one index visit.
    pub(super) fn image_holds_current(&self, image: vk::Image, lo: u64, hi: u64) -> bool {
        let Some(id) = self.handles.get(&image) else { return false };
        let Some(record) = self.images.get(id) else { return false };
        record.versions.iter().filter_map(|version| self.versions.get(version)).flat_map(|record| &record.pieces).any(|piece| {
            let Resource::Image { id: owner, .. } = piece.region.resource else { return false };
            let Producer::Gpu { write, .. } = &piece.producer else { return false };
            let bytes = piece.region.bytes;
            let (start, end) = (bytes.base.max(lo), bytes.base.saturating_add(bytes.len).min(hi));
            owner == *id && start < end
                && self.uncovered_by_later(piece, write.declaration().op, GuestRange { base: start, len: end - start })
        })
    }

    /// The pieces of `image`'s own history that meet `[lo, hi)`, each cut to that range: what `image_holds_current` looks at, with
    /// the detail a trace needs (version, writer command and batch, phase, content, and whether it is still current). Read only.
    /// Cost: the image's own pieces, and one index visit for each that meets the range. Used only where a trace line is printed.
    pub(super) fn image_pieces_over(&self, image: vk::Image, lo: u64, hi: u64) -> Vec<ImagePiece> {
        let Some(id) = self.handles.get(&image) else { return Vec::new() };
        let Some(record) = self.images.get(id) else { return Vec::new() };
        let mut found = Vec::new();
        for piece in record.versions.iter().filter_map(|version| self.versions.get(version)).flat_map(|record| &record.pieces) {
            let Resource::Image { id: owner, .. } = piece.region.resource else { continue };
            let Producer::Gpu { write, .. } = &piece.producer else { continue };
            let bytes = piece.region.bytes;
            let (start, end) = (bytes.base.max(lo), bytes.base.saturating_add(bytes.len).min(hi));
            if owner != *id || start >= end {
                continue;
            }
            let op = write.declaration().op;
            let cut = GuestRange { base: start, len: end - start };
            found.push(ImagePiece {
                version: piece.id,
                bytes: cut,
                op,
                phase: self.phase_of(op.batch),
                content: piece.content,
                current: self.uncovered_by_later(piece, op, cut),
            });
        }
        found.sort_by_key(|piece| (piece.bytes.base, piece.version.0));
        found
    }

    /// Whether some byte of `piece` within `bytes` has no later writer (in queue order after `op`) over its memory.
    fn uncovered_by_later(&self, piece: &ResourceVersion, op: Operation, bytes: GuestRange) -> bool {
        let Ok(run) = piece.backing.clip(bytes) else { return true };
        let (domain, lo, hi) = physical(run);
        let mut open = vec![(lo, hi)];
        for id in self.candidates(run) {
            for other in &self.versions[&id].pieces {
                let Producer::Gpu { write, .. } = &other.producer else { continue };
                if other.id == piece.id || !ordered_before(op, write.declaration().op) {
                    continue;
                }
                match other.backing.overlaps(run) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(_) => return true,
                }
                let (other_domain, from, to) = physical(other.backing);
                if other_domain != domain {
                    continue;
                }
                open = open.into_iter().flat_map(|(x, y)| {
                    let before = (x < from.min(y)).then_some((x, from.min(y)));
                    let after = (to.max(x) < y).then_some((to.max(x), y));
                    if from >= y || to <= x { vec![(x, y)] } else { before.into_iter().chain(after).collect() }
                }).collect();
            }
        }
        !open.is_empty()
    }

    /// Everything `host_write_over` decides before it changes the history: the version id the host bytes take and the pieces they
    /// cut, or the refusal. Reads only.
    fn plan_host_write(
        &self,
        region: Region,
        backing: Backing,
        event: u64,
        cuts: &[Invalidation],
        replaces: &dyn Fn(&RecordedWrite) -> bool,
    ) -> Result<HostPlan, &'static str> {
        if region.resource != Resource::Host {
            return Err("resource_host_write_unproven");
        }
        let clip = self.clip(region)?;
        let backing = backing.clip(region.bytes)?;
        let candidates = self.candidates(backing);
        for &id in &candidates {
            if let [piece] = self.versions[&id].pieces.as_slice()
                && piece.region == region
                && piece.backing == backing
                && matches!(piece.producer, Producer::Host { event: old } if old == event)
            {
                return Ok(HostPlan::Published(id));
            }
        }
        let id = VersionId(
            self.next_version
                .checked_add(1)
                .ok_or("resource_version_ids_exhausted")?,
        );
        let mut planned = self.plan_cuts(cuts)?;
        for previous in candidates {
            let record = &self.versions[&previous];
            let pieces = planned
                .remove(&previous)
                .unwrap_or_else(|| record.pieces.clone());
            let mut remaining = Vec::new();
            for piece in pieces {
                let shape = self.clip(piece.region)?;
                if let Some(cut) =
                    project(piece.region, shape, piece.backing, region, clip, backing)
                {
                    if !self.ordered_before_host(&piece, event, replaces) {
                        return Err("resource_unordered_writers");
                    }
                    self.split_version(&piece, shape, cut, &mut remaining);
                } else {
                    remaining.push(piece);
                }
            }
            planned.insert(previous, remaining);
        }
        Ok(HostPlan::New { id, planned })
    }

    fn candidate_pieces(&self, backing: Backing) -> Vec<(VersionId, usize)> {
        let mut candidates = Vec::new();
        self.current.visit(backing, |(id, piece)| candidates.push((VersionId(id), piece)));
        candidates.sort_unstable();
        candidates
    }

    fn candidates(&self, backing: Backing) -> BTreeSet<VersionId> {
        let mut candidates = BTreeSet::new();
        self.current.visit(backing, |(id, _)| {
            candidates.insert(VersionId(id));
        });
        candidates
    }

    fn block_pieces(&self, cause: &Blocker) -> Result<Vec<BlockPiece>, &'static str> {
        let (region, runs): (Region, &[Backing]) = match cause {
            Blocker::Skipped {
                region, backing, ..
            } => {
                self.clip(*region)?;
                (*region, backing.as_slice())
            }
            Blocker::Possible(pending) => match &pending.reach {
                Destination::Exact { region, runs, .. } => (*region, runs),
                Destination::Allocation { bounds, runs, .. } => (
                    Region {
                        resource: Resource::Host,
                        bytes: *bounds,
                        rect: None,
                        z: None,
                        samples: None,
                    },
                    runs,
                ),
                Destination::Unbounded => return Ok(Vec::new()),
            },
        };
        if matches!(cause, Blocker::Skipped { backing: None, .. }) {
            return Ok(Vec::new());
        }
        let clip = self.clip(region)?;
        let mut pieces = Vec::new();
        self.runs(region, clip, runs, |region, clip, backing| {
            let backing = backing.ok_or("resource_blocker_backing_incomplete")?;
            pieces.push(BlockPiece {
                region,
                clip,
                backing,
            });
            Ok(())
        })?;
        Ok(pieces)
    }

    // Accept runs in any order. Overlapping runs are ambiguous even if they
    // have identical numeric addresses. Report all gaps in consumer coordinates.
    fn runs(
        &self,
        region: Region,
        clip: Clip,
        runs: &[Backing],
        mut each: impl FnMut(Region, Clip, Option<Backing>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let (lo, hi) = clip.axes[0];
        match runs {
            [] => return each(region, clip, None),
            [run] => {
                let (bytes, _) = run.storage.bounds()?;
                if bytes.base <= lo && checked_end(bytes)? >= hi {
                    return each(region, clip, Some(run.clip(region.bytes)?));
                }
            }
            _ => (),
        }
        if let Some(first) = runs.first()
            && runs.iter().any(|run| run.mapping() != first.mapping())
        {
            return Err("cpu_write_mapping_changed");
        }
        let mut covered = Vec::with_capacity(runs.len());
        for &run in runs {
            let (bytes, _) = run.storage.bounds()?;
            let (start, end) = (lo.max(bytes.base), hi.min(checked_end(bytes)?));
            if start < end {
                covered.push((start, end, run));
            }
        }
        covered.sort_unstable_by_key(|&(start, _, _)| start);
        let mut visit = |start, end, run: Option<Backing>| {
            let mut part = clip;
            part.axes[0] = (start, end);
            let request = part.region(clip, region);
            let backing = run.map(|run| run.clip(request.bytes)).transpose()?;
            each(request, part, backing)
        };
        let mut cursor = lo;
        // Validate the complete mapping before exposing any version.
        for &(start, end, _) in &covered {
            if cursor > start {
                return Err("resource_overlapping_backing");
            }
            cursor = end;
        }
        cursor = lo;
        for (start, end, run) in covered {
            if cursor < start {
                visit(cursor, start, None)?;
            }
            visit(start, end, Some(run))?;
            cursor = end;
        }
        if cursor < hi {
            visit(cursor, hi, None)?;
        }
        Ok(())
    }

    fn set_block_pieces(&mut self, id: u64, pieces: Vec<BlockPiece>) {
        let record = self.blockers.get_mut(&id).expect("known blocker");
        self.unbounded.remove(&id);
        for piece in &record.pieces {
            self.blocked.remove(piece.backing, id);
        }
        for piece in &pieces {
            self.blocked.insert(piece.backing, id);
        }
        record.pieces = pieces;
    }

    fn replace_blocked(&mut self, id: u64, pieces: Vec<BlockPiece>) {
        self.set_block_pieces(id, pieces);
        if self.blockers[&id].pieces.is_empty() {
            let record = self.blockers.remove(&id).expect("known blocker");
            if let Blocker::Possible(store) = record.cause {
                self.unresolved.remove(&(store.at, store.output));
            }
            if let Some((declaration, _)) = record.lookup {
                let key = (declaration.op.at, declaration.output);
                if let Some(ids) = self.lookups.get_mut(&key) {
                    ids.remove(&id);
                    if ids.is_empty() {
                        self.lookups.remove(&key);
                    }
                }
            }
        }
    }

    fn lookup_blocker(&self, declaration: WriteDeclaration, ticket: &LookupTicket) -> Option<u64> {
        self.lookups
            .get(&(declaration.op.at, declaration.output))?
            .iter()
            .copied()
            .find(|id| {
                self.blockers[id]
                    .lookup
                    .as_ref()
                    .is_some_and(|(intent, saved)| *intent == declaration && saved == ticket)
            })
    }

    /// Stage subtraction of one actual recorded piece. Validation authorizes
    /// the ticket, while these checks protect the exact output and backing.
    fn plan_lookup_release(
        &self,
        declaration: WriteDeclaration,
        ticket: &LookupTicket,
        region: Region,
        clip: Clip,
        backing: Backing,
        planned: &mut BTreeMap<u64, Vec<BlockPiece>>,
    ) -> Result<u64, &'static str> {
        let id = self
            .lookup_blocker(declaration, ticket)
            .ok_or("lookup_blocker_changed")?;
        let initial = &self.blockers[&id].pieces;
        let pieces = planned.remove(&id).unwrap_or_else(|| initial.clone());
        let mut missing = vec![clip];
        let mut remaining = Vec::with_capacity(pieces.len());
        for piece in pieces {
            if !same_plane(region.resource, piece.region.resource) {
                return Err("lookup_blocker_changed");
            }
            let Some(hit) = clip.intersect(piece.clip) else {
                remaining.push(piece);
                continue;
            };
            let bytes = hit.region(clip, region).bytes;
            self.check_fresh(piece.backing.clip(bytes)?, backing.clip(bytes)?)?;
            let mut rest = Vec::new();
            for part in missing {
                match part.intersect(hit) {
                    Some(covered) => part.subtract(covered, |outside| rest.push(outside)),
                    None => rest.push(part),
                }
            }
            missing = rest;
            piece.clip.subtract(hit, |outside| {
                let region = outside.region(piece.clip, piece.region);
                remaining.push(BlockPiece {
                    region,
                    clip: outside,
                    backing: piece
                        .backing
                        .clip(region.bytes)
                        .expect("known blocker clip"),
                });
            });
        }
        if !missing.is_empty() {
            return Err("lookup_blocker_coverage_changed");
        }
        planned.insert(id, remaining);
        Ok(id)
    }

    fn plan_blocker_releases(
        &self, region: Region, clip: Clip, backing: Backing, at: super::At,
        planned: &mut BTreeMap<u64, Vec<BlockPiece>>,
    ) {
        let mut candidates = BTreeSet::new();
        self.blocked.visit(backing, |id| {
            candidates.insert(id);
        });
        for id in candidates {
            let record = &self.blockers[&id];
            let previous = match &record.cause {
                Blocker::Skipped { at, .. } => *at,
                Blocker::Possible(store) => store.at,
            };
            if previous.queue != at.queue || previous.seq >= at.seq || previous.submit > at.submit {
                continue;
            }
            let mut pieces = Vec::new();
            let before = planned.get(&id).unwrap_or(&record.pieces);
            if before.is_empty() {
                continue;
            }
            let mut changed = false;
            for piece in before {
                // An image overwrite only initializes its texels. A raw
                // byte overwrite can release a byte blocker or replace its
                // overlap with image backing, including padding.
                let compatible = same_plane(region.resource, piece.region.resource)
                    || !matches!(region.resource, Resource::Image { .. });
                let cut = compatible
                    .then(|| {
                        project(
                            piece.region,
                            piece.clip,
                            piece.backing,
                            region,
                            clip,
                            backing,
                        )
                    })
                    .flatten()
                    .filter(|cut| {
                        let bytes = cut.region(piece.clip, piece.region).bytes;
                        let prior = piece
                            .backing
                            .clip(bytes)
                            .expect("validated blocker backing");
                        let (_, start, _) = physical(backing);
                        let (_, hit, _) = physical(prior);
                        let next = backing
                            .clip(GuestRange {
                                base: region.bytes.base + (hit - start),
                                len: bytes.len,
                            })
                            .expect("intersection with writer backing");
                        same_backing(prior, next) && prior.mark.map == next.mark.map
                    });
                if let Some(cut) = cut {
                    changed = true;
                    piece.clip.subtract(cut, |remaining| {
                        let region = remaining.region(piece.clip, piece.region);
                        pieces.push(BlockPiece {
                            region,
                            clip: remaining,
                            backing: piece
                                .backing
                                .clip(region.bytes)
                                .expect("known blocker clip"),
                        });
                    });
                } else {
                    pieces.push(piece.clone());
                }
            }
            if changed {
                planned.insert(id, pieces);
            }
        }
    }

    fn inspect_without(
        &self,
        request: Region,
        runs: &[Backing],
        access: Access,
        own_pending: Option<u64>,
        visit: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if let Resource::Image { id, surface, .. } = request.resource
            && self.retained_identity(surface)? != id
        {
            return Err("resource_image_identity_changed");
        }
        let clip = self.clip(request)?;
        if let Some(id) = self.unbounded.first() {
            // An unbounded blocker may have written any byte. Only a version written after its command in the same queue holds
            // its bytes; every other cell, and any request the walk cannot place, is blocked as it always was.
            let cause = &self.blockers[id].cause;
            let mut visited = false;
            let mut gated = |region: Region, evidence: Evidence<'_>| {
                visited = true;
                match evidence {
                    Evidence::Version(version) if self.after_unbounded_blockers(version) => visit(region, evidence),
                    _ => visit(region, Evidence::Blocked(cause)),
                }
            };
            return match self.walk(request, clip, runs, access, own_pending, &mut gated) {
                Err(_) if !visited => visit(request, Evidence::Blocked(cause)),
                done => done,
            };
        }
        self.walk(request, clip, runs, access, own_pending, visit)
    }

    fn walk(
        &self,
        request: Region,
        clip: Clip,
        runs: &[Backing],
        access: Access,
        own_pending: Option<u64>,
        visit: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.runs(request, clip, runs, |region, clip, backing| {
            let Some(backing) = backing else {
                return visit(region, Evidence::Missing("resource_missing_backing"));
            };
            // The common case has one full producer and no blockers. It
            // needs no scratch allocation or per-image search.
            let mut single = None;
            let mut multiple = false;
            self.current.visit(backing, |(id, _)| {
                multiple |= single.is_some_and(|previous| previous != id);
                single = Some(id);
            });
            let mut has_blocker = false;
            self.blocked
                .visit(backing, |id| has_blocker |= Some(id) != own_pending);
            if !multiple && !has_blocker {
                let Some(id) = single else {
                    return visit(region, Evidence::Missing("read_before_write"));
                };
                if let [piece] = self.versions[&VersionId(id)].pieces.as_slice() {
                    let shape = self.clip(piece.region)?;
                    if project(region, clip, backing, piece.region, shape, piece.backing)
                        == Some(clip)
                    {
                        let proof =
                            self.version_evidence(piece, region, clip, clip, backing, access)?;
                        return visit(region, typed_evidence(proof, region.resource, access));
                    }
                }
            }
            let mut cells = vec![(clip, None)];
            for (id, ordinal) in self.candidate_pieces(backing) {
                let piece = &self.versions[&id].pieces[ordinal];
                let shape = self.clip(piece.region)?;
                let Some(hit) = project(region, clip, backing, piece.region, shape, piece.backing) else {
                    continue;
                };
                let content = self.version_evidence(piece, region, clip, hit, backing, access)?;
                overlay(&mut cells, hit, content, region.resource);
            }
            let mut blocked = BTreeSet::new();
            self.blocked.visit(backing, |id| {
                if Some(id) != own_pending {
                    blocked.insert(id);
                }
            });
            for id in blocked {
                let record = &self.blockers[&id];
                for piece in &record.pieces {
                    if let Some(hit) = project(
                        region,
                        clip,
                        backing,
                        piece.region,
                        piece.clip,
                        piece.backing,
                    ) {
                        overlay(
                            &mut cells,
                            hit,
                            Evidence::Blocked(&record.cause),
                            region.resource,
                        );
                    }
                }
            }
            cells.sort_unstable_by_key(|(piece, _)| piece.axes);
            for (part, evidence) in cells {
                visit(
                    part.region(clip, region),
                    typed_evidence(
                        evidence.unwrap_or(Evidence::Missing("read_before_write")),
                        region.resource,
                        access,
                    ),
                )?;
            }
            Ok(())
        })?;
        Ok(())
    }

    fn version_evidence<'a>(
        &self,
        piece: &'a ResourceVersion,
        request: Region,
        clip: Clip,
        hit: Clip,
        backing: Backing,
        access: Access,
    ) -> Result<Evidence<'a>, &'static str> {
        let op = match &piece.producer {
            Producer::Gpu { write, .. } => Some(write.declaration().op),
            Producer::Host { .. } => None,
        };
        Ok(self.piece_freshness(op, piece.content, request, clip, hit, piece.region.bytes.base,
            piece.backing, backing, access)?
            .map_or(Evidence::Version(piece), Evidence::Missing))
    }

    #[allow(clippy::too_many_arguments)]
    fn piece_freshness(
        &self, producer: Option<Operation>, content: Content, request: Region, clip: Clip, hit: Clip,
        source_base: u64, source: Backing, backing: Backing, access: Access,
    ) -> Result<Option<&'static str>, &'static str> {
        let requested = hit.region(clip, request).bytes;
        let current = backing.clip(requested)?;
        let (_, phys, _) = physical(current);
        let (_, source_phys, _) = physical(source);
        let source = source.clip(GuestRange {
            base: source_base + (phys - source_phys),
            len: requested.len,
        })?;
        Ok(match (producer, access, content) {
            (_, _, Content::Unknown(why)) => Some(why),
            (_, _, Content::Pending { .. }) => Some("resource_resolve_pending"),
            (Some(writer), Access::Gpu { op, .. }, _) if writer == op || ordered_before(op, writer) =>
                Some("resource_writer_after_reader"),
            _ => self.check_fresh(source, current).err(),
        })
    }

    fn revalidate_without(
        &self,
        id: VersionId,
        region: Region,
        current: Backing,
        access: Access,
        own_pending: Option<u64>,
    ) -> Result<&ResourceVersion, &'static str> {
        let mut valid = false;
        self.inspect_without(
            region,
            &[current],
            access,
            own_pending,
            &mut |_, evidence| match evidence {
                Evidence::Version(version) if version.id == id => {
                    valid = true;
                    Ok(())
                }
                Evidence::Missing(why) => Err(why),
                Evidence::Blocked(Blocker::Skipped { why, .. }) => Err(why),
                Evidence::Blocked(Blocker::Possible(store)) => Err(store.why),
                _ => Err("resource_version_changed"),
            },
        )?;
        if !valid {
            return Err("resource_version_changed");
        }
        let clip = self.clip(region)?;
        let backing = current.clip(region.bytes)?;
        for piece in &self
            .versions
            .get(&id)
            .ok_or("resource_version_changed")?
            .pieces
        {
            let shape = self.clip(piece.region)?;
            if project(region, clip, backing, piece.region, shape, piece.backing) == Some(clip) {
                return Ok(piece);
            }
        }
        Err("resource_version_split")
    }

    fn check_transfer_source(
        &self,
        origin: VersionId,
        destination: Backing,
        access: Access,
        own_pending: Option<u64>,
    ) -> Result<(), &'static str> {
        let source = self
            .versions
            .get(&origin)
            .ok_or("publication_source_changed")?;
        if let [full] = source.pieces.as_slice()
            && full.region == source.original
        {
            self.revalidate_without(origin, full.region, full.backing, access, own_pending)?;
            return Ok(());
        }
        // For an in-place handoff the target identifies the physical
        // window. A preserved byte split can supply that exact window.
        // A crop or a different allocation needs a source clip from the
        // transfer planner, since the output alone cannot establish it.
        let original = self.clip(source.original)?;
        let (domain, lo, hi) = physical(destination);
        let mut found = None;
        for (id, ordinal) in self.candidate_pieces(destination) {
            if id != origin {
                continue;
            }
            let piece = &source.pieces[ordinal];
            let shape = self.clip(piece.region)?;
            let (kind, begin, end) = physical(piece.backing);
            if kind == domain
                && begin <= lo
                && hi <= end
                && piece.backing.allocation == destination.allocation
                && lifetime(piece.backing) == lifetime(destination)
                && shape.axes[1..] == original.axes[1..]
                && shape.samples == original.samples
            {
                let mut area = shape;
                let start = piece.region.bytes.base + (lo - begin);
                area.axes[0] = (start, start + (hi - lo));
                let region = area.region(shape, piece.region);
                if found
                    .replace((region, piece.backing.clip(region.bytes)?))
                    .is_some()
                {
                    return Err("publication_source_changed");
                }
            }
        }
        let (region, backing) = found.ok_or("publication_source_changed")?;
        self.revalidate_without(origin, region, backing, access, own_pending)?;
        Ok(())
    }
}

fn typed_evidence(evidence: Evidence<'_>, request: Resource, access: Access) -> Evidence<'_> {
    // Physical overlap alone does not turn native texels into bytes or
    // establish a map between images. H/D query the old binding in its
    // own coordinates before selecting a native view or conversion.
    match evidence {
        Evidence::Version(piece)
            if matches!(piece.region.resource, Resource::Image { .. })
                && !same_plane(piece.region.resource, request) =>
        {
            Evidence::Missing(note_typed_refusal(piece, request, access))
        }
        _ => evidence,
    }
}

/// The refusal name of `typed_evidence`, with its capped site line: the reader (when the access is a GPU one), the kind of the memory the
/// image version holds, what the reader asked for, and the version's image and bytes. Refusal path only.
#[cold]
fn note_typed_refusal(piece: &ResourceVersion, request: Resource, access: Access) -> &'static str {
    let at = match access {
        Access::Gpu { op, .. } => Some((op.at.queue, op.at.seq)),
        _ => None,
    };
    crate::mem::alias_unproven(
        "version.typed_evidence", at,
        || format!("{}+{}", piece.backing.kind(), match request {
            Resource::Buffer(_) => "buffer",
            Resource::Metadata(_) => "metadata",
            Resource::Host => "host",
            Resource::Image { .. } => "other_image_plane",
        }),
        || {
            let image = match piece.region.resource {
                Resource::Image { surface, span, .. } => format!(" image={:#x} {:?} levels {}..={} layers {}+{}",
                    surface.base, surface.format, span.lo, span.hi, span.first, span.count),
                _ => String::new(),
            };
            format!("{:#x}+{:#x}{image}", piece.region.bytes.base, piece.region.bytes.len)
        },
    )
}

fn native_image_content(surface: Surface, content: Content) -> bool {
    match content {
        Content::Native => true,
        Content::Clear(ClearValue::Color { .. }) => surface.aspect == vk::ImageAspectFlags::COLOR,
        Content::Clear(ClearValue::Depth(_)) => surface.aspect == vk::ImageAspectFlags::DEPTH,
        Content::Clear(ClearValue::Stencil(_)) => surface.aspect == vk::ImageAspectFlags::STENCIL,
        _ => false,
    }
}

fn coverage_clip(scope: Clip, coverage: Coverage) -> Result<Option<Clip>, &'static str> {
    let mut area = scope;
    match coverage {
        Coverage::None => return Ok(None),
        Coverage::Whole => (),
        Coverage::Bytes(range) => area.axes[0] = (range.base, checked_end(range)?),
        Coverage::Texels {
            rect: (x, y, r, b),
            extent,
        } => {
            if x >= r || y >= b || r > extent.0 || b > extent.1 {
                return Err("resource_invalid_coverage");
            }
            area.axes[2] = (x.into(), r.into());
            area.axes[3] = (y.into(), b.into());
        }
    }
    if scope.intersect(area) != Some(area) {
        return Err("write_coverage_outside_reach");
    }
    Ok(Some(area))
}

fn same_binding(receipt: Region, declaration: Region) -> bool {
    match (receipt.resource, declaration.resource) {
        (Resource::Image { surface: a, .. }, Resource::Image { surface: b, .. }) => {
            a == b && same_plane(receipt.resource, declaration.resource)
        }
        (Resource::Buffer(a), Resource::Buffer(b))
        | (Resource::Metadata(a), Resource::Metadata(b)) => {
            a.buffer == b.buffer
                && receipt
                    .bytes
                    .base
                    .checked_sub(declaration.bytes.base)
                    .and_then(|delta| b.offset.checked_add(delta))
                    == Some(a.offset)
        }
        _ => false,
    }
}

fn same_destination(a: &Destination, b: &Destination) -> bool {
    match (a, b) {
        (Destination::Unbounded, Destination::Unbounded) => true,
        (
            Destination::Exact {
                region: a,
                runs: ar,
                aliases: aa,
            },
            Destination::Exact {
                region: b,
                runs: br,
                aliases: ba,
            },
        ) => a == b && ar == br && aa == ba,
        (
            Destination::Allocation {
                bounds: a,
                runs: ar,
                aliases: aa,
            },
            Destination::Allocation {
                bounds: b,
                runs: br,
                aliases: ba,
            },
        ) => a == b && ar == br && aa == ba,
        _ => false,
    }
}

fn same_occurrence(a: &UnresolvedDestination, b: &UnresolvedDestination) -> bool {
    a.at == b.at
        && a.output == b.output
        && a.why == b.why
        && match (&a.descriptor, &b.descriptor) {
            (Some(a), Some(b)) => {
                a.program == b.program
                    && a.binding == b.binding
                    && a.words == b.words
                    && a.captured == b.captured
                    && a.generation == b.generation
                    && a.mark == b.mark
                    && Arc::ptr_eq(&a.source, &b.source)
            }
            (None, None) => true,
            _ => false,
        }
        && a.inputs.len() == b.inputs.len()
        && a.inputs.iter().zip(b.inputs.iter()).all(|(a, b)| {
            a.producer == b.producer && a.bytes == b.bytes && a.op == b.op && a.version == b.version
        })
        && same_destination(&a.reach, &b.reach)
}

fn overlay<'a>(
    cells: &mut Vec<(Clip, Option<Evidence<'a>>)>,
    area: Clip,
    evidence: Evidence<'a>,
    request: Resource,
) {
    overlay_cells(cells, area, evidence, |current, evidence| match (current, evidence) {
        (Some(proof @ Evidence::Blocked(_)), _) => proof,
        (_, Evidence::Blocked(_)) => evidence,
        (None, _) => evidence,
        (Some(proof @ Evidence::Version(a)), Evidence::Version(b)) if a.id == b.id => proof,
        (Some(proof @ Evidence::Version(a)), Evidence::Version(b))
            if a.origin == Some(b.id) || b.origin == Some(a.id) =>
        {
            match (
                same_plane(request, a.region.resource),
                same_plane(request, b.region.resource),
            ) {
                (true, false) => proof,
                (false, true) => evidence,
                _ => Evidence::Missing("resource_unordered_writers"),
            }
        }
        (Some(Evidence::Missing(reason)), _) | (_, Evidence::Missing(reason)) => {
            Evidence::Missing(reason)
        }
        // Two versions over one cell: the later writer in queue order is the contents. No order, no answer.
        (Some(proof @ Evidence::Version(a)), Evidence::Version(b)) => match (&a.producer, &b.producer) {
            (Producer::Gpu { write: first, .. }, Producer::Gpu { write: second, .. }) => {
                if ordered_before(first.declaration().op, second.declaration().op) {
                    evidence
                } else if ordered_before(second.declaration().op, first.declaration().op) {
                    proof
                } else {
                    Evidence::Missing("resource_unordered_writers")
                }
            }
            _ => Evidence::Missing("resource_unordered_writers"),
        },
        _ => Evidence::Missing("resource_unordered_writers"),
    });
}

#[derive(Clone, Copy)]
struct ColorProof {
    id: VersionId,
    region: Region,
    op: Option<Operation>,
    origin: Option<VersionId>,
    content: Content,
}

#[derive(Clone, Copy)]
enum ColorEvidence {
    Version(ColorProof),
    Missing(&'static str),
}

fn choose_color(prior: Option<ColorEvidence>, next: ColorEvidence, request: Resource) -> ColorEvidence {
    use ColorEvidence::{Missing, Version};
    match (prior, next) {
        (None, _) => next,
        (Some(Version(a)), Version(b)) if a.id == b.id => Version(a),
        (Some(Version(a)), Version(b)) if a.origin == Some(b.id) || b.origin == Some(a.id) => {
            match (same_plane(request, a.region.resource), same_plane(request, b.region.resource)) {
                (true, false) => Version(a),
                (false, true) => next,
                _ => Missing("resource_unordered_writers"),
            }
        }
        (Some(Missing(why)), _) | (_, Missing(why)) => Missing(why),
        (Some(Version(a)), Version(b)) => match (a.op, b.op) {
            (Some(first), Some(second)) if ordered_before(first, second) => next,
            (Some(first), Some(second)) if ordered_before(second, first) => Version(a),
            _ => Missing("resource_unordered_writers"),
        },
    }
}

fn overlay_cells<T: Copy>(
    cells: &mut Vec<(Clip, Option<T>)>, area: Clip, evidence: T,
    mut select: impl FnMut(Option<T>, T) -> T,
) {
    let original = cells.len();
    for index in 0..original {
        let (piece, current) = cells[index];
        if let Some(hit) = piece.intersect(area) {
            cells[index] = (hit, Some(select(current, evidence)));
            piece.subtract(hit, |rest| cells.push((rest, current)));
        }
    }
}

impl ResourceHistory for History {
    fn register(
        &mut self,
        image: vk::Image,
        related: Option<ImageId>,
        layout: Arc<ImageLayout>,
    ) -> Result<ImageId, &'static str> {
        checked_end(layout.plane)?;
        for &metadata in layout.metadata.iter() {
            checked_end(metadata)?;
        }
        if image == vk::Image::null()
            || layout.format == vk::Format::UNDEFINED
            || layout.aspect.as_raw().count_ones() != 1
            || layout.extent.width == 0
            || layout.extent.height == 0
            || layout.extent.depth == 0
            || layout.layers == 0
            || layout.stride == 0
            || !layout.samples.is_power_of_two()
            || layout.samples > 64
            || layout.layout.mips.is_empty()
        {
            return Err("resource_invalid_layout");
        }
        if let Some(&id) = self.handles.get(&image) {
            let entry = self.images.get_mut(&id).expect("registered image");
            if related.is_some_and(|other| other.logical != id.logical) {
                return Err("resource_image_identity_changed");
            }
            match entry.layouts.get(&layout.aspect) {
                Some(old) if !Arc::ptr_eq(old, &layout) => {
                    return Err("resource_image_layout_changed");
                }
                Some(_) => (),
                None => {
                    entry.layouts.insert(layout.aspect, layout);
                }
            }
            return Ok(id);
        }
        let incarnation = self
            .next_image
            .checked_add(1)
            .ok_or("resource_image_ids_exhausted")?;
        let logical = match related {
            Some(id) if self.images.contains_key(&id) => id.logical,
            Some(_) => return Err("resource_image_unknown"),
            None => incarnation,
        };
        let id = ImageId {
            logical,
            incarnation,
        };
        self.next_image = incarnation;
        self.images.insert(
            id,
            ImageRecord {
                image,
                active: true,
                views: BTreeMap::new(),
                layouts: HashMap::from([(layout.aspect, layout)]),
                versions: BTreeSet::new(),
            },
        );
        self.handles.insert(image, id);
        Ok(id)
    }

    fn identity(&self, surface: Surface) -> Result<ImageId, &'static str> {
        let id = *self
            .handles
            .get(&surface.image)
            .ok_or("resource_image_unknown")?;
        let image = &self.images[&id];
        if !image.active {
            return Err("resource_image_inactive");
        }
        self.retained_identity(surface)
    }

    fn retained_identity(&self, surface: Surface) -> Result<ImageId, &'static str> {
        let id = *self.handles.get(&surface.image).ok_or("resource_image_unknown")?;
        let image = &self.images[&id];
        if image.views.get(&(surface.view, surface.aspect.as_raw())) != Some(&surface) {
            return Err("resource_view_changed");
        }
        Ok(id)
    }

    fn padding_unpublished(&self, id: ImageId) -> bool {
        self.padding_unpublished.contains(&id)
    }

    fn layout(
        &self,
        id: ImageId,
        aspect: vk::ImageAspectFlags,
    ) -> Result<&ImageLayout, &'static str> {
        self.images
            .get(&id)
            .ok_or("resource_image_unknown")?
            .layouts
            .get(&aspect)
            .map(Arc::as_ref)
            .ok_or("resource_image_layout_unknown")
    }

    fn inspect(
        &self,
        request: Region,
        runs: &[Backing],
        access: Access,
        visit: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.inspect_without(request, runs, access, None, visit)
    }

    fn revalidate(
        &self,
        id: VersionId,
        region: Region,
        current: Backing,
        access: Access,
    ) -> Result<&ResourceVersion, &'static str> {
        self.revalidate_without(id, region, current, access, None)
    }

    fn publish(
        &mut self,
        writes: VerifiedWrites<'_>,
        cuts: &[Invalidation],
        ids: &mut Vec<VersionId>,
    ) -> Result<(), &'static str> {
        let plan = self.prepare_publication(&writes, cuts)?;
        self.install_publication(writes, plan, ids);
        Ok(())
    }

    fn host_write(
        &mut self,
        region: Region,
        backing: Backing,
        event: u64,
        cuts: &[Invalidation],
    ) -> Result<VersionId, &'static str> {
        // A kernel port write: its bytes are guest memory, and nothing here says a GPU version's own write went to that memory in
        // place. So no GPU version gives way to it, as before H1. Only a caller that can vouch for the write (`host_write_over`,
        // the read path's `in_place`) lets a completed one go.
        self.host_write_over(region, backing, event, cuts, &|_| false)
    }

    fn host_write_over(
        &mut self,
        region: Region,
        backing: Backing,
        event: u64,
        cuts: &[Invalidation],
        replaces: &dyn Fn(&RecordedWrite) -> bool,
    ) -> Result<VersionId, &'static str> {
        let (id, planned) = match self.plan_host_write(region, backing, event, cuts, replaces)? {
            // A failed cursor delivery can retry an already published
            // host event. Its earlier cuts have already been applied.
            HostPlan::Published(id) => return Ok(id),
            HostPlan::New { id, planned } => (id, planned),
        };
        let backing = backing.clip(region.bytes)?;
        self.apply_cuts(planned);
        self.next_version = id.0;
        self.insert_version(ResourceVersion {
            id,
            region,
            backing,
            producer: Producer::Host { event },
            content: Content::Plain,
            origin: None,
        });
        Ok(id)
    }

    fn host_write_fits(
        &self,
        region: Region,
        backing: Backing,
        event: u64,
        cuts: &[Invalidation],
        replaces: &dyn Fn(&RecordedWrite) -> bool,
    ) -> Result<(), &'static str> {
        self.plan_host_write(region, backing, event, cuts, replaces).map(|_| ())
    }

    fn block(&mut self, cause: Blocker) -> Result<(), &'static str> {
        let pieces = self.block_pieces(&cause)?;
        let id = self
            .next_blocker
            .checked_add(1)
            .ok_or("resource_blocker_ids_exhausted")?;
        if let Blocker::Possible(store) = &cause {
            if self.unresolved.contains_key(&(store.at, store.output)) {
                return Err("resource_blocker_exists");
            }
            self.unresolved.insert((store.at, store.output), id);
        }
        self.next_blocker = id;
        self.blockers.insert(
            id,
            BlockRecord {
                cause,
                pieces: Vec::new(),
                lookup: None,
            },
        );
        if pieces.is_empty() {
            self.unbounded.insert(id);
        } else {
            self.set_block_pieces(id, pieces);
        }
        Ok(())
    }

    fn block_lookup(
        &mut self,
        declaration: WriteDeclaration,
        ticket: &LookupTicket,
        runs: &[Backing],
    ) -> Result<(), &'static str> {
        declaration.validate()?;
        if ticket.consumer != declaration.op || ticket.generation == 0 || ticket.required == 0 {
            return Err("lookup_blocker_changed");
        }
        let region = declaration.reach;
        if let Resource::Image { id, surface, .. } = region.resource
            && self.identity(surface)? != id
        {
            return Err("resource_image_identity_changed");
        }
        let clip = self.clip(region)?;
        let mut pieces = Vec::new();
        self.runs(region, clip, runs, |region, clip, backing| {
            let backing = backing.ok_or("resource_blocker_backing_incomplete")?;
            pieces.push(BlockPiece {
                region,
                clip,
                backing,
            });
            Ok(())
        })?;
        if let Some(id) = self.lookup_blocker(declaration, ticket) {
            let old = &self.blockers[&id].pieces;
            return if old.len() == pieces.len()
                && old
                    .iter()
                    .zip(&pieces)
                    .all(|(a, b)| a.region == b.region && a.backing == b.backing)
            {
                Ok(())
            } else {
                Err("lookup_blocker_changed")
            };
        }
        let id = self
            .next_blocker
            .checked_add(1)
            .ok_or("resource_blocker_ids_exhausted")?;
        self.next_blocker = id;
        self.blockers.insert(
            id,
            BlockRecord {
                cause: Blocker::Skipped {
                    at: declaration.op.at,
                    region,
                    backing: if let [part] = pieces.as_slice() {
                        Some(part.backing)
                    } else {
                        None
                    },
                    why: "lookup_pending",
                },
                pieces: Vec::new(),
                lookup: Some((declaration, ticket.clone())),
            },
        );
        self.lookups
            .entry((declaration.op.at, declaration.output))
            .or_default()
            .insert(id);
        self.set_block_pieces(id, pieces);
        Ok(())
    }

    fn narrow(
        &mut self,
        previous: &UnresolvedDestination,
        resolved: Destination,
    ) -> Result<(), &'static str> {
        let id = *self
            .unresolved
            .get(&(previous.at, previous.output))
            .ok_or("resource_blocker_changed")?;
        let record = &self.blockers[&id];
        let Blocker::Possible(saved) = &record.cause else {
            return Err("resource_blocker_changed");
        };
        if !same_occurrence(saved, previous) {
            return Err("resource_blocker_changed");
        }
        let cause = Blocker::Possible(UnresolvedDestination {
            reach: resolved,
            ..saved.clone()
        });
        let pieces = self.block_pieces(&cause)?;
        if pieces.is_empty() {
            return Err("resource_destination_unbounded");
        }
        for next in &pieces {
            let map = next.backing.mark.map;
            if saved
                .descriptor
                .as_ref()
                .is_some_and(|descriptor| descriptor.mark.map != map)
                || (!record.pieces.is_empty()
                    && !record.pieces.iter().any(|old| {
                        old.backing.clip(next.region.bytes).is_ok_and(|prior| {
                            same_backing(prior, next.backing) && prior.mark.map == map
                        }) && (!matches!(old.region.resource, Resource::Image { .. })
                            || (same_plane(old.region.resource, next.region.resource)
                                && old.clip.intersect(next.clip) == Some(next.clip)))
                    }))
            {
                return Err("resource_blocker_mapping_changed");
            }
        }
        self.set_block_pieces(id, pieces);
        self.blockers.get_mut(&id).expect("matched blocker").cause = cause;
        Ok(())
    }

    fn destination_runs(&self, at: super::At, expected: Option<usize>) -> Result<Option<Vec<Backing>>, &'static str> {
        let records = self.unresolved.range((at, 0)..=(at, u32::MAX));
        if expected.is_some_and(|count| count == 0 || records.clone().count() != count) {
            return Err("resource_destination_unproven");
        }
        let mut runs = Vec::new();
        for (_, id) in records {
            if self.unbounded.contains(id) {
                return Ok(None);
            }
            runs.extend(self.blockers[id].pieces.iter().map(|piece| piece.backing));
        }
        Ok(Some(runs))
    }

    fn invalidate(&mut self, cuts: &[Invalidation]) -> Result<(), &'static str> {
        let planned = self.plan_cuts(cuts)?;
        self.apply_cuts(planned);
        Ok(())
    }

    fn retain(&mut self, id: VersionId, until: Batch) -> Result<(), &'static str> {
        if until.value == 0 || self.phase_of(until) == Phase::Completed {
            return Err("resource_invalid_batch");
        }
        if !self
            .versions
            .get(&id)
            .is_some_and(|record| !record.pieces.is_empty())
        {
            return Err("resource_version_changed");
        }
        self.pin(id, until);
        Ok(())
    }

    fn progress(&mut self, batch: Batch, phase: Phase) -> Result<(), &'static str> {
        if batch.value == 0 {
            return Err("resource_invalid_batch");
        }
        let key = timeline_key(batch);
        let (submitted, completed) = self.phases.entry(key).or_default();
        let advance_producers = match phase {
            Phase::Recorded => return Ok(()),
            Phase::Submitted if *submitted >= batch.value => return Ok(()),
            Phase::Submitted => *submitted,
            Phase::Completed if *completed >= batch.value => return Ok(()),
            Phase::Completed => *completed,
        };
        *submitted = (*submitted).max(batch.value);
        if phase == Phase::Completed {
            *completed = batch.value;
        }
        if let Some(producing) = self.producing.get_mut(&key) {
            for (_, ids) in producing.range((
                std::ops::Bound::Excluded(advance_producers),
                std::ops::Bound::Included(batch.value),
            )) {
                for id in ids {
                    if let Some(record) = self.versions.get_mut(id) {
                        debug_assert_eq!(record.producer.map(timeline_key), Some(key));
                        for piece in record.pieces.iter_mut().chain(record.retired.iter_mut()) {
                            if let Producer::Gpu { phase: state, .. } = &mut piece.producer {
                                *state = phase;
                            }
                        }
                    }
                }
            }
            if phase == Phase::Completed {
                while producing
                    .first_key_value()
                    .is_some_and(|(&value, _)| value <= batch.value)
                {
                    producing.pop_first();
                }
            }
        }
        if phase == Phase::Completed
            && let Some(pending) = self.pending.get_mut(&key)
        {
            let mut done = Vec::new();
            while pending
                .first_key_value()
                .is_some_and(|(&value, _)| value <= batch.value)
            {
                let (_, ids) = pending.pop_first().expect("nonempty pending queue");
                done.extend(ids);
            }
            for id in done {
                self.versions
                    .get_mut(&id)
                    .expect("retained version")
                    .pending
                    .remove(&key);
                self.reap(id);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl History {
    pub(super) fn fixture_upload(&mut self, region: Region, backing: Backing) -> VersionId {
        // Model a completed native upload at the ledger boundary. Only the
        // recording owner can construct the real GPU receipt.
        self.clip(region).unwrap();
        let backing = backing.clip(region.bytes).unwrap();
        self.next_version += 1;
        let id = VersionId(self.next_version);
        self.insert_version(ResourceVersion {
            id,
            region,
            backing,
            producer: Producer::Host { event: id.0 },
            content: Content::Native,
            origin: None,
        });
        id
    }

    pub(super) fn fixture_lookup_release(
        &mut self,
        declaration: WriteDeclaration,
        ticket: &LookupTicket,
        result: &super::super::resource::LookupResult,
        region: Region,
        backing: Backing,
    ) -> Result<(), &'static str> {
        use super::super::resource::BindingProof;
        BindingProof::Dynamic(ticket.clone())
            .permit(Some(result))?
            .check(declaration.op)?;
        let mut planned = BTreeMap::new();
        self.plan_lookup_release(
            declaration,
            ticket,
            region,
            self.clip(region)?,
            backing,
            &mut planned,
        )?;
        for (id, remaining) in planned {
            self.replace_blocked(id, remaining);
        }
        Ok(())
    }
}

#[cfg(test)]
impl History {
    /// A completed GPU write of `image` (queue 0) over 16 KiB of guest memory from `base`: registers the image and publishes one
    /// color version, as another image of the frame that stored there would hold.
    pub(super) fn fixture_image_write(&mut self, image: vk::Image, base: u64) {
        use super::super::{compute::At, detile::SurfaceDesc, resource::{Store, Timeline}};
        use ash::vk::Handle;
        let native = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap();
        let plane = GuestRange { base, len: native.size(1) };
        let layout = Arc::new(ImageLayout {
            format: vk::Format::R8G8B8A8_UNORM, aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D { width: 64, height: 64, depth: 1 }, layers: 1, samples: 1,
            stride: native.slice_size, plane, layout: Arc::new(native), metadata: Arc::from(Vec::new()),
        });
        let surface = Surface {
            base, image, view: vk::ImageView::from_raw(image.as_raw()), format: layout.format, extent: layout.extent,
            aspect: layout.aspect, image_aspect: layout.aspect,
        };
        let id = ResourceHistory::register(self, image, None, layout).unwrap();
        self.bind_view(id, surface).unwrap();
        let region = Region {
            resource: Resource::Image { id, surface, span: Span { base, lo: 0, hi: 0, first: 0, count: 1 } },
            bytes: plane, rect: None, z: None, samples: None,
        };
        let op = Operation {
            at: At { queue: 0, submit: 1, packet: 4, seq: 1 },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0,
        };
        let backing = Backing {
            allocation: 1, storage: Storage::Owned { bytes: plane, offset: 0, lifetime: 1 },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 }, watch: 0,
        };
        let declaration = WriteDeclaration { op, output: 0, usage: Use::Color, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
        let mut writes = vec![RecordedWrite::fixture(declaration, backing,
            Store { region, overwrite: Coverage::Whole, content: Content::Native, origin: None })];
        ResourceHistory::publish(self, VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[], &mut Vec::new()).unwrap();
    }
}

#[cfg(test)]
mod n17fix_padding_tests {
    use super::*;

    #[test]
    fn n17fix_padding_flag_is_per_image() {
        let a = ImageId { logical: 1, incarnation: 1 };
        let b = ImageId { logical: 2, incarnation: 1 };
        let mut history = History::default();
        assert!(!ResourceHistory::padding_unpublished(&history, a));
        assert!(!ResourceHistory::padding_unpublished(&history, b));
        // A store with no writes leaves no padding for any image.
        leaves_padding(&[], &mut history.padding_unpublished);
        assert!(history.padding_unpublished.is_empty());
        // One image's padded store marks that image only: the other keeps the whole-cell read.
        history.padding_unpublished.insert(a);
        assert!(ResourceHistory::padding_unpublished(&history, a));
        assert!(!ResourceHistory::padding_unpublished(&history, b));
    }
}

#[cfg(test)]
mod n18u5_order_tests {
    use super::*;
    use super::super::super::{
        compute::At,
        detile::SurfaceDesc,
        resource::{Store, Timeline},
    };
    use ash::vk::Handle;

    fn fixture() -> (History, Region, Region) {
        fixture_samples(1)
    }

    fn fixture_samples(samples: u32) -> (History, Region, Region) {
        let native = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap();
        let plane = GuestRange { base: 0x40_0000, len: native.size(1) };
        let layout = Arc::new(ImageLayout {
            format: vk::Format::R8G8B8A8_UNORM, aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D { width: 64, height: 64, depth: 1 }, layers: 1, samples,
            stride: native.slice_size, plane, layout: Arc::new(native), metadata: Arc::from(Vec::new()),
        });
        let surface = Surface {
            base: plane.base, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1),
            format: layout.format, extent: layout.extent, aspect: layout.aspect, image_aspect: layout.aspect,
        };
        let mut history = History::default();
        let id = ResourceHistory::register(&mut history, surface.image, None, layout).unwrap();
        history.bind_view(id, surface).unwrap();
        let image = Region {
            resource: Resource::Image { id, surface, span: Span { base: plane.base, lo: 0, hi: 0, first: 0, count: 1 } },
            bytes: plane, rect: None, z: None, samples: None,
        };
        let buffer = Region {
            resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(7), offset: 0, len: plane.len }),
            bytes: plane, rect: None, z: None, samples: None,
        };
        (history, image, buffer)
    }

    fn op(queue: u32, seq: u64) -> Operation {
        Operation {
            at: At { queue, submit: 1, packet: seq * 4, seq },
            batch: Batch { timeline: Timeline::Queue(queue as usize), value: 1 },
            recording: 1, ordinal: 0,
        }
    }

    fn backing(bytes: GuestRange) -> Backing {
        Backing {
            allocation: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 }, watch: 0,
        }
    }

    fn write(op: Operation, region: Region, usage: Use) -> RecordedWrite {
        let content = if matches!(region.resource, Resource::Image { .. }) { Content::Native } else { Content::Plain };
        let declaration = WriteDeclaration { op, output: 0, usage, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
        RecordedWrite::fixture(declaration, backing(region.bytes),
            Store { region, overwrite: Coverage::Whole, content, origin: None })
    }

    fn publish(history: &mut History, op: Operation, region: Region, usage: Use) -> Result<VersionId, &'static str> {
        let mut writes = vec![write(op, region, usage)];
        let mut ids = Vec::new();
        history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!())?, &[], &mut ids)?;
        ids.pop().ok_or("resource_version_changed")
    }

    fn byte_clip(history: &History, region: Region, offset: u64, len: u64) -> Region {
        let shape = history.clip(region).unwrap();
        let mut clipped = shape;
        clipped.axes[0] = (region.bytes.base + offset, region.bytes.base + offset + len);
        clipped.region(shape, region)
    }

    #[test]
    fn n23sp1_disjoint_writes_keep_receipt_order_and_replace_once() {
        for count in [32, 64] {
            let (mut history, _, buffer) = fixture();
            let source = publish(&mut history, op(0, 1), buffer, Use::Write).unwrap();
            let mut writes = Vec::new();
            let whole = backing(buffer.bytes);
            let mut output_regions = Vec::new();
            // Reverse physical order. The receipt IDs must follow the commands' output list.
            for (ordinal, offset) in (0..count).rev().enumerate() {
                let region = byte_clip(&history, buffer, 8 * offset, 4);
                let declaration = WriteDeclaration {
                    op: op(0, 2), output: ordinal as u32, usage: Use::Write, reach: region,
                    load: Coverage::None, overwrite: Coverage::Whole,
                };
                writes.push(RecordedWrite::fixture(declaration, whole.clip(region.bytes).unwrap(),
                    Store { region, overwrite: Coverage::Whole, content: Content::Plain, origin: None }));
                output_regions.push(region);
            }
            let mut ids = vec![source];
            history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[], &mut ids).unwrap();
            assert!(writes.is_empty());
            for (ordinal, (id, region)) in ids[1..].iter().zip(output_regions).enumerate() {
                assert_eq!(*id, VersionId(source.0 + 1 + ordinal as u64));
                assert_eq!(history.versions[id].pieces[0].region, region);
            }
            let costs = history.last_publication_costs;
            assert_eq!((costs.output_pairs, costs.replacements, costs.candidate_pieces), (0, 1, count));
            assert_eq!(history.versions[&source].pieces.first().unwrap().region.bytes.base, buffer.bytes.base + 4);
            assert_eq!(history.versions[&source].pieces.len(), count as usize);
        }
    }

    #[test]
    fn n23sp1_disjoint_geometry_preserves_fragment_order() {
        let original = Clip { axes: [(0, 24), (0, 3), (0, 8), (0, 8), (0, 2)], samples: 0b1111 };
        let mut first = original;
        first.axes[0] = (14, 21);
        first.axes[1] = (1, 2);
        first.samples = 0b1100;
        let mut second = original;
        second.axes[0] = (3, 12);
        second.axes[2] = (1, 7);
        second.axes[4] = (1, 2);
        for cuts in [[first, second], [second, first]] {
            let mut expected = vec![original];
            for cut in cuts {
                let mut next = Vec::new();
                for part in expected {
                    if let Some(hit) = part.intersect(cut) {
                        part.subtract(hit, |part| next.push(part));
                    } else {
                        next.push(part);
                    }
                }
                expected = next;
            }
            assert_eq!(subtract_changes(original, &cuts), expected);
        }
    }

    #[test]
    fn n23sp1_reversed_duplicate_cuts_and_late_invalid_cut() {
        let (mut history, _, buffer) = fixture();
        let source = publish(&mut history, op(0, 1), buffer, Use::Write).unwrap();
        let make_cut = |offset| {
            let affected = byte_clip(&history, buffer, offset, 4);
            let old = backing(buffer.bytes).clip(affected.bytes).unwrap();
            Invalidation { previous: source, affected, old, new: Some(old) }
        };
        let (a, b) = (make_cut(4), make_cut(12));
        let before = history.next_version;
        let pieces = |plan: BTreeMap<VersionId, Vec<ResourceVersion>>| {
            plan[&source].iter().map(|piece| (piece.region, piece.backing)).collect::<Vec<_>>()
        };
        let sorted = pieces(history.plan_cuts(&[a, b]).unwrap());
        assert_eq!(sorted, pieces(history.plan_cuts(&[b, a, a]).unwrap()));
        assert_eq!(sorted.iter().map(|(region, _)| region.bytes.base - buffer.bytes.base).collect::<Vec<_>>(), [0, 8, 16]);
        let changed = Invalidation { old: Backing { watch: 1, ..a.old }, ..a };
        let mut ids = vec![VersionId(99)];
        let mut writes = vec![write(op(0, 2), buffer, Use::Write)];
        assert_eq!(
            history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[b, a, changed], &mut ids),
            Err("resource_invalidation_backing_changed"),
        );
        assert_eq!(ids, [VersionId(99)]);
        assert_eq!(history.next_version, before);
        assert_eq!(history.versions[&source].pieces[0].region, buffer);
        assert_eq!(writes.len(), 1);
    }

    #[test]
    fn n23sp1_disjoint_samples_load_the_prepublication_version() {
        let (mut history, image, _) = fixture_samples(2);
        let previous = publish(&mut history, op(0, 1), image, Use::Color).unwrap();
        history.set_carry(true);
        let mut writes: Vec<_> = [2, 1].into_iter().enumerate().map(|(n, mask)| {
            let region = Region { samples: Some(mask), rect: Some((0, 0, 8, 8)), ..image };
            let declaration = WriteDeclaration {
                op: op(0, 2), output: n as u32, usage: Use::Color, reach: region,
                load: Coverage::Whole, overwrite: Coverage::None,
            };
            RecordedWrite::fixture(declaration, backing(region.bytes),
                Store { region, overwrite: Coverage::None, content: Content::Native, origin: None })
        }).collect();
        let mut ids = Vec::new();
        history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[], &mut ids).unwrap();
        assert_eq!(history.carried_pieces, 0);
        assert_eq!(ids, [VersionId(previous.0 + 1), VersionId(previous.0 + 2)]);
        assert_eq!(history.versions[&ids[0]].pieces[0].region.samples, Some(2));
        assert_eq!(history.versions[&ids[1]].pieces[0].region.samples, Some(1));
        assert!(history.versions[&previous].pieces.iter().all(|piece| {
            let rect = piece.region.rect.unwrap();
            rect.0 >= 8 || rect.1 >= 8
        }));
    }

    #[test]
    fn n23sp1_cross_plane_transfer_keeps_and_pins_its_origin() {
        let (mut history, image, buffer) = fixture();
        let origin = publish(&mut history, op(0, 1), buffer, Use::Write).unwrap();
        let mut transfer = op(0, 2);
        transfer.batch.value = 2;
        let declaration = WriteDeclaration {
            op: transfer, output: 0, usage: Use::TransferDst, reach: image,
            load: Coverage::None, overwrite: Coverage::Whole,
        };
        let mut writes = vec![RecordedWrite::fixture(declaration, backing(image.bytes),
            Store { region: image, overwrite: Coverage::Whole, content: Content::Native, origin: Some(origin) })];
        let mut ids = Vec::new();
        history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[], &mut ids).unwrap();
        assert_eq!(history.versions[&ids[0]].pieces[0].origin, Some(origin));
        assert_eq!(history.versions[&origin].pieces[0].region, buffer);
        assert_eq!(history.versions[&origin].pending[&timeline_key(transfer.batch)], transfer.batch.value);
    }

    /// The versions a reader after `after` finds over the reach, with whether each is an image's.
    fn newest(history: &History, region: Region, after: Operation) -> Vec<(VersionId, bool)> {
        let access = Access::Gpu { op: after, usage: Use::Read };
        let mut found = Vec::new();
        history.inspect_without(region, &[backing(region.bytes)], access, None, &mut |_, evidence| {
            match evidence {
                Evidence::Version(version) => found.push((version.id, matches!(version.region.resource, Resource::Image { .. }))),
                Evidence::Missing(why) => panic!("no version: {why}"),
                Evidence::Blocked(_) => panic!("blocked"),
            }
            Ok(())
        }).unwrap();
        found
    }

    /// A buffer read over an image's version keeps its refusal name (the site line is only a note); the same plane still reads the version.
    #[test]
    fn alias_site_typed_evidence_keeps_its_refusal_for_a_buffer_over_an_image() {
        let (mut history, image, buffer) = fixture();
        let first = publish(&mut history, op(0, 1), image, Use::Color).unwrap();
        let access = Access::Gpu { op: op(0, 9), usage: Use::Read };
        let mut seen = Vec::new();
        history.inspect_without(buffer, &[backing(buffer.bytes)], access, None, &mut |_, evidence| {
            seen.push(match evidence {
                Evidence::Missing(why) => why.to_string(),
                Evidence::Version(version) => format!("version {}", version.id.0),
                Evidence::Blocked(_) => "blocked".to_string(),
            });
            Ok(())
        }).unwrap();
        assert_eq!(seen, ["resource_alias_unproven"]);
        assert_eq!(newest(&history, image, op(0, 9)), [(first, true)]);
    }

    /// `Backing::overlaps` of Direct and Owned runs: different allocations share no byte (either order); one allocation id on both kinds
    /// is a contradiction and stays refused; Direct against Direct and Owned against Owned are as before.
    #[test]
    fn alias_site_direct_against_owned_is_disjoint_unless_one_allocation_holds_both() {
        use crate::mem::{BackingRun, DirectBacking};
        let owned = |allocation, lifetime, base| Backing {
            allocation, storage: Storage::Owned { bytes: GuestRange { base, len: 0x1000 }, offset: 0, lifetime },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 }, watch: 0,
        };
        let direct = |allocation, physical| Backing {
            allocation,
            storage: Storage::Direct(BackingRun {
                guest: 0x1000, writer_protected: true,
                backing: DirectBacking { physical, len: 0x1000, lifetime: allocation, exposure: 0 },
            }),
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 }, watch: 0,
        };
        let (o, d) = (owned(5, 5, 0x1000), direct(9, 0));
        assert_eq!(o.overlaps(d), Ok(false));
        assert_eq!(d.overlaps(o), Ok(false));
        // The same guest and storage offsets do not make a Direct and an Owned run of two allocations one memory.
        assert_eq!(owned(5, 5, 0x1000).overlaps(direct(9, 0)), Ok(false));
        assert_eq!(o.overlaps(direct(5, 0)), Err("resource_alias_unproven"));
        assert_eq!(direct(5, 0).overlaps(o), Err("resource_alias_unproven"));
        // Unchanged kinds.
        assert_eq!(d.overlaps(direct(9, 0x800)), Ok(true));
        assert_eq!(d.overlaps(direct(9, 0x1000)), Ok(false));
        assert_eq!(o.overlaps(owned(5, 5, 0x1800)), Ok(true));
        assert_eq!(o.overlaps(owned(5, 6, 0x1000)), Ok(false));
        assert_eq!(o.overlaps(owned(6, 5, 0x1000)), Ok(false));
    }

    /// An image write after a buffer write over the same memory, and a buffer write after an image write, in one queue's order:
    /// the later writer supersedes the earlier over the shared bytes. Writers on two queues with no edge between them, and a writer
    /// that is older than the one already published, still refuse. A same-plane write after a same-plane write is as before.
    #[test]
    fn n18u5_the_later_writer_in_queue_order_supersedes_an_image_and_buffer_over_one_memory() {
        let (mut history, image, buffer) = fixture();
        let reader = op(0, 9);
        let first = publish(&mut history, op(0, 1), buffer, Use::Write).unwrap();
        assert_eq!(newest(&history, buffer, reader), [(first, false)]);
        // The image write is later in the same queue: it supersedes the buffer write over every shared byte.
        let second = publish(&mut history, op(0, 2), image, Use::Color).unwrap();
        assert_eq!(newest(&history, image, reader), [(second, true)]);
        // And the other way: a buffer write later than the image write supersedes it.
        let third = publish(&mut history, op(0, 3), buffer, Use::Write).unwrap();
        assert_eq!(newest(&history, buffer, reader), [(third, false)]);
        // Control: the same plane in order is unchanged.
        let fourth = publish(&mut history, op(0, 4), buffer, Use::Write).unwrap();
        assert_eq!(newest(&history, buffer, reader), [(fourth, false)]);
        // Unordered: another queue's write over the same memory has no edge to the published one.
        assert_eq!(publish(&mut history, op(1, 5), image, Use::Color), Err("resource_unordered_writers"));
        // Older than the published writer: refused, nothing changes.
        assert_eq!(publish(&mut history, op(0, 0), image, Use::Color), Err("resource_unordered_writers"));
        assert_eq!(newest(&history, buffer, reader), [(fourth, false)]);
    }

    /// Another image holds the bytes of a range only while nothing later covers them. A later write in queue order over them (a buffer
    /// write) supersedes the image's version; a writer on another queue covers nothing (it is refused when published). Must change
    /// nothing: no write, another image, and memory outside the image's write answer no.
    #[test]
    fn n19int_two_homes_another_image_holds_bytes_until_a_later_writer_covers_them() {
        let (mut history, image, buffer) = fixture();
        let handle = vk::Image::from_raw(1);
        let plane = image.bytes;
        let (lo, hi) = (plane.base, plane.base + plane.len);
        let holds = |history: &History, lo, hi| history.image_holds_current(handle, lo, hi);
        assert!(!holds(&history, lo, hi), "nothing was written");
        publish(&mut history, op(0, 1), image, Use::Color).unwrap();
        assert!(holds(&history, lo, hi));
        assert!(holds(&history, lo + 64, lo + 128));
        assert!(!holds(&history, hi, hi + 0x1000), "memory outside the image's write");
        assert!(!holds(&history, lo.saturating_sub(0x1000), lo), "memory outside, below");
        assert!(!history.image_holds_current(vk::Image::from_raw(9), lo, hi), "another image wrote nothing");
        // A writer on another queue has no order against it and covers nothing (it is refused when published).
        assert_eq!(publish(&mut history, op(1, 2), buffer, Use::Write), Err("resource_unordered_writers"));
        assert!(holds(&history, lo, hi));
        // A later buffer write over every byte: the image holds none of them.
        publish(&mut history, op(0, 3), buffer, Use::Write).unwrap();
        assert!(!holds(&history, lo, hi));
        // The image writes again after it: it holds the bytes again.
        publish(&mut history, op(0, 5), image, Use::Color).unwrap();
        assert!(holds(&history, lo, hi));
    }

    /// A copy out of an image keeps the image's version current (the origin link), yet the later copy holds the bytes it covers: only
    /// the bytes no later writer covers are still the image's alone.
    #[test]
    fn n19int_two_homes_a_later_copy_of_the_image_covers_what_it_wrote() {
        let (mut history, image, buffer) = fixture();
        let handle = vk::Image::from_raw(1);
        let plane = image.bytes;
        let (lo, hi) = (plane.base, plane.base + plane.len);
        let half = plane.len / 2;
        let source = publish(&mut history, op(0, 1), image, Use::Color).unwrap();
        assert!(history.image_holds_current(handle, lo, hi));
        let copy_of = |history: &mut History, seq: u64, bytes: GuestRange| {
            let region = Region { bytes, ..buffer };
            let mut copy = vec![RecordedWrite::fixture(
                WriteDeclaration { op: op(0, seq), output: 0, usage: Use::TransferDst, reach: region, load: Coverage::None, overwrite: Coverage::Whole },
                // (The same allocation as the image: the copy's bytes sit at their own offset in it.)
                Backing { storage: Storage::Owned { bytes, offset: bytes.base - lo, lifetime: 1 }, ..backing(bytes) },
                Store { region, overwrite: Coverage::Whole, content: Content::Plain, origin: Some(source) },
            )];
            let published = history.publish(VerifiedWrites::check(&mut copy, |_| unreachable!()).unwrap(), &[], &mut Vec::new());
            published
        };
        // A copy of the lower half: the image's version stays current, the lower half is no longer the image's alone.
        copy_of(&mut history, 2, GuestRange { base: lo, len: half }).unwrap();
        assert!(history.has_image_versions(handle));
        assert!(!history.image_holds_current(handle, lo, lo + half));
        assert!(history.image_holds_current(handle, lo, hi));
        assert!(history.image_holds_current(handle, lo + half, hi));
        // A copy of the rest: nothing is left.
        copy_of(&mut history, 3, GuestRange { base: lo + half, len: plane.len - half }).unwrap();
        assert!(!history.image_holds_current(handle, lo, hi));
    }

    fn host_over(buffer: Region) -> Region {
        Region { resource: Resource::Host, ..buffer }
    }

    /// H1 step 2 of the plan: host bytes cut a GPU version of bytes only once its batch is complete (a pending write is still to come),
    /// never an image's version (its contents live in the image), and only where the caller says the GPU wrote the memory in place.
    /// A host version gives way only to a newer one, as before.
    #[test]
    fn h1_host_bytes_cut_a_completed_buffer_version_and_nothing_else() {
        let (mut history, _, buffer) = fixture();
        let host = host_over(buffer);
        let reader = op(0, 9);
        let first = publish(&mut history, op(0, 1), buffer, Use::Write).unwrap();
        // The write is recorded, not complete: the host bytes cannot be ordered against it. Every caller's predicate is refused.
        assert_eq!(history.host_write(host, backing(host.bytes), 5, &[]), Err("resource_unordered_writers"));
        assert_eq!(history.host_write_over(host, backing(host.bytes), 5, &[], &|_| true), Err("resource_unordered_writers"));
        assert_eq!(newest(&history, buffer, reader), [(first, false)]);
        ResourceHistory::progress(&mut history, op(0, 1).batch, Phase::Submitted).unwrap();
        assert_eq!(history.host_write_over(host, backing(host.bytes), 5, &[], &|_| true), Err("resource_unordered_writers"));
        // Complete: the write is over. Unless the caller vouches that memory holds what it wrote, it stays.
        ResourceHistory::progress(&mut history, op(0, 1).batch, Phase::Completed).unwrap();
        assert_eq!(history.host_write_over(host, backing(host.bytes), 5, &[], &|_| false), Err("resource_unordered_writers"));
        assert_eq!(newest(&history, buffer, reader), [(first, false)]);
        // The plain host write (a kernel port write) vouches for nothing: a completed GPU version still stands against it, as it
        // did before H1.
        assert_eq!(history.host_write(host, backing(host.bytes), 5, &[]), Err("resource_unordered_writers"));
        assert_eq!(newest(&history, buffer, reader), [(first, false)]);
        let vouched = std::cell::Cell::new(0);
        let said = history.host_write_over(host, backing(host.bytes), 5, &[], &|write| {
            vouched.set(vouched.get() + 1);
            write.declaration().op == op(0, 1)
        }).unwrap();
        assert_eq!(vouched.get(), 1);
        assert_eq!(newest(&history, buffer, reader), [(said, false)]);
        assert!(matches!(history.versions[&said].pieces[0].producer, Producer::Host { event: 5 }));
        // The plain host write (a kernel port write) vouches for nothing: it gives way only to older host versions, so it takes
        // the host version the read path made.
        let again = history.host_write(host, backing(host.bytes), 6, &[]).unwrap();
        assert_eq!(newest(&history, buffer, reader), [(again, false)]);
        // A host version gives way to a newer one only.
        assert_eq!(history.host_write(host, backing(host.bytes), 6, &[]), Ok(again));
        assert_eq!(history.host_write(host, backing(host.bytes), 5, &[]), Err("resource_unordered_writers"));
        assert!(history.host_write(host, backing(host.bytes), 7, &[]).is_ok());
        // An image's version never gives way, completed or not: the bytes are not where its contents are.
        let (mut with_image, image, _) = fixture();
        publish(&mut with_image, op(0, 1), image, Use::Color).unwrap();
        ResourceHistory::progress(&mut with_image, op(0, 1).batch, Phase::Completed).unwrap();
        assert_eq!(with_image.host_write_over(host, backing(host.bytes), 5, &[], &|_| true), Err("resource_unordered_writers"));
        // The game's metadata buffer is bytes like a buffer: a completed GPU version of it gives way the same way, only where the
        // caller vouches for it. (A GPU write is never published over `Resource::Host`: `write_host_requires_publication`.)
        for kind in 0..1 {
            let (mut other, _, buffer) = fixture();
            let Resource::Buffer(buf) = buffer.resource else { unreachable!() };
            let wrote = Region { resource: Resource::Metadata(buf), ..buffer };
            let first = publish(&mut other, op(0, 1), wrote, Use::Write).unwrap();
            ResourceHistory::progress(&mut other, op(0, 1).batch, Phase::Submitted).unwrap();
            assert_eq!(other.host_write_over(host_over(buffer), backing(buffer.bytes), 5, &[], &|_| true), Err("resource_unordered_writers"));
            ResourceHistory::progress(&mut other, op(0, 1).batch, Phase::Completed).unwrap();
            assert_eq!(other.host_write_over(host_over(buffer), backing(buffer.bytes), 5, &[], &|_| false), Err("resource_unordered_writers"));
            assert_eq!(newest(&other, wrote, reader), [(first, false)]);
            let taken = other.host_write_over(host_over(buffer), backing(buffer.bytes), 5, &[], &|_| true).unwrap();
            assert_ne!(taken, first, "kind {kind}");
            assert_eq!(newest(&other, wrote, reader), [(taken, false)], "kind {kind}");
        }
        // A GPU version of another queue, complete, is just as complete: the order of the host bytes is not a queue's.
        let (mut other, _, buffer) = fixture();
        publish(&mut other, op(1, 1), buffer, Use::Write).unwrap();
        ResourceHistory::progress(&mut other, op(1, 1).batch, Phase::Completed).unwrap();
        assert!(other.host_write_over(host_over(buffer), backing(buffer.bytes), 5, &[], &|_| true).is_ok());
    }

    /// H1 step 2: an unbounded blocker's command never ran, so a version written after it in its own queue holds the bytes it wrote.
    /// A version written before it, on another queue, or by the host, and every byte no version holds, stay blocked.
    #[test]
    fn h1_a_later_write_of_the_blockers_queue_is_visible_over_an_unbounded_blocker() {
        let (mut history, _, buffer) = fixture();
        let apart = |offset: u64| {
            let bytes = GuestRange { base: buffer.bytes.base + offset, len: 0x1000 };
            let run = Backing { storage: Storage::Owned { bytes, offset: 0x100_0000 + offset, lifetime: 1 }, ..backing(bytes) };
            (Region { bytes, resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(8), offset, len: 0x1000 }), ..buffer }, run)
        };
        let published = |history: &mut History, writer: Operation, (region, run): (Region, Backing)| {
            let declaration = WriteDeclaration { op: writer, output: 0, usage: Use::Write, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
            let mut writes = vec![RecordedWrite::fixture(declaration, run,
                Store { region, overwrite: Coverage::Whole, content: Content::Plain, origin: None })];
            history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[], &mut Vec::new()).unwrap();
        };
        let (before, after, elsewhere, host) = (apart(0x2000), apart(0x4000), apart(0x6000), apart(0x8000));
        let read = |history: &History, (region, run): (Region, Backing)| {
            let access = Access::Gpu { op: op(0, 9), usage: Use::Read };
            let mut found = Vec::new();
            history.inspect_without(region, &[run], access, None, &mut |_, evidence| {
                found.push(match evidence {
                    Evidence::Version(version) => match &version.producer {
                        Producer::Host { .. } => "host".to_string(),
                        Producer::Gpu { write, .. } => format!("q{}#{}", write.declaration().op.at.queue, write.declaration().op.at.seq),
                    },
                    Evidence::Missing(why) => why.to_string(),
                    Evidence::Blocked(_) => "blocked".to_string(),
                });
                Ok(())
            }).unwrap();
            found
        };
        published(&mut history, op(0, 2), before);
        published(&mut history, op(1, 3), elsewhere);
        history.host_write(Region { resource: Resource::Host, ..host.0 }, host.1, 4, &[]).unwrap();
        // No blocker: every version reads as it always did, and bytes nothing wrote are missing.
        assert_eq!(read(&history, before), ["q0#2"]);
        assert_eq!(read(&history, elsewhere), ["q1#3"]);
        assert_eq!(read(&history, host), ["host"]);
        assert_eq!(read(&history, after), ["read_before_write"]);
        // An unbounded blocker: queue 0, command 5 (it may have written any byte).
        let refused = At { queue: 0, submit: 1, packet: 20, seq: 5 };
        history.block(Blocker::Possible(UnresolvedDestination {
            at: refused, output: 1, descriptor: None, reach: Destination::Unbounded, inputs: Arc::from([]), why: "unknown_writer",
        })).unwrap();
        assert_eq!(history.unbounded.len(), 1);
        // Before it in its queue, on another queue, by the host, or by nobody: blocked, as before.
        for region in [before, elsewhere, host, after] {
            assert_eq!(read(&history, region), ["blocked"]);
        }
        // A later command of queue 0 wrote the bytes after it: its version is the contents. Same command or earlier: not.
        published(&mut history, op(0, 7), after);
        assert_eq!(read(&history, after), ["q0#7"]);
        published(&mut history, op(0, 5), apart(0xa000));
        assert_eq!(read(&history, apart(0xa000)), ["blocked"]);
        // A request over visible and blocked bytes walks the visible cells and is refused at the first blocked one.
        let whole_bytes = GuestRange { base: after.0.bytes.base, len: 0x4000 };
        let whole = Region {
            bytes: whole_bytes,
            resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(8), offset: 0x4000, len: 0x4000 }),
            ..after.0
        };
        let run = Backing { storage: Storage::Owned { bytes: whole.bytes, offset: 0x100_0000 + 0x4000, lifetime: 1 }, ..backing(whole.bytes) };
        let mut walk = Vec::new();
        let walked = history.inspect_without(whole, &[run], Access::Gpu { op: op(0, 9), usage: Use::Read }, None, &mut |region, evidence| {
            walk.push((region.bytes.base - whole.bytes.base, matches!(evidence, Evidence::Blocked(_))));
            if matches!(evidence, Evidence::Blocked(_)) { Err("unrun_writer_read") } else { Ok(()) }
        });
        assert_eq!(walked, Err("unrun_writer_read"));
        assert_eq!(walk, [(0, false), (0x1000, true)]);
    }

    /// Two versions over one cell (an origin link is the only way both stay current) pick the later writer; unordered ones give no answer.
    #[test]
    fn n18u5_overlay_picks_the_later_of_two_ordered_versions_and_refuses_unordered_ones() {
        let (mut history, image, buffer) = fixture();
        let second = publish(&mut history, op(0, 2), image, Use::Color).unwrap();
        let later = history.versions[&second].pieces[0].clone();
        let earlier = |writer: Operation, id| ResourceVersion {
            id: VersionId(id), region: buffer, backing: backing(buffer.bytes), content: Content::Plain, origin: None,
            producer: Producer::Gpu { write: Arc::new(write(writer, buffer, Use::Write)), phase: Phase::Recorded },
        };
        let clip = history.clip(image).unwrap();
        fn pick<'a>(clip: Clip, resource: Resource, current: &'a ResourceVersion, incoming: &'a ResourceVersion) -> Result<VersionId, &'static str> {
            let mut cells = vec![(clip, None)];
            overlay(&mut cells, clip, Evidence::Version(current), resource);
            overlay(&mut cells, clip, Evidence::Version(incoming), resource);
            match cells[0].1 {
                Some(Evidence::Version(v)) => Ok(v.id),
                Some(Evidence::Missing(why)) => Err(why),
                _ => unreachable!(),
            }
        }
        let pick = |current: &ResourceVersion, incoming: &ResourceVersion| pick(clip, image.resource, current, incoming);
        // The buffer write (op 1) is earlier than the image write (op 2): either way round, the image write is the contents.
        let before = earlier(op(0, 1), 90);
        assert_eq!(pick(&later, &before), Ok(second));
        assert_eq!(pick(&before, &later), Ok(second));
        // A buffer write after the image write wins the other way round.
        let after = earlier(op(0, 3), 91);
        assert_eq!(pick(&later, &after), Ok(VersionId(91)));
        assert_eq!(pick(&after, &later), Ok(VersionId(91)));
        // Writers on two queues: no order, no answer.
        let elsewhere = earlier(op(1, 1), 92);
        assert_eq!(pick(&later, &elsewhere), Err("resource_unordered_writers"));
    }

    /// IA item 3: the read-only list of an image's own pieces over a range. It names the same pieces `image_holds_current` looks at,
    /// cut to the range, with writer, phase, content and whether a later writer covers them. It changes nothing (asked twice, the
    /// same answer; the history's own answers stay).
    #[test]
    fn n20ia_image_pieces_over_lists_what_image_holds_current_looks_at_and_changes_nothing() {
        let (mut history, image, buffer) = fixture();
        let handle = vk::Image::from_raw(1);
        let plane = image.bytes;
        let (lo, hi) = (plane.base, plane.base + plane.len);
        assert!(history.image_pieces_over(handle, lo, hi).is_empty(), "nothing was written");
        let first = publish(&mut history, op(0, 1), image, Use::Color).unwrap();
        let all = history.image_pieces_over(handle, lo, hi);
        assert_eq!(all.len(), 1);
        assert_eq!(all[0], ImagePiece { version: first, bytes: plane, op: op(0, 1), phase: Phase::Recorded, content: Content::Native, current: true });
        // The same list asked twice, and the history still answers as before.
        assert_eq!(history.image_pieces_over(handle, lo, hi), all);
        assert!(history.image_holds_current(handle, lo, hi));
        // Cut to the asked range.
        let part = history.image_pieces_over(handle, lo + 64, lo + 128);
        assert_eq!(part.len(), 1);
        assert_eq!(part[0].bytes, GuestRange { base: lo + 64, len: 64 });
        // Must change nothing: memory outside the write, and an image that wrote nothing, list nothing.
        assert!(history.image_pieces_over(handle, hi, hi + 0x1000).is_empty());
        assert!(history.image_pieces_over(vk::Image::from_raw(9), lo, hi).is_empty());
        // The phase follows the batch.
        ResourceHistory::progress(&mut history, op(0, 1).batch, Phase::Completed).unwrap();
        assert_eq!(history.image_pieces_over(handle, lo, hi)[0].phase, Phase::Completed);
        // A later buffer write in queue order covers the bytes: the piece is listed, and says it is not current (the same answer
        // `image_holds_current` gives).
        publish(&mut history, op(0, 3), buffer, Use::Write).unwrap();
        assert!(!history.image_holds_current(handle, lo, hi));
        assert!(history.image_pieces_over(handle, lo, hi).iter().all(|piece| !piece.current), "no piece is current once a later write covers every byte");
    }

    /// A later copy of the lower half covers it: the image's piece is still listed over the whole plane, current over the upper half and
    /// not over the lower half, as `image_holds_current` answers.
    #[test]
    fn n20ia_image_pieces_over_says_which_range_a_later_copy_covers() {
        let (mut history, image, buffer) = fixture();
        let handle = vk::Image::from_raw(1);
        let plane = image.bytes;
        let (lo, hi) = (plane.base, plane.base + plane.len);
        let half = plane.len / 2;
        let source = publish(&mut history, op(0, 1), image, Use::Color).unwrap();
        let region = Region { bytes: GuestRange { base: lo, len: half }, ..buffer };
        let mut copy = vec![RecordedWrite::fixture(
            WriteDeclaration { op: op(0, 2), output: 0, usage: Use::TransferDst, reach: region, load: Coverage::None, overwrite: Coverage::Whole },
            Backing { storage: Storage::Owned { bytes: region.bytes, offset: 0, lifetime: 1 }, ..backing(region.bytes) },
            Store { region, overwrite: Coverage::Whole, content: Content::Plain, origin: Some(source) },
        )];
        history.publish(VerifiedWrites::check(&mut copy, |_| unreachable!()).unwrap(), &[], &mut Vec::new()).unwrap();
        let lower = history.image_pieces_over(handle, lo, lo + half);
        let upper = history.image_pieces_over(handle, lo + half, hi);
        assert_eq!((lower.len(), upper.len()), (1, 1));
        assert_eq!((lower[0].current, upper[0].current), (false, true));
        assert_eq!(history.image_holds_current(handle, lo, lo + half), lower[0].current);
        assert_eq!(history.image_holds_current(handle, lo + half, hi), upper[0].current);
    }

    /// IA item 2, the history half: `host_write_fits` says what `host_write_over` would do, and changes nothing. A clip with no
    /// version fits; so does an older host version; a recorded GPU version, and a completed one the caller does not vouch for, do not;
    /// a completed one fits when vouched; the same host event again fits (it is already there).
    #[test]
    fn n20ia_host_write_fits_agrees_with_host_write_over_and_changes_nothing() {
        let (mut history, _, buffer) = fixture();
        let host = host_over(buffer);
        let run = backing(host.bytes);
        let reader = op(0, 9);
        let none = |_: &RecordedWrite| false;
        let vouch = |_: &RecordedWrite| true;
        // No version: it fits, and fitting is not taking.
        assert_eq!(history.host_write_fits(host, run, 5, &[], &none), Ok(()));
        assert_eq!(history.host_write_fits(host, run, 5, &[], &none), Ok(()));
        assert_eq!(history.next_version, 0);
        let taken = history.host_write_over(host, run, 5, &[], &none).unwrap();
        // The same event again is already published; an older one is not ordered; a newer one fits.
        assert_eq!(history.host_write_fits(host, run, 5, &[], &none), Ok(()));
        assert_eq!(history.host_write_fits(host, run, 4, &[], &none), Err("resource_unordered_writers"));
        assert_eq!(history.host_write_fits(host, run, 6, &[], &none), Ok(()));
        assert_eq!(newest(&history, buffer, reader), [(taken, false)]);
        // Another region kind never fits.
        assert_eq!(history.host_write_fits(buffer, run, 6, &[], &none), Err("resource_host_write_unproven"));
        // A GPU version: recorded, then complete without a vouch, then vouched.
        let (mut gpu, _, buffer) = fixture();
        let host = host_over(buffer);
        let run = backing(host.bytes);
        let first = publish(&mut gpu, op(0, 1), buffer, Use::Write).unwrap();
        assert_eq!(gpu.host_write_fits(host, run, 5, &[], &vouch), Err("resource_unordered_writers"));
        ResourceHistory::progress(&mut gpu, op(0, 1).batch, Phase::Completed).unwrap();
        assert_eq!(gpu.host_write_fits(host, run, 5, &[], &none), Err("resource_unordered_writers"));
        assert_eq!(gpu.host_write_fits(host, run, 5, &[], &vouch), Ok(()));
        assert_eq!(newest(&gpu, buffer, reader), [(first, false)], "fitting changed the history");
        // The answer is the answer of the write.
        assert_eq!(gpu.host_write_over(host, run, 5, &[], &none), Err("resource_unordered_writers"));
        assert!(gpu.host_write_over(host, run, 5, &[], &vouch).is_ok());
    }
}

/// Unit SR: the bytes of a non-resident block of a sparse image are the device's value (no run, no version).
#[cfg(test)]
mod n20sr_tests {
    use super::*;
    use crate::gpu::native_frame::{
        detile::{NativeLayout, SurfaceDesc},
        images::NativeImages,
        issue::seam::{RangeMark, Span, Surface},
    };
    use crate::mem::{BackingRun, DirectBacking};
    use ash::vk::Handle;

    const ACCESS: Access = Access::CpuRead { slot: None };

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    #[test]
    fn a_cell_is_cut_by_the_device_ranges_in_address_order() {
        let cell = range(0x1000, 0x400);
        let bound = |b, l| CellPart::Bound(range(b, l));
        let device = |b, l| CellPart::Device(range(b, l));
        // No device range, or none that meets the cell: the cell itself, one bound part.
        assert_eq!(split_by_device(cell, &[]), Ok(vec![bound(0x1000, 0x400)]));
        assert_eq!(split_by_device(cell, &[range(0x800, 0x100), range(0x2000, 0x10)]), Ok(vec![bound(0x1000, 0x400)]));
        // Inside, at the start, at the end, and the whole cell.
        assert_eq!(split_by_device(cell, &[range(0x1100, 0x100)]), Ok(vec![bound(0x1000, 0x100), device(0x1100, 0x100), bound(0x1200, 0x200)]));
        assert_eq!(split_by_device(cell, &[range(0x1000, 0x100)]), Ok(vec![device(0x1000, 0x100), bound(0x1100, 0x300)]));
        assert_eq!(split_by_device(cell, &[range(0x1300, 0x100)]), Ok(vec![bound(0x1000, 0x300), device(0x1300, 0x100)]));
        assert_eq!(split_by_device(cell, &[range(0x1000, 0x400)]), Ok(vec![device(0x1000, 0x400)]));
        // A range that sticks out of the cell is cut to it; two ranges leave the bound bytes between them.
        assert_eq!(split_by_device(cell, &[range(0xf00, 0x200)]), Ok(vec![device(0x1000, 0x100), bound(0x1100, 0x300)]));
        assert_eq!(split_by_device(cell, &[range(0x1300, 0x200)]), Ok(vec![bound(0x1000, 0x300), device(0x1300, 0x100)]));
        assert_eq!(
            split_by_device(cell, &[range(0x1000, 0x80), range(0x1200, 0x80)]),
            Ok(vec![device(0x1000, 0x80), bound(0x1080, 0x180), device(0x1200, 0x80), bound(0x1280, 0x180)])
        );
        // An empty or wrapping range, or cell, is refused, never skipped.
        assert_eq!(split_by_device(cell, &[range(0x1100, 0)]), Err("resource_invalid_range"));
        assert_eq!(split_by_device(cell, &[range(u64::MAX - 1, 8)]), Err("resource_invalid_range"));
        assert_eq!(split_by_device(range(0x1000, 0), &[]), Err("resource_invalid_range"));
    }

    fn mapping(base: u64, len: u64) -> Backing {
        Backing {
            allocation: 1,
            storage: Storage::Direct(BackingRun {
                guest: base,
                backing: DirectBacking { physical: base, len, lifetime: 1, exposure: 0 },
                writer_protected: true,
            }),
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 1 },
            watch: 1,
        }
    }

    /// A 1024x1024 D32 image of two layers at `base`, registered and bound, with one run over all of it (the fixture of the resource tests).
    fn depth(store: &mut NativeImages, base: u64) -> (Region, Backing) {
        let extent = vk::Extent3D { width: 1024, height: 1024, depth: 1 };
        let layout = Arc::new(NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 22, width: 1024, height: 1024, levels: 1, slices: 2, linear_pitch: None,
        }).unwrap());
        let stride = layout.slice_size;
        let plane = range(base, stride * 2);
        let aspect = vk::ImageAspectFlags::DEPTH;
        let surface = Surface {
            base, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1), format: vk::Format::D32_SFLOAT,
            extent, aspect, image_aspect: aspect,
        };
        let id = store.resource_history().register(surface.image, None, Arc::new(ImageLayout {
            format: vk::Format::D32_SFLOAT, aspect, extent, layers: 2, samples: 1, stride, layout, plane, metadata: Arc::from([]),
        })).unwrap();
        store.bind_resource_view(id, surface).unwrap();
        let span = Span { base, lo: 0, hi: 0, first: 0, count: 2 };
        (Region { resource: Resource::Image { id, surface, span }, bytes: plane, rect: None, z: None, samples: None }, mapping(base, plane.len))
    }

    fn inspect(
        store: &NativeImages, request: Region, run: Backing, device: &[GuestRange],
    ) -> Result<(Vec<(GuestRange, VersionId)>, Vec<GuestRange>), &'static str> {
        let (mut versions, mut parts) = (Vec::new(), Vec::new());
        store.image_content_history().inspect_image_device(
            request, &[run], device, ACCESS, None,
            &mut |region, version| { versions.push((region.bytes, version.id)); Ok(()) },
            &mut |region| { parts.push(region.bytes); Ok(()) },
        )?;
        Ok((versions, parts))
    }

    #[test]
    fn a_device_part_of_a_cell_needs_no_version_and_a_hole_that_is_not_device_still_refuses() {
        let mut store = NativeImages::new();
        let (all, run) = depth(&mut store, 0x400000);
        let Resource::Image { id, surface, .. } = all.resource else { unreachable!() };
        let mut cells = Vec::new();
        visit_image_cells(store.image_content_history().layout(id, surface.aspect).unwrap(), all, |cell| {
            cells.push(cell);
            Ok(())
        }).unwrap();
        assert_eq!(cells.len(), 2);
        let (zero, one) = (cells[0], cells[1]);
        // Layer 0 holds versions over the bytes around a hole; layer 1 holds one version over all of it.
        let hole = range(zero.bytes.base + 0x1_0000, 0x2_0000);
        let first = range(zero.bytes.base, 0x1_0000);
        let last = range(hole.base + hole.len, zero.bytes.base + zero.bytes.len - (hole.base + hole.len));
        let v_first = store.history_fixture_upload(Region { bytes: first, ..zero }, run);
        let v_last = store.history_fixture_upload(Region { bytes: last, ..zero }, run);
        let v_one = store.history_fixture_upload(one, run);
        // The hole is a read before any write for the version history, exactly as before this unit; an empty device list changes nothing.
        assert_eq!(inspect(&store, all, run, &[]), Err("read_before_write"));
        // A device range over exactly the hole: the bound parts read their versions, the hole is the device's value.
        let (versions, parts) = inspect(&store, all, run, &[hole]).unwrap();
        assert_eq!(versions, [(first, v_first), (last, v_last), (one.bytes, v_one)]);
        assert_eq!(parts, [hole]);
        // A device range that is smaller than the hole leaves bytes with no version: still refused.
        assert_eq!(inspect(&store, all, run, &[range(hole.base, 0x1_0000)]), Err("read_before_write"));
        // A range outside the image's cells meets nothing: refused as for no range.
        assert_eq!(inspect(&store, all, run, &[range(0x10, 0x10)]), Err("read_before_write"));
        // A cell wholly the device's value is not looked up at all: the versions under it are not asked about.
        let (versions, parts) = inspect(&store, all, run, &[zero.bytes]).unwrap();
        assert_eq!(versions, [(one.bytes, v_one)]);
        assert_eq!(parts, [zero.bytes]);
        // The plain call is the same call with no device range, and its result for a bound image is unchanged.
        let mut plain = Vec::new();
        store.image_content_history().inspect_image(one, &[run], ACCESS, None, &mut |region, version| {
            plain.push((region.bytes, version.id));
            Ok(())
        }).unwrap();
        assert_eq!(plain, [(one.bytes, v_one)]);
    }

    #[test]
    fn a_source_has_a_version_or_the_devices_value_and_never_both() {
        let region = Region { resource: Resource::Host, bytes: range(0x1000, 0x10), rect: None, z: None, samples: None };
        let device = ImageSource::device_value(region);
        assert!(device.is_device_value());
        assert_eq!((device.version(), device.writer), (None, None));
        let versioned = ImageSource::of_version(region, mapping(0x1000, 0x10), VersionId(7), None);
        assert!(!versioned.is_device_value());
        assert_eq!((versioned.version(), versioned.writer), (Some(VersionId(7)), None));
    }
}

/// Unit NA (G487): the history lookups that fail before an image id exists, and the region-less report that carries them.
#[cfg(test)]
mod n20na_tests {
    use super::*;
    use crate::gpu::native_frame::{
        detile::{NativeLayout, SurfaceDesc},
        images::NativeImages,
        issue::seam::Surface,
    };
    use ash::vk::Handle;

    const BASE: u64 = 0x400000;

    fn surface(image: u64, view: u64, aspect: vk::ImageAspectFlags) -> Surface {
        Surface {
            base: BASE, image: vk::Image::from_raw(image), view: vk::ImageView::from_raw(view), format: vk::Format::D32_SFLOAT,
            extent: vk::Extent3D { width: 64, height: 64, depth: 1 }, aspect, image_aspect: aspect,
        }
    }

    /// A depth image registered and bound with view 1: the history knows image 1, view 1 and the depth layout, nothing else.
    fn registered(store: &mut NativeImages) -> (ImageId, Surface) {
        let layout = Arc::new(NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 24, format: 22, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap());
        let aspect = vk::ImageAspectFlags::DEPTH;
        let one = surface(1, 1, aspect);
        let plane = GuestRange { base: BASE, len: layout.slice_size };
        let id = store.resource_history().register(one.image, None, Arc::new(ImageLayout {
            format: vk::Format::D32_SFLOAT, aspect, extent: one.extent, layers: 1, samples: 1, stride: layout.slice_size,
            layout, plane, metadata: Arc::from([]),
        })).unwrap();
        store.bind_resource_view(id, one).unwrap();
        (id, one)
    }

    /// Each name comes from the real history where an image id does not exist yet, and `is_lookup_miss` names exactly those three.
    #[test]
    fn the_three_lookup_misses_come_from_the_history_and_are_the_names_is_lookup_miss_holds() {
        let mut store = NativeImages::new();
        let aspect = vk::ImageAspectFlags::DEPTH;
        // Nothing registered: the image is unknown to both lookups.
        let unknown = store.image_content_history().retained_identity(surface(1, 1, aspect));
        assert_eq!(unknown, Err("resource_image_unknown"));
        let none = ImageId { logical: 99, incarnation: 99 };
        assert_eq!(store.image_content_history().layout(none, aspect).map(|_| ()), Err("resource_image_unknown"));
        let (id, one) = registered(&mut store);
        // The registered view answers; another view of the same image does not; a layout of another aspect is not held.
        assert_eq!(store.image_content_history().retained_identity(one), Ok(id));
        assert_eq!(store.image_content_history().retained_identity(surface(1, 2, aspect)), Err("resource_view_changed"));
        assert_eq!(store.image_content_history().layout(id, vk::ImageAspectFlags::COLOR).map(|_| ()), Err("resource_image_layout_unknown"));
        assert!(store.image_content_history().layout(id, aspect).is_ok());
        for why in ["resource_image_unknown", "resource_view_changed", "resource_image_layout_unknown"] {
            assert!(is_lookup_miss(why), "{why} is a lookup miss");
        }
        // Must change nothing: every other answer of the same lookups, and every other name, is not a miss.
        for why in [
            "resource_image_inactive", "resource_invalid_layout", "resource_image_layout_changed", "resource_image_identity_changed",
            "resource_missing_backing", "read_before_write", "dispatch_image_cell_layout", "",
        ] {
            assert!(!is_lookup_miss(why), "{why} is not a lookup miss");
        }
    }

    /// The region-less report: the surface's base, one byte, no image, buffer, rect, layer or samples.
    #[test]
    fn a_bare_region_names_the_base_and_no_image() {
        let bare = Region::bare(BASE + 0x40);
        assert_eq!(bare.bytes, GuestRange { base: BASE + 0x40, len: 1 });
        assert!(matches!(bare.resource, Resource::Host));
        assert_eq!((bare.rect, bare.z, bare.samples), (None, None, None));
        assert_eq!(checked_end(bare.bytes), Ok(BASE + 0x41), "a one-byte range is never empty");
        assert_eq!(Region::bare(BASE), Region::bare(BASE), "the same base gives the same report");
        assert_ne!(Region::bare(BASE), Region::bare(BASE + 1));
    }
}

/// G487, unit N22-KA (K2): a publication whose old contents have no version goes ahead in a live call, and is counted. Made-up history, no device.
#[cfg(test)]
mod n22ka_tests {
    use super::*;
    use super::super::super::{
        compute::At,
        detile::SurfaceDesc,
        resource::{Store, Timeline},
    };
    use ash::vk::Handle;

    const UNPROVEN: &str = "publication_previous_contents_unproven";

    /// One 64 by 64 RGBA8 colour image in a fresh history, and its whole-image region.
    fn fixture() -> (History, Region) {
        let native = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap();
        let plane = GuestRange { base: 0x40_0000, len: native.size(1) };
        let layout = Arc::new(ImageLayout {
            format: vk::Format::R8G8B8A8_UNORM, aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D { width: 64, height: 64, depth: 1 }, layers: 1, samples: 1,
            stride: native.slice_size, plane, layout: Arc::new(native), metadata: Arc::from(Vec::new()),
        });
        let surface = Surface {
            base: plane.base, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1),
            format: layout.format, extent: layout.extent, aspect: layout.aspect, image_aspect: layout.aspect,
        };
        let mut history = History::default();
        let id = ResourceHistory::register(&mut history, surface.image, None, layout).unwrap();
        history.bind_view(id, surface).unwrap();
        let image = Region {
            resource: Resource::Image { id, surface, span: Span { base: plane.base, lo: 0, hi: 0, first: 0, count: 1 } },
            bytes: plane, rect: None, z: None, samples: None,
        };
        (history, image)
    }

    fn op(seq: u64) -> Operation {
        Operation {
            at: At { queue: 0, submit: 1, packet: seq * 4, seq },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 },
            recording: 1, ordinal: 0,
        }
    }

    fn backing(bytes: GuestRange) -> Backing {
        Backing {
            allocation: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 }, watch: 0,
        }
    }

    /// A colour publication over `region`. `load`: the pass declares a LOAD of the old texels and stores none of its own (a draw that keeps
    /// what it does not cover); not `load`: the store overwrites the whole region and declares no load.
    fn publish(history: &mut History, op: Operation, region: Region, load: bool) -> Result<VersionId, &'static str> {
        let (declared_load, overwrite) = if load { (Coverage::Whole, Coverage::None) } else { (Coverage::None, Coverage::Whole) };
        let declaration = WriteDeclaration { op, output: 0, usage: Use::Color, reach: region, load: declared_load, overwrite };
        let mut writes = vec![RecordedWrite::fixture(declaration, backing(region.bytes),
            Store { region, overwrite, content: Content::Native, origin: None })];
        let mut ids = Vec::new();
        ResourceHistory::publish(history, VerifiedWrites::check(&mut writes, |_| unreachable!())?, &[], &mut ids)?;
        ids.pop().ok_or("resource_version_changed")
    }

    /// Carry (set, or a live history): a LOAD publication over bytes with no version publishes, and is counted once per piece, in the history
    /// and in the process total.
    #[test]
    fn n22ka_carry_publish_without_an_old_version_goes_ahead_and_counts() {
        let (mut history, image) = fixture();
        history.set_carry(true);
        let before = PUBLICATION_PREVIOUS_CARRIED.load(std::sync::atomic::Ordering::Relaxed);
        let id = publish(&mut history, op(1), image, true).expect("the carried publication goes ahead");
        assert!(history.versions.contains_key(&id), "the version is published");
        assert_eq!(history.carried_pieces, 1);
        assert!(PUBLICATION_PREVIOUS_CARRIED.load(std::sync::atomic::Ordering::Relaxed) > before, "the process total counts it");
        assert!(previous_contents_carried_row().starts_with(" publication_previous_contents_carried="));
    }

    /// A live history (the live CPU kernel in use, no saved cursor) is carry without `set_carry`, as every live call is.
    #[test]
    fn n22ka_a_live_history_carries_the_publication() {
        let (mut history, image) = fixture();
        assert!(!history.carries_old_contents(), "a fresh history is strict");
        history.use_live_cpu();
        assert!(history.carries_old_contents(), "the live history carries");
        publish(&mut history, op(1), image, true).expect("goes ahead live");
        assert_eq!(history.carried_pieces, 1);
    }

    /// Strict (the default, a saved replay): the same publication still refuses by its name and publishes nothing.
    #[test]
    fn n22ka_strict_publish_without_an_old_version_still_refuses() {
        let (mut history, image) = fixture();
        assert_eq!(publish(&mut history, op(1), image, true), Err(UNPROVEN));
        assert!(history.versions.is_empty(), "nothing is published");
        assert_eq!(history.carried_pieces, 0);
        history.set_carry(true);
        history.set_carry(false);
        assert_eq!(publish(&mut history, op(1), image, true), Err(UNPROVEN), "carry turned off refuses again");
    }

    /// Must change nothing: with carry on, a publication whose old contents have a version of the same plane publishes as before and counts
    /// nothing, and a whole overwrite that declares no load never looks at old contents.
    #[test]
    fn n22ka_carry_changes_nothing_when_the_old_contents_have_a_version() {
        let (mut history, image) = fixture();
        history.set_carry(true);
        publish(&mut history, op(1), image, false).expect("a whole overwrite");
        assert_eq!(history.carried_pieces, 0, "no load, nothing carried");
        publish(&mut history, op(2), image, true).expect("a LOAD over the first version");
        assert_eq!(history.carried_pieces, 0, "the old contents had a version: not counted");
    }
}
