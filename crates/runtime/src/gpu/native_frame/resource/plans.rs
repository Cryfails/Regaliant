//! Decision boundaries for H, C, D, E and F. Implement on NativeImages
//! or a borrowed planner in each owner's files. Feed A's single history.
//! H owns home_plan and sparse remaps. B owns ordered_cell_clip. C consumes
//! both through these contracts and Arena. D owns creation and calls F for
//! depth decisions. E separates game metadata bytes from logical contents.
//!
//! No transfer translates compression metadata or reconstructs tiled guest
//! bytes. Use compatible native views and defined PC operations. A tiled
//! alias with a different texel size starts a new lifetime and waits for
//! its real producer. A longer request must prove the entire padded layout,
//! including its tail. Never publish the first half of a failed plan.

use super::super::{
    compute::GuestRange,
    images::format_table::Block,
    issue::seam::{Arena, Io},
};
use super::{
    Access, Backing, Content, ImageId, ImageLayout, Operation, RecordedWrite, Region, ResourceVersion, VersionId,
};

/// H reports exactly the affected part of an existing version. None means
/// that clip was unmapped or lost backing. A replacement run is not content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Invalidation {
    pub previous: VersionId,
    pub affected: Region,
    pub old: Backing,
    pub new: Option<Backing>,
}

/// H: derive spans from the registered layout. Include physical aliases,
/// metadata and shared tails. Dense storage has the same residency rules.
/// Never discard an unaffected sibling or treat an unknown unit as disjoint.
pub(crate) trait AliasInvalidation {
    /// Partition the requested region by actual resident backing. A missing
    /// reachable page refuses. No partial answer may be consumed on failure.
    fn resident(
        &self,
        arena: &dyn Arena,
        reach: Region,
        visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>,
    ) -> Result<(), &'static str>;
    /// `resident` for the store of a color attachment. Allocation padding is no store: when another image's live version lies
    /// over the cell, only the runs its texels occupy are returned, so the cuts of the write leave the other image's
    /// versions over the padding alone. Otherwise (no alias, a layout this cannot prove) it is `resident` exactly.
    fn resident_stores(
        &self,
        arena: &dyn Arena,
        reach: Region,
        visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.resident(arena, reach, visit)
    }
    /// Whether the whole of `reach` is the device's value: bytes of a sparse image whose blocks have no memory bound (Vulkan,
    /// `residencyNonResidentStrict`: a read there is a fixed value and a write there is dropped). A write wholly over such bytes has no
    /// store and publishes nothing; one partly over them has stores only over the bound runs. Only a provider that knows the
    /// image's own record can say yes; the default is no, so every other plan keeps `resource_missing_backing` for a reach with no run.
    /// An error is a retake (`cpu_write_mapping_changed`), never a no.
    fn device_value(&self, arena: &dyn Arena, reach: Region) -> Result<bool, &'static str> {
        let _ = (arena, reach);
        Ok(false)
    }
    /// Project one recorded or possible write through home_plan and
    /// resident_reach. Collect cuts without applying them before A commits.
    fn cuts(&self, reach: Region, runs: &[Backing], out: &mut Vec<Invalidation>) -> Result<(), &'static str>;
    fn cut_producers(
        &self, cuts: &[Invalidation],
        visit: &mut dyn FnMut(Operation) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let _ = visit;
        if cuts.is_empty() { Ok(()) } else { Err("resource_cut_order_unavailable") }
    }
    /// Include prior runs lost on remap. Skip only revalidated unchanged
    /// pieces, even when a dense allocation or image handle did not change.
    fn remap(
        &self,
        changed: GuestRange,
        before: &[Backing],
        after: &[Backing],
        out: &mut Vec<Invalidation>,
    ) -> Result<(), &'static str>;
}

/// C/D use this gate only for bit reinterpretation. It grants no ownership,
/// layout compatibility, device feature or producer proof. PlainLinear
/// requires real contiguous bytes on that side. Tiled means a native view
/// with the format table's actual texel block, never raw tiled memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ByteForm {
    PlainLinear,
    Tiled(Block),
    CompressedGuest,
}

impl ByteForm {
    /// A same-size view remains subject to native view/copy rules. No
    /// compressed guest source or destination is a transfer route.
    pub(crate) fn check_pair(self, target: Self) -> Result<(), &'static str> {
        match (self, target) {
            (Self::CompressedGuest, _) | (_, Self::CompressedGuest) => Err("resource_compressed_guest_bytes"),
            (Self::PlainLinear, Self::PlainLinear) => Ok(()),
            (Self::Tiled(a), Self::Tiled(b)) if a == b && a.bytes > 0 && a.width > 0 && a.height > 0 => Ok(()),
            _ => Err("resource_new_lifetime_required"),
        }
    }
}

/// D's view decision. NewLifetime supplies nothing. Restore requires the
/// exact parked incarnation and every source to pass A's current checks.
/// A conversion needs real game semantics, never an address coincidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewDecision {
    Compatible,
    Restore(ImageId),
    NativeCopy,
    Resolve,
    Convert,
    Reinterpret { from: ByteForm, to: ByteForm },
    NewLifetime,
}

/// D uses immutable full layouts, including metadata and padding. Unknown
/// tails or missing producers refuse by name. F alone decides plane imports.
pub(crate) trait ViewPlanner {
    fn view(
        &self,
        held: &ResourceVersion,
        requested: &ImageLayout,
        access: Access,
    ) -> Result<ViewDecision, &'static str>;
}

/// C's source and destination are in their own coordinates. Pin all
/// versions before recording. A direct use needs no GPU copy. A transfer
/// uses an exact clear, upload or native copy according to version content.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TransferPiece {
    pub source: VersionId,
    pub from: Region,
    pub to: Region,
    pub decision: ViewDecision,
}

/// C: plan from newest ordered receipts including fills and metadata
/// buffers, retaining per-layer mirrors. Missing or ambiguous pieces refuse.
/// Stage in private scratch. Revalidate all source ids before A publishes.
pub(crate) trait TransferPlanner {
    /// Cover the entire requested region. Leave out unchanged on error.
    fn plan(
        &self,
        arena: &dyn Arena,
        request: Region,
        access: Access,
        out: &mut Vec<TransferPiece>,
    ) -> Result<(), &'static str>;
    /// Record required operations only. Reject NewLifetime and unsupported
    /// byte pairs. Return actual records, never mutate history here.
    fn record(
        &mut self,
        io: &mut Io<'_>,
        op: Operation,
        pieces: &[TransferPiece],
        out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str>;
}

/// E: classify one region at a time. Native attachment writes survive as
/// native contents. Game metadata has a separate Resource::Metadata buffer
/// whose only producers are actual game writes. A clear never fabricates
/// bytes for that buffer. C splits mixed guest reads at its boundaries.
pub(crate) trait ContentState {
    /// Classify a recorded region with its actual metadata dependencies.
    /// An absent clear value cannot become a default color.
    fn content(&self, region: Region, producer: Operation, inputs: &[VersionId]) -> Result<Content, &'static str>;
    /// Return the current buffer receipt only for a fully covered piece.
    /// Revalidate backing, aliases and order as for every other buffer.
    fn metadata(&self, bytes: GuestRange, access: Access) -> Result<VersionId, &'static str>;
}

/// F: use only a proven logical plane or its real exported version. Keep
/// stencil, samples, values and shadow layers independent. The rendering
/// route requires a supported path preserving the established value domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DepthRoute {
    Sample,
    Copy,
    Render,
}

/// F supplies this to D's creation and comparison paths. Matching R32
/// geometry alone never establishes a depth origin or legal copy range.
pub(crate) trait DepthImport {
    fn import(
        &self,
        source: &ResourceVersion,
        target: &ImageLayout,
        region: Region,
        access: Access,
    ) -> Result<DepthRoute, &'static str>;
}
