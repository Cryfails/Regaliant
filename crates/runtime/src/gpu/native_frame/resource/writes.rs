//! B implements WriteClaims on SpineRecorder. Replace pending_claim,
//! command_color, command_image and the single cell. Keep one output inline,
//! bound the spill by actual output limits and refuse overflow by name.
//! Merge identical compatible claims only. Independent outputs survive an
//! overlap refusal elsewhere. Never evict a sibling to make room.
//!
//! G submits every attachment, resolve and storage write, I every dispatch
//! destination. Split distinct masks, layers, pieces or aspect uses. G must
//! handle depth-bound, clear and layered paths before reach_narrowed exits.
//! viewport_area is diagnostic today. Viewport/scissor may constrain reach,
//! never overwrite or remove a blend load. B publishes after recording only.
//! B forwards each accepted draw without a call to M with G's exact reason.
//! A missing reason or an unaccounted shader side effect remains a refusal.

use super::super::{
    compute::{At, GuestRange},
    images::{CoverRect, Must},
    issue::{barrier::writes, seam::Use},
};
use super::{Backing, Claim, Content, Operation, RecordedWrite, Region, Resource, VersionId, checked_end};
use ash::vk;

/// Coverage within the possible reach. Split disjoint loads and stores
/// into uniform pieces. Bytes are absolute, texels use the mip's extent.
/// Nothing proven never creates new coverage. Whole is local to reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Coverage {
    None,
    Whole,
    Bytes(GuestRange),
    Texels { rect: CoverRect, extent: (u32, u32) },
}

impl From<Must> for Coverage {
    /// Convert a pre-clipped overwrite for a full level only. For a reduced
    /// reach intersect the original proof first, retaining mip coordinates.
    fn from(proof: Must) -> Self {
        match proof {
            Must::Nothing => Self::None,
            Must::Whole => Self::Whole,
            Must::Rect { rect, extent } => Self::Texels { rect, extent },
        }
    }
}

/// B's per-output intent. reach bounds possible touches. load is required
/// previous content. overwrite is guaranteed initialization of all channels
/// and samples selected by reach. A store-only binding proves neither.
/// The output number distinguishes different bindings in the same operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WriteDeclaration {
    pub op: Operation,
    pub output: u32,
    pub usage: Use,
    pub reach: Region,
    pub load: Coverage,
    pub overwrite: Coverage,
}

impl WriteDeclaration {
    /// Structural checks only. B still checks conflicts, image identity,
    /// clipping against the registered mip, current backing and actual order.
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let end = checked_end(self.reach.bytes)?;
        if !writes(self.usage) || self.op.batch.value == 0 {
            return Err("write_invalid_access");
        }
        let valid_rect = |(x, y, r, b): CoverRect| x < r && y < b;
        match self.reach.resource {
            Resource::Image { surface, span, .. } => {
                if surface.image == vk::Image::null()
                    || surface.view == vk::ImageView::null()
                    || surface.base != span.base
                    || span.lo != span.hi
                    || span.count == 0
                    || span.first.checked_add(span.count).is_none()
                    || surface.aspect.as_raw().count_ones() != 1
                    || !surface.image_aspect.contains(surface.aspect)
                    || self.reach.rect.is_some_and(|r| !valid_rect(r))
                    || self.reach.z.is_some_and(|(lo, hi)| lo >= hi)
                    || self.reach.samples == Some(0)
                {
                    return Err("write_invalid_view");
                }
                let aspect = match self.usage {
                    Use::Color => vk::ImageAspectFlags::COLOR,
                    Use::DepthSplit { depth_writes: true } => vk::ImageAspectFlags::DEPTH,
                    Use::DepthSplit { depth_writes: false } => vk::ImageAspectFlags::STENCIL,
                    Use::Depth { write: true } => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                    _ => surface.aspect,
                };
                if !aspect.contains(surface.aspect) {
                    return Err("write_wrong_aspect");
                }
            }
            Resource::Buffer(b) | Resource::Metadata(b) => {
                if !matches!(self.usage, Use::Write | Use::TransferDst)
                    || b.buffer == vk::Buffer::null()
                    || b.len < self.reach.bytes.len
                    || b.offset.checked_add(b.len).is_none()
                    || self.reach.rect.is_some()
                    || self.reach.z.is_some()
                    || self.reach.samples.is_some()
                {
                    return Err("write_invalid_buffer");
                }
            }
            Resource::Host => return Err("write_host_requires_publication"),
        }
        for area in [self.load, self.overwrite] {
            match area {
                Coverage::None | Coverage::Whole => (),
                Coverage::Bytes(r)
                    if !matches!(self.reach.resource, Resource::Image { .. })
                        && r.base >= self.reach.bytes.base
                        && checked_end(r)? <= end =>
                {
                    ()
                }
                Coverage::Texels { rect: r, extent }
                    if matches!(self.reach.resource, Resource::Image { .. })
                        && valid_rect(r)
                        && r.2 <= extent.0
                        && r.3 <= extent.1
                        && self
                            .reach
                            .rect
                            .is_none_or(|a| a.0 <= r.0 && a.1 <= r.1 && r.2 <= a.2 && r.3 <= a.3) =>
                {
                    ()
                }
                _ => return Err("write_coverage_outside_reach"),
            }
        }
        Ok(())
    }
}

/// A real command's result for one clipped region. Initialize only proven
/// overwrites. A blend or conditional store also needs previous valid pixels
/// wherever initialization is not guaranteed. Retain unknown holes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Store {
    pub region: Region,
    pub overwrite: Coverage,
    pub content: Content,
    pub origin: Option<VersionId>,
}

/// G supplies the actual decisive values. Empty scissor or inert raster
/// state also requires excluding other observable work or recording it
/// separately. The reason never authorizes an image receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoDraw {
    ZeroCount {
        elements: u32,
        instances: u32,
    },
    EmptyScissor {
        clipped: CoverRect,
    },
    /// draw::inert checked registers and every prepared stage.
    InertStages,
    /// The code-only fallback proved register and shader inactivity.
    InertCode,
    /// The resolve must independently have recorded and published its result.
    Resolve {
        op: Operation,
    },
}

impl NoDraw {
    /// Reject contradictory evidence before attributing it. The draw owner
    /// still has to prove inactivity, rule out every lost side effect and
    /// verify any resolve ticket. No category is a fallback for unknown work.
    pub(crate) fn validate(self, at: At) -> Result<(), &'static str> {
        match self {
            Self::ZeroCount { elements, instances } if elements != 0 && instances != 0 => {
                Err("draw_nonzero_count")
            }
            Self::EmptyScissor { clipped: (l, t, r, b) } if l < r && t < b => Err("draw_nonempty_scissor"),
            Self::Resolve { op } if op.at != at || op.batch.value == 0 => Err("draw_resolve_mismatch"),
            _ => Ok(()),
        }
    }
}

/// B owns the whole lifecycle. Each returned receipt is single-use. Reject
/// stale, duplicate, overlapping unordered, unbacked or unissued operations.
/// Use cancellation on every early exit, including failure to start recording.
pub(crate) trait WriteClaims {
    /// Capture the actual open recording after any waits.
    fn operation(&self, at: At, ordinal: u32) -> Result<Operation, &'static str>;
    /// Validate and declare one output. This cannot publish any contents.
    /// Pin the binding proof for this operation. Rebuild it after a split.
    fn declare(&mut self, declaration: WriteDeclaration, bindings: &super::BindingProof) -> Result<Claim, &'static str>;
    /// Pin every backing piece covered by this reservation. Refuse reachable gaps.
    fn reserve(&mut self, claim: Claim, cb: vk::CommandBuffer, pieces: &[Backing]) -> Result<(), &'static str>;
    /// After a split recreate the declaration and invalidate the old ticket.
    /// Re-reserve against the new command buffer before recording.
    fn carry(&mut self, old: Claim, next: Operation, bindings: &super::BindingProof) -> Result<Claim, &'static str>;
    /// Consume after real issue. Append one record per actual uniform piece
    /// to caller-owned scratch. On error append nothing and protect the reach.
    /// Preserve the claim's lookup ticket. Do not wait for it at issue.
    /// Keep outputs blocked until VerifiedWrites checks the whole transaction.
    fn recorded(
        &mut self,
        claim: Claim,
        cb: vk::CommandBuffer,
        stores: &[Store],
        out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str>;
    /// Release only this unused claim. A failed writer still needs a Blocker.
    fn cancel(&mut self, claim: Claim) -> Result<(), &'static str>;
    /// Require a classified outcome for the same command before accepting
    /// Done without a draw call. M counts each category independently.
    fn no_draw(&mut self, at: At, proof: NoDraw) -> Result<(), &'static str>;
}
