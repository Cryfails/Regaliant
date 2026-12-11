//! Replay-only visits for resolver, picture batches, residency and refill.

use super::{Rule, Visits};
use crate::gpu::native_frame::issue::allwhy::what_if::Outcome;

macro_rules! rules {
    ($($name:ident: $id:literal, $source:literal;)*) => {
        $(pub(crate) const $name: Rule = Rule { id: $id, reason: "-", source: $source };)*
    };
}

rules! {
    REFILL_NEWER: "image.refill.gpu_written_newer", "Arena::gpu_written_newer and image ledger layer stamp";
    REFILL_ROUTE: "image.refill.cpu_or_gpu_route", "Arena::gpu_written and refill::Route";
    REFILL_SYNC: "image.refill.sync_requirement", "guestsync::guest_sync_refusal_of and guest_sync_owed_of";
    ALIAS_PENDING: "image.alias.nontexture_pending", "Entry::pending and alias::apply_marks";
    STENCIL_SPAN: "image.sparse.stencil_span", "AMD AddrLib Gfx10Lib::ComputeSurfaceInfoMacroTiled and StencilPlane";
    SPARSE_HOST: "image.sparse.host", "sparse::make::State::host and verdict";
    STENCIL_GEOMETRY: "image.sparse.stencil_geometry", "Vulkan VkSparseImageMemoryRequirements.formatProperties and native StencilPlane";
    CARRY_UNITS: "image.sparse.carry_units", "sparse::make::carry_units and State::carry";
    DEPTH_FEED: "image.sparse.register_depth_feed", "sparse::feed::register_depth and DepthLayout";
    REPLAY_BACKING: "image.sparse.replay_backing", "saved mapchg generation and interval, sparse::feed::replay_changes";
    REMAP_LAYOUT: "image.sparse.remap_layout", "NativeLayout and PlaneLayout::check_map_layout";
    REMAP_COPIES: "image.sparse.remap_copies", "Vulkan VUID-vkCmdCopyBufferToImage-commandBuffer-07739 and VUID-VkBufferImageCopy-aspectMask-09103";
    DENSE_DEPTH: "image.sparse.dense_depth_route", "sparse::depth_remap::depth_meets, depth and stencil layout";
    DENSE_QUEUE: "image.sparse.dense_copy_queue", "Vulkan VUID-vkCmdCopyBufferToImage-commandBuffer-07739 and native graphics-queue route";
    DENSE_MSAA: "image.sparse.dense_msaa", "Vulkan shaderStorageImageMultisample and native msaaimg::store_refusal";
    HTILE_FILL: "image.depth.pending_htile_fill", "depth_layout::PlaneLayout::raw_metadata and metaclear::Pending::find";
    SINGLE_SAMPLE_INGEST: "image.depth.single_sample_ingest", "sparse::depth_remap::ingest_incoming and per-region refusals";
    REFUSED_REGIONS: "image.sparse.apply_refused_regions", "DepthContents and sparse::depth_remap::apply_incoming";
    TABLE_NOTE: "image.fence.table_note", "ring::TableNote and diagnostic (queue, sequence) identity";
    TABLE_FORM: "image.fence.table_index_or_mask", "rdna::translate::ring table gate index/mask encodings";
    FOLD_DUPLICATE: "image.fence.fold_duplicate", "ring::read_holes_with diagnostic (queue, sequence, code, key) identity";
    WRITER_PREFIX: "image.fence.writer_prefix", "resolve::Mark and command-time Unrun log";
    OBSERVED_SLOT: "image.fence.observed_stencil_or_colour_slot", "rdna::translate::ring USE_IMAGE and resolver slot mark";
    GLOBAL_TAINT: "image.fence.global_taint", "resolve::strict_check_into earliest actual failed USE sequence";
    PICTURE_JOBS: "image.fence.picture_jobs", "resolve::record_picture_batches and native descriptor ring job limit";
    PICTURE_BEGIN: "image.fence.picture_batch_begin", "prtpics::descriptor::Ring::begin_batch pending fence";
    PICTURE_RECORD: "image.fence.picture_batch_record", "resolve::Resolver::record_pictures actual return";
    PICTURE_WAIT: "image.fence.picture_intermediate_wait", "Vulkan vkWaitForFences and native VkRecorder::submit_wait";
    PICTURE_ENTRIES: "image.fence.picture_batch_entries", "rdna::translate::ring USE ABI and prtpics::descriptor::Ring::drain_after_fence";
}

/// A partition of only the missing operand, with the compared value held fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Domain {
    /// All subsets of the applicable COLOR, DEPTH and STENCIL bits.
    CopyAspects { graphics_queue: bool },
    /// The index is known and the command's note did not supply its entry count.
    TableCount { index: u32 },
}

impl Domain {
    pub(in super::super) fn depends(self) -> bool {
        !matches!(self, Self::CopyAspects { graphics_queue: true } | Self::TableCount { index: u32::MAX })
    }

    pub(in super::super) fn template(self, reason: &str) -> String {
        let (outcome, partition) = match self {
            Self::CopyAspects { graphics_queue } => {
                let partition = format!("domain=COLOR|DEPTH|STENCIL_subsets pass={} fail={} graphics_queue={graphics_queue}",
                    if graphics_queue { "all" } else { "mask&6==0" }, if graphics_queue { "empty" } else { "mask&6!=0" });
                (if graphics_queue { "PASSES-FOR-ALL" } else { "DEPENDS" }, partition)
            }
            Self::TableCount { index: u32::MAX } => ("FAILS-FOR-ALL", "domain=u32 count pass=empty fail=all".to_owned()),
            Self::TableCount { index } => ("DEPENDS", format!("domain=u32 count pass={}..=4294967295 fail=0..={index}", index + 1)),
        };
        format!("mode=OVER-VALUES outcome={outcome} {partition} coverage=exact_partition reason={reason}")
    }
}

pub(crate) fn selector(taken: bool, route: &'static str) -> Outcome {
    Outcome::Selector { taken, route }
}

pub(crate) fn residual(visits: &mut Visits, rule: Rule, input: &'static str, value: Option<u64>) {
    visits.check(rule, 0, Outcome::Unresolved(input), value, None);
}

pub(crate) fn tainted(pass: bool, specimen: &'static str) -> Outcome {
    Outcome::ImageTainted { pass, specimen }
}

#[cfg(test)]
impl Visits {
    pub(crate) fn fence_outcomes(&self, rule: Rule) -> Vec<Outcome> {
        self.items.iter().filter(|visit| visit.rule == rule).map(|visit| visit.outcome).collect()
    }
}

#[cfg(test)]
impl super::Scope {
    pub(crate) fn fence_outcomes(&self, rule: Rule) -> Vec<Outcome> {
        self.image_visits.iter().filter(|visit| visit.rule == rule).map(|visit| visit.outcome).collect()
    }
}
