use crate::seal_audit::LiveOnlyProof;
use rdna::seal::{RowKey, registry::SiteOwner};

const FEED: &str = "LiveShared::attach_sparse attaches PendingMaps; LiveShared submission publishes live poll events via SparseLane::submission_before_bind";
const REPLAY: &str = "The saved replay's observe_saved_map_changes uses ReplayPlanes; SparseLane::submission_before_bind polls only when follow_log is true, and replay_changes only counts ranges.";
const BIND: &str = "The sparse branch requires the SharedBinder installed by LiveShared::attach_sparse; saved replay cannot create that live binding or registration.";

const fn live(
    owner: &'static str, check: &'static str, part: &'static str, prerequisite: &'static str,
    file: &'static str, function: &'static str, reason: &'static str, reference: &'static str,
) -> LiveOnlyProof<'static> {
    LiveOnlyProof {
        row: RowKey { family: "wifimg", owner, check, part, prerequisite },
        boundary: SiteOwner { file, function },
        reason,
        reference,
    }
}

const REMAP: &str = "crates/runtime/src/gpu/native_frame/images/sparse/remap.rs";
const DENSE: &str = "crates/runtime/src/gpu/native_frame/images/sparse/dense.rs";
const ATTEMPT: &str = "crates/runtime/src/gpu/native_frame/images/sparse/attempt.rs";
const APPLY_MAP: &str = "images/sparse/remap.rs::apply_map_work";
const SPARSE_REMAP: &str = "images/sparse/remap.rs::sparse_remap";
const DENSE_APPLY: &str = "images/sparse/dense.rs::dense_apply";
const SPARSE_TRY: &str = "images/sparse/attempt.rs::sparse_try";
const WORK_FN: &str = "NativeImages<D>::apply_map_work";
const REMAP_FN: &str = "NativeImages<D>::sparse_remap";
const DENSE_FN: &str = "NativeImages<D>::dense_apply";
const TRY_FN: &str = "NativeImages<D>::sparse_try";

pub(super) const PROOFS: &[LiveOnlyProof<'static>] = &[
    live(APPLY_MAP, "image.sparse.map_work", "0", "attached feed and pending work", REMAP, WORK_FN, REPLAY, FEED),
    live(APPLY_MAP, "image.sparse.map_apply", "0", "pending dense events", REMAP, WORK_FN, REPLAY, FEED),
    live(APPLY_MAP, "image.sparse.map_apply", "1", "dense work completes before sparse work", REMAP, WORK_FN, REPLAY, FEED),
    live(SPARSE_REMAP, "image.sparse.map_apply", "2", "change matches active sparse image and current incarnation", REMAP, REMAP_FN, REPLAY, FEED),
    live(SPARSE_REMAP, "image.sparse.map_apply", "3", "tracked depth aspect", REMAP, REMAP_FN, REPLAY, FEED),
    live(DENSE_APPLY, "image.sparse.map_apply", "4", "dense residency changed for any layer", DENSE, DENSE_FN, REPLAY, FEED),
    live(DENSE_APPLY, "image.sparse.map_apply", "5", "changed depth/stencil plane", DENSE, DENSE_FN, REPLAY, FEED),
    live(DENSE_APPLY, "image.sparse.map_apply", "6", "copy staged bytes for depth", DENSE, DENSE_FN, REPLAY, FEED),
    live(SPARSE_REMAP, "image.sparse.remap_layout", "0", "active image and remapped sparse units", REMAP, REMAP_FN, REPLAY, FEED),
    live(SPARSE_REMAP, "image.sparse.remap_copies", "0", "resolved layouts and aspects of mapped regions", REMAP, REMAP_FN, REPLAY, FEED),
    live(DENSE_APPLY, "image.sparse.dense_depth_route", "0", "tracked depth changed", DENSE, DENSE_FN, REPLAY, FEED),
    live(DENSE_APPLY, "image.sparse.dense_copy_queue", "0", "nonempty zero/refill regions", DENSE, DENSE_FN, REPLAY, FEED),
    live(DENSE_APPLY, "image.sparse.dense_msaa", "0", "MSAA image contents route", DENSE, DENSE_FN, REPLAY, FEED),
    live(SPARSE_TRY, "image.sparse.stage", "7", "registered image, bind parts and native sparse host", ATTEMPT, TRY_FN, BIND,
        "sparse_try takes self.sparse.host before creating and registering the sparse Vulkan image and consumes Host::set_residency"),
    live(SPARSE_TRY, "image.sparse.register_depth_feed", "0", "attached lane and depth origin", ATTEMPT, TRY_FN, BIND,
        "sparse_try registers with the attached SparseLane and the running kernel's KernelLog"),
];
