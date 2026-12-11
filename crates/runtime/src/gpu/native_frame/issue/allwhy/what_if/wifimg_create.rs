//! Producer visits for image creation, placement, and depth restoration.

use super::{Rule, Visits};
use super::super::Outcome;

rules! {
    FORMAT_OFFER: "image.create.format_offer", "actual_format_features", "VkFormatProperties.optimalTilingFeatures";
    CUBE_EXTENT_SELECTOR: "image.create.cube_extent_selector", "device_extent_or_cube_limits", "VkImageFormatProperties.maxExtent";
    CUBE_OFFER_CACHE: "image.create.cube_offer_cache", "observed_cube_limits", "vkGetPhysicalDeviceImageFormatProperties";
    MSAA_OFFER_CACHE: "image.create.msaa_offer_cache", "observed_sample_count_offer", "vkGetPhysicalDeviceImageFormatProperties";
    MUTABLE_FORMAT_LIST: "image.create.mutable_format_list", "-", "VkImageFormatListCreateInfo";
    SHARING_FAMILIES: "image.create.sharing_families", "-", "VkImageCreateInfo.sharingMode and queueFamilyIndexCount";
    MEMORY_REQUIREMENTS: "image.placement.memory_requirements", "-", "VkMemoryRequirements2 and VkMemoryDedicatedRequirements";
    DEVICE_LOCAL_TYPE: "image.placement.device_local_type", "image_create_failed", "VkMemoryRequirements.memoryTypeBits";
    DEDICATED_ROUTE: "image.placement.dedicated_route", "-", "VkMemoryDedicatedRequirements and allocation policy";
    DEDICATED_BUDGET: "image.placement.dedicated_budget", "image_create_failed", "maxMemoryAllocationCount and image budget";
    DEDICATED_ALLOCATION: "image.placement.dedicated_allocation", "image_create_failed", "vkAllocateMemory actual return";
    REUSE_BLOCK: "image.placement.reuse_block", "-", "VkMemoryRequirements and Block::carve";
    POOL_BUDGET: "image.placement.pool_budget", "image_create_failed", "maxMemoryAllocationCount and image budget";
    ALLOCATE_BLOCK: "image.placement.allocate_block", "image_create_failed", "vkAllocateMemory actual return";
    TRY_MINIMUM_BLOCK: "image.placement.try_minimum_block", "image_create_failed", "vkAllocateMemory actual return";
    FREE_TOTAL: "image.placement.free_total", "-", "free range list and VkMemoryRequirements.size";
    ALIGN_OVERFLOW: "image.placement.align_overflow", "-", "VkMemoryRequirements.alignment";
    EXTENT_OVERFLOW: "image.placement.extent_overflow", "-", "VkMemoryRequirements.size";
    RETAINED_PREFIX: "image.placement.retained_prefix", "-", "native free range list";
    RETAINED_SUFFIX: "image.placement.retained_suffix", "-", "native free range list";
    D32_DEVICE_RANGE: "image.create.d32_device_range", "image_refill_depth_range", "VK_EXT_depth_range_unrestricted and Vulkan Copy Commands";
    DEVICE_SOURCE_ROUTE: "image.create.device_source_route", "current_image_writer_bytes", "Arena and linear_device_copies";
    OUTSIDE_MIPS: "image.create.outside_mips", "-", "T# BASE_LEVEL/LAST_LEVEL and saved upload interval";
    PARTIAL_VALUE_EXCLUSIONS: "image.create.partial_value_exclusions", "-", "sparse::units::LevelMask";
    START_PATTERN: "image.create.start_pattern", "-", "createinfo::start_pattern";
    CLEAR_QUEUE: "image.create.clear_queue", "image_depth_clear_queue", "Vulkan Queue operation support for depth/stencil clear";
    COLOR_PATTERN_VALUE: "image.create.color_pattern_value", "-", "VkClearColorValue";
    COMPRESSED_PATTERN: "image.create.compressed_pattern", "image_guest_format", "Vulkan format texel block size and actual resident cells";
    STAGE_ALLOCATION: "image.create.stage_allocation", "image_upload_failed", "Ctx::host_buffer actual return";
    DEVICE_STAGING_COPY: "image.create.device_staging_copy", "-", "Vulkan vkCmdCopyBufferToImage and device-produced bytes";
    MSAA_START_HOLE: "image.create.msaa_start_hole", "-", "Plan.start_hole";
    MSAA_VOIDED_SOURCE: "image.create.msaa_voided_source", "-", "native voided range and Arena";
    MSAA_DEVICE_SOURCE: "image.create.msaa_device_source", "-", "device_layers_msaa";
    MSAA_HOST_STAGING: "image.create.msaa_host_staging", "image_upload_failed", "Ctx::host_buffer actual return";
    MSAA_PATTERN: "image.create.msaa_pattern", "-", "Vulkan VkClearColorValue and format";
    PLANE_RANGE: "image.depth.restore.plane_range", "-", "PlaneLayout::layer_range";
    DEPTH_PATTERN: "image.depth.restore.depth_pattern", "-", "VK_EXT_sample_locations and native depth_pattern_check";
    METADATA_ROUTE: "image.depth.restore.metadata_route", "-", "AMD AddrLib HTile and native htile_regions";
    METADATA_RECT_SOURCE: "image.depth.restore.metadata_rect_source", "-", "native TileSource";
    RAW_SOURCE_CHECK: "image.depth.restore.raw_source_check", "-", "native Arena at command time";
    STAGED_WORD_GEOMETRY: "image.depth.restore.staged_word_geometry", "-", "native msaaimg::plane_stride/plane_words";
    RAW_SIZE_OR_ALLOC: "image.depth.restore.raw_size_or_alloc", "-", "checked byte extent and try_reserve_exact return";
    DEPTH_CONTENTS_MUTATION: "image.depth.restore.depth_contents_mutation", "-", "native DepthContents";
    COMPUTE_QUEUE: "image.depth.restore.compute_queue", "image_gpu_written_range", "VkQueueFamilyProperties.queueFlags";
    DEVICE_BUFFER_ALLOCATION: "image.depth.restore.device_buffer_allocation", "image_upload_failed", "Vulkan buffer memory actual return";
    SOURCE_ADDRESS: "image.depth.restore.source_address", "image_gpu_written_range", "checked_add and buffer device addresses";
    CMD_STATE: "image.depth.restore.cmd_state", "-", "Recorder::failed";
    DETILE_RECORD: "image.depth.restore.detile_record", "-", "gpudetile::record actual return";
    RECORD_DEVICE_DRAWS: "image.depth.restore.record_device_draws", "-", "depth_restore::record_depth_draws actual return";
    NO_JOBS: "image.depth.restore.no_jobs", "-", "native sample restore batch";
    GRAPHICS_QUEUE: "image.depth.restore.graphics_queue", "image_depth_restore_graphics_queue", "VkQueueFamilyProperties.queueFlags";
    HELD_SAMPLE_PIPELINE: "image.depth.restore.held_sample_pipeline", "image_depth_restore_pipeline_unavailable", "native Pipelines and sample-location offer";
    HELD_IMAGE: "image.depth.restore.held_image", "image_msaa_depth", "native active surface map";
    SAMPLE_OFFSETS: "image.depth.restore.sample_offsets", "image_upload_failed", "checked offsets and byte lengths";
    DEPTH_READABLE_BYTES: "image.depth.restore.depth_readable_bytes", "-", "Vulkan Formats and native draw plan";
    MSAA_STAGE: "image.depth.restore.msaa_stage", "image_upload_failed", "msaa_stage actual return";
    UINT_SCRATCH: "image.depth.restore.uint_scratch", "-", "Vulkan maintenance8 and scratch restrictions";
    RECORD_HELD_SAMPLES: "image.depth.restore.record_held_samples", "-", "native restore record actual return";
}

// Skip only after identifying the specific missing input. A driver result can
// be reported from an attempted call, but it cannot be inferred from its inputs.
pub(crate) fn blocked(v: &mut Visits, rules: &[Rule], missing: &'static str) {
    for &rule in rules {
        v.check(rule, 0, Outcome::Unresolved(missing), None, None);
    }
}

pub(crate) fn exact(v: &mut Visits, rule: Rule, pass: bool, operand: Option<u64>) {
    v.check(rule, 0, Outcome::Exact(pass), operand, None);
}

pub(crate) fn route(v: &mut Visits, rule: Rule, taken: bool, route: &'static str, operand: Option<u64>) {
    v.check(rule, 0, Outcome::Selector { taken, route }, operand, None);
}

pub(crate) fn boolean_domain(plain: bool, alternative: bool) -> Outcome {
    Outcome::Finite { encodings: 2, pass_bits: u64::from(plain) | (u64::from(alternative) << 1) }
}

pub(crate) const PLACEMENT_RULES: &[Rule] = &[
    MEMORY_REQUIREMENTS, DEVICE_LOCAL_TYPE, DEDICATED_ROUTE, DEDICATED_BUDGET,
    DEDICATED_ALLOCATION, REUSE_BLOCK, POOL_BUDGET, ALLOCATE_BLOCK, TRY_MINIMUM_BLOCK,
    FREE_TOTAL, ALIGN_OVERFLOW, EXTENT_OVERFLOW, RETAINED_PREFIX, RETAINED_SUFFIX,
];

pub(crate) const HELD_AFTER_QUEUE: &[Rule] = &[
    HELD_SAMPLE_PIPELINE, HELD_IMAGE, SAMPLE_OFFSETS, DEPTH_READABLE_BYTES, MSAA_STAGE, UINT_SCRATCH, RECORD_HELD_SAMPLES,
];

pub(crate) const HELD_RECORD: &[Rule] = &[
    DEPTH_READABLE_BYTES, MSAA_STAGE, UINT_SCRATCH, RECORD_HELD_SAMPLES,
];

#[cfg(test)]
pub(crate) fn outcomes<D: crate::gpu::native_frame::images::ImageDiagnostics>(
    diagnostics: &D, rule: Rule,
) -> Vec<Outcome> {
    let mut outcomes = Vec::new();
    diagnostics.what_if(|visits| {
        outcomes.extend(visits.items.iter().filter(|visit| visit.rule == rule).map(|visit| visit.outcome));
    });
    outcomes
}
