//! Replay-only stand-ins for image creation, placement, and depth restoration.

use super::{Rule, Visits};
use super::super::Outcome;
use ash::vk;
use crate::gpu::native_frame::images::{CreateProof, PlacementProof, RestoreProof};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Predicate(Producer);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Producer {
    Create,
    Placement,
    Restore,
}

impl From<CreateProof> for Predicate {
    fn from(_: CreateProof) -> Self { Self(Producer::Create) }
}
impl From<PlacementProof> for Predicate {
    fn from(_: PlacementProof) -> Self { Self(Producer::Placement) }
}
impl From<RestoreProof> for Predicate {
    fn from(_: RestoreProof) -> Self { Self(Producer::Restore) }
}

#[cfg_attr(test, track_caller)]
pub(crate) fn native(v: &mut Visits, proof: impl Into<Predicate>, rule: Rule, part: u8, outcome: Outcome,
    value: Option<u64>, reason: Option<&'static str>,
) {
    let predicate = proof.into();
    if predicate.0 == Producer::Restore {
        // Depth restore reports still describe operands and blockers. Only
        // the sealed producer can give them decisive-branch credit.
        v.check(rule, part, outcome, value, reason);
        return;
    }
    #[cfg(test)]
    {
        let source = match predicate.0 {
            Producer::Create => CreateProof::SOURCE,
            Producer::Placement => PlacementProof::SOURCE,
            Producer::Restore => RestoreProof::SOURCE,
        };
        // Protect the audit even when a fixture is a Rust child module with
        // access to its parent's private token constructor.
        if std::panic::Location::caller().file() != source {
            v.check(rule, part, outcome, value, reason);
            return;
        }
    }
    v.items.push(super::Visit {
        origin: v.owner.map_or(super::Origin::Frame, super::Origin::Command),
        rule, part, outcome, value, reason, predicate: Some(predicate), native: None,
    });
}

/// This cache belongs to a single diagnostic image store on the selected
/// physical device. A failed operational query may be retried on a later visit.
#[derive(Default)]
pub(super) struct ImageOffers {
    features: HashMap<vk::Format, vk::FormatFeatureFlags>,
    images: HashMap<ImageOfferKey, Option<vk::ImageFormatProperties>>,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(crate) struct ImageOfferKey {
    pub format: vk::Format,
    pub kind: vk::ImageType,
    pub usage: vk::ImageUsageFlags,
    pub flags: vk::ImageCreateFlags,
    pub twin: Option<vk::Format>,
}

pub(crate) fn cached_features(v: &mut Visits, format: vk::Format,
    query: impl FnOnce() -> Option<vk::FormatFeatureFlags>,
) -> Option<vk::FormatFeatureFlags> {
    if let Some(&features) = v.offers.features.get(&format) {
        return Some(features);
    }
    let features = query()?;
    v.offers.features.insert(format, features);
    Some(features)
}

pub(crate) fn cached_image_offer(
    v: &mut Visits, key: ImageOfferKey, query: impl FnOnce() -> Result<vk::ImageFormatProperties, vk::Result>,
) -> Result<Option<vk::ImageFormatProperties>, vk::Result> {
    use std::collections::hash_map::Entry;
    match v.offers.images.entry(key) {
        Entry::Occupied(entry) => Ok(*entry.get()),
        Entry::Vacant(entry) => {
            let offer = match query() {
                Ok(properties) => Some(properties),
                Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => None,
                Err(why) => return Err(why),
            };
            entry.insert(offer);
            Ok(offer)
        }
    }
}


#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Set {
    /// Ordered alternatives. The least significant bit is the first alternative.
    Encodings { domain: &'static str, count: u8, passing: u64 },
    /// Complete unsigned integer interval with one inclusive upper threshold.
    AtMost { field: &'static str, max: u64, limit: Option<u64> },
    /// Complete mask domain, with the device-report mask fixed.
    Intersects { field: &'static str, possible: u32, required: u32 },
    /// A complete partition expressed in the operands of the owning predicate.
    Relation { domain: &'static str, pass: &'static str, fail: &'static str },
}

impl Set {
    fn classes(self) -> (bool, bool) {
        match self {
            Self::Encodings { count, passing, .. } => {
                let mask = u64::MAX >> (64 - count);
                (passing != 0, passing != mask)
            }
            Self::AtMost { max, limit, .. } => (limit.is_some(), limit.is_none_or(|n| n < max)),
            Self::Intersects { possible, required, .. } => (possible & required != 0, true),
            Self::Relation { pass, fail, .. } => (pass != "empty", fail != "empty"),
        }
    }

    pub(in crate::gpu::native_frame::issue::allwhy) fn has_failures(self) -> bool {
        self.classes().1
    }

    pub(in crate::gpu::native_frame::issue::allwhy) fn template(self, actual: Option<bool>, reason: &str) -> String {
        let (pass, fail) = self.classes();
        let label = match (pass, fail) {
            (true, true) => "DEPENDS",
            (true, false) => "PASSES-FOR-ALL",
            (false, true) => "FAILS-FOR-ALL",
            (false, false) => "UNRESOLVED",
        };
        let detail = match self {
            Self::Encodings { domain, count, passing } => {
                let failing = (u64::MAX >> (64 - count)) & !passing;
                format!("domain={domain} encodings={count} pass_bits={passing:#x} fail_bits={failing:#x}")
            }
            Self::AtMost { field, max, limit } => {
                let passing = limit.map_or_else(|| "empty".into(), |n| format!("0..={}", n.min(max)));
                let failing = match limit {
                    None => format!("0..={max}"),
                    Some(n) if n < max => format!("{}..={max}", n + 1),
                    Some(_) => "empty".into(),
                };
                format!("domain={field}:0..={max} pass={passing} fail={failing}")
            }
            Self::Intersects { field, possible, required } =>
                format!("domain={field}:submasks({possible:#x}) pass=mask&{required:#x}!=0 fail=mask&{required:#x}==0"),
            Self::Relation { domain, pass, fail } => format!("domain={domain} pass={pass} fail={fail}"),
        };
        let actual = match actual { None => "absent", Some(true) => "pass", Some(false) => "fail" };
        format!("mode=OVER-VALUES outcome={label} {detail} actual={actual} coverage=exact_partition reason={reason}")
    }
}

#[cfg_attr(test, track_caller)]
pub(crate) fn values(v: &mut Visits, proof: impl Into<Predicate>, rule: Rule, part: u8, set: Set, actual: Option<bool>, operand: Option<u64>) {
    native(v, proof, rule, part, Outcome::ImageValues { set, actual }, operand, None);
}

#[cfg_attr(test, track_caller)]
pub(crate) fn partition(v: &mut Visits, proof: impl Into<Predicate>, rule: Rule, part: u8, domain: &'static str, pass: &'static str,
    fail: &'static str, actual: bool, operand: Option<u64>,
) {
    values(v, proof, rule, part, Set::Relation { domain, pass, fail }, Some(actual), operand);
}

#[cfg_attr(test, track_caller)]
pub(crate) fn threshold(v: &mut Visits, proof: impl Into<Predicate>, rule: Rule, part: u8, field: &'static str, max: u64, limit: Option<u64>, actual: u64) {
    values(v, proof, rule, part, Set::AtMost { field, max, limit }, Some(limit.is_some_and(|n| actual <= n)), Some(actual));
}

#[cfg_attr(test, track_caller)]
pub(crate) fn assumed(v: &mut Visits, marker: impl Into<Predicate>, rule: Rule, part: u8, proof: &'static str, pass: bool, operand: Option<u64>,
    reason: Option<&'static str>,
) {
    native(v, marker, rule, part, Outcome::Assumed { pass, proof }, operand, reason);
}

/// Only a supplied or attempted operation gives a driver/recorder result.
/// A missing proof never fabricates a handle, an allocation, or an API result.
#[cfg_attr(test, track_caller)]
pub(crate) fn attempt(v: &mut Visits, marker: impl Into<Predicate>, rule: Rule, part: u8, proof: &'static str, actual: Option<bool>, operand: Option<u64>,
    reason: Option<&'static str>,
) {
    match actual {
        Some(pass) => assumed(v, marker, rule, part, proof, pass, operand, reason),
        None => v.check(rule, part, Outcome::Unresolved(proof), operand, reason),
    }
}

#[cfg_attr(test, track_caller)]
pub(crate) fn tainted(v: &mut Visits, marker: impl Into<Predicate>, rule: Rule, part: u8, source: &'static str, pass: bool, operand: u64,
    reason: Option<&'static str>,
) {
    native(v, marker, rule, part, Outcome::ImageTainted { source, pass }, Some(operand), reason);
}

pub(crate) fn na(v: &mut Visits, rules: &[Rule], selector: &'static str) {
    for &rule in rules {
        v.check(rule, 0, Outcome::NotApplicable(selector), None, None);
    }
}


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

pub(crate) const PLACEMENT_RULES: &[Rule] = &[
    MEMORY_REQUIREMENTS, DEVICE_LOCAL_TYPE, DEDICATED_ROUTE, DEDICATED_BUDGET,
    DEDICATED_ALLOCATION, REUSE_BLOCK, POOL_BUDGET, ALLOCATE_BLOCK, TRY_MINIMUM_BLOCK,
    FREE_TOTAL, ALIGN_OVERFLOW, EXTENT_OVERFLOW, RETAINED_PREFIX, RETAINED_SUFFIX,
];

#[cfg(test)]
pub(crate) fn outcomes<D: crate::gpu::native_frame::images::ImageDiagnostics>(
    diagnostics: &D, rule: Rule,
) -> Vec<Outcome> {
    observations(diagnostics, rule).into_iter().map(|(outcome, _, _)| outcome).collect()
}

#[cfg(test)]
pub(crate) fn observations<D: crate::gpu::native_frame::images::ImageDiagnostics>(
    diagnostics: &D, rule: Rule,
) -> Vec<(Outcome, Option<u64>, Option<&'static str>)> {
    let mut observations = Vec::new();
    diagnostics.what_if(|visits| {
        observations.extend(visits.items.iter().filter(|visit| visit.rule == rule)
            .map(|visit| (visit.outcome, visit.value, visit.reason)));
    });
    observations
}

#[cfg(test)]
#[track_caller]
pub(crate) fn assert_attempt<D: crate::gpu::native_frame::images::ImageDiagnostics>(
    diagnostics: &D, rule: Rule, passed: bool, operand: Option<u64>, reason: Option<&'static str>,
) {
    let observed = observations(diagnostics, rule);
    assert!(observed.iter().any(|&(outcome, value, named)|
        matches!(outcome, Outcome::Assumed { pass, .. } if pass == passed) && value == operand && named == reason),
        "{} expected pass={passed}, operand={operand:?}, reason={reason:?}: {observed:?}", rule.id);
}

#[cfg(test)]
pub(crate) struct Witnesses {
    visits: Visits,
    sealed: Vec<rdna::seal::WitnessBatch>,
    residuals: std::collections::BTreeMap<Rule, &'static str>,
}

#[cfg(test)]
fn observed_pass(mode: &str, outcome: Outcome) -> Option<bool> {
    match (mode, outcome) {
        ("P", Outcome::Assumed { pass, .. })
        | ("T", Outcome::ImageTainted { pass, .. })
        | ("V", Outcome::ImageValues { actual: Some(pass), .. }) => Some(pass),
        _ => None,
    }
}

#[cfg(test)]
impl Witnesses {
    fn new() -> Self { Self { visits: Visits::default(), sealed: Vec::new(), residuals: Default::default() } }

    pub(crate) fn producer<D: crate::gpu::native_frame::images::ImageDiagnostics>(&mut self, diagnostics: &D) {
        diagnostics.what_if(|v| {
            self.visits.items.append(&mut v.items);
            let sealed = v.take_sealed();
            if sealed.events().count() != 0 { self.sealed.push(sealed); }
        });
    }

    pub(crate) fn residual(&mut self, rule: Rule, missing: &'static str) {
        self.residuals.insert(rule, missing);
    }

    fn sides(&self, rule: Rule, mode: &str, expected: Predicate, part: Option<u8>) -> [bool; 2] {
        let mut have = [false; 2];
        for v in self.visits.items.iter().filter(|v| v.rule == rule && part.is_none_or(|p| p == v.part)) {
            if v.predicate == Some(expected) {
                if let Some(pass) = observed_pass(mode, v.outcome) {
                    have[usize::from(pass)] = true;
                }
            }
        }
        have
    }
}

#[cfg(test)]
#[test]
fn wifimg_create_catalogue_rejects_unmarked_pass_and_fail() {
    let mut witnesses = Witnesses::new();
    for pass in [true, false] {
        witnesses.visits.check(FORMAT_OFFER, 0, Outcome::Assumed { pass, proof: "scripted" }, None, None);
        native(&mut witnesses.visits, Predicate(Producer::Create), FORMAT_OFFER, 0,
            Outcome::Assumed { pass, proof: "scripted" }, None, None);
    }
    assert_eq!(witnesses.sides(FORMAT_OFFER, "P", Predicate(Producer::Create), None), [false, false]);
}

#[cfg(test)]
#[test]
fn wifimg_create_catalogue_witness_audit() {
    let owned = [
        FORMAT_OFFER, CUBE_EXTENT_SELECTOR, CUBE_OFFER_CACHE, MSAA_OFFER_CACHE, MUTABLE_FORMAT_LIST,
        SHARING_FAMILIES, MEMORY_REQUIREMENTS, DEVICE_LOCAL_TYPE, DEDICATED_ROUTE, DEDICATED_BUDGET,
        DEDICATED_ALLOCATION, REUSE_BLOCK, POOL_BUDGET, ALLOCATE_BLOCK, TRY_MINIMUM_BLOCK, FREE_TOTAL,
        ALIGN_OVERFLOW, EXTENT_OVERFLOW, RETAINED_PREFIX, RETAINED_SUFFIX, D32_DEVICE_RANGE,
        DEVICE_SOURCE_ROUTE, OUTSIDE_MIPS, PARTIAL_VALUE_EXCLUSIONS, START_PATTERN, CLEAR_QUEUE,
        COLOR_PATTERN_VALUE, COMPRESSED_PATTERN, STAGE_ALLOCATION, DEVICE_STAGING_COPY, MSAA_START_HOLE,
        MSAA_VOIDED_SOURCE, MSAA_DEVICE_SOURCE, MSAA_HOST_STAGING, MSAA_PATTERN, PLANE_RANGE,
        DEPTH_PATTERN, METADATA_ROUTE, METADATA_RECT_SOURCE, RAW_SOURCE_CHECK, STAGED_WORD_GEOMETRY,
        RAW_SIZE_OR_ALLOC, DEPTH_CONTENTS_MUTATION, COMPUTE_QUEUE, DEVICE_BUFFER_ALLOCATION,
        SOURCE_ADDRESS, CMD_STATE, DETILE_RECORD, RECORD_DEVICE_DRAWS, NO_JOBS, GRAPHICS_QUEUE,
        HELD_SAMPLE_PIPELINE, HELD_IMAGE, SAMPLE_OFFSETS, DEPTH_READABLE_BYTES, MSAA_STAGE, UINT_SCRATCH,
        RECORD_HELD_SAMPLES,
    ];
    let declared: std::collections::BTreeSet<_> = owned.iter().map(|rule| rule.id).collect();
    assert_eq!(declared.len(), 58);
    let mut witnesses = Witnesses::new();
    let _device = crate::mem::test_state::DEVICE.lock();
    if let Err(why) = crate::gpu::vk::init() {
        eprintln!("image witness Vulkan device unavailable: {why}");
    }
    crate::gpu::native_frame::images::wifimg_create_witnesses(&mut witnesses);
    crate::gpu::native_frame::images::depth_restore::wifimg_depth_witnesses(&mut witnesses);
    let sealed_rows = [super::HOST_STAGING_ROW, super::MSAA_HOST_STAGING_ROW, super::DEVICE_STAGE_ROW,
        super::DEPTH_DETILE_ROW, super::DEPTH_COMPUTE_ROW, super::DEPTH_EMPTY_ROW,
        super::CREATE_IMAGE_ROW, super::BIND_IMAGE_ROW, super::DEDICATED_ALLOC_ROW,
        super::BLOCK_ALLOC_ROW, super::BLOCK_RETRY_ROW];
    let catalogue = crate::seal_audit::catalogues::Catalogue::in_tree(crate::seal_audit::catalogues::runtime_path(), "wifimg").unwrap();
    let rows = catalogue.catalogue_rows().unwrap();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter().filter(|e| sealed_rows.contains(&e.row)).collect();
    assert_eq!(rows.iter().filter(|r| sealed_rows.contains(&r.key)).count(), sealed_rows.len());
    assert_eq!(entries.len(), 2 * sealed_rows.len());
    let sealed_audit = crate::seal_audit::verify(rows, &entries, &witnesses.sealed,
        crate::seal_audit::AuditMode::UNIT, &crate::seal_audit::Proofs::default()).unwrap();
    // The fixtures also exercise other images and restore paths. Keep their
    // events keyed to their own catalogue rows. Enforce this fixture's original
    // obligations here and let the shared audit judge the rest.
    let mut missing: Vec<_> = sealed_audit.missing().iter().filter(|line| {
        sealed_rows.iter().any(|row| line.starts_with(&format!(
            "wifimg | {} | {} | part={} | prerequisite={} |", row.owner, row.check, row.part, row.prerequisite)))
    }).cloned().collect();
    let mut seen = std::collections::BTreeSet::new();
    for row in super::CATALOGUE.lines().skip(1) {
        let columns: Vec<_> = row.split('\t').collect();
        let [owner, id, parts, _, mode, authority] = columns.as_slice() else {
            panic!("malformed catalogue row {row}");
        };
        let Some(&rule) = owned.iter().find(|rule| &rule.id == id) else { continue };
        assert!(seen.insert(*id), "duplicate owned check {id}");
        if sealed_rows.iter().any(|row| row.check == *id) || owner.starts_with("images/depth_restore.rs::") { continue; }
        let expected = if owner.starts_with("images/create.rs::") { Predicate(Producer::Create) }
            else if owner.starts_with("images/memplace.rs::") { Predicate(Producer::Placement) }
            else if owner.starts_with("images/depth_restore.rs::") { Predicate(Producer::Restore) }
            else {
                missing.push(format!("{id}: unexpected owner {owner}"));
                continue;
            };
        if authority.is_empty() || rule.source.is_empty() {
            missing.push(format!("{id}: missing primary source"));
        }
        if witnesses.visits.items.iter().any(|v| v.rule == rule && observed_pass(mode, v.outcome).is_some()
            && v.predicate != Some(expected)) {
            missing.push(format!("{id}: decisive visit without the owner's native predicate"));
        }
        let mut covered = true;
        for part in parts.split('|').map(|p| p.parse::<u8>().unwrap()) {
            let at = witnesses.sides(rule, mode, expected, Some(part));
            // On a 64-bit host every u64 length converts to usize. The
            // following reserve predicate is still tested on both sides.
            let required = if rule == RAW_SIZE_OR_ALLOC && part == 0 && usize::BITS == u64::BITS {
                [false, true]
            } else {
                [true, true]
            };
            covered &= at == required;
        }
        if covered && witnesses.sides(rule, mode, expected, None) == [true, true] {
            println!("WIFIMG5A_ROW\t{id}\thandled\t{id}");
        } else if let Some(reason) = witnesses.residuals.get(&rule) {
            println!("WIFIMG5A_ROW\t{id}\trefused\t{reason}");
        } else {
            missing.push(format!("{id}: missing {mode} native predicate pass/fail or part witness"));
        }
    }
    missing.extend(declared.difference(&seen).map(|id| format!("{id}: absent from catalogue")));
    assert!(missing.is_empty(), "image stand-in witness audit:\n{}", missing.join("\n"));
}
