//! Image and fence checks collected by the replay-only WhatIf policy.

#[path = "wifimg_fence.rs"] pub(crate) mod fence;

use super::{Outcome, Scope};
use crate::gpu::native_frame::compute::At;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

const CATALOGUE: &str = include_str!("../catalogue/wifimg.tsv");

#[derive(Default)]
struct Catalogue {
    parts: BTreeMap<&'static str, BTreeSet<u8>>,
    open: usize,
}

fn catalogue() -> &'static Catalogue {
    static CATALOG: OnceLock<Catalogue> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let mut catalogue = Catalogue::default();
        for line in CATALOGUE.lines().skip(1) {
            let mut fields = line.split('\t');
            fields.next().expect("wifimg catalogue owner");
            let id = fields.next().expect("wifimg catalogue check");
            let parts = fields.next().expect("wifimg catalogue parts");
            if id.starts_with("open:") {
                catalogue.open += 1;
            } else if id.starts_with("image.") {
                let known = catalogue.parts.entry(id).or_default();
                known.extend(parts.split('|').map(|p| p.parse::<u8>().expect("wifimg catalogue part")));
            }
        }
        catalogue
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Rule {
    pub id: &'static str,
    pub reason: &'static str,
    pub source: &'static str,
}

macro_rules! rules {
    ($($name:ident: $id:literal, $reason:expr, $source:literal;)*) => {
        $(pub(crate) const $name: Rule = Rule { id: $id, reason: $reason, source: $source };)*
    };
}

#[path = "wifimg_create.rs"] pub(crate) mod wifimg_create;

rules! {
    CREATE_FORMAT: "image.create.format", "image_format_usage_not_offered", "Vulkan VkImageCreateInfo-format and native images.format_table";
    CREATE_USAGE: "image.create.usage", "-", "Vulkan VkFormatProperties.optimalTilingFeatures and Offer::image_usage_refusal";
    CREATE_EXTENT: "image.create.extent", "image_over_limit", "Vulkan VkImageFormatProperties.maxExtent/maxArrayLayers and Offer::image_extent_fits";
    CREATE_CUBE: "image.create.cube", "image_cube_compatible_unsupported", "Vulkan VUID-VkImageCreateInfo-flags-00949 and VkImageFormatProperties";
    CREATE_MSAA: "image.create.msaa", "-", "Vulkan VUID-VkImageCreateInfo-samples-02257 and VkImageFormatProperties.sampleCounts";
    CREATE_CALL: "image.create.vk", "image_create_failed", "Vulkan vkCreateImage return";
    CREATE_MEMORY: "image.create.placement", "image_create_failed", "Vulkan VkMemoryRequirements and vkAllocateMemory";
    CREATE_BIND: "image.create.bind", "image_create_failed", "Vulkan vkBindImageMemory return";
    FILL_ROUTE: "image.fill.route", "-", "native create::fill saved/layout/voided source selection";
    FILL_BYTES: "image.fill.bytes", "-", "saved texture format and extent as queried by first_upload_range_masked";
    FILL_VALUE: "image.fill.value", "-", "Vulkan Copy Commands, depth/stencil aspects and texel block size";
    FILL_QUEUE: "image.fill.copy_queue", "-", "Vulkan Copy Commands, buffer-to-image depth/stencil queue requirements";
    FILL_STENCIL: "image.fill.stencil_source", "target_stencil", "Vulkan Depth/Stencil Aspect Copies, stencil plane is S8_UINT";
    FILL_RECORD: "image.fill.record", "image_upload_failed", "Vulkan command-buffer recording state; native Recorder::failed";
    FILL_MSAA: "image.fill.msaa", "-", "native create::fill_msaa and Vulkan vkCmdCopyBufferToImage sample-count constraints";
    DEPTH_SWIZZLE: "image.depth.raw_swizzle", "-", "AMD AddrLib Gfx10Lib::ValidateSwModeParams and Gfx10ZSwModeMask; Mesa gfx103 DB_Z_INFO.SW_MODE";
    DEPTH_MIPS: "image.depth.raw_mips", "image_depth_restore_msaa_mip_count", "AMD AddrLib Gfx10Lib::ValidateNonSwModeParams; Vulkan VUID-VkImageCreateInfo-samples-02257";
    DEPTH_SAMPLES: "image.depth.raw_samples", "image_msaa_samples_unsupported", "AMD AddrLib Gfx10Lib::ValidateNonSwModeParams; native raw_msaa_shape";
    DEPTH_REBIND: "image.depth.rebind", "-", "AMD DB_Z_INFO and DB_STENCIL_INFO; native DepthLayout::check_depth_rebind and check_stencil_rebind";
    DEPTH_PLANE: "image.depth.texture_plane", "-", "AMD RDNA2 ISA table 45; native texture_plane_range and check_stencil_read";
    DEPTH_IMPORT: "image.depth.import", "-", "Vulkan Depth/Stencil Aspect Copies and native planes::preflight_import";
    DEPTH_RESTORE_ROUTE: "image.depth.restore.route", "-", "native depth_restore::restore_saved_depth sample count and aspect selection";
    DEPTH_RESTORE_SETUP: "image.depth.restore.setup", "-", "Vulkan queue flags, dynamic sample locations and native utility pipeline cache";
    DEPTH_RESTORE_SOURCE: "image.depth.restore.source", "-", "native PlaneLayout and Arena saved/raw/device source at restore time";
    DEPTH_RESTORE_VALUE: "image.depth.restore.sample", "-", "Vulkan Formats, float to normalized fixed point; VK_KHR_maintenance8; VkPhysicalDeviceFloatControlsProperties";
    DEPTH_RESTORE_BATCH: "image.depth.restore.batch", "-", "native restore CPU/device/clear actual record result";
    REFILL_ROUTE: "image.refill.route", "-", "native refill ledger, stale cells and overwrite proof";
    REFILL_CELL: "image.refill.cell", "-", "native Entry::reach, guest writer/version and device detile offer";
    ALIAS_MARK: "image.alias.mark", "-", "Vulkan Memory Aliasing and residencyNonResidentStrict; native alias coverage";
    LEDGER_MOVE: "image.ledger.move", "-", "native image ledger cell/coverage and writer identity";
    SPARSE_ROUTE: "image.sparse.route", "-", "Vulkan Sparse Resources; vkGetPhysicalDeviceSparseImageFormatProperties and game PRT aperture";
    SPARSE_STAGE: "image.sparse.stage", "-", "Vulkan sparse image requirements, memory type and bind geometry";
    MAP_WORK: "image.sparse.map_work", "-", "native PendingMaps and replay mapchg generation/range contract";
    MAP_APPLY: "image.sparse.map_apply", "-", "Vulkan Copy Commands and sparse residency; native map work and depth remap";
    RING_HEADER: "image.fence.ring_header", "ring_header_unavailable", "rdna::translate::ring header format";
    RING_FITS: "image.fence.ring_fits", "ring_overflow", "rdna::translate::ring capacity and first overflow marker";
    RING_KIND: "image.fence.ring_kind", "ring_code_unknown", "rdna::translate::ring entry kind and code; native ring::code_name";
    RING_USE: "image.fence.use_proof", "-", "native resolver command-time marks and fenced USE entries";
    PICTURE_FENCE: "image.fence.picture_wait", "-", "Vulkan Fence Signaling and Waiting; native VkRecorder::submit_wait";
    PICTURE_DRAIN: "image.fence.picture_drain", "-", "native picture descriptor ring pending bit, append count and overflow";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Domain {
    /// Missing 16-bit normalized depth. Attachment conversion guarantees the endpoints.
    Unorm16Endpoints,
    /// Every 16-bit value is transported as an integer by the proved maintenance8 route.
    Unorm16IntegerCopy,
    FloatDepth { signed_zero: bool, denorm: bool },
    /// The stencil aspect is S8_UINT, and both Vulkan stencil routes cover all bits.
    Stencil8,
    /// The byte transport has no texel-value predicate. This says nothing about layout, type, or provenance.
    CopyBits { bytes_per_block: u8 },
}

impl Domain {
    pub(super) fn depends(self) -> bool {
        matches!(self, Self::Unorm16Endpoints | Self::FloatDepth { .. })
    }

    pub(super) fn template(self, reason: &str) -> String {
        let (outcome, domain, pass, fail) = match self {
            Self::Unorm16Endpoints => ("DEPENDS", "u16", "0,65535", "1..=65534"),
            Self::Unorm16IntegerCopy => ("PASSES-FOR-ALL", "u16", "0..=65535", "empty"),
            Self::Stencil8 => ("PASSES-FOR-ALL", "u8", "0..=255", "empty"),
            Self::CopyBits { bytes_per_block } => return format!(
                "mode=OVER-VALUES outcome=PASSES-FOR-ALL domain=texel_block_bits bits={} pass=all fail=empty guard=copy_reaches_value_predicate coverage=exact_partition reason={reason}",
                u32::from(bytes_per_block) * 8
            ),
            Self::FloatDepth { signed_zero, denorm } => {
                let lo = if denorm { "0x00000001" } else { "0x00800000" };
                let zero = if signed_zero { ",0x80000000" } else { "" };
                return format!(
                    "mode=OVER-VALUES outcome=DEPENDS domain=f32_bits pass=0,{lo}..=0x3f800000{zero} fail=complement coverage=exact_partition reason={reason}"
                );
            }
        };
        format!("mode=OVER-VALUES outcome={outcome} domain={domain} pass={pass} fail={fail} coverage=exact_partition reason={reason}")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    Frame,
    Command(At),
    Ring { queue: u32, seq: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Visit {
    origin: Origin,
    rule: Rule,
    part: u8,
    outcome: Outcome,
    value: Option<u64>,
    reason: Option<&'static str>,
    predicate: Option<wifimg_create::Predicate>,
    native: Option<fence::NativePredicate>,
}

#[derive(Default)]
pub(crate) struct Visits {
    owner: Option<At>,
    items: Vec<Visit>,
    offers: wifimg_create::ImageOffers,
    pub(in crate::gpu::native_frame) sparse_host_offer: crate::gpu::native_frame::images::sparse::make::ProbeMemo,
    pub(in crate::gpu::native_frame) replay_planes: crate::gpu::native_frame::images::sparse::feed::ReplayPlanes,
    pub(in crate::gpu::native_frame) stencil_modes: BTreeMap<(u32, u32, u32, u32), u64>,
}

impl Visits {
    pub(crate) fn set_owner(&mut self, at: Option<At>) { self.owner = at; }

    pub(crate) fn check(&mut self, rule: Rule, part: u8, outcome: Outcome, value: Option<u64>, reason: Option<&'static str>) {
        self.items.push(Visit {
            origin: self.owner.map_or(Origin::Frame, Origin::Command),
            rule, part, outcome, value, reason, predicate: None, native: None,
        });
    }

    pub(crate) fn native_check(&mut self, rule: Rule, part: u8, predicate: fence::Predicate,
        value: Option<u64>, reason: Option<&'static str>,
    ) {
        let origin = self.owner.map_or(Origin::Frame, Origin::Command);
        self.items.push(predicate.visit(origin, rule, part, value, reason));
    }

    pub(crate) fn native_ring(&mut self, queue: u32, seq: u32, rule: Rule, predicate: fence::Predicate,
        value: u64, reason: Option<&'static str>,
    ) {
        self.items.push(predicate.visit(Origin::Ring { queue, seq }, rule, 0, Some(value), reason));
    }

    pub(crate) fn result<T>(&mut self, rule: Rule, part: u8, result: &Result<T, &'static str>, value: Option<u64>) {
        self.check(rule, part, Outcome::Exact(result.is_ok()), value, result.as_ref().err().copied());
    }

    pub(crate) fn ring(&mut self, queue: u32, seq: u32, rule: Rule, outcome: Outcome, value: u64, reason: Option<&'static str>) {
        self.items.push(Visit { origin: Origin::Ring { queue, seq }, rule, part: 0, outcome, value: Some(value), reason, predicate: None, native: None });
    }

    pub(crate) fn drain_to(&mut self, scope: &mut Scope) {
        scope.image_visits.append(&mut self.items);
        self.owner = None;
    }
}

impl Scope {
    pub(crate) fn image_picture(&mut self, at: At, rule: Rule, part: u8, outcome: Outcome, value: Option<u64>, reason: Option<&'static str>) {
        self.named(at, super::Rule::Image(rule), part, outcome, value, reason);
    }

    pub(crate) fn native_image_picture(&mut self, at: At, rule: Rule, part: u8, predicate: fence::Predicate,
        value: Option<u64>, reason: Option<&'static str>,
    ) {
        self.image_visits.push(predicate.visit(Origin::Command(at), rule, part, value, reason));
    }

    pub(crate) fn image_ring(&mut self, command: Option<(u32, u32)>, rule: Rule, part: u8,
        outcome: Outcome, value: Option<u64>, reason: Option<&'static str>,
    ) {
        let origin = command.map_or(Origin::Frame, |(queue, seq)| Origin::Ring { queue, seq });
        self.image_visits.push(Visit { origin, rule, part, outcome, value, reason, predicate: None, native: None });
    }

    pub(crate) fn native_image_ring(&mut self, command: Option<(u32, u32)>, rule: Rule, part: u8,
        predicate: fence::Predicate, value: Option<u64>, reason: Option<&'static str>,
    ) {
        let origin = command.map_or(Origin::Frame, |(queue, seq)| Origin::Ring { queue, seq });
        self.image_visits.push(predicate.visit(origin, rule, part, value, reason));
    }

    pub(super) fn finish_image_visits(&mut self, frame: &super::Frame) {
        if self.image_visits.is_empty() { return; }
        let by_origin = frame.rows.iter().map(|row| ((row.at.queue, row.at.seq), row.at))
            .chain(self.packets.keys().map(|at| ((at.queue, at.seq), *at)))
            .collect::<BTreeMap<_, _>>();
        let mut unowned = Vec::new();
        for visit in std::mem::take(&mut self.image_visits) {
            let at = match visit.origin {
                Origin::Frame => None,
                Origin::Command(at) => Some(at),
                Origin::Ring { queue, seq } => by_origin.get(&(queue, u64::from(seq))).copied(),
            };
            if let Some(at) = at {
                self.checks.entry(at).or_default().push(super::Check {
                    rule: super::Rule::Image(visit.rule), part: visit.part, outcome: visit.outcome,
                    value: visit.value, reason: visit.reason, guard: Default::default(), image_native: visit.native, blockers: Vec::new(),
                    records: None, native: None, range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, native_copy_predicate: false,
                    #[cfg(test)]
                    native_predicate: false,
                });
            } else {
                unowned.push(visit);
            }
        }
        self.image_visits = unowned;
    }

    pub(super) fn report_image_visits(&self, text: &mut String) -> (usize, usize, usize) {
        use std::fmt::Write as _;
        let (mut exact, mut unresolved, mut open) = (0, 0, 0);
        let catalogue = catalogue();
        let mut visited = BTreeSet::new();
        let mut unmapped = BTreeSet::new();
        let mut visit = |rule: Rule, part| {
            if catalogue.parts.get(rule.id).is_some_and(|parts| parts.contains(&part)) {
                visited.insert((rule.id, part));
            } else {
                unmapped.insert((rule.id, part));
            }
        };
        for row in self.checks.values().flatten() {
            if let super::Rule::Image(rule) = row.rule { visit(rule, row.part); }
        }
        for (ordinal, visit) in self.image_visits.iter().enumerate() {
            let scope = match visit.origin {
                Origin::Ring { .. } => {
                    open += 1;
                    "unmatched_ring_command"
                }
                _ => "frame",
            };
            let reason = visit.reason.unwrap_or(visit.rule.reason);
            let template = super::template_for(visit.outcome, reason);
            let marker = if visit.native.is_some_and(fence::NativePredicate::is_decision) { " native_predicate=1" } else { "" };
            let branch = visit.native.map_or("", fence::NativePredicate::branch_suffix);
            let _ = writeln!(text, "frame_check={} scope={scope} origin={:?} part={} occurrence={ordinal} operand={:?} {template} source={:?}{marker}{branch}",
                visit.rule.id, visit.origin, visit.part, visit.value, visit.rule.source);
            if matches!(visit.outcome, Outcome::Unresolved(_)) { unresolved += 1; } else { exact += 1; }
        }
        for row in &self.image_visits { visit(row.rule, row.part); }
        let defined = catalogue.parts.values().map(BTreeSet::len).sum::<usize>();
        let _ = writeln!(text, "wifimg_catalogue defined_parts={defined} visited_parts={} uninstantiated_parts={} open_definitions={} unknown_parts={}",
            visited.len(), defined - visited.len(), catalogue.open, unmapped.len());
        for (rule, part) in unmapped {
            let _ = writeln!(text, "wifimg_catalogue_unknown check={rule} part={part}");
            open += 1;
        }
        open += catalogue.open;
        (exact, unresolved, open)
    }
}
