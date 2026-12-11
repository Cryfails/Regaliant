//! Input provenance for the native decisions catalogued by the draw survey.

use super::{DrawVisit, vk};
use rdna::seal::{Evaluation, On, Provenance, RowKey};

const fn row(
    owner: &'static str,
    check: &'static str,
    part: &'static str,
    prerequisite: &'static str,
) -> RowKey<'static> {
    RowKey {
        family: "wifdraw",
        owner,
        check,
        part,
        prerequisite,
    }
}

const STATE_DESCENDANT: &str = "draw state descendant with proved register and route inputs";

pub(super) const BLEND_EQUATION: RowKey<'static> = row(
    "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::blend_equation",
    "draw.state.blend_equation",
    "occurrence",
    STATE_DESCENDANT,
);
pub(super) const BLEND_OFFER: RowKey<'static> = row(
    "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::blend_offer",
    "draw.state.blend_offer",
    "occurrence",
    STATE_DESCENDANT,
);
pub(super) const PIXEL_EXECUTION: RowKey<'static> = row(
    "draw/survey.rs::observe_stages => targets.rs::ps_draw_of_check",
    "draw.state.pixel_execution",
    "occurrence",
    "decoded draw targets",
);
pub(super) const INDEX_BINDING: RowKey<'static> = row(
    "draw/survey.rs::what_if_index_range => draw.rs::index_binding_proof_check",
    "draw.index.exact_device_binding",
    "predicate part",
    "placed range or sized index offer",
);
pub(super) const INDEX_BACKING: RowKey<'static> = row(
    "draw/survey.rs::what_if_indirect => draw.rs::indirect_index_backing",
    "draw.index.indirect_backing_count",
    "predicate part",
    "nonzero indexed indirect count",
);
pub(super) const RANGE_SHAPE: RowKey<'static> = row(
    "draw/survey.rs::observe_range/what_if_range => draw.rs::draw_range_shape",
    "draw.range.shape",
    "predicate part",
    "index, argument or count span",
);
pub(super) const RANGE_PLACEMENT: RowKey<'static> = row(
    "draw/survey.rs::observe_range/what_if_range => draw.rs::draw_range_placement",
    "draw.range.placement",
    "predicate part",
    "available range and placement",
);
pub(super) const RANGE_VERSION: RowKey<'static> = row(
    "draw/survey.rs::observe_range/what_if_range => draw.rs::place_save_hole_check",
    "draw.range.saved_version",
    "predicate part",
    "range and submission",
);
pub(super) const STAGE_VERSION: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::stage_save_hole_check",
    "draw.stage.input_version",
    "predicate part",
    "versioned stage read range",
);

pub(super) fn exact<'a>(
    visit: &'a mut DrawVisit<'_>,
    row: RowKey<'static>,
    class: &'static str,
    facts: &'static str,
    offer: u64,
) -> Option<Evaluation<'a, On>> {
    visit.evaluation(
        row,
        "observed",
        class,
        Provenance::Exact { facts },
        offer,
        row.check,
    )
}

pub(super) fn blend_equation<'a>(
    visit: &'a mut DrawVisit<'_>,
    slot: usize,
) -> Option<Evaluation<'a, On>> {
    exact(
        visit,
        BLEND_EQUATION,
        super::LOGIC_BLEND_SLOTS[slot],
        "CB_BLENDn_CONTROL for active non-bypassed color slot",
        0,
    )
}

pub(super) fn blend_offer<'a>(
    visit: &'a mut DrawVisit<'_>,
    slot: usize,
    format: vk::Format,
    offered: bool,
) -> Option<Evaluation<'a, On>> {
    let offer = (u64::from(format.as_raw() as u32) << 1) | u64::from(offered);
    exact(
        visit,
        BLEND_OFFER,
        super::LOGIC_BLEND_SLOTS[slot],
        "COLOR_ATTACHMENT_BLEND for the bound format",
        offer,
    )
}

pub(super) fn pixel_execution<'a>(
    visit: &'a mut DrawVisit<'_>,
    early_and_late: bool,
) -> Option<Evaluation<'a, On>> {
    exact(
        visit,
        PIXEL_EXECUTION,
        "invoked_draw",
        "native shader memory-write fact and decoded draw state",
        u64::from(early_and_late),
    )
}

pub(super) fn index_binding<'a>(
    visit: &'a mut DrawVisit<'_>,
    sized: bool,
) -> Option<Evaluation<'a, On>> {
    let class = if sized {
        "sized_index_binding"
    } else {
        "whole_backing_binding"
    };
    exact(
        visit,
        INDEX_BINDING,
        class,
        "reported sized-index offer and actual placed index range",
        u64::from(sized),
    )
}

pub(super) const PROGRAM_BINDINGS: RowKey<'static> = row(
    "draw/survey.rs::observe_bound_program => draw.rs::program_binding_check",
    "draw.program.stage_bindings",
    "predicate part",
    "actual program and stage items",
);

pub(super) const PROGRAM_MRT: RowKey<'static> = row(
    "draw/survey.rs::observe_bound_program => draw.rs::program_mrt_classes",
    "draw.program.mrt_classes",
    "predicate part",
    "pixel enabled, native export class and target formats",
);

pub(super) const BUFFER_DESCRIPTOR: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::StageIo::buffer_decision",
    "draw.stage.buffer_descriptor",
    "predicate part",
    "decoded buffer, address or formatted binding",
);

pub(super) const IMAGE_DESCRIPTOR: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::StageIo::image_descriptor",
    "draw.stage.image_descriptor",
    "predicate part",
    "texture or storage-image binding",
);

pub(super) const TABLE_DESCRIPTOR: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::table_check",
    "draw.stage.table_descriptor",
    "predicate part",
    "image table binding",
);

pub(super) const SAMPLER_DESCRIPTOR: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items/observe_samplers => draw.rs::sampler_check",
    "draw.stage.sampler_descriptor",
    "predicate part",
    "sampler or comparison sampler binding",
);

pub(super) const INSTANCE_LOCATION: RowKey<'static> = row(
    "draw/survey.rs::observe_stages => draw.rs::instance_location",
    "draw.stage.instance_location",
    "predicate part",
    "draw form, prepared vertex program and available matching packet location",
);

pub(super) const PIXEL_INVOCATION: RowKey<'static> = row(
    "draw/survey.rs::observe_stages => targets.rs::pixel_invocation_check",
    "draw.stage.pixel_invocation",
    "predicate part",
    "pixel stage and target state available",
);

pub(super) const STAGE_ITEMS: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::items_check",
    "draw.stage.items",
    "predicate part",
    "stage invocation and strict inputs",
);

pub(super) fn resource<'a>(
    visit: Option<&'a mut DrawVisit<'_>>,
    row: RowKey<'static>,
    stage: &str,
) -> Option<Evaluation<'a, On>> {
    let class = match stage {
        "vertex" => "vertex_resource",
        "pixel" => "pixel_resource",
        _ => return None,
    };
    visit?.evaluation(
        row,
        "observed",
        class,
        Provenance::Exact {
            facts: "decoded descriptor for the bound stage resource",
        },
        0,
        row.check,
    )
}

pub(super) const RESOURCE_DESCENDANTS: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::items_check",
    "draw.stage.resource_descendants",
    "route/occurrence",
    "strict stage plans; input_version, items, buffer_descriptor, range placement and writer, buffer_image_sync, empty_buffer, image_descriptor, image_storage_stage, non_attachment_views, table_descriptor, image_table_extent, image_table_selection, sampler_descriptor, device_selection",
);

pub(super) const DEVICE_SELECTION: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::table_entry_admission",
    "draw.stage.device_selection",
    "predicate part",
    "device-selected descriptor and versioned operands",
);

pub(super) const BUFFER_IMAGE_SYNC: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => images/guestsync.rs::guest_sync_check",
    "draw.stage.buffer_image_sync",
    "vertex or pixel/resource occurrence",
    "applicable resource item",
);

/// The buffer read whose bytes an image of the store may own, decided on the store's exact facts.
pub(super) fn buffer_image_sync<'a>(visit: &'a mut DrawVisit<'_>, class: &'static str) -> Option<Evaluation<'a, On>> {
    exact(visit, BUFFER_IMAGE_SYNC, class, "buffer read range with the store's surfaces, the save's holes and the recorded writes", 0)
}

/// Any slot of the image table the shader may select: the slot holds no T# or one.
pub(super) fn device_selected_slot<'a>(visit: &'a mut DrawVisit<'_>, present: bool) -> Option<Evaluation<'a, On>> {
    let class = if present { "held_slot" } else { "empty_slot" };
    visit.evaluation(
        DEVICE_SELECTION,
        "varied_operand",
        class,
        Provenance::Varied {
            domain: "every slot of the bound image table: no T# in it, or a decoded T#",
            representative: class,
            preserved: "table, stage and the slot's own decoded T#",
        },
        0,
        DEVICE_SELECTION.check,
    )
}

pub(super) const EMPTY_BUFFER: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::DrawLane::empty_buffer",
    "draw.stage.empty_buffer",
    "vertex or pixel/resource occurrence",
    "applicable resource item",
);

pub(super) const STORAGE_STAGE: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::storage_stage_supported_check",
    "draw.stage.image_storage_stage",
    "vertex or pixel/resource occurrence",
    "applicable resource item",
);

pub(super) const TABLE_EXTENT: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => draw.rs::StageIo::table_extent_admission",
    "draw.stage.image_table_extent",
    "vertex or pixel/resource occurrence",
    "applicable resource item",
);

pub(super) const DRAW_STATE_DESCENDANTS: RowKey<'static> = row(
    "draw/survey.rs::observe_stages => draw.rs::draw_target_state",
    "draw.stage.draw_state_descendants",
    "route/occurrence",
    "proven draw registers and decoded targets; draw.state.* descendants below",
);

pub(super) const SAMPLER_USE: RowKey<'static> = row(
    "draw/survey.rs::observe_samplers => draw.rs::StageIo::sampler_use",
    "draw.program.sampler_view_use",
    "predicate part",
    "decoded sampler and identified view pair",
);

pub(super) const SAMPLER_SPEC: RowKey<'static> = row(
    "draw/survey.rs::observe_samplers => draw.rs::sampler_spec_check",
    "draw.program.sampler_compatible",
    "predicate part",
    "known sampler words and use",
);

pub(super) const STATE_DECODED: RowKey<'static> = row(
    "draw/survey.rs::observe_stages => draw.rs::state_of_faces_with",
    "draw.state.decoded",
    "occurrence",
    "decoded draw targets",
);

pub(super) const IMAGE_TABLE_INDEX: RowKey<'static> = row(
    "draw/survey.rs::observe_stage_items => rdna/translate/mod.rs::ImageTableIndex::below",
    "draw.stage.image_table_selection",
    "vertex or pixel/resource occurrence",
    "applicable texture-table resource; u32 byte offset >> 5 against the bound row length",
);

pub(super) const INDIRECT_SAVED_VERSION: RowKey<'static> = row(
    "draw/survey.rs::what_if_indirect => draw.rs::place_save_hole_check",
    "draw.indirect.record_saved_version",
    "u32 ordinal",
    "proved saved version for an addressable indirect record",
);
