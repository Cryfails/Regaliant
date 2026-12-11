//! Unit inputs for the device-selection and buffer-image-sync rows (piece fixm3b3). Each case drives the production
//! decision with legal inputs under its own sealed evaluation: the exact or varied facts, then the ordered writer log's answer.

use super::*;
use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::{self as wifdraw_rows, indirect, stage_t};
use crate::gpu::native_frame::issue::seam::hole;
use survey_seal::{BUFFER_IMAGE_SYNC, DEVICE_SELECTION};

/// The slot the shader selects: no T# in it, a T# nothing unrun can have written, a T# a skipped command may have written.
fn device_selections(visit: &mut DrawVisit<'_>) {
    let cases = [
        (false, None, Err("unusable_in_prepare")),
        (true, None, Ok(())),
        (true, Some(hole::READ_BEFORE_WRITE), Err(hole::READ_BEFORE_WRITE)),
    ];
    for (present, unproven, expected) in cases {
        let mut evaluation = survey_seal::device_selected_slot(visit, present).unwrap();
        assert_eq!(admit_table_entry(&mut evaluation, present, unproven), expected);
    }
    let reads = [(crate::mem::GUEST_BASE, 16)];
    let mut inputs = Vec::new();
    indirect::with_fixture_view(|view, _| {
        for stage in ["vertex", "pixel"] {
            inputs.push(stage_t::expected_input(view, visit.at, DEVICE_SELECTION, stage, &reads));
            let provenance = stage_t::ordered_provenance_from(visit, view, survey::STAGE_DYNAMIC, &reads)
                .expect("an executed writer of the stage's descriptor bytes");
            for (present, unproven, expected) in cases {
                let mut evaluation = stage_t::ordered_decision(visit, DEVICE_SELECTION, stage, provenance.clone()).unwrap();
                assert_eq!(admit_table_entry(&mut evaluation, present, unproven), expected);
            }
        }
    });
    wifdraw_rows::push_unit_expected(inputs);
}

/// The buffer reader of image memory: empty, no surface met, the arena's bytes the newest, the image's the newest, a layer the
/// store cannot give, and a save hole no surface covers.
fn buffer_image_syncs(visit: &mut DrawVisit<'_>) {
    let reads = [(crate::mem::GUEST_BASE, 16)];
    let mut inputs = Vec::new();
    indirect::with_fixture_view(|view, _| {
        // One held view serves every case of both stages: the bytes read were written once, by one executed command.
        let ordered = ["vertex", "pixel"].map(|stage| {
            inputs.push(stage_t::expected_input(view, visit.at, BUFFER_IMAGE_SYNC, stage, &reads));
            let provenance = stage_t::ordered_provenance_from(visit, view, survey::STAGE_GUEST_SYNC, &reads)
                .expect("an executed writer of the bytes read");
            (stage, provenance)
        });
        crate::gpu::native_frame::images::fixm3b3_sync_cases(&mut |case, range, decide| {
            let class = if range.len == 0 { "empty_range" } else { "nonempty_range" };
            let exact = {
                let mut evaluation = survey_seal::buffer_image_sync(visit, class).unwrap();
                decide(&mut evaluation)
            };
            assert_eq!(exact.is_err(), matches!(case, "layer_refused" | "range_refused"), "{case}");
            assert_eq!(exact.as_ref().is_ok_and(|plan| !plan.is_empty()), case == "owed", "{case}");
            if range.len == 0 {
                return;
            }
            for (stage, provenance) in &ordered {
                let mut evaluation = stage_t::ordered_decision(visit, BUFFER_IMAGE_SYNC, stage, provenance.clone()).unwrap();
                assert_eq!(decide(&mut evaluation).is_err(), exact.is_err(), "{case}");
            }
        });
    });
    wifdraw_rows::push_unit_expected(inputs);
}

pub(super) fn witnesses(visit: &mut DrawVisit<'_>) {
    device_selections(visit);
    buffer_image_syncs(visit);
}

#[test]
fn fixm3b3_stage_decisions_reach_both_outcomes() {
    use rdna::seal::Outcome::{Fail, Pass};
    let batch = super::witness_fixdrawsa::fixdrawsa_batch();
    let events: Vec<_> = batch.events().collect();
    for row in [BUFFER_IMAGE_SYNC, DEVICE_SELECTION] {
        for outcome in [Pass, Fail] {
            for stage_class in [None, Some("vertex_resource"), Some("pixel_resource")] {
                assert!(events.iter().any(|(event, _, input)| input.row == row && event.outcome() == outcome
                    && stage_class.is_none_or(|class| input.class == class)
                    && (stage_class.is_some() || !input.class.ends_with("_resource"))), "missing {outcome:?} {stage_class:?} for {}", row.check);
            }
        }
    }
}
