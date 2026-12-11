//! Deciding packet extent and the reader's adoption of that result.

use super::At;
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Off, On, Provenance, RowKey, Run, WitnessBatch};

pub(super) const ROW: RowKey<'static> = RowKey {
    family: "wiftrans",
    owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk",
    check: "stream_tail",
    part: "0",
    prerequisite: "production reader extent decision",
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PacketExtent {
    Fits,
    Truncated,
    Unknown,
}

#[inline(always)]
fn decide_extent<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, dwords: Option<u64>, bytes: u64) -> PacketExtent {
    match dwords {
        Some(dwords) if 4 * dwords <= bytes => rdna::decide!(P, evaluation, "translation.reader.extent.fits", PacketExtent::Fits),
        Some(_) => rdna::decide!(P, evaluation, "translation.reader.extent.truncated", PacketExtent::Truncated),
        None => rdna::decide!(P, evaluation, "translation.reader.extent.undefined", PacketExtent::Unknown),
    }
}

#[inline(always)]
fn adopt_extent<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, dwords: Option<u64>, bytes: u64) -> PacketExtent {
    let result = decide_extent(evaluation, dwords, bytes);
    rdna::consume_decision!(P, evaluation, "translation.reader.extent.consume", result)
}

#[inline(always)]
pub(super) fn packet_extent(dwords: Option<u64>, bytes: u64) -> PacketExtent {
    let mut state = ();
    let mut evaluation = Evaluation::<Off>::begin(&mut state, || unreachable!());
    adopt_extent(&mut evaluation, dwords, bytes)
}

pub(super) fn observe(batch: &mut WitnessBatch, run: Run, at: At, dwords: Option<u64>, bytes: u64, include_counted: bool) -> PacketExtent {
    let input = Input {
        row: ROW,
        scenario: "recorded_packet",
        class: "command_extent",
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        run,
        provenance: Provenance::Exact { facts: "fetched PM4 header and current command-buffer end" },
        device_offer: 0,
        specialization: "native PM4 walk",
    };
    let related = if include_counted && dwords.is_some() {
        [
            ("site.7a3a3b84a51a.1", "native reader knows the counted packet's extent"),
            ("site.8281ea86ed55.6", "reached reader or stage decision under the named prerequisites"),
        ].into_iter().map(|(check, prerequisite)| Input {
            row: RowKey { check, prerequisite, ..ROW },
            ..input.clone()
        }).collect()
    } else {
        Vec::new()
    };
    let mut evaluation = Evaluation::<On>::begin(batch, || input).with_related_inputs(related);
    adopt_extent(&mut evaluation, dwords, bytes)
}
