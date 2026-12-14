//! Logical guest ranges. Arena mappings validate placement after a range is proven.

use super::issue::allwhy::what_if::wifrange::evaluate_range;
use super::issue::allwhy::what_if::{Outcome as RangeOutcome, wifrange::{PredicateEdge, PredicateVisit, RangeRule as R, Watch, seal_range}};
use super::issue::seam::Arena;
use super::compute::GuestRange;
use super::draw::refusal;
use super::guest::{Addr, GuestReader, Why};
use crate::gpu::desc::Vsharp;
use rdna::analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource};
use rdna::seal::{Evaluation, EvaluationPolicy};
use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;

pub(super) const GUEST_END: u64 = 1 << 48;

/// A visit records a native outcome or a separate proof over missing inputs.
pub(crate) struct NativeRangeVisit {
    rule: R,
    outcome: RangeOutcome,
    value: Option<u64>,
    predicate: PredicateVisit,
}

impl NativeRangeVisit {
    pub(crate) fn into_parts(self) -> (R, u8, RangeOutcome, Option<u64>, Option<&'static str>, PredicateVisit) {
        let part = u8::from(matches!(self.predicate, PredicateVisit::Partition { .. }));
        (self.rule, part, self.outcome, self.value, None, self.predicate)
    }
}

/// The numeric checks reached while preparing one storage descriptor. A
/// binder publishes them when it takes the window or refuses on its error.
pub(super) struct StorageWindowVisits<W> {
    watch: W,
    visits: RefCell<[Option<NativeRangeVisit>; 5]>,
    pending: RefCell<Option<rdna::seal::PendingDecision>>,
}

impl<W: Watch> StorageWindowVisits<W> {
    pub(super) fn new(watch: W) -> Self {
        Self { watch, visits: RefCell::new([const { None }; 5]), pending: RefCell::default() }
    }

    pub(super) fn adopt<T>(self, result: Result<T, &'static str>) -> Result<T, &'static str> {
        let pending = self.pending.borrow_mut().take();
        let watch = self.watch;
        self.binding_decision();
        let Some(pending) = pending else { return result };
        watch.seal_range_call("ranges.rs::storage_window", "range.storage.positive",
            "the computed window adopted by the storage descriptor", |context| {
                let Some((batch, _)) = context else { return result };
                let mut evaluation = rdna::seal::Evaluation::<rdna::seal::On>::resume(batch, pending);
                adopt_storage_window(&mut evaluation, result)
            })
    }

    pub(super) fn binding_decision(self) {
        if W::ENABLED {
            for mut visit in self.visits.into_inner().into_iter().flatten() {
                let PredicateVisit::Branch { id, edge } = visit.predicate else { unreachable!() };
                visit.predicate = PredicateVisit::StorageBinding { id, edge };
                self.watch.range_predicate(visit);
            }
        }
    }
}

impl<W: Watch> Watch for &StorageWindowVisits<W> {
    const ENABLED: bool = W::ENABLED;

    fn record(self, _: R, _: u8, _: RangeOutcome, _: Option<u64>, _: Option<&'static str>) {
        unreachable!("storage windows emit only native predicate visits");
    }

    fn defer_window<T>(self, run: impl FnOnce(Option<&mut rdna::seal::Evaluation<'_, rdna::seal::On>>) -> T) -> T {
        use super::issue::allwhy::what_if::wifrange::command_evaluation;
        self.watch.seal_range_call("ranges.rs::storage_window", "range.storage.positive",
            "placed buffer offset, length and exact offered storage limits", |context| {
                let Some((batch, input)) = context else { return run(None) };
                let mut evaluation = command_evaluation(batch, input);
                let result = run(Some(&mut evaluation));
                self.pending.replace(Some(evaluation.defer()));
                result
            })
    }

    fn range_predicate(self, visit: NativeRangeVisit) {
        let index = match visit.rule {
            R::StorageSum => 0,
            R::StorageBias => 1,
            R::StoragePositive => 2,
            R::StorageLimit => 3,
            R::StorageEnd => 4,
            _ => unreachable!("unrelated predicate in a storage window"),
        };
        self.visits.borrow_mut()[index] = Some(visit);
    }
}

#[inline(always)]
fn branch(watch: impl Watch, rule: R, id: &'static str, pass: bool, outcome: RangeOutcome, value: Option<u64>) -> bool {
    if watch.enabled() {
        watch.range_predicate(NativeRangeVisit {
            rule, outcome, value, predicate: PredicateVisit::Branch { id, edge: PredicateEdge::of(pass) },
        });
    }
    pass
}

#[inline(always)]
fn exact(watch: impl Watch, rule: R, id: &'static str, pass: bool, value: Option<u64>) -> bool {
    branch(watch, rule, id, pass, RangeOutcome::Exact(pass), value)
}

#[inline(always)]
fn route(watch: impl Watch, rule: R, id: &'static str, taken: bool) -> bool {
    branch(watch, rule, id, taken, RangeOutcome::Selector { taken, route: id }, None)
}

fn partition(watch: impl Watch, rule: R, id: &'static str, outcome: RangeOutcome, proof: &'static str) {
    watch.range_predicate(NativeRangeVisit {
        rule, outcome, value: None, predicate: PredicateVisit::Partition { id, proof },
    });
}

fn finite_partition<const N: usize>(
    watch: impl Watch, rule: R, id: &'static str, outcomes: [bool; N], proof: &'static str,
) {
    let pass_bits = outcomes.into_iter().enumerate().fold(0, |bits, (i, pass)| bits | (u64::from(pass) << i));
    partition(watch, rule, id, RangeOutcome::Finite { encodings: N as u8, pass_bits }, proof);
}

fn relation_partition(
    watch: impl Watch, rule: R, id: &'static str, edges_agree: bool,
    domain: &'static str, passes_if: &'static str, proof: &'static str,
) {
    let outcome = if edges_agree {
        RangeOutcome::Relation { domain, passes_if }
    } else {
        RangeOutcome::Unresolved("shadow_partition_disagrees_with_native_predicate")
    };
    partition(watch, rule, id, outcome, proof);
}

/// A covering partition of a monotone predicate over a closed unsigned
/// domain. Evaluate the endpoints of every nonempty class in the predicate.
fn prefix(max: u64, last: Option<u64>, passes: impl Fn(u64) -> bool) -> RangeOutcome {
    let last = last.map(|last| last.min(max));
    let valid = match last {
        None => !passes(0) && !passes(max),
        Some(last) => passes(0) && passes(last) && (last == max || (!passes(last + 1) && !passes(max))),
    };
    if !valid {
        return RangeOutcome::Unresolved("shadow_partition_disagrees_with_native_predicate");
    }
    match last {
        Some(hi) => RangeOutcome::UnsignedWindow { lo: 0, hi, max },
        None => RangeOutcome::UnsignedWindow { lo: 1, hi: 0, max },
    }
}

pub(super) fn guest_range(base: u64, len: u64) -> Result<GuestRange, &'static str> {
    guest_range_with(base, len, ())
}

/// Keep the guest clip and its exact device bytes together. A later
/// descriptor at the same address cannot change this captured placement.
pub(super) fn command_buffer_clip(
    declared: GuestRange, buffer: super::issue::seam::BufRef, clip: GuestRange,
) -> Option<super::issue::seam::BufRef> {
    let delta = clip.base.checked_sub(declared.base)?;
    let end = delta.checked_add(clip.len)?;
    if clip.len == 0 || end > declared.len || end > buffer.len {
        return None;
    }
    let offset = buffer.offset.checked_add(delta)?;
    offset.checked_add(clip.len)?;
    Some(super::issue::seam::BufRef { offset, len: clip.len, ..buffer })
}

/// Turn fixed byte accesses into disjoint clips. An out-of-range instruction
/// is left to the ordinary binding rules, including partial payload handling.
pub(super) fn fixed_buffer_clips(
    binding: GuestRange,
    accesses: impl Iterator<Item = (u32, u32, bool)>,
) -> Option<Vec<(GuestRange, bool)>> {
    buffer_clips(binding, accesses.map(|(start, len, overwrite)| (u64::from(start), u64::from(len), overwrite)))
}

pub(super) fn buffer_clips(
    binding: GuestRange,
    accesses: impl Iterator<Item = (u64, u64, bool)>,
) -> Option<Vec<(GuestRange, bool)>> {
    let mut edges = Vec::new();
    for (start, len, overwrite) in accesses {
        let end = start.checked_add(len)?;
        if len == 0 || end > binding.len { return None; }
        edges.push((start, 1i64, i64::from(overwrite)));
        edges.push((end, -1, -i64::from(overwrite)));
    }
    edges.sort_unstable_by_key(|&(offset, ..)| offset);
    let mut clips: Vec<(GuestRange, bool)> = Vec::new();
    let (mut previous, mut accesses, mut initializers) = (0, 0, 0);
    for (offset, access, initializer) in edges {
        if previous < offset && accesses != 0 {
            let base = binding.base.checked_add(previous)?;
            let len = offset - previous;
            base.checked_add(len)?;
            let overwrite = initializers != 0;
            if let Some((last, same)) = clips.last_mut()
                && *same == overwrite && last.base + last.len == base
            {
                last.len += len;
            } else {
                clips.push((GuestRange { base, len }, overwrite));
            }
        }
        (previous, accesses, initializers) = (offset, accesses + access, initializers + initializer);
    }
    Some(clips)
}

/// Convert half-open record indices to byte intervals. Shader bounds and
/// the bound buffer must both admit the entire interval.
pub(super) fn record_clip(
    binding: GuestRange, stride: u32, limit: u32, first: u32, end: u32,
) -> Option<GuestRange> {
    if stride == 0 || first >= end || end > limit { return None; }
    let base = binding.base.checked_add(u64::from(first) * u64::from(stride))?;
    let len = u64::from(end - first) * u64::from(stride);
    (base.checked_add(len)? <= binding.base.checked_add(binding.len)?).then_some(GuestRange { base, len })
}

/// The reservation covers the enclosing bytes. Receipts still describe the
/// individual clips, so space between them does not acquire a new version.
pub(super) fn clip_envelope(clips: &[(GuestRange, bool)]) -> Option<GuestRange> {
    let base = clips.first()?.0.base;
    let last = clips.last()?.0;
    Some(GuestRange { base, len: last.base.checked_add(last.len)?.checked_sub(base)? })
}

#[test]
fn n16e_index_intervals_keep_the_gap_and_reject_bad_bounds() {
    let bound = GuestRange { base: 0x1000, len: 64 };
    let a = record_clip(bound, 4, 16, 1, 3).unwrap();
    let b = record_clip(bound, 4, 16, 6, 8).unwrap();
    assert_eq!(a, GuestRange { base: 0x1004, len: 8 });
    assert_eq!(b, GuestRange { base: 0x1018, len: 8 });
    assert_eq!(clip_envelope(&[(a, true), (b, false)]), Some(GuestRange { base: 0x1004, len: 28 }));
    assert!(record_clip(bound, 4, 16, 6, 17).is_none());
    assert!(record_clip(bound, 8, 16, 6, 9).is_none());
    assert!(record_clip(bound, 4, 16, 9, 8).is_none());
    assert!(record_clip(GuestRange { base: u64::MAX - 2, len: 4 }, 4, 16, 0, 1).is_none());
}

#[test]
fn w3_buffer_clips_keep_unwritten_bytes_outside_the_claim() {
    let binding = GuestRange { base: 0x1000, len: 16 };
    assert_eq!(fixed_buffer_clips(binding, [(0, 12, false)].into_iter()),
        Some(vec![(GuestRange { len: 12, ..binding }, false)]));
    assert_eq!(fixed_buffer_clips(binding, [(12, 4, true), (8, 8, false)].into_iter()),
        Some(vec![(GuestRange { base: 0x1008, len: 4 }, false), (GuestRange { base: 0x100c, len: 4 }, true)]));
    assert!(fixed_buffer_clips(binding, [(14, 4, true)].into_iter()).is_none());
}

/// Derive the footprint of the exact image cell from A's registered
/// layout. Adjacent mip-tail cells may share bytes and remain distinct.
pub(super) fn image_cell(
    id: super::resource::ImageId, layout: &super::resource::ImageLayout,
    surface: super::issue::seam::Surface, mip: u32, layer: u32,
) -> Result<super::resource::Region, &'static str> {
    use super::issue::seam::Span;
    use super::resource::{Region, Resource, checked_end};
    let fail = "dispatch_image_cell_layout";
    if surface.base != layout.plane.base || surface.aspect != layout.aspect
        || layer >= layout.layers || layout.samples != 1
    {
        return Err(fail);
    }
    let mips = &layout.layout.mips;
    mips.get(mip as usize).ok_or(fail)?;
    let (bytes, z) = if let Some(thick) = &layout.layout.thick {
        let depth = *thick.mip_depth.get(mip as usize).ok_or(fail)?;
        // A thick mip chain interleaves slices by slab. A single mip
        // comprises the entire plane footprint.
        if mips.len() != 1 || depth == 0 || layer != 0 {
            return Err(fail);
        }
        (layout.plane, Some((0, depth)))
    } else {
        let (mip_offset, len) = layout.layout.level_bytes(mip).ok_or(fail)?;
        let layer_offset = layout.stride.checked_mul(u64::from(layer)).ok_or(fail)?;
        let base = layout.plane.base.checked_add(layer_offset).and_then(|b| b.checked_add(mip_offset)).ok_or(fail)?;
        let bytes = GuestRange { base, len };
        if checked_end(bytes)? > checked_end(layout.plane)? {
            return Err(fail);
        }
        (bytes, None)
    };
    Ok(Region {
        resource: Resource::Image { id, surface, span: Span { base: surface.base, lo: mip, hi: mip, first: layer, count: 1 } },
        bytes, rect: None, z, samples: None,
    })
}

/// Use the same V# rules as the compute binding, including the raw scalar
/// form and scalar address alignment. The span is possible store reach.
pub(super) fn store_buffer_span(res: &Resource, words: &[u32]) -> (u64, Result<Option<GuestRange>, &'static str>) {
    let v = if res.scalar { Vsharp::decode(words) } else { Vsharp::decode_bound(words) };
    let base = if res.scalar { v.base & !3 } else { v.base };
    let reach = super::compute::buffer_range(&v, res, true, true)
        .and_then(|size| size.map(|len| guest_range(base, len)).transpose());
    (base, reach)
}

pub(super) fn guest_range_with(base: u64, len: u64, watch: impl Watch) -> Result<GuestRange, &'static str> {
    if !guest_address(base, watch) || !guest_length(base, len, watch) {
        return Err("buffer_range_out_of_address_space");
    }
    Ok(GuestRange { base, len })
}

const GUEST_ADDRESS: &str = "guest_base_fits";
const GUEST_LENGTH: &str = "guest_length_fits";

fn guest_base_fits(base: u64) -> bool { base < GUEST_END }

#[inline(always)]
fn decide_guest_address<P: EvaluationPolicy>(base: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if guest_base_fits(base) {
        rdna::decide!(P, evaluation, "range.address.in_guest", true)
    } else {
        rdna::decide!(P, evaluation, "range.address.outside_guest", false)
    }
}

#[inline(always)]
pub(super) fn check_guest_address<P: EvaluationPolicy>(base: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let fits = decide_guest_address(base, evaluation);
    rdna::consume_decision!(P, evaluation, "range.address.use", fits)
}

fn guest_address(base: u64, watch: impl Watch) -> bool {
    exact(watch, R::GuestAddress, GUEST_ADDRESS, seal_range!(watch, "range.address", 0, base, check_guest_address), Some(base))
}

fn guest_length_fits(base: u64, len: u64) -> bool { len <= GUEST_END - base }

#[inline(always)]
fn decide_guest_length<P: EvaluationPolicy>(base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if guest_length_fits(base, len) {
        rdna::decide!(P, evaluation, "range.length.within_span", true)
    } else {
        rdna::decide!(P, evaluation, "range.length.exceeds_span", false)
    }
}

#[inline(always)]
pub(super) fn check_guest_length<P: EvaluationPolicy>(base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let fits = decide_guest_length(base, len, evaluation);
    rdna::consume_decision!(P, evaluation, "range.length.use", fits)
}

fn guest_length(base: u64, len: u64, watch: impl Watch) -> bool {
    exact(watch, R::GuestLength, GUEST_LENGTH, evaluate_range!(watch, "ranges.rs::guest_range", "range.length",
            "validated guest base and requested binding span", check_guest_length, base, len), Some(len))
}

pub(super) fn observe_guest_range(base: Option<u64>, len: Option<u64>, watch: impl Watch) {
    if !watch.enabled() { return; }
    match (base, len) {
        (Some(base), Some(len)) => {
            // This survey observes the outcome without applying the range.
            let fits = guest_base_fits(base);
            watch.exact(R::GuestAddress, fits, Some(base));
            if fits {
                watch.exact(R::GuestLength, guest_length_fits(base, len), Some(len));
            }
        }
        (Some(base), None) if guest_base_fits(base) => {
            let lengths = prefix(u64::MAX, Some(GUEST_END - base), |len| guest_length_fits(base, len));
            partition(watch, R::GuestLength, GUEST_LENGTH, lengths, "fixed_valid_base_reduces_length_to_a_single_unsigned_cut");
        }
        (Some(base), None) => watch.exact(R::GuestAddress, false, Some(base)),
        (None, len) => {
            let bases = prefix(u64::MAX, Some(GUEST_END - 1), guest_base_fits);
            partition(watch, R::GuestAddress, GUEST_ADDRESS, bases, "all_u64_bases_below_2^48_or_at_or_above_it");
            watch.under_proof("guest_base_is_below_2^48", || {
                // For each valid base the same length cut covers all u64
                // lengths. With a fixed length apply the check across bases.
                let lengths = match len {
                    Some(len) => prefix(GUEST_END - 1, GUEST_END.checked_sub(len), |base| guest_length_fits(base, len)),
                    None => {
                        let extremes = [0, GUEST_END - 1].map(|base| {
                            prefix(u64::MAX, Some(GUEST_END - base), |len| guest_length_fits(base, len))
                        });
                        if extremes.iter().all(|end| matches!(end, RangeOutcome::UnsignedWindow { .. })) {
                            RangeOutcome::Relation {
                                domain: "base in 0..=2^48-1, len in u64",
                                passes_if: "len <= 2^48 - base",
                            }
                        } else {
                            RangeOutcome::Unresolved("guest_length_partition_disagrees_with_native_predicate")
                        }
                    }
                };
                partition(watch, R::GuestLength, GUEST_LENGTH, lengths,
                    "for_every_valid_base_the_length_cut_decreases_by_one_per_base");
            });
        }
    }
}

/// RDNA2 ISA §7.2.1 and Table 37: SMEM does not use vector OOB_SELECT.
pub(super) fn scalar_span(v: &Vsharp) -> GuestRange {
    scalar_descriptor_span(v.base, v.num_records, v.stride)
}

fn scalar_descriptor_span(base: u64, records: u32, stride: u32) -> GuestRange {
    GuestRange { base: base & !3, len: u64::from(records) * u64::from(stride.max(1)) }
}

const SCALAR_SPAN: &str = "scalar_descriptor_span_fits";

fn scalar_span_fits(range: GuestRange) -> bool {
    guest_range(range.base, range.len).is_ok()
}

pub(super) fn checked_scalar_span(v: &Vsharp, watch: impl Watch) -> Option<GuestRange> {
    evaluate_range!(watch, "ranges.rs::scalar_span", "range.scalar_span",
        "resolved scalar buffer descriptor", checked_scalar_span_evaluated, v, watch)
}

#[inline(always)]
fn decide_scalar_span<P: EvaluationPolicy>(
    range: GuestRange, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> Option<GuestRange> {
    match guest_range_with(range.base, range.len, watch) {
        Ok(range) => rdna::decide!(P, evaluation, "range.scalar_span.fits", Some(range)),
        Err(_) => rdna::decide!(P, evaluation, "range.scalar_span.exceeds_space", None),
    }
}

#[inline(always)]
pub(super) fn checked_scalar_span_evaluated<P: EvaluationPolicy>(
    v: &Vsharp, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> Option<GuestRange> {
    let range = scalar_span(v);
    let checked = decide_scalar_span(range, watch, evaluation);
    exact(watch, R::ScalarSpan, SCALAR_SPAN, checked.is_some(), Some(range.len));
    rdna::consume_decision!(P, evaluation, "range.scalar_span.use", checked)
}

pub(super) fn observe_scalar_span(words: [Option<u32>; 4], watch: impl Watch) {
    // Table 37: BASE_ADDRESS and STRIDE occupy disjoint bits of word 1.
    // Clearing two low address bits preserves monotonicity. Each free
    // field independently increases base or length. The extrema detect
    // uniform classes; otherwise there is one count cut per base/stride.
    if !watch.enabled() { return; }
    // ISA 7.2.1: a scalar read ignores SWIZZLE_ENABLE and ADD_TID, so every encoding passes the layout rule.
    let linear = RangeOutcome::Exact(true);
    watch.record(R::BufferScalar, 0, linear, None, None);
    if !may_admit_descriptor(words[3]) || matches!(linear, RangeOutcome::Exact(false)) {
        return;
    }
    let min_base = (u64::from(words[1].unwrap_or(0) & 0xffff) << 32) | u64::from(words[0].unwrap_or(0) & !3);
    let max_base = (u64::from(words[1].unwrap_or(0xffff) & 0xffff) << 32) | u64::from(words[0].unwrap_or(u32::MAX) & !3);
    let stride = words[1].map(|word| (word >> 16) & 0x3fff);
    let fits = |base, count, stride| scalar_span_fits(scalar_descriptor_span(base, count, stride));
    let any = fits(min_base, words[2].unwrap_or(0), stride.unwrap_or(0));
    let all = fits(max_base, words[2].unwrap_or(u32::MAX), stride.unwrap_or(0x3fff));
    let outcome = if any == all {
        RangeOutcome::Finite { encodings: 1, pass_bits: u64::from(all) }
    } else if let (Some(stride), true) = (stride, max_base == min_base) {
        prefix(u32::MAX.into(), Some((GUEST_END - min_base) / u64::from(stride.max(1))),
            |count| fits(min_base, count as u32, stride))
    } else {
        RangeOutcome::Relation {
            domain: "available V# words fixed, missing BASE_ADDRESS bits, STRIDE in 0..=16383, NUM_RECORDS in u32",
            passes_if: "NUM_RECORDS * max(1, STRIDE) <= 2^48 - (BASE_ADDRESS & ~3)",
        }
    };
    watch.under_proof("descriptor_words_pass_type_reserved_and_scalar_linear_checks", || {
        partition(watch, R::ScalarSpan, SCALAR_SPAN, outcome, "span_is_monotone_in_independent_base_stride_and_record_count");
    });
}

pub(in crate::gpu::native_frame) const TARGET_LINEAR: &str = "declared_linear_range";
const TARGET_NONEMPTY: &str = "nonempty_declared_range";
const TARGET_WORDS: &str = "vsharp_word_count";
const TARGET_DECODED: &str = "current_descriptor_words_proved";
const TARGET_PREFIX: &str = "remaining_span_can_intersect";
const TARGET_MEMBERSHIP: &str = "span_contains_address";
const TARGET_REMAINING: &str = "declared_bytes_remaining";

#[inline(always)]
fn decide_target_kind<P: EvaluationPolicy>(kind: ResKind, evaluation: &mut Evaluation<'_, P>) -> bool {
    if matches!(kind, ResKind::Buffer | ResKind::ImageTable) {
        rdna::decide!(P, evaluation, "range.target.resource_kind.buffer_or_table", true)
    } else {
        rdna::decide!(P, evaluation, "range.target.resource_kind.other_kind", false)
    }
}

#[inline(always)]
fn check_target_kind<P: EvaluationPolicy>(kind: ResKind, evaluation: &mut Evaluation<'_, P>) -> bool {
    let selected = decide_target_kind(kind, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.resource_kind.use", selected)
}

#[inline(always)]
fn decide_target_words<P: EvaluationPolicy>(count: usize, evaluation: &mut Evaluation<'_, P>) -> bool {
    if vsharp_word_count(count) {
        rdna::decide!(P, evaluation, "range.target.word_count.four_words", true)
    } else {
        rdna::decide!(P, evaluation, "range.target.word_count.other_count", false)
    }
}

#[inline(always)]
fn check_target_words<P: EvaluationPolicy>(count: usize, evaluation: &mut Evaluation<'_, P>) -> bool {
    let selected = decide_target_words(count, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.word_count.use", selected)
}

#[inline(always)]
fn decide_target_linear<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    if descriptor_linear(v) {
        rdna::decide!(P, evaluation, "range.target.linear.linear", true)
    } else {
        rdna::decide!(P, evaluation, "range.target.linear.swizzled", false)
    }
}

#[inline(always)]
fn check_target_linear<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    let selected = decide_target_linear(v, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.linear.use", selected)
}

#[inline(always)]
fn decide_target_nonempty<P: EvaluationPolicy>(range: Option<GuestRange>, evaluation: &mut Evaluation<'_, P>) -> Option<GuestRange> {
    match range {
        Some(range) if nonempty_declaration(Some(range)) => rdna::decide!(P, evaluation, "range.target.nonempty.nonempty", Some(range)),
        _ => rdna::decide!(P, evaluation, "range.target.nonempty.absent_or_empty", None),
    }
}

#[inline(always)]
fn check_target_nonempty<P: EvaluationPolicy>(range: Option<GuestRange>, evaluation: &mut Evaluation<'_, P>) -> Option<GuestRange> {
    let selected = decide_target_nonempty(range, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.nonempty.use", selected)
}

#[inline(always)]
fn decide_target_prefix<P: EvaluationPolicy>(query: (u64, u64), evaluation: &mut Evaluation<'_, P>) -> bool {
    if before_end(query.0, query.1) {
        rdna::decide!(P, evaluation, "range.target.prefix.may_intersect", true)
    } else {
        rdna::decide!(P, evaluation, "range.target.prefix.past_prefix", false)
    }
}

#[inline(always)]
fn check_target_prefix<P: EvaluationPolicy>(query: (u64, u64), evaluation: &mut Evaluation<'_, P>) -> bool {
    let selected = decide_target_prefix(query, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.prefix.use", selected)
}

#[inline(always)]
fn decide_target_membership<P: EvaluationPolicy>(query: (u64, u64), evaluation: &mut Evaluation<'_, P>) -> bool {
    if before_end(query.0, query.1) {
        rdna::decide!(P, evaluation, "range.target.membership.contains", true)
    } else {
        rdna::decide!(P, evaluation, "range.target.membership.outside", false)
    }
}

#[inline(always)]
fn check_target_membership<P: EvaluationPolicy>(query: (u64, u64), evaluation: &mut Evaluation<'_, P>) -> bool {
    let selected = decide_target_membership(query, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.membership.use", selected)
}

#[inline(always)]
fn decide_target_independent<P: EvaluationPolicy>(input: (&[Prov], &[Prov]), evaluation: &mut Evaluation<'_, P>) -> bool {
    if !input.0.iter().any(|half| match half {
        Prov::PtrLo(Ptr::Buffer(source, _), _) | Prov::PtrHi(Ptr::Buffer(source, _), _) => source.as_slice() == input.1,
        _ => false,
    }) {
        rdna::decide!(P, evaluation, "range.target.independent.independent", true)
    } else {
        rdna::decide!(P, evaluation, "range.target.independent.source", false)
    }
}

#[inline(always)]
fn check_target_independent<P: EvaluationPolicy>(input: (&[Prov], &[Prov]), evaluation: &mut Evaluation<'_, P>) -> bool {
    let selected = decide_target_independent(input, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.independent.use", selected)
}

#[inline(always)]
fn decide_target_identity<P: EvaluationPolicy>(input: (GuestRange, GuestRange, &[Prov], &[Prov]), evaluation: &mut Evaluation<'_, P>) -> bool {
    if input.0 == input.1 && input.2 == input.3 {
        rdna::decide!(P, evaluation, "range.target.identity.same", true)
    } else {
        rdna::decide!(P, evaluation, "range.target.identity.different", false)
    }
}

#[inline(always)]
fn check_target_identity<P: EvaluationPolicy>(input: (GuestRange, GuestRange, &[Prov], &[Prov]), evaluation: &mut Evaluation<'_, P>) -> bool {
    let selected = decide_target_identity(input, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.identity.use", selected)
}

#[inline(always)]
fn decide_target_earliest<P: EvaluationPolicy>(input: (usize, Option<usize>), evaluation: &mut Evaluation<'_, P>) -> bool {
    if input.1.is_none_or(|prior| input.0 < prior) {
        rdna::decide!(P, evaluation, "range.target.earliest_slot.selected", true)
    } else {
        rdna::decide!(P, evaluation, "range.target.earliest_slot.retained", false)
    }
}

#[inline(always)]
fn check_target_earliest<P: EvaluationPolicy>(input: (usize, Option<usize>), evaluation: &mut Evaluation<'_, P>) -> bool {
    let selected = decide_target_earliest(input, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.earliest_slot.use", selected)
}

#[inline(always)]
fn decide_vsharp_extent<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    match v.isa_bytes() {
        Some(bytes) => rdna::decide!(P, evaluation, "descriptor.vsharp.oob_extent.bounded", Some(bytes)),
        None => rdna::decide!(P, evaluation, "descriptor.vsharp.oob_extent.unbounded", None),
    }
}

#[inline(always)]
fn vsharp_extent<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    let bytes = decide_vsharp_extent(v, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.vsharp.oob_extent.use", bytes)
}

#[inline(always)]
fn decide_target_decode<P: EvaluationPolicy>(
    decode: impl FnOnce() -> Result<Vsharp, Why>, evaluation: &mut Evaluation<'_, P>,
) -> Result<Vsharp, Why> {
    match decode() {
        binding @ Ok(_) => rdna::decide!(P, evaluation, "range.target.decoded.complete", binding),
        refusal @ Err(_) => rdna::decide!(P, evaluation, "range.target.decoded.unproved", refusal),
    }
}

#[inline(always)]
fn check_target_decode<P: EvaluationPolicy>(
    decode: impl FnOnce() -> Result<Vsharp, Why>, evaluation: &mut Evaluation<'_, P>,
) -> Result<Vsharp, Why> {
    let binding = decide_target_decode(decode, evaluation);
    rdna::consume_decision!(P, evaluation, "range.target.decoded.use", binding)
}

fn vsharp_word_count(len: usize) -> bool { len == 4 }

fn decoded_target<T, E>(binding: &Result<T, E>) -> bool { binding.is_ok() }

fn before_end(base: u64, end: u64) -> bool { base < end }

fn declared_remaining(range: GuestRange, base: u64) -> Option<u64> {
    range.len.checked_sub(base.checked_sub(range.base)?)
}

fn observe_target_search(watch: impl Watch) {
    // The sorted index visits only candidates starting at or below the
    // query. Its prefix end includes the current candidate's own end.
    watch.under_proof("nonempty_checked_candidate_starts_at_or_below_query", || {
        relation_partition(watch, R::TargetPrefix, TARGET_PREFIX,
            before_end(0, 1) && !before_end(1, 1),
            "candidate.base <= query < 2^48; candidate.end <= prefix_end <= 2^48",
            "query < prefix_end",
            "no_remaining_candidate_can_intersect_at_or_above_the_maximum_end_of_the_search_prefix");
    });
    watch.under_proof("candidate_is_in_search_prefix_and_query_is_below_prefix_end", || {
        relation_partition(watch, R::TargetMembership, TARGET_MEMBERSHIP,
            before_end(0, 1) && !before_end(1, 1),
            "candidate.base <= query < prefix_end; candidate.base < candidate.end <= prefix_end",
            "query < candidate.end",
            "the_index_proves_the_lower_bound_and_a_nonempty_span_excludes_its_end");
    });
    watch.under_proof("checked_candidate_contains_query_and_selection_succeeds", || {
        // Once selection succeeds, the query is inside the chosen view.
        let range = GuestRange { base: 0, len: 1 };
        finite_partition(watch, R::TargetRemaining, TARGET_REMAINING,
            [declared_remaining(range, 0).is_some()],
            "selection_proves_base_le_query_lt_end_so_both_subtractions_are_defined");
    });
}

/// RDNA2 ISA Table 37's SWIZZLE_ENABLE and ADD_TID_ENABLE select the layout.
#[inline]
pub(super) fn descriptor_linear(v: &Vsharp) -> bool { !super::fmtbuf::swizzled(v) }

fn linear_field_outcome(word1: Option<u32>, word3: Option<u32>) -> RangeOutcome {
    // Only SWIZZLE_ENABLE and ADD_TID_ENABLE reach the linear test.
    // Every possible encoding is in one of the four bit pairs.
    let mut bits = 0;
    let mut classes = 0;
    for swizzle in [0, 1 << 31] {
        if word1.is_some_and(|word| word & (1 << 31) != swizzle) { continue; }
        for add_tid in [0, 1 << 23] {
            if word3.is_some_and(|word| word & (1 << 23) != add_tid) { continue; }
            let v = Vsharp::decode(&[0, swizzle, 0, add_tid]);
            bits |= u64::from(descriptor_linear(&v)) << classes;
            classes += 1;
        }
    }
    if bits == 0 || classes == 1 {
        RangeOutcome::Exact(bits != 0)
    } else {
        RangeOutcome::Finite { encodings: classes, pass_bits: bits }
    }
}

fn may_admit_descriptor(control: Option<u32>) -> bool {
    control.is_none_or(|word| Vsharp::decode(&[0, 0, 0, word]).unmapped_field().is_none())
}

fn nonempty_declaration(range: Option<GuestRange>) -> bool {
    range.is_some_and(|r| r.len != 0)
}

fn observe_target_descriptor(words: [Option<u32>; 4], scalar: bool, watch: impl Watch) {
    if scalar && !may_admit_descriptor(words[3]) {
        return;
    }
    let input = if scalar { "descriptor_words_are_available_and_admit_scalar_linear_check" }
        else { "descriptor_source_supplies_all_four_dwords" };
    watch.under_proof(input, || {
        // (A scalar target ignores the layout bits, ISA 7.2.1: every encoding passes.)
        let linear = if scalar { RangeOutcome::Exact(true) } else { linear_field_outcome(words[1], words[3]) };
        partition(watch, R::TargetLinear, TARGET_LINEAR, linear, "four_swizzle_and_add_tid_bit_pairs_cover_every_word_encoding");
        if matches!(linear, RangeOutcome::Exact(false)) || !may_admit_descriptor(words[3]) {
            return;
        }
        watch.under_proof("descriptor_is_valid_and_linear", || {
            // The range calculation yields None, a span of length zero,
            // or a span of positive length. Only the length's zero test
            // reaches this predicate, so it is uniform on these classes.
            let empty = nonempty_declaration(None);
            let zero = nonempty_declaration(Some(GuestRange { base: 0, len: 0 }));
            let positive = nonempty_declaration(Some(GuestRange { base: 0, len: 1 }));
            let outcome = if words[2] == Some(0)
                || (!scalar && words[3].is_some_and(|word| matches!((word >> 28) & 3, 1 | 2))) {
                RangeOutcome::Finite { encodings: 1, pass_bits: u64::from(empty || zero) }
            } else if !empty && !zero && positive {
                RangeOutcome::Relation {
                    domain: "completed V# words consistent with available inputs and admitted by type and linear checks",
                    passes_if: "the scalar or vector span is checked and its byte length is nonzero",
                }
            } else {
                RangeOutcome::Unresolved("declaration_partition_disagrees_with_native_predicate")
            };
            partition(watch, R::TargetNonempty, TARGET_NONEMPTY, outcome,
                "checked_range_yields_no_span_zero_span_or_positive_span_and_each_class_has_a_fixed_outcome");
        });
    });
}

/// RDNA2 ISA §8.1.5 Table 35: selects 1 and 2 cannot bound a nonempty
/// linear byte range. A complete program access proof can supply that range.
pub(super) fn linear_bytes(v: &Vsharp, access: Option<(u32, u32)>) -> Option<u64> {
    linear_bytes_with(v, || access, ())
}

pub(super) fn linear_bytes_with(v: &Vsharp, access: impl FnOnce() -> Option<(u32, u32)>, watch: impl Watch) -> Option<u64> {
    evaluate_range!(watch, "ranges.rs::linear_bytes", "range.linear_reach",
        "resolved linear descriptor and proved shader reach", linear_bytes_evaluated, v, access, watch)
}

#[inline(always)]
fn decide_linear_bytes<P: EvaluationPolicy>(
    v: &Vsharp, access: impl FnOnce() -> Option<(u32, u32)>, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> Option<u64> {
    if let Some(bytes) = seal_range!(watch, "descriptor.vsharp.oob_extent", 0, v, vsharp_extent) {
        return rdna::decide!(P, evaluation, "range.linear_reach.from_descriptor", Some(bytes));
    }
    match access() {
        Some((end, index)) => rdna::decide!(P, evaluation, "range.linear_reach.from_shader",
            Some(u64::from(end) + u64::from(index) * u64::from(v.stride))),
        None => rdna::decide!(P, evaluation, "range.linear_reach.unbounded", None),
    }
}

#[inline(always)]
pub(super) fn linear_bytes_evaluated<P: EvaluationPolicy>(
    v: &Vsharp, access: impl FnOnce() -> Option<(u32, u32)>, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> Option<u64> {
    let bytes = decide_linear_bytes(v, access, watch, evaluation);
    exact(watch, R::LinearReach, "linear_bytes", bytes.is_some(), bytes);
    rdna::consume_decision!(P, evaluation, "range.linear_reach.use", bytes)
}

/// Table 35 reads two bits of OOB_SELECT and only distinguishes zero from
/// nonzero NUM_RECORDS for byte extent. The independent shader reach, when
/// finite, supplies the other route for every stride and count.
pub(super) fn observe_linear_reach(records: Option<u32>, control: Option<u32>, access: Option<(u32, u32)>, watch: impl Watch) {
    let mut pass_bits = 0;
    let mut encodings = 0;
    for count in [0, 1] {
        if records.is_some_and(|n| (n != 0) != (count != 0)) { continue; }
        for select in 0..4 {
            if control.is_some_and(|word| (word >> 28) & 3 != select) { continue; }
            let v = Vsharp::decode(&[0, 0, count, select << 28]);
            if linear_bytes(&v, access).is_some() {
                pass_bits |= 1 << encodings;
            }
            encodings += 1;
        }
    }
    partition(watch, R::LinearReach, "linear_bytes", RangeOutcome::Finite { encodings, pass_bits },
        "table_35_selects_0_through_3_cross_zero_or_nonzero_records_with_fixed_shader_reach");
}

pub(super) fn vector_access(res: &Resource) -> Option<(u32, u32)> {
    res.proven_extent.map(|end| (end, res.proven_index))
}

pub(super) fn vector_access_with(res: &Resource, watch: impl Watch) -> Option<(u32, u32)> {
    evaluate_range!(watch, "ranges.rs::vector_access", "range.vector_reach",
        "selected shader resource's analysed access", vector_access_evaluated, res, watch)
}

#[inline(always)]
fn decide_vector_access<P: EvaluationPolicy>(res: &Resource, evaluation: &mut Evaluation<'_, P>) -> Option<(u32, u32)> {
    match vector_access(res) {
        Some(extent) => rdna::decide!(P, evaluation, "range.vector_reach.proved", Some(extent)),
        None => rdna::decide!(P, evaluation, "range.vector_reach.unproved", None),
    }
}

#[inline(always)]
pub(super) fn vector_access_evaluated<P: EvaluationPolicy>(
    res: &Resource, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> Option<(u32, u32)> {
    let extent = decide_vector_access(res, evaluation);
    route(watch, R::VectorReach, "finite_shader_access", extent.is_some());
    rdna::consume_decision!(P, evaluation, "range.vector_reach.use", extent)
}

pub(super) fn observe_partial_vector_range(res: &Resource, words: [Option<u32>; 4], watch: impl Watch) {
    if !may_admit_descriptor(words[3]) || matches!(linear_field_outcome(words[1], words[3]), RangeOutcome::Exact(false)) {
        return;
    }
    let extent = vector_access(res);
    watch.under_proof("completed_vector_descriptor_is_valid_and_linear", || {
        observe_linear_reach(words[2], words[3], extent, watch);
    });
}

/// A typed view from the current command's shader bindings. The resource
/// slot identifies the declaration within that stage or dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecordedBuffer {
    slot: usize,
    range: GuestRange,
}

impl RecordedBuffer {
    pub(super) fn remaining(self, base: u64) -> Option<u64> {
        declared_remaining(self.range, base)
    }

    fn remaining_with(self, base: u64, watch: impl Watch) -> Option<u64> {
        evaluate_range!(watch, "ranges.rs::RecordedBuffer::remaining", "range.target.remaining",
            "selected declaration and requested base", Self::remaining_evaluated, self, base, watch)
    }

    #[inline(always)]
    fn decide_remaining<P: EvaluationPolicy>(self, base: u64, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
        match self.remaining(base) {
            Some(bytes) => rdna::decide!(P, evaluation, "range.target.remaining.inside", Some(bytes)),
            None => rdna::decide!(P, evaluation, "range.target.remaining.outside", None),
        }
    }

    #[inline(always)]
    pub(super) fn remaining_evaluated<P: EvaluationPolicy>(
        self, base: u64, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
    ) -> Option<u64> {
        let remaining = self.decide_remaining(base, evaluation);
        exact(watch, R::TargetRemaining, TARGET_REMAINING, remaining.is_some(), Some(base));
        rdna::consume_decision!(P, evaluation, "range.target.remaining.use", remaining)
    }
}

/// Resolve a pointer from its source slot, then identify its target from
/// the command's independent V# declarations. The index is local to the
/// command, so rebinds and submission changes cannot reuse an old view.
pub(super) struct RecordedBindings<'a> {
    plan: &'a Plan,
    sources: RefCell<HashMap<&'a [Prov; 4], Result<GuestRange, Why>>>,
    pointers: RefCell<HashMap<(&'a [Prov; 4], u32), Result<Addr, Why>>>,
    targets: OnceCell<Vec<(RecordedBuffer, u64)>>,
}

pub(super) fn earliest_slot_with(slot: usize, prior_slot: Option<usize>, watch: impl Watch) -> bool {
    route(watch, R::TargetSelected, "earliest_equivalent_declaration",
        seal_range!(watch, "range.target.earliest_slot", slot, (slot, prior_slot), check_target_earliest))
}

impl<'a> RecordedBindings<'a> {
    pub(super) fn new(plan: &'a Plan) -> Self {
        Self { plan, sources: Default::default(), pointers: Default::default(), targets: OnceCell::new() }
    }

    fn source(prov: &[Prov]) -> Option<(&[Prov; 4], u32, u32)> {
        match prov {
            [Prov::PtrLo(Ptr::Buffer(words, offset), bias), Prov::PtrHi(Ptr::Buffer(hi, hi_offset), hi_bias)]
                if words == hi && offset == hi_offset && bias == hi_bias => Some((words, *offset, *bias)),
            _ => None,
        }
    }

    pub(super) fn pointer<const OBSERVE: bool>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, prov: &'a [Prov], user: &[u32], code_base: u64,
    ) -> Result<(Addr, u32), Why> {
        evaluate_range!(guest.watch, "ranges.rs::RecordedBindings::pointer", "range.pointer.source_pair",
            "selected pointer provenance and ordered guest memory", Self::pointer_evaluated, self, guest, prov, user, code_base)
    }

    #[inline(always)]
    pub(super) fn pointer_evaluated<const OBSERVE: bool, P: EvaluationPolicy>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, prov: &'a [Prov], user: &[u32], code_base: u64,
        evaluation: &mut Evaluation<'_, P>,
    ) -> Result<(Addr, u32), Why> {
        let result = self.pointer_decision(guest, prov, user, code_base, evaluation);
        rdna::consume_decision!(P, evaluation, "range.pointer.use", result)
    }

    #[inline(always)]
    fn pointer_decision<const OBSERVE: bool, P: EvaluationPolicy>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, prov: &'a [Prov], user: &[u32], code_base: u64,
        evaluation: &mut Evaluation<'_, P>,
    ) -> Result<(Addr, u32), Why> {
        let source = decide_pointer_source(prov, evaluation);
        route(guest.watch, R::SourcePair, "matching_buffer_provenance", source.is_some());
        if let Some((words, offset, bias)) = source {
            let mut pointers = self.pointers.borrow_mut();
            let addr = pointers.entry((words, offset))
                .or_insert_with(|| self.read_pointer_source(guest, words, offset, user, code_base, evaluation))
                .clone();
            exact(guest.watch, R::SourceProof, "buffer_pointer_slot_proved", addr.is_ok(), None);
            return addr.map(|addr| (addr, bias));
        }
        guest.pair_addr(prov, user, code_base)
    }

    #[inline(always)]
    fn read_pointer_source<const OBSERVE: bool, P: EvaluationPolicy>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, words: &'a [Prov; 4],
        offset: u32, user: &[u32], code_base: u64, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Addr, Why> {
        let before = guest.lax.map(|l| l.borrow().len());
        let range = self.sources.borrow_mut().entry(words)
            .or_insert_with(|| guest.scalar_binding(words, user, code_base)).clone();
        let range = match range {
            Ok(range) => range,
            Err(why) => return rdna::decide!(P, evaluation, "range.pointer.source_proof.no_span", Err(why)),
        };
        let address = match guest.pointer_in_binding(range, offset) {
            Ok(address) => address,
            Err(why) => return rdna::decide!(P, evaluation, "range.pointer.source_proof.no_slot", Err(why)),
        };
        // G487: a live call reads a carried word as the game's memory holds it (counted unproven by the dispatch), so it never refuses here.
        if before != guest.lax.map(|l| l.borrow().len()) && !guest.is_live() {
            let why = Why::at(super::compute::refusal::IMAGE_TABLE_EXTENT, range.base + u64::from(offset));
            return rdna::decide!(P, evaluation, "range.pointer.source_proof.substituted", Err(why));
        }
        rdna::decide!(P, evaluation, "range.pointer.source_proof.proved", Ok(address))
    }

    fn record_targets<const OBSERVE: bool>(&self, guest: &GuestReader<'_, OBSERVE, impl Watch>, user: &[u32], code_base: u64) -> Vec<(RecordedBuffer, u64)> {
        // A substituted word cannot declare a view. Guest still records attempted reads for stage memo invalidation.
        let guest = GuestReader { lax: None, ..*guest };
        let watch = guest.watch;
        let mut targets = Vec::new();
        for (slot, res) in self.plan.resources.iter().enumerate() {
            let compatible = seal_range!(watch, "range.target.resource_kind", slot, res.kind, check_target_kind);
            if !route(watch, R::TargetKind, "buffer_or_table_declaration", compatible) {
                continue;
            }
            let count = res.dwords.len();
            if !route(watch, R::TargetWords, TARGET_WORDS, seal_range!(watch, "range.target.word_count", slot, count, check_target_words)) {
                continue;
            }
            let words = <&[Prov; 4]>::try_from(res.dwords.as_slice()).expect("four descriptor words");
            let scalar = res.scalar || res.kind == ResKind::ImageTable;
            let binding = seal_range!(watch, "range.target.decoded", slot, || guest.binding_vsharp_with(words, user, code_base, |known| {
                if watch.enabled() {
                    // The command plan fixes the form even when the writer
                    // has not supplied its data. The decode consumes the
                    // ordered read result: complete or still unavailable.
                    finite_partition(watch, R::TargetWords, TARGET_WORDS, [vsharp_word_count(count)],
                        "the_shader_plan_fixes_the_number_of_words_independently_of_their_contents");
                    finite_partition(watch, R::TargetDecoded, TARGET_DECODED,
                        [decoded_target(&Ok::<(), ()>(())), decoded_target(&Err::<(), ()>(()))],
                        "each_completion_of_the_ordered_reads_either_resolves_all_four_words_or_leaves_at_least_one_unproved");
                    if scalar {
                        observe_scalar_span(known, watch);
                    }
                    observe_target_descriptor(known, scalar, watch);
                    observe_target_search(watch);
                }
            }), check_target_decode);
            exact(watch, R::TargetDecoded, TARGET_DECODED, decoded_target(&binding), None);
            let Ok(v) = binding else { continue };
            // ISA §7.2.1 and §8.1.5. Only a checked, linear V# supplies a contiguous declaration here.
            let range = if scalar {
                super::guest::scalar_vsharp_range_with_linearity(&v, watch, |v| {
                    seal_range!(watch, "range.target.linear", slot, v, check_target_linear);
                    true
                }, |linear| {
                    route(watch, R::TargetLinear, TARGET_LINEAR, linear);
                }).ok()
            } else if {
                route(watch, R::TargetLinear, TARGET_LINEAR, seal_range!(watch, "range.target.linear", slot, &v, check_target_linear))
                    && super::fmtbuf::v_sharp_fields(&v).is_ok()
            } {
                seal_range!(watch, "descriptor.vsharp.oob_extent", slot, &v, vsharp_extent)
                    .and_then(|len| guest_range_with(v.base, len, watch).ok())
            } else {
                None
            };
            let nonempty = seal_range!(watch, "range.target.nonempty", slot, range, check_target_nonempty);
            route(watch, R::TargetNonempty, TARGET_NONEMPTY, nonempty.is_some());
            if let Some(range) = nonempty {
                targets.push((RecordedBuffer { slot, range }, 0));
            }
        }
        targets.sort_unstable_by_key(|(view, _)| view.range.base);
        let mut end = 0;
        for (view, prefix_end) in &mut targets {
            end = end.max(view.range.base + view.range.len);
            *prefix_end = end;
        }
        targets
    }

    /// One independent binding must own the target address. An aliased
    /// address with different active declarations needs a shader proof.
    pub(super) fn target<const OBSERVE: bool>(&self, guest: &GuestReader<'_, OBSERVE, impl Watch>, prov: &[Prov], user: &[u32], code_base: u64, base: u64) -> Option<RecordedBuffer> {
        let targets = self.targets.get_or_init(|| self.record_targets(guest, user, code_base));
        let through = targets.partition_point(|(view, _)| view.range.base <= base);
        let mut target: Option<RecordedBuffer> = None;
        let watch = guest.watch;
        for &(view, prefix_end) in targets[..through].iter().rev() {
            if !route(watch, R::TargetPrefix, TARGET_PREFIX, seal_range!(watch, "range.target.prefix", view.slot, (base, prefix_end), check_target_prefix)) {
                break;
            }
            let words = self.plan.resources[view.slot].dwords.as_slice();
            let intersects = seal_range!(watch, "range.target.membership", view.slot,
                (base, view.range.base + view.range.len), check_target_membership);
            if !route(watch, R::TargetMembership, TARGET_MEMBERSHIP, intersects)
                || !route(watch, R::TargetIndependent, "not_the_pointer_source",
                    seal_range!(watch, "range.target.independent", view.slot, (prov, words), check_target_independent)) {
                continue;
            }
            if let Some(prior) = target {
                let same = seal_range!(watch, "range.target.identity", view.slot,
                    (prior.range, view.range, self.plan.resources[prior.slot].dwords.as_slice(), words), check_target_identity);
                if !exact(watch, R::TargetIdentity, "matching_declaration_identity", same, Some(view.slot as u64)) {
                    return None;
                }
            }
            // The same provenance and span can appear in multiple uses (for example, scalar and vector).
            let earlier = earliest_slot_with(view.slot, target.map(|prior| prior.slot), watch);
            if earlier {
                target = Some(view);
            }
        }
        target
    }

    pub(super) fn global_range<const OBSERVE: bool>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, res: &'a Resource, user: &[u32], code_base: u64, table_bytes: Option<Option<u64>>,
    ) -> Result<(u64, Option<u64>), Why> {
        evaluate_range!(guest.watch, "ranges.rs::RecordedBindings::global_range", "range.global.pointer",
            "ordered guest pointer resolution and command-local extent", Self::global_range_evaluated,
            self, guest, res, user, code_base, table_bytes)
    }

    #[inline(always)]
    pub(super) fn global_range_evaluated<const OBSERVE: bool, P: EvaluationPolicy>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, res: &'a Resource, user: &[u32], code_base: u64,
        table_bytes: Option<Option<u64>>, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<(u64, Option<u64>), Why> {
        let result = self.global_range_decision(guest, res, user, code_base, table_bytes, evaluation);
        rdna::consume_decision!(P, evaluation, "range.global.use", result)
    }

    #[inline(always)]
    fn global_range_decision<const OBSERVE: bool, P: EvaluationPolicy>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, res: &'a Resource, user: &[u32], code_base: u64,
        table_bytes: Option<Option<u64>>, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<(u64, Option<u64>), Why> {
        let watch = guest.watch;
        let empty = decide_empty_global_table(table_bytes, evaluation);
        if route(watch, R::GlobalEmptyTable, "empty_backing", empty) {
            return Ok((0, Some(0)));
        }
        let before = guest.lax.map(|l| l.borrow().len());
        let (addr, bias) = self.resolve_global_pointer(guest, res, user, code_base, table_bytes, before, evaluation)?;
        let base = decide_global_bias(addr, bias, evaluation);
        exact(watch, R::GlobalBias, GLOBAL_BIAS, base.is_some(), Some(addr));
        let base = base.ok_or_else(|| Why::at("buffer_range_out_of_address_space", addr))?;
        let align = route(watch, R::GlobalAligned, GLOBAL_ALIGNMENT, decide_global_alignment(res.scalar, table_bytes, evaluation));
        let base = if align { base & !3 } else { base };
        let table_bytes = decide_global_table(table_bytes, evaluation);
        route(watch, R::GlobalTable, "folded_table_span", table_bytes.is_some());
        if let Some(bytes) = table_bytes {
            return Ok((base, bytes));
        }
        let proof = super::compute::global_extent(res);
        // G487: a live call's carried word is the game's own memory, so the pointer read still counts as authoritative (the sealed decision runs as before).
        let untouched = decide_global_provenance(before, guest.lax.map(|l| l.borrow().len()), evaluation) || guest.is_live();
        let declared = if exact(watch, R::GlobalProof, "pointer_read_without_substitution", untouched, Some(base)) {
            self.target(guest, &res.dwords, user, code_base, base).and_then(|view| view.remaining_with(base, watch))
        } else {
            None
        };
        if !exact(watch, R::GlobalExtent, GLOBAL_EXTENT, decide_global_extent(proof, declared, evaluation), proof) {
            return Err(Why::at("buffer_access_outside_binding", base));
        }
        Ok((base, proof.or(declared)))
    }

    #[inline(always)]
    fn resolve_global_pointer<const OBSERVE: bool, P: EvaluationPolicy>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, res: &'a Resource, user: &[u32],
        code_base: u64, table_bytes: Option<Option<u64>>, before: Option<usize>, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<(u64, u32), Why> {
        let watch = guest.watch;
        match self.pointer(guest, &res.dwords, user, code_base) {
            Ok((Addr::Known(addr), bias)) => {
                if watch.enabled() {
                    let resolved = GlobalResolution::Known.passes();
                    let outcome = if before == guest.lax.map(|log| log.borrow().len()) {
                        RangeOutcome::Exact(resolved)
                    } else {
                        observe_missing_global(bias, res, table_bytes.is_some(), watch);
                        RangeOutcome::Tainted { pass: resolved, source: "held_global_pointer" }
                    };
                    branch(watch, R::GlobalPointer, GLOBAL_POINTER, resolved, outcome, Some(addr));
                }
                rdna::decide!(P, evaluation, "range.global.pointer.known", Ok((addr, bias)))
            }
            Ok((Addr::Gpu(chain), bias)) => {
                exact(watch, R::GlobalPointer, GLOBAL_POINTER, GlobalResolution::Device.passes(), Some(chain.base));
                if watch.enabled() {
                    observe_missing_global(bias, res, table_bytes.is_some(), watch);
                }
                rdna::decide!(P, evaluation, "range.global.pointer.deferred",
                    Err(Why::at(super::compute::refusal::DESC_GPU_GLOBAL_POINTER, chain.base)))
            }
            Err(why) => {
                exact(watch, R::GlobalPointer, GLOBAL_POINTER, GlobalResolution::Unavailable.passes(), why.addr);
                if watch.enabled() && matches!(why.verdict, super::compute::refusal::DESC_GPU_WRITTEN_LOAD
                    | super::compute::refusal::UNRUN_WRITER_READ | super::compute::refusal::DESC_NOT_PROVEN
                    | super::issue::seam::hole::ARENA_GAP)
                {
                    let bias = match res.dwords.as_slice() {
                        [Prov::PtrLo(lo, bias), Prov::PtrHi(hi, other)] if lo == hi && bias == other => *bias,
                        _ => 0, // GuestReader::pair_addr uses zero bias for its other forms.
                    };
                    observe_missing_global(bias, res, table_bytes.is_some(), watch);
                }
                rdna::decide!(P, evaluation, "range.global.pointer.unavailable", Err(why))
            }
        }
    }
}

#[inline(always)]
fn decide_pointer_source<'a, P: EvaluationPolicy>(prov: &'a [Prov], evaluation: &mut Evaluation<'_, P>) -> Option<(&'a [Prov; 4], u32, u32)> {
    match RecordedBindings::source(prov) {
        Some(source) => rdna::decide!(P, evaluation, "range.pointer.source_pair.direct", Some(source)),
        None => rdna::decide!(P, evaluation, "range.pointer.source_pair.general", None),
    }
}

#[inline(always)]
fn decide_empty_global_table<P: EvaluationPolicy>(table: Option<Option<u64>>, evaluation: &mut Evaluation<'_, P>) -> bool {
    if table == Some(Some(0)) {
        rdna::decide!(P, evaluation, "range.global.empty_table.empty", true)
    } else {
        rdna::decide!(P, evaluation, "range.global.empty_table.other", false)
    }
}

#[inline(always)]
fn decide_global_bias<P: EvaluationPolicy>(base: u64, bias: u32, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    match biased_address(base, bias) {
        Some(address) => rdna::decide!(P, evaluation, "range.global.bias.fits", Some(address)),
        None => rdna::decide!(P, evaluation, "range.global.bias.exceeds", None),
    }
}

#[inline(always)]
fn decide_global_alignment<P: EvaluationPolicy>(
    scalar: bool, table: Option<Option<u64>>, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if align_global(scalar, table.is_some()) {
        rdna::decide!(P, evaluation, "range.global.scalar_alignment.dword", true)
    } else {
        rdna::decide!(P, evaluation, "range.global.scalar_alignment.byte", false)
    }
}

#[inline(always)]
fn decide_global_table<P: EvaluationPolicy>(table: Option<Option<u64>>, evaluation: &mut Evaluation<'_, P>) -> Option<Option<u64>> {
    match table {
        Some(span) => rdna::decide!(P, evaluation, "range.global.table.folded", Some(span)),
        None => rdna::decide!(P, evaluation, "range.global.table.plain", None),
    }
}

#[inline(always)]
fn decide_global_provenance<P: EvaluationPolicy>(
    before: Option<usize>, after: Option<usize>, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if before == after {
        rdna::decide!(P, evaluation, "range.global.no_substitution.authoritative", true)
    } else {
        rdna::decide!(P, evaluation, "range.global.no_substitution.substituted", false)
    }
}

#[inline(always)]
fn decide_global_extent<P: EvaluationPolicy>(
    reach: Option<u64>, declared: Option<u64>, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if global_extent_fits(reach, declared) {
        rdna::decide!(P, evaluation, "range.global.extent.fits", true)
    } else {
        rdna::decide!(P, evaluation, "range.global.extent.exceeds", false)
    }
}

pub(in crate::gpu::native_frame) const GLOBAL_POINTER: &str = "resolved_guest_pointer";
const GLOBAL_BIAS: &str = "biased_guest_address_fits";
const GLOBAL_ALIGNMENT: &str = "scalar_or_table";
const GLOBAL_EXTENT: &str = "proved_reach_fits_declaration";

fn biased_address(addr: u64, bias: u32) -> Option<u64> {
    addr.checked_add(u64::from(bias)).filter(|&base| guest_base_fits(base))
}

fn align_global(scalar: bool, table: bool) -> bool { scalar || table }

fn global_extent_fits(reach: Option<u64>, declared: Option<u64>) -> bool {
    reach.zip(declared).is_none_or(|(reach, len)| reach <= len)
}

#[derive(Clone, Copy)]
enum GlobalResolution { Known, Device, Unavailable }

impl GlobalResolution {
    fn passes(self) -> bool { matches!(self, Self::Known) }
}

fn observe_missing_global(bias: u32, res: &Resource, table: bool, watch: impl Watch) {
    // These are the result classes of the ordered reader, independent of
    // the bit patterns in unresolved pointer words. The actual fail edge
    // above still returns its original refusal.
    finite_partition(watch, R::GlobalPointer, GLOBAL_POINTER,
        [GlobalResolution::Known, GlobalResolution::Device, GlobalResolution::Unavailable].map(GlobalResolution::passes),
        "ordered_guest_resolution_returns_a_known_address_or_it_returns_a_deferred_chain_or_a_refusal");
    watch.under_proof("device_pointer_resolves_to_guest_address", || {
        let bases = prefix(GUEST_END - 1, Some(GUEST_END - 1 - u64::from(bias)),
            |addr| biased_address(addr, bias).is_some());
        partition(watch, R::GlobalBias, GLOBAL_BIAS, bases,
            "fixed_bias_moves_every_resolved_address_monotonically_toward_the_48_bit_limit");
        finite_partition(watch, R::GlobalAligned, GLOBAL_ALIGNMENT, [align_global(res.scalar, table)],
            "the_fixed_scalar_and_table_selectors_choose_alignment_independently_of_the_missing_address_after_bias_fits");
        if !table {
            observe_target_search(watch);
            watch.under_proof("pointer_is_unsubstituted_and_target_lookup_has_completed", || {
                let reach = super::compute::global_extent(res);
                if let Some(at) = reach.filter(|&at| at > 1) {
                    relation_partition(watch, R::GlobalExtent, GLOBAL_EXTENT,
                        global_extent_fits(reach, None) && global_extent_fits(reach, Some(at))
                            && !global_extent_fits(reach, Some(at - 1)),
                        "no independent declaration or a positive remaining length in a checked guest declaration",
                        "declaration absent or remaining length >= the fixed shader reach",
                        "selection_proves_a_positive_remaining_length_and_fixed_finite_reach_cuts_that_domain_once");
                } else {
                    finite_partition(watch, R::GlobalExtent, GLOBAL_EXTENT, [global_extent_fits(reach, Some(1))],
                        "no_finite_reach_or_reach_at_most_one_byte_fits_every_positive_remaining_length_or_absent_declaration");
                }
            });
        }
    });
}

const BACKING_EMPTY: &str = "empty_table";
const BACKING_WIDTH: &str = "bounded_fold_width";
const BACKING_ORIGIN: &str = "origin_does_not_underflow";
const BACKING_MEMBERSHIP: &str = "origin_in_view";
const BACKING_TABLE_FITS: &str = "table_end_fits";
const BACKING_REACH_FITS: &str = "sibling_reach_fits";
pub(in crate::gpu::native_frame) const BACKING_REACH: &str = "bounded_siblings";

fn empty_backing(entries: u64) -> bool { entries == 0 }

fn backing_end(entries: u64, bias: u32) -> u64 {
    entries.saturating_mul(32).saturating_add(u64::from(bias))
}

fn bounded_backing(end: u64) -> Option<u32> { u32::try_from(end).ok() }

fn backing_origin(base: u64, bias: u64) -> Option<u64> { base.checked_sub(bias) }

fn reach_fits(bytes: u64, declared: Option<u64>) -> bool { declared.is_none_or(|len| bytes <= len) }

/// The table source was missing. Evaluate the downstream range domains
/// conditional on the real source and declaration guards succeeding.
pub(super) fn observe_missing_backing(watch: impl Watch) {
    if !watch.enabled() { return; }
    finite_partition(watch, R::BackingEmpty, BACKING_EMPTY, [0, 1].map(empty_backing),
        "the_fold_distinguishes_only_zero_entries_from_positive_entries");
    watch.under_proof("nonempty_table_contributes_to_sibling_backing", || {
        let max_entries = u64::from(u32::MAX) / 32;
        relation_partition(watch, R::BackingByteWidth, BACKING_WIDTH,
            bounded_backing(backing_end(max_entries, 31)).is_some()
                && bounded_backing(backing_end(max_entries, 32)).is_none()
                && bounded_backing(backing_end(u64::MAX, 0)).is_none(),
            "positive entry count and u32 bias accepted by the source route, including the unbounded fold input",
            "entries <= (u32::MAX - bias) / 32",
            "scaled_entry_count_is_monotone_and_any_saturated_end_exceeds_u32_width");
    });
    watch.under_proof("table_source_supplies_an_independent_declaration", || {
        relation_partition(watch, R::BackingOrigin, BACKING_ORIGIN,
            backing_origin(32, 32).is_some() && backing_origin(31, 32).is_none(),
            "table base and bias admitted by the source",
            "base >= bias",
            "checked_sub_is_defined_exactly_when_the_subtrahend_does_not_exceed_the_base");
        watch.under_proof("table_origin_subtraction_succeeds_and_declaration_is_checked", || {
            let first = GuestRange { base: 1, len: 1 };
            let agrees = [0, 1, 2, 3].map(|origin| declared_remaining(first, origin).is_some())
                == [false, true, true, false];
            for (rule, id) in [(R::TargetRemaining, TARGET_REMAINING), (R::BackingMembership, BACKING_MEMBERSHIP)] {
                relation_partition(watch, rule, id, agrees,
                    "nonnegative origin with a checked declaration",
                    "declaration.base <= origin <= declaration.end",
                    "the_lower_subtraction_excludes_earlier_origins_and_the_upper_subtraction_excludes_only_origins_past_the_end");
            }
        });
    });
    for (rule, id, premise) in [
        (R::BackingTableFits, BACKING_TABLE_FITS, "backing_exists_and_declarations_do_not_conflict"),
        (R::BackingReachFits, BACKING_REACH_FITS, "backing_exists_declarations_do_not_conflict_table_fits_and_sibling_reach_is_finite"),
    ] {
        watch.under_proof(premise, || {
            relation_partition(watch, rule, id,
                reach_fits(u64::MAX, None) && reach_fits(1, Some(1)) && !reach_fits(2, Some(1)),
                "folded extent and optional checked declaration length after preceding fold guards",
                "no declaration or extent <= declaration length",
                "without_a_declaration_the_check_is_uniform_and_with_one_the_unsigned_comparison_has_one_cut");
        });
    }
}

/// Fold table spans together with the independent reach of sibling instructions.
/// An empty row contributes no table reads, but cannot erase a sibling access.
pub(super) struct TableBackings {
    views: Vec<Option<TableBacking>>,
}

#[derive(Clone, Copy)]
struct TableBacking {
    reach: BackingReach,
    table_end: u64,
    declared: Option<(RecordedBuffer, u64)>,
    conflicting: bool,
}

impl TableBackings {
    pub(super) fn new(plan: &Plan) -> Self {
        let mut views = Vec::new();
        if !plan.table_siblings.is_empty() {
            views.resize(plan.resources.len(), None);
            for &(resource, reach) in &plan.table_siblings {
                views[resource] = Some(TableBacking { reach, table_end: 0, declared: None, conflicting: false });
            }
        }
        Self { views }
    }

    pub(super) fn include(&mut self, backing: usize, bias: u32, entries: u64) {
        self.include_with(backing, bias, entries, ());
    }

    pub(super) fn include_with(&mut self, backing: usize, bias: u32, entries: u64, watch: impl Watch) {
        evaluate_range!(watch, "ranges.rs::TableBackings::include", "range.backing.empty",
            "accepted table source and selected command-local backing", Self::include_evaluated, self, backing, bias, entries, watch);
    }

    #[inline(always)]
    pub(super) fn include_evaluated<P: EvaluationPolicy>(
        &mut self, backing: usize, bias: u32, entries: u64, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
    ) {
        self.include_decision(backing, bias, entries, watch, evaluation);
        rdna::consume_decision!(P, evaluation, "range.backing.include", ())
    }

    #[inline(always)]
    fn include_decision<P: EvaluationPolicy>(
        &mut self, backing: usize, bias: u32, entries: u64, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
    ) {
        if route(watch, R::BackingEmpty, BACKING_EMPTY, decide_empty_backing(entries, evaluation)) {
            return;
        }
        let view = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
        let end = backing_end(entries, bias);
        view.table_end = view.table_end.max(end);
        view.reach = include_backing_reach(view.reach, end, watch, evaluation);
    }

    pub(super) fn declare(&mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer) {
        self.declare_with(backing, base, table_bias, view, ());
    }

    pub(super) fn declare_with(&mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer, watch: impl Watch) {
        evaluate_range!(watch, "ranges.rs::TableBackings::declare", "range.backing.origin",
            "actual table source and its backing declaration", Self::declare_evaluated, self, backing, base, table_bias, view, watch);
    }

    #[inline(always)]
    pub(super) fn declare_evaluated<P: EvaluationPolicy>(
        &mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer,
        watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
    ) {
        self.declare_decision(backing, base, table_bias, view, watch, evaluation);
        rdna::consume_decision!(P, evaluation, "range.backing.declare", ())
    }

    #[inline(always)]
    fn declare_decision<P: EvaluationPolicy>(
        &mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer,
        watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
    ) {
        let origin = decide_backing_origin(base, table_bias, evaluation);
        route(watch, R::BackingOrigin, BACKING_ORIGIN, origin.is_some());
        let Some(origin) = origin else { return };
        let remaining = decide_backing_membership(view, origin, watch, evaluation);
        route(watch, R::BackingMembership, BACKING_MEMBERSHIP, remaining.is_some());
        if let Some(remaining) = remaining {
            let backing = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
            let same = decide_backing_agreement(backing.declared, (view, remaining), evaluation);
            if !exact(watch, R::BackingDeclare, "declarations_match", same, Some(remaining)) {
                backing.conflicting = true;
            }
            backing.declared = Some((view, remaining));
        }
    }

    /// Outer None means no table uses this backing.
    pub(super) fn bytes(&self, resource: usize) -> Result<Option<Option<u64>>, &'static str> {
        self.bytes_with(resource, ())
    }

    pub(super) fn bytes_with(&self, resource: usize, watch: impl Watch) -> Result<Option<Option<u64>>, &'static str> {
        evaluate_range!(watch, "ranges.rs::TableBackings::bytes", "range.backing.present",
            "command-local table declarations and the selected backing", Self::bytes_evaluated, self, resource, watch)
    }

    #[inline(always)]
    pub(super) fn bytes_evaluated<P: EvaluationPolicy>(
        &self, resource: usize, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Option<Option<u64>>, &'static str> {
        let bytes = self.bytes_decision(resource, watch, evaluation);
        rdna::consume_decision!(P, evaluation, "range.backing.bytes", bytes)
    }

    #[inline(always)]
    fn backing_view<P: EvaluationPolicy>(&self, resource: usize, evaluation: &mut Evaluation<'_, P>) -> Option<TableBacking> {
        match self.views.get(resource).copied().flatten() {
            Some(view) => rdna::decide!(P, evaluation, "range.backing.present.yes", Some(view)),
            None => rdna::decide!(P, evaluation, "range.backing.present.no", None),
        }
    }

    #[inline(always)]
    fn bytes_decision<P: EvaluationPolicy>(
        &self, resource: usize, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Option<Option<u64>>, &'static str> {
        let view = self.backing_view(resource, evaluation);
        route(watch, R::BackingPresent, "table_sibling_backing", view.is_some());
        let Some(view) = view else { return Ok(None) };
        if !exact(watch, R::BackingConflict, "no_conflicting_declaration", decide_backing_conflict(view, evaluation), Some(resource as u64)) {
            return Err("buffer_binding_ambiguous");
        }
        if !exact(watch, R::BackingTableFits, BACKING_TABLE_FITS, decide_table_fits(view, evaluation), Some(view.table_end)) {
            return Err("buffer_access_outside_binding");
        }
        let bytes = decide_backing_extent(view, watch, evaluation)?;
        if watch.enabled() {
            let route = match (view.reach, view.declared) {
                (BackingReach::Empty, _) => "empty_sibling_reach",
                (BackingReach::End(_), _) => "finite_sibling_reach",
                (BackingReach::Unknown, Some(_)) => "independent_declaration_extent",
                (BackingReach::Unknown, None) => "no_proved_backing_extent",
            };
            let taken = bytes.is_some();
            branch(watch, R::BackingExtent, "backing_extent_proved", taken, RangeOutcome::Selector { taken, route }, None);
        }
        Ok(Some(bytes))
    }
}

#[inline(always)]
fn decide_empty_backing<P: EvaluationPolicy>(entries: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if empty_backing(entries) {
        rdna::decide!(P, evaluation, "range.backing.empty.empty", true)
    } else {
        rdna::decide!(P, evaluation, "range.backing.empty.nonempty", false)
    }
}

#[inline(always)]
fn decide_backing_width<P: EvaluationPolicy>(end: u64, evaluation: &mut Evaluation<'_, P>) -> Option<u32> {
    match bounded_backing(end) {
        Some(end) => rdna::decide!(P, evaluation, "range.backing.byte_width.fits", Some(end)),
        None => rdna::decide!(P, evaluation, "range.backing.byte_width.exceeds", None),
    }
}

#[inline(always)]
fn decide_backing_origin<P: EvaluationPolicy>(base: u64, bias: u64, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    match backing_origin(base, bias) {
        Some(base) => rdna::decide!(P, evaluation, "range.backing.origin.fits", Some(base)),
        None => rdna::decide!(P, evaluation, "range.backing.origin.underflows", None),
    }
}

#[inline(always)]
fn decide_backing_membership<P: EvaluationPolicy>(
    view: RecordedBuffer, origin: u64, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> Option<u64> {
    match view.remaining_with(origin, watch) {
        Some(bytes) => rdna::decide!(P, evaluation, "range.backing.membership.inside", Some(bytes)),
        None => rdna::decide!(P, evaluation, "range.backing.membership.outside", None),
    }
}

#[inline(always)]
fn decide_backing_agreement<P: EvaluationPolicy>(
    declared: Option<(RecordedBuffer, u64)>, fresh: (RecordedBuffer, u64), evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if declared.is_none_or(|prior| prior == fresh) {
        rdna::decide!(P, evaluation, "range.backing.declarations_agree.compatible", true)
    } else {
        rdna::decide!(P, evaluation, "range.backing.declarations_agree.conflict", false)
    }
}

#[inline(always)]
fn decide_backing_conflict<P: EvaluationPolicy>(view: TableBacking, evaluation: &mut Evaluation<'_, P>) -> bool {
    if view.conflicting {
        rdna::decide!(P, evaluation, "range.backing.no_conflict.ambiguous", false)
    } else {
        rdna::decide!(P, evaluation, "range.backing.no_conflict.clear", true)
    }
}

#[inline(always)]
fn decide_table_fits<P: EvaluationPolicy>(view: TableBacking, evaluation: &mut Evaluation<'_, P>) -> bool {
    if reach_fits(view.table_end, view.declared.map(|(_, len)| len)) {
        rdna::decide!(P, evaluation, "range.backing.table_fits.within", true)
    } else {
        rdna::decide!(P, evaluation, "range.backing.table_fits.exceeds", false)
    }
}

#[inline(always)]
fn decide_reach_fits<P: EvaluationPolicy>(bytes: u64, declared: Option<u64>, evaluation: &mut Evaluation<'_, P>) -> bool {
    if reach_fits(bytes, declared) {
        rdna::decide!(P, evaluation, "range.backing.reach_fits.within", true)
    } else {
        rdna::decide!(P, evaluation, "range.backing.reach_fits.exceeds", false)
    }
}

#[inline(always)]
fn include_backing_reach<P: EvaluationPolicy>(
    prior: BackingReach, end: u64, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> BackingReach {
    if prior == BackingReach::Unknown {
        return rdna::decide!(P, evaluation, "range.backing.reach.prior_unknown", BackingReach::Unknown);
    }
    let bytes = decide_backing_width(end, evaluation);
    route(watch, R::BackingByteWidth, BACKING_WIDTH, bytes.is_some());
    match (prior, bytes) {
        (_, None) => rdna::decide!(P, evaluation, "range.backing.reach.width_unknown", BackingReach::Unknown),
        (BackingReach::End(prior), Some(end)) => rdna::decide!(P, evaluation, "range.backing.reach.extended", BackingReach::End(prior.max(end))),
        (_, Some(end)) => rdna::decide!(P, evaluation, "range.backing.reach.first", BackingReach::End(end)),
    }
}

#[inline(always)]
fn decide_backing_extent<P: EvaluationPolicy>(
    view: TableBacking, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> Result<Option<u64>, &'static str> {
    let declared = view.declared.map(|(_, len)| len);
    match view.reach {
        BackingReach::Empty => {
            route(watch, R::BackingReach, BACKING_REACH, true);
            rdna::decide!(P, evaluation, "range.backing.extent_route.empty", Ok(Some(0)))
        }
        BackingReach::End(bytes) => {
            route(watch, R::BackingReach, BACKING_REACH, true);
            let bytes = u64::from(bytes);
            if !exact(watch, R::BackingReachFits, BACKING_REACH_FITS, decide_reach_fits(bytes, declared, evaluation), Some(bytes)) {
                return Err("buffer_access_outside_binding");
            }
            rdna::decide!(P, evaluation, "range.backing.extent_route.finite", Ok(Some(bytes)))
        }
        BackingReach::Unknown => match declared {
            Some(len) => {
                route(watch, R::BackingReach, BACKING_REACH, false);
                rdna::decide!(P, evaluation, "range.backing.extent_route.declared", Ok(Some(len)))
            }
            None => {
                route(watch, R::BackingReach, BACKING_REACH, false);
                rdna::decide!(P, evaluation, "range.backing.extent_route.unproved", Ok(None))
            }
        },
    }
}

pub(super) fn require_bytes(size: Option<u64>, kind: ResKind) -> Result<u64, &'static str> {
    require_bytes_with(size, kind, ())
}

pub(super) fn require_bytes_with(size: Option<u64>, kind: ResKind, watch: impl Watch) -> Result<u64, &'static str> {
    let result = evaluate_range!(watch, "ranges.rs::require_bytes", "range.require_bytes",
        "resolved extent and requested binding class", checked_bytes, size, kind);
    exact(watch, R::RequiredBytes, "finite_byte_span_required", result.is_ok(), size);
    result
}

#[inline(always)]
fn decide_bytes<P: EvaluationPolicy>(size: Option<u64>, kind: ResKind, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    match size {
        Some(size) => rdna::decide!(P, evaluation, "range.require_bytes.finite", Ok(size)),
        None if kind == ResKind::Global => rdna::decide!(P, evaluation, "range.require_bytes.unbounded_global", Err(refusal::BUFFER_UNBOUNDED_GLOBAL)),
        None => rdna::decide!(P, evaluation, "range.require_bytes.unbounded", Err(refusal::BUFFER_UNBOUNDED)),
    }
}

#[inline(always)]
pub(super) fn checked_bytes<P: EvaluationPolicy>(size: Option<u64>, kind: ResKind, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_bytes(size, kind, evaluation);
    rdna::consume_decision!(P, evaluation, "range.require_bytes.use", result)
}
pub(super) const STORAGE_SUM: &str = "storage_prefix_sum_fits_u64";
pub(super) const STORAGE_BIAS: &str = "storage_prefix_fits_shader_width";
pub(super) const STORAGE_POSITIVE: &str = "storage_range_is_positive";
pub(super) const STORAGE_LIMIT: &str = "storage_range_fits_device_limit";
pub(super) const STORAGE_END: &str = "storage_end_fits_u64";
// Draw prepare_group skips empty address bindings and either refuses
// buffer_empty or installs a null buffer for the others. The storage bind
// then refuses buffer_null_descriptor_unavailable or returns the null
// descriptor in place_buffer. Compute place_with first validates the guest
// span, then refuses buffer_null_descriptor_unavailable or returns an empty
// Placed before arena lookup. Both routes leave the window with len > 0.
pub(super) const STORAGE_POSITIVE_DOMAIN: &str =
    "empty_draw_and_compute_bindings_bypass_the_window_and_nonnegative_bias_cannot_cancel_positive_length";

fn storage_prefix(offset: u64, align: u64) -> (u64, u64) {
    let aligned = offset & !(align - 1);
    (aligned, offset - aligned)
}

fn storage_sum(bias: u64, len: u64) -> Option<u64> { bias.checked_add(len) }
fn storage_bias(bias: u64) -> Result<u32, std::num::TryFromIntError> { u32::try_from(bias) }
fn storage_positive(range: u64) -> bool { range != 0 }
fn storage_limit(range: u64, max: u64) -> bool { range <= max }
fn storage_end(offset: u64, len: u64) -> bool { offset.checked_add(len).is_some() }

/// Rebase the end check by the aligned part of the offset. If q is the
/// aligned offset, b the bias and s = b + len, offset + len is q + s.
/// Every q (0, align, ..., last_aligned) admits the same interval of s:
/// fixed positive len leaves b in 0..=min(align-1, u32::MAX, max-len).
fn guarded_storage_end(len: u64, align: u64, max: u64) -> Option<RangeOutcome> {
    let (last_aligned, largest_bias) = storage_prefix(u64::MAX, align);
    let largest_sum = len + largest_bias.min(u32::MAX.into()).min(max.checked_sub(len)?);
    let passes = |aligned, sum| storage_end(aligned + (sum - len), len);
    // For each q, the surviving sums are contiguous. Intersect the sum
    // threshold with that interval and test both endpoints of each class.
    let cuts = [0, last_aligned].map(|aligned| {
        prefix(largest_sum - len, (u64::MAX - aligned).checked_sub(len),
            |delta| passes(aligned, len + delta))
    });
    Some(if cuts.iter().any(|cut| matches!(cut, RangeOutcome::Unresolved(_))) {
        RangeOutcome::Unresolved("storage_end_partition_disagrees_with_native_predicate")
    } else if passes(last_aligned, largest_sum) {
        RangeOutcome::Finite { encodings: 1, pass_bits: 1 }
    } else {
        // q=0 passes for every surviving sum. The final block contains a
        // failing class if its largest sum exceeds MAX - last_aligned.
        RangeOutcome::Relation {
            domain: "q any aligned offset; s in len..=len+min(align-1,u32::MAX,max-len) for fixed positive len<=max",
            passes_if: "s <= u64::MAX - q, with q = offset - bias and s = bias + len",
        }
    })
}

/// A known positive length with no placed buffer. Vulkan's
/// minStorageBufferOffsetAlignment is a power of two, so its low bits give
/// every bias once per alignment block. A missing length needs a separate
/// proof of its reachable input domain.
pub(super) fn observe_unplaced_storage(len: Option<u64>, align: u64, max: u64, watch: impl Watch) {
    let Some(len) = len.filter(|&len| len > 0 && watch.enabled()) else { return };
    let largest_bias = storage_prefix(u64::MAX, align).1;
    let sums = prefix(largest_bias, Some(u64::MAX - len), |bias| storage_sum_fits(bias, len));
    partition(watch, R::StorageSum, STORAGE_SUM, sums, "checked_add_is_defined_exactly_through_max_minus_the_other_addend");

    let bias_after_sum = largest_bias.min(u64::MAX - len);
    watch.under_proof("prefix_sum_exists", || {
        let widths = prefix(bias_after_sum, Some(u32::MAX.into()), |bias| storage_bias(bias).is_ok());
        partition(watch, R::StorageBias, STORAGE_BIAS, widths,
            "power_of_two_alignment_yields_every_residue_and_fitting_sum_clips_the_prefix");
    });
    watch.under_proof("prefix_sum_exists_and_prefix_fits_shader_width", || {
        // Surviving biases start at zero and increment by one.
        let largest_bias = bias_after_sum.min(u64::from(u32::MAX));
        let hi = len + largest_bias;
        let positive = storage_positive(len) && storage_positive(hi);
        finite_partition(watch, R::StoragePositive, STORAGE_POSITIVE, [positive], STORAGE_POSITIVE_DOMAIN);
        if positive {
            watch.under_proof("prefix_sum_is_positive", || {
                let ranges = prefix(hi - len, max.checked_sub(len), |delta| storage_limit(len + delta, max));
                partition(watch, R::StorageLimit, STORAGE_LIMIT, ranges,
                    "positive_prefix_sums_are_contiguous_and_bounded_by_the_offered_limit_after_rebasing_to_the_minimum");
            });
        }
    });
    if let Some(ends) = guarded_storage_end(len, align, max) {
        watch.under_proof("prefix_sum_exists_and_prefix_fits_shader_width_and_range_is_positive_and_within_limit", || {
            partition(watch, R::StorageEnd, STORAGE_END, ends,
                "each_aligned_block_admits_the_same_contiguous_guarded_sums_and_end_is_checked_add_of_aligned_offset_and_sum");
        });
    }
}

/// `SeamCompute::place_with` checks the guest span, takes the empty binding
/// exit, then checks the device limit and the shader's u32 length before
/// calling `Arena::locate`. VkPhysicalDeviceLimits defines maxStorageBufferRange
/// as the "maximum value that can be specified in the range member" of a
/// storage descriptor. Compute checks the logical length here and the biased
/// range at StorageLimit.
pub(super) fn observe_missing_compute_storage(
    arena: &dyn Arena, base: u64, align: u64, max: u64, watch: impl Watch,
) {
    if !watch.enabled() || !guest_base_fits(base) { return; }
    let cap = (GUEST_END - base).min(max).min(u64::from(u32::MAX));
    if cap == 0 { return; }
    let locate = |len| arena.locate(GuestRange { base, len });
    // Replay's GpuArena::locate uses FrameSpace::place_read. At a fixed
    // base, LiveTable::find requires containment in one run and in the
    // current frame's live bytes. Frame space instead requires one block
    // with written coverage and is allocated only outside the live blocks.
    // Both tests accept prefixes, with one buffer and offset for all lengths.
    let (len, offset) = if let Ok(placed) = locate(cap) {
        (cap, placed.offset)
    } else {
        if cap == 1 { return; }
        let Ok(first) = locate(1) else { return };
        let mut accepted = 1;
        let mut refused = cap;
        while refused - accepted > 1 {
            let candidate = accepted + (refused - accepted) / 2;
            if locate(candidate).is_ok() {
                accepted = candidate;
            } else {
                refused = candidate;
            }
        }
        (accepted, first.offset)
    };

    // Lengths 1..=len reach the window at this one offset. Each
    // varying predicate cuts a prefix of the preceding domain, rebased at
    // length one. Test the real predicate at the ends of its nonempty classes.
    watch.under_proof("compute_storage_descriptor_with_positive_length_passing_guest_device_shader_and_arena_guards", || {
        let (_, bias) = storage_prefix(offset, align);
        let lengths = len - 1;
        let sum_cap = u64::MAX - bias;
        partition(watch, R::StorageSum, STORAGE_SUM,
            prefix(lengths, sum_cap.checked_sub(1), |delta| storage_sum_fits(bias, delta + 1)),
            "fixed_offset_checked_add_accepts_lengths_through_u64_max_minus_bias");

        let sum_len = len.min(sum_cap);
        if sum_len == 0 { return; }
        let fits = storage_bias(bias).is_ok();
        finite_partition(watch, R::StorageBias, STORAGE_BIAS, [fits], "one_placed_offset_has_one_alignment_bias");
        if !fits { return; }
        let positive = storage_positive(bias + 1) && storage_positive(bias + sum_len);
        finite_partition(watch, R::StoragePositive, STORAGE_POSITIVE, [positive], STORAGE_POSITIVE_DOMAIN);
        if !positive { return; }

        let limit = max.checked_sub(bias);
        partition(watch, R::StorageLimit, STORAGE_LIMIT,
            prefix(sum_len - 1, limit.and_then(|limit| limit.checked_sub(1)), |delta| storage_limit(bias + delta + 1, max)),
            "biased_range_is_monotone_in_length_at_the_placed_offset");
        let end_len = sum_len.min(limit.unwrap_or(0));
        if end_len == 0 { return; }
        partition(watch, R::StorageEnd, STORAGE_END,
            prefix(end_len - 1, (u64::MAX - offset).checked_sub(1), |delta| storage_end(offset, delta + 1)),
            "fixed_offset_checked_add_accepts_lengths_through_u64_max_minus_offset");
    });
}

fn storage_sum_fits(bias: u64, len: u64) -> bool { storage_sum(bias, len).is_some() }

/// Vulkan VUID-VkDescriptorBufferInfo-offset-00340 and range-00342: the
/// range is at most "the size of buffer minus offset". 00341 requires a positive
/// range. The shader's logical length stays separate from the aligned prefix.
/// VUID-VkWriteDescriptorSet-descriptorType-00328 requires "a multiple of"
/// the offered alignment. The engine uses the maxStorageBufferRange bound
/// from VUID-VkWriteDescriptorSet-descriptorType-00333 for this route.
#[cfg(test)]
pub(super) fn storage_window(offset: u64, len: u64, align: u64, max: u64) -> Result<(u64, u64, u32), &'static str> {
    storage_window_with(offset, len, align, max, ())
}

pub(super) fn storage_window_with(offset: u64, len: u64, align: u64, max: u64, watch: impl Watch) -> Result<(u64, u64, u32), &'static str> {
    watch.defer_window(|pending| match pending {
        Some(evaluation) => storage_window_decision(offset, len, align, max, watch, evaluation),
        None => storage_window_decision(offset, len, align, max, watch, &mut Evaluation::off()),
    })
}

#[inline(always)]
pub(super) fn storage_window_decision<P: EvaluationPolicy>(
    offset: u64, len: u64, align: u64, max: u64, watch: impl Watch, evaluation: &mut Evaluation<'_, P>,
) -> Result<(u64, u64, u32), &'static str> {
    const OVER: &str = "buffer_over_device_range";
    let (aligned, bias) = storage_prefix(offset, align);
    let range = decide_storage_sum(bias, len, evaluation);
    exact(watch, R::StorageSum, STORAGE_SUM, range.is_some(), Some(bias));
    let range = range.ok_or(OVER)?;
    let bias = decide_storage_bias(bias, evaluation);
    exact(watch, R::StorageBias, STORAGE_BIAS, bias.is_ok(), Some(offset - aligned));
    let bias = bias.map_err(|_| OVER)?;
    if !exact(watch, R::StoragePositive, STORAGE_POSITIVE, decide_storage_positive(range, evaluation), Some(range))
        || !exact(watch, R::StorageLimit, STORAGE_LIMIT, decide_storage_limit(range, max, evaluation), Some(max))
        || !exact(watch, R::StorageEnd, STORAGE_END, decide_storage_end(offset, len, evaluation), Some(offset)) {
        return Err(OVER);
    }
    Ok((aligned, range, bias))
}

#[inline(always)]
fn decide_storage_sum<P: EvaluationPolicy>(bias: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    match storage_sum(bias, len) {
        Some(sum) => rdna::decide!(P, evaluation, "range.storage.prefix_sum.fits", Some(sum)),
        None => None,
    }
}

#[inline(always)]
fn decide_storage_bias<P: EvaluationPolicy>(bias: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u32, std::num::TryFromIntError> {
    match storage_bias(bias) {
        Ok(bias) => rdna::decide!(P, evaluation, "range.storage.prefix_width.fits", Ok(bias)),
        Err(error) => Err(error),
    }
}

#[inline(always)]
fn decide_storage_positive<P: EvaluationPolicy>(range: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if storage_positive(range) {
        rdna::decide!(P, evaluation, "range.storage.positive.nonempty", true)
    } else {
        false
    }
}

#[inline(always)]
fn decide_storage_limit<P: EvaluationPolicy>(range: u64, max: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if storage_limit(range, max) {
        rdna::decide!(P, evaluation, "range.storage.limit.fits_offer", true)
    } else {
        rdna::decide!(P, evaluation, "range.storage.limit.exceeds_offer", false)
    }
}

#[inline(always)]
fn decide_storage_end<P: EvaluationPolicy>(offset: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if storage_end(offset, len) {
        rdna::decide!(P, evaluation, "range.storage.end.in_address_space", true)
    } else {
        false
    }
}

#[inline(always)]
pub(super) fn adopt_storage_window<P: EvaluationPolicy, T>(evaluation: &mut Evaluation<'_, P>, result: Result<T, &'static str>) -> Result<T, &'static str> {
    rdna::consume_decision!(P, evaluation, "range.storage.use", result)
}
/// Diagnose the window behind an earlier placement guard. The hypothetical
/// window cannot be returned to the binding, so its checks are probes.
#[cfg(test)]
pub(super) fn probe_storage_window(offset: u64, len: u64, align: u64, max: u64, watch: impl Watch) {
    let _ = storage_window_with(offset, len, align, max, Probe(watch));
}

#[derive(Clone, Copy)]
#[cfg(test)]
struct Probe<W>(W);

#[cfg(test)]
impl<W: Watch> Watch for Probe<W> {
    const ENABLED: bool = W::ENABLED;

    fn record(self, rule: R, part: u8, outcome: RangeOutcome, value: Option<u64>, reason: Option<&'static str>) {
        self.0.record(rule, part, outcome, value, reason);
    }

    fn record_predicate(self, rule: R, part: u8, outcome: RangeOutcome, value: Option<u64>, reason: Option<&'static str>, predicate: PredicateVisit) {
        let predicate = match predicate {
            PredicateVisit::Branch { id, edge } => PredicateVisit::Probe { id, edge },
            other => other,
        };
        self.0.record_predicate(rule, part, outcome, value, reason, predicate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backing_reaches_include_each_table_and_plain_access_in_either_order() {
        let mut plan = Plan::default();
        let raw = Resource {
            kind: ResKind::Global, dwords: Vec::new(), written: false, read: true,
            formatted: false, atomic: false, table: None, extent: None, proven_extent: None,
            proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: true,
        };
        plan.resources.push(raw);
        for sibling in [BackingReach::Empty, BackingReach::End(64), BackingReach::End(144), BackingReach::Unknown] {
            plan.table_siblings = vec![(0, sibling)];
            for spans in [[(0, 1), (100, 1)], [(100, 1), (0, 1)]] {
                let mut fold = TableBackings::new(&plan);
                for (bias, entries) in spans {
                    fold.include(0, bias, entries);
                }
                let range = match sibling {
                    BackingReach::Empty | BackingReach::End(64) => Some(132),
                    BackingReach::End(144) => Some(144),
                    _ => None,
                };
                assert_eq!(fold.bytes(0), Ok(Some(range)));
            }
            let mut empty_table = TableBackings::new(&plan);
            empty_table.include(0, 100, 0);
            assert_eq!(empty_table.bytes(0), Ok(Some(match sibling {
                BackingReach::Empty => Some(0),
                BackingReach::End(end) => Some(u64::from(end)),
                _ => None,
            })));
        }
    }

    #[test]
    fn a_shared_backing_does_not_escape_or_mix_declared_views() {
        let mut plan = Plan::default();
        plan.resources.push(Resource {
            kind: ResKind::Global, dwords: Vec::new(), written: false, read: true,
            formatted: false, atomic: false, table: None, extent: None, proven_extent: None,
            proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: true,
        });
        plan.table_siblings = vec![(0, BackingReach::End(96))];
        let mut fold = TableBackings::new(&plan);
        fold.include(0, 32, 1);
        fold.declare(0, 0x1020, 32, RecordedBuffer { slot: 1, range: GuestRange { base: 0x1000, len: 64 } });
        assert_eq!(fold.bytes(0), Err("buffer_access_outside_binding"));
        fold.declare(0, 0x1020, 32, RecordedBuffer { slot: 2, range: GuestRange { base: 0x1000, len: 64 } });
        assert_eq!(fold.bytes(0), Err("buffer_binding_ambiguous"));

        plan.table_siblings[0].1 = BackingReach::Unknown;
        let mut fold = TableBackings::new(&plan);
        fold.declare(0, 0x1020, 32, RecordedBuffer { slot: 1, range: GuestRange { base: 0x1000, len: 64 } });
        fold.include(0, 32, 1);
        assert_eq!(fold.bytes(0), Ok(Some(Some(64))));
        fold.include(0, 64, 1);
        assert_eq!(fold.bytes(0), Err("buffer_access_outside_binding"));
    }

    #[test]
    fn storage_limits_include_the_required_prefix_without_truncation() {
        for max in [128 << 20, 256 << 20] {
            for align in [16, 256] {
                assert_eq!(storage_window(align, max, align, max), Ok((align, max, 0)));
                assert_eq!(storage_window(align + 1, max - 1, align, max), Ok((align, max, 1)));
                assert_eq!(storage_window(align + 1, max, align, max), Err("buffer_over_device_range"));
            }
        }
        assert_eq!(guest_range(GUEST_END - 1, 1), Ok(GuestRange { base: GUEST_END - 1, len: 1 }));
        assert!(guest_range(GUEST_END - 1, 2).is_err());
        assert!(guest_range(GUEST_END, 0).is_err());
    }
}
