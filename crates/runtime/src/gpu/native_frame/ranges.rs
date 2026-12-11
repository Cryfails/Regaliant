//! Logical guest ranges. Arena mappings validate placement after a range is proven.

use super::issue::allwhy::what_if::{Outcome as RangeOutcome, wifrange::{RangeRule as R, Watch}};
use super::compute::GuestRange;
use super::draw::refusal;
use super::guest::{Addr, GuestReader, Why};
use crate::gpu::desc::Vsharp;
use rdna::analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource};
use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;

pub(super) const GUEST_END: u64 = 1 << 48;

/// Only this module can attach range-predicate provenance to a visit.
pub(crate) struct NativeRangeVisit {
    rule: R,
    part: u8,
    outcome: RangeOutcome,
    value: Option<u64>,
    reason: Option<&'static str>,
}

impl NativeRangeVisit {
    pub(crate) fn into_parts(self) -> (R, u8, RangeOutcome, Option<u64>, Option<&'static str>) {
        (self.rule, self.part, self.outcome, self.value, self.reason)
    }
}

#[inline(always)]
fn visit(watch: impl Watch, rule: R, outcome: RangeOutcome, value: Option<u64>, reason: Option<&'static str>) {
    if watch.enabled() {
        watch.range_predicate(NativeRangeVisit { rule, part: 0, outcome, value, reason });
    }
}

#[inline(always)]
fn exact(watch: impl Watch, rule: R, pass: bool, value: Option<u64>) {
    visit(watch, rule, RangeOutcome::Exact(pass), value, None);
}

#[inline(always)]
fn route(watch: impl Watch, rule: R, taken: bool, name: &'static str) {
    visit(watch, rule, RangeOutcome::Selector { taken, route: name }, None, None);
}

fn partition(watch: impl Watch, rule: R, outcome: RangeOutcome, operand: Option<u64>, domain: &'static str) {
    watch.range_predicate(NativeRangeVisit { rule, part: 1, outcome, value: operand, reason: Some(domain) });
}

fn window(watch: impl Watch, rule: R, lo: u64, hi: u64, max: u64, domain: &'static str) {
    partition(watch, rule, RangeOutcome::UnsignedWindow { lo, hi, max }, None, domain);
}

pub(super) fn guest_range(base: u64, len: u64) -> Result<GuestRange, &'static str> {
    if !guest_base_fits(base) || !guest_length_fits(base, len) {
        return Err("buffer_range_out_of_address_space");
    }
    Ok(GuestRange { base, len })
}

fn guest_base_fits(base: u64) -> bool { base < GUEST_END }

fn guest_length_fits(base: u64, len: u64) -> bool { len <= GUEST_END - base }

pub(super) fn observe_guest_range(base: Option<u64>, len: Option<u64>, watch: impl Watch) {
    use RangeOutcome as O;
    let base_result = base.map_or(O::UnsignedWindow { lo: 0, hi: GUEST_END - 1, max: u64::MAX }, |b| O::Exact(guest_base_fits(b)));
    visit(watch, R::GuestAddress, base_result, base, None);
    let length_result = match (base, len) {
        (Some(base), _) if !guest_base_fits(base) => O::NotApplicable("invalid_guest_base"),
        (Some(base), Some(len)) => O::Exact(guest_length_fits(base, len)),
        (Some(base), None) => O::UnsignedWindow { lo: 0, hi: GUEST_END - base, max: u64::MAX },
        (None, Some(len)) if len > GUEST_END => O::UnsignedWindow { lo: 1, hi: 0, max: GUEST_END - 1 },
        (None, Some(len)) => O::UnsignedWindow { lo: 0, hi: (GUEST_END - len).min(GUEST_END - 1), max: GUEST_END - 1 },
        (None, None) => O::Relation { domain: "base in 0..=2^48-1, len in u64", passes_if: "len <= 2^48 - base" },
    };
    visit(watch, R::GuestLength, length_result, len, None);
}

/// RDNA2 ISA §7.2.1 and Table 37: SMEM does not use vector OOB_SELECT.
pub(super) fn scalar_span(v: &Vsharp) -> GuestRange {
    scalar_descriptor_span(v.base, v.num_records, v.stride)
}

fn scalar_descriptor_span(base: u64, records: u32, stride: u32) -> GuestRange {
    GuestRange { base: base & !3, len: u64::from(records) * u64::from(stride.max(1)) }
}

pub(super) fn observe_scalar_span(words: [Option<u32>; 4], watch: impl Watch) {
    use RangeOutcome as O;
    // RDNA2 ISA 7.2.1 and Table 37. SMEM masks the low two address
    // bits, has a 48-bit base and scales NUM_RECORDS by max(1, STRIDE).
    let low_min = u64::from(words[0].unwrap_or(0) & !3);
    let low_max = u64::from(words[0].unwrap_or(u32::MAX) & !3);
    let high_min = u64::from(words[1].unwrap_or(0) & 0xffff) << 32;
    let high_max = u64::from(words[1].unwrap_or(0xffff) & 0xffff) << 32;
    let max_base = high_max | low_max;
    let min_base = high_min | low_min;
    let stride = words[1].map(|w| (w >> 16) & 0x3fff);
    // The checked span grows monotonically with each independent unknown
    // field. Base-high and stride share a dword but occupy disjoint bits.
    let fits = |base, count, stride| {
        let range = scalar_descriptor_span(base, count, stride);
        guest_length_fits(range.base, range.len)
    };
    let fail = !fits(min_base, words[2].unwrap_or(0), stride.unwrap_or(0));
    let pass = fits(max_base, words[2].unwrap_or(u32::MAX), stride.unwrap_or(0x3fff));
    let outcome = if let (Some(count), Some(stride), true) = (words[2], stride, max_base == min_base) {
        O::Exact(fits(min_base, count, stride))
    } else if pass || fail {
        O::Finite { encodings: 1, pass_bits: u64::from(pass) }
    } else if let (Some(stride), true) = (stride, max_base == min_base) {
        O::UnsignedWindow { lo: 0, hi: (GUEST_END - min_base) / u64::from(stride.max(1)), max: u64::from(u32::MAX) }
    } else {
        O::Relation {
            domain: "unknown V# base bits in 48-bit BASE_ADDRESS, STRIDE in 0..=16383 and NUM_RECORDS in u32, retaining known descriptor words",
            passes_if: "NUM_RECORDS * max(1, STRIDE) <= 2^48 - (BASE_ADDRESS & ~3)",
        }
    };
    visit(watch, R::ScalarSpan, outcome, words[2].map(u64::from), None);
    // Table 37 SWIZZLE_ENABLE and ADD_TID_ENABLE determine this linear
    // scalar route even when the rest of the V# cannot be decoded.
    watch.record(R::BufferScalar, 0, linear_field_outcome(words[1], words[3]), None, None);
}

fn linear_field_outcome(word1: Option<u32>, word3: Option<u32>) -> RangeOutcome {
    use RangeOutcome as O;
    let swizzle = word1.map(|w| w >> 31 != 0);
    let add_tid = word3.map(|w| w & (1 << 23) != 0);
    match (swizzle, add_tid) {
        (Some(true), _) | (_, Some(true)) => O::Exact(false),
        (Some(false), Some(false)) => O::Exact(true),
        (None, None) => O::Finite { encodings: 4, pass_bits: 1 },
        _ => O::Finite { encodings: 2, pass_bits: 1 },
    }
}

fn observe_target_descriptor(words: [Option<u32>; 4], scalar: bool, watch: impl Watch) {
    watch.under_proof("descriptor_source_supplies_all_four_dwords", || {
        // Vsharp::decode extracts Table 37 fields for every input word.
        // Format, unmapped bits and extent are separate predicates.
        partition(watch, R::TargetDecoded, RangeOutcome::Finite { encodings: 1, pass_bits: 1 }, None,
            "all_encodings_of_missing_vsharp_words_decode_to_fields");
        let linear = match linear_field_outcome(words[1], words[3]) {
            RangeOutcome::Exact(pass) => RangeOutcome::Finite { encodings: 1, pass_bits: u64::from(pass) },
            partition => partition,
        };
        partition(watch, R::TargetLinear, linear, None, "swizzle_enable_and_add_tid_enable");
        if !scalar && words[3].is_some_and(|control| matches!((control >> 28) & 3, 1 | 2)) {
            // An unchecked vector descriptor cannot contribute a nonempty
            // declaration: count zero is empty and other counts are unbounded.
            partition(watch, R::TargetNonempty, RangeOutcome::Finite { encodings: 1, pass_bits: 0 }, None,
                "vector_descriptor_with_unbounded_byte_offset");
        } else if words[3].is_none_or(|control| {
            Vsharp::type_of_word(control) == 0 && control & crate::gpu::desc::V_UNMAPPED_WORD3 == 0
        }) {
            watch.under_proof("four_descriptor_words_define_a_valid_linear_checked_span", || {
                let nonempty = words[2].map_or(RangeOutcome::UnsignedWindow { lo: 1, hi: u32::MAX.into(), max: u32::MAX.into() },
                    |count| RangeOutcome::Finite { encodings: 1, pass_bits: u64::from(count != 0) });
                partition(watch, R::TargetNonempty, nonempty, None, "num_records_in_checked_declaration");
            });
        }
    });
}

/// RDNA2 ISA §8.1.5 Table 35: selects 1 and 2 cannot bound a nonempty
/// linear byte range. A complete program access proof can supply that range.
pub(super) fn linear_bytes(v: &Vsharp, access: Option<(u32, u32)>) -> Option<u64> {
    v.isa_bytes().or_else(|| {
        access.map(|(end, index)| u64::from(end) + u64::from(index) * u64::from(v.stride))
    })
}

pub(super) fn linear_bytes_with(v: &Vsharp, access: Option<(u32, u32)>, watch: impl Watch) -> Option<u64> {
    let bytes = linear_bytes(v, access);
    exact(watch, R::LinearReach, bytes.is_some(), bytes);
    bytes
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
            if control.is_some_and(|word| (word >> 28) & 3 != u32::from(select)) { continue; }
            if Vsharp::isa_byte_extent_bounded(count, select) || access.is_some() {
                pass_bits |= 1 << encodings;
            }
            encodings += 1;
        }
    }
    partition(watch, R::LinearReach, RangeOutcome::Finite { encodings, pass_bits }, control.map(u64::from),
        "NUM_RECORDS zero/nonzero then OOB_SELECT 0..3, restricted to known fields");
}

pub(super) fn vector_access(res: &Resource) -> Option<(u32, u32)> {
    res.proven_extent.map(|end| (end, res.proven_index))
}

pub(super) fn vector_access_with(res: &Resource, watch: impl Watch) -> Option<(u32, u32)> {
    let extent = vector_access(res);
    route(watch, R::VectorReach, extent.is_some(), "finite_shader_access");
    extent
}

pub(super) fn observe_partial_vector_range(res: &Resource, words: [Option<u32>; 4], watch: impl Watch) {
    let extent = vector_access_with(res, watch);
    // §8.1.5 addresses a swizzled V# differently. Only the feasible linear
    // branch uses this extent rule, and known swizzle or ADD_TID bars it.
    match linear_field_outcome(words[1], words[3]) {
        RangeOutcome::Exact(false) => {}
        RangeOutcome::Exact(true) => observe_linear_reach(words[2], words[3], extent, watch),
        _ => watch.under_proof("swizzle_enable_and_add_tid_are_clear", || {
            observe_linear_reach(words[2], words[3], extent, watch);
        }),
    }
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
        self.range.len.checked_sub(base.checked_sub(self.range.base)?)
    }

    fn remaining_with(self, base: u64, watch: impl Watch) -> Option<u64> {
        let remaining = self.remaining(base);
        if watch.enabled() {
            exact(watch, R::TargetRemaining, remaining.is_some(), Some(base));
            // Checked subtraction succeeds at the exclusive end with zero
            // remaining bytes. Membership for a nonempty target is stricter.
            window(watch, R::TargetRemaining, self.range.base, self.range.base + self.range.len, GUEST_END - 1,
                "query_address_within_declared_span_including_end");
        }
        remaining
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
    let earlier = prior_slot.is_none_or(|prior| slot < prior);
    route(watch, R::TargetSelected, earlier, "earliest_equivalent_declaration");
    earlier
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
        let source = Self::source(prov);
        route(guest.watch, R::SourcePair, source.is_some(), "matching_buffer_provenance");
        if let Some((words, offset, bias)) = source {
            let mut pointers = self.pointers.borrow_mut();
            let addr = pointers.entry((words, offset)).or_insert_with(|| {
                let before = guest.lax.map(|l| l.borrow().len());
                let range = self.sources.borrow_mut().entry(words)
                    .or_insert_with(|| guest.scalar_binding(words, user, code_base)).clone()?;
                let addr = guest.pointer_in_binding(range, offset);
                if guest.watch.enabled() && addr.is_err() {
                    exact(guest.watch, R::SourceProof, false, Some(range.base));
                }
                let addr = addr?;
                let untouched = before == guest.lax.map(|l| l.borrow().len());
                exact(guest.watch, R::SourceProof, untouched, Some(range.base));
                if !untouched {
                    return Err(Why::at(super::compute::refusal::IMAGE_TABLE_EXTENT, range.base + u64::from(offset)));
                }
                Ok(addr)
            }).clone()?;
            return Ok((addr, bias));
        }
        guest.pair_addr(prov, user, code_base)
    }

    fn record_targets<const OBSERVE: bool>(&self, guest: &GuestReader<'_, OBSERVE, impl Watch>, user: &[u32], code_base: u64) -> Vec<(RecordedBuffer, u64)> {
        // A substituted word cannot declare a view. Guest still records attempted reads for stage memo invalidation.
        let guest = GuestReader { lax: None, ..*guest };
        let watch = guest.watch;
        let mut targets = Vec::new();
        for (slot, res) in self.plan.resources.iter().enumerate() {
            let compatible = matches!(res.kind, ResKind::Buffer | ResKind::ImageTable);
            route(watch, R::TargetKind, compatible, "buffer_or_table_declaration");
            if !compatible {
                continue;
            }
            let words = <&[Prov; 4]>::try_from(res.dwords.as_slice());
            route(watch, R::TargetWords, words.is_ok(), "vsharp_word_count");
            if watch.enabled() {
                // Table 37 is a 128-bit V#. Every other dword count is
                // rejected by the array conversion above.
                window(watch, R::TargetWords, 4, 4, usize::MAX as u64, "descriptor_dword_count");
            }
            let Ok(words) = words else { continue };
            let binding = guest.binding_vsharp_with(words, user, code_base, |known| {
                if watch.enabled() {
                    observe_target_descriptor(known, res.scalar || res.kind == ResKind::ImageTable, watch);
                }
            });
            exact(watch, R::TargetDecoded, binding.is_ok(), None);
            let Ok(v) = binding else { continue };
            // ISA §7.2.1 and §8.1.5. Only a checked, linear V# supplies a contiguous declaration here.
            let range = if res.scalar || res.kind == ResKind::ImageTable {
                if watch.enabled() {
                    route(watch, R::TargetLinear, !super::fmtbuf::swizzled(&v), "declared_linear_range");
                }
                super::guest::scalar_vsharp_range_with(&v, watch).ok()
            } else if {
                let linear = !super::fmtbuf::swizzled(&v);
                route(watch, R::TargetLinear, linear, "declared_linear_range");
                linear && super::fmtbuf::v_sharp_fields(&v).is_ok()
            } {
                v.isa_bytes().and_then(|len| guest_range(v.base, len).ok())
            } else {
                None
            };
            if let (true, Some(checked)) = (watch.enabled(), range) {
                let max = GUEST_END - checked.base;
                window(watch, R::TargetNonempty, 1, max, max, "checked_declared_length");
            }
            let range = range.filter(|r| r.len != 0);
            route(watch, R::TargetNonempty, range.is_some(), "nonempty_declared_range");
            if let Some(range) = range {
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
        let mut ambiguous = false;
        for &(view, prefix_end) in targets[..through].iter().rev() {
            let below_prefix_end = base < prefix_end;
            route(watch, R::TargetPrefix, below_prefix_end, "remaining_span_can_intersect");
            if watch.enabled() {
                window(watch, R::TargetPrefix, 0, prefix_end - view.range.base - 1, GUEST_END - 1 - view.range.base,
                    "query_minus_candidate_base_after_candidate_search");
            }
            if !below_prefix_end {
                break;
            }
            let words = self.plan.resources[view.slot].dwords.as_slice();
            let intersects = base < view.range.base + view.range.len;
            let independent = || !prov.iter().any(|half| match half {
                Prov::PtrLo(Ptr::Buffer(source, _), _) | Prov::PtrHi(Ptr::Buffer(source, _), _) => source.as_slice() == words,
                _ => false,
            });
            route(watch, R::TargetMembership, intersects, "span_contains_address");
            if watch.enabled() {
                window(watch, R::TargetMembership, 0, view.range.len - 1, prefix_end - view.range.base - 1,
                    "query_minus_candidate_base_below_prefix_end");
                route(watch, R::TargetIndependent, independent(), "not_the_pointer_source");
            }
            if !intersects || !independent() {
                continue;
            }
            if let Some(prior) = target {
                let same = prior.range == view.range && self.plan.resources[prior.slot].dwords == words;
                exact(watch, R::TargetIdentity, same, Some(view.slot as u64));
                if !same {
                    if !watch.enabled() { return None; }
                    ambiguous = true;
                }
            }
            // The same provenance and span can appear in multiple uses (for example, scalar and vector).
            let earlier = earliest_slot_with(view.slot, target.map(|prior| prior.slot), watch);
            if earlier {
                target = Some(view);
            }
        }
        if ambiguous { None } else { target }
    }

    pub(super) fn global_range<const OBSERVE: bool>(
        &self, guest: &GuestReader<'_, OBSERVE, impl Watch>, res: &'a Resource, user: &[u32], code_base: u64, table_bytes: Option<Option<u64>>,
    ) -> Result<(u64, Option<u64>), Why> {
        let watch = guest.watch;
        let empty = table_bytes == Some(Some(0));
        route(watch, R::GlobalEmptyTable, empty, "empty_backing");
        if empty {
            return Ok((0, Some(0)));
        }
        let before = guest.lax.map(|l| l.borrow().len());
        let pointer = self.pointer(guest, &res.dwords, user, code_base);
        if watch.enabled() {
            let known = match &pointer { Ok((Addr::Known(addr), _)) => Some(*addr), _ => None };
            exact(watch, R::GlobalPointer, known.is_some(), known);
            if let Ok((Addr::Gpu(chain), bias)) = &pointer {
                // The writer's ordered output isn't in the host arena for
                // this chain. Quantify encoded address forms without trying
                // to dereference any generated address.
                partition(watch, R::GlobalPointer, super::guest::pointer_upper_outcome(None), Some(chain.base),
                    "unread_chain_pointer_high_word");
                watch.under_proof("device_pointer_word_decodes_to_guest_address", || {
                    window(watch, R::GlobalBias, 0, GUEST_END - 1 - u64::from(*bias), GUEST_END - 1,
                        "guest_pointer_before_byte_bias");
                });
            }
        }
        let (addr, bias) = pointer?;
        let addr = match addr {
            Addr::Known(addr) => addr,
            Addr::Gpu(chain) => return Err(Why::at(super::compute::refusal::DESC_GPU_GLOBAL_POINTER, chain.base)),
        };
        let base = addr.checked_add(u64::from(bias)).filter(|&base| guest_base_fits(base));
        exact(watch, R::GlobalBias, base.is_some(), Some(addr));
        let base = base.ok_or_else(|| Why::at("buffer_range_out_of_address_space", addr))?;
        let align = res.scalar || table_bytes.is_some();
        route(watch, R::GlobalAligned, align, "scalar_or_table");
        if watch.enabled() {
            // Alignment itself is a selector, not a rejection of any
            // address residue. §7.2.1 ignores two low address bits.
            partition(watch, R::GlobalAligned, RangeOutcome::Finite { encodings: 4, pass_bits: 0b1110 },
                None, "scalar_or_table_selector_bits");
        }
        let base = if align { base & !3 } else { base };
        route(watch, R::GlobalTable, table_bytes.is_some(), "folded_table_span");
        if let Some(bytes) = table_bytes {
            return Ok((base, bytes));
        }
        let proof = super::compute::global_extent(res);
        let untouched = before == guest.lax.map(|l| l.borrow().len());
        exact(watch, R::GlobalProof, untouched, Some(base));
        let declared = if untouched {
            self.target(guest, &res.dwords, user, code_base, base).and_then(|view| view.remaining_with(base, watch))
        } else {
            None
        };
        let exceeds = proof.zip(declared).is_some_and(|(reach, len)| reach > len);
        exact(watch, R::GlobalExtent, !exceeds, proof);
        if watch.enabled() {
            if let Some(available) = declared {
                window(watch, R::GlobalExtent, 0, available, u64::from(u32::MAX), "proved_shader_reach");
            } else if let Some(required) = proof {
                watch.under_proof("independent_declaration_supplies_a_remaining_extent", || {
                    window(watch, R::GlobalExtent, required, u64::MAX, GUEST_END - base, "remaining_guest_bytes");
                });
            }
        }
        if exceeds {
            return Err(Why::at("buffer_access_outside_binding", base));
        }
        Ok((base, proof.or(declared)))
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
        let empty = entries == 0;
        route(watch, R::BackingEmpty, empty, "empty_table");
        if watch.enabled() {
            window(watch, R::BackingEmpty, 0, 0, u64::MAX, "table_entry_count");
        }
        if empty {
            return;
        }
        let view = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
        let end = entries.saturating_mul(32).saturating_add(u64::from(bias));
        view.table_end = view.table_end.max(end);
        let bytes = u32::try_from(end).ok();
        route(watch, R::BackingByteWidth, bytes.is_some(), "bounded_fold_width");
        if watch.enabled() {
            // Width is decided before saturation can matter: an overflow
            // in the multiplication or sum also exceeds the u32 fold width.
            let last = u64::from(u32::MAX - bias) / 32;
            if last == 0 {
                window(watch, R::BackingByteWidth, 1, 0, u64::MAX - 1, "nonzero_32_byte_table_entry_count_minus_one");
            } else {
                window(watch, R::BackingByteWidth, 0, last - 1, u64::MAX - 1, "nonzero_32_byte_table_entry_count_minus_one");
            }
        }
        view.reach = match (view.reach, bytes) {
            (BackingReach::Unknown, _) | (_, None) => BackingReach::Unknown,
            (BackingReach::End(prior), Some(end)) => BackingReach::End(prior.max(end)),
            (_, Some(end)) => BackingReach::End(end),
        };
        route(watch, R::BackingReach, !matches!(view.reach, BackingReach::Unknown), "bounded_siblings");
    }

    pub(super) fn declare(&mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer) {
        self.declare_with(backing, base, table_bias, view, ());
    }

    pub(super) fn declare_with(&mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer, watch: impl Watch) {
        let origin = base.checked_sub(table_bias);
        route(watch, R::BackingOrigin, origin.is_some(), "origin_does_not_underflow");
        if watch.enabled() {
            window(watch, R::BackingOrigin, 0, base, u64::MAX, "table_byte_bias");
        }
        let Some(origin) = origin else { return };
        let remaining = view.remaining_with(origin, watch);
        route(watch, R::BackingMembership, remaining.is_some(), "origin_in_view");
        if watch.enabled() {
            window(watch, R::BackingMembership, view.range.base, view.range.base + view.range.len, base,
                "unbiased_origin_within_declared_span_including_end");
        }
        if let Some(remaining) = remaining {
            let backing = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
            let same = backing.declared.is_none_or(|prior| prior == (view, remaining));
            exact(watch, R::BackingDeclare, same, Some(remaining));
            if !same {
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
        let view = self.views.get(resource).copied().flatten();
        route(watch, R::BackingPresent, view.is_some(), "table_sibling_backing");
        let Some(view) = view else { return Ok(None) };
        if watch.enabled() {
            let route = match (view.reach, view.declared) {
                (BackingReach::Empty, _) => "empty_sibling_reach",
                (BackingReach::End(_), _) => "finite_sibling_reach",
                (BackingReach::Unknown, Some(_)) => "independent_declaration_extent",
                (BackingReach::Unknown, None) => "no_proved_backing_extent",
            };
            let known = !matches!((view.reach, view.declared), (BackingReach::Unknown, None));
            visit(watch, R::BackingExtent, RangeOutcome::Selector { taken: known, route }, None, None);
        }
        let table_fits = || view.declared.is_none_or(|(_, len)| view.table_end <= len);
        let reach_fits = |bytes| view.declared.is_none_or(|(_, len)| bytes <= len);
        if watch.enabled() {
            exact(watch, R::BackingConflict, !view.conflicting, Some(resource as u64));
            if view.conflicting {
                // This candidate has concrete endpoints. Testing it does not
                // choose this declaration or discard the competing view.
                watch.under_proof("current_declaration_is_the_selected_backing_view", || {
                    observe_backing_fit(view, table_fits(), reach_fits, watch);
                });
            } else {
                observe_backing_fit(view, table_fits(), reach_fits, watch);
            }
        }
        if view.conflicting {
            return Err("buffer_binding_ambiguous");
        }
        if !table_fits() {
            return Err("buffer_access_outside_binding");
        }
        let bytes = match view.reach {
            BackingReach::Empty => Some(0),
            BackingReach::End(bytes) => {
                let bytes = u64::from(bytes);
                if !reach_fits(bytes) {
                    return Err("buffer_access_outside_binding");
                }
                Some(bytes)
            }
            BackingReach::Unknown => view.declared.map(|(_, len)| len),
        };
        Ok(Some(bytes))
    }
}

fn observe_backing_fit(view: TableBacking, table_fits: bool, reach_fits: impl FnOnce(u64) -> bool, watch: impl Watch) {
    exact(watch, R::BackingTableFits, table_fits, Some(view.table_end));
    if let Some((_, available)) = view.declared {
        window(watch, R::BackingTableFits, 0, available, u64::MAX, "maximum_table_end");
        window(watch, R::BackingReachFits, 0, available, u32::MAX.into(), "proved_sibling_reach");
    }
    if let BackingReach::End(bytes) = view.reach {
        exact(watch, R::BackingReachFits, reach_fits(u64::from(bytes)), Some(u64::from(bytes)));
    } else {
        visit(watch, R::BackingReachFits, RangeOutcome::NotApplicable("no_finite_sibling_reach"), None, None);
    }
}

pub(super) fn require_bytes(size: Option<u64>, kind: rdna::analysis::ResKind) -> Result<u64, &'static str> {
    size.ok_or(match kind {
        rdna::analysis::ResKind::Global => refusal::BUFFER_UNBOUNDED_GLOBAL,
        _ => refusal::BUFFER_UNBOUNDED,
    })
}

pub(super) fn observe_required_bytes(size: Option<u64>, kind: ResKind, watch: impl Watch) {
    if watch.enabled() {
        let result = require_bytes(size, kind);
        visit(watch, R::RequiredBytes, RangeOutcome::Exact(result.is_ok()), size, result.err());
    }
}

/// When the logical length or placement is missing, quantify the numeric
/// tests behind a storage-buffer binding without visiting invented addresses.
pub(super) fn observe_unplaced_storage(align: u64, max: u64, watch: impl Watch) {
    use RangeOutcome as O;
    if !watch.enabled() { return; }
    // The same aligned prefix storage_window computes. Vulkan guarantees a
    // power-of-two alignment. Every bias 0..align-1 occurs in the offset
    // domain, but bias and offset are coupled at the final overflow check.
    window(watch, R::StorageBias, 0, u32::MAX.into(), align - 1, "aligned_storage_prefix");
    for (rule, passes_if, operand) in [
        (R::StorageSum, "len <= u64::MAX - (offset % alignment)", align),
        (R::StoragePositive, "len != 0 or offset % alignment != 0", align),
        (R::StorageLimit, "len + (offset % alignment) <= maxStorageBufferRange", max),
        (R::StorageEnd, "len <= u64::MAX - offset", 0),
    ] {
        let all = align == 1 && (rule == R::StorageSum || (rule == R::StorageLimit && max == u64::MAX));
        let outcome = if all {
            O::Finite { encodings: 1, pass_bits: 1 }
        } else {
            O::Relation {
                domain: "offset and len in u64; storage alignment and range limit from fixed device report",
                passes_if,
            }
        };
        partition(watch, rule, outcome, Some(operand), "unplaced_storage_window");
    }
}

/// Vulkan VUID-VkDescriptorBufferInfo-offset-00340 and range-00342: the
/// range is at most "the size of buffer minus offset". 00341 requires a positive
/// range. The shader's logical length stays separate from the aligned prefix.
/// VUID-VkWriteDescriptorSet-descriptorType-00328 requires "a multiple of"
/// the offered alignment. The engine uses the maxStorageBufferRange bound
/// from VUID-VkWriteDescriptorSet-descriptorType-00333 for this route.
pub(super) fn storage_window(offset: u64, len: u64, align: u64, max: u64) -> Result<(u64, u64, u32), &'static str> {
    storage_window_with(offset, len, align, max, ())
}

pub(super) fn storage_window_with(offset: u64, len: u64, align: u64, max: u64, watch: impl Watch) -> Result<(u64, u64, u32), &'static str> {
    let aligned = offset & !(align - 1);
    let bias = offset - aligned;
    let range = bias.checked_add(len);
    let narrow_bias = u32::try_from(bias);
    if watch.enabled() {
        // VkDescriptorBufferInfo: "range must be greater than 0" (00341).
        // VkWriteDescriptorSet: "range member ... must be less than or equal
        // to maxStorageBufferRange" (00333). The aligned prefix is included.
        exact(watch, R::StorageSum, range.is_some(), Some(bias));
        exact(watch, R::StorageBias, narrow_bias.is_ok(), Some(bias));
        if let Some(range) = range {
            exact(watch, R::StoragePositive, range != 0, Some(range));
            exact(watch, R::StorageLimit, range <= max, Some(max));
        } else {
            // On overflow the mathematical sum is positive and above any
            // VkDeviceSize limit. Its conversion failure remains the first
            // refusal and no descriptor is constructed.
            exact(watch, R::StoragePositive, true, None);
            exact(watch, R::StorageLimit, false, Some(max));
        }
        exact(watch, R::StorageEnd, offset.checked_add(len).is_some(), Some(offset));
    }
    let range = range.ok_or("buffer_over_device_range")?;
    let bias = narrow_bias.map_err(|_| "buffer_over_device_range")?;
    if range == 0 || range > max || offset.checked_add(len).is_none() {
        return Err("buffer_over_device_range");
    }
    Ok((aligned, range, bias))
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
