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
    watch.record(R::GuestAddress, 0, base_result, base, None);
    let length_result = match (base, len) {
        (Some(base), _) if !guest_base_fits(base) => O::NotApplicable("invalid_guest_base"),
        (Some(base), Some(len)) => O::Exact(guest_length_fits(base, len)),
        (Some(base), None) => O::UnsignedWindow { lo: 0, hi: GUEST_END - base, max: u64::MAX },
        (None, Some(len)) if len > GUEST_END => O::UnsignedWindow { lo: 1, hi: 0, max: GUEST_END - 1 },
        (None, Some(len)) => O::UnsignedWindow { lo: 0, hi: (GUEST_END - len).min(GUEST_END - 1), max: GUEST_END - 1 },
        (None, None) => O::Relation { domain: "base in 0..=2^48-1, len in u64", passes_if: "len <= 2^48 - base" },
    };
    watch.record(R::GuestLength, 0, length_result, len, None);
}

/// RDNA2 ISA §7.2.1 and Table 37: SMEM does not use vector OOB_SELECT.
pub(super) fn scalar_span(v: &Vsharp) -> GuestRange {
    GuestRange { base: v.base & !3, len: u64::from(v.num_records) * u64::from(v.stride.max(1)) }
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
    let stride = words[1].map(|w| ((w >> 16) & 0x3fff).max(1));
    let (min_records, max_records) = (u64::from(words[2].unwrap_or(0)), u64::from(words[2].unwrap_or(u32::MAX)));
    let fail = min_records * u64::from(stride.unwrap_or(1)) > GUEST_END - min_base;
    let pass = max_records * u64::from(stride.unwrap_or(0x3fff)) <= GUEST_END - max_base;
    let outcome = if let (Some(count), Some(stride), true) = (words[2], stride, max_base == min_base) {
        O::Exact(guest_length_fits(min_base, u64::from(count) * u64::from(stride)))
    } else if pass || fail {
        O::Finite { encodings: 1, pass_bits: u64::from(pass) }
    } else if let (Some(stride), true) = (stride, max_base == min_base) {
        O::UnsignedWindow { lo: 0, hi: (GUEST_END - min_base) / u64::from(stride), max: u64::from(u32::MAX) }
    } else {
        O::Relation {
            domain: "unknown V# base bits in 48-bit BASE_ADDRESS, STRIDE in 0..=16383 and NUM_RECORDS in u32, retaining known descriptor words",
            passes_if: "NUM_RECORDS * max(1, STRIDE) <= 2^48 - (BASE_ADDRESS & ~3)",
        }
    };
    watch.record(R::ScalarSpan, 0, outcome, words[2].map(u64::from), None);
    // Table 37 SWIZZLE_ENABLE and ADD_TID_ENABLE determine this linear
    // scalar route even when the rest of the V# cannot be decoded.
    let swizzle = words[1].map(|w| w >> 31 != 0);
    let add_tid = words[3].map(|w| w & (1 << 23) != 0);
    let scalar = match (swizzle, add_tid) {
        (Some(true), _) | (_, Some(true)) => O::Exact(false),
        (Some(false), Some(false)) => O::Exact(true),
        (None, None) => O::Finite { encodings: 4, pass_bits: 1 },
        _ => O::Finite { encodings: 2, pass_bits: 1 },
    };
    watch.record(R::BufferScalar, 0, scalar, None, None);
}

/// RDNA2 ISA §8.1.5 Table 35: selects 1 and 2 cannot bound a nonempty
/// linear byte range. A complete program access proof can supply that range.
pub(super) fn linear_bytes(v: &Vsharp, access: Option<(u32, u32)>) -> Option<u64> {
    v.isa_bytes().or_else(|| {
        access.map(|(end, index)| u64::from(end) + u64::from(index) * u64::from(v.stride))
    })
}

pub(super) fn vector_access(res: &Resource) -> Option<(u32, u32)> {
    res.proven_extent.map(|end| (end, res.proven_index))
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
        guest.watch.route(R::SourcePair, source.is_some(), "matching_buffer_provenance");
        if let Some((words, offset, bias)) = source {
            let mut pointers = self.pointers.borrow_mut();
            let addr = pointers.entry((words, offset)).or_insert_with(|| {
                let before = guest.lax.map(|l| l.borrow().len());
                let range = self.sources.borrow_mut().entry(words)
                    .or_insert_with(|| guest.scalar_binding(words, user, code_base)).clone()?;
                let addr = guest.pointer_in_binding(range, offset)?;
                let untouched = before == guest.lax.map(|l| l.borrow().len());
                guest.watch.exact(R::SourceProof, untouched, Some(range.base));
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
        let mut targets = Vec::new();
        for (slot, res) in self.plan.resources.iter().enumerate() {
            let compatible = matches!(res.kind, ResKind::Buffer | ResKind::ImageTable);
            guest.watch.route(R::TargetKind, compatible, "buffer_or_table_declaration");
            if !compatible {
                continue;
            }
            let words = <&[Prov; 4]>::try_from(res.dwords.as_slice());
            guest.watch.route(R::TargetWords, words.is_ok(), "vsharp_word_count");
            let Ok(words) = words else { continue };
            let binding = guest.binding_vsharp(words, user, code_base);
            guest.watch.exact(R::TargetDecoded, binding.is_ok(), None);
            let Ok(v) = binding else { continue };
            // ISA §7.2.1 and §8.1.5. Only a checked, linear V# supplies a contiguous declaration here.
            let range = if res.scalar || res.kind == ResKind::ImageTable {
                super::guest::scalar_vsharp_range_with(&v, guest.watch).ok()
            } else if {
                let linear = !super::fmtbuf::swizzled(&v);
                guest.watch.route(R::TargetLinear, linear, "declared_linear_range");
                linear && super::fmtbuf::v_sharp_fields(&v).is_ok()
            } {
                v.isa_bytes().and_then(|len| guest_range(v.base, len).ok())
            } else {
                None
            };
            let range = range.filter(|r| r.len != 0);
            guest.watch.route(R::TargetNonempty, range.is_some(), "nonempty_declared_range");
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
            watch.route(R::TargetPrefix, base < prefix_end, "remaining_span_can_intersect");
            if base >= prefix_end {
                break;
            }
            let words = self.plan.resources[view.slot].dwords.as_slice();
            let intersects = base < view.range.base + view.range.len;
            let independent = || !prov.iter().any(|half| match half {
                Prov::PtrLo(Ptr::Buffer(source, _), _) | Prov::PtrHi(Ptr::Buffer(source, _), _) => source.as_slice() == words,
                _ => false,
            });
            watch.route(R::TargetMembership, intersects, "span_contains_address");
            if watch.enabled() {
                watch.route(R::TargetIndependent, independent(), "not_the_pointer_source");
            }
            if !intersects || !independent() {
                continue;
            }
            if let Some(prior) = target {
                let same = prior.range == view.range && self.plan.resources[prior.slot].dwords == words;
                watch.exact(R::TargetIdentity, same, Some(view.slot as u64));
                if !same {
                    if !watch.enabled() { return None; }
                    ambiguous = true;
                }
            }
            // The same provenance and span can appear in multiple uses (for example, scalar and vector).
            let earlier = target.is_none_or(|prior| view.slot < prior.slot);
            watch.route(R::TargetSelected, earlier, "earliest_equivalent_declaration");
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
        watch.route(R::GlobalEmptyTable, empty, "empty_backing");
        if empty {
            return Ok((0, Some(0)));
        }
        let before = guest.lax.map(|l| l.borrow().len());
        let (addr, bias) = self.pointer(guest, &res.dwords, user, code_base)?;
        watch.exact(R::GlobalPointer, matches!(addr, Addr::Known(_)), None);
        let addr = match addr {
            Addr::Known(addr) => addr,
            Addr::Gpu(chain) => return Err(Why::at(super::compute::refusal::DESC_GPU_GLOBAL_POINTER, chain.base)),
        };
        let base = addr.checked_add(u64::from(bias)).filter(|&base| guest_base_fits(base));
        watch.exact(R::GlobalBias, base.is_some(), Some(u64::from(bias)));
        let base = base.ok_or_else(|| Why::at("buffer_range_out_of_address_space", addr))?;
        let align = res.scalar || table_bytes.is_some();
        watch.route(R::GlobalAligned, align, "scalar_or_table");
        let base = if align { base & !3 } else { base };
        watch.route(R::GlobalTable, table_bytes.is_some(), "folded_table_span");
        if let Some(bytes) = table_bytes {
            return Ok((base, bytes));
        }
        let proof = super::compute::global_extent(res);
        let untouched = before == guest.lax.map(|l| l.borrow().len());
        watch.exact(R::GlobalProof, untouched, Some(base));
        let declared = if untouched {
            self.target(guest, &res.dwords, user, code_base, base).and_then(|view| {
                let remaining = view.remaining(base);
                watch.exact(R::TargetRemaining, remaining.is_some(), remaining);
                remaining
            })
        } else {
            None
        };
        let exceeds = proof.zip(declared).is_some_and(|(reach, len)| reach > len);
        watch.exact(R::GlobalExtent, !exceeds, proof);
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
        watch.route(R::BackingEmpty, empty, "empty_table");
        if empty {
            return;
        }
        let view = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
        let end = entries.saturating_mul(32).saturating_add(u64::from(bias));
        view.table_end = view.table_end.max(end);
        let bytes = u32::try_from(end).ok();
        watch.route(R::BackingByteWidth, bytes.is_some(), "bounded_fold_width");
        view.reach = match (view.reach, bytes) {
            (BackingReach::Unknown, _) | (_, None) => BackingReach::Unknown,
            (BackingReach::End(prior), Some(end)) => BackingReach::End(prior.max(end)),
            (_, Some(end)) => BackingReach::End(end),
        };
        watch.route(R::BackingReach, !matches!(view.reach, BackingReach::Unknown), "bounded_siblings");
    }

    pub(super) fn declare(&mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer) {
        self.declare_with(backing, base, table_bias, view, ());
    }

    pub(super) fn declare_with(&mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer, watch: impl Watch) {
        let origin = base.checked_sub(table_bias);
        watch.route(R::BackingOrigin, origin.is_some(), "origin_does_not_underflow");
        let Some(origin) = origin else { return };
        let remaining = view.remaining(origin);
        watch.route(R::BackingMembership, remaining.is_some(), "origin_in_view");
        if let Some(remaining) = remaining {
            let backing = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
            let same = backing.declared.is_none_or(|prior| prior == (view, remaining));
            watch.exact(R::BackingDeclare, same, Some(remaining));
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
        watch.route(R::BackingPresent, view.is_some(), "table_sibling_backing");
        let Some(view) = view else { return Ok(None) };
        if watch.enabled() {
            let route = match (view.reach, view.declared) {
                (BackingReach::Empty, _) => "empty_sibling_reach",
                (BackingReach::End(_), _) => "finite_sibling_reach",
                (BackingReach::Unknown, Some(_)) => "independent_declaration_extent",
                (BackingReach::Unknown, None) => "no_proved_backing_extent",
            };
            watch.route(R::BackingExtent, !matches!((view.reach, view.declared), (BackingReach::Unknown, None)), route);
        }
        let table_fits = || view.declared.is_none_or(|(_, len)| view.table_end <= len);
        let reach_fits = |bytes| view.declared.is_none_or(|(_, len)| bytes <= len);
        if watch.enabled() {
            watch.exact(R::BackingConflict, !view.conflicting, Some(resource as u64));
            if view.conflicting {
                // This candidate has concrete endpoints. Testing it does not
                // choose this declaration or discard the competing view.
                watch.assumed(R::BackingTableFits, 0, table_fits(), "current_declaration_is_the_selected_backing_view",
                    Some(view.table_end), None);
                if let BackingReach::End(bytes) = view.reach {
                    watch.assumed(R::BackingReachFits, 0, reach_fits(u64::from(bytes)),
                        "current_declaration_is_the_selected_backing_view", Some(u64::from(bytes)), None);
                }
            } else {
                watch.exact(R::BackingTableFits, table_fits(), Some(view.table_end));
                if let BackingReach::End(bytes) = view.reach {
                    watch.exact(R::BackingReachFits, reach_fits(u64::from(bytes)), Some(u64::from(bytes)));
                } else {
                    watch.record(R::BackingReachFits, 0, RangeOutcome::NotApplicable("no_finite_sibling_reach"), None, None);
                }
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

pub(super) fn require_bytes(size: Option<u64>, kind: rdna::analysis::ResKind) -> Result<u64, &'static str> {
    size.ok_or(match kind {
        rdna::analysis::ResKind::Global => refusal::BUFFER_UNBOUNDED_GLOBAL,
        _ => refusal::BUFFER_UNBOUNDED,
    })
}

pub(super) fn observe_required_bytes(size: Option<u64>, kind: ResKind, watch: impl Watch) {
    if watch.enabled() {
        watch.result(R::RequiredBytes, &require_bytes(size, kind));
    }
}

/// When the logical length or placement is missing, quantify the numeric
/// tests behind a storage-buffer binding without visiting invented addresses.
pub(super) fn observe_unplaced_storage(align: u64, max: u64, watch: impl Watch) {
    use RangeOutcome as O;
    // The same aligned prefix storage_window computes. Vulkan guarantees a
    // power-of-two alignment. Every bias 0..align-1 occurs in the offset
    // domain, but bias and offset are coupled at the final overflow check.
    watch.record(R::StorageBias, 0, O::UnsignedWindow { lo: 0, hi: u32::MAX.into(), max: align - 1 }, None, None);
    for (rule, passes_if, operand) in [
        (R::StorageSum, "len <= u64::MAX - (offset % alignment)", align),
        (R::StoragePositive, "len != 0 or offset % alignment != 0", align),
        (R::StorageLimit, "len + (offset % alignment) <= maxStorageBufferRange", max),
        (R::StorageEnd, "len <= u64::MAX - offset", 0),
    ] {
        watch.record(rule, 0, O::Relation {
            domain: "offset and len in u64; storage alignment and range limit from fixed device report",
            passes_if,
        }, Some(operand), None);
    }
}

/// Vulkan VUID-VkDescriptorBufferInfo-offset-00340 and range-00342: the
/// range must fit within the buffer after offset. 00341 requires a positive
/// range. The shader's logical length stays separate from the aligned prefix.
/// VUID-VkWriteDescriptorSet-descriptorType-00333 adds maxStorageBufferRange.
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
        watch.exact(R::StorageSum, range.is_some(), Some(bias));
        watch.exact(R::StorageBias, narrow_bias.is_ok(), Some(bias));
        if let Some(range) = range {
            watch.exact(R::StoragePositive, range != 0, Some(range));
            watch.exact(R::StorageLimit, range <= max, Some(max));
        } else {
            // On overflow the mathematical sum is positive and above any
            // VkDeviceSize limit. Its conversion failure remains the first
            // refusal and no descriptor is constructed.
            watch.exact(R::StoragePositive, true, None);
            watch.exact(R::StorageLimit, false, Some(max));
        }
        watch.exact(R::StorageEnd, offset.checked_add(len).is_some(), Some(offset));
    }
    let range = range.ok_or("buffer_over_device_range")?;
    let bias = narrow_bias.map_err(|_| "buffer_over_device_range")?;
    if range == 0 || range > max || offset.checked_add(len).is_none() {
        return Err("buffer_over_device_range");
    }
    Ok((aligned, range, bias))
}

#[cfg(test)]
pub(super) fn witness_checks(watch: impl Watch) {
    use super::issue::{allwhy::what_if::wifrange::witnesses::{Memory, WORDS}, arena::RangeSet};
    let consts = |base, size, control| [Prov::Const(base), Prov::Const(0), Prov::Const(size), Prov::Const(control)];
    let source = consts(WORDS as u32, 64, 3 << 28);
    let ptr = Ptr::Buffer(Box::new(source.clone()), 0);
    let p = vec![Prov::PtrLo(ptr.clone(), 0), Prov::PtrHi(ptr, 0)];
    let buffer = |dwords, scalar| Resource { kind: ResKind::Buffer, dwords, scalar, read: true, written: false,
        formatted: false, atomic: false, table: None, extent: None, proven_extent: None, proven_index: 0,
        proven_voffset: 0, proven_soffset: 0 };
    let malformed = buffer(vec![Prov::Const(0)], true);
    let first = buffer(source.to_vec(), true);
    let bad_bits = buffer(consts(0x4000, 32, 1 << 31).to_vec(), false);
    let contained = buffer(consts(0x3000, 256, 3 << 28).to_vec(), false);
    let empty = buffer(consts(0x3000, 0, 3 << 28).to_vec(), false);
    let short = buffer(consts(0x3020, 8, 3 << 28).to_vec(), false);
    let other = buffer(vec![Prov::Unknown; 4], true);
    let global = Resource { kind: ResKind::Global, proven_extent: Some(15), dwords: p.clone(), ..first.clone() };
    let plan = Plan { resources: vec![malformed, first, empty, contained.clone(), contained,
        short, bad_bits, other, global], table_siblings: vec![(8, BackingReach::End(31))], ..Default::default() };
    let mut memory = Memory::new();
    memory.put(WORDS, &[0x3000, 0]);
    let stale = RangeSet::default();
    let guest = GuestReader::<true, _> { arena: &memory, stale: &stale, unrun: None, blanket: false,
        log: None, sub: None, lax: None, watch };
    let recorded = RecordedBindings::new(&plan);
    assert_eq!(recorded.global_range(&guest, &plan.resources[8], &[], 0, None).unwrap(), (0x3000, Some(15)));
    assert_eq!(recorded.global_range(&guest, &plan.resources[8], &[], 0, Some(Some(0))).unwrap(), (0, Some(0)));
    assert_eq!(recorded.global_range(&guest, &plan.resources[8], &[], 0, Some(Some(17))).unwrap(), (0x3000, Some(17)));
    for base in [0x3022, 0x3030, 0x3100, WORDS, WORDS + 64] {
        let _ = recorded.target(&guest, &p, &[], 0, base);
    }
    let _ = recorded.pointer(&guest, &[Prov::User(0), Prov::User(1)], &[1, 0], 0);
    let _ = recorded.global_range(&guest, &plan.resources[8], &[], 0, Some(None));

    let mut backing = TableBackings::new(&plan);
    backing.include_with(8, 0, 0, watch);
    assert_eq!(backing.bytes_with(0, watch), Ok(None));
    assert_eq!(backing.bytes_with(8, watch), Ok(Some(Some(31))));
    backing.include_with(8, 0, 1, watch);
    let view = |slot, len| RecordedBuffer { slot, range: GuestRange { base: 0x3000, len } };
    backing.declare_with(8, 0x3010, 0x3011, view(3, 64), watch);
    backing.declare_with(8, 0x3010, 0x11, view(3, 64), watch);
    backing.declare_with(8, 0x3000, 0, view(3, 64), watch);
    backing.declare_with(8, 0x3000, 0, view(3, 64), watch);
    assert_eq!(backing.bytes_with(8, watch), Ok(Some(Some(32))));
    backing.declare_with(8, 0x3000, 0, view(4, 16), watch);
    assert_eq!(backing.bytes_with(8, watch), Err("buffer_binding_ambiguous"));

    let mut backup = TableBackings::new(&plan);
    backup.include_with(8, 1, u64::MAX, watch);
    assert_eq!(backup.bytes_with(8, watch), Ok(Some(None)));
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
