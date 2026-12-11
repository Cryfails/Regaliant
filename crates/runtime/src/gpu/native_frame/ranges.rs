//! Logical guest ranges. Arena mappings validate placement after a range is proven.

use super::compute::GuestRange;
use super::draw::refusal;
use super::guest::{Addr, GuestReader, Why};
use crate::gpu::desc::Vsharp;
use rdna::analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource};
use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;

pub(super) const GUEST_END: u64 = 1 << 48;

pub(super) fn guest_range(base: u64, len: u64) -> Result<GuestRange, &'static str> {
    if base >= GUEST_END || len > GUEST_END - base {
        return Err("buffer_range_out_of_address_space");
    }
    Ok(GuestRange { base, len })
}

/// RDNA2 ISA §7.2.1 and Table 37: SMEM does not use vector OOB_SELECT.
pub(super) fn scalar_span(v: &Vsharp) -> GuestRange {
    GuestRange { base: v.base & !3, len: u64::from(v.num_records) * u64::from(v.stride.max(1)) }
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
        &self, guest: &GuestReader<'_, OBSERVE>, prov: &'a [Prov], user: &[u32], code_base: u64,
    ) -> Result<(Addr, u32), Why> {
        if let Some((words, offset, bias)) = Self::source(prov) {
            let mut pointers = self.pointers.borrow_mut();
            let addr = pointers.entry((words, offset)).or_insert_with(|| {
                let before = guest.lax.map(|l| l.borrow().len());
                let range = self.sources.borrow_mut().entry(words)
                    .or_insert_with(|| guest.scalar_binding(words, user, code_base)).clone()?;
                let addr = guest.pointer_in_binding(range, offset)?;
                if before != guest.lax.map(|l| l.borrow().len()) {
                    return Err(Why::at(super::compute::refusal::IMAGE_TABLE_EXTENT, range.base + u64::from(offset)));
                }
                Ok(addr)
            }).clone()?;
            return Ok((addr, bias));
        }
        guest.pair_addr(prov, user, code_base)
    }

    fn record_targets<const OBSERVE: bool>(&self, guest: &GuestReader<'_, OBSERVE>, user: &[u32], code_base: u64) -> Vec<(RecordedBuffer, u64)> {
        // A substituted word cannot declare a view. Guest still records attempted reads for stage memo invalidation.
        let guest = GuestReader { lax: None, ..*guest };
        let mut targets = Vec::new();
        for (slot, res) in self.plan.resources.iter().enumerate() {
            if !matches!(res.kind, ResKind::Buffer | ResKind::ImageTable) {
                continue;
            }
            let Ok(words) = <&[Prov; 4]>::try_from(res.dwords.as_slice()) else { continue };
            let Ok(v) = guest.binding_vsharp(words, user, code_base) else { continue };
            // ISA §7.2.1 and §8.1.5. Only a checked, linear V# supplies a contiguous declaration here.
            let range = if res.scalar || res.kind == ResKind::ImageTable {
                super::guest::scalar_vsharp_range(&v).ok()
            } else if !super::fmtbuf::swizzled(&v) && super::fmtbuf::v_sharp_fields(&v).is_ok() {
                v.isa_bytes().and_then(|len| guest_range(v.base, len).ok())
            } else {
                None
            };
            if let Some(range) = range.filter(|r| r.len != 0) {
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
    pub(super) fn target<const OBSERVE: bool>(&self, guest: &GuestReader<'_, OBSERVE>, prov: &[Prov], user: &[u32], code_base: u64, base: u64) -> Option<RecordedBuffer> {
        let targets = self.targets.get_or_init(|| self.record_targets(guest, user, code_base));
        let through = targets.partition_point(|(view, _)| view.range.base <= base);
        let mut target: Option<RecordedBuffer> = None;
        for &(view, prefix_end) in targets[..through].iter().rev() {
            if base >= prefix_end {
                break;
            }
            let words = self.plan.resources[view.slot].dwords.as_slice();
            if base >= view.range.base + view.range.len || prov.iter().any(|half| match half {
                Prov::PtrLo(Ptr::Buffer(source, _), _) | Prov::PtrHi(Ptr::Buffer(source, _), _) => source.as_slice() == words,
                _ => false,
            }) {
                continue;
            }
            if let Some(prior) = target {
                if prior.range != view.range || self.plan.resources[prior.slot].dwords != words {
                    return None;
                }
            }
            // The same provenance and span can appear in multiple uses (for example, scalar and vector).
            if target.is_none_or(|prior| view.slot < prior.slot) {
                target = Some(view);
            }
        }
        target
    }

    pub(super) fn global_range<const OBSERVE: bool>(
        &self, guest: &GuestReader<'_, OBSERVE>, res: &'a Resource, user: &[u32], code_base: u64, table_bytes: Option<Option<u64>>,
    ) -> Result<(u64, Option<u64>), Why> {
        if table_bytes == Some(Some(0)) {
            return Ok((0, Some(0)));
        }
        let before = guest.lax.map(|l| l.borrow().len());
        let (addr, bias) = self.pointer(guest, &res.dwords, user, code_base)?;
        let addr = match addr {
            Addr::Known(addr) => addr,
            Addr::Gpu(chain) => return Err(Why::at(super::compute::refusal::DESC_GPU_GLOBAL_POINTER, chain.base)),
        };
        let base = addr.checked_add(u64::from(bias)).filter(|&base| base < GUEST_END)
            .ok_or_else(|| Why::at("buffer_range_out_of_address_space", addr))?;
        let base = if res.scalar || table_bytes.is_some() { base & !3 } else { base };
        if let Some(bytes) = table_bytes {
            return Ok((base, bytes));
        }
        let proof = super::compute::global_extent(res);
        let declared = if before == guest.lax.map(|l| l.borrow().len()) {
            self.target(guest, &res.dwords, user, code_base, base).and_then(|view| view.remaining(base))
        } else {
            None
        };
        if proof.zip(declared).is_some_and(|(reach, len)| reach > len) {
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
        if entries == 0 {
            return;
        }
        let view = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
        let end = entries.saturating_mul(32).saturating_add(u64::from(bias));
        view.table_end = view.table_end.max(end);
        let bytes = u32::try_from(end).ok();
        view.reach = match (view.reach, bytes) {
            (BackingReach::Unknown, _) | (_, None) => BackingReach::Unknown,
            (BackingReach::End(prior), Some(end)) => BackingReach::End(prior.max(end)),
            (_, Some(end)) => BackingReach::End(end),
        };
    }

    pub(super) fn declare(&mut self, backing: usize, base: u64, table_bias: u64, view: RecordedBuffer) {
        let Some(origin) = base.checked_sub(table_bias) else { return };
        if let Some(remaining) = view.remaining(origin) {
            let backing = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
            if backing.declared.is_some_and(|prior| prior != (view, remaining)) {
                backing.conflicting = true;
            }
            backing.declared = Some((view, remaining));
        }
    }

    /// Outer None means no table uses this backing.
    pub(super) fn bytes(&self, resource: usize) -> Result<Option<Option<u64>>, &'static str> {
        let Some(view) = self.views.get(resource).copied().flatten() else { return Ok(None) };
        if view.conflicting {
            return Err("buffer_binding_ambiguous");
        }
        if view.declared.is_some_and(|(_, len)| view.table_end > len) {
            return Err("buffer_access_outside_binding");
        }
        let bytes = match view.reach {
            BackingReach::Empty => Some(0),
            BackingReach::End(bytes) => {
                let bytes = u64::from(bytes);
                if view.declared.is_some_and(|(_, len)| bytes > len) {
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

/// Vulkan VUID-VkDescriptorBufferInfo-offset-00340 and range-00342: the
/// range must fit within the buffer after offset. 00341 requires a positive
/// range. The shader's logical length stays separate from the aligned prefix.
/// VUID-VkWriteDescriptorSet-descriptorType-00333 adds maxStorageBufferRange.
pub(super) fn storage_window(offset: u64, len: u64, align: u64, max: u64) -> Result<(u64, u64, u32), &'static str> {
    let aligned = offset & !(align - 1);
    let bias = offset - aligned;
    let range = bias.checked_add(len).ok_or("buffer_over_device_range")?;
    let bias = u32::try_from(bias).map_err(|_| "buffer_over_device_range")?;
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
