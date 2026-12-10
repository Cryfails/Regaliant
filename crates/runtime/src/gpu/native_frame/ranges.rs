//! Logical guest ranges. Arena mappings validate placement after a range is proven.

use super::compute::GuestRange;
use super::draw::refusal;
use super::guest::{Addr, Guest, Why};
use crate::gpu::desc::Vsharp;
use rdna::analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource};
use std::cell::RefCell;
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

/// Active scalar bindings of one stage or dispatch. A slot is identified
/// by the descriptor's full SH provenance in this command, including both
/// pointer halves. A registration or equal numerical address is insufficient.
pub(super) struct RecordedBindings<'a> {
    scalar: HashMap<&'a [Prov; 4], (usize, Result<GuestRange, Why>)>,
    pointers: RefCell<HashMap<(usize, u32), Result<Addr, Why>>>,
}

impl<'a> RecordedBindings<'a> {
    pub(super) fn new(plan: &'a Plan, guest: &Guest<'_>, user: &[u32], code_base: u64) -> Self {
        let mut scalar = HashMap::new();
        for res in plan.resources.iter().filter(|res| res.kind == ResKind::ImageTable) {
            let Some((words, _, _)) = Self::source(&res.dwords) else { continue };
            if let std::collections::hash_map::Entry::Vacant(slot) = scalar.entry(words) {
                if let Some(binding) = plan.resources.iter().position(|binding| binding.kind == ResKind::Buffer && binding.scalar && binding.dwords == words.as_slice()) {
                    slot.insert((binding, guest.scalar_binding(words, user, code_base)));
                }
            }
        }
        Self { scalar, pointers: RefCell::new(HashMap::new()) }
    }

    fn source(prov: &[Prov]) -> Option<(&[Prov; 4], u32, u32)> {
        match prov {
            [Prov::PtrLo(Ptr::Buffer(words, offset), bias), Prov::PtrHi(Ptr::Buffer(hi, hi_offset), hi_bias)]
                if words == hi && offset == hi_offset && bias == hi_bias => Some((words, *offset, *bias)),
            _ => None,
        }
    }

    pub(super) fn table_pointer(
        &self, guest: &Guest<'_>, prov: &[Prov], user: &[u32], code_base: u64,
    ) -> Result<(Addr, u32, Option<GuestRange>), Why> {
        if let Some((words, offset, bias)) = Self::source(prov) {
            if let Some((slot, view)) = self.scalar.get(words) {
                let view = *view.as_ref().map_err(Clone::clone)?;
                let mut pointers = self.pointers.borrow_mut();
                let addr = pointers.entry((*slot, offset)).or_insert_with(|| guest.pointer_in_binding(view, offset)).clone()?;
                return Ok((addr, bias, Some(view)));
            }
        }
        let (addr, bias) = guest.pair_addr(prov, user, code_base)?;
        Ok((addr, bias, None))
    }
    pub(super) fn global_base(
        &self, guest: &Guest<'_>, prov: &[Prov], user: &[u32], code_base: u64,
    ) -> Result<u64, Why> {
        let (addr, bias, _) = self.table_pointer(guest, prov, user, code_base)?;
        match addr {
            Addr::Known(addr) => addr.checked_add(u64::from(bias)).filter(|&base| base < GUEST_END)
                .ok_or_else(|| Why::at("buffer_range_out_of_address_space", addr)),
            Addr::Gpu(chain) => Err(Why::at(super::compute::refusal::DESC_GPU_GLOBAL_POINTER, chain.base)),
        }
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
    declared: Option<u64>,
    conflicting: bool,
}

impl TableBackings {
    pub(super) fn new(plan: &Plan) -> Self {
        let mut views = Vec::new();
        if !plan.table_siblings.is_empty() {
            views.resize(plan.resources.len(), None);
            for &(resource, reach) in &plan.table_siblings {
                views[resource] = Some(TableBacking { reach, declared: None, conflicting: false });
            }
        }
        Self { views }
    }

    pub(super) fn include(&mut self, backing: usize, bias: u32, entries: u64) {
        if entries == 0 {
            return;
        }
        let view = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
        let bytes = entries.checked_mul(32).and_then(|n| n.checked_add(u64::from(bias))).and_then(|n| u32::try_from(n).ok());
        view.reach = match (view.reach, bytes) {
            (BackingReach::Unknown, _) | (_, None) => BackingReach::Unknown,
            (BackingReach::End(prior), Some(end)) => BackingReach::End(prior.max(end)),
            (_, Some(end)) => BackingReach::End(end),
        };
    }

    pub(super) fn declare(&mut self, backing: usize, base: u64, table_bias: u64, view: GuestRange) {
        let Some(origin) = base.checked_sub(table_bias) else { return };
        let Some(offset) = origin.checked_sub(view.base) else { return };
        if let Some(remaining) = view.len.checked_sub(offset) {
            let backing = self.views[backing].as_mut().expect("a table backing has a sibling inventory");
            if backing.declared.is_some_and(|prior| prior != remaining) {
                backing.conflicting = true;
            }
            backing.declared = Some(remaining);
        }
    }

    /// Outer None means no table uses this backing.
    pub(super) fn bytes(&self, resource: usize) -> Result<Option<Option<u64>>, &'static str> {
        let Some(view) = self.views.get(resource).copied().flatten() else { return Ok(None) };
        if view.conflicting {
            return Err("buffer_binding_ambiguous");
        }
        let bytes = match view.reach {
            BackingReach::Empty => Some(0),
            BackingReach::End(bytes) => {
                let bytes = u64::from(bytes);
                if view.declared.is_some_and(|len| bytes > len) {
                    return Err("buffer_access_outside_binding");
                }
                Some(bytes)
            }
            BackingReach::Unknown => view.declared,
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
        fold.declare(0, 0x1020, 32, GuestRange { base: 0x1000, len: 64 });
        assert_eq!(fold.bytes(0), Err("buffer_access_outside_binding"));
        fold.declare(0, 0x1020, 32, GuestRange { base: 0x1000, len: 128 });
        assert_eq!(fold.bytes(0), Err("buffer_binding_ambiguous"));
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
