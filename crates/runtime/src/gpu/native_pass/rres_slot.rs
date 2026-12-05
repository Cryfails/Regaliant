//! The slot resolver contract for the owned pass close: named refusals, and no native source yet.
//!
//! `RresSlots` is the shape the close-time resolve will have (`resolve_index`, `resolve_resource`, `finish`), and
//! the adapter that lets the current `SlotResolver` trait call it. Every input check that needs only the draw's own
//! words is done here and refuses by name. An index or resource that passes them refuses `rres_native_source_missing`:
//! no answer is produced from the fe2 mirror or the old image cache (no `place_try`, `view_try` or `sampler_try`
//! call), so `finish` always returns empty answers, reads and sampled lists.
//!
//! Off is zero work: nothing builds an `RresSlots` unless the caller does, and no caller is wired yet.
//! The refusal names come first from the check order below; none defaults a width, a size, a format or a layout.

#![allow(dead_code)]

use rdna::translate::ResSpec;

use super::direct::{
    bindings::{Descriptor, INFO_DWORDS},
    depth_slots::SlotResolver,
    derive::Index,
    plan::{Kind, LoweredResource},
    walk::IndexBinding,
};
use crate::gpu::desc::{Tsharp, Vsharp};
use crate::gpu::exec::rres::Placement;
use crate::gpu::images::ImageKey;

/// A named refusal of one index or resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SlotRefusal(pub &'static str);

/// Index width is not 2 or 4 bytes.
pub(in crate::gpu::native_pass) const INDEX_WIDTH: &str = "rres_index_width";
/// Count times width overflows or is zero.
pub(in crate::gpu::native_pass) const INDEX_SIZE: &str = "rres_index_size";
/// The index base is null.
pub(in crate::gpu::native_pass) const INDEX_NULL: &str = "rres_index_null";
/// The index base is not a multiple of the width.
pub(in crate::gpu::native_pass) const INDEX_UNALIGNED: &str = "rres_index_unaligned";
/// The resource is written, or not a plain buffer.
pub(in crate::gpu::native_pass) const BUFFER_KIND: &str = "rres_buffer_kind";
/// The raw words are not 4, 8 and 4 for a buffer, image and sampler.
pub(in crate::gpu::native_pass) const WORDS_SHAPE: &str = "rres_words_shape";
/// The V# has no size, a zero size or one over `u32::MAX`.
pub(in crate::gpu::native_pass) const BUFFER_UNSIZED: &str = "rres_buffer_unsized";
/// The V# range is outside the guest's addresses.
pub(in crate::gpu::native_pass) const BUFFER_RANGE: &str = "rres_buffer_range";
/// Pixel-stage descriptor words are not read by a proven read yet (F6).
pub(in crate::gpu::native_pass) const PIXEL_WORDS_UNREAD: &str = "rres_pixel_words_unread";
/// No `ResSpec` was given, or the words do not match it.
pub(in crate::gpu::native_pass) const SPEC_UNPROVEN: &str = "rres_spec_unproven";
/// Every input is valid, and there is no native source for the answer.
pub(in crate::gpu::native_pass) const NATIVE_SOURCE_MISSING: &str = "rres_native_source_missing";

/// What a close hands back. Always empty today: nothing is resolved without a native source.
#[derive(Default)]
pub(in crate::gpu::native_pass) struct SlotAnswers {
    pub answers: Vec<Placement>,
    pub reads: Vec<(u64, u64)>,
    pub sampled: Vec<ImageKey>,
}

/// The close-time resolver. It holds no walk, no executor and no cache handle: it cannot call the old core.
#[derive(Default)]
pub(in crate::gpu::native_pass) struct RresSlots {
    answers: SlotAnswers,
    /// The first refusal the `SlotResolver` adapter saw.
    refused: Option<&'static str>,
}

impl RresSlots {
    pub(in crate::gpu::native_pass) fn new() -> Self { Self::default() }

    /// The first refusal name the adapter saw, if any.
    pub(in crate::gpu::native_pass) fn refused(&self) -> Option<&'static str> { self.refused }

    pub(in crate::gpu::native_pass) fn resolve_index(&mut self, index: Index) -> Result<IndexBinding, SlotRefusal> {
        check_index(index)?;
        Err(SlotRefusal(NATIVE_SOURCE_MISSING))
    }

    pub(in crate::gpu::native_pass) fn resolve_resource(
        &mut self, resource: &LoweredResource, spec: Option<&ResSpec>, pixel: bool, raw: &[u32],
    ) -> Result<(Descriptor, [u32; INFO_DWORDS]), SlotRefusal> {
        check_resource(resource, spec, pixel, raw)?;
        Err(SlotRefusal(NATIVE_SOURCE_MISSING))
    }

    pub(in crate::gpu::native_pass) fn finish(self) -> SlotAnswers { self.answers }

    fn note(&mut self, refusal: SlotRefusal) {
        self.refused.get_or_insert(refusal.0);
    }
}

/// The current trait gives no `ResSpec`, so every resource refuses `rres_spec_unproven` at best. A refusal returns
/// None and its first name stays in `refused`.
impl SlotResolver for RresSlots {
    fn index(&mut self, index: Index) -> Option<IndexBinding> {
        match self.resolve_index(index) {
            Ok(binding) => Some(binding),
            Err(refusal) => { self.note(refusal); None }
        }
    }

    fn resource(&mut self, resource: &LoweredResource, pixel: bool, raw: &[u32]) -> Option<(Descriptor, [u32; INFO_DWORDS])> {
        match self.resolve_resource(resource, None, pixel, raw) {
            Ok(answer) => Some(answer),
            Err(refusal) => { self.note(refusal); None }
        }
    }
}

/// The index's input checks. `Index.width` is in bytes (2 or 4).
fn check_index(index: Index) -> Result<u64, SlotRefusal> {
    if index.width != 2 && index.width != 4 { return Err(SlotRefusal(INDEX_WIDTH)); }
    let size = u64::from(index.count).checked_mul(u64::from(index.width))
        .filter(|&size| size > 0).ok_or(SlotRefusal(INDEX_SIZE))?;
    if index.base == 0 { return Err(SlotRefusal(INDEX_NULL)); }
    if index.base % u64::from(index.width) != 0 { return Err(SlotRefusal(INDEX_UNALIGNED)); }
    Ok(size)
}

/// The resource's input checks, in order: kind, words shape, pixel, spec, then the words' own values.
fn check_resource(resource: &LoweredResource, spec: Option<&ResSpec>, pixel: bool, raw: &[u32]) -> Result<(), SlotRefusal> {
    if resource.kind == Kind::Buffer && (resource.written || resource.global != Some(false)) {
        return Err(SlotRefusal(BUFFER_KIND));
    }
    let shape = match resource.kind { Kind::Buffer => 4, Kind::Image => 8, Kind::Sampler { .. } => 4 };
    if raw.len() != shape { return Err(SlotRefusal(WORDS_SHAPE)); }
    if pixel { return Err(SlotRefusal(PIXEL_WORDS_UNREAD)); }
    let spec = spec.ok_or(SlotRefusal(SPEC_UNPROVEN))?;
    match (resource.kind, spec) {
        (Kind::Buffer, ResSpec::Buffer { format, dst_sel }) => {
            let v = Vsharp::decode(raw);
            if (v.format, v.dst_sel) != (*format, *dst_sel) { return Err(SlotRefusal(SPEC_UNPROVEN)); }
            let size = v.byte_size().filter(|&n| n > 0 && n <= u64::from(u32::MAX)).ok_or(SlotRefusal(BUFFER_UNSIZED))?;
            if !crate::gpu::cp::valid(v.base, size) { return Err(SlotRefusal(BUFFER_RANGE)); }
        }
        (Kind::Image, ResSpec::Image { dim, .. }) => {
            let t = Tsharp::decode(raw);
            if rdna::translate::ImageDim::from_type(t.ty, t.depth) != Some(*dim) { return Err(SlotRefusal(SPEC_UNPROVEN)); }
        }
        (Kind::Sampler { .. }, ResSpec::Sampler) => {}
        _ => return Err(SlotRefusal(SPEC_UNPROVEN)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::translate::{ImageDim, NumClass};

    fn index(base: u64, count: u32, width: u8) -> Index { Index { base, count, width } }

    fn resource(kind: Kind, written: bool, global: Option<bool>) -> LoweredResource {
        LoweredResource {
            kind, resource: 0, binding: 1, info_dst: 0, written, global,
            words: Default::default(), descriptor: Default::default(),
        }
    }

    fn buffer() -> LoweredResource { resource(Kind::Buffer, false, Some(false)) }
    fn image() -> LoweredResource { resource(Kind::Image, false, None) }
    fn sampler() -> LoweredResource { resource(Kind::Sampler { compare: false }, false, None) }

    const FORMAT: u8 = 75;
    const DST: u16 = 0xfac;
    const BASE: u64 = 0x4_0000_1000;

    fn vsharp(base: u64, stride: u32, records: u32, oob: u32) -> [u32; 4] {
        [base as u32, (base >> 32) as u32 | (stride << 16), records, u32::from(DST) | (u32::from(FORMAT) << 12) | (oob << 28)]
    }

    fn spec_buffer() -> ResSpec { ResSpec::Buffer { format: FORMAT, dst_sel: DST } }
    fn spec_image() -> ResSpec { ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false } }
    fn tsharp(ty: u32) -> [u32; 8] { [0, 0, 0, ty << 28, 0, 0, 0, 0] }

    fn name<T>(r: Result<T, SlotRefusal>) -> &'static str { match r { Err(refusal) => refusal.0, Ok(_) => panic!("accepted") } }

    fn buffer_name(v: &[u32], spec: Option<&ResSpec>, r: &LoweredResource, pixel: bool) -> &'static str {
        name(RresSlots::new().resolve_resource(r, spec, pixel, v))
    }

    #[test]
    fn rres_slot_index_checks_refuse_by_name() {
        let mut slots = RresSlots::new();
        assert_eq!(name(slots.resolve_index(index(0x1000, 3, 8))), INDEX_WIDTH);
        assert_eq!(name(slots.resolve_index(index(0x1000, 3, 0))), INDEX_WIDTH);
        assert_eq!(name(slots.resolve_index(index(0x1000, 0, 2))), INDEX_SIZE);
        assert_eq!(name(slots.resolve_index(index(0, 3, 2))), INDEX_NULL);
        assert_eq!(name(slots.resolve_index(index(0x1002, 3, 4))), INDEX_UNALIGNED);
        assert_eq!(name(slots.resolve_index(index(0x1001, 3, 2))), INDEX_UNALIGNED);
        assert_eq!(check_index(index(0x1000, 3, 4)).unwrap(), 12);
        assert_eq!(check_index(index(0x1002, u32::MAX, 2)).unwrap(), u64::from(u32::MAX) * 2);
    }

    #[test]
    fn rres_slot_valid_index_refuses_native_source_missing() {
        for width in [2, 4] {
            assert_eq!(name(RresSlots::new().resolve_index(index(0x1000, 3, width))), NATIVE_SOURCE_MISSING);
        }
    }

    #[test]
    fn rres_slot_buffer_checks_refuse_by_name() {
        let spec = spec_buffer();
        let good = vsharp(BASE, 16, 16, 3);
        assert_eq!(buffer_name(&good, Some(&spec), &resource(Kind::Buffer, true, Some(false)), false), BUFFER_KIND);
        assert_eq!(buffer_name(&good, Some(&spec), &resource(Kind::Buffer, false, Some(true)), false), BUFFER_KIND);
        assert_eq!(buffer_name(&good, Some(&spec), &resource(Kind::Buffer, false, None), false), BUFFER_KIND);
        assert_eq!(buffer_name(&good[..3], Some(&spec), &buffer(), false), WORDS_SHAPE);
        assert_eq!(buffer_name(&[0; 8], Some(&spec), &buffer(), false), WORDS_SHAPE);
        // No range check: no size.
        assert_eq!(buffer_name(&vsharp(BASE, 16, 16, 2), Some(&spec), &buffer(), false), BUFFER_UNSIZED);
        // Zero records, and a size over u32::MAX.
        assert_eq!(buffer_name(&vsharp(BASE, 16, 0, 3), Some(&spec), &buffer(), false), BUFFER_UNSIZED);
        assert_eq!(buffer_name(&vsharp(BASE, 16, 0x1000_0000, 3), Some(&spec), &buffer(), false), BUFFER_UNSIZED);
        // Outside the guest's addresses.
        assert_eq!(buffer_name(&vsharp(0x1000, 16, 16, 3), Some(&spec), &buffer(), false), BUFFER_RANGE);
        // A format that is not the spec's.
        let other = ResSpec::Buffer { format: FORMAT + 1, dst_sel: DST };
        assert_eq!(buffer_name(&good, Some(&other), &buffer(), false), SPEC_UNPROVEN);
    }

    #[test]
    fn rres_slot_shape_checks_other_kinds() {
        let spec = spec_image();
        assert_eq!(buffer_name(&[0; 4], Some(&spec), &image(), false), WORDS_SHAPE);
        assert_eq!(buffer_name(&[0; 8], Some(&ResSpec::Sampler), &sampler(), false), WORDS_SHAPE);
    }

    #[test]
    fn rres_slot_spec_none_refuses_spec_unproven() {
        let good = vsharp(BASE, 16, 16, 3);
        assert_eq!(buffer_name(&good, None, &buffer(), false), SPEC_UNPROVEN);
        assert_eq!(buffer_name(&tsharp(9), None, &image(), false), SPEC_UNPROVEN);
        assert_eq!(buffer_name(&[0; 4], None, &sampler(), false), SPEC_UNPROVEN);
        // A spec of another kind is not a proof either.
        assert_eq!(buffer_name(&good, Some(&ResSpec::Sampler), &buffer(), false), SPEC_UNPROVEN);
        assert_eq!(buffer_name(&tsharp(10), Some(&spec_image()), &image(), false), SPEC_UNPROVEN);
    }

    #[test]
    fn rres_slot_pixel_refuses_pixel_words_unread() {
        let good = vsharp(BASE, 16, 16, 3);
        assert_eq!(buffer_name(&good, Some(&spec_buffer()), &buffer(), true), PIXEL_WORDS_UNREAD);
        assert_eq!(buffer_name(&tsharp(9), Some(&spec_image()), &image(), true), PIXEL_WORDS_UNREAD);
        assert_eq!(buffer_name(&[0; 4], None, &sampler(), true), PIXEL_WORDS_UNREAD);
    }

    #[test]
    fn rres_slot_valid_resources_refuse_native_source_missing() {
        let good = vsharp(BASE, 16, 16, 3);
        assert_eq!(buffer_name(&good, Some(&spec_buffer()), &buffer(), false), NATIVE_SOURCE_MISSING);
        assert_eq!(buffer_name(&tsharp(9), Some(&spec_image()), &image(), false), NATIVE_SOURCE_MISSING);
        assert_eq!(buffer_name(&[0; 4], Some(&ResSpec::Sampler), &sampler(), false), NATIVE_SOURCE_MISSING);
    }

    #[test]
    fn rres_slot_adapter_keeps_the_first_refusal_name() {
        let mut slots = RresSlots::new();
        assert_eq!(slots.refused(), None);
        assert!(SlotResolver::index(&mut slots, index(0x1000, 3, 8)).is_none());
        assert_eq!(slots.refused(), Some(INDEX_WIDTH));
        assert!(SlotResolver::resource(&mut slots, &buffer(), false, &vsharp(BASE, 16, 16, 3)).is_none());
        assert!(SlotResolver::index(&mut slots, index(0x1000, 3, 2)).is_none());
        assert_eq!(slots.refused(), Some(INDEX_WIDTH));
        let mut slots = RresSlots::new();
        assert!(SlotResolver::resource(&mut slots, &buffer(), false, &vsharp(BASE, 16, 16, 3)).is_none());
        assert_eq!(slots.refused(), Some(SPEC_UNPROVEN));
        assert!(SlotResolver::index(&mut slots, index(0, 3, 2)).is_none());
        assert_eq!(slots.refused(), Some(SPEC_UNPROVEN));
    }

    #[test]
    fn rres_slot_finish_is_empty() {
        let mut slots = RresSlots::new();
        let _ = slots.resolve_index(index(0x1000, 3, 2));
        let done = slots.finish();
        assert!(done.answers.is_empty() && done.reads.is_empty() && done.sampled.is_empty());
    }
}
