use super::*;
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

pub(crate) fn fixtures() -> (WitnessBatch, Vec<Input>) {
    let mut batch = WitnessBatch::default();
    let mut inputs = Vec::new();
    let mut input = |row: RowKey<'static>, class, offer| {
        let input = Input {
            row,
            scenario: "texel-offer",
            class,
            occurrence: Occurrence { command: inputs.len() as u64 + 1, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::Exact { facts: row.prerequisite },
            device_offer: offer,
            specialization: "reported Vulkan texel buffer capabilities",
        };
        inputs.push(input.clone());
        input
    };

    // The two uses ask for distinct feature bits of a mapped Vulkan format.
    let uniform = vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER;
    let storage = vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER;
    for (want, class_if_offered, class_if_missing) in [
        (uniform, "uniform_available", "uniform_missing"),
        (storage, "storage_available", "storage_missing"),
    ] {
        for features in [vk::FormatFeatureFlags::empty(), uniform, storage, uniform | storage] {
            let expected = features.contains(want);
            let class = if expected { class_if_offered } else { class_if_missing };
            let supports = |format, flags| {
                assert_eq!(format, vk::Format::R32_UINT);
                assert_eq!(flags, want);
                features.contains(flags)
            };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(TEXEL_FEATURE, class, u64::from(features.as_raw())));
            assert_eq!(texel_offer_with(&supports, vk::Format::R32_UINT, want, &mut evaluation), expected);
            assert_eq!(texel_offer_with(&supports, vk::Format::R32_UINT, want, &mut Evaluation::off()), expected);
        }
    }

    // Offsets repeat modulo the relevant reported alignment. Sweep every
    // residue at representative offsets of the first two alignment periods,
    // then exercise single-texel and non-power-of-two element widths.
    let mut limits = Limits { uniform_align: 16, storage_align: 8, ..Limits::GUARANTEED };
    for is_storage in [false, true] {
        let period = if is_storage { 8 } else { 16 };
        let (at, prefix, no_prefix) = if is_storage {
            ("storage_original", "storage_prefix", "storage_unreachable")
        } else {
            ("uniform_original", "uniform_prefix", "uniform_unreachable")
        };
        for offset in 0..2 * period {
            // With four-byte elements and these alignments, the containing
            // aligned offset is reachable exactly on four-byte lanes.
            let class = if offset % period == 0 { at }
                else if offset % 4 == 0 { prefix } else { no_prefix };
            let expected = (offset % 4 == 0).then_some((offset % period) / 4);
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(TEXEL_ALIGNMENT, class, period));
            assert_eq!(view_lead_with(&limits, is_storage, 4, offset, &mut evaluation), expected);
            assert_eq!(view_lead(&limits, is_storage, 4, offset), expected);
        }
    }
    limits.uniform_single = true;
    assert_eq!(view_lead(&limits, false, 4, 4), Some(0));
    assert_eq!(view_lead(&limits, false, 3, 9), Some(0));
    assert_eq!(view_lead(&limits, false, 3, 10), None);

    for (length, lead, limit, class, expected) in [
        (0, 0, 8, "below_limit", true),
        (6, 1, 8, "below_limit", true),
        (7, 1, 8, "at_limit", true),
        (8, 0, 8, "at_limit", true),
        (8, 1, 8, "exceeds_limit", false),
        (u64::from(u32::MAX), 1, u32::MAX, "exceeds_limit", false),
        (u64::MAX, 1, 8, "count_overflow", false),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(TEXEL_EXTENT, class, u64::from(limit)));
        assert_eq!(texel_extent_with(length, lead, limit, &mut evaluation), expected);
        assert_eq!(texel_extent_with(length, lead, limit, &mut Evaluation::off()), expected);
    }

    (batch, inputs)
}

#[test]
fn fixcompa_texel_seal_keeps_native_binding_and_refusal() {
    use crate::gpu::native_frame::compute::At;
    use crate::gpu::native_frame::issue::allwhy::what_if::{Policy, Scope, wifcomp::Trace};
    let limits = Limits { max_texel_elements: 4, ..Limits::GUARANTEED };
    let v = crate::gpu::desc::Vsharp::decode(&[0x1000, 4 << 16, 8, (20 << 12) | 0b111_110_101_100]);
    let at = At { queue: 1, submit: 2, seq: 3, packet: 0x1000 };
    let mut scope = Scope::default();
    scope.native_seal_capture = Some(1);
    for offset in [0, 1, 4] {
        let mut trace = Trace::<true>::new(Some(&mut scope), at);
        let mut native = trace.native_decision_trace().unwrap();
        let supports = |_, _| true;
        let sealed = texel_view_sealed(&limits, &supports, &v, &[], NumClass::Any, false, 4, 16, offset, &mut native, |_| {});
        let off = texel_view(&limits, &supports, &v, &[], NumClass::Any, false, 4, 16, offset);
        assert_eq!(sealed.as_ref().err(), off.as_ref().err());
        if let (Ok((a, class_a, info_a)), Ok((b, class_b, info_b))) = (sealed, off) {
            assert_eq!(std::mem::discriminant(&a), std::mem::discriminant(&b));
            assert_eq!(class_a, class_b);
            assert_eq!((info_a.count, info_a.lead, info_a.back), (info_b.count, info_b.lead, info_b.back));
        }
    }
    let branches: Vec<_> = On::seal_batch(&mut scope).events().map(|(witness, _, _)| witness.branch()).collect();
    assert!(branches.contains(&"wifcomp.texel.align.unreachable"));
    assert!(branches.contains(&"wifcomp.texel.align.prefix"));
    assert!(branches.contains(&"wifcomp.texel.extent.above_limit"));
}
