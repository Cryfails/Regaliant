//! Descriptor fixtures for the normal what-if catalogue gate.

use super::{AT, CATALOGUE, Capture, Memory, Outcome, Rule, Scope, Watch, Witness, missing};
use crate::gpu::{
    desc::Vsharp,
    native_frame::{
        bindless, compute::{GuestRange, Lookup, ProgramRegistry},
        draw::{StageMem, Stages}, fmtbuf, guest::GuestReader,
        images::{self, srgbpair, vkformat}, issue::seam::{Arena, BufRef, ImageUses, Unrun, BookRef, fakes::NoImages},
        ring, stagedecode::{self, DeviceFacts, NativeStages, StageObject, StageObjects},
    },
    native_pass::rres_sampler::{self as sampler, SampleUses, SamplerCaps},
};
use ash::vk;
use rdna::analysis::{Plan, Ptr, ScalarLoad};
use rdna::translate::{self as tr, NumClass, fmtplan::TexelAccess};
use std::{collections::BTreeMap, sync::Arc};

pub(super) const OWNERS: [&str; 8] = [
    "images/tsharp.rs", "../native_pass/rres_sampler.rs", "stagedecode.rs", "fmtbuf.rs",
    "bindless.rs", "issue/allwhy/what_if.rs", "../desc.rs", "images/srgbpair.rs",
];

pub(super) fn owns(owner: &str) -> bool {
    owner.split_once("::").is_some_and(|(file, _)| OWNERS.contains(&file))
}

fn buffer_checks(watch: impl Watch) {
    for word in [None, Some(0), Some(1 << 30), Some(1 << 25)] {
        fmtbuf::observe_vsharp_fields(word, watch);
    }
    for (format, select) in [(None, None), (Some(60), Some(0)), (Some(127), Some(1))] {
        fmtbuf::observe_vsharp_format(format.map(|f| f << 12), watch);
        fmtbuf::observe_vsharp_oob((select.is_some()).then_some(41), select.map(|s| s << 28), watch);
    }

    let v = Vsharp::decode(&[0, 4 << 16, 32, (60 << 12) | 0xfac]);
    let access = TexelAccess {
        pc: 0, res: 0, store: false, class: NumClass::Any, comps: 4, idxen: true,
        offset: 0, dynamic: false, own_format: None,
    };
    for offer in [false, true] {
        let support = |_, _| offer;
        let limits = fmtbuf::Limits { max_texel_elements: 32, ..fmtbuf::Limits::GUARANTEED };
        for (offset, size) in [(0, 128), (4, 128), (1, 128), (16, 124)] {
            let with = fmtbuf::texel_view_with_watch(&limits, &support, &v, &[&access], NumClass::Any, false, 4, size, offset, watch);
            let without = fmtbuf::texel_view(&limits, &support, &v, &[&access], NumClass::Any, false, 4, size, offset);
            assert_eq!(format!("{with:?}"), format!("{without:?}"));
        }
    }
}

fn texture_words(ty: u32, format: u32, width: u32, height: u32) -> [u32; 8] {
    [1, (format << 20) | (((width - 1) & 3) << 30),
        ((width - 1) >> 2) | ((height - 1) << 14), (ty << 28) | 0xfac, 0, 0, 0, 0]
}

fn image_checks(watch: impl Watch) {
    use vk::FormatFeatureFlags as F;
    let optional_format = vk::Format::A1B5G5R5_UNORM_PACK16_KHR;
    let full = F::SAMPLED_IMAGE | F::TRANSFER_SRC | F::TRANSFER_DST | F::SAMPLED_IMAGE_FILTER_LINEAR;
    for features in [F::empty(), full] {
        vkformat::made_up_device(Some((true, [(optional_format, features)].into())));
        images::observe_texture_fields(texture_words(9, 134, 64, 16).map(Some), Some(ImageUses::default()), false, watch);
        images::observe_texture_fields([None; 8], Some(ImageUses::default()), false, watch);
        images::observe_texture_fields([None; 8], Some(ImageUses { array_form: true, plain_form: true, ..Default::default() }), true, watch);
    }
    vkformat::made_up_device(None);

    let offered = texture_words(9, 56, 64, 16);
    // Table 45 has a nine-bit T# format. Table 47 gives no encoding
    // for 511, so the native format lookup has no candidate to offer.
    let reserved_format = texture_words(9, 511, 64, 16);
    assert!(images::texture_spec(&reserved_format).is_err());
    images::observe_texture_fields(reserved_format.map(Some), Some(ImageUses::default()), false, watch);
    let mut no_base = offered;
    no_base[0] = 0;
    let mut bad_bits = offered;
    bad_bits[7] = 1;
    let mut bad_pitch = offered;
    // 65 RGBA8 texels are greater than width but do not give a 256-byte row.
    bad_pitch[4] = 64;
    let mut bad_component = offered;
    bad_component[3] = (bad_component[3] & !7) | 2;
    let mut bad_mips = offered;
    bad_mips[3] |= 7 << 16;
    let mut good_volume = texture_words(10, 56, 16, 16);
    good_volume[3] |= 5 << 20;
    let bad_volume_mode = texture_words(10, 56, 16, 16);
    let mut bad_volume_format = good_volume;
    bad_volume_format[1] = (bad_volume_format[1] & !(511 << 20)) | (169 << 20);
    let mut good_samples = texture_words(14, 56, 16, 16);
    good_samples[3] |= 2 << 16;
    good_samples[5] = 2 << 4;
    let mut bad_samples = good_samples;
    bad_samples[5] = 3 << 4;
    let good_use = ImageUses { plain_form: true, ..Default::default() };
    let bad_use = ImageUses { array_form: true, ..good_use };
    for (words, uses, storage) in [
        (offered, good_use, false), (no_base, good_use, false), (bad_bits, good_use, false),
        (bad_pitch, good_use, false), (bad_component, good_use, false), (bad_mips, good_use, false),
        (good_samples, good_use, false), (bad_samples, good_use, false), (good_samples, good_use, true),
        (good_volume, good_use, false), (bad_volume_mode, good_use, false), (bad_volume_format, good_use, false),
        (offered, bad_use, false),
    ] {
        let expected = images::texture_spec_view(&words, false, uses, storage).map(|s| (s.dim, s.format, s.samples));
        images::observe_texture_fields(words.map(Some), Some(uses), storage, watch);
        assert_eq!(images::texture_spec_view(&words, false, uses, storage).map(|s| (s.dim, s.format, s.samples)), expected);
    }
    for ty in [7, 9, 11] {
        for layers in [1, 6, 7] {
            let mut w = texture_words(ty, 56, 16, 16);
            w[4] = layers - 1;
            for word3_known in [false, true] {
                let mut partial = w.map(Some);
                if !word3_known { partial[3] = None; }
                images::observe_texture_fields(partial, Some(good_use), false, watch);
            }
        }
    }
    let mut pitch = offered.map(Some);
    pitch[4] = None;
    images::observe_texture_fields(pitch, Some(good_use), false, watch);
    let mut samples = good_samples.map(Some);
    samples[5] = None;
    images::observe_texture_fields(samples, Some(good_use), false, watch);
}

fn sampler_checks(watch: impl Watch) {
    for offer in [false, true] {
        let caps = SamplerCaps {
            mirror_once: offer, anisotropy: offer, non_seamless: offer,
            max_lod_bias: if offer { 16.0 } else { 0.0 },
            max_anisotropy: if offer { 16.0 } else { 1.0 },
        };
        let uses = SampleUses { perf_mod: Some(2), degamma_view: offer, ..Default::default() };
        // Table 46, DISABLE_CUBE_WRAP. The strict sampler accepts the flag
        // only with the Vulkan non-seamless cube-map feature.
        let disable_cube_wrap = [1 << 28, 0, 0, 0];
        assert_eq!(sampler::decode_for(disable_cube_wrap, false, caps, uses).is_ok(), offer);
        sampler::observe_native_fields_with_caps(disable_cube_wrap.map(Some), Some(uses), Some(caps), watch);
        sampler::observe_native_fields_with_caps([None; 4], Some(uses), Some(caps), watch);
        sampler::observe_native_fields_with_caps([None; 4], Some(SampleUses::default()), Some(caps), watch);
        for (raw, uses) in [
            ([0, 4095 << 12, (2 << 22) | (1 << 26) | (1 << 14), 0], uses),
            ([0, 0, 1 << 14, 0], SampleUses::default()),
            ([2 << 9, 0, (2 << 22) | (1 << 26), 0], uses),
            ([2 << 9, 0, 1 << 26, 0], uses),
            ([3 | (4 << 3) | (5 << 6) | (7 << 9), 4095, (1 << 28) | (2 << 26), 3 << 30], uses),
            ([0, 0, 3 << 26, 0], uses),
            ([0, 0, (1 << 26) | 8191, 0], uses),
        ] {
            let expected = sampler::decode_for(raw, false, caps, uses);
            sampler::observe_native_fields_with_caps(raw.map(Some), Some(uses), Some(caps), watch);
            assert_eq!(sampler::decode_for(raw, false, caps, uses), expected);
        }
    }
}

fn table_checks(watch: impl Watch) {
    for nonuniform_sampled in [false, true] {
        for update_after_bind_sampled in [false, true] {
            let offer = bindless::TableFacts { nonuniform_sampled, update_after_bind_sampled, max_sampled: 16, max_samplers: 8 };
            for (images, samplers) in [(16, 8), (17, 8), (16, 9), (u64::MAX, u64::MAX)] {
                let expected = bindless::table_gate_of(&offer, images, samplers);
                assert_eq!(bindless::record_table_gate(images, samplers, Some(offer), watch), Some(expected));
            }
        }
    }
    let placed = BufRef { buffer: vk::Buffer::null(), offset: 16, len: 16 };
    for storage in [false, true] {
        for binding in [None, Some(0), Some(tr::bindless_sampled_binding(tr::BINDLESS_DIM_TEXEL, NumClass::Float)),
            Some(tr::bindless_storage_binding(tr::BINDLESS_DIM_TEXEL, NumClass::Float))] {
            for (range, back) in [(0, 0), (16, 0), (17, 0), (20, 4), (20, 17)] {
                bindless::observe_texel_registration(binding, storage, range, back, Some(placed), watch);
            }
        }
    }
}

struct StageMemory {
    memory: Memory,
    device_word: Option<u64>,
}

impl Arena for StageMemory {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.memory.locate(r) }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.memory.read(r, out) }
    fn save_hole(&self, r: GuestRange) -> Option<&str> { self.memory.save_hole(r) }
    fn gpu_written(&self, r: GuestRange) -> bool {
        self.device_word.is_some_and(|addr| r.base <= addr && addr < r.base + r.len)
    }
}

struct Registry(u64, usize);

impl ProgramRegistry for Registry {
    fn epoch(&self) -> u64 { 0 }
    fn lookup(&self, addr: u64) -> Lookup {
        if addr == self.0 { Lookup::Registered { number: 1, size: self.1 } } else { Lookup::Absent }
    }
}

impl StageObjects for Registry {
    fn object(&self, _: u64) -> StageObject { StageObject::Absent }
    fn inspect(&self, addr: u64) -> Option<(StageObject, Lookup)> {
        (addr == self.0).then(|| (self.object(addr), self.lookup(addr)))
    }
    fn record(&self, _: u64, _: u32) -> Result<Vec<u8>, &'static str> { Err("fixture_has_no_shader_header") }
}

fn stage_checks(watch: &Capture<'_>) {
    const PROGRAM: u64 = 0x8000;
    const DESCRIPTOR: u64 = 0xa000;
    const SCALAR: u64 = 0xb000;
    const END: u32 = 0xbf81_0000;
    // RDNA2 ISA SMEM and MIMG encoding. The fixed load reads the T# into
    // s[8:15]. DIM=2D reads that descriptor, word 1 SRsrc encodes 8/4.
    let load = [0xf40c_0200, u32::from(rdna::OP_NULL) << 25, 0xbf8c_c07f, 0xf000_0f08, 2 << 16, END];
    let world = |size| {
        let registry = Arc::new(Registry(PROGRAM, size));
        NativeStages::<images::NoDiag>::with_objects(false, DeviceFacts::default(), registry.clone(), registry)
    };
    let replay = Unrun { run_all: true, ..Default::default() };
    let stages = world(std::mem::size_of_val(&load));
    let absent = Memory::new();
    let regs = stagedecode::descriptor_witness_regs(PROGRAM, &[DESCRIPTOR as u32, 0]);
    stages.observe_binding_ranges(&regs, &StageMem {
        arena: &absent, images: &NoImages, sub: None, shaders: None,
    }, None, watch);
    for (ty, hole, device) in [
        (9, false, false), (10, false, false), (9, true, false), (7, true, false), (9, false, true),
    ] {
        let mut arena = StageMemory { memory: Memory::new(), device_word: device.then_some(DESCRIPTOR + 12) };
        arena.memory.put(PROGRAM, &load);
        arena.memory.put(DESCRIPTOR, &texture_words(ty, 56, 16, 16));
        if hole { arena.memory.holes.insert(DESCRIPTOR + 12, "fixture_saved_writer_proof_missing"); }
        let regs = stagedecode::descriptor_witness_regs(PROGRAM, &[DESCRIPTOR as u32, 0]);
        let mem = StageMem { arena: &arena, images: &NoImages, sub: Some(5), shaders: None };
        stages.observe_binding_ranges(&regs, &mem, Some(BookRef::Plain(&replay)), watch);
        let regs = stagedecode::descriptor_witness_regs(PROGRAM, &[]);
        stages.observe_binding_ranges(&regs, &mem, Some(BookRef::Plain(&replay)), watch);
    }

    let plan = Plan { loads: vec![ScalarLoad { ptr: Ptr::User(0), offset: 0, dwords: 2 }], ..Default::default() };
    for (resident, hole, dev, user) in [
        (true, false, false, [SCALAR as u32, 0]), (true, false, true, [SCALAR as u32, 0]),
        (true, true, true, [SCALAR as u32, 0]), (false, true, true, [SCALAR as u32, 0]),
        (true, false, false, [0, 1 << 16]),
    ] {
        let mut arena = StageMemory { memory: Memory::new(), device_word: dev.then_some(SCALAR) };
        arena.memory.resident = resident;
        arena.memory.put(SCALAR, &[0x0800_0000, 0x5152_5354]);
        if hole { arena.memory.holes.insert(SCALAR, "fixture_scalar_source_hole"); }
        let reg = GuestReader::<true, _> {
            arena: &arena, stale: &Default::default(), unrun: None, blanket: false,
            log: None, sub: Some(5), lax: None, watch,
        };
        let _ = NativeStages::<images::NoDiag>::sgpr_block(&reg, &plan, &user, PROGRAM, Some(("pixel", &mut Default::default())));
    }
}

fn srgb_checks(watch: impl Watch) {
    use vk::Format as F;
    for (format, volume, lists, report) in [
        (F::R8G8B8A8_UNORM, false, true, Some((16, 6, 3))),
        (F::R8G8B8A8_UNORM, false, true, None),
        (F::R8G8B8A8_UNORM, false, true, Some((15, 6, 3))),
        (F::R8G8B8A8_UNORM, false, true, Some((16, 5, 3))),
        (F::R8G8B8A8_UNORM, false, true, Some((16, 6, 2))),
        (F::R8G8B8A8_UNORM, false, false, Some((16, 6, 3))),
        (F::R8G8B8A8_UNORM, true, true, Some((16, 6, 3))),
        (F::R8G8B8A8_UINT, false, true, Some((16, 6, 3))),
        (F::R8G8B8A8_SRGB, false, false, None),
    ] {
        srgbpair::observe_pair_with(format, volume, lists, (16, 16, 6, 3), |twin| {
            assert_eq!(twin, F::R8G8B8A8_SRGB);
            Ok(report)
        }, watch);
    }
}

fn fenced_checks(scope: &mut Scope) {
    use crate::hle::libs::agc_cmd::op::DRAW_INDEX_2;
    let at = super::At { queue: AT.queue + 1, ..AT };
    scope.packet(at, DRAW_INDEX_2, 0, 8, false);
    let mut bytes = vec![0u8; ring::HEADER_BYTES + 3 * ring::ENTRY_BYTES];
    bytes[0..4].copy_from_slice(&3u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    let entries = [
        (ring::CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, 17u64, 0u64, at.queue),
        (ring::CODE_IMAGE_TABLE_ENTRY_MASK, 0, 1 << 7, at.queue),
        (ring::CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, 32, 0, at.queue + 1),
    ];
    for (i, (code, addr, extra, queue)) in entries.into_iter().enumerate() {
        let at_byte = ring::HEADER_BYTES + i * ring::ENTRY_BYTES;
        let b = &mut bytes[at_byte..][..ring::ENTRY_BYTES];
        b[0..4].copy_from_slice(&(at.seq as u32).to_le_bytes());
        b[4..8].copy_from_slice(&code.to_le_bytes());
        b[8..16].copy_from_slice(&addr.to_le_bytes());
        b[16..20].copy_from_slice(&queue.to_le_bytes());
        b[20..24].copy_from_slice(&ring::KIND_HOLE.to_le_bytes());
        b[24..32].copy_from_slice(&extra.to_le_bytes());
    }
    ring::observe_table_ring_bytes(&bytes, |queue, seq, refusal| scope.table_refusal(queue, seq, refusal));
    scope.fence();
}

pub(super) fn coverage() -> BTreeMap<&'static str, Witness> {
    let mut scope = Scope::default();
    {
        let capture = Capture::new(AT, &mut scope, 11);
        buffer_checks(&capture);
        image_checks(&capture);
        sampler_checks(&capture);
        table_checks(&capture);
        stage_checks(&capture);
        srgb_checks(&capture);
        // An observation alone cannot make the audit pass. This deliberately
        // scripted record has no producer marker and is dropped below.
        capture.exact(super::R::TableNullSelected, true, None);
        capture.predicate("rdna::translate::mem::table_entry")
            .exact(super::R::TableNullSelected, true, None);
    }
    fenced_checks(&mut scope);
    let mut registered = BTreeMap::<_, Witness>::new();
    for check in scope.checks.values().flatten().filter(|check| {
        check.native_predicate.is_some_and(|predicate| {
            let file = predicate.source.file().rsplit(['/', '\\']).next().unwrap_or("");
            matches!(file, "what_if.rs" | "fmtbuf.rs" | "bindless.rs" | "stagedecode.rs"
                | "rres_sampler.rs" | "tsharp.rs" | "viewcheck.rs" | "srgbpair.rs")
        })
    }) {
        registered.entry(check.rule.metadata().0).or_default()
            .mark(check.outcome, check.assumption.is_some());
    }
    registered
}

#[test]
fn descriptor_catalogue_rejects_scripted_passes_and_inventory_gaps() {
    let coverage = coverage();
    assert!(!coverage["table.select.null_selected"].pass);
    assert_eq!(CATALOGUE.lines().skip(1).filter(|line| owns(line.split('\t').next().unwrap())).count(), 47);
    let bad = "owner\tid\tprerequisite\tmode\tsource\nfmtbuf.rs::producer\tmissing\tp\tV\tISA";
    assert_eq!(missing(bad, &coverage).len(), 1);
}

#[test]
fn joint_descriptor_partitions_match_native_decoders() {
    use super::super::super::{DescriptorDomain, template_for};
    // The high width word proves width is one of 513 through 516. A
    // 515-texel pitch passes only for width 516, where the next layout
    // predicate handles the too-short pitch.
    let mut words = texture_words(9, 56, 515, 4).map(Some);
    words[1] = None;
    words[4] = Some(514);
    let mut scope = Scope::default();
    images::observe_texture_fields(words, None, false, &Capture::new(AT, &mut scope, 11));
    let pitch = scope.checks[&AT].iter().find(|check| check.rule == Rule::Range(super::R::ImagePitch)).unwrap();
    assert_eq!(pitch.outcome, Outcome::DescriptorDomain(DescriptorDomain::LinearPitch {
        divisor: None, widths: (513, 516, 1), pitch: Some(515),
    }));
    assert!(template_for(pitch.outcome, "-").contains("WIDTH:513..=516/step1"));
    for width in 513..=516 {
        let mut words = texture_words(9, 56, width, 4);
        words[4] = 514;
        assert_eq!(images::texture_spec(&words).is_ok(), width == 516);
    }
    // V# Table 35 has two NUM_RECORDS classes and all four OOB_SELECT forms.
    for records in [0, 1, u32::MAX] {
        for select in 0..4 {
            assert_eq!(Vsharp::decode(&[0, 0, records, select << 28]).isa_bytes().is_some(),
                records == 0 || matches!(select, 0 | 3));
        }
    }
    // Table 45 cube legality depends only on the difference. Exercise every
    // possible difference and repeat both endpoint pairs for that class.
    for delta in -8190i32..=8192 {
        let (depth, base) = (1.max(delta), 1.max(delta) - delta);
        let step = (8192 - depth).min(8191 - base);
        for shift in [0, step] {
            let depth = (depth + shift) as u32;
            let base = (base + shift) as u32;
            assert_eq!(images::texture_dim_of(11, depth, base).is_ok(), delta > 0 && delta % 6 == 0);
        }
    }
    for base in 0..16 {
        for last in 0..16 {
            for mip in 0..16 {
                assert_eq!(images::samples_of_tsharp(base, last, mip).is_ok(),
                    base == 0 && (1..=3).contains(&last) && mip == last);
                let levels = if mip == 0 { last + 1 } else { mip + 1 };
                let threshold = 1u32 << (levels - 1);
                for longest in [1, threshold.saturating_sub(1).max(1), threshold, 16384] {
                    for storage in [false, true] {
                        let effective_last = if storage { base } else { last };
                        assert_eq!(images::mip_shape_invalid(base, effective_last, levels, longest),
                            effective_last < base || effective_last >= levels || longest < threshold);
                    }
                }
            }
        }
    }
}

#[test]
fn secondary_sampler_bias_and_lod_order_match_the_native_gate_at_partition_edges() {
    let caps = SamplerCaps {
        mirror_once: true, max_lod_bias: 1.0, anisotropy: true,
        max_anisotropy: 16.0, non_seamless: true,
    };
    // RDNA2 ISA Tables 45/46: sweep every signed secondary bias and paired
    // PERF_MOD. The remaining signed primary range is partitioned by the two
    // offer edges. The nearest values on either side prove the boundary.
    for perf in 0..=7 {
        let uses = SampleUses { perf_mod: Some(perf), ..Default::default() };
        for secondary in -32..=31 {
            let scaled = sampler::lod_bias_sec_scaled(secondary, perf);
            let lo = -256 - scaled;
            let hi = 256 - scaled;
            for primary in [-8192, lo - 1, lo, hi, hi + 1, 8191] {
                let raw = [0, 0, ((primary as u32) & 0x3fff) | (((secondary as u32) & 63) << 14), 0];
                let spec = sampler::decode_for(raw, false, caps, uses);
                assert_eq!(spec.is_ok(), (lo..=hi).contains(&primary), "{primary},{secondary},{perf}");
            }
        }
    }
    // For each MIN_LOD the comparisons divide the MAX_LOD encodings at MIN_LOD.
    // MIP_FILTER=0 bypasses the ordering gate, while 3 is a reserved selector.
    for mip in 0..=3 {
        for min in 0..=4095u32 {
            for max in [0, min.saturating_sub(1), min, (min + 1).min(4095), 4095] {
                let raw = [0, min | (max << 12), mip << 26, 0];
                let spec = sampler::decode_for(raw, false, caps, SampleUses::default());
                assert_eq!(spec.is_ok(), mip == 0 || (mip != 3 && max >= min));
            }
        }
    }
}
