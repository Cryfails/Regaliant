//! Descriptor fixtures for the normal what-if catalogue gate.

use super::super::descriptor_decisions::{self, Branch, Decision};
use super::{AT, CATALOGUE, Capture, Memory, Outcome, Rule, Scope, Watch, DescriptorWitness, missing_descriptor};
use crate::gpu::{
    desc::Vsharp,
    native_frame::{
        bindless, compute::{GuestRange, Lookup, ProgramRegistry},
        draw::{StageMem, Stages}, fmtbuf, guest::GuestReader,
        images::{self, srgbpair, vkformat}, issue::seam::{Arena, BufRef, ImageUses, Unrun, BookRef, fakes::NoImages},
        stagedecode::{self, DeviceFacts, NativeStages, StageObject, StageObjects},
    },
    native_pass::rres_sampler::{self as sampler, SampleUses, SamplerCaps},
};
use ash::vk;
use rdna::analysis::{Plan, Ptr, ScalarLoad};
use rdna::translate::{self as tr, NumClass, fmtplan::TexelAccess};
use std::{collections::BTreeMap, sync::Arc};

pub(super) const OWNERS: [&str; 9] = [
    "images/tsharp.rs", "../native_pass/rres_sampler.rs", "stagedecode.rs", "stagedecode/stage_prepare.rs", "fmtbuf.rs",
    "bindless.rs", "issue/allwhy/what_if.rs", "../desc.rs", "images/srgbpair.rs",
];

pub(super) fn owns(owner: &str) -> bool {
    owner.split_once("::").is_some_and(|(file, _)| OWNERS.contains(&file))
}

fn buffer_checks(watch: impl Watch) {
    // Table 37: every TYPE, each unlisted bit, and the zero bit mask.
    let reserved = crate::gpu::desc::V_UNMAPPED_WORD3;
    for ty in 0..4 {
        for bits in [0, 1 << 19, 1 << 20, 1 << 25, reserved] {
            let word = ty << 30 | bits;
            let v = Vsharp::decode(&[0, 0, 0, word]);
            assert_eq!(fmtbuf::v_sharp_fields(&v).is_ok(), ty == 0 && bits == 0);
            descriptor_decisions::outside(|| fmtbuf::observe_vsharp_fields(Some(word), watch));
        }
    }
    descriptor_decisions::outside(|| fmtbuf::observe_vsharp_fields(None, watch));
    for format in 0..128 {
        let _ = fmtbuf::map_used(format, fmtbuf::IDENTITY, 4);
    }
    for records in [0, 41, u32::MAX] {
        for select in 0..4 {
            let v = Vsharp::decode(&[0, 0, records, select << 28]);
            assert_eq!(v.isa_bytes().is_some(), records == 0 || matches!(select, 0 | 3));
        }
    }
    for (format, select) in [(None, None), (Some(60), Some(0)), (Some(127), Some(1))] {
        descriptor_decisions::outside(|| {
            fmtbuf::observe_vsharp_format(format.map(|f| f << 12), watch);
            fmtbuf::observe_vsharp_oob((select.is_some()).then_some(41), select.map(|s| s << 28), watch);
        });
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
    let observe = |words, uses, storage| descriptor_decisions::outside(||
        images::observe_texture_fields(words, uses, storage, watch));
    for format in 0..512 {
        let _ = vkformat::preferred(format);
    }
    for ty in 0..16 {
        let _ = images::texture_spec(&texture_words(ty, 56, 16, 16));
    }
    use vk::FormatFeatureFlags as F;
    let optional_format = vk::Format::A1B5G5R5_UNORM_PACK16_KHR;
    let full = F::SAMPLED_IMAGE | F::TRANSFER_SRC | F::TRANSFER_DST | F::SAMPLED_IMAGE_FILTER_LINEAR;
    for features in [F::empty(), full] {
        vkformat::made_up_device(Some((true, [(optional_format, features)].into())));
        let _ = images::texture_spec(&texture_words(9, 134, 64, 16));
        observe(texture_words(9, 134, 64, 16).map(Some), Some(ImageUses::default()), false);
        observe([None; 8], Some(ImageUses::default()), false);
        observe([None; 8], Some(ImageUses { array_form: true, plain_form: true, ..Default::default() }), true);
    }
    vkformat::made_up_device(None);

    let offered = texture_words(9, 56, 64, 16);
    // Table 45 has a nine-bit T# format. Table 47 gives no encoding
    // for 511, so the native format lookup has no candidate to offer.
    let reserved_format = texture_words(9, 511, 64, 16);
    assert!(images::texture_spec(&reserved_format).is_err());
    observe(reserved_format.map(Some), Some(ImageUses::default()), false);
    let mut no_base = offered;
    no_base[0] = 0;
    let mut bad_bits = offered;
    // (w6 bit 12 is listed by no source: with COMPRESSION_EN clear the DCC fields of w6 bits 31:15 and w7 are not refused, covdesc R8.)
    bad_bits[6] = 1 << 12;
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
    // A storage use of a multisampled T# whose format has no multisampled storage form (74 is a 12-byte texel).
    let mut no_storage_form = texture_words(14, 74, 16, 16);
    no_storage_form[3] |= 2 << 16;
    no_storage_form[5] = 2 << 4;
    let good_use = ImageUses { plain_form: true, ..Default::default() };
    let bad_use = ImageUses { array_form: true, ..good_use };
    for (words, uses, storage) in [
        (offered, good_use, false), (offered, ImageUses { plain_form: true, array_form: true, ..good_use }, false), (no_base, good_use, false), (bad_bits, good_use, false),
        (bad_pitch, good_use, false), (bad_component, good_use, false), (bad_mips, good_use, false),
        (good_samples, good_use, false), (bad_samples, good_use, false), (good_samples, good_use, true), (no_storage_form, good_use, true),
        (good_volume, good_use, false), (bad_volume_mode, good_use, false), (bad_volume_format, good_use, false),
        (offered, bad_use, false),
    ] {
        let expected = images::texture_spec_view(&words, false, uses, storage).map(|s| (s.dim, s.format, s.samples));
        observe(words.map(Some), Some(uses), storage);
        assert_eq!(images::texture_spec_view(&words, false, uses, storage).map(|s| (s.dim, s.format, s.samples)), expected);
    }
    for ty in [7, 9, 11] {
        for layers in [1, 6, 7] {
            let mut w = texture_words(ty, 56, 16, 16);
            w[4] = layers - 1;
            for word3_known in [false, true] {
                let mut partial = w.map(Some);
                if !word3_known { partial[3] = None; }
                observe(partial, Some(good_use), false);
            }
        }
    }
    let mut pitch = offered.map(Some);
    pitch[4] = None;
    observe(pitch, Some(good_use), false);
    let mut samples = good_samples.map(Some);
    samples[5] = None;
    observe(samples, Some(good_use), false);
}

fn sampler_checks(watch: impl Watch) {
    sampler::witness_unmapped_flags();
    let observe = |words, uses, caps| descriptor_decisions::outside(||
        sampler::observe_native_fields_with_caps(words, Some(uses), Some(caps), watch));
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
        observe(disable_cube_wrap.map(Some), uses, caps);
        observe([None; 4], uses, caps);
        observe([None; 4], SampleUses::default(), caps);
        for (raw, uses) in [
            ([0, 4095 << 12, (2 << 22) | (1 << 26) | (1 << 14), 0], uses),
            ([0, 0, 1 << 14, 0], SampleUses::default()),
            ([0, 4095, 1 << 26, 0], SampleUses::default()),
            ([2 << 9, 0, 2 << 22, 0], SampleUses::default()),
            ([2 << 9, 0, (2 << 22) | (1 << 26), 0], uses),
            ([2 << 9, 0, 1 << 26, 0], uses),
            ([3 | (4 << 3) | (5 << 6) | (7 << 9), 4095, (1 << 28) | (2 << 26), 3 << 30], uses),
            ([0, 0, 0, 3 << 30], uses),
            ([7, 0, 0, 0], uses),
            ([7 << 9, 0, 0, 0], uses),
            ([0, 0, 3 << 26, 0], uses),
            ([0, 0, (1 << 26) | 8191, 0], uses),
        ] {
            let expected = sampler::decode_for(raw, false, caps, uses);
            observe(raw.map(Some), uses, caps);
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
    let mut stages = world(std::mem::size_of_val(&load));
    let absent = Memory::new();
    let regs = stagedecode::descriptor_witness_regs(PROGRAM, &[DESCRIPTOR as u32, 0]);
    stages.observe_binding_ranges(&regs, &StageMem {
        arena: &absent, images: &NoImages, sub: None, shaders: None,
    }, None, watch);
    let _ = stages.prepare_pixel_with_range_decisions(&regs, &StageMem {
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
        let _ = stages.prepare_pixel_with_range_decisions(&regs, &mem, Some(BookRef::Plain(&replay)), watch);
        let regs = stagedecode::descriptor_witness_regs(PROGRAM, &[]);
        stages.observe_binding_ranges(&regs, &mem, Some(BookRef::Plain(&replay)), watch);
        let _ = stages.prepare_pixel_with_range_decisions(&regs, &mem, Some(BookRef::Plain(&replay)), watch);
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

const SRGB_PAIRS: [(vk::Format, vk::Format); 10] = {
    use vk::Format as F;
    [
        (F::R8_UNORM, F::R8_SRGB),
        (F::R8G8_UNORM, F::R8G8_SRGB),
        (F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB),
        (F::B8G8R8A8_UNORM, F::B8G8R8A8_SRGB),
        (F::A8B8G8R8_UNORM_PACK32, F::A8B8G8R8_SRGB_PACK32),
        (F::BC1_RGB_UNORM_BLOCK, F::BC1_RGB_SRGB_BLOCK),
        (F::BC1_RGBA_UNORM_BLOCK, F::BC1_RGBA_SRGB_BLOCK),
        (F::BC2_UNORM_BLOCK, F::BC2_SRGB_BLOCK),
        (F::BC3_UNORM_BLOCK, F::BC3_SRGB_BLOCK),
        (F::BC7_UNORM_BLOCK, F::BC7_SRGB_BLOCK),
    ]
};

fn srgb_checks(watch: impl Watch) -> Vec<(srgbpair::PairBranch, Outcome)> {
    use images::{HeldSrgbImage, name};
    use srgbpair::{HeldView as View, PairBranch as B};
    use vk::Format as F;
    let mut expected = Vec::new();
    let (mut check, stop) = (|branch, result: Result<View, &'static str>, actual| {
        assert_eq!(actual, result, "{branch:?}");
        expected.push((branch, match (branch, result) {
            (B::NoHeldImage | B::NoDeviceOffer, Err(reason)) => Outcome::Unresolved(reason),
            (B::QueryFailed, Err(_)) => Outcome::Unresolved("srgb_pair_format_properties_query_failed"),
            _ => Outcome::Exact(result.is_ok()),
        }));
    }, |_| panic!("this view needs no remake"));

    let no_view = Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT);
    for (linear, srgb) in SRGB_PAIRS {
        // A declared or own-format view is adequate irrespective of the
        // constraints that only apply to a remake.
        for own in [linear, srgb] {
            let branch = if own == srgb { B::OwnFormat } else { B::DeclaredView };
            let pair = (own == linear).then_some(srgb);
            for requested in [linear, srgb] {
                check(branch, Ok(View::Existing(srgb)), srgbpair::held_view_format(requested, Some((own, pair)), stop, watch));
            }
        }

        let plain = HeldSrgbImage {
            format: linear, pair: None, color: true, sparse: false, volume: false,
            samples: 1, cube_ok: false, bound_writer: false, shape: (16, 16, 6, 3),
        };
        let held_formats = Some((linear, None));
        let fitting = Ok(Some((16, 6, 3)));
        let missing_offer = Err("physical_device_image_format_list_offer_unavailable");
        let usage = vk::ImageUsageFlags::SAMPLED;
        for (held, lists, report, branch, verdict, queries) in [
            (plain, Some(true), fitting, B::Remake, Ok(View::Remake { format: srgb, usage }), true),
            (HeldSrgbImage { cube_ok: true, ..plain }, Some(true), fitting, B::Remake, Ok(View::Remake { format: srgb, usage }), true),
            (plain, Some(true), Ok(None), B::UnsupportedFormat, no_view, true),
            (plain, Some(true), Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY), B::QueryFailed, no_view, true),
            (plain, Some(true), Ok(Some((15, 6, 3))), B::ShapeOverLimit, no_view, true),
            (HeldSrgbImage { shape: (15, 16, 6, 3), ..plain }, Some(true), Ok(Some((15, 6, 3))), B::ShapeOverLimit, no_view, true),
            (plain, Some(true), Ok(Some((16, 5, 3))), B::ShapeOverLimit, no_view, true),
            (plain, Some(true), Ok(Some((16, 6, 2))), B::ShapeOverLimit, no_view, true),
            (plain, Some(false), fitting, B::NoFormatList, no_view, false),
            (plain, None, fitting, B::NoDeviceOffer, missing_offer, false),
            (HeldSrgbImage { samples: 2, ..plain }, Some(true), fitting, B::ImageShape, no_view, false),
            (HeldSrgbImage { volume: true, ..plain }, Some(true), fitting, B::ImageShape, no_view, false),
            (HeldSrgbImage { color: false, ..plain }, Some(true), fitting, B::ImageShape, no_view, false),
            (HeldSrgbImage { sparse: true, ..plain }, Some(true), fitting, B::Sparse, no_view, false),
            (HeldSrgbImage { bound_writer: true, ..plain }, Some(true), fitting, B::BoundWriter, Err(name::SURFACE_ALIAS), true),
            (HeldSrgbImage { bound_writer: true, ..plain }, Some(false), fitting, B::NoFormatList, no_view, false),
        ] {
            let mut queried = false;
            let actual = srgbpair::held_view_format(linear, held_formats, |twin| {
                assert_eq!(twin, srgb);
                srgbpair::plan_held_remake(held, || lists, |format, cube| {
                    assert_eq!((format, cube), (linear, held.cube_ok));
                    queried = true;
                    (report, usage)
                })
            }, watch);
            assert_eq!(queried, queries, "{branch:?}");
            check(branch, verdict, actual);
        }

        for (request, held, branch, verdict) in [
            (linear, None, B::NoHeldImage, Err("srgb_pair_image_incarnation_unavailable")),
            (linear, Some((F::D32_SFLOAT, None)), B::MismatchedView, no_view),
            (srgb, held_formats, B::MismatchedView, Err(name::IMAGE_FORMAT_USAGE)),
            (F::R32_UINT, held_formats, B::NoSrgbFormat, Err(name::TEXTURE_DEGAMMA_NO_PAIR)),
        ] {
            check(branch, verdict, srgbpair::held_view_format(request, held, stop, watch));
        }
    }
    expected
}

#[test]
fn missing_held_image_partition_records_native_srgb_branches() {
    use crate::mem::test_state::device_report::set_image_format_list;
    use images::name;
    use srgbpair::PairBranch as B;
    use vk::Format as F;

    let exact = Outcome::Exact;
    let unresolved = Outcome::Unresolved;
    let no_view = Some(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT);
    let no_image = "srgb_pair_image_incarnation_unavailable";
    let no_offer = "physical_device_image_format_list_offer_unavailable";
    let mut source = None;
    let mut check = |requested, lists, cases: &[(B, Outcome, Option<&str>)]| {
        let mut scope = Scope::default();
        srgbpair::observe_unheld_view_domain(requested, lists, &Capture::new(AT, &mut scope, 11));
        let checks = &scope.checks[&AT];
        assert_eq!(checks.len(), cases.len() + 1, "{requested:?}, {lists:?}");
        assert!(checks[0].assumption.is_none());
        let absence = (B::NoHeldImage, unresolved(no_image), Some(no_image));
        for (index, (row, (branch, outcome, reason))) in checks.iter().zip(std::iter::once(&absence).chain(cases)).enumerate() {
            assert_eq!(row.rule, Rule::Range(super::R::ImageSrgbPair));
            let predicate = row.range_native.expect("the shadow must use the held-view predicate");
            assert_eq!(predicate.name, "images::srgbpair::held_view_format");
            assert_eq!(predicate.source, *source.get_or_insert(predicate.source));
            assert_eq!(row.assumption.is_some(), index != 0, "{branch:?}");
            assert_eq!((row.part, row.outcome, row.reason), (*branch as u8, *outcome, *reason));
        }
    };

    for lists in [None, Some(false), Some(true)] {
        let _report = lists.map(set_image_format_list);
        let offered = lists.map(|_| crate::gpu::vk::image_format_list());
        for (linear, srgb) in SRGB_PAIRS {
            let mut own_format = vec![(B::OwnFormat, exact(true), None)];
            if lists == Some(true) { own_format.push((B::DeclaredView, exact(true), None)); }
            let mut linear_cases = own_format.clone();
            linear_cases.extend([
                (B::MismatchedView, exact(false), no_view),
                (B::Sparse, exact(false), no_view),
            ]);
            if matches!(linear, F::R8_UNORM | F::R8G8_UNORM | F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM | F::A8B8G8R8_UNORM_PACK32) {
                linear_cases.push((B::ImageShape, exact(false), no_view));
            }
            match lists {
                None => linear_cases.push((B::NoDeviceOffer, unresolved(no_offer), Some(no_offer))),
                Some(false) => linear_cases.push((B::NoFormatList, exact(false), no_view)),
                Some(true) => linear_cases.extend([
                    (B::UnsupportedFormat, exact(false), no_view),
                    (B::QueryFailed, unresolved("srgb_pair_format_properties_query_failed"), no_view),
                    (B::ShapeOverLimit, exact(false), no_view),
                    (B::BoundWriter, exact(false), Some(name::SURFACE_ALIAS)),
                    (B::Remake, exact(true), None),
                ]),
            }
            check(linear, offered, &linear_cases);
            // A genuinely sRGB image uses its own format with either device
            // report. Plain linear backing cannot remake for an sRGB request.
            own_format.push((B::MismatchedView, exact(false), Some(name::IMAGE_FORMAT_USAGE)));
            check(srgb, offered, &own_format);
        }
        check(F::R32_UINT, offered, &[(B::NoSrgbFormat, exact(false), Some(name::TEXTURE_DEGAMMA_NO_PAIR))]);
    }
}

fn pairs(decisions: &[Decision]) -> BTreeMap<&'static str, usize> {
    let mut by_predicate = BTreeMap::new();
    for decision in decisions {
        let bit = match (decision.branch, decision.passed) {
            (Branch::Accept, true) => 1,
            (Branch::Refuse, false) => 2,
            _ => continue,
        };
        let id = decision.rule.metadata().0;
        *by_predicate.entry((id, decision.predicate)).or_insert(0u8) |= bit;
    }
    let mut paired = BTreeMap::new();
    for ((id, _), mask) in by_predicate {
        if mask == 3 {
            *paired.entry(id).or_insert(0) += 1;
        }
    }
    paired
}

fn report_modes(scope: &Scope) -> BTreeMap<&'static str, DescriptorWitness> {
    let mut registered = BTreeMap::<_, DescriptorWitness>::new();
    for check in scope.checks.values().flatten() {
        registered.entry(check.rule.metadata().0).or_default()
            .mark(check.outcome, check.assumption.is_some());
    }
    // Scope can describe a partition/case, but has no authority over
    // whether the decisive native predicate was actually reached.
    for witness in registered.values_mut() {
        witness.pass = false;
        witness.fail = false;
        witness.residual = None;
    }
    registered
}

pub(super) fn coverage() -> BTreeMap<&'static str, DescriptorWitness> {
    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    // Only the direct producer drivers belong inside this capture. Replay
    // fallbacks exercise their output with the same watch, outside capture.
    let ((), decisions) = descriptor_decisions::capture(|| {
        buffer_checks(&capture);
        image_checks(&capture);
        sampler_checks(&capture);
        table_checks(&capture);
        stage_checks(&capture);
    });
    {
        // Vulkan initialization is shared with the registration fixture.
        let _stream = bindless::one_stream();
        crate::gpu::vk::init().expect("Vulkan device for the fenced table probe");
    }
    let (bounds, null) = super::super::table_probe::witness_table_entry(&capture);
    use super::super::{RangeRule as R, selection::Domain};
    for (slots, expected) in [(&[0][..], 0), (&[1, u32::MAX][..], 1), (&[0, 1][..], 2)] {
        let mut domain = Domain::default();
        for &slot in slots { domain.known(slot); }
        let outcome = domain.outcome();
        let encodings = if expected == 2 { 2 } else { 1 };
        assert_eq!(outcome, Outcome::Finite { encodings, pass_bits: expected });
        capture.record(R::TableNullSelected, 2, outcome, None, Some("table_slot_domain"));
    }
    let expected_srgb = srgb_checks(&capture);
    let mut registered = report_modes(&scope);
    let checks = scope.checks[&AT].iter().filter(|check| check.rule == Rule::Range(R::ImageSrgbPair))
        .filter(|check| check.range_native.is_some_and(|p| p.name == "images::srgbpair::held_view_format"))
        .collect::<Vec<_>>();
    assert_eq!(checks.len(), expected_srgb.len());
    let source = checks[0].range_native.unwrap().source;
    for (check, (branch, outcome)) in checks.into_iter().zip(expected_srgb) {
        assert_eq!(check.range_native.unwrap().source, source);
        assert_eq!((check.part, check.outcome), (branch as u8, outcome));
    }
    let paired = pairs(&decisions);
    for id in paired.into_keys() {
        let witness = registered.entry(id).or_default();
        witness.pass = true;
        witness.fail = true;
    }
    for (rule, paired) in [(R::TableIndexRejected, bounds), (R::TableNullSelected, null)] {
        if paired {
            let witness = registered.entry(rule.metadata().0).or_default();
            witness.pass = true;
            witness.fail = true;
        }
    }
    registered
}

#[test]
fn descriptor_catalogue_rejects_scripted_passes_and_inventory_gaps() {
    use super::super::RangeRule as R;
    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    for pass in [false, true] {
        capture.predicate("rdna::translate::mem::table_entry").exact(R::TableNullSelected, pass, None);
    }
    let report = report_modes(&scope);
    assert!(!report["table.select.null_selected"].pass);
    assert!(!report["table.select.null_selected"].fail);
    let (_, decisions) = descriptor_decisions::capture(|| {
        descriptor_decisions::branch(Rule::Range(R::ImageFormatEncoding), Branch::Accept, true);
        descriptor_decisions::branch(Rule::Range(R::ImageFormatEncoding), Branch::Refuse, false);
        descriptor_decisions::branch(Rule::Range(R::ImageFormatEncoding), Branch::Accept, false);
    });
    assert!(pairs(&decisions).is_empty());
    assert_eq!(CATALOGUE.lines().skip(1).filter(|line| owns(line.split('\t').next().unwrap())).count(), 47);
    let bad = "owner\tid\tprerequisite\tmode\tsource\nfmtbuf.rs::producer\tmissing\tp\tV\tISA";
    assert_eq!(missing_descriptor(bad, &report).len(), 1);
}

#[test]
fn descriptor_format_and_sampler_unmapped_domains_use_native_results() {
    use super::super::RangeRule as R;
    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    // AMD RDNA2 ISA Tables 45/47: FORMAT is nine bits, including the
    // reserved encodings. Compare each entry to the native format map.
    images::observe_texture_fields([None; 8], None, false, &capture);
    let rows = scope.checks[&AT].iter().filter(|row| row.rule == Rule::Range(R::ImageFormatEncoding));
    let mut checked = 0;
    for row in rows {
        let Outcome::Finite { encodings, pass_bits } = row.outcome else { panic!("format block") };
        let start = row.value.unwrap() as u16;
        for i in 0..encodings {
            let format = start + u16::from(i);
            assert_eq!(pass_bits & (1 << i) != 0, vkformat::preferred(format).is_ok(), "T# format {format}");
            checked += 1;
        }
    }
    assert_eq!(checked, 512);
    assert!(vkformat::preferred(56).is_ok());
    assert!(vkformat::preferred(511).is_err());
    sampler::witness_unmapped_flags();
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
                // Every BASE_LEVEL, LAST_LEVEL and MAX_MIP has a view inside the chain the size allows (covdesc2t2 R8b): none is refused.
                for longest in [1u32, 2, 3, 16384] {
                    let chain = 32 - longest.leading_zeros();
                    let (levels, first, end) = images::effective_mips(base, last, mip, longest);
                    assert!((1..=chain).contains(&levels) && first <= end && end < levels, "{base} {last} {mip} {longest}");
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
                // A sum beyond the device limit is the limit with its sign (`sampler_lod_bias_device_max`), never a refusal.
                let sum = primary + scaled;
                assert_eq!(spec.unwrap().lod_bias, sum.clamp(-256, 256), "{primary},{secondary},{perf}");
                assert_eq!(sum.abs() <= 256, (lo..=hi).contains(&primary), "{primary},{secondary},{perf}");
            }
        }
    }
    // For each MIN_LOD the comparisons divide the MAX_LOD encodings at MIN_LOD.
    // MIP_FILTER=0 bypasses the ordering gate; 3 is the point mip filter (PAL SQ_TEX_MIP_FILTER_POINT_ANISO_ADJ, `RULE_MIP_FILTER_3_POINT_ANISO_ADJ`).
    for mip in 0..=3 {
        for min in 0..=4095u32 {
            for max in [0, min.saturating_sub(1), min, (min + 1).min(4095), 4095] {
                let raw = [0, min | (max << 12), mip << 26, 0];
                let spec = sampler::decode_for(raw, false, caps, SampleUses::default());
                // Every mip selector decodes (3 as the point filter); an inverted range with a mip filter folds to the max (`sampler_lod_range_inverted`).
                assert!(spec.is_ok(), "mip {mip} min {min} max {max}");
                if mip == 1 || mip == 2 {
                    let s = spec.unwrap();
                    assert_eq!((s.min_lod, s.max_lod), if max >= min { (min, max) } else { (max, max) });
                }
            }
        }
    }
}
