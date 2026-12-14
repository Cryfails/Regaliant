//! Read-only proof of the native bindless dual-dimension compute specialization.

use super::super::{self as store, wholetool};
use super::{
    Aligned, ComputeProgram, Device, binary_of, create, create_spirv, destroy, runtime_vk, vk,
};
use crate::gpu::spirv_code::{apply_module_nonce, fresh_module_nonce};
use rdna::translate::{self as tr, ImageDim, NumClass, ResSpec, Spec};
use rspirv::{
    dr::Operand,
    spirv::{Dim, ImageOperands, Op},
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::Instant,
};

struct Fixture {
    key: u64,
    record_seal: u64,
    capture_seal: u64,
    code_hash: u64,
    shape: Option<u64>,
    images: &'static [usize],
}

const FIXTURES: [Fixture; 3] = [
    Fixture {
        key: 0xb0b3fecc45003766,
        record_seal: 0xa659635892513c4b,
        capture_seal: 0x9c34c8b61d959f17,
        code_hash: 0xc01e26d9a5ed225b,
        shape: Some(0x553bd8854b285a0a),
        images: &[5, 7],
    },
    Fixture {
        key: 0xbcfb12a60b9ce9a3,
        record_seal: 0x665128765160fbd3,
        capture_seal: 0xae45d9a9b7acc480,
        code_hash: 0xe268d175bf164d0c,
        shape: Some(0x11bc5c5551ea8907),
        images: &[6, 8],
    },
    Fixture {
        key: 0xfdb19ce585279c0c,
        record_seal: 0x46d9944a689121f8,
        capture_seal: 0xde55ac8c86ef794b,
        code_hash: 0xf7555c834c16d437,
        shape: None,
        images: &[],
    },
];

fn read_fixture(entries: &Path, f: &Fixture) -> (store::compute::ComputeCapture, Spec) {
    let key = format!("{:016x}", f.key);
    let path = entries.join(&key).join(format!("{key}.a7cp"));
    let bytes = ComputeProgram::read_bytes(&path).expect("original pm10n record");
    let mut input = store::Bytes::checked(&bytes, b"DSA7CP02").expect("sealed program");
    assert_eq!(store::checksum(&bytes[..bytes.len() - 8]), f.record_seal);
    // The archive can predate the current translator. Its sealed registration
    // remains the test input and goes through the normal capture decoder.
    assert_eq!(input.bytes(128).unwrap(), b"254667cdd4ff4771");
    assert_eq!(input.u64().unwrap(), f.key);
    input.boolean().unwrap(); // push
    assert!(!input.boolean().unwrap()); // sgpr_pc
    assert!(!input.boolean().unwrap()); // from_registers
    input.u32().unwrap(); // layout flags
    let modifier = input.u32().unwrap();
    let bindings = input.len(store::MAX_BINDINGS).unwrap();
    input.take(bindings * 16 + 4).unwrap(); // bindings and watchdog

    let registration = input.0;
    input.bytes(store::MAX_HEADER_BYTES).unwrap();
    let words = input.len(store::MAX_CODE_WORDS).unwrap();
    input.take(words * 4).unwrap();
    assert_eq!(input.u64().unwrap(), f.code_hash);
    let mut capture_bytes = b"DSA7CC02".to_vec();
    capture_bytes.extend_from_slice(&registration[..registration.len() - input.0.len()]);
    store::put_u32(&mut capture_bytes, modifier);
    capture_bytes.push(0); // original shader object, not reconstructed registers
    assert_eq!(store::checksum(&capture_bytes), f.capture_seal);
    store::seal(&mut capture_bytes);
    let capture = store::compute::ComputeCapture::decode(&capture_bytes).unwrap();
    assert_eq!(capture.encode(), capture_bytes);

    let words = input.bytes(store::MAX_SPEC_BYTES).unwrap();
    let text = std::str::from_utf8(words).unwrap();
    let spec = Spec::from_words(text).expect("archived spec grammar");
    assert_eq!(spec.to_words(), text);
    assert!(spec.bindless);
    (capture, spec)
}

fn image(dim: ImageDim) -> ResSpec {
    ResSpec::Image {
        dim,
        class: NumClass::Float,
        depth: false,
    }
}

fn check_slots(lowered: &store::compute::Lowered, images: &[usize], dual: bool) {
    let spec = lowered.program.cs.key_spec().unwrap();
    assert!(spec.bindless);
    store::recipe::validate(
        &lowered.recipe,
        &spec,
        &lowered.program.cs,
        &lowered.program.recipe_bindings(),
    )
    .expect("valid native compute recipe");
    let (_, slots) = store::recipe::dispatch_slots(&lowered.recipe).expect("compute slots");
    let resources = store::recipe::resource_rows(&lowered.recipe);
    let sampled_binding =
        |dim| tr::bindless_sampled_binding(tr::bindless_dim(dim), NumClass::Float);
    for &index in images {
        let res = index as u32;
        assert_eq!(
            resources[index],
            (res, store::recipe::RowKind::Image, false)
        );
        let bindings: Vec<_> = slots.iter().copied().filter(|slot| slot.1 == res).collect();
        let mut expected = vec![(sampled_binding(ImageDim::D3), res, None, false, false)];
        if dual {
            expected.push((
                sampled_binding(ImageDim::D2),
                res,
                Some("image_alt"),
                false,
                false,
            ));
        }
        assert_eq!(bindings, expected, "image resource {res}");
    }
    assert_eq!(
        slots
            .iter()
            .filter(|slot| slot.2 == Some("image_alt"))
            .count(),
        if dual { images.len() } else { 0 },
    );
}

fn sample_counts(words: &[u32]) -> [usize; 2] {
    let module = rspirv::dr::load_words(words).expect("parse native compute SPIR-V");
    let defs: BTreeMap<_, _> = module
        .all_inst_iter()
        .filter_map(|inst| inst.result_id.map(|id| (id, inst)))
        .collect();
    let mut count = [0, 0];
    for sample in module
        .all_inst_iter()
        .filter(|i| i.class.opcode == Op::ImageSampleExplicitLod)
    {
        let [sampled, coords, Operand::ImageOperands(mask), lod] = sample.operands.as_slice()
        else {
            panic!("sample_lz must use an explicit LOD");
        };
        assert_eq!(*mask, ImageOperands::LOD);
        let constant = defs[&lod.unwrap_id_ref()];
        assert_eq!(constant.class.opcode, Op::Constant);
        assert_eq!(constant.operands, [Operand::LiteralBit32(0)]);
        let sampled = defs[&sampled.unwrap_id_ref()];
        assert_eq!(sampled.class.opcode, Op::SampledImage);
        let sampled_ty = defs[&sampled.result_type.unwrap()];
        assert_eq!(sampled_ty.class.opcode, Op::TypeSampledImage);
        let image_ty = defs[&sampled_ty.operands[0].unwrap_id_ref()];
        assert_eq!(image_ty.class.opcode, Op::TypeImage);
        let components = match image_ty.operands[1] {
            Operand::Dim(Dim::Dim2D) => 2,
            Operand::Dim(Dim::Dim3D) => 3,
            ref other => panic!("unexpected image sample type {other:?}"),
        };
        let coord_ty = defs[&defs[&coords.unwrap_id_ref()].result_type.unwrap()];
        assert_eq!(coord_ty.class.opcode, Op::TypeVector);
        assert_eq!(coord_ty.operands[1], Operand::LiteralBit32(components));
        count[(components - 2) as usize] += 1;
    }
    count
}

fn measure(
    ctx: &runtime_vk::Ctx,
    device: &Device,
    f: &Fixture,
    arm: &str,
    lowered: &store::compute::Lowered,
    seen_nonces: &mut BTreeSet<u32>,
) {
    let words = &lowered.spirv;
    let program = &lowered.program;
    let nonce = (0..64)
        .map(|_| fresh_module_nonce())
        .find(|&nonce| nonce != words[2] && seen_nonces.insert(nonce))
        .expect("unique generator word");
    let module = apply_module_nonce(Cow::Borrowed(words), Some(nonce));
    assert_eq!(module[2], nonce);
    assert_eq!(&module[..2], &words[..2]);
    assert_eq!(&module[3..], &words[3..]);

    let start = Instant::now();
    let shader = create_spirv(ctx, device, program, &module)
        .unwrap_or_else(|e| panic!("{:016x} {arm} native shader creation: {e}", f.key));
    let driver_us = start.elapsed().as_micros();
    let bindless = shader.bindless;
    let binary = binary_of(ctx, device, shader.shader);
    destroy(ctx, device, shader);
    assert!(bindless);
    let binary = binary.expect("retrieve driver binary in memory");
    let aligned = Aligned::from_bytes(&binary);
    let start = Instant::now();
    let loaded = create(
        ctx,
        device,
        program,
        vk::ShaderCodeTypeEXT::BINARY,
        aligned.bytes(),
        None,
    )
    .unwrap_or_else(|e| panic!("{:016x} {arm} driver binary reload: {e}", f.key));
    let reload_us = start.elapsed().as_micros();
    let bindless = loaded.bindless;
    destroy(ctx, device, loaded);
    assert!(bindless);
    println!(
        "DUAL_DEVICE key={:016x} arm={arm} id={:016x} words={} spirv={:016x} generator={nonce:08x} driver_us={driver_us} bytes={} reload_us={reload_us}",
        f.key,
        program.id(),
        words.len(),
        program.cs.spirv_hash,
        binary.len(),
    );
}

#[test]
#[ignore = "requires the read-only pm10n store and native shader-object device"]
fn dual_compute_images_create_and_reload_in_memory() {
    let _guard = crate::mem::test_state::DEVICE.lock();
    assert_eq!(std::env::var("DS_TRCACHE").as_deref(), Ok("0"));
    assert!(crate::gpu::trcache::translator_switch().is_none());
    assert!(std::env::var_os("DS_SPIRV_NONCE").is_none());
    assert!(std::env::var_os("DS_OFFER_WITHHOLD").is_none());
    let root = PathBuf::from(std::env::var_os("DS_DUAL_STORE").expect("pm10n whole root"));
    let shapes = PathBuf::from(std::env::var_os("DS_DUAL_SHAPES").expect("pm10q shape root"));
    let keys = store::shared::KeyList::read(&root, "whole").unwrap();
    assert_eq!(keys.compute.len(), 10_691);
    assert_eq!(keys.graphics.len(), 14_026);
    for f in &FIXTURES {
        assert!(keys.compute.contains(&f.key));
    }

    crate::gpu::native_pass::direct::device::enable_tool();
    runtime_vk::init().unwrap();
    let ctx = runtime_vk::ctx();
    let device = ctx.direct.as_ref().expect("native shader-object device");
    let reported = store::vulkan::Identity::query(ctx).unwrap().folder_name();
    let entries = root
        .join(&reported)
        .join("DSA7B005-254667cdd4ff4771")
        .join("entries");
    assert!(
        entries.is_dir(),
        "pm10n store belongs to a different device"
    );
    println!(
        "DUAL_DEVICE_START device={reported} translator={}",
        rdna::SOURCE_HASH
    );

    let mut ids = BTreeSet::new();
    let mut nonces = BTreeSet::new();
    for (i, f) in FIXTURES.iter().enumerate() {
        let (capture, original) = read_fixture(&entries, f);
        let wave64 = wholetool::compute_wave64(&capture);
        assert_eq!(wave64, original.wave64);
        let facts_start = Instant::now();
        let facts = wholetool::dual_compute_facts(&capture).expect("dual dimension facts");
        let facts_us = facts_start.elapsed().as_micros();
        let mut expected = original.clone();
        for &res in f.images {
            assert_eq!(expected.resources[res], image(ImageDim::D3));
            expected.resources[res] = image(ImageDim::D3OrD2);
        }
        assert_eq!(facts, expected.resources);
        if let Some(id) = f.shape {
            let path = shapes.join("compute").join(format!("{id:016x}.a7cd"));
            let shape =
                store::compute::ComputeShape::read(&path).expect("sealed pm10q dispatch shape");
            assert_eq!(shape.id(), id);
            assert_eq!(
                shape.capture, capture,
                "dispatch registration differs from pm10n"
            );
            assert_eq!(
                (shape.wave64, shape.addresses),
                (wave64, original.addresses)
            );
            let mut actual = original.resources.clone();
            for &res in f.images {
                actual[res] = image(ImageDim::D2);
            }
            assert_eq!(shape.resources, actual, "recorded dispatch resource specs");
            println!(
                "DUAL_SHAPE key={:016x} dispatch={id:016x} float_2d={}",
                f.key,
                f.images.len()
            );
        }
        let lower = |spec: &Spec| {
            let start = Instant::now();
            let out = store::compute::lower_with(
                &capture,
                wave64,
                Some(&spec.resources),
                true,
                spec.addresses,
                true,
            )
            .unwrap_or_else(|e| panic!("{:016x} strict native lowering: {e}", f.key));
            let elapsed = start.elapsed().as_micros();
            assert_eq!(&out.program.cs.key_spec().unwrap(), spec);
            assert_eq!(out.program.cs.code_hash, f.code_hash);
            assert_eq!(out.program.cs.spirv_hash, store::words_hash(&out.spirv));
            (out, elapsed)
        };
        let (baseline, baseline_us) = lower(&original);
        let (candidate, candidate_us) = lower(&expected);
        assert_eq!(baseline.program.id(), f.key);
        let control = f.images.is_empty();
        let new_id = candidate.program.id();
        if control {
            assert_eq!(candidate.program, baseline.program);
            assert_eq!(candidate.recipe, baseline.recipe);
            assert!(candidate.spirv == baseline.spirv, "control SPIR-V changed");
        } else {
            assert!(!keys.compute.contains(&new_id) && !keys.graphics.contains(&new_id));
            assert!(ids.insert(new_id), "duplicate mixed-dimension program ID");
        }
        check_slots(&baseline, f.images, false);
        check_slots(&candidate, f.images, true);
        assert_eq!(sample_counts(&baseline.spirv), [0, f.images.len()]);
        assert_eq!(
            sample_counts(&candidate.spirv),
            [f.images.len(), f.images.len()]
        );
        println!(
            "DUAL_LOWER key={:016x} candidate={new_id:016x} control={control} samples_per_dim={} facts_us={facts_us} baseline_us={baseline_us} candidate_us={candidate_us}",
            f.key,
            f.images.len(),
        );

        let mut arms = [("baseline", &baseline), ("candidate", &candidate)];
        if i == 1 {
            arms.swap(0, 1);
        }
        for (arm, lowered) in arms {
            measure(ctx, device, f, arm, lowered, &mut nonces);
        }
    }
}
