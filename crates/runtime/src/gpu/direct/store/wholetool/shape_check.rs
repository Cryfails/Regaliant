use super::super::{
    checksum,
    compute::{lower_for_store, ComputeCapture},
    tool,
    vulkan::Identity,
};
use super::{compute_facts, compute_wave64};
use crate::gpu::{trcache, vk};
use std::{fs, path::PathBuf, time::Instant};

#[test]
#[ignore = "requires a private shader input fixture and its original Vulkan device"]
fn lower_one_compute_shape() {
    let _device = crate::mem::test_state::DEVICE.lock();
    let fixture = PathBuf::from(std::env::var_os("DS_SHAPE_FIXTURE").expect("fixture"));
    let output = PathBuf::from(std::env::var_os("DS_SHAPE_OUTPUT").expect("private output"));
    let key = fs::read_to_string(fixture.join("key.txt")).unwrap();
    let key = key.trim();
    assert!(matches!(
        key,
        "3dee05dcb942ac4c" | "02038eb788e29987" | "fdb19ce585279c0c"
    ));
    assert_eq!(std::env::var("DS_TRCACHE").as_deref(), Ok("0"));
    assert!(trcache::translator_switch().is_none());
    assert!(std::env::var_os("DS_SPIRV_NONCE").is_none());
    let fixture = fixture.canonicalize().unwrap();
    let output_parent = output.parent().unwrap().canonicalize().unwrap();
    assert!(!output_parent.starts_with(&fixture));
    fs::create_dir(&output).expect("fresh output directory");

    let capture_bytes = fs::read(fixture.join("input.a7cc")).unwrap();
    let capture = ComputeCapture::decode(&capture_bytes).unwrap();
    let words = fs::read_to_string(fixture.join("spec.words")).unwrap();
    let expected = rdna::translate::Spec::from_words(&words).expect("recorded spec grammar");
    assert!(expected.bindless);
    let wave64 = compute_wave64(&capture);
    assert_eq!(wave64, expected.wave64);

    crate::gpu::native_pass::direct::device::enable_tool();
    vk::init().unwrap();
    let ctx = vk::ctx();
    assert!(ctx.direct.is_some(), "shader object device");
    let device = Identity::query(ctx).unwrap().folder_name();
    let original = fs::read_to_string(fixture.join("device.txt")).unwrap();
    assert_eq!(device, original.trim(), "active device differs from original");

    let began = Instant::now();
    let (resources, _, _) = compute_facts(&capture).unwrap();
    let facts_us = began.elapsed().as_micros();
    assert_eq!(resources, expected.resources, "resource facts differ");

    let capture_hash = checksum(&capture_bytes);
    let spec_hash = checksum(words.as_bytes());
    println!(
        "SHAPE_START key={key} input={capture_hash:016x} spec={spec_hash:016x} device={device} translator={} facts_us={facts_us}",
        rdna::SOURCE_HASH,
    );

    tool::set_bindless_records(true);
    let began = Instant::now();
    let lowered = lower_for_store(&capture, wave64, Some(&resources), false).0;
    let lower_us = began.elapsed().as_micros();
    tool::set_bindless_records(false);
    let lowered = lowered.unwrap();
    assert_eq!(format!("{:016x}", lowered.program.id()), key);
    assert_eq!(lowered.program.cs.spec, words, "final specialization differs");

    let binary: Vec<u8> = lowered.spirv.iter().flat_map(|word| word.to_le_bytes()).collect();
    let spirv = lowered.program.cs.spirv_hash;
    assert_eq!(checksum(&binary), spirv);
    fs::write(output.join("module.spv"), &binary).unwrap();
    fs::write(output.join(format!("{key}.a7cp")), lowered.program.encode().unwrap()).unwrap();
    println!("SHAPE_RESULT key={key} lower_us={lower_us} spirv={spirv:016x} bytes={}", binary.len());
}
