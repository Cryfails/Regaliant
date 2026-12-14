use super::{compute_facts, compute_wave64};
use super::super::{checksum, compute::ComputeCapture, reuse, shared, sharedtool, startup, timer, tool, vulkan::Identity};
use crate::gpu::{trcache, vk};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[test]
#[ignore = "requires a two-compute fixture, a private store root, and Vulkan"]
fn whole_compute_one_key() {
    let _device = crate::mem::test_state::DEVICE.lock();
    let fixture = PathBuf::from(std::env::var_os("DS_TWO_COMPUTE_FIXTURE").expect("fixture"));
    let output = PathBuf::from(std::env::var_os("DS_TWO_COMPUTE_ROOT").expect("private root"));
    let key = fs::read_to_string(fixture.join("key.txt")).unwrap();
    let key = key.trim();
    assert!(matches!(key, "414f440f914e9ee8" | "fdb19ce585279c0c" | "3dee05dcb942ac4c" | "02038eb788e29987"
        | "d7d1b3539f660d1f" | "897b18e7b2388395" | "184b208c385e8e2c" | "3e8ee95b8e26717d"
        | "097d4d23b7ada540" | "d5748c01e7319002"));
    assert!(!output.try_exists().unwrap(), "each sample needs a fresh root");
    let output = shared::check_location(&output).unwrap();
    assert!(shared::is_bindless_root(&output));
    assert!(!output.starts_with(fixture.canonicalize().unwrap()));
    assert!(trcache::translator_switch().is_none());
    assert!(std::env::var_os("DS_SPIRV_NONCE").is_none());
    reuse::refuse_flag().unwrap();
    assert!(reuse::source().is_none());

    let capture_bytes = fs::read(fixture.join("input.a7cc")).unwrap();
    let capture = ComputeCapture::decode(&capture_bytes).unwrap();
    let words = fs::read_to_string(fixture.join("spec.words")).unwrap();
    let published = rdna::translate::Spec::from_words(&words).expect("published spec grammar");
    assert!(published.bindless);
    let wave64 = compute_wave64(&capture);
    assert_eq!(wave64, published.wave64);

    let begun = Instant::now();
    let (resources, _, _) = compute_facts(&capture).unwrap();
    let facts_us = begun.elapsed().as_micros();
    assert_eq!(resources, published.resources, "whole-store resource facts differ from the fixture");

    crate::gpu::native_pass::direct::device::enable_tool();
    vk::init().unwrap();
    let c = vk::ctx();
    let d = c.direct.as_ref().expect("shader object device");
    let identity = Identity::query(c).unwrap();
    let device = identity.folder_name();
    let expected_device = fs::read_to_string(fixture.join("device.txt")).unwrap();
    assert_eq!(device, expected_device.trim(), "published device and active device differ");
    tool::set_bindless_records(true);
    let shared = shared::SharedRoot::open(&output, &identity, true).unwrap();
    let input_hash = checksum(&capture_bytes);
    let spec_hash = checksum(words.as_bytes());
    println!("TWOCOMP_START key={key} input={input_hash:016x} spec={spec_hash:016x} device={device} translator={} facts_us={facts_us}", rdna::SOURCE_HASH);

    let begun = Instant::now();
    let (lowered, receipt) = timer::time(timer::Phase::CmpTranslate, || {
        super::super::compute::lower_for_store(&capture, wave64, Some(&resources), false)
    });
    let lower_us = begun.elapsed().as_micros();
    let lowered = lowered.unwrap();
    let prepared = lowered.program.id();
    let spirv_hash = lowered.program.cs.spirv_hash;
    let spirv_bytes = lowered.spirv.len() * 4;

    let begun = Instant::now();
    let added = sharedtool::publish_compute(c, d, &shared, prepared, &lowered, receipt.as_ref()).unwrap();
    let publish_us = begun.elapsed().as_micros();
    assert!(matches!(added, shared::Added::New));
    drop(lowered);
    drop(receipt);

    let mut keys = shared::KeyList::default();
    keys.compute.insert(prepared);
    let begun = Instant::now();
    let reloaded = startup::load_whole(c, &output, &keys, |_, _, _| {}).unwrap();
    let reload_us = begun.elapsed().as_micros();
    assert_eq!(reloaded.coverage.compute_loaded, 1);
    assert_eq!(reloaded.report.trusted, 1);
    println!("TWOCOMP_TIMER {}", timer::fields(0, 1));
    println!("TWOCOMP_RESULT key={key} prepared={prepared:016x} spirv={spirv_hash:016x} bytes={spirv_bytes} lower_us={lower_us} publish_us={publish_us} reload_us={reload_us} reload_driver_us={} reload_count={}",
        reloaded.report.driver_us, reloaded.coverage.compute_loaded);
}
