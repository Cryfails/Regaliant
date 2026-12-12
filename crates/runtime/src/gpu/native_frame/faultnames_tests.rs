//! Tests of the fault-address names (`faultnames`) and of the fault report's lines: made-up registries and made-up device
//! reports, no device.

use super::faultnames::*;

/// A made-up registry: an arena run of guest 0x10_0000..0x14_0000 at device address 0x7000_0000, a frame-space block, the scratch buffer,
/// a held staging buffer and an image, each at its own address.
fn made_up() -> Names {
    let mut n = Names::default();
    n.note(1, 0x7000_0000, 0x4_0000, Owner::ArenaRun { base: 0x10_0000, len: 0x4_0000 });
    n.note(2, 0x7100_0000, 0x1_0000, Owner::FrameSpace { block: 0x20_0000, len: 0x1_0000 });
    n.note(3, 0x7200_0000, 0x80_0000, Owner::Scratch);
    n.note_held(4, 0x7300_0800, 0x2000, "upload", 3);
    n.note(5, 0x7400_0000, 0x40_0000, Owner::Image { guest: 0x10ab_9000_00, size: 0x40_0000, layers: 80, levels: 1 });
    n
}

fn lines(n: &Names, raw: &RawFault) -> Vec<String> {
    fault_lines(Some(raw), &|at, lo, hi| n.describe(at, lo, hi))
}

fn one(kind: &str, reported: u64, precision: u64) -> RawFault {
    RawFault { description: "made up".into(), addresses: vec![(kind.into(), reported, precision)], vendors: Vec::new(), binary_len: 0 }
}

#[test]
fn fault_report_names_an_address_inside_an_arena_run_by_its_guest_address() {
    let n = made_up();
    let out = lines(&n, &one("WRITE_INVALID_EXT", 0x7000_1230, 1));
    assert_eq!(out.len(), 2, "{out:?}");
    assert!(out[0].contains("device fault: 'made up' (1 address infos, 0 vendor infos)"), "{out:?}");
    assert!(out[1].contains("WRITE_INVALID_EXT at 0x70001230"), "{out:?}");
    assert!(out[1].contains("native arena run guest 0x100000+0x40000 (+0x1230 = guest 0x101230)"), "{out:?}");
    assert!(!out[1].contains("outside every engine allocation"), "{out:?}");
}

#[test]
fn fault_report_names_an_address_inside_an_image_by_its_shape() {
    let n = made_up();
    let out = lines(&n, &one("READ_INVALID_EXT", 0x7400_0040, 1));
    assert!(out[1].contains("native image guest 0x10ab900000 size 0x400000 (80 layers, 1 levels) (+0x40)"), "{out:?}");
}

#[test]
fn fault_report_names_every_kind_of_owner_once() {
    let n = made_up();
    let cases = [
        (0x7100_0100u64, "native frame-space block guest 0x200000+0x10000 (+0x100 = guest 0x200100)"),
        (0x7200_0000, "native plane-copy scratch buffer (+0x0)"),
        (0x7300_1fff, "native staging buffer (upload, batch slot 3) (+0x17ff)"),
    ];
    for (a, want) in cases {
        let out = lines(&n, &one("READ_INVALID_EXT", a, 1));
        assert!(out[1].contains(want), "{a:#x}: {out:?}");
    }
}

#[test]
fn fault_report_names_an_address_outside_every_allocation() {
    let n = made_up();
    // Between the owners, the end of the arena run and of the staging buffer (both exclusive), past the last one, low, zero and the top.
    for a in [0x7010_0000u64, 0x7000_0000 + 0x4_0000, 0x7300_0800 + 0x2000, 0x8000_0000, 0x1000, 0, u64::MAX] {
        let out = lines(&n, &one("EXECUTE_INVALID_EXT", a, 1));
        assert!(out[1].contains("outside every engine allocation"), "{a:#x}: {out:?}");
    }
    // An empty registry names every address outside.
    let out = lines(&Names::default(), &one("READ_INVALID_EXT", 0x7000_0000, 1));
    assert!(out[1].contains("outside every engine allocation"), "{out:?}");
}

#[test]
fn fault_report_uses_the_precision_range_of_the_spec() {
    // Spec (VkDeviceFaultAddressInfoEXT): the range is [reported & ~(p - 1), reported | (p - 1)] for a power of two p.
    assert_eq!(fault_range(0x1234, 1), (0x1234, 0x1234));
    assert_eq!(fault_range(0x1234, 0x1000), (0x1000, 0x1fff));
    assert_eq!(fault_range(0x1234, 0x100), (0x1200, 0x12ff));
    assert_eq!(fault_range(u64::MAX, 1 << 63), (1 << 63, u64::MAX));
    // Not a power of two (zero included): the reported address alone, nothing invented.
    assert_eq!(fault_range(0x1234, 0), (0x1234, 0x1234));
    assert_eq!(fault_range(0x1234, 0x300), (0x1234, 0x1234));

    let n = made_up();
    // The reported address is in no allocation, its 4 KiB range meets the arena run's last page: named, as meeting it.
    let out = lines(&n, &one("WRITE_INVALID_EXT", 0x7004_0800, 0x1000));
    assert!(out[1].contains("range 0x70040000..=0x70040fff"), "{out:?}");
    assert!(out[1].contains("outside every engine allocation"), "the range starts at the run's end: {out:?}");
    let out = lines(&n, &one("WRITE_INVALID_EXT", 0x7004_0000 - 0x100, 0x1000));
    assert!(out[1].contains("native arena run guest 0x100000+0x40000 (+0x3ff00 = guest 0x13ff00)"), "{out:?}");
    // The reported address lies outside, its range meets the staging buffer's start.
    let out = lines(&n, &one("WRITE_INVALID_EXT", 0x7300_0100, 0x1000));
    assert!(out[1].contains("native staging buffer (upload, batch slot 3) (the fault range meets it at +0x0)"), "{out:?}");
}

#[test]
fn fault_report_of_a_device_without_the_extension_prints_the_fallback() {
    let out = fault_lines(None, &|_, _, _| panic!("no address is looked up without a report"));
    assert_eq!(out, vec!["(no VK_EXT_device_fault)".to_string()]);
    assert_eq!(NO_DEVICE_FAULT, "(no VK_EXT_device_fault)");
}

#[test]
fn fault_report_lists_every_address_and_vendor_info_in_the_devices_order() {
    let n = made_up();
    let raw = RawFault {
        description: "a made-up fault".into(),
        addresses: vec![("WRITE_INVALID_EXT".into(), 0x7000_0010, 1), ("READ_INVALID_EXT".into(), 0x1, 1), ("INSTRUCTION_POINTER_UNKNOWN_EXT".into(), 0x7200_0000, 0x10)],
        vendors: vec![("warp exception".into(), 0xe8, 0x1174), ("mmu fault".into(), 0x2, 0)],
        binary_len: 64,
    };
    let out = lines(&n, &raw);
    assert_eq!(out.len(), 1 + 3 + 2, "{out:?}");
    assert!(out[0].contains("(3 address infos, 2 vendor infos)"), "{out:?}");
    assert!(out[1].starts_with("address info 0: WRITE_INVALID_EXT") && out[1].contains("native arena run"), "{out:?}");
    assert!(out[2].starts_with("address info 1: READ_INVALID_EXT") && out[2].contains("outside every engine allocation"), "{out:?}");
    assert!(out[3].starts_with("address info 2: INSTRUCTION_POINTER_UNKNOWN_EXT") && out[3].contains("scratch"), "{out:?}");
    assert_eq!(out[4], "vendor info 0: 'warp exception' code 0xe8 data 0x1174");
    assert_eq!(out[5], "vendor info 1: 'mmu fault' code 0x2 data 0x0");
    // A report with no address info still says so (the count), and drops nothing.
    let out = lines(&n, &RawFault { description: "x".into(), ..Default::default() });
    assert_eq!(out.len(), 1);
    assert!(out[0].contains("(0 address infos, 0 vendor infos)"), "{out:?}");
}

#[test]
fn fault_names_registry_registers_replaces_and_forgets() {
    let mut n = Names::default();
    assert_eq!(n.len(), 0);
    // An address of zero (no device addresses) and a zero size are not registered.
    n.note(1, 0, 0x100, Owner::Scratch);
    n.note(2, 0x1000, 0, Owner::Scratch);
    n.note_held(3, 0, 0x100, "upload", 0);
    assert_eq!(n.len(), 0);
    // A held buffer already known as the scratch buffer keeps its name (a larger scratch replaced it).
    n.note(4, 0x1000, 0x100, Owner::Scratch);
    n.note_held(4, 0x1000, 0x100, "plane_copy", 2);
    assert_eq!(n.describe(0x1000, 0x1000, 0x1000), vec!["native plane-copy scratch buffer (+0x0)".to_string()]);
    // A handle noted again is replaced; forgotten, it names nothing.
    n.note(4, 0x2000, 0x100, Owner::Scratch);
    assert!(n.describe(0x1000, 0x1000, 0x1000).is_empty());
    assert_eq!(n.describe(0x2000, 0x2000, 0x2000).len(), 1);
    n.forget(4);
    assert_eq!(n.len(), 0);
    assert!(n.describe(0x2000, 0x2000, 0x2000).is_empty());
    n.forget(4);
}

#[test]
fn fault_names_overlapping_owners_are_all_named_in_the_order_of_their_kind() {
    // Two allocations cannot share an address on a device; a stale entry can. Both are named, arena first (one pass per kind).
    let mut n = Names::default();
    n.note(1, 0x1000, 0x1000, Owner::Scratch);
    n.note(2, 0x1000, 0x1000, Owner::ArenaRun { base: 0x5000, len: 0x1000 });
    let d = n.describe(0x1800, 0x1800, 0x1800);
    assert_eq!(d.len(), 2);
    assert!(d[0].contains("arena run") && d[1].contains("scratch"), "{d:?}");
}

#[test]
fn fault_names_are_wired_to_every_native_owner_and_every_free() {
    let src = |p: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(p)).unwrap();
    let arena = src("src/gpu/native_frame/issue/arena.rs");
    for want in ["faultnames::note_arena_run(buffer, base, len)", "faultnames::note_frame_space(buffer, block, BLOCK_BYTES)", "faultnames::forget(r.buffer)", "faultnames::forget(*buffer)"] {
        assert!(arena.contains(want), "arena.rs: {want}");
    }
    let images = src("src/gpu/native_frame/images.rs");
    for want in ["faultnames::note_held(buffer, bytes, kind.name()", "faultnames::note_scratch(buffer, size)", "faultnames::forget(s.buffer)", "faultnames::forget(buffer)"] {
        assert!(images.contains(want), "images.rs: {want}");
    }
    let retire = src("src/gpu/native_frame/images/stagingretire.rs");
    assert!(retire.contains("faultnames::forget(h.buffer)"), "the live staging line's one free names it forgotten");
    // The report reads the registry for every address and the sink gets the lines before the end.
    let vk = src("src/gpu/vk/mod.rs");
    assert!(vk.contains("faultnames::describe(a, lo, hi)") && vk.contains("fn fault_report_lines()"), "vk::describe_address asks the native owners");
    let host = src("src/gpu/native_frame/hostlife.rs");
    let rep = &host[host.find("pub fn report_device_lost").unwrap()..host.find("pub fn stop_when_lost").unwrap()];
    assert!(rep.find("sink.fault_report()").unwrap() < rep.find("sink.end(").unwrap(), "the fault report is logged before the game ends: {rep}");
}
