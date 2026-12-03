use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

pub(in crate::gpu::native_pass::direct) struct Temp(pub PathBuf);

impl Temp {
    pub(in crate::gpu::native_pass::direct) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("ds-a7-test-{}-{seq}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(in crate::gpu::native_pass::direct) fn sample() -> Program {
    let code = vec![0xbf810000];
    let spec = "s1 v 0 0 0 0 0 1,1,1 0 0 - - - - 0 0 0 - 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 - -";
    Program {
        vs: StageRecord {
            header: vec![0; 0x1e],
            code_hash: hash_words(&code),
            code,
            spec: spec.into(),
            spirv_hash: 0x1234,
            write_bits: None,
        },
        ps: None,
        push: false,
        sgpr_pc: false,
        flags: 0,
        bindings: Vec::new(),
        store_ids: native::legacy(),
    }
}

#[test]
fn codec_round_trip_and_bad_checksum() {
    let mut pair = sample();
    pair.vs.write_bits = Some(vec![
        ResourceWriteBits { written: false, global: Some(false) },
        ResourceWriteBits { written: true, global: Some(true) },
    ]);
    let mut ps = sample().vs;
    ps.spec = ps.spec.replacen("s1 v ", "s1 f ", 1);
    ps.write_bits = Some(vec![ResourceWriteBits { written: true, global: None }]);
    pair.ps = Some(ps);
    pair.bindings.push(Binding { slot: 1, kind: 7, count: 2, stages: 1 });
    let mut bytes = pair.encode().unwrap();
    assert_eq!(Program::decode(&bytes).unwrap(), pair);
    let mut invalid = bytes[..bytes.len() - 8].to_vec();
    *invalid.last_mut().unwrap() = 6;
    seal(&mut invalid);
    assert_eq!(Program::decode(&invalid).unwrap_err(), "invalid resource write bits");
    bytes[8] ^= 1;
    assert_eq!(Program::decode(&bytes).unwrap_err(), "bad checksum");
    pair.vs.code[0] ^= 1;
    assert_eq!(pair.encode().unwrap_err(), "stored code does not match its hash");
}

#[test]
fn store_ids_round_trip_in_records_and_both_manifest_spellings() {
    let mut pair = sample();
    let tags = "k1:000000000000000b:0000000000000000:1:0:-:-:-,unformed:registered_bytes";
    pair.store_ids = native::decode(tags).unwrap();
    let encoded = pair.encode().unwrap();
    assert_eq!(Program::decode(&encoded).unwrap(), pair);
    let family = Family(0xad8bc0, 0);
    let text = format!(
        "pair {family} {:016x} vs={:016x} ps=- draws=1 native={tags}\ncounts family={family} draws=1 recorded=1 dropped=0 reasons=0,0,0,0\n",
        pair.id(), pair.vs.id(),
    );
    let dir = Temp::new();
    let manifest = Manifest::parse(&text).unwrap();
    manifest.write(&dir.0, false).unwrap();
    pair.write(&dir.0).unwrap();
    let row = &manifest.complete(family).unwrap()[0];
    let stored = tool::read_program(&dir.0, row).unwrap();
    assert_eq!(stored.store_ids, row.store_ids);
    let current = text.replace("native=", "store_ids=");
    assert_eq!(fs::read_to_string(dir.0.join("manifest.txt")).unwrap(), current);
    assert_eq!(Manifest::parse(&current).unwrap().complete(family).unwrap()[0].store_ids, row.store_ids);
    assert!(encoded.starts_with(b"DSA7P003"));

    if let Some(path) = std::env::var_os("DS_C2S_BOOT4_CAPTURE") {
        let path = PathBuf::from(path);
        let manifest = Manifest::read(&path).unwrap();
        let rows = manifest.complete(Family(0x122f28abf0, 2)).unwrap();
        assert_eq!(rows.len(), 2);
        for row in rows {
            let program = tool::read_program(&path, row).unwrap();
            assert_eq!(program.vs.write_bits, None);
            assert_eq!(program.ps.as_ref().unwrap().write_bits, None);
            assert_eq!(program.store_ids, NativeTags::from([NativeTag::Unformed(
                crate::gpu::native_pass::direct::store_id::Unformed::EarlyOk,
            )]));
        }
    }

    // The sample has one absent table (one byte) after the shader store ids.
    let mut old = encoded;
    old.truncate(old.len() - 1 - 8);
    old[..8].copy_from_slice(PROGRAM_MAGIC_V2);
    seal(&mut old);
    let v2 = Program::decode(&old).unwrap();
    assert_eq!(v2, stored);
    assert_eq!(v2.vs.write_bits, None);
    old.truncate(old.len() - tags.len() - 4 - 8);
    old[..8].copy_from_slice(PROGRAM_MAGIC_V1);
    seal(&mut old);
    let v1 = Program::decode(&old).unwrap();
    assert_eq!(v1.store_ids, native::legacy());
    assert_eq!(v1.vs.write_bits, None);

    let ps = "k1:000000000000000b:0000000000000016:1:0:1.00000002.00000003.1.4.180:--f-----:0";
    assert_eq!(native::encode(&native::decode(ps).unwrap()), ps);
    assert!(native::decode(&ps.replace("--f-----:0", "--------:0")).is_err());
}

#[test]
fn boot4_pixel_pairs_obey_the_native_early_ok_rule() {
    use crate::gpu::native_pass::direct::store_id::{
        HeaderInputs, PixelInputs, RegisteredStage, StoreId, Unformed, VertexInputs,
        alpha_to_mask_reset, native_early_ok, recorded_shader_control,
    };
    use std::num::NonZeroU64;

    let fixture_root = std::env::var_os("DS_C2S_BOOT4_CAPTURE").map(PathBuf::from);
    let a2m = alpha_to_mask_reset().unwrap();
    assert!(!a2m);
    for (id, ps_id, dsc) in [
        (0x202dbe71b44e08c0, 0x8c2b57f106fa2e67, 0x10u32),
        (0xf222b5de25987fc3, 0x8c2b57f106fa2e67, 0x10u32),
        (0xccc97f2063cb474c, 0xf09831a0c5199f70, 0x50u32),
    ] {
        let header = if let Some(root) = &fixture_root {
            let ps = Program::read(root, id).unwrap().ps.unwrap();
            assert_eq!(ps.id(), ps_id, "{id:016x}");
            ps.header
        } else {
            let mut header = vec![0; 0x1e];
            header[0x1b] = 1;
            header.extend_from_slice(&0x203u32.to_le_bytes());
            header.extend_from_slice(&dsc.to_le_bytes());
            header
        };
        assert_eq!(recorded_shader_control(&header), Some(dsc), "{id:016x}");
        let vs = RegisteredStage {
            content: NonZeroU64::new(1).unwrap(),
            ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
        };
        let ps = RegisteredStage {
            content: NonZeroU64::new(ps_id).unwrap(),
            ps_shader_control: Some(dsc),
            inputs: HeaderInputs::Pixel(PixelInputs {
                wave64: false, input_addr: 0, export_formats: 0, early_tests: false,
                depth_export_format: 0, export_control: 0,
            }),
        };
        for z_write in [false, true] {
            for s_write in [false, true] {
                for early_auto in [false, true] {
                    let early_ok = native_early_ok(dsc, a2m, z_write, s_write, early_auto);
                    let result = StoreId::new(vs, Some(ps), Some(0), None, early_ok);
                    if dsc == 0x50 && (z_write || s_write) {
                        assert_eq!(result, Err(Unformed::EarlyOk));
                    } else {
                        assert_eq!(result.unwrap().spec.early_ok, Some(early_auto));
                    }
                }
            }
        }
    }
}

#[test]
fn recapture_adds_bits_without_changing_the_record_id_or_losing_them_on_rewrite() {
    let dir = Temp::new();
    let legacy = sample();
    let id = legacy.id();
    let path = dir.0.join("programs").join(format!("{id:016x}.a7p"));
    fs::create_dir(path.parent().unwrap()).unwrap();
    let mut encoded = legacy.encode().unwrap();
    encoded.truncate(encoded.len() - 1 - 8);
    encoded[..8].copy_from_slice(PROGRAM_MAGIC_V2);
    seal(&mut encoded);
    fs::write(&path, encoded).unwrap();

    let mut fresh = sample();
    let bits = vec![ResourceWriteBits { written: true, global: Some(false) }];
    fresh.vs.write_bits = Some(bits.clone());
    assert_eq!(fresh.id(), id);
    fresh.write(&dir.0).unwrap();
    assert_eq!(Program::read(&dir.0, id).unwrap().vs.write_bits.as_deref(), Some(bits.as_slice()));

    legacy.write(&dir.0).unwrap();
    let mut conflict = sample();
    conflict.vs.write_bits = Some(vec![ResourceWriteBits { written: false, global: Some(false) }]);
    assert_eq!(conflict.write(&dir.0).unwrap_err(), "different program data for the same pair ID");
    assert_eq!(Program::read(&dir.0, id).unwrap().vs.write_bits, Some(bits));
}

#[test]
fn ids_are_stable_and_ignore_absolute_program_address() {
    let mut pair = sample();
    let make_header = |lo: u32, hi: u32| {
        let mut header = vec![0; 0x1e];
        for word in [8u32, lo, 9, hi] {
            header.extend_from_slice(&word.to_le_bytes());
        }
        normalize_header(&mut header, 0, 8).unwrap();
        header
    };
    pair.vs.header = make_header(0x12_3456, 0x143);
    let (stage, program) = (pair.vs.id(), pair.id());
    pair.vs.header = make_header(0x87_6543, 0x199);
    assert_eq!((pair.vs.id(), pair.id()), (stage, program));
    assert_eq!(Program::decode(&pair.encode().unwrap()).unwrap().id(), program);
    // Non-address bits in the high register are still part of the ID.
    pair.vs.header = make_header(0x87_6543, 0x299);
    assert_ne!((pair.vs.id(), pair.id()), (stage, program));
    assert_eq!(checksum(b"hello"), 0xa430d84680aabd0b);
}

#[test]
fn manifest_gates_completeness() {
    let family = Family(0xad8bc0, 0);
    let text = "\
pair 0xad8bc0:0 000000000000000a vs=000000000000000b ps=- draws=5\n\
counts family=0xad8bc0:0 draws=5 recorded=5 dropped=0 reasons=0,0,0\n";
    let dir = Temp::new();
    let manifest = Manifest::parse(text).unwrap();
    manifest.write(&dir.0, false).unwrap();
    let rewritten = text.replace("ps=- draws=5", "ps=- draws=5 store_ids=unformed:legacy_record")
        .replace("reasons=0,0,0", "reasons=0,0,0,0");
    assert_eq!(fs::read_to_string(dir.0.join("manifest.txt")).unwrap(), rewritten);
    assert_eq!(manifest.complete(family).unwrap()[0].draws, 5);
    let miss_dir = Temp::new();
    manifest.write(&miss_dir.0, true).unwrap();
    assert!(Manifest::read(&miss_dir.0).is_err());
    assert!(Manifest::read_misses(&miss_dir.0).unwrap().pairs.contains_key(&family));
    let partial = text.replace("draws=5 recorded=5 dropped=0 reasons=0,0,0", "draws=6 recorded=5 dropped=1 reasons=0,0,1");
    assert!(Manifest::parse(&partial).unwrap().complete(family).is_err());
    let missing = partial.replace("reasons=0,0,1", "reasons=0,0,0,1");
    let missing = Manifest::parse(&missing).unwrap();
    assert_eq!(missing.counts[&family].missing, 1);
    assert!(missing.complete(family).is_err());
    assert!(Manifest::parse(&partial.replace("reasons=0,0,1", "reasons=0,0,1,1")).is_err());
    assert!(Manifest::parse(&partial.replace("reasons=0,0,1", "reasons=0,0,1,0,0")).is_err());
    let empty = "counts family=0xad8bc0:0 draws=0 recorded=0 dropped=0 reasons=0,0,0";
    assert!(Manifest::parse(empty).unwrap().complete(family).is_err());
    assert!(Manifest::parse(&text.replace("recorded=5", "recorded=4")).is_err());
}

#[test]
fn saved_shaders_use_store_id_names() {
    let obsolete = [concat!("Native", "Key"), concat!("native_", "key")];
    for (path, source) in [
        ("capture", include_str!("../capture.rs")),
        ("counts", include_str!("../counts.rs")),
        ("derive", include_str!("../derive.rs")),
        ("direct", include_str!("../mod.rs")),
        ("store", include_str!("../store.rs")),
        ("store client", include_str!("../store_client.rs")),
        ("store ids", include_str!("../store_id.rs")),
        ("store decoder", include_str!("native.rs")),
        ("store startup", include_str!("startup.rs")),
        ("store tool", include_str!("tool.rs")),
    ] {
        for name in obsolete {
            assert!(!source.contains(name), "{path} uses {name}");
        }
    }
}
