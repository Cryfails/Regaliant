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
    let mut ps = sample().vs;
    ps.spec = ps.spec.replacen("s1 v ", "s1 f ", 1);
    pair.ps = Some(ps);
    pair.bindings.push(Binding { slot: 1, kind: 7, count: 2, stages: 1 });
    let mut bytes = pair.encode().unwrap();
    assert_eq!(Program::decode(&bytes).unwrap(), pair);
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
    assert!(encoded.starts_with(b"DSA7P002"));

    if let Some(path) = std::env::var_os("DS_C2S_BOOT4_CAPTURE") {
        let path = PathBuf::from(path);
        let manifest = Manifest::read(&path).unwrap();
        let rows = manifest.complete(Family(0x122f28abf0, 2)).unwrap();
        assert_eq!(rows.len(), 2);
        for row in rows {
            let program = tool::read_program(&path, row).unwrap();
            assert!(program.ps.is_some());
            assert_eq!(program.store_ids, NativeTags::from([NativeTag::Unformed(
                crate::gpu::native_pass::direct::store_id::Unformed::EarlyOk,
            )]));
        }
    }

    let mut old = encoded;
    old.truncate(old.len() - tags.len() - 4 - 8);
    old[..8].copy_from_slice(PROGRAM_MAGIC_V1);
    seal(&mut old);
    assert_eq!(Program::decode(&old).unwrap().store_ids, native::legacy());

    let ps = "k1:000000000000000b:0000000000000016:1:0:1.00000002.00000003.1.4.180:--f-----:0";
    assert_eq!(native::encode(&native::decode(ps).unwrap()), ps);
    assert!(native::decode(&ps.replace("--f-----:0", "--------:0")).is_err());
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
