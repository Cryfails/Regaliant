//! Same-build compute payloads. Buffered workers keep their verified files in
//! private stages until the publication barrier. A moved or discarded stage
//! misses: the final entry could have come from a competing publisher.

use super::super::{checksum, child, read_binary};
use super::{BinaryHeader, Folder};
use ash::vk;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const LIMIT: usize = 32_768;
type Fingerprint = (u64, u64, usize);

#[derive(Clone, Copy)]
struct Candidate {
    key: u64,
    sequence: u64,
    header: BinaryHeader,
}

struct Cache {
    device: vk::Device,
    namespace: PathBuf,
    identity: String,
    donors: Mutex<HashMap<Fingerprint, Candidate>>,
}

impl Cache {
    fn payload(&self, fingerprint: Fingerprint, dri: &[u8], spirv: &[u8]) -> Option<Vec<u8>> {
        // The witness reads and Vulkan calls run without the index lock.
        let donor = *self.donors.lock().ok()?.get(&fingerprint)?;
        let folder = Folder {
            dir: child(
                &self.namespace,
                Path::new("tmp").join(stage_name(donor.key, donor.sequence)),
            )
            .ok()?,
            identity: self.identity.clone(),
        };
        if !matches_file(&folder.dri_path(donor.key, "cs").ok()?, dri)
            || !matches_file(&folder.module_path(donor.key, "cs").ok()?, spirv)
        {
            return None;
        }
        let path = folder.binary_path(donor.key, "cs").ok()?;
        read_binary(&path, &self.identity, donor.header, donor.key)
            .ok()
            .map(|(_, payload)| payload)
    }

    fn verified(&self, fingerprint: Fingerprint, donor: Candidate) {
        let Ok(mut donors) = self.donors.lock() else { return };
        if donors.len() < LIMIT || donors.contains_key(&fingerprint) {
            // A new verified compile can replace a discarded or rejected donor.
            donors.insert(fingerprint, donor);
        }
    }
}

pub(super) struct Stage {
    cache: &'static Cache,
    fingerprint: Fingerprint,
    candidate: Candidate,
}

impl Stage {
    pub(super) fn new(
        device: vk::Device,
        folder: &Folder,
        key: u64,
        header: BinaryHeader,
        dri: &[u8],
        spirv_len: usize,
    ) -> Option<Self> {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        static CACHE: OnceLock<Cache> = OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var_os("DS_PREP_REUSE_STAGES").is_some_and(|value| value == "1")) {
            return None;
        }
        let (namespace, sequence) = stage_location(&folder.dir, key)?;
        let cache = CACHE.get_or_init(|| Cache {
            device,
            namespace: namespace.to_owned(),
            identity: folder.identity.clone(),
            donors: Mutex::new(HashMap::new()),
        });
        if cache.device != device || cache.namespace.as_path() != namespace || cache.identity != folder.identity {
            return None;
        }
        Some(Self {
            cache,
            fingerprint: (checksum(dri), header.spirv_hash, spirv_len),
            candidate: Candidate { key, sequence, header },
        })
    }

    pub(super) fn payload(&self, dri: &[u8], spirv: &[u8]) -> Option<Vec<u8>> {
        self.cache.payload(self.fingerprint, dri, spirv)
    }

    /// Call only after all files are written and the freshly compiled payload
    /// has been reloaded through the ordinary store checks and Vulkan.
    pub(super) fn verified(self) {
        self.cache.verified(self.fingerprint, self.candidate);
    }
}

fn stage_name(key: u64, sequence: u64) -> String {
    // SharedRoot::new_stage names are unique across workers in this process.
    format!("{key:016x}-{}-{sequence}", std::process::id())
}

fn stage_location(dir: &Path, key: u64) -> Option<(&Path, u64)> {
    let tmp = dir.parent()?;
    if tmp.file_name()? != "tmp" {
        return None;
    }
    let name = dir.file_name()?.to_str()?;
    let sequence = name.rsplit_once('-')?.1.parse().ok()?;
    if name != stage_name(key, sequence) {
        return None;
    }
    Some((tmp.parent()?, sequence))
}

fn matches_file(path: &Path, expected: &[u8]) -> bool {
    let Ok(mut file) = File::open(path) else { return false };
    let mut chunk = [0; 32 * 1024];
    for bytes in expected.chunks(chunk.len()) {
        let from_file = &mut chunk[..bytes.len()];
        if file.read_exact(from_file).is_err() || &*from_file != bytes {
            return false;
        }
    }
    // Also reject a longer file whose prefix happens to match.
    file.read(&mut chunk[..1]).is_ok_and(|size| size == 0)
}

#[cfg(test)]
mod tests {
    use super::super::super::{
        recipe::{RecipeOp, RecipeRow},
        write_binary,
    };
    use super::*;
    use std::fs;

    const DONOR: u64 = 0x51;
    const SEQUENCE: u64 = 7;
    const DRI: &[u8] = b"compute, next=0, subgroup=32";
    const SPIRV: &[u8] = &[1, 2, 3, 4, 5, 6, 7, 8];
    const PAYLOAD: &[u8] = &[8, 6, 4, 2];

    struct Fixture {
        cache: Cache,
        stage: Folder,
        donor: Candidate,
        fingerprint: Fingerprint,
    }

    impl Fixture {
        fn new(test: &str) -> Self {
            let namespace = std::env::temp_dir().join(format!("dsa7-build-compute-{test}-{}", std::process::id()));
            fs::create_dir(&namespace).unwrap();
            let identity = "device-and-driver".to_string();
            let dir = namespace.join("tmp").join(stage_name(DONOR, SEQUENCE));
            fs::create_dir_all(&dir).unwrap();
            let stage = Folder {
                dir,
                identity: identity.clone(),
            };
            let cache = Cache {
                namespace,
                device: vk::Device::null(),
                identity,
                donors: Mutex::new(HashMap::new()),
            };
            let header = BinaryHeader {
                stage: vk::ShaderStageFlags::COMPUTE.as_raw(),
                next_stage: 0,
                spirv_hash: checksum(SPIRV),
                bindings_hash: 9,
                subgroup_size: 32,
                ps_facts: Default::default(),
            };
            let donor = Candidate {
                key: DONOR,
                sequence: SEQUENCE,
                header,
            };
            let fingerprint = (checksum(DRI), header.spirv_hash, SPIRV.len());
            stage.write_dri(DONOR, "cs", DRI).unwrap();
            fs::write(stage.module_path(DONOR, "cs").unwrap(), SPIRV).unwrap();
            let fixture = Self {
                cache,
                stage,
                donor,
                fingerprint,
            };
            fixture.write_payload(&fixture.cache.identity, DONOR, header);
            fixture
        }

        fn write_payload(&self, identity: &str, key: u64, header: BinaryHeader) {
            let rows = [
                RecipeRow {
                    op: RecipeOp::Stage,
                    flags: 1,
                    a: 0,
                    b: 0,
                    c: 0,
                },
                RecipeRow {
                    op: RecipeOp::Sgpr,
                    flags: 0,
                    a: 0,
                    b: u32::MAX,
                    c: 0,
                },
            ];
            write_binary(
                &self.stage.binary_path(DONOR, "cs").unwrap(),
                identity,
                header,
                key,
                &rows,
                PAYLOAD,
            )
            .unwrap();
        }

        fn payload(&self) -> Option<Vec<u8>> {
            self.cache.payload(self.fingerprint, DRI, SPIRV)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.cache.namespace);
        }
    }

    #[test]
    fn same_build_compute_compares_both_witnesses_and_checks_the_donor_envelope() {
        let fixture = Fixture::new("witnesses");
        assert!(fixture.payload().is_none());
        fixture.cache.verified(fixture.fingerprint, fixture.donor);
        assert_eq!(fixture.payload().as_deref(), Some(PAYLOAD));
        // Force the same lookup fingerprint for both changed inputs. Hash equality alone cannot admit a hit.
        assert!(
            fixture
                .cache
                .payload(fixture.fingerprint, b"compute, next=0, subgroup=64", SPIRV)
                .is_none()
        );
        assert!(
            fixture
                .cache
                .payload(fixture.fingerprint, DRI, &[8, 7, 6, 5, 4, 3, 2, 1])
                .is_none()
        );
        let header = fixture.donor.header;
        fixture.write_payload("another-device", DONOR, header);
        assert!(fixture.payload().is_none());
        fixture.write_payload(&fixture.cache.identity, DONOR + 1, header);
        assert!(fixture.payload().is_none());
        fixture.write_payload(
            &fixture.cache.identity,
            DONOR,
            BinaryHeader {
                subgroup_size: 64,
                ..header
            },
        );
        assert!(fixture.payload().is_none());
        fixture.write_payload(&fixture.cache.identity, DONOR, header);
        let binary = fixture.stage.binary_path(DONOR, "cs").unwrap();
        let mut bytes = fs::read(&binary).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(binary, bytes).unwrap();
        assert!(fixture.payload().is_none());
    }

    #[test]
    fn same_build_compute_misses_missing_witnesses_and_moved_stages() {
        let fixture = Fixture::new("movement");
        assert_eq!(
            stage_location(&fixture.stage.dir, DONOR),
            Some((fixture.cache.namespace.as_path(), SEQUENCE))
        );
        assert!(stage_location(&fixture.stage.dir, DONOR + 1).is_none());
        fixture.cache.verified(fixture.fingerprint, fixture.donor);
        for path in [
            fixture.stage.binary_path(DONOR, "cs").unwrap(),
            fixture.stage.module_path(DONOR, "cs").unwrap(),
            fixture.stage.dri_path(DONOR, "cs").unwrap(),
        ] {
            let parked = path.with_extension("hold");
            fs::rename(&path, &parked).unwrap();
            assert!(fixture.payload().is_none());
            fs::rename(&parked, &path).unwrap();
        }
        assert_eq!(fixture.payload().as_deref(), Some(PAYLOAD));
        let entries = fixture.cache.namespace.join("entries");
        fs::create_dir(&entries).unwrap();
        fs::rename(&fixture.stage.dir, entries.join(format!("{DONOR:016x}"))).unwrap();
        assert!(fixture.payload().is_none());
    }
}
