//! Read-only census of capture inputs, for the saved-frame census (`native_frame::census`).
//!
//! Lists the program pairs of a capture folder (manifest.txt and programs/*.a7p) with each stage's code hash and the
//! manifest's shader store id tags, and the pair ids a store folder holds vertex binaries for. Nothing is written,
//! moved or loaded into a device.

use super::{Manifest, Program, native};
use std::collections::BTreeSet;
use std::path::Path;

pub(crate) struct CapturePair {
    pub pair: u64,
    pub vs_code_hash: u64,
    pub ps_code_hash: Option<u64>,
    pub tags: String,
    pub draws: u64,
}

/// The pairs of the capture folder `dir`, and how many manifest rows had no readable program record.
pub(crate) fn capture_pairs(dir: &Path) -> Result<(Vec<CapturePair>, usize), String> {
    let manifest = Manifest::read(dir)?;
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut unreadable = 0;
    for rows in manifest.pairs.values() {
        for row in rows {
            if !seen.insert(row.id) {
                continue;
            }
            match Program::read(dir, row.id) {
                Ok(p) => out.push(CapturePair {
                    pair: row.id,
                    vs_code_hash: p.vs.code_hash,
                    ps_code_hash: p.ps.as_ref().map(|s| s.code_hash),
                    tags: native::encode(&row.store_ids),
                    draws: row.draws,
                }),
                Err(_) => unreadable += 1,
            }
        }
    }
    Ok((out, unreadable))
}

/// The pair ids a store root holds a vertex binary for (`<root>/<identity>/<pair>-vs-<key>.bin`).
pub(crate) fn built_pairs(store: &Path) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    let Ok(identities) = std::fs::read_dir(store) else { return out };
    for identity in identities.flatten() {
        let Ok(files) = std::fs::read_dir(identity.path()) else { continue };
        for f in files.flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            if let Some((id, rest)) = name.split_once('-') {
                if rest.starts_with("vs-") && id.len() == 16 {
                    if let Ok(id) = u64::from_str_radix(id, 16) {
                        out.insert(id);
                    }
                }
            }
        }
    }
    out
}
