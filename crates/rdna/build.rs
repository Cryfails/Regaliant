//! The translator's source hash (`SOURCE_HASH`): the runtime keeps
//! translations across runs under it, so a change to the code that makes them
//! starts a new store. Left out: `src/bin/` (the disassembler) and, of
//! `src/kernels.rs` (the runtime's own kernels), all but its constants (the
//! written-bit map's layout, which translations use): until 2026-11-15 a kernel's
//! edit made every stored translation cold (translated again at its first use). The
//! pipeline store does not depend on this hash (a binary is taken by its key and the
//! SPIR-V it was made from).

use std::path::{Path, PathBuf};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// Every CR LF pair read as LF, so a CRLF and an LF checkout of one commit hash alike (a lone CR stays).
pub fn eol_normalized(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'' && bytes.get(i + 1) == Some(&b'
') {
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

/// The hash of the tree `root` (holding `src/`), names taken relative to `root`.
pub fn hash_tree(root: &Path, loop_watchdog: bool) -> u64 {
    let mut files = Vec::new();
    collect(&root.join("src"), &mut files);
    let mut files: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|f| (f.strip_prefix(root).unwrap_or(&f).to_string_lossy().replace('\', "/"), f))
        .collect();
    files.sort();
    // FNV-1a over each file's path and bytes.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    // The `loop-watchdog` feature changes what the same source translates to: stores and caches of the two builds
    // must not meet under one hash.
    if loop_watchdog {
        for b in b"loop-watchdog" {
            h = (h ^ *b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    for (name, f) in &files {
        if name.starts_with("src/bin/") {
            continue;
        }
        let bytes = eol_normalized(&std::fs::read(f).unwrap_or_default());
        let bytes = if name == "src/kernels.rs" {
            String::from_utf8_lossy(&bytes)
                .lines()
                .filter(|l| {
                    let t = l.trim_start();
                    t.starts_with("pub const ") || t.starts_with("const ")
                })
                .collect::<Vec<_>>()
                .join("
")
                .into_bytes()
        } else {
            bytes
        };
        for b in name.bytes().chain(bytes) {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn main() {
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=build.rs");
    let h = hash_tree(Path::new("."), std::env::var_os("CARGO_FEATURE_LOOP_WATCHDOG").is_some());
    println!("cargo:rustc-env=RDNA_SOURCE_HASH={h:016x}");
}
