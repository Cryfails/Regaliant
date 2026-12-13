//! Translated modules kept on disk (NATIVE-DESIGN.md 8, the first core system: programs
//! translated once, ahead of time): a program's native translation for one spec is made once and
//! read back at every later first use, instead of translated again in every run (~40 pipelines a
//! run took 20-42 ms each at their first use with the driver's cache warm, nearly all of it
//! translating, on the executor's thread at the level load and the arrivals, 2026-12-01).
//!
//! Keyed by the program's hash, the spec's every field (its `Debug` form) and the translation's
//! loop limit, in a folder of the translator's source hash (`rdna::SOURCE_HASH`, crates/rdna's
//! build script), so a translator change never reads an older translator's modules while builds
//! that leave the translator as it was keep them (keyed by the executable at first, every build
//! began cold); the other folders are removed when the cache is opened. A module carrying a
//! geometry stage's barycentric outputs (`Output::bary_gs`) is not kept.
//!
//! Kept in a store's packs (`store::Store`, kind 't') in the translator's folder, compressed
//! (zstd), since 2026-12-06: a file a translation, ~146 KiB each and 4.6 GiB for the preparation's
//! 32,525, cost ~2.5 ms to open at each first use in play, a quarter of a pipeline's build there
//! (run -005445: 87% of the inline builds' samples in the file's opening), where a record is read
//! from a pack already open. A file of the first form is moved into the packs at its first use; a
//! folder with no packs (they could not be opened) keeps a file each.

use crate::store::Store;
use rdna::translate::{Binding, BindingKind, Output};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

static DIR: OnceLock<PathBuf> = OnceLock::new();
/// The packs (None: a file each).
static STORE: OnceLock<Arc<Store>> = OnceLock::new();
/// Whether the folder held files of the first form when it was opened.
static FILES: AtomicBool = AtomicBool::new(false);
/// Files of the first form moved into the packs.
static MOVED: AtomicU64 = AtomicU64::new(0);
/// Read from the cache, translated (and kept), not kept, and the time each took (us).
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static UNKEPT: AtomicU64 = AtomicU64::new(0);
static HIT_US: AtomicU64 = AtomicU64::new(0);
static MISS_US: AtomicU64 = AtomicU64::new(0);

const MAGIC: u32 = u32::from_le_bytes(*b"NTC1");
/// A packed record: this, the module's length, the hash of the compressed module, the module.
const PACKED: u32 = u32::from_le_bytes(*b"NTZ1");
/// The packs' budget (compacted over it, `Store::open`): far over what a translator's modules
/// take, so a compaction drops only records written over again.
const BUDGET: u64 = 16 << 30;
/// zstd's level for the modules.
const LEVEL: i32 = 3;
/// The form the translations are kept in (in the preparation's key, `libprep`).
pub const FORM: &str = "packed zstd 1";


fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Opens the cache under `root` (the runtime's cache folder): this build's folder, the other
/// builds' removed; a line for the log about it. Before it, translations are not kept.
/// `DS_NATIVE_TRCACHE=0`: off. (Turned
/// off for a while on 2026-12-01 when a run reading another build's modules drew garbage over the
/// courtyard, run -045704; the garbage came with the refills in pieces, with the cache off too,
/// run -050226, and the cache reading another build's modules drew right without them, run
/// -051225.)
pub fn open(root: PathBuf) -> Option<String> {
    if std::env::var("DS_NATIVE_TRCACHE").ok().as_deref() == Some("0") {
        return None;
    }
    let dir = root.join(rdna::SOURCE_HASH);
    if std::fs::create_dir_all(&dir).is_err() {
        return None;
    }
    if let Ok(rd) = std::fs::read_dir(&root) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() && p != dir {
                let _ = std::fs::remove_dir_all(&p);
            }
        }
    }
    let files = std::fs::read_dir(&dir).ok().is_some_and(|mut rd| rd.any(|e| e.ok().is_some_and(|e| e.file_name().to_string_lossy().ends_with(".tr"))));
    FILES.store(files, Ordering::Relaxed);
    let line = match Store::open(dir.join("packs"), false, false, BUDGET) {
        Some(s) => {
            let (n, bytes) = s.size();
            let ro = s.read_only();
            let _ = STORE.set(s);
            format!(
                "kept in packs, {n} at the start ({} MiB){}{}",
                bytes >> 20,
                if files { ", files of the first form moved in at their first use" } else { "" },
                if ro { "; read only, another process writes them: the new ones this session not kept" } else { "" }
            )
        }
        None => "kept a file each (the packs could not be opened)".into(),
    };
    let _ = DIR.set(dir);
    Some(line)
}

/// (read from the cache, translated and kept, not kept, ms reading, ms translating, files of the
/// first form moved into the packs) so far.
pub fn stats() -> (u64, u64, u64, f64, f64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed), UNKEPT.load(Ordering::Relaxed), HIT_US.load(Ordering::Relaxed) as f64 / 1e3, MISS_US.load(Ordering::Relaxed) as f64 / 1e3, MOVED.load(Ordering::Relaxed))
}

/// A module's words packed for the store.
fn pack(b: &[u8]) -> Option<Vec<u8>> {
    let z = zstd::bulk::compress(b, LEVEL).ok()?;
    let mut v = Vec::with_capacity(16 + z.len());
    v.extend_from_slice(&PACKED.to_le_bytes());
    v.extend_from_slice(&(b.len() as u32).to_le_bytes());
    v.extend_from_slice(&fnv(&z).to_le_bytes());
    v.extend_from_slice(&z);
    Some(v)
}

/// A packed record's module (None: not one, its hash wrong, or it does not decode).
fn unpack(v: &[u8]) -> Option<Output> {
    if v.len() < 16 || v[..4] != PACKED.to_le_bytes() {
        return None;
    }
    let n = u32::from_le_bytes(v[4..8].try_into().ok()?) as usize;
    let h = u64::from_le_bytes(v[8..16].try_into().ok()?);
    let z = &v[16..];
    if fnv(z) != h {
        return None;
    }
    let b = zstd::bulk::decompress(z, n).ok()?;
    if b.len() != n {
        return None;
    }
    decode(&b)
}

/// `translate_native` through the cache: program `hash` with `spec`, its module as this process's
/// device takes it (`gpu::device_code`: the declarations of the designs not checked here, kept
/// out of the cache's own records).
pub fn translate(hash: u64, insts: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec) -> Result<Output, String> {
    let mut out = translate_kept(hash, insts, plan, spec)?;
    if let std::borrow::Cow::Owned(v) = crate::gpu::device_code(&out.spirv) {
        out.spirv = v;
    }
    Ok(out)
}

/// `translate_native` through the cache: program `hash` with `spec`, as translated.
fn translate_kept(hash: u64, insts: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec) -> Result<Output, String> {
    let t = std::time::Instant::now();
    let Some(dir) = DIR.get() else {
        return rdna::translate::native::translate_native(insts, plan, spec).map(|x| x.0);
    };
    let key = fnv(format!("{hash:016x} {spec:?} {}", rdna::translate::loop_limit()).as_bytes());
    let store = STORE.get();
    if let Some(out) = store.and_then(|s| s.get('t', key)).and_then(|v| unpack(&v)) {
        HITS.fetch_add(1, Ordering::Relaxed);
        HIT_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        return Ok(out);
    }
    let path = dir.join(format!("{hash:016x}-{key:016x}.tr"));
    if store.is_none() || FILES.load(Ordering::Relaxed) {
        if let Some((b, out)) = std::fs::read(&path).ok().and_then(|b| decode(&b).map(|o| (b, o))) {
            if let Some(s) = store {
                if pack(&b).is_some_and(|v| s.put('t', key, &v)) {
                    let _ = std::fs::remove_file(&path);
                    MOVED.fetch_add(1, Ordering::Relaxed);
                }
            }
            HITS.fetch_add(1, Ordering::Relaxed);
            HIT_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            return Ok(out);
        }
    }
    let out = rdna::translate::native::translate_native(insts, plan, spec)?.0;
    match encode(&out) {
        Some(b) => {
            if let Some(s) = store {
                if let Some(v) = pack(&b) {
                    s.put('t', key, &v);
                }
            } else {
                // (Written whole under another name, then renamed: a reader never sees half a
                // module.)
                let tmp = dir.join(format!("{hash:016x}-{key:016x}.{:?}.tmp", std::thread::current().id()).replace(['(', ')'], ""));
                if std::fs::write(&tmp, &b).is_ok() && std::fs::rename(&tmp, &path).is_err() {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
            MISSES.fetch_add(1, Ordering::Relaxed);
        }
        None => {
            UNKEPT.fetch_add(1, Ordering::Relaxed);
        }
    }
    MISS_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    Ok(out)
}

fn kind_code(k: BindingKind) -> (u32, u32) {
    use BindingKind as K;
    match k {
        K::SgprData => (0, 0),
        K::SgprUniform => (1, 0),
        K::Buffer(i) => (2, i as u32),
        K::Image(i) => (3, i as u32),
        K::ImageAlt(i) => (4, i as u32),
        K::StorageImage(i) => (5, i as u32),
        K::StorageImageMips(i) => (6, i as u32),
        K::ImageArray(i) => (7, i as u32),
        K::Sampler(i) => (8, i as u32),
        K::CompareSampler(i) => (9, i as u32),
        K::Gds => (10, 0),
        K::Debug => (11, 0),
        K::Watchdog => (12, 0),
        K::LodStats => (13, 0),
        K::Address(i) => (14, i as u32),
        K::Marks => (15, 0),
    }
}

fn kind_of(c: u32, i: u32) -> Option<BindingKind> {
    use BindingKind as K;
    let i = i as usize;
    Some(match c {
        0 => K::SgprData,
        1 => K::SgprUniform,
        2 => K::Buffer(i),
        3 => K::Image(i),
        4 => K::ImageAlt(i),
        5 => K::StorageImage(i),
        6 => K::StorageImageMips(i),
        7 => K::ImageArray(i),
        8 => K::Sampler(i),
        9 => K::CompareSampler(i),
        10 => K::Gds,
        11 => K::Debug,
        12 => K::Watchdog,
        13 => K::LodStats,
        14 => K::Address(i),
        15 => K::Marks,
        _ => return None,
    })
}

/// The module's words: the magic, the SPIR-V, the bindings, the scalars. None for a module the
/// cache does not keep.
fn encode(o: &Output) -> Option<Vec<u8>> {
    if o.bary_gs.is_some() {
        return None;
    }
    let mut w: Vec<u32> = Vec::with_capacity(o.spirv.len() + 64);
    w.push(MAGIC);
    w.push(o.spirv.len() as u32);
    w.extend_from_slice(&o.spirv);
    w.push(o.bindings.len() as u32);
    for b in &o.bindings {
        let (c, i) = kind_code(b.kind);
        w.extend_from_slice(&[b.binding, c, i]);
    }
    w.extend_from_slice(&[o.params, o.mrt_mask, o.param_mask, o.writes_depth as u32, o.sgpr_pc.is_some() as u32, o.sgpr_pc.unwrap_or(0), o.batched as u32, o.masked_skips, o.lockstep as u32, o.wave_masks as u32, o.sg_waves as u32 | (o.wave_sg as u32) << 1, o.sg_appends, o.known_active, o.unchecked_res as u32, (o.unchecked_res >> 32) as u32, o.in_mask]);
    w.push(MAGIC);
    Some(w.iter().flat_map(|x| x.to_le_bytes()).collect())
}

fn decode(b: &[u8]) -> Option<Output> {
    if b.len() % 4 != 0 {
        return None;
    }
    let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut at = 0usize;
    let mut next = || -> Option<u32> {
        let v = *w.get(at)?;
        at += 1;
        Some(v)
    };
    if next()? != MAGIC {
        return None;
    }
    let n = next()? as usize;
    let mut spirv = Vec::with_capacity(n);
    for _ in 0..n {
        spirv.push(next()?);
    }
    let nb = next()? as usize;
    let mut bindings = Vec::with_capacity(nb);
    for _ in 0..nb {
        let (binding, c, i) = (next()?, next()?, next()?);
        bindings.push(Binding { binding, kind: kind_of(c, i)? });
    }
    let mut s = [0u32; 16];
    for x in s.iter_mut() {
        *x = next()?;
    }
    if next()? != MAGIC {
        return None;
    }
    Some(Output {
        spirv,
        bindings,
        params: s[0],
        mrt_mask: s[1],
        param_mask: s[2],
        writes_depth: s[3] != 0,
        warnings: Vec::new(),
        sgpr_pc: (s[4] != 0).then_some(s[5]),
        batched: s[6] != 0,
        masked_skips: s[7],
        lockstep: s[8] != 0,
        wave_masks: s[9] != 0,
        // (Bit 1: the wave as one subgroup.)
        sg_waves: s[10] & 1 != 0,
        wave_sg: s[10] & 2 != 0,
        sg_appends: s[11],
        known_active: s[12],
        unchecked_res: s[13] as u64 | (s[14] as u64) << 32,
        in_mask: s[15],
        bary_gs: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_module_reads_back() {
        let mut w: Vec<u32> = vec![MAGIC, 3, 0x0723_0203, 7, 9, 1, 5, 3, 2];
        // (params, the masks, booleans as 0 or 1, the scalar counts, the input mask last.)
        w.extend_from_slice(&[4, 1, 3, 1, 1, 7, 0, 2, 1, 0, 1, 5, 6, 8, 0, 46]);
        w.push(MAGIC);
        let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let v = pack(&b).unwrap();
        let o = unpack(&v).unwrap();
        assert_eq!(o.spirv, vec![0x0723_0203, 7, 9]);
        assert_eq!(o.bindings.len(), 1);
        assert_eq!(o.in_mask, 46);
        assert_eq!(encode(&o).unwrap(), b);
        let mut bad = v.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(unpack(&bad).is_none());
    }
}
