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

use rdna::translate::{Binding, BindingKind, Output};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

static DIR: OnceLock<PathBuf> = OnceLock::new();
/// Read from the cache, translated (and kept), not kept, and the time each took (us).
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static UNKEPT: AtomicU64 = AtomicU64::new(0);
static HIT_US: AtomicU64 = AtomicU64::new(0);
static MISS_US: AtomicU64 = AtomicU64::new(0);

const MAGIC: u32 = u32::from_le_bytes(*b"NTC1");


fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Opens the cache under `root` (the runtime's cache folder): this build's folder, the other
/// builds' removed. Before it, translations are not kept. `DS_NATIVE_TRCACHE=0`: off. (Turned
/// off for a while on 2026-12-01 when a run reading another build's modules drew garbage over the
/// courtyard, run -045704; the garbage came with the refills in pieces, with the cache off too,
/// run -050226, and the cache reading another build's modules drew right without them, run
/// -051225.)
pub fn open(root: PathBuf) {
    if std::env::var("DS_NATIVE_TRCACHE").ok().as_deref() == Some("0") {
        return;
    }
    let dir = root.join(rdna::SOURCE_HASH);
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    if let Ok(rd) = std::fs::read_dir(&root) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() && p != dir {
                let _ = std::fs::remove_dir_all(&p);
            }
        }
    }
    let _ = DIR.set(dir);
}

/// (read from the cache, translated and kept, not kept, ms reading, ms translating) so far.
pub fn stats() -> (u64, u64, u64, f64, f64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed), UNKEPT.load(Ordering::Relaxed), HIT_US.load(Ordering::Relaxed) as f64 / 1e3, MISS_US.load(Ordering::Relaxed) as f64 / 1e3)
}

/// `translate_native` through the cache: program `hash` with `spec`.
pub fn translate(hash: u64, insts: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec) -> Result<Output, String> {
    let t = std::time::Instant::now();
    let Some(dir) = DIR.get() else {
        return rdna::translate::native::translate_native(insts, plan, spec).map(|x| x.0);
    };
    let key = fnv(format!("{hash:016x} {spec:?} {}", rdna::translate::loop_limit()).as_bytes());
    let path = dir.join(format!("{hash:016x}-{key:016x}.tr"));
    if let Some(out) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
        HITS.fetch_add(1, Ordering::Relaxed);
        HIT_US.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        return Ok(out);
    }
    let out = rdna::translate::native::translate_native(insts, plan, spec)?.0;
    match encode(&out) {
        Some(b) => {
            // (Written whole under another name, then renamed: a reader never sees half a module.)
            let tmp = dir.join(format!("{hash:016x}-{key:016x}.{:?}.tmp", std::thread::current().id()).replace(['(', ')'], ""));
            if std::fs::write(&tmp, &b).is_ok() && std::fs::rename(&tmp, &path).is_err() {
                let _ = std::fs::remove_file(&tmp);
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
    w.extend_from_slice(&[o.params, o.mrt_mask, o.param_mask, o.writes_depth as u32, o.sgpr_pc.is_some() as u32, o.sgpr_pc.unwrap_or(0), o.batched as u32, o.masked_skips, o.lockstep as u32, o.wave_masks as u32, o.sg_waves as u32, o.sg_appends, o.known_active, o.unchecked_res as u32, (o.unchecked_res >> 32) as u32, o.in_mask]);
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
        sg_waves: s[10] != 0,
        sg_appends: s[11],
        known_active: s[12],
        unchecked_res: s[13] as u64 | (s[14] as u64) << 32,
        in_mask: s[15],
        bary_gs: None,
    })
}
