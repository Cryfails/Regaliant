//! Core2 lane EFX, `tune core2_x3n`: counters that split the re-record checks 4e (ImagePending), 4g
//! (CardData) and 4h (EffectOverlap) by writer, read kind, size and site. Counting and logging only:
//! nothing here changes what is recorded or decided.

use super::super::exec::{self, HistHit, Who};
use super::super::images;
use super::super::ranges::Ranges;
use super::sets::ReadSet;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The names of the CPU read kinds a recorder tags its reads with, in tag order (`Exec::rec2_tag`).
pub const KINDS: [&str; 7] = ["chain loads", "pre copies", "textures", "CP reads", "snapshots", "held reads", "stage reads"];

// Check 4h.
const E_HITS: usize = 0;
const E_WHO: usize = 1; // 2: CP effect, CPU write
const E_BYTES: usize = 3; // 4: up to 8, up to 64, up to 4096, more
const E_SIZE: usize = 7; // 3: under 64 KiB, under 1 MiB, more
const E_NOHOLD: usize = 10;
const E_FALSE: usize = 11;
const E_GONE: usize = 12;
const E_SH_RUN: usize = 13;
const E_SH_ONLY: usize = 14;
static EFX: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

// Check 4g.
const C_HITS: usize = 0;
const C_UNTAGGED: usize = 1;
const C_FALSE: usize = 2;
const C_CROSS: usize = 3; // 7 kinds x 3 times: before the read, after the read, after the record ended
static CD: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];

// Check 4e.
const I_SITE: usize = 0; // 2: image keys, metadata
const I_CLEAR: usize = 2;
const I_OVER: usize = 3;
const I_BOTH: usize = 4;
const I_NONE: usize = 5;
const I_KNOWN: usize = 6;
const I_UNKNOWN: usize = 7;
const I_SAME: usize = 8;
const I_CHANGED: usize = 9;
static IP: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn add(a: &[AtomicU64], i: usize) {
    a[i].fetch_add(1, Ordering::Relaxed);
}

fn get(a: &[AtomicU64], i: usize) -> u64 {
    a[i].load(Ordering::Relaxed)
}

/// `profile reset`.
pub fn reset() {
    for x in EFX.iter().chain(CD.iter()).chain(IP.iter()) {
        x.store(0, Ordering::Relaxed);
    }
}

fn who_name(w: Who) -> &'static str {
    match w {
        Who::Other => "other queue",
        Who::Committer => "committer batch",
        Who::Piece(_) => "recorder batch",
        Who::CpEffect => "CP effect",
        Who::CpuWrite => "CPU write",
    }
}

fn overlaps(a: u64, n: u64, b: u64, m: u64) -> bool {
    a < b.saturating_add(m.max(1)) && b < a.saturating_add(n.max(1))
}

/// Check 4h hit: the hit split by writer, bytes and the size of the placed range holding it, and the
/// first 20 logged. Costs one more history walk, on a hit only.
pub fn efx_split(reads: &ReadSet, s0: u64) {
    let Some(h) = exec::hist_effect_find(&reads.placed, s0) else {
        add(&EFX, E_GONE);
        return;
    };
    add(&EFX, E_HITS);
    let cp = h.who == Who::CpEffect;
    add(&EFX, E_WHO + (!cp) as usize);
    add(&EFX, E_BYTES + if h.bytes <= 8 { 0 } else if h.bytes <= 64 { 1 } else if h.bytes <= 4096 { 2 } else { 3 });
    let held = reads.raw_placed.iter().find(|&&(a, n)| overlaps(a, n, h.at, h.len)).copied();
    match held {
        Some((_, n)) => add(&EFX, E_SIZE + if n < 64 << 10 { 0 } else if n < 1 << 20 { 1 } else { 2 }),
        None => add(&EFX, E_NOHOLD),
    }
    if !cp && h.seq == s0 + 1 {
        add(&EFX, E_FALSE);
    }
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
        let at = match held {
            Some((a, n)) => format!("placed range {a:#x}+{n:#x}"),
            None => "no placed range holds it".to_string(),
        };
        crate::info!("core2 x3n: 4h hit at {:#x}, writer {}, write bytes {:#x}, {at}", h.at, who_name(h.who), h.bytes);
    }
}

/// Check 4h, no hit: the same test on the old wide set ([a, 2a+n) for each placed (a, n)), to show the
/// hits the exact set no longer gives. Costs one more history walk per piece with no hit; only while
/// `core2_x3n` and `core2_x3p` are both 1.
pub fn efx_shadow(reads: &ReadSet, s0: u64) {
    if reads.raw_placed.is_empty() {
        return;
    }
    let mut wide = Ranges::new();
    for &(a, n) in &reads.raw_placed {
        wide.insert(a, a.saturating_add(n));
    }
    add(&EFX, E_SH_RUN);
    let Some(h) = exec::hist_effect_find(&wide, s0) else { return };
    add(&EFX, E_SH_ONLY);
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
        let dist = |r: &(u64, u64)| if h.at < r.0 { r.0 - h.at } else { h.at.saturating_sub(r.0.saturating_add(r.1)) };
        let near = reads.raw_placed.iter().min_by_key(|r| dist(*r)).copied().unwrap_or((0, 0));
        crate::info!("core2 x3n: 4h hit only the wide set gives at {:#x}, writer {}, write bytes {:#x}, nearest placed range {:#x}+{:#x}", h.at, who_name(h.who), h.bytes, near.0, near.1);
    }
}

/// Check 4g hit: by the read kind the hit overlaps, and by when the write was pushed against that
/// read (before it, after it, after the record ended). The first tagged read the hit overlaps counts;
/// a hit no tagged read overlaps (reads pushed while untagged) is counted apart.
pub(super) fn cd_split(reads: &ReadSet, h: &HistHit, s0: u64) {
    add(&CD, C_HITS);
    if h.who == Who::CpuWrite && h.seq == s0 + 1 {
        add(&CD, C_FALSE);
    }
    match reads.cpu_tags.iter().find(|&&(a, n, _, _)| overlaps(a, n, h.at, h.len)) {
        None => add(&CD, C_UNTAGGED),
        Some(&(_, _, k, r)) => {
            let t = if h.seq < r {
                0
            } else if h.seq >= reads.rec_end_seq {
                2
            } else {
                1
            };
            add(&CD, C_CROSS + (k as usize).min(KINDS.len() - 1) * 3 + t);
        }
    }
}

fn ip_class(clear: bool, over: bool, unknown: bool, pend0: u64) {
    add(&IP, if clear && over { I_BOTH } else if clear { I_CLEAR } else if over { I_OVER } else { I_NONE });
    if clear {
        add(&IP, if unknown { I_UNKNOWN } else { I_KNOWN });
    }
    add(&IP, if images::pending_gen() == pend0 { I_SAME } else { I_CHANGED });
}

/// Check 4e, the image keys site: what is pending on the piece's images now.
pub fn ip_keys(reads: &ReadSet) {
    add(&IP, I_SITE);
    let (mut clear, mut over, mut unknown) = (false, false, false);
    images::with(|im| {
        for k in &reads.image_keys {
            let (c, o, known) = im.pending_info(*k);
            clear |= c;
            over |= o;
            unknown |= c && !known;
        }
    });
    ip_class(clear, over, unknown, reads.pend_gen0);
}

/// Check 4e, the metadata site: the fast clear pending under another image.
pub fn ip_metas(reads: &ReadSet) {
    add(&IP, I_SITE + 1);
    let known = images::with(|im| reads.metas.iter().filter(|m| m.1 != 0).find_map(|&(k, meta, _)| im.meta_pending_info(k, meta)));
    match known {
        Some(kn) => ip_class(true, false, !kn, reads.pend_gen0),
        None => ip_class(false, false, false, reads.pend_gen0),
    }
}

/// The report lines (one per group): while `core2_x3n` is 1 or a counter of the group is not 0.
pub fn report(flips: f64) -> String {
    let on = super::super::tune::core2_x3n() == 1;
    let per = |n: u64| n as f64 / flips;
    let mut s = String::new();
    if on || EFX.iter().any(|x| x.load(Ordering::Relaxed) != 0) {
        s.push_str(&format!(
            "    core2 x3n 4h (EffectOverlap hits): a flip {:.2}; by writer: CP effect {:.2}, CPU write {:.2}; by bytes of the write: up to 8 {:.2}, up to 64 {:.2}, up to 4096 {:.2}, more {:.2}; by size of the placed range hit: under 64 KiB {:.2}, under 1 MiB {:.2}, more {:.2}, no placed range holds it {:.2}; CPU writes at claim sequence + 1 {:.2}; hits gone at the second look {:.2}; wide set shadow: pieces tested {:.2}, hits only the wide set gives {:.2}\n",
            per(get(&EFX, E_HITS)),
            per(get(&EFX, E_WHO)),
            per(get(&EFX, E_WHO + 1)),
            per(get(&EFX, E_BYTES)),
            per(get(&EFX, E_BYTES + 1)),
            per(get(&EFX, E_BYTES + 2)),
            per(get(&EFX, E_BYTES + 3)),
            per(get(&EFX, E_SIZE)),
            per(get(&EFX, E_SIZE + 1)),
            per(get(&EFX, E_SIZE + 2)),
            per(get(&EFX, E_NOHOLD)),
            per(get(&EFX, E_FALSE)),
            per(get(&EFX, E_GONE)),
            per(get(&EFX, E_SH_RUN)),
            per(get(&EFX, E_SH_ONLY))
        ));
    }
    if on || CD.iter().any(|x| x.load(Ordering::Relaxed) != 0) {
        let kinds: Vec<String> = KINDS.iter().enumerate().map(|(k, n)| format!("{n} {:.2}/{:.2}/{:.2}", per(get(&CD, C_CROSS + 3 * k)), per(get(&CD, C_CROSS + 3 * k + 1)), per(get(&CD, C_CROSS + 3 * k + 2)))).collect();
        s.push_str(&format!(
            "    core2 x3n 4g (CardData hits): a flip {:.2}; by read kind, write pushed before the read / after the read / after the record ended: {}; no tagged read overlaps it {:.2}; CPU writes at claim sequence + 1 {:.2}\n",
            per(get(&CD, C_HITS)),
            kinds.join(", "),
            per(get(&CD, C_UNTAGGED)),
            per(get(&CD, C_FALSE))
        ));
    }
    if on || IP.iter().any(|x| x.load(Ordering::Relaxed) != 0) {
        s.push_str(&format!(
            "    core2 x3n 4e (ImagePending): a flip {:.2}; by site: image keys {:.2}, metadata {:.2}; fast clear only {:.2}, overwrite only {:.2}, both {:.2}, none found {:.2}; fast clear value known {:.2}, not known {:.2}; pending set unchanged since the record began {:.2}, changed {:.2}\n",
            per(get(&IP, I_SITE) + get(&IP, I_SITE + 1)),
            per(get(&IP, I_SITE)),
            per(get(&IP, I_SITE + 1)),
            per(get(&IP, I_CLEAR)),
            per(get(&IP, I_OVER)),
            per(get(&IP, I_BOTH)),
            per(get(&IP, I_NONE)),
            per(get(&IP, I_KNOWN)),
            per(get(&IP, I_UNKNOWN)),
            per(get(&IP, I_SAME)),
            per(get(&IP, I_CHANGED))
        ));
    }
    s
}
