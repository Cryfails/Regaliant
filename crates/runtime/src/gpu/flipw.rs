//! Counter of CPU reads on the record path that meet a write of the current
//! flip noted earlier (`DS_FLIP_WRITES=1`, diagnosis, off by default).
//!
//! The flip's writes (`Exec::note_write`, which also sees CP writes) are
//! kept by 4 KiB page. A read (`Exec::sync_for`, and the label, register
//! pair and dispatch argument reads of the command processor) looks only at
//! the pages it covers. Off: every call returns on one relaxed load.

use parking_lot::Mutex;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FLIP_WRITES").ok().as_deref() == Some("1"))
}

/// Kinds 0 to 5 are `sync_why`: CP read (not the indirect ones below), dispatch stage read,
/// dispatch texture, draw stage read, draw texture, draw indices.
pub const K_IND_SINGLE: usize = 6;
pub const K_IND_MCOUNT: usize = 7;
pub const K_IND_MREC: usize = 8;
pub const K_IND_RUN: usize = 9;
pub const K_LABEL: usize = 10;
pub const K_REGS: usize = 11;
pub const K_DISPATCH_ARGS: usize = 12;
const NK: usize = 13;
const NAMES: [&str; NK] = [
    "cp read",
    "dispatch stage",
    "dispatch texture",
    "draw stage",
    "draw texture",
    "draw indices",
    "ind single",
    "ind mcount",
    "ind mrec",
    "ind run",
    "label",
    "regs",
    "dispatch args",
];
const MAX_RANGES: usize = 65_536;
const MAX_PAGES_PER_READ: u64 = 1 << 14;
const MAX_LOG: u64 = 20_000;

/// A noted write: start, end, writer tag (`set_tag`), writer queue (`qid`), order of noting.
/// The last: the planner version the copy that wrote it was matched to (address, bytes), if any
/// (`DS_CORE2_COVER`). Bit 7 of the tag: an indirect dispatch.
type Range = (u64, u64, u8, u16, u32, Option<(u64, u64)>);

struct Writes {
    pages: HashMap<u64, Vec<Range>>,
    ranges: usize,
}

/// Writer tags: site * 4 + program class. Sites: 0 not tagged, 1 dispatch, 2 join_commit, 3 draw
/// binding writes, 4 card-side CP write, 5 home write-back, 6 fill, 7 repeated dispatch. Program
/// classes (sites 1, 2, 7): 0 other, 1 copy kernel (cs 0x1008881200: the copy kernel and
/// `cs_memset32` are one program), 2 cull.
const NT: usize = 32;
pub const SITE_DISPATCH: u8 = 1;
pub const SITE_JOIN: u8 = 2;
pub const SITE_DRAW: u8 = 3;
pub const SITE_CPW: u8 = 4;
pub const SITE_HOME: u8 = 5;
pub const SITE_FILL: u8 = 6;
pub const SITE_REPEAT: u8 = 7;

/// Per reader kind and writer tag: hits, sum of the sizes of the write ranges hit, hits whose
/// writer is on the reader's own queue.
static HT: [[[AtomicU64; 3]; NT]; NK] = [const { [const { [const { AtomicU64::new(0) }; 3] }; NT] }; NK];
static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A small id of a queue from an executor's name (its parallel workers and recorders count as it).
pub fn qid(name: &str) -> u16 {
    let base = name.rsplit_once("-par").or_else(|| name.rsplit_once("-rec")).map_or(name, |x| x.0);
    base.bytes().fold(0x811Cu32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193)) as u16 | 1
}

fn tag_name(t: usize) -> String {
    const SITES: [&str; 8] = ["other", "dispatch", "join", "draw", "cp write", "home write-back", "fill", "repeated dispatch"];
    const PROGS: [&str; 4] = ["", ":other", ":copy", ":cull"];
    let (s, p) = (t / 4, t % 4);
    format!("{}{}", SITES.get(s).copied().unwrap_or("?"), if matches!(s, 1 | 2 | 7) { PROGS[p] } else { "" })
}

static W: Mutex<Option<Writes>> = Mutex::new(None);
/// Per kind: reads, hits that waited, hits that passed, hits covered by forwarded copies, hits that
/// passed with the writer not complete on the card at the read (order only), and with it complete
/// (timing: a recorder that ran ahead would meet the writer unfinished).
static C: [[AtomicU64; 6]; NK] = [const { [const { AtomicU64::new(0) }; 6] }; NK];
/// Flips, writes noted, writes dropped (flip full).
static N: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static LOGGED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static PACKET: Cell<u64> = const { Cell::new(0) };
    static KIND: Cell<usize> = const { Cell::new(usize::MAX) };
    static TAG: Cell<u8> = const { Cell::new(0) };
    static INDIRECT: Cell<bool> = const { Cell::new(false) };
}

/// The next tagged writes come from an indirect dispatch (core2's cover counter).
#[inline]
pub fn set_indirect(on: bool) {
    if !on_fast() {
        return;
    }
    INDIRECT.with(|c| c.set(on));
}

fn on_fast() -> bool {
    on()
}

/// Whether a tag is a write of the copy kernel (dispatch, join or repeated dispatch).
fn is_copy_tag(t: u8) -> bool {
    let t = t & 0x7F;
    matches!(t / 4, 1 | 2 | 7) && t % 4 == 2
}

/// The writer tag of the `Exec::note_write` calls that follow on this thread (0: none).
#[inline]
pub fn set_tag(site: u8, prog: u8) {
    if !on() {
        return;
    }
    TAG.with(|c| c.set(if site == 0 { 0 } else { site * 4 + 1 + prog.min(2) }));
}

/// The packet the command processor of this thread is at (for the dump log).
#[inline]
pub fn set_packet(at: u64) {
    PACKET.with(|c| c.set(at));
}

/// A kind for the next `sync_for` reads of why 0 on this thread (usize::MAX: none).
#[inline]
pub fn set_kind(k: usize) {
    if !on() {
        return;
    }
    KIND.with(|c| c.set(k));
}

/// A write of the current flip.
pub fn wrote(a: u64, n: u64, q: u16) {
    if !on() || n == 0 {
        return;
    }
    let mut g = W.lock();
    let w = g.get_or_insert_with(|| Writes { pages: HashMap::new(), ranges: 0 });
    if w.ranges >= MAX_RANGES {
        N[2].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let end = a.saturating_add(n);
    let mut tag = TAG.with(|c| c.get());
    let mut ver = None;
    if is_copy_tag(tag) && super::core2::copy::cover_on() {
        if INDIRECT.with(|c| c.get()) {
            tag |= 0x80;
        }
        ver = super::core2::copy::match_version(a, n);
    }
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    for page in (a >> 12)..=((end - 1) >> 12) {
        w.pages.entry(page).or_default().push((a, end, tag, q, seq, ver));
    }
    w.ranges += 1;
    N[1].fetch_add(1, Ordering::Relaxed);
}

/// A read of `n` bytes at `a`. `waited`: the read waited for GPU work.
pub fn read(kind: usize, a: u64, n: u64, waited: bool, unfinished: Option<&dyn Fn(&[(u64, u64)]) -> bool>) {
    read_q(kind, a, n, waited, unfinished, 0);
}

/// `read` with the reader's queue (`qid`; 0: not known).
pub fn read_q(kind: usize, a: u64, n: u64, waited: bool, unfinished: Option<&dyn Fn(&[(u64, u64)]) -> bool>, q: u16) {
    if !on() || n == 0 {
        return;
    }
    let k = kind.min(NK - 1);
    C[k][0].fetch_add(1, Ordering::Relaxed);
    // (`DS_CORE2_COVER`: only while the core2 committer runs, only for stage reads.)
    let cov = (k == 1 || k == 3) && super::core2::copy::cover_active();
    let end = a.saturating_add(n);
    let mut copies: Vec<Range> = Vec::new();
    let hit = {
        let g = W.lock();
        let Some(w) = g.as_ref() else { return };
        let (p0, p1) = (a >> 12, (end - 1) >> 12);
        // (The latest write noted that the read meets; with the cover counter on, the writes of
        // the copy kernel it meets too, from the same scan.)
        let mut best: Option<Range> = None;
        for r in (p0..=p1.min(p0 + MAX_PAGES_PER_READ)).filter_map(|p| w.pages.get(&p)).flat_map(|v| v.iter()) {
            if r.0 < end && a < r.1 {
                if best.is_none_or(|b| r.4 > b.4) {
                    best = Some(*r);
                }
                if cov && is_copy_tag(r.2) {
                    copies.push(*r);
                }
            }
        }
        best
    };
    let Some((hs, he, htag, hq, _, _)) = hit else { return };
    if cov && is_copy_tag(htag) {
        cover_read(k, a, n, q, copies);
    }
    {
        let h = &HT[k][((htag & 0x7F) as usize).min(NT - 1)];
        h[0].fetch_add(1, Ordering::Relaxed);
        h[1].fetch_add(he - hs, Ordering::Relaxed);
        if q != 0 && q == hq {
            h[2].fetch_add(1, Ordering::Relaxed);
        }
    }
    C[k][if waited { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
    if super::forward::uncovered(&[(a, n)]).is_some_and(|v| v.is_empty()) {
        C[k][3].fetch_add(1, Ordering::Relaxed);
    }
    // (A pass: was the writer's batch complete on the card at the read?)
    if !waited {
        if let Some(f) = unfinished {
            C[k][if f(&[(a, n)]) { 4 } else { 5 }].fetch_add(1, Ordering::Relaxed);
        }
    }
    if super::cp::DUMP_STATE.load(Ordering::Relaxed) == 2 && LOGGED.fetch_add(1, Ordering::Relaxed) < MAX_LOG {
        crate::info!("flipw {} read {a:#x}+{n} at {:#x}", NAMES[k], PACKET.with(|c| c.get()));
    }
}

/// `DS_CORE2_COVER`: what the planner's versions would cover of a read (draw stage 3, dispatch
/// stage 1) that overlaps a same-flip write of the copy kernel. The copy writes are the noted
/// ranges with a copy tag; each carries the version of the piece's list matched to it at its
/// note (`core2::copy::match_version`). Nothing is served.
fn cover_read(k: usize, a: u64, n: u64, q: u16, hits: Vec<Range>) {
    use super::core2::copy as cv;
    let end = a.saturating_add(n);
    if hits.is_empty() {
        return;
    }
    // (The bytes of the read inside a version's destination, merged.)
    let mut iv: Vec<(u64, u64)> = hits.iter().filter_map(|r| r.5).map(|(b, len)| (b.max(a), (b + len).min(end))).filter(|x| x.0 < x.1).collect();
    iv.sort_unstable();
    let mut covered = 0u64;
    let mut hi = 0u64;
    for (s, e) in iv {
        let s = s.max(hi);
        if e > s {
            covered += e - s;
            hi = e;
        }
    }
    // (The latest write of the copy kernel the read meets gives the reason when nothing is covered.)
    let last = hits.iter().max_by_key(|r| r.4).copied().unwrap();
    cv::note_cover(k, covered, n, &last, q);
}

/// `Exec::sync_for`'s reads, counted after it returns (`why` as `SYNC_*`).
pub fn sync_read(reads: &[(u64, u64)], why: usize, waited: bool, unfinished: &dyn Fn(&[(u64, u64)]) -> bool, q: u16) {
    if !on() {
        return;
    }
    let mut kind = why;
    if why == 0 {
        let o = KIND.with(|c| c.get());
        if o != usize::MAX {
            kind = o;
        }
    }
    for &(a, n) in reads {
        read_q(kind, a, n, waited, Some(unfinished), q);
    }
}

/// A flip: the flip's writes end.
pub fn flip() {
    if !on() {
        return;
    }
    if let Some(w) = W.lock().as_mut() {
        w.pages.clear();
        w.ranges = 0;
    }
    N[0].fetch_add(1, Ordering::Relaxed);
    super::core2::copy::note_flip();
}

pub fn report() -> String {
    if !on() {
        return String::new();
    }
    let flips = N[0].load(Ordering::Relaxed);
    let f = flips.max(1) as f64;
    let mut s = format!("    flipw flips {flips} |");
    for (i, name) in NAMES.iter().enumerate() {
        let v: Vec<f64> = C[i].iter().map(|c| c.load(Ordering::Relaxed) as f64 / f).collect();
        s.push_str(&format!(" {name} reads {:.1} hit-waited {:.1} hit-passed {:.1} (writer not complete {:.1}, complete {:.1}) covered {:.1}", v[0], v[1], v[2], v[4], v[5], v[3]));
    }
    s.push_str(&format!(" | writes noted {:.1} dropped {:.1} (a flip)\n", N[1].load(Ordering::Relaxed) as f64 / f, N[2].load(Ordering::Relaxed) as f64 / f));
    // Per reader kind with hits: by the writer of the latest write the read meets.
    for (i, name) in NAMES.iter().enumerate() {
        let parts: Vec<String> = (0..NT)
            .filter_map(|t| {
                let h = &HT[i][t];
                let n = h[0].load(Ordering::Relaxed);
                (n != 0).then(|| format!("{} hits {:.1} mean range {:.0} bytes own queue {:.0}%", tag_name(t), n as f64 / f, h[1].load(Ordering::Relaxed) as f64 / n as f64, h[2].load(Ordering::Relaxed) as f64 * 100.0 / n as f64))
            })
            .collect();
        if !parts.is_empty() {
            s.push_str(&format!("    flipw writers ({name}) a flip: {}\n", parts.join("; ")));
        }
    }
    s
}
