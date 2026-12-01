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

struct Writes {
    pages: HashMap<u64, Vec<(u64, u64)>>,
    ranges: usize,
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
pub fn wrote(a: u64, n: u64) {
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
    for page in (a >> 12)..=((end - 1) >> 12) {
        w.pages.entry(page).or_default().push((a, end));
    }
    w.ranges += 1;
    N[1].fetch_add(1, Ordering::Relaxed);
}

/// A read of `n` bytes at `a`. `waited`: the read waited for GPU work.
pub fn read(kind: usize, a: u64, n: u64, waited: bool, unfinished: Option<&dyn Fn(&[(u64, u64)]) -> bool>) {
    if !on() || n == 0 {
        return;
    }
    let k = kind.min(NK - 1);
    C[k][0].fetch_add(1, Ordering::Relaxed);
    let end = a.saturating_add(n);
    let hit = {
        let g = W.lock();
        let Some(w) = g.as_ref() else { return };
        let (p0, p1) = (a >> 12, (end - 1) >> 12);
        (p0..=p1.min(p0 + MAX_PAGES_PER_READ)).any(|p| w.pages.get(&p).is_some_and(|v| v.iter().any(|&(s, e)| s < end && a < e)))
    };
    if !hit {
        return;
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

/// `Exec::sync_for`'s reads, counted after it returns (`why` as `SYNC_*`).
pub fn sync_read(reads: &[(u64, u64)], why: usize, waited: bool, unfinished: &dyn Fn(&[(u64, u64)]) -> bool) {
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
        read(kind, a, n, waited, Some(unfinished));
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
    s
}
