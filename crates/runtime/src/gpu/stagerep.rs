//! K1, stage repeat with its words verified (`tune stage_rep`, design-perdraw.md section 3).
//!
//! Consecutive draws of a title mostly bind the same program with the same template and the same
//! user data, and the lean lane (`shaders_lean::prepare`) rebuilds an identical `Prepared` for
//! each. This module keeps, per thread and stage kind, the last lean preparation with its key
//! (program, code hash, template key, user-data layout, the 32 user words, the tune generation,
//! the shader registrations, `MAP_GEN` and `GPU_IMAGES_GEN`, the batched flag). A later draw with
//! an equal key reads every range of `found.reads` again (a raw volatile copy through
//! `forward::overlay`, as the reader does) and compares the words with `found.words`: all equal
//! means every address the walk would compute is the same and so is its result, so the stored
//! preparation is handed out (a copy). A guest read is never skipped; any difference leaves the
//! draw to the lean lane.
//!
//! Modes: 0 off; 1 census (the lean lane still prepares; counts key hits, verified hits and what
//! a verified hit would have saved); 2 on; 3 check (a verified hit is prepared in full too, the
//! two compared field by field, the full one used; the first 32 differences logged).

use super::shaders::{Found, Prepared};
use rdna::translate::Stage;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};

/// Counts per stage kind (vertex, pixel).
const ASKED: usize = 0;
const KEY_HITS: usize = 1;
const VERIFIED: usize = 2;
/// Key equal, a word differed.
const DIFFERED: usize = 3;
/// ... and the forward generation had moved since the entry was made.
const DIFFERED_FWD: usize = 4;
/// Cycles of the lean preparations that followed a verified hit (census), and of the verifies.
const PREP_CYC: usize = 5;
const VERIFY_CYC: usize = 6;
/// Verified hits that were prepared in full too (mode 3), and their differences.
const CHECKED: usize = 7;
const CHECK_DIFF: usize = 8;
const N: usize = 9;

static COUNTS: [AtomicU64; 2 * N] = [const { AtomicU64::new(0) }; 2 * N];

thread_local! {
    static LOCAL: Cell<[u64; 2 * N]> = const { Cell::new([0; 2 * N]) };
    static LOCAL_N: Cell<u32> = const { Cell::new(0) };
    /// Nested `suspend` guards: the lane stays off while any is held.
    static SUSPENDED: Cell<u32> = const { Cell::new(0) };
    static LAST: RefCell<[Option<Entry>; 2]> = const { RefCell::new([None, None]) };
}

fn add(kind: usize, idx: usize, n: u64) {
    LOCAL.with(|c| {
        let mut v = c.get();
        v[kind * N + idx] += n;
        c.set(v);
    });
    if idx == ASKED {
        let k = LOCAL_N.with(|c| {
            c.set(c.get() + 1);
            c.get()
        });
        if k >= 1024 {
            flush();
        }
    }
}

fn flush() {
    LOCAL.with(|c| {
        let v = c.replace([0; 2 * N]);
        for (a, b) in COUNTS.iter().zip(v.iter()) {
            if *b != 0 {
                a.fetch_add(*b, Ordering::Relaxed);
            }
        }
    });
    LOCAL_N.with(|c| c.set(0));
}

/// The lane is off while the guard lives (the preparation again after a wait for the stage's
/// reads, `Exec::draw_inner`).
pub struct Suspend;

pub fn suspend() -> Suspend {
    SUSPENDED.with(|c| c.set(c.get() + 1));
    Suspend
}

impl Drop for Suspend {
    fn drop(&mut self) {
        SUSPENDED.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

pub fn suspended() -> bool {
    SUSPENDED.with(|c| c.get()) != 0
}

/// The inputs of a lean preparation besides guest memory.
#[derive(Clone, Copy)]
pub struct Key {
    pub addr: u64,
    pub code_hash: u64,
    pub tkey: u64,
    pub user_sgprs: u16,
    pub user_base: u16,
    pub tune_gen: u64,
    pub regs: u64,
    pub map_gen: u64,
    pub images_gen: u64,
    pub batched: bool,
}

struct Entry {
    key: Key,
    n: usize,
    user: [u32; 32],
    fwd_gen: u64,
    p: Prepared,
}

fn kind_of(stage: Stage) -> Option<usize> {
    match stage {
        Stage::Vertex => Some(0),
        Stage::Fragment => Some(1),
        Stage::Compute | Stage::MeshGs(_) | Stage::TessEval => None,
    }
}

/// The stage kind's slot when the lane applies to a stage with this user data.
pub fn kind(stage: Stage, user: &[u32]) -> Option<usize> {
    if user.len() > 32 {
        return None;
    }
    kind_of(stage)
}

fn key_eq(a: &Key, b: &Key) -> bool {
    a.addr == b.addr && a.code_hash == b.code_hash && a.tkey == b.tkey && a.user_sgprs == b.user_sgprs && a.user_base == b.user_base && a.tune_gen == b.tune_gen && a.regs == b.regs && a.map_gen == b.map_gen && a.images_gen == b.images_gen && a.batched == b.batched
}

/// Every range `found` read, read again now (through the forward overlay as the reader does) and
/// compared with the words it saw.
fn verify(found: &Found) -> bool {
    let mut at = 0usize;
    let mut buf = [0u32; 128];
    for &(addr, bytes) in &found.reads {
        let total = (bytes / 4) as usize;
        let Some(want) = found.words.get(at..at + total) else { return false };
        let mut off = 0usize;
        while off < total {
            let m = (total - off).min(buf.len());
            let a = addr + 4 * off as u64;
            for (k, o) in buf[..m].iter_mut().enumerate() {
                *o = unsafe { std::ptr::read_volatile((a + 4 * k as u64) as *const u32) };
            }
            super::forward::overlay(a, &mut buf[..m]);
            if buf[..m] != want[off..off + m] {
                return false;
            }
            off += m;
        }
        at += total;
    }
    at == found.words.len()
}

/// A verified hit's result.
pub enum Hit {
    /// No entry with this key, or a word differed.
    Miss,
    /// Verified (a copy of the stored preparation unless only counting).
    Verified(Option<Prepared>),
}

/// Looks the thread's last preparation of this stage kind up. `copy`: hand out a copy of it on a
/// verified hit (mode 2, 3), else only count (mode 1).
pub fn probe(kind: usize, key: &Key, user: &[u32], copy: bool) -> Hit {
    add(kind, ASKED, 1);
    LAST.with(|l| {
        let l = l.borrow();
        let Some(e) = &l[kind] else { return Hit::Miss };
        if !key_eq(&e.key, key) || e.user[..e.n] != *user {
            return Hit::Miss;
        }
        add(kind, KEY_HITS, 1);
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        let ok = verify(&e.p.found);
        let cyc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
        if !ok {
            add(kind, DIFFERED, 1);
            if super::forward::generation() != e.fwd_gen {
                add(kind, DIFFERED_FWD, 1);
            }
            return Hit::Miss;
        }
        add(kind, VERIFIED, 1);
        add(kind, VERIFY_CYC, cyc);
        if !copy {
            return Hit::Verified(None);
        }
        Hit::Verified(Some(e.p.clone()))
    })
}

/// A verified hit handed out in place of the lean preparation (mode 2): its textures counted
/// as the lean lane counts them (`lodstats::note`, which the title's LOD statistics report).
/// Mode 3's full preparation counts its own, so the copy it checks must not count again.
pub fn note_hit(p: &Prepared) {
    for r in &p.found.resources {
        if let super::shaders::Resolved::Image(t) = r {
            super::lodstats::note(&t.raw);
        }
    }
}

/// The lean preparation that followed a verified hit took `cycles` (census).
pub fn note_prep(kind: usize, cycles: u64) {
    add(kind, PREP_CYC, cycles);
}

/// Keeps `p`, a lean preparation under `key` and `user`, as the thread's last of its kind.
pub fn store(kind: usize, key: &Key, user: &[u32], p: &Prepared) {
    LAST.with(|l| {
        let mut l = l.borrow_mut();
        let mut u = [0u32; 32];
        u[..user.len()].copy_from_slice(user);
        l[kind] = Some(Entry { key: *key, n: user.len(), user: u, fwd_gen: super::forward::generation(), p: p.clone() });
    });
}

/// Mode 3: the stored copy `a` against the full preparation `b` (the first 32 differences
/// logged).
pub fn check(kind: usize, a: &Prepared, b: &Prepared) {
    add(kind, CHECKED, 1);
    let same_tr = std::sync::Arc::ptr_eq(&a.found.tr.0, &b.found.tr.0) || a.tr.spec == b.tr.spec;
    let diffs: Vec<&str> = [
        (!same_tr, "translation"),
        (a.resources != b.resources, "resources"),
        (a.res_addrs != b.res_addrs, "resource addresses"),
        (a.reads != b.reads, "reads"),
        (a.words != b.words, "words"),
        (a.unread != b.unread, "unread"),
        (a.data_loads != b.data_loads, "data loads"),
        (a.sgpr_data != b.sgpr_data, "sgpr data"),
        (a.cmp_images != b.cmp_images || a.cmp_depth != b.cmp_depth, "compared images"),
        (a.user != b.user, "user data"),
        (a.addr != b.addr || a.code_hash != b.code_hash || a.stage != b.stage, "program"),
    ]
    .into_iter()
    .filter(|x| x.0)
    .map(|x| x.1)
    .collect();
    if diffs.is_empty() {
        return;
    }
    if add_diff() < 32 {
        crate::info!("stage_rep check: {:?} {:#x}: the repeated stage differs from the full preparation in {}", a.stage, a.addr, diffs.join(", "));
    }
    add(kind, CHECK_DIFF, 1);
}

fn add_diff() -> u64 {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    LOGGED.fetch_add(1, Ordering::Relaxed)
}

/// Status line of `tune stage_rep` (empty when off and nothing counted).
pub fn line() -> String {
    flush();
    let g = |k: usize, i: usize| COUNTS[k * N + i].load(Ordering::Relaxed);
    if COUNTS.iter().all(|c| c.load(Ordering::Relaxed) == 0) {
        return String::new();
    }
    let mode = super::tune::stage_rep();
    let hz = super::threadcpu::tsc_hz();
    let ns = |c: u64, n: u64| if n == 0 { 0.0 } else { c as f64 * 1e9 / hz / n as f64 };
    let mut out = format!("    `stage_rep` (mode {mode}):");
    for (k, name) in ["vertex", "pixel"].iter().enumerate() {
        let asked = g(k, ASKED);
        let pc = |x: u64| if asked == 0 { 0.0 } else { 100.0 * x as f64 / asked as f64 };
        let v = g(k, VERIFIED);
        out += &format!(
            " {name}: {asked} asked, key equal {:.1}%, words equal {:.1}% ({} differed, {} of them after the forward generation moved), verify {:.0} ns, lean preparation after a verified hit {:.0} ns (census), {} checked, {} differing;",
            pc(g(k, KEY_HITS)),
            pc(v),
            g(k, DIFFERED),
            g(k, DIFFERED_FWD),
            ns(g(k, VERIFY_CYC), v),
            ns(g(k, PREP_CYC), v),
            g(k, CHECKED),
            g(k, CHECK_DIFF)
        );
    }
    out.pop();
    out.push('\n');
    out
}
