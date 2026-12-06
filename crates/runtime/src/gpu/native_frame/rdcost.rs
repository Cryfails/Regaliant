//! PRIVATE timing (branch rperf-reader-cost only, never merged): self-time timers around the parts of the
//! no-game replay's walk. Off unless `RDCOST=1` is set for `dsport --native-replay`. Single thread only (the
//! replay runs every reader on the calling thread); with the switch off every scope is one relaxed load.
//!
//! Each scope charges the TSC ticks since the last scope change to the scope that was running (exclusive time),
//! so the buckets add up to the whole timed run. The cost of the timers themselves is calibrated (`calibrate`) and
//! taken out per scope entry when the table is printed.

use std::sync::atomic::{AtomicBool, Ordering};

pub static ON: AtomicBool = AtomicBool::new(false);
/// The file host notes every block address it resolves (the direct run's memory image).
pub static TRACK: AtomicBool = AtomicBool::new(false);
/// Cut prototypes, measured on the direct host only (guest memory read by pointer): 1 the register pair tables read as
/// one table into the space's array, 2 the command dwords read by pointer (no host call per dword).
pub static PROTO: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub const OTHER: usize = 0;
pub const H_RESET: usize = 1;
pub const H_PUT: usize = 2;
pub const H_READ: usize = 3;
pub const H_RESOLVE: usize = 4;
pub const H_INFLATE: usize = 5;
pub const H_WRITE: usize = 6;
pub const R_NEW: usize = 7;
pub const WALK: usize = 8;
pub const FETCH: usize = 9;
pub const REGS: usize = 10;
pub const CTX: usize = 11;
pub const LABELS: usize = 12;
pub const DRAWDISP: usize = 13;
pub const EFFECTS: usize = 14;
pub const PRIVATE: usize = 15;
pub const REPORT: usize = 16;
pub const REGS_LOAD: usize = 17;
/// Count only (no time): register pairs loaded, command dwords the walk read through the host one by one, packets.
pub const C_PAIRS: usize = 18;
pub const C_LIVE_DWORDS: usize = 19;
pub const C_PACKETS: usize = 20;
pub const CAL_OUT: usize = 21;
pub const CAL_IN: usize = 22;
pub const N: usize = 23;

pub const NAMES: [&str; N] = [
    "other(replay_on glue)",
    "harness.reset(FileHost::reset)",
    "harness.put(command words into overlay)",
    "harness.read(FileHost rd32/rd64 gather)",
    "harness.resolve(block lookup)",
    "harness.inflate(blocks.bin read+inflate+sha1)",
    "harness.write(FileHost wr/fill/copy)",
    "reader.new+seed(register files)",
    "walk(packet decode, own time)",
    "fetch(Fetched::new copy, own time)",
    "regs.set(SET_*_REG ranges)",
    "ctxstate(push/pop/clear context)",
    "labels(LabelBook)",
    "drawdisp(draw/dispatch/notify)",
    "effects(write/copy/dma/release/wait/flip/cond)",
    "private(other private packets)",
    "report(rows of replay_on)",
    "regs.load(LOAD_*_REG pair tables)",
    "count:register pairs loaded",
    "count:command dwords read one by one via host",
    "count:packets",
    "cal_out",
    "cal_in",
];

struct State {
    cur: usize,
    last: u64,
    depth: usize,
    stack: [u8; 256],
    ticks: [u64; N],
    count: [u64; N],
    /// Scopes entered while this bucket was running (its share of their timer cost).
    kids: [u64; N],
}

static mut S: State = State { cur: OTHER, last: 0, depth: 0, stack: [0; 256], ticks: [0; N], count: [0; N], kids: [0; N] };

#[inline(always)]
fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

pub struct G(bool);

#[inline(always)]
pub fn enter(b: usize) -> G {
    if !ON.load(Ordering::Relaxed) {
        return G(false);
    }
    unsafe {
        let s = &mut *std::ptr::addr_of_mut!(S);
        let t = tsc();
        s.ticks[s.cur] += t.wrapping_sub(s.last);
        s.last = t;
        s.kids[s.cur] += 1;
        s.stack[s.depth] = s.cur as u8;
        s.depth += 1;
        s.cur = b;
        s.count[b] += 1;
    }
    G(true)
}

impl Drop for G {
    #[inline(always)]
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        unsafe {
            let s = &mut *std::ptr::addr_of_mut!(S);
            let t = tsc();
            s.ticks[s.cur] += t.wrapping_sub(s.last);
            s.last = t;
            s.depth -= 1;
            s.cur = s.stack[s.depth] as usize;
        }
    }
}

/// Adds `n` to a count-only bucket.
#[inline(always)]
pub fn bump(b: usize, n: u64) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    unsafe { (*std::ptr::addr_of_mut!(S)).count[b] += n }
}

/// Starts a timed run: all buckets zero, the clock in OTHER.
pub fn start() {
    unsafe {
        let s = &mut *std::ptr::addr_of_mut!(S);
        s.ticks = [0; N];
        s.count = [0; N];
        s.kids = [0; N];
        s.depth = 0;
        s.cur = OTHER;
        s.last = tsc();
    }
}

/// Ends a timed run: (ticks, entries, child entries) per bucket.
pub fn stop() -> ([u64; N], [u64; N], [u64; N]) {
    unsafe {
        let s = &mut *std::ptr::addr_of_mut!(S);
        let t = tsc();
        s.ticks[s.cur] += t.wrapping_sub(s.last);
        s.last = t;
        (s.ticks, s.count, s.kids)
    }
}

pub fn now() -> u64 {
    tsc()
}

/// The timers' own cost per scope entry, in ticks: (charged to the scope entered, charged to the scope around it).
pub fn calibrate() -> (f64, f64) {
    let was = ON.swap(true, Ordering::Relaxed);
    const K: u64 = 2_000_000;
    let mut best = (f64::MAX, f64::MAX);
    for _ in 0..5 {
        start();
        {
            let _o = enter(CAL_OUT);
            for _ in 0..K {
                let g = enter(CAL_IN);
                std::hint::black_box(&g);
                drop(g);
            }
        }
        let (t, _, _) = stop();
        let inner = t[CAL_IN] as f64 / K as f64;
        let outer = t[CAL_OUT] as f64 / K as f64;
        if inner + outer < best.0 + best.1 {
            best = (inner, outer);
        }
    }
    ON.store(was, Ordering::Relaxed);
    best
}

// ---------------------------------------------------------------------------------------------
// The direct host: the frame's touched blocks committed at their guest addresses, read by pointer as the live game's
// `LiveHost` reads (the reader's own cost without the file host). PRIVATE measuring tool.
// ---------------------------------------------------------------------------------------------

use super::effects::{FlipInfo, Host};
use std::sync::atomic::AtomicU64;

pub struct DirectHost {
    blocks: Vec<(u64, Option<std::sync::Arc<Vec<u8>>>)>,
    flip: Result<FlipInfo, i32>,
    clock: AtomicU64,
    flips: AtomicU64,
}

const BLOCK: usize = 65536;

impl DirectHost {
    pub fn new(blocks: Vec<(u64, Option<std::sync::Arc<Vec<u8>>>)>, flip: Result<FlipInfo, i32>) -> Result<DirectHost, String> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        for (a, _) in &blocks {
            // (Inside the process's plain guest reservation, run with DS_MIXED=0 DS_WRITE_WATCH=0: commit only.)
            let mut p = unsafe { VirtualAlloc(*a as *const core::ffi::c_void, BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if p.is_null() {
                p = unsafe { VirtualAlloc(*a as *const core::ffi::c_void, BLOCK, MEM_COMMIT, PAGE_READWRITE) };
            }
            if p as u64 != *a {
                return Err(format!("direct host: VirtualAlloc at {a:#x} gave {p:?}"));
            }
        }
        let h = DirectHost { blocks, flip, clock: AtomicU64::new(0), flips: AtomicU64::new(0) };
        h.restore();
        Ok(h)
    }

    /// The memory as the frame starts (untimed): saved bytes, zero elsewhere.
    pub fn restore(&self) {
        for (a, d) in &self.blocks {
            let dst = *a as *mut u8;
            unsafe {
                match d {
                    Some(d) => {
                        std::ptr::copy_nonoverlapping(d.as_ptr(), dst, d.len());
                        std::ptr::write_bytes(dst.add(d.len()), 0, BLOCK - d.len());
                    }
                    None => std::ptr::write_bytes(dst, 0, BLOCK),
                }
            }
        }
        self.clock.store(0, Ordering::Relaxed);
        self.flips.store(0, Ordering::Relaxed);
    }

    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The replay's own input (the saved command words) copied into place.
    pub fn put(&self, a: u64, words: &[u32]) {
        let _t = enter(H_PUT);
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, a as *mut u8, 4 * words.len()) }
    }
}

impl Host for DirectHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        a >= crate::mem::GUEST_BASE && a.checked_add(len).is_some_and(|e| e <= crate::mem::GUEST_END)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.valid(a, len)
    }
    fn rd32(&self, a: u64) -> u32 {
        u32::from_ne_bytes(unsafe { std::ptr::read_volatile(a as *const [u8; 4]) })
    }
    fn rd64(&self, a: u64) -> u64 {
        u64::from_ne_bytes(unsafe { std::ptr::read_volatile(a as *const [u8; 8]) })
    }
    fn wr32(&self, a: u64, v: u32) {
        unsafe { std::ptr::write_volatile(a as *mut [u8; 4], v.to_ne_bytes()) }
    }
    fn wr64(&self, a: u64, v: u64) {
        unsafe { std::ptr::write_volatile(a as *mut [u8; 8], v.to_ne_bytes()) }
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes as usize) }
    }
    fn clock(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }
    fn shutting_down(&self) -> bool {
        false
    }
    fn eop(&self, _ctx: u32) {}
    fn flip(&self, _handle: i32, _index: i32, _arg: i64) -> Result<FlipInfo, i32> {
        self.flips.fetch_add(1, Ordering::Relaxed);
        self.flip
    }
    fn display_busy(&self, _handle: i32, _index: i32) -> bool {
        false
    }
    fn note_flip(&self) -> u64 {
        self.flips.load(Ordering::Relaxed)
    }
    fn pause(&self, _spins: u32) {
        std::thread::yield_now();
    }
    fn wait_budget(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
}
